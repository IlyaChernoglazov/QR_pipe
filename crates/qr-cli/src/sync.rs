use super::{BookSettings, Market};
use anyhow::{Context, Result, bail, ensure};
use chrono::{NaiveDate, Timelike, Utc};
use qr_calendar::{Calendar, InstrumentsMap, LookupError};
use qr_core::{Event, Symbols};
use qr_store::{Sorter, lob::BookWriter};
use qr_validate::Validator;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Instant, UNIX_EPOCH},
};
use tempfile::TempDir;

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long)]
    raw: PathBuf,
    #[arg(long)]
    store: PathBuf,
    #[arg(long)]
    calendar: PathBuf,
    #[arg(long)]
    section_map: PathBuf,
    #[arg(long)]
    book: bool,
    #[arg(long)]
    features: Option<String>,
    #[arg(long)]
    dry_run: bool,
    #[arg(long, value_enum)]
    market: Option<Market>,
    #[arg(long)]
    only: Vec<String>,
    #[arg(long)]
    force: bool,
    #[arg(long, default_value = "7z")]
    sevenzip: PathBuf,
}
const VERSION: &str = concat!("qr-sync-2/schema-1/tool-", env!("CARGO_PKG_VERSION"));
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Identity {
    size: u64,
    mtime_ns: String,
    version: String,
    options: String,
}
#[derive(Clone, Serialize, Deserialize)]
struct Partition {
    market: String,
    date: NaiveDate,
    rows: u64,
    anomalies: u64,
    crossed_continuous: u64,
    files: Vec<String>,
}
impl Partition {
    fn exists(&self, root: &Path) -> bool {
        !self.files.is_empty() && self.files.iter().all(|f| root.join(f).is_file())
    }
}
#[derive(Serialize, Deserialize)]
struct Manifest {
    source: String,
    identity: Identity,
    status: String,
    started_at: String,
    updated_at: String,
    finished_at: Option<String>,
    elapsed_seconds: f64,
    partitions: Vec<Partition>,
    #[serde(default)]
    previous_partitions: Vec<Partition>,
    error: Option<String>,
}
struct Source {
    path: PathBuf,
    relative: String,
    market: String,
    identity: Identity,
    manifest: PathBuf,
    old: Option<Manifest>,
    plan: &'static str,
}
struct ContextData<'a> {
    args: &'a Args,
    calendar: Arc<Calendar>,
    map: Arc<InstrumentsMap>,
    manifest_root: PathBuf,
}
fn now() -> String {
    Utc::now().to_rfc3339()
}
fn fingerprint(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut f = File::open(path)?;
    let mut hash = 0xcbf29ce484222325u64;
    let mut block = [0; 65536];
    loop {
        let n = f.read(&mut block)?;
        if n == 0 {
            break;
        }
        for b in &block[..n] {
            hash = (hash ^ u64::from(*b)).wrapping_mul(0x100000001b3);
        }
    }
    Ok(format!("{hash:016x}"))
}
fn identity(path: &Path, options: &str) -> Result<Identity> {
    let meta = fs::metadata(path)?;
    Ok(Identity {
        size: meta.len(),
        mtime_ns: meta
            .modified()?
            .duration_since(UNIX_EPOCH)?
            .as_nanos()
            .to_string(),
        version: VERSION.into(),
        options: options.into(),
    })
}
fn save(path: &Path, manifest: &mut Manifest) -> Result<()> {
    manifest.updated_at = now();
    let parent = path.parent().context("manifest parent")?;
    fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    serde_json::to_writer_pretty(file.as_file_mut(), manifest)?;
    file.as_file_mut().flush()?;
    let temp = file.into_temp_path();
    qr_store::publish_file(&temp, path)
}
fn scan(args: &Args, options: &str) -> Result<Vec<Source>> {
    ensure!(args.raw.is_dir(), "raw root does not exist");
    let mut sources = Vec::new();
    for market in ["stock", "fx", "futures"] {
        if args.market.is_some_and(|m| m.as_str() != market) {
            continue;
        }
        let directory = args.raw.join(market);
        if !directory.is_dir() {
            continue;
        }
        for year in fs::read_dir(directory)? {
            let year = year?;
            if !year.file_type()?.is_dir()
                || year
                    .file_name()
                    .to_str()
                    .is_none_or(|s| s.len() != 4 || !s.bytes().all(|b| b.is_ascii_digit()))
            {
                continue;
            }
            for entry in fs::read_dir(year.path())? {
                let entry = entry?;
                if !entry.file_type()?.is_file() {
                    continue;
                }
                let path = entry.path();
                let ext = path
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if !matches!(ext.as_str(), "txt" | "csv" | "gz" | "zip" | "7z") {
                    continue;
                }
                let relative = path
                    .strip_prefix(&args.raw)?
                    .to_str()
                    .context("non-Unicode source path")?
                    .replace('\\', "/");
                if !args.only.is_empty() && !args.only.iter().any(|m| relative.contains(m.as_str()))
                {
                    continue;
                }
                let manifest = args
                    .store
                    .join("_manifest")
                    .join(format!("{relative}.json"));
                let old = if manifest.is_file() {
                    Some(
                        serde_json::from_slice::<Manifest>(&fs::read(&manifest)?)
                            .with_context(|| format!("read manifest {}", manifest.display()))?,
                    )
                } else {
                    None
                };
                let identity = identity(&path, options)?;
                let plan = match &old {
                    None => "new",
                    Some(m) if m.identity != identity || args.force => "changed",
                    Some(m)
                        if m.status == "done"
                            && !m.partitions.is_empty()
                            && m.partitions.iter().all(|p| p.exists(&args.store)) =>
                    {
                        "done"
                    }
                    Some(_) => "partial",
                };
                sources.push(Source {
                    path,
                    relative,
                    market: market.into(),
                    identity,
                    manifest,
                    old,
                    plan,
                });
            }
        }
    }
    sources.sort_by(|a, b| a.relative.cmp(&b.relative));
    Ok(sources)
}
struct Day {
    validator: Validator,
    sorter: Option<Sorter>,
    books: Option<BookWriter>,
    date: NaiveDate,
    stage: TempDir,
    rank: u32,
}
impl Day {
    fn new(
        context: &ContextData<'_>,
        market: &str,
        date: NaiveDate,
        has_seq: bool,
    ) -> Result<Self> {
        let stage = tempfile::Builder::new()
            .prefix(".qr-sync-day-")
            .tempdir_in(&context.manifest_root)?;
        let sorter = Sorter::new(stage.path())?;
        let books = if context.args.book {
            let settings = BookSettings {
                calendar: None,
                section_map: None,
                levels: 10,
                snapshot_ms: 1000,
                li_levels: None,
                spec: None,
            };
            Some(
                BookWriter::new(
                    stage.path(),
                    market,
                    &date.to_string(),
                    settings.options(date)?,
                )?
                .with_calendar(context.calendar.clone(), context.map.clone()),
            )
        } else {
            None
        };
        Ok(Self {
            validator: Validator::new(has_seq, market, &date.to_string()),
            sorter: Some(sorter),
            books,
            date,
            stage,
            rank: 0,
        })
    }
    fn push(&mut self, mut event: Event, symbols: &Symbols) -> Result<()> {
        self.validator.observe(&mut event, symbols);
        if let Some(books) = &mut self.books {
            event.flags |= books.apply(&event, symbols)?;
        }
        self.sorter
            .as_mut()
            .unwrap()
            .push_ranked(event, self.rank, symbols)
    }
    fn finish(
        mut self,
        context: &ContextData<'_>,
        market: &str,
        symbols: &Symbols,
    ) -> Result<Partition> {
        self.validator.finish();
        self.sorter.take().unwrap().write_day(
            self.stage.path(),
            market,
            &self.date.to_string(),
            symbols,
            &self.validator,
        )?;
        if let Some(books) = self.books.take() {
            books.finish(symbols, &mut self.validator.report)?;
        }
        if let Some(bar) = &context.args.features {
            qr_features::run_with_threads(
                &qr_features::Config {
                    store: self.stage.path().into(),
                    market: market.into(),
                    date: self.date,
                    bar: bar.clone(),
                    symbols: None,
                    calendar: Some(context.calendar.clone()),
                    section_map: context.map.clone(),
                    large_order_lots: 50,
                    main_session: false,
                    spec_map: Arc::new(qr_core::SpecMap::uniform(1.0)),
                },
                std::thread::available_parallelism().map_or(1, usize::from),
            )?;
        }
        fn walk(root: &Path, path: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
            for entry in fs::read_dir(path)? {
                let e = entry?;
                if e.file_type()?.is_dir() {
                    walk(root, &e.path(), files)?;
                } else if e.file_type()?.is_file() {
                    files.push(e.path().strip_prefix(root)?.into());
                }
            }
            Ok(())
        }
        let mut files = Vec::new();
        walk(self.stage.path(), self.stage.path(), &mut files)?;
        files.sort();
        for file in &files {
            let target = context.args.store.join(file);
            fs::create_dir_all(target.parent().context("output parent")?)?;
            qr_store::publish_file(&self.stage.path().join(file), &target)?;
        }
        let report = &self.validator.report;
        Ok(Partition {
            market: market.into(),
            date: self.date,
            rows: report.rows,
            anomalies: report.anomalies.values().map(|a| a.rows).sum(),
            crossed_continuous: report
                .lob
                .values()
                .map(|s| s.crossed_continuous_batches)
                .sum(),
            files: files
                .into_iter()
                .map(|f| f.to_string_lossy().replace('\\', "/"))
                .collect(),
        })
    }
}
struct Pending {
    civil: NaiveDate,
    writer: Option<BufWriter<File>>,
    buffer: Vec<Event>,
    temp: TempDir,
}
impl Pending {
    fn new(root: &Path, civil: NaiveDate) -> Result<Self> {
        let temp = tempfile::Builder::new()
            .prefix(".qr-sync-evening-")
            .tempdir_in(root)?;
        let writer =
            BufWriter::with_capacity(1024 * 1024, File::create(temp.path().join("events.bin"))?);
        Ok(Self {
            civil,
            writer: Some(writer),
            buffer: Vec::with_capacity(8192),
            temp,
        })
    }
    fn flush(&mut self) -> Result<()> {
        if !self.buffer.is_empty() {
            bincode::serialize_into(self.writer.as_mut().unwrap(), &self.buffer)?;
            self.buffer.clear();
        }
        Ok(())
    }
    fn push(&mut self, event: Event) -> Result<()> {
        self.buffer.push(event);
        if self.buffer.len() == 8192 {
            self.flush()?;
        }
        Ok(())
    }
    fn replay(mut self, mut apply: impl FnMut(Event) -> Result<()>) -> Result<()> {
        self.flush()?;
        self.writer.as_mut().unwrap().flush()?;
        self.writer.take();
        let mut reader = BufReader::new(File::open(self.temp.path().join("events.bin"))?);
        while !reader.fill_buf()?.is_empty() {
            let events: Vec<Event> = bincode::deserialize_from(&mut reader)?;
            for e in events {
                apply(e)?;
            }
        }
        Ok(())
    }
}
struct Processor<'a> {
    context: &'a ContextData<'a>,
    source: &'a Source,
    manifest: &'a mut Manifest,
    owners: &'a mut BTreeMap<(String, NaiveDate), String>,
    date: Option<NaiveDate>,
    day: Option<Day>,
    has_seq: bool,
    foreign: Option<Foreign>,
}
/// A partition this source is adopting from another source's manifest.
/// Trading-day partitions cross archive boundaries (the evening of the last
/// trading day of a month is stored in that month's file but belongs to the
/// next month), so the previously written fragment is replayed and merged
/// instead of failing on the ownership conflict.
struct Foreign {
    owner: String,
    keys: Vec<u64>,
    merged: u64,
}
/// Identity of an event across source files. seq/line differ between files
/// and flags depend on run options, so they are excluded.
fn merge_key(e: &Event) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (
        e.symbol,
        e.side,
        e.ts_ns,
        e.order_id,
        e.action,
        e.price,
        e.volume,
        e.trade_id,
        e.trade_price,
        e.system,
    )
        .hash(&mut h);
    h.finish()
}
impl Processor<'_> {
    fn finish(&mut self, symbols: &Symbols) -> Result<()> {
        if let Some(day) = self.day.take() {
            let key = (self.source.market.clone(), day.date);
            let foreign = self.foreign.take();
            ensure!(
                foreign.is_some()
                    || self
                        .owners
                        .get(&key)
                        .is_none_or(|s| s == &self.source.relative),
                "partition {:?} already owned by another source",
                key
            );
            let partition = day.finish(self.context, &self.source.market, symbols)?;
            self.owners
                .insert(key.clone(), self.source.relative.clone());
            if let Some(foreign) = foreign {
                self.relinquish(&key, &foreign, &partition)?;
            }
            self.manifest
                .partitions
                .retain(|p| p.date != partition.date);
            self.manifest.partitions.push(partition);
            self.manifest.partitions.sort_by_key(|p| p.date);
            save(&self.source.manifest, self.manifest)?;
        }
        Ok(())
    }
    /// Merges the stored fragment of a foreign-owned partition into this day.
    /// Stored events precede this source's own stream chronologically and are
    /// replayed at sorter rank 0; overlapping streams are deduplicated via
    /// merge keys so repeated runs stay idempotent.
    fn adopt(
        &self,
        day: &mut Day,
        date: NaiveDate,
        owner: &str,
        symbols: &mut Symbols,
    ) -> Result<Foreign> {
        let path = self.context.manifest_root.join(format!("{owner}.json"));
        let manifest: Manifest = serde_json::from_slice(&fs::read(&path)?)
            .with_context(|| format!("read manifest {}", path.display()))?;
        ensure!(manifest.source == owner, "manifest {owner} owner mismatch");
        // Only current partitions carry authoritative data; previous_partitions
        // hold stale outputs awaiting deletion and are stripped in relinquish.
        let files: Vec<PathBuf> = manifest
            .partitions
            .iter()
            .filter(|p| p.market == self.source.market && p.date == date)
            .flat_map(|p| p.files.iter())
            .filter(|f| f.starts_with("raw_events/") && f.ends_with(".parquet"))
            .map(|f| self.context.args.store.join(f))
            .filter(|f| f.is_file())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut foreign = Foreign {
            owner: owner.into(),
            keys: Vec::new(),
            merged: 0,
        };
        if !files.is_empty() {
            qr_store::raw::replay_ordered(&files, symbols, |e, s| {
                foreign.keys.push(merge_key(&e));
                foreign.merged += 1;
                day.push(e, s)
            })?;
            foreign.keys.sort_unstable();
            foreign.keys.dedup();
        }
        day.rank = 1;
        eprintln!(
            "adopt {} {date} from {owner}: merged {} events",
            self.source.market, foreign.merged
        );
        Ok(foreign)
    }
    /// Drops the adopted partition from the previous owner's manifest and
    /// removes files the merged partition did not reproduce.
    fn relinquish(
        &self,
        key: &(String, NaiveDate),
        foreign: &Foreign,
        partition: &Partition,
    ) -> Result<()> {
        let path = self
            .context
            .manifest_root
            .join(format!("{}.json", foreign.owner));
        let mut manifest: Manifest = serde_json::from_slice(&fs::read(&path)?)
            .with_context(|| format!("read manifest {}", path.display()))?;
        ensure!(
            manifest.source == foreign.owner,
            "manifest {} owner mismatch",
            foreign.owner
        );
        let current: std::collections::BTreeSet<&String> = partition.files.iter().collect();
        for p in manifest
            .partitions
            .iter()
            .chain(&manifest.previous_partitions)
            .filter(|p| p.market == key.0 && p.date == key.1)
        {
            for file in &p.files {
                ensure!(
                    Path::new(file)
                        .components()
                        .all(|c| matches!(c, std::path::Component::Normal(_))),
                    "unsafe manifest file path"
                );
                if !current.contains(file) && self.context.args.store.join(file).is_file() {
                    fs::remove_file(self.context.args.store.join(file))?;
                }
            }
        }
        manifest
            .partitions
            .retain(|p| !(p.market == key.0 && p.date == key.1));
        manifest
            .previous_partitions
            .retain(|p| !(p.market == key.0 && p.date == key.1));
        save(&path, &mut manifest)
    }
    fn switch(&mut self, date: NaiveDate, symbols: &mut Symbols) -> Result<()> {
        if self.date == Some(date) {
            return Ok(());
        }
        ensure!(
            self.date.is_none_or(|d| date > d),
            "non-contiguous trading days: {:?} -> {date}",
            self.date
        );
        self.finish(symbols)?;
        self.date = Some(date);
        let complete = self
            .manifest
            .partitions
            .iter()
            .any(|p| p.date == date && p.exists(&self.context.args.store));
        if !complete {
            let mut day = Day::new(self.context, &self.source.market, date, self.has_seq)?;
            let owner = self
                .owners
                .get(&(self.source.market.clone(), date))
                .cloned();
            if let Some(owner) = owner.filter(|o| o != &self.source.relative) {
                self.foreign = Some(self.adopt(&mut day, date, &owner, symbols)?);
            }
            self.day = Some(day);
        } else {
            eprintln!("resume skip {} {date}", self.source.market);
        }
        Ok(())
    }
    fn push(&mut self, event: Event, symbols: &Symbols) -> Result<()> {
        if let Some(day) = &mut self.day {
            if self
                .foreign
                .as_ref()
                .is_some_and(|f| f.keys.binary_search(&merge_key(&event)).is_ok())
            {
                return Ok(());
            }
            day.push(event, symbols)?;
        }
        Ok(())
    }
}
fn process(
    context: &ContextData<'_>,
    source: &Source,
    manifest: &mut Manifest,
    owners: &mut BTreeMap<(String, NaiveDate), String>,
) -> Result<()> {
    let mut parser = qr_typea::open_with_sevenzip(&source.path, None, &context.args.sevenzip)?;
    let has_seq = parser.has_sequence();
    ensure!(
        has_seq != (source.market == "futures"),
        "market folder differs from schema"
    );
    let mut processor = Processor {
        context,
        source,
        manifest,
        owners,
        date: None,
        day: None,
        has_seq,
        foreign: None,
    };
    let mut pending: Option<Pending> = None;
    let mut last_civil = None;
    let mut rows = 0u64;
    let started = Instant::now();
    let mut warned = false;
    while let Some(event) = parser.next_event()? {
        rows += 1;
        if rows.is_multiple_of(1_000_000) {
            eprintln!(
                "{} rows={rows} elapsed={:.3}s rows/s={:.0}",
                source.relative,
                started.elapsed().as_secs_f64(),
                rows as f64 / started.elapsed().as_secs_f64()
            );
        }
        let civil = qr_calendar::msk_date(event.ts_ns);
        ensure!(
            last_civil.is_none_or(|d| civil >= d),
            "civil date regression"
        );
        last_civil = Some(civil);
        if pending.as_ref().is_some_and(|p| p.civil < civil) {
            processor.switch(civil, &mut parser.symbols)?;
            pending
                .take()
                .unwrap()
                .replay(|e| processor.push(e, &parser.symbols))?;
        }
        let day = if has_seq {
            Some(civil)
        } else {
            let section = context
                .map
                .section(&source.market, parser.symbols.name(event.symbol))?;
            match context.calendar.trading_day(section, event.ts_ns) {
                Ok(Some(day)) => Some(day),
                Ok(None) => Some(processor.date.map_or(civil, |d| d.max(civil))),
                Err(LookupError::OutsideCoverage { date, max, .. }) => {
                    if !warned {
                        eprintln!(
                            "{}: outside coverage; pre-coverage evening >=18:45 -> next observed civil date, post-coverage keeps civil date; unresolved EOF is partial",
                            source.relative
                        );
                        warned = true;
                    }
                    let local = chrono::DateTime::<Utc>::from_timestamp_nanos(event.ts_ns)
                        + chrono::Duration::hours(3);
                    if date <= max && local.num_seconds_from_midnight() >= 18 * 3600 + 45 * 60 {
                        None
                    } else {
                        Some(civil)
                    }
                }
                Err(error) => return Err(error.into()),
            }
        };
        if let Some(day) = day {
            processor.switch(day, &mut parser.symbols)?;
            processor.push(event, &parser.symbols)?;
        } else {
            if pending.is_none() {
                processor.finish(&parser.symbols)?;
                pending = Some(Pending::new(&context.manifest_root, civil)?);
            }
            pending.as_mut().unwrap().push(event)?;
        }
    }
    ensure!(rows > 0, "source contains no events");
    if let Some(pending) = pending {
        bail!(
            "unresolved evening {} at EOF: no following date appears in data",
            pending.civil
        );
    }
    processor.finish(&parser.symbols)?;
    ensure!(
        source.identity == identity(&source.path, &source.identity.options)?,
        "source changed during conversion"
    );
    Ok(())
}
pub(super) fn run(args: Args) -> Result<()> {
    let started = Instant::now();
    if let Some(bar) = &args.features {
        qr_features::bar_ns(bar)?;
    }
    let calendar = Arc::new(Calendar::load(&args.calendar)?);
    let map = Arc::new(InstrumentsMap::load(&args.section_map)?);
    let options = format!(
        "book={};features={:?};calendar={};map={}",
        args.book,
        args.features,
        fingerprint(&args.calendar)?,
        fingerprint(&args.section_map)?
    );
    let root = args.store.join("_manifest");
    let lock = if args.dry_run {
        None
    } else {
        fs::create_dir_all(&root)?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(root.join(".lock"))?;
        fs2::FileExt::try_lock_exclusive(&file).context("another qr sync holds the store lock")?;
        for entry in fs::read_dir(&root)? {
            let e = entry?;
            if e.file_type()?.is_dir() && e.file_name().to_string_lossy().starts_with(".qr-sync-") {
                fs::remove_dir_all(e.path())?;
            }
        }
        Some(file)
    };
    let sources = scan(&args, &options)?;
    println!("PLAN\tSTATE\tSOURCE");
    for source in &sources {
        println!("PLAN\t{}\t{}", source.plan, source.relative);
    }
    if args.dry_run {
        println!(
            "dry-run sources={} elapsed={:.3}s",
            sources.len(),
            started.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    let context = ContextData {
        args: &args,
        calendar,
        map,
        manifest_root: root.clone(),
    };
    let mut owners = BTreeMap::new();
    fn manifests(root: &Path, owners: &mut BTreeMap<(String, NaiveDate), String>) -> Result<()> {
        for entry in fs::read_dir(root)? {
            let e = entry?;
            if e.file_type()?.is_dir() {
                manifests(&e.path(), owners)?;
            } else if e.path().extension().is_some_and(|s| s == "json") {
                let m: Manifest = serde_json::from_slice(&fs::read(e.path())?)?;
                for p in m.partitions.into_iter().chain(m.previous_partitions) {
                    let previous = owners.insert((p.market, p.date), m.source.clone());
                    ensure!(
                        previous.is_none_or(|owner| owner == m.source),
                        "duplicate manifest partition ownership"
                    );
                }
            }
        }
        Ok(())
    }
    manifests(&root, &mut owners)?;
    let mut failed = 0;
    println!("SUMMARY\tSOURCE\tSTATUS\tDAYS\tROWS\tANOMALIES\tCROSSED_CONTINUOUS\tELAPSED_S");
    for source in sources {
        let tick = Instant::now();
        if source.plan == "done" {
            let m = source.old.as_ref().unwrap();
            print_summary(&source.relative, "done", m, 0.0);
            continue;
        }
        let keep = source
            .old
            .as_ref()
            .is_some_and(|m| m.identity == source.identity)
            && !args.force;
        let mut manifest = Manifest {
            source: source.relative.clone(),
            identity: source.identity.clone(),
            status: "running".into(),
            started_at: now(),
            updated_at: now(),
            finished_at: None,
            elapsed_seconds: 0.0,
            partitions: if keep {
                source
                    .old
                    .as_ref()
                    .unwrap()
                    .partitions
                    .iter()
                    .filter(|p| p.exists(&args.store))
                    .cloned()
                    .collect()
            } else {
                Vec::new()
            },
            previous_partitions: source
                .old
                .as_ref()
                .map(|m| {
                    m.previous_partitions
                        .iter()
                        .chain(if keep { [].iter() } else { m.partitions.iter() })
                        .cloned()
                        .collect()
                })
                .unwrap_or_default(),
            error: None,
        };
        save(&source.manifest, &mut manifest)?;
        let result = process(&context, &source, &mut manifest, &mut owners).and_then(|()| {
            let current = manifest
                .partitions
                .iter()
                .flat_map(|p| p.files.iter())
                .collect::<std::collections::BTreeSet<_>>();
            for previous in &manifest.previous_partitions {
                for file in &previous.files {
                    ensure!(
                        Path::new(file)
                            .components()
                            .all(|c| matches!(c, std::path::Component::Normal(_))),
                        "unsafe manifest file path"
                    );
                    if !current.contains(file) && args.store.join(file).is_file() {
                        fs::remove_file(args.store.join(file))?;
                    }
                }
                if !manifest
                    .partitions
                    .iter()
                    .any(|p| p.market == previous.market && p.date == previous.date)
                {
                    owners.remove(&(previous.market.clone(), previous.date));
                }
            }
            manifest.previous_partitions.clear();
            Ok(())
        });
        manifest.elapsed_seconds = tick.elapsed().as_secs_f64();
        match result {
            Ok(()) => {
                manifest.status = "done".into();
                manifest.finished_at = Some(now());
            }
            Err(error) => {
                failed += 1;
                manifest.status = if manifest.partitions.is_empty() {
                    "failed"
                } else {
                    "partial"
                }
                .into();
                manifest.error = Some(format!("{error:#}"));
                eprintln!("FAILED {}: {error:#}", source.relative);
            }
        }
        save(&source.manifest, &mut manifest)?;
        print_summary(
            &source.relative,
            &manifest.status,
            &manifest,
            manifest.elapsed_seconds,
        );
    }
    drop(lock);
    println!(
        "sync complete failed={failed} elapsed={:.3}s",
        started.elapsed().as_secs_f64()
    );
    ensure!(failed == 0, "{failed} source(s) failed");
    Ok(())
}
fn print_summary(source: &str, status: &str, m: &Manifest, elapsed: f64) {
    println!(
        "SUMMARY\t{source}\t{status}\t{}\t{}\t{}\t{}\t{elapsed:.3}",
        m.partitions.len(),
        m.partitions.iter().map(|p| p.rows).sum::<u64>(),
        m.partitions.iter().map(|p| p.anomalies).sum::<u64>(),
        m.partitions
            .iter()
            .map(|p| p.crossed_continuous)
            .sum::<u64>()
    );
}
