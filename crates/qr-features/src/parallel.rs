use crate::*;
use parquet::{
    arrow::arrow_reader::ParquetRecordBatchReaderBuilder,
    column::writer::ColumnCloseResult,
    file::{
        metadata::{PageIndexPolicy, ParquetMetaDataReader},
        properties::WriterProperties,
        statistics::Statistics,
        writer::SerializedFileWriter,
    },
};
use std::{
    fs::File,
    sync::Mutex,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    time::Instant,
};

/// One day's worth of feature work: the raw files to replay and the parquet
/// paths the unit's rows (and optional labels) are written to.
pub(super) struct Unit<'a> {
    pub config: &'a Config,
    pub files: &'a [PathBuf],
    pub path: &'a Path,
    pub label_path: Option<&'a Path>,
}

/// Whether a unit's raw files can be split into per-symbol jobs using row-group
/// statistics, or must be replayed as a single serial job.
enum Split {
    /// Per-symbol row counts from exact homogeneous symbol statistics.
    Symbols(BTreeMap<String, i64>),
    /// Statistics are missing/inexact or the symbol filter matched nothing:
    /// replay the whole unit with `write_serial` (the legacy fallback).
    Serial,
}

fn scan(unit: &Unit<'_>) -> Result<(Split, i64)> {
    let mut jobs = BTreeMap::<String, i64>::new();
    let mut total = 0i64;
    let mut previous = String::new();
    for file in unit.files {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(file)?)?;
        let index = builder.schema().index_of("symbol")?;
        for group in builder.metadata().row_groups() {
            total += group.num_rows();
            let usable = group
                .column(index)
                .statistics()
                .filter(|s| s.min_is_exact() && s.max_is_exact())
                .and_then(|s| s.min_bytes_opt().zip(s.max_bytes_opt()))
                .filter(|(min, max)| min == max)
                .map(|(min, _)| min);
            let Some(min) = usable else {
                return Ok((Split::Serial, total));
            };
            let name = std::str::from_utf8(min)?;
            ensure!(
                previous.as_str() <= name,
                "raw events must be sorted by symbol"
            );
            previous = name.into();
            if unit
                .config
                .symbols
                .as_ref()
                .is_none_or(|s| s.contains(name))
            {
                *jobs.entry(name.into()).or_default() += group.num_rows();
            }
        }
    }
    if jobs.is_empty() {
        return Ok((Split::Serial, total));
    }
    Ok((Split::Symbols(jobs), total))
}

struct Job {
    unit: usize,
    /// None replays the whole unit serially (statistics fallback).
    symbol: Option<String>,
    rows: i64,
}

/// Runs the shared (unit, symbol) job pool: jobs are claimed off a single
/// counter ordered by unit, largest-first within a unit, so days complete in
/// order while big jobs still start first. Statistics-less units enter the
/// pool as one serial job. When a unit's last job lands, the worker that
/// finished it merges the unit's part files and invokes `on_unit_done`
/// (progressive publish — parts are merged in symbol order, identical to the
/// old end-of-run merge). On a job error an abort flag stops workers from
/// taking new jobs; units already published stay published and the first
/// error is returned. Returns a Summary per unit, in unit order.
fn execute(
    units: &[Unit<'_>],
    scanned: Vec<(Split, i64)>,
    plan: &Arc<FeaturePlan>,
    threads: usize,
    on_unit_done: &(dyn Fn(usize, &mut Summary) -> Result<()> + Sync),
) -> Result<Vec<Summary>> {
    let mut jobs = Vec::new();
    for (u, (split, total)) in scanned.into_iter().enumerate() {
        match split {
            Split::Symbols(symbols) => {
                for (symbol, rows) in symbols {
                    jobs.push(Job {
                        unit: u,
                        symbol: Some(symbol),
                        rows,
                    });
                }
            }
            Split::Serial => jobs.push(Job {
                unit: u,
                symbol: None,
                rows: total,
            }),
        }
    }
    jobs.sort_by(|a, b| {
        a.unit
            .cmp(&b.unit)
            .then(b.rows.cmp(&a.rows))
            .then(a.symbol.cmp(&b.symbol))
    });
    let mut counts = vec![0usize; units.len()];
    for job in &jobs {
        counts[job.unit] += 1;
    }
    let remaining: Vec<AtomicUsize> = counts.into_iter().map(AtomicUsize::new).collect();
    // (symbol, part, label_part) per unit; serial units carry no parts.
    let parts: Vec<Mutex<UnitParts>> = (0..units.len()).map(|_| Mutex::new(Vec::new())).collect();
    let summaries: Vec<Mutex<Summary>> = (0..units.len())
        .map(|_| Mutex::new(Summary::default()))
        .collect();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let first_error: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..threads.min(jobs.len()) {
            let jobs = &jobs;
            let next = &next;
            let done = &done;
            let abort = &abort;
            let remaining = &remaining;
            let parts = &parts;
            let summaries = &summaries;
            let first_error = &first_error;
            scope.spawn(move || {
                let fail = |e: anyhow::Error| {
                    let mut guard = first_error.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some(e);
                    }
                    abort.store(true, Ordering::Relaxed);
                };
                loop {
                    if abort.load(Ordering::Relaxed) {
                        return;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else {
                        return;
                    };
                    let unit = &units[job.unit];
                    let started = Instant::now();
                    let result = match &job.symbol {
                        Some(symbol) => {
                            let part = unit
                                .path
                                .with_file_name(format!("symbol-{}-{i}.parquet", job.unit));
                            let label_part = (!plan.labels.is_empty()).then(|| {
                                unit.path
                                    .with_file_name(format!("labels-{}-{i}.parquet", job.unit))
                            });
                            write_serial(
                                unit.config,
                                unit.files,
                                &part,
                                plan,
                                label_part.as_deref(),
                                Some(symbol),
                            )
                            .map(|s| (Some((symbol.clone(), part, label_part)), s))
                        }
                        None => write_serial(
                            unit.config,
                            unit.files,
                            unit.path,
                            plan,
                            unit.label_path,
                            None,
                        )
                        .map(|s| (None, s)),
                    };
                    let (bundle, summary) = match result {
                        Ok(ok) => ok,
                        Err(e) => {
                            fail(e);
                            return;
                        }
                    };
                    let events = summary.events;
                    match bundle {
                        Some((symbol, part, label_part)) => {
                            parts[job.unit]
                                .lock()
                                .unwrap()
                                .push((symbol, part, label_part));
                            let mut acc = summaries[job.unit].lock().unwrap();
                            acc.events += summary.events;
                            acc.rows += summary.rows;
                            acc.rules.extend(summary.rules);
                        }
                        None => *summaries[job.unit].lock().unwrap() = summary,
                    }
                    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                    eprintln!(
                        "features job {} {} rows={} events={} {:.0}s [{}/{} jobs]",
                        unit.config.date,
                        job.symbol.as_deref().unwrap_or("-"),
                        job.rows,
                        events,
                        started.elapsed().as_secs_f64(),
                        d,
                        jobs.len()
                    );
                    if remaining[job.unit].fetch_sub(1, Ordering::AcqRel) == 1
                        && let Err(e) = finish_unit(
                            units,
                            job.unit,
                            &parts[job.unit],
                            &summaries[job.unit],
                            on_unit_done,
                        )
                    {
                        fail(e);
                        return;
                    }
                }
            });
        }
    });
    if let Some(e) = first_error.lock().unwrap().take() {
        return Err(e);
    }
    Ok(summaries
        .into_iter()
        .map(|s| s.into_inner().unwrap())
        .collect())
}

/// Merges one finished unit's part files (symbol order, same as the old
/// end-of-run merge) and runs the unit's publish callback.
type UnitParts = Vec<(String, PathBuf, Option<PathBuf>)>;

fn finish_unit(
    units: &[Unit<'_>],
    u: usize,
    parts: &Mutex<UnitParts>,
    summary: &Mutex<Summary>,
    on_unit_done: &(dyn Fn(usize, &mut Summary) -> Result<()> + Sync),
) -> Result<()> {
    let unit = &units[u];
    let mut parts = std::mem::take(&mut *parts.lock().unwrap());
    if !parts.is_empty() {
        parts.sort();
        merge_files(
            unit.path,
            &parts.iter().map(|(_, p, _)| p.clone()).collect::<Vec<_>>(),
        )?;
        let label_parts: Vec<PathBuf> = parts.iter().filter_map(|(_, _, l)| l.clone()).collect();
        if !label_parts.is_empty() {
            let label_out = unit.label_path.map_or_else(
                || unit.path.with_file_name("labels.parquet"),
                Path::to_path_buf,
            );
            merge_files(&label_out, &label_parts)?;
        }
        // free disk right away: long multi-day runs must not accumulate parts
        for (_, part, label) in &parts {
            let _ = std::fs::remove_file(part);
            if let Some(label) = label {
                let _ = std::fs::remove_file(label);
            }
        }
    }
    on_unit_done(u, &mut summary.lock().unwrap())
}

/// Parallel write over several days/units sharing one job pool.
/// `on_unit_done` runs (inside the worker that finished the unit) right after
/// the unit's parts are merged — the caller publishes the day there.
pub(super) fn write_many(
    units: &[Unit<'_>],
    plan: &Arc<FeaturePlan>,
    threads: usize,
    on_unit_done: &(dyn Fn(usize, &mut Summary) -> Result<()> + Sync),
) -> Result<Vec<Summary>> {
    let scanned = units.iter().map(scan).collect::<Result<Vec<_>>>()?;
    execute(units, scanned, plan, threads, on_unit_done)
}

/// Single-day parallel write; returns None when the raw files lack usable
/// symbol statistics so the caller can fall back to `write_serial`.
pub(super) fn write(
    config: &Config,
    files: &[PathBuf],
    path: &Path,
    plan: &Arc<FeaturePlan>,
    threads: usize,
) -> Result<Option<Summary>> {
    let label_path = (!plan.labels.is_empty()).then(|| path.with_file_name("labels.parquet"));
    let unit = Unit {
        config,
        files,
        path,
        label_path: label_path.as_deref(),
    };
    let (split, total) = scan(&unit)?;
    if matches!(split, Split::Serial) {
        return Ok(None);
    }
    let mut summaries = execute(&[unit], vec![(split, total)], plan, threads, &|_, _| Ok(()))?;
    Ok(summaries.pop())
}
fn merge_files(path: &Path, parts: &[PathBuf]) -> Result<()> {
    let first = ParquetMetaDataReader::new().parse_and_finish(&File::open(&parts[0])?)?;
    let props = Arc::new(
        WriterProperties::builder()
            .set_key_value_metadata(first.file_metadata().key_value_metadata().cloned())
            .build(),
    );
    let mut writer = SerializedFileWriter::new(
        File::create(path)?,
        first.file_metadata().schema_descr().root_schema_ptr(),
        props,
    )?;
    for part in parts {
        let file = File::open(part)?;
        let metadata = ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Optional)
            .parse_and_finish(&file)?;
        for (r, group) in metadata.row_groups().iter().enumerate() {
            let mut output = writer.next_row_group()?;
            for (c, column) in group.columns().iter().enumerate() {
                let mut column = column.clone();
                if let Some(stats) = column.statistics().cloned() {
                    // Metadata readers discard the legacy signed min/max compatibility flag.
                    let signed = column.column_descr().sort_order().is_signed();
                    macro_rules! restore {
                        ($($kind:ident),*) => {
                            match stats {
                                $(Statistics::$kind(value) => Statistics::$kind(value.with_backwards_compatible_min_max(signed)),)*
                            }
                        };
                    }
                    let stats = restore!(
                        Boolean,
                        Int32,
                        Int64,
                        Int96,
                        Float,
                        Double,
                        ByteArray,
                        FixedLenByteArray
                    );
                    column = column.into_builder().set_statistics(stats).build()?;
                }
                output.append_column(
                    &file,
                    ColumnCloseResult {
                        bytes_written: column.compressed_size() as u64,
                        rows_written: group.num_rows() as u64,
                        metadata: column,
                        bloom_filter: None,
                        column_index: metadata.column_index().map(|index| index[r][c].clone()),
                        offset_index: metadata.offset_index().map(|index| index[r][c].clone()),
                    },
                )?;
            }
            output.close()?;
        }
        drop(file);
        std::fs::remove_file(part)?;
    }
    writer.close()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(root: &Path, broken: bool) -> Config {
        fixture_at(root, "2025-01-03", broken)
    }

    fn fixture_at(root: &Path, date: &str, broken: bool) -> Config {
        let mut symbols = Symbols::default();
        let mut sorter = qr_store::Sorter::new(root).unwrap();
        let mut validator = qr_validate::Validator::new(true, "futures", date);
        for (name, count) in [("X", 70_000), ("Y", 200), ("Z", 2000)] {
            let symbol = symbols.intern(name).unwrap();
            for i in 0..count {
                let mut event = Event {
                    symbol,
                    seq: i + 1,
                    line: i + 1,
                    ts_ns: if broken && name == "Y" && i == count - 1 {
                        0
                    } else {
                        (i / 2) as i64 * 1_000_000
                    },
                    order_id: i / 2 + 1,
                    side: if i % 4 < 2 { 'B' } else { 'S' },
                    action: if i % 2 == 0 { 1 } else { 0 },
                    price: if i % 4 < 2 {
                        100 * PRICE_SCALE
                    } else {
                        102 * PRICE_SCALE
                    },
                    volume: 1,
                    trade_id: None,
                    trade_price: None,
                    system: None,
                    flags: 0,
                };
                validator.observe(&mut event, &symbols);
                sorter.push(event, &symbols).unwrap();
            }
        }
        validator.finish();
        sorter
            .write_day(root, "futures", date, &symbols, &validator)
            .unwrap();
        config_at(root, date)
    }

    fn config_at(root: &Path, date: &str) -> Config {
        Config {
            store: root.into(),
            market: "futures".into(),
            date: chrono::NaiveDate::parse_from_str(date, "%Y-%m-%d").unwrap(),
            bar: "event".into(),
            symbols: None,
            calendar: None,
            section_map: Arc::new(InstrumentsMap::builtin()),
            large_order_lots: 50,
            main_session: false,
            spec_map: Arc::new(qr_core::SpecMap::uniform(1.0)),
        }
    }

    #[test]
    fn deterministic_parallel_selected_empty_and_errors() {
        let root = tempfile::tempdir().unwrap();
        let mut config = fixture(root.path(), false);
        let windows = ["10ms".into(), "100ms".into()];
        let baseline = run_event_with_threads(&config, &windows, 1).unwrap();
        let bytes = std::fs::read(&baseline.path).unwrap();
        for threads in [2, 8] {
            let parallel = run_event_with_threads(&config, &windows, threads).unwrap();
            assert_eq!(
                (parallel.events, parallel.rows),
                (baseline.events, baseline.rows)
            );
            assert_eq!(parallel.rules, baseline.rules);
            assert_eq!(bytes, std::fs::read(&parallel.path).unwrap());
        }
        assert!(run_event_with_threads(&config, &windows, 0).is_err());
        assert!(run_event_with_threads(&config, &["0s".into()], 2).is_err());
        for selected in [HashSet::from(["Y".into()]), HashSet::new()] {
            config.symbols = Some(selected);
            let single = run_event_with_threads(&config, &windows, 1).unwrap();
            let bytes = std::fs::read(&single.path).unwrap();
            let parallel = run_event_with_threads(&config, &windows, 8).unwrap();
            assert_eq!(bytes, std::fs::read(&parallel.path).unwrap());
        }
        config.symbols = None;
        let raw = root
            .path()
            .join("raw_events/market=futures/date=2025-01-03/part-0.parquet");
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&raw).unwrap()).unwrap();
        let schema = reader.schema().clone();
        let rewritten = root.path().join("no-statistics.parquet");
        let properties = WriterProperties::builder()
            .set_statistics_enabled(parquet::file::properties::EnabledStatistics::None)
            .build();
        let mut writer = parquet::arrow::ArrowWriter::try_new(
            File::create(&rewritten).unwrap(),
            schema,
            Some(properties),
        )
        .unwrap();
        for batch in reader.build().unwrap() {
            writer.write(&batch.unwrap()).unwrap();
        }
        writer.close().unwrap();
        qr_store::publish_file(&rewritten, &raw).unwrap();
        let single = run_event_with_threads(&config, &windows, 1).unwrap();
        let bytes = std::fs::read(&single.path).unwrap();
        let parallel = run_event_with_threads(&config, &windows, 8).unwrap();
        assert_eq!(bytes, std::fs::read(&parallel.path).unwrap());
        let before = std::fs::read(&baseline.path).unwrap();
        config = fixture(root.path(), true);
        assert!(
            run_event_with_threads(&config, &windows, 3)
                .unwrap_err()
                .to_string()
                .contains("nonmonotone")
        );
        assert_eq!(before, std::fs::read(&baseline.path).unwrap());
        let output = baseline.path.parent().unwrap();
        assert_eq!(std::fs::read_dir(output).unwrap().count(), 1);
    }

    /// Strips symbol statistics from a raw partition file so the unit falls
    /// back to a serial replay inside the shared pool.
    fn strip_statistics(raw: &Path) {
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(raw).unwrap()).unwrap();
        let schema = reader.schema().clone();
        let rewritten = raw.with_file_name("no-statistics.parquet");
        let properties = WriterProperties::builder()
            .set_statistics_enabled(parquet::file::properties::EnabledStatistics::None)
            .build();
        let mut writer = parquet::arrow::ArrowWriter::try_new(
            File::create(&rewritten).unwrap(),
            schema,
            Some(properties),
        )
        .unwrap();
        for batch in reader.build().unwrap() {
            writer.write(&batch.unwrap()).unwrap();
        }
        writer.close().unwrap();
        qr_store::publish_file(&rewritten, raw).unwrap();
    }

    #[test]
    fn multi_day_pool_matches_serial_per_day() {
        let root = tempfile::tempdir().unwrap();
        let windows: Vec<String> = ["10ms".into(), "100ms".into()].into();
        let spec = FeatureSpec {
            windows: windows.clone(),
            ..FeatureSpec::default()
        };
        let configs = [
            fixture_at(root.path(), "2025-01-03", false),
            fixture_at(root.path(), "2025-01-04", false),
        ];
        let baseline: Vec<Vec<u8>> = configs
            .iter()
            .map(|config| {
                let summary = run_event_with_threads(config, &windows, 1).unwrap();
                std::fs::read(&summary.path).unwrap()
            })
            .collect();
        for threads in [2, 8] {
            let summaries = run_many(&configs, &spec, threads, false).unwrap();
            for (summary, bytes) in summaries.iter().zip(&baseline) {
                assert_eq!(*bytes, std::fs::read(&summary.path).unwrap());
            }
        }
        // A --symbols selection keeps deterministic output per selected symbol.
        let mut selected = configs;
        for config in &mut selected {
            config.symbols = Some(HashSet::from(["Y".into()]));
        }
        let baseline: Vec<Vec<u8>> = selected
            .iter()
            .map(|config| {
                let summary = run_event_with_threads(config, &windows, 1).unwrap();
                std::fs::read(&summary.path).unwrap()
            })
            .collect();
        let summaries = run_many(&selected, &spec, 8, false).unwrap();
        for (summary, bytes) in summaries.iter().zip(&baseline) {
            assert_eq!(*bytes, std::fs::read(&summary.path).unwrap());
        }
        // Mixed units: day two without statistics runs as a serial pool job
        // while day one still splits per symbol; output stays identical.
        strip_statistics(
            &root
                .path()
                .join("raw_events/market=futures/date=2025-01-04/part-0.parquet"),
        );
        let mixed = [
            config_at(root.path(), "2025-01-03"),
            config_at(root.path(), "2025-01-04"),
        ];
        let baseline: Vec<Vec<u8>> = mixed
            .iter()
            .map(|config| {
                let summary = run_event_with_threads(config, &windows, 1).unwrap();
                std::fs::read(&summary.path).unwrap()
            })
            .collect();
        let summaries = run_many(&mixed, &spec, 8, false).unwrap();
        for (summary, bytes) in summaries.iter().zip(&baseline) {
            assert_eq!(*bytes, std::fs::read(&summary.path).unwrap());
        }
    }

    fn published(root: &Path, date: &str) -> PathBuf {
        root.join(format!(
            "features/bar=event/market=futures/date={date}/part-0.parquet"
        ))
    }

    /// Serial multi-day run: a failure on day two must not roll back the day
    /// one partition that was already published.
    #[test]
    fn serial_failure_keeps_published_day() {
        let root = tempfile::tempdir().unwrap();
        let spec = FeatureSpec {
            windows: ["10ms".into(), "100ms".into()].into(),
            ..FeatureSpec::default()
        };
        let configs = [
            fixture_at(root.path(), "2025-01-03", false),
            fixture_at(root.path(), "2025-01-04", true),
        ];
        let err = run_many(&configs, &spec, 1, false).unwrap_err();
        assert!(err.to_string().contains("nonmonotone"), "{err}");
        assert!(published(root.path(), "2025-01-03").exists());
        assert!(!published(root.path(), "2025-01-04").exists());
    }

    /// Parallel multi-day run: every day is published and no symbol-*/labels-*
    /// part files are left behind.
    #[test]
    fn parallel_publishes_each_day_without_leftover_parts() {
        let root = tempfile::tempdir().unwrap();
        let spec = FeatureSpec {
            windows: ["10ms".into(), "100ms".into()].into(),
            ..FeatureSpec::default()
        };
        let configs = [
            fixture_at(root.path(), "2025-01-03", false),
            fixture_at(root.path(), "2025-01-04", false),
        ];
        let summaries = run_many(&configs, &spec, 8, false).unwrap();
        assert_eq!(summaries.len(), 2);
        for date in ["2025-01-03", "2025-01-04"] {
            assert!(published(root.path(), date).exists());
        }
        let mut leftovers = Vec::new();
        let mut stack = vec![root.path().to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(dir).unwrap() {
                let entry = entry.unwrap();
                if entry.file_type().unwrap().is_dir() {
                    stack.push(entry.path());
                } else {
                    let name = entry.file_name();
                    let name = name.to_string_lossy();
                    if name.starts_with("symbol-") || name.starts_with("labels-") {
                        leftovers.push(entry.path());
                    }
                }
            }
        }
        assert!(leftovers.is_empty(), "leftover parts: {leftovers:?}");
    }
}
