use anyhow::{Context, Result, ensure};
use chrono::{DateTime, NaiveDate, Utc};
use clap::{Args, Parser, Subcommand, ValueEnum};
use qr_calendar::{Calendar, InstrumentsMap};
use qr_core::{Event, Symbols};
use qr_lob::Options;
use qr_store::{
    Sorter,
    lob::{BookWriter, report_path},
};
use qr_validate::Validator;
use std::{
    collections::HashSet,
    path::PathBuf,
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};
mod alpha;
mod feature_profile;
mod mm;
mod sync;

use feature_profile::FeatureOptions;

#[derive(Parser)]
#[command(name = "qr", version, about = "MOEX Type A research ingestion")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Clone, Args)]
struct BookSettings {
    #[arg(long)]
    calendar: Option<PathBuf>,
    #[arg(long, requires = "calendar")]
    section_map: Option<PathBuf>,
    #[arg(long, default_value_t = 10)]
    levels: usize,
    #[arg(long, default_value_t = 1000)]
    snapshot_ms: u64,
    /// Emit per-packet Li ingredients to li_packets/ at this depth in ticks
    /// (bare flag = 100).
    #[arg(long, num_args = 0..=1, default_missing_value = "100")]
    li_levels: Option<usize>,
    /// Instrument spec (JSON/TOML) mapping symbols to tick sizes for the Li
    /// export; default is a uniform tick of 1.0.
    #[arg(long)]
    spec: Option<PathBuf>,
}
impl BookSettings {
    fn calendar(&self) -> Result<Option<(Arc<Calendar>, Arc<InstrumentsMap>)>> {
        self.calendar
            .as_ref()
            .map(|path| {
                let calendar = Arc::new(Calendar::load(path)?);
                let map = Arc::new(match &self.section_map {
                    Some(path) => InstrumentsMap::load(path)?,
                    None => InstrumentsMap::builtin(),
                });
                Ok((calendar, map))
            })
            .transpose()
    }
    fn options(&self, date: NaiveDate) -> Result<Options> {
        ensure!(
            (1..=1000).contains(&self.levels),
            "levels must be in 1..=1000"
        );
        ensure!(self.snapshot_ms > 0, "snapshot-ms must be positive");
        ensure!(
            self.li_levels.is_none_or(|l| (1..=1000).contains(&l)),
            "li-levels must be in 1..=1000"
        );
        let snapshot_ns = i64::try_from(
            self.snapshot_ms
                .checked_mul(1_000_000)
                .context("snapshot-ms overflow")?,
        )?;
        Ok(Options {
            levels: self.levels,
            snapshot_ns,
            reference_ts_ns: Some(qr_typea::time_ns(date, "100000001272")?),
            li_levels: self.li_levels.unwrap_or(0),
            li_tick: qr_core::PRICE_SCALE,
        })
    }
    fn spec_map(&self) -> Result<Option<Arc<qr_core::SpecMap>>> {
        self.spec
            .as_ref()
            .map(|path| qr_core::SpecMap::load(path).map(Arc::new))
            .transpose()
    }
}
#[derive(Subcommand)]
enum Command {
    Sync(sync::Args),
    Sim {
        #[arg(long)]
        config: PathBuf,
        /// Skip the replay when a run with the same fingerprint exists.
        #[arg(long)]
        reuse: bool,
    },
    /// Write a synthetic raw_events store (market "synth") for sim stands.
    Synth {
        #[arg(long)]
        out: PathBuf,
        /// JSON overrides merged over `SynthParams::default()`.
        #[arg(long)]
        params: Option<String>,
    },
    Features {
        #[arg(long)]
        store: PathBuf,
        #[arg(long, value_enum)]
        market: Market,
        /// Single day; exactly one of --date or --dates is required.
        #[arg(long, conflicts_with = "dates", required_unless_present = "dates")]
        date: Option<NaiveDate>,
        /// Comma-separated days built in one shared (day, symbol) job pool.
        #[arg(long, value_delimiter = ',')]
        dates: Option<Vec<NaiveDate>>,
        #[arg(long)]
        profile: Option<PathBuf>,
        #[command(flatten)]
        options: FeatureOptions,
        #[arg(long, value_delimiter = ',')]
        symbols: Option<Vec<String>>,
        #[arg(long)]
        calendar: Option<PathBuf>,
        #[arg(long, requires = "calendar")]
        section_map: Option<PathBuf>,
        #[arg(long, requires = "calendar")]
        main_session: bool,
        #[arg(long)]
        spec: Option<PathBuf>,
        #[arg(long)]
        labels_only: bool,
    },
    Ingest {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, value_enum)]
        market: Option<Market>,
        #[arg(long)]
        date: Option<NaiveDate>,
        #[arg(long)]
        book: bool,
        #[arg(long, default_value = "7z")]
        sevenzip: PathBuf,
        #[command(flatten)]
        settings: BookSettings,
    },
    Book {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, value_enum)]
        market: Option<Market>,
        #[arg(long)]
        date: Option<NaiveDate>,
        #[arg(long, default_value = "7z")]
        sevenzip: PathBuf,
        #[command(flatten)]
        settings: BookSettings,
    },
    Report {
        report: PathBuf,
    },
    Mm(mm::MmArgs),
    Alpha(alpha::AlphaArgs),
}
#[derive(Clone, Copy, ValueEnum)]
enum Market {
    Stock,
    Fx,
    Futures,
}
impl Market {
    fn as_str(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::Fx => "fx",
            Self::Futures => "futures",
        }
    }
}
fn summary(report: &qr_validate::DayReport) {
    println!(
        "{} {}: rows={} symbols={} adds={} cancels={} trades={} unique_trades={} trade_volume={}",
        report.market,
        report.date,
        report.rows,
        report.symbols.len(),
        report.adds,
        report.cancels,
        report.trades,
        report.unique_trades,
        report.trade_volume
    );
    for (name, a) in &report.anomalies {
        println!("  {name}: {} (lines {:?})", a.rows, a.example_lines);
    }
    for (symbol, s) in &report.lob {
        println!(
            "  lob {symbol}: live={} batches={} crossed={} crossed_outside_reference={} crossed_ns={} market_unfilled={} market_unfilled_qty={} hidden_fills={} hidden_volume={} cancel_mismatch={} top_rows={} snapshots={}",
            s.orders_live,
            s.batches,
            s.crossed_batches,
            s.crossed_outside_reference_ts,
            s.crossed_duration_ns,
            s.market_unfilled,
            s.market_unfilled_qty,
            s.hidden_fills,
            s.hidden_volume,
            s.cancel_mismatch,
            s.top_rows,
            s.snapshot_rows
        );
        println!(
            "    crossed_continuous={} crossed_by_phase={:?}",
            s.crossed_continuous_batches, s.crossed_by_phase
        );
    }
}
struct Mode {
    raw: bool,
    book: bool,
}
fn process_file(
    input: PathBuf,
    out: PathBuf,
    market: Option<Market>,
    date: Option<NaiveDate>,
    mode: Mode,
    settings: BookSettings,
    sevenzip: PathBuf,
) -> Result<()> {
    let started = Instant::now();
    let profile = std::env::var_os("QR_PROFILE").is_some();
    let mut stages = [Duration::ZERO; 4];
    let mut parser = qr_typea::open_with_sevenzip(&input, date, &sevenzip)?;
    let has_seq = parser.has_sequence();
    let market = market.unwrap_or(if has_seq {
        Market::Stock
    } else {
        Market::Futures
    });
    ensure!(
        has_seq != matches!(market, Market::Futures),
        "market does not match Type A schema"
    );
    let mut first = parser.next_event()?;
    let resolved_date = if has_seq {
        date.or_else(|| qr_typea::filename_date(&input))
            .context("missing date")?
    } else if let Some(e) = &first {
        DateTime::<Utc>::from_timestamp_nanos(e.ts_ns)
            .checked_add_signed(chrono::Duration::hours(3))
            .context("date overflow")?
            .date_naive()
    } else {
        date.or_else(|| qr_typea::filename_date(&input))
            .context("empty FORTS input requires --date or dated filename")?
    };
    if !has_seq {
        ensure!(
            date.is_none_or(|d| d == resolved_date),
            "--date differs from MOMENT date"
        );
    }
    let date_string = resolved_date.to_string();
    let mut validator = Validator::new(has_seq, market.as_str(), &date_string);
    let mut sorter = if mode.raw {
        Some(Sorter::new(&out)?)
    } else {
        None
    };
    let mut books = if mode.book {
        let mut writer = BookWriter::new(
            &out,
            market.as_str(),
            &date_string,
            settings.options(resolved_date)?,
        )?;
        if let Some((calendar, map)) = settings.calendar()? {
            writer = writer.with_calendar(calendar, map);
        }
        if let Some(spec) = settings.spec_map()? {
            writer = writer.with_spec_map(spec);
        }
        Some(writer)
    } else {
        None
    };
    eprintln!(
        "process {} -> {} {} raw={} book={}",
        input.display(),
        market.as_str(),
        date_string,
        mode.raw,
        mode.book
    );
    let (validated, validation_time, validation_finish, built, book_time, sorted, sort_time) =
        thread::scope(|scope| -> Result<_> {
            let (validation_tx, validation_rx) =
                mpsc::sync_channel::<(Vec<Event>, Arc<Symbols>)>(1);
            let (book_tx, book_rx) = mpsc::sync_channel::<(Vec<Event>, Arc<Symbols>)>(1);
            let (sort_tx, sort_rx) = mpsc::sync_channel::<(Vec<Event>, Arc<Symbols>)>(1);
            let validation_worker = scope.spawn(move || -> Result<_> {
                let mut elapsed = Duration::ZERO;
                for (mut events, symbols) in validation_rx {
                    let tick = profile.then(Instant::now);
                    for event in &mut events {
                        validator.observe(event, &symbols);
                    }
                    if let Some(tick) = tick {
                        elapsed += tick.elapsed();
                    }
                    book_tx
                        .send((events, symbols))
                        .context("book worker stopped")?;
                }
                let tick = Instant::now();
                validator.finish();
                Ok((validator, elapsed, tick.elapsed()))
            });
            let book_worker = scope.spawn(move || -> Result<_> {
                let mut elapsed = Duration::ZERO;
                for (mut events, symbols) in book_rx {
                    let tick = profile.then(Instant::now);
                    if let Some(books) = &mut books {
                        for event in &mut events {
                            event.flags |= books.apply(event, &symbols)?;
                        }
                    }
                    if let Some(tick) = tick {
                        elapsed += tick.elapsed();
                    }
                    sort_tx
                        .send((events, symbols))
                        .context("sort worker stopped")?;
                }
                Ok((books, elapsed))
            });
            let sort_worker = scope.spawn(move || -> Result<_> {
                let mut elapsed = Duration::ZERO;
                for (events, symbols) in sort_rx {
                    let tick = profile.then(Instant::now);
                    if let Some(sorter) = &mut sorter {
                        for event in events {
                            sorter.push(event, &symbols)?;
                        }
                    }
                    if let Some(tick) = tick {
                        elapsed += tick.elapsed();
                    }
                }
                Ok((sorter, elapsed))
            });
            let parsed = (|| -> Result<()> {
                let mut rows = 0u64;
                let mut symbols = Arc::new(Symbols::default());
                loop {
                    let tick = profile.then(Instant::now);
                    let mut events = Vec::with_capacity(8192);
                    for _ in 0..8192 {
                        let event = match first.take() {
                            Some(event) => Some(event),
                            None => parser.next_event()?,
                        };
                        let Some(event) = event else { break };
                        if !has_seq {
                            let d = DateTime::<Utc>::from_timestamp_nanos(event.ts_ns)
                                + chrono::Duration::hours(3);
                            ensure!(
                                d.date_naive() == resolved_date,
                                "line {}: MOMENT spans multiple days",
                                event.line
                            );
                        }
                        events.push(event);
                        rows += 1;
                        if rows.is_multiple_of(1_000_000) {
                            eprintln!(
                                "rows={} elapsed={:.3}s rows/s={:.0}",
                                rows,
                                started.elapsed().as_secs_f64(),
                                rows as f64 / started.elapsed().as_secs_f64()
                            );
                        }
                    }
                    if let Some(tick) = tick {
                        stages[0] += tick.elapsed();
                    }
                    if events.is_empty() {
                        break;
                    }
                    if symbols.names().len() != parser.symbols.names().len() {
                        symbols = Arc::new(parser.symbols.clone());
                    }
                    validation_tx
                        .send((events, symbols.clone()))
                        .context("validation worker stopped")?;
                }
                Ok(())
            })();
            drop(validation_tx);
            let sorted = sort_worker.join();
            let built = book_worker.join();
            let validated = validation_worker.join();
            let (sorted, sort_time) =
                sorted.map_err(|_| anyhow::anyhow!("sort worker panicked"))??;
            let (built, book_time) =
                built.map_err(|_| anyhow::anyhow!("book worker panicked"))??;
            let (validated, validation_time, validation_finish) =
                validated.map_err(|_| anyhow::anyhow!("validation worker panicked"))??;
            parsed?;
            Ok((
                validated,
                validation_time,
                validation_finish,
                built,
                book_time,
                sorted,
                sort_time,
            ))
        })?;
    let mut validator = validated;
    stages[1] = validation_time;
    stages[2] = book_time;
    stages[3] = sort_time;
    let finish = Instant::now();
    if let Some(sorter) = sorted {
        sorter.write_day(
            &out,
            market.as_str(),
            &date_string,
            &parser.symbols,
            &validator,
        )?;
    }
    let raw_finish = finish.elapsed();
    let finish = Instant::now();
    if let Some(books) = built {
        books.finish(&parser.symbols, &mut validator.report)?;
    }
    if profile {
        eprintln!(
            "stages read_parse={:.3}s validate={:.3}s book_exports={:.3}s sort_spill={:.3}s validate_finish={:.3}s raw_merge_parquet={:.3}s book_finish={:.3}s",
            stages[0].as_secs_f64(),
            stages[1].as_secs_f64(),
            stages[2].as_secs_f64(),
            stages[3].as_secs_f64(),
            validation_finish.as_secs_f64(),
            raw_finish.as_secs_f64(),
            finish.elapsed().as_secs_f64()
        );
    }
    summary(&validator.report);
    eprintln!(
        "done rows={} elapsed={:.3}s rows/s={:.0} report={}",
        validator.report.rows,
        started.elapsed().as_secs_f64(),
        validator.report.rows as f64 / started.elapsed().as_secs_f64(),
        report_path(&out, market.as_str(), &date_string).display()
    );
    Ok(())
}
/// Recursive object merge: `overrides` wins, missing keys keep `base`.
fn merge_json(base: serde_json::Value, overrides: serde_json::Value) -> serde_json::Value {
    match (base, overrides) {
        (serde_json::Value::Object(mut a), serde_json::Value::Object(b)) => {
            for (k, v) in b {
                let current = a.remove(&k).unwrap_or(serde_json::Value::Null);
                a.insert(k, merge_json(current, v));
            }
            serde_json::Value::Object(a)
        }
        (_, v) => v,
    }
}
fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Sync(args) => sync::run(args)?,
        Command::Sim { config, reuse } => {
            let started = Instant::now();
            let config = qr_sim::Config::load(config)?;
            let run = if reuse {
                qr_sim::run_reuse(config)?
            } else {
                qr_sim::run(config)?
            };
            println!(
                "{}",
                serde_json::json!({"run_dir":run,"elapsed_seconds":started.elapsed().as_secs_f64()})
            );
        }
        Command::Synth { out, params } => {
            let mut p = qr_sim::synth::SynthParams::default();
            if let Some(params) = params {
                let overrides: serde_json::Value = serde_json::from_str(&params)?;
                p = serde_json::from_value(merge_json(serde_json::to_value(&p)?, overrides))?;
            }
            let started = Instant::now();
            let events = qr_sim::synth::generate(&out, &p)?;
            println!(
                "{}",
                serde_json::json!({"events":events,"out":out,"elapsed_seconds":started.elapsed().as_secs_f64()})
            );
        }
        Command::Features {
            store,
            market,
            date,
            dates,
            profile,
            options,
            symbols,
            calendar,
            section_map,
            main_session,
            spec,
            labels_only,
        } => {
            let started = Instant::now();
            let options = options.resolve(profile.as_deref(), matches!(market, Market::Futures))?;
            let mut dates = dates.unwrap_or_default();
            dates.extend(date);
            dates.sort();
            ensure!(!dates.is_empty(), "exactly one of --date or --dates");
            let symbols: Option<HashSet<String>> = symbols.map(|names| names.into_iter().collect());
            let calendar = calendar.map(Calendar::load).transpose()?.map(Arc::new);
            let section_map = Arc::new(match section_map {
                Some(path) => InstrumentsMap::load(path)?,
                None => InstrumentsMap::builtin(),
            });
            let spec_map = Arc::new(match spec {
                Some(path) => qr_core::SpecMap::load(path)?,
                None => qr_core::SpecMap::uniform(options.spec.tick),
            });
            let configs: Vec<qr_features::Config> = dates
                .iter()
                .map(|date| qr_features::Config {
                    store: store.clone(),
                    market: market.as_str().into(),
                    date: *date,
                    bar: options.bar.clone(),
                    symbols: symbols.clone(),
                    calendar: calendar.clone(),
                    section_map: section_map.clone(),
                    large_order_lots: options.large_lots,
                    main_session,
                    spec_map: spec_map.clone(),
                })
                .collect();
            let summaries = if configs.len() == 1 {
                let config = &configs[0];
                vec![if labels_only {
                    qr_features::run_event_labels(config, &options.spec, options.threads)?
                } else if config.bar == "event" {
                    qr_features::run_event_spec(config, &options.spec, options.threads)?
                } else {
                    qr_features::run_with_threads(config, options.threads)?
                }]
            } else if labels_only {
                ensure!(options.bar == "event", "event mode requires bar=event");
                ensure!(
                    options.spec.mid_asof.is_some() || !options.spec.labels.is_empty(),
                    "labels-only requires a [labels] profile or --labels"
                );
                qr_features::run_many(&configs, &options.spec, options.threads, true)?
            } else if options.bar == "event" {
                ensure!(
                    !options.spec.windows.is_empty()
                        || !options.spec.bands.is_empty()
                        || !options.spec.evbands.is_empty()
                        || !options.spec.labels.is_empty()
                        || options.spec.mid_asof.is_some()
                        || options.spec.l3.is_some()
                        || options.spec.ideas.is_some(),
                    "at least one window, band, label, L3 or ideas profile required"
                );
                qr_features::run_many(&configs, &options.spec, options.threads, false)?
            } else {
                qr_features::run_many(
                    &configs,
                    &qr_features::FeatureSpec::default(),
                    options.threads,
                    false,
                )?
            };
            for summary in &summaries {
                for (symbol, rules) in &summary.rules {
                    println!("features rules {symbol}: {rules:?}");
                }
                println!(
                    "features done events={} rows={} elapsed={:.3}s path={}",
                    summary.events,
                    summary.rows,
                    started.elapsed().as_secs_f64(),
                    summary.path.display()
                );
            }
        }
        Command::Report { report } => summary(&qr_store::read_report(&report)?),
        Command::Mm(args) => args.command.run()?,
        Command::Alpha(args) => args.command.run()?,
        Command::Ingest {
            input,
            out,
            market,
            date,
            book,
            settings,
            sevenzip,
        } => {
            let book = book || settings.calendar.is_some();
            process_file(
                input,
                out,
                market,
                date,
                Mode { raw: true, book },
                settings,
                sevenzip,
            )?
        }
        Command::Book {
            input,
            out,
            market,
            date,
            settings,
            sevenzip,
        } => {
            if input.is_dir() {
                let calendar = settings.calendar()?;
                let spec_map = settings.spec_map()?;
                for day in qr_store::raw::discover(&input)? {
                    ensure!(
                        market.is_none_or(|m| m.as_str() == day.market),
                        "--market differs from partition"
                    );
                    let day_date = NaiveDate::parse_from_str(&day.date, "%Y-%m-%d")?;
                    ensure!(
                        date.is_none_or(|d| d == day_date),
                        "--date differs from partition"
                    );
                    let started = Instant::now();
                    let mut report = qr_store::read_report(&day.report).with_context(|| {
                        format!(
                            "raw replay requires source day report {}",
                            day.report.display()
                        )
                    })?;
                    ensure!(
                        report.market == day.market && report.date == day.date,
                        "report differs from partition"
                    );
                    let mut writer =
                        BookWriter::new(&out, &day.market, &day.date, settings.options(day_date)?)?;
                    if let Some((calendar, map)) = &calendar {
                        writer = writer.with_calendar(calendar.clone(), map.clone());
                    }
                    if let Some(spec) = &spec_map {
                        writer = writer.with_spec_map(spec.clone());
                    }
                    let mut symbols = Symbols::default();
                    let rows = qr_store::raw::replay(&day.files, &mut symbols, |e, symbols| {
                        writer.apply(&e, symbols)?;
                        Ok(())
                    })?;
                    writer.finish(&symbols, &mut report)?;
                    summary(&report);
                    eprintln!(
                        "book done rows={rows} elapsed={:.3}s rows/s={:.0}",
                        started.elapsed().as_secs_f64(),
                        rows as f64 / started.elapsed().as_secs_f64()
                    );
                }
            } else {
                process_file(
                    input,
                    out,
                    market,
                    date,
                    Mode {
                        raw: false,
                        book: true,
                    },
                    settings,
                    sevenzip,
                )?;
            }
        }
    }
    Ok(())
}
