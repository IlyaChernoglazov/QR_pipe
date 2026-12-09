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
    sync::atomic::{AtomicUsize, Ordering},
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

/// Runs the shared (unit, symbol) job pool: jobs are claimed largest-first off
/// a single counter, so all cores stay busy even when one day has few symbols.
/// Statistics-less units enter the pool as one serial job. Returns a Summary
/// per unit, in unit order.
fn execute(
    units: &[Unit<'_>],
    scanned: Vec<(Split, i64)>,
    plan: &Arc<FeaturePlan>,
    threads: usize,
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
        b.rows
            .cmp(&a.rows)
            .then(a.unit.cmp(&b.unit))
            .then(a.symbol.cmp(&b.symbol))
    });
    let next = AtomicUsize::new(0);
    // (unit, symbol, part, label_part, summary); symbol/part are None for
    // serial units, whose write_serial already produced the unit's output.
    type Done = (
        usize,
        Option<String>,
        Option<PathBuf>,
        Option<PathBuf>,
        Summary,
    );
    let completed = std::thread::scope(|scope| -> Result<Vec<Done>> {
        let mut handles = Vec::new();
        for _ in 0..threads.min(jobs.len()) {
            let jobs = &jobs;
            let next = &next;
            handles.push(scope.spawn(move || -> Result<Vec<Done>> {
                let mut completed = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else {
                        break;
                    };
                    let unit = &units[job.unit];
                    match &job.symbol {
                        Some(symbol) => {
                            let part = unit
                                .path
                                .with_file_name(format!("symbol-{}-{i}.parquet", job.unit));
                            let label_part = (!plan.labels.is_empty()).then(|| {
                                unit.path
                                    .with_file_name(format!("labels-{}-{i}.parquet", job.unit))
                            });
                            let summary = write_serial(
                                unit.config,
                                unit.files,
                                &part,
                                plan,
                                label_part.as_deref(),
                                Some(symbol),
                            )?;
                            completed.push((
                                job.unit,
                                Some(symbol.clone()),
                                Some(part),
                                label_part,
                                summary,
                            ));
                        }
                        None => {
                            let summary = write_serial(
                                unit.config,
                                unit.files,
                                unit.path,
                                plan,
                                unit.label_path,
                                None,
                            )?;
                            completed.push((job.unit, None, None, None, summary));
                        }
                    }
                }
                Ok(completed)
            }));
        }
        let mut completed = Vec::new();
        let mut error = None;
        for handle in handles {
            match handle
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("feature worker panicked")))
            {
                Ok(parts) => completed.extend(parts),
                Err(e) => {
                    error.get_or_insert(e);
                }
            }
        }
        if let Some(e) = error {
            return Err(e);
        }
        Ok(completed)
    })?;
    let mut completed = completed;
    completed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut parts: Vec<Vec<(PathBuf, Option<PathBuf>)>> =
        (0..units.len()).map(|_| Vec::new()).collect();
    let mut summaries: Vec<Option<Summary>> = (0..units.len()).map(|_| None).collect();
    for (unit, symbol, part, label_part, result) in completed {
        if symbol.is_none() {
            summaries[unit] = Some(result);
            continue;
        }
        let summary = summaries[unit].get_or_insert_with(Summary::default);
        summary.events += result.events;
        summary.rows += result.rows;
        summary.rules.extend(result.rules.clone());
        parts[unit].push((part.unwrap(), label_part));
    }
    for (u, parts) in parts.into_iter().enumerate() {
        if parts.is_empty() {
            continue;
        }
        merge_files(
            units[u].path,
            &parts.iter().map(|(p, _)| p.clone()).collect::<Vec<_>>(),
        )?;
        let label_parts: Vec<PathBuf> = parts.iter().filter_map(|(_, l)| l.clone()).collect();
        if !label_parts.is_empty() {
            let label_out = units[u].label_path.map_or_else(
                || units[u].path.with_file_name("labels.parquet"),
                Path::to_path_buf,
            );
            merge_files(&label_out, &label_parts)?;
        }
    }
    Ok(summaries
        .into_iter()
        .map(|s| s.unwrap_or_default())
        .collect())
}

/// Parallel write over several days/units sharing one job pool.
pub(super) fn write_many(
    units: &[Unit<'_>],
    plan: &Arc<FeaturePlan>,
    threads: usize,
) -> Result<Vec<Summary>> {
    let scanned = units.iter().map(scan).collect::<Result<Vec<_>>>()?;
    execute(units, scanned, plan, threads)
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
    let mut summaries = execute(&[unit], vec![(split, total)], plan, threads)?;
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
}
