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

pub(super) fn write(
    config: &Config,
    files: &[PathBuf],
    path: &Path,
    plan: &Arc<FeaturePlan>,
    threads: usize,
) -> Result<Option<Summary>> {
    let mut jobs = BTreeMap::<String, i64>::new();
    let mut previous = String::new();
    for file in files {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(file)?)?;
        let index = builder.schema().index_of("symbol")?;
        for group in builder.metadata().row_groups() {
            let Some(stats) = group.column(index).statistics() else {
                return Ok(None);
            };
            if !stats.min_is_exact() || !stats.max_is_exact() {
                return Ok(None);
            }
            let (Some(min), Some(max)) = (stats.min_bytes_opt(), stats.max_bytes_opt()) else {
                return Ok(None);
            };
            if min != max {
                return Ok(None);
            }
            let name = std::str::from_utf8(min)?;
            ensure!(
                previous.as_str() <= name,
                "raw events must be sorted by symbol"
            );
            previous = name.into();
            if config.symbols.as_ref().is_none_or(|s| s.contains(name)) {
                *jobs.entry(name.into()).or_default() += group.num_rows();
            }
        }
    }
    if jobs.is_empty() {
        return Ok(None);
    }
    let mut jobs: Vec<_> = jobs.into_iter().collect();
    jobs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let next = AtomicUsize::new(0);
    let parts = std::thread::scope(|scope| -> Result<Vec<_>> {
        let mut handles = Vec::new();
        for _ in 0..threads.min(jobs.len()) {
            handles.push(scope.spawn(|| -> Result<Vec<_>> {
                let mut completed = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((symbol, _)) = jobs.get(i) else {
                        break;
                    };
                    let part = path.with_file_name(format!("symbol-{i}.parquet"));
                    let label_part = (!plan.labels.is_empty())
                        .then(|| path.with_file_name(format!("labels-{i}.parquet")));
                    let summary = write_serial(
                        config,
                        files,
                        &part,
                        plan,
                        label_part.as_deref(),
                        Some(symbol),
                    )?;
                    completed.push((symbol.clone(), part, label_part, summary));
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
    let mut parts = parts;
    parts.sort_by(|a, b| a.0.cmp(&b.0));
    let mut summary = Summary::default();
    let mut label_parts = Vec::new();
    for (_, _part, label_part, result) in &parts {
        summary.events += result.events;
        summary.rows += result.rows;
        summary.rules.extend(result.rules.clone());
        if let Some(lp) = label_part {
            label_parts.push(lp.clone());
        }
    }
    merge_files(
        path,
        &parts
            .iter()
            .map(|(_, p, _, _)| p.clone())
            .collect::<Vec<_>>(),
    )?;
    if !label_parts.is_empty() {
        let label_out = path.with_file_name("labels.parquet");
        merge_files(&label_out, &label_parts)?;
    }
    Ok(Some(summary))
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
        let mut symbols = Symbols::default();
        let mut sorter = qr_store::Sorter::new(root).unwrap();
        let mut validator = qr_validate::Validator::new(true, "futures", "2025-01-03");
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
            .write_day(root, "futures", "2025-01-03", &symbols, &validator)
            .unwrap();
        Config {
            store: root.into(),
            market: "futures".into(),
            date: chrono::NaiveDate::from_ymd_opt(2025, 1, 3).unwrap(),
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
}
