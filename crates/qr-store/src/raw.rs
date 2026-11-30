use anyhow::{Context, Result, bail, ensure};
use arrow_array::{
    Array, DictionaryArray, Int32Array, Int64Array, RecordBatch, StringArray,
    TimestampNanosecondArray, UInt64Array, types::Int32Type,
};
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use qr_core::{Event, Symbols};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap, VecDeque},
    fs::{self, File},
    path::{Path, PathBuf},
};

#[derive(Debug)]
pub struct RawDay {
    pub market: String,
    pub date: String,
    pub files: Vec<PathBuf>,
    pub report: PathBuf,
}
pub fn discover(path: &Path) -> Result<Vec<RawDay>> {
    fn visit(path: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
        let meta = fs::symlink_metadata(path)?;
        if meta.is_dir() {
            for entry in fs::read_dir(path)? {
                let entry = entry?;
                if !entry.file_name().to_string_lossy().starts_with('.') {
                    visit(&entry.path(), files)?;
                }
            }
        } else if meta.is_file() && path.extension().is_some_and(|s| s == "parquet") {
            files.push(path.into());
        }
        Ok(())
    }
    let mut files = Vec::new();
    visit(path, &mut files)?;
    files.sort();
    ensure!(
        !files.is_empty(),
        "no raw_events Parquet files in {}",
        path.display()
    );
    let mut days: BTreeMap<(String, String), RawDay> = BTreeMap::new();
    for file in files {
        let date_dir = file.parent().context("missing date partition")?;
        let market_dir = date_dir.parent().context("missing market partition")?;
        let raw_dir = market_dir
            .parent()
            .context("missing raw_events directory")?;
        ensure!(
            raw_dir.file_name().is_some_and(|s| s == "raw_events"),
            "expected raw_events/market=.../date=.../part-*.parquet: {}",
            file.display()
        );
        let date = date_dir
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_prefix("date="))
            .context("missing date partition")?
            .to_owned();
        let market = market_dir
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_prefix("market="))
            .context("missing market partition")?
            .to_owned();
        let report = super::lob::report_path(
            raw_dir.parent().context("missing store root")?,
            &market,
            &date,
        );
        days.entry((market.clone(), date.clone()))
            .or_insert_with(|| RawDay {
                market,
                date,
                files: Vec::new(),
                report,
            })
            .files
            .push(file);
    }
    Ok(days.into_values().collect())
}
fn column<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> Result<&'a T> {
    batch
        .column_by_name(name)
        .with_context(|| format!("missing column {name}"))?
        .as_any()
        .downcast_ref::<T>()
        .with_context(|| format!("wrong type for {name}"))
}
fn text(array: &dyn Array, row: usize) -> Result<Option<&str>> {
    if array.is_null(row) {
        return Ok(None);
    }
    if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
        return Ok(Some(a.value(row)));
    }
    if let Some(a) = array.as_any().downcast_ref::<DictionaryArray<Int32Type>>() {
        let values = a
            .values()
            .as_any()
            .downcast_ref::<StringArray>()
            .context("non-string dictionary")?;
        return Ok(Some(values.value(a.keys().value(row) as usize)));
    }
    bail!("expected UTF-8 or int32 dictionary string")
}
/// Streams normalized QR raw Parquet in stored order. No day-sized collection.
pub fn replay(
    files: &[PathBuf],
    symbols: &mut Symbols,
    apply: impl FnMut(Event, &Symbols) -> Result<()>,
) -> Result<u64> {
    replay_symbol(files, symbols, None, apply)
}
/// Replay a selected symbol, pruning nonmatching row groups when statistics exist.
pub fn replay_symbol(
    files: &[PathBuf],
    symbols: &mut Symbols,
    selected: Option<&str>,
    mut apply: impl FnMut(Event, &Symbols) -> Result<()>,
) -> Result<u64> {
    let mut rows = 0;
    for file in files {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(file)?)?;
        let index = builder.schema().index_of("symbol")?;
        let groups = builder
            .metadata()
            .row_groups()
            .iter()
            .enumerate()
            .filter_map(|(i, group)| {
                let keep = selected.is_none_or(|name| {
                    group.column(index).statistics().is_none_or(|stats| {
                        stats
                            .min_bytes_opt()
                            .is_none_or(|min| min <= name.as_bytes())
                            && stats
                                .max_bytes_opt()
                                .is_none_or(|max| max >= name.as_bytes())
                    })
                });
                keep.then_some(i)
            })
            .collect();
        let reader = builder
            .with_row_groups(groups)
            .with_batch_size(65536)
            .build()?;
        for batch in reader {
            let mut events = VecDeque::new();
            decode(&batch?, symbols, &mut events)?;
            for e in events {
                if selected.is_some_and(|wanted| wanted != symbols.name(e.symbol)) {
                    continue;
                }
                apply(e, symbols)?;
                rows += 1;
            }
        }
    }
    Ok(rows)
}
fn decode(batch: &RecordBatch, symbols: &mut Symbols, out: &mut VecDeque<Event>) -> Result<()> {
    let seq = column::<UInt64Array>(batch, "seq")?;
    let ts = column::<TimestampNanosecondArray>(batch, "ts_ns")?;
    let id = column::<UInt64Array>(batch, "order_id")?;
    let action = column::<Int32Array>(batch, "action")?;
    let price = column::<Int64Array>(batch, "price")?;
    let volume = column::<Int64Array>(batch, "volume")?;
    let trade = column::<UInt64Array>(batch, "trade_id")?;
    let trade_price = column::<Int64Array>(batch, "trade_price")?;
    let flags = column::<UInt64Array>(batch, "flags")?;
    let symbol = batch.column_by_name("symbol").context("missing symbol")?;
    let side = batch.column_by_name("side").context("missing side")?;
    let system = batch.column_by_name("system").context("missing system")?;
    for row in 0..batch.num_rows() {
        let name = text(symbol.as_ref(), row)?.context("null symbol")?;
        let symbol = symbols.intern(name)?;
        out.push_back(Event {
            seq: seq.value(row),
            symbol,
            side: text(side.as_ref(), row)?
                .and_then(|s| s.chars().next())
                .unwrap_or('\0'),
            ts_ns: ts.value(row),
            order_id: id.value(row),
            action: action.value(row),
            price: price.value(row),
            volume: volume.value(row),
            trade_id: (!trade.is_null(row)).then(|| trade.value(row)),
            trade_price: (!trade_price.is_null(row)).then(|| trade_price.value(row)),
            flags: flags.value(row),
            system: text(system.as_ref(), row)?.and_then(|s| s.chars().next()),
            line: seq.value(row),
        });
    }
    Ok(())
}
/// Replays stored raw Parquet in the original cross-symbol sequence order.
/// Each row group holds one symbol and is sequence-ordered by construction,
/// so a k-way merge across row groups restores the order events were
/// observed in. Memory is bounded by one decoded batch per row group.
pub fn replay_ordered(
    files: &[PathBuf],
    symbols: &mut Symbols,
    mut apply: impl FnMut(Event, &Symbols) -> Result<()>,
) -> Result<u64> {
    struct Cursor {
        batches: ParquetRecordBatchReader,
        queue: VecDeque<Event>,
    }
    fn fill(cursor: &mut Cursor, symbols: &mut Symbols) -> Result<()> {
        while cursor.queue.is_empty() {
            let Some(batch) = cursor.batches.next() else {
                return Ok(());
            };
            decode(&batch?, symbols, &mut cursor.queue)?;
        }
        Ok(())
    }
    let mut cursors = Vec::new();
    for file in files {
        let groups = ParquetRecordBatchReaderBuilder::try_new(File::open(file)?)?
            .metadata()
            .num_row_groups();
        for group in 0..groups {
            let batches = ParquetRecordBatchReaderBuilder::try_new(File::open(file)?)?
                .with_row_groups(vec![group])
                .with_batch_size(65_536)
                .build()?;
            cursors.push(Cursor {
                batches,
                queue: VecDeque::new(),
            });
        }
    }
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    for (i, cursor) in cursors.iter_mut().enumerate() {
        fill(cursor, symbols)?;
        if let Some(e) = cursor.queue.front() {
            heap.push(Reverse((e.seq, i)));
        }
    }
    let mut rows = 0;
    while let Some(Reverse((_, i))) = heap.pop() {
        let event = cursors[i]
            .queue
            .pop_front()
            .context("missing cursor head")?;
        apply(event, symbols)?;
        rows += 1;
        let cursor = &mut cursors[i];
        fill(cursor, symbols)?;
        if let Some(e) = cursor.queue.front() {
            heap.push(Reverse((e.seq, i)));
        }
    }
    Ok(rows)
}
