use anyhow::{Context, Result, ensure};
use arrow_array::{
    ArrayRef, Int32Array, Int64Array, RecordBatch, UInt64Array,
    builder::{StringBuilder, StringDictionaryBuilder},
    types::Int32Type,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use columnar::ParquetWriter;
use parquet::{basic::Compression, file::properties::WriterProperties};
use qr_core::{Event, Symbols};
use qr_validate::{DayReport, Validator};
use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
};
use tempfile::TempDir;

mod columnar;
pub mod lob;
mod publish;
pub use publish::publish as publish_file;
pub mod raw;

const RUN_ROWS: usize = 100_000;
const MERGE_FAN_IN: usize = 64;
const BATCH_ROWS: usize = 65_536;
const RUN_BLOCK_ROWS: usize = 4096;
const ROW_GROUP_ROWS: usize = 1_000_000;

/// Bounded event buffer, on-disk sorted runs and bounded fan-in merge.
pub struct Sorter {
    temp: TempDir,
    buffer: Vec<(u32, Event)>,
    runs: Vec<PathBuf>,
    next_run: u64,
    limit: usize,
}
impl Sorter {
    pub fn new(out: &Path) -> Result<Self> {
        fs::create_dir_all(out)?;
        Ok(Self {
            temp: tempfile::Builder::new()
                .prefix(".qr-ingest-")
                .tempdir_in(out)?,
            buffer: Vec::new(),
            runs: Vec::new(),
            next_run: 0,
            limit: RUN_ROWS,
        })
    }
    pub fn push(&mut self, e: Event, symbols: &Symbols) -> Result<()> {
        self.push_ranked(e, 0, symbols)
    }
    /// Rank orders event chunks from different origins inside one day:
    /// a partition adopted from another source is pushed at rank 0 and the
    /// current source's own stream at rank 1, preserving chronological order.
    pub fn push_ranked(&mut self, e: Event, rank: u32, symbols: &Symbols) -> Result<()> {
        self.buffer.push((rank, e));
        if self.buffer.len() >= self.limit {
            self.flush(symbols)?;
        }
        Ok(())
    }
    fn path(&mut self) -> PathBuf {
        let p = self.temp.path().join(format!("run-{}", self.next_run));
        self.next_run += 1;
        p
    }
    fn flush(&mut self, symbols: &Symbols) -> Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        self.buffer.sort_unstable_by(|a, b| {
            (symbols.name(a.1.symbol), a.0, a.1.seq, a.1.line).cmp(&(
                symbols.name(b.1.symbol),
                b.0,
                b.1.seq,
                b.1.line,
            ))
        });
        let path = self.path();
        let mut writer = BufWriter::new(File::create(&path)?);
        for chunk in self.buffer.chunks(RUN_BLOCK_ROWS) {
            write_run_block(&mut writer, chunk)?;
        }
        self.buffer.clear();
        writer.flush()?;
        self.runs.push(path);
        Ok(())
    }
    fn compact(&mut self, symbols: &Symbols) -> Result<()> {
        while self.runs.len() > MERGE_FAN_IN {
            let old = std::mem::take(&mut self.runs);
            for chunk in old.chunks(MERGE_FAN_IN) {
                let path = self.path();
                let mut writer = BufWriter::new(File::create(&path)?);
                let mut merge = Merge::new(chunk, symbols)?;
                let mut block = Vec::with_capacity(RUN_BLOCK_ROWS);
                while let Some(e) = merge.next()? {
                    block.push(e);
                    if block.len() == RUN_BLOCK_ROWS {
                        write_run_block(&mut writer, &block)?;
                        block.clear();
                    }
                }
                if !block.is_empty() {
                    write_run_block(&mut writer, &block)?;
                }
                writer.flush()?;
                drop(writer);
                drop(merge);
                for input in chunk {
                    fs::remove_file(input)?;
                }
                self.runs.push(path);
            }
        }
        Ok(())
    }
    pub fn write_day(
        mut self,
        out: &Path,
        market: &str,
        date: &str,
        symbols: &Symbols,
        validator: &Validator,
    ) -> Result<PathBuf> {
        ensure!(
            matches!(market, "stock" | "fx" | "futures"),
            "invalid market"
        );
        ensure!(
            date.len() == 10 && date.bytes().all(|b| b.is_ascii_digit() || b == b'-'),
            "invalid date"
        );
        self.flush(symbols)?;
        self.compact(symbols)?;
        let directory = out
            .join("raw_events")
            .join(format!("market={market}"))
            .join(format!("date={date}"));
        let reports = out
            .join("reports")
            .join(format!("market={market}"))
            .join(format!("date={date}"));
        fs::create_dir_all(&directory)?;
        fs::create_dir_all(&reports)?;
        let parquet_temp = self.temp.path().join("events.parquet");
        let schema = Arc::new(schema());
        let properties = WriterProperties::builder()
            .set_compression(Compression::ZSTD(Default::default()))
            .set_dictionary_enabled(true)
            .set_max_row_group_size(ROW_GROUP_ROWS)
            .build();
        let mut writer =
            ParquetWriter::new(File::create(&parquet_temp)?, schema.clone(), properties)?;
        let mut merge = Merge::new(&self.runs, symbols)?;
        let mut buffer = Vec::with_capacity(BATCH_ROWS);
        let mut current_symbol = None;
        let mut group_rows = 0;
        while let Some((_, mut e)) = merge.next()? {
            if current_symbol.is_some_and(|s| s != e.symbol) || group_rows == ROW_GROUP_ROWS {
                write_batch(&mut writer, &mut buffer, symbols, schema.clone())?;
                writer.flush()?;
                group_rows = 0;
            }
            current_symbol = Some(e.symbol);
            e.flags |= validator.trade_flags(&e);
            buffer.push(e);
            group_rows += 1;
            if buffer.len() == BATCH_ROWS {
                write_batch(&mut writer, &mut buffer, symbols, schema.clone())?;
            }
        }
        write_batch(&mut writer, &mut buffer, symbols, schema)?;
        writer.close()?;
        drop(merge);
        let report_temp = self.temp.path().join("report.json");
        let mut report_file = File::create(&report_temp)?;
        serde_json::to_writer_pretty(&mut report_file, &validator.report)?;
        report_file.write_all(b"\n")?;
        drop(report_file);
        publish::publish(&parquet_temp, &directory.join("part-0.parquet"))?;
        let report_path = reports.join("report.json");
        publish::publish(&report_temp, &report_path)?;
        Ok(report_path)
    }
}
type MergeKey = Reverse<(Arc<str>, u32, u64, u64, usize)>;
fn write_run_block(writer: &mut impl Write, events: &[(u32, Event)]) -> Result<()> {
    let bytes = bincode::serialize(events)?;
    writer.write_all(&(bytes.len() as u64).to_le_bytes())?;
    writer.write_all(&bytes)?;
    Ok(())
}
struct RunReader {
    reader: BufReader<File>,
    events: std::vec::IntoIter<(u32, Event)>,
    bytes: Vec<u8>,
}
impl RunReader {
    fn next(&mut self) -> Result<Option<(u32, Event)>> {
        if let Some(event) = self.events.next() {
            return Ok(Some(event));
        }
        if self.reader.fill_buf()?.is_empty() {
            return Ok(None);
        }
        let mut size = [0; 8];
        self.reader.read_exact(&mut size)?;
        let size = usize::try_from(u64::from_le_bytes(size))?;
        ensure!(
            size <= RUN_BLOCK_ROWS * 256,
            "invalid sorted-run block size"
        );
        self.bytes.resize(size, 0);
        self.reader.read_exact(&mut self.bytes)?;
        let events: Vec<(u32, Event)> =
            bincode::deserialize(&self.bytes).context("read sorted block")?;
        ensure!(
            !events.is_empty() && events.len() <= RUN_BLOCK_ROWS,
            "invalid sorted-run block"
        );
        self.events = events.into_iter();
        Ok(self.events.next())
    }
}
struct Merge {
    readers: Vec<RunReader>,
    heads: Vec<Option<(u32, Event)>>,
    names: Vec<Arc<str>>,
    heap: BinaryHeap<MergeKey>,
}
impl Merge {
    fn new(paths: &[PathBuf], symbols: &Symbols) -> Result<Self> {
        let readers = paths
            .iter()
            .map(|p| {
                Ok(RunReader {
                    reader: BufReader::new(File::open(p)?),
                    events: Vec::new().into_iter(),
                    bytes: Vec::new(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut merge = Self {
            readers,
            heads: vec![None; paths.len()],
            names: symbols
                .names()
                .iter()
                .map(|s| Arc::from(s.as_str()))
                .collect(),
            heap: BinaryHeap::new(),
        };
        for i in 0..paths.len() {
            merge.refill(i)?;
        }
        Ok(merge)
    }
    fn refill(&mut self, i: usize) -> Result<()> {
        let Some(e) = self.readers[i].next()? else {
            return Ok(());
        };
        let name = self.names.get(e.1.symbol as usize).with_context(|| {
            format!(
                "event symbol id {} missing from symbol table ({} known); corrupt sorted run",
                e.1.symbol,
                self.names.len()
            )
        })?;
        self.heap.push(Reverse((
            name.clone(),
            e.0,
            e.1.seq,
            e.1.line,
            i,
        )));
        self.heads[i] = Some(e);
        Ok(())
    }
    fn next(&mut self) -> Result<Option<(u32, Event)>> {
        let Some(Reverse((_, _, _, _, i))) = self.heap.pop() else {
            return Ok(None);
        };
        let e = self.heads[i].take();
        self.refill(i)?;
        Ok(e)
    }
}
fn schema() -> Schema {
    Schema::new(vec![
        Field::new("seq", DataType::UInt64, false),
        Field::new(
            "symbol",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            false,
        ),
        Field::new("side", DataType::Utf8, false),
        Field::new(
            "ts_ns",
            DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
            false,
        ),
        Field::new("order_id", DataType::UInt64, false),
        Field::new("action", DataType::Int32, false),
        Field::new("price", DataType::Int64, false),
        Field::new("volume", DataType::Int64, false),
        Field::new("trade_id", DataType::UInt64, true),
        Field::new("trade_price", DataType::Int64, true),
        Field::new("flags", DataType::UInt64, false),
        Field::new("system", DataType::Utf8, true),
    ])
    .with_metadata(
        [
            ("price_scale".into(), qr_core::PRICE_SCALE.to_string()),
            ("format".into(), "MOEX Type A".into()),
        ]
        .into(),
    )
}
fn write_batch(
    writer: &mut ParquetWriter,
    events: &mut Vec<Event>,
    symbols: &Symbols,
    schema: Arc<Schema>,
) -> Result<()> {
    if events.is_empty() {
        return Ok(());
    }
    let mut dictionary = StringDictionaryBuilder::<Int32Type>::new();
    for e in events.iter() {
        dictionary.append(symbols.name(e.symbol))?;
    }
    let mut sides = StringBuilder::new();
    let mut systems = StringBuilder::new();
    let mut utf8 = [0; 4];
    for e in events.iter() {
        sides.append_value(e.side.encode_utf8(&mut utf8));
        match e.system {
            Some(c) => systems.append_value(c.encode_utf8(&mut utf8)),
            None => systems.append_null(),
        }
    }
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from_iter_values(events.iter().map(|e| e.seq))),
        Arc::new(dictionary.finish()),
        Arc::new(sides.finish()),
        Arc::new(
            arrow_array::TimestampNanosecondArray::from_iter_values(events.iter().map(|e| e.ts_ns))
                .with_timezone("UTC"),
        ),
        Arc::new(UInt64Array::from_iter_values(
            events.iter().map(|e| e.order_id),
        )),
        Arc::new(Int32Array::from_iter_values(
            events.iter().map(|e| e.action),
        )),
        Arc::new(Int64Array::from_iter_values(events.iter().map(|e| e.price))),
        Arc::new(Int64Array::from_iter_values(
            events.iter().map(|e| e.volume),
        )),
        Arc::new(UInt64Array::from_iter(events.iter().map(|e| e.trade_id))),
        Arc::new(Int64Array::from_iter(events.iter().map(|e| e.trade_price))),
        Arc::new(UInt64Array::from_iter_values(
            events.iter().map(|e| e.flags),
        )),
        Arc::new(systems.finish()),
    ];
    writer.write(&RecordBatch::try_new(schema, arrays)?)?;
    events.clear();
    Ok(())
}
pub fn read_report(path: &Path) -> Result<DayReport> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    #[test]
    fn sorted_run_blocks_and_corruption() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("run");
        let event = Event {
            seq: 1,
            symbol: 0,
            side: 'B',
            ts_ns: 0,
            order_id: 1,
            action: 1,
            price: 1,
            volume: 1,
            trade_id: None,
            trade_price: None,
            flags: 0,
            system: None,
            line: 2,
        };
        let mut bytes = Vec::new();
        let events = vec![(0u32, event); RUN_BLOCK_ROWS + 1];
        for chunk in events.chunks(RUN_BLOCK_ROWS) {
            write_run_block(&mut bytes, chunk).unwrap();
        }
        fs::write(&path, bytes).unwrap();
        let mut reader = RunReader {
            reader: BufReader::new(File::open(&path).unwrap()),
            events: Vec::new().into_iter(),
            bytes: Vec::new(),
        };
        for event in events {
            assert_eq!(reader.next().unwrap(), Some(event));
        }
        assert!(reader.next().unwrap().is_none());
        drop(reader);
        for bytes in [
            vec![0; 4],
            u64::MAX.to_le_bytes().to_vec(),
            1u64.to_le_bytes().to_vec(),
        ] {
            fs::write(&path, bytes).unwrap();
            let mut reader = RunReader {
                reader: BufReader::new(File::open(&path).unwrap()),
                events: Vec::new().into_iter(),
                bytes: Vec::new(),
            };
            assert!(reader.next().is_err());
        }
    }
    #[test]
    fn external_merge_parquet_and_overwrite() {
        let root = tempfile::tempdir().unwrap();
        for _ in 0..2 {
            let mut symbols = Symbols::default();
            let z = symbols.intern("Z").unwrap();
            let a = symbols.intern("A").unwrap();
            let mut v = Validator::new(true, "stock", "2022-11-02");
            let mut sort = Sorter::new(root.path()).unwrap();
            sort.limit = 1;
            for seq in 1..=130 {
                let mut e = Event {
                    seq,
                    symbol: if seq % 2 == 0 { a } else { z },
                    side: 'B',
                    ts_ns: seq as i64,
                    order_id: seq,
                    action: 2,
                    price: 0,
                    volume: 1,
                    trade_id: Some(seq),
                    trade_price: Some(10),
                    flags: 0,
                    system: None,
                    line: seq + 1,
                };
                v.observe(&mut e, &symbols);
                sort.push(e, &symbols).unwrap();
            }
            v.finish();
            let report = sort
                .write_day(root.path(), "stock", "2022-11-02", &symbols, &v)
                .unwrap();
            assert_eq!(read_report(&report).unwrap().rows, 130);
        }
        let file = File::open(
            root.path()
                .join("raw_events/market=stock/date=2022-11-02/part-0.parquet"),
        )
        .unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        assert_eq!(builder.metadata().num_row_groups(), 2);
        assert_eq!(builder.metadata().row_group(0).num_rows(), 65);
        let batches = builder
            .build()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let mut seqs = Vec::new();
        for batch in batches {
            let seq = batch
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            let flags = batch
                .column(10)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            for i in 0..batch.num_rows() {
                seqs.push(seq.value(i));
                assert_ne!(flags.value(i) & qr_core::flags::TRADE_SINGLE, 0);
            }
        }
        assert_eq!(seqs[..65], (2..=130).step_by(2).collect::<Vec<_>>());
        assert_eq!(seqs[65..], (1..130).step_by(2).collect::<Vec<_>>());
    }
    #[test]
    fn empty_and_bad_destination() {
        let root = tempfile::tempdir().unwrap();
        let symbols = Symbols::default();
        let v = Validator::new(false, "fx", "2022-11-02");
        let report = Sorter::new(root.path())
            .unwrap()
            .write_day(root.path(), "fx", "2022-11-02", &symbols, &v)
            .unwrap();
        assert_eq!(read_report(&report).unwrap().rows, 0);
        let file = root.path().join("file");
        File::create(&file).unwrap();
        assert!(Sorter::new(&file).is_err());
    }
}
