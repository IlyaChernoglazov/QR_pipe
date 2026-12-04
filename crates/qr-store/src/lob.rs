use crate::columnar::ParquetWriter;
use anyhow::{Result, ensure};
use arrow_array::{
    ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray,
    TimestampNanosecondArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use parquet::{basic::Compression, file::properties::WriterProperties};
use qr_calendar::{Calendar, InstrumentsMap, Phase, Section};
use qr_core::{Event, SpecMap, SymbolId, Symbols};
use qr_lob::{Batch, Book, Depth, Options, Top};
use qr_validate::DayReport;
use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
};
use tempfile::TempDir;

struct TopRow {
    symbol: SymbolId,
    top: Top,
}
struct SnapshotRow {
    phase: Phase,
    symbol: SymbolId,
    ts_ns: i64,
    seq: u64,
    depth: Depth,
}
struct LiRow {
    symbol: SymbolId,
    ts_ns: i64,
    seq: u64,
    cov: i64,
    ke: Vec<f64>,
    f_bid: Vec<f64>,
    f_ask: Vec<f64>,
    v_bid: Vec<f64>,
    v_ask: Vec<f64>,
}
pub struct BookWriter {
    calendar: Option<Arc<Calendar>>,
    section_map: Arc<InstrumentsMap>,
    sections: BTreeMap<SymbolId, Section>,
    warned: HashSet<(Section, i64)>,
    out: PathBuf,
    market: String,
    date: String,
    options: Options,
    books: BTreeMap<SymbolId, Book>,
    tops: Vec<TopRow>,
    snapshots: Vec<SnapshotRow>,
    li_rows: Vec<LiRow>,
    li_spec: Option<Arc<SpecMap>>,
    top_writer: ParquetWriter,
    snapshot_writer: ParquetWriter,
    li_writer: Option<ParquetWriter>,
    top_schema: Arc<Schema>,
    snapshot_schema: Arc<Schema>,
    li_schema: Option<Arc<Schema>>,
    temp: TempDir,
}
pub fn report_path(out: &Path, market: &str, date: &str) -> PathBuf {
    partition(out, "reports", market, date).join("report.json")
}
fn partition(out: &Path, kind: &str, market: &str, date: &str) -> PathBuf {
    out.join(kind)
        .join(format!("market={market}"))
        .join(format!("date={date}"))
}
fn timestamp() -> DataType {
    DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into()))
}
fn top_schema() -> Schema {
    let mut fields = vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new("ts_ns", timestamp(), false),
        Field::new("seq", DataType::UInt64, false),
    ];
    for side in ["bid", "ask"] {
        fields.push(Field::new(format!("{side}_px"), DataType::Int64, true));
        fields.push(Field::new(format!("{side}_qty"), DataType::Int64, true));
        fields.push(Field::new(format!("{side}_cnt"), DataType::UInt64, true));
    }
    fields.push(Field::new("crossed", DataType::Boolean, false));
    fields.push(Field::new("phase", DataType::Utf8, false));
    fields.push(Field::new("tradable", DataType::Boolean, false));
    with_scale(fields)
}
fn with_scale(fields: Vec<Field>) -> Schema {
    Schema::new(fields)
        .with_metadata([("price_scale".into(), qr_core::PRICE_SCALE.to_string())].into())
}
fn snapshot_schema(levels: usize) -> Schema {
    let mut fields = vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new("ts_ns", timestamp(), false),
        Field::new("seq", DataType::UInt64, false),
    ];
    for side in ["bid", "ask"] {
        for field in ["px", "qty"] {
            for n in 1..=levels {
                fields.push(Field::new(
                    format!("{side}_{field}_{n}"),
                    DataType::Int64,
                    true,
                ));
            }
        }
    }
    fields.push(Field::new("phase", DataType::Utf8, false));
    fields.push(Field::new("tradable", DataType::Boolean, false));
    with_scale(fields)
}
/// Per-packet Li ingredients: ts_ns, seq, symbol, cov plus flat f64 columns
/// ke_1..ke_D, fb_*, fa_*, vb_*, va_* (D = options.li_levels).
fn li_schema(levels: usize) -> Schema {
    let mut fields = vec![
        Field::new("ts_ns", timestamp(), false),
        Field::new("seq", DataType::UInt64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("cov", DataType::Int64, false),
    ];
    for prefix in ["ke", "fb", "fa", "vb", "va"] {
        for n in 1..=levels {
            fields.push(Field::new(
                format!("{prefix}_{n}"),
                DataType::Float64,
                false,
            ));
        }
    }
    with_scale(fields)
}
fn writer(path: &Path, schema: Arc<Schema>) -> Result<ParquetWriter> {
    let row_group_rows = (1_000_000 / schema.fields().len()).max(1);
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .set_dictionary_enabled(true)
        .set_max_row_group_size(row_group_rows)
        .build();
    ParquetWriter::new(File::create(path)?, schema, props)
}
impl BookWriter {
    pub fn new(out: &Path, market: &str, date: &str, options: Options) -> Result<Self> {
        ensure!(
            matches!(market, "stock" | "fx" | "futures"),
            "invalid market"
        );
        ensure!(
            date.len() == 10 && date.bytes().all(|c| c.is_ascii_digit() || c == b'-'),
            "invalid date"
        );
        ensure!(
            (1..=1000).contains(&options.levels),
            "levels must be in 1..=1000"
        );
        Book::new(options)?;
        fs::create_dir_all(out)?;
        let temp = tempfile::Builder::new()
            .prefix(".qr-book-")
            .tempdir_in(out)?;
        let top_schema = Arc::new(top_schema());
        let snapshot_schema = Arc::new(snapshot_schema(options.levels));
        let li_schema = (options.li_levels > 0).then(|| Arc::new(li_schema(options.li_levels)));
        let top_writer = writer(&temp.path().join("top.parquet"), top_schema.clone())?;
        let snapshot_writer = writer(
            &temp.path().join("snapshots.parquet"),
            snapshot_schema.clone(),
        )?;
        let li_writer = li_schema
            .as_ref()
            .map(|schema| writer(&temp.path().join("li.parquet"), schema.clone()))
            .transpose()?;
        Ok(Self {
            calendar: None,
            section_map: Arc::new(InstrumentsMap::builtin()),
            sections: BTreeMap::new(),
            warned: HashSet::new(),
            temp,
            out: out.into(),
            market: market.into(),
            date: date.into(),
            options,
            books: BTreeMap::new(),
            tops: Vec::new(),
            snapshots: Vec::new(),
            li_rows: Vec::new(),
            li_spec: None,
            top_writer,
            snapshot_writer,
            li_writer,
            top_schema,
            snapshot_schema,
            li_schema,
        })
    }
    pub fn with_calendar(mut self, calendar: Arc<Calendar>, map: Arc<InstrumentsMap>) -> Self {
        self.calendar = Some(calendar);
        self.section_map = map;
        self
    }
    /// Per-symbol tick sizes for the Li export (internal units = tick * 1e8).
    pub fn with_spec_map(mut self, map: Arc<SpecMap>) -> Self {
        self.li_spec = Some(map);
        self
    }
    fn phase(&mut self, symbol: SymbolId, ts_ns: i64, symbols: &Symbols) -> Result<Phase> {
        let Some(calendar) = &self.calendar else {
            return Ok(Phase::Unknown);
        };
        if !self.sections.contains_key(&symbol) {
            self.sections.insert(
                symbol,
                self.section_map
                    .section(&self.market, symbols.name(symbol))?,
            );
        }
        let section = self.sections[&symbol];
        let day = (i128::from(ts_ns) + 3 * 3600 * 1_000_000_000i128).div_euclid(86_400_000_000_000)
            as i64;
        if self.warned.contains(&(section, day)) {
            return Ok(Phase::Unknown);
        }
        match calendar.phase(section, ts_ns) {
            Ok(phase) => Ok(phase),
            Err(error) => {
                if self.warned.insert((section, day)) {
                    eprintln!("WARNING: {error} ({section:?}); phase=Unknown");
                }
                Ok(Phase::Unknown)
            }
        }
    }
    pub fn apply(&mut self, e: &Event, symbols: &Symbols) -> Result<u64> {
        if !self.books.contains_key(&e.symbol) {
            let mut options = self.options;
            if let Some(spec) = &self.li_spec {
                options.li_tick = (spec.tick(symbols.name(e.symbol)) * qr_core::PRICE_SCALE as f64)
                    .round() as i64;
            }
            self.books.insert(e.symbol, Book::new(options)?);
        }
        let phase = self.phase(e.symbol, e.ts_ns, symbols)?;
        let result = self
            .books
            .get_mut(&e.symbol)
            .unwrap()
            .apply_in_phase(e, phase)?;
        if let Some(batch) = result.completed {
            self.batch(e.symbol, batch, symbols)?;
        }
        Ok(result.flags)
    }
    fn batch(&mut self, symbol: SymbolId, batch: Batch, symbols: &Symbols) -> Result<()> {
        if let Some(li) = batch.li {
            self.li_rows.push(LiRow {
                symbol,
                ts_ns: batch.ts_ns,
                seq: batch.seq,
                cov: li.cov,
                ke: li.ke,
                f_bid: li.f_bid,
                f_ask: li.f_ask,
                v_bid: li.v_bid,
                v_ask: li.v_ask,
            });
            if self.li_rows.len() >= (65536 / (5 * self.options.li_levels + 4)).max(1) {
                self.flush_li(symbols)?;
            }
        }
        if let Some(top) = batch.top_change {
            self.tops.push(TopRow { symbol, top });
            if self.tops.len() >= 8192 {
                self.flush_tops(symbols)?;
            }
        }
        if let Some(span) = batch.snapshots {
            for i in 0..span.count {
                let ts_ns = i64::try_from(
                    i128::from(span.first_ts_ns) + i128::from(span.step_ns) * i128::from(i),
                )?;
                let phase = if self.calendar.is_some() {
                    self.phase(symbol, ts_ns, symbols)?
                } else {
                    span.phase.clone()
                };
                self.snapshots.push(SnapshotRow {
                    phase,
                    symbol,
                    ts_ns,
                    seq: span.seq,
                    depth: span.depth.clone(),
                });
                if self.snapshots.len() >= (65536 / (4 * self.options.levels + 3)).max(1) {
                    self.flush_snapshots(symbols)?;
                }
            }
        }
        Ok(())
    }
    fn flush_li(&mut self, symbols: &Symbols) -> Result<()> {
        if self.li_rows.is_empty() {
            return Ok(());
        }
        let levels = self.options.li_levels;
        let rows = &self.li_rows;
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(
                TimestampNanosecondArray::from_iter_values(rows.iter().map(|r| r.ts_ns))
                    .with_timezone("UTC"),
            ),
            Arc::new(UInt64Array::from_iter_values(rows.iter().map(|r| r.seq))),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| symbols.name(r.symbol)),
            )),
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.cov))),
        ];
        let cols: [fn(&LiRow) -> &Vec<f64>; 5] = [
            |r| &r.ke,
            |r| &r.f_bid,
            |r| &r.f_ask,
            |r| &r.v_bid,
            |r| &r.v_ask,
        ];
        for col in cols {
            for n in 0..levels {
                arrays.push(Arc::new(Float64Array::from_iter_values(
                    rows.iter().map(move |r| col(r)[n]),
                )));
            }
        }
        let schema = self.li_schema.clone().unwrap();
        self.li_writer
            .as_mut()
            .unwrap()
            .write(&RecordBatch::try_new(schema, arrays)?)?;
        self.li_rows.clear();
        Ok(())
    }
    fn flush_tops(&mut self, symbols: &Symbols) -> Result<()> {
        if self.tops.is_empty() {
            return Ok(());
        }
        let rows = &self.tops;
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| symbols.name(r.symbol)),
            )),
            Arc::new(
                TimestampNanosecondArray::from_iter_values(rows.iter().map(|r| r.top.ts_ns))
                    .with_timezone("UTC"),
            ),
            Arc::new(UInt64Array::from_iter_values(
                rows.iter().map(|r| r.top.seq),
            )),
        ];
        for bid in [true, false] {
            let quotes: Vec<_> = rows
                .iter()
                .map(|r| if bid { r.top.bid } else { r.top.ask })
                .collect();
            arrays.push(Arc::new(Int64Array::from_iter(
                quotes.iter().map(|q| q.map(|q| q.price)),
            )));
            arrays.push(Arc::new(Int64Array::from_iter(
                quotes.iter().map(|q| q.map(|q| q.qty)),
            )));
            arrays.push(Arc::new(UInt64Array::from_iter(
                quotes.iter().map(|q| q.map(|q| q.count)),
            )));
        }
        arrays.push(Arc::new(BooleanArray::from_iter(
            rows.iter().map(|r| Some(r.top.crossed)),
        )));
        arrays.push(Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.top.phase.label()),
        )));
        arrays.push(Arc::new(BooleanArray::from_iter(
            rows.iter().map(|r| Some(r.top.phase.is_tradable())),
        )));
        self.top_writer
            .write(&RecordBatch::try_new(self.top_schema.clone(), arrays)?)?;
        self.tops.clear();
        Ok(())
    }
    fn flush_snapshots(&mut self, symbols: &Symbols) -> Result<()> {
        if self.snapshots.is_empty() {
            return Ok(());
        }
        let rows = &self.snapshots;
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| symbols.name(r.symbol)),
            )),
            Arc::new(
                TimestampNanosecondArray::from_iter_values(rows.iter().map(|r| r.ts_ns))
                    .with_timezone("UTC"),
            ),
            Arc::new(UInt64Array::from_iter_values(rows.iter().map(|r| r.seq))),
        ];
        for bid in [true, false] {
            for price in [true, false] {
                for n in 0..self.options.levels {
                    arrays.push(Arc::new(Int64Array::from_iter(rows.iter().map(|r| {
                        (if bid { &r.depth.bids } else { &r.depth.asks })
                            .get(n)
                            .map(|q| if price { q.price } else { q.qty })
                    }))));
                }
            }
        }
        arrays.push(Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.phase.label()),
        )));
        arrays.push(Arc::new(BooleanArray::from_iter(
            rows.iter().map(|r| Some(r.phase.is_tradable())),
        )));
        self.snapshot_writer
            .write(&RecordBatch::try_new(self.snapshot_schema.clone(), arrays)?)?;
        self.snapshots.clear();
        Ok(())
    }
    pub fn finish(mut self, symbols: &Symbols, report: &mut DayReport) -> Result<()> {
        for id in self.books.keys().copied().collect::<Vec<_>>() {
            if let Some(batch) = self.books.get_mut(&id).unwrap().finish() {
                self.batch(id, batch, symbols)?;
            }
        }
        self.flush_tops(symbols)?;
        self.flush_snapshots(symbols)?;
        self.flush_li(symbols)?;
        report.lob = self
            .books
            .iter()
            .map(|(&id, b)| (symbols.name(id).to_owned(), b.stats()))
            .collect();
        self.top_writer.close()?;
        self.snapshot_writer.close()?;
        if let Some(writer) = self.li_writer {
            writer.close()?;
        }
        let report_temp = self.temp.path().join("report.json");
        let mut file = File::create(&report_temp)?;
        serde_json::to_writer_pretty(&mut file, report)?;
        file.write_all(b"\n")?;
        drop(file);
        let mut files = vec![
            ("top.parquet", "top_of_book", "part-0.parquet"),
            ("snapshots.parquet", "lob_snapshots", "part-0.parquet"),
            ("report.json", "reports", "report.json"),
        ];
        if self.options.li_levels > 0 {
            files.push(("li.parquet", "li_packets", "part-0.parquet"));
        }
        for (source, kind, name) in files {
            let src = self.temp.path().join(source);
            let directory = partition(&self.out, kind, &self.market, &self.date);
            fs::create_dir_all(&directory)?;
            crate::publish::publish(&src, &directory.join(name))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Array;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    fn read(path: &Path) -> Vec<RecordBatch> {
        ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap())
            .unwrap()
            .build()
            .unwrap()
            .map(|b| b.unwrap())
            .collect()
    }
    #[test]
    fn packet_exports_regular_snapshots_and_idempotence() {
        let root = tempfile::tempdir().unwrap();
        let mut symbols = Symbols::default();
        symbols.intern("X").unwrap();
        for _ in 0..2 {
            let mut writer = BookWriter::new(
                root.path(),
                "stock",
                "2022-11-02",
                Options {
                    levels: 2,
                    snapshot_ns: 10,
                    ..Options::default()
                },
            )
            .unwrap();
            for (seq, ts, id, action, side, price, volume) in [
                (1, 0, 1, 1, 'S', 100, 10),
                (2, 10, 2, 1, 'B', 101, 10),
                (3, 10, 1, 2, 'S', 100, 10),
                (4, 10, 2, 2, 'B', 101, 10),
                (5, 20, 3, 1, 'S', 99, 5),
            ] {
                let e = Event {
                    seq,
                    symbol: 0,
                    side,
                    ts_ns: ts,
                    order_id: id,
                    action,
                    price,
                    volume,
                    trade_id: None,
                    trade_price: None,
                    system: None,
                    flags: 0,
                    line: seq,
                };
                writer.apply(&e, &symbols).unwrap();
            }
            let mut report = DayReport::default();
            writer.finish(&symbols, &mut report).unwrap();
            assert_eq!(report.lob["X"].snapshot_rows, 3);
            assert_eq!(report.lob["X"].crossed_batches, 0);
        }
        let tops = read(
            &partition(root.path(), "top_of_book", "stock", "2022-11-02").join("part-0.parquet"),
        );
        assert_eq!(tops.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
        let batch = &tops[0];
        let crossed = batch
            .column_by_name("crossed")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        assert!(!(0..batch.num_rows()).any(|i| crossed.value(i)));
        let ask = batch
            .column_by_name("ask_px")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(ask.value(0), 100);
        assert!(ask.is_null(1));
        assert_eq!(ask.value(2), 99);
        let snapshots = read(
            &partition(root.path(), "lob_snapshots", "stock", "2022-11-02").join("part-0.parquet"),
        );
        let batch = &snapshots[0];
        let ts = batch
            .column_by_name("ts_ns")
            .unwrap()
            .as_any()
            .downcast_ref::<TimestampNanosecondArray>()
            .unwrap();
        assert_eq!(ts.values().as_ref(), &[0, 10, 20]);
        let qty = batch
            .column_by_name("ask_qty_1")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(qty.value(0), 10);
        assert!(qty.is_null(1));
        assert_eq!(qty.value(2), 5);
        assert_eq!(batch.column_by_name("ask_px_2").unwrap().null_count(), 3);
    }
    #[test]
    fn empty_and_invalid_options() {
        let root = tempfile::tempdir().unwrap();
        let symbols = Symbols::default();
        let mut report = DayReport::default();
        BookWriter::new(root.path(), "fx", "2022-11-02", Options::default())
            .unwrap()
            .finish(&symbols, &mut report)
            .unwrap();
        assert!(report.lob.is_empty());
        let tops =
            read(&partition(root.path(), "top_of_book", "fx", "2022-11-02").join("part-0.parquet"));
        assert!(tops.is_empty());
        assert!(
            BookWriter::new(
                root.path(),
                "fx",
                "2022-11-02",
                Options {
                    levels: 0,
                    ..Options::default()
                }
            )
            .is_err()
        );
    }

    #[test]
    fn calendar_phases_on_packets_and_idle_snapshot_ticks() {
        let root = tempfile::tempdir().unwrap();
        let mut symbols = Symbols::default();
        symbols.intern("SiZ5").unwrap();
        let calendar = Calendar::from_reader(flate2::read::GzDecoder::new(
            &include_bytes!("../../../tests/fixtures/moex_schedule.json.gz")[..],
        ))
        .unwrap();
        let base = chrono::NaiveDate::from_ymd_opt(2025, 11, 5)
            .unwrap()
            .and_hms_opt(10, 59, 0)
            .unwrap()
            .and_utc()
            .timestamp_nanos_opt()
            .unwrap();
        let mut writer = BookWriter::new(
            root.path(),
            "futures",
            "2025-11-05",
            Options {
                levels: 1,
                snapshot_ns: 60_000_000_000,
                ..Options::default()
            },
        )
        .unwrap()
        .with_calendar(Arc::new(calendar), Arc::new(InstrumentsMap::builtin()));
        for (seq, minutes, id, action, side, price) in [
            (1, 0, 1, 1, 'B', 100),
            (2, 0, 2, 1, 'S', 90),
            (3, 2, 3, 1, 'S', 110),
            (4, 7, 1, 0, 'B', 100),
        ] {
            let e = Event {
                seq,
                symbol: 0,
                side,
                ts_ns: base + minutes * 60_000_000_000,
                order_id: id,
                action,
                price,
                volume: 10,
                trade_id: None,
                trade_price: None,
                system: None,
                flags: 0,
                line: seq,
            };
            writer.apply(&e, &symbols).unwrap();
        }
        let mut report = DayReport::default();
        writer.finish(&symbols, &mut report).unwrap();
        assert_eq!(report.lob["SiZ5"].crossed_continuous_batches, 1);
        assert_eq!(report.lob["SiZ5"].crossed_by_phase["clearing"], 1);
        let batches = read(
            &partition(root.path(), "lob_snapshots", "futures", "2025-11-05")
                .join("part-0.parquet"),
        );
        let batch = &batches[0];
        assert_eq!(batch.num_rows(), 8);
        let phase = batch
            .column_by_name("phase")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let tradable = batch
            .column_by_name("tradable")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        for i in 0..8 {
            assert_eq!(
                phase.value(i),
                if (1..6).contains(&i) {
                    "clearing"
                } else {
                    "continuous:main"
                }
            );
            assert_eq!(tradable.value(i), !(1..6).contains(&i));
        }
        let tops = read(
            &partition(root.path(), "top_of_book", "futures", "2025-11-05").join("part-0.parquet"),
        );
        assert_eq!(
            tops[0]
                .column_by_name("phase")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            "continuous:main"
        );
    }
}
