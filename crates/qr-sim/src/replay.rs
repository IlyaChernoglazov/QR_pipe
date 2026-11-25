use anyhow::{Context, Result, ensure};
use arrow_array::{
    Array, DictionaryArray, Int32Array, Int64Array, RecordBatch, StringArray,
    TimestampNanosecondArray, UInt64Array, types::Int32Type,
};
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use qr_core::Event;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap},
    fs::File,
    path::PathBuf,
};

fn string(array: &dyn Array, row: usize) -> Result<&str> {
    if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
        return Ok(a.value(row));
    }
    let a = array
        .as_any()
        .downcast_ref::<DictionaryArray<Int32Type>>()
        .context("expected UTF8 dictionary")?;
    Ok(a.values()
        .as_any()
        .downcast_ref::<StringArray>()
        .context("expected string values")?
        .value(a.keys().value(row) as usize))
}
fn col<'a, T: 'static>(b: &'a RecordBatch, name: &str) -> Result<&'a T> {
    b.column_by_name(name)
        .with_context(|| format!("missing {name}"))?
        .as_any()
        .downcast_ref()
        .with_context(|| format!("invalid type {name}"))
}
struct Stream {
    symbol: String,
    id: u32,
    files: std::vec::IntoIter<PathBuf>,
    reader: Option<ParquetRecordBatchReader>,
    batch: Option<RecordBatch>,
    row: usize,
    last: Option<u64>,
}
impl Stream {
    fn next(&mut self) -> Result<Option<Event>> {
        loop {
            if let Some(b) = &self.batch {
                while self.row < b.num_rows() {
                    let r = self.row;
                    self.row += 1;
                    if string(
                        b.column_by_name("symbol")
                            .context("missing symbol")?
                            .as_ref(),
                        r,
                    )? != self.symbol
                    {
                        continue;
                    }
                    let seq = col::<UInt64Array>(b, "seq")?.value(r);
                    ensure!(
                        self.last.is_none_or(|last| seq > last),
                        "non-increasing seq for {}",
                        self.symbol
                    );
                    self.last = Some(seq);
                    let trade = col::<UInt64Array>(b, "trade_id")?;
                    let px = col::<Int64Array>(b, "trade_price")?;
                    return Ok(Some(Event {
                        seq,
                        symbol: self.id,
                        ts_ns: col::<TimestampNanosecondArray>(b, "ts_ns")?.value(r),
                        side: string(
                            b.column_by_name("side").context("missing side")?.as_ref(),
                            r,
                        )?
                        .chars()
                        .next()
                        .unwrap_or('\0'),
                        order_id: col::<UInt64Array>(b, "order_id")?.value(r),
                        action: col::<Int32Array>(b, "action")?.value(r),
                        price: col::<Int64Array>(b, "price")?.value(r),
                        volume: col::<Int64Array>(b, "volume")?.value(r),
                        trade_id: (!trade.is_null(r)).then(|| trade.value(r)),
                        trade_price: (!px.is_null(r)).then(|| px.value(r)),
                        flags: 0,
                        system: None,
                        line: seq,
                    }));
                }
            }
            if let Some(reader) = &mut self.reader
                && let Some(batch) = reader.next()
            {
                self.batch = Some(batch?);
                self.row = 0;
                continue;
            }
            let Some(file) = self.files.next() else {
                return Ok(None);
            };
            let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(file)?)?;
            let index = builder.schema().index_of("symbol")?;
            let groups = builder
                .metadata()
                .row_groups()
                .iter()
                .enumerate()
                .filter_map(|(i, g)| {
                    let keep = g.column(index).statistics().is_none_or(|s| {
                        s.min_bytes_opt()
                            .is_none_or(|min| min <= self.symbol.as_bytes())
                            && s.max_bytes_opt()
                                .is_none_or(|max| max >= self.symbol.as_bytes())
                    });
                    keep.then_some(i)
                })
                .collect();
            self.reader = Some(
                builder
                    .with_row_groups(groups)
                    .with_batch_size(1024)
                    .build()?,
            );
            self.batch = None;
        }
    }
}
fn key(event: &Event, rank: usize, stream: usize, multi: bool) -> (u64, u64, u64, usize) {
    if multi {
        (
            (event.ts_ns as u64) ^ (1u64 << 63),
            rank as u64,
            event.seq,
            stream,
        )
    } else {
        (event.seq, 0, 0, stream)
    }
}
pub(crate) struct Replay {
    streams: Vec<Stream>,
    heads: Vec<Option<Event>>,
    ranks: Vec<usize>,
    multi: bool,
    heap: BinaryHeap<Reverse<(u64, u64, u64, usize)>>,
    last: BTreeMap<usize, u64>,
}
impl Replay {
    pub(crate) fn new(
        files: &[Vec<PathBuf>],
        symbols: &[String],
        ranks: &[usize],
        multi: bool,
    ) -> Result<Self> {
        ensure!(files.len() == symbols.len() && ranks.len() == symbols.len());
        let mut result = Self {
            streams: Vec::new(),
            heads: Vec::new(),
            ranks: Vec::from(ranks),
            multi,
            heap: BinaryHeap::new(),
            last: BTreeMap::new(),
        };
        for (i, symbol) in symbols.iter().enumerate() {
            let mut stream = Stream {
                symbol: symbol.clone(),
                id: i.try_into()?,
                files: files[i].clone().into_iter(),
                reader: None,
                batch: None,
                row: 0,
                last: None,
            };
            let event = stream.next()?;
            if let Some(e) = &event {
                result.heap.push(Reverse(key(e, result.ranks[i], i, multi)));
            }
            result.heads.push(event);
            result.streams.push(stream);
        }
        Ok(result)
    }
    pub(crate) fn head(&self, stream: usize) -> Option<&Event> {
        self.heads[stream].as_ref()
    }
    pub(crate) fn next(&mut self) -> Result<Option<Event>> {
        let Some(Reverse((_, _, _, i))) = self.heap.pop() else {
            return Ok(None);
        };
        let event = self.heads[i].take();
        let rank = self.ranks[i];
        if let Some(e) = &event {
            let ok = self.last.get(&rank).is_none_or(|last| e.seq > *last);
            ensure!(
                ok,
                if self.multi {
                    "duplicate/backwards seq within market emission order"
                } else {
                    "duplicate/backwards global seq"
                }
            );
            self.last.insert(rank, e.seq);
        }
        self.heads[i] = self.streams[i].next()?;
        if let Some(e) = &self.heads[i] {
            self.heap.push(Reverse(key(e, rank, i, self.multi)));
        }
        Ok(event)
    }
}
