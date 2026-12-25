//! `qr alpha context` — P1 of the rub_flow experiments: per-event market
//! context across BOTH markets of the day.
//!
//! For every row of the `events` partitions the command emits:
//! * `xvol_{symbol}_{w}` — signed aggressive qty (side*qty) in instrument
//!   `symbol` over the window after the event. Self-instrument events are
//!   counted with `ts > t` (the own packet is excluded); other instruments
//!   use `t <= ts <= t+w` so a same-timestamp multi-instrument burst counts.
//!   Windows (cumulative): 5ms (hedge echo), 100ms, 1s, 5s, 60s
//!   (participation). Window bounds are +5ms over the previous one, so the
//!   (5ms, w] participation window = `xvol_w - xvol_5ms`.
//! * `mid_{h}` — the event instrument's mid at the first tradable features
//!   packet with `ts >= t+h`; horizons: 0.1, 0.5, 1, 2, 5, 10, 30, 60s.
//! * `recov_px_ns` — nanoseconds to the first tradable packet whose
//!   swept-side best price is back at the pre-event level (buy: ask_px <=
//!   pre ask; sell: bid_px >= pre bid). Null when the pre-event quote or a
//!   matching packet is absent.
//!
//! Inputs: `{out}/events/market={fx,futures}/date={d}/part-0.parquet` and
//! `{store}/features/bar=event/market={..}/date={d}/part-0.parquet`.
//! Output: `{out}/context/date={d}/part-0.parquet` (atomic publish).
use anyhow::{Context as _, Result, ensure};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int8Array, Int64Array, RecordBatch, StringArray,
    TimestampNanosecondArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use chrono::NaiveDate;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::arrow_writer;

pub struct ContextArgs {
    pub store: PathBuf,
    /// Alpha output root that already holds `events/`; `context/` lands there.
    pub out: PathBuf,
    pub date: NaiveDate,
    pub force: bool,
}

const MARKETS: [&str; 2] = ["fx", "futures"];
/// Cumulative flow windows after the event (ns) and their column suffixes.
const WINDOWS: [(i64, &str); 5] = [
    (5_000_000, "5ms"),
    (100_000_000, "100ms"),
    (1_000_000_000, "1s"),
    (5_000_000_000, "5s"),
    (60_000_000_000, "60s"),
];
/// Markout horizons (ns) and suffixes.
const HORIZONS: [(i64, &str); 8] = [
    (100_000_000, "100ms"),
    (500_000_000, "500ms"),
    (1_000_000_000, "1s"),
    (2_000_000_000, "2s"),
    (5_000_000_000, "5s"),
    (10_000_000_000, "10s"),
    (30_000_000_000, "30s"),
    (60_000_000_000, "60s"),
];

#[derive(Debug, Default)]
pub struct ContextSummary {
    pub path: PathBuf,
    pub n_rows: i64,
    pub n_instruments: usize,
    pub skipped: bool,
}

#[derive(Default)]
struct EvRow {
    symbol: String,
    ts_ns: i64,
    seq: u64,
    side: i8,
    bid_px: Option<i64>,
    ask_px: Option<i64>,
}

/// One instrument's tradable features packets (sorted by ts).
#[derive(Default)]
struct Packets {
    ts: Vec<i64>,
    mid: Vec<f64>,
    bid: Vec<i64>, // i64::MAX = missing side
    ask: Vec<i64>,
}

// ------------------------------------------------------------- parquet read

fn read_columns(path: &Path, names: &[&str]) -> Result<Vec<RecordBatch>> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let descr = builder.parquet_schema();
    let mut leaves = Vec::with_capacity(names.len());
    for name in names {
        let idx = descr
            .columns()
            .iter()
            .position(|c| c.name() == *name)
            .with_context(|| format!("column {name} missing in {}", path.display()))?;
        leaves.push(idx);
    }
    let mask = ProjectionMask::leaves(descr, leaves);
    let reader = builder.with_projection(mask).build()?;
    reader
        .collect::<Result<Vec<_>, arrow_schema::ArrowError>>()
        .map_err(Into::into)
}

fn col_str(batch: &RecordBatch, i: usize) -> Result<&StringArray> {
    batch
        .column(i)
        .as_any()
        .downcast_ref::<StringArray>()
        .context("utf8 column expected")
}
fn col_i64(batch: &RecordBatch, i: usize) -> Result<&Int64Array> {
    batch
        .column(i)
        .as_any()
        .downcast_ref::<Int64Array>()
        .context("i64 column expected")
}
fn col_u64(batch: &RecordBatch, i: usize) -> Result<&UInt64Array> {
    batch
        .column(i)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .context("u64 column expected")
}
fn col_i8(batch: &RecordBatch, i: usize) -> Result<&Int8Array> {
    batch
        .column(i)
        .as_any()
        .downcast_ref::<Int8Array>()
        .context("i8 column expected")
}
fn col_f64(batch: &RecordBatch, i: usize) -> Result<&Float64Array> {
    batch
        .column(i)
        .as_any()
        .downcast_ref::<Float64Array>()
        .context("f64 column expected")
}
/// ts_ns may be Int64 (events) or Timestamp(ns, UTC) (features partitions).
fn col_ts(batch: &RecordBatch, i: usize) -> Result<Vec<i64>> {
    let a = batch.column(i).as_any();
    if let Some(v) = a.downcast_ref::<Int64Array>() {
        return Ok(v.values().to_vec());
    }
    if let Some(v) = a.downcast_ref::<TimestampNanosecondArray>() {
        return Ok(v.values().to_vec());
    }
    anyhow::bail!("ts_ns column: Int64 or Timestamp(ns) expected")
}

fn col_bool(batch: &RecordBatch, i: usize) -> Result<&BooleanArray> {
    batch
        .column(i)
        .as_any()
        .downcast_ref::<BooleanArray>()
        .context("bool column expected")
}

/// Position of `name` in a projected batch (projection keeps FILE order).
fn idx(batch: &RecordBatch, name: &str) -> Result<usize> {
    batch
        .schema()
        .index_of(name)
        .with_context(|| format!("column {name} missing in batch"))
}

fn load_events(
    path: &Path,
    events: &mut Vec<EvRow>,
    streams: &mut HashMap<String, (Vec<i64>, Vec<i64>)>,
) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    for batch in read_columns(
        path,
        &["symbol", "ts_ns", "seq", "side", "qty", "bid_px", "ask_px"],
    )? {
        let (sym, ts, seq, side, qty, bid, ask) = (
            col_str(&batch, idx(&batch, "symbol")?)?,
            col_i64(&batch, idx(&batch, "ts_ns")?)?,
            col_u64(&batch, idx(&batch, "seq")?)?,
            col_i8(&batch, idx(&batch, "side")?)?,
            col_i64(&batch, idx(&batch, "qty")?)?,
            col_i64(&batch, idx(&batch, "bid_px")?)?,
            col_i64(&batch, idx(&batch, "ask_px")?)?,
        );
        for r in 0..batch.num_rows() {
            let s = sym.value(r).to_string();
            let (t, sd, q) = (ts.value(r), side.value(r), qty.value(r));
            let st = streams.entry(s.clone()).or_default();
            st.0.push(t);
            st.1.push(i64::from(sd) * q);
            events.push(EvRow {
                symbol: s,
                ts_ns: t,
                seq: seq.value(r),
                side: sd,
                bid_px: bid.is_valid(r).then(|| bid.value(r)),
                ask_px: ask.is_valid(r).then(|| ask.value(r)),
            });
        }
    }
    Ok(())
}

fn load_packets(path: &Path, packets: &mut HashMap<String, Packets>) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    for batch in read_columns(
        path,
        &["symbol", "ts_ns", "tradable", "mid", "bid_px", "ask_px"],
    )? {
        let (sym, ts, trad, mid, bid, ask) = (
            col_str(&batch, idx(&batch, "symbol")?)?,
            col_ts(&batch, idx(&batch, "ts_ns")?)?,
            col_bool(&batch, idx(&batch, "tradable")?)?,
            col_f64(&batch, idx(&batch, "mid")?)?,
            col_i64(&batch, idx(&batch, "bid_px")?)?,
            col_i64(&batch, idx(&batch, "ask_px")?)?,
        );
        for (r, &t) in ts.iter().enumerate() {
            if !trad.value(r) {
                continue;
            }
            let p = packets.entry(sym.value(r).to_string()).or_default();
            p.ts.push(t);
            p.mid.push(if mid.is_valid(r) {
                mid.value(r)
            } else {
                f64::NAN
            });
            p.bid.push(if bid.is_valid(r) {
                bid.value(r)
            } else {
                i64::MIN
            });
            p.ask.push(if ask.is_valid(r) {
                ask.value(r)
            } else {
                i64::MAX
            });
        }
    }
    Ok(())
}

// ------------------------------------------------------------------- helpers

/// Range-min over i64 (iterative segment tree); i64::MAX cells never win.
struct Rmq {
    n: usize,
    tree: Vec<i64>,
}

impl Rmq {
    fn new(v: &[i64]) -> Self {
        let mut n = v.len().max(1);
        n = n.next_power_of_two();
        let mut tree = vec![i64::MAX; 2 * n];
        tree[n..n + v.len()].copy_from_slice(v);
        for i in (1..n).rev() {
            tree[i] = tree[2 * i].min(tree[2 * i + 1]);
        }
        Self { n, tree }
    }
    /// min over [l, r] inclusive; empty range -> i64::MAX.
    fn query(&self, mut l: usize, mut r: usize) -> i64 {
        let mut m = i64::MAX;
        l += self.n;
        r += self.n;
        while l <= r {
            if l % 2 == 1 {
                m = m.min(self.tree[l]);
                l += 1;
            }
            if r.is_multiple_of(2) {
                m = m.min(self.tree[r]);
                r = r.wrapping_sub(1);
            }
            l /= 2;
            r /= 2;
        }
        m
    }
}

/// First index >= lo where v <= threshold via RMQ + binary search (the
/// running minimum is monotone). None when the tail min exceeds threshold.
fn first_leq(rmq: &Rmq, lo: usize, hi: usize, threshold: i64) -> Option<usize> {
    if lo > hi || rmq.query(lo, hi) > threshold {
        return None;
    }
    let (mut l, mut r) = (lo, hi);
    while l < r {
        let m = (l + r) / 2;
        if rmq.query(lo, m) <= threshold {
            r = m;
        } else {
            l = m + 1;
        }
    }
    Some(l)
}

// ----------------------------------------------------------------------- run

pub fn context(args: &ContextArgs) -> Result<ContextSummary> {
    let date = args.date.to_string();
    let ctx_dir = args.out.join("context").join(format!("date={date}"));
    let ctx_path = ctx_dir.join("part-0.parquet");
    if !args.force && ctx_path.exists() {
        eprintln!("alpha context: {date} already built, skipping");
        return Ok(ContextSummary {
            path: ctx_path,
            skipped: true,
            ..ContextSummary::default()
        });
    }

    let mut events: Vec<EvRow> = Vec::new();
    let mut streams: HashMap<String, (Vec<i64>, Vec<i64>)> = HashMap::new();
    let mut packets: HashMap<String, Packets> = HashMap::new();
    for market in MARKETS {
        let part = format!("market={market}/date={date}/part-0.parquet");
        load_events(
            &args.out.join("events").join(&part),
            &mut events,
            &mut streams,
        )?;
        load_packets(
            &args.store.join("features/bar=event").join(&part),
            &mut packets,
        )?;
    }
    ensure!(!events.is_empty(), "alpha context: no events for {date}");

    let mut instruments: Vec<String> = streams.keys().cloned().collect();
    instruments.sort();
    // Per-instrument prefix sums of signed qty over the event time axis.
    let mut prefixes: HashMap<String, (Vec<i64>, Vec<i64>)> = HashMap::new();
    for inst in &instruments {
        let (ts, sq) = streams.remove(inst).unwrap();
        let mut order: Vec<usize> = (0..ts.len()).collect();
        order.sort_by_key(|&i| ts[i]);
        let sorted_ts: Vec<i64> = order.iter().map(|&i| ts[i]).collect();
        let mut pref = Vec::with_capacity(ts.len() + 1);
        pref.push(0i64);
        for &i in &order {
            pref.push(pref.last().unwrap() + sq[i]);
        }
        prefixes.insert(inst.clone(), (sorted_ts, pref));
    }
    for p in packets.values_mut() {
        let mut order: Vec<usize> = (0..p.ts.len()).collect();
        order.sort_by_key(|&i| p.ts[i]);
        p.ts = order.iter().map(|&i| p.ts[i]).collect();
        p.mid = order.iter().map(|&i| p.mid[i]).collect();
        p.bid = order.iter().map(|&i| p.bid[i]).collect();
        p.ask = order.iter().map(|&i| p.ask[i]).collect();
    }
    // Recovery structures: min over ask for buys, min over -bid for sells.
    let rmqs: HashMap<String, (Rmq, Rmq)> = packets
        .iter()
        .map(|(k, p)| {
            (
                k.clone(),
                (
                    Rmq::new(&p.ask),
                    Rmq::new(&p.bid.iter().map(|b| b.saturating_neg()).collect::<Vec<_>>()),
                ),
            )
        })
        .collect();

    events.sort_by(|a, b| a.ts_ns.cmp(&b.ts_ns).then(a.seq.cmp(&b.seq)));

    let mut col_xvol: HashMap<(usize, usize), Vec<i64>> = HashMap::new();
    for inst in 0..instruments.len() {
        for w in 0..WINDOWS.len() {
            col_xvol.insert((inst, w), Vec::with_capacity(events.len()));
        }
    }
    let mut col_mid: Vec<Vec<Option<f64>>> = (0..HORIZONS.len())
        .map(|_| Vec::with_capacity(events.len()))
        .collect();
    let mut col_recov: Vec<Option<i64>> = Vec::with_capacity(events.len());

    for e in &events {
        let t = e.ts_ns;
        for (ii, inst) in instruments.iter().enumerate() {
            let (ts, pref) = &prefixes[inst];
            // self: strictly after the packet; others: ts >= t.
            let lo = if inst == &e.symbol {
                ts.partition_point(|&x| x <= t)
            } else {
                ts.partition_point(|&x| x < t)
            };
            for (wi, (w, _)) in WINDOWS.iter().enumerate() {
                let hi = ts.partition_point(|&x| x <= t + w);
                col_xvol
                    .get_mut(&(ii, wi))
                    .unwrap()
                    .push(pref[hi] - pref[lo]);
            }
        }
        let p = packets.get(&e.symbol);
        let empty = Packets::default();
        let p = p.unwrap_or(&empty);
        for (hi, (h, _)) in HORIZONS.iter().enumerate() {
            let k = p.ts.partition_point(|&x| x < t + h);
            let mid = p.mid.get(k).copied().filter(|m| m.is_finite());
            col_mid[hi].push(mid);
        }
        let rmq = rmqs.get(&e.symbol).and_then(|(ra, rb)| {
            if e.side == 1 {
                e.ask_px.map(|x| (ra, x))
            } else {
                e.bid_px.map(|x| (rb, x.saturating_neg()))
            }
        });
        let recov = rmq.and_then(|(r, x)| {
            let lo = p.ts.partition_point(|&y| y < t);
            first_leq(r, lo, p.ts.len().saturating_sub(1), x).map(|k| p.ts[k] - t)
        });
        col_recov.push(recov);
    }

    // ---- write
    let mut fields = vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new("ts_ns", DataType::Int64, false),
        Field::new("seq", DataType::UInt64, false),
    ];
    for inst in &instruments {
        for (_, w) in WINDOWS {
            fields.push(Field::new(
                format!("xvol_{inst}_{w}"),
                DataType::Int64,
                false,
            ));
        }
    }
    for (_, h) in HORIZONS {
        fields.push(Field::new(format!("mid_{h}"), DataType::Float64, true));
    }
    fields.push(Field::new("recov_px_ns", DataType::Int64, true));
    let schema = Arc::new(Schema::new(fields));

    let n = events.len();
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            events.iter().map(|e| e.symbol.as_str()),
        )),
        Arc::new(Int64Array::from_iter_values(events.iter().map(|e| e.ts_ns))),
        Arc::new(UInt64Array::from_iter_values(events.iter().map(|e| e.seq))),
    ];
    for ii in 0..instruments.len() {
        for wi in 0..WINDOWS.len() {
            columns.push(Arc::new(Int64Array::from(
                col_xvol.remove(&(ii, wi)).unwrap(),
            )));
        }
    }
    for v in col_mid {
        columns.push(Arc::new(Float64Array::from(v)));
    }
    columns.push(Arc::new(Int64Array::from(col_recov)));

    std::fs::create_dir_all(&ctx_dir)?;
    let temp = tempfile::Builder::new()
        .prefix(".qr-alpha-")
        .tempdir_in(&ctx_dir)?;
    let tmp = temp.path().join("context.parquet");
    let mut writer = arrow_writer(&tmp, schema.clone())?;
    writer.write(&RecordBatch::try_new(schema, columns)?)?;
    writer.close()?;
    qr_store::publish_file(&tmp, &ctx_path)?;
    Ok(ContextSummary {
        path: ctx_path,
        n_rows: n as i64,
        n_instruments: instruments.len(),
        skipped: false,
    })
}

#[cfg(test)]
mod ctx_tests {
    use super::*;

    #[test]
    fn rmq_min_and_first_leq() {
        let v = [7i64, 4, 9, 3, 8, 1, 5, 2];
        let rmq = Rmq::new(&v);
        assert_eq!(rmq.query(0, 7), 1);
        assert_eq!(rmq.query(0, 3), 3);
        assert_eq!(rmq.query(4, 7), 1);
        // first index >= 0 with v <= 4 -> 1; >= 2 with v <= 4 -> 3
        assert_eq!(first_leq(&rmq, 0, 7, 4), Some(1));
        assert_eq!(first_leq(&rmq, 2, 7, 4), Some(3));
        assert_eq!(first_leq(&rmq, 6, 7, 4), Some(7));
        assert_eq!(first_leq(&rmq, 0, 1, 0), None);
        assert_eq!(first_leq(&rmq, 0, 7, 0), None);
        assert_eq!(first_leq(&rmq, 5, 5, 1), Some(5));
    }

    #[test]
    fn rmq_empty_and_missing() {
        let v = [i64::MAX, 5, i64::MAX];
        let rmq = Rmq::new(&v);
        assert_eq!(rmq.query(0, 2), 5);
        assert_eq!(first_leq(&rmq, 0, 2, 5), Some(1));
        assert_eq!(first_leq(&rmq, 0, 2, 4), None);
        assert_eq!(first_leq(&rmq, 2, 2, 4), None);
        let single = Rmq::new(&[]);
        assert_eq!(first_leq(&single, 0, 0, 0), None);
    }
}
