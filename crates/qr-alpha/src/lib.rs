//! `qr alpha` — alpha-research backends. Currently: the aggressor event table
//! (`qr alpha events`, stage P0 of the rub_flow experiments).
//!
//! One *event* = one aggressive order inside one raw packet (a run of
//! raw_events rows sharing `ts_ns`, applied atomically). Matches are paired by
//! `trade_id` and the aggressor leg is decided by
//! `qr_features::trade_aggressor_order` — the exact same rule the features
//! pipeline uses — so `events_summary` stays consistent with the
//! buy/sell/unknown_aggr_volume columns of `features bar=event`.
use anyhow::{Context, Result, ensure};
use arrow_array::{
    ArrayRef, BooleanArray, Float64Array, Int8Array, Int32Array, Int64Array, RecordBatch,
    StringArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use chrono::NaiveDate;
use parquet::{arrow::ArrowWriter, basic::Compression, file::properties::WriterProperties};
use qr_calendar::{Calendar, InstrumentsMap, Phase, Section};
use qr_core::{Event, PRICE_SCALE, Symbols};
use qr_lob::{Book, Depth, Options};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub struct EventsArgs {
    pub store: PathBuf,
    pub market: String,
    pub date: NaiveDate,
    /// Concrete symbols to process (families like `CR` must be resolved to
    /// real codes by the caller).
    pub symbols: Vec<String>,
    /// Output root; partitions land at `{out}/{table}/market=../date=..`.
    pub out: PathBuf,
    pub calendar: Option<Arc<Calendar>>,
    pub section_map: Arc<InstrumentsMap>,
    pub force: bool,
    pub threads: usize,
}

#[derive(Debug, Default)]
pub struct EventsSummary {
    pub events_path: PathBuf,
    pub summary_path: PathBuf,
    pub n_events: i64,
    pub n_trades: i64,
    pub n_trades_unknown: i64,
    pub skipped: bool,
}

/// One row of the events parquet (flat, no lists).
#[derive(Debug, Clone, Default)]
pub struct EventRow {
    pub symbol: String,
    pub ts_ns: i64,
    pub seq: u64,
    pub phase: String,
    pub tradable: bool,
    pub aggr_order_id: i64,
    pub side: i8,
    pub qty: i64,
    pub n_trades: i32,
    pub n_makers: i32,
    pub px_first: Option<i64>,
    pub px_last: Option<i64>,
    pub vwap: Option<f64>,
    pub levels: i32,
    pub bid_px: Option<i64>,
    pub ask_px: Option<i64>,
    pub bid_qty: Option<i64>,
    pub ask_qty: Option<i64>,
    pub opp_qty: [i64; 5],
    pub opp_px_l5: Option<i64>,
    pub bid_px_post: Option<i64>,
    pub ask_px_post: Option<i64>,
    pub bid_qty_post: Option<i64>,
    pub ask_qty_post: Option<i64>,
    pub levels_cleared: i32,
    pub rest_qty: i64,
}

#[derive(Debug, Default, Clone)]
pub struct SummaryRow {
    pub symbol: String,
    pub n_rows: i64,
    pub n_packets: i64,
    pub n_trades: i64,
    pub n_trades_unknown: i64,
    pub buy_aggr_qty: i64,
    pub sell_aggr_qty: i64,
    pub unknown_aggr_qty: i64,
    pub n_events: i64,
}

// --------------------------------------------------------------- accumulator

#[derive(Debug, Clone, Copy)]
struct Leg {
    seq: u64,
    order_id: u64,
    side: char,
    resting: bool,
    price: Option<i64>,
    volume: i64,
}

/// One match inside the packet: legs grouped by `trade_id`, exactly like the
/// features `Accumulator` collects them (volume from the first leg, legs
/// capped at 16).
#[derive(Default)]
struct PacketTrade {
    volume: i64,
    legs: Vec<Leg>,
}

/// One aggressive order: all matches of the packet whose aggressor leg is the
/// same order id (on fx a sweep across makers produces several trade_ids with
/// the same aggressor order id; on futures each match has its own trade id).
struct Aggr {
    side: char,
    order_id: u64,
    seq: u64,
    qty: i64,
    n_trades: i32,
    makers: HashSet<u64>,
    /// (seq, price, volume) — one fill per match, from the aggressor leg.
    fills: Vec<(u64, Option<i64>, i64)>,
}

pub(crate) struct SymbolState<'a> {
    symbol: &'a str,
    book: Book,
    section: Option<Section>,
    calendar: Option<&'a Calendar>,
    warned: HashSet<i64>,
    packet_ts: Option<i64>,
    pre: Option<Depth>,
    touched: HashMap<u64, bool>,
    trades: HashMap<u64, PacketTrade>,
    seen_trades: HashSet<u64>,
    events: Vec<EventRow>,
    summary: SummaryRow,
}

impl<'a> SymbolState<'a> {
    pub(crate) fn create(
        symbol: &'a str,
        market: &'a str,
        section_map: &InstrumentsMap,
        calendar: Option<&'a Calendar>,
    ) -> Result<Self> {
        Ok(Self {
            symbol,
            book: Book::new(Options {
                levels: 5,
                snapshot_ns: i64::MAX,
                ..Options::default()
            })?,
            section: section_map.section(market, symbol).ok(),
            calendar,
            warned: HashSet::new(),
            packet_ts: None,
            pre: None,
            touched: HashMap::new(),
            trades: HashMap::new(),
            seen_trades: HashSet::new(),
            events: Vec::new(),
            summary: SummaryRow {
                symbol: symbol.into(),
                ..SummaryRow::default()
            },
        })
    }

    /// Phase at `ts`, identical to the features `Phases::phase` (Unknown when
    /// no calendar, warn once per MSK day on lookup errors).
    fn phase(&mut self, ts: i64) -> Phase {
        let (Some(calendar), Some(section)) = (self.calendar, self.section) else {
            return Phase::Unknown;
        };
        let day = (i128::from(ts) + 10_800_000_000_000i128).div_euclid(86_400_000_000_000) as i64;
        match calendar.phase(section, ts) {
            Ok(phase) => phase,
            Err(error) => {
                if self.warned.insert(day) {
                    eprintln!("WARNING: {error} ({section:?}); phase=Unknown");
                }
                Phase::Unknown
            }
        }
    }

    pub(crate) fn apply(&mut self, event: &Event) -> Result<()> {
        if let Some(ts) = self.packet_ts {
            ensure!(
                event.ts_ns >= ts,
                "nonmonotone timestamps for {}",
                self.symbol
            );
            if event.ts_ns != ts {
                self.packet()?;
            }
        }
        if self.packet_ts.is_none() {
            // Pre-packet book: depth before the first event of the packet.
            self.pre = Some(self.book.depth(5));
            self.packet_ts = Some(event.ts_ns);
        }
        self.summary.n_rows += 1;
        let phase = self.phase(event.ts_ns);
        let resting = *self
            .touched
            .entry(event.order_id)
            .or_insert_with(|| self.book.is_resting(event.order_id));
        if event.action == 2
            && event.volume > 0
            && let Some(id) = event.trade_id
            && !self.seen_trades.contains(&id)
        {
            let trade = self.trades.entry(id).or_default();
            if trade.legs.is_empty() {
                trade.volume = event.volume;
            }
            if trade.legs.len() < 16 {
                trade.legs.push(Leg {
                    seq: event.seq,
                    order_id: event.order_id,
                    side: event.side,
                    resting,
                    price: event.trade_price.filter(|p| *p > 0),
                    volume: event.volume,
                });
            }
        }
        self.book.apply_in_phase(event, phase)?;
        Ok(())
    }

    /// Close the open packet: settle the book, pair matches, emit one
    /// EventRow per aggressive order.
    fn packet(&mut self) -> Result<()> {
        let Some(ts) = self.packet_ts.take() else {
            return Ok(());
        };
        self.book.finish();
        let post = self.book.depth(5);
        let pre = self.pre.take().unwrap_or(Depth {
            bids: Vec::new(),
            asks: Vec::new(),
        });
        self.summary.n_packets += 1;
        let mut aggrs: HashMap<u64, Aggr> = HashMap::new();
        let mut order: Vec<u64> = Vec::new();
        for (id, trade) in self.trades.drain() {
            self.seen_trades.insert(id);
            self.summary.n_trades += 1;
            let rows: Vec<(u64, char, bool)> = trade
                .legs
                .iter()
                .map(|l| (l.order_id, l.side, l.resting))
                .collect();
            match qr_features::trade_aggressor_order(&rows) {
                Some((side, oid)) => {
                    match side {
                        'B' => self.summary.buy_aggr_qty += trade.volume,
                        'S' => self.summary.sell_aggr_qty += trade.volume,
                        _ => self.summary.unknown_aggr_qty += trade.volume,
                    }
                    let entry = aggrs.entry(oid).or_insert_with(|| {
                        order.push(oid);
                        Aggr {
                            side,
                            order_id: oid,
                            seq: u64::MAX,
                            qty: 0,
                            n_trades: 0,
                            makers: HashSet::new(),
                            fills: Vec::new(),
                        }
                    });
                    entry.n_trades += 1;
                    for leg in &trade.legs {
                        entry.seq = entry.seq.min(leg.seq);
                        if leg.side == side {
                            entry.qty += leg.volume;
                            entry.fills.push((leg.seq, leg.price, leg.volume));
                        } else {
                            entry.makers.insert(leg.order_id);
                        }
                    }
                }
                None => {
                    self.summary.n_trades_unknown += 1;
                    self.summary.unknown_aggr_qty += trade.volume;
                }
            }
        }
        let phase = self.phase(ts);
        let tradable = phase.is_tradable();
        let label = phase.label();
        // Deterministic event order inside the packet: by first leg seq.
        order.sort_by_key(|oid| aggrs[oid].seq);
        for oid in order {
            let a = aggrs.remove(&oid).unwrap();
            self.events
                .push(event_row(self, &a, &pre, &post, ts, &label, tradable));
            self.summary.n_events += 1;
        }
        self.touched.clear();
        Ok(())
    }

    pub(crate) fn finish(&mut self) -> Result<()> {
        self.packet()
    }
}

fn event_row(
    st: &SymbolState<'_>,
    a: &Aggr,
    pre: &Depth,
    post: &Depth,
    ts: i64,
    phase: &str,
    tradable: bool,
) -> EventRow {
    let mut fills = a.fills.clone();
    fills.sort_by_key(|f| f.0);
    let levels: HashSet<i64> = fills.iter().filter_map(|f| f.1).collect();
    let num: i128 = fills
        .iter()
        .filter_map(|f| f.1.map(|p| i128::from(p) * i128::from(f.2)))
        .sum();
    let vwap = (a.qty > 0 && num > 0).then(|| num as f64 / (a.qty as f64 * PRICE_SCALE as f64));
    let opp_pre: &[qr_lob::Quote] = if a.side == 'B' { &pre.asks } else { &pre.bids };
    let opp_post = if a.side == 'B' {
        post.asks.first()
    } else {
        post.bids.first()
    };
    let mut opp_qty = [0i64; 5];
    for (i, q) in opp_pre.iter().take(5).enumerate() {
        opp_qty[i] = q.qty;
    }
    // Levels of the hit side strictly better than the post-packet best:
    // the levels the sweep went through (all of them if the side is empty now).
    let levels_cleared = match opp_post {
        None => opp_pre.len() as i32,
        Some(best) => opp_pre
            .iter()
            .filter(|q| {
                if a.side == 'B' {
                    q.price < best.price
                } else {
                    q.price > best.price
                }
            })
            .count() as i32,
    };
    EventRow {
        symbol: st.symbol.into(),
        ts_ns: ts,
        seq: a.seq,
        phase: phase.into(),
        tradable,
        aggr_order_id: a.order_id as i64,
        side: if a.side == 'B' { 1 } else { -1 },
        qty: a.qty,
        n_trades: a.n_trades,
        n_makers: a.makers.len() as i32,
        px_first: fills.first().and_then(|f| f.1),
        px_last: fills.last().and_then(|f| f.1),
        vwap,
        levels: levels.len() as i32,
        bid_px: pre.bids.first().map(|q| q.price),
        ask_px: pre.asks.first().map(|q| q.price),
        bid_qty: pre.bids.first().map(|q| q.qty),
        ask_qty: pre.asks.first().map(|q| q.qty),
        opp_qty,
        opp_px_l5: opp_pre.get(4).map(|q| q.price),
        bid_px_post: post.bids.first().map(|q| q.price),
        ask_px_post: post.asks.first().map(|q| q.price),
        bid_qty_post: post.bids.first().map(|q| q.qty),
        ask_qty_post: post.asks.first().map(|q| q.qty),
        levels_cleared,
        rest_qty: st.book.remaining(a.order_id).unwrap_or(0),
    }
}

// ------------------------------------------------------------------- parquet

fn events_schema() -> Arc<Schema> {
    let i64n = |n: &str| Field::new(n, DataType::Int64, true);
    let mut fields = vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new("market", DataType::Utf8, false),
        Field::new("date", DataType::Utf8, false),
        Field::new("ts_ns", DataType::Int64, false),
        Field::new("seq", DataType::UInt64, false),
        Field::new("phase", DataType::Utf8, false),
        Field::new("tradable", DataType::Boolean, false),
        Field::new("aggr_order_id", DataType::Int64, false),
        Field::new("side", DataType::Int8, false),
        Field::new("qty", DataType::Int64, false),
        Field::new("n_trades", DataType::Int32, false),
        Field::new("n_makers", DataType::Int32, false),
        i64n("px_first"),
        i64n("px_last"),
        Field::new("vwap", DataType::Float64, true),
        Field::new("levels", DataType::Int32, false),
        i64n("bid_px"),
        i64n("ask_px"),
        i64n("bid_qty"),
        i64n("ask_qty"),
    ];
    for i in 1..=5 {
        fields.push(Field::new(format!("opp_qty_l{i}"), DataType::Int64, false));
    }
    fields.push(i64n("opp_px_l5"));
    fields.push(i64n("bid_px_post"));
    fields.push(i64n("ask_px_post"));
    fields.push(i64n("bid_qty_post"));
    fields.push(i64n("ask_qty_post"));
    fields.push(Field::new("levels_cleared", DataType::Int32, false));
    fields.push(Field::new("rest_qty", DataType::Int64, false));
    Arc::new(Schema::new(fields))
}

fn events_batch(rows: &[EventRow], market: &str, date: &str) -> Result<RecordBatch> {
    let n = rows.len();
    let opt_i64 = |v: Vec<Option<i64>>| -> ArrayRef { Arc::new(Int64Array::from(v)) };
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.symbol.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
            market, n,
        ))),
        Arc::new(StringArray::from_iter_values(std::iter::repeat_n(date, n))),
        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.ts_ns))),
        Arc::new(UInt64Array::from_iter_values(rows.iter().map(|r| r.seq))),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.phase.as_str()),
        )),
        Arc::new(BooleanArray::from(
            rows.iter().map(|r| r.tradable).collect::<Vec<_>>(),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.aggr_order_id),
        )),
        Arc::new(Int8Array::from_iter_values(rows.iter().map(|r| r.side))),
        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.qty))),
        Arc::new(Int32Array::from_iter_values(
            rows.iter().map(|r| r.n_trades),
        )),
        Arc::new(Int32Array::from_iter_values(
            rows.iter().map(|r| r.n_makers),
        )),
        opt_i64(rows.iter().map(|r| r.px_first).collect()),
        opt_i64(rows.iter().map(|r| r.px_last).collect()),
        Arc::new(Float64Array::from(
            rows.iter().map(|r| r.vwap).collect::<Vec<_>>(),
        )),
        Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.levels))),
        opt_i64(rows.iter().map(|r| r.bid_px).collect()),
        opt_i64(rows.iter().map(|r| r.ask_px).collect()),
        opt_i64(rows.iter().map(|r| r.bid_qty).collect()),
        opt_i64(rows.iter().map(|r| r.ask_qty).collect()),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.opp_qty[0]),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.opp_qty[1]),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.opp_qty[2]),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.opp_qty[3]),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.opp_qty[4]),
        )),
        opt_i64(rows.iter().map(|r| r.opp_px_l5).collect()),
        opt_i64(rows.iter().map(|r| r.bid_px_post).collect()),
        opt_i64(rows.iter().map(|r| r.ask_px_post).collect()),
        opt_i64(rows.iter().map(|r| r.bid_qty_post).collect()),
        opt_i64(rows.iter().map(|r| r.ask_qty_post).collect()),
        Arc::new(Int32Array::from_iter_values(
            rows.iter().map(|r| r.levels_cleared),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.rest_qty),
        )),
    ];
    Ok(RecordBatch::try_new(events_schema(), columns)?)
}

fn summary_schema() -> Arc<Schema> {
    let i64f = |n: &str| Field::new(n, DataType::Int64, false);
    Arc::new(Schema::new(vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new("market", DataType::Utf8, false),
        Field::new("date", DataType::Utf8, false),
        i64f("n_rows"),
        i64f("n_packets"),
        i64f("n_trades"),
        i64f("n_trades_unknown"),
        i64f("buy_aggr_qty"),
        i64f("sell_aggr_qty"),
        i64f("unknown_aggr_qty"),
        i64f("n_events"),
    ]))
}

fn summary_batch(rows: &[SummaryRow], market: &str, date: &str) -> Result<RecordBatch> {
    let n = rows.len();
    let i64c = |f: fn(&SummaryRow) -> i64| -> ArrayRef {
        Arc::new(Int64Array::from_iter_values(rows.iter().map(f)))
    };
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.symbol.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
            market, n,
        ))),
        Arc::new(StringArray::from_iter_values(std::iter::repeat_n(date, n))),
        i64c(|r| r.n_rows),
        i64c(|r| r.n_packets),
        i64c(|r| r.n_trades),
        i64c(|r| r.n_trades_unknown),
        i64c(|r| r.buy_aggr_qty),
        i64c(|r| r.sell_aggr_qty),
        i64c(|r| r.unknown_aggr_qty),
        i64c(|r| r.n_events),
    ];
    Ok(RecordBatch::try_new(summary_schema(), columns)?)
}

pub(crate) fn arrow_writer(path: &Path, schema: Arc<Schema>) -> Result<ArrowWriter<File>> {
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .set_max_row_group_size(65_536)
        .build();
    Ok(ArrowWriter::try_new(
        File::create(path)?,
        schema,
        Some(props),
    )?)
}

// ----------------------------------------------------------------------- run

fn run_symbol(
    files: &[PathBuf],
    symbol: &str,
    market: &str,
    section_map: &InstrumentsMap,
    calendar: Option<&Calendar>,
) -> Result<(Vec<EventRow>, SummaryRow)> {
    let mut state = SymbolState::create(symbol, market, section_map, calendar)?;
    let mut symbols = Symbols::default();
    qr_store::raw::replay_symbol(files, &mut symbols, Some(symbol), |event, _| {
        state.apply(&event)
    })?;
    state.finish()?;
    Ok((state.events, state.summary))
}

/// Build the events + events_summary partitions for one (market, date).
/// Atomic: parts land in a tempdir inside `out` and are renamed into place.
/// Existing outputs are kept unless `args.force`.
pub fn events(args: &EventsArgs) -> Result<EventsSummary> {
    ensure!(
        matches!(args.market.as_str(), "stock" | "fx" | "futures"),
        "invalid market"
    );
    ensure!(!args.symbols.is_empty(), "no symbols requested");
    let date = args.date.to_string();
    let events_dir = args
        .out
        .join("events")
        .join(format!("market={}", args.market))
        .join(format!("date={date}"));
    let summary_dir = args
        .out
        .join("events_summary")
        .join(format!("market={}", args.market))
        .join(format!("date={date}"));
    let events_path = events_dir.join("part-0.parquet");
    let summary_path = summary_dir.join("part-0.parquet");
    if !args.force && events_path.exists() && summary_path.exists() {
        eprintln!(
            "alpha events: {} {} already built, skipping",
            args.market, date
        );
        return Ok(EventsSummary {
            events_path,
            summary_path,
            skipped: true,
            ..EventsSummary::default()
        });
    }
    let partition = args
        .store
        .join("raw_events")
        .join(format!("market={}", args.market))
        .join(format!("date={date}"));
    let days = qr_store::raw::discover(&partition)?;
    ensure!(days.len() == 1, "expected exactly one raw day");
    let files = &days.into_iter().next().unwrap().files;

    std::fs::create_dir_all(&events_dir)?;
    std::fs::create_dir_all(&summary_dir)?;
    let temp = tempfile::Builder::new()
        .prefix(".qr-alpha-")
        .tempdir_in(&events_dir)?;
    let ev_tmp = temp.path().join("events.parquet");
    let su_tmp = temp.path().join("summary.parquet");
    // Rows are buffered per symbol and written in (symbol, ts_ns, seq) order
    // after all workers finish, so the parquet is deterministic regardless of
    // thread completion order.
    let results: Mutex<Vec<(Vec<EventRow>, SummaryRow)>> = Mutex::new(Vec::new());

    let next = AtomicUsize::new(0);
    let symbols = &args.symbols;
    let threads = args.threads.max(1).min(symbols.len());
    let calendar = args.calendar.as_deref();
    let section_map = args.section_map.as_ref();
    let market = args.market.as_str();
    let run_one = |sym: &str| -> Result<()> {
        let out = run_symbol(files, sym, market, section_map, calendar)?;
        results.lock().unwrap().push(out);
        Ok(())
    };
    if threads <= 1 {
        for sym in symbols {
            run_one(sym)?;
        }
    } else {
        let failure: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    loop {
                        if failure.lock().unwrap().is_some() {
                            return;
                        }
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= symbols.len() {
                            return;
                        }
                        if let Err(e) = run_one(&symbols[i]) {
                            *failure.lock().unwrap() = Some(e);
                            return;
                        }
                    }
                });
            }
        });
        if let Some(e) = failure.into_inner().unwrap() {
            return Err(e).context("alpha events worker failed");
        }
    }
    let mut results = results.into_inner().unwrap();
    results.sort_by(|a, b| a.1.symbol.cmp(&b.1.symbol));
    let mut ev_writer = arrow_writer(&ev_tmp, events_schema())?;
    let mut out = EventsSummary {
        events_path: events_path.clone(),
        summary_path: summary_path.clone(),
        ..EventsSummary::default()
    };
    let mut sums = Vec::with_capacity(results.len());
    for (mut rows, summary) in results {
        rows.sort_by_key(|r| (r.ts_ns, r.seq));
        ev_writer.write(&events_batch(&rows, market, &date)?)?;
        out.n_events += summary.n_events;
        out.n_trades += summary.n_trades;
        out.n_trades_unknown += summary.n_trades_unknown;
        sums.push(summary);
    }
    ev_writer.close()?;
    let mut sw = arrow_writer(&su_tmp, summary_schema())?;
    sw.write(&summary_batch(&sums, market, &date)?)?;
    sw.close()?;
    qr_store::publish_file(&ev_tmp, &events_path)?;
    qr_store::publish_file(&su_tmp, &summary_path)?;
    Ok(out)
}

// ------------------------------------------------------------------ test API

/// Drive one synthetic symbol through the accumulator (unit tests).
#[cfg(test)]
pub(crate) fn run_tape(
    symbol: &str,
    market: &str,
    events: &[Event],
) -> Result<(Vec<EventRow>, SummaryRow)> {
    let map = InstrumentsMap::builtin();
    let mut state = SymbolState::create(symbol, market, &map, None)?;
    for event in events {
        state.apply(event)?;
    }
    state.finish()?;
    Ok((state.events, state.summary))
}

/// Test helper: build a raw `Event` with only the fields the accumulator reads.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ev(
    seq: u64,
    ts_ns: i64,
    order_id: u64,
    side: char,
    action: i32,
    price: i64,
    volume: i64,
    trade_id: Option<u64>,
    trade_price: Option<i64>,
) -> Event {
    Event {
        seq,
        symbol: qr_core::SymbolId::default(),
        side,
        ts_ns,
        order_id,
        action,
        price,
        volume,
        trade_id,
        trade_price,
        system: None,
        flags: 0,
        line: 0,
    }
}

#[cfg(test)]
mod tests;

mod context;
pub use context::{ContextArgs, ContextSummary, context};
