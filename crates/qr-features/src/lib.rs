use anyhow::{Context, Result, ensure};
pub use families::ideas::{DepthMode, IdeasClockSpec, IdeasContextSpec, IdeasDepthSpec, IdeasSpec};
pub use families::l3::L3Spec;
use families::{
    FeatureEngine,
    book::{ofi, write_depth},
    ideas::{Ideas, Print as IdeasPrint},
    l3::{L3, L3Plan},
};
pub use labels::MidAsOfSpec;
use qr_calendar::{Calendar, InstrumentsMap, Phase, Section};
use qr_core::{Event, PRICE_SCALE, SpecMap, Symbols};
use qr_lob::{Book, Depth, Options, Quote};
use schema::FeaturePlan;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

mod families;
mod labels;
pub mod operators;
mod output;
mod parallel;
mod schema;
#[cfg(test)]
mod tests;

pub fn bar_ns(value: &str) -> Result<i64> {
    let (number, scale) = if let Some(n) = value.strip_suffix("ms") {
        (n, 1_000_000)
    } else if let Some(n) = value.strip_suffix('s') {
        (n, 1_000_000_000)
    } else if let Some(n) = value.strip_suffix('m') {
        (n, 60_000_000_000)
    } else {
        anyhow::bail!("bar must be positive integer ms, s or m");
    };
    ensure!(
        !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()),
        "invalid bar"
    );
    let ns = number
        .parse::<i64>()?
        .checked_mul(scale)
        .context("bar overflow")?;
    ensure!(ns > 0, "bar must be positive");
    Ok(ns)
}

#[derive(Debug, Default, Clone, Serialize, PartialEq, Eq)]
pub struct Rules {
    pub non_resting: u64,
    pub both_resting: u64,
    pub neither_resting: u64,
    pub single_row: u64,
    pub malformed: u64,
    pub missing_trade_id_rows: u64,
    pub duplicate_trade_rows: u64,
}
#[derive(Debug, Default, Serialize)]
pub struct Summary {
    pub events: u64,
    pub rows: u64,
    pub rules: BTreeMap<String, Rules>,
    pub path: PathBuf,
}
pub struct Config {
    pub store: PathBuf,
    pub market: String,
    pub date: chrono::NaiveDate,
    pub bar: String,
    pub symbols: Option<HashSet<String>>,
    pub calendar: Option<Arc<Calendar>>,
    pub section_map: Arc<InstrumentsMap>,
    pub large_order_lots: i64,
    pub main_session: bool,
    pub spec_map: Arc<SpecMap>,
}

#[derive(Debug, Default, Clone)]
pub struct Row {
    pub event: Vec<Option<f64>>,
    pub(crate) calculation_segment: usize,
    pub(crate) packet_seq: u64,
    pub(crate) label_segment_end: Option<i64>,
    pub symbol: String,
    pub ts_ns: i64,
    pub phase: String,
    pub tradable: bool,
    pub bid_px: Option<i64>,
    pub bid_qty: Option<i64>,
    pub ask_px: Option<i64>,
    pub ask_qty: Option<i64>,
    pub mid: Option<f64>,
    pub spread: Option<i64>,
    pub microprice: Option<i64>,
    pub imb_l1: Option<f64>,
    pub imb_l5: Option<f64>,
    pub depth_bid_l5: Option<i64>,
    pub depth_ask_l5: Option<i64>,
    pub crossed: bool,
    pub ofi: i64,
    pub ofi_l5: i64,
    pub n_trades: u64,
    pub volume: i64,
    pub notional: Option<f64>,
    pub vwap: Option<i64>,
    pub buy_aggr_volume: i64,
    pub sell_aggr_volume: i64,
    pub unknown_aggr_volume: i64,
    pub bid_adds_n: u64,
    pub bid_adds_vol: i64,
    pub ask_adds_n: u64,
    pub ask_adds_vol: i64,
    pub bid_cancels_n: u64,
    pub bid_cancels_vol: i64,
    pub ask_cancels_n: u64,
    pub ask_cancels_vol: i64,
    pub market_adds_n: u64,
    pub hidden_fill_vol: i64,
    pub mid_first: Option<f64>,
    pub mid_last: Option<f64>,
    pub n_mid_changes: u64,
    pub realized_var: f64,
    pub n_events: u64,
    pub events_bid_n: u64,
    pub events_ask_n: u64,
    pub fill_bid_n: u64,
    pub fill_ask_n: u64,
    pub gap_ns_sum: f64,
    pub gap_ns_sq: f64,
    pub prem: f64,
    pub cancels_after_trade_n: u64,
    pub large_vol: i64,
    pub clust_events: u64,
    pub bid_depl: i64,
    pub bid_repl: i64,
    pub ask_depl: i64,
    pub ask_repl: i64,
    pub mid_hi: Option<f64>,
    pub mid_lo: Option<f64>,
    pub bid2_px: Option<i64>,
    pub bid2_qty: Option<i64>,
    pub ask2_px: Option<i64>,
    pub ask2_qty: Option<i64>,
    pub warmup: bool,
}
fn add(target: &mut i64, value: i64) -> Result<()> {
    *target = target
        .checked_add(value)
        .context("feature quantity overflow")?;
    Ok(())
}
fn rounded(numerator: i128, denominator: i128) -> Result<i64> {
    ensure!(denominator > 0 && numerator >= 0, "invalid price ratio");
    let q = numerator / denominator;
    Ok(i64::try_from(
        q + i128::from(numerator % denominator >= (denominator + 1) / 2),
    )?)
}
struct Trade {
    volume: i64,
    price: Option<i64>,
    rows: Vec<(u64, char, bool)>,
    last_index: u64,
    first_priced: Option<(i64, i64)>,
}
/// Aggressor leg of one matched trade: `(side, order_id)` of the non-resting
/// leg, or of the leg with the larger (newer) order id when the resting flags
/// agree. Row order is not aggressor-first on every market (MOEX fx writes the
/// buy leg first), so the side comes only from this rule. Shared by qr-alpha
/// (`qr alpha events`) so both agree by construction.
pub fn trade_aggressor_order(rows: &[(u64, char, bool)]) -> Option<(char, u64)> {
    if rows.len() != 2
        || rows[0].0 == rows[1].0
        || !matches!((rows[0].1, rows[1].1), ('B', 'S') | ('S', 'B'))
    {
        return None;
    }
    let (a, b) = (rows[0], rows[1]);
    let win = if a.2 != b.2 {
        if a.2 { b } else { a }
    } else if a.0 > b.0 {
        a
    } else {
        b
    };
    Some((win.1, win.0))
}
pub fn trade_aggressor(rows: &[(u64, char, bool)]) -> Option<char> {
    trade_aggressor_order(rows).map(|(side, _)| side)
}
struct Accumulator {
    book: Book,
    l3: Option<L3>,
    ideas: Option<Ideas>,
    interval: i64,
    large_lots: i64,
    packet_ts: Option<i64>,
    packet_main: bool,
    previous: Depth,
    touched: HashMap<u64, bool>,
    trades: HashMap<u64, Trade>,
    seen_trades: HashSet<u64>,
    row: Row,
    packets: u64,
    packet_events: u64,
    mid_sum: Option<i128>,
    numerator: i128,
    priced: bool,
    rules: Rules,
    last_event_ts: Option<i64>,
    last_trade_ev_ts: Option<i64>,
    last_bq: Option<i64>,
    last_aq: Option<i64>,
}
impl Accumulator {
    #[cfg(test)]
    fn new(symbol: &str, interval: i64, large_lots: i64) -> Result<Self> {
        ensure!(interval > 0, "bar must be positive");
        Self::create(symbol, interval, large_lots, None, None)
    }
    #[cfg(test)]
    fn new_event(symbol: &str, large_lots: i64) -> Result<Self> {
        Self::create(symbol, 0, large_lots, None, None)
    }
    fn create(
        symbol: &str,
        interval: i64,
        large_lots: i64,
        l3: Option<&Arc<L3Plan>>,
        ideas: Option<Ideas>,
    ) -> Result<Self> {
        Ok(Self {
            book: Book::new(Options {
                levels: 5,
                snapshot_ns: i64::MAX,
                ..Options::default()
            })?,
            l3: l3.map(L3::new),
            ideas,
            interval,
            large_lots,
            packet_ts: None,
            packet_main: false,
            previous: Depth {
                bids: Vec::new(),
                asks: Vec::new(),
            },
            touched: HashMap::new(),
            trades: HashMap::new(),
            seen_trades: HashSet::new(),
            row: Row {
                symbol: symbol.into(),
                ..Row::default()
            },
            packets: 0,
            packet_events: 0,
            mid_sum: None,
            numerator: 0,
            priced: true,
            rules: Rules::default(),
            last_event_ts: None,
            last_trade_ev_ts: None,
            last_bq: None,
            last_aq: None,
        })
    }
    fn end(&self, ts: i64) -> Result<i64> {
        if self.interval == 0 {
            return Ok(ts);
        }
        let start = ts
            .div_euclid(self.interval)
            .checked_mul(self.interval)
            .context("bar start overflow")?;
        start.checked_add(self.interval).context("bar end overflow")
    }
    #[cfg(test)]
    fn apply(&mut self, event: &Event, phase: Phase) -> Result<Option<Row>> {
        self.apply_in_segment(event, phase, 0, true)
    }
    fn apply_in_segment(
        &mut self,
        event: &Event,
        phase: Phase,
        segment: usize,
        main: bool,
    ) -> Result<Option<Row>> {
        let mut completed = None;
        if let Some(ts) = self.packet_ts {
            ensure!(
                event.ts_ns >= ts,
                "nonmonotone feature timestamps for {}",
                self.row.symbol
            );
            if event.ts_ns != ts {
                let reset = segment != self.row.calculation_segment;
                self.packet()?;
                if self.end(event.ts_ns)? != self.row.ts_ns {
                    completed = Some(self.take_row());
                }
                if reset {
                    self.mid_sum = None;
                    self.last_event_ts = None;
                    self.last_trade_ev_ts = None;
                    self.last_bq = None;
                    self.last_aq = None;
                    if let Some(l3) = &mut self.l3 {
                        l3.reset();
                    }
                    if let Some(ideas) = &mut self.ideas {
                        ideas.reset();
                    }
                }
            }
        }
        if self.packets == 0 && self.packet_ts.is_none() {
            self.row.ts_ns = self.end(event.ts_ns)?;
        }
        self.packet_ts = Some(event.ts_ns);
        self.packet_main = main;
        self.row.calculation_segment = segment;
        self.row.packet_seq = event.seq;
        self.row.n_events += 1;
        self.packet_events += 1;
        match event.side {
            'B' => self.row.events_bid_n += 1,
            'S' => self.row.events_ask_n += 1,
            _ => {}
        }
        if let Some(prev) = self.last_event_ts {
            let gap = (event.ts_ns - prev) as f64;
            self.row.gap_ns_sum += gap;
            self.row.gap_ns_sq += gap * gap;
        }
        if event.volume >= self.large_lots {
            add(&mut self.row.large_vol, event.volume)?;
        }
        let resting = *self
            .touched
            .entry(event.order_id)
            .or_insert_with(|| self.book.is_resting(event.order_id));
        if event.action == 1 && event.volume > 0 && event.price >= 0 {
            match event.side {
                'B' => {
                    self.row.bid_adds_n += 1;
                    add(&mut self.row.bid_adds_vol, event.volume)?;
                }
                'S' => {
                    self.row.ask_adds_n += 1;
                    add(&mut self.row.ask_adds_vol, event.volume)?;
                }
                _ => {}
            }
            if event.price == 0 && matches!(event.side, 'B' | 'S') {
                self.row.market_adds_n += 1;
            }
        } else if event.action == 0 {
            match event.side {
                'B' => {
                    self.row.bid_cancels_n += 1;
                    add(&mut self.row.bid_cancels_vol, event.volume.max(0))?;
                }
                'S' => {
                    self.row.ask_cancels_n += 1;
                    add(&mut self.row.ask_cancels_vol, event.volume.max(0))?;
                }
                _ => {}
            }
            if self
                .last_trade_ev_ts
                .is_some_and(|t| event.ts_ns - t < 50_000_000)
            {
                self.row.cancels_after_trade_n += 1;
            }
        } else if event.action == 2 && event.volume > 0 {
            self.last_trade_ev_ts = Some(event.ts_ns);
            let first_leg = event
                .trade_id
                .is_none_or(|id| !self.seen_trades.contains(&id) && !self.trades.contains_key(&id));
            if first_leg {
                let mid = self
                    .book
                    .best_bid()
                    .zip(self.book.best_ask())
                    .filter(|(b, a)| b.price < a.price)
                    .map(|(b, a)| (b.price + a.price) as f64 / 2.0);
                if let (Some(mid), Some(px)) = (mid, event.trade_price.filter(|p| *p > 0))
                    && mid > 0.0
                {
                    self.row.prem += (px as f64 - mid).signum() * (px as f64 - mid) / mid * 1e4;
                }
            }
            let remaining = self.book.remaining(event.order_id).unwrap_or(0);
            add(
                &mut self.row.hidden_fill_vol,
                event.volume.saturating_sub(remaining).max(0),
            )?;
            if let Some(id) = event.trade_id {
                if self.seen_trades.contains(&id) {
                    self.rules.duplicate_trade_rows += 1;
                } else {
                    let trade = self.trades.entry(id).or_insert_with(|| Trade {
                        volume: event.volume,
                        price: event.trade_price.filter(|p| *p > 0),
                        rows: Vec::new(),
                        last_index: 0,
                        first_priced: None,
                    });
                    if self.ideas.as_ref().is_some_and(Ideas::uses_prints) {
                        trade.last_index = self.packet_events;
                        if trade.first_priced.is_none() {
                            trade.first_priced = event
                                .trade_price
                                .filter(|&p| p > 0)
                                .map(|price| (price, event.volume));
                        }
                    }
                    if trade.rows.len() < 16 {
                        trade.rows.push((event.order_id, event.side, resting));
                    }
                }
            } else {
                self.rules.missing_trade_id_rows += 1;
            }
        }
        let applied = self.book.apply_in_phase(event, phase)?;
        if let (Some(l3), Some(mutation)) = (&mut self.l3, applied.mutation) {
            l3.observe(event.ts_ns, event.side, mutation);
        }
        let bid = self.book.best_bid();
        let ask = self.book.best_ask();
        let bq = bid.map(|q| q.qty);
        let aq = ask.map(|q| q.qty);
        if let (Some(o), Some(n)) = (self.last_bq, bq) {
            if n < o {
                add(&mut self.row.bid_depl, o - n)?;
            } else {
                add(&mut self.row.bid_repl, n - o)?;
            }
        }
        if let (Some(o), Some(n)) = (self.last_aq, aq) {
            if n < o {
                add(&mut self.row.ask_depl, o - n)?;
            } else {
                add(&mut self.row.ask_repl, n - o)?;
            }
        }
        self.last_bq = bq;
        self.last_aq = aq;
        let mid_sum = bid
            .zip(ask)
            .filter(|(b, a)| b.price < a.price)
            .map(|(b, a)| i128::from(b.price) + i128::from(a.price));
        if let Some(sum) = mid_sum {
            let mid = sum as f64 / (2.0 * PRICE_SCALE as f64);
            self.row.mid_hi = Some(self.row.mid_hi.map_or(mid, |h| h.max(mid)));
            self.row.mid_lo = Some(self.row.mid_lo.map_or(mid, |l| l.min(mid)));
        }
        if self.packet_main
            && let Some(ideas) = &mut self.ideas
        {
            ideas.raw(event, mid_sum);
        }
        self.last_event_ts = Some(event.ts_ns);
        Ok(completed)
    }
    fn packet(&mut self) -> Result<()> {
        if self.packet_ts.take().is_none() {
            return Ok(());
        }
        self.book.finish();
        for (id, trade) in self.trades.drain() {
            self.seen_trades.insert(id);
            self.row.n_trades += 1;
            add(&mut self.row.volume, trade.volume)?;
            if let Some(price) = trade.price {
                self.numerator = self
                    .numerator
                    .checked_add(i128::from(price) * i128::from(trade.volume))
                    .context("feature notional overflow")?;
            } else {
                self.priced = false;
            }
            let aggressor = trade_aggressor(&trade.rows);
            let side = if trade.rows.len() == 1 {
                self.rules.single_row += 1;
                None
            } else if aggressor.is_none() {
                self.rules.malformed += 1;
                None
            } else {
                if trade.rows[0].2 && trade.rows[1].2 {
                    self.rules.both_resting += 1;
                } else if !trade.rows[0].2 && !trade.rows[1].2 {
                    self.rules.neither_resting += 1;
                } else {
                    self.rules.non_resting += 1;
                }
                // row order is not aggressor-first on every market (MOEX fx
                // writes the buy leg first), so use the resting/order-id rule
                aggressor
            };
            match side {
                Some('B') => self.row.fill_bid_n += 1,
                Some('S') => self.row.fill_ask_n += 1,
                _ => {}
            }
            if let Some(ideas) = &mut self.ideas
                && self.packet_main
                && trade.last_index != 0
            {
                ideas.print(IdeasPrint {
                    index: trade.last_index,
                    qty: trade.volume,
                    priced: trade.first_priced,
                    side: aggressor,
                });
            }
            add(
                match side {
                    Some('B') => &mut self.row.buy_aggr_volume,
                    Some('S') => &mut self.row.sell_aggr_volume,
                    _ => &mut self.row.unknown_aggr_volume,
                },
                trade.volume,
            )?;
        }
        self.touched.clear();
        let depth = self.book.depth(5);
        if self.interval == 0 {
            write_depth(&mut self.row, &depth);
        }
        if self.packet_main
            && let Some(l3) = &mut self.l3
        {
            l3.close_packet(&mut self.row, &self.book, &depth);
        }
        add(&mut self.row.ofi, ofi(&self.previous, &depth, 1)?)?;
        add(&mut self.row.ofi_l5, ofi(&self.previous, &depth, 5)?)?;
        if self.packet_main
            && let Some(ideas) = &mut self.ideas
        {
            ideas.close_packet(&mut self.row, &self.book, &depth);
        }
        self.row.bid_px = depth.bids.first().map(|q| q.price);
        self.row.bid_qty = depth.bids.first().map(|q| q.qty);
        self.row.ask_px = depth.asks.first().map(|q| q.price);
        self.row.ask_qty = depth.asks.first().map(|q| q.qty);
        self.row.bid2_px = depth.bids.get(1).map(|q| q.price);
        self.row.bid2_qty = depth.bids.get(1).map(|q| q.qty);
        self.row.ask2_px = depth.asks.get(1).map(|q| q.price);
        self.row.ask2_qty = depth.asks.get(1).map(|q| q.qty);
        let sum = |levels: &[Quote]| -> Result<Option<i64>> {
            if levels.is_empty() {
                return Ok(None);
            }
            let total: i128 = levels.iter().map(|q| i128::from(q.qty)).sum();
            Ok(Some(i64::try_from(total)?))
        };
        self.row.depth_bid_l5 = sum(&depth.bids)?;
        self.row.depth_ask_l5 = sum(&depth.asks)?;
        let imbalance = |b: Option<i64>, a: Option<i64>| {
            b.zip(a)
                .map(|(b, a)| (b as f64 - a as f64) / (b as f64 + a as f64))
        };
        self.row.imb_l1 = imbalance(self.row.bid_qty, self.row.ask_qty);
        self.row.imb_l5 = imbalance(self.row.depth_bid_l5, self.row.depth_ask_l5);
        let mid_sum = self
            .row
            .bid_px
            .zip(self.row.ask_px)
            .map(|(b, a)| i128::from(b) + i128::from(a));
        self.row.mid = mid_sum.map(|sum| sum as f64 / (2.0 * PRICE_SCALE as f64));
        self.row.spread = self
            .row
            .bid_px
            .zip(self.row.ask_px)
            .map(|(b, a)| a.checked_sub(b).context("spread overflow"))
            .transpose()?;
        self.row.crossed = self
            .row
            .bid_px
            .zip(self.row.ask_px)
            .is_some_and(|(b, a)| b >= a);
        self.row.microprice = depth
            .bids
            .first()
            .zip(depth.asks.first())
            .map(|(b, a)| {
                rounded(
                    i128::from(a.price) * i128::from(b.qty)
                        + i128::from(b.price) * i128::from(a.qty),
                    i128::from(b.qty) + i128::from(a.qty),
                )
            })
            .transpose()?;
        if self.packets == 0 {
            self.row.mid_first = self.row.mid;
        }
        if let Some((old, new)) = self.mid_sum.zip(mid_sum)
            && old != new
        {
            self.row.n_mid_changes += 1;
            if old > 0 && new > 0 {
                let relative = (new - old) as f64 / old as f64;
                let log_return = if relative.abs() < 0.5 {
                    relative.ln_1p()
                } else {
                    (new as f64 / old as f64).ln()
                };
                self.row.realized_var += log_return.powi(2);
            }
        }
        self.row.mid_last = self.row.mid;
        self.mid_sum = mid_sum;
        self.packets += 1;
        if self.packet_events > 1 {
            self.row.clust_events += self.packet_events;
        }
        self.packet_events = 0;
        self.previous = depth;
        Ok(())
    }
    fn take_row(&mut self) -> Row {
        self.row.notional = self
            .priced
            .then_some(self.numerator as f64 / PRICE_SCALE as f64);
        self.row.vwap = if self.priced && self.row.volume > 0 {
            Some(
                rounded(self.numerator, i128::from(self.row.volume))
                    .expect("weighted price fits i64"),
            )
        } else {
            None
        };
        self.packets = 0;
        if self.interval != 0 {
            self.mid_sum = None;
        }
        self.numerator = 0;
        self.priced = true;
        let symbol = self.row.symbol.clone();
        std::mem::replace(
            &mut self.row,
            Row {
                symbol,
                ..Row::default()
            },
        )
    }
    fn finish(&mut self) -> Result<Option<Row>> {
        self.packet()?;
        Ok((self.packets > 0).then(|| self.take_row()))
    }
}

struct Phases<'a> {
    config: &'a Config,
    warned: HashSet<(Section, i64)>,
}
impl Phases<'_> {
    fn label_segment_end(&self, symbol: &str, ts: i64) -> Result<Option<i64>> {
        let section = self
            .config
            .section_map
            .section(&self.config.market, symbol)?;
        Ok(self
            .config
            .calendar
            .as_ref()
            .context("MidAsOf labels require a calendar")?
            .calculation_segment_end(section, ts)
            .ok()
            .flatten())
    }
    fn clearing_segment(&self, symbol: &str, ts: i64) -> Result<usize> {
        let calendar = self
            .config
            .calendar
            .as_ref()
            .context("clearing reset requires a calendar")?;
        let section = self
            .config
            .section_map
            .section(&self.config.market, symbol)?;
        Ok(calendar.clearing_segment(section, ts)?)
    }
    fn phase(&mut self, symbol: &str, ts: i64) -> Result<Phase> {
        let Some(calendar) = &self.config.calendar else {
            return Ok(Phase::Unknown);
        };
        let section = self
            .config
            .section_map
            .section(&self.config.market, symbol)?;
        let day = (i128::from(ts) + 10_800_000_000_000i128).div_euclid(86_400_000_000_000) as i64;
        if self.warned.contains(&(section, day)) {
            return Ok(Phase::Unknown);
        }
        match calendar.phase(section, ts) {
            Ok(phase) => Ok(phase),
            Err(error) => {
                if self.warned.insert((section, day)) {
                    eprintln!("WARNING: {error} ({section:?}); phase=Unknown");
                }
                Ok(Phase::Unknown)
            }
        }
    }
}
pub fn run(config: &Config) -> Result<Summary> {
    run_inner(config, &FeatureSpec::default(), 1, false)
}
pub fn run_with_threads(config: &Config, threads: usize) -> Result<Summary> {
    run_inner(config, &FeatureSpec::default(), threads, false)
}
pub fn run_event(config: &Config, windows: &[String]) -> Result<Summary> {
    run_event_with_threads(
        config,
        windows,
        std::thread::available_parallelism().map_or(1, usize::from),
    )
}
pub fn run_event_with_threads(
    config: &Config,
    windows: &[String],
    threads: usize,
) -> Result<Summary> {
    run_event_bands(config, windows, &[], &[], threads)
}
#[derive(Default)]
pub struct FeatureSpec {
    pub windows: Vec<String>,
    pub bands: Vec<String>,
    pub evbands: Vec<String>,
    pub labels: Vec<String>,
    pub mid_asof: Option<MidAsOfSpec>,
    pub tick: f64,
    pub session_policy: FeatureSessionPolicy,
    pub l3: Option<L3Spec>,
    pub ideas: Option<IdeasSpec>,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureSessionPolicy {
    #[default]
    Carry,
    ResetAtClearing,
}
pub fn run_event_bands(
    config: &Config,
    windows: &[String],
    cal_bands: &[String],
    act_bands: &[String],
    threads: usize,
) -> Result<Summary> {
    run_event_spec(
        config,
        &FeatureSpec {
            windows: windows.to_vec(),
            bands: cal_bands.to_vec(),
            evbands: act_bands.to_vec(),
            ..FeatureSpec::default()
        },
        threads,
    )
}
pub fn run_event_spec(config: &Config, spec: &FeatureSpec, threads: usize) -> Result<Summary> {
    run_event_mode(config, spec, threads, false)
}
pub fn run_event_labels(config: &Config, spec: &FeatureSpec, threads: usize) -> Result<Summary> {
    ensure!(
        spec.mid_asof.is_some() || !spec.labels.is_empty(),
        "labels-only requires a [labels] profile or --labels"
    );
    run_event_mode(config, spec, threads, true)
}
fn run_event_mode(
    config: &Config,
    spec: &FeatureSpec,
    threads: usize,
    labels_only: bool,
) -> Result<Summary> {
    ensure!(threads > 0, "threads must be positive");
    ensure!(config.bar == "event", "event mode requires bar=event");
    ensure!(
        !spec.windows.is_empty()
            || !spec.bands.is_empty()
            || !spec.evbands.is_empty()
            || !spec.labels.is_empty()
            || spec.mid_asof.is_some()
            || spec.l3.is_some()
            || spec.ideas.is_some(),
        "at least one window, band, label, L3 or ideas profile required"
    );
    run_inner(config, spec, threads, labels_only)
}
/// Per-day plumbing for one run: discovered raw files plus the output,
/// label output and tempdir part paths the writer fills before publish.
struct Prepared {
    files: Vec<PathBuf>,
    output: PathBuf,
    label_out: PathBuf,
    path: PathBuf,
    label_path: Option<PathBuf>,
    _temp: tempfile::TempDir,
}

fn prepare(config: &Config, labels_only: bool, want_labels: bool) -> Result<Prepared> {
    let partition = Path::new(&config.store)
        .join("raw_events")
        .join(format!("market={}", config.market))
        .join(format!("date={}", config.date));
    let days = qr_store::raw::discover(&partition)?;
    ensure!(days.len() == 1, "expected exactly one raw day");
    let output = config
        .store
        .join("features")
        .join(format!("bar={}", config.bar))
        .join(format!("market={}", config.market))
        .join(format!("date={}", config.date));
    let label_out = config
        .store
        .join("labels")
        .join(format!("bar={}", config.bar))
        .join(format!("market={}", config.market))
        .join(format!("date={}", config.date));
    let temp_parent = if labels_only { &label_out } else { &output };
    std::fs::create_dir_all(temp_parent)?;
    let temp = tempfile::Builder::new()
        .prefix(".qr-features-")
        .tempdir_in(temp_parent)?;
    let path = temp.path().join("part.parquet");
    let label_path = if want_labels {
        std::fs::create_dir_all(&label_out)?;
        Some(temp.path().join("labels.parquet"))
    } else {
        None
    };
    Ok(Prepared {
        files: days.into_iter().next().unwrap().files,
        output,
        label_out,
        path,
        label_path,
        _temp: temp,
    })
}

fn publish(prep: &Prepared, summary: &mut Summary, labels_only: bool) -> Result<()> {
    if !labels_only {
        summary.path = prep.output.join("part-0.parquet");
        qr_store::publish_file(&prep.path, &summary.path)?;
    }
    if let Some(label_path) = &prep.label_path {
        ensure!(
            label_path.exists(),
            "labels were not produced at {}",
            label_path.display()
        );
        let published = prep.label_out.join("part-0.parquet");
        qr_store::publish_file(label_path, &published)?;
        eprintln!("labels done path={}", published.display());
        if labels_only {
            summary.path = published;
        }
    }
    Ok(())
}

fn run_inner(
    config: &Config,
    spec: &FeatureSpec,
    threads: usize,
    labels_only: bool,
) -> Result<Summary> {
    ensure!(
        matches!(config.market.as_str(), "stock" | "fx" | "futures"),
        "invalid market"
    );
    let interval = if config.bar == "event" {
        0
    } else {
        bar_ns(&config.bar)?
    };
    let plan = Arc::new(FeaturePlan::compile(interval, spec)?);
    ensure!(
        !plan.mid_asof || config.calendar.is_some(),
        "MidAsOf labels require a calendar"
    );
    ensure!(
        plan.session_policy != FeatureSessionPolicy::ResetAtClearing
            || (interval == 0 && config.calendar.is_some()),
        "reset_at_clearing requires event mode and a calendar"
    );
    let prep = prepare(config, labels_only, !plan.labels.is_empty())?;
    let mut summary = if threads > 1 {
        match parallel::write(config, &prep.files, &prep.path, &plan, threads)? {
            Some(summary) => summary,
            None => write_serial(
                config,
                &prep.files,
                &prep.path,
                &plan,
                prep.label_path.as_deref(),
                None,
            )?,
        }
    } else {
        write_serial(
            config,
            &prep.files,
            &prep.path,
            &plan,
            prep.label_path.as_deref(),
            None,
        )?
    };
    publish(&prep, &mut summary, labels_only)?;
    Ok(summary)
}

/// Builds features for several days (one Config per date) in a single run:
/// one shared FeaturePlan and one shared (day, symbol) job pool, so all cores
/// stay busy even when each day has few symbols. All configs must share the
/// same bar; dates may differ. Returns one Summary per config, in order.
pub fn run_many(
    configs: &[Config],
    spec: &FeatureSpec,
    threads: usize,
    labels_only: bool,
) -> Result<Vec<Summary>> {
    ensure!(!configs.is_empty(), "no feature configs");
    ensure!(threads > 0, "threads must be positive");
    for config in configs {
        ensure!(
            matches!(config.market.as_str(), "stock" | "fx" | "futures"),
            "invalid market"
        );
        ensure!(
            config.bar == configs[0].bar,
            "all feature configs must share the same bar"
        );
    }
    ensure!(
        !labels_only || spec.mid_asof.is_some() || !spec.labels.is_empty(),
        "labels-only requires a [labels] profile or --labels"
    );
    let interval = if configs[0].bar == "event" {
        0
    } else {
        bar_ns(&configs[0].bar)?
    };
    let plan = Arc::new(FeaturePlan::compile(interval, spec)?);
    for config in configs {
        ensure!(
            !plan.mid_asof || config.calendar.is_some(),
            "MidAsOf labels require a calendar"
        );
        ensure!(
            plan.session_policy != FeatureSessionPolicy::ResetAtClearing
                || (interval == 0 && config.calendar.is_some()),
            "reset_at_clearing requires event mode and a calendar"
        );
    }
    let preps = configs
        .iter()
        .map(|config| prepare(config, labels_only, !plan.labels.is_empty()))
        .collect::<Result<Vec<_>>>()?;
    let units: Vec<parallel::Unit<'_>> = configs
        .iter()
        .zip(&preps)
        .map(|(config, prep)| parallel::Unit {
            config,
            files: &prep.files,
            path: &prep.path,
            label_path: prep.label_path.as_deref(),
        })
        .collect();
    let days = configs.len();
    let days_done = AtomicUsize::new(0);
    let started = Instant::now();
    let publish_unit = |u: usize, summary: &mut Summary| -> Result<()> {
        publish(&preps[u], summary, labels_only)?;
        let done = days_done.fetch_add(1, Ordering::Relaxed) + 1;
        let elapsed = started.elapsed().as_secs();
        let eta = elapsed / done.max(1) as u64 * (days - done) as u64;
        eprintln!(
            "features day {} published rows={} [{}/{}] elapsed={} eta={}",
            configs[u].date,
            summary.rows,
            done,
            days,
            fmt_hms(elapsed),
            fmt_hms(eta)
        );
        Ok(())
    };
    let summaries = if threads > 1 {
        parallel::write_many(&units, &plan, threads, &publish_unit)?
    } else {
        let mut out = Vec::with_capacity(units.len());
        for (u, unit) in units.iter().enumerate() {
            let job_started = Instant::now();
            let mut summary = write_serial(
                unit.config,
                unit.files,
                unit.path,
                &plan,
                unit.label_path,
                None,
            )?;
            eprintln!(
                "features job {} - rows=- events={} {:.0}s [{}/{} jobs]",
                configs[u].date,
                summary.events,
                job_started.elapsed().as_secs_f64(),
                u + 1,
                units.len()
            );
            publish_unit(u, &mut summary)?;
            out.push(summary);
        }
        out
    };
    Ok(summaries)
}

fn fmt_hms(secs: u64) -> String {
    format!(
        "{:02}:{:02}:{:02}",
        secs / 3600,
        secs % 3600 / 60,
        secs % 60
    )
}
fn write_serial(
    config: &Config,
    files: &[PathBuf],
    path: &Path,
    plan: &Arc<FeaturePlan>,
    label_path: Option<&Path>,
    selected: Option<&str>,
) -> Result<Summary> {
    let mut writer = output::Writer::new(path, plan)?;
    let mut engine = FeatureEngine::new(plan);
    let mut labels = (!plan.labels.is_empty()).then(|| {
        labels::Labels::from_plan(plan.labels.clone(), config.spec_map.clone(), plan.mid_asof)
    });
    let mut label_writer = match (&plan.label_schema, label_path) {
        (Some(schema), Some(path)) => Some(labels::LabelWriter::new(path, schema.clone())?),
        _ => None,
    };
    let mut state: Option<Accumulator> = None;
    let mut phases = Phases {
        config,
        warned: HashSet::new(),
    };
    let mut summary = Summary::default();
    let mut symbols = Symbols::default();
    let mut pending_symbol = String::new();
    qr_store::raw::replay_symbol(files, &mut symbols, selected, |event, symbols| {
        let name = symbols.name(event.symbol);
        if config.symbols.as_ref().is_some_and(|s| !s.contains(name)) {
            return Ok(());
        }
        summary.events += 1;
        if state.as_ref().is_some_and(|s| s.row.symbol != name) {
            let previous = state.take().unwrap();
            ensure!(
                previous.row.symbol.as_str() < name,
                "raw events must be sorted by symbol"
            );
            finish_symbol(
                previous,
                &mut phases,
                &mut writer,
                &mut engine,
                &mut summary,
                labels.as_mut(),
                label_writer.as_mut(),
                &pending_symbol,
            )?;
            engine = FeatureEngine::new(plan);
        }
        if state.is_none() {
            pending_symbol = name.into();
            state = Some(Accumulator::create(
                name,
                plan.interval,
                config.large_order_lots,
                plan.l3.as_ref(),
                plan.ideas
                    .as_ref()
                    .map(|plan| Ideas::new(plan, config.spec_map.tick(name)))
                    .transpose()?,
            )?);
        }
        let phase = phases.phase(name, event.ts_ns)?;
        let segment = match plan.session_policy {
            FeatureSessionPolicy::Carry => 0,
            FeatureSessionPolicy::ResetAtClearing => phases.clearing_segment(name, event.ts_ns)?,
        };
        let main = !phases.config.main_session
            || matches!(&phase, Phase::Continuous(name) if name.as_ref() == "main");
        if let Some(row) = state
            .as_mut()
            .unwrap()
            .apply_in_segment(&event, phase, segment, main)?
            && emit(row, &mut phases, &mut writer, &mut engine, labels.as_mut())?
        {
            summary.rows += 1;
        }
        Ok(())
    })?;
    if let Some(state) = state {
        finish_symbol(
            state,
            &mut phases,
            &mut writer,
            &mut engine,
            &mut summary,
            labels.as_mut(),
            label_writer.as_mut(),
            &pending_symbol,
        )?;
    }
    writer.close()?;
    if let Some(lw) = label_writer {
        lw.close()?;
    }
    Ok(summary)
}
#[allow(clippy::too_many_arguments)]
fn finish_symbol(
    mut state: Accumulator,
    phases: &mut Phases<'_>,
    writer: &mut output::Writer,
    engine: &mut FeatureEngine,
    summary: &mut Summary,
    mut labels: Option<&mut labels::Labels>,
    label_writer: Option<&mut labels::LabelWriter>,
    symbol: &str,
) -> Result<()> {
    if let Some(row) = state.finish()?
        && emit(row, phases, writer, engine, labels.as_deref_mut())?
    {
        summary.rows += 1;
    }
    if let (Some(l), Some(w)) = (labels, label_writer) {
        l.finish_symbol(symbol, w)?;
    }
    summary.rules.insert(state.row.symbol, state.rules);
    writer.finish_symbol()
}
fn emit(
    mut row: Row,
    phases: &mut Phases<'_>,
    writer: &mut output::Writer,
    engine: &mut FeatureEngine,
    labels: Option<&mut labels::Labels>,
) -> Result<bool> {
    let phase = phases.phase(
        &row.symbol,
        if phases.config.bar == "event" {
            row.ts_ns
        } else {
            row.ts_ns.checked_sub(1).context("timestamp overflow")?
        },
    )?;
    row.tradable = phase.is_tradable();
    row.phase = phase.label();
    if phases.config.main_session
        && !matches!(&phase, Phase::Continuous(name) if name.as_ref() == "main")
    {
        return Ok(false);
    }
    if let Some(l) = labels {
        if l.mid_asof {
            row.label_segment_end = phases.label_segment_end(&row.symbol, row.ts_ns)?;
        }
        l.push(&row);
    }
    let started = writer.measure();
    engine.update(&mut row);
    writer.record_windows(started);
    writer.push(row)?;
    Ok(true)
}
