use anyhow::{Context, Result, ensure};
use chrono::{NaiveDate, NaiveTime, Timelike};
use qr_calendar::{Calendar, InstrumentsMap, Phase};
use qr_core::{Event, PRICE_SCALE};
use qr_lob::{Book, Depth, Options, Quote};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

mod basket;
mod carry;
mod mmbase;
mod output;
mod pair;
mod replay;
mod signal;
mod strategies;
mod swapcarry;
pub mod synth;
#[cfg(test)]
mod tests;
mod trap;
pub use strategies::Registry;
const SECOND: i64 = 1_000_000_000;
const DAY: i64 = 86_400 * SECOND;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Fees {
    pub maker_bps: f64,
    pub taker_bps: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub store: PathBuf,
    pub out: PathBuf,
    pub market: String,
    pub start: String,
    pub end: String,
    pub symbols: Vec<String>,
    pub strategy: String,
    pub params: BTreeMap<String, toml::Value>,
    pub calendar: Option<PathBuf>,
    pub section_map: Option<PathBuf>,
    pub fallback_continuous: BTreeMap<String, Vec<String>>,
    pub order_latency_ns: i64,
    pub cancel_latency_ns: i64,
    pub max_position: i64,
    pub max_order_qty: i64,
    pub fees: BTreeMap<String, Fees>,
    pub lot_sizes: BTreeMap<String, i64>,
    pub flatten: String,
    pub bar: String,
    pub timer_ns: i64,
    pub depth: usize,
    pub max_packet_events: usize,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_markets: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_max_position: BTreeMap<String, i64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_max_order_qty: BTreeMap<String, i64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_qty_step: BTreeMap<String, i64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_currency: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub fx_rates: BTreeMap<String, FxRate>,
    #[serde(skip_serializing_if = "is_one")]
    pub queue_position: f64,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_queue_position: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "is_zero")]
    pub md_latency_ns: i64,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_md_latency_ns: BTreeMap<String, i64>,
    #[serde(skip_serializing_if = "is_zero")]
    pub fill_latency_ns: i64,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_fill_latency_ns: BTreeMap<String, i64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_order_latency_ns: BTreeMap<String, i64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_cancel_latency_ns: BTreeMap<String, i64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub funding: BTreeMap<String, PathBuf>,
    /// Per-symbol fee (bps of marked notional) charged on each accrual;
    /// symbol must also appear in `funding`.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub funding_fee_bps: BTreeMap<String, f64>,
    /// Physical value-date spot groups (TOD/TOM instruments + optional
    /// TOD/TOM swap) settled against a settlement calendar.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub spot_groups: BTreeMap<String, SpotGroup>,
    /// Per-symbol fee override; beats `[fees]` looked up by market.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_fees: BTreeMap<String, Fees>,
    /// Fill markout horizons (ns, multiples of 1 ms, strictly increasing);
    /// when non-empty each fill also lands in markouts.parquet.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub markout_horizons_ns: Vec<i64>,
    /// How much a resting order gets when the market trades through its
    /// price: "full" = its whole remainder, "volume" = only the volume that
    /// really printed (or was left resting) beyond it.
    #[serde(skip_serializing_if = "is_full")]
    pub through_fill: String,
}
/// A physical spot group: TOD settles on the trade date, TOM on the next
/// settlement day, the swap moves CNY between the two value dates.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpotGroup {
    pub tod: String,
    pub tom: String,
    pub swap: Option<String>,
    pub settlement: PathBuf,
    /// "record" writes deliveries.parquet; "error" fails the run.
    pub on_delivery: String,
}
impl Default for SpotGroup {
    fn default() -> Self {
        Self {
            tod: String::new(),
            tom: String::new(),
            swap: None,
            settlement: PathBuf::new(),
            on_delivery: "record".into(),
        }
    }
}
fn is_zero(v: &i64) -> bool {
    *v == 0
}
fn is_full(v: &str) -> bool {
    v == "full"
}
fn is_one(v: &f64) -> bool {
    *v == 1.0
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FxRate {
    pub symbol: Option<String>,
    pub mult: f64,
    pub constant: Option<f64>,
}
impl Default for FxRate {
    fn default() -> Self {
        Self {
            symbol: None,
            mult: 1.0,
            constant: None,
        }
    }
}
impl Default for Config {
    fn default() -> Self {
        Self {
            store: "store".into(),
            out: "store".into(),
            market: "stock".into(),
            start: String::new(),
            end: String::new(),
            symbols: vec![],
            strategy: "passive_mm".into(),
            params: BTreeMap::new(),
            calendar: None,
            section_map: None,
            fallback_continuous: BTreeMap::new(),
            order_latency_ns: 0,
            cancel_latency_ns: 0,
            max_position: 100,
            max_order_qty: 10,
            fees: BTreeMap::new(),
            lot_sizes: BTreeMap::new(),
            flatten: "market".into(),
            bar: "1s".into(),
            timer_ns: SECOND,
            depth: 5,
            max_packet_events: 1_000_000,
            symbol_markets: BTreeMap::new(),
            symbol_max_position: BTreeMap::new(),
            symbol_max_order_qty: BTreeMap::new(),
            symbol_qty_step: BTreeMap::new(),
            symbol_currency: BTreeMap::new(),
            fx_rates: BTreeMap::new(),
            queue_position: 1.0,
            symbol_queue_position: BTreeMap::new(),
            md_latency_ns: 0,
            symbol_md_latency_ns: BTreeMap::new(),
            fill_latency_ns: 0,
            symbol_fill_latency_ns: BTreeMap::new(),
            symbol_order_latency_ns: BTreeMap::new(),
            symbol_cancel_latency_ns: BTreeMap::new(),
            funding: BTreeMap::new(),
            funding_fee_bps: BTreeMap::new(),
            spot_groups: BTreeMap::new(),
            symbol_fees: BTreeMap::new(),
            markout_horizons_ns: Vec::new(),
            through_fill: "full".into(),
        }
    }
}
impl Config {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)?;
        if path.extension().is_some_and(|s| s == "json") {
            Ok(serde_json::from_str(&text)?)
        } else {
            Ok(toml::from_str(&text)?)
        }
    }
    fn validate(&self) -> Result<(NaiveDate, NaiveDate)> {
        let start: NaiveDate = self.start.parse()?;
        let end: NaiveDate = self.end.parse()?;
        ensure!(start <= end, "start after end");
        ensure!(
            matches!(self.market.as_str(), "stock" | "fx" | "futures" | "synth"),
            "invalid market"
        );
        ensure!(
            !self.symbols.is_empty() && self.symbols.iter().all(|s| !s.is_empty()),
            "empty universe"
        );
        ensure!(
            self.order_latency_ns >= 0
                && self.cancel_latency_ns >= 0
                && self.max_position > 0
                && self.max_order_qty > 0,
            "invalid latency/risk"
        );
        ensure!(
            self.timer_ns > 0 && self.depth > 0 && self.max_packet_events > 0,
            "invalid timer/depth/packet bound"
        );
        ensure!(
            matches!(self.flatten.as_str(), "market" | "mid" | "none"),
            "invalid flatten mode"
        );
        ensure!(
            matches!(self.through_fill.as_str(), "full" | "volume"),
            "invalid through_fill"
        );
        ensure!(
            self.fees
                .values()
                .all(|f| f.maker_bps.is_finite() && f.taker_bps.is_finite()),
            "invalid fees"
        );
        ensure!(
            self.lot_sizes.values().all(|v| *v > 0),
            "invalid lot multiplier"
        );
        qr_features::bar_ns(&self.bar)?;
        for day in [start, end] {
            let base = day
                .and_hms_opt(0, 0, 0)
                .context("invalid date")?
                .and_utc()
                .timestamp_nanos_opt()
                .context("date outside nanosecond range")?;
            ensure!(
                base.checked_sub(10_800 * SECOND)
                    .and_then(|n| n.checked_add(DAY))
                    .is_some(),
                "day outside nanosecond range"
            );
        }
        for windows in self.fallback_continuous.values() {
            for window in windows {
                window_range(window)?;
            }
        }
        for (symbol, market) in &self.symbol_markets {
            ensure!(
                self.symbols.contains(symbol),
                "symbol_markets outside universe"
            );
            ensure!(
                matches!(market.as_str(), "stock" | "fx" | "futures" | "synth"),
                "invalid symbol market"
            );
        }
        for limits in [
            &self.symbol_max_position,
            &self.symbol_max_order_qty,
            &self.symbol_qty_step,
        ] {
            for (symbol, value) in limits {
                ensure!(
                    self.symbols.contains(symbol) && *value > 0,
                    "invalid per-symbol risk limit"
                );
            }
        }
        for (symbol, currency) in &self.symbol_currency {
            ensure!(
                self.symbols.contains(symbol),
                "symbol_currency outside universe"
            );
            ensure!(!currency.is_empty(), "invalid quote currency");
            ensure!(
                currency == "RUB" || self.market_of(symbol) == "futures",
                "foreign quote currency supported for futures only"
            );
        }
        for (currency, rate) in &self.fx_rates {
            ensure!(
                rate.symbol.is_some() != rate.constant.is_some(),
                "fx rate {currency}: exactly one of symbol/constant"
            );
            ensure!(rate.mult.is_finite() && rate.mult > 0.0, "invalid fx mult");
            if let Some(symbol) = &rate.symbol {
                ensure!(
                    self.symbols.contains(symbol),
                    "fx rate symbol outside universe"
                );
            }
            if let Some(constant) = rate.constant {
                ensure!(
                    constant.is_finite() && constant > 0.0,
                    "invalid fx constant"
                );
            }
        }
        for currency in self.symbol_currency.values().collect::<BTreeSet<_>>() {
            if currency != "RUB" {
                ensure!(
                    self.fx_rates.contains_key(currency),
                    "missing fx rate for {currency}"
                );
            }
        }
        ensure!(
            self.queue_position.is_finite() && (0.0..=1.0).contains(&self.queue_position),
            "invalid queue_position"
        );
        for (symbol, value) in &self.symbol_queue_position {
            ensure!(
                self.symbols.contains(symbol) && value.is_finite() && (0.0..=1.0).contains(value),
                "invalid symbol_queue_position"
            );
        }
        ensure!(
            self.md_latency_ns >= 0 && self.fill_latency_ns >= 0,
            "invalid md/fill latency"
        );
        for latencies in [
            &self.symbol_md_latency_ns,
            &self.symbol_fill_latency_ns,
            &self.symbol_order_latency_ns,
            &self.symbol_cancel_latency_ns,
        ] {
            for (symbol, value) in latencies {
                ensure!(
                    self.symbols.contains(symbol) && *value >= 0,
                    "invalid per-symbol latency"
                );
            }
        }
        for (symbol, path) in &self.funding {
            ensure!(
                self.symbols.contains(symbol) && !path.as_os_str().is_empty(),
                "invalid funding entry"
            );
        }
        for (symbol, bps) in &self.funding_fee_bps {
            ensure!(
                self.funding.contains_key(symbol) && bps.is_finite() && *bps >= 0.0,
                "invalid funding_fee_bps entry"
            );
        }
        let mut seen = BTreeSet::new();
        for group in self.spot_groups.values() {
            ensure!(
                self.symbols.contains(&group.tod) && self.symbols.contains(&group.tom),
                "invalid spot group symbols"
            );
            if let Some(swap) = &group.swap {
                ensure!(self.symbols.contains(swap), "invalid spot group swap");
            }
            ensure!(
                matches!(group.on_delivery.as_str(), "record" | "error")
                    && !group.settlement.as_os_str().is_empty(),
                "invalid spot group config"
            );
            for symbol in [&group.tod, &group.tom]
                .into_iter()
                .chain(group.swap.iter())
            {
                ensure!(seen.insert(symbol), "symbol in two spot groups");
            }
        }
        for (symbol, f) in &self.symbol_fees {
            ensure!(
                self.symbols.contains(symbol) && f.maker_bps.is_finite() && f.taker_bps.is_finite(),
                "invalid symbol_fees entry"
            );
        }
        ensure!(
            self.markout_horizons_ns
                .iter()
                .all(|h| *h >= 0 && h % 1_000_000 == 0)
                && self.markout_horizons_ns.windows(2).all(|w| w[0] < w[1]),
            "markout horizons must be non-negative, increasing, 1ms multiples"
        );
        Ok((start, end))
    }
    pub fn market_of(&self, symbol: &str) -> &str {
        self.symbol_markets
            .get(symbol)
            .map_or(&self.market, String::as_str)
    }
    pub fn max_position_of(&self, symbol: &str) -> i64 {
        self.symbol_max_position
            .get(symbol)
            .copied()
            .unwrap_or(self.max_position)
    }
    pub fn max_order_qty_of(&self, symbol: &str) -> i64 {
        self.symbol_max_order_qty
            .get(symbol)
            .copied()
            .unwrap_or(self.max_order_qty)
    }
    pub fn qty_step_of(&self, symbol: &str) -> i64 {
        self.symbol_qty_step.get(symbol).copied().unwrap_or(1)
    }
    pub fn fees_of(&self, symbol: &str) -> Fees {
        self.symbol_fees
            .get(symbol)
            .or_else(|| self.fees.get(self.market_of(symbol)))
            .cloned()
            .unwrap_or_default()
    }
    pub fn currency_of(&self, symbol: &str) -> &str {
        self.symbol_currency
            .get(symbol)
            .map_or("RUB", String::as_str)
    }
    pub fn queue_position_of(&self, symbol: &str) -> f64 {
        self.symbol_queue_position
            .get(symbol)
            .copied()
            .unwrap_or(self.queue_position)
    }
    pub fn order_latency_of(&self, symbol: &str) -> i64 {
        self.symbol_order_latency_ns
            .get(symbol)
            .copied()
            .unwrap_or(self.order_latency_ns)
    }
    pub fn cancel_latency_of(&self, symbol: &str) -> i64 {
        self.symbol_cancel_latency_ns
            .get(symbol)
            .copied()
            .unwrap_or(self.cancel_latency_ns)
    }
    pub fn md_latency_of(&self, symbol: &str) -> i64 {
        self.symbol_md_latency_ns
            .get(symbol)
            .copied()
            .unwrap_or(self.md_latency_ns)
    }
    pub fn fill_latency_of(&self, symbol: &str) -> i64 {
        self.symbol_fill_latency_ns
            .get(symbol)
            .copied()
            .unwrap_or(self.fill_latency_ns)
    }
    fn markets_used(&self) -> BTreeSet<&str> {
        self.symbols.iter().map(|s| self.market_of(s)).collect()
    }
    fn is_multi_market(&self) -> bool {
        self.markets_used().len() > 1
    }
}
fn clock(value: &str) -> Result<i64> {
    let t = NaiveTime::parse_from_str(value, "%H:%M:%S%.f")?;
    ensure!(
        t.nanosecond() < 1_000_000_000,
        "leap-second windows unsupported"
    );
    Ok(i64::from(t.num_seconds_from_midnight()) * SECOND + i64::from(t.nanosecond()))
}
fn session_clock(value: &str, futures: bool) -> Result<i64> {
    if futures && value.len() == 5 {
        clock(&format!("{value}:00"))
    } else {
        clock(value)
    }
}
pub(crate) fn window_range(value: &str) -> Result<(i64, i64)> {
    let (start, end) = value
        .split_once('-')
        .context("fallback window must be start-end")?;
    let a = clock(start)?;
    let b = clock(end)?;
    ensure!(a <= b, "fallback windows cannot cross midnight");
    Ok((a, b))
}
pub(crate) fn int_param(c: &Config, name: &str, default: i64) -> Result<i64> {
    c.params
        .get(name)
        .map(|v| {
            v.as_integer()
                .with_context(|| format!("{name} must be an integer"))
        })
        .unwrap_or(Ok(default))
}
pub(crate) fn bool_param(c: &Config, name: &str, default: bool) -> Result<bool> {
    c.params
        .get(name)
        .map(|v| {
            v.as_bool()
                .with_context(|| format!("{name} must be a boolean"))
        })
        .unwrap_or(Ok(default))
}
pub(crate) fn time_param(c: &Config, name: &str, default: &str) -> Result<i64> {
    let value = c
        .params
        .get(name)
        .and_then(|v| v.as_str())
        .unwrap_or(default);
    clock(value).with_context(|| format!("invalid {name}"))
}
pub(crate) fn midnight(day: NaiveDate) -> i64 {
    day.and_hms_opt(0, 0, 0)
        .unwrap()
        .and_utc()
        .timestamp_nanos_opt()
        .unwrap()
        - 10_800 * SECOND
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Side {
    Buy,
    Sell,
}
impl Side {
    pub fn sign(self) -> i64 {
        if self == Self::Buy { 1 } else { -1 }
    }
    pub fn as_char(self) -> char {
        if self == Self::Buy { 'B' } else { 'S' }
    }
}
#[derive(Debug, Clone)]
pub struct Order {
    pub id: u64,
    pub symbol: String,
    pub side: Side,
    pub price: Option<i64>,
    pub qty: i64,
    pub remaining: i64,
    pub submitted: i64,
    pub ready: i64,
    pub active: bool,
    pub ioc: bool,
    pub queue_position: f64,
    cancel_at: Option<i64>,
    /// Moves in flight: (effective time, new price, quantity change).
    moves: Vec<(i64, i64, i64)>,
    ahead: Vec<(u64, i64)>,
}
impl Order {
    /// Price after every move already sent.
    pub fn target_price(&self) -> Option<i64> {
        self.moves.last().map(|m| m.1).or(self.price)
    }
    /// Remaining quantity after every move already sent.
    pub fn projected(&self) -> i64 {
        self.remaining + self.moves.iter().map(|m| m.2).sum::<i64>()
    }
}
#[derive(Debug, Clone, Serialize)]
pub struct Fill {
    pub order_id: u64,
    pub ts_ns: i64,
    pub symbol: String,
    pub side: Side,
    pub price: i64,
    pub qty: i64,
    pub maker: bool,
    pub queue_ahead: i64,
    pub latency_ns: i64,
    pub fee: f64,
    pub notional: f64,
    pub phase: String,
    pub tradable: bool,
    pub liquidation: bool,
    pub trade_id: Option<u64>,
    pub trade_volume: Option<i64>,
    pub trade_price: Option<i64>,
    pub trade_through: bool,
}
enum Execution<'a> {
    Maker(&'a TradePrint, bool),
    Cross,
    Taker(bool),
}
#[derive(Debug, Clone)]
enum Notification {
    Fill(Fill),
    Done {
        order_id: u64,
        symbol: String,
        reason: String,
    },
}
#[derive(Debug, Clone)]
pub struct TradePrint {
    pub symbol: String,
    pub ts_ns: i64,
    pub trade_id: u64,
    pub price: i64,
    pub qty: i64,
    pub aggressor: Option<Side>,
}
#[derive(Debug, Clone)]
pub struct BookView {
    pub ts_ns: i64,
    pub phase: Phase,
    pub depth: Depth,
    pub bid: Option<Quote>,
    pub ask: Option<Quote>,
}
impl BookView {
    pub fn mid(&self) -> Option<f64> {
        self.bid
            .zip(self.ask)
            .map(|(b, a)| (b.price as f64 + a.price as f64) / (2.0 * PRICE_SCALE as f64))
    }
    pub fn ofi(&self, previous: &Self) -> i64 {
        fn side(old: Option<Quote>, new: Option<Quote>, bid: bool) -> i64 {
            match (old, new) {
                (Some(o), Some(n)) if n.price == o.price => n.qty - o.qty,
                (Some(o), Some(n)) => {
                    if (n.price > o.price) == bid {
                        n.qty
                    } else {
                        -o.qty
                    }
                }
                (None, Some(n)) => n.qty,
                (Some(o), None) => -o.qty,
                _ => 0,
            }
        }
        side(previous.bid, self.bid, true) - side(previous.ask, self.ask, false)
    }
}
pub trait Strategy {
    fn on_start_day(&mut self, _ctx: &mut Ctx<'_>, _day: NaiveDate) -> Result<()> {
        Ok(())
    }
    fn on_packet(&mut self, _ctx: &mut Ctx<'_>, _symbol: &str, _book: &BookView) -> Result<()> {
        Ok(())
    }
    fn on_trade(&mut self, _ctx: &mut Ctx<'_>, _trade: &TradePrint) -> Result<()> {
        Ok(())
    }
    fn on_fill(&mut self, _ctx: &mut Ctx<'_>, _fill: &Fill) -> Result<()> {
        Ok(())
    }
    fn on_order_done(
        &mut self,
        _ctx: &mut Ctx<'_>,
        _order_id: u64,
        _symbol: &str,
        _reason: &str,
    ) -> Result<()> {
        Ok(())
    }
    fn on_timer(&mut self, _ctx: &mut Ctx<'_>) -> Result<()> {
        Ok(())
    }
    fn on_end_day(&mut self, _ctx: &mut Ctx<'_>, _day: NaiveDate) -> Result<()> {
        Ok(())
    }
}
pub struct Ctx<'a> {
    state: &'a mut State,
}
impl Ctx<'_> {
    pub fn now(&self) -> i64 {
        self.state.now
    }
    pub fn submit_limit(&mut self, symbol: &str, side: Side, price: i64, qty: i64) -> Result<u64> {
        let queue_position = self.state.config.queue_position_of(symbol);
        self.state
            .submit(symbol, side, Some(price), qty, false, queue_position)
    }
    pub fn submit_limit_queue(
        &mut self,
        symbol: &str,
        side: Side,
        price: i64,
        qty: i64,
        queue_position: f64,
    ) -> Result<u64> {
        ensure!(
            queue_position.is_finite() && (0.0..=1.0).contains(&queue_position),
            "invalid queue_position"
        );
        self.state
            .submit(symbol, side, Some(price), qty, false, queue_position)
    }
    pub fn submit_limit_ioc(
        &mut self,
        symbol: &str,
        side: Side,
        price: i64,
        qty: i64,
        ioc: bool,
    ) -> Result<u64> {
        let queue_position = self.state.config.queue_position_of(symbol);
        self.state
            .submit(symbol, side, Some(price), qty, ioc, queue_position)
    }
    pub fn submit_market(&mut self, symbol: &str, side: Side, qty: i64) -> Result<u64> {
        self.state.submit(symbol, side, None, qty, true, 1.0)
    }
    pub fn cancel(&mut self, id: u64) -> Result<()> {
        let now = self.now();
        if let Some(order) = self.state.orders.get_mut(&id)
            && order.cancel_at.is_none()
        {
            let latency = self.state.config.cancel_latency_of(&order.symbol);
            order.cancel_at = Some(
                now.checked_add(self.state.callback_delay)
                    .and_then(|t| t.checked_add(latency))
                    .context("cancel timestamp overflow")?,
            );
        }
        Ok(())
    }
    /// Moves a resting order to `price` in one transaction and changes its
    /// quantity by `add`. The order keeps its id and joins the back of the
    /// new queue; fills that happen in flight reduce it as usual.
    pub fn replace(&mut self, id: u64, price: i64, add: i64) -> Result<()> {
        let now = self.now();
        let order = self.state.orders.get(&id).context("unknown order")?;
        ensure!(price > 0, "invalid limit");
        ensure!(
            order.price.is_some() && order.cancel_at.is_none(),
            "order cannot be moved"
        );
        let config = &self.state.config;
        ensure!(
            order.projected() + add <= config.max_order_qty_of(&order.symbol),
            "max order qty"
        );
        let at = now
            .checked_add(self.state.callback_delay)
            .and_then(|t| t.checked_add(config.order_latency_of(&order.symbol)))
            .context("move timestamp overflow")?;
        self.state
            .orders
            .get_mut(&id)
            .unwrap()
            .moves
            .push((at, price, add));
        Ok(())
    }
    pub fn position(&self, symbol: &str) -> i64 {
        self.state.assets.get(symbol).map_or(0, |a| a.position)
    }
    pub fn cash(&self) -> f64 {
        self.state
            .assets
            .values()
            .map(|a| a.cash - a.fees + a.funding)
            .sum()
    }
    pub fn open_orders(&self) -> Vec<Order> {
        self.state
            .orders
            .values()
            .map(|o| Order {
                id: o.id,
                symbol: o.symbol.clone(),
                side: o.side,
                price: o.price,
                qty: o.qty,
                remaining: o.remaining,
                submitted: o.submitted,
                ready: o.ready,
                active: o.active,
                ioc: o.ioc,
                queue_position: o.queue_position,
                cancel_at: o.cancel_at,
                moves: o.moves.clone(),
                ahead: Vec::new(),
            })
            .collect()
    }
    pub fn symbols(&self) -> &[String] {
        &self.state.config.symbols
    }
    pub fn book(&self, symbol: &str) -> Option<BookView> {
        self.state.view(symbol)
    }
    pub fn fx_rate(&self, symbol: &str) -> Option<f64> {
        self.state.rate(symbol)
    }
    pub fn today(&self) -> NaiveDate {
        self.state.day
    }
    /// CNY quantity of a spot group settling on `date` (`NaiveDate::MIN` is
    /// the delivered bucket).
    pub fn value_balance(&self, group: &str, date: NaiveDate) -> i64 {
        self.state
            .spot
            .get(group)
            .and_then(|rt| rt.ledger.get(&date).copied())
            .unwrap_or(0)
    }
    /// All nonzero value-date balances of a spot group, including the
    /// delivered bucket at `NaiveDate::MIN`.
    pub fn value_dates(&self, group: &str) -> Vec<(NaiveDate, i64)> {
        self.state
            .spot
            .get(group)
            .map(|rt| {
                rt.ledger
                    .iter()
                    .filter(|(_, q)| **q != 0)
                    .map(|(&d, &q)| (d, q))
                    .collect()
            })
            .unwrap_or_default()
    }
    /// Next settlement day after today (= the TOM value date).
    pub fn tom_value_date(&self, group: &str) -> Result<NaiveDate> {
        let rt = self
            .state
            .spot
            .get(group)
            .with_context(|| format!("unknown spot group {group}"))?;
        next_settlement(&rt.settlement, self.state.day).with_context(|| {
            format!(
                "spot {group}: settlement coverage ends at {}",
                self.state.day
            )
        })
    }
    pub fn mark(&self, symbol: &str) -> Option<f64> {
        self.state.assets.get(symbol)?.mark
    }
    pub fn config(&self) -> &Config {
        &self.state.config
    }
    pub fn lot(&self, symbol: &str) -> i64 {
        self.state
            .config
            .lot_sizes
            .get(symbol)
            .copied()
            .unwrap_or(1)
    }
    pub fn qty_step(&self, symbol: &str) -> i64 {
        self.state.config.qty_step_of(symbol)
    }
    pub fn record(&mut self, kind: &str, key: &str, value: f64, text: &str) -> Result<()> {
        self.state
            .output
            .record(self.state.now, kind, key, value, text)
    }
}
#[derive(Default, Serialize)]
struct Asset {
    position: i64,
    cash: f64,
    fees: f64,
    funding: f64,
    turnover: f64,
    n_orders: u64,
    accepted_orders: u64,
    filled_orders: u64,
    n_fills: u64,
    filled_qty: i64,
    submitted_qty: i64,
    trade_through_fills: u64,
    trade_through_volume: i64,
    #[serde(skip)]
    mark: Option<f64>,
    #[serde(skip)]
    liquidation_shortfall_qty: i64,
    #[serde(skip)]
    peak: f64,
    #[serde(skip)]
    drawdown: f64,
}
#[derive(Serialize)]
pub struct Summary {
    pub run_id: String,
    pub pnl_gross: f64,
    pub pnl_net: f64,
    pub fees: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub funding: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deliveries: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delivered_cny: Option<i64>,
    pub n_orders: u64,
    pub accepted_orders: u64,
    pub fill_rate: f64,
    pub turnover: f64,
    pub max_drawdown: f64,
    pub trade_through_fill_count: u64,
    pub trade_through_fill_volume: i64,
    pub per_symbol: BTreeMap<String, serde_json::Value>,
    pub phase_rules: Vec<String>,
    pub events: u64,
    pub model_version: u32,
}
struct Market {
    book: Book,
    phase: Phase,
}
#[derive(Clone, Copy, PartialEq)]
enum SpotRole {
    Tod,
    Tom,
    Swap,
}
/// Physical spot ledger: CNY quantity per value date; `NaiveDate::MIN` is
/// the delivered bucket (past-due CNY marked at the TOD mid afterwards).
#[derive(Clone)]
struct SpotRt {
    settlement: BTreeSet<NaiveDate>,
    ledger: BTreeMap<NaiveDate, i64>,
    n_deliveries: u64,
    delivered_cny: i64,
}
fn next_settlement(set: &BTreeSet<NaiveDate>, day: NaiveDate) -> Option<NaiveDate> {
    day.succ_opt()
        .and_then(|next| set.range(next..).next().copied())
}
const DELIVERED: NaiveDate = NaiveDate::MIN;
struct State {
    config: Arc<Config>,
    calendar: Option<Calendar>,
    map: InstrumentsMap,
    now: i64,
    day: NaiveDate,
    next_id: u64,
    markets: BTreeMap<String, Market>,
    windows: BTreeMap<String, (i64, i64)>,
    assets: BTreeMap<String, Asset>,
    orders: BTreeMap<u64, Order>,
    output: output::Output,
    notifications: Vec<Notification>,
    rules: BTreeSet<String>,
    seen: BTreeSet<(u32, u64)>,
    peak: f64,
    max_drawdown: f64,
    callback_delay: i64,
    fill_seq: u64,
    pending_fills: BTreeMap<(i64, u64), Notification>,
    wakeups: BTreeSet<i64>,
    funding_events: FundingEvents,
    spot: BTreeMap<String, SpotRt>,
    symbol_spot: BTreeMap<String, (String, SpotRole)>,
    markout_seq: u64,
    markout_rows: BTreeMap<u64, MarkoutRow>,
    markout_queues: BTreeMap<(String, usize), VecDeque<(u64, i64)>>,
    markout_done: BTreeMap<u64, serde_json::Value>,
    markout_next_out: u64,
}
struct MarkoutRow {
    json: serde_json::Value,
    open: usize,
}
fn markout_column(i: usize, horizons: &[i64]) -> String {
    format!("mid_{}ms", horizons[i] / 1_000_000)
}
impl State {
    fn new(config: Arc<Config>, path: &Path) -> Result<Self> {
        let fx = !config.symbol_currency.is_empty();
        let with_funding = !config.funding.is_empty();
        let with_spot = !config.spot_groups.is_empty();
        let spot = Self::load_spot(&config)?;
        let symbol_spot: BTreeMap<String, (String, SpotRole)> = config
            .spot_groups
            .iter()
            .flat_map(|(name, g)| {
                [
                    (g.tod.clone(), (name.clone(), SpotRole::Tod)),
                    (g.tom.clone(), (name.clone(), SpotRole::Tom)),
                ]
                .into_iter()
                .chain(
                    g.swap
                        .iter()
                        .map(|s| (s.clone(), (name.clone(), SpotRole::Swap))),
                )
            })
            .collect();
        Ok(Self {
            calendar: config.calendar.as_ref().map(Calendar::load).transpose()?,
            map: config
                .section_map
                .as_ref()
                .map(InstrumentsMap::load)
                .transpose()?
                .unwrap_or_else(InstrumentsMap::builtin),
            assets: config
                .symbols
                .iter()
                .map(|s| (s.clone(), Asset::default()))
                .collect(),
            config: config.clone(),
            now: 0,
            next_id: 1,
            markets: BTreeMap::new(),
            windows: BTreeMap::new(),
            orders: BTreeMap::new(),
            output: output::Output::new(
                path,
                fx,
                with_funding,
                with_spot,
                &config.markout_horizons_ns,
            )?,
            notifications: Vec::new(),
            rules: BTreeSet::new(),
            seen: BTreeSet::new(),
            peak: 0.0,
            max_drawdown: 0.0,
            callback_delay: 0,
            fill_seq: 0,
            pending_fills: BTreeMap::new(),
            wakeups: BTreeSet::new(),
            funding_events: BTreeMap::new(),
            day: NaiveDate::MIN,
            spot,
            symbol_spot,
            markout_seq: 0,
            markout_rows: BTreeMap::new(),
            markout_queues: BTreeMap::new(),
            markout_done: BTreeMap::new(),
            markout_next_out: 0,
        })
    }
    /// Buffer a fill's markout row and register one pending due per horizon.
    /// `mid_pre` is the asset mark at fill time (pre-packet mid; None -> NaN).
    fn markout_add(&mut self, fill: &Fill, mid_pre: Option<f64>) -> Result<()> {
        let seq = self.markout_seq;
        self.markout_seq += 1;
        let mut row = json!({
            "order_id": fill.order_id,
            "ts_ns": fill.ts_ns,
            "symbol": fill.symbol,
            "side": fill.side.as_char().to_string(),
            "price": fill.price,
            "qty": fill.qty,
            "maker": fill.maker,
            "liquidation": fill.liquidation,
            "trade_through": fill.trade_through,
            "mid_pre": mid_pre.unwrap_or(f64::NAN),
        });
        for (i, h) in self.config.markout_horizons_ns.iter().enumerate() {
            let due = fill.ts_ns.checked_add(*h).context("markout due overflow")?;
            self.markout_queues
                .entry((fill.symbol.clone(), i))
                .or_default()
                .push_back((seq, due));
            row[markout_column(i, &self.config.markout_horizons_ns)] = json!(f64::NAN);
        }
        self.markout_rows.insert(
            seq,
            MarkoutRow {
                json: row,
                open: self.config.markout_horizons_ns.len(),
            },
        );
        Ok(())
    }
    /// Resolve pending horizons of `symbol` whose due compares to `ts`:
    /// `inclusive` resolves `due <= ts` (post-packet mark), otherwise `due < ts`
    /// (the mark left by the previous packet).
    fn markout_resolve(&mut self, symbol: &str, ts: i64, inclusive: bool) -> Result<()> {
        let mark = self.assets.get(symbol).and_then(|a| a.mark);
        for i in 0..self.config.markout_horizons_ns.len() {
            let Some(queue) = self.markout_queues.get_mut(&(symbol.to_owned(), i)) else {
                continue;
            };
            let col = markout_column(i, &self.config.markout_horizons_ns);
            while let Some(&(seq, due)) = queue.front() {
                if due < ts || (inclusive && due == ts) {
                    queue.pop_front();
                    if let Some(row) = self.markout_rows.get_mut(&seq) {
                        row.json[col.as_str()] = json!(mark.unwrap_or(f64::NAN));
                        row.open -= 1;
                        if row.open == 0 {
                            let row = self.markout_rows.remove(&seq).unwrap();
                            self.markout_done.insert(seq, row.json);
                        }
                    }
                } else {
                    break;
                }
            }
        }
        self.markout_flush()
    }
    /// Censor every still-pending horizon of `symbol` (NaN), e.g. when the
    /// symbol leaves a tradable phase or at end of day.
    fn markout_censor(&mut self, symbol: &str) -> Result<()> {
        for i in 0..self.config.markout_horizons_ns.len() {
            let Some(queue) = self.markout_queues.remove(&(symbol.to_owned(), i)) else {
                continue;
            };
            let col = markout_column(i, &self.config.markout_horizons_ns);
            for (seq, _) in queue {
                if let Some(row) = self.markout_rows.get_mut(&seq) {
                    row.json[col.as_str()] = json!(f64::NAN);
                    row.open -= 1;
                    if row.open == 0 {
                        let row = self.markout_rows.remove(&seq).unwrap();
                        self.markout_done.insert(seq, row.json);
                    }
                }
            }
        }
        self.markout_flush()
    }
    /// Write completed rows in fill order.
    fn markout_flush(&mut self) -> Result<()> {
        while self
            .markout_done
            .first_key_value()
            .is_some_and(|(seq, _)| *seq == self.markout_next_out)
        {
            let seq = self.markout_next_out;
            let row = self.markout_done.remove(&seq).unwrap();
            self.markout_next_out += 1;
            if let Some(table) = &mut self.output.markouts {
                table.push(row)?;
            }
        }
        Ok(())
    }
    /// Re-derive tod/tom asset positions from the ledger:
    /// TOD = CNY due today (settlement days only) + delivered bucket,
    /// TOM = CNY due on the next settlement day.
    fn spot_derive(&mut self, group: &str) -> Result<()> {
        let g = &self.config.spot_groups[group];
        let rt = &self.spot[group];
        let delivered = rt.ledger.get(&DELIVERED).copied().unwrap_or(0);
        let due = if rt.settlement.contains(&self.day) {
            rt.ledger.get(&self.day).copied().unwrap_or(0)
        } else {
            0
        };
        let tom_vd = next_settlement(&rt.settlement, self.day);
        let tom = match tom_vd {
            Some(vd) => rt.ledger.get(&vd).copied().unwrap_or(0),
            None => {
                ensure!(
                    rt.ledger.values().all(|&q| q == 0)
                        || rt.ledger.iter().all(|(&d, &q)| q == 0 || d == DELIVERED),
                    "spot {group}: settlement coverage ends at {}",
                    self.day
                );
                0
            }
        };
        let lot_tod = *self.config.lot_sizes.get(&g.tod).unwrap_or(&1);
        let lot_tom = *self.config.lot_sizes.get(&g.tom).unwrap_or(&1);
        self.assets.get_mut(&g.tod).unwrap().position = (delivered + due) / lot_tod;
        self.assets.get_mut(&g.tom).unwrap().position = tom / lot_tom;
        Ok(())
    }
    /// Start-of-day: the bucket due today was part of the TOM position
    /// yesterday; transfer its marked value between the two asset cashes so
    /// per-symbol PnL stays continuous. Then re-derive positions.
    fn spot_start_day(&mut self, day: NaiveDate) -> Result<()> {
        self.day = day;
        for (name, rt) in self.spot.clone() {
            let g = &self.config.spot_groups[&name];
            let moved = if rt.settlement.contains(&day) {
                rt.ledger.get(&day).copied().unwrap_or(0)
            } else {
                0
            };
            if moved != 0 {
                let mark = self.assets[&g.tom].mark.unwrap_or(0.0);
                self.assets.get_mut(&g.tom).unwrap().cash += moved as f64 * mark;
                self.assets.get_mut(&g.tod).unwrap().cash -= moved as f64 * mark;
            }
            self.spot_derive(&name)?;
        }
        Ok(())
    }
    /// End-of-day delivery: any CNY due today that was not flattened is
    /// delivered into the past-due bucket (marked at TOD mid afterwards).
    fn spot_end_day(&mut self, day: NaiveDate) -> Result<()> {
        for (name, _) in self.spot.clone() {
            let g = &self.config.spot_groups[&name];
            let rt = self.spot.get_mut(&name).unwrap();
            let due = rt.ledger.remove(&day).unwrap_or(0);
            if due == 0 {
                continue;
            }
            ensure!(
                g.on_delivery != "error",
                "spot {name}: {due} CNY delivered on {day} (on_delivery=error)"
            );
            let mark = self
                .assets
                .get(&g.tod)
                .and_then(|a| a.mark)
                .or_else(|| self.assets.get(&g.tom).and_then(|a| a.mark))
                .unwrap_or(0.0);
            if let Some(table) = &mut self.output.deliveries {
                table.push(json!({
                    "date": day.to_string(), "group": name,
                    "cny": due, "mark": mark,
                }))?;
            }
            let rt = self.spot.get_mut(&name).unwrap();
            rt.n_deliveries += 1;
            rt.delivered_cny += due;
            *rt.ledger.entry(DELIVERED).or_insert(0) += due;
            self.spot_derive(&name)?;
        }
        Ok(())
    }
    fn load_spot(config: &Config) -> Result<BTreeMap<String, SpotRt>> {
        let mut out = BTreeMap::new();
        for (name, g) in &config.spot_groups {
            let text = std::fs::read_to_string(&g.settlement)
                .with_context(|| format!("settlement file {name}"))?;
            let value: serde_json::Value = serde_json::from_str(&text)?;
            let settlement: BTreeSet<NaiveDate> = value
                .get("days")
                .and_then(|v| v.as_array())
                .context("settlement file missing days")?
                .iter()
                .map(|v| {
                    v.as_str()
                        .context("invalid settlement day")?
                        .parse()
                        .context("invalid settlement day")
                })
                .collect::<Result<_>>()?;
            out.insert(
                name.clone(),
                SpotRt {
                    settlement,
                    ledger: BTreeMap::new(),
                    n_deliveries: 0,
                    delivered_cny: 0,
                },
            );
        }
        Ok(out)
    }
    fn phase(&mut self, symbol: &str, ts: i64) -> Result<Phase> {
        if let Some(&(window_start, window_end)) = self.windows.get(symbol)
            && !(window_start..window_end).contains(&ts)
        {
            return Ok(Phase::Closed);
        }
        let market = self.config.market_of(symbol);
        // the section lookup only matters when a calendar resolves it;
        // calendar-free markets (e.g. "synth") go straight to fallback
        let base = self
            .calendar
            .as_ref()
            .map(|c| self.map.section(market, symbol).map(|s| c.phase(s, ts)))
            .transpose()?
            .transpose();
        let (phase, reason) = match base {
            Ok(Some(p)) => (p, "calendar".to_owned()),
            Ok(None) => (Phase::Unknown, "no calendar".into()),
            Err(e) => (Phase::Unknown, e.to_string()),
        };
        if phase == Phase::Unknown {
            let day = qr_calendar::msk_date(ts);
            let offset = ts - midnight(day);
            for window in self
                .config
                .fallback_continuous
                .get(market)
                .into_iter()
                .flatten()
            {
                let (a, b) = window_range(window)?;
                if (a..=b).contains(&offset) {
                    let rule = format!("{day} {market} {symbol}: fallback {window}; {reason}");
                    if self.rules.insert(rule.clone()) {
                        eprintln!("{rule}");
                    }
                    return Ok(Phase::Continuous(Arc::from(format!("fallback:{window}"))));
                }
            }
        }
        Ok(phase)
    }
    fn rate(&self, symbol: &str) -> Option<f64> {
        let currency = self.config.currency_of(symbol);
        if currency == "RUB" {
            return Some(1.0);
        }
        let rate = self.config.fx_rates.get(currency)?;
        if let Some(constant) = rate.constant {
            Some(constant)
        } else {
            self.assets
                .get(rate.symbol.as_ref()?)?
                .mark
                .map(|mark| mark * rate.mult)
        }
    }
    fn view(&self, symbol: &str) -> Option<BookView> {
        self.markets.get(symbol).map(|m| BookView {
            ts_ns: self.now,
            phase: m.phase.clone(),
            depth: m.book.depth(self.config.depth),
            bid: m.book.best_bid(),
            ask: m.book.best_ask(),
        })
    }
    fn log_order(&mut self, order: &Order, status: &str, reason: &str) -> Result<()> {
        self.log_order_queue(order, status, reason, None)
    }
    fn log_order_queue(
        &mut self,
        order: &Order,
        status: &str,
        reason: &str,
        queue: Option<(i64, i64)>,
    ) -> Result<()> {
        let phase = self
            .markets
            .get(&order.symbol)
            .map(|m| m.phase.label())
            .unwrap_or_else(|| "unknown".into());
        let mut row = json!({"id":order.id,"ts_ns":self.now,"symbol":order.symbol,"side":order.side.as_char().to_string(),
            "price":order.price,"qty":order.qty,"remaining":order.remaining,"status":status,"reason":reason,"phase":phase});
        if let Some((ahead, level)) = queue {
            row["queue_ahead"] = json!(ahead);
            row["level_qty"] = json!(level);
        }
        self.output.orders.push(row)
    }
    fn submit(
        &mut self,
        symbol: &str,
        side: Side,
        price: Option<i64>,
        qty: i64,
        ioc: bool,
        queue_position: f64,
    ) -> Result<u64> {
        let id = self.next_id;
        self.next_id += 1;
        let order = Order {
            id,
            symbol: symbol.into(),
            side,
            price,
            qty,
            remaining: qty,
            submitted: self.now,
            ready: self
                .now
                .checked_add(self.callback_delay)
                .and_then(|t| t.checked_add(self.config.order_latency_of(symbol)))
                .context("order timestamp overflow")?,
            active: false,
            ioc,
            queue_position,
            cancel_at: None,
            moves: Vec::new(),
            ahead: Vec::new(),
        };
        let Some(asset) = self.assets.get_mut(symbol) else {
            self.log_order(&order, "rejected", "outside universe")?;
            anyhow::bail!("outside universe");
        };
        asset.n_orders += 1;
        let rate = self.rate(symbol);
        let asset = self.assets.get_mut(symbol).unwrap();
        let reserved: i128 = self
            .orders
            .values()
            .filter(|o| o.symbol == symbol && o.side == side)
            .map(|o| i128::from(o.remaining))
            .sum();
        let projected =
            i128::from(asset.position) + i128::from(side.sign()) * (reserved + i128::from(qty));
        let reason = if qty <= 0 || qty > self.config.max_order_qty_of(symbol) {
            "max order qty"
        } else if qty % self.config.qty_step_of(symbol) != 0 {
            "qty step"
        } else if price.is_some_and(|p| p <= 0) {
            "invalid limit"
        } else if projected.abs() > i128::from(self.config.max_position_of(symbol)) {
            "max position"
        } else if !self
            .markets
            .get(symbol)
            .is_some_and(|m| m.phase.is_tradable())
        {
            "phase not tradable"
        } else if rate.is_none() {
            "no fx rate"
        } else {
            ""
        };
        if !reason.is_empty() {
            self.log_order(&order, "rejected", reason)?;
            anyhow::bail!("{reason}");
        }
        asset.accepted_orders += 1;
        asset.submitted_qty += qty;
        self.log_order(&order, "submitted", "")?;
        self.orders.insert(id, order);
        Ok(id)
    }
    fn fill(
        &mut self,
        order: &mut Order,
        price: i64,
        qty: i64,
        execution: Execution<'_>,
    ) -> Result<()> {
        let (maker, print, through, liquidation) = match execution {
            Execution::Maker(print, through) => (true, Some(print), through, false),
            Execution::Cross => (true, None, true, false),
            Execution::Taker(liquidation) => (false, None, false, liquidation),
        };
        // mark at fill time: packets only update marks after completion, so
        // this is the pre-packet mid used as the markout reference
        let mid_pre = self.assets.get(&order.symbol).and_then(|a| a.mark);
        ensure!(qty > 0 && qty <= order.remaining, "invalid fill");
        let phase = self.markets[&order.symbol].phase.clone();
        ensure!(phase.is_tradable(), "fill outside tradable phase");
        let lot = *self.config.lot_sizes.get(&order.symbol).unwrap_or(&1) as f64;
        let notional_quote = price as f64 / PRICE_SCALE as f64 * qty as f64 * lot;
        let rate = self.rate(&order.symbol).context("fx rate unavailable")?;
        let notional = notional_quote * rate;
        let fees = self.config.fees_of(&order.symbol);
        let spot = self.symbol_spot.get(&order.symbol).cloned();
        // swap fee base is the CNY notional at the TOD (fallback TOM) mid,
        // not the tiny swap-point price
        let fee_notional = if matches!(spot, Some((_, SpotRole::Swap))) {
            let g = &self.config.spot_groups[&spot.as_ref().unwrap().0];
            let mid = self
                .assets
                .get(&g.tod)
                .and_then(|a| a.mark)
                .or_else(|| self.assets.get(&g.tom).and_then(|a| a.mark))
                .unwrap_or(price as f64 / PRICE_SCALE as f64);
            qty as f64 * mid * lot * rate
        } else {
            notional
        };
        let fee = fee_notional
            * if maker {
                fees.maker_bps
            } else {
                fees.taker_bps
            }
            / 10_000.0;
        ensure!(
            notional.is_finite() && fee.is_finite() && fee_notional.is_finite(),
            "fill numeric overflow"
        );
        let asset = self.assets.get_mut(&order.symbol).unwrap();
        if spot.is_none() {
            asset.position += order.side.sign() * qty;
        }
        asset.cash -= order.side.sign() as f64 * notional_quote;
        asset.fees += fee;
        asset.turnover += notional;
        asset.n_fills += 1;
        asset.filled_qty += qty;
        if !liquidation && order.remaining == order.qty {
            asset.filled_orders += 1;
        }
        if through {
            asset.trade_through_fills += 1;
            asset.trade_through_volume += qty;
        }
        asset.mark.get_or_insert(price as f64 / PRICE_SCALE as f64);
        order.remaining -= qty;
        if let Some((gname, role)) = spot {
            let day = self.day;
            let cny = order.side.sign() * qty * lot as i64;
            let rt = self.spot.get_mut(&gname).unwrap();
            let vd = next_settlement(&rt.settlement, day)
                .with_context(|| format!("spot {gname}: settlement calendar ends before {day}"))?;
            let ledger = &mut rt.ledger;
            match role {
                SpotRole::Tod => *ledger.entry(day).or_insert(0) += cny,
                SpotRole::Tom => *ledger.entry(vd).or_insert(0) += cny,
                SpotRole::Swap => {
                    *ledger.entry(day).or_insert(0) -= cny;
                    *ledger.entry(vd).or_insert(0) += cny;
                    // the balance moved between two differently-marked
                    // buckets mid-day: settle each leg at its own mark so
                    // per-symbol PnL stays interpretable (group PnL is
                    // unchanged: cash delta + mark delta cancel exactly)
                    let g = &self.config.spot_groups[&gname];
                    let tod_mid = self
                        .assets
                        .get(&g.tod)
                        .and_then(|a| a.mark)
                        .or_else(|| self.assets.get(&g.tom).and_then(|a| a.mark))
                        .unwrap_or(0.0);
                    let tom_mid = self
                        .assets
                        .get(&g.tom)
                        .and_then(|a| a.mark)
                        .unwrap_or(tod_mid);
                    self.assets.get_mut(&g.tod).unwrap().cash += cny as f64 * tod_mid;
                    self.assets.get_mut(&g.tom).unwrap().cash -= cny as f64 * tom_mid;
                }
            }
            self.spot_derive(&gname)?;
        }
        let fill = Fill {
            order_id: order.id,
            ts_ns: self.now,
            symbol: order.symbol.clone(),
            side: order.side,
            price,
            qty,
            maker,
            queue_ahead: 0,
            latency_ns: self.now - order.submitted,
            fee,
            notional,
            phase: phase.label(),
            tradable: true,
            liquidation,
            trade_id: print.map(|p| p.trade_id),
            trade_volume: print.map(|p| p.qty),
            trade_price: print.map(|p| p.price),
            trade_through: through,
        };
        let mut value = serde_json::to_value(&fill)?;
        value["side"] = json!(order.side.as_char().to_string());
        self.output.fills.push(value)?;
        if !self.config.markout_horizons_ns.is_empty() {
            self.markout_add(&fill, mid_pre)?;
        }
        self.notify(Notification::Fill(fill), self.now, &order.symbol)?;
        if order.remaining == 0 && !liquidation {
            self.emit_done(order.id, &order.symbol, "filled")?;
        }
        self.log_order(
            order,
            if order.remaining == 0 {
                "filled"
            } else {
                "partial"
            },
            "",
        )?;
        Ok(())
    }
    fn notify(&mut self, note: Notification, at: i64, symbol: &str) -> Result<()> {
        let latency = self.config.fill_latency_of(symbol);
        if latency > 0 {
            let due = at.checked_add(latency).context("fill latency overflow")?;
            self.fill_seq += 1;
            self.pending_fills.insert((due, self.fill_seq), note);
            self.wakeups.insert(due);
        } else {
            self.notifications.push(note);
        }
        Ok(())
    }
    fn emit_done(&mut self, order_id: u64, symbol: &str, reason: &str) -> Result<()> {
        self.notify(
            Notification::Done {
                order_id,
                symbol: symbol.into(),
                reason: reason.into(),
            },
            self.now,
            symbol,
        )
    }
    fn walk(
        &mut self,
        order: &mut Order,
        used: &mut BTreeMap<(String, char, i64), i64>,
        liquidation: bool,
    ) -> Result<()> {
        let opposite = if order.side == Side::Buy {
            self.markets[&order.symbol].book.best_ask()
        } else {
            self.markets[&order.symbol].book.best_bid()
        };
        if opposite.is_none_or(|q| {
            order.price.is_some_and(|p| {
                if order.side == Side::Buy {
                    q.price > p
                } else {
                    q.price < p
                }
            })
        }) {
            return Ok(());
        }
        let depth = self.markets[&order.symbol].book.depth(usize::MAX);
        let quotes = if order.side == Side::Buy {
            depth.asks
        } else {
            depth.bids
        };
        for q in quotes {
            if order.price.is_some_and(|p| {
                if order.side == Side::Buy {
                    q.price > p
                } else {
                    q.price < p
                }
            }) {
                break;
            }
            let key = (order.symbol.clone(), order.side.as_char(), q.price);
            let taken = used.entry(key).or_default();
            let qty = order.remaining.min((q.qty - *taken).max(0));
            if qty > 0 {
                *taken += qty;
                self.fill(order, q.price, qty, Execution::Taker(liquidation))?;
            }
            if order.remaining == 0 {
                break;
            }
        }
        Ok(())
    }
    /// Queue in front of `o` if it joins `price` now: ((ahead, level), orders).
    fn queue_snapshot(&self, o: &Order, price: i64) -> ((i64, i64), Vec<(u64, i64)>) {
        let level = self.markets[&o.symbol]
            .book
            .orders_at(o.side.as_char(), price);
        let total: i64 = level.iter().map(|(_, q)| *q).sum();
        let target = (o.queue_position * total as f64).ceil() as i64;
        let mut cumulative = 0;
        let mut prefix = Vec::new();
        for entry in level {
            if cumulative >= target {
                break;
            }
            cumulative += entry.1;
            prefix.push(entry);
        }
        ((cumulative, total), prefix)
    }
    /// "volume" mode: the part of an incoming limit order left resting at or
    /// beyond our price would have traded with us first.
    fn cross_fills(&mut self, events: &[Event]) -> Result<()> {
        for e in events.iter().filter(|e| e.action == 1) {
            let symbol = self.config.symbols[e.symbol as usize].clone();
            let market = &self.markets[&symbol];
            let mut left = market.book.remaining(e.order_id).unwrap_or(0);
            // a crossed book means broken data, not a trade
            let crossed = market
                .book
                .best_bid()
                .zip(market.book.best_ask())
                .is_some_and(|(b, a)| b.price >= a.price);
            if left == 0 || crossed || !market.phase.is_tradable() {
                continue;
            }
            let mut ids: Vec<(i64, u64)> = self
                .orders
                .values()
                .filter(|o| o.active && o.symbol == symbol && o.side.as_char() != e.side)
                .filter_map(|o| {
                    let priority = -o.side.sign() * o.price?;
                    (priority <= -o.side.sign() * e.price).then_some((priority, o.id))
                })
                .collect();
            ids.sort_unstable();
            for (_, id) in ids {
                let mut o = self.orders.remove(&id).unwrap();
                let qty = o.remaining.min(left);
                if qty > 0 {
                    let price = o.price.unwrap();
                    self.fill(&mut o, price, qty, Execution::Cross)?;
                    left -= qty;
                }
                if o.remaining > 0 {
                    self.orders.insert(id, o);
                }
            }
        }
        Ok(())
    }
    fn activate(&mut self) -> Result<()> {
        let mut actions = Vec::new();
        for o in self.orders.values() {
            if !o.active && o.ready <= self.now {
                actions.push((o.ready, 1, o.id));
            }
            if let Some(t) = o.cancel_at.filter(|t| *t <= self.now) {
                actions.push((t, 0, o.id));
            }
            for (t, _, _) in o.moves.iter().filter(|(t, _, _)| *t <= self.now) {
                actions.push((*t, 2, o.id));
            }
        }
        actions.sort_unstable();
        let mut used = BTreeMap::new();
        for (_, kind, id) in actions {
            let Some(mut o) = self.orders.remove(&id) else {
                continue;
            };
            if kind == 0 {
                self.log_order(&o, "cancelled", "cancel effective")?;
                self.emit_done(o.id, &o.symbol, "cancelled")?;
                continue;
            }
            if kind == 2 {
                let (_, price, add) = o.moves.remove(0);
                if self.markets[&o.symbol].phase.is_tradable() {
                    o.price = Some(price);
                    o.qty += add;
                    o.remaining += add;
                    if o.remaining <= 0 {
                        self.log_order(&o, "cancelled", "moved to zero")?;
                        self.emit_done(o.id, &o.symbol, "cancelled")?;
                        continue;
                    }
                    let (_, ahead) = self.queue_snapshot(&o, price);
                    self.walk(&mut o, &mut used, false)?;
                    o.ahead = ahead;
                }
                if o.remaining > 0 {
                    self.orders.insert(o.id, o);
                }
                continue;
            }
            if !self.markets[&o.symbol].phase.is_tradable() {
                self.log_order(&o, "rejected", "activation phase")?;
                self.emit_done(o.id, &o.symbol, "activation phase")?;
                continue;
            }
            // same-side queue is not touched by the taker walk, so the
            // FIFO prefix can be snapshotted before it
            let (queue, ahead) = if let Some(price) = o.price.filter(|_| !o.ioc) {
                let (queue, prefix) = self.queue_snapshot(&o, price);
                (Some(queue), prefix)
            } else {
                (None, Vec::new())
            };
            self.log_order_queue(&o, "active", "", queue)?;
            o.active = true;
            self.walk(&mut o, &mut used, false)?;
            if o.remaining > 0 {
                if o.price.is_some() && !o.ioc {
                    o.ahead = ahead;
                    self.orders.insert(o.id, o);
                } else {
                    self.log_order(&o, "cancelled", "unfilled IOC")?;
                    self.emit_done(o.id, &o.symbol, "unfilled remainder")?;
                }
            }
        }
        Ok(())
    }
    fn cancel_all(&mut self, symbol: &str, reason: &str) -> Result<()> {
        let ids = self
            .orders
            .values()
            .filter(|o| o.symbol == symbol)
            .map(|o| o.id)
            .collect::<Vec<_>>();
        for id in ids {
            let o = self.orders.remove(&id).unwrap();
            self.log_order(&o, "cancelled", reason)?;
            self.emit_done(o.id, &o.symbol, reason)?;
        }
        Ok(())
    }
    fn flatten(&mut self, symbol: &str) -> Result<()> {
        self.cancel_all(symbol, "session end")?;
        let position = self.assets[symbol].position;
        if position == 0 || self.config.flatten == "none" {
            return Ok(());
        }
        let id = self.next_id;
        self.next_id += 1;
        let qty = position.abs();
        let mut order = Order {
            id,
            symbol: symbol.into(),
            side: if position > 0 { Side::Sell } else { Side::Buy },
            price: None,
            qty,
            remaining: qty,
            submitted: self.now,
            ready: self.now,
            active: true,
            ioc: true,
            queue_position: 1.0,
            cancel_at: None,
            moves: Vec::new(),
            ahead: Vec::new(),
        };
        self.log_order(&order, "liquidation", "session end; latency/risk bypass")?;
        if self.config.flatten == "mid" {
            if let Some(mid) = self.view(symbol).and_then(|v| v.mid()) {
                self.fill(
                    &mut order,
                    (mid * PRICE_SCALE as f64).round() as i64,
                    qty,
                    Execution::Taker(true),
                )?;
            }
        } else {
            self.walk(&mut order, &mut BTreeMap::new(), true)?;
        }
        if order.remaining > 0 {
            self.assets
                .get_mut(symbol)
                .unwrap()
                .liquidation_shortfall_qty += order.remaining;
            self.log_order(&order, "cancelled", "liquidation liquidity shortfall")?;
        }
        Ok(())
    }
    fn snapshot(&mut self, ts: i64) -> Result<()> {
        let fx = !self.config.symbol_currency.is_empty();
        let rates: BTreeMap<String, Option<f64>> = self
            .assets
            .keys()
            .map(|s| (s.clone(), self.rate(s)))
            .collect();
        let mut equity = 0.0;
        for (symbol, a) in &mut self.assets {
            let gross_quote = a.cash
                + a.position as f64
                    * a.mark.unwrap_or(0.0)
                    * *self.config.lot_sizes.get(symbol).unwrap_or(&1) as f64;
            let (cash, gross, rate) = if !fx {
                (a.cash - a.fees + a.funding, gross_quote, None)
            } else {
                match rates[symbol] {
                    Some(rate) => (
                        a.cash * rate - a.fees + a.funding,
                        gross_quote * rate,
                        Some(rate),
                    ),
                    None => {
                        ensure!(
                            a.position == 0 && a.cash == 0.0,
                            "fx rate unavailable with open exposure"
                        );
                        (a.funding - a.fees, 0.0, None)
                    }
                }
            };
            let net = gross - a.fees + a.funding;
            equity += net;
            a.peak = a.peak.max(net);
            a.drawdown = a.drawdown.max(a.peak - net);
            let mut row = json!({"ts_ns":ts,"symbol":symbol,"position":a.position,"cash":cash,
                "mid":a.mark,"pnl_gross":gross,"pnl_net":net,"fees":a.fees});
            if fx {
                row["fx_rate"] = json!(rate);
            }
            if !self.config.funding.is_empty() {
                row["funding"] = json!(a.funding);
            }
            self.output.positions.push(row)?;
        }
        self.peak = self.peak.max(equity);
        self.max_drawdown = self.max_drawdown.max(self.peak - equity);
        Ok(())
    }
    fn summary(&self, run_id: String, events: u64) -> Summary {
        let mut gross = 0.0;
        let mut fees = 0.0;
        let mut funding = 0.0;
        let mut turnover = 0.0;
        let mut n = 0;
        let mut accepted = 0;
        let mut filled = 0;
        let mut through = 0;
        let mut throughvol = 0;
        let fx = !self.config.symbol_currency.is_empty();
        let mut per_symbol = BTreeMap::new();
        for (symbol, a) in &self.assets {
            let gross_quote = a.cash
                + a.position as f64
                    * a.mark.unwrap_or(0.0)
                    * *self.config.lot_sizes.get(symbol).unwrap_or(&1) as f64;
            let (pnl, rate) = if !fx {
                (gross_quote, None)
            } else {
                match self.rate(symbol) {
                    Some(rate) => (gross_quote * rate, Some(rate)),
                    None => (0.0, None),
                }
            };
            gross += pnl;
            fees += a.fees;
            funding += a.funding;
            turnover += a.turnover;
            n += a.n_orders;
            accepted += a.accepted_orders;
            filled += a.filled_orders;
            through += a.trade_through_fills;
            throughvol += a.trade_through_volume;
            let mut row = json!({"pnl_gross":pnl,"pnl_net":pnl-a.fees+a.funding,"fees":a.fees,"position":a.position,
                "n_orders":a.n_orders,"accepted_orders":a.accepted_orders,"n_fills":a.n_fills,"turnover":a.turnover,
                "fill_rate":a.filled_orders as f64/a.accepted_orders.max(1) as f64,
                "liquidation_shortfall_qty":a.liquidation_shortfall_qty,
                "max_drawdown":a.drawdown,
                "trade_through_fill_count":a.trade_through_fills,"trade_through_fill_volume":a.trade_through_volume});
            if fx {
                row["currency"] = json!(self.config.currency_of(symbol));
                row["fx_rate"] = json!(rate);
            }
            if !self.config.funding.is_empty() {
                row["funding"] = json!(a.funding);
            }
            per_symbol.insert(symbol.clone(), row);
        }
        Summary {
            run_id,
            pnl_gross: gross,
            pnl_net: gross - fees + funding,
            fees,
            funding: (!self.config.funding.is_empty()).then_some(funding),
            deliveries: (!self.config.spot_groups.is_empty())
                .then(|| self.spot.values().map(|rt| rt.n_deliveries).sum()),
            delivered_cny: (!self.config.spot_groups.is_empty())
                .then(|| self.spot.values().map(|rt| rt.delivered_cny).sum()),
            n_orders: n,
            accepted_orders: accepted,
            fill_rate: filled as f64 / accepted.max(1) as f64,
            turnover,
            max_drawdown: self.max_drawdown,
            trade_through_fill_count: through,
            trade_through_fill_volume: throughvol,
            per_symbol,
            phase_rules: self.rules.iter().cloned().collect(),
            events,
            model_version: if self.config.is_multi_market() { 3 } else { 1 },
        }
    }
}

fn notify(state: &mut State, strategy: &mut dyn Strategy) -> Result<()> {
    for note in std::mem::take(&mut state.notifications) {
        match note {
            Notification::Fill(fill) => strategy.on_fill(&mut Ctx { state }, &fill)?,
            Notification::Done {
                order_id,
                symbol,
                reason,
            } => strategy.on_order_done(&mut Ctx { state }, order_id, &symbol, &reason)?,
        }
    }
    Ok(())
}
fn deliver_due(state: &mut State, strategy: &mut dyn Strategy, to: i64) -> Result<()> {
    while let Some((&key, _)) = state.pending_fills.first_key_value() {
        if key.0 > to {
            break;
        }
        let note = state.pending_fills.remove(&key).unwrap();
        if !state.pending_fills.keys().any(|(due, _)| *due == key.0) {
            state.wakeups.remove(&key.0);
        }
        match note {
            Notification::Fill(fill) => strategy.on_fill(&mut Ctx { state }, &fill)?,
            Notification::Done {
                order_id,
                symbol,
                reason,
            } => strategy.on_order_done(&mut Ctx { state }, order_id, &symbol, &reason)?,
        }
    }
    Ok(())
}
type FundingDays = BTreeMap<NaiveDate, (bool, Option<f64>, Option<String>)>;
type FundingEvents = BTreeMap<i64, Vec<(String, String, f64)>>;
fn funding_events_for(
    funding: &BTreeMap<String, FundingDays>,
    day: NaiveDate,
    window_start: i64,
    window_end: i64,
) -> Result<FundingEvents> {
    let mut events: FundingEvents = BTreeMap::new();
    for (symbol, by_day) in funding {
        let Some(&(trading_day, swaprate, ref clearing)) = by_day.get(&day) else {
            anyhow::bail!("funding {symbol}: day {day} missing from funding file");
        };
        if !trading_day {
            continue;
        }
        let swaprate = swaprate.with_context(|| format!("funding {symbol} {day}: no swaprate"))?;
        let clearing = clearing
            .as_deref()
            .with_context(|| format!("funding {symbol} {day}: no clearing"))?;
        let ts = chrono::DateTime::parse_from_rfc3339(clearing)
            .with_context(|| format!("funding {symbol} {day}: invalid clearing"))?
            .timestamp_nanos_opt()
            .context("funding clearing timestamp overflow")?;
        ensure!(
            (window_start..window_end).contains(&ts),
            "funding {symbol} {day}: clearing outside replay window"
        );
        events
            .entry(ts)
            .or_default()
            .push((day.to_string(), symbol.clone(), swaprate));
    }
    Ok(events)
}
fn accrue_funding(state: &mut State, ts: i64) -> Result<()> {
    let Some(events) = state.funding_events.remove(&ts) else {
        return Ok(());
    };
    for (day, symbol, swaprate) in events {
        let lot = *state.config.lot_sizes.get(&symbol).unwrap_or(&1) as f64;
        let asset = state.assets.get_mut(&symbol).unwrap();
        let amount = -asset.position as f64 * swaprate * lot;
        asset.funding += amount;
        // optional carry fee on the marked notional (e.g. the TOD/TOM swap fee)
        let mut fee = 0.0;
        if let Some(bps) = state.config.funding_fee_bps.get(&symbol) {
            let mark = asset.mark.unwrap_or(0.0);
            fee = asset.position.abs() as f64 * mark * lot * bps / 1e4;
            asset.fees += fee;
        }
        if let Some(table) = &mut state.output.funding {
            table.push(
                json!({"ts_ns":ts,"trading_day":day,"symbol":symbol,"position":asset.position,
                    "swaprate":swaprate,"lot":lot,"amount":amount,"fee":fee}),
            )?;
        }
    }
    Ok(())
}
struct PacketTrade {
    print: TradePrint,
    rows: Vec<(u64, char, bool)>,
    budget: i64,
    row: usize,
    valid: bool,
}
fn complete_packet(state: &mut State, strategy: &mut dyn Strategy, events: &[Event]) -> Result<()> {
    let ts = events[0].ts_ns;
    state.now = ts;
    for symbol in state.config.symbols.clone() {
        let phase = state.phase(&symbol, ts)?;
        state.markets.get_mut(&symbol).unwrap().phase = phase;
    }
    state.activate()?;
    let mut trades: BTreeMap<(u32, u64), PacketTrade> = BTreeMap::new();
    for (row, e) in events
        .iter()
        .enumerate()
        .filter(|(_, e)| e.action == 2 && e.volume > 0)
    {
        let Some(id) = e.trade_id else {
            continue;
        };
        let Some(price) = e.trade_price.filter(|p| *p > 0) else {
            continue;
        };
        if state.seen.contains(&(e.symbol, id)) {
            continue;
        }
        let symbol = &state.config.symbols[e.symbol as usize];
        let trade = trades.entry((e.symbol, id)).or_insert_with(|| PacketTrade {
            print: TradePrint {
                symbol: symbol.clone(),
                ts_ns: ts,
                trade_id: id,
                price,
                qty: e.volume,
                aggressor: None,
            },
            rows: Vec::new(),
            budget: e.volume,
            row,
            valid: true,
        });
        trade.valid &= trade.print.price == price && trade.print.qty == e.volume;
        if trade.rows.len() < 3 {
            trade.rows.push((
                e.order_id,
                e.side,
                state.markets[symbol].book.is_resting(e.order_id),
            ));
        }
    }
    for trade in trades.values_mut() {
        trade.print.aggressor = qr_features::trade_aggressor(&trade.rows)
            .map(|s| if s == 'B' { Side::Buy } else { Side::Sell });
    }
    // pending markout horizons due strictly before this packet resolve at
    // the pre-packet mark; dues == ts resolve at the post-packet mark
    let touched: BTreeSet<String> = events
        .iter()
        .map(|e| state.config.symbols[e.symbol as usize].clone())
        .collect();
    for symbol in &touched {
        state.markout_resolve(symbol, ts, false)?;
    }
    for e in events {
        let symbol = state.config.symbols[e.symbol as usize].clone();
        if e.action == 0 || e.action == 1 {
            for o in state.orders.values_mut().filter(|o| o.symbol == symbol) {
                o.ahead.retain(|(id, _)| *id != e.order_id);
            }
        }
        if e.action == 2 && e.volume > 0 {
            let visible = state.markets[&symbol]
                .book
                .remaining(e.order_id)
                .unwrap_or(0)
                .min(e.volume);
            let mut before = BTreeMap::new();
            for o in state.orders.values_mut().filter(|o| {
                o.active
                    && o.symbol == symbol
                    && o.side.as_char() == e.side
                    && o.price == e.trade_price
            }) {
                before.insert(o.id, o.ahead.iter().map(|(_, q)| *q).sum::<i64>());
                if let Some((_, q)) = o.ahead.iter_mut().find(|(id, _)| *id == e.order_id) {
                    *q -= visible.min(*q);
                }
                o.ahead.retain(|(_, q)| *q > 0);
            }
            if let Some(t) = e.trade_id.and_then(|id| trades.get_mut(&(e.symbol, id))) {
                let passive = t
                    .print
                    .aggressor
                    .map(|s| if s == Side::Buy { 'S' } else { 'B' });
                let eligible = passive == Some(e.side)
                    || (passive.is_none() && t.rows.len() == 1 && t.rows[0].2);
                if eligible && t.valid && state.markets[&symbol].phase.is_tradable() {
                    // orders closer to the queue front consume the print
                    // first; equal depth keeps virtual-ID FIFO order
                    let mut ids = state
                        .orders
                        .values()
                        .filter(|o| o.active && o.symbol == symbol && o.side.as_char() == e.side)
                        .map(|o| o.id)
                        .collect::<Vec<_>>();
                    let volume = !is_full(&state.config.through_fill);
                    ids.sort_by_key(|id| {
                        let o = &state.orders[id];
                        // with a shared print volume the better price is hit first
                        let price = if volume {
                            -o.side.sign() * o.price.unwrap()
                        } else {
                            0
                        };
                        (price, *before.get(id).unwrap_or(&0), *id)
                    });
                    let mut prefix = 0;
                    let mut allocated = 0;
                    for id in ids {
                        let mut o = state.orders.remove(&id).unwrap();
                        let px = o.price.unwrap();
                        let through = if o.side == Side::Buy {
                            t.print.price < px
                        } else {
                            t.print.price > px
                        };
                        if through {
                            let qty = if volume {
                                o.remaining.min(t.budget)
                            } else {
                                o.remaining
                            };
                            if qty > 0 {
                                state.fill(&mut o, px, qty, Execution::Maker(&t.print, true))?;
                            }
                            if volume {
                                t.budget -= qty;
                            }
                        } else if px == t.print.price {
                            prefix = prefix.max(*before.get(&id).unwrap_or(&0));
                            let qty = o
                                .remaining
                                .min((visible - prefix - allocated).max(0))
                                .min(t.budget);
                            if qty > 0 {
                                state.fill(&mut o, px, qty, Execution::Maker(&t.print, false))?;
                                allocated += qty;
                                t.budget -= qty;
                            }
                        }
                        if o.remaining > 0 {
                            state.orders.insert(id, o);
                        }
                    }
                }
            }
        }
        let market = state.markets.get_mut(&symbol).unwrap();
        market.book.apply_in_phase(e, market.phase.clone())?;
    }
    for symbol in &touched {
        state.markets.get_mut(symbol).unwrap().book.finish();
        if let Some(mid) = state.view(symbol).and_then(|v| v.mid()) {
            state.assets.get_mut(symbol).unwrap().mark = Some(mid);
        }
    }
    if !is_full(&state.config.through_fill) {
        state.cross_fills(events)?;
    }
    for symbol in &touched {
        state.markout_resolve(symbol, ts, true)?;
    }
    notify(state, strategy)?;
    deliver_due(state, strategy, ts)?;
    let mut trades = trades.into_iter().collect::<Vec<_>>();
    trades.sort_by_key(|(_, t)| t.row);
    for (key, trade) in trades {
        state.seen.insert(key);
        // strategies see the book at the exchange time T, but their orders
        // reach the market only after the market-data delay of the
        // triggering symbol
        state.callback_delay = state.config.md_latency_of(&trade.print.symbol);
        let result = strategy.on_trade(&mut Ctx { state }, &trade.print);
        state.callback_delay = 0;
        result?;
    }
    for symbol in touched {
        let view = state.view(&symbol).unwrap();
        state.callback_delay = state.config.md_latency_of(&symbol);
        let result = strategy.on_packet(&mut Ctx { state }, &symbol, &view);
        state.callback_delay = 0;
        result?;
    }
    Ok(())
}

struct Timers {
    bar: i64,
    next_bar: i64,
    next_timer: i64,
    ends: BTreeSet<i64>,
}
impl Timers {
    fn new(state: &State, day: NaiveDate) -> Result<Self> {
        Self::range(state, day, day, midnight(day))
    }
    fn range(state: &State, first: NaiveDate, day: NaiveDate, start: i64) -> Result<Self> {
        let bar = qr_features::bar_ns(&state.config.bar)?;
        let mut candidates = BTreeSet::new();
        for windows in state.config.fallback_continuous.values() {
            for w in windows {
                let (_, b) = window_range(w)?;
                candidates.insert(start + b);
            }
        }
        if let Some(calendar) = &state.calendar {
            let mut civil = first;
            while civil <= day {
                for symbol in &state.config.symbols {
                    let market = state.config.market_of(symbol);
                    let section = state.map.section(market, symbol)?;
                    if let Ok(sessions) = calendar.sessions(civil, section) {
                        for session in &sessions.sessions {
                            for value in [&session.start, &session.end]
                                .into_iter()
                                .chain(session.breaks.iter().flat_map(|b| [&b.start, &b.end]))
                            {
                                if let Ok(t) = session_clock(value, market == "futures") {
                                    let boundary = midnight(civil) + t - 1;
                                    let keep = if state.config.is_multi_market() {
                                        boundary >= start
                                    } else {
                                        market != "futures" || boundary >= start
                                    };
                                    if keep {
                                        candidates.insert(boundary);
                                    }
                                }
                            }
                        }
                    }
                }
                civil = civil.succ_opt().context("date overflow")?;
            }
        }
        Ok(Self {
            bar,
            next_bar: (start.div_euclid(bar) + 1) * bar,
            next_timer: start + state.config.timer_ns,
            ends: candidates,
        })
    }
    fn advance(&mut self, state: &mut State, strategy: &mut dyn Strategy, to: i64) -> Result<()> {
        loop {
            let next = self
                .next_bar
                .min(self.next_timer)
                .min(self.ends.first().copied().unwrap_or(i64::MAX))
                .min(state.wakeups.first().copied().unwrap_or(i64::MAX))
                .min(
                    state
                        .funding_events
                        .first_key_value()
                        .map_or(i64::MAX, |(t, _)| *t),
                );
            if next > to {
                break;
            }
            state.now = next;
            for symbol in state.config.symbols.clone() {
                let phase = state.phase(&symbol, next)?;
                state.markets.get_mut(&symbol).unwrap().phase = phase;
            }
            if self.ends.remove(&next) {
                for symbol in state.config.symbols.clone() {
                    if state.markets[&symbol].phase.is_tradable()
                        && !state.phase(&symbol, next + 1)?.is_tradable()
                    {
                        state.flatten(&symbol)?;
                        state.markout_censor(&symbol)?;
                    }
                }
                notify(state, strategy)?;
            }
            accrue_funding(state, next)?;
            deliver_due(state, strategy, next)?;
            while let Some(&wakeup) = state.wakeups.first() {
                if wakeup <= next && !state.pending_fills.keys().any(|(due, _)| *due == wakeup) {
                    state.wakeups.remove(&wakeup);
                } else {
                    break;
                }
            }
            if next == self.next_bar {
                state.snapshot(next)?;
                self.next_bar = self
                    .next_bar
                    .checked_add(self.bar)
                    .context("bar overflow")?;
            }
            if next == self.next_timer {
                strategy.on_timer(&mut Ctx { state })?;
                self.next_timer = self
                    .next_timer
                    .checked_add(state.config.timer_ns)
                    .context("timer overflow")?;
            }
        }
        Ok(())
    }
}
fn digest(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut buffer = [0; 65536];
    let mut hash = 0xcbf29ce484222325u64;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        for b in &buffer[..n] {
            hash = (hash ^ u64::from(*b)).wrapping_mul(0x100000001b3);
        }
    }
    Ok(format!("{hash:016x}"))
}
pub fn run(config: Config) -> Result<PathBuf> {
    run_with_registry(config, &Registry::builtin(), false)
}
pub fn run_reuse(config: Config) -> Result<PathBuf> {
    run_with_registry(config, &Registry::builtin(), true)
}
pub fn run_with_registry(mut config: Config, registry: &Registry, reuse: bool) -> Result<PathBuf> {
    fn absolute(path: &Path) -> Result<PathBuf> {
        let expanded = if let Some(suffix) = path
            .to_str()
            .and_then(|p| p.strip_prefix("~/").or_else(|| p.strip_prefix("~\\")))
        {
            PathBuf::from(
                std::env::var_os("HOME")
                    .or_else(|| std::env::var_os("USERPROFILE"))
                    .context("home directory unavailable")?,
            )
            .join(suffix)
        } else {
            path.into()
        };
        Ok(std::path::absolute(expanded)?)
    }
    config.store = absolute(&config.store)?;
    config.out = absolute(&config.out)?;
    config.calendar = config.calendar.as_ref().map(|p| absolute(p)).transpose()?;
    config.section_map = config
        .section_map
        .as_ref()
        .map(|p| absolute(p))
        .transpose()?;
    config.symbols.sort();
    config.symbols.dedup();
    let market_list: Vec<String> = config
        .symbols
        .iter()
        .map(|s| config.market_of(s).to_owned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let rank_of = |market: &str| market_list.iter().position(|m| m == market).unwrap();
    let multi = market_list.len() > 1;
    if market_list.iter().any(|m| m == "futures") {
        ensure!(
            config.calendar.is_some(),
            "futures trading-date replay requires calendar"
        );
    }
    let (start, end) = config.validate()?;
    let mut days = Vec::new();
    let mut versions = BTreeMap::new();
    let mut day = start;
    loop {
        let mut files = BTreeMap::new();
        let mut missing = Vec::new();
        for market in &market_list {
            let partition = config
                .store
                .join("raw_events")
                .join(format!("market={market}"))
                .join(format!("date={day}"));
            // no partition at all means a non-trading day for this market
            let discovered = if partition.is_dir() {
                qr_store::raw::discover(&partition)?
            } else {
                Vec::new()
            };
            if discovered.is_empty() {
                missing.push(market.clone());
                continue;
            }
            ensure!(discovered.len() == 1, "expected one raw day");
            for path in &discovered[0].files {
                versions.insert(path.to_string_lossy().into_owned(), digest(path)?);
            }
            files.insert(market.clone(), discovered.into_iter().next().unwrap().files);
        }
        if missing.is_empty() {
            days.push((day, files));
        } else if missing.len() < market_list.len() {
            anyhow::bail!(
                "day {day}: missing raw partitions for {}",
                missing.join(", ")
            );
        }
        if day == end {
            break;
        }
        day = day.succ_opt().context("date overflow")?;
    }
    ensure!(
        !days.is_empty(),
        "no trading days with raw partitions in {start}..{end}"
    );
    for path in [&config.calendar, &config.section_map]
        .into_iter()
        .flatten()
    {
        versions.insert(path.to_string_lossy().into_owned(), digest(path)?);
    }
    let mut funding: BTreeMap<String, FundingDays> = BTreeMap::new();
    for (symbol, path) in &config.funding {
        versions.insert(format!("funding:{symbol}"), digest(path)?);
        let text =
            std::fs::read_to_string(path).with_context(|| format!("funding file {symbol}"))?;
        let value: serde_json::Value = serde_json::from_str(&text)?;
        let rows = value
            .get("rows")
            .and_then(|v| v.as_array())
            .context("funding file missing rows")?;
        let mut by_day = BTreeMap::new();
        for row in rows {
            let date: NaiveDate = row
                .get("date")
                .and_then(|v| v.as_str())
                .context("funding row missing date")?
                .parse()
                .context("invalid funding date")?;
            let trading_day = row
                .get("trading_day")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let swaprate = row.get("swaprate").and_then(|v| v.as_f64());
            let clearing = row
                .get("clearing")
                .and_then(|v| v.as_str())
                .map(str::to_owned);
            by_day.insert(date, (trading_day, swaprate, clearing));
        }
        funding.insert(symbol.clone(), by_day);
    }
    for (name, g) in &config.spot_groups {
        versions.insert(format!("settlement:{name}"), digest(&g.settlement)?);
    }
    if config.strategy == "signal"
        || (config.strategy == "basket"
            && config.params.get("mode").and_then(|v| v.as_str()) == Some("file"))
    {
        let path = config
            .params
            .get("path")
            .and_then(|v| v.as_str())
            .context("signal path required")?;
        versions.insert(format!("signal:{path}"), digest(Path::new(path))?);
    }
    versions.insert(
        "model:qr-sim".into(),
        format!(
            "{}/model-{}",
            env!("CARGO_PKG_VERSION"),
            if multi {
                3
            } else if config.market == "futures" || config.strategy == "signal" {
                2
            } else {
                1
            }
        ),
    );
    let canonical = toml::to_string(&config)?;
    let version_text = serde_json::to_string_pretty(&versions)?;
    let mut hash = 0xcbf29ce484222325u64;
    for b in canonical.bytes().chain(version_text.bytes()) {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    let id = format!("sim-v1-{hash:016x}");
    let root = config.out.join("runs");
    if reuse && root.join(&id).join("summary.json").is_file() {
        return Ok(root.join(&id));
    }
    std::fs::create_dir_all(&root)?;
    let temp = tempfile::Builder::new()
        .prefix(".qr-sim-")
        .tempdir_in(&root)?;
    let config = Arc::new(config);
    let mut strategy = registry.create(&config)?;
    let mut state = State::new(config.clone(), temp.path())?;
    let mut count = 0;
    for (day, files) in days {
        let symbol_files = config
            .symbols
            .iter()
            .map(|s| files[config.market_of(s)].clone())
            .collect::<Vec<_>>();
        let ranks = config
            .symbols
            .iter()
            .map(|s| rank_of(config.market_of(s)))
            .collect::<Vec<_>>();
        let mut replay = replay::Replay::new(&symbol_files, &config.symbols, &ranks, multi)?;
        let mut first_ts: BTreeMap<String, i64> = BTreeMap::new();
        for (i, symbol) in config.symbols.iter().enumerate() {
            if let Some(e) = replay.head(i) {
                first_ts
                    .entry(config.market_of(symbol).to_owned())
                    .and_modify(|t| *t = (*t).min(e.ts_ns))
                    .or_insert(e.ts_ns);
            }
        }
        let first_event = replay.next()?;
        let mut window_start = i64::MAX;
        let mut window_end = 0;
        let mut market_windows: BTreeMap<&str, (i64, i64)> = BTreeMap::new();
        state.windows.clear();
        for market in &market_list {
            let start = if market == "futures" {
                if multi {
                    first_ts
                        .get(market)
                        .map_or(midnight(day), |t| t.div_euclid(SECOND) * SECOND)
                } else {
                    first_event
                        .as_ref()
                        .map_or(midnight(day), |e| e.ts_ns.div_euclid(SECOND) * SECOND)
                }
            } else {
                midnight(day)
            };
            let mut end = midnight(day) + DAY;
            if market == "futures" {
                let calendar = state.calendar.as_ref().unwrap();
                for symbol in &config.symbols {
                    if config.market_of(symbol) != market {
                        continue;
                    }
                    let section = state.map.section(market, symbol)?;
                    for session in &calendar.sessions(day, section)?.sessions {
                        for value in [&session.start, &session.end] {
                            if let Ok(t) = session_clock(value, true) {
                                let boundary = midnight(day) + t;
                                if calendar
                                    .trading_day(section, boundary)?
                                    .is_some_and(|d| d > day)
                                {
                                    end = end.min(boundary);
                                }
                            }
                        }
                    }
                }
            }
            market_windows.insert(market, (start, end));
            if multi {
                for symbol in &config.symbols {
                    if config.market_of(symbol) == market {
                        state.windows.insert(symbol.clone(), (start, end));
                    }
                }
            }
            window_start = window_start.min(start);
            window_end = window_end.max(end);
        }
        state.funding_events = funding_events_for(&funding, day, window_start, window_end)?;
        let futures = market_list.iter().any(|m| m == "futures");
        state.markets.clear();
        state.seen.clear();
        state.now = window_start;
        for symbol in &config.symbols {
            state.markets.insert(
                symbol.clone(),
                Market {
                    book: Book::new(Options {
                        levels: config.depth,
                        snapshot_ns: i64::MAX,
                        ..Options::default()
                    })?,
                    phase: Phase::Unknown,
                },
            );
        }
        for symbol in &config.symbols {
            let phase = state.phase(symbol, state.now)?;
            state.markets.get_mut(symbol).unwrap().phase = phase;
        }
        state.spot_start_day(day)?;
        strategy.on_start_day(&mut Ctx { state: &mut state }, day)?;
        let mut timers = if futures {
            Timers::range(
                &state,
                qr_calendar::msk_date(window_start),
                day,
                window_start,
            )?
        } else {
            Timers::new(&state, day)?
        };
        let mut packet: Vec<Event> = Vec::new();
        let mut next = first_event;
        while let Some(event) = next {
            next = replay.next()?;
            let symbol = &config.symbols[event.symbol as usize];
            let market = config.market_of(symbol);
            let attributed = if market == "futures" {
                let section = state.map.section(market, symbol)?;
                state
                    .calendar
                    .as_ref()
                    .unwrap()
                    .trading_day(section, event.ts_ns)?
                    .or(Some(qr_calendar::msk_date(event.ts_ns).max(day)))
            } else {
                Some(qr_calendar::msk_date(event.ts_ns))
            };
            ensure!(
                attributed == Some(day) && event.ts_ns < market_windows[market].1,
                "event outside day partition"
            );
            if let Some(last) = packet.last() {
                ensure!(event.ts_ns >= last.ts_ns, "global timestamp regression");
                if event.ts_ns != last.ts_ns {
                    timers.advance(&mut state, strategy.as_mut(), packet[0].ts_ns)?;
                    complete_packet(&mut state, strategy.as_mut(), &packet)?;
                    packet.clear();
                }
            }
            ensure!(
                packet.len() < config.max_packet_events,
                "timestamp packet exceeds configured memory bound"
            );
            packet.push(event);
            count += 1;
        }
        if !packet.is_empty() {
            timers.advance(&mut state, strategy.as_mut(), packet[0].ts_ns)?;
            complete_packet(&mut state, strategy.as_mut(), &packet)?;
        }
        timers.advance(&mut state, strategy.as_mut(), window_end - 1)?;
        state.now = window_end - 1;
        for symbol in &config.symbols {
            let phase = state.phase(symbol, state.now)?;
            state.markets.get_mut(symbol).unwrap().phase = phase;
            if state.markets[symbol].phase.is_tradable() {
                state.flatten(symbol)?;
            }
            state.markout_censor(symbol)?;
        }
        notify(&mut state, strategy.as_mut())?;
        deliver_due(&mut state, strategy.as_mut(), i64::MAX)?;
        strategy.on_end_day(&mut Ctx { state: &mut state }, day)?;
        for symbol in &config.symbols {
            state.cancel_all(symbol, "end day")?;
        }
        state.spot_end_day(day)?;
        let bar = qr_features::bar_ns(&config.bar)?;
        let end_ts = window_end;
        if day == end || end_ts.rem_euclid(bar) == 0 {
            let label = ((end_ts - 1).div_euclid(bar) + 1)
                .checked_mul(bar)
                .context("bar end overflow")?;
            state.snapshot(label)?;
        }
    }
    let summary = state.summary(id.clone(), count);
    state.output.close()?;
    std::fs::write(
        temp.path().join("summary.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    std::fs::write(temp.path().join("run.toml"), canonical)?;
    std::fs::write(temp.path().join("data_versions.json"), version_text)?;
    let destination = root.join(id);
    std::fs::create_dir_all(&destination)?;
    for name in [
        "orders.parquet",
        "fills.parquet",
        "positions.parquet",
        "summary.json",
        "run.toml",
        "data_versions.json",
    ] {
        qr_store::publish_file(&temp.path().join(name), &destination.join(name))?;
    }
    let markouts = temp.path().join("markouts.parquet");
    if markouts.exists() {
        qr_store::publish_file(&markouts, &destination.join("markouts.parquet"))?;
    }
    let strategy_log = temp.path().join("strategy_log.parquet");
    if strategy_log.exists() {
        qr_store::publish_file(&strategy_log, &destination.join("strategy_log.parquet"))?;
    }
    let funding_log = temp.path().join("funding.parquet");
    if funding_log.exists() {
        qr_store::publish_file(&funding_log, &destination.join("funding.parquet"))?;
    }
    Ok(destination)
}
