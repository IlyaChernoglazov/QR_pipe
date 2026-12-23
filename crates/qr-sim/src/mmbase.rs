//! `mm_baseline`: large-tick queue market maker.
//!
//! Resting orders at the best bid/ask (up to `levels` price levels per
//! side), designed to KEEP queue priority (unlike `passive_mm`, which
//! cancels on every BBO change): an order is only cancelled when its
//! desired price leaves the wanted list. Inventory skew backs off the
//! position-increasing side, time windows gate quoting, and an optional
//! absolute-vol policy (`vol_file`: sigma2_trade forecast in bp^2/trade
//! plus the RAW rv_hi/n_trades upper band) scales presence, size, the
//! Avellaneda-Stoikov skew, the risk cap and a deep sweep-catcher order
//! by sigma_tau = sqrt(sigma2_trade * lambda_hat * tau) in ticks. The
//! last window's `unwind_s` tail quotes only the reducing side and a
//! market order flattens any residual at the window end.
//!
//! `levels > 1` also pre-places backup quotes one tick behind the top
//! level, so they sit at the queue front when the top level becomes best.
//! `quote_symbols` restricts which universe symbols are quoted; a
//! `lead_symbols` table (MSK date -> symbol) names a lead instrument per
//! day that is never quoted: when its mid moves >= `lead_move_half_ticks`
//! half ticks, the adverse-side TOP level of each quote symbol is pulled
//! for `lead_hold_ms` ms (with levels=1 the whole side is pulled, with
//! levels=2 only the backup stays — the point of pre-placement).
use crate::signal::Source;
use crate::*;
use std::collections::{BTreeSet, HashSet, VecDeque};

const MS: i64 = 1_000_000;
const LN2: f64 = std::f64::consts::LN_2;

#[derive(Default)]
struct LeadDay {
    ref2: Option<i64>,
    hold_bid_until: i64,
    hold_ask_until: i64,
}

/// Per-quote-symbol live vol state: the trade-rate EWMA feeding
/// sigma_tau, the nowcast ring buffer of squared 1e4-log-mid moves over
/// `vol_nowcast_ms`, and the presence hysteresis flags.
#[derive(Default)]
pub(crate) struct VolSym {
    last_trade_ts: Option<i64>,
    pub(crate) lambda: f64,
    last_log_mid: Option<f64>,
    rv: VecDeque<(i64, f64)>,
    rv_sum: f64,
    l1_hot: bool,
    all_hot: bool,
}

pub(crate) struct MmBaseline {
    size: i64,
    max_inventory: i64,
    tick: i64,
    skew_step: i64,
    improve_min_spread: i64,
    windows: Vec<(i64, i64)>,
    unwind_ns: i64,
    sources: BTreeMap<String, Source>,
    vrows: BTreeMap<String, VecDeque<(i64, Vec<f64>)>>,
    vlatest: BTreeMap<String, (i64, Vec<f64>)>,
    flattened: BTreeMap<String, bool>,
    levels: i64,
    quote_symbols: BTreeSet<String>,
    lead_symbols: BTreeMap<NaiveDate, String>,
    lead_move: i64,
    lead_hold_ns: i64,
    lead_tick: i64,
    lead: Option<LeadDay>,
    pub(crate) vol: BTreeMap<String, VolSym>,
    vol_lambda_hl_s: f64,
    vol_tau_ns: i64,
    vol_nowcast_ns: i64,
    vol_nowcast_cap: f64,
    vol_l1: Option<(f64, f64)>,
    vol_all: Option<(f64, f64)>,
    vol_size_ref: f64,
    vol_gamma: f64,
    vol_risk_ticks: f64,
    deep_z: f64,
    deep_tau_ns: i64,
    deep_max_k: i64,
    deep_size: i64,
}

const PARAMS: &[&str] = &[
    "size",
    "max_inventory",
    "tick_size",
    "skew_step",
    "improve_min_spread_ticks",
    "windows",
    "unwind_s",
    "vol_file",
    "vol_lambda_halflife_s",
    "vol_tau_ms",
    "vol_nowcast_ms",
    "vol_nowcast_cap",
    "vol_l1_off",
    "vol_l1_on",
    "vol_all_off",
    "vol_all_on",
    "vol_size_ref",
    "vol_gamma",
    "vol_risk_ticks",
    "deep_z",
    "deep_tau_ms",
    "deep_max_k",
    "deep_size",
    "levels",
    "quote_symbols",
    "lead_symbols",
    "lead_move_half_ticks",
    "lead_hold_ms",
    "lead_tick_size",
];

impl MmBaseline {
    pub(crate) fn new(c: &Config) -> Result<Self> {
        strategies::keys(c, PARAMS)?;
        let float = |key: &str, default: f64| -> Result<f64> {
            c.params
                .get(key)
                .map(|v| {
                    v.as_float()
                        .or_else(|| v.as_integer().map(|x| x as f64))
                        .with_context(|| format!("{key} must be numeric"))
                })
                .unwrap_or(Ok(default))
        };
        // a (on, off) hysteresis pair: both required, on < off
        let hysteresis = |c: &Config, on: &str, off: &str| -> Result<Option<(f64, f64)>> {
            let get = |k: &str| -> Result<Option<f64>> {
                c.params
                    .get(k)
                    .map(|v| {
                        v.as_float()
                            .or_else(|| v.as_integer().map(|x| x as f64))
                            .with_context(|| format!("{k} must be numeric"))
                    })
                    .transpose()
            };
            match (get(on)?, get(off)?) {
                (None, None) => Ok(None),
                (Some(on_v), Some(off_v)) => {
                    ensure!(on_v < off_v, "{on} must be < {off}");
                    Ok(Some((on_v, off_v)))
                }
                _ => anyhow::bail!("{on} and {off} must be set together"),
            }
        };
        let windows = match c.params.get("windows") {
            Some(value) => value
                .as_array()
                .context("windows must be an array")?
                .iter()
                .map(|v| window_range(v.as_str().context("windows entries must be strings")?))
                .collect::<Result<Vec<_>>>()?,
            None => vec![
                window_range("10:01:00-13:59:00")?,
                window_range("14:06:00-18:44:00")?,
            ],
        };
        let lead_symbols: BTreeMap<NaiveDate, String> = match c.params.get("lead_symbols") {
            Some(value) => value
                .as_table()
                .context("lead_symbols must be a table")?
                .iter()
                .map(|(k, v)| {
                    let day = NaiveDate::parse_from_str(k, "%Y-%m-%d").with_context(|| {
                        format!("lead_symbols key {k:?} is not a YYYY-MM-DD date")
                    })?;
                    let symbol = v
                        .as_str()
                        .context("lead_symbols values must be symbols (strings)")?;
                    Ok((day, symbol.to_string()))
                })
                .collect::<Result<_>>()?,
            None => BTreeMap::new(),
        };
        let quote_symbols: BTreeSet<String> = match c.params.get("quote_symbols") {
            Some(value) => value
                .as_array()
                .context("quote_symbols must be an array")?
                .iter()
                .map(|v| {
                    Ok(v.as_str()
                        .context("quote_symbols entries must be strings")?
                        .to_string())
                })
                .collect::<Result<_>>()?,
            None => c
                .symbols
                .iter()
                .filter(|s| !lead_symbols.values().any(|l| l == *s))
                .cloned()
                .collect(),
        };
        let universe: HashSet<&String> = c.symbols.iter().collect();
        for s in &quote_symbols {
            ensure!(universe.contains(s), "quote_symbols {s} is not in symbols");
        }
        for (day, lead) in &lead_symbols {
            ensure!(
                universe.contains(lead),
                "lead_symbols {lead} is not in symbols"
            );
            ensure!(
                !quote_symbols.contains(lead),
                "lead_symbols {lead} ({day}) is also in quote_symbols"
            );
        }
        let mut s = Self {
            size: strategies::parameter(c, "size", 1)?,
            max_inventory: strategies::parameter(c, "max_inventory", 10)?,
            tick: strategies::parameter(c, "tick_size", 0)?,
            skew_step: strategies::parameter(c, "skew_step", 0)?,
            improve_min_spread: strategies::parameter(c, "improve_min_spread_ticks", 0)?,
            unwind_ns: strategies::parameter(c, "unwind_s", 300)?
                .checked_mul(SECOND)
                .context("unwind_s overflow")?,
            sources: BTreeMap::new(),
            windows,
            vrows: BTreeMap::new(),
            vlatest: BTreeMap::new(),
            flattened: BTreeMap::new(),
            levels: strategies::parameter(c, "levels", 1)?,
            quote_symbols,
            lead_symbols,
            lead_move: strategies::parameter(c, "lead_move_half_ticks", 0)?,
            lead_hold_ns: strategies::parameter(c, "lead_hold_ms", 200)?
                .checked_mul(MS)
                .context("lead_hold_ms overflow")?,
            lead_tick: strategies::parameter(c, "lead_tick_size", 0)?,
            lead: None,
            vol: BTreeMap::new(),
            vol_lambda_hl_s: float("vol_lambda_halflife_s", 30.0)?,
            vol_tau_ns: strategies::parameter(c, "vol_tau_ms", 100)?
                .checked_mul(MS)
                .context("vol_tau_ms overflow")?,
            vol_nowcast_ns: strategies::parameter(c, "vol_nowcast_ms", 0)?
                .checked_mul(MS)
                .context("vol_nowcast_ms overflow")?,
            vol_nowcast_cap: float("vol_nowcast_cap", 4.0)?,
            vol_l1: hysteresis(c, "vol_l1_on", "vol_l1_off")?,
            vol_all: hysteresis(c, "vol_all_on", "vol_all_off")?,
            vol_size_ref: float("vol_size_ref", 0.0)?,
            vol_gamma: float("vol_gamma", 0.0)?,
            vol_risk_ticks: float("vol_risk_ticks", 0.0)?,
            deep_z: float("deep_z", 0.0)?,
            deep_tau_ns: strategies::parameter(c, "deep_tau_ms", 5000)?
                .checked_mul(MS)
                .context("deep_tau_ms overflow")?,
            deep_max_k: strategies::parameter(c, "deep_max_k", 6)?,
            deep_size: strategies::parameter(c, "deep_size", 0)?,
        };
        if s.lead_tick == 0 {
            s.lead_tick = s.tick;
        }
        if s.deep_size == 0 {
            s.deep_size = s.size;
        }
        ensure!(
            s.size > 0
                && s.max_inventory > 0
                && s.tick > 0
                && s.skew_step >= 0
                && s.improve_min_spread >= 0
                && s.unwind_ns >= 0
                && s.vol_lambda_hl_s > 0.0
                && s.vol_tau_ns > 0
                && s.vol_nowcast_ns >= 0
                && s.vol_nowcast_cap >= 1.0
                && s.vol_size_ref >= 0.0
                && s.vol_gamma >= 0.0
                && s.vol_risk_ticks >= 0.0
                && s.deep_z >= 0.0
                && s.deep_tau_ns > 0
                && s.deep_max_k > 0
                && s.deep_size > 0
                && s.levels >= 1
                && s.lead_move >= 0
                && s.lead_hold_ns >= 0
                && s.lead_tick > 0
                && !s.windows.is_empty()
                && s.windows.windows(2).all(|w| w[0].1 <= w[1].0),
            "invalid mm_baseline params"
        );
        if let Some(path) = c.params.get("vol_file").and_then(|v| v.as_str()) {
            ensure!(!path.is_empty(), "empty vol_file");
            for symbol in &c.symbols {
                s.sources.insert(
                    symbol.clone(),
                    Source::open_cols(Path::new(path), symbol, &["score", "hi", "width"])?,
                );
            }
        }
        Ok(s)
    }
    /// Latest vol row (score, hi, width) known at `now`, or None.
    fn vol_row(&mut self, symbol: &str, now: i64) -> Result<Option<Vec<f64>>> {
        if let Some(source) = self.sources.get_mut(symbol) {
            let rows = self.vrows.entry(symbol.into()).or_default();
            if rows.is_empty()
                && let Some(row) = source.next(symbol, 0)?
            {
                rows.push_back(row);
            }
            while rows.front().is_some_and(|(ts, _)| *ts <= now) {
                self.vlatest
                    .insert(symbol.into(), rows.pop_front().unwrap());
                if let Some(row) = source.next(symbol, 0)? {
                    rows.push_back(row);
                }
            }
        }
        if let Some(rows) = self.vrows.get_mut(symbol) {
            while rows.front().is_some_and(|(ts, _)| *ts <= now) {
                self.vlatest
                    .insert(symbol.into(), rows.pop_front().unwrap());
            }
        }
        Ok(self.vlatest.get(symbol).map(|(_, v)| v.clone()))
    }
    /// Reconcile one side of the book with a desired (price, qty) list
    /// (best first). One order per wanted price is kept (queue priority);
    /// everything else is cancelled. Level i is wanted iff
    /// position_signed + cum_prev + kept_i < cap, where cum_prev sums the
    /// quantities of wanted levels before i and kept_i is the remaining
    /// of our live order already at that price; for a wanted level
    /// without a kept order qty = min(want_i, cap - position_signed -
    /// pending_cancel - cum_prev), and a pending cancel at that same
    /// price blocks the submit (the `blocked` rule). `cap` is
    /// max_inventory, or the vol risk cap when vol_risk_ticks is active.
    fn reconcile(
        &self,
        ctx: &mut Ctx<'_>,
        symbol: &str,
        side: Side,
        desired: &[(i64, i64)],
        cap: i64,
    ) -> Result<()> {
        let ours: Vec<Order> = ctx
            .open_orders()
            .into_iter()
            .filter(|o| o.symbol == symbol && o.side == side)
            .collect();
        let pending_cancel: i64 = ours
            .iter()
            .filter(|o| o.cancel_at.is_some())
            .map(|o| o.remaining)
            .sum();
        let position = ctx.position(symbol);
        let position_signed = if side == Side::Buy {
            position
        } else {
            -position
        };
        let mut keep: HashSet<u64> = HashSet::new();
        let mut submits: Vec<(i64, i64)> = Vec::new();
        let mut cum = 0i64;
        for &(px, want) in desired {
            let kept_order = ours
                .iter()
                .find(|o| o.price == Some(px) && o.cancel_at.is_none());
            let kept_i: i64 = ours
                .iter()
                .filter(|o| o.price == Some(px) && o.cancel_at.is_none())
                .map(|o| o.remaining)
                .sum();
            if position_signed + cum + kept_i >= cap {
                continue;
            }
            if let Some(o) = kept_order {
                keep.insert(o.id);
                cum += o.remaining;
            } else {
                // a pending cancel already at this price must not be
                // duplicated; a differing price is a genuine requote
                let blocked = ours
                    .iter()
                    .any(|o| o.cancel_at.is_some() && o.price == Some(px));
                let qty = want.min(cap - position_signed - pending_cancel - cum);
                if qty > 0 && !blocked {
                    submits.push((px, qty));
                    cum += qty;
                }
            }
        }
        for o in &ours {
            if !keep.contains(&o.id) {
                ctx.cancel(o.id)?;
            }
        }
        for (price, qty) in submits {
            let _ = ctx.submit_limit(symbol, side, price, qty);
        }
        Ok(())
    }
    fn evaluate(&mut self, ctx: &mut Ctx<'_>, symbol: &str, book: Option<BookView>) -> Result<()> {
        let now = ctx.now();
        let vrow = self.vol_row(symbol, now)?;
        let offset = now - midnight(ctx.today());
        let (_, last_end) = *self.windows.last().unwrap();
        let in_window = self.windows.iter().any(|&(a, b)| (a..=b).contains(&offset));
        if !in_window {
            for o in ctx.open_orders().into_iter().filter(|o| o.symbol == symbol) {
                ctx.cancel(o.id)?;
            }
            // end of the last window: flatten any residual once
            if offset > last_end && !self.flattened.get(symbol).copied().unwrap_or(false) {
                self.flattened.insert(symbol.into(), true);
                let position = ctx.position(symbol);
                if position != 0 {
                    let _ = ctx.submit_market(
                        symbol,
                        if position > 0 { Side::Sell } else { Side::Buy },
                        position.abs(),
                    );
                }
            }
            return Ok(());
        }
        let unwinding = offset > last_end - self.unwind_ns;
        let position = ctx.position(symbol);
        let Some(book) = book else { return Ok(()) };
        // ---- vol policy state (inactive unless vol_file + trades seen)
        let vs = self.vol.entry(symbol.into()).or_default();
        let lambda = match vs.last_trade_ts {
            None => 0.0,
            Some(last) => {
                let dt = (now - last) as f64 / SECOND as f64;
                vs.lambda * (-dt * LN2 / self.vol_lambda_hl_s).exp()
            }
        };
        // sigma_*_ticks: sqrt(bp^2/trade * trades/s * s) *1e-4 * mid/tick
        let mid2 = match (book.bid, book.ask) {
            (Some(b), Some(a)) if b.price < a.price => Some(b.price + a.price),
            _ => None,
        };
        let mid_ticks = mid2.map(|m2| m2 as f64 / (2.0 * self.tick as f64));
        let mut sigma_tau2 = None;
        let mut sigma_hi_tau2 = None;
        let mut sigma_hi_deep2 = None;
        if let (Some(row), Some(mt)) = (&vrow, mid_ticks)
            && lambda > 0.0
        {
            let tau_s = self.vol_tau_ns as f64 / SECOND as f64;
            let deep_s = self.deep_tau_ns as f64 / SECOND as f64;
            sigma_tau2 = Some(row[0] * lambda * tau_s * mt * mt * 1e-8);
            sigma_hi_tau2 = Some(row[1] * lambda * tau_s * mt * mt * 1e-8);
            sigma_hi_deep2 = Some(row[1] * lambda * deep_s * mt * mt * 1e-8);
            // nowcast: realized squared mid moves over W vs the
            // forecast-expected; upward-only breakout multiplier
            if self.vol_nowcast_ns > 0 {
                let w_s = self.vol_nowcast_ns as f64 / SECOND as f64;
                let expected = row[0] * lambda * w_s;
                if expected > 0.0 {
                    let m = (self.vol.get(symbol).map(|v| v.rv_sum).unwrap_or(0.0) / expected)
                        .clamp(1.0, self.vol_nowcast_cap);
                    for s2 in [&mut sigma_tau2, &mut sigma_hi_tau2, &mut sigma_hi_deep2] {
                        *s2 = s2.map(|x| x * m);
                    }
                }
            }
        }
        let vol_active = sigma_tau2.is_some();
        // presence hysteresis
        if let Some(sig2) = sigma_tau2 {
            let sig = sig2.sqrt();
            let vs = self.vol.get_mut(symbol).unwrap();
            if let Some((on, off)) = self.vol_l1 {
                if sig > off {
                    vs.l1_hot = true;
                } else if sig < on {
                    vs.l1_hot = false;
                }
            }
            if let Some((on, off)) = self.vol_all {
                if sig > off {
                    vs.all_hot = true;
                } else if sig < on {
                    vs.all_hot = false;
                }
            }
        }
        if unwinding && position == 0 || self.vol.get(symbol).is_some_and(|v| v.all_hot) {
            for o in ctx.open_orders().into_iter().filter(|o| o.symbol == symbol) {
                ctx.cancel(o.id)?;
            }
            return Ok(());
        }
        if !book.phase.is_tradable() {
            return Ok(());
        }
        let (Some(bid), Some(ask)) = (book.bid, book.ask) else {
            return Ok(());
        };
        if bid.price >= ask.price {
            return Ok(());
        }
        let improve = self.improve_min_spread > 0
            && ask.price - bid.price >= self.improve_min_spread * self.tick;
        let mut bid_px = bid.price + if improve { self.tick } else { 0 };
        let mut ask_px = ask.price - if improve { self.tick } else { 0 };
        if position != 0 {
            // Avellaneda-Stoikov: reservation shift |q|*gamma*sigma^2 in
            // ticks when vol_gamma is armed (and vol active), else the
            // fixed skew_step ladder
            let n = if self.vol_gamma > 0.0 && vol_active {
                (position.unsigned_abs() as f64 * self.vol_gamma * sigma_tau2.unwrap()).floor()
                    as i64
            } else if self.skew_step > 0 {
                position.unsigned_abs() as i64 / self.skew_step
            } else {
                0
            };
            if position > 0 {
                bid_px -= n * self.tick;
            } else {
                ask_px += n * self.tick;
            }
        }
        bid_px = bid_px.min(ask.price - self.tick);
        ask_px = ask_px.max(bid.price + self.tick);
        // per-level size: size * min(1, ref/sigma_tau) when armed
        let lvl_qty = if self.vol_size_ref > 0.0 && vol_active {
            let sig = sigma_tau2.unwrap().sqrt();
            (self.size as f64 * (self.vol_size_ref / sig).min(1.0))
                .round()
                .max(1.0) as i64
        } else {
            self.size
        };
        let deep_qty = if self.vol_size_ref > 0.0 && vol_active {
            let sig = sigma_tau2.unwrap().sqrt();
            (self.deep_size as f64 * (self.vol_size_ref / sig).min(1.0))
                .round()
                .max(1.0) as i64
        } else {
            self.deep_size
        };
        // desired levels, best first: [b, b-tick, ...] / [a, a+tick, ...];
        // a lead hold or a vol_l1_hot burst drops the TOP level
        // (levels=1 pulls the whole side, levels>=2 leaves the backups)
        let mut bid_list: Vec<(i64, i64)> = (0..self.levels)
            .map(|i| (bid_px - i * self.tick, lvl_qty))
            .collect();
        let mut ask_list: Vec<(i64, i64)> = (0..self.levels)
            .map(|i| (ask_px + i * self.tick, lvl_qty))
            .collect();
        let l1_hot = self.vol.get(symbol).is_some_and(|v| v.l1_hot);
        if let Some(lead) = &self.lead {
            if now < lead.hold_bid_until && !bid_list.is_empty() {
                bid_list.remove(0);
            }
            if now < lead.hold_ask_until && !ask_list.is_empty() {
                ask_list.remove(0);
            }
        }
        if l1_hot {
            if !bid_list.is_empty() {
                bid_list.remove(0);
            }
            if !ask_list.is_empty() {
                ask_list.remove(0);
            }
        }
        // deep sweep catcher: k ticks behind the top desired price,
        // k = clamp(ceil(deep_z * sigma_hi@deep_tau), levels+1, max_k);
        // a live order within [k-1, k+1] ticks keeps its price
        if self.deep_z > 0.0
            && let Some(s2h) = sigma_hi_deep2
        {
            let k = (self.deep_z * s2h.sqrt()).ceil() as i64;
            let k = k.clamp(self.levels + 1, self.deep_max_k);
            for (side, top, list) in [
                (Side::Buy, bid_px, &mut bid_list),
                (Side::Sell, ask_px, &mut ask_list),
            ] {
                let open = ctx.open_orders();
                let kept_px = open
                    .iter()
                    .filter(|o| o.symbol == symbol && o.side == side)
                    .filter(|o| o.cancel_at.is_none())
                    .find_map(|o| {
                        let d = (top - o.price?) / self.tick;
                        let d = if side == Side::Buy { d } else { -d };
                        (d >= k - 1 && d <= k + 1).then_some(o.price?)
                    });
                let px = kept_px.unwrap_or_else(|| {
                    if side == Side::Buy {
                        top - k * self.tick
                    } else {
                        top + k * self.tick
                    }
                });
                if list.iter().all(|(p, _)| *p != px) {
                    list.push((px, deep_qty));
                }
            }
        }
        // reconcile walks levels best-first and keeps a level only if
        // position + cumulated wanted quantity leaves inventory room
        // (reduces to the old bid_fits/ask_fits for levels=1)
        let position_now = ctx.position(symbol);
        let (bid_on, ask_on) = if unwinding {
            // last-window tail: only the inventory-reducing side
            (position_now < 0, position_now > 0)
        } else {
            (true, true)
        };
        let cap = if self.vol_risk_ticks > 0.0 && vol_active {
            self.max_inventory
                .min((self.vol_risk_ticks / sigma_hi_tau2.unwrap().sqrt()).floor() as i64)
                .max(0)
        } else {
            self.max_inventory
        };
        self.reconcile(
            ctx,
            symbol,
            Side::Buy,
            if bid_on { &bid_list } else { &[] },
            cap,
        )?;
        self.reconcile(
            ctx,
            symbol,
            Side::Sell,
            if ask_on { &ask_list } else { &[] },
            cap,
        )?;
        Ok(())
    }
    /// The lead symbol for `day` when the trigger is armed
    /// (lead_move_half_ticks > 0 and the day has an entry).
    fn lead_today(&self, day: NaiveDate) -> Option<&String> {
        (self.lead_move > 0).then(|| self.lead_symbols.get(&day))?
    }
    /// Lead packet: update ref2/holds from the lead book, then evaluate
    /// every quote symbol on its own book.
    fn on_lead_packet(&mut self, ctx: &mut Ctx<'_>, book: &BookView) -> Result<()> {
        let now = ctx.now();
        let lead = self.lead.get_or_insert_with(LeadDay::default);
        if book.phase.is_tradable()
            && let (Some(bid), Some(ask)) = (book.bid, book.ask)
            && bid.price < ask.price
        {
            let mid2 = bid.price + ask.price;
            match lead.ref2 {
                None => lead.ref2 = Some(mid2),
                Some(ref2) => {
                    let d = mid2 - ref2;
                    if d.abs() >= self.lead_move * self.lead_tick {
                        lead.ref2 = Some(mid2);
                        if d < 0 {
                            lead.hold_bid_until = now + self.lead_hold_ns;
                        } else {
                            lead.hold_ask_until = now + self.lead_hold_ns;
                        }
                    }
                }
            }
        }
        for q in self.quote_symbols.clone() {
            let book = ctx.book(&q);
            self.evaluate(ctx, &q, book)?;
        }
        Ok(())
    }
    /// Push the packet mid into the nowcast ring buffer (squared
    /// 1e4-log-mid changes over `vol_nowcast_ms`).
    fn note_mid(&mut self, symbol: &str, now: i64, book: &BookView) {
        if self.vol_nowcast_ns == 0 || self.sources.is_empty() {
            return;
        }
        let (Some(bid), Some(ask)) = (book.bid, book.ask) else {
            return;
        };
        if bid.price >= ask.price {
            return;
        }
        let log_mid = 1e4 * ((bid.price + ask.price) as f64 / 2.0).ln();
        let vs = self.vol.entry(symbol.into()).or_default();
        if let Some(prev) = vs.last_log_mid {
            let x2 = (log_mid - prev) * (log_mid - prev);
            vs.rv.push_back((now, x2));
            vs.rv_sum += x2;
        }
        vs.last_log_mid = Some(log_mid);
        let cutoff = now - self.vol_nowcast_ns;
        while vs.rv.front().is_some_and(|(ts, _)| *ts < cutoff) {
            let (_, x2) = vs.rv.pop_front().unwrap();
            vs.rv_sum -= x2;
        }
    }
}

impl Strategy for MmBaseline {
    fn on_start_day(&mut self, _ctx: &mut Ctx<'_>, day: NaiveDate) -> Result<()> {
        self.flattened.clear();
        self.lead = self.lead_today(day).map(|_| LeadDay::default());
        Ok(())
    }
    fn on_packet(&mut self, ctx: &mut Ctx<'_>, symbol: &str, book: &BookView) -> Result<()> {
        let is_lead = self
            .lead_today(ctx.today())
            .is_some_and(|lead| lead == symbol);
        if is_lead {
            return self.on_lead_packet(ctx, book);
        }
        if !self.quote_symbols.contains(symbol) {
            return Ok(());
        }
        self.note_mid(symbol, ctx.now(), book);
        self.evaluate(ctx, symbol, Some(book.clone()))
    }
    fn on_fill(&mut self, ctx: &mut Ctx<'_>, fill: &Fill) -> Result<()> {
        if !self.quote_symbols.contains(&fill.symbol) {
            return Ok(());
        }
        let book = ctx.book(&fill.symbol);
        self.evaluate(ctx, &fill.symbol, book)
    }
    fn on_order_done(
        &mut self,
        ctx: &mut Ctx<'_>,
        _order_id: u64,
        symbol: &str,
        _reason: &str,
    ) -> Result<()> {
        if !self.quote_symbols.contains(symbol) {
            return Ok(());
        }
        let book = ctx.book(symbol);
        self.evaluate(ctx, symbol, book)
    }
    fn on_timer(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        for symbol in ctx.symbols().to_vec() {
            if !self.quote_symbols.contains(&symbol) {
                continue;
            }
            let book = ctx.book(&symbol);
            self.evaluate(ctx, &symbol, book)?;
        }
        Ok(())
    }
    fn on_trade(&mut self, _ctx: &mut Ctx<'_>, trade: &TradePrint) -> Result<()> {
        // trade-rate EWMA feeding sigma_tau: rate decays between prints
        // with half-life vol_lambda_halflife_s. One increment per
        // aggressor EVENT: prints of the same packet share ts_ns, so a
        // multi-counterparty sweep counts once (matches the frozen
        // sigma2_trade units = bp^2 per aggressor event).
        if !self.quote_symbols.contains(&trade.symbol) {
            return Ok(());
        }
        let vs = self.vol.entry(trade.symbol.clone()).or_default();
        if vs.last_trade_ts == Some(trade.ts_ns) {
            return Ok(());
        }
        let dt = match vs.last_trade_ts {
            None => f64::INFINITY,
            Some(last) => (trade.ts_ns - last) as f64 / SECOND as f64,
        };
        vs.lambda =
            vs.lambda * (-dt * LN2 / self.vol_lambda_hl_s).exp() + LN2 / self.vol_lambda_hl_s;
        vs.last_trade_ts = Some(trade.ts_ns);
        Ok(())
    }
}
