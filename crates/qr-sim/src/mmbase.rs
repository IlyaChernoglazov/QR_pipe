//! `mm_baseline`: large-tick queue market maker.
//!
//! Resting orders at the best bid/ask (up to `levels` price levels per
//! side), designed to KEEP queue priority (unlike `passive_mm`, which
//! cancels on every BBO change): an order is only cancelled when its
//! desired price leaves the wanted list. Inventory skew backs off the
//! position-increasing side, time windows gate quoting, and an optional
//! sigma file backs off or pulls quotes when the forecast is hot. The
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

#[derive(Default)]
struct LeadDay {
    ref2: Option<i64>,
    hold_bid_until: i64,
    hold_ask_until: i64,
}

pub(crate) struct MmBaseline {
    size: i64,
    max_inventory: i64,
    tick: i64,
    skew_step: i64,
    improve_min_spread: i64,
    windows: Vec<(i64, i64)>,
    unwind_ns: i64,
    sigma_pull: f64,
    sigma_backoff: f64,
    sigma_backoff_ticks: i64,
    sources: BTreeMap<String, Source>,
    rows: BTreeMap<String, VecDeque<(i64, f64)>>,
    latest: BTreeMap<String, (i64, f64)>,
    flattened: BTreeMap<String, bool>,
    levels: i64,
    quote_symbols: BTreeSet<String>,
    lead_symbols: BTreeMap<NaiveDate, String>,
    lead_move: i64,
    lead_hold_ns: i64,
    lead_tick: i64,
    lead: Option<LeadDay>,
}

const PARAMS: &[&str] = &[
    "size",
    "max_inventory",
    "tick_size",
    "skew_step",
    "improve_min_spread_ticks",
    "windows",
    "unwind_s",
    "sigma_file",
    "sigma_backoff",
    "sigma_backoff_ticks",
    "sigma_pull",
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
            sigma_pull: float("sigma_pull", f64::INFINITY)?,
            sigma_backoff: float("sigma_backoff", f64::INFINITY)?,
            sigma_backoff_ticks: strategies::parameter(c, "sigma_backoff_ticks", 1)?,
            sources: BTreeMap::new(),
            windows,
            rows: BTreeMap::new(),
            latest: BTreeMap::new(),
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
        };
        if s.lead_tick == 0 {
            s.lead_tick = s.tick;
        }
        ensure!(
            s.size > 0
                && s.max_inventory > 0
                && s.tick > 0
                && s.skew_step >= 0
                && s.improve_min_spread >= 0
                && s.unwind_ns >= 0
                && s.sigma_backoff_ticks >= 0
                && s.sigma_backoff > 0.0
                && s.sigma_pull > 0.0
                && s.levels >= 1
                && s.lead_move >= 0
                && s.lead_hold_ns >= 0
                && s.lead_tick > 0
                && !s.windows.is_empty()
                && s.windows.windows(2).all(|w| w[0].1 <= w[1].0),
            "invalid mm_baseline params"
        );
        if let Some(path) = c.params.get("sigma_file").and_then(|v| v.as_str()) {
            ensure!(!path.is_empty(), "empty sigma_file");
            for symbol in &c.symbols {
                s.sources
                    .insert(symbol.clone(), Source::open(Path::new(path), symbol)?);
            }
        }
        Ok(s)
    }
    /// Latest sigma score known at `now` (zero signal latency), or None.
    fn sigma_score(&mut self, symbol: &str, now: i64) -> Result<Option<f64>> {
        if let Some(source) = self.sources.get_mut(symbol) {
            let rows = self.rows.entry(symbol.into()).or_default();
            if rows.is_empty()
                && let Some(row) = source.next(symbol, 0)?
            {
                rows.push_back(row);
            }
            while rows.front().is_some_and(|(ts, _)| *ts <= now) {
                self.latest.insert(symbol.into(), rows.pop_front().unwrap());
                if let Some(row) = source.next(symbol, 0)? {
                    rows.push_back(row);
                }
            }
        }
        if let Some(rows) = self.rows.get_mut(symbol) {
            while rows.front().is_some_and(|(ts, _)| *ts <= now) {
                self.latest.insert(symbol.into(), rows.pop_front().unwrap());
            }
        }
        Ok(self.latest.get(symbol).map(|(_, s)| *s))
    }
    /// Reconcile one side of the book with a desired price list (best
    /// first). One order per wanted price is kept (queue priority);
    /// everything else is cancelled. Level i is wanted iff
    /// position_signed + cum_prev + kept_i < max_inventory, where cum_prev
    /// sums the quantities of wanted levels before i and kept_i is the
    /// remaining of our live order already at that price; for a wanted
    /// level without a kept order qty = min(size, max_inventory -
    /// position_signed - pending_cancel - cum_prev), and a pending cancel
    /// at that same price blocks the submit (the `blocked` rule).
    fn reconcile(
        &self,
        ctx: &mut Ctx<'_>,
        symbol: &str,
        side: Side,
        desired: &[i64],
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
        for &px in desired {
            let kept_order = ours
                .iter()
                .find(|o| o.price == Some(px) && o.cancel_at.is_none());
            let kept_i: i64 = ours
                .iter()
                .filter(|o| o.price == Some(px) && o.cancel_at.is_none())
                .map(|o| o.remaining)
                .sum();
            if position_signed + cum + kept_i >= self.max_inventory {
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
                let qty = self
                    .size
                    .min(self.max_inventory - position_signed - pending_cancel - cum);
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
        let score = self.sigma_score(symbol, now)?;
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
        if unwinding && position == 0 || score.is_some_and(|s| s > self.sigma_pull) {
            for o in ctx.open_orders().into_iter().filter(|o| o.symbol == symbol) {
                ctx.cancel(o.id)?;
            }
            return Ok(());
        }
        let Some(book) = book else { return Ok(()) };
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
        if self.skew_step > 0 && position != 0 {
            let n = position.unsigned_abs() as i64 / self.skew_step;
            if position > 0 {
                bid_px -= n * self.tick;
            } else {
                ask_px += n * self.tick;
            }
        }
        if score.is_some_and(|s| s > self.sigma_backoff) {
            bid_px -= self.sigma_backoff_ticks * self.tick;
            ask_px += self.sigma_backoff_ticks * self.tick;
        }
        bid_px = bid_px.min(ask.price - self.tick);
        ask_px = ask_px.max(bid.price + self.tick);
        // desired levels, best first: [b, b-tick, ...] / [a, a+tick, ...];
        // while a lead hold is active the TOP level is dropped (levels=1
        // pulls the whole side, levels>=2 leaves the backup quotes)
        let mut bid_list: Vec<i64> = (0..self.levels).map(|i| bid_px - i * self.tick).collect();
        let mut ask_list: Vec<i64> = (0..self.levels).map(|i| ask_px + i * self.tick).collect();
        if let Some(lead) = &self.lead {
            if now < lead.hold_bid_until && !bid_list.is_empty() {
                bid_list.remove(0);
            }
            if now < lead.hold_ask_until && !ask_list.is_empty() {
                ask_list.remove(0);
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
        self.reconcile(ctx, symbol, Side::Buy, if bid_on { &bid_list } else { &[] })?;
        self.reconcile(
            ctx,
            symbol,
            Side::Sell,
            if ask_on { &ask_list } else { &[] },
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
}
