//! `mm_baseline`: large-tick queue market maker.
//!
//! One resting order per side at the best bid/ask, designed to KEEP queue
//! priority (unlike `passive_mm`, which cancels on every BBO change):
//! an order is only cancelled when its desired price changes. Inventory
//! skew backs off the position-increasing side, time windows gate quoting,
//! and an optional sigma file backs off or pulls quotes when the forecast
//! is hot. The last window's `unwind_s` tail quotes only the reducing side
//! and a market order flattens any residual at the window end.
use crate::signal::Source;
use crate::*;
use std::collections::VecDeque;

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
        };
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
    /// Reconcile one side of the book with `desired` (None = no quote).
    /// An order already at the desired price is kept (queue priority);
    /// anything else is cancelled and, unless a pending cancel already
    /// sits at the desired price, a fresh order is submitted at `desired`
    /// with qty = min(size, inventory room). Room counts position plus
    /// same-side working quantity, but NOT the orders just cancelled.
    fn reconcile(
        &self,
        ctx: &mut Ctx<'_>,
        symbol: &str,
        side: Side,
        desired: Option<i64>,
    ) -> Result<()> {
        let ours: Vec<Order> = ctx
            .open_orders()
            .into_iter()
            .filter(|o| o.symbol == symbol && o.side == side)
            .collect();
        let keep = desired.and_then(|px| {
            ours.iter()
                .find(|o| o.price == Some(px) && o.cancel_at.is_none())
                .map(|o| o.id)
        });
        let pending_cancel: i64 = ours
            .iter()
            .filter(|o| o.cancel_at.is_some())
            .map(|o| o.remaining)
            .sum();
        for o in &ours {
            if keep != Some(o.id) {
                ctx.cancel(o.id)?;
            }
        }
        let Some(price) = desired else {
            return Ok(());
        };
        if keep.is_some() {
            return Ok(());
        }
        // a pending cancel already at the desired price must not be
        // duplicated; a differing price is a genuine requote
        let blocked = ours
            .iter()
            .any(|o| o.cancel_at.is_some() && o.price == Some(price));
        let position = ctx.position(symbol);
        let room = if side == Side::Buy {
            self.max_inventory - position - pending_cancel
        } else {
            self.max_inventory + position - pending_cancel
        };
        let qty = self.size.min(room);
        if qty > 0 && !blocked {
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
        // the side is only wanted if fresh capacity exists for it:
        // position + same-side working vs max_inventory; working excludes
        // orders about to be cancelled for being off the desired price
        let position_now = ctx.position(symbol);
        let kept = |side: Side, px: i64| -> i64 {
            ctx.open_orders()
                .iter()
                .filter(|o| {
                    o.symbol == symbol
                        && o.side == side
                        && o.price == Some(px)
                        && o.cancel_at.is_none()
                })
                .map(|o| o.remaining)
                .sum()
        };
        let bid_fits = position_now + kept(Side::Buy, bid_px) < self.max_inventory;
        let ask_fits = -position_now + kept(Side::Sell, ask_px) < self.max_inventory;
        let (bid_on, ask_on) = if unwinding {
            // last-window tail: only the inventory-reducing side
            (position_now < 0, position_now > 0)
        } else {
            (bid_fits, ask_fits)
        };
        self.reconcile(ctx, symbol, Side::Buy, bid_on.then_some(bid_px))?;
        self.reconcile(ctx, symbol, Side::Sell, ask_on.then_some(ask_px))?;
        Ok(())
    }
}

impl Strategy for MmBaseline {
    fn on_start_day(&mut self, _ctx: &mut Ctx<'_>, _day: NaiveDate) -> Result<()> {
        self.flattened.clear();
        Ok(())
    }
    fn on_packet(&mut self, ctx: &mut Ctx<'_>, symbol: &str, book: &BookView) -> Result<()> {
        self.evaluate(ctx, symbol, Some(book.clone()))
    }
    fn on_fill(&mut self, ctx: &mut Ctx<'_>, fill: &Fill) -> Result<()> {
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
        let book = ctx.book(symbol);
        self.evaluate(ctx, symbol, book)
    }
    fn on_timer(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        for symbol in ctx.symbols().to_vec() {
            let book = ctx.book(&symbol);
            self.evaluate(ctx, &symbol, book)?;
        }
        Ok(())
    }
}
