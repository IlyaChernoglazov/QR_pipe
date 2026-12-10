//! `pair_twap`: two-leg passive market making around a basis TWAP.
//!
//! Quotes both legs of a futures/spot pair at `mid_other +/- TWAP +/- offset`
//! ticks, take-hedges the opposite leg for the same base-currency amount after
//! every maker fill, and optionally unwinds both legs at `trade_end`.
//!
//! Positions are tracked from delivered `on_fill` notifications only, so fill
//! latency delays hedges; all live orders are tracked in `live` and removed
//! only on `on_order_done`, so risk gating sees orders still pending cancel.
use super::strategies::keys;
use super::*;

#[derive(Clone)]
struct Leg {
    symbol: String,
    tick: f64,
    quote: bool,
    queue_position: Option<f64>,
}
#[derive(Default)]
struct SideRt {
    order: Option<u64>,
    price: Option<i64>,
    last_change: i64,
}
#[derive(Default)]
struct LegRt {
    sides: [SideRt; 2],
    known: i64,
}
#[derive(Clone, Copy, PartialEq)]
enum Role {
    Quote,
    Hedge,
    Entry,
    Unwind,
}
struct LiveOrder {
    leg: usize,
    role: Role,
    remaining: i64, // signed base units
}
pub struct PairTwap {
    legs: [Leg; 2],
    rt: [LegRt; 2],
    live: BTreeMap<u64, LiveOrder>,
    size: i64,
    max_exposure: i64,
    offset: i64,
    edge: Option<f64>,
    requote_ticks: i64,
    twap_start: i64,
    trade_start: i64,
    trade_end: i64,
    unwind: bool,
    min_requote: i64,
    post_only: bool,
    hedge_ioc: bool,
    hedge_slip: i64,
    max_unhedged: i64,
    // runtime state
    twap_sum: f64,
    twap_cov: i64,
    prev_basis: Option<(i64, f64)>,
    unhedged_since: Option<i64>,
    hedge_leg: usize,
    unwinding: bool,
    taker: bool,
    cooldown: i64,
    last_entry: i64,
    last_minute: i64,
    twap_start_ts: i64,
    trade_start_ts: i64,
    trade_end_ts: i64,
}
fn valid(book: &BookView) -> bool {
    book.phase.is_tradable()
        && book
            .bid
            .zip(book.ask)
            .is_some_and(|(b, a)| b.price < a.price)
}
fn floor_tick(units: f64, tick: f64) -> i64 {
    ((units / tick).floor() * tick * PRICE_SCALE as f64).round() as i64
}
fn ceil_tick(units: f64, tick: f64) -> i64 {
    ((units / tick).ceil() * tick * PRICE_SCALE as f64).round() as i64
}
impl PairTwap {
    pub fn new(c: &Config) -> Result<Self> {
        keys(
            c,
            &[
                "legs",
                "size",
                "max_exposure",
                "offset_ticks",
                "edge",
                "requote_ticks",
                "mode",
                "cooldown_ns",
                "twap_start",
                "trade_start",
                "trade_end",
                "unwind_at_end",
                "min_requote_ns",
                "post_only",
                "hedge",
                "hedge_slippage_ticks",
                "max_unhedged_ns",
            ],
        )?;
        let legs_value = c.params.get("legs").context("legs parameter required")?;
        let legs_array = legs_value.as_array().context("legs must be an array")?;
        ensure!(legs_array.len() == 2, "exactly two legs required");
        let mut legs = Vec::new();
        for table in legs_array {
            let table = table.as_table().context("leg must be a table")?;
            ensure!(
                table
                    .keys()
                    .all(|k| ["symbol", "tick", "quote", "queue_position"].contains(&k.as_str())),
                "unknown leg parameter"
            );
            let symbol = table
                .get("symbol")
                .and_then(|v| v.as_str())
                .context("leg symbol required")?;
            ensure!(
                c.symbols.iter().any(|s| s == symbol),
                "leg outside universe"
            );
            let tick = table
                .get("tick")
                .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|x| x as f64)))
                .context("leg tick required")?;
            ensure!(tick.is_finite() && tick > 0.0, "invalid leg tick");
            let quote = table.get("quote").and_then(|v| v.as_bool()).unwrap_or(true);
            let queue_position = table
                .get("queue_position")
                .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|x| x as f64)));
            if let Some(q) = queue_position {
                ensure!(
                    q.is_finite() && (0.0..=1.0).contains(&q),
                    "invalid leg queue_position"
                );
            }
            legs.push(Leg {
                symbol: symbol.to_string(),
                tick,
                quote,
                queue_position,
            });
        }
        ensure!(legs[0].symbol != legs[1].symbol, "duplicate leg symbol");
        let size = int_param(c, "size", 0)?;
        let max_exposure = int_param(c, "max_exposure", 0)?;
        ensure!(
            size > 0 && max_exposure > 0 && size <= max_exposure,
            "invalid size/exposure"
        );
        for leg in &legs {
            let lot = c.lot_sizes.get(&leg.symbol).copied().unwrap_or(1);
            let step = c.qty_step_of(&leg.symbol);
            ensure!(
                size % (lot * step) == 0,
                "size not a multiple of lot*qty_step"
            );
        }
        ensure!(
            !(c.params.contains_key("offset_ticks") && c.params.contains_key("edge")),
            "edge and offset_ticks are mutually exclusive"
        );
        let offset = int_param(c, "offset_ticks", 1)?;
        let edge = match c.params.get("edge") {
            Some(v) => {
                let e = v
                    .as_float()
                    .or_else(|| v.as_integer().map(|x| x as f64))
                    .context("edge must be a number")?;
                ensure!(e.is_finite() && e >= 0.0, "invalid edge");
                Some(e)
            }
            None => None,
        };
        let taker = match c
            .params
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("maker")
        {
            "maker" => false,
            "taker" => true,
            _ => anyhow::bail!("invalid mode"),
        };
        let cooldown = int_param(c, "cooldown_ns", SECOND)?;
        ensure!(cooldown >= 0, "invalid cooldown_ns");
        let requote_ticks = int_param(c, "requote_ticks", 1)?;
        let min_requote = int_param(c, "min_requote_ns", 0)?;
        let hedge_slip = int_param(c, "hedge_slippage_ticks", 2)?;
        let max_unhedged = int_param(c, "max_unhedged_ns", SECOND)?;
        ensure!(
            offset >= 0
                && requote_ticks > 0
                && min_requote >= 0
                && hedge_slip >= 0
                && max_unhedged >= 0,
            "invalid pair_twap params"
        );
        let hedge_ioc = match c
            .params
            .get("hedge")
            .and_then(|v| v.as_str())
            .unwrap_or("market")
        {
            "market" => false,
            "ioc" => true,
            _ => anyhow::bail!("invalid hedge mode"),
        };
        let twap_start = time_param(c, "twap_start", "10:00:00")?;
        let trade_start = time_param(c, "trade_start", "10:05:00")?;
        let trade_end = time_param(c, "trade_end", "18:45:00")?;
        ensure!(
            twap_start <= trade_start && trade_start < trade_end,
            "invalid pair_twap times"
        );
        Ok(Self {
            legs: [legs[0].clone(), legs[1].clone()],
            rt: [LegRt::default(), LegRt::default()],
            live: BTreeMap::new(),
            size,
            max_exposure,
            offset,
            edge,
            requote_ticks,
            twap_start,
            trade_start,
            trade_end,
            unwind: bool_param(c, "unwind_at_end", true)?,
            min_requote,
            post_only: bool_param(c, "post_only", true)?,
            hedge_ioc,
            hedge_slip,
            max_unhedged,
            twap_sum: 0.0,
            twap_cov: 0,
            prev_basis: None,
            unhedged_since: None,
            hedge_leg: 1,
            unwinding: false,
            taker,
            cooldown,
            last_entry: i64::MIN,
            last_minute: i64::MIN,
            twap_start_ts: 0,
            trade_start_ts: 0,
            trade_end_ts: 0,
        })
    }
    fn mid(&self, ctx: &Ctx<'_>, leg: usize) -> Option<f64> {
        ctx.book(&self.legs[leg].symbol).and_then(|b| b.mid())
    }
    fn both_valid(&self, ctx: &Ctx<'_>) -> bool {
        self.legs
            .iter()
            .all(|l| ctx.book(&l.symbol).is_some_and(|b| valid(&b)))
    }
    fn twap(&self) -> Option<f64> {
        (self.twap_cov > 0).then(|| self.twap_sum / self.twap_cov as f64)
    }
    fn pair_position(&self, ctx: &Ctx<'_>) -> i64 {
        self.rt[0].known * ctx.lot(&self.legs[0].symbol)
    }
    fn exposure(&self, ctx: &Ctx<'_>) -> i64 {
        (0..2)
            .map(|i| self.rt[i].known * ctx.lot(&self.legs[i].symbol))
            .sum()
    }
    fn pending_hedge(&self) -> i64 {
        self.live
            .values()
            .filter(|o| o.role != Role::Quote)
            .map(|o| o.remaining)
            .sum()
    }
    // base units of live quote volume that would push the pair long/short
    fn quote_inflight(&self, long: bool) -> i64 {
        self.live
            .values()
            .filter(|o| {
                o.role == Role::Quote
                    && if long {
                        (o.leg == 0 && o.remaining > 0) || (o.leg == 1 && o.remaining < 0)
                    } else {
                        (o.leg == 0 && o.remaining < 0) || (o.leg == 1 && o.remaining > 0)
                    }
            })
            .map(|o| o.remaining.abs())
            .sum()
    }
    fn integrate(&mut self, ctx: &Ctx<'_>, now: i64) {
        if let Some((t, b)) = self.prev_basis {
            let from = t.max(self.twap_start_ts);
            if now > from {
                self.twap_sum += b * (now - from) as f64;
                self.twap_cov += now - from;
            }
        }
        self.prev_basis = if self.both_valid(ctx) {
            match (self.mid(ctx, 0), self.mid(ctx, 1)) {
                (Some(f), Some(s)) => Some((now, f - s)),
                _ => None,
            }
        } else {
            None
        };
    }
    fn qty(&self, ctx: &Ctx<'_>, leg: usize) -> i64 {
        self.size / ctx.lot(&self.legs[leg].symbol)
    }
    fn targets(&self, ctx: &Ctx<'_>, twap: f64) -> [Option<(i64, i64)>; 2] {
        let mut out = [None, None];
        let (Some(mid_f), Some(mid_s)) = (self.mid(ctx, 0), self.mid(ctx, 1)) else {
            return out;
        };
        // worst-case exposure: count all live quote volume on each side,
        // including orders whose cancels are still in flight
        let p = self.pair_position(ctx);
        let long_ok = p + self.quote_inflight(true) + self.size <= self.max_exposure;
        let short_ok = p - self.quote_inflight(false) - self.size >= -self.max_exposure;
        for (i, (fair, allow_buy, allow_sell)) in [
            (mid_s + twap, long_ok, short_ok),
            (mid_f - twap, short_ok, long_ok),
        ]
        .into_iter()
        .enumerate()
        {
            let leg = &self.legs[i];
            if !leg.quote {
                continue;
            }
            let tick_fixed = (leg.tick * PRICE_SCALE as f64).round() as i64;
            let half = self.edge.unwrap_or(self.offset as f64 * leg.tick);
            let mut bid = floor_tick(fair - half, leg.tick);
            let mut ask = ceil_tick(fair + half, leg.tick);
            if self.post_only
                && let Some(book) = ctx.book(&leg.symbol)
            {
                if let Some(a) = book.ask {
                    bid = bid.min(a.price - tick_fixed);
                }
                if let Some(b) = book.bid {
                    ask = ask.max(b.price + tick_fixed);
                }
            }
            out[i] = Some((
                if allow_buy && bid > 0 { bid } else { 0 },
                if allow_sell && ask > 0 { ask } else { 0 },
            ));
        }
        out
    }
    fn manage_side(
        &mut self,
        ctx: &mut Ctx<'_>,
        leg: usize,
        side: Side,
        target: Option<i64>,
    ) -> Result<()> {
        let now = ctx.now();
        let idx = usize::from(side == Side::Sell);
        let symbol = self.legs[leg].symbol.clone();
        let tick_fixed = (self.legs[leg].tick * PRICE_SCALE as f64).round() as i64;
        let side_rt = &self.rt[leg].sides[idx];
        // requote only when the target moved at least requote_ticks
        let requote = target.is_some()
            && (side_rt.order.is_none()
                || side_rt.price.is_none()
                || (target.unwrap() - side_rt.price.unwrap_or(0)).abs()
                    >= self.requote_ticks * tick_fixed);
        if let Some(id) = side_rt.order.filter(|_| target.is_none() || requote) {
            ctx.cancel(id)?;
            self.rt[leg].sides[idx].order = None;
            self.rt[leg].sides[idx].price = None;
        }
        if let (Some(price), true) = (target, requote)
            && self.rt[leg].sides[idx].order.is_none()
            && now
                >= self.rt[leg].sides[idx]
                    .last_change
                    .saturating_add(self.min_requote)
        {
            let qty = self.qty(ctx, leg);
            let result = if let Some(q) = self.legs[leg].queue_position {
                ctx.submit_limit_queue(&symbol, side, price, qty, q)
            } else {
                ctx.submit_limit(&symbol, side, price, qty)
            };
            match result {
                Ok(id) => {
                    let rt = &mut self.rt[leg].sides[idx];
                    rt.order = Some(id);
                    rt.price = Some(price);
                    rt.last_change = now;
                    self.live.insert(
                        id,
                        LiveOrder {
                            leg,
                            role: Role::Quote,
                            remaining: side.sign() * qty * ctx.lot(&symbol),
                        },
                    );
                }
                Err(e) => {
                    self.rt[leg].sides[idx].last_change = now;
                    let _ = ctx.record("reject", &symbol, 0.0, &e.to_string());
                }
            }
        }
        Ok(())
    }
    fn quote(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        let now = ctx.now();
        let in_window = now >= self.trade_start_ts && now < self.trade_end_ts;
        let ready = in_window && self.both_valid(ctx) && self.twap_cov > 0;
        let targets = if ready {
            self.targets(ctx, self.twap().unwrap())
        } else {
            [None, None]
        };
        for (leg, target) in targets.iter().enumerate() {
            let (bid, ask) = target.unwrap_or((0, 0));
            self.manage_side(ctx, leg, Side::Buy, (bid > 0).then_some(bid))?;
            self.manage_side(ctx, leg, Side::Sell, (ask > 0).then_some(ask))?;
        }
        Ok(())
    }
    fn hedge_qty(&self, ctx: &Ctx<'_>, residual: i64, leg: usize) -> i64 {
        let lot = ctx.lot(&self.legs[leg].symbol);
        let step = ctx.qty_step(&self.legs[leg].symbol);
        residual.abs() / (lot * step) * step
    }
    // submit `qty` source lots as chunks bounded by max_order_qty/qty_step,
    // each tracked under `role`
    fn send_take(
        &mut self,
        ctx: &mut Ctx<'_>,
        leg: usize,
        side: Side,
        qty: i64,
        role: Role,
    ) -> Result<()> {
        let symbol = self.legs[leg].symbol.clone();
        let step = ctx.qty_step(&symbol);
        let cap = ctx.config().max_order_qty_of(&symbol) / step * step;
        let mut left = qty;
        while left > 0 {
            let chunk = left.min(cap.max(step));
            let result = if self.hedge_ioc && role != Role::Unwind {
                let book = ctx.book(&symbol);
                let tick = (self.legs[leg].tick * PRICE_SCALE as f64).round() as i64;
                let price = match side {
                    Side::Sell => book
                        .and_then(|b| b.bid)
                        .map(|q| q.price - self.hedge_slip * tick),
                    Side::Buy => book
                        .and_then(|b| b.ask)
                        .map(|q| q.price + self.hedge_slip * tick),
                };
                match price {
                    Some(p) if p > 0 => ctx.submit_limit_ioc(&symbol, side, p, chunk, true),
                    _ => return Ok(()),
                }
            } else {
                ctx.submit_market(&symbol, side, chunk)
            };
            match result {
                Ok(id) => {
                    let base = chunk * ctx.lot(&symbol);
                    self.live.insert(
                        id,
                        LiveOrder {
                            leg,
                            role,
                            remaining: side.sign() * base,
                        },
                    );
                    let _ = ctx.record(
                        match role {
                            Role::Unwind => "unwind",
                            Role::Entry => "entry_send",
                            _ => "hedge",
                        },
                        &symbol,
                        (side.sign() * chunk) as f64,
                        "",
                    );
                }
                Err(e) => {
                    let _ = ctx.record("reject", &symbol, 0.0, &e.to_string());
                    return Ok(());
                }
            }
            left -= chunk;
        }
        Ok(())
    }
    fn send_hedge(&mut self, ctx: &mut Ctx<'_>, residual: i64, leg: usize) -> Result<()> {
        let qty = self.hedge_qty(ctx, residual, leg);
        if qty == 0 {
            return Ok(());
        }
        let side = if residual > 0 { Side::Sell } else { Side::Buy };
        let _ = ctx.record(
            "hedge_decision",
            &self.legs[leg].symbol,
            residual as f64,
            &format!("qty={qty}"),
        );
        self.send_take(ctx, leg, side, qty, Role::Hedge)
    }
    fn residual(&self, ctx: &Ctx<'_>) -> i64 {
        self.exposure(ctx) + self.pending_hedge()
    }
    fn check_hedge(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        let now = ctx.now();
        let residual = self.residual(ctx);
        if residual == 0 || self.hedge_qty(ctx, residual, self.hedge_leg) == 0 {
            self.unhedged_since = None;
            return Ok(());
        }
        if self.unhedged_since.is_none() {
            self.unhedged_since = Some(now);
        }
        // retry a leftover on every tick once it is uncovered; the
        // max_unhedged timer path stays for slow residuals
        if now - self.unhedged_since.unwrap() >= self.max_unhedged
            || !self.live.values().any(|o| o.role == Role::Hedge)
        {
            self.send_hedge(ctx, residual, self.hedge_leg)?;
            self.unhedged_since = Some(now);
        }
        Ok(())
    }
    fn work_unwind(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        // pull every resting quote once; order tracking drops them on Done
        for order in ctx.open_orders() {
            if self
                .live
                .get(&order.id)
                .is_some_and(|o| o.role == Role::Quote)
            {
                ctx.cancel(order.id)?;
            }
        }
        for i in 0..2 {
            let in_flight: i64 = self
                .live
                .values()
                .filter(|o| o.leg == i && o.role == Role::Unwind)
                .map(|o| o.remaining)
                .sum();
            let diff = -(self.rt[i].known * ctx.lot(&self.legs[i].symbol) + in_flight);
            if diff == 0 {
                continue;
            }
            let has_live = self
                .live
                .values()
                .any(|o| o.leg == i && o.role == Role::Unwind);
            if has_live {
                continue;
            }
            let lot = ctx.lot(&self.legs[i].symbol);
            let qty = diff.abs() / lot;
            if qty == 0 {
                continue;
            }
            let side = if diff > 0 { Side::Buy } else { Side::Sell };
            self.send_take(ctx, i, side, qty, Role::Unwind)?;
        }
        Ok(())
    }
    // taker mode: cross both books when the executable basis beats TWAP+-edge
    fn taker(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        let now = ctx.now();
        if now < self.trade_start_ts || now >= self.trade_end_ts {
            return Ok(());
        }
        if self.twap_cov == 0 || !self.both_valid(ctx) {
            return Ok(());
        }
        if !self.live.is_empty() || now.saturating_sub(self.last_entry) < self.cooldown {
            return Ok(());
        }
        let twap = self.twap().unwrap();
        let edge = self.edge.unwrap_or(self.offset as f64 * self.legs[0].tick);
        let book = |leg: usize| ctx.book(&self.legs[leg].symbol);
        let (Some(bf), Some(af), Some(bs), Some(as_)) = (
            book(0).and_then(|b| b.bid),
            book(0).and_then(|b| b.ask),
            book(1).and_then(|b| b.bid),
            book(1).and_then(|b| b.ask),
        ) else {
            return Ok(());
        };
        let sell_basis =
            bf.price as f64 / PRICE_SCALE as f64 - as_.price as f64 / PRICE_SCALE as f64;
        let buy_basis = af.price as f64 / PRICE_SCALE as f64 - bs.price as f64 / PRICE_SCALE as f64;
        let p = self.pair_position(ctx);
        let (sell_f, buy_f) = if sell_basis >= twap + edge && p - self.size >= -self.max_exposure {
            (true, false)
        } else if buy_basis <= twap - edge && p + self.size <= self.max_exposure {
            (false, true)
        } else {
            return Ok(());
        };
        let basis = if sell_f { sell_basis } else { buy_basis };
        let _ = ctx.record(
            "entry",
            &self.legs[0].symbol,
            basis,
            &format!("twap={twap} edge={edge}"),
        );
        self.last_entry = now;
        let qty_f = self.size / ctx.lot(&self.legs[0].symbol);
        let qty_s = self.size / ctx.lot(&self.legs[1].symbol);
        self.send_take(
            ctx,
            0,
            if sell_f { Side::Sell } else { Side::Buy },
            qty_f,
            Role::Entry,
        )?;
        let _ = buy_f;
        self.send_take(
            ctx,
            1,
            if sell_f { Side::Buy } else { Side::Sell },
            qty_s,
            Role::Entry,
        )?;
        Ok(())
    }
    fn tick(&mut self, ctx: &mut Ctx<'_>, timer: bool) -> Result<()> {
        let now = ctx.now();
        self.integrate(ctx, now);
        if self.unwind && now >= self.trade_end_ts {
            self.unwinding = true;
        }
        if self.unwinding {
            self.work_unwind(ctx)?;
        } else if self.taker {
            self.taker(ctx)?;
            self.check_hedge(ctx)?;
        } else {
            self.quote(ctx)?;
            self.check_hedge(ctx)?;
        }
        if timer {
            let minute = now.div_euclid(60 * SECOND);
            if minute != self.last_minute {
                self.last_minute = minute;
                if let Some(twap) = self.twap() {
                    let _ = ctx.record("minute", "twap", twap, "");
                }
                if let Some((_, b)) = self.prev_basis {
                    let _ = ctx.record("minute", "basis", b, "");
                }
                let _ = ctx.record("minute", "exposure", self.exposure(ctx) as f64, "");
            }
        }
        Ok(())
    }
}
impl Strategy for PairTwap {
    fn on_start_day(&mut self, _ctx: &mut Ctx<'_>, day: NaiveDate) -> Result<()> {
        let base = midnight(day);
        self.twap_start_ts = base + self.twap_start;
        self.trade_start_ts = base + self.trade_start;
        self.trade_end_ts = base + self.trade_end;
        self.twap_sum = 0.0;
        self.twap_cov = 0;
        self.prev_basis = None;
        self.unhedged_since = None;
        self.unwinding = false;
        self.last_minute = i64::MIN;
        // known positions persist across days (funding-arb carries
        // overnight inventory); only order bookkeeping is per-day
        for rt in &mut self.rt {
            rt.sides = [SideRt::default(), SideRt::default()];
        }
        self.live.retain(|_, o| o.role != Role::Quote);
        Ok(())
    }
    fn on_packet(&mut self, ctx: &mut Ctx<'_>, _symbol: &str, _book: &BookView) -> Result<()> {
        self.tick(ctx, false)
    }
    fn on_fill(&mut self, ctx: &mut Ctx<'_>, fill: &Fill) -> Result<()> {
        for i in 0..2 {
            if self.legs[i].symbol == fill.symbol {
                self.rt[i].known += fill.side.sign() * fill.qty;
                if let Some(entry) = self.live.get_mut(&fill.order_id) {
                    entry.remaining -= fill.side.sign() * fill.qty * ctx.lot(&fill.symbol);
                }
                if fill.maker && !self.unwinding {
                    // hedge the opposite leg for the same base amount
                    self.hedge_leg = 1 - i;
                    let residual = self.residual(ctx);
                    let _ = ctx.record(
                        "fill_hedge",
                        &fill.symbol,
                        (fill.side.sign() * fill.qty) as f64,
                        &format!("residual={residual}"),
                    );
                    self.send_hedge(ctx, residual, 1 - i)?;
                }
            }
        }
        self.tick(ctx, false)
    }
    fn on_order_done(
        &mut self,
        _ctx: &mut Ctx<'_>,
        order_id: u64,
        _symbol: &str,
        _reason: &str,
    ) -> Result<()> {
        self.live.remove(&order_id);
        for rt in &mut self.rt {
            for side in &mut rt.sides {
                if side.order == Some(order_id) {
                    side.order = None;
                }
            }
        }
        Ok(())
    }
    fn on_timer(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        self.tick(ctx, true)
    }
    fn on_end_day(&mut self, ctx: &mut Ctx<'_>, _day: NaiveDate) -> Result<()> {
        for order in ctx.open_orders() {
            ctx.cancel(order.id)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    const P: i64 = PRICE_SCALE;
    fn ev(ts: i64, sym: u32, id: u64, side: char, action: i32, px: i64, qty: i64) -> Event {
        Event {
            seq: id,
            symbol: sym,
            side,
            ts_ns: ts,
            order_id: id,
            action,
            price: px * P,
            volume: qty,
            trade_id: None,
            trade_price: None,
            system: None,
            flags: 0,
            line: id,
        }
    }
    fn trd(ts: i64, sym: u32, id: u64, side: char, px: i64, qty: i64, num: u64) -> Event {
        Event {
            trade_id: Some(num),
            trade_price: Some(px * P),
            ..ev(ts, sym, id, side, 2, px, qty)
        }
    }
    const PARAMS: &str = r#"
size = 10
max_exposure = 100
offset_ticks = 1
twap_start = "00:00:10"
trade_start = "00:00:20"
trade_end = "00:01:00"
hedge = "market"
[[legs]]
symbol = "F"
tick = 1.0
queue_position = 0.0
[[legs]]
symbol = "S"
tick = 1.0
queue_position = 0.0
"#;
    fn config(params: &str) -> Config {
        let p: toml::Table = toml::from_str(params).unwrap();
        Config {
            symbols: vec!["F".into(), "S".into()],
            strategy: "pair_twap".into(),
            max_order_qty: 1000,
            max_position: 100_000,
            lot_sizes: [("F".into(), 10)].into(),
            fallback_continuous: [("stock".into(), vec!["00:00:00-23:59:59.999999999".into()])]
                .into(),
            params: p.into_iter().collect(),
            ..Config::default()
        }
    }
    fn state(root: &Path, c: Config) -> State {
        let mut s = State::new(Arc::new(c), root).unwrap();
        for name in ["F", "S"] {
            s.markets.insert(
                name.into(),
                Market {
                    book: Book::new(Options::default()).unwrap(),
                    phase: Phase::Continuous("t".into()),
                },
            );
        }
        s
    }
    fn day() -> NaiveDate {
        "1970-01-02".parse().unwrap()
    }
    fn begin(s: &mut State, p: &mut PairTwap) -> i64 {
        let base = midnight(day());
        p.on_start_day(&mut Ctx { state: s }, day()).unwrap();
        base
    }
    fn packet(s: &mut State, p: &mut PairTwap, events: &[Event]) {
        complete_packet(s, p, events).unwrap();
    }
    // rest two-sided books on both symbols at once
    fn books(s: &mut State, p: &mut PairTwap, ts: i64, id: u64, f: (i64, i64), sp: (i64, i64)) {
        packet(
            s,
            p,
            &[
                ev(ts, 0, id, 'B', 1, f.0, 10),
                ev(ts, 0, id + 1, 'S', 1, f.1, 10),
                ev(ts, 1, id + 2, 'B', 1, sp.0, 100),
                ev(ts, 1, id + 3, 'S', 1, sp.1, 100),
            ],
        );
    }
    // cancel every resting exchange order (test books leave adds behind)
    fn wipe(s: &mut State, p: &mut PairTwap, ts: i64, ids: &[u64]) {
        let mut events = Vec::new();
        for (n, id) in ids.iter().enumerate() {
            let mut e = ev(ts, 0, *id, 'B', 0, 0, 0);
            e.seq = 9000 + n as u64;
            events.push(e);
        }
        packet(s, p, &events);
    }
    fn quoted(s: &mut State, p: &mut PairTwap, base: i64) {
        books(s, p, base + 5 * SECOND, 10, (100, 102), (99, 101));
        books(s, p, base + 15 * SECOND, 20, (100, 102), (99, 101));
        books(s, p, base + 25 * SECOND, 30, (100, 102), (99, 101));
        books(s, p, base + 30 * SECOND, 40, (100, 102), (99, 101));
    }
    // sell aggressor hits the F bid at 100
    fn hit_f_bid(s: &mut State, p: &mut PairTwap, ts: i64, bid_id: u64, sell_id: u64, qty: i64) {
        packet(
            s,
            p,
            &[
                ev(ts, 0, sell_id, 'S', 1, 100, qty),
                trd(ts, 0, bid_id, 'B', 100, qty, 100 + bid_id),
                trd(ts, 0, sell_id, 'S', 100, qty, 100 + bid_id),
            ],
        );
    }

    #[test]
    fn twap_and_quote_prices() {
        let root = tempfile::tempdir().unwrap();
        let c = config(PARAMS);
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        // F mid = 101, S mid = 100 -> basis 1 held constant
        books(&mut s, &mut p, base + 5 * SECOND, 10, (100, 102), (99, 101));
        books(
            &mut s,
            &mut p,
            base + 15 * SECOND,
            20,
            (100, 102),
            (99, 101),
        );
        assert_eq!(p.twap(), Some(1.0));
        books(
            &mut s,
            &mut p,
            base + 25 * SECOND,
            30,
            (100, 102),
            (99, 101),
        );
        books(
            &mut s,
            &mut p,
            base + 30 * SECOND,
            40,
            (100, 102),
            (99, 101),
        );
        let mut bids: Vec<i64> = s
            .orders
            .values()
            .filter(|o| o.side == Side::Buy)
            .map(|o| o.price.unwrap() / P)
            .collect();
        bids.sort();
        let mut asks: Vec<i64> = s
            .orders
            .values()
            .filter(|o| o.side == Side::Sell)
            .map(|o| o.price.unwrap() / P)
            .collect();
        asks.sort();
        // fair_F = 100 + 1 = 101 -> bid 100, ask 102; fair_S = 100 -> 99/101
        assert_eq!(bids, [99, 100]);
        assert_eq!(asks, [101, 102]);
        assert!(s.orders.values().all(|o| o.active));
    }

    #[test]
    fn post_only_clamps_and_worst_case_gating() {
        let root = tempfile::tempdir().unwrap();
        let c = config(PARAMS);
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        books(&mut s, &mut p, base + 5 * SECOND, 10, (101, 102), (99, 101));
        books(
            &mut s,
            &mut p,
            base + 15 * SECOND,
            20,
            (101, 102),
            (99, 101),
        );
        books(
            &mut s,
            &mut p,
            base + 25 * SECOND,
            30,
            (101, 102),
            (99, 101),
        );
        books(
            &mut s,
            &mut p,
            base + 30 * SECOND,
            40,
            (101, 102),
            (99, 101),
        );
        let f_bid = s
            .orders
            .values()
            .find(|o| o.symbol == "F" && o.side == Side::Buy)
            .unwrap()
            .price
            .unwrap();
        assert_eq!(f_bid, 100 * P);
        // worst-case: a live F bid itself counts toward the long side.
        // known F position 8 lots -> P=80; live F bid (size 10) -> 80+10+10=100 ok,
        // but live S ask also counts -> gate binds and only shorts stay.
        p.rt[0].known = 8;
        s.assets.get_mut("F").unwrap().position = 8;
        books(
            &mut s,
            &mut p,
            base + 35 * SECOND,
            50,
            (101, 102),
            (99, 101),
        );
        books(
            &mut s,
            &mut p,
            base + 40 * SECOND,
            60,
            (101, 102),
            (99, 101),
        );
        let mut sides: Vec<(&str, i64)> = s
            .orders
            .values()
            .filter(|o| o.active)
            .map(|o| (o.symbol.as_str(), o.side.sign()))
            .collect();
        sides.sort();
        assert_eq!(sides, [("F", -1), ("S", 1)]);
    }

    #[test]
    fn maker_fill_hedges_other_leg_chunked() {
        let root = tempfile::tempdir().unwrap();
        let mut c = config(PARAMS);
        // force chunking of the 10-unit S hedge into 6 + 4
        c.symbol_max_order_qty.insert("S".into(), 6);
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        quoted(&mut s, &mut p, base);
        hit_f_bid(&mut s, &mut p, base + 35 * SECOND, 10, 50, 1);
        assert_eq!(p.rt[0].known, 1);
        // E = 10 -> sell S for 10, split 6 + 4 by max_order_qty
        let mut qtys: Vec<i64> = s
            .orders
            .values()
            .filter(|o| o.symbol == "S" && o.price.is_none())
            .map(|o| o.qty)
            .collect();
        qtys.sort();
        assert_eq!(qtys, [4, 6]);
        assert!(p.live.values().filter(|o| o.role == Role::Hedge).count() == 2);
        // both chunks activate and sweep the S bid at 99 on the next packet
        books(
            &mut s,
            &mut p,
            base + 40 * SECOND,
            70,
            (100, 102),
            (99, 101),
        );
        assert_eq!(p.rt[1].known, -10);
        assert_eq!(p.exposure(&Ctx { state: &mut s }), 0);
        // Done notifications dropped every hedge remainder
        assert_eq!(p.pending_hedge(), 0);
        assert!(p.live.values().all(|o| o.role == Role::Quote));
    }

    #[test]
    fn unwind_at_trade_end_closes_both_legs() {
        let root = tempfile::tempdir().unwrap();
        let c = config(PARAMS);
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        quoted(&mut s, &mut p, base);
        p.rt[0].known = 1;
        p.rt[1].known = -10;
        s.assets.get_mut("F").unwrap().position = 1;
        s.assets.get_mut("S").unwrap().position = -10;
        s.now = base + 61 * SECOND;
        p.on_timer(&mut Ctx { state: &mut s }).unwrap();
        let mut closes: Vec<(&str, i64, i64)> = s
            .orders
            .values()
            .filter(|o| o.price.is_none())
            .map(|o| (o.symbol.as_str(), o.side.sign(), o.qty))
            .collect();
        closes.sort();
        assert_eq!(closes, [("F", -1, 1), ("S", 1, 10)]);
        // they fill at the next packet and the strategy goes flat
        books(
            &mut s,
            &mut p,
            base + 62 * SECOND,
            70,
            (100, 102),
            (99, 101),
        );
        assert_eq!(p.exposure(&Ctx { state: &mut s }), 0);
        assert!(p.live.is_empty());
    }

    #[test]
    fn unwind_handles_late_fill_and_stays_flat() {
        let root = tempfile::tempdir().unwrap();
        let mut c = config(PARAMS);
        c.fill_latency_ns = 10 * SECOND;
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        quoted(&mut s, &mut p, base);
        // a print at 30s fills our F bid; delivery is delayed past trade_end
        s.now = base + 30 * SECOND;
        hit_f_bid(&mut s, &mut p, base + 30 * SECOND, 10, 50, 1);
        assert_eq!(s.assets["F"].position, 1);
        assert_eq!(p.rt[0].known, 0);
        // unwind starts: known is still 0, no unwind orders yet
        s.now = base + 61 * SECOND;
        p.on_timer(&mut Ctx { state: &mut s }).unwrap();
        assert!(s.orders.values().all(|o| o.price.is_some()));
        // the delayed fill arrives at 40s... deliver via a late packet at 62s
        books(
            &mut s,
            &mut p,
            base + 62 * SECOND,
            70,
            (100, 102),
            (99, 101),
        );
        // known updated to +1 lot, hedge path suppressed (unwinding) but the
        // unwind work must catch the new inventory on the next tick
        p.on_timer(&mut Ctx {
            state: {
                s.now = base + 63 * SECOND;
                &mut s
            },
        })
        .unwrap();
        let mut closes: Vec<(&str, i64, i64)> = s
            .orders
            .values()
            .filter(|o| o.price.is_none())
            .map(|o| (o.symbol.as_str(), o.side.sign(), o.qty))
            .collect();
        closes.sort();
        assert_eq!(closes, [("F", -1, 1)]);
        // the unwind fill itself is delayed by the 10s report latency
        books(
            &mut s,
            &mut p,
            base + 64 * SECOND,
            80,
            (100, 102),
            (99, 101),
        );
        assert_eq!(s.assets["F"].position, 0);
        assert_eq!(p.rt[0].known, 1);
        // delivered once its report latency elapses; book stays two-sided
        books(
            &mut s,
            &mut p,
            base + 75 * SECOND,
            90,
            (100, 102),
            (99, 101),
        );
        assert_eq!(p.rt[0].known, 0);
        assert!(p.live.is_empty());
    }

    #[test]
    fn known_persists_across_days() {
        let root = tempfile::tempdir().unwrap();
        let params = PARAMS.replace(
            "hedge = \"market\"",
            "unwind_at_end = false\nhedge = \"market\"",
        );
        let c = config(&params);
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        quoted(&mut s, &mut p, base);
        hit_f_bid(&mut s, &mut p, base + 35 * SECOND, 10, 50, 1);
        assert_eq!(p.rt[0].known, 1);
        // next day: known survives on_start_day, quote state resets
        let day2 = day().succ_opt().unwrap();
        p.on_start_day(&mut Ctx { state: &mut s }, day2).unwrap();
        assert_eq!(p.rt[0].known, 1);
        assert!(p.rt[0].sides[0].order.is_none());
        // hedging keeps working from the carried position
        assert!(
            p.residual(&Ctx { state: &mut s }) != 0
                || p.live.values().any(|o| o.role == Role::Hedge)
        );
    }

    #[test]
    fn edge_param_rounds_quotes_and_excludes_offset() {
        let root = tempfile::tempdir().unwrap();
        // mutually exclusive with offset_ticks
        let bad = PARAMS.replace(
            "offset_ticks = 1",
            "offset_ticks = 1
edge = 0.5",
        );
        assert!(PairTwap::new(&config(&bad)).is_err());
        // edge 1.5: fair_F=101 -> bid floor(99.5)=99, ask ceil(102.5)=103;
        // fair_S=100 -> bid 98, ask 102 (tick 1.0)
        let params = PARAMS.replace("offset_ticks = 1", "edge = 1.5");
        let c = config(&params);
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        books(&mut s, &mut p, base + 5 * SECOND, 10, (100, 102), (99, 101));
        books(
            &mut s,
            &mut p,
            base + 15 * SECOND,
            20,
            (100, 102),
            (99, 101),
        );
        books(
            &mut s,
            &mut p,
            base + 25 * SECOND,
            30,
            (100, 102),
            (99, 101),
        );
        books(
            &mut s,
            &mut p,
            base + 30 * SECOND,
            40,
            (100, 102),
            (99, 101),
        );
        let mut bids: Vec<i64> = s
            .orders
            .values()
            .filter(|o| o.side == Side::Buy)
            .map(|o| o.price.unwrap() / P)
            .collect();
        bids.sort();
        let mut asks: Vec<i64> = s
            .orders
            .values()
            .filter(|o| o.side == Side::Sell)
            .map(|o| o.price.unwrap() / P)
            .collect();
        asks.sort();
        assert_eq!(bids, [98, 99]);
        assert_eq!(asks, [102, 103]);
    }

    const PARAMS_TAKER: &str = r#"
size = 10
max_exposure = 100
edge = 0.4
mode = "taker"
cooldown_ns = 10000000000
twap_start = "00:00:10"
trade_start = "00:00:20"
trade_end = "00:01:00"
unwind_at_end = false
hedge = "market"
[[legs]]
symbol = "F"
tick = 1.0
[[legs]]
symbol = "S"
tick = 1.0
"#;

    #[test]
    fn taker_entries_on_exec_basis_and_cooldown() {
        let root = tempfile::tempdir().unwrap();
        let c = config(PARAMS_TAKER);
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        // basis 1 constant -> twap 1
        books(&mut s, &mut p, base + 5 * SECOND, 10, (100, 102), (99, 101));
        books(
            &mut s,
            &mut p,
            base + 15 * SECOND,
            20,
            (100, 102),
            (99, 101),
        );
        books(
            &mut s,
            &mut p,
            base + 25 * SECOND,
            30,
            (100, 102),
            (99, 101),
        );
        // no resting quotes ever
        assert_eq!(s.orders.len(), 0);
        // F jumps: sell_basis = bid_F - ask_S = 103-101 = 2 >= 1 + 0.4 -> sell
        wipe(
            &mut s,
            &mut p,
            base + 34 * SECOND,
            &[10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33],
        );
        books(
            &mut s,
            &mut p,
            base + 35 * SECOND,
            40,
            (103, 105),
            (99, 101),
        );
        let mut entries: Vec<(&str, i64)> = s
            .orders
            .values()
            .map(|o| (o.symbol.as_str(), o.side.sign()))
            .collect();
        entries.sort();
        assert_eq!(entries, [("F", -1), ("S", 1)]);
        // fills on the next packet sweep F bid 103 / S ask 101; the basis is
        // still wide but the 5s cooldown (35s -> 40s) blocks a re-entry
        books(
            &mut s,
            &mut p,
            base + 40 * SECOND,
            50,
            (103, 105),
            (99, 101),
        );
        assert_eq!(p.rt[0].known, -1);
        assert_eq!(p.rt[1].known, 10);
        assert!(p.live.is_empty());
        assert!(s.orders.is_empty());
        // after cooldown the exec basis collapsed below twap - edge on the
        // buy side: ask_F - bid_S = 100 - 99 = 1 <= twap - 0.4 fails, need
        // a tighter spread: F (98,100) vs S (99,101) -> buy_basis = -1
        wipe(
            &mut s,
            &mut p,
            base + 45 * SECOND,
            &[40, 41, 42, 43, 50, 51, 52, 53],
        );
        books(&mut s, &mut p, base + 46 * SECOND, 70, (98, 100), (99, 101));
        let mut entries: Vec<(&str, i64)> = s
            .orders
            .values()
            .filter(|o| o.submitted == base + 46 * SECOND)
            .map(|o| (o.symbol.as_str(), o.side.sign()))
            .collect();
        entries.sort();
        assert_eq!(entries, [("F", 1), ("S", -1)]);
        books(&mut s, &mut p, base + 50 * SECOND, 80, (98, 100), (99, 101));
        assert_eq!(p.rt[0].known, 0);
        assert_eq!(p.rt[1].known, 0);
    }

    #[test]
    fn carry_survives_a_skipped_day() {
        let root = tempfile::tempdir().unwrap();
        let params = PARAMS.replace(
            "hedge = \"market\"",
            "unwind_at_end = false
hedge = \"market\"",
        );
        let c = config(&params);
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        quoted(&mut s, &mut p, base);
        hit_f_bid(&mut s, &mut p, base + 35 * SECOND, 10, 50, 1);
        books(
            &mut s,
            &mut p,
            base + 40 * SECOND,
            60,
            (100, 102),
            (99, 101),
        );
        assert_eq!(p.exposure(&Ctx { state: &mut s }), 0);
        // a skipped day in between: only on_start_day for day+2 ever runs
        let day3 = day().succ_opt().unwrap().succ_opt().unwrap();
        p.on_start_day(&mut Ctx { state: &mut s }, day3).unwrap();
        assert_eq!(p.rt[0].known, 1);
        assert_eq!(p.rt[1].known, -10);
        assert!(p.live.is_empty());
        // the carried pair quotes again once books arrive on day 3
        let base3 = midnight(day3);
        books(
            &mut s,
            &mut p,
            base3 + 5 * SECOND,
            10,
            (100, 102),
            (99, 101),
        );
        books(
            &mut s,
            &mut p,
            base3 + 15 * SECOND,
            20,
            (100, 102),
            (99, 101),
        );
        books(
            &mut s,
            &mut p,
            base3 + 25 * SECOND,
            30,
            (100, 102),
            (99, 101),
        );
        books(
            &mut s,
            &mut p,
            base3 + 30 * SECOND,
            40,
            (100, 102),
            (99, 101),
        );
        assert!(s.orders.values().any(|o| o.price.is_some()));
    }
}
