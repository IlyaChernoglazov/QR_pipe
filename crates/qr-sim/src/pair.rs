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
    price: i64,     // limit price for passive hedges, 0 otherwise
    closing: bool,  // cancel sent; stays live until on_order_done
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
    hedge_passive: bool,
    hedge_slip: i64,
    max_unhedged: i64,
    hysteresis: f64,
    // fair-value prior blended with the intraday TWAP: rows hold the
    // chosen funding field (d_implied | swaprate) by date
    prior_rows: BTreeMap<NaiveDate, f64>,
    prior_lag: i64,
    prior_until: i64,
    prior_val: Option<f64>,
    prior_until_ts: i64,
    force_hedge: bool,
    exposed_since: Option<i64>,
    stat_submits: [i64; 2],
    stat_moves: [i64; 2],
    stat_pulls: [i64; 2],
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
                "requote_hysteresis_ticks",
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
                "prior",
                "prior_lag_days",
                "prior_until",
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
        // absent or non-positive max_exposure means "no position limit"
        let max_exposure = match c.params.get("max_exposure") {
            None => i64::MAX / 4,
            Some(v) => {
                let x = v.as_integer().context("max_exposure must be an integer")?;
                if x <= 0 { i64::MAX / 4 } else { x }
            }
        };
        ensure!(size > 0 && size <= max_exposure, "invalid size/exposure");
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
        let (hedge_ioc, hedge_passive) = match c
            .params
            .get("hedge")
            .and_then(|v| v.as_str())
            .unwrap_or("market")
        {
            "market" => (false, false),
            "ioc" => (true, false),
            "passive" => (false, true),
            _ => anyhow::bail!("invalid hedge mode"),
        };
        let hysteresis = match c.params.get("requote_hysteresis_ticks") {
            Some(v) => v
                .as_float()
                .or_else(|| v.as_integer().map(|x| x as f64))
                .context("requote_hysteresis_ticks must be a number")?,
            None => 0.0,
        };
        ensure!(
            hysteresis.is_finite() && hysteresis >= 0.0,
            "invalid hysteresis"
        );
        // prior: a funding-file field of leg 0's symbol, looked up
        // `prior_lag_days` back (with backward fallback), blended into TWAP
        let prior_field = match c
            .params
            .get("prior")
            .and_then(|v| v.as_str())
            .unwrap_or("none")
        {
            "none" => None,
            "d_implied" => Some("d_implied"),
            "swaprate" => Some("swaprate"),
            _ => anyhow::bail!("invalid prior"),
        };
        let prior_lag = int_param(c, "prior_lag_days", 7)?;
        ensure!(prior_lag >= 0, "invalid prior_lag_days");
        let mut prior_rows = BTreeMap::new();
        if let Some(field) = prior_field {
            let path = c
                .funding
                .get(&legs[0].symbol)
                .with_context(|| format!("prior requires a funding file for {}", legs[0].symbol))?;
            let text =
                std::fs::read_to_string(path).with_context(|| format!("funding file {path:?}"))?;
            let value: serde_json::Value = serde_json::from_str(&text)?;
            for row in value
                .get("rows")
                .and_then(|v| v.as_array())
                .context("funding file missing rows")?
            {
                let (Some(d), Some(v)) = (
                    row.get("date").and_then(|v| v.as_str()),
                    row.get(field).and_then(|v| v.as_f64()),
                ) else {
                    continue;
                };
                prior_rows.insert(d.parse::<NaiveDate>()?, v);
            }
        }
        let twap_start = time_param(c, "twap_start", "10:00:00")?;
        let trade_start = time_param(c, "trade_start", "10:05:00")?;
        let trade_end = time_param(c, "trade_end", "18:45:00")?;
        let prior_until = if c.params.contains_key("prior_until") {
            time_param(c, "prior_until", "")?
        } else {
            trade_end
        };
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
            hedge_passive,
            hedge_slip,
            max_unhedged,
            hysteresis,
            prior_rows,
            prior_lag,
            prior_until,
            prior_val: None,
            prior_until_ts: 0,
            force_hedge: false,
            exposed_since: None,
            stat_submits: [0; 2],
            stat_moves: [0; 2],
            stat_pulls: [0; 2],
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
    // 0 at twap_start (prior dominates) -> 1 at prior_until (TWAP)
    fn prior_w(&self, now: i64) -> f64 {
        if self.prior_val.is_none() {
            return 1.0;
        }
        let span = (self.prior_until_ts - self.twap_start_ts).max(1);
        ((now - self.twap_start_ts) as f64 / span as f64).clamp(0.0, 1.0)
    }
    // fair basis used for quotes/taker band: blend of prior and TWAP;
    // prior alone before TWAP has coverage
    fn fair(&self, now: i64) -> Option<f64> {
        match (self.prior_val, self.twap()) {
            (Some(p), Some(t)) => {
                let w = self.prior_w(now);
                Some((1.0 - w) * p + w * t)
            }
            (Some(p), None) => Some(p),
            (None, t) => t,
        }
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
    // base units of live volume that would push the pair long/short if
    // everything filled now: quotes on both legs plus any leg-0 order
    // (hedge/unwind moves P too -- a resting passive hedge is invisible
    // to the gate otherwise and its later fill can push |P| past the
    // limit while quotes keep filling on top)
    fn quote_inflight(&self, long: bool) -> i64 {
        self.live
            .values()
            .filter(|o| {
                (o.role == Role::Quote || o.leg == 0)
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
    /// (bid, ask, ideal bid u, ideal ask v) per leg; ideals are the
    /// unrounded fair -/+ half levels used by the hysteresis band
    fn targets(&self, ctx: &Ctx<'_>, twap: f64) -> [Option<(i64, i64, f64, f64)>; 2] {
        let mut out = [None, None];
        let (Some(mid_f), Some(mid_s)) = (self.mid(ctx, 0), self.mid(ctx, 1)) else {
            return out;
        };
        // worst-case exposure: count all live quote volume on each side,
        // including orders whose cancels are still in flight -- except the
        // side's own resting order (excluding it is what stops the
        // pull/resubmit flapping at the limit; a pending cancel stays counted)
        let p = self.pair_position(ctx);
        let long_il = self.quote_inflight(true);
        let short_il = self.quote_inflight(false);
        let own = |i: usize, idx: usize| -> i64 {
            self.rt[i].sides[idx]
                .order
                .and_then(|id| self.live.get(&id))
                .filter(|o| !o.closing)
                .map(|o| o.remaining.abs())
                .unwrap_or(0)
        };
        // the same-direction slot on the other leg: when it is empty it
        // can be (re)submitted in this same round, so `size` is reserved
        // for it -- without the reservation the gate alternates between
        // allowing both sides and pulling both every packet
        let sib = |i: usize, idx: usize| -> i64 {
            if own(1 - i, 1 - idx) == 0 {
                self.size
            } else {
                0
            }
        };
        for (i, (fair, long_side, short_side)) in
            [(mid_s + twap, 0usize, 1usize), (mid_f - twap, 1, 0)]
                .into_iter()
                .enumerate()
        {
            let leg = &self.legs[i];
            if !leg.quote {
                continue;
            }
            // `long_side`/`short_side` index rt[i].sides: the (leg,side) that
            // pushes the pair long/short (leg0 buy/leg1 sell = long,
            // leg0 sell/leg1 buy = short)
            let long_ok = p + long_il - own(i, long_side) + self.size + sib(i, long_side)
                <= self.max_exposure;
            let short_ok = p - short_il + own(i, short_side) - self.size - sib(i, short_side)
                >= -self.max_exposure;
            let (allow_buy, allow_sell) = if i == 0 {
                (long_ok, short_ok)
            } else {
                (short_ok, long_ok)
            };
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
                fair - half,
                fair + half,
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
        ideal: f64,
    ) -> Result<()> {
        let now = ctx.now();
        let idx = usize::from(side == Side::Sell);
        let symbol = self.legs[leg].symbol.clone();
        let tick_fixed = (self.legs[leg].tick * PRICE_SCALE as f64).round() as i64;
        let side_rt = &self.rt[leg].sides[idx];
        // requote only when the target moved at least requote_ticks
        let requote = if self.hysteresis == 0.0 {
            target.is_some()
                && (side_rt.order.is_none()
                    || side_rt.price.is_none()
                    || (target.unwrap() - side_rt.price.unwrap_or(0)).abs()
                        >= self.requote_ticks * tick_fixed)
        } else {
            // hysteresis band on the unrounded ideal: keep the resting
            // order while its price still sits inside the band; the band
            // is asymmetric -- wider below the ideal for a bid, wider
            // above for an ask (the side that moves the quote away)
            match (target, side_rt.price) {
                (Some(_), Some(p)) => {
                    let t = self.legs[leg].tick;
                    let h = self.hysteresis;
                    let pu = p as f64 / PRICE_SCALE as f64;
                    let eps = 1e-9;
                    let keep = if side == Side::Buy {
                        ideal - (1.0 + h) * t - eps <= pu && pu <= ideal + h * t + eps
                    } else {
                        ideal - h * t - eps <= pu && pu <= ideal + (1.0 + h) * t + eps
                    };
                    !keep
                }
                _ => target.is_some(),
            }
        };
        if let Some(id) = side_rt.order.filter(|_| target.is_none() || requote) {
            if target.is_some() {
                self.stat_moves[leg] += 1;
            } else {
                self.stat_pulls[leg] += 1;
            }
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
                    self.stat_submits[leg] += 1;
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
                            price: 0,
                            closing: false,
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
        let fair = in_window && self.both_valid(ctx);
        let targets = if fair && let Some(f) = self.fair(now) {
            self.targets(ctx, f)
        } else {
            [None, None]
        };
        for (leg, target) in targets.iter().enumerate() {
            let (bid, ask, u, v) = target.unwrap_or((0, 0, 0.0, 0.0));
            self.manage_side(ctx, leg, Side::Buy, (bid > 0).then_some(bid), u)?;
            self.manage_side(ctx, leg, Side::Sell, (ask > 0).then_some(ask), v)?;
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
                            price: 0,
                            closing: false,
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
                        &format!("id={id}"),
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
    // join the best on our side for `qty` source lots, chunked by
    // max_order_qty; falls back to market when no level is posted
    fn send_passive(&mut self, ctx: &mut Ctx<'_>, leg: usize, side: Side, qty: i64) -> Result<()> {
        let symbol = self.legs[leg].symbol.clone();
        let step = ctx.qty_step(&symbol);
        let cap = ctx.config().max_order_qty_of(&symbol) / step * step;
        let mut left = qty;
        while left > 0 {
            let chunk = left.min(cap.max(step));
            let book = ctx.book(&symbol);
            let level = if side == Side::Buy {
                book.and_then(|b| b.bid)
            } else {
                book.and_then(|b| b.ask)
            };
            let Some(price) = level.map(|l| l.price) else {
                return self.send_take(ctx, leg, side, left, Role::Hedge);
            };
            let result = if let Some(q) = self.legs[leg].queue_position {
                ctx.submit_limit_queue(&symbol, side, price, chunk, q)
            } else {
                ctx.submit_limit(&symbol, side, price, chunk)
            };
            match result {
                Ok(id) => {
                    let base = chunk * ctx.lot(&symbol);
                    self.live.insert(
                        id,
                        LiveOrder {
                            leg,
                            role: Role::Hedge,
                            remaining: side.sign() * base,
                            price,
                            closing: false,
                        },
                    );
                    let _ = ctx.record(
                        "hedge",
                        &symbol,
                        (side.sign() * chunk) as f64,
                        &format!("passive id={id}"),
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
    // hedges move the pair position only on leg 0; reroute a leg-0 hedge to
    // leg 1 when the take would push |P| past max_exposure -- a leg-1 fill
    // carries the same base-unit exposure but leaves P untouched
    fn hedge_leg_for(&self, ctx: &Ctx<'_>, residual: i64, leg: usize) -> usize {
        if leg != 0 {
            return leg;
        }
        let lot0 = ctx.lot(&self.legs[0].symbol);
        let p = self.pair_position(ctx);
        // worst case: every live order pushing the same way fills too
        // (leg-0 hedges are already inside quote_inflight)
        let delta = residual.abs() / lot0 * lot0;
        let breaches = if residual > 0 {
            p - self.quote_inflight(false) - delta < -self.max_exposure
        } else {
            p + self.quote_inflight(true) + delta > self.max_exposure
        };
        if breaches { 1 } else { 0 }
    }
    fn send_hedge(&mut self, ctx: &mut Ctx<'_>, residual: i64, leg: usize) -> Result<()> {
        let leg = self.hedge_leg_for(ctx, residual, leg);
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
        if self.hedge_passive && !self.force_hedge {
            self.send_passive(ctx, leg, side, qty)
        } else {
            self.send_take(ctx, leg, side, qty, Role::Hedge)
        }
    }
    fn residual(&self, ctx: &Ctx<'_>) -> i64 {
        self.exposure(ctx) + self.pending_hedge()
    }
    fn check_hedge(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        let now = ctx.now();
        if self.hedge_passive {
            return self.check_hedge_passive(ctx);
        }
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
    // passive hedges: rejoin when the best moves, force-take after
    // max_unhedged measured on the *known* exposure (pending hedges do
    // not reset the clock)
    fn check_hedge_passive(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        let now = ctx.now();
        let exposure = self.exposure(ctx);
        if exposure == 0 {
            self.exposed_since = None;
            self.force_hedge = false;
        } else if self.exposed_since.is_none() {
            self.exposed_since = Some(now);
        }
        if exposure == 0 && !self.force_hedge && self.residual(ctx) == 0 {
            return Ok(());
        }
        if !self.force_hedge {
            // pull a passive hedge that is off the current best level
            let stale: Vec<u64> = self
                .live
                .iter()
                .filter(|(_, o)| {
                    o.role == Role::Hedge && !o.closing && o.price != 0 && {
                        let symbol = &self.legs[o.leg].symbol;
                        let best = ctx
                            .book(symbol)
                            .and_then(|b| if o.remaining > 0 { b.bid } else { b.ask });
                        best.is_some_and(|l| l.price != o.price)
                    }
                })
                .map(|(id, _)| *id)
                .collect();
            for id in stale {
                if let Some(o) = self.live.get_mut(&id) {
                    o.closing = true;
                }
                ctx.cancel(id)?;
            }
            let timed_out = self
                .exposed_since
                .is_some_and(|t| now - t >= self.max_unhedged);
            if timed_out {
                let hedges: Vec<u64> = self
                    .live
                    .iter()
                    .filter(|(_, o)| o.role == Role::Hedge && !o.closing)
                    .map(|(id, _)| *id)
                    .collect();
                for id in hedges {
                    if let Some(o) = self.live.get_mut(&id) {
                        o.closing = true;
                    }
                    ctx.cancel(id)?;
                }
                self.force_hedge = true;
                let _ = ctx.record("hedge_force", "", 0.0, "");
            }
        }
        let residual = self.residual(ctx);
        if self.force_hedge {
            // wait for the cancelled passive hedges to report Done so a
            // late fill is netted into the residual before the take; if
            // the residual is smaller than one hedge-leg lot, fall back to
            // the other leg so the remainder always goes out
            if !self.live.values().any(|o| o.role == Role::Hedge) {
                for leg in [self.hedge_leg, 1 - self.hedge_leg] {
                    let leg = self.hedge_leg_for(ctx, residual, leg);
                    let qty = self.hedge_qty(ctx, residual, leg);
                    if qty > 0 {
                        self.send_take(
                            ctx,
                            leg,
                            if residual > 0 { Side::Sell } else { Side::Buy },
                            qty,
                            Role::Hedge,
                        )?;
                        break;
                    }
                }
            }
            return Ok(());
        }
        // uncovered residual -> join the best again
        if residual != 0
            && self.hedge_qty(ctx, residual, self.hedge_leg) > 0
            && !self
                .live
                .values()
                .any(|o| o.role == Role::Hedge && !o.closing)
        {
            self.send_hedge(ctx, residual, self.hedge_leg)?;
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
        if !self.both_valid(ctx) {
            return Ok(());
        }
        let Some(twap) = self.fair(now) else {
            return Ok(());
        };
        if !self.live.is_empty() || now.saturating_sub(self.last_entry) < self.cooldown {
            return Ok(());
        }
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
                if let Some(fair) = self.fair(now) {
                    let _ = ctx.record("minute", "fair", fair, "");
                    let _ = ctx.record("minute", "prior_w", self.prior_w(now), "");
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
    fn on_start_day(&mut self, ctx: &mut Ctx<'_>, day: NaiveDate) -> Result<()> {
        let base = midnight(day);
        self.twap_start_ts = base + self.twap_start;
        self.trade_start_ts = base + self.trade_start;
        self.trade_end_ts = base + self.trade_end;
        self.prior_until_ts = base + self.prior_until;
        // prior: exactly the row `prior_lag` back; a holiday/missing
        // reference means no prior for the day (pure TWAP) -- never a
        // row dated today or later
        self.prior_val = None;
        if !self.prior_rows.is_empty() {
            let target = day - chrono::Duration::days(self.prior_lag);
            match self.prior_rows.get(&target) {
                Some(v) => {
                    self.prior_val = Some(*v);
                    let _ = ctx.record("prior", &self.legs[0].symbol, *v, &target.to_string());
                }
                None => {
                    let _ = ctx.record(
                        "prior",
                        &self.legs[0].symbol,
                        0.0,
                        &format!("none: {target} holiday/missing"),
                    );
                }
            }
        }
        self.twap_sum = 0.0;
        self.twap_cov = 0;
        self.prev_basis = None;
        self.unhedged_since = None;
        self.unwinding = false;
        self.force_hedge = false;
        self.exposed_since = None;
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
        for leg in 0..2 {
            let _ = ctx.record(
                "requote_stats",
                &self.legs[leg].symbol,
                self.stat_submits[leg] as f64,
                &format!(
                    "price_moves={} pulls={}",
                    self.stat_moves[leg], self.stat_pulls[leg]
                ),
            );
        }
        self.stat_submits = [0; 2];
        self.stat_moves = [0; 2];
        self.stat_pulls = [0; 2];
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
        // worst-case gating excludes the side's own resting order but counts
        // every other live quote. P=90: each long side sees
        // 90 + (20 - 10 own) + 10 = 110 > 100 -> both long quotes pulled,
        // shorts stay (90 - (20 - 10) - 10 = 70 >= -100).
        p.rt[0].known = 9;
        s.assets.get_mut("F").unwrap().position = 9;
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

    // buy aggressor lifts the S ask at `px` (fills our passive sell hedge)
    fn hit_s_ask(
        s: &mut State,
        p: &mut PairTwap,
        ts: i64,
        ask_id: u64,
        buy_id: u64,
        px: i64,
        qty: i64,
    ) {
        packet(
            s,
            p,
            &[
                ev(ts, 1, buy_id, 'B', 1, px, qty),
                trd(ts, 1, ask_id, 'S', px, qty, 200 + ask_id),
                trd(ts, 1, buy_id, 'B', px, qty, 200 + ask_id),
            ],
        );
    }
    // sell aggressor hits the S bid at 99
    fn hit_s_bid(s: &mut State, p: &mut PairTwap, ts: i64, bid_id: u64, sell_id: u64, qty: i64) {
        packet(
            s,
            p,
            &[
                ev(ts, 1, sell_id, 'S', 1, 99, qty),
                trd(ts, 1, bid_id, 'B', 99, qty, 300 + bid_id),
                trd(ts, 1, sell_id, 'S', 99, qty, 300 + bid_id),
            ],
        );
    }
    fn f_orders(s: &State, side: Side) -> Vec<(u64, i64, bool)> {
        let mut v: Vec<(u64, i64, bool)> = s
            .orders
            .values()
            .filter(|o| o.symbol == "F" && o.side == side)
            .map(|o| (o.id, o.price.unwrap_or(0) / P, o.active))
            .collect();
        v.sort();
        v
    }

    #[test]
    fn hysteresis_keeps_order_inside_band() {
        let root = tempfile::tempdir().unwrap();
        let params = PARAMS.replace(
            "hedge = \"market\"",
            "hedge = \"market\"
requote_hysteresis_ticks = 0.5",
        );
        let c = config(&params);
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        quoted(&mut s, &mut p, base);
        // F bid rests at 100 (fair_F ~101, u ~100, tick 1, band [98.5,100.5])
        let (id0, px0, _) = f_orders(&s, Side::Buy)[0];
        assert_eq!(px0, 100);
        // S ask steps down to 100: mid_S 99.5, u ~99.5 -> band [98.0,100.0]
        // still covers 100 -> nothing is resubmitted
        packet(
            &mut s,
            &mut p,
            &[
                ev(base + 31 * SECOND, 0, 70, 'B', 1, 100, 10),
                ev(base + 31 * SECOND, 1, 60, 'S', 1, 100, 100),
            ],
        );
        let (id1, px1, _) = f_orders(&s, Side::Buy)[0];
        assert_eq!((id1, px1), (id0, 100));
        assert_eq!(p.stat_moves[0], 0);
        assert_eq!(p.stat_submits[0], 2); // initial bid + ask
        // pull every S bid at 99 (adds left by books at t5..t30) and rest a
        // bid at 97: mid_S drops to (97+100)/2 = 98.5, u ~98.5, band
        // [97.0,99.0] -> the resting 100 bid is out; exactly one cancel and
        // one new quote at floor(u) = 98
        packet(
            &mut s,
            &mut p,
            &[
                ev(base + 32 * SECOND, 0, 71, 'B', 1, 100, 10),
                ev(base + 32 * SECOND, 1, 12, 'B', 0, 0, 0),
                ev(base + 32 * SECOND, 1, 22, 'B', 0, 0, 0),
                ev(base + 32 * SECOND, 1, 32, 'B', 0, 0, 0),
                ev(base + 32 * SECOND, 1, 42, 'B', 0, 0, 0),
                ev(base + 32 * SECOND, 1, 61, 'B', 1, 97, 100),
            ],
        );
        packet(
            &mut s,
            &mut p,
            &[
                ev(base + 33 * SECOND, 0, 72, 'B', 1, 100, 10),
                ev(base + 33 * SECOND, 1, 62, 'B', 1, 97, 100),
            ],
        );
        let orders = f_orders(&s, Side::Buy);
        assert_eq!(orders.len(), 1);
        assert_eq!(orders[0].1, 98);
        assert_ne!(orders[0].0, id0);
        // only the bid left its band (the wider basis lifted the ask
        // ideal too, so the 102 ask stayed inside): one cancel + resubmit
        assert_eq!(p.stat_moves[0], 1);
        assert_eq!(p.stat_submits[0], 3);
        assert_eq!(p.stat_pulls[0], 0);
        // S bid improves to 98 -> mid_S 99, u ~99, band [97.5,99.5]: the
        // resting 98 bid stays inside -> no further requote
        packet(
            &mut s,
            &mut p,
            &[
                ev(base + 34 * SECOND, 0, 73, 'B', 1, 100, 10),
                ev(base + 34 * SECOND, 1, 63, 'B', 1, 98, 100),
            ],
        );
        let orders = f_orders(&s, Side::Buy);
        assert_eq!(orders.len(), 1);
        assert_eq!(orders[0].1, 98);
        assert_eq!(p.stat_moves[0], 1);
    }

    #[test]
    fn gating_does_not_count_own_resting_order() {
        // pair position held near the limit: size=10, max_exposure=30,
        // F already long 1 lot (10 base). A resting long-side quote must
        // not be pulled/replaced even though p + inflight + size sits at
        // the limit -- the side's own order is excluded from inflight.
        let params = PARAMS.replace("max_exposure = 100", "max_exposure = 30");
        let root = tempfile::tempdir().unwrap();
        let c = config(&params);
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        quoted(&mut s, &mut p, base);
        // pair position long one lot -> p = 10 = size
        p.rt[0].known = 1;
        let (id0, px0, _) = f_orders(&s, Side::Buy)[0];
        assert_eq!(px0, 100);
        // many packets, no fair change: the long-side quote survives
        for (k, id) in [(1, 50), (2, 60), (3, 70), (4, 80)] {
            books(
                &mut s,
                &mut p,
                base + (30 + k) * SECOND,
                id,
                (100, 102),
                (99, 101),
            );
        }
        let (id1, px1, _) = f_orders(&s, Side::Buy)[0];
        assert_eq!((id1, px1), (id0, px0), "long-side quote must not flap");
        assert_eq!(p.stat_pulls[0], 0);
        assert_eq!(p.stat_moves[0], 0);
        assert_eq!(p.stat_submits[0], 2);
        // the limit still binds: at p = 30 the long side cannot be quoted
        p.rt[0].known = 3;
        books(
            &mut s,
            &mut p,
            base + 36 * SECOND,
            90,
            (100, 102),
            (99, 101),
        );
        books(
            &mut s,
            &mut p,
            base + 37 * SECOND,
            91,
            (100, 102),
            (99, 101),
        );
        assert_eq!(
            f_orders(&s, Side::Buy).iter().filter(|o| o.2).count(),
            0,
            "no active long-side quote once the limit is hit"
        );
        // pulled exactly once, never resubmitted
        assert_eq!(p.stat_pulls[0], 1);
        assert_eq!(p.stat_submits[0], 2);
    }

    #[test]
    fn hedge_does_not_push_pair_position_past_limit() {
        // F short 90, S long 110 -> residual +20; selling it on F (lot 10)
        // would take P to -110 < -max_exposure, so the hedge must land on S
        let root = tempfile::tempdir().unwrap();
        let c = config(PARAMS);
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        quoted(&mut s, &mut p, base);
        p.rt[0].known = -9; // P = -90
        p.rt[1].known = 110; // exposure = -90 + 110 = +20
        let residual = p.residual(&Ctx { state: &mut s });
        assert_eq!(residual, 20);
        p.send_hedge(&mut Ctx { state: &mut s }, residual, 0)
            .unwrap();
        // the market hedge sells 20 on S (fills vs the book bid on the
        // next packet), nothing was sold on F
        books(
            &mut s,
            &mut p,
            base + 31 * SECOND,
            50,
            (100, 102),
            (99, 101),
        );
        assert_eq!(p.rt[1].known, 90);
        assert_eq!(p.rt[0].known, -9);
        assert_eq!(p.exposure(&Ctx { state: &mut s }), 0);
        // inside the limit a leg-0 hedge still goes to leg 0
        p.rt[0].known = -5; // P = -50 -> sell 10 keeps -60 > -100
        p.rt[1].known = 60;
        let residual = p.residual(&Ctx { state: &mut s });
        p.send_hedge(&mut Ctx { state: &mut s }, residual, 0)
            .unwrap();
        books(
            &mut s,
            &mut p,
            base + 32 * SECOND,
            60,
            (100, 102),
            (99, 101),
        );
        assert_eq!(p.rt[0].known, -6, "leg-0 hedge sells F inside the limit");
    }

    #[test]
    fn resting_hedge_counts_against_limit() {
        // a hedge resting on leg 0 moves P when it fills, so it must
        // count as in-flight exposure: P=10 + live long quotes (20) +
        // hedge buy (10) can reach 40 > max_exposure(30) -- the
        // long-side quotes must come down while it rests
        let params = passive_params().replace("max_exposure = 100", "max_exposure = 30");
        let root = tempfile::tempdir().unwrap();
        let c = config(&params);
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        quoted(&mut s, &mut p, base);
        // residual -10 -> passive hedge buys 1 F lot at the bid (stays on
        // leg 0: 0 + 20 inflight + 10 = 30 <= 30)
        p.send_hedge(&mut Ctx { state: &mut s }, -10, 0).unwrap();
        let hedge_id = *p
            .live
            .iter()
            .find(|(_, o)| o.role == Role::Hedge)
            .map(|(id, _)| id)
            .expect("hedge live");
        assert_eq!(p.live[&hedge_id].leg, 0);
        p.rt[0].known = 1; // P = 10
        // unchanged books: worst case 10 + (10 + 10 + 10) + 10 > 30, so
        // both long-side quotes are pulled, short-side quotes stay
        books(
            &mut s,
            &mut p,
            base + 31 * SECOND,
            50,
            (100, 102),
            (99, 101),
        );
        books(
            &mut s,
            &mut p,
            base + 32 * SECOND,
            60,
            (100, 102),
            (99, 101),
        );
        assert_eq!(
            f_orders(&s, Side::Buy).iter().filter(|o| o.2).count(),
            1,
            "only the hedge buy may rest; the long-side quote is pulled"
        );
        assert_eq!(p.stat_pulls[0], 1);
        // the hedge fill then lands inside the limit: P = 20 <= 30.
        // wipe every older book bid at 100 so the hedge is queue-first,
        // then rest a fresh bid and print a sell trade against it
        wipe(
            &mut s,
            &mut p,
            base + 33 * SECOND,
            &[10, 20, 30, 40, 50, 60],
        );
        packet(
            &mut s,
            &mut p,
            &[
                ev(base + 34 * SECOND, 0, 700, 'B', 1, 100, 10),
                ev(base + 34 * SECOND, 0, 701, 'S', 1, 100, 1),
                trd(base + 34 * SECOND, 0, 700, 'B', 100, 1, 700),
                trd(base + 34 * SECOND, 0, 701, 'S', 100, 1, 700),
            ],
        );
        assert_eq!(p.rt[0].known, 2);
        // and a buy hedge is rerouted to leg 1 when P sits at the limit:
        // P=30 + 10 would breach 30
        p.rt[0].known = 3;
        p.rt[1].known = -40; // E = 30 - 40 = -10 -> buy 10 more
        let residual = p.residual(&Ctx { state: &mut s });
        p.send_hedge(&mut Ctx { state: &mut s }, residual, 0)
            .unwrap();
        let leg = p
            .live
            .iter()
            .filter(|(_, o)| o.role == Role::Hedge && !o.closing)
            .max_by_key(|(id, _)| *id)
            .map(|(_, o)| o.leg);
        assert_eq!(leg, Some(1), "breaching leg-0 hedge must reroute to leg 1");
    }

    fn prior_params() -> String {
        PARAMS.replace(
            "hedge = \"market\"",
            "hedge = \"market\"\nprior = \"d_implied\"",
        )
    }
    // funding file with one row at the lag-7 reference of day()
    // (1970-01-02 -> 1969-12-26), plus a stray later row that must
    // never be picked
    fn write_funding(root: &Path, rows: &str) -> PathBuf {
        let path = root.join("funding.json");
        std::fs::write(&path, format!("{{\"rows\":[{rows}]}}")).unwrap();
        path
    }
    fn prior_config(root: &Path, rows: &str) -> Config {
        let mut c = config(&prior_params());
        c.funding.insert("F".into(), write_funding(root, rows));
        c
    }
    #[test]
    fn prior_lookup_exact_lag_and_holiday_falls_back_to_twap() {
        let root = tempfile::tempdir().unwrap();
        // exact ref row + a FUTURE row (1970-01-05): the future row
        // must never be used
        let rows = "{\"date\":\"1969-12-26\",\"d_implied\":0.5},\
                    {\"date\":\"1970-01-05\",\"d_implied\":9.9}";
        let c = prior_config(root.path(), rows);
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        assert_eq!(p.prior_val, Some(0.5));
        // before TWAP coverage the fair is the prior alone
        assert_eq!(p.fair(base + 12 * SECOND), Some(0.5));
        quoted(&mut s, &mut p, base);
        // twap=1.0 (basis held at 1); w=0 at twap_start, 1 at prior_until
        // (default trade_end = base+60s), 0.5 at the midpoint
        assert_eq!(p.fair(base + 10 * SECOND), Some(0.5));
        assert_eq!(p.fair(base + 60 * SECOND), Some(1.0));
        assert_eq!(p.fair(base + 35 * SECOND), Some(0.75));
        assert_eq!(p.prior_w(base + 90 * SECOND), 1.0);
        // a day whose reference row is a holiday/missing -> no prior
        let root2 = tempfile::tempdir().unwrap();
        let c2 = prior_config(root2.path(), "{\"date\":\"1969-12-19\",\"d_implied\":0.5}");
        let mut p2 = PairTwap::new(&c2).unwrap();
        let mut s2 = state(root2.path(), c2);
        let base2 = begin(&mut s2, &mut p2);
        assert_eq!(p2.prior_val, None);
        quoted(&mut s2, &mut p2, base2);
        assert_eq!(p2.fair(base2 + 30 * SECOND), Some(1.0));
        assert_eq!(p2.prior_w(base2 + 30 * SECOND), 1.0);
    }
    #[test]
    fn unlimited_exposure_when_max_exposure_absent_or_zero() {
        for params in [
            PARAMS.replace("max_exposure = 100\n", ""),
            PARAMS.replace("max_exposure = 100", "max_exposure = 0"),
        ] {
            let root = tempfile::tempdir().unwrap();
            let c = config(&params);
            let mut p = PairTwap::new(&c).unwrap();
            let mut s = state(root.path(), c);
            let base = begin(&mut s, &mut p);
            quoted(&mut s, &mut p, base);
            // far past the old limit: long-side quotes still allowed
            p.rt[0].known = 50; // P = 500
            books(
                &mut s,
                &mut p,
                base + 31 * SECOND,
                50,
                (100, 102),
                (99, 101),
            );
            books(
                &mut s,
                &mut p,
                base + 32 * SECOND,
                60,
                (100, 102),
                (99, 101),
            );
            assert!(
                f_orders(&s, Side::Buy).iter().any(|o| o.2),
                "long quote must exist with unlimited exposure"
            );
        }
    }
    #[test]
    fn leg_quote_flag_disables_only_that_legs_quotes() {
        for (params, quoted_sym, hedge_sym) in [
            (
                PARAMS.replace("symbol = \"S\"", "symbol = \"S\"\nquote = false"),
                "F",
                "S",
            ),
            (
                PARAMS.replace("symbol = \"F\"", "symbol = \"F\"\nquote = false"),
                "S",
                "F",
            ),
        ] {
            let root = tempfile::tempdir().unwrap();
            let c = config(&params);
            let mut p = PairTwap::new(&c).unwrap();
            let mut s = state(root.path(), c);
            let base = begin(&mut s, &mut p);
            quoted(&mut s, &mut p, base);
            assert!(
                s.orders.values().all(|o| o.symbol == quoted_sym),
                "only {quoted_sym} may be quoted"
            );
            // a maker fill on the quoted leg still taker-hedges on the
            // non-quoted leg
            if quoted_sym == "F" {
                hit_f_bid(&mut s, &mut p, base + 35 * SECOND, 10, 50, 1);
            } else {
                hit_s_bid(&mut s, &mut p, base + 35 * SECOND, 12, 51, 10);
            }
            assert!(
                s.orders
                    .values()
                    .any(|o| o.symbol == hedge_sym && o.price.is_none()),
                "hedge must still trade on {hedge_sym}"
            );
        }
    }
    #[test]
    fn prior_none_is_unchanged() {
        let c = config(PARAMS);
        let p = PairTwap::new(&c).unwrap();
        assert!(p.prior_rows.is_empty());
        assert_eq!(p.fair(i64::MIN), None);
    }

    fn passive_params() -> String {
        PARAMS.replace(
            "hedge = \"market\"",
            "hedge = \"passive\"
max_unhedged_ns = 3000000000",
        )
    }

    #[test]
    fn passive_hedge_joins_best_and_fills() {
        let root = tempfile::tempdir().unwrap();
        let c = config(&passive_params());
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        quoted(&mut s, &mut p, base);
        hit_f_bid(&mut s, &mut p, base + 35 * SECOND, 10, 50, 1);
        // maker fill -> LIMIT sell on S at the best ask 101, no market order
        let hedge: Vec<(i64, Option<i64>)> = s
            .orders
            .values()
            .filter(|o| o.symbol == "S" && o.side == Side::Sell)
            .map(|o| (o.qty, o.price))
            .collect();
        assert!(hedge.iter().all(|(_, pr)| pr.is_some()));
        assert!(hedge.iter().any(|(q, pr)| *q == 10 && *pr == Some(101 * P)));
        // lift the ask -> the whole hedge fills, no market order ever
        hit_s_ask(&mut s, &mut p, base + 36 * SECOND, 13, 51, 101, 10);
        assert_eq!(p.rt[1].known, -10);
        assert_eq!(p.exposure(&Ctx { state: &mut s }), 0);
        assert!(
            s.orders
                .values()
                .filter(|o| o.symbol == "S" && o.side == Side::Sell)
                .all(|o| o.price.is_some())
        );
    }

    #[test]
    fn passive_hedge_timeout_takes_remainder() {
        let root = tempfile::tempdir().unwrap();
        let c = config(&passive_params());
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        quoted(&mut s, &mut p, base);
        hit_f_bid(&mut s, &mut p, base + 35 * SECOND, 10, 50, 1);
        assert_eq!(p.rt[1].known, 0, "hedge rests, no fills yet");
        // nobody lifts the offer; max_unhedged (3s) elapses
        let mut market_qty = 0i64;
        for (sec, id) in [(40, 60), (41, 70), (42, 80), (43, 90)] {
            books(
                &mut s,
                &mut p,
                base + sec * SECOND,
                id,
                (100, 102),
                (99, 101),
            );
            market_qty += s
                .orders
                .values()
                .filter(|o| o.symbol == "S" && o.side == Side::Sell && o.price.is_none())
                .map(|o| o.qty)
                .sum::<i64>();
        }
        // a market sell on S for the full remainder closed the pair
        assert_eq!(market_qty, 10);
        assert_eq!(p.rt[1].known, -10);
        assert_eq!(p.exposure(&Ctx { state: &mut s }), 0);
        assert!(!p.live.values().any(|o| o.role == Role::Hedge));
    }

    #[test]
    fn passive_hedge_rejoins_when_best_moves() {
        let root = tempfile::tempdir().unwrap();
        let c = config(&passive_params());
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        quoted(&mut s, &mut p, base);
        hit_f_bid(&mut s, &mut p, base + 35 * SECOND, 10, 50, 1);
        assert!(
            s.orders
                .values()
                .any(|o| o.symbol == "S" && o.price == Some(101 * P))
        );
        // the S ask improves to 100 -> stale hedge cancelled, rejoins at 100
        packet(
            &mut s,
            &mut p,
            &[
                ev(base + 36 * SECOND, 0, 70, 'B', 1, 100, 10),
                ev(base + 36 * SECOND, 1, 60, 'S', 1, 100, 100),
            ],
        );
        packet(
            &mut s,
            &mut p,
            &[
                ev(base + 36 * SECOND + SECOND / 2, 0, 71, 'B', 1, 100, 10),
                ev(base + 36 * SECOND + SECOND / 2, 1, 61, 'B', 1, 99, 100),
            ],
        );
        packet(
            &mut s,
            &mut p,
            &[
                ev(base + 37 * SECOND, 0, 72, 'B', 1, 100, 10),
                ev(base + 37 * SECOND, 1, 62, 'B', 1, 99, 100),
            ],
        );
        let live_hedge: Vec<i64> = p
            .live
            .values()
            .filter(|o| o.role == Role::Hedge && !o.closing)
            .map(|o| o.price / P)
            .collect();
        assert_eq!(live_hedge, [100]);
    }

    #[test]
    fn passive_hedge_partial_fill_then_market_remainder() {
        let root = tempfile::tempdir().unwrap();
        let c = config(&passive_params());
        let mut p = PairTwap::new(&c).unwrap();
        let mut s = state(root.path(), c);
        let base = begin(&mut s, &mut p);
        quoted(&mut s, &mut p, base);
        hit_f_bid(&mut s, &mut p, base + 35 * SECOND, 10, 50, 1);
        assert!(
            s.orders
                .values()
                .any(|o| o.symbol == "S" && o.price == Some(101 * P))
        );
        // F bid improves to 101 -> mid_F 101.5, the S ask quote reprices to
        // 102 while the passive hedge keeps resting at the book best 101
        packet(
            &mut s,
            &mut p,
            &[
                ev(base + 35 * SECOND + SECOND / 2, 0, 70, 'B', 1, 101, 10),
                ev(base + 35 * SECOND + SECOND / 2, 1, 60, 'B', 1, 99, 100),
            ],
        );
        // an aggressor lifting 4 at 101 now fills only the hedge
        hit_s_ask(&mut s, &mut p, base + 36 * SECOND, 13, 51, 101, 4);
        assert_eq!(p.rt[1].known, -4);
        let hedge_rem: i64 = p
            .live
            .values()
            .filter(|o| o.role == Role::Hedge)
            .map(|o| o.remaining)
            .sum();
        assert_eq!(hedge_rem, -6, "4 of the 10 hedge lots filled");
        // timeout: cancel the rest, then market-take only the remainder
        let mut market_qty = 0i64;
        for (sec, id) in [(40, 60), (41, 70), (42, 80), (43, 90)] {
            books(
                &mut s,
                &mut p,
                base + sec * SECOND,
                id,
                (100, 102),
                (99, 101),
            );
            market_qty += s
                .orders
                .values()
                .filter(|o| o.symbol == "S" && o.side == Side::Sell && o.price.is_none())
                .map(|o| o.qty)
                .sum::<i64>();
        }
        assert_eq!(market_qty, 6);
        assert_eq!(p.rt[1].known, -10);
        assert_eq!(p.exposure(&Ctx { state: &mut s }), 0);
    }
}
