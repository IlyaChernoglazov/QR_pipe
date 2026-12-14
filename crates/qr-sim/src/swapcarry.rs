//! `swap_carry`: edge-driven physical CNY carry + passive swap trap.
//!
//! The book is CNY by value date (engine spot ledger) hedged by a CNYRUBF
//! perp short: holding +X CNY overnight earns the perp funding `f(d)` and
//! costs the TOD/TOM swap points `P(d)` for the roll. Once a day at
//! `decide_at` the strategy estimates tonight's carry edge
//!     edge_long  = f_hat(d) - P_buy_exec
//!     edge_short = P_sell_exec - f_hat        (if allow_reverse)
//! where f_hat accumulates the intraday F-TOM basis over `basis_start..
//! basis_end` minus `funding_k1`, and picks the overnight target:
//! `+carry_cny`, `-carry_cny` or 0. After the decision the ledger is
//! driven to the target by taker programs before `flat_by` (TOD close)
//! and `roll_by` (swap close):
//!   (a) due-today: rolled via the swap (long: buy, short: sell) or
//!       flattened through TOD;
//!   (b) TOM value-date bucket -> target via TOM trades;
//!   (c) the perp mirrors -total_spot_cny / perp_lot on every fill.
//!
//! A passive trap can work the roll instead of paying the offer: while
//! `trap_start..trap_end` a resting swap BID sits at
//! `parity_mid - trap_offset` (parity_mid = TOM_mid - TOD_mid) against
//! CNY deliverable today (due bucket plus, if `trap_use_inventory`, the
//! delivered bucket). A fill is a cheap roll; with `trap_scalp` an
//! offer is immediately posted at parity mid to take the dislocation
//! out in cash instead of holding it. `max_vd_span` refuses rolls into
//! multi-day value gaps (Friday/holiday-eve swap prices are not cheap,
//! they buy more days).
use super::strategies::keys;
use super::*;

#[derive(Clone, Copy, PartialEq)]
enum Leg {
    Tod,
    Tom,
    Swap,
    Perp,
}
struct Child {
    leg: Leg,
    side: Side,
    remaining: i64, // signed CNY base units
}
pub struct SwapCarry {
    perp: String,
    group: String,
    tod: String,
    tom: String,
    swap: Option<String>,
    carry_cny: i64,
    allow_reverse: bool,
    min_edge: f64,
    funding_k1: f64,
    db_forecast: f64,
    basis_start: i64,
    basis_end: i64,
    decide_at: i64,
    flat_by: i64,
    roll_by: i64,
    max_vd_span: i64,
    trap: bool,
    trap_offset: f64,
    trap_requote_ticks: i64,
    trap_scalp: bool,
    trap_use_inventory: bool,
    trap_start: i64,
    trap_end: i64,
    entry_tod: bool,
    max_child_cny: i64,
    slice_ns: i64,
    // runtime
    live: BTreeMap<u64, Child>,
    trap_id: Option<u64>,
    trap_px: i64,
    trap_cny: i64,
    resale_id: Option<u64>,
    resale_cny: i64,
    decided: bool,
    want: i64,
    b_acc: f64,
    b_last: Option<(i64, f64)>,
    next_slice: i64,
    decide_ts: i64,
    flat_ts: i64,
    roll_ts: i64,
    trap_start_ts: i64,
    trap_end_ts: i64,
    basis_start_ts: i64,
    basis_end_ts: i64,
}
impl SwapCarry {
    pub fn new(c: &Config) -> Result<Self> {
        keys(
            c,
            &[
                "perp",
                "group",
                "carry_cny",
                "allow_reverse",
                "min_edge",
                "funding_k1",
                "db_forecast",
                "basis_start",
                "basis_end",
                "decide_at",
                "flat_by",
                "roll_by",
                "max_vd_span",
                "trap",
                "trap_offset",
                "trap_requote_ticks",
                "trap_scalp",
                "trap_use_inventory",
                "trap_start",
                "trap_end",
                "entry",
                "max_child_cny",
                "slice_ns",
            ],
        )?;
        let perp = c
            .params
            .get("perp")
            .and_then(|v| v.as_str())
            .context("perp parameter required")?
            .to_string();
        ensure!(c.symbols.contains(&perp), "perp outside universe");
        let group = c
            .params
            .get("group")
            .and_then(|v| v.as_str())
            .context("group parameter required")?
            .to_string();
        let g = c
            .spot_groups
            .get(&group)
            .with_context(|| format!("unknown spot group {group}"))?;
        for symbol in [&g.tod, &g.tom] {
            ensure!(
                c.symbols.iter().any(|s| s == symbol),
                "spot leg outside universe"
            );
        }
        if let Some(swap) = &g.swap {
            ensure!(
                c.symbols.iter().any(|s| s == swap),
                "swap leg outside universe"
            );
        }
        let f = |name: &str, d: f64| -> Result<f64> {
            c.params
                .get(name)
                .map(|v| {
                    v.as_float()
                        .or_else(|| v.as_integer().map(|x| x as f64))
                        .with_context(|| format!("{name} must be numeric"))
                })
                .unwrap_or(Ok(d))
        };
        let carry_cny = int_param(c, "carry_cny", 10_000_000)?;
        let min_edge = f("min_edge", 0.0005)?;
        let funding_k1 = f("funding_k1", 0.0)?;
        let db_forecast = f("db_forecast", 0.0)?;
        let basis_start = time_param(c, "basis_start", "10:00:00")?;
        let basis_end = time_param(c, "basis_end", "18:45:00")?;
        let decide_at = time_param(c, "decide_at", "17:15:00")?;
        let flat_by = time_param(c, "flat_by", "17:40:00")?;
        let roll_by = time_param(c, "roll_by", "18:30:00")?;
        let trap_start = time_param(c, "trap_start", "10:00:00")?;
        let trap_end = time_param(c, "trap_end", "17:50:00")?;
        ensure!(
            basis_start < basis_end
                && decide_at <= flat_by
                && flat_by <= roll_by
                && trap_start < trap_end
                && trap_end <= roll_by,
            "invalid schedule"
        );
        let max_vd_span = int_param(c, "max_vd_span", 1)?;
        let trap_offset = f("trap_offset", 0.001)?;
        let trap_requote_ticks = int_param(c, "trap_requote_ticks", 1)?;
        let allow_reverse = bool_param(c, "allow_reverse", false)?;
        let trap = bool_param(c, "trap", true)?;
        let trap_scalp = bool_param(c, "trap_scalp", false)?;
        let trap_use_inventory = bool_param(c, "trap_use_inventory", true)?;
        let entry_tod = match c
            .params
            .get("entry")
            .and_then(|v| v.as_str())
            .unwrap_or("tom")
        {
            "tom" => false,
            "tod_swap" => true,
            _ => anyhow::bail!("invalid entry"),
        };
        ensure!(
            !entry_tod || (trap && g.swap.is_some()),
            "entry=tod_swap requires trap+swap"
        );
        ensure!(
            !trap || g.swap.is_some(),
            "trap requires a swap leg in the group"
        );
        let max_child_cny = int_param(c, "max_child_cny", 2_000_000)?;
        let slice_ns = int_param(c, "slice_ns", 5 * SECOND)?;
        ensure!(
            carry_cny > 0 && max_child_cny > 0 && slice_ns > 0 && max_vd_span >= 1,
            "invalid swap_carry params"
        );
        Ok(Self {
            perp,
            group,
            tod: g.tod.clone(),
            tom: g.tom.clone(),
            swap: g.swap.clone(),
            carry_cny,
            allow_reverse,
            min_edge,
            funding_k1,
            db_forecast,
            basis_start,
            basis_end,
            decide_at,
            flat_by,
            roll_by,
            max_vd_span,
            trap,
            trap_offset,
            trap_requote_ticks,
            trap_scalp,
            trap_use_inventory,
            trap_start,
            trap_end,
            entry_tod,
            max_child_cny,
            slice_ns,
            live: BTreeMap::new(),
            trap_id: None,
            trap_px: 0,
            trap_cny: 0,
            resale_id: None,
            resale_cny: 0,
            decided: false,
            want: 0,
            b_acc: 0.0,
            b_last: None,
            next_slice: i64::MIN,
            decide_ts: 0,
            flat_ts: 0,
            roll_ts: 0,
            trap_start_ts: 0,
            trap_end_ts: 0,
            basis_start_ts: 0,
            basis_end_ts: 0,
        })
    }
    fn tradable(ctx: &Ctx<'_>, symbol: &str) -> bool {
        ctx.book(symbol).is_some_and(|b| b.phase.is_tradable())
    }
    fn leg_symbol(&self, leg: Leg) -> &str {
        match leg {
            Leg::Tod => &self.tod,
            Leg::Tom => &self.tom,
            Leg::Swap => self.swap.as_deref().unwrap_or(&self.tom),
            Leg::Perp => &self.perp,
        }
    }
    fn leg_live(&self, leg: Leg) -> bool {
        self.live.values().any(|c| c.leg == leg)
    }
    fn total_spot(&self, ctx: &Ctx<'_>) -> i64 {
        ctx.value_dates(&self.group).iter().map(|(_, q)| *q).sum()
    }
    /// Mid of a book, in absolute price units.
    fn mid(ctx: &Ctx<'_>, symbol: &str) -> Option<f64> {
        ctx.book(symbol).and_then(|b| b.mid())
    }
    /// Parity swap level: TOM_mid - TOD_mid (RUB per CNY).
    fn parity(&self, ctx: &Ctx<'_>) -> Option<f64> {
        Some(Self::mid(ctx, &self.tom)? - Self::mid(ctx, &self.tod)?)
    }
    fn send(
        &mut self,
        ctx: &mut Ctx<'_>,
        leg: Leg,
        side: Side,
        cny: i64,
        reason: &str,
    ) -> Result<()> {
        if cny <= 0 || self.leg_live(leg) {
            return Ok(());
        }
        let symbol = self.leg_symbol(leg);
        if !Self::tradable(ctx, symbol) {
            return Ok(());
        }
        let lot = ctx.lot(symbol);
        let step = ctx.qty_step(symbol);
        let mut qty = (cny / lot).min(ctx.config().max_order_qty_of(symbol));
        qty -= qty % step;
        if qty <= 0 {
            return Ok(());
        }
        let submitted = ctx.submit_market(symbol, side, qty);
        let id = match submitted {
            Ok(id) => id,
            Err(e) => {
                let _ = ctx.record("child_reject", symbol, cny as f64, &format!("{e}"));
                return Ok(());
            }
        };
        let _ = ctx.record(reason, symbol, (side.sign() * qty * lot) as f64, "taker");
        self.live.insert(
            id,
            Child {
                leg,
                side,
                remaining: side.sign() * qty * lot,
            },
        );
        Ok(())
    }
    /// Funding estimate for tonight: time-weighted basis over
    /// [basis_start, basis_end] minus the K1 threshold.
    fn funding_hat(&self, ctx: &Ctx<'_>) -> Option<f64> {
        let tom = Self::mid(ctx, &self.tom)?;
        let f = Self::mid(ctx, &self.perp)?;
        let b_now = f - tom;
        let now = ctx.now();
        let window = (self.basis_end_ts - self.basis_start_ts) as f64;
        let acc = self.b_acc + b_now * (self.basis_end_ts - now).max(0) as f64;
        Some(acc / window - self.funding_k1)
    }
    /// One decision per day at `decide_at`: set the overnight target.
    fn decide(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        self.decided = true;
        if let Some(id) = self.trap_id.take() {
            ctx.cancel(id)?;
        }
        if let Some(id) = self.resale_id.take() {
            ctx.cancel(id)?;
        }
        let vd = ctx.tom_value_date(&self.group).ok();
        let span = vd.map(|v| (v - ctx.today()).num_days());
        let f_hat = self.funding_hat(ctx);
        let book = self.swap.as_deref().and_then(|s| ctx.book(s));
        let parity = self.parity(ctx);
        let p_buy = book
            .as_ref()
            .and_then(|b| b.ask)
            .map(|q| q.price as f64 / PRICE_SCALE as f64)
            .or(parity);
        let p_sell = book
            .as_ref()
            .and_then(|b| b.bid)
            .map(|q| q.price as f64 / PRICE_SCALE as f64)
            .or(parity);
        self.want = 0;
        let (mut e_long, mut e_short) = (f64::NAN, f64::NAN);
        if let (Some(span), Some(f_hat), Some(pb), Some(ps)) = (span, f_hat, p_buy, p_sell) {
            e_long = f_hat - pb - self.db_forecast;
            e_short = ps - f_hat + self.db_forecast;
            if span <= self.max_vd_span {
                if e_long > self.min_edge {
                    self.want = self.carry_cny;
                } else if self.allow_reverse && e_short > self.min_edge {
                    self.want = -self.carry_cny;
                }
            }
        }
        let _ = ctx.record(
            "decide",
            "want",
            self.want as f64,
            &format!(
                "f_hat={:.5} p_buy={:.5} p_sell={:.5} e_long={:.5} e_short={:.5} vd={:?} span={:?}",
                f_hat.unwrap_or(f64::NAN),
                p_buy.unwrap_or(f64::NAN),
                p_sell.unwrap_or(f64::NAN),
                e_long,
                e_short,
                vd,
                span
            ),
        );
        Ok(())
    }
    /// Passive swap bid at parity-offset rolling deliverable CNY.
    fn work_trap(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        let now = ctx.now();
        let in_window = (self.trap_start_ts..self.trap_end_ts).contains(&now);
        let decided_out = self.decided && self.want <= 0;
        let vd_ok = ctx
            .tom_value_date(&self.group)
            .map(|vd| (vd - ctx.today()).num_days() <= self.max_vd_span)
            .unwrap_or(false);
        let mut eligible = ctx.value_balance(&self.group, ctx.today()).max(0);
        if self.trap_use_inventory {
            eligible += ctx.value_balance(&self.group, DELIVERED).max(0);
        }
        // CNY already in-flight into the swap can't be offered twice
        eligible -= self
            .live
            .values()
            .filter(|c| c.leg == Leg::Swap && c.side == Side::Buy)
            .map(|c| c.remaining)
            .sum::<i64>();
        eligible = eligible.max(0);
        if !self.trap || !in_window || decided_out || !vd_ok || eligible <= 0 {
            if let Some(id) = self.trap_id.take() {
                ctx.cancel(id)?;
            }
            return Ok(());
        }
        let Some(parity) = self.parity(ctx) else {
            return Ok(());
        };
        let swap = self.swap.clone().unwrap();
        let tick = 1e-5;
        let target = ((parity - self.trap_offset) / tick).floor() * tick;
        let px = (target * PRICE_SCALE as f64).round() as i64;
        if px <= 0 {
            return Ok(());
        }
        // never cross the offer
        if let Some(book) = ctx.book(&swap)
            && let Some(ask) = book.ask
            && px >= ask.price
        {
            return Ok(());
        }
        let lot = ctx.lot(&swap);
        let swap_lot = ctx.qty_step(&swap).max(1);
        let qty_cny = eligible.min(self.max_child_cny) / swap_lot * swap_lot;
        if qty_cny <= 0 {
            return Ok(());
        }
        if let Some(id) = self.trap_id {
            let moved = (px - self.trap_px).abs()
                >= self.trap_requote_ticks * (tick * PRICE_SCALE as f64) as i64;
            if moved || qty_cny > self.trap_cny {
                ctx.cancel(id)?;
                self.trap_id = None;
            } else {
                return Ok(());
            }
        }
        match ctx.submit_limit(&swap, Side::Buy, px, qty_cny / lot) {
            Ok(id) => {
                self.trap_id = Some(id);
                self.trap_px = px;
                self.trap_cny = qty_cny;
                let _ = ctx.record(
                    "trap",
                    "bid",
                    qty_cny as f64,
                    &format!("px={} parity={parity:.5}", px as f64 / PRICE_SCALE as f64),
                );
            }
            Err(e) => {
                let _ = ctx.record("trap_reject", &swap, qty_cny as f64, &format!("{e}"));
            }
        }
        Ok(())
    }
    /// After a trap fill in scalp mode: post the resale offer at parity.
    fn work_resale(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        if !self.trap_scalp || self.resale_cny <= 0 || self.resale_id.is_some() {
            return Ok(());
        }
        if ctx.now() >= self.trap_end_ts {
            return Ok(());
        }
        let Some(parity) = self.parity(ctx) else {
            return Ok(());
        };
        let swap = self.swap.clone().unwrap();
        let px = ((parity / 1e-5).round() * 1e-5 * PRICE_SCALE as f64).round() as i64;
        if px <= 0 || !Self::tradable(ctx, &swap) {
            return Ok(());
        }
        let lot = ctx.lot(&swap);
        match ctx.submit_limit(&swap, Side::Sell, px, self.resale_cny / lot) {
            Ok(id) => {
                self.resale_id = Some(id);
                let _ = ctx.record(
                    "scalp",
                    "offer",
                    self.resale_cny as f64,
                    &format!("px={}", px),
                );
            }
            Err(e) => {
                let _ = ctx.record("scalp_reject", &swap, 0.0, &format!("{e}"));
            }
        }
        Ok(())
    }
    fn work(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        let now = ctx.now();
        // accumulate the intraday F-TOM basis for the funding estimate
        if (self.basis_start_ts..self.basis_end_ts).contains(&now)
            && let (Some(f), Some(t)) = (Self::mid(ctx, &self.perp), Self::mid(ctx, &self.tom))
        {
            let b = f - t;
            if let Some((ts, _)) = self.b_last {
                self.b_acc += b * (now - ts) as f64;
            }
            self.b_last = Some((now, b));
        }
        // (c) perp hedge follows total spot on every tick
        let perp_lot = ctx.lot(&self.perp);
        if perp_lot > 0 {
            let total = self.total_spot(ctx);
            let target = -(total / perp_lot);
            let in_flight: i64 = self
                .live
                .values()
                .filter(|c| c.leg == Leg::Perp)
                .map(|c| c.remaining / perp_lot)
                .sum();
            let diff = target - (ctx.position(&self.perp) + in_flight);
            if diff != 0 {
                let chunk = (self.max_child_cny / perp_lot).max(1);
                let qty = diff.abs().min(chunk) * perp_lot;
                let side = if diff > 0 { Side::Buy } else { Side::Sell };
                self.send(ctx, Leg::Perp, side, qty, "hedge")?;
            }
        }
        self.work_trap(ctx)?;
        self.work_resale(ctx)?;
        if !self.decided && now >= self.decide_ts {
            self.decide(ctx)?;
        }
        if !self.decided || now < self.next_slice {
            return Ok(());
        }
        self.next_slice = now + self.slice_ns;
        // enforcement between decide_at and the deadlines
        let today = ctx.today();
        let due = ctx.value_balance(&self.group, today);
        let tom_vd = ctx.tom_value_date(&self.group).ok();
        let swap_lot = self
            .swap
            .as_ref()
            .map(|s| ctx.qty_step(s).max(1) * ctx.lot(s));
        // (a) due-today program -> 0
        if due != 0 {
            let roll = (self.want > 0 && due > 0) || (self.want < 0 && due < 0);
            if roll && now <= self.roll_ts {
                if let (Some(_swap), Some(swap_lot)) = (&self.swap, swap_lot) {
                    // roll sign: want>0 buys the swap (due CNY -> vd),
                    // want<0 sells it
                    let side = if self.want > 0 { Side::Buy } else { Side::Sell };
                    let cny = due.abs().min(self.max_child_cny) / swap_lot * swap_lot;
                    if cny > 0 {
                        self.send(ctx, Leg::Swap, side, cny, "roll")?;
                    }
                }
            } else if !roll && now <= self.flat_ts {
                let side = if due > 0 { Side::Sell } else { Side::Buy };
                self.send(
                    ctx,
                    Leg::Tod,
                    side,
                    due.abs().min(self.max_child_cny),
                    "flat",
                )?;
            }
        }
        // (b) tom value-date bucket -> want
        if let Some(vd) = tom_vd {
            let current = ctx.value_balance(&self.group, vd);
            let in_flight: i64 = self
                .live
                .values()
                .filter(|c| matches!(c.leg, Leg::Swap | Leg::Tom))
                .map(|c| c.remaining)
                .sum();
            let diff = self.want - (current + in_flight);
            let tom_lot = ctx.lot(&self.tom);
            if diff.abs() >= tom_lot {
                let side = if diff > 0 { Side::Buy } else { Side::Sell };
                let leg = if diff > 0 && self.entry_tod {
                    Leg::Tod
                } else {
                    Leg::Tom
                };
                self.send(ctx, leg, side, diff.abs().min(self.max_child_cny), "entry")?;
            }
            let _ = ctx.record(
                "slice",
                "ledger",
                current as f64,
                &format!("due={due} vd={vd} want={}", self.want),
            );
        }
        Ok(())
    }
}
impl Strategy for SwapCarry {
    fn on_start_day(&mut self, _ctx: &mut Ctx<'_>, day: NaiveDate) -> Result<()> {
        let base = midnight(day);
        self.decide_ts = base + self.decide_at;
        self.flat_ts = base + self.flat_by;
        self.roll_ts = base + self.roll_by;
        self.trap_start_ts = base + self.trap_start;
        self.trap_end_ts = base + self.trap_end;
        self.basis_start_ts = base + self.basis_start;
        self.basis_end_ts = base + self.basis_end;
        self.decided = false;
        self.want = 0;
        self.b_acc = 0.0;
        self.b_last = None;
        self.next_slice = i64::MIN;
        Ok(())
    }
    fn on_packet(&mut self, ctx: &mut Ctx<'_>, _symbol: &str, _book: &BookView) -> Result<()> {
        self.work(ctx)
    }
    fn on_fill(&mut self, ctx: &mut Ctx<'_>, fill: &Fill) -> Result<()> {
        if let Some(c) = self.live.get_mut(&fill.order_id) {
            c.remaining -= fill.side.sign() * fill.qty * ctx.lot(&fill.symbol);
        }
        if Some(fill.order_id) == self.trap_id {
            let cny = fill.qty * ctx.lot(&fill.symbol);
            self.trap_cny -= cny;
            if self.trap_scalp {
                self.resale_cny += cny;
            }
            let _ = ctx.record(
                "trap_fill",
                &fill.symbol,
                cny as f64,
                &format!("px={} scalp={}", fill.price, self.trap_scalp),
            );
        }
        if Some(fill.order_id) == self.resale_id {
            self.resale_cny -= fill.qty * ctx.lot(&fill.symbol);
        }
        self.work(ctx)
    }
    fn on_order_done(
        &mut self,
        _ctx: &mut Ctx<'_>,
        order_id: u64,
        _symbol: &str,
        _reason: &str,
    ) -> Result<()> {
        self.live.remove(&order_id);
        if Some(order_id) == self.trap_id {
            self.trap_id = None;
            self.trap_cny = 0;
        }
        if Some(order_id) == self.resale_id {
            self.resale_id = None;
        }
        Ok(())
    }
    fn on_timer(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        self.work(ctx)
    }
    fn on_end_day(&mut self, ctx: &mut Ctx<'_>, day: NaiveDate) -> Result<()> {
        for order in ctx.open_orders() {
            ctx.cancel(order.id)?;
        }
        self.trap_id = None;
        self.resale_id = None;
        let ledger = ctx
            .value_dates(&self.group)
            .iter()
            .map(|(d, q)| format!("{d}:{q}"))
            .collect::<Vec<_>>()
            .join(",");
        let _ = ctx.record(
            "eod",
            "ledger",
            self.total_spot(ctx) as f64,
            &format!(
                "day={day} ledger=[{ledger}] perp={}",
                ctx.position(&self.perp)
            ),
        );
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
    const PARAMS: &str = r#"
perp = "F"
group = "CNY"
carry_cny = 1000
min_edge = 0.002
decide_at = "00:00:40"
flat_by = "00:01:50"
roll_by = "00:02:30"
basis_start = "00:00:00"
basis_end = "00:01:00"
trap = false
trap_start = "00:00:00"
trap_end = "00:02:00"
slice_ns = 1000000000
max_child_cny = 2000
"#;
    fn write_cal(root: &Path, days: &[&str]) -> std::path::PathBuf {
        let cal = root.join("settle.json");
        std::fs::write(&cal, json!({"meta": {}, "days": days}).to_string()).unwrap();
        cal
    }
    fn config(root: &Path, params: &str, days: &[&str]) -> Config {
        let p: toml::Table = toml::from_str(params).unwrap();
        Config {
            symbols: vec!["F".into(), "TOD".into(), "TOM".into(), "SWP".into()],
            strategy: "swap_carry".into(),
            max_order_qty: 1_000_000,
            max_position: 100_000_000,
            lot_sizes: [
                ("F".into(), 10),
                ("TOD".into(), 10),
                ("TOM".into(), 10),
                ("SWP".into(), 100),
            ]
            .into(),
            fallback_continuous: [("stock".into(), vec!["00:00:00-23:59:59.999999999".into()])]
                .into(),
            spot_groups: [(
                "CNY".into(),
                SpotGroup {
                    tod: "TOD".into(),
                    tom: "TOM".into(),
                    swap: Some("SWP".into()),
                    settlement: write_cal(root, days),
                    on_delivery: "record".into(),
                },
            )]
            .into(),
            params: p.into_iter().collect(),
            ..Config::default()
        }
    }
    fn state(root: &Path, c: Config) -> State {
        let mut s = State::new(Arc::new(c), root).unwrap();
        for name in ["F", "TOD", "TOM", "SWP"] {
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
    const DAYS: &[&str] = &[
        "2022-11-02",
        "2022-11-03",
        "2022-11-04",
        "2022-11-07",
        "2022-11-08",
    ];
    const WED: &str = "2022-11-02";
    const THU: &str = "2022-11-03";
    const FRI: &str = "2022-11-04";
    const MON: &str = "2022-11-07";
    // order: F bid/ask, TOD bid/ask, TOM bid/ask, SWP bid/ask (absolute price ints)
    struct Px {
        f_bid: i64,
        f_ask: i64,
        tod_bid: i64,
        tod_ask: i64,
        tom_bid: i64,
        tom_ask: i64,
        swp_bid: i64,
        swp_ask: i64,
    }
    fn books(s: &mut State, p: &mut SwapCarry, ts: i64, id: u64, px: &Px) {
        complete_packet(
            s,
            p,
            &[
                ev(ts, 0, id, 'B', 1, px.f_bid, 1_000_000),
                ev(ts, 0, id + 1, 'S', 1, px.f_ask, 1_000_000),
                ev(ts, 1, id + 2, 'B', 1, px.tod_bid, 1_000_000),
                ev(ts, 1, id + 3, 'S', 1, px.tod_ask, 1_000_000),
                ev(ts, 2, id + 4, 'B', 1, px.tom_bid, 1_000_000),
                ev(ts, 2, id + 5, 'S', 1, px.tom_ask, 1_000_000),
                ev(ts, 3, id + 6, 'B', 1, px.swp_bid, 1_000_000),
                ev(ts, 3, id + 7, 'S', 1, px.swp_ask, 1_000_000),
            ],
        )
        .unwrap();
    }
    fn run_window(s: &mut State, p: &mut SwapCarry, day: &str, secs: i64, px: &Px) {
        let d: NaiveDate = day.parse().unwrap();
        s.spot_start_day(d).unwrap();
        p.on_start_day(&mut Ctx { state: s }, d).unwrap();
        let base = midnight(d);
        for sec in 0..secs {
            books(s, p, base + sec * SECOND, 1000 + sec as u64 * 10, px);
        }
        s.spot_end_day(d).unwrap();
        p.on_end_day(&mut Ctx { state: s }, d).unwrap();
    }
    // B = F_mid - TOM_mid = 4.0, swap ask 2.0 -> edge_long = 2 > min_edge
    const RICH: Px = Px {
        f_bid: 104,
        f_ask: 105,
        tod_bid: 100,
        tod_ask: 101,
        tom_bid: 100,
        tom_ask: 101,
        swp_bid: 1,
        swp_ask: 2,
    };
    // B = 0.0 -> f_hat ~0, edge negative
    const FLAT: Px = Px {
        f_bid: 100,
        f_ask: 101,
        tom_bid: 100,
        tom_ask: 101,
        ..RICH
    };
    #[test]
    fn positive_edge_enters_long_carry() {
        let root = tempfile::tempdir().unwrap();
        let c = config(root.path(), PARAMS, DAYS);
        let mut s = state(root.path(), c);
        let mut p = SwapCarry::new(&s.config).unwrap();
        run_window(&mut s, &mut p, WED, 200, &RICH);
        assert_eq!(p.want, 1000);
        // bought 1000 CNY TOM (vd Thursday), perp hedge -100
        assert_eq!(
            s.spot["CNY"]
                .ledger
                .get(&THU.parse().unwrap())
                .copied()
                .unwrap_or(0),
            1000
        );
        assert_eq!(s.assets["F"].position, -100);
    }
    #[test]
    fn negative_edge_stays_flat() {
        let root = tempfile::tempdir().unwrap();
        let c = config(root.path(), PARAMS, DAYS);
        let mut s = state(root.path(), c);
        let mut p = SwapCarry::new(&s.config).unwrap();
        run_window(&mut s, &mut p, WED, 200, &FLAT);
        assert_eq!(p.want, 0);
        assert!(s.spot["CNY"].ledger.values().all(|q| *q == 0));
        assert_eq!(s.assets["F"].position, 0);
    }
    #[test]
    fn due_rolls_via_swap_when_carry_held() {
        let root = tempfile::tempdir().unwrap();
        let c = config(root.path(), PARAMS, DAYS);
        let mut s = state(root.path(), c);
        let mut p = SwapCarry::new(&s.config).unwrap();
        // Thursday: +1000 due (delivering today) while edge stays positive
        s.spot_start_day(THU.parse().unwrap()).unwrap();
        s.spot
            .get_mut("CNY")
            .unwrap()
            .ledger
            .insert(THU.parse().unwrap(), 1000);
        run_window(&mut s, &mut p, THU, 200, &RICH);
        // rolled into Friday value date, due bucket empty, perp still short
        let fri: NaiveDate = FRI.parse().unwrap();
        assert_eq!(
            s.spot["CNY"]
                .ledger
                .get(&THU.parse().unwrap())
                .copied()
                .unwrap_or(0),
            0
        );
        assert_eq!(s.spot["CNY"].ledger.get(&fri).copied().unwrap_or(0), 1000);
        assert_eq!(s.assets["F"].position, -100);
        assert!(s.assets["SWP"].filled_qty > 0);
        assert_eq!(s.spot["CNY"].n_deliveries, 0);
    }
    #[test]
    fn due_flattens_via_tod_when_edge_gone() {
        let root = tempfile::tempdir().unwrap();
        let c = config(root.path(), PARAMS, DAYS);
        let mut s = state(root.path(), c);
        let mut p = SwapCarry::new(&s.config).unwrap();
        s.spot_start_day(FRI.parse().unwrap()).unwrap();
        s.spot
            .get_mut("CNY")
            .unwrap()
            .ledger
            .insert(FRI.parse().unwrap(), 1000);
        run_window(&mut s, &mut p, FRI, 200, &FLAT);
        // Friday: edge negative -> due sold via TOD, everything flat
        assert!(s.spot["CNY"].ledger.values().all(|q| *q == 0));
        assert_eq!(s.assets["F"].position, 0);
        assert!(s.assets["TOD"].filled_qty > 0);
        assert_eq!(s.assets["SWP"].filled_qty, 0);
    }
    #[test]
    fn no_roll_into_multiday_vd_gap() {
        // Saturday settlement absent: Friday's TOM vd is Monday (span 3) and
        // max_vd_span=1 -> want forced to 0 even with positive edge
        let root = tempfile::tempdir().unwrap();
        let params = PARAMS.replace("min_edge = 0.002", "min_edge = -1.0");
        let c = config(root.path(), &params, DAYS);
        let mut s = state(root.path(), c);
        let mut p = SwapCarry::new(&s.config).unwrap();
        s.spot_start_day(FRI.parse().unwrap()).unwrap();
        s.spot
            .get_mut("CNY")
            .unwrap()
            .ledger
            .insert(FRI.parse().unwrap(), 1000);
        run_window(&mut s, &mut p, FRI, 200, &RICH);
        assert_eq!(p.want, 0);
        assert!(s.spot["CNY"].ledger.values().all(|q| *q == 0));
    }
    #[test]
    fn reverse_carry_when_swap_rich() {
        // swap bid (3.0) > f_hat (0) + min_edge -> want = -carry_cny
        let root = tempfile::tempdir().unwrap();
        let params = PARAMS.replace("min_edge = 0.002", "min_edge = 0.002\nallow_reverse = true");
        let rich_swap = Px {
            swp_bid: 3,
            swp_ask: 4,
            ..FLAT
        };
        let c = config(root.path(), &params, DAYS);
        let mut s = state(root.path(), c);
        let mut p = SwapCarry::new(&s.config).unwrap();
        run_window(&mut s, &mut p, WED, 200, &rich_swap);
        assert_eq!(p.want, -1000);
        assert_eq!(
            s.spot["CNY"]
                .ledger
                .get(&THU.parse().unwrap())
                .copied()
                .unwrap_or(0),
            -1000
        );
        assert_eq!(s.assets["F"].position, 100);
        // Monday: due -1000 rolled by selling the swap
        s.spot_start_day(MON.parse().unwrap()).unwrap();
        run_window(&mut s, &mut p, MON, 200, &rich_swap);
        assert_eq!(
            s.spot["CNY"]
                .ledger
                .get(&MON.parse().unwrap())
                .copied()
                .unwrap_or(0),
            0
        );
        assert_eq!(
            s.spot["CNY"]
                .ledger
                .get(&"2022-11-08".parse().unwrap())
                .copied()
                .unwrap_or(0),
            -1000
        );
        assert_eq!(s.spot["CNY"].n_deliveries, 0);
    }
    #[test]
    fn trap_bid_rolls_at_cheap_price() {
        let root = tempfile::tempdir().unwrap();
        let params = PARAMS.replace("trap = false", "trap = true\ntrap_offset = 0.001");
        let c = config(root.path(), &params, DAYS);
        let mut s = state(root.path(), c);
        let mut p = SwapCarry::new(&s.config).unwrap();
        // Thursday: +1000 due before decide; trap enabled
        let d: NaiveDate = THU.parse().unwrap();
        s.spot_start_day(d).unwrap();
        p.on_start_day(&mut Ctx { state: &mut s }, d).unwrap();
        s.spot.get_mut("CNY").unwrap().ledger.insert(d, 1000);
        // parity = TOM_mid - TOD_mid = 5.0 -> trap bid at 5 - 0.001,
        // inside the swap book (bid 4 / ask 6)
        let px = Px {
            tom_bid: 105,
            tom_ask: 106,
            swp_bid: 4,
            swp_ask: 6,
            ..RICH
        };
        books(
            &mut s,
            &mut p,
            midnight(THU.parse().unwrap()) + 5 * SECOND,
            1,
            &px,
        );
        assert!(p.trap_id.is_some(), "trap order not placed");
        // a sell-aggression print through our bid fills it (through = maker);
        // the 'B' row consumes book order 7 (the resting bid added above)
        let ts = midnight(THU.parse().unwrap()) + 6 * SECOND;
        complete_packet(
            &mut s,
            &mut p,
            &[
                Event {
                    trade_id: Some(1),
                    trade_price: Some(4 * P),
                    ..ev(ts, 3, 7, 'B', 2, 4, 10)
                },
                Event {
                    trade_id: Some(1),
                    trade_price: Some(4 * P),
                    ..ev(ts, 3, 999, 'S', 2, 4, 10)
                },
            ],
        )
        .unwrap();
        // swap buy fill must have consumed the due CNY -> moved to Friday
        assert_eq!(
            s.spot["CNY"]
                .ledger
                .get(&THU.parse().unwrap())
                .copied()
                .unwrap_or(0),
            0
        );
        assert_eq!(
            s.spot["CNY"]
                .ledger
                .get(&FRI.parse().unwrap())
                .copied()
                .unwrap_or(0),
            1000
        );
    }
}
