use super::strategies::keys;
use super::*;
use arrow_array::{Array, Float64Array, Int64Array};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Once,
    Rolling,
    File,
}
#[derive(Clone, Copy)]
struct LegSpec {
    symbol_idx: usize,
    coef: f64,
    mult: f64,
    lead: bool,
    passive: bool,
    clip: i64,
}
#[derive(Default, Clone)]
struct LegRt {
    mid: Option<i128>,
    sum: i128,
    covered: i64,
    q: f64,
    target: i64,
    off: Option<i64>,
    last_hedge: i64,
    cool: bool,
    cool_recorded: bool,
}
pub struct Basket {
    symbols: Vec<String>,
    legs: Vec<LegSpec>,
    rt: Vec<LegRt>,
    lead: usize,
    mode: Mode,
    log: bool,
    offset: f64,
    size: i64,
    max_unhedged: i64,
    // once
    twap_start: i64,
    entry_time: i64,
    entry_deadline: i64,
    min_edge: f64,
    finish: bool,
    decided: bool,
    // rolling
    window: i64,
    entry_edge: f64,
    exit_edge: f64,
    trade_start: i64,
    trade_end: i64,
    cooldown: i64,
    segs: VecDeque<(i64, i64, f64)>,
    prev_s: Option<(i64, f64)>,
    last_change: i64,
    // file
    signals: VecDeque<(i64, f64)>,
    latency: i64,
    // resolved per day
    day: String,
    start_ts: i64,
    entry_ts: i64,
    deadline_ts: i64,
    trade_start_ts: i64,
    trade_end_ts: i64,
    last_t: i64,
    frozen: bool,
}
fn valid(book: &BookView) -> bool {
    book.phase.is_tradable()
        && book
            .bid
            .zip(book.ask)
            .is_some_and(|(b, a)| b.price < a.price)
}
fn time_param(c: &Config, name: &str, default: &str) -> Result<i64> {
    let value = c
        .params
        .get(name)
        .and_then(|v| v.as_str())
        .unwrap_or(default);
    clock(value).with_context(|| format!("invalid {name}"))
}
fn float_param(c: &Config, name: &str, default: f64) -> Result<f64> {
    c.params
        .get(name)
        .map(|v| {
            v.as_float()
                .or_else(|| v.as_integer().map(|x| x as f64))
                .with_context(|| format!("{name} must be numeric"))
        })
        .unwrap_or(Ok(default))
}
fn round_away(x: f64) -> f64 {
    x.round()
}
impl Basket {
    pub fn new(c: &Config) -> Result<Self> {
        let mode = match c
            .params
            .get("mode")
            .and_then(|v| v.as_str())
            .context("mode parameter required")?
        {
            "once" => Mode::Once,
            "rolling" => Mode::Rolling,
            "file" => Mode::File,
            _ => anyhow::bail!("invalid mode"),
        };
        let mut allowed = vec![
            "mode",
            "transform",
            "offset",
            "size",
            "legs",
            "max_unhedged_ns",
        ];
        match mode {
            Mode::Once => allowed.extend([
                "twap_start",
                "entry_time",
                "entry_deadline",
                "min_edge",
                "finish_with_market",
            ]),
            Mode::Rolling => allowed.extend([
                "window_ns",
                "entry_edge",
                "exit_edge",
                "trade_start",
                "trade_end",
                "cooldown_ns",
            ]),
            Mode::File => allowed.extend(["path", "signal_latency_ns"]),
        }
        keys(c, &allowed)?;
        let log = match c
            .params
            .get("transform")
            .and_then(|v| v.as_str())
            .unwrap_or("linear")
        {
            "linear" => false,
            "log" => true,
            _ => anyhow::bail!("invalid transform"),
        };
        let size = c
            .params
            .get("size")
            .map(|v| v.as_integer().context("size must be an integer"))
            .unwrap_or(Ok(1))?;
        let legs_value = c.params.get("legs").context("legs parameter required")?;
        let legs_array = legs_value.as_array().context("legs must be an array")?;
        ensure!(legs_array.len() >= 2, "at least two legs required");
        let mut symbols = Vec::new();
        let mut legs = Vec::new();
        for table in legs_array {
            let table = table.as_table().context("leg must be a table")?;
            ensure!(
                table.keys().all(
                    |k| ["symbol", "coef", "price_mult", "role", "style", "clip"]
                        .contains(&k.as_str())
                ),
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
            ensure!(
                !symbols.contains(&symbol.to_string()),
                "duplicate leg symbol"
            );
            let coef = table
                .get("coef")
                .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|x| x as f64)))
                .context("leg coef required")?;
            ensure!(coef.is_finite() && coef != 0.0, "invalid leg coef");
            let mult = table
                .get("price_mult")
                .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|x| x as f64)))
                .unwrap_or(1.0);
            ensure!(mult.is_finite() && mult > 0.0, "invalid leg price_mult");
            let lead = match table
                .get("role")
                .and_then(|v| v.as_str())
                .context("leg role required")?
            {
                "lead" => true,
                "hedge" => false,
                _ => anyhow::bail!("invalid leg role"),
            };
            let passive = match table
                .get("style")
                .and_then(|v| v.as_str())
                .context("leg style required")?
            {
                "passive" => true,
                "market" => false,
                _ => anyhow::bail!("invalid leg style"),
            };
            let clip = table
                .get("clip")
                .map(|v| v.as_integer().context("leg clip must be an integer"))
                .unwrap_or(Ok(c.max_order_qty_of(symbol)))?;
            let step = c.qty_step_of(symbol);
            ensure!(
                clip > 0 && clip <= c.max_order_qty_of(symbol) && clip % step == 0,
                "invalid leg clip"
            );
            symbols.push(symbol.to_string());
            legs.push(LegSpec {
                symbol_idx: legs.len(),
                coef,
                mult,
                lead,
                passive,
                clip,
            });
        }
        ensure!(
            legs.iter().filter(|l| l.lead).count() == 1,
            "exactly one lead leg required"
        );
        let lead = legs.iter().position(|l| l.lead).unwrap();
        let lead_symbol = &symbols[lead];
        ensure!(
            size > 0 && size <= c.max_position_of(lead_symbol),
            "invalid size"
        );
        let mut b = Self {
            symbols,
            legs,
            rt: Vec::new(),
            lead,
            mode,
            log,
            offset: float_param(c, "offset", 0.0)?,
            size,
            max_unhedged: c
                .params
                .get("max_unhedged_ns")
                .map(|v| v.as_integer().context("max_unhedged_ns must be an integer"))
                .unwrap_or(Ok(SECOND))?,
            twap_start: time_param(c, "twap_start", "10:00:00")?,
            entry_time: time_param(c, "entry_time", "18:30:00")?,
            entry_deadline: time_param(c, "entry_deadline", "18:45:00")?,
            min_edge: float_param(c, "min_edge", 0.0)?,
            finish: c
                .params
                .get("finish_with_market")
                .map(|v| v.as_bool().context("finish_with_market must be a boolean"))
                .unwrap_or(Ok(true))?,
            decided: false,
            window: c
                .params
                .get("window_ns")
                .map(|v| v.as_integer().context("window_ns must be an integer"))
                .unwrap_or(Ok(0))?,
            entry_edge: float_param(c, "entry_edge", 0.0)?,
            exit_edge: float_param(c, "exit_edge", 0.0)?,
            trade_start: time_param(c, "trade_start", "00:00:00")?,
            trade_end: time_param(c, "trade_end", "23:59:59")?,
            cooldown: c
                .params
                .get("cooldown_ns")
                .map(|v| v.as_integer().context("cooldown_ns must be an integer"))
                .unwrap_or(Ok(0))?,
            segs: VecDeque::new(),
            prev_s: None,
            last_change: i64::MIN,
            signals: VecDeque::new(),
            latency: c
                .params
                .get("signal_latency_ns")
                .map(|v| {
                    v.as_integer()
                        .context("signal_latency_ns must be an integer")
                })
                .unwrap_or(Ok(0))?,
            day: String::new(),
            start_ts: 0,
            entry_ts: 0,
            deadline_ts: 0,
            trade_start_ts: 0,
            trade_end_ts: 0,
            last_t: 0,
            frozen: false,
        };
        b.rt = vec![LegRt::default(); b.legs.len()];
        ensure!(b.offset.is_finite(), "invalid offset");
        ensure!(b.max_unhedged >= 0, "invalid max_unhedged_ns");
        match mode {
            Mode::Once => {
                ensure!(
                    b.twap_start < b.entry_time && b.entry_time <= b.entry_deadline,
                    "invalid times"
                );
                ensure!(
                    b.min_edge.is_finite() && b.min_edge >= 0.0,
                    "invalid min_edge"
                );
            }
            Mode::Rolling => {
                ensure!(
                    b.window > 0
                        && b.entry_edge.is_finite()
                        && b.entry_edge > 0.0
                        && b.exit_edge.is_finite()
                        && b.exit_edge >= 0.0
                        && b.exit_edge < b.entry_edge
                        && b.cooldown >= 0
                        && b.trade_start < b.trade_end,
                    "invalid rolling params"
                );
            }
            Mode::File => {
                ensure!(b.latency >= 0, "invalid signal_latency_ns");
                let path = c
                    .params
                    .get("path")
                    .and_then(|v| v.as_str())
                    .context("path parameter required")?;
                let reader =
                    ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()?;
                let mut last = None;
                for batch in reader {
                    let batch = batch?;
                    let times = batch
                        .column_by_name("known_at_ns")
                        .and_then(|a| a.as_any().downcast_ref::<Int64Array>())
                        .context("known_at_ns must be Int64")?;
                    let targets = batch
                        .column_by_name("target")
                        .and_then(|a| a.as_any().downcast_ref::<Float64Array>())
                        .context("target must be Float64")?;
                    for i in 0..batch.num_rows() {
                        ensure!(!times.is_null(i) && !targets.is_null(i), "null signal row");
                        let ts = times.value(i);
                        let target = targets.value(i);
                        ensure!(last.is_none_or(|t| t < ts), "signal rows not increasing");
                        ensure!(target.is_finite(), "nonfinite signal target");
                        last = Some(ts);
                        let ready = ts
                            .checked_add(b.latency)
                            .context("signal timestamp overflow")?;
                        b.signals.push_back((ready, target.clamp(-1.0, 1.0)));
                    }
                }
            }
        }
        Ok(b)
    }
    fn leg_mid(&self, i: usize) -> Option<f64> {
        self.rt[i]
            .mid
            .map(|m| m as f64 / (2.0 * PRICE_SCALE as f64))
    }
    fn spread_from(&self, mids: &[Option<f64>]) -> Option<f64> {
        let mut s = self.offset;
        for (i, leg) in self.legs.iter().enumerate() {
            let p = mids[i]? * leg.mult;
            if p <= 0.0 {
                return None;
            }
            s += leg.coef * if self.log { p.ln() } else { p };
        }
        Some(s)
    }
    fn rates_ok(&self, ctx: &Ctx<'_>) -> bool {
        self.legs.iter().all(|leg| {
            let symbol = &self.symbols[leg.symbol_idx];
            ctx.config().currency_of(symbol) == "RUB" || ctx.fx_rate(symbol).is_some()
        })
    }
    fn all_ok(&self, ctx: &Ctx<'_>) -> bool {
        self.rates_ok(ctx)
            && self.legs.iter().all(|leg| {
                ctx.book(&self.symbols[leg.symbol_idx])
                    .is_some_and(|b| valid(&b))
            })
    }
    fn freeze(&mut self, ctx: &Ctx<'_>) -> bool {
        let mut mids = Vec::new();
        for i in 0..self.legs.len() {
            mids.push(self.leg_mid(i));
        }
        for i in 0..self.legs.len() {
            let leg = &self.legs[i];
            let symbol = &self.symbols[leg.symbol_idx];
            let (Some(rate), Some(p)) = (ctx.fx_rate(symbol), mids[i]) else {
                return false;
            };
            let lot = ctx.lot(symbol) as f64;
            self.rt[i].q = if self.log {
                leg.coef / (p * lot * rate)
            } else {
                leg.coef * leg.mult / (lot * rate)
            };
        }
        self.frozen = true;
        true
    }
    fn hedge_targets(&mut self, ctx: &mut Ctx<'_>) {
        if !self.frozen {
            return;
        }
        let q_lead = self.rt[self.lead].q;
        if q_lead == 0.0 {
            return;
        }
        let lead_symbol = self.symbols[self.legs[self.lead].symbol_idx].clone();
        let filled = ctx.position(&lead_symbol) as f64 / q_lead;
        for i in 0..self.legs.len() {
            if self.legs[i].lead {
                continue;
            }
            let symbol = &self.symbols[self.legs[i].symbol_idx];
            let step = ctx.qty_step(symbol) as f64;
            let target = round_away(self.rt[i].q * filled / step) * step;
            let target = target as i64;
            if target != self.rt[i].target {
                self.rt[i].target = target;
                if target != self.rt[i].last_hedge {
                    self.rt[i].last_hedge = target;
                    let _ = ctx.record("hedge_target", symbol, target as f64, "");
                }
            }
        }
    }
    fn record_decision(&self, ctx: &mut Ctx<'_>, s: f64, edge: f64, avg: Option<f64>, text: &str) {
        let now = ctx.now();
        let rec = |ctx: &mut Ctx<'_>, key: &str, value: f64| {
            let _ = ctx.record("decision", key, value, text);
        };
        let _ = now;
        rec(ctx, "S", s);
        rec(ctx, "edge", edge);
        if let Some(avg) = avg {
            rec(ctx, "avg", avg);
        }
        rec(ctx, "L", self.rt[self.lead].target as f64);
        for i in 0..self.legs.len() {
            let symbol = self.symbols[self.legs[i].symbol_idx].clone();
            if let Some(mid) = self.leg_mid(i) {
                rec(ctx, &format!("mid:{symbol}"), mid);
            }
            if self.mode == Mode::Once
                && let Some(twap) = (self.rt[i].covered > 0).then(|| {
                    self.rt[i].sum as f64 / self.rt[i].covered as f64 / (2.0 * PRICE_SCALE as f64)
                })
            {
                rec(ctx, &format!("twap:{symbol}"), twap);
            }
            if self.frozen {
                rec(ctx, &format!("q:{symbol}"), self.rt[i].q);
            }
        }
        let mut currencies = BTreeSet::new();
        for leg in &self.legs {
            let symbol = &self.symbols[leg.symbol_idx];
            let currency = ctx.config().currency_of(symbol).to_string();
            if currency != "RUB"
                && currencies.insert(currency.clone())
                && let Some(rate) = ctx.fx_rate(symbol)
            {
                rec(ctx, &format!("rate:{currency}"), rate);
            }
        }
    }
    fn integrate(&mut self, now: i64) {
        let from = self.last_t.max(self.start_ts);
        let to = now.min(self.entry_ts);
        if to > from {
            for rt in &mut self.rt {
                if let Some(mid) = rt.mid {
                    rt.sum += mid * i128::from(to - from);
                    rt.covered += to - from;
                }
            }
        }
        self.last_t = self.last_t.max(now);
    }
    fn decide(&mut self, ctx: &mut Ctx<'_>) {
        self.decided = true;
        let mut twaps = Vec::new();
        for rt in &self.rt {
            twaps.push(
                (rt.covered > 0)
                    .then(|| rt.sum as f64 / rt.covered as f64 / (2.0 * PRICE_SCALE as f64)),
            );
        }
        let action;
        match self.spread_from(&twaps) {
            Some(s) if s != 0.0 && s.abs() >= self.min_edge => {
                let target =
                    -s.signum() as i64 * self.legs[self.lead].coef.signum() as i64 * self.size;
                action = if s > 0.0 {
                    "short_basket"
                } else {
                    "long_basket"
                };
                self.set_lead(ctx, target, s, s, None, action);
            }
            Some(s) => {
                action = "flat";
                self.record_decision(ctx, s, s, None, action);
            }
            None => {
                action = "no_data";
                let _ = ctx.record("decision", "L", 0.0, action);
            }
        }
        eprintln!("basket decision day={} action={}", self.day, action);
    }
    fn set_lead(
        &mut self,
        ctx: &mut Ctx<'_>,
        target: i64,
        s: f64,
        edge: f64,
        avg: Option<f64>,
        text: &str,
    ) {
        if self.rt[self.lead].target == target {
            return;
        }
        let lead_symbol = self.symbols[self.legs[self.lead].symbol_idx].clone();
        if target != 0
            && ctx.position(&lead_symbol) == 0
            && self.freeze(ctx)
            && let Some(blocked) = self.infeasible(ctx, target)
        {
            let _ = ctx.record(
                "reject",
                &blocked.0,
                blocked.1 as f64,
                "hedge exceeds max_position",
            );
            self.rt[self.lead].target = 0;
            self.last_change = ctx.now();
            self.record_decision(ctx, s, edge, avg, "rejected");
            return;
        }
        self.rt[self.lead].target = target;
        self.last_change = ctx.now();
        self.record_decision(ctx, s, edge, avg, text);
    }
    fn infeasible(&self, ctx: &Ctx<'_>, lead_target: i64) -> Option<(String, i64)> {
        let q_lead = self.rt[self.lead].q;
        if q_lead == 0.0 {
            return None;
        }
        let lead_symbol = &self.symbols[self.legs[self.lead].symbol_idx];
        if lead_target.abs() > ctx.config().max_position_of(lead_symbol) {
            return Some((lead_symbol.clone(), lead_target));
        }
        let filled = lead_target as f64 / q_lead;
        for i in 0..self.legs.len() {
            if self.legs[i].lead {
                continue;
            }
            let symbol = &self.symbols[self.legs[i].symbol_idx];
            let step = ctx.qty_step(symbol) as f64;
            let target = round_away(self.rt[i].q * filled / step) * step;
            if target.abs() > ctx.config().max_position_of(symbol) as f64 {
                return Some((symbol.clone(), target as i64));
            }
        }
        None
    }
    fn try_limit(&mut self, ctx: &mut Ctx<'_>, i: usize, side: Side, price: i64, qty: i64) {
        if self.rt[i].cool {
            return;
        }
        if let Err(e) = ctx.submit_limit(&self.symbols[self.legs[i].symbol_idx], side, price, qty) {
            self.reject(ctx, i, &e.to_string());
        }
    }
    fn try_market(&mut self, ctx: &mut Ctx<'_>, i: usize, side: Side, qty: i64) {
        if self.rt[i].cool {
            return;
        }
        if let Err(e) = ctx.submit_market(&self.symbols[self.legs[i].symbol_idx], side, qty) {
            self.reject(ctx, i, &e.to_string());
        }
    }
    fn reject(&mut self, ctx: &mut Ctx<'_>, i: usize, text: &str) {
        self.rt[i].cool = true;
        if !self.rt[i].cool_recorded {
            self.rt[i].cool_recorded = true;
            let symbol = self.symbols[self.legs[i].symbol_idx].clone();
            let _ = ctx.record("order_reject", &symbol, 0.0, text);
        }
    }
    fn manage_leg(&mut self, ctx: &mut Ctx<'_>, i: usize, now: i64, gate: bool) -> Result<()> {
        let leg = self.legs[i];
        let symbol = self.symbols[leg.symbol_idx].clone();
        let target = self.rt[i].target;
        let need = target - ctx.position(&symbol);
        let book = ctx.book(&symbol);
        let ok = book.as_ref().is_some_and(valid);
        let open = ctx.open_orders();
        let resting: Vec<Order> = open
            .iter()
            .filter(|o| o.symbol == symbol)
            .cloned()
            .collect();
        let forced_market = !leg.passive
            || (self.mode == Mode::Rolling && leg.lead && now >= self.trade_end_ts)
            || (leg.passive
                && !leg.lead
                && need != 0
                && self.rt[i].off.is_some_and(|t| now - t > self.max_unhedged));
        if leg.passive && !leg.lead {
            if need != 0 && self.rt[i].off.is_none() {
                self.rt[i].off = Some(now);
            } else if need == 0 {
                self.rt[i].off = None;
            }
        }
        if !(gate && ok) || need == 0 {
            for o in &resting {
                ctx.cancel(o.id)?;
            }
        } else if leg.passive && !forced_market {
            let side = if need < 0 { Side::Sell } else { Side::Buy };
            let best = book
                .and_then(|b| if side == Side::Sell { b.ask } else { b.bid })
                .map(|q| q.price);
            for o in &resting {
                if o.side != side || o.price != best || o.remaining > need.abs() {
                    ctx.cancel(o.id)?;
                }
            }
            if resting.is_empty()
                && let Some(price) = best
            {
                let qty = need.abs().min(leg.clip);
                self.try_limit(ctx, i, side, price, qty);
            }
        }
        if forced_market && need != 0 && gate && ok {
            // wait for any in-flight order (a market/IOC order pending
            // activation loses the deadline tie to a cancel); only pending
            // limit orders on a passive leg are replaced
            for o in &resting {
                if o.price.is_some() {
                    ctx.cancel(o.id)?;
                }
            }
            if resting.is_empty() {
                let qty = need.signum() * need.abs().min(leg.clip);
                self.try_market(
                    ctx,
                    i,
                    if qty > 0 { Side::Buy } else { Side::Sell },
                    qty.abs(),
                );
            }
        }
        Ok(())
    }
    fn manage(&mut self, ctx: &mut Ctx<'_>, now: i64) -> Result<()> {
        self.hedge_targets(ctx);
        if self.frozen
            && self.rt[self.lead].target == 0
            && ctx.position(&self.symbols[self.legs[self.lead].symbol_idx]) == 0
        {
            self.frozen = false;
            for rt in &mut self.rt {
                rt.target = 0;
            }
            self.hedge_targets(ctx);
        }
        let gate = self.all_ok(ctx);
        for i in 0..self.legs.len() {
            let leg_gate = if self.legs[i].lead { gate } else { true };
            if self.mode == Mode::Once && self.legs[i].lead {
                self.manage_lead_once(ctx, i, now, leg_gate)?;
            } else {
                self.manage_leg(ctx, i, now, leg_gate)?;
            }
        }
        Ok(())
    }
    fn manage_lead_once(
        &mut self,
        ctx: &mut Ctx<'_>,
        i: usize,
        now: i64,
        gate: bool,
    ) -> Result<()> {
        let leg = self.legs[i];
        let symbol = self.symbols[leg.symbol_idx].clone();
        let target = self.rt[i].target;
        let need = target - ctx.position(&symbol);
        let ok = ctx.book(&symbol).is_some_and(|b| valid(&b));
        let open = ctx.open_orders();
        let resting: Vec<Order> = open
            .iter()
            .filter(|o| o.symbol == symbol)
            .cloned()
            .collect();
        if now >= self.deadline_ts {
            for o in &resting {
                ctx.cancel(o.id)?;
            }
            if resting.is_empty() && need != 0 && gate && ok && (self.finish || !leg.passive) {
                let qty = need.signum() * need.abs().min(leg.clip);
                self.try_market(
                    ctx,
                    i,
                    if qty > 0 { Side::Buy } else { Side::Sell },
                    qty.abs(),
                );
            }
            return Ok(());
        }
        self.manage_leg(ctx, i, now, gate)
    }
    fn tick_rolling(&mut self, ctx: &mut Ctx<'_>, now: i64, timer: bool) -> Result<()> {
        let mut mids = Vec::new();
        for i in 0..self.legs.len() {
            mids.push(self.leg_mid(i));
        }
        let s = self.spread_from(&mids);
        if let Some(s) = s {
            if let Some((prev_t, prev_s)) = self.prev_s
                && now > prev_t
            {
                self.segs.push_back((prev_t, now, prev_s));
            }
            self.prev_s = Some((now, s));
        }
        let horizon = now - self.window;
        while let Some(&(_, b, _)) = self.segs.front() {
            if b <= horizon {
                self.segs.pop_front();
            } else {
                break;
            }
        }
        if let Some(front) = self.segs.front_mut()
            && front.0 < horizon
        {
            front.0 = horizon;
        }
        let covered: i64 = self.segs.iter().map(|(a, b, _)| b - a).sum();
        let dev = if covered >= self.window
            && let Some(s) = s
        {
            let sum: f64 = self.segs.iter().map(|(a, b, v)| v * (b - a) as f64).sum();
            let avg = sum / covered as f64;
            Some((s, s - avg, avg))
        } else {
            s.map(|s| (s, f64::NAN, f64::NAN))
        };
        if let Some((s, dev, avg)) = dev {
            if timer {
                let _ = ctx.record("tick", "dev", dev, "rolling");
            }
            let lead_symbol = self.symbols[self.legs[self.lead].symbol_idx].clone();
            let position = ctx.position(&lead_symbol);
            let target = self.rt[self.lead].target;
            let in_window = now >= self.trade_start_ts && now < self.trade_end_ts;
            let cooled = now >= self.last_change.saturating_add(self.cooldown);
            let basket_sign = (target as f64 * self.legs[self.lead].coef).signum();
            if now >= self.trade_end_ts && target != 0 {
                self.set_lead(ctx, 0, s, dev, Some(avg), "trade_end");
            } else if target != 0
                && dev.is_finite()
                && (dev.abs() <= self.exit_edge || dev.signum() == basket_sign)
            {
                self.set_lead(ctx, 0, s, dev, Some(avg), "exit");
            } else if position == 0
                && target == 0
                && in_window
                && cooled
                && dev.is_finite()
                && dev.abs() >= self.entry_edge
            {
                let direction = -dev.signum();
                let lead_sign = self.legs[self.lead].coef.signum();
                self.set_lead(
                    ctx,
                    (direction * lead_sign * self.size as f64) as i64,
                    s,
                    dev,
                    Some(avg),
                    if direction < 0.0 {
                        "short_basket"
                    } else {
                        "long_basket"
                    },
                );
            }
        }
        self.manage(ctx, now)
    }
    fn tick_file(&mut self, ctx: &mut Ctx<'_>, now: i64) -> Result<()> {
        while self.signals.front().is_some_and(|(ts, _)| *ts <= now) {
            let (_, target) = self.signals.pop_front().unwrap();
            let lead_sign = self.legs[self.lead].coef.signum();
            let l = round_away(target * self.size as f64) as i64 * lead_sign as i64;
            self.set_lead(ctx, l, 0.0, target, None, "file");
        }
        self.manage(ctx, now)
    }
    fn refresh_mids(&mut self, ctx: &Ctx<'_>) {
        for leg in &self.legs {
            let symbol = &self.symbols[leg.symbol_idx];
            if let Some((bid, ask)) = ctx.book(symbol).and_then(|b| b.bid.zip(b.ask))
                && bid.price < ask.price
            {
                self.rt[leg.symbol_idx].mid = Some(i128::from(bid.price) + i128::from(ask.price));
            }
        }
    }
    fn tick(&mut self, ctx: &mut Ctx<'_>, timer: bool) -> Result<()> {
        let now = ctx.now();
        if self.mode == Mode::Once {
            self.integrate(now);
        }
        // books are complete for the whole packet: refresh every leg so
        // decisions never see a half-updated spread
        self.refresh_mids(ctx);
        match self.mode {
            Mode::Once => {
                if !self.decided {
                    if now < self.entry_ts {
                        return Ok(());
                    }
                    self.decide(ctx);
                }
                if self.rt[self.lead].target != 0 {
                    self.manage(ctx, now)?;
                }
            }
            Mode::Rolling => self.tick_rolling(ctx, now, timer)?,
            Mode::File => self.tick_file(ctx, now)?,
        }
        Ok(())
    }
}
impl Strategy for Basket {
    fn on_start_day(&mut self, _ctx: &mut Ctx<'_>, day: NaiveDate) -> Result<()> {
        let base = midnight(day);
        self.day = day.to_string();
        self.start_ts = base + self.twap_start;
        self.entry_ts = base + self.entry_time;
        self.deadline_ts = base + self.entry_deadline;
        self.trade_start_ts = base + self.trade_start;
        self.trade_end_ts = base + self.trade_end;
        for rt in &mut self.rt {
            rt.mid = None;
            rt.sum = 0;
            rt.covered = 0;
            rt.off = None;
        }
        self.last_t = 0;
        self.decided = false;
        self.segs.clear();
        self.prev_s = None;
        Ok(())
    }
    fn on_packet(&mut self, ctx: &mut Ctx<'_>, _symbol: &str, _book: &BookView) -> Result<()> {
        self.tick(ctx, false)
    }
    fn on_fill(&mut self, ctx: &mut Ctx<'_>, _fill: &Fill) -> Result<()> {
        self.tick(ctx, false)
    }
    fn on_timer(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        for rt in &mut self.rt {
            rt.cool = false;
            rt.cool_recorded = false;
        }
        self.tick(ctx, true)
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
    const ONCE: &str = r#"
mode = "once"
twap_start = "00:00:10"
entry_time = "00:00:20"
entry_deadline = "00:00:30"
size = 2
[[legs]]
symbol = "F"
coef = 1.0
role = "lead"
style = "passive"
[[legs]]
symbol = "S"
coef = -1.0
role = "hedge"
style = "market"
"#;
    fn config(params: &str) -> Config {
        let p: toml::Table = toml::from_str(params).unwrap();
        Config {
            symbols: vec!["F".into(), "S".into()],
            strategy: "basket".into(),
            max_order_qty: 1000,
            max_position: 100_000,
            fallback_continuous: [("stock".into(), vec!["00:00:00-23:59:59.999999999".into()])]
                .into(),
            params: p.into_iter().collect(),
            ..Config::default()
        }
    }
    fn state(root: &Path, c: Config, symbols: &[&str]) -> State {
        let mut s = State::new(Arc::new(c), root).unwrap();
        for name in symbols {
            s.markets.insert(
                (*name).into(),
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
    fn begin(s: &mut State, b: &mut Basket) -> i64 {
        let base = midnight(day());
        b.on_start_day(&mut Ctx { state: s }, day()).unwrap();
        base
    }
    fn timer(s: &mut State, b: &mut Basket, ts: i64) {
        s.now = ts;
        b.on_timer(&mut Ctx { state: s }).unwrap();
    }
    fn packet(s: &mut State, b: &mut Basket, events: &[Event]) {
        complete_packet(s, b, events).unwrap();
    }

    #[test]
    fn once_twap_decision_and_deadline() {
        let root = tempfile::tempdir().unwrap();
        let mut c = config(ONCE);
        c.lot_sizes.insert("F".into(), 100);
        let mut b = Basket::new(&c).unwrap();
        let mut s = state(root.path(), c, &["F", "S"]);
        let base = begin(&mut s, &mut b);
        packet(
            &mut s,
            &mut b,
            &[
                ev(base, 0, 1, 'B', 1, 100, 10),
                ev(base, 0, 2, 'S', 1, 102, 10),
                ev(base, 1, 3, 'B', 1, 50, 10),
            ],
        );
        // crossed book keeps the previous valid mid on F
        packet(
            &mut s,
            &mut b,
            &[ev(base + 5 * SECOND, 0, 5, 'B', 1, 103, 1)],
        );
        assert_eq!(b.rt[0].mid, Some(202 * P as i128));
        assert!(b.rt[1].mid.is_none());
        packet(
            &mut s,
            &mut b,
            &[
                ev(base + 15 * SECOND, 0, 5, 'B', 0, 103, 1),
                ev(base + 15 * SECOND, 1, 3, 'B', 0, 50, 10),
                ev(base + 15 * SECOND, 1, 6, 'B', 1, 40, 5),
                ev(base + 15 * SECOND, 1, 7, 'S', 1, 42, 5),
            ],
        );
        timer(&mut s, &mut b, base + 20 * SECOND);
        assert!(b.decided);
        assert_eq!(b.rt[0].covered, 10 * SECOND);
        assert_eq!(b.rt[0].sum, 202 * P as i128 * 10 * SECOND as i128);
        assert_eq!(b.rt[1].covered, 5 * SECOND);
        // S = 101 - 41 = 60 > 0 -> short basket: lead target = -size
        assert_eq!(b.rt[b.lead].target, -2);
        assert!(b.frozen);
        assert_eq!(b.rt[0].q, 0.01);
        assert_eq!(b.rt[1].q, -1.0);
        // passive sell on F at best ask 102, qty = size
        let id = *s.orders.keys().next().unwrap();
        {
            let order = &s.orders[&id];
            assert_eq!(
                (order.symbol.as_str(), order.side, order.price, order.qty),
                ("F", Side::Sell, Some(102 * P), 2)
            );
        }
        // unchanged best ask keeps the resting order
        timer(&mut s, &mut b, base + 21 * SECOND);
        assert_eq!(s.orders.len(), 1);
        assert!(s.orders[&id].cancel_at.is_none());
        // ask moves -> requote
        packet(
            &mut s,
            &mut b,
            &[
                ev(base + 21 * SECOND, 0, 2, 'S', 0, 102, 10),
                ev(base + 21 * SECOND, 0, 6, 'S', 1, 103, 10),
            ],
        );
        assert!(s.orders[&id].cancel_at.is_some());
        // passive filled -> hedge target = -1 * (-2 / 0.01) = +200
        s.assets.get_mut("F").unwrap().position = -2;
        timer(&mut s, &mut b, base + 22 * SECOND);
        let hedge_id = s.orders.values().find(|o| o.symbol == "S").unwrap().id;
        assert_eq!(
            (s.orders[&hedge_id].side, s.orders[&hedge_id].qty),
            (Side::Buy, 200)
        );
        // partial IOC hedge of 10 -> retry remainder
        s.orders.remove(&hedge_id);
        s.assets.get_mut("S").unwrap().position = 10;
        timer(&mut s, &mut b, base + 24 * SECOND);
        let retry = s.orders.values().find(|o| o.symbol == "S").unwrap();
        assert_eq!((retry.side, retry.qty), (Side::Buy, 190));
        // deadline: cancel waits for effectiveness, then market finish retries
        s.orders.clear();
        s.assets.get_mut("S").unwrap().position = 200;
        s.orders.insert(
            99,
            Order {
                id: 99,
                symbol: "F".into(),
                side: Side::Sell,
                price: Some(103 * P),
                qty: 1,
                remaining: 1,
                submitted: 0,
                ready: 0,
                active: true,
                ioc: false,
                queue_position: 1.0,
                cancel_at: None,
                moves: vec![],
                ahead: vec![],
            },
        );
        s.assets.get_mut("F").unwrap().position = -1;
        timer(&mut s, &mut b, base + 30 * SECOND);
        assert!(s.orders[&99].cancel_at.is_some());
        assert!(
            !s.orders
                .values()
                .any(|o| o.symbol == "F" && o.price.is_none())
        );
        s.orders.remove(&99);
        timer(&mut s, &mut b, base + 31 * SECOND);
        let finish = s
            .orders
            .values()
            .find(|o| o.symbol == "F" && o.price.is_none())
            .unwrap()
            .clone();
        assert_eq!((finish.side, finish.qty), (Side::Sell, 1));
        s.orders.remove(&finish.id);
        timer(&mut s, &mut b, base + 32 * SECOND);
        let retry = s
            .orders
            .values()
            .find(|o| o.symbol == "F" && o.price.is_none())
            .unwrap()
            .clone();
        assert_eq!((retry.side, retry.qty), (Side::Sell, 1));
        s.assets.get_mut("F").unwrap().position = -2;
        s.orders.remove(&retry.id);
        timer(&mut s, &mut b, base + 33 * SECOND);
        assert!(s.orders.values().all(|o| o.symbol == "S"));
    }

    #[test]
    fn once_below_edge_stays_flat_and_buy_side() {
        let root = tempfile::tempdir().unwrap();
        let params = ONCE.replace("size = 2", "size = 2\nmin_edge = 200.0");
        let mut c = config(&params);
        c.lot_sizes.insert("F".into(), 100);
        let mut b = Basket::new(&c).unwrap();
        let mut s = state(root.path(), c, &["F", "S"]);
        let base = begin(&mut s, &mut b);
        packet(
            &mut s,
            &mut b,
            &[
                ev(base, 0, 1, 'B', 1, 100, 10),
                ev(base, 0, 2, 'S', 1, 102, 10),
                ev(base, 1, 3, 'B', 1, 50, 10),
                ev(base, 1, 4, 'S', 1, 51, 10),
            ],
        );
        timer(&mut s, &mut b, base + 20 * SECOND);
        assert_eq!(b.rt[b.lead].target, 0);
        assert!(s.orders.is_empty());
        // S < 0: long basket -> buy lead at best bid
        let mut c = config(ONCE);
        c.lot_sizes.insert("F".into(), 100);
        let mut b = Basket::new(&c).unwrap();
        let mut s = state(root.path(), c, &["F", "S"]);
        let base = begin(&mut s, &mut b);
        packet(
            &mut s,
            &mut b,
            &[
                ev(base, 0, 1, 'B', 1, 50, 10),
                ev(base, 0, 2, 'S', 1, 51, 10),
                ev(base, 1, 3, 'B', 1, 100, 10),
                ev(base, 1, 4, 'S', 1, 102, 10),
            ],
        );
        timer(&mut s, &mut b, base + 20 * SECOND);
        assert_eq!(b.rt[b.lead].target, 2);
        assert!(
            s.orders
                .values()
                .any(|o| o.side == Side::Buy && o.price == Some(50 * P) && o.symbol == "F")
        );
    }

    const ROLLING: &str = r#"
mode = "rolling"
window_ns = 10000000000
entry_edge = 0.5
exit_edge = 0.1
trade_start = "00:00:00"
trade_end = "00:00:40"
size = 2
[[legs]]
symbol = "F"
coef = 1.0
role = "lead"
style = "market"
[[legs]]
symbol = "S"
coef = -1.0
role = "hedge"
style = "market"
"#;
    #[test]
    fn rolling_entry_exit_and_trade_end() {
        let root = tempfile::tempdir().unwrap();
        let c = config(ROLLING);
        let mut b = Basket::new(&c).unwrap();
        let mut s = state(root.path(), c, &["F", "S"]);
        let base = begin(&mut s, &mut b);
        packet(
            &mut s,
            &mut b,
            &[
                ev(base, 0, 1, 'B', 1, 100, 10),
                ev(base, 0, 2, 'S', 1, 101, 10),
                ev(base, 1, 3, 'B', 1, 100, 10),
                ev(base, 1, 4, 'S', 1, 101, 10),
            ],
        );
        for t in [5, 10] {
            timer(&mut s, &mut b, base + t * SECOND);
        }
        assert_eq!(b.rt[b.lead].target, 0);
        // mid_F jumps to 102.5 at t=15 -> S_now = 2, dev = 2 > entry -> short
        packet(
            &mut s,
            &mut b,
            &[
                ev(base + 15 * SECOND, 0, 2, 'B', 0, 100, 10),
                ev(base + 15 * SECOND, 0, 5, 'B', 1, 102, 10),
                ev(base + 15 * SECOND, 0, 6, 'S', 1, 103, 10),
            ],
        );
        assert_eq!(b.rt[b.lead].target, -2);
        assert!(b.frozen);
        let lead_order = s.orders.values().find(|o| o.symbol == "F").unwrap().clone();
        assert_eq!(
            (lead_order.side, lead_order.qty, lead_order.price),
            (Side::Sell, 2, None)
        );
        // fill the lead sell: B = -2 -> hedge target +2 on S
        s.orders.clear();
        s.assets.get_mut("F").unwrap().position = -2;
        timer(&mut s, &mut b, base + 16 * SECOND);
        let hedge = s.orders.values().find(|o| o.symbol == "S").unwrap();
        assert_eq!((hedge.side, hedge.qty), (Side::Buy, 2));
        // mid_F reverts at t=20 -> S_now=0, avg=1, dev=-1 flips sign -> exit
        packet(
            &mut s,
            &mut b,
            &[
                ev(base + 20 * SECOND, 0, 5, 'B', 0, 102, 10),
                ev(base + 20 * SECOND, 0, 6, 'S', 0, 103, 10),
                ev(base + 20 * SECOND, 0, 7, 'B', 1, 100, 10),
                ev(base + 20 * SECOND, 0, 8, 'S', 1, 101, 10),
            ],
        );
        assert_eq!(b.rt[b.lead].target, 0);
        // no entries at/after trade_end even with a large deviation
        s.orders.clear();
        s.assets.get_mut("F").unwrap().position = 0;
        s.assets.get_mut("S").unwrap().position = 0;
        b.frozen = false;
        for rt in &mut b.rt {
            rt.target = 0;
        }
        packet(
            &mut s,
            &mut b,
            &[
                ev(base + 45 * SECOND, 0, 7, 'B', 0, 100, 10),
                ev(base + 45 * SECOND, 0, 9, 'B', 1, 200, 10),
                ev(base + 45 * SECOND, 0, 10, 'S', 1, 201, 10),
            ],
        );
        assert_eq!(b.rt[b.lead].target, 0);
        assert!(s.orders.values().all(|o| o.symbol == "S"));
    }

    #[test]
    fn file_mode_latency_and_targets() {
        use arrow_array::{ArrayRef, Int64Array, RecordBatch};
        use arrow_schema::{Field, Schema};
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("sig.parquet");
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![10, 20])),
            Arc::new(Float64Array::from(vec![0.5, -2.0])),
        ];
        let schema = Arc::new(Schema::new(
            arrays
                .iter()
                .zip(["known_at_ns", "target"])
                .map(|(a, n)| Field::new(n, a.data_type().clone(), false))
                .collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(File::create(&path).unwrap(), schema, None)
                .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let params = format!(
            "mode = \"file\"\npath = \"{}\"\nsignal_latency_ns = 5\nsize = 4\n\
            [[legs]]\nsymbol = \"F\"\ncoef = 1.0\nrole = \"lead\"\nstyle = \"market\"\n\
            [[legs]]\nsymbol = \"S\"\ncoef = -1.0\nrole = \"hedge\"\nstyle = \"market\"\n",
            path.to_string_lossy().replace('\\', "/")
        );
        let c = config(&params);
        let mut b = Basket::new(&c).unwrap();
        assert_eq!(b.signals.len(), 2);
        assert_eq!(b.signals[0], (15, 0.5));
        assert_eq!(b.signals[1], (25, -1.0));
        let mut s = state(root.path(), c, &["F", "S"]);
        timer(&mut s, &mut b, 14);
        assert_eq!(b.rt[b.lead].target, 0);
        timer(&mut s, &mut b, 15);
        assert_eq!(b.rt[b.lead].target, 2);
        timer(&mut s, &mut b, 25);
        assert_eq!(b.rt[b.lead].target, -4);
    }

    #[test]
    fn linear_and_log_hedge_vectors() {
        let root = tempfile::tempdir().unwrap();
        let params = "mode = \"once\"\nsize = 10\n\
            [[legs]]\nsymbol = \"F\"\ncoef = 1.0\nrole = \"lead\"\nstyle = \"passive\"\n\
            [[legs]]\nsymbol = \"S\"\ncoef = -1.0\nrole = \"hedge\"\nstyle = \"market\"\n";
        let mut c = config(params);
        c.lot_sizes.insert("F".into(), 1000);
        c.symbol_qty_step.insert("S".into(), 1000);
        c.max_order_qty = 100_000;
        let mut b = Basket::new(&c).unwrap();
        let mut s = state(root.path(), c, &["F", "S"]);
        let base = begin(&mut s, &mut b);
        packet(
            &mut s,
            &mut b,
            &[
                ev(base, 0, 1, 'B', 1, 100, 10),
                ev(base, 0, 2, 'S', 1, 102, 10),
                ev(base, 1, 3, 'B', 1, 40, 10),
                ev(base, 1, 4, 'S', 1, 42, 10),
            ],
        );
        assert!(b.freeze(&Ctx { state: &mut s }));
        assert_eq!(b.rt[0].q, 0.001);
        assert_eq!(b.rt[1].q, -1.0);
        s.assets.get_mut("F").unwrap().position = -10;
        b.hedge_targets(&mut Ctx { state: &mut s });
        assert_eq!(b.rt[1].target, 10_000);
    }

    #[test]
    fn log_three_leg_gold_vector() {
        let root = tempfile::tempdir().unwrap();
        let params = "mode = \"once\"\ntransform = \"log\"\nsize = 100\n\
            [[legs]]\nsymbol = \"G\"\ncoef = 1.0\nrole = \"lead\"\nstyle = \"passive\"\n\
            [[legs]]\nsymbol = \"U\"\ncoef = -1.0\nrole = \"hedge\"\nstyle = \"market\"\n\
            [[legs]]\nsymbol = \"X\"\ncoef = -1.0\nprice_mult = 0.001\nrole = \"hedge\"\nstyle = \"market\"\n";
        let p: toml::Table = toml::from_str(params).unwrap();
        let mut c = Config {
            symbols: vec!["G".into(), "U".into(), "X".into()],
            strategy: "basket".into(),
            market: "futures".into(),
            max_order_qty: 100_000,
            max_position: 1_000_000,
            fallback_continuous: [("futures".into(), vec!["00:00:00-23:59:59.999999999".into()])]
                .into(),
            params: p.into_iter().collect(),
            symbol_currency: [("U".into(), "USD".into())].into(),
            fx_rates: [(
                "USD".into(),
                FxRate {
                    symbol: None,
                    mult: 1.0,
                    constant: Some(90.0),
                },
            )]
            .into(),
            symbol_qty_step: [("U".into(), 2)].into(),
            symbol_markets: [("G".into(), "fx".into())].into(),
            ..Config::default()
        };
        c.fallback_continuous
            .insert("fx".into(), vec!["00:00:00-23:59:59.999999999".into()]);
        let mut b = Basket::new(&c).unwrap();
        let mut s = state(root.path(), c, &["G", "U", "X"]);
        let _ = begin(&mut s, &mut b);
        complete_packet(
            &mut s,
            &mut b,
            &[
                ev(0, 0, 10, 'B', 1, 1999, 5),
                ev(0, 0, 11, 'S', 1, 2001, 5),
                ev(0, 1, 12, 'B', 1, 2399, 5),
                ev(0, 1, 13, 'S', 1, 2401, 5),
                ev(0, 2, 14, 'B', 1, 89_999, 5),
                ev(0, 2, 15, 'S', 1, 90_001, 5),
            ],
        )
        .unwrap();
        assert!(b.freeze(&Ctx { state: &mut s }));
        // log vector ignores price_mult: q_i = coef_i/(p_i*lot_i*rate_i)
        assert!((b.rt[0].q - 1.0 / 2000.0).abs() < 1e-12);
        assert!((b.rt[1].q - (-1.0 / (2400.0 * 90.0))).abs() < 1e-12);
        assert!((b.rt[2].q - (-1.0 / 90_000.0)).abs() < 1e-12);
        // lead +200 lots -> B = 400_000 basket units
        s.assets.get_mut("G").unwrap().position = 200;
        b.hedge_targets(&mut Ctx { state: &mut s });
        // U target = -400000/(2400*90) = -1.85 -> round to step 2 -> -2
        assert_eq!(b.rt[1].target, -2);
        // X target = -400000/90000 = -4.44 -> -4
        assert_eq!(b.rt[2].target, -4);
    }

    #[test]
    fn rolling_uses_complete_packet_mids() {
        let root = tempfile::tempdir().unwrap();
        let c = config(&ROLLING.replace("entry_edge = 0.5", "entry_edge = 2.0"));
        let mut b = Basket::new(&c).unwrap();
        let mut s = state(root.path(), c, &["F", "S"]);
        let base = begin(&mut s, &mut b);
        packet(
            &mut s,
            &mut b,
            &[
                ev(base, 0, 1, 'B', 1, 100, 10),
                ev(base, 0, 2, 'S', 1, 101, 10),
                ev(base, 1, 3, 'B', 1, 100, 10),
                ev(base, 1, 4, 'S', 1, 101, 10),
            ],
        );
        for t in [5, 10] {
            timer(&mut s, &mut b, base + t * SECOND);
        }
        // one packet moves both legs: half-updated S = 103.5-100.5 = 3 > edge,
        // complete S = 103.5-102.5 = 1 < edge -> no entry
        packet(
            &mut s,
            &mut b,
            &[
                ev(base + 15 * SECOND, 0, 1, 'B', 0, 100, 10),
                ev(base + 15 * SECOND, 0, 2, 'S', 0, 101, 10),
                ev(base + 15 * SECOND, 0, 5, 'B', 1, 103, 10),
                ev(base + 15 * SECOND, 0, 6, 'S', 1, 104, 10),
                ev(base + 15 * SECOND, 1, 3, 'B', 0, 100, 10),
                ev(base + 15 * SECOND, 1, 4, 'S', 0, 101, 10),
                ev(base + 15 * SECOND, 1, 7, 'B', 1, 102, 10),
                ev(base + 15 * SECOND, 1, 8, 'S', 1, 103, 10),
            ],
        );
        assert_eq!(b.rt[b.lead].target, 0);
        // when only F moves, complete S = 110.5-102.5 = 8 -> entry
        packet(
            &mut s,
            &mut b,
            &[
                ev(base + 20 * SECOND, 0, 5, 'B', 0, 103, 10),
                ev(base + 20 * SECOND, 0, 6, 'S', 0, 104, 10),
                ev(base + 20 * SECOND, 0, 9, 'B', 1, 110, 10),
                ev(base + 20 * SECOND, 0, 10, 'S', 1, 111, 10),
            ],
        );
        assert_eq!(b.rt[b.lead].target, -2);
    }

    #[test]
    fn parameter_validation() {
        let two_leads = ONCE.replace("role = \"hedge\"", "role = \"lead\"");
        let dup_symbol = ONCE.replace("symbol = \"S\"", "symbol = \"F\"");
        let bad = [
            ONCE.replace("size = 2", "size = 2\nbogus = 1"),
            ONCE.replace("coef = 1.0", "coef = 1.0\nunknown = 1"),
            ONCE.replace("coef = 1.0", "coef = 0.0"),
            two_leads,
            ONCE.replace("role = \"lead\"", "role = \"boss\""),
            dup_symbol,
            ONCE.replace(
                "entry_deadline = \"00:00:30\"",
                "entry_deadline = \"00:00:19\"",
            ),
            ONCE.replace("size = 2", "size = 200000"),
            ROLLING.replace("exit_edge = 0.1", "exit_edge = 0.9"),
            ROLLING.replace("entry_edge = 0.5", "entry_edge = -0.5"),
            ONCE.replace("mode = \"once\"", "mode = \"once\"\ntransform = \"bogus\""),
        ];
        for params in bad {
            assert!(
                Basket::new(&config(&params)).is_err(),
                "params accepted: {params}"
            );
        }
    }
}
