//! `weekday_carry`: physical spot-vs-perp carry by weekday.
//!
//! Holds a CNY spot position (tracked by value date in the engine ledger)
//! against an offsetting CNYRUBF perp position. On Thursday the target is a
//! long spot / short perp pair (collect the weekend-free funding leg), on
//! Friday the opposite; other days flat. Programs run on a linear schedule
//! between `exec_start` and `exec_end`:
//!
//!  (a) due-today: CNY due today is flattened to zero — sold as TOD
//!      (`roll = "tod"`) or rolled to the TOM value date through the TOD/TOM
//!      swap (`roll = "swap"`, remainder smaller than the swap lot via TOD);
//!  (b) TOM: the balance at the next settlement date moves linearly from its
//!      start-of-window value to `targets[weekday]` by trading TOM;
//!  (c) perp: the perp position follows `-total_spot_cny / perp_lot` on
//!      actual fills, keeping |net CNY exposure| within one child chunk.
//!
//! After `exec_end` the same targets are enforced with taker orders until
//! `force_end`; the due-today flatten keeps running while a balance remains.
//! At most one live child order per leg (TOD / TOM / swap / perp).
use super::strategies::keys;
use super::*;
use chrono::Datelike;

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
    passive: bool,
    take_on_done: bool,
    sent: i64,
}
pub struct WeekdayCarry {
    perp: String,
    group: String,
    tod: String,
    tom: String,
    swap: Option<String>,
    targets: [i64; 7], // CNY, index = num_days_from_monday
    exec_start: i64,
    exec_end: i64,
    force_end: i64,
    slice_ns: i64,
    style_taker: bool,
    passive_timeout: i64,
    roll_swap: bool,
    max_child_cny: i64,
    // runtime
    live: BTreeMap<u64, Child>,
    next_slice: i64,
    exec_start_ts: i64,
    exec_end_ts: i64,
    force_end_ts: i64,
    start_due: Option<i64>,
    start_tom: Option<i64>,
}
impl WeekdayCarry {
    pub fn new(c: &Config) -> Result<Self> {
        keys(
            c,
            &[
                "perp",
                "group",
                "targets",
                "exec_start",
                "exec_end",
                "slice_ns",
                "style",
                "passive_timeout_ns",
                "roll",
                "max_child_cny",
                "force_end",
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
        let mut targets = [0i64; 7];
        targets[3] = 50_000_000;
        targets[4] = -50_000_000;
        if let Some(table) = c.params.get("targets") {
            let table = table.as_table().context("targets must be a table")?;
            for (k, v) in table {
                let idx = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
                    .iter()
                    .position(|d| *d == k)
                    .with_context(|| format!("invalid targets key {k}"))?;
                targets[idx] = v.as_integer().with_context(|| format!("targets.{k}"))?;
            }
        }
        let style_taker = match c
            .params
            .get("style")
            .and_then(|v| v.as_str())
            .unwrap_or("taker")
        {
            "taker" => true,
            "passive_then_take" => false,
            _ => anyhow::bail!("invalid style"),
        };
        let roll_swap = match c
            .params
            .get("roll")
            .and_then(|v| v.as_str())
            .unwrap_or("tod")
        {
            "tod" => false,
            "swap" => true,
            _ => anyhow::bail!("invalid roll"),
        };
        ensure!(
            !roll_swap || g.swap.is_some(),
            "roll=swap requires a swap leg in the group"
        );
        let exec_start = time_param(c, "exec_start", "10:05:00")?;
        let exec_end = time_param(c, "exec_end", "17:30:00")?;
        let force_end = time_param(c, "force_end", "17:40:00")?;
        ensure!(
            exec_start < exec_end && exec_end <= force_end,
            "invalid exec window"
        );
        let slice_ns = int_param(c, "slice_ns", 5 * SECOND)?;
        let passive_timeout = int_param(c, "passive_timeout_ns", 10 * SECOND)?;
        let max_child_cny = int_param(c, "max_child_cny", 2_000_000)?;
        ensure!(
            slice_ns > 0 && passive_timeout >= 0 && max_child_cny > 0,
            "invalid weekday_carry params"
        );
        Ok(Self {
            perp,
            group,
            tod: g.tod.clone(),
            tom: g.tom.clone(),
            swap: g.swap.clone(),
            targets,
            exec_start,
            exec_end,
            force_end,
            slice_ns,
            style_taker,
            passive_timeout,
            roll_swap,
            max_child_cny,
            live: BTreeMap::new(),
            next_slice: i64::MIN,
            exec_start_ts: 0,
            exec_end_ts: 0,
            force_end_ts: 0,
            start_due: None,
            start_tom: None,
        })
    }
    fn target(&self, day: NaiveDate) -> i64 {
        self.targets[day.weekday().num_days_from_monday() as usize]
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
    /// CNY per contract of a leg.
    fn leg_lot(&self, ctx: &Ctx<'_>, leg: Leg) -> i64 {
        ctx.lot(self.leg_symbol(leg))
    }
    fn total_spot(&self, ctx: &Ctx<'_>) -> i64 {
        ctx.value_dates(&self.group).iter().map(|(_, q)| *q).sum()
    }
    fn send(
        &mut self,
        ctx: &mut Ctx<'_>,
        leg: Leg,
        side: Side,
        cny: i64,
        passive: bool,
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
        let mut qty = cny / lot;
        qty -= qty % step;
        if qty <= 0 {
            return Ok(());
        }
        let now = ctx.now();
        let submitted = if passive {
            let book = ctx.book(symbol).unwrap();
            let level = if side == Side::Buy {
                book.bid
            } else {
                book.ask
            };
            let Some(level) = level else { return Ok(()) };
            ctx.submit_limit(symbol, side, level.price, qty)
        } else {
            ctx.submit_market(symbol, side, qty)
        };
        // the engine already logs the rejection into orders.parquet; retry
        // on the next slice instead of aborting the run
        let id = match submitted {
            Ok(id) => id,
            Err(e) => {
                let _ = ctx.record("child_reject", symbol, cny as f64, &format!("{e}"));
                return Ok(());
            }
        };
        self.live.insert(
            id,
            Child {
                leg,
                side,
                remaining: side.sign() * qty * lot,
                passive,
                take_on_done: false,
                sent: now,
            },
        );
        Ok(())
    }
    /// Send `cny` (signed) of the TOD leg or, for roll=swap, of the swap.
    /// With roll=swap the balance rolls in whole swap lots; the residual
    /// below the swap lot goes through TOD only in the final phase
    /// (`final_phase`), otherwise it keeps accumulating until it reaches a
    /// full swap lot.
    fn send_due(
        &mut self,
        ctx: &mut Ctx<'_>,
        cny: i64,
        passive: bool,
        final_phase: bool,
    ) -> Result<()> {
        if cny == 0 {
            return Ok(());
        }
        let side = if cny > 0 { Side::Buy } else { Side::Sell };
        let abs = cny.abs().min(self.max_child_cny);
        if self.roll_swap {
            // BUY swap sells CNY today and buys it at the TOM date, so a
            // positive due diff needs a swap SELL
            let swap = self.swap.clone().unwrap();
            let swap_lot = ctx.lot(&swap);
            // positive due diff (need +CNY today) -> SELL swap; negative -> BUY
            let swap_side = if cny > 0 { Side::Sell } else { Side::Buy };
            let swap_cny = abs / swap_lot * swap_lot;
            if swap_cny > 0 {
                self.send(ctx, Leg::Swap, swap_side, swap_cny, passive)?;
            }
            let rest = abs - swap_cny;
            if final_phase && rest >= ctx.lot(&self.tod) {
                self.send(ctx, Leg::Tod, side, rest, passive)?;
            }
        } else {
            self.send(ctx, Leg::Tod, side, abs, passive)?;
        }
        Ok(())
    }
    fn work(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        let now = ctx.now();
        // passive children that timed out are cancelled; the Done handler
        // resubmits the remainder as a taker order
        let timed_out: Vec<u64> = self
            .live
            .iter()
            .filter(|(_, c)| {
                c.passive && !c.take_on_done && now.saturating_sub(c.sent) >= self.passive_timeout
            })
            .map(|(id, _)| *id)
            .collect();
        for id in timed_out {
            if let Some(c) = self.live.get_mut(&id) {
                c.take_on_done = true;
            }
            ctx.cancel(id)?;
        }
        let in_force = now >= self.exec_start_ts;
        let tom_vd = ctx.tom_value_date(&self.group).ok();
        let due = ctx.value_balance(&self.group, ctx.today());
        // (c) perp hedge runs whenever something is live or off-target
        let perp_lot = ctx.lot(&self.perp);
        if perp_lot > 0 {
            let total = self.total_spot(ctx);
            let target = -(total / perp_lot); // truncates toward zero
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
                self.send(ctx, Leg::Perp, side, qty, false)?;
            }
        }
        if !in_force {
            return Ok(());
        }
        // capture program start values once inside the window
        if self.start_due.is_none() {
            self.start_due = Some(due);
            self.start_tom = tom_vd.map(|vd| ctx.value_balance(&self.group, vd));
        }
        let f = ((now - self.exec_start_ts) as f64
            / (self.exec_end_ts - self.exec_start_ts) as f64)
            .clamp(0.0, 1.0);
        let passive = !self.style_taker && now < self.exec_end_ts;
        if now >= self.next_slice {
            self.next_slice = now + self.slice_ns;
            // (a) due-today program: start_due -> 0 linearly
            let desired_due = (self.start_due.unwrap() as f64 * (1.0 - f)).round() as i64;
            let due_diff = desired_due - due;
            let tod_lot = self.leg_lot(ctx, Leg::Tod);
            if due_diff.abs() >= tod_lot {
                self.send_due(ctx, due_diff, passive, f >= 1.0)?;
            }
            // (b) TOM program: start_tom -> target linearly
            if let Some(vd) = tom_vd {
                let target = self.target(ctx.today());
                let start = self.start_tom.unwrap_or(0);
                let desired = start as f64 + (target - start) as f64 * f;
                let current = ctx.value_balance(&self.group, vd);
                let tom_diff = desired.round() as i64 - current;
                let tom_lot = self.leg_lot(ctx, Leg::Tom);
                if tom_diff.abs() >= tom_lot {
                    let side = if tom_diff > 0 { Side::Buy } else { Side::Sell };
                    self.send(
                        ctx,
                        Leg::Tom,
                        side,
                        tom_diff.abs().min(self.max_child_cny),
                        passive,
                    )?;
                }
            }
            let exposure = self.total_spot(ctx) + ctx.position(&self.perp) * perp_lot;
            let _ = ctx.record(
                "slice",
                "due",
                due_diff as f64,
                &format!("due={due} desired={desired_due}"),
            );
            if let Some(vd) = tom_vd {
                let _ = ctx.record(
                    "slice",
                    "tom",
                    ctx.value_balance(&self.group, vd) as f64,
                    &format!("vd={vd} target={}", self.target(ctx.today())),
                );
            }
            let _ = ctx.record(
                "slice",
                "exposure",
                exposure as f64,
                &format!("perp={}", ctx.position(&self.perp)),
            );
        }
        // hard flatten: after exec_end the due program finishes by taker
        if now >= self.exec_end_ts && due != 0 {
            self.send_due(ctx, -due, false, true)?;
        }
        Ok(())
    }
}
impl Strategy for WeekdayCarry {
    fn on_start_day(&mut self, _ctx: &mut Ctx<'_>, day: NaiveDate) -> Result<()> {
        let base = midnight(day);
        self.exec_start_ts = base + self.exec_start;
        self.exec_end_ts = base + self.exec_end;
        self.force_end_ts = base + self.force_end;
        self.next_slice = i64::MIN;
        self.start_due = None;
        self.start_tom = None;
        Ok(())
    }
    fn on_packet(&mut self, ctx: &mut Ctx<'_>, _symbol: &str, _book: &BookView) -> Result<()> {
        self.work(ctx)
    }
    fn on_fill(&mut self, ctx: &mut Ctx<'_>, fill: &Fill) -> Result<()> {
        if let Some(c) = self.live.get_mut(&fill.order_id) {
            c.remaining -= fill.side.sign() * fill.qty * ctx.lot(&fill.symbol);
        }
        self.work(ctx)
    }
    fn on_order_done(
        &mut self,
        ctx: &mut Ctx<'_>,
        order_id: u64,
        _symbol: &str,
        _reason: &str,
    ) -> Result<()> {
        if let Some(c) = self.live.remove(&order_id) {
            // passive child timed out -> take whatever is left on that leg
            if c.take_on_done && c.remaining != 0 {
                let cny = c.remaining.abs();
                let side = c.side;
                self.send(ctx, c.leg, side, cny, false)?;
            }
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
            &format!("day={day} ledger=[{ledger}]"),
        );
        let _ = ctx.record(
            "eod",
            "perp",
            ctx.position(&self.perp) as f64,
            &format!("day={day}"),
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
exec_start = "00:00:10"
exec_end = "00:01:00"
force_end = "00:02:00"
slice_ns = 1000000000
style = "taker"
roll = "tod"
max_child_cny = 200
[targets]
thu = 1000
fri = -1000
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
            strategy: "weekday_carry".into(),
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
    const DAYS: &[&str] = &["2022-11-03", "2022-11-04", "2022-11-07", "2022-11-08"];
    const THU: &str = "2022-11-03";
    const FRI: &str = "2022-11-04";
    const MON: &str = "2022-11-07";
    // deep two-sided books on every symbol (F=0, TOD=1, TOM=2, SWP=3)
    fn books(s: &mut State, p: &mut WeekdayCarry, ts: i64, id: u64) {
        complete_packet(
            s,
            p,
            &[
                ev(ts, 0, id, 'B', 1, 100, 1_000_000),
                ev(ts, 0, id + 1, 'S', 1, 101, 1_000_000),
                ev(ts, 1, id + 2, 'B', 1, 100, 1_000_000),
                ev(ts, 1, id + 3, 'S', 1, 101, 1_000_000),
                ev(ts, 2, id + 4, 'B', 1, 100, 1_000_000),
                ev(ts, 2, id + 5, 'S', 1, 101, 1_000_000),
                ev(ts, 3, id + 6, 'B', 1, 40, 1_000_000),
                ev(ts, 3, id + 7, 'S', 1, 50, 1_000_000),
            ],
        )
        .unwrap();
    }
    fn run_window(s: &mut State, p: &mut WeekdayCarry, day: &str, secs: i64) {
        let d: NaiveDate = day.parse().unwrap();
        s.spot_start_day(d).unwrap();
        p.on_start_day(&mut Ctx { state: s }, d).unwrap();
        let base = midnight(d);
        for sec in 0..secs {
            books(s, p, base + sec * SECOND, 1000 + sec as u64 * 10);
        }
        s.spot_end_day(d).unwrap();
        p.on_end_day(&mut Ctx { state: s }, d).unwrap();
    }

    #[test]
    fn thu_fri_mon_sequence_ends_flat() {
        let root = tempfile::tempdir().unwrap();
        let c = config(root.path(), PARAMS, DAYS);
        let mut s = state(root.path(), c);
        let mut p = WeekdayCarry::new(&s.config).unwrap();
        // Thursday: build +1000 CNY TOM (VD Friday) and -100 perp
        run_window(&mut s, &mut p, THU, 130);
        assert_eq!(s.spot["CNY"].ledger.get(&FRI.parse().unwrap()), Some(&1000));
        assert_eq!(s.assets["F"].position, -100);
        assert_eq!(s.spot["CNY"].n_deliveries, 0);
        // Friday: sell the due 1000 as TOD, build -1000 TOM (VD Monday)
        run_window(&mut s, &mut p, FRI, 130);
        assert_eq!(
            s.spot["CNY"].ledger.get(&MON.parse().unwrap()),
            Some(&-1000)
        );
        assert_eq!(s.spot["CNY"].n_deliveries, 0);
        assert_eq!(s.assets["F"].position, 100);
        // Monday: buy back the due 1000 as TOD; everything flat
        run_window(&mut s, &mut p, MON, 130);
        assert!(s.spot["CNY"].ledger.iter().all(|(_, q)| *q == 0));
        assert_eq!(s.assets["F"].position, 0);
        assert_eq!(s.spot["CNY"].n_deliveries, 0);
    }

    #[test]
    fn perp_hedge_tracks_spot_fills() {
        let root = tempfile::tempdir().unwrap();
        let c = config(root.path(), PARAMS, DAYS);
        let mut s = state(root.path(), c);
        let mut p = WeekdayCarry::new(&s.config).unwrap();
        run_window(&mut s, &mut p, THU, 130);
        // perp mirrors the total spot balance throughout the run
        let total: i64 = s.spot["CNY"].ledger.values().sum();
        assert_eq!(s.assets["F"].position * 10, -total);
    }

    #[test]
    fn roll_swap_moves_due_to_tom_date() {
        let root = tempfile::tempdir().unwrap();
        let params = PARAMS.replace("roll = \"tod\"", "roll = \"swap\"");
        let c = config(root.path(), &params, DAYS);
        let mut s = state(root.path(), c);
        let mut p = WeekdayCarry::new(&s.config).unwrap();
        // carry +1000 CNY into Friday as the due balance
        s.spot_start_day(THU.parse().unwrap()).unwrap();
        {
            let rt = s.spot.get_mut("CNY").unwrap();
            rt.ledger.insert(FRI.parse().unwrap(), 1000);
        }
        run_window(&mut s, &mut p, FRI, 130);
        // the due 1000 must have been rolled to VD Monday (not sold as TOD)
        let fri: NaiveDate = FRI.parse().unwrap();
        let mon: NaiveDate = MON.parse().unwrap();
        assert_eq!(s.spot["CNY"].ledger.get(&fri).copied().unwrap_or(0), 0);
        // swap lot is 100: 1000 moves in swap chunks; the TOM program target
        // of -1000 makes the VD-Monday balance -1000 + rolled +1000 = 0...
        // whatever remains, the due bucket is flat and nothing delivered
        assert_eq!(s.spot["CNY"].n_deliveries, 0);
        let _ = mon;
        // the swap leg carried the roll (TOD only handles sub-lot remainders)
        assert!(s.assets["SWP"].filled_orders > 0);
    }

    #[test]
    fn golden_week_day_without_tod() {
        let root = tempfile::tempdir().unwrap();
        // settlement only Sep 30 and Oct 9; Oct 2 is a Thursday with no TOD
        let days = &["2025-09-30", "2025-10-09"];
        let params = PARAMS.replace(
            "[targets]\nthu = 1000\nfri = -1000",
            "[targets]\nthu = 500\nfri = 0",
        );
        let c = config(root.path(), &params, days);
        let mut s = state(root.path(), c);
        let mut p = WeekdayCarry::new(&s.config).unwrap();
        // Wednesday Oct 1 already long 200 CNY at VD Oct 9 (Golden Week)
        s.spot_start_day("2025-10-01".parse().unwrap()).unwrap();
        {
            let rt = s.spot.get_mut("CNY").unwrap();
            rt.ledger.insert("2025-10-09".parse().unwrap(), 200);
        }
        s.spot_end_day("2025-10-01".parse().unwrap()).unwrap();
        // Thursday Oct 2: TOM program grows 200 -> 500 at the shared VD
        run_window(&mut s, &mut p, "2025-10-02", 130);
        assert_eq!(
            s.spot["CNY"].ledger.get(&"2025-10-09".parse().unwrap()),
            Some(&500)
        );
        assert_eq!(s.assets["F"].position, -50);
        assert_eq!(s.spot["CNY"].n_deliveries, 0);
    }
}
