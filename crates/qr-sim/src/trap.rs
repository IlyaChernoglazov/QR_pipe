//! `trap_unload`: two-sided sweep traps with a passive exit.
//!
//! * Traps: one limit of `order_rub` on each side, `depth_bp` beyond our own
//!   best quote (sell = best ask + depth, buy = best bid - depth). They follow
//!   the best quote on every change of it. `traps_in_position`: `counter` —
//!   while a position is open only the trap that would close it keeps quoting;
//!   `both` — both traps stay, the position side tops up to
//!   `order_rub - |position|`; `none` — both traps are pulled until flat.
//! * Exit: limits of `chunk_rub` in total on the best quote (long sells at the
//!   best ask). They follow the best quote and are topped up while a position
//!   is open. There is no price or time stop.
//! * `blocks` = absolute [start, end] ns ranges of uninterrupted trading.
//!   Traps stop `trap_stop_s` before the end of a block and what is left goes
//!   out by market orders `close_s` before it.
//! * `move_anchor_bp`: an order is re-priced only when its anchor quote (the
//!   best bid for a buy, the best ask for a sell) has moved at least this many
//!   bp since the last price we sent (0 = every change). Size adjustments are
//!   always sent, at the standing price when the anchor has not moved.
//! * Deep traps: optional bigger orders further away, meant to catch extreme
//!   reverting sweeps. They follow the quote at `deep_bp` but are re-priced
//!   only when the anchor moved `deep_anchor_bp` (a wide hysteresis); absolute
//!   `deep_buy_px` / `deep_sell_px` levels stand without moving instead (e.g.
//!   just inside the exchange price limits). They stand through positions,
//!   top up to `deep_rub` (default `order_rub`) and are pulled at the same
//!   trap-stop window as normal traps.
//!
//! Log rows: `order` (value = order id, key = role), `trap_fill` (value =
//! distance in bp from the best quote standing before the packet, text = order
//! id), `new` / `move` / `cancel` (value = transactions within one second,
//! text = that second), `book` (tradable packets and crossed ones per day),
//! `lv` (raw bid/ask + trap and exit target prices: every re-evaluation while
//! a position is open, otherwise once a second; for the episode charts).
use crate::*;

const PARAMS: &[&str] = &[
    "depth_bp",
    "order_rub",
    "chunk_rub",
    "tick_size",
    "qty_step",
    "refill_share",
    "blocks",
    "trap_stop_s",
    "close_s",
    "traps_in_position",
    "move_anchor_bp",
    "deep_bp",
    "deep_rub",
    "deep_anchor_bp",
    "deep_buy_px",
    "deep_sell_px",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Traps {
    /// While in position only the closing trap keeps quoting.
    Counter,
    /// Both traps stay; the position side tops up to `order_rub - |position|`.
    Both,
    /// Both traps are pulled while in position.
    None,
}

#[derive(Clone, Copy)]
struct TrapAsk {
    side: Side,
    role: Role,
    /// Limit price, wanted total size, the anchor quote and the anchor move
    /// (bp) needed before a reprice is sent.
    price: i64,
    want: i64,
    anchor: i64,
    move_bp: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Trap,
    Deep,
    Unload,
    Close,
}
impl Role {
    fn name(self) -> &'static str {
        match self {
            Self::Trap => "trap",
            Self::Deep => "deep",
            Self::Unload => "unload",
            Self::Close => "close",
        }
    }
    fn idx(self) -> usize {
        match self {
            Self::Trap => 0,
            Self::Deep => 1,
            Self::Unload => 2,
            Self::Close => 3,
        }
    }
}

pub(crate) struct TrapUnload {
    symbol: String,
    depth: f64,
    order_rub: f64,
    chunk_rub: f64,
    tick: i64,
    step: i64,
    refill: f64,
    blocks: Vec<(i64, i64)>,
    trap_stop: i64,
    close: i64,
    traps: Traps,
    roles: BTreeMap<u64, Role>,
    size: Option<(i64, i64, i64)>,
    top: Option<(i64, i64)>,
    dirty: bool,
    /// Re-price an order only when its anchor quote moved this much (bp) since
    /// the last sent price; anchor quote at that moment, per live order.
    anchor_bp: f64,
    anchors: BTreeMap<u64, i64>,
    /// Standing deep traps: depth and anchor threshold in bp (0 depth = off),
    /// absolute overrides per side and the order size in RUB.
    deep_bp: f64,
    deep_px: (i64, i64),
    deep_rub: f64,
    deep_move_bp: f64,
    /// Open fill lots per role, FIFO: a same-side fill extends the queue, an
    /// opposite one closes the oldest lots. `role_pos` is the still-open
    /// signed quantity per role - a trap layer re-arms only when ITS OWN
    /// position is flat, independently of the other layer.
    contrib: VecDeque<(Role, i64)>,
    role_pos: [i64; 4],
    /// (tradable packets with two quotes, crossed or locked ones).
    books: (u64, u64),
    second: i64,
    q_second: i64,
    sent: BTreeMap<(&'static str, &'static str), i64>,
}

fn number(c: &Config, key: &str, default: Option<f64>) -> Result<f64> {
    match c.params.get(key) {
        Some(v) => v
            .as_float()
            .or_else(|| v.as_integer().map(|x| x as f64))
            .with_context(|| format!("{key} must be numeric")),
        None => default.with_context(|| format!("{key} is required")),
    }
}

impl TrapUnload {
    pub(crate) fn new(c: &Config) -> Result<Self> {
        strategies::keys(c, PARAMS)?;
        ensure!(
            c.symbols.len() == 1,
            "trap_unload trades one symbol per run"
        );
        let blocks = c
            .params
            .get("blocks")
            .and_then(|v| v.as_array())
            .context("blocks must be an array of [start_ns, end_ns]")?
            .iter()
            .map(|b| {
                let pair = b.as_array().context("block must be [start_ns, end_ns]")?;
                ensure!(pair.len() == 2, "block must be [start_ns, end_ns]");
                Ok((
                    pair[0].as_integer().context("block start")?,
                    pair[1].as_integer().context("block end")?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let traps = match c.params.get("traps_in_position").and_then(|v| v.as_str()) {
            None | Some("counter") => Traps::Counter,
            Some("both") => Traps::Both,
            Some("none") => Traps::None,
            _ => anyhow::bail!("traps_in_position must be counter, both or none"),
        };
        let order_rub = number(c, "order_rub", None)?;
        let s = Self {
            symbol: c.symbols[0].clone(),
            depth: number(c, "depth_bp", None)?,
            order_rub,
            chunk_rub: number(c, "chunk_rub", None)?,
            tick: strategies::parameter(c, "tick_size", 0)?,
            step: strategies::parameter(c, "qty_step", 1)?,
            refill: number(c, "refill_share", Some(0.1))?,
            blocks,
            trap_stop: (number(c, "trap_stop_s", Some(300.0))? * SECOND as f64) as i64,
            close: (number(c, "close_s", Some(30.0))? * SECOND as f64) as i64,
            traps,
            roles: BTreeMap::new(),
            size: None,
            top: None,
            dirty: true,
            anchor_bp: number(c, "move_anchor_bp", Some(2.0))?,
            anchors: BTreeMap::new(),
            deep_bp: number(c, "deep_bp", Some(0.0))?,
            deep_px: (
                strategies::parameter(c, "deep_buy_px", 0)?,
                strategies::parameter(c, "deep_sell_px", 0)?,
            ),
            deep_rub: number(c, "deep_rub", Some(order_rub))?,
            deep_move_bp: number(c, "deep_anchor_bp", Some(0.0))?,
            contrib: VecDeque::new(),
            role_pos: [0; 4],
            books: (0, 0),
            second: 0,
            q_second: -1,
            sent: BTreeMap::new(),
        };
        ensure!(
            s.depth > 0.0
                && s.order_rub > 0.0
                && s.chunk_rub > 0.0
                && s.tick > 0
                && s.step > 0
                && (0.0..=1.0).contains(&s.refill)
                && s.trap_stop >= s.close
                && s.close >= 0
                && s.anchor_bp >= 0.0
                && s.deep_bp >= 0.0
                && s.deep_rub >= 0.0
                && s.deep_px.0 >= 0
                && s.deep_px.1 >= 0
                && s.deep_move_bp >= 0.0
                && !s.blocks.is_empty()
                && s.blocks.iter().all(|b| b.0 < b.1),
            "invalid trap_unload params"
        );
        Ok(s)
    }
    /// Trap prices (buy, sell) for the best quotes, rounded away from the market.
    fn trap_prices(&self, bid: i64, ask: i64) -> (i64, i64) {
        let ticks = |p: i64| (p as f64 * self.depth / 1e4 / self.tick as f64 - 1e-9).ceil() as i64;
        (bid - ticks(bid) * self.tick, ask + ticks(ask) * self.tick)
    }
    fn flush(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        let second = ctx.now().div_euclid(SECOND);
        if second != self.second {
            let text = self.second.to_string();
            for ((kind, role), n) in std::mem::take(&mut self.sent) {
                ctx.record(kind, role, n as f64, &text)?;
            }
            self.second = second;
        }
        Ok(())
    }
    fn count(&mut self, kind: &'static str, role: Role) {
        *self.sent.entry((kind, role.name())).or_default() += 1;
    }
    /// The anchor quote (best bid for a buy, best ask for a sell) moved at
    /// least `bp` since the price we last sent for this order.
    fn anchor_moved(&self, id: u64, anchor: i64, bp: f64) -> bool {
        let Some(&a) = self.anchors.get(&id) else {
            return true;
        };
        bp <= 0.0 || (anchor - a).unsigned_abs() as f64 * 1e4 >= a as f64 * bp
    }
    /// Sends a price/size change and remembers the anchor quote when the
    /// price actually moved.
    fn replace(
        &mut self,
        ctx: &mut Ctx<'_>,
        o: &Order,
        price: i64,
        add: i64,
        anchor: i64,
    ) -> Result<()> {
        ctx.replace(o.id, price, add)?;
        if o.target_price() != Some(price) {
            self.anchors.insert(o.id, anchor);
        }
        self.count("move", self.roles[&o.id]);
        Ok(())
    }
    fn cancel(&mut self, ctx: &mut Ctx<'_>, o: &Order) -> Result<()> {
        if o.cancel_at.is_none() {
            ctx.cancel(o.id)?;
            self.count("cancel", self.roles[&o.id]);
        }
        self.anchors.remove(&o.id);
        Ok(())
    }
    fn submit(
        &mut self,
        ctx: &mut Ctx<'_>,
        role: Role,
        side: Side,
        price: Option<i64>,
        qty: i64,
        anchor: i64,
    ) -> Result<()> {
        let symbol = self.symbol.clone();
        let id = match price {
            Some(p) => ctx.submit_limit(&symbol, side, p, qty)?,
            None => ctx.submit_market(&symbol, side, qty)?,
        };
        self.roles.insert(id, role);
        self.anchors.insert(id, anchor);
        self.count("new", role);
        ctx.record("order", role.name(), id as f64, "")
    }
    /// Deep trap ask for a side: an absolute level stands without moving,
    /// else `deep_bp` away from the anchor with the wide `deep_anchor_bp`
    /// hysteresis; `deep_bp` = 0 gives no deep trap.
    fn deep_ask(&self, side: Side, anchor: i64, qty: i64) -> TrapAsk {
        let abs = if side == Side::Buy {
            self.deep_px.0
        } else {
            self.deep_px.1
        };
        let ticks =
            |p: i64| (p as f64 * self.deep_bp / 1e4 / self.tick as f64 - 1e-9).ceil() as i64;
        let (price, move_bp) = if abs > 0 {
            (abs, f64::INFINITY)
        } else if self.deep_bp <= 0.0 {
            (0, 0.0)
        } else if side == Side::Buy {
            (anchor - ticks(anchor) * self.tick, self.deep_move_bp)
        } else {
            (anchor + ticks(anchor) * self.tick, self.deep_move_bp)
        };
        TrapAsk {
            side,
            role: Role::Deep,
            price,
            want: qty,
            anchor,
            move_bp,
        }
    }
    /// What one trap side wants: limit `price`, total `want` and the `anchor`
    /// quote that decides when a reprice is due.
    fn trap(
        &mut self,
        ctx: &mut Ctx<'_>,
        orders: &[Order],
        ask: TrapAsk,
        chunk: i64,
    ) -> Result<()> {
        let mine = orders
            .iter()
            .filter(|o| o.side == ask.side && self.roles[&o.id] == ask.role)
            .collect::<Vec<_>>();
        let Some(live) = mine.iter().find(|o| o.cancel_at.is_none()) else {
            if mine.is_empty() && ask.want > 0 && ask.price > 0 {
                self.submit(
                    ctx,
                    ask.role,
                    ask.side,
                    Some(ask.price),
                    ask.want,
                    ask.anchor,
                )?;
            }
            return Ok(());
        };
        if ask.want == 0 || ask.price <= 0 {
            return self.cancel(ctx, live);
        }
        let add = ask.want - live.projected();
        let moved = self.anchor_moved(live.id, ask.anchor, ask.move_bp);
        if add < 0 || add >= chunk {
            // a size change is always sent; the price follows only when the
            // anchor moved enough
            let px = if moved {
                ask.price
            } else {
                live.target_price().unwrap_or(ask.price)
            };
            self.replace(ctx, live, px, add, ask.anchor)
        } else if live.target_price() != Some(ask.price) && moved {
            self.replace(ctx, live, ask.price, add, ask.anchor)
        } else {
            Ok(())
        }
    }
    fn unload(
        &mut self,
        ctx: &mut Ctx<'_>,
        orders: &[Order],
        position: i64,
        (bid, ask): (i64, i64),
        chunk: i64,
    ) -> Result<()> {
        let (side, price) = if position > 0 {
            (Side::Sell, ask)
        } else {
            (Side::Buy, bid)
        };
        let mine = orders
            .iter()
            .filter(|o| self.roles[&o.id] == Role::Unload)
            .collect::<Vec<_>>();
        let resting: i64 = mine.iter().map(|o| o.remaining).sum();
        let want = chunk.min(position.abs());
        if mine.iter().any(|o| o.side != side) || resting > position.abs() {
            for o in mine {
                self.cancel(ctx, o)?;
            }
            return Ok(());
        }
        let live = mine.iter().filter(|o| o.cancel_at.is_none());
        if live.clone().any(|o| o.target_price() != Some(price)) {
            // one order follows the quote, the rest is pulled and topped up later
            let keep = live.clone().max_by_key(|o| (o.remaining, o.id)).unwrap().id;
            for o in live {
                if o.id != keep {
                    self.cancel(ctx, o)?;
                } else if o.target_price() != Some(price)
                    && self.anchor_moved(o.id, price, self.anchor_bp)
                {
                    self.replace(ctx, o, price, 0, price)?;
                }
            }
        }
        let missing = want - resting;
        if missing > 0 && (resting == 0 || missing as f64 >= self.refill * chunk as f64) {
            self.submit(ctx, Role::Unload, side, Some(price), missing, price)?;
        }
        Ok(())
    }
    fn evaluate(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        self.flush(ctx)?;
        let symbol = self.symbol.clone();
        let Some(book) = ctx.book(&symbol) else {
            return Ok(());
        };
        if !book.phase.is_tradable() {
            return Ok(());
        }
        let now = ctx.now();
        let orders = ctx.open_orders();
        let Some(&(start, end)) = self.blocks.iter().find(|b| (b.0..b.1).contains(&now)) else {
            for o in &orders {
                self.cancel(ctx, o)?;
            }
            return Ok(());
        };
        let position = ctx.position(&symbol);
        if now >= end - self.close {
            for o in &orders {
                if self.roles[&o.id] == Role::Close {
                    continue;
                }
                self.cancel(ctx, o)?;
            }
            if orders.is_empty() && position != 0 {
                let side = if position > 0 { Side::Sell } else { Side::Buy };
                self.submit(ctx, Role::Close, side, None, position.abs(), 0)?;
            }
            return Ok(());
        }
        let (Some(bid), Some(ask)) = (book.bid, book.ask) else {
            return Ok(());
        };
        let (bid, ask) = (bid.price, ask.price);
        if bid >= ask {
            return Ok(());
        }
        let (buy, sell) = self.trap_prices(bid, ask);
        let (limit, chunk, deep_lots) = match self.size {
            Some(size) => size,
            None => {
                let lot_rub =
                    (bid + ask) as f64 / 2.0 / PRICE_SCALE as f64 * ctx.lot(&symbol) as f64;
                let lots = |rub: f64| {
                    ((rub / lot_rub / self.step as f64).round() as i64).max(1) * self.step
                };
                let size = (
                    lots(self.order_rub),
                    lots(self.chunk_rub),
                    lots(self.deep_rub),
                );
                self.size = Some(size);
                ctx.record("size", "order", size.0 as f64, "")?;
                ctx.record("size", "chunk", size.1 as f64, "")?;
                ctx.record("size", "deep", size.2 as f64, "")?;
                size
            }
        };
        let traps_on = now >= start && now < end - self.trap_stop;
        let mode = self.traps;
        // each layer re-arms its side only when ITS OWN position is flat:
        // a filled regular trap keeps the deep one standing and vice versa
        let trap_open = self.role_pos[Role::Trap.idx()];
        let want = |side: Side| {
            if !traps_on {
                return 0;
            }
            match mode {
                Traps::None if position != 0 => 0,
                Traps::None => limit,
                Traps::Counter if side.sign() * trap_open > 0 => 0,
                Traps::Counter => limit,
                Traps::Both => (limit - (side.sign() * position).max(0)).max(0),
            }
        };
        let move_bp = self.anchor_bp;
        let asks = [
            TrapAsk {
                side: Side::Buy,
                role: Role::Trap,
                price: buy,
                want: want(Side::Buy),
                anchor: bid,
                move_bp,
            },
            TrapAsk {
                side: Side::Sell,
                role: Role::Trap,
                price: sell,
                want: want(Side::Sell),
                anchor: ask,
                move_bp,
            },
        ];
        let second = now / SECOND;
        if position != 0 || second != self.q_second {
            self.q_second = second;
            // the chart needs the price of the standing order, not the level
            // we would send: they differ while the anchor holds the order
            let live_px = |role: Role, side: Side| {
                orders
                    .iter()
                    .find(|o| {
                        o.side == side
                            && o.cancel_at.is_none()
                            && self.roles.get(&o.id) == Some(&role)
                    })
                    .and_then(|o| o.target_price())
            };
            ctx.record("lv", "bid", bid as f64, "")?;
            ctx.record("lv", "ask", ask as f64, "")?;
            if asks[0].want > 0 {
                let px = live_px(Role::Trap, Side::Buy).unwrap_or(buy);
                ctx.record("lv", "trap_buy", px as f64, "")?;
            }
            if asks[1].want > 0 {
                let px = live_px(Role::Trap, Side::Sell).unwrap_or(sell);
                ctx.record("lv", "trap_sell", px as f64, "")?;
            }
            if position != 0 {
                let exit_side = if position > 0 { Side::Sell } else { Side::Buy };
                let anchor = if position > 0 { ask } else { bid };
                let px = live_px(Role::Unload, exit_side).unwrap_or(anchor);
                ctx.record("lv", "exit", px as f64, "")?;
            }
            for (key, side) in [("deep_buy", Side::Buy), ("deep_sell", Side::Sell)] {
                if let Some(px) = live_px(Role::Deep, side) {
                    ctx.record("lv", key, px as f64, "")?;
                }
            }
        }
        // deep layer is gated by the deep position alone (see `want`)
        let deep_open = self.role_pos[Role::Deep.idx()];
        let deep_want = |side: Side| {
            if !traps_on || deep_lots == 0 {
                return 0;
            }
            match mode {
                Traps::None if position != 0 => 0,
                Traps::Counter if side.sign() * deep_open > 0 => 0,
                _ => deep_lots,
            }
        };
        let asks = asks.into_iter().chain([
            self.deep_ask(Side::Buy, bid, deep_want(Side::Buy)),
            self.deep_ask(Side::Sell, ask, deep_want(Side::Sell)),
        ]);
        for req in asks {
            self.trap(ctx, &orders, req, chunk)?;
        }
        self.unload(ctx, &orders, position, (bid, ask), chunk)
    }
}

impl Strategy for TrapUnload {
    fn on_start_day(&mut self, _ctx: &mut Ctx<'_>, _day: NaiveDate) -> Result<()> {
        self.size = None;
        self.top = None;
        self.dirty = true;
        self.q_second = -1;
        self.contrib.clear();
        self.role_pos = [0; 4];
        Ok(())
    }
    fn on_packet(&mut self, ctx: &mut Ctx<'_>, _symbol: &str, book: &BookView) -> Result<()> {
        let top = book.bid.zip(book.ask).map(|(b, a)| (b.price, a.price));
        if let Some((bid, ask)) = top.filter(|_| book.phase.is_tradable()) {
            self.books.0 += 1;
            self.books.1 += u64::from(bid >= ask);
        }
        if self.dirty || top != self.top {
            self.top = top.or(self.top);
            self.dirty = false;
            self.evaluate(ctx)?;
        }
        Ok(())
    }
    fn on_fill(&mut self, ctx: &mut Ctx<'_>, fill: &Fill) -> Result<()> {
        self.dirty = true;
        if let Some(&role) = self.roles.get(&fill.order_id) {
            let mut rest = fill.qty * fill.side.sign();
            while rest != 0 {
                let (take, s, r) = match self.contrib.front() {
                    Some((r, qty)) if qty.signum() == -rest.signum() => {
                        (qty.abs().min(rest.abs()), qty.signum(), *r)
                    }
                    _ => break,
                };
                self.contrib.front_mut().unwrap().1 -= take * s;
                self.role_pos[r.idx()] -= take * s;
                if self.contrib.front().unwrap().1 == 0 {
                    self.contrib.pop_front();
                }
                rest -= take * rest.signum();
            }
            if rest != 0 {
                self.contrib.push_back((role, rest));
                self.role_pos[role.idx()] += rest;
            }
        }
        if self.roles.get(&fill.order_id) == Some(&Role::Trap)
            && let Some((bid, ask)) = self.top
        {
            let touch = if fill.side == Side::Buy { bid } else { ask } as f64;
            let distance = -fill.side.sign() as f64 * (fill.price as f64 - touch) / touch * 1e4;
            ctx.record("trap_fill", "trap", distance, &fill.order_id.to_string())?;
        }
        Ok(())
    }
    fn on_order_done(
        &mut self,
        _ctx: &mut Ctx<'_>,
        order_id: u64,
        _symbol: &str,
        _reason: &str,
    ) -> Result<()> {
        self.roles.remove(&order_id);
        self.anchors.remove(&order_id);
        self.dirty = true;
        Ok(())
    }
    fn on_timer(&mut self, ctx: &mut Ctx<'_>) -> Result<()> {
        self.evaluate(ctx)
    }
    fn on_end_day(&mut self, ctx: &mut Ctx<'_>, _day: NaiveDate) -> Result<()> {
        self.flush(ctx)?;
        let (packets, crossed) = std::mem::take(&mut self.books);
        ctx.record("book", "packets", packets as f64, "")?;
        ctx.record("book", "crossed", crossed as f64, "")
    }
}
