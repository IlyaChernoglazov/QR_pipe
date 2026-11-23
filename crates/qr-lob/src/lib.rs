use ahash::{AHashMap as HashMap, AHashSet as HashSet};
use anyhow::{Result, ensure};
pub use qr_calendar::Phase;
use qr_core::Event;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// LOB-specific event bit, disjoint from the input-validation bits.
pub const HIDDEN_FILL: u64 = 1 << 32;

#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub levels: usize,
    pub snapshot_ns: i64,
    /// Diagnostic timestamp only; does not classify or filter session phases.
    pub reference_ts_ns: Option<i64>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            levels: 10,
            snapshot_ns: 1_000_000_000,
            reference_ts_ns: None,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quote {
    pub price: i64,
    pub qty: i64,
    pub count: u64,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Top {
    pub phase: Phase,
    pub ts_ns: i64,
    pub seq: u64,
    pub bid: Option<Quote>,
    pub ask: Option<Quote>,
    pub crossed: bool,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Depth {
    pub bids: Vec<Quote>,
    pub asks: Vec<Quote>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueuePosition {
    pub volume_ahead: i64,
    pub orders_ahead: u64,
}
#[derive(Debug)]
pub struct SnapshotSpan {
    pub phase: Phase,
    pub first_ts_ns: i64,
    pub step_ns: i64,
    pub count: u64,
    pub seq: u64,
    pub depth: Depth,
}
#[derive(Debug)]
pub struct Batch {
    pub ts_ns: i64,
    pub seq: u64,
    pub phase: Phase,
    pub top_change: Option<Top>,
    pub snapshots: Option<SnapshotSpan>,
}
#[derive(Debug, Default)]
pub struct ApplyResult {
    pub completed: Option<Batch>,
    pub flags: u64,
    pub mutation: Option<OrderMutation>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrderState {
    pub order_id: u64,
    pub side: char,
    pub price: i64,
    pub remaining: i64,
    pub add_ts_ns: i64,
    /// Arrival ordinal of this add, even if its exchange sequence number is repeated.
    pub generation: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LevelStatsView {
    pub quote: Quote,
    pub sum_qty_squared: i128,
    pub sum_qty_add_ts_ns: i128,
    pub head: OrderState,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Touch {
    pub bid: Option<Quote>,
    pub ask: Option<Quote>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutationKind {
    Add,
    Replace,
    Cancel,
    Fill {
        visible_qty: i64,
        market_qty: i64,
        excess_qty: i64,
    },
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrderMutation {
    pub order_id: u64,
    pub kind: MutationKind,
    pub before: Option<OrderState>,
    pub after: Option<OrderState>,
    /// Touch immediately before this event, after any preceding packet completion.
    pub pre_touch: Touch,
    pub post_touch: Touch,
}
impl OrderMutation {
    pub fn removed_qty(&self) -> i64 {
        match self.kind {
            MutationKind::Add => 0,
            MutationKind::Replace | MutationKind::Cancel => self.before.map_or(0, |o| o.remaining),
            MutationKind::Fill {
                visible_qty,
                market_qty,
                ..
            } => visible_qty + market_qty,
        }
    }
}
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Stats {
    pub crossed_by_phase: BTreeMap<String, u64>,
    pub crossed_continuous_batches: u64,
    pub events: u64,
    pub batches: u64,
    pub orders_live: u64,
    pub crossed_batches: u64,
    pub crossed_duration_ns: u64,
    pub reference_ts_ns: Option<i64>,
    pub crossed_at_reference_ts: u64,
    pub crossed_outside_reference_ts: u64,
    pub crossed_example_ts_ns: Vec<i64>,
    pub market_unfilled: u64,
    pub market_unfilled_qty: i128,
    pub cancel_mismatch: u64,
    pub unknown_cancels: u64,
    pub hidden_fills: u64,
    pub hidden_volume: i128,
    pub duplicate_adds: u64,
    pub invalid_events: u64,
    pub time_regressions: u64,
    pub top_rows: u64,
    pub snapshot_rows: u64,
}
type QueueKey = (u64, u64);
#[derive(Debug)]
struct Order {
    side: char,
    price: i64,
    remaining: i64,
    key: QueueKey,
    add_ts_ns: i64,
}
impl Order {
    fn state(&self, order_id: u64) -> OrderState {
        OrderState {
            order_id,
            side: self.side,
            price: self.price,
            remaining: self.remaining,
            add_ts_ns: self.add_ts_ns,
            generation: self.key.1,
        }
    }
}
#[derive(Debug, Default)]
struct Level {
    qty: i64,
    sum_qty_squared: i128,
    sum_qty_add_ts_ns: i128,
    queue: BTreeMap<QueueKey, u64>,
}
impl Level {
    fn update_order_qty(&mut self, add_ts_ns: i64, old_qty: i64, new_qty: i64) {
        let delta = new_qty - old_qty;
        self.qty += delta;
        self.sum_qty_squared += i128::from(delta) * (i128::from(new_qty) + i128::from(old_qty));
        self.sum_qty_add_ts_ns += i128::from(delta) * i128::from(add_ts_ns);
    }
    fn quote(&self, price: i64) -> Quote {
        Quote {
            price,
            qty: self.qty,
            count: self.queue.len() as u64,
        }
    }
}
pub struct Book {
    symbol: Option<qr_core::SymbolId>,
    options: Options,
    orders: HashMap<u64, Order>,
    bids: BTreeMap<i64, Level>,
    asks: BTreeMap<i64, Level>,
    markets: HashSet<u64>,
    packet: Option<(i64, u64, Phase)>,
    arrival: u64,
    previous_top: Option<(Option<Quote>, Option<Quote>)>,
    next_snapshot: Option<i64>,
    stats: Stats,
}
impl Book {
    pub fn new(options: Options) -> Result<Self> {
        ensure!(options.levels > 0, "levels must be positive");
        ensure!(
            options.snapshot_ns > 0,
            "snapshot interval must be positive"
        );
        Ok(Self {
            symbol: None,
            options,
            orders: HashMap::default(),
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            markets: HashSet::default(),
            packet: None,
            arrival: 0,
            previous_top: None,
            next_snapshot: None,
            stats: Stats {
                reference_ts_ns: options.reference_ts_ns,
                ..Default::default()
            },
        })
    }
    pub fn stats(&self) -> Stats {
        Stats {
            orders_live: self.orders.len() as u64,
            ..self.stats.clone()
        }
    }
    pub fn best_bid(&self) -> Option<Quote> {
        self.bids.last_key_value().map(|(&p, l)| l.quote(p))
    }
    pub fn remaining(&self, order_id: u64) -> Option<i64> {
        self.orders.get(&order_id).map(|order| order.remaining)
    }
    pub fn orders_at(&self, side: char, price: i64) -> Vec<(u64, i64)> {
        let levels = match side {
            'B' => &self.bids,
            'S' => &self.asks,
            _ => return Vec::new(),
        };
        levels
            .get(&price)
            .map(|level| {
                level
                    .queue
                    .values()
                    .map(|id| (*id, self.orders[id].remaining))
                    .collect()
            })
            .unwrap_or_default()
    }
    pub fn is_resting(&self, order_id: u64) -> bool {
        self.orders
            .get(&order_id)
            .is_some_and(|order| order.price > 0)
    }
    pub fn best_ask(&self) -> Option<Quote> {
        self.asks.first_key_value().map(|(&p, l)| l.quote(p))
    }
    pub fn level_stats(&self, side: char, price: i64) -> Option<LevelStatsView> {
        let level = match side {
            'B' => self.bids.get(&price),
            'S' => self.asks.get(&price),
            _ => None,
        }?;
        let (_, &head_id) = level.queue.first_key_value()?;
        Some(LevelStatsView {
            quote: level.quote(price),
            sum_qty_squared: level.sum_qty_squared,
            sum_qty_add_ts_ns: level.sum_qty_add_ts_ns,
            head: self.orders[&head_id].state(head_id),
        })
    }
    fn touch(&self) -> Touch {
        Touch {
            bid: self.best_bid(),
            ask: self.best_ask(),
        }
    }
    pub fn depth(&self, n: usize) -> Depth {
        Depth {
            bids: self
                .bids
                .iter()
                .rev()
                .take(n)
                .map(|(&p, l)| l.quote(p))
                .collect(),
            asks: self.asks.iter().take(n).map(|(&p, l)| l.quote(p)).collect(),
        }
    }
    /// Occupied quotes within a fixed-point price distance of each side's touch.
    pub fn depth_within(&self, distance: i64) -> Depth {
        Depth {
            bids: self
                .bids
                .last_key_value()
                .map_or_else(Vec::new, |(&best, _)| {
                    self.bids
                        .range(best.saturating_sub(distance)..)
                        .rev()
                        .map(|(&price, level)| level.quote(price))
                        .collect()
                }),
            asks: self
                .asks
                .first_key_value()
                .map_or_else(Vec::new, |(&best, _)| {
                    self.asks
                        .range(..=best.saturating_add(distance))
                        .map(|(&price, level)| level.quote(price))
                        .collect()
                }),
        }
    }
    pub fn queue_position(&self, id: u64) -> Option<QueuePosition> {
        let order = self.orders.get(&id)?;
        if order.price == 0 {
            return None;
        }
        let levels = if order.side == 'B' {
            &self.bids
        } else {
            &self.asks
        };
        let level = levels.get(&order.price)?;
        let mut position = QueuePosition {
            volume_ahead: 0,
            orders_ahead: 0,
        };
        for (_, ahead) in level.queue.range(..order.key) {
            position.volume_ahead += self.orders[ahead].remaining;
            position.orders_ahead += 1;
        }
        Some(position)
    }
    fn remove(&mut self, id: u64) -> Option<Order> {
        let order = self.orders.remove(&id)?;
        if order.price == 0 {
            self.markets.remove(&id);
        } else {
            let levels = if order.side == 'B' {
                &mut self.bids
            } else {
                &mut self.asks
            };
            let level = levels.get_mut(&order.price).unwrap();
            level.update_order_qty(order.add_ts_ns, order.remaining, 0);
            level.queue.remove(&order.key);
            if level.queue.is_empty() {
                levels.remove(&order.price);
            }
        }
        Some(order)
    }
    pub fn apply(&mut self, event: &Event) -> Result<ApplyResult> {
        self.apply_in_phase(event, Phase::Unknown)
    }
    pub fn apply_in_phase(&mut self, e: &Event, phase: Phase) -> Result<ApplyResult> {
        ensure!(
            self.symbol.is_none_or(|s| s == e.symbol),
            "Book accepts one symbol only"
        );
        self.symbol = Some(e.symbol);
        let completed = if self
            .packet
            .as_ref()
            .is_some_and(|(ts, _, _)| *ts != e.ts_ns)
        {
            if self.packet.as_ref().unwrap().0 > e.ts_ns {
                self.stats.time_regressions += 1;
            }
            self.complete(Some(e.ts_ns))
        } else {
            None
        };
        if self.stats.events == 0 {
            self.next_snapshot = Some(e.ts_ns);
        }
        self.packet = Some((e.ts_ns, e.seq, phase));
        self.stats.events += 1;
        self.arrival += 1;
        let pre_touch = self.touch();
        let before = self.orders.get(&e.order_id).map(|o| o.state(e.order_id));
        let mut flags = 0;
        let kind = match e.action {
            1 if matches!(e.side, 'B' | 'S') && e.price >= 0 && e.volume > 0 => {
                if before.is_some() {
                    self.remove(e.order_id);
                    self.stats.duplicate_adds += 1;
                }
                let key = (e.seq, self.arrival);
                if e.price > 0 {
                    let levels = if e.side == 'B' {
                        &mut self.bids
                    } else {
                        &mut self.asks
                    };
                    let level = levels.entry(e.price).or_default();
                    ensure!(e.volume <= i64::MAX - level.qty, "level quantity overflow");
                    level.update_order_qty(e.ts_ns, 0, e.volume);
                    level.queue.insert(key, e.order_id);
                } else {
                    self.markets.insert(e.order_id);
                }
                self.orders.insert(
                    e.order_id,
                    Order {
                        side: e.side,
                        price: e.price,
                        remaining: e.volume,
                        key,
                        add_ts_ns: e.ts_ns,
                    },
                );
                Some(if before.is_some() {
                    MutationKind::Replace
                } else {
                    MutationKind::Add
                })
            }
            0 => {
                if let Some(order) = self.remove(e.order_id) {
                    if order.remaining != e.volume {
                        self.stats.cancel_mismatch += 1;
                    }
                } else {
                    self.stats.unknown_cancels += 1;
                }
                Some(MutationKind::Cancel)
            }
            2 if e.volume > 0 => {
                let remaining = before.map_or(0, |o| o.remaining);
                let removed_qty = e.volume.min(remaining);
                let excess_qty = e.volume - removed_qty;
                if excess_qty > 0 {
                    flags |= HIDDEN_FILL;
                    self.stats.hidden_fills += 1;
                    self.stats.hidden_volume += i128::from(excess_qty);
                }
                if e.volume >= remaining {
                    self.remove(e.order_id);
                } else {
                    let order = self.orders.get_mut(&e.order_id).unwrap();
                    order.remaining -= e.volume;
                    if order.price > 0 {
                        let levels = if order.side == 'B' {
                            &mut self.bids
                        } else {
                            &mut self.asks
                        };
                        levels.get_mut(&order.price).unwrap().update_order_qty(
                            order.add_ts_ns,
                            remaining,
                            order.remaining,
                        );
                    }
                }
                let (visible_qty, market_qty) = if before.is_some_and(|o| o.price > 0) {
                    (removed_qty, 0)
                } else {
                    (0, removed_qty)
                };
                Some(MutationKind::Fill {
                    visible_qty,
                    market_qty,
                    excess_qty,
                })
            }
            _ => {
                self.stats.invalid_events += 1;
                None
            }
        };
        let mutation = kind.map(|kind| OrderMutation {
            order_id: e.order_id,
            kind,
            before,
            after: self.orders.get(&e.order_id).map(|o| o.state(e.order_id)),
            pre_touch,
            post_touch: self.touch(),
        });
        Ok(ApplyResult {
            completed,
            flags,
            mutation,
        })
    }
    /// Finalize the last packet; repeated calls without new events do nothing.
    pub fn finish(&mut self) -> Option<Batch> {
        self.complete(None)
    }
    fn complete(&mut self, next_ts: Option<i64>) -> Option<Batch> {
        let (ts, seq, phase) = self.packet.take()?;
        let markets = std::mem::take(&mut self.markets);
        for id in markets {
            if let Some(order) = self.orders.remove(&id) {
                self.stats.market_unfilled += 1;
                self.stats.market_unfilled_qty += i128::from(order.remaining);
            }
        }
        self.stats.batches += 1;
        let bid = self.best_bid();
        let ask = self.best_ask();
        let crossed = bid.zip(ask).is_some_and(|(b, a)| b.price >= a.price);
        if crossed {
            *self
                .stats
                .crossed_by_phase
                .entry(phase.label())
                .or_default() += 1;
            if phase.is_tradable() {
                self.stats.crossed_continuous_batches += 1;
            }
            self.stats.crossed_batches += 1;
            self.stats.crossed_duration_ns +=
                next_ts.map_or(0, |n| n.saturating_sub(ts).max(0) as u64);
            if Some(ts) == self.options.reference_ts_ns {
                self.stats.crossed_at_reference_ts += 1;
            } else {
                self.stats.crossed_outside_reference_ts += 1;
            }
            if self.stats.crossed_example_ts_ns.len() < 5 {
                self.stats.crossed_example_ts_ns.push(ts);
            }
        }
        let top_change = if self.previous_top != Some((bid, ask)) {
            self.previous_top = Some((bid, ask));
            // An initially empty book has no BBO change.
            if self.stats.batches == 1 && bid.is_none() && ask.is_none() {
                None
            } else {
                self.stats.top_rows += 1;
                Some(Top {
                    phase: phase.clone(),
                    ts_ns: ts,
                    seq,
                    bid,
                    ask,
                    crossed,
                })
            }
        } else {
            None
        };
        let limit = next_ts.map_or(ts, |n| n.saturating_sub(1));
        let snapshots = self
            .next_snapshot
            .filter(|&tick| tick <= limit)
            .map(|tick| {
                let count = ((i128::from(limit) - i128::from(tick))
                    / i128::from(self.options.snapshot_ns)
                    + 1) as u64;
                self.next_snapshot = i64::try_from(
                    i128::from(tick) + i128::from(self.options.snapshot_ns) * i128::from(count),
                )
                .ok();
                self.stats.snapshot_rows += count;
                SnapshotSpan {
                    phase: phase.clone(),
                    first_ts_ns: tick,
                    step_ns: self.options.snapshot_ns,
                    count,
                    seq,
                    depth: self.depth(self.options.levels),
                }
            });
        Some(Batch {
            ts_ns: ts,
            seq,
            phase,
            top_change,
            snapshots,
        })
    }
    /// Full audit intended for tests/diagnostics, not the hot event path.
    pub fn check_invariants(&self) -> Result<()> {
        let mut visible = 0;
        for (side, levels) in [('B', &self.bids), ('S', &self.asks)] {
            for (&price, level) in levels {
                ensure!(
                    price > 0 && !level.queue.is_empty(),
                    "empty or invalid level"
                );
                let mut sum = 0_i128;
                let mut sum_squared = 0_i128;
                let mut sum_add_ts = 0_i128;
                for (&key, &id) in &level.queue {
                    let o = self
                        .orders
                        .get(&id)
                        .ok_or_else(|| anyhow::anyhow!("missing order"))?;
                    ensure!(
                        o.side == side && o.price == price && o.key == key && o.remaining > 0,
                        "invalid queue entry"
                    );
                    let qty = i128::from(o.remaining);
                    sum += qty;
                    sum_squared += qty * qty;
                    sum_add_ts += qty * i128::from(o.add_ts_ns);
                    visible += 1;
                }
                ensure!(sum == i128::from(level.qty), "level quantity mismatch");
                ensure!(
                    sum_squared == level.sum_qty_squared && sum_add_ts == level.sum_qty_add_ts_ns,
                    "level moment mismatch"
                );
            }
        }
        ensure!(
            visible + self.markets.len() == self.orders.len(),
            "unindexed order"
        );
        for id in &self.markets {
            ensure!(
                self.orders
                    .get(id)
                    .is_some_and(|o| o.price == 0 && o.remaining > 0),
                "invalid market order"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn event(
        seq: u64,
        ts: i64,
        id: u64,
        action: i32,
        side: char,
        price: i64,
        volume: i64,
    ) -> Event {
        Event {
            seq,
            symbol: 0,
            side,
            ts_ns: ts,
            order_id: id,
            action,
            price,
            volume,
            trade_id: None,
            trade_price: None,
            system: None,
            flags: 0,
            line: seq + 1,
        }
    }
    fn book() -> Book {
        Book::new(Options {
            levels: 2,
            snapshot_ns: 10,
            reference_ts_ns: Some(0),
        })
        .unwrap()
    }
    #[test]
    fn queue_partial_full_cancel_and_mismatch() {
        let mut b = book();
        for (seq, id, qty) in [(1, 1, 10), (2, 2, 20), (3, 3, 30)] {
            b.apply(&event(seq, 0, id, 1, 'B', 100, qty)).unwrap();
        }
        assert_eq!(
            b.queue_position(3),
            Some(QueuePosition {
                volume_ahead: 30,
                orders_ahead: 2
            })
        );
        b.apply(&event(4, 0, 1, 2, 'B', 100, 4)).unwrap();
        assert_eq!(b.queue_position(3).unwrap().volume_ahead, 26);
        b.apply(&event(5, 0, 2, 0, 'B', 100, 19)).unwrap();
        assert_eq!(
            b.queue_position(3),
            Some(QueuePosition {
                volume_ahead: 6,
                orders_ahead: 1
            })
        );
        b.apply(&event(6, 0, 1, 2, 'B', 100, 6)).unwrap();
        assert_eq!(b.queue_position(3).unwrap().orders_ahead, 0);
        b.check_invariants().unwrap();
        b.finish();
        b.check_invariants().unwrap();
        assert_eq!(
            b.best_bid(),
            Some(Quote {
                price: 100,
                qty: 30,
                count: 1
            })
        );
        assert_eq!(b.stats().cancel_mismatch, 1);
        assert_eq!(b.stats().orders_live, 1);
    }
    #[test]
    fn level_stats_follow_effective_order_mutations() {
        let mut b = book();
        b.apply(&event(1, 0, 1, 1, 'B', 100, 10)).unwrap();
        let added = b.apply(&event(2, 10, 2, 1, 'B', 100, 6)).unwrap();
        let added = added.mutation.unwrap();
        assert_eq!(added.kind, MutationKind::Add);
        assert_eq!(added.before, None);
        assert_eq!(
            added.after,
            Some(OrderState {
                order_id: 2,
                side: 'B',
                price: 100,
                remaining: 6,
                add_ts_ns: 10,
                generation: 2,
            })
        );
        b.check_invariants().unwrap();

        let partial = b.apply(&event(3, 20, 1, 2, 'B', 100, 4)).unwrap();
        assert_eq!(partial.flags, 0);
        let partial = partial.mutation.unwrap();
        assert_eq!(
            partial.kind,
            MutationKind::Fill {
                visible_qty: 4,
                market_qty: 0,
                excess_qty: 0,
            }
        );
        assert_eq!(partial.removed_qty(), 4);
        assert_eq!(partial.pre_touch.bid.unwrap().qty, 16);
        assert_eq!(partial.post_touch.bid.unwrap().qty, 12);
        assert_eq!(partial.before.unwrap().remaining, 10);
        let head = partial.after.unwrap();
        assert_eq!(
            (
                head.order_id,
                head.remaining,
                head.add_ts_ns,
                head.generation
            ),
            (1, 6, 0, 1)
        );
        let level = b.level_stats('B', 100).unwrap();
        assert_eq!(level.head, head);
        assert_eq!(level.quote, partial.post_touch.bid.unwrap());
        assert_eq!(level.quote.count, 2);
        assert_eq!(level.sum_qty_squared, 72);
        assert_eq!(level.sum_qty_add_ts_ns, 60);
        assert_eq!(
            20 - level.sum_qty_add_ts_ns / i128::from(level.quote.qty),
            15
        );
        assert_eq!(
            b.queue_position(2),
            Some(QueuePosition {
                volume_ahead: 6,
                orders_ahead: 1,
            })
        );
        b.check_invariants().unwrap();

        let cancel = b
            .apply(&event(4, 20, 2, 0, 'S', 999, 1))
            .unwrap()
            .mutation
            .unwrap();
        assert_eq!(cancel.kind, MutationKind::Cancel);
        assert_eq!(cancel.removed_qty(), 6);
        assert_eq!(cancel.before, added.after);
        assert_eq!(cancel.after, None);
        assert_eq!(b.stats().cancel_mismatch, 1);
        b.check_invariants().unwrap();

        let replace = b
            .apply(&event(3, 20, 1, 1, 'S', 102, 5))
            .unwrap()
            .mutation
            .unwrap();
        assert_eq!(replace.kind, MutationKind::Replace);
        assert_eq!(replace.before, Some(head));
        assert_eq!(replace.removed_qty(), 6);
        assert_eq!(replace.post_touch.bid, None);
        let level = b.level_stats('S', 102).unwrap();
        assert_eq!(replace.after, Some(level.head));
        assert_eq!((level.head.add_ts_ns, level.head.generation), (20, 5));
        assert_eq!((level.sum_qty_squared, level.sum_qty_add_ts_ns), (25, 100));
        assert!(b.level_stats('B', 100).is_none());
        b.check_invariants().unwrap();

        let overfill = b.apply(&event(5, 20, 1, 2, 'S', 102, 7)).unwrap();
        assert_eq!(overfill.flags, HIDDEN_FILL);
        let overfill = overfill.mutation.unwrap();
        assert_eq!(
            overfill.kind,
            MutationKind::Fill {
                visible_qty: 5,
                market_qty: 0,
                excess_qty: 2,
            }
        );
        assert_eq!(overfill.after, None);
        assert!(b.level_stats('S', 102).is_none());
        b.check_invariants().unwrap();
    }

    #[test]
    fn mutation_distinguishes_market_and_unknown_fills() {
        let mut b = book();
        b.apply(&event(1, 0, 1, 1, 'B', 0, 4)).unwrap();
        assert!(b.level_stats('B', 0).is_none());
        let partial = b.apply(&event(2, 0, 1, 2, 'B', 0, 2)).unwrap();
        assert_eq!(partial.flags, 0);
        let partial = partial.mutation.unwrap();
        assert_eq!(
            partial.kind,
            MutationKind::Fill {
                visible_qty: 0,
                market_qty: 2,
                excess_qty: 0,
            }
        );
        assert_eq!(partial.removed_qty(), 2);
        assert_eq!(partial.pre_touch, partial.post_touch);
        assert_eq!(partial.after.unwrap().remaining, 2);
        let expired = b.apply(&event(3, 10, 1, 2, 'B', 0, 3)).unwrap();
        assert_eq!(expired.completed.unwrap().ts_ns, 0);
        assert_eq!(expired.flags, HIDDEN_FILL);
        let expired = expired.mutation.unwrap();
        assert_eq!(expired.before, None);
        assert_eq!(
            expired.kind,
            MutationKind::Fill {
                visible_qty: 0,
                market_qty: 0,
                excess_qty: 3,
            }
        );
        let cancel = b
            .apply(&event(4, 10, 1, 0, 'B', 0, 3))
            .unwrap()
            .mutation
            .unwrap();
        assert_eq!(cancel.kind, MutationKind::Cancel);
        assert_eq!(cancel.removed_qty(), 0);
        assert_eq!(cancel.after, None);
        assert!(
            b.apply(&event(5, 10, 1, 2, 'B', 0, 0))
                .unwrap()
                .mutation
                .is_none()
        );
        assert_eq!(b.stats().market_unfilled_qty, 2);
        b.check_invariants().unwrap();
    }

    #[test]
    fn transient_cross_and_packet_bbo() {
        let mut b = book();
        b.apply(&event(1, 0, 1, 1, 'S', 100, 10)).unwrap();
        let result = b.apply(&event(2, 10, 2, 1, 'B', 101, 10)).unwrap();
        assert_eq!(
            result
                .completed
                .unwrap()
                .top_change
                .unwrap()
                .ask
                .unwrap()
                .price,
            100
        );
        assert!(b.best_bid().unwrap().price > b.best_ask().unwrap().price);
        assert!(
            b.apply(&event(3, 10, 1, 2, 'S', 100, 10))
                .unwrap()
                .completed
                .is_none()
        );
        b.apply(&event(4, 10, 2, 2, 'B', 101, 10)).unwrap();
        let batch = b.finish().unwrap();
        assert!(batch.top_change.unwrap().bid.is_none());
        assert_eq!(b.stats().crossed_batches, 0);
        b.check_invariants().unwrap();
    }
    #[test]
    fn market_remainder_hidden_and_unknown_fill() {
        let mut b = book();
        b.apply(&event(1, 0, 1, 1, 'B', 0, 10)).unwrap();
        assert!(b.best_bid().is_none());
        assert!(b.queue_position(1).is_none());
        b.apply(&event(2, 0, 1, 2, 'B', 0, 4)).unwrap();
        b.apply(&event(3, 10, 2, 1, 'S', 100, 5)).unwrap();
        assert_eq!(b.stats().market_unfilled, 1);
        assert_eq!(b.stats().market_unfilled_qty, 6);
        let r = b.apply(&event(4, 10, 2, 2, 'S', 100, 8)).unwrap();
        assert_eq!(r.flags, HIDDEN_FILL);
        assert!(b.best_ask().is_none());
        assert_eq!(
            b.apply(&event(5, 10, 2, 2, 'S', 100, 2)).unwrap().flags,
            HIDDEN_FILL
        );
        b.finish();
        b.check_invariants().unwrap();
        assert_eq!(b.stats().hidden_fills, 2);
        assert_eq!(b.stats().hidden_volume, 5);
        assert_eq!(b.stats().orders_live, 0);
    }
    #[test]
    fn crossed_duration_phase_and_regular_asof_snapshots() {
        let mut b = book();
        b.apply(&event(1, 0, 1, 1, 'S', 100, 5)).unwrap();
        b.apply_in_phase(&event(2, 0, 2, 1, 'B', 101, 5), Phase::OpeningAuction)
            .unwrap();
        let batch = b
            .apply(&event(3, 25, 2, 0, 'B', 101, 5))
            .unwrap()
            .completed
            .unwrap();
        assert_eq!(batch.phase, Phase::OpeningAuction);
        assert!(batch.top_change.unwrap().crossed);
        let span = batch.snapshots.unwrap();
        assert_eq!((span.first_ts_ns, span.count, span.step_ns), (0, 3, 10));
        assert_eq!(span.depth.bids[0].qty, 5);
        let last = b.finish().unwrap();
        assert!(last.snapshots.is_none());
        assert!(!last.top_change.unwrap().crossed);
        assert_eq!(b.stats().crossed_batches, 1);
        assert_eq!(b.stats().crossed_duration_ns, 25);
        assert_eq!(b.stats().crossed_at_reference_ts, 1);
        assert_eq!(b.stats().crossed_by_phase["opening_auction"], 1);
        assert_eq!(b.stats().crossed_continuous_batches, 0);
        assert!(b.finish().is_none());
        b.check_invariants().unwrap();
    }
    #[test]
    fn fifo_by_add_seq_empty_invalid_and_invariant_stream() {
        let mut b = book();
        assert!(b.finish().is_none());
        b.check_invariants().unwrap();
        assert!(
            Book::new(Options {
                levels: 0,
                ..Options::default()
            })
            .is_err()
        );
        assert!(
            Book::new(Options {
                snapshot_ns: 0,
                ..Options::default()
            })
            .is_err()
        );
        b.apply(&event(3, 0, 3, 1, 'B', 10, 3)).unwrap();
        b.apply(&event(1, 0, 1, 1, 'B', 10, 1)).unwrap();
        assert_eq!(b.queue_position(3).unwrap().volume_ahead, 1);
        for i in 4..204 {
            let e = event(
                i,
                i as i64,
                i,
                1,
                if i % 2 == 0 { 'B' } else { 'S' },
                20 + (i % 7) as i64,
                10,
            );
            b.apply(&e).unwrap();
            b.check_invariants().unwrap();
            if i % 3 == 0 {
                b.apply(&event(i, i as i64, i - 1, 2, 'B', 0, 4)).unwrap();
                b.check_invariants().unwrap();
            }
            if i % 5 == 0 {
                b.apply(&event(i, i as i64, i - 2, 0, 'B', 0, 6)).unwrap();
                b.check_invariants().unwrap();
            }
        }
        b.apply(&event(205, 205, 99, 9, '?', 0, 0)).unwrap();
        b.finish();
        b.check_invariants().unwrap();
        assert_eq!(b.stats().invalid_events, 1);
        let mut other = event(206, 206, 1, 1, 'B', 1, 1);
        other.symbol = 1;
        assert!(b.apply(&other).is_err());
    }

    #[test]
    fn locked_packets_outside_reference_and_market_eof() {
        let mut b = book();
        b.apply(&event(1, 0, 1, 1, 'B', 100, 10)).unwrap();
        b.apply(&event(2, 0, 2, 1, 'S', 100, 10)).unwrap();
        b.apply(&event(3, 10, 1, 2, 'B', 100, 2)).unwrap();
        b.apply(&event(4, 10, 3, 1, 'B', 0, 5)).unwrap();
        b.finish();
        b.check_invariants().unwrap();
        assert_eq!(b.stats().crossed_batches, 2);
        assert_eq!(b.stats().crossed_outside_reference_ts, 1);
        assert_eq!(b.stats().crossed_duration_ns, 10);
        assert_eq!(b.stats().market_unfilled, 1);
        assert_eq!(b.stats().orders_live, 2);
        assert_eq!(b.best_bid().unwrap().qty, 8);
    }
}
