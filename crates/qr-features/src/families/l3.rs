use crate::{
    Row, bar_ns,
    operators::{Ema, Rolling, TimeWindow},
};
use anyhow::{Context, Result, ensure};
use qr_lob::{Book, Depth, MutationKind, OrderMutation, OrderState, Touch};
use serde::Deserialize;
use std::{collections::HashSet, sync::Arc};

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct L3Spec {
    pub queue_depths: Vec<usize>,
    pub flow_windows: Vec<String>,
    pub packet_ema_half_lives: Vec<u64>,
    pub fleeting_threshold: String,
}

impl Default for L3Spec {
    fn default() -> Self {
        Self {
            queue_depths: vec![1, 2, 5],
            flow_windows: ["10ms", "100ms", "1s", "10s"].map(String::from).into(),
            packet_ema_half_lives: vec![64, 256],
            fleeting_threshold: "10ms".into(),
        }
    }
}

const SIDES: [(&str, char); 2] = [("bid", 'B'), ("ask", 'S')];
const BUCKETS: [&str; 4] = ["touch", "improving", "away", "market"];
const KINDS: [&str; 5] = ["add", "cancel", "fill", "replace_in", "replace_out"];
const TOUCH: usize = 0;
const IMPROVING: usize = 1;
const AWAY: usize = 2;
const MARKET: usize = 3;
const ADD: usize = 0;
const CANCEL: usize = 1;
const FILL: usize = 2;
const REPLACE_IN: usize = 3;
const REPLACE_OUT: usize = 4;
const LIFE: usize = SIDES.len() * BUCKETS.len() * KINDS.len();
const EXCESS: usize = LIFE + SIDES.len() * 3;
const WIDTH: usize = EXCESS + 3;
type Flow = [f64; WIDTH];

const fn slot(side: usize, bucket: usize, kind: usize) -> usize {
    (side * BUCKETS.len() + bucket) * KINDS.len() + kind
}

fn side_index(side: char) -> Option<usize> {
    match side {
        'B' => Some(0),
        'S' => Some(1),
        _ => None,
    }
}

fn bucket(order: OrderState, pre: Touch) -> usize {
    if order.price == 0 {
        return MARKET;
    }
    let (best, bid) = if order.side == 'B' {
        (pre.bid, true)
    } else {
        (pre.ask, false)
    };
    match best {
        None => IMPROVING,
        Some(q) if order.price == q.price => TOUCH,
        Some(q) if (order.price > q.price) == bid => IMPROVING,
        Some(_) => AWAY,
    }
}

#[derive(Clone, Copy)]
enum Metric {
    Qty(usize),
    CancelFill(usize, usize),
    Visible(usize),
    Lifetime(usize),
    Fleeting(usize),
    Ofi(Option<usize>, Option<usize>),
}

impl Metric {
    fn value(self, flow: &Flow) -> Option<f64> {
        let ratio = |num: f64, den: f64| (den > 0.0).then(|| num / den);
        Some(match self {
            Self::Qty(index) => flow[index],
            Self::CancelFill(side, b) => {
                return ratio(flow[slot(side, b, CANCEL)], flow[slot(side, b, FILL)]);
            }
            Self::Visible(side) => (TOUCH..MARKET).map(|b| flow[slot(side, b, FILL)]).sum(),
            Self::Lifetime(side) => {
                let i = LIFE + side * 3;
                return ratio(flow[i + 1], flow[i]);
            }
            Self::Fleeting(side) => {
                let i = LIFE + side * 3;
                return ratio(flow[i + 2], flow[i]);
            }
            Self::Ofi(bucket, kind) => {
                let mut net = 0.0;
                for b in (TOUCH..MARKET).filter(|&b| bucket.is_none_or(|selected| selected == b)) {
                    for k in
                        (ADD..=REPLACE_OUT).filter(|&k| kind.is_none_or(|selected| selected == k))
                    {
                        let diff = flow[slot(0, b, k)] - flow[slot(1, b, k)];
                        net += if matches!(k, ADD | REPLACE_IN) {
                            diff
                        } else {
                            -diff
                        };
                    }
                }
                net
            }
        })
    }
}

pub(crate) struct L3Plan {
    first_column: usize,
    end_column: usize,
    depths: Vec<usize>,
    max_depth: usize,
    fleeting_ns: i64,
    metrics: Vec<Metric>,
    windows: Vec<TimeWindow>,
    half_lives: Vec<u64>,
}

impl L3Plan {
    pub(crate) fn compile(spec: &L3Spec, names: &mut Vec<String>) -> Result<Self> {
        let first_column = names.len();
        let mut depths = spec.queue_depths.clone();
        depths.sort_unstable();
        ensure!(
            !depths.contains(&0) && depths.windows(2).all(|d| d[0] != d[1]),
            "L3 queue depths must be positive unique occupied ranks"
        );
        if depths.first() != Some(&1) {
            depths.insert(0, 1);
        }
        let max_depth = *depths.last().unwrap();
        for rank in &depths {
            for (side, _) in SIDES {
                for metric in [
                    "count",
                    "mean_size",
                    "hhi",
                    "head_age_ns",
                    "weighted_age_ns",
                ] {
                    names.push(format!("l3_{side}_queue_{metric}_{rank}"));
                }
            }
        }

        let mut columns = Vec::new();
        for (side, (name, _)) in SIDES.into_iter().enumerate() {
            for (b, bucket) in BUCKETS.into_iter().enumerate() {
                for (k, kind) in KINDS.into_iter().enumerate() {
                    columns.push((
                        format!("{name}_{bucket}_{kind}_qty"),
                        Metric::Qty(slot(side, b, k)),
                    ));
                }
                columns.push((
                    format!("{name}_{bucket}_cancel_fill_ratio"),
                    Metric::CancelFill(side, b),
                ));
            }
            columns.extend([
                (format!("{name}_visible_fill_qty"), Metric::Visible(side)),
                (
                    format!("{name}_excess_fill_qty"),
                    Metric::Qty(EXCESS + side),
                ),
                (
                    format!("{name}_cancel_lifetime_mean_ns"),
                    Metric::Lifetime(side),
                ),
                (
                    format!("{name}_cancel_fleeting_share"),
                    Metric::Fleeting(side),
                ),
            ]);
        }
        columns.push((
            "unknown_side_excess_fill_qty".into(),
            Metric::Qty(EXCESS + 2),
        ));
        for (b, name) in BUCKETS[..MARKET].iter().enumerate() {
            columns.push((format!("ofi_{name}"), Metric::Ofi(Some(b), None)));
        }
        for (k, kind) in KINDS.into_iter().enumerate() {
            columns.push((format!("ofi_{kind}"), Metric::Ofi(None, Some(k))));
        }
        columns.push(("ofi".into(), Metric::Ofi(None, None)));

        let mut add_names = |suffix: &str| {
            names.extend(columns.iter().map(|(name, _)| format!("l3_{name}{suffix}")));
        };
        add_names("");
        let mut seen = HashSet::new();
        let mut windows = Vec::new();
        for value in &spec.flow_windows {
            let width = bar_ns(value).with_context(|| format!("invalid L3 flow window {value}"))?;
            ensure!(seen.insert(width), "duplicate L3 flow window");
            windows.push(TimeWindow(width));
            add_names(&format!("_{value}"));
        }
        let mut seen = HashSet::new();
        for &half_life in &spec.packet_ema_half_lives {
            ensure!(
                half_life > 0 && seen.insert(half_life),
                "L3 EMA half-lives must be positive and unique"
            );
            add_names(&format!("_ema_{half_life}"));
        }
        Ok(Self {
            first_column,
            end_column: names.len(),
            depths,
            max_depth,
            fleeting_ns: bar_ns(&spec.fleeting_threshold)
                .context("invalid L3 fleeting_threshold")?,
            metrics: columns.into_iter().map(|(_, metric)| metric).collect(),
            windows,
            half_lives: spec.packet_ema_half_lives.clone(),
        })
    }
}

type Window = (TimeWindow, Rolling<(i64, Arc<Flow>), WIDTH>);

pub(crate) struct L3 {
    plan: Arc<L3Plan>,
    packet: Box<Flow>,
    windows: Vec<Window>,
    emas: Vec<[Ema; WIDTH]>,
}

impl L3 {
    pub(crate) fn new(plan: &Arc<L3Plan>) -> Self {
        Self {
            plan: Arc::clone(plan),
            packet: Box::new([0.0; WIDTH]),
            windows: plan
                .windows
                .iter()
                .map(|&width| (width, Rolling::default()))
                .collect(),
            emas: plan
                .half_lives
                .iter()
                .map(|&half| std::array::from_fn(|_| Ema::new(half).unwrap()))
                .collect(),
        }
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new(&self.plan);
    }

    pub(crate) fn observe(&mut self, ts: i64, reported_side: char, mutation: OrderMutation) {
        let mut change = |order: OrderState, kind, qty: i64| {
            let side = side_index(order.side).expect("book order side");
            let b = bucket(order, mutation.pre_touch);
            self.packet[slot(side, b, kind)] += qty as f64;
        };
        match mutation.kind {
            MutationKind::Add => {
                let order = mutation.after.expect("applied add");
                change(order, ADD, order.remaining);
            }
            MutationKind::Replace => {
                let before = mutation.before.expect("replaced order");
                let after = mutation.after.expect("replacement order");
                change(before, REPLACE_OUT, before.remaining);
                change(after, REPLACE_IN, after.remaining);
            }
            MutationKind::Cancel => {
                if let Some(order) = mutation.before {
                    change(order, CANCEL, order.remaining);
                    let age = i128::from(ts) - i128::from(order.add_ts_ns);
                    let i = LIFE + side_index(order.side).expect("book order side") * 3;
                    self.packet[i] += 1.0;
                    self.packet[i + 1] += age as f64;
                    self.packet[i + 2] += f64::from(age <= i128::from(self.plan.fleeting_ns));
                }
            }
            MutationKind::Fill {
                visible_qty,
                market_qty,
                excess_qty,
            } => {
                if let Some(order) = mutation.before {
                    change(order, FILL, visible_qty + market_qty);
                }
                let side = mutation.before.map_or(reported_side, |order| order.side);
                self.packet[EXCESS + side_index(side).unwrap_or(2)] += excess_qty as f64;
            }
        }
    }

    pub(crate) fn close_packet(&mut self, row: &mut Row, book: &Book, depth: &Depth) {
        let deeper;
        let depth = if self.plan.max_depth > 5 {
            deeper = book.depth(self.plan.max_depth);
            &deeper
        } else {
            depth
        };
        row.event.resize(self.plan.end_column, None);
        let mut out = row.event[self.plan.first_column..].iter_mut();
        for &rank in &self.plan.depths {
            for ((_, side), levels) in SIDES.into_iter().zip([&depth.bids, &depth.asks]) {
                let stats = levels
                    .get(rank - 1)
                    .and_then(|quote| book.level_stats(side, quote.price));
                let values = stats.map_or([None; 5], |stats| {
                    let qty = stats.quote.qty as f64;
                    let count = stats.quote.count as f64;
                    let age_sum = i128::from(row.ts_ns) * i128::from(stats.quote.qty)
                        - stats.sum_qty_add_ts_ns;
                    [
                        Some(count),
                        Some(qty / count),
                        Some(stats.sum_qty_squared as f64 / (qty * qty)),
                        Some((i128::from(row.ts_ns) - i128::from(stats.head.add_ts_ns)) as f64),
                        Some(age_sum as f64 / qty),
                    ]
                });
                for value in values {
                    *out.next().unwrap() = value;
                }
            }
        }
        let mut write = |flow: Option<&Flow>| {
            for &metric in &self.plan.metrics {
                *out.next().unwrap() = flow.and_then(|flow| metric.value(flow));
            }
        };
        write(Some(&self.packet));
        let sample = (!self.windows.is_empty() && self.packet.iter().any(|&x| x != 0.0))
            .then(|| Arc::new(*self.packet));
        for (width, history) in &mut self.windows {
            while history
                .rows
                .front()
                .is_some_and(|(ts, _)| width.expired(row.ts_ns, *ts))
            {
                history.pop(|(_, flow)| **flow);
            }
            if history.rows.is_empty() {
                history.sums = [0.0; WIDTH];
            }
            if let Some(flow) = &sample {
                history.push((row.ts_ns, Arc::clone(flow)), **flow);
            }
            write(Some(&history.sums));
        }
        for emas in &mut self.emas {
            let mut means = [0.0; WIDTH];
            let mut ready = true;
            for ((ema, &value), mean) in emas.iter_mut().zip(self.packet.iter()).zip(&mut means) {
                if let Some((value, _)) = ema.update(value) {
                    *mean = value;
                } else {
                    ready = false;
                }
            }
            write(ready.then_some(&means));
        }
        debug_assert!(out.next().is_none());
        self.packet.fill(0.0);
    }
}
