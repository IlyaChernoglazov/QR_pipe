use crate::{
    Row, bar_ns,
    operators::{AdaptiveEma, Ema, Rolling, TimeWindow},
};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{collections::HashSet, collections::VecDeque, sync::Arc};

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct IdeasClockSpec {
    pub event_ema_half_lives: Vec<u64>,
    pub trade_ema_half_lives: Vec<u64>,
    pub activity_ema_half_lives: Vec<u64>,
    pub time_windows: Vec<String>,
    /// Activity edges "events:lots": each edge is an adaptive EMA clock whose
    /// half-life is the number of packets covering >=events raw events and
    /// >=lots traded lots ending at the current packet.
    pub custom_edges: Vec<String>,
}

impl Default for IdeasClockSpec {
    fn default() -> Self {
        Self {
            event_ema_half_lives: vec![64, 256],
            trade_ema_half_lives: vec![8],
            activity_ema_half_lives: Vec::new(),
            time_windows: vec!["500ms".into(), "2s".into()],
            custom_edges: Vec::new(),
        }
    }
}

const EVENT: [&str; 9] = [
    "mid_ticks",
    "spread_ticks",
    "touch_skew",
    "ofi",
    "print_count",
    "print_qty",
    "signed_print_qty",
    "print_sign",
    "mid_changed",
];
const TRADE: [&str; 3] = ["qty", "signed_qty", "sign"];
const ACTIVITY: [&str; 1] = ["decay_pressure"];
const TIME: usize = EVENT.len() + ACTIVITY.len();
const SUMS: usize = TIME * 2 + 2;
pub(super) type EventSample = [Option<f64>; EVENT.len()];

enum Expr {
    Diff(usize, usize),
    AbsRatio(usize, usize),
    LastMinus(usize, usize),
}

struct Output {
    slot: usize,
    expr: Expr,
}

impl Output {
    fn write(&self, row: &mut Row, last: [Option<f64>; 3]) {
        row.event[self.slot] = match self.expr {
            Expr::Diff(a, b) => row.event[a].zip(row.event[b]).map(|(a, b)| a - b),
            Expr::AbsRatio(a, b) => row.event[a]
                .zip(row.event[b])
                .filter(|&(_, b)| b > 0.0)
                .map(|(a, b)| a.abs() / b),
            Expr::LastMinus(source, slot) => last[source].zip(row.event[slot]).map(|(a, b)| a - b),
        };
    }
}

pub(super) fn column(names: &mut Vec<String>, name: String) -> usize {
    let slot = names.len();
    names.push(format!("ideas_{name}"));
    slot
}

fn expr(names: &mut Vec<String>, output: &mut Vec<Output>, name: String, expr: Expr) {
    output.push(Output {
        slot: column(names, name),
        expr,
    });
}

fn differences<const N: usize>(
    names: &mut Vec<String>,
    output: &mut Vec<Output>,
    prefix: &str,
    sources: &[&str; N],
    windows: &[String],
    slots: &[[usize; N]],
) {
    for (j, slow) in windows.iter().enumerate() {
        for (i, fast) in windows[..j].iter().enumerate() {
            for (source, name) in sources.iter().enumerate() {
                expr(
                    names,
                    output,
                    format!("{prefix}_{name}_diff_{fast}_{slow}"),
                    Expr::Diff(slots[i][source], slots[j][source]),
                );
            }
        }
    }
}

struct EmaPlan<const N: usize> {
    halves: Vec<u64>,
    means: Vec<[usize; N]>,
    std: Option<[usize; N]>,
}

impl<const N: usize> EmaPlan<N> {
    fn compile(
        halves: &[u64],
        label: &str,
        sources: &[&str; N],
        names: &mut Vec<String>,
        output: &mut Vec<Output>,
    ) -> Result<Self> {
        let mut halves = halves.to_vec();
        halves.sort_unstable();
        ensure!(
            !halves.contains(&0) && halves.windows(2).all(|w| w[0] != w[1]),
            "ideas {label} EMA half-lives must be positive and unique"
        );
        let means: Vec<_> = halves
            .iter()
            .map(|w| sources.map(|s| column(names, format!("{label}_{s}_ema_{w}"))))
            .collect();
        let std = halves
            .last()
            .map(|w| sources.map(|s| column(names, format!("{label}_{s}_std_{w}"))));
        let windows: Vec<_> = halves.iter().map(u64::to_string).collect();
        differences(
            names,
            output,
            &format!("{label}_ema"),
            sources,
            &windows,
            &means,
        );
        Ok(Self { halves, means, std })
    }
}

struct Bank<const N: usize>(Vec<[Ema; N]>);

impl<const N: usize> Bank<N> {
    fn new(plan: &EmaPlan<N>) -> Self {
        Self(
            plan.halves
                .iter()
                .map(|&w| std::array::from_fn(|_| Ema::new(w).unwrap()))
                .collect(),
        )
    }

    fn update(&mut self, sample: [Option<f64>; N]) {
        for window in &mut self.0 {
            for (ema, value) in window.iter_mut().zip(sample) {
                if let Some(value) = value {
                    ema.update(value);
                }
            }
        }
    }

    fn write(&self, row: &mut Row, plan: &EmaPlan<N>) {
        for (i, (window, slots)) in self.0.iter().zip(&plan.means).enumerate() {
            for (j, (ema, &slot)) in window.iter().zip(slots).enumerate() {
                if let Some((mean, std)) = ema.value() {
                    row.event[slot] = Some(mean);
                    if i + 1 == self.0.len() {
                        row.event[plan.std.unwrap()[j]] = Some(std);
                    }
                }
            }
        }
    }
}

struct TimePlan {
    width: TimeWindow,
    means: [Option<usize>; TIME],
    counts: [usize; 2],
}

type TimeState = Rolling<(i64, Arc<[f64; SUMS]>), SUMS>;

struct CustomEdgePlan {
    events: u64,
    lots: u64,
    event_mean: [usize; EVENT.len()],
    event_std: [usize; EVENT.len()],
    trade_mean: [usize; TRADE.len() + 1],
    trade_std: [usize; TRADE.len() + 1],
    act_mean: [usize; ACTIVITY.len()],
    act_std: [usize; ACTIVITY.len()],
}

pub(super) struct ClockPlan {
    event: EmaPlan<{ EVENT.len() }>,
    trade: EmaPlan<{ TRADE.len() + 1 }>,
    activity: EmaPlan<{ ACTIVITY.len() }>,
    custom: Vec<CustomEdgePlan>,
    time: Vec<TimePlan>,
    output: Vec<Output>,
}

impl ClockPlan {
    pub(super) fn compile(
        spec: &IdeasClockSpec,
        depth: bool,
        context: bool,
        names: &mut Vec<String>,
    ) -> Result<Self> {
        ensure!(
            depth || spec.activity_ema_half_lives.is_empty(),
            "ideas activity EMA requires [ideas.depth]"
        );
        let mut output = Vec::new();
        let event = EmaPlan::compile(
            &spec.event_ema_half_lives,
            "event",
            &EVENT,
            names,
            &mut output,
        )?;
        let trade_sources = [TRADE[0], TRADE[1], TRADE[2], "abs_signed_qty"];
        let trade = EmaPlan::compile(
            &spec.trade_ema_half_lives,
            "trade",
            &trade_sources,
            names,
            &mut output,
        )?;
        let activity = EmaPlan::compile(
            &spec.activity_ema_half_lives,
            "activity",
            &ACTIVITY,
            names,
            &mut output,
        )?;
        for (&w, slots) in trade.halves.iter().zip(&trade.means) {
            expr(
                names,
                &mut output,
                format!("trade_signed_ema_ratio_{w}"),
                Expr::AbsRatio(slots[1], slots[3]),
            );
            if context {
                for (source, name) in TRADE.iter().enumerate() {
                    expr(
                        names,
                        &mut output,
                        format!("last_print_{name}_minus_trade_ema_{w}"),
                        Expr::LastMinus(source, slots[source]),
                    );
                }
            }
        }
        // custom edges: each "events:lots" edge is an adaptive clock with
        // half-life = current packet count of the minimal covering window.
        let mut edges = Vec::with_capacity(spec.custom_edges.len());
        for value in &spec.custom_edges {
            let (e, v) = value
                .split_once(':')
                .ok_or_else(|| anyhow::anyhow!("custom edge must be 'events:lots'"))?;
            edges.push((e.parse::<u64>()?, v.parse::<u64>()?));
        }
        edges.sort_unstable();
        ensure!(
            edges.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 < w[1].1),
            "custom edges must strictly increase in both events and lots"
        );
        let mut custom = Vec::with_capacity(edges.len());
        let mut event_slots = Vec::with_capacity(edges.len());
        let mut trade_slots = Vec::with_capacity(edges.len());
        let mut act_slots = Vec::with_capacity(edges.len());
        let mut edge_names = Vec::with_capacity(edges.len());
        let trade_sources = [TRADE[0], TRADE[1], TRADE[2], "abs_signed_qty"];
        for &(events, lots) in &edges {
            let label = format!("e{events}v{lots}");
            let event_mean =
                EVENT.map(|s| column(names, format!("{label}_event_{s}_ema")));
            let event_std =
                EVENT.map(|s| column(names, format!("{label}_event_{s}_std")));
            let trade_mean =
                trade_sources.map(|s| column(names, format!("{label}_trade_{s}_ema")));
            let trade_std =
                trade_sources.map(|s| column(names, format!("{label}_trade_{s}_std")));
            let act_mean =
                ACTIVITY.map(|s| column(names, format!("{label}_activity_{s}_ema")));
            let act_std =
                ACTIVITY.map(|s| column(names, format!("{label}_activity_{s}_std")));
            expr(
                names,
                &mut output,
                format!("{label}_trade_signed_ema_ratio"),
                Expr::AbsRatio(trade_mean[1], trade_mean[3]),
            );
            if context {
                for (source, name) in TRADE.iter().enumerate() {
                    expr(
                        names,
                        &mut output,
                        format!("{label}_last_print_{name}_minus_trade_ema"),
                        Expr::LastMinus(source, trade_mean[source]),
                    );
                }
            }
            event_slots.push(event_mean);
            trade_slots.push(trade_mean);
            act_slots.push(act_mean);
            edge_names.push(label);
            custom.push(CustomEdgePlan {
                events,
                lots,
                event_mean,
                event_std,
                trade_mean,
                trade_std,
                act_mean,
                act_std,
            });
        }
        differences(
            names,
            &mut output,
            "custom_event_ema",
            &EVENT,
            &edge_names,
            &event_slots,
        );
        differences(
            names,
            &mut output,
            "custom_trade_ema",
            &trade_sources,
            &edge_names,
            &trade_slots,
        );
        differences(
            names,
            &mut output,
            "custom_activity_ema",
            &ACTIVITY,
            &edge_names,
            &act_slots,
        );
        let sources: [&str; TIME] =
            std::array::from_fn(|i| EVENT.get(i).copied().unwrap_or(ACTIVITY[0]));
        let mut widths: Vec<_> = spec
            .time_windows
            .iter()
            .map(|s| Ok((bar_ns(s)?, s)))
            .collect::<Result<_>>()?;
        widths.sort_unstable_by_key(|&(ns, _)| ns);
        let mut seen = HashSet::new();
        let mut time: Vec<TimePlan> = Vec::new();
        for (ns, label) in &widths {
            ensure!(seen.insert(ns), "duplicate ideas time window");
            let means = std::array::from_fn(|i| {
                (depth || i < EVENT.len())
                    .then(|| column(names, format!("time_{}_mean_{label}", sources[i])))
            });
            for (earlier, (_, fast)) in time.iter().zip(&widths) {
                for (i, source) in sources.iter().enumerate() {
                    if let Some((a, b)) = earlier.means[i].zip(means[i]) {
                        expr(
                            names,
                            &mut output,
                            format!("time_{source}_mean_diff_{fast}_{label}"),
                            Expr::Diff(a, b),
                        );
                    }
                }
            }
            let counts =
                ["events", "trade_rows"].map(|x| column(names, format!("raw_{x}_{label}")));
            time.push(TimePlan {
                width: TimeWindow(*ns),
                means,
                counts,
            });
        }
        Ok(Self {
            event,
            trade,
            activity,
            custom,
            time,
            output,
        })
    }

    pub(super) fn slow_mid_slot(&self) -> Option<usize> {
        self.event.means.last().map(|a| a[0])
    }
}

struct CustomEdge {
    events: u64,
    lots: u64,
    cum_events: u64,
    cum_lots: u64,
    history: VecDeque<(u64, u64)>,
    event: [AdaptiveEma; EVENT.len()],
    trade: [AdaptiveEma; TRADE.len() + 1],
    activity: [AdaptiveEma; ACTIVITY.len()],
}

impl CustomEdge {
    fn new(plan: &CustomEdgePlan) -> Self {
        Self {
            events: plan.events,
            lots: plan.lots,
            cum_events: 0,
            cum_lots: 0,
            history: VecDeque::new(),
            event: std::array::from_fn(|_| AdaptiveEma::default()),
            trade: std::array::from_fn(|_| AdaptiveEma::default()),
            activity: std::array::from_fn(|_| AdaptiveEma::default()),
        }
    }

    /// Push this packet's activity and return the packet count of the minimal
    /// suffix covering both thresholds (the adaptive half-life in packets).
    fn push(&mut self, n_events: u64, volume: u64) -> u64 {
        self.cum_events += n_events;
        self.cum_lots += volume;
        self.history.push_back((n_events, volume));
        while let Some(&(fe, fv)) = self.history.front() {
            if self.cum_events - fe >= self.events && self.cum_lots - fv >= self.lots {
                self.cum_events -= fe;
                self.cum_lots -= fv;
                self.history.pop_front();
            } else {
                break;
            }
        }
        self.history.len() as u64
    }
}

pub(super) struct Clocks {
    event: Bank<{ EVENT.len() }>,
    trade: Bank<{ TRADE.len() + 1 }>,
    activity: Bank<{ ACTIVITY.len() }>,
    custom: Vec<CustomEdge>,
    pending: Vec<(f64, Option<f64>)>,
    time: Vec<TimeState>,
}

impl Clocks {
    pub(super) fn new(plan: &ClockPlan) -> Self {
        Self {
            event: Bank::new(&plan.event),
            trade: Bank::new(&plan.trade),
            activity: Bank::new(&plan.activity),
            custom: plan.custom.iter().map(CustomEdge::new).collect(),
            pending: Vec::new(),
            time: plan.time.iter().map(|_| Rolling::default()).collect(),
        }
    }

    pub(super) fn print(&mut self, qty: f64, sign: Option<f64>) {
        let signed = sign.map(|s| s * qty);
        self.trade
            .update([Some(qty), signed, sign, signed.map(f64::abs)]);
        self.pending.push((qty, sign));
    }

    pub(super) fn write(
        &mut self,
        plan: &ClockPlan,
        row: &mut Row,
        event: EventSample,
        pressure: Option<f64>,
        trade_rows: u64,
        last: [Option<f64>; 3],
    ) {
        self.event.update(event);
        self.activity.update([pressure]);
        self.event.write(row, &plan.event);
        self.trade.write(row, &plan.trade);
        self.activity.write(row, &plan.activity);
        let pending = std::mem::take(&mut self.pending);
        for (state, spec) in self.custom.iter_mut().zip(&plan.custom) {
            let volume = row.volume.max(0) as u64;
            let w = state.push(row.n_events, volume);
            let n = w as f64;
            for (ema, value) in state.event.iter_mut().zip(event) {
                if let Some(value) = value {
                    ema.update(value, n);
                }
            }
            for &(qty, sign) in &pending {
                let signed = sign.map(|s| s * qty);
                let sample = [Some(qty), signed, sign, signed.map(f64::abs)];
                for (ema, value) in state.trade.iter_mut().zip(sample) {
                    if let Some(value) = value {
                        ema.update(value, n);
                    }
                }
            }
            for (ema, value) in state.activity.iter_mut().zip([pressure]) {
                if let Some(value) = value {
                    ema.update(value, n);
                }
            }
            for (i, ema) in state.event.iter().enumerate() {
                if let Some((mean, std)) = ema.value(w) {
                    row.event[spec.event_mean[i]] = Some(mean);
                    row.event[spec.event_std[i]] = Some(std);
                }
            }
            for (i, ema) in state.trade.iter().enumerate() {
                if let Some((mean, std)) = ema.value(w) {
                    row.event[spec.trade_mean[i]] = Some(mean);
                    row.event[spec.trade_std[i]] = Some(std);
                }
            }
            for (i, ema) in state.activity.iter().enumerate() {
                if let Some((mean, std)) = ema.value(w) {
                    row.event[spec.act_mean[i]] = Some(mean);
                    row.event[spec.act_std[i]] = Some(std);
                }
            }
        }
        if !self.time.is_empty() {
            let mut sample = [0.0; SUMS];
            for (i, value) in event.into_iter().chain([pressure]).enumerate() {
                if let Some(value) = value.filter(|v| v.is_finite()) {
                    sample[i] = value;
                    sample[i + TIME] = 1.0;
                }
            }
            sample[SUMS - 2] = row.n_events as f64;
            sample[SUMS - 1] = trade_rows as f64;
            self.write_time(plan, row, Arc::new(sample));
        }
        for output in &plan.output {
            output.write(row, last);
        }
    }

    fn write_time(&mut self, plan: &ClockPlan, row: &mut Row, sample: Arc<[f64; SUMS]>) {
        for (state, spec) in self.time.iter_mut().zip(&plan.time) {
            while state
                .rows
                .front()
                .is_some_and(|(ts, _)| spec.width.expired_closed(row.ts_ns, *ts))
            {
                state.pop(|(_, sample)| **sample);
            }
            if state.rows.is_empty() {
                state.sums.fill(0.0);
            }
            state.push((row.ts_ns, Arc::clone(&sample)), *sample);
            for (i, slot) in spec
                .means
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.map(|s| (i, s)))
            {
                let count = state.sums[i + TIME];
                row.event[slot] = (count > 0.0).then(|| state.sums[i] / count);
            }
            for (i, &slot) in spec.counts.iter().enumerate() {
                row.event[slot] = Some(state.sums[SUMS - 2 + i]);
            }
        }
    }
}
