use crate::{
    Row, bar_ns,
    operators::{Ema, Rolling, TimeWindow},
};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{collections::HashSet, sync::Arc};

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct IdeasClockSpec {
    pub event_ema_half_lives: Vec<u64>,
    pub trade_ema_half_lives: Vec<u64>,
    pub activity_ema_half_lives: Vec<u64>,
    pub time_windows: Vec<String>,
}

impl Default for IdeasClockSpec {
    fn default() -> Self {
        Self {
            event_ema_half_lives: vec![64, 256],
            trade_ema_half_lives: vec![8],
            activity_ema_half_lives: Vec::new(),
            time_windows: vec!["500ms".into(), "2s".into()],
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

pub(super) struct ClockPlan {
    event: EmaPlan<{ EVENT.len() }>,
    trade: EmaPlan<{ TRADE.len() + 1 }>,
    activity: EmaPlan<{ ACTIVITY.len() }>,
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
            time,
            output,
        })
    }

    pub(super) fn slow_mid_slot(&self) -> Option<usize> {
        self.event.means.last().map(|a| a[0])
    }
}

pub(super) struct Clocks {
    event: Bank<{ EVENT.len() }>,
    trade: Bank<{ TRADE.len() + 1 }>,
    activity: Bank<{ ACTIVITY.len() }>,
    time: Vec<TimeState>,
}

impl Clocks {
    pub(super) fn new(plan: &ClockPlan) -> Self {
        Self {
            event: Bank::new(&plan.event),
            trade: Bank::new(&plan.trade),
            activity: Bank::new(&plan.activity),
            time: plan.time.iter().map(|_| Rolling::default()).collect(),
        }
    }

    pub(super) fn print(&mut self, qty: f64, sign: Option<f64>) {
        let signed = sign.map(|s| s * qty);
        self.trade
            .update([Some(qty), signed, sign, signed.map(f64::abs)]);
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
