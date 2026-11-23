use super::{
    ideas_clocks::{ClockPlan, Clocks, EventSample, column},
    ideas_depth::DepthPlan,
};
use crate::{PRICE_SCALE, Row, operators::LastMarker};
use anyhow::{Result, ensure};
use chrono::{DateTime, Datelike, TimeDelta, Timelike, Utc};
use qr_core::Event;
use qr_lob::{Book, Depth};
use serde::Deserialize;
use std::{cmp::Ordering, sync::Arc};

pub use super::{
    ideas_clocks::IdeasClockSpec,
    ideas_depth::{DepthMode, IdeasDepthSpec},
};

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct IdeasSpec {
    pub depth: Option<IdeasDepthSpec>,
    pub clocks: Option<IdeasClockSpec>,
    pub context: Option<IdeasContextSpec>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdeasContextSpec {}

const AGES: [&str; 6] = ["print", "buy", "sell", "mid_change", "mid_up", "mid_down"];
const CONTEXT: [&str; 11] = [
    "last_print_qty",
    "last_print_signed_qty",
    "last_print_sign",
    "last_print_vwap",
    "priced_packet_print_vwap",
    "mid_minus_last_vwap_ticks",
    "mid_ema_minus_last_vwap_ticks",
    "print_age_asymmetry_events",
    "print_age_asymmetry_ms",
    "tod",
    "week",
];

pub(crate) struct IdeasPlan {
    depth: Option<DepthPlan>,
    clocks: Option<ClockPlan>,
    context: Option<usize>,
    end: usize,
}

impl IdeasPlan {
    pub(crate) fn compile(spec: &IdeasSpec, names: &mut Vec<String>) -> Result<Self> {
        let depth = spec
            .depth
            .as_ref()
            .map(|spec| DepthPlan::compile(spec, names))
            .transpose()?;
        let clocks = spec
            .clocks
            .as_ref()
            .map(|clocks| {
                ClockPlan::compile(clocks, depth.is_some(), spec.context.is_some(), names)
            })
            .transpose()?;
        let context = spec.context.as_ref().map(|_| {
            let first = names.len();
            for field in CONTEXT {
                column(names, field.into());
            }
            for marker in AGES {
                for unit in ["events", "ms"] {
                    column(names, format!("{marker}_age_{unit}"));
                }
            }
            first
        });
        ensure!(
            depth.is_some() || clocks.is_some() || context.is_some(),
            "[ideas] requires a feature subsection"
        );
        Ok(Self {
            depth,
            clocks,
            context,
            end: names.len(),
        })
    }

    pub(crate) fn uses_prints(&self) -> bool {
        self.clocks.is_some() || self.context.is_some()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Print {
    pub(crate) index: u64,
    pub(crate) qty: i64,
    pub(crate) priced: Option<(i64, i64)>,
    pub(crate) side: Option<char>,
}

impl Print {
    fn values(self) -> [Option<f64>; 3] {
        let sign = match self.side {
            Some('B') => Some(1.0),
            Some('S') => Some(-1.0),
            _ => None,
        };
        [
            Some(self.qty as f64),
            sign.map(|s| s * self.qty as f64),
            sign,
        ]
    }
}

pub(crate) struct Ideas {
    plan: Arc<IdeasPlan>,
    tick: i64,
    clocks: Option<Clocks>,
    segment_events: u64,
    raw_trade_rows: u64,
    prints: Vec<Print>,
    last_print: Option<Print>,
    last_valid_price: Option<i64>,
    marks: [LastMarker<(u64, i64)>; AGES.len()],
    previous_raw_mid: Option<i128>,
    previous_packet_mid: Option<i128>,
    previous_pressure_net: Option<f64>,
}

impl Ideas {
    pub(crate) fn new(plan: &Arc<IdeasPlan>, tick: f64) -> Result<Self> {
        let scaled = tick * PRICE_SCALE as f64;
        let rounded = scaled.round();
        ensure!(
            scaled.is_finite()
                && rounded >= 1.0
                && rounded < i64::MAX as f64
                && (scaled - rounded).abs() <= 1e-6,
            "ideas tick must be positive and representable in fixed-point price units"
        );
        Ok(Self::with_tick(plan, rounded as i64))
    }

    fn with_tick(plan: &Arc<IdeasPlan>, tick: i64) -> Self {
        Self {
            plan: Arc::clone(plan),
            tick,
            clocks: plan.clocks.as_ref().map(Clocks::new),
            segment_events: 0,
            raw_trade_rows: 0,
            prints: Vec::new(),
            last_print: None,
            last_valid_price: None,
            marks: std::array::from_fn(|_| LastMarker::default()),
            previous_raw_mid: None,
            previous_packet_mid: None,
            previous_pressure_net: None,
        }
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::with_tick(&self.plan, self.tick);
    }

    pub(crate) fn uses_prints(&self) -> bool {
        self.plan.uses_prints()
    }

    pub(crate) fn raw(&mut self, event: &Event, mid: Option<i128>) {
        if !self.uses_prints() {
            return;
        }
        self.segment_events += 1;
        self.raw_trade_rows += u64::from(event.action == 2);
        if self.plan.context.is_some() {
            let mark = (self.segment_events, event.ts_ns);
            if let Some((previous, mid)) = self.previous_raw_mid.zip(mid) {
                match mid.cmp(&previous) {
                    Ordering::Greater => {
                        self.marks[3].set(mark);
                        self.marks[4].set(mark);
                    }
                    Ordering::Less => {
                        self.marks[3].set(mark);
                        self.marks[5].set(mark);
                    }
                    Ordering::Equal => {}
                }
            }
            self.previous_raw_mid = mid;
        }
    }

    pub(crate) fn print(&mut self, print: Print) {
        self.prints.push(print);
    }

    pub(crate) fn close_packet(&mut self, row: &mut Row, book: &Book, depth: &Depth) {
        row.event.resize(self.plan.end, None);
        let pressure = self.plan.depth.as_ref().and_then(|plan| {
            plan.write(row, book, depth, self.tick, &mut self.previous_pressure_net)
        });
        let touch = depth
            .bids
            .first()
            .zip(depth.asks.first())
            .filter(|(b, a)| b.price < a.price);
        if !self.uses_prints() {
            return;
        }
        let mut priced_sum = 0.0;
        let mut priced_qty = 0.0;
        let mut signed_print_qty = Some(0.0);
        self.prints.sort_unstable_by_key(|print| print.index);
        for print in self.prints.drain(..) {
            let [qty, signed, sign] = print.values();
            signed_print_qty = signed_print_qty.zip(signed).map(|(sum, x)| sum + x);
            if let Some(clocks) = &mut self.clocks
                && touch.is_some()
            {
                clocks.print(qty.unwrap(), sign);
            }
            if self.plan.context.is_some() {
                let mark = (
                    self.segment_events - (row.n_events - print.index),
                    row.ts_ns,
                );
                self.marks[0].set(mark);
                match sign {
                    Some(1.0) => self.marks[1].set(mark),
                    Some(-1.0) => self.marks[2].set(mark),
                    _ => {}
                }
                self.last_print = Some(print);
                if let Some((price, qty)) = print.priced {
                    self.last_valid_price = Some(price);
                    priced_sum += price as f64 * qty as f64;
                    priced_qty += qty as f64;
                }
            }
        }
        let mid_sum = touch.map(|(b, a)| i128::from(b.price) + i128::from(a.price));
        let mid = mid_sum.map(|sum| sum as f64 / (2.0 * self.tick as f64));
        if let (Some(plan), Some(clocks)) = (&self.plan.clocks, &mut self.clocks) {
            let event: EventSample = touch.map_or([None; 9], |(b, a)| {
                let signed = signed_print_qty;
                let changed = self
                    .previous_packet_mid
                    .zip(mid_sum)
                    .is_some_and(|(a, b)| a != b);
                [
                    mid,
                    Some((a.price - b.price) as f64 / self.tick as f64),
                    Some((b.qty as f64).ln_1p() - (a.qty as f64).ln_1p()),
                    Some(row.ofi as f64),
                    Some(row.n_trades as f64),
                    Some(row.volume as f64),
                    signed,
                    signed.map(|qty| if qty == 0.0 { 0.0 } else { qty.signum() }),
                    Some(f64::from(changed)),
                ]
            });
            let last = self.last_print.map_or([None; 3], Print::values);
            clocks.write(plan, row, event, pressure, self.raw_trade_rows, last);
        }
        self.previous_packet_mid = mid_sum;
        self.raw_trade_rows = 0;
        if let Some(start) = self.plan.context {
            let age = self.marks.each_ref().map(|marker| {
                marker.get().map(|(index, ts)| {
                    [
                        (self.segment_events - index) as f64,
                        (i128::from(row.ts_ns) - i128::from(ts)) as f64 / 1e6,
                    ]
                })
            });
            let asymmetry = |index| {
                age[2]
                    .zip(age[1])
                    .map(|(sell, buy)| f64::ln_1p(sell[index]) - f64::ln_1p(buy[index]))
            };
            let local = DateTime::<Utc>::from_timestamp_nanos(row.ts_ns) + TimeDelta::hours(3);
            let tod = (f64::from(local.num_seconds_from_midnight())
                + f64::from(local.nanosecond()) / 1e9)
                / 86_400.0;
            let week = (f64::from(local.weekday().num_days_from_monday()) + tod) / 7.0;
            let last_price_ticks = self.last_valid_price.map(|p| p as f64 / self.tick as f64);
            let mid_ema = self
                .plan
                .clocks
                .as_ref()
                .and_then(ClockPlan::slow_mid_slot)
                .and_then(|slot| row.event[slot]);
            let [qty, signed, sign] = self.last_print.map_or([None; 3], Print::values);
            let price = self
                .last_print
                .and_then(|print| print.priced)
                .map(|(price, _)| price as f64 / PRICE_SCALE as f64);
            let values = [
                qty,
                signed,
                sign,
                price,
                (priced_qty > 0.0).then(|| priced_sum / priced_qty / PRICE_SCALE as f64),
                mid.zip(last_price_ticks).map(|(a, b)| a - b),
                mid_ema.zip(last_price_ticks).map(|(a, b)| a - b),
                asymmetry(0),
                asymmetry(1),
                Some(tod),
                Some(week),
            ];
            row.event[start..start + CONTEXT.len()].copy_from_slice(&values);
            let (slots, _) = row.event[start + CONTEXT.len()..].as_chunks_mut::<2>();
            for (slots, ages) in slots.iter_mut().zip(age) {
                *slots = ages.map_or([None; 2], |ages| ages.map(Some));
            }
        }
    }
}
