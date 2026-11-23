use crate::{PRICE_SCALE, Row};
use anyhow::{Result, ensure};
use qr_lob::{Book, Depth, Quote};
use serde::Deserialize;

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DepthMode {
    OccupiedRanks,
    #[default]
    TickOffsets,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct IdeasDepthSpec {
    pub mode: DepthMode,
    pub depths: Vec<usize>,
    pub pressure_depth: usize,
    pub decay: f64,
}

impl Default for IdeasDepthSpec {
    fn default() -> Self {
        Self {
            mode: DepthMode::TickOffsets,
            depths: vec![1, 4, 8],
            pressure_depth: 20,
            decay: 0.8,
        }
    }
}

pub(super) struct DepthPlan {
    mode: DepthMode,
    depths: Vec<usize>,
    pressure_depth: usize,
    decay: f64,
    first: usize,
    extent: usize,
}

#[derive(Default, Clone, Copy)]
struct Moments {
    qty: f64,
    price_qty: f64,
}

impl DepthPlan {
    pub(super) fn compile(spec: &IdeasDepthSpec, names: &mut Vec<String>) -> Result<Self> {
        let mut depths = spec.depths.clone();
        depths.sort_unstable();
        ensure!(
            depths.first().is_some_and(|&d| d > 0) && depths.windows(2).all(|d| d[0] != d[1]),
            "ideas depths must be positive and unique"
        );
        ensure!(
            spec.pressure_depth > 0,
            "ideas pressure_depth must be positive"
        );
        ensure!(
            spec.decay > 0.0 && spec.decay <= 1.0,
            "ideas decay must be in (0, 1]"
        );
        let extent = spec.pressure_depth.max(*depths.last().unwrap());
        ensure!(
            extent <= i32::MAX as usize,
            "ideas depth exceeds supported range"
        );
        let first = names.len();
        for depth in &depths {
            for name in [
                "bid_cum_qty",
                "ask_cum_qty",
                "cum_qty",
                "skew",
                "abs_skew",
                "side_vwap_diff_ticks",
            ] {
                names.push(format!("ideas_{name}_{depth}"));
            }
        }
        names.extend(["ideas_decay_imbalance", "ideas_decay_pressure"].map(String::from));
        Ok(Self {
            mode: spec.mode,
            depths,
            pressure_depth: spec.pressure_depth,
            decay: spec.decay,
            first,
            extent,
        })
    }

    fn offsets<'a>(
        &self,
        quotes: &'a [Quote],
        tick: i64,
    ) -> impl Iterator<Item = (usize, &'a Quote)> {
        let mode = self.mode;
        let touch = quotes.first().map_or(0, |q| q.price);
        quotes.iter().enumerate().filter_map(move |(rank, q)| {
            let offset = match mode {
                DepthMode::OccupiedRanks => rank,
                DepthMode::TickOffsets => {
                    let distance = q.price.abs_diff(touch);
                    let tick = tick as u64;
                    if distance % tick != 0 {
                        return None;
                    }
                    usize::try_from(distance / tick).ok()?
                }
            };
            Some((offset, q))
        })
    }

    pub(super) fn write(
        &self,
        row: &mut Row,
        book: &Book,
        top: &Depth,
        tick: i64,
        previous: &mut Option<f64>,
    ) -> Option<f64> {
        let valid = top
            .bids
            .first()
            .zip(top.asks.first())
            .is_some_and(|(b, a)| b.price < a.price);
        if !valid {
            *previous = None;
            return None;
        }
        let extended;
        let levels = match self.mode {
            DepthMode::OccupiedRanks if self.extent <= 5 => top,
            DepthMode::OccupiedRanks => {
                extended = book.depth(self.extent);
                &extended
            }
            DepthMode::TickOffsets => {
                extended = book.depth_within(tick.saturating_mul((self.extent - 1) as i64));
                &extended
            }
        };
        let mut quotes =
            [&levels.bids, &levels.asks].map(|side| self.offsets(side, tick).peekable());
        let mut moments = [Moments::default(); 2];
        let mut weighted = [0.0; 2];
        for (index, &depth) in self.depths.iter().enumerate() {
            for ((iter, moments), weighted) in
                quotes.iter_mut().zip(&mut moments).zip(&mut weighted)
            {
                while iter.peek().is_some_and(|(offset, _)| *offset < depth) {
                    let (offset, q) = iter.next().unwrap();
                    let qty = q.qty as f64;
                    moments.qty += qty;
                    moments.price_qty += (q.price as f64 / PRICE_SCALE as f64) * qty;
                    if offset < self.pressure_depth {
                        *weighted += self.decay.powi(offset as i32) * qty;
                    }
                }
            }
            let [b, a] = moments;
            let skew = b.qty.ln_1p() - a.qty.ln_1p();
            let spread =
                (a.price_qty / a.qty - b.price_qty / b.qty) * (PRICE_SCALE as f64 / tick as f64);
            let slot = self.first + 6 * index;
            row.event[slot..slot + 6].copy_from_slice(
                &[b.qty, a.qty, b.qty + a.qty, skew, skew.abs(), spread].map(Some),
            );
        }
        for (iter, weighted) in quotes.into_iter().zip(&mut weighted) {
            for (offset, q) in iter.take_while(|(offset, _)| *offset < self.pressure_depth) {
                *weighted += self.decay.powi(offset as i32) * q.qty as f64;
            }
        }
        let [bid, ask] = weighted;
        let net = bid - ask;
        let pressure = previous.replace(net).map_or(0.0, |p| net - p);
        let slot = self.first + 6 * self.depths.len();
        row.event[slot] = Some(net / (bid + ask));
        row.event[slot + 1] = Some(pressure);
        Some(pressure)
    }
}
