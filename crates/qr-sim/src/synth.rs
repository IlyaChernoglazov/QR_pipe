//! `qr synth`: synthetic raw_events store for market "synth".
//!
//! Efficient price is a Gaussian random walk in ticks. The book is one
//! background resting order per side forming a `spread_ticks`-tick spread around the
//! current tick cell; when the walk crosses a cell boundary the background
//! orders are cancelled and re-added at the new levels. Poisson takers hit
//! the opposite side; with probability `theta` a taker is informed about
//! the price `horizon_s` ahead. Everything is deterministic given `seed`,
//! so simulated fill markouts must show adverse selection growing with
//! `theta` and plateauing at the information horizon.
use anyhow::{Context, Result, ensure};
use chrono::NaiveDate;
use qr_core::{Event, Symbols};
use serde::{Deserialize, Serialize};
use std::path::Path;

const SECOND: i64 = 1_000_000_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SynthParams {
    pub seed: u64,
    pub days: u32,
    pub start_date: String,
    pub market: String,
    pub symbol: String,
    /// Session length in seconds, starting at 10:00 MSK.
    pub session_s: i64,
    pub dt_ms: i64,
    /// Fixed-point tick (1e8 scale; 100_000 = 0.001).
    pub tick: i64,
    pub p0: f64,
    pub sigma_ticks_per_sqrt_s: f64,
    pub taker_rate_hz: f64,
    /// Share of takers that see the price `horizon_s` ahead.
    pub theta: f64,
    /// Information horizon in seconds.
    pub horizon_s: f64,
    pub taker_qty: i64,
    pub level_qty: i64,
    /// Book spread in ticks: ask = bid + spread_ticks*tick. Must be >= 2 so
    /// that a cell crossing can never execute orders resting at the touch
    /// (a 1-tick book mechanically picks them off on every crossing).
    pub spread_ticks: i64,
}
impl Default for SynthParams {
    fn default() -> Self {
        Self {
            seed: 1,
            days: 1,
            start_date: "2024-01-08".into(),
            market: "synth".into(),
            symbol: "SYN".into(),
            session_s: 14_400,
            dt_ms: 10,
            tick: 100_000,
            p0: 11.7,
            sigma_ticks_per_sqrt_s: 0.4,
            taker_rate_hz: 1.5,
            theta: 0.0,
            horizon_s: 5.0,
            taker_qty: 5,
            level_qty: 200,
            spread_ticks: 2,
        }
    }
}

/// splitmix64 + Box-Muller; deterministic across platforms.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn midnight(day: NaiveDate) -> i64 {
    day.and_hms_opt(0, 0, 0)
        .unwrap()
        .and_utc()
        .timestamp_nanos_opt()
        .unwrap()
        - 10_800 * SECOND
}

pub fn generate(out: &Path, p: &SynthParams) -> Result<u64> {
    let start: NaiveDate = p.start_date.parse().context("invalid start_date")?;
    ensure!(
        matches!(p.market.as_str(), "stock" | "fx" | "futures" | "synth"),
        "invalid market"
    );
    ensure!(
        p.days > 0
            && p.session_s > 0
            && p.dt_ms > 0
            && p.tick > 0
            && p.p0 > 0.0
            && p.sigma_ticks_per_sqrt_s >= 0.0
            && p.taker_rate_hz >= 0.0
            && (0.0..=1.0).contains(&p.theta)
            && p.horizon_s > 0.0
            && p.taker_qty > 0
            && p.level_qty > p.taker_qty
            && p.spread_ticks >= 2,
        "invalid synth params"
    );
    let dt_ns = p.dt_ms * 1_000_000;
    let steps = (p.session_s * 1000 / p.dt_ms) as usize;
    let horizon_steps = (p.horizon_s * 1000.0 / p.dt_ms as f64).round().max(1.0) as usize;
    let sigma_step = p.sigma_ticks_per_sqrt_s * (p.dt_ms as f64 / 1000.0).sqrt();
    let mut total = 0u64;
    for d in 0..p.days {
        let day = start
            .checked_add_signed(chrono::Duration::days(d.into()))
            .unwrap();
        let t0 = midnight(day) + 10 * 3600 * SECOND;
        let mut rng = Rng(p.seed.wrapping_add(d as u64 * 0x9E37_79B9));
        // pre-generate the tick-space walk (lookahead needed for informed)
        let n = steps + horizon_steps + 1;
        let mut path = Vec::with_capacity(n);
        path.push(p.p0 * 1e8 / p.tick as f64);
        for _ in 1..n {
            path.push(path.last().unwrap() + rng.normal() * sigma_step);
        }
        let mut symbols = Symbols::default();
        let sym = symbols.intern(&p.symbol)?;
        let mut sorter = qr_store::Sorter::new(out)?;
        let mut validator = qr_validate::Validator::new(true, &p.market, &day.to_string());
        let mut seq = 0u64;
        let mut emit = |e: &mut Event| {
            seq += 1;
            e.seq = seq;
            e.line = seq;
            e.symbol = sym;
            validator.observe(e, &symbols);
            sorter.push(e.clone(), &symbols)
        };
        let mut next_id = 1u64;
        let mut next_trade = 1u64;
        let cell = |i: usize| (path[i]).floor() as i64;
        let new_order = |next_id: &mut u64| {
            let id = *next_id;
            *next_id += 1;
            id
        };
        let mut bid_id = new_order(&mut next_id);
        let mut ask_id = new_order(&mut next_id);
        let mut prev = cell(0);
        emit(&mut Event {
            seq: 0,
            symbol: 0,
            side: 'B',
            ts_ns: t0,
            order_id: bid_id,
            action: 1,
            price: prev * p.tick,
            volume: p.level_qty,
            trade_id: None,
            trade_price: None,
            system: None,
            flags: 0,
            line: 0,
        })?;
        emit(&mut Event {
            seq: 0,
            symbol: 0,
            side: 'S',
            ts_ns: t0,
            order_id: ask_id,
            action: 1,
            price: (prev + p.spread_ticks) * p.tick,
            volume: p.level_qty,
            trade_id: None,
            trade_price: None,
            system: None,
            flags: 0,
            line: 0,
        })?;
        for i in 1..=steps {
            let ts = t0 + i as i64 * dt_ns;
            let c = cell(i);
            if c != prev {
                for (id, side, px) in [
                    (bid_id, 'B', prev * p.tick),
                    (ask_id, 'S', (prev + p.spread_ticks) * p.tick),
                ] {
                    emit(&mut Event {
                        seq: 0,
                        symbol: 0,
                        side,
                        ts_ns: ts,
                        order_id: id,
                        action: 0,
                        price: px,
                        volume: p.level_qty,
                        trade_id: None,
                        trade_price: None,
                        system: None,
                        flags: 0,
                        line: 0,
                    })?;
                }
                bid_id = new_order(&mut next_id);
                ask_id = new_order(&mut next_id);
                emit(&mut Event {
                    seq: 0,
                    symbol: 0,
                    side: 'B',
                    ts_ns: ts,
                    order_id: bid_id,
                    action: 1,
                    price: c * p.tick,
                    volume: p.level_qty,
                    trade_id: None,
                    trade_price: None,
                    system: None,
                    flags: 0,
                    line: 0,
                })?;
                emit(&mut Event {
                    seq: 0,
                    symbol: 0,
                    side: 'S',
                    ts_ns: ts,
                    order_id: ask_id,
                    action: 1,
                    price: (c + p.spread_ticks) * p.tick,
                    volume: p.level_qty,
                    trade_id: None,
                    trade_price: None,
                    system: None,
                    flags: 0,
                    line: 0,
                })?;
                prev = c;
            }
            if rng.uniform() < p.taker_rate_hz * p.dt_ms as f64 / 1000.0 {
                let side = if rng.uniform() < p.theta {
                    let d = path[i + horizon_steps] - path[i];
                    if d > 0.0 {
                        'B'
                    } else if d < 0.0 {
                        'S'
                    } else if rng.uniform() < 0.5 {
                        'B'
                    } else {
                        'S'
                    }
                } else if rng.uniform() < 0.5 {
                    'B'
                } else {
                    'S'
                };
                // buy taker lifts the background ask, sell taker hits the bid
                let (resting_id, resting_side, px) = if side == 'B' {
                    (ask_id, 'S', (prev + p.spread_ticks) * p.tick)
                } else {
                    (bid_id, 'B', prev * p.tick)
                };
                let aggressor_id = new_order(&mut next_id);
                let trade_id = next_trade;
                next_trade += 1;
                for (order_id, leg_side) in [(resting_id, resting_side), (aggressor_id, side)] {
                    emit(&mut Event {
                        seq: 0,
                        symbol: 0,
                        side: leg_side,
                        ts_ns: ts,
                        order_id,
                        action: 2,
                        price: px,
                        volume: p.taker_qty,
                        trade_id: Some(trade_id),
                        trade_price: Some(px),
                        system: None,
                        flags: 0,
                        line: 0,
                    })?;
                }
                // restore the level: the re-added order joins the queue tail
                emit(&mut Event {
                    seq: 0,
                    symbol: 0,
                    side: resting_side,
                    ts_ns: ts,
                    order_id: resting_id,
                    action: 0,
                    price: px,
                    volume: p.level_qty - p.taker_qty,
                    trade_id: None,
                    trade_price: None,
                    system: None,
                    flags: 0,
                    line: 0,
                })?;
                let refreshed = new_order(&mut next_id);
                emit(&mut Event {
                    seq: 0,
                    symbol: 0,
                    side: resting_side,
                    ts_ns: ts,
                    order_id: refreshed,
                    action: 1,
                    price: px,
                    volume: p.level_qty,
                    trade_id: None,
                    trade_price: None,
                    system: None,
                    flags: 0,
                    line: 0,
                })?;
                if resting_side == 'S' {
                    ask_id = refreshed;
                } else {
                    bid_id = refreshed;
                }
            }
        }
        validator.finish();
        sorter.write_day(out, &p.market, &day.to_string(), &symbols, &validator)?;
        total += seq;
    }
    std::fs::create_dir_all(out)?;
    std::fs::write(
        out.join("synth_meta.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "params": p,
            "events": total,
        }))?,
    )?;
    Ok(total)
}
