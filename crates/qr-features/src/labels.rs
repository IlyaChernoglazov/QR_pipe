use crate::Row;
use anyhow::{Result, ensure};
use arrow_array::{
    ArrayRef, Float64Array, Int16Array, RecordBatch, StringArray, TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use parquet::{arrow::ArrowWriter, basic::Compression, file::properties::WriterProperties};
use qr_core::SpecMap;
use serde::Deserialize;
use std::{collections::HashSet, fs::File, path::Path, sync::Arc};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MidAsOfSpec {
    pub asof_horizons: Vec<String>,
    pub direction_dead_zone_ticks: Option<f64>,
}

impl MidAsOfSpec {
    pub(crate) fn compile(&self) -> Result<Vec<LabelKind>> {
        ensure!(
            !self.asof_horizons.is_empty(),
            "labels require asof_horizons"
        );
        ensure!(
            self.direction_dead_zone_ticks
                .is_none_or(|d| d.is_finite() && d >= 0.0),
            "direction_dead_zone_ticks must be finite and nonnegative"
        );
        let mut seen = HashSet::new();
        self.asof_horizons
            .iter()
            .map(|horizon| {
                let ns = crate::bar_ns(horizon)?;
                ensure!(seen.insert(ns), "duplicate MidAsOf horizon: {horizon}");
                Ok(LabelKind::MidAsOf {
                    ns,
                    dead_zone: self.direction_dead_zone_ticks,
                })
            })
            .collect()
    }
}

#[derive(Clone)]
pub(crate) enum LabelKind {
    Race { level: usize },
    TripleBarrier {
        ticks: f64,
        lo_ns: i64,
        hi_ns: i64,
        mp: bool,
    },
    TripleBarrierActivity {
        ticks: f64,
        events: i64,
        lots: i64,
        mp: bool,
    },
    DirCal { ns: i64 },
    DirEv { n: i64 },
    Replenish { ns: i64 },
    MidAsOf {
        ns: i64,
        dead_zone: Option<f64>,
    },
    /// Chain of non-overlapping activity windows (i, j1], (j1, j2], ...
    /// where j_k is the first packet accumulating edge_k's events+lots
    /// after the origin packet i. Each window emits a binary "end mid moved
    /// more than `ticks` from start mid" flag and that signed endpoint
    /// difference in ticks (0 inside the dead zone).
    ActivityChain {
        ticks: f64,
        edges: Arc<[(i64, i64)]>,
    },
}

impl LabelKind {
    fn columns(&self) -> Vec<(String, DataType)> {
        match self {
            LabelKind::MidAsOf { ns, dead_zone } => {
                let ms = ns / 1_000_000;
                let mut columns = vec![(format!("y_mid_asof_ticks_{ms}ms"), DataType::Float64)];
                if dead_zone.is_some() {
                    columns.push((format!("y_mid_asof_dir_{ms}ms"), DataType::Int16));
                }
                columns
            }
            LabelKind::Race { level } => vec![
                (format!("y_race_l{level}"), DataType::Int16),
                (format!("y_race_l{level}_ms"), DataType::Float64),
            ],
            LabelKind::TripleBarrier {
                ticks,
                lo_ns,
                hi_ns,
                mp,
            } => {
                let t = *ticks as i64;
                let name = if *lo_ns == 0 {
                    format!("y_tb{t}t_{}ms", hi_ns / 1_000_000)
                } else {
                    format!("y_tb{t}t_{}_{}ms", lo_ns / 1_000_000, hi_ns / 1_000_000)
                };
                let sfx = if *mp { "_mp" } else { "" };
                vec![
                    (format!("{name}{sfx}"), DataType::Int16),
                    (format!("{name}{sfx}_hit_ms"), DataType::Float64),
                ]
            }
            LabelKind::TripleBarrierActivity {
                ticks,
                events,
                lots,
                mp,
            } => {
                let t = *ticks as i64;
                let name = format!("y_tb{t}t_e{events}v{lots}");
                let sfx = if *mp { "_mp" } else { "" };
                vec![
                    (format!("{name}{sfx}"), DataType::Int16),
                    (format!("{name}{sfx}_hit_ms"), DataType::Float64),
                ]
            }
            LabelKind::DirCal { ns } => vec![(format!("y_dir_{}ms", ns / 1_000_000), DataType::Int16)],
            LabelKind::DirEv { n } => vec![(format!("y_direv_{n}"), DataType::Int16)],
            LabelKind::Replenish { ns } => vec![
                (format!("y_repl_bid_{}ms", ns / 1_000_000), DataType::Int16),
                (format!("y_repl_ask_{}ms", ns / 1_000_000), DataType::Int16),
            ],
            LabelKind::ActivityChain { ticks, edges } => {
                let t = *ticks as i64;
                let mut columns = Vec::with_capacity(edges.len() * 2);
                for &(events, lots) in edges.iter() {
                    columns.push((
                        format!("y_move{t}t_e{events}v{lots}"),
                        DataType::Int16,
                    ));
                    columns.push((
                        format!("y_maxt_e{events}v{lots}"),
                        DataType::Float64,
                    ));
                }
                columns
            }
        }
    }
}

pub(crate) fn parse(specs: &[String]) -> Result<Vec<LabelKind>> {
    specs
        .iter()
        .map(|s| -> Result<LabelKind> {
            let parts: Vec<&str> = s.split(':').collect();
            Ok(match parts.as_slice() {
                ["race1"] => LabelKind::Race { level: 1 },
                ["race2"] => LabelKind::Race { level: 2 },
                ["tb", k, "act", e, v] => tb_act_kind(k, e, v, false)?,
                ["tb", k, "act", e, v, flag] => {
                    ensure!(*flag == "mp", "tb flag must be 'mp'");
                    tb_act_kind(k, e, v, true)?
                }
                ["tb", k, t] => tb_kind(k, 0, t, false)?,
                ["tb", k, a, b] if *b == "mp" => tb_kind(k, 0, a, true)?,
                ["tb", k, a, b] => tb_kind(k, crate::bar_ns(a)?, b, false)?,
                ["tb", k, a, b, flag] => {
                    ensure!(*flag == "mp", "tb flag must be 'mp'");
                    tb_kind(k, crate::bar_ns(a)?, b, true)?
                }
                ["dir", t] => LabelKind::DirCal { ns: crate::bar_ns(t)? },
                ["direv", n] => LabelKind::DirEv { n: n.parse()? },
                ["repl", t] => LabelKind::Replenish { ns: crate::bar_ns(t)? },
                ["seg", k, "act", rest @ ..] => seg_kind(k, rest)?,
                _ => anyhow::bail!("invalid label spec '{s}' (race1|race2|tb:k:T[:mp]|tb:k:LO:HI[:mp]|tb:k:act:E:V[:mp]|seg:k:act:E:V[:E:V]*|dir:T|direv:N|repl:T)"),
            })
        })
        .collect()
}

fn tb_act_kind(k: &str, e: &str, v: &str, mp: bool) -> Result<LabelKind> {
    let events: i64 = e.parse()?;
    let lots: i64 = v.parse()?;
    ensure!(
        events > 0 && lots > 0,
        "tb activity edges must be positive"
    );
    Ok(LabelKind::TripleBarrierActivity {
        ticks: k.parse()?,
        events,
        lots,
        mp,
    })
}

fn seg_kind(k: &str, rest: &[&str]) -> Result<LabelKind> {
    ensure!(
        rest.len() >= 2 && rest.len() % 2 == 0,
        "seg needs one or more E:V edge pairs"
    );
    let ticks: f64 = k.parse()?;
    ensure!(
        ticks.is_finite() && ticks > 0.0,
        "seg move threshold must be positive"
    );
    let mut edges = Vec::with_capacity(rest.len() / 2);
    for pair in rest.chunks_exact(2) {
        let events: i64 = pair[0].parse()?;
        let lots: i64 = pair[1].parse()?;
        ensure!(events > 0 && lots > 0, "seg activity edges must be positive");
        edges.push((events, lots));
    }
    ensure!(
        edges
            .windows(2)
            .all(|w| w[0].0 < w[1].0 && w[0].1 < w[1].1),
        "seg edges must strictly increase in both events and lots"
    );
    Ok(LabelKind::ActivityChain {
        ticks,
        edges: edges.into(),
    })
}

fn tb_kind(k: &str, lo_ns: i64, hi: &str, mp: bool) -> Result<LabelKind> {
    let hi_ns = crate::bar_ns(hi)?;
    ensure!(lo_ns < hi_ns, "tb low horizon must be < high horizon");
    Ok(LabelKind::TripleBarrier {
        ticks: k.parse()?,
        lo_ns,
        hi_ns,
        mp,
    })
}

#[derive(Clone, Copy, Default)]
struct Pkt {
    ts: i64,
    seq: u64,
    segment_end: Option<i64>,
    mid: f64,
    mp: f64,
    bp: i64,
    bq: i64,
    ap: i64,
    aq: i64,
    b2p: i64,
    b2q: i64,
    a2p: i64,
    a2q: i64,
    nev: i64,
    vol: i64,
}

struct Sparse {
    log: Vec<Vec<f64>>,
    kind_max: bool,
}
impl Sparse {
    fn build(v: &[f64], kind_max: bool) -> Self {
        let n = v.len();
        let mut log = vec![v.to_vec()];
        let mut len = 1;
        while len * 2 <= n {
            let prev = log.last().unwrap();
            let next: Vec<f64> = (0..=n - 2 * len)
                .map(|i| {
                    let (a, b) = (prev[i], prev[i + len]);
                    if kind_max { a.max(b) } else { a.min(b) }
                })
                .collect();
            log.push(next);
            len *= 2;
        }
        Self { log, kind_max }
    }
    fn range(&self, l: usize, r: usize) -> f64 {
        let k = (r - l).ilog2() as usize;
        let (a, b) = (self.log[k][l], self.log[k][r - (1 << k)]);
        if self.kind_max { a.max(b) } else { a.min(b) }
    }
    /// First index j >= from where the running extreme violates `clean`,
    /// i.e. first j with extreme(from..=j) NOT satisfying clean.
    /// `clean` must hold on empty/prefix ranges monotonically.
    fn first_violation(&self, from: usize, n: usize, clean: impl Fn(f64) -> bool) -> usize {
        let mut pos = from;
        for k in (0..self.log.len()).rev() {
            let len = 1 << k;
            if pos + len <= n && clean(self.range(pos, pos + len)) {
                pos += len;
            }
        }
        pos
    }
}

pub(crate) struct Labels {
    pub(crate) mid_asof: bool,
    kinds: Arc<[LabelKind]>,
    specs: Arc<SpecMap>,
    pkts: Vec<Pkt>,
    symbol: String,
}
impl Labels {
    pub(crate) fn from_plan(
        kinds: Arc<[LabelKind]>,
        spec_map: Arc<SpecMap>,
        mid_asof: bool,
    ) -> Self {
        Self {
            mid_asof,
            kinds,
            specs: spec_map,
            pkts: Vec::new(),
            symbol: String::new(),
        }
    }
    #[cfg(test)]
    fn new(specs: &[String], spec_map: Arc<SpecMap>) -> Result<Self> {
        Ok(Self::from_plan(parse(specs)?.into(), spec_map, false))
    }
    pub(crate) fn push(&mut self, row: &Row) {
        if self.symbol != row.symbol {
            // caller guarantees finish_symbol before symbol change
            self.symbol = row.symbol.clone();
        }
        let conv = |o: Option<i64>, miss: i64| o.unwrap_or(miss);
        self.pkts.push(Pkt {
            ts: row.ts_ns,
            seq: row.packet_seq,
            segment_end: row.label_segment_end,
            mid: row.mid.unwrap_or(f64::NAN),
            mp: row
                .microprice
                .map(|m| m as f64 / qr_core::PRICE_SCALE as f64)
                .unwrap_or(f64::NAN),
            bp: conv(row.bid_px, i64::MAX),
            bq: conv(row.bid_qty, 0),
            ap: conv(row.ask_px, i64::MIN),
            aq: conv(row.ask_qty, 0),
            b2p: conv(row.bid2_px, i64::MAX),
            b2q: conv(row.bid2_qty, 0),
            a2p: conv(row.ask2_px, i64::MIN),
            a2q: conv(row.ask2_qty, 0),
            nev: row.n_events as i64,
            vol: row.volume,
        });
    }
    pub(crate) fn column_specs(kinds: &[LabelKind]) -> Vec<(String, DataType)> {
        kinds.iter().flat_map(LabelKind::columns).collect()
    }
    pub(crate) fn finish_symbol(&mut self, symbol: &str, writer: &mut LabelWriter) -> Result<()> {
        if self.pkts.is_empty() {
            return Ok(());
        }
        let (ts, mut cols) = if self
            .kinds
            .iter()
            .any(|k| !matches!(k, LabelKind::MidAsOf { .. }))
        {
            self.resolve()
        } else {
            (self.pkts.iter().map(|p| p.ts).collect(), Vec::new())
        };
        if self.mid_asof {
            self.resolve_mid_asof(symbol, &mut cols)?;
        }
        writer.write_symbol(symbol, &ts, cols)?;
        if self.mid_asof {
            writer.flush()?;
        }
        self.pkts.clear();
        Ok(())
    }
    fn resolve_mid_asof(&self, symbol: &str, cols: &mut Vec<(String, ArrayRef)>) -> Result<()> {
        let scaled_tick = self.specs.tick(symbol) * qr_core::PRICE_SCALE as f64;
        let tick_units = scaled_tick.round();
        ensure!(
            scaled_tick.is_finite()
                && tick_units >= 1.0
                && tick_units < i64::MAX as f64
                && (scaled_tick - tick_units).abs() <= 1e-6,
            "MidAsOf tick for {symbol} must be positive and representable in fixed-point price units"
        );
        let twice_tick = 2 * i128::from(tick_units as i64);
        for kind in self.kinds.iter() {
            let LabelKind::MidAsOf { ns, dead_zone } = *kind else {
                continue;
            };
            let mut asof = 0;
            let mut coverage = 0;
            let diffs: Vec<_> = self
                .pkts
                .iter()
                .map(|p| {
                    let target = p.ts.checked_add(ns)?;
                    let end = p.segment_end?;
                    if target >= end || !p.mid.is_finite() {
                        return None;
                    }
                    while coverage < self.pkts.len() && self.pkts[coverage].ts < target {
                        coverage += 1;
                    }
                    if self.pkts.get(coverage)?.segment_end != Some(end) {
                        return None;
                    }
                    while asof < self.pkts.len()
                        && (self.pkts[asof].ts, self.pkts[asof].seq) <= (target, u64::MAX)
                    {
                        asof += 1;
                    }
                    let future = &self.pkts[asof - 1];
                    if future.segment_end != Some(end) || !future.mid.is_finite() {
                        return None;
                    }
                    let twice_diff = i128::from(future.bp) + i128::from(future.ap)
                        - i128::from(p.bp)
                        - i128::from(p.ap);
                    Some(twice_diff as f64 / twice_tick as f64)
                })
                .collect();
            let mut names = kind.columns().into_iter().map(|(name, _)| name);
            let directions = dead_zone.map(|dead_zone| {
                diffs
                    .iter()
                    .map(|diff| {
                        diff.map(|diff| {
                            if diff > dead_zone {
                                1
                            } else if diff < -dead_zone {
                                -1
                            } else {
                                0
                            }
                        })
                    })
                    .collect::<Vec<Option<i16>>>()
            });
            cols.push((names.next().unwrap(), Arc::new(Float64Array::from(diffs))));
            if let Some(directions) = directions {
                cols.push((
                    names.next().unwrap(),
                    Arc::new(Int16Array::from(directions)),
                ));
            }
        }
        Ok(())
    }
    fn resolve(&self) -> (Vec<i64>, Vec<(String, ArrayRef)>) {
        let n = self.pkts.len();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        let ts: Vec<i64> = self.pkts.iter().map(|p| p.ts).collect();
        let mid: Vec<f64> = self.pkts.iter().map(|p| p.mid).collect();
        let mpv: Vec<f64> = self.pkts.iter().map(|p| p.mp).collect();
        let bp: Vec<f64> = self
            .pkts
            .iter()
            .map(|p| if p.bp == i64::MAX { f64::INFINITY } else { p.bp as f64 })
            .collect();
        let ap: Vec<f64> = self
            .pkts
            .iter()
            .map(|p| if p.ap == i64::MIN { f64::NEG_INFINITY } else { p.ap as f64 })
            .collect();
        let mid_min = Sparse::build(&mid, false);
        let mid_max = Sparse::build(&mid, true);
        let mp_min = Sparse::build(&mpv, false);
        let mp_max = Sparse::build(&mpv, true);
        let bp_min = Sparse::build(&bp, false);
        let ap_max = Sparse::build(&ap, true);

        // First index j>i where the reference level's queue hits 0 at the same
        // price (level emptied without best price moving yet).
        let zero_after = |refp: &[i64], refq: &[i64]| -> Vec<usize> {
            let mut out = vec![usize::MAX; n];
            let mut i = n;
            while i > 0 {
                i -= 1;
                if refq[i] == 0 {
                    out[i] = i;
                } else if i + 1 < n && refp[i + 1] == refp[i] && out[i + 1] != usize::MAX {
                    out[i] = out[i + 1];
                }
            }
            out
        };
        let z_b1 = zero_after(
            &self.pkts.iter().map(|p| p.bp).collect::<Vec<_>>(),
            &self.pkts.iter().map(|p| p.bq).collect::<Vec<_>>(),
        );
        let z_a1 = zero_after(
            &self.pkts.iter().map(|p| p.ap).collect::<Vec<_>>(),
            &self.pkts.iter().map(|p| p.aq).collect::<Vec<_>>(),
        );
        let z_b2 = zero_after(
            &self.pkts.iter().map(|p| p.b2p).collect::<Vec<_>>(),
            &self.pkts.iter().map(|p| p.b2q).collect::<Vec<_>>(),
        );
        let z_a2 = zero_after(
            &self.pkts.iter().map(|p| p.a2p).collect::<Vec<_>>(),
            &self.pkts.iter().map(|p| p.a2q).collect::<Vec<_>>(),
        );

        let mut label_cols: Vec<(String, ArrayRef)> = Vec::new();
        for kind in self.kinds.iter() {
            match *kind {
                LabelKind::MidAsOf { .. } => {}
                LabelKind::Race { level } => {
                    let (brefp, arefp, zbid, zask) = if level == 1 {
                        (
                            self.pkts.iter().map(|p| p.bp).collect::<Vec<_>>(),
                            self.pkts.iter().map(|p| p.ap).collect::<Vec<_>>(),
                            &z_b1,
                            &z_a1,
                        )
                    } else {
                        (
                            self.pkts.iter().map(|p| p.b2p).collect::<Vec<_>>(),
                            self.pkts.iter().map(|p| p.a2p).collect::<Vec<_>>(),
                            &z_b2,
                            &z_a2,
                        )
                    };
                    let mut lbl = Vec::with_capacity(n);
                    let mut hit = Vec::with_capacity(n);
                    for i in 0..n {
                        let lb = brefp[i];
                        let la = arefp[i];
                        if lb == i64::MAX && la == i64::MIN {
                            lbl.push(None);
                            hit.push(None);
                            continue;
                        }
                        // bid eaten: best bid px < level, or level queue -> 0
                        let j1 = if lb == i64::MAX {
                            n
                        } else {
                            bp_min.first_violation(i + 1, n, |m| m >= lb as f64)
                        };
                        let j2 = if lb != i64::MAX && zbid[i] != usize::MAX && zbid[i] > i {
                            zbid[i]
                        } else {
                            n
                        };
                        let bid_hit = j1.min(j2);
                        let j3 = if la == i64::MIN {
                            n
                        } else {
                            ap_max.first_violation(i + 1, n, |m| m <= la as f64)
                        };
                        let j4 = if la != i64::MIN && zask[i] != usize::MAX && zask[i] > i {
                            zask[i]
                        } else {
                            n
                        };
                        let ask_hit = j3.min(j4);
                        if bid_hit == n && ask_hit == n {
                            lbl.push(None);
                            hit.push(None);
                        } else if ask_hit < bid_hit {
                            lbl.push(Some(1));
                            hit.push(Some((ts[ask_hit] - ts[i]) as f64 / 1e6));
                        } else if bid_hit < ask_hit {
                            lbl.push(Some(0));
                            hit.push(Some((ts[bid_hit] - ts[i]) as f64 / 1e6));
                        } else {
                            lbl.push(None);
                            hit.push(None);
                        }
                    }
                    label_cols.push((
                        format!("y_race_l{level}"),
                        Arc::new(Int16Array::from(lbl)) as ArrayRef,
                    ));
                    label_cols.push((
                        format!("y_race_l{level}_ms"),
                        Arc::new(Float64Array::from(hit)) as ArrayRef,
                    ));
                }
                LabelKind::TripleBarrier {
                    ticks,
                    lo_ns,
                    hi_ns,
                    mp,
                } => {
                    let (px, smin, smax) = if mp {
                        (&mpv, &mp_min, &mp_max)
                    } else {
                        (&mid, &mid_min, &mid_max)
                    };
                    let b = ticks * self.specs.tick(&self.symbol);
                    let mut lbl = Vec::with_capacity(n);
                    let mut hit = Vec::with_capacity(n);
                    for i in 0..n {
                        if !px[i].is_finite() {
                            lbl.push(None);
                            hit.push(None);
                            continue;
                        }
                        let up = px[i] + b;
                        let lo = px[i] - b;
                        // price barriers activate strictly after t + lo_ns
                        let j0 = if lo_ns > 0 {
                            ts.partition_point(|&t| t <= ts[i] + lo_ns).max(i + 1)
                        } else {
                            i + 1
                        };
                        let j_up = smax.first_violation(j0, n, |m| m < up);
                        let j_lo = smin.first_violation(j0, n, |m| m > lo);
                        let j_t = ts.partition_point(|&t| t < ts[i] + hi_ns);
                        let (l, j) = if j_up <= j_lo && j_up < j_t {
                            (Some(1), j_up)
                        } else if j_lo < j_up && j_lo < j_t {
                            (Some(-1), j_lo)
                        } else if j_up == j_lo && j_up < j_t {
                            // both barriers in one packet: use mid direction
                            let d = px[j_up] - px[i];
                            (Some(if d > 0.0 { 1 } else { -1 }), j_up)
                        } else if j_t < n {
                            (Some(0), j_t)
                        } else {
                            (None, n)
                        };
                        lbl.push(l);
                        hit.push((j < n).then(|| (ts[j] - ts[i]) as f64 / 1e6));
                    }
                    let t = ticks as i64;
                    let name = if lo_ns == 0 {
                        format!("y_tb{t}t_{}ms", hi_ns / 1_000_000)
                    } else {
                        format!("y_tb{t}t_{}_{}ms", lo_ns / 1_000_000, hi_ns / 1_000_000)
                    };
                    let sfx = if mp { "_mp" } else { "" };
                    label_cols.push((
                        format!("{name}{sfx}"),
                        Arc::new(Int16Array::from(lbl)) as ArrayRef,
                    ));
                    label_cols.push((
                        format!("{name}{sfx}_hit_ms"),
                        Arc::new(Float64Array::from(hit)) as ArrayRef,
                    ));
                }
                LabelKind::TripleBarrierActivity {
                    ticks,
                    events,
                    lots,
                    mp,
                } => {
                    let (px, smin, smax) = if mp {
                        (&mpv, &mp_min, &mp_max)
                    } else {
                        (&mid, &mid_min, &mid_max)
                    };
                    let b = ticks * self.specs.tick(&self.symbol);
                    let mut cum_ev = Vec::with_capacity(n);
                    let mut cum_vol = Vec::with_capacity(n);
                    let (mut ae, mut av) = (0i64, 0i64);
                    for p in &self.pkts {
                        ae += p.nev;
                        av += p.vol;
                        cum_ev.push(ae);
                        cum_vol.push(av);
                    }
                    let mut lbl = Vec::with_capacity(n);
                    let mut hit = Vec::with_capacity(n);
                    for i in 0..n {
                        if !px[i].is_finite() {
                            lbl.push(None);
                            hit.push(None);
                            continue;
                        }
                        // horizon: first packet where BOTH >= `events` raw events
                        // and >= `lots` traded lots accumulated strictly after i
                        let j_ev =
                            cum_ev.partition_point(|&c| c < cum_ev[i] + events);
                        let j_vl =
                            cum_vol.partition_point(|&c| c < cum_vol[i] + lots);
                        let j_t = j_ev.max(j_vl);
                        let up = px[i] + b;
                        let lo = px[i] - b;
                        let j_up = smax.first_violation(i + 1, n, |m| m < up);
                        let j_lo = smin.first_violation(i + 1, n, |m| m > lo);
                        let (l, j) = if j_up <= j_lo && j_up < j_t {
                            (Some(1), j_up)
                        } else if j_lo < j_up && j_lo < j_t {
                            (Some(-1), j_lo)
                        } else if j_up == j_lo && j_up < j_t {
                            let d = px[j_up] - px[i];
                            (Some(if d > 0.0 { 1 } else { -1 }), j_up)
                        } else if j_t < n {
                            (Some(0), j_t)
                        } else {
                            (None, n)
                        };
                        lbl.push(l);
                        hit.push((j < n).then(|| (ts[j] - ts[i]) as f64 / 1e6));
                    }
                    let t = ticks as i64;
                    let name = format!("y_tb{t}t_e{events}v{lots}");
                    let sfx = if mp { "_mp" } else { "" };
                    label_cols.push((
                        format!("{name}{sfx}"),
                        Arc::new(Int16Array::from(lbl)) as ArrayRef,
                    ));
                    label_cols.push((
                        format!("{name}{sfx}_hit_ms"),
                        Arc::new(Float64Array::from(hit)) as ArrayRef,
                    ));
                }
                LabelKind::DirCal { ns } => {
                    let mut lbl = Vec::with_capacity(n);
                    for i in 0..n {
                        let j = ts.partition_point(|&t| t < ts[i] + ns);
                        lbl.push(if j < n && mid[i].is_finite() && mid[j].is_finite() {
                            let d = mid[j] - mid[i];
                            Some(if d > 0.0 {
                                1
                            } else if d < 0.0 {
                                -1
                            } else {
                                0
                            })
                        } else {
                            None
                        });
                    }
                    label_cols.push((
                        format!("y_dir_{}ms", ns / 1_000_000),
                        Arc::new(Int16Array::from(lbl)) as ArrayRef,
                    ));
                }
                LabelKind::DirEv { n: need } => {
                    let mut cum = Vec::with_capacity(n);
                    let mut acc = 0i64;
                    for p in &self.pkts {
                        acc += p.nev;
                        cum.push(acc);
                    }
                    let mut lbl = Vec::with_capacity(n);
                    for i in 0..n {
                        let j = cum.partition_point(|&c| c < cum[i] + need);
                        lbl.push(if j < n && mid[i].is_finite() && mid[j].is_finite() {
                            let d = mid[j] - mid[i];
                            Some(if d > 0.0 {
                                1
                            } else if d < 0.0 {
                                -1
                            } else {
                                0
                            })
                        } else {
                            None
                        });
                    }
                    label_cols.push((
                        format!("y_direv_{need}"),
                        Arc::new(Int16Array::from(lbl)) as ArrayRef,
                    ));
                }
                LabelKind::Replenish { ns } => {
                    for side in 0..2 {
                        let (refp, refq): (Vec<i64>, Vec<i64>) = if side == 0 {
                            (
                                self.pkts.iter().map(|p| p.bp).collect(),
                                self.pkts.iter().map(|p| p.bq).collect(),
                            )
                        } else {
                            (
                                self.pkts.iter().map(|p| p.ap).collect(),
                                self.pkts.iter().map(|p| p.aq).collect(),
                            )
                        };
                        let mut lbl = Vec::with_capacity(n);
                        for i in 0..n {
                            if refp[i] == i64::MAX || refp[i] == i64::MIN {
                                lbl.push(None);
                                continue;
                            }
                            let mut out = None;
                            let mut j = i + 1;
                            while j < n && ts[j] <= ts[i] + ns && refp[j] == refp[i] {
                                if (refq[j] as f64) < 0.5 * refq[i] as f64 {
                                    out = Some(0);
                                    let mut k = j + 1;
                                    while k < n && ts[k] <= ts[i] + ns && refp[k] == refp[i] {
                                        if refq[k] * 2 >= refq[i] {
                                            out = Some(1);
                                            break;
                                        }
                                        k += 1;
                                    }
                                    break;
                                }
                                j += 1;
                            }
                            lbl.push(out);
                        }
                        let name = if side == 0 {
                            format!("y_repl_bid_{}ms", ns / 1_000_000)
                        } else {
                            format!("y_repl_ask_{}ms", ns / 1_000_000)
                        };
                        label_cols.push((name, Arc::new(Int16Array::from(lbl)) as ArrayRef));
                    }
                }
                LabelKind::ActivityChain {
                    ticks,
                    ref edges,
                } => {
                    let tick = self.specs.tick(&self.symbol);
                    let barrier = ticks * tick;
                    let eps = barrier.abs() * 1e-9;
                    let mut cum_ev = Vec::with_capacity(n);
                    let mut cum_vol = Vec::with_capacity(n);
                    let (mut ae, mut av) = (0i64, 0i64);
                    for p in &self.pkts {
                        ae += p.nev;
                        av += p.vol;
                        cum_ev.push(ae);
                        cum_vol.push(av);
                    }
                    let m = edges.len();
                    let mut moves: Vec<Vec<Option<i16>>> =
                        (0..m).map(|_| Vec::with_capacity(n)).collect();
                    let mut maxts: Vec<Vec<Option<f64>>> =
                        (0..m).map(|_| Vec::with_capacity(n)).collect();
                    for i in 0..n {
                        // window k covers packets (start, end], where `end` is
                        // the first packet accumulating edge k's events+lots
                        // after the origin i, and `start` is the previous
                        // window's end (or i itself). The label is the mid
                        // difference between the window's end and start.
                        let mut start = i;
                        for (k, &(events, lots)) in edges.iter().enumerate() {
                            let j_ev =
                                cum_ev.partition_point(|&c| c < cum_ev[i] + events);
                            let j_vl =
                                cum_vol.partition_point(|&c| c < cum_vol[i] + lots);
                            let end = j_ev.max(j_vl);
                            if end >= n || !mid[start].is_finite() || !mid[end].is_finite() {
                                moves[k].push(None);
                                maxts[k].push(None);
                            } else {
                                // endpoint difference only: anything that
                                // happened inside the window is irrelevant
                                let d = mid[end] - mid[start];
                                let moved = d.abs() > barrier + eps;
                                moves[k].push(Some(moved as i16));
                                maxts[k].push(Some(if moved { d / tick } else { 0.0 }));
                            }
                            start = end;
                        }
                    }
                    let t = ticks as i64;
                    for (k, &(events, lots)) in edges.iter().enumerate() {
                        label_cols.push((
                            format!("y_move{t}t_e{events}v{lots}"),
                            Arc::new(Int16Array::from(moves[k].clone())) as ArrayRef,
                        ));
                        label_cols.push((
                            format!("y_maxt_e{events}v{lots}"),
                            Arc::new(Float64Array::from(maxts[k].clone())) as ArrayRef,
                        ));
                    }
                }
            }
        }
        (ts, label_cols)
    }
}

pub(crate) struct LabelWriter {
    writer: ArrowWriter<File>,
    schema: Arc<Schema>,
}
impl LabelWriter {
    fn flush(&mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }
    pub(crate) fn schema(kinds: &[LabelKind]) -> Arc<Schema> {
        let mut fields = vec![
            Field::new("symbol", DataType::Utf8, false),
            Field::new(
                "ts_ns",
                DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
                false,
            ),
        ];
        for (name, dt) in Labels::column_specs(kinds) {
            fields.push(Field::new(name, dt, true));
        }
        Arc::new(Schema::new(fields))
    }
    pub(crate) fn new(path: &Path, schema: Arc<Schema>) -> Result<Self> {
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(Default::default()))
            .set_max_row_group_size(65_536)
            .build();
        Ok(Self {
            writer: ArrowWriter::try_new(File::create(path)?, schema.clone(), Some(props))?,
            schema,
        })
    }
    fn write_symbol(
        &mut self,
        symbol: &str,
        ts: &[i64],
        mut cols: Vec<(String, ArrayRef)>,
    ) -> Result<()> {
        let n = ts.len();
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(std::iter::repeat(symbol).take(n))),
            Arc::new(
                TimestampNanosecondArray::from_iter_values(ts.iter().copied())
                    .with_timezone("UTC"),
            ),
        ];
        let expected = &self.schema.fields()[2..];
        ensure!(
            cols.len() == expected.len(),
            "label column count mismatch: {} vs {}",
            cols.len(),
            expected.len()
        );
        for ((name, arr), field) in cols.drain(..).zip(expected.iter()) {
            let expect = field.name();
            ensure!(
                &name == expect,
                "label column order mismatch {name} vs {expect}"
            );
            arrays.push(arr);
        }
        self.writer
            .write(&RecordBatch::try_new(self.schema.clone(), arrays)?)?;
        Ok(())
    }
    pub(crate) fn close(self) -> Result<()> {
        self.writer.close()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mid_asof_dead_zone_includes_exact_half_tick() {
        let spec = MidAsOfSpec {
            asof_horizons: vec!["1ms".into()],
            direction_dead_zone_ticks: Some(0.5),
        };
        let mut labels = Labels::from_plan(
            spec.compile().unwrap().into(),
            Arc::new(SpecMap::uniform(0.0003)),
            true,
        );
        for (i, bp) in [100_000, 130_000, 100_000, 130_001, 100_000]
            .into_iter()
            .enumerate()
        {
            labels.pkts.push(Pkt {
                ts: i as i64 * 1_000_000,
                segment_end: Some(10_000_000),
                bp,
                ap: 200_000,
                mid: (bp + 200_000) as f64 / 200_000_000.0,
                ..Pkt::default()
            });
        }
        let mut cols = Vec::new();
        labels.resolve_mid_asof("X", &mut cols).unwrap();
        let ticks = cols[0].1.as_any().downcast_ref::<Float64Array>().unwrap();
        let dirs = cols[1].1.as_any().downcast_ref::<Int16Array>().unwrap();
        assert_eq!(
            dirs.iter().collect::<Vec<_>>(),
            [Some(0), Some(0), Some(1), Some(-1), None]
        );
        assert_eq!((ticks.value(0), ticks.value(1)), (0.5, -0.5));
    }

    fn sparse_lift() {
        // range-max sparse table over [10,11,12,9,13,8]
        let v = [10., 11., 12., 9., 13., 8.];
        let smax = Sparse::build(&v, true);
        let smin = Sparse::build(&v, false);
        // first index >=1 with value >=12.5: idx 2 (12<12.5? no: 12<12.5 -> keep going) -> 4 (13)
        assert_eq!(smax.first_violation(1, 6, |m| m < 12.5), 4);
        // first index >=1 with value <=8.5: idx 5
        assert_eq!(smin.first_violation(1, 6, |m| m > 8.5), 5);
        // no violation => n
        assert_eq!(smax.first_violation(0, 6, |m| m < 100.), 6);
    }

    #[test]
    fn sparse_table_lift() {
        sparse_lift();
    }

    #[test]
    fn parse_specs() {
        let k = parse(&[
            "race1".into(),
            "race2".into(),
            "tb:4:500ms".into(),
            "tb:2:200ms:mp".into(),
            "tb:4:100ms:500ms".into(),
            "tb:4:500ms:1000ms:mp".into(),
            "dir:100ms".into(),
            "direv:50".into(),
            "repl:500ms".into(),
        ])
        .unwrap();
        assert_eq!(k.len(), 9);
        let k = parse(&[
            "tb:2:act:50:5".into(),
            "tb:1:act:200:20:mp".into(),
        ])
        .unwrap();
        assert_eq!(k.len(), 2);
        assert!(parse(&["tb:4".into()]).is_err());
        assert!(parse(&["tb:4:500ms:100ms".into()]).is_err());
        assert!(parse(&["tb:2:act:0:5".into()]).is_err());
        assert!(parse(&["tb:2:act:50".into()]).is_err());
        assert!(parse(&["race3".into()]).is_err());
    }

    fn row(ts: i64, mid: f64, bp: i64, bq: i64, ap: i64, aq: i64) -> Row {
        Row {
            ts_ns: ts * 1_000_000,
            mid: Some(mid),
            bid_px: Some(bp),
            bid_qty: Some(bq),
            ask_px: Some(ap),
            ask_qty: Some(aq),
            ..Row::default()
        }
    }

    fn i16col(cols: &[(String, ArrayRef)], name: &str, i: usize) -> Option<i16> {
        let (n, arr) = cols.iter().find(|(n, _)| n == name).unwrap();
        assert_eq!(n, name);
        arr.as_any()
            .downcast_ref::<Int16Array>()
            .unwrap()
            .iter()
            .nth(i)
            .unwrap()
    }

    #[test]
    fn race_l1_resolution() {
        // bid px drops 100->99 at t3 (bid eaten); ask px rises at t5.
        let mut l = Labels::new(&["race1".into()], Arc::new(SpecMap::uniform(1.0))).unwrap();
        for r in [
            row(0, 100.5, 100, 10, 101, 10),
            row(1, 100.5, 100, 8, 101, 10),
            row(2, 100.5, 100, 8, 101, 10),
            row(3, 99.5, 99, 5, 101, 10),
            row(4, 99.5, 99, 5, 101, 10),
            row(5, 99.5, 99, 5, 102, 10),
        ] {
            l.push(&r);
        }
        let (_, cols) = l.resolve();
        // rows 0,1,2: bid eaten at t3 before ask at t5 => 0
        assert_eq!(i16col(&cols, "y_race_l1", 0), Some(0));
        assert_eq!(i16col(&cols, "y_race_l1", 2), Some(0));
        // rows 3,4: bid at 99 stable; ask rises at t5 => ask eaten => 1
        assert_eq!(i16col(&cols, "y_race_l1", 3), Some(1));
        assert_eq!(i16col(&cols, "y_race_l1", 5), None);
    }

    #[test]
    fn dir_cal_flat_is_zero() {
        // mids flat for 4ms then jump: dir:2ms must give 0 for flat segments.
        let mut l =
            Labels::new(&["dir:2ms".into()], Arc::new(SpecMap::uniform(1.0))).unwrap();
        for r in [
            row(0, 100.0, 100, 10, 101, 10),
            row(1, 100.0, 100, 10, 101, 10),
            row(2, 100.0, 100, 10, 101, 10),
            row(3, 100.0, 100, 10, 101, 10),
            row(4, 101.0, 101, 10, 102, 10),
            row(5, 101.0, 101, 10, 102, 10),
        ] {
            l.push(&r);
        }
        let (_, cols) = l.resolve();
        // row0: first ts >= t0+2ms is row2 (mid 100 == 100) -> 0
        assert_eq!(i16col(&cols, "y_dir_2ms", 0), Some(0));
        // row2: first ts >= t2+2ms is row4 (101 > 100) -> 1
        assert_eq!(i16col(&cols, "y_dir_2ms", 2), Some(1));
        // row3: row5 mid 101 > 100 -> 1
        assert_eq!(i16col(&cols, "y_dir_2ms", 3), Some(1));
        // row5: no future -> None
        assert_eq!(i16col(&cols, "y_dir_2ms", 5), None);
    }

    #[test]
    fn triple_barrier_deferred_window() {
        // tb:2:2ms:4ms — hits before t+2ms are ignored.
        // mids: 100,102,102,100,98 at ms 0..4 (tick=1, barrier +/-2).
        let mut l =
            Labels::new(&["tb:2:2ms:4ms".into()], Arc::new(SpecMap::uniform(1.0))).unwrap();
        for r in [
            row(0, 100.0, 100, 10, 101, 10),
            row(1, 102.0, 102, 10, 103, 10),
            row(2, 102.0, 102, 10, 103, 10),
            row(3, 100.0, 100, 10, 101, 10),
            row(4, 98.0, 98, 10, 99, 10),
            row(5, 100.0, 100, 10, 101, 10),
        ] {
            l.push(&r);
        }
        let (_, cols) = l.resolve();
        // row0: j0 = first ts > 2ms = row3; mid row4=98 <= lo(98) but ts=4ms is
        // exactly the deadline packet (hits must be strictly < t+hi) -> timeout 0
        assert_eq!(i16col(&cols, "y_tb2t_2_4ms", 0), Some(0));
        // row1: barrier up=104 lo=100; j0 = first ts > 3ms = row4 (98<=100) -> -1
        assert_eq!(i16col(&cols, "y_tb2t_2_4ms", 1), Some(-1));
        // row3: up=102,lo=98; j0 = first ts > 5ms = none -> None
        assert_eq!(i16col(&cols, "y_tb2t_2_4ms", 3), None);
    }

    #[test]
    fn triple_barrier_activity_horizon() {
        // tb:2:act:4:3 — horizon is the first packet where both >=4 raw events
        // and >=3 lots accumulated after the origin (tick=1, barrier +/-2).
        let mut l =
            Labels::new(&["tb:2:act:4:3".into()], Arc::new(SpecMap::uniform(1.0)))
                .unwrap();
        for (r, nev, vol) in [
            (row(0, 100.0, 100, 10, 101, 10), 1, 0),
            (row(1, 102.0, 102, 10, 103, 10), 1, 0),
            (row(2, 102.0, 102, 10, 103, 10), 1, 0),
            (row(3, 100.0, 100, 10, 101, 10), 1, 0),
            (row(4, 100.0, 100, 10, 101, 10), 1, 3),
            (row(5, 100.0, 100, 10, 101, 10), 0, 0),
        ] {
            let mut r = r;
            r.n_events = nev;
            r.volume = vol;
            l.push(&r);
        }
        let (_, cols) = l.resolve();
        // row0: up=102 hit at row1, before horizon (row4: ev=4 at row3, lots=3 at row4) -> 1
        assert_eq!(i16col(&cols, "y_tb2t_e4v3", 0), Some(1));
        // row1: up=104 lo=100; mid stays 102/100: lo hit at row3? 100<=100 yes -> -1
        assert_eq!(i16col(&cols, "y_tb2t_e4v3", 1), Some(-1));
        // row3: barriers 102/98 never hit; horizon needs ev>=4 (rows4,5 give 1) -> None
        assert_eq!(i16col(&cols, "y_tb2t_e4v3", 3), None);
        // row4/5: horizon unreachable -> None
        assert_eq!(i16col(&cols, "y_tb2t_e4v3", 5), None);
    }

    #[test]
    fn triple_barrier_semantics() {
        // mids: 0:+0, 1:+0, 2:+4 hits upper barrier(2 ticks*1=2? use ticks=2)
        // barrier: mid_i +/- 2. For i0 mid=100, up=102, lo=98.
        let v = [100., 100., 102., 100., 98.];
        let smin = Sparse::build(&v, false);
        let smax = Sparse::build(&v, true);
        let ts: Vec<i64> = (0..5).map(|i| i * 1_000_000).collect();
        for i in 0..5 {
            let up = v[i] + 2.0;
            let lo = v[i] - 2.0;
            let j_up = smax.first_violation(i + 1, 5, |m| m < up);
            let j_lo = smin.first_violation(i + 1, 5, |m| m > lo);
            let j_t = ts.partition_point(|&t| t < ts[i] + 10_000_000);
            let _ = (j_up, j_lo, j_t);
        }
        // i0: j_up=2 (102>=102), j_lo=4 (98<=98), j_t=5 -> label 1 at j=2
        assert_eq!(smax.first_violation(1, 5, |m| m < 102.), 2);
        assert_eq!(smin.first_violation(1, 5, |m| m > 98.), 4);
    }

    fn f64col(cols: &[(String, ArrayRef)], name: &str, i: usize) -> Option<f64> {
        let (_, arr) = cols.iter().find(|(n, _)| n == name).unwrap();
        arr.as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .iter()
            .nth(i)
            .unwrap()
    }

    #[test]
    fn activity_chain_segments() {
        // seg:1:act:4:3:8:6 — one event and one lot per packet, so edge
        // (4,3) resolves at i+4 and edge (8,6) at i+8. Windows are
        // (i, i+4] and (i+4, i+8]; the label is the mid difference between
        // each window's end and start, dead-zoned at +/-1 tick.
        let mut l = Labels::new(
            &["seg:1:act:4:3:8:6".into()],
            Arc::new(SpecMap::uniform(1.0)),
        )
        .unwrap();
        for (i, mid) in [100., 100., 105., 100., 100., 102., 102., 102., 102., 102.]
            .into_iter()
            .enumerate()
        {
            let mut r = row(i as i64, mid, 100, 10, 101, 10);
            r.n_events = 1;
            r.volume = 1;
            l.push(&r);
        }
        let (_, cols) = l.resolve();
        // row0: seg1 (0,4] spiked to 105 inside but ends at 100 -> 0/0
        assert_eq!(i16col(&cols, "y_move1t_e4v3", 0), Some(0));
        assert_eq!(f64col(&cols, "y_maxt_e4v3", 0), Some(0.0));
        // row0: seg2 (4,8] ends 102 vs start 100 -> +2 ticks
        assert_eq!(i16col(&cols, "y_move1t_e8v6", 0), Some(1));
        assert_eq!(f64col(&cols, "y_maxt_e8v6", 0), Some(2.0));
        // row1: seg1 (1,5] ends 102 vs start 100 -> +2
        assert_eq!(i16col(&cols, "y_move1t_e4v3", 1), Some(1));
        assert_eq!(f64col(&cols, "y_maxt_e4v3", 1), Some(2.0));
        // row1: seg2 (5,9] ends 102 vs start 102 -> 0/0
        assert_eq!(i16col(&cols, "y_move1t_e8v6", 1), Some(0));
        assert_eq!(f64col(&cols, "y_maxt_e8v6", 1), Some(0.0));
        // row2: seg1 (2,6] ends 102 vs start 105 -> -3 ticks
        assert_eq!(i16col(&cols, "y_move1t_e4v3", 2), Some(1));
        assert_eq!(f64col(&cols, "y_maxt_e4v3", 2), Some(-3.0));
        // row2: seg2 horizon i+8=10 is past the day -> None
        assert_eq!(i16col(&cols, "y_move1t_e8v6", 2), None);
        // row5: seg1 (5,9] flat 102 -> 0/0
        assert_eq!(i16col(&cols, "y_move1t_e4v3", 5), Some(0));
        assert_eq!(f64col(&cols, "y_maxt_e4v3", 5), Some(0.0));
        // row8: seg1 horizon i+4=12 unreachable -> None
        assert_eq!(i16col(&cols, "y_move1t_e4v3", 8), None);
        assert_eq!(f64col(&cols, "y_maxt_e4v3", 8), None);
    }
}
