use crate::{Row, PRICE_SCALE};
use anyhow::{ensure, Result};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

const K: usize = 40;
const EV: usize = 0;
const ADD: usize = 1;
const CAN: usize = 2;
const FILL: usize = 3;
const FVOL: usize = 4;
const ADDV: usize = 5;
const CANV: usize = 6;
const ADDB: usize = 7;
const ADDS: usize = 8;
const CANB: usize = 9;
const CANS: usize = 10;
const EVB: usize = 11;
const EVS: usize = 12;
const ADDVB: usize = 13;
const ADDVS: usize = 14;
const CANVB: usize = 15;
const CANVS: usize = 16;
const BUYV: usize = 17;
const SELLV: usize = 18;
const UNKV: usize = 19;
const LARGV: usize = 20;
const CAT: usize = 21;
const HIDV: usize = 22;
const PREM: usize = 23;
const GAP: usize = 24;
const GAP2: usize = 25;
const CLUST: usize = 26;
const OFI: usize = 27;
const OFI5: usize = 28;
const CHG: usize = 29;
const RV: usize = 30;
const ADM: usize = 31;
const SGNP: usize = 32;
const SPR: usize = 33;
const BDEP: usize = 34;
const BREP: usize = 35;
const ADEP: usize = 36;
const AREP: usize = 37;
const FILLB: usize = 38;
const FILLS: usize = 39;

const FEATURES: [&str; 51] = [
    "events_per_ms",
    "adds_per_ms",
    "cancels_per_ms",
    "trades_per_ms",
    "volume_per_ms",
    "packets_per_ms",
    "cancel_to_add",
    "trade_to_event",
    "aggr_vol_share",
    "add_cancel_imb",
    "quote_stuffing",
    "ofi",
    "ofi_l5",
    "trade_imb",
    "event_imb",
    "aggressive_imb",
    "vpin_like",
    "bid_depl_rate",
    "ask_depl_rate",
    "bid_repl_rate",
    "ask_repl_rate",
    "spread_mean_bp",
    "spread_change",
    "microprice_ret_bp",
    "avg_add_size",
    "avg_cancel_size",
    "avg_trade_size",
    "large_vol_share",
    "hidden_fill_share",
    "size_imb",
    "window_ms",
    "gap_mean_ms",
    "gap_std_ms",
    "gap_cv",
    "cluster_share",
    "realized_vol_bp",
    "hl_range_bp",
    "mid_changes",
    "trend_strength",
    "mean_rev",
    "ret_bp",
    "adverse_prem_bp",
    "cancel_after_trade",
    "bid_ask_events",
    "nof_touch",
    "perm_entropy",
    "type_entropy",
    "bin_entropy",
    "n_events",
    "n_lots",
    "n_packets",
];

#[derive(Clone, Copy)]
enum Edge {
    Time(i64),
    Activity(u64, u64),
}
impl Edge {
    fn name(&self) -> String {
        match self {
            Edge::Time(w) => format!("{}ms", w / 1_000_000),
            Edge::Activity(e, v) => format!("e{e}v{v}"),
        }
    }
    fn at_least(&self, other: &Edge) -> bool {
        match (self, other) {
            (Edge::Time(a), Edge::Time(b)) => a > b,
            (Edge::Activity(e1, v1), Edge::Activity(e2, v2)) => {
                e1 >= e2 && v1 >= v2 && (e1 > e2 || v1 > v2)
            }
            _ => false,
        }
    }
}

#[derive(Clone, Copy)]
struct Pm {
    g: u64,
    ts: i64,
    mid: f64,
    mp: f64,
    spr: f64,
    hi: f64,
    lo: f64,
    code3: u8,
    code4: u8,
    v: [f64; K],
}

struct Lookback {
    edge: Edge,
    rows: VecDeque<Pm>,
    sums: [f64; K],
    first_ts: Option<i64>,
    pushed_ev: f64,
    pushed_vol: f64,
}
impl Lookback {
    fn push(&mut self, p: Pm) {
        if self.first_ts.is_none() {
            self.first_ts = Some(p.ts);
        }
        self.pushed_ev += p.v[EV];
        self.pushed_vol += p.v[FVOL];
        for (s, v) in self.sums.iter_mut().zip(p.v.iter()) {
            *s += v;
        }
        self.rows.push_back(p);
    }
    fn complete(&self, ts: i64) -> bool {
        match self.edge {
            Edge::Time(w) => self.first_ts.is_some_and(|t0| ts - t0 >= w),
            Edge::Activity(ne, nv) => {
                self.pushed_ev >= ne as f64 && self.pushed_vol >= nv as f64
            }
        }
    }
    fn evict(&mut self) -> Vec<Pm> {
        let mut out = Vec::new();
        loop {
            let drop_front = match (self.edge, self.rows.front()) {
                (_, None) => false,
                (Edge::Time(w), Some(f)) => {
                    self.rows.back().unwrap().ts - f.ts >= w
                }
                (Edge::Activity(ne, nv), Some(f)) => {
                    self.sums[EV] - f.v[EV] >= ne as f64
                        && self.sums[FVOL] - f.v[FVOL] >= nv as f64
                }
            };
            if !drop_front {
                break;
            }
            let p = self.rows.pop_front().unwrap();
            for (s, v) in self.sums.iter_mut().zip(p.v.iter()) {
                *s -= v;
            }
            out.push(p);
        }
        out
    }
}

fn entropy(counts: &[u64], total: u64) -> Option<f64> {
    if total == 0 {
        return None;
    }
    let t = total as f64;
    let mut h = 0.0;
    for &c in counts {
        if c > 0 {
            let p = c as f64 / t;
            h -= p * p.ln();
        }
    }
    Some(h)
}

fn div(n: f64, d: f64) -> Option<f64> {
    (d != 0.0 && n.is_finite() && d.is_finite()).then(|| n / d)
}

struct Band {
    nominal_ms: Option<f64>,
    rows: VecDeque<Pm>,
    sums: [f64; K],
    pat: [u64; 27],
    b4h: [u64; 16],
    maxq: VecDeque<(u64, f64)>,
    minq: VecDeque<(u64, f64)>,
    cols: Vec<Arc<str>>,
}
impl Band {
    fn push(&mut self, p: Pm) {
        for (s, v) in self.sums.iter_mut().zip(p.v.iter()) {
            *s += v;
        }
        self.pat[p.code3 as usize] += 1;
        self.b4h[p.code4 as usize] += 1;
        if p.hi.is_finite() {
            while self.maxq.back().is_some_and(|&(_, v)| v <= p.hi) {
                self.maxq.pop_back();
            }
            self.maxq.push_back((p.g, p.hi));
        }
        if p.lo.is_finite() {
            while self.minq.back().is_some_and(|&(_, v)| v >= p.lo) {
                self.minq.pop_back();
            }
            self.minq.push_back((p.g, p.lo));
        }
        self.rows.push_back(p);
    }
    fn pop(&mut self) {
        let p = self.rows.pop_front().expect("band eviction order");
        for (s, v) in self.sums.iter_mut().zip(p.v.iter()) {
            *s -= v;
        }
        self.pat[p.code3 as usize] -= 1;
        self.b4h[p.code4 as usize] -= 1;
        if self.maxq.front().is_some_and(|&(g, _)| g == p.g) {
            self.maxq.pop_front();
        }
        if self.minq.front().is_some_and(|&(g, _)| g == p.g) {
            self.minq.pop_front();
        }
    }
    fn emit(&self, out: &mut BTreeMap<Arc<str>, Option<f64>>) {
        let s = &self.sums;
        let npkts = self.rows.len() as f64;
        if self.rows.is_empty() {
            for c in &self.cols {
                out.insert(c.clone(), None);
            }
            return;
        }
        let front = self.rows.front().unwrap();
        let back = self.rows.back().unwrap();
        let span_ms = (back.ts - front.ts).max(0) as f64 / 1e6;
        let dur = self.nominal_ms.unwrap_or(span_ms);
        let mid_e = back.mid;
        let mid_s = front.mid;
        let buy_sell = s[BUYV] + s[SELLV];
        let hi = self.maxq.front().map(|&(_, v)| v).unwrap_or(f64::NAN);
        let lo = self.minq.front().map(|&(_, v)| v).unwrap_or(f64::NAN);
        let gap_mean = div(s[GAP], s[EV]);
        let gap_var = gap_mean.map(|m| (s[GAP2] / s[EV] - m * m).max(0.0));
        let type_counts = [
            s[ADDB] as u64,
            s[ADDS] as u64,
            s[CANB] as u64,
            s[CANS] as u64,
            s[FILLB] as u64,
            s[FILLS] as u64,
        ];
        let values: [Option<f64>; 51] = [
            div(s[EV], dur),
            div(s[ADD], dur),
            div(s[CAN], dur),
            div(s[FILL], dur),
            div(s[FVOL], dur),
            div(npkts, dur),
            div(s[CAN], s[ADD]),
            div(s[FILL], s[EV]),
            div(buy_sell, s[FVOL]),
            div(s[ADD] - s[CAN], s[ADD] + s[CAN]),
            Some((s[ADD] + s[CAN]) / (s[FILL] + 1.0)),
            Some(s[OFI]),
            Some(s[OFI5]),
            div(s[BUYV] - s[SELLV], s[FVOL]),
            div(s[EVB] - s[EVS], s[EV]),
            div(s[BUYV] - s[SELLV], buy_sell),
            div((s[BUYV] - s[SELLV]).abs(), s[FVOL]),
            div(s[BDEP], dur),
            div(s[ADEP], dur),
            div(s[BREP], dur),
            div(s[AREP], dur),
            div(s[SPR], npkts),
            Some(back.spr - front.spr),
            (front.mp > 0.0 && back.mp > 0.0).then(|| (back.mp / front.mp - 1.0) * 1e4),
            div(s[ADDV], s[ADD]),
            div(s[CANV], s[CAN]),
            div(s[FVOL], s[FILL]),
            div(s[LARGV], s[ADDV] + s[CANV]),
            div(s[HIDV], s[FVOL]),
            div(s[ADDVB], s[ADDB])
                .zip(div(s[ADDVS], s[ADDS]))
                .map(|(a, b)| a - b),
            Some(span_ms),
            gap_mean,
            gap_var.map(f64::sqrt),
            gap_mean
                .filter(|&m| m != 0.0)
                .and_then(|m| gap_var.map(|v| v.sqrt() / m)),
            div(s[CLUST], s[EV]),
            (s[RV] >= 0.0).then(|| s[RV].sqrt() * 1e4),
            div((hi - lo) * 1e4, mid_e),
            Some(s[CHG]),
            div((mid_e - mid_s).abs(), s[ADM]),
            div(s[SGNP], npkts),
            (mid_s > 0.0 && mid_e.is_finite()).then(|| (mid_e / mid_s - 1.0) * 1e4),
            div(s[PREM], s[FILL]),
            div(s[CAT], s[CAN]),
            div(s[EVB], s[EVS]),
            div((s[ADDVB] - s[CANVB]) - (s[ADDVS] - s[CANVS]), dur),
            entropy(&self.pat, self.rows.len() as u64),
            entropy(&type_counts, type_counts.iter().sum()),
            entropy(&self.b4h, self.rows.len() as u64),
            Some(s[EV]),
            Some(s[FVOL]),
            Some(npkts),
        ];
        for (c, v) in self.cols.iter().zip(values.iter()) {
            out.insert(c.clone(), *v);
        }
    }
}

pub(crate) struct BandSet {
    lookbacks: Vec<Lookback>,
    bands: Vec<Band>,
    signs: [i8; 4],
    prev_mid: f64,
    n_packets: u64,
}
impl BandSet {
    fn build(edges: Vec<Edge>, prefix: char) -> Self {
        let names: Vec<String> = edges.iter().map(Edge::name).collect();
        let bands = edges
            .iter()
            .enumerate()
            .map(|(i, edge)| {
                let nominal_ms = match (*edge, i.checked_sub(1).map(|j| edges[j])) {
                    (Edge::Time(hi), None) => Some(hi as f64 / 1e6),
                    (Edge::Time(hi), Some(Edge::Time(lo))) => Some((hi - lo) as f64 / 1e6),
                    _ => None,
                };
                let label = if i == 0 {
                    format!("{prefix}_{}", names[i])
                } else {
                    format!("{prefix}_{}_{}", names[i - 1], names[i])
                };
                Band {
                    nominal_ms,
                    rows: VecDeque::new(),
                    sums: [0.0; K],
                    pat: [0; 27],
                    b4h: [0; 16],
                    maxq: VecDeque::new(),
                    minq: VecDeque::new(),
                    cols: FEATURES
                        .iter()
                        .map(|f| Arc::<str>::from(format!("{f}@{label}")))
                        .collect(),
                }
            })
            .collect();
        Self {
            lookbacks: edges
                .into_iter()
                .map(|edge| Lookback {
                    edge,
                    rows: VecDeque::new(),
                    sums: [0.0; K],
                    first_ts: None,
                    pushed_ev: 0.0,
                    pushed_vol: 0.0,
                })
                .collect(),
            bands,
            signs: [0; 4],
            prev_mid: f64::NAN,
            n_packets: 0,
        }
    }
    pub(crate) fn calendar(specs: &[String]) -> Result<Self> {
        let mut edges = Vec::new();
        for spec in specs {
            let edge = Edge::Time(crate::bar_ns(spec)?);
            if let Some(&prev) = edges.last() {
                ensure!(edge.at_least(&prev), "calendar band edges must increase");
            }
            edges.push(edge);
        }
        Ok(Self::build(edges, 'c'))
    }
    pub(crate) fn activity(specs: &[String]) -> Result<Self> {
        let mut edges = Vec::new();
        for spec in specs {
            let (ev, vol) = spec
                .split_once(':')
                .ok_or_else(|| anyhow::anyhow!("activity edge must be 'events:lots'"))?;
            let edge = Edge::Activity(ev.parse()?, vol.parse()?);
            if let Some(&prev) = edges.last() {
                ensure!(edge.at_least(&prev), "activity band edges must increase");
            }
            edges.push(edge);
        }
        Ok(Self::build(edges, 'u'))
    }
    pub(crate) fn names(cal_specs: &[String], act_specs: &[String]) -> Result<Vec<String>> {
        let mut out = Vec::new();
        if !cal_specs.is_empty() {
            let set = Self::calendar(cal_specs)?;
            out.extend(set.bands.iter().flat_map(|b| b.cols.iter().map(|c| c.to_string())));
        }
        if !act_specs.is_empty() {
            let set = Self::activity(act_specs)?;
            out.extend(set.bands.iter().flat_map(|b| b.cols.iter().map(|c| c.to_string())));
        }
        Ok(out)
    }
    fn packet(&mut self, row: &Row) -> Pm {
        let mid = row.mid.unwrap_or(f64::NAN);
        let sign = if mid.is_finite() && self.prev_mid.is_finite() {
            (mid - self.prev_mid).signum() as i8
        } else {
            0
        };
        let prev_sign = self.signs[3];
        self.signs = [self.signs[1], self.signs[2], self.signs[3], sign];
        let code3 =
            ((self.signs[1] + 1) * 9 + (self.signs[2] + 1) * 3 + (self.signs[3] + 1)) as u8;
        let code4 = self
            .signs
            .iter()
            .fold(0u8, |a, &s| (a << 1) | (s > 0) as u8);
        self.prev_mid = mid;
        self.n_packets += 1;
        let spr = match (row.spread, row.mid) {
            (Some(sp), Some(m)) if m > 0.0 => sp as f64 / PRICE_SCALE as f64 / m * 1e4,
            _ => f64::NAN,
        };
        let mut v = [0.0; K];
        v[EV] = row.n_events as f64;
        v[ADD] = (row.bid_adds_n + row.ask_adds_n) as f64;
        v[CAN] = (row.bid_cancels_n + row.ask_cancels_n) as f64;
        v[FILL] = row.n_trades as f64;
        v[FVOL] = row.volume as f64;
        v[ADDV] = (row.bid_adds_vol + row.ask_adds_vol) as f64;
        v[CANV] = (row.bid_cancels_vol + row.ask_cancels_vol) as f64;
        v[ADDB] = row.bid_adds_n as f64;
        v[ADDS] = row.ask_adds_n as f64;
        v[CANB] = row.bid_cancels_n as f64;
        v[CANS] = row.ask_cancels_n as f64;
        v[EVB] = row.events_bid_n as f64;
        v[EVS] = row.events_ask_n as f64;
        v[ADDVB] = row.bid_adds_vol as f64;
        v[ADDVS] = row.ask_adds_vol as f64;
        v[CANVB] = row.bid_cancels_vol as f64;
        v[CANVS] = row.ask_cancels_vol as f64;
        v[BUYV] = row.buy_aggr_volume as f64;
        v[SELLV] = row.sell_aggr_volume as f64;
        v[UNKV] = row.unknown_aggr_volume as f64;
        v[LARGV] = row.large_vol as f64;
        v[CAT] = row.cancels_after_trade_n as f64;
        v[HIDV] = row.hidden_fill_vol as f64;
        v[PREM] = row.prem;
        v[GAP] = row.gap_ns_sum / 1e6;
        v[GAP2] = row.gap_ns_sq / 1e12;
        v[CLUST] = row.clust_events as f64;
        v[OFI] = row.ofi as f64;
        v[OFI5] = row.ofi_l5 as f64;
        v[CHG] = row.n_mid_changes as f64;
        v[RV] = row.realized_var;
        v[ADM] = match (row.mid_first, row.mid_last) {
            (Some(a), Some(b)) => (b - a).abs(),
            _ => 0.0,
        };
        v[SGNP] = (sign * prev_sign) as f64;
        v[SPR] = if spr.is_finite() { spr } else { 0.0 };
        v[BDEP] = row.bid_depl as f64;
        v[BREP] = row.bid_repl as f64;
        v[ADEP] = row.ask_depl as f64;
        v[AREP] = row.ask_repl as f64;
        v[FILLB] = row.fill_bid_n as f64;
        v[FILLS] = row.fill_ask_n as f64;
        Pm {
            g: self.n_packets,
            ts: row.ts_ns,
            mid,
            mp: row
                .microprice
                .map(|m| m as f64 / PRICE_SCALE as f64)
                .unwrap_or(f64::NAN),
            spr,
            hi: row.mid_hi.or(row.mid).unwrap_or(f64::NAN),
            lo: row.mid_lo.or(row.mid).unwrap_or(f64::NAN),
            code3,
            code4,
            v,
        }
    }
    pub(crate) fn complete(&self, ts: i64) -> bool {
        self.lookbacks.iter().all(|l| l.complete(ts))
    }
    pub(crate) fn update(&mut self, row: &mut Row) {
        let p = self.packet(row);
        for lookback in &mut self.lookbacks {
            lookback.push(p);
        }
        self.bands[0].push(p);
        for i in 0..self.lookbacks.len() {
            for evicted in self.lookbacks[i].evict() {
                self.bands[i].pop();
                if i + 1 < self.bands.len() {
                    self.bands[i + 1].push(evicted);
                }
            }
        }
        for band in &self.bands {
            band.emit(&mut row.event);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet_row(ts_ns: i64, mid: f64) -> Row {
        Row {
            ts_ns,
            mid: Some(mid),
            ..Row::default()
        }
    }
    fn get(row: &Row, name: &str) -> Option<f64> {
        row.event.get(name).copied().flatten()
    }

    #[test]
    fn calendar_band_strict_left_boundary() {
        // One 10ms edge => single band covering (t-10ms, t]: a packet at
        // exactly t-10ms is excluded, matching Windows semantics.
        let mut set = BandSet::calendar(&["10ms".into()]).unwrap();
        let mut row;
        for (ts, expect) in [(0i64, 1.0), (5_000_000, 2.0), (15_000_000, 1.0)] {
            row = packet_row(ts, 100.0);
            row.n_events = 1;
            set.update(&mut row);
            assert_eq!(get(&row, "n_packets@c_10ms"), Some(expect));
            assert_eq!(get(&row, "n_events@c_10ms"), Some(expect));
        }
        assert_eq!(set.bands[0].rows.len(), 1);
    }

    #[test]
    fn calendar_bands_are_adjacent() {
        // Packets at 0, 5, 15, 25 ms. At t=25 (strict-left boundaries):
        // L0 = (15,25] => {25}; L1 = (5,25] => {15,25} (25-15=10<20 kept,
        // 25-5=20 evicted). band0 = {25}, band1 = {15}; 0 and 5 dropped.
        let mut row = packet_row(0, 100.0);
        let mut set = BandSet::calendar(&["10ms".into(), "20ms".into()]).unwrap();
        for ts in [0, 5_000_000, 15_000_000, 25_000_000] {
            row = packet_row(ts, 100.0);
            row.n_events = 1;
            set.update(&mut row);
        }
        assert_eq!(get(&row, "n_packets@c_10ms"), Some(1.0));
        assert_eq!(get(&row, "n_packets@c_10ms_20ms"), Some(1.0));
        assert_eq!(get(&row, "n_events@c_10ms_20ms"), Some(1.0));
    }

    #[test]
    fn activity_band_requires_both_thresholds() {
        // edge = 3 events AND 2 lots; lookback must cover both.
        let mut set = BandSet::activity(&["3:2".into()]).unwrap();
        // 5 packets, 1 event each, volumes 0,1,0,1,0
        let volumes = [0, 1, 0, 1, 0];
        for (i, vol) in volumes.iter().enumerate() {
            let mut row = packet_row(i as i64 * 1_000_000, 100.0);
            row.n_events = 1;
            row.volume = *vol;
            set.update(&mut row);
        }
        // At the last packet the deepest lookback covering >=3 events AND
        // >=2 lots reaches back to packet 1 (events 1..4 = 4>=3, lots=2>=2),
        // while packets 2..4 alone have only 1 lot.
        assert_eq!(set.bands[0].rows.len(), 4);
    }

    #[test]
    fn empty_far_band_emits_nulls() {
        let mut set = BandSet::calendar(&["10ms".into(), "20ms".into()]).unwrap();
        let mut row = packet_row(0, 100.0);
        row.n_events = 1;
        set.update(&mut row);
        // far band empty: all 51 columns present but null.
        assert_eq!(row.event.len(), 102);
        assert_eq!(get(&row, "n_packets@c_10ms_20ms"), None);
        assert_eq!(get(&row, "n_packets@c_10ms"), Some(1.0));
        assert_eq!(get(&row, "ofi@c_10ms"), Some(0.0));
    }

    #[test]
    fn packet_cascades_through_bands() {
        let mut set = BandSet::activity(&["2:0".into(), "4:0".into()]).unwrap();
        for i in 0..6 {
            let mut row = packet_row(i * 1_000_000, 100.0);
            row.n_events = 1;
            set.update(&mut row);
        }
        // L0 holds last 2 events = last 2 packets; L1 holds last 4.
        // band0 = {4,5}, band1 = {2,3}; packets 0,1 dropped.
        assert_eq!(set.bands[0].rows.len(), 2);
        assert_eq!(set.bands[1].rows.len(), 2);
    }

    #[test]
    fn edge_ordering_validated() {
        assert!(BandSet::calendar(&["20ms".into(), "10ms".into()]).is_err());
        assert!(BandSet::activity(&["4:0".into(), "2:0".into()]).is_err());
        assert!(BandSet::activity(&["bad".into()]).is_err());
        // Equal in one dim, larger in other is allowed (nested).
        assert!(BandSet::activity(&["2:0".into(), "4:0".into()]).is_ok());
    }
}
