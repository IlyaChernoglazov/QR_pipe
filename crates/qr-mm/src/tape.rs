//! L3 fill tape for hypothetical passive quotes (port of tape.py, exact semantics).
use anyhow::{Result, ensure};
use std::collections::HashMap;

pub const ADD: i32 = 1;
pub const CANCEL: i32 = 0;
pub const TRADE: i32 = 2;
pub const BID: usize = 0;
pub const ASK: usize = 1;

/// One symbol-day of raw events in seq order (prices scaled x1e8).
pub struct RawTape {
    pub ts: Vec<i64>,
    pub action: Vec<i32>,
    pub side: Vec<i8>, // 0 bid, 1 ask, -1 unknown
    pub order_id: Vec<i64>,
    pub price: Vec<i64>,
    pub volume: Vec<i64>,
    pub trade_id: Vec<i64>,    // -1 when null
    pub trade_price: Vec<i64>, // -1 when null
}

pub struct FillTable {
    pub dec_ts: Vec<i64>,
    pub join_idx: Vec<i64>, // first event index after the join point
    pub offsets: Vec<i64>,  // contiguous ascending
    pub ahead: Vec<i64>,    // [n, 2, k] lots ahead at join, -1 invalid price
    pub fill_tt: Vec<i64>,  // [n, 2, k] absolute fill ts, -1 none
    pub fill_l3: Vec<i64>,  // [n, 2, k] absolute fill ts, -1 none
    pub passive_fills: i64,
    pub unknown_legs: i64,
}

impl FillTable {
    pub fn nk(&self) -> usize {
        self.offsets.len()
    }
    #[inline]
    pub fn at(&self, arr: &[i64], d: usize, s: usize, k: usize) -> i64 {
        arr[(d * 2 + s) * self.nk() + k]
    }
    pub fn ahead_at(&self, d: usize, s: usize, k: usize) -> i64 {
        self.at(&self.ahead, d, s, k)
    }
    pub fn fill_tt_at(&self, d: usize, s: usize, k: usize) -> i64 {
        self.at(&self.fill_tt, d, s, k)
    }
    pub fn fill_l3_at(&self, d: usize, s: usize, k: usize) -> i64 {
        self.at(&self.fill_l3, d, s, k)
    }
}

struct ReplayOut {
    ahead: Vec<i64>,
    pf_idx: Vec<i64>,
    pf_ts: Vec<i64>,
    pf_side: Vec<i64>,
    pf_price: Vec<i64>,
    pf_add: Vec<i64>,
    unknown: i64,
}

fn replay(
    tape: &RawTape,
    join_idx: &[i64],
    ref_bid: &[i64],
    ref_ask: &[i64],
    tick: i64,
    offsets: &[i64],
) -> ReplayOut {
    let n = tape.ts.len();
    let nd = join_idx.len();
    let nk = offsets.len();
    let mut slot_of: HashMap<i64, usize> = HashMap::new();
    let mut level: HashMap<i64, i64> = HashMap::new(); // key = price*2 + side
    let mut o_side: Vec<i64> = Vec::new();
    let mut o_price: Vec<i64> = Vec::new();
    let mut o_rem: Vec<i64> = Vec::new();
    let mut o_add: Vec<i64> = Vec::new();
    let mut ahead = vec![-1i64; nd * 2 * nk];
    let mut pf_idx: Vec<i64> = Vec::new();
    let mut pf_ts: Vec<i64> = Vec::new();
    let mut pf_side: Vec<i64> = Vec::new();
    let mut pf_price: Vec<i64> = Vec::new();
    let mut pf_add: Vec<i64> = Vec::new();
    let mut unknown = 0i64;
    let mut dptr = 0usize;
    let mut pkt_start = 0usize;
    let mut e = 0usize;
    let idx3 = |d: usize, s: usize, k: usize| (d * 2 + s) * nk + k;
    while e <= n {
        while dptr < nd && join_idx[dptr] == e as i64 {
            for k in 0..nk {
                let pb = ref_bid[dptr] + offsets[k] * tick;
                if pb > 0 && pb < ref_ask[dptr] {
                    ahead[idx3(dptr, BID, k)] = *level.get(&(pb * 2 + BID as i64)).unwrap_or(&0);
                }
                let pa = ref_ask[dptr] - offsets[k] * tick;
                if pa > 0 && pa > ref_bid[dptr] {
                    ahead[idx3(dptr, ASK, k)] = *level.get(&(pa * 2 + ASK as i64)).unwrap_or(&0);
                }
            }
            dptr += 1;
        }
        if e == n {
            break;
        }
        if e == 0 || tape.ts[e] != tape.ts[e - 1] {
            pkt_start = e;
        }
        let a = tape.action[e];
        if a == ADD {
            let s = tape.side[e] as i64;
            if tape.price[e] > 0 && tape.volume[e] > 0 && (s == BID as i64 || s == ASK as i64) {
                let o = tape.order_id[e];
                if let Some(&old) = slot_of.get(&o).filter(|&&old| o_rem[old] > 0) {
                    let key = o_price[old] * 2 + o_side[old];
                    let v = level.get(&key).copied().unwrap_or(0) - o_rem[old];
                    if v <= 0 {
                        level.remove(&key);
                    } else {
                        level.insert(key, v);
                    }
                }
                let slot = o_side.len();
                o_side.push(s);
                o_price.push(tape.price[e]);
                o_rem.push(tape.volume[e]);
                o_add.push(e as i64);
                slot_of.insert(o, slot);
                let key = tape.price[e] * 2 + s;
                *level.entry(key).or_insert(0) += tape.volume[e];
            }
            e += 1;
        } else if a == CANCEL {
            let o = tape.order_id[e];
            if let Some(slot) = slot_of.get(&o).copied() {
                if o_rem[slot] > 0 {
                    let key = o_price[slot] * 2 + o_side[slot];
                    let v = level.get(&key).copied().unwrap_or(0) - o_rem[slot];
                    if v <= 0 {
                        level.remove(&key);
                    } else {
                        level.insert(key, v);
                    }
                }
                slot_of.remove(&o);
            }
            e += 1;
        } else if a == TRADE {
            let paired = e + 1 < n
                && tape.action[e + 1] == TRADE
                && tape.trade_id[e + 1] == tape.trade_id[e]
                && tape.trade_id[e] >= 0;
            let last = if paired { e + 1 } else { e };
            // identify the passive leg
            let mut passive: i64 = -1;
            let mut best_add: i64 = n as i64 + 1;
            let mut best_match = false;
            let mut nknown = 0i64;
            for leg in e..=last {
                let o = tape.order_id[leg];
                if let Some(&sl) = slot_of.get(&o) {
                    nknown += 1;
                    let m = o_price[sl] == tape.trade_price[leg];
                    if (m && !best_match) || (m == best_match && o_add[sl] < best_add) {
                        best_add = o_add[sl];
                        best_match = m;
                        passive = leg as i64;
                    }
                } else {
                    unknown += 1;
                }
            }
            if passive >= 0 && nknown < 2 && best_add >= pkt_start as i64 {
                passive = -1;
            }
            for leg in e..=last {
                let o = tape.order_id[leg];
                let Some(sl) = slot_of.get(&o).copied() else {
                    continue;
                };
                let applied = tape.volume[leg].min(o_rem[sl]);
                if leg as i64 == passive && applied > 0 {
                    pf_idx.push(leg as i64);
                    pf_ts.push(tape.ts[leg]);
                    pf_side.push(o_side[sl]);
                    pf_price.push(o_price[sl]);
                    pf_add.push(o_add[sl]);
                }
                if applied > 0 {
                    o_rem[sl] -= applied;
                    let key = o_price[sl] * 2 + o_side[sl];
                    let v = level.get(&key).copied().unwrap_or(0) - applied;
                    if v <= 0 {
                        level.remove(&key);
                    } else {
                        level.insert(key, v);
                    }
                }
                if o_rem[sl] <= 0 {
                    slot_of.remove(&o);
                }
            }
            e = last + 1;
        } else {
            e += 1;
        }
    }
    ReplayOut {
        ahead,
        pf_idx,
        pf_ts,
        pf_side,
        pf_price,
        pf_add,
        unknown,
    }
}

#[allow(clippy::too_many_arguments)]
fn fills(
    join_idx: &[i64],
    end_ts: &[i64],
    ref_bid: &[i64],
    ref_ask: &[i64],
    tick: i64,
    offsets: &[i64],
    ahead: &[i64],
    pf_idx: &[i64],
    pf_ts: &[i64],
    pf_side: &[i64],
    pf_price: &[i64],
    pf_add: &[i64],
) -> (Vec<i64>, Vec<i64>) {
    let nd = join_idx.len();
    let nk = offsets.len();
    let mut tt = vec![-1i64; nd * 2 * nk];
    let mut l3 = vec![-1i64; nd * 2 * nk];
    let npf = pf_idx.len();
    let idx3 = |d: usize, s: usize, k: usize| (d * 2 + s) * nk + k;
    for d in 0..nd {
        let mut r = pf_idx.partition_point(|&x| x < join_idx[d]);
        let mut remaining = 0i64;
        for s in 0..2usize {
            for k in 0..nk {
                if ahead[idx3(d, s, k)] >= 0 {
                    remaining += 2;
                }
            }
        }
        while r < npf && pf_ts[r] <= end_ts[d] && remaining > 0 {
            let s = pf_side[r] as usize;
            let p = pf_price[r];
            for k in 0..nk {
                if ahead[idx3(d, s, k)] < 0 {
                    continue;
                }
                let q = if s == BID {
                    ref_bid[d] + offsets[k] * tick
                } else {
                    ref_ask[d] - offsets[k] * tick
                };
                let through = if s == BID { p < q } else { p > q };
                if through && tt[idx3(d, s, k)] < 0 {
                    tt[idx3(d, s, k)] = pf_ts[r];
                    remaining -= 1;
                }
                if l3[idx3(d, s, k)] < 0 && (through || (p == q && pf_add[r] >= join_idx[d])) {
                    l3[idx3(d, s, k)] = pf_ts[r];
                    remaining -= 1;
                }
            }
            r += 1;
        }
    }
    (tt, l3)
}

/// Fill table for decisions at `dec_ts` with touch prices ref_bid/ref_ask
/// (scaled int64 x1e8). Port of tape.build_fill_table.
#[allow(clippy::too_many_arguments)]
pub fn build_fill_table(
    tape: &RawTape,
    dec_ts: &[i64],
    ref_bid: &[i64],
    ref_ask: &[i64],
    tick: i64,
    offsets: &[i64],
    latency_ns: i64,
    lifetime_ns: i64,
) -> Result<FillTable> {
    ensure!(
        dec_ts.len() < 2 || dec_ts.windows(2).all(|w| w[1] >= w[0]),
        "decision times must be ascending"
    );
    ensure!(
        ref_bid.iter().zip(ref_ask).all(|(b, a)| b < a),
        "decisions need a valid two-sided book (ref_bid < ref_ask)"
    );
    ensure!(
        !offsets.is_empty() && offsets.windows(2).all(|w| w[1] - w[0] == 1),
        "offsets must be a contiguous ascending integer range"
    );
    ensure!(tick > 0, "tick must be a positive scaled integer");
    // np.searchsorted(tape.ts, dec_ts + latency, "right") -> first index > join point
    let join_idx: Vec<i64> = dec_ts
        .iter()
        .map(|&t| tape.ts.partition_point(|&x| x <= t + latency_ns) as i64)
        .collect();
    let rep = replay(tape, &join_idx, ref_bid, ref_ask, tick, offsets);
    let end_ts: Vec<i64> = dec_ts
        .iter()
        .map(|&t| t + latency_ns + lifetime_ns)
        .collect();
    let (tt, l3) = fills(
        &join_idx,
        &end_ts,
        ref_bid,
        ref_ask,
        tick,
        offsets,
        &rep.ahead,
        &rep.pf_idx,
        &rep.pf_ts,
        &rep.pf_side,
        &rep.pf_price,
        &rep.pf_add,
    );
    Ok(FillTable {
        dec_ts: dec_ts.to_vec(),
        join_idx,
        offsets: offsets.to_vec(),
        ahead: rep.ahead,
        fill_tt: tt,
        fill_l3: l3,
        passive_fills: rep.pf_idx.len() as i64,
        unknown_legs: rep.unknown,
    })
}
