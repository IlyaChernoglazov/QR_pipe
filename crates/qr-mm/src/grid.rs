//! Decision grid: epoch-aligned sampling (port of decisions.decision_grid).
use crate::midpath::searchsorted_right;

/// Epoch-aligned decision grid kept per the protocol.
/// Returns (dec_ts, packet_idx) — idx = last packet with ts <= dec_ts.
pub fn decision_grid(
    ts: &[i64],
    tradable: &[bool],
    seg_id: &[i32],
    seg_end: &[i64],
    valid: &[bool],
    decision_ns: i64,
    warmup_ns: i64,
) -> (Vec<i64>, Vec<i64>) {
    let n = ts.len();
    let mut dec_ts = Vec::new();
    let mut idx = Vec::new();
    if n == 0 {
        return (dec_ts, idx);
    }
    let t0 = -(-ts[0]).div_euclid(decision_ns) * decision_ns; // ceil to grid
    let t1 = ts[n - 1].div_euclid(decision_ns) * decision_ns;
    // first packet index of each segment
    let mut starts = vec![0usize];
    for i in 1..n {
        if seg_id[i] != seg_id[i - 1] {
            starts.push(i);
        }
    }
    let mut g = t0;
    while g <= t1 {
        let i = searchsorted_right(ts, g);
        if i >= 0 {
            let ii = i as usize;
            let keep = tradable[ii]
                && g <= seg_end[ii]
                && g >= ts[starts[seg_id[ii] as usize]] + warmup_ns
                && valid[ii];
            if keep {
                dec_ts.push(g);
                idx.push(i);
            }
        }
        g += decision_ns;
    }
    (dec_ts, idx)
}
