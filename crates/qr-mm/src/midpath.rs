//! MidPath: packet mid path with tradable-segment censoring (port of markout.MidPath).

/// Index of the rightmost element <= t (np.searchsorted side="right" - 1).
pub fn searchsorted_right(ts: &[i64], t: i64) -> i64 {
    ts.partition_point(|&x| x <= t) as i64 - 1
}

/// Segment ids: maximal runs of equal (tradable, phase) — shared with the grid.
pub fn seg_ids(tradable: &[bool], phase: &[String]) -> Vec<i32> {
    let mut seg = Vec::with_capacity(tradable.len());
    let mut s = 0i32;
    for i in 0..tradable.len() {
        if i > 0 && (tradable[i] != tradable[i - 1] || phase[i] != phase[i - 1]) {
            s += 1;
        }
        seg.push(s);
    }
    seg
}

pub struct MidPath {
    pub ts: Vec<i64>,
    pub mid: Vec<f64>,     // nan where the book is invalid
    pub seg_end: Vec<i64>, // last packet ts of the packet's tradable segment, -1 if not tradable
}

impl MidPath {
    pub fn from_packets(
        ts: Vec<i64>,
        mut mid: Vec<f64>,
        tradable: &[bool],
        phase: &[String],
        valid: Option<&[bool]>,
    ) -> Self {
        if let Some(v) = valid {
            for (i, m) in mid.iter_mut().enumerate() {
                if !v[i] {
                    *m = f64::NAN;
                }
            }
        }
        let n = ts.len();
        if n == 0 {
            return Self {
                ts,
                mid,
                seg_end: Vec::new(),
            };
        }
        let seg = seg_ids(tradable, phase);
        // end index of each segment: boundary-1 for each new segment, then n-1
        let mut last: Vec<usize> = (1..n)
            .filter(|&i| seg[i] != seg[i - 1])
            .map(|i| i - 1)
            .collect();
        last.push(n - 1);
        let seg_end = (0..n)
            .map(|i| {
                if tradable[i] {
                    ts[last[seg[i] as usize]]
                } else {
                    -1
                }
            })
            .collect();
        Self { ts, mid, seg_end }
    }

    /// Mid as of `t + h` for an event at `t` (t < 0 -> nan), censored at segment end.
    pub fn at(&self, t: i64, h: i64) -> f64 {
        if self.ts.is_empty() || t < 0 {
            return f64::NAN;
        }
        let i = searchsorted_right(&self.ts, t);
        if i < 0 {
            return f64::NAN;
        }
        let end = self.seg_end[i as usize];
        let target = t + h;
        if end < 0 || target > end {
            return f64::NAN;
        }
        let j = searchsorted_right(&self.ts, target);
        self.mid[j as usize]
    }
}
