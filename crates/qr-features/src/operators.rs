use std::collections::VecDeque;

pub struct Ema {
    alpha: f64,
    half_life: u64,
    count: u64,
    mean: f64,
    variance: f64,
}

impl Ema {
    /// Half-life is measured in finite observations on the caller's clock.
    pub fn new(half_life: u64) -> Option<Self> {
        (half_life > 0).then(|| Self {
            alpha: -(-std::f64::consts::LN_2 / half_life as f64).exp_m1(),
            half_life,
            count: 0,
            mean: 0.0,
            variance: 0.0,
        })
    }

    pub fn update(&mut self, sample: f64) -> Option<(f64, f64)> {
        if sample.is_finite() {
            if self.count == 0 {
                self.mean = sample;
            } else {
                let delta = sample - self.mean;
                let step = self.alpha * delta;
                self.mean += step;
                self.variance = (1.0 - self.alpha) * (self.variance + step * delta);
            }
            self.count = self.count.saturating_add(1);
        }
        self.value()
    }

    pub(crate) fn value(&self) -> Option<(f64, f64)> {
        (self.count > self.half_life).then(|| (self.mean, self.variance.max(0.0).sqrt()))
    }
}

/// EMA whose half-life is re-read from the caller on every update.
/// The caller supplies the current window size (e.g. packets inside the
/// activity window); alpha is recomputed per observation.
#[derive(Default)]
pub struct AdaptiveEma {
    mean: f64,
    variance: f64,
    count: u64,
}

impl AdaptiveEma {
    pub fn update(&mut self, sample: f64, half_life: f64) {
        if !(sample.is_finite() && half_life > 0.0) {
            return;
        }
        let alpha = -((-std::f64::consts::LN_2 / half_life).exp_m1());
        if self.count == 0 {
            self.mean = sample;
        } else {
            let delta = sample - self.mean;
            let step = alpha * delta;
            self.mean += step;
            self.variance = (1.0 - alpha) * (self.variance + step * delta);
        }
        self.count = self.count.saturating_add(1);
    }

    /// Ready once more finite observations than the current window size.
    pub(crate) fn value(&self, half_life: u64) -> Option<(f64, f64)> {
        (self.count > half_life).then(|| (self.mean, self.variance.max(0.0).sqrt()))
    }
}

pub(crate) struct LastMarker<T = i64>(Option<T>);

impl<T> Default for LastMarker<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T: Copy> LastMarker<T> {
    pub(crate) fn set(&mut self, value: T) {
        self.0 = Some(value);
    }

    pub(crate) fn get(&self) -> Option<T> {
        self.0
    }
}

impl LastMarker {
    pub(crate) fn elapsed(&mut self, timestamp: i64, mark: bool) -> Option<f64> {
        if mark {
            self.set(timestamp);
        }
        self.get()
            .map(|last| (i128::from(timestamp) - i128::from(last)) as f64)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TimeWindow(pub(crate) i64);

impl TimeWindow {
    pub(crate) fn expired(self, now: i64, then: i64) -> bool {
        i128::from(now) - i128::from(then) >= i128::from(self.0)
    }

    pub(crate) fn expired_closed(self, now: i64, then: i64) -> bool {
        i128::from(now) - i128::from(then) > i128::from(self.0)
    }
}

pub(crate) struct Rolling<T, const N: usize> {
    pub(crate) rows: VecDeque<T>,
    pub(crate) sums: [f64; N],
}

impl<T, const N: usize> Default for Rolling<T, N> {
    fn default() -> Self {
        Self {
            rows: VecDeque::new(),
            sums: [0.0; N],
        }
    }
}

impl<T, const N: usize> Rolling<T, N> {
    pub(crate) fn push(&mut self, row: T, values: [f64; N]) {
        for (sum, value) in self.sums.iter_mut().zip(values) {
            *sum += value;
        }
        self.rows.push_back(row);
    }

    pub(crate) fn pop(&mut self, values: impl FnOnce(&T) -> [f64; N]) -> Option<T> {
        let row = self.rows.pop_front()?;
        for (sum, value) in self.sums.iter_mut().zip(values(&row)) {
            *sum -= value;
        }
        Some(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ema_warms_up_on_finite_observations_only() {
        assert!(Ema::new(0).is_none());
        let mut ema = Ema::new(1).unwrap();
        assert_eq!(ema.update(2.0), None);
        assert_eq!(ema.update(f64::NAN), None);
        assert_eq!(ema.update(4.0), Some((3.0, 1.0)));
        assert_eq!(ema.update(f64::INFINITY), Some((3.0, 1.0)));
    }
}
