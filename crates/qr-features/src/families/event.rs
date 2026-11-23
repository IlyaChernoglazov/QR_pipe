use crate::{
    Row, bar_ns,
    operators::{LastMarker, Rolling, TimeWindow},
};
use anyhow::{Result, ensure};
use std::collections::HashSet;

const METRICS: [&str; 7] = [
    "ofi_sum",
    "signed_volume",
    "trade_count",
    "add_count",
    "cancel_count",
    "realized_var",
    "mid_change",
];
pub(super) const DEPTH_START: usize = 2;
pub(super) const DEPTH_COLUMNS: usize = 20;

pub(crate) struct WindowPlan(Vec<TimeWindow>);

impl WindowPlan {
    pub(crate) fn compile(specs: &[String], names: &mut Vec<String>) -> Result<Self> {
        names.extend(["since_trade_ns".into(), "since_mid_change_ns".into()]);
        for level in 1..=5 {
            for side in ["bid", "ask"] {
                for field in ["px", "qty"] {
                    names.push(format!("{side}_{field}_{level}"));
                }
            }
        }
        let mut seen = HashSet::new();
        let mut widths = Vec::with_capacity(specs.len());
        for name in specs {
            let width = bar_ns(name)?;
            ensure!(seen.insert(width), "duplicate window");
            widths.push(TimeWindow(width));
            names.extend(METRICS.map(|metric| format!("{metric}_{name}")));
        }
        Ok(Self(widths))
    }
}

struct Window {
    width: TimeWindow,
    history: Rolling<(i64, [f64; 6], Option<f64>), 6>,
}
pub(super) struct Windows {
    windows: Vec<Window>,
    last_trade: LastMarker,
    last_change: LastMarker,
}
impl Windows {
    pub(super) fn new(plan: &WindowPlan) -> Self {
        Self {
            windows: plan
                .0
                .iter()
                .map(|&width| Window {
                    width,
                    history: Rolling::default(),
                })
                .collect(),
            last_trade: LastMarker::default(),
            last_change: LastMarker::default(),
        }
    }

    pub(super) fn update(&mut self, row: &mut Row) {
        row.event[0] = self.last_trade.elapsed(row.ts_ns, row.n_trades > 0);
        row.event[1] = self.last_change.elapsed(row.ts_ns, row.n_mid_changes > 0);
        let values = [
            row.ofi as f64,
            row.buy_aggr_volume as f64 - row.sell_aggr_volume as f64,
            row.n_trades as f64,
            (row.bid_adds_n + row.ask_adds_n) as f64,
            (row.bid_cancels_n + row.ask_cancels_n) as f64,
            row.realized_var,
        ];
        let columns = &mut row.event[DEPTH_START + DEPTH_COLUMNS..];
        for (window, columns) in self
            .windows
            .iter_mut()
            .zip(columns.chunks_exact_mut(METRICS.len()))
        {
            while window
                .history
                .rows
                .front()
                .is_some_and(|(t, _, _)| window.width.expired(row.ts_ns, *t))
            {
                window.history.pop(|sample| sample.1);
            }
            window.history.push((row.ts_ns, values, row.mid), values);
            for (column, value) in columns.iter_mut().zip(window.history.sums) {
                *column = Some(value);
            }
            columns[6] = row
                .mid
                .zip(window.history.rows.front().and_then(|(_, _, m)| *m))
                .map(|(a, b)| a - b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Windows, Vec<String>) {
        let mut names = Vec::new();
        let plan = WindowPlan::compile(&["10ms".into()], &mut names).unwrap();
        (Windows::new(&plan), names)
    }
    fn get(row: &Row, names: &[String], name: &str) -> Option<f64> {
        row.event[names.iter().position(|n| n == name).unwrap()]
    }
    #[test]
    fn strict_left_boundary_and_null_clocks() {
        let (mut windows, names) = fixture();
        for (ts, ofi, expected) in [(0, 1, 1.), (9_000_000, 2, 3.), (10_000_000, 3, 5.)] {
            let mut row = Row {
                ts_ns: ts,
                ofi,
                ..Row::default()
            };
            row.event.resize(names.len(), None);
            windows.update(&mut row);
            assert_eq!(get(&row, &names, "ofi_sum_10ms"), Some(expected));
            assert_eq!(get(&row, &names, "since_trade_ns"), None);
        }
        assert!(WindowPlan::compile(&["0s".into()], &mut Vec::new()).is_err());
    }
    #[test]
    fn packet_metrics_clocks_and_mid_window() {
        let (mut windows, names) = fixture();
        for (ts, mid, expected_mid, elapsed) in [
            (0, 100., 0., 0.),
            (9_000_000, 102., 2., 9_000_000.),
            (10_000_000, 103., 1., 10_000_000.),
        ] {
            let first = ts == 0;
            let mut row = Row {
                ts_ns: ts,
                mid: Some(mid),
                n_trades: u64::from(first),
                n_mid_changes: u64::from(first),
                buy_aggr_volume: if first { 5 } else { 0 },
                sell_aggr_volume: if first { 2 } else { 0 },
                bid_adds_n: u64::from(first),
                ask_cancels_n: u64::from(first),
                realized_var: if first { 0.5 } else { 0. },
                ..Row::default()
            };
            row.event.resize(names.len(), None);
            windows.update(&mut row);
            assert_eq!(get(&row, &names, "mid_change_10ms"), Some(expected_mid));
            assert_eq!(get(&row, &names, "since_trade_ns"), Some(elapsed));
            assert_eq!(get(&row, &names, "since_mid_change_ns"), Some(elapsed));
            let retained = ts < 10_000_000;
            for metric in ["trade_count", "add_count", "cancel_count"] {
                assert_eq!(
                    get(&row, &names, format!("{metric}_10ms").as_str()),
                    Some(f64::from(retained))
                );
            }
            assert_eq!(
                get(&row, &names, "signed_volume_10ms"),
                Some(if retained { 3. } else { 0. })
            );
            assert_eq!(
                get(&row, &names, "realized_var_10ms"),
                Some(if retained { 0.5 } else { 0. })
            );
        }
    }
}
