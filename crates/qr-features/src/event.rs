use crate::*;
use std::collections::VecDeque;

const METRICS: [&str; 7] = [
    "ofi_sum",
    "signed_volume",
    "trade_count",
    "add_count",
    "cancel_count",
    "realized_var",
    "mid_change",
];
struct Window {
    columns: [Arc<str>; 7],
    width: i64,
    rows: VecDeque<(i64, [f64; 6], Option<f64>)>,
    sums: [f64; 6],
}
pub(crate) struct Windows {
    windows: Vec<Window>,
    last_trade: Option<i64>,
    last_change: Option<i64>,
    clocks: [Arc<str>; 2],
}
impl Windows {
    pub(crate) fn new(names: &[String]) -> Result<Self> {
        Ok(Self {
            windows: names
                .iter()
                .map(|name| {
                    Ok(Window {
                        columns: METRICS.map(|metric| format!("{metric}_{name}").into()),
                        width: bar_ns(name)?,
                        rows: VecDeque::new(),
                        sums: [0.; 6],
                    })
                })
                .collect::<Result<_>>()?,
            last_trade: None,
            last_change: None,
            clocks: ["since_trade_ns".into(), "since_mid_change_ns".into()],
        })
    }
    pub(crate) fn names(names: &[String]) -> Vec<String> {
        let mut columns = vec!["since_trade_ns".into(), "since_mid_change_ns".into()];
        for level in 1..=5 {
            for side in ["bid", "ask"] {
                for field in ["px", "qty"] {
                    columns.push(format!("{side}_{field}_{level}"));
                }
            }
        }
        for name in names {
            for metric in METRICS {
                columns.push(format!("{metric}_{name}"));
            }
        }
        columns
    }
    pub(crate) fn update(&mut self, row: &mut Row) {
        if row.n_trades > 0 {
            self.last_trade = Some(row.ts_ns);
        }
        if row.n_mid_changes > 0 {
            self.last_change = Some(row.ts_ns);
        }
        row.event.insert(
            self.clocks[0].clone(),
            self.last_trade.map(|t| (row.ts_ns - t) as f64),
        );
        row.event.insert(
            self.clocks[1].clone(),
            self.last_change.map(|t| (row.ts_ns - t) as f64),
        );
        let values = [
            row.ofi as f64,
            row.buy_aggr_volume as f64 - row.sell_aggr_volume as f64,
            row.n_trades as f64,
            (row.bid_adds_n + row.ask_adds_n) as f64,
            (row.bid_cancels_n + row.ask_cancels_n) as f64,
            row.realized_var,
        ];
        for window in &mut self.windows {
            while window.rows.front().is_some_and(|(t, _, _)| {
                i128::from(*t) <= i128::from(row.ts_ns) - i128::from(window.width)
            }) {
                let (_, old, _) = window.rows.pop_front().unwrap();
                for (sum, value) in window.sums.iter_mut().zip(old) {
                    *sum -= value;
                }
            }
            window.rows.push_back((row.ts_ns, values, row.mid));
            for (sum, value) in window.sums.iter_mut().zip(values) {
                *sum += value;
            }
            for (column, value) in window.columns.iter().zip(window.sums) {
                row.event.insert(column.clone(), Some(value));
            }
            row.event.insert(
                window.columns[6].clone(),
                row.mid
                    .zip(window.rows.front().and_then(|(_, _, m)| *m))
                    .map(|(a, b)| a - b),
            );
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strict_left_boundary_and_null_clocks() {
        let mut windows = Windows::new(&["10ms".into()]).unwrap();
        for (ts, ofi, expected) in [(0, 1, 1.), (9_000_000, 2, 3.), (10_000_000, 3, 5.)] {
            let mut row = Row {
                ts_ns: ts,
                ofi,
                ..Row::default()
            };
            windows.update(&mut row);
            assert_eq!(row.event["ofi_sum_10ms"], Some(expected));
            assert_eq!(row.event["since_trade_ns"], None);
        }
        assert!(Windows::new(&["0s".into()]).is_err());
    }
    #[test]
    fn packet_metrics_clocks_and_mid_window() {
        let mut windows = Windows::new(&["10ms".into()]).unwrap();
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
            windows.update(&mut row);
            assert_eq!(row.event["mid_change_10ms"], Some(expected_mid));
            assert_eq!(row.event["since_trade_ns"], Some(elapsed));
            assert_eq!(row.event["since_mid_change_ns"], Some(elapsed));
            let retained = ts < 10_000_000;
            for metric in ["trade_count", "add_count", "cancel_count"] {
                assert_eq!(
                    row.event[format!("{metric}_10ms").as_str()],
                    Some(f64::from(retained))
                );
            }
            assert_eq!(
                row.event["signed_volume_10ms"],
                Some(if retained { 3. } else { 0. })
            );
            assert_eq!(
                row.event["realized_var_10ms"],
                Some(if retained { 0.5 } else { 0. })
            );
        }
    }
}
