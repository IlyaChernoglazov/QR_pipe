use ahash::{AHashMap as HashMap, AHashSet as HashSet};
use qr_core::{Event, SymbolId, Symbols, flags::*};
use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct SymbolReport {
    pub rows: u64,
    pub adds: u64,
    pub cancels: u64,
    pub trades: u64,
    pub market_adds: u64,
    pub unique_trades: u64,
    pub trade_volume: i128,
    pub first_ts_ns: Option<i64>,
    pub last_ts_ns: Option<i64>,
}
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Anomaly {
    pub rows: u64,
    pub example_lines: Vec<u64>,
}
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct DayReport {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub lob: BTreeMap<String, qr_lob::Stats>,
    pub market: String,
    pub date: String,
    pub rows: u64,
    pub adds: u64,
    pub cancels: u64,
    pub trades: u64,
    pub market_adds: u64,
    pub unique_trades: u64,
    pub trade_volume: i128,
    pub symbols: BTreeMap<String, SymbolReport>,
    pub anomalies: BTreeMap<String, Anomaly>,
}
#[derive(Default)]
struct Trade {
    count: u64,
    lines: [u64; 5],
}
pub struct Validator {
    pub report: DayReport,
    check_sequence: bool,
    last_seq: Option<u64>,
    seen_seq: RoaringTreemap,
    last_ts: Option<i64>,
    orders: HashSet<(SymbolId, u64)>,
    seen_orders: Vec<RoaringTreemap>,
    trades: HashMap<(SymbolId, u64), Trade>,
    finished: bool,
}
fn count_flags(report: &mut DayReport, flags: u64, line: u64) {
    for &(flag, name) in ALL {
        if flags & flag != 0 {
            if !report.anomalies.contains_key(name) {
                report.anomalies.insert(name.into(), Anomaly::default());
            }
            let a = report.anomalies.get_mut(name).unwrap();
            a.rows += 1;
            if a.example_lines.len() < 5 {
                a.example_lines.push(line);
                a.example_lines.sort_unstable();
            } else if line < a.example_lines[4] {
                a.example_lines[4] = line;
                a.example_lines.sort_unstable();
            }
        }
    }
}
impl Validator {
    pub fn new(check_sequence: bool, market: &str, date: &str) -> Self {
        Self {
            report: DayReport {
                market: market.into(),
                date: date.into(),
                ..Default::default()
            },
            check_sequence,
            last_seq: None,
            seen_seq: RoaringTreemap::new(),
            last_ts: None,
            orders: HashSet::default(),
            seen_orders: Vec::new(),
            trades: HashMap::default(),
            finished: false,
        }
    }
    pub fn observe(&mut self, e: &mut Event, symbols: &Symbols) {
        assert!(!self.finished, "cannot observe after finish");
        let mut flags = 0;
        if self.check_sequence {
            if !self.seen_seq.insert(e.seq) {
                flags |= SEQ_DUPLICATE;
            }
            if let Some(last) = self.last_seq {
                if e.seq > last.saturating_add(1) {
                    flags |= SEQ_GAP;
                }
                if e.seq < last {
                    flags |= SEQ_BACKWARDS;
                }
            }
            self.last_seq = Some(e.seq);
        }
        if self.last_ts.is_some_and(|ts| e.ts_ns < ts) {
            flags |= TIME_BACKWARDS;
        }
        self.last_ts = Some(e.ts_ns);
        if e.side != 'B' && e.side != 'S' {
            flags |= UNKNOWN_SIDE;
        }
        if e.volume <= 0 {
            flags |= NONPOSITIVE_VOLUME;
        }
        let key = (e.symbol, e.order_id);
        let name = symbols.name(e.symbol);
        if !self.report.symbols.contains_key(name) {
            self.report
                .symbols
                .insert(name.into(), SymbolReport::default());
        }
        let s = self.report.symbols.get_mut(name).unwrap();
        s.rows += 1;
        s.first_ts_ns = Some(s.first_ts_ns.map_or(e.ts_ns, |ts| ts.min(e.ts_ns)));
        s.last_ts_ns = Some(s.last_ts_ns.map_or(e.ts_ns, |ts| ts.max(e.ts_ns)));
        match e.action {
            0 => {
                s.cancels += 1;
                self.report.cancels += 1;
                if !self.orders.remove(&key) {
                    flags |= UNKNOWN_ORDER;
                }
            }
            1 => {
                s.adds += 1;
                self.report.adds += 1;
                if self.seen_orders.len() <= e.symbol as usize {
                    self.seen_orders
                        .resize_with(e.symbol as usize + 1, RoaringTreemap::new);
                }
                if !self.seen_orders[e.symbol as usize].insert(e.order_id) {
                    flags |= DUPLICATE_ADD;
                }
                self.orders.insert(key);
                if e.price == 0 {
                    flags |= MARKET_ADD;
                    s.market_adds += 1;
                    self.report.market_adds += 1;
                }
            }
            2 => {
                s.trades += 1;
                self.report.trades += 1;
                if !self.orders.contains(&key) {
                    flags |= UNKNOWN_ORDER;
                }
                if e.trade_price.is_none() {
                    flags |= MISSING_TRADE_PRICE;
                }
                if let Some(id) = e.trade_id {
                    let trade = self.trades.entry((e.symbol, id)).or_default();
                    if trade.count == 0 {
                        s.unique_trades += 1;
                        s.trade_volume += i128::from(e.volume);
                        self.report.unique_trades += 1;
                        self.report.trade_volume += i128::from(e.volume);
                    }
                    trade.count += 1;
                    if trade.count <= 5 {
                        trade.lines[trade.count as usize - 1] = e.line;
                    }
                } else {
                    flags |= MISSING_TRADE_ID;
                }
            }
            _ => flags |= UNKNOWN_ACTION,
        }
        self.report.rows += 1;
        e.flags |= flags;
        count_flags(&mut self.report, flags, e.line);
    }
    pub fn trade_flags(&self, e: &Event) -> u64 {
        if e.action != 2 {
            return 0;
        }
        e.trade_id
            .and_then(|id| self.trades.get(&(e.symbol, id)))
            .map_or(0, |t| match t.count {
                1 => TRADE_SINGLE,
                3.. => TRADE_MULTIPLE,
                _ => 0,
            })
    }
    pub fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        for trade in self.trades.values() {
            let flag = match trade.count {
                1 => TRADE_SINGLE,
                3.. => TRADE_MULTIPLE,
                _ => continue,
            };
            let name = ALL.iter().find(|(f, _)| *f == flag).unwrap().1;
            let a = self.report.anomalies.entry(name.into()).or_default();
            a.rows += trade.count;
            a.example_lines
                .extend(&trade.lines[..trade.count.min(5) as usize]);
            a.example_lines.sort_unstable();
            a.example_lines.truncate(5);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trade_examples_are_bounded_and_ids_remain_u64() {
        let mut csv = format!("{}\n", qr_typea::STOCK_HEADER);
        for seq in 1..=8 {
            csv.push_str(&format!(
                "{seq},X,B,100000001272,18446744073709551615,2,1,1,18446744073709551615,1\n"
            ));
        }
        let mut parser = qr_typea::Parser::new(
            std::io::Cursor::new(csv),
            chrono::NaiveDate::from_ymd_opt(2022, 11, 2),
        )
        .unwrap();
        let mut validator = Validator::new(true, "stock", "2022-11-02");
        while let Some(mut event) = parser.next_event().unwrap() {
            validator.observe(&mut event, &parser.symbols);
        }
        validator.finish();
        assert_eq!(validator.report.anomalies["trade_multiple"].rows, 8);
        assert_eq!(
            validator.report.anomalies["trade_multiple"].example_lines,
            [2, 3, 4, 5, 6]
        );
        assert_eq!(validator.report.unique_trades, 1);
    }
    #[test]
    fn every_anomaly_and_trade_accounting() {
        let date = chrono::NaiveDate::from_ymd_opt(2022, 11, 2).unwrap();
        let mut p = qr_typea::Parser::new(
            std::io::Cursor::new(include_str!("../../../tests/fixtures/anomalies.csv")),
            Some(date),
        )
        .unwrap();
        let mut v = Validator::new(true, "stock", "2022-11-02");
        let mut events = Vec::new();
        while let Some(mut e) = p.next_event().unwrap() {
            v.observe(&mut e, &p.symbols);
            events.push(e);
        }
        v.finish();
        for &(flag, name) in ALL {
            assert!(v.report.anomalies.contains_key(name), "{name}");
            assert!(
                events
                    .iter()
                    .any(|e| (e.flags | v.trade_flags(e)) & flag != 0),
                "{name}"
            );
        }
        assert_eq!(v.report.anomalies["trade_multiple"].rows, 3);
        assert_eq!(v.report.anomalies["trade_single"].rows, 1);
        assert_eq!(v.report.symbols["X"].unique_trades, 3);
        assert_eq!(v.report.symbols["X"].trade_volume, 6);
        assert_eq!(v.report.anomalies["seq_duplicate"].example_lines, vec![4]);
    }
    #[test]
    fn empty_and_valid() {
        let mut v = Validator::new(true, "stock", "2022-11-02");
        v.finish();
        assert_eq!(v.report.rows, 0);
        assert!(v.report.anomalies.is_empty());
        let mut v = Validator::new(true, "stock", "2022-11-02");
        let mut symbols = Symbols::default();
        let symbol = symbols.intern("X").unwrap();
        for (seq, action, order, trade) in [
            (1, 1, 1, None),
            (2, 1, 2, None),
            (3, 2, 1, Some(10)),
            (4, 2, 2, Some(10)),
            (5, 0, 1, None),
        ] {
            let mut e = Event {
                seq,
                symbol,
                side: 'B',
                ts_ns: 0,
                order_id: order,
                action,
                price: 1,
                volume: 2,
                trade_id: trade,
                trade_price: Some(1),
                system: None,
                flags: 0,
                line: seq + 1,
            };
            v.observe(&mut e, &symbols);
            assert_eq!(e.flags, 0);
        }
        v.finish();
        assert!(v.report.anomalies.is_empty());
        assert_eq!(v.report.unique_trades, 1);
        assert_eq!(v.report.trade_volume, 2);
    }
}
