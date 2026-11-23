use serde::{Deserialize, Serialize};
use std::collections::HashMap;

mod specs;
pub use specs::{InstrumentSpec, SpecMap};

pub const PRICE_SCALE: i64 = 100_000_000;
pub type SymbolId = u32;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Event {
    pub seq: u64,
    pub symbol: SymbolId,
    pub side: char,
    pub ts_ns: i64,
    pub order_id: u64,
    pub action: i32,
    pub price: i64,
    pub volume: i64,
    pub trade_id: Option<u64>,
    pub trade_price: Option<i64>,
    pub system: Option<char>,
    pub flags: u64,
    pub line: u64,
}

#[derive(Debug, Default, Clone)]
pub struct Symbols {
    names: Vec<String>,
    ids: HashMap<String, SymbolId>,
}
impl Symbols {
    pub fn intern(&mut self, name: &str) -> anyhow::Result<SymbolId> {
        if let Some(id) = self.ids.get(name) {
            return Ok(*id);
        }
        anyhow::ensure!(!name.is_empty(), "empty symbol");
        let id = self.names.len().try_into()?;
        self.names.push(name.to_owned());
        self.ids.insert(name.to_owned(), id);
        Ok(id)
    }
    pub fn name(&self, id: SymbolId) -> &str {
        &self.names[id as usize]
    }
    pub fn names(&self) -> &[String] {
        &self.names
    }
}

pub mod flags {
    pub const SEQ_GAP: u64 = 1 << 0;
    pub const SEQ_DUPLICATE: u64 = 1 << 1;
    pub const TIME_BACKWARDS: u64 = 1 << 2;
    pub const UNKNOWN_ACTION: u64 = 1 << 3;
    pub const UNKNOWN_SIDE: u64 = 1 << 4;
    pub const NONPOSITIVE_VOLUME: u64 = 1 << 5;
    pub const MARKET_ADD: u64 = 1 << 6;
    pub const UNKNOWN_ORDER: u64 = 1 << 7;
    pub const DUPLICATE_ADD: u64 = 1 << 8;
    pub const MISSING_TRADE_ID: u64 = 1 << 9;
    pub const TRADE_SINGLE: u64 = 1 << 10;
    pub const TRADE_MULTIPLE: u64 = 1 << 11;
    pub const MISSING_TRADE_PRICE: u64 = 1 << 12;
    pub const SEQ_BACKWARDS: u64 = 1 << 13;
    pub const ALL: &[(u64, &str)] = &[
        (SEQ_GAP, "seq_gap"),
        (SEQ_DUPLICATE, "seq_duplicate"),
        (TIME_BACKWARDS, "time_backwards"),
        (UNKNOWN_ACTION, "unknown_action"),
        (UNKNOWN_SIDE, "unknown_side"),
        (NONPOSITIVE_VOLUME, "nonpositive_volume"),
        (MARKET_ADD, "market_add"),
        (UNKNOWN_ORDER, "unknown_order"),
        (DUPLICATE_ADD, "duplicate_add"),
        (MISSING_TRADE_ID, "missing_trade_id"),
        (TRADE_SINGLE, "trade_single"),
        (TRADE_MULTIPLE, "trade_multiple"),
        (MISSING_TRADE_PRICE, "missing_trade_price"),
        (SEQ_BACKWARDS, "seq_backwards"),
    ];
}
