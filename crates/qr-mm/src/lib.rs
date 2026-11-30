//! Market-making research backend: decision tables, L3 fill tape, markout sums.
//!
//! Port of `python/src/qr_pipe/mm/{tape,markout,decisions}.py` — semantics must
//! match the Python backend exactly (parity-tested on real data).

pub mod build;
pub mod config;
pub mod grid;
pub mod markout;
pub mod midpath;
pub mod parquet_io;
pub mod tape;

#[cfg(test)]
mod tests;

pub const PRICE_SCALE: f64 = 100_000_000.0;
