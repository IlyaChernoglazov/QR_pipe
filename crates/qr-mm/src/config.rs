//! mm.toml: parameters shared between the Python MMConfig and the Rust backend.
use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct MmToml {
    pub decision_ms: i64,
    pub latency_ms: i64,
    pub lifetime_ms: i64,
    pub warmup_s: f64,
    pub offsets: Vec<i64>,
    pub horizons: Vec<String>,
    pub source_columns: Vec<String>,
}

impl MmToml {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("open mm config {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parse mm config {}", path.display()))
    }

    /// Horizon names -> ns, same convention as python `_horizons` ("0" -> "0ms").
    pub fn horizon_ns(&self) -> Result<Vec<(String, i64)>> {
        self.horizons
            .iter()
            .map(|h| {
                let name = if h == "0" {
                    "0ms".to_string()
                } else {
                    h.clone()
                };
                Ok((name, duration_ns(h)?))
            })
            .collect()
    }
}

/// '0', '250ms', '1s', '2m' -> nanoseconds (port of python duration_ns).
pub fn duration_ns(text: &str) -> Result<i64> {
    if text == "0" {
        return Ok(0);
    }
    let (num, unit) = text
        .find(|c: char| !c.is_ascii_digit())
        .map(|i| text.split_at(i))
        .unwrap_or((text, ""));
    let value: i64 = num
        .parse()
        .with_context(|| format!("bad duration: {text:?}"))?;
    let mult: i64 = match unit {
        "ns" => 1,
        "us" => 1_000,
        "ms" => 1_000_000,
        "s" => 1_000_000_000,
        "m" => 60_000_000_000,
        _ => anyhow::bail!("bad duration: {text:?}"),
    };
    Ok(value * mult)
}

/// Futures-code family prefix: '^(.+?)[FGHJKMNQUVXZ]\d$' -> prefix, else symbol.
pub fn family(symbol: &str) -> String {
    let b = symbol.as_bytes();
    if b.len() >= 2
        && b[b.len() - 1].is_ascii_digit()
        && matches!(
            b[b.len() - 2],
            b'F' | b'G' | b'H' | b'J' | b'K' | b'M' | b'N' | b'Q' | b'U' | b'V' | b'X' | b'Z'
        )
    {
        symbol[..symbol.len() - 2].to_string()
    } else {
        symbol.to_string()
    }
}
