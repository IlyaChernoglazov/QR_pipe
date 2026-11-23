use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct InstrumentSpec {
    /// price step in real price units (e.g. 1.0 for Si, 0.01 for USDRUBF/BR)
    pub tick: f64,
    #[serde(default)]
    pub lot: Option<i64>,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct SpecMap {
    /// fallback tick when neither symbol nor prefix rule matches
    pub default_tick: f64,
    pub symbols: BTreeMap<String, InstrumentSpec>,
    /// longest-prefix rules, e.g. "Si" -> tick for SiH5, SiM5, ...
    pub prefixes: BTreeMap<String, InstrumentSpec>,
}

impl Default for SpecMap {
    fn default() -> Self {
        Self {
            default_tick: 1.0,
            symbols: BTreeMap::new(),
            prefixes: BTreeMap::new(),
        }
    }
}

impl SpecMap {
    pub fn uniform(tick: f64) -> Self {
        Self {
            default_tick: tick,
            ..Self::default()
        }
    }
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("open instrument spec {}", path.display()))?;
        if path.extension().is_some_and(|s| s == "json") {
            serde_json::from_str(&text)
                .with_context(|| format!("parse instrument spec {}", path.display()))
        } else {
            toml::from_str(&text)
                .with_context(|| format!("parse instrument spec {}", path.display()))
        }
    }
    pub fn tick(&self, symbol: &str) -> f64 {
        if let Some(spec) = self.symbols.get(symbol) {
            return spec.tick;
        }
        if let Some(spec) = self
            .prefixes
            .iter()
            .filter(|(p, _)| symbol.starts_with(p.as_str()))
            .max_by_key(|(p, _)| p.len())
            .map(|(_, spec)| spec)
        {
            return spec.tick;
        }
        self.default_tick
    }
}
