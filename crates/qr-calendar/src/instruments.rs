use crate::Section;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prefix {
    pub prefix: String,
    pub section: Section,
    pub market: Option<String>,
}
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InstrumentsMap {
    pub markets: BTreeMap<String, Section>,
    pub symbols: BTreeMap<String, Section>,
    pub prefixes: Vec<Prefix>,
}
impl InstrumentsMap {
    pub fn builtin() -> Self {
        toml::from_str(include_str!("../../../config/instruments-map.toml"))
            .expect("valid built-in instrument map")
    }
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)?;
        let custom: Self = if path.extension().is_some_and(|s| s == "json") {
            serde_json::from_str(&text)?
        } else {
            toml::from_str(&text)?
        };
        let mut map = Self::builtin();
        map.markets.extend(custom.markets);
        map.symbols.extend(custom.symbols);
        for prefix in custom.prefixes {
            ensure!(!prefix.prefix.is_empty(), "empty instrument prefix");
            map.prefixes
                .retain(|p| p.prefix != prefix.prefix || p.market != prefix.market);
            map.prefixes.push(prefix);
        }
        Ok(map)
    }
    pub fn section(&self, market: &str, symbol: &str) -> Result<Section> {
        if let Some(section) = self.symbols.get(symbol) {
            return Ok(*section);
        }
        if let Some(rule) = self
            .prefixes
            .iter()
            .filter(|r| {
                symbol.starts_with(&r.prefix) && r.market.as_deref().is_none_or(|m| m == market)
            })
            .max_by_key(|r| r.prefix.len())
        {
            return Ok(rule.section);
        }
        self.markets
            .get(market)
            .copied()
            .with_context(|| format!("no section for market {market}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn config_exact_prefix_and_market_fallback() {
        let builtin = InstrumentsMap::builtin();
        assert_eq!(builtin.section("stock", "SBER").unwrap(), Section::Shares);
        assert_eq!(
            builtin.section("stock", "RU000A123").unwrap(),
            Section::Bonds
        );
        assert_eq!(
            builtin.section("stock", "SU26238RMFS4").unwrap(),
            Section::Bonds
        );
        assert_eq!(builtin.section("fx", "CNYRUB_TOM").unwrap(), Section::Fx);
        assert_eq!(
            builtin.section("futures", "SUZ5").unwrap(),
            Section::Futures
        );
        assert_eq!(builtin.section("fx", "RU000A123").unwrap(), Section::Fx);
        let root = tempfile::tempdir().unwrap();
        for (name, text) in [
            (
                "map.toml",
                "[symbols]\nSBER = 'bonds'\n[[prefixes]]\nprefix = 'RU000A1'\nsection = 'shares'\n",
            ),
            (
                "map.json",
                r#"{"symbols":{"SBER":"bonds"},"prefixes":[{"prefix":"RU000A1","section":"shares"}]}"#,
            ),
        ] {
            let path = root.path().join(name);
            std::fs::write(&path, text).unwrap();
            let map = InstrumentsMap::load(path).unwrap();
            assert_eq!(map.section("stock", "SBER").unwrap(), Section::Bonds);
            assert_eq!(map.section("stock", "RU000A123").unwrap(), Section::Shares);
            assert_eq!(map.section("stock", "RU000A999").unwrap(), Section::Bonds);
        }
        assert!(builtin.section("unknown", "X").is_err());
        let path = root.path().join("bad.json");
        std::fs::write(&path, r#"{"symbols":{"SBER":"invalid"}}"#).unwrap();
        assert!(InstrumentsMap::load(&path).is_err());
        std::fs::write(&path, r#"{"prefixes":[{"prefix":"","section":"shares"}]}"#).unwrap();
        assert!(InstrumentsMap::load(&path).is_err());
    }
}
