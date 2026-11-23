use anyhow::{Context, Result};
use clap::Args;
use qr_features::FeatureSpec;
use serde::Deserialize;
use std::path::Path;

#[derive(Args, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FeatureOptions {
    #[arg(long)]
    bar: Option<String>,
    #[arg(long, value_delimiter = ',')]
    windows: Option<Vec<String>>,
    #[arg(long, value_delimiter = ',')]
    bands: Option<Vec<String>>,
    #[arg(long, value_delimiter = ',')]
    evbands: Option<Vec<String>>,
    #[arg(long)]
    large_lots: Option<i64>,
    #[arg(long, value_delimiter = ',')]
    labels: Option<Vec<String>>,
    #[arg(long)]
    tick: Option<f64>,
    #[arg(long)]
    threads: Option<usize>,
}

pub(crate) struct Resolved {
    pub(crate) bar: String,
    pub(crate) large_lots: i64,
    pub(crate) threads: usize,
    pub(crate) spec: FeatureSpec,
}

impl FeatureOptions {
    pub(crate) fn resolve(self, profile: Option<&Path>) -> Result<Resolved> {
        let file = match profile {
            Some(path) => {
                let source = std::fs::read_to_string(path)
                    .with_context(|| format!("read feature profile {}", path.display()))?;
                toml::from_str(&source)
                    .with_context(|| format!("parse feature profile {}", path.display()))?
            }
            None => Self::default(),
        };
        Ok(self.merge(file, profile.is_some()))
    }

    fn merge(self, file: Self, profiled: bool) -> Resolved {
        Resolved {
            bar: self
                .bar
                .or(file.bar)
                .unwrap_or_else(|| if profiled { "event" } else { "1s" }.into()),
            large_lots: self.large_lots.or(file.large_lots).unwrap_or(50),
            threads: self
                .threads
                .or(file.threads)
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from)),
            spec: FeatureSpec {
                windows: self
                    .windows
                    .or(file.windows)
                    .unwrap_or_else(|| ["10ms", "100ms", "1s", "10s"].map(String::from).into()),
                bands: self.bands.or(file.bands).unwrap_or_default(),
                evbands: self.evbands.or(file.evbands).unwrap_or_default(),
                labels: self.labels.or(file.labels).unwrap_or_default(),
                tick: self.tick.or(file.tick).unwrap_or(1.0),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Cli, Command};
    use clap::Parser;

    #[test]
    fn explicit_cli_values_override_profile_but_implicit_defaults_do_not() {
        let cli = Cli::try_parse_from([
            "qr",
            "features",
            "--store",
            "store",
            "--market",
            "futures",
            "--date",
            "2025-11-05",
            "--profile",
            "features.toml",
            "--windows",
            "1s,2s",
            "--tick",
            "2",
        ])
        .unwrap();
        let Command::Features {
            options, profile, ..
        } = cli.command
        else {
            panic!("expected features");
        };
        assert_eq!(profile.unwrap().to_str(), Some("features.toml"));
        let file = toml::from_str(
            "windows = ['50ms']\nlarge_lots = 7\nthreads = 3\ntick = 5\nlabels = ['race1']",
        )
        .unwrap();
        let resolved = options.merge(file, true);
        assert_eq!(resolved.bar, "event");
        assert_eq!(resolved.large_lots, 7);
        assert_eq!(resolved.threads, 3);
        assert_eq!(resolved.spec.windows, ["1s", "2s"]);
        assert_eq!(resolved.spec.labels, ["race1"]);
        assert_eq!(resolved.spec.tick, 2.0);

        let legacy = super::FeatureOptions::default().resolve(None).unwrap();
        assert_eq!(legacy.bar, "1s");
        assert_eq!(legacy.spec.windows, ["10ms", "100ms", "1s", "10s"]);
    }
}
