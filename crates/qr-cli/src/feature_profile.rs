use anyhow::{Context, Result, ensure};
use clap::Args;
use qr_features::{FeatureSessionPolicy, FeatureSpec, IdeasSpec, L3Spec, MidAsOfSpec};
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
    #[serde(skip)]
    labels: Option<Vec<String>>,
    #[arg(skip)]
    #[serde(rename = "labels")]
    profile_labels: Option<Box<ProfileLabels>>,
    #[arg(long)]
    tick: Option<f64>,
    #[arg(long)]
    threads: Option<usize>,
    #[arg(skip)]
    session_policy: Option<FeatureSessionPolicy>,
    #[arg(skip)]
    l3: Option<Box<L3Spec>>,
    #[arg(skip)]
    ideas: Option<Box<IdeasSpec>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ProfileLabels {
    Legacy(Vec<String>),
    MidAsOf(MidAsOfSpec),
}

pub(crate) struct Resolved {
    pub(crate) bar: String,
    pub(crate) large_lots: i64,
    pub(crate) threads: usize,
    pub(crate) spec: FeatureSpec,
}

impl FeatureOptions {
    pub(crate) fn resolve(self, profile: Option<&Path>, futures: bool) -> Result<Resolved> {
        let file = match profile {
            Some(path) => {
                let source = std::fs::read_to_string(path)
                    .with_context(|| format!("read feature profile {}", path.display()))?;
                toml::from_str(&source)
                    .with_context(|| format!("parse feature profile {}", path.display()))?
            }
            None => Self::default(),
        };
        self.merge(file, profile.is_some(), futures)
    }

    fn merge(self, file: Self, profiled: bool, futures: bool) -> Result<Resolved> {
        let bar = self
            .bar
            .or(file.bar)
            .unwrap_or_else(|| if profiled { "event" } else { "1s" }.into());
        let session_policy = file.session_policy.unwrap_or_else(|| {
            if profiled && futures && bar == "event" {
                FeatureSessionPolicy::ResetAtClearing
            } else {
                FeatureSessionPolicy::Carry
            }
        });
        ensure!(
            session_policy != FeatureSessionPolicy::ResetAtClearing || bar == "event",
            "reset_at_clearing requires event mode"
        );
        ensure!(
            file.l3.is_none() || bar == "event",
            "L3 features require event mode"
        );
        ensure!(
            file.ideas.is_none() || bar == "event",
            "ideas features require event mode"
        );
        let (legacy_labels, mid_asof) = match file.profile_labels.map(|labels| *labels) {
            Some(ProfileLabels::Legacy(labels)) => (labels, None),
            Some(ProfileLabels::MidAsOf(spec)) => (Vec::new(), Some(spec)),
            None => (Vec::new(), None),
        };
        ensure!(
            mid_asof.is_none() || bar == "event",
            "MidAsOf labels require event mode"
        );
        Ok(Resolved {
            bar,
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
                labels: self.labels.unwrap_or(legacy_labels),
                mid_asof,
                tick: self.tick.or(file.tick).unwrap_or(1.0),
                session_policy,
                l3: file.l3.map(|spec| *spec),
                ideas: file.ideas.map(|spec| *spec),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::{Cli, Command};
    use clap::Parser;

    #[test]
    fn native_label_profile_is_event_only_and_keeps_legacy_cli_labels() {
        let source = include_str!("../../../config/features-forts-targets.toml");
        let file = toml::from_str(source).unwrap();
        let options = super::FeatureOptions {
            labels: Some(vec!["dir:1s".into()]),
            ..Default::default()
        };
        let result = options.merge(file, true, true).unwrap();
        assert_eq!(result.spec.labels, ["dir:1s"]);
        let mid_asof = result.spec.mid_asof.unwrap();
        assert_eq!(mid_asof.asof_horizons, ["100ms", "1s"]);
        assert_eq!(mid_asof.direction_dead_zone_ticks, Some(0.5));
        let options = super::FeatureOptions {
            bar: Some("1s".into()),
            ..Default::default()
        };
        assert!(
            options
                .merge(toml::from_str(source).unwrap(), true, true)
                .is_err()
        );
    }
    use qr_features::FeatureSessionPolicy;

    #[test]
    fn ideas_example_enables_projections_alongside_l3() {
        let source = include_str!("../../../config/features-forts-ideas.toml");
        let result = super::FeatureOptions::default()
            .merge(toml::from_str(source).unwrap(), true, true)
            .unwrap();
        assert!(result.spec.l3.is_some());
        let ideas = result.spec.ideas.unwrap();
        assert_eq!(ideas.depth.unwrap().depths, [1, 4, 8]);
        assert_eq!(ideas.clocks.unwrap().activity_ema_half_lives, [64]);
        assert!(ideas.context.is_some());
    }

    #[test]
    fn forts_l3_example_is_opt_in_and_event_only() {
        use super::FeatureOptions;

        let source = include_str!("../../../config/features-forts-l3.toml");
        let file = toml::from_str(source).unwrap();
        let resolved = FeatureOptions::default().merge(file, true, true).unwrap();
        assert_eq!(resolved.bar, "event");
        assert_eq!(
            resolved.spec.session_policy,
            FeatureSessionPolicy::ResetAtClearing
        );
        assert_eq!(resolved.spec.l3.unwrap().queue_depths, [1, 2, 5]);
        assert!(
            FeatureOptions::default()
                .resolve(None, true)
                .unwrap()
                .spec
                .l3
                .is_none()
        );
        let options = FeatureOptions {
            bar: Some("1s".into()),
            ..FeatureOptions::default()
        };
        assert_eq!(
            options
                .merge(
                    toml::from_str(&source.replace("reset_at_clearing", "carry")).unwrap(),
                    true,
                    true
                )
                .err()
                .unwrap()
                .to_string(),
            "L3 features require event mode",
        );
    }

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
        let resolved = options.merge(file, true, true).unwrap();
        assert_eq!(resolved.bar, "event");
        assert_eq!(resolved.large_lots, 7);
        assert_eq!(resolved.threads, 3);
        assert_eq!(resolved.spec.windows, ["1s", "2s"]);
        assert_eq!(resolved.spec.labels, ["race1"]);
        assert_eq!(resolved.spec.tick, 2.0);
        assert_eq!(
            resolved.spec.session_policy,
            FeatureSessionPolicy::ResetAtClearing
        );

        let legacy = super::FeatureOptions::default()
            .resolve(None, true)
            .unwrap();
        assert_eq!(legacy.bar, "1s");
        assert_eq!(legacy.spec.windows, ["10ms", "100ms", "1s", "10s"]);
        assert_eq!(legacy.spec.session_policy, FeatureSessionPolicy::Carry);

        let file = toml::from_str("session_policy = 'carry'").unwrap();
        let explicit = super::FeatureOptions::default()
            .merge(file, true, true)
            .unwrap();
        assert_eq!(explicit.spec.session_policy, FeatureSessionPolicy::Carry);
    }
}
