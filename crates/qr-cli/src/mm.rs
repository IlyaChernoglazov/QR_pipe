//! `qr mm` — market-making backend (see crates/qr-mm).
use anyhow::Result;
use clap::{Args, Subcommand};
use qr_mm::build::BuildArgs;
use qr_mm::markout::MarkoutArgs;
use std::path::PathBuf;

#[derive(Subcommand)]
pub enum MmCommand {
    /// Build decision table + fill tape + midpath for one symbol-day.
    Build {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        market: String,
        #[arg(long)]
        date: String,
        #[arg(long)]
        symbol: String,
        #[arg(long)]
        cross_symbol: Option<String>,
        #[arg(long)]
        cache: PathBuf,
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        spec: PathBuf,
    },
    /// Markout sums for one or more fair-value columns over cached artifacts.
    Markout {
        #[arg(long)]
        cache: PathBuf,
        #[arg(long)]
        date: String,
        #[arg(long)]
        symbol: String,
        #[arg(long)]
        fv: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, value_delimiter = ',')]
        deltas: Vec<f64>,
        #[arg(long, value_delimiter = ',')]
        horizons: Vec<String>,
        #[arg(long, value_delimiter = ',')]
        models: Vec<String>,
        #[arg(long, default_value_t = 0.0)]
        fee_ticks: f64,
        #[arg(long, value_delimiter = ',')]
        dev_edges: Option<Vec<f64>>,
    },
}

impl MmCommand {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Build {
                store,
                market,
                date,
                symbol,
                cross_symbol,
                cache,
                config,
                spec,
            } => qr_mm::build::run(&BuildArgs {
                store,
                market,
                date,
                symbol,
                cross_symbol,
                cache,
                config,
                spec,
            }),
            Self::Markout {
                cache,
                date,
                symbol,
                fv,
                out,
                deltas,
                horizons,
                models,
                fee_ticks,
                dev_edges,
            } => qr_mm::markout::run(&MarkoutArgs {
                cache,
                date,
                symbol,
                fv,
                out,
                deltas,
                horizons,
                models,
                fee_ticks,
                dev_edges,
            }),
        }
    }
}

#[derive(Args)]
pub struct MmArgs {
    #[command(subcommand)]
    pub command: MmCommand,
}
