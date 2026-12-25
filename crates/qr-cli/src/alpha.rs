//! `qr alpha` — alpha-research backends (see crates/qr-alpha).
use anyhow::Result;
use chrono::NaiveDate;
use clap::{Args, Subcommand};
use qr_calendar::{Calendar, InstrumentsMap};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Args)]
pub struct AlphaArgs {
    #[command(subcommand)]
    pub command: AlphaCommand,
}

#[derive(Subcommand)]
pub enum AlphaCommand {
    /// Aggressor event table for one (market, date): one row per aggressive
    /// order inside one timestamp packet, with pre/post-packet book state.
    Events {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        market: String,
        #[arg(long)]
        date: NaiveDate,
        /// Concrete symbols (comma-separated); families must be resolved
        /// upstream.
        #[arg(long, value_delimiter = ',')]
        symbols: Vec<String>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        calendar: Option<PathBuf>,
        #[arg(long, requires = "calendar")]
        section_map: Option<PathBuf>,
        /// Rebuild even if the output partitions already exist.
        #[arg(long)]
        force: bool,
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
    /// Per-event market context for one date: cross-instrument flow windows,
    /// forward mids and swept-side recovery, over both markets' events.
    Context {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        date: NaiveDate,
        /// Alpha output root holding `events/`; `context/` lands there.
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        force: bool,
    },
}

impl AlphaCommand {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Events {
                store,
                market,
                date,
                symbols,
                out,
                calendar,
                section_map,
                force,
                threads,
            } => {
                let calendar = calendar.map(Calendar::load).transpose()?.map(Arc::new);
                let section_map = Arc::new(match section_map {
                    Some(path) => InstrumentsMap::load(path)?,
                    None => InstrumentsMap::builtin(),
                });
                let threads = if threads == 0 {
                    std::thread::available_parallelism().map_or(1, usize::from)
                } else {
                    threads
                };
                let summary = qr_alpha::events(&qr_alpha::EventsArgs {
                    store,
                    market,
                    date,
                    symbols,
                    out,
                    calendar,
                    section_map,
                    force,
                    threads,
                })?;
                if !summary.skipped {
                    println!(
                        "alpha events done events={} trades={} unknown={} path={}",
                        summary.n_events,
                        summary.n_trades,
                        summary.n_trades_unknown,
                        summary.events_path.display()
                    );
                }
                Ok(())
            }
            Self::Context {
                store,
                date,
                out,
                force,
            } => {
                let summary = qr_alpha::context(&qr_alpha::ContextArgs {
                    store,
                    date,
                    out,
                    force,
                })?;
                if !summary.skipped {
                    println!(
                        "alpha context done rows={} instruments={} path={}",
                        summary.n_rows,
                        summary.n_instruments,
                        summary.path.display()
                    );
                }
                Ok(())
            }
        }
    }
}
