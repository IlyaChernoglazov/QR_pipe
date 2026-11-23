mod band;
pub(crate) mod book;
mod event;

pub(crate) use band::BandPlan;
pub(crate) use event::WindowPlan;

use crate::{Row, schema::FeaturePlan};
use band::BandSet;
use event::Windows;

pub(crate) struct FeatureEngine {
    windows: Option<Windows>,
    bands: [Option<BandSet>; 2],
    extra_columns: usize,
}

impl FeatureEngine {
    pub(crate) fn new(plan: &FeaturePlan) -> Self {
        Self {
            windows: plan.windows.as_ref().map(Windows::new),
            bands: std::array::from_fn(|i| {
                plan.bands
                    .as_ref()
                    .and_then(|plans| BandSet::new(&plans[i]))
            }),
            extra_columns: plan.extra_columns,
        }
    }

    pub(crate) fn update(&mut self, row: &mut Row) {
        row.event.resize(self.extra_columns, None);
        if let Some(windows) = &mut self.windows {
            windows.update(row);
        }
        for bands in self.bands.iter_mut().flatten() {
            bands.update(row);
        }
        row.warmup = self
            .bands
            .iter()
            .flatten()
            .any(|bands| !bands.complete(row.ts_ns));
    }
}
