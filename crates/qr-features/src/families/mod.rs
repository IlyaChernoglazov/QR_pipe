mod band;
pub(crate) mod book;
mod event;
pub(crate) mod ideas;
mod ideas_clocks;
mod ideas_depth;
pub(crate) mod l3;

pub(crate) use band::BandPlan;
pub(crate) use event::WindowPlan;

use crate::{Row, schema::FeaturePlan};
use band::BandSet;
use event::Windows;
use std::sync::Arc;

pub(crate) struct FeatureEngine {
    plan: Arc<FeaturePlan>,
    segment: usize,
    windows: Option<Windows>,
    bands: [Option<BandSet>; 2],
}

impl FeatureEngine {
    pub(crate) fn new(plan: &Arc<FeaturePlan>) -> Self {
        Self {
            plan: Arc::clone(plan),
            segment: 0,
            windows: plan.windows.as_ref().map(Windows::new),
            bands: std::array::from_fn(|i| {
                plan.bands
                    .as_ref()
                    .and_then(|plans| BandSet::new(&plans[i]))
            }),
        }
    }

    pub(crate) fn update(&mut self, row: &mut Row) {
        if self.segment != row.calculation_segment {
            *self = Self::new(&self.plan);
            self.segment = row.calculation_segment;
        }
        row.event.resize(self.plan.extra_columns, None);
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
