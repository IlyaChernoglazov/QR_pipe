use crate::{
    FeatureSessionPolicy, FeatureSpec,
    families::{BandPlan, WindowPlan, ideas::IdeasPlan, l3::L3Plan},
    labels,
};
use anyhow::{Result, ensure};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use std::{collections::HashSet, sync::Arc};

pub(crate) struct FeaturePlan {
    pub(crate) interval: i64,
    pub(crate) session_policy: FeatureSessionPolicy,
    pub(crate) schema: Arc<Schema>,
    pub(crate) extra_columns: usize,
    pub(crate) windows: Option<WindowPlan>,
    pub(crate) bands: Option<[BandPlan; 2]>,
    pub(crate) l3: Option<Arc<L3Plan>>,
    pub(crate) ideas: Option<Arc<IdeasPlan>>,
    pub(crate) labels: Arc<[labels::LabelKind]>,
    pub(crate) mid_asof: bool,
    pub(crate) label_schema: Option<Arc<Schema>>,
}

impl FeaturePlan {
    pub(crate) fn compile(interval: i64, spec: &FeatureSpec) -> Result<Self> {
        let mut names = Vec::new();
        let (windows, bands) = if interval == 0 {
            let windows = WindowPlan::compile(&spec.windows, &mut names)?;
            let calendar = BandPlan::compile(&spec.bands, false, &mut names)?;
            let activity = BandPlan::compile(&spec.evbands, true, &mut names)?;
            (Some(windows), Some([calendar, activity]))
        } else {
            (None, None)
        };
        ensure!(
            interval == 0 || spec.l3.is_none(),
            "L3 features require event mode"
        );
        let l3 = spec
            .l3
            .as_ref()
            .map(|spec| L3Plan::compile(spec, &mut names).map(Arc::new))
            .transpose()?;
        ensure!(
            interval == 0 || spec.ideas.is_none(),
            "ideas features require event mode"
        );
        let ideas = spec
            .ideas
            .as_ref()
            .map(|spec| IdeasPlan::compile(spec, &mut names).map(Arc::new))
            .transpose()?;
        let mut seen = HashSet::new();
        for name in &names {
            ensure!(seen.insert(name), "duplicate feature column: {name}");
        }
        let mut labels = labels::parse(&spec.labels)?;
        if let Some(mid_asof) = &spec.mid_asof {
            ensure!(interval == 0, "MidAsOf labels require event mode");
            labels.extend(mid_asof.compile()?);
        }
        let label_schema = (!labels.is_empty()).then(|| labels::LabelWriter::schema(&labels));
        Ok(Self {
            interval,
            session_policy: spec.session_policy,
            schema: base_schema(interval, &names),
            extra_columns: names.len(),
            windows,
            bands,
            l3,
            ideas,
            labels: labels.into(),
            mid_asof: spec.mid_asof.is_some(),
            label_schema,
        })
    }
}

fn base_schema(interval: i64, extra: &[String]) -> Arc<Schema> {
    let mut fields = vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new(
            "ts_ns",
            DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
            false,
        ),
        Field::new("bar_ns", DataType::Int64, false),
        Field::new("phase", DataType::Utf8, false),
        Field::new("tradable", DataType::Boolean, false),
    ];
    macro_rules! fields {
        ($kind:ident, $nullable:expr, $($name:ident),+ $(,)?) => {
            $(fields.push(Field::new(stringify!($name), DataType::$kind, $nullable));)+
        };
    }
    fields!(
        Int64,
        true,
        bid_px,
        bid_qty,
        ask_px,
        ask_qty,
        bid2_px,
        bid2_qty,
        ask2_px,
        ask2_qty,
        spread,
        microprice,
        depth_bid_l5,
        depth_ask_l5,
        vwap
    );
    fields!(
        Float64, true, mid, imb_l1, imb_l5, notional, mid_first, mid_last
    );
    fields!(Boolean, false, crossed, warmup);
    fields!(
        Int64,
        false,
        ofi,
        ofi_l5,
        volume,
        buy_aggr_volume,
        sell_aggr_volume,
        unknown_aggr_volume,
        bid_adds_vol,
        ask_adds_vol,
        bid_cancels_vol,
        ask_cancels_vol,
        hidden_fill_vol
    );
    fields!(
        UInt64,
        false,
        n_trades,
        bid_adds_n,
        ask_adds_n,
        bid_cancels_n,
        ask_cancels_n,
        market_adds_n,
        n_mid_changes,
        n_events,
        events_bid_n,
        events_ask_n,
        fill_bid_n,
        fill_ask_n,
        cancels_after_trade_n,
        clust_events
    );
    fields!(
        Int64, false, large_vol, bid_depl, bid_repl, ask_depl, ask_repl
    );
    fields!(Float64, true, gap_ns_sum, gap_ns_sq, prem, mid_hi, mid_lo);
    fields!(Float64, false, realized_var);
    fields.extend(
        extra
            .iter()
            .map(|name| Field::new(name, DataType::Float64, true)),
    );
    Arc::new(
        Schema::new(fields).with_metadata(
            [
                ("price_scale".into(), qr_core::PRICE_SCALE.to_string()),
                ("bar_ns".into(), interval.to_string()),
            ]
            .into(),
        ),
    )
}
