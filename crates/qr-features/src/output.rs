use crate::Row;
use anyhow::Result;
use arrow_array::{
    ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray,
    TimestampNanosecondArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use parquet::{arrow::ArrowWriter, basic::Compression, file::properties::WriterProperties};
use std::time::{Duration, Instant};
use std::{fs::File, path::Path, sync::Arc};

#[derive(Default)]
struct Profile {
    windows: Duration,
    columns: Duration,
    encode: Duration,
}

pub(crate) struct Writer {
    writer: ArrowWriter<File>,
    schema: Arc<Schema>,
    rows: Vec<Row>,
    interval: i64,
    event: Option<crate::event::Windows>,
    band_cal: Option<crate::band::BandSet>,
    band_act: Option<crate::band::BandSet>,
    cal_specs: Vec<String>,
    act_specs: Vec<String>,
    extra: Vec<String>,
    extra_order: Vec<usize>,
    profile: Option<Profile>,
}
impl Writer {
    pub(crate) fn new_event(
        path: &Path,
        interval: i64,
        windows: &[String],
        cal_specs: &[String],
        act_specs: &[String],
    ) -> Result<Self> {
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
            Int64,
            false,
            large_vol,
            bid_depl,
            bid_repl,
            ask_depl,
            ask_repl
        );
        fields!(
            Float64,
            true,
            gap_ns_sum,
            gap_ns_sq,
            prem,
            mid_hi,
            mid_lo
        );
        fields!(Float64, false, realized_var);
        let extra = if interval == 0 {
            let mut names = crate::event::Windows::names(windows);
            names.extend(crate::band::BandSet::names(cal_specs, act_specs)?);
            names
        } else {
            Vec::new()
        };
        for name in &extra {
            fields.push(Field::new(name, DataType::Float64, true));
        }
        let schema = Arc::new(
            Schema::new(fields).with_metadata(
                [
                    ("price_scale".into(), qr_core::PRICE_SCALE.to_string()),
                    ("bar_ns".into(), interval.to_string()),
                ]
                .into(),
            ),
        );
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(Default::default()))
            .set_max_row_group_size(65_536)
            .build();
        let writer = ArrowWriter::try_new(File::create(path)?, schema.clone(), Some(props))?;
        let mut extra_order: Vec<_> = (0..extra.len()).collect();
        extra_order.sort_by_key(|&index| &extra[index]);
        Ok(Self {
            writer,
            schema,
            rows: Vec::new(),
            interval,
            event: if interval == 0 {
                Some(crate::event::Windows::new(windows)?)
            } else {
                None
            },
            band_cal: if interval == 0 && !cal_specs.is_empty() {
                Some(crate::band::BandSet::calendar(cal_specs)?)
            } else {
                None
            },
            band_act: if interval == 0 && !act_specs.is_empty() {
                Some(crate::band::BandSet::activity(act_specs)?)
            } else {
                None
            },
            cal_specs: cal_specs.to_vec(),
            act_specs: act_specs.to_vec(),
            extra,
            extra_order,
            profile: std::env::var_os("QR_FEATURES_PROFILE").map(|_| Profile::default()),
        })
    }
    pub(crate) fn push(&mut self, mut row: Row) -> Result<()> {
        if let Some(event) = &mut self.event {
            let started = self.profile.as_ref().map(|_| Instant::now());
            event.update(&mut row);
            if let Some(started) = started {
                self.profile.as_mut().unwrap().windows += started.elapsed();
            }
        }
        if let Some(bands) = &mut self.band_cal {
            bands.update(&mut row);
        }
        if let Some(bands) = &mut self.band_act {
            bands.update(&mut row);
        }
        row.warmup = self
            .band_cal
            .as_ref()
            .is_some_and(|b| !b.complete(row.ts_ns))
            || self
                .band_act
                .as_ref()
                .is_some_and(|b| !b.complete(row.ts_ns));
        self.rows.push(row);
        if self.rows.len() >= 16_384 {
            self.flush()?;
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        if self.rows.is_empty() {
            return Ok(());
        }
        let started = self.profile.as_ref().map(|_| Instant::now());
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(
                self.rows.iter().map(|r| r.symbol.as_str()),
            )),
            Arc::new(
                TimestampNanosecondArray::from_iter_values(self.rows.iter().map(|r| r.ts_ns))
                    .with_timezone("UTC"),
            ),
            Arc::new(Int64Array::from(vec![self.interval; self.rows.len()])),
            Arc::new(StringArray::from_iter_values(
                self.rows.iter().map(|r| r.phase.as_str()),
            )),
            Arc::new(BooleanArray::from(
                self.rows.iter().map(|r| r.tradable).collect::<Vec<_>>(),
            )),
        ];
        macro_rules! columns {
            ($array:ident, $($name:ident),+ $(,)?) => {
                $(columns.push(Arc::new($array::from(self.rows.iter().map(|r| r.$name).collect::<Vec<_>>())));)+
            };
        }
        columns!(
            Int64Array,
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
        columns!(
            Float64Array,
            mid,
            imb_l1,
            imb_l5,
            notional,
            mid_first,
            mid_last
        );
        columns!(BooleanArray, crossed, warmup);
        columns!(
            Int64Array,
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
        columns!(
            UInt64Array,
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
        columns!(
            Int64Array,
            large_vol,
            bid_depl,
            bid_repl,
            ask_depl,
            ask_repl
        );
        columns!(
            Float64Array,
            gap_ns_sum,
            gap_ns_sq,
            prem,
            mid_hi,
            mid_lo
        );
        columns!(Float64Array, realized_var);
        let mut extra_columns: Vec<_> = self
            .extra
            .iter()
            .map(|_| Vec::with_capacity(self.rows.len()))
            .collect();
        for row in &self.rows {
            anyhow::ensure!(row.event.len() == self.extra.len(), "event column mismatch");
            for (&index, value) in self.extra_order.iter().zip(row.event.values()) {
                extra_columns[index].push(*value);
            }
        }
        for column in extra_columns {
            columns.push(Arc::new(Float64Array::from(column)));
        }
        if let Some(started) = started {
            self.profile.as_mut().unwrap().columns += started.elapsed();
        }
        let started = self.profile.as_ref().map(|_| Instant::now());
        self.writer
            .write(&RecordBatch::try_new(self.schema.clone(), columns)?)?;
        if let Some(started) = started {
            self.profile.as_mut().unwrap().encode += started.elapsed();
        }
        self.rows.clear();
        Ok(())
    }
    pub(crate) fn close(mut self) -> Result<()> {
        self.flush()?;
        let started = self.profile.as_ref().map(|_| Instant::now());
        self.writer.close()?;
        if let Some(mut profile) = self.profile {
            profile.encode += started.unwrap().elapsed();
            eprintln!(
                "features profile windows_s={:.6} columns_s={:.6} encode_s={:.6}",
                profile.windows.as_secs_f64(),
                profile.columns.as_secs_f64(),
                profile.encode.as_secs_f64()
            );
        }
        Ok(())
    }
    pub(crate) fn finish_symbol(&mut self) -> Result<()> {
        self.flush()?;
        if self.event.is_some() {
            let names = self
                .extra
                .iter()
                .filter_map(|n| n.strip_prefix("ofi_sum_").map(String::from))
                .collect::<Vec<_>>();
            self.event = Some(crate::event::Windows::new(&names)?);
        }
        if self.band_cal.is_some() {
            self.band_cal = Some(crate::band::BandSet::calendar(&self.cal_specs)?);
        }
        if self.band_act.is_some() {
            self.band_act = Some(crate::band::BandSet::activity(&self.act_specs)?);
        }
        let started = self.profile.as_ref().map(|_| Instant::now());
        self.writer.flush()?;
        if let Some(started) = started {
            self.profile.as_mut().unwrap().encode += started.elapsed();
        }
        Ok(())
    }
}
