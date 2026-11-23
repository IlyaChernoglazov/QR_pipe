use crate::{Row, schema::FeaturePlan};
use anyhow::Result;
use arrow_array::{
    ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray,
    TimestampNanosecondArray, UInt64Array,
};
use arrow_schema::Schema;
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
    extra_columns: usize,
    profile: Option<Profile>,
}
impl Writer {
    pub(crate) fn new(path: &Path, plan: &FeaturePlan) -> Result<Self> {
        let schema = plan.schema.clone();
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(Default::default()))
            .set_max_row_group_size(65_536)
            .build();
        let writer = ArrowWriter::try_new(File::create(path)?, schema.clone(), Some(props))?;
        Ok(Self {
            writer,
            schema,
            rows: Vec::new(),
            interval: plan.interval,
            extra_columns: plan.extra_columns,
            profile: std::env::var_os("QR_FEATURES_PROFILE").map(|_| Profile::default()),
        })
    }
    pub(crate) fn measure(&self) -> Option<Instant> {
        self.profile.as_ref().map(|_| Instant::now())
    }
    pub(crate) fn record_windows(&mut self, start: Option<Instant>) {
        if let Some(start) = start {
            self.profile.as_mut().unwrap().windows += start.elapsed();
        }
    }
    pub(crate) fn push(&mut self, row: Row) -> Result<()> {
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
        for index in 0..self.extra_columns {
            columns.push(Arc::new(Float64Array::from_iter(
                self.rows.iter().map(|row| row.event[index]),
            )));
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
        let started = self.profile.as_ref().map(|_| Instant::now());
        self.writer.flush()?;
        if let Some(started) = started {
            self.profile.as_mut().unwrap().encode += started.elapsed();
        }
        Ok(())
    }
}
