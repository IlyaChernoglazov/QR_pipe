use anyhow::Result;
use arrow_array::{
    ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::{arrow::ArrowWriter, basic::Compression, file::properties::WriterProperties};
use serde_json::Value;
use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::Arc,
};

pub(crate) struct Table {
    writer: ArrowWriter<File>,
    schema: Arc<Schema>,
    pub(crate) rows: Vec<Value>,
}
impl Table {
    pub(crate) fn new(path: &Path, fields: &[(&str, DataType)]) -> Result<Self> {
        let schema = Arc::new(
            Schema::new(
                fields
                    .iter()
                    .map(|(n, t)| Field::new(*n, t.clone(), true))
                    .collect::<Vec<_>>(),
            )
            .with_metadata([("price_scale".into(), qr_core::PRICE_SCALE.to_string())].into()),
        );
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(Default::default()))
            .set_max_row_group_size(16_384)
            .build();
        Ok(Self {
            writer: ArrowWriter::try_new(File::create(path)?, schema.clone(), Some(props))?,
            schema,
            rows: Vec::new(),
        })
    }
    pub(crate) fn push(&mut self, row: Value) -> Result<()> {
        self.rows.push(row);
        if self.rows.len() >= 4096 {
            self.flush()?;
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        if self.rows.is_empty() {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = self
            .schema
            .fields()
            .iter()
            .map(|f| {
                let values = || self.rows.iter().map(|v| &v[f.name()]);
                match f.data_type() {
                    DataType::UInt64 => Arc::new(UInt64Array::from(
                        values().map(Value::as_u64).collect::<Vec<_>>(),
                    )) as ArrayRef,
                    DataType::Int64 => Arc::new(Int64Array::from(
                        values().map(Value::as_i64).collect::<Vec<_>>(),
                    )) as ArrayRef,
                    DataType::Float64 => Arc::new(Float64Array::from(
                        values().map(Value::as_f64).collect::<Vec<_>>(),
                    )),
                    DataType::Boolean => Arc::new(BooleanArray::from(
                        values().map(Value::as_bool).collect::<Vec<_>>(),
                    )),
                    _ => Arc::new(StringArray::from(
                        values().map(Value::as_str).collect::<Vec<_>>(),
                    )),
                }
            })
            .collect();
        self.writer
            .write(&RecordBatch::try_new(self.schema.clone(), cols)?)?;
        self.rows.clear();
        Ok(())
    }
    pub(crate) fn close(mut self) -> Result<()> {
        self.flush()?;
        self.writer.close()?;
        Ok(())
    }
}
pub(crate) struct Output {
    dir: PathBuf,
    pub orders: Table,
    pub fills: Table,
    pub positions: Table,
    pub funding: Option<Table>,
    pub deliveries: Option<Table>,
    pub markouts: Option<Table>,
    strategy_log: Option<Table>,
}
impl Output {
    pub(crate) fn new(
        dir: &Path,
        fx: bool,
        with_funding: bool,
        with_spot: bool,
        markout_horizons: &[i64],
    ) -> Result<Self> {
        use DataType::*;
        let mut position_fields = vec![
            ("ts_ns", Int64),
            ("symbol", Utf8),
            ("position", Int64),
            ("cash", Float64),
            ("mid", Float64),
            ("pnl_gross", Float64),
            ("pnl_net", Float64),
            ("fees", Float64),
        ];
        if fx {
            position_fields.push(("fx_rate", Float64));
        }
        if with_funding {
            position_fields.push(("funding", Float64));
        }
        Ok(Self {
            orders: Table::new(
                &dir.join("orders.parquet"),
                &[
                    ("id", UInt64),
                    ("ts_ns", Int64),
                    ("symbol", Utf8),
                    ("side", Utf8),
                    ("price", Int64),
                    ("qty", Int64),
                    ("remaining", Int64),
                    ("status", Utf8),
                    ("reason", Utf8),
                    ("phase", Utf8),
                    ("queue_ahead", Int64),
                    ("level_qty", Int64),
                ],
            )?,
            fills: Table::new(
                &dir.join("fills.parquet"),
                &[
                    ("order_id", UInt64),
                    ("ts_ns", Int64),
                    ("symbol", Utf8),
                    ("side", Utf8),
                    ("price", Int64),
                    ("qty", Int64),
                    ("maker", Boolean),
                    ("queue_ahead", Int64),
                    ("latency_ns", Int64),
                    ("fee", Float64),
                    ("notional", Float64),
                    ("phase", Utf8),
                    ("tradable", Boolean),
                    ("liquidation", Boolean),
                    ("trade_id", UInt64),
                    ("trade_volume", Int64),
                    ("trade_price", Int64),
                    ("trade_through", Boolean),
                ],
            )?,
            positions: Table::new(&dir.join("positions.parquet"), &position_fields)?,
            funding: if with_funding {
                Some(Table::new(
                    &dir.join("funding.parquet"),
                    &[
                        ("ts_ns", Int64),
                        ("trading_day", Utf8),
                        ("symbol", Utf8),
                        ("position", Int64),
                        ("swaprate", Float64),
                        ("lot", Float64),
                        ("amount", Float64),
                        ("fee", Float64),
                    ],
                )?)
            } else {
                None
            },
            deliveries: if with_spot {
                Some(Table::new(
                    &dir.join("deliveries.parquet"),
                    &[
                        ("date", Utf8),
                        ("group", Utf8),
                        ("cny", Int64),
                        ("mark", Float64),
                    ],
                )?)
            } else {
                None
            },
            markouts: if markout_horizons.is_empty() {
                None
            } else {
                let mut fields = vec![
                    ("order_id", UInt64),
                    ("ts_ns", Int64),
                    ("symbol", Utf8),
                    ("side", Utf8),
                    ("price", Int64),
                    ("qty", Int64),
                    ("maker", Boolean),
                    ("liquidation", Boolean),
                    ("trade_through", Boolean),
                    ("mid_pre", Float64),
                ];
                for h in markout_horizons {
                    fields.push((
                        Box::leak(format!("mid_{}ms", h / 1_000_000).into_boxed_str()),
                        Float64,
                    ));
                }
                Some(Table::new(&dir.join("markouts.parquet"), &fields)?)
            },
            dir: dir.to_path_buf(),
            strategy_log: None,
        })
    }
    pub(crate) fn record(
        &mut self,
        ts_ns: i64,
        kind: &str,
        key: &str,
        value: f64,
        text: &str,
    ) -> Result<()> {
        if self.strategy_log.is_none() {
            use DataType::*;
            self.strategy_log = Some(Table::new(
                &self.dir.join("strategy_log.parquet"),
                &[
                    ("ts_ns", Int64),
                    ("kind", Utf8),
                    ("key", Utf8),
                    ("value", Float64),
                    ("text", Utf8),
                ],
            )?);
        }
        self.strategy_log.as_mut().unwrap().push(
            serde_json::json!({"ts_ns":ts_ns,"kind":kind,"key":key,"value":value,"text":text}),
        )?;
        Ok(())
    }
    pub(crate) fn close(self) -> Result<()> {
        self.orders.close()?;
        self.fills.close()?;
        self.positions.close()?;
        if let Some(funding) = self.funding {
            funding.close()?;
        }
        if let Some(deliveries) = self.deliveries {
            deliveries.close()?;
        }
        if let Some(markouts) = self.markouts {
            markouts.close()?;
        }
        if let Some(log) = self.strategy_log {
            log.close()?;
        }
        Ok(())
    }
}
