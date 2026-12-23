use crate::*;
use arrow_array::{
    Array, Float64Array, Int64Array, LargeStringArray, StringArray, StringViewArray,
};
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use std::collections::VecDeque;

pub(crate) struct Signal {
    rows: BTreeMap<String, VecDeque<(i64, f64)>>,
    latest: BTreeMap<String, (i64, f64)>,
    entry: f64,
    exit: f64,
    size: i64,
    latency: i64,
    expiry: i64,
    sources: BTreeMap<String, Source>,
    cooldown: i64,
    last_order: BTreeMap<String, i64>,
}
pub(crate) struct Source {
    reader: ParquetRecordBatchReader,
    batch: Option<arrow_array::RecordBatch>,
    row: usize,
    cols: Vec<String>,
    last: Option<i64>,
}
impl Source {
    /// Streaming cursor over a `symbol,known_at_ns,score` parquet restricted
    /// to `symbol` (row-group min/max statistics skip foreign groups).
    pub(crate) fn open(path: &Path, symbol: &str) -> Result<Self> {
        Self::open_cols(path, symbol, &["score"])
    }
    /// Same cursor reading several named Float64 columns per row.
    pub(crate) fn open_cols(path: &Path, symbol: &str, cols: &[&str]) -> Result<Self> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
        for name in ["symbol", "known_at_ns"]
            .into_iter()
            .chain(cols.iter().copied())
        {
            builder.schema().index_of(name)?;
        }
        let index = builder.schema().index_of("symbol")?;
        let groups = builder
            .metadata()
            .row_groups()
            .iter()
            .enumerate()
            .filter_map(|(i, g)| {
                let keep = g.column(index).statistics().is_none_or(|s| {
                    s.min_bytes_opt().is_none_or(|min| min <= symbol.as_bytes())
                        && s.max_bytes_opt().is_none_or(|max| max >= symbol.as_bytes())
                });
                keep.then_some(i)
            })
            .collect();
        let reader = builder
            .with_row_groups(groups)
            .with_batch_size(256)
            .build()?;
        Ok(Self {
            reader,
            batch: None,
            row: 0,
            cols: cols.iter().map(|c| c.to_string()).collect(),
            last: None,
        })
    }
    pub(crate) fn next(&mut self, symbol: &str, latency: i64) -> Result<Option<(i64, Vec<f64>)>> {
        loop {
            if let Some(b) = &self.batch {
                while self.row < b.num_rows() {
                    let i = self.row;
                    self.row += 1;
                    let symbols = b.column_by_name("symbol").context("symbol required")?;
                    ensure!(!symbols.is_null(i), "null symbol");
                    let name = if let Some(a) = symbols.as_any().downcast_ref::<StringArray>() {
                        a.value(i)
                    } else if let Some(a) = symbols.as_any().downcast_ref::<LargeStringArray>() {
                        a.value(i)
                    } else if let Some(a) = symbols.as_any().downcast_ref::<StringViewArray>() {
                        a.value(i)
                    } else {
                        anyhow::bail!("symbol must be UTF8")
                    };
                    if name != symbol {
                        continue;
                    }
                    let times = b
                        .column_by_name("known_at_ns")
                        .and_then(|a| a.as_any().downcast_ref::<Int64Array>())
                        .context("known_at_ns must be Int64")?;
                    let mut vals = Vec::with_capacity(self.cols.len());
                    for col in &self.cols {
                        let a = b
                            .column_by_name(col)
                            .and_then(|a| a.as_any().downcast_ref::<Float64Array>())
                            .with_context(|| format!("{col} must be Float64"))?;
                        ensure!(
                            !a.is_null(i) && a.value(i).is_finite(),
                            "null/nonfinite signal"
                        );
                        vals.push(a.value(i));
                    }
                    ensure!(!times.is_null(i), "null/nonfinite signal");
                    let ready = times
                        .value(i)
                        .checked_add(latency)
                        .context("signal timestamp overflow")?;
                    ensure!(
                        self.last.is_none_or(|t| t < ready),
                        "signals must be unique and increasing per symbol"
                    );
                    self.last = Some(ready);
                    return Ok(Some((ready, vals)));
                }
            }
            self.batch = self.reader.next().transpose()?;
            self.row = 0;
            if self.batch.is_none() {
                return Ok(None);
            }
        }
    }
}
impl Signal {
    pub(crate) fn new(c: &Config) -> Result<Self> {
        ensure!(
            c.params.keys().all(|k| [
                "path",
                "entry_threshold",
                "exit_threshold",
                "max_position",
                "signal_latency_ns",
                "max_age_ns",
                "cooldown_ns"
            ]
            .contains(&k.as_str())),
            "unknown signal parameter"
        );
        let float = |key: &str, default: f64| -> Result<f64> {
            c.params
                .get(key)
                .map(|v| {
                    v.as_float()
                        .or_else(|| v.as_integer().map(|x| x as f64))
                        .context("numeric threshold required")
                })
                .unwrap_or(Ok(default))
        };
        let integer = |key: &str, default: i64| -> Result<i64> {
            c.params
                .get(key)
                .map(|v| v.as_integer().context("integer signal parameter required"))
                .unwrap_or(Ok(default))
        };
        let mut s = Self {
            rows: BTreeMap::new(),
            latest: BTreeMap::new(),
            entry: float("entry_threshold", 0.0001)?,
            exit: float("exit_threshold", 0.0)?,
            size: integer("max_position", 1)?,
            latency: integer("signal_latency_ns", 0)?,
            expiry: integer("max_age_ns", 60 * SECOND)?,
            sources: BTreeMap::new(),
            cooldown: integer("cooldown_ns", 0)?,
            last_order: BTreeMap::new(),
        };
        ensure!(
            s.entry.is_finite()
                && s.exit.is_finite()
                && s.entry >= s.exit
                && s.exit >= 0.0
                && s.size > 0
                && s.size <= c.max_position
                && s.latency >= 0
                && s.expiry > 0,
            "invalid signal parameters"
        );
        ensure!(s.cooldown >= 0, "negative cooldown");
        let path = c
            .params
            .get("path")
            .and_then(|v| v.as_str())
            .context("signal path required")?;
        for symbol in &c.symbols {
            s.sources
                .insert(symbol.clone(), Source::open(Path::new(path), symbol)?);
        }
        Ok(s)
    }
    fn score(&mut self, symbol: &str, now: i64) -> Result<Option<f64>> {
        if let Some(source) = self.sources.get_mut(symbol) {
            let rows = self.rows.entry(symbol.into()).or_default();
            if rows.is_empty()
                && let Some(row) = source.next(symbol, self.latency)?
            {
                rows.push_back((row.0, row.1[0]));
            }
            while rows.front().is_some_and(|(ts, _)| *ts <= now) {
                self.latest.insert(symbol.into(), rows.pop_front().unwrap());
                if let Some(row) = source.next(symbol, self.latency)? {
                    rows.push_back((row.0, row.1[0]));
                }
            }
        }
        if let Some(rows) = self.rows.get_mut(symbol) {
            while rows.front().is_some_and(|(ts, _)| *ts <= now) {
                self.latest.insert(symbol.into(), rows.pop_front().unwrap());
            }
        }
        Ok(self
            .latest
            .get(symbol)
            .filter(|(ts, _)| i128::from(now) - i128::from(*ts) <= i128::from(self.expiry))
            .map(|(_, s)| *s))
    }
    fn target(&self, score: Option<f64>, position: i64) -> i64 {
        match score {
            Some(s) if s > self.entry => self.size,
            Some(s) if s < -self.entry => -self.size,
            Some(s) if s.abs() > self.exit => position.clamp(-self.size, self.size),
            _ => 0,
        }
    }
    fn can_order(&self, symbol: &str, now: i64) -> bool {
        self.last_order
            .get(symbol)
            .is_none_or(|t| i128::from(now) - i128::from(*t) >= i128::from(self.cooldown))
    }
}
impl Strategy for Signal {
    fn on_start_day(&mut self, _: &mut Ctx<'_>, _: NaiveDate) -> Result<()> {
        self.latest.clear();
        Ok(())
    }
    fn on_packet(&mut self, ctx: &mut Ctx<'_>, symbol: &str, book: &BookView) -> Result<()> {
        let score = self.score(symbol, ctx.now())?;
        if !book.phase.is_tradable()
            || !book
                .bid
                .zip(book.ask)
                .is_some_and(|(b, a)| b.price < a.price)
            || ctx.open_orders().iter().any(|o| o.symbol == symbol)
        {
            return Ok(());
        }
        if !self.can_order(symbol, ctx.now()) {
            return Ok(());
        }
        let position = ctx.position(symbol);
        let delta = self.target(score, position) - position;
        if delta != 0 {
            let qty = delta.abs().min(ctx.state.config.max_order_qty);
            ctx.submit_market(symbol, if delta > 0 { Side::Buy } else { Side::Sell }, qty)?;
            self.last_order.insert(symbol.into(), ctx.now());
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parquet_string_views_empty_and_invalid_signals() {
        use arrow_array::{ArrayRef, RecordBatch};
        use arrow_schema::{Field, Schema};
        let root = tempfile::tempdir().unwrap();
        for (i, (times, scores, valid)) in [
            (vec![], vec![], true),
            (vec![10], vec![0.5], true),
            (vec![10], vec![f64::NAN], false),
            (vec![10, 10], vec![0.5, 0.5], false),
        ]
        .into_iter()
        .enumerate()
        {
            let arrays: Vec<ArrayRef> = vec![
                Arc::new(StringViewArray::from(vec!["X"; times.len()])),
                Arc::new(Int64Array::from(times)),
                Arc::new(Float64Array::from(scores)),
            ];
            let schema = Arc::new(Schema::new(
                arrays
                    .iter()
                    .zip(["symbol", "known_at_ns", "score"])
                    .map(|(a, n)| Field::new(n, a.data_type().clone(), false))
                    .collect::<Vec<_>>(),
            ));
            let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
            let path = root.path().join(format!("{i}.parquet"));
            let mut writer =
                parquet::arrow::ArrowWriter::try_new(File::create(&path).unwrap(), schema, None)
                    .unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
            let c = Config {
                symbols: vec!["X".into()],
                params: [("path".into(), path.to_string_lossy().to_string().into())].into(),
                ..Config::default()
            };
            assert_eq!(Signal::new(&c).unwrap().score("X", i64::MAX).is_ok(), valid);
            if valid && i == 1 {
                let mut c = c;
                c.symbols = vec!["X".into()];
                c.params.insert("signal_latency_ns".into(), 500_000.into());
                c.params.insert("cooldown_ns".into(), 250_000.into());
                let mut s = Signal::new(&c).unwrap();
                assert_eq!(s.score("X", 500_009).unwrap(), None);
                assert_eq!(s.score("X", 500_010).unwrap(), Some(0.5));
                assert!(s.rows["X"].len() <= 1);
                s.last_order.insert("X".into(), 500_010);
                assert!(!s.can_order("X", 750_009));
                assert!(s.can_order("X", 750_010));
                assert!(s.can_order("Y", 500_010));
            }
        }
    }
    #[test]
    fn time_major_signals_stream_with_bounded_lookahead() {
        use arrow_array::{ArrayRef, RecordBatch};
        use arrow_schema::{Field, Schema};
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("signals.parquet");
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(
                (0..20_000)
                    .map(|i| if i % 2 == 0 { "X" } else { "Y" })
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(
                (0..20_000).map(|i| i / 2).collect::<Vec<i64>>(),
            )),
            Arc::new(Float64Array::from(vec![0.5; 20_000])),
        ];
        let schema = Arc::new(Schema::new(
            arrays
                .iter()
                .zip(["symbol", "known_at_ns", "score"])
                .map(|(a, n)| Field::new(n, a.data_type().clone(), false))
                .collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
        let properties = parquet::file::properties::WriterProperties::builder()
            .set_max_row_group_size(512)
            .build();
        let mut writer = parquet::arrow::ArrowWriter::try_new(
            File::create(&path).unwrap(),
            schema,
            Some(properties),
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let config = Config {
            symbols: vec!["X".into(), "Y".into()],
            params: [("path".into(), path.to_string_lossy().to_string().into())].into(),
            ..Config::default()
        };
        let mut signal = Signal::new(&config).unwrap();
        for now in [0, 123, 5_000, 9_999] {
            for symbol in ["X", "Y"] {
                assert_eq!(signal.score(symbol, now).unwrap(), Some(0.5));
                assert!(signal.rows[symbol].len() <= 1);
                let source = &signal.sources[symbol];
                assert_eq!(source.last, Some((now + 1).min(9_999)));
                assert!(source.batch.as_ref().is_none_or(|b| b.num_rows() <= 256));
            }
        }
    }
    #[test]
    fn readiness_threshold_hysteresis_expiry() {
        let mut s = Signal {
            rows: [(
                "X".into(),
                VecDeque::from([(110, 0.5), (120, -0.5), (130, 0.0)]),
            )]
            .into(),
            latest: BTreeMap::new(),
            entry: 0.1,
            exit: 0.02,
            size: 2,
            latency: 10,
            expiry: 5,
            sources: BTreeMap::new(),
            cooldown: 0,
            last_order: BTreeMap::new(),
        };
        assert_eq!(s.score("X", 109).unwrap(), None);
        assert_eq!(s.score("X", 110).unwrap(), Some(0.5));
        assert_eq!(s.target(Some(0.5), 0), 2);
        assert_eq!(s.target(Some(-0.5), 2), -2);
        assert_eq!(s.target(Some(0.05), 2), 2);
        assert_eq!(s.target(Some(0.0), 2), 0);
        assert_eq!(s.score("X", 116).unwrap(), None);
        assert_eq!(s.target(None, 2), 0);
        assert_eq!(s.score("X", 119).unwrap(), None);
        assert_eq!(s.score("X", 120).unwrap(), Some(-0.5));
    }
}
