//! Parquet IO: symbol-pruned reads of store partitions + writers for cache files.
use anyhow::{Context, Result, bail};
use arrow_array::types::Int32Type;
use arrow_array::{
    Array, ArrayRef, BooleanArray, DictionaryArray, FixedSizeListArray, Float32Array, Float64Array,
    Int8Array, Int32Array, Int64Array, LargeStringArray, ListArray, RecordBatch, StringArray,
    TimestampNanosecondArray, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// Row-group indices whose symbol statistics may contain `symbol`
/// (min <= sym <= max; groups without stats are kept and filtered row-wise).
fn candidate_groups(
    builder: &ParquetRecordBatchReaderBuilder<File>,
    sym_idx: usize,
    symbol: &str,
) -> Vec<usize> {
    let mut out = Vec::new();
    for (i, rg) in builder.metadata().row_groups().iter().enumerate() {
        let ok = match rg.column(sym_idx).statistics() {
            Some(st) => match (st.min_bytes_opt(), st.max_bytes_opt()) {
                (Some(min), Some(max)) => min <= symbol.as_bytes() && symbol.as_bytes() <= max,
                _ => true,
            },
            None => true,
        };
        if ok {
            out.push(i);
        }
    }
    out
}

fn utf8_value(array: &dyn Array, i: usize) -> Option<String> {
    if array.is_null(i) {
        return None;
    }
    if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
        return Some(a.value(i).to_string());
    }
    if let Some(a) = array.as_any().downcast_ref::<LargeStringArray>() {
        return Some(a.value(i).to_string());
    }
    if let Some(d) = array.as_any().downcast_ref::<DictionaryArray<Int32Type>>() {
        let key = d.keys().value(i);
        let vals = d.values();
        if let Some(s) = vals.as_any().downcast_ref::<StringArray>() {
            return Some(s.value(key as usize).to_string());
        }
        if let Some(s) = vals.as_any().downcast_ref::<LargeStringArray>() {
            return Some(s.value(key as usize).to_string());
        }
    }
    None
}

/// Read `cols` of `symbol` rows from a store parquet partition (original order).
pub fn read_symbol_columns(path: &Path, symbol: &str, cols: &[&str]) -> Result<RecordBatch> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let schema = builder.schema().clone();
    let sym_idx = schema
        .index_of("symbol")
        .context("no symbol column in parquet")?;
    let groups = candidate_groups(&builder, sym_idx, symbol);
    let mut wanted: Vec<usize> = vec![sym_idx];
    for c in cols {
        let i = schema
            .index_of(c)
            .with_context(|| format!("column {c} missing in {}", path.display()))?;
        if !wanted.contains(&i) {
            wanted.push(i);
        }
    }
    let mask = ProjectionMask::leaves(builder.parquet_schema(), wanted.iter().copied());
    let reader = builder
        .with_row_groups(groups)
        .with_projection(mask)
        .build()?;
    let mut batches = Vec::new();
    for batch in reader {
        let batch = batch?;
        let sym_col = batch.column_by_name("symbol").context("symbol col")?;
        let keep: Vec<bool> = (0..batch.num_rows())
            .map(|i| utf8_value(sym_col.as_ref(), i).as_deref() == Some(symbol))
            .collect();
        let filtered =
            arrow_select::filter::filter_record_batch(&batch, &BooleanArray::from(keep))?;
        batches.push(filtered);
    }
    // projected schema minus the symbol column
    let fields: Vec<Field> = cols
        .iter()
        .map(|c| schema.field_with_name(c).unwrap().clone())
        .collect();
    let out_schema = Arc::new(Schema::new(fields));
    if batches.is_empty() {
        let empty: Vec<ArrayRef> = out_schema
            .fields()
            .iter()
            .map(|f| arrow_array::new_empty_array(f.data_type()))
            .collect();
        return RecordBatch::try_new(out_schema, empty).map_err(Into::into);
    }
    let big = arrow_select::concat::concat_batches(&batches[0].schema(), &batches)?;
    // drop the symbol column, align to requested order
    let arrs: Vec<ArrayRef> = cols
        .iter()
        .map(|c| big.column_by_name(c).unwrap().clone())
        .collect();
    RecordBatch::try_new(out_schema, arrs).map_err(Into::into)
}

// ---------- typed column extraction (nulls preserved) ----------

pub fn col_i64(batch: &RecordBatch, name: &str) -> Result<Vec<Option<i64>>> {
    let a = batch
        .column_by_name(name)
        .with_context(|| format!("col {name}"))?;
    let a = arrow_cast::cast(a.as_ref(), &DataType::Int64)?;
    let a = a.as_any().downcast_ref::<Int64Array>().unwrap();
    Ok((0..a.len())
        .map(|i| (!a.is_null(i)).then(|| a.value(i)))
        .collect())
}

pub fn col_u64_as_i64(batch: &RecordBatch, name: &str) -> Result<Vec<Option<i64>>> {
    let a = batch
        .column_by_name(name)
        .with_context(|| format!("col {name}"))?;
    let a = a
        .as_any()
        .downcast_ref::<UInt64Array>()
        .with_context(|| format!("col {name} not uint64"))?;
    Ok((0..a.len())
        .map(|i| (!a.is_null(i)).then(|| a.value(i) as i64))
        .collect())
}

pub fn col_i32(batch: &RecordBatch, name: &str) -> Result<Vec<Option<i32>>> {
    let a = batch
        .column_by_name(name)
        .with_context(|| format!("col {name}"))?;
    let a = arrow_cast::cast(a.as_ref(), &DataType::Int32)?;
    let a = a.as_any().downcast_ref::<Int32Array>().unwrap();
    Ok((0..a.len())
        .map(|i| (!a.is_null(i)).then(|| a.value(i)))
        .collect())
}

pub fn col_f64(batch: &RecordBatch, name: &str) -> Result<Vec<Option<f64>>> {
    let a = batch
        .column_by_name(name)
        .with_context(|| format!("col {name}"))?;
    let a = arrow_cast::cast(a.as_ref(), &DataType::Float64)?;
    let a = a.as_any().downcast_ref::<Float64Array>().unwrap();
    Ok((0..a.len())
        .map(|i| (!a.is_null(i)).then(|| a.value(i)))
        .collect())
}

/// f64 column with nulls -> NaN (python .to_numpy() semantics).
pub fn col_f64_nan(batch: &RecordBatch, name: &str) -> Result<Vec<f64>> {
    Ok(col_f64(batch, name)?
        .into_iter()
        .map(|v| v.unwrap_or(f64::NAN))
        .collect())
}

/// i64 timestamp column (timestamp[ns] or int64), nulls -> error unless `fill`.
pub fn col_ts(batch: &RecordBatch, name: &str) -> Result<Vec<i64>> {
    let a = batch
        .column_by_name(name)
        .with_context(|| format!("col {name}"))?;
    let vals: Vec<Option<i64>> = match a.data_type() {
        DataType::Timestamp(_, _) => {
            let t = a
                .as_any()
                .downcast_ref::<TimestampNanosecondArray>()
                .with_context(|| format!("col {name} not timestamp[ns]"))?;
            (0..t.len())
                .map(|i| (!t.is_null(i)).then(|| t.value(i)))
                .collect()
        }
        _ => {
            let t = arrow_cast::cast(a.as_ref(), &DataType::Int64)?;
            let t = t.as_any().downcast_ref::<Int64Array>().unwrap();
            (0..t.len())
                .map(|i| (!t.is_null(i)).then(|| t.value(i)))
                .collect()
        }
    };
    vals.into_iter()
        .enumerate()
        .map(|(i, v)| v.with_context(|| format!("col {name} null at row {i}")))
        .collect()
}

pub fn col_bool(batch: &RecordBatch, name: &str) -> Result<Vec<bool>> {
    let a = batch
        .column_by_name(name)
        .with_context(|| format!("col {name}"))?;
    let a = a
        .as_any()
        .downcast_ref::<BooleanArray>()
        .with_context(|| format!("col {name} not bool"))?;
    Ok((0..a.len()).map(|i| !a.is_null(i) && a.value(i)).collect())
}

pub fn col_string(batch: &RecordBatch, name: &str) -> Result<Vec<String>> {
    let a = batch
        .column_by_name(name)
        .with_context(|| format!("col {name}"))?;
    Ok((0..a.len())
        .map(|i| utf8_value(a.as_ref(), i).unwrap_or_default())
        .collect())
}

// ---------- array builders ----------

pub fn i64_arr(v: &[i64]) -> ArrayRef {
    Arc::new(Int64Array::from(v.to_vec()))
}
pub fn i32_arr(v: &[i32]) -> ArrayRef {
    Arc::new(Int32Array::from(v.to_vec()))
}
pub fn i8_arr(v: &[i8]) -> ArrayRef {
    Arc::new(Int8Array::from(v.to_vec()))
}
pub fn u32_arr(v: &[u32]) -> ArrayRef {
    Arc::new(UInt32Array::from(v.to_vec()))
}
pub fn f64_arr(v: &[f64]) -> ArrayRef {
    Arc::new(Float64Array::from(v.to_vec()))
}
pub fn f32_arr(v: &[f32]) -> ArrayRef {
    Arc::new(Float32Array::from(v.to_vec()))
}
pub fn f64_opt(v: &[Option<f64>]) -> ArrayRef {
    Arc::new(Float64Array::from(v.to_vec()))
}
pub fn str_arr(v: &[String]) -> ArrayRef {
    Arc::new(StringArray::from(v.to_vec()))
}
pub fn str_const(s: &str, n: usize) -> ArrayRef {
    Arc::new(StringArray::from(vec![s.to_string(); n]))
}

/// [n, k] i64 -> FixedSizeList<Int32> per row.
pub fn fsl_i32(v: &[i64], k: usize) -> ArrayRef {
    let vals: Vec<i32> = v.iter().map(|&x| x as i32).collect();
    let child = Arc::new(Field::new("item", DataType::Int32, false));
    Arc::new(FixedSizeListArray::new(
        child,
        k as i32,
        Arc::new(Int32Array::from(vals)),
        None,
    ))
}

/// [n, k] i64 -> FixedSizeList<Int64> per row.
pub fn fsl_i64(v: &[i64], k: usize) -> ArrayRef {
    let child = Arc::new(Field::new("item", DataType::Int64, false));
    Arc::new(FixedSizeListArray::new(
        child,
        k as i32,
        Arc::new(Int64Array::from(v.to_vec())),
        None,
    ))
}

/// single-row List<Int32> containing `v`.
pub fn list1_i32(v: &[i32]) -> ArrayRef {
    let child = Arc::new(Field::new("item", DataType::Int32, true));
    Arc::new(ListArray::new(
        child,
        arrow_buffer::OffsetBuffer::from_lengths([v.len()]),
        Arc::new(Int32Array::from(v.to_vec())),
        None,
    ))
}

/// Write a single RecordBatch to parquet (zstd), creating parent dirs.
pub fn write_parquet(path: &Path, schema: SchemaRef, batch: &RecordBatch) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .build();
    let mut writer = ArrowWriter::try_new(File::create(path)?, schema, Some(props))?;
    writer.write(batch)?;
    writer.close()?;
    Ok(())
}

pub fn schema_of(fields: &[(&str, DataType)]) -> SchemaRef {
    Arc::new(Schema::new(
        fields
            .iter()
            .map(|(n, t)| Field::new(*n, t.clone(), true))
            .collect::<Vec<_>>(),
    ))
}

pub fn fields_of(fields: &[(&str, DataType)]) -> Fields {
    Fields::from(
        fields
            .iter()
            .map(|(n, t)| Field::new(*n, t.clone(), true))
            .collect::<Vec<_>>(),
    )
}

/// Read all columns of a parquet file into one RecordBatch.
pub fn read_all(path: &Path) -> Result<RecordBatch> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let schema = builder.schema().clone();
    let mut batches = Vec::new();
    for b in builder.build()? {
        batches.push(b?);
    }
    if batches.is_empty() {
        bail!("empty parquet {}", path.display());
    }
    arrow_select::concat::concat_batches(&schema, &batches).map_err(Into::into)
}
