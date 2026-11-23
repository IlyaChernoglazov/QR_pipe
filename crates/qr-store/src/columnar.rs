use anyhow::{Context, Result, bail};
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use parquet::{
    arrow::{
        ArrowWriter,
        arrow_writer::{ArrowRowGroupWriterFactory, compute_leaves},
    },
    file::{properties::WriterProperties, writer::SerializedFileWriter},
};
use rayon::prelude::*;
use std::{
    fs::File,
    sync::mpsc::{self, SyncSender},
    thread::{self, JoinHandle},
};

pub(crate) struct ParquetWriter {
    sender: Option<SyncSender<Vec<RecordBatch>>>,
    worker: Option<JoinHandle<Result<()>>>,
    batches: Vec<RecordBatch>,
    rows: usize,
    limit: usize,
}
impl ParquetWriter {
    pub(crate) fn new(file: File, schema: SchemaRef, props: WriterProperties) -> Result<Self> {
        let limit = props.max_row_group_size();
        let (mut writer, factory) =
            ArrowWriter::try_new(file, schema.clone(), Some(props))?.into_serialized_writer()?;
        let (sender, receiver) = mpsc::sync_channel::<Vec<RecordBatch>>(0);
        let worker = thread::Builder::new()
            .name("qr-parquet".into())
            .spawn(move || {
                for batches in receiver {
                    encode_group(&mut writer, &factory, &schema, &batches)?;
                }
                writer.close()?;
                Ok(())
            })?;
        Ok(Self {
            sender: Some(sender),
            worker: Some(worker),
            batches: Vec::new(),
            rows: 0,
            limit,
        })
    }
    pub(crate) fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        let mut offset = 0;
        while offset < batch.num_rows() {
            let count = (self.limit - self.rows).min(batch.num_rows() - offset);
            self.batches.push(batch.slice(offset, count));
            self.rows += count;
            offset += count;
            if self.rows == self.limit {
                self.flush()?;
            }
        }
        Ok(())
    }
    pub(crate) fn flush(&mut self) -> Result<()> {
        if self.rows == 0 {
            return Ok(());
        }
        if self
            .sender
            .as_ref()
            .context("Parquet writer is closed")?
            .send(std::mem::take(&mut self.batches))
            .is_err()
        {
            self.join()?;
            bail!("Parquet encoder stopped");
        }
        self.rows = 0;
        Ok(())
    }
    fn join(&mut self) -> Result<()> {
        drop(self.sender.take());
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| anyhow::anyhow!("Parquet encoder panicked"))??;
        }
        Ok(())
    }
    pub(crate) fn close(mut self) -> Result<()> {
        self.flush()?;
        self.join()
    }
}
impl Drop for ParquetWriter {
    fn drop(&mut self) {
        let _ = self.join();
    }
}

fn encode_group(
    writer: &mut SerializedFileWriter<File>,
    factory: &ArrowRowGroupWriterFactory,
    schema: &SchemaRef,
    batches: &[RecordBatch],
) -> Result<()> {
    let columns = factory.create_column_writers(writer.flushed_row_groups().len())?;
    let chunks = columns
        .into_par_iter()
        .enumerate()
        .map(|(index, mut column)| {
            for batch in batches {
                for leaf in compute_leaves(schema.field(index), batch.column(index))? {
                    column.write(&leaf)?;
                }
            }
            column.close()
        })
        .collect::<parquet::errors::Result<Vec<_>>>()?;
    let mut group = writer.next_row_group()?;
    for chunk in chunks {
        chunk.append_to_row_group(&mut group)?;
    }
    group.close()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Int64Array;
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::sync::Arc;

    #[test]
    fn parallel_columns_keep_order_and_row_group_limits() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("groups.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        let mut writer = ParquetWriter::new(
            File::create(&path).unwrap(),
            schema.clone(),
            WriterProperties::builder()
                .set_max_row_group_size(3)
                .build(),
        )
        .unwrap();
        for start in [0, 5] {
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int64Array::from_iter_values(start..start + 5))],
            )
            .unwrap();
            writer.write(&batch).unwrap();
        }
        writer.close().unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&path).unwrap()).unwrap();
        let sizes: Vec<_> = reader
            .metadata()
            .row_groups()
            .iter()
            .map(|g| g.num_rows())
            .collect();
        assert_eq!(sizes, [3, 3, 3, 1]);
        let values: Vec<_> = reader
            .build()
            .unwrap()
            .flat_map(|batch| {
                batch
                    .unwrap()
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        assert_eq!(values, (0..10).collect::<Vec<_>>());
    }

    #[test]
    fn empty_file_and_background_io_error() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("empty.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        ParquetWriter::new(
            File::create(&path).unwrap(),
            schema.clone(),
            WriterProperties::default(),
        )
        .unwrap()
        .close()
        .unwrap();
        assert_eq!(
            ParquetRecordBatchReaderBuilder::try_new(File::open(&path).unwrap())
                .unwrap()
                .metadata()
                .file_metadata()
                .num_rows(),
            0
        );
        let writer = ParquetWriter::new(
            File::open(&path).unwrap(),
            schema,
            WriterProperties::default(),
        )
        .unwrap();
        assert!(writer.close().is_err());
    }
}
