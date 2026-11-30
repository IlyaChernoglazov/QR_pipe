//! `qr mm markout`: quotes F +/- delta -> fill table -> markouts -> day_sums.
//!
//! Port of markout.quote_markouts + markout.day_sums. Reads the cached
//! decisions/fills/midpath parquets plus an fv parquet (dec_ts + fv_* f64
//! columns + optional passthrough bucket columns) and writes additive sums.
use crate::PRICE_SCALE;
use crate::build::{decisions_path, fills_path};
use crate::config::duration_ns;
use crate::midpath::MidPath;
use crate::parquet_io::*;
use anyhow::{Context, Result, bail, ensure};
use arrow_array::{Array, ArrayRef, FixedSizeListArray, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

pub struct MarkoutArgs {
    pub cache: PathBuf,
    pub date: String,
    pub symbol: String,
    pub fv: PathBuf,
    pub out: PathBuf,
    pub deltas: Vec<f64>,
    pub horizons: Vec<String>,
    pub models: Vec<String>,
    pub fee_ticks: f64,
    pub dev_edges: Option<Vec<f64>>,
}

const AHEAD_LABELS: [&str; 5] = ["0", "1-5", "6-20", "21-100", ">100"];

fn ahead_bucket(ahead: i64) -> &'static str {
    if ahead <= 0 {
        AHEAD_LABELS[0]
    } else if ahead <= 5 {
        AHEAD_LABELS[1]
    } else if ahead <= 20 {
        AHEAD_LABELS[2]
    } else if ahead <= 100 {
        AHEAD_LABELS[3]
    } else {
        AHEAD_LABELS[4]
    }
}

/// np.digitize(x, bins, right=False) == searchsorted(bins, x, 'right'); nan -> len(bins).
fn digitize(x: f64, bins: &[f64]) -> usize {
    if x.is_nan() {
        return bins.len();
    }
    bins.partition_point(|&b| b <= x)
}

fn fsl_col(batch: &RecordBatch, name: &str) -> Result<Vec<i64>> {
    let a = batch
        .column_by_name(name)
        .with_context(|| format!("col {name}"))?;
    let l = a
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .with_context(|| format!("col {name} not fixed-size list"))?;
    let vals = l.values();
    let out: Vec<i64> = match vals.data_type() {
        DataType::Int32 => vals
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .iter()
            .map(|&v| v as i64)
            .collect(),
        DataType::Int64 => vals
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .to_vec(),
        t => bail!("col {name}: unexpected list item type {t}"),
    };
    Ok(out)
}

#[derive(Default, Clone)]
struct Acc {
    n_dec: u64,
    n_quoted: u64,
    n_fills: u64,
    capture_sum: f64,
    mk_n: Vec<u64>,
    mk_sum: Vec<f64>,
    mk_ss: Vec<f64>,
}

impl Acc {
    fn new(nh: usize) -> Self {
        Self {
            mk_n: vec![0; nh],
            mk_sum: vec![0.0; nh],
            mk_ss: vec![0.0; nh],
            ..Self::default()
        }
    }
}

#[derive(Hash, PartialEq, Eq)]
struct Key {
    fv: u32,
    model: u8,
    delta: u32,
    side: i8,
    dev_b: u8,
    ahead_b: u8,
    pass: u32,
}

pub fn run(args: &MarkoutArgs) -> Result<()> {
    // ---- load cache artifacts ----
    let dec = read_all(&decisions_path(&args.cache, &args.symbol, &args.date))?;
    let dec_ts = col_ts(&dec, "dec_ts")?;
    let ref_bid = col_i64(&dec, "ref_bid")?;
    let ref_ask = col_i64(&dec, "ref_ask")?;
    let tick = col_i64(&dec, "tick")?[0].context("empty decisions")?;
    let n = dec_ts.len();

    let fills = read_all(&fills_path(&args.cache, &args.symbol, &args.date))?;
    let meta = read_all(
        &fills_path(&args.cache, &args.symbol, &args.date).with_extension("meta.parquet"),
    )?;
    let mpb = read_all(
        &fills_path(&args.cache, &args.symbol, &args.date).with_extension("midpath.parquet"),
    )?;
    ensure!(
        col_ts(&fills, "dec_ts")? == dec_ts,
        "fills/decisions dec_ts mismatch"
    );
    let offsets: Vec<i64> = {
        let a = meta.column_by_name("offsets").context("offsets col")?;
        // python writes FixedSizeList (polars Array); rust writes List
        let vals: ArrayRef = if let Some(l) = a.as_any().downcast_ref::<FixedSizeListArray>() {
            l.values().clone()
        } else {
            a.as_any()
                .downcast_ref::<arrow_array::ListArray>()
                .context("offsets not a list")?
                .value(0)
        };
        let v = arrow_cast::cast(vals.as_ref(), &DataType::Int64)?;
        let v = v.as_any().downcast_ref::<Int64Array>().unwrap();
        (0..v.len()).map(|i| v.value(i)).collect()
    };
    let nk = offsets.len();
    let ahead_b = fsl_col(&fills, "ahead_bid")?;
    let ahead_a = fsl_col(&fills, "ahead_ask")?;
    let tt_b = fsl_col(&fills, "fill_tt_bid")?;
    let tt_a = fsl_col(&fills, "fill_tt_ask")?;
    let l3_b = fsl_col(&fills, "fill_l3_bid")?;
    let l3_a = fsl_col(&fills, "fill_l3_ask")?;
    let mp = MidPath {
        ts: col_ts(&mpb, "ts")?,
        mid: col_f64_nan(&mpb, "mid")?,
        seg_end: col_ts(&mpb, "seg_end")?,
    };

    // ---- fv frame: dec_ts + fv_* (f64) + passthrough bucket cols ----
    let fvb = read_all(&args.fv)?;
    let fv_ts = col_ts(&fvb, "dec_ts")?;
    ensure!(fv_ts == dec_ts, "fv dec_ts does not match decisions dec_ts");
    let mut fv_cols: Vec<(String, Vec<f64>)> = Vec::new();
    let mut pass_cols: Vec<(String, Vec<Option<String>>)> = Vec::new();
    for field in fvb.schema().fields() {
        let name = field.name();
        if name == "dec_ts" {
            continue;
        }
        if name.starts_with("fv_") {
            fv_cols.push((name.clone(), col_f64_nan(&fvb, name)?));
        } else {
            let a = fvb.column_by_name(name).unwrap();
            let s = arrow_cast::cast(a.as_ref(), &DataType::Utf8)?;
            let s = s
                .as_any()
                .downcast_ref::<arrow_array::StringArray>()
                .unwrap();
            pass_cols.push((
                name.clone(),
                (0..s.len())
                    .map(|i| {
                        if s.is_null(i) {
                            None
                        } else {
                            Some(s.value(i).to_string())
                        }
                    })
                    .collect(),
            ));
        }
    }
    ensure!(
        !fv_cols.is_empty(),
        "no fv_* columns in {}",
        args.fv.display()
    );
    for m in &args.models {
        ensure!(m == "l3" || m == "tt", "model must be 'l3' or 'tt'");
    }

    // horizons: emit "0ms" for "0" like python _horizons
    let hz: Vec<(String, i64)> = args
        .horizons
        .iter()
        .map(|h| {
            Ok((
                if h == "0" {
                    "0ms".to_string()
                } else {
                    h.clone()
                },
                duration_ns(h)?,
            ))
        })
        .collect::<Result<_>>()?;
    let nh = hz.len();
    let tick_px = tick as f64 / PRICE_SCALE;
    let k0 = offsets[0];

    // dev-bucket inner edges: unique(edges ++ [inf])[1:-1]
    let dev_bins: Option<Vec<f64>> = args.dev_edges.as_ref().map(|e| {
        let mut v = e.clone();
        v.push(f64::INFINITY);
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v.dedup();
        v[1..v.len() - 1].to_vec()
    });

    // passthrough key strings (interned)
    let mut pass_map: HashMap<String, u32> = HashMap::new();
    let mut groups: Vec<(Key, Acc)> = Vec::new();
    let mut gidx: HashMap<Key, usize> = HashMap::new();

    let idx3 = |d: usize, k: usize| d * nk + k;
    for (fvi, (_, fv)) in fv_cols.iter().enumerate() {
        for (mi, model) in args.models.iter().enumerate() {
            let (tb, ta) = if model == "l3" {
                (&l3_b, &l3_a)
            } else {
                (&tt_b, &tt_a)
            };
            for (di, &delta) in args.deltas.iter().enumerate() {
                for (s, sign) in [(0usize, 1i8), (1usize, -1i8)] {
                    let (ahead, table) = if s == 0 {
                        (&ahead_b, tb)
                    } else {
                        (&ahead_a, ta)
                    };
                    for d in 0..n {
                        let rb = ref_bid[d].unwrap_or(0) / tick;
                        let ra = ref_ask[d].unwrap_or(0) / tick;
                        let mid_dec = (rb + ra) as f64 / 2.0;
                        let f_t = fv[d] / tick_px;
                        let finite = f_t.is_finite();
                        let safe = if finite { f_t } else { 0.0 };
                        let (px_t, j) = if s == 0 {
                            let p = ((safe - delta + 1e-9).floor() as i64).min(ra - 1);
                            (p, p - rb)
                        } else {
                            let p = ((safe + delta - 1e-9).ceil() as i64).max(rb + 1);
                            (p, ra - p)
                        };
                        let inr = finite && j >= k0 && j < k0 + nk as i64;
                        let k = if inr { (j - k0) as usize } else { 0 };
                        let a = if inr { ahead[idx3(d, k)] } else { -1 };
                        let quoted = inr && a >= 0;
                        let fts = if quoted { table[idx3(d, k)] } else { -1 };
                        let filled = fts >= 0;
                        // group key
                        let dev_b = dev_bins
                            .as_ref()
                            .map(|b| digitize((f_t - mid_dec).abs(), b).min(9) as u8)
                            .unwrap_or(u8::MAX);
                        let ab = if dev_bins.is_some() {
                            match ahead_bucket(a) {
                                "0" => 0u8,
                                "1-5" => 1,
                                "6-20" => 2,
                                "21-100" => 3,
                                _ => 4,
                            }
                        } else {
                            u8::MAX
                        };
                        let pass = if pass_cols.is_empty() {
                            0
                        } else {
                            let joined = pass_cols
                                .iter()
                                .map(|(_, v)| v[d].as_deref().unwrap_or("\u{1}"))
                                .collect::<Vec<_>>()
                                .join("\u{1f}");
                            match pass_map.get(&joined) {
                                Some(&i) => i,
                                None => {
                                    let i = pass_map.len() as u32;
                                    pass_map.insert(joined, i);
                                    i
                                }
                            }
                        };
                        let key = Key {
                            fv: fvi as u32,
                            model: mi as u8,
                            delta: di as u32,
                            side: sign,
                            dev_b,
                            ahead_b: ab,
                            pass,
                        };
                        let gi = *gidx.entry(key).or_insert_with(|| {
                            groups.push((
                                Key {
                                    fv: fvi as u32,
                                    model: mi as u8,
                                    delta: di as u32,
                                    side: sign,
                                    dev_b,
                                    ahead_b: ab,
                                    pass,
                                },
                                Acc::new(nh),
                            ));
                            groups.len() - 1
                        });
                        let acc = &mut groups[gi].1;
                        acc.n_dec += 1;
                        if !quoted {
                            continue;
                        }
                        acc.n_quoted += 1;
                        if !filled {
                            continue;
                        }
                        acc.n_fills += 1;
                        acc.capture_sum += sign as f64 * (mid_dec - px_t as f64);
                        for (hi, (_, h)) in hz.iter().enumerate() {
                            let m = mp.at(fts, *h) / tick_px;
                            if m.is_nan() {
                                continue;
                            }
                            let v = sign as f64 * (m - px_t as f64) - args.fee_ticks;
                            acc.mk_n[hi] += 1;
                            acc.mk_sum[hi] += v;
                            acc.mk_ss[hi] += v * v;
                        }
                    }
                }
            }
        }
    }

    // ---- emit sums parquet ----
    let mut fields = vec![
        ("fv".to_string(), DataType::Utf8),
        ("model".to_string(), DataType::Utf8),
        ("delta".to_string(), DataType::Float64),
        ("side".to_string(), DataType::Int8),
    ];
    if dev_bins.is_some() {
        fields.push(("dev_bucket".into(), DataType::Utf8));
        fields.push(("ahead_bucket".into(), DataType::Utf8));
    }
    for (name, _) in &pass_cols {
        fields.push((name.clone(), DataType::Utf8));
    }
    for c in ["n_dec", "n_quoted", "n_fills"] {
        fields.push((c.into(), DataType::UInt32));
    }
    fields.push(("capture_sum".into(), DataType::Float64));
    for (name, _) in &hz {
        fields.push((format!("mk_{name}_n"), DataType::UInt32));
        fields.push((format!("mk_{name}_sum"), DataType::Float64));
        fields.push((format!("mk_{name}_ss"), DataType::Float64));
    }
    let ng = groups.len();
    let mut fv_s: Vec<String> = Vec::with_capacity(ng);
    let mut model_s: Vec<String> = Vec::with_capacity(ng);
    let mut delta_s: Vec<f64> = Vec::with_capacity(ng);
    let mut side_s: Vec<i8> = Vec::with_capacity(ng);
    let mut dev_s: Vec<String> = Vec::with_capacity(ng);
    let mut ah_s: Vec<String> = Vec::with_capacity(ng);
    let mut pass_out: Vec<Vec<Option<String>>> = vec![Vec::with_capacity(ng); pass_cols.len()];
    let mut n_dec: Vec<u32> = Vec::with_capacity(ng);
    let mut n_quoted: Vec<u32> = Vec::with_capacity(ng);
    let mut n_fills: Vec<u32> = Vec::with_capacity(ng);
    let mut capture: Vec<f64> = Vec::with_capacity(ng);
    let mut mk_n: Vec<Vec<u32>> = vec![Vec::with_capacity(ng); nh];
    let mut mk_sum: Vec<Vec<f64>> = vec![Vec::with_capacity(ng); nh];
    let mut mk_ss: Vec<Vec<f64>> = vec![Vec::with_capacity(ng); nh];
    // pass key id -> joined string; keep the raw join and split on emit
    let mut pass_strs: Vec<String> = vec![String::new(); pass_map.len()];
    for (s, i) in &pass_map {
        pass_strs[*i as usize] = s.clone();
    }
    for (key, acc) in &groups {
        fv_s.push(fv_cols[key.fv as usize].0.clone());
        model_s.push(args.models[key.model as usize].clone());
        delta_s.push(args.deltas[key.delta as usize]);
        side_s.push(key.side);
        if dev_bins.is_some() {
            dev_s.push(format!("d{}", key.dev_b));
            ah_s.push(AHEAD_LABELS[key.ahead_b as usize].to_string());
        }
        if !pass_cols.is_empty() {
            let joined = &pass_strs[key.pass as usize];
            for (pi, part) in joined.split('\u{1f}').enumerate() {
                pass_out[pi].push(if part == "\u{1}" {
                    None
                } else {
                    Some(part.to_string())
                });
            }
        }
        n_dec.push(acc.n_dec as u32);
        n_quoted.push(acc.n_quoted as u32);
        n_fills.push(acc.n_fills as u32);
        capture.push(acc.capture_sum);
        for hi in 0..nh {
            mk_n[hi].push(acc.mk_n[hi] as u32);
            mk_sum[hi].push(acc.mk_sum[hi]);
            mk_ss[hi].push(acc.mk_ss[hi]);
        }
    }
    let mut cols: Vec<ArrayRef> = vec![
        str_arr(&fv_s),
        str_arr(&model_s),
        f64_arr(&delta_s),
        i8_arr(&side_s),
    ];
    if dev_bins.is_some() {
        cols.push(str_arr(&dev_s));
        cols.push(str_arr(&ah_s));
    }
    for v in &pass_out {
        cols.push(Arc::new(arrow_array::StringArray::from(v.clone())));
    }
    cols.push(u32_arr(&n_dec));
    cols.push(u32_arr(&n_quoted));
    cols.push(u32_arr(&n_fills));
    cols.push(f64_arr(&capture));
    for hi in 0..nh {
        cols.push(u32_arr(&mk_n[hi]));
        cols.push(f64_arr(&mk_sum[hi]));
        cols.push(f64_arr(&mk_ss[hi]));
    }
    let schema = Arc::new(Schema::new(
        fields
            .iter()
            .map(|(n, t)| Field::new(n.clone(), t.clone(), true))
            .collect::<Vec<_>>(),
    ));
    let batch = RecordBatch::try_new(schema.clone(), cols)?;
    write_parquet(&args.out, schema, &batch)?;
    println!(
        "mm markout {} {}: {} groups",
        args.date,
        args.symbol,
        groups.len()
    );
    Ok(())
}
