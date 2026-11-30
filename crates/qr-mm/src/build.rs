//! `qr mm build`: per symbol-day decision frame + fill table + midpath (cached).
use crate::PRICE_SCALE;
use crate::config::{MmToml, duration_ns, family};
use crate::grid::decision_grid;
use crate::midpath::{MidPath, seg_ids};
use crate::parquet_io::*;
use crate::tape::{self, RawTape, build_fill_table};
use anyhow::{Context, Result, ensure};
use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use qr_core::SpecMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub struct BuildArgs {
    pub store: PathBuf,
    pub market: String,
    pub date: String,
    pub symbol: String,
    pub cross_symbol: Option<String>,
    pub cache: PathBuf,
    pub config: PathBuf,
    pub spec: PathBuf,
}

const CORE_COLS: &[&str] = &[
    "ts_ns",
    "phase",
    "tradable",
    "bid_px",
    "ask_px",
    "bid_qty",
    "ask_qty",
    "spread",
    "mid",
    "microprice",
];

fn features_path(store: &Path, market: &str, date: &str) -> PathBuf {
    store
        .join("features")
        .join("bar=event")
        .join(format!("market={market}"))
        .join(format!("date={date}"))
        .join("part-0.parquet")
}

fn raw_path(store: &Path, market: &str, date: &str) -> PathBuf {
    store
        .join("raw_events")
        .join(format!("market={market}"))
        .join(format!("date={date}"))
        .join("part-0.parquet")
}

pub fn decisions_path(cache: &Path, symbol: &str, date: &str) -> PathBuf {
    cache
        .join("decisions")
        .join(format!("symbol={symbol}"))
        .join(format!("date={date}.parquet"))
}

pub fn fills_path(cache: &Path, symbol: &str, date: &str) -> PathBuf {
    cache
        .join("fills")
        .join(format!("symbol={symbol}"))
        .join(format!("date={date}.parquet"))
}

fn load_midpath(store: &Path, market: &str, date: &str, symbol: &str) -> Result<MidPath> {
    let path = features_path(store, market, date);
    let batch = read_symbol_columns(
        &path,
        symbol,
        &["ts_ns", "phase", "tradable", "bid_px", "ask_px", "mid"],
    )?;
    let ts = col_ts(&batch, "ts_ns")?;
    let mid = col_f64_nan(&batch, "mid")?;
    let tradable = col_bool(&batch, "tradable")?;
    let phase = col_string(&batch, "phase")?;
    let bid = col_i64(&batch, "bid_px")?;
    let ask = col_i64(&batch, "ask_px")?;
    let valid: Vec<bool> = (0..ts.len())
        .map(|i| matches!((bid[i], ask[i]), (Some(b), Some(a)) if b < a))
        .collect();
    Ok(MidPath::from_packets(
        ts,
        mid,
        &tradable,
        &phase,
        Some(&valid),
    ))
}

fn load_tape(store: &Path, market: &str, date: &str, symbol: &str) -> Result<RawTape> {
    let path = raw_path(store, market, date);
    let batch = read_symbol_columns(
        &path,
        symbol,
        &[
            "seq",
            "ts_ns",
            "action",
            "side",
            "order_id",
            "price",
            "volume",
            "trade_id",
            "trade_price",
        ],
    )?;
    // raw_events arrive seq-ordered per symbol already, but sort defensively
    let seq = col_u64_as_i64(&batch, "seq")?;
    let ts = col_ts(&batch, "ts_ns")?;
    let action = col_i32(&batch, "action")?;
    let side = col_string(&batch, "side")?;
    let oid = col_u64_as_i64(&batch, "order_id")?;
    let price = col_i64(&batch, "price")?;
    let volume = col_i64(&batch, "volume")?;
    let trade_id = col_u64_as_i64(&batch, "trade_id")?;
    let trade_price = col_i64(&batch, "trade_price")?;
    let n = ts.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| seq[i].unwrap_or(i64::MAX));
    let pick = |v: &[i64]| -> Vec<i64> { order.iter().map(|&i| v[i]).collect() };
    let v_act: Vec<i64> = action.iter().map(|o| o.unwrap_or(-1) as i64).collect();
    let v_oid: Vec<i64> = oid.iter().map(|o| o.unwrap_or(-1)).collect();
    let v_price: Vec<i64> = price.iter().map(|o| o.unwrap_or(0)).collect();
    let v_vol: Vec<i64> = volume.iter().map(|o| o.unwrap_or(0)).collect();
    let v_tid: Vec<i64> = trade_id.iter().map(|o| o.unwrap_or(-1)).collect();
    let v_tp: Vec<i64> = trade_price.iter().map(|o| o.unwrap_or(-1)).collect();
    Ok(RawTape {
        ts: pick(&ts),
        action: pick(&v_act).iter().map(|&a| a as i32).collect(),
        side: order
            .iter()
            .map(|&i| match side[i].as_str() {
                "B" => 0i8,
                "S" => 1i8,
                _ => -1,
            })
            .collect(),
        order_id: pick(&v_oid),
        price: pick(&v_price),
        volume: pick(&v_vol),
        trade_id: pick(&v_tid),
        trade_price: pick(&v_tp),
    })
}

/// Cross alphas at decision level (port of decisions.add_cross_alphas).
fn cross_alphas(
    dec_ts: &[i64],
    mid: &[f64],
    tick_px: f64,
    seg: &[i32],
    other: &MidPath,
) -> [(String, Vec<f32>); 4] {
    let n = dec_ts.len();
    let mo_t: Vec<f64> = dec_ts.iter().map(|&t| other.at(t, 0)).collect();
    let mut out = Vec::new();
    for (name, w) in [
        ("xret_100ms", 100_000_000i64),
        ("xret_1s", 1_000_000_000),
        ("xret_5s", 5_000_000_000),
    ] {
        let col: Vec<f32> = (0..n)
            .map(|i| {
                let mw = other.at(dec_ts[i] - w, 0);
                ((mo_t[i].ln() - mw.ln()) * mid[i] / tick_px) as f32
            })
            .collect();
        out.push((name.to_string(), col));
    }
    // basis deviation from rolling 5-min mean of b inside the same segment
    let b: Vec<f64> = (0..n).map(|i| mid[i].ln() - mo_t[i].ln()).collect();
    let window = 300_000_000_000i64;
    let mut dev = vec![f64::NAN; n];
    let (mut left, mut sacc, mut scnt) = (0usize, 0.0f64, 0i64);
    for i in 0..n {
        if i > 0 && seg[i] != seg[i - 1] {
            left = i;
            sacc = 0.0;
            scnt = 0;
        }
        if b[i].is_finite() {
            sacc += b[i];
            scnt += 1;
        }
        while left < i && (seg[left] != seg[i] || dec_ts[left] < dec_ts[i] - window) {
            if b[left].is_finite() {
                sacc -= b[left];
                scnt -= 1;
            }
            left += 1;
        }
        if scnt > 0 && b[i].is_finite() {
            dev[i] = b[i] - sacc / scnt as f64;
        }
    }
    out.push((
        "basis_dev".to_string(),
        (0..n).map(|i| (dev[i] * mid[i] / tick_px) as f32).collect(),
    ));
    out.try_into().unwrap()
}

pub fn run(args: &BuildArgs) -> Result<()> {
    let cfg = MmToml::load(&args.config)?;
    let spec = SpecMap::load(&args.spec)?;
    let tick_px = spec.tick(&args.symbol);
    let tick_scaled = (tick_px * PRICE_SCALE).round() as i64;

    // ---- packets ----
    let mut wanted: Vec<&str> = CORE_COLS.to_vec();
    for c in &cfg.source_columns {
        if !wanted.contains(&c.as_str()) {
            wanted.push(c.as_str());
        }
    }
    let fpath = features_path(&args.store, &args.market, &args.date);
    let batch = read_symbol_columns(&fpath, &args.symbol, &wanted)?;
    ensure!(batch.num_rows() > 0, "no feature rows for {}", args.symbol);
    let n = batch.num_rows();
    let ts = col_ts(&batch, "ts_ns")?;
    let mid = col_f64_nan(&batch, "mid")?;
    let tradable = col_bool(&batch, "tradable")?;
    let phase = col_string(&batch, "phase")?;
    let bid = col_i64(&batch, "bid_px")?;
    let ask = col_i64(&batch, "ask_px")?;
    let micro = col_i64(&batch, "microprice")?;
    let valid: Vec<bool> = (0..n)
        .map(|i| matches!((bid[i], ask[i]), (Some(b), Some(a)) if b < a))
        .collect();
    let midpath = MidPath::from_packets(ts.clone(), mid.clone(), &tradable, &phase, Some(&valid));
    let seg = seg_ids(&tradable, &phase);

    // ---- decision grid ----
    let (dec_ts, idx) = decision_grid(
        &ts,
        &tradable,
        &seg,
        &midpath.seg_end,
        &valid,
        cfg.decision_ms * 1_000_000,
        (cfg.warmup_s * 1e9) as i64,
    );
    let nd = dec_ts.len();
    let ref_bid: Vec<i64> = idx.iter().map(|&i| bid[i as usize].unwrap_or(0)).collect();
    let ref_ask: Vec<i64> = idx.iter().map(|&i| ask[i as usize].unwrap_or(0)).collect();

    // ---- fill table ----
    let tape = load_tape(&args.store, &args.market, &args.date, &args.symbol)?;
    let ft = build_fill_table(
        &tape,
        &dec_ts,
        &ref_bid,
        &ref_ask,
        tick_scaled,
        &cfg.offsets,
        cfg.latency_ms * 1_000_000,
        cfg.lifetime_ms * 1_000_000,
    )?;

    // ---- decisions parquet ----
    let mut fields: Vec<(String, DataType)> = vec![
        ("date".into(), DataType::Utf8),
        ("symbol".into(), DataType::Utf8),
        ("family".into(), DataType::Utf8),
        ("dec_ts".into(), DataType::Int64),
        ("pkt_ts".into(), DataType::Int64),
        ("age_ns".into(), DataType::Int64),
        ("seg".into(), DataType::Int32),
        ("phase".into(), DataType::Utf8),
        ("ref_bid".into(), DataType::Int64),
        ("ref_ask".into(), DataType::Int64),
        ("tick".into(), DataType::Int64),
        ("mid".into(), DataType::Float64),
        ("microprice_px".into(), DataType::Float64),
    ];
    let mut cols: Vec<ArrayRef> = vec![
        str_const(&args.date, nd),
        str_const(&args.symbol, nd),
        str_const(&family(&args.symbol), nd),
        i64_arr(&dec_ts),
        i64_arr(&idx.iter().map(|&i| ts[i as usize]).collect::<Vec<_>>()),
        i64_arr(
            &dec_ts
                .iter()
                .zip(&idx)
                .map(|(&d, &i)| d - ts[i as usize])
                .collect::<Vec<_>>(),
        ),
        i32_arr(&idx.iter().map(|&i| seg[i as usize]).collect::<Vec<_>>()),
        str_arr(
            &idx.iter()
                .map(|&i| phase[i as usize].clone())
                .collect::<Vec<_>>(),
        ),
        i64_arr(&ref_bid),
        i64_arr(&ref_ask),
        i64_arr(&vec![tick_scaled; nd]),
        f64_arr(&idx.iter().map(|&i| mid[i as usize]).collect::<Vec<_>>()),
        f64_arr(
            &idx.iter()
                .map(|&i| {
                    micro[i as usize]
                        .map(|x| x as f64 / PRICE_SCALE)
                        .unwrap_or(f64::NAN)
                })
                .collect::<Vec<_>>(),
        ),
    ];
    // dm_<h> targets (float32, NaN where censored) — for every horizon except "0"
    let mut dm_cols = Vec::new();
    for h in &cfg.horizons {
        if h == "0" {
            continue;
        }
        let hns = duration_ns(h)?;
        let col: Vec<f32> = dec_ts
            .iter()
            .enumerate()
            .map(|(d, &t)| ((midpath.at(t, hns) - mid[idx[d] as usize]) / tick_px) as f32)
            .collect();
        dm_cols.push((format!("dm_{h}"), col));
    }
    for (name, col) in &dm_cols {
        fields.push((name.clone(), DataType::Float32));
        cols.push(f32_arr(col));
    }
    // sampled raw source columns (float64, nulls preserved)
    let mut src_names = Vec::new();
    for c in &cfg.source_columns {
        if fields.iter().any(|(f, _)| f == c) {
            continue;
        }
        let vals = col_f64(&batch, c).with_context(|| format!("source column {c}"))?;
        let sampled: Vec<Option<f64>> = idx.iter().map(|&i| vals[i as usize]).collect();
        fields.push((c.clone(), DataType::Float64));
        cols.push(f64_opt(&sampled));
        src_names.push(c.clone());
    }
    // cross-asset alphas when --cross-symbol is given
    if let Some(xs) = &args.cross_symbol {
        let other = load_midpath(&args.store, &args.market, &args.date, xs)?;
        let dmid: Vec<f64> = idx.iter().map(|&i| mid[i as usize]).collect();
        let dseg: Vec<i32> = idx.iter().map(|&i| seg[i as usize]).collect();
        for (name, col) in cross_alphas(&dec_ts, &dmid, tick_px, &dseg, &other) {
            fields.push((name, DataType::Float32));
            cols.push(f32_arr(&col));
        }
    }
    let schema = Arc::new(Schema::new(
        fields
            .iter()
            .map(|(n, t)| Field::new(n.clone(), t.clone(), true))
            .collect::<Vec<_>>(),
    ));
    let rb = RecordBatch::try_new(schema.clone(), cols)?;
    write_parquet(
        &decisions_path(&args.cache, &args.symbol, &args.date),
        schema,
        &rb,
    )?;

    // ---- fills parquet (one row per decision, fixed-size lists per side) ----
    let nk = cfg.offsets.len();
    let strip = |arr: &[i64], s: usize| -> Vec<i64> {
        let mut v = Vec::with_capacity(nd * nk);
        for d in 0..nd {
            v.extend_from_slice(&arr[(d * 2 + s) * nk..(d * 2 + s + 1) * nk]);
        }
        v
    };
    let item32 = Arc::new(Field::new("item", DataType::Int32, false));
    let item64 = Arc::new(Field::new("item", DataType::Int64, false));
    let fschema = Arc::new(Schema::new(vec![
        Field::new("dec_ts", DataType::Int64, true),
        Field::new("join_idx", DataType::Int64, true),
        Field::new(
            "ahead_bid",
            DataType::FixedSizeList(item32.clone(), nk as i32),
            true,
        ),
        Field::new(
            "ahead_ask",
            DataType::FixedSizeList(item32.clone(), nk as i32),
            true,
        ),
        Field::new(
            "fill_tt_bid",
            DataType::FixedSizeList(item64.clone(), nk as i32),
            true,
        ),
        Field::new(
            "fill_tt_ask",
            DataType::FixedSizeList(item64.clone(), nk as i32),
            true,
        ),
        Field::new(
            "fill_l3_bid",
            DataType::FixedSizeList(item64.clone(), nk as i32),
            true,
        ),
        Field::new(
            "fill_l3_ask",
            DataType::FixedSizeList(item64.clone(), nk as i32),
            true,
        ),
    ]));
    let fbatch = RecordBatch::try_new(
        fschema.clone(),
        vec![
            i64_arr(&dec_ts),
            i64_arr(&ft.join_idx),
            fsl_i32(&strip(&ft.ahead, tape::BID), nk),
            fsl_i32(&strip(&ft.ahead, tape::ASK), nk),
            fsl_i64(&strip(&ft.fill_tt, tape::BID), nk),
            fsl_i64(&strip(&ft.fill_tt, tape::ASK), nk),
            fsl_i64(&strip(&ft.fill_l3, tape::BID), nk),
            fsl_i64(&strip(&ft.fill_l3, tape::ASK), nk),
        ],
    )?;
    let fp = fills_path(&args.cache, &args.symbol, &args.date);
    write_parquet(&fp, fschema, &fbatch)?;

    // meta: single row {offsets, passive_fills, unknown_legs}
    let mschema = Arc::new(Schema::new(vec![
        Field::new(
            "offsets",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
        Field::new("passive_fills", DataType::Int64, true),
        Field::new("unknown_legs", DataType::Int64, true),
    ]));
    let mbatch = RecordBatch::try_new(
        mschema.clone(),
        vec![
            list1_i32(&cfg.offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()),
            i64_arr(&[ft.passive_fills]),
            i64_arr(&[ft.unknown_legs]),
        ],
    )?;
    write_parquet(&fp.with_extension("meta.parquet"), mschema, &mbatch)?;

    // midpath parquet
    let pschema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, true),
        Field::new("mid", DataType::Float64, true),
        Field::new("seg_end", DataType::Int64, true),
    ]));
    let pbatch = RecordBatch::try_new(
        pschema.clone(),
        vec![
            i64_arr(&midpath.ts),
            f64_arr(&midpath.mid),
            i64_arr(&midpath.seg_end),
        ],
    )?;
    write_parquet(&fp.with_extension("midpath.parquet"), pschema, &pbatch)?;

    println!(
        "mm build {} {}: {} decisions, {} passive fills",
        args.date, args.symbol, nd, ft.passive_fills
    );
    Ok(())
}
