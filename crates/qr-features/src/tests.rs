use super::*;
const P: i64 = PRICE_SCALE;
fn event(
    ts: i64,
    id: u64,
    side: char,
    action: i32,
    px: i64,
    qty: i64,
    trade: Option<u64>,
) -> Event {
    Event {
        seq: id,
        symbol: 0,
        side,
        ts_ns: ts,
        order_id: id,
        action,
        price: px * P,
        volume: qty,
        trade_id: trade,
        trade_price: trade.map(|_| 102 * P),
        flags: 0,
        system: None,
        line: id,
    }
}
fn apply(a: &mut Accumulator, event: Event, rows: &mut Vec<Row>) {
    if let Some(row) = a.apply(&event, Phase::Unknown).unwrap() {
        rows.push(row);
    }
}
#[test]
fn event_packets_complete_ties_and_preserve_mid_changes() {
    let mut a = Accumulator::new_event("X", 50).unwrap();
    let mut rows = Vec::new();
    apply(
        &mut a,
        event(1_000_000, 1, 'B', 1, 100, 10, None),
        &mut rows,
    );
    apply(
        &mut a,
        event(1_000_000, 2, 'S', 1, 102, 10, None),
        &mut rows,
    );
    assert!(rows.is_empty());
    apply(
        &mut a,
        event(2_000_000, 3, 'B', 1, 101, 10, None),
        &mut rows,
    );
    rows.push(a.finish().unwrap().unwrap());
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].ts_ns, 1_000_000);
    assert_eq!(rows[0].mid, Some(101.));
    assert_eq!(rows[1].mid, Some(101.5));
    assert_eq!(rows[1].n_mid_changes, 1);
    assert!(rows[1].realized_var > 0.);
    let plan = FeaturePlan::compile(0, &FeatureSpec::default()).unwrap();
    let index = plan
        .schema
        .fields()
        .iter()
        .rev()
        .take(plan.extra_columns)
        .position(|f| f.name() == "ask_px_1")
        .unwrap();
    assert_eq!(
        rows[0].event[plan.extra_columns - 1 - index],
        Some(102. * P as f64)
    );
    let empty = Accumulator::new_event("Y", 50).unwrap().finish().unwrap();
    assert!(empty.is_none());
}
#[test]
fn clearing_resets_ofi_history_without_readding_resting_depth() {
    let spec = FeatureSpec {
        windows: vec!["1s".into()],
        ..FeatureSpec::default()
    };
    let plan = Arc::new(FeaturePlan::compile(0, &spec).unwrap());
    let index = plan.schema.index_of("ofi_sum_1s").unwrap()
        - (plan.schema.fields().len() - plan.extra_columns);
    let mut engine = FeatureEngine::new(&plan);
    let mut book = Accumulator::new_event("SiZ5", 50).unwrap();
    let mut rows = Vec::new();
    let evening = Phase::Continuous("evening".into());
    for (event, phase, segment) in [
        (
            event(0, 1, 'B', 1, 100, 10, None),
            Phase::Continuous("main".into()),
            0,
        ),
        (
            event(0, 2, 'S', 1, 102, 4, None),
            Phase::Continuous("main".into()),
            0,
        ),
        (
            event(1_000_000, 99, 'B', 0, 100, 1, None),
            evening.clone(),
            2,
        ),
        (event(2_000_000, 1, 'B', 2, 100, 3, None), evening, 2),
    ] {
        if let Some(row) = book.apply_in_segment(&event, phase, segment, true).unwrap() {
            rows.push(row);
        }
    }
    rows.push(book.finish().unwrap().unwrap());
    for row in &mut rows {
        engine.update(row);
    }
    assert_eq!(rows[0].event[index], Some(6.0));
    assert_eq!((rows[1].bid_qty, rows[1].ask_qty), (Some(10), Some(4)));
    assert_eq!(
        (rows[1].ofi, rows[1].ofi_l5, rows[1].event[index]),
        (0, 0, Some(0.0))
    );
    assert_eq!(
        (rows[2].ofi, rows[2].ofi_l5, rows[2].event[index]),
        (-3, -3, Some(-3.0))
    );
}

#[test]
fn forts_l3_parquet_golden_and_prefix_invariance() {
    use arrow_array::{Array, Float64Array, RecordBatch, StringArray, UInt64Array};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let date = chrono::NaiveDate::from_ymd_opt(2025, 11, 5).unwrap();
    let t = qr_typea::time_ns(date, "100000000000").unwrap();
    let ms = 1_000_000;
    let specimen = [
        event(t, 1, 'B', 1, 100, 10, None),
        event(t, 2, 'S', 1, 102, 20, None),
        event(t + 10 * ms, 3, 'B', 1, 100, 6, None),
        event(t + 10 * ms, 9, 'B', 1, 99, 3, None),
        event(t + 20 * ms, 1, 'B', 2, 100, 4, Some(1)),
        event(t + 20 * ms, 9, 'B', 0, 99, 3, None),
        event(t + 20 * ms + 1, 3, 'S', 0, 102, 1, None),
        event(t + 24 * ms, 1, 'B', 2, 100, 8, Some(2)),
        event(t + 40 * ms, 4, 'B', 1, 100, 9, None),
        event(t + 50 * ms, 5, 'B', 1, 0, 9, None),
        event(t + 50 * ms, 5, 'B', 2, 0, 7, Some(7)),
        event(t + 50 * ms, 2, 'S', 2, 102, 7, Some(7)),
        event(t + 60 * ms, 5, 'B', 2, 0, 2, Some(7)),
        event(t + 70 * ms, 4, 'B', 1, 101, 5, None),
        event(t + 2_000 * ms, 4, 'B', 0, 101, 1, None),
    ];
    let calendar = Arc::new(
        Calendar::from_reader(
            br#"{"meta":{},"days":{"2025-11-05":{"weekday":"Wed","day_type":"workday","sections":{
        "futures":{"trading":true,"sessions":[
        {"session":"main","start":"10:00:00","end":"10:00:01"},
        {"session":"clearing","start":"10:00:01","end":"10:00:02"},
        {"session":"evening","start":"10:00:02","end":"11:00:00"}]}}}}}"#
                .as_slice(),
        )
        .unwrap(),
    );
    let spec = FeatureSpec {
        session_policy: FeatureSessionPolicy::ResetAtClearing,
        l3: Some(L3Spec {
            queue_depths: vec![2],
            flow_windows: vec!["10ms".into()],
            packet_ema_half_lives: vec![1],
            ..L3Spec::default()
        }),
        ..FeatureSpec::default()
    };
    let replay = |initial_events: usize, threads| -> (Vec<u8>, RecordBatch) {
        let root = tempfile::tempdir().unwrap();
        let mut symbols = Symbols::default();
        let si = symbols.intern("SiZ5").unwrap();
        let ri = symbols.intern("RIH6").unwrap();
        let mut sorter = qr_store::Sorter::new(root.path()).unwrap();
        let mut validator = qr_validate::Validator::new(false, "futures", "2025-11-05");
        for (i, (mut e, symbol)) in specimen[..initial_events]
            .iter()
            .cloned()
            .map(|e| (e, si))
            .chain([(event(t, 1, 'B', 1, 100, 1, None), ri)])
            .enumerate()
        {
            e.symbol = symbol;
            e.seq = i as u64 + 1;
            e.line = e.seq;
            validator.observe(&mut e, &symbols);
            sorter.push(e, &symbols).unwrap();
        }
        validator.finish();
        sorter
            .write_day(root.path(), "futures", "2025-11-05", &symbols, &validator)
            .unwrap();
        let summary = run_event_spec(
            &Config {
                store: root.path().into(),
                market: "futures".into(),
                date,
                bar: "event".into(),
                symbols: None,
                calendar: Some(Arc::clone(&calendar)),
                section_map: Arc::new(InstrumentsMap::builtin()),
                large_order_lots: 50,
                main_session: false,
                spec_map: Arc::new(SpecMap::uniform(1.0)),
            },
            &spec,
            threads,
        )
        .unwrap();
        let builder =
            ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&summary.path).unwrap())
                .unwrap();
        assert_eq!(builder.metadata().num_row_groups(), 2);
        let mut batches = builder.with_row_groups(vec![1]).build().unwrap();
        let si = batches.next().unwrap().unwrap();
        assert!(batches.next().is_none());
        (std::fs::read(summary.path).unwrap(), si)
    };
    let (bytes, full) = replay(specimen.len(), 1);
    let (parallel, _) = replay(specimen.len(), 2);
    assert_eq!(bytes, parallel);
    let (_, prefix) = replay(7, 1);
    assert_eq!(full.num_rows(), 10);
    assert_eq!(prefix.num_rows(), 4);
    assert_eq!(
        full.column_by_name("symbol")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .value(0),
        "SiZ5"
    );
    for (f, (full, prefix)) in full
        .schema()
        .fields()
        .iter()
        .zip(full.columns().iter().zip(prefix.columns()))
    {
        assert_eq!(
            &full.slice(0, prefix.len()),
            prefix,
            "prefix of {}",
            f.name()
        );
    }
    let value = |name: &str, i| {
        let col = full
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        (!col.is_null(i)).then(|| col.value(i))
    };
    for (name, row, expected) in [
        ("l3_bid_queue_count_2", 1, Some(1.0)),
        ("l3_bid_queue_count_2", 2, None),
        ("l3_bid_away_add_qty", 1, Some(3.0)),
        ("l3_bid_improving_add_qty", 0, Some(10.0)),
        ("l3_bid_touch_add_qty", 1, Some(6.0)),
        ("l3_bid_improving_add_qty_10ms", 1, Some(0.0)),
        ("l3_bid_touch_add_qty_ema_1", 0, None),
        ("l3_bid_touch_add_qty_ema_1", 1, Some(3.0)),
        ("l3_bid_queue_count_1", 2, Some(2.0)),
        ("l3_bid_queue_mean_size_1", 2, Some(6.0)),
        ("l3_bid_queue_hhi_1", 2, Some(0.5)),
        ("l3_bid_queue_head_age_ns_1", 2, Some((20 * ms) as f64)),
        ("l3_bid_queue_weighted_age_ns_1", 2, Some((15 * ms) as f64)),
        ("l3_bid_touch_fill_qty", 2, Some(4.0)),
        ("l3_bid_visible_fill_qty", 2, Some(4.0)),
        ("l3_bid_cancel_fleeting_share", 1, None),
        ("l3_bid_away_cancel_qty", 2, Some(3.0)),
        ("l3_bid_cancel_fleeting_share", 2, Some(1.0)),
        ("l3_bid_touch_cancel_qty", 3, Some(6.0)),
        ("l3_ask_touch_cancel_qty", 3, Some(0.0)),
        (
            "l3_bid_cancel_lifetime_mean_ns",
            3,
            Some((10 * ms + 1) as f64),
        ),
        ("l3_bid_cancel_fleeting_share", 3, Some(0.0)),
        ("l3_bid_touch_cancel_fill_ratio", 3, None),
        ("l3_bid_touch_fill_qty", 4, Some(6.0)),
        ("l3_bid_touch_cancel_fill_ratio_10ms", 4, Some(0.6)),
        ("l3_bid_excess_fill_qty", 4, Some(2.0)),
        ("l3_bid_queue_count_1", 4, None),
        ("l3_ofi_fill", 4, Some(-6.0)),
        ("mid", 4, None),
        ("mid", 5, Some(101.0)),
        ("l3_bid_market_fill_qty", 6, Some(7.0)),
        ("l3_ask_visible_fill_qty", 6, Some(7.0)),
        ("l3_ofi", 6, Some(7.0)),
        ("l3_bid_market_fill_qty", 7, Some(0.0)),
        ("l3_bid_excess_fill_qty", 7, Some(2.0)),
        ("l3_bid_touch_replace_out_qty", 8, Some(9.0)),
        ("l3_bid_improving_replace_in_qty", 8, Some(5.0)),
        ("l3_ofi", 8, Some(-4.0)),
        ("l3_bid_touch_cancel_qty", 9, Some(5.0)),
        ("l3_ofi_ema_1", 9, None),
        ("l3_ask_queue_head_age_ns_1", 9, Some((2_000 * ms) as f64)),
    ] {
        assert_eq!(value(name, row), expected, "{name} at row {row}");
    }
    let n_trades = full
        .column_by_name("n_trades")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert_eq!(&n_trades.values()[6..8], &[1, 0]);
    let n_mid_changes = full
        .column_by_name("n_mid_changes")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert_eq!(n_mid_changes.value(5), 0);
}

#[test]
fn ideas_projection_clocks_and_context_golden() {
    let day = chrono::NaiveDate::from_ymd_opt(2025, 11, 5).unwrap();
    let t = qr_typea::time_ns(day, "100000000000").unwrap();
    let ms = 1_000_000;
    let mut raw = vec![
        event(t, 1, 'B', 1, 100, 10, None),
        event(t, 2, 'S', 1, 104, 10, None),
        event(t, 3, 'B', 1, 97, 8, None),
        event(t, 4, 'S', 1, 106, 4, None),
        event(t + 10 * ms, 5, 'B', 1, 98, 4, None),
        event(t + 10 * ms, 90, 'B', 0, 0, 1, None),
        event(t + 11 * ms, 2, 'S', 0, 104, 10, None),
        event(t + 12 * ms, 4, 'S', 0, 106, 4, None),
        event(t + 13 * ms, 6, 'S', 1, 103, 10, None),
        event(t + 14 * ms, 7, 'S', 1, 102, 10, None),
        event(t + 15 * ms, 91, 'B', 2, 0, 2, Some(10)),
        event(t + 15 * ms, 7, 'S', 2, 102, 2, Some(10)),
        event(t + 15 * ms, 92, 'S', 2, 0, 7, Some(11)),
        event(t + 16 * ms, 1, 'B', 2, 100, 1, Some(12)),
        event(t + 16 * ms, 93, 'S', 2, 0, 1, Some(12)),
        event(t + 17 * ms, 91, 'B', 2, 0, 1, Some(10)),
        event(t + 18 * ms, 94, 'S', 0, 0, 1, None),
    ];
    raw[10].trade_price = None;
    raw[12].trade_price = None;
    raw[13].trade_price = Some(100 * P);
    raw[14].trade_price = Some(100 * P);
    for (i, e) in raw.iter_mut().enumerate() {
        e.seq = i as u64 + 1;
    }
    let replay = |mode, n| {
        let spec = FeatureSpec {
            ideas: Some(IdeasSpec {
                depth: Some(IdeasDepthSpec {
                    mode,
                    depths: vec![2, 4],
                    pressure_depth: 4,
                    decay: 0.5,
                }),
                clocks: Some(IdeasClockSpec {
                    event_ema_half_lives: vec![1, 2],
                    trade_ema_half_lives: vec![1],
                    activity_ema_half_lives: vec![1],
                    time_windows: vec!["5ms".into(), "10ms".into()],
                    custom_edges: vec!["2:2".into()],
                }),
                context: Some(IdeasContextSpec::default()),
            }),
            ..FeatureSpec::default()
        };
        let plan = Arc::new(FeaturePlan::compile(0, &spec).unwrap());
        let mut engine = FeatureEngine::new(&plan);
        let ideas = Ideas::new(plan.ideas.as_ref().unwrap(), 1.0).unwrap();
        let mut a = Accumulator::create("SiZ5", 0, 50, None, Some(ideas)).unwrap();
        let mut rows = Vec::new();
        for e in &raw[..n] {
            apply(&mut a, e.clone(), &mut rows);
        }
        rows.push(a.finish().unwrap().unwrap());
        for row in &mut rows {
            engine.update(row);
        }
        (plan, rows)
    };
    let (plan, rows) = replay(DepthMode::TickOffsets, raw.len());
    let (_, prefix) = replay(DepthMode::TickOffsets, 13);
    for (full, prefix) in rows.iter().zip(prefix) {
        assert_eq!(full.ts_ns, prefix.ts_ns);
        assert_eq!(full.event, prefix.event);
    }
    let index = |name: &str| {
        plan.schema.index_of(&format!("ideas_{name}")).unwrap()
            - (plan.schema.fields().len() - plan.extra_columns)
    };
    let value = |name, i: usize| rows[i].event[index(name)];
    assert_eq!(value("last_print_sign", 7), Some(-1.0));
    assert_eq!((rows[7].buy_aggr_volume, rows[7].sell_aggr_volume), (0, 1));
    let (_, occupied) = replay(DepthMode::OccupiedRanks, 4);
    assert_eq!(occupied[0].event[index("cum_qty_2")], Some(32.0));
    assert_eq!(value("cum_qty_2", 0), Some(20.0));
    assert_eq!(value("cum_qty_4", 0), Some(32.0));
    let direct = |bids: &[(i32, f64)], asks: &[(i32, f64)]| {
        let sum = |qs: &[(i32, f64)]| qs.iter().map(|&(i, q)| 0.5_f64.powi(i) * q).sum::<f64>();
        sum(bids) - sum(asks)
    };
    let old = direct(&[(0, 10.0), (3, 8.0)], &[(0, 10.0), (2, 4.0)]);
    let new = direct(&[(0, 10.0), (2, 4.0), (3, 8.0)], &[(0, 10.0), (2, 4.0)]);
    for (name, i, expected) in [
        (
            "side_vwap_diff_ticks_4",
            0,
            Some((1040.0 + 424.0) / 14.0 - (1000.0 + 776.0) / 18.0),
        ),
        ("decay_pressure", 1, Some(new - old)),
        ("decay_pressure", 3, None),
        ("decay_pressure", 4, Some(0.0)),
        ("activity_decay_pressure_ema_1", 1, Some(0.5)),
        ("event_mid_ticks_ema_1", 0, None),
        ("event_mid_ticks_ema_1", 1, Some(102.0)),
        ("event_mid_ticks_ema_2", 1, None),
        ("raw_events_10ms", 1, Some(6.0)),
        ("raw_events_5ms", 1, Some(2.0)),
        ("time_decay_pressure_mean_10ms", 1, Some(0.5)),
        ("time_decay_pressure_mean_diff_5ms_10ms", 1, Some(0.5)),
        ("mid_up_age_events", 2, Some(0.0)),
        ("mid_up_age_events", 4, Some(2.0)),
        ("mid_down_age_events", 4, None),
        ("mid_down_age_ms", 5, Some(0.0)),
        ("last_print_qty", 6, Some(7.0)),
        ("last_print_sign", 6, None),
        ("last_print_vwap", 6, None),
        ("priced_packet_print_vwap", 6, Some(102.0)),
        ("mid_minus_last_vwap_ticks", 6, Some(-1.0)),
        ("trade_qty_ema_1", 6, Some(4.5)),
        ("trade_signed_qty_ema_1", 6, None),
        ("trade_signed_ema_ratio_1", 6, None),
        ("trade_signed_ema_ratio_1", 7, Some(1.0 / 3.0)),
        ("raw_trade_rows_10ms", 8, Some(6.0)),
        ("print_age_events", 8, Some(1.0)),
        ("buy_age_events", 7, Some(3.0)),
        ("sell_age_ms", 8, Some(1.0)),
        ("print_age_asymmetry_events", 7, Some(-4.0_f64.ln())),
        ("tod", 0, Some(10.0 / 24.0)),
        ("week", 0, Some((2.0 + 10.0 / 24.0) / 7.0)),
    ] {
        match (value(name, i), expected) {
            (Some(actual), Some(expected)) => assert!(
                (actual - expected).abs() < 1e-10,
                "{name}[{i}]: {actual} != {expected}"
            ),
            (actual, expected) => assert_eq!(actual, expected, "{name}[{i}]"),
        }
    }
    let half = 1.0 - 2.0_f64.powf(-0.5);
    assert_eq!(value("event_mid_ticks_ema_2", 2), Some(102.0 + half));
    assert_eq!(
        value("event_mid_ticks_ema_2", 3),
        value("event_mid_ticks_ema_2", 2)
    );
    assert!(
        (value("event_mid_ticks_std_2", 2).unwrap() - (half * (1.0 - half)).sqrt()).abs() < 1e-10
    );
    assert!((value("event_ema_mid_ticks_diff_1_2", 2).unwrap() - (0.5 - half)).abs() < 1e-10);
}

#[test]
fn native_mid_asof_labels_use_closed_packets_and_calendar_segments() {
    use arrow_array::{Array, Float64Array, Int16Array, TimestampNanosecondArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let root = tempfile::tempdir().unwrap();
    let date = chrono::NaiveDate::from_ymd_opt(2025, 11, 5).unwrap();
    let t = qr_typea::time_ns(date, "100000000000").unwrap();
    let ms = 1_000_000;
    let raw = [
        event(t, 1, 'B', 1, 100, 10, None),
        event(t, 2, 'S', 1, 102, 10, None),
        event(t + ms, 2, 'S', 1, 104, 10, None),
        event(t + ms, 1, 'B', 1, 101, 10, None),
        event(t + 3 * ms, 1, 'B', 0, 101, 10, None),
        event(t + 4 * ms, 1, 'B', 1, 102, 10, None),
        event(t + 5 * ms, 1, 'B', 1, 98, 10, None),
        event(t + 6 * ms, 1, 'B', 1, 100, 10, None),
        event(t + 997 * ms, 1, 'B', 1, 100, 10, None),
        event(t + 999 * ms, 1, 'B', 1, 100, 10, None),
        event(t + 2000 * ms, 1, 'B', 1, 102, 10, None),
        event(t + 2999 * ms, 1, 'B', 1, 102, 10, None),
        event(t + 3000 * ms, 1, 'B', 1, 100, 10, None),
        event(t + 3001 * ms, 1, 'B', 1, 100, 10, None),
    ];
    let mut symbols = Symbols::default();
    let mut sorter = qr_store::Sorter::new(root.path()).unwrap();
    let mut validator = qr_validate::Validator::new(false, "futures", "2025-11-05");
    for name in ["SiZ5", "RIH6"] {
        let symbol = symbols.intern(name).unwrap();
        for (i, mut e) in raw.iter().cloned().enumerate() {
            e.symbol = symbol;
            e.seq = i as u64;
            e.line = e.seq;
            validator.observe(&mut e, &symbols);
            sorter.push(e, &symbols).unwrap();
        }
    }
    validator.finish();
    sorter
        .write_day(root.path(), "futures", "2025-11-05", &symbols, &validator)
        .unwrap();
    let calendar = Calendar::from_reader(
        br#"{"meta":{},"days":{"2025-11-05":{"weekday":"Wed","day_type":"workday","sections":{
        "futures":{"trading":true,"sessions":[
        {"session":"main","start":"10:00:00","end":"10:00:03","breaks":[
        {"name":"clearing","start":"10:00:01","end":"10:00:02"}]},
        {"session":"evening","start":"10:00:03","end":"11:00:00"}]}}}}}"#
            .as_slice(),
    )
    .unwrap();
    let mut config = Config {
        store: root.path().into(),
        market: "futures".into(),
        date,
        bar: "event".into(),
        symbols: None,
        calendar: None,
        section_map: Arc::new(InstrumentsMap::builtin()),
        large_order_lots: 50,
        main_session: false,
        spec_map: Arc::new(SpecMap::uniform(2.0)),
    };
    let mut spec = FeatureSpec {
        windows: vec!["10ms".into()],
        ..FeatureSpec::default()
    };
    config.calendar = Some(Arc::new(calendar));
    let base = run_event_spec(&config, &spec, 1).unwrap();
    let unchanged = std::fs::read(&base.path).unwrap();
    spec.mid_asof = Some(MidAsOfSpec {
        asof_horizons: vec!["1ms".into(), "2ms".into()],
        direction_dead_zone_ticks: Some(0.5),
    });
    spec.labels = vec!["dir:2ms".into()];
    let serial = run_event_spec(&config, &spec, 1).unwrap();
    assert_eq!(unchanged, std::fs::read(&serial.path).unwrap());
    let path = root
        .path()
        .join("labels/bar=event/market=futures/date=2025-11-05/part-0.parquet");
    let serial_labels = std::fs::read(&path).unwrap();
    let parallel = run_event_spec(&config, &spec, 2).unwrap();
    assert_eq!(serial.rows, 24);
    assert_eq!(serial.rows, parallel.rows);
    assert_eq!(unchanged, std::fs::read(&serial.path).unwrap());
    assert!(
        serial_labels == std::fs::read(&path).unwrap(),
        "serial and parallel label Parquet differ"
    );

    let batch = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path).unwrap())
        .unwrap()
        .build()
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let ts = batch
        .column_by_name("ts_ns")
        .unwrap()
        .as_any()
        .downcast_ref::<TimestampNanosecondArray>()
        .unwrap();
    let ticks = |h: u32, i| {
        batch
            .column_by_name(&format!("y_mid_asof_ticks_{h}ms"))
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .iter()
            .nth(i)
            .unwrap()
    };
    let direction = |i| {
        batch
            .column_by_name("y_mid_asof_dir_1ms")
            .unwrap()
            .as_any()
            .downcast_ref::<Int16Array>()
            .unwrap()
            .iter()
            .nth(i)
            .unwrap()
    };
    assert_eq!(ts.value(1), t + ms);
    assert_eq!(ticks(1, 0), Some(0.75));
    assert_eq!(ticks(2, 0), Some(0.75)); // as-of in the gap; do not use the 3ms row
    assert!(batch.column_by_name("y_dir_2ms").unwrap().is_null(0)); // legacy looks ahead to 3ms
    assert_eq!(ticks(2, 1), None); // exact target packet has no two-sided quote
    assert_eq!(ticks(1, 1), Some(0.0));
    assert_eq!(
        (direction(0), direction(3), direction(4)),
        (Some(1), Some(-1), Some(0))
    );
    assert_eq!(ticks(1, 6), Some(0.0));
    assert_eq!(ticks(1, 7), None); // exact clearing start, with no clearing rows
    assert_eq!(ticks(2, 7), None);
    assert_eq!(ticks(1, 9), None); // exact session end, although next session has a packet
    assert_eq!(ticks(1, 10), Some(0.0));
    assert_eq!(ticks(2, 10), None); // target exceeds observed coverage in the final session
    config.calendar = None;
    assert!(
        run_event_spec(&config, &spec, 1)
            .unwrap_err()
            .to_string()
            .contains("require a calendar")
    );
}

#[test]
fn forts_event_parquet_packet_and_clearing_baseline() {
    use arrow_array::{
        Array, Float64Array, Int64Array, StringArray, TimestampNanosecondArray, UInt64Array,
    };
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let root = tempfile::tempdir().unwrap();
    let day = chrono::NaiveDate::from_ymd_opt(2025, 11, 5).unwrap();
    let t = qr_typea::time_ns(day, "100000000000").unwrap();
    let mut symbols = Symbols::default();
    let si = symbols.intern("SiZ5").unwrap();
    let ri = symbols.intern("RIH6").unwrap();
    let mut sorter = qr_store::Sorter::new(root.path()).unwrap();
    let mut validator = qr_validate::Validator::new(false, "futures", "2025-11-05");
    for (symbol, seq, line, mut e) in [
        (si, 1, 1, event(t, 1, 'B', 1, 100, 10, None)),
        (si, 2, 2, event(t, 2, 'S', 1, 102, 10, None)),
        (si, 3, 4, event(t + 1_000_000, 1, 'B', 1, 101, 8, None)),
        (si, 3, 3, event(t + 1_000_000, 1, 'B', 0, 100, 1, None)),
        (si, 4, 5, event(t + 1_000_000, 3, 'B', 1, 0, 3, None)),
        (si, 5, 6, event(t + 1_000_000, 3, 'B', 2, 0, 2, Some(7))),
        (si, 6, 7, event(t + 1_000_000, 2, 'S', 2, 102, 2, Some(7))),
        (si, 7, 8, event(t + 2_000_000_000, 2, 'S', 0, 102, 8, None)),
        (si, 8, 9, event(t + 2_001_000_000, 4, 'S', 1, 104, 4, None)),
        (ri, 1, 10, event(t, 1, 'B', 1, 200, 1, None)),
    ] {
        e.symbol = symbol;
        e.seq = seq;
        e.line = line;
        validator.observe(&mut e, &symbols);
        sorter.push(e, &symbols).unwrap();
    }
    validator.finish();
    sorter
        .write_day(root.path(), "futures", "2025-11-05", &symbols, &validator)
        .unwrap();
    let calendar = Calendar::from_reader(std::io::Cursor::new(
        r#"{"meta":{},"days":{"2025-11-05":{"weekday":"Wed","day_type":"workday","sections":{
        "futures":{"trading":true,"sessions":[
        {"session":"main","start":"10:00:00","end":"10:00:01"},
        {"session":"clearing","start":"10:00:01","end":"10:00:02"},
        {"session":"evening","start":"10:00:02","end":"11:00:00"}]}}}}}"#,
    ))
    .unwrap();
    let config = Config {
        store: root.path().into(),
        market: "futures".into(),
        date: day,
        bar: "event".into(),
        symbols: None,
        calendar: Some(Arc::new(calendar)),
        section_map: Arc::new(InstrumentsMap::builtin()),
        large_order_lots: 50,
        main_session: false,
        spec_map: Arc::new(SpecMap::uniform(1.0)),
    };
    let spec = FeatureSpec {
        windows: vec!["3s".into()],
        bands: vec!["1s".into()],
        session_policy: FeatureSessionPolicy::ResetAtClearing,
        ..FeatureSpec::default()
    };
    let serial = run_event_spec(&config, &spec, 1).unwrap();
    assert_eq!((serial.events, serial.rows), (10, 5));
    let bytes = std::fs::read(&serial.path).unwrap();
    let parallel = run_event_spec(&config, &spec, 2).unwrap();
    assert_eq!((parallel.events, parallel.rows), (10, 5));
    assert_eq!(std::fs::read(&parallel.path).unwrap(), bytes);

    let builder =
        ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&serial.path).unwrap())
            .unwrap();
    assert_eq!(builder.schema().metadata()["bar_ns"], "0");
    assert_eq!(builder.schema().metadata()["price_scale"], P.to_string());
    assert_eq!(builder.metadata().num_row_groups(), 2);
    let mut batches = builder.with_row_groups(vec![1]).build().unwrap();
    let si = batches.next().unwrap().unwrap();
    assert!(batches.next().is_none());
    macro_rules! column {
        ($name:literal, $ty:ty) => {
            si.column_by_name($name)
                .unwrap()
                .as_any()
                .downcast_ref::<$ty>()
                .unwrap()
        };
    }
    assert_eq!(column!("symbol", StringArray).value(0), "SiZ5");
    assert_eq!(
        column!("ts_ns", TimestampNanosecondArray).values().as_ref(),
        &[t, t + 1_000_000, t + 2_000_000_000, t + 2_001_000_000]
    );
    assert_eq!(column!("phase", StringArray).value(0), "continuous:main");
    assert_eq!(column!("phase", StringArray).value(2), "continuous:evening");
    assert_eq!(
        column!("n_events", UInt64Array).values().as_ref(),
        &[2, 5, 1, 1]
    );
    assert_eq!(
        column!("n_trades", UInt64Array).values().as_ref(),
        &[0, 1, 0, 0]
    );
    assert_eq!(column!("buy_aggr_volume", Int64Array).value(1), 2);
    assert_eq!(column!("bid_px", Int64Array).value(1), 101 * P);
    assert_eq!(column!("bid_qty", Int64Array).value(1), 8);
    assert_eq!(column!("ask_qty", Int64Array).value(1), 8);
    assert_eq!(column!("bid_cancels_vol", Int64Array).value(1), 1);
    assert!(column!("mid", Float64Array).is_null(2));
    assert_eq!(column!("mid", Float64Array).value(3), 102.5);
    assert_eq!(column!("trade_count_3s", Float64Array).value(1), 1.0);
    assert_eq!(column!("trade_count_3s", Float64Array).value(2), 0.0);
    assert!(column!("since_trade_ns", Float64Array).is_null(2));
    assert_eq!(column!("gap_ns_sum", Float64Array).value(2), 0.0);
    assert_eq!(column!("bid_px", Int64Array).value(2), 101 * P);
    assert!(column!("warmup", arrow_array::BooleanArray).value(2));

    let no_calendar = Config {
        calendar: None,
        ..config
    };
    assert!(
        run_event_spec(&no_calendar, &spec, 1)
            .unwrap_err()
            .to_string()
            .contains("requires event mode and a calendar")
    );
}

#[test]
fn hand_computed_book_flow_ofi_trades_and_returns() {
    let mut a = Accumulator::new("X", 1_000_000_000, 50).unwrap();
    let mut rows = Vec::new();
    for (id, side, px, qty) in [
        (1, 'B', 100, 10),
        (3, 'B', 99, 20),
        (2, 'S', 102, 6),
        (4, 'S', 103, 4),
    ] {
        apply(&mut a, event(0, id, side, 1, px, qty, None), &mut rows);
    }
    for (id, side, action, px) in [(10, 'B', 1, 103), (10, 'B', 2, 103), (2, 'S', 2, 102)] {
        apply(
            &mut a,
            event(
                200_000_000,
                id,
                side,
                action,
                px,
                2,
                (action == 2).then_some(100),
            ),
            &mut rows,
        );
    }
    for (id, side, action, px, qty) in [
        (1, 'B', 0, 100, 10),
        (2, 'S', 0, 102, 4),
        (4, 'S', 0, 103, 4),
        (5, 'S', 1, 104, 5),
    ] {
        apply(
            &mut a,
            event(400_000_000, id, side, action, px, qty, None),
            &mut rows,
        );
    }
    for (ts, id, side, action, px, qty, trade, execution) in [
        (1_000_000_000, 3, 'B', 2, 99, 3, Some(200), 101),
        (1_000_000_000, 5, 'S', 2, 104, 3, Some(200), 101),
        (1_100_000_000, 20, 'B', 1, 0, 5, None, 0),
        (1_100_000_000, 20, 'B', 2, 0, 7, Some(300), 104),
        (1_100_000_000, 5, 'S', 2, 104, 7, Some(300), 104),
        (1_200_000_000, 21, 'B', 1, 98, 1, None, 0),
        (1_200_000_000, 22, 'S', 1, 105, 1, None, 0),
        (1_200_000_000, 21, 'B', 2, 98, 1, Some(400), 100),
        (1_200_000_000, 22, 'S', 2, 105, 1, Some(400), 100),
        (1_300_000_000, 999, 'B', 2, 99, 2, Some(500), 99),
    ] {
        let mut e = event(ts, id, side, action, px, qty, trade);
        e.trade_price = trade.map(|_| execution * P);
        apply(&mut a, e, &mut rows);
    }
    apply(
        &mut a,
        event(3_000_000_000, 30, 'S', 1, 100, 5, None),
        &mut rows,
    );
    apply(
        &mut a,
        event(4_000_000_000, 40, 'B', 1, 101, 1, None),
        &mut rows,
    );
    rows.push(a.finish().unwrap().unwrap());
    assert!(a.finish().unwrap().is_none());
    assert_eq!(
        rows.iter().map(|r| r.ts_ns).collect::<Vec<_>>(),
        [1, 2, 4, 5].map(|x| x * 1_000_000_000)
    );
    let r = &rows[0];
    assert_eq!(
        (r.bid_px, r.bid_qty, r.ask_px, r.ask_qty),
        (Some(99 * P), Some(20), Some(104 * P), Some(5))
    );
    assert_eq!(
        (r.mid, r.spread, r.microprice),
        (Some(101.5), Some(5 * P), Some(103 * P))
    );
    assert_eq!((r.depth_bid_l5, r.depth_ask_l5), (Some(20), Some(5)));
    assert_eq!((r.imb_l1, r.imb_l5), (Some(0.6), Some(0.6)));
    assert!(!r.crossed);
    assert_eq!((r.ofi, r.ofi_l5), (0, 0));
    assert_eq!(
        (r.n_trades, r.volume, r.notional, r.vwap),
        (1, 2, Some(204.0), Some(102 * P))
    );
    assert_eq!(
        (r.buy_aggr_volume, r.sell_aggr_volume, r.unknown_aggr_volume),
        (2, 0, 0)
    );
    assert_eq!(
        (r.bid_adds_n, r.bid_adds_vol, r.ask_adds_n, r.ask_adds_vol),
        (3, 32, 3, 15)
    );
    assert_eq!(
        (
            r.bid_cancels_n,
            r.bid_cancels_vol,
            r.ask_cancels_n,
            r.ask_cancels_vol
        ),
        (1, 10, 2, 8)
    );
    assert_eq!((r.market_adds_n, r.hidden_fill_vol), (0, 0));
    assert_eq!(
        (r.mid_first, r.mid_last, r.n_mid_changes),
        (Some(101.0), Some(101.5), 1)
    );
    assert!((r.realized_var - (101.5f64 / 101.0).ln().powi(2)).abs() < 1e-15);
    let r = &rows[1];
    assert_eq!(
        (r.bid_px, r.bid_qty, r.ask_px, r.ask_qty),
        (Some(99 * P), Some(17), None, None)
    );
    assert_eq!(
        (r.mid, r.spread, r.microprice, r.imb_l1, r.imb_l5),
        (None, None, None, None, None)
    );
    assert_eq!((r.depth_bid_l5, r.depth_ask_l5), (Some(17), None));
    assert_eq!((r.ofi, r.ofi_l5), (2, 2));
    assert_eq!(
        (r.n_trades, r.volume, r.notional, r.vwap),
        (4, 13, Some(1329.0), Some(10_223_076_923))
    );
    assert_eq!(
        (r.buy_aggr_volume, r.sell_aggr_volume, r.unknown_aggr_volume),
        (7, 4, 2)
    );
    // 200: both resting -> larger id (5, S); 300: 20 not resting -> B;
    // 400: neither resting -> larger id (22, S); 500: single row
    assert_eq!((r.fill_bid_n, r.fill_ask_n), (1, 2));
    assert_eq!(
        (r.bid_adds_n, r.bid_adds_vol, r.ask_adds_n, r.ask_adds_vol),
        (2, 6, 1, 1)
    );
    assert_eq!((r.market_adds_n, r.hidden_fill_vol), (1, 9));
    assert_eq!(
        (r.mid_first, r.mid_last, r.n_mid_changes, r.realized_var),
        (Some(101.5), None, 0, 0.0)
    );
    assert_eq!(
        (rows[2].ofi, rows[2].ofi_l5, rows[2].mid, rows[2].microprice),
        (-5, -5, Some(99.5), Some(9_977_272_727))
    );
    assert!(rows[3].crossed);
    assert_eq!(
        (
            a.rules.non_resting,
            a.rules.both_resting,
            a.rules.neither_resting,
            a.rules.single_row,
            a.rules.malformed
        ),
        (2, 1, 1, 1, 0)
    );
    for r in rows {
        assert_eq!(
            r.buy_aggr_volume + r.sell_aggr_volume + r.unknown_aggr_volume,
            r.volume
        );
    }
}
#[test]
fn errors_empty_markets_duplicates_and_missing_prices() {
    for bad in [
        "",
        "0s",
        "1h",
        "-1s",
        "1.5s",
        "../1s",
        "9223372036854775807m",
    ] {
        assert!(bar_ns(bad).is_err());
    }
    assert_eq!(bar_ns("100ms").unwrap(), 100_000_000);
    assert_eq!(bar_ns("1m").unwrap(), 60_000_000_000);
    assert!(Accumulator::new("X", 0, 50).is_err());
    let mut a = Accumulator::new("X", 10, 50).unwrap();
    assert!(a.finish().unwrap().is_none());
    a.apply(&event(0, 1, 'B', 1, 0, 5, None), Phase::Unknown)
        .unwrap();
    let r = a.finish().unwrap().unwrap();
    assert!(r.bid_px.is_none() && r.ask_px.is_none() && r.depth_bid_l5.is_none());
    assert_eq!(r.market_adds_n, 1);
    let mut e = event(10, 2, 'B', 2, 1, 2, Some(77));
    e.trade_price = None;
    a.apply(&e, Phase::Unknown).unwrap();
    let r = a.finish().unwrap().unwrap();
    assert_eq!((r.volume, r.notional, r.vwap), (2, None, None));
    e.ts_ns = 20;
    a.apply(&e, Phase::Unknown).unwrap();
    let r = a.finish().unwrap().unwrap();
    assert_eq!((r.n_trades, r.volume, r.notional), (0, 0, Some(0.0)));
    assert_eq!(a.rules.duplicate_trade_rows, 1);
    a.apply(&event(30, 3, 'B', 1, 1, 1, None), Phase::Unknown)
        .unwrap();
    assert!(
        a.apply(&event(29, 4, 'B', 1, 1, 1, None), Phase::Unknown)
            .is_err()
    );
}

#[test]
fn parquet_replay_calendar_end_phase_selection_and_overwrite() {
    use arrow_array::{BooleanArray, StringArray, TimestampNanosecondArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let root = tempfile::tempdir().unwrap();
    let day = chrono::NaiveDate::from_ymd_opt(2025, 11, 5).unwrap();
    let csv = format!(
        "{}\n1,X,B,100000100000,1,1,100,10,,\n2,X,S,100000100000,2,1,102,5,,\n3,Y,B,100000100000,1,1,1,1,,\n4,Y,S,100000100000,2,1,2,1,,\n5,X,B,100001100000,1,0,100,10,,\n6,Y,B,100001100000,1,0,1,1,,\n",
        qr_typea::STOCK_HEADER
    );
    let mut parser = qr_typea::Parser::new(std::io::Cursor::new(csv), Some(day)).unwrap();
    let mut sorter = qr_store::Sorter::new(root.path()).unwrap();
    let mut events = Vec::new();
    while let Some(e) = parser.next_event().unwrap() {
        events.push(e);
    }
    let mut v = qr_validate::Validator::new(true, "stock", "2025-11-05");
    for e in &mut events {
        v.observe(e, &parser.symbols);
        sorter.push(e.clone(), &parser.symbols).unwrap();
    }
    v.finish();
    sorter
        .write_day(root.path(), "stock", "2025-11-05", &parser.symbols, &v)
        .unwrap();
    let calendar = Calendar::from_reader(std::io::Cursor::new(
        r#"{
      "meta":{},"days":{"2025-11-05":{"weekday":"Wed","day_type":"workday","sections":{
      "shares":{"trading":true,"session_type":"normal","sessions":[
      {"session":"opening_auction","start":"10:00:00","end":"10:00:01"},
      {"session":"main","start":"10:00:00","end":"18:40:00"}]}}}}}"#,
    ))
    .unwrap();
    let mut config = Config {
        store: root.path().into(),
        market: "stock".into(),
        date: day,
        bar: "1s".into(),
        symbols: Some(["X".into()].into()),
        calendar: Some(Arc::new(calendar)),
        section_map: Arc::new(InstrumentsMap::builtin()),
        large_order_lots: 50,
        main_session: false,
        spec_map: Arc::new(SpecMap::uniform(1.0)),
    };
    let result = run(&config).unwrap();
    assert_eq!((result.events, result.rows), (3, 2));
    let read = || {
        let builder =
            ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&result.path).unwrap())
                .unwrap();
        assert_eq!(builder.schema().metadata()["price_scale"], P.to_string());
        assert_eq!(builder.schema().metadata()["bar_ns"], "1000000000");
        builder.build().unwrap().next().unwrap().unwrap()
    };
    let b = read();
    assert_eq!(
        b.column_by_name("phase")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .value(0),
        "opening_auction"
    );
    assert!(
        !b.column_by_name("tradable")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap()
            .value(0)
    );
    assert_eq!(
        b.column_by_name("phase")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .value(1),
        "continuous:main"
    );
    assert!(
        b.column_by_name("tradable")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap()
            .value(1)
    );
    assert_eq!(
        b.column_by_name("ts_ns")
            .unwrap()
            .as_any()
            .downcast_ref::<TimestampNanosecondArray>()
            .unwrap()
            .value(0),
        qr_typea::time_ns(day, "100001000000").unwrap()
    );
    drop(b);
    let before = std::fs::read(&result.path).unwrap();
    run(&config).unwrap();
    assert_eq!(before, std::fs::read(&result.path).unwrap());
    config.symbols = None;
    assert_eq!(run(&config).unwrap().rows, 4);
    let reader =
        ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&result.path).unwrap())
            .unwrap();
    assert_eq!(reader.metadata().num_row_groups(), 2);
    config.main_session = true;
    assert_eq!(run(&config).unwrap().rows, 2);
    config.main_session = false;
    let names = reader
        .build()
        .unwrap()
        .flat_map(|b| {
            let b = b.unwrap();
            b.column_by_name("symbol")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .iter()
                .map(|s| s.unwrap().to_owned())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(names, ["X", "X", "Y", "Y"]);
    config.symbols = Some(["X".into()].into());
    run(&config).unwrap();
    config.bar = "0s".into();
    assert!(run(&config).is_err());
    assert_eq!(before, std::fs::read(&result.path).unwrap());
    config.bar = "1s".into();
    let mut bad = events[0].clone();
    bad.ts_ns = i64::MAX;
    let mut sorter = qr_store::Sorter::new(root.path()).unwrap();
    sorter.push(bad, &parser.symbols).unwrap();
    sorter
        .write_day(root.path(), "stock", "2025-11-05", &parser.symbols, &v)
        .unwrap();
    assert!(
        run(&config)
            .unwrap_err()
            .to_string()
            .contains("bar end overflow")
    );
    assert_eq!(before, std::fs::read(&result.path).unwrap());
    config.symbols = Some(HashSet::new());
    assert_eq!(run(&config).unwrap().rows, 0);
    let reader =
        ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&result.path).unwrap())
            .unwrap();
    assert_eq!(reader.metadata().file_metadata().num_rows(), 0);
    assert!(!reader.schema().fields().is_empty());
    assert!(
        reader
            .schema()
            .field_with_name("mid")
            .unwrap()
            .is_nullable()
    );
}

#[test]
fn sell_aggressor_malformed_and_missing_id() {
    let mut a = Accumulator::new("X", 1000, 50).unwrap();
    let mut rows = Vec::new();
    for (ts, id, side, action, px, qty, trade) in [
        (0, 1, 'B', 1, 100, 10, None),
        (0, 2, 'S', 1, 102, 10, None),
        (10, 3, 'S', 1, 99, 2, None),
        (10, 1, 'B', 2, 100, 2, Some(11)),
        (10, 3, 'S', 2, 99, 2, Some(11)),
        (20, 777, 'B', 2, 100, 1, Some(12)),
        (20, 778, 'S', 2, 102, 1, Some(12)),
        (20, 779, 'B', 2, 100, 1, Some(12)),
        (30, 880, 'B', 2, 100, 1, Some(13)),
        (30, 881, 'B', 2, 100, 1, Some(13)),
        (40, 999, 'B', 2, 100, 1, None),
        (50, 1, 'B', 2, 100, 2, Some(11)),
        (50, 3, 'S', 2, 99, 2, Some(11)),
    ] {
        apply(
            &mut a,
            event(ts, id, side, action, px, qty, trade),
            &mut rows,
        );
    }
    let r = a.finish().unwrap().unwrap();
    assert_eq!(
        (
            r.n_trades,
            r.volume,
            r.buy_aggr_volume,
            r.sell_aggr_volume,
            r.unknown_aggr_volume
        ),
        // trade 11: buy leg written first but the sell order is the
        // non-resting one (MOEX fx row order) -> sell; 12/13 malformed
        (3, 4, 0, 2, 2)
    );
    assert_eq!((r.fill_bid_n, r.fill_ask_n), (0, 1));
    assert_eq!(
        (
            a.rules.non_resting,
            a.rules.malformed,
            a.rules.missing_trade_id_rows,
            a.rules.duplicate_trade_rows
        ),
        (1, 2, 1, 2)
    );
}
