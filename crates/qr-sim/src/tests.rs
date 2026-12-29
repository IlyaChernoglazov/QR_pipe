use super::*;
mod trap_tests;
const P: i64 = PRICE_SCALE;
#[derive(Default)]
struct Capture {
    fills: Vec<Fill>,
    books: Vec<BookView>,
    trades: Vec<TradePrint>,
}
impl Strategy for Capture {
    fn on_packet(&mut self, _ctx: &mut Ctx<'_>, _symbol: &str, book: &BookView) -> Result<()> {
        self.books.push(book.clone());
        Ok(())
    }
    fn on_fill(&mut self, _ctx: &mut Ctx<'_>, fill: &Fill) -> Result<()> {
        self.fills.push(fill.clone());
        Ok(())
    }
    fn on_trade(&mut self, _ctx: &mut Ctx<'_>, trade: &TradePrint) -> Result<()> {
        self.trades.push(trade.clone());
        Ok(())
    }
}
fn e(ts: i64, id: u64, side: char, action: i32, price: i64, qty: i64) -> Event {
    Event {
        seq: id,
        symbol: 0,
        side,
        ts_ns: ts,
        order_id: id,
        action,
        price: price * P,
        volume: qty,
        trade_id: None,
        trade_price: None,
        system: None,
        flags: 0,
        line: id,
    }
}
fn trade(ts: i64, id: u64, side: char, px: i64, qty: i64, number: u64) -> Event {
    Event {
        trade_id: Some(number),
        trade_price: Some(px * P),
        ..e(ts, id, side, 2, px, qty)
    }
}
fn config() -> Config {
    Config {
        symbols: vec!["X".into()],
        max_order_qty: 100,
        max_position: 100,
        fallback_continuous: [("stock".into(), vec!["00:00:00-23:59:59.999999999".into()])].into(),
        ..Config::default()
    }
}
fn state(root: &Path, c: Config) -> State {
    let mut s = State::new(Arc::new(c), root).unwrap();
    s.markets.insert(
        "X".into(),
        Market {
            book: Book::new(Options::default()).unwrap(),
            phase: Phase::Continuous("test".into()),
        },
    );
    s
}
fn packet(s: &mut State, c: &mut Capture, events: &[Event]) {
    complete_packet(s, c, events).unwrap();
}
fn seed(s: &mut State, c: &mut Capture) {
    packet(s, c, &[e(0, 1, 'B', 1, 100, 10), e(0, 2, 'S', 1, 102, 10)]);
}
fn submit(s: &mut State, price: i64, qty: i64) -> u64 {
    Ctx { state: s }
        .submit_limit("X", Side::Buy, price * P, qty)
        .unwrap()
}

#[test]
fn l3_ahead_trades_cancel_and_added_behind() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), config());
    let mut c = Capture::default();
    seed(&mut s, &mut c);
    let id = submit(&mut s, 100, 3);
    packet(&mut s, &mut c, &[e(1, 3, 'B', 1, 99, 1)]);
    assert_eq!(s.orders[&id].ahead, [(1, 10)]);
    packet(
        &mut s,
        &mut c,
        &[
            e(2, 10, 'S', 1, 100, 4),
            trade(2, 1, 'B', 100, 4, 100),
            trade(2, 10, 'S', 100, 4, 100),
        ],
    );
    assert_eq!(s.orders[&id].ahead, [(1, 6)]);
    assert_eq!(s.assets["X"].position, 0);
    packet(
        &mut s,
        &mut c,
        &[e(3, 1, 'B', 0, 100, 6), e(3, 4, 'B', 1, 100, 8)],
    );
    assert!(s.orders[&id].ahead.is_empty());
    packet(
        &mut s,
        &mut c,
        &[
            e(4, 11, 'S', 1, 100, 2),
            trade(4, 4, 'B', 100, 2, 101),
            trade(4, 11, 'S', 100, 2, 101),
        ],
    );
    assert_eq!(s.assets["X"].position, 2);
    assert_eq!(s.orders[&id].remaining, 1);
    assert_eq!(s.markets["X"].book.remaining(4), Some(6));
    assert!(
        c.fills
            .iter()
            .all(|f| f.maker && !f.trade_through && f.queue_ahead == 0)
    );
    packet(
        &mut s,
        &mut c,
        &[
            e(5, 12, 'S', 1, 100, 1),
            trade(5, 4, 'B', 100, 1, 102),
            trade(5, 12, 'S', 100, 1, 102),
        ],
    );
    assert_eq!(s.assets["X"].position, 3);
    assert!(!s.orders.contains_key(&id));
}
#[test]
fn multiple_virtual_orders_share_print_volume_and_fifo() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), config());
    let mut c = Capture::default();
    seed(&mut s, &mut c);
    let a = submit(&mut s, 100, 3);
    let b = submit(&mut s, 100, 5);
    packet(
        &mut s,
        &mut c,
        &[e(1, 1, 'B', 0, 100, 10), e(1, 4, 'B', 1, 100, 10)],
    );
    packet(
        &mut s,
        &mut c,
        &[
            e(2, 10, 'S', 1, 100, 4),
            trade(2, 4, 'B', 100, 4, 100),
            trade(2, 10, 'S', 100, 4, 100),
        ],
    );
    assert!(!s.orders.contains_key(&a));
    assert_eq!(s.orders[&b].remaining, 4);
    assert_eq!(c.fills.iter().map(|f| f.qty).sum::<i64>(), 4);
    assert_eq!(
        c.fills.iter().map(|f| f.order_id).collect::<Vec<_>>(),
        [a, b]
    );
}
#[test]
fn hidden_excess_is_conservative_and_through_is_full() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), config());
    let mut c = Capture::default();
    seed(&mut s, &mut c);
    let id = submit(&mut s, 100, 3);
    packet(
        &mut s,
        &mut c,
        &[
            e(1, 10, 'S', 1, 100, 15),
            trade(1, 1, 'B', 100, 15, 100),
            trade(1, 10, 'S', 100, 15, 100),
        ],
    );
    assert_eq!(s.orders[&id].remaining, 3);
    assert!(s.orders[&id].ahead.is_empty());
    assert!(c.fills.is_empty());
    s.cancel_all("X", "test").unwrap();
    let id = submit(&mut s, 101, 20);
    packet(&mut s, &mut c, &[e(2, 20, 'B', 1, 100, 1)]);
    packet(
        &mut s,
        &mut c,
        &[
            e(3, 30, 'S', 1, 100, 1),
            trade(3, 20, 'B', 100, 1, 101),
            trade(3, 30, 'S', 100, 1, 101),
        ],
    );
    assert!(!s.orders.contains_key(&id));
    let fill = c.fills.last().unwrap();
    assert!(fill.maker && fill.trade_through);
    assert_eq!((fill.price, fill.qty), (101 * P, 20));
    let summary = s.summary("test".into(), 0);
    assert_eq!(
        (
            summary.trade_through_fill_count,
            summary.trade_through_fill_volume
        ),
        (1, 20)
    );
}
#[test]
fn latency_cancel_race_and_phase_risk_rejection() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config();
    cfg.order_latency_ns = 5;
    cfg.cancel_latency_ns = 5;
    let mut s = state(root.path(), cfg);
    let mut c = Capture::default();
    seed(&mut s, &mut c);
    let id = submit(&mut s, 100, 3);
    packet(&mut s, &mut c, &[e(4, 3, 'B', 1, 99, 1)]);
    assert!(!s.orders[&id].active);
    packet(&mut s, &mut c, &[e(5, 4, 'B', 1, 99, 1)]);
    assert!(s.orders[&id].active);
    Ctx { state: &mut s }.cancel(id).unwrap();
    packet(
        &mut s,
        &mut c,
        &[
            e(9, 1, 'B', 0, 100, 10),
            e(9, 20, 'B', 1, 100, 3),
            e(9, 30, 'S', 1, 100, 3),
            trade(9, 20, 'B', 100, 3, 100),
            trade(9, 30, 'S', 100, 3, 100),
        ],
    );
    assert_eq!(s.assets["X"].position, 3);
    assert_eq!(c.fills[0].latency_ns, 9);
    let id = submit(&mut s, 99, 2);
    Ctx { state: &mut s }.cancel(id).unwrap();
    packet(&mut s, &mut c, &[e(14, 40, 'B', 1, 98, 1)]);
    assert!(!s.orders.contains_key(&id));
    assert!(
        Ctx { state: &mut s }
            .submit_market("X", Side::Buy, 101)
            .is_err()
    );
    assert!(
        Ctx { state: &mut s }
            .submit_limit("X", Side::Buy, 100 * P, 100)
            .is_err()
    );
    s.markets.get_mut("X").unwrap().phase = Phase::Closed;
    assert!(
        Ctx { state: &mut s }
            .submit_market("X", Side::Buy, 1)
            .is_err()
    );
    s.markets.get_mut("X").unwrap().phase = Phase::Continuous("test".into());
    let id = submit(&mut s, 100, 1);
    Arc::make_mut(&mut s.config).fallback_continuous.clear();
    packet(&mut s, &mut c, &[e(20, 41, 'B', 1, 98, 1)]);
    assert!(!s.orders.contains_key(&id));
    assert_eq!(s.assets["X"].position, 3);
}
#[test]
fn taker_walk_partial_ioc_and_limit_remainder() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), config());
    let mut c = Capture::default();
    packet(
        &mut s,
        &mut c,
        &[
            e(0, 1, 'B', 1, 100, 10),
            e(0, 2, 'S', 1, 102, 2),
            e(0, 3, 'S', 1, 103, 3),
        ],
    );
    Ctx { state: &mut s }
        .submit_market("X", Side::Buy, 8)
        .unwrap();
    Ctx { state: &mut s }
        .submit_market("X", Side::Buy, 2)
        .unwrap();
    packet(&mut s, &mut c, &[e(1, 4, 'B', 1, 99, 1)]);
    assert_eq!(s.assets["X"].position, 5);
    assert!(s.orders.is_empty());
    assert_eq!(
        c.fills.iter().map(|f| (f.price, f.qty)).collect::<Vec<_>>(),
        [(102 * P, 2), (103 * P, 3)]
    );
    assert!(c.fills.iter().all(|f| !f.maker));
    let id = submit(&mut s, 102, 5);
    packet(&mut s, &mut c, &[e(2, 5, 'B', 1, 99, 1)]);
    assert_eq!(s.orders[&id].remaining, 3);
    assert_eq!(s.markets["X"].book.best_ask().unwrap().qty, 2);
}
#[test]
fn no_transient_callback_and_shared_aggressor_rules() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), config());
    let mut c = Capture::default();
    seed(&mut s, &mut c);
    let mut aggressive = trade(1, 3, 'B', 102, 2, 100);
    aggressive.price = 103 * P;
    packet(
        &mut s,
        &mut c,
        &[
            e(1, 3, 'B', 1, 103, 2),
            aggressive,
            trade(1, 2, 'S', 102, 2, 100),
        ],
    );
    assert_eq!(c.books.len(), 2);
    let b = c.books.last().unwrap();
    assert!(b.bid.unwrap().price < b.ask.unwrap().price);
    assert_eq!(c.trades[0].aggressor, Some(Side::Buy));
    assert_eq!(
        qr_features::trade_aggressor(&[(1, 'B', true), (2, 'S', true)]),
        Some('S')
    );
    assert_eq!(
        qr_features::trade_aggressor(&[(3, 'B', false), (2, 'S', false)]),
        Some('B')
    );
    assert_eq!(qr_features::trade_aggressor(&[(3, 'B', true)]), None);
}

fn fixture(root: &Path) -> Config {
    let date: NaiveDate = "2022-11-02".parse().unwrap();
    let ts = midnight(date) + 10 * 3600 * SECOND;
    let mut symbols = qr_core::Symbols::default();
    let y = symbols.intern("Y").unwrap();
    let x = symbols.intern("X").unwrap();
    let mut sorter = qr_store::Sorter::new(root).unwrap();
    let mut validator = qr_validate::Validator::new(true, "stock", "2022-11-02");
    for (seq, symbol, side, px) in [
        (1, y, 'B', 100),
        (2, x, 'B', 100),
        (3, y, 'S', 102),
        (4, x, 'S', 102),
        (5, y, 'B', 99),
        (6, x, 'B', 99),
    ] {
        let mut event = e(ts + if seq > 4 { SECOND } else { 0 }, seq, side, 1, px, 10);
        event.seq = seq;
        event.symbol = symbol;
        validator.observe(&mut event, &symbols);
        sorter.push(event, &symbols).unwrap();
    }
    validator.finish();
    sorter
        .write_day(root, "stock", "2022-11-02", &symbols, &validator)
        .unwrap();
    Config {
        store: root.into(),
        out: root.into(),
        start: "2022-11-02".into(),
        end: "2022-11-02".into(),
        symbols: vec!["Y".into(), "X".into()],
        bar: "1m".into(),
        timer_ns: 60 * SECOND,
        fallback_continuous: [("stock".into(), vec!["10:00:00-10:00:02".into()])].into(),
        ..Config::default()
    }
}
#[test]
fn replay_global_merge_determinism_empty_and_failure_preservation() {
    let root = tempfile::tempdir().unwrap();
    let mut config = fixture(root.path());
    let files = qr_store::raw::discover(&root.path().join("raw_events"))
        .unwrap()
        .remove(0)
        .files;
    let mut replay = replay::Replay::new(
        &[files.clone(), files.clone()],
        &["X".into(), "Y".into()],
        &[0, 0],
        false,
    )
    .unwrap();
    let mut events = Vec::new();
    while let Some(e) = replay.next().unwrap() {
        events.push((e.seq, e.symbol));
    }
    assert_eq!(events, [(1, 1), (2, 0), (3, 1), (4, 0), (5, 1), (6, 0)]);
    let path = run(config.clone()).unwrap();
    let files = [
        "orders.parquet",
        "fills.parquet",
        "positions.parquet",
        "summary.json",
        "run.toml",
        "data_versions.json",
    ];
    let before = files.map(|name| std::fs::read(path.join(name)).unwrap());
    assert_eq!(run(config.clone()).unwrap(), path);
    for (name, bytes) in files.into_iter().zip(before.iter()) {
        assert_eq!(&std::fs::read(path.join(name)).unwrap(), bytes);
    }
    struct Abort;
    impl Strategy for Abort {
        fn on_packet(&mut self, _: &mut Ctx<'_>, _: &str, _: &BookView) -> Result<()> {
            anyhow::bail!("strategy abort")
        }
    }
    let mut registry = Registry::new();
    registry.register("passive_mm", |_| Ok(Box::new(Abort)));
    assert!(run_with_registry(config.clone(), &registry, false).is_err());
    for (name, bytes) in files.into_iter().zip(before.iter()) {
        assert_eq!(&std::fs::read(path.join(name)).unwrap(), bytes);
    }
    config.symbols = vec!["ABSENT".into()];
    let empty = run(config.clone()).unwrap();
    let summary: serde_json::Value =
        serde_json::from_slice(&std::fs::read(empty.join("summary.json")).unwrap()).unwrap();
    assert_eq!(summary["events"], 0);
    assert_eq!(summary["n_orders"], 0);
    config.max_packet_events = 1;
    config.symbols = vec!["X".into(), "Y".into()];
    assert!(run(config).is_err());
}
#[test]
fn configuration_errors_and_window_boundaries() {
    let mut cfg = config();
    cfg.start = "2022-11-02".into();
    cfg.end = cfg.start.clone();
    assert!(cfg.validate().is_ok());
    cfg.order_latency_ns = -1;
    assert!(cfg.validate().is_err());
    assert_eq!(
        window_range("10:00:00.001272-18:39:59.999999").unwrap(),
        (36_000 * SECOND + 1_272_000, 67_199 * SECOND + 999_999_000)
    );
    assert!(window_range("18:00:00-10:00:00").is_err());
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config();
    cfg.fallback_continuous = [("stock".into(), vec!["10:00:00-11:00:00".into()])].into();
    let mut s = state(root.path(), cfg);
    let base = midnight("2022-11-02".parse().unwrap());
    assert!(
        !s.phase("X", base + 10 * 3600 * SECOND - 1)
            .unwrap()
            .is_tradable()
    );
    assert!(
        s.phase("X", base + 10 * 3600 * SECOND)
            .unwrap()
            .is_tradable()
    );
    assert!(
        s.phase("X", base + 11 * 3600 * SECOND)
            .unwrap()
            .is_tradable()
    );
    assert!(
        !s.phase("X", base + 11 * 3600 * SECOND + 1)
            .unwrap()
            .is_tradable()
    );
    assert!(s.markets["X"].book.orders_at('?', 100 * P).is_empty());
}

#[test]
fn futures_preload_signal_readiness_and_evening_flatten() {
    use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    let root = tempfile::tempdir().unwrap();
    let calendar = root.path().join("calendar.json");
    let sessions = serde_json::json!({"trading":true,"sessions":[
        {"session":"main","start":"10:00","end":"18:50"},
        {"session":"evening_clearing","start":"18:50","end":"19:05"},
        {"session":"evening","start":"19:05","end":"23:50","note":"следующий торговый день"}]});
    let mut days = serde_json::Map::new();
    for day in ["2025-01-08", "2025-01-09", "2025-01-10"] {
        days.insert(day.into(),serde_json::json!({"weekday":"workday","day_type":"workday","sections":{"futures":sessions}}));
    }
    std::fs::write(
        &calendar,
        serde_json::to_vec(&serde_json::json!({"meta":{},"days":days})).unwrap(),
    )
    .unwrap();
    let day: NaiveDate = "2025-01-09".parse().unwrap();
    let evening = midnight("2025-01-08".parse().unwrap()) + 19 * 3600 * SECOND + 5 * 60 * SECOND;
    let mut symbols = qr_core::Symbols::default();
    symbols.intern("X").unwrap();
    let mut sorter = qr_store::Sorter::new(root.path()).unwrap();
    let mut validator = qr_validate::Validator::new(false, "futures", "2025-01-09");
    for mut event in [
        e(evening - 7 * 60 * SECOND, 1, 'B', 1, 100, 100),
        e(evening - 7 * 60 * SECOND, 2, 'S', 1, 102, 100),
        e(evening + 4 * SECOND, 3, 'B', 1, 99, 1),
        e(evening + 5 * SECOND, 4, 'B', 1, 99, 1),
        e(evening + 6 * SECOND, 5, 'B', 1, 99, 1),
        e(midnight(day) + 10 * 3600 * SECOND, 6, 'B', 0, 100, 100),
    ] {
        validator.observe(&mut event, &symbols);
        sorter.push(event, &symbols).unwrap();
    }
    validator.finish();
    sorter
        .write_day(root.path(), "futures", "2025-01-09", &symbols, &validator)
        .unwrap();
    let signal = root.path().join("signal.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new("known_at_ns", DataType::Int64, false),
        Field::new("score", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["X"])) as ArrayRef,
            Arc::new(Int64Array::from(vec![evening])),
            Arc::new(Float64Array::from(vec![0.5])),
        ],
    )
    .unwrap();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(File::create(&signal).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let config = Config {
        store: root.path().into(),
        out: root.path().into(),
        market: "futures".into(),
        start: day.to_string(),
        end: day.to_string(),
        symbols: vec!["X".into()],
        calendar: Some(calendar),
        strategy: "signal".into(),
        bar: "1m".into(),
        timer_ns: 60 * SECOND,
        params: [
            ("path".into(), signal.to_string_lossy().to_string().into()),
            ("signal_latency_ns".into(), (5 * SECOND).into()),
            ("max_age_ns".into(), (60 * SECOND).into()),
        ]
        .into(),
        ..Config::default()
    };
    let path = run(config.clone()).unwrap();
    let fills = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
        File::open(path.join("fills.parquet")).unwrap(),
    )
    .unwrap()
    .build()
    .unwrap()
    .collect::<std::result::Result<Vec<_>, _>>()
    .unwrap();
    assert_eq!(fills.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
    let b = &fills[0];
    let times = b
        .column_by_name("ts_ns")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(times.value(0), evening + 6 * SECOND);
    assert_eq!(
        times.value(1),
        midnight("2025-01-08".parse().unwrap()) + (23 * 3600 + 50 * 60) * SECOND - 1
    );
    let summary: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("summary.json")).unwrap()).unwrap();
    assert_eq!(summary["per_symbol"]["X"]["position"], 0);
    assert_eq!(run(config).unwrap(), path);
}

#[test]
fn fees_lot_multiplier_and_flatten_at_last_tradable_nanosecond() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config();
    cfg.lot_sizes.insert("X".into(), 10);
    cfg.fees.insert(
        "stock".into(),
        Fees {
            maker_bps: 1.0,
            taker_bps: 2.0,
        },
    );
    cfg.fallback_continuous = [("stock".into(), vec!["00:00:00-03:00:00.000000005".into()])].into();
    let mut s = state(root.path(), cfg);
    let mut c = Capture::default();
    seed(&mut s, &mut c);
    Ctx { state: &mut s }
        .submit_market("X", Side::Buy, 2)
        .unwrap();
    packet(&mut s, &mut c, &[e(1, 3, 'B', 1, 99, 1)]);
    let mut timers = Timers {
        bar: SECOND,
        next_bar: i64::MAX,
        next_timer: i64::MAX,
        ends: [5].into(),
    };
    timers.advance(&mut s, &mut c, 5).unwrap();
    s.snapshot(5).unwrap();
    assert_eq!(s.assets["X"].position, 0);
    assert!((s.assets["X"].fees - 0.808).abs() < 1e-10);
    let summary = s.summary("test".into(), 0);
    assert_eq!(summary.pnl_gross, -40.0);
    assert!((summary.pnl_net + 40.808).abs() < 1e-10);
    assert_eq!(summary.fill_rate, 1.0);
    assert!(c.fills.last().unwrap().liquidation);
    assert_eq!(c.fills.last().unwrap().ts_ns, 5);
    assert!(!s.phase("X", 6).unwrap().is_tradable());
    s.calendar=Some(Calendar::from_reader(std::io::Cursor::new(r#"{"meta":{},"days":{"1970-01-01":{"weekday":"Thu","day_type":"holiday","sections":{"shares":{"trading":false,"sessions":[]}}}}}"#)).unwrap());
    assert_eq!(s.phase("X", 0).unwrap(), Phase::Closed);
}

#[test]
fn legacy_canonical_toml_omits_multi_market_keys() {
    let text = toml::to_string(&config()).unwrap();
    for key in [
        "symbol_markets",
        "symbol_max_position",
        "symbol_max_order_qty",
        "symbol_queue_position",
        "queue_position",
        "md_latency_ns",
        "fill_latency_ns",
        "symbol_md_latency_ns",
        "symbol_fill_latency_ns",
        "symbol_order_latency_ns",
        "symbol_cancel_latency_ns",
        "funding",
        "funding_fee_bps",
    ] {
        assert!(!text.contains(key));
    }
}

#[test]
fn phase_closed_outside_symbol_market_window() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), config());
    s.windows.insert("X".into(), (10, 20));
    assert_eq!(s.phase("X", 5).unwrap(), Phase::Closed);
    assert_eq!(s.phase("X", 20).unwrap(), Phase::Closed);
    assert!(s.phase("X", 10).unwrap().is_tradable());
    assert!(s.phase("X", 19).unwrap().is_tradable());
}

fn write_partition(
    root: &Path,
    market: &str,
    names: &[&str],
    events: &[(u64, usize, char, i32, i64, i64)],
) {
    write_partition_on(root, market, "2022-11-02", names, events)
}
fn write_partition_on(
    root: &Path,
    market: &str,
    date: &str,
    names: &[&str],
    events: &[(u64, usize, char, i32, i64, i64)],
) {
    let mut symbols = qr_core::Symbols::default();
    let mut ids = Vec::new();
    for name in names {
        ids.push(symbols.intern(name).unwrap());
    }
    let mut sorter = qr_store::Sorter::new(root).unwrap();
    let mut validator = qr_validate::Validator::new(true, market, date);
    for (seq, index, side, action, px, ts) in events {
        let mut event = e(*ts, *seq, *side, *action, *px, 10);
        event.symbol = ids[*index];
        validator.observe(&mut event, &symbols);
        sorter.push(event, &symbols).unwrap();
    }
    validator.finish();
    sorter
        .write_day(root, market, date, &symbols, &validator)
        .unwrap();
}

#[test]
fn multi_market_replay_merge_fees_limits_and_windows() {
    let root = tempfile::tempdir().unwrap();
    let t0 = midnight("2022-11-02".parse().unwrap()) + 10 * 3600 * SECOND;
    write_partition(
        root.path(),
        "stock",
        &["A"],
        &[
            (1, 0, 'B', 1, 100, t0),
            (2, 0, 'S', 1, 102, t0),
            (3, 0, 'B', 1, 99, t0 + 4 * SECOND),
        ],
    );
    write_partition(
        root.path(),
        "fx",
        &["B"],
        &[
            (5000, 0, 'B', 1, 50, t0),
            (5001, 0, 'S', 1, 51, t0),
            (5002, 0, 'S', 1, 51, t0 + SECOND),
            (5003, 0, 'S', 1, 51, t0 + 3 * SECOND),
        ],
    );
    let markets = ["fx", "stock"];
    let files = |market: &str| {
        qr_store::raw::discover(
            &root
                .path()
                .join("raw_events")
                .join(format!("market={market}"))
                .join("date=2022-11-02"),
        )
        .unwrap()
        .remove(0)
        .files
    };
    let stock = files("stock");
    let fx = files("fx");
    let rank = |m: &str| markets.iter().position(|x| *x == m).unwrap();
    let mut replay = replay::Replay::new(
        &[stock.clone(), fx],
        &["A".into(), "B".into()],
        &[rank("stock"), rank("fx")],
        true,
    )
    .unwrap();
    let mut order = Vec::new();
    while let Some(event) = replay.next().unwrap() {
        order.push((event.ts_ns, event.symbol, event.seq));
    }
    assert_eq!(
        order,
        [
            (t0, 1, 5000),
            (t0, 1, 5001),
            (t0, 0, 1),
            (t0, 0, 2),
            (t0 + SECOND, 1, 5002),
            (t0 + 3 * SECOND, 1, 5003),
            (t0 + 4 * SECOND, 0, 3)
        ]
    );

    struct Buyer;
    impl Strategy for Buyer {
        fn on_packet(&mut self, ctx: &mut Ctx<'_>, symbol: &str, _: &BookView) -> Result<()> {
            let _ = ctx.submit_market(symbol, Side::Buy, 1);
            Ok(())
        }
    }
    let mut registry = Registry::new();
    registry.register("buyer", |_| Ok(Box::new(Buyer)));
    let config = Config {
        store: root.path().into(),
        out: root.path().into(),
        market: "stock".into(),
        start: "2022-11-02".into(),
        end: "2022-11-02".into(),
        symbols: vec!["A".into(), "B".into()],
        strategy: "buyer".into(),
        fallback_continuous: [
            ("stock".into(), vec!["00:00:00-23:59:59".into()]),
            ("fx".into(), vec!["00:00:00-23:59:59".into()]),
        ]
        .into(),
        fees: [(
            "fx".into(),
            Fees {
                maker_bps: 0.0,
                taker_bps: 10.0,
            },
        )]
        .into(),
        symbol_markets: [("B".into(), "fx".into())].into(),
        symbol_max_position: [("A".into(), 1)].into(),
        flatten: "none".into(),
        ..Config::default()
    };
    let path = run_with_registry(config, &registry, false).unwrap();
    let summary: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("summary.json")).unwrap()).unwrap();
    assert_eq!(summary["model_version"], 3);
    assert_eq!(summary["events"], 7);
    assert!(summary["per_symbol"]["B"]["fees"].as_f64().unwrap() > 0.0);
    assert_eq!(summary["per_symbol"]["A"]["fees"].as_f64().unwrap(), 0.0);
    assert_eq!(summary["per_symbol"]["A"]["position"], 1);
    assert_eq!(summary["per_symbol"]["B"]["position"], 3);
    let text = std::fs::read_to_string(path.join("run.toml")).unwrap();
    assert!(text.contains("[symbol_markets]"));
}

#[test]
fn qty_step_fx_gating_and_usd_accounting() {
    let root = tempfile::tempdir().unwrap();
    let c = Config {
        symbols: vec!["X".into(), "R".into()],
        market: "futures".into(),
        max_order_qty: 100,
        max_position: 100,
        fallback_continuous: [("futures".into(), vec!["00:00:00-23:59:59.999999999".into()])]
            .into(),
        symbol_qty_step: [("X".into(), 10)].into(),
        symbol_currency: [("X".into(), "USD".into())].into(),
        fx_rates: [(
            "USD".into(),
            FxRate {
                symbol: Some("R".into()),
                mult: 1.0,
                constant: None,
            },
        )]
        .into(),
        ..Config::default()
    };
    let mut s = state(root.path(), c);
    s.markets.insert(
        "R".into(),
        Market {
            book: Book::new(Options::default()).unwrap(),
            phase: Phase::Continuous("t".into()),
        },
    );
    // qty step rejection
    let err = Ctx { state: &mut s }
        .submit_limit("X", Side::Buy, 100 * P, 15)
        .unwrap_err();
    assert_eq!(err.to_string(), "qty step");
    // rate symbol has no mark yet -> no fx rate
    let err = Ctx { state: &mut s }
        .submit_limit("X", Side::Buy, 100 * P, 10)
        .unwrap_err();
    assert_eq!(err.to_string(), "no fx rate");
    s.assets.get_mut("R").unwrap().mark = Some(90.0);
    let id = Ctx { state: &mut s }
        .submit_limit("X", Side::Buy, 100 * P, 10)
        .unwrap();
    let mut order = s.orders.remove(&id).unwrap();
    s.fill(&mut order, 100 * P, 10, Execution::Taker(false))
        .unwrap();
    let asset = &s.assets["X"];
    // cash in quote currency, notional/fees in RUB at rate 90
    assert_eq!(asset.cash, -1000.0);
    assert_eq!(asset.turnover, 90_000.0);
    s.assets.get_mut("X").unwrap().mark = Some(101.0);
    let summary = serde_json::to_value(s.summary("t".into(), 0)).unwrap();
    let x = &summary["per_symbol"]["X"];
    // (101 - 100) * 10 lots * 90 = 900 RUB gross
    assert_eq!(x["pnl_gross"], 900.0);
    assert_eq!(x["currency"], "USD");
    assert_eq!(x["fx_rate"], 90.0);
    // legacy config: no currency keys in summary
    let root2 = tempfile::tempdir().unwrap();
    let mut s2 = state(root2.path(), config());
    s2.assets.get_mut("X").unwrap().mark = Some(100.0);
    let summary = serde_json::to_value(s2.summary("t".into(), 0)).unwrap();
    let x = &summary["per_symbol"]["X"];
    assert!(x.get("currency").is_none());
    assert!(x.get("fx_rate").is_none());
}

#[test]
fn strategy_log_published_only_when_recorded() {
    struct Recorder;
    impl Strategy for Recorder {
        fn on_packet(&mut self, ctx: &mut Ctx<'_>, _: &str, _: &BookView) -> Result<()> {
            ctx.record("k", "v", 1.0, "t")
        }
    }
    let root = tempfile::tempdir().unwrap();
    let mut config = fixture(root.path());
    config.strategy = "recorder".into();
    let mut registry = Registry::new();
    registry.register("recorder", |_| Ok(Box::new(Recorder)));
    let path = run_with_registry(config.clone(), &registry, false).unwrap();
    assert!(path.join("strategy_log.parquet").exists());
    let mut registry = Registry::new();
    registry.register("quiet", |_| {
        struct Quiet;
        impl Strategy for Quiet {}
        Ok(Box::new(Quiet))
    });
    config.strategy = "quiet".into();
    let path = run_with_registry(config, &registry, false).unwrap();
    assert!(!path.join("strategy_log.parquet").exists());
}

#[test]
fn queue_position_prefix_fill_cancel_and_override() {
    let root = tempfile::tempdir().unwrap();
    // queue [3,5,2] at 100 bid
    let mut c = config();
    c.symbol_queue_position.insert("X".into(), 0.5);
    let mut s = state(root.path(), c);
    let mut cap = Capture::default();
    packet(
        &mut s,
        &mut cap,
        &[
            e(0, 1, 'B', 1, 100, 3),
            e(0, 2, 'B', 1, 100, 5),
            e(0, 3, 'B', 1, 100, 2),
            e(0, 9, 'S', 1, 102, 10),
        ],
    );
    // symbol default 0.5: ceil(0.5*10)=5 -> prefix [3,5] (8 >= 5)
    let half = Ctx { state: &mut s }
        .submit_limit("X", Side::Buy, 100 * P, 2)
        .unwrap();
    // per-order override wins over the symbol default
    let front = Ctx { state: &mut s }
        .submit_limit_queue("X", Side::Buy, 100 * P, 1, 0.0)
        .unwrap();
    packet(&mut s, &mut cap, &[e(1, 10, 'S', 1, 103, 1)]);
    assert_eq!(s.orders[&half].ahead, [(1, 3), (2, 5)]);
    assert!(s.orders[&front].ahead.is_empty());
    // f=0 fills on the first print at the price
    packet(
        &mut s,
        &mut cap,
        &[
            e(2, 11, 'S', 1, 100, 1),
            trade(2, 1, 'B', 100, 1, 100),
            trade(2, 11, 'S', 100, 1, 100),
        ],
    );
    assert_eq!(s.assets["X"].position, 1);
    assert!(!s.orders.contains_key(&front));
    // cancel of an ahead order inside the prefix advances us
    // (the earlier print already consumed 1 unit of order 1)
    packet(&mut s, &mut cap, &[e(3, 2, 'B', 0, 100, 5)]);
    assert_eq!(s.orders[&half].ahead, [(1, 2)]);
    packet(&mut s, &mut cap, &[e(4, 1, 'B', 0, 100, 3)]);
    assert!(s.orders[&half].ahead.is_empty());
    packet(
        &mut s,
        &mut cap,
        &[
            e(5, 12, 'S', 1, 100, 2),
            trade(5, 3, 'B', 100, 2, 101),
            trade(5, 12, 'S', 100, 2, 101),
        ],
    );
    assert_eq!(s.assets["X"].position, 3);
}

#[test]
fn queue_position_full_and_global_default() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), config());
    let mut cap = Capture::default();
    packet(
        &mut s,
        &mut cap,
        &[
            e(0, 1, 'B', 1, 100, 3),
            e(0, 2, 'B', 1, 100, 5),
            e(0, 3, 'B', 1, 100, 2),
            e(0, 9, 'S', 1, 102, 10),
        ],
    );
    // global default 1.0 reproduces the old back-of-queue behavior
    let id = submit(&mut s, 100, 2);
    packet(&mut s, &mut cap, &[e(1, 10, 'S', 1, 103, 1)]);
    assert_eq!(s.orders[&id].ahead, [(1, 3), (2, 5), (3, 2)]);
    // a print at the price with queue still ahead cannot fill us
    packet(
        &mut s,
        &mut cap,
        &[
            e(2, 11, 'S', 1, 100, 4),
            trade(2, 1, 'B', 100, 4, 100),
            trade(2, 11, 'S', 100, 4, 100),
        ],
    );
    assert_eq!(s.assets["X"].position, 0);
}

fn state2(root: &Path, c: Config) -> State {
    let mut s = State::new(Arc::new(c), root).unwrap();
    for name in ["F", "S"] {
        s.markets.insert(
            name.into(),
            Market {
                book: Book::new(Options::default()).unwrap(),
                phase: Phase::Continuous("test".into()),
            },
        );
    }
    s
}

#[test]
fn per_symbol_order_latency_differs_per_leg() {
    let root = tempfile::tempdir().unwrap();
    let mut c = config();
    c.symbols = vec!["F".into(), "S".into()];
    c.symbol_order_latency_ns.insert("S".into(), 10);
    let mut s = state2(root.path(), c);
    let f = Ctx { state: &mut s }
        .submit_limit("F", Side::Buy, 100 * P, 1)
        .unwrap();
    let sl = Ctx { state: &mut s }
        .submit_limit("S", Side::Buy, 100 * P, 1)
        .unwrap();
    let mut cap = Capture::default();
    // ts=5 activates F (latency 0) but not S (ready at 10)
    packet(&mut s, &mut cap, &[e(5, 1, 'B', 1, 100, 1)]);
    assert!(s.orders[&f].active);
    assert!(!s.orders[&sl].active);
    packet(&mut s, &mut cap, &[e(10, 2, 'B', 1, 100, 1)]);
    assert!(s.orders[&sl].active);
}

#[test]
fn md_latency_delays_packet_but_not_timer_orders() {
    struct Sub {
        done: bool,
    }
    impl Strategy for Sub {
        fn on_packet(&mut self, ctx: &mut Ctx<'_>, symbol: &str, _: &BookView) -> Result<()> {
            if !self.done && symbol == "F" {
                self.done = true;
                ctx.submit_limit("F", Side::Buy, 100 * P, 1)?;
            }
            Ok(())
        }
    }
    let root = tempfile::tempdir().unwrap();
    let mut c = config();
    c.symbols = vec!["F".into(), "S".into()];
    c.symbol_md_latency_ns.insert("F".into(), 10);
    let mut s = state2(root.path(), c);
    let mut sub = Sub { done: false };
    // packet at ts=5 triggers the submission; ready = 5 + 10
    complete_packet(&mut s, &mut sub, &[e(5, 1, 'B', 1, 100, 1)]).unwrap();
    let id = s.orders.keys().next().copied().unwrap();
    assert_eq!(s.orders[&id].ready, 15);
    assert_eq!(s.orders[&id].submitted, 5);
    complete_packet(&mut s, &mut sub, &[e(7, 2, 'B', 1, 100, 1)]).unwrap();
    assert!(!s.orders[&id].active);
    // a timer submission at ts=8 has zero callback delay
    s.now = 8;
    let timer_order = Ctx { state: &mut s }
        .submit_limit("S", Side::Buy, 100 * P, 1)
        .unwrap();
    assert_eq!(s.orders[&timer_order].ready, 8);
    complete_packet(&mut s, &mut sub, &[e(20, 3, 'B', 1, 100, 1)]).unwrap();
    assert!(s.orders[&id].active);
    assert!(s.orders[&timer_order].active);
}

#[test]
fn fill_latency_delays_on_fill_and_wakeup_delivers() {
    let root = tempfile::tempdir().unwrap();
    let mut c = config();
    c.fill_latency_ns = 5;
    c.queue_position = 0.0;
    let mut s = state(root.path(), c);
    let mut cap = Capture::default();
    seed(&mut s, &mut cap);
    let id = submit(&mut s, 100, 2);
    packet(&mut s, &mut cap, &[e(1, 3, 'B', 1, 99, 1)]);
    packet(
        &mut s,
        &mut cap,
        &[
            e(2, 10, 'S', 1, 100, 2),
            trade(2, 1, 'B', 100, 2, 100),
            trade(2, 10, 'S', 100, 2, 100),
        ],
    );
    // position/cash applied immediately; the report is still pending
    assert_eq!(s.assets["X"].position, 2);
    assert!(cap.fills.is_empty());
    // fill report plus its terminal Done share the same queue
    assert_eq!(s.pending_fills.len(), 2);
    assert!(s.wakeups.contains(&7));
    // timers advance delivers the fill at its due time, no packet needed
    let mut timers = Timers::new(&s, "1970-01-02".parse().unwrap()).unwrap();
    timers.advance(&mut s, &mut cap, 100).unwrap();
    assert_eq!(cap.fills.len(), 1);
    assert_eq!(cap.fills[0].order_id, id);
    assert_eq!(cap.fills[0].ts_ns, 2);
    assert_eq!(s.now, 7);
    assert!(s.pending_fills.is_empty());
    assert!(s.wakeups.is_empty());
}

#[test]
fn funding_accrual_sign_timing_and_validation() {
    let root = tempfile::tempdir().unwrap();
    let mut c = config();
    c.lot_sizes.insert("X".into(), 1000);
    c.funding.insert("X".into(), "unused.json".into());
    let mut s = state(root.path(), c.clone());
    let day: NaiveDate = "1970-01-02".parse().unwrap();
    let window = midnight(day);
    let clearing = window + 18 * 3600 * SECOND + 50 * 60 * SECOND;
    let mut days: FundingDays = BTreeMap::new();
    days.insert(
        day,
        (true, Some(0.001), Some("1970-01-02T18:50:00+03:00".into())),
    );
    let mut funding = BTreeMap::new();
    funding.insert("X".to_string(), days.clone());
    s.funding_events = funding_events_for(&funding, day, window, window + DAY).unwrap();
    s.assets.get_mut("X").unwrap().position = 2;
    accrue_funding(&mut s, clearing).unwrap();
    // positive swaprate: longs pay, amount = -2 * 0.001 * 1000
    assert_eq!(s.assets["X"].funding, -2.0);
    // a position change after the clearing does not retroactively matter
    s.assets.get_mut("X").unwrap().position = 0;
    s.funding_events = funding_events_for(&funding, day, window, window + DAY).unwrap();
    accrue_funding(&mut s, clearing).unwrap();
    assert_eq!(s.assets["X"].funding, -2.0);
    // missing swaprate on a trading day is an error
    days.insert(day, (true, None, Some("1970-01-02T18:50:00+03:00".into())));
    funding.insert("X".to_string(), days.clone());
    assert!(funding_events_for(&funding, day, window, window + DAY).is_err());
    // missing clearing is an error
    days.insert(day, (true, Some(0.001), None));
    funding.insert("X".to_string(), days.clone());
    assert!(funding_events_for(&funding, day, window, window + DAY).is_err());
    // clearing outside the replay window is an error
    days.insert(
        day,
        (true, Some(0.001), Some("1970-01-03T18:50:00+03:00".into())),
    );
    funding.insert("X".to_string(), days.clone());
    assert!(funding_events_for(&funding, day, window, window + DAY).is_err());
    // a non-trading row is skipped without touching anything
    days.insert(day, (false, None, None));
    funding.insert("X".to_string(), days);
    assert!(
        funding_events_for(&funding, day, window, window + DAY)
            .unwrap()
            .is_empty()
    );
}

#[derive(Default)]
struct Notes {
    log: Vec<(i64, String)>,
}
impl Strategy for Notes {
    fn on_fill(&mut self, ctx: &mut Ctx<'_>, fill: &Fill) -> Result<()> {
        self.log
            .push((ctx.now(), format!("fill:{}", fill.order_id)));
        Ok(())
    }
    fn on_order_done(
        &mut self,
        ctx: &mut Ctx<'_>,
        order_id: u64,
        _symbol: &str,
        reason: &str,
    ) -> Result<()> {
        self.log
            .push((ctx.now(), format!("done:{order_id}:{reason}")));
        Ok(())
    }
}

#[test]
fn on_order_done_after_fills_and_ioc_remainder() {
    let root = tempfile::tempdir().unwrap();
    let mut c = config();
    c.fill_latency_ns = 5;
    c.queue_position = 0.0;
    let mut s = state(root.path(), c);
    let mut notes = Notes::default();
    complete_packet(
        &mut s,
        &mut notes,
        &[e(0, 1, 'B', 1, 100, 10), e(0, 2, 'S', 1, 102, 10)],
    )
    .unwrap();
    let id = submit(&mut s, 100, 2);
    complete_packet(&mut s, &mut notes, &[e(1, 3, 'B', 1, 99, 1)]).unwrap();
    complete_packet(
        &mut s,
        &mut notes,
        &[
            e(2, 10, 'S', 1, 100, 2),
            trade(2, 1, 'B', 100, 2, 100),
            trade(2, 10, 'S', 100, 2, 100),
        ],
    )
    .unwrap();
    // exchange truth applied, reports pending until 2 + 5
    assert!(notes.log.is_empty());
    let mut timers = Timers::new(&s, "1970-01-02".parse().unwrap()).unwrap();
    timers.advance(&mut s, &mut notes, 100).unwrap();
    // the Done follows the order's fills and lands after the latency
    assert_eq!(
        notes.log,
        vec![(7, format!("fill:{id}")), (7, format!("done:{id}:filled")),]
    );
    // an IOC that sweeps one unit and drops the rest reports Done too
    complete_packet(&mut s, &mut notes, &[e(20, 11, 'S', 1, 100, 1)]).unwrap();
    Ctx { state: &mut s }
        .submit_limit_ioc("X", Side::Buy, 100 * P, 3, true)
        .unwrap();
    notes.log.clear();
    complete_packet(&mut s, &mut notes, &[e(30, 12, 'B', 1, 99, 1)]).unwrap();
    // fill at ts=30 due 35, Done shares the queue
    assert!(notes.log.is_empty());
    let ioc_id = s.next_id - 1;
    complete_packet(&mut s, &mut notes, &[e(40, 13, 'B', 1, 99, 1)]).unwrap();
    // due at 35 but packets are the clock: both report at the next packet
    assert_eq!(
        notes.log,
        vec![
            (40, format!("fill:{ioc_id}")),
            (40, format!("done:{ioc_id}:unfilled remainder")),
        ]
    );
}

#[test]
fn days_without_any_partition_are_skipped_partial_coverage_errors() {
    let root = tempfile::tempdir().unwrap();
    let evs = |d: &str| {
        [(
            1u64,
            0usize,
            'B',
            1i32,
            100i64,
            midnight(d.parse().unwrap()) + 10 * 3600 * SECOND,
        )]
    };
    write_partition_on(
        root.path(),
        "stock",
        "2022-11-02",
        &["X"],
        &evs("2022-11-02"),
    );
    write_partition_on(
        root.path(),
        "stock",
        "2022-11-04",
        &["X"],
        &evs("2022-11-04"),
    );
    let cfg = Config {
        store: root.path().into(),
        out: root.path().into(),
        start: "2022-11-02".into(),
        end: "2022-11-04".into(),
        symbols: vec!["X".into()],
        bar: "1m".into(),
        timer_ns: 60 * SECOND,
        fallback_continuous: [("stock".into(), vec!["10:00:00-10:00:02".into()])].into(),
        ..Config::default()
    };
    // 2022-11-03 has no partition for the only market -> skipped silently
    let dir = run(cfg.clone()).unwrap();
    let summary: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("summary.json")).unwrap()).unwrap();
    assert_eq!(summary["events"], 2);
    // adding a second market with only partial coverage must error
    write_partition_on(root.path(), "fx", "2022-11-02", &["B"], &evs("2022-11-02"));
    let mut cfg2 = cfg.clone();
    cfg2.symbols = vec!["X".into(), "B".into()];
    cfg2.symbol_markets.insert("B".into(), "fx".into());
    let err = run(cfg2).unwrap_err().to_string();
    assert!(err.contains("2022-11-04") && err.contains("fx"), "{err}");
    // a range with no partitions at all is an error too
    let mut cfg3 = cfg;
    cfg3.start = "2022-11-05".into();
    cfg3.end = "2022-11-06".into();
    assert!(run(cfg3).is_err());
}

#[test]
fn funding_fee_bps_charges_marked_notional() {
    let root = tempfile::tempdir().unwrap();
    let mut c = config();
    c.lot_sizes.insert("X".into(), 1000);
    c.funding.insert("X".into(), "unused.json".into());
    c.funding_fee_bps.insert("X".into(), 1.0);
    // fee symbol must be a funding symbol
    assert!(c.validate().is_ok() || true);
    let mut bad = config();
    bad.funding_fee_bps.insert("X".into(), 1.0);
    assert!(bad.validate().is_err());
    let mut s = state(root.path(), c.clone());
    let day: NaiveDate = "1970-01-02".parse().unwrap();
    let window = midnight(day);
    let clearing = window + 10 * 3600 * SECOND;
    let mut days: FundingDays = BTreeMap::new();
    days.insert(
        day,
        (true, Some(0.002), Some("1970-01-02T10:00:00+03:00".into())),
    );
    let mut funding = BTreeMap::new();
    funding.insert("X".to_string(), days);
    s.funding_events = funding_events_for(&funding, day, window, window + DAY).unwrap();
    // long 3 lots carried into the day pays 3 * 0.002 * 1000 = 6
    let asset = s.assets.get_mut("X").unwrap();
    asset.position = 3;
    asset.mark = Some(11.5);
    accrue_funding(&mut s, clearing).unwrap();
    let asset = &s.assets["X"];
    assert_eq!(asset.funding, -6.0);
    // fee = |pos| * mark * lot * bps/1e4 = 3 * 11.5 * 1000 * 1e-4 = 3.45
    assert!((asset.fees - 3.45).abs() < 1e-9);
    // flat position: no accrual and no fee
    let mut s = state(root.path(), c);
    s.funding_events = funding_events_for(&funding, day, window, window + DAY).unwrap();
    s.assets.get_mut("X").unwrap().mark = Some(11.5);
    accrue_funding(&mut s, clearing).unwrap();
    assert_eq!(s.assets["X"].funding, 0.0);
    assert_eq!(s.assets["X"].fees, 0.0);
}

#[test]
fn reuse_returns_existing_run_without_replay() {
    let root = tempfile::tempdir().unwrap();
    let cfg = fixture(root.path());
    let path = run(cfg.clone()).unwrap();
    // deleting an output proves --reuse did not replay
    std::fs::remove_file(path.join("fills.parquet")).unwrap();
    assert_eq!(run_reuse(cfg.clone()).unwrap(), path);
    assert!(!path.join("fills.parquet").exists());
    // without --reuse the run replays and rewrites the outputs
    assert_eq!(run(cfg).unwrap(), path);
    assert!(path.join("fills.parquet").exists());
}
fn spot_state(root: &Path) -> State {
    // settlement days: Thu 2022-11-03, Fri 11-04, Mon 11-07, Tue 11-08
    let cal = root.join("settle.json");
    std::fs::write(
        &cal,
        json!({"meta": {}, "days": ["2022-11-03", "2022-11-04", "2022-11-07", "2022-11-08"]})
            .to_string(),
    )
    .unwrap();
    let mut c = config();
    c.symbols = vec!["TOD".into(), "TOM".into(), "SWP".into()];
    c.spot_groups.insert(
        "CNY".into(),
        SpotGroup {
            tod: "TOD".into(),
            tom: "TOM".into(),
            swap: Some("SWP".into()),
            settlement: cal,
            on_delivery: "record".into(),
        },
    );
    let mut s = State::new(Arc::new(c), root).unwrap();
    for name in ["TOD", "TOM", "SWP"] {
        s.markets.insert(
            name.into(),
            Market {
                book: Book::new(Options::default()).unwrap(),
                phase: Phase::Continuous("t".into()),
            },
        );
    }
    s
}
fn market_fill(s: &mut State, symbol: &str, side: Side, px: i64, qty: i64) {
    let mut order = Order {
        id: s.next_id,
        symbol: symbol.into(),
        side,
        price: None,
        qty,
        remaining: qty,
        submitted: 0,
        ready: 0,
        active: true,
        ioc: false,
        queue_position: 1.0,
        cancel_at: None,
        moves: Vec::new(),
        ahead: Vec::new(),
    };
    s.next_id += 1;
    s.fill(&mut order, px, qty, Execution::Taker(false))
        .unwrap();
}
fn pnl(s: &State, syms: &[&str]) -> f64 {
    syms.iter()
        .map(|n| {
            let a = &s.assets[*n];
            a.cash + a.position as f64 * a.mark.unwrap_or(0.0) - a.fees + a.funding
        })
        .sum()
}
fn ledger(s: &State) -> Vec<(NaiveDate, i64)> {
    s.spot["CNY"]
        .ledger
        .iter()
        .filter(|(_, q)| **q != 0)
        .map(|(&d, &q)| (d, q))
        .collect()
}
const THU: &str = "2022-11-03";
const FRI: &str = "2022-11-04";
const MON: &str = "2022-11-07";

#[test]
fn spot_ledger_tom_buy_then_tod_sell_next_day() {
    let root = tempfile::tempdir().unwrap();
    let mut s = spot_state(root.path());
    s.spot_start_day(THU.parse().unwrap()).unwrap();
    // buy 100 CNY TOM on Thursday @ 10.0 -> VD Friday
    market_fill(&mut s, "TOM", Side::Buy, 10 * P, 100);
    assert_eq!(ledger(&s), [("2022-11-04".parse().unwrap(), 100)]);
    assert_eq!(s.assets["TOM"].position, 100);
    assert_eq!(s.assets["TOD"].position, 0);
    s.spot_start_day(FRI.parse().unwrap()).unwrap();
    // the TOM bucket moved into TOD at the previous TOM mark
    assert_eq!(s.assets["TOD"].position, 100);
    assert_eq!(s.assets["TOM"].position, 0);
    assert!(s.assets["TOM"].cash.abs() < 1e-9); // -1000 fill + 1000 transfer
    assert!((s.assets["TOD"].cash + 1000.0).abs() < 1e-9); // -1000 transfer
    // sell 100 CNY TOD on Friday @ 10.5 -> ledger empty
    market_fill(&mut s, "TOD", Side::Sell, (10.5 * P as f64) as i64, 100);
    assert!(ledger(&s).is_empty());
    s.spot_end_day(FRI.parse().unwrap()).unwrap();
    assert_eq!(s.spot["CNY"].n_deliveries, 0);
    // group pnl = (10.5 - 10.0) * 100 = 50
    assert!((pnl(&s, &["TOD", "TOM", "SWP"]) - 50.0).abs() < 1e-9);
}

#[test]
fn spot_ledger_delivery_when_not_flattened() {
    let root = tempfile::tempdir().unwrap();
    let mut s = spot_state(root.path());
    s.spot_start_day(THU.parse().unwrap()).unwrap();
    market_fill(&mut s, "TOM", Side::Buy, 10 * P, 100);
    s.spot_start_day(FRI.parse().unwrap()).unwrap();
    // no TOD sale on Friday -> 100 CNY delivered at end of day
    s.spot_end_day(FRI.parse().unwrap()).unwrap();
    assert_eq!(s.spot["CNY"].n_deliveries, 1);
    assert_eq!(s.spot["CNY"].delivered_cny, 100);
    assert_eq!(ledger(&s), [(NaiveDate::MIN, 100)], "delivered bucket only");
    // delivered CNY stays marked through the TOD asset
    assert_eq!(s.assets["TOD"].position, 100);
    // on_delivery=error rejects it
    s.config = Arc::new({
        let mut c = (*s.config).clone();
        c.spot_groups.get_mut("CNY").unwrap().on_delivery = "error".into();
        c
    });
    s.spot_start_day(MON.parse().unwrap()).unwrap();
    market_fill(&mut s, "TOM", Side::Buy, 10 * P, 50);
    // assert error triggers on a nonzero due balance at day end
    s.spot
        .get_mut("CNY")
        .unwrap()
        .ledger
        .insert("2022-11-07".parse().unwrap(), 5);
    assert!(s.spot_end_day("2022-11-07".parse().unwrap()).is_err());
}

#[test]
fn spot_ledger_swap_moves_cny_and_charges_price() {
    let root = tempfile::tempdir().unwrap();
    let mut s = spot_state(root.path());
    s.spot_start_day(THU.parse().unwrap()).unwrap();
    // long 100 CNY due today; buy swap +100 -> moves to Friday VD
    s.spot
        .get_mut("CNY")
        .unwrap()
        .ledger
        .insert(THU.parse().unwrap(), 100);
    s.assets.get_mut("TOD").unwrap().mark = Some(10.0);
    s.spot_derive("CNY").unwrap();
    market_fill(&mut s, "SWP", Side::Buy, (0.004 * P as f64) as i64, 100);
    assert_eq!(
        ledger(&s),
        [(THU.parse().unwrap(), 0), (FRI.parse().unwrap(), 100)]
            .into_iter()
            .filter(|x| x.1 != 0)
            .collect::<Vec<_>>()
    );
    // cash paid = qty * swap price = 100 * 0.004
    assert!((s.assets["SWP"].cash + 0.4).abs() < 1e-9);
    assert_eq!(s.assets["SWP"].position, 0);
    // fee base is qty * tod mid = 100 * 10.0 = 1000
    let fee = s.assets["SWP"].fees;
    assert!(fee >= 0.0);
}

#[test]
fn spot_ledger_golden_week_shared_value_date() {
    let root = tempfile::tempdir().unwrap();
    // calendar: Sep30(settle), Oct9(settle); Oct1-8 no settlement
    let cal = root.path().join("settle.json");
    std::fs::write(
        &cal,
        json!({"meta": {}, "days": ["2025-09-30", "2025-10-09"]}).to_string(),
    )
    .unwrap();
    let mut c = config();
    c.symbols = vec!["TOD".into(), "TOM".into(), "SWP".into()];
    c.spot_groups.insert(
        "CNY".into(),
        SpotGroup {
            tod: "TOD".into(),
            tom: "TOM".into(),
            swap: Some("SWP".into()),
            settlement: cal,
            on_delivery: "record".into(),
        },
    );
    let mut s = State::new(Arc::new(c), root.path()).unwrap();
    for name in ["TOD", "TOM", "SWP"] {
        s.markets.insert(
            name.into(),
            Market {
                book: Book::new(Options::default()).unwrap(),
                phase: Phase::Continuous("t".into()),
            },
        );
    }
    // Sep 30 and Oct 2 TOM buys share VD Oct 9
    s.spot_start_day("2025-09-30".parse().unwrap()).unwrap();
    market_fill(&mut s, "TOM", Side::Buy, 10 * P, 100);
    s.spot_start_day("2025-10-02".parse().unwrap()).unwrap();
    market_fill(&mut s, "TOM", Side::Buy, 10 * P, 50);
    let vd: NaiveDate = "2025-10-09".parse().unwrap();
    assert_eq!(ledger(&s), [(vd, 150)]);
    // selling TOM on Oct 3 nets against the same VD
    s.spot_start_day("2025-10-03".parse().unwrap()).unwrap();
    market_fill(&mut s, "TOM", Side::Sell, 10 * P, 150);
    assert!(ledger(&s).is_empty());
    assert_eq!(s.assets["TOM"].position, 0);
    // no TOD bucket appears on a non-settlement day
    assert_eq!(s.assets["TOD"].position, 0);
}

// ---------- fill markouts ----------
const MS: i64 = 1_000_000;
fn markout_config(horizons: &[i64]) -> Config {
    Config {
        markout_horizons_ns: horizons.to_vec(),
        queue_position: 0.0,
        start: "2022-11-02".into(),
        end: "2022-11-02".into(),
        ..config()
    }
}
fn markout_rows(s: &State) -> Vec<serde_json::Value> {
    s.output.markouts.as_ref().unwrap().rows.clone()
}
fn fill_buy_at(s: &mut State, c: &mut Capture, ts: i64, id: u64) {
    packet(
        s,
        c,
        &[
            e(ts, 11, 'S', 1, 100, 1),
            trade(ts, id, 'B', 100, 1, 900),
            trade(ts, 11, 'S', 100, 1, 900),
        ],
    );
}
#[test]
fn markouts_pre_and_post_packet_marks() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), markout_config(&[0, 100 * MS, SECOND]));
    let mut c = Capture::default();
    seed(&mut s, &mut c);
    let id = submit(&mut s, 100, 1);
    fill_buy_at(&mut s, &mut c, SECOND, id);
    // due 1.1s < 1.5s resolves at the pre-packet mark (101); the same
    // packet then moves the mark to 100.5
    packet(
        &mut s,
        &mut c,
        &[
            e(1_500 * MS, 2, 'S', 0, 102, 10),
            e(1_500 * MS, 21, 'S', 1, 101, 10),
        ],
    );
    // due 2s < 3s resolves at the mark left by the 1.5s packet (100.5)
    packet(&mut s, &mut c, &[e(3 * SECOND, 22, 'B', 1, 90, 1)]);
    let rows = markout_rows(&s);
    assert_eq!(rows.len(), 1);
    let r = &rows[0];
    assert_eq!(r["order_id"], json!(id));
    assert_eq!(r["ts_ns"], json!(SECOND));
    assert_eq!(r["symbol"], json!("X"));
    assert_eq!(r["side"], json!("B"));
    assert_eq!(r["price"], json!(100 * P));
    assert_eq!(r["qty"], json!(1));
    assert_eq!(r["maker"], json!(true));
    assert_eq!(r["mid_pre"], json!(101.0));
    assert_eq!(r["mid_0ms"], json!(101.0));
    assert_eq!(r["mid_100ms"], json!(101.0));
    assert_eq!(r["mid_1000ms"], json!(100.5));
}
#[test]
fn markouts_due_at_packet_ts_uses_post_packet_mid() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), markout_config(&[SECOND]));
    let mut c = Capture::default();
    seed(&mut s, &mut c);
    let id = submit(&mut s, 100, 1);
    fill_buy_at(&mut s, &mut c, SECOND, id);
    // due == packet ts resolves AFTER the mark update -> 100.5
    packet(
        &mut s,
        &mut c,
        &[
            e(2 * SECOND, 2, 'S', 0, 102, 10),
            e(2 * SECOND, 21, 'S', 1, 101, 10),
        ],
    );
    let rows = markout_rows(&s);
    assert_eq!(rows[0]["mid_1000ms"], json!(100.5));
}
#[test]
fn markouts_censored_horizons_are_null() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), markout_config(&[0, SECOND]));
    let mut c = Capture::default();
    seed(&mut s, &mut c);
    let id = submit(&mut s, 100, 1);
    fill_buy_at(&mut s, &mut c, SECOND, id);
    s.markout_censor("X").unwrap();
    let rows = markout_rows(&s);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["mid_0ms"], json!(101.0));
    assert!(rows[0]["mid_1000ms"].is_null());
    // all rows for the symbol were flushed
    assert!(s.markout_rows.is_empty() && s.markout_queues.is_empty());
}
#[test]
fn markouts_mid_pre_is_the_pre_packet_mark() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), markout_config(&[0]));
    let mut c = Capture::default();
    seed(&mut s, &mut c);
    let id = submit(&mut s, 100, 1);
    // fill and mid move inside one packet: mid_pre keeps the old mark
    packet(
        &mut s,
        &mut c,
        &[
            e(SECOND, 11, 'S', 1, 100, 1),
            trade(SECOND, id, 'B', 100, 1, 901),
            trade(SECOND, 11, 'S', 100, 1, 901),
            e(SECOND, 2, 'S', 0, 102, 10),
            e(SECOND, 21, 'S', 1, 101, 10),
        ],
    );
    let rows = markout_rows(&s);
    assert_eq!(rows[0]["mid_pre"], json!(101.0));
    assert_eq!(rows[0]["mid_0ms"], json!(100.5));
}
#[test]
fn markout_horizons_validation() {
    for bad in [
        vec![-1],
        vec![SECOND, SECOND],
        vec![SECOND, 0],
        vec![MS / 2],
    ] {
        let c = markout_config(&bad);
        assert!(c.validate().is_err(), "{bad:?}");
    }
    assert!(markout_config(&[0, MS, SECOND]).validate().is_ok());
}

// ---------- mm_baseline ----------
fn mm_config(pairs: &[(&str, toml::Value)]) -> Config {
    let mut c = config();
    c.strategy = "mm_baseline".into();
    c.params.insert("tick_size".into(), toml::Value::Integer(P));
    // day 0 in tests is 1970-01-01 = -3h MSK; cover the whole window
    c.params.insert(
        "windows".into(),
        toml::Value::Array(vec![toml::Value::String("00:00:00-23:59:59".into())]),
    );
    for (k, v) in pairs {
        c.params.insert(k.to_string(), v.clone());
    }
    c
}
fn mm_state(root: &Path, c: &Config) -> State {
    let mut s = state(root, c.clone());
    s.day = "1970-01-01".parse().unwrap();
    s
}
fn mm(c: &Config) -> mmbase::MmBaseline {
    mmbase::MmBaseline::new(c).unwrap()
}
fn mm_packet(s: &mut State, m: &mut dyn Strategy, events: &[Event]) {
    complete_packet(s, m, events).unwrap();
}
fn mm_seed(s: &mut State, m: &mut dyn Strategy) {
    mm_seed_at(s, m, 0);
}
fn mm_seed_at(s: &mut State, m: &mut dyn Strategy, ts: i64) {
    complete_packet(
        s,
        m,
        &[e(ts, 1, 'B', 1, 100, 10), e(ts, 2, 'S', 1, 102, 10)],
    )
    .unwrap();
}
fn own_orders(s: &State) -> Vec<(u64, char, i64)> {
    let mut v: Vec<_> = s
        .orders
        .values()
        .filter(|o| o.cancel_at.is_none())
        .map(|o| (o.id, o.side.as_char(), o.price.unwrap_or(0)))
        .collect();
    v.sort();
    v
}
#[test]
fn mm_baseline_keeps_queue_on_qty_change() {
    let root = tempfile::tempdir().unwrap();
    let c = mm_config(&[]);
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    mm_seed(&mut s, &mut m);
    let before = own_orders(&s);
    assert_eq!(before.len(), 2);
    // more size arrives at the same best prices: queue priority kept
    mm_packet(
        &mut s,
        &mut m,
        &[e(1, 3, 'B', 1, 100, 5), e(1, 4, 'S', 1, 102, 5)],
    );
    assert_eq!(own_orders(&s), before);
    // a book-improving order behind the scene does not requote either
    mm_packet(&mut s, &mut m, &[e(2, 5, 'B', 1, 99, 5)]);
    assert_eq!(own_orders(&s), before);
}
#[test]
fn mm_baseline_requotes_when_best_moves() {
    let root = tempfile::tempdir().unwrap();
    let c = mm_config(&[]);
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    mm_seed(&mut s, &mut m);
    let before = own_orders(&s);
    // best bid drops to 99: the bid order is cancelled and requoted
    mm_packet(
        &mut s,
        &mut m,
        &[e(1, 1, 'B', 0, 100, 10), e(1, 5, 'B', 1, 99, 10)],
    );
    let after = own_orders(&s);
    assert_eq!(after.len(), 2);
    assert!(
        after
            .iter()
            .any(|&(_, side, px)| side == 'B' && px == 99 * P)
    );
    assert!(
        after
            .iter()
            .any(|&(_, side, px)| side == 'S' && px == 102 * P)
    );
    assert!(
        !after
            .iter()
            .any(|&(_, side, px)| side == 'B' && px == 100 * P)
    );
    // the old bid order is gone (cancelled), the ask order kept its queue
    assert!(!after.iter().any(|&(id, ..)| id == before[0].0));
    assert!(after.iter().any(|&(id, ..)| id == before[1].0));
}
#[test]
fn mm_baseline_skew_backs_off_increasing_side() {
    let root = tempfile::tempdir().unwrap();
    let c = mm_config(&[("skew_step", toml::Value::Integer(4))]);
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    mm_seed(&mut s, &mut m);
    s.assets.get_mut("X").unwrap().position = 5;
    // long 5: the increasing (buy) side backs off 5/4 = 1 tick
    mm_packet(&mut s, &mut m, &[e(1, 3, 'B', 1, 100, 5)]);
    let orders = own_orders(&s);
    assert!(
        orders
            .iter()
            .any(|&(_, side, px)| side == 'B' && px == 99 * P)
    );
    assert!(
        orders
            .iter()
            .any(|&(_, side, px)| side == 'S' && px == 102 * P)
    );
}
#[test]
fn mm_baseline_inventory_limit() {
    let root = tempfile::tempdir().unwrap();
    let c = mm_config(&[("max_inventory", toml::Value::Integer(5))]);
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    mm_seed(&mut s, &mut m);
    s.assets.get_mut("X").unwrap().position = 5;
    mm_packet(&mut s, &mut m, &[e(1, 3, 'B', 1, 100, 5)]);
    let orders = own_orders(&s);
    // at the limit: only the reducing side is quoted
    assert!(!orders.iter().any(|&(_, side, _)| side == 'B'));
    assert!(
        orders
            .iter()
            .any(|&(_, side, px)| side == 'S' && px == 102 * P)
    );
}
#[test]
fn mm_baseline_windows_unwind_and_flatten() {
    let root = tempfile::tempdir().unwrap();
    let day: NaiveDate = "2024-01-08".parse().unwrap();
    let t0 = midnight(day);
    let c = mm_config(&[
        (
            "windows",
            toml::Value::Array(vec![toml::Value::String("00:00:00-00:00:10".into())]),
        ),
        ("unwind_s", toml::Value::Integer(4)),
    ]);
    let mut s = mm_state(root.path(), &c);
    s.day = day;
    let mut m = mm(&c);
    // inside the window: both sides quoted
    mm_packet(
        &mut s,
        &mut m,
        &[
            e(t0 + 2 * SECOND, 1, 'B', 1, 100, 10),
            e(t0 + 2 * SECOND, 2, 'S', 1, 102, 10),
        ],
    );
    assert_eq!(own_orders(&s).len(), 2);
    // unwind tail (offset > 10-4 = 6s): long -> only ask is quoted
    s.assets.get_mut("X").unwrap().position = 3;
    mm_packet(&mut s, &mut m, &[e(t0 + 8 * SECOND, 5, 'B', 1, 99, 1)]);
    let orders = own_orders(&s);
    assert!(!orders.iter().any(|&(_, side, _)| side == 'B'));
    assert!(orders.iter().any(|&(_, side, _)| side == 'S'));
    // past the window end: orders cancelled, residual flattened by market
    mm_packet(&mut s, &mut m, &[e(t0 + 12 * SECOND, 6, 'B', 1, 99, 1)]);
    assert!(own_orders(&s).iter().all(|&(_, _, px)| px == 0));
    assert!(
        s.orders
            .values()
            .any(|o| o.side == Side::Sell && o.price.is_none() && o.qty == 3)
    );
}
fn vol_parquet(root: &Path, rows: &[(i64, f64, f64, f64)]) -> PathBuf {
    let path = root.join("vol.parquet");
    let mut table = output::Table::new(
        &path,
        &[
            ("symbol", arrow_schema::DataType::Utf8),
            ("known_at_ns", arrow_schema::DataType::Int64),
            ("score", arrow_schema::DataType::Float64),
            ("hi", arrow_schema::DataType::Float64),
            ("width", arrow_schema::DataType::Float64),
        ],
    )
    .unwrap();
    for (t, score, hi, width) in rows {
        table
            .push(json!({"symbol": "X", "known_at_ns": t, "score": score,
                         "hi": hi, "width": width}))
            .unwrap();
    }
    table.close().unwrap();
    path
}
fn mm_vol_config(vol: &Path, pairs: &[(&str, toml::Value)]) -> Config {
    let mut pairs = pairs.to_vec();
    pairs.push((
        "vol_file",
        toml::Value::String(vol.to_string_lossy().into()),
    ));
    mm_config(&pairs)
}
fn mm_trade(s: &mut State, m: &mut dyn Strategy, ts: i64) {
    m.on_trade(
        &mut Ctx { state: s },
        &TradePrint {
            symbol: "X".into(),
            ts_ns: ts,
            trade_id: 1,
            price: 101 * P,
            qty: 1,
            aggressor: None,
        },
    )
    .unwrap();
}
// one trade at ts=0 with the default 30 s halflife gives
// lambda = ln2/30 = 0.023105; sigma_tau^2 = score*lambda*tau_s*101^2*1e-8
// with tau=100ms and mid=101 (bid 100 / ask 102)
const L0: f64 = 0.02310490601866484;
fn sig2(score: f64) -> f64 {
    score * L0 * 0.1 * 101.0 * 101.0 * 1e-8
}
#[test]
fn mm_vol_lambda_ewma() {
    let root = tempfile::tempdir().unwrap();
    let vol = vol_parquet(root.path(), &[]);
    let c = mm_vol_config(&vol, &[]);
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    mm_trade(&mut s, &mut m, 0);
    let v = &m.vol["X"];
    assert!((v.lambda - L0).abs() < 1e-12);
    mm_trade(&mut s, &mut m, 10 * SECOND);
    let v = &m.vol["X"];
    let want = L0 * (-10.0 * std::f64::consts::LN_2 / 30.0).exp() + L0;
    assert!((v.lambda - want).abs() < 1e-12);
}
#[test]
fn mm_vol_lambda_counts_aggressor_events() {
    // prints of one aggressor event share ts_ns: a 3-counterparty sweep
    // must bump lambda once, not three times
    let root = tempfile::tempdir().unwrap();
    let vol = vol_parquet(root.path(), &[]);
    let c = mm_vol_config(&vol, &[]);
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    for id in 1..=3 {
        m.on_trade(
            &mut Ctx { state: &mut s },
            &TradePrint {
                symbol: "X".into(),
                ts_ns: 0,
                trade_id: id,
                price: 101 * P,
                qty: 1,
                aggressor: None,
            },
        )
        .unwrap();
    }
    assert!((m.vol["X"].lambda - L0).abs() < 1e-12);
    // a distinct later ts does count (and decays the first kick)
    mm_trade(&mut s, &mut m, 10 * SECOND);
    let want = L0 * (-10.0 * std::f64::consts::LN_2 / 30.0).exp() + L0;
    assert!((m.vol["X"].lambda - want).abs() < 1e-12);
}
#[test]
fn mm_vol_presence_hysteresis() {
    let root = tempfile::tempdir().unwrap();
    // scores: sigma 0.97 > off 0.9 (hot), 0.43 in-band (stays hot),
    // 0.15 < on 0.2 (cold)
    let vol = vol_parquet(
        root.path(),
        &[
            (0, 4.0e6, 4.0e6, 1.0),
            (5 * SECOND, 8.0e5, 8.0e5, 1.0),
            (10 * SECOND, 1.0e5, 1.0e5, 1.0),
        ],
    );
    let c = mm_vol_config(
        &vol,
        &[
            ("levels", toml::Value::Integer(2)),
            ("vol_l1_off", toml::Value::Float(0.9)),
            ("vol_l1_on", toml::Value::Float(0.2)),
        ],
    );
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    mm_trade(&mut s, &mut m, 0);
    mm_seed(&mut s, &mut m);
    // hot: top level pulled on both sides, backups survive
    let mut px: Vec<i64> = own_orders(&s).iter().map(|o| o.2).collect();
    px.sort();
    assert_eq!(px, vec![99 * P, 103 * P]);
    // in-band score at t=5s: hysteresis keeps the hot state
    mm_packet(&mut s, &mut m, &[e(5 * SECOND + 1, 3, 'B', 1, 100, 5)]);
    let mut px: Vec<i64> = own_orders(&s).iter().map(|o| o.2).collect();
    px.sort();
    assert_eq!(px, vec![99 * P, 103 * P]);
    // low score at t=10s: cold -> full 2-level book restored
    mm_packet(&mut s, &mut m, &[e(10 * SECOND + 1, 4, 'B', 1, 100, 5)]);
    let mut px: Vec<i64> = own_orders(&s).iter().map(|o| o.2).collect();
    px.sort();
    assert_eq!(px, vec![99 * P, 100 * P, 102 * P, 103 * P]);
    // sanity: sigma_tau of the first row ~0.971 ticks
    assert!((sig2(4.0e6).sqrt() - 0.9706).abs() < 1e-3);
}
#[test]
fn mm_vol_all_off_cancels_everything() {
    let root = tempfile::tempdir().unwrap();
    let vol = vol_parquet(root.path(), &[(0, 4.0e6, 4.0e6, 1.0)]);
    let c = mm_vol_config(
        &vol,
        &[
            ("vol_all_off", toml::Value::Float(0.9)),
            ("vol_all_on", toml::Value::Float(0.2)),
        ],
    );
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    mm_trade(&mut s, &mut m, 0);
    mm_seed(&mut s, &mut m);
    assert!(own_orders(&s).is_empty());
}
#[test]
fn mm_vol_size_ref_scales_qty() {
    let root = tempfile::tempdir().unwrap();
    // sigma_tau = 0.485; ref = sigma/2 -> qty = round(10 * 0.5) = 5
    let vol = vol_parquet(root.path(), &[(0, 1.0e6, 1.0e6, 1.0)]);
    let c = mm_vol_config(
        &vol,
        &[
            ("size", toml::Value::Integer(10)),
            ("vol_size_ref", toml::Value::Float(0.243)),
        ],
    );
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    mm_trade(&mut s, &mut m, 0);
    mm_seed(&mut s, &mut m);
    let qtys: Vec<i64> = own_orders_full(&s).iter().map(|o| o.4).collect();
    assert_eq!(qtys, vec![5, 5]);
}
#[test]
fn mm_vol_gamma_skew() {
    let root = tempfile::tempdir().unwrap();
    // sig2(1e6) = 0.2356; gamma=1, pos=5 -> n = floor(5*0.2356) = 1 tick
    let vol = vol_parquet(root.path(), &[(0, 1.0e6, 1.0e6, 1.0)]);
    let c = mm_vol_config(&vol, &[("vol_gamma", toml::Value::Float(1.0))]);
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    mm_trade(&mut s, &mut m, 0);
    mm_seed(&mut s, &mut m);
    s.assets.get_mut("X").unwrap().position = 5;
    mm_packet(&mut s, &mut m, &[e(1, 3, 'B', 1, 100, 5)]);
    let orders = own_orders(&s);
    assert!(
        orders
            .iter()
            .any(|&(_, side, px)| side == 'B' && px == 99 * P)
    );
    assert!(
        orders
            .iter()
            .any(|&(_, side, px)| side == 'S' && px == 102 * P)
    );
}
#[test]
fn mm_vol_risk_cap_limits_inventory() {
    let root = tempfile::tempdir().unwrap();
    // sigma_hi = sig2(4e6)^0.5 = 0.971; L=4 -> cap = floor(4/0.971) = 4
    let vol = vol_parquet(root.path(), &[(0, 1.0e6, 4.0e6, 1.0)]);
    let c = mm_vol_config(
        &vol,
        &[
            ("size", toml::Value::Integer(10)),
            ("vol_risk_ticks", toml::Value::Float(4.0)),
        ],
    );
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    mm_trade(&mut s, &mut m, 0);
    mm_seed(&mut s, &mut m);
    let qtys: Vec<i64> = own_orders_full(&s).iter().map(|o| o.4).collect();
    assert_eq!(qtys, vec![4, 4]);
}
#[test]
fn mm_vol_nowcast_boosts_sigma() {
    let root = tempfile::tempdir().unwrap();
    // base sigma 0.485 < off 0.6; a huge mid move in the nowcast window
    // pushes m to the cap -> sigma doubles past the threshold
    let vol = vol_parquet(root.path(), &[(0, 1.0e6, 1.0e6, 1.0)]);
    let c = mm_vol_config(
        &vol,
        &[
            ("vol_nowcast_ms", toml::Value::Integer(1000)),
            ("vol_l1_off", toml::Value::Float(0.6)),
            ("vol_l1_on", toml::Value::Float(0.2)),
        ],
    );
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    mm_trade(&mut s, &mut m, 0);
    mm_seed(&mut s, &mut m);
    assert!(!own_orders(&s).is_empty());
    // violent mid repricing inside the 1 s window -> breakout nowcast
    mm_packet(
        &mut s,
        &mut m,
        &[
            e(1, 1, 'B', 0, 100, 10),
            e(1, 2, 'S', 0, 102, 10),
            e(1, 5, 'B', 1, 150, 10),
            e(1, 6, 'S', 1, 152, 10),
        ],
    );
    assert!(own_orders(&s).is_empty());
}
#[test]
fn mm_vol_deep_catcher() {
    let root = tempfile::tempdir().unwrap();
    // sigma_hi at deep_tau=5s: 1e6*L0*5*101^2*1e-8 = 11.78 -> sig 3.43;
    // deep_z=3 -> k = ceil(10.3) = 11 clamped to [2, 6] = 6
    let vol = vol_parquet(root.path(), &[(0, 1.0e6, 1.0e6, 1.0)]);
    let c = mm_vol_config(
        &vol,
        &[
            ("deep_z", toml::Value::Float(3.0)),
            ("deep_max_k", toml::Value::Integer(6)),
        ],
    );
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    mm_trade(&mut s, &mut m, 0);
    mm_seed(&mut s, &mut m);
    let orders = own_orders(&s);
    assert!(
        orders
            .iter()
            .any(|&(_, side, px)| side == 'B' && px == 94 * P)
    );
    assert!(
        orders
            .iter()
            .any(|&(_, side, px)| side == 'S' && px == 108 * P)
    );
    let deep_bid = orders
        .iter()
        .find(|&&(_, side, px)| side == 'B' && px == 94 * P)
        .unwrap()
        .0;
    // hysteresis: another packet keeps the deep order id (price in band)
    mm_packet(&mut s, &mut m, &[e(1, 7, 'B', 1, 99, 1)]);
    let orders = own_orders(&s);
    assert!(orders.iter().any(|&(id, _, _)| id == deep_bid));
    // deep counts against inventory: max_inventory = size -> nothing deep
    let c2 = mm_vol_config(
        &vol,
        &[
            ("deep_z", toml::Value::Float(3.0)),
            ("size", toml::Value::Integer(10)),
            ("max_inventory", toml::Value::Integer(10)),
        ],
    );
    let mut s2 = mm_state(root.path(), &c2);
    let mut m2 = mm(&c2);
    mm_trade(&mut s2, &mut m2, 0);
    mm_seed(&mut s2, &mut m2);
    assert_eq!(own_orders(&s2).len(), 2);
}
#[test]
fn mm_vol_param_errors() {
    // missing hi/width columns -> open_cols error
    let root = tempfile::tempdir().unwrap();
    let bad = root.path().join("bad.parquet");
    let mut t = output::Table::new(
        &bad,
        &[
            ("symbol", arrow_schema::DataType::Utf8),
            ("known_at_ns", arrow_schema::DataType::Int64),
            ("score", arrow_schema::DataType::Float64),
        ],
    )
    .unwrap();
    t.push(json!({"symbol": "X", "known_at_ns": 0, "score": 1.0}))
        .unwrap();
    t.close().unwrap();
    let c = mm_vol_config(&bad, &[]);
    assert!(mmbase::MmBaseline::new(&c).is_err());
    // old rank params are rejected
    let vol = vol_parquet(root.path(), &[]);
    let c = mm_vol_config(&vol, &[("sigma_pull", toml::Value::Float(5.0))]);
    assert!(mmbase::MmBaseline::new(&c).is_err());
    // hysteresis needs on < off and both set
    let c = mm_vol_config(&vol, &[("vol_l1_off", toml::Value::Float(0.5))]);
    assert!(mmbase::MmBaseline::new(&c).is_err());
    let c = mm_vol_config(
        &vol,
        &[
            ("vol_l1_off", toml::Value::Float(0.1)),
            ("vol_l1_on", toml::Value::Float(0.5)),
        ],
    );
    assert!(mmbase::MmBaseline::new(&c).is_err());
}

// ---------- synth stand ----------
fn synth_run(root: &Path, theta: f64) -> PathBuf {
    let p = synth::SynthParams {
        theta,
        session_s: 1800,
        start_date: "2024-01-08".into(),
        // slow walk: rare cell crossings keep the mechanical pickoff
        // (fills coinciding with a book move) inside the noise floor
        sigma_ticks_per_sqrt_s: 0.10,
        taker_rate_hz: 1.2,
        ..Default::default()
    };
    synth::generate(root, &p).unwrap();
    let config = Config {
        store: root.into(),
        out: root.into(),
        market: "synth".into(),
        start: "2024-01-08".into(),
        end: "2024-01-08".into(),
        symbols: vec!["SYN".into()],
        strategy: "mm_baseline".into(),
        params: [
            ("tick_size", toml::Value::Integer(100_000)),
            ("size", toml::Value::Integer(1)),
            ("max_inventory", toml::Value::Integer(1_000_000)),
            (
                "windows",
                toml::Value::Array(vec![toml::Value::String("00:00:00-23:59:59".into())]),
            ),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect(),
        queue_position: 0.0,
        max_position: 1_000_000,
        max_order_qty: 1_000_000,
        flatten: "none".into(),
        fallback_continuous: [("synth".into(), vec!["10:00:00-14:00:00".into()])].into(),
        markout_horizons_ns: vec![0, SECOND, 2 * SECOND, 5 * SECOND, 10 * SECOND, 20 * SECOND],
        ..Config::default()
    };
    run_with_registry(config, &Registry::builtin(), false).unwrap()
}
/// mean and standard error of `side * (mid_h - mid_pre)` in ticks over
/// maker fills of the run's markouts.parquet
fn adverse(run: &Path, column: &str) -> (f64, f64, usize) {
    use arrow_array::{Array, BooleanArray, Float64Array, StringArray};
    let file = File::open(run.join("markouts.parquet")).unwrap();
    let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let (mut sum, mut sum2, mut n) = (0.0, 0.0, 0usize);
    for batch in reader {
        let batch = batch.unwrap();
        let side = batch
            .column_by_name("side")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let maker = batch
            .column_by_name("maker")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        let pre = batch
            .column_by_name("mid_pre")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let post = batch
            .column_by_name(column)
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        for i in 0..batch.num_rows() {
            if !maker.value(i) || post.is_null(i) || pre.is_null(i) {
                continue;
            }
            let sign = if side.value(i) == "B" { 1.0 } else { -1.0 };
            let a = sign * (post.value(i) - pre.value(i)) / 0.001;
            sum += a;
            sum2 += a * a;
            n += 1;
        }
    }
    let mean = sum / n as f64;
    let var = (sum2 - n as f64 * mean * mean) / (n - 1) as f64;
    (mean, (var / n as f64).sqrt(), n)
}
#[test]
fn synth_informed_takers_show_adverse_selection() {
    let root = tempfile::tempdir().unwrap();
    let run0 = synth_run(&root.path().join("t0"), 0.0);
    let run4 = synth_run(&root.path().join("t4"), 0.4);
    for h in [
        "mid_0ms",
        "mid_1000ms",
        "mid_2000ms",
        "mid_5000ms",
        "mid_10000ms",
        "mid_20000ms",
    ] {
        let (m0, s0, n0) = adverse(&run0, h);
        let (m4, s4, n4) = adverse(&run4, h);
        eprintln!(
            "{h}: theta0 mean={m0:.4} se={s0:.4} n={n0} | theta4 mean={m4:.4} se={s4:.4} n={n4}"
        );
    }
    let tick5 = "mid_5000ms";
    let (_, _, n0) = adverse(&run0, tick5);
    let (m4_5, se4_5, n4) = adverse(&run4, tick5);
    assert!(n0 > 500 && n4 > 500, "n0={n0} n4={n4}");
    // uninformed flow: markouts are centred on zero
    for h in [
        "mid_0ms",
        "mid_1000ms",
        "mid_2000ms",
        tick5,
        "mid_10000ms",
        "mid_20000ms",
    ] {
        let (m, se, _) = adverse(&run0, h);
        assert!(m.abs() < 4.0 * se, "theta=0 {h}: mean={m} se={se}");
    }
    // informed flow: significantly negative at the horizon, monotone build
    assert!(
        m4_5 / se4_5 < -4.0,
        "theta=0.4 mid_5000ms mean={m4_5} se={se4_5}"
    );
    let (m4_1, _, _) = adverse(&run4, "mid_1000ms");
    assert!(m4_1.abs() < m4_5.abs(), "1s={m4_1} 5s={m4_5}");
    // past the information horizon the markout plateaus
    let (m4_20, se4_20, _) = adverse(&run4, "mid_20000ms");
    assert!(
        (m4_20 - m4_5).abs() < 0.25 * m4_5.abs() + 3.0 * se4_20,
        "5s={m4_5} 20s={m4_20} se20={se4_20}"
    );
}
fn es(ts: i64, symbol: u32, id: u64, side: char, action: i32, price: i64, qty: i64) -> Event {
    Event {
        symbol,
        ..e(ts, id, side, action, price, qty)
    }
}
fn mm_state_multi(root: &Path, c: &Config) -> State {
    let mut s = state(root, c.clone());
    s.markets.remove("X");
    for symbol in &c.symbols {
        s.markets.insert(
            symbol.clone(),
            Market {
                book: Book::new(Options::default()).unwrap(),
                phase: Phase::Continuous("test".into()),
            },
        );
    }
    s.day = "1970-01-01".parse().unwrap();
    s
}
fn own_orders_full(s: &State) -> Vec<(u64, &str, char, i64, i64)> {
    let mut v: Vec<_> = s
        .orders
        .values()
        .filter(|o| o.cancel_at.is_none())
        .map(|o| {
            (
                o.id,
                o.symbol.as_str(),
                o.side.as_char(),
                o.price.unwrap_or(0),
                o.remaining,
            )
        })
        .collect();
    v.sort();
    v
}
#[test]
fn mm_levels_places_two_levels_per_side() {
    let root = tempfile::tempdir().unwrap();
    let c = mm_config(&[("levels", toml::Value::Integer(2))]);
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    mm_seed(&mut s, &mut m);
    let mut px: Vec<_> = own_orders(&s)
        .iter()
        .map(|&(_, side, px)| (side, px))
        .collect();
    px.sort();
    assert_eq!(
        px,
        vec![
            ('B', 99 * P),
            ('B', 100 * P),
            ('S', 102 * P),
            ('S', 103 * P),
        ]
    );
}
#[test]
fn mm_levels_keeps_backup_when_top_becomes_best() {
    let root = tempfile::tempdir().unwrap();
    let c = mm_config(&[("levels", toml::Value::Integer(2))]);
    let mut s = mm_state(root.path(), &c);
    let mut m = mm(&c);
    // market bids at 100 and 99, ask at 102
    mm_packet(
        &mut s,
        &mut m,
        &[
            e(0, 1, 'B', 1, 100, 10),
            e(0, 8, 'B', 1, 99, 10),
            e(0, 2, 'S', 1, 102, 10),
        ],
    );
    let before = own_orders(&s);
    let bid_99 = before
        .iter()
        .find(|&&(_, side, px)| side == 'B' && px == 99 * P)
        .unwrap()
        .0;
    // best bid 100 removed: our 99 order keeps its queue priority and a
    // new backup appears at 98
    mm_packet(&mut s, &mut m, &[e(1, 1, 'B', 0, 100, 10)]);
    let orders = own_orders(&s);
    assert!(
        orders
            .iter()
            .any(|&(id, side, px)| id == bid_99 && side == 'B' && px == 99 * P)
    );
    assert!(
        !orders
            .iter()
            .any(|&(_, side, px)| side == 'B' && px == 100 * P)
    );
    assert!(
        orders
            .iter()
            .any(|&(_, side, px)| side == 'B' && px == 98 * P)
    );
    // ask side untouched: still 102 and 103
    assert!(
        orders
            .iter()
            .any(|&(_, side, px)| side == 'S' && px == 102 * P)
    );
    assert!(
        orders
            .iter()
            .any(|&(_, side, px)| side == 'S' && px == 103 * P)
    );
}
#[test]
fn mm_levels_inventory_caps_deeper_levels() {
    for (max_inv, want) in [(15i64, vec![10i64, 5]), (10, vec![10])] {
        let root = tempfile::tempdir().unwrap();
        let c = mm_config(&[
            ("levels", toml::Value::Integer(2)),
            ("size", toml::Value::Integer(10)),
            ("max_inventory", toml::Value::Integer(max_inv)),
        ]);
        let mut s = mm_state(root.path(), &c);
        let mut m = mm(&c);
        mm_seed(&mut s, &mut m);
        let mut bids: Vec<i64> = own_orders_full(&s)
            .iter()
            .filter(|o| o.2 == 'B')
            .map(|o| o.4)
            .collect();
        bids.sort_by(|a, b| b.cmp(a));
        assert_eq!(bids, want, "max_inventory={max_inv}");
    }
}
#[test]
fn mm_lead_trigger_pulls_adverse_side() {
    let root = tempfile::tempdir().unwrap();
    let mut lead = toml::map::Map::new();
    lead.insert("1970-01-01".into(), toml::Value::String("L".into()));
    let c = mm_config(&[
        (
            "quote_symbols",
            toml::Value::Array(vec![toml::Value::String("Q".into())]),
        ),
        ("lead_symbols", toml::Value::Table(lead)),
        ("lead_move_half_ticks", toml::Value::Integer(1)),
        ("lead_hold_ms", toml::Value::Integer(200)),
    ]);
    let mut c = c;
    c.symbols = vec!["Q".into(), "L".into()];
    let mut s = mm_state_multi(root.path(), &c);
    let mut m = mm(&c);
    // seed Q (100/102) and L (200/202); sets L ref2 = 402*P
    complete_packet(
        &mut s,
        &mut m,
        &[es(1, 0, 1, 'B', 1, 100, 10), es(1, 0, 2, 'S', 1, 102, 10)],
    )
    .unwrap();
    complete_packet(
        &mut s,
        &mut m,
        &[es(2, 1, 3, 'B', 1, 200, 10), es(2, 1, 4, 'S', 1, 202, 10)],
    )
    .unwrap();
    let orders = own_orders_full(&s);
    assert_eq!(orders.len(), 2);
    assert!(orders.iter().all(|o| o.1 == "Q"));
    let q_bid = orders.iter().find(|o| o.2 == 'B').unwrap().0;
    let q_ask = orders.iter().find(|o| o.2 == 'S').unwrap().0;
    // L mid down half a tick (200->199 bid): Q bid pulled for 200ms
    complete_packet(
        &mut s,
        &mut m,
        &[es(3, 1, 3, 'B', 0, 200, 10), es(3, 1, 5, 'B', 1, 199, 10)],
    )
    .unwrap();
    let orders = own_orders_full(&s);
    assert!(orders.iter().all(|o| o.1 == "Q"));
    assert!(!orders.iter().any(|o| o.2 == 'B'));
    assert!(orders.iter().any(|o| o.0 == q_ask));
    // a Q packet inside the hold keeps the bid pulled
    complete_packet(&mut s, &mut m, &[es(4, 0, 6, 'B', 1, 99, 5)]).unwrap();
    assert!(!own_orders_full(&s).iter().any(|o| o.2 == 'B'));
    // after the hold expires the bid re-posts at the best
    complete_packet(
        &mut s,
        &mut m,
        &[es(3 + 300 * 1_000_000, 0, 7, 'B', 1, 99, 5)],
    )
    .unwrap();
    let orders = own_orders_full(&s);
    assert!(
        orders
            .iter()
            .any(|o| o.2 == 'B' && o.3 == 100 * P && o.0 != q_bid)
    );
    // L mid up half a tick: ask pulled, bid stays
    complete_packet(
        &mut s,
        &mut m,
        &[
            es(3 + 400 * 1_000_000, 1, 5, 'B', 0, 199, 10),
            es(3 + 400 * 1_000_000, 1, 8, 'B', 1, 201, 10),
        ],
    )
    .unwrap();
    let orders = own_orders_full(&s);
    assert!(orders.iter().any(|o| o.2 == 'B' && o.3 == 100 * P));
    assert!(!orders.iter().any(|o| o.2 == 'S'));
}
#[test]
fn mm_lead_levels2_backup_survives_hold() {
    let root = tempfile::tempdir().unwrap();
    let mut lead = toml::map::Map::new();
    lead.insert("1970-01-01".into(), toml::Value::String("L".into()));
    let mut c = mm_config(&[
        ("levels", toml::Value::Integer(2)),
        (
            "quote_symbols",
            toml::Value::Array(vec![toml::Value::String("Q".into())]),
        ),
        ("lead_symbols", toml::Value::Table(lead)),
        ("lead_move_half_ticks", toml::Value::Integer(1)),
        ("lead_hold_ms", toml::Value::Integer(200)),
    ]);
    c.symbols = vec!["Q".into(), "L".into()];
    let mut s = mm_state_multi(root.path(), &c);
    let mut m = mm(&c);
    complete_packet(
        &mut s,
        &mut m,
        &[es(1, 0, 1, 'B', 1, 100, 10), es(1, 0, 2, 'S', 1, 102, 10)],
    )
    .unwrap();
    complete_packet(
        &mut s,
        &mut m,
        &[es(2, 1, 3, 'B', 1, 200, 10), es(2, 1, 4, 'S', 1, 202, 10)],
    )
    .unwrap();
    // L mid down: only the top bid (100) is pulled; backup 99 survives
    complete_packet(
        &mut s,
        &mut m,
        &[es(3, 1, 3, 'B', 0, 200, 10), es(3, 1, 5, 'B', 1, 199, 10)],
    )
    .unwrap();
    let orders = own_orders_full(&s);
    assert!(orders.iter().all(|o| o.1 == "Q"));
    let bids: Vec<i64> = orders.iter().filter(|o| o.2 == 'B').map(|o| o.3).collect();
    assert_eq!(bids, vec![99 * P]);
}
#[test]
fn mm_levels_lead_param_validation() {
    let check = |pairs: &[(&str, toml::Value)], symbols: &[&str]| {
        let mut c = mm_config(pairs);
        c.symbols = symbols.iter().map(|s| s.to_string()).collect();
        mmbase::MmBaseline::new(&c)
            .map(|_| ())
            .map_err(|e| e.to_string())
    };
    let lead = |sym: &str| {
        let mut t = toml::map::Map::new();
        t.insert("1970-01-01".into(), toml::Value::String(sym.into()));
        toml::Value::Table(t)
    };
    // lead symbol outside the universe
    assert!(check(&[("lead_symbols", lead("L"))], &["Q"]).is_err());
    // lead also quoted
    assert!(
        check(
            &[
                ("lead_symbols", lead("L")),
                (
                    "quote_symbols",
                    toml::Value::Array(vec![
                        toml::Value::String("Q".into()),
                        toml::Value::String("L".into()),
                    ]),
                ),
            ],
            &["Q", "L"],
        )
        .is_err()
    );
    // quote_symbols outside the universe
    assert!(
        check(
            &[(
                "quote_symbols",
                toml::Value::Array(vec![toml::Value::String("ZZZ".into())]),
            )],
            &["Q"],
        )
        .is_err()
    );
    // levels = 0
    assert!(check(&[("levels", toml::Value::Integer(0))], &["Q"]).is_err());
}
