use super::*;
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
    assert!(run_with_registry(config.clone(), &registry).is_err());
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
    let mut symbols = qr_core::Symbols::default();
    let mut ids = Vec::new();
    for name in names {
        ids.push(symbols.intern(name).unwrap());
    }
    let mut sorter = qr_store::Sorter::new(root).unwrap();
    let mut validator = qr_validate::Validator::new(true, market, "2022-11-02");
    for (seq, index, side, action, px, ts) in events {
        let mut event = e(*ts, *seq, *side, *action, *px, 10);
        event.symbol = ids[*index];
        validator.observe(&mut event, &symbols);
        sorter.push(event, &symbols).unwrap();
    }
    validator.finish();
    sorter
        .write_day(root, market, "2022-11-02", &symbols, &validator)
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
    let path = run_with_registry(config, &registry).unwrap();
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
    let path = run_with_registry(config.clone(), &registry).unwrap();
    assert!(path.join("strategy_log.parquet").exists());
    let mut registry = Registry::new();
    registry.register("quiet", |_| {
        struct Quiet;
        impl Strategy for Quiet {}
        Ok(Box::new(Quiet))
    });
    config.strategy = "quiet".into();
    let path = run_with_registry(config, &registry).unwrap();
    assert!(!path.join("strategy_log.parquet").exists());
}
