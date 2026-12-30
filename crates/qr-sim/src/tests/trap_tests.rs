//! `through_fill = "volume"`, `Ctx::replace` and the `trap_unload` strategy.
use super::*;

fn volume_config() -> Config {
    Config {
        through_fill: "volume".into(),
        max_order_qty: 1000,
        max_position: 10_000,
        ..config()
    }
}
/// A buy order with limit `limit` sweeps `legs` (resting id, price, qty) and
/// leaves `rest` in the book.
fn sweep(ts: i64, id: u64, legs: &[(u64, i64, i64)], limit: i64, rest: i64) -> Vec<Event> {
    let total: i64 = legs.iter().map(|l| l.2).sum();
    let mut out = vec![e(ts, id, 'B', 1, limit, total + rest)];
    for (i, &(resting, px, qty)) in legs.iter().enumerate() {
        let number = id * 100 + i as u64;
        out.push(trade(ts, resting, 'S', px, qty, number));
        out.push(trade(ts, id, 'B', px, qty, number));
    }
    out
}
#[test]
fn volume_mode_caps_through_fills_and_counts_the_resting_remainder() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), volume_config());
    let mut c = Capture::default();
    packet(
        &mut s,
        &mut c,
        &[
            e(0, 1, 'B', 1, 100, 10),
            e(0, 2, 'S', 1, 102, 10),
            e(0, 3, 'S', 1, 105, 7),
            e(0, 4, 'S', 1, 106, 5),
        ],
    );
    let sell = |s: &mut State, px: i64, qty: i64| {
        Ctx { state: s }
            .submit_limit("X", Side::Sell, px * P, qty)
            .unwrap()
    };
    let far = sell(&mut s, 104, 100);
    let near = sell(&mut s, 103, 4);
    packet(&mut s, &mut c, &[e(1, 5, 'B', 1, 99, 1)]);
    // 10 print at 102 (not ours), 7 and 5 beyond both orders, 6 rest at 106
    packet(
        &mut s,
        &mut c,
        &sweep(2, 50, &[(2, 102, 10), (3, 105, 7), (4, 106, 5)], 106, 6),
    );
    let got = c
        .fills
        .iter()
        .map(|f| (f.order_id, f.price / P, f.qty, f.maker))
        .collect::<Vec<_>>();
    // better price first, every print is used once, then the remainder
    assert_eq!(
        got,
        [
            (near, 103, 4, true),
            (far, 104, 3, true),
            (far, 104, 5, true),
            (far, 104, 6, true)
        ]
    );
    assert_eq!(s.assets["X"].position, -18);
    assert_eq!(s.orders[&far].remaining, 86);
}
#[test]
fn replace_moves_after_latency_to_the_back_of_the_queue() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = volume_config();
    cfg.order_latency_ns = 10;
    let mut s = state(root.path(), cfg);
    let mut c = Capture::default();
    seed(&mut s, &mut c);
    let id = submit(&mut s, 100, 5);
    packet(&mut s, &mut c, &[e(10, 3, 'B', 1, 99, 4)]);
    s.orders.get_mut(&id).unwrap().ahead.clear();
    Ctx { state: &mut s }.replace(id, 99 * P, 2).unwrap();
    assert_eq!(s.orders[&id].target_price(), Some(99 * P));
    // before the latency passes the order still trades at the old price
    packet(
        &mut s,
        &mut c,
        &[
            e(15, 20, 'S', 1, 100, 3),
            trade(15, 1, 'B', 100, 3, 500),
            trade(15, 20, 'S', 100, 3, 500),
        ],
    );
    assert_eq!(s.assets["X"].position, 3);
    packet(&mut s, &mut c, &[e(20, 21, 'B', 1, 98, 1)]);
    let o = &s.orders[&id];
    assert_eq!((o.price, o.remaining), (Some(99 * P), 4));
    assert_eq!(o.ahead, [(3, 4)]);
    assert!(o.moves.is_empty());
}

fn trap_config(mode: &str) -> Config {
    let mut c = volume_config();
    let block = [0, 1000 * SECOND].map(toml::Value::Integer).to_vec();
    c.strategy = "trap_unload".into();
    c.params = [
        ("depth_bp", toml::Value::Float(12.0)),
        ("order_rub", toml::Value::Float(500_000.0)),
        ("chunk_rub", toml::Value::Float(100_000.0)),
        ("tick_size", toml::Value::Integer(P)),
        (
            "blocks",
            toml::Value::Array(vec![toml::Value::Array(block)]),
        ),
        ("trap_stop_s", toml::Value::Integer(100)),
        ("close_s", toml::Value::Integer(10)),
        ("move_anchor_bp", toml::Value::Float(0.0)),
        ("traps_in_position", toml::Value::String(mode.into())),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    c
}
fn live(s: &State) -> Vec<(char, i64, i64)> {
    let mut v = s
        .orders
        .values()
        .filter(|o| o.cancel_at.is_none())
        .map(|o| (o.side.as_char(), o.price.unwrap() / P, o.remaining))
        .collect::<Vec<_>>();
    v.sort_unstable();
    v
}
fn trap_book() -> Vec<Event> {
    vec![
        e(0, 1, 'B', 1, 9_999, 30),
        e(0, 2, 'S', 1, 10_001, 30),
        e(0, 3, 'S', 1, 10_015, 40),
        e(0, 4, 'S', 1, 10_020, 40),
    ]
}
/// A packet far from the market that lets sent orders become active.
fn tick(ts: i64, id: u64) -> Vec<Event> {
    vec![e(ts, id, 'B', 1, 9_000, 1)]
}
#[test]
fn traps_follow_the_best_quote_and_fill_by_volume() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), trap_config("both"));
    let mut t = crate::trap::TrapUnload::new(&s.config.clone()).unwrap();
    let mut go = |s: &mut State, ev: &[Event]| complete_packet(s, &mut t, ev).unwrap();
    go(&mut s, &trap_book());
    // 12 bp of 10001 = 12.0012 -> 13 ticks, of 9999 = 11.9988 -> 12 ticks
    assert_eq!(live(&s), [('B', 9_987, 50), ('S', 10_014, 50)]);
    // the best bid moves up: only the buy trap follows
    go(&mut s, &[e(1, 5, 'B', 1, 10_000, 5)]);
    go(&mut s, &tick(2, 6));
    assert_eq!(live(&s), [('B', 9_988, 50), ('S', 10_014, 50)]);
    // 30 lots at the best ask are not ours, 25 print beyond the sell trap
    go(
        &mut s,
        &sweep(3, 50, &[(2, 10_001, 30), (3, 10_015, 25)], 10_015, 0),
    );
    assert_eq!(s.assets["X"].position, -25);
    go(&mut s, &[e(4, 7, 'S', 1, 10_003, 20)]);
    go(&mut s, &tick(5, 8));
    // 10 lots buy back at the best bid; the sell trap has 25 lots of capacity
    // left and follows the new best ask 10003; the buy trap stays full
    assert_eq!(
        live(&s),
        [('B', 9_988, 50), ('B', 10_000, 10), ('S', 10_016, 25)]
    );
    // the 5 lots standing before us at 10000 are served first
    go(
        &mut s,
        &[
            e(6, 60, 'S', 1, 10_000, 5),
            trade(6, 5, 'B', 10_000, 5, 9001),
            trade(6, 60, 'S', 10_000, 5, 9001),
        ],
    );
    assert_eq!(s.assets["X"].position, -25);
    // the bid falls back to 9999: trap and exit follow it down
    go(&mut s, &tick(7, 9));
    assert_eq!(
        live(&s),
        [('B', 9_987, 50), ('B', 9_999, 10), ('S', 10_016, 25)]
    );
}
#[test]
fn counter_mode_quotes_only_the_closing_trap() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), trap_config("counter"));
    let mut t = crate::trap::TrapUnload::new(&s.config.clone()).unwrap();
    let mut go = |s: &mut State, ev: &[Event]| complete_packet(s, &mut t, ev).unwrap();
    go(&mut s, &trap_book());
    go(&mut s, &tick(1, 6));
    assert_eq!(live(&s), [('B', 9_987, 50), ('S', 10_014, 50)]);
    // the sell trap fills: a short of 25 lots opens
    go(
        &mut s,
        &sweep(3, 50, &[(2, 10_001, 30), (3, 10_015, 25)], 10_015, 0),
    );
    assert_eq!(s.assets["X"].position, -25);
    go(&mut s, &[e(4, 7, 'S', 1, 10_003, 20)]);
    go(&mut s, &tick(5, 8));
    // the same-side sell trap is pulled until flat: the buy trap stands full
    // and the exit buys back 10 lots at the best bid
    assert_eq!(live(&s), [('B', 9_987, 50), ('B', 9_999, 10)]);
}
#[test]
fn anchor_threshold_holds_the_order_until_the_quote_moves_enough() {
    let root = tempfile::tempdir().unwrap();
    let mut c = trap_config("counter");
    c.params
        .insert("move_anchor_bp".into(), toml::Value::Float(2.0));
    let mut s = state(root.path(), c);
    let mut t = crate::trap::TrapUnload::new(&s.config.clone()).unwrap();
    let mut go = |s: &mut State, ev: &[Event]| complete_packet(s, &mut t, ev).unwrap();
    // a wide book so that small bid moves cannot lock or cross it
    go(
        &mut s,
        &[
            e(0, 1, 'B', 1, 9_999, 30),
            e(0, 2, 'S', 1, 10_050, 30),
            e(0, 3, 'S', 1, 10_060, 40),
            e(0, 4, 'S', 1, 10_070, 40),
        ],
    );
    go(&mut s, &tick(1, 6));
    assert_eq!(live(&s), [('B', 9_987, 50), ('S', 10_063, 50)]);
    // +1 tick of the bid is 1 bp < 2 bp: the buy trap keeps its price
    go(&mut s, &[e(2, 5, 'B', 1, 10_000, 5)]);
    go(&mut s, &tick(3, 8));
    assert_eq!(live(&s), [('B', 9_987, 50), ('S', 10_063, 50)]);
    // +3 ticks in total is 3 bp: the trap follows to 10002 - 13 ticks
    go(&mut s, &[e(4, 7, 'B', 1, 10_002, 5)]);
    go(&mut s, &tick(5, 9));
    assert_eq!(live(&s), [('B', 9_989, 50), ('S', 10_063, 50)]);
}
#[test]
fn deep_trap_trails_the_quote_with_a_wide_anchor() {
    let root = tempfile::tempdir().unwrap();
    let mut c = trap_config("counter");
    c.params.insert("deep_bp".into(), toml::Value::Float(60.0));
    c.params
        .insert("deep_anchor_bp".into(), toml::Value::Float(50.0));
    c.params
        .insert("deep_rub".into(), toml::Value::Float(200_000.0));
    let mut s = state(root.path(), c);
    let mut t = crate::trap::TrapUnload::new(&s.config.clone()).unwrap();
    let mut go = |s: &mut State, ev: &[Event]| complete_packet(s, &mut t, ev).unwrap();
    // a wide book so that big bid moves cannot lock or cross it
    go(
        &mut s,
        &[
            e(0, 1, 'B', 1, 9_999, 30),
            e(0, 2, 'S', 1, 10_050, 30),
            e(0, 3, 'S', 1, 10_060, 40),
            e(0, 4, 'S', 1, 10_070, 40),
            e(0, 8, 'S', 1, 10_120, 40),
        ],
    );
    go(&mut s, &tick(1, 6));
    // deep levels: 9999 - 60 ticks and 10050 + 61 ticks, 20 lots (200k RUB)
    assert_eq!(
        live(&s),
        [
            ('B', 9_939, 20),
            ('B', 9_987, 50),
            ('S', 10_063, 50),
            ('S', 10_111, 20)
        ]
    );
    // bid +1 tick: the buy trap follows, the deep trap stands (< 50 bp)
    go(&mut s, &[e(2, 5, 'B', 1, 10_000, 5)]);
    go(&mut s, &tick(3, 8));
    assert_eq!(
        live(&s),
        [
            ('B', 9_939, 20),
            ('B', 9_988, 50),
            ('S', 10_063, 50),
            ('S', 10_111, 20)
        ]
    );
    // bid +50 ticks in total: the deep trap re-anchors to 10049 - 61 ticks
    go(&mut s, &[e(4, 7, 'B', 1, 10_049, 5)]);
    go(&mut s, &tick(5, 9));
    assert_eq!(
        live(&s),
        [
            ('B', 9_988, 20),
            ('B', 10_036, 50),
            ('S', 10_063, 50),
            ('S', 10_111, 20)
        ]
    );
    // a sweep to 10070 prints 25 lots through the sell trap at 10063: counter
    // mode pulls the regular same-side trap, but the deep one keeps standing -
    // its own position is still flat, the layers are independent
    go(
        &mut s,
        &sweep(
            6,
            50,
            &[(2, 10_050, 30), (3, 10_060, 40), (4, 10_070, 25)],
            10_070,
            0,
        ),
    );
    assert_eq!(s.assets["X"].position, -25);
    go(&mut s, &tick(7, 10));
    go(&mut s, &tick(8, 11));
    assert_eq!(
        live(&s),
        [
            ('B', 9_988, 20),
            ('B', 10_036, 50),
            ('B', 10_049, 10),
            ('S', 10_111, 20)
        ]
    );
    // a deeper sweep past the deep sell at 10111 fills it in full: its own
    // side is now pulled too, while the deep buy on the counter side stays
    go(
        &mut s,
        &sweep(9, 60, &[(4, 10_070, 15), (8, 10_120, 30)], 10_120, 0),
    );
    assert_eq!(s.assets["X"].position, -45);
    go(&mut s, &tick(10, 12));
    go(&mut s, &tick(11, 13));
    assert_eq!(
        live(&s),
        [('B', 9_988, 20), ('B', 10_036, 50), ('B', 10_049, 10)]
    );
}
#[test]
fn exit_is_topped_up_and_forced_at_the_block_end() {
    let root = tempfile::tempdir().unwrap();
    let mut s = state(root.path(), trap_config("none"));
    let mut t = crate::trap::TrapUnload::new(&s.config.clone()).unwrap();
    let mut go = |s: &mut State, ev: &[Event]| complete_packet(s, &mut t, ev).unwrap();
    go(&mut s, &trap_book());
    go(&mut s, &tick(1, 6));
    go(
        &mut s,
        &sweep(3, 50, &[(2, 10_001, 30), (3, 10_015, 25)], 10_015, 0),
    );
    go(&mut s, &tick(4, 8));
    // traps are pulled while the position is open
    assert_eq!(live(&s), [('B', 9_999, 10)]);
    // one lot prints through our bid: exactly one lot is bought at 9999
    go(
        &mut s,
        &[
            e(5, 60, 'S', 1, 9_000, 1),
            trade(5, 6, 'B', 9_000, 1, 9001),
            trade(5, 60, 'S', 9_000, 1, 9001),
        ],
    );
    assert_eq!(s.assets["X"].position, -24);
    go(&mut s, &tick(6, 9));
    assert_eq!(live(&s), [('B', 9_999, 1), ('B', 9_999, 9)]);
    // block end: everything is pulled, the rest is bought at the market
    for (i, sec) in (991..995).enumerate() {
        complete_packet(&mut s, &mut t, &tick(sec * SECOND, 100 + i as u64)).unwrap();
        t.on_timer(&mut Ctx { state: &mut s }).unwrap();
    }
    assert_eq!(s.assets["X"].position, 0);
    assert!(live(&s).is_empty());
}
