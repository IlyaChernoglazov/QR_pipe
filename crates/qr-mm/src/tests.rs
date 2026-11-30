//! Synthetic-tape tests mirroring python/tests/test_mm_tape.py + MidPath/markout rules.
use crate::config::family;
use crate::midpath::{MidPath, seg_ids};
use crate::tape::{ADD, ASK, BID, CANCEL, RawTape, TRADE, build_fill_table};

const TICK: i64 = 100_000_000;
const LAT: i64 = 10;
const LIFE: i64 = 50_000;
const DEC: i64 = 1_000;

fn px(ticks: i64) -> i64 {
    ticks * TICK
}

type Ev = (i64, i32, i8, i64, i64, i64, i64, i64);
const B: i8 = 0;
const S: i8 = 1;

fn mk_tape(events: Vec<Ev>) -> RawTape {
    RawTape {
        ts: events.iter().map(|e| e.0).collect(),
        action: events.iter().map(|e| e.1).collect(),
        side: events.iter().map(|e| e.2).collect(),
        order_id: events.iter().map(|e| e.3).collect(),
        price: events.iter().map(|e| e.4 * TICK).collect(),
        volume: events.iter().map(|e| e.5).collect(),
        trade_id: events.iter().map(|e| e.6).collect(),
        trade_price: events
            .iter()
            .map(|e| if e.7 < 0 { -1 } else { e.7 * TICK })
            .collect(),
    }
}

fn run(
    events: Vec<Ev>,
    ref_bid: i64,
    ref_ask: i64,
    offsets: &[i64],
    lifetime: i64,
) -> crate::tape::FillTable {
    let tape = mk_tape(events);
    build_fill_table(
        &tape,
        &[DEC],
        &[px(ref_bid)],
        &[px(ref_ask)],
        TICK,
        offsets,
        LAT,
        lifetime,
    )
    .unwrap()
}

fn offs() -> Vec<i64> {
    (-2..=2).collect()
}

fn k_of(ft: &crate::tape::FillTable, j: i64) -> usize {
    (j - ft.offsets[0]) as usize
}

#[test]
fn bid_l3_vs_tt_fill() {
    // A(2) + B(1) bid @100 rest before the decision; C @100 joins after.
    let ft = run(
        vec![
            (100, ADD, B, 1, 100, 2, -1, -1),  // A
            (100, ADD, B, 2, 100, 1, -1, -1),  // B
            (2_000, ADD, S, 9, 95, 1, -1, -1), // aggressor sell (same packet)
            (2_000, TRADE, S, 9, 0, 1, 500, 100),
            (2_000, TRADE, B, 1, 0, 1, 500, 100), // passive fill of A: no fill
            (3_000, ADD, B, 3, 100, 1, -1, -1),   // C joins after us
            (4_000, ADD, S, 10, 95, 1, -1, -1),
            (4_000, TRADE, S, 10, 0, 1, 501, 100),
            (4_000, TRADE, B, 3, 0, 1, 501, 100), // passive fill of C: l3 only
            (5_000, ADD, B, 4, 99, 1, -1, -1),    // D @99
            (6_000, ADD, S, 11, 95, 1, -1, -1),
            (6_000, TRADE, S, 11, 0, 1, 502, 99),
            (6_000, TRADE, B, 4, 0, 1, 502, 99), // passive fill at 99: trade-through
        ],
        100,
        101,
        &offs(),
        LIFE,
    );
    let k = k_of(&ft, 0);
    assert_eq!(ft.ahead_at(0, BID, k), 3); // A+B ahead of us
    assert_eq!(ft.fill_l3_at(0, BID, k), 4_000);
    assert_eq!(ft.fill_tt_at(0, BID, k), 6_000);
    assert_eq!(ft.passive_fills, 3);
    assert_eq!(ft.unknown_legs, 0);
}

#[test]
fn cancel_ahead_does_not_fill() {
    let ft = run(
        vec![
            (100, ADD, B, 1, 100, 2, -1, -1),
            (2_000, CANCEL, B, 1, 100, 0, -1, -1),
            (3_000, TRADE, S, 9, 0, 1, 500, 100),
            (3_000, TRADE, B, 1, 0, 1, 500, 100),
        ],
        100,
        101,
        &offs(),
        LIFE,
    );
    assert_eq!(ft.ahead_at(0, BID, k_of(&ft, 0)), 2);
    assert!(ft.fill_l3.iter().all(|&v| v < 0));
    assert!(ft.fill_tt.iter().all(|&v| v < 0));
    assert_eq!(ft.passive_fills, 0);
    assert_eq!(ft.unknown_legs, 2);
}

#[test]
fn join_tie_order_is_ahead() {
    // order added at exactly dec_ts + latency joins the queue BEFORE us
    let ft = run(
        vec![
            (100, ADD, B, 1, 100, 2, -1, -1),
            (DEC + 10, ADD, B, 2, 100, 5, -1, -1), // ts == dec+latency -> ahead
            (2_000, ADD, B, 3, 100, 7, -1, -1),    // strictly after -> behind us
        ],
        100,
        101,
        &offs(),
        LIFE,
    );
    assert_eq!(ft.ahead_at(0, BID, k_of(&ft, 0)), 7); // 2 + 5, not the late 7
}

#[test]
fn lifetime_expiry() {
    let ft = run(
        vec![
            (100, ADD, B, 1, 100, 2, -1, -1),
            (5_000, ADD, B, 3, 100, 1, -1, -1),
            (60_000, ADD, S, 9, 95, 1, -1, -1),
            (60_000, TRADE, S, 9, 0, 1, 500, 100),
            (60_000, TRADE, B, 3, 0, 1, 500, 100),
        ],
        100,
        101,
        &offs(),
        10_000, // end = 1000 + 10 + 10000
    );
    assert_eq!(ft.fill_l3_at(0, BID, k_of(&ft, 0)), -1);
    assert_eq!(ft.fill_tt_at(0, BID, k_of(&ft, 0)), -1);
}

#[test]
fn post_only_invalid_offset() {
    // bid offset +1 -> price 101 >= ref_ask 101: ahead -1, never filled
    let ft = run(
        vec![
            (100, ADD, B, 1, 100, 2, -1, -1),
            (2_000, ADD, B, 2, 101, 1, -1, -1),
            (3_000, ADD, S, 9, 95, 1, -1, -1),
            (3_000, TRADE, S, 9, 0, 1, 500, 101),
            (3_000, TRADE, B, 2, 0, 1, 500, 101),
        ],
        100,
        101,
        &offs(),
        LIFE,
    );
    assert_eq!(ft.ahead_at(0, BID, k_of(&ft, 1)), -1);
    assert_eq!(ft.fill_l3_at(0, BID, k_of(&ft, 1)), -1);
    assert_eq!(ft.fill_tt_at(0, BID, k_of(&ft, 1)), -1);
}

#[test]
fn passive_leg_price_match_beats_earlier_add() {
    // resting-price == trade-price wins over the earlier-added leg
    let ft = run(
        vec![
            (100, ADD, B, 1, 100, 2, -1, -1),
            (200, ADD, S, 5, 95, 1, -1, -1), // X: ask @95, added early
            (3_000, ADD, B, 6, 100, 1, -1, -1), // Y: bid @100, added after join
            (4_000, TRADE, S, 5, 0, 1, 500, 100), // X leg: price mismatch
            (4_000, TRADE, B, 6, 0, 1, 500, 100), // Y leg: match -> passive
        ],
        100,
        101,
        &offs(),
        LIFE,
    );
    assert_eq!(ft.fill_l3_at(0, BID, k_of(&ft, 0)), 4_000);
    assert_eq!(ft.passive_fills, 1);
}

#[test]
fn lone_leg_same_packet_not_passive() {
    let ft = run(
        vec![
            (100, ADD, B, 1, 100, 2, -1, -1),
            (3_000, ADD, B, 7, 100, 1, -1, -1), // added in same packet as trade
            (3_000, TRADE, B, 7, 0, 1, 500, 100),
        ],
        100,
        101,
        &offs(),
        LIFE,
    );
    assert_eq!(ft.passive_fills, 0);
    assert_eq!(ft.fill_l3_at(0, BID, k_of(&ft, 0)), -1);
}

#[test]
fn ask_side_mirror() {
    let ft = run(
        vec![
            (100, ADD, S, 1, 101, 2, -1, -1),
            (100, ADD, S, 2, 101, 1, -1, -1),
            (2_000, ADD, B, 9, 105, 1, -1, -1),
            (2_000, TRADE, B, 9, 0, 1, 500, 101),
            (2_000, TRADE, S, 1, 0, 1, 500, 101),
            (3_000, ADD, S, 3, 101, 1, -1, -1),
            (4_000, ADD, B, 10, 105, 1, -1, -1),
            (4_000, TRADE, B, 10, 0, 1, 501, 101),
            (4_000, TRADE, S, 3, 0, 1, 501, 101),
            (5_000, ADD, S, 4, 102, 1, -1, -1),
            (6_000, ADD, B, 11, 105, 1, -1, -1),
            (6_000, TRADE, B, 11, 0, 1, 502, 102),
            (6_000, TRADE, S, 4, 0, 1, 502, 102),
        ],
        100,
        101,
        &offs(),
        LIFE,
    );
    let k = k_of(&ft, 0);
    assert_eq!(ft.ahead_at(0, ASK, k), 3);
    assert_eq!(ft.fill_l3_at(0, ASK, k), 4_000);
    assert_eq!(ft.fill_tt_at(0, ASK, k), 6_000);
}

#[test]
fn inside_spread_quote_trade_through() {
    // spread 2 ticks (100/102); our bid at offset +1 -> 101 inside the spread
    let ft = run(
        vec![
            (100, ADD, B, 1, 100, 2, -1, -1),
            (2_000, ADD, S, 9, 95, 1, -1, -1),
            (2_000, TRADE, S, 9, 0, 1, 500, 100),
            (2_000, TRADE, B, 1, 0, 1, 500, 100), // passive fill at 100 < 101
        ],
        100,
        102,
        &offs(),
        LIFE,
    );
    let k = k_of(&ft, 1);
    assert_eq!(ft.ahead_at(0, BID, k), 0); // nothing ahead inside spread
    assert_eq!(ft.fill_l3_at(0, BID, k), 2_000); // trade-through fills us
    assert_eq!(ft.fill_tt_at(0, BID, k), 2_000);
}

// ---------- MidPath ----------

#[test]
fn midpath_segment_censoring() {
    // two tradable segments split by a non-tradable gap; mid nulled on invalid book
    let ts = vec![1, 2, 3, 4, 5, 6];
    let mid = vec![10.0, 11.0, f64::NAN, 12.0, 13.0, 14.0];
    let tradable = vec![true, true, false, false, true, true];
    let phase = vec!["a".to_string(); 6];
    let valid = vec![true, true, true, true, true, true];
    let mp = MidPath::from_packets(ts.clone(), mid, &tradable, &phase, Some(&valid));
    // seg ids: [0,0,1,1,2,2]
    assert_eq!(seg_ids(&tradable, &phase), vec![0, 0, 1, 1, 2, 2]);
    // seg_end: packets 0,1 -> ts[1]=2; packets 2,3 non-tradable -> -1; 4,5 -> 6
    assert_eq!(mp.seg_end, vec![2, 2, -1, -1, 6, 6]);
    // at(1, 0) -> mid[0]=10; at(1,1) -> target 2 -> mid[1]=11
    assert_eq!(mp.at(1, 0), 10.0);
    assert_eq!(mp.at(1, 1), 11.0);
    // at(1,2) -> target 3 lands in non-tradable segment? target 3 <= seg_end 2? no -> nan
    assert!(mp.at(1, 2).is_nan());
    // non-tradable packet: at(3,1) -> i=2, seg_end=-1 -> nan
    assert!(mp.at(3, 1).is_nan());
    // segment 2: at(5,1) -> mid[5]=14; beyond end -> nan
    assert_eq!(mp.at(5, 1), 14.0);
    assert!(mp.at(5, 2).is_nan());
    // t < 0 (no fill) -> nan
    assert!(mp.at(-1, 0).is_nan());
    // mid nan preserved: mid[2] was nan but non-tradable anyway
    let mid2 = vec![10.0, 11.0, 12.0, 12.5, 13.0, 14.0];
    let valid2 = vec![true, true, true, false, true, true];
    let mp2 = MidPath::from_packets(ts.clone(), mid2, &tradable, &phase, Some(&valid2));
    assert!(mp2.mid[3].is_nan()); // invalid book -> mid nulled
}

#[test]
fn family_prefix() {
    assert_eq!(family("SiH6"), "Si");
    assert_eq!(family("SiM6"), "Si");
    assert_eq!(family("SiU6"), "Si");
    assert_eq!(family("USDRUBF"), "USDRUBF");
    assert_eq!(family("BRH5"), "BR");
}
