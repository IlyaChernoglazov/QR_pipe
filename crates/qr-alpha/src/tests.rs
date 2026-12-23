use super::*;

const P: i64 = PRICE_SCALE; // x1e8 price scale

fn tape() -> Vec<Event> {
    let mut e = Vec::new();
    let mut seq = 0u64;
    let mut push = |ts, oid, side, action, px, vol, tid, tpx| {
        seq += 1;
        e.push(ev(seq, ts, oid, side, action, px, vol, tid, tpx));
    };
    // packet t=1000: book build — bids 99 x10, asks 100x2 / 101x3 / 102x5
    push(1000, 20, 'B', 1, 99 * P, 10, None, None);
    push(1000, 12, 'S', 1, 100 * P, 2, None, None);
    push(1000, 11, 'S', 1, 101 * P, 3, None, None);
    push(1000, 10, 'S', 1, 102 * P, 5, None, None);
    // packet t=2000: buy sweep over 2 ask levels by aggressor order 100
    // (fx style: one trade_id per match, same aggressor order id)
    push(2000, 100, 'B', 2, 0, 2, Some(1), Some(100 * P));
    push(2000, 12, 'S', 2, 0, 2, Some(1), Some(100 * P));
    push(2000, 100, 'B', 2, 0, 3, Some(2), Some(101 * P));
    push(2000, 11, 'S', 2, 0, 3, Some(2), Some(101 * P));
    e
}

#[test]
fn multi_level_sweep() -> Result<()> {
    let (events, summary) = run_tape("SYM", "fx", &tape())?;
    assert_eq!(events.len(), 1);
    let r = &events[0];
    assert_eq!(r.symbol, "SYM");
    assert_eq!(r.ts_ns, 2000);
    assert_eq!(r.side, 1);
    assert_eq!(r.aggr_order_id, 100);
    assert_eq!(r.qty, 5);
    assert_eq!(r.n_trades, 2);
    assert_eq!(r.n_makers, 2);
    assert_eq!(r.levels, 2);
    assert_eq!(r.levels_cleared, 2);
    assert_eq!(r.px_first, Some(100 * P));
    assert_eq!(r.px_last, Some(101 * P));
    assert!((r.vwap.unwrap() - 100.6).abs() < 1e-9);
    // pre-packet book
    assert_eq!(r.bid_px, Some(99 * P));
    assert_eq!(r.bid_qty, Some(10));
    assert_eq!(r.ask_px, Some(100 * P));
    assert_eq!(r.ask_qty, Some(2));
    assert_eq!(r.opp_qty, [2, 3, 5, 0, 0]);
    assert_eq!(r.opp_px_l5, None);
    // post-packet book: only the 102 ask level remains
    assert_eq!(r.ask_px_post, Some(102 * P));
    assert_eq!(r.ask_qty_post, Some(5));
    assert_eq!(r.bid_px_post, Some(99 * P));
    assert_eq!(r.rest_qty, 0);
    assert_eq!(r.phase, "unknown");
    assert!(!r.tradable);
    assert_eq!(summary.n_trades, 2);
    assert_eq!(summary.n_trades_unknown, 0);
    assert_eq!(summary.buy_aggr_qty, 5);
    assert_eq!(summary.sell_aggr_qty, 0);
    assert_eq!(summary.n_events, 1);
    assert_eq!(summary.n_packets, 2);
    Ok(())
}

#[test]
fn two_aggressors_one_packet() -> Result<()> {
    let mut e = Vec::new();
    let mut seq = 0u64;
    let mut push = |ts, oid, side, action, px, vol, tid, tpx| {
        seq += 1;
        e.push(ev(seq, ts, oid, side, action, px, vol, tid, tpx));
    };
    push(1000, 20, 'B', 1, 99 * P, 10, None, None);
    push(1000, 12, 'S', 1, 100 * P, 2, None, None);
    // same packet: buy aggr 100 lifts 2 @100; sell aggr 200 hits bid 4 @99
    push(2000, 100, 'B', 2, 0, 2, Some(1), Some(100 * P));
    push(2000, 12, 'S', 2, 0, 2, Some(1), Some(100 * P));
    push(2000, 200, 'S', 2, 0, 4, Some(2), Some(99 * P));
    push(2000, 20, 'B', 2, 0, 4, Some(2), Some(99 * P));
    let (events, summary) = run_tape("SYM", "fx", &e)?;
    assert_eq!(events.len(), 2);
    // deterministic order inside the packet: sorted by first leg seq
    assert!(events[0].seq < events[1].seq);
    assert_eq!(events[0].side, 1);
    assert_eq!(events[1].side, -1);
    let buy = events.iter().find(|r| r.side == 1).unwrap();
    let sell = events.iter().find(|r| r.side == -1).unwrap();
    assert_eq!(buy.aggr_order_id, 100);
    assert_eq!(buy.qty, 2);
    assert_eq!(sell.aggr_order_id, 200);
    assert_eq!(sell.qty, 4);
    assert_eq!(summary.n_events, 2);
    assert_eq!(summary.buy_aggr_qty, 2);
    assert_eq!(summary.sell_aggr_qty, 4);
    Ok(())
}

#[test]
fn resting_aggressor_partial_fill() -> Result<()> {
    let mut e = Vec::new();
    let mut seq = 0u64;
    let mut push = |ts, oid, side, action, px, vol, tid, tpx| {
        seq += 1;
        e.push(ev(seq, ts, oid, side, action, px, vol, tid, tpx));
    };
    push(1000, 12, 'S', 1, 100 * P, 2, None, None);
    push(1000, 11, 'S', 1, 101 * P, 3, None, None);
    // aggressive limit buy oid=300 for 10 @100: fills 2, rests 8
    push(2000, 300, 'B', 1, 100 * P, 10, None, None);
    push(2000, 300, 'B', 2, 0, 2, Some(1), Some(100 * P));
    push(2000, 12, 'S', 2, 0, 2, Some(1), Some(100 * P));
    let (events, summary) = run_tape("SYM", "fx", &e)?;
    assert_eq!(events.len(), 1);
    let r = &events[0];
    assert_eq!(r.aggr_order_id, 300);
    assert_eq!(r.qty, 2);
    assert_eq!(r.rest_qty, 8);
    // the new resting 8 @100 is the post-packet best ask-side? no: it's a bid
    assert_eq!(r.bid_px_post, Some(100 * P));
    assert_eq!(r.bid_qty_post, Some(8));
    assert_eq!(r.ask_px_post, Some(101 * P));
    assert_eq!(summary.buy_aggr_qty, 2);
    Ok(())
}

#[test]
fn undecidable_aggressor_counted() -> Result<()> {
    let mut e = Vec::new();
    let mut seq = 0u64;
    let mut push = |ts, oid, side, action, px, vol, tid, tpx| {
        seq += 1;
        e.push(ev(seq, ts, oid, side, action, px, vol, tid, tpx));
    };
    push(1000, 12, 'S', 1, 100 * P, 2, None, None);
    // a trade row with a single leg: aggressor undecidable
    push(2000, 12, 'S', 2, 0, 2, Some(7), Some(100 * P));
    // plus a normal decidable match in the same packet
    push(2000, 100, 'B', 2, 0, 1, Some(8), Some(100 * P));
    push(2000, 12, 'S', 2, 0, 1, Some(8), Some(100 * P));
    let (events, summary) = run_tape("SYM", "fx", &e)?;
    assert_eq!(events.len(), 1);
    assert_eq!(summary.n_trades, 2);
    assert_eq!(summary.n_trades_unknown, 1);
    assert_eq!(summary.unknown_aggr_qty, 2);
    assert_eq!(summary.buy_aggr_qty, 1);
    Ok(())
}

#[test]
fn packet_boundaries_book() -> Result<()> {
    // pre-book of packet 2 must see packet 1's mutations, not earlier state
    let mut e = Vec::new();
    let mut seq = 0u64;
    let mut push = |ts, oid, side, action, px, vol, tid, tpx| {
        seq += 1;
        e.push(ev(seq, ts, oid, side, action, px, vol, tid, tpx));
    };
    push(1000, 12, 'S', 1, 100 * P, 2, None, None);
    // packet 2 adds a better ask 99
    push(2000, 13, 'S', 1, 99 * P, 4, None, None);
    // packet 3 sweeps it
    push(3000, 100, 'B', 2, 0, 4, Some(1), Some(99 * P));
    push(3000, 13, 'S', 2, 0, 4, Some(1), Some(99 * P));
    let (events, _s) = run_tape("SYM", "fx", &e)?;
    assert_eq!(events.len(), 1);
    let r = &events[0];
    assert_eq!(r.ask_px, Some(99 * P));
    assert_eq!(r.ask_qty, Some(4));
    assert_eq!(r.opp_qty, [4, 2, 0, 0, 0]);
    assert_eq!(r.ask_px_post, Some(100 * P));
    assert_eq!(r.levels_cleared, 1);
    Ok(())
}
