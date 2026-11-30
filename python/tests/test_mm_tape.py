"""Synthetic-tape tests for mm.tape.build_fill_table (L3 replay semantics)."""
import numpy as np
import pytest

from conftest import MM_TICK, mk_tape
from qr_pipe.mm.tape import ADD, ASK, BID, CANCEL, TRADE, build_fill_table

LAT = 10          # latency_ns
LIFE = 50_000     # lifetime_ns
DEC = 1_000       # decision ts


def _run(events, dec_ts=(DEC,), ref_bid=100, ref_ask=101, offsets=range(-2, 3),
         latency=LAT, lifetime=LIFE):
    tape = mk_tape(events)
    dec = np.array(dec_ts, np.int64)
    rb = np.full(len(dec), ref_bid * MM_TICK, np.int64)
    ra = np.full(len(dec), ref_ask * MM_TICK, np.int64)
    return build_fill_table(tape, dec, rb, ra, MM_TICK, offsets=offsets,
                            latency_ns=latency, lifetime_ns=lifetime)


def k_of(ft, j):
    return int(j - ft.offsets[0])


def test_bid_l3_vs_tt_fill():
    # A(2) + B(1) bid @100 rest before the decision; C @100 joins after.
    ft = _run([
        (100, ADD, "B", 1, 100, 2, -1, -1),          # A
        (100, ADD, "B", 2, 100, 1, -1, -1),          # B
        (2_000, ADD, "S", 9, 95, 1, -1, -1),          # aggressor sell (same packet)
        (2_000, TRADE, "S", 9, 0, 1, 500, 100),
        (2_000, TRADE, "B", 1, 0, 1, 500, 100),       # passive fill of A: no fill
        (3_000, ADD, "B", 3, 100, 1, -1, -1),          # C joins after us
        (4_000, ADD, "S", 10, 95, 1, -1, -1),
        (4_000, TRADE, "S", 10, 0, 1, 501, 100),
        (4_000, TRADE, "B", 3, 0, 1, 501, 100),       # passive fill of C: l3 only
        (5_000, ADD, "B", 4, 99, 1, -1, -1),           # D @99
        (6_000, ADD, "S", 11, 95, 1, -1, -1),
        (6_000, TRADE, "S", 11, 0, 1, 502, 99),
        (6_000, TRADE, "B", 4, 0, 1, 502, 99),        # passive fill at 99: trade-through
    ])
    k = k_of(ft, 0)
    assert ft.ahead[0, BID, k] == 3                     # A+B ahead of us
    assert ft.fill_l3[0, BID, k] == 4_000               # C filled after join
    assert ft.fill_tt[0, BID, k] == 6_000               # trade-through at 99
    assert ft.passive_fills == 3
    assert ft.unknown_legs == 0


def test_cancel_ahead_does_not_fill():
    ft = _run([
        (100, ADD, "B", 1, 100, 2, -1, -1),
        (2_000, CANCEL, "B", 1, 100, 0, -1, -1),
        (3_000, TRADE, "S", 9, 0, 1, 500, 100),         # legs on dead orders: unknown
        (3_000, TRADE, "B", 1, 0, 1, 500, 100),
    ])
    assert ft.ahead[0, BID, k_of(ft, 0)] == 2
    assert (ft.fill_l3 < 0).all() and (ft.fill_tt < 0).all()
    assert ft.passive_fills == 0
    assert ft.unknown_legs == 2                          # both legs unknown/dead


def test_join_tie_order_is_ahead():
    # order added at exactly dec_ts + latency joins the queue BEFORE us
    ft = _run([
        (100, ADD, "B", 1, 100, 2, -1, -1),
        (DEC + 10, ADD, "B", 2, 100, 5, -1, -1),       # ts == dec+latency -> ahead
        (2_000, ADD, "B", 3, 100, 7, -1, -1),           # strictly after -> behind us
    ])
    assert ft.ahead[0, BID, k_of(ft, 0)] == 7           # 2 + 5, not the late 7


def test_lifetime_expiry():
    ft = _run([
        (100, ADD, "B", 1, 100, 2, -1, -1),
        (5_000, ADD, "B", 3, 100, 1, -1, -1),
        (60_000, ADD, "S", 9, 95, 1, -1, -1),          # fill after dec+lat+life
        (60_000, TRADE, "S", 9, 0, 1, 500, 100),
        (60_000, TRADE, "B", 3, 0, 1, 500, 100),
    ], lifetime=10_000)                                  # end = 1000+10+10000
    assert ft.fill_l3[0, BID, k_of(ft, 0)] == -1
    assert ft.fill_tt[0, BID, k_of(ft, 0)] == -1


def test_post_only_invalid_offset():
    # bid offset +1 makes price 101 >= ref_ask 101 -> ahead -1, never filled
    ft = _run([
        (100, ADD, "B", 1, 100, 2, -1, -1),
        (2_000, ADD, "B", 2, 101, 1, -1, -1),
        (3_000, ADD, "S", 9, 95, 1, -1, -1),
        (3_000, TRADE, "S", 9, 0, 1, 500, 101),
        (3_000, TRADE, "B", 2, 0, 1, 500, 101),
    ])
    assert ft.ahead[0, BID, k_of(ft, 1)] == -1
    assert ft.fill_l3[0, BID, k_of(ft, 1)] == -1
    assert ft.fill_tt[0, BID, k_of(ft, 1)] == -1


def test_passive_leg_price_match_beats_earlier_add():
    # resting-price==trade-price wins over the earlier-added leg
    ft = _run([
        (100, ADD, "B", 1, 100, 2, -1, -1),             # our level's queue
        (200, ADD, "S", 5, 95, 1, -1, -1),              # X: ask @95, added early
        (3_000, ADD, "B", 6, 100, 1, -1, -1),           # Y: bid @100, added after join
        (4_000, TRADE, "S", 5, 0, 1, 500, 100),         # X leg: price mismatch
        (4_000, TRADE, "B", 6, 0, 1, 500, 100),         # Y leg: match -> passive
    ])
    assert ft.fill_l3[0, BID, k_of(ft, 0)] == 4_000     # Y's fill credited at l3
    assert ft.passive_fills == 1


def test_lone_leg_same_packet_not_passive():
    ft = _run([
        (100, ADD, "B", 1, 100, 2, -1, -1),
        (3_000, ADD, "B", 7, 100, 1, -1, -1),           # added in same packet as trade
        (3_000, TRADE, "B", 7, 0, 1, 500, 100),         # single leg, not paired
    ])
    assert ft.passive_fills == 0                        # same-packet add not passive
    assert ft.fill_l3[0, BID, k_of(ft, 0)] == -1


def test_ask_side_mirror():
    ft = _run([
        (100, ADD, "S", 1, 101, 2, -1, -1),             # resting asks A(2)+B(1) @101
        (100, ADD, "S", 2, 101, 1, -1, -1),
        (2_000, ADD, "B", 9, 105, 1, -1, -1),           # aggressor buy
        (2_000, TRADE, "B", 9, 0, 1, 500, 101),
        (2_000, TRADE, "S", 1, 0, 1, 500, 101),         # passive fill of A: no fill
        (3_000, ADD, "S", 3, 101, 1, -1, -1),           # C joins after
        (4_000, ADD, "B", 10, 105, 1, -1, -1),
        (4_000, TRADE, "B", 10, 0, 1, 501, 101),
        (4_000, TRADE, "S", 3, 0, 1, 501, 101),         # passive fill of C: l3
        (5_000, ADD, "S", 4, 102, 1, -1, -1),           # D @102
        (6_000, ADD, "B", 11, 105, 1, -1, -1),
        (6_000, TRADE, "B", 11, 0, 1, 502, 102),
        (6_000, TRADE, "S", 4, 0, 1, 502, 102),         # fill at 102 > our ask: tt
    ])
    k = k_of(ft, 0)
    assert ft.ahead[0, ASK, k] == 3
    assert ft.fill_l3[0, ASK, k] == 4_000
    assert ft.fill_tt[0, ASK, k] == 6_000


def test_inside_spread_quote_trade_through():
    # spread 2 ticks (100/102); our bid at offset +1 -> 101 inside the spread
    ft = _run([
        (100, ADD, "B", 1, 100, 2, -1, -1),             # E @100 resting
        (2_000, ADD, "S", 9, 95, 1, -1, -1),
        (2_000, TRADE, "S", 9, 0, 1, 500, 100),
        (2_000, TRADE, "B", 1, 0, 1, 500, 100),         # passive fill at 100 < 101
    ], ref_bid=100, ref_ask=102)
    k = k_of(ft, 1)
    assert ft.ahead[0, BID, k] == 0                     # nothing ahead inside spread
    assert ft.fill_l3[0, BID, k] == 2_000               # trade-through fills us
    assert ft.fill_tt[0, BID, k] == 2_000
