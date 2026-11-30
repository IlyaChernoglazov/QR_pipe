"""L3 fill tape for hypothetical passive quotes (independent of any fair value).

One symbol-day of raw_events is replayed once. For every decision time and
every price offset from the same-side touch we record the queue ahead at
join and the first fill time under two models:

- ``tt`` (trade-through): a resting order of the other participants on our
  side traded at a strictly worse price than ours (bid: lower, ask: higher).
- ``l3`` (FIFO queue): trade-through, or a resting order at exactly our price
  that joined the queue *after* us was filled (so the aggressor passed us).

Semantics (no market impact, one lot, price-time priority):

- Our order joins after every event with ``ts <= dec_ts + latency`` (the
  conservative side of a same-millisecond tie) and lives ``lifetime`` ns.
- Bid price = ref_bid + j * tick, ask price = ref_ask - j * tick; positive j
  is more aggressive. Prices that would cross ``ref_ask``/``ref_bid`` at the
  decision (post-only reject) are invalid: ahead = -1, no fill.
- The passive leg of a two-leg trade with both orders known is the leg whose
  resting price equals the trade price (ties: the earlier-added order); if only one leg's order is known it is passive
  only if that order was added in an earlier timestamp packet. Unknown
  orders (never added) are ignored, so hidden liquidity never creates a
  fill at our price.
- Market orders (price <= 0) are not placed in the book.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, types
from numba.typed import Dict

PRICE_SCALE = 100_000_000
ADD, CANCEL, TRADE = 1, 0, 2
BID, ASK = 0, 1


@dataclass(frozen=True)
class RawTape:
    """Arrays of one symbol-day in seq order (prices scaled by 1e8)."""

    ts: np.ndarray  # int64 ns
    action: np.ndarray  # int32
    side: np.ndarray  # int8: 0 bid, 1 ask, -1 unknown
    order_id: np.ndarray  # int64 (uint64 bits)
    price: np.ndarray  # int64
    volume: np.ndarray  # int64
    trade_id: np.ndarray  # int64, -1 when null
    trade_price: np.ndarray  # int64, -1 when null

    @classmethod
    def from_arrow(cls, table) -> "RawTape":
        """``table``: pyarrow Table with raw_events columns for ONE symbol, seq-sorted."""
        import pyarrow.compute as pc

        if table.num_rows > 1:
            seq = table["seq"].to_numpy()
            if not (np.diff(seq.astype(np.int64)) > 0).all():
                raise ValueError("raw events must be strictly seq-ordered for one symbol")
        side = table["side"].to_numpy(zero_copy_only=False).astype("U1")
        trade_id = table["trade_id"].cast("int64", safe=False)
        return cls(
            ts=table["ts_ns"].cast("int64").to_numpy(),
            action=table["action"].to_numpy().astype(np.int32),
            side=np.where(side == "B", BID, np.where(side == "S", ASK, -1)).astype(np.int8),
            order_id=table["order_id"].to_numpy().view(np.int64),
            price=table["price"].to_numpy().astype(np.int64),
            volume=table["volume"].to_numpy().astype(np.int64),
            trade_id=pc.fill_null(trade_id, -1).to_numpy().astype(np.int64),
            trade_price=pc.fill_null(table["trade_price"], -1).to_numpy().astype(np.int64),
        )


@dataclass(frozen=True)
class FillTable:
    dec_ts: np.ndarray  # int64 [n]
    join_idx: np.ndarray  # int64 [n] first event index after the join point
    offsets: np.ndarray  # int64 [k], contiguous ascending
    ahead: np.ndarray  # int64 [n, 2, k] lots ahead at join, -1 invalid price
    fill_tt: np.ndarray  # int64 [n, 2, k] absolute fill ts, -1 none
    fill_l3: np.ndarray  # int64 [n, 2, k] absolute fill ts, -1 none
    passive_fills: int  # passive legs recognised (diagnostics)
    unknown_legs: int  # trade legs on never-added orders (diagnostics)


@njit(cache=True)
def _replay(ts, action, side, oid, price, volume, trade_id, trade_price, join_idx, ref_bid, ref_ask, tick, offsets):
    n = ts.shape[0]
    nd = join_idx.shape[0]
    nk = offsets.shape[0]
    slot_of = Dict.empty(key_type=types.int64, value_type=types.int64)
    level = Dict.empty(key_type=types.int64, value_type=types.int64)
    o_side = np.empty(n, np.int64)
    o_price = np.empty(n, np.int64)
    o_rem = np.empty(n, np.int64)
    o_add = np.empty(n, np.int64)
    nslots = 0
    ahead = np.full((nd, 2, nk), -1, np.int64)
    pf_idx = np.empty(n, np.int64)
    pf_ts = np.empty(n, np.int64)
    pf_side = np.empty(n, np.int64)
    pf_price = np.empty(n, np.int64)
    pf_add = np.empty(n, np.int64)
    npf = 0
    unknown = 0
    dptr = 0
    pkt_start = 0
    e = 0
    while e <= n:
        while dptr < nd and join_idx[dptr] == e:
            for k in range(nk):
                pb = ref_bid[dptr] + offsets[k] * tick
                if pb > 0 and pb < ref_ask[dptr]:
                    ahead[dptr, BID, k] = level.get(pb * 2 + BID, 0)
                pa = ref_ask[dptr] - offsets[k] * tick
                if pa > 0 and pa > ref_bid[dptr]:
                    ahead[dptr, ASK, k] = level.get(pa * 2 + ASK, 0)
            dptr += 1
        if e == n:
            break
        if e == 0 or ts[e] != ts[e - 1]:
            pkt_start = e
        a = action[e]
        if a == ADD:
            s = side[e]
            if price[e] > 0 and volume[e] > 0 and (s == BID or s == ASK):
                o = oid[e]
                if o in slot_of:
                    old = slot_of[o]
                    if o_rem[old] > 0:
                        key = o_price[old] * 2 + o_side[old]
                        level[key] = level.get(key, 0) - o_rem[old]
                        if level[key] <= 0:
                            del level[key]
                slot = nslots
                nslots += 1
                slot_of[o] = slot
                o_side[slot] = s
                o_price[slot] = price[e]
                o_rem[slot] = volume[e]
                o_add[slot] = e
                key = price[e] * 2 + s
                level[key] = level.get(key, 0) + volume[e]
            e += 1
        elif a == CANCEL:
            o = oid[e]
            if o in slot_of:
                slot = slot_of[o]
                if o_rem[slot] > 0:
                    key = o_price[slot] * 2 + o_side[slot]
                    level[key] = level.get(key, 0) - o_rem[slot]
                    if level[key] <= 0:
                        del level[key]
                del slot_of[o]
            e += 1
        elif a == TRADE:
            paired = e + 1 < n and action[e + 1] == TRADE and trade_id[e + 1] == trade_id[e] and trade_id[e] >= 0
            last = e + 1 if paired else e
            # identify passive leg
            passive = -1
            best_add = n + 1
            best_match = False
            nknown = 0
            for leg in range(e, last + 1):
                o = oid[leg]
                if o in slot_of:
                    nknown += 1
                    sl = slot_of[o]
                    match = o_price[sl] == trade_price[leg]
                    if (match and not best_match) or (match == best_match and o_add[sl] < best_add):
                        best_add = o_add[sl]
                        best_match = match
                        passive = leg
                else:
                    unknown += 1
            if passive >= 0 and nknown < 2 and best_add >= pkt_start:
                passive = -1
            for leg in range(e, last + 1):
                o = oid[leg]
                if o not in slot_of:
                    continue
                sl = slot_of[o]
                applied = min(volume[leg], o_rem[sl])
                if leg == passive and applied > 0:
                    pf_idx[npf] = leg
                    pf_ts[npf] = ts[leg]
                    pf_side[npf] = o_side[sl]
                    pf_price[npf] = o_price[sl]
                    pf_add[npf] = o_add[sl]
                    npf += 1
                if applied > 0:
                    o_rem[sl] -= applied
                    key = o_price[sl] * 2 + o_side[sl]
                    level[key] = level.get(key, 0) - applied
                    if level[key] <= 0:
                        del level[key]
                if o_rem[sl] <= 0:
                    del slot_of[o]
            e = last + 1
        else:
            e += 1
    return ahead, pf_idx[:npf], pf_ts[:npf], pf_side[:npf], pf_price[:npf], pf_add[:npf], unknown


@njit(cache=True)
def _fills(join_idx, end_ts, ref_bid, ref_ask, tick, offsets, ahead, pf_idx, pf_ts, pf_side, pf_price, pf_add):
    nd = join_idx.shape[0]
    nk = offsets.shape[0]
    tt = np.full((nd, 2, nk), -1, np.int64)
    l3 = np.full((nd, 2, nk), -1, np.int64)
    npf = pf_idx.shape[0]
    for d in range(nd):
        r = np.searchsorted(pf_idx, join_idx[d])
        remaining = 0
        for s in range(2):
            for k in range(nk):
                if ahead[d, s, k] >= 0:
                    remaining += 2
        while r < npf and pf_ts[r] <= end_ts[d] and remaining > 0:
            s = pf_side[r]
            p = pf_price[r]
            for k in range(nk):
                if ahead[d, s, k] < 0:
                    continue
                if s == BID:
                    q = ref_bid[d] + offsets[k] * tick
                    through = p < q
                else:
                    q = ref_ask[d] - offsets[k] * tick
                    through = p > q
                if through and tt[d, s, k] < 0:
                    tt[d, s, k] = pf_ts[r]
                    remaining -= 1
                if l3[d, s, k] < 0 and (through or (p == q and pf_add[r] >= join_idx[d])):
                    l3[d, s, k] = pf_ts[r]
                    remaining -= 1
            r += 1
    return tt, l3


def build_fill_table(
    tape: RawTape,
    dec_ts: np.ndarray,
    ref_bid: np.ndarray,
    ref_ask: np.ndarray,
    tick: int,
    offsets=range(-5, 4),
    latency_ns: int = 1_000_000,
    lifetime_ns: int = 1_000_000_000,
) -> FillTable:
    """Fill table for decisions at ``dec_ts`` with touch prices ``ref_bid/ref_ask``.

    ``tick``, ``ref_bid`` and ``ref_ask`` are scaled int64 prices (x1e8); decisions
    must be ascending and have a valid two-sided book (ref_bid < ref_ask).
    """
    dec_ts = np.ascontiguousarray(dec_ts, np.int64)
    ref_bid = np.ascontiguousarray(ref_bid, np.int64)
    ref_ask = np.ascontiguousarray(ref_ask, np.int64)
    offsets = np.asarray(list(offsets), np.int64)
    if len(dec_ts) > 1 and (np.diff(dec_ts) < 0).any():
        raise ValueError("decision times must be ascending")
    if not (ref_bid < ref_ask).all():
        raise ValueError("decisions need a valid two-sided book (ref_bid < ref_ask)")
    if len(offsets) == 0 or (np.diff(offsets) != 1).any():
        raise ValueError("offsets must be a contiguous ascending integer range")
    if int(tick) <= 0:
        raise ValueError("tick must be a positive scaled integer")
    join_idx = np.searchsorted(tape.ts, dec_ts + latency_ns, side="right").astype(np.int64)
    ahead, pf_idx, pf_ts, pf_side, pf_price, pf_add, unknown = _replay(
        tape.ts, tape.action, tape.side.astype(np.int64), tape.order_id, tape.price,
        tape.volume, tape.trade_id, tape.trade_price, join_idx, ref_bid, ref_ask, np.int64(tick), offsets,
    )
    end_ts = dec_ts + latency_ns + lifetime_ns
    tt, l3 = _fills(join_idx, end_ts, ref_bid, ref_ask, np.int64(tick), offsets, ahead,
                    pf_idx, pf_ts, pf_side, pf_price, pf_add)
    return FillTable(dec_ts, join_idx, offsets, ahead, tt, l3, int(len(pf_idx)), int(unknown))
