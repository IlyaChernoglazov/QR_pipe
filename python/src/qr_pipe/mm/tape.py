"""Raw tape access for one symbol-day (seq-ordered raw_events)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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

    def subset(self, mask: np.ndarray) -> "RawTape":
        """Row subset by a boolean mask (seq order preserved)."""
        return RawTape(
            ts=self.ts[mask], action=self.action[mask],
            side=self.side[mask], order_id=self.order_id[mask],
            price=self.price[mask], volume=self.volume[mask],
            trade_id=self.trade_id[mask], trade_price=self.trade_price[mask],
        )
