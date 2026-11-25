"""N-leg basket arbitrage: qr-sim `basket` configs and independent verification.

Everything here re-derives what the Rust strategy/engine computed from the separately
reconstructed `top_of_book` dataset, so notebooks can assert agreement instead of trusting
the simulator. Prices are in quote units (fixed-point / 1e8), timestamps are epoch ns.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from .sim import Run, load_run
from .sim import run as run_sim

PRICE_SCALE = 100_000_000
_MSK_NS = 3 * 3600 * 10**9


def msk_ns(day: str, clock: str) -> int:
    """Epoch ns of an MSK (UTC+3) wall-clock time on a civil date."""
    h, m, s = clock.split(":")
    base = int(np.datetime64(f"{day}T00:00:00", "ns").astype(np.int64)) - _MSK_NS
    sec, _, frac = s.partition(".")
    return base + (int(h) * 3600 + int(m) * 60 + int(sec)) * 10**9 + int((frac + "0" * 9)[:9])


def to_msk(col: str = "ts_ns") -> pl.Expr:
    return pl.col(col).cast(pl.Datetime("ns", "UTC")).dt.convert_time_zone("Europe/Moscow")


@dataclass(frozen=True)
class Leg:
    symbol: str
    market: str
    coef: float
    role: str = "hedge"  # "lead" | "hedge"
    style: str = "market"  # "passive" | "market"
    price_mult: float = 1.0
    lot: int = 1  # engine lot multiplier (quote units of notional per source lot per price unit)
    qty_step: int = 1
    currency: str = "RUB"
    clip: int | None = None
    max_position: int | None = None


@dataclass
class Basket:
    legs: list[Leg]
    size: int
    transform: str = "linear"
    offset: float = 0.0
    rate_symbols: dict[str, str] = field(default_factory=dict)  # symbol -> market (data only)
    fx_rates: dict[str, dict] = field(default_factory=dict)  # ccy -> {"symbol"/"constant", "mult"}

    def __post_init__(self):
        if sum(leg.role == "lead" for leg in self.legs) != 1:
            raise ValueError("exactly one lead leg required")
        if self.transform not in ("linear", "log"):
            raise ValueError("transform must be linear or log")

    @property
    def lead(self) -> Leg:
        return next(leg for leg in self.legs if leg.role == "lead")

    def symbols(self) -> list[str]:
        return [leg.symbol for leg in self.legs] + list(self.rate_symbols)

    def markets(self) -> dict[str, str]:
        return {leg.symbol: leg.market for leg in self.legs} | dict(self.rate_symbols)

    def config(
        self,
        *,
        store: str | Path,
        start: str,
        end: str,
        calendar: str | Path,
        section_map: str | Path,
        mode: dict,
        out: str | Path | None = None,
        order_latency_ns: int = 1_000_000,
        cancel_latency_ns: int | None = None,
        fees: dict | None = None,
        flatten: str = "none",
        bar: str = "1s",
    ) -> dict:
        """qr sim config dict for strategy `basket`; `mode` holds mode + its params."""
        markets = self.markets()
        default = "futures" if "futures" in markets.values() else next(iter(markets.values()))
        max_position, max_order = {}, {}
        for leg in self.legs:
            limit = leg.max_position if leg.max_position is not None else (
                self.size if leg.role == "lead" else None)
            if limit is None:
                raise ValueError(f"max_position required for hedge leg {leg.symbol}")
            max_position[leg.symbol] = limit
            max_order[leg.symbol] = leg.clip if leg.clip is not None else limit
        for symbol in self.rate_symbols:
            max_position[symbol] = max_order[symbol] = 1
        legs = []
        for leg in self.legs:
            item = {"symbol": leg.symbol, "coef": leg.coef, "price_mult": leg.price_mult,
                    "role": leg.role, "style": leg.style}
            if leg.clip is not None:
                item["clip"] = leg.clip
            legs.append(item)
        config = {
            "store": str(store), "out": str(out or store), "market": default,
            "start": start, "end": end, "symbols": self.symbols(), "strategy": "basket",
            "calendar": str(calendar), "section_map": str(section_map),
            "order_latency_ns": order_latency_ns,
            "cancel_latency_ns": order_latency_ns if cancel_latency_ns is None else cancel_latency_ns,
            "flatten": flatten, "bar": bar,
            "symbol_markets": {s: m for s, m in markets.items() if m != default},
            "lot_sizes": {leg.symbol: leg.lot for leg in self.legs if leg.lot != 1},
            "symbol_qty_step": {leg.symbol: leg.qty_step for leg in self.legs if leg.qty_step != 1},
            "symbol_currency": {leg.symbol: leg.currency for leg in self.legs if leg.currency != "RUB"},
            "fx_rates": self.fx_rates,
            "symbol_max_position": max_position,
            "symbol_max_order_qty": max_order,
            "fees": fees or {},
            "params": {"transform": self.transform, "offset": self.offset, "size": self.size,
                       **mode, "legs": legs},
        }
        return {k: v for k, v in config.items() if v != {} or k in ("fees",)}

    def run(self, config: dict) -> Run:
        return load_run(run_sim(config))


# ---------------------------------------------------------------- market data


def bbo(store: str | Path, day: str, symbol: str, market: str) -> pl.DataFrame:
    """Change-only BBO of one symbol with fixed-point prices kept as Int64.

    valid: both sides and bid < ask (strategy mid rule); two_sided: both sides present
    (engine mark rule, used for marks and fx rates).
    """
    df = (pl.scan_parquet(Path(store) / f"top_of_book/market={market}/date={day}/*.parquet")
          .filter(pl.col("symbol") == symbol)
          .select(pl.col("ts_ns").cast(pl.Int64), "bid_px", "ask_px", "bid_qty", "ask_qty",
                  "phase", "tradable")
          .collect().sort("ts_ns"))
    if df.is_empty():
        raise ValueError(f"no top_of_book rows for {symbol} {market} {day}")
    return df.with_columns(
        two_sided=pl.col("bid_px").is_not_null() & pl.col("ask_px").is_not_null(),
    ).with_columns(
        valid=pl.col("two_sided") & (pl.col("bid_px") < pl.col("ask_px")),
        mid=(pl.col("bid_px") + pl.col("ask_px")) / (2 * PRICE_SCALE),
        spread=(pl.col("ask_px") - pl.col("bid_px")) / PRICE_SCALE,
        t=to_msk(),
    )


def books(basket: Basket, store: str | Path, day: str) -> dict[str, pl.DataFrame]:
    return {s: bbo(store, day, s, m) for s, m in basket.markets().items()}


def asof(book: pl.DataFrame, ts, *, strict: bool = True, rule: str = "valid",
         column: str = "mid") -> np.ndarray:
    """Value of `column` from the last `rule` row before (strict) or at each ts; NaN if none.

    strict=True is the state a timer/bar callback at ts sees (packets at ts not yet applied).
    """
    v = book.filter(pl.col(rule))
    times = v["ts_ns"].to_numpy()
    values = v[column].to_numpy().astype(float)
    idx = np.searchsorted(times, np.asarray(ts, dtype=np.int64), side="left" if strict else "right") - 1
    out = np.full(idx.shape, np.nan)
    out[idx >= 0] = values[idx[idx >= 0]]
    return out


def twap_exact(book: pl.DataFrame, t0: int, t1: int) -> tuple[float, int]:
    """Exact time-weighted mean of the valid mid over [t0, t1) and covered ns (integer integral)."""
    v = book.filter(pl.col("valid"))
    ts, m2 = v["ts_ns"].to_list(), (v["bid_px"] + v["ask_px"]).to_list()
    total = covered = 0
    for i, (t, m) in enumerate(zip(ts, m2)):
        a, b = max(t, t0), min(ts[i + 1] if i + 1 < len(ts) else t1, t1)
        if b > a:
            total += m * (b - a)
            covered += b - a
    return (total / covered / (2 * PRICE_SCALE) if covered else math.nan), covered


def spread(basket: Basket, mids: dict[str, np.ndarray | float]) -> np.ndarray:
    """S = offset + sum(coef * x), x = mult*p (linear) or ln(mult*p) (log)."""
    s = basket.offset
    for leg in basket.legs:
        x = np.asarray(mids[leg.symbol], dtype=float) * leg.price_mult
        s = s + leg.coef * (np.log(x) if basket.transform == "log" else x)
    return s


def spread_path(basket: Basket, data: dict[str, pl.DataFrame]) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-constant S: change times (union of leg valid BBO rows) and S after each change.

    Starts once every leg has a valid mid.
    """
    times = np.unique(np.concatenate([data[leg.symbol].filter(pl.col("valid"))["ts_ns"].to_numpy()
                                      for leg in basket.legs]))
    s = spread(basket, {leg.symbol: asof(data[leg.symbol], times, strict=False) for leg in basket.legs})
    keep = ~np.isnan(s)
    return times[keep], s[keep]


def rolling_dev(basket: Basket, data: dict[str, pl.DataFrame], ticks, window_ns: int) -> pl.DataFrame:
    """S_now - time-weighted mean of S over [t - window, t) at each tick (state strictly before t).

    Ticks without full window coverage get NaN dev. Mirrors `basket` mode="rolling".
    """
    times, s = spread_path(basket, data)
    ticks = np.asarray(ticks, dtype=np.int64)
    cum = np.concatenate([[0.0], np.cumsum(s[:-1] * np.diff(times).astype(float))])

    def integral(t):  # integral of S from times[0] to t (t >= times[0])
        i = np.searchsorted(times, t, side="right") - 1
        return cum[i] + s[i] * (t - times[i]).astype(float)

    start = ticks - window_ns
    ok = start >= times[0]
    s_now = np.full(ticks.shape, np.nan)
    i_now = np.searchsorted(times, ticks, side="left") - 1
    s_now[i_now >= 0] = s[i_now[i_now >= 0]]
    avg = np.full(ticks.shape, np.nan)
    avg[ok] = (integral(ticks[ok]) - integral(start[ok])) / window_ns
    return pl.DataFrame({"ts_ns": ticks, "S": s_now, "avg": avg, "dev": s_now - avg}).with_columns(t=to_msk())


# ---------------------------------------------------------------- run checks


def decisions(run: Run) -> pl.DataFrame:
    """One row per strategy decision (target change) with S/edge/avg/L/q/mid/twap/rate keys."""
    log = run.strategy_log
    if log is None:
        return pl.DataFrame()
    d = log.filter(pl.col("kind") == "decision")
    wide = d.pivot(on="key", index=["ts_ns", "text"], values="value", aggregate_function="first")
    return wide.sort("ts_ns").with_columns(t=to_msk())


def signed_fills(run: Run) -> pl.DataFrame:
    return run.fills.sort("ts_ns", "order_id").with_columns(
        sgn=pl.when(pl.col("side") == "B").then(1).otherwise(-1))


def hedge_residuals(run: Run, basket: Basket) -> pl.DataFrame:
    """Per 1s bar and hedge leg: engine position minus the strategy's hedge target (as-of, strict)."""
    log = run.strategy_log
    rows = []
    for leg in basket.legs:
        if leg.role == "lead":
            continue
        tg = log.filter((pl.col("kind") == "hedge_target") & (pl.col("key") == leg.symbol)).sort("ts_ns")
        p = run.positions.filter(pl.col("symbol") == leg.symbol).select("ts_ns", "position").sort("ts_ns")
        t_ts, t_val = tg["ts_ns"].to_numpy(), tg["value"].to_numpy()
        idx = np.searchsorted(t_ts, p["ts_ns"].to_numpy(), side="left") - 1
        target = np.where(idx >= 0, t_val[np.maximum(idx, 0)], 0.0)
        rows.append(p.with_columns(symbol=pl.lit(leg.symbol), target=pl.Series(target),
                                   residual=pl.col("position") - pl.Series(target)))
    return pl.concat(rows) if rows else pl.DataFrame()


def fx_rate_at(basket: Basket, data: dict[str, pl.DataFrame], ccy: str, ts) -> np.ndarray:
    if ccy == "RUB":
        return np.ones(np.shape(ts))
    spec = basket.fx_rates[ccy]
    if "constant" in spec:
        return np.full(np.shape(ts), float(spec["constant"]))
    return asof(data[spec["symbol"]], ts, rule="two_sided") * float(spec.get("mult", 1.0))


def mtm(run: Run, basket: Basket, data: dict[str, pl.DataFrame], mark_ns: int) -> pl.DataFrame:
    """Independent per-leg marked PnL in RUB as of mark_ns (engine bar semantics: state before).

    Quote-currency cash from fills, marked at the last two-sided mid, converted at the current
    rate (engine convention). Includes the engine's positions.parquet value for reconciliation.
    """
    fills = signed_fills(run).filter(pl.col("ts_ns") < mark_ns)
    engine = run.positions.filter(pl.col("ts_ns") == mark_ns)
    rows = []
    for leg in basket.legs:
        f = fills.filter(pl.col("symbol") == leg.symbol)
        sgn, q, px = f["sgn"].to_numpy(), f["qty"].to_numpy(), f["price"].to_numpy()
        position = int((sgn * q).sum())
        cash_q = float(-(sgn * px * q).sum() * leg.lot)
        mid = float(asof(data[leg.symbol], [mark_ns], rule="two_sided")[0])
        rate = float(fx_rate_at(basket, data, leg.currency, [mark_ns])[0])
        gross_q = cash_q + position * mid * leg.lot if position else cash_q
        e = engine.filter(pl.col("symbol") == leg.symbol)
        rows.append({
            "symbol": leg.symbol, "position": position, "mark_mid": mid, "fx_rate": rate,
            "pnl_gross": gross_q * rate, "fees": float(f["fee"].sum()),
            "turnover": float(f["notional"].sum()),
            "exit_half_spread": abs(position) * leg.lot * rate
            * float(asof(data[leg.symbol], [mark_ns], rule="two_sided", column="spread")[0]) / 2,
            "engine_position": e["position"].item() if e.height else None,
            "engine_pnl_gross": e["pnl_gross"].item() if e.height else None,
        })
    return pl.DataFrame(rows)


def round_trips(run: Run, basket: Basket) -> pl.DataFrame:
    """Entries/exits of the basket from decision rows (L != 0 -> entry, L == 0 -> exit)."""
    d = decisions(run)
    if d.is_empty():
        return d
    return d.with_columns(kind=pl.when(pl.col("L") == 0).then(pl.lit("exit")).otherwise(pl.lit("entry")))
