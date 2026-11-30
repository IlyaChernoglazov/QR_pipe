"""Fair value module: F_t = E[m_{t+h} | info_t], independent of fills/queue.

Contract (Protocol):
    name, inputs  -- inputs are decision-table column names and must NEVER
                     include ahead/fill/queue-of-our-order columns
    fit(train: pl.DataFrame) -> fitted FairValue
    predict(df) -> np.ndarray, F in price units (nan -> no quote)
    to_dict() / from_dict() JSON round-trip; save()/load() helpers

Targets are ``dm_<h>`` decision-table columns (delta mid in ticks).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np
import polars as pl

from .alphas import robust_z, robust_z_fit


class FairValue(Protocol):
    name: str
    inputs: tuple[str, ...]

    def fit(self, train: pl.DataFrame) -> "FairValue": ...
    def predict(self, df: pl.DataFrame) -> np.ndarray: ...
    def to_dict(self) -> dict: ...


BANNED_PREFIXES = ("ahead", "fill_", "join_idx", "offset")


def check_inputs(fv_inputs) -> None:
    bad = [c for c in fv_inputs if any(c.startswith(p) or c == p for p in BANNED_PREFIXES)]
    if bad:
        raise ValueError(f"fair-value inputs may not reference fill/queue columns: {bad}")


def _tick_px(df: pl.DataFrame) -> np.ndarray:
    return df["tick"].to_numpy() / 1e8


class MidFV:
    name = "mid"
    inputs: tuple[str, ...] = ("mid",)

    def fit(self, train: pl.DataFrame) -> "MidFV":
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        return df["mid"].to_numpy()

    def to_dict(self) -> dict:
        return {"type": "mid"}

    @classmethod
    def from_dict(cls, d: dict) -> "MidFV":
        return cls()


class WeightedMidFV:
    name = "microprice"
    inputs = ("microprice_px",)

    def fit(self, train: pl.DataFrame) -> "WeightedMidFV":
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        return df["microprice_px"].to_numpy()

    def to_dict(self) -> dict:
        return {"type": "microprice"}

    @classmethod
    def from_dict(cls, d: dict) -> "WeightedMidFV":
        return cls()


_IMB_EDGES = np.linspace(-1.0, 1.0, 11)  # 10 equal-width imb_l1 bins
_SHRINK_N = 200.0


def _spread_bucket(spread_ticks: np.ndarray) -> np.ndarray:
    """{1,2,3,4-5,6+} -> 0..4; nan -> -1."""
    s = np.floor(spread_ticks + 1e-9).astype(np.int64)
    b = np.where(s <= 1, 0, np.where(s == 2, 1, np.where(s == 3, 2, np.where(s <= 5, 3, 4))))
    return np.where(np.isfinite(spread_ticks), b, -1)


def _imb_bin(imb_l1: np.ndarray) -> np.ndarray:
    b = np.clip(np.digitize(np.clip(imb_l1, -1.0, 1.0), _IMB_EDGES[1:-1]), 0, 9)
    return np.where(np.isfinite(imb_l1), b, -1)


class StoikovFV:
    """Cell means of dm_h over (imb_l1 bin, spread bucket), shrunk by n/(n+200)."""

    def __init__(self, h: str = "1s", grid: np.ndarray | None = None,
                 counts: np.ndarray | None = None):
        self.h = h
        self.name = f"stoikov_{h}"
        self.inputs = ("mid", "tick", "obi_l1", "spread_ticks", f"dm_{h}")
        self.grid = grid      # [10, 5] shrunk mean dm in ticks
        self.counts = counts  # [10, 5] cell counts

    def _cells(self, df: pl.DataFrame):
        ib = _imb_bin(df["obi_l1"].to_numpy().astype("float64"))
        sb = _spread_bucket(df["spread_ticks"].to_numpy().astype("float64"))
        return ib, sb

    def base_g(self, df: pl.DataFrame) -> np.ndarray:
        """Per-row cell prediction g in ticks (0 for unseen/invalid cells)."""
        if self.grid is None:
            raise ValueError("StoikovFV not fitted")
        ib, sb = self._cells(df)
        g = np.zeros(df.height)
        ok = (ib >= 0) & (sb >= 0)
        g[ok] = self.grid[ib[ok], sb[ok]]
        return g

    def accumulate(self, df: pl.DataFrame):
        """Per-day sufficient statistics (counts, sums) for the streaming path."""
        dm = df[f"dm_{self.h}"].to_numpy().astype("float64")
        ib, sb = self._cells(df)
        counts = np.zeros((10, 5))
        sums = np.zeros((10, 5))
        ok = (ib >= 0) & (sb >= 0) & np.isfinite(dm)
        np.add.at(counts, (ib[ok], sb[ok]), 1)
        np.add.at(sums, (ib[ok], sb[ok]), dm[ok])
        return counts, sums

    @classmethod
    def fit_accumulated(cls, h: str, states: list) -> "StoikovFV":
        counts = sum(s[0] for s in states)
        sums = sum(s[1] for s in states)
        mean = np.where(counts > 0, sums / np.clip(counts, 1, None), 0.0)
        grid = mean * counts / (counts + _SHRINK_N)
        return cls(h, grid, counts)

    def fit(self, train: pl.DataFrame) -> "StoikovFV":
        return StoikovFV.fit_accumulated(self.h, [self.accumulate(train)])

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        g = self.base_g(df)
        return df["mid"].to_numpy() + g * _tick_px(df)

    def to_dict(self) -> dict:
        return {"type": "stoikov", "h": self.h,
                "grid": None if self.grid is None else self.grid.tolist(),
                "counts": None if self.counts is None else self.counts.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "StoikovFV":
        return cls(d["h"],
                   None if d["grid"] is None else np.asarray(d["grid"], float),
                   None if d["counts"] is None else np.asarray(d["counts"], float))


class LinearFV:
    """Residual linear model on robust-z alphas over a Stoikov base.

    F = mid + (g_base + clip(X beta, +-3)) * tick_px.
    Supports fitting from accumulated per-day (X^T X, X^T r) so long windows
    do not need all rows in RAM: use :meth:`accumulate` per day, then
    :meth:`fit_accumulated` (z-stats are fitted separately, e.g. on a
    deterministic subsample via :meth:`fit_z`).
    """

    def __init__(self, alphas: list[str], h: str = "1s", ridge: float = 0.01,
                 base: StoikovFV | None = None, beta: np.ndarray | None = None,
                 zstats: dict | None = None):
        self.alphas = list(alphas)
        self.h = h
        self.ridge = ridge
        self.base = base if base is not None else StoikovFV(h)
        self.beta = beta
        self.zstats = zstats or {}
        self.name = f"linear{len(self.alphas)}_{h}"
        self.inputs = tuple(["mid", "tick", "obi_l1", "spread_ticks", f"dm_{h}", *self.alphas])
        check_inputs(self.inputs)

    # ---- incremental helpers ----
    def design(self, df: pl.DataFrame, zstats: dict | None = None):
        """Standardised design matrix X (null -> 0) using given or fitted z-stats."""
        zs = zstats or self.zstats
        X = np.empty((df.height, len(self.alphas)))
        for i, a in enumerate(self.alphas):
            med, sc = zs.get(a, (0.0, 1.0))
            X[:, i] = robust_z(df[a].to_numpy(), med, sc)
        return X

    def fit_z(self, train: pl.DataFrame) -> dict:
        """Fit robust-z stats on train (call once; accumulate can then stream)."""
        self.zstats = robust_z_fit(train, self.alphas)
        return self.zstats

    def accumulate(self, df: pl.DataFrame, r: np.ndarray | None = None):
        """Per-day sufficient statistics (X^T X, X^T r, n, sum r^2)."""
        X = self.design(df)
        if r is None:
            r = self.residual_target(df)
        ok = np.isfinite(r)
        Xo = X[ok]
        ro = r[ok]
        return Xo.T @ Xo, Xo.T @ ro, int(ok.sum())

    def residual_target(self, df: pl.DataFrame) -> np.ndarray:
        return df[f"dm_{self.h}"].to_numpy().astype("float64") - self.base.base_g(df)

    def fit_accumulated(self, states: list) -> "LinearFV":
        XtX = sum(s[0] for s in states)
        Xtr = sum(s[1] for s in states)
        return self._solve(XtX, Xtr)

    def fit(self, train: pl.DataFrame) -> "LinearFV":
        self.base = self.base.fit(train)
        if not self.zstats:
            self.fit_z(train)
        XtX, Xtr, n = self.accumulate(train)
        return self._solve(XtX, Xtr)

    def _solve(self, XtX: np.ndarray, Xtr: np.ndarray) -> "LinearFV":
        K = XtX.shape[0]
        if K == 0:
            beta = np.empty(0)
        elif np.trace(XtX) == 0:
            beta = np.zeros(K)  # degenerate alpha: z column all-zero on train
        else:
            reg = self.ridge * np.trace(XtX) / K * np.eye(K)
            beta = np.linalg.solve(XtX + reg, Xtr)
        out = LinearFV(self.alphas, self.h, self.ridge, self.base, beta, dict(self.zstats))
        return out

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        if self.beta is None:
            raise ValueError("LinearFV not fitted")
        g = self.base.base_g(df) + np.clip(self.design(df) @ self.beta, -3.0, 3.0)
        return df["mid"].to_numpy() + g * _tick_px(df)

    def to_dict(self) -> dict:
        return {"type": "linear", "alphas": self.alphas, "h": self.h,
                "ridge": self.ridge, "base": self.base.to_dict(),
                "beta": None if self.beta is None else self.beta.tolist(),
                "zstats": self.zstats}

    @classmethod
    def from_dict(cls, d: dict) -> "LinearFV":
        return cls(d["alphas"], d["h"], d.get("ridge", 0.01),
                   StoikovFV.from_dict(d["base"]),
                   None if d["beta"] is None else np.asarray(d["beta"], float),
                   d.get("zstats") or {})


class CatBoostFV:
    """CatBoostRegressor on dm_h (optional dependency)."""

    def __init__(self, inputs: list[str], h: str = "1s", model=None):
        self.alpha_inputs = list(inputs)
        self.h = h
        self.model = model
        self.name = f"catboost_{h}"
        self.inputs = tuple(["mid", "tick", f"dm_{h}", *self.alpha_inputs])
        check_inputs(self.inputs)

    def fit(self, train: pl.DataFrame) -> "CatBoostFV":
        from catboost import CatBoostRegressor  # optional

        X = train.select(self.alpha_inputs).to_numpy().astype("float64")
        y = train[f"dm_{self.h}"].to_numpy().astype("float64")
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        model = CatBoostRegressor(depth=6, iterations=500, learning_rate=0.05,
                                  loss_function="RMSE", random_seed=42, verbose=False)
        model.fit(X[ok], y[ok])
        return CatBoostFV(self.alpha_inputs, self.h, model)

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        X = df.select(self.alpha_inputs).to_numpy().astype("float64")
        pred = np.full(df.height, np.nan)
        ok = np.isfinite(X).all(axis=1)
        pred[ok] = self.model.predict(X[ok])
        return df["mid"].to_numpy() + pred * _tick_px(df)

    def to_dict(self) -> dict:
        d = {"type": "catboost", "inputs": self.alpha_inputs, "h": self.h}
        if self.model is not None:
            import io, base64
            buf = io.BytesIO()
            self.model.save_model(buf)
            d["model_b64"] = base64.b64encode(buf.getvalue()).decode()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CatBoostFV":
        model = None
        if d.get("model_b64"):
            import io, base64
            from catboost import CatBoostRegressor
            model = CatBoostRegressor()
            model.load_model(io.BytesIO(base64.b64decode(d["model_b64"])))
        return cls(d["inputs"], d["h"], model)


_REGISTRY = {"mid": MidFV, "microprice": WeightedMidFV, "stoikov": StoikovFV,
             "linear": LinearFV, "catboost": CatBoostFV}


def fv_from_dict(d: dict):
    return _REGISTRY[d["type"]].from_dict(d)


def save_fv(fv, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fv.to_dict()), encoding="utf-8")
    return path


def load_fv(path: str | Path):
    return fv_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
