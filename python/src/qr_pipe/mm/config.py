"""MM research configuration: paths, protocol params, env overrides."""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]


def _env(name: str) -> str | None:
    v = os.environ.get(name)
    return v if v else None


def _env_list(name: str):
    v = _env(name)
    return tuple(x.strip() for x in v.split(",") if x.strip()) if v else None


_FUT_CODE = re.compile(r"^(.+?)[FGHJKMNQUVXZ]\d$")

_RUST_OK: bool | None = None


def _rust_probe(qr_bin: Path) -> bool:
    """True once `qr mm --help` exits 0 (cached for the process)."""
    global _RUST_OK
    if _RUST_OK is not None:
        return _RUST_OK
    import subprocess

    try:
        r = subprocess.run([str(qr_bin), "mm", "--help"],
                           capture_output=True, timeout=30)
        _RUST_OK = r.returncode == 0
    except Exception:
        _RUST_OK = False
    return _RUST_OK


@dataclass
class MMConfig:
    root: Path = field(default_factory=lambda: Path(_env("QR_ROOT") or r"C:\QR_pipe"))
    market: str = "futures"
    symbols: tuple[str, ...] = ("USDRUBF", "SiH6", "SiM6", "SiU6")
    start: str | None = None  # inclusive date range, None = all raw_events days
    end: str | None = None
    dates: tuple[str, ...] | None = None  # explicit list overrides start/end

    # data-quality gate (quick_check)
    min_trades: int = 2000

    # decision / fill protocol
    decision_ms: int = 250
    latency_ms: int = 1
    lifetime_ms: int = 1000
    offsets: tuple[int, ...] = tuple(range(-5, 4))
    warmup_s: float = 30.0  # skip first warmup_s seconds of each tradable segment

    # quoting grid and markout horizons
    deltas: tuple[float, ...] = (0.5, 1.0, 1.5, 2.5)
    primary_deltas: tuple[float, ...] = (0.5, 1.0)
    horizons: tuple[str, ...] = ("0", "100ms", "500ms", "1s", "5s", "10s", "30s")
    eval_h: str = "1s"
    fit_h: str = "1s"

    # maker fee per fill, in ticks, per family prefix (user sets real values)
    fee_ticks: dict[str, float] = field(default_factory=lambda: {"Si": 0.0, "USDRUBF": 0.0})

    # evaluation plan
    fit_days: int = 5
    holdout_frac: float = 0.4  # last 40% of each family's days = HOLDOUT
    greedy_max_days: int = 20
    n_jobs: int = 4
    keep_features: bool = True
    backend: str = "python"  # heavy-compute backend: "python" now, "rust" later

    # optional file overrides (env still wins if set)
    spec_file: Path | None = None
    profile_file: Path | None = None

    def __post_init__(self):
        env = _env("QR_MM_SYMBOLS")
        if env is not None:
            self.symbols = _env_list("QR_MM_SYMBOLS")
        if _env("QR_START"):
            self.start = _env("QR_START")
        if _env("QR_END"):
            self.end = _env("QR_END")
        if _env("QR_MM_DATES"):
            self.dates = _env_list("QR_MM_DATES")
        if _env("QR_MM_FIT_DAYS"):
            self.fit_days = int(_env("QR_MM_FIT_DAYS"))
        if _env("QR_MM_HOLDOUT_FRAC"):
            self.holdout_frac = float(_env("QR_MM_HOLDOUT_FRAC"))
        if _env("QR_MM_JOBS"):
            self.n_jobs = int(_env("QR_MM_JOBS"))
        if _env("QR_MM_BACKEND"):
            self.backend = _env("QR_MM_BACKEND")
        elif self.backend == "python":
            # default to rust when the binary supports `qr mm`
            if _rust_probe(self.qr_bin):
                self.backend = "rust"
        self.root = Path(self.root)
        self.offsets = tuple(self.offsets)

    # ---- paths ----
    @property
    def store(self) -> Path:
        return Path(_env("QR_STORE") or self.root / "store")

    @property
    def cache(self) -> Path:
        return Path(_env("QR_MM_CACHE") or self.store / "mm" / "v1")

    @property
    def repo(self) -> Path:
        return REPO

    @property
    def qr_bin(self) -> Path:
        return Path(_env("QR_BIN") or self.repo / "target" / "release" / "qr.exe")

    @property
    def calendar(self) -> Path:
        return Path(_env("QR_CALENDAR") or self.root / "moex_schedule.json")

    @property
    def spec(self) -> Path:
        if _env("QR_SPEC"):
            return Path(_env("QR_SPEC"))
        if self.spec_file is not None:
            return Path(self.spec_file)
        return self.root / "instrument_spec.json"

    @property
    def section_map(self) -> Path:
        return self.repo / "config" / "instruments-map.toml"

    @property
    def profile(self) -> Path:
        if self.profile_file is not None:
            return Path(self.profile_file)
        return self.repo / "config" / "features-forts-mm.toml"

    # ---- instrument helpers ----
    def _spec_map(self) -> dict:
        return json.loads(Path(self.spec).read_text(encoding="utf-8"))

    def tick(self, symbol: str) -> float:
        """Tick in price units (spec symbols map, then longest prefix, then default)."""
        m = self._spec_map()
        if symbol in m.get("symbols", {}):
            return float(m["symbols"][symbol]["tick"])
        best = None
        for prefix, v in m.get("prefixes", {}).items():
            if symbol.startswith(prefix) and (best is None or len(prefix) > len(best)):
                best = prefix
        if best is not None:
            return float(m["prefixes"][best]["tick"])
        return float(m.get("default_tick", 1.0))

    def tick_scaled(self, symbol: str) -> int:
        return round(self.tick(symbol) * 1e8)

    @staticmethod
    def family(symbol: str) -> str:
        """Futures code prefix ('SiH6' -> 'Si'), else the symbol itself ('USDRUBF')."""
        m = _FUT_CODE.match(symbol)
        return m.group(1) if m else symbol

    def fee(self, family: str) -> float:
        return float(self.fee_ticks.get(family, self.fee_ticks.get("*", 0.0)))

    def fingerprint(self) -> str:
        """Hash of the params that affect cached decision/fill artifacts."""
        payload = {
            "decision_ms": self.decision_ms,
            "latency_ms": self.latency_ms,
            "lifetime_ms": self.lifetime_ms,
            "offsets": list(self.offsets),
            "warmup_s": self.warmup_s,
            "horizons": list(self.horizons),
            "profile_sha": hashlib.sha256(Path(self.profile).read_bytes()).hexdigest()[:16],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]

    def cache_dir(self, *parts: str) -> Path:
        return self.cache / self.fingerprint() / Path(*parts)

    def mm_toml_path(self) -> Path:
        return self.cache_dir() / "mm.toml"

    def write_mm_toml(self) -> Path:
        """Emit config for the rust backend (cache/mm.toml, keyed by fingerprint)."""
        from . import alphas

        cols = sorted(set(alphas.SOURCE_COLUMNS) | {"bid_qty", "ask_qty", "spread", "microprice"})
        lines = [
            f"decision_ms = {self.decision_ms}",
            f"latency_ms = {self.latency_ms}",
            f"lifetime_ms = {self.lifetime_ms}",
            f"warmup_s = {float(self.warmup_s)}",
            f"offsets = [{', '.join(str(o) for o in self.offsets)}]",
            f"horizons = [{', '.join(repr(h) for h in self.horizons)}]".replace("'", '"'),
            f"source_columns = [{', '.join(repr(c) for c in cols)}]".replace("'", '"'),
        ]
        p = self.mm_toml_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p
