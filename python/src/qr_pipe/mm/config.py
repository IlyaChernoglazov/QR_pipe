"""MM research configuration: paths and env overrides."""
from __future__ import annotations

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


@dataclass
class MMConfig:
    root: Path = field(default_factory=lambda: Path(_env("QR_ROOT") or r"C:\QR_pipe"))
    market: str = "futures"
    symbols: tuple[str, ...] = ("USDRUBF", "SiH6", "SiM6", "SiU6")
    start: str | None = None  # inclusive date range, None = all raw_events days
    end: str | None = None
    dates: tuple[str, ...] | None = None  # explicit list overrides start/end

    # data-quality gate (quick_check)
    min_trades: int = 50

    # optional file overrides (env still wins if set)
    spec_file: Path | None = None
    profile_file: Path | None = None

    def __post_init__(self):
        env = _env("QR_MM_SYMBOLS")
        if env is not None:
            self.symbols = _env_list("QR_MM_SYMBOLS")
        if _env("QR_MM_MARKET"):
            self.market = _env("QR_MM_MARKET")
        if _env("QR_START"):
            self.start = _env("QR_START")
        if _env("QR_END"):
            self.end = _env("QR_END")
        if _env("QR_MM_DATES"):
            self.dates = _env_list("QR_MM_DATES")
        self.root = Path(self.root)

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
        return Path(_env("QR_BIN") or newest_qr_bin(self.repo)
                    or self.repo / "target" / "release" / "qr.exe")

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


def newest_qr_bin(repo: Path) -> Path | None:
    """Newest existing of the local cargo build and the committed static
    dist binary. A PC that never runs cargo gets the git-pulled dist
    binary instead of a stale target/release one."""
    exe = "qr.exe" if os.name == "nt" else "qr"
    cands = [Path(repo) / "target" / "release" / exe]
    if os.name == "nt":
        cands.append(Path(repo) / "dist" / "windows-x64" / "qr.exe")
    cands = [p for p in cands if p.is_file()]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None
