"""Build config/settlement/CNY.json: CNY settlement (value-date) calendar.

A date is a CNY settlement day iff CNY000000TOD (CNYRUB_TOD, value date =
trade date) traded on MOEX CETS that day — read from ISS history
(NUMTRADES > 0). Chinese holidays (e.g. Golden Week 2025-10-01..10-08) show
up as stretches of non-settlement days on which TOM trades all share the
next settlement date as their value date.

Raw ISS pages are cached to C:/QR_pipe/raw/iss/CNY000000TOD_history.json;
--offline rebuilds from the cache. The iss.moex.com root CA is missing from
the Windows trust store (curl: SEC_E_UNTRUSTED_ROOT); the endpoint is public
and read-only, so the certificate is not verified for this fetch only.
"""

from __future__ import annotations

import argparse
import io
import json
import ssl
import urllib.request
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CACHE = Path("C:/QR_pipe/raw/iss/CNY000000TOD_history.json")
OUT = REPO / "config/settlement/CNY.json"
ISS = (
    "https://iss.moex.com/iss/history/engines/currency/markets/selt/"
    "boards/CETS/securities/CNY000000TOD.json?iss.meta=off"
    "&from={from_}&till={till}&start={start}"
)
START = date(2025, 1, 1)
END = date(2026, 12, 31)


def fetch(offline: bool) -> list[dict]:
    if offline:
        return json.loads(io.open(CACHE, encoding="utf-8").read())
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    rows = []
    start = 0
    while True:
        url = ISS.format(from_=START.isoformat(), till=END.isoformat(), start=start)
        with urllib.request.urlopen(url, context=ctx) as r:
            payload = json.loads(r.read().decode("utf-8"))
        block = payload["history"]
        cols = block["columns"]
        page = [dict(zip(cols, row)) for row in block["data"]]
        rows.extend(page)
        if len(page) < 100:
            break
        start += 100
    old = json.loads(io.open(CACHE, encoding="utf-8").read()) if CACHE.exists() else []
    seen = {r["TRADEDATE"] for r in rows}
    merged = rows + [r for r in old if r["TRADEDATE"] not in seen]
    merged.sort(key=lambda r: r["TRADEDATE"])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(merged), encoding="utf-8")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    iss = fetch(args.offline)
    days = sorted(
        r["TRADEDATE"]
        for r in iss
        if r.get("TRADEDATE") and (r.get("NUMTRADES") or 0) > 0
    )
    # report gaps of >3 consecutive calendar days (holiday stretches)
    gaps = []
    for a, b in zip(days, days[1:]):
        da, db = date.fromisoformat(a), date.fromisoformat(b)
        n = (db - da).days - 1
        if n > 3:
            gaps.append(f"{da}..{db}: {n} non-settlement days")
    out = {
        "meta": {
            "symbol": "CNY",
            "rule": "settlement day iff CNY000000TOD NUMTRADES > 0 on MOEX CETS",
            "generated_from": str(CACHE),
            "coverage_till": days[-1] if days else None,
            "gaps": gaps,
        },
        "days": days,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"settlement days: {len(days)} ({days[0]}..{days[-1]})")
    print(f"gaps: {len(gaps)}")
    for g in gaps:
        print(f"  {g}")


if __name__ == "__main__":
    main()
