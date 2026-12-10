"""Build config/funding/CNYRUB_TOM_carry.json: TOD/TOM swap carry schedule.

One row per calendar day 2025-01-01..2026-12-31, same schema as
config/funding/CNYRUBF.json (built by build_funding_cnyrubf.py):

(a) C:/QR_pipe/moex_schedule.json fx section -> trading flag (days with a
    regular "main" session), window = main session, clearing = roll time =
    start of the "main" session (10:00 MSK): a CNYRUB_TOM position carried
    into fx day d is rolled with the TOD/TOM swap of day d at the start of
    that day's continuous trading, before any order flow;
(b) daily values from MOEX ISS CETS history of CNYRUBTODTOM, cached raw to
    C:/QR_pipe/raw/iss/CNYRUBTODTOM_history.json; --offline rebuilds from
    cache. swaprate = WAPRICE for the date, fallback CLOSE (source notes it),
    null -> status "pending" and a meta.warnings entry.

Carry convention (units RUB per 1 CNY, lot 1 for CNYRUB_TOM):
    amount = -position * swaprate * lot   (positive swaprate -> longs pay)
    charged at `clearing` = main-session start of fx day d
"""

from __future__ import annotations

import argparse
import io
import json
import ssl
import urllib.request
from datetime import date, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCHEDULE = Path("C:/QR_pipe/moex_schedule.json")
CACHE = Path("C:/QR_pipe/raw/iss/CNYRUBTODTOM_history.json")
OUT = REPO / "config/funding/CNYRUB_TOM_carry.json"
ISS = (
    "https://iss.moex.com/iss/history/engines/currency/markets/selt/"
    "boards/CETS/securities/CNYRUBTODTOM.json?iss.meta=off"
    "&from={from_}&till={till}&start={start}"
)
START = date(2025, 1, 1)
END = date(2026, 12, 31)
SOURCES = [
    "https://iss.moex.com/iss/history/engines/currency/markets/selt/boards/CETS/securities/CNYRUBTODTOM.json",
]


def fetch_iss(offline: bool) -> list[dict]:
    if offline:
        return json.loads(io.open(CACHE, encoding="utf-8").read())
    # The iss.moex.com root CA is missing from the Windows trust store
    # (curl: SEC_E_UNTRUSTED_ROOT); this endpoint is public and read-only,
    # so the certificate is not verified for this fetch only.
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
    # merge with the existing cache (cache rows may predate this run)
    old = json.loads(io.open(CACHE, encoding="utf-8").read()) if CACHE.exists() else []
    seen = {(r["BOARDID"], r["TRADEDATE"]) for r in rows}
    merged = rows + [r for r in old if (r["BOARDID"], r["TRADEDATE"]) not in seen]
    merged.sort(key=lambda r: r["TRADEDATE"])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(merged), encoding="utf-8")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    schedule = json.load(io.open(SCHEDULE, encoding="utf-8"))["days"]
    iss = fetch_iss(args.offline)
    iss_by_date = {r["TRADEDATE"]: r for r in iss if r.get("BOARDID") == "CETS"}
    warnings = []
    rows = []
    d = START
    n_sched_trading = 0
    while d <= END:
        day = schedule.get(d.isoformat(), {})
        fx = day.get("sections", {}).get("fx", {})
        trading_flag = bool(fx.get("trading"))
        sessions = {s["session"]: s for s in fx.get("sessions", [])}
        main = sessions.get("main")
        trading = trading_flag and main is not None
        if trading_flag and main is None:
            warnings.append(
                f"{d}: session_type={fx.get('session_type')} without a main "
                "session, treated as non-trading"
            )
        if trading:
            n_sched_trading += 1
        window_start = window_end = clearing = None
        excl = []
        if trading:
            window_start = f"{d.isoformat()}T{main['start']}:00+03:00"
            window_end = f"{d.isoformat()}T{main['end']}:00+03:00"
            excl = [
                [
                    f"{d.isoformat()}T{b['start']}:00+03:00",
                    f"{d.isoformat()}T{b['end']}:00+03:00",
                ]
                for b in main.get("breaks", [])
            ]
            # roll happens at the start of the continuous session
            clearing = window_start
        rec = iss_by_date.get(d.isoformat())
        swaprate, source = None, None
        if rec:
            if rec.get("WAPRICE") is not None:
                swaprate, source = rec["WAPRICE"], "iss_waprice"
            elif rec.get("CLOSE") is not None:
                swaprate, source = rec["CLOSE"], "iss_close"
        if trading:
            status = "final" if swaprate is not None else "pending"
            if swaprate is None:
                warnings.append(f"{d}: trading day with no CNYRUBTODTOM swap price")
        else:
            status = "no_trading"
        rows.append(
            {
                "date": d.isoformat(),
                "weekday": day.get("weekday") or d.strftime("%a"),
                "trading_day": trading,
                "status": status,
                "window_start": window_start,
                "window_end": window_end,
                "excluded": excl,
                "clearing": clearing,
                "k1": None,
                "k2": None,
                "spot_ref": None,
                "l1": None,
                "l2": None,
                "swaprate": swaprate,
                "settle_price": rec.get("CLOSE") if rec else None,
                "d_implied": None,
                "source": source,
            }
        )
        d += timedelta(days=1)
    iss_dates = set(iss_by_date)
    sched_dates = {r["date"] for r in rows if r["trading_day"]}
    for x in sorted(iss_dates - sched_dates):
        warnings.append(f"{x}: ISS row on a schedule non-trading day")
    out = {
        "meta": {
            "symbol": "CNYRUB_TOM",
            "swap_instrument": "CNYRUBTODTOM",
            "lot": 1,
            "unit": "RUB per 1 CNY",
            "convention": (
                "a CNYRUB_TOM position carried into fx day d is rolled with "
                "the TOD/TOM swap of day d: amount = -position * swaprate * "
                "lot, charged at the start of that day's main session"
            ),
            "generated_from": [str(SCHEDULE), str(CACHE)],
            "sources": SOURCES,
            "warnings": warnings,
        },
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"schedule fx trading days: {n_sched_trading}")
    print(f"ISS CETS rows: {len(iss_by_date)}")
    print(f"final rows: {sum(1 for r in rows if r['status'] == 'final')}")
    print(f"pending rows: {sum(1 for r in rows if r['status'] == 'pending')}")
    print(f"CLOSE fallbacks: {sum(1 for r in rows if r['source'] == 'iss_close')}")
    print(f"warnings: {len(warnings)}")
    for w in warnings:
        print(f"  {w}")


if __name__ == "__main__":
    main()
