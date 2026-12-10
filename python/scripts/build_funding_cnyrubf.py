"""Build config/funding/CNYRUBF.json: perpetual-futures funding schedule.

One row per calendar day 2025-01-01..2026-12-31 combining:

(a) C:/QR_pipe/moex_schedule.json futures section -> trading flag, funding
    window (the "main" session), excluded breaks (intermediate clearing),
    clearing timestamp (start of "evening_clearing" if present, else end of
    the "evening" session under the post-ETS regime);
(b) a regime table compiled from MOEX perpetual-futures documentation
    (see meta.sources), cross-checked against (a) for every trading day;
(c) daily values from MOEX ISS history (SWAPRATE/SETTLEPRICE), cached raw to
    C:/QR_pipe/raw/iss/CNYRUBF_history.json; --offline rebuilds from cache.

Funding formula (RUB per 1 CNY, lot 1000, tick 0.001, underlying CNYRUB_TOM):
    D  = mean over each window minute of (F - S)
    L1 = K1 * Spot, L2 = K2 * Spot  (Spot = previous evening-clearing settle)
    Funding = MIN(L2, MAX(-L2, MIN(-L1, D) + MAX(L1, D)))
    VM at clearing = MTM - Funding * Lot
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
CACHE = Path("C:/QR_pipe/raw/iss/CNYRUBF_history.json")
OUT = REPO / "config/funding/CNYRUBF.json"
ISS = (
    "https://iss.moex.com/iss/history/engines/futures/markets/forts/"
    "securities/CNYRUBF.json?iss.meta=off&from={from_}&till={till}&start={start}"
)
START = date(2025, 1, 1)
END = date(2026, 12, 31)

# Perpetual-futures regime table (MOEX notices; see meta.sources).
# (first date, k1, k2, window_start, window_end, excluded, clearing_src)
# clearing_src: "evening_clearing" = start of that session (18:50),
#               "evening_end" = end of the evening session (23:50, ETS).
REGIMES = [
    (date(1900, 1, 1), 0.0003, 0.0035, "10:00", "18:50", [("14:00", "14:05")], "evening_clearing"),
    (date(2026, 1, 19), 0.0, 0.0035, "10:00", "18:50", [("14:00", "14:05")], "evening_clearing"),
    (date(2026, 3, 23), 0.0, 0.0035, "10:00", "19:00", [], "evening_end"),
    (date(2026, 9, 14), 0.0, 0.0035, "09:00", "19:00", [], "evening_end"),
]
SOURCES = [
    "https://fs.moex.com/f/17840/prezentacija-vyhod-i-fanding-v-vechnyh-fjuchersa.pdf",
    "https://fs.moex.com/f/23699/prezentacija-ispolnenie-i-fanding-v-vechnyh-fjuc.pdf",
    "https://www.moex.com/a8141",
    "https://www.moex.com/n96856",
    "https://www.moex.com/n98363",
    "https://www.moex.com/n104130",
]


def regime_for(d: date):
    r = REGIMES[0]
    for entry in REGIMES:
        if d >= entry[0]:
            r = entry
    return r


def fetch_iss(offline: bool) -> list[dict]:
    if offline:
        return json.loads(CACHE.read_text(encoding="utf-8"))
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
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    schedule = json.load(io.open(SCHEDULE, encoding="utf-8"))["days"]
    iss = fetch_iss(args.offline)
    iss_by_date = {
        r["TRADEDATE"]: r for r in iss if r.get("BOARDID") == "RFUD"
    }
    warnings = []
    rows = []
    prev_settle = None
    d = START
    n_sched_trading = 0
    while d <= END:
        day = schedule.get(d.isoformat(), {})
        fut = day.get("sections", {}).get("futures", {})
        trading_flag = bool(fut.get("trading"))
        sessions = {s["session"]: s for s in fut.get("sessions", [])}
        has_main = "main" in sessions
        if trading_flag and not has_main:
            warnings.append(
                f"{d}: session_type={fut.get('session_type')} without a main "
                "session, treated as non-trading"
            )
        # funding accrues only on days with a regular main session
        trading = trading_flag and has_main
        if trading:
            n_sched_trading += 1
        regime = regime_for(d)
        _, k1, k2, w_start, w_end, excluded, clearing_src = regime
        window_start = window_end = clearing = None
        excl = []
        if trading:
            main = sessions.get("main")
            if main is None:
                warnings.append(f"{d}: trading but no main session")
            else:
                window_start = f"{d.isoformat()}T{main['start']}:00+03:00"
                window_end = f"{d.isoformat()}T{main['end']}:00+03:00"
                excl = [
                    [
                        f"{d.isoformat()}T{b['start']}:00+03:00",
                        f"{d.isoformat()}T{b['end']}:00+03:00",
                    ]
                    for b in main.get("breaks", [])
                ]
                if "evening_clearing" in sessions:
                    clearing = f"{d.isoformat()}T{sessions['evening_clearing']['start']}:00+03:00"
                    got_src = "evening_clearing"
                elif "evening" in sessions:
                    clearing = f"{d.isoformat()}T{sessions['evening']['end']}:00+03:00"
                    got_src = "evening_end"
                else:
                    warnings.append(f"{d}: trading but no clearing session")
                    got_src = None
                # cross-check schedule-derived values against the regime table
                if (
                    main["start"] != w_start
                    or main["end"] != w_end
                    or [(b["start"], b["end"]) for b in main.get("breaks", [])] != excluded
                    or got_src != clearing_src
                ):
                    warnings.append(
                        f"{d}: schedule window {main['start']}-{main['end']} "
                        f"breaks={main.get('breaks')} clearing={got_src} != regime "
                        f"{w_start}-{w_end} excl={excluded} clearing={clearing_src}"
                    )
        spot = prev_settle
        l1 = k1 * spot if spot is not None else None
        l2 = k2 * spot if spot is not None else None
        rec = iss_by_date.get(d.isoformat())
        swaprate = rec.get("SWAPRATE") if rec else None
        settle = rec.get("SETTLEPRICE") if rec else None
        if trading:
            n = (
                "final"
                if swaprate is not None
                else "pending"
            )
            status = n
        else:
            status = "no_trading"
        d_implied = None
        if (
            swaprate
            and l1 is not None
            and l2 is not None
            and abs(swaprate) < l2
            and swaprate != 0
        ):
            d_implied = swaprate + (l1 if swaprate > 0 else -l1)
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
                "k1": k1,
                "k2": k2,
                "spot_ref": spot,
                "l1": l1,
                "l2": l2,
                "swaprate": swaprate,
                "settle_price": settle,
                "d_implied": d_implied,
                "source": "iss" if rec else None,
            }
        )
        if settle is not None:
            prev_settle = settle
        d += timedelta(days=1)
    iss_dates = set(iss_by_date)
    sched_dates = {r["date"] for r in rows if r["trading_day"]}
    for x in sorted(iss_dates - sched_dates):
        warnings.append(f"{x}: ISS row on a schedule non-trading day")
    for x in sorted(sched_dates - iss_dates):
        warnings.append(f"{x}: schedule trading day with no ISS row")
    out = {
        "meta": {
            "symbol": "CNYRUBF",
            "underlying": "CNYRUB_TOM",
            "lot": 1000,
            "tick": 0.001,
            "unit": "RUB per 1 CNY",
            "formula": "min(L2, max(-L2, min(-L1,D)+max(L1,D))), L=k*spot_ref",
            "generated_from": [str(SCHEDULE), str(CACHE)],
            "sources": SOURCES,
            "warnings": warnings,
        },
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"schedule trading days: {n_sched_trading}")
    print(f"ISS RFUD rows: {len(iss_by_date)}")
    print(f"final rows: {sum(1 for r in rows if r['status'] == 'final')}")
    print(f"pending rows: {sum(1 for r in rows if r['status'] == 'pending')}")
    print(f"warnings: {len(warnings)}")
    for w in warnings:
        print("  !", w)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
