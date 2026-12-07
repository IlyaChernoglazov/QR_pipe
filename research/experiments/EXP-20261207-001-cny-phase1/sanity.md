# Data Window Validity — EXP-20261207-001

All 8 symbol-days PASS (>= 100 trades & >= 100 tob updates).

| market | symbol | date | trades (dedup) | tob upd | session h | status |
|---|---|---|---|---|---|---|
| fx | CNYRUB_TOM | 10-21 | 69,991 | 292,398 | 9.0 | PASS |
| fx | CNYRUB_TOM | 10-22 | 90,726 | 360,508 | 9.0 | PASS |
| fx | CNY000000TOD | 10-21 | 13,544 | 241,643 | 7.7 | PASS |
| fx | CNY000000TOD | 10-22 | 16,643 | 372,081 | 7.7 | PASS |
| futures | CRZ5 | 10-21 | 196,786 | 178,990 | 23.7 | PASS |
| futures | CRZ5 | 10-22 | 191,361 | 186,632 | 23.7 | PASS |
| futures | CNYRUBF | 10-21 | 41,314 | 105,410 | 23.7 | PASS |
| futures | CNYRUBF | 10-22 | 44,940 | 127,112 | 23.7 | PASS |

Universe key: `cny-vol-v1` (fx: CNYRUB_TOM+CNY000000TOD; futures: CRZ5
front + CNYRUBF). Other CR* contracts (H6/M6/U6/Z6/H7) exist but are
10-100x thinner than CRZ5 — excluded from primary universe, usable as
term-structure robustness later.

Notes:
- fx session 07:00-16:00 UTC (TOD truncates ~14:45); futures = FORTS
  ~24h day+evening session.
- Trade dedup by trade_id halves raw action==2 row counts (both order
  legs share one trade_id) — counts above are TRUE trade counts.
- Futures session_s ≈ 23.7h includes low-liquidity evening — intensity
  models must treat session sub-phases (morning/main/evening) separately.
