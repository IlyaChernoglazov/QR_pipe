# Vol/Intensity Research Roadmap — CNY instruments

Approved 2026-12-07. Target universe: spot `CNYRUB_TOM`, `CNY000000TOD` (fx);
futures `CNYRUBF`, `CR*` (futures). Data: `raw/futures/2026/202510_fut_log.7z` (Oct-2025),
`raw/fx/2026/OrderLog20251021-22.zip`.

Goal: signals and models for **price dispersion and event predictability** —
NOT direction / fair value. Methodology base: VertoxQuant archive
(`volatility-forecasting-from-hft`, `how-to-model-order-flow-in-hft`,
`trading-in-volume-time`, `a-microstructural-volatility-model`,
regime-switching series, `volatility-is-rough-but-why`, `conformal-prediction`,
`distributional-regression`).

## Core identity

    Var_clocktime(t->t+h)  ~  sigma^2_per_trade(t->t+h)  x  Lambda(t->t+h)

- slow leg: variance per trade — forecast by EWMA / EGARCH (works, keep)
- fast leg: expected trade count — forecast by intensity model (build)
- verified empirically in Phase 4 before relying on it

## Phase 0 — entropy cleanup (negative result, logged)

Singha/permutation/LOB entropy gave nothing -> remove:
`trade_entropy*`, EGARCH_H/HRES/HNZ/H2 in `mm/vol.py`, `entropy_sweep.py`,
entropy fns in `mm/regimes.py`, entropy cells in notebook 06.
KEEP `flat_share`, `trade_intensity` (microstructure, not entropy).
Log verdict in `research/methods/USAGE_LOG.ndjson`.

## Phase 1 — measurement foundations

- Signature plot: RV vs sampling frequency on mid -> noise floor.
- Clock diagnostics (extend `07_sampling_clocks`): excess kurtosis ~3 in
  trade time, squared-return ACF decay, TOD seasonality removal.
- TOD profiles: binned RV and binned trade counts by session phase
  (MOEX morning/day/evening + auctions) -> deterministic seasonal factor.

## Phase 2 — vol core (working: EWMA + EGARCH(1,1))

- Diagnostics suite per VERTOX: QLIKE primary, MSE (outliers), cumulative
  QLIKE, forecast-vs-realized (underprediction ok), residual ACF+normality.
- EGARCH-X drivers (replacing entropy), priority order:
  trade_intensity(+innovations) > Hawkes branching n > flat_share > spread/depth_l5.
  Each driver gated: partial QLIKE gain vs pure EGARCH.
- Student-t innovations; SV/Kalman on log-RV as alt latent-state model;
  rough-vol diagnostic m(q,Delta) -> H estimate; HAR-RV baseline.

## Phase 3 — trade intensity (new `mm/intensity.py`)

Ladder, each step diagnosed by tau-residuals `u_i = 1 - exp(-Lambda_i)` ~ Unif:
1. Poisson baseline (show failure)
2. Poisson-GLM on 1s bins: log lambda = th0 + th1*imb (+phase, spread, |ofi|)
3. Hawkes univariate double-exp kernel (fast+slow decay), fit on windows
4. Multivariate marked Hawkes: buy<->sell, marks = size, g(w)=sqrt/log/power
Products: lambda nowcast, P(N_{t,t+h} > K), branching ratio, surprise N - Lambda
-> EGARCH-X exog.

## Phase 4 — join + regimes

- Verify Var_clock = sigma^2_trade * Lambda identity on data.
- HMM regimes: emissions (log RV, lambda, branching, |imb|); filtered probs
  nowcast / smoothed analysis; EM Baum-Welch in log space; K via BIC + durations.
- Regime-conditioned EGARCH (binned params or regime-prob drivers).

## Phase 5 — intervals, not points

- Distributional regression (NGBoost Student-t mu/sigma/nu) -> vol + tails + ES.
- Conformal/CQR + ACI on top of any forecaster -> coverage-guaranteed bands
  under regime shift.

## Phase 6 — downstream (MM hooks)

Quote width = f(forecast, interval) discrete-by-regime or interpolated;
stop-quoting on toxic flow (VPIN / branching > threshold). No fair value.

## Sequencing

P0 -> P1 -> P3 -> P2-exog -> P4 -> P5; SV/rough/NN deferred until core OOS QLIKE stable.
Every phase runs through /experiment EXP-dirs + USAGE_LOG registry.
