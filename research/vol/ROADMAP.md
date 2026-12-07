# Vol/Intensity Research Roadmap — CNY instruments

Approved 2026-12-07. Target universe: spot `CNYRUB_TOM`, `CNY000000TOD` (fx);
futures `CNYRUBF`, `CR*` (futures). Data: `raw/futures/2026/202510_fut_log.7z` (Oct-2025),
`raw/fx/2026/OrderLog20251021-22.zip`.

Goal: signals and models for **price dispersion and event predictability** —
NOT direction / fair value. Methodology base: VertoxQuant archive
(`volatility-forecasting-from-hft`, `how-to-model-order-flow-in-hft`,
`trading-in-volume-time`, `a-microstructural-volatility-model`,
regime-switching series, `volatility-is-rough-but-why`, `conformal-prediction`,
`distributional-regression`, `volatility-forecasting-using-neural` = NARX).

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
- **Seasonality discovery via pulsar epoch-folding**
  (`pulsar-seasonality-detection`), replaces naive binned TOD profiles:
  seasonalities on MOEX are bursts (open/close flows, hourly algos, CNY
  fixing ~09:15 Beijing), not waves -> FFT/periodogram fails, epoch
  folding finds onset+shape.
  - Scan T = sum( x̄(τ) − mean )^2 / (sigma^2/K) ~ chi2_{P−1} over
    P = 2..Pmax on session-clock indexes only (fold within tradable
    segments, never across overnight gaps); Bonferroni threshold.
  - Iterate: strongest P -> extract profile -> subtract -> rescan,
    gcd dof-correction for subtracted periods (prevents divisor/multiple
    ghosts).
  - Series to scan: minutely |r| / RV (vol seasonal multiplier for
    Phases 2-3), trade counts per minute (seasonal term for the GLM /
    Hawkes baseline), sign-transformed returns (execution-bot bursts).
  - Caveat from the article: folds must be ~independent -> prewhiten
    (AR on log-RV) or permutation/block null, since vol is AR(1).

## Phase 2 — vol core (working: EWMA + EGARCH(1,1))

- Diagnostics suite per VERTOX: QLIKE primary, MSE (outliers), cumulative
  QLIKE, forecast-vs-realized (underprediction ok), residual ACF+normality.
- EGARCH-X drivers (replacing entropy), priority order:
  trade_intensity(+innovations) > Hawkes branching n > flat_share > spread/depth_l5.
  Each driver gated: partial QLIKE gain vs pure EGARCH.
- Student-t innovations; SV/Kalman on log-RV as alt latent-state model;
  rough-vol diagnostic m(q,Delta) -> H estimate; HAR-RV baseline.

## Phase 2b — nonlinear forecaster (NARX article; CatBoost first)

EGARCH-X is linear in log-h; a learned nonlinear map on the same decision
rows is the next step. Same protocol as vol.py: walk-forward folds, target
`log(RV_n)`, QLIKE objective, DM vs EGARCH, same causality convention
(features at decision row i, ts <= ts_i).

1. **CatBoost/GBM first** (already in `[research]` deps; no torch needed):
   custom QLIKE objective + eval metric on `exp(pred)` vs `exp(target)`;
   `iterations` early-stopped on a val fold carved from train (never test);
   shallow depth 3-6, `l2_leaf_reg` sweep. Monotonicity: none (vol is
   non-monotone in features).
2. **Feature set**: `log_RV` lags (trailing RV over n/2n/4n-trade windows =
   NARX `n_d` analogue), `tint`, `flat120`, `ret_trail`, `mid_t`, `hour_msk`,
   `dur_s`, packet features (spread, imb, depth), Phase-3 outputs
   (lambda_hat, branching, surprise) when available.
3. **Gates**: per-fold DM vs EWMA and vs EGARCH; QLIKE by realized-RV
   quartile (must not win only in calm); feature-importance/SHAP-style
   check that intensity features are actually used; multi-seed x5.
4. **NARX/torch only if GBM leaves clear residual nonlinearities**
   (article's result: 1 hidden layer ~370 neurons, log-space target,
   Optuna + early stop + 10-seed pick). CPU-trainable at our row counts.
5. Failed variants are logged in METHODS.yml as negative results, same as
   entropy.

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

- Distributional regression = upgrade of the Phase-2b GBM track: predict
  the whole law RV_n | X ~ D(mu(x), sigma(x), nu(x)) by joint MLE, not
  mean-then-sigma. NGBoost (`ngboost` pkg, Student-t with log-sigma /
  log-nu links; natural-gradient boosting, one tree per parameter) or
  CatBoost with a per-parameter NLL objective. Scoring by proper rules
  (NLL/CRPS), calibration via PIT histogram. Read off: sigma-forecast,
  quantiles, P(RV > K), tail probs, ES — dispersion *with confidence*,
  which is exactly the quoting-width input of Phase 6.
- Conformal/CQR + ACI on top of any forecaster -> coverage-guaranteed bands
  under regime shift (model-free complement; also usable on the
  NGBoost quantiles themselves).

## Phase 6 — downstream (MM hooks)

Quote width = f(forecast, interval) discrete-by-regime or interpolated;
stop-quoting on toxic flow (VPIN / branching > threshold). No fair value.

## Sequencing

P0 -> P1 -> P3 -> P2-exog -> P2b (CatBoost on P1+P3 features) -> P4 -> P5;
SV/rough/NARX-torch deferred until core OOS QLIKE stable.
Every phase runs through /experiment EXP-dirs + USAGE_LOG registry.
