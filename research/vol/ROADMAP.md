# Vol/Intensity Research Roadmap — CNY instruments

Approved 2026-12-07. Target universe: spot `CNYRUB_TOM`, `CNY000000TOD` (fx);
futures `CNYRUBF`, `CR*` (futures). Data: `raw/futures/2026/202510_fut_log.7z` (Oct-2025),
`raw/fx/2026/OrderLog20251021-22.zip`.

Goal: signals and models for **price dispersion and event predictability** —
NOT direction / fair value. Methodology base: VertoxQuant archive
(`volatility-forecasting-from-hft`, `how-to-model-order-flow-in-hft`,
`trading-in-volume-time`, `a-microstructural-volatility-model`,
regime-switching series + `advanced-regime-algorithms`,
`volatility-is-rough-but-why`, `conformal-prediction`,
`distributional-regression`, `volatility-forecasting-using-neural` = NARX,
`optimally-combining-forecasts`, `how-to-build-a-model-that-adapts` = ARCOR,
`how-firms-measure-tail-risk` = conditional EVT, `causality-in-time-series`,
`backtests-lie`, `effective-number-of-tested-strategies`, `strategy-decay`,
`how-market-making-models-work`, `market-making-toxicity-and-adverse`,
`discrete-market-making`, `queue-position-estimation`,
`properties-of-the-limit-orderbook`, `seasonality-and-volatility-risk-premium`,
`the-dance-of-volume-and-price`, `quant-model-selection`,
`looking-inside-the-black-box`, `microstructural-features-for-market`).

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
- SAR baseline (`seasonality-VRP`): vol_t ~ a·vol_{t-1} + b·vol_{t-S} +
  c·vol_{t-W} with S = session length, W = week — cheap seasonal comparator;
  any Phase-2+ model must beat it, not just EWMA.
- Volume facts (`dance-of-volume`, `LOB-properties`): trade count ~ AR(1)
  w/ clustered spikes, volume mean-reverts to its mode, volume↑ ⇒ |r|↑
  contemporaneously, convex volume-vs-count relation -> avg trade size is
  a separate seasonal state var, not redundant with count.

## Phase 2 — vol core (working: EWMA + EGARCH(1,1))

- Spec (trade-clock, as in mm/vol.py):
    log h_t = w + b·log h_{t-1} + a·z_{t-1} + g·(|z_{t-1}| - E|z|) + th'x_t,
    z ~ Student-t_nu;  target y = log RV_n over next n trades.
- Scoring: QLIKE(f, y) = y/exp(f) - log(y/exp(f)) - 1 — proper even
  though f is in log space (optimize exp(f) vs exp(y)).
- Diagnostics suite per VERTOX: QLIKE primary, MSE (outliers), cumulative
  QLIKE, forecast-vs-realized (underprediction ok), residual ACF+normality.
- EGARCH-X drivers (replacing entropy), priority order:
  trade_intensity(+innovations) > Hawkes branching n > flat_share > spread/depth_l5.
- Driver selection protocol (`quant-model-selection` + `causality`):
  forward-stepwise over candidate drivers, accept iff (a) partial QLIKE
  gain vs nested model AND (b) BIC improvement AND (c) driver Granger-
  causes RV residuals (or directed-information > 0 conditioned on rest).
  Prevents correlated-driver bloat; BIC penalty honest about df.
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
   Interpretability (`looking-inside-the-black-box`): SHAP + ICE/ALE
   curves on top features, Friedman-H for interactions; if importance
   concentrates on one redundant feature -> dead end, stop early.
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
     lambda(t) = mu + sum_{t_i<t} [ a1 e^{-b1 (t-t_i)} + a2 e^{-b2 (t-t_i)} ]
     branching n = a1/b1 + a2/b2  (require n < 1; near-1 = reflexive mkt)
     compensator: Lambda_i = int_{t_{i-1}}^{t_i} lambda(u) du
     (closed form per interval; u_i = 1 - exp(-Lambda_i) must look Unif)
4. Multivariate marked Hawkes: buy<->sell, marks = size, g(w)=sqrt/log/power
   - excitation matrix A_ab; branching = spectral radius(A) * E[g(w)]
   - LOB-facts priors for marks: side persistence (buy->buy runs beyond
     multi-level sweeps), size ~ AR(1) + clustered spikes -> marks must be
     heavy-tailed (log/power, not exp); sizes correlated with book depth.
Products: lambda nowcast, P(N_{t,t+h} > K), branching ratio, surprise N - Lambda
-> EGARCH-X exog.
- Fill-intensity link (`how-mm-models-work`): fill prob ~ Λ·exp(-κδ) where
  δ = quote distance — κ estimable from our own OrderLog (fill events vs
  depth); same exponential family as GLM/Hawkes => Phase-3 outputs feed
  Phase-6 quoting directly.

## Phase 4 — join + regimes

- Verify Var_clock = sigma^2_trade * Lambda identity on data.

### 4a. HMM implementation spec (`regime-switching` + `fitting-regime` — full recipe)

Regime hypothesis: x_t | s_t=i ~ F_i stationary, s_t persistent first-order
Markov. Emission vector (their 5-feature set, ~identical to ours):

    x_t = ( log(rv_t + eps),            # rolling 60-bar std of log-returns
            log(1 + spread_bps_t),      # spread = tick multiples -> check
            imbalance_t,                # (B - A)/(B + A), best level
            log(depth_t),               # A + B at top
            log(1 + tick_count_t) )     # quote-update intensity per bar
    # our extension: + lambda_hat, branching n from Phase 3

Prep (author's advice, all causal):
- EMA-smooth the spiky features (spread/imb/depth/count are needles).
- Diagnose first: discreteness (spread sits on tick grid — log-spread
  stays ugly, keep anyway), zeros, tails.
- Robust standardization: MAD x 1.4826; fallback IQR/1.349; fallback Std.
  Clip |z| > 6.
- First-order test on proxy regime (vol-quantile threshold):
  P(s_t | s_{t-1}, s_{t-2}) must not depend on s_{t-2} — his proxy
  FAILED (memory > 1 lag) -> motivation for hidden states, not a reason
  to skip the check.

Inference (all in LOG-SPACE — mandatory vs underflow):
- Forward:  a_1(j) = pi_j b_j(x_1);
            a_t(j) = b_j(x_t) * sum_i a_{t-1}(i) A_ij        — O(T K^2)
- Backward: b_T(j) = 1;
            b_t(j) = sum_i b_{t+1}(i) b_i(x_{t+1}) A_ji
- Filtered (live nowcast):  P(s_t=j | x_{1:t}) = a_t(j) / sum a_t
- Smoothed (analysis):      gamma_t(j) ~ a_t(j) b_t(j)
- Transition occupancy:     xi_t(i,j) = a_t(i) A_ij b_j(x_{t+1}) b_{t+1}(j)
  -> E[N_ij] = sum_t xi_t(i,j)
- Diag-Gaussian emission, closed form:
    log b_j(x) = -D/2 log(2pi) - 1/2 sum_d log s2_jd
                 - 1/2 sum_d (x_d - mu_jd)^2 / s2_jd

Baum-Welch (EM), closed-form M-step:
    pi_i   = gamma_1(i)
    A_ij   = sum_t xi_t(i,j) / sum_t gamma_t(i)
    mu_i   = sum_t gamma_t(i) x_t / sum_t gamma_t(i)
    s2_id  = sum_t gamma_t(i) (x_td - mu_id)^2 / sum_t gamma_t(i)
- Variance floor ~1e-6 (singular-state guard).
- Multi-start REQUIRED (local maxima); he fits on 10% subsample.
- Init: GMM on same features -> mu, Sigma, pi from clusters, A from
  cluster-label transition counts. If min GMM weight < 0.1 (outlier
  cluster) -> fallback init from vol-proxy regimes with A shrunk toward
  high persistence.
- Viterbi: d_t(j) = b_j(x_t) max_i[d_{t-1}(i) A_ij] + backpointers;
  expected duration E[D_i] = 1/(1 - A_ii). His K=2 fit: low-vol/liquid
  vs high-vol/illiquid, durations 3249/2079 bars.

### 4b. Extensions (`advanced-regime-algorithms`)

- Sticky Dirichlet prior on transition rows (MAP-EM): A_ij ~ Dir(k0..kK-1),
  update A_ij ~ sum_t xi_t(i,j) + (k_ij - 1)_+ — kills chatter when
  emissions overlap.
- HSMM check: HMM => geometric durations (memoryless). If Viterbi-run
  durations reject geometric, fit explicit p_i(d) (empirical/NegBin) —
  his subset agreement HMM vs HSMM was 0.95, so check before paying cost.
- TVTP diagnostic: logistic regression of switch events 1{s_{t+1} != s_t}
  on covariates (branching n, hour, |imb|) — significance => covariate-
  driven switching is real signal for Phase 3, not transition noise.
- BOCPD alongside HMM: run-length posterior with hazard H(r) — detects
  structural breaks that HMM's recurrent-state model smooths over.
- GMM baseline sanity: if HMM smoothed labels ~= GMM labels, temporal
  dependence adds little — justify the extra machinery.

- Regime-conditioned EGARCH: params binned per regime or regime-prob
  drivers in the X-term.

## Phase 4b — forecast combination (new, cheap + guaranteed)

Combine {EWMA, EGARCH, CatBoost, sigma2·Λ-decomposed} log-RV forecasts:
- Aggregating Forecaster (`optimally-combining-forecasts`): rescale
  preds+outcome to [0,1] via (x+M)/2M; per round:
      r_t = 1/2 + (1/4)·( LogSumExp_i(-2L_i - 2(f_i-1)^2)
                          - LogSumExp_i(-2L_i - 2 f_i^2) )
      p_hat = clip(r_t, 0, 1);  L_i += (f_i - y)^2
  Regret ≤ ln(N)/2 vs best fixed expert — minimax optimal under square
  loss, ~60 lines, no tuning. Experts feed it daily/per-fold preds.
- Polynomial discounting beta_k=(k+1)^{-a} when regimes switch — optimal
  a tracks regime persistence (slow regimes → small a; too-large a chases
  noise and UNDERPERFORMS static mix); sweep a in {0.1,0.3,0.9} on folds;
  truncated window W for O(W) updates.
- Alternative adaptive combiner: ARCOR (`model-that-adapts`):
      w += Sigma x (y - w'x) / (r + x' Sigma x)
      Sigma -= (Sigma x x' Sigma) / (r + x' Sigma x)     [Sherman-Morrison]
      if lambda_min(Sigma) < eps: Sigma <- a·I           [reset, w kept]
  Adapts aggressively post-break, freezes in stability. Also usable as
  the EGARCH-X coefficient learner itself (replaces refit walk-forward).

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
  NGBoost quantiles themselves). Details from article: pinball-loss
  quantile heads (τ=α/2, 1−α/2), nonconformity s=max(q_lo−y, y−q_hi),
  α_t adapts via α_t += γ(α−err_t), γ≈0.01 (or AgACI multi-γ).
- Conditional EVT tail (`firms-measure-tail-risk`): filter returns through
  EGARCH σ_t → fit GPD to std-residual exceedances over u≈95% →
  closed-form conditional VaR/ES. Tail shape ξ survives GARCH filtering
  (ξ≈0.23 on BTC) — GARCH removes clustering, not the tail. Complements
  NGBoost ν with a semiparametric extreme layer.

## Phase 6 — downstream (MM hooks)

Quote width = f(forecast, interval) discrete-by-regime or interpolated
(`microstructural-vol-model`: quantile regimes + piecewise interp w/
non-zero floor); stop-quoting on toxic flow. No fair value.
- Anchors (`market-making-models`): A&S reservation r = s − q·γ·σ²,
  spread = γσ² + (2/γ)·ln(1+γ/k) — σ̂_t and σ-interval from Phases 2/5
  plug straight in.
- Toxicity (`mm-toxicity`): primary metric = own-fill markout curves by
  context (hour, regime, fill size); VPIN/order-imbalance/spread as
  secondary; ML-on-book-state noted as the one place it worked for him.
- Fill model: Λ·exp(−κ·δ) — κ from Phase-3 estimation on our data.
- Discrete realities (`discrete-market-making`, `queue-position`): CNYRUB
  tick vs typical spread decides if quoting is spread-choice or
  queue-priority problem; particle-filter queue position if we quote.

## Methodology gates (all phases, from `backtests-lie` + `common-mistakes`)

- Null-environment falsification on the full eval pipeline: white noise,
  regime-vol, bid-ask bounce, one-factor, and **GARCH(1,1) null** — run
  candidate model + scoring on M=100 sims each; if it finds "signal" >
  5% of runs in envs where none exists, pipeline is broken, fix before
  trusting results. GARCH-null specifically guards vs vol-clustering
  artefacts looking like predictability.
- ΔZ inflation diagnostic: Z_IS* vs Z_OOS* gap vs expected null gap —
  quantifies search inflation, ties to K_eff (`effective-number-of-
  tested`: Monte-Carlo expected max Z² under expert-correlation Σ).
- MRP monitoring (`strategy-decay`): worst-regime QLIKE (not mean) as
  the deploy/no-deploy bound; live QLIKE under it -> pull the plug flag.
- Filtration discipline: every feature must be F_{t-1}-measurable —
  no full-sample normalization (vol scaling, PCA, feature selection
  all fit per-fold only).

## Sequencing

P0 -> P1 -> P3 -> P2-exog -> P2b (CatBoost on P1+P3 features) -> P4 ->
P4b (combination) -> P5; SV/rough/NARX-torch deferred until core OOS
QLIKE stable. Every phase runs through /experiment EXP-dirs +
USAGE_LOG registry.
