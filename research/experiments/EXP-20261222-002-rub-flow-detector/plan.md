# EXP-20261222-002 — rub_flow idea 2: detector of informed execution

Mode: Exploration (P0-P3) -> Validation (P4-P5).
Notebooks: `python/notebooks/alphas/rub_flow/` (00, 01 shared; 2x_* detector).
Shared universe and event table with EXP-20261222-001.

## Hypothesis
Informed players (exporters, importers, banks) execute large parent
orders either as quasi-periodic slices (TWAP/POV, often spot) or as
simultaneous blocks across several instruments. A causal detector finds
the execution early enough that a same-direction position earns positive
net markout on 1-60 s.

Provenance: slow information / order splitting (Lillo-Mike-Farmer).
Crowding: hard to see (anonymous L3, needs fingerprinting), hard to
execute (detection delay vs false alarms).

## Detectors (all thresholds in sigma/lambda-normalized units, trade time)
- CUSUM / BOCPD on normalized signed aggressor flow; threshold by ROC
  (detection delay vs false-alarm rate).
- HMM/HSMM on trade signs (Vaglica-Lillo-Mantegna patches).
- Periodicity of order clusters (side, size, depth): H-test / Z^2_m on
  event times, periods 1 s - 10 min; epoch folding as confirmation.
- Coincidences within 5 ms across instruments vs jitter null (multi-
  instrument blocks), separated from arb hedges.
- CBR budget-rule flow in CNYRUB_TOM = detector calibration only (H2.0);
  its daily direction is public and priced, never traded.

## Hypotheses and falsifiers
- H2.0 detector recovers the CBR uniform intraday flow in TOM with the
  published sign. Falsifier: not found -> detector insensitive, stop.
- H2.1 markout from DETECTION time t_d (not oracle start) > costs on
  1-60 s. Falsifier: markout from t_d <= 0.
- H2.2 continuation probability grows with run age L (LMF), price move
  ~ sqrt(Q_remaining). Falsifier: flat in L.
- H2.3 multi-instrument blocks have more permanent impact than
  single-instrument series.
- H2.4 spot slicing with low cross-instrument participation: revert or
  continue? (links to idea 1: fade single sweeps vs follow series).

## Metric, sizing, OOS
Markout from t_d in sigma units at {1,2,5,10,30,60} s + cost of delay vs
oracle start. Sizing/stops calibrated on the same CVaR frontier as
EXP-001. Same dates/split as EXP-001.
