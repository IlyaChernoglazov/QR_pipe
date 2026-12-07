# Sanity — EXP-20261207-002
- taker_rows == bars.sum_n_trades on all 8 symbol-days (69991/13544/
  41314/196786 on 10-21) -> pairing semantics correct, no unpaired rows.
- poisson_fit on exponential spacings passes KS; GLM recovers theta;
  synthetic cluster process -> branching < 1 (test_mm_intensity.py 5/5).
- Hawkes params sane: mu < observed rate; kernel mass*mark < 1.
- bar=event built with zero malformed/single_row/missing_trade_id.
