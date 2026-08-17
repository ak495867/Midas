# Midas CLI

## Inspect an input file

```bash
midas inspect --input data/market.csv
```

The command reports row count, normalized columns, date range, and the inferred data regime.

## Fit a model

```bash
midas fit \
  --input data/market.parquet \
  --output artifacts/midas.json \
  --execution-horizon 1 \
  --recovery-horizon 6 \
  --volatility-window 20 \
  --participation-window 20 \
  --interval-level 0.9
```

The fit command uses a chronological split. The final calibration fraction is withheld from coefficient fitting and is used to set empirical interval radii.

The optional `--frequency` flag resamples time-indexed inputs before feature construction. It supports pandas offset aliases such as `15min`, `1h`, and `1D`.

## Generate predictions

```bash
midas predict \
  --model artifacts/midas.json \
  --input data/market.csv \
  --output artifacts/predictions.csv
```

The output can be CSV or Parquet based on the output suffix.

## Evaluate a saved model

```bash
midas evaluate \
  --model artifacts/midas.json \
  --input data/market.parquet \
  --output artifacts/metrics.json
```

Evaluation reports mean absolute error, root mean squared error, signed bias, empirical interval coverage, and mean interval width for temporary and permanent impact.

## Recommended workflow

Use `inspect` before `fit` to verify timestamp parsing and regime detection. Fit separate artifacts for materially different assets or sampling intervals unless a pooled model has been explicitly validated. Evaluate results on a chronological holdout and stratify diagnostics by volatility, spread, and event size.
