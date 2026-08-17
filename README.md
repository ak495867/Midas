# Midas

Midas is a research-grade Python library for estimating temporary and permanent market impact from order-book events, trades, and OHLCV data. It is designed for historical research, execution-cost analysis, and model comparison rather than live order routing.

The model combines a common impact target definition with feature families that degrade gracefully as data becomes less granular. With full depth data it can use signed order flow, spread, depth, queue position, and liquidity imbalance. With trades it can use signed volume, participation, volatility, and spread proxies. With OHLCV alone it estimates impact from signed or unsigned volume, range-based volatility, turnover proxies, and forward price response. The output includes point estimates, calibrated empirical intervals, feature coverage, and diagnostics.

## Research basis

Midas separates the response measured during an execution horizon from the response remaining after a recovery horizon. This operationalizes temporary and permanent impact without assuming a single universal impact curve. The feature design is motivated by empirical and theoretical work on concave impact, order-flow persistence, spread, volatility, depth, and queue conditions.

The implementation deliberately exposes the definitions of horizons, signs, normalization, and uncertainty calibration so that a research project can replace any component without rewriting ingestion or evaluation.

## Installation

```bash
python -m pip install -e .
python -m pip install -e '.[parquet,dev]'
```

## Quick start

```bash
midas fit \
  --input data/ohlcv.parquet \
  --output artifacts/midas.json \
  --time-column timestamp \
  --price-column close \
  --volume-column volume \
  --frequency 1h \
  --execution-horizon 1 \
  --recovery-horizon 6

midas predict \
  --model artifacts/midas.json \
  --input data/ohlcv.parquet \
  --output artifacts/predictions.csv
```

The same workflow accepts CSV files. Parquet support requires `pyarrow`.

## Input schemas

Midas accepts normalized column aliases and does not require a single vendor schema. The loader maps common names to canonical fields.

| Data family | Required fields | Optional fields |
| --- | --- | --- |
| OHLCV | timestamp, close, volume | open, high, low, vwap, symbol |
| Trades | timestamp, price, size | side, trade_id, symbol |
| Top of book | timestamp, bid_price, ask_price | bid_size, ask_size, symbol |
| Depth events | timestamp, price, size | side, event_type, level, queue_ahead, symbol |

For OHLCV-only data, directional labels are inferred from close-to-close price movement using a configurable zero-return policy. When `side` exists on trade data, it is used directly. The loader preserves additional columns for future feature adapters.

## Python API

```python
from midas import ImpactConfig, MarketImpactModel, load_market_data

frame = load_market_data("data/ohlcv.csv")
config = ImpactConfig(execution_horizon=1, recovery_horizon=6, interval_level=0.90)
model = MarketImpactModel(config)
model.fit(frame)
predictions = model.predict(frame)
print(predictions[["temporary_impact", "permanent_impact", "temporary_lower", "temporary_upper"]])
```

## Model outputs

Each prediction row contains the event timestamp, signed event scale, temporary impact, permanent impact, total impact, interval bounds, coverage information, and the data regime used by the model.

The impact targets are normalized by local volatility and expressed in return units after denormalization. The default point estimator is a regularized linear model over signed nonlinear feature transforms. The uncertainty layer uses out-of-sample residual calibration and finite-sample empirical quantiles. The design is transparent and deterministic when a seed is supplied.

## Design principles

Midas is built around five principles:

1. Data resolution should determine feature availability rather than invalidate the entire sample.
2. Temporary and permanent impact should be estimated as distinct targets.
3. Uncertainty should be reported with every prediction.
4. Normalization should make cross-asset and cross-regime comparisons explicit.
5. Leakage controls should be visible in the API and testable in research workflows.

## Repository layout

```text
Midas/
├── src/midas/
│   ├── cli.py
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   ├── schemas.py
│   └── serialization.py
├── tests/
├── examples/
├── docs/
├── pyproject.toml
├── LICENSE
└── README.md
```

## Research limitations

OHLCV-only inference cannot identify queue position, aggressor side, hidden liquidity, or order-book replenishment. Its impact estimates are therefore conditional statistical estimates based on bar-level observables and should not be interpreted as causal microstructure measurements. The model is not a trading strategy, execution router, risk limit, or financial recommendation.

## Development

```bash
python -m pytest
ruff check .
mypy src/midas
```

## License

Midas is released under the MIT License.

## References

[1]: https://www.oxford-man.ox.ac.uk/wp-content/uploads/2020/02/Market_Impact.pdf "Market impact and trading profile of large trading orders"
[2]: https://journals.aps.org/pre/abstract/10.1103/PhysRevE.89.042805 "Agent-based models for latent liquidity and concave price impact"
[3]: https://www.tandfonline.com/doi/abs/10.1080/14697680701344515 "Relation between bid–ask spread, impact and volatility in order-driven markets"
[4]: https://www.federalreserve.gov/econres/notes/feds-notes/order-flow-imbalances-and-amplification-of-price-movements-evidence-from-u-s-treasury-markets-20251103.html "Order Flow Imbalances and Amplification of Price Movements"
