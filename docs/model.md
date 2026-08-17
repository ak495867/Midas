# Midas model specification

## Scope

Midas estimates conditional market impact from historical observations. It does not claim that all observed price movement was caused by the measured event. The training target is a forward response associated with an event-scale proxy and is intended for comparative research.

## Canonical targets

Let `p_t` be the reference price, `p_{t+h_e}` the price after the execution horizon, and `p_{t+h_e+h_r}` the price after the recovery horizon.

The signed total response is

`y_total = sign_t * log(p_{t+h_e} / p_t)`

The signed permanent response is

`y_permanent = sign_t * log(p_{t+h_e+h_r} / p_t)`

The signed temporary response is

`y_temporary = y_total - y_permanent`

The implementation estimates the two targets jointly through a shared feature matrix and independent regularized regressions. This keeps the target definitions explicit and allows users to compare the near-term response with the residual response after recovery.

## Event direction

Trade direction is taken from a normalized side field where buy is positive and sell is negative. If side is absent, the loader infers direction from the sign of the reference-price change. Zero returns inherit the most recent nonzero direction, with a neutral default at the beginning of a series.

For OHLCV data, this direction is a bar-level proxy, not a reconstructed aggressor label. For bar data containing `vwap`, Midas uses it as the execution reference when available and otherwise uses the close.

## Features

Feature construction is regime-aware.

| Feature family | Full depth | Trades | OHLCV |
| --- | ---: | ---: | ---: |
| Signed event scale | Yes | Yes | Proxy |
| Log volume and participation | Yes | Yes | Yes |
| Realized volatility | Yes | Yes | Yes |
| Spread in volatility units | Yes | Proxy | Proxy |
| Depth imbalance | Yes | No | No |
| Queue position | Yes | No | No |
| Order-flow imbalance | Yes | Yes | No |
| Range efficiency | No | No | Yes |

All rolling features use backward-looking windows. Forward targets are computed only after feature construction, and rows without complete future outcomes are removed.

## Normalization

The default response normalization uses the local realized volatility multiplied by the square root of the execution horizon. Feature scales use log transforms for nonnegative variables and clipped z-scores for state variables. This reduces the influence of extreme observations while retaining their direction.

## Estimator

The default estimator is ridge regression with an intercept, standardized features, and a configurable regularization strength. A separate estimator is fit for temporary and permanent impact. The model stores feature means, scales, coefficients, intercepts, and target scales so prediction is independent of the training runtime.

## Uncertainty

The model reserves a chronological calibration tail that is not used for fitting. It predicts that tail, computes absolute residuals, and stores an empirical conformal radius for each target. Prediction intervals are centered on the fitted point estimate and widened by the target-specific calibration radius. The reported interval level is explicit in the serialized artifact.

This is marginal empirical coverage under exchangeability assumptions. It is not a guarantee of conditional coverage in a changing market regime. Users should evaluate coverage by asset, time period, volatility regime, and data resolution.

## Data leakage controls

The default split is chronological. Rolling feature windows use only observations at or before the prediction timestamp. Future observations are used only to construct the target and are removed from the feature matrix before fitting. Calibration observations are kept after the training cutoff.

## Evaluation

Recommended research diagnostics include out-of-sample mean absolute error, root mean squared error, signed bias, interval coverage, interval width, rank correlation, and error conditional on volatility, spread, participation, and event-size buckets. Results should be reported separately for OHLCV, trade, and depth regimes.

## References

[1]: https://www.oxford-man.ox.ac.uk/wp-content/uploads/2020/02/Market_Impact.pdf "Market impact and trading profile of large trading orders"
[2]: https://journals.aps.org/pre/abstract/10.1103/PhysRevE.89.042805 "Agent-based models for latent liquidity and concave price impact"
[3]: https://www.tandfonline.com/doi/abs/10.1080/14697680701344515 "Relation between bid–ask spread, impact and volatility in order-driven markets"
[4]: https://pubsonline.informs.org/doi/abs/10.1287/mnsc.2023.03371 "Queuing uncertainty of limit orders"
