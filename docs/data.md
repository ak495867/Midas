# Midas data contract

Midas accepts tabular data from CSV and Parquet files. Column names are normalized case-insensitively and common vendor aliases are mapped to canonical names.

| Canonical field | Common aliases | Meaning |
| --- | --- | --- |
| timestamp | time, datetime, date, ts | Observation time |
| close | c, last, price | Reference price fallback |
| volume | vol, qty, quantity, size | Event or bar volume |
| vwap | volume_weighted_price | Reference execution price |
| side | aggressor_side, trade_side, direction | Signed event direction |
| bid_price | bid, best_bid | Best bid |
| ask_price | ask, best_ask | Best ask |
| bid_size | bid_qty, best_bid_size | Best bid displayed size |
| ask_size | ask_qty, best_ask_size | Best ask displayed size |
| queue_ahead | queue_position, ahead_qty | Quantity ahead in the queue |

A valid input must contain `timestamp` and one of `close`, `vwap`, or both `bid_price` and `ask_price`. If volume is absent, Midas uses one unit per observation unless both top-of-book sizes are present.

## OHLCV mode

OHLCV mode requires timestamp, close, and volume. Open, high, low, and VWAP are optional. Direction is inferred from the sign of the reference-price change and carried forward over zero-return observations. The model can therefore operate on bar data without trade direction or order-book data.

OHLCV mode does not observe the aggressor side, queue position, displayed depth, cancellations, hidden liquidity, or replenishment. Its results are conditional bar-level estimates and should be interpreted separately from event-level microstructure estimates.

## Trade mode

Trade mode is activated when `side` or `trade_id` is present. A side value can be a signed numeric field or a textual buy/sell label. The canonicalizer accepts common labels such as `buy`, `sell`, `bid`, `ask`, `long`, and `short`.

## Depth mode

Depth mode is activated when bid price, ask price, bid size, and ask size are all present. Midas adds spread, depth imbalance, and log depth features. Queue position is added when `queue_ahead` is present.

## Time handling

Timestamps are converted to UTC, invalid timestamps are discarded, observations are sorted, and duplicate timestamps retain the last observation. Resampling through the CLI occurs after normalization.
