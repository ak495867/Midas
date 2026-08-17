from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rows = 240
    index = np.arange(rows)
    timestamp = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC")
    close = 100.0 + np.cumsum(0.003 * np.sin(index / 5.0) + 0.001)
    frame = pd.DataFrame(
        {
            "timestamp": timestamp,
            "open": close - 0.02,
            "high": close + 0.10,
            "low": close - 0.10,
            "close": close,
            "volume": 1000.0 + 250.0 * (1.0 + np.cos(index / 11.0)),
        }
    )
    destination = Path(__file__).with_name("ohlcv.csv")
    frame.to_csv(destination, index=False)
    print(destination)


if __name__ == "__main__":
    main()
