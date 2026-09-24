import numpy as np
import pandas as pd

from midas.config import ImpactConfig
from midas.data import canonicalize_columns, infer_data_regime
from midas.features import build_features


def make_ohlcv(rows: int = 80) -> pd.DataFrame:
    timestamp = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC")
    close = 100.0 + np.linspace(0.0, 4.0, rows) + np.sin(np.arange(rows) / 3.0)
    return pd.DataFrame(
        {
            "datetime": timestamp,
            "Open": close - 0.2,
            "High": close + 0.5,
            "Low": close - 0.5,
            "Close": close,
            "Volume": np.linspace(100.0, 300.0, rows),
        }
    )


def test_canonicalize_ohlcv_aliases() -> None:
    frame = canonicalize_columns(make_ohlcv())
    assert {"timestamp", "open", "high", "low", "close", "volume"}.issubset(
        frame.columns
    )
    assert frame["timestamp"].dt.tz is not None
    assert infer_data_regime(frame) == "ohlcv"


def test_build_features_for_ohlcv() -> None:
    frame = canonicalize_columns(make_ohlcv())
    result = build_features(frame, ImpactConfig(min_observations=10))
    assert result.regime == "ohlcv"
    assert len(result.features) > 0
    assert {"temporary_impact", "permanent_impact", "total_impact"}.issubset(
        result.targets.columns
    )


def test_depth_regime_is_detected() -> None:
    frame = canonicalize_columns(
        pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=4, freq="min"),
                "bid": [99.0, 99.1, 99.2, 99.1],
                "ask": [101.0, 101.1, 101.2, 101.1],
                "bid_qty": [100, 110, 120, 105],
                "ask_qty": [90, 100, 110, 115],
            }
        )
    )
    assert infer_data_regime(frame) == "depth"
