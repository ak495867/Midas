import json

import numpy as np
import pandas as pd

from midas import ImpactConfig, MarketImpactModel, load_model, save_model


def make_frame(rows: int = 160) -> pd.DataFrame:
    timestamp = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC")
    index = np.arange(rows)
    close = 100.0 + np.cumsum(0.001 * np.sin(index / 2.0) + 0.002)
    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "open": close - 0.01,
            "high": close + 0.08,
            "low": close - 0.08,
            "close": close,
            "volume": 1000.0 + 100.0 * np.cos(index / 5.0),
        }
    )


def test_fit_predict_and_evaluate() -> None:
    frame = make_frame()
    config = ImpactConfig(
        min_observations=30, volatility_window=8, participation_window=8
    )
    model = MarketImpactModel(config).fit(frame)
    predictions = model.predict(frame)
    metrics = model.evaluate(frame)
    assert len(predictions) == metrics["rows"]
    assert predictions["temporary_lower"].le(predictions["temporary_upper"]).all()
    assert predictions["permanent_lower"].le(predictions["permanent_upper"]).all()
    assert metrics["temporary_impact"]["interval_width"] >= 0.0


def test_json_round_trip(tmp_path) -> None:
    frame = make_frame()
    model = MarketImpactModel(ImpactConfig(min_observations=30)).fit(frame)
    path = tmp_path / "model.json"
    save_model(model, path)
    restored = load_model(path)
    left = model.predict(frame)
    right = restored.predict(frame)
    np.testing.assert_allclose(left["temporary_impact"], right["temporary_impact"])
    payload = json.loads(path.read_text())
    assert payload["schema_version"] == 1


def test_model_rejects_short_data() -> None:
    frame = make_frame(30)
    try:
        MarketImpactModel(ImpactConfig(min_observations=50)).fit(frame)
    except ValueError as error:
        assert "valid observations" in str(error)
    else:
        raise AssertionError("short data should be rejected")
