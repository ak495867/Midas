import json

import pandas as pd

from midas.cli import main


def test_cli_fit_predict(tmp_path) -> None:
    rows = 100
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=rows, freq="h"),
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0 + pd.Series(range(rows)) * 0.01,
            "volume": 1000.0,
        }
    )
    source = tmp_path / "input.csv"
    artifact = tmp_path / "model.json"
    output = tmp_path / "predictions.csv"
    frame.to_csv(source, index=False)
    assert (
        main(
            [
                "fit",
                "--input",
                str(source),
                "--output",
                str(artifact),
                "--min-observations",
                "20",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "predict",
                "--model",
                str(artifact),
                "--input",
                str(source),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert output.exists()
    predictions = pd.read_csv(output)
    assert len(predictions) > 0
    payload = json.loads(artifact.read_text())
    assert payload["models"]
