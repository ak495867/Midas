from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .config import ImpactConfig
from .data import infer_data_regime, load_market_data
from .model import MarketImpactModel
from .serialization import load_model, save_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="midas")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("--input", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--frequency")
    fit.add_argument("--execution-horizon", type=int, default=1)
    fit.add_argument("--recovery-horizon", type=int, default=6)
    fit.add_argument("--volatility-window", type=int, default=20)
    fit.add_argument("--participation-window", type=int, default=20)
    fit.add_argument("--calibration-fraction", type=float, default=0.2)
    fit.add_argument("--interval-level", type=float, default=0.9)
    fit.add_argument("--regularization", type=float, default=1.0)
    fit.add_argument("--min-observations", type=int, default=50)
    predict = commands.add_parser("predict")
    predict.add_argument("--model", required=True)
    predict.add_argument("--input", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--frequency")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--input", required=True)
    evaluate.add_argument("--output")
    evaluate.add_argument("--frequency")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--input", required=True)
    return parser


def _resample(frame: pd.DataFrame, frequency: str | None) -> pd.DataFrame:
    if not frequency:
        return frame
    indexed = frame.set_index("timestamp")
    aggregations: dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "vwap": "mean",
        "bid_price": "last",
        "ask_price": "last",
        "bid_size": "last",
        "ask_size": "last",
        "queue_ahead": "last",
    }
    selected = {
        column: method for column, method in aggregations.items() if column in indexed
    }
    result = indexed.resample(frequency).agg(selected).dropna(how="all").reset_index()
    return result


def _write_frame(frame: pd.DataFrame, path: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() in {".parquet", ".pq"}:
        try:
            frame.to_parquet(destination, index=False)
        except ImportError as exc:
            raise SystemExit("Parquet output requires pyarrow or fastparquet") from exc
    else:
        frame.to_csv(destination, index=False)


def _fit(args: argparse.Namespace) -> int:
    frame = _resample(load_market_data(args.input), args.frequency)
    config = ImpactConfig(
        execution_horizon=args.execution_horizon,
        recovery_horizon=args.recovery_horizon,
        volatility_window=args.volatility_window,
        participation_window=args.participation_window,
        calibration_fraction=args.calibration_fraction,
        interval_level=args.interval_level,
        regularization=args.regularization,
        min_observations=args.min_observations,
    )
    model = MarketImpactModel(config).fit(frame)
    save_model(model, args.output)
    print(
        json.dumps(
            {
                "model": args.output,
                "data_regime": model.regime,
                "features": model.feature_names,
            },
            indent=2,
        )
    )
    return 0


def _predict(args: argparse.Namespace) -> int:
    frame = _resample(load_market_data(args.input), args.frequency)
    predictions = load_model(args.model).predict(frame)
    _write_frame(predictions, args.output)
    print(json.dumps({"predictions": args.output, "rows": len(predictions)}, indent=2))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    frame = _resample(load_market_data(args.input), args.frequency)
    metrics = load_model(args.model).evaluate(frame)
    payload = json.dumps(metrics, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


def _inspect(args: argparse.Namespace) -> int:
    frame = load_market_data(args.input)
    payload = {
        "rows": len(frame),
        "columns": list(frame.columns),
        "start": frame["timestamp"].min().isoformat() if len(frame) else None,
        "end": frame["timestamp"].max().isoformat() if len(frame) else None,
        "data_regime": infer_data_regime(frame),
    }
    print(json.dumps(payload, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "fit":
        return _fit(args)
    if args.command == "predict":
        return _predict(args)
    if args.command == "evaluate":
        return _evaluate(args)
    return _inspect(args)


if __name__ == "__main__":
    raise SystemExit(main())
