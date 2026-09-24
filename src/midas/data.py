from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

ALIASES: dict[str, tuple[str, ...]] = {
    "timestamp": ("timestamp", "time", "datetime", "date", "ts"),
    "symbol": ("symbol", "ticker", "instrument", "asset"),
    "open": ("open", "o"),
    "high": ("high", "h"),
    "low": ("low", "l"),
    "close": ("close", "c", "last", "price"),
    "volume": ("volume", "vol", "qty", "quantity", "size"),
    "vwap": ("vwap", "volume_weighted_price"),
    "side": ("side", "aggressor_side", "trade_side", "direction"),
    "trade_id": ("trade_id", "id", "match_id"),
    "bid_price": ("bid_price", "bid", "best_bid"),
    "ask_price": ("ask_price", "ask", "best_ask"),
    "bid_size": ("bid_size", "bid_qty", "best_bid_size"),
    "ask_size": ("ask_size", "ask_qty", "best_ask_size"),
    "event_type": ("event_type", "type", "book_event"),
    "level": ("level", "book_level", "depth_level"),
    "queue_ahead": ("queue_ahead", "queue_position", "ahead_qty"),
}


def _normalise_name(name: object) -> str:
    value = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    return value


def canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = {_normalise_name(column): column for column in frame.columns}
    rename: dict[object, str] = {}
    for canonical, aliases in ALIASES.items():
        for alias in aliases:
            if alias in normalized:
                rename[normalized[alias]] = canonical
                break
    result = frame.rename(columns=rename).copy()
    if "timestamp" not in result:
        raise ValueError("input data must contain a timestamp column")
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True, errors="coerce")
    result = result.dropna(subset=["timestamp"]).sort_values("timestamp")
    result = result.drop_duplicates(subset=["timestamp"], keep="last")
    result = result.reset_index(drop=True)
    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "vwap",
        "bid_price",
        "ask_price",
        "bid_size",
        "ask_size",
        "level",
        "queue_ahead",
    ]
    for column in numeric_columns:
        if column in result:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    if "close" not in result:
        if "vwap" in result:
            result["close"] = result["vwap"]
        elif "bid_price" in result and "ask_price" in result:
            result["close"] = (result["bid_price"] + result["ask_price"]) / 2
        else:
            raise ValueError(
                "input data must contain close, vwap, or bid and ask prices"
            )
    if "volume" not in result:
        if "bid_size" in result and "ask_size" in result:
            result["volume"] = result[["bid_size", "ask_size"]].sum(axis=1)
        else:
            result["volume"] = 1.0
    result = result[result["close"].gt(0)].copy()
    result["volume"] = result["volume"].fillna(0.0).clip(lower=0.0)
    return result


def load_market_data(
    path: str | Path, columns: Iterable[str] | None = None
) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(source, usecols=list(columns) if columns else None)
    elif suffix in {".parquet", ".pq"}:
        try:
            frame = pd.read_parquet(source, columns=list(columns) if columns else None)
        except ImportError as exc:
            raise ImportError("Parquet input requires pyarrow or fastparquet") from exc
    else:
        raise ValueError("supported input formats are .csv, .parquet, and .pq")
    return canonicalize_columns(frame)


def infer_data_regime(frame: pd.DataFrame) -> str:
    columns = set(frame.columns)
    if {"bid_price", "ask_price", "bid_size", "ask_size"}.issubset(columns):
        return "depth"
    if "side" in columns or "trade_id" in columns:
        return "trades"
    return "ohlcv"
