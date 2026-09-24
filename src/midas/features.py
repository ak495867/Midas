from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ImpactConfig
from .data import infer_data_regime


@dataclass(frozen=True)
class FeatureResult:
    features: pd.DataFrame
    direction: pd.Series
    event_scale: pd.Series
    targets: pd.DataFrame
    regime: str
    coverage: pd.Series
    timestamps: pd.Series


def _safe_log(values: pd.Series) -> pd.Series:
    return np.log1p(values.clip(lower=0.0))


def _parse_direction(value: object) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"buy", "b", "bid", "buyer", "long", "1", "+1", "true"}:
            return 1.0
        if text in {"sell", "s", "ask", "seller", "short", "-1", "false"}:
            return -1.0
        try:
            return float(np.sign(float(text)))
        except ValueError:
            return np.nan
    try:
        return float(np.sign(float(str(value))))
    except (TypeError, ValueError):
        return np.nan


def _direction(frame: pd.DataFrame, reference: pd.Series) -> pd.Series:
    price_direction = np.sign(np.log(reference).diff()).replace(0.0, np.nan)
    if "side" in frame:
        explicit = frame["side"].map(_parse_direction)
        result = explicit.where(explicit.notna(), price_direction)
    else:
        result = price_direction
    result = result.ffill().fillna(1.0)
    return result.astype(float)


def _add_feature(features: dict[str, pd.Series], name: str, values: pd.Series) -> None:
    features[name] = values.replace([np.inf, -np.inf], np.nan)


def build_features(frame: pd.DataFrame, config: ImpactConfig) -> FeatureResult:
    data = frame.copy()
    if "vwap" in data:
        reference = data["vwap"].where(data["vwap"].gt(0), data["close"]).astype(float)
    else:
        reference = data["close"].astype(float)
    direction = _direction(data, reference)
    returns = np.log(reference).diff()
    volume = data["volume"].astype(float).clip(lower=0.0)
    average_volume = volume.rolling(config.participation_window, min_periods=2).mean()
    rolling_volume = volume.rolling(config.participation_window, min_periods=2).sum()
    volatility = returns.rolling(config.volatility_window, min_periods=2).std()
    volatility = volatility.replace(0.0, np.nan)
    volatility_floor = (
        volatility.dropna().quantile(0.1) if volatility.notna().any() else 1e-6
    )
    volatility = volatility.fillna(float(max(volatility_floor, 1e-6)))
    regime = infer_data_regime(data)
    features: dict[str, pd.Series] = {}
    _add_feature(features, "direction", direction)
    _add_feature(features, "signed_log_volume", direction * _safe_log(volume))
    _add_feature(
        features,
        "signed_relative_volume",
        direction * volume / average_volume.replace(0.0, np.nan),
    )
    _add_feature(
        features,
        "signed_log_participation",
        direction
        * _safe_log(
            volume / rolling_volume.replace(0.0, np.nan) * config.participation_window
        ),
    )
    _add_feature(features, "log_volatility", np.log(volatility.clip(lower=1e-8)))
    _add_feature(features, "volatility", volatility)
    feature_available = [
        "signed_log_volume",
        "signed_relative_volume",
        "signed_log_participation",
        "volatility",
    ]
    if {"high", "low"}.issubset(data.columns):
        range_return = np.log(
            (data["high"].clip(lower=1e-12)) / data["low"].clip(lower=1e-12)
        )
        _add_feature(features, "range_volatility", range_return)
        feature_available.append("range_volatility")
    else:
        _add_feature(features, "range_volatility", volatility)
    if {"open", "high", "low"}.issubset(data.columns):
        range_width = (data["high"] - data["low"]).abs().clip(lower=1e-12)
        efficiency = (data["close"] - data["open"]).abs() / range_width
        _add_feature(features, "range_efficiency", efficiency.clip(0.0, 1.0))
        feature_available.append("range_efficiency")
    else:
        _add_feature(features, "range_efficiency", pd.Series(0.5, index=data.index))
    if {"bid_price", "ask_price"}.issubset(data.columns):
        spread = (data["ask_price"] - data["bid_price"]).abs() / reference
        _add_feature(features, "spread", spread)
        _add_feature(
            features,
            "spread_in_volatility_units",
            spread / volatility.replace(0.0, np.nan),
        )
        feature_available.extend(["spread", "spread_in_volatility_units"])
    elif {"high", "low"}.issubset(data.columns):
        spread = (data["high"] - data["low"]).abs() / reference
        _add_feature(features, "spread", spread)
        _add_feature(
            features,
            "spread_in_volatility_units",
            spread / volatility.replace(0.0, np.nan),
        )
        feature_available.extend(["spread", "spread_in_volatility_units"])
    else:
        _add_feature(features, "spread", volatility)
        _add_feature(
            features, "spread_in_volatility_units", pd.Series(1.0, index=data.index)
        )
    if {"bid_size", "ask_size"}.issubset(data.columns):
        total_depth = (data["bid_size"] + data["ask_size"]).clip(lower=1e-12)
        imbalance = (data["bid_size"] - data["ask_size"]) / total_depth
        _add_feature(features, "depth_imbalance", imbalance.clip(-1.0, 1.0))
        _add_feature(features, "log_depth", _safe_log(total_depth))
        feature_available.extend(["depth_imbalance", "log_depth"])
    else:
        _add_feature(features, "depth_imbalance", pd.Series(0.0, index=data.index))
        _add_feature(features, "log_depth", _safe_log(average_volume))
    if "queue_ahead" in data and "log_depth" in features:
        queue = data["queue_ahead"].clip(lower=0.0)
        _add_feature(
            features,
            "queue_fraction",
            queue / np.expm1(features["log_depth"]).clip(lower=1e-12),
        )
        feature_available.append("queue_fraction")
    else:
        _add_feature(features, "queue_fraction", pd.Series(0.0, index=data.index))
    if "side" in data or regime in {"trades", "depth"}:
        _add_feature(
            features,
            "order_flow_imbalance",
            direction * volume / average_volume.replace(0.0, np.nan),
        )
        feature_available.append("order_flow_imbalance")
    else:
        _add_feature(features, "order_flow_imbalance", pd.Series(0.0, index=data.index))
    _add_feature(
        features, "regime_ohlcv", pd.Series(float(regime == "ohlcv"), index=data.index)
    )
    _add_feature(
        features,
        "regime_trades",
        pd.Series(float(regime == "trades"), index=data.index),
    )
    _add_feature(
        features, "regime_depth", pd.Series(float(regime == "depth"), index=data.index)
    )
    feature_frame = pd.DataFrame(features, index=data.index)
    feature_frame = feature_frame.replace([np.inf, -np.inf], np.nan)
    coverage = (
        feature_frame[feature_available].notna().mean(axis=1)
        if feature_available
        else pd.Series(1.0, index=data.index)
    )
    feature_frame = feature_frame.fillna(
        feature_frame.median(numeric_only=True)
    ).fillna(0.0)
    execution_end = config.execution_horizon
    recovery_end = config.execution_horizon + config.recovery_horizon
    total_return = np.log(reference.shift(-execution_end) / reference)
    permanent_return = np.log(reference.shift(-recovery_end) / reference)
    targets = pd.DataFrame(
        {
            "total_impact": direction * total_return,
            "permanent_impact": direction * permanent_return,
        },
        index=data.index,
    )
    targets["temporary_impact"] = targets["total_impact"] - targets["permanent_impact"]
    valid = targets.notna().all(axis=1) & reference.notna() & reference.gt(0)
    return FeatureResult(
        features=feature_frame.loc[valid].reset_index(drop=True),
        direction=direction.loc[valid].reset_index(drop=True),
        event_scale=(direction * volume / average_volume.replace(0.0, np.nan))
        .loc[valid]
        .fillna(0.0)
        .reset_index(drop=True),
        targets=targets.loc[valid].reset_index(drop=True),
        regime=regime,
        coverage=coverage.loc[valid].reset_index(drop=True),
        timestamps=data.loc[valid, "timestamp"].reset_index(drop=True),
    )
