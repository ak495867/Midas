from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import ImpactConfig
from .features import FeatureResult, build_features


@dataclass
class TargetModel:
    feature_names: list[str]
    means: list[float]
    scales: list[float]
    coefficients: list[float]
    intercept: float
    calibration_radius: float
    training_rows: int

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        matrix = features.reindex(columns=self.feature_names, fill_value=0.0).to_numpy(
            dtype=float
        )
        centered = (matrix - np.asarray(self.means)) / np.asarray(self.scales)
        coefficients = np.asarray(self.coefficients, dtype=float)
        result: np.ndarray = centered @ coefficients + self.intercept
        return result


class MarketImpactModel:
    targets = ("temporary_impact", "permanent_impact")

    def __init__(self, config: ImpactConfig | None = None) -> None:
        self.config = config or ImpactConfig()
        self._models: dict[str, TargetModel] = {}
        self._feature_names: list[str] = []
        self._regime: str | None = None
        self._training_rows: int = 0

    @property
    def fitted(self) -> bool:
        return bool(self._models)

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    @property
    def regime(self) -> str | None:
        return self._regime

    def _fit_target(
        self,
        features: pd.DataFrame,
        target: pd.Series,
        split: int,
    ) -> TargetModel:
        feature_names = list(features.columns)
        matrix = features.to_numpy(dtype=float)
        train_matrix = matrix[:split]
        train_target = target.to_numpy(dtype=float)[:split]
        means = np.nanmean(train_matrix, axis=0)
        scales = np.nanstd(train_matrix, axis=0)
        scales = np.where(np.isfinite(scales) & (scales > 1e-12), scales, 1.0)
        means = np.where(np.isfinite(means), means, 0.0)
        standardized = (train_matrix - means) / scales
        design = np.column_stack([np.ones(len(standardized)), standardized])
        regularizer = np.eye(design.shape[1], dtype=float) * self.config.regularization
        regularizer[0, 0] = 0.0
        system = design.T @ design + regularizer
        vector = design.T @ train_target
        solution = (
            np.linalg.solve(system, vector)
            if np.linalg.matrix_rank(system) == system.shape[0]
            else np.linalg.lstsq(system, vector, rcond=None)[0]
        )
        calibration_matrix = matrix[split:]
        calibration_target = target.to_numpy(dtype=float)[split:]
        calibration_standardized = (calibration_matrix - means) / scales
        calibration_design = np.column_stack(
            [np.ones(len(calibration_standardized)), calibration_standardized]
        )
        calibration_prediction = calibration_design @ solution
        residuals = np.abs(calibration_target - calibration_prediction)
        radius = (
            float(np.quantile(residuals, self.config.interval_level))
            if len(residuals)
            else 0.0
        )
        return TargetModel(
            feature_names=feature_names,
            means=means.tolist(),
            scales=scales.tolist(),
            coefficients=solution[1:].tolist(),
            intercept=float(solution[0]),
            calibration_radius=radius,
            training_rows=int(split),
        )

    def fit(self, frame: pd.DataFrame) -> MarketImpactModel:
        result = build_features(frame, self.config)
        rows = len(result.features)
        if rows < self.config.min_observations:
            raise ValueError(
                f"at least {self.config.min_observations} valid observations are required"
            )
        split = int(np.floor(rows * (1.0 - self.config.calibration_fraction)))
        if split < 10 or rows - split < 5:
            raise ValueError(
                "the input does not leave enough rows for chronological calibration"
            )
        self._models = {
            target: self._fit_target(result.features, result.targets[target], split)
            for target in self.targets
        }
        self._feature_names = list(result.features.columns)
        self._regime = result.regime
        self._training_rows = split
        return self

    def _require_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("model is not fitted")

    def transform(self, frame: pd.DataFrame) -> FeatureResult:
        self._require_fitted()
        return build_features(frame, self.config)

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = self.transform(frame)
        output = pd.DataFrame(
            {
                "timestamp": result.timestamps,
                "direction": result.direction,
                "event_scale": result.event_scale,
                "data_regime": result.regime,
                "feature_coverage": result.coverage,
            }
        )
        for target, model in self._models.items():
            point = model.predict(result.features)
            lower = point - model.calibration_radius
            upper = point + model.calibration_radius
            output[target] = point
            output[f"{target.replace('_impact', '')}_lower"] = lower
            output[f"{target.replace('_impact', '')}_upper"] = upper
        output["total_impact"] = output["temporary_impact"] + output["permanent_impact"]
        output["total_lower"] = output["temporary_lower"] + output["permanent_lower"]
        output["total_upper"] = output["temporary_upper"] + output["permanent_upper"]
        return output

    def evaluate(self, frame: pd.DataFrame) -> dict[str, Any]:
        result = self.transform(frame)
        prediction = self.predict(frame)
        metrics: dict[str, Any] = {
            "rows": int(len(result.targets)),
            "data_regime": result.regime,
        }
        for target in self.targets:
            actual = result.targets[target].to_numpy(dtype=float)
            predicted = prediction[target].to_numpy(dtype=float)
            residual = actual - predicted
            lower = prediction[f"{target.replace('_impact', '')}_lower"].to_numpy(
                dtype=float
            )
            upper = prediction[f"{target.replace('_impact', '')}_upper"].to_numpy(
                dtype=float
            )
            metrics[target] = {
                "mae": float(np.mean(np.abs(residual))),
                "rmse": float(np.sqrt(np.mean(residual**2))),
                "bias": float(np.mean(residual)),
                "interval_coverage": float(
                    np.mean((actual >= lower) & (actual <= upper))
                ),
                "interval_width": float(np.mean(upper - lower)),
            }
        return metrics

    def to_dict(self) -> dict[str, Any]:
        self._require_fitted()
        return {
            "schema_version": 1,
            "config": asdict(self.config),
            "feature_names": self._feature_names,
            "regime": self._regime,
            "training_rows": self._training_rows,
            "models": {name: asdict(model) for name, model in self._models.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MarketImpactModel:
        config = ImpactConfig(**payload["config"])
        model = cls(config)
        model._feature_names = list(payload["feature_names"])
        model._regime = payload.get("regime")
        model._training_rows = int(payload.get("training_rows", 0))
        model._models = {
            name: TargetModel(**values) for name, values in payload["models"].items()
        }
        return model
