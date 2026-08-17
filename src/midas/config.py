from dataclasses import dataclass


@dataclass(frozen=True)
class ImpactConfig:
    execution_horizon: int = 1
    recovery_horizon: int = 6
    volatility_window: int = 20
    participation_window: int = 20
    calibration_fraction: float = 0.2
    interval_level: float = 0.9
    regularization: float = 1.0
    clip_quantile: float = 0.995
    min_observations: int = 50
    random_seed: int = 7

    def __post_init__(self) -> None:
        if self.execution_horizon < 1:
            raise ValueError("execution_horizon must be positive")
        if self.recovery_horizon < 1:
            raise ValueError("recovery_horizon must be positive")
        if self.volatility_window < 2:
            raise ValueError("volatility_window must be at least 2")
        if self.participation_window < 2:
            raise ValueError("participation_window must be at least 2")
        if not 0.05 <= self.calibration_fraction < 0.5:
            raise ValueError("calibration_fraction must be between 0.05 and 0.5")
        if not 0.5 < self.interval_level < 1.0:
            raise ValueError("interval_level must be between 0.5 and 1.0")
        if self.regularization < 0:
            raise ValueError("regularization must be nonnegative")
        if not 0.9 < self.clip_quantile <= 1.0:
            raise ValueError("clip_quantile must be greater than 0.9 and at most 1.0")
        if self.min_observations < 10:
            raise ValueError("min_observations must be at least 10")
