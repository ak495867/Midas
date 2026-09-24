from __future__ import annotations

import json
from pathlib import Path

from .model import MarketImpactModel


def save_model(model: MarketImpactModel, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(model.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    return destination


def load_model(path: str | Path) -> MarketImpactModel:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported model schema version")
    return MarketImpactModel.from_dict(payload)
