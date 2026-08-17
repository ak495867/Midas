from pathlib import Path

from midas import ImpactConfig, MarketImpactModel, load_market_data, save_model

root = Path(__file__).resolve().parents[1]
source = root / "examples" / "ohlcv.csv"
artifact = root / "artifacts" / "midas.json"
frame = load_market_data(source)
config = ImpactConfig(execution_horizon=1, recovery_horizon=6, min_observations=50)
model = MarketImpactModel(config).fit(frame)
predictions = model.predict(frame)
metrics = model.evaluate(frame)
save_model(model, artifact)
print(predictions.tail())
print(metrics)
