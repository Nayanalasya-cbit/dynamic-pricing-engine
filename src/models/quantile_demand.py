import lightgbm as lgb
import numpy as np

from src import config, dataio
from src.models.metrics import pinball_loss
from src.split import train_test_masks

QUANTILES = {"p10": 0.10, "p50": 0.50, "p90": 0.90}

OUTPUT_COLUMNS = ["id", "item_id", "store_id", "date", "price", config.TARGET]


def train_quantile_models():
    df = dataio.load_features()
    train, test = train_test_masks(df["date"])
    X, y = df[config.FEATURES], df[config.TARGET]

    results = df.loc[test, OUTPUT_COLUMNS].copy()
    metrics = {}

    for name, alpha in QUANTILES.items():
        print(f"Training {name.upper()} model...")
        model = lgb.LGBMRegressor(
            objective="quantile", alpha=alpha, **config.LGBM_PARAMS
        )
        model.fit(X[train], y[train])
        dataio.save_model(model, f"quantile_{name}")

        results[name] = model.predict(X[test])
        metrics[f"pinball_{name}"] = pinball_loss(y[test], results[name], alpha)

    metrics["coverage"] = float(
        results[config.TARGET].between(results["p10"], results["p90"]).mean()
    )
    metrics["crossings"] = int(np.sum(
        (results["p10"] > results["p50"]) | (results["p50"] > results["p90"])
    ))

    results.to_parquet(config.QUANTILE_PREDICTIONS_PATH, index=False)
    for name, value in metrics.items():
        print(f"{name:12s} {value:.4f}")
    return metrics


if __name__ == "__main__":
    train_quantile_models()
