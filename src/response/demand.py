"""Demand at a new price: baseline * (new price / current price) ^ elasticity."""

import numpy as np
import pandas as pd

from src import config

MAX_ELASTICITY = 0.0  # demand never rises when price rises


def demand_at_price(baseline, current_price, new_price, elasticity):
    """Expected demand at new_price, given demand at current_price."""
    if np.any(np.asarray(current_price) <= 0) or np.any(np.asarray(new_price) <= 0):
        raise ValueError("Prices must be positive.")
    elasticity = np.minimum(elasticity, MAX_ELASTICITY)
    ratio = np.asarray(new_price, dtype=float) / current_price
    return np.maximum(baseline, 0) * ratio ** elasticity


class PriceResponse:
    """Saved elasticities, one row per item-store series."""

    def __init__(self, table):
        self.table = table.set_index("id") if "id" in table.columns else table

    @classmethod
    def load(cls):
        if not config.ELASTICITIES_PATH.exists():
            raise FileNotFoundError(
                "No saved elasticities. Run `python -m src.response.fit` first."
            )
        return cls(pd.read_parquet(config.ELASTICITIES_PATH))

    def _row(self, product_id):
        if product_id not in self.table.index:
            raise ValueError(f"Product {product_id} not found")
        return self.table.loc[product_id]

    def elasticity(self, product_id):
        return float(self._row(product_id)["elasticity"])

    def curve(self, product_id, baseline, current_price, prices,
              draws=2000, seed=42):
        """Expected demand with an 80% band from elasticity uncertainty only."""
        row = self._row(product_id)
        prices = np.asarray(prices, dtype=float)
        sampled = np.random.default_rng(seed).normal(
            row["elasticity"], row["std_error"], draws
        )
        simulated = demand_at_price(
            baseline, current_price, prices[None, :], sampled[:, None]
        )
        low, high = np.quantile(simulated, [0.10, 0.90], axis=0)
        return pd.DataFrame({
            "price": prices,
            "demand": demand_at_price(
                baseline, current_price, prices, row["elasticity"]
            ),
            "demand_low": low,
            "demand_high": high,
        })


def main(product_id="FOODS_3_090_CA_3_validation"):
    from src import dataio

    latest = dataio.latest_row(product_id)
    current = float(latest["price"])
    prices = np.round(current * np.arange(0.80, 1.21, 0.05), 2)

    model = dataio.load_model("lightgbm_demand")
    X = pd.DataFrame([latest[config.FEATURES].astype(float)])
    baseline = max(0.0, float(model.predict(X)[0]))

    old = X.loc[X.index.repeat(len(prices))].assign(price=prices)
    response = PriceResponse.load()
    row = response._row(product_id)
    curve = response.curve(product_id, baseline, current, prices)
    curve["old_model_demand"] = model.predict(old)

    print(f"\n{product_id}: current price {current:.2f}")
    print(f"Elasticity {row['elasticity']:.2f} +/- {row['std_error']:.2f} "
          f"(evidence: {row['evidence']}, {row['price_changes']} price changes)")
    print(curve.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
