import numpy as np
import pandas as pd

from src import dataio
from src.config import FEATURES


def price_sensitivity(product_id, candidate_prices):

    latest = dataio.latest_row(product_id)

    model = dataio.load_model("quantile_p50")

    rows = []

    for price in candidate_prices:

        row = latest.copy()
        row["price"] = price

        X = pd.DataFrame([row])[FEATURES]

        predicted_demand = model.predict(X)[0]
        predicted_demand = max(0, predicted_demand)

        rows.append({
            "price": price,
            "predicted_demand": predicted_demand
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":

    product_id = "FOODS_3_090_CA_3_validation"

    current_price = 1.60

    candidate_prices = [
        round(current_price * x, 2)
        for x in [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20]
    ]

    result = price_sensitivity(
        product_id,
        candidate_prices
    )

    print("\nPrice Sensitivity Analysis")
    print("=" * 50)

    print(result.to_string(index=False))

    print("\nDemand Change")
    print("=" * 50)

    base_demand = result.iloc[4]["predicted_demand"]

    for _, row in result.iterrows():

        demand_change = (
            (row["predicted_demand"] - base_demand)
            / base_demand
        ) * 100

        print(
            f"Price {row['price']:.2f} | "
            f"Demand {row['predicted_demand']:.2f} | "
            f"Change {demand_change:.2f}%"
        )
        
    valid = result[result["predicted_demand"] > 0]

    if len(valid) >= 2:
        elasticity = np.polyfit(
            np.log(valid["price"]),
            np.log(valid["predicted_demand"]),
            1
        )[0]

        print("\nModel-Implied Price Sensitivity")
        print("=" * 40)
        print(f"Estimated elasticity: {elasticity:.4f}")
        print("Interpretation: model-implied, not causal.")
