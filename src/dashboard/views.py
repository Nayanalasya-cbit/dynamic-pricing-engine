"""Data and wording for the dashboard. No Streamlit here, so it can be tested."""

import numpy as np
import pandas as pd

from src import config, dataio
from src.optimizer.recommend import cost_and_limits
from src.response.demand import PriceResponse

REASONS = {
    "possible stockout": "It has not sold recently, so it may be out of stock. "
        "Low sales would say nothing about the price.",
    "recent price change": "Its price changed in the last four weeks. "
        "Wait to see how customers react.",
    "not enough evidence": "It has no clean price changes of its own to learn from.",
    "rules conflict": "No price satisfies every rule at this cost.",
    "current price is best": "No allowed price is expected to do better.",
    "gain too small": "The best alternative gains less than 1%.",
    "gain too uncertain": "The chance of beating the current price is below 80%.",
    "best profit": "This price has the best balance of average and worst-case profit.",
}

LIMITS = {
    "max weekly change": "a price may move at most 10% at a time",
    "price history": "a price may go at most 5% outside what has been charged before",
    "yearly drift": "a price may move at most 10% from its median over the last year",
    "volume floor": "at most 10% of expected sales may be given up",
    "minimum margin": "the margin must be at least 10%",
}


def explain(reason):
    """The optimizer's short reason as a full sentence."""
    if reason in REASONS:
        return REASONS[reason]
    kind, _, limit = reason.partition(": ")
    if kind == "already at limit":
        return f"Another price could earn more, but the rules block it: {LIMITS[limit]}."
    limit = reason.removeprefix("limited by ")
    return f"Profit was still improving, but {LIMITS[limit]}."


def headline(row):
    if row["action"] == "hold":
        return f"Hold at ${row['price']:.2f}"
    return (f"{row['action'].capitalize()} from ${row['current_price']:.2f} "
            f"to ${row['price']:.2f}")


def short_name(product_id):
    item, state, store = product_id.removesuffix("_validation").rsplit("_", 2)
    return f"{item}, store {state}_{store}"


def product_curve(table, product_id, rules, span=0.25, points=51):
    """Expected weekly sales and profit across prices, and the allowed range.

    The band covers uncertainty in the price response only. Ordinary week to
    week swings are much larger, but affect every price in the same way.
    """
    p = next(table.loc[[product_id]].itertuples())
    cost, _, (low, _, high, _) = cost_and_limits(p, rules)

    prices = p.current_price * np.linspace(1 - span, 1 + span, points)
    curve = PriceResponse(table).curve(
        product_id, p.baseline_units, p.current_price, prices
    )
    margin = curve["price"] - cost
    curve["profit"] = margin * curve["demand"]
    ends = np.column_stack([
        margin * curve["demand_low"], margin * curve["demand_high"]
    ])
    curve["profit_low"], curve["profit_high"] = ends.min(axis=1), ends.max(axis=1)
    return curve, (low, high)


def sales_index(curve, product_id, current_price):
    """Sales as a share of today's: price-response model vs original model."""
    row = dataio.latest_row(product_id)
    X = pd.DataFrame([row[config.FEATURES].astype(float)])
    X = X.loc[X.index.repeat(len(curve) + 1)]
    X = X.assign(price=[current_price, *curve["price"]])
    original = np.maximum(dataio.load_model("quantile_p50").predict(X), 0)

    middle = curve["demand"].iloc[(curve["price"] - current_price).abs().argmin()]
    frames = []
    if middle > 0:
        frames.append(pd.DataFrame({
            "price": curve["price"], "sales": curve["demand"] / middle,
            "model": "Current model",
        }))
    if original[0] > 0:
        frames.append(pd.DataFrame({
            "price": curve["price"], "sales": original[1:] / original[0],
            "model": "Original model",
        }))
    columns = ["price", "sales", "model"]
    return pd.concat(frames) if frames else pd.DataFrame(columns=columns)
