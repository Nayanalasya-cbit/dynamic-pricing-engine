"""Pricing policies. Each returns price paths relative to the starting price.

The engine does not learn during the year, and its choices do not depend on how
much was sold (profit scales with volume at every price). Its path is therefore
the same in every simulated market, so it only has to be computed once.
"""

import numpy as np

from src.optimizer.recommend import recommend
from src.simulation.market import REVIEWS, WEEKS_PER_REVIEW, elasticity_at

REFERENCE_REVIEWS = 13  # the reference price is a median over one year


def hold(n):
    return np.ones((REVIEWS, n))


def original_optimizer(n):
    """Raises everything to its 20% cap. Applied once, not compounded."""
    return np.full((REVIEWS, n), 1.2)


def cost_plus(cost, target_margin=0.30, max_change=0.10):
    """Move to a fixed margin over cost, at most max_change per review."""
    target = cost / (1 - target_margin)
    price, path = np.ones_like(cost), []
    for _ in range(REVIEWS):
        price = np.clip(target, price * (1 - max_change), price * (1 + max_change))
        path.append(price)
    return np.array(path)


def engine(table, shocks, rules, reference_follows_price=False):
    """The real optimizer, reviewed every 4 weeks on its own past prices.

    reference_follows_price reproduces the first version of the optimizer,
    whose assumed cost was a share of the current price.
    """
    state = table.copy()
    start = state["current_price"].to_numpy()
    past = [state["reference_price"].to_numpy()] * REFERENCE_REVIEWS
    path = []
    for _ in range(REVIEWS):
        if reference_follows_price:
            state["reference_price"] = state["current_price"]
        else:
            state["reference_price"] = np.median(past[-REFERENCE_REVIEWS:], axis=0)

        result = recommend(state, shocks, rules)
        price = result["price"].to_numpy()
        changed = (result["action"] != "hold").to_numpy()

        state["current_price"] = price
        state["history_min"] = np.minimum(state["history_min"], price)
        state["history_max"] = np.maximum(state["history_max"], price)
        state["days_at_price"] = 7 * WEEKS_PER_REVIEW + np.where(
            changed, 0, state["days_at_price"]
        )
        past.append(price)
        path.append(price / start)
    return np.array(path)


def oracle(world, table, cost, elasticity, rules):
    """Knows the true demand curve and cost, but obeys the same price limits.

    Profit has a single peak in both demand shapes, so the best allowed price
    is the peak, moved to the nearest limit. Shape (reviews, markets, products).
    """
    start = table["current_price"].to_numpy()
    history_low = np.broadcast_to(table["history_min"] / start, elasticity.shape)
    history_high = np.broadcast_to(table["history_max"] / start, elasticity.shape)
    past = [np.broadcast_to(table["reference_price"] / start, elasticity.shape)]
    past = past * REFERENCE_REVIEWS
    price, path = np.ones_like(elasticity), []

    for review in range(REVIEWS):
        e = elasticity_at(world, elasticity, review)
        floor = np.log(1 - rules.max_volume_loss)
        if world.shape == "constant":
            peak = np.where(e < -1, cost * e / np.minimum(1 + e, -1e-9), np.inf)
            volume_high = price * np.exp(floor / e)
        else:
            peak = cost - 1 / e
            volume_high = price + floor / e

        reference = np.median(past[-REFERENCE_REVIEWS:], axis=0)
        high = np.minimum.reduce([
            price * (1 + rules.max_price_change),
            history_high * (1 + rules.history_tolerance),
            np.maximum(price, reference * (1 + rules.max_drift)),
            volume_high,
        ])
        low = np.maximum.reduce([
            price * (1 - rules.max_price_change),
            history_low * (1 - rules.history_tolerance),
            np.minimum(price, reference * (1 - rules.max_drift)),
            np.broadcast_to(cost / (1 - rules.min_margin), e.shape),
        ])
        price = np.where(low <= high, np.clip(peak, low, high), price)
        history_low = np.minimum(history_low, price)
        history_high = np.maximum(history_high, price)
        past.append(price)
        path.append(price)
    return np.array(path)
