"""Business rules that limit which prices may be recommended."""

from dataclasses import dataclass

import numpy as np

EPS = 1e-9


@dataclass(frozen=True)
class PricingRules:
    # M5 has no costs. Without a cost file, unit cost is ASSUMED to be this
    # share of the reference price (the median price over the last year), so
    # every profit figure depends on it. It must not follow the current price:
    # each rise would then raise the assumed cost and justify another rise.
    cost_ratio: float = 0.70

    max_price_change: float = 0.10    # per decision, up or down
    max_drift: float = 0.10           # total distance from the reference price
    max_volume_loss: float = 0.10     # expected units given up by a price rise
    min_margin: float = 0.10          # (price - cost) / price
    history_tolerance: float = 0.05   # how far outside past prices we may go

    min_price_changes: int = 1        # clean price changes seen for this item
    cooldown_weeks: int = 4           # wait this long after the last change
    max_zero_days: int = 7            # a recent run this long may be a stockout

    risk_weight: float = 0.5          # 0 = average profit, 1 = worst cases only
    tail: float = 0.10                # "worst cases" = this share of simulations
    min_gain: float = 0.01            # smaller gains are not worth a new label
    min_gain_probability: float = 0.80

    price_endings: tuple = (0, 4, 7, 8)  # 91% of prices for these products
    draws: int = 2000
    seed: int = 42

    def __post_init__(self):
        for name in ("cost_ratio", "max_price_change", "max_volume_loss",
                     "min_margin", "tail"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be between 0 and 1.")
        if min(self.history_tolerance, self.max_drift) < 0 or not 0 <= self.risk_weight <= 1:
            raise ValueError("Invalid history_tolerance or risk_weight.")


def price_bounds(
    current, cost, elasticity, history_min, history_max, reference, rules
):
    """Tightest lower and upper price, and the rule responsible for each."""
    lower = {
        "max weekly change": current * (1 - rules.max_price_change),
        "price history": history_min * (1 - rules.history_tolerance),
        # A price already beyond the drift limit is not forced back.
        "yearly drift": min(current, reference * (1 - rules.max_drift)),
        "minimum margin": cost / (1 - rules.min_margin),
    }
    upper = {
        "max weekly change": current * (1 + rules.max_price_change),
        "price history": history_max * (1 + rules.history_tolerance),
        "yearly drift": max(current, reference * (1 + rules.max_drift)),
    }
    if elasticity < -EPS:
        # Solve (price / current) ^ elasticity = 1 - max_volume_loss.
        upper["volume floor"] = current * (
            (1 - rules.max_volume_loss) ** (1 / elasticity)
        )
    low_rule = max(lower, key=lower.get)
    high_rule = min(upper, key=upper.get)
    return lower[low_rule], low_rule, upper[high_rule], high_rule


def candidate_prices(low, high, endings):
    """Whole-cent prices in [low, high] with an allowed last digit."""
    first, last = int(np.ceil(low * 100 - 1e-6)), int(np.floor(high * 100 + 1e-6))
    cents = np.arange(max(first, 1), last + 1)
    return cents[np.isin(cents % 10, endings)] / 100
