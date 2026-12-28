"""Fail loudly when recommendations look like a broken model, not a decision.

    python -m src.optimizer.health     checks reports/recommendations.csv

The first optimizer in this project sent 99.6% of products to the price cap.
These checks exist so that cannot happen quietly again.
"""

import sys

import numpy as np
import pandas as pd

from src import config, dataio
from src.optimizer.rules import EPS, PricingRules
from src.response.demand import demand_at_price

MIN_RESPONSIVE_SHARE = 0.95  # products whose demand falls when price rises
MIN_DEMAND_FALL = 0.01       # by at least this much, for a 10% rise
MAX_SHARE_AT_CAP = 0.50      # of all products at the weekly change limit


def responsive_share(demand_now, demand_after_rise):
    """Share of products whose demand clearly falls after a 10% price rise."""
    fall = 1 - np.asarray(demand_after_rise) / np.maximum(demand_now, EPS)
    return float((fall >= MIN_DEMAND_FALL).mean())


def share_at_cap(price_change, cap):
    # Half a point of slack: rounding to a price ending can stop just short.
    return float((np.abs(price_change) >= cap - 0.005).mean())


def check(result, rules=PricingRules()):
    """Return {check name: (passed, detail)}."""
    r = result
    changed = r["action"] != "hold"
    rose = demand_at_price(1.0, 1.0, 1.1, r["elasticity"].to_numpy())
    responsive = responsive_share(np.ones(len(r)), rose)
    at_cap = share_at_cap(r["price_change"], rules.max_price_change)

    too_far = (r["price_change"].abs() > rules.max_price_change + 1e-6)
    outside = (
        (r["price"] > r["history_max"] * (1 + rules.history_tolerance) + 1e-6)
        | (r["price"] < r["history_min"] * (1 - rules.history_tolerance) - 1e-6)
    )
    drift = (r["price"] / r["reference_price"] - 1).abs() > rules.max_drift + 1e-6
    away = (r["price"] - r["reference_price"]).abs() > (
        (r["current_price"] - r["reference_price"]).abs() + 1e-6
    )
    volume = r["expected_units"] < (
        r["baseline_units"] * (1 - rules.max_volume_loss) - 1e-6
    )
    margin = (r["price"] - r["unit_cost"]) / r["price"] < rules.min_margin - 1e-6
    moved_on_hold = ~changed & (r["price_change"].abs() > EPS)

    def violations(mask):
        return bool(not mask.any()), f"{int(mask.sum())} violations"

    return {
        "demand falls when price rises": (
            responsive >= MIN_RESPONSIVE_SHARE, f"{responsive:.1%} of products"
        ),
        "not everything at the price cap": (
            at_cap <= MAX_SHARE_AT_CAP, f"{at_cap:.1%} of products"
        ),
        "weekly change limit": violations(changed & too_far),
        "price history": violations(changed & outside),
        "yearly drift": violations(changed & drift & away),
        "volume floor": violations(changed & volume),
        "minimum margin": violations(changed & margin),
        "every product has a reason": violations(r["reason"].fillna("") == ""),
        "held products keep their price": violations(moved_on_hold),
    }


def legacy_optimizer_check(cost_ratio=0.70, cap=0.20):
    """The same two headline checks, applied to the original optimizer.

    It asked the quantile models for demand at each price and maximized
    risk-adjusted profit within 20% of the current price.
    """
    latest = dataio._latest_rows()
    price = latest["price"].to_numpy()
    multiples = np.linspace(1 - cap, 1 + cap, 17)

    def demand(name, multiple):
        X = latest[config.FEATURES].assign(price=price * multiple)
        return np.maximum(dataio.load_model(name).predict(X), 0)

    scores = []
    for m in multiples:
        q = np.sort([demand(f"quantile_{n}", m) for n in ("p10", "p50", "p90")], axis=0)
        scores.append((m - cost_ratio) * price * (0.5 * q[1] + 0.5 * q[0]))
    best = multiples[np.argmax(scores, axis=0)]

    return {
        "share_at_cap": share_at_cap(best - 1, cap),
        "responsive_share": responsive_share(
            demand("quantile_p50", 1.0), demand("quantile_p50", 1.1)
        ),
    }


def report(checks):
    for name, (passed, detail) in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name:34s} {detail}")
    return all(passed for passed, _ in checks.values())


if __name__ == "__main__":
    path = config.REPORTS_DIR / "recommendations.csv"
    if not path.exists():
        sys.exit(f"{path} not found. Run `python -m src.pipeline --from optimize`.")
    sys.exit(0 if report(check(pd.read_csv(path))) else 1)
