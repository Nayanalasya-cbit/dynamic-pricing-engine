"""Recommend next week's price for every product, with a reason.

    python -m src.optimizer.recommend
    python -m src.optimizer.recommend --product FOODS_3_090_CA_3_validation
    python -m src.optimizer.recommend --costs costs.csv     columns: id,unit_cost
"""

import argparse
import zlib
from dataclasses import replace

import numpy as np
import pandas as pd

from src import config
from src.optimizer.inputs import build_inputs
from src.optimizer.rules import EPS, PricingRules, candidate_prices, price_bounds
from src.response.demand import demand_at_price

RECOMMENDATIONS_PATH = config.REPORTS_DIR / "recommendations.csv"


def tail_mean(values, share):
    """Average of the lowest `share` of each row (expected shortfall)."""
    k = max(1, int(np.ceil(share * values.shape[1])))
    return np.partition(values, k - 1, axis=1)[:, :k].mean(axis=1)


def reason_to_hold(p, rules):
    """Checks that stop a change before any optimization is attempted."""
    if p.zero_days >= rules.max_zero_days or p.baseline_units <= 0:
        return "possible stockout"
    if p.days_at_price < 7 * rules.cooldown_weeks:
        return "recent price change"
    if p.price_changes < rules.min_price_changes:
        return "not enough evidence"
    return None


def cost_and_limits(p, rules):
    """Unit cost, whether it is assumed, and the output of price_bounds."""
    assumed = not np.isfinite(p.unit_cost)
    cost = p.reference_price * rules.cost_ratio if assumed else p.unit_cost
    limits = price_bounds(
        p.current_price, cost, min(p.elasticity, 0.0), p.history_min,
        p.history_max, p.reference_price, rules
    )
    return cost, assumed, limits


def recommend_one(p, shocks, rules):
    """Recommendation for one product.

    p is a row from build_inputs. shocks holds its past demand surprises, as
    multiples of the forecast that average 1.
    """
    current = p.current_price
    elasticity = min(p.elasticity, 0.0)
    cost, assumed, (low, low_rule, high, high_rule) = cost_and_limits(p, rules)
    hold = reason_to_hold(p, rules)
    if hold is None and low > high + EPS:
        hold = "rules conflict"

    prices = np.array([current])
    if hold is None:
        prices = np.union1d(candidate_prices(low, high, rules.price_endings), current)

    # The same simulated weeks are used for every price, so differences between
    # prices come from price and not from luck. crc32 keeps each product's
    # stream stable whatever else is in the batch.
    rng = np.random.default_rng([rules.seed, zlib.crc32(p.Index.encode())])
    e = rng.normal(elasticity, p.std_error, rules.draws)
    shock = rng.choice(shocks, rules.draws)
    units = shock * demand_at_price(
        p.baseline_units, current, prices[:, None], e[None, :]
    )
    profit = (prices[:, None] - cost) * units

    score = (
        (1 - rules.risk_weight) * profit.mean(axis=1)
        + rules.risk_weight * tail_mean(profit, rules.tail)
    )
    now = int(np.flatnonzero(np.abs(prices - current) < EPS)[0])
    best = int(score.argmax())
    gain = profit[best] - profit[now]
    # Weeks with no sales say nothing about price, so they are left out.
    sold = shock > 0
    p_gain = float((gain[sold] > 0).mean()) if sold.any() else 0.0

    limited_by = ""
    if hold is None and best == now:
        hold = "current price is best"
        # Sign of the profit slope at the current price: would a change help if
        # the rules left room for one?
        slope = current + (current - cost) * elasticity
        if slope > 0 and now == len(prices) - 1:
            hold = f"already at limit: {high_rule}"
        elif slope < 0 and now == 0:
            hold = f"already at limit: {low_rule}"
    elif hold is None:
        # An out-of-range current price must move even without a profit gain.
        forced = current < low - EPS or current > high + EPS
        base = abs(score[now])
        if not forced and score[best] - score[now] < rules.min_gain * base:
            hold = "gain too small"
        elif not forced and p_gain < rules.min_gain_probability:
            hold = "gain too uncertain"

    # Name the rule only if it, and not the profit curve, stopped the search.
    i = now if hold else best
    if prices[i] > current + EPS and i == len(prices) - 1:
        limited_by = high_rule
    elif prices[i] < current - EPS and i == 0:
        limited_by = low_rule

    if hold:
        action, reason = "hold", hold
    else:
        action = "raise" if prices[i] > current else "lower"
        reason = f"limited by {limited_by}" if limited_by else "best profit"

    expected = demand_at_price(p.baseline_units, current, prices[i], elasticity)
    before = profit[now].mean()
    return {
        "id": p.Index,
        "dept_id": p.dept_id,
        "action": action,
        "reason": reason,
        "current_price": current,
        "price": prices[i],
        "price_change": prices[i] / current - 1,
        "elasticity": elasticity,
        "price_changes_seen": p.price_changes,
        "baseline_units": p.baseline_units,
        "expected_units": float(expected),
        "unit_cost": cost,
        "cost_assumed": assumed,
        "profit_now": before,
        "profit_expected": profit[i].mean(),
        "profit_low": np.quantile(profit[i], 0.10),
        "profit_high": np.quantile(profit[i], 0.90),
        "gain_probability": p_gain if not hold else np.nan,
        "history_min": p.history_min,
        "history_max": p.history_max,
        "reference_price": p.reference_price,
    }


def recommend(table, shocks, rules=PricingRules()):
    return pd.DataFrame([
        recommend_one(p, shocks[p.Index], rules) for p in table.itertuples()
    ])


def summarize(result):
    changed = result[result["action"] != "hold"]
    return {
        "products": len(result),
        "actions": result["action"].value_counts().to_dict(),
        "reasons": result["reason"].value_counts().to_dict(),
        "median_change_when_changed": (
            float(changed["price_change"].median()) if len(changed) else 0.0
        ),
        "expected_profit_change": float(
            result["profit_expected"].sum() / result["profit_now"].sum() - 1
        ),
        "expected_unit_change": float(
            result["expected_units"].sum() / result["baseline_units"].sum() - 1
        ),
    }


def cost_sensitivity(table, shocks, rules, ratios=(0.4, 0.5, 0.6, 0.7, 0.8)):
    """How much the recommendations depend on the assumed cost."""
    rows = []
    assumed = table.assign(unit_cost=np.nan)
    for ratio in ratios:
        result = recommend(assumed, shocks, replace(rules, cost_ratio=ratio))
        share = result["action"].value_counts(normalize=True)
        rows.append({
            "cost_ratio": ratio,
            **{a: float(share.get(a, 0)) for a in ("raise", "hold", "lower")},
            "average_price_change": float(result["price_change"].mean()),
        })
    return pd.DataFrame(rows)


def describe(row):
    lines = [
        f"{row['id']}",
        f"  {row['action'].upper()}: {row['current_price']:.2f} -> "
        f"{row['price']:.2f} ({row['price_change']:+.1%}), {row['reason']}",
        f"  Units per week  {row['baseline_units']:.0f} -> "
        f"{row['expected_units']:.0f} (elasticity {row['elasticity']:.2f}, "
        f"{row['price_changes_seen']} price changes seen)",
        f"  Weekly profit   {row['profit_now']:.0f} -> "
        f"{row['profit_expected']:.0f} "
        f"(80% range {row['profit_low']:.0f} to {row['profit_high']:.0f})",
        f"  Unit cost       {row['unit_cost']:.2f}"
        + (" (ASSUMED, not real data)" if row["cost_assumed"] else ""),
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--product")
    parser.add_argument("--cost-ratio", type=float, default=PricingRules.cost_ratio)
    parser.add_argument("--costs", help="CSV with columns id,unit_cost")
    args = parser.parse_args()

    rules = PricingRules(cost_ratio=args.cost_ratio)
    costs = None
    if args.costs:
        costs = pd.read_csv(args.costs).set_index("id")["unit_cost"]
    table, shocks, _ = build_inputs(costs)

    if args.product:
        if args.product not in table.index:
            raise SystemExit(f"Product {args.product} not found")
        result = recommend(table.loc[[args.product]], shocks, rules)
        print(describe(result.iloc[0]))
        return

    # Printed only: reports/ is written by the pipeline with default settings.
    result = recommend(table, shocks, rules)
    for name, value in summarize(result).items():
        print(f"{name:28s} {value}")


if __name__ == "__main__":
    main()
