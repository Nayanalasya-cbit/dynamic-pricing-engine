from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.optimizer import health
from src.optimizer.inputs import (
    backtest_weekly_baseline,
    demand_shocks,
    trailing_run,
)
from src.optimizer.recommend import recommend
from src.optimizer.rules import PricingRules, candidate_prices, price_bounds

ANY_ENDING = tuple(range(10))

# Limits wide enough that only the profit curve matters.
FREE = PricingRules(
    max_price_change=0.9, max_volume_loss=0.99, min_margin=0.01,
    history_tolerance=10, max_drift=10, price_endings=ANY_ENDING, risk_weight=0,
)


def product(**overrides):
    row = {
        "id": "A", "dept_id": "D", "current_price": 2.00, "reference_price": 2.00,
        "baseline_units": 100.0,
        "history_min": 1.50, "history_max": 2.50, "days_at_price": 200,
        "zero_days": 0, "elasticity": -1.8, "std_error": 0.2,
        "price_changes": 5, "unit_cost": 1.40,
    }
    return pd.DataFrame([{**row, **overrides}]).set_index("id")


def solve(rules=PricingRules(), shocks=(0.8, 1.0, 1.2), **overrides):
    return recommend(product(**overrides), {"A": np.array(shocks)}, rules).iloc[0]


@pytest.mark.parametrize("elasticity,cost", [(-3.0, 1.0), (-2.5, 1.4), (-4.0, 1.4)])
def test_finds_textbook_best_price(elasticity, cost):
    # Constant elasticity e and unit cost c give best price c * e / (1 + e).
    r = solve(FREE, elasticity=elasticity, unit_cost=cost, std_error=1e-6)
    assert r["price"] == pytest.approx(cost * elasticity / (1 + elasticity), abs=0.011)


@pytest.mark.parametrize("seed", range(5))
def test_recommendations_respect_every_rule(seed):
    rng = np.random.default_rng(seed)
    n, rules = 60, PricingRules()
    price = rng.uniform(0.3, 9, n).round(2)
    table = pd.DataFrame({
        "dept_id": "D", "current_price": price,
        "reference_price": price * rng.uniform(0.85, 1.15, n),
        "baseline_units": rng.uniform(5, 500, n),
        "history_min": price * rng.uniform(0.7, 1, n),
        "history_max": price * rng.uniform(1, 1.3, n),
        "days_at_price": 100, "zero_days": 0,
        "elasticity": rng.uniform(-4, -0.2, n), "std_error": 0.3,
        "price_changes": 3, "unit_cost": price * rng.uniform(0.3, 0.85, n),
    }, index=[f"P{i}" for i in range(n)])
    shocks = {i: np.array([0.7, 1.0, 1.3]) for i in table.index}
    result = recommend(table, shocks, rules)
    checks = health.check(result, rules)
    rule_checks = [k for k in checks if k != "not everything at the price cap"]
    assert all(checks[k][0] for k in rule_checks), checks
    assert (result["action"] != "hold").any()


@pytest.mark.parametrize("overrides,reason", [
    ({"price_changes": 0}, "not enough evidence"),
    ({"zero_days": 7}, "possible stockout"),
    ({"baseline_units": 0.0}, "possible stockout"),
    ({"days_at_price": 10}, "recent price change"),
    ({"unit_cost": 2.50}, "rules conflict"),
])
def test_holds_when_a_change_is_not_justified(overrides, reason):
    r = solve(**overrides)
    assert (r["action"], r["reason"], r["price"]) == ("hold", reason, 2.00)


def test_uncertain_elasticity_leads_to_a_hold():
    rules = replace(PricingRules(), min_gain=0)
    confident = solve(rules, elasticity=-2.9, std_error=0.05)
    uncertain = solve(rules, elasticity=-2.9, std_error=2.0)
    assert confident["action"] == "raise"
    assert uncertain["action"] == "hold"


@pytest.mark.parametrize("overrides,rule", [
    ({"history_max": 2.00}, "price history"),
    ({"elasticity": -2.5, "unit_cost": 1.80}, "volume floor"),
    ({"elasticity": -0.3}, "max weekly change"),
])
def test_names_the_rule_that_stopped_a_price_rise(overrides, rule):
    r = solve(**overrides)
    assert (r["action"], r["reason"]) == ("raise", f"limited by {rule}")


def test_hold_names_the_limit_when_there_is_no_room_to_move():
    r = solve(reference_price=1.80)
    assert (r["action"], r["reason"]) == ("hold", "already at limit: yearly drift")


def test_assumed_cost_does_not_follow_a_price_rise():
    before = solve(unit_cost=np.nan)
    after = solve(unit_cost=np.nan, current_price=2.10)
    assert before["unit_cost"] == after["unit_cost"] == pytest.approx(1.40)


def test_cheaper_products_get_lower_prices():
    assert solve(unit_cost=0.40, elasticity=-3.0)["action"] == "lower"


def test_price_below_minimum_margin_is_raised():
    r = solve(unit_cost=1.90, elasticity=-0.8)
    assert r["action"] == "raise"
    assert (r["price"] - 1.90) / r["price"] >= 0.10


def test_result_does_not_depend_on_the_rest_of_the_batch():
    a, b = product(), product(id="B", current_price=3.0, reference_price=3.0, history_max=4.0)
    shocks = {k: np.array([0.8, 1.2]) for k in "AB"}
    alone = recommend(b, shocks).iloc[0]
    together = recommend(pd.concat([a, b]), shocks).iloc[1]
    pd.testing.assert_series_equal(alone, together, check_names=False)


def test_volume_floor_bound_is_exact():
    rules = PricingRules(max_price_change=0.9, history_tolerance=10, max_drift=10)
    _, _, high, rule = price_bounds(2.0, 1.0, -2.0, 1.0, 3.0, 2.0, rules)
    assert rule == "volume floor"
    assert (high / 2.0) ** -2.0 == pytest.approx(0.90)


def test_candidate_prices_use_allowed_endings_and_include_bounds():
    assert candidate_prices(1.60, 1.68, (0, 8)).tolist() == [1.60, 1.68]
    assert len(candidate_prices(1.61, 1.62, (0, 8))) == 0


def test_baseline_backtest_ignores_weeks_after_a_stockout():
    units = np.full(300, 10.0)
    pairs = backtest_weekly_baseline(units)
    assert np.allclose(pairs, 70)
    units[200:228] = 0
    ratios = np.divide(*backtest_weekly_baseline(units).T[::-1])
    assert ratios.max() < 1.5
    assert demand_shocks(np.array([[10, 5], [10, 25.0]])).mean() == 1


def test_trailing_run():
    assert trailing_run(np.array([True, False, True, True])) == 2
    assert trailing_run(np.array([True, True])) == 2
    assert trailing_run(np.array([True, False])) == 0


def test_health_check_catches_the_original_bug():
    # Every price at the cap and demand that ignores price.
    result = pd.concat([product(id=f"P{i}") for i in range(20)]).reset_index()
    result = result.assign(
        action="raise", reason="limited by max weekly change", elasticity=0.0,
        price=2.2, price_change=0.10, expected_units=100.0,
    )
    checks = health.check(result)
    assert not checks["demand falls when price rises"][0]
    assert not checks["not everything at the price cap"][0]


def test_invalid_rules_are_rejected():
    with pytest.raises(ValueError):
        PricingRules(cost_ratio=1.2)
