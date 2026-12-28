import numpy as np
import pandas as pd
import pytest

from src.optimizer.rules import PricingRules
from src.simulation import policies
from src.simulation.market import (
    WORLDS,
    World,
    draw_elasticities,
    true_demand,
    yearly_results,
)

N = 12
RULES = PricingRules()


@pytest.fixture
def store():
    rng = np.random.default_rng(3)
    price = rng.uniform(1, 6, N).round(2)
    cost = rng.uniform(0.5, 0.8, N)
    table = pd.DataFrame({
        "dept_id": "D", "current_price": price, "reference_price": price,
        "baseline_units": rng.uniform(20, 300, N),
        "history_min": price * 0.9, "history_max": price * 1.05,
        "days_at_price": 200, "zero_days": 0,
        "elasticity": rng.uniform(-3, -1, N), "std_error": 0.3,
        "price_changes": 3, "unit_cost": cost * price,
    }, index=[f"P{i}" for i in range(N)])
    return table, {i: np.array([0.8, 1.0, 1.2]) for i in table.index}, cost


def total_profit(world, path, cost, elasticity):
    return yearly_results(world, path, cost, elasticity, np.ones(N))[0].sum()


def test_both_demand_shapes_agree_near_the_starting_price():
    slopes = [
        (true_demand(World("", shape=s), 1.001, -1.8) - 1) / 0.001
        for s in ("constant", "steepening")
    ]
    assert slopes == pytest.approx([-1.8, -1.8], abs=0.01)
    high = [
        true_demand(World("", shape=s), 1.5, -1.8)
        for s in ("constant", "steepening")
    ]
    assert high[1] < high[0]


def test_shared_estimation_error_does_not_average_out():
    rng = np.random.default_rng(0)
    e = draw_elasticities(np.full(400, -3.0), np.full(400, 0.5), 0.2, 2000, rng)
    assert e.mean(axis=1).std() == pytest.approx(0.2, abs=0.02)
    assert e[:, 0].std() == pytest.approx(0.5, abs=0.04)


@pytest.mark.parametrize("world", WORLDS, ids=lambda w: w.name)
def test_nothing_beats_the_oracle_under_the_same_rules(store, world):
    table, shocks, cost = store
    e = table["elasticity"].to_numpy()[None, :]
    best = total_profit(
        world, policies.oracle(world, table, cost, e, RULES), cost, e
    )
    for path in (policies.hold(N), policies.engine(table, shocks, RULES)):
        assert total_profit(world, path, cost, e) <= best * (1 + 1e-9)


def test_engine_path_does_not_depend_on_sales_volume(store):
    # This is what allows one path to be reused in every simulated market.
    table, shocks, _ = store
    bigger = table.assign(baseline_units=table["baseline_units"] * 7)
    np.testing.assert_allclose(
        policies.engine(table, shocks, RULES), policies.engine(bigger, shocks, RULES)
    )


def test_drift_limit_stops_prices_creeping_up(store):
    table, shocks, _ = store
    table = table.assign(elasticity=-1.0, unit_cost=np.nan)
    unlimited = PricingRules(max_drift=1e6)
    before = policies.engine(table, shocks, unlimited, reference_follows_price=True)
    after = policies.engine(table, shocks, RULES)
    assert before[-1].mean() > 1.4
    # The reference is a one-year median, so it can catch up only once.
    assert after.max() <= (1 + RULES.max_drift) ** 2 + 1e-9
    assert after[:6].max() <= 1 + RULES.max_drift + 1e-9


def test_cost_plus_reaches_its_margin():
    path = policies.cost_plus(np.array([0.5, 0.8]), target_margin=0.30)
    assert 1 - np.array([0.5, 0.8]) / path[-1] == pytest.approx([0.30, 0.30])
    assert path[0].tolist() == pytest.approx([0.9, 1.1])
