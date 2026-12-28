import numpy as np
import pandas as pd
import pytest

from src.dashboard import views
from src.optimizer.rules import PricingRules, price_bounds


def test_every_limit_the_optimizer_can_report_has_an_explanation():
    # Make each rule the tightest in turn and collect the names it returns.
    names = set()
    rng = np.random.default_rng(0)
    for _ in range(500):
        low, high, ref = rng.uniform(0.5, 1), rng.uniform(1, 1.5), rng.uniform(0.8, 1.2)
        out = price_bounds(1.0, rng.uniform(0.3, 1), rng.uniform(-4, 0),
                           low, high, ref, PricingRules())
        names |= {out[1], out[3]}
    assert names == set(views.LIMITS)
    for name in names:
        assert views.explain(f"limited by {name}").endswith(".")
        assert views.explain(f"already at limit: {name}").endswith(".")


def test_wording():
    row = {"action": "raise", "current_price": 1.6, "price": 1.68}
    assert views.headline(row) == "Raise from $1.60 to $1.68"
    assert views.headline({**row, "action": "hold", "price": 1.6}) == "Hold at $1.60"
    assert views.short_name("FOODS_3_090_CA_3_validation") == "FOODS_3_090, store CA_3"


def test_product_curve_matches_the_pricing_formula():
    table = pd.DataFrame({
        "current_price": [2.0], "reference_price": [2.0], "baseline_units": [100.0],
        "history_min": [1.5], "history_max": [2.5], "elasticity": [-2.0],
        "std_error": [0.3], "unit_cost": [np.nan],
    }, index=["A"])
    curve, (low, high) = views.product_curve(table, "A", PricingRules(cost_ratio=0.7))
    now = curve.iloc[len(curve) // 2]
    assert now["price"] == pytest.approx(2.0)
    assert now["profit"] == pytest.approx((2.0 - 1.4) * 100)
    assert low < 2.0 < high
    # Holds below cost too, where a larger volume means a larger loss.
    assert (curve["profit_low"] <= curve["profit_high"]).all()
