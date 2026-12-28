import numpy as np
import pandas as pd
import pytest

from src.response.demand import PriceResponse, demand_at_price
from src.response.estimate import HierarchicalElasticity, pooled_elasticity
from src.response.events import build_weekly_panel, extract_events


def synthetic_sales(elasticity, n_items=40, weeks=40, seed=0):
    """Daily sales with a known elasticity and a demand trend shared by all.

    Half the items change price by about 10%; the rest are controls.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-03", periods=weeks * 7)
    week = np.arange(len(dates)) // 7
    frames = []
    for i in range(n_items):
        price = np.full(len(dates), 2.0)
        if i < n_items // 2:
            price[week >= rng.integers(12, 28)] = rng.choice([1.8, 2.2])
        mean = 200 * np.exp(0.01 * week) * (price / 2.0) ** elasticity
        frames.append(pd.DataFrame({
            "id": f"I{i}_S1", "item_id": f"I{i}", "dept_id": "D1",
            "store_id": "S1", "wm_yr_wk": 11000 + week, "date": dates,
            "price": price, "units_sold": rng.poisson(mean),
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("truth", [-2.5, -1.0, 0.0])
def test_recovers_known_elasticity_despite_shared_trend(truth):
    events = extract_events(build_weekly_panel(synthetic_sales(truth)))
    assert len(events) == 20
    assert pooled_elasticity(events)["elasticity"] == pytest.approx(truth, abs=0.1)


def test_placebo_finds_nothing_before_the_change():
    weekly = build_weekly_panel(synthetic_sales(-2.0))
    placebo = pooled_elasticity(extract_events(weekly, placebo_shift=4))
    assert placebo["elasticity"] == pytest.approx(0, abs=0.1)


def test_price_change_next_to_a_stockout_is_rejected():
    df = synthetic_sales(-2.0)
    one = df["id"] == "I0_S1"
    change_week = df[one].loc[df[one]["price"] != 2.0, "wm_yr_wk"].min()
    df.loc[one & (df["wm_yr_wk"] == change_week + 1), "units_sold"] = 0
    events = extract_events(build_weekly_panel(df))
    assert "I0_S1" not in set(events["id"])


def make_events(slopes, changes=4, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for (dept, item), slope in slopes.items():
        for t in range(changes):
            dlp = rng.choice([-0.1, 0.1])
            rows.append((dept, item, t, dlp, slope * dlp + rng.normal(0, noise)))
    return pd.DataFrame(rows, columns=["dept_id", "item_id", "t", "dlp", "dy"])


def test_more_price_changes_means_less_shrinkage():
    slopes = {("D1", f"I{i}"): -1.0 - (i % 5) * 0.5 for i in range(20)}
    events = pd.concat([
        make_events(slopes),
        make_events({("D1", "FEW"): -5.0}, changes=1, noise=0),
        make_events({("D1", "MANY"): -5.0}, changes=60, noise=0),
    ])
    model = HierarchicalElasticity.fit(events)
    few, many = (model.predict(i, "D1")[0] for i in ("FEW", "MANY"))
    assert -5.0 <= many < few < model.departments.loc["D1", "mean"]


def test_items_without_evidence_fall_back_and_are_less_certain():
    slopes = {(d, f"{d}{i}"): -1.0 - i * 0.2 for d in ("D1", "D2") for i in range(8)}
    model = HierarchicalElasticity.fit(make_events(slopes))
    _, item_se, evidence, _ = model.predict("D11", "D1")
    assert evidence == "item"
    _, dept_se, evidence, changes = model.predict("NEW", "D1")
    assert (evidence, changes) == ("department", 0)
    assert dept_se > item_se
    assert model.predict("NEW", "NEW")[2] == "overall"


def test_demand_at_price():
    assert demand_at_price(100, 2.0, 2.0, -1.8) == pytest.approx(100)
    assert demand_at_price(100, 1.0, 1.2, -1.8) == pytest.approx(72.0, abs=0.1)
    with pytest.raises(ValueError):
        demand_at_price(100, 2.0, 0, -1.8)


@pytest.mark.parametrize("elasticity", [-3.0, -0.5, 0.0, 0.7])
def test_raising_price_never_raises_demand(elasticity):
    prices = np.linspace(0.5, 4, 50)
    demand = demand_at_price(100, 2.0, prices, elasticity)
    assert (np.diff(demand) <= 1e-9).all()
    assert (demand >= 0).all()


def test_curve_band_contains_demand_and_is_exact_at_current_price():
    response = PriceResponse(pd.DataFrame({
        "id": ["A"], "elasticity": [-1.8], "std_error": [0.4],
    }))
    curve = response.curve("A", 100, 2.0, [1.6, 2.0, 2.4])
    assert (curve["demand_low"] <= curve["demand"]).all()
    assert (curve["demand"] <= curve["demand_high"]).all()
    assert curve.loc[1, ["demand_low", "demand_high"]].tolist() == [100, 100]
    with pytest.raises(ValueError):
        response.elasticity("missing")
