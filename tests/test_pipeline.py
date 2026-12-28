import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.prepare_m5 import select_top_series
from src.elasticity.fixed_effects_elasticity import fixed_effects_elasticity
from src.features.build_features import HISTORY_FEATURES, add_history_features
from src.split import train_calibration_test_masks, train_test_masks


def sales_frame(days=60):
    rng = np.random.default_rng(0)
    return pd.concat([
        pd.DataFrame({
            "id": i,
            "date": pd.date_range("2015-01-01", periods=days),
            "units_sold": rng.integers(0, 50, days),
        }) for i in ("A", "B")
    ], ignore_index=True)


def test_history_features_never_use_today_or_the_future():
    df = sales_frame()
    changed = df.copy()
    cutoff = pd.Timestamp("2015-02-10")
    changed.loc[changed["date"] >= cutoff, "units_sold"] = 9999

    before, after = add_history_features(df), add_history_features(changed)
    known = before["date"] <= cutoff
    pd.testing.assert_frame_equal(
        before.loc[known, HISTORY_FEATURES], after.loc[known, HISTORY_FEATURES]
    )


def test_history_does_not_leak_between_series():
    first = add_history_features(sales_frame()).groupby("id").head(1)
    assert first[HISTORY_FEATURES].isna().all().all()


def test_splits_are_ordered_and_cover_everything():
    dates = pd.Series(pd.date_range("2011-01-29", "2016-04-24"))
    train, test = train_test_masks(dates)
    assert dates[train].max() == config.TRAIN_END < dates[test].min()

    parts = train_calibration_test_masks(dates)
    assert (sum(p.astype(int) for p in parts) == 1).all()
    assert dates[parts[0]].max() < dates[parts[1]].min()
    assert dates[parts[1]].max() < dates[parts[2]].min()


def test_product_selection_ignores_later_sales():
    calendar = pd.DataFrame({
        "d": ["d_1", "d_2"], "date": ["2014-01-01", "2016-01-01"]
    })
    sales = pd.DataFrame({
        "id": ["early", "late"], "d_1": [10, 1], "d_2": [0, 1000]
    })
    top = select_top_series(sales, calendar, 1, pd.Timestamp("2015-01-01"))
    assert top["id"].tolist() == ["early"]


def test_fixed_effects_match_the_dummy_variable_regression():
    rng = np.random.default_rng(1)
    n = 600
    df = pd.DataFrame({
        "id": rng.choice(list("ABCDE"), n),
        "log_price": rng.normal(size=n),
        "wday": rng.integers(1, 8, n),
        "month": rng.integers(1, 13, n),
        "year": rng.integers(2011, 2016, n),
        **{f"snap_{s}": rng.integers(0, 2, n) for s in ("CA", "TX", "WI")},
    })
    df["log_demand"] = (
        -1.3 * df["log_price"] + df["id"].map(ord) + rng.normal(size=n)
    )
    dummies = pd.get_dummies(
        df[["id", "wday", "month", "year"]].astype("category"),
        drop_first=True, dtype=float,
    )
    X = np.column_stack([
        np.ones(n), df[["log_price", "snap_CA", "snap_TX", "snap_WI"]], dummies
    ])
    expected = np.linalg.lstsq(X, df["log_demand"], rcond=None)[0][1]
    assert fixed_effects_elasticity(df) == pytest.approx(expected)
