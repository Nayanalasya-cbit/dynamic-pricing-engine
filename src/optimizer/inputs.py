"""Everything the optimizer needs to know about each product."""

import numpy as np
import pandas as pd

from src import config, dataio
from src.response.demand import PriceResponse

HISTORY_DAYS = 28
REFERENCE_DAYS = 364
DECISION_GAP = 5     # data ends on a Sunday; the next price week starts Saturday
BACKTEST_WEEKS = 52
MIN_HISTORY_SELLING_DAYS = 21
MIN_SHOCKS = 8       # below this, borrow the shocks of all products


def backtest_weekly_baseline(units, weeks=BACKTEST_WEEKS):
    """Past (forecast, actual) weekly sales, forecasting as for the next week.

    units is one series of daily sales. The forecast for a week is 7 times the
    average of 28 days ending DECISION_GAP full days before that week starts.
    Weeks whose history is mostly empty are skipped: straight after a stockout
    the average is near zero, and dividing by it gives meaningless errors.
    """
    pairs = []
    for k in range(weeks):
        actual_end = len(units) - 7 * k
        actual_start = actual_end - 7
        history_end = actual_start - DECISION_GAP
        if history_end < HISTORY_DAYS:
            break
        history = units[history_end - HISTORY_DAYS:history_end]
        if (history > 0).sum() >= MIN_HISTORY_SELLING_DAYS:
            pairs.append((7 * history.mean(), units[actual_start:actual_end].sum()))
    return np.array(pairs, dtype=float).reshape(-1, 2)


def demand_shocks(pairs):
    """Actual / forecast, scaled to average 1 so they add spread, not bias."""
    if len(pairs) == 0 or pairs[:, 1].sum() == 0:
        return np.array([])
    ratios = pairs[:, 1] / pairs[:, 0]
    return ratios / ratios.mean()


def trailing_run(flags):
    """Length of the run of True values at the end of a boolean array."""
    false_positions = np.flatnonzero(~flags)
    return len(flags) if len(false_positions) == 0 else (
        len(flags) - 1 - false_positions[-1]
    )


def build_inputs(costs=None):
    """One row per product, its demand shocks, and the pooled backtest.

    costs: optional Series of unit cost, indexed by item-store id.
    """
    df = dataio.load_features().sort_values(["id", "date"])
    response = PriceResponse.load().table

    rows, backtests = [], {}
    for product_id, g in df.groupby("id", sort=True):
        units, prices = g[config.TARGET].to_numpy(float), g["price"].to_numpy()
        e = response.loc[product_id]
        rows.append({
            "id": product_id,
            "dept_id": e["dept_id"],
            "current_price": prices[-1],
            "baseline_units": 7 * units[-HISTORY_DAYS:].mean(),
            "reference_price": float(np.median(prices[-REFERENCE_DAYS:])),
            "history_min": prices.min(),
            "history_max": prices.max(),
            "days_at_price": trailing_run(np.abs(prices - prices[-1]) < 1e-9),
            "zero_days": trailing_run(units == 0),
            "elasticity": e["elasticity"],
            "std_error": e["std_error"],
            "price_changes": int(e["price_changes"]),
        })
        backtests[product_id] = backtest_weekly_baseline(units)

    table = pd.DataFrame(rows).set_index("id")
    table["unit_cost"] = np.nan
    if costs is not None:
        unknown = costs.index.difference(table.index)
        if len(unknown):
            raise ValueError(f"Costs given for unknown products: {list(unknown)[:5]}")
        if not (costs > 0).all():
            raise ValueError("Unit costs must be positive.")
        table["unit_cost"] = costs.reindex(table.index)

    shocks = {i: demand_shocks(pairs) for i, pairs in backtests.items()}
    pooled = np.concatenate(list(shocks.values()))
    shocks = {i: x if len(x) >= MIN_SHOCKS else pooled for i, x in shocks.items()}
    return table, shocks, np.concatenate(list(backtests.values()))


def baseline_accuracy(backtest):
    """Accuracy of the weekly baseline."""
    forecast, actual = backtest[:, 0], backtest[:, 1]
    return {
        "wape": float(np.abs(actual - forecast).sum() / actual.sum()),
        "bias": float(forecast.sum() / actual.sum() - 1),
        "weeks_tested": int(len(backtest)),
    }
