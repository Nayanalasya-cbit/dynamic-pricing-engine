"""Find clean price changes and measure what happened to sales around them.

For each week t where a series changes price, compare average log weekly sales
in the WINDOW weeks before t with the WINDOW weeks from t onward. The same
comparison for unchanged series in the same department is subtracted, which
removes shared trends, holidays and seasonality (difference-in-differences).
"""

import numpy as np
import pandas as pd

from src import config

EVENT_COLUMNS = [
    "id", "item_id", "dept_id", "t", "week_start", "dlp", "dy",
]


def build_weekly_panel(df):
    """One row per series and complete Walmart week. Prices change weekly."""
    weekly = df.groupby(
        ["id", "item_id", "dept_id", "store_id", "wm_yr_wk"], as_index=False
    ).agg(
        units=(config.TARGET, "sum"),
        days=(config.TARGET, "size"),
        price=("price", "first"),
        selling_days=(config.TARGET, lambda s: (s > 0).sum()),
        week_start=("date", "min"),
    )
    weekly = weekly[weekly["days"] == 7].copy()

    week_index = {w: i for i, w in enumerate(sorted(df["wm_yr_wk"].unique()))}
    weekly["t"] = weekly["wm_yr_wk"].map(week_index)
    weekly["log_price"] = np.log(weekly["price"])
    # Weeks with zero sales become missing and are excluded by the
    # selling-days rule below, rather than being given an arbitrary log value.
    weekly["log_units"] = np.log(weekly["units"].where(weekly["units"] > 0))
    return weekly


def extract_events(
    weekly,
    window=config.EVENT_WINDOW_WEEKS,
    min_change=config.MIN_LOG_PRICE_CHANGE,
    min_selling_days=config.MIN_SELLING_DAYS,
    min_controls=config.MIN_CONTROLS,
    placebo_shift=0,
):
    """Return one row per clean price change.

    dlp : change in log price
    dy  : change in log sales beyond that of unchanged series

    A clean change has one constant price before and one after, and enough
    selling days in every week to make a stockout unlikely.

    With placebo_shift=k, sales are measured k weeks before the true change,
    when nothing had happened yet. The estimated effect should then be zero.
    """
    def pivot(column):
        wide = weekly.pivot(index="id", columns="t", values=column)
        return wide.reindex(columns=range(int(weekly["t"].max()) + 1))

    log_units, log_price = pivot("log_units"), pivot("log_price")
    selling_days = pivot("selling_days")
    info = weekly.drop_duplicates("id").set_index("id")[["item_id", "dept_id"]]
    info = info.reindex(log_units.index)
    week_start = weekly.groupby("t")["week_start"].min()

    def constant(prices):
        complete = prices.notna().all(axis=1)
        return complete & (prices.max(axis=1) - prices.min(axis=1) < 1e-9)

    events = []
    n_weeks = log_units.shape[1]

    for t in range(window + placebo_shift, n_weeks - window + 1):
        price_before = log_price[range(t - window, t)]
        price_after = log_price[range(t, t + window)]
        s = t - placebo_shift
        before, after = range(s - window, s), range(s, s + window)

        clean = (
            constant(price_before)
            & constant(price_after)
            & (selling_days[[*before, *after]].min(axis=1) >= min_selling_days)
            & log_units[[*before, *after]].notna().all(axis=1)
        )
        if placebo_shift:
            clean &= constant(log_price[range(s - window, t)])

        dlp = price_after.mean(axis=1) - price_before.mean(axis=1)
        dy = log_units[after].mean(axis=1) - log_units[before].mean(axis=1)

        control = clean & (dlp.abs() < 1e-9)
        by_dept = dy[control].groupby(info.loc[control, "dept_id"])
        trend = by_dept.mean()[by_dept.size() >= min_controls]

        changed = clean & (dlp.abs() >= min_change)
        changed &= info["dept_id"].isin(trend.index)
        if not changed.any():
            continue

        rows = info[changed].copy()
        rows["t"] = t
        rows["week_start"] = week_start[t]
        rows["dlp"] = dlp[changed]
        rows["dy"] = dy[changed] - rows["dept_id"].map(trend)
        events.append(rows.reset_index())

    if not events:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    return pd.concat(events, ignore_index=True)[EVENT_COLUMNS]
