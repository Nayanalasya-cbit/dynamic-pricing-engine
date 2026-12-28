import pandas as pd

from src import config
from src.data.load_m5 import load_m5_data

ID_COLUMNS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

CALENDAR_COLUMNS = [
    "d", "date", "wm_yr_wk", "weekday", "wday", "month", "year",
    "event_name_1", "event_type_1", "event_name_2", "event_type_2",
    "snap_CA", "snap_TX", "snap_WI",
]


def select_top_series(sales, calendar, n, selection_end):
    """Rank series on sales up to selection_end only, to avoid leakage."""
    dates = pd.to_datetime(calendar.set_index("d")["date"])
    day_columns = [c for c in sales.columns if c.startswith("d_")]
    ranking_days = [d for d in day_columns if dates[d] <= selection_end]

    totals = sales[ranking_days].sum(axis=1)
    return sales.loc[totals.sort_values(ascending=False, kind="stable").index[:n]]


def prepare_m5():
    config.ensure_dirs()

    print("Loading raw M5 files...")
    calendar, sales, prices = load_m5_data()

    print(f"Selecting top {config.TOP_N_SERIES} of {len(sales)} series "
          f"on sales up to {config.SELECTION_END.date()}...")
    sales = select_top_series(
        sales, calendar, config.TOP_N_SERIES, config.SELECTION_END
    )

    day_columns = [c for c in sales.columns if c.startswith("d_")]
    data = sales.melt(
        id_vars=ID_COLUMNS,
        value_vars=day_columns,
        var_name="d",
        value_name=config.TARGET,
    )

    print("Joining calendar and prices...")
    data = data.merge(
        calendar[CALENDAR_COLUMNS], on="d", how="left", validate="many_to_one"
    )
    data = data.merge(
        prices,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
        validate="many_to_one",
    ).rename(columns={"sell_price": "price"})

    # No price means the item was not on sale in that store that week.
    data = data.dropna(subset=["price"])
    data["date"] = pd.to_datetime(data["date"])

    data.to_parquet(config.PRICING_DATA_PATH, index=False)
    print(f"Saved {data.shape} to {config.PRICING_DATA_PATH}")
    return {"rows": len(data), "series": int(data["id"].nunique())}


if __name__ == "__main__":
    prepare_m5()
