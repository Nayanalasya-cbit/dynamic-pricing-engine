import pandas as pd

from src import config, dataio

HISTORY_FEATURES = ["lag_1", "lag_7", "lag_28", "rolling_7", "rolling_28"]


def add_history_features(df):
    """Add lag and rolling features that only use days before each row."""
    df = df.sort_values(["id", "date"]).reset_index(drop=True)
    units = df.groupby("id")[config.TARGET]

    for lag in (1, 7, 28):
        df[f"lag_{lag}"] = units.shift(lag)

    # Shift first so today's demand is never included.
    previous_sales = units.shift(1)
    for window in (7, 28):
        df[f"rolling_{window}"] = previous_sales.groupby(df["id"]).transform(
            lambda s, w=window: s.rolling(w).mean()
        )

    return df


def build_features():
    config.ensure_dirs()

    print("Building features...")
    df = add_history_features(pd.read_parquet(config.PRICING_DATA_PATH))
    df = df.dropna(subset=HISTORY_FEATURES).reset_index(drop=True)

    df.to_parquet(config.FEATURES_PATH, index=False)
    dataio.load_features.cache_clear()
    dataio._latest_rows.cache_clear()

    print(f"Saved {df.shape} to {config.FEATURES_PATH}")
    return {"rows": len(df)}


if __name__ == "__main__":
    build_features()
