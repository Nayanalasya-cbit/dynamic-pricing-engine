import numpy as np
import pandas as pd

from src.elasticity.common import load_log_data


def fixed_effects_elasticity(df):
    """log_demand ~ log_price + item-store FE + weekday + month + year + SNAP.

    Subtracting each series' mean gives exactly the same coefficient as one
    dummy column per series (Frisch-Waugh-Lovell), without building a dense
    matrix with one column per product.
    """
    dummies = pd.get_dummies(
        df[["wday", "month", "year"]].astype("category"),
        drop_first=True,
        dtype="float64",
    )
    X = pd.concat(
        [df[["log_price", "snap_CA", "snap_TX", "snap_WI"]], dummies], axis=1
    ).astype("float64")
    y = df["log_demand"]

    X = X - X.groupby(df["id"]).transform("mean")
    y = y - y.groupby(df["id"]).transform("mean")

    return float(np.linalg.lstsq(X.to_numpy(), y.to_numpy(), rcond=None)[0][0])


def main():
    df = load_log_data()
    print("\nITEM-STORE FIXED EFFECTS ELASTICITY")
    print("=" * 45)
    print(f"Observations       : {len(df)}")
    print(f"Item-store groups  : {df['id'].nunique()}")
    print(f"Elasticity         : {fixed_effects_elasticity(df):.6f}")


if __name__ == "__main__":
    main()
