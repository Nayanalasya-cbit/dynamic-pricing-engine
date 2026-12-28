import pandas as pd

from src import config, dataio


def main():
    model = dataio.load_model("lightgbm_demand")
    importance = pd.DataFrame({
        "feature": config.FEATURES,
        "importance": model.feature_importances_,
    })
    importance["importance_pct"] = (
        importance["importance"] / importance["importance"].sum() * 100
    )

    print("\nLightGBM Feature Importance (number of splits)")
    print("=" * 55)
    print(
        importance.sort_values("importance", ascending=False)
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
