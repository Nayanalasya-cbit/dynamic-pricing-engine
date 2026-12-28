import lightgbm as lgb

from mapie.regression import ConformalizedQuantileRegressor
from mapie.metrics.regression import regression_coverage_score
from mapie.metrics.regression import regression_mean_width_score

from src import config, dataio
from src.split import train_calibration_test_masks

OUTPUT_PATH = config.CONFORMAL_PREDICTIONS_PATH


def train_conformal_model():

    print("Loading feature dataset...")

    df = dataio.load_features().sort_values("date").reset_index(drop=True)

    print("Dataset shape:", df.shape)

    train, calibration, test = (
        df[mask] for mask in train_calibration_test_masks(df["date"])
    )

    print("\nData split")
    print("----------------")
    print("Training:", len(train))
    print("Calibration:", len(calibration))
    print("Testing:", len(test))

    print("\nDates")
    print("----------------")
    print("Training end:", config.CONFORMAL_TRAIN_END)
    print("Calibration end:", config.CALIBRATION_END)

    X_train = train[config.FEATURES]
    y_train = train[config.TARGET]

    X_calibration = calibration[config.FEATURES]
    y_calibration = calibration[config.TARGET]

    X_test = test[config.FEATURES]
    y_test = test[config.TARGET]

    print("\nTraining quantile model...")

    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.5,
        **config.LGBM_PARAMS
    )

    print("Creating conformalized quantile regressor...")

    mapie = ConformalizedQuantileRegressor(
        estimator=model,
        confidence_level=0.80
    )

    print("\nFitting model...")

    mapie.fit(
        X_train,
        y_train
    )

    print("Model fitted.")

    print("\nConformalizing...")

    mapie.conformalize(
        X_calibration,
        y_calibration
    )

    print("Calibration complete.")

    print("\nGenerating prediction intervals...")

    predictions, intervals = mapie.predict_interval(
        X_test
    )

    lower = intervals[:, 0, 0]
    upper = intervals[:, 1, 0]

    coverage = regression_coverage_score(
        y_test.values,
        intervals
    )[0]

    mean_width = regression_mean_width_score(
        intervals
    )[0]

    print("\nConformal Results")
    print("----------------")
    print("Target coverage :", 0.80)
    print("Actual coverage :", coverage)
    print("Mean interval width:", mean_width)

    results = test[
        [
            "id",
            "item_id",
            "store_id",
            "date",
            "price",
            "units_sold"
        ]
    ].copy()

    results["prediction"] = predictions
    results["lower_bound"] = lower
    results["upper_bound"] = upper

    results.to_parquet(
        OUTPUT_PATH,
        index=False
    )

    print("\nSaved predictions to:")
    print(OUTPUT_PATH)

    print("\nConformal calibration complete.")


if __name__ == "__main__":
    train_conformal_model()
