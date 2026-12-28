import lightgbm as lgb

from src import config, dataio
from src.models.metrics import point_metrics
from src.split import train_test_masks

MODEL_NAME = "lightgbm_demand"


def train_lightgbm():
    df = dataio.load_features()
    train, test = train_test_masks(df["date"])
    X, y = df[config.FEATURES], df[config.TARGET]

    print(f"Training LightGBM on {train.sum()} rows, testing on {test.sum()}...")
    model = lgb.LGBMRegressor(objective="regression", **config.LGBM_PARAMS)
    model.fit(X[train], y[train])
    dataio.save_model(model, MODEL_NAME)

    metrics = point_metrics(y[test], model.predict(X[test]))
    print(f"LightGBM           MAE {metrics['mae']:.3f}  RMSE {metrics['rmse']:.3f}")
    return metrics


if __name__ == "__main__":
    train_lightgbm()
