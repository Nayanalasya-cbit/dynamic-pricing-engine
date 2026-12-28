from sklearn.linear_model import LinearRegression

from src import config, dataio
from src.models.metrics import point_metrics
from src.split import train_test_masks


def train_baseline():
    df = dataio.load_features()
    train, test = train_test_masks(df["date"])
    X, y = df[config.FEATURES], df[config.TARGET]

    model = LinearRegression().fit(X[train], y[train])

    results = {
        "linear_regression": point_metrics(y[test], model.predict(X[test])),
        # A model that cannot beat a 7-day average is not worth deploying.
        "rolling_7": point_metrics(y[test], df.loc[test, "rolling_7"]),
    }
    for name, m in results.items():
        print(f"{name:18s} MAE {m['mae']:.3f}  RMSE {m['rmse']:.3f}")
    return results


if __name__ == "__main__":
    train_baseline()
