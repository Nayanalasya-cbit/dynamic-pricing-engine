import numpy as np

from src import config, dataio
from src.models.metrics import point_metrics
from src.split import train_test_masks


def main():
    """How often the saved model predicts negative demand, and if clipping helps."""
    df = dataio.load_features()
    _, test = train_test_masks(df["date"])
    y = df.loc[test, config.TARGET]

    model = dataio.load_model("lightgbm_demand")
    predictions = model.predict(df.loc[test, config.FEATURES])

    raw = point_metrics(y, predictions)
    clipped = point_metrics(y, np.maximum(predictions, 0))

    print("\nNEGATIVE DEMAND CHECK")
    print("=" * 40)
    print(f"Negative predictions : {(predictions < 0).sum()} "
          f"({(predictions < 0).mean():.4%})")
    print(f"Prediction range     : {predictions.min():.4f} "
          f"to {predictions.max():.4f}")
    print(f"MAE  raw / clipped   : {raw['mae']:.6f} / {clipped['mae']:.6f}")
    print(f"RMSE raw / clipped   : {raw['rmse']:.6f} / {clipped['rmse']:.6f}")


if __name__ == "__main__":
    main()
