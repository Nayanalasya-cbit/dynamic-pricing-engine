import numpy as np


def point_metrics(y_true, y_pred):
    error = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error ** 2).mean())),
    }


def pinball_loss(y_true, y_pred, alpha):
    error = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.where(error >= 0, alpha * error, (alpha - 1) * error).mean())
