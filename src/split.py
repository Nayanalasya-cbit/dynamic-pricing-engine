"""Time-based splits shared by every model."""

from src import config


def train_test_masks(dates, train_end=config.TRAIN_END):
    train = dates <= train_end
    return train, ~train


def train_calibration_test_masks(
    dates,
    train_end=config.CONFORMAL_TRAIN_END,
    calibration_end=config.CALIBRATION_END,
):
    train = dates <= train_end
    calibration = (dates > train_end) & (dates <= calibration_end)
    test = dates > calibration_end
    return train, calibration, test
