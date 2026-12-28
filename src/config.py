"""Single source of truth for paths, features, dates and model settings."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "m5"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SALES_PATH = RAW_DIR / "sales_train_validation.csv"
CALENDAR_PATH = RAW_DIR / "calendar.csv"
PRICES_PATH = RAW_DIR / "sell_prices.csv"

PRICING_DATA_PATH = PROCESSED_DIR / "m5_pricing_data.parquet"
FEATURES_PATH = PROCESSED_DIR / "m5_features.parquet"
QUANTILE_PREDICTIONS_PATH = PROCESSED_DIR / "quantile_predictions.parquet"
CONFORMAL_PREDICTIONS_PATH = PROCESSED_DIR / "conformal_predictions.parquet"
ELASTICITIES_PATH = PROCESSED_DIR / "elasticities.parquet"

TOP_N_SERIES = 500
TARGET = "units_sold"

FEATURES = [
    "price",
    "lag_1",
    "lag_7",
    "lag_28",
    "rolling_7",
    "rolling_28",
    "wday",
    "month",
    "year",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]

# Fixed dates rather than quantiles of the data, so that changing the product
# selection can never silently move the train/test boundary.
#   point + quantile models : train <= TRAIN_END, test after it
#   conformal models        : train <= CONFORMAL_TRAIN_END,
#                             calibrate <= CALIBRATION_END, test after it
CONFORMAL_TRAIN_END = pd.Timestamp("2014-11-07")
TRAIN_END = pd.Timestamp("2015-05-04")
CALIBRATION_END = pd.Timestamp("2015-08-01")

# Products are ranked on sales up to the earliest training boundary, so no
# calibration or test period can influence which products are studied.
SELECTION_END = CONFORMAL_TRAIN_END

LGBM_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}

# Price-response estimation
EVENT_WINDOW_WEEKS = 4      # weeks compared on each side of a price change
MIN_LOG_PRICE_CHANGE = 0.02  # ignore changes smaller than about 2%
MIN_SELLING_DAYS = 6        # each week needs sales on at least this many days
MIN_CONTROLS = 5            # unchanged series needed to form a control group


def ensure_dirs():
    for directory in (PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
