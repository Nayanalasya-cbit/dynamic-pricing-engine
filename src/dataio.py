"""Cached loading, so repeated calls never re-read data or models from disk."""

from functools import lru_cache

import joblib
import pandas as pd

from src import config


def _require(path, stage):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.pipeline` "
            f"(stage: {stage}) first."
        )


@lru_cache(maxsize=1)
def load_features():
    """Feature table. Shared between callers: copy it before modifying."""
    _require(config.FEATURES_PATH, "features")
    return pd.read_parquet(config.FEATURES_PATH)


@lru_cache(maxsize=1)
def _latest_rows():
    df = load_features()
    return df.loc[df.groupby("id")["date"].idxmax()].set_index("id", drop=False)


def latest_row(product_id):
    """Most recent feature row for one item-store series."""
    rows = _latest_rows()
    if product_id not in rows.index:
        raise ValueError(f"Product {product_id} not found")
    return rows.loc[product_id]


@lru_cache(maxsize=None)
def load_model(name):
    path = config.MODELS_DIR / f"{name}.pkl"
    _require(path, "models")
    return joblib.load(path)


def save_model(model, name):
    config.ensure_dirs()
    joblib.dump(model, config.MODELS_DIR / f"{name}.pkl")
    load_model.cache_clear()
