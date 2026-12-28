"""Checks that the elasticities describe real price responses."""

import numpy as np
import pandas as pd

from src import config, dataio
from src.response.estimate import HierarchicalElasticity, pooled_elasticity
from src.response.events import extract_events


def score(events, predicted):
    """Error in predicted log sales change, relative to assuming no effect."""
    actual = events["dy"].to_numpy()
    predicted = np.asarray(predicted, dtype=float)
    rmse = float(np.sqrt(((actual - predicted) ** 2).mean()))
    rmse_zero = float(np.sqrt((actual ** 2).mean()))
    return {
        "events": len(events),
        "items": int(events["item_id"].nunique()),
        "rmse": rmse,
        "rmse_no_effect": rmse_zero,
        "improvement": 1 - rmse / rmse_zero,
    }


def predict_changes(model, events):
    return [
        model.predict(e.item_id, e.dept_id)[0] * e.dlp
        for e in events.itertuples()
    ]


def time_holdout(events, train_end=config.TRAIN_END):
    """Fit on price changes whose window ended by train_end; test on later ones."""
    window_end = events["week_start"] + pd.Timedelta(
        weeks=config.EVENT_WINDOW_WEEKS
    )
    train = events[window_end <= train_end]
    test = events[events["week_start"] > train_end]
    model = HierarchicalElasticity.fit(train)
    return score(test, predict_changes(model, test)), test


def item_cross_validation(events, folds=5, seed=42):
    """Predict items never used in fitting, so only the prior can help."""
    items = np.random.default_rng(seed).permutation(events["item_id"].unique())
    predicted = pd.Series(index=events.index, dtype=float)
    for fold in range(folds):
        held_out = events["item_id"].isin(items[fold::folds])
        model = HierarchicalElasticity.fit(events[~held_out])
        predicted[held_out] = predict_changes(model, events[held_out])
    return score(events, predicted)


def placebo_test(weekly, shift=config.EVENT_WINDOW_WEEKS):
    """Measure the 'effect' before the price changed. Should be near zero."""
    return pooled_elasticity(extract_events(weekly, placebo_shift=shift))


def lightgbm_changes(events, df, weekly):
    """What the demand model says happens at the same price changes.

    Predictions are made at the new price and again at the old price, with all
    other features identical, over the weeks after each change.
    """
    model = dataio.load_model("lightgbm_demand")
    week_index = weekly.drop_duplicates("wm_yr_wk").set_index("wm_yr_wk")["t"]
    daily = df[df["id"].isin(events["id"])].copy()
    daily["day_t"] = daily["wm_yr_wk"].map(week_index)

    changes = events[["id", "t", "dlp"]].copy()
    changes["event"] = events.index
    rows = daily.merge(changes, on="id")
    rows = rows[
        rows["day_t"].between(rows["t"], rows["t"] + config.EVENT_WINDOW_WEEKS - 1)
    ]

    X = rows[config.FEATURES]
    X_old = X.assign(price=rows["price"] / np.exp(rows["dlp"]))
    totals = pd.DataFrame({
        "event": rows["event"],
        "new": np.maximum(model.predict(X), 0.01),
        "old": np.maximum(model.predict(X_old), 0.01),
    }).groupby("event").sum()
    return np.log(totals["new"] / totals["old"]).reindex(events.index)
