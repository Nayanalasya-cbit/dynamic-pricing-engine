"""Estimate, validate and save price elasticities for every series."""

import pandas as pd

from src import config, dataio
from src.response import validate
from src.response.estimate import (
    HierarchicalElasticity,
    cross_store_elasticity,
    pooled_elasticity,
)
from src.response.events import build_weekly_panel, extract_events


def build_table(model, series):
    rows = []
    for s in series.itertuples():
        mean, se, evidence, changes = model.predict(s.item_id, s.dept_id)
        rows.append((s.id, s.item_id, s.dept_id, mean, se, evidence, changes))
    return pd.DataFrame(rows, columns=[
        "id", "item_id", "dept_id", "elasticity", "std_error",
        "evidence", "price_changes",
    ])


def fit_price_response():
    config.ensure_dirs()
    df = dataio.load_features()

    print("Finding clean price changes...")
    weekly = build_weekly_panel(df)
    events = extract_events(weekly)

    holdout, test_events = validate.time_holdout(events)
    metrics = {
        "before_after": pooled_elasticity(events),
        "cross_store": cross_store_elasticity(weekly, config.MIN_SELLING_DAYS),
        "placebo": validate.placebo_test(weekly),
        "time_holdout": holdout,
        "time_holdout_lightgbm": validate.score(
            test_events, validate.lightgbm_changes(test_events, df, weekly)
        ),
        "new_item_cv": validate.item_cross_validation(events),
    }

    # The saved table uses every price change; the scores above do not.
    model = HierarchicalElasticity.fit(events)
    series = df.drop_duplicates("id")[["id", "item_id", "dept_id"]]
    table = build_table(model, series)
    table.to_parquet(config.ELASTICITIES_PATH, index=False)

    metrics["saved"] = {
        "series": len(table),
        "median_elasticity": float(table["elasticity"].median()),
        "min_elasticity": float(table["elasticity"].min()),
        "max_elasticity": float(table["elasticity"].max()),
        "share_negative": float((table["elasticity"] < 0).mean()),
        "series_by_evidence": table["evidence"].value_counts().to_dict(),
    }

    for name in ("before_after", "cross_store", "placebo"):
        m = metrics[name]
        print(f"{name:22s} {m['elasticity']:+.2f} "
              f"(95% CI {m['ci_low']:+.2f} to {m['ci_high']:+.2f}, "
              f"n={m['events']}, items={m['items']})")
    for name in ("time_holdout", "time_holdout_lightgbm", "new_item_cv"):
        m = metrics[name]
        print(f"{name:22s} error vs assuming no effect: "
              f"{-m['improvement']:+.1%} ({m['events']} changes, "
              f"{m['items']} items)")
    print("\nBy department:")
    print(model.departments.assign(se=model.departments["var"] ** 0.5)
          [["mean", "se"]].round(2).to_string())
    print(metrics["saved"])
    return metrics


if __name__ == "__main__":
    fit_price_response()
