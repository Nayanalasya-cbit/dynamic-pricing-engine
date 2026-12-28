"""Turn price-change events into an elasticity and uncertainty per item."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


def pooled_elasticity(events):
    """Single elasticity, with standard errors clustered by item."""
    fit = sm.OLS(events["dy"], events[["dlp"]]).fit(
        cov_type="cluster",
        cov_kwds={"groups": pd.factorize(events["item_id"])[0]},
    )
    low, high = fit.conf_int().iloc[0]
    return {
        "elasticity": float(fit.params["dlp"]),
        "ci_low": float(low),
        "ci_high": float(high),
        "events": int(len(events)),
        "items": int(events["item_id"].nunique()),
    }


def cross_store_elasticity(weekly, min_selling_days, max_iter=500, tol=1e-8):
    """Independent check: the same item, in the same week, in other stores.

    Item-week effects absorb everything common to an item that week, including
    national promotions. Only price differences between stores remain.
    """
    d = weekly[weekly["selling_days"] >= min_selling_days].copy()
    d["item_week"] = d["item_id"] + "_" + d["t"].astype(str)
    d = d[d.groupby("item_week")["id"].transform("size") > 1]

    # Remove both sets of effects by alternating projections.
    z = d[["log_units", "log_price"]]
    for _ in range(max_iter):
        previous = z
        z = z - z.groupby(d["id"]).transform("mean")
        z = z - z.groupby(d["item_week"]).transform("mean")
        if (z - previous).abs().to_numpy().max() < tol:
            break

    return pooled_elasticity(pd.DataFrame({
        "dy": z["log_units"],
        "dlp": z["log_price"],
        "item_id": d["item_id"],
    }))


def _random_effects(means, variances):
    """DerSimonian-Laird: shared mean, its variance, and true spread tau^2."""
    means, variances = np.asarray(means, float), np.asarray(variances, float)
    w = 1 / variances
    fixed = (w * means).sum() / w.sum()
    q = (w * (means - fixed) ** 2).sum()
    scale = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (q - (len(means) - 1)) / scale) if len(means) > 1 else 0.0

    w = 1 / (variances + tau2)
    return (w * means).sum() / w.sum(), 1 / w.sum(), tau2


def _shrink(mean, variance, prior_mean, prior_variance):
    """Precision-weighted average of an estimate and its prior."""
    if prior_variance <= 0:
        return prior_mean, 0.0
    weight = prior_variance / (prior_variance + variance)
    return prior_mean + weight * (mean - prior_mean), weight * variance


def _item_estimates(events):
    """Unshrunk estimate per item.

    Several stores often change an item's price in the same week. They share
    one shock, so they are averaged into one observation.
    """
    changes = events.groupby(["dept_id", "item_id", "t"], as_index=False)[
        ["dlp", "dy"]
    ].mean()

    changes["xy"] = changes["dlp"] * changes["dy"]
    changes["xx"] = changes["dlp"] ** 2
    items = changes.groupby(["dept_id", "item_id"], as_index=False).agg(
        xy=("xy", "sum"), xx=("xx", "sum"), changes=("t", "size")
    )
    # A mix of opposite changes can average to almost no price variation.
    items = items[items["xx"] > 1e-6].copy()
    items["raw"] = items["xy"] / items["xx"]

    # Noise is pooled over items, because most have too few changes for their
    # own estimate. Items with one change contribute no within-item residual.
    merged = changes.merge(items[["item_id", "raw"]], on="item_id")
    residual = merged["dy"] - merged["raw"] * merged["dlp"]
    dof = len(merged) - len(items)
    if dof < 1:
        raise ValueError("Need at least one item with two or more price changes.")
    noise = (residual ** 2).sum() / dof

    items["raw_var"] = noise / items["xx"]
    return items


@dataclass
class HierarchicalElasticity:
    """Item elasticities shrunk to their department, then to the overall mean."""

    overall_mean: float
    overall_var: float
    tau2_dept: float
    tau2_item: float
    departments: pd.DataFrame  # index dept_id: mean, var
    items: pd.DataFrame        # index item_id: mean, var, changes

    @classmethod
    def fit(cls, events):
        items = _item_estimates(events)

        # Spread of items around their own department, pooled over departments.
        numerator = denominator = 0.0
        for _, g in items.groupby("dept_id"):
            if len(g) < 2:
                continue
            w = 1 / g["raw_var"]
            centre = (w * g["raw"]).sum() / w.sum()
            numerator += (w * (g["raw"] - centre) ** 2).sum() - (len(g) - 1)
            denominator += w.sum() - (w ** 2).sum() / w.sum()
        tau2_item = max(0.0, numerator / denominator) if denominator else 0.0

        raw_dept = []
        for dept, g in items.groupby("dept_id"):
            w = 1 / (g["raw_var"] + tau2_item)
            raw_dept.append((dept, (w * g["raw"]).sum() / w.sum(), 1 / w.sum()))
        raw_dept = pd.DataFrame(raw_dept, columns=["dept_id", "raw", "raw_var"])

        overall_mean, overall_var, tau2_dept = _random_effects(
            raw_dept["raw"], raw_dept["raw_var"]
        )
        prior = tau2_dept + overall_var

        departments = {
            r.dept_id: _shrink(r.raw, r.raw_var, overall_mean, prior)
            for r in raw_dept.itertuples()
        }
        item_rows = {}
        for r in items.itertuples():
            dept_mean, dept_var = departments[r.dept_id]
            mean, var = _shrink(
                r.raw, r.raw_var, dept_mean, tau2_item + dept_var
            )
            item_rows[r.item_id] = (mean, var, r.changes)

        return cls(
            overall_mean=float(overall_mean),
            overall_var=float(overall_var),
            tau2_dept=float(tau2_dept),
            tau2_item=float(tau2_item),
            departments=pd.DataFrame.from_dict(
                departments, orient="index", columns=["mean", "var"]
            ),
            items=pd.DataFrame.from_dict(
                item_rows, orient="index", columns=["mean", "var", "changes"]
            ),
        )

    def predict(self, item_id, dept_id):
        """(elasticity, standard error, evidence level, price changes used)."""
        if item_id in self.items.index:
            row = self.items.loc[item_id]
            return row["mean"], np.sqrt(row["var"]), "item", int(row["changes"])
        if dept_id in self.departments.index:
            row = self.departments.loc[dept_id]
            se = np.sqrt(row["var"] + self.tau2_item)
            return row["mean"], se, "department", 0
        se = np.sqrt(self.overall_var + self.tau2_dept + self.tau2_item)
        return self.overall_mean, se, "overall", 0
