"""Compare pricing policies over a simulated year, in worlds of known truth.

    python -m src.simulation.run
"""

from dataclasses import replace

import numpy as np
import pandas as pd

from src import config, dataio
from src.optimizer.inputs import build_inputs
from src.optimizer.rules import PricingRules
from src.response.estimate import pooled_elasticity
from src.response.events import build_weekly_panel, extract_events
from src.simulation import policies
from src.simulation.market import WORLDS, draw_elasticities, yearly_results

# max_drift was chosen with seed 999: the loosest limit tried (5, 10, 15, 20,
# 30%, none) that did not lose money on average in any world. The results are
# reported on this different seed.
SEED = 2026
COST_DRAWS = 5
MARKETS_PER_COST = 200
COST_RANGE = (0.50, 0.85)  # invented: M5 has no costs

SIMULATION_PATH = config.REPORTS_DIR / "simulation.csv"

HOLD, BEST = "Hold every price", "Best possible"
ENGINE, OLD_ENGINE = "Engine", "Engine before drift fixes"


def compare(world, paths, best_path, cost, elasticity, sales, eligible):
    """Totals per market for each policy, as a change from holding prices."""
    results = {
        name: yearly_results(world, path, cost, elasticity, sales)
        for name, path in {**paths, BEST: best_path}.items()
    }
    base = [x.sum(axis=1) for x in results[HOLD]]
    base_eligible = results[HOLD][0][:, eligible].sum(axis=1)
    rows = []
    for name, (profit, revenue, volume) in results.items():
        rows.append(pd.DataFrame({
            "world": world.name,
            "policy": name,
            "profit": profit.sum(axis=1) / base[0] - 1,
            "revenue": revenue.sum(axis=1) / base[1] - 1,
            "sales_volume": volume.sum(axis=1) / base[2] - 1,
            "profit_eligible": (
                profit[:, eligible].sum(axis=1) / base_eligible - 1
            ),
        }))
    return pd.concat(rows, ignore_index=True)


def summarize(markets):
    g = markets.groupby(["world", "policy"], sort=False)
    out = g[["profit", "revenue", "sales_volume", "profit_eligible"]].mean()
    out["profit_low"] = g["profit"].quantile(0.05)
    out["profit_high"] = g["profit"].quantile(0.95)
    out["beats_hold"] = g["profit"].apply(lambda s: (s > 1e-12).mean())
    best = out.xs(BEST, level="policy")
    worlds = out.index.get_level_values("world")
    out["captured"] = out["profit"] / best["profit"].reindex(worlds).to_numpy()
    out["captured_eligible"] = (
        out["profit_eligible"]
        / best["profit_eligible"].reindex(worlds).to_numpy()
    )
    return out.drop(columns="profit_eligible").reset_index()


def simulate(rules=PricingRules(), seed=SEED):
    config.ensure_dirs()
    rng = np.random.default_rng(seed)

    table, shocks, _ = build_inputs()
    table = table[
        (table["zero_days"] < rules.max_zero_days) & (table["baseline_units"] > 0)
    ]
    n = len(table)
    price = table["current_price"].to_numpy()
    sales = table["baseline_units"].to_numpy() * price
    eligible = (table["price_changes"] >= rules.min_price_changes).to_numpy()

    pooled = pooled_elasticity(
        extract_events(build_weekly_panel(dataio.load_features()))
    )
    common_error = (pooled["ci_high"] - pooled["ci_low"]) / (2 * 1.96)

    print(f"Simulating {COST_DRAWS * MARKETS_PER_COST} markets, {n} products, "
          f"{len(WORLDS)} worlds...")

    no_drift_limit = replace(rules, max_drift=1e6)

    def engine_paths(costs):
        t = table.assign(unit_cost=costs)
        return {
            ENGINE: policies.engine(t, shocks, rules),
            OLD_ENGINE: policies.engine(
                t, shocks, no_drift_limit, reference_follows_price=True
            ),
        }

    assumed_paths = engine_paths(np.nan)
    markets = []
    for _ in range(COST_DRAWS):
        cost = rng.uniform(*COST_RANGE, n)
        elasticity = draw_elasticities(
            table["elasticity"].to_numpy(), table["std_error"].to_numpy(),
            common_error, MARKETS_PER_COST, rng,
        )
        known_paths = engine_paths(cost * price)
        fixed = {
            HOLD: policies.hold(n),
            "Cost-plus 30% margin": policies.cost_plus(cost),
            "Original optimizer (+20%)": policies.original_optimizer(n),
        }
        for world in WORLDS:
            paths = {**fixed, **(known_paths if world.costs_known else assumed_paths)}
            best = policies.oracle(world, table, cost, elasticity, rules)
            markets.append(
                compare(world, paths, best, cost, elasticity, sales, eligible)
            )

    summary = summarize(pd.concat(markets, ignore_index=True))
    summary.round(4).to_csv(SIMULATION_PATH, index=False)

    for metric in ("profit", "sales_volume"):
        print(f"\n{metric} compared with holding prices:")
        print(
            summary.pivot(index="world", columns="policy", values=metric)
            .loc[[w.name for w in WORLDS], summary["policy"].unique()]
            .map("{:+.1%}".format).to_string()
        )
    e = summary[summary["policy"] == ENGINE]
    print("\nEngine in detail:")
    print(e[["world", "profit", "profit_low", "profit_high", "beats_hold",
             "captured", "captured_eligible"]].round(3).to_string(index=False))

    return {
        "markets": COST_DRAWS * MARKETS_PER_COST,
        "products": n,
        "eligible_products": int(eligible.sum()),
        "engine": e.set_index("world").drop(columns="policy").to_dict("index"),
    }


if __name__ == "__main__":
    simulate()
