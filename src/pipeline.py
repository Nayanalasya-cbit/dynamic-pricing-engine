"""Run the whole project from the raw M5 files.

    python -m src.pipeline                    everything
    python -m src.pipeline --from response    this stage and all later ones
"""

import argparse
import json
import time

from src import config
from src.data.prepare_m5 import prepare_m5
from src.features.build_features import build_features
from src.models.baseline_demand import train_baseline
from src.models.lightgbm_demand import train_lightgbm
from src.models.quantile_demand import train_quantile_models
from src.optimizer.run import optimize_prices
from src.response.fit import fit_price_response
from src.simulation.run import simulate

STAGES = {
    "prepare": prepare_m5,
    "features": build_features,
    "baseline": train_baseline,
    "models": train_lightgbm,
    "quantiles": train_quantile_models,
    "response": fit_price_response,
    "optimize": optimize_prices,
    "simulate": simulate,
}

METRICS_PATH = config.REPORTS_DIR / "metrics.json"


def run(start="prepare"):
    config.ensure_dirs()
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}

    names = list(STAGES)
    for name in names[names.index(start):]:
        print(f"\n=== {name} ===")
        began = time.perf_counter()
        metrics[name] = STAGES[name]()
        # Written after every stage, so a later failure keeps earlier results.
        METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"[{name} finished in {time.perf_counter() - began:.0f}s]")

    print(f"\nMetrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="start", choices=STAGES, default="prepare")
    run(parser.parse_args().start)
