"""Pipeline stage: recommend, stress the cost assumption, check, save."""

from src import config
from src.optimizer import health
from src.optimizer.inputs import baseline_accuracy, build_inputs
from src.optimizer.recommend import (
    RECOMMENDATIONS_PATH,
    cost_sensitivity,
    recommend,
    summarize,
)
from src.optimizer.rules import PricingRules


def optimize_prices(rules=PricingRules()):
    config.ensure_dirs()
    table, shocks, backtest = build_inputs()
    result = recommend(table, shocks, rules)
    result.round(4).to_csv(RECOMMENDATIONS_PATH, index=False)

    metrics = {
        "summary": summarize(result),
        "weekly_baseline": baseline_accuracy(backtest),
    }
    for section in metrics.values():
        for name, value in section.items():
            print(f"{name:28s} {value}")

    sensitivity = cost_sensitivity(table, shocks, rules)
    metrics["cost_sensitivity"] = sensitivity.to_dict("records")
    print("\nShare of products by assumed cost ratio:")
    print(sensitivity.round(3).to_string(index=False))

    legacy = health.legacy_optimizer_check()
    metrics["legacy_optimizer"] = legacy
    print(f"\nOriginal optimizer, same checks: {legacy['share_at_cap']:.1%} at the "
          f"cap, demand falls for {legacy['responsive_share']:.1%}")

    print("\nHealth check:")
    checks = health.check(result, rules)
    healthy = health.report(checks)
    metrics["health"] = {name: bool(ok) for name, (ok, _) in checks.items()}
    if not healthy:
        raise RuntimeError("Health check failed: do not use these prices.")
    return metrics


if __name__ == "__main__":
    optimize_prices()
