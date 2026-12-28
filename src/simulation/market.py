"""A simulated store where the true price response is known.

M5 cannot say what would have sold at a price that was never charged. Here it
can be calculated, so pricing policies can be compared with each other and with
the best possible decision.
"""

from dataclasses import dataclass

import numpy as np

REVIEWS = 13          # one price review every 4 weeks for a year
WEEKS_PER_REVIEW = 4
MAX_TRUE_ELASTICITY = -0.1


@dataclass(frozen=True)
class World:
    """How the simulated truth differs from what the engine believes."""

    name: str
    # "constant": demand = (p / p0) ^ e, the engine's own assumption.
    # "steepening": demand = exp(e * (p / p0 - 1)). Same response near the
    # starting price p0, but shoppers leave faster the higher the price goes.
    shape: str = "constant"
    sensitivity: float = 1.0        # true elasticity / estimated elasticity
    later_sensitivity: float = 1.0  # extra multiplier from mid-year onwards
    costs_known: bool = True        # False: the engine assumes 70% for all


WORLDS = [
    World("Engine's assumptions hold"),
    World("Shoppers leave faster at high prices", shape="steepening"),
    World("Shoppers 1.5x as price-sensitive", sensitivity=1.5),
    World("Shoppers half as price-sensitive", sensitivity=0.5),
    World("Sensitivity rises 1.5x mid-year", later_sensitivity=1.5),
    World("Costs unknown, 70% assumed", costs_known=False),
    World("All of it wrong", shape="steepening", sensitivity=1.5,
          costs_known=False),
]


def draw_elasticities(mean, std_error, common_error, markets, rng):
    """True elasticities, shape (markets, products).

    Estimates share data, so they can all be wrong in the same direction. That
    shared part does not average out over products and must be kept.
    """
    shared = rng.normal(0, common_error, (markets, 1))
    own_sd = np.sqrt(np.maximum(std_error ** 2 - common_error ** 2, 0))
    own = rng.normal(0, 1, (markets, len(mean))) * own_sd
    return np.minimum(mean + shared + own, MAX_TRUE_ELASTICITY)


def elasticity_at(world, elasticity, review):
    scale = world.sensitivity
    if review >= REVIEWS // 2:
        scale *= world.later_sensitivity
    return elasticity * scale


def true_demand(world, relative_price, elasticity):
    """Demand relative to demand at the starting price."""
    if world.shape == "constant":
        return relative_price ** elasticity
    return np.exp(elasticity * (relative_price - 1))


def yearly_results(world, paths, cost, elasticity, units):
    """Profit, revenue and units for each market and product over the year.

    paths: price / starting price, shape (reviews, [markets,] products)
    cost:  unit cost / starting price
    units: weekly dollars sold at the starting price (units * price)
    """
    profit = revenue = volume = 0.0
    for review in range(REVIEWS):
        price = paths[review]
        sold = WEEKS_PER_REVIEW * units * true_demand(
            world, price, elasticity_at(world, elasticity, review)
        )
        profit = profit + (price - cost) * sold
        revenue = revenue + price * sold
        volume = volume + sold
    return profit, revenue, volume
