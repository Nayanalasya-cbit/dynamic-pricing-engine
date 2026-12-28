# Dynamic Pricing Engine

Forecasts retail demand and estimates how it responds to price, using Walmart
sales data from the M5 competition (500 item-store series, 2011-2016).

> **Status:** forecasting, price response and constrained price recommendations
> work end to end. Profit figures rest on an **assumed** unit cost, because M5 has
> no cost data. Nothing here has been tested on a real store.

## The problem this project ran into

The first optimizer recommended the maximum allowed price for 99.6% of products.
The demand model forecasts well, but it had learned almost no price effect:
yesterday's sales already reflect yesterday's price, so the lag features hide it.

Price response is now estimated separately, from what happened when prices
actually changed:

    demand(new price) = forecast at current price x (new price / current price) ^ elasticity

## Results

**Forecast**, one day ahead, tested on 2015-05-05 to 2016-04-24:

| Model | MAE | RMSE |
|---|---|---|
| 7-day average | 5.91 | 10.32 |
| Linear regression | 5.74 | 9.77 |
| LightGBM | **5.36** | **9.18** |

**Price elasticity:**

| Estimate | Elasticity | 95% CI |
|---|---|---|
| Before/after 326 price changes, against unchanged products | **-1.73** | -2.13 to -1.33 |
| Same item and week, across stores | -1.51 | -2.06 to -0.97 |
| Placebo: four weeks before the change, should be about 0 | -0.07 | -0.24 to +0.10 |

**Predicting sales after price changes the model has not seen**, as the
reduction in RMSE compared with assuming price has no effect:

| Test | Price-response model | LightGBM alone |
|---|---|---|
| Later price changes (30 changes, 16 items) | **16%** | 0.3% |
| Items never seen in fitting (326 changes, 78 items) | **21%** | not tested |

**Recommendations** for the week after the data ends, 500 products:

| | Original optimizer | Current optimizer |
|---|---|---|
| Products sent to the maximum price change | 100% (limit 20%) | 0.2% (limit 10%) |
| Products whose demand falls when price rises 10% | 22% | 100% |
| Products held, with a stated reason | none | 48% |

The current model guarantees that demand falls when price rises, so that row is
a safeguard rather than a finding. The original optimizer scored 99.6% at the cap
on the project's first product selection, and 100% on the current one.

**The assumed cost decides the answer.** Same products, different cost:

| Unit cost / price | Raise | Hold | Lower |
|---|---|---|---|
| 40% | 6% | 87% | 7% |
| 50% | 11% | 88% | 2% |
| 60% | 45% | 55% | 0% |
| 70% (default) | 52% | 48% | 0% |
| 80% | 52% | 48% | 0% |

All numbers are written to `reports/metrics.json` by the pipeline.

## Run it

Needs Python 3.10 or newer (exact pins in `requirements.txt` need a recent
version; results were produced on 3.13).

    python -m venv venv
    venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
    pip install -e ".[dev]"

### Get the data

Download the [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
files from Kaggle and place these three in `data/raw/m5/`:
`sales_train_validation.csv`, `calendar.csv`, `sell_prices.csv`.

### Commands

    python -m src.pipeline                    # everything, from the raw files
    python -m src.pipeline --from response    # only the price-response stage
    python -m src.pipeline --from optimize    # only the recommendations
    python -m src.response.demand             # demand curve for one product
    python -m src.optimizer.recommend --product FOODS_3_090_CA_3_validation
    python -m src.optimizer.recommend --costs costs.csv    # columns: id,unit_cost
    python -m src.optimizer.health            # check the saved recommendations
    pytest

Run scripts as modules from the project root (`python -m src.models.lightgbm_demand`),
not by file path.

## Layout

| Path | Purpose |
|---|---|
| `src/config.py` | Paths, features, split dates and model settings |
| `src/split.py`, `src/dataio.py` | Shared time splits; cached data and model loading |
| `src/data`, `src/features` | Raw files to leak-safe feature table |
| `src/models` | Baselines, LightGBM and quantile models |
| `src/response/events.py` | Finds clean price changes and matching controls |
| `src/response/estimate.py` | Elasticity per item, shrunk towards its department |
| `src/response/validate.py` | Time holdout, new-item and placebo tests |
| `src/response/demand.py` | Demand at a new price, with an uncertainty band |
| `src/elasticity` | Earlier regressions, kept as diagnostics |
| `src/optimizer/rules.py` | Business rules and price limits, all in one place |
| `src/optimizer/recommend.py` | Simulates profit at each allowed price and explains the choice |
| `src/optimizer/health.py` | Fails when recommendations look like a broken model |
| `src/uncertainty` | Interval calibration (to be rebuilt) |

## How price response is estimated

1. **Find clean price changes:** four weeks at one price, then four at another,
   with sales on at least six days of every week.
2. **Remove shared trends:** subtract the sales change of unchanged products in
   the same department over the same weeks.
3. **Share evidence:** most items have few price changes, so noisy estimates are
   pulled towards their department and then the overall average.
4. **Keep uncertainty:** items without their own evidence get wider error bars.

## How a price is chosen

1. **Hold first:** no change if the product may be out of stock, changed price in
   the last four weeks, or has no price changes of its own to learn from.
2. **Limit the range:** at most 10% per change, 5% outside past prices, 10% of
   expected units lost, and a 10% minimum margin.
3. **Simulate:** 2,000 weeks per price, using uncertainty in the elasticity and
   the product's own past forecast errors.
4. **Score:** half average profit, half the average of the worst 10% of weeks.
5. **Change only if it is worth it:** at least 1% better, with an 80% chance of
   beating the current price.

## Known limitations

- Limits apply per change. Repeated small rises could still drift upwards, since
  each new price becomes part of the history. This needs testing in a simulator.
- Products are priced one at a time. Shoppers switching between similar products,
  and competitors' reactions, are ignored.
- The weekly baseline is a 28-day average (typical error 26% of units).

- LightGBM needs yesterday's sales, so the optimizer cannot use it for next week.
- M5 does not say why prices changed. Promotions announced with a price cut
  would make the elasticity look larger than price alone.
- Clean price changes come from products that sell almost every day, so slow
  sellers rely on department averages.
- The later-changes test has only 30 price changes.
- Conformal calibration currently has no effect, because zero-sales days fix the
  correction at zero.
- M5 has no cost data. Any profit figure rests on an assumed cost.
