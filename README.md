# Shelfwise

Replenishment planning for grocery stores. Forecasts demand as quantiles, corrects for days when the shelf was empty, and decides the order quantities under a truck limit.

[![ci](https://github.com/BaselAlbadish/shelfwise-planner/actions/workflows/ci.yml/badge.svg)](https://github.com/BaselAlbadish/shelfwise-planner/actions/workflows/ci.yml)

![Profit by policy](docs/assets/profit.png)

In a simulation of five chains it earned 12% more than a tuned rule of thumb (9% to 14% depending on the chain) and 5.8% more than a tuned safety-stock formula. [Interactive demo](https://baselbadich.com/demos/shelfwise-planner/index.html).

## Method

![Architecture](docs/assets/architecture.svg)

1. **Censored demand.** When a shelf runs empty, sales are only a lower bound for demand. The expected demand is estimated from a negative binomial model and the forecast is refitted on the completed history (EM).
2. **Quantile forecast.** Nine gradient boosting models from 5% to 99%, with a conformal correction on recent weeks.
3. **Order quantity.** Newsvendor: margin if a unit sells against holding cost and waste if it does not.
4. **Truck limit.** If the orders do not fit, space gets a price per litre that is raised until they do. The result is checked against an LP solver in the tests.

Planning 600 order lines takes 22 ms.

## Results

12 stores and 50 items per chain, two years of history, 117 days of simulation. All policies were tuned on the nine weeks before the test period.

| Policy | Profit | % of perfect forecast | Demand served | Fresh waste |
|---|--:|--:|--:|--:|
| Rule of thumb | €703,472 | 84.0% | 84.7% | 3.5% |
| Safety stock | €741,597 | 88.6% | 90.1% | 4.1% |
| Shelfwise, sales used as demand | €760,639 | 90.8% | 89.3% | 1.7% |
| Shelfwise, empty-shelf days dropped | €760,445 | 90.8% | 89.9% | 2.2% |
| **Shelfwise** | €784,813 | 93.7% | 93.0% | 2.5% |
| Perfect forecast | €837,269 | 100.0% | 95.7% | 0.4% |

**Empty shelves.** On those days stores sold 5.5 units on average. The estimate is 12.1 and the true demand was 12.9. Dropping these days instead does not help, because they are often the ones with the highest demand.

![Demand on days with an empty shelf](docs/assets/hidden-demand.png)

**Truck space.** Pricing the space adds 1.3% profit with the normal truck and 24% with a truck that is 40% smaller.

![Extra profit from pricing truck space](docs/assets/truck.png)

**Calibration.** The 90% quantile covers 87% of cases, so high quantiles are slightly too low. The conformal step did not fix this.

![Forecast calibration](docs/assets/coverage.png)

## Running it

```bash
git clone https://github.com/BaselAlbadish/shelfwise-planner
cd shelfwise-planner
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest
python -m shelfwise bench      # about 2 minutes on 10 threads
python -m shelfwise figures
```

Simulation and stock handling are in `world.py` and `simulate.py`, the forecast in `forecast.py` and the planner in `plan.py`.

## Known limitations

- Demand is simulated with seasons, holidays and promotions, but without weather, competitors or substitution between products.
- Promotions are assumed to be funded by suppliers. Holding cost and the 5-day shelf life are assumptions in `world.py`.
- Each order is planned separately, without looking ahead to later deliveries.

## License

MIT
