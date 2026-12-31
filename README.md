# Freshopt

Freshopt estimates latent demand when sales are limited by available inventory
and uses a cost-sensitive Newsvendor target to recommend reorder quantities
for perishable retail items.

## Demand estimation

`DemandObservation(sales, available)` represents sales and inventory available
for one demand period. Sales below available inventory are treated as exact
demand; sales equal to available inventory are treated as right-censored
(demand was at least that amount). `fit_poisson_demand` estimates the Poisson
mean by maximum likelihood using both types of observations:

```python
from freshopt import DemandObservation, fit_poisson_demand

observations = [
    DemandObservation(sales=3, available=8),
    DemandObservation(sales=5, available=5),  # stockout: demand >= 5
]
daily_mean = fit_poisson_demand(observations)
```

The observations must cover equal-length periods, conventionally one day.
At least one uncensored period is required to identify the rate.

## Reorder quantity

`calculate_order_quantity` returns the number of units to order, targeting the
Poisson demand quantile whose critical ratio is
`underage_cost / (underage_cost + overage_cost)`. The forecast horizon is lead
time plus review period, capped by shelf life. Inventory position is
on-hand plus on-order inventory less backorders.

```python
from freshopt import calculate_order_quantity

units = calculate_order_quantity(
    daily_mean=daily_mean,
    lead_time_days=2,
    review_period_days=1,
    shelf_life_days=4,
    inventory_position=6,
    underage_cost=8,  # lost margin per unit
    overage_cost=2,   # waste cost per unit
)
```

All costs are positive and in the same units. The returned order quantity is
never negative. The model assumes independent Poisson demand and does not
include seasonality, promotions, or inventory aging by lot.

## Tests

Run the unit tests with:

```sh
python -m unittest discover -s tests
```
