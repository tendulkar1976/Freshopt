from math import exp, isfinite, log, log1p


def _logaddexp(left: float, right: float) -> float:
    high, low = max(left, right), min(left, right)
    return high + log1p(exp(low - high))


def _poisson_quantile(mean: float, probability: float) -> int:
    if mean == 0:
        return 0

    count = 0
    log_mass = -mean
    log_cumulative = log_mass
    log_probability = log(probability)
    while log_cumulative < log_probability:
        count += 1
        log_mass += log(mean) - log(count)
        log_cumulative = _logaddexp(log_cumulative, log_mass)
    return count


def calculate_order_quantity(
    daily_mean: float,
    lead_time_days: float,
    review_period_days: float,
    shelf_life_days: float,
    inventory_position: int,
    underage_cost: float,
    overage_cost: float,
) -> int:
    """Return an integer Newsvendor order quantity for a perishable item.

    The demand horizon is lead time plus review period, capped by shelf life.
    Costs are per-unit lost-sales and excess-stock costs; inventory position
    includes on-hand and on-order stock less backorders.
    """
    for name, value in (
        ("daily_mean", daily_mean),
        ("lead_time_days", lead_time_days),
        ("review_period_days", review_period_days),
        ("shelf_life_days", shelf_life_days),
        ("underage_cost", underage_cost),
        ("overage_cost", overage_cost),
    ):
        if not isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
    if review_period_days == 0 or shelf_life_days == 0:
        raise ValueError("review period and shelf life must be positive")
    if underage_cost == 0 or overage_cost == 0:
        raise ValueError("underage and overage costs must be positive")
    if isinstance(inventory_position, bool) or not isinstance(inventory_position, int):
        raise ValueError("inventory_position must be an integer")

    cost_scale = max(underage_cost, overage_cost)
    scaled_underage = underage_cost / cost_scale
    scaled_overage = overage_cost / cost_scale
    critical_ratio = scaled_underage / (scaled_underage + scaled_overage)
    if not 0 < critical_ratio < 1:
        raise ValueError("cost ratio is outside the representable range")
    horizon = min(lead_time_days + review_period_days, shelf_life_days)
    forecast_mean = daily_mean * horizon
    if not isfinite(forecast_mean):
        raise ValueError("forecast demand must be finite")
    target_stock = _poisson_quantile(forecast_mean, critical_ratio)
    return max(0, target_stock - inventory_position)
