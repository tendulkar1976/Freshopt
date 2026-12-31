from dataclasses import dataclass
from math import exp, isfinite, lgamma, log, log1p
from typing import Iterable


@dataclass(frozen=True)
class DemandObservation:
    """Sales and inventory available during one demand period."""

    sales: int
    available: int

    def __post_init__(self) -> None:
        for name, value in (("sales", self.sales), ("available", self.available)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.sales > self.available:
            raise ValueError("sales cannot exceed available inventory")


def _logaddexp(left: float, right: float) -> float:
    high, low = max(left, right), min(left, right)
    return high + log1p(exp(low - high))


def _log_poisson_pmf(rate: float, count: int) -> float:
    return count * log(rate) - rate - lgamma(count + 1)


def _log_poisson_survival(rate: float, minimum: int) -> float:
    """Return log(P(Poisson(rate) >= minimum)) without subtracting from 1."""
    log_probability = _log_poisson_pmf(rate, minimum)
    log_total = log_probability
    count = minimum

    while True:
        count += 1
        log_probability += log(rate) - log(count)
        log_total = _logaddexp(log_total, log_probability)
        if count > rate and log_probability - log_total < -36:
            return log_total


def fit_poisson_demand(observations: Iterable[DemandObservation]) -> float:
    """Estimate mean demand per period from exact and inventory-censored sales.

    An observation is censored when sales equal the available inventory. The
    estimate is the maximum-likelihood Poisson rate, rather than the average
    observed sales, which would treat stockouts as low demand.
    """
    records = tuple(observations)
    if not records:
        raise ValueError("at least one demand observation is required")

    exact = [record.sales for record in records if record.sales < record.available]
    censored = [record.available for record in records if record.sales == record.available]
    if not exact:
        raise ValueError("demand rate is not identifiable without an uncensored observation")

    if not censored:
        return sum(exact) / len(exact)

    def score(rate: float) -> float:
        result = sum(value / rate - 1 for value in exact)
        for minimum in censored:
            if minimum == 0:
                continue
            log_ratio = _log_poisson_pmf(rate, minimum - 1) - _log_poisson_survival(
                rate, minimum
            )
            result += exp(log_ratio) if log_ratio < 709 else float("inf")
        return result

    low = 1e-12
    if score(low) <= 0:
        return 0.0
    high = max(1.0, sum(exact) / len(exact), max(censored))
    while score(high) > 0:
        high *= 2
        if not isfinite(high):
            raise ValueError("could not find a finite demand-rate estimate")

    for _ in range(100):
        middle = (low + high) / 2
        if score(middle) > 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2
