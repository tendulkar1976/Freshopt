import unittest

from freshopt import (
    DemandObservation,
    calculate_order_quantity,
    fit_poisson_demand,
)


class DemandForecastTests(unittest.TestCase):
    def test_censored_sales_raise_estimated_demand_above_sales_average(self):
        observations = [
            DemandObservation(2, 10),
            DemandObservation(3, 10),
            *[DemandObservation(5, 5) for _ in range(8)],
        ]

        estimate = fit_poisson_demand(observations)

        self.assertGreater(estimate, sum(item.sales for item in observations) / len(observations))
        self.assertGreater(estimate, 5)

    def test_uncensored_only_data_uses_poisson_sample_mean(self):
        self.assertEqual(
            fit_poisson_demand(
                [DemandObservation(1, 4), DemandObservation(3, 4)]
            ),
            2,
        )

    def test_censored_only_data_is_not_identifiable(self):
        with self.assertRaisesRegex(ValueError, "not identifiable"):
            fit_poisson_demand([DemandObservation(4, 4)])

    def test_observation_rejects_sales_above_availability(self):
        with self.assertRaises(ValueError):
            DemandObservation(3, 2)


class ReplenishmentTests(unittest.TestCase):
    def test_underage_cost_increases_the_newsvendor_target(self):
        lower_target = calculate_order_quantity(2, 0, 1, 10, 0, 1, 3)
        higher_target = calculate_order_quantity(2, 0, 1, 10, 0, 1, 1)

        self.assertEqual(lower_target, 1)
        self.assertEqual(higher_target, 2)

    def test_shelf_life_caps_the_forecast_horizon(self):
        quantity = calculate_order_quantity(2, 3, 4, 1, 0, 1, 1)

        self.assertEqual(quantity, 2)

    def test_existing_inventory_reduces_order_to_zero(self):
        quantity = calculate_order_quantity(2, 0, 1, 10, 5, 1, 1)

        self.assertEqual(quantity, 0)

    def test_costs_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "costs must be positive"):
            calculate_order_quantity(2, 0, 1, 10, 0, 0, 1)

    def test_large_finite_costs_keep_a_valid_critical_ratio(self):
        quantity = calculate_order_quantity(1, 0, 1, 10, 0, 1e308, 1e308)

        self.assertEqual(quantity, 1)

    def test_non_finite_forecast_mean_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "forecast demand must be finite"):
            calculate_order_quantity(1e308, 0, 10, 10, 0, 1, 1)


if __name__ == "__main__":
    unittest.main()
