import math
import unittest

import numpy as np

from her_modules.her_curriculum import her_sampler
from rl_modules.adaptive_lr_manager import AdaptiveLearningRateManager


def zero_reward(achieved_goal, desired_goal, _info):
    return np.zeros(np.asarray(achieved_goal).shape[0], dtype=np.float64)


class RecursiveLambdaScheduleTest(unittest.TestCase):
    lambda_start = 0.1
    lambda_max = 5.0
    target_epochs = 150

    def make_sampler(self, cycles_per_epoch=50):
        return her_sampler(
            replay_strategy="future",
            replay_k=4,
            reward_func=zero_reward,
            lambda_starter_quality=self.lambda_start,
            lambda_max=self.lambda_max,
            cycles_per_epoch=cycles_per_epoch,
            target_epochs=self.target_epochs,
        )

    @staticmethod
    def advance(sampler, count):
        for _ in range(count):
            sampler.advance_lambda_one_cycle()

    def test_eta_base_is_calibrated_by_reference_horizon(self):
        sampler = self.make_sampler()
        expected = math.log(self.lambda_max / self.lambda_start) / self.target_epochs

        self.assertAlmostEqual(sampler.eta_base, expected, delta=1e-15)
        self.assertAlmostEqual(sampler.adaptive_lr_manager.base_eta, expected, delta=1e-15)
        self.assertAlmostEqual(sampler.current_eta, expected, delta=1e-15)

    def test_one_epoch_growth_is_invariant_to_cycle_count(self):
        expected = self.lambda_start * math.exp(
            math.log(self.lambda_max / self.lambda_start) / self.target_epochs
        )

        for cycles in (1, 7, 50, 128):
            with self.subTest(cycles=cycles):
                sampler = self.make_sampler(cycles_per_epoch=cycles)
                self.advance(sampler, cycles)
                self.assertAlmostEqual(sampler.lambda_quality, expected, delta=1e-13)

    def test_base_rate_reaches_cap_at_reference_epoch(self):
        sampler = self.make_sampler(cycles_per_epoch=50)

        self.advance(sampler, 149 * 50)
        expected = self.lambda_start * math.exp(149 * sampler.eta_base)
        self.assertAlmostEqual(sampler.lambda_quality, expected, delta=1e-11)
        self.assertLess(sampler.lambda_quality, self.lambda_max)

        self.advance(sampler, 50)
        self.assertAlmostEqual(sampler.lambda_quality, self.lambda_max, delta=1e-11)

    def test_cap_is_sticky(self):
        sampler = self.make_sampler(cycles_per_epoch=50)
        self.advance(sampler, 200 * 50)
        self.assertEqual(sampler.lambda_quality, self.lambda_max)

        self.advance(sampler, 1000)
        self.assertEqual(sampler.lambda_quality, self.lambda_max)

    def test_rate_change_preserves_accumulated_progress(self):
        sampler = self.make_sampler(cycles_per_epoch=50)
        base_eta = sampler.eta_base

        self.advance(sampler, 50)
        lambda_after_first_epoch = sampler.lambda_quality
        sampler.adaptive_lr_manager.success_rate_history.extend([0.2, 0.4, 0.6, 0.8])
        next_eta = sampler.update_eta(1.0)

        # Updating eta changes only future growth; it cannot reinterpret the past.
        self.assertEqual(sampler.lambda_quality, lambda_after_first_epoch)

        self.advance(sampler, 50)
        expected = self.lambda_start * math.exp(base_eta + next_eta)
        self.assertAlmostEqual(sampler.lambda_quality, expected, delta=1e-12)

    def test_eta_downshift_does_not_decrease_lambda(self):
        sampler = self.make_sampler(cycles_per_epoch=50)
        sampler.adaptive_lr_manager.success_rate_history.extend([0.2, 0.4, 0.6, 0.8])
        sampler.update_eta(1.0)
        self.advance(sampler, 50)
        before_downshift = sampler.lambda_quality

        sampler.update_eta(0.0)
        self.assertEqual(sampler.lambda_quality, before_downshift)
        self.advance(sampler, 50)
        self.assertGreater(sampler.lambda_quality, before_downshift)

    def test_dynamic_lambda_is_read_only(self):
        sampler = self.make_sampler()
        before = sampler.lambda_quality

        self.assertEqual(sampler.dynamic_lambda(0), before)
        self.assertEqual(sampler.dynamic_lambda(10**9), before)
        self.assertEqual(sampler.lambda_quality, before)
        self.assertEqual(len(sampler.adaptive_lr_manager.success_rate_history), 0)

        with self.assertRaisesRegex(ValueError, "update_eta"):
            sampler.dynamic_lambda(success_rate=1.0)


class AdaptiveEtaPhaseTest(unittest.TestCase):
    eta_base = math.log(5.0 / 0.1) / 150.0

    def make_manager(self):
        manager = AdaptiveLearningRateManager(
            base_eta=self.eta_base,
            smoothing_factor=0.7,
        )
        manager.success_rate_history.extend([0.2, 0.4, 0.6, 0.8])
        return manager

    def test_low_middle_and_high_phase_ema_rates(self):
        cases = (
            (0.0, 0.85 * self.eta_base),
            (0.5, 1.00 * self.eta_base),
            (1.0, 1.30 * self.eta_base),
        )

        for success_rate, expected_eta in cases:
            with self.subTest(success_rate=success_rate):
                actual_eta = self.make_manager().update_growth_rate(success_rate)
                self.assertAlmostEqual(actual_eta, expected_eta, delta=1e-15)

    def test_cold_start_smooths_toward_half_base_rate(self):
        manager = AdaptiveLearningRateManager(
            base_eta=self.eta_base,
            smoothing_factor=0.7,
        )
        actual_eta = manager.update_growth_rate(0.0)

        self.assertAlmostEqual(actual_eta, 0.85 * self.eta_base, delta=1e-15)
        self.assertIsNone(manager.latest_low_threshold)
        self.assertIsNone(manager.latest_high_threshold)


if __name__ == "__main__":
    unittest.main()
