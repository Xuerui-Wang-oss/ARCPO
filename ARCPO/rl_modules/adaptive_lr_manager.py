from collections import deque

import numpy as np


class AdaptiveLearningRateManager:
    """Adapt the epoch-level log-growth rate used by the replay schedule."""

    def __init__(self, base_eta=None, smoothing_factor=0.7,
                 base_lambda_lr=None):
        # base_lambda_lr is retained only as an explicit compatibility alias;
        # the quantity is an epoch-level log-growth rate, not an optimizer LR.
        if base_eta is None:
            base_eta = base_lambda_lr
        elif base_lambda_lr is not None:
            raise ValueError("specify only one of base_eta and base_lambda_lr")
        if base_eta is None:
            raise ValueError("base_eta must be provided")
        if not np.isfinite(base_eta) or base_eta < 0.0:
            raise ValueError("base_eta must be finite and non-negative")
        if (not np.isfinite(smoothing_factor)
                or smoothing_factor < 0.0
                or smoothing_factor >= 1.0):
            raise ValueError("smoothing_factor must be within [0, 1)")

        self.base_eta = float(base_eta)
        self.smoothing_factor = float(smoothing_factor)
        self.current_eta = float(base_eta)

        self.warmup = 5          # epoch observations required before calibration
        self.eps_zero = 1e-6     # success <= this means no meaningful success yet
        self.low_percentile = 33
        self.high_percentile = 66
        self.latest_low_threshold = None
        self.latest_high_threshold = None

        self.success_rate_history = deque(maxlen=50)
        self.eta_history = deque(maxlen=50)
        self.lambda_lr_history = self.eta_history

    @property
    def base_lambda_lr(self):
        """Deprecated compatibility alias for base_eta."""
        return self.base_eta

    @property
    def current_lambda_lr(self):
        """Deprecated compatibility alias for current_eta."""
        return self.current_eta

    def update_growth_rate(self, success_rate):
        """Update eta from an epoch's training-rollout success rate."""
        if not np.isfinite(success_rate):
            raise ValueError("success_rate must be finite")

        success_rate = float(success_rate)
        self.success_rate_history.append(success_rate)

        # Cold start: retain a diversity-oriented, slower schedule until the
        # success history is informative enough to define relative thresholds.
        history = list(self.success_rate_history)
        if len(history) < self.warmup or max(history) <= self.eps_zero:
            self.latest_low_threshold = None
            self.latest_high_threshold = None
            return self._smooth_to(0.5 * self.base_eta)

        low = float(np.percentile(history, self.low_percentile))
        high = float(np.percentile(history, self.high_percentile))
        self.latest_low_threshold = low
        self.latest_high_threshold = high

        if success_rate < low:
            target_eta = 0.5 * self.base_eta
        elif success_rate <= high:
            target_eta = self.base_eta
        else:
            target_eta = 2.0 * self.base_eta

        return self._smooth_to(target_eta)

    def update_lambda_learning_rate(self, success_rate):
        """Deprecated compatibility alias for update_growth_rate()."""
        return self.update_growth_rate(success_rate)

    def _smooth_to(self, target_eta):
        self.current_eta = (
            self.smoothing_factor * self.current_eta
            + (1.0 - self.smoothing_factor) * target_eta
        )
        self.eta_history.append(self.current_eta)
        return self.current_eta

    def get_statistics(self):
        statistics = {
            "current_eta": self.current_eta,
            "eta_base": self.base_eta,
            # Deprecated keys retained for older monitoring scripts.
            "current_lambda_lr": self.current_eta,
            "base_lambda_lr": self.base_eta,
            "current_lr": self.current_eta,
            "low_percentile": self.low_percentile,
            "high_percentile": self.high_percentile,
            "latest_low_threshold": self.latest_low_threshold,
            "latest_high_threshold": self.latest_high_threshold,
        }
        if not self.success_rate_history:
            statistics.update({
                "latest_success_rate": None,
                "avg_success_rate": None,
                "success_rate_std": None,
            })
            return statistics

        history = np.asarray(self.success_rate_history, dtype=np.float64)
        statistics.update({
            "latest_success_rate": float(history[-1]),
            "avg_success_rate": float(np.mean(history)),
            "success_rate_std": float(np.std(history)),
        })
        return statistics
