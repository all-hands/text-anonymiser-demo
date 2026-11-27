# WARNING: The DP guarantee covers only the per-theme comment counts published
# next to each theme summary. Theme summaries, subtheme names and
# recommendations are written by an LLM that read every comment, and carry no
# differential-privacy guarantee. Do not describe the aggregate output as
# "differentially private": only the counts are.
# WARNING: The sensitivity-1 assumption needs each comment to come from a
# different contributor. If one person wrote several comments, removing them
# together changes the counts by more than 1, and the stated guarantee
# overstates the protection.

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from diffprivlib.accountant import BudgetAccountant


@dataclass
class DPConfig:
    epsilon: float = 1.0
    delta: float = 0.0
    mechanism: str = "laplace"
    sensitivity: float = 1.0
    min_group_size: int = 3
    seed: int | None = None

    _VALID_MECHANISMS = frozenset({"laplace", "gaussian"})

    def __post_init__(self) -> None:
        if self.mechanism not in self._VALID_MECHANISMS:
            raise ValueError(
                f"mechanism must be one of {sorted(self._VALID_MECHANISMS)}, "
                f"got {self.mechanism!r}"
            )
        if self.epsilon <= 0:
            raise ValueError(f"epsilon must be > 0, got {self.epsilon}")
        if self.sensitivity <= 0:
            raise ValueError(f"sensitivity must be > 0, got {self.sensitivity}")
        if self.delta < 0:
            raise ValueError(f"delta must be >= 0, got {self.delta}")
        if self.mechanism == "gaussian" and self.delta == 0:
            raise ValueError("Gaussian mechanism requires delta > 0")
        if self.min_group_size < 0:
            raise ValueError(f"min_group_size must be >= 0, got {self.min_group_size}")

        import numpy as np
        # WARNING: Shared across every mechanism built from this config, so that
        # successive draws advance one stream. With a fixed seed, a new
        # RandomState(seed) per mechanism would replay the same draws, so every
        # release would carry identical noise.
        object.__setattr__(self, "_rng", np.random.RandomState(self.seed))

    def _count_mechanism(self):
        from diffprivlib.mechanisms import Geometric

        if self.sensitivity != int(self.sensitivity):
            raise ValueError(
                "count sensitivity must be integer-valued for the Geometric "
                f"mechanism, got {self.sensitivity}"
            )
        return Geometric(
            epsilon=self.epsilon,
            sensitivity=int(self.sensitivity),
            random_state=self._rng,
        )

    def _float_mechanism(self, sensitivity: float):
        from diffprivlib.mechanisms import GaussianAnalytic, LaplaceTruncated

        if self.mechanism == "laplace":
            return LaplaceTruncated(
                epsilon=self.epsilon,
                sensitivity=sensitivity,
                lower=0.0,
                upper=1.0,
                random_state=self._rng,
            )
        return GaussianAnalytic(
            epsilon=self.epsilon,
            delta=self.delta,
            sensitivity=sensitivity,
            random_state=self._rng,
        )

    def add_noise_to_count(
        self, true_count: int, accountant: BudgetAccountant | None = None
    ) -> int:
        if accountant is not None:
            accountant.spend(self.epsilon, 0.0)
        noisy = self._count_mechanism().randomise(int(true_count))
        return max(0, int(noisy))

    def add_noise_to_fraction(
        self,
        true_fraction: float,
        denominator: int,
        accountant: BudgetAccountant | None = None,
    ) -> float:
        if denominator < 1:
            raise ValueError(
                f"denominator must be >= 1 (number of items), got {denominator}"
            )
        frac_sensitivity = self.sensitivity / denominator
        value = min(1.0, max(0.0, float(true_fraction)))
        if accountant is not None:
            accountant.spend(
                self.epsilon, self.delta if self.mechanism == "gaussian" else 0.0
            )
        noisy = self._float_mechanism(frac_sensitivity).randomise(value)
        return min(1.0, max(0.0, float(noisy)))

    def should_suppress(self, noised_count: int) -> bool:
        # WARNING: Pass the noised count, never the true count. The decision is then
        # post-processing of the DP release; a decision made on the true count would
        # leak whether that count met the threshold.
        return noised_count < self.min_group_size

    def make_accountant(self, n_counts: int) -> BudgetAccountant:
        from diffprivlib.accountant import BudgetAccountant

        if n_counts < 1:
            raise ValueError(f"n_counts must be >= 1, got {n_counts}")
        return BudgetAccountant(
            epsilon=self.epsilon * n_counts,
            delta=self.delta * n_counts,
        )
