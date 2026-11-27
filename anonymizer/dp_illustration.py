from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DP_SAMPLE_SEED = 42

EPSILON_MIN = 0.05
EPSILON_MAX = 10.0


@dataclass(frozen=True)
class NoiseScales:
    sensitivity: float
    epsilon: float
    delta: float
    laplace_scale: float
    gaussian_sigma: float


def noise_scales(sensitivity: float, epsilon: float, delta: float) -> NoiseScales:
    laplace_scale = sensitivity / epsilon
    gaussian_sigma = (sensitivity / epsilon) * math.sqrt(
        2 * math.log(1.25 / max(delta, 1e-10))
    )
    return NoiseScales(
        sensitivity=sensitivity,
        epsilon=epsilon,
        delta=delta,
        laplace_scale=laplace_scale,
        gaussian_sigma=gaussian_sigma,
    )


@dataclass(frozen=True)
class NoiseDraws:
    laplace: np.ndarray
    gaussian: np.ndarray
    laplace_count: np.ndarray
    gaussian_count: np.ndarray


def draw_noise(
    scales: NoiseScales,
    num_samples: int,
    count_draws: int,
    seed: int = DP_SAMPLE_SEED,
) -> NoiseDraws:
    rng = np.random.default_rng(seed)
    laplace = rng.laplace(0, scales.laplace_scale, num_samples)
    gaussian = rng.normal(0, scales.gaussian_sigma, num_samples)
    laplace_count = rng.laplace(0, scales.laplace_scale, count_draws)
    gaussian_count = rng.normal(0, scales.gaussian_sigma, count_draws)
    return NoiseDraws(laplace, gaussian, laplace_count, gaussian_count)


@dataclass(frozen=True)
class CountSimulation:
    true_count: int
    laplace: np.ndarray
    gaussian: np.ndarray
    laplace_mae: float
    gaussian_mae: float


def simulate_counts(draws: NoiseDraws, true_count: int) -> CountSimulation:
    noisy_lap = true_count + draws.laplace_count
    noisy_gauss = true_count + draws.gaussian_count
    return CountSimulation(
        true_count=true_count,
        laplace=noisy_lap,
        gaussian=noisy_gauss,
        laplace_mae=float(np.mean(np.abs(noisy_lap - true_count))),
        gaussian_mae=float(np.mean(np.abs(noisy_gauss - true_count))),
    )


@dataclass(frozen=True)
class UtilityCurves:
    epsilons: np.ndarray
    laplace_std: np.ndarray
    gaussian_std: np.ndarray
    laplace_utility: np.ndarray
    gaussian_utility: np.ndarray
    privacy_score: np.ndarray

    @property
    def balance_epsilon(self) -> float:
        idx = int(np.argmin(np.abs(self.privacy_score - self.laplace_utility)))
        return float(self.epsilons[idx])


def utility_curves(
    sensitivity: float, delta: float, epsilons: np.ndarray
) -> UtilityCurves:
    laplace_std = sensitivity / epsilons
    gaussian_std = (sensitivity / epsilons) * np.sqrt(
        2 * np.log(1.25 / max(delta, 1e-10))
    )
    return UtilityCurves(
        epsilons=epsilons,
        laplace_std=laplace_std,
        gaussian_std=gaussian_std,
        laplace_utility=1 - laplace_std / laplace_std.max(),
        gaussian_utility=1 - gaussian_std / gaussian_std.max(),
        privacy_score=1 - epsilons / epsilons.max(),
    )
