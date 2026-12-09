"""Self-contained synthetic cyclic benchmarks for Conditional Neural Clock studies.

Deterministically generates the exact 10-seed (301..310) paired multinomial snapshot
datasets and ground-truth occupation tensors for both:
  - ``primary``: 16-stage phase-type mixture truth (exact matrix exponentials)
  - ``lognormal``: out-of-class moment-matched lognormal-mixture truth (128-bin renewal quadrature)

Reproduces the archived synthetic benchmark data without requiring any external repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from scipy.linalg import block_diag, expm
from scipy.special import ndtr
from scipy.stats import erlang

from diff_renewal.phase_type import erlang_generator

K = 16
HORIZON = 4.5
PERIOD = 0.25
MEANS = np.array([1.8, 2.0, 2.2], dtype=float)
TRAIN_TIMES = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0], dtype=float)
TEST_TIMES = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 4.5], dtype=float)
TRAIN_PROTOCOLS = (
    (0.0, 0.0, 9.0, 10.0),
    (1.0, 0.0, 9.0, 10.0),
    (0.0, 0.75, 9.0, 10.0),
    (0.0, 0.0, 1.0, 2.0),
)
TEST_PROTOCOLS = (
    (0.0, 0.0, 9.0, 10.0),
    (1.0, 0.0, 9.0, 10.0),
    (0.0, 1.5, 9.0, 10.0),
    (0.0, 1.5, 0.5, 1.5),
)
GROUPS = {"fresh": [0, 1, 4, 5], "aged": [2, 6], "pulse": [3, 7]}
SEEDS = tuple(range(301, 311))

# Moment-matched lognormal-mixture constants (mean=1, variance=14/64 for both trait groups)
_LN_BETWEEN = 0.12
_LN_SIGMA2 = float(np.log((1.0 + 14.0 / 64.0) / (1.0 + _LN_BETWEEN)))
_LN_PROB = np.array([0.18, 0.82], dtype=float)
_LN_LOW = 1.0 - np.sqrt(_LN_BETWEEN * (1.0 - _LN_PROB) / _LN_PROB)
_LN_HIGH = 1.0 + np.sqrt(_LN_BETWEEN * _LN_PROB / (1.0 - _LN_PROB))
_LN_LOC = np.stack((_LN_LOW, _LN_HIGH), axis=1)


@dataclass(frozen=True)
class CycleDesign:
    traits: np.ndarray
    ages: np.ndarray
    baseline: np.ndarray
    exposure: np.ndarray
    sample: np.ndarray


def build_cycle_design(protocols, times) -> CycleDesign:
    initial, age, on, off = np.tile(np.array(protocols, dtype=float), (2, 1)).T
    grid = np.arange(round(HORIZON / PERIOD)) * PERIOD
    active = (grid[:, None] >= on) & (grid[:, None] < off)
    exposure = np.where(active, 1.0, initial)
    return CycleDesign(
        traits=np.repeat([-1.0, 1.0], len(protocols)),
        ages=age,
        baseline=initial,
        exposure=exposure,
        sample=np.rint(np.asarray(times, dtype=float) / PERIOD).astype(int) - 1,
    )


def ph_truth_clock(trait: float, exposure: float) -> tuple[np.ndarray, np.ndarray]:
    early = np.zeros(K, dtype=float)
    late = np.zeros(K, dtype=float)
    early[[K - 2, K - 9]] = [1.0 / 7.0, 6.0 / 7.0]
    late[[K - 7, K - 14]] = [6.0 / 7.0, 1.0 / 7.0]
    blend = (1.0 + trait * (1.0 - 0.5 * exposure)) / 2.0
    return 8.0 / MEANS * np.exp(0.4 * exposure), (1.0 - blend) * early + blend * late


def ph_exact_scenarios(plan: CycleDesign) -> np.ndarray:
    result = []
    aggregate = np.kron(np.eye(3), np.ones((1, K)))
    for column, (x, age, u0) in enumerate(zip(plan.traits, plan.ages, plan.baseline)):
        transitions = {}
        for u in (0.0, 1.0):
            rates, alpha = ph_truth_clock(float(x), float(u))
            blocks = [np.asarray(erlang_generator(K, K / float(r))[0], dtype=float).T for r in rates]
            generator = block_diag(*blocks)
            for i, r in enumerate(rates):
                dst = (i + 1) % 3
                generator[dst * K : (dst + 1) * K, (i + 1) * K - 1] += r * alpha
            transitions[u] = expm(PERIOD * generator)
            if u == u0:
                survivors = [expm(age * q) @ alpha for q in blocks]
                state = block_diag(*(v[:, None] / v.sum() for v in survivors))
        steps = []
        for u in plan.exposure[:, column]:
            state = transitions[float(u)] @ state
            steps.append((aggregate @ state).T)
        result.append(np.stack(steps)[plan.sample])
    p = np.stack(result)
    assert np.min(p) >= 0.0 and np.max(np.abs(p.sum(axis=-1) - 1.0)) < 1e-12
    return p


def ph_truth_survival(trait: float, u: float, node: int, ages: np.ndarray) -> np.ndarray:
    rates, alpha = ph_truth_clock(trait, u)
    return erlang.sf(np.asarray(ages, dtype=float)[:, None], np.arange(K, 0, -1), scale=1.0 / rates[node]) @ alpha


def lognormal_cdf_normalized(z: np.ndarray, x: float, u: float) -> np.ndarray:
    blend = (1.0 + x * (1.0 - 0.5 * u)) / 2.0
    mix = np.array([1.0 - blend, blend])[:, None] * np.stack((_LN_PROB, 1.0 - _LN_PROB), axis=1)
    result = np.zeros_like(z, dtype=float)
    logz = np.log(np.maximum(z, np.finfo(float).tiny))
    for loc, weight in zip(_LN_LOC.ravel(), mix.ravel()):
        if weight:
            result += weight * ndtr((logz - np.log(loc) + _LN_SIGMA2 / 2.0) / np.sqrt(_LN_SIGMA2))
    return result


def lognormal_renewal_truth(plan: CycleDesign, bins_per_unit: int = 128) -> np.ndarray:
    num = int(HORIZON * bins_per_unit)
    sample = np.rint((plan.sample + 1) * PERIOD * bins_per_unit).astype(int) - 1
    route = np.roll(np.eye(3), 1, axis=0)
    output = []
    for arm, (x, u0, age) in enumerate(zip(plan.traits, plan.baseline, plan.ages)):
        levels = np.repeat(plan.exposure[:, arm], int(PERIOD * bins_per_unit))
        edges = np.r_[0.0, np.cumsum(np.exp(0.4 * levels) / bins_per_unit)]
        s_age = age * np.exp(0.4 * u0)
        base = lognormal_cdf_normalized(s_age / MEANS, float(x), float(u0))
        init_cdf = lognormal_cdf_normalized((s_age + edges[:, None]) / MEANS, float(x), float(u0))
        first = np.diff(init_cdf, axis=0) / (1.0 - base)
        depart = first[:, None, :] * np.eye(3)
        for j in range(num):
            elapsed = edges[j + 1 :] - (edges[j] + edges[j + 1]) / 2.0
            cdf = lognormal_cdf_normalized(elapsed[:, None] / MEANS, float(x), float(levels[j]))
            k = np.diff(cdf, axis=0, prepend=np.zeros((1, 3)))
            depart[j] = np.linalg.solve(np.eye(3) - k[0, :, None] * route, depart[j].T).T
            arrivals = np.roll(depart[j], 1, axis=-1)
            depart[j + 1 :] += k[1:, None, :] * arrivals
        p = np.eye(3) + np.cumsum(np.roll(depart, 1, axis=-1) - depart, axis=0)
        output.append(p[sample])
    out = np.stack(output)
    assert np.min(out) > 0.0 and np.max(np.abs(out.sum(axis=-1) - 1.0)) < 1e-11
    return out


def draw_cycle_counts(prob: np.ndarray, total: int, rng: np.random.Generator) -> np.ndarray:
    arms = prob.reshape(-1, 3)
    sizes = np.full(len(arms), total // len(arms), dtype=int)
    sizes[np.arange(total % len(arms)) * len(arms) // max(1, total % len(arms))] += 1
    counts = np.stack([rng.multinomial(int(n), p) for n, p in zip(sizes, arms)]).reshape(prob.shape)
    assert int(counts.sum()) == int(total)
    return counts


@lru_cache(maxsize=4)
def load_synthetic_study(family: str = "primary") -> dict:
    """Build exact self-contained 10-seed study dict for ``'primary'`` (PH) or ``'lognormal'``."""
    tr_plan = build_cycle_design(TRAIN_PROTOCOLS, TRAIN_TIMES)
    te_plan = build_cycle_design(TEST_PROTOCOLS, TEST_TIMES)
    if family in ("primary", "ph"):
        train_truth = ph_exact_scenarios(tr_plan)
        test_truth = ph_exact_scenarios(te_plan)
    elif family == "lognormal":
        train_truth = lognormal_renewal_truth(tr_plan, 128)
        test_truth = lognormal_renewal_truth(te_plan, 128)
    else:
        raise ValueError(f"Unknown synthetic study family: {family}")

    runs = {}
    for seed in SEEDS:
        ra, rb = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
        nc = draw_cycle_counts(train_truth, 8000, ra)
        nt = draw_cycle_counts(test_truth, 1600, rb)
        runs[str(seed)] = {"train_counts": nc.tolist(), "test_counts": nt.tolist()}

    return {
        "protocol": {
            "seeds": list(SEEDS),
            "train_protocols": [list(p) for p in TRAIN_PROTOCOLS],
            "test_protocols": [list(p) for p in TEST_PROTOCOLS],
            "train_times": TRAIN_TIMES.tolist(),
            "test_times": TEST_TIMES.tolist(),
            "truth_family": "phase_type" if family in ("primary", "ph") else "lognormal_mixtures",
        },
        "train_truth": train_truth.tolist(),
        "test_truth": test_truth.tolist(),
        "runs": runs,
    }
