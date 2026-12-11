"""Learning nonlinear multivariate contextual timing laws from population snapshots.

Tests whether Differentiable Renewal Networks (DRNs) with a shared neural clock
``g_psi(i, u, v, z) -> (log m_i, w_{i,1}, ..., w_{i,K})`` can discover complex,
nonlinear, interacting contextual dependencies governing entire waiting-time
distributions from incomplete population snapshots alone, and generalize to
unseen contextual combinations and off-grid interaction contrasts.

Ground-truth regimes (3-state recurrent network with fixed column-stochastic R):
  1. ``mixed_erlang``: 3-component Erlang mixture k in {2, 6, 12} with nonlinear
     and interacting context dependence in both mean m_i(c) and mixture logits l_{i,k}(c).
     Exact occupation probabilities via dense matrix exponentials.
  2. ``lognormal_mixture``: out-of-family ground truth replacing each Erlang(k, lambda)
     component with a mean- and variance-matched LogNormal(mu_k, sigma_k^2).
     Exact occupation probabilities via an independent high-accuracy renewal quadrature
     solver verified under grid refinement.

2x2 factorial DRN ablation + non-neural & neural baselines (10 paired seeds 401..410):
  - ``affine_mean_shape_drn``      (24 params)  : affine context + moment-based clock
  - ``affine_mixture_drn``         (204 params) : affine context + K=16 mixture clock
  - ``additive_spline_mixture_drn``(663 params) : smooth 1D cubic B-spline main effects + K=16 mixture
  - ``neural_mean_shape_drn``      (290 params) : 6->32 tanh MLP + moment-based clock
  - ``neural_mixture_drn``         (785 params) : 6->32 tanh MLP + K=16 mixture clock (proposed)
  - ``context_neural_smm``         (781 params) : discrete-age Volterra hazard MLP (dt=0.05)
  - ``context_latent_ode``         (795 params) : context-conditioned latent ODE (forecasting only)

All hyperparameter/regularization and multistart selections strictly use training and
validation contexts only (75 train / 25 val / 25 test deterministic split); test contexts
are never touched during training or model selection.

Outputs -> ``results/archived/nmi_nonlinear_contextual_clocks.json``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
from scipy.linalg import block_diag, expm
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import erlang

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from diff_renewal.observations import multinomial_nll  # noqa: E402
from diff_renewal.phase_type import erlang_generator, mixed_erlang_components  # noqa: E402
from diff_renewal.traits import moment_matched_logits  # noqa: E402

OUT_PATH = ROOT / "results" / "archived" / "nmi_nonlinear_contextual_clocks.json"

# ---------------------------------------------------------------------------
# Fixed Problem Constants
# ---------------------------------------------------------------------------
R_MAT = np.array(
    [
        [0.0, 0.30, 0.80],
        [0.75, 0.0, 0.20],
        [0.25, 0.70, 0.0],
    ],
    dtype=np.float64,
)
M0 = np.array([0.8, 1.2, 1.6], dtype=np.float64)
S_INT = np.array([1.0, -1.0, 0.7], dtype=np.float64)
BETA = np.array([-0.5, 0.0, 0.5], dtype=np.float64)
COMP_K = np.array([2, 6, 12], dtype=np.int32)
SIGMA2_LN = np.log(1.0 + 1.0 / COMP_K.astype(np.float64))
SIGMA_LN = np.sqrt(SIGMA2_LN)

OBS_TIMES = np.array([0.15, 0.3, 0.5, 0.75, 1.0, 1.4, 2.0, 2.8, 4.0, 5.5, 8.0, 12.0], dtype=np.float64)
GRID_VALS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
CELLS_PER_PREP_TIME = 128
K_CAP = 16
SEEDS = tuple(range(401, 411))
START_SEEDS = (17, 41, 89)
REG_GRID_PILOT = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1)
REG_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
# Per-(regime, model) L2 penalties selected strictly on the 25 validation contexts
# (pilot Seed 401 sweep over the 7-value grid REG_GRID_PILOT; zero test leakage).
# Note: neural_mean_shape_drn under lognormal_mixture selects the lower endpoint 1e-6;
# all other selections lie in the interior {1e-5, 1e-4, 1e-3, 1e-2} (covered by REG_GRID).
VAL_SELECTED_REG: dict[str, dict[str, float]] = {
    "mixed_erlang": {
        "affine_mean_shape_drn": 1e-5,
        "affine_mixture_drn": 1e-4,
        "additive_spline_mixture_drn": 1e-2,
        "neural_mean_shape_drn": 1e-3,
        "neural_mixture_drn": 1e-5,
        "context_neural_smm": 1e-5,
        "context_latent_ode": 1e-2,
    },
    "lognormal_mixture": {
        "affine_mean_shape_drn": 1e-5,
        "affine_mixture_drn": 1e-3,
        "additive_spline_mixture_drn": 1e-2,
        "neural_mean_shape_drn": 1e-6,
        "neural_mixture_drn": 1e-4,
        "context_neural_smm": 1e-5,
        "context_latent_ode": 1e-3,
    },
}
EARLY_EXIT_TAU = 0.5
OFFGRID_UV = 0.75
SURF_GRID = np.linspace(-1.0, 1.0, 21, dtype=np.float64)
EVAL_TAU = np.linspace(0.0, 40.0, 4001, dtype=np.float64)  # dt = 0.01 for exact W1/KS/hazard

MODELS_ALL = (
    "affine_mean_shape_drn",
    "affine_mixture_drn",
    "additive_spline_mixture_drn",
    "neural_mean_shape_drn",
    "neural_mixture_drn",
    "context_neural_smm",
    "context_latent_ode",
)
REGIMES = ("mixed_erlang", "lognormal_mixture")

_R_J = jnp.asarray(R_MAT, dtype=jnp.float64)
_AGG_48 = jnp.kron(jnp.eye(3, dtype=jnp.float64), jnp.ones((1, K_CAP), dtype=jnp.float64))
_SUBDIAG = jnp.eye(K_CAP, k=-1, dtype=jnp.float64) - jnp.eye(K_CAP, dtype=jnp.float64)
_NODE_OH = jnp.eye(3, dtype=jnp.float64)
_TRAPZ = getattr(np, "trapezoid", np.trapz)


# ---------------------------------------------------------------------------
# Ground-Truth Laws, Partition & Exact Solvers
# ---------------------------------------------------------------------------
def build_partition() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    contexts = []
    splits = []
    for a, u in enumerate(GRID_VALS):
        for b, v in enumerate(GRID_VALS):
            for d, z in enumerate(GRID_VALS):
                q = (a + 2 * b + 3 * d) % 5
                contexts.append((u, v, z))
                splits.append("test" if q == 0 else ("val" if q == 1 else "train"))
    contexts_arr = np.asarray(contexts, dtype=np.float64)
    splits_arr = np.asarray(splits)
    tr_idx = np.where(splits_arr == "train")[0]
    va_idx = np.where(splits_arr == "val")[0]
    te_idx = np.where(splits_arr == "test")[0]
    return contexts_arr, splits_arr, tr_idx, va_idx, te_idx


def true_clock_params(u: float, v: float, z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (means[3], weights[3, 3], rates[3]) for context c = (u, v, z)."""
    log_m = (
        np.log(M0)
        + 0.35 * np.sin(0.5 * np.pi * u)
        + 0.45 * S_INT * u * v
        + 0.25 * (z**2 - 0.5)
        + 0.20 * v * z
    )
    means = np.exp(log_m)
    l2 = 1.4 * np.sin(0.5 * np.pi * u * z) + 0.6 * v + BETA
    l6 = -0.8 * np.cos(np.pi * v) + 0.9 * u * v - 0.5 * BETA
    l12 = np.full(3, 0.9 * v * z - 0.7 * np.sin(0.5 * np.pi * u), dtype=np.float64)
    logits = np.stack([l2, l6, l12], axis=-1)
    logits = logits - logits.max(axis=-1, keepdims=True)
    w = np.exp(logits)
    w = w / w.sum(axis=-1, keepdims=True)
    lam = (w @ COMP_K.astype(np.float64)) / means
    return means, w, lam


def true_law_curves(u: float, v: float, z: float, regime: str, tau: np.ndarray = EVAL_TAU) -> dict[str, np.ndarray]:
    """Exact density f(tau), CDF F(tau), survival S(tau), hazard h(tau), mean, shape, F(0.5) for all 3 states."""
    means, w, lam = true_clock_params(u, v, z)
    k_bar = w @ COMP_K.astype(np.float64)
    var_n = w @ (COMP_K.astype(np.float64) ** 2) - k_bar**2
    shapes = (k_bar**2) / (k_bar + var_n)

    t_pos = np.maximum(tau, 1e-15)
    f = np.zeros((3, len(tau)), dtype=np.float64)
    cdf = np.zeros((3, len(tau)), dtype=np.float64)
    sf = np.zeros((3, len(tau)), dtype=np.float64)
    f_early = np.zeros(3, dtype=np.float64)

    if regime == "mixed_erlang":
        for i in range(3):
            for j, kj in enumerate(COMP_K):
                sc = 1.0 / lam[i]
                f[i] += w[i, j] * erlang.pdf(tau, a=int(kj), scale=sc)
                cdf[i] += w[i, j] * erlang.cdf(tau, a=int(kj), scale=sc)
                sf[i] += w[i, j] * erlang.sf(tau, a=int(kj), scale=sc)
                f_early[i] += w[i, j] * erlang.cdf(EARLY_EXIT_TAU, a=int(kj), scale=sc)
    elif regime == "lognormal_mixture":
        for i in range(3):
            mu = np.log(COMP_K / lam[i]) - 0.5 * SIGMA2_LN
            for j in range(3):
                zt = (np.log(t_pos) - mu[j]) / SIGMA_LN[j]
                pdf_j = np.where(
                    tau <= 0.0,
                    0.0,
                    np.exp(-0.5 * zt**2) / (t_pos * SIGMA_LN[j] * np.sqrt(2.0 * np.pi)),
                )
                cdf_j = np.where(tau <= 0.0, 0.0, ndtr(zt))
                f[i] += w[i, j] * pdf_j
                cdf[i] += w[i, j] * cdf_j
                sf[i] += w[i, j] * (1.0 - cdf_j)
                z0 = (np.log(EARLY_EXIT_TAU) - mu[j]) / SIGMA_LN[j]
                f_early[i] += w[i, j] * float(ndtr(z0))
    else:
        raise ValueError(regime)
    haz = f / np.maximum(sf, 1e-300)
    return {"mean": means, "shape": shapes, "early": f_early, "f": f, "cdf": cdf, "sf": sf, "haz": haz}


def mixed_erlang_exact_probs_scipy(u: float, v: float, z: float) -> np.ndarray:
    """Exact (2_prep, 12_time, 3_state) occupation probabilities via dense 36x36 matrix exponentials."""
    _, w, lam = true_clock_params(u, v, z)
    k_max = 12
    blocks = []
    entries = []
    for i in range(3):
        q_row, _ = erlang_generator(k_max, k_max / float(lam[i]))
        blocks.append(np.asarray(q_row, dtype=np.float64).T)
        alpha = np.zeros(k_max, dtype=np.float64)
        for j, kj in enumerate(COMP_K):
            alpha[k_max - int(kj)] = w[i, j]
        entries.append(alpha)
    gen = block_diag(*blocks)
    for src in range(3):
        exit_col = (src + 1) * k_max - 1
        for dst in range(3):
            if R_MAT[dst, src] > 0.0:
                gen[dst * k_max : (dst + 1) * k_max, exit_col] += lam[src] * R_MAT[dst, src] * entries[dst]
    x0 = np.zeros((3 * k_max, 2), dtype=np.float64)
    x0[0:k_max, 0] = entries[0]
    x0[k_max : 2 * k_max, 1] = entries[1]
    agg = np.kron(np.eye(3), np.ones((1, k_max)))
    out = np.zeros((2, len(OBS_TIMES), 3), dtype=np.float64)
    for ti, t in enumerate(OBS_TIMES):
        xt = expm(float(t) * gen) @ x0
        out[:, ti, :] = (agg @ xt).T
    assert np.min(out) > 0.0 and np.max(np.abs(out.sum(axis=-1) - 1.0)) < 1e-12
    return out


def lognormal_cdf_vec(t: np.ndarray, w: np.ndarray, lam: np.ndarray) -> np.ndarray:
    t_pos = np.maximum(t, np.finfo(float).tiny)[:, None, None]
    mu = np.log(COMP_K[None, :] / lam[:, None]) - 0.5 * SIGMA2_LN[None, :]
    z = (np.log(t_pos) - mu[None, :, :]) / SIGMA_LN[None, None, :]
    cdf = np.sum(w[None, :, :] * ndtr(z), axis=-1)
    return np.where(t[:, None] <= 0.0, 0.0, cdf)


def lognormal_renewal_one_context(u: float, v: float, z: float, bins_per_unit: int = 120) -> np.ndarray:
    """Independent high-accuracy renewal quadrature solver on [0, 12] -> (2, 12, 3)."""
    _, w, lam = true_clock_params(u, v, z)
    horizon = 12.0
    dt = 1.0 / bins_per_unit
    n_steps = int(round(horizon * bins_per_unit))
    edges = np.arange(n_steps + 1, dtype=np.float64) * dt
    first_dep = np.diff(lognormal_cdf_vec(edges, w, lam), axis=0)
    el_hi = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt
    k_mat = np.diff(lognormal_cdf_vec(el_hi, w, lam), axis=0, prepend=np.zeros((1, 3)))

    depart = np.zeros((n_steps, 2, 3), dtype=np.float64)
    depart[:, 0, 0] = first_dep[:, 0]
    depart[:, 1, 1] = first_dep[:, 1]
    inv_diag = np.linalg.inv(np.eye(3) - k_mat[0, :, None] * R_MAT)
    for j in range(n_steps):
        dj = depart[j] @ inv_diag.T
        depart[j] = dj
        if j + 1 < n_steps:
            arr = dj @ R_MAT.T
            rem = n_steps - (j + 1)
            depart[j + 1 :] += k_mat[1 : 1 + rem, None, :] * arr[None, :, :]

    arr_all = depart @ R_MAT.T
    p0 = np.zeros((2, 3), dtype=np.float64)
    p0[0, 0] = 1.0
    p0[1, 1] = 1.0
    occ = p0[None, :, :] + np.cumsum(arr_all - depart, axis=0)
    sample_idx = np.rint(OBS_TIMES * bins_per_unit).astype(int) - 1
    out = np.transpose(occ[sample_idx], (1, 0, 2))
    assert np.min(out) > 0.0 and np.max(np.abs(out.sum(axis=-1) - 1.0)) < 1e-11
    return out


def compute_all_ground_truth(contexts: np.ndarray, regime: str, ln_bpu: int = 120) -> np.ndarray:
    """Return exact occupation probability tensor (125, 2, 12, 3) for given regime."""
    if regime == "mixed_erlang":
        return np.stack([mixed_erlang_exact_probs_scipy(u, v, z) for u, v, z in contexts], axis=0)
    if regime == "lognormal_mixture":
        return np.stack([lognormal_renewal_one_context(u, v, z, ln_bpu) for u, v, z in contexts], axis=0)
    raise ValueError(regime)


def draw_snapshot_counts(probs: np.ndarray, seed: int, regime: str) -> np.ndarray:
    """Deterministically draw 128-cell multinomial snapshot counts per context, prep, time."""
    tag = 0 if regime == "mixed_erlang" else 10000
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), tag]))
    flat = probs.reshape(-1, 3)
    counts = np.stack([rng.multinomial(CELLS_PER_PREP_TIME, p) for p in flat], axis=0)
    return counts.reshape(probs.shape)


# ---------------------------------------------------------------------------
# Fast Exact JAX Binary-Powering DRN Forward Solver (K=16 -> 48x48)
# ---------------------------------------------------------------------------
def _apply_power(x, step_int: int, pows):
    e1, e2, e4, e8, e16, e32, e64 = pows
    if step_int & 64:
        x = e64 @ x
    if step_int & 32:
        x = e32 @ x
    if step_int & 16:
        x = e16 @ x
    if step_int & 8:
        x = e8 @ x
    if step_int & 4:
        x = e4 @ x
    if step_int & 2:
        x = e2 @ x
    if step_int & 1:
        x = e1 @ x
    return x


def drn_probs_one_context_jax(rates: jnp.ndarray, alphas: jnp.ndarray) -> jnp.ndarray:
    """Exact (2_prep, 12_time, 3_state) probabilities via 1 expm(0.05*A) + binary powering."""
    gen = jnp.zeros((3 * K_CAP, 3 * K_CAP), dtype=jnp.float64)
    for i in range(3):
        s0, s1 = i * K_CAP, (i + 1) * K_CAP
        gen = gen.at[s0:s1, s0:s1].set(rates[i] * _SUBDIAG)
    for src in range(3):
        exit_col = (src + 1) * K_CAP - 1
        for dst in range(3):
            if R_MAT[dst, src] > 0.0:
                d0, d1 = dst * K_CAP, (dst + 1) * K_CAP
                gen = gen.at[d0:d1, exit_col].add(rates[src] * _R_J[dst, src] * alphas[dst])
    e1 = jsl.expm(0.05 * gen)
    e2 = e1 @ e1
    e4 = e2 @ e2
    e8 = e4 @ e4
    e16 = e8 @ e8
    e32 = e16 @ e16
    e64 = e32 @ e32
    pows = (e1, e2, e4, e8, e16, e32, e64)

    x = jnp.zeros((3 * K_CAP, 2), dtype=jnp.float64)
    x = x.at[0:K_CAP, 0].set(alphas[0])
    x = x.at[K_CAP : 2 * K_CAP, 1].set(alphas[1])

    steps = (3, 3, 4, 5, 5, 8, 12, 16, 24, 30, 50, 80)
    obs = []
    for st in steps:
        x = _apply_power(x, st, pows)
        obs.append((_AGG_48 @ x).T)
    p = jnp.stack(obs, axis=1)
    p = jnp.maximum(p, 1e-15)
    return p / jnp.sum(p, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Clamped Cubic B-Spline Basis on [-1, 1] (1 interior knot at 0 -> 4 non-constant fns)
# ---------------------------------------------------------------------------
def _cubic_bspline_raw_1d(x: jnp.ndarray) -> jnp.ndarray:
    """Return all 5 clamped cubic B-spline basis functions on [-1, 1] (interior knot at 0)."""
    xc = jnp.clip(x, -1.0, 1.0)
    neg = xc < 0.0
    knots = np.array([-1.0, -1.0, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    b = [jnp.zeros_like(xc) for _ in range(8)]
    b[3] = jnp.where(neg, 1.0, 0.0)
    b[4] = jnp.where(neg, 0.0, 1.0)
    for deg in range(1, 4):
        nb = []
        for i in range(8 - deg):
            d1 = knots[i + deg] - knots[i]
            d2 = knots[i + deg + 1] - knots[i + 1]
            t1 = ((xc - knots[i]) / d1) * b[i] if d1 > 0 else 0.0
            t2 = ((knots[i + deg + 1] - xc) / d2) * b[i + 1] if d2 > 0 else 0.0
            nb.append(t1 + t2)
        b = nb
    return jnp.stack(b, axis=-1)  # (..., 5)


def _build_ortho_spline_transform() -> np.ndarray:
    """Build exact 5x4 linear map from the 5 clamped cubic B-splines to 4 orthogonal non-constant
    main-effect basis functions [x, h2(x), h3(x), h4(x)] on GRID_VALS = {-1, -0.5, 0, 0.5, 1}.

    Since B_0..B_4 span all piecewise cubics with knot 0 (including 1 and x exactly),
    transforming via a fixed 5x4 matrix preserves the exact C^2 cubic spline function space
    while making the linear term explicit and giving condition number 1 on the design grid.
    """
    b_grid = np.asarray(_cubic_bspline_raw_1d(jnp.asarray(GRID_VALS)), dtype=np.float64)  # (5, 5)
    # Target orthogonal basis on GRID_VALS: col 0 = 1, col 1 = x, cols 2..4 = Gram-Schmidt orthogonalized cubics
    # Start from Vandermonde [1, x, x^2, x^3, (x>0)*x^3] which spans exact same 5D cubic spline space!
    g = GRID_VALS
    raw_t = np.column_stack([np.ones_like(g), g, g**2, g**3, np.maximum(g, 0.0) ** 3])
    q_mat, _ = np.linalg.qr(raw_t)
    # Fix column 0 to constant 1, column 1 to exact x (normalized to match RMS of x = sqrt(0.5))
    q_mat[:, 0] = 1.0
    # Ensure col 1 is proportional to g with unit RMS (or exact g)
    target = np.zeros_like(q_mat)
    target[:, 0] = 1.0
    target[:, 1] = g
    # Gram-Schmidt columns 2, 3, 4 against [1, g] and scale to same RMS as g (sqrt(0.5))
    rms_g = float(np.sqrt(np.mean(g**2)))
    for col_i in range(2, 5):
        v = raw_t[:, col_i].copy()
        for prev in range(col_i):
            u_prev = target[:, prev]
            v = v - (np.dot(v, u_prev) / np.dot(u_prev, u_prev)) * u_prev
        v = v * (rms_g / float(np.sqrt(np.mean(v**2))))
        target[:, col_i] = v
    # Solve b_grid @ T = target[:, 1:]  -> T has shape (5, 4)
    t_mat = np.linalg.solve(b_grid, target[:, 1:])
    assert np.allclose(b_grid @ t_mat, target[:, 1:], atol=1e-12)
    return t_mat


_SPLINE_T_J = jnp.asarray(_build_ortho_spline_transform(), dtype=jnp.float64)


def cubic_bspline_1d(x: jnp.ndarray) -> jnp.ndarray:
    """Return 4 orthogonalized smooth C^2 cubic B-spline main-effect functions [x, h2(x), h3(x), h4(x)]."""
    return _cubic_bspline_raw_1d(x) @ _SPLINE_T_J


def additive_spline_features(c: jnp.ndarray) -> jnp.ndarray:
    """Map context c = (..., 3) -> (..., 13) = [1, B_ortho(u), B_ortho(v), B_ortho(z)]."""
    ones = jnp.ones(c.shape[:-1] + (1,), dtype=jnp.float64)
    bu = cubic_bspline_1d(c[..., 0])
    bv = cubic_bspline_1d(c[..., 1])
    bz = cubic_bspline_1d(c[..., 2])
    return jnp.concatenate([ones, bu, bv, bz], axis=-1)


# ---------------------------------------------------------------------------
# All 7 Model Definitions (Parameter Counts, Initializers, Clock Maps, Predictors)
# ---------------------------------------------------------------------------
def model_param_count(model_name: str) -> int:
    if model_name == "affine_mean_shape_drn":
        return 3 * 4 * 2  # 24
    if model_name == "affine_mixture_drn":
        return 3 * 4 * 17  # 204
    if model_name == "additive_spline_mixture_drn":
        return 3 * 13 * 17  # 663
    if model_name == "neural_mean_shape_drn":
        return (6 * 32 + 32) + (32 * 2 + 2)  # 290
    if model_name == "neural_mixture_drn":
        return (6 * 32 + 32) + (32 * 17 + 17)  # 785 (exact prompt match!)
    if model_name == "context_neural_smm":
        return (8 * 78 + 78) + (78 * 1 + 1)  # 781 (matched to 785)
    if model_name == "context_latent_ode":
        # enc: 6->8 (56) + field: 14->28->11 (420 + 319 = 739) -> 795
        return (6 * 8 + 8) + (14 * 28 + 28) + (28 * 11 + 11)  # 795
    raise ValueError(model_name)


def init_model_params(model_name: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_p = model_param_count(model_name)
    if model_name == "affine_mean_shape_drn":
        w = rng.normal(0.0, 0.12, size=(3, 4, 2))
        w[:, 0, 0] = rng.normal(0.1, 0.15, size=3)  # log_mean intercept near 1.1
        w[:, 0, 1] = rng.normal(-1.0, 0.2, size=3)  # shape intercept near ~4
        return w.ravel()
    if model_name == "affine_mixture_drn":
        w = rng.normal(0.0, 0.08, size=(3, 4, 17))
        w[:, 0, 0] = rng.normal(0.1, 0.15, size=3)
        return w.ravel()
    if model_name == "additive_spline_mixture_drn":
        w = rng.normal(0.0, 0.06, size=(3, 13, 17))
        w[:, 0, 0] = rng.normal(0.1, 0.15, size=3)
        return w.ravel()
    if model_name == "neural_mean_shape_drn":
        w1 = rng.normal(0.0, 1.0 / np.sqrt(6.0), size=(6, 32))
        b1 = np.zeros(32)
        w2 = rng.normal(0.0, 0.08, size=(32, 2))
        b2 = np.array([0.1, -1.0], dtype=np.float64)
        return np.concatenate([w1.ravel(), b1, w2.ravel(), b2])
    if model_name == "neural_mixture_drn":
        w1 = rng.normal(0.0, 1.0 / np.sqrt(6.0), size=(6, 32))
        b1 = np.zeros(32)
        w2 = rng.normal(0.0, 0.08, size=(32, 17))
        counts = np.arange(1, K_CAP + 1, dtype=np.float64)
        b2 = np.concatenate([[0.1], -0.5 * ((counts - 6.0) / 4.0) ** 2])
        return np.concatenate([w1.ravel(), b1, w2.ravel(), b2])
    if model_name == "context_neural_smm":
        h = 78
        w1 = rng.normal(0.0, 0.45, size=(8, h))
        b1 = rng.normal(0.0, 0.2, size=h)
        w2 = rng.normal(0.0, 0.12, size=h)
        b2 = np.array([-0.3], dtype=np.float64)
        return np.concatenate([w1.ravel(), b1, w2, b2])
    if model_name == "context_latent_ode":
        enc_w = rng.normal(0.0, 0.30, size=(6, 8))
        enc_b = np.zeros(8)
        w1 = rng.normal(0.0, 0.28, size=(14, 28))
        b1 = np.zeros(28)
        w2 = rng.normal(0.0, 0.14, size=(28, 11))
        b2 = np.zeros(11)
        out = np.concatenate([enc_w.ravel(), enc_b, w1.ravel(), b1, w2.ravel(), b2])
        assert out.size == n_p
        return out
    raise ValueError(model_name)


def drn_clock_params_from_theta(model_name: str, theta: jnp.ndarray, c3: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Map (theta, context c3[3]) -> (rates[3], alphas[3, 16]) for all 5 DRN variants."""
    if model_name == "affine_mean_shape_drn":
        w = theta.reshape(3, 4, 2)
        feat = jnp.concatenate([jnp.ones(1, dtype=jnp.float64), c3])  # (4,)
        raw = jnp.einsum("sfo,f->so", w, feat)  # (3, 2)
        means = jnp.exp(jnp.clip(raw[:, 0], -3.0, 3.0))
        shapes = 1.05 + 14.5 * jax.nn.sigmoid(raw[:, 1])
        logits = moment_matched_logits(shapes, stages=K_CAP, width=0.5)
    elif model_name == "affine_mixture_drn":
        w = theta.reshape(3, 4, 17)
        feat = jnp.concatenate([jnp.ones(1, dtype=jnp.float64), c3])
        raw = jnp.einsum("sfo,f->so", w, feat)  # (3, 17)
        means = jnp.exp(jnp.clip(raw[:, 0], -3.0, 3.0))
        logits = raw[:, 1:]
    elif model_name == "additive_spline_mixture_drn":
        w = theta.reshape(3, 13, 17)
        feat = additive_spline_features(c3)  # (13,)
        raw = jnp.einsum("sfo,f->so", w, feat)  # (3, 17)
        means = jnp.exp(jnp.clip(raw[:, 0], -3.0, 3.0))
        logits = raw[:, 1:]
    elif model_name == "neural_mean_shape_drn":
        idx = 0
        w1 = theta[idx : idx + 6 * 32].reshape(6, 32); idx += 6 * 32
        b1 = theta[idx : idx + 32]; idx += 32
        w2 = theta[idx : idx + 32 * 2].reshape(32, 2); idx += 32 * 2
        b2 = theta[idx : idx + 2]
        inp = jnp.concatenate([jnp.broadcast_to(c3[None, :], (3, 3)), _NODE_OH], axis=-1)  # (3, 6)
        raw = jnp.tanh(inp @ w1 + b1) @ w2 + b2  # (3, 2)
        means = jnp.exp(jnp.clip(raw[:, 0], -3.0, 3.0))
        shapes = 1.05 + 14.5 * jax.nn.sigmoid(raw[:, 1])
        logits = moment_matched_logits(shapes, stages=K_CAP, width=0.5)
    elif model_name == "neural_mixture_drn":
        idx = 0
        w1 = theta[idx : idx + 6 * 32].reshape(6, 32); idx += 6 * 32
        b1 = theta[idx : idx + 32]; idx += 32
        w2 = theta[idx : idx + 32 * 17].reshape(32, 17); idx += 32 * 17
        b2 = theta[idx : idx + 17]
        inp = jnp.concatenate([jnp.broadcast_to(c3[None, :], (3, 3)), _NODE_OH], axis=-1)  # (3, 6)
        raw = jnp.tanh(inp @ w1 + b1) @ w2 + b2  # (3, 17)
        means = jnp.exp(jnp.clip(raw[:, 0], -3.0, 3.0))
        logits = raw[:, 1:]
    else:
        raise ValueError(model_name)

    rates, alphas = jax.vmap(mixed_erlang_components)(means, logits)
    return rates, alphas


def build_predictor(model_name: str, *, smm_dt: float = 0.05):
    """Return jitted batch predictor (theta, ctx_batch[B, 3]) -> probs[B, 2, 12, 3]."""
    if model_name in (
        "affine_mean_shape_drn",
        "affine_mixture_drn",
        "additive_spline_mixture_drn",
        "neural_mean_shape_drn",
        "neural_mixture_drn",
    ):
        def pred_drn(theta, ctx_batch):
            def one_c(c3):
                rates, alphas = drn_clock_params_from_theta(model_name, theta, c3)
                return drn_probs_one_context_jax(rates, alphas)
            return jax.vmap(one_c)(ctx_batch)

        return jax.jit(pred_drn)

    if model_name == "context_neural_smm":
        dt = float(smm_dt)
        n_steps = int(round(12.0 / dt))
        n_age = n_steps + 1
        age_grid = jnp.arange(n_age, dtype=jnp.float64) * dt
        sample_idx = jnp.asarray(np.rint(OBS_TIMES / dt).astype(int) - 1, dtype=jnp.int32)
        a_lin = age_grid / 3.0
        a_log = jnp.log1p(age_grid)
        h_dim = 78

        def pred_smm(theta, ctx_batch):
            idx = 0
            w1 = theta[idx : idx + 8 * h_dim].reshape(8, h_dim); idx += 8 * h_dim
            b1 = theta[idx : idx + h_dim]; idx += h_dim
            w2 = theta[idx : idx + h_dim]; idx += h_dim
            b2 = theta[idx]

            def one_c(c3):
                oh = jnp.broadcast_to(_NODE_OH[:, None, :], (3, n_age, 3))
                cc = jnp.broadcast_to(c3[None, None, :], (3, n_age, 3))
                al = jnp.broadcast_to(a_lin[None, :, None], (3, n_age, 1))
                ag = jnp.broadcast_to(a_log[None, :, None], (3, n_age, 1))
                feat = jnp.concatenate([oh, cc, al, ag], axis=-1)
                h_val = jax.nn.softplus(jnp.einsum("nah,h->na", jnp.tanh(feat @ w1 + b1), w2) + b2)
                q = 1.0 - jnp.exp(-jnp.clip(h_val * dt, 0.0, 40.0))
                st0 = jnp.zeros((2, 3, n_age), dtype=jnp.float64).at[0, 0, 0].set(1.0).at[1, 1, 0].set(1.0)

                def step(st, _):
                    exits = jnp.sum(st * q[None, :, :], axis=-1)
                    surv = st * (1.0 - q[None, :, :])
                    nxt = jnp.zeros_like(st).at[:, :, 1:].set(surv[:, :, :-1])
                    nxt = nxt.at[:, :, -1].add(surv[:, :, -1])
                    nxt = nxt.at[:, :, 0].add(exits @ _R_J.T)
                    return nxt, jnp.sum(nxt, axis=-1)

                _, traj = jax.lax.scan(step, st0, None, length=n_steps)
                p = jnp.transpose(traj[sample_idx], (1, 0, 2))
                p = jnp.maximum(p, 1e-15)
                return p / jnp.sum(p, axis=-1, keepdims=True)

            return jax.vmap(one_c)(ctx_batch)

        return jax.jit(pred_smm)

    if model_name == "context_latent_ode":
        dt = 0.05
        n_steps = 240
        sample_idx = jnp.asarray(np.rint(OBS_TIMES / dt).astype(int) - 1, dtype=jnp.int32)
        p0_init = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float64)

        def pred_lode(theta, ctx_batch):
            idx = 0
            enc_w = theta[idx : idx + 6 * 8].reshape(6, 8); idx += 6 * 8
            enc_b = theta[idx : idx + 8]; idx += 8
            w1 = theta[idx : idx + 14 * 28].reshape(14, 28); idx += 14 * 28
            b1 = theta[idx : idx + 28]; idx += 28
            w2 = theta[idx : idx + 28 * 11].reshape(28, 11); idx += 28 * 11
            b2 = theta[idx : idx + 11]

            def one_c(c3):
                c_rep = jnp.broadcast_to(c3[None, :], (2, 3))
                z0 = jnp.tanh(jnp.concatenate([p0_init, c_rep], axis=-1) @ enc_w + enc_b)
                y0 = jnp.concatenate([p0_init, z0], axis=-1)  # (2, 11)

                def field(y):
                    p = y[:, :3]
                    inp = jnp.concatenate([y, c_rep], axis=-1)  # (2, 14)
                    raw = jnp.tanh(inp @ w1 + b1) @ w2 + b2  # (2, 11)
                    rates = 0.005 + 8.0 * jax.nn.sigmoid(raw[:, :3] - 1.5)
                    flux = p * rates
                    dp = flux @ _R_J.T - flux
                    dz = jnp.tanh(raw[:, 3:])
                    return jnp.concatenate([dp, dz], axis=-1)

                def step(y, _):
                    k1 = field(y)
                    k2 = field(y + 0.5 * dt * k1)
                    k3 = field(y + 0.5 * dt * k2)
                    k4 = field(y + dt * k3)
                    yn = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                    return yn, yn[:, :3]

                _, traj = jax.lax.scan(step, y0, None, length=n_steps)
                p = jnp.transpose(traj[sample_idx], (1, 0, 2))
                p = jnp.maximum(p, 1e-15)
                return p / jnp.sum(p, axis=-1, keepdims=True)

            return jax.vmap(one_c)(ctx_batch)

        return jax.jit(pred_lode)

    raise ValueError(model_name)


# ---------------------------------------------------------------------------
# Learned Waiting-Time Distribution Evaluation (Exact Continuous Grid)
# ---------------------------------------------------------------------------
def eval_learned_law_curves(
    model_name: str, theta_np: np.ndarray, ctx_batch: np.ndarray, tau: np.ndarray = EVAL_TAU
) -> dict[str, np.ndarray]:
    """Return learned (mean, shape, early, f, cdf, sf, haz) for a batch of contexts (B, 3)."""
    b_cnt = len(ctx_batch)
    n_t = len(tau)
    dt_e = float(tau[1] - tau[0])
    means_out = np.zeros((b_cnt, 3), dtype=np.float64)
    shapes_out = np.zeros((b_cnt, 3), dtype=np.float64)
    early_out = np.zeros((b_cnt, 3), dtype=np.float64)
    f_out = np.zeros((b_cnt, 3, n_t), dtype=np.float64)
    cdf_out = np.zeros((b_cnt, 3, n_t), dtype=np.float64)
    sf_out = np.zeros((b_cnt, 3, n_t), dtype=np.float64)
    haz_out = np.zeros((b_cnt, 3, n_t), dtype=np.float64)

    if model_name == "context_neural_smm":
        h_dim = 78
        idx = 0
        w1 = theta_np[idx : idx + 8 * h_dim].reshape(8, h_dim); idx += 8 * h_dim
        b1 = theta_np[idx : idx + h_dim]; idx += h_dim
        w2 = theta_np[idx : idx + h_dim]; idx += h_dim
        b2 = float(theta_np[idx])
        # Match tail-bin semantics of Volterra solver: cap age features at horizon 12.0
        a_eff = np.minimum(tau, 12.0)
        a_lin = a_eff / 3.0
        a_log = np.log1p(a_eff)
        oh = np.eye(3, dtype=np.float64)
        idx_early = int(round(EARLY_EXIT_TAU / dt_e))
        for ci in range(b_cnt):
            c3 = ctx_batch[ci]
            for s in range(3):
                feat = np.column_stack(
                    [
                        np.broadcast_to(oh[s], (n_t, 3)),
                        np.broadcast_to(c3, (n_t, 3)),
                        a_lin,
                        a_log,
                    ]
                )
                pre = np.tanh(feat @ w1 + b1) @ w2 + b2
                haz = np.log1p(np.exp(np.clip(pre, -40.0, 40.0)))
                haz = np.where(pre > 40.0, pre, haz)
                # Cumulative hazard via trapezoid integration
                cum_h = np.concatenate([[0.0], np.cumsum(0.5 * (haz[:-1] + haz[1:]) * dt_e)])
                sf = np.exp(-np.clip(cum_h, 0.0, 700.0))
                cdf = 1.0 - sf
                f = haz * sf
                # Tail continuation beyond tau[-1]=40 using final constant hazard haz[-1]
                h_end = max(float(haz[-1]), 1e-12)
                s_end = float(sf[-1])
                mean_s = float(_TRAPZ(sf, tau)) + s_end / h_end
                m2_s = 2.0 * (float(_TRAPZ(tau * sf, tau)) + s_end * (tau[-1] / h_end + 1.0 / (h_end**2)))
                var_s = max(m2_s - mean_s**2, 1e-12)
                means_out[ci, s] = mean_s
                shapes_out[ci, s] = (mean_s**2) / var_s
                early_out[ci, s] = float(cdf[idx_early])
                f_out[ci, s] = f
                cdf_out[ci, s] = cdf
                sf_out[ci, s] = sf
                haz_out[ci, s] = haz
        return {
            "mean": means_out,
            "shape": shapes_out,
            "early": early_out,
            "f": f_out,
            "cdf": cdf_out,
            "sf": sf_out,
            "haz": haz_out,
        }

    # DRN models (exact closed-form Erlang mixture moments, densities, CDFs, survival!)
    th_j = jnp.asarray(theta_np, dtype=jnp.float64)
    c_j = jnp.asarray(ctx_batch, dtype=jnp.float64)
    rates_b, alphas_b = jax.vmap(lambda c3: drn_clock_params_from_theta(model_name, th_j, c3))(c_j)
    rates_np = np.asarray(rates_b, dtype=np.float64)   # (B, 3)
    alphas_np = np.asarray(alphas_b, dtype=np.float64)  # (B, 3, 16)
    # Note: alphas_np[..., j] is weight on (K_CAP - j) stages -> reverse to get weights on k = 1..K_CAP
    w_k = alphas_np[..., ::-1]  # (B, 3, 16)
    ks = np.arange(1, K_CAP + 1, dtype=np.float64)

    for ci in range(b_cnt):
        for s in range(3):
            r = float(rates_np[ci, s])
            ws = w_k[ci, s]
            k_bar = float(ws @ ks)
            var_k = float(ws @ (ks**2) - k_bar**2)
            means_out[ci, s] = k_bar / r
            shapes_out[ci, s] = (k_bar**2) / max(k_bar + var_k, 1e-12)
            # Vectorized Erlang pdf/cdf/sf over k = 1..16
            sc = 1.0 / r
            # Early exit at EARLY_EXIT_TAU
            early_out[ci, s] = float(ws @ erlang.cdf(EARLY_EXIT_TAU, a=ks, scale=sc))
            # Curves on tau
            # Use gamma/Poisson exact formulas for speed!
            # For Erlang(k, r): f_k(t) = r * e^{-rt} (rt)^{k-1} / (k-1)!, S_k(t) = e^{-rt} sum_{m=0}^{k-1} (rt)^m / m!
            rt = r * tau  # (n_t,)
            # Compute Poisson probabilities p_m(t) = e^{-rt} (rt)^m / m! for m = 0..15 stably in log space
            m_idx = np.arange(K_CAP, dtype=np.float64)[:, None]  # (16, 1)
            from scipy.special import gammaln

            log_rt = np.log(np.maximum(rt[None, :], 1e-300))
            log_pois = np.where(
                rt[None, :] <= 0.0,
                np.where(m_idx == 0.0, 0.0, -np.inf),
                m_idx * log_rt - rt[None, :] - gammaln(m_idx + 1.0),
            )
            pois = np.exp(np.clip(log_pois, -700.0, 0.0))  # (16, n_t)
            # f(t) = r * sum_{k=1..16} w_k * pois[k-1]
            f_val = r * (ws @ pois)
            # S(t) = sum_{k=1..16} w_k * sum_{m=0}^{k-1} pois[m] = sum_{m=0..15} tail_w[m] * pois[m]
            tail_w = np.cumsum(ws[::-1])[::-1]  # tail_w[m] = P(N > m) = sum_{k=m+1..16} w_k
            sf_val = np.clip(tail_w @ pois, 0.0, 1.0)
            cdf_val = 1.0 - sf_val
            f_out[ci, s] = f_val
            sf_out[ci, s] = sf_val
            cdf_out[ci, s] = cdf_val
            haz_out[ci, s] = f_val / np.maximum(sf_val, 1e-300)

    return {
        "mean": means_out,
        "shape": shapes_out,
        "early": early_out,
        "f": f_out,
        "cdf": cdf_out,
        "sf": sf_out,
        "haz": haz_out,
    }


# ---------------------------------------------------------------------------
# Fitting & Evaluation Helpers
# ---------------------------------------------------------------------------
def fit_single_model_one_seed(
    model_name: str,
    tr_ctx_j: jnp.ndarray,
    va_ctx_j: jnp.ndarray,
    tr_counts_j: jnp.ndarray,
    va_counts_j: jnp.ndarray,
    reg_grid: tuple[float, ...],
    pred_fn,
    *,
    maxiter: int = 250,
    start_seeds: tuple[int, ...] = START_SEEDS,
) -> dict:
    """Fit model with L-BFGS-B multistart; select (reg, start) strictly by validation NLL."""
    tr_total = float(jnp.sum(tr_counts_j))
    va_total = float(jnp.sum(va_counts_j))

    @jax.jit
    def val_nll_fn(theta):
        p = pred_fn(theta, va_ctx_j)
        return -jnp.sum(va_counts_j * jnp.log(jnp.maximum(p, 1e-15))) / va_total

    @jax.jit
    def tr_vg_fn(theta, reg_val):
        def loss(th):
            p = pred_fn(th, tr_ctx_j)
            nll = -jnp.sum(tr_counts_j * jnp.log(jnp.maximum(p, 1e-15))) / tr_total
            return nll + reg_val * jnp.mean(th**2)
        return jax.value_and_grad(loss)(theta)

    # Warmup JIT
    w_dummy = jnp.asarray(init_model_params(model_name, start_seeds[0]), dtype=jnp.float64)
    tr_vg_fn(w_dummy, jnp.array(reg_grid[0], dtype=jnp.float64))[1].block_until_ready()
    val_nll_fn(w_dummy).block_until_ready()

    t0 = perf_counter()
    best = None
    reg_diagnostics = {}
    for reg_v in reg_grid:
        reg_j = jnp.array(reg_v, dtype=jnp.float64)
        best_for_reg = None
        for s_seed in start_seeds:
            w0 = init_model_params(model_name, s_seed)

            def _obj(z):
                val, grad = tr_vg_fn(jnp.asarray(z, dtype=jnp.float64), reg_j)
                v_f = float(val)
                g_np = np.asarray(grad, dtype=np.float64)
                if not (np.isfinite(v_f) and np.all(np.isfinite(g_np))):
                    return 1e6, np.zeros_like(z)
                return v_f, g_np

            res = minimize(
                _obj,
                w0,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": maxiter, "ftol": 1e-11, "gtol": 1e-7, "maxls": 35},
            )
            vn = float(val_nll_fn(jnp.asarray(res.x, dtype=jnp.float64)))
            cand = {
                "reg": float(reg_v),
                "start_seed": int(s_seed),
                "train_obj": float(res.fun),
                "val_nll": vn,
                "nit": int(res.nit),
                "theta": res.x.copy(),
            }
            if best_for_reg is None or cand["val_nll"] < best_for_reg["val_nll"]:
                best_for_reg = cand
        reg_diagnostics[str(reg_v)] = {
            "val_nll": best_for_reg["val_nll"],
            "train_obj": best_for_reg["train_obj"],
            "nit": best_for_reg["nit"],
        }
        if best is None or best_for_reg["val_nll"] < best["val_nll"]:
            best = best_for_reg

    elapsed = perf_counter() - t0
    best["seconds"] = float(elapsed)
    best["reg_diagnostics"] = reg_diagnostics
    return best


def evaluate_fit(
    model_name: str,
    theta: np.ndarray,
    pred_fn,
    te_ctx: np.ndarray,
    te_truth_probs: np.ndarray,
    te_true_laws: list[dict[str, np.ndarray]],
    regime: str,
    offgrid_true: dict[str, np.ndarray],
) -> dict:
    """Compute all test forecasting, distribution-recovery, and off-grid interaction metrics."""
    pred_p = np.asarray(pred_fn(jnp.asarray(theta, dtype=jnp.float64), jnp.asarray(te_ctx, dtype=jnp.float64)))
    pred_p = np.clip(pred_p, 1e-15, 1.0)
    pred_p = pred_p / pred_p.sum(axis=-1, keepdims=True)
    occ_kl = float(
        np.sum(
            te_truth_probs * (np.log(np.maximum(te_truth_probs, 1e-30)) - np.log(np.maximum(pred_p, 1e-30))),
            axis=-1,
        ).mean()
    )
    prob_rmse = float(np.sqrt(np.mean((pred_p - te_truth_probs) ** 2)))
    out = {
        "test_occ_kl": occ_kl,
        "test_prob_rmse": prob_rmse,
    }
    if model_name == "context_latent_ode":
        return out

    # Evaluate learned waiting-time laws on all 25 unseen test contexts
    learned = eval_learned_law_curves(model_name, theta, te_ctx, EVAL_TAU)
    w1_norm = np.zeros((len(te_ctx), 3), dtype=np.float64)
    rel_m = np.zeros((len(te_ctx), 3), dtype=np.float64)
    rel_sh = np.zeros((len(te_ctx), 3), dtype=np.float64)
    ks_arr = np.zeros((len(te_ctx), 3), dtype=np.float64)
    haz_rmse = np.zeros((len(te_ctx), 3), dtype=np.float64)
    early_abs = np.zeros((len(te_ctx), 3), dtype=np.float64)

    for ci in range(len(te_ctx)):
        tr_l = te_true_laws[ci]
        for s in range(3):
            m_t = float(tr_l["mean"][s])
            sh_t = float(tr_l["shape"][s])
            cdf_t = tr_l["cdf"][s]
            cdf_l = learned["cdf"][ci, s]
            w1_val = float(_TRAPZ(np.abs(cdf_t - cdf_l), EVAL_TAU))
            w1_norm[ci, s] = w1_val / m_t
            rel_m[ci, s] = abs(float(learned["mean"][ci, s]) - m_t) / m_t
            rel_sh[ci, s] = abs(float(learned["shape"][ci, s]) - sh_t) / sh_t
            ks_arr[ci, s] = float(np.max(np.abs(cdf_t - cdf_l)))
            early_abs[ci, s] = abs(float(learned["early"][ci, s]) - float(tr_l["early"][s]))
            mask = tr_l["sf"][s] >= 0.05
            ht = tr_l["haz"][s][mask]
            hl = learned["haz"][ci, s][mask]
            num = float(_TRAPZ((hl - ht) ** 2, EVAL_TAU[mask]))
            den = max(float(_TRAPZ(ht**2, EVAL_TAU[mask])), 1e-12)
            haz_rmse[ci, s] = float(np.sqrt(num / den))

    out.update(
        {
            "e_dist": float(np.mean(w1_norm)),
            "e_dist_by_state": [float(np.mean(w1_norm[:, s])) for s in range(3)],
            "rel_mean_err": float(np.mean(rel_m)),
            "rel_mean_err_by_state": [float(np.mean(rel_m[:, s])) for s in range(3)],
            "rel_shape_err": float(np.mean(rel_sh)),
            "rel_shape_err_by_state": [float(np.mean(rel_sh[:, s])) for s in range(3)],
            "ks_dist": float(np.mean(ks_arr)),
            "rel_hazard_rmse": float(np.mean(haz_rmse)),
            "early_exit_mae": float(np.mean(early_abs)),
        }
    )

    # Off-grid interaction contrast D_uv at u_pm = v_pm = +-0.75, z = 0
    corners = np.array(
        [
            [OFFGRID_UV, OFFGRID_UV, 0.0],
            [OFFGRID_UV, -OFFGRID_UV, 0.0],
            [-OFFGRID_UV, OFFGRID_UV, 0.0],
            [-OFFGRID_UV, -OFFGRID_UV, 0.0],
        ],
        dtype=np.float64,
    )
    signs = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
    c_l = eval_learned_law_curves(model_name, theta, corners, EVAL_TAU)
    duv_logm = signs @ np.log(np.maximum(c_l["mean"], 1e-12))  # (3,)
    duv_early = signs @ c_l["early"]  # (3,)
    duv_shape = signs @ c_l["shape"]  # (3,)

    t_logm = offgrid_true["duv_logm"]
    t_early = offgrid_true["duv_early"]
    t_shape = offgrid_true["duv_shape"]
    out.update(
        {
            "duv_logm": duv_logm.tolist(),
            "duv_logm_mae": float(np.mean(np.abs(duv_logm - t_logm))),
            "duv_logm_rel_err": float(np.mean(np.abs(duv_logm - t_logm) / np.abs(t_logm))),
            "duv_logm_signs_all_correct": int(
                np.all((np.abs(duv_logm) > 1e-6) & (np.sign(duv_logm) == np.sign(t_logm)))
            ),
            "duv_early": duv_early.tolist(),
            "duv_early_mae": float(np.mean(np.abs(duv_early - t_early))),
            "duv_early_signs_all_correct": int(
                np.all((np.abs(duv_early) > 1e-6) & (np.sign(duv_early) == np.sign(t_early)))
            ),
            "duv_shape": duv_shape.tolist(),
            "duv_shape_mae": float(np.mean(np.abs(duv_shape - t_shape))),
        }
    )
    return out


def compute_response_surfaces(model_name: str, theta: np.ndarray) -> dict[str, list]:
    """Evaluate learned (mean, shape, early_exit) on 21x21 (u, v) grid at z = 0."""
    uu, vv = np.meshgrid(SURF_GRID, SURF_GRID, indexing="ij")
    pts = np.column_stack([uu.ravel(), vv.ravel(), np.zeros(uu.size, dtype=np.float64)])
    res = eval_learned_law_curves(model_name, theta, pts, EVAL_TAU)
    return {
        "mean": res["mean"].T.reshape(3, len(SURF_GRID), len(SURF_GRID)).tolist(),
        "shape": res["shape"].T.reshape(3, len(SURF_GRID), len(SURF_GRID)).tolist(),
        "early": res["early"].T.reshape(3, len(SURF_GRID), len(SURF_GRID)).tolist(),
    }


def compute_true_offgrid_and_surfaces(regime: str) -> tuple[dict, dict]:
    corners = [
        (OFFGRID_UV, OFFGRID_UV, 0.0),
        (OFFGRID_UV, -OFFGRID_UV, 0.0),
        (-OFFGRID_UV, OFFGRID_UV, 0.0),
        (-OFFGRID_UV, -OFFGRID_UV, 0.0),
    ]
    signs = [1.0, -1.0, -1.0, 1.0]
    duv_logm = np.zeros(3)
    duv_early = np.zeros(3)
    duv_shape = np.zeros(3)
    for (u, v, z), sg in zip(corners, signs):
        lc = true_law_curves(u, v, z, regime, np.array([0.0, EARLY_EXIT_TAU]))
        duv_logm += sg * np.log(lc["mean"])
        duv_early += sg * lc["early"]
        duv_shape += sg * lc["shape"]
    offgrid_true = {
        "duv_logm": duv_logm,
        "duv_early": duv_early,
        "duv_shape": duv_shape,
    }

    uu, vv = np.meshgrid(SURF_GRID, SURF_GRID, indexing="ij")
    n_g = len(SURF_GRID)
    m_s = np.zeros((3, n_g, n_g))
    sh_s = np.zeros((3, n_g, n_g))
    fe_s = np.zeros((3, n_g, n_g))
    for i in range(n_g):
        for j in range(n_g):
            lc = true_law_curves(float(uu[i, j]), float(vv[i, j]), 0.0, regime, np.array([0.0, EARLY_EXIT_TAU]))
            m_s[:, i, j] = lc["mean"]
            sh_s[:, i, j] = lc["shape"]
            fe_s[:, i, j] = lc["early"]
    surf_true = {"mean": m_s.tolist(), "shape": sh_s.tolist(), "early": fe_s.tolist()}
    return offgrid_true, surf_true


# ---------------------------------------------------------------------------
# Diagnostics: Identifiability, LN Quadrature Convergence, SMM Oracle & Grid Check
# ---------------------------------------------------------------------------
def compute_pilot_diagnostics(contexts: np.ndarray, tr_idx: np.ndarray, te_idx: np.ndarray) -> dict:
    """Compute exact 9-param oracle Jacobian diagnostics, LN convergence, and SMM oracle convergence."""
    # 1. 3-component oracle Jacobian rank & conditioning across all 75 training contexts
    def oracle_probs_from_phi(phi9):
        means = jnp.exp(jnp.clip(phi9[:3], -4.0, 4.0))
        l_free = jnp.clip(phi9[3:].reshape(3, 2), -10.0, 10.0)
        logits3 = jnp.concatenate([jnp.zeros((3, 1), dtype=jnp.float64), l_free], axis=-1)
        w3 = jax.nn.softmax(logits3, axis=-1)
        k_vec = jnp.array([2.0, 6.0, 12.0], dtype=jnp.float64)
        lam = (w3 @ k_vec) / means
        alphas = jnp.zeros((3, K_CAP), dtype=jnp.float64)
        alphas = alphas.at[:, K_CAP - 2].set(w3[:, 0])
        alphas = alphas.at[:, K_CAP - 6].set(w3[:, 1])
        alphas = alphas.at[:, K_CAP - 12].set(w3[:, 2])
        return drn_probs_one_context_jax(lam, alphas)

    jac_fn = jax.jit(jax.jacfwd(oracle_probs_from_phi))
    ranks, conds, smins, fisher_conds = [], [], [], []
    for idx in tr_idx:
        u, v, z = contexts[idx]
        mm, ww, _ = true_clock_params(u, v, z)
        l_free = np.stack([np.log(ww[:, 1] / ww[:, 0]), np.log(ww[:, 2] / ww[:, 0])], axis=-1).ravel()
        phi_true = np.concatenate([np.log(mm), l_free])
        J_full = np.asarray(jac_fn(jnp.asarray(phi_true)))
        p_true = np.asarray(oracle_probs_from_phi(jnp.asarray(phi_true)))
        sv = np.linalg.svd(J_full[:, :, :2, :].reshape(-1, 9), compute_uv=False)
        ranks.append(int(np.sum(sv > 1e-10)))
        smins.append(float(sv[-1]))
        conds.append(float(sv[0] / max(sv[-1], 1e-30)))
        J_flat = J_full.reshape(-1, 9)
        F_mat = float(CELLS_PER_PREP_TIME) * (J_flat.T @ (J_flat / p_true.reshape(-1)[:, None]))
        feig = np.linalg.eigvalsh(F_mat)
        fisher_conds.append(float(feig[-1] / max(feig[0], 1e-30)))

    # Noiseless oracle MLE on 10 diverse training contexts
    @jax.jit
    def kl_vg(phi, p_targ):
        def kl(ph):
            p = oracle_probs_from_phi(ph)
            return jnp.sum(p_targ * (jnp.log(jnp.maximum(p_targ, 1e-30)) - jnp.log(jnp.maximum(p, 1e-30)))) / 24.0
        return jax.value_and_grad(kl)(phi)

    oracle_merrs, oracle_werrs, oracle_kls = [], [], []
    for ci in tr_idx[::8]:
        u, v, z = contexts[ci]
        mm, ww, _ = true_clock_params(u, v, z)
        l_free = np.stack([np.log(ww[:, 1] / ww[:, 0]), np.log(ww[:, 2] / ww[:, 0])], axis=-1).ravel()
        phi_true = np.concatenate([np.log(mm), l_free])
        p_targ = oracle_probs_from_phi(jnp.asarray(phi_true))
        best = None
        for s in (0, 1):
            rng = np.random.default_rng(1000 * s + int(ci))
            phi0 = rng.normal(0.0, 0.25, size=9)
            res = minimize(
                lambda x: (lambda val, g: (float(val), np.asarray(g, float)))(*kl_vg(jnp.asarray(x), p_targ)),
                phi0,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 500, "ftol": 1e-15, "gtol": 1e-11},
            )
            if best is None or res.fun < best.fun:
                best = res
        ph = best.x
        m_hat = np.exp(ph[:3])
        l3 = np.concatenate([np.zeros((3, 1)), ph[3:].reshape(3, 2)], axis=-1)
        l3 -= l3.max(axis=-1, keepdims=True)
        w_hat = np.exp(l3) / np.exp(l3).sum(axis=-1, keepdims=True)
        oracle_kls.append(float(best.fun))
        oracle_merrs.append(float(np.max(np.abs(m_hat - mm) / mm)))
        oracle_werrs.append(float(np.max(np.abs(w_hat - ww))))

    # 2. Lognormal renewal quadrature grid-refinement check on 10 diverse contexts
    probe_cs = contexts[np.linspace(0, 124, 10, dtype=int)]
    p60 = np.stack([lognormal_renewal_one_context(u, v, z, 60) for u, v, z in probe_cs])
    p120 = np.stack([lognormal_renewal_one_context(u, v, z, 120) for u, v, z in probe_cs])
    p240 = np.stack([lognormal_renewal_one_context(u, v, z, 240) for u, v, z in probe_cs])

    # 3. Exact-hazard Volterra discretization check across all 25 test contexts
    smm_oracle = {}
    for fam in REGIMES:
        smm_oracle[fam] = {}
        for dt in (0.10, 0.05, 0.025):
            n_steps = int(round(12.0 / dt))
            n_age = n_steps + 1
            sample_idx = np.rint(OBS_TIMES / dt).astype(int) - 1
            a_edges = np.arange(n_age + 1, dtype=np.float64) * dt
            kls = []
            for idx in te_idx:
                u, v, z = contexts[idx]
                _, ww, ll = true_clock_params(u, v, z)
                if fam == "mixed_erlang":
                    p_true = mixed_erlang_exact_probs_scipy(u, v, z)
                    sf = np.zeros((3, n_age + 1))
                    for i in range(3):
                        for j, kj in enumerate(COMP_K):
                            sf[i] += ww[i, j] * erlang.sf(a_edges, a=int(kj), scale=1.0 / ll[i])
                else:
                    p_true = lognormal_renewal_one_context(u, v, z, 120)
                    sf = (1.0 - lognormal_cdf_vec(a_edges, ww, ll)).T
                sf = np.maximum(sf, 1e-300)
                q = np.clip(1.0 - sf[:, 1:] / sf[:, :-1], 0.0, 1.0)
                st = np.zeros((2, 3, n_age), dtype=np.float64)
                st[0, 0, 0] = 1.0
                st[1, 1, 0] = 1.0
                occ_list = []
                for _ in range(n_steps):
                    exits = np.sum(st * q[None, :, :], axis=-1)
                    surv = st * (1.0 - q[None, :, :])
                    nxt = np.zeros_like(st)
                    nxt[:, :, 1:] = surv[:, :, :-1]
                    nxt[:, :, -1] += surv[:, :, -1]
                    nxt[:, :, 0] += exits @ R_MAT.T
                    st = nxt
                    occ_list.append(np.sum(st, axis=-1))
                p_vol = np.transpose(np.stack(occ_list)[sample_idx], (1, 0, 2))
                p_vol = np.clip(p_vol, 1e-15, 1.0)
                p_vol /= p_vol.sum(axis=-1, keepdims=True)
                kl = float(np.sum(p_true * (np.log(p_true) - np.log(p_vol)), axis=-1).mean())
                kls.append(kl)
            smm_oracle[fam][str(dt)] = {
                "n_age": n_age,
                "mean_test_kl": float(np.mean(kls)),
                "max_test_kl": float(np.max(kls)),
            }

    return {
        "oracle_jacobian_75_train": {
            "n_params_per_context": 9,
            "n_independent_obs_per_context": 48,
            "min_rank": int(min(ranks)),
            "max_rank": int(max(ranks)),
            "sigma_min_min": float(min(smins)),
            "sigma_min_median": float(np.median(smins)),
            "sigma_min_max": float(max(smins)),
            "cond_J_min": float(min(conds)),
            "cond_J_median": float(np.median(conds)),
            "cond_J_max": float(max(conds)),
            "cond_Fisher_min": float(min(fisher_conds)),
            "cond_Fisher_median": float(np.median(fisher_conds)),
            "cond_Fisher_max": float(max(fisher_conds)),
        },
        "noiseless_oracle_mle_10_train": {
            "max_final_kl": float(max(oracle_kls)),
            "max_rel_mean_err": float(max(oracle_merrs)),
            "max_weight_err": float(max(oracle_werrs)),
        },
        "lognormal_quadrature_convergence": {
            "production_bins_per_unit": 120,
            "max_abs_diff_60_vs_240": float(np.max(np.abs(p60 - p240))),
            "max_abs_diff_120_vs_240": float(np.max(np.abs(p120 - p240))),
            "mean_kl_240_vs_120": float(np.sum(p240 * (np.log(p240) - np.log(p120)), axis=-1).mean()),
        },
        "smm_exact_hazard_oracle_25_test": smm_oracle,
    }


# ---------------------------------------------------------------------------
# Sharded Execution (1 Seed x 1 Regime per Worker) + Merge
# ---------------------------------------------------------------------------
def run_one_seed_regime(
    regime: str,
    seed: int,
    models: tuple[str, ...],
    reg_grid: tuple[float, ...],
    truth_probs_all: np.ndarray,
    *,
    smm_dt: float = 0.05,
    maxiter: int = 250,
    start_seeds: tuple[int, ...] = START_SEEDS,
    save_surfaces: bool = True,
) -> dict:
    contexts, _, tr_idx, va_idx, te_idx = build_partition()
    tr_ctx = contexts[tr_idx]
    va_ctx = contexts[va_idx]
    te_ctx = contexts[te_idx]
    tr_ctx_j = jnp.asarray(tr_ctx, dtype=jnp.float64)
    va_ctx_j = jnp.asarray(va_ctx, dtype=jnp.float64)

    counts_all = draw_snapshot_counts(truth_probs_all, seed, regime)
    tr_counts_j = jnp.asarray(counts_all[tr_idx], dtype=jnp.float64)
    va_counts_j = jnp.asarray(counts_all[va_idx], dtype=jnp.float64)
    te_truth_probs = truth_probs_all[te_idx]

    te_true_laws = [true_law_curves(u, v, z, regime, EVAL_TAU) for u, v, z in te_ctx]
    offgrid_true, _ = compute_true_offgrid_and_surfaces(regime)

    out_models = {}
    for m_name in models:
        m_reg_grid = reg_grid if reg_grid is not None else (VAL_SELECTED_REG[regime][m_name],)
        pred_fn = build_predictor(m_name, smm_dt=smm_dt)
        fit = fit_single_model_one_seed(
            m_name,
            tr_ctx_j,
            va_ctx_j,
            tr_counts_j,
            va_counts_j,
            m_reg_grid,
            pred_fn,
            maxiter=maxiter,
            start_seeds=start_seeds,
        )
        metrics = evaluate_fit(
            m_name,
            fit["theta"],
            pred_fn,
            te_ctx,
            te_truth_probs,
            te_true_laws,
            regime,
            offgrid_true,
        )
        entry = {
            "n_params": model_param_count(m_name),
            "selected_reg": fit["reg"],
            "selected_start": fit["start_seed"],
            "val_nll": fit["val_nll"],
            "train_obj": fit["train_obj"],
            "nit": fit["nit"],
            "seconds": fit["seconds"],
            "reg_diagnostics": fit["reg_diagnostics"],
            "metrics": metrics,
        }
        if save_surfaces and m_name != "context_latent_ode":
            entry["surfaces"] = compute_response_surfaces(m_name, fit["theta"])
        out_models[m_name] = entry
        msg = f"[{regime[:2]}|s{seed}] {m_name:28s} | reg={fit['reg']:.0e} | val={fit['val_nll']:.5f} | teKL={metrics['test_occ_kl']:.5f}"
        if "e_dist" in metrics:
            msg += (
                f" | Edist={metrics['e_dist']:.4f} | meanE={metrics['rel_mean_err']*100:.2f}%"
                f" | DuvL={[round(x, 2) for x in metrics['duv_logm']]} | {fit['seconds']:.1f}s"
            )
        else:
            msg += f" | {fit['seconds']:.1f}s"
        print(msg, flush=True)

    return {
        "regime": regime,
        "seed": int(seed),
        "smm_dt": float(smm_dt),
        "models": out_models,
    }


def summarize_array(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "median": float(np.median(a)),
        "q25": float(np.percentile(a, 25)),
        "q75": float(np.percentile(a, 75)),
        "mean": float(np.mean(a)),
        "sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def paired_ci95(diffs: list[float]) -> dict[str, float]:
    a = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(2026)
    boots = np.median(rng.choice(a, size=(4000, len(a)), replace=True), axis=1)
    return {
        "median_diff": float(np.median(a)),
        "ci95_lo": float(np.percentile(boots, 2.5)),
        "ci95_hi": float(np.percentile(boots, 97.5)),
        "n_improved": int(np.sum(a < 0.0)),
        "n_total": int(len(a)),
    }


def merge_parts(part_dir: Path, out_path: Path, *, smm_refine_dir: Path | None = None) -> dict:
    contexts, _, tr_idx, va_idx, te_idx = build_partition()
    diagnostics = compute_pilot_diagnostics(contexts, tr_idx, te_idx)

    regimes_out = {}
    for regime in REGIMES:
        offgrid_true, surf_true = compute_true_offgrid_and_surfaces(regime)
        seed_runs = []
        for s in SEEDS:
            combined_p = part_dir / f"{regime}_seed{s}.json"
            if combined_p.exists():
                seed_runs.append(json.loads(combined_p.read_text(encoding="utf-8")))
            else:
                merged_models = {}
                for m_name in MODELS_ALL:
                    mp_file = part_dir / f"{regime}_seed{s}_{m_name}.json"
                    if not mp_file.exists():
                        raise FileNotFoundError(f"Missing part file: {mp_file}")
                    mp_data = json.loads(mp_file.read_text(encoding="utf-8"))
                    merged_models[m_name] = mp_data["models"][m_name]
                seed_runs.append({"regime": regime, "seed": int(s), "models": merged_models})

        # Aggregate per-model summaries across the 10 seeds
        models_summary = {}
        surfaces_summary = {}
        for m_name in MODELS_ALL:
            per_seed_records = []
            for sr in seed_runs:
                e = sr["models"][m_name]
                rec = {
                    "seed": sr["seed"],
                    "selected_reg": e["selected_reg"],
                    "val_nll": e["val_nll"],
                    "seconds": e["seconds"],
                    **e["metrics"],
                }
                per_seed_records.append(rec)

            summ = {
                "n_params": model_param_count(m_name),
                "test_occ_kl": summarize_array([r["test_occ_kl"] for r in per_seed_records]),
                "test_prob_rmse": summarize_array([r["test_prob_rmse"] for r in per_seed_records]),
                "val_nll": summarize_array([r["val_nll"] for r in per_seed_records]),
                "seconds": summarize_array([r["seconds"] for r in per_seed_records]),
                "per_seed": per_seed_records,
            }
            if m_name != "context_latent_ode":
                for k in (
                    "e_dist",
                    "rel_mean_err",
                    "rel_shape_err",
                    "ks_dist",
                    "rel_hazard_rmse",
                    "early_exit_mae",
                    "duv_logm_mae",
                    "duv_logm_rel_err",
                    "duv_early_mae",
                    "duv_shape_mae",
                ):
                    summ[k] = summarize_array([r[k] for r in per_seed_records])
                summ["e_dist_by_state"] = [
                    summarize_array([r["e_dist_by_state"][i] for r in per_seed_records]) for i in range(3)
                ]
                summ["rel_mean_err_by_state"] = [
                    summarize_array([r["rel_mean_err_by_state"][i] for r in per_seed_records]) for i in range(3)
                ]
                summ["duv_logm_by_state"] = [
                    summarize_array([r["duv_logm"][i] for r in per_seed_records]) for i in range(3)
                ]
                summ["duv_early_by_state"] = [
                    summarize_array([r["duv_early"][i] for r in per_seed_records]) for i in range(3)
                ]
                t_logm_arr = np.asarray(offgrid_true["duv_logm"], dtype=np.float64)
                t_early_arr = np.asarray(offgrid_true["duv_early"], dtype=np.float64)
                summ["duv_logm_signs_all_correct_count"] = int(
                    sum(
                        int(np.all((np.abs(np.asarray(r["duv_logm"])) > 1e-6) & (np.sign(np.asarray(r["duv_logm"])) == np.sign(t_logm_arr))))
                        for r in per_seed_records
                    )
                )
                summ["duv_early_signs_all_correct_count"] = int(
                    sum(
                        int(np.all((np.abs(np.asarray(r["duv_early"])) > 1e-6) & (np.sign(np.asarray(r["duv_early"])) == np.sign(t_early_arr))))
                        for r in per_seed_records
                    )
                )

                # Median learned surface & median abs error surface on 21x21 grid
                if "surfaces" in seed_runs[0]["models"][m_name]:
                    m_stack = np.stack([sr["models"][m_name]["surfaces"]["mean"] for sr in seed_runs], axis=0)
                    sh_stack = np.stack([sr["models"][m_name]["surfaces"]["shape"] for sr in seed_runs], axis=0)
                    fe_stack = np.stack([sr["models"][m_name]["surfaces"]["early"] for sr in seed_runs], axis=0)
                    m_med = np.median(m_stack, axis=0)
                    sh_med = np.median(sh_stack, axis=0)
                    fe_med = np.median(fe_stack, axis=0)
                    surfaces_summary[m_name] = {
                        "mean_median": np.round(m_med, 5).tolist(),
                        "mean_abs_err": np.round(np.abs(m_med - np.asarray(surf_true["mean"])), 5).tolist(),
                        "shape_median": np.round(sh_med, 5).tolist(),
                        "shape_abs_err": np.round(np.abs(sh_med - np.asarray(surf_true["shape"])), 5).tolist(),
                        "early_median": np.round(fe_med, 5).tolist(),
                        "early_abs_err": np.round(np.abs(fe_med - np.asarray(surf_true["early"])), 5).tolist(),
                    }
            models_summary[m_name] = summ

        # Paired comparisons: neural_mixture_drn minus each baseline
        paired_vs_proposed = {}
        prop_recs = models_summary["neural_mixture_drn"]["per_seed"]
        for m_name in MODELS_ALL:
            if m_name == "neural_mixture_drn":
                continue
            b_recs = models_summary[m_name]["per_seed"]
            comp = {
                "test_occ_kl": paired_ci95([p["test_occ_kl"] - b["test_occ_kl"] for p, b in zip(prop_recs, b_recs)]),
            }
            if m_name != "context_latent_ode":
                for k in ("e_dist", "rel_mean_err", "rel_shape_err", "ks_dist", "rel_hazard_rmse", "duv_logm_mae", "duv_early_mae"):
                    comp[k] = paired_ci95([p[k] - b[k] for p, b in zip(prop_recs, b_recs)])
            paired_vs_proposed[m_name] = comp

        # Optional SMM grid refinement verification (dt=0.025)
        smm_refinement = None
        if smm_refine_dir is not None and smm_refine_dir.exists():
            ref_files = sorted(smm_refine_dir.glob(f"{regime}_seed*_dt0.025.json"))
            if ref_files:
                ref_runs = [json.loads(p.read_text(encoding="utf-8")) for p in ref_files]
                r_recs = [
                    {"seed": rr["seed"], "seconds": rr["models"]["context_neural_smm"]["seconds"], **rr["models"]["context_neural_smm"]["metrics"]}
                    for rr in ref_runs
                ]
                smm_refinement = {
                    "dt": 0.025,
                    "n_age": 481,
                    "seeds": [r["seed"] for r in r_recs],
                    "test_occ_kl": summarize_array([r["test_occ_kl"] for r in r_recs]),
                    "e_dist": summarize_array([r["e_dist"] for r in r_recs]),
                    "duv_logm_mae": summarize_array([r["duv_logm_mae"] for r in r_recs]),
                    "duv_early_mae": summarize_array([r["duv_early_mae"] for r in r_recs]),
                    "seconds": summarize_array([r["seconds"] for r in r_recs]),
                    "per_seed": r_recs,
                }

        regimes_out[regime] = {
            "ground_truth_offgrid": {
                "uv_pm": OFFGRID_UV,
                "z": 0.0,
                "duv_logm": offgrid_true["duv_logm"].tolist(),
                "duv_early": offgrid_true["duv_early"].tolist(),
                "duv_shape": offgrid_true["duv_shape"].tolist(),
            },
            "models": models_summary,
            "paired_neural_mixture_drn_minus_baseline": paired_vs_proposed,
            "smm_grid_refinement_dt0025": smm_refinement,
            "surfaces_z0": {
                "grid": SURF_GRID.tolist(),
                "truth": {k: np.round(np.asarray(v), 5).tolist() for k, v in surf_true.items()},
                "models": surfaces_summary,
            },
        }

    payload = {
        "benchmark": "nonlinear_contextual_clocks",
        "protocol": {
            "routing_matrix": R_MAT.tolist(),
            "m0": M0.tolist(),
            "s_interaction": S_INT.tolist(),
            "beta": BETA.tolist(),
            "component_stages": COMP_K.tolist(),
            "grid_values": GRID_VALS.tolist(),
            "n_contexts_total": 125,
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "n_test": int(len(te_idx)),
            "partition_rule": "q = (a + 2b + 3d) mod 5; q=0 test, q=1 val, q in {2,3,4} train",
            "initial_preparations": ["A", "B"],
            "obs_times": OBS_TIMES.tolist(),
            "cells_per_prep_time": CELLS_PER_PREP_TIME,
            "total_train_cells": int(len(tr_idx) * 2 * len(OBS_TIMES) * CELLS_PER_PREP_TIME),
            "clock_cap_K": K_CAP,
            "seeds": list(SEEDS),
            "lbfgs_starts": list(START_SEEDS),
            "reg_grid_pilot_7": list(REG_GRID_PILOT),
            "reg_grid_val_selected": list(REG_GRID),
            "val_selected_reg_by_regime_model": VAL_SELECTED_REG,
            "reg_selection_note": (
                "Per-(regime, model) L2 penalties selected strictly on the 25 validation contexts "
                "over the 7-value pilot grid REG_GRID_PILOT and held fixed across all 10 seeds "
                "(neural_mean_shape_drn under lognormal_mixture selects the lower endpoint 1e-6)."
            ),
            "early_exit_tau": EARLY_EXIT_TAU,
            "smm_dt_primary": 0.05,
        },
        "pilot_diagnostics": diagnostics,
        "regimes": regimes_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nMerged archive written -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=REGIMES, default=None, help="Run a single regime (for sharding)")
    parser.add_argument("--seed", type=int, default=None, help="Run a single seed (for sharding)")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated subset of models")
    parser.add_argument("--reg-grid", type=str, default=None, help="Comma-separated L2 reg grid (default REG_GRID)")
    parser.add_argument("--starts", type=str, default=None, help="Comma-separated start seeds (default START_SEEDS)")
    parser.add_argument("--smm-dt", type=float, default=0.05, help="Age grid step for context_neural_smm")
    parser.add_argument("--maxiter", type=int, default=250, help="L-BFGS-B max iterations per start")
    parser.add_argument("--part-out", type=Path, default=None, help="Write single-seed-regime part JSON")
    parser.add_argument("--truth-cache", type=Path, default=None, help="Optional .npz cache for ground-truth probs")
    parser.add_argument("--build-truth-cache", type=Path, default=None, help="Precompute exact truth probs .npz and exit")
    parser.add_argument("--merge-parts", type=Path, default=None, help="Merge all part JSONs into OUT_PATH")
    parser.add_argument("--smm-refine-dir", type=Path, default=None, help="Optional dt=0.025 SMM refinement parts dir")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Final merged JSON path")
    args = parser.parse_args()

    contexts, _, tr_idx, va_idx, te_idx = build_partition()

    if args.build_truth_cache is not None:
        t0 = perf_counter()
        p_me = compute_all_ground_truth(contexts, "mixed_erlang")
        print(f"Computed mixed_erlang exact probs (125x2x12x3) in {perf_counter()-t0:.2f}s", flush=True)
        t1 = perf_counter()
        p_ln = compute_all_ground_truth(contexts, "lognormal_mixture", ln_bpu=120)
        print(f"Computed lognormal_mixture exact probs (bpu=120, 125x2x12x3) in {perf_counter()-t1:.2f}s", flush=True)
        args.build_truth_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.build_truth_cache, mixed_erlang=p_me, lognormal_mixture=p_ln)
        print(f"Saved truth cache -> {args.build_truth_cache}", flush=True)
        return

    if args.merge_parts is not None:
        merge_parts(args.merge_parts, args.out, smm_refine_dir=args.smm_refine_dir)
        return

    models = tuple(args.models.split(",")) if args.models else MODELS_ALL
    reg_grid = tuple(float(x) for x in args.reg_grid.split(",")) if args.reg_grid else None
    start_seeds = tuple(int(x) for x in args.starts.split(",")) if args.starts else START_SEEDS
    if args.regime is not None and args.seed is not None:
        if args.truth_cache is not None and args.truth_cache.exists():
            truth_all = np.load(args.truth_cache)[args.regime]
        else:
            truth_all = compute_all_ground_truth(contexts, args.regime, ln_bpu=120)
        res = run_one_seed_regime(
            args.regime,
            args.seed,
            models,
            reg_grid,
            truth_all,
            smm_dt=args.smm_dt,
            maxiter=args.maxiter,
            start_seeds=start_seeds,
        )
        if args.part_out is not None:
            args.part_out.parent.mkdir(parents=True, exist_ok=True)
            args.part_out.write_text(json.dumps(res) + "\n", encoding="utf-8")
            print(f"Saved part -> {args.part_out}", flush=True)
        return

    # Full sequential fallback (when invoked standalone without sharding)
    tmp_dir = Path("/tmp/drn_nonlinear_ctx_parts")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for regime in REGIMES:
        truth_all = compute_all_ground_truth(contexts, regime, ln_bpu=120)
        for seed in SEEDS:
            part_p = tmp_dir / f"{regime}_seed{seed}.json"
            if not part_p.exists():
                res = run_one_seed_regime(regime, seed, models, reg_grid, truth_all, smm_dt=args.smm_dt, maxiter=args.maxiter)
                part_p.write_text(json.dumps(res) + "\n", encoding="utf-8")
    merge_parts(tmp_dir, args.out)


if __name__ == "__main__":
    main()
