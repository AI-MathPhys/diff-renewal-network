"""Intervention-Aware Effective-Age & History-Conditioned Neural Semi-Markov Controls.

Tests whether extending the discrete-age Volterra semi-Markov baseline from wall-clock-age
hazard switching h(a; i, x, u(t)) to accumulated effective age

    a_eff(t) = a_eff(0) + integral_0^t r(i, x, u(s)) ds

and further to entry-context-conditioned effective age (tracking visit entry exposure u_entry)
closes the mid-visit intervention gap against continuous-time Conditional DRN (185 params).

Evaluates across the exact 10 paired seeds (301..310), 3-start L-BFGS-B, on BOTH:
  - Primary phase-type truth (dt = 0.05 and refined dt = 0.025)
  - Out-of-class lognormal-mixture truth (dt = 0.05 and refined dt = 0.025)

Also reports exact-hazard effective-age oracles (pure time-rescaling vs. entry-context +
time-rescaling) across dt in {0.125, 0.05, 0.025} to separate structural model bias from
discretization and finite-sample estimation error.

Outputs -> `results/archived/nmi_effective_age_smm.json`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import gamma as sp_gamma

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from diff_renewal.observations import multinomial_nll  # noqa: E402
from experiments.neural_clocks.run_volterra_convergence import (  # noqa: E402
    HORIZON,
    MAX_AGE,
    MEANS,
    TEST_PROTOCOLS,
    TEST_TIMES,
    TRAIN_PROTOCOLS,
    TRAIN_TIMES,
    build_plan,
    compute_metrics,
    summarize,
)

NM_ROOT = Path(os.environ.get("DRN_DATA_ROOT", str(ROOT.parent / "non-markovian-diffrax")))
OUT_PATH = ROOT / "results" / "archived" / "nmi_effective_age_smm.json"

# Exact lognormal-mixture constants from check_neural_lognormal.py for exact-hazard oracle
_LN_BETWEEN = 0.12
_LN_SIGMA2 = float(np.log((1.0 + 14.0 / 64.0) / (1.0 + _LN_BETWEEN)))
_LN_PROB = np.array([0.18, 0.82])
_LN_LOW = 1.0 - np.sqrt(_LN_BETWEEN * (1.0 - _LN_PROB) / _LN_PROB)
_LN_HIGH = 1.0 + np.sqrt(_LN_BETWEEN * _LN_PROB / (1.0 - _LN_PROB))
_LN_LOC = np.stack((_LN_LOW, _LN_HIGH), axis=1)


def _ln_sf(t_arr: np.ndarray, mean_v: float, trait: float, exp_v: float) -> np.ndarray:
    blend = (1.0 + trait * (1.0 - 0.5 * exp_v)) / 2.0
    mix = np.array([1.0 - blend, blend])[:, None] * np.stack((_LN_PROB, 1.0 - _LN_PROB), axis=1)
    z = np.asarray(t_arr, dtype=float) / mean_v
    logz = np.log(np.maximum(z, np.finfo(float).tiny))
    cdf = np.zeros_like(z, dtype=float)
    for loc, weight in zip(_LN_LOC.ravel(), mix.ravel()):
        if weight:
            cdf += weight * ndtr((logz - np.log(loc) + _LN_SIGMA2 / 2.0) / np.sqrt(_LN_SIGMA2))
    return np.clip(1.0 - cdf, 0.0, 1.0)


def _ph_sf(t_arr: np.ndarray, mean_v: float, trait: float, exp_v: float) -> np.ndarray:
    blend = (1.0 + trait * (1.0 - 0.5 * exp_v)) / 2.0
    r = 8.0 / mean_v  # baseline u=0 rate (effective age absorbs exp(0.4 * u))
    s_e = (1.0 / 7.0) * sp_gamma.sf(t_arr, a=2, scale=1.0 / r) + (6.0 / 7.0) * sp_gamma.sf(t_arr, a=9, scale=1.0 / r)
    s_l = (6.0 / 7.0) * sp_gamma.sf(t_arr, a=7, scale=1.0 / r) + (1.0 / 7.0) * sp_gamma.sf(t_arr, a=14, scale=1.0 / r)
    return np.clip((1.0 - blend) * s_e + blend * s_l, 0.0, 1.0)


def _unit_shift(surv: jnp.ndarray) -> jnp.ndarray:
    """Exact zero-diffusion integer shift by +1 bin (used when baseline speed r = 1.0)."""
    z = jnp.zeros_like(surv[..., :1])
    tail = surv[..., -2:-1] + surv[..., -1:]
    return jnp.concatenate([z, surv[..., :-2], tail], axis=-1)


def _semi_lagrangian_advance(surv: jnp.ndarray, shift_bins: jnp.ndarray) -> jnp.ndarray:
    """Mass-conserving, differentiable semi-Lagrangian shift along the last (effective-age) axis.

    `surv` has shape (..., n_age); `shift_bins` has broadcastable shape (..., 1) with values >= 0.
    Exact (zero diffusion) whenever shift_bins is an integer (e.g., baseline r = 1.0).
    """
    n_age = surv.shape[-1]
    s_clip = jnp.clip(shift_bins, 0.0, float(n_age - 1))
    k_lo = jnp.floor(s_clip).astype(jnp.int32)
    frac = s_clip - jnp.floor(s_clip)
    j_int = jnp.arange(n_age - 1, dtype=jnp.int32)  # (n_age - 1,)
    # Broadcast j_int over leading dims of k_lo: shape (..., n_age - 1)
    src0 = j_int - k_lo
    src1 = src0 - 1
    m0 = jnp.where((src0 >= 0) & (src0 < n_age), jnp.take_along_axis(surv, jnp.clip(src0, 0, n_age - 1), axis=-1), 0.0)
    m1 = jnp.where((src1 >= 0) & (src1 < n_age), jnp.take_along_axis(surv, jnp.clip(src1, 0, n_age - 1), axis=-1), 0.0)
    interior = (1.0 - frac) * m0 + frac * m1
    tot_mass = jnp.sum(surv, axis=-1, keepdims=True)
    tail = jnp.maximum(tot_mass - jnp.sum(interior, axis=-1, keepdims=True), 0.0)
    return jnp.concatenate([interior, tail], axis=-1)


def _init_age_vector(age_eff_bins: jnp.ndarray, n_age: int) -> jnp.ndarray:
    """Place unit mass at continuous effective-age bin `age_eff_bins` (scalar or broadcastable)."""
    k0 = jnp.clip(jnp.floor(age_eff_bins).astype(jnp.int32), 0, n_age - 1)
    k1 = jnp.minimum(k0 + 1, n_age - 1)
    frac = jnp.clip(age_eff_bins - jnp.floor(age_eff_bins), 0.0, 1.0)
    idx = jnp.arange(n_age, dtype=jnp.int32)
    return jnp.where(idx == k0, 1.0 - frac, 0.0) + jnp.where(idx == k1, frac, 0.0)


def make_effective_age_engine(dt: float, *, entry_context: bool = False):
    """Build parameter-matched Effective-Age Neural-SMM engine.

    - `entry_context=False` (`EffAge-Neural-SMM`, 180 params):
        Pure accumulated effective age a_eff(t) = a_eff(0) + int r_phi(i,x,u(s)) ds
        with baseline hazard MLP h_phi(a_eff; i, x) (6 -> 20 -> 1 = 161 params) and
        clock-speed multiplier MLP log r_phi(i, x, u=1) (4 -> 3 -> 1 = 19 params).
    - `entry_context=True` (`EffAge-EntryCtx-SMM`, 185 params):
        History-conditioned effective age tracking visit entry context u_entry in {0, 1}:
        hazard MLP h_phi(a_eff; i, x, u_entry) (7 -> 19 -> 1 = 172 params) plus
        clock-speed multiplier MLP log r_phi(i, x, u=1) (4 -> 2 -> 1 = 13 params).
    """
    # Use larger MAX_AGE_EFF = 9.0 so accelerated exposure (exp(0.4) ~ 1.49x over 4.5s) never clips!
    max_age_eff = 9.0
    n_age = int(round(max_age_eff / dt)) + 1
    age_grid = jnp.arange(n_age, dtype=jnp.float64) * dt
    eye3 = jnp.eye(3, dtype=jnp.float64)

    if not entry_context:
        n_in_h, hid_h = 6, 20  # [one_hot(3), trait, a/3, log1p(a)] -> 120+20+20+1 = 161
        n_in_r, hid_r = 4, 3   # [one_hot(3), trait] -> 12+3+3+1 = 19 -> total = 180
    else:
        n_in_h, hid_h = 7, 19  # [one_hot(3), trait, u_entry, a/3, log1p(a)] -> 133+19+19+1 = 172
        n_in_r, hid_r = 4, 2   # [one_hot(3), trait] -> 8+2+2+1 = 13 -> total = 185

    nw1_h = n_in_h * hid_h
    n_h_tot = nw1_h + hid_h + hid_h + 1
    nw1_r = n_in_r * hid_r
    n_r_tot = nw1_r + hid_r + hid_r + 1
    n_params = n_h_tot + n_r_tot

    def unpack_speed(theta: jnp.ndarray, trait: jnp.ndarray) -> jnp.ndarray:
        """Return clock-speed multiplier r(v, trait, u=1) > 0, shape (3,)."""
        tr = theta[n_h_tot:]
        w1 = tr[:nw1_r].reshape(n_in_r, hid_r)
        b1 = tr[nw1_r : nw1_r + hid_r]
        w2 = tr[nw1_r + hid_r : nw1_r + 2 * hid_r]
        b2 = tr[-1]
        inp = jnp.concatenate([eye3, jnp.full((3, 1), trait)], axis=1)  # (3, 4)
        log_r = jnp.tanh(inp @ w1 + b1[None, :]) @ w2 + b2
        return jnp.exp(jnp.clip(log_r, -2.0, 2.0))

    def eval_hazard_rate(theta: jnp.ndarray, trait: jnp.ndarray, u_entry: jnp.ndarray | None, a_pts: jnp.ndarray) -> jnp.ndarray:
        """Evaluate baseline effective-age hazard rate h(a_pts; v, trait[, u_entry]), shape (3, n_age)."""
        th = theta[:n_h_tot]
        w1 = th[:nw1_h].reshape(n_in_h, hid_h)
        b1 = th[nw1_h : nw1_h + hid_h]
        w2 = th[nw1_h + hid_h : nw1_h + 2 * hid_h]
        b2 = th[-1]
        if not entry_context:
            ctx = jnp.concatenate([eye3, jnp.full((3, 1), trait)], axis=1)  # (3, 4)
            h_ctx = ctx @ w1[:4] + b1[None, :]  # (3, H)
            h_age = (a_pts / 3.0)[:, :, None] * w1[4:5][None, :, :] + jnp.log1p(a_pts)[:, :, None] * w1[5:6][None, :, :]
        else:
            ctx = jnp.concatenate([eye3, jnp.full((3, 1), trait), jnp.full((3, 1), u_entry)], axis=1)  # (3, 5)
            h_ctx = ctx @ w1[:5] + b1[None, :]  # (3, H)
            h_age = (a_pts / 3.0)[:, :, None] * w1[5:6][None, :, :] + jnp.log1p(a_pts)[:, :, None] * w1[6:7][None, :, :]
        h_pre = jnp.tanh(h_ctx[:, None, :] + h_age)  # (3, A, H)
        return jax.nn.softplus(jnp.einsum("vah,h->va", h_pre, w2) + b2) + 1e-6

    def step_q_from_rate(theta: jnp.ndarray, trait: jnp.ndarray, u_entry: jnp.ndarray | None, r_mult: jnp.ndarray) -> jnp.ndarray:
        """Midpoint effective-age exit probability over [a_m, a_m + r_mult * dt], shape (3, n_age)."""
        da = r_mult[:, None] * dt  # (3, 1)
        a_mid = age_grid[None, :] + 0.5 * da  # (3, n_age)
        h_mid = eval_hazard_rate(theta, trait, u_entry, a_mid)
        return 1.0 - jnp.exp(-jnp.minimum(h_mid * da, 30.0))

    def propagate_eff_age_precomp(q_u0, q_u1, r1, init_exp, age_wall, exp_seq, sample_idx):
        r0 = jnp.ones((3,), dtype=jnp.float64)
        r_init = jnp.where(init_exp > 0.5, r1, r0)

        if not entry_context:
            st0 = jnp.zeros((3, 3, n_age), dtype=jnp.float64)
            for v in range(3):
                st0 = st0.at[v, v, :].set(_init_age_vector(age_wall * r_init[v] / dt, n_age))

            def step_fn(st, u_t):
                is_u1 = u_t > 0.5
                q = jnp.where(is_u1, q_u1, q_u0)
                ex = jnp.einsum("iva,va->iv", st, q)
                surv = st * (1.0 - q[None, :, :])
                nxt = jax.lax.cond(
                    is_u1,
                    lambda s: _semi_lagrangian_advance(s, r1[None, :, None]),
                    _unit_shift,
                    surv,
                )
                nxt = nxt.at[:, 1, 0].add(ex[:, 0])
                nxt = nxt.at[:, 2, 0].add(ex[:, 1])
                nxt = nxt.at[:, 0, 0].add(ex[:, 2])
                return nxt, jnp.sum(nxt, axis=-1)

            _, occ_all = jax.lax.scan(step_fn, st0, exp_seq)
            return occ_all[sample_idx]
        else:
            st0 = jnp.zeros((3, 3, 2, n_age), dtype=jnp.float64)
            u0_idx = jnp.where(init_exp > 0.5, 1, 0)
            for v in range(3):
                st0 = st0.at[v, v, u0_idx, :].set(_init_age_vector(age_wall * r_init[v] / dt, n_age))

            def step_fn(st, u_t):
                is_u1 = u_t > 0.5
                q = jnp.where(is_u1, q_u1, q_u0)
                ex = jnp.einsum("ivca,vca->iv", st, q)
                surv = st * (1.0 - q[None, :, :, :])
                nxt = jax.lax.cond(
                    is_u1,
                    lambda s: _semi_lagrangian_advance(s, r1[None, :, None, None]),
                    _unit_shift,
                    surv,
                )
                u_idx = jnp.where(is_u1, 1, 0)
                nxt = nxt.at[:, 1, u_idx, 0].add(ex[:, 0])
                nxt = nxt.at[:, 2, u_idx, 0].add(ex[:, 1])
                nxt = nxt.at[:, 0, u_idx, 0].add(ex[:, 2])
                return nxt, jnp.sum(nxt, axis=(-2, -1))

            _, occ_all = jax.lax.scan(step_fn, st0, exp_seq)
            return occ_all[sample_idx]

    def predict(theta: jnp.ndarray, plan: dict, protocols) -> jnp.ndarray:
        init_exps = jnp.asarray([p[0] for _ in (-1.0, 1.0) for p in protocols], dtype=jnp.float64)
        age_walls = jnp.asarray([p[1] for _ in (-1.0, 1.0) for p in protocols], dtype=jnp.float64)
        # Precompute hazard & speed tables ONCE for trait=-1 and trait=+1!
        r0 = jnp.ones((3,), dtype=jnp.float64)
        r1_m = unpack_speed(theta, jnp.array(-1.0))
        r1_p = unpack_speed(theta, jnp.array(1.0))
        if not entry_context:
            q0_m = step_q_from_rate(theta, jnp.array(-1.0), None, r0)
            q1_m = step_q_from_rate(theta, jnp.array(-1.0), None, r1_m)
            q0_p = step_q_from_rate(theta, jnp.array(1.0), None, r0)
            q1_p = step_q_from_rate(theta, jnp.array(1.0), None, r1_p)
            q0_rows = jnp.where(plan["traits"][:, None, None] < 0, q0_m[None], q0_p[None])
            q1_rows = jnp.where(plan["traits"][:, None, None] < 0, q1_m[None], q1_p[None])
        else:
            q0_m = jnp.stack([step_q_from_rate(theta, jnp.array(-1.0), jnp.array(0.0), r0), step_q_from_rate(theta, jnp.array(-1.0), jnp.array(1.0), r0)], axis=1)
            q1_m = jnp.stack([step_q_from_rate(theta, jnp.array(-1.0), jnp.array(0.0), r1_m), step_q_from_rate(theta, jnp.array(-1.0), jnp.array(1.0), r1_m)], axis=1)
            q0_p = jnp.stack([step_q_from_rate(theta, jnp.array(1.0), jnp.array(0.0), r0), step_q_from_rate(theta, jnp.array(1.0), jnp.array(1.0), r0)], axis=1)
            q1_p = jnp.stack([step_q_from_rate(theta, jnp.array(1.0), jnp.array(0.0), r1_p), step_q_from_rate(theta, jnp.array(1.0), jnp.array(1.0), r1_p)], axis=1)
            q0_rows = jnp.where(plan["traits"][:, None, None, None] < 0, q0_m[None], q0_p[None])
            q1_rows = jnp.where(plan["traits"][:, None, None, None] < 0, q1_m[None], q1_p[None])
        r1_rows = jnp.where(plan["traits"][:, None] < 0, r1_m[None], r1_p[None])
        return jax.vmap(
            lambda qa, qb, rv, ie, aw, es: propagate_eff_age_precomp(qa, qb, rv, ie, aw, es, plan["sample_idx"])
        )(q0_rows, q1_rows, r1_rows, init_exps, age_walls, plan["exposure"])

    def half_unit_exit_contrast_pp(theta: jnp.ndarray) -> float:
        r0 = jnp.ones((3,), dtype=jnp.float64)
        u0 = jnp.array(0.0) if entry_context else None
        q_m = np.asarray(step_q_from_rate(theta, jnp.array(-1.0), u0, r0))[0]
        q_p = np.asarray(step_q_from_rate(theta, jnp.array(1.0), u0, r0))[0]
        ag = np.arange(n_age, dtype=float) * dt

        def f_half(q_v):
            s = np.concatenate([[1.0], np.cumprod(1.0 - q_v[:-1])])
            m = float(np.sum(s) * dt)
            return 1.0 - float(np.interp(0.5 * m, ag, s))

        return float(100.0 * abs(f_half(q_m) - f_half(q_p)))

    def eval_clock_curves(theta: jnp.ndarray) -> dict:
        """Return learned speed multipliers r(u=1) and baseline u=0 State-A waiting-time laws."""
        r0 = jnp.ones((3,), dtype=jnp.float64)
        u0 = jnp.array(0.0) if entry_context else None
        r1_m = np.asarray(unpack_speed(theta, jnp.array(-1.0)), dtype=float)
        r1_p = np.asarray(unpack_speed(theta, jnp.array(1.0)), dtype=float)
        q_m = np.asarray(step_q_from_rate(theta, jnp.array(-1.0), u0, r0))[0]
        q_p = np.asarray(step_q_from_rate(theta, jnp.array(1.0), u0, r0))[0]
        ag = np.arange(n_age, dtype=float) * dt
        # Subsample to a uniform 0.05 grid up to 8.0 so dt=0.05 and dt=0.025 share the same grid
        step_sub = max(1, int(round(0.05 / dt)))
        idx_sub = np.arange(0, min(n_age, int(round(8.0 / dt)) + 1), step_sub)

        def law(q_v):
            s = np.concatenate([[1.0], np.cumprod(1.0 - q_v[:-1])])
            haz = -np.log(np.clip(1.0 - q_v, 1e-15, 1.0)) / dt
            pdf = s * haz
            return s[idx_sub], pdf[idx_sub], haz[idx_sub]

        sm, pm, hm = law(q_m)
        sp, pp, hp = law(q_p)
        return {
            "age_grid": np.round(ag[idx_sub], 4).tolist(),
            "speed_multiplier_u1": [np.round(r1_m, 6).tolist(), np.round(r1_p, 6).tolist()],
            "stateA_surv_trait_m1_u0": np.round(sm, 6).tolist(),
            "stateA_surv_trait_p1_u0": np.round(sp, 6).tolist(),
            "stateA_pdf_trait_m1_u0": np.round(pm, 6).tolist(),
            "stateA_pdf_trait_p1_u0": np.round(pp, 6).tolist(),
            "stateA_haz_trait_m1_u0": np.round(hm, 6).tolist(),
            "stateA_haz_trait_p1_u0": np.round(hp, 6).tolist(),
        }

    def eval_oracle(plan: dict, protocols, truth: np.ndarray, *, family: str = "ph", return_pred: bool = False):
        """Exact-hazard effective-age oracle (either pure time-rescaling or entry-context + time-rescaling)."""
        sf_fn = _ph_sf if family == "ph" else _ln_sf
        r1_true = jnp.full((3,), np.exp(0.4), dtype=jnp.float64)
        r0_true = jnp.ones((3,), dtype=jnp.float64)
        ag_lo = np.arange(n_age, dtype=float) * dt

        def true_q_eff(trait: float, u_entry_val: float, r_val: float) -> jnp.ndarray:
            da = r_val * dt
            q_out = np.zeros((3, n_age), dtype=float)
            for v in range(3):
                s0 = np.maximum(sf_fn(ag_lo, MEANS[v], trait, u_entry_val), 1e-30)
                s1 = np.maximum(sf_fn(ag_lo + da, MEANS[v], trait, u_entry_val), 0.0)
                q_out[v] = np.clip(1.0 - s1 / s0, 0.0, 1.0)
            return jnp.asarray(q_out, dtype=jnp.float64)

        rows_out = []
        idx_row = 0
        for tr_val in (-1.0, 1.0):
            for init_exp, age_w, _, _ in protocols:
                exp_seq = plan["exposure"][idx_row]
                idx_row += 1
                r_init = r1_true if init_exp > 0.5 else r0_true
                if not entry_context:
                    q_u0 = true_q_eff(tr_val, 0.0, 1.0)
                    q_u1 = true_q_eff(tr_val, 0.0, float(np.exp(0.4)))
                    st0 = jnp.zeros((3, 3, n_age), dtype=jnp.float64)
                    for v in range(3):
                        st0 = st0.at[v, v, :].set(_init_age_vector(age_w * r_init[v] / dt, n_age))

                    def step_o(st, u_t):
                        q = jnp.where(u_t > 0.5, q_u1, q_u0)
                        sh = jnp.where(u_t > 0.5, r1_true, r0_true)
                        ex = jnp.einsum("iva,va->iv", st, q)
                        surv = st * (1.0 - q[None, :, :])
                        nxt = _semi_lagrangian_advance(surv, sh[None, :, None])
                        nxt = nxt.at[:, 1, 0].add(ex[:, 0])
                        nxt = nxt.at[:, 2, 0].add(ex[:, 1])
                        nxt = nxt.at[:, 0, 0].add(ex[:, 2])
                        return nxt, jnp.sum(nxt, axis=-1)

                    _, occ = jax.lax.scan(step_o, st0, exp_seq)
                else:
                    q_u0 = jnp.stack([true_q_eff(tr_val, 0.0, 1.0), true_q_eff(tr_val, 1.0, 1.0)], axis=1)
                    q_u1 = jnp.stack([true_q_eff(tr_val, 0.0, float(np.exp(0.4))), true_q_eff(tr_val, 1.0, float(np.exp(0.4)))], axis=1)
                    st0 = jnp.zeros((3, 3, 2, n_age), dtype=jnp.float64)
                    u0_idx = 1 if init_exp > 0.5 else 0
                    for v in range(3):
                        st0 = st0.at[v, v, u0_idx, :].set(_init_age_vector(age_w * r_init[v] / dt, n_age))

                    def step_o2(st, u_t):
                        q = jnp.where(u_t > 0.5, q_u1, q_u0)
                        sh = jnp.where(u_t > 0.5, r1_true, r0_true)
                        ex = jnp.einsum("ivca,vca->iv", st, q)
                        surv = st * (1.0 - q[None, :, :, :])
                        nxt = _semi_lagrangian_advance(surv, sh[None, :, None, None])
                        u_idx = jnp.where(u_t > 0.5, 1, 0)
                        nxt = nxt.at[:, 1, u_idx, 0].add(ex[:, 0])
                        nxt = nxt.at[:, 2, u_idx, 0].add(ex[:, 1])
                        nxt = nxt.at[:, 0, u_idx, 0].add(ex[:, 2])
                        return nxt, jnp.sum(nxt, axis=(-2, -1))

                    _, occ = jax.lax.scan(step_o2, st0, exp_seq)
                rows_out.append(occ[plan["sample_idx"]])
        p_or = np.asarray(jnp.stack(rows_out, axis=0))
        met = compute_metrics(p_or, truth)
        if return_pred:
            return met, p_or
        return met

    return n_params, n_age, predict, half_unit_exit_contrast_pp, eval_oracle, eval_clock_curves


def _aggregate_seed_block(
    family: str,
    dt: float,
    entry_context: bool,
    n_p: int,
    n_age: int,
    n_steps: int,
    warm_grad_ms: float,
    oracle: dict,
    seed_rows: list[dict],
    seed_extras: list[dict],
    dense_times: np.ndarray,
) -> dict:
    order = np.argsort([int(r["seed"]) for r in seed_rows])
    seed_rows = [seed_rows[i] for i in order]
    seed_extras = [seed_extras[i] for i in order]
    summ = {
        k: summarize([r[k] for r in seed_rows])
        for k in ("balanced_kl", "fresh_kl", "aged_kl", "pulse_kl", "pulse_effect_rmse_pp", "half_unit_exit_contrast_pp", "fit_seconds")
    }
    p_m1 = [e["pulse_trait_m1_stateA"] for e in seed_extras]
    np_m1 = [e["nopulse_trait_m1_stateA"] for e in seed_extras]
    eff_m1 = [np.round(np.asarray(p) - np.asarray(n), 6).tolist() for p, n in zip(p_m1, np_m1)]
    dp_m1 = [e["dense_pulse_trait_m1_stateA"] for e in seed_extras]
    dnp_m1 = [e["dense_nopulse_trait_m1_stateA"] for e in seed_extras]
    deff_m1 = [np.round(np.asarray(p) - np.asarray(n), 6).tolist() for p, n in zip(dp_m1, dnp_m1)]
    return {
        "family": family,
        "dt": dt,
        "entry_context": entry_context,
        "n_params": n_p,
        "n_age_bins": n_age,
        "n_steps": n_steps,
        "warm_grad_ms": round(warm_grad_ms, 3),
        "oracle_exact_hazard": oracle,
        "summary": summ,
        "per_seed": seed_rows,
        "trajectories": {
            "seeds": [int(r["seed"]) for r in seed_rows],
            "times": [float(t) for t in TEST_TIMES],
            "pulse_window": [0.5, 1.5],
            "pulse_trait_m1_stateA_all_seeds": p_m1,
            "nopulse_trait_m1_stateA_all_seeds": np_m1,
            "pulse_effect_trait_m1_stateA_all_seeds": eff_m1,
            "pulse_trait_p1_stateA_all_seeds": [e["pulse_trait_p1_stateA"] for e in seed_extras],
            "nopulse_trait_p1_stateA_all_seeds": [e["nopulse_trait_p1_stateA"] for e in seed_extras],
            "full_test_pred_all_seeds": [e["full_test_pred"] for e in seed_extras],
            "dense_times": np.round(dense_times, 4).tolist(),
            "dense_pulse_trait_m1_stateA_all_seeds": dp_m1,
            "dense_nopulse_trait_m1_stateA_all_seeds": dnp_m1,
            "dense_pulse_effect_trait_m1_stateA_all_seeds": deff_m1,
        },
        "learned_clocks": {
            "seeds": [int(r["seed"]) for r in seed_rows],
            "age_grid": seed_extras[0]["clock_curves"]["age_grid"],
            "speed_multiplier_u1_all_seeds": [e["clock_curves"]["speed_multiplier_u1"] for e in seed_extras],
            "stateA_surv_trait_m1_u0_all_seeds": [e["clock_curves"]["stateA_surv_trait_m1_u0"] for e in seed_extras],
            "stateA_surv_trait_p1_u0_all_seeds": [e["clock_curves"]["stateA_surv_trait_p1_u0"] for e in seed_extras],
            "stateA_pdf_trait_m1_u0_all_seeds": [e["clock_curves"]["stateA_pdf_trait_m1_u0"] for e in seed_extras],
            "stateA_pdf_trait_p1_u0_all_seeds": [e["clock_curves"]["stateA_pdf_trait_p1_u0"] for e in seed_extras],
            "stateA_haz_trait_m1_u0_all_seeds": [e["clock_curves"]["stateA_haz_trait_m1_u0"] for e in seed_extras],
            "stateA_haz_trait_p1_u0_all_seeds": [e["clock_curves"]["stateA_haz_trait_p1_u0"] for e in seed_extras],
        },
    }


def run_fit_benchmark(
    raw_study: dict,
    family: str,
    dt: float,
    entry_context: bool,
    starts=(17, 41, 89),
    reg=5e-5,
    only_seeds: list[str] | None = None,
) -> dict:
    truth = np.asarray(raw_study["test_truth"], dtype=float)
    all_seeds = sorted(raw_study["runs"].keys(), key=int)
    seeds = [s for s in all_seeds if only_seeds is None or s in only_seeds]
    tr_plan = build_plan(TRAIN_PROTOCOLS, TRAIN_TIMES, dt)
    te_plan = build_plan(TEST_PROTOCOLS, TEST_TIMES, dt)
    dense_times = np.round(np.arange(0.05, 4.5001, 0.05), 6)
    dense_plan = build_plan(TEST_PROTOCOLS, dense_times, dt)
    n_p, n_age, pred_fn, contrast_fn, oracle_fn, clock_fn = make_effective_age_engine(dt, entry_context=entry_context)
    oracle = oracle_fn(te_plan, TEST_PROTOCOLS, truth, family=family)

    @jax.jit
    def vg(th, counts):
        def lf(x):
            return multinomial_nll(pred_fn(x, tr_plan, TRAIN_PROTOCOLS), counts) + reg * jnp.sum(x**2)

        return jax.value_and_grad(lf)(th)

    @jax.jit
    def te_pred(th):
        return pred_fn(th, te_plan, TEST_PROTOCOLS)

    @jax.jit
    def te_pred_dense(th):
        return pred_fn(th, dense_plan, TEST_PROTOCOLS)

    # Warm reverse-mode gradient latency
    dummy_c = jnp.asarray(raw_study["runs"][all_seeds[0]]["train_counts"], dtype=jnp.float64)
    dummy_x = jnp.zeros((n_p,), dtype=jnp.float64)
    vg(dummy_x, dummy_c)[1].block_until_ready()
    g_times = []
    for _ in range(5):
        t0 = perf_counter()
        vg(dummy_x, dummy_c)[1].block_until_ready()
        g_times.append((perf_counter() - t0) * 1e3)
    warm_grad_ms = float(np.median(g_times))

    seed_rows = []
    seed_extras = []
    for sd in seeds:
        tr_c = jnp.asarray(raw_study["runs"][sd]["train_counts"], dtype=jnp.float64)
        t0_s = perf_counter()
        best_x, best_f = None, float("inf")
        for st in starts:
            rng_s = np.random.default_rng(int(sd) * 100 + st)
            x0 = rng_s.normal(0.0, 0.25, size=n_p)
            # Initialize speed-multiplier bias slightly positive (~0.3) so r(1) starts near ~1.35
            x0[-1] = 0.25 + rng_s.normal(0.0, 0.1)
            r = minimize(
                lambda x: tuple(np.asarray(v, dtype=float) for v in vg(jnp.asarray(x), tr_c)),
                x0,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 250, "ftol": 1e-12},
            )
            if float(r.fun) < best_f and np.all(np.isfinite(r.x)):
                best_f = float(r.fun)
                best_x = np.asarray(r.x, dtype=float)
        fit_s = perf_counter() - t0_s
        bx = jnp.asarray(best_x)
        p_te = np.asarray(te_pred(bx))
        p_dense = np.asarray(te_pred_dense(bx))
        met = compute_metrics(p_te, truth)
        seed_rows.append(
            {
                "seed": int(sd),
                "balanced_kl": met["balanced_kl"],
                "fresh_kl": met["fresh"]["kl"],
                "aged_kl": met["aged"]["kl"],
                "pulse_kl": met["pulse"]["kl"],
                "pulse_effect_rmse_pp": met["pulse_effect_rmse_pp"],
                "half_unit_exit_contrast_pp": contrast_fn(bx),
                "fit_seconds": round(fit_s, 3),
            }
        )
        seed_extras.append(
            {
                "seed": int(sd),
                "pulse_trait_m1_stateA": np.round(p_te[3, :, 0, 0], 6).tolist(),
                "nopulse_trait_m1_stateA": np.round(p_te[2, :, 0, 0], 6).tolist(),
                "pulse_trait_p1_stateA": np.round(p_te[7, :, 0, 0], 6).tolist(),
                "nopulse_trait_p1_stateA": np.round(p_te[6, :, 0, 0], 6).tolist(),
                "full_test_pred": np.round(p_te, 6).tolist(),
                "dense_pulse_trait_m1_stateA": np.round(p_dense[3, :, 0, 0], 6).tolist(),
                "dense_nopulse_trait_m1_stateA": np.round(p_dense[2, :, 0, 0], 6).tolist(),
                "clock_curves": clock_fn(bx),
            }
        )

    if only_seeds is not None:
        return {
            "family": family,
            "dt": dt,
            "entry_context": entry_context,
            "n_params": n_p,
            "n_age_bins": n_age,
            "n_steps": int(tr_plan["n_steps"]),
            "warm_grad_ms": round(warm_grad_ms, 3),
            "oracle_exact_hazard": oracle,
            "dense_times": np.round(dense_times, 4).tolist(),
            "seed_rows": seed_rows,
            "seed_extras": seed_extras,
        }

    return _aggregate_seed_block(
        family, dt, entry_context, n_p, n_age, int(tr_plan["n_steps"]), warm_grad_ms, oracle, seed_rows, seed_extras, dense_times
    )


def _extract_reference_model_trajectories(raw_ph: dict, raw_ln: dict) -> dict:
    """Evaluate exact pulse AND no-pulse trajectories for DRN, Moment-PH, and Latent-ODE from saved fits."""
    out = {
        "times": [float(t) for t in TEST_TIMES],
        "pulse_window": [0.5, 1.5],
        "test_protocol_rows": [
            "row0_trait_m1_fresh_u0",
            "row1_trait_m1_fresh_u1",
            "row2_trait_m1_aged1p5_nopulse",
            "row3_trait_m1_aged1p5_pulse_0p5_1p5",
            "row4_trait_p1_fresh_u0",
            "row5_trait_p1_fresh_u1",
            "row6_trait_p1_aged1p5_nopulse",
            "row7_trait_p1_aged1p5_pulse_0p5_1p5",
        ],
    }
    nm_scripts = NM_ROOT / "scripts"
    nm_src = NM_ROOT / "src"
    has_nm = nm_scripts.exists() and nm_src.exists()
    if has_nm:
        for p in (str(nm_scripts), str(nm_src)):
            if p not in sys.path:
                sys.path.insert(0, p)
        import neural_cycle_models as ncm  # type: ignore
        import neural_cycle_study as ncs  # type: ignore

        tr_plan_nm = ncs.design(TRAIN_PROTOCOLS, TRAIN_TIMES)
        te_plan_nm = ncs.design(TEST_PROTOCOLS, TEST_TIMES)

    for fam, raw_s in (("ph", raw_ph), ("lognormal", raw_ln)):
        truth = np.asarray(raw_s["test_truth"], dtype=float)
        fam_d = {
            "truth_pulse_trait_m1_stateA": np.round(truth[3, :, 0, 0], 6).tolist(),
            "truth_nopulse_trait_m1_stateA": np.round(truth[2, :, 0, 0], 6).tolist(),
            "truth_pulse_effect_trait_m1_stateA": np.round(truth[3, :, 0, 0] - truth[2, :, 0, 0], 6).tolist(),
            "truth_pulse_trait_p1_stateA": np.round(truth[7, :, 0, 0], 6).tolist(),
            "truth_nopulse_trait_p1_stateA": np.round(truth[6, :, 0, 0], 6).tolist(),
            "truth_full_8x7x3x3": np.round(truth, 6).tolist(),
        }
        if has_nm:
            seeds = sorted(raw_s["runs"].keys(), key=int)
            fam_d["seeds"] = [int(s) for s in seeds]
            for mkey in ("neural_phase", "mean_shape", "latent_ode"):
                _, unpack, _, pred_fn, _ = ncm.engines(mkey, tr_plan_nm, te_plan_nm)
                p_m1, np_m1, eff_m1 = [], [], []
                for sd in seeds:
                    w = jnp.asarray(raw_s["runs"][sd]["fits"][mkey]["params"], dtype=jnp.float64)
                    pr = np.asarray(pred_fn(w), dtype=float)
                    p_m1.append(np.round(pr[3, :, 0, 0], 6).tolist())
                    np_m1.append(np.round(pr[2, :, 0, 0], 6).tolist())
                    eff_m1.append(np.round(pr[3, :, 0, 0] - pr[2, :, 0, 0], 6).tolist())
                fam_d[mkey] = {
                    "pulse_trait_m1_stateA_all_seeds": p_m1,
                    "nopulse_trait_m1_stateA_all_seeds": np_m1,
                    "pulse_effect_trait_m1_stateA_all_seeds": eff_m1,
                }
        out[fam] = fam_d
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part-out", type=str, default="", help="Optional single-job output JSON path (with --job).")
    ap.add_argument("--job", type=str, default="", help="Optional single fit job: fam:model:dt (e.g. ph:eff_age_neural_smm:0.05)")
    ap.add_argument("--seeds", type=str, default="", help="Optional comma-separated seed subset for --job (e.g. 301,302).")
    ap.add_argument("--merge-parts", nargs="*", default=[], help="Optional list of partial JSON files (full or seed-sharded) to merge.")
    args = ap.parse_args()

    src_ph = NM_ROOT / "results" / "neural_memory_cycle.json"
    src_ln = NM_ROOT / "results" / "neural_memory_cycle_lognormal.json"
    raw_ph = json.loads(src_ph.read_text(encoding="utf-8"))
    raw_ln = json.loads(src_ln.read_text(encoding="utf-8"))
    truth_ph = np.asarray(raw_ph["test_truth"], dtype=float)
    truth_ln = np.asarray(raw_ln["test_truth"], dtype=float)

    if args.job:
        fam, mkey, dt_s = args.job.split(":")
        dt = float(dt_s)
        ect = (mkey == "eff_age_entry_ctx_smm")
        raw_s = raw_ph if fam == "ph" else raw_ln
        only_seeds = [s.strip() for s in args.seeds.split(",") if s.strip()] if args.seeds else None
        res = run_fit_benchmark(raw_s, fam, dt, entry_context=ect, only_seeds=only_seeds)
        if only_seeds is None:
            sm = res["summary"]
            print(
                f"  Fit [{fam:9s} | {mkey:21s} ({res['n_params']}p) | dt={dt:5.3f}]: "
                f"bal_KL={sm['balanced_kl']['median']:.5f} [{sm['balanced_kl']['q25']:.5f},{sm['balanced_kl']['q75']:.5f}] | "
                f"pulse={sm['pulse_effect_rmse_pp']['median']:.2f}pp [{sm['pulse_effect_rmse_pp']['q25']:.2f},{sm['pulse_effect_rmse_pp']['q75']:.2f}] | "
                f"exit={sm['half_unit_exit_contrast_pp']['median']:.2f}pp | grad={res['warm_grad_ms']:.2f}ms fit={sm['fit_seconds']['median']:.2f}s",
                flush=True,
            )
        else:
            print(f"  Shard [{fam} | {mkey} | dt={dt} | seeds={only_seeds}] done ({len(res['seed_rows'])} seeds)", flush=True)
        assert args.part_out, "--part-out required with --job"
        Path(args.part_out).write_text(
            json.dumps({"job": args.job, "sharded": only_seeds is not None, "result": res}, indent=2) + "\n",
            encoding="utf-8",
        )
        return

    # 1. Exact-hazard oracle grid convergence for BOTH EffAge and EffAge-EntryCtx across dt in {0.125, 0.05, 0.025}
    print("=== Part 1: Exact-Hazard Effective-Age Oracles (PH & Lognormal) ===", flush=True)
    oracles = {"ph": {}, "lognormal": {}}
    oracle_trajs = {"ph": {}, "lognormal": {}}
    for fam, tr_arr in (("ph", truth_ph), ("lognormal", truth_ln)):
        for ect in (False, True):
            mkey = "eff_age_entry_ctx" if ect else "eff_age_only"
            oracles[fam][mkey] = {}
            oracle_trajs[fam][mkey] = {}
            for dt in (0.125, 0.05, 0.025):
                te_plan = build_plan(TEST_PROTOCOLS, TEST_TIMES, dt)
                _, n_age, _, _, o_fn, _ = make_effective_age_engine(dt, entry_context=ect)
                om, p_or = o_fn(te_plan, TEST_PROTOCOLS, tr_arr, family=fam, return_pred=True)
                oracles[fam][mkey][str(dt)] = om
                oracle_trajs[fam][mkey][str(dt)] = {
                    "pulse_trait_m1_stateA": np.round(p_or[3, :, 0, 0], 6).tolist(),
                    "nopulse_trait_m1_stateA": np.round(p_or[2, :, 0, 0], 6).tolist(),
                    "pulse_effect_trait_m1_stateA": np.round(p_or[3, :, 0, 0] - p_or[2, :, 0, 0], 6).tolist(),
                }
                print(
                    f"  Oracle [{fam:9s} | {mkey:17s} | dt={dt:6.4f}, bins={n_age:3d}]: "
                    f"bal_KL={om['balanced_kl']:.2e} (fresh={om['fresh']['kl']:.2e}, aged={om['aged']['kl']:.2e}, pulse={om['pulse']['kl']:.2e}) | "
                    f"pulse_RMSE={om['pulse_effect_rmse_pp']:.2f} pp",
                    flush=True,
                )

    fitted = {"ph": {"eff_age_neural_smm": {}, "eff_age_entry_ctx_smm": {}}, "lognormal": {"eff_age_neural_smm": {}, "eff_age_entry_ctx_smm": {}}}
    if args.merge_parts:
        grouped_shards: dict[tuple[str, str, str], list[dict]] = {}
        for pp in args.merge_parts:
            pobj = json.loads(Path(pp).read_text(encoding="utf-8"))
            fam, mkey, dt_s = pobj["job"].split(":")
            dt_key = str(float(dt_s))
            if pobj.get("sharded"):
                grouped_shards.setdefault((fam, mkey, dt_key), []).append(pobj["result"])
            else:
                fitted[fam][mkey][dt_key] = pobj["result"]
        for (fam, mkey, dt_key), shards in grouped_shards.items():
            s0 = shards[0]
            all_rows = [r for sh in shards for r in sh["seed_rows"]]
            all_extras = [e for sh in shards for e in sh["seed_extras"]]
            grad_med = float(np.median([sh["warm_grad_ms"] for sh in shards]))
            fitted[fam][mkey][dt_key] = _aggregate_seed_block(
                fam,
                float(dt_key),
                bool(s0["entry_context"]),
                int(s0["n_params"]),
                int(s0["n_age_bins"]),
                int(s0["n_steps"]),
                grad_med,
                s0["oracle_exact_hazard"],
                all_rows,
                all_extras,
                np.asarray(s0["dense_times"], dtype=float),
            )
    else:
        # Full 10-seed, 3-start fitted benchmarks on PH & Lognormal at dt=0.05 + refined dt=0.025 on PH EffAge
        print("\n=== Part 2: 10-Seed (3-Start) Fitted Intervention-Aware Neural-SMM Controls ===", flush=True)
        jobs = [
            ("ph", False, "eff_age_neural_smm", 0.05),
            ("ph", False, "eff_age_neural_smm", 0.025),
            ("ph", True, "eff_age_entry_ctx_smm", 0.05),
            ("lognormal", False, "eff_age_neural_smm", 0.05),
            ("lognormal", True, "eff_age_entry_ctx_smm", 0.05),
        ]
        for fam, ect, mkey, dt in jobs:
            raw_s = raw_ph if fam == "ph" else raw_ln
            res = run_fit_benchmark(raw_s, fam, dt, entry_context=ect)
            fitted[fam][mkey][str(dt)] = res
            sm = res["summary"]
            print(
                f"  Fit [{fam:9s} | {mkey:21s} ({res['n_params']}p) | dt={dt:5.3f}]: "
                f"bal_KL={sm['balanced_kl']['median']:.5f} [{sm['balanced_kl']['q25']:.5f},{sm['balanced_kl']['q75']:.5f}] | "
                f"pulse={sm['pulse_effect_rmse_pp']['median']:.2f}pp [{sm['pulse_effect_rmse_pp']['q25']:.2f},{sm['pulse_effect_rmse_pp']['q75']:.2f}] | "
                f"exit={sm['half_unit_exit_contrast_pp']['median']:.2f}pp | grad={res['warm_grad_ms']:.2f}ms fit={sm['fit_seconds']['median']:.2f}s",
                flush=True,
            )

    ref_trajs = _extract_reference_model_trajectories(raw_ph, raw_ln)
    ref_trajs["oracle_exact_hazard_trajectories"] = oracle_trajs

    # Load exact archived DRN and Wall-Clock Neural-SMM references for side-by-side comparison
    vc = json.loads((ROOT / "results" / "archived" / "nmi_volterra_convergence.json").read_text(encoding="utf-8"))
    payload = {
        "description": "Intervention-aware accumulated effective-age and entry-context-conditioned neural semi-Markov Volterra controls (10 paired seeds 301..310, 3-start L-BFGS-B), including per-seed pulse & no-pulse trajectories and learned waiting-time laws.",
        "references": {
            "conditional_drn_185p": vc["drn_continuous_time_reference"],
            "wall_clock_neural_smm_181p_ph_dt00125": vc["primary_ph_convergence"]["0.0125"]["summary"],
            "wall_clock_neural_smm_181p_ph_dt005": vc["primary_ph_convergence"]["0.05"]["summary"],
            "wall_clock_neural_smm_181p_ln_dt0025": vc["lognormal_dt0025_check"]["summary"],
        },
        "reference_trajectories": ref_trajs,
        "part1_exact_hazard_oracles": oracles,
        "part2_fitted_10seed_benchmarks": fitted,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
