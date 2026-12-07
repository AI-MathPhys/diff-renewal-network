"""Age-Grid Resolution Convergence Study for Discrete-Age Neural Semi-Markov (Volterra).

Tests whether the accuracy advantage of continuous-time Conditional DRN (185 params) over
parameter-matched discrete-age Neural-SMM (Volterra, 181 params, hazard MLP) persists once
age-grid discretization error becomes negligible, and maps accuracy vs. computational cost.

Evaluates:
  1. Exact forward discretization error of the true continuous-time phase-type hazard law
     placed on discrete age grids dt in {0.125, 0.05, 0.025, 0.0125} vs. exact matrix-exponential
     `test_truth`.
  2. Full 10-seed (301..310), 3-start L-BFGS-B training of 181-parameter Neural-SMM (Volterra)
     across dt in {0.125, 0.05, 0.025, 0.0125} on primary phase-type truth (plus dt=0.025 on
     out-of-class lognormal-mixture truth), measuring:
       - held-out balanced excess KL (fresh / aged / pulse),
       - mid-visit pulse-effect RMSE (pp),
       - early-exit probability contrast Delta F(0.5) (pp; true = 8.10 pp),
       - warm reverse-mode gradient latency (ms),
       - total 3-start fit wall time (s),
       - state-array entries per node.

Outputs -> `results/archived/nmi_volterra_convergence.json`.
"""

from __future__ import annotations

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
from scipy.stats import gamma as sp_gamma

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from diff_renewal.observations import multinomial_nll  # noqa: E402

NM_ROOT = Path(os.environ.get("DRN_DATA_ROOT", str(ROOT.parent / "non-markovian-diffrax")))
OUT_PATH = ROOT / "results" / "archived" / "nmi_volterra_convergence.json"

HORIZON = 4.5
MAX_AGE = 6.0
TRAIN_TIMES = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
TEST_TIMES = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 4.5])
TRAIN_PROTOCOLS = ((0.0, 0.0, 9.0, 10.0), (1.0, 0.0, 9.0, 10.0), (0.0, 0.75, 9.0, 10.0), (0.0, 0.0, 1.0, 2.0))
TEST_PROTOCOLS = ((0.0, 0.0, 9.0, 10.0), (1.0, 0.0, 9.0, 10.0), (0.0, 1.5, 9.0, 10.0), (0.0, 1.5, 0.5, 1.5))
GROUPS = {"fresh": [0, 1, 4, 5], "aged": [2, 6], "pulse": [3, 7]}
MEANS = np.array([1.8, 2.0, 2.2])


def summarize(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=float)
    return {
        "median": float(np.median(a)),
        "q25": float(np.percentile(a, 25)),
        "q75": float(np.percentile(a, 75)),
        "mean": float(np.mean(a)),
    }


def compute_metrics(p: np.ndarray, truth: np.ndarray, counts: np.ndarray | None = None) -> dict:
    p = np.clip(p, 1e-15, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    lp = np.log(np.maximum(p, 1e-30))
    res = {}
    for name, rows in GROUPS.items():
        q = truth[rows]
        res[name] = {
            "kl": float(np.sum(q * (np.log(np.maximum(q, 1e-30)) - lp[rows]), axis=-1).mean()),
            "prob_rmse": float(np.sqrt(np.mean((p[rows] - q) ** 2))),
        }
    res["balanced_kl"] = float(np.mean([res[g]["kl"] for g in GROUPS]))
    after = TEST_TIMES > 0.5
    d = (p[GROUPS["pulse"]] - p[GROUPS["aged"]])[:, after] - (truth[GROUPS["pulse"]] - truth[GROUPS["aged"]])[:, after]
    res["pulse_effect_rmse_pp"] = float(100.0 * np.sqrt(np.mean(d**2)))
    return res


def build_plan(protocols, times, dt: float) -> dict:
    n_steps = int(round(HORIZON / dt))
    assert abs(n_steps * dt - HORIZON) < 1e-9, f"HORIZON not multiple of dt={dt}"
    t_steps = np.arange(n_steps) * dt
    rows = []
    for trait in (-1.0, 1.0):
        for init_exp, age, on, off in protocols:
            active = (t_steps >= on - 1e-12) & (t_steps < off - 1e-12)
            exp_seq = np.where(active, 1.0, init_exp)
            rows.append((trait, age, init_exp, exp_seq))
    return {
        "traits": jnp.asarray([r[0] for r in rows], dtype=jnp.float64),
        "age_idx": jnp.asarray([int(round(r[1] / dt)) for r in rows], dtype=jnp.int32),
        "exposure": jnp.asarray(np.stack([r[3] for r in rows], axis=0), dtype=jnp.float64),
        "sample_idx": jnp.asarray(np.rint(times / dt).astype(int) - 1, dtype=jnp.int32),
        "n_steps": n_steps,
    }


def make_volterra_engine(dt: float, hidden: int = 20):
    """Build exact discrete-age 3-node Volterra renewal propagator & 181-param hazard MLP at step `dt`."""
    n_age = int(round(MAX_AGE / dt)) + 1
    age_grid = jnp.arange(n_age, dtype=jnp.float64) * dt
    # Exact same 181-parameter hazard MLP architecture as run_neural_semi_markov_baselines.py!
    # Input (7): [one_hot(3), trait, exposure, age/3.0, log1p(age)] -> hidden=20 -> 1
    n_in = 7
    n_w1 = n_in * hidden
    n_b1 = hidden
    n_w2 = hidden
    n_params = n_w1 + n_b1 + n_w2 + 1  # 140 + 20 + 20 + 1 = 181

    eye3 = jnp.eye(3, dtype=jnp.float64)
    a_feat1 = age_grid / 3.0
    a_feat2 = jnp.log1p(age_grid)

    def hazard_q(theta: jnp.ndarray, trait: jnp.ndarray, exp_v: jnp.ndarray) -> jnp.ndarray:
        """Return discrete step exit probability q[v, a] = 1 - exp(-h_v(a; x, u) * dt), shape (3, n_age)."""
        w1 = theta[:n_w1].reshape(n_in, hidden)
        b1 = theta[n_w1 : n_w1 + n_b1]
        w2 = theta[n_w1 + n_b1 : n_w1 + n_b1 + n_w2]
        b2 = theta[-1]
        # Precompute node+context linear part (3, hidden) + age part (n_age, hidden)
        ctx = jnp.concatenate([eye3, jnp.full((3, 1), trait), jnp.full((3, 1), exp_v)], axis=1)  # (3, 5)
        h_ctx = ctx @ w1[:5] + b1[None, :]  # (3, H)
        h_age = a_feat1[:, None] * w1[5:6] + a_feat2[:, None] * w1[6:7]  # (A, H)
        h_pre = jnp.tanh(h_ctx[:, None, :] + h_age[None, :, :])  # (3, A, H)
        rate = jax.nn.softplus(jnp.einsum("vah,h->va", h_pre, w2) + b2) + 1e-6
        return 1.0 - jnp.exp(-jnp.minimum(rate * dt, 30.0))

    def propagate_with_q_pair(q0: jnp.ndarray, q1: jnp.ndarray, age_idx: jnp.ndarray, exp_seq: jnp.ndarray, sample_idx: jnp.ndarray):
        """Propagate 3 initial cohorts (3, 3, n_age) across `n_steps` for a single protocol row."""
        # Exact analytical survival conditioning on discrete age grid: cohort aged `age_idx` sits in bin `age_idx`!
        st0 = jnp.zeros((3, 3, n_age), dtype=jnp.float64)
        st0 = st0.at[jnp.arange(3), jnp.arange(3), age_idx].set(1.0)

        def step_fn(st, u_t):
            q = jnp.where(u_t > 0.5, q1, q0)  # (3, n_age)
            ex = jnp.einsum("iva,va->iv", st, q)  # (3, 3) exits from node v for init cohort i
            surv = st * (1.0 - q[None, :, :])
            nxt = jnp.zeros_like(st)
            nxt = nxt.at[:, :, 1:].set(surv[:, :, :-1])
            nxt = nxt.at[:, :, -1].add(surv[:, :, -1])  # absorb tail into final bin (age >= 6.0)
            # Cycle routing 0->1->2->0 into fresh age bin 0
            nxt = nxt.at[:, 1, 0].add(ex[:, 0])
            nxt = nxt.at[:, 2, 0].add(ex[:, 1])
            nxt = nxt.at[:, 0, 0].add(ex[:, 2])
            occ = jnp.sum(nxt, axis=-1)  # (3, 3)
            return nxt, occ

        _, occ_all = jax.lax.scan(step_fn, st0, exp_seq)
        return occ_all[sample_idx]  # (n_times, 3, 3)

    def predict(theta: jnp.ndarray, plan: dict) -> jnp.ndarray:
        # Only 2 traits (-1, +1) x 2 exposures (0, 1) -> compute 4 hazard tables once!
        q_m0 = hazard_q(theta, jnp.array(-1.0), jnp.array(0.0))
        q_m1 = hazard_q(theta, jnp.array(-1.0), jnp.array(1.0))
        q_p0 = hazard_q(theta, jnp.array(1.0), jnp.array(0.0))
        q_p1 = hazard_q(theta, jnp.array(1.0), jnp.array(1.0))
        q0_rows = jnp.where(plan["traits"][:, None, None] < 0, q_m0[None], q_p0[None])
        q1_rows = jnp.where(plan["traits"][:, None, None] < 0, q_m1[None], q_p1[None])
        return jax.vmap(
            lambda qa, qb, ai, es: propagate_with_q_pair(qa, qb, ai, es, plan["sample_idx"])
        )(q0_rows, q1_rows, plan["age_idx"], plan["exposure"])

    def half_unit_exit_contrast_pp(theta: jnp.ndarray) -> float:
        """Compute |F_early(0.5) - F_late(0.5)| at unit-mean normalized time across traits -1 vs +1."""
        q_m = np.asarray(hazard_q(theta, jnp.array(-1.0), jnp.array(0.0)))[0]
        q_p = np.asarray(hazard_q(theta, jnp.array(1.0), jnp.array(0.0)))[0]
        # Exact discrete survival S(a_k) for node 0, then rescale to unit mean m_0
        ag = np.arange(n_age, dtype=float) * dt
        def f_half_unit(q_v):
            s = np.concatenate([[1.0], np.cumprod(1.0 - q_v[:-1])])
            m = float(np.sum(s) * dt)
            return 1.0 - float(np.interp(0.5 * m, ag, s))
        return float(100.0 * abs(f_half_unit(q_m) - f_half_unit(q_p)))

    def eval_oracle_discretization(plan: dict, truth: np.ndarray) -> dict:
        """Place the EXACT continuous-time phase-type hazard on the discrete `dt` grid (midpoint rule)."""
        ag_mid = (np.arange(n_age, dtype=float) + 0.5) * dt
        ag_lo = np.arange(n_age, dtype=float) * dt
        ag_hi = ag_lo + dt
        def true_q(trait: float, exp_v: float) -> jnp.ndarray:
            blend = (1.0 + trait * (1.0 - 0.5 * exp_v)) / 2.0
            rates = 8.0 / MEANS * np.exp(0.4 * exp_v)
            q_out = np.zeros((3, n_age), dtype=float)
            for v in range(3):
                r = rates[v]
                def sf(t_arr):
                    s_e = (1.0 / 7.0) * sp_gamma.sf(t_arr, a=2, scale=1.0 / r) + (6.0 / 7.0) * sp_gamma.sf(t_arr, a=9, scale=1.0 / r)
                    s_l = (6.0 / 7.0) * sp_gamma.sf(t_arr, a=7, scale=1.0 / r) + (1.0 / 7.0) * sp_gamma.sf(t_arr, a=14, scale=1.0 / r)
                    return (1.0 - blend) * s_e + blend * s_l
                s0 = np.maximum(sf(ag_lo), 1e-30)
                s1 = np.maximum(sf(ag_hi), 0.0)
                q_out[v] = np.clip(1.0 - s1 / s0, 0.0, 1.0)
            return jnp.asarray(q_out, dtype=jnp.float64)

        qm0, qm1 = true_q(-1.0, 0.0), true_q(-1.0, 1.0)
        qp0, qp1 = true_q(1.0, 0.0), true_q(1.0, 1.0)
        q0_rows = jnp.where(plan["traits"][:, None, None] < 0, qm0[None], qp0[None])
        q1_rows = jnp.where(plan["traits"][:, None, None] < 0, qm1[None], qp1[None])
        p_or = np.asarray(jax.vmap(
            lambda qa, qb, ai, es: propagate_with_q_pair(qa, qb, ai, es, plan["sample_idx"])
        )(q0_rows, q1_rows, plan["age_idx"], plan["exposure"]))
        return compute_metrics(p_or, truth)

    return n_params, n_age, predict, half_unit_exit_contrast_pp, eval_oracle_discretization


def main() -> None:
    src_ph = NM_ROOT / "results" / "neural_memory_cycle.json"
    src_ln = NM_ROOT / "results" / "neural_memory_cycle_lognormal.json"
    assert src_ph.exists() and src_ln.exists(), f"Missing archived cycle study JSONs in {NM_ROOT}/results"
    raw_ph = json.loads(src_ph.read_text(encoding="utf-8"))
    raw_ln = json.loads(src_ln.read_text(encoding="utf-8"))
    truth_ph = np.asarray(raw_ph["test_truth"], dtype=float)
    truth_ln = np.asarray(raw_ln["test_truth"], dtype=float)
    seeds = sorted(raw_ph["runs"].keys(), key=int)

    # Load exact continuous-time Conditional DRN reference from results/archived/
    mnb = json.loads((ROOT / "results" / "archived" / "modern_neural_baselines.json").read_text(encoding="utf-8"))
    drn_ref = {
        "primary_balanced_kl": mnb["primary"]["neural_phase"]["metrics"]["balanced_kl"],
        "primary_pulse_rmse_pp": {k: 100.0 * v for k, v in mnb["primary"]["neural_phase"]["metrics"]["pulse_effect_rmse"].items() if isinstance(v, (int, float))},
        "lognormal_balanced_kl": mnb["lognormal"]["neural_phase"]["metrics"]["balanced_kl"],
        "lognormal_pulse_rmse_pp": {k: 100.0 * v for k, v in mnb["lognormal"]["neural_phase"]["metrics"]["pulse_effect_rmse"].items() if isinstance(v, (int, float))},
        "n_parameters": 185,
    }

    dts_ph = (0.125, 0.05, 0.025, 0.0125)
    starts = (17, 41, 89)
    reg = 5e-5
    ph_results = {}

    print("=== Part 1: Primary PH Grid-Resolution Convergence (10 paired seeds, 3 starts, 181 params) ===", flush=True)
    for dt in dts_ph:
        tr_plan = build_plan(TRAIN_PROTOCOLS, TRAIN_TIMES, dt)
        te_plan = build_plan(TEST_PROTOCOLS, TEST_TIMES, dt)
        n_p, n_age, pred_fn, contrast_fn, oracle_fn = make_volterra_engine(dt, hidden=20)
        oracle_err = oracle_fn(te_plan, truth_ph)

        @jax.jit
        def vg(th, counts):
            def lf(x):
                return multinomial_nll(pred_fn(x, tr_plan), counts) + reg * jnp.sum(x**2)
            return jax.value_and_grad(lf)(th)

        @jax.jit
        def te_pred(th):
            return pred_fn(th, te_plan)

        # Measure warm reverse-mode gradient latency
        dummy_c = jnp.asarray(raw_ph["runs"][seeds[0]]["train_counts"], dtype=jnp.float64)
        dummy_x = jnp.zeros((n_p,), dtype=jnp.float64)
        vg(dummy_x, dummy_c)[1].block_until_ready()
        g_times = []
        for _ in range(5):
            t0 = perf_counter()
            vg(dummy_x, dummy_c)[1].block_until_ready()
            g_times.append((perf_counter() - t0) * 1e3)
        warm_grad_ms = float(np.median(g_times))

        seed_rows = []
        for sd in seeds:
            tr_c = jnp.asarray(raw_ph["runs"][sd]["train_counts"], dtype=jnp.float64)
            t0_s = perf_counter()
            best_x, best_f = None, float("inf")
            for st in starts:
                x0 = np.random.default_rng(int(sd) * 100 + st).normal(0.0, 0.25, size=n_p)
                r = minimize(
                    lambda x: tuple(np.asarray(v, dtype=float) for v in vg(jnp.asarray(x), tr_c)),
                    x0, jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-12},
                )
                if float(r.fun) < best_f and np.all(np.isfinite(r.x)):
                    best_f = float(r.fun)
                    best_x = np.asarray(r.x, dtype=float)
            fit_s = perf_counter() - t0_s
            p_te = np.asarray(te_pred(jnp.asarray(best_x)))
            met = compute_metrics(p_te, truth_ph)
            seed_rows.append(
                {
                    "seed": int(sd),
                    "balanced_kl": met["balanced_kl"],
                    "fresh_kl": met["fresh"]["kl"],
                    "aged_kl": met["aged"]["kl"],
                    "pulse_kl": met["pulse"]["kl"],
                    "pulse_effect_rmse_pp": met["pulse_effect_rmse_pp"],
                    "half_unit_exit_contrast_pp": contrast_fn(jnp.asarray(best_x)),
                    "fit_seconds": round(fit_s, 3),
                }
            )
        summ = {
            k: summarize([r[k] for r in seed_rows])
            for k in ("balanced_kl", "fresh_kl", "aged_kl", "pulse_kl", "pulse_effect_rmse_pp", "half_unit_exit_contrast_pp", "fit_seconds")
        }
        ph_results[str(dt)] = {
            "dt": dt,
            "n_steps": tr_plan["n_steps"],
            "n_age_bins": n_age,
            "state_entries_per_cohort": 3 * n_age,
            "n_parameters": n_p,
            "warm_grad_ms": round(warm_grad_ms, 3),
            "oracle_exact_hazard_discretization": oracle_err,
            "summary": summ,
            "per_seed": seed_rows,
        }
        print(
            f"  dt={dt:6.4f} (bins={n_age:3d}, steps={tr_plan['n_steps']:3d}): "
            f"oracle_KL={oracle_err['balanced_kl']:.2e} | "
            f"fit_KL={summ['balanced_kl']['median']:.5f} [{summ['balanced_kl']['q25']:.5f},{summ['balanced_kl']['q75']:.5f}] | "
            f"pulse={summ['pulse_effect_rmse_pp']['median']:.2f}pp | "
            f"exit={summ['half_unit_exit_contrast_pp']['median']:.2f}pp | "
            f"grad={warm_grad_ms:.2f}ms fit={summ['fit_seconds']['median']:.2f}s",
            flush=True,
        )

    # Also verify fine-grid dt=0.025 on out-of-class lognormal-mixture truth (10 seeds)
    print("\n=== Part 2: Lognormal Out-of-Class Check at dt=0.025 (241 bins) ===", flush=True)
    dt_ln = 0.025
    tr_p_ln = build_plan(TRAIN_PROTOCOLS, TRAIN_TIMES, dt_ln)
    te_p_ln = build_plan(TEST_PROTOCOLS, TEST_TIMES, dt_ln)
    n_p, n_age_ln, pred_ln, contrast_ln, _ = make_volterra_engine(dt_ln, hidden=20)

    @jax.jit
    def vg_ln(th, counts):
        def lf(x):
            return multinomial_nll(pred_ln(x, tr_p_ln), counts) + reg * jnp.sum(x**2)
        return jax.value_and_grad(lf)(th)

    @jax.jit
    def te_pred_ln(th):
        return pred_ln(th, te_p_ln)

    ln_rows = []
    for sd in seeds:
        tr_c = jnp.asarray(raw_ln["runs"][sd]["train_counts"], dtype=jnp.float64)
        t0_s = perf_counter()
        best_x, best_f = None, float("inf")
        for st in starts:
            x0 = np.random.default_rng(int(sd) * 100 + st).normal(0.0, 0.25, size=n_p)
            r = minimize(
                lambda x: tuple(np.asarray(v, dtype=float) for v in vg_ln(jnp.asarray(x), tr_c)),
                x0, jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-12},
            )
            if float(r.fun) < best_f and np.all(np.isfinite(r.x)):
                best_f = float(r.fun)
                best_x = np.asarray(r.x, dtype=float)
        fit_s = perf_counter() - t0_s
        met = compute_metrics(np.asarray(te_pred_ln(jnp.asarray(best_x))), truth_ln)
        ln_rows.append(
            {
                "seed": int(sd),
                "balanced_kl": met["balanced_kl"],
                "pulse_effect_rmse_pp": met["pulse_effect_rmse_pp"],
                "fit_seconds": round(fit_s, 3),
            }
        )
    ln_summ = {k: summarize([r[k] for r in ln_rows]) for k in ("balanced_kl", "pulse_effect_rmse_pp", "fit_seconds")}
    print(
        f"  Lognormal dt=0.025 (241 bins): fit_KL={ln_summ['balanced_kl']['median']:.5f} "
        f"(vs DRN {drn_ref['lognormal_balanced_kl']['median']:.5f}) | "
        f"pulse={ln_summ['pulse_effect_rmse_pp']['median']:.2f}pp "
        f"(vs DRN {drn_ref['lognormal_pulse_rmse_pp']['median']:.2f}pp) | "
        f"fit={ln_summ['fit_seconds']['median']:.2f}s",
        flush=True,
    )

    payload = {
        "drn_continuous_time_reference": drn_ref,
        "primary_ph_convergence": ph_results,
        "lognormal_dt0025_check": {"dt": dt_ln, "n_age_bins": n_age_ln, "summary": ln_summ, "per_seed": ln_rows},
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
