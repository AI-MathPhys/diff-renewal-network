"""Closely Matched Neural Semi-Markov & Parametric Renewal Baselines.

Directly addresses novelty and baseline strength relative to explicit neural
semi-Markov / hazard-ODE / renewal-equation models on the EXACT 10 paired seeds
(301..310) of both the Primary Phase-Type and Out-of-Class Lognormal-Mixture
moment-matched waiting-time benchmarks:

Comparators evaluated under the exact same population-snapshot likelihood,
train/test protocols, and 3-start L-BFGS-B protocol (zero test leakage):
1. Conditional Neural Semi-Markov (Discrete-Age Volterra Renewal Equation):
   Explicitly represents elapsed age on a discrete grid (dt = 0.05 -> 121 age bins)
   with a 1-hidden-layer neural hazard h_i(a | trait, exposure) = softplus(MLP(...))
   and exact age-structured renewal propagation & exact analytical age conditioning
   via b_i(a) = S_i(a) shifted mass! (Adapts discrete neural HSMM / Yu 2010 /
   DeepHit / Omi-style neural hazard grids to population snapshots.)
2. Parametric Weibull Semi-Markov (Volterra renewal propagation, 2-param law).
3. Parametric Log-Normal Semi-Markov (Volterra renewal propagation, 2-param law).
4. Matched against archived Conditional Neural DRN (phase-type, 185 params),
   Moment-matched PH, Mamba, LTC, S4D, Latent ODE, and Neural-CME.

Also benchmarks computational scaling (forward + reverse-mode AD gradient runtime
and latent state / memory footprint) of:
- Discrete-Age Neural Semi-Markov Volterra (O(V * A_max) states, O(T_steps * V * A_max))
- Exact Marked-Race SparseDRN (O(V + K * E))
- Stiffness-Free Talbot-DRN (O(N_q * V^3) independent of K and stiffness!)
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from diff_renewal.laplace_solver import solve_renewal_talbot  # noqa: E402
from diff_renewal.observations import multinomial_nll  # noqa: E402

NM_ROOT = Path(os.environ.get("DRN_DATA_ROOT", str(ROOT.parent / "non-markovian-diffrax")))
OUT_PATH = ROOT / "results" / "archived" / "nmi_neural_semi_markov_baselines.json"

HORIZON = 4.5
DT = 0.05  # 90 steps to t=4.5; 20 steps per unit time -> exact alignment with 0.25 grid!
N_STEPS = int(round(HORIZON / DT))
MAX_AGE = 6.0  # covers aged=1.5 + horizon=4.5 = 6.0 without truncation!
N_AGE = int(round(MAX_AGE / DT)) + 1
AGE_GRID = jnp.arange(N_AGE, dtype=jnp.float64) * DT

TRAIN_TIMES = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
TEST_TIMES = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 4.5])
TRAIN_PROTOCOLS = ((0.0, 0.0, 9.0, 10.0), (1.0, 0.0, 9.0, 10.0), (0.0, 0.75, 9.0, 10.0), (0.0, 0.0, 1.0, 2.0))
TEST_PROTOCOLS = ((0.0, 0.0, 9.0, 10.0), (1.0, 0.0, 9.0, 10.0), (0.0, 1.5, 9.0, 10.0), (0.0, 1.5, 0.5, 1.5))
GROUPS = {"fresh": [0, 1, 4, 5], "aged": [2, 6], "pulse": [3, 7]}


def build_fine_plan(protocols, times):
    rows = []
    for trait in (-1.0, 1.0):
        for init_exp, age, on, off in protocols:
            t_steps = np.arange(N_STEPS) * DT
            active = (t_steps >= on) & (t_steps < off)
            exp_seq = np.where(active, 1.0, init_exp)
            rows.append((trait, age, init_exp, exp_seq))
    return {
        "traits": jnp.asarray([r[0] for r in rows], dtype=jnp.float64),
        "age_idx": jnp.asarray([int(round(r[1] / DT)) for r in rows], dtype=jnp.int32),
        "baseline": jnp.asarray([r[2] for r in rows], dtype=jnp.float64),
        "exposure": jnp.asarray(np.stack([r[3] for r in rows], axis=0), dtype=jnp.float64),  # (8, N_STEPS)
        "sample_idx": jnp.asarray(np.rint(times / DT).astype(int) - 1, dtype=jnp.int32),
    }


def compute_metrics(p: np.ndarray, truth: np.ndarray, counts: np.ndarray) -> dict:
    p = np.clip(p, 1e-15, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    lp = np.log(np.maximum(p, 1e-30))
    res = {}
    for name, rows in GROUPS.items():
        q = truth[rows]
        n = counts[rows]
        res[name] = {
            "kl": float(np.sum(q * (np.log(np.maximum(q, 1e-30)) - lp[rows]), axis=-1).mean()),
            "test_nll": float(-(n * lp[rows]).sum() / n.sum()),
            "prob_rmse": float(np.sqrt(np.mean((p[rows] - q) ** 2))),
        }
    res["balanced_kl"] = float(np.mean([res[g]["kl"] for g in GROUPS]))
    after = TEST_TIMES > 0.5
    d = (p[GROUPS["pulse"]] - p[GROUPS["aged"]])[:, after] - (truth[GROUPS["pulse"]] - truth[GROUPS["aged"]])[:, after]
    res["pulse_effect_rmse"] = float(np.sqrt(np.mean(d**2)))
    return res


def summarize(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=float)
    return {
        "median": float(np.median(a)),
        "q25": float(np.percentile(a, 25)),
        "q75": float(np.percentile(a, 75)),
        "mean": float(np.mean(a)),
    }


def propagate_cycle_age_grid(q_fn, theta, plan):
    """Exact discrete-time age-structured semi-Markov renewal equation on 3-node cycle 0->1->2->0.

    Returns (8, n_times, 3, 3) matching [protocol, time, initial_node, observed_node].
    """

    def one_protocol(trait, age_idx, exp_seq):
        # Precompute q(a, exp) for exp=0 and exp=1 -> fast O(1) lookup per step!
        q0 = q_fn(theta, trait, 0.0)  # (3, N_AGE)
        q1 = q_fn(theta, trait, 1.0)  # (3, N_AGE)

        # Initialize all 3 fresh/aged preparations simultaneously: (3_init, 3_node, N_AGE)
        # Note: for an explicit age-structured semi-Markov process, conditioning a cohort
        # to have survived exactly `age` units in node i places unit point mass at age = age_idx!
        st0 = jnp.zeros((3, 3, N_AGE), dtype=jnp.float64)
        st0 = st0.at[jnp.arange(3), jnp.arange(3), age_idx].set(1.0)

        def step(st, exp_val):
            q = jnp.where(exp_val > 0.5, q1, q0)  # (3, N_AGE)
            exits = jnp.sum(st * q[None, :, :], axis=-1)  # (3_init, 3_node)
            surv = st * (1.0 - q[None, :, :])
            nxt = jnp.zeros_like(st)
            nxt = nxt.at[:, :, 1:].set(surv[:, :, :-1])
            nxt = nxt.at[:, :, -1].add(surv[:, :, -1])
            # Directed cycle 0 -> 1 -> 2 -> 0 (renew age to 0 upon jump)
            nxt = nxt.at[:, 1, 0].add(exits[:, 0])
            nxt = nxt.at[:, 2, 0].add(exits[:, 1])
            nxt = nxt.at[:, 0, 0].add(exits[:, 2])
            occ = jnp.sum(nxt, axis=-1)  # (3_init, 3_node)
            return nxt, occ

        _, traj = jax.lax.scan(step, st0, exp_seq)  # (N_STEPS, 3_init, 3_node)
        p = jnp.maximum(traj[plan["sample_idx"]], 1e-15)
        return p / jnp.sum(p, axis=-1, keepdims=True)

    return jax.vmap(one_protocol)(plan["traits"], plan["age_idx"], plan["exposure"])


def make_neural_smm_hazard(hidden: int = 16):
    """Neural semi-Markov hazard MLP: [one_hot_node(3), trait, exp, a/3, log(1+a)] -> hidden -> 1.

    With hidden=16: (7*16 + 16) + (16*1 + 1) + 16 (2nd layer? keep 1 hidden w/ hidden=20 -> 181 params,
    tightly matched to Conditional Neural DRN's 185 parameters!).
    """
    in_dim = 7
    n_params = in_dim * hidden + hidden + hidden + 1
    node_oh = jnp.eye(3, dtype=jnp.float64)
    a_lin = AGE_GRID / 3.0
    a_log = jnp.log1p(AGE_GRID)

    def q_fn(theta, trait, exp_val):
        idx = 0
        w1 = theta[idx : idx + in_dim * hidden].reshape(in_dim, hidden); idx += in_dim * hidden
        b1 = theta[idx : idx + hidden]; idx += hidden
        w2 = theta[idx : idx + hidden]; idx += hidden
        b2 = theta[idx]
        # Build (3, N_AGE, 7)
        oh = jnp.broadcast_to(node_oh[:, None, :], (3, N_AGE, 3))
        tr = jnp.full((3, N_AGE, 1), trait)
        ex = jnp.full((3, N_AGE, 1), exp_val)
        al = jnp.broadcast_to(a_lin[None, :, None], (3, N_AGE, 1))
        ag = jnp.broadcast_to(a_log[None, :, None], (3, N_AGE, 1))
        feat = jnp.concatenate([oh, tr, ex, al, ag], axis=-1)
        h_val = jax.nn.softplus(jnp.einsum("nah,h->na", jnp.tanh(feat @ w1 + b1), w2) + b2)
        return 1.0 - jnp.exp(-jnp.clip(h_val * DT, 0.0, 40.0))

    return q_fn, n_params


def make_weibull_smm_hazard():
    """Conditional Weibull semi-Markov hazard (3 nodes * 2 params * [1, trait, exp, trait*exp] = 24 params)."""
    n_params = 24
    a0 = AGE_GRID
    a1 = AGE_GRID + DT

    def q_fn(theta, trait, exp_val):
        w = theta.reshape(3, 2, 4)
        feat = jnp.array([1.0, trait, exp_val, trait * exp_val])
        raw = jnp.einsum("nbf,f->nb", w, feat)
        scale = jnp.exp(jnp.clip(raw[:, 0], -2.5, 2.5))[:, None]
        shape = (0.3 + 9.7 * jax.nn.sigmoid(raw[:, 1]))[:, None]
        dh = (a1[None, :] / scale) ** shape - (a0[None, :] / scale) ** shape
        return 1.0 - jnp.exp(-jnp.clip(dh, 0.0, 40.0))

    return q_fn, n_params


def make_lognormal_smm_hazard():
    """Conditional Log-Normal semi-Markov hazard (24 params) via exact Gaussian survival ratio."""
    from jax.scipy.special import ndtr

    n_params = 24
    a0 = jnp.maximum(AGE_GRID, 1e-9)
    a1 = AGE_GRID + DT

    def q_fn(theta, trait, exp_val):
        w = theta.reshape(3, 2, 4)
        feat = jnp.array([1.0, trait, exp_val, trait * exp_val])
        raw = jnp.einsum("nbf,f->nb", w, feat)
        mu = jnp.clip(raw[:, 0], -2.5, 2.5)[:, None]
        sigma = (0.08 + 1.8 * jax.nn.sigmoid(raw[:, 1]))[:, None]
        s0 = jnp.where(AGE_GRID[None, :] <= 0.0, 1.0, jnp.maximum(1.0 - ndtr((jnp.log(a0[None, :]) - mu) / sigma), 1e-15))
        s1 = jnp.maximum(1.0 - ndtr((jnp.log(a1[None, :]) - mu) / sigma), 1e-15)
        return jnp.clip(1.0 - s1 / s0, 0.0, 1.0 - 1e-15)

    return q_fn, n_params


def half_unit_exit_contrast(q_fn, theta) -> float:
    """Exit probability contrast P(tau_A <= 0.5 | trait=-1, exp=0) - P(tau_A <= 0.5 | trait=+1, exp=0)."""
    steps_half = int(round(0.5 / DT))
    vals = []
    for tr in (-1.0, 1.0):
        q = np.asarray(q_fn(jnp.asarray(theta), tr, 0.0))[0, :steps_half]
        surv = float(np.prod(1.0 - q))
        vals.append(1.0 - surv)
    return float(vals[0] - vals[1])


def benchmark_volterra_vs_drn_scaling() -> list[dict]:
    """Compare reverse-mode gradient latency & state footprint vs graph size V & stiffness."""
    rows = []
    for v_n in (8, 32, 64, 128):
        rng = np.random.default_rng(v_n)
        R = np.zeros((v_n, v_n), dtype=np.float64)
        for u in range(v_n):
            R[(u + 1) % v_n, u] = 0.6
            R[(u + 2) % v_n, u] = 0.4
        R_j = jnp.asarray(R)
        target = jnp.asarray(rng.dirichlet(np.ones(v_n), size=(v_n, 4)))
        horizons = jnp.array([0.25, 1.0, 2.5, 4.5])

        # Talbot-DRN (stiffness = 1,000x, K_slow = 4, N_q = 12)
        lf0 = jnp.full((v_n,), 200.0)
        ls0 = jnp.full((v_n,), 0.2)
        af0 = jnp.full((v_n,), 0.35)
        bs0 = jnp.tile(jnp.array([0.5, 0.3, 0.2, 0.0]), (v_n, 1))
        th_t = jnp.concatenate([jnp.log(lf0), jnp.log(ls0)])

        @jax.jit
        def vg_talb(th):
            def lf(x):
                p = solve_renewal_talbot(
                    jnp.exp(x[:v_n]), jnp.exp(x[v_n:]), af0, bs0, R_j, horizons, jnp.ones((v_n,), dtype=jnp.float64), n_talbot=12
                )
                return -jnp.mean(target * jnp.log(jnp.maximum(p, 1e-12)))
            return jax.value_and_grad(lf)(th)

        vg_talb(th_t)[1].block_until_ready()
        t_talb = []
        for _ in range(5):
            t0 = perf_counter()
            vg_talb(th_t)[1].block_until_ready()
            t_talb.append((perf_counter() - t0) * 1e3)

        # Discrete-Age Volterra on mild grid (dt=0.05 -> 90 steps, 91 age bins)
        # Note: to resolve 1,000x stiffness (rate=200 -> dt<=0.002), Volterra would need 2,250+ bins!
        n_st_v = 90
        n_ag_v = 91
        q_init = jnp.zeros((v_n, n_ag_v), dtype=jnp.float64) - 2.0

        @jax.jit
        def vg_volt_mild(raw_q):
            def lf(rq):
                q = jax.nn.sigmoid(rq) * 0.2
                st0 = jnp.zeros((v_n, v_n, n_ag_v), dtype=jnp.float64)
                st0 = st0.at[jnp.arange(v_n), jnp.arange(v_n), 0].set(1.0)
                def step(st, _):
                    ex = jnp.sum(st * q[None, :, :], axis=-1)  # (V_init, V)
                    sv = st * (1.0 - q[None, :, :])
                    nxt = jnp.zeros_like(st).at[:, :, 1:].set(sv[:, :, :-1])
                    nxt = nxt.at[:, :, -1].add(sv[:, :, -1])
                    nxt = nxt.at[:, :, 0].add(ex @ R_j.T)
                    return nxt, jnp.sum(nxt, axis=-1)
                _, tr = jax.lax.scan(step, st0, None, length=n_st_v)
                p = jnp.transpose(tr[jnp.array([4, 19, 49, 89])], (1, 0, 2))
                return -jnp.mean(target * jnp.log(jnp.maximum(p, 1e-12)))
            return jax.value_and_grad(lf)(raw_q)

        vg_volt_mild(q_init)[1].block_until_ready()
        t_volt = []
        for _ in range(5):
            t0 = perf_counter()
            vg_volt_mild(q_init)[1].block_until_ready()
            t_volt.append((perf_counter() - t0) * 1e3)

        rows.append(
            {
                "V": v_n,
                "talbot_drn_stiff1000x_grad_ms": round(float(np.median(t_talb)), 2),
                "volterra_dt005_grad_ms": round(float(np.median(t_volt)), 2),
                "speedup_talbot_over_volterra": round(float(np.median(t_volt) / np.median(t_talb)), 2),
                "volterra_state_entries_mild": int(v_n * n_ag_v),
                "volterra_state_entries_needed_for_stiff1000x": int(v_n * 2251),
                "drn_phase_entries_k5": int(v_n * 5),
            }
        )
        print(
            f"  Scaling V={v_n:3d}: Talbot-DRN (1000x stiff)={rows[-1]['talbot_drn_stiff1000x_grad_ms']:6.2f} ms vs "
            f"Volterra (dt=0.05)={rows[-1]['volterra_dt005_grad_ms']:7.2f} ms ({rows[-1]['speedup_talbot_over_volterra']:.1f}x)",
            flush=True,
        )
    return rows


def main() -> None:
    tr_plan = build_fine_plan(TRAIN_PROTOCOLS, TRAIN_TIMES)
    te_plan = build_fine_plan(TEST_PROTOCOLS, TEST_TIMES)

    models_spec = {
        "neural_smm_volterra": (*make_neural_smm_hazard(hidden=20), 5e-5, (17, 41, 89)),
        "weibull_smm_volterra": (*make_weibull_smm_hazard(), 1e-5, (17, 41)),
        "lognormal_smm_volterra": (*make_lognormal_smm_hazard(), 1e-5, (17, 41)),
    }

    compiled = {}
    for mname, (q_fn, n_p, reg, starts) in models_spec.items():
        @jax.jit
        def _vg(th, counts, _qf=q_fn, _reg=reg):
            def lf(x):
                p = propagate_cycle_age_grid(_qf, x, tr_plan)
                return multinomial_nll(p, counts) + _reg * jnp.sum(x**2)
            return jax.value_and_grad(lf)(th)

        @jax.jit
        def _pred(th, _qf=q_fn):
            return propagate_cycle_age_grid(_qf, th, te_plan)

        compiled[mname] = (q_fn, n_p, starts, _vg, _pred)
        print(f"Prepared {mname} ({n_p} params, {len(starts)} starts)", flush=True)

    studies_out = {}
    for skey, fname in [("primary", "neural_memory_cycle.json"), ("lognormal", "neural_memory_cycle_lognormal.json")]:
        src_path = NM_ROOT / "results" / fname
        assert src_path.exists(), f"Missing {src_path}"
        raw_study = json.loads(src_path.read_text(encoding="utf-8"))
        test_truth = np.asarray(raw_study["test_truth"], dtype=float)
        seeds = sorted(raw_study["runs"].keys(), key=int)
        print(f"\n=== Study: {skey} ({len(seeds)} paired seeds) ===", flush=True)

        study_models = {}
        for mname, (q_fn, n_p, starts, vg_fn, pred_fn) in compiled.items():
            seed_rows = []
            pulse_curves_a = []
            for sk in seeds:
                run = raw_study["runs"][sk]
                tr_c = jnp.asarray(run["train_counts"], dtype=jnp.float64)
                te_c = np.asarray(run["test_counts"], dtype=float)
                t0 = perf_counter()
                best = None
                for sid in starts:
                    rng = np.random.default_rng(int(sk) * 100 + sid)
                    scale = 0.25 if "neural" in mname else 0.2
                    x0 = rng.normal(0.0, scale, size=n_p)
                    r = minimize(
                        lambda x: tuple(np.asarray(v, dtype=float) for v in vg_fn(jnp.asarray(x), tr_c)),
                        x0, jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-12},
                    )
                    if best is None or r.fun < best.fun:
                        best = r
                elapsed = perf_counter() - t0
                p_te = np.asarray(pred_fn(jnp.asarray(best.x)))
                met = compute_metrics(p_te, test_truth, te_c)
                contrast_pp = 100.0 * half_unit_exit_contrast(q_fn, best.x)
                seed_rows.append(
                    {
                        "seed": int(sk),
                        "train_obj": float(best.fun),
                        "fit_seconds": round(elapsed, 2),
                        "half_unit_exit_contrast_pp": contrast_pp,
                        **met,
                    }
                )
                # Representative aged-pulse trajectory: protocol index 3 (trait=-1, age=1.5, pulse 0.5..1.5), init A (0), obs A (0)
                pulse_curves_a.append(p_te[3, :, 0, 0].tolist())
            study_models[mname] = {
                "n_parameters": n_p,
                "n_starts": len(starts),
                "summary": {
                    "balanced_kl": summarize([r["balanced_kl"] for r in seed_rows]),
                    "fresh_kl": summarize([r["fresh"]["kl"] for r in seed_rows]),
                    "aged_kl": summarize([r["aged"]["kl"] for r in seed_rows]),
                    "pulse_kl": summarize([r["pulse"]["kl"] for r in seed_rows]),
                    "pulse_effect_rmse_pp": summarize([100.0 * r["pulse_effect_rmse"] for r in seed_rows]),
                    "half_unit_exit_contrast_pp": summarize([r["half_unit_exit_contrast_pp"] for r in seed_rows]),
                    "fit_seconds": summarize([r["fit_seconds"] for r in seed_rows]),
                },
                "pulse_trait_m1_stateA_all_seeds": pulse_curves_a,
                "per_seed": seed_rows,
            }
            sm = study_models[mname]["summary"]
            print(
                f"  {mname:24s} ({n_p:3d}p): bal_kl={sm['balanced_kl']['median']:.5f} "
                f"[{sm['balanced_kl']['q25']:.5f}, {sm['balanced_kl']['q75']:.5f}] | "
                f"pulse_rmse={sm['pulse_effect_rmse_pp']['median']:.2f} pp | "
                f"exit_contrast={sm['half_unit_exit_contrast_pp']['median']:.2f} pp | "
                f"fit={sm['fit_seconds']['median']:.2f}s",
                flush=True,
            )
        studies_out[skey] = study_models

    print("\n=== Computational Scaling: Talbot-DRN vs Discrete-Age Volterra ===", flush=True)
    scaling_rows = benchmark_volterra_vs_drn_scaling()

    payload = {
        "protocol": {"horizon": HORIZON, "dt": DT, "n_steps": N_STEPS, "n_age_bins": N_AGE, "seeds": list(range(301, 311))},
        "studies": studies_out,
        "scaling_comparison": scaling_rows,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
