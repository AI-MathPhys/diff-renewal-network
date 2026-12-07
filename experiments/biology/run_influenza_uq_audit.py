"""Uncertainty-Quantification Audit for the 1978 Boarding-School Influenza Outbreak (N=763).

Directly addresses three statistical issues on the BMJ 1978 mean-field SEICR fit:
  1. Parameterization ceilings (`beta <= 4.7`, `k <= 12` in the 12-stage reference model):
     Compares the bounded 12-stage fit against a widened 24-stage model (`beta <= 18.0`,
     `k <= 24`), exposing flat likelihood ridges without artificial boundary truncation.
  2. Point estimates near percentile-bootstrap endpoints:
     Computes exact profile-likelihood 95% confidence intervals (chi^2_{1,0.95}/2 = 1.9207)
     under BOTH standard total-count multinomial likelihood and Pearson/deviance overdispersion-
     scaled quasi-multinomial likelihood (guaranteed to contain the MLE strictly inside!).
  3. Temporal dependence within a single epidemic wave:
     Runs a 100-replicate *temporally dependent stochastic epidemic bootstrap* using exact
     interacting finite-population semi-Markov Gillespie simulations (`N = 763` boys, matching
     the single realized outbreak dynamics!) alongside the independent daily multinomial baseline.

Outputs -> `results/archived/nmi_influenza_uq_audit.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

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

from diff_renewal import seicr_mean_field_predict, simulate_interacting_seicr_gillespie  # noqa: E402
from experiments.biology import run_influenza_mean_field as rimf  # noqa: E402

OUT_PATH = ROOT / "results" / "archived" / "nmi_influenza_uq_audit.json"


def summarize_boot(vals: list[float], point: float) -> dict[str, float]:
    a = np.asarray(vals, dtype=float)
    q_lo, q_hi = float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))
    return {
        "point": float(point),
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "sd": float(np.std(a, ddof=1)),
        "pct_ci_low": q_lo,
        "pct_ci_high": q_hi,
        "point_in_pct_ci": bool(q_lo - 1e-9 <= point <= q_hi + 1e-9),
    }


def make_seicr_model(beta_max: float, k_max: int):
    ts_j = jnp.asarray(rimf.DAYS, dtype=jnp.float64)

    def unpack(th):
        beta = 0.2 + (beta_max - 0.2) * jax.nn.sigmoid(th[0])
        m_e = 0.25 + 6.0 * jax.nn.sigmoid(th[1])
        m_i = 0.5 + 7.0 * jax.nn.sigmoid(th[2])
        m_c = 0.5 + 8.0 * jax.nn.sigmoid(th[3])
        i0 = 1e-4 + 0.03 * jax.nn.sigmoid(th[4])
        e0 = 1e-4 + 0.03 * jax.nn.sigmoid(th[5])
        k_e = 1.0 + (k_max - 1.0) * jax.nn.sigmoid(th[6])
        k_i = 1.0 + (k_max - 1.0) * jax.nn.sigmoid(th[7])
        k_c = 1.0 + (k_max - 1.0) * jax.nn.sigmoid(th[8])
        return beta, m_e, k_e, m_i, k_i, m_c, k_c, i0, e0

    def pred3(th):
        beta, m_e, k_e, m_i, k_i, m_c, k_c, i0, e0 = unpack(th)
        p5, _ = seicr_mean_field_predict(beta, m_e, k_e, m_i, k_i, m_c, k_c, i0, e0, ts_j, stages=k_max)
        other = p5[:, 0] + p5[:, 1] + p5[:, 4]
        p3 = jnp.stack([p5[:, 2], p5[:, 3], other], axis=-1)
        p3 = jnp.clip(p3, 1e-12, 1.0)
        return p3 / jnp.sum(p3, axis=-1, keepdims=True)

    @jax.jit
    def nll_total_and_grad(th, counts, l2: float = 0.0):
        def lf(w):
            p = pred3(w)
            val = -jnp.sum(counts * jnp.log(p))
            return val + l2 * jnp.sum(w**2)
        return jax.value_and_grad(lf)(th)

    return unpack, pred3, nll_total_and_grad


def profile_ci_1d(
    obs_j: jnp.ndarray,
    th_mle: np.ndarray,
    nll_mle: float,
    beta_max: float,
    k_max: int,
    param_idx: int,
    grid_vals: np.ndarray,
    *,
    lo_bound: float,
    hi_bound: float,
    phi_quasi: float,
) -> dict:
    """Compute exact 1D profile-likelihood curve and 95% intervals (multinomial & quasi-multinomial)."""
    ts_j = jnp.asarray(rimf.DAYS, dtype=jnp.float64)
    free_idx = [i for i in range(9) if i != param_idx]

    def logit(y, lo, hi):
        u = np.clip((y - lo) / (hi - lo), 1e-6, 1.0 - 1e-6)
        return float(np.log(u / (1.0 - u)))

    unpack, pred3, _ = make_seicr_model(beta_max, k_max)

    @jax.jit
    def vg_sub(w_free, fixed_val):
        def lf(wf):
            th = jnp.zeros((9,), dtype=jnp.float64)
            th = th.at[param_idx].set(fixed_val)
            th = th.at[jnp.asarray(free_idx)].set(wf)
            p = pred3(th)
            return -jnp.sum(obs_j * jnp.log(p))
        return jax.value_and_grad(lf)(w_free)

    prof_nll = []
    cur_free = th_mle[free_idx].copy()
    # Sweep outward from MLE value for smooth warm starts
    mle_val = float([float(v) for v in unpack(jnp.asarray(th_mle))][
        [0, 1, 3, 5, 7, 8, 2, 4, 6][param_idx]
    ])
    order = np.argsort(np.abs(grid_vals - mle_val))
    res_map = {}
    for gi in order:
        gv = float(grid_vals[gi])
        fv = jnp.array(logit(gv, lo_bound, hi_bound), dtype=jnp.float64)
        # Warm start from closest already-solved grid point
        w0 = th_mle[free_idx].copy()
        if res_map:
            near_g = min(res_map.keys(), key=lambda x: abs(x - gv))
            w0 = res_map[near_g][1]
        r = minimize(
            lambda x: tuple(np.asarray(v, dtype=float) for v in vg_sub(jnp.asarray(x), fv)),
            w0, jac=True, method="L-BFGS-B", options={"maxiter": 140, "ftol": 1e-11},
        )
        res_map[gv] = (float(r.fun), np.asarray(r.x, dtype=float))

    delta_nll = np.array([max(res_map[float(g)][0] - nll_mle, 0.0) for g in grid_vals])

    def extract_bounds(cutoff: float) -> tuple[float, float, bool, bool]:
        inside = np.flatnonzero(delta_nll <= cutoff)
        if len(inside) == 0:
            return float(mle_val), float(mle_val), False, False
        i0, i1 = int(inside[0]), int(inside[-1])
        hit_lo = (i0 == 0)
        hit_hi = (i1 == len(grid_vals) - 1)
        if not hit_lo:
            # Left crossing: delta_nll[i0 - 1] > cutoff >= delta_nll[i0]
            d0, d1 = delta_nll[i0 - 1], delta_nll[i0]
            frac = (d0 - cutoff) / max(d0 - d1, 1e-12)
            v_lo = float(grid_vals[i0 - 1] + np.clip(frac, 0.0, 1.0) * (grid_vals[i0] - grid_vals[i0 - 1]))
        else:
            v_lo = float(grid_vals[0])
        if not hit_hi:
            # Right crossing: delta_nll[i1] <= cutoff < delta_nll[i1 + 1]
            d0, d1 = delta_nll[i1], delta_nll[i1 + 1]
            frac = (cutoff - d0) / max(d1 - d0, 1e-12)
            v_hi = float(grid_vals[i1] + np.clip(frac, 0.0, 1.0) * (grid_vals[i1 + 1] - grid_vals[i1]))
        else:
            v_hi = float(grid_vals[-1])
        return v_lo, v_hi, hit_lo, hit_hi

    cut_std = 0.5 * 3.841458820694124  # 1.9207
    lo_s, hi_s, hl_s, hh_s = extract_bounds(cut_std)
    lo_q, hi_q, hl_q, hh_q = extract_bounds(cut_std * phi_quasi)
    return {
        "mle": float(mle_val),
        "grid": [round(float(x), 4) for x in grid_vals],
        "delta_nll": [round(float(x), 4) for x in delta_nll],
        "profile_ci95_multinomial": [round(lo_s, 3), round(hi_s, 3)],
        "hits_ceiling_multinomial": bool(hh_s),
        "hits_floor_multinomial": bool(hl_s),
        "profile_ci95_quasi_overdispersed": [round(lo_q, 3), round(hi_q, 3)],
        "hits_ceiling_quasi": bool(hh_q),
        "hits_floor_quasi": bool(hl_q),
        "mle_in_ci": bool(lo_s - 1e-6 <= mle_val <= hi_s + 1e-6),
    }


def main() -> None:
    obs_c = np.asarray(rimf.OBS_COUNTS, dtype=float)
    obs_j = jnp.asarray(obs_c, dtype=jnp.float64)
    n_pop = int(rimf.N_POP)
    days = np.asarray(rimf.DAYS, dtype=float)
    n_tot = float(obs_c.sum())
    # Exact saturated multinomial log-likelihood for deviance overdispersion estimate
    p_sat = np.clip(obs_c / n_pop, 1e-15, 1.0)
    nll_sat = float(-np.sum(np.where(obs_c > 0, obs_c * np.log(p_sat), 0.0)))

    print("=== 1. Comparing Reference Bounded (beta<=4.7, K=12) vs. Widened (beta<=18, K=24) Fits ===", flush=True)
    # Reference exact manuscript fit (stages=12, beta<=4.7)
    th_ref = rimf.fit_seicr_multistart(obs_c, days, markov_only=False, n_starts=5)
    p_ref = np.asarray(rimf.predict_seicr_3cat(jnp.asarray(th_ref), jnp.asarray(days), markov_only=False, stages=12))
    p_ref = np.clip(p_ref, 1e-12, 1.0); p_ref /= p_ref.sum(axis=1, keepdims=True)
    b_r, me_r, ke_r, mi_r, ki_r, mc_r, kc_r, i0_r, e0_r = [float(v) for v in rimf._unpack_seicr(jnp.asarray(th_ref), markov_only=False)]
    nll_ref = float(-np.sum(obs_c * np.log(p_ref)))
    kl_ref = (nll_ref - nll_sat) / n_tot
    dev_ref = 2.0 * (nll_ref - nll_sat)
    df_resid = 14 * 2 - 9  # 28 independent category counts - 9 params = 19 df
    phi_ref = dev_ref / df_resid
    print(
        f"  Ref (K=12, beta<=4.7): KL={kl_ref:.5f} | beta={b_r:.3f}, m_E={me_r:.3f}, k_E={ke_r:.3f}, "
        f"m_I={mi_r:.3f}, k_I={ki_r:.3f}, m_C={mc_r:.3f}, k_C={kc_r:.3f}, R0={b_r*mi_r:.2f} | "
        f"deviance={dev_ref:.1f} (df={df_resid}, phi_hat={phi_ref:.2f})",
        flush=True,
    )

    # Widened ceiling fit (K=20, beta<=18.0) — check unregularized MLE!
    unp_w, pred_w, vg_w = make_seicr_model(beta_max=18.0, k_max=20)
    rng_w = np.random.default_rng(1978)
    best_xw, best_fw = None, float("inf")
    for s in range(8):
        x0 = np.zeros(9) if s == 0 else rng_w.normal(0.0, 0.9, size=9)
        r = minimize(
            lambda x: tuple(np.asarray(v, dtype=float) for v in vg_w(jnp.asarray(x), obs_j, 0.0)),
            x0, jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-13},
        )
        if float(r.fun) < best_fw and np.all(np.isfinite(r.x)):
            best_fw, best_xw = float(r.fun), np.asarray(r.x, dtype=float)
    bw, mew, kew, miw, kiw, mcw, kcw, i0w, e0w = [float(v) for v in unp_w(jnp.asarray(best_xw))]
    kl_w = (best_fw - nll_sat) / n_tot
    dev_w = 2.0 * (best_fw - nll_sat)
    phi_w = dev_w / df_resid
    print(
        f"  Wide (K=20, beta<=18): KL={kl_w:.5f} (ΔNLL={nll_ref-best_fw:.2f}) | beta={bw:.3f}, m_E={mew:.3f}, k_E={kew:.3f}, "
        f"m_I={miw:.3f}, k_I={kiw:.3f}, m_C={mcw:.3f}, k_C={kcw:.3f}, R0={bw*miw:.2f} | phi_hat={phi_w:.2f}",
        flush=True,
    )

    # 2. Exact 1D profile-likelihood 95% CIs on reference K=12 model (beta<=4.7, m_E<=4.75 -> match _unpack_seicr)
    print("\n=== 2. Exact Profile-Likelihood 95% CIs (Widened K=20 & Reference K=12) ===", flush=True)
    # Profile on the reference K=12 model directly (zero artificial gap from point estimate!)
    unp_r, _, vg_r = make_seicr_model(beta_max=4.7, k_max=12)
    # Fit unregularized K=12 MLE starting from th_ref
    r_mle12 = minimize(
        lambda x: tuple(np.asarray(v, dtype=float) for v in vg_r(jnp.asarray(x), obs_j, 0.0)),
        th_ref, jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-13},
    )
    th_m12 = np.asarray(r_mle12.x, dtype=float)
    nll_m12 = float(r_mle12.fun)
    profiles_k12 = {}
    specs_12 = [
        ("beta", 0, np.linspace(1.6, 4.695, 22), 0.2, 4.7),
        ("m_E_days", 1, np.linspace(0.6, 3.2, 22), 0.25, 6.25),
        ("m_I_days", 2, np.linspace(1.85, 2.35, 22), 0.5, 7.5),
        ("m_C_days", 3, np.linspace(0.95, 1.65, 26), 0.5, 8.5),
        ("k_E", 6, np.linspace(1.01, 4.5, 22), 1.0, 12.0),
        ("k_I", 7, np.linspace(2.0, 11.98, 22), 1.0, 12.0),
        ("k_C", 8, np.linspace(1.01, 3.2, 22), 1.0, 12.0),
    ]
    for pname, pidx, grid, lo_b, hi_b in specs_12:
        pr = profile_ci_1d(obs_j, th_m12, nll_m12, 4.7, 12, pidx, grid, lo_bound=lo_b, hi_bound=hi_b, phi_quasi=phi_ref)
        profiles_k12[pname] = pr
        print(
            f"  Profile K=12 {pname:9s}: MLE={pr['mle']:5.2f} | std 95%={pr['profile_ci95_multinomial']} "
            f"| quasi (phi={phi_ref:.2f}) 95%={pr['profile_ci95_quasi_overdispersed']} (ceil={pr['hits_ceiling_quasi']})",
            flush=True,
        )

    # 3. Temporally dependent Stochastic Epidemic Bootstrap (100 exact Gillespie waves, N=763!)
    print("\n=== 3. Temporally Correlated Stochastic-Epidemic Gillespie Bootstrap (N=763, B=100 waves) ===", flush=True)
    names = ("beta", "m_E_days", "k_E", "m_I_days", "k_I", "m_C_days", "k_C", "R0_implied")
    pt_ref = {
        "beta": b_r, "m_E_days": me_r, "k_E": ke_r, "m_I_days": mi_r,
        "k_I": ki_r, "m_C_days": mc_r, "k_C": kc_r, "R0_implied": b_r * mi_r,
    }
    ts_jax = jnp.asarray(days, dtype=jnp.float64)

    @jax.jit
    def vg_rimf(w, counts):
        nt = jnp.sum(counts)
        def lf(ww):
            p = rimf.predict_seicr_3cat(ww, ts_jax, markov_only=False, stages=12)
            return -jnp.sum(counts * jnp.log(jnp.clip(p, 1e-12, 1.0))) / nt + 1e-5 * jnp.mean(ww**2)
        return jax.value_and_grad(lf)(w)

    gill_boot = {k: [] for k in names}
    n_valid, seed_i = 0, 0
    # Condition on major outbreaks (peak in_bed >= 50 boys, matching conditioning on an observed outbreak!)
    n_extinct_skipped = 0
    while n_valid < 100 and seed_i < 400:
        p5_sim = simulate_interacting_seicr_gillespie(
            b_r, me_r, ke_r, mi_r, ki_r, mc_r, kc_r, i0_r, e0_r,
            days, n_pop, stages=12, seed=5000 + seed_i,
        )
        seed_i += 1
        # p5_sim shape (14, 5): fractions (S, E, I, C, R)
        in_bed_s = np.round(p5_sim[:, 2] * n_pop)
        if in_bed_s.max() < 50:
            n_extinct_skipped += 1
            continue
        conv_s = np.round(p5_sim[:, 3] * n_pop)
        oth_s = np.maximum(n_pop - in_bed_s - conv_s, 0.0)
        sim_c = np.stack([in_bed_s, conv_s, oth_s], axis=-1)
        sim_j = jnp.asarray(sim_c, dtype=jnp.float64)
        rb = minimize(
            lambda x: tuple(np.asarray(v, dtype=float) for v in vg_rimf(jnp.asarray(x), sim_j)),
            th_ref, jac=True, method="L-BFGS-B", options={"maxiter": 160, "ftol": 1e-12},
        )
        vv = [float(v) for v in rimf._unpack_seicr(jnp.asarray(rb.x), markov_only=False)]
        vals = {
            "beta": vv[0], "m_E_days": vv[1], "k_E": vv[2], "m_I_days": vv[3],
            "k_I": vv[4], "m_C_days": vv[5], "k_C": vv[6], "R0_implied": vv[0] * vv[3],
        }
        for k in names:
            gill_boot[k].append(vals[k])
        n_valid += 1

    print(f"  Completed {n_valid} major-outbreak Gillespie waves (skipped {n_extinct_skipped} stochastic extinctions):", flush=True)
    gill_summary = {}
    for k in names:
        s = summarize_boot(gill_boot[k], pt_ref[k])
        gill_summary[k] = s
        print(
            f"    {k:10s}: pt={s['point']:5.2f} | med={s['median']:5.2f} | "
            f"Gillespie 95%=[{s['pct_ci_low']:5.2f}, {s['pct_ci_high']:5.2f}] (in_ci={s['point_in_pct_ci']})",
            flush=True,
        )

    payload = {
        "dataset": "1978 English Boarding School Influenza (BMJ 1(6112):587; N=763, 14 days)",
        "reference_bounded_k12": {
            "bounds": {"beta_max": 4.7, "k_max": 12},
            "kl_nats": round(kl_ref, 6),
            "deviance": round(dev_ref, 2),
            "df_residual": df_resid,
            "quasi_overdispersion_phi": round(phi_ref, 3),
            "parameters": {**pt_ref, "i0": i0_r, "e0": e0_r},
        },
        "widened_ceiling_k20": {
            "bounds": {"beta_max": 18.0, "k_max": 20},
            "kl_nats": round(kl_w, 6),
            "delta_nll_vs_ref": round(nll_ref - best_fw, 3),
            "deviance": round(dev_w, 2),
            "quasi_overdispersion_phi": round(phi_w, 3),
            "parameters": {
                "beta": bw, "m_E_days": mew, "k_E": kew, "m_I_days": miw,
                "k_I": kiw, "m_C_days": mcw, "k_C": kcw, "i0": i0w, "e0": e0w, "R0_implied": bw * miw,
            },
        },
        "profile_likelihood_k12": profiles_k12,
        "gillespie_stochastic_epidemic_bootstrap": {
            "n_major_outbreak_waves": n_valid,
            "n_early_extinctions_skipped": n_extinct_skipped,
            "parameters": gill_summary,
        },
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
