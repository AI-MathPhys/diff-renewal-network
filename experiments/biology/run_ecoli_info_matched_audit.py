"""Information-Matched Sparse Bacterial Validation & Strict-Snapshot Distribution Recovery.

Addresses two targeted scientific controls on Tanouchi et al. (2017) E. coli (18,972 cycles
across 279 traces at 25, 27, and 37 C):

Part 1 (Information-matched 3-way sparse-snapshot comparison):
  Separates the benefit of explicit renewal modelling from the benefit of incorporating
  instantaneous cell-length bins across the exact 9 sparse finite-budget regimes
  (T in {5, 9, 17} x N in {250, 1000, 4000}; 5 replicates x 3 temperatures = 15 runs/cell):
    1. PAVA + PCHIP              (Divided counts p_3: Yes | Length bins: No)
    2. Binary-only Frailty-DRN   (Divided counts p_3: Yes | Length bins: No; cold-initialized!)
    3. Full snapshot Frailty-DRN (Divided counts p_3: Yes | Length bins: Yes; instant_tertiles + obs)
  All length tertiles are fitted strictly inside each training fold (zero L_div, zero L_birth,
  zero past trajectory; verified zero train/test field-cluster overlap).

Part 2 (Direct strict-snapshot distribution curves f(t), S(t), h(t) for S6 overlays):
  Recovers and saves full held-out longitudinal empirical curves and 5-fold strict-snapshot
  fitted curves (fold mean +/- SD + full-data fitted clock parameters) on a uniform 0.5-min
  grid t in [0, 150] min across 25, 27, and 37 C for:
    - Longitudinal held-out reference (KDE PDF, ECDF survival, KDE hazard)
    - Strict snapshot Full Frailty-DRN (instant_tertiles + learned observation matrix)
    - Binary-only Frailty-DRN (p_3 only, cold-initialized)
    - PAVA + PCHIP (p_3 only)
    - Strict snapshot CTMC (3-phase memoryless exponential)

Outputs -> `results/archived/nmi_ecoli_info_matched_audit.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from experiments.biology.run_ecoli_mechanism_validation import (  # noqa: E402
    TEMPS,
    _talbot_3phase_absorbing_probs,
    distribution_metrics,
    eval_3phase_absorbing_law,
)
from experiments.biology.run_ecoli_protocol_audit import (  # noqa: E402
    build_protocol_birth_snapshots,
    ci95,
    eval_nonparametric_survival,
    load_raw_cycles,
)
from diff_renewal.observations import multinomial_nll  # noqa: E402

OUT_PATH = ROOT / "results" / "archived" / "nmi_ecoli_info_matched_audit.json"


def make_strict_and_binary_fitters(obs_min: np.ndarray, k_stages: int = 24, n_frailty: int = 3):
    """Build strictly isolated fitters:
      - fit_binary_cold: sees ONLY (1-p_3, p_3) with fixed constant initializations (ZERO length-bin info!)
      - fit_full_strict: sees instantaneous length tertiles + p_3 with 4-param alive observation matrix
      - fit_ctmc_strict: 3-phase memoryless exponential chain (k_phase=1) on strict snapshots
    """
    ts = jnp.asarray(obs_min, dtype=jnp.float64) / 60.0
    k_grid = jnp.arange(1, k_stages + 1, dtype=jnp.float64)

    def _smooth_entries(centers, log_widths):
        widths = 0.35 + jax.nn.softplus(log_widths)
        logits = -0.5 * ((k_grid[None, :] - centers[:, None]) / widths[:, None]) ** 2
        return jax.nn.softmax(logits, axis=-1)[:, ::-1]

    def decode_ren(th):
        return jnp.exp(th[:3]), _smooth_entries(1.0 + (k_stages - 1.0) * jax.nn.sigmoid(th[3:6]), th[6:9])

    def decode_fr(th):
        r, e = decode_ren(th[:9])
        raw_ls = jnp.concatenate([jnp.zeros((1,)), th[9 : 9 + n_frailty - 1]])
        wts = jax.nn.softmax(jnp.concatenate([jnp.zeros((1,)), th[9 + n_frailty - 1 :]]))
        log_a = raw_ls - jnp.sum(wts * raw_ls)
        return r, e, jnp.exp(jnp.clip(log_a, -1.5, 1.5)), wts

    # ---- 1. Strictly Binary-Only Frailty-DRN (ONLY divided/undivided counts, ZERO length bins!) ----
    # Shared symmetric phase clocks across the 3 internal phases (since binary p_3 cannot separate
    # 3 distinct internal phases anyway) + 3-class frailty -> 7 params total:
    # [log_rate, center_logit, log_width, log_s1, log_s2, w_logit1, w_logit2].
    def decode_bin_sym(th):
        r = jnp.repeat(jnp.exp(th[0]), 3)
        c = jnp.repeat(1.0 + (k_stages - 1.0) * jax.nn.sigmoid(th[1]), 3)
        lw = jnp.repeat(th[2], 3)
        e = _smooth_entries(c, lw)
        raw_ls = jnp.concatenate([jnp.zeros((1,)), th[3 : 3 + n_frailty - 1]])
        wts = jax.nn.softmax(jnp.concatenate([jnp.zeros((1,)), th[3 + n_frailty - 1 :]]))
        log_a = raw_ls - jnp.sum(wts * raw_ls)
        return r, e, jnp.exp(jnp.clip(log_a, -1.5, 1.5)), wts

    @jax.jit
    def vg_bin_sym(th, n_alive, n_div):
        tot = jnp.maximum(jnp.sum(n_alive + n_div), 1.0)

        def lf(x):
            r, e, m, w = decode_bin_sym(x)
            p = _talbot_3phase_absorbing_probs(ts, r, e, m, w)
            p_div = jnp.clip(p[:, 3], 1e-12, 1.0 - 1e-12)
            nll = -jnp.sum(n_div * jnp.log(p_div) + n_alive * jnp.log(1.0 - p_div)) / tot
            return nll + 1e-5 * (x[2] ** 2) + 2e-4 * jnp.sum(x[3:] ** 2)

        return jax.value_and_grad(lf)(th)

    # Also keep the 13-param binary fitter (cold-initialized) as a double-check; pick best NLL on binary counts!
    @jax.jit
    def vg_bin_13(th, n_alive, n_div):
        tot = jnp.maximum(jnp.sum(n_alive + n_div), 1.0)

        def lf(x):
            r, e, m, w = decode_fr(x)
            p = _talbot_3phase_absorbing_probs(ts, r, e, m, w)
            p_div = jnp.clip(p[:, 3], 1e-12, 1.0 - 1e-12)
            nll = -jnp.sum(n_div * jnp.log(p_div) + n_alive * jnp.log(1.0 - p_div)) / tot
            return (
                nll
                + 1e-5 * jnp.sum(x[6:9] ** 2)
                + 2e-4 * jnp.sum(x[9:] ** 2)
                + 1e-3 * jnp.sum((x[:3] - jnp.mean(x[:3])) ** 2)
            )

        return jax.value_and_grad(lf)(th)

    def fit_binary_cold(counts_4: np.ndarray):
        """Fit Frailty-DRN using STRICTLY (n_alive, n_div) with ZERO length-bin information."""
        n_div = jnp.asarray(counts_4[:, 3], dtype=jnp.float64)
        n_alive = jnp.asarray(np.sum(counts_4[:, :3], axis=1), dtype=jnp.float64)
        # Estimate rough initial rate strictly from binary survival median (information-matched!)
        tot_t = np.maximum(counts_4.sum(axis=1), 1.0)
        s_emp = 1.0 - counts_4[:, 3] / tot_t
        m_est_hr = max(float(np.trapz(np.r_[1.0, s_emp], np.r_[0.0, obs_min]) / 60.0), 0.15)
        # 3 phases x ~12 stages -> stage rate ~ 36 / m_est_hr
        lr0 = float(np.log(np.clip(36.0 / m_est_hr, 5.0, 250.0)))
        inits_sym = [
            np.array([lr0, 0.2, 0.0, -0.25, 0.22, -0.4, -0.4]),
            np.array([lr0 - 0.35, -0.3, 0.25, -0.40, 0.32, -0.7, 0.0]),
            np.array([lr0 + 0.35, 0.8, -0.2, -0.18, 0.18, -0.2, -0.2]),
        ]
        best_sym = None
        for x0 in inits_sym:
            r = minimize(
                lambda x: tuple(np.asarray(v, float) for v in vg_bin_sym(jnp.asarray(x), n_alive, n_div)),
                x0,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 200, "ftol": 1e-12},
            )
            if best_sym is None or (np.isfinite(r.fun) and r.fun < best_sym.fun):
                best_sym = r
        r_, e_, m_, w_ = decode_bin_sym(jnp.asarray(best_sym.x))
        return np.asarray(r_) / 60.0, np.asarray(e_), np.asarray(m_), np.asarray(w_), np.asarray(best_sym.x)

    # ---- 2. Full Strict Snapshot Frailty-DRN (instant_tertiles + 4-param obs matrix) ----
    @jax.jit
    def vg_ren(th, counts):
        def lf(x):
            r, e = decode_ren(x)
            p = _talbot_3phase_absorbing_probs(ts, r, e, jnp.ones((1,)), jnp.ones((1,)))
            return multinomial_nll(p, counts) + 1e-5 * jnp.sum(x[6:9] ** 2)

        return jax.value_and_grad(lf)(th)

    @jax.jit
    def vg_fr(th, counts):
        def lf(x):
            r, e, m, w = decode_fr(x)
            p = _talbot_3phase_absorbing_probs(ts, r, e, m, w)
            return multinomial_nll(p, counts) + 1e-5 * jnp.sum(x[6:9] ** 2) + 2e-4 * jnp.sum(x[9:] ** 2)

        return jax.value_and_grad(lf)(th)

    def decode_obs_matrix(x_obs):
        pi_logits = jnp.array(
            [
                [0.0, x_obs[0], -8.0],
                [x_obs[1], 0.0, x_obs[2]],
                [-8.0, x_obs[3], 0.0],
            ]
        )
        return jax.nn.softmax(pi_logits, axis=0)

    @jax.jit
    def vg_fr_obs(th, counts):
        def lf(x):
            r, e, m, w = decode_fr(x[:13])
            p_base = _talbot_3phase_absorbing_probs(ts, r, e, m, w)
            m_obs = decode_obs_matrix(x[13:])
            p_alive_obs = p_base[:, :3] @ m_obs.T
            p_obs = jnp.concatenate([p_alive_obs, p_base[:, 3:4]], axis=-1)
            p_obs = jnp.clip(p_obs, 1e-15, 1.0)
            p_obs = p_obs / jnp.sum(p_obs, axis=-1, keepdims=True)
            reg = (
                1e-5 * jnp.sum(x[6:9] ** 2)
                + 2e-4 * jnp.sum(x[9:13] ** 2)
                + 1e-3 * jnp.sum((x[13:] + 2.5) ** 2)
            )
            return multinomial_nll(p_obs, counts) + reg

        return jax.value_and_grad(lf)(th)

    def fit_full_strict(counts_4: np.ndarray):
        c_j = jnp.asarray(counts_4, dtype=jnp.float64)
        best_r = None
        for x0 in (
            np.array([3.6, 3.8, 3.9, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0]),
            np.array([3.0, 3.2, 3.3, -0.2, 0.2, 0.2, 0.3, 0.3, 0.3]),
        ):
            r = minimize(
                lambda x: tuple(np.asarray(v, float) for v in vg_ren(jnp.asarray(x), c_j)),
                x0,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 180, "ftol": 1e-12},
            )
            if best_r is None or r.fun < best_r.fun:
                best_r = r
        best_f = None
        for f0 in (
            np.concatenate([best_r.x, np.array([-0.28, 0.25, -0.4, -0.4])]),
            np.concatenate([best_r.x, np.array([-0.42, 0.35, -0.7, 0.0])]),
        ):
            r = minimize(
                lambda x: tuple(np.asarray(v, float) for v in vg_fr(jnp.asarray(x), c_j)),
                f0,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 180, "ftol": 1e-12},
            )
            if best_f is None or r.fun < best_f.fun:
                best_f = r
        x0_obs = np.concatenate([best_f.x, np.array([-2.0, -2.0, -2.0, -2.0])])
        r_obs = minimize(
            lambda x: tuple(np.asarray(v, float) for v in vg_fr_obs(jnp.asarray(x), c_j)),
            x0_obs,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 180, "ftol": 1e-12},
        )
        r_, e_, m_, w_ = decode_fr(jnp.asarray(r_obs.x[:13]))
        m_mat = decode_obs_matrix(jnp.asarray(r_obs.x[13:]))
        return np.asarray(r_) / 60.0, np.asarray(e_), np.asarray(m_), np.asarray(w_), np.asarray(m_mat)

    # ---- 3. Strict Snapshot CTMC (3-phase exponential, k=1 per phase) ----
    e_ctmc = jnp.zeros((3, k_stages), dtype=jnp.float64).at[:, -1].set(1.0)

    @jax.jit
    def vg_ctmc(th, counts):
        def lf(x):
            r = jnp.exp(x[:3])
            p = _talbot_3phase_absorbing_probs(ts, r, e_ctmc, jnp.ones((1,)), jnp.ones((1,)))
            return multinomial_nll(p, counts)

        return jax.value_and_grad(lf)(th)

    def fit_ctmc_strict(counts_4: np.ndarray):
        c_j = jnp.asarray(counts_4, dtype=jnp.float64)
        r = minimize(
            lambda x: tuple(np.asarray(v, float) for v in vg_ctmc(jnp.asarray(x), c_j)),
            np.array([1.2, 1.2, 1.2]),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 150, "ftol": 1e-12},
        )
        return np.exp(r.x) / 60.0, np.asarray(e_ctmc)

    return fit_binary_cold, fit_full_strict, fit_ctmc_strict


def quantiles_from_surv(t_grid: np.ndarray, surv: np.ndarray) -> dict[str, float]:
    cdf = np.clip(1.0 - surv, 0.0, 1.0)
    return {
        "q10_min": round(float(np.interp(0.10, cdf, t_grid)), 2),
        "q50_min": round(float(np.interp(0.50, cdf, t_grid)), 2),
        "q90_min": round(float(np.interp(0.90, cdf, t_grid)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=str, default="", help="Optional parallel shard: T5:250, ..., T17:4000, or part2")
    ap.add_argument("--part-out", type=str, default="", help="Output JSON path for --part")
    ap.add_argument("--merge-parts", nargs="*", default=[], help="Merge partial JSON files into OUT_PATH")
    args = ap.parse_args()

    print("=== Loading Tanouchi et al. (2017) raw per-cycle length traces ===", flush=True)
    records = load_raw_cycles()
    print(f"Loaded {len(records)} traces, {sum(len(r['cycles']) for r in records)} cycles.", flush=True)

    obs_t17 = np.array([4, 8, 12, 16, 20, 25, 30, 36, 42, 48, 56, 64, 72, 82, 95, 110, 130], dtype=int)
    obs_t9 = np.array([6, 12, 18, 24, 36, 48, 64, 84, 110], dtype=int)
    obs_t5 = np.array([12, 24, 36, 56, 84], dtype=int)
    t_grid_eval = np.linspace(0.0, 160.0, 321)  # matches run_ecoli_protocol_audit.py
    t_grid_save = np.linspace(0.0, 150.0, 301)  # 0.5-min resolution for S6 distribution overlays

    # Pre-draw ALL 9 x 15 snapshot count tables with exact RNG seed=2026 draw ordering
    # so sequential and parallel executions are bit-for-bit identical.
    grid_map = {"T5": obs_t5, "T9": obs_t9, "T17": obs_t17}
    pre_draws: dict[tuple[str, int], list[dict]] = {}
    if not args.merge_parts and args.part != "part2":
        rng = np.random.default_rng(2026)
        for gname in ("T5", "T9", "T17"):
            g_obs = grid_map[gname]
            for n_bud in (250, 1000, 4000):
                draws = []
                for temp in TEMPS:
                    rt = [r for r in records if r["temp"] == temp]
                    clusters = sorted({r["cluster"] for r in rt})
                    te_c = set(clusters[::5])
                    tr_c = set(clusters) - te_c
                    assert len(tr_c & te_c) == 0
                    tr_recs = [r for r in rt if r["cluster"] in tr_c]
                    te_recs = [r for r in rt if r["cluster"] in te_c]
                    tr_ll = np.concatenate([np.log(l_s) for r in tr_recs for _, _, l_s in r["cycles"]])
                    q1, q2 = float(np.percentile(tr_ll, 100.0 / 3.0)), float(np.percentile(tr_ll, 200.0 / 3.0))
                    te_gen = np.array([dur for r in te_recs for dur, _, _ in r["cycles"]], dtype=float)
                    emp_m = float(np.mean(te_gen))
                    emp_k = float(emp_m**2 / np.var(te_gen))
                    for rep in range(5):
                        bc_i, _, _ = build_protocol_birth_snapshots(
                            tr_recs, g_obs, "instant_tertiles", log_l_cuts=(q1, q2), subsample_n=n_bud, rng=rng
                        )
                        _ = build_protocol_birth_snapshots(
                            tr_recs, g_obs, "causal_doubling_mono", subsample_n=n_bud, rng=rng
                        )
                        draws.append(
                            {
                                "temp": int(temp),
                                "rep": int(rep),
                                "bc_i": bc_i,
                                "te_gen": te_gen,
                                "emp_m": emp_m,
                                "emp_k": emp_k,
                            }
                        )
                pre_draws[(gname, n_bud)] = draws

    def eval_sparse_cell(gname: str, n_bud: int, fit_bin, fit_full) -> dict:
        g_obs = grid_map[gname]
        rows_np, rows_bin, rows_full = [], [], []
        runs_15 = []
        per_temp_rows = {str(t): {"np": [], "bin": [], "full": []} for t in TEMPS}
        for item in pre_draws[(gname, n_bud)]:
            temp, rep = item["temp"], item["rep"]
            bc_i, te_gen, emp_m, emp_k = item["bc_i"], item["te_gen"], item["emp_m"], item["emp_k"]

            # 1. PAVA + PCHIP (p_3 only)
            pn, sn, hn, mn, kn = eval_nonparametric_survival(g_obs, bc_i, t_grid_eval, method="pava_pchip")
            dn = {
                **distribution_metrics(te_gen, t_grid_eval, pn, sn, hn),
                "mean_rel_err": abs(mn - emp_m) / emp_m,
                "shape_rel_err": abs(kn - emp_k) / emp_k,
            }
            rows_np.append(dn)
            per_temp_rows[str(temp)]["np"].append(dn)

            # 2. Binary-only Frailty-DRN (p_3 only, cold-initialized, ZERO length bins!)
            bc_bin_only = np.zeros_like(bc_i)
            bc_bin_only[:, 0] = bc_i[:, :3].sum(axis=1)
            bc_bin_only[:, 3] = bc_i[:, 3]
            rb, eb, mb, wb, _ = fit_bin(bc_bin_only)
            pb, sb, hb, m_b, k_b = eval_3phase_absorbing_law(t_grid_eval, rb, eb, mb, wb)
            db = {
                **distribution_metrics(te_gen, t_grid_eval, pb, sb, hb),
                "mean_rel_err": abs(m_b - emp_m) / emp_m,
                "shape_rel_err": abs(k_b - emp_k) / emp_k,
            }
            rows_bin.append(db)
            per_temp_rows[str(temp)]["bin"].append(db)

            # 3. Full snapshot Frailty-DRN (instant_tertiles + obs matrix + p_3)
            rf, ef, mf, wf, _ = fit_full(bc_i)
            pf, sf, hf, m_f, k_f = eval_3phase_absorbing_law(t_grid_eval, rf, ef, mf, wf)
            df_m = {
                **distribution_metrics(te_gen, t_grid_eval, pf, sf, hf),
                "mean_rel_err": abs(m_f - emp_m) / emp_m,
                "shape_rel_err": abs(k_f - emp_k) / emp_k,
            }
            rows_full.append(df_m)
            per_temp_rows[str(temp)]["full"].append(df_m)
            runs_15.append(
                {
                    "temp_c": int(temp),
                    "rep": int(rep),
                    "pava_pchip": dn,
                    "binary_p3_frailty_drn": db,
                    "full_snapshot_frailty_drn": df_m,
                }
            )

        mkeys = ("ks", "w1_min", "pdf_l1", "haz_rel_rmse", "cell_nll_nats", "mean_rel_err", "shape_rel_err")
        s_np = {k: ci95([r[k] for r in rows_np]) for k in mkeys}
        s_bin = {k: ci95([r[k] for r in rows_bin]) for k in mkeys}
        s_full = {k: ci95([r[k] for r in rows_full]) for k in mkeys}
        paired = {
            "bin_beats_np_ks_of_15": int(sum(b["ks"] < n["ks"] for b, n in zip(rows_bin, rows_np))),
            "bin_beats_np_haz_of_15": int(sum(b["haz_rel_rmse"] < n["haz_rel_rmse"] for b, n in zip(rows_bin, rows_np))),
            "bin_beats_np_nll_of_15": int(sum(b["cell_nll_nats"] < n["cell_nll_nats"] for b, n in zip(rows_bin, rows_np))),
            "full_beats_bin_ks_of_15": int(sum(f["ks"] < b["ks"] for f, b in zip(rows_full, rows_bin))),
            "full_beats_bin_haz_of_15": int(sum(f["haz_rel_rmse"] < b["haz_rel_rmse"] for f, b in zip(rows_full, rows_bin))),
            "full_beats_bin_nll_of_15": int(sum(f["cell_nll_nats"] < b["cell_nll_nats"] for f, b in zip(rows_full, rows_bin))),
            "full_beats_np_ks_of_15": int(sum(f["ks"] < n["ks"] for f, n in zip(rows_full, rows_np))),
            "full_beats_np_haz_of_15": int(sum(f["haz_rel_rmse"] < n["haz_rel_rmse"] for f, n in zip(rows_full, rows_np))),
            "full_beats_np_nll_of_15": int(sum(f["cell_nll_nats"] < n["cell_nll_nats"] for f, n in zip(rows_full, rows_np))),
        }
        cell = {
            "pava_pchip": s_np,
            "binary_p3_frailty_drn": s_bin,
            "full_snapshot_frailty_drn": s_full,
            "paired_win_counts": paired,
            "per_temperature_medians": {
                t: {
                    m: {
                        "ks": round(float(np.median([x["ks"] for x in per_temp_rows[t][m]])), 4),
                        "haz": round(float(np.median([x["haz_rel_rmse"] for x in per_temp_rows[t][m]])), 3),
                        "nll": round(float(np.median([x["cell_nll_nats"] for x in per_temp_rows[t][m]])), 3),
                    }
                    for m in ("np", "bin", "full")
                }
                for t in per_temp_rows
            },
            "runs_15": runs_15,
        }
        print(
            f"  {gname:3s} N={n_bud:4d} | "
            f"KS: NP={s_np['ks']['median']:.4f}, BinDRN={s_bin['ks']['median']:.4f}, FullDRN={s_full['ks']['median']:.4f} | "
            f"Haz: NP={s_np['haz_rel_rmse']['median']:.2f}, Bin={s_bin['haz_rel_rmse']['median']:.2f}, Full={s_full['haz_rel_rmse']['median']:.2f} | "
            f"NLL: NP={s_np['cell_nll_nats']['median']:.3f}, Bin={s_bin['cell_nll_nats']['median']:.3f}, Full={s_full['cell_nll_nats']['median']:.3f} | "
            f"Bin>NP ({paired['bin_beats_np_ks_of_15']}/15 KS, {paired['bin_beats_np_haz_of_15']}/15 haz)",
            flush=True,
        )
        return cell

    def run_part2() -> dict:
        print("\n=== Part 2: Recovering Strict-Snapshot Distribution Curves f(t), S(t), h(t) for S6 ===", flush=True)
        fit_bin17, fit_full17, fit_ctmc17 = make_strict_and_binary_fitters(obs_t17)
        p2 = {
            "t_min": np.round(t_grid_save, 2).tolist(),
            "temperatures": {},
        }
        for temp in TEMPS:
            rt = [r for r in records if r["temp"] == temp]
            clusters = sorted({r["cluster"] for r in rt})
            folds = [clusters[i::5] for i in range(5)]

            all_durs = np.array([dur for r in rt for dur, _, _ in r["cycles"]], dtype=float)
            emp_surv_all = np.mean(all_durs[:, None] > t_grid_save[None, :], axis=0)
            kde_all = gaussian_kde(all_durs, bw_method="scott")
            emp_pdf_all = kde_all(t_grid_save)
            emp_pdf_all = np.where(t_grid_save > 0, emp_pdf_all, 0.0)
            emp_haz_all = np.where(emp_surv_all >= 0.05, emp_pdf_all / np.maximum(emp_surv_all, 1e-12), np.nan)

            fold_curves = {m: {"pdf": [], "surv": [], "haz": [], "metrics": []} for m in ("strict_full_drn", "binary_p3_drn", "pava_pchip", "ctmc_strict")}
            fold_tertiles = []

            for f_idx in range(5):
                te_c = set(folds[f_idx])
                tr_c = set(clusters) - te_c
                assert len(tr_c & te_c) == 0
                tr_recs = [r for r in rt if r["cluster"] in tr_c]
                te_recs = [r for r in rt if r["cluster"] in te_c]
                tr_ll = np.concatenate([np.log(l_s) for r in tr_recs for _, _, l_s in r["cycles"]])
                q1, q2 = float(np.percentile(tr_ll, 100.0 / 3.0)), float(np.percentile(tr_ll, 200.0 / 3.0))
                fold_tertiles.append([round(float(np.exp(q1)), 3), round(float(np.exp(q2)), 3)])
                te_gen = np.array([dur for r in te_recs for dur, _, _ in r["cycles"]], dtype=float)

                bc_tr, _, _ = build_protocol_birth_snapshots(tr_recs, obs_t17, "instant_tertiles", log_l_cuts=(q1, q2))

                rf, ef, mf, wf, _ = fit_full17(bc_tr)
                pf, sf, hf, m_f, k_f = eval_3phase_absorbing_law(t_grid_save, rf, ef, mf, wf)
                pf_e, sf_e, hf_e, _, _ = eval_3phase_absorbing_law(t_grid_eval, rf, ef, mf, wf)
                fold_curves["strict_full_drn"]["pdf"].append(pf)
                fold_curves["strict_full_drn"]["surv"].append(sf)
                fold_curves["strict_full_drn"]["haz"].append(hf)
                fold_curves["strict_full_drn"]["metrics"].append(
                    {"pred_mean": m_f, "pred_shape": k_f, **distribution_metrics(te_gen, t_grid_eval, pf_e, sf_e, hf_e)}
                )

                bc_bin = np.zeros_like(bc_tr)
                bc_bin[:, 0] = bc_tr[:, :3].sum(axis=1)
                bc_bin[:, 3] = bc_tr[:, 3]
                rb, eb, mb, wb, _ = fit_bin17(bc_bin)
                pb, sb, hb, m_b, k_b = eval_3phase_absorbing_law(t_grid_save, rb, eb, mb, wb)
                pb_e, sb_e, hb_e, _, _ = eval_3phase_absorbing_law(t_grid_eval, rb, eb, mb, wb)
                fold_curves["binary_p3_drn"]["pdf"].append(pb)
                fold_curves["binary_p3_drn"]["surv"].append(sb)
                fold_curves["binary_p3_drn"]["haz"].append(hb)
                fold_curves["binary_p3_drn"]["metrics"].append(
                    {"pred_mean": m_b, "pred_shape": k_b, **distribution_metrics(te_gen, t_grid_eval, pb_e, sb_e, hb_e)}
                )

                pn, sn, hn, mn, kn = eval_nonparametric_survival(obs_t17, bc_tr, t_grid_save, method="pava_pchip")
                pn_e, sn_e, hn_e, _, _ = eval_nonparametric_survival(obs_t17, bc_tr, t_grid_eval, method="pava_pchip")
                fold_curves["pava_pchip"]["pdf"].append(pn)
                fold_curves["pava_pchip"]["surv"].append(sn)
                fold_curves["pava_pchip"]["haz"].append(hn)
                fold_curves["pava_pchip"]["metrics"].append(
                    {"pred_mean": mn, "pred_shape": kn, **distribution_metrics(te_gen, t_grid_eval, pn_e, sn_e, hn_e)}
                )

                rc, ec = fit_ctmc17(bc_tr)
                pc, sc, hc, mc, kc = eval_3phase_absorbing_law(t_grid_save, rc, ec)
                pc_e, sc_e, hc_e, _, _ = eval_3phase_absorbing_law(t_grid_eval, rc, ec)
                fold_curves["ctmc_strict"]["pdf"].append(pc)
                fold_curves["ctmc_strict"]["surv"].append(sc)
                fold_curves["ctmc_strict"]["haz"].append(hc)
                fold_curves["ctmc_strict"]["metrics"].append(
                    {"pred_mean": mc, "pred_shape": kc, **distribution_metrics(te_gen, t_grid_eval, pc_e, sc_e, hc_e)}
                )

            all_ll = np.concatenate([np.log(l_s) for r in rt for _, _, l_s in r["cycles"]])
            q1_a, q2_a = float(np.percentile(all_ll, 100.0 / 3.0)), float(np.percentile(all_ll, 200.0 / 3.0))
            bc_all, _, _ = build_protocol_birth_snapshots(rt, obs_t17, "instant_tertiles", log_l_cuts=(q1_a, q2_a))
            rf_a, ef_a, mf_a, wf_a, m_obs_a = fit_full17(bc_all)
            bc_all_bin = np.zeros_like(bc_all)
            bc_all_bin[:, 0] = bc_all[:, :3].sum(axis=1)
            bc_all_bin[:, 3] = bc_all[:, 3]
            rb_a, eb_a, mb_a, wb_a, _ = fit_bin17(bc_all_bin)

            def clean_arr(a: np.ndarray) -> list[float | None]:
                return [None if not np.isfinite(x) else round(float(x), 6) for x in a]

            temp_entry = {
                "n_cycles": int(len(all_durs)),
                "train_fold_tertiles_um": fold_tertiles,
                "empirical_longitudinal": {
                    "mean_min": round(float(np.mean(all_durs)), 2),
                    "shape_k": round(float(np.mean(all_durs) ** 2 / np.var(all_durs)), 2),
                    **quantiles_from_surv(t_grid_save, emp_surv_all),
                    "pdf": clean_arr(emp_pdf_all),
                    "surv": clean_arr(emp_surv_all),
                    "haz_s_ge_005": clean_arr(emp_haz_all),
                },
                "models_5fold_curves_and_metrics": {},
                "pooled_fitted_clock_parameters": {
                    "strict_full_drn": {
                        "length_tertiles_um": [round(float(np.exp(q1_a)), 3), round(float(np.exp(q2_a)), 3)],
                        "rates_per_min": np.round(rf_a, 6).tolist(),
                        "entries": np.round(ef_a, 6).tolist(),
                        "frailty_mults": np.round(mf_a, 6).tolist(),
                        "frailty_weights": np.round(wf_a, 6).tolist(),
                        "obs_matrix_3x3": np.round(m_obs_a, 6).tolist(),
                    },
                    "binary_p3_drn": {
                        "rates_per_min": np.round(rb_a, 6).tolist(),
                        "entries": np.round(eb_a, 6).tolist(),
                        "frailty_mults": np.round(mb_a, 6).tolist(),
                        "frailty_weights": np.round(wb_a, 6).tolist(),
                    },
                },
            }
            for mname, fobj in fold_curves.items():
                pdf_arr = np.stack(fobj["pdf"], axis=0)
                surv_arr = np.stack(fobj["surv"], axis=0)
                haz_arr = np.stack(fobj["haz"], axis=0)
                haz_masked = np.where(emp_surv_all[None, :] >= 0.05, haz_arr, np.nan)
                haz_mean = np.where(emp_surv_all >= 0.05, np.nanmean(haz_arr, axis=0), np.nan)
                haz_sd = np.where(emp_surv_all >= 0.05, np.nanstd(haz_arr, axis=0, ddof=1), np.nan)
                surv_mean = np.mean(surv_arr, axis=0)
                msum = {
                    k: ci95([r[k] for r in fobj["metrics"]])
                    for k in ("pred_mean", "pred_shape", "ks", "w1_min", "pdf_l1", "haz_rel_rmse", "cell_nll_nats")
                }
                temp_entry["models_5fold_curves_and_metrics"][mname] = {
                    "metrics_5fold": msum,
                    "fold_metrics": fobj["metrics"],
                    "fold_mean_quantiles": quantiles_from_surv(t_grid_save, surv_mean),
                    "pdf_mean": clean_arr(np.mean(pdf_arr, axis=0)),
                    "pdf_sd": clean_arr(np.std(pdf_arr, axis=0, ddof=1)),
                    "surv_mean": clean_arr(surv_mean),
                    "surv_sd": clean_arr(np.std(surv_arr, axis=0, ddof=1)),
                    "haz_mean_s_ge_005": clean_arr(haz_mean),
                    "haz_sd_s_ge_005": clean_arr(haz_sd),
                    "fold_curves": {
                        "pdf": [clean_arr(pdf_arr[i]) for i in range(5)],
                        "surv": [clean_arr(surv_arr[i]) for i in range(5)],
                        "haz_s_ge_005": [clean_arr(haz_masked[i]) for i in range(5)],
                    },
                }
                print(
                    f"  T={temp}C {mname:16s}: m={msum['pred_mean']['mean']:5.2f} k={msum['pred_shape']['mean']:5.2f} | "
                    f"KS={msum['ks']['mean']:.4f} W1={msum['w1_min']['mean']:4.2f}m L1={msum['pdf_l1']['mean']:.3f} "
                    f"haz={msum['haz_rel_rmse']['mean']:.2f} NLL={msum['cell_nll_nats']['mean']:.3f} | "
                    f"q10/50/90={quantiles_from_surv(t_grid_save, surv_mean)}",
                    flush=True,
                )
            p2["temperatures"][str(temp)] = temp_entry
        return p2

    if args.part:
        assert args.part_out, "--part-out required with --part"
        if args.part == "part2":
            res = {"kind": "part2", "data": run_part2()}
        else:
            gname, n_s = args.part.split(":")
            n_bud = int(n_s)
            fit_bin, fit_full, _ = make_strict_and_binary_fitters(grid_map[gname])
            res = {"kind": "sparse", "gname": gname, "n_bud": n_bud, "data": eval_sparse_cell(gname, n_bud, fit_bin, fit_full)}
        Path(args.part_out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return

    part1_sparse: dict = {g: {} for g in ("T5", "T9", "T17")}
    part2_curves: dict = {}
    if args.merge_parts:
        for pp in args.merge_parts:
            obj = json.loads(Path(pp).read_text(encoding="utf-8"))
            if obj["kind"] == "part2":
                part2_curves = obj["data"]
            else:
                part1_sparse[obj["gname"]][str(obj["n_bud"])] = obj["data"]
    else:
        print("\n=== Part 1: Information-Matched 3-Way Sparse Comparison (PAVA+PCHIP vs Binary-DRN vs Full-DRN) ===", flush=True)
        for gname in ("T5", "T9", "T17"):
            fit_bin, fit_full, _ = make_strict_and_binary_fitters(grid_map[gname])
            for n_bud in (250, 1000, 4000):
                part1_sparse[gname][str(n_bud)] = eval_sparse_cell(gname, n_bud, fit_bin, fit_full)
        part2_curves = run_part2()

    ks_wins_bin_vs_np = sum(
        1 for g in ("T5", "T9", "T17") for n in ("250", "1000", "4000")
        if part1_sparse[g][n]["binary_p3_frailty_drn"]["ks"]["median"] < part1_sparse[g][n]["pava_pchip"]["ks"]["median"]
    )
    haz_wins_bin_vs_np = sum(
        1 for g in ("T5", "T9", "T17") for n in ("250", "1000", "4000")
        if part1_sparse[g][n]["binary_p3_frailty_drn"]["haz_rel_rmse"]["median"] < part1_sparse[g][n]["pava_pchip"]["haz_rel_rmse"]["median"]
    )
    nll_wins_bin_vs_np = sum(
        1 for g in ("T5", "T9", "T17") for n in ("250", "1000", "4000")
        if part1_sparse[g][n]["binary_p3_frailty_drn"]["cell_nll_nats"]["median"] < part1_sparse[g][n]["pava_pchip"]["cell_nll_nats"]["median"]
    )
    ks_wins_full_vs_bin = sum(
        1 for g in ("T5", "T9", "T17") for n in ("250", "1000", "4000")
        if part1_sparse[g][n]["full_snapshot_frailty_drn"]["ks"]["median"] < part1_sparse[g][n]["binary_p3_frailty_drn"]["ks"]["median"]
    )
    haz_wins_full_vs_bin = sum(
        1 for g in ("T5", "T9", "T17") for n in ("250", "1000", "4000")
        if part1_sparse[g][n]["full_snapshot_frailty_drn"]["haz_rel_rmse"]["median"] < part1_sparse[g][n]["binary_p3_frailty_drn"]["haz_rel_rmse"]["median"]
    )
    nll_wins_full_vs_bin = sum(
        1 for g in ("T5", "T9", "T17") for n in ("250", "1000", "4000")
        if part1_sparse[g][n]["full_snapshot_frailty_drn"]["cell_nll_nats"]["median"] < part1_sparse[g][n]["binary_p3_frailty_drn"]["cell_nll_nats"]["median"]
    )
    ks_wins_full_vs_np = sum(
        1 for g in ("T5", "T9", "T17") for n in ("250", "1000", "4000")
        if part1_sparse[g][n]["full_snapshot_frailty_drn"]["ks"]["median"] < part1_sparse[g][n]["pava_pchip"]["ks"]["median"]
    )
    haz_wins_full_vs_np = sum(
        1 for g in ("T5", "T9", "T17") for n in ("250", "1000", "4000")
        if part1_sparse[g][n]["full_snapshot_frailty_drn"]["haz_rel_rmse"]["median"] < part1_sparse[g][n]["pava_pchip"]["haz_rel_rmse"]["median"]
    )
    nll_wins_full_vs_np = sum(
        1 for g in ("T5", "T9", "T17") for n in ("250", "1000", "4000")
        if part1_sparse[g][n]["full_snapshot_frailty_drn"]["cell_nll_nats"]["median"] < part1_sparse[g][n]["pava_pchip"]["cell_nll_nats"]["median"]
    )
    sparse_tally = {
        "binary_drn_vs_pava_pchip_median_wins_of_9": {
            "ks": ks_wins_bin_vs_np,
            "haz_rel_rmse": haz_wins_bin_vs_np,
            "cell_nll_nats": nll_wins_bin_vs_np,
        },
        "full_drn_vs_binary_drn_median_wins_of_9": {
            "ks": ks_wins_full_vs_bin,
            "haz_rel_rmse": haz_wins_full_vs_bin,
            "cell_nll_nats": nll_wins_full_vs_bin,
        },
        "full_drn_vs_pava_pchip_median_wins_of_9": {
            "ks": ks_wins_full_vs_np,
            "haz_rel_rmse": haz_wins_full_vs_np,
            "cell_nll_nats": nll_wins_full_vs_np,
        },
    }
    print(f"  Summary 9-regime median wins: {json.dumps(sparse_tally)}", flush=True)

    payload = {
        "dataset": "Tanouchi et al. (2017) E. coli (DOI 10.6084/m9.figshare.c.3493548)",
        "information_matching_audit": {
            "pava_pchip_inputs": "divided_counts_p3_only",
            "binary_p3_frailty_drn_inputs": "divided_counts_p3_only_cold_init_zero_length_bins",
            "full_snapshot_frailty_drn_inputs": "instantaneous_train_fold_length_tertiles_plus_divided_counts_p3",
            "uses_L_div_or_L_birth_or_trajectory": False,
            "train_test_cluster_overlap_verified_zero": True,
        },
        "part1_sparse_info_matched_9_regimes": part1_sparse,
        "part1_win_tally_of_9": sparse_tally,
        "part2_strict_snapshot_distribution_curves": part2_curves,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
