"""Benchmark Positivity-Preserving Fisher-Sensitivity Reduction (Pos-Sens 33) on all 400 cyclic datasets.

Evaluates Pos-Sens 33 alongside Full 48, Symmetry 33, Interp. 33 (Baur et al., 2011),
and Interp. 18 across all 280 primary and 120 later-time 10,000-cell datasets using
the identical two-start SLSQP likelihood optimizer and paired bootstrap protocol.
"""

import json
import os
from pathlib import Path
import sys
from time import perf_counter
import warnings

import jax

jax.config.update("jax_enable_x64", True)
import jax.scipy.linalg as jl
import numpy as np
from scipy.optimize import minimize
from scipy.stats import gamma as sp_gamma

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from diff_renewal.reduction import (  # noqa: E402
    READ_POS33,
    build_interpolatory_basis,
    calibrate_positive_33_surrogate,
    make_cycle_engine,
    make_interpolatory_engine,
    make_positive_33_engine,
    pos33_cycle_matrices,
)

STARTS = [np.log([m] * 3 + [k] * 3) for m, k in [(1.8, 5.3), (2.3, 7.7)]]
BOUNDS = [(np.log(0.95), np.log(3.8))] * 3 + [(np.log(3.0), np.log(12.0))] * 3
FLOOR = 1e-8
TIMES = 0.5 * np.arange(1, 15, dtype=float)
SAMPLE = np.arange(2, 14)
PRIMARY_SIZES = np.stack([np.roll([267, 267, 266], i % 3) for i in range(len(SAMPLE))])
LATE_STRATA = np.array([4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13])
LATE_SIZES = np.repeat(np.array([160, 160] + [320] * 8 + [160, 160])[:, None], 3, axis=1)
LATE_ROWS = np.r_[0, 1, LATE_STRATA]
SEEDS = list(range(101, 121))

ORIGIN = np.log([2.0, 2.0, 2.0, 6.0, 6.0, 6.0])
MEAN_DIR = np.array([1.0, 0.0, -1.0, 0.0, 0.0, 0.0])
SHAPE_DIR = np.array([0.0, 0.0, 0.0, -1.0, 1.0, 0.0])
MIXED_DIR = MEAN_DIR + SHAPE_DIR
REGIMES = {
    name: ORIGIN + eps * axis
    for name, eps, axis in [
        ("symmetric", 0.0, MIXED_DIR),
        ("mixed_025", 0.025, MIXED_DIR),
        ("mixed_075", 0.075, MIXED_DIR),
        ("mixed_150", 0.15, MIXED_DIR),
        ("mixed_250", 0.25, MIXED_DIR),
        ("mean_only_150", 0.15, MEAN_DIR),
        ("shape_only_150", 0.15, SHAPE_DIR),
    ]
}


def _gamma_cycle_truth(theta: np.ndarray, steps: int = 4096) -> np.ndarray:
    """Composite-trapezoid Gamma renewal reference on the 3-node cycle."""
    mean, shape = np.exp(theta).reshape(2, 3)
    rates = 1.0 / mean
    horizon = float(TIMES[-1])
    t_grid = np.linspace(0.0, horizon, steps + 1)
    dt = horizon / steps
    surv = sp_gamma.sf(t_grid[None, :], shape[:, None], scale=1.0 / (rates * shape)[:, None])
    dens = sp_gamma.pdf(t_grid[None, :], shape[:, None], scale=1.0 / (rates * shape)[:, None])
    edges = [(0, 1), (1, 2), (2, 0)]
    zero_lag = np.zeros((3, 3), dtype=float)
    for e, (src, dst) in enumerate(edges):
        zero_lag[dst, src] += dens[e, 0]
    imp = np.linalg.inv(np.eye(3) - 0.5 * dt * zero_lag)

    rows = []
    for init in np.eye(3):
        init_flux = np.zeros((steps + 1, 3), dtype=float)
        for e, (src, dst) in enumerate(edges):
            init_flux[:, dst] += init[src] * dens[e]
        arrivals = np.zeros_like(init_flux)
        arrivals[0] = init_flux[0]
        pop = np.zeros_like(arrivals)
        pop[0] = init
        for n in range(1, steps + 1):
            rhs = init_flux[n].copy()
            for e, (src, dst) in enumerate(edges):
                rhs[dst] += dt * (arrivals[:n, src] @ dens[e, n:0:-1] - 0.5 * arrivals[0, src] * dens[e, n])
            arrivals[n] = imp @ rhs
            for i in range(3):
                pop[n, i] = init[i] * surv[i, n] + dt * (
                    arrivals[:n, i] @ surv[i, n:0:-1] - 0.5 * arrivals[0, i] * surv[i, n] + 0.5 * arrivals[n, i]
                )
        rows.append(np.column_stack([np.interp(TIMES, t_grid, col) for col in pop.T]))
    vals = np.stack(rows, axis=1)
    return vals / vals.sum(axis=-1, keepdims=True)


def build_synthetic_cycle_datasets(full48_eval) -> tuple[dict, dict]:
    """Deterministically generate all 280 primary and 120 late 10,000-cell cycle datasets."""
    primary_cases = {}
    for regime_index, (name, theta) in enumerate(REGIMES.items()):
        for law_index, law in enumerate(("PH", "Gamma")):
            key = f"{name}_{law}"
            truth = _gamma_cycle_truth(theta, 4096) if law == "Gamma" else full48_eval(theta)[0]
            p = truth[SAMPLE]
            runs = []
            for seed in SEEDS:
                rng = np.random.default_rng(np.random.SeedSequence([regime_index, law_index, seed]))
                counts = np.stack(
                    [rng.multinomial(int(n), row) for n, row in zip(PRIMARY_SIZES.ravel(), p.reshape(-1, 3))]
                ).reshape(p.shape)
                runs.append({"seed": seed, "counts": counts})
            primary_cases[key] = {"theta": theta, "probabilities": p, "runs": runs}

    late_cases = {}
    for i, name in enumerate(("symmetric", "mixed_075", "mixed_150")):
        theta = REGIMES[name]
        for j, law in enumerate(("PH", "Gamma")):
            key = f"{name}_{law}"
            p = primary_cases[key]["probabilities"][LATE_STRATA - SAMPLE[0]]
            runs = []
            for seed in SEEDS:
                rng = np.random.default_rng(np.random.SeedSequence([1024, i, j, seed]))
                counts = np.stack(
                    [rng.multinomial(int(n), row) for n, row in zip(LATE_SIZES.ravel(), p.reshape(-1, 3))]
                ).reshape(p.shape)
                runs.append({"seed": seed, "counts": counts})
            late_cases[key] = {"theta": theta, "probabilities": p, "runs": runs}

    return {"cases": primary_cases}, {"cases": late_cases}


def wrap_late(engine):
    def evaluate(theta):
        p, j = engine(theta)
        return p[LATE_ROWS], j[LATE_ROWS]

    return evaluate


def fit_slsqp(engine, counts: np.ndarray, truth: np.ndarray) -> dict:
    n = counts.ravel() / counts.sum()
    cached_theta, cached_res = None, None

    def evaluate(theta):
        nonlocal cached_theta, cached_res
        if cached_theta is None or not np.array_equal(theta, cached_theta):
            p, jac = engine(theta)
            cached_res = p[SAMPLE].ravel(), jac[SAMPLE].reshape(-1, 6)
            cached_theta = theta.copy()
        return cached_res

    def objective(theta):
        p, jac = evaluate(theta)
        interior = p >= FLOOR
        logp = np.log(np.maximum(p, FLOOR))
        logp[~interior] += (p[~interior] - FLOOR) / FLOOR
        return float(-n @ logp), -(n / np.maximum(p, FLOOR)) @ jac

    constraints = dict(
        type="ineq",
        fun=lambda x: evaluate(x)[0] - FLOOR,
        jac=lambda x: evaluate(x)[1],
    )
    records = []
    t0 = perf_counter()
    for initial in STARTS:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Values in x were outside bounds", category=RuntimeWarning
            )
            res = minimize(
                objective,
                initial,
                method="SLSQP",
                jac=True,
                bounds=BOUNDS,
                constraints=constraints,
                options={"ftol": 1e-12, "maxiter": 150},
            )
        p, _ = evaluate(res.x)
        feasible = bool(np.isfinite(res.fun) and p.min() >= FLOOR - 1e-12)
        records.append(
            dict(
                theta=res.x.tolist(),
                loss=float(res.fun),
                feasible=feasible,
                converged=bool(res.success),
            )
        )
    elapsed = perf_counter() - t0
    candidates = [r for r in records if r["feasible"] and r["converged"]]
    if not candidates:
        return dict(valid=False, seconds=elapsed)
    best = min(candidates, key=lambda r: r["loss"])
    theta_hat = np.asarray(best["theta"])
    p_full_grid, _ = engine(theta_hat)
    err = (np.exp(theta_hat - truth) - 1.0).reshape(2, 3)
    rms = np.sqrt(np.mean(err**2, axis=1))
    return dict(
        valid=True,
        theta=theta_hat.tolist(),
        mean_rms=float(rms[0]),
        shape_rms=float(rms[1]),
        joint=bool(rms[0] <= 0.05 and rms[1] <= 0.10),
        loss=float(best["loss"]),
        min_fitted_probability=float(p_full_grid[SAMPLE].min()),
        min_early_extrapolation=float(p_full_grid[: SAMPLE[0]].min()),
        seconds=elapsed,
    )


def paired_bootstrap_ci(diffs: np.ndarray, seed: int = 99, n_boot: int = 10_000):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    meds = np.median(diffs[idx], axis=1)
    return float(np.median(diffs)), [
        float(np.percentile(meds, 2.5)),
        float(np.percentile(meds, 97.5)),
    ]


def main() -> None:
    psi_star, cal_meta = calibrate_positive_33_surrogate(seed=0, maxiter=250)
    pos33_eval = make_positive_33_engine(psi_star)
    full48_eval = make_cycle_engine(reduced=False)
    q33, _ = build_interpolatory_basis(33)
    sp33_eval = make_interpolatory_engine(q33)

    # Warmup JIT
    for eng in (pos33_eval, full48_eval, sp33_eval):
        eng(STARTS[0])

    # Check diagnostics across all 7 regimes including fine early grid t in [0.02, 1.5]
    early_ts = np.linspace(0.02, 1.48, 30)
    regime_diagnostics = {}
    for rname, th in REGIMES.items():
        pf, jf = full48_eval(th)
        pr, jr = pos33_eval(th)
        ps, js = sp33_eval(th)
        gen_pos, fresh_pos = pos33_cycle_matrices(th, psi_star)
        min_dense_early = min(
            float(np.asarray(READ_POS33 @ jl.expm(float(t) * gen_pos) @ fresh_pos).min())
            for t in early_ts
        )
        regime_diagnostics[rname] = {
            "pos33_prob_max_abs": float(np.max(np.abs(pf[SAMPLE] - pr[SAMPLE]))),
            "pos33_jac_max_abs": float(np.max(np.abs(jf[SAMPLE] - jr[SAMPLE]))),
            "sp33_prob_max_abs": float(np.max(np.abs(pf[SAMPLE] - ps[SAMPLE]))),
            "sp33_jac_max_abs": float(np.max(np.abs(jf[SAMPLE] - js[SAMPLE]))),
            "pos33_min_early_prob": min_dense_early,
        }

    # Generate all 400 synthetic datasets deterministically using diff_renewal
    sens_prev = json.loads(
        (ROOT / "results" / "archived" / "sensitivity_evidence.json").read_text(encoding="utf-8")
    )
    primary_raw, late_raw = build_synthetic_cycle_datasets(full48_eval)

    cases_summary = {}
    all_speedups = {"primary": [], "late": []}
    overall_counts = {
        "primary": {"joint": 0, "shape_errs": [], "mean_errs": [], "early_neg": 0, "near_floor": 0, "warm_ms": []},
        "late": {"joint": 0, "shape_errs": [], "mean_errs": [], "early_neg": 0, "near_floor": 0, "warm_ms": []},
    }

    for design, src_data, engine_pos, engine_full in [
        ("primary", primary_raw, pos33_eval, full48_eval),
        ("late", late_raw, wrap_late(pos33_eval), wrap_late(full48_eval)),
    ]:
        for case_name, group in src_data["cases"].items():
            key = f"{design}/{case_name}"
            theta_true = np.asarray(group["theta"])

            pos_shapes, pos_means, full_shapes = [], [], []
            joint_hits = 0
            for idx, row in enumerate(group["runs"]):
                counts = np.asarray(row["counts"])
                # Timed paired comparison with Full 48 in alternating order
                if idx % 2 == 0:
                    f_pos = fit_slsqp(engine_pos, counts, theta_true)
                    f_full_t = fit_slsqp(engine_full, counts, theta_true)
                else:
                    f_full_t = fit_slsqp(engine_full, counts, theta_true)
                    f_pos = fit_slsqp(engine_pos, counts, theta_true)
                assert f_pos["valid"]
                # Verify continuous-time Markov positivity at t=0.05 for every fitted parameter
                gen_hat, fresh_hat = pos33_cycle_matrices(np.asarray(f_pos["theta"]), psi_star)
                p_t005 = np.asarray(READ_POS33 @ jl.expm(0.05 * gen_hat) @ fresh_hat)
                is_neg = bool(f_pos["min_early_extrapolation"] < 0.0 or p_t005.min() < 0.0)
                assert not is_neg, "Pos-Sens 33 must never produce negative probabilities!"

                pos_shapes.append(100.0 * f_pos["shape_rms"])
                pos_means.append(100.0 * f_pos["mean_rms"])
                full_shapes.append(100.0 * f_full_t["shape_rms"])
                joint_hits += int(f_pos["joint"])
                overall_counts[design]["joint"] += int(f_pos["joint"])
                overall_counts[design]["shape_errs"].append(100.0 * f_pos["shape_rms"])
                overall_counts[design]["mean_errs"].append(100.0 * f_pos["mean_rms"])
                overall_counts[design]["early_neg"] += int(is_neg)
                overall_counts[design]["near_floor"] += int(f_pos["min_fitted_probability"] < 1e-6)
                overall_counts[design]["warm_ms"].append(1000.0 * f_pos["seconds"])
                all_speedups[design].append(f_full_t["seconds"] / f_pos["seconds"])

            diffs = np.asarray(pos_shapes) - np.asarray(full_shapes)
            # Deterministic cross-process seed (independent of PYTHONHASHSEED)
            det_seed = sum((idx + 1) * ord(ch) for idx, ch in enumerate(key)) % 10000
            med_diff, ci_diff = paired_bootstrap_ci(diffs, seed=det_seed)
            cases_summary[key] = {
                "median_shape_percent": float(np.median(pos_shapes)),
                "median_mean_percent": float(np.median(pos_means)),
                "joint": joint_hits,
                "paired_shape_difference_vs_full_pp": {"median": med_diff, "ci95": ci_diff},
                "prev_models": {
                    m: sens_prev["cases"][key][m]["median_shape_percent"]
                    for m in ("full48", "sym33", "sp33", "sp18")
                },
            }
            print(
                f"{key:26s} | Pos33={np.median(pos_shapes):5.2f}% | Full48={cases_summary[key]['prev_models']['full48']:5.2f}% | Sp33={cases_summary[key]['prev_models']['sp33']:5.2f}% | Joint={joint_hits}/20",
                flush=True,
            )

    summary_out = {
        "calibration": cal_meta,
        "psi_star": psi_star.tolist(),
        "regime_diagnostics": regime_diagnostics,
        "overall": {
            d: {
                "pos33": {
                    "joint": overall_counts[d]["joint"],
                    "total": 280 if d == "primary" else 120,
                    "median_shape_percent": float(np.median(overall_counts[d]["shape_errs"])),
                    "median_mean_percent": float(np.median(overall_counts[d]["mean_errs"])),
                    "early_negative_fits": overall_counts[d]["early_neg"],
                    "near_floor_fits": overall_counts[d]["near_floor"],
                    "median_warm_ms": float(np.median(overall_counts[d]["warm_ms"])),
                    "median_paired_speedup_vs_full48": float(np.median(all_speedups[d])),
                },
                **{
                    m: sens_prev["overall"][d][m]
                    for m in ("full48", "sym33", "sp33", "sp18")
                },
            }
            for d in ("primary", "late")
        },
        "cases": cases_summary,
    }
    out_path = ROOT / "results" / "archived" / "positive_sensitivity_summary.json"
    out_path.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    print("Saved:", out_path)
    print(json.dumps(summary_out["overall"], indent=2))


if __name__ == "__main__":
    main()
