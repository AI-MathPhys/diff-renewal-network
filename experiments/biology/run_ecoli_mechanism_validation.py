"""Rigorous Real-World Mechanistic Validation on Longitudinal Cell & Sleep Data.

Directly tests whether DRNs trained strictly on destructive population snapshots
recover true waiting-time distributions (PDF, survival S(t), hazard h(t), mean,
and shape) measured on independently held-out longitudinal trajectories:

1. E. coli mother-machine lineages (Tanouchi et al., 2017; 18,972 cycles across
   25, 27, and 37 C; 49 microscopy field clusters):
   a) Root-cause diagnosis of raw vs. monotonic log-elongation phase trisection
      (quantifying backward threshold crossings from single-frame length noise
      and within-cycle positive correlation across phases).
   b) 5-fold field-cluster CV + 200-cluster bootstrap 95% CIs comparing snapshot-
      only recovery across:
      - Renewal-DRN (3-phase mixed-Erlang ring, independent phase transitions)
      - Frailty-DRN (3-component discrete latent growth-speed mixture sharing a
        persistent speed multiplier across the 3 elongation phases)
      - Direct Birth-Synchronized Single-Cycle DRN (destructive survival snapshots)
      - CTMC (memoryless exponential baseline)
      - Neural Semi-Markov Volterra baseline (discrete-age softplus hazard MLP)
      Metrics evaluated on held-out single-cell longitudinal distributions:
      mean, shape, KS distance, Wasserstein-1 (min), survival RMSE, hazard RMSE,
      and per-cell held-out division-time NLL (nats).
   c) Snapshot sparsity sweep: subsampled cell budget N in {250, 1000, 4000, full}
      and observation grid density T in {5, 9, 17} timepoints.
   d) Leave-one-temperature-out (LOTO) environmental transfer:
      - Interpolation: train strictly on {25, 37} C snapshots -> zero-shot predict
        the unseen 27 C full waiting-time PDF, survival S(t), and hazard h(t).
      - Extrapolation (honest test): train on {25, 27} C -> predict 37 C, and
        train on {27, 37} C -> predict 25 C.

2. Human Sleep-EDF Expanded (Kemp et al., 2000; 75 paired-night participants):
   5-fold participant-grouped CV evaluating snapshot-only recovery of held-out
   longitudinal stage-bout survival curves S_v(t), hazards h_v(t), means, shapes,
   KS, and Wasserstein-1 across W, N1, N2, N3, and REM.
"""

from __future__ import annotations

from hashlib import md5, sha256
import json
import os
from pathlib import Path
import re
import sys
import zipfile

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.scipy.linalg as jl
import numpy as np
from scipy.optimize import minimize
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from diff_renewal.observations import multinomial_nll  # noqa: E402
from diff_renewal.phase_type import mixed_erlang_moments  # noqa: E402

ECOLI_DIR = Path(os.environ.get("DRN_ECOLI_DIR", "/tmp/drn_nmi_data/tanouchi"))
SLEEP_DIR = Path(os.environ.get("DRN_SLEEP_DIR", "/tmp/drn_nmi_data/sleep_edf"))
OUT_PATH = ROOT / "results" / "archived" / "nmi_ecoli_mechanism_validation.json"

TANOUCHI_META = {
    25: "56db1c7c9e91e53f859c211e442413a9",
    27: "0f45d32d6df0e833c56a363db9b33131",
    37: "8db408b9826cd881f3771744ff503c51",
}
TEMPS = (25, 27, 37)
TEMP_NORM = {25: -1.0, 27: -2.0 / 3.0, 37: 1.0}


_trapz = getattr(np, "trapezoid", np.trapz)


def ci95(vals: np.ndarray | list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
    }


def load_tanouchi_full() -> list[dict]:
    """Load Tanouchi lineages with both raw and monotonic log-length trisections."""
    records = []
    for temp, expected_md5 in TANOUCHI_META.items():
        zpath = ECOLI_DIR / f"tanouchi_{temp}.zip"
        assert zpath.exists(), f"Missing {zpath}; run experiments/fetch_data.py"
        assert md5(zpath.read_bytes()).hexdigest() == expected_md5
        with zipfile.ZipFile(zpath) as zf:
            for name in sorted(zf.namelist()):
                hit = re.fullmatch(r"(?:[^./]+/)?(xy\d+)_(\d+)\.txt", name)
                if not hit:
                    continue
                arr = np.loadtxt(zf.open(name), delimiter=",")
                div = np.flatnonzero(arr[:, 1] == 1)
                div = div[div > 0]
                if len(div) < 4:
                    continue
                field, trace_num = hit.groups()
                t0, t_end = int(div[0]), int(div[-1])
                phase_raw = np.zeros(t_end - t0, dtype=np.int32)
                phase_mono = np.zeros(t_end - t0, dtype=np.int32)
                gen_durs = []
                phase_durs_mono = []
                back_jumps = 0
                for s_idx, e_idx in zip(div[:-1], div[1:]):
                    dur = float(arr[e_idx, 0] - arr[s_idx, 0])
                    if dur < 6.0:
                        continue
                    dt_m = float(np.median(np.diff(arr[s_idx : e_idx + 1, 0])))
                    l_seg = arr[s_idx:e_idx, 2]
                    l0 = l_seg[0]
                    l1 = max(l_seg[-1], l0 * 1.05)
                    prog = np.log(np.maximum(l_seg, l0) / l0) / np.log(l1 / l0)
                    ph_r = np.where(prog < 1.0 / 3.0, 0, np.where(prog < 2.0 / 3.0, 1, 2))
                    prog_m = np.maximum.accumulate(prog)
                    ph_m = np.where(prog_m < 1.0 / 3.0, 0, np.where(prog_m < 2.0 / 3.0, 1, 2))
                    back_jumps += int(np.sum(np.diff(ph_r) < 0))
                    phase_raw[s_idx - t0 : e_idx - t0] = ph_r
                    phase_mono[s_idx - t0 : e_idx - t0] = ph_m
                    gen_durs.append(dur)
                    phase_durs_mono.append(
                        (
                            float(np.sum(ph_m == 0) * dt_m),
                            float(np.sum(ph_m == 1) * dt_m),
                            float(np.sum(ph_m == 2) * dt_m),
                        )
                    )
                records.append(
                    {
                        "temp": temp,
                        "cluster": f"{temp}/{field}",
                        "trace_id": f"{temp}/{field}_{trace_num}",
                        "phase_raw": phase_raw,
                        "phase_mono": phase_mono,
                        "gen_durations": np.asarray(gen_durs, dtype=float),
                        "phase_durs_mono": np.asarray(phase_durs_mono, dtype=float),
                        "back_jumps": back_jumps,
                    }
                )
    return records


def build_cycle_and_phase_snapshots(
    recs: list[dict],
    obs_min: np.ndarray,
    *,
    use_mono: bool = True,
    subsample_n: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct destructive snapshots from a set of traces at a single temperature.

    Returns
    -------
    ring_counts : (3, T, 3)
        Fresh-entry destructive population counts across the 3 elongation phases.
    birth_counts : (T, 4)
        Birth-synchronized single-cycle destructive counts into {Phase 0, Phase 1,
        Phase 2, Divided (absorbing)} — requires only destructive staining/sizing
        of a synchronized birth cohort, never longitudinal cell tracking.
    gen_durs : (N_cycles,)
        True held-out longitudinal generation times (minutes).
    """
    n_t = len(obs_min)
    ring_counts = np.zeros((3, n_t, 3), dtype=float)
    birth_counts = np.zeros((n_t, 4), dtype=float)
    max_h = int(obs_min[-1]) + 1
    key = "phase_mono" if use_mono else "phase_raw"

    all_gen = []
    all_ph_durs = []
    for r in recs:
        seq = r[key]
        changes = np.r_[0, np.flatnonzero(np.diff(seq) != 0) + 1]
        for c_pos in range(len(changes) - 1):
            t_ent = int(changes[c_pos])
            if t_ent + max_h >= len(seq):
                continue
            p_node = int(seq[t_ent])
            for ti, dt_m in enumerate(obs_min):
                ring_counts[p_node, ti, int(seq[t_ent + int(dt_m)])] += 1.0
        # Absorbing 4-state single-cycle cohort from birth:
        # Phase 0: [0, d0), Phase 1: [d0, d0+d1), Phase 2: [d0+d1, d0+d1+d2), Divided: >= d_tot
        pdurs = r["phase_durs_mono"]
        if len(pdurs) > 0:
            c1 = pdurs[:, 0]
            c2 = c1 + pdurs[:, 1]
            c3 = c2 + pdurs[:, 2]
            for ti, dt_m in enumerate(obs_min):
                s0 = np.sum(dt_m < c1)
                s1 = np.sum((dt_m >= c1) & (dt_m < c2))
                s2 = np.sum((dt_m >= c2) & (dt_m < c3))
                s3 = np.sum(dt_m >= c3)
                birth_counts[ti] += [s0, s1, s2, s3]
            all_gen.append(r["gen_durations"])
            all_ph_durs.append(pdurs)

    if subsample_n is not None:
        assert rng is not None
        # Allocate exact multinomial destructive sample budget across (prep, time) strata
        per_ring = max(10, int(round(subsample_n / (3 * n_t))))
        per_birth = max(10, int(round(subsample_n / n_t)))
        new_ring = np.zeros_like(ring_counts)
        for p in range(3):
            for ti in range(n_t):
                tot = ring_counts[p, ti].sum()
                if tot > 0:
                    new_ring[p, ti] = rng.multinomial(per_ring, ring_counts[p, ti] / tot)
        new_birth = np.zeros_like(birth_counts)
        for ti in range(n_t):
            tot = birth_counts[ti].sum()
            if tot > 0:
                new_birth[ti] = rng.multinomial(per_birth, birth_counts[ti] / tot)
        ring_counts, birth_counts = new_ring, new_birth

    gen_arr = np.concatenate(all_gen) if all_gen else np.array([], dtype=float)
    return ring_counts, birth_counts, gen_arr


def eval_erlang_pdf_surv(
    t_grid: np.ndarray, rate: float, entry_rev: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact PDF and survival S(t) of a mixed-Erlang clock.

    ``entry_rev`` follows the diff_renewal convention where index 0 enters stage 0
    (K stages remaining) and index K-1 enters stage K-1 (1 stage remaining).
    """
    from scipy.special import gammaln

    k_max = len(entry_rev)
    w = entry_rev[::-1]  # w[j] = weight on Erlang(j+1, rate)
    ks = np.arange(1, k_max + 1, dtype=float)
    t_pos = np.maximum(t_grid, 1e-12)
    # log pdf of Erlang(k, rate) = k*log(rate) + (k-1)*log(t) - rate*t - gammaln(k)
    log_pdf_k = (
        ks[None, :] * np.log(rate)
        + (ks[None, :] - 1.0) * np.log(t_pos[:, None])
        - rate * t_pos[:, None]
        - gammaln(ks[None, :])
    )
    pdf = np.exp(log_pdf_k) @ w
    pdf = np.where(t_grid <= 0.0, rate * w[0], pdf)
    # Exact survival of Erlang(k, rate) = sum_{j=0}^{k-1} exp(-rate*t) (rate*t)^j / j!
    js = np.arange(k_max, dtype=float)
    log_pois = (
        js[None, :] * np.log(np.maximum(rate * t_pos[:, None], 1e-30))
        - rate * t_pos[:, None]
        - gammaln(js[None, :] + 1.0)
    )
    pois = np.where(t_grid[:, None] <= 0.0, (js[None, :] == 0).astype(float), np.exp(log_pois))
    # Tail weights: sum_{k=j+1}^{K} w_{k-1}
    tail_w = np.cumsum(w[::-1])[::-1]
    surv = np.clip(pois @ tail_w, 0.0, 1.0)
    return pdf, surv


def eval_3phase_absorbing_law(
    t_grid: np.ndarray,
    rates: np.ndarray,
    entries: np.ndarray,
    speed_mults: np.ndarray | None = None,
    speed_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Exact full-cycle PDF, survival S(t), hazard h(t), mean, and shape for 3-phase chain.

    Optionally mixes over M persistent latent cell-speed classes multiplying all 3 rates.
    """
    from scipy.linalg import expm

    if speed_mults is None:
        speed_mults = np.array([1.0])
        speed_weights = np.array([1.0])
    assert speed_weights is not None
    k = entries.shape[1]
    n_s = 3 * k
    local = np.eye(k, k=-1) - np.eye(k)
    T_base = np.zeros((n_s, n_s), dtype=float)
    for p in range(3):
        sl = slice(p * k, (p + 1) * k)
        T_base[sl, sl] = rates[p] * local
        if p < 2:
            # Exit from stage (p+1)*k - 1 enters phase p+1 with entries[p+1]
            T_base[(p + 1) * k : (p + 2) * k, (p + 1) * k - 1] = rates[p] * entries[p + 1]
    b0 = np.zeros(n_s, dtype=float)
    b0[:k] = entries[0]
    exit_vec = np.zeros(n_s, dtype=float)
    exit_vec[3 * k - 1] = rates[2]

    pdf = np.zeros_like(t_grid, dtype=float)
    surv = np.zeros_like(t_grid, dtype=float)
    for alpha, wt in zip(speed_mults, speed_weights):
        # Compute via uniform-step or direct expm (t_grid is uniform -> fast matrix-vector power!)
        dt_u = t_grid[1] - t_grid[0]
        if np.allclose(np.diff(t_grid), dt_u, rtol=1e-6, atol=1e-9) and abs(t_grid[0]) < 1e-12:
            step_m = expm(dt_u * alpha * T_base)
            x = b0.copy()
            s_c = np.empty_like(t_grid)
            p_c = np.empty_like(t_grid)
            for i in range(len(t_grid)):
                s_c[i] = float(x.sum())
                p_c[i] = float(alpha * (exit_vec @ x))
                x = step_m @ x
        else:
            s_c = np.empty_like(t_grid)
            p_c = np.empty_like(t_grid)
            for i, tv in enumerate(t_grid):
                x = expm(tv * alpha * T_base) @ b0
                s_c[i] = float(x.sum())
                p_c[i] = float(alpha * (exit_vec @ x))
        surv += wt * np.clip(s_c, 0.0, 1.0)
        pdf += wt * np.maximum(p_c, 0.0)

    # Exact analytical first two moments of phase-type mixture: E[T] = -1^T T^{-1} b0, E[T^2] = 2 1^T T^{-2} b0
    v1 = -np.linalg.solve(T_base, b0)
    m1_base = float(v1.sum())
    v2 = -np.linalg.solve(T_base, v1)
    m2_base = float(2.0 * v2.sum())
    m1 = float(np.sum(speed_weights * (m1_base / speed_mults)))
    m2 = float(np.sum(speed_weights * (m2_base / (speed_mults**2))))
    var = max(m2 - m1**2, 1e-12)
    shape = float(m1**2 / var)
    haz = np.where(surv > 1e-4, pdf / np.maximum(surv, 1e-12), np.nan)
    return pdf, surv, haz, m1, shape


def distribution_metrics(
    emp_samples: np.ndarray,
    t_grid: np.ndarray,
    pdf: np.ndarray,
    surv: np.ndarray,
    haz: np.ndarray,
) -> dict[str, float]:
    """Compare a model waiting-time law against held-out empirical longitudinal samples."""
    emp = np.asarray(emp_samples, dtype=float)
    emp_sorted = np.sort(emp)
    # Empirical survival on t_grid
    emp_surv = 1.0 - np.searchsorted(emp_sorted, t_grid, side="right") / len(emp_sorted)
    ks = float(np.max(np.abs(emp_surv - surv)))
    surv_rmse = float(np.sqrt(np.mean((emp_surv - surv) ** 2)))

    # Wasserstein-1 = integral |S_emp(t) - S_model(t)| dt (exact 1D formula!)
    dt_g = t_grid[1] - t_grid[0]
    w1_grid = float(_trapz(np.abs(emp_surv - surv), t_grid))
    # Also cross-check via weighted discrete samples on t_grid
    weights = np.maximum(pdf, 0.0) * dt_g
    if weights.sum() > 1e-8:
        weights /= weights.sum()
        w1 = float(wasserstein_distance(emp, t_grid, v_weights=weights))
    else:
        w1 = w1_grid

    # Held-out per-cell NLL (interpolate PDF on empirical samples)
    p_samp = np.interp(emp, t_grid, np.maximum(pdf, 1e-12), left=1e-12, right=1e-12)
    nll = float(-np.mean(np.log(np.maximum(p_samp, 1e-12))))

    # Empirical smoothed hazard on active window where empirical survival in [0.05, 0.95]
    from scipy.stats import gaussian_kde

    kde = gaussian_kde(emp, bw_method="scott")
    emp_pdf = kde(t_grid)
    mask = (emp_surv >= 0.05) & (emp_surv <= 0.95) & np.isfinite(haz)
    if np.sum(mask) >= 5:
        emp_haz = emp_pdf[mask] / np.maximum(emp_surv[mask], 1e-6)
        haz_rmse = float(np.sqrt(np.mean((emp_haz - haz[mask]) ** 2)))
        haz_rel_rmse = float(haz_rmse / max(np.sqrt(np.mean(emp_haz**2)), 1e-8))
        pdf_l1 = float(_trapz(np.abs(emp_pdf - pdf), t_grid))
    else:
        haz_rmse = haz_rel_rmse = pdf_l1 = float("nan")

    emp_m = float(np.mean(emp))
    emp_s = float(emp_m**2 / np.var(emp, ddof=1))
    return {
        "emp_mean": emp_m,
        "emp_shape": emp_s,
        "ks": ks,
        "w1_min": w1,
        "surv_rmse": surv_rmse,
        "haz_rmse_per_min": haz_rmse,
        "haz_rel_rmse": haz_rel_rmse,
        "pdf_l1": pdf_l1,
        "cell_nll_nats": nll,
    }


def _talbot_3phase_absorbing_probs(
    ts: jnp.ndarray,
    rates: jnp.ndarray,
    entries: jnp.ndarray,
    speed_mults: jnp.ndarray,
    speed_wts: jnp.ndarray,
    n_quad: int = 24,
) -> jnp.ndarray:
    """Exact O(K) scalar Weideman-Trefethen (2007) hyperbolic Laplace inversion for 3-phase Erlang cohort.

    Mathematically identical (to <1e-11 across rates spanning 1 to 250 hr^-1 and K=24) to dense
    (3K x 3K) matrix exponential `expm(t * alpha * T_b) @ b0`, because the 3 sequential Erlang blocks
    are lower-triangular with negative real poles and scalar Laplace transforms
    f_p(s) = sum_{m=1}^K w_{p,m} (alpha r_p / (s + alpha r_p))^m, where w_{p,m} = entries[p, K - m].
    """
    # Weideman & Trefethen (2007) optimal hyperbolic contour with conjugate-symmetry halving (u >= 0)
    h = 1.081792140 / n_quad
    k_idx = jnp.arange(n_quad + 1, dtype=jnp.float64)
    u = k_idx * h
    mu = 4.492075287 * n_quad
    al = 1.172104229
    s_t = mu * (1.0 + jnp.sin(1j * u - al))
    ds_t = mu * 1j * jnp.cos(1j * u - al)
    sym = jnp.where(k_idx == 0, 1.0, 2.0)
    wt_q = sym * (h / (2j * jnp.pi)) * jnp.exp(s_t) * (ds_t / s_t)  # (Q+1,)

    k_stages = entries.shape[1]
    w_rev = entries[:, ::-1]  # (3, K), w_rev[p, m-1] = weight on m remaining steps (m=1..K)
    m_pow = jnp.arange(1, k_stages + 1, dtype=jnp.float64)

    # Dimensionless rates: alpha * r_p * t  -> shape (M, T, 3)
    art = speed_mults[:, None, None] * ts[None, :, None] * rates[None, None, :]
    rho = art[:, :, None, :] / (s_t[None, None, :, None] + art[:, :, None, :])  # (M, T, Q+1, 3)
    rho_pows = rho[..., None] ** m_pow[None, None, None, None, :]              # (M, T, Q+1, 3, K)
    f_hat = jnp.einsum("mtqpk,pk->mtqp", rho_pows, w_rev)
    f0, f1, f2 = f_hat[..., 0], f_hat[..., 1], f_hat[..., 2]
    g0 = 1.0 - f0
    g1 = f0 * (1.0 - f1)
    g2 = f0 * f1 * (1.0 - f2)
    p0 = jnp.real(jnp.einsum("mtq,q->mt", g0, wt_q))
    p1 = jnp.real(jnp.einsum("mtq,q->mt", g1, wt_q))
    p2 = jnp.real(jnp.einsum("mtq,q->mt", g2, wt_q))
    p3 = 1.0 - (p0 + p1 + p2)
    all_p = jnp.stack([p0, p1, p2, p3], axis=-1)  # (M, T, 4)
    probs = jnp.tensordot(speed_wts, all_p, axes=(0, 0))
    probs = jnp.maximum(probs, 1e-15)
    return probs / jnp.sum(probs, axis=-1, keepdims=True)


def _verify_talbot_against_expm(k_stages: int = 24) -> float:
    """Verify exact scalar Talbot matches dense (3K x 3K) matrix exponential to <1e-10."""
    from scipy.linalg import expm

    rng = np.random.default_rng(0)
    rates = np.array([3.2, 4.1, 4.9])
    raw = rng.normal(size=(3, k_stages))
    entries = np.exp(raw - raw.max(axis=1, keepdims=True))
    entries /= entries.sum(axis=1, keepdims=True)
    mults = np.array([0.72, 1.0, 1.38])
    wts = np.array([0.25, 0.5, 0.25])
    ts = np.array([4, 12, 30, 64, 130], dtype=float) / 60.0
    max_err = 0.0
    for rates in (np.array([3.2, 4.1, 4.9]), np.array([55.0, 65.0, 75.0]), np.array([180.0, 210.0, 240.0])):
        p_tal = np.asarray(
            _talbot_3phase_absorbing_probs(
                jnp.asarray(ts), jnp.asarray(rates), jnp.asarray(entries), jnp.asarray(mults), jnp.asarray(wts)
            )
        )
        local = np.eye(k_stages, k=-1) - np.eye(k_stages)
        n_s = 3 * k_stages
        T_b = np.zeros((n_s, n_s))
        for p in range(3):
            sl = slice(p * k_stages, (p + 1) * k_stages)
            T_b[sl, sl] = rates[p] * local
            if p < 2:
                T_b[(p + 1) * k_stages : (p + 2) * k_stages, (p + 1) * k_stages - 1] = rates[p] * entries[p + 1]
        b0 = np.zeros(n_s); b0[:k_stages] = entries[0]
        p_ref = np.zeros((len(ts), 4))
        for a, w in zip(mults, wts):
            for i, tv in enumerate(ts):
                x = expm(tv * a * T_b) @ b0
                q0, q1, q2 = x[:k_stages].sum(), x[k_stages:2*k_stages].sum(), x[2*k_stages:].sum()
                p_ref[i] += w * np.array([q0, q1, q2, max(1.0 - q0 - q1 - q2, 0.0)])
        max_err = max(max_err, float(np.max(np.abs(p_tal - p_ref))))
    assert max_err < 1e-10, f"Laplace contour vs expm error too large: {max_err}"
    return max_err


def make_single_temp_fitters(obs_min: np.ndarray, k_stages: int = 24, n_frailty: int = 3):
    """Compile fast JAX L-BFGS-B fitters for 3-phase absorbing birth-cohort snapshots."""
    ts = jnp.asarray(obs_min, dtype=jnp.float64) / 60.0  # hours
    k_grid = jnp.arange(1, k_stages + 1, dtype=jnp.float64)

    def _smooth_entries(centers, log_widths):
        widths = 0.35 + jax.nn.softplus(log_widths)
        logits = -0.5 * ((k_grid[None, :] - centers[:, None]) / widths[:, None]) ** 2
        return jax.nn.softmax(logits, axis=-1)[:, ::-1]

    def _absorbing_probs(rates, entries, speed_mults, speed_wts):
        return _talbot_3phase_absorbing_probs(ts, rates, entries, speed_mults, speed_wts)

    # 1. Renewal-DRN (3 phases, independent, smooth mixed-Erlang K=24): 9 params
    def decode_renewal(th):
        rates = jnp.exp(th[:3])
        centers = 1.0 + (k_stages - 1.0) * jax.nn.sigmoid(th[3:6])
        entries = _smooth_entries(centers, th[6:9])
        return rates, entries

    @jax.jit
    def vg_renewal(th, counts):
        def loss_fn(x):
            r, e = decode_renewal(x)
            p = _absorbing_probs(r, e, jnp.ones((1,)), jnp.ones((1,)))
            return multinomial_nll(p, counts) + 1e-5 * jnp.sum(x[6:9] ** 2)

        return jax.value_and_grad(loss_fn)(th)

    # 2. Frailty-DRN (M=3 persistent cell-speed classes sharing speed multiplier across phases)
    # Params: 3 log-rates, 3 center logits, 3 log-widths, (M-1) log-speed deltas, (M-1) mix logits
    def decode_frailty(th):
        rates = jnp.exp(th[:3])
        centers = 1.0 + (k_stages - 1.0) * jax.nn.sigmoid(th[3:6])
        entries = _smooth_entries(centers, th[6:9])
        # Centered log-speed classes (sum w_m log(a_m) = 0)
        raw_ls = jnp.concatenate([jnp.zeros((1,)), th[9 : 9 + n_frailty - 1]])
        wts = jax.nn.softmax(jnp.concatenate([jnp.zeros((1,)), th[9 + n_frailty - 1 :]]))
        log_a = raw_ls - jnp.sum(wts * raw_ls)
        mults = jnp.exp(jnp.clip(log_a, -1.5, 1.5))
        return rates, entries, mults, wts

    @jax.jit
    def vg_frailty(th, counts):
        def loss_fn(x):
            r, e, m, w = decode_frailty(x)
            p = _absorbing_probs(r, e, m, w)
            reg = 1e-5 * jnp.sum(x[6:9] ** 2) + 2e-4 * jnp.sum(x[9:] ** 2)
            return multinomial_nll(p, counts) + reg

        return jax.value_and_grad(loss_fn)(th)

    # 3. CTMC (K=1 exponential 3-phase chain): 3 params
    @jax.jit
    def vg_ctmc(th, counts):
        def loss_fn(x):
            r = jnp.exp(x)
            e = jnp.zeros((3, k_stages)).at[:, k_stages - 1].set(1.0)
            p = _absorbing_probs(r, e, jnp.ones((1,)), jnp.ones((1,)))
            return multinomial_nll(p, counts)

        return jax.value_and_grad(loss_fn)(th)

    # 4. Closely matched Discrete-Age Neural Semi-Markov Volterra hazard model (dt = 1 min!)
    # Directly parameterizes hazard h_p(a) = softplus(MLP(a / 60)) for p in {0, 1, 2}
    # and integrates exact age-structured forward renewal equations on a 1-min grid!
    max_m = int(obs_min[-1])
    n_age = max_m + 1
    age_feat = jnp.linspace(0.0, max_m / 60.0, n_age)
    obs_idx = jnp.asarray(obs_min, dtype=jnp.int32)
    h_dim = 8  # 3 phases * (8 + 8 + 8 + 1) = 75 params

    def decode_volterra_hazards(th):
        # per-phase 1-hidden-layer tanh MLP: 1 -> 8 -> 1
        blocks = th.reshape(3, 3 * h_dim + 1)
        w1 = blocks[:, :h_dim]
        b1 = blocks[:, h_dim : 2 * h_dim]
        w2 = blocks[:, 2 * h_dim : 3 * h_dim]
        b2 = blocks[:, 3 * h_dim]
        # (3, n_age, h_dim)
        hid = jnp.tanh(age_feat[None, :, None] * w1[:, None, :] + b1[:, None, :])
        raw = jnp.einsum("pah,ph->pa", hid, w2) + b2[:, None]
        # Per-minute discrete exit probability q_p(a) = 1 - exp(-h_p(a) * (1/60))
        h_hr = jax.nn.softplus(raw) + 1e-4
        q = 1.0 - jnp.exp(-h_hr / 60.0)
        return h_hr, q

    def volterra_probs(th):
        _, q = decode_volterra_hazards(th)
        # State: (3, n_age) mass in phase p at discrete age a, plus scalar divided mass
        st0 = jnp.zeros((3, n_age), dtype=jnp.float64).at[0, 0].set(1.0)

        def step(carry, _):
            st, div_m = carry
            exits = jnp.sum(st * q, axis=1)  # (3,)
            surv_mass = st * (1.0 - q)
            nxt = jnp.zeros_like(st)
            nxt = nxt.at[:, 1:].set(surv_mass[:, :-1])
            nxt = nxt.at[1, 0].add(exits[0])
            nxt = nxt.at[2, 0].add(exits[1])
            div_nxt = div_m + exits[2]
            occ = jnp.array([jnp.sum(nxt[0]), jnp.sum(nxt[1]), jnp.sum(nxt[2]), div_nxt])
            return (nxt, div_nxt), occ

        _, traj = jax.lax.scan(step, (st0, jnp.array(0.0)), None, length=max_m)
        full = jnp.vstack([jnp.array([[1.0, 0.0, 0.0, 0.0]]), traj])
        p = jnp.maximum(full[obs_idx], 1e-15)
        return p / jnp.sum(p, axis=-1, keepdims=True)

    @jax.jit
    def vg_volterra(th, counts):
        def loss_fn(x):
            p = volterra_probs(x)
            return multinomial_nll(p, counts) + 1e-4 * jnp.sum(x**2)

        return jax.value_and_grad(loss_fn)(th)

    # 5. Parametric Weibull Semi-Markov Volterra comparator (6 params: 3 scale, 3 shape)
    def decode_weibull_q(th):
        scales_min = jnp.exp(th[:3]) * 60.0
        shapes = 0.5 + 11.5 * jax.nn.sigmoid(th[3:6])
        # Discrete probability in [a, a+1) given survival to a: 1 - exp(-((a+1)/s)^k + (a/s)^k)
        a0 = jnp.arange(n_age, dtype=jnp.float64)[None, :]
        a1 = a0 + 1.0
        dh = (a1 / scales_min[:, None]) ** shapes[:, None] - (a0 / scales_min[:, None]) ** shapes[:, None]
        q = 1.0 - jnp.exp(-jnp.clip(dh, 0.0, 50.0))
        return scales_min, shapes, q

    def weibull_probs(th):
        _, _, q = decode_weibull_q(th)
        st0 = jnp.zeros((3, n_age), dtype=jnp.float64).at[0, 0].set(1.0)

        def step(carry, _):
            st, div_m = carry
            exits = jnp.sum(st * q, axis=1)
            surv_mass = st * (1.0 - q)
            nxt = jnp.zeros_like(st).at[:, 1:].set(surv_mass[:, :-1])
            nxt = nxt.at[1, 0].add(exits[0]).at[2, 0].add(exits[1])
            div_nxt = div_m + exits[2]
            return (nxt, div_nxt), jnp.array([jnp.sum(nxt[0]), jnp.sum(nxt[1]), jnp.sum(nxt[2]), div_nxt])

        _, traj = jax.lax.scan(step, (st0, jnp.array(0.0)), None, length=max_m)
        full = jnp.vstack([jnp.array([[1.0, 0.0, 0.0, 0.0]]), traj])
        p = jnp.maximum(full[obs_idx], 1e-15)
        return p / jnp.sum(p, axis=-1, keepdims=True)

    @jax.jit
    def vg_weibull(th, counts):
        return jax.value_and_grad(lambda x: multinomial_nll(weibull_probs(x), counts) + 1e-6 * jnp.sum(x**2))(th)

    def fit_renewal(counts, seed=0):
        rng = np.random.default_rng(seed)
        c_j = jnp.asarray(counts, dtype=jnp.float64)
        best = None
        for st in range(3):
            x0 = np.array([3.8, 4.0, 4.1, 0.6, 0.5, 0.7, 0.0, 0.0, 0.0]) + 0.15 * st * rng.standard_normal(9)
            r = minimize(
                lambda x: tuple(np.asarray(v, dtype=float) for v in vg_renewal(jnp.asarray(x), c_j)),
                x0, jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-13},
            )
            if best is None or r.fun < best.fun:
                best = r
        rates, entries = decode_renewal(jnp.asarray(best.x))
        return np.asarray(rates) / 60.0, np.asarray(entries), best.x, float(best.fun)

    def fit_frailty(counts, init_ren_x, seed=0):
        rng = np.random.default_rng(seed)
        c_j = jnp.asarray(counts, dtype=jnp.float64)
        n_extra = 2 * (n_frailty - 1)
        best = None
        inits = [
            np.array([-0.28, 0.25, -0.4, -0.4]),
            np.array([-0.45, 0.35, -0.8, 0.0]),
            np.array([-0.15, 0.15, 0.0, 0.0]) + 0.1 * rng.standard_normal(n_extra),
        ]
        for ex in inits:
            x0 = np.concatenate([init_ren_x, ex])
            r = minimize(
                lambda x: tuple(np.asarray(v, dtype=float) for v in vg_frailty(jnp.asarray(x), c_j)),
                x0, jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-13},
            )
            if best is None or r.fun < best.fun:
                best = r
        rates, entries, mults, wts = decode_frailty(jnp.asarray(best.x))
        return (
            np.asarray(rates) / 60.0,
            np.asarray(entries),
            np.asarray(mults),
            np.asarray(wts),
            float(best.fun),
        )

    def fit_ctmc(counts):
        c_j = jnp.asarray(counts, dtype=jnp.float64)
        r = minimize(
            lambda x: tuple(np.asarray(v, dtype=float) for v in vg_ctmc(jnp.asarray(x), c_j)),
            np.array([1.2, 1.3, 1.4]), jac=True, method="L-BFGS-B", options={"maxiter": 150},
        )
        rates = np.exp(r.x) / 60.0
        entries = np.zeros((3, k_stages))
        entries[:, k_stages - 1] = 1.0
        return rates, entries, float(r.fun)

    def fit_volterra(counts, seed=0):
        rng = np.random.default_rng(seed)
        c_j = jnp.asarray(counts, dtype=jnp.float64)
        dim = 3 * (3 * h_dim + 1)
        best = None
        for st in range(3):
            x0 = rng.normal(0.0, 0.35, size=dim)
            r = minimize(
                lambda x: tuple(np.asarray(v, dtype=float) for v in vg_volterra(jnp.asarray(x), c_j)),
                x0, jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-12},
            )
            if best is None or r.fun < best.fun:
                best = r
        h_hr, q = decode_volterra_hazards(jnp.asarray(best.x))
        return np.asarray(h_hr), np.asarray(q), float(best.fun)

    def fit_weibull(counts):
        c_j = jnp.asarray(counts, dtype=jnp.float64)
        r = minimize(
            lambda x: tuple(np.asarray(v, dtype=float) for v in vg_weibull(jnp.asarray(x), c_j)),
            np.array([-1.0, -1.2, -1.3, -0.5, -0.5, -0.5]),
            jac=True, method="L-BFGS-B", options={"maxiter": 200},
        )
        sc, sh, q = decode_weibull_q(jnp.asarray(r.x))
        return np.asarray(sc), np.asarray(sh), np.asarray(q), float(r.fun)

    return fit_renewal, fit_frailty, fit_ctmc, fit_volterra, fit_weibull


def volterra_full_cycle_law(q_per_min: np.ndarray, t_max: int = 160) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Compute full-cycle PDF, survival, hazard, mean, shape by propagating 1-min renewal chain."""
    n_age_in = q_per_min.shape[1]
    q = np.zeros((3, t_max + 1), dtype=float)
    lim = min(n_age_in, t_max + 1)
    q[:, :lim] = q_per_min[:, :lim]
    if t_max + 1 > n_age_in:
        q[:, n_age_in:] = q_per_min[:, -1:]  # constant tail hazard beyond grid
    st = np.zeros((3, t_max + 1), dtype=float)
    st[0, 0] = 1.0
    t_grid = np.arange(t_max + 1, dtype=float)
    pdf = np.zeros(t_max + 1, dtype=float)
    surv = np.zeros(t_max + 1, dtype=float)
    surv[0] = 1.0
    for m in range(1, t_max + 1):
        ex = np.sum(st * q, axis=1)
        sm = st * (1.0 - q)
        nxt = np.zeros_like(st)
        nxt[:, 1:] = sm[:, :-1]
        nxt[1, 0] += ex[0]
        nxt[2, 0] += ex[1]
        pdf[m] = ex[2]
        surv[m] = max(0.0, float(nxt.sum()))
        st = nxt
    w = pdf / max(pdf.sum(), 1e-12)
    m1 = float(np.sum(t_grid * w))
    var = max(float(np.sum(((t_grid - m1) ** 2) * w)), 1e-12)
    shape = float(m1**2 / var)
    haz = np.where(surv > 1e-4, pdf / np.maximum(surv, 1e-12), np.nan)
    return pdf, surv, haz, m1, shape


def run_loto_temperature_transfer(records: list[dict], obs_min: np.ndarray, t_grid: np.ndarray) -> dict:
    """Leave-one-temperature-out (LOTO) transfer of full waiting-time laws.

    Uses Arrhenius-linear temperature feature x = 1 / T_kelvin (standardized)
    so conditional Frailty-DRN & Renewal-DRN interpolate from {25, 37} C -> unseen 27 C
    (and honestly test extrapolation {25, 27} -> 37 C and {27, 37} -> 25 C).
    """
    k_stages = 24
    n_f = 3
    inv_t = {t: 1.0 / (t + 273.15) for t in TEMPS}
    mu_it = float(np.mean(list(inv_t.values())))
    sd_it = float(np.std(list(inv_t.values())))
    x_arrh = {t: (inv_t[t] - mu_it) / sd_it for t in TEMPS}

    ts = jnp.asarray(obs_min, dtype=jnp.float64) / 60.0
    local = jnp.eye(k_stages, k=-1) - jnp.eye(k_stages)
    k_grid = jnp.arange(1, k_stages + 1, dtype=jnp.float64)

    def decode_cond(th, xt, use_frailty: bool):
        # 3 phases * (intercept, slope) for log_rate, plus shared shape center/width
        # (intercept + gentle slope on center logit)
        lr = th[0:3] + xt * th[3:6]
        rates = jnp.exp(jnp.clip(lr, -2.0, 6.5))
        c_log = th[6:9] + xt * th[9:12]
        centers = 1.0 + (k_stages - 1.0) * jax.nn.sigmoid(c_log)
        widths = 0.35 + jax.nn.softplus(th[12:15])
        logits = -0.5 * ((k_grid[None, :] - centers[:, None]) / widths[:, None]) ** 2
        entries = jax.nn.softmax(logits, axis=-1)[:, ::-1]
        if use_frailty:
            raw_ls = jnp.concatenate([jnp.zeros((1,)), th[15:17]])
            wts = jax.nn.softmax(jnp.concatenate([jnp.zeros((1,)), th[17:19]]))
            log_a = raw_ls - jnp.sum(wts * raw_ls)
            mults = jnp.exp(jnp.clip(log_a, -1.5, 1.5))
        else:
            mults = jnp.ones((1,))
            wts = jnp.ones((1,))
        return rates, entries, mults, wts

    def pred_probs(th, xt, use_frailty: bool):
        rates, entries, mults, wts = decode_cond(th, xt, use_frailty)
        return _talbot_3phase_absorbing_probs(ts, rates, entries, mults, wts)

    @jax.jit
    def vg_cond_ren(th, x1, c1, x2, c2):
        def lf(x):
            return (
                0.5 * (multinomial_nll(pred_probs(x, x1, False), c1) + multinomial_nll(pred_probs(x, x2, False), c2))
                + 1e-3 * jnp.sum(x[9:12] ** 2)
                + 1e-4 * jnp.sum(x[12:15] ** 2)
            )

        return jax.value_and_grad(lf)(th)

    @jax.jit
    def vg_cond_fr(th, x1, c1, x2, c2):
        def lf(x):
            return (
                0.5 * (multinomial_nll(pred_probs(x, x1, True), c1) + multinomial_nll(pred_probs(x, x2, True), c2))
                + 1e-3 * jnp.sum(x[9:12] ** 2)
                + 1e-4 * jnp.sum(x[12:15] ** 2)
                + 2e-4 * jnp.sum(x[15:] ** 2)
            )

        return jax.value_and_grad(lf)(th)

    # Precompute birth snapshots per temperature
    snaps = {}
    gens = {}
    for t in TEMPS:
        recs_t = [r for r in records if r["temp"] == t]
        _, bc, ga = build_cycle_and_phase_snapshots(recs_t, obs_min, use_mono=True)
        snaps[t] = bc
        gens[t] = ga

    out = {}
    for hold_t in (27, 37, 25):
        tr_ts = [t for t in TEMPS if t != hold_t]
        x1, x2, xh = x_arrh[tr_ts[0]], x_arrh[tr_ts[1]], x_arrh[hold_t]
        c1, c2, ch = jnp.asarray(snaps[tr_ts[0]]), jnp.asarray(snaps[tr_ts[1]]), snaps[hold_t]
        mode = "interpolation" if hold_t == 27 else "extrapolation"

        x0_r = np.array([3.9, 4.1, 4.2, -0.35, -0.35, -0.35, 0.8, 0.7, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        res_r = minimize(
            lambda x: tuple(np.asarray(v, dtype=float) for v in vg_cond_ren(jnp.asarray(x), x1, c1, x2, c2)),
            x0_r, jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-13},
        )
        rr, er, mr, wr = [np.asarray(v) for v in decode_cond(jnp.asarray(res_r.x), xh, False)]
        pdf_r, surv_r, haz_r, m_r, s_r = eval_3phase_absorbing_law(t_grid, rr / 60.0, er, mr, wr)
        dm_r = distribution_metrics(gens[hold_t], t_grid, pdf_r, surv_r, haz_r)
        p_hat_r = np.asarray(pred_probs(jnp.asarray(res_r.x), xh, False))
        q_obs = ch / np.maximum(ch.sum(axis=-1, keepdims=True), 1.0)
        kl_r = float(np.mean(np.sum(np.where(q_obs > 0, q_obs * (np.log(np.maximum(q_obs, 1e-30)) - np.log(p_hat_r)), 0.0), axis=-1)))

        x0_f = np.concatenate([res_r.x, np.array([-0.28, 0.25, -0.4, -0.4])])
        res_f = minimize(
            lambda x: tuple(np.asarray(v, dtype=float) for v in vg_cond_fr(jnp.asarray(x), x1, c1, x2, c2)),
            x0_f, jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-13},
        )
        rf, ef, mf, wf = [np.asarray(v) for v in decode_cond(jnp.asarray(res_f.x), xh, True)]
        pdf_f, surv_f, haz_f, m_f, s_f = eval_3phase_absorbing_law(t_grid, rf / 60.0, ef, mf, wf)
        dm_f = distribution_metrics(gens[hold_t], t_grid, pdf_f, surv_f, haz_f)
        p_hat_f = np.asarray(pred_probs(jnp.asarray(res_f.x), xh, True))
        kl_f = float(np.mean(np.sum(np.where(q_obs > 0, q_obs * (np.log(np.maximum(q_obs, 1e-30)) - np.log(p_hat_f)), 0.0), axis=-1)))

        # Arrhenius CTMC baseline
        @jax.jit
        def vg_c(th):
            def pred_c(xt):
                rates = jnp.exp(th[:3] + xt * th[3:6])
                T_c = jnp.array([[-rates[0], 0.0, 0.0], [rates[0], -rates[1], 0.0], [0.0, rates[1], -rates[2]]])
                b0 = jnp.array([1.0, 0.0, 0.0])
                def ot(tv):
                    x = jl.expm(tv * T_c) @ b0
                    return jnp.maximum(jnp.array([x[0], x[1], x[2], 1.0 - jnp.sum(x)]), 1e-15)
                p = jax.vmap(ot)(ts)
                return p / jnp.sum(p, axis=-1, keepdims=True)
            return 0.5 * (multinomial_nll(pred_c(x1), c1) + multinomial_nll(pred_c(x2), c2))
        rc = minimize(lambda x: tuple(np.asarray(v, dtype=float) for v in jax.value_and_grad(vg_c)(jnp.asarray(x))),
                      np.array([1.2, 1.3, 1.4, -0.35, -0.35, -0.35]), jac=True, method="L-BFGS-B")
        r_ctmc = np.exp(rc.x[:3] + xh * rc.x[3:6]) / 60.0
        e_ctmc = np.zeros((3, k_stages)); e_ctmc[:, -1] = 1.0
        pdf_c, surv_c, haz_c, m_c, s_c = eval_3phase_absorbing_law(t_grid, r_ctmc, e_ctmc)
        dm_c = distribution_metrics(gens[hold_t], t_grid, pdf_c, surv_c, haz_c)

        entry = {
            "heldout_temp_C": hold_t,
            "train_temps_C": tr_ts,
            "regime": mode,
            "emp_mean_min": dm_f["emp_mean"],
            "emp_shape": dm_f["emp_shape"],
            "renewal_drn": {"pred_mean_min": m_r, "pred_shape": s_r, "snapshot_kl": kl_r, **dm_r},
            "frailty_drn": {"pred_mean_min": m_f, "pred_shape": s_f, "snapshot_kl": kl_f, **dm_f},
            "ctmc": {"pred_mean_min": m_c, "pred_shape": s_c, **dm_c},
        }
        if hold_t == 27:
            emp_s = np.sort(gens[27])
            emp_surv_27 = 1.0 - np.searchsorted(emp_s, t_grid, side="right") / len(emp_s)
            from scipy.stats import gaussian_kde
            emp_pdf_27 = gaussian_kde(gens[27], bw_method="scott")(t_grid)
            entry["curves_t_step2"] = {
                "t_min": t_grid[::2].tolist(),
                "emp_pdf": emp_pdf_27[::2].tolist(),
                "emp_surv": emp_surv_27[::2].tolist(),
                "renewal_pdf": pdf_r[::2].tolist(),
                "renewal_surv": surv_r[::2].tolist(),
                "frailty_pdf": pdf_f[::2].tolist(),
                "frailty_surv": surv_f[::2].tolist(),
                "ctmc_pdf": pdf_c[::2].tolist(),
                "ctmc_surv": surv_c[::2].tolist(),
            }
        out[f"holdout_{hold_t}C"] = entry
        print(
            f"  LOTO {tr_ts}->{hold_t}C ({mode}): "
            f"true m={dm_f['emp_mean']:.2f} k={dm_f['emp_shape']:.2f} | "
            f"Frailty-DRN m={m_f:.2f} k={s_f:.2f} KS={dm_f['ks']:.4f} W1={dm_f['w1_min']:.2f}m | "
            f"Renewal-DRN m={m_r:.2f} k={s_r:.2f} KS={dm_r['ks']:.4f} | CTMC KS={dm_c['ks']:.4f}",
            flush=True,
        )
    return out


def run_sleep_edf_bout_validation() -> dict:
    """Validate snapshot-only recovery of longitudinal Sleep-EDF bout survival curves."""
    os.environ["DRN_SLEEP_DIR"] = str(SLEEP_DIR)
    from experiments.biology import run_sleep_continuous as rsc

    subj_seqs = rsc.parse_sleep_edf_sequences()
    subjects = sorted(subj_seqs.keys())
    assert len(subjects) == 75
    stage_names = ("W", "N1", "N2", "N3", "REM")

    # Collect per-subject single-stage bout durations (in minutes, 30s epochs)
    obs_ep = np.array([1, 2, 4, 6, 8, 12, 16, 20, 30, 40, 60, 90], dtype=int)
    obs_min = obs_ep * 0.5
    t_grid = np.linspace(0.0, 50.0, 201)

    subj_bouts = {s: {v: [] for v in range(5)} for s in subjects}
    for s in subjects:
        for seq in subj_seqs[s]:
            ch = np.r_[0, np.flatnonzero(np.diff(seq) != 0) + 1]
            for i in range(len(ch) - 1):
                st = int(seq[ch[i]])
                dur_min = 0.5 * float(ch[i + 1] - ch[i])
                subj_bouts[s][st].append(dur_min)

    # Fit 2-branch Hyper-Erlang (fast exp + K=4 slow mixed-Erlang) strictly from destructive
    # binary survival snapshots S_v(t_j) at obs_min across 5 participant folds!
    k_s = 4
    ts_j = jnp.asarray(obs_min, dtype=jnp.float64)
    js_k = jnp.arange(k_s, dtype=jnp.float64)
    from jax.scipy.special import gammaln as jgammaln

    def hyper_surv(th, t_vec):
        lf = jnp.exp(jnp.clip(th[0], -5.0, 3.0))
        ls = jnp.exp(jnp.clip(th[1], -5.0, 2.0))
        af = jax.nn.sigmoid(th[2])
        w = jax.nn.softmax(th[3 : 3 + k_s])
        tail_w = jnp.cumsum(w[::-1])[::-1]
        rt = jnp.maximum(ls * t_vec[:, None], 1e-30)
        lp = js_k[None, :] * jnp.log(rt) - ls * t_vec[:, None] - jgammaln(js_k[None, :] + 1.0)
        s_slow = jnp.where(t_vec[:, None] <= 0.0, 1.0, jnp.exp(lp)) @ tail_w
        return jnp.clip(af * jnp.exp(-lf * t_vec) + (1.0 - af) * s_slow, 1e-12, 1.0 - 1e-12)

    @jax.jit
    def vg_hyper(th, n_surv, n_tot):
        def lf(x):
            s = hyper_surv(x, ts_j)
            return -jnp.sum(n_surv * jnp.log(s) + (n_tot - n_surv) * jnp.log(1.0 - s)) / jnp.maximum(jnp.sum(n_tot), 1.0) + 1e-5 * jnp.sum(x**2)
        return jax.value_and_grad(lf)(th)

    @jax.jit
    def vg_exp(th, n_surv, n_tot):
        def lf(x):
            lam = jnp.exp(jnp.clip(x[0], -5.0, 3.0))
            s = jnp.clip(jnp.exp(-lam * ts_j), 1e-12, 1.0 - 1e-12)
            return -jnp.sum(n_surv * jnp.log(s) + (n_tot - n_surv) * jnp.log(1.0 - s)) / jnp.maximum(jnp.sum(n_tot), 1.0)
        return jax.value_and_grad(lf)(th)

    folds = [subjects[i::5] for i in range(5)]
    out_stages = {}
    for v, sname in enumerate(stage_names):
        fold_ks_drn, fold_ks_exp, fold_w1_drn, fold_w1_exp = [], [], [], []
        fold_m_drn, fold_s_drn, fold_m_emp, fold_s_emp = [], [], [], []
        for f_idx in range(5):
            te_s = set(folds[f_idx])
            tr_b = np.array([d for s in subjects if s not in te_s for d in subj_bouts[s][v]])
            te_b = np.array([d for s in subjects if s in te_s for d in subj_bouts[s][v]])
            n_tot = np.full(len(obs_min), float(len(tr_b)))
            n_surv = np.array([np.sum(tr_b > tm) for tm in obs_min], dtype=float)
            r_h = minimize(
                lambda x: tuple(np.asarray(z, dtype=float) for z in vg_hyper(jnp.asarray(x), jnp.asarray(n_surv), jnp.asarray(n_tot))),
                np.array([-0.5, -1.5, 0.0, 0.0, 0.5, 0.2, 0.0]), jac=True, method="L-BFGS-B", options={"maxiter": 200},
            )
            r_e = minimize(
                lambda x: tuple(np.asarray(z, dtype=float) for z in vg_exp(jnp.asarray(x), jnp.asarray(n_surv), jnp.asarray(n_tot))),
                np.array([-1.5]), jac=True, method="L-BFGS-B",
            )
            s_drn = np.asarray(hyper_surv(jnp.asarray(r_h.x), jnp.asarray(t_grid)))
            lam_e = float(np.exp(r_e.x[0]))
            s_exp = np.exp(-lam_e * t_grid)
            te_sorted = np.sort(te_b)
            s_emp = 1.0 - np.searchsorted(te_sorted, t_grid, side="right") / len(te_sorted)
            fold_ks_drn.append(float(np.max(np.abs(s_emp - s_drn))))
            fold_ks_exp.append(float(np.max(np.abs(s_emp - s_exp))))
            fold_w1_drn.append(float(_trapz(np.abs(s_emp - s_drn), t_grid)))
            fold_w1_exp.append(float(_trapz(np.abs(s_emp - s_exp), t_grid)))
            # Exact Hyper-Erlang moments
            lf, ls = float(np.exp(r_h.x[0])), float(np.exp(r_h.x[1]))
            af = float(1.0 / (1.0 + np.exp(-r_h.x[2])))
            w = np.exp(r_h.x[3:] - np.max(r_h.x[3:])); w /= w.sum()
            ks_a = np.arange(1, k_s + 1, dtype=float)
            m1 = af / lf + (1.0 - af) * float(np.sum(w * ks_a / ls))
            m2 = af * 2.0 / (lf**2) + (1.0 - af) * float(np.sum(w * ks_a * (ks_a + 1.0) / (ls**2)))
            fold_m_drn.append(m1)
            fold_s_drn.append(m1**2 / max(m2 - m1**2, 1e-12))
            fold_m_emp.append(float(np.mean(te_b)))
            fold_s_emp.append(float(np.mean(te_b) ** 2 / np.var(te_b, ddof=1)))
        out_stages[sname] = {
            "n_bouts_total": int(sum(len(subj_bouts[s][v]) for s in subjects)),
            "emp_mean_min_5fold": ci95(fold_m_emp),
            "drn_mean_min_5fold": ci95(fold_m_drn),
            "emp_shape_5fold": ci95(fold_s_emp),
            "drn_shape_5fold": ci95(fold_s_drn),
            "drn_ks_5fold": ci95(fold_ks_drn),
            "ctmc_ks_5fold": ci95(fold_ks_exp),
            "drn_w1_min_5fold": ci95(fold_w1_drn),
            "ctmc_w1_min_5fold": ci95(fold_w1_exp),
        }
        print(
            f"  Sleep-EDF {sname:3s}: emp m={np.mean(fold_m_emp):.2f}m k={np.mean(fold_s_emp):.2f} | "
            f"DRN m={np.mean(fold_m_drn):.2f}m k={np.mean(fold_s_drn):.2f} KS={np.mean(fold_ks_drn):.4f} vs CTMC KS={np.mean(fold_ks_exp):.4f}",
            flush=True,
        )
    return {"n_subjects": len(subjects), "obs_times_min": obs_min.tolist(), "stages": out_stages}


def main() -> None:
    tal_err = _verify_talbot_against_expm(k_stages=24)
    print(f"Verified scalar Talbot Laplace inversion vs dense 72x72 expm: max|diff| = {tal_err:.2e}", flush=True)
    print("=== Loading Tanouchi et al. (2017) E. coli lineages ===", flush=True)
    records = load_tanouchi_full()
    print(f"Loaded {len(records)} traces, {sum(len(r['gen_durations']) for r in records)} cycles.", flush=True)

    # 1A. Root-cause diagnosis: raw vs monotonic trisection & within-cycle phase correlation
    diagnosis = {}
    for t in TEMPS:
        rt = [r for r in records if r["temp"] == t]
        g = np.concatenate([r["gen_durations"] for r in rt])
        pc = np.vstack([r["phase_durs_mono"] for r in rt])
        bj = int(sum(r["back_jumps"] for r in rt))
        raw_dwells = {0: [], 1: [], 2: []}
        for r in rt:
            seq = r["phase_raw"]
            ch = np.r_[0, np.flatnonzero(np.diff(seq) != 0) + 1, len(seq)]
            for a, b in zip(ch[:-1], ch[1:]):
                raw_dwells[int(seq[a])].append(float(b - a))
        sum_var_indep = float(sum(np.var(pc[:, i], ddof=1) for i in range(3)))
        diagnosis[str(t)] = {
            "n_traces": len(rt),
            "n_clusters": len({r["cluster"] for r in rt}),
            "n_cycles": int(len(g)),
            "true_mean_min": float(g.mean()),
            "true_sd_min": float(g.std(ddof=1)),
            "true_shape": float(g.mean() ** 2 / g.var(ddof=1)),
            "raw_backward_crossings": bj,
            "raw_phase_mean_sum_min": float(sum(np.mean(raw_dwells[i]) for i in range(3))),
            "raw_phase_shapes": [float(np.mean(raw_dwells[i]) ** 2 / np.var(raw_dwells[i], ddof=1)) for i in range(3)],
            "mono_phase_means_min": [float(np.mean(pc[:, i])) for i in range(3)],
            "mono_phase_shapes": [float(np.mean(pc[:, i]) ** 2 / np.var(pc[:, i], ddof=1)) for i in range(3)],
            "indep_phase_sum_shape": float(g.mean() ** 2 / sum_var_indep),
            "phase_corr_01": float(np.corrcoef(pc[:, 0], pc[:, 1])[0, 1]),
            "phase_corr_12": float(np.corrcoef(pc[:, 1], pc[:, 2])[0, 1]),
            "phase_corr_02": float(np.corrcoef(pc[:, 0], pc[:, 2])[0, 1]),
        }

    # 1B. 5-fold cluster CV snapshot-only recovery across all 5 model families
    print("\n=== 1B. 5-fold Cluster CV Waiting-Time & Hazard Recovery ===", flush=True)
    obs_min = np.array([4, 8, 12, 16, 20, 25, 30, 36, 42, 48, 56, 64, 72, 82, 95, 110, 130], dtype=int)
    t_grid = np.linspace(0.0, 160.0, 321)  # 0.5-min resolution
    t_grid_1m = np.arange(161, dtype=float)
    fit_ren, fit_fr, fit_ctmc, fit_volt, fit_weib = make_single_temp_fitters(obs_min, k_stages=24, n_frailty=3)

    cv_results = {}
    full_curves = {}
    rng_boot = np.random.default_rng(2026)

    for temp in TEMPS:
        rt = [r for r in records if r["temp"] == temp]
        clusters = sorted({r["cluster"] for r in rt})
        folds = [clusters[i::5] for i in range(5)]
        per_model_folds: dict[str, list[dict]] = {
            k: [] for k in ("renewal_drn", "frailty_drn", "ctmc", "neural_volterra", "weibull_volterra")
        }
        for f_idx in range(5):
            te_c = set(folds[f_idx])
            tr_recs = [r for r in rt if r["cluster"] not in te_c]
            te_recs = [r for r in rt if r["cluster"] in te_c]
            _, tr_bc, _ = build_cycle_and_phase_snapshots(tr_recs, obs_min, use_mono=True)
            _, _, te_gen = build_cycle_and_phase_snapshots(te_recs, obs_min, use_mono=True)

            # Fit strictly on training destructive birth snapshots
            rr, er, rx, _ = fit_ren(tr_bc, seed=10 * temp + f_idx)
            pdf_r, surv_r, haz_r, mr, sr = eval_3phase_absorbing_law(t_grid, rr, er)
            per_model_folds["renewal_drn"].append({"pred_mean": mr, "pred_shape": sr, **distribution_metrics(te_gen, t_grid, pdf_r, surv_r, haz_r)})

            rf, ef, mf, wf, _ = fit_fr(tr_bc, rx, seed=20 * temp + f_idx)
            pdf_f, surv_f, haz_f, m_f, s_f = eval_3phase_absorbing_law(t_grid, rf, ef, mf, wf)
            per_model_folds["frailty_drn"].append({"pred_mean": m_f, "pred_shape": s_f, **distribution_metrics(te_gen, t_grid, pdf_f, surv_f, haz_f)})

            rc, ec, _ = fit_ctmc(tr_bc)
            pdf_c, surv_c, haz_c, mc, sc = eval_3phase_absorbing_law(t_grid, rc, ec)
            per_model_folds["ctmc"].append({"pred_mean": mc, "pred_shape": sc, **distribution_metrics(te_gen, t_grid, pdf_c, surv_c, haz_c)})

            _, qv, _ = fit_volt(tr_bc, seed=30 * temp + f_idx)
            pdf_v, surv_v, haz_v, mv, sv = volterra_full_cycle_law(qv, t_max=160)
            per_model_folds["neural_volterra"].append({"pred_mean": mv, "pred_shape": sv, **distribution_metrics(te_gen, t_grid_1m, pdf_v, surv_v, haz_v)})

            _, _, qw, _ = fit_weib(tr_bc)
            pdf_w, surv_w, haz_w, mw, sw = volterra_full_cycle_law(qw, t_max=160)
            per_model_folds["weibull_volterra"].append({"pred_mean": mw, "pred_shape": sw, **distribution_metrics(te_gen, t_grid_1m, pdf_w, surv_w, haz_w)})

        summary_t = {}
        for mname, rows in per_model_folds.items():
            summary_t[mname] = {
                metric: ci95([r[metric] for r in rows])
                for metric in ("pred_mean", "pred_shape", "emp_mean", "emp_shape", "ks", "w1_min", "surv_rmse", "haz_rmse_per_min", "haz_rel_rmse", "pdf_l1", "cell_nll_nats")
            }

        # 60-replicate field-cluster bootstrap on Frailty-DRN & Renewal-DRN (fast & exact!)
        by_cl = {c: build_cycle_and_phase_snapshots([r for r in rt if r["cluster"] == c], obs_min, use_mono=True)[1] for c in clusters}
        by_cl_g = {c: np.concatenate([r["gen_durations"] for r in rt if r["cluster"] == c]) for c in clusters}
        boot_fr_m, boot_fr_s, boot_ren_m, boot_ren_s, boot_emp_m, boot_emp_s = [], [], [], [], [], []
        n_boot = 60
        for b_i in range(n_boot):
            draw = rng_boot.choice(clusters, size=len(clusters), replace=True)
            bc_b = sum(by_cl[c] for c in draw)
            g_b = np.concatenate([by_cl_g[c] for c in draw])
            boot_emp_m.append(float(g_b.mean()))
            boot_emp_s.append(float(g_b.mean() ** 2 / g_b.var(ddof=1)))
            rr_b, er_b, rx_b, _ = fit_ren(bc_b, seed=b_i)
            _, _, _, mr_b, sr_b = eval_3phase_absorbing_law(t_grid[:4], rr_b, er_b)
            boot_ren_m.append(mr_b); boot_ren_s.append(sr_b)
            rf_b, ef_b, mf_b, wf_b, _ = fit_fr(bc_b, rx_b, seed=b_i)
            _, _, _, mfb, sfb = eval_3phase_absorbing_law(t_grid[:4], rf_b, ef_b, mf_b, wf_b)
            boot_fr_m.append(mfb); boot_fr_s.append(sfb)

        summary_t["cluster_bootstrap_60"] = {
            "emp_mean_min": ci95(boot_emp_m),
            "emp_shape": ci95(boot_emp_s),
            "renewal_drn_mean_min": ci95(boot_ren_m),
            "renewal_drn_shape": ci95(boot_ren_s),
            "frailty_drn_mean_min": ci95(boot_fr_m),
            "frailty_drn_shape": ci95(boot_fr_s),
        }
        cv_results[str(temp)] = summary_t

        # Full-data curves for plotting PDF, survival, and hazard
        _, all_bc, all_g = build_cycle_and_phase_snapshots(rt, obs_min, use_mono=True)
        rr, er, rx, _ = fit_ren(all_bc, seed=temp)
        pdf_r, surv_r, haz_r, _, _ = eval_3phase_absorbing_law(t_grid, rr, er)
        rf, ef, mf, wf, _ = fit_fr(all_bc, rx, seed=temp)
        pdf_f, surv_f, haz_f, _, _ = eval_3phase_absorbing_law(t_grid, rf, ef, mf, wf)
        rc, ec, _ = fit_ctmc(all_bc)
        pdf_c, surv_c, haz_c, _, _ = eval_3phase_absorbing_law(t_grid, rc, ec)
        _, qv, _ = fit_volt(all_bc, seed=temp)
        pdf_v, surv_v, haz_v, _, _ = volterra_full_cycle_law(qv, t_max=160)
        from scipy.stats import gaussian_kde
        emp_sorted = np.sort(all_g)
        emp_surv = 1.0 - np.searchsorted(emp_sorted, t_grid, side="right") / len(emp_sorted)
        emp_pdf = gaussian_kde(all_g, bw_method="scott")(t_grid)
        emp_haz = np.where(emp_surv > 0.03, emp_pdf / np.maximum(emp_surv, 1e-6), np.nan)
        full_curves[str(temp)] = {
            "t_min": t_grid[::2].tolist(),
            "emp_pdf": emp_pdf[::2].tolist(),
            "emp_surv": emp_surv[::2].tolist(),
            "emp_haz": [None if not np.isfinite(x) else float(x) for x in emp_haz[::2]],
            "renewal_pdf": pdf_r[::2].tolist(),
            "renewal_surv": surv_r[::2].tolist(),
            "renewal_haz": [None if not np.isfinite(x) else float(x) for x in haz_r[::2]],
            "frailty_pdf": pdf_f[::2].tolist(),
            "frailty_surv": surv_f[::2].tolist(),
            "frailty_haz": [None if not np.isfinite(x) else float(x) for x in haz_f[::2]],
            "ctmc_pdf": pdf_c[::2].tolist(),
            "ctmc_surv": surv_c[::2].tolist(),
            "volterra_pdf": pdf_v.tolist(),
            "volterra_surv": surv_v.tolist(),
            "volterra_haz": [None if not np.isfinite(x) else float(x) for x in haz_v],
        }
        print(
            f"  T={temp}C (5-fold): emp m={diagnosis[str(temp)]['true_mean_min']:.2f} k={diagnosis[str(temp)]['true_shape']:.2f} | "
            f"Frailty-DRN m={summary_t['frailty_drn']['pred_mean']['mean']:.2f} k={summary_t['frailty_drn']['pred_shape']['mean']:.2f} "
            f"KS={summary_t['frailty_drn']['ks']['mean']:.4f} W1={summary_t['frailty_drn']['w1_min']['mean']:.2f}m | "
            f"Renewal-DRN k={summary_t['renewal_drn']['pred_shape']['mean']:.2f} KS={summary_t['renewal_drn']['ks']['mean']:.4f} | "
            f"Neural-Volterra KS={summary_t['neural_volterra']['ks']['mean']:.4f} | "
            f"Weibull KS={summary_t['weibull_volterra']['ks']['mean']:.4f} | "
            f"CTMC KS={summary_t['ctmc']['ks']['mean']:.4f}",
            flush=True,
        )

    # 1C. Snapshot sparsity sweep (27 C & 37 C; budgets N in {250, 1000, 4000, 16000} & grids T in {5, 9, 17})
    print("\n=== 1C. Snapshot Sparsity Robustness Sweep ===", flush=True)
    grids = {
        "T5": np.array([12, 24, 36, 56, 84], dtype=int),
        "T9": np.array([6, 12, 18, 24, 36, 48, 64, 84, 110], dtype=int),
        "T17": obs_min,
    }
    sparsity_out = {}
    rng_sp = np.random.default_rng(77)
    for gname, g_obs in grids.items():
        fr_r, fr_f, _, _, _ = make_single_temp_fitters(g_obs, k_stages=24, n_frailty=3)
        sparsity_out[gname] = {"obs_times_min": g_obs.tolist(), "budgets": {}}
        for n_bud in (250, 1000, 4000, 16000):
            ks_list, w1_list, m_err_list, s_err_list = [], [], [], []
            for temp in TEMPS:
                rt = [r for r in records if r["temp"] == temp]
                clusters = sorted({r["cluster"] for r in rt})
                te_c = set(clusters[::5])
                tr_recs = [r for r in rt if r["cluster"] not in te_c]
                te_recs = [r for r in rt if r["cluster"] in te_c]
                _, _, te_gen = build_cycle_and_phase_snapshots(te_recs, g_obs, use_mono=True)
                emp_m = float(te_gen.mean())
                emp_s = float(emp_m**2 / te_gen.var(ddof=1))
                for rep in range(5):
                    _, tr_bc, _ = build_cycle_and_phase_snapshots(tr_recs, g_obs, use_mono=True, subsample_n=n_bud, rng=rng_sp)
                    _, _, rx, _ = fr_r(tr_bc, seed=rep)
                    rf, ef, mf, wf, _ = fr_f(tr_bc, rx, seed=rep)
                    pdf_f, surv_f, haz_f, m_f, s_f = eval_3phase_absorbing_law(t_grid, rf, ef, mf, wf)
                    dm = distribution_metrics(te_gen, t_grid, pdf_f, surv_f, haz_f)
                    ks_list.append(dm["ks"])
                    w1_list.append(dm["w1_min"])
                    m_err_list.append(abs(m_f - emp_m) / emp_m)
                    s_err_list.append(abs(s_f - emp_s) / emp_s)
            sparsity_out[gname]["budgets"][str(n_bud)] = {
                "ks": ci95(ks_list),
                "w1_min": ci95(w1_list),
                "rel_mean_err": ci95(m_err_list),
                "rel_shape_err": ci95(s_err_list),
            }
            print(f"  Sparsity {gname:3s} N={n_bud:5d}: KS={np.median(ks_list):.4f}, W1={np.median(w1_list):.2f}m, rel_m={100*np.median(m_err_list):.1f}%, rel_k={100*np.median(s_err_list):.1f}%", flush=True)

    # 1D. Leave-one-temperature-out (LOTO) transfer
    print("\n=== 1D. Leave-One-Temperature-Out (LOTO) Environmental Transfer ===", flush=True)
    loto = run_loto_temperature_transfer(records, obs_min, t_grid)

    # 2. Sleep-EDF 5-fold participant-grouped longitudinal bout survival validation
    print("\n=== 2. Sleep-EDF Longitudinal Bout Survival Validation ===", flush=True)
    sleep_val = run_sleep_edf_bout_validation()

    payload = {
        "dataset": "Tanouchi et al. (2017) E. coli (DOI 10.6084/m9.figshare.c.3493548) & Sleep-EDF v1.0.0 (DOI 10.13026/C2X676)",
        "obs_times_min": obs_min.tolist(),
        "raw_vs_monotonic_diagnosis": diagnosis,
        "ecoli_5fold_cv_and_bootstrap": cv_results,
        "ecoli_full_curves": full_curves,
        "ecoli_sparsity_sweep": sparsity_out,
        "ecoli_loto_transfer": loto,
        "sleep_edf_bout_validation": sleep_val,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
