"""Bacterial Observation-Protocol Audit & Nonparametric Comparator (Tanouchi et al., 2017).

Addresses four methodological questions on the E. coli microfluidic validation (18,972 cycles
across 279 traces at 25, 27 and 37 C; DOI 10.6084/m9.figshare.c.3493548):

1. Does phase assignment use future information (eventual division size L_div or past trace)?
   Compares four strictly fold-isolated phase-labeling protocols across 5-fold field-cluster CV:
     - `instant_tertiles`: 100% destructive snapshot-only! Fixed (q_33, q_67) tertiles of
       instantaneous log(L(t)) estimated *exclusively inside each training fold* (zero L_birth,
       zero L_div, zero trajectory history!). Note: instantaneous length is non-monotonic so
       cells can occupy any of {0,1,2} at birth or oscillate slightly between frames; modeled
       as snapshot counts into {Phase 0, Phase 1, Phase 2, Divided}.
     - `causal_doubling_inst`: Strictly causal birth-referenced instantaneous ratio
       log(L(t) / L_birth) / log(2) in {<1/3, [1/3,2/3), >=2/3} (zero L_div, zero history).
     - `causal_doubling_mono`: Strictly causal running-maximum progress up to time t
       max_{s<=t} log(L(s) / L_birth) / log(2) (zero future L_div!).
     - `retro_cumprog`: Retrospective normalized cumulative progress
       max_{s<=t} log(L(s) / L_birth) / log(L_div / L_birth) (uses eventual L_div; reported
       explicitly as an idealized internal-progress reference).

2. Are preprocessing & thresholds performed strictly inside training folds?
   Yes — training-fold tertiles are computed only from training clusters and explicitly verified
   zero cluster overlap between train and test splits.

3. Can the cycle-duration law be recovered directly from empirical birth-cohort survival
   proportions S_hat(t_j) = 1 - p_3(t_j) without a DRN?
   Compares Frailty-DRN & Renewal-DRN against a direct nonparametric PAVA-isotonic + PCHIP
   monotone survival estimator (and finite-difference hazard) using observed p_3(t_j) across:
     - Dense (T=17), medium (T=9), and sparse (T=5) snapshot grids,
     - Both full counts and finite destructive cell budgets (N in {250, 1000, 4000}).

4. What additional information do DRNs recover beyond binary divided-fraction survival?
   - Continuous densities & smooth hazard rates between sparse/noisy snapshots (lower PDF L1,
     hazard rel. RMSE, and held-out per-cell NLL than nonparametric PCHIP on sparse/finite data).
   - Individual sub-phase dwell times (m_0, m_1, m_2) vs. empirical held-out phase durations.
   - Live-cell-only snapshot test (normalized [p_0, p_1, p_2] proportions *without* observing
     divided fraction p_3, where direct 1 - p_3(t_j) is undefined!), reporting both what is
     recoverable (early Phase 0/1 kinetics and symmetric-phase total cycle proxy) and what is
     unidentifiable without absorbed counts.

Outputs -> `results/archived/nmi_ecoli_protocol_audit.json`.
"""

from __future__ import annotations

from hashlib import md5
import json
import os
from pathlib import Path
import re
import sys
import zipfile

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from scipy.stats import gaussian_kde, wasserstein_distance

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from diff_renewal.observations import multinomial_nll  # noqa: E402
from experiments.biology.run_ecoli_mechanism_validation import (  # noqa: E402
    TANOUCHI_META,
    TEMPS,
    _talbot_3phase_absorbing_probs,
    ci95,
    distribution_metrics,
    eval_3phase_absorbing_law,
)

_trapz = getattr(np, "trapezoid", np.trapz)
ECOLI_DIR = Path(os.environ.get("DRN_ECOLI_DIR", str(ROOT / "data_cache" / "tanouchi")))
OUT_PATH = ROOT / "results" / "archived" / "nmi_ecoli_protocol_audit.json"


def load_raw_cycles() -> list[dict]:
    """Load exact per-cycle time-indexed length arrays from checksum-verified Tanouchi ZIPs."""
    records = []
    for temp, expected_md5 in TANOUCHI_META.items():
        zpath = ECOLI_DIR / f"tanouchi_{temp}.zip"
        assert zpath.exists(), f"Missing {zpath}"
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
                cycles = []
                for s_idx, e_idx in zip(div[:-1], div[1:]):
                    dur = float(arr[e_idx, 0] - arr[s_idx, 0])
                    if dur < 6.0:
                        continue
                    t_rel = arr[s_idx:e_idx, 0] - arr[s_idx, 0]
                    l_seg = np.maximum(arr[s_idx:e_idx, 2], 1e-6)
                    cycles.append((dur, t_rel, l_seg))
                if cycles:
                    records.append(
                        {
                            "temp": temp,
                            "cluster": f"{temp}/{field}",
                            "trace_id": f"{temp}/{field}_{trace_num}",
                            "cycles": cycles,
                        }
                    )
    return records


def build_protocol_birth_snapshots(
    recs: list[dict],
    obs_min: np.ndarray,
    protocol: str,
    *,
    log_l_cuts: tuple[float, float] | None = None,
    subsample_n: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (T, 4) birth-cohort destructive snapshot counts under a named protocol.

    Protocols:
      - `instant_tertiles`: instantaneous log(L(t)) vs fixed training-fold tertiles (q33, q67).
        Uses ZERO future information, ZERO L_birth, ZERO trajectory history.
      - `causal_doubling_inst`: instantaneous log(L(t)/L_birth)/log(2) in {<1/3, <2/3, >=2/3}.
        Uses only birth size L_birth and instantaneous L(t); ZERO future L_div, ZERO history.
      - `causal_doubling_mono`: running-max max_{s<=t} log(L(s)/L_birth)/log(2).
        Strictly causal up to time t; ZERO future L_div.
      - `retro_cumprog`: running-max max_{s<=t} log(L(s)/L_birth)/log(L_div/L_birth).
        Retrospective (uses eventual pre-division size L_div); idealized internal-progress ref.
    """
    n_t = len(obs_min)
    counts = np.zeros((n_t, 4), dtype=float)
    gen_durs = []
    phase_durs_emp = []  # only meaningful as ordered dwell sums for monotonic protocols

    if protocol == "instant_tertiles":
        assert log_l_cuts is not None, "Must pass training-fold log_l_cuts"
        q1, q2 = log_l_cuts

    for r in recs:
        for dur, t_rel, l_seg in r["cycles"]:
            gen_durs.append(dur)
            log_l = np.log(l_seg)
            if protocol == "instant_tertiles":
                ph_seq = np.where(log_l < q1, 0, np.where(log_l < q2, 1, 2))
            elif protocol == "causal_doubling_inst":
                prog = (log_l - log_l[0]) / np.log(2.0)
                ph_seq = np.where(prog < 1.0 / 3.0, 0, np.where(prog < 2.0 / 3.0, 1, 2))
            elif protocol == "causal_doubling_mono":
                prog = np.maximum.accumulate((log_l - log_l[0]) / np.log(2.0))
                ph_seq = np.where(prog < 1.0 / 3.0, 0, np.where(prog < 2.0 / 3.0, 1, 2))
            elif protocol == "retro_cumprog":
                denom = max(log_l[-1] - log_l[0], np.log(1.05))
                prog = np.maximum.accumulate(np.maximum(log_l - log_l[0], 0.0) / denom)
                ph_seq = np.where(prog < 1.0 / 3.0, 0, np.where(prog < 2.0 / 3.0, 1, 2))
            else:
                raise ValueError(f"Unknown protocol: {protocol}")

            dt_m = float(np.median(np.diff(t_rel))) if len(t_rel) > 1 else 1.0
            phase_durs_emp.append(
                (
                    float(np.sum(ph_seq == 0) * dt_m),
                    float(np.sum(ph_seq == 1) * dt_m),
                    float(np.sum(ph_seq == 2) * dt_m),
                )
            )
            # Sample strictly at snapshot time t_j: if t_j >= dur, cell has divided (state 3)
            # Otherwise take the frame index right at t_j (last observed frame <= t_j)
            idx_arr = np.searchsorted(t_rel, obs_min, side="right") - 1
            for ti, tm in enumerate(obs_min):
                if tm >= dur:
                    counts[ti, 3] += 1.0
                else:
                    fi = int(np.clip(idx_arr[ti], 0, len(ph_seq) - 1))
                    counts[ti, int(ph_seq[fi])] += 1.0

    if subsample_n is not None:
        assert rng is not None
        per_t = max(10, int(round(subsample_n / n_t)))
        sub = np.zeros_like(counts)
        for ti in range(n_t):
            tot = counts[ti].sum()
            if tot > 0:
                sub[ti] = rng.multinomial(per_t, counts[ti] / tot)
        counts = sub

    return counts, np.asarray(gen_durs, dtype=float), np.asarray(phase_durs_emp, dtype=float)


def pava_nonincreasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact Pool-Adjacent-Violators Algorithm (PAVA) for weighted non-increasing survival."""
    # Negate y to enforce non-decreasing, then negate back
    vals = list(-np.asarray(y, dtype=float))
    wts = list(np.asarray(w, dtype=float))
    lens = [1] * len(vals)
    i = 0
    while i < len(vals) - 1:
        if vals[i] > vals[i + 1]:
            nw = wts[i] + wts[i + 1]
            nv = (vals[i] * wts[i] + vals[i + 1] * wts[i + 1]) / max(nw, 1e-12)
            vals[i] = nv
            wts[i] = nw
            lens[i] += lens[i + 1]
            del vals[i + 1], wts[i + 1], lens[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    out = np.empty(len(y), dtype=float)
    pos = 0
    for v, ln in zip(vals, lens):
        out[pos : pos + ln] = -v
        pos += ln
    return np.clip(out, 0.0, 1.0)


def eval_nonparametric_survival(
    obs_min: np.ndarray,
    birth_counts: np.ndarray,
    t_grid: np.ndarray,
    *,
    method: str = "pava_pchip",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Direct nonparametric survival estimator from binary divided fraction p_3(t_j) ONLY.

    Anchors S(0) = 1.0, enforces monotone non-increasing S_hat(t_j) via exact weighted PAVA,
    and interpolates onto `t_grid` via monotone PCHIP (or piecewise linear), deriving
    f(t) = -dS/dt and h(t) = f(t) / S(t). Tails beyond obs_min[-1] decay exponentially if S>0.
    """
    n_tot = np.maximum(birth_counts.sum(axis=1), 1.0)
    s_raw = 1.0 - birth_counts[:, 3] / n_tot
    s_iso = pava_nonincreasing(s_raw, n_tot)

    t_knots = np.r_[0.0, obs_min.astype(float)]
    s_knots = np.r_[1.0, s_iso]
    if method == "pava_pchip":
        interp = PchipInterpolator(t_knots, s_knots, extrapolate=False)
        surv = interp(np.minimum(t_grid, t_knots[-1]))
        pdf = np.maximum(-interp.derivative()(np.minimum(t_grid, t_knots[-1])), 0.0)
    else:
        surv = np.interp(t_grid, t_knots, s_knots)
        pdf = np.maximum(-np.gradient(surv, t_grid), 0.0)

    # Smooth exponential tail extension beyond last snapshot if surviving mass > 0
    tail_mask = t_grid > t_knots[-1]
    if np.any(tail_mask):
        s_end = max(float(s_knots[-1]), 0.0)
        if s_end > 1e-6:
            dt_last = max(t_knots[-1] - t_knots[-2], 1.0)
            s_prev = max(float(s_knots[-2]), s_end + 1e-4)
            lam_t = max(-np.log(s_end / s_prev) / dt_last, 0.02)
            dt_ext = t_grid[tail_mask] - t_knots[-1]
            surv[tail_mask] = s_end * np.exp(-lam_t * dt_ext)
            pdf[tail_mask] = s_end * lam_t * np.exp(-lam_t * dt_ext)
        else:
            surv[tail_mask] = 0.0
            pdf[tail_mask] = 0.0

    surv = np.clip(surv, 0.0, 1.0)
    # Normalize PDF gently onto grid with tiny floor for finite NLL evaluation
    area = float(_trapz(pdf, t_grid))
    if area > 1e-8:
        pdf = pdf * ((1.0 - float(surv[-1])) / area)
    m1 = float(_trapz(surv, t_grid))
    m2 = float(2.0 * _trapz(t_grid * surv, t_grid))
    var = max(m2 - m1**2, 1e-12)
    shape = float(m1**2 / var)
    haz = np.where(surv > 1e-4, pdf / np.maximum(surv, 1e-12), np.nan)
    return pdf, surv, haz, m1, shape


def make_fast_fitters(obs_min: np.ndarray, k_stages: int = 24, n_frailty: int = 3):
    """Compile exact hyperbolic-Laplace Renewal-DRN, Frailty-DRN, and Live-Only DRN fitters."""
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

    # Also binary-only Frailty-DRN (sees ONLY p_3 vs 1-p_3, ablating what 3 internal phases add!)
    @jax.jit
    def vg_fr_binary(th, counts_4):
        n_div = counts_4[:, 3]
        n_alive = jnp.sum(counts_4[:, :3], axis=1)
        tot = jnp.maximum(jnp.sum(counts_4), 1.0)
        def lf(x):
            r, e, m, w = decode_fr(x)
            p = _talbot_3phase_absorbing_probs(ts, r, e, m, w)
            p_div = jnp.clip(p[:, 3], 1e-12, 1.0 - 1e-12)
            nll = -jnp.sum(n_div * jnp.log(p_div) + n_alive * jnp.log(1.0 - p_div)) / tot
            return nll + 1e-5 * jnp.sum(x[6:9] ** 2) + 2e-4 * jnp.sum(x[9:] ** 2) + 1e-3 * jnp.sum((x[:3] - jnp.mean(x[:3])) ** 2)
        return jax.value_and_grad(lf)(th)

    # Live-cell-only symmetric-phase DRN (sees ONLY normalized [p_0, p_1, p_2], NO p_3 at all!)
    # Shares single phase rate & clock shape across all 3 equal-log-length elongation phases
    @jax.jit
    def vg_live_sym(th, counts_3):
        def lf(x):
            r = jnp.repeat(jnp.exp(x[0]), 3)
            c = jnp.repeat(1.0 + (k_stages - 1.0) * jax.nn.sigmoid(x[1]), 3)
            lw = jnp.repeat(x[2], 3)
            e = _smooth_entries(c, lw)
            p4 = _talbot_3phase_absorbing_probs(ts, r, e, jnp.ones((1,)), jnp.ones((1,)))
            p3 = jnp.maximum(p4[:, :3], 1e-15)
            p3 = p3 / jnp.sum(p3, axis=-1, keepdims=True)
            return multinomial_nll(p3, counts_3) + 1e-4 * (x[2] ** 2)
        return jax.value_and_grad(lf)(th)

    # Also Instantaneous-snapshot Frailty-DRN allowing non-zero birth occupancy across {0,1,2}
    # (for `instant_tertiles`, large newborn cells can already be in Phase 1 at t=0!)
    @jax.jit
    def vg_fr_inst(th, counts):
        # th[:13] standard frailty + th[13:15] entry-phase bias? Actually standard birth enters phase 0,
        # which lets us directly test whether raw instantaneous tertiles work with standard DRN *and*
        # check misclassification/birth-size spread with a 3-node initial mixture pi0!
        def lf(x):
            r, e, m, w = decode_fr(x[:13])
            p_base = _talbot_3phase_absorbing_probs(ts, r, e, m, w)
            # Soft confusion matrix over alive phases {0,1,2} capturing instantaneous size overlap
            # Keep strictly column-stochastic diagonal-dominant; divided state 3 is exact!
            pi_logits = jnp.array([
                [0.0, x[13], -8.0],
                [x[14], 0.0, x[15]],
                [-8.0, x[16], 0.0],
            ])
            M_obs = jax.nn.softmax(pi_logits, axis=0)  # columns sum to 1 over {0,1,2}
            p_alive_obs = p_base[:, :3] @ M_obs.T
            p_obs = jnp.concatenate([p_alive_obs, p_base[:, 3:4]], axis=-1)
            p_obs = jnp.clip(p_obs, 1e-15, 1.0)
            p_obs = p_obs / jnp.sum(p_obs, axis=-1, keepdims=True)
            reg = 1e-5 * jnp.sum(x[6:9] ** 2) + 2e-4 * jnp.sum(x[9:13] ** 2) + 1e-3 * jnp.sum((x[13:] + 2.5) ** 2)
            return multinomial_nll(p_obs, counts) + reg
        return jax.value_and_grad(lf)(th)

    def fit_ren(counts, seed=0):
        c_j = jnp.asarray(counts, dtype=jnp.float64)
        inits = [
            np.array([3.6, 3.8, 3.9, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0]),
            np.array([3.0, 3.2, 3.3, -0.2, 0.2, 0.2, 0.3, 0.3, 0.3]),
        ]
        best = None
        for x0 in inits:
            r = minimize(lambda x: tuple(np.asarray(v, float) for v in vg_ren(jnp.asarray(x), c_j)),
                         x0, jac=True, method="L-BFGS-B", options={"maxiter": 180, "ftol": 1e-12})
            if best is None or r.fun < best.fun:
                best = r
        rates, entries = decode_ren(jnp.asarray(best.x))
        return np.asarray(rates) / 60.0, np.asarray(entries), best.x

    def fit_fr(counts, init_rx, seed=0):
        c_j = jnp.asarray(counts, dtype=jnp.float64)
        inits = [
            np.concatenate([init_rx, np.array([-0.28, 0.25, -0.4, -0.4])]),
            np.concatenate([init_rx, np.array([-0.42, 0.35, -0.7, 0.0])]),
        ]
        best = None
        for x0 in inits:
            r = minimize(lambda x: tuple(np.asarray(v, float) for v in vg_fr(jnp.asarray(x), c_j)),
                         x0, jac=True, method="L-BFGS-B", options={"maxiter": 180, "ftol": 1e-12})
            if best is None or r.fun < best.fun:
                best = r
        r_, e_, m_, w_ = decode_fr(jnp.asarray(best.x))
        return np.asarray(r_) / 60.0, np.asarray(e_), np.asarray(m_), np.asarray(w_), best.x

    def fit_fr_obs(counts, init_fx):
        c_j = jnp.asarray(counts, dtype=jnp.float64)
        x0 = np.concatenate([init_fx, np.array([-2.0, -2.0, -2.0, -2.0])])
        r = minimize(lambda x: tuple(np.asarray(v, float) for v in vg_fr_inst(jnp.asarray(x), c_j)),
                     x0, jac=True, method="L-BFGS-B", options={"maxiter": 180, "ftol": 1e-12})
        r_, e_, m_, w_ = decode_fr(jnp.asarray(r.x[:13]))
        return np.asarray(r_) / 60.0, np.asarray(e_), np.asarray(m_), np.asarray(w_)

    def fit_fr_binary(counts, init_rx):
        c_j = jnp.asarray(counts, dtype=jnp.float64)
        x0 = np.concatenate([init_rx, np.array([-0.28, 0.25, -0.4, -0.4])])
        r = minimize(lambda x: tuple(np.asarray(v, float) for v in vg_fr_binary(jnp.asarray(x), c_j)),
                     x0, jac=True, method="L-BFGS-B", options={"maxiter": 180, "ftol": 1e-12})
        r_, e_, m_, w_ = decode_fr(jnp.asarray(r.x))
        return np.asarray(r_) / 60.0, np.asarray(e_), np.asarray(m_), np.asarray(w_)

    def fit_live_sym(counts_3):
        c_j = jnp.asarray(counts_3, dtype=jnp.float64)
        best = None
        for x0 in (np.array([3.4, 0.4, 0.0]), np.array([2.8, -0.2, 0.2]), np.array([4.0, 0.9, -0.2])):
            r = minimize(lambda x: tuple(np.asarray(v, float) for v in vg_live_sym(jnp.asarray(x), c_j)),
                         x0, jac=True, method="L-BFGS-B", options={"maxiter": 180, "ftol": 1e-12})
            if best is None or r.fun < best.fun:
                best = r
        rr = np.repeat(float(np.exp(best.x[0])) / 60.0, 3)
        c = jnp.repeat(1.0 + (k_stages - 1.0) * jax.nn.sigmoid(best.x[1]), 3)
        ee = np.asarray(_smooth_entries(c, jnp.repeat(best.x[2], 3)))
        return rr, ee

    return fit_ren, fit_fr, fit_fr_obs, fit_fr_binary, fit_live_sym


def phase_means_from_params(rates_per_min: np.ndarray, entries: np.ndarray, mults: np.ndarray, wts: np.ndarray) -> np.ndarray:
    k_s = entries.shape[1]
    rem_steps = np.arange(k_s, 0, -1, dtype=float)
    base_m = (entries @ rem_steps) / rates_per_min
    inv_alpha = float(np.sum(wts / mults))
    return base_m * inv_alpha


def main() -> None:
    print("=== Loading Tanouchi et al. (2017) raw per-cycle length traces ===", flush=True)
    records = load_raw_cycles()
    print(f"Loaded {len(records)} traces, {sum(len(r['cycles']) for r in records)} cycles.", flush=True)

    obs_t17 = np.array([4, 8, 12, 16, 20, 25, 30, 36, 42, 48, 56, 64, 72, 82, 95, 110, 130], dtype=int)
    obs_t9 = np.array([6, 12, 18, 24, 36, 48, 64, 84, 110], dtype=int)
    obs_t5 = np.array([12, 24, 36, 56, 84], dtype=int)
    t_grid = np.linspace(0.0, 160.0, 321)

    fit_ren17, fit_fr17, fit_fro17, fit_frb17, fit_live17 = make_fast_fitters(obs_t17)

    # 1. Strict 5-fold field-cluster CV comparing ALL 4 phase-labeling protocols!
    print("\n=== Part 1: 5-fold Cluster CV Across Phase-Labeling Protocols (T=17) ===", flush=True)
    protocols = ("instant_tertiles", "causal_doubling_inst", "causal_doubling_mono", "retro_cumprog")
    part1 = {}
    for temp in TEMPS:
        rt = [r for r in records if r["temp"] == temp]
        clusters = sorted({r["cluster"] for r in rt})
        folds = [clusters[i::5] for i in range(5)]
        part1[str(temp)] = {}

        # Also evaluate direct nonparametric survival comparator + binary-only Frailty-DRN
        np_pchip_rows, np_lin_rows, bin_drn_rows = [], [], []
        proto_rows = {p: [] for p in protocols}
        proto_obs_rows = []  # instant_tertiles with soft emission confusion matrix
        live_rows = {p: [] for p in ("instant_tertiles", "causal_doubling_mono", "retro_cumprog")}
        subphase_errs = {p: [] for p in ("causal_doubling_mono", "retro_cumprog")}
        fold_tertiles = []

        for f_idx in range(5):
            te_c = set(folds[f_idx])
            tr_c = set(clusters) - te_c
            assert len(tr_c & te_c) == 0, "Train/test cluster leakage!"
            tr_recs = [r for r in rt if r["cluster"] in tr_c]
            te_recs = [r for r in rt if r["cluster"] in te_c]

            # Compute instantaneous log(L) tertiles strictly inside training fold!
            tr_log_l = np.concatenate([np.log(l_s) for r in tr_recs for _, _, l_s in r["cycles"]])
            q1, q2 = float(np.percentile(tr_log_l, 100.0 / 3.0)), float(np.percentile(tr_log_l, 200.0 / 3.0))
            fold_tertiles.append([round(float(np.exp(q1)), 3), round(float(np.exp(q2)), 3)])
            te_gen = np.array([dur for r in te_recs for dur, _, _ in r["cycles"]], dtype=float)

            for proto in protocols:
                tr_bc, _, _ = build_protocol_birth_snapshots(
                    tr_recs, obs_t17, proto, log_l_cuts=(q1, q2) if proto == "instant_tertiles" else None
                )
                rr, er, rx = fit_ren17(tr_bc, seed=f_idx)
                rf, ef, mf, wf, fx = fit_fr17(tr_bc, rx, seed=f_idx)
                pdf_f, surv_f, haz_f, m_f, s_f = eval_3phase_absorbing_law(t_grid, rf, ef, mf, wf)
                dm_f = distribution_metrics(te_gen, t_grid, pdf_f, surv_f, haz_f)
                proto_rows[proto].append({"pred_mean": m_f, "pred_shape": s_f, **dm_f})

                if proto == "instant_tertiles":
                    rfo, efo, mfo, wfo = fit_fro17(tr_bc, fx)
                    po, so, ho, mo, sko = eval_3phase_absorbing_law(t_grid, rfo, efo, mfo, wfo)
                    proto_obs_rows.append({"pred_mean": mo, "pred_shape": sko, **distribution_metrics(te_gen, t_grid, po, so, ho)})

                    # Binary-only & nonparametric comparators depend ONLY on p_3 (identical across all protocols!)
                    p_np, s_np, h_np, m_np, k_np = eval_nonparametric_survival(obs_t17, tr_bc, t_grid, method="pava_pchip")
                    np_pchip_rows.append({"pred_mean": m_np, "pred_shape": k_np, **distribution_metrics(te_gen, t_grid, p_np, s_np, h_np)})
                    p_nl, s_nl, h_nl, m_nl, k_nl = eval_nonparametric_survival(obs_t17, tr_bc, t_grid, method="pava_linear")
                    np_lin_rows.append({"pred_mean": m_nl, "pred_shape": k_nl, **distribution_metrics(te_gen, t_grid, p_nl, s_nl, h_nl)})
                    rb, eb, mb, wb = fit_frb17(tr_bc, rx)
                    pb, sb, hb, m_b, k_b = eval_3phase_absorbing_law(t_grid, rb, eb, mb, wb)
                    bin_drn_rows.append({"pred_mean": m_b, "pred_shape": k_b, **distribution_metrics(te_gen, t_grid, pb, sb, hb)})

                if proto in live_rows:
                    rl, el = fit_live17(tr_bc[:, :3])
                    pl, sl, hl, ml, kl = eval_3phase_absorbing_law(t_grid, rl, el)
                    live_rows[proto].append({"pred_mean": ml, "pred_shape": kl, **distribution_metrics(te_gen, t_grid, pl, sl, hl)})

                if proto in subphase_errs:
                    _, _, te_pdurs = build_protocol_birth_snapshots(tr_recs if False else te_recs, obs_t17, proto)
                    emp_pm = te_pdurs.mean(axis=0)
                    pred_pm = phase_means_from_params(rf, ef, mf, wf)
                    subphase_errs[proto].append(
                        {
                            "emp_phase_means": emp_pm.tolist(),
                            "pred_phase_means": pred_pm.tolist(),
                            "mae_min": float(np.mean(np.abs(pred_pm - emp_pm))),
                            "rel_err": float(np.mean(np.abs(pred_pm - emp_pm) / np.maximum(emp_pm, 1e-6))),
                        }
                    )

        def agg(rows):
            keys = ("pred_mean", "pred_shape", "emp_mean", "emp_shape", "ks", "w1_min", "pdf_l1", "haz_rel_rmse", "cell_nll_nats")
            return {k: ci95([r[k] for r in rows]) for k in keys}

        part1[str(temp)] = {
            "train_fold_length_tertiles_um": fold_tertiles,
            "protocols_frailty_drn": {p: agg(proto_rows[p]) for p in protocols},
            "instant_tertiles_with_obs_model": agg(proto_obs_rows),
            "binary_p3_only_frailty_drn": agg(bin_drn_rows),
            "nonparam_pava_pchip": agg(np_pchip_rows),
            "nonparam_pava_linear": agg(np_lin_rows),
            "live_cell_only_no_p3_sym_drn": {p: agg(live_rows[p]) for p in live_rows},
            "subphase_mean_recovery": {
                p: {
                    "mae_min_mean": float(np.mean([x["mae_min"] for x in subphase_errs[p]])),
                    "rel_err_mean": float(np.mean([x["rel_err"] for x in subphase_errs[p]])),
                    "emp_means_avg": np.mean([x["emp_phase_means"] for x in subphase_errs[p]], axis=0).round(2).tolist(),
                    "pred_means_avg": np.mean([x["pred_phase_means"] for x in subphase_errs[p]], axis=0).round(2).tolist(),
                }
                for p in subphase_errs
            },
        }
        print(f"\n  --- Temperature {temp} C (fold length tertiles um: {fold_tertiles[0]}) ---", flush=True)
        for lbl, d in [
            ("instant_tertiles (strict snap)", part1[str(temp)]["protocols_frailty_drn"]["instant_tertiles"]),
            ("instant_tertiles + obs matrix", part1[str(temp)]["instant_tertiles_with_obs_model"]),
            ("causal_doubling_inst (no Ldiv)", part1[str(temp)]["protocols_frailty_drn"]["causal_doubling_inst"]),
            ("causal_doubling_mono (no Ldiv)", part1[str(temp)]["protocols_frailty_drn"]["causal_doubling_mono"]),
            ("retro_cumprog (uses L_div)", part1[str(temp)]["protocols_frailty_drn"]["retro_cumprog"]),
            ("binary p3-only Frailty-DRN", part1[str(temp)]["binary_p3_only_frailty_drn"]),
            ("nonparam PAVA+PCHIP (p3 only)", part1[str(temp)]["nonparam_pava_pchip"]),
            ("live-only NO p3 (causal_mono)", part1[str(temp)]["live_cell_only_no_p3_sym_drn"]["causal_doubling_mono"]),
            ("live-only NO p3 (retro_cum)", part1[str(temp)]["live_cell_only_no_p3_sym_drn"]["retro_cumprog"]),
        ]:
            print(
                f"    {lbl:32s}: m={d['pred_mean']['mean']:5.2f} k={d['pred_shape']['mean']:5.2f} | "
                f"KS={d['ks']['mean']:.4f} W1={d['w1_min']['mean']:4.2f}m | "
                f"haz={d['haz_rel_rmse']['mean']:.2f} NLL={d['cell_nll_nats']['mean']:.3f}",
                flush=True,
            )
        for p in ("causal_doubling_mono", "retro_cumprog"):
            sp_r = part1[str(temp)]["subphase_mean_recovery"][p]
            print(f"    Sub-phase [{p:20s}]: emp={sp_r['emp_means_avg']} vs pred={sp_r['pred_means_avg']} (MAE={sp_r['mae_min_mean']:.2f}m)", flush=True)

    # 2. Sparse & Finite-Budget Head-to-Head: Frailty-DRN (strictly causal) vs Nonparametric PAVA+PCHIP!
    print("\n=== Part 2: Sparse / Finite-Sample DRN (instant_tertiles & causal_mono) vs Nonparametric PAVA+PCHIP ===", flush=True)
    part2 = {}
    rng = np.random.default_rng(2026)
    for gname, g_obs in [("T5", obs_t5), ("T9", obs_t9), ("T17", obs_t17)]:
        f_r, f_f, f_fo, _, _ = make_fast_fitters(g_obs)
        part2[gname] = {}
        for n_bud in (250, 1000, 4000):
            rows_drn_inst, rows_drn_caus, rows_np = [], [], []
            for temp in TEMPS:
                rt = [r for r in records if r["temp"] == temp]
                clusters = sorted({r["cluster"] for r in rt})
                te_c = set(clusters[::5])
                tr_recs = [r for r in rt if r["cluster"] not in te_c]
                te_recs = [r for r in rt if r["cluster"] in te_c]
                tr_ll = np.concatenate([np.log(l_s) for r in tr_recs for _, _, l_s in r["cycles"]])
                q1, q2 = float(np.percentile(tr_ll, 100.0 / 3.0)), float(np.percentile(tr_ll, 200.0 / 3.0))
                te_gen = np.array([dur for r in te_recs for dur, _, _ in r["cycles"]], dtype=float)
                for rep in range(5):
                    bc_i, _, _ = build_protocol_birth_snapshots(tr_recs, g_obs, "instant_tertiles", log_l_cuts=(q1, q2), subsample_n=n_bud, rng=rng)
                    bc_c, _, _ = build_protocol_birth_snapshots(tr_recs, g_obs, "causal_doubling_mono", subsample_n=n_bud, rng=rng)
                    # Evaluate PAVA+PCHIP on the exact same bc_i counts!
                    pn, sn, hn, mn, kn = eval_nonparametric_survival(g_obs, bc_i, t_grid, method="pava_pchip")
                    rows_np.append(distribution_metrics(te_gen, t_grid, pn, sn, hn))

                    _, _, rxi = f_r(bc_i, seed=rep)
                    rfi, efi, mfi, wfi, fxi = f_f(bc_i, rxi, seed=rep)
                    rfo, efo, mfo, wfo = f_fo(bc_i, fxi)
                    pi_, si_, hi_, _, _ = eval_3phase_absorbing_law(t_grid, rfo, efo, mfo, wfo)
                    rows_drn_inst.append(distribution_metrics(te_gen, t_grid, pi_, si_, hi_))

                    _, _, rxc = f_r(bc_c, seed=rep)
                    rfc, efc, mfc, wfc, _ = f_f(bc_c, rxc, seed=rep)
                    pc_, sc_, hc_, _, _ = eval_3phase_absorbing_law(t_grid, rfc, efc, mfc, wfc)
                    rows_drn_caus.append(distribution_metrics(te_gen, t_grid, pc_, sc_, hc_))

            part2[gname][str(n_bud)] = {
                "frailty_drn_instant_obs": {k: ci95([r[k] for r in rows_drn_inst]) for k in ("ks", "w1_min", "pdf_l1", "haz_rel_rmse", "cell_nll_nats")},
                "frailty_drn_causal_mono": {k: ci95([r[k] for r in rows_drn_caus]) for k in ("ks", "w1_min", "pdf_l1", "haz_rel_rmse", "cell_nll_nats")},
                "nonparam_pava_pchip": {k: ci95([r[k] for r in rows_np]) for k in ("ks", "w1_min", "pdf_l1", "haz_rel_rmse", "cell_nll_nats")},
            }
            di = part2[gname][str(n_bud)]["frailty_drn_instant_obs"]
            dc = part2[gname][str(n_bud)]["frailty_drn_causal_mono"]
            dn = part2[gname][str(n_bud)]["nonparam_pava_pchip"]
            print(
                f"  {gname:3s} N={n_bud:4d} | KS: DRN-inst={di['ks']['median']:.4f}, DRN-caus={dc['ks']['median']:.4f} vs NP={dn['ks']['median']:.4f} | "
                f"haz: {di['haz_rel_rmse']['median']:.2f}/{dc['haz_rel_rmse']['median']:.2f} vs NP={dn['haz_rel_rmse']['median']:.2f} | "
                f"NLL: {di['cell_nll_nats']['median']:.3f}/{dc['cell_nll_nats']['median']:.3f} vs NP={dn['cell_nll_nats']['median']:.3f}",
                flush=True,
            )

    payload = {
        "dataset": "Tanouchi et al. (2017) E. coli (DOI 10.6084/m9.figshare.c.3493548)",
        "leakage_audit": {
            "instant_tertiles_uses_future_L_div": False,
            "instant_tertiles_uses_L_birth": False,
            "instant_tertiles_uses_past_trajectory": False,
            "instant_tertiles_thresholds_fit_in_train_fold_only": True,
            "causal_doubling_inst_uses_future_L_div": False,
            "causal_doubling_inst_uses_L_birth": True,
            "causal_doubling_mono_uses_future_L_div": False,
            "causal_doubling_mono_uses_past_trajectory_up_to_t": True,
            "retro_cumprog_uses_future_L_div": True,
            "absorbed_divided_indicator_p3_uses_future_info": False,
            "train_test_cluster_overlap_verified_zero": True,
        },
        "part1_5fold_protocol_comparison_T17": part1,
        "part2_sparse_finite_vs_nonparametric": part2,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
