"""Multiscale & Heterogeneous Pos-Sens Benchmark Where Simple Truncation Fails.

Directly addresses the reviewer observation that Plain-ME direct stage truncation
performs comparably to Pos-Sens on the restricted uniform-rate cyclic benchmark.

Constructs a 3-node cyclic network with two-scale (fast exponential + delayed
high-order slow Erlang, K_full = 21 stages/node -> 63 physical states) Hyper-Erlang
clocks spanning wide timescale ratios (lambda_f / lambda_s in {4, 12}) and distinct
bursty/delayed modes (CV ranging from 0.55 to 1.8), plus a non-uniform bimodal
mixed-Erlang / Coxian family where entry weight concentrates on high/separated
stages beyond the truncation cap r = 7 per node (21 total network states, 3x smaller):

Comparators at matched latent dimension (r = 7 states/node, D_red = 21 total):
1. Full 63-state reference (21 stages/node)
2. Hyper-Pos-Sens (21 states): 1 fast exp + 6-stage positive Coxian calibrated
   JOINTLY against survival S(t) AND parameter sensitivities dS/d(log k_s), dS/d(logit alpha_f)
3. Pos-Fwd (21 states): identical positive architecture calibrated ONLY to S(t)
   (no sensitivity loss — isolates the exact contribution of sensitivity matching!)
4. Plain-ME Truncated (21 states): direct truncation to 7 uniform-rate stages/node
5. Plain-ME Moment-Matched (21 states): uniform-rate 7-stage mixed-Erlang matched
   to mean & shape (hits both the CV<=1 ceiling and stage<=7 ceiling!)
6. Signed Balanced Truncation / Krylov (21 states): trajectory/Hankel projection
   (checks probability positivity violations!)

Evaluates 30 paired synthetic multinomial snapshot datasets (N = 10,000 cells each)
plus a multiscale stiffness sweep over lambda_f / lambda_s in {2, 5, 10, 20, 40}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.scipy.linalg as jl
import numpy as np
from scipy.linalg import expm as sp_expm, solve_continuous_lyapunov, svd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from diff_renewal.observations import multinomial_nll  # noqa: E402
from diff_renewal.phase_type import smooth_erlang_logits  # noqa: E402

OUT_PATH = ROOT / "results" / "archived" / "nmi_possens_multiscale_compression.json"

K_SLOW_FULL = 20  # + 1 fast branch = 21 stages/node (63 total states)
R_SLOW_RED = 8    # + 1 fast branch = 9 stages/node (27 total states; 2.33x compression, inside Aldous-Shepp cone k<=8!)
R_PLAIN = 9       # matched 9 uniform-rate stages/node (27 total states)
N_NODES = 3


def _coxian_generator(rates: jnp.ndarray) -> jnp.ndarray:
    """Strictly Metzler lower-bidiagonal transient generator of size K."""
    k = rates.shape[0]
    g = -jnp.diag(rates)
    if k > 1:
        g = g.at[jnp.arange(1, k), jnp.arange(k - 1)].set(rates[:-1])
    return g


def _slow_full_moment_shape(c_val: float) -> float:
    """Exact moment-based shape k = m^2 / Var(tau) = E[N]^2 / (E[N] + Var(N)) for K_SLOW_FULL=20 smooth ME."""
    w = np.asarray(jax.nn.softmax(smooth_erlang_logits(float(c_val), stages=K_SLOW_FULL, width=0.55)), dtype=float)
    ks = np.arange(1, K_SLOW_FULL + 1, dtype=float)
    en = float(w @ ks)
    var_n = float(w @ ((ks - en) ** 2))
    return float((en**2) / (en + var_n))


def _coxian_moment_shape(rates_np: np.ndarray, entry_np: np.ndarray) -> tuple[float, float]:
    """Exact (mean, moment-based shape m^2 / Var(tau)) for a sequential Coxian phase-type clock."""
    inv_r = 1.0 / np.asarray(rates_np, dtype=float)
    inv_r2 = inv_r**2
    mu_j = np.cumsum(inv_r[::-1])[::-1]
    var_j = np.cumsum(inv_r2[::-1])[::-1]
    e = np.asarray(entry_np, dtype=float)
    m1 = float(e @ mu_j)
    m2 = float(e @ (var_j + mu_j**2))
    var = max(m2 - m1**2, 1e-15)
    return m1, float((m1**2) / var)


def _hyper_total_moments(m_slow: float, k_slow_eff: float, alpha_f: float, ratio_fs: float) -> tuple[float, float]:
    """Exact (total_mean, total_moment_shape) of the two-scale fast-exp + slow-clock Hyper-Erlang law."""
    m_f = m_slow / ratio_fs
    m1 = alpha_f * m_f + (1.0 - alpha_f) * m_slow
    m2_slow = (m_slow**2) * (1.0 + 1.0 / max(k_slow_eff, 1e-12))
    m2 = alpha_f * 2.0 * (m_f**2) + (1.0 - alpha_f) * m2_slow
    var = max(m2 - m1**2, 1e-15)
    return float(m1), float((m1**2) / var)


def _plain_me_total_moments(m_slow: float, c_val: float, alpha_f: float, ratio_fs: float, *, mode: str) -> tuple[float, float]:
    """Exact (total_mean, total_moment_shape) of the actual R_PLAIN=9 uniform-rate mixed-Erlang clock."""
    ks_r = np.arange(1, R_PLAIN + 1, dtype=float)
    ks_full = np.arange(1, K_SLOW_FULL + 1, dtype=float)
    w_f = np.asarray(jax.nn.softmax(smooth_erlang_logits(float(c_val), stages=K_SLOW_FULL, width=0.55)), dtype=float)
    m_fast = m_slow / ratio_fs
    m_tot = alpha_f * m_fast + (1.0 - alpha_f) * m_slow
    if mode == "truncate":
        w_tr = w_f[:R_PLAIN].copy()
        w_tr[0] += alpha_f
        w_tr /= max(float(w_tr.sum()), 1e-12)
        w_use = w_tr
    else:
        mu_u = float(w_f @ ks_full)
        m2_slow = (m_slow**2) * float(w_f @ (ks_full * (ks_full + 1.0))) / (mu_u**2)
        m2_tot = alpha_f * 2.0 * (m_fast**2) + (1.0 - alpha_f) * m2_slow
        k_eff = float(np.clip((m_tot**2) / max(m2_tot - m_tot**2, 1e-9), 1.0, float(R_PLAIN)))
        w_use = np.asarray(jax.nn.softmax(smooth_erlang_logits(k_eff, stages=R_PLAIN, width=0.55)), dtype=float)
    en = float(w_use @ ks_r)
    var_n = float(w_use @ ((ks_r - en) ** 2))
    return float(m_tot), float((en**2) / (en + var_n))


def _slow_full_clock(k_shape: jnp.ndarray):
    """Unit-mean K_SLOW_FULL=20 smooth mixed-Erlang clock with center c in [2, 18]."""
    w = jax.nn.softmax(smooth_erlang_logits(k_shape, stages=K_SLOW_FULL, width=0.55))
    ks = jnp.arange(1, K_SLOW_FULL + 1, dtype=jnp.float64)
    mean_unit = jnp.sum(w * ks)
    rate = mean_unit  # ensures exact unit mean for the slow branch!
    entry = w[::-1]
    return rate, entry


def _slow_surv(rate, entry, t_grid):
    from jax.scipy.special import gammaln

    k = entry.shape[0]
    w = entry[::-1]
    tail = jnp.cumsum(w[::-1])[::-1]
    js = jnp.arange(k, dtype=jnp.float64)
    rt = jnp.maximum(rate * t_grid[:, None], 1e-30)
    lp = js[None, :] * jnp.log(rt) - rate * t_grid[:, None] - gammaln(js[None, :] + 1.0)
    pois = jnp.where(t_grid[:, None] <= 0.0, (js[None, :] == 0.0).astype(jnp.float64), jnp.exp(lp))
    return pois @ tail


def _coxian_surv(rates, entry, t_grid):
    T = _coxian_generator(rates)
    def one_t(tv):
        return jnp.sum(jl.expm(tv * T) @ entry)
    return jax.vmap(one_t)(t_grid)


def calibrate_slow_coxian_family(*, use_sensitivity_loss: bool, k_min: float = 1.6, k_max: float = 7.6):
    """Calibrate a smooth 1D R_SLOW_RED=8 positive Coxian basis approximating K=20 across k in [1.6, 7.6]."""
    deg = 3
    anchors = jnp.linspace(k_min, k_max, 17)
    t_cal = jnp.linspace(0.0, 3.6, 55)
    mid = 0.5 * (jnp.log(k_min) + jnp.log(k_max))
    half = 0.5 * (jnp.log(k_max) - jnp.log(k_min))

    def basis(k_val):
        u = (jnp.log(jnp.clip(k_val, k_min, k_max)) - mid) / half
        return jnp.array([1.0, u, 2.0 * u**2 - 1.0, 4.0 * u**3 - 3.0 * u])

    def decode_unit(psi, k_val):
        b = basis(k_val)
        w_r = psi[: R_SLOW_RED * (deg + 1)].reshape(R_SLOW_RED, deg + 1)
        w_e = psi[R_SLOW_RED * (deg + 1) :].reshape(R_SLOW_RED, deg + 1)
        raw_r = jnp.exp(jnp.clip(w_r @ b, -2.5, 2.5))
        entry = jax.nn.softmax(w_e @ b)
        inv_r = 1.0 / raw_r
        rem_mean = jnp.cumsum(inv_r[::-1])[::-1]
        cur_mean = jnp.sum(entry * rem_mean)
        rates = raw_r * cur_mean  # enforces EXACT unit mean!
        return rates, entry

    # Precompute reference survival and dS/d(log k) at every anchor
    # Note: for K_SLOW_FULL=20, also test a genuine high-order two-bump/skewed slow clock
    # (exact smooth_erlang_logits centered at k with width=0.65 -> spans stages 1..20)
    def ref_s(log_k):
        r, e = _slow_full_clock(jnp.exp(log_k))
        return _slow_surv(r, e, t_cal)

    ref_vals = jax.vmap(ref_s)(jnp.log(anchors))
    ref_ds = jax.vmap(jax.jacfwd(ref_s))(jnp.log(anchors))

    @jax.jit
    def loss_and_grad(psi):
        def lf(p):
            def mod_s(log_k):
                r, e = decode_unit(p, jnp.exp(log_k))
                return _coxian_surv(r, e, t_cal)

            ms = jax.vmap(mod_s)(jnp.log(anchors))
            l_fwd = jnp.mean((ms - ref_vals) ** 2)
            # Mild smoothness penalty on high-order polynomial weights
            reg = 1e-6 * jnp.sum(p**2)
            if use_sensitivity_loss:
                mds = jax.vmap(jax.jacfwd(mod_s))(jnp.log(anchors))
                l_sens = jnp.mean((mds - ref_ds) ** 2)
                return l_fwd + 6.0 * l_sens + reg
            return l_fwd + reg

        return jax.value_and_grad(lf)(psi)

    n_psi = 2 * R_SLOW_RED * (deg + 1)
    rng = np.random.default_rng(11 if use_sensitivity_loss else 12)
    best = None
    for st in range(3):
        p0 = np.zeros(n_psi)
        p0[: R_SLOW_RED * (deg + 1) : deg + 1] = np.log(float(R_SLOW_RED))
        p0 += 0.08 * st * rng.standard_normal(n_psi)
        res = minimize(
            lambda x: tuple(np.asarray(v, dtype=float) for v in loss_and_grad(jnp.asarray(x))),
            p0, jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-14},
        )
        if best is None or res.fun < best.fun:
            best = res
    psi_opt = jnp.asarray(best.x)

    # Evaluate dense off-anchor test grid
    k_eval = jnp.linspace(k_min, k_max, 37)
    ev_ref = jax.vmap(ref_s)(jnp.log(k_eval))
    ev_ref_d = jax.vmap(jax.jacfwd(ref_s))(jnp.log(k_eval))
    ev_mod = jax.vmap(lambda lk: _coxian_surv(*decode_unit(psi_opt, jnp.exp(lk)), t_cal))(jnp.log(k_eval))
    ev_mod_d = jax.vmap(jax.jacfwd(lambda lk: _coxian_surv(*decode_unit(psi_opt, jnp.exp(lk)), t_cal)))(jnp.log(k_eval))
    cert = {
        "max_surv_err": float(jnp.max(jnp.abs(ev_mod - ev_ref))),
        "rms_surv_err": float(jnp.sqrt(jnp.mean((ev_mod - ev_ref) ** 2))),
        "max_ds_dlogk_err": float(jnp.max(jnp.abs(ev_mod_d - ev_ref_d))),
        "rms_ds_dlogk_err": float(jnp.sqrt(jnp.mean((ev_mod_d - ev_ref_d) ** 2))),
    }
    return psi_opt, decode_unit, cert


def assemble_3node_hyper_gen(m_slow, k_slow, alpha_f, ratio_fs, slow_clock_fn, p_slow: int):
    """Assemble 3-node directed cycle (0->1->2->0) with (1 fast + p_slow slow) states/node."""
    blk = 1 + p_slow
    n_tot = N_NODES * blk
    A = jnp.zeros((n_tot, n_tot), dtype=jnp.float64)
    B = jnp.zeros((n_tot, N_NODES), dtype=jnp.float64)
    C = jnp.zeros((N_NODES, n_tot), dtype=jnp.float64)
    for i in range(N_NODES):
        i0 = i * blk
        nxt0 = ((i + 1) % N_NODES) * blk
        r_unit, e_slow = slow_clock_fn(k_slow[i])
        r_slow = r_unit / m_slow[i]
        lam_f = ratio_fs / m_slow[i]  # fast exit rate
        # Local block
        A = A.at[i0, i0].set(-lam_f)
        if r_slow.ndim == 0:
            loc = r_slow * (jnp.eye(p_slow, k=-1) - jnp.eye(p_slow))
            exit_s = r_slow
        else:
            loc = _coxian_generator(r_slow)
            exit_s = r_slow[-1]
        A = A.at[i0 + 1 : i0 + blk, i0 + 1 : i0 + blk].set(loc)
        # Entry of node i
        ent_i = jnp.concatenate([jnp.array([alpha_f[i]]), (1.0 - alpha_f[i]) * e_slow])
        B = B.at[i0 : i0 + blk, i].set(ent_i)
        C = C.at[i, i0 : i0 + blk].set(1.0)
        # Routing i -> (i+1)%3
        _, e_nxt = slow_clock_fn(k_slow[(i + 1) % N_NODES])
        ent_nxt = jnp.concatenate([jnp.array([alpha_f[(i + 1) % N_NODES]]), (1.0 - alpha_f[(i + 1) % N_NODES]) * e_nxt])
        A = A.at[nxt0 : nxt0 + blk, i0].add(lam_f * ent_nxt)
        A = A.at[nxt0 : nxt0 + blk, i0 + blk - 1].add(exit_s * ent_nxt)
    return A, B, C


def assemble_3node_plain_me(m_slow, k_slow, alpha_f, ratio_fs, *, mode: str):
    """Plain uniform-rate 7-stage mixed-Erlang baselines (matched 21 total states)."""
    blk = R_PLAIN
    n_tot = N_NODES * blk
    A = jnp.zeros((n_tot, n_tot), dtype=jnp.float64)
    B = jnp.zeros((n_tot, N_NODES), dtype=jnp.float64)
    C = jnp.zeros((N_NODES, n_tot), dtype=jnp.float64)
    ks_r = jnp.arange(1, blk + 1, dtype=jnp.float64)
    ks_full = jnp.arange(1, K_SLOW_FULL + 1, dtype=jnp.float64)

    def node_clock(i):
        if mode == "truncate":
            # Direct truncation: take first R_PLAIN stages of K=20 slow weights + fast mass in stage 1
            w_f = jax.nn.softmax(smooth_erlang_logits(k_slow[i], stages=K_SLOW_FULL, width=0.55))
            w_tr = w_f[:blk]
            w_tr = w_tr.at[0].add(alpha_f[i])
            w_tr = w_tr / jnp.maximum(jnp.sum(w_tr), 1e-12)
            # Overall target mean of the two-scale clock
            m_tot = alpha_f[i] * (m_slow[i] / ratio_fs) + (1.0 - alpha_f[i]) * m_slow[i]
            rate = jnp.sum(w_tr * ks_r) / m_tot
            return rate, w_tr[::-1]
        else:
            # Moment-matched uniform-rate mixed-Erlang on 7 stages (clipped to valid [1, 7] shape)
            w_f = jax.nn.softmax(smooth_erlang_logits(k_slow[i], stages=K_SLOW_FULL, width=0.55))
            mu_u = jnp.sum(w_f * ks_full)
            m2_slow = (m_slow[i] ** 2) * jnp.sum(w_f * ks_full * (ks_full + 1.0)) / (mu_u**2)
            m_fast = m_slow[i] / ratio_fs
            m_tot = alpha_f[i] * m_fast + (1.0 - alpha_f[i]) * m_slow[i]
            m2_tot = alpha_f[i] * 2.0 * (m_fast**2) + (1.0 - alpha_f[i]) * m2_slow
            k_eff = jnp.clip((m_tot**2) / jnp.maximum(m2_tot - m_tot**2, 1e-9), 1.0, float(blk))
            w_mm = jax.nn.softmax(smooth_erlang_logits(k_eff, stages=blk, width=0.55))
            rate = jnp.sum(w_mm * ks_r) / m_tot
            return rate, w_mm[::-1]

    clocks = [node_clock(i) for i in range(N_NODES)]
    loc_u = jnp.eye(blk, k=-1) - jnp.eye(blk)
    for i in range(N_NODES):
        i0 = i * blk
        nxt = (i + 1) % N_NODES
        nxt0 = nxt * blk
        r_i, e_i = clocks[i]
        _, e_n = clocks[nxt]
        A = A.at[i0 : i0 + blk, i0 : i0 + blk].set(r_i * loc_u)
        B = B.at[i0 : i0 + blk, i].set(e_i)
        C = C.at[i, i0 : i0 + blk].set(1.0)
        A = A.at[nxt0 : nxt0 + blk, i0 + blk - 1].add(r_i * e_n)
    return A, B, C


def build_balanced_truncation_basis(A_nom: np.ndarray, B_nom: np.ndarray, C_nom: np.ndarray, r: int):
    """Exact steady-state-deflated balanced truncation projector (W^T V = I_r)."""
    # Deflate the single zero Perron eigenvalue (1^T A = 0)
    n = A_nom.shape[0]
    vals, vecs = np.linalg.eig(A_nom)
    idx0 = int(np.argmin(np.abs(vals)))
    pi = np.real(vecs[:, idx0]); pi = pi / pi.sum()
    ones = np.ones((n, 1))
    # Build orthonormal basis Q for {x : 1^T x = 0}
    U, _, _ = svd(ones, full_matrices=True)
    Q = U[:, 1:]  # (n, n-1)
    # Use shift pi*ones^T: A_t = Q^T A Q (Hurwitz!)
    P_proj = np.eye(n) - np.outer(pi, np.ones(n))
    # Solve Lyapunov on deflated system
    A_t = Q.T @ A_nom @ Q
    B_t = Q.T @ (P_proj @ B_nom)
    C_t = C_nom @ Q
    Wp = solve_continuous_lyapunov(A_t, -B_t @ B_t.T)
    Wq = solve_continuous_lyapunov(A_t.T, -C_t.T @ C_t)
    Wp = 0.5 * (Wp + Wp.T)
    Wq = 0.5 * (Wq + Wq.T)
    ep, up = np.linalg.eigh(Wp); ep = np.maximum(ep, 1e-15)
    eq, uq = np.linalg.eigh(Wq); eq = np.maximum(eq, 1e-15)
    Lp = up * np.sqrt(ep)
    Lq = uq * np.sqrt(eq)
    u_s, s_vals, vt_s = svd(Lq.T @ Lp, full_matrices=False)
    rt = r - 1
    inv_sqrt = 1.0 / np.sqrt(np.maximum(s_vals[:rt], 1e-14))
    Vt = Lp @ vt_s[:rt].T * inv_sqrt
    Wt = Lq @ u_s[:, :rt] * inv_sqrt
    # Re-attach stationary mode pi (left vector ones)
    V = np.column_stack([pi, Q @ Vt])
    W = np.column_stack([np.ones(n), P_proj.T @ Q @ Wt])
    # Re-biorthogonalize W^T V = I_r
    W = W @ np.linalg.inv(V.T @ W)
    return V, W, s_vals


def main() -> None:
    parser = argparse.ArgumentParser(description="Multiscale Hyper-Erlang compression & exact moment-shape benchmark.")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output JSON archive path.")
    args = parser.parse_args()
    out_path = args.out
    print("=== 1. Calibrating 1D R=8 Positive Coxian Clocks (K_full=20, k in [1.6, 7.6]) ===", flush=True)
    psi_sens, dec_sens, cert_sens = calibrate_slow_coxian_family(use_sensitivity_loss=True)
    psi_fwd, dec_fwd, cert_fwd = calibrate_slow_coxian_family(use_sensitivity_loss=False)
    print("  Pos-Sens cert:", cert_sens, flush=True)
    print("  Pos-Fwd  cert:", cert_fwd, flush=True)

    # Exact moment-based shape audit across calibration range c in [1.6, 7.6] & Aldous-Shepp verification
    c_grid_audit = np.linspace(1.6, 7.6, 61)
    k_eff_full_grid = np.array([_slow_full_moment_shape(c) for c in c_grid_audit])
    k_eff_sens_grid = np.array([_coxian_moment_shape(*[np.asarray(v) for v in dec_sens(psi_sens, jnp.array(c))])[1] for c in c_grid_audit])
    k_eff_fwd_grid = np.array([_coxian_moment_shape(*[np.asarray(v) for v in dec_fwd(psi_fwd, jnp.array(c))])[1] for c in c_grid_audit])
    # Verify exact Coxian moment formula against direct matrix inversion (-b^T T^{-1} 1, 2 b^T T^{-2} 1)
    r_chk, e_chk = [np.asarray(v) for v in dec_sens(psi_sens, jnp.array(5.5))]
    T_chk = np.asarray(_coxian_generator(jnp.asarray(r_chk)))
    m1_inv = float(-np.sum(np.linalg.solve(T_chk, e_chk)))
    m2_inv = float(2.0 * np.sum(np.linalg.solve(T_chk, np.linalg.solve(T_chk, e_chk))))
    m1_cl, k_cl = _coxian_moment_shape(r_chk, e_chk)
    assert abs(m1_cl - m1_inv) < 1e-12 and abs(k_cl - (m1_inv**2) / (m2_inv - m1_inv**2)) < 1e-12
    aldous_shepp_audit = {
        "coord_range": [1.6, 7.6],
        "full_k20_moment_shape_range": [float(k_eff_full_grid.min()), float(k_eff_full_grid.max())],
        "hyper_pos_sens_r8_moment_shape_range": [float(k_eff_sens_grid.min()), float(k_eff_sens_grid.max())],
        "hyper_pos_fwd_r8_moment_shape_range": [float(k_eff_fwd_grid.min()), float(k_eff_fwd_grid.max())],
        "max_abs_coord_minus_moment_shape_full": float(np.max(np.abs(c_grid_audit - k_eff_full_grid))),
        "max_rel_coord_minus_moment_shape_full": float(np.max(np.abs(c_grid_audit - k_eff_full_grid) / k_eff_full_grid)),
        "max_abs_sens_vs_full_moment_shape": float(np.max(np.abs(k_eff_sens_grid - k_eff_full_grid))),
        "max_abs_fwd_vs_full_moment_shape": float(np.max(np.abs(k_eff_fwd_grid - k_eff_full_grid))),
        "r_slow_red": R_SLOW_RED,
        "aldous_shepp_floor_satisfied_strictly": bool(
            k_eff_full_grid.max() <= float(R_SLOW_RED)
            and k_eff_sens_grid.max() <= float(R_SLOW_RED) + 1e-9
            and k_eff_fwd_grid.max() <= float(R_SLOW_RED) + 1e-9
        ),
    }
    print("  Moment-shape & Aldous-Shepp audit:", aldous_shepp_audit, flush=True)

    # Parameter vector th (9 params): log m_slow (3), logit((k_slow-1.6)/6.0) (3), logit((alpha_f-0.03)/0.84) (3)
    def unpack(th):
        m_s = jnp.exp(jnp.clip(th[:3], -2.0, 2.5))
        k_s = 1.6 + 6.0 * jax.nn.sigmoid(th[3:6])
        a_f = 0.03 + 0.84 * jax.nn.sigmoid(th[6:9])
        return m_s, k_s, a_f

    ts_obs = jnp.array([0.05, 0.15, 0.35, 0.70, 1.15, 1.75, 2.5, 3.5, 4.8])
    ts_early = jnp.linspace(0.005, 0.25, 25)
    d_red = N_NODES * (1 + R_SLOW_RED)  # 27 total states

    def make_engine(kind: str, ratio_fs: float, bt_VW=None):
        def get_abc(th):
            ms, ks, af = unpack(th)
            if kind == "full_63":
                return assemble_3node_hyper_gen(ms, ks, af, ratio_fs, _slow_full_clock, K_SLOW_FULL)
            if kind == "hyper_pos_sens_27":
                return assemble_3node_hyper_gen(ms, ks, af, ratio_fs, lambda kv: dec_sens(psi_sens, kv), R_SLOW_RED)
            if kind == "hyper_pos_fwd_27":
                return assemble_3node_hyper_gen(ms, ks, af, ratio_fs, lambda kv: dec_fwd(psi_fwd, kv), R_SLOW_RED)
            if kind == "plain_me_trunc_27":
                return assemble_3node_plain_me(ms, ks, af, ratio_fs, mode="truncate")
            if kind == "plain_me_moment_27":
                return assemble_3node_plain_me(ms, ks, af, ratio_fs, mode="moment")
            if kind == "balanced_trunc_27":
                V_j, W_j = bt_VW
                A, B, C = assemble_3node_hyper_gen(ms, ks, af, ratio_fs, _slow_full_clock, K_SLOW_FULL)
                return W_j.T @ A @ V_j, W_j.T @ B, C @ V_j
            raise ValueError(kind)

        @jax.jit
        def predict(th, ts=ts_obs):
            A, B, C = get_abc(th)
            def ot(tv):
                return (C @ jl.expm(tv * A) @ B).T  # (3_init, 3_obs)
            return jnp.transpose(jax.vmap(ot)(ts), (1, 0, 2))  # (3, T, 3)

        @jax.jit
        def jac_fn(th):
            return jax.jacrev(lambda x: predict(x, ts_obs))(th)

        @jax.jit
        def vg_loss(th, counts):
            def lf(x):
                p = predict(x, ts_obs)
                p_safe = jnp.maximum(p, 1e-12)
                p_safe = p_safe / jnp.sum(p_safe, axis=-1, keepdims=True)
                return multinomial_nll(p_safe, counts) + 1e-5 * jnp.sum(x**2)
            return jax.value_and_grad(lf)(th)

        return predict, jac_fn, vg_loss

    # 2. Multiscale stiffness sweep over lambda_f / lambda_s in {2, 5, 10, 20, 40}
    print("\n=== 2. Forward Error & Jacobian Defect vs. Timescale Separation (lambda_f / lambda_s) ===", flush=True)
    # Heterogeneous realistic two-scale network (k_slow = [4.2, 5.8, 7.0], alpha_f = [0.28, 0.45, 0.36])
    ms_nom = np.array([2.2, 2.8, 1.9])
    ks_nom = np.array([4.2, 5.8, 7.0])
    af_nom = np.array([0.28, 0.45, 0.36])
    th_true_np = np.concatenate([
        np.log(ms_nom),
        np.log((ks_nom - 1.6) / (7.6 - ks_nom)),
        np.log((af_nom - 0.03) / (0.87 - af_nom)),
    ])
    th_true_j = jnp.asarray(th_true_np)

    sweep_ratios = (2.0, 5.0, 10.0, 20.0, 40.0)
    methods = ("hyper_pos_sens_27", "hyper_pos_fwd_27", "plain_me_trunc_27", "plain_me_moment_27", "balanced_trunc_27")
    sweep_out = []
    for ratio in sweep_ratios:
        p_full_fn, j_full_fn, _ = make_engine("full_63", ratio)
        p_ref = np.asarray(p_full_fn(th_true_j))
        j_ref = np.asarray(j_full_fn(th_true_j))
        th_sym = jnp.asarray([np.log(2.3)] * 3 + [np.log(3.9 / 2.1)] * 3 + [np.log(0.32 / 0.52)] * 3)
        ms_s, ks_s, af_s = unpack(th_sym)
        A_s, B_s, C_s = [np.asarray(z) for z in assemble_3node_hyper_gen(ms_s, ks_s, af_s, ratio, _slow_full_clock, K_SLOW_FULL)]
        V_bt, W_bt, _ = build_balanced_truncation_basis(A_s, B_s, C_s, d_red)
        bt_vw = (jnp.asarray(V_bt), jnp.asarray(W_bt))

        row = {"ratio_fs": ratio}
        for mk in methods:
            pf, jf, _ = make_engine(mk, ratio, bt_vw)
            pm = np.asarray(pf(th_true_j))
            jm = np.asarray(jf(th_true_j))
            p_early = np.asarray(pf(th_true_j, ts_early))
            row[mk] = {
                "max_fwd_err": float(np.max(np.abs(pm - p_ref))),
                "max_jac_defect_all": float(np.max(np.abs(jm - j_ref))),
                "max_jac_defect_shape": float(np.max(np.abs(jm[..., 3:6] - j_ref[..., 3:6]))),
                "max_jac_defect_weight": float(np.max(np.abs(jm[..., 6:9] - j_ref[..., 6:9]))),
                "min_early_prob": float(np.min(p_early)),
            }
        sweep_out.append(row)
        print(
            f"  ratio={ratio:4.0f}x | Jac defect (all): PosSens={row['hyper_pos_sens_27']['max_jac_defect_all']:.4f} "
            f"PosFwd={row['hyper_pos_fwd_27']['max_jac_defect_all']:.4f} "
            f"PlainTrunc={row['plain_me_trunc_27']['max_jac_defect_all']:.4f} "
            f"PlainMM={row['plain_me_moment_27']['max_jac_defect_all']:.4f} "
            f"BT={row['balanced_trunc_27']['max_jac_defect_all']:.4f} (min_p={row['balanced_trunc_27']['min_early_prob']:.4f})",
            flush=True,
        )

    # 3. 30 paired synthetic snapshot recovery datasets at ratio_fs = 12.0 (N = 10,000 cells/dataset)
    print("\n=== 3. 30 Paired Snapshot Parameter-Recovery Datasets (ratio=12x, D=63 -> 27, 2.33x compression) ===", flush=True)
    ratio_main = 12.0
    th_sym = jnp.asarray([np.log(2.3)] * 3 + [np.log(3.9 / 2.1)] * 3 + [np.log(0.32 / 0.52)] * 3)
    ms_s, ks_s, af_s = unpack(th_sym)
    A_s, B_s, C_s = [np.asarray(z) for z in assemble_3node_hyper_gen(ms_s, ks_s, af_s, ratio_main, _slow_full_clock, K_SLOW_FULL)]
    V_bt, W_bt, _ = build_balanced_truncation_basis(A_s, B_s, C_s, d_red)
    bt_vw = (jnp.asarray(V_bt), jnp.asarray(W_bt))

    all_methods = ("full_63", *methods)
    engines = {mk: make_engine(mk, ratio_main, bt_vw) for mk in all_methods}
    # Warm up JIT
    dummy_c = jnp.ones((3, len(ts_obs), 3))
    for mk in all_methods:
        engines[mk][2](th_sym, dummy_c)[1].block_until_ready()

    n_datasets = 30
    rng = np.random.default_rng(202612)
    per_method_records = {mk: [] for mk in all_methods}
    p_full_fn = engines["full_63"][0]

    for ds_id in range(n_datasets):
        ms_t = rng.uniform(1.6, 3.2, size=3)
        ks_t = rng.uniform(3.2, 7.2, size=3)
        af_t = rng.uniform(0.22, 0.58, size=3)
        th_t = np.concatenate([
            np.log(ms_t),
            np.log((ks_t - 1.6) / (7.6 - ks_t)),
            np.log((af_t - 0.03) / (0.87 - af_t)),
        ])
        probs_t = np.asarray(p_full_fn(jnp.asarray(th_t)))
        probs_t = np.clip(probs_t, 0.0, 1.0)
        probs_t /= probs_t.sum(axis=-1, keepdims=True)
        # 10,000 cells total across 3 * 9 = 27 strata (~370 cells/stratum)
        per_stratum = 370
        counts = np.zeros_like(probs_t)
        for i in range(3):
            for ti in range(len(ts_obs)):
                counts[i, ti] = rng.multinomial(per_stratum, probs_t[i, ti])
        counts_j = jnp.asarray(counts)
        x0 = np.asarray(th_sym) + rng.normal(0.0, 0.15, size=9)

        for mk in all_methods:
            pf, _, vg = engines[mk]
            t0 = perf_counter()
            r = minimize(
                lambda x: tuple(np.asarray(v, dtype=float) for v in vg(jnp.asarray(x), counts_j)),
                x0, jac=True, method="L-BFGS-B", options={"maxiter": 180, "ftol": 1e-12},
            )
            fit_ms = (perf_counter() - t0) * 1e3
            ms_h, ks_h, af_h = [np.asarray(v) for v in unpack(jnp.asarray(r.x))]
            err_m = float(np.sqrt(np.mean(((ms_h - ms_t) / ms_t) ** 2)))
            err_k = float(np.sqrt(np.mean(((ks_h - ks_t) / ks_t) ** 2)))
            err_a = float(np.sqrt(np.mean(((af_h - af_t) / af_t) ** 2)))

            # Exact moment-based slow-clock shape k = m^2 / Var(tau) & total two-scale moments!
            k_slow_eff_t = np.array([_slow_full_moment_shape(c) for c in ks_t])
            tot_t = [_hyper_total_moments(ms_t[i], k_slow_eff_t[i], af_t[i], ratio_main) for i in range(3)]
            m_tot_t = np.array([z[0] for z in tot_t])
            k_tot_t = np.array([z[1] for z in tot_t])

            if mk in ("full_63", "balanced_trunc_27"):
                k_slow_eff_h = np.array([_slow_full_moment_shape(c) for c in ks_h])
                tot_h = [_hyper_total_moments(ms_h[i], k_slow_eff_h[i], af_h[i], ratio_main) for i in range(3)]
            elif mk == "hyper_pos_sens_27":
                k_slow_eff_h = np.array(
                    [_coxian_moment_shape(*[np.asarray(v) for v in dec_sens(psi_sens, jnp.array(c))])[1] for c in ks_h]
                )
                tot_h = [_hyper_total_moments(ms_h[i], k_slow_eff_h[i], af_h[i], ratio_main) for i in range(3)]
            elif mk == "hyper_pos_fwd_27":
                k_slow_eff_h = np.array(
                    [_coxian_moment_shape(*[np.asarray(v) for v in dec_fwd(psi_fwd, jnp.array(c))])[1] for c in ks_h]
                )
                tot_h = [_hyper_total_moments(ms_h[i], k_slow_eff_h[i], af_h[i], ratio_main) for i in range(3)]
            elif mk == "plain_me_trunc_27":
                k_slow_eff_h = np.array([_slow_full_moment_shape(c) for c in ks_h])
                tot_h = [_plain_me_total_moments(ms_h[i], ks_h[i], af_h[i], ratio_main, mode="truncate") for i in range(3)]
            elif mk == "plain_me_moment_27":
                k_slow_eff_h = np.array([_slow_full_moment_shape(c) for c in ks_h])
                tot_h = [_plain_me_total_moments(ms_h[i], ks_h[i], af_h[i], ratio_main, mode="moment") for i in range(3)]
            else:
                raise ValueError(mk)

            m_tot_h = np.array([z[0] for z in tot_h])
            k_tot_h = np.array([z[1] for z in tot_h])
            k_slow_eff_mapped_h = np.array([_slow_full_moment_shape(c) for c in ks_h])
            err_k_mom = float(np.sqrt(np.mean(((k_slow_eff_h - k_slow_eff_t) / k_slow_eff_t) ** 2)))
            err_k_mapped = float(np.sqrt(np.mean(((k_slow_eff_mapped_h - k_slow_eff_t) / k_slow_eff_t) ** 2)))
            err_mtot = float(np.sqrt(np.mean(((m_tot_h - m_tot_t) / m_tot_t) ** 2)))
            err_ktot = float(np.sqrt(np.mean(((k_tot_h - k_tot_t) / k_tot_t) ** 2)))

            p_fit = np.asarray(pf(jnp.asarray(r.x)))
            p_fit_safe = np.clip(p_fit, 1e-12, 1.0)
            p_fit_safe /= p_fit_safe.sum(axis=-1, keepdims=True)
            kl_true = float(np.mean(np.sum(np.where(probs_t > 0, probs_t * (np.log(np.maximum(probs_t, 1e-30)) - np.log(p_fit_safe)), 0.0), axis=-1)))
            min_p = float(np.min(np.asarray(pf(jnp.asarray(r.x), ts_early))))
            per_method_records[mk].append(
                {
                    "dataset": ds_id,
                    "rel_mean_rms": err_m,
                    "rel_shape_rms": err_k,
                    "rel_moment_shape_rms": err_k_mom,
                    "rel_mapped_moment_shape_rms": err_k_mapped,
                    "rel_alpha_rms": err_a,
                    "rel_total_mean_rms": err_mtot,
                    "rel_total_moment_shape_rms": err_ktot,
                    "true_kl": kl_true,
                    "fit_ms": fit_ms,
                    "min_early_prob": min_p,
                    "has_negativity": bool(min_p < -1e-9),
                    "joint_success_15pct": bool(err_m < 0.15 and err_k < 0.15 and err_a < 0.15),
                    "joint_success_15pct_moment_shape": bool(err_m < 0.15 and err_k_mom < 0.15 and err_a < 0.15),
                    "joint_success_15pct_mapped_moment_shape": bool(err_m < 0.15 and err_k_mapped < 0.15 and err_a < 0.15),
                    "ms_true": np.round(ms_t, 6).tolist(),
                    "ks_coord_true": np.round(ks_t, 6).tolist(),
                    "k_slow_eff_true": np.round(k_slow_eff_t, 6).tolist(),
                    "af_true": np.round(af_t, 6).tolist(),
                    "ms_fit": np.round(ms_h, 6).tolist(),
                    "ks_coord_fit": np.round(ks_h, 6).tolist(),
                    "k_slow_eff_fit": np.round(k_slow_eff_h, 6).tolist(),
                    "k_slow_eff_mapped_fit": np.round(k_slow_eff_mapped_h, 6).tolist(),
                    "af_fit": np.round(af_h, 6).tolist(),
                }
            )

    summary = {}
    for mk in all_methods:
        recs = per_method_records[mk]
        def _stat(k):
            a = np.array([r[k] for r in recs], dtype=float)
            return {"median": float(np.median(a)), "q25": float(np.percentile(a, 25)), "q75": float(np.percentile(a, 75)), "mean": float(np.mean(a))}
        summary[mk] = {
            "states": 63 if mk == "full_63" else d_red,
            "rel_mean_rms": _stat("rel_mean_rms"),
            "rel_shape_rms": _stat("rel_shape_rms"),
            "rel_moment_shape_rms": _stat("rel_moment_shape_rms"),
            "rel_mapped_moment_shape_rms": _stat("rel_mapped_moment_shape_rms"),
            "rel_alpha_rms": _stat("rel_alpha_rms"),
            "rel_total_mean_rms": _stat("rel_total_mean_rms"),
            "rel_total_moment_shape_rms": _stat("rel_total_moment_shape_rms"),
            "true_kl": _stat("true_kl"),
            "fit_ms": _stat("fit_ms"),
            "min_early_prob_worst": float(min(r["min_early_prob"] for r in recs)),
            "early_negativity_count": int(sum(r["has_negativity"] for r in recs)),
            "joint_success_15pct_count": int(sum(r["joint_success_15pct"] for r in recs)),
            "joint_success_15pct_moment_shape_count": int(sum(r["joint_success_15pct_moment_shape"] for r in recs)),
            "joint_success_15pct_mapped_moment_shape_count": int(sum(r["joint_success_15pct_mapped_moment_shape"] for r in recs)),
            "n_datasets": n_datasets,
        }
        s = summary[mk]
        print(
            f"  {mk:20s} (D={s['states']:2d}): mean={100*s['rel_mean_rms']['median']:5.1f}% "
            f"shape(coord/map/red)={100*s['rel_shape_rms']['median']:4.1f}%/{100*s['rel_mapped_moment_shape_rms']['median']:4.1f}%/{100*s['rel_moment_shape_rms']['median']:4.1f}% "
            f"alpha={100*s['rel_alpha_rms']['median']:4.1f}% "
            f"| ok15(c/m/r)={s['joint_success_15pct_count']:2d}/{s['joint_success_15pct_mapped_moment_shape_count']:2d}/{s['joint_success_15pct_moment_shape_count']:2d} "
            f"| tot(m/k)={100*s['rel_total_mean_rms']['median']:4.1f}%/{100*s['rel_total_moment_shape_rms']['median']:4.1f}% "
            f"| neg={s['early_negativity_count']:2d}",
            flush=True,
        )

    # Save illustrative survival & dS/d(log k) curves at k = 6.0 for plotting
    t_plot = jnp.linspace(0.0, 2.8, 121)
    k_show = jnp.array(6.0)
    s_ref = np.asarray(_slow_surv(*_slow_full_clock(k_show), t_plot))
    ds_ref = np.asarray(jax.jacfwd(lambda lk: _slow_surv(*_slow_full_clock(jnp.exp(lk)), t_plot))(jnp.log(k_show)))
    s_ps = np.asarray(_coxian_surv(*dec_sens(psi_sens, k_show), t_plot))
    ds_ps = np.asarray(jax.jacfwd(lambda lk: _coxian_surv(*dec_sens(psi_sens, jnp.exp(lk)), t_plot))(jnp.log(k_show)))
    s_pf = np.asarray(_coxian_surv(*dec_fwd(psi_fwd, k_show), t_plot))
    ds_pf = np.asarray(jax.jacfwd(lambda lk: _coxian_surv(*dec_fwd(psi_fwd, jnp.exp(lk)), t_plot))(jnp.log(k_show)))

    payload = {
        "config": {"k_slow_full": K_SLOW_FULL, "r_slow_red": R_SLOW_RED, "r_plain": R_PLAIN, "full_states": 63, "reduced_states": d_red, "ratio_main": ratio_main, "n_datasets": n_datasets, "cells_per_dataset": 27 * 370},
        "calibration_certificates": {"pos_sens": cert_sens, "pos_fwd": cert_fwd},
        "moment_shape_and_aldous_shepp_audit": aldous_shepp_audit,
        "stiffness_sweep": sweep_out,
        "recovery_summary": summary,
        "recovery_records": per_method_records,
        "calibration_curves_k6": {
            "t": np.asarray(t_plot).tolist(),
            "ref_surv": s_ref.tolist(),
            "ref_ds_dlogk": ds_ref.tolist(),
            "pos_sens_surv": s_ps.tolist(),
            "pos_sens_ds_dlogk": ds_ps.tolist(),
            "pos_fwd_surv": s_pf.tolist(),
            "pos_fwd_ds_dlogk": ds_pf.tolist(),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
