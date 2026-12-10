"""Non-retrospective regularization control for 1978 Influenza neural comparators.

Audits the 1978 English Boarding School H1N1 influenza forecasting benchmark
(Anonymous, BMJ 1978, 1(6112):587; N=763 boys, 14 daily prevalence snapshots)
under strictly non-retrospective hyperparameter protocols for every neural
comparator (Latent ODE, LTC ODE, S4D ODE, Time-Inhomogeneous Neural-CME, and
Mamba selective SSM) alongside fixed-default MeanFieldDRN and Markov SEICR:

1. Fixed uniform L2 regularization (reg = 5e-4, identical across all neural models)
   and full transparent regularization sweep across reg in {5e-4, 5e-3, 2e-2, 1e-1}
   (plus 1e-4 for Mamba parity with its original full-data setting).
2. Strictly causal internal-split hyperparameter selection (zero test leakage):
   - Days 1-8 -> Days 9-14 task: train Days 1-6, pick reg* minimizing KL on Days 7-8,
     refit on Days 1-8 at reg*, evaluate strictly on unseen Days 9-14.
   - Days 1-9 -> Days 10-14 task: train Days 1-7, pick reg* minimizing KL on Days 8-9,
     refit on Days 1-9 at reg*, evaluate strictly on unseen Days 10-14.
3. Side-by-side comparison against the previously disclosed retrospective
   test-selected upper bound (best_l2 on test KL), quantifying the exact
   optimistic bias afforded to neural comparators by retrospective selection.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from time import perf_counter

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diff_renewal import seicr_mean_field_predict  # noqa: E402

OUT_PATH = ROOT / "results" / "archived" / "nmi_influenza_nonretro_control.json"

N_POP = 763.0
INF_DAYS = np.arange(1.0, 15.0, dtype=float)
IN_BED = np.array([3, 8, 26, 76, 225, 298, 258, 233, 189, 128, 68, 29, 14, 4], dtype=float)
CONVALESCENT = np.array([0, 0, 0, 0, 9, 17, 91, 161, 179, 156, 136, 72, 53, 32], dtype=float)
OTHER = N_POP - IN_BED - CONVALESCENT
INF_COUNTS = np.stack([IN_BED, CONVALESCENT, OTHER], axis=-1)

REG_GRID = (5e-4, 5e-3, 2e-2, 1e-1)
MAMBA_REG_GRID = (1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2e-2, 1e-1)


def metrics_on_slice(pred: np.ndarray, obs_counts: np.ndarray) -> dict[str, float]:
    emp = obs_counts / obs_counts.sum(axis=-1, keepdims=True)
    p = np.clip(pred, 1e-12, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    kl = float(np.mean(np.sum(np.where(emp > 0, emp * np.log(np.maximum(emp, 1e-30) / p), 0.0), axis=-1)))
    rmse_counts = float(np.sqrt(np.mean((p[:, :2] * N_POP - obs_counts[:, :2]) ** 2)))
    rmse_frac = float(np.sqrt(np.mean((p[:, :2] - emp[:, :2]) ** 2)))
    return {"mean_kl_nats": kl, "count_rmse_boys": rmse_counts, "frac_rmse": rmse_frac}


# ---------------------------------------------------------------------------
# 1. Mechanistic models: MeanFieldDRN & Markov SEICR (exact run_influenza_mean_field.py)
# ---------------------------------------------------------------------------
def _unpack_seicr(theta: jax.Array, *, markov_only: bool):
    beta = 0.2 + 4.5 * jax.nn.sigmoid(theta[0])
    m_e = 0.25 + 4.5 * jax.nn.sigmoid(theta[1])
    m_i = 0.5 + 7.0 * jax.nn.sigmoid(theta[2])
    m_c = 0.5 + 8.0 * jax.nn.sigmoid(theta[3])
    i0 = 1e-4 + 0.03 * jax.nn.sigmoid(theta[4])
    e0 = 1e-4 + 0.03 * jax.nn.sigmoid(theta[5])
    if markov_only:
        k_e = k_i = k_c = jnp.array(1.0, dtype=jnp.float64)
    else:
        k_e = 1.0 + 11.0 * jax.nn.sigmoid(theta[6])
        k_i = 1.0 + 11.0 * jax.nn.sigmoid(theta[7])
        k_c = 1.0 + 11.0 * jax.nn.sigmoid(theta[8])
    return beta, m_e, k_e, m_i, k_i, m_c, k_c, i0, e0


def predict_seicr_3cat(theta: jax.Array, ts: jax.Array, *, markov_only: bool, stages: int = 12):
    beta, m_e, k_e, m_i, k_i, m_c, k_c, i0, e0 = _unpack_seicr(theta, markov_only=markov_only)
    p5, _ = seicr_mean_field_predict(beta, m_e, k_e, m_i, k_i, m_c, k_c, i0, e0, ts, stages=stages)
    other = p5[:, 0] + p5[:, 1] + p5[:, 4]
    return jnp.stack([p5[:, 2], p5[:, 3], other], axis=-1)


def run_mechanistic(markov_only: bool) -> dict:
    dim = 6 if markov_only else 9
    stages = 1 if markov_only else 12
    ts_all_j = jnp.asarray(INF_DAYS, dtype=jnp.float64)

    def fit_slice(n_tr: int) -> np.ndarray:
        ts_j = jnp.asarray(INF_DAYS[:n_tr], dtype=jnp.float64)
        obs_j = jnp.asarray(INF_COUNTS[:n_tr], dtype=jnp.float64)
        n_tot = float(INF_COUNTS[:n_tr].sum())

        @jax.jit
        def vg(w):
            def lf(ww):
                p = predict_seicr_3cat(ww, ts_j, markov_only=markov_only, stages=stages)
                return -jnp.sum(obs_j * jnp.log(jnp.clip(p, 1e-12, 1.0))) / n_tot + 1e-5 * jnp.mean(ww**2)
            return jax.value_and_grad(lf)(w)

        rng = np.random.default_rng(99 if markov_only else 42)
        best_x, best_f = None, float("inf")
        for s in range(5):
            x0 = np.zeros(dim) if s == 0 else rng.normal(0.0, 0.8, size=dim)
            res = minimize(
                lambda x: tuple(float(z) if np.ndim(z) == 0 else np.asarray(z, np.float64) for z in vg(jnp.asarray(x))),
                x0, jac=True, method="L-BFGS-B", options={"maxiter": 250},
            )
            if res.fun < best_f:
                best_f, best_x = float(res.fun), res.x.copy()
        return np.asarray(predict_seicr_3cat(jnp.asarray(best_x), ts_all_j, markov_only=markov_only, stages=stages))

    p14 = fit_slice(14)
    p8 = fit_slice(8)
    p9 = fit_slice(9)
    return {
        "params": dim,
        "fixed_l2": 1e-5,
        "full_days_1to14": metrics_on_slice(p14, INF_COUNTS),
        "days_1to8_to_9to14": metrics_on_slice(p8[8:], INF_COUNTS[8:]),
        "days_1to9_to_10to14": metrics_on_slice(p9[9:], INF_COUNTS[9:]),
    }


# ---------------------------------------------------------------------------
# 2. Neural comparators (exact architectures from original scripts)
# ---------------------------------------------------------------------------
def build_latent_ode():
    z_dim, w_dim = 4, 12
    dt, n_steps = 0.25, 56
    idx_out = jnp.asarray(np.round(INF_DAYS / dt).astype(int) - 1)
    edges3 = ((2, 0), (0, 1), (1, 2), (0, 2), (2, 1), (1, 0))

    def init_fn(seed: int):
        rng = np.random.default_rng(seed)
        return np.concatenate([
            rng.normal(0.0, 0.25, size=7 * w_dim),
            np.zeros(w_dim),
            rng.normal(0.0, 0.15, size=w_dim * (6 + z_dim)),
            np.concatenate([np.full(6, -2.0), np.zeros(z_dim)]),
            rng.normal(0.0, 0.2, size=z_dim),
            np.array([-5.0, -7.0]),
        ])

    def pred_fn(theta: jax.Array):
        i0 = 7 * w_dim
        w1 = theta[:i0].reshape(7, w_dim)
        b1 = theta[i0 : i0 + w_dim]
        i1 = i0 + w_dim
        w2 = theta[i1 : i1 + w_dim * (6 + z_dim)].reshape(w_dim, 6 + z_dim)
        i2 = i1 + w_dim * (6 + z_dim)
        b2 = theta[i2 : i2 + 6 + z_dim]
        z0 = theta[i2 + 6 + z_dim : i2 + 6 + 2 * z_dim]
        p0_ic = jax.nn.sigmoid(theta[-2:]) * 0.05
        p0 = jnp.array([p0_ic[0], p0_ic[1], 1.0 - p0_ic[0] - p0_ic[1]])
        y0 = jnp.concatenate([p0, z0])

        def rhs(y):
            p, z = y[:3], y[3:]
            raw = jnp.tanh(y @ w1 + b1) @ w2 + b2
            rates = 1e-4 + 3.0 * jax.nn.sigmoid(raw[:6])
            dp = jnp.zeros(3)
            for e_i, (u, v) in enumerate(edges3):
                fl = rates[e_i] * p[u]
                dp = dp.at[v].add(fl)
                dp = dp.at[u].add(-fl)
            dz = jnp.tanh(raw[6:]) - 0.1 * z
            return jnp.concatenate([dp, dz])

        def step(y, _):
            k1 = rhs(y); k2 = rhs(y + 0.5 * dt * k1); k3 = rhs(y + 0.5 * dt * k2); k4 = rhs(y + dt * k3)
            yn = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            pc = jnp.maximum(yn[:3], 1e-12); pc = pc / jnp.sum(pc)
            return jnp.concatenate([pc, yn[3:]]), pc

        return jax.lax.scan(step, y0, None, length=n_steps)[1][idx_out]

    return init_fn, pred_fn, [10, 11, 12, 13, 14], 250, REG_GRID, 5e-4


def build_ltc_ode():
    dt = 0.05
    n_steps = int(round(14.0 / dt))
    s_idx = jnp.rint(jnp.asarray(INF_DAYS, dtype=jnp.float64) / dt).astype(int) - 1
    z_l, w_l = 4, 8

    def init_fn(seed: int):
        rng = np.random.default_rng(seed)
        return np.r_[
            np.array([-5.5, -7.0]), np.zeros(z_l),
            rng.normal(0, 0.25, 7 * w_l), np.zeros(w_l),
            rng.normal(0, 0.2, w_l * z_l), np.zeros(z_l),
            rng.normal(0, 0.2, w_l * z_l), np.zeros(z_l),
            rng.normal(0, 0.2, 7 * 3), np.zeros(3),
        ]

    def pred_fn(th: jax.Array):
        i = 0
        il = th[i:i+2]; i += 2
        z0 = th[i:i+z_l]; i += z_l
        wh = th[i:i+7*w_l].reshape(7, w_l); i += 7*w_l
        bh = th[i:i+w_l]; i += w_l
        wa = th[i:i+w_l*z_l].reshape(w_l, z_l); i += w_l*z_l
        ba = th[i:i+z_l]; i += z_l
        wt = th[i:i+w_l*z_l].reshape(w_l, z_l); i += w_l*z_l
        bt = th[i:i+z_l]; i += z_l
        wf = th[i:i+7*3].reshape(7, 3); i += 7*3
        bf = th[i:i+3]
        p0 = jax.nn.softmax(jnp.array([il[0], il[1], 0.0]))
        y0 = jnp.concatenate([p0, z0])

        def fld(y):
            p, z = y[:3], y[3:]
            h = jnp.tanh(y @ wh + bh)
            dz = -(0.05 + 2.0 * jax.nn.sigmoid(h @ wt + bt)) * (z - jnp.tanh(h @ wa + ba))
            raw = y @ wf + bf
            dp = p * (raw - jnp.dot(p, raw))
            return jnp.concatenate([dp, dz])

        def step(y, _):
            k1 = fld(y); k2 = fld(y + 0.5*dt*k1); k3 = fld(y + 0.5*dt*k2); k4 = fld(y + dt*k3)
            yn = y + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            pc = jnp.maximum(yn[:3], 1e-12); pc = pc / jnp.sum(pc)
            return jnp.concatenate([pc, yn[3:]]), pc

        return jax.lax.scan(step, y0, None, length=n_steps)[1][s_idx]

    return init_fn, pred_fn, [10, 11, 12], 220, REG_GRID, 5e-4


def build_s4d_ode():
    dt = 0.05
    n_steps = int(round(14.0 / dt))
    s_idx = jnp.rint(jnp.asarray(INF_DAYS, dtype=jnp.float64) / dt).astype(int) - 1
    z_s, m_s = 6, 8

    def init_fn(seed: int):
        rng = np.random.default_rng(seed)
        return np.r_[
            np.array([-5.5, -7.0]), np.zeros(z_s),
            np.linspace(np.log(0.1), np.log(2.5), z_s), rng.normal(0, 0.2, z_s // 2),
            rng.normal(0, 0.2, 3*z_s), np.zeros(z_s),
            rng.normal(0, 0.2, 9*m_s), np.zeros(m_s),
            rng.normal(0, 0.2, m_s*3), np.zeros(3),
        ]

    def pred_fn(th: jax.Array):
        half = z_s // 2
        i = 0
        il = th[i:i+2]; i += 2
        z0 = th[i:i+z_s]; i += z_s
        lr = th[i:i+z_s]; i += z_s
        om = th[i:i+half]; i += half
        wb = th[i:i+3*z_s].reshape(3, z_s); i += 3*z_s
        bb = th[i:i+z_s]; i += z_s
        wm = th[i:i+9*m_s].reshape(9, m_s); i += 9*m_s
        bm = th[i:i+m_s]; i += m_s
        wo = th[i:i+m_s*3].reshape(m_s, 3); i += m_s*3
        bo = th[i:i+3]
        dec = jnp.exp(jnp.clip(lr, -4.0, 3.0))
        p0 = jax.nn.softmax(jnp.array([il[0], il[1], 0.0]))
        y0 = jnp.concatenate([p0, z0])

        def fld(y):
            p, z = y[:3], y[3:]
            rot = jnp.concatenate([-om * z[half:], om * z[:half]])
            dz = -dec * z + rot + (p @ wb + bb)
            raw = jax.nn.gelu(y @ wm + bm) @ wo + bo
            dp = p * (raw - jnp.dot(p, raw))
            return jnp.concatenate([dp, dz])

        def step(y, _):
            k1 = fld(y); k2 = fld(y + 0.5*dt*k1); k3 = fld(y + 0.5*dt*k2); k4 = fld(y + dt*k3)
            yn = y + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            pc = jnp.maximum(yn[:3], 1e-12); pc = pc / jnp.sum(pc)
            return jnp.concatenate([pc, yn[3:]]), pc

        return jax.lax.scan(step, y0, None, length=n_steps)[1][s_idx]

    return init_fn, pred_fn, [10, 11, 12], 220, REG_GRID, 5e-4


def build_neural_cme():
    dt = 0.05
    n_steps = int(round(14.0 / dt))
    s_idx = jnp.rint(jnp.asarray(INF_DAYS, dtype=jnp.float64) / dt).astype(int) - 1
    w_d = 16
    edges3 = ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1))
    s3 = jnp.array([u for u, _ in edges3])
    d3 = jnp.array([v for _, v in edges3])

    def init_fn(seed: int):
        r = np.random.default_rng(seed)
        return np.r_[np.array([-5.5, -7.0]), r.normal(0, 0.25, 3*w_d), np.zeros(w_d), r.normal(0, 0.15, w_d*6), np.full(6, -2.0)]

    def pred_fn(th: jax.Array):
        il = th[:2]
        w1 = th[2:2+3*w_d].reshape(3, w_d)
        b1 = th[2+3*w_d:2+4*w_d]
        w2 = th[2+4*w_d:2+4*w_d+6*w_d].reshape(w_d, 6)
        b2 = th[2+4*w_d+6*w_d:]
        p0 = jax.nn.softmax(jnp.array([il[0], il[1], 0.0]))

        def step(p, i_st):
            tn = (i_st + 0.5) * dt / 14.0
            feat = jnp.array([tn, jnp.sin(2.0*jnp.pi*tn), jnp.cos(2.0*jnp.pi*tn)])
            rates = 1e-4 + 4.0 * jax.nn.sigmoid(jax.nn.gelu(feat @ w1 + b1) @ w2 + b2)
            def fld(pc):
                ef = pc[s3] * rates
                return jnp.zeros_like(pc).at[d3].add(ef).at[s3].add(-ef)
            k1 = fld(p); k2 = fld(p + 0.5*dt*k1); k3 = fld(p + 0.5*dt*k2); k4 = fld(p + dt*k3)
            pn = jnp.maximum(p + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4), 1e-12)
            pn = pn / jnp.sum(pn)
            return pn, pn

        return jax.lax.scan(step, p0, jnp.arange(n_steps))[1][s_idx]

    return init_fn, pred_fn, [20, 21, 22], 220, REG_GRID, 5e-4


def build_mamba_ssm():
    H = 6
    p0 = jnp.array([1.0 / 763.0, 0.0, 762.0 / 763.0], dtype=jnp.float64)
    dt = 0.25
    day_idx = jnp.asarray([d * 4 - 1 for d in range(1, 15)], dtype=jnp.int32)
    shapes = [(3, H), (H,), (H,), (3, H), (H,), (3, H), (3, H), (3, H), (H,), (H + 3, 3), (3,)]

    def init_fn(seed: int):
        r = np.random.default_rng(seed)
        return np.concatenate([
            r.normal(0, 0.2, (3, H)).ravel(), np.zeros(H),
            np.linspace(np.log(0.1), np.log(2.0), H),
            r.normal(0, 0.2, (3, H)).ravel(), np.full(H, -1.0),
            r.normal(0, 0.2, (3, H)).ravel(),
            r.normal(0, 0.2, (3, H)).ravel(),
            r.normal(0, 0.2, (3, H)).ravel(), np.zeros(H),
            r.normal(0, 0.15, (H + 3, 3)).ravel(), np.zeros(3),
        ])

    def unpack(th):
        out, i = [], 0
        for sh in shapes:
            sz = int(np.prod(sh))
            out.append(th[i : i + sz].reshape(sh))
            i += sz
        return out

    def pred_fn(th: jax.Array):
        enc, eb, log_a, w_dt, b_dt, w_b, w_c, w_z, b_z, w_o, b_o = unpack(th)
        neg_a = -jnp.exp(jnp.clip(log_a, -4.0, 2.5))
        h0 = jnp.tanh(p0 @ enc + eb)

        def step(carry, _):
            p, h = carry
            delta = jax.nn.softplus(p @ w_dt + b_dt) * dt
            a_bar = jnp.exp(delta * neg_a)
            b_bar = ((a_bar - 1.0) / neg_a) * (p @ w_b)
            h_new = a_bar * h + b_bar
            y_sel = (p @ w_c) * h_new * jax.nn.silu(p @ w_z + b_z)
            logits = jnp.concatenate([y_sel, p]) @ w_o + b_o
            p_new = jax.nn.softmax(jnp.log(jnp.clip(p, 1e-9, 1.0)) + dt * logits)
            return (p_new, h_new), p_new

        return jax.lax.scan(step, (p0, h0), None, length=56)[1][day_idx]

    return init_fn, pred_fn, [0, 1, 2], 200, MAMBA_REG_GRID, 5e-4


def evaluate_neural_comparator(name: str, builder) -> dict:
    init_fn, pred_fn, seeds, maxiter, reg_grid, default_reg = builder()
    n_params = int(init_fn(0).size)
    pred_jit = jax.jit(pred_fn)

    # Compile value_and_grad parameterized by reg so each slice n_tr compiles once!
    vg_by_ntr = {}
    for n_tr in (6, 7, 8, 9, 14):
        obs_tr = jnp.asarray(INF_COUNTS[:n_tr], dtype=jnp.float64)
        n_tot = float(INF_COUNTS[:n_tr].sum())

        @jax.jit
        def _vg(w, reg_v, _obs=obs_tr, _nt=n_tot, _n=n_tr):
            def lf(ww):
                p = jnp.clip(pred_fn(ww)[:_n], 1e-12, 1.0)
                return -jnp.sum(_obs * jnp.log(p)) / _nt + reg_v * jnp.mean(ww**2)
            return jax.value_and_grad(lf)(w)

        vg_by_ntr[n_tr] = _vg

    cache: dict[tuple[int, float], np.ndarray] = {}

    def fit_slice(n_tr: int, reg_v: float) -> np.ndarray:
        key = (n_tr, float(reg_v))
        if key in cache:
            return cache[key]
        vg = vg_by_ntr[n_tr]
        reg_j = jnp.asarray(reg_v, dtype=jnp.float64)
        best = None
        for s in seeds:
            def _obj(z):
                v, g = vg(jnp.asarray(z), reg_j)
                return float(v), np.asarray(g, dtype=float)
            res = minimize(_obj, init_fn(s), jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
            if best is None or res.fun < best.fun:
                best = res
        p_out = np.asarray(pred_jit(jnp.asarray(best.x)))
        cache[key] = p_out
        return p_out

    full_default = metrics_on_slice(fit_slice(14, default_reg), INF_COUNTS)

    splits_out = {}
    for n_tr, val_cut in ((8, 6), (9, 7)):
        split_key = f"days_1to{n_tr}_to_{n_tr+1}to14"
        # Full grid on training window Days 1..n_tr
        grid_results = {}
        best_retro = None
        for rv in reg_grid:
            p_tr = fit_slice(n_tr, rv)
            mt = metrics_on_slice(p_tr[n_tr:], INF_COUNTS[n_tr:])
            grid_results[str(rv)] = mt
            if best_retro is None or mt["mean_kl_nats"] < best_retro["test"]["mean_kl_nats"]:
                best_retro = {"retro_best_l2": rv, "test": mt}

        # Strictly causal internal-split CV: train 1..val_cut -> validate (val_cut+1)..n_tr -> refit 1..n_tr -> test (n_tr+1)..14
        val_scores = {}
        best_val_reg, best_val_kl = None, float("inf")
        for rv in reg_grid:
            p_sub = fit_slice(val_cut, rv)
            mv = metrics_on_slice(p_sub[val_cut:n_tr], INF_COUNTS[val_cut:n_tr])
            val_scores[str(rv)] = mv["mean_kl_nats"]
            if mv["mean_kl_nats"] < best_val_kl:
                best_val_kl, best_val_reg = mv["mean_kl_nats"], rv

        splits_out[split_key] = {
            "fixed_default_l2": {"l2": default_reg, "test": grid_results[str(default_reg)]},
            "causal_internal_val": {
                "train_sub_days": f"1-{val_cut}",
                "val_days": f"{val_cut+1}-{n_tr}",
                "selected_l2": best_val_reg,
                "val_kl_by_l2": val_scores,
                "test": grid_results[str(best_val_reg)],
            },
            "retrospective_test_selected_upper_bound": best_retro,
            "full_l2_grid": grid_results,
        }

    d8 = splits_out["days_1to8_to_9to14"]
    d9 = splits_out["days_1to9_to_10to14"]
    print(
        f"  {name:11s} ({n_params:3d}p) | D9-14: fixed(5e-4)={d8['fixed_default_l2']['test']['mean_kl_nats']:.4f}, "
        f"causal_cv(l2={d8['causal_internal_val']['selected_l2']})={d8['causal_internal_val']['test']['mean_kl_nats']:.4f} "
        f"({d8['causal_internal_val']['test']['count_rmse_boys']:.1f} boys), "
        f"retro_best(l2={d8['retrospective_test_selected_upper_bound']['retro_best_l2']})={d8['retrospective_test_selected_upper_bound']['test']['mean_kl_nats']:.4f} "
        f"| D10-14: fixed={d9['fixed_default_l2']['test']['mean_kl_nats']:.4f}, "
        f"causal_cv={d9['causal_internal_val']['test']['mean_kl_nats']:.4f}, "
        f"retro={d9['retrospective_test_selected_upper_bound']['test']['mean_kl_nats']:.4f}",
        flush=True,
    )
    return {
        "params": n_params,
        "seeds": seeds,
        "reg_grid": list(reg_grid),
        "full_days_1to14_default_l2": full_default,
        **splits_out,
    }


def main() -> None:
    t0 = perf_counter()
    print("=== 1978 Influenza Non-Retrospective Hyperparameter Control ===", flush=True)
    drn = run_mechanistic(markov_only=False)
    seicr = run_mechanistic(markov_only=True)
    print(
        f"  MeanFieldDRN (  9p) | D9-14={drn['days_1to8_to_9to14']['mean_kl_nats']:.4f} "
        f"({drn['days_1to8_to_9to14']['count_rmse_boys']:.1f} boys) | D10-14={drn['days_1to9_to_10to14']['mean_kl_nats']:.4f}",
        flush=True,
    )
    print(
        f"  Markov SEICR (  6p) | D9-14={seicr['days_1to8_to_9to14']['mean_kl_nats']:.4f} "
        f"({seicr['days_1to8_to_9to14']['count_rmse_boys']:.1f} boys) | D10-14={seicr['days_1to9_to_10to14']['mean_kl_nats']:.4f}",
        flush=True,
    )

    neural_models = {}
    for name, builder in [
        ("latent_ode", build_latent_ode),
        ("ltc_ode", build_ltc_ode),
        ("s4d_ode", build_s4d_ode),
        ("neural_cme", build_neural_cme),
        ("mamba_ssm", build_mamba_ssm),
    ]:
        neural_models[name] = evaluate_neural_comparator(name, builder)

    payload = {
        "benchmark": "1978_boarding_school_influenza_nonretro_control",
        "protocols": {
            "fixed_default_l2": "Uniform fixed L2=5e-4 across all neural comparators (zero hyperparameter selection).",
            "causal_internal_val": (
                "Strictly causal temporal split within the training window: Days 1-6 train / Days 7-8 val "
                "for Days 9-14 test; Days 1-7 train / Days 8-9 val for Days 10-14 test; refit on full "
                "training window at selected reg*."
            ),
            "retrospective_test_selected_upper_bound": (
                "Previously disclosed retrospective upper bound selecting best L2 on held-out test KL "
                "(retained only to quantify optimistic selection bias)."
            ),
        },
        "mechanistic_models": {
            "mean_field_drn": drn,
            "markov_seicr": seicr,
        },
        "neural_comparators": neural_models,
        "runtime_seconds": float(perf_counter() - t0),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB, {payload['runtime_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
