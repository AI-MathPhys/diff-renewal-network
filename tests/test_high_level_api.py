"""Tests for the high-level `diff_renewal` user API and CLI entrypoint."""

import subprocess
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from diff_renewal import (
    RenewalNetwork,
    TalbotRenewalNetwork,
    __version__,
    calibrate_clock_compressor,
    moment_matched_logits,
    sensitivity_separation_demo,
)


def test_version_and_moment_matched_arbitrary_stages():
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3
    for k_stages in (6, 8, 12, 16):
        logits = moment_matched_logits(jnp.array([2.5, 4.0]), stages=k_stages)
        assert logits.shape == (2, k_stages)
        assert bool(jnp.all(jnp.isfinite(logits)))


def test_renewal_network_predict_jacobian_fit_and_design():
    net = RenewalNetwork(
        n_nodes=4,
        edges=[(0, 1), (0, 2), (1, 3), (2, 3)],
        stages=8,
        node_names=("A", "B", "C", "D"),
    )
    assert net.n_edges == 4
    assert net.tensor_state_size == 8**2 + 8 + 8 + 1
    assert net.compact_state_size == (1 + 2 * 7) + 8 + 8 + 1
    assert net.compression_ratio > 2.0

    means = np.array([1.7, 2.3, 1.4, 2.0])
    shapes = np.array([3.5, 5.0, 3.2, 4.5])
    preps = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0]])
    ts = np.array([0.5, 1.5, 3.0, 4.5])

    p_comp = np.asarray(net.predict(means, shapes, preps, ts, backend="compact"))
    p_tens = np.asarray(net.predict(means, shapes, preps, ts, backend="tensor"))
    assert p_comp.shape == (2, 4, 4)
    assert np.max(np.abs(p_comp - p_tens)) < 1e-7
    assert np.allclose(p_comp.sum(axis=-1), 1.0, atol=1e-9)

    p_j, jac = net.jacobian(means, shapes, preps[0], ts)
    assert p_j.shape == (4, 4) and jac.shape == (4, 4, 8)
    assert np.allclose(jac.sum(axis=1), 0.0, atol=1e-7)

    # Exact noiseless recovery via .fit()
    fit = net.fit(
        preps,
        ts,
        10_000.0 * p_comp,
        init_means=means * np.array([1.12, 0.90, 1.08, 0.92]),
        init_shapes=shapes * np.array([0.92, 1.08, 0.95, 1.05]),
        maxiter=80,
    )
    assert np.max(np.abs(fit.means - means) / means) < 0.02
    assert np.max(np.abs(fit.shapes - shapes) / shapes) < 0.05

    # Optimal Fisher experimental design
    des = net.optimal_design(means, shapes, preps, ts, budget=1000, interest="shapes")
    assert des["counts"].sum() == 1000
    assert des["criterion"] <= des["initial_criterion"] + 1e-12


def test_talbot_renewal_network_and_separation_demo():
    routing = np.array([
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    tnet = TalbotRenewalNetwork(routing, n_talbot=16)
    lam_f = jnp.array([500.0, 600.0, 550.0])
    lam_s = jnp.array([0.2, 0.25, 0.18])
    alpha_f = jnp.array([0.3, 0.25, 0.35])
    b_slow = jnp.tile(jnp.array([0.8, 0.2, 0.0]), (3, 1))
    pf, pa = tnet.predict(lam_f, lam_s, alpha_f, b_slow, [0.5, 2.0, 4.0], age=1.5, return_both_fresh_and_aged=True)
    assert pf.shape == (3, 3, 3) and pa.shape == (3, 3, 3)
    assert float(jnp.max(jnp.abs(pf.sum(-1) - 1.0))) < 1e-6
    assert float(jnp.max(jnp.abs(pa.sum(-1) - 1.0))) < 1e-6
    assert float(jnp.max(jnp.abs(pa - pf))) > 0.01

    rep = sensitivity_separation_demo(n_nodes=3, stages=16, mean=2.0)
    assert rep.full_states == 48 and rep.reduced_states == 33 and rep.canceled_modes == 15
    assert rep.max_occupation_error < 1e-12
    assert abs(rep.max_rate_sensitivity_defect - 0.2619669) < 1e-4


def test_calibrate_clock_compressor_and_cli():
    comp = calibrate_clock_compressor(stages_red=6, stages_full=12, k_min=1.8, k_max=5.5, maxiter=40)
    rates, entry = comp.clock(2.0, 4.0)
    assert rates.shape == (6,) and entry.shape == (6,)
    assert float(jnp.min(rates)) > 0.0 and float(jnp.min(entry)) > 0.0
    assert abs(float(jnp.sum(entry)) - 1.0) < 1e-12

    proc = subprocess.run(
        [sys.executable, "-m", "diff_renewal", "--check"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Self-check PASSED" in proc.stdout
