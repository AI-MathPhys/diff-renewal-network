"""Stiffness-free Laplace-Schur-Talbot solver demonstration (Proposition 5).

Solves a stiff (10,000x fast/slow rate ratio) 5-node Hyper-Erlang renewal network
simultaneously for fresh (`age = 0`) and zero-shot aged (`age = 2.0`) cohorts
from a single V x V node-level resolvent factorization, and checks gradients.
"""

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from diff_renewal import TalbotRenewalNetwork


def main() -> None:
    # Column-stochastic routing matrix R[dst, src] for a 5-node cyclic-branching graph
    routing = np.array([
        [0.0, 0.0, 0.2, 0.0, 0.0],
        [0.7, 0.0, 0.0, 0.0, 0.0],
        [0.3, 0.6, 0.0, 0.4, 0.0],
        [0.0, 0.4, 0.5, 0.0, 0.0],
        [0.0, 0.0, 0.3, 0.6, 0.0],  # node 4 is an absorbing sink
    ])
    solver = TalbotRenewalNetwork(routing, n_talbot=16)

    # 10,000x stiffness ratio between fast bursty branch (lam_f ~ 1e3) and slow branch (lam_s ~ 0.1)
    lam_f = jnp.array([1000.0, 1200.0, 900.0, 1100.0, 0.0])
    lam_s = jnp.array([0.12, 0.10, 0.15, 0.09, 0.0])
    alpha_f = jnp.array([0.35, 0.25, 0.40, 0.20, 0.0])
    b_slow = jnp.tile(jnp.array([0.7, 0.2, 0.1, 0.0]), (5, 1))
    horizons = np.array([0.5, 2.0, 5.0, 10.0])

    p_fresh, p_aged = solver.predict(
        lam_f,
        lam_s,
        alpha_f,
        b_slow,
        horizons,
        age=2.0,
        return_both_fresh_and_aged=True,
    )
    print(f"p_fresh shape: {p_fresh.shape}, min={float(p_fresh.min()):.3e}, max row-sum err={float(jnp.max(jnp.abs(p_fresh.sum(-1) - 1.0))):.2e}")
    print(f"p_aged  shape: {p_aged.shape}, min={float(p_aged.min()):.3e}, max row-sum err={float(jnp.max(jnp.abs(p_aged.sum(-1) - 1.0))):.2e}")
    print(f"Max zero-shot |aged - fresh| shift: {float(jnp.max(jnp.abs(p_aged - p_fresh))):.4f}")

    # Verify smooth reverse-mode autodiff through the Talbot contour & aged conditioning
    grad_lam_s = jax.grad(
        lambda ls: jnp.sum(
            solver.predict(lam_f, ls, alpha_f, b_slow, horizons, age=2.0)[:, 0, -1]
        )
    )(lam_s)
    print(f"Exact reverse-mode d(sink)/d(lam_s): {np.round(np.asarray(grad_lam_s), 5)}")


if __name__ == "__main__":
    main()
