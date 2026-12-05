"""High-level quickstart for the `diff_renewal` library.

Demonstrates:
1. Constructing a branching 4-node renewal network with exact marked-race compilation.
2. Comparing compact marked-race vs. naive K**d tensor predictions and Jacobians.
3. Fitting unknown edge waiting-time means and shapes from multinomial snapshots.
4. Computing an A-optimal Fisher experimental design allocation.
"""

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from diff_renewal import RenewalNetwork


def main() -> None:
    # 1. Define a 4-node branching diamond: 0 -> {1, 2} -> 3 (sink)
    net = RenewalNetwork(
        n_nodes=4,
        edges=[(0, 1), (0, 2), (1, 3), (2, 3)],
        stages=12,
        node_names=("Stem", "LineageA", "LineageB", "Mature"),
    )
    print(net)
    print(f"Exact marked-race compression: {net.tensor_state_size} -> {net.compact_state_size} states ({net.compression_ratio:.2f}x smaller)")

    # 2. Simulate exact occupancies across two initial preparations
    true_means = np.array([1.8, 2.4, 1.5, 2.1])
    true_shapes = np.array([4.5, 6.0, 4.0, 5.5])
    preps = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5, 0.0],
    ])
    ts = np.linspace(0.5, 5.0, 10)

    probs_compact = np.asarray(net.predict(true_means, true_shapes, preps, ts, backend="compact"))
    probs_tensor = np.asarray(net.predict(true_means, true_shapes, preps, ts, backend="tensor"))
    print(f"Max |compact - tensor| error : {np.max(np.abs(probs_compact - probs_tensor)):.2e}")

    # 3. Fit edge (means, shapes) from synthetic multinomial snapshot counts
    rng = np.random.default_rng(42)
    counts = np.stack([
        [rng.multinomial(2000, np.clip(p, 1e-12, 1.0) / p.sum()) for p in prep_p]
        for prep_p in probs_compact
    ])
    fit = net.fit(
        preps,
        ts,
        counts,
        init_means=np.full(4, 2.0),
        init_shapes=np.full(4, 4.5),
        maxiter=120,
    )
    mean_err_pct = 100.0 * np.sqrt(np.mean(((fit.means - true_means) / true_means) ** 2))
    shape_err_pct = 100.0 * np.sqrt(np.mean(((fit.shapes - true_shapes) / true_shapes) ** 2))
    print(f"Fit converged={fit.success} ({fit.iterations} iters) | mean RMS={mean_err_pct:.2f}% | shape RMS={shape_err_pct:.2f}%")

    # 4. Compute an A-optimal Fisher design targeting the shape parameters
    design = net.optimal_design(
        fit.means,
        fit.shapes,
        preps,
        ts,
        budget=4000,
        interest="shapes",
    )
    print(
        f"A-optimal Fisher design: trace {design['initial_criterion']:.4f} (uniform) -> "
        f"{design['criterion']:.4f} (optimal), gap={design['relative_convex_gap']:.2e}"
    )


if __name__ == "__main__":
    main()
