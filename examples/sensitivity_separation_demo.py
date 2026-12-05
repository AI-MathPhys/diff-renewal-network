"""Reproduce the exact 33-vs-48 Erlang-16 separation and Pos-Sens compression.

Illustrates Theorems 1–3 (exact occupation agreement alongside non-vanishing
parameter-sensitivity discrepancy) and Theorems 4–5 (certified topology-agnostic
positive Coxian clock compression via `calibrate_clock_compressor`).
"""

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from diff_renewal import calibrate_clock_compressor, sensitivity_separation_demo


def main() -> None:
    rep = sensitivity_separation_demo(n_nodes=3, stages=16, mean=2.0)
    print(f"Symmetric {rep.n_nodes}-node Erlang-{rep.stages} cycle (mean={rep.mean}):")
    print(f"  Physical dimension           : {rep.full_states}")
    print(f"  Minimal predictive dimension : {rep.reduced_states} ({rep.canceled_modes} canceled modes)")
    print(f"  Max occupation discrepancy   : {rep.max_occupation_error:.3e}  (exact match)")
    print(f"  Max rate sensitivity defect  : {rep.max_rate_sensitivity_defect:.6f}  (O(1) learning error)")

    comp = calibrate_clock_compressor(stages_red=8, stages_full=16, k_min=1.4, k_max=7.8, maxiter=120)
    print("\nUniversal Pos-Sens clock compressor (K=16 -> K_r=8, cone [1.4, 7.8]):")
    print(f"  Sup survival abs error       : {comp.sup_survival_abs_error:.5f}")
    print(f"  Sup shape-sens abs error     : {comp.sup_shape_sens_abs_error:.5f}")
    rates, entry = comp.clock(mean=2.0, shape=6.0)
    print(f"  Min stage rate / entry weight: {float(np.min(rates)):.4f} / {float(np.min(entry)):.3e} (strictly positive)")


if __name__ == "__main__":
    main()
