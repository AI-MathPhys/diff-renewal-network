"""Lightweight command-line diagnostic entrypoint (`drn-info`)."""

from __future__ import annotations

import argparse
import sys

import diffrax
import jax
import numpy as np
import scipy

from . import __version__
from .api import RenewalNetwork, sensitivity_separation_demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="drn-info",
        description="Display diff-renewal-network installation details and run a quick self-check.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run a fast (<2s) numerical self-check of marked-race compilation and 33-vs-48 separation.",
    )
    args = parser.parse_args(argv)

    print(f"diff-renewal-network {__version__}")
    print(f"  python  : {sys.version.split()[0]}")
    print(f"  jax     : {jax.__version__} (x64={jax.config.jax_enable_x64}, devices={[str(d) for d in jax.devices()]})")
    print(f"  diffrax : {diffrax.__version__}")
    print(f"  numpy   : {np.__version__}")
    print(f"  scipy   : {scipy.__version__}")

    if args.check:
        jax.config.update("jax_enable_x64", True)
        rep = sensitivity_separation_demo(n_nodes=3, stages=16, mean=2.0)
        net = RenewalNetwork(4, [(0, 1), (0, 2), (1, 3), (2, 3)], stages=8)
        ts = np.array([0.5, 1.5, 3.0])
        init = np.array([1.0, 0.0, 0.0, 0.0])
        means = np.array([1.8, 2.2, 1.5, 2.0])
        shapes = np.array([4.0, 5.5, 3.5, 5.0])
        p_comp = np.asarray(net.predict(means, shapes, init, ts, backend="compact"))
        p_tens = np.asarray(net.predict(means, shapes, init, ts, backend="tensor"))
        race_err = float(np.max(np.abs(p_comp - p_tens)))
        assert rep.max_occupation_error < 1e-12
        assert rep.max_rate_sensitivity_defect > 0.25
        assert race_err < 1e-7
        print("Self-check PASSED:")
        print(
            f"  Erlang-16 3-cycle : {rep.full_states} -> {rep.reduced_states} states "
            f"(occ err={rep.max_occupation_error:.2e}, rate sens defect={rep.max_rate_sensitivity_defect:.4f})"
        )
        print(
            f"  Diamond marked race: {net.tensor_state_size} -> {net.compact_state_size} states "
            f"({net.compression_ratio:.2f}x smaller, max err={race_err:.2e})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
