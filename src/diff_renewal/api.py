"""High-level user-facing API for Differentiable Renewal Networks (DRNs).

Wraps the exact verified JAX/Diffrax primitives in ``diff_renewal`` behind a
concise, ergonomic interface for building, compiling, simulating, differentiating,
fitting, compressing, and designing experiments on continuous-time non-Markovian
renewal networks:

- :class:`RenewalNetwork`: Directed graph with competing mixed-Erlang clocks
  compiled via exact marked-race compilation (Proposition 1), supporting forward
  prediction, exact Jacobians, snapshot MLE fitting, Fisher information, and
  scenario-robust A-optimal experimental design.
- :class:`TalbotRenewalNetwork`: Stiffness- and stage-count-independent node-level
  Laplace--Schur--Talbot solver (Proposition 5) for simultaneous fresh and
  zero-shot aged occupancy prediction on Hyper-Erlang renewal graphs.
- :func:`calibrate_clock_compressor`: Offline data-free universal positive
  Fisher-sensitivity clock compressor (``Pos-Sens``, Theorems 4--5).
- :func:`sensitivity_separation_demo`: Exact modal symmetry-reduction diagnostic
  reproducing the paper's prediction-versus-learning separation (Theorems 1--3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm_frechet, helmert
from scipy.optimize import minimize

from .design import optimize_fisher_allocation
from .diagnostics import multinomial_score_design
from .laplace_solver import solve_renewal_talbot
from .network import network_layout, network_state_size, solve_renewal_network
from .observations import multinomial_nll
from .race import compact_network_state_size, solve_compact_renewal_network
from .reduction import calibrate_universal_pos_clock, universal_pos_clock
from .traits import moment_matched_logits


@dataclass(frozen=True)
class FitResult:
    """Result returned by :meth:`RenewalNetwork.fit`."""

    means: np.ndarray
    shapes: np.ndarray
    nll: float
    objective: float
    success: bool
    iterations: int
    message: str
    predicted: np.ndarray


@dataclass(frozen=True)
class ClockCompressor:
    """Certified topology-agnostic positive Coxian clock compressor (``Pos-Sens``).

    Maps any ``(mean, shape)`` pair inside the calibrated cone to a strictly
    Metzler ``stages_red``-stage Coxian chain preserving the exact mean while
    controlling both survival and shape-sensitivity error (Theorems 4--5).
    """

    psi: np.ndarray
    stages_red: int
    stages_full: int
    cone_min_shape: float
    cone_max_shape: float
    sup_survival_abs_error: float
    sup_shape_sens_abs_error: float
    calibration_seconds: float

    def clock(self, mean, shape) -> tuple[jax.Array, jax.Array]:
        """Return ``(stage_rates, entry_weights)`` for a positive Coxian clock."""
        return universal_pos_clock(
            mean,
            shape,
            jnp.asarray(self.psi),
            stages_red=self.stages_red,
        )


@dataclass(frozen=True)
class SensitivitySeparationReport:
    """Exact comparison of full vs. symmetry-reduced cycle occupations and derivatives."""

    n_nodes: int
    stages: int
    mean: float
    full_states: int
    reduced_states: int
    canceled_modes: int
    max_occupation_error: float
    max_rate_sensitivity_defect: float
    ts: np.ndarray
    full_occ: np.ndarray
    reduced_occ: np.ndarray
    full_sens: np.ndarray
    reduced_sens: np.ndarray
    full_poles: np.ndarray
    reduced_poles: np.ndarray


class RenewalNetwork:
    """Differentiable finite-state renewal network with competing mixed-Erlang clocks.

    Parameters
    ----------
    n_nodes : int
        Number of observable macro-states ``V``.
    edges : sequence of (int, int)
        Directed edges ``(source, target)`` with indices in ``0 .. V - 1``.
    stages : int, default=16
        Number of Erlang phases ``K`` per competing edge clock.
    width : float, default=0.5
        Gaussian smoothing width used by differentiable moment matching.
    node_names : sequence of str, optional
        Human-readable labels for the ``V`` observable states.
    """

    def __init__(
        self,
        n_nodes: int,
        edges: Sequence[tuple[int, int]],
        *,
        stages: int = 16,
        width: float = 0.5,
        node_names: Sequence[str] | None = None,
    ) -> None:
        if not isinstance(stages, int) or isinstance(stages, bool) or stages < 2:
            raise ValueError("stages must be an integer >= 2")
        self.edges, self.outgoing = network_layout(edges, n_nodes)
        if not self.edges:
            raise ValueError("RenewalNetwork requires at least one directed edge")
        self.n_nodes = int(n_nodes)
        self.stages = int(stages)
        self.width = float(width)
        if node_names is not None:
            names = tuple(str(n) for n in node_names)
            if len(names) != self.n_nodes:
                raise ValueError("node_names length must equal n_nodes")
            self.node_names = names
        else:
            self.node_names = tuple(f"node_{i}" for i in range(self.n_nodes))

    @property
    def n_edges(self) -> int:
        """Number of directed edges ``E``."""
        return len(self.edges)

    @property
    def tensor_state_size(self) -> int:
        """Naive joint tensor state count ``sum_i K**outdegree(i)``."""
        return network_state_size(self.edges, self.n_nodes, self.stages)

    @property
    def compact_state_size(self) -> int:
        """Exact marked-race state count ``sum_i (1 + d_i*(K - 1))`` (Proposition 1)."""
        return compact_network_state_size(self.edges, self.n_nodes, self.stages)

    @property
    def compression_ratio(self) -> float:
        """State compression ratio ``tensor_state_size / compact_state_size``."""
        return self.tensor_state_size / float(self.compact_state_size)

    def __repr__(self) -> str:
        return (
            f"RenewalNetwork(n_nodes={self.n_nodes}, n_edges={self.n_edges}, "
            f"stages={self.stages}, compact_states={self.compact_state_size}, "
            f"tensor_states={self.tensor_state_size})"
        )

    def _solve_single(
        self,
        means: jax.Array,
        logits: jax.Array,
        initial: jax.Array,
        ts: jax.Array,
        *,
        backend: str = "compact",
        rtol: float = 1e-8,
        atol: float = 1e-10,
    ) -> jax.Array:
        if backend == "compact":
            return solve_compact_renewal_network(
                means, logits, self.edges, initial, ts, rtol=rtol, atol=atol
            ).ys
        if backend == "tensor":
            return solve_renewal_network(
                means, logits, self.edges, initial, ts, rtol=rtol, atol=atol
            ).ys
        raise ValueError(f"Unknown backend {backend!r}; expected 'compact' or 'tensor'")

    def predict(
        self,
        means,
        shapes=None,
        initial=None,
        ts=None,
        *,
        logits=None,
        backend: str = "compact",
        rtol: float = 1e-8,
        atol: float = 1e-10,
    ) -> jax.Array:
        """Compute node occupancy trajectories for one or multiple initial preparations.

        Parameters
        ----------
        means : array_like of shape (E,)
            Positive mean waiting times per directed edge.
        shapes : array_like of shape (E,), optional
            Positive inverse squared CV shape parameters (mapped smoothly to stage
            logits via :func:`moment_matched_logits`). Mutually exclusive with ``logits``.
        initial : array_like of shape (V,) or (P, V)
            Initial node occupancy vector or batch of ``P`` preparations.
        ts : array_like of shape (T,)
            Strictly increasing positive observation times.
        logits : array_like of shape (E, K), optional
            Explicit stage-count logits overriding ``shapes``.
        backend : {'compact', 'tensor'}, default='compact'
            Exact marked-race compiler (Proposition 1) or reference ``K**d`` tensor solver.

        Returns
        -------
        jax.Array
            Predicted node occupancies of shape ``(T, V)`` for 1D ``initial`` or
            ``(P, T, V)`` for 2D ``initial``.
        """
        if initial is None or ts is None:
            raise ValueError("initial and ts must be provided")
        if (shapes is None) == (logits is None):
            raise ValueError("Provide exactly one of `shapes` or `logits`")
        means_j = jnp.asarray(means)
        logits_j = (
            moment_matched_logits(shapes, stages=self.stages, width=self.width)
            if logits is None
            else jnp.asarray(logits)
        )
        init_j = jnp.asarray(initial)
        ts_j = jnp.asarray(ts)
        if init_j.ndim == 1:
            return self._solve_single(
                means_j, logits_j, init_j, ts_j, backend=backend, rtol=rtol, atol=atol
            )
        if init_j.ndim == 2:
            return jax.vmap(
                lambda y0: self._solve_single(
                    means_j, logits_j, y0, ts_j, backend=backend, rtol=rtol, atol=atol
                )
            )(init_j)
        raise ValueError("initial must have shape (V,) or (P, V)")

    def jacobian(
        self,
        means,
        shapes,
        initial,
        ts,
        *,
        backend: str = "compact",
        log_space: bool = True,
        rtol: float = 1e-8,
        atol: float = 1e-10,
    ) -> tuple[jax.Array, jax.Array]:
        """Return ``(probabilities, jacobian)`` with respect to ``(means, shapes)``.

        When ``log_space=True`` (default), derivatives are taken with respect to
        ``theta = concat([log(means), log(shapes)])`` of length ``2*E``.
        """
        m_j = jnp.asarray(means)
        k_j = jnp.asarray(shapes)
        e_cnt = self.n_edges

        def _aux(theta):
            if log_space:
                m_cur, k_cur = jnp.exp(theta[:e_cnt]), jnp.exp(theta[e_cnt:])
            else:
                m_cur, k_cur = theta[:e_cnt], theta[e_cnt:]
            probs = self.predict(
                m_cur, k_cur, initial, ts, backend=backend, rtol=rtol, atol=atol
            )
            return probs, probs

        theta0 = jnp.concatenate([jnp.log(m_j), jnp.log(k_j)]) if log_space else jnp.concatenate([m_j, k_j])
        jac, probs = jax.jacrev(_aux, has_aux=True)(theta0)
        return probs, jac

    def nll(
        self,
        means,
        shapes,
        initial,
        ts,
        counts,
        *,
        backend: str = "compact",
        probability_floor: float = 1e-12,
    ) -> jax.Array:
        """Exact count-weighted multinomial snapshot negative log-likelihood."""
        probs = self.predict(means, shapes, initial, ts, backend=backend)
        return multinomial_nll(probs, counts, probability_floor=probability_floor)

    def fit(
        self,
        initial,
        ts,
        counts,
        *,
        init_means=None,
        init_shapes=None,
        l2_reg: float = 0.0,
        mean_bounds: tuple[float, float] = (0.1, 50.0),
        shape_bounds: tuple[float, float] | None = None,
        maxiter: int = 200,
        ftol: float = 1e-11,
        gtol: float = 1e-7,
        backend: str = "compact",
        rtol: float = 1e-8,
        atol: float = 1e-10,
    ) -> FitResult:
        """Fit edge ``(means, shapes)`` to multinomial snapshot counts via L-BFGS-B.

        Parameters
        ----------
        initial : array_like of shape (V,) or (P, V)
            Initial node distribution(s).
        ts : array_like of shape (T,)
            Observation times.
        counts : array_like of shape (T, V) or (P, T, V)
            Observed cell/event counts matching the output shape of :meth:`predict`.
        init_means, init_shapes : array_like of shape (E,), optional
            Starting parameter guesses (defaults: ``means = 2.0``, ``shapes = min(4.0, K-1)``).
        l2_reg : float, default=0.0
            Optional quadratic regularization penalty on ``theta - theta0`` in log space.
        mean_bounds : (float, float), default=(0.1, 50.0)
            Lower and upper bounds on edge mean waiting times.
        shape_bounds : (float, float), optional
            Lower and upper bounds on edge shapes. Defaults to ``(1.5, 0.8 * stages)``.
        maxiter : int, default=200
            Maximum L-BFGS-B iterations.
        """
        e_cnt = self.n_edges
        counts_j = jnp.asarray(counts, dtype=jnp.float64)
        init_j = jnp.asarray(initial, dtype=jnp.float64)
        ts_j = jnp.asarray(ts, dtype=jnp.float64)

        m0 = np.full(e_cnt, 2.0, dtype=float) if init_means is None else np.asarray(init_means, dtype=float)
        k_default = min(4.0, max(1.6, 0.5 * self.stages))
        k0 = np.full(e_cnt, k_default, dtype=float) if init_shapes is None else np.asarray(init_shapes, dtype=float)
        if m0.shape != (e_cnt,) or k0.shape != (e_cnt,):
            raise ValueError(f"init_means and init_shapes must have shape ({e_cnt},)")

        k_lo, k_hi = (1.25, max(1.5, 0.85 * self.stages)) if shape_bounds is None else shape_bounds
        m_lo, m_hi = mean_bounds
        theta0 = np.concatenate([np.log(m0), np.log(k0)])
        theta0_j = jnp.asarray(theta0)
        bounds = [(np.log(m_lo), np.log(m_hi))] * e_cnt + [(np.log(k_lo), np.log(k_hi))] * e_cnt

        def _loss(th):
            probs = self.predict(
                jnp.exp(th[:e_cnt]),
                jnp.exp(th[e_cnt:]),
                init_j,
                ts_j,
                backend=backend,
                rtol=rtol,
                atol=atol,
            )
            val = multinomial_nll(probs, counts_j)
            if l2_reg > 0.0:
                val = val + l2_reg * jnp.sum((th - theta0_j) ** 2)
            return val

        vg = jax.jit(jax.value_and_grad(_loss))

        def _obj(z):
            v, g = vg(jnp.asarray(z))
            return float(v), np.asarray(g, dtype=float)

        res = minimize(
            _obj,
            theta0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol},
        )
        m_hat = np.exp(res.x[:e_cnt])
        k_hat = np.exp(res.x[e_cnt:])
        pred = np.asarray(
            self.predict(m_hat, k_hat, init_j, ts_j, backend=backend, rtol=rtol, atol=atol),
            dtype=float,
        )
        nll_val = float(multinomial_nll(pred, np.asarray(counts_j)))
        return FitResult(
            means=m_hat,
            shapes=k_hat,
            nll=nll_val,
            objective=float(res.fun),
            success=bool(res.success),
            iterations=int(res.nit),
            message=str(res.message),
            predicted=pred,
        )

    def fisher_information(
        self,
        means,
        shapes,
        preparations,
        ts,
        *,
        backend: str = "compact",
        probability_floor: float = 1e-12,
    ) -> np.ndarray:
        """Compute per-cell Fisher information matrices of shape ``(M, 2E, 2E)``.

        Candidates ``M = P * T`` flatten ``(preparation, time)`` in row-major order.
        """
        prep_arr = np.asarray(preparations, dtype=float)
        if prep_arr.ndim == 1:
            prep_arr = prep_arr[None, :]
        probs, jac = self.jacobian(means, shapes, prep_arr, ts, backend=backend, log_space=True)
        p_np = np.asarray(probs, dtype=float).reshape(-1, self.n_nodes)
        j_np = np.asarray(jac, dtype=float).reshape(-1, self.n_nodes, 2 * self.n_edges)
        p_safe = np.maximum(p_np, probability_floor)
        p_safe = p_safe / p_safe.sum(axis=1, keepdims=True)
        # Ensure exact zero row-sum for derivative rows under probability floor
        j_safe = j_np - j_np.mean(axis=1, keepdims=True)
        mats = []
        for row_p, row_j in zip(p_safe, j_safe):
            w = multinomial_score_design(row_p[None, :], row_j[None, :, :], sample_sizes=1.0)
            mats.append(w.T @ w)
        return np.stack(mats, axis=0)

    def optimal_design(
        self,
        means,
        shapes,
        preparations,
        ts,
        budget: int,
        *,
        pilot_information=None,
        pilot_ridge: float = 1e-3,
        interest: str | Sequence[int] = "all",
        scenarios: Sequence[tuple] | None = None,
        backend: str = "compact",
        **kwargs,
    ) -> dict:
        """Compute a scenario-robust A-optimal Fisher allocation over ``(prep, time)`` arms.

        Parameters
        ----------
        interest : {'all', 'means', 'shapes'} or sequence of int, default='all'
            Parameter indices included in the A-optimal inverse-Fisher trace criterion.
        scenarios : sequence of (means, shapes), optional
            Multiple pilot parameter scenarios averaged in the convex objective.
        """
        e_cnt = self.n_edges
        scen_list = [(means, shapes)] if scenarios is None else list(scenarios)
        info = np.stack(
            [self.fisher_information(m, k, preparations, ts, backend=backend) for m, k in scen_list],
            axis=0,
        )
        if pilot_information is None:
            pilot = np.broadcast_to(
                pilot_ridge * np.eye(2 * e_cnt), (len(scen_list), 2 * e_cnt, 2 * e_cnt)
            ).copy()
        else:
            pilot = np.asarray(pilot_information, dtype=float)
            if pilot.ndim == 2:
                pilot = np.broadcast_to(pilot, (len(scen_list),) + pilot.shape).copy()

        if interest == "all":
            idx = list(range(2 * e_cnt))
        elif interest == "means":
            idx = list(range(e_cnt))
        elif interest == "shapes":
            idx = list(range(e_cnt, 2 * e_cnt))
        else:
            idx = list(interest)
        return optimize_fisher_allocation(info, pilot, budget, idx, **kwargs)


class TalbotRenewalNetwork:
    """Stiffness- and stage-count-independent Laplace--Schur--Talbot solver (Prop. 5).

    Operates purely via ``V x V`` node-level resolvent inversions along the
    Weideman (2006) optimal fixed-Talbot contour, supporting arbitrarily stiff
    fast/slow Hyper-Erlang clocks and simultaneous fresh + zero-shot aged forecasts.

    Parameters
    ----------
    routing : array_like of shape (V, V)
        Column-stochastic routing matrix with entry ``R[dst, src] = P(src -> dst)``.
    active_mask : array_like of shape (V,), optional
        Binary mask (``1`` for transient nodes, ``0`` for absorbing sinks).
        Inferred automatically from positive column sums of ``routing`` if omitted.
    n_talbot : int, default=16
        Even number of contour quadrature nodes (``16`` gives ~1e-8 accuracy,
        ``24`` gives ~1e-10 accuracy independent of stiffness ratio).
    """

    def __init__(
        self,
        routing,
        active_mask=None,
        *,
        n_talbot: int = 16,
    ) -> None:
        r_arr = np.asarray(routing, dtype=float)
        if r_arr.ndim != 2 or r_arr.shape[0] != r_arr.shape[1] or r_arr.shape[0] < 1:
            raise ValueError("routing must be a nonempty square (V, V) matrix")
        self.n_nodes = int(r_arr.shape[0])
        self.routing = jnp.asarray(r_arr)
        if active_mask is None:
            self.active_mask = jnp.asarray((r_arr.sum(axis=0) > 0.0).astype(float))
        else:
            self.active_mask = jnp.asarray(active_mask, dtype=float)
        self.n_talbot = int(n_talbot)

    def predict(
        self,
        fast_rates,
        slow_rates,
        fast_weights,
        slow_entry,
        horizons,
        *,
        eval_nodes=None,
        age: float = 0.0,
        return_both_fresh_and_aged: bool = False,
    ):
        """Evaluate exact fresh and/or zero-shot aged node occupancy matrices."""
        return solve_renewal_talbot(
            jnp.asarray(fast_rates),
            jnp.asarray(slow_rates),
            jnp.asarray(fast_weights),
            jnp.asarray(slow_entry),
            self.routing,
            horizons,
            self.active_mask,
            eval_nodes=eval_nodes,
            age=age,
            n_talbot=self.n_talbot,
            return_both_fresh_and_aged=return_both_fresh_and_aged,
        )


def calibrate_clock_compressor(
    *,
    stages_red: int = 8,
    stages_full: int = 16,
    k_min: float = 1.4,
    k_max: float = 7.8,
    maxiter: int = 250,
) -> ClockCompressor:
    """Calibrate a certified universal positive Coxian clock compressor (``Pos-Sens``)."""
    psi, cert = calibrate_universal_pos_clock(
        stages_red=stages_red,
        stages_full=stages_full,
        k_min=k_min,
        k_max=k_max,
        maxiter=maxiter,
    )
    return ClockCompressor(
        psi=np.asarray(psi, dtype=float),
        stages_red=int(cert["stages_red"]),
        stages_full=int(cert["stages_full"]),
        cone_min_shape=float(cert["cone_min_shape"]),
        cone_max_shape=float(cert["cone_max_shape"]),
        sup_survival_abs_error=float(cert["sup_survival_abs_error"]),
        sup_shape_sens_abs_error=float(cert["sup_shape_sens_abs_error"]),
        calibration_seconds=float(cert["calibration_seconds"]),
    )


def sensitivity_separation_demo(
    *,
    n_nodes: int = 3,
    stages: int = 16,
    mean: float = 2.0,
    ts: np.ndarray | None = None,
) -> SensitivitySeparationReport:
    """Reproduce the exact prediction-vs-learning separation on a symmetric Erlang cycle.

    On a symmetric ``V``-node directed cycle with ``K``-stage Erlang clocks of equal
    mean ``m`` (rate ``lambda = K / m``), ``K - 1`` common-mode poles cancel identically
    from the occupation transfer (Theorems 1--2), yielding an exact minimal predictive
    realization of dimension ``(V - 1) * K + 1`` (``33`` for ``V=3, K=16``). Yet a local
    clock-rate perturbation restores every canceled pole (Theorem 3), forcing the
    minimal sensitivity realization back to all ``V * K`` physical states (``48``).
    """
    if n_nodes < 2 or stages < 2 or mean <= 0.0:
        raise ValueError("Require n_nodes >= 2, stages >= 2, and mean > 0")
    dim_full = n_nodes * stages
    rate = float(stages) / float(mean)
    a_full = -rate * np.eye(dim_full)
    for col in range(dim_full):
        a_full[(col + 1) % dim_full, col] += rate
    da_full = a_full.copy()
    da_full[:, stages:] = 0.0  # local log-rate perturbation on node 0

    b_full = np.eye(dim_full)[:, [i * stages for i in range(n_nodes)]]
    c_full = np.kron(np.eye(n_nodes), np.ones((1, stages)))

    contrasts = np.kron(helmert(n_nodes, full=False).T, np.eye(stages))
    w_mat = np.vstack([contrasts.T, np.ones(dim_full)])
    v_mat = np.column_stack([contrasts, np.ones(dim_full) / float(dim_full)])
    c_red = np.column_stack([c_full @ contrasts, np.ones(n_nodes) / float(n_nodes)])
    a_red = w_mat @ a_full @ v_mat
    da_red = w_mat @ da_full @ v_mat
    b_red = w_mat @ b_full

    t_grid = np.linspace(0.0, 7.0, 141) if ts is None else np.asarray(ts, dtype=float)
    pi_unif = np.ones(n_nodes) / float(n_nodes)

    full_occ, red_occ, full_sens, red_sens = [], [], [], []
    max_occ_err = 0.0
    max_sens_err = 0.0
    for t_val in t_grid:
        ef, df = expm_frechet(t_val * a_full, t_val * da_full)
        er, dr = expm_frechet(t_val * a_red, t_val * da_red)
        pf = c_full @ ef @ b_full
        pr = c_red @ er @ b_red
        max_occ_err = max(max_occ_err, float(np.max(np.abs(pf - pr))))
        sf = c_full @ df @ b_full @ pi_unif
        sr = c_red @ dr @ b_red @ pi_unif
        max_sens_err = max(max_sens_err, float(np.max(np.abs(sf - sr))))
        full_occ.append(pf[0, 0])
        red_occ.append(pr[0, 0])
        full_sens.append(sf[0])
        red_sens.append(sr[0])

    return SensitivitySeparationReport(
        n_nodes=n_nodes,
        stages=stages,
        mean=float(mean),
        full_states=dim_full,
        reduced_states=a_red.shape[0],
        canceled_modes=stages - 1,
        max_occupation_error=max_occ_err,
        max_rate_sensitivity_defect=max_sens_err,
        ts=t_grid,
        full_occ=np.asarray(full_occ),
        reduced_occ=np.asarray(red_occ),
        full_sens=np.asarray(full_sens),
        reduced_sens=np.asarray(red_sens),
        full_poles=np.linalg.eigvals(a_full),
        reduced_poles=np.linalg.eigvals(a_red),
    )
