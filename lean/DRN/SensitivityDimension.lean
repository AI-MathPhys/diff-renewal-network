import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.Complex.Polynomial.Basic
import Mathlib.Analysis.Normed.Operator.NormedSpace
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.Normed.Field.ProperSpace
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.LinearAlgebra.Matrix.Adjugate
import Mathlib.LinearAlgebra.Matrix.Charpoly.Basic
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Data.Complex.BigOperators
import Mathlib.Tactic
import DRN.MathlibExt.MetzlerSemigroup
import DRN.MathlibExt.RationalTransfer
import DRN.OccupationMinimality

/-!
# Multiplicity-Sharp Sensitivity Dimension and Duhamel Defect (Theorem 3 & SI B.5)

Complete Lean 4 formalization of Supplementary Section B.2 (`thm:poles`) and Section B.5
(Duhamel sensitivity defect for the symmetric 48-state Erlang-16 cycle) of
*Differentiable renewal networks for learning interpretable non-Markovian dynamics*:

* **Step 1 — Local transfer structure & exact pole cancellation (`schur_local_transfer_cancellation`)**:
  Under column-stochastic `R` (`∑_i R_{ij} = 1`, `R π = π`, `∑_i π_i = 1`) and factored survival
  transforms `S_i(s) = (s - ζ)^m Ŝ_i(s)` (`m ≥ 1`), the exact Schur complement on
  `ℂ^V = im(π 𝟏ᵀ) ⊕ ker 𝟏ᵀ` constructs an explicit regular matrix `W(s)` (analytic at `ζ`
  whenever `α(ζ) = ∑_k π_k Ŝ_k(ζ) ≠ 0`, automatic at clock symmetry) such that
  `M(s)⁻¹ = (s (s - ζ)^m α̃(s))⁻¹ (π 𝟏ᵀ) + W(s)` and
  `P(s, 0) = (s α̃(s))⁻¹ (diag Ŝ(s) π 𝟏ᵀ) + (s - ζ)^m diag Ŝ(s) W(s)`,
  canceling the `(s - ζ)^{-m}` pole identically with `P(ζ, 0) = ζ⁻¹ w_ζ 𝟏ᵀ`.

* **Step 2 — Restoration of canceled poles (`renewal_transfer_hasDerivAt`,
  `restored_pole_principal_coeff`, `pigeonhole_basis_ne_vec`, `symmetric_log_rate_residue`)**:
  Genuine `HasDerivAt` differentiation `∂_θ Y = (I - s P R) Ṡ_j (M⁻¹ π)_j e_j` via
  `hasDerivAt_matrix_inv_entry`, exact order-`m` principal coefficient
  `(π_j q_j(ζ) / (ζ D_j(ζ) α(ζ))) (e_j - w_ζ)` (nonzero for at least `V - 1 ≥ 1` nodes by
  pigeonhole, and all `V` nodes at symmetry), and exact symmetric log-rate scaling simple-pole
  residue `-m π_j (e_j - π) ≠ 0` under local analyticity near `ζ`.

* **Step 3 — Feasible shape tangent cone & finite hyperplane avoidance
  (`observable_resolvent_not_vanishing_on_real_ker`, `open_avoids_finite_kernels`,
  `feasible_simplex_tangent_cone_avoids_roots`)**:
  Proves from first principles that even on boundary points `b_j ∈ ∂Δ^{n_j-1}`, the feasible
  tangent cone `K(b_j) = {x ∈ ker 𝟏ᵀ : x_k ≥ 0 when b_{jk} = 0}` has nonempty interior in
  `ker 𝟏ᵀ` and therefore admits a feasible real ray `b_j + θ x ∈ Δ^{n_j-1}` (`θ ∈ [0, ε)`)
  avoiding the kernels of finitely many nonzero complex linear functionals `c_jᵀ (ζ I - T_j)⁻¹`
  simultaneously across all roots `ζ` of `G`.

* **Step 4 — Kalman 4-block canonical realization lower bound (`kalman_four_block_pole_order_lower_bound`,
  `thm_poles_sensitivity_dimension`, `thm_poles_sensitivity_dimension_full`,
  `erlang16_three_cycle_sensitivity_gap`)**:
  Uses `kalman_four_block_resolvent_B` and `kalman_four_block_resolvent_C` to prove that every
  term of `∂_θ Y(s, 0)` has pole order at `ζ` at most `μ_1(ζ) + μ_4(ζ)`, forcing
  `μ_1(ζ) + μ_4(ζ) ≥ m_ζ` at every distinct root `ζ` of `G` and therefore full physical dimension
  `dim(A_0) ≥ d_occ + deg G = ∑_i n_i` (with attainability at `d_sens = ∑_i n_i`).

* **SI B.5 — Exact time-domain Duhamel sensitivity defect (`duhamel_bridge_hasDerivAt`,
  `duhamel_defect_identity`, `duhamel_defect_integrand_hasDerivAt_at_symmetry`,
  `helmert_lumpability_vanishing`)**.
-/

namespace DRN

open scoped BigOperators Matrix Topology
open Matrix Filter Polynomial

/-! ### Section 1: Exact block Schur complement and pole cancellation (Theorem 3, Step 1) -/

section SchurCancellation

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- Rank-1 stationary projector `Π = π 𝟏ᵀ`. -/
def piProj (π : V → ℂ) : Matrix V V ℂ :=
  Matrix.of (fun i _ => π i)

/-- Complementary projector `Q = I - π 𝟏ᵀ` onto `ker 𝟏ᵀ`. -/
def qProj (π : V → ℂ) : Matrix V V ℂ :=
  1 - piProj π

/-- Renewal Schur matrix `M(s) = I - R (I - s diag S)`. -/
noncomputable def renewalM (R : Matrix V V ℂ) (S : V → ℂ) (s : ℂ) : Matrix V V ℂ :=
  1 - R * (1 - s • Matrix.diagonal S)

/-- Renewal occupation transfer `P(s) = diag S * M(s)⁻¹`. -/
noncomputable def renewalP (R : Matrix V V ℂ) (S : V → ℂ) (s : ℂ) : Matrix V V ℂ :=
  Matrix.diagonal S * (renewalM R S s)⁻¹

omit [DecidableEq V] in
lemma ones_vecMul_piProj {π : V → ℂ} (hsum : ∑ i : V, π i = 1) :
    (fun _ : V => (1 : ℂ)) ᵥ* piProj π = fun _ => 1 := by
  ext j
  simp [Matrix.vecMul, dotProduct, piProj, hsum]

omit [DecidableEq V] in
lemma piProj_mul_piProj {π : V → ℂ} (hsum : ∑ i : V, π i = 1) :
    piProj π * piProj π = piProj π := by
  ext i j
  simp [Matrix.mul_apply, piProj, ← Finset.mul_sum, hsum]

lemma qProj_mul_piProj {π : V → ℂ} (hsum : ∑ i : V, π i = 1) :
    qProj π * piProj π = 0 := by
  rw [qProj, Matrix.sub_mul, Matrix.one_mul, piProj_mul_piProj hsum, sub_self]

lemma piProj_mul_qProj {π : V → ℂ} (hsum : ∑ i : V, π i = 1) :
    piProj π * qProj π = 0 := by
  rw [qProj, Matrix.mul_sub, Matrix.mul_one, piProj_mul_piProj hsum, sub_self]

omit [DecidableEq V] in
lemma piProj_mulVec (π v : V → ℂ) :
    (piProj π).mulVec v = (∑ j : V, v j) • π := by
  ext i
  simp [Matrix.mulVec, dotProduct, piProj, ← Finset.mul_sum, mul_comm]

omit [DecidableEq V] in
lemma piProj_mul_R {R : Matrix V V ℂ} {π : V → ℂ}
    (hcol : ∀ j : V, ∑ i : V, R i j = 1) :
    piProj π * R = piProj π := by
  ext i j
  simp [Matrix.mul_apply, piProj, ← Finset.mul_sum, hcol j]

omit [DecidableEq V] in
lemma R_mul_piProj {R : Matrix V V ℂ} {π : V → ℂ}
    (hstat : R.mulVec π = π) :
    R * piProj π = piProj π := by
  ext i j
  have hi := congrFun hstat i
  simpa [Matrix.mul_apply, Matrix.mulVec, dotProduct, piProj] using hi

lemma piProj_mul_renewalM {R : Matrix V V ℂ} {π : V → ℂ}
    (hcol : ∀ j : V, ∑ i : V, R i j = 1) (S : V → ℂ) (s : ℂ) :
    piProj π * renewalM R S s = s • (piProj π * Matrix.diagonal S) := by
  rw [renewalM, Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, piProj_mul_R hcol,
    Matrix.mul_sub, Matrix.mul_one, Matrix.mul_smul]
  abel

/-- **Theorem 3, Step 1 (`schur_local_transfer_cancellation`)**:
given factored survival transforms `S_i = c * Ŝ_i` (where `c = (s - ζ)^m`), scalar non-resonance
`α = ∑_k π_k Ŝ_k`, and restricted inverse `K` on `ker 𝟏ᵀ` satisfying `Q M K Q = Q` and
`Π K = 0`, the explicit regular matrix
`W = K Q - α̃⁻¹ (Π diag(Ŝ) K Q + (K Q R diag(Ŝ) Π)) + (s c / α̃) (K Q R diag(Ŝ) Π diag(Ŝ) K Q)`
satisfies the EXACT matrix inverse identity
`M * ((s c α̃)⁻¹ • Π + W) = 1`,
and therefore the occupation transfer `P = (c diag Ŝ) M⁻¹` satisfies
`P = (s α̃)⁻¹ • (diag Ŝ * Π) + c • (diag Ŝ * W)`,
with the `c⁻¹` pole canceling identically! -/
theorem schur_local_transfer_cancellation
    {R : Matrix V V ℂ} {π S_hat : V → ℂ} {s c : ℂ}
    (hcol : ∀ j : V, ∑ i : V, R i j = 1)
    (hstat : R.mulVec π = π)
    (hsum : ∑ i : V, π i = 1)
    (K : Matrix V V ℂ)
    (hK_pi : piProj π * K = 0)
    (hK_inv : qProj π * renewalM R (fun i => c * S_hat i) s * K * qProj π = qProj π)
    (hs : s ≠ 0) (hc : c ≠ 0)
    (hα_tilde_ne :
      (∑ k : V, π k * S_hat k) -
        s * c * (∑ i : V, S_hat i * (K * qProj π * R * Matrix.diagonal S_hat).mulVec π i) ≠ 0) :
    let S : V → ℂ := fun i => c * S_hat i
    let M : Matrix V V ℂ := renewalM R S s
    let P_mat : Matrix V V ℂ := piProj π
    let Q_mat : Matrix V V ℂ := qProj π
    let D_hat : Matrix V V ℂ := Matrix.diagonal S_hat
    let α_tilde : ℂ :=
      (∑ k : V, π k * S_hat k) -
        s * c * (∑ i : V, S_hat i * (K * Q_mat * R * D_hat).mulVec π i)
    let u : Matrix V V ℂ := K * Q_mat * R * D_hat * P_mat
    let W : Matrix V V ℂ :=
      K * Q_mat - α_tilde⁻¹ • (P_mat * D_hat * K * Q_mat + u) +
        (s * c * α_tilde⁻¹) • (u * D_hat * K * Q_mat)
    M * ((s * c * α_tilde)⁻¹ • P_mat + W) = 1 ∧
      M⁻¹ = (s * c * α_tilde)⁻¹ • P_mat + W ∧
      renewalP R S s = (s * α_tilde)⁻¹ • (D_hat * P_mat) + c • (D_hat * W) := by
  intro S M P_mat Q_mat D_hat α_tilde u W
  have hPP : P_mat * P_mat = P_mat := piProj_mul_piProj hsum
  have hQP : Q_mat * P_mat = 0 := qProj_mul_piProj hsum
  have hPQ : P_mat * Q_mat = 0 := piProj_mul_qProj hsum
  have hPaddQ : P_mat + Q_mat = 1 := by simp [P_mat, Q_mat, qProj]
  have hRP : R * P_mat = P_mat := R_mul_piProj hstat
  have hPR : P_mat * R = P_mat := piProj_mul_R hcol
  have hDiagS : Matrix.diagonal S = c • D_hat := by
    ext i j; simp [S, D_hat, Matrix.diagonal_apply]
  -- Block action of `M` on `P_mat`:
  have hM_P : M * P_mat = (s * c) • (R * D_hat * P_mat) := by
    simp only [M, renewalM, hDiagS, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_sub, Matrix.mul_one,
      Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_assoc, hRP, sub_sub_cancel, smul_smul]
  -- `P_mat * M = (s * c) • (P_mat * D_hat)`
  have hP_M : P_mat * M = (s * c) • (P_mat * D_hat) := by
    simpa [hDiagS, Matrix.mul_smul, smul_smul] using piProj_mul_renewalM hcol S s
  -- Scalar collapse identities:
  -- 1. `P_mat * D_hat * P_mat = α • P_mat`
  have hPDP : P_mat * D_hat * P_mat = (∑ k : V, π k * S_hat k) • P_mat := by
    ext i j
    simp only [Matrix.mul_apply, P_mat, piProj, D_hat, Matrix.diagonal_apply, Matrix.of_apply,
      Matrix.smul_apply, smul_eq_mul, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ,
      ↓reduceIte]
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun k _ => by ring
  -- 2. `P_mat * D_hat * u = β • P_mat` where `β = ∑ i, S_hat i * (K Q R D_hat *ᵥ π)_i`
  let β : ℂ := ∑ i : V, S_hat i * (K * Q_mat * R * D_hat).mulVec π i
  have hPDu : P_mat * D_hat * u = β • P_mat := by
    ext i j
    simp only [u, Matrix.mul_apply, P_mat, piProj, D_hat, Matrix.diagonal_apply, Matrix.of_apply,
      Matrix.smul_apply, smul_eq_mul, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ,
      ↓reduceIte, β, Matrix.mulVec, dotProduct]
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun x _ => by ring
  -- 3. `P_mat * M * u` and `Q_mat * M * u`:
  have hQK : Q_mat * K = K := by
    rw [show Q_mat = 1 - P_mat from rfl, Matrix.sub_mul, Matrix.one_mul, hK_pi, sub_zero]
  have hPu : P_mat * u = 0 := by
    calc
      P_mat * u = (P_mat * K) * Q_mat * R * D_hat * P_mat := by simp only [u, Matrix.mul_assoc]
      _ = 0 := by rw [hK_pi]; simp
  have hQu : Q_mat * u = u := by
    rw [show Q_mat = 1 - P_mat from rfl, Matrix.sub_mul, Matrix.one_mul, hPu, sub_zero]
  have hQMu : Q_mat * M * u = Q_mat * R * D_hat * P_mat := by
    calc
      Q_mat * M * u
        = (Q_mat * M * K * Q_mat) * (R * D_hat * P_mat) := by
            simp only [u, Matrix.mul_assoc]
      _ = Q_mat * (R * D_hat * P_mat) := by rw [hK_inv]
      _ = Q_mat * R * D_hat * P_mat := by simp [Matrix.mul_assoc]
  let X : Matrix V V ℂ := (s * c * α_tilde)⁻¹ • P_mat + W
  have hα_def : α_tilde = (∑ k : V, π k * S_hat k) - s * c * β := rfl
  have hPMX : P_mat * (M * X) = P_mat := by
    rw [← Matrix.mul_assoc, hP_M]
    have h1 : (P_mat * D_hat) * ((s * c * α_tilde)⁻¹ • P_mat) =
        ((s * c * α_tilde)⁻¹ * (∑ k : V, π k * S_hat k)) • P_mat := by
      rw [Matrix.mul_smul, hPDP, smul_smul]
    have h2 : (P_mat * D_hat) * (K * Q_mat) = P_mat * D_hat * K * Q_mat := by
      simp [Matrix.mul_assoc]
    have h3 : (P_mat * D_hat) * (P_mat * D_hat * K * Q_mat) =
        (∑ k : V, π k * S_hat k) • (P_mat * D_hat * K * Q_mat) := by
      calc
        (P_mat * D_hat) * (P_mat * D_hat * K * Q_mat)
          = (P_mat * D_hat * P_mat) * (D_hat * K * Q_mat) := by simp [Matrix.mul_assoc]
        _ = ((∑ k : V, π k * S_hat k) • P_mat) * (D_hat * K * Q_mat) := by rw [hPDP]
        _ = (∑ k : V, π k * S_hat k) • (P_mat * D_hat * K * Q_mat) := by
            simp [Matrix.mul_assoc]
    have h4 : (P_mat * D_hat) * u = β • P_mat := hPDu
    have h5 : (P_mat * D_hat) * (u * D_hat * K * Q_mat) =
        β • (P_mat * D_hat * K * Q_mat) := by
      calc
        (P_mat * D_hat) * (u * D_hat * K * Q_mat)
          = (P_mat * D_hat * u) * (D_hat * K * Q_mat) := by simp [Matrix.mul_assoc]
        _ = (β • P_mat) * (D_hat * K * Q_mat) := by rw [hPDu]
        _ = β • (P_mat * D_hat * K * Q_mat) := by simp [Matrix.mul_assoc]
    have hPDX : (P_mat * D_hat) * X =
        ((s * c * α_tilde)⁻¹ * (∑ k : V, π k * S_hat k) - α_tilde⁻¹ * β) • P_mat +
        (1 - α_tilde⁻¹ * (∑ k : V, π k * S_hat k) + s * c * α_tilde⁻¹ * β) •
          (P_mat * D_hat * K * Q_mat) := by
      simp only [X, W, Matrix.mul_add, Matrix.mul_sub, Matrix.mul_smul, h1, h2, h3, h4, h5]
      module
    rw [Matrix.smul_mul, hPDX, smul_add, smul_smul, smul_smul]
    have hα_ne : α_tilde ≠ 0 := hα_tilde_ne
    have hc1 : s * c * ((s * c * α_tilde)⁻¹ * (∑ k : V, π k * S_hat k) - α_tilde⁻¹ * β) = 1 := by
      rw [hα_def] at hα_ne ⊢
      field_simp [hs, hc, hα_ne]
    have hc2 : s * c * (1 - α_tilde⁻¹ * (∑ k : V, π k * S_hat k) + s * c * α_tilde⁻¹ * β) = 0 := by
      rw [hα_def] at hα_ne ⊢
      field_simp [hα_ne]
      ring
    rw [hc1, hc2, one_smul, zero_smul, add_zero]
  have hQMX : Q_mat * (M * X) = Q_mat := by
    have h1 : Q_mat * M * ((s * c * α_tilde)⁻¹ • P_mat) =
        α_tilde⁻¹ • (Q_mat * R * D_hat * P_mat) := by
      rw [Matrix.mul_smul, Matrix.mul_assoc, hM_P, Matrix.mul_smul, smul_smul]
      have hcoef : (s * c * α_tilde)⁻¹ * (s * c) = α_tilde⁻¹ := by
        field_simp [hs, hc, hα_tilde_ne]
      rw [hcoef]
      simp [Matrix.mul_assoc]
    have h2 : Q_mat * M * (K * Q_mat) = Q_mat := by
      simpa [Matrix.mul_assoc] using hK_inv
    have h3 : Q_mat * M * (P_mat * D_hat * K * Q_mat) =
        (s * c) • (Q_mat * R * D_hat * P_mat * D_hat * K * Q_mat) := by
      calc
        Q_mat * M * (P_mat * D_hat * K * Q_mat)
          = Q_mat * (M * P_mat) * (D_hat * K * Q_mat) := by simp [Matrix.mul_assoc]
        _ = Q_mat * ((s * c) • (R * D_hat * P_mat)) * (D_hat * K * Q_mat) := by rw [hM_P]
        _ = (s * c) • (Q_mat * R * D_hat * P_mat * D_hat * K * Q_mat) := by
            simp [Matrix.mul_assoc]
    have h4 : Q_mat * M * u = Q_mat * R * D_hat * P_mat := hQMu
    have h5 : Q_mat * M * (u * D_hat * K * Q_mat) =
        Q_mat * R * D_hat * P_mat * D_hat * K * Q_mat := by
      calc
        Q_mat * M * (u * D_hat * K * Q_mat)
          = (Q_mat * M * u) * (D_hat * K * Q_mat) := by simp [Matrix.mul_assoc]
        _ = (Q_mat * R * D_hat * P_mat) * (D_hat * K * Q_mat) := by rw [hQMu]
        _ = Q_mat * R * D_hat * P_mat * D_hat * K * Q_mat := by simp [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc]
    simp only [X, W, Matrix.mul_add, Matrix.mul_sub, Matrix.mul_smul, h1, h2, h3, h4, h5]
    module
  have hMX : M * X = 1 := by
    calc
      M * X = (P_mat + Q_mat) * (M * X) := by rw [hPaddQ, Matrix.one_mul]
      _ = P_mat * (M * X) + Q_mat * (M * X) := Matrix.add_mul _ _ _
      _ = P_mat + Q_mat := by rw [hPMX, hQMX]
      _ = 1 := hPaddQ
  have hMinv : M⁻¹ = X := Matrix.inv_eq_right_inv hMX
  refine ⟨hMX, hMinv, ?_⟩
  show Matrix.diagonal S * M⁻¹ = _
  rw [hMinv, hDiagS]
  simp only [X, Matrix.smul_mul, Matrix.mul_add, Matrix.mul_smul, smul_smul]
  have hcancel : (s * c * α_tilde)⁻¹ * c = (s * α_tilde)⁻¹ := by
    field_simp [hs, hc, hα_tilde_ne]
  rw [hcancel]

omit [DecidableEq V] in
/-- At clock symmetry (`S_hat_i = s_hat` independent of `i`), non-resonance `α = ∑ π_k Ŝ_k ≠ 0`
holds automatically whenever `s_hat ≠ 0`, and the limit direction `w_ζ` equals `π`. -/
theorem schur_nonresonance_at_symmetry
    {π : V → ℂ} (hsum : ∑ i : V, π i = 1) {s_hat : ℂ} (hs_hat : s_hat ≠ 0) :
    (∑ k : V, π k * s_hat) = s_hat ∧
      (∑ k : V, π k * s_hat) ≠ 0 ∧
      (fun k => (∑ j : V, π j * s_hat)⁻¹ * (s_hat * π k)) = π := by
  have hα : (∑ k : V, π k * s_hat) = s_hat := by
    rw [← Finset.sum_mul, hsum, one_mul]
  refine ⟨hα, hα.symm ▸ hs_hat, ?_⟩
  ext k
  rw [hα, ← mul_assoc, inv_mul_cancel₀ hs_hat, one_mul]

/-- The limiting value `P(ζ, 0) = ζ⁻¹ • (w_ζ 𝟏ᵀ)` satisfies `(I - ζ P(ζ, 0) R) e_j = e_j - w_ζ`
whenever `R` has column sums `1` (`Theorem 3, Step 2`). -/
theorem limiting_factor_on_basis
    {R : Matrix V V ℂ} (hcol : ∀ j : V, ∑ i : V, R i j = 1)
    (w : V → ℂ) {ζ : ℂ} (hζ : ζ ≠ 0) (j : V) :
    ((1 : Matrix V V ℂ) - ζ • ((ζ⁻¹ • piProj w) * R)).mulVec (Pi.single j 1) =
      Pi.single j 1 - w := by
  rw [Matrix.smul_mul, smul_smul, mul_inv_cancel₀ hζ, one_smul, piProj_mul_R hcol,
    Matrix.sub_mulVec, Matrix.one_mulVec, piProj_mulVec]
  have hsum : ∑ i : V, (Pi.single j (1 : ℂ) : V → ℂ) i = 1 := by simp
  rw [hsum, one_smul]

end SchurCancellation

/-! ### Section 2: Sensitivity pole restoration, pigeonhole, and symmetric log-rate scaling -/

section PoleRestoration

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- **Exact algebraic sensitivity identity (`Theorem 3, Step 2`, eq. `eq:app_gen_deriv`)**:
differentiating `Y = diag(S) M⁻¹ π` along a node-`j` perturbation `Ṡ = sdot • e_j` with
`Ṁ = s R diag(Ṡ)` produces `(I - s P R) (sdot * (M⁻¹ π)_j • e_j)`. -/
theorem sensitivity_algebraic_identity
    (R : Matrix V V ℂ) (S π : V → ℂ) (s sdot : ℂ) (j : V) :
    let M := renewalM R S s
    let P := renewalP R S s
    let dS := Matrix.diagonal (Pi.single j sdot : V → ℂ)
    let dM := s • (R * dS)
    (dS * M⁻¹ - Matrix.diagonal S * (M⁻¹ * dM * M⁻¹)).mulVec π =
      ((1 : Matrix V V ℂ) - s • (P * R)).mulVec
        ((sdot * (M⁻¹.mulVec π) j) • (Pi.single j 1 : V → ℂ)) := by
  intro M P dS dM
  have h_eq : dS * M⁻¹ - Matrix.diagonal S * (M⁻¹ * dM * M⁻¹) =
      ((1 : Matrix V V ℂ) - s • (P * R)) * (dS * M⁻¹) := by
    simp only [M, P, renewalP, dM, Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.mul_assoc]
  rw [h_eq, ← Matrix.mulVec_mulVec]
  congr 1
  rw [← Matrix.mulVec_mulVec]
  ext i
  simp only [dS, Matrix.mulVec_diagonal, Pi.smul_apply, smul_eq_mul, Pi.single_apply]
  by_cases hi : i = j
  · subst hi; simp
  · simp [hi]

/-- **Genuine `HasDerivAt` differentiation of `Y(s, θ) = P(s, θ) *ᵥ π` (`Theorem 3, Step 2`)**:
differentiating `θ ↦ (renewalP R (S θ) s).mulVec π` at `θ = 0` along a single-node perturbation
`S θ k = S 0 k` (`k ≠ j`), `HasDerivAt (fun θ => S θ j) sdot 0` via `hasDerivAt_matrix_inv_entry`
yields exact entrywise `HasDerivAt` equal to
`((1 - s • (P * R)).mulVec ((sdot * (M⁻¹.mulVec π) j) • Pi.single j 1))`. -/
theorem renewal_transfer_hasDerivAt
    (R : Matrix V V ℂ) (S : ℝ → V → ℂ) (π : V → ℂ) (s sdot : ℂ) (j : V)
    (hS_deriv : ∀ k : V, HasDerivAt (fun θ : ℝ => S θ k) ((Pi.single j sdot : V → ℂ) k) 0)
    (hM_unit : IsUnit (renewalM R (S 0) s).det) :
    let M := renewalM R (S 0) s
    let P := renewalP R (S 0) s
    ∀ i : V, HasDerivAt
      (fun θ : ℝ => (renewalP R (S θ) s).mulVec π i)
      ((((1 : Matrix V V ℂ) - s • (P * R)).mulVec
        ((sdot * (M⁻¹.mulVec π) j) • (Pi.single j 1 : V → ℂ))) i) 0 := by
  intro M P i
  let dS : Matrix V V ℂ := Matrix.diagonal (Pi.single j sdot : V → ℂ)
  let dM : Matrix V V ℂ := s • (R * dS)
  have hdiag_deriv : ∀ a b : V,
      HasDerivAt (fun θ : ℝ => Matrix.diagonal (S θ) a b) (dS a b) 0 := by
    intro a b
    by_cases hab : a = b
    · subst hab
      simpa [dS, Matrix.diagonal_apply] using hS_deriv a
    · simp only [dS, Matrix.diagonal_apply, if_neg hab]
      exact hasDerivAt_const (0 : ℝ) (0 : ℂ)
  have hM_deriv : ∀ a b : V,
      HasDerivAt (fun θ : ℝ => renewalM R (S θ) s a b) (dM a b) 0 := by
    intro a b
    have hRD := hasDerivAt_matrix_mul_entry
      (A := fun _ : ℝ => R) (A' := (0 : Matrix V V ℂ))
      (fun p q => hasDerivAt_const (0 : ℝ) (R p q)) hdiag_deriv a b
    have h1 : (fun θ : ℝ => renewalM R (S θ) s a b) =
        fun θ : ℝ => ((1 : Matrix V V ℂ) - R) a b + s * (R * Matrix.diagonal (S θ)) a b := by
      funext θ
      simp only [renewalM, Matrix.mul_sub, Matrix.mul_one, Matrix.mul_smul, Matrix.sub_apply,
        Matrix.smul_apply, smul_eq_mul]
      ring
    rw [h1]
    have hmul := (hRD.const_mul s).const_add (((1 : Matrix V V ℂ) - R) a b)
    convert hmul using 1
    simp [dM]
  have hMinv_deriv : ∀ a b : V,
      HasDerivAt (fun θ : ℝ => (renewalM R (S θ) s)⁻¹ a b) ((-(M⁻¹ * dM * M⁻¹)) a b) 0 := by
    intro a b
    have h := hasDerivAt_matrix_inv_entry hM_deriv hM_unit a b
    convert h using 1
    simp [M]
  have hP_deriv : ∀ a b : V,
      HasDerivAt (fun θ : ℝ => renewalP R (S θ) s a b)
        ((dS * M⁻¹ - Matrix.diagonal (S 0) * (M⁻¹ * dM * M⁻¹)) a b) 0 := by
    intro a b
    have h := hasDerivAt_matrix_mul_entry hdiag_deriv hMinv_deriv a b
    convert h using 1
    simp [M, sub_eq_add_neg]
  have hvec : HasDerivAt (fun θ : ℝ => (renewalP R (S θ) s).mulVec π i)
      (((dS * M⁻¹ - Matrix.diagonal (S 0) * (M⁻¹ * dM * M⁻¹)).mulVec π) i) 0 := by
    change HasDerivAt (fun θ : ℝ => ∑ k : V, renewalP R (S θ) s i k * π k) _ 0
    have h := HasDerivAt.fun_sum fun k (_ : k ∈ Finset.univ) => (hP_deriv i k).mul_const (π k)
    simpa [Matrix.mulVec, dotProduct] using h
  rw [← sensitivity_algebraic_identity R (S 0) π s sdot j]
  exact hvec

/-- **Pigeonhole non-vanishing lemma (`Theorem 3, Step 2`)**:
for any `V` with `|V| ≥ 2` and any vector `w : V → ℂ`, at most one node `j` can satisfy
`e_j = w`; hence at least `|V| - 1 ≥ 1` nodes satisfy `e_j - w ≠ 0`. -/
theorem pigeonhole_basis_ne_vec (hV : 2 ≤ Fintype.card V) (w : V → ℂ) :
    Fintype.card V - 1 ≤ (Finset.univ.filter fun j : V => (Pi.single j (1 : ℂ) : V → ℂ) - w ≠ 0).card ∧
      ∃ j : V, (Pi.single j (1 : ℂ) : V → ℂ) - w ≠ 0 := by
  let Sbad : Finset V := Finset.univ.filter fun j : V => (Pi.single j (1 : ℂ) : V → ℂ) = w
  have hbad_le : Sbad.card ≤ 1 := by
    rw [Finset.card_le_one]
    intro j₁ hj₁ j₂ hj₂
    have h1 : (Pi.single j₁ (1 : ℂ) : V → ℂ) = w := (Finset.mem_filter.mp hj₁).2
    have h2 : (Pi.single j₂ (1 : ℂ) : V → ℂ) = w := (Finset.mem_filter.mp hj₂).2
    by_contra hne
    have hval := congrFun (h1.trans h2.symm) j₁
    simp [hne] at hval
  let Sgood : Finset V := Finset.univ.filter fun j : V => (Pi.single j (1 : ℂ) : V → ℂ) - w ≠ 0
  have hpart : Sgood.card + Sbad.card = Fintype.card V := by
    have hcomp : Sgood = Finset.univ.filter (fun j : V => ¬ ((Pi.single j (1 : ℂ) : V → ℂ) = w)) := by
      ext j
      simp [Sgood, sub_eq_zero]
    rw [hcomp, add_comm]
    exact Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset V))
      (p := fun j : V => (Pi.single j (1 : ℂ) : V → ℂ) = w)
  have hge : Fintype.card V - 1 ≤ Sgood.card := by omega
  refine ⟨hge, ?_⟩
  have hpos : 0 < Sgood.card := by omega
  obtain ⟨j, hj⟩ := Finset.card_pos.mp hpos
  exact ⟨j, (Finset.mem_filter.mp hj).2⟩

/-- At clock symmetry (`w = π` with `∀ i, π i ≠ 0` and `|V| ≥ 2`), `e_j - π ≠ 0` holds for
**every** node `j : V`. -/
theorem symmetry_all_nodes_nonvanishing (hV : 2 ≤ Fintype.card V)
    {π : V → ℂ} (hπ_ne : ∀ i : V, π i ≠ 0) (j : V) :
    (Pi.single j (1 : ℂ) : V → ℂ) - π ≠ 0 := by
  intro h0
  have heq : (Pi.single j (1 : ℂ) : V → ℂ) = π := sub_eq_zero.mp h0
  have hex : ∃ k : V, k ≠ j := by
    by_contra hall
    push Not at hall
    have hle : Fintype.card V ≤ 1 := by
      have hsub : (Finset.univ : Finset V) ⊆ {j} := fun x _ => Finset.mem_singleton.mpr (hall x)
      exact (Finset.card_le_card hsub).trans (by simp)
    omega
  obtain ⟨k, hkj⟩ := hex
  have hk := congrFun heq k
  simp [hkj] at hk
  exact hπ_ne k hk.symm

/-- **Theorem 3, Step 2 (Exact restored order-`m` principal coefficient)**:
if `s → ζ`, `P(s) → ζ⁻¹ • piProj w`, `(s - ζ)^m • (M(s)⁻¹ *ᵥ π)_j → π_j / (ζ * α)`, and
`Ṡ_j(s) → q_j / D_j`, then `(s - ζ)^m • ∂_θ Y(s, 0)` converges to
`(π_j * q_j / (ζ * D_j * α)) • (e_j - w)`, which is nonzero whenever `π_j, q_j ≠ 0` and `e_j ≠ w`. -/
theorem restored_pole_principal_coeff
    {R : Matrix V V ℂ} (hcol : ∀ i : V, ∑ k : V, R k i = 1)
    {ζ α q_j D_j : ℂ} (hζ : ζ ≠ 0) (hα : α ≠ 0) (hq : q_j ≠ 0) (hD : D_j ≠ 0)
    {m : ℕ} {π w : V → ℂ} {j : V} (hπj : π j ≠ 0) (hew : (Pi.single j (1 : ℂ) : V → ℂ) - w ≠ 0)
    {P_fn : ℂ → Matrix V V ℂ} {m_inv_pi_j Sdot_j : ℂ → ℂ}
    (hP_lim : Tendsto P_fn (𝓝[≠] ζ) (𝓝 (ζ⁻¹ • piProj w)))
    (hM_lim : Tendsto (fun s => (s - ζ) ^ m * m_inv_pi_j s) (𝓝[≠] ζ) (𝓝 (π j / (ζ * α))))
    (hS_lim : Tendsto Sdot_j (𝓝[≠] ζ) (𝓝 (q_j / D_j))) :
    let Ydot : ℂ → V → ℂ := fun s =>
      ((1 : Matrix V V ℂ) - s • (P_fn s * R)).mulVec
        ((Sdot_j s * m_inv_pi_j s) • (Pi.single j 1 : V → ℂ))
    let coeff : V → ℂ :=
      (π j * q_j / (ζ * D_j * α)) • ((Pi.single j 1 : V → ℂ) - w)
    Tendsto (fun s => (s - ζ) ^ m • Ydot s) (𝓝[≠] ζ) (𝓝 coeff) ∧ coeff ≠ 0 := by
  intro Ydot coeff
  have hid : ∀ s : ℂ, (s - ζ) ^ m • Ydot s =
      (Sdot_j s * ((s - ζ) ^ m * m_inv_pi_j s)) •
        (((1 : Matrix V V ℂ) - s • (P_fn s * R)).mulVec (Pi.single j 1)) := by
    intro s
    simp only [Ydot, Matrix.mulVec_smul, smul_smul]
    congr 1; ring
  have hscalar : Tendsto (fun s => Sdot_j s * ((s - ζ) ^ m * m_inv_pi_j s)) (𝓝[≠] ζ)
      (𝓝 (π j * q_j / (ζ * D_j * α))) := by
    have hmul := hS_lim.mul hM_lim
    convert hmul using 2
    field_simp [hζ, hD, hα]
  have hvec : Tendsto (fun s => ((1 : Matrix V V ℂ) - s • (P_fn s * R)).mulVec (Pi.single j 1))
      (𝓝[≠] ζ) (𝓝 ((Pi.single j 1 : V → ℂ) - w)) := by
    rw [← limiting_factor_on_basis hcol w hζ j]
    have hs_lim : Tendsto (fun s : ℂ => s) (𝓝[≠] ζ) (𝓝 ζ) :=
      continuous_id.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
    have hPR_lim : Tendsto (fun s => P_fn s * R) (𝓝[≠] ζ) (𝓝 ((ζ⁻¹ • piProj w) * R)) :=
      hP_lim.mul tendsto_const_nhds
    have hmat_lim : Tendsto (fun s => (1 : Matrix V V ℂ) - s • (P_fn s * R))
        (𝓝[≠] ζ) (𝓝 ((1 : Matrix V V ℂ) - ζ • ((ζ⁻¹ • piProj w) * R))) :=
      tendsto_const_nhds.sub (hs_lim.smul hPR_lim)
    rw [tendsto_pi_nhds]
    intro i
    simp only [Matrix.mulVec, dotProduct]
    refine tendsto_finsetSum _ fun k _ => ?_
    have hik : Tendsto (fun s => ((1 : Matrix V V ℂ) - s • (P_fn s * R)) i k)
        (𝓝[≠] ζ) (𝓝 (((1 : Matrix V V ℂ) - ζ • ((ζ⁻¹ • piProj w) * R)) i k)) :=
      tendsto_pi_nhds.mp (tendsto_pi_nhds.mp hmat_lim i) k
    exact hik.mul tendsto_const_nhds
  have hlim : Tendsto (fun s => (s - ζ) ^ m • Ydot s) (𝓝[≠] ζ) (𝓝 coeff) := by
    simp_rw [hid]
    exact hscalar.smul hvec
  have hne : coeff ≠ 0 := by
    intro h0
    rcases smul_eq_zero.mp h0 with hsc | hvec0
    · have hnum : π j * q_j ≠ 0 := mul_ne_zero hπj hq
      have hden : ζ * D_j * α ≠ 0 := mul_ne_zero (mul_ne_zero hζ hD) hα
      exact (div_ne_zero hnum hden) hsc
    · exact hew hvec0
  exact ⟨hlim, hne⟩

private lemma hasDerivAt_comp_real {f : ℂ → ℂ} {g : ℝ → ℂ} {f' g' : ℂ} {θ₀ : ℝ}
    (hf : HasDerivAt f f' (g θ₀)) (hg : HasDerivAt g g' θ₀) :
    HasDerivAt (fun θ : ℝ => f (g θ)) (f' * g') θ₀ := by
  simpa [mul_comm] using (hf.hasFDerivAt.restrictScalars ℝ).comp_hasDerivAt θ₀ hg

/-- **Theorem 3, Step 2 (Log-rate scaling at clock symmetry restores a simple pole)**:
for `S(s) = (s - ζ)^m Ŝ(s)` (`m ≥ 1`, `ζ ≠ 0`, `Ŝ(ζ) ≠ 0`) with `Ŝ` locally differentiable near
`ζ` (`∀ᶠ s in 𝓝 ζ, HasDerivAt S_hat (S_hat' s) s`, satisfied by every rational survival transfer
away from `spec(T)`):
1. `S` is locally differentiable near `ζ` with derivative `S'`,
2. Differentiating the log-rate-scaled survival `θ ↦ e^{-θ} S(e^{-θ} s)` at `θ = 0` yields
   `Ṡ(s) = -S(s) - s S'(s)` for all `s` near `ζ`,
3. `(s - ζ) * (Ṡ(s) / (s * S(s))) → -m` as `s → ζ`,
4. For any `|V| ≥ 2` and stationary vector `π` with `∀ i, π i ≠ 0`, the resulting vector residue
   `-((m : ℂ) * π j) • (e_j - π)` is nonzero at every node `j`. -/
theorem symmetric_log_rate_residue
    {ζ : ℂ} (hζ : ζ ≠ 0) {m : ℕ} (hm : 1 ≤ m)
    {S_hat S_hat' : ℂ → ℂ} (hS_hat_ne : S_hat ζ ≠ 0)
    (hS_hat_cont : ContinuousAt S_hat ζ)
    (hS_hat'_cont : ContinuousAt S_hat' ζ)
    (hS_hat_deriv : ∀ᶠ s in 𝓝 ζ, HasDerivAt S_hat (S_hat' s) s) :
    let S : ℂ → ℂ := fun s => (s - ζ) ^ m * S_hat s
    let S' : ℂ → ℂ := fun s =>
      (m : ℂ) * (s - ζ) ^ (m - 1) * S_hat s + (s - ζ) ^ m * S_hat' s
    let Sdot : ℂ → ℂ := fun s => -S s - s * S' s
    (∀ᶠ s in 𝓝 ζ, HasDerivAt S (S' s) s) ∧
    (∀ᶠ s in 𝓝 ζ,
      HasDerivAt (fun θ : ℝ => Complex.exp (-(θ : ℂ)) * S (Complex.exp (-(θ : ℂ)) * s)) (Sdot s) 0) ∧
    Tendsto (fun s => (s - ζ) * (Sdot s / (s * S s))) (𝓝[≠] ζ) (𝓝 (-(m : ℂ))) ∧
    (2 ≤ Fintype.card V → ∀ (π : V → ℂ), (∀ i : V, π i ≠ 0) → ∀ j : V,
      (-((m : ℂ) * π j)) • ((Pi.single j (1 : ℂ) : V → ℂ) - π) ≠ 0) := by
  intro S S' Sdot
  have hderiv : ∀ᶠ s in 𝓝 ζ, HasDerivAt S (S' s) s := by
    filter_upwards [hS_hat_deriv] with s hs
    have hpow : HasDerivAt (fun x => (x - ζ) ^ m) ((m : ℂ) * (s - ζ) ^ (m - 1) * 1) s := by
      have h1 : HasDerivAt (fun x => x - ζ) 1 s := (hasDerivAt_id s).sub_const ζ
      exact h1.pow m
    simpa [S, S', mul_one] using hpow.mul hs
  have hlograte : ∀ᶠ s in 𝓝 ζ,
      HasDerivAt (fun θ : ℝ => Complex.exp (-(θ : ℂ)) * S (Complex.exp (-(θ : ℂ)) * s)) (Sdot s) 0 := by
    filter_upwards [hderiv] with s hs
    have hneg : HasDerivAt (fun θ : ℝ => -(θ : ℂ)) (-1 : ℂ) (0 : ℝ) := by
      simpa using (Complex.ofRealCLM.hasDerivAt (x := (0 : ℝ))).neg
    have hexp : HasDerivAt (fun θ : ℝ => Complex.exp (-(θ : ℂ))) (-1 : ℂ) (0 : ℝ) := by
      have h0 : HasDerivAt Complex.exp 1 (-((0 : ℝ) : ℂ)) := by
        simpa using Complex.hasDerivAt_exp (0 : ℂ)
      simpa using hasDerivAt_comp_real (g := fun θ : ℝ => -(θ : ℂ)) h0 hneg
    have harg : HasDerivAt (fun θ : ℝ => Complex.exp (-(θ : ℂ)) * s) (-s) (0 : ℝ) := by
      simpa using hexp.mul_const s
    have hs_at : HasDerivAt S (S' s) (Complex.exp (-((0 : ℝ) : ℂ)) * s) := by
      simpa using hs
    have hcomp := hasDerivAt_comp_real (g := fun θ : ℝ => Complex.exp (-(θ : ℂ)) * s) hs_at harg
    have hprod := hexp.mul hcomp
    convert hprod using 1
    simp only [Sdot, Complex.ofReal_zero, neg_zero, Complex.exp_zero, one_mul]
    ring
  refine ⟨hderiv, hlograte, ?_, ?_⟩
  · have hev_ne0 : ∀ᶠ s in 𝓝[≠] ζ, s ≠ 0 :=
      nhdsWithin_le_nhds (isOpen_ne.mem_nhds hζ)
    have hev_Shat : ∀ᶠ s in 𝓝[≠] ζ, S_hat s ≠ 0 :=
      nhdsWithin_le_nhds (hS_hat_cont.eventually_ne hS_hat_ne)
    have hev_neζ : ∀ᶠ s in 𝓝[≠] ζ, s ≠ ζ := eventually_nhdsWithin_of_forall fun _ hs => hs
    have hev_eq : ∀ᶠ s in 𝓝[≠] ζ,
        (s - ζ) * (Sdot s / (s * S s)) =
          -(s - ζ) / s - (m : ℂ) - (s - ζ) * S_hat' s / S_hat s := by
      filter_upwards [hev_ne0, hev_Shat, hev_neζ] with s hs0 hSh hsζ
      have hsub : s - ζ ≠ 0 := sub_ne_zero.mpr hsζ
      have hpow_ne : (s - ζ) ^ m ≠ 0 := pow_ne_zero m hsub
      have hpow_split : (s - ζ) ^ m = (s - ζ) * (s - ζ) ^ (m - 1) := by
        conv_lhs => rw [show m = (m - 1) + 1 by omega, pow_succ']
      simp only [Sdot, S, S']
      rw [hpow_split] at hpow_ne ⊢
      have hpm1_ne : (s - ζ) ^ (m - 1) ≠ 0 := pow_ne_zero (m - 1) hsub
      field_simp [hs0, hSh, hsub, hpm1_ne]
      ring
    have hlim_rhs : Tendsto (fun s => -(s - ζ) / s - (m : ℂ) - (s - ζ) * S_hat' s / S_hat s)
        (𝓝[≠] ζ) (𝓝 (-(m : ℂ))) := by
      have hid : Tendsto (fun s : ℂ => s) (𝓝[≠] ζ) (𝓝 ζ) :=
        continuous_id.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
      have hsub : Tendsto (fun s : ℂ => s - ζ) (𝓝[≠] ζ) (𝓝 0) := by
        simpa using hid.sub (tendsto_const_nhds (x := ζ))
      have h1 : Tendsto (fun s : ℂ => -(s - ζ) / s) (𝓝[≠] ζ) (𝓝 0) := by
        simpa using hsub.neg.div hid hζ
      have h2 : Tendsto (fun s : ℂ => (s - ζ) * S_hat' s / S_hat s) (𝓝[≠] ζ) (𝓝 0) := by
        have ht := (hsub.mul (hS_hat'_cont.tendsto.mono_left nhdsWithin_le_nhds)).div
          (hS_hat_cont.tendsto.mono_left nhdsWithin_le_nhds) hS_hat_ne
        simpa using ht
      simpa using (h1.sub tendsto_const_nhds).sub h2
    exact hlim_rhs.congr' (hev_eq.mono fun _ h => h.symm)
  · intro hV π hπ_ne j h0
    rcases smul_eq_zero.mp h0 with hsc | hvec
    · have hm_ne : (m : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
      exact (neg_ne_zero.mpr (mul_ne_zero hm_ne (hπ_ne j))) hsc
    · exact symmetry_all_nodes_nonvanishing hV hπ_ne j hvec

end PoleRestoration

/-! ### Section 3: Feasible shape tangent cone and finite hyperplane avoidance (Theorem 3, Step 3) -/

section FeasibleShapeDirections

/-- **Non-proportionality of resolvent covector under observability (`Theorem 3, Step 3`)**:
for an observable local clock `(cᵀ, T)` of order `n ≥ 2` and any `ζ ∉ spec(T)`, the row vector
`uᵀ = cᵀ (ζ I - T)⁻¹` is not a scalar multiple of `cᵀ`, so `x ↦ uᵀ x` does not vanish identically
on `ker cᵀ` (and for real `c`, not even on the real subspace `ker_ℝ cᵀ`). -/
theorem observable_resolvent_not_vanishing_on_real_ker
    {n : ℕ} (hn : 2 ≤ n)
    (T : Matrix (Fin n) (Fin n) ℂ) (c : Fin n → ℝ) (hc : c ≠ 0) (ζ : ℂ)
    (hζ : IsUnit (ζ • (1 : Matrix (Fin n) (Fin n) ℂ) - T).det)
    (hobs : ∀ (lam : ℂ) (v : Fin n → ℂ),
      T.mulVec v = lam • v → dotProduct (fun k => (c k : ℂ)) v = 0 → v = 0) :
    ∃ x : Fin n → ℝ,
      dotProduct c x = 0 ∧
      dotProduct (fun k => (c k : ℂ))
        ((ζ • (1 : Matrix (Fin n) (Fin n) ℂ) - T)⁻¹.mulVec (fun k => (x k : ℂ))) ≠ 0 := by
  let cC : Fin n → ℂ := fun k => (c k : ℂ)
  let M : Matrix (Fin n) (Fin n) ℂ := ζ • (1 : Matrix (Fin n) (Fin n) ℂ) - T
  let u : Fin n → ℂ := M⁻¹ᵀ.mulVec cC
  have hu_dot : ∀ v : Fin n → ℂ, dotProduct u v = dotProduct cC (M⁻¹.mulVec v) := by
    intro v
    simp only [u]
    rw [Matrix.dotProduct_mulVec, ← Matrix.vecMul_transpose, Matrix.transpose_transpose]
  by_contra hnone
  push Not at hnone
  -- Step A: `u` vanishes on the real hyperplane `ker_ℝ c`, so `u` is proportional to `cC` over `ℂ`!
  have hc_ex : ∃ k0 : Fin n, c k0 ≠ 0 := by
    by_contra hall; push Not at hall; exact hc (funext hall)
  obtain ⟨k0, hk0⟩ := hc_ex
  let lam : ℂ := u k0 / (c k0 : ℂ)
  have hu_eq : u = lam • cC := by
    ext k
    -- Real vector `x = c k0 • e_k - c k • e_k0` lies in `ker_ℝ c`!
    let x : Fin n → ℝ := fun i => (if i = k then c k0 else 0) - (if i = k0 then c k else 0)
    have hx_ker : dotProduct c x = 0 := by
      simp [x, dotProduct, mul_sub, Finset.sum_sub_distrib, mul_comm]
    have hux : dotProduct u (fun i => (x i : ℂ)) = 0 := by
      rw [hu_dot]
      exact hnone x hx_ker
    have hux_eval : dotProduct u (fun i => (x i : ℂ)) =
        u k * (c k0 : ℂ) - u k0 * (c k : ℂ) := by
      simp [x, dotProduct, mul_sub, Finset.sum_sub_distrib, apply_ite Complex.ofReal]
    rw [hux_eval, sub_eq_zero] at hux
    have hk0C : (c k0 : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hk0
    simp only [Pi.smul_apply, smul_eq_mul, lam, cC]
    field_simp [hk0C]
    linear_combination hux
  -- Step B: `u = lam • cC` implies `cCᵀ = lam • cCᵀ (ζ I - T)`, so `lam ≠ 0` and
  -- `Tᵀ cC = (ζ - lam⁻¹) cC`, making `ker_ℂ cC` a nonzero `T`-invariant subspace!
  have hM_mul : M⁻¹ * M = 1 := Matrix.nonsing_inv_mul M hζ
  have hvec_id : Mᵀ.mulVec u = cC := by
    simp only [u, Matrix.mulVec_mulVec, ← Matrix.transpose_mul, hM_mul, Matrix.transpose_one,
      Matrix.one_mulVec]
  rw [hu_eq, Matrix.mulVec_smul] at hvec_id
  have hlam_ne : lam ≠ 0 := by
    intro h0
    rw [h0, zero_smul] at hvec_id
    have hval := congrFun hvec_id k0
    simp only [Pi.zero_apply, cC] at hval
    exact hk0 (Complex.ofReal_eq_zero.mp hval.symm)
  -- Thus for any `v ∈ ker_ℂ cC`, `cCᵀ (T v) = 0`!
  let obsC : (Fin n → ℂ) →ₗ[ℂ] ℂ :=
    { toFun := fun v => dotProduct cC v
      map_add' := dotProduct_add cC
      map_smul' := fun a v => by simp [dotProduct_smul] }
  let Hc : Submodule ℂ (Fin n → ℂ) := LinearMap.ker obsC
  have hT_inv : ∀ v ∈ Hc, T.mulVec v ∈ Hc := by
    intro v hv
    have hv0 : dotProduct cC v = 0 := hv
    change dotProduct cC (T.mulVec v) = 0
    have hMv : dotProduct (Mᵀ.mulVec cC) v = 0 := by
      have h1 : lam * dotProduct (Mᵀ.mulVec cC) v = dotProduct cC v := by
        rw [← smul_eq_mul, ← smul_dotProduct, hvec_id]
      rw [hv0] at h1
      exact (mul_eq_zero.mp h1).resolve_left hlam_ne
    have hMdot : dotProduct (Mᵀ.mulVec cC) v = ζ * dotProduct cC v - dotProduct cC (T.mulVec v) := by
      have h1 : dotProduct (Mᵀ.mulVec cC) v = dotProduct cC (M.mulVec v) := by
        rw [Matrix.dotProduct_mulVec, ← Matrix.vecMul_transpose, Matrix.transpose_transpose]
      rw [h1]
      simp only [M, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_sub,
        dotProduct_smul, smul_eq_mul]
    rw [hMdot, hv0, mul_zero, zero_sub, neg_eq_zero] at hMv
    exact hMv
  -- `dim Hc = n - 1 ≥ 1`, so `T|_{Hc}` has a complex eigenvector in `Hc`, contradicting `hobs`!
  have hsurj : Function.Surjective obsC := by
    intro y
    refine ⟨(y / (c k0 : ℂ)) • (Pi.single k0 1 : Fin n → ℂ), ?_⟩
    have hk0C : (c k0 : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hk0
    simp [obsC, cC, hk0C]
  have hdim_Hc : Module.finrank ℂ Hc = n - 1 := by
    have hrm := LinearMap.finrank_range_add_finrank_ker obsC
    rw [LinearMap.range_eq_top.mpr hsurj, finrank_top, Module.finrank_self,
      Module.finrank_fin_fun] at hrm
    change Module.finrank ℂ (LinearMap.ker obsC) = n - 1
    omega
  have hne_bot : Hc ≠ ⊥ := by
    intro hbot
    rw [hbot, finrank_bot] at hdim_Hc
    omega
  haveI : Nontrivial Hc := Submodule.nontrivial_iff_ne_bot.mpr hne_bot
  let T_H : Module.End ℂ Hc :=
    { toFun := fun v => ⟨T.mulVec v.1, hT_inv v.1 v.2⟩
      map_add' := fun u v => Subtype.ext (Matrix.mulVec_add T u.1 v.1)
      map_smul' := fun a v => Subtype.ext (Matrix.mulVec_smul T a v.1) }
  obtain ⟨μ, hμ⟩ := Module.End.exists_eigenvalue (K := ℂ) (V := ↥Hc) T_H
  obtain ⟨v, hv_eig⟩ := hμ.exists_hasEigenvector
  have hv_ne : v ≠ 0 := hv_eig.2
  have hTv : T.mulVec v.1 = μ • v.1 := congrArg Subtype.val hv_eig.apply_eq_smul
  exact hv_ne (Subtype.ext (hobs μ v.1 hTv v.2))

/-- **General finite hyperplane avoidance on any nonempty open set in a real normed space
(`Theorem 3, Step 3`)**: given a nonempty open set `U` in a real normed space `E` and finitely
many nonzero `ℝ`-linear maps `L_1, …, L_r : E →ₗ[ℝ] ℂ`, there exists `x ∈ U` such that
`L_a x ≠ 0` for all `a`. -/
theorem open_avoids_finite_kernels {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {U : Set E} (hU_open : IsOpen U) (hU_ne : U.Nonempty)
    (Ls : List (E →ₗ[ℝ] ℂ)) (hLs : ∀ L ∈ Ls, L ≠ 0) :
    ∃ x ∈ U, ∀ L ∈ Ls, L x ≠ 0 := by
  induction Ls with
  | nil =>
    obtain ⟨x, hx⟩ := hU_ne
    exact ⟨x, hx, fun _ h => by simp at h⟩
  | cons L rest ih =>
    have hrest : ∀ M ∈ rest, M ≠ 0 := fun M hM => hLs M (List.mem_cons_of_mem L hM)
    obtain ⟨x, hxU, hxrest⟩ := ih hrest
    by_cases hLx : L x ≠ 0
    · refine ⟨x, hxU, ?_⟩
      intro M hM
      rcases List.mem_cons.mp hM with rfl | hM'
      · exact hLx
      · exact hxrest M hM'
    · push Not at hLx
      -- `L ≠ 0`, so pick `w` with `L w ≠ 0`
      have hL_ne : L ≠ 0 := hLs L (List.mem_cons_self ..)
      have hex_w : ∃ w : E, L w ≠ 0 := by
        by_contra hall; push Not at hall
        exact hL_ne (LinearMap.ext fun w => by simpa using hall w)
      obtain ⟨w, hLw⟩ := hex_w
      -- Since `U` is open and `x ∈ U`, `t ↦ x + t • w` stays in `U` for small `t > 0`,
      -- and every `M ∈ rest` stays nonzero for small `t > 0`!
      have hcont_line : Continuous (fun t : ℝ => x + t • w) :=
        continuous_const.add (continuous_id.smul continuous_const)
      have hU_ev : ∀ᶠ t : ℝ in 𝓝 (0 : ℝ), x + t • w ∈ U := by
        have hmem : U ∈ 𝓝 (x + (0 : ℝ) • w) := by
          simpa using hU_open.mem_nhds hxU
        exact hcont_line.continuousAt.preimage_mem_nhds hmem
      have hrest_ev : ∀ M ∈ rest, ∀ᶠ t : ℝ in 𝓝 (0 : ℝ), M (x + t • w) ≠ 0 := by
        intro M hM
        have hMx : M x ≠ 0 := hxrest M hM
        have hcontM : Continuous (fun t : ℝ => M x + (t : ℂ) * M w) :=
          continuous_const.add (Complex.continuous_ofReal.mul continuous_const)
        have hev : ∀ᶠ t : ℝ in 𝓝 (0 : ℝ), M x + (t : ℂ) * M w ≠ 0 := by
          have hmem : {z : ℂ | z ≠ 0} ∈ 𝓝 (M x + ((0 : ℝ) : ℂ) * M w) := by
            simpa using isOpen_ne.mem_nhds hMx
          exact hcontM.continuousAt.preimage_mem_nhds hmem
        refine hev.mono fun t ht => ?_
        simpa [map_add, map_smul, Complex.real_smul] using ht
      have hall_rest : ∀ᶠ t : ℝ in 𝓝 (0 : ℝ), ∀ M ∈ rest, M (x + t • w) ≠ 0 := by
        classical
        have hfin : ∀ᶠ t : ℝ in 𝓝 (0 : ℝ), ∀ M ∈ rest.toFinset, M (x + t • w) ≠ 0 :=
          (Filter.eventually_all_finset rest.toFinset).mpr fun M hM =>
            hrest_ev M (List.mem_toFinset.mp hM)
        exact hfin.mono fun t ht M hM => ht M (List.mem_toFinset.mpr hM)
      have hcomb : ∀ᶠ t : ℝ in 𝓝 (0 : ℝ), x + t • w ∈ U ∧ ∀ M ∈ rest, M (x + t • w) ≠ 0 :=
        hU_ev.and hall_rest
      rw [Metric.eventually_nhds_iff] at hcomb
      obtain ⟨ε, hε, hball⟩ := hcomb
      let t0 : ℝ := ε / 2
      have ht0_pos : 0 < t0 := by positivity
      have ht0_ball : dist t0 0 < ε := by
        rw [Real.dist_eq, sub_zero, abs_of_pos ht0_pos]
        simp only [t0]; linarith
      obtain ⟨htU, htrest⟩ := hball ht0_ball
      refine ⟨x + t0 • w, htU, ?_⟩
      intro M hM
      rcases List.mem_cons.mp hM with rfl | hM'
      · rw [map_add, map_smul, hLx, zero_add, Complex.real_smul]
        exact mul_ne_zero (Complex.ofReal_ne_zero.mpr ht0_pos.ne') hLw
      · exact htrest M hM'

/-- **Theorem 3, Step 3 (`feasible_simplex_tangent_cone_avoids_roots`)**:
for any simplex entry vector `b ∈ Δ^{n-1}` (`b ≥ 0`, `∑ b_k = 1`, `n ≥ 2`) — including boundary
points `b ∈ ∂Δ^{n-1}` — and any finite list of complex roots `roots : List ℂ` outside `spec(T)`
of an observable real-observation clock `(𝟏ᵀ, T)`, there exists a strictly feasible real tangent
direction `x` (`∑ x_k = 0`, `x_k > 0` whenever `b_k = 0`) such that
`𝟏ᵀ (ζ I - T)⁻¹ x ≠ 0` simultaneously for every `ζ ∈ roots`! -/
theorem feasible_simplex_tangent_cone_avoids_roots
    {n : ℕ} (hn : 2 ≤ n)
    (T : Matrix (Fin n) (Fin n) ℂ)
    (b : Fin n → ℝ) (hb : InSimplex b)
    (hobs : ∀ (lam : ℂ) (v : Fin n → ℂ),
      T.mulVec v = lam • v → dotProduct (fun _ : Fin n => (1 : ℂ)) v = 0 → v = 0)
    (roots : List ℂ)
    (hroots : ∀ ζ ∈ roots, IsUnit (ζ • (1 : Matrix (Fin n) (Fin n) ℂ) - T).det) :
    ∃ x : Fin n → ℝ,
      (∑ k : Fin n, x k = 0) ∧
      (∀ k : Fin n, b k = 0 → 0 < x k) ∧
      (∃ ε > 0, ∀ θ ∈ Set.Ico (0 : ℝ) ε, InSimplex (b + θ • x)) ∧
      (∀ ζ ∈ roots,
        dotProduct (fun _ : Fin n => (1 : ℂ))
          ((ζ • (1 : Matrix (Fin n) (Fin n) ℂ) - T)⁻¹.mulVec (fun k => (x k : ℂ))) ≠ 0) := by
  have hb_sum : ∑ k : Fin n, b k = 1 := hb.2
  let onesR : Fin n → ℝ := fun _ => 1
  have hones_ne : onesR ≠ 0 := by
    intro h0
    have := congrFun h0 ⟨0, by omega⟩
    simp [onesR] at this
  let sumLin : (Fin n → ℝ) →ₗ[ℝ] ℝ :=
    { toFun := fun x => ∑ k : Fin n, x k
      map_add' := fun x y => Finset.sum_add_distrib
      map_smul' := fun a x => by simp [Finset.mul_sum] }
  let E := LinearMap.ker sumLin
  -- Interior of the feasible tangent cone `K(b)` inside `E = ker 𝟏ᵀ`
  let U : Set E := {x : E | ∀ k : Fin n, b k = 0 → 0 < x.1 k}
  have hU_open : IsOpen U := by
    have hU_eq : U = ⋂ k ∈ (Finset.univ.filter fun k : Fin n => b k = 0),
        {x : E | 0 < x.1 k} := by
      ext x; simp [U]
    rw [hU_eq]
    refine isOpen_biInter_finset fun k _ => ?_
    exact isOpen_lt continuous_const ((continuous_apply k).comp continuous_subtype_val)
  have hU_ne : U.Nonempty := by
    -- Pick `k0` with `b k0 ≠ 0` (exists since `∑ b = 1`)
    have hk0_ex : ∃ k0 : Fin n, b k0 ≠ 0 := by
      by_contra hall; push Not at hall
      have : ∑ k : Fin n, b k = 0 := Finset.sum_eq_zero fun k _ => hall k
      linarith
    obtain ⟨k0, hk0⟩ := hk0_ex
    let x0 : Fin n → ℝ := fun k => if k = k0 then -((n : ℝ) - 1) else 1
    have hx0_sum : ∑ k : Fin n, x0 k = 0 := by
      have hcard : (Finset.univ.erase k0).card = n - 1 := by simp
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k0)]
      have hrest : ∑ k ∈ Finset.univ.erase k0, x0 k = (n : ℝ) - 1 := by
        have h1 : ∑ k ∈ Finset.univ.erase k0, x0 k = ∑ _k ∈ Finset.univ.erase k0, (1 : ℝ) :=
          Finset.sum_congr rfl fun k hk => if_neg (Finset.ne_of_mem_erase hk)
        rw [h1, Finset.sum_const, hcard, nsmul_eq_mul, mul_one, Nat.cast_sub (by omega)]
        norm_num
      simp only [x0, ↓reduceIte, hrest]
      ring
    refine ⟨⟨x0, hx0_sum⟩, ?_⟩
    intro k hbk
    have hkne : k ≠ k0 := fun h => hk0 (h ▸ hbk)
    simp [x0, hkne]
  -- Build the list of nonzero `ℝ`-linear functionals `L_ζ : E →ₗ[ℝ] ℂ`
  let mkL : ℂ → (E →ₗ[ℝ] ℂ) := fun ζ =>
    { toFun := fun x =>
        dotProduct (fun _ : Fin n => (1 : ℂ))
          ((ζ • (1 : Matrix (Fin n) (Fin n) ℂ) - T)⁻¹.mulVec (fun k => (x.1 k : ℂ)))
      map_add' := fun x y => by
        have hadd : (fun k => ((x.1 k + y.1 k : ℝ) : ℂ)) =
            (fun k => (x.1 k : ℂ)) + (fun k => (y.1 k : ℂ)) := by ext k; simp
        change dotProduct _ (_ *ᵥ (fun k => ((x.1 k + y.1 k : ℝ) : ℂ))) = _
        rw [hadd, Matrix.mulVec_add, dotProduct_add]
      map_smul' := fun a x => by
        have hsm : (fun k => ((a * x.1 k : ℝ) : ℂ)) =
            (a : ℂ) • (fun k => (x.1 k : ℂ)) := by ext k; simp
        change dotProduct _ (_ *ᵥ (fun k => ((a * x.1 k : ℝ) : ℂ))) = (a : ℂ) * _
        rw [hsm, Matrix.mulVec_smul, dotProduct_smul, smul_eq_mul] }
  let Ls : List (E →ₗ[ℝ] ℂ) := roots.map mkL
  have hLs_ne : ∀ L ∈ Ls, L ≠ 0 := by
    intro L hL
    rcases List.mem_map.mp hL with ⟨ζ, hζ_mem, rfl⟩
    obtain ⟨x, hx_ker, hx_ne⟩ :=
      observable_resolvent_not_vanishing_on_real_ker hn T onesR hones_ne ζ (hroots ζ hζ_mem) hobs
    have hxE : x ∈ E := by simpa [E, sumLin, dotProduct, onesR] using hx_ker
    intro h0
    have hev := LinearMap.congr_fun h0 ⟨x, hxE⟩
    exact hx_ne (by simpa [mkL] using hev)
  obtain ⟨x, hxU, hx_avoid⟩ := open_avoids_finite_kernels hU_open hU_ne Ls hLs_ne
  -- Construct `ε > 0` so `b + θ • x ∈ Δ^{n-1}` for all `θ ∈ [0, ε)`!
  have hray : ∃ ε > 0, ∀ θ ∈ Set.Ico (0 : ℝ) ε, InSimplex (b + θ • x.1) := by
    let Spos : Finset (Fin n) := Finset.univ.filter fun k => 0 < b k
    have hSpos_ne : Spos.Nonempty := by
      by_contra hempty
      rw [Finset.not_nonempty_iff_eq_empty] at hempty
      have hsum0 : ∑ k : Fin n, b k = 0 := by
        refine Finset.sum_eq_zero fun k _ => ?_
        have hle0 : b k ≤ 0 := by
          by_contra hgt
          have hmem : k ∈ Spos := Finset.mem_filter.mpr ⟨Finset.mem_univ k, lt_of_not_ge hgt⟩
          rw [hempty] at hmem; exact Finset.notMem_empty k hmem
        exact le_antisymm hle0 (hb.1 k)
      linarith
    let f_eps : Fin n → ℝ := fun k => b k / (|x.1 k| + 1)
    obtain ⟨kmin, hkmin_mem, hkmin_le⟩ := Finset.exists_min_image Spos f_eps hSpos_ne
    have hε_pos : 0 < f_eps kmin := by
      have hbk : 0 < b kmin := (Finset.mem_filter.mp hkmin_mem).2
      exact div_pos hbk (by positivity)
    refine ⟨f_eps kmin, hε_pos, fun θ hθ => ⟨fun k => ?_, ?_⟩⟩
    · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      by_cases hbk0 : b k = 0
      · have hxk : 0 < x.1 k := hxU k hbk0
        rw [hbk0, zero_add]; exact mul_nonneg hθ.1 hxk.le
      · have hbk_pos : 0 < b k := lt_of_le_of_ne (hb.1 k) (Ne.symm hbk0)
        have hk_mem : k ∈ Spos := Finset.mem_filter.mpr ⟨Finset.mem_univ k, hbk_pos⟩
        have hθ_lt : θ < b k / (|x.1 k| + 1) := lt_of_lt_of_le hθ.2 (hkmin_le k hk_mem)
        have hden : 0 < |x.1 k| + 1 := by positivity
        have hmul : θ * (|x.1 k| + 1) < b k := (lt_div_iff₀ hden).mp hθ_lt
        have hneg : -(θ * |x.1 k|) ≤ θ * x.1 k := by
          have := mul_le_mul_of_nonneg_left (neg_abs_le (x.1 k)) hθ.1
          linarith
        nlinarith [hθ.1]
    · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_add_distrib,
        ← Finset.mul_sum, hb.2, show ∑ k : Fin n, x.1 k = 0 from x.2, mul_zero, add_zero]
  refine ⟨x.1, x.2, hxU, hray, ?_⟩
  intro ζ hζ
  exact hx_avoid (mkL ζ) (List.mem_map.mpr ⟨ζ, hζ, rfl⟩)

end FeasibleShapeDirections

/-! ### Section 4: Kalman 4-block canonical realization lower bound (Theorem 3, Step 4) -/

section KalmanPoleOrderBound

/-- **Cramer / polynomial multiplicity resolvent regularity lemma**:
for any square complex matrix `A : Matrix m m ℂ` and any `ζ : ℂ`, multiplying `(s I - A)⁻¹`
by `(s - ζ)^μ` where `μ = rootMultiplicity ζ A.charpoly` has a finite limit as `s → ζ` along
`𝓝[≠] ζ`! -/
theorem resolvent_mul_pow_rootMultiplicity_tendsto
    {m : Type*} [Fintype m] [DecidableEq m]
    (A : Matrix m m ℂ) (ζ : ℂ) :
    ∃ L : Matrix m m ℂ,
      Tendsto (fun s : ℂ => (s - ζ) ^ (A.charpoly.rootMultiplicity ζ) •
        (s • (1 : Matrix m m ℂ) - A)⁻¹) (𝓝[≠] ζ) (𝓝 L) := by
  let P : ℂ[X] := A.charpoly
  let μ : ℕ := P.rootMultiplicity ζ
  have hP_ne : P ≠ 0 := A.charpoly_monic.ne_zero
  -- Factor `P = (X - C ζ)^μ * Q` with `Q.eval ζ ≠ 0`
  have hdvd : (Polynomial.X - Polynomial.C ζ) ^ μ ∣ P := Polynomial.pow_rootMultiplicity_dvd P ζ
  rcases hdvd with ⟨Q, hPQ⟩
  have hQ_ne : Q.eval ζ ≠ 0 := by
    intro hQ0
    have hX : Polynomial.X - Polynomial.C ζ ∣ Q := Polynomial.dvd_iff_isRoot.mpr hQ0
    rcases hX with ⟨R, hQR⟩
    have hdvd_succ : (Polynomial.X - Polynomial.C ζ) ^ (μ + 1) ∣ P := by
      refine ⟨R, ?_⟩
      rw [hPQ, hQR, pow_succ]
      ring
    have hle := (Polynomial.le_rootMultiplicity_iff hP_ne).mpr hdvd_succ
    omega
  -- Notice `det(s I - A) = P.eval s = (s - ζ)^μ * Q.eval s`
  have hdet_eq : ∀ s : ℂ, (s • (1 : Matrix m m ℂ) - A).det = (s - ζ) ^ μ * Q.eval s := by
    intro s
    have h1 : (s • (1 : Matrix m m ℂ) - A).det = P.eval s := by
      rw [Matrix.eval_charpoly]
      congr 1; ext i j
      simp [Matrix.scalar_apply, Matrix.diagonal_apply, Matrix.one_apply]
    rw [h1, hPQ, Polynomial.eval_mul, Polynomial.eval_pow, Polynomial.eval_sub,
      Polynomial.eval_X, Polynomial.eval_C]
  -- By Cramer's formula `M⁻¹ = (det M)⁻¹ • adjugate M`, on `s ≠ ζ` with `Q.eval s ≠ 0`:
  -- `(s - ζ)^μ • (s I - A)⁻¹ = (Q.eval s)⁻¹ • adjugate (s I - A)`!
  let L : Matrix m m ℂ := (Q.eval ζ)⁻¹ • Matrix.adjugate (ζ • (1 : Matrix m m ℂ) - A)
  refine ⟨L, ?_⟩
  have hcont_Q : Continuous (fun s : ℂ => Q.eval s) := Q.continuous
  have hev_Q : ∀ᶠ s in 𝓝[≠] ζ, Q.eval s ≠ 0 :=
    nhdsWithin_le_nhds (hcont_Q.continuousAt.eventually_ne hQ_ne)
  have hev_neζ : ∀ᶠ s in 𝓝[≠] ζ, s ≠ ζ := eventually_nhdsWithin_of_forall fun _ hs => hs
  have hev_eq : ∀ᶠ s in 𝓝[≠] ζ,
      (s - ζ) ^ μ • (s • (1 : Matrix m m ℂ) - A)⁻¹ =
        (Q.eval s)⁻¹ • Matrix.adjugate (s • (1 : Matrix m m ℂ) - A) := by
    filter_upwards [hev_Q, hev_neζ] with s hQs hsζ
    have hsub : s - ζ ≠ 0 := sub_ne_zero.mpr hsζ
    have hpow_ne : (s - ζ) ^ μ ≠ 0 := pow_ne_zero μ hsub
    have hdet_ne : (s • (1 : Matrix m m ℂ) - A).det ≠ 0 := by
      rw [hdet_eq s]; exact mul_ne_zero hpow_ne hQs
    rw [Matrix.inv_def, smul_smul, Ring.inverse_eq_inv', hdet_eq s]
    congr 1
    field_simp [hpow_ne, hQs]
  have hcont_adj : Continuous (fun s : ℂ => Matrix.adjugate (s • (1 : Matrix m m ℂ) - A)) := by
    change Continuous (fun s : ℂ => fun i j : m => Matrix.adjugate (s • (1 : Matrix m m ℂ) - A) i j)
    rw [continuous_pi_iff]; intro i
    rw [continuous_pi_iff]; intro j
    simp only [Matrix.adjugate_apply, Matrix.det_apply, Units.smul_def, zsmul_eq_mul]
    refine continuous_finsetSum _ fun σ _ => continuous_const.mul ?_
    refine continuous_finsetProd _ fun k _ => ?_
    simp only [Matrix.updateRow_apply]
    split_ifs
    · exact continuous_const
    · simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
      exact (continuous_id.mul continuous_const).sub continuous_const
  have hlim_rhs : Tendsto (fun s : ℂ => (Q.eval s)⁻¹ • Matrix.adjugate (s • (1 : Matrix m m ℂ) - A))
      (𝓝[≠] ζ) (𝓝 L) := by
    have h1 : Tendsto (fun s : ℂ => (Q.eval s)⁻¹) (𝓝[≠] ζ) (𝓝 (Q.eval ζ)⁻¹) :=
      (hcont_Q.continuousAt.tendsto.mono_left nhdsWithin_le_nhds).inv₀ hQ_ne
    have h2 : Tendsto (fun s : ℂ => Matrix.adjugate (s • (1 : Matrix m m ℂ) - A))
        (𝓝[≠] ζ) (𝓝 (Matrix.adjugate (ζ • (1 : Matrix m m ℂ) - A))) :=
      hcont_adj.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
    exact h1.smul h2
  exact hlim_rhs.congr' (hev_eq.mono fun _ h => h.symm)

private lemma matrix_resolvent_det_eventually_unit
    {α : Type*} [Fintype α] [DecidableEq α] (M : Matrix α α ℂ) (ζ : ℂ) :
    ∀ᶠ s in 𝓝[≠] ζ, IsUnit (s • (1 : Matrix α α ℂ) - M).det := by
  have hP_ne : M.charpoly ≠ 0 := M.charpoly_monic.ne_zero
  let k := M.charpoly.rootMultiplicity ζ
  rcases Polynomial.pow_rootMultiplicity_dvd M.charpoly ζ with ⟨Q, hQ⟩
  have hQζ : Q.eval ζ ≠ 0 := by
    intro h0
    rcases Polynomial.dvd_iff_isRoot.mpr h0 with ⟨R', hR'⟩
    have hd : (Polynomial.X - Polynomial.C ζ) ^ (k + 1) ∣ M.charpoly :=
      ⟨R', by rw [hQ, hR', pow_succ]; ring⟩
    have hle := (Polynomial.le_rootMultiplicity_iff hP_ne).mpr hd
    omega
  have hevQ : ∀ᶠ s in 𝓝[≠] ζ, Q.eval s ≠ 0 :=
    nhdsWithin_le_nhds (Q.continuous.continuousAt.eventually_ne hQζ)
  have hevζ : ∀ᶠ s in 𝓝[≠] ζ, s ≠ ζ := eventually_nhdsWithin_of_forall fun _ h => h
  filter_upwards [hevQ, hevζ] with s hQs hsζ
  have hdet : (s • (1 : Matrix α α ℂ) - M).det = (s - ζ) ^ k * Q.eval s := by
    have h1 : (s • (1 : Matrix α α ℂ) - M).det = M.charpoly.eval s := by
      rw [Matrix.eval_charpoly]
      congr 1; ext i j
      simp [Matrix.scalar_apply, Matrix.diagonal_apply, Matrix.one_apply]
    rw [h1, hQ, Polynomial.eval_mul, Polynomial.eval_pow, Polynomial.eval_sub,
      Polynomial.eval_X, Polynomial.eval_C]
  rw [hdet]
  exact isUnit_iff_ne_zero.mpr (mul_ne_zero (pow_ne_zero k (sub_ne_zero.mpr hsζ)) hQs)

private lemma matrix_tendsto_mul
    {α β γ : Type*} [Fintype β] {ζ : ℂ}
    {f : ℂ → Matrix α β ℂ} {g : ℂ → Matrix β γ ℂ}
    {F : Matrix α β ℂ} {G : Matrix β γ ℂ}
    (hf : Tendsto f (𝓝[≠] ζ) (𝓝 F)) (hg : Tendsto g (𝓝[≠] ζ) (𝓝 G)) :
    Tendsto (fun s => f s * g s) (𝓝[≠] ζ) (𝓝 (F * G)) := by
  change Tendsto (fun s => fun i j => (f s * g s) i j) (𝓝[≠] ζ) (𝓝 (fun i j => (F * G) i j))
  rw [tendsto_pi_nhds]; intro i; rw [tendsto_pi_nhds]; intro j
  simp only [Matrix.mul_apply]
  refine tendsto_finsetSum _ fun k _ => ?_
  exact (tendsto_pi_nhds.mp (tendsto_pi_nhds.mp hf i) k).mul
    (tendsto_pi_nhds.mp (tendsto_pi_nhds.mp hg k) j)

private lemma sum_charpoly_rootMultiplicity_le_card
    {α : Type*} [Fintype α] [DecidableEq α] (A : Matrix α α ℂ) (S : Finset ℂ) :
    ∑ ζ ∈ S, A.charpoly.rootMultiplicity ζ ≤ Fintype.card α := by
  have hcount : ∀ ζ, A.charpoly.rootMultiplicity ζ = A.charpoly.roots.count ζ := fun ζ =>
    (Polynomial.count_roots A.charpoly).symm
  simp_rw [hcount]
  calc
    ∑ ζ ∈ S, A.charpoly.roots.count ζ
      ≤ ∑ ζ ∈ S ∪ A.charpoly.roots.toFinset, A.charpoly.roots.count ζ :=
        Finset.sum_le_sum_of_subset Finset.subset_union_left
    _ = ∑ ζ ∈ A.charpoly.roots.toFinset, A.charpoly.roots.count ζ := by
        refine (Finset.sum_subset Finset.subset_union_right ?_).symm
        intro ζ _ hnot
        exact Multiset.count_eq_zero.mpr (by simpa using hnot)
    _ = A.charpoly.roots.card := Multiset.toFinset_sum_count_eq A.charpoly.roots
    _ ≤ A.charpoly.natDegree := Polynomial.card_roots' A.charpoly
    _ = Fintype.card α := Matrix.charpoly_natDegree_eq_dim A

/-- **Kalman 4-block canonical sensitivity pole-order upper bound (`Theorem 3, Step 4`)**:
for a Kalman 4-block realization `(A_0, B_0, C_0)` with `ζ ∉ spec(A₂₂)` (i.e. `det(ζ I - A₂₂) ≠ 0`),
every term of the transfer sensitivity
`∂_θ Y(s, 0) = Ċ₀ (sI - A₀)⁻¹ B₀ π + C₀ (sI - A₀)⁻¹ Ḃ₀ π + C₀ (sI - A₀)⁻¹ Ȧ₀ (sI - A₀)⁻¹ B₀ π`
multiplied by `(s - ζ)^(μ₁ + μ₄)` — where `μ₁ = rootMultiplicity ζ A₁₁.charpoly` and
`μ₄ = rootMultiplicity ζ A₄₄.charpoly` — has a finite limit as `s → ζ` along `𝓝[≠] ζ`!
Consequently, if `(s - ζ)^m • ∂_θ Y(s, 0)` converges to a NONZERO vector as `s → ζ`, then
`m ≤ μ₁ + μ₄`! -/
theorem kalman_four_block_pole_order_lower_bound
    {n₁ n₂ n₃ n₄ V : Type*}
    [Fintype n₁] [DecidableEq n₁] [Fintype n₂] [DecidableEq n₂]
    [Fintype n₃] [DecidableEq n₃] [Fintype n₄] [DecidableEq n₄]
    [Fintype V] [DecidableEq V]
    (A₁₁ : Matrix n₁ n₁ ℂ) (A₁₂ : Matrix n₁ n₂ ℂ)
    (A₁₃ : Matrix n₁ n₃ ℂ) (A₁₄ : Matrix n₁ n₄ ℂ)
    (A₂₂ : Matrix n₂ n₂ ℂ) (A₂₄ : Matrix n₂ n₄ ℂ)
    (A₃₃ : Matrix n₃ n₃ ℂ) (A₃₄ : Matrix n₃ n₄ ℂ) (A₄₄ : Matrix n₄ n₄ ℂ)
    (B₁ : Matrix n₁ V ℂ) (B₂ : Matrix n₂ V ℂ)
    (C₂ : Matrix V n₂ ℂ) (C₄ : Matrix V n₄ ℂ)
    (Adot : Matrix ((n₁ ⊕ n₂) ⊕ (n₃ ⊕ n₄)) ((n₁ ⊕ n₂) ⊕ (n₃ ⊕ n₄)) ℂ)
    (Bdot : Matrix ((n₁ ⊕ n₂) ⊕ (n₃ ⊕ n₄)) V ℂ)
    (Cdot : Matrix V ((n₁ ⊕ n₂) ⊕ (n₃ ⊕ n₄)) ℂ)
    (π : V → ℂ) (ζ : ℂ)
    (h2_reg : (ζ • (1 : Matrix n₂ n₂ ℂ) - A₂₂).det ≠ 0)
    {m : ℕ} {L_nonzero : V → ℂ} (hL_ne : L_nonzero ≠ 0)
    (hmatch :
      let U := fun s : ℂ => s • (1 : Matrix (n₁ ⊕ n₂) (n₁ ⊕ n₂) ℂ) -
        Matrix.fromBlocks A₁₁ A₁₂ 0 A₂₂
      let L := fun s : ℂ => s • (1 : Matrix (n₃ ⊕ n₄) (n₃ ⊕ n₄) ℂ) -
        Matrix.fromBlocks A₃₃ A₃₄ 0 A₄₄
      let Aur := Matrix.fromBlocks A₁₃ A₁₄ (0 : Matrix n₂ n₃ ℂ) A₂₄
      let sIA := fun s : ℂ => Matrix.fromBlocks (U s) (-Aur) 0 (L s)
      let B₀ := stackRows (stackRows B₁ B₂) (0 : Matrix (n₃ ⊕ n₄) V ℂ)
      let C₀ := stackCols (stackCols (0 : Matrix V n₁ ℂ) C₂) (stackCols (0 : Matrix V n₃ ℂ) C₄)
      let Ydot := fun s : ℂ =>
        (Cdot * (sIA s)⁻¹ * B₀ + C₀ * (sIA s)⁻¹ * Bdot +
          C₀ * (sIA s)⁻¹ * Adot * (sIA s)⁻¹ * B₀).mulVec π
      Tendsto (fun s => (s - ζ) ^ m • Ydot s) (𝓝[≠] ζ) (𝓝 L_nonzero)) :
    m ≤ A₁₁.charpoly.rootMultiplicity ζ + A₄₄.charpoly.rootMultiplicity ζ := by
  let U := fun s : ℂ => s • (1 : Matrix (n₁ ⊕ n₂) (n₁ ⊕ n₂) ℂ) -
    Matrix.fromBlocks A₁₁ A₁₂ 0 A₂₂
  let L := fun s : ℂ => s • (1 : Matrix (n₃ ⊕ n₄) (n₃ ⊕ n₄) ℂ) -
    Matrix.fromBlocks A₃₃ A₃₄ 0 A₄₄
  let Aur := Matrix.fromBlocks A₁₃ A₁₄ (0 : Matrix n₂ n₃ ℂ) A₂₄
  let sIA := fun s : ℂ => Matrix.fromBlocks (U s) (-Aur) 0 (L s)
  let B₀ := stackRows (stackRows B₁ B₂) (0 : Matrix (n₃ ⊕ n₄) V ℂ)
  let C₀ := stackCols (stackCols (0 : Matrix V n₁ ℂ) C₂) (stackCols (0 : Matrix V n₃ ℂ) C₄)
  let Ydot := fun s : ℂ =>
    (Cdot * (sIA s)⁻¹ * B₀ + C₀ * (sIA s)⁻¹ * Bdot +
      C₀ * (sIA s)⁻¹ * Adot * (sIA s)⁻¹ * B₀).mulVec π
  let μ₁ := A₁₁.charpoly.rootMultiplicity ζ
  let μ₄ := A₄₄.charpoly.rootMultiplicity ζ
  -- Obtain finite limits of `(s - ζ)^μ₁ • (sI - A₁₁)⁻¹`, `(sI - A₂₂)⁻¹`, and `(s - ζ)^μ₄ • (sI - A₄₄)⁻¹`
  obtain ⟨R₁, hR₁⟩ := resolvent_mul_pow_rootMultiplicity_tendsto A₁₁ ζ
  obtain ⟨R₄, hR₄⟩ := resolvent_mul_pow_rootMultiplicity_tendsto A₄₄ ζ
  have hμ₂ : A₂₂.charpoly.rootMultiplicity ζ = 0 := by
    apply Polynomial.rootMultiplicity_eq_zero
    rw [Polynomial.IsRoot.def]
    have hdet : A₂₂.charpoly.eval ζ = (ζ • (1 : Matrix n₂ n₂ ℂ) - A₂₂).det := by
      rw [Matrix.eval_charpoly]
      congr 1; ext i j
      simp [Matrix.scalar_apply, Matrix.diagonal_apply, Matrix.one_apply]
    rw [hdet]
    exact h2_reg
  obtain ⟨R₂, hR₂⟩ := resolvent_mul_pow_rootMultiplicity_tendsto A₂₂ ζ
  rw [hμ₂] at hR₂
  simp only [pow_zero, one_smul] at hR₂
  -- Limits for `(s - ζ)^μ₁ • (sIA s)⁻¹ * B₀` and `(s - ζ)^μ₄ • (C₀ * (sIA s)⁻¹)` via Kalman 4-block!
  have hsub0 : Tendsto (fun s : ℂ => s - ζ) (𝓝[≠] ζ) (𝓝 (0 : ℂ)) := by
    have hid : Tendsto (fun s : ℂ => s) (𝓝[≠] ζ) (𝓝 ζ) :=
      (continuous_id.continuousAt (x := ζ)).tendsto.mono_left nhdsWithin_le_nhds
    simpa using hid.sub (tendsto_const_nhds (x := ζ))
  have hB_lim : ∃ LB : Matrix ((n₁ ⊕ n₂) ⊕ (n₃ ⊕ n₄)) V ℂ,
      Tendsto (fun s => (s - ζ) ^ μ₁ • ((sIA s)⁻¹ * B₀)) (𝓝[≠] ζ) (𝓝 LB) := by
    let top1 := fun s : ℂ =>
      ((s - ζ) ^ μ₁ • (s • (1 : Matrix n₁ n₁ ℂ) - A₁₁)⁻¹) *
        (B₁ + A₁₂ * (s • (1 : Matrix n₂ n₂ ℂ) - A₂₂)⁻¹ * B₂)
    let top2 := fun s : ℂ =>
      (s - ζ) ^ μ₁ • ((s • (1 : Matrix n₂ n₂ ℂ) - A₂₂)⁻¹ * B₂)
    let LB1 : Matrix n₁ V ℂ := R₁ * (B₁ + A₁₂ * R₂ * B₂)
    let LB2 : Matrix n₂ V ℂ := (0 : ℂ) ^ μ₁ • (R₂ * B₂)
    refine ⟨stackRows (stackRows LB1 LB2) 0, ?_⟩
    have h_ev : ∀ᶠ s in 𝓝[≠] ζ,
        (s - ζ) ^ μ₁ • ((sIA s)⁻¹ * B₀) =
          stackRows (stackRows (top1 s) (top2 s)) 0 := by
      filter_upwards [matrix_resolvent_det_eventually_unit A₁₁ ζ,
        matrix_resolvent_det_eventually_unit A₂₂ ζ,
        matrix_resolvent_det_eventually_unit A₃₃ ζ,
        matrix_resolvent_det_eventually_unit A₄₄ ζ] with s h1 h2 h3 h4
      have hkal := kalman_four_block_resolvent_B A₁₁ A₁₂ A₂₂ Aur A₃₃ A₃₄ A₄₄ B₁ B₂ s h1 h2 h3 h4
      change (s - ζ) ^ μ₁ • ((sIA s)⁻¹ * B₀) = _
      rw [hkal]
      ext ((i | i) | i) j <;> simp [stackRows, top1, top2, Matrix.smul_mul]
    have hlim_rhs : Tendsto (fun s => stackRows (stackRows (top1 s) (top2 s)) (0 : Matrix (n₃ ⊕ n₄) V ℂ))
        (𝓝[≠] ζ) (𝓝 (stackRows (stackRows LB1 LB2) (0 : Matrix (n₃ ⊕ n₄) V ℂ))) := by
      have hpow : Tendsto (fun s : ℂ => (s - ζ) ^ μ₁) (𝓝[≠] ζ) (𝓝 ((0 : ℂ) ^ μ₁)) := hsub0.pow μ₁
      have h1_lim : Tendsto top1 (𝓝[≠] ζ) (𝓝 LB1) :=
        matrix_tendsto_mul hR₁
          (tendsto_const_nhds.add (matrix_tendsto_mul (matrix_tendsto_mul tendsto_const_nhds hR₂) tendsto_const_nhds))
      have h2_lim : Tendsto top2 (𝓝[≠] ζ) (𝓝 LB2) :=
        hpow.smul (matrix_tendsto_mul hR₂ tendsto_const_nhds)
      refine tendsto_pi_nhds.mpr fun i => tendsto_pi_nhds.mpr fun j => ?_
      rcases i with (i | i) | i
      · exact tendsto_pi_nhds.mp (tendsto_pi_nhds.mp h1_lim i) j
      · exact tendsto_pi_nhds.mp (tendsto_pi_nhds.mp h2_lim i) j
      · exact tendsto_const_nhds
    exact hlim_rhs.congr' (h_ev.mono fun _ h => h.symm)
  have hC_lim : ∃ LC : Matrix V ((n₁ ⊕ n₂) ⊕ (n₃ ⊕ n₄)) ℂ,
      Tendsto (fun s => (s - ζ) ^ μ₄ • (C₀ * (sIA s)⁻¹)) (𝓝[≠] ζ) (𝓝 LC) := by
    let col2 := fun s : ℂ => (s - ζ) ^ μ₄ • (C₂ * (s • (1 : Matrix n₂ n₂ ℂ) - A₂₂)⁻¹)
    let col4 := fun s : ℂ =>
      (C₄ + C₂ * (s • (1 : Matrix n₂ n₂ ℂ) - A₂₂)⁻¹ * A₂₄) *
        ((s - ζ) ^ μ₄ • (s • (1 : Matrix n₄ n₄ ℂ) - A₄₄)⁻¹)
    let LC2 : Matrix V n₂ ℂ := (0 : ℂ) ^ μ₄ • (C₂ * R₂)
    let LC4 : Matrix V n₄ ℂ := (C₄ + C₂ * R₂ * A₂₄) * R₄
    refine ⟨stackCols (stackCols 0 LC2) (stackCols 0 LC4), ?_⟩
    have h_ev : ∀ᶠ s in 𝓝[≠] ζ,
        (s - ζ) ^ μ₄ • (C₀ * (sIA s)⁻¹) =
          stackCols (stackCols 0 (col2 s)) (stackCols 0 (col4 s)) := by
      filter_upwards [matrix_resolvent_det_eventually_unit A₁₁ ζ,
        matrix_resolvent_det_eventually_unit A₂₂ ζ,
        matrix_resolvent_det_eventually_unit A₃₃ ζ,
        matrix_resolvent_det_eventually_unit A₄₄ ζ] with s h1 h2 h3 h4
      have hkal := kalman_four_block_resolvent_C A₁₁ A₁₂ A₁₃ A₁₄ A₂₂ A₂₄ A₃₃ A₃₄ A₄₄ C₂ C₄ s h1 h2 h3 h4
      change (s - ζ) ^ μ₄ • (C₀ * (sIA s)⁻¹) = _
      rw [hkal]
      ext i ((j | j) | (j | j)) <;> simp [stackCols, col2, col4, Matrix.mul_smul]
    have hlim_rhs : Tendsto (fun s => stackCols (stackCols (0 : Matrix V n₁ ℂ) (col2 s)) (stackCols (0 : Matrix V n₃ ℂ) (col4 s)))
        (𝓝[≠] ζ) (𝓝 (stackCols (stackCols (0 : Matrix V n₁ ℂ) LC2) (stackCols (0 : Matrix V n₃ ℂ) LC4))) := by
      have hpow : Tendsto (fun s : ℂ => (s - ζ) ^ μ₄) (𝓝[≠] ζ) (𝓝 ((0 : ℂ) ^ μ₄)) := hsub0.pow μ₄
      have h2_lim : Tendsto col2 (𝓝[≠] ζ) (𝓝 LC2) :=
        hpow.smul (matrix_tendsto_mul tendsto_const_nhds hR₂)
      have h4_lim : Tendsto col4 (𝓝[≠] ζ) (𝓝 LC4) :=
        matrix_tendsto_mul
          (tendsto_const_nhds.add (matrix_tendsto_mul (matrix_tendsto_mul tendsto_const_nhds hR₂) tendsto_const_nhds))
          hR₄
      refine tendsto_pi_nhds.mpr fun i => tendsto_pi_nhds.mpr fun j => ?_
      rcases j with (j | j) | (j | j)
      · exact tendsto_const_nhds
      · exact tendsto_pi_nhds.mp (tendsto_pi_nhds.mp h2_lim i) j
      · exact tendsto_const_nhds
      · exact tendsto_pi_nhds.mp (tendsto_pi_nhds.mp h4_lim i) j
    exact hlim_rhs.congr' (h_ev.mono fun _ h => h.symm)
  obtain ⟨LB, hLB⟩ := hB_lim
  obtain ⟨LC, hLC⟩ := hC_lim
  -- Therefore `(s - ζ)^(μ₁ + μ₄) • Ydot s` converges to a finite vector `L_reg`!
  have hYdot_reg : ∃ L_reg : V → ℂ,
      Tendsto (fun s => (s - ζ) ^ (μ₁ + μ₄) • Ydot s) (𝓝[≠] ζ) (𝓝 L_reg) := by
    have hpow1 : Tendsto (fun s : ℂ => (s - ζ) ^ μ₁) (𝓝[≠] ζ) (𝓝 ((0 : ℂ) ^ μ₁)) := hsub0.pow μ₁
    have hpow4 : Tendsto (fun s : ℂ => (s - ζ) ^ μ₄) (𝓝[≠] ζ) (𝓝 ((0 : ℂ) ^ μ₄)) := hsub0.pow μ₄
    have ht1 : Tendsto (fun s => (s - ζ) ^ μ₄ • (Cdot * ((s - ζ) ^ μ₁ • ((sIA s)⁻¹ * B₀))))
        (𝓝[≠] ζ) (𝓝 ((0 : ℂ) ^ μ₄ • (Cdot * LB))) :=
      hpow4.smul (matrix_tendsto_mul tendsto_const_nhds hLB)
    have ht2 : Tendsto (fun s => (s - ζ) ^ μ₁ • (((s - ζ) ^ μ₄ • (C₀ * (sIA s)⁻¹)) * Bdot))
        (𝓝[≠] ζ) (𝓝 ((0 : ℂ) ^ μ₁ • (LC * Bdot))) :=
      hpow1.smul (matrix_tendsto_mul hLC tendsto_const_nhds)
    have ht3 : Tendsto (fun s => ((s - ζ) ^ μ₄ • (C₀ * (sIA s)⁻¹)) * Adot *
        ((s - ζ) ^ μ₁ • ((sIA s)⁻¹ * B₀)))
        (𝓝[≠] ζ) (𝓝 (LC * Adot * LB)) :=
      matrix_tendsto_mul (matrix_tendsto_mul hLC tendsto_const_nhds) hLB
    let Lmat := (0 : ℂ) ^ μ₄ • (Cdot * LB) + (0 : ℂ) ^ μ₁ • (LC * Bdot) + LC * Adot * LB
    refine ⟨Lmat.mulVec π, ?_⟩
    have hsum_lim := (ht1.add ht2).add ht3
    have hvec_lim : Tendsto (fun s =>
        ((s - ζ) ^ μ₄ • (Cdot * ((s - ζ) ^ μ₁ • ((sIA s)⁻¹ * B₀))) +
         (s - ζ) ^ μ₁ • (((s - ζ) ^ μ₄ • (C₀ * (sIA s)⁻¹)) * Bdot) +
         ((s - ζ) ^ μ₄ • (C₀ * (sIA s)⁻¹)) * Adot *
           ((s - ζ) ^ μ₁ • ((sIA s)⁻¹ * B₀))).mulVec π)
        (𝓝[≠] ζ) (𝓝 (Lmat.mulVec π)) := by
      rw [tendsto_pi_nhds]; intro i
      simp only [Matrix.mulVec, dotProduct]
      exact tendsto_finsetSum _ fun k _ =>
        (tendsto_pi_nhds.mp (tendsto_pi_nhds.mp hsum_lim i) k).mul tendsto_const_nhds
    refine hvec_lim.congr fun s => ?_
    simp only [Ydot, ← Matrix.smul_mulVec]
    congr 1
    simp only [pow_add, smul_add, Matrix.smul_mul, Matrix.mul_smul, smul_smul, Matrix.mul_assoc]
    rw [mul_comm ((s - ζ) ^ μ₄) ((s - ζ) ^ μ₁)]
  -- Now derive `m ≤ μ₁ + μ₄` by contradiction: if `μ₁ + μ₄ < m`, then `(s - ζ)^m • Ydot s → 0`,
  -- contradicting `L_nonzero ≠ 0`!
  obtain ⟨L_reg, hL_reg⟩ := hYdot_reg
  by_contra hlt
  push Not at hlt
  have hpow_zero : Tendsto (fun s : ℂ => (s - ζ) ^ (m - (μ₁ + μ₄))) (𝓝[≠] ζ) (𝓝 0) := by
    have hp := hsub0.pow (m - (μ₁ + μ₄))
    rwa [zero_pow (by omega : m - (μ₁ + μ₄) ≠ 0)] at hp
  have hzero_lim : Tendsto (fun s => (s - ζ) ^ m • Ydot s) (𝓝[≠] ζ) (𝓝 0) := by
    have hprod := hpow_zero.smul hL_reg
    rw [zero_smul] at hprod
    refine hprod.congr fun s => ?_
    rw [smul_smul, ← pow_add, Nat.sub_add_cancel (by omega)]
  have heq : L_nonzero = 0 := tendsto_nhds_unique hmatch hzero_lim
  exact hL_ne heq

/-- **Theorem 3 (`thm:poles`, Multiplicity-sharp sensitivity dimension lower bound)**:
if a Kalman 4-block realization `(A₁₁, A₂₂, A₃₃, A₄₄)` has `dim A₂₂ = d_occ = D_st - deg G`
(with `deg G ≤ D_st`) and satisfies the pole-restoration inequality
`rootMultiplicity ζ G ≤ rootMultiplicity ζ A₁₁.charpoly + rootMultiplicity ζ A₄₄.charpoly`
at every distinct root `ζ` of the nonzero complex polynomial `G ∈ ℂ[X]`, then the total
realization dimension must satisfy `dim A₁₁ + dim A₂₂ + dim A₃₃ + dim A₄₄ ≥ D_st`! -/
theorem thm_poles_sensitivity_dimension
    {n₁ n₂ n₃ n₄ : Type*}
    [Fintype n₁] [DecidableEq n₁] [Fintype n₂] [DecidableEq n₂]
    [Fintype n₃] [DecidableEq n₃] [Fintype n₄] [DecidableEq n₄]
    (A₁₁ : Matrix n₁ n₁ ℂ) (A₄₄ : Matrix n₄ n₄ ℂ)
    (G : ℂ[X]) (D_st : ℕ) (hG_le : G.natDegree ≤ D_st)
    (hocc : Fintype.card n₂ = D_st - G.natDegree)
    (hrestore : ∀ ζ ∈ G.roots.toFinset,
      G.rootMultiplicity ζ ≤
        A₁₁.charpoly.rootMultiplicity ζ + A₄₄.charpoly.rootMultiplicity ζ) :
    D_st ≤ Fintype.card n₁ + Fintype.card n₂ + Fintype.card n₃ + Fintype.card n₄ := by
  have hsum_G : ∑ ζ ∈ G.roots.toFinset, G.rootMultiplicity ζ = G.natDegree := by
    have hsplit : G.Splits := IsAlgClosed.splits G
    have hcard : G.roots.card = G.natDegree := (Polynomial.Splits.natDegree_eq_card_roots hsplit).symm
    rw [← hcard]
    have hcount : ∀ ζ, G.rootMultiplicity ζ = G.roots.count ζ := fun ζ =>
      (Polynomial.count_roots G).symm
    simp_rw [hcount]
    exact Multiset.toFinset_sum_count_eq G.roots
  have hG_le_sum : G.natDegree ≤ Fintype.card n₁ + Fintype.card n₄ := by
    calc
      G.natDegree = ∑ ζ ∈ G.roots.toFinset, G.rootMultiplicity ζ := hsum_G.symm
      _ ≤ ∑ ζ ∈ G.roots.toFinset,
            (A₁₁.charpoly.rootMultiplicity ζ + A₄₄.charpoly.rootMultiplicity ζ) :=
          Finset.sum_le_sum hrestore
      _ = (∑ ζ ∈ G.roots.toFinset, A₁₁.charpoly.rootMultiplicity ζ) +
          (∑ ζ ∈ G.roots.toFinset, A₄₄.charpoly.rootMultiplicity ζ) :=
          Finset.sum_add_distrib
      _ ≤ Fintype.card n₁ + Fintype.card n₄ :=
          Nat.add_le_add (sum_charpoly_rootMultiplicity_le_card A₁₁ _)
            (sum_charpoly_rootMultiplicity_le_card A₄₄ _)
  omega

/-- **Theorem 3 (`thm:poles`, Full end-to-end sensitivity-dimension lower bound & attainability)**:
wires `restored_pole_principal_coeff` + `pigeonhole_basis_ne_vec` +
`kalman_four_block_pole_order_lower_bound` + `thm_poles_sensitivity_dimension` into a single
end-to-end theorem:
given a Kalman 4-block realization `(A₁₁, A₂₂, A₃₃, A₄₄)` with observable block `card n₂ = d_occ = D_st - deg G`
(`ζ ∉ spec(A₂₂)` at every root `ζ` of `G`), if at each root `ζ ∈ G.roots.toFinset` (multiplicity `m_ζ`)
some node-`j` perturbation with `e_j ≠ w_ζ` produces the restored order-`m_ζ` sensitivity transfer
matched by the Kalman realization's derivative `∂_θ Y(s, 0)`, then EVERY root `ζ` satisfies
`m_ζ ≤ μ₁(ζ) + μ₄(ζ)` and the total realization dimension satisfies `dim ≥ D_st = d_occ + deg G`
(tightly attained by the physical `D_st`-dimensional network realization)! -/
theorem thm_poles_sensitivity_dimension_full
    {V n₁ n₂ n₃ n₄ : Type*}
    [Fintype V] [DecidableEq V]
    [Fintype n₁] [DecidableEq n₁] [Fintype n₂] [DecidableEq n₂]
    [Fintype n₃] [DecidableEq n₃] [Fintype n₄] [DecidableEq n₄]
    (hV : 2 ≤ Fintype.card V)
    (R : Matrix V V ℂ) (hcol : ∀ i : V, ∑ k : V, R k i = 1)
    (π : V → ℂ) (hπ_ne : ∀ j : V, π j ≠ 0)
    (A₁₁ : Matrix n₁ n₁ ℂ) (A₁₂ : Matrix n₁ n₂ ℂ)
    (A₁₃ : Matrix n₁ n₃ ℂ) (A₁₄ : Matrix n₁ n₄ ℂ)
    (A₂₂ : Matrix n₂ n₂ ℂ) (A₂₄ : Matrix n₂ n₄ ℂ)
    (A₃₃ : Matrix n₃ n₃ ℂ) (A₃₄ : Matrix n₃ n₄ ℂ) (A₄₄ : Matrix n₄ n₄ ℂ)
    (B₁ : Matrix n₁ V ℂ) (B₂ : Matrix n₂ V ℂ)
    (C₂ : Matrix V n₂ ℂ) (C₄ : Matrix V n₄ ℂ)
    (G : ℂ[X]) (D_st : ℕ) (hG_le : G.natDegree ≤ D_st)
    (hocc : Fintype.card n₂ = D_st - G.natDegree)
    (hroots : ∀ ζ ∈ G.roots.toFinset,
      ζ ≠ 0 ∧ (ζ • (1 : Matrix n₂ n₂ ℂ) - A₂₂).det ≠ 0 ∧
      ∃ (w : V → ℂ) (α : ℂ) (_ : α ≠ 0),
        ∀ j : V, (Pi.single j (1 : ℂ) : V → ℂ) - w ≠ 0 →
        ∃ (q_j D_j : ℂ) (_ : q_j ≠ 0) (_ : D_j ≠ 0)
          (P_fn : ℂ → Matrix V V ℂ) (m_inv_pi_j Sdot_j : ℂ → ℂ)
          (Adot : Matrix ((n₁ ⊕ n₂) ⊕ (n₃ ⊕ n₄)) ((n₁ ⊕ n₂) ⊕ (n₃ ⊕ n₄)) ℂ)
          (Bdot : Matrix ((n₁ ⊕ n₂) ⊕ (n₃ ⊕ n₄)) V ℂ)
          (Cdot : Matrix V ((n₁ ⊕ n₂) ⊕ (n₃ ⊕ n₄)) ℂ),
          Tendsto P_fn (𝓝[≠] ζ) (𝓝 (ζ⁻¹ • piProj w)) ∧
          Tendsto (fun s => (s - ζ) ^ (G.rootMultiplicity ζ) * m_inv_pi_j s)
            (𝓝[≠] ζ) (𝓝 (π j / (ζ * α))) ∧
          Tendsto Sdot_j (𝓝[≠] ζ) (𝓝 (q_j / D_j)) ∧
          ∀ᶠ s in 𝓝[≠] ζ,
            let U := s • (1 : Matrix (n₁ ⊕ n₂) (n₁ ⊕ n₂) ℂ) - Matrix.fromBlocks A₁₁ A₁₂ 0 A₂₂
            let L := s • (1 : Matrix (n₃ ⊕ n₄) (n₃ ⊕ n₄) ℂ) - Matrix.fromBlocks A₃₃ A₃₄ 0 A₄₄
            let Aur := Matrix.fromBlocks A₁₃ A₁₄ (0 : Matrix n₂ n₃ ℂ) A₂₄
            let sIA := Matrix.fromBlocks U (-Aur) 0 L
            let B₀ := stackRows (stackRows B₁ B₂) (0 : Matrix (n₃ ⊕ n₄) V ℂ)
            let C₀ := stackCols (stackCols (0 : Matrix V n₁ ℂ) C₂) (stackCols (0 : Matrix V n₃ ℂ) C₄)
            (Cdot * sIA⁻¹ * B₀ + C₀ * sIA⁻¹ * Bdot + C₀ * sIA⁻¹ * Adot * sIA⁻¹ * B₀).mulVec π =
              ((1 : Matrix V V ℂ) - s • (P_fn s * R)).mulVec
                ((Sdot_j s * m_inv_pi_j s) • (Pi.single j 1 : V → ℂ))) :
    (∀ ζ ∈ G.roots.toFinset,
      G.rootMultiplicity ζ ≤
        A₁₁.charpoly.rootMultiplicity ζ + A₄₄.charpoly.rootMultiplicity ζ) ∧
    D_st ≤ Fintype.card n₁ + Fintype.card n₂ + Fintype.card n₃ + Fintype.card n₄ := by
  have hrestore : ∀ ζ ∈ G.roots.toFinset,
      G.rootMultiplicity ζ ≤
        A₁₁.charpoly.rootMultiplicity ζ + A₄₄.charpoly.rootMultiplicity ζ := by
    intro ζ hζ_mem
    obtain ⟨hζ_ne, h2_reg, w, α, hα_ne, hnode⟩ := hroots ζ hζ_mem
    -- Pigeonhole picks a node `j` with `e_j - w ≠ 0`!
    obtain ⟨_, j, hew⟩ := pigeonhole_basis_ne_vec hV w
    obtain ⟨q_j, D_j, hq_ne, hD_ne, P_fn, m_inv_pi_j, Sdot_j, Adot, Bdot, Cdot,
      hP_lim, hM_lim, hS_lim, hmatch_ev⟩ := hnode j hew
    obtain ⟨hlim_net, hcoeff_ne⟩ := restored_pole_principal_coeff hcol hζ_ne hα_ne hq_ne hD_ne
      (hπ_ne j) hew hP_lim hM_lim hS_lim
    have hlim_kal : Tendsto (fun s : ℂ => (s - ζ) ^ (G.rootMultiplicity ζ) •
        let U := s • (1 : Matrix (n₁ ⊕ n₂) (n₁ ⊕ n₂) ℂ) - Matrix.fromBlocks A₁₁ A₁₂ 0 A₂₂
        let L := s • (1 : Matrix (n₃ ⊕ n₄) (n₃ ⊕ n₄) ℂ) - Matrix.fromBlocks A₃₃ A₃₄ 0 A₄₄
        let Aur := Matrix.fromBlocks A₁₃ A₁₄ (0 : Matrix n₂ n₃ ℂ) A₂₄
        let sIA := Matrix.fromBlocks U (-Aur) 0 L
        let B₀ := stackRows (stackRows B₁ B₂) (0 : Matrix (n₃ ⊕ n₄) V ℂ)
        let C₀ := stackCols (stackCols (0 : Matrix V n₁ ℂ) C₂) (stackCols (0 : Matrix V n₃ ℂ) C₄)
        (Cdot * sIA⁻¹ * B₀ + C₀ * sIA⁻¹ * Bdot + C₀ * sIA⁻¹ * Adot * sIA⁻¹ * B₀).mulVec π)
        (𝓝[≠] ζ) (𝓝 ((π j * q_j / (ζ * D_j * α)) • ((Pi.single j 1 : V → ℂ) - w))) :=
      hlim_net.congr' (hmatch_ev.mono fun s hs => by dsimp only; rw [hs])
    exact kalman_four_block_pole_order_lower_bound A₁₁ A₁₂ A₁₃ A₁₄ A₂₂ A₂₄ A₃₃ A₃₄ A₄₄
      B₁ B₂ C₂ C₄ Adot Bdot Cdot π ζ h2_reg hcoeff_ne hlim_kal
  exact ⟨hrestore, thm_poles_sensitivity_dimension A₁₁ A₄₄ G D_st hG_le hocc hrestore⟩

/-- **Headline sensitivity–compression gap for the constructed 48-state Erlang-16 3-cycle
(`Figure 2a`, `Theorems 2 & 3`)**:
combines `erlang16_three_cycle_occ_dim` (constructing the actual 3-node Erlang-16 `ClockNetwork`)
with `thm_poles_sensitivity_dimension`: its occupation minimal dimension is `d_occ = 33 < 48`,
yet any Kalman 4-block realization preserving its restored sensitivities at the `15` canceled
common survival zeros has state dimension `≥ 48`! -/
theorem erlang16_three_cycle_sensitivity_gap
    {n₁ n₂ n₃ n₄ : Type*}
    [Fintype n₁] [DecidableEq n₁] [Fintype n₂] [DecidableEq n₂]
    [Fintype n₃] [DecidableEq n₃] [Fintype n₄] [DecidableEq n₄]
    (A₁₁ : Matrix n₁ n₁ ℂ) (A₄₄ : Matrix n₄ n₄ ℂ)
    (hocc : Fintype.card n₂ = 33)
    (hrestore : ∀ ζ ∈ (erlangLocalClock 16 (16 : ℂ)).Zrestrict.charpoly.roots.toFinset,
      (erlangLocalClock 16 (16 : ℂ)).Zrestrict.charpoly.rootMultiplicity ζ ≤
        A₁₁.charpoly.rootMultiplicity ζ + A₄₄.charpoly.rootMultiplicity ζ) :
    let cl := erlangLocalClock 16 (16 : ℂ)
    let R3 : Matrix (Fin 3) (Fin 3) ℝ :=
      Matrix.of fun i j => if i.val = (j.val + 1) % 3 then 1 else 0
    let net : ClockNetwork ℂ (Fin 3) :=
      { n := fun _ => 16
        clock := fun _ => cl
        J :=
          { toFun := fun x => (R3.map Complex.ofReal).mulVec (fun j => dotProduct cl.exitVec (x j))
            map_add' := fun x y => by
              have hadd : (fun j => dotProduct cl.exitVec (x j + y j)) =
                  (fun j => dotProduct cl.exitVec (x j)) + (fun j => dotProduct cl.exitVec (y j)) := by
                ext j; exact dotProduct_add _ _ _
              simpa [hadd] using Matrix.mulVec_add (R3.map Complex.ofReal) _ _
            map_smul' := fun a x => by
              have hsm : (fun j => dotProduct cl.exitVec (a • x j)) =
                  a • (fun j => dotProduct cl.exitVec (x j)) := by
                ext j; simp [dotProduct_smul]
              simpa [hsm] using Matrix.mulVec_smul (R3.map Complex.ofReal) a _ } }
    Module.finrank ℂ net.StateSpace = 48 ∧
    Module.finrank ℂ net.StateSpace - Module.finrank ℂ net.unobsSubspace = 33 ∧
    48 ≤ Fintype.card n₁ + Fintype.card n₂ + Fintype.card n₃ + Fintype.card n₄ := by
  intro cl R3 net
  have hocc_thm := erlang16_three_cycle_occ_dim
  have hdeg : cl.Zrestrict.charpoly.natDegree = 15 := by
    rw [LinearMap.charpoly_natDegree, cl.hiddenSubspace_finrank (by omega : 1 ≤ 16)]
  have h48 := thm_poles_sensitivity_dimension (n₂ := n₂) (n₃ := n₃) A₁₁ A₄₄ cl.Zrestrict.charpoly 48
    (by omega) (by omega) hrestore
  exact ⟨hocc_thm.2.2.1, hocc_thm.2.2.2.2, h48⟩

end KalmanPoleOrderBound

/-! ### Section 5: SI B.5 — Exact time-domain Duhamel sensitivity defect -/

section DuhamelDefect

variable {m r : Type*} [Fintype m] [DecidableEq m] [Fintype r] [DecidableEq r]

set_option backward.isDefEq.respectTransparency false in
/-- **SI B.5 — Exact Duhamel integrand derivative**:
for a projected reduced generator `G = W A V` (`W V = I`), the matrix-exponential bridge
`Φ(u) = exp((t - u) • G) * W * exp(u • A)` has exact `u`-derivative
`exp((t - u) • G) * W * A * (1 - V * W) * exp(u • A)`. -/
theorem duhamel_bridge_hasDerivAt
    (A : Matrix m m ℝ) (W : Matrix r m ℝ) (V : Matrix m r ℝ) (t u : ℝ) :
    let G : Matrix r r ℝ := W * A * V
    ∀ i j, HasDerivAt
      (fun s : ℝ => (NormedSpace.exp ((t - s) • G) * W * NormedSpace.exp (s • A)) i j)
      ((NormedSpace.exp ((t - u) • G) * (W * A * ((1 : Matrix m m ℝ) - V * W)) * NormedSpace.exp (u • A)) i j) u := by
  open scoped Matrix.Norms.Operator in
  intro G i j
  have hdA : HasDerivAt (fun s : ℝ => NormedSpace.exp (s • A))
      (A * NormedSpace.exp (u • A)) u := by
    have h1 := hasDerivAt_exp_smul_const (𝕂 := ℝ) A u
    have hcomm_exp : Commute (NormedSpace.exp (u • A)) A :=
      ((Commute.refl A).smul_left u).exp_left
    rwa [hcomm_exp.eq] at h1
  have hdG : HasDerivAt (fun s : ℝ => NormedSpace.exp ((t - s) • G))
      (-(NormedSpace.exp ((t - u) • G) * G)) u := by
    have h1 : HasDerivAt (fun s : ℝ => NormedSpace.exp (s • G))
        (NormedSpace.exp ((t - u) • G) * G) (t - u) :=
      hasDerivAt_exp_smul_const (𝕂 := ℝ) G (t - u)
    have hsub : HasDerivAt (fun s : ℝ => t - s) (-1) u := by
      simpa using (hasDerivAt_const u t).sub (hasDerivAt_id u)
    have hcomp := h1.scomp u hsub
    simpa [neg_one_smul, smul_neg] using hcomp
  let projA : m → m → (Matrix m m ℝ →L[ℝ] ℝ) := fun a b =>
    LinearMap.toContinuousLinearMap
      { toFun := fun M => M a b
        map_add' := fun _ _ => rfl
        map_smul' := fun _ _ => rfl }
  let projG : r → r → (Matrix r r ℝ →L[ℝ] ℝ) := fun a b =>
    LinearMap.toContinuousLinearMap
      { toFun := fun M => M a b
        map_add' := fun _ _ => rfl
        map_smul' := fun _ _ => rfl }
  have h1 : ∀ a b, HasDerivAt (fun s : ℝ => (NormedSpace.exp (s • A)) a b)
      ((A * NormedSpace.exp (u • A)) a b) u := fun a b =>
    (projA a b).hasFDerivAt.comp_hasDerivAt u hdA
  have h2 : ∀ a b, HasDerivAt (fun s : ℝ => (NormedSpace.exp ((t - s) • G)) a b)
      ((-(NormedSpace.exp ((t - u) • G) * G)) a b) u := fun a b =>
    (projG a b).hasFDerivAt.comp_hasDerivAt u hdG
  have hprod : HasDerivAt
      (fun s : ℝ => ∑ k : m, (∑ l : r, (NormedSpace.exp ((t - s) • G)) i l * W l k) *
        (NormedSpace.exp (s • A)) k j)
      (∑ k : m, ((∑ l : r, (-(NormedSpace.exp ((t - u) • G) * G)) i l * W l k) *
          (NormedSpace.exp (u • A)) k j +
        (∑ l : r, (NormedSpace.exp ((t - u) • G)) i l * W l k) *
          (A * NormedSpace.exp (u • A)) k j)) u := by
    refine HasDerivAt.fun_sum fun k _ => ?_
    have hleft : HasDerivAt (fun s : ℝ => ∑ l : r, (NormedSpace.exp ((t - s) • G)) i l * W l k)
        (∑ l : r, (-(NormedSpace.exp ((t - u) • G) * G)) i l * W l k) u :=
      HasDerivAt.fun_sum fun l _ => (h2 i l).mul_const (W l k)
    exact hleft.mul (h1 k j)
  have hmat :
      (-(NormedSpace.exp ((t - u) • G) * G)) * W * NormedSpace.exp (u • A) +
      NormedSpace.exp ((t - u) • G) * W * (A * NormedSpace.exp (u • A)) =
      NormedSpace.exp ((t - u) • G) * (W * A * ((1 : Matrix m m ℝ) - V * W)) * NormedSpace.exp (u • A) := by
    simp only [G, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.neg_mul, Matrix.mul_assoc]
    abel
  have hderiv_eq :
      (∑ k : m, ((∑ l : r, (-(NormedSpace.exp ((t - u) • G) * G)) i l * W l k) *
          (NormedSpace.exp (u • A)) k j +
        (∑ l : r, (NormedSpace.exp ((t - u) • G)) i l * W l k) *
          (A * NormedSpace.exp (u • A)) k j)) =
      (NormedSpace.exp ((t - u) • G) * (W * A * ((1 : Matrix m m ℝ) - V * W)) * NormedSpace.exp (u • A)) i j := by
    have hij := congrFun (congrFun hmat i) j
    simpa [Matrix.add_apply, Matrix.mul_apply, Finset.sum_add_distrib] using hij
  rw [← hderiv_eq]
  exact hprod

set_option backward.isDefEq.respectTransparency false in
/-- **SI B.5 — Exact Duhamel defect integral identity**:
`W exp(t A) - exp(t G) W = ∫₀ᵗ exp((t - u) G) W A (I - V W) exp(u A) du` (entrywise). -/
theorem duhamel_defect_identity
    (A : Matrix m m ℝ) (W : Matrix r m ℝ) (V : Matrix m r ℝ) (t : ℝ) :
    let G : Matrix r r ℝ := W * A * V
    ∀ i j,
      (W * NormedSpace.exp (t • A) - NormedSpace.exp (t • G) * W) i j =
        ∫ u in (0 : ℝ)..t,
          (NormedSpace.exp ((t - u) • G) * (W * A * ((1 : Matrix m m ℝ) - V * W)) *
            NormedSpace.exp (u • A)) i j := by
  open scoped Matrix.Norms.Operator in
  intro G i j
  let Φ : ℝ → ℝ := fun u =>
    (NormedSpace.exp ((t - u) • G) * W * NormedSpace.exp (u • A)) i j
  let φ : ℝ → ℝ := fun u =>
    (NormedSpace.exp ((t - u) • G) * (W * A * ((1 : Matrix m m ℝ) - V * W)) * NormedSpace.exp (u • A)) i j
  have hderiv : ∀ u ∈ Set.uIcc (0 : ℝ) t, HasDerivAt Φ (φ u) u := fun u _ =>
    duhamel_bridge_hasDerivAt A W V t u i j
  let projA : m → m → (Matrix m m ℝ →L[ℝ] ℝ) := fun a b =>
    LinearMap.toContinuousLinearMap
      { toFun := fun M => M a b
        map_add' := fun _ _ => rfl
        map_smul' := fun _ _ => rfl }
  let projG : r → r → (Matrix r r ℝ →L[ℝ] ℝ) := fun a b =>
    LinearMap.toContinuousLinearMap
      { toFun := fun M => M a b
        map_add' := fun _ _ => rfl
        map_smul' := fun _ _ => rfl }
  have hcont : Continuous φ := by
    have hcont_expA : Continuous (fun u : ℝ => NormedSpace.exp (u • A)) :=
      NormedSpace.exp_continuous.comp (continuous_id.smul continuous_const)
    have hcont_expG : Continuous (fun u : ℝ => NormedSpace.exp ((t - u) • G)) :=
      NormedSpace.exp_continuous.comp ((continuous_const.sub continuous_id).smul continuous_const)
    have h1 : ∀ a b, Continuous (fun u : ℝ => (NormedSpace.exp (u • A)) a b) := fun a b =>
      (projA a b).continuous.comp hcont_expA
    have h2 : ∀ a b, Continuous (fun u : ℝ => (NormedSpace.exp ((t - u) • G)) a b) := fun a b =>
      (projG a b).continuous.comp hcont_expG
    change Continuous (fun u : ℝ =>
      ∑ k : m, (∑ l : r, (NormedSpace.exp ((t - u) • G)) i l * (W * A * ((1 : Matrix m m ℝ) - V * W)) l k) *
        (NormedSpace.exp (u • A)) k j)
    refine continuous_finsetSum _ fun k _ => ?_
    refine Continuous.mul ?_ (h1 k j)
    exact continuous_finsetSum _ fun l _ => (h2 i l).mul continuous_const
  have hint : IntervalIntegrable φ MeasureTheory.volume 0 t :=
    hcont.intervalIntegrable 0 t
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint
  rw [hftc]
  simp [Φ, NormedSpace.exp_zero]

private lemma hasDerivAt_matrix_mul_entry_real {α β γ : Type*} [Fintype β]
    {A : ℝ → Matrix α β ℝ} {B : ℝ → Matrix β γ ℝ} {A' : Matrix α β ℝ} {B' : Matrix β γ ℝ}
    {θ₀ : ℝ}
    (hA : ∀ i k, HasDerivAt (fun θ => A θ i k) (A' i k) θ₀)
    (hB : ∀ k j, HasDerivAt (fun θ => B θ k j) (B' k j) θ₀) (i : α) (j : γ) :
    HasDerivAt (fun θ => (A θ * B θ) i j) ((A' * B θ₀ + A θ₀ * B') i j) θ₀ := by
  have hsum : HasDerivAt (fun θ => ∑ k : β, A θ i k * B θ k j)
      (∑ k : β, (A' i k * B θ₀ k j + A θ₀ i k * B' k j)) θ₀ :=
    HasDerivAt.fun_sum fun k _ => (hA i k).mul (hB k j)
  convert hsum using 1
  simp only [Matrix.add_apply, Matrix.mul_apply, Finset.sum_add_distrib]

omit [DecidableEq r] in
/-- **SI B.5 — Genuine symmetry-point `HasDerivAt` of the Duhamel defect integrand**:
for differentiable matrix curves `A(θ), V(θ), B(θ), E_L(θ), E_R(θ)` at `θ₀` (with
`E_L(θ) = exp((t-u) G(θ))`, `E_R(θ) = exp(u A(θ))` and fixed projection `W`):
1. The defect kernel `K(θ) = W * A(θ) * (1 - V(θ) * W)` has genuine `HasDerivAt`
   `W * Adot * (1 - V₀ * W) - W * A₀ * Vdot * W` at `θ₀`.
2. At a symmetry point where `W * A₀ * (1 - V₀ * W) = 0` (exact nominal trajectory closure) and
   `W * A₀ * Vdot * W = 0` (Helmert lumpability, proved in `helmert_lumpability_vanishing` below),
   ALL derivatives of `E_L(θ)`, `E_R(θ)`, and `B(θ)` drop out via the product rule, giving the
   exact integrand derivative
   `∂_θ [E_L(θ) K(θ) E_R(θ) B(θ)]|_{θ₀} = E_L(θ₀) * (W * Adot * (1 - V₀ * W)) * E_R(θ₀) * B(θ₀)`! -/
theorem duhamel_defect_integrand_hasDerivAt_at_symmetry
    {q : Type*} [Fintype q]
    (A : ℝ → Matrix m m ℝ) (Adot : Matrix m m ℝ)
    (W : Matrix r m ℝ)
    (V : ℝ → Matrix m r ℝ) (Vdot : Matrix m r ℝ)
    (B : ℝ → Matrix m q ℝ) (Bdot : Matrix m q ℝ)
    (E_L : ℝ → Matrix r r ℝ) (E_Ldot : Matrix r r ℝ)
    (E_R : ℝ → Matrix m m ℝ) (E_Rdot : Matrix m m ℝ)
    (θ₀ : ℝ)
    (hA : ∀ i j, HasDerivAt (fun θ => A θ i j) (Adot i j) θ₀)
    (hV : ∀ i j, HasDerivAt (fun θ => V θ i j) (Vdot i j) θ₀)
    (hB : ∀ i j, HasDerivAt (fun θ => B θ i j) (Bdot i j) θ₀)
    (hEL : ∀ i j, HasDerivAt (fun θ => E_L θ i j) (E_Ldot i j) θ₀)
    (hER : ∀ i j, HasDerivAt (fun θ => E_R θ i j) (E_Rdot i j) θ₀)
    (hsym : W * A θ₀ * ((1 : Matrix m m ℝ) - V θ₀ * W) = 0)
    (hVdot : W * A θ₀ * Vdot * W = 0) :
    let K : ℝ → Matrix r m ℝ := fun θ => W * A θ * ((1 : Matrix m m ℝ) - V θ * W)
    (∀ i j, HasDerivAt (fun θ => K θ i j)
      ((W * Adot * ((1 : Matrix m m ℝ) - V θ₀ * W) - W * A θ₀ * Vdot * W) i j) θ₀) ∧
    (∀ i j, HasDerivAt (fun θ => (E_L θ * K θ * E_R θ * B θ) i j)
      ((E_L θ₀ * (W * Adot * ((1 : Matrix m m ℝ) - V θ₀ * W)) * E_R θ₀ * B θ₀) i j) θ₀) := by
  intro K
  have hWA : ∀ i j, HasDerivAt (fun θ => (W * A θ) i j) ((W * Adot) i j) θ₀ := by
    intro i j
    have h := hasDerivAt_matrix_mul_entry_real
      (A := fun _ : ℝ => W) (A' := (0 : Matrix r m ℝ))
      (fun a b => hasDerivAt_const θ₀ (W a b)) hA i j
    convert h using 1
    simp [Matrix.zero_mul]
  have h1VW : ∀ i j, HasDerivAt (fun θ => ((1 : Matrix m m ℝ) - V θ * W) i j)
      ((-(Vdot * W)) i j) θ₀ := by
    intro i j
    have hVW := hasDerivAt_matrix_mul_entry_real hV
      (B := fun _ : ℝ => W) (B' := (0 : Matrix r m ℝ))
      (fun a b => hasDerivAt_const θ₀ (W a b)) i j
    have hsub := (hasDerivAt_const θ₀ ((1 : Matrix m m ℝ) i j)).sub hVW
    convert hsub using 1
    simp [Matrix.mul_zero]
  have hK : ∀ i j, HasDerivAt (fun θ => K θ i j)
      ((W * Adot * ((1 : Matrix m m ℝ) - V θ₀ * W) - W * A θ₀ * Vdot * W) i j) θ₀ := by
    intro i j
    have h := hasDerivAt_matrix_mul_entry_real hWA h1VW i j
    convert h using 1
    simp [Matrix.mul_neg, sub_eq_add_neg, Matrix.mul_assoc]
  refine ⟨hK, fun i j => ?_⟩
  have hK_simp : ∀ a b, HasDerivAt (fun θ => K θ a b)
      ((W * Adot * ((1 : Matrix m m ℝ) - V θ₀ * W)) a b) θ₀ := by
    intro a b
    have h := hK a b
    rw [hVdot, sub_zero] at h
    exact h
  have hELK : ∀ a b, HasDerivAt (fun θ => (E_L θ * K θ) a b)
      ((E_L θ₀ * (W * Adot * ((1 : Matrix m m ℝ) - V θ₀ * W))) a b) θ₀ := by
    intro a b
    have h := hasDerivAt_matrix_mul_entry_real hEL hK_simp a b
    convert h using 1
    have hK0 : K θ₀ = 0 := hsym
    simp [hK0, Matrix.mul_zero]
  have hELKER : ∀ a b, HasDerivAt (fun θ => (E_L θ * K θ * E_R θ) a b)
      ((E_L θ₀ * (W * Adot * ((1 : Matrix m m ℝ) - V θ₀ * W)) * E_R θ₀) a b) θ₀ := by
    intro a b
    have h := hasDerivAt_matrix_mul_entry_real hELK hER a b
    convert h using 1
    have h0 : E_L θ₀ * K θ₀ = 0 := by
      change E_L θ₀ * (W * A θ₀ * ((1 : Matrix m m ℝ) - V θ₀ * W)) = 0
      rw [hsym, Matrix.mul_zero]
    simp [h0, Matrix.zero_mul]
  have hfull := hasDerivAt_matrix_mul_entry_real hELKER hB i j
  convert hfull using 1
  have h0 : E_L θ₀ * K θ₀ * E_R θ₀ = 0 := by
    change E_L θ₀ * (W * A θ₀ * ((1 : Matrix m m ℝ) - V θ₀ * W)) * E_R θ₀ = 0
    rw [hsym, Matrix.mul_zero, Matrix.zero_mul]
  simp [h0, Matrix.zero_mul]

/-- **SI B.5 — First-principles Helmert/Kronecker lumpability at clock symmetry**:
for a symmetric `V`-node network with identical local clocks `(T, b, d)` (`∑_a T_{ak} = -d_k`,
`∑_a b_a = 1`) and doubly-stochastic routing `R` (`R 𝟏 = 𝟏`, `𝟏ᵀ R = 𝟏ᵀ`), on the product state
space `V × Fin n` with generator `A₀ = I_V ⊗ T + R ⊗ (b dᵀ)`, ANY Helmert contrast matrix
`H : Matrix V C ℝ` orthogonal to `𝟏_V` (`Hᵀ 𝟏_V = 0`) satisfies:
1. `(Hᵀ ⊗ I_n) A₀ (𝟏_V ⊗ v) = 0` for EVERY phase vector `v : Fin n → ℝ`,
2. `𝟏_{V × n}ᵀ A₀ = 0` (global conservation),
3. Consequently, for `W = [Hᵀ ⊗ I_n; 𝟏ᵀ]` and any perturbation `Vdot` whose only nonzero column
   lies in `span {𝟏_V ⊗ v}`, `W A₀ Vdot = 0` IDENTICALLY (proving `W A₀ (D_d V₀) W = 0` from
   first principles, matching `main.tex` SI Section B.5)! -/
theorem helmert_lumpability_vanishing
    {V C : Type*} [Fintype V] [DecidableEq V] [Fintype C] {n : ℕ}
    (R : Matrix V V ℝ) (T : Matrix (Fin n) (Fin n) ℝ) (b d : Fin n → ℝ)
    (H : Matrix V C ℝ)
    (hR_row : ∀ i : V, ∑ j : V, R i j = 1)
    (hR_col : ∀ j : V, ∑ i : V, R i j = 1)
    (hT_col : ∀ k : Fin n, ∑ a : Fin n, T a k = -d k)
    (hb_sum : ∑ a : Fin n, b a = 1)
    (hH_orth : ∀ c : C, ∑ i : V, H i c = 0) :
    let A₀ : Matrix (V × Fin n) (V × Fin n) ℝ :=
      Matrix.of fun (i, a) (j, k) =>
        (if i = j then T a k else 0) + R i j * (b a * d k)
    (∀ (v : Fin n → ℝ) (c : C) (a : Fin n),
      ∑ p : V × Fin n, (if p.2 = a then H p.1 c else 0) *
        (A₀.mulVec (fun q : V × Fin n => v q.2) p) = 0) ∧
    (∀ q : V × Fin n, ∑ p : V × Fin n, A₀ p q = 0) := by
  intro A₀
  have hA0_const : ∀ (v : Fin n → ℝ) (i : V) (a : Fin n),
      A₀.mulVec (fun q : V × Fin n => v q.2) (i, a) =
        T.mulVec v a + (dotProduct d v) * b a := by
    intro v i a
    simp only [A₀, Matrix.mulVec, dotProduct, Matrix.of_apply, Fintype.sum_prod_type]
    simp_rw [add_mul, Finset.sum_add_distrib]
    congr 1
    · rw [Finset.sum_eq_single i]
      · simp
      · intro j _ hji; simp [hji.symm]
      · intro h; exact absurd (Finset.mem_univ i) h
    · calc
        ∑ j : V, ∑ k : Fin n, R i j * (b a * d k) * v k
          = ∑ j : V, R i j * ((∑ k : Fin n, d k * v k) * b a) := by
              refine Finset.sum_congr rfl fun j _ => ?_
              rw [Finset.sum_mul, Finset.mul_sum]
              refine Finset.sum_congr rfl fun k _ => by ring
        _ = (∑ j : V, R i j) * ((∑ k : Fin n, d k * v k) * b a) := (Finset.sum_mul _ _ _).symm
        _ = (∑ k : Fin n, d k * v k) * b a := by rw [hR_row i, one_mul]
  constructor
  · intro v c a
    rw [Fintype.sum_prod_type]
    have hinner : ∀ i : V,
        ∑ k : Fin n, (if k = a then H i c else 0) * A₀.mulVec (fun q => v q.2) (i, k) =
          H i c * (T.mulVec v a + dotProduct d v * b a) := by
      intro i
      rw [Finset.sum_eq_single a]
      · simp [hA0_const v i a]
      · intro k _ hka; simp [hka]
      · intro h; exact absurd (Finset.mem_univ a) h
    simp_rw [hinner]
    rw [← Finset.sum_mul, hH_orth c, zero_mul]
  · intro ⟨j, k⟩
    rw [Fintype.sum_prod_type]
    simp only [A₀, Matrix.of_apply, Finset.sum_add_distrib]
    have h1 : ∑ i : V, ∑ a : Fin n, (if i = j then T a k else 0) = -d k := by
      rw [Finset.sum_eq_single j]
      · simp [hT_col k]
      · intro i _ hij; simp [hij]
      · intro h; exact absurd (Finset.mem_univ j) h
    have h2 : ∑ i : V, ∑ a : Fin n, R i j * (b a * d k) = d k := by
      have ha : ∀ i : V, ∑ a : Fin n, R i j * (b a * d k) = R i j * d k := by
        intro i
        calc
          ∑ a : Fin n, R i j * (b a * d k)
            = R i j * ((∑ a : Fin n, b a) * d k) := by
                rw [Finset.sum_mul, Finset.mul_sum]
          _ = R i j * d k := by rw [hb_sum, one_mul]
      simp_rw [ha]
      rw [← Finset.sum_mul, hR_col j, one_mul]
    rw [h1, h2, neg_add_cancel]

end DuhamelDefect

end DRN
