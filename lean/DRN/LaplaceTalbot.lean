import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Cotangent
import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.NumberTheory.ZetaValues
import Mathlib.Data.Matrix.Block
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.Tactic
import DRN.MathlibExt.MetzlerSemigroup
import DRN.MathlibExt.ErlangPhaseType
import DRN.MathlibExt.RationalTransfer

/-!
# Exact Laplace–Schur Reduction and Sector-Dependent Talbot Convergence

Formalizes **Proposition 3** (`prop:talbot`) from Supplementary Section A.3:

* **Part (1) — Exact `V × V` Schur reduction, age conditioning, and resolvent derivatives:**
  * `DRN.schur_matrix_invertible` & `DRN.schur_spectral_radius_lt_one`: under column-stochastic `R`
    and `‖φ_i‖ < 1` (established for mixed-Erlang clocks at `Re(s) > 0` by
    `mixedErlangLaplace_norm_lt_one`), every eigenvalue of `R diag(φ)` has modulus `< 1` and
    `M(s) = I_V - R diag(φ(s))` is nonsingular.
  * `DRN.prop_talbot_schur_reduction`: exact block-Schur identity `D_exit X = diag(φ) M⁻¹` and
    `C X = diag(S) M⁻¹` for `(sI - T - B R D_exit) X = B`.
  * `DRN.prop_talbot_woodbury_resolvent`: exact Woodbury inverse
    `(sI - T - B R D_exit)⁻¹ = L + L B M⁻¹ R D_exit L` and exact age-conditioned occupation
    resolvent `P_age(s; a) = diag(S_a) + P(s) R diag(φ_a)`.
  * `DRN.hasDerivAt_schur_resolvent` & `DRN.hasDerivAt_full_resolvent`: genuine entrywise
    `HasDerivAt` identities for `∂(diag S * M⁻¹) = diag(∂S) M⁻¹ - P (∂M) M⁻¹` and
    `∂(C (sI - A)⁻¹ B) = C L (∂A) L B + C L ∂B`.
* **Part (2) — Exact Erlang-`K` spectral sector & spectrum completeness:**
  * `DRN.erlangCycleGen`, `DRN.erlangCycle_eigenvector`, `DRN.erlangCycle_eigenvectors_orthog`,
    and `DRN.erlangCycle_spectrum_complete`: exact DFT eigenbasis and complete spectrum
    classification `spec(A) = {K (e^{2π i j / (VK)} - 1) | 0 ≤ j < VK}` (together with
    `gershgorin_metzler_re_neg_of_ne_zero` in `MetzlerSemigroup.lean`).
  * `DRN.erlangCycle_eigenvalue_phase_identity` & `DRN.erlangCycle_max_sector_angle`: exact
    trigonometric identity and maximal sector half-angle `|arg(-λ_j)| ≤ π/2 - π/(VK)` attained
    at both `j = 1` and `j = VK - 1`.
* **Part (3) — Talbot contour, midpoint kernel bounds, ray tail, convergence, and certificate:**
  * `DRN.talbotQ`, `DRN.talbotZ`, `DRN.talbotRect`, `DRN.talbotMidpointQuad`.
  * `DRN.midpoint_kernel_horizontal_bound`, `DRN.midpoint_kernel_horizontal_bound_lower`,
    `DRN.midpoint_kernel_vertical_bound`, `DRN.midpoint_kernel_vertical_bound_right`: exact
    strip-decay bounds on all four edges of `R_d = [-π, π] × [-d, d]`.
  * `DRN.talbot_ray_tail_bound`: exact improper-integral tail decay `O(e^{-η b N} / N)` on
    appended sector-clearing rays.
  * `DRN.talbot_midpoint_quadrature_error_from_residue` & `DRN.prop_talbot_geometric_convergence`:
    wires the four edge bounds and ray tail bound into geometric convergence `≤ C_* exp(-c N)`
    with `c = min(d - η M_q, η b) > 0` for `P_N - P`, `D_θ P_N - D_θ P`, and reverse-mode
    cotangent products.
  * `DRN.talbotQ_cot_series` & `DRN.talbot_contour_exists_for_any_sector`: proves via the
    Mittag-Leffler cotangent series that stiffness-independent contour parameters `(σ, μ, κ, ν,
    d, b, η)` exist on a genuine 2D complex rectangle `talbotRect d` avoiding `Σ_α` for every
    `0 ≤ α < π/2`.
  * `DRN.weideman_talbot_explicit_certificate`: full 2D complex-analytic certificate directly on
    `talbotQ (-0.6122) 0.5017 0.6407 0.2645 u` for every `u ∈ talbotRect 0.35`, proving sector
    clearance `α ≤ 0.15`, `Re q(u) < 0.278`, `Re q(±π + i v) < -0.5`, and rate `c > 0.072`.
-/

namespace DRN

open scoped BigOperators Matrix Real Topology
open Matrix Finset Complex MeasureTheory Filter

section Part1SchurReduction

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- Every complex eigenvalue `μ` of `R * diag φ` (with column-stochastic `R` and `∀ j, ‖φ j‖ < 1`)
satisfies `‖μ‖ < 1`, i.e., `ρ(R diag φ) < 1` (`Proposition 3, Part 1`). -/
theorem schur_spectral_radius_lt_one {R : Matrix V V ℝ} (hR : IsColStochastic R)
    {φ : V → ℂ} (hφ : ∀ j, ‖φ j‖ < 1)
    {μ : ℂ} {v : V → ℂ} (hv : v ≠ 0)
    (heig : ((R.map Complex.ofReal) * Matrix.diagonal φ).mulVec v = μ • v) :
    ‖μ‖ < 1 := by
  have hle : ‖μ‖ * ∑ i : V, ‖v i‖ ≤ ∑ j : V, ‖φ j‖ * ‖v j‖ := by
    calc
      ‖μ‖ * ∑ i : V, ‖v i‖
        = ∑ i : V, ‖μ * v i‖ := by
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => by rw [norm_mul]
      _ = ∑ i : V, ‖∑ j : V, (R i j : ℂ) * φ j * v j‖ := by
            refine Finset.sum_congr rfl fun i _ => ?_
            have hi := congrFun heig i
            simpa [Matrix.mulVec, dotProduct, Matrix.mul_diagonal, Matrix.map_apply,
              Pi.smul_apply, smul_eq_mul, mul_assoc] using congrArg norm hi.symm
      _ ≤ ∑ i : V, ∑ j : V, ‖(R i j : ℂ) * φ j * v j‖ :=
            Finset.sum_le_sum fun i _ => norm_sum_le _ _
      _ = ∑ i : V, ∑ j : V, R i j * (‖φ j‖ * ‖v j‖) := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            rw [norm_mul, norm_mul, Complex.norm_real, Real.norm_of_nonneg (hR.1 i j), mul_assoc]
      _ = ∑ j : V, ∑ i : V, R i j * (‖φ j‖ * ‖v j‖) := Finset.sum_comm
      _ = ∑ j : V, (∑ i : V, R i j) * (‖φ j‖ * ‖v j‖) :=
            Finset.sum_congr rfl fun j _ => by rw [Finset.sum_mul]
      _ = ∑ j : V, ‖φ j‖ * ‖v j‖ :=
            Finset.sum_congr rfl fun j _ => by rw [hR.2 j, one_mul]
  have hex : ∃ j : V, v j ≠ 0 := by
    by_contra hall; push Not at hall; exact hv (funext hall)
  obtain ⟨j0, hj0⟩ := hex
  have hlt : ∑ j : V, ‖φ j‖ * ‖v j‖ < ∑ j : V, ‖v j‖ := by
    refine Finset.sum_lt_sum ?_ ⟨j0, Finset.mem_univ j0, ?_⟩
    · intro j _
      calc ‖φ j‖ * ‖v j‖ ≤ 1 * ‖v j‖ := mul_le_mul_of_nonneg_right (hφ j).le (norm_nonneg _)
        _ = ‖v j‖ := one_mul _
    · calc ‖φ j0‖ * ‖v j0‖ < 1 * ‖v j0‖ := mul_lt_mul_of_pos_right (hφ j0) (norm_pos_iff.mpr hj0)
        _ = ‖v j0‖ := one_mul _
  have hsum_pos : 0 < ∑ i : V, ‖v i‖ :=
    Finset.sum_pos' (fun i _ => norm_nonneg (v i)) ⟨j0, Finset.mem_univ j0, norm_pos_iff.mpr hj0⟩
  nlinarith

/-- Column-stochastic `R` multiplied by `diag φ` with `∀ j, ‖φ j‖ < 1` is strictly `ℓ₁`-contractive,
so `M = 1 - R * diag φ` has trivial kernel and is invertible (`Proposition 3, Part 1`). -/
theorem schur_matrix_invertible {R : Matrix V V ℝ} (hR : IsColStochastic R)
    {φ : V → ℂ} (hφ : ∀ j, ‖φ j‖ < 1) :
    IsUnit (1 - (R.map Complex.ofReal) * Matrix.diagonal φ).det := by
  let M : Matrix V V ℂ := 1 - (R.map Complex.ofReal) * Matrix.diagonal φ
  rw [← Matrix.isUnit_iff_isUnit_det]
  have hinj : Function.Injective M.mulVec := by
    intro v₁ v₂ h12
    have hv : M.mulVec (v₁ - v₂) = 0 := by rw [Matrix.mulVec_sub, h12, sub_self]
    apply sub_eq_zero.mp
    set v := v₁ - v₂
    by_contra hv0
    have heig : ((R.map Complex.ofReal) * Matrix.diagonal φ).mulVec v = (1 : ℂ) • v := by
      rw [one_smul]
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_zero] at hv
      exact hv.symm
    have hlt := schur_spectral_radius_lt_one hR hφ hv0 heig
    simp at hlt
  exact (Matrix.mulVec_injective_iff_isUnit (A := M)).mp hinj

/-- **Proposition 3 (`prop:talbot`, Part 1a — Exact `V × V` Schur reduction)**:
Given `T, B, C, D_exit, R` over complex matrices with `X` solving `(s I - T - B R D_exit) X = B`,
local transforms `D_exit (sI - T)⁻¹ B = diag φ` and `C (sI - T)⁻¹ B = diag S`, and invertible
`M = I - R diag φ`:
1. `D_exit * X = diag φ * M⁻¹`,
2. `C * X = diag S * M⁻¹` (exact observable-space occupation resolvent). -/
theorem prop_talbot_schur_reduction
    {D : Type*} [Fintype D] [DecidableEq D]
    (s : ℂ) (T : Matrix D D ℂ) (B : Matrix D V ℂ) (C : Matrix V D ℂ)
    (Dexit : Matrix V D ℂ) (R : Matrix V V ℂ) (X : Matrix D V ℂ)
    (φ S : V → ℂ)
    (hT : IsUnit (s • (1 : Matrix D D ℂ) - T).det)
    (hX : (s • (1 : Matrix D D ℂ) - T - B * R * Dexit) * X = B)
    (hφ : Dexit * (s • (1 : Matrix D D ℂ) - T)⁻¹ * B = Matrix.diagonal φ)
    (hS : C * (s • (1 : Matrix D D ℂ) - T)⁻¹ * B = Matrix.diagonal S)
    (hM : IsUnit (1 - R * Matrix.diagonal φ).det) :
    let M : Matrix V V ℂ := 1 - R * Matrix.diagonal φ
    Dexit * X = Matrix.diagonal φ * M⁻¹ ∧
    C * X = Matrix.diagonal S * M⁻¹ := by
  intro M
  let L : Matrix D D ℂ := (s • (1 : Matrix D D ℂ) - T)⁻¹
  have hLmul : L * (s • (1 : Matrix D D ℂ) - T) = 1 := Matrix.nonsing_inv_mul _ hT
  have hXeq : X = L * B * (1 + R * (Dexit * X)) := by
    have hrearr : (s • (1 : Matrix D D ℂ) - T) * X = B + B * R * Dexit * X := by
      have h1 : (s • (1 : Matrix D D ℂ) - T) * X - B * R * Dexit * X = B := by
        simpa [Matrix.sub_mul] using hX
      exact eq_add_of_sub_eq h1
    calc
      X = 1 * X := (Matrix.one_mul X).symm
      _ = L * (s • (1 : Matrix D D ℂ) - T) * X := by rw [hLmul]
      _ = L * ((s • (1 : Matrix D D ℂ) - T) * X) := by rw [Matrix.mul_assoc]
      _ = L * (B + B * R * Dexit * X) := by rw [hrearr]
      _ = L * B + L * B * R * (Dexit * X) := by simp only [Matrix.mul_add, Matrix.mul_assoc]
      _ = L * B * (1 + R * (Dexit * X)) := by
            simp only [Matrix.mul_add, Matrix.mul_one, Matrix.mul_assoc]
  have hDX_eq : Dexit * X = Matrix.diagonal φ * (1 + R * (Dexit * X)) := by
    calc
      Dexit * X = Dexit * (L * B * (1 + R * (Dexit * X))) := by rw [← hXeq]
      _ = (Dexit * L * B) * (1 + R * (Dexit * X)) := by simp only [Matrix.mul_assoc]
      _ = Matrix.diagonal φ * (1 + R * (Dexit * X)) := by rw [hφ]
  have hM_right : (1 + R * (Dexit * X)) = M⁻¹ := by
    have hprod : M * (1 + R * (Dexit * X)) = 1 := by
      calc
        M * (1 + R * (Dexit * X))
          = (1 - R * Matrix.diagonal φ) * (1 + R * (Dexit * X)) := rfl
        _ = 1 + R * (Dexit * X) - R * (Matrix.diagonal φ * (1 + R * (Dexit * X))) := by
              simp only [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc]
        _ = 1 + R * (Dexit * X) - R * (Dexit * X) := by rw [← hDX_eq]
        _ = 1 := add_sub_cancel_right _ _
    have hMinv : M⁻¹ * M = 1 := Matrix.nonsing_inv_mul M hM
    calc
      1 + R * (Dexit * X) = 1 * (1 + R * (Dexit * X)) := (Matrix.one_mul _).symm
      _ = (M⁻¹ * M) * (1 + R * (Dexit * X)) := by rw [hMinv]
      _ = M⁻¹ * (M * (1 + R * (Dexit * X))) := by rw [Matrix.mul_assoc]
      _ = M⁻¹ * 1 := by rw [hprod]
      _ = M⁻¹ := Matrix.mul_one _
  constructor
  · rw [hDX_eq, hM_right]
  · calc
      C * X = C * (L * B * (1 + R * (Dexit * X))) := by rw [← hXeq]
      _ = (C * L * B) * (1 + R * (Dexit * X)) := by simp only [Matrix.mul_assoc]
      _ = Matrix.diagonal S * M⁻¹ := by rw [hS, hM_right]

/-- **Proposition 3 (`prop:talbot`, Part 1b — Exact Woodbury resolvent and age-conditioned
resolvent `P_age(s; a) = diag(S_a) + P(s) R diag(φ_a)`)**:
Given invertible `sI - T` and `M = I - R diag φ` with `D_exit L B = diag φ`, `C L B = diag S`,
and aged-cohort entry matrix `B_a` with `C L B_a = diag S_a` and `D_exit L B_a = diag φ_a`:
1. `sI - T - B R D_exit` is nonsingular with exact Woodbury inverse
   `(sI - T - B R D_exit)⁻¹ = L + L B M⁻¹ R D_exit L`,
2. The age-conditioned observable resolvent satisfies
   `C (sI - T - B R D_exit)⁻¹ B_a = diag S_a + (diag S * M⁻¹) * R * diag φ_a`. -/
theorem prop_talbot_woodbury_resolvent
    {D : Type*} [Fintype D] [DecidableEq D]
    (s : ℂ) (T : Matrix D D ℂ) (B B_a : Matrix D V ℂ) (C : Matrix V D ℂ)
    (Dexit : Matrix V D ℂ) (R : Matrix V V ℂ)
    (φ S φ_a S_a : V → ℂ)
    (hT : IsUnit (s • (1 : Matrix D D ℂ) - T).det)
    (hφ : Dexit * (s • (1 : Matrix D D ℂ) - T)⁻¹ * B = Matrix.diagonal φ)
    (hS : C * (s • (1 : Matrix D D ℂ) - T)⁻¹ * B = Matrix.diagonal S)
    (hφa : Dexit * (s • (1 : Matrix D D ℂ) - T)⁻¹ * B_a = Matrix.diagonal φ_a)
    (hSa : C * (s • (1 : Matrix D D ℂ) - T)⁻¹ * B_a = Matrix.diagonal S_a)
    (hM : IsUnit (1 - R * Matrix.diagonal φ).det) :
    let L : Matrix D D ℂ := (s • (1 : Matrix D D ℂ) - T)⁻¹
    let M : Matrix V V ℂ := 1 - R * Matrix.diagonal φ
    let K : Matrix D D ℂ := s • (1 : Matrix D D ℂ) - T - B * R * Dexit
    IsUnit K.det ∧
    K⁻¹ = L + L * B * M⁻¹ * R * Dexit * L ∧
    C * K⁻¹ * B_a =
      Matrix.diagonal S_a + (Matrix.diagonal S * M⁻¹) * R * Matrix.diagonal φ_a := by
  intro L M K
  let W : Matrix D D ℂ := L + L * B * M⁻¹ * R * Dexit * L
  have hT_L : (s • (1 : Matrix D D ℂ) - T) * L = 1 := Matrix.mul_nonsing_inv _ hT
  have hM_inv : M * M⁻¹ = 1 := Matrix.mul_nonsing_inv M hM
  have hKW : K * W = 1 := by
    have h1 : (s • (1 : Matrix D D ℂ) - T) * W = 1 + B * M⁻¹ * R * Dexit * L := by
      simp only [W, Matrix.mul_add]
      rw [hT_L]
      have hassoc : (s • (1 : Matrix D D ℂ) - T) * (L * B * M⁻¹ * R * Dexit * L) =
          ((s • (1 : Matrix D D ℂ) - T) * L) * (B * M⁻¹ * R * Dexit * L) := by
        simp only [Matrix.mul_assoc]
      rw [hassoc, hT_L, Matrix.one_mul]
    have h2 : (B * R * Dexit) * W =
        B * R * Dexit * L + B * (R * Matrix.diagonal φ) * M⁻¹ * R * Dexit * L := by
      simp only [W, Matrix.mul_add]
      congr 1
      calc
        B * R * Dexit * (L * B * M⁻¹ * R * Dexit * L)
          = B * R * (Dexit * L * B) * M⁻¹ * R * Dexit * L := by simp only [Matrix.mul_assoc]
        _ = B * (R * Matrix.diagonal φ) * M⁻¹ * R * Dexit * L := by
              rw [hφ]; simp only [Matrix.mul_assoc]
    have h3 : B * M⁻¹ * R * Dexit * L - B * (R * Matrix.diagonal φ) * M⁻¹ * R * Dexit * L =
        B * R * Dexit * L := by
      have hfac : B * M⁻¹ * R * Dexit * L - B * (R * Matrix.diagonal φ) * M⁻¹ * R * Dexit * L =
          B * ((1 - R * Matrix.diagonal φ) * M⁻¹) * (R * Dexit * L) := by
        simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_assoc]
      rw [hfac]
      change B * (M * M⁻¹) * (R * Dexit * L) = B * R * Dexit * L
      rw [hM_inv, Matrix.mul_one]
      simp only [Matrix.mul_assoc]
    change ((s • (1 : Matrix D D ℂ) - T) - B * R * Dexit) * W = 1
    rw [Matrix.sub_mul, h1, h2]
    calc
      (1 : Matrix D D ℂ) + B * M⁻¹ * R * Dexit * L -
          (B * R * Dexit * L + B * (R * Matrix.diagonal φ) * M⁻¹ * R * Dexit * L)
        = 1 + (B * M⁻¹ * R * Dexit * L - B * (R * Matrix.diagonal φ) * M⁻¹ * R * Dexit * L) -
          B * R * Dexit * L := by abel
      _ = 1 + B * R * Dexit * L - B * R * Dexit * L := by rw [h3]
      _ = 1 := add_sub_cancel_right _ _
  have hK_unit : IsUnit K.det := by
    have hdet : K.det * W.det = 1 := by rw [← Matrix.det_mul, hKW, Matrix.det_one]
    exact isUnit_iff_exists_inv.mpr ⟨W.det, hdet⟩
  have hKinv : K⁻¹ = W := by
    have hKL : K⁻¹ * K = 1 := Matrix.nonsing_inv_mul K hK_unit
    calc
      K⁻¹ = K⁻¹ * 1 := (Matrix.mul_one _).symm
      _ = K⁻¹ * (K * W) := by rw [hKW]
      _ = (K⁻¹ * K) * W := by rw [Matrix.mul_assoc]
      _ = 1 * W := by rw [hKL]
      _ = W := Matrix.one_mul _
  refine ⟨hK_unit, hKinv, ?_⟩
  rw [hKinv]
  simp only [W, Matrix.mul_add, Matrix.add_mul]
  have hterm1 : C * L * B_a = Matrix.diagonal S_a := hSa
  have hterm2 : C * (L * B * M⁻¹ * R * Dexit * L) * B_a =
      (Matrix.diagonal S * M⁻¹) * R * Matrix.diagonal φ_a := by
    calc
      C * (L * B * M⁻¹ * R * Dexit * L) * B_a
        = (C * L * B) * M⁻¹ * R * (Dexit * L * B_a) := by simp only [Matrix.mul_assoc]
      _ = (Matrix.diagonal S * M⁻¹) * R * Matrix.diagonal φ_a := by
            rw [hS, hφa]
  rw [hterm1, hterm2]

/-- **Proposition 3 (`prop:talbot`, Part 1c — Genuine `HasDerivAt` for the Schur resolvent)**:
Differentiating `P(θ) = diag(S(θ)) * M(θ)⁻¹` entrywise with respect to a real parameter `θ`
yields `∂P(θ₀) = diag(∂S) M(θ₀)⁻¹ - P(θ₀) (∂M) M(θ₀)⁻¹`. -/
theorem hasDerivAt_schur_resolvent
    (S : ℝ → V → ℂ) (dS : V → ℂ)
    (M : ℝ → Matrix V V ℂ) (dM : Matrix V V ℂ) (θ₀ : ℝ)
    (hS : ∀ i : V, HasDerivAt (fun θ => S θ i) (dS i) θ₀)
    (hM : ∀ i j : V, HasDerivAt (fun θ => M θ i j) (dM i j) θ₀)
    (hM_unit : IsUnit (M θ₀).det) (i j : V) :
    let P₀ : Matrix V V ℂ := Matrix.diagonal (S θ₀) * (M θ₀)⁻¹
    HasDerivAt (fun θ => (Matrix.diagonal (S θ) * (M θ)⁻¹) i j)
      ((Matrix.diagonal dS * (M θ₀)⁻¹ - P₀ * dM * (M θ₀)⁻¹) i j) θ₀ := by
  intro P₀
  have hdiag : ∀ a b : V, HasDerivAt (fun θ => (Matrix.diagonal (S θ)) a b)
      ((Matrix.diagonal dS) a b) θ₀ := by
    intro a b
    by_cases hab : a = b
    · subst hab; simpa [Matrix.diagonal_apply_eq] using hS a
    · simp only [Matrix.diagonal_apply_ne _ hab]; exact hasDerivAt_const θ₀ (0 : ℂ)
  have hMinv : ∀ a b : V, HasDerivAt (fun θ => (M θ)⁻¹ a b)
      ((-(M θ₀)⁻¹ * dM * (M θ₀)⁻¹) a b) θ₀ :=
    fun a b => hasDerivAt_matrix_inv_entry hM hM_unit a b
  have hprod := hasDerivAt_matrix_mul_entry hdiag hMinv i j
  convert hprod using 1
  simp only [P₀, Matrix.mul_neg, Matrix.neg_mul, Matrix.sub_apply, Matrix.add_apply, Matrix.neg_apply,
    Matrix.mul_assoc]
  ring

omit [Fintype V] [DecidableEq V] in
/-- **Proposition 3 (`prop:talbot`, Part 3 — Genuine `HasDerivAt` for the full resolvent)**:
Differentiating `F(s, θ) = C (sI - A(θ))⁻¹ B(θ)` with respect to `θ` at `θ₀` gives
`G(s, θ₀) = C L(θ₀) (∂A) L(θ₀) B(θ₀) + C L(θ₀) (∂B)` where `L(θ₀) = (sI - A(θ₀))⁻¹`. -/
theorem hasDerivAt_full_resolvent
    {D : Type*} [Fintype D] [DecidableEq D]
    (s : ℂ) (C : Matrix V D ℂ)
    (A : ℝ → Matrix D D ℂ) (dA : Matrix D D ℂ)
    (B : ℝ → Matrix D V ℂ) (dB : Matrix D V ℂ) (θ₀ : ℝ)
    (hA : ∀ p q : D, HasDerivAt (fun θ => A θ p q) (dA p q) θ₀)
    (hB : ∀ (p : D) (j : V), HasDerivAt (fun θ => B θ p j) (dB p j) θ₀)
    (hL_unit : IsUnit (s • (1 : Matrix D D ℂ) - A θ₀).det) (i j : V) :
    let L₀ : Matrix D D ℂ := (s • (1 : Matrix D D ℂ) - A θ₀)⁻¹
    HasDerivAt (fun θ => (C * (s • (1 : Matrix D D ℂ) - A θ)⁻¹ * B θ) i j)
      ((C * L₀ * dA * L₀ * B θ₀ + C * L₀ * dB) i j) θ₀ := by
  intro L₀
  have hK : ∀ p q : D, HasDerivAt (fun θ => (s • (1 : Matrix D D ℂ) - A θ) p q) ((-dA) p q) θ₀ := by
    intro p q
    have hc := hasDerivAt_const θ₀ ((s • (1 : Matrix D D ℂ)) p q)
    simpa [Matrix.sub_apply, Matrix.neg_apply] using hc.sub (hA p q)
  have hLinv : ∀ p q : D, HasDerivAt (fun θ => (s • (1 : Matrix D D ℂ) - A θ)⁻¹ p q)
      ((L₀ * dA * L₀) p q) θ₀ := by
    intro p q
    have h := hasDerivAt_matrix_inv_entry hK hL_unit p q
    convert h using 1
    simp only [L₀, Matrix.mul_neg, Matrix.neg_mul, neg_neg]
  have hCL : ∀ (a : V) (q : D), HasDerivAt (fun θ => (C * (s • (1 : Matrix D D ℂ) - A θ)⁻¹) a q)
      ((C * L₀ * dA * L₀) a q) θ₀ := by
    intro a q
    have h := hasDerivAt_matrix_mul_entry
      (A := fun _ : ℝ => C) (A' := (0 : Matrix V D ℂ))
      (fun r t => hasDerivAt_const θ₀ (C r t)) hLinv a q
    convert h using 1
    simp [Matrix.zero_mul, Matrix.mul_assoc]
  have hCLB := hasDerivAt_matrix_mul_entry hCL hB i j
  convert hCLB using 1

end Part1SchurReduction

section Part2ErlangCycleSpectrum

/-- Unit-mean `V`-node pure Erlang-`K` cyclic generator of dimension `N = V * K` and stage rate `K`:
each stage transitions to the next cyclic stage `(i + 1) mod N` at rate `K`. -/
def erlangCycleGen (N : ℕ) [NeZero N] (K : ℝ) : Matrix (Fin N) (Fin N) ℝ :=
  fun i j =>
    (if i = j then -K else 0) +
    (if i.val = (j.val + 1) % N then K else 0)

lemma erlangCycleGen_metzler_colSumZero {N : ℕ} [NeZero N] {K : ℝ} (hK : 0 ≤ K) :
    IsMetzler (erlangCycleGen N K) ∧ ColSumZero (erlangCycleGen N K) := by
  constructor
  · intro i j hij
    simp only [erlangCycleGen, if_neg hij, zero_add]
    split_ifs
    · exact hK
    · exact le_rfl
  · intro j
    simp only [erlangCycleGen, Finset.sum_add_distrib]
    have h1 : ∑ i : Fin N, (if i = j then -K else 0) = -K := by simp
    let next : Fin N := ⟨(j.val + 1) % N, Nat.mod_lt _ (Nat.pos_of_ne_zero (NeZero.ne N))⟩
    have h2 : ∑ i : Fin N, (if i.val = (j.val + 1) % N then K else 0) = K := by
      rw [Finset.sum_eq_single next]
      · simp [next]
      · intro i _ hne
        have hval : i.val ≠ (j.val + 1) % N := fun h => hne (Fin.ext h)
        simp [hval]
      · intro h; exact (h (Finset.mem_univ next)).elim
    rw [h1, h2, neg_add_cancel]

/-- Exact complex eigenvalue `λ_j = K (e^{2π i j / N} - 1)` of the `N`-stage cyclic Erlang generator. -/
noncomputable def erlangCycleEig (N : ℕ) (K : ℝ) (j : ℕ) : ℂ :=
  (K : ℂ) * (Complex.exp (2 * Real.pi * Complex.I * (j : ℂ) / (N : ℂ)) - 1)

/-- Exact Fourier eigenvector `v_j(r) = exp(-2π i j r / N)` of the cyclic Erlang generator. -/
noncomputable def erlangCycleEigVec (N : ℕ) (j : ℕ) (r : Fin N) : ℂ :=
  Complex.exp (-(2 * Real.pi * Complex.I * (j : ℂ) * (r.val : ℂ) / (N : ℂ)))

/-- **Proposition 3 (`prop:talbot`, Part 2a — Exact circulant eigenvector verification)**:
For every `N ≥ 1` and `j : ℕ`, `erlangCycleEigVec N j` is a nonzero right eigenvector of
`erlangCycleGen N K` with exact eigenvalue `λ_j = K (e^{2π i j / N} - 1)`. -/
theorem erlangCycle_eigenvector {N : ℕ} [NeZero N] (K : ℝ) (j : ℕ) :
    ((erlangCycleGen N K).map Complex.ofReal).mulVec (erlangCycleEigVec N j) =
      erlangCycleEig N K j • erlangCycleEigVec N j := by
  have hN_pos : 0 < N := Nat.pos_of_ne_zero (NeZero.ne N)
  have hN_ne : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne N)
  ext i
  simp only [Matrix.mulVec, dotProduct, Matrix.map_apply, Pi.smul_apply, smul_eq_mul,
    erlangCycleGen, Complex.ofReal_add]
  simp_rw [add_mul, Finset.sum_add_distrib]
  have hdiag : ∑ r : Fin N, (if i = r then (-K : ℝ) else 0 : ℂ) * erlangCycleEigVec N j r =
      -(K : ℂ) * erlangCycleEigVec N j i := by
    rw [Finset.sum_eq_single i]
    · simp
    · intro r _ hne; simp [Ne.symm hne]
    · intro h; exact (h (Finset.mem_univ i)).elim
  let prev : Fin N := ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN_pos⟩
  have hprev_succ : (prev.val + 1) % N = i.val := by
    have hi := i.isLt
    by_cases h0 : i.val = 0
    · simp only [prev, h0, zero_add]
      have h1 : (N - 1) % N = N - 1 := Nat.mod_eq_of_lt (by omega)
      rw [h1, Nat.sub_add_cancel (by omega : 1 ≤ N), Nat.mod_self]
    · have h1 : (i.val + N - 1) % N = i.val - 1 := by
        have : i.val + N - 1 = (i.val - 1) + N := by omega
        rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
      simp only [prev, h1, Nat.sub_add_cancel (by omega : 1 ≤ i.val)]
      exact Nat.mod_eq_of_lt hi
  have hoff : ∑ r : Fin N, (if i.val = (r.val + 1) % N then (K : ℝ) else 0 : ℂ) *
        erlangCycleEigVec N j r =
      (K : ℂ) * erlangCycleEigVec N j prev := by
    rw [Finset.sum_eq_single prev]
    · simp [hprev_succ]
    · intro r _ hne
      have hne_mod : i.val ≠ (r.val + 1) % N := by
        intro heq
        apply hne
        ext
        have hr := r.isLt
        have hi := i.isLt
        by_cases h0 : i.val = 0
        · have hrN : r.val = N - 1 := by
            by_contra hlt
            have h1 : r.val + 1 < N := by omega
            rw [Nat.mod_eq_of_lt h1] at heq; omega
          simp only [prev, h0, zero_add, Nat.mod_eq_of_lt (by omega : N - 1 < N), hrN]
        · have hrlt : r.val + 1 < N := by
            by_contra hge
            have : r.val + 1 = N := by omega
            rw [this, Nat.mod_self] at heq; omega
          rw [Nat.mod_eq_of_lt hrlt] at heq
          have h1 : (i.val + N - 1) % N = i.val - 1 := by
            have : i.val + N - 1 = (i.val - 1) + N := by omega
            rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
          simp only [prev, h1]; omega
      simp [hne_mod]
    · intro h; exact (h (Finset.mem_univ prev)).elim
  have hshift : erlangCycleEigVec N j prev =
      Complex.exp (2 * Real.pi * Complex.I * (j : ℂ) / (N : ℂ)) * erlangCycleEigVec N j i := by
    simp only [erlangCycleEigVec, ← Complex.exp_add]
    have hcast : (prev.val : ℂ) = if i.val = 0 then (N : ℂ) - 1 else (i.val : ℂ) - 1 := by
      have hi := i.isLt
      by_cases h0 : i.val = 0
      · simp only [h0, ↓reduceIte, prev, zero_add, Nat.mod_eq_of_lt (by omega : N - 1 < N)]
        rw [Nat.cast_sub (by omega : 1 ≤ N), Nat.cast_one]
      · simp only [h0, ↓reduceIte, prev]
        have h1 : (i.val + N - 1) % N = i.val - 1 := by
          have : i.val + N - 1 = (i.val - 1) + N := by omega
          rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
        rw [h1, Nat.cast_sub (by omega : 1 ≤ i.val), Nat.cast_one]
    by_cases h0 : i.val = 0
    · simp only [h0, ↓reduceIte, Nat.cast_zero, mul_zero, zero_div, neg_zero, add_zero] at hcast ⊢
      rw [hcast]
      have harg : -(2 * ↑Real.pi * I * ↑j * ((N : ℂ) - 1) / (N : ℂ)) =
          2 * ↑Real.pi * I * ↑j / (N : ℂ) + (-(j : ℤ)) * (2 * ↑Real.pi * I) := by
        push_cast; field_simp [hN_ne]; ring
      rw [harg, Complex.exp_add]
      have hper : Complex.exp ((-(j : ℤ) : ℂ) * (2 * ↑Real.pi * I)) = 1 := by
        simpa using Complex.exp_int_mul_two_pi_mul_I (-(j : ℤ))
      rw [hper, mul_one]
    · simp only [h0, ↓reduceIte] at hcast
      rw [hcast]
      congr 1
      field_simp [hN_ne]
      ring
  have hdiag' : ∑ r : Fin N, ↑(if i = r then -K else 0) * erlangCycleEigVec N j r =
      -(K : ℂ) * erlangCycleEigVec N j i := by
    convert hdiag using 2 with r
    split_ifs <;> simp
  have hoff' : ∑ r : Fin N, ↑(if i.val = (r.val + 1) % N then K else 0) * erlangCycleEigVec N j r =
      (K : ℂ) * erlangCycleEigVec N j prev := by
    convert hoff using 2 with r
    split_ifs <;> simp
  rw [hdiag', hoff', hshift, erlangCycleEig]
  ring

/-- Orthogonality of the `N` DFT eigenvectors of the cyclic Erlang generator:
`∑_r conj(v_{j₁}(r)) v_{j₂}(r) = N` if `j₁ = j₂` and `0` otherwise. -/
theorem erlangCycle_eigenvectors_orthog {N : ℕ} [NeZero N] (j₁ j₂ : Fin N) :
    ∑ r : Fin N, star (erlangCycleEigVec N j₁.val r) * erlangCycleEigVec N j₂.val r =
      if j₁ = j₂ then (N : ℂ) else 0 := by
  have hN_ne : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne N)
  have hterm : ∀ r : Fin N,
      star (erlangCycleEigVec N j₁.val r) * erlangCycleEigVec N j₂.val r =
        (Complex.exp (2 * Real.pi * Complex.I * ((j₁.val : ℂ) - (j₂.val : ℂ)) / (N : ℂ))) ^ r.val := by
    intro r
    simp only [erlangCycleEigVec, RCLike.star_def, ← Complex.exp_conj, ← Complex.exp_add,
      ← Complex.exp_nat_mul]
    congr 1
    simp only [map_neg, map_div₀, map_mul, Complex.conj_ofReal, Complex.conj_I,
      map_natCast, map_ofNat]
    field_simp [hN_ne]
    ring
  simp_rw [hterm]
  let ω : ℂ := Complex.exp (2 * Real.pi * Complex.I * ((j₁.val : ℂ) - (j₂.val : ℂ)) / (N : ℂ))
  change ∑ r : Fin N, ω ^ r.val = if j₁ = j₂ then (N : ℂ) else 0
  rw [Fin.sum_univ_eq_sum_range (fun r => ω ^ r)]
  by_cases hEq : j₁ = j₂
  · subst hEq
    have hω : ω = 1 := by simp [ω]
    simp [hω]
  · rw [if_neg hEq]
    have hω_ne : ω ≠ 1 := by
      intro h1
      rw [Complex.exp_eq_one_iff] at h1
      obtain ⟨m, hm⟩ := h1
      have h2piI : (2 * Real.pi * Complex.I : ℂ) ≠ 0 := by
        simp [Real.pi_ne_zero, Complex.I_ne_zero]
      have hcast : ((j₁.val : ℂ) - (j₂.val : ℂ)) / (N : ℂ) = (m : ℂ) := by
        apply mul_left_cancel₀ h2piI
        calc
          2 * Real.pi * Complex.I * (((j₁.val : ℂ) - (j₂.val : ℂ)) / (N : ℂ))
            = 2 * Real.pi * Complex.I * ((j₁.val : ℂ) - (j₂.val : ℂ)) / (N : ℂ) := by ring
          _ = (m : ℂ) * (2 * Real.pi * Complex.I) := hm
          _ = 2 * Real.pi * Complex.I * (m : ℂ) := by ring
      have hmul : (((j₁.val : ℤ) - (j₂.val : ℤ) : ℤ) : ℂ) = ((m * (N : ℤ) : ℤ) : ℂ) := by
        have h := (div_eq_iff hN_ne).mp hcast
        push_cast; linear_combination h
      have hint : (j₁.val : ℤ) - (j₂.val : ℤ) = m * (N : ℤ) := Int.cast_injective hmul
      have hlt1 : -(N : ℤ) < (j₁.val : ℤ) - (j₂.val : ℤ) := by omega
      have hlt2 : (j₁.val : ℤ) - (j₂.val : ℤ) < (N : ℤ) := by omega
      have hm0 : m = 0 := by nlinarith
      rw [hm0, zero_mul] at hint
      exact hEq (Fin.ext (by omega))
    have hωN : ω ^ N = 1 := by
      simp only [ω, ← Complex.exp_nat_mul]
      have harg : (N : ℂ) * (2 * Real.pi * Complex.I * ((j₁.val : ℂ) - (j₂.val : ℂ)) / (N : ℂ)) =
          (((j₁.val : ℤ) - (j₂.val : ℤ) : ℤ) : ℂ) * (2 * Real.pi * Complex.I) := by
        push_cast; field_simp [hN_ne]
      rw [harg]
      exact Complex.exp_int_mul_two_pi_mul_I _
    rw [geom_sum_eq hω_ne, hωN, sub_self, zero_div]

/-- **Proposition 3 (`prop:talbot`, Part 2 — Complete spectrum classification)**:
Every complex eigenvalue `μ` of `erlangCycleGen N K` equals `erlangCycleEig N K j.val` for some
`j : Fin N`. Thus `{erlangCycleEig N K j | j : Fin N}` is the ENTIRE spectrum of `erlangCycleGen N K`. -/
theorem erlangCycle_spectrum_complete {N : ℕ} [NeZero N] (K : ℝ)
    {μ : ℂ} {v : Fin N → ℂ} (hv : v ≠ 0)
    (heig : ((erlangCycleGen N K).map Complex.ofReal).mulVec v = μ • v) :
    ∃ j : Fin N, μ = erlangCycleEig N K j.val := by
  have hN_pos : 0 < N := Nat.pos_of_ne_zero (NeZero.ne N)
  have hN_ne : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne N)
  -- Step 1: Parseval completeness — `∑_j ‖⟨v_j, v⟩‖² = N ∑_r ‖v r‖² > 0`, so `∃ j, ⟨v_j, v⟩ ≠ 0`.
  have hne_proj : ∃ j : Fin N, ∑ r : Fin N, star (erlangCycleEigVec N j.val r) * v r ≠ 0 := by
    by_contra hall
    push Not at hall
    have hparseval : ∀ i : Fin N, (N : ℂ) * v i = 0 := by
      intro i
      have hsum0 : ∑ j : Fin N, erlangCycleEigVec N j.val i *
          (∑ r : Fin N, star (erlangCycleEigVec N j.val r) * v r) = 0 := by
        refine Finset.sum_eq_zero fun j _ => by rw [hall j, mul_zero]
      have hswap : ∑ j : Fin N, erlangCycleEigVec N j.val i *
          (∑ r : Fin N, star (erlangCycleEigVec N j.val r) * v r) =
          ∑ r : Fin N, (∑ j : Fin N, star (erlangCycleEigVec N r.val j) * erlangCycleEigVec N i.val j) * v r := by
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        have hsym : ∀ a b : Fin N, erlangCycleEigVec N a.val b = erlangCycleEigVec N b.val a := by
          intro a b; simp only [erlangCycleEigVec]; congr 1; ring
        rw [hsym j i, hsym j r]
        ring
      rw [hswap] at hsum0
      have hdiag : ∑ r : Fin N,
          (∑ j : Fin N, star (erlangCycleEigVec N r.val j) * erlangCycleEigVec N i.val j) * v r =
          (N : ℂ) * v i := by
        rw [Finset.sum_eq_single i]
        · rw [erlangCycle_eigenvectors_orthog i i, if_pos rfl]
        · intro r _ hr
          rw [erlangCycle_eigenvectors_orthog r i, if_neg hr, zero_mul]
        · intro h; exact (h (Finset.mem_univ i)).elim
      rw [hdiag] at hsum0
      exact hsum0
    apply hv
    ext i
    exact (mul_eq_zero.mp (hparseval i)).resolve_left hN_ne
  obtain ⟨j, hj⟩ := hne_proj
  -- Step 2: Left-eigenvector pairing `⟨v_j, A v⟩ = λ_j ⟨v_j, v⟩`
  have hleft : ∑ i : Fin N, star (erlangCycleEigVec N j.val i) *
      (((erlangCycleGen N K).map Complex.ofReal).mulVec v i) =
      erlangCycleEig N K j.val * ∑ r : Fin N, star (erlangCycleEigVec N j.val r) * v r := by
    simp only [Matrix.mulVec, dotProduct, Matrix.map_apply, erlangCycleGen, Complex.ofReal_add]
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun r _ => ?_
    let next : Fin N := ⟨(r.val + 1) % N, Nat.mod_lt _ hN_pos⟩
    have hcol : ∑ i : Fin N, star (erlangCycleEigVec N j.val i) *
        (((if i = r then -K else 0 : ℝ) : ℂ) + ((if i.val = (r.val + 1) % N then K else 0 : ℝ) : ℂ)) * v r =
        (-(K : ℂ) * star (erlangCycleEigVec N j.val r) +
          (K : ℂ) * star (erlangCycleEigVec N j.val next)) * v r := by
      have h1 : ∀ i : Fin N, star (erlangCycleEigVec N j.val i) *
          (((if i = r then -K else 0 : ℝ) : ℂ) + ((if i.val = (r.val + 1) % N then K else 0 : ℝ) : ℂ)) * v r =
          (star (erlangCycleEigVec N j.val i) * ((if i = r then -K else 0 : ℝ) : ℂ) +
           star (erlangCycleEigVec N j.val i) * ((if i.val = (r.val + 1) % N then K else 0 : ℝ) : ℂ)) * v r :=
        fun _ => by ring
      simp_rw [h1, add_mul, Finset.sum_add_distrib]
      have hdiag : ∑ i : Fin N, star (erlangCycleEigVec N j.val i) * ((if i = r then -K else 0 : ℝ) : ℂ) * v r =
          -(K : ℂ) * star (erlangCycleEigVec N j.val r) * v r := by
        rw [Finset.sum_eq_single r]
        · simp only [↓reduceIte, Complex.ofReal_neg]; ring
        · intro i _ hi; simp [hi]
        · intro h; exact (h (Finset.mem_univ r)).elim
      have hoff : ∑ i : Fin N, star (erlangCycleEigVec N j.val i) * ((if i.val = (r.val + 1) % N then K else 0 : ℝ) : ℂ) * v r =
          (K : ℂ) * star (erlangCycleEigVec N j.val next) * v r := by
        rw [Finset.sum_eq_single next]
        · simp only [next, ↓reduceIte]; ring
        · intro i _ hi
          have hne : i.val ≠ (r.val + 1) % N := fun h => hi (Fin.ext h)
          simp [hne]
        · intro h; exact (h (Finset.mem_univ next)).elim
      rw [hdiag, hoff, ← add_mul]
    have hshift : star (erlangCycleEigVec N j.val next) =
        Complex.exp (2 * Real.pi * Complex.I * (j.val : ℂ) / (N : ℂ)) *
          star (erlangCycleEigVec N j.val r) := by
      simp only [erlangCycleEigVec, RCLike.star_def, ← Complex.exp_conj, ← Complex.exp_add]
      simp only [map_neg, map_div₀, map_mul, Complex.conj_ofReal, Complex.conj_I,
        map_natCast, map_ofNat]
      have hr := r.isLt
      by_cases hlast : r.val + 1 = N
      · have hnext0 : next.val = 0 := by simp [next, hlast]
        rw [hnext0, Nat.cast_zero, mul_zero, zero_div, neg_zero]
        have hr_eq : (r.val : ℂ) = (N : ℂ) - 1 := by
          have : (r.val : ℂ) + 1 = (N : ℂ) := by exact_mod_cast hlast
          linear_combination this
        rw [hr_eq]
        have harg : 2 * ↑Real.pi * I * ↑j.val / (N : ℂ) +
            -(2 * ↑Real.pi * -I * ↑j.val * ((N : ℂ) - 1) / (N : ℂ)) =
            ((j.val : ℤ) : ℂ) * (2 * ↑Real.pi * I) := by
          push_cast; field_simp [hN_ne]; ring
        rw [harg, Complex.exp_zero, Complex.exp_int_mul_two_pi_mul_I]
      · have hnext : next.val = r.val + 1 := Nat.mod_eq_of_lt (by omega)
        rw [hnext, Nat.cast_add, Nat.cast_one]
        congr 1
        field_simp [hN_ne]
        ring
    have hrew : ∑ i : Fin N, star (erlangCycleEigVec N j.val i) *
        ((((if i = r then -K else 0 : ℝ) : ℂ) + ((if i.val = (r.val + 1) % N then K else 0 : ℝ) : ℂ)) * v r) =
        (-(K : ℂ) * star (erlangCycleEigVec N j.val r) +
          (K : ℂ) * star (erlangCycleEigVec N j.val next)) * v r := by
      convert hcol using 2 with i
      ring
    rw [hrew, hshift, erlangCycleEig]
    ring
  -- Step 3: Compare with `⟨v_j, μ • v⟩ = μ ⟨v_j, v⟩`
  have hright : ∑ i : Fin N, star (erlangCycleEigVec N j.val i) *
      (((erlangCycleGen N K).map Complex.ofReal).mulVec v i) =
      μ * ∑ r : Fin N, star (erlangCycleEigVec N j.val r) * v r := by
    rw [heig, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Pi.smul_apply, smul_eq_mul]; ring
  exact ⟨j, mul_right_cancel₀ hj (hright.symm.trans hleft)⟩

/-- **Proposition 3 (`prop:talbot`, Part 2b — Corrected trigonometric phase identity)**:
`K (e^{2π i j / N} - 1) = -2 K sin(π j / N) e^{i (π j / N - π / 2)}`. -/
theorem erlangCycle_eigenvalue_phase_identity {N : ℕ} [NeZero N] (K : ℝ) (j : ℕ) :
    erlangCycleEig N K j =
      -(2 : ℂ) * (K : ℂ) * (Real.sin (Real.pi * (j : ℝ) / (N : ℝ)) : ℂ) *
        Complex.exp (Complex.I * ((Real.pi * (j : ℝ) / (N : ℝ) - Real.pi / 2 : ℝ) : ℂ)) := by
  let θ : ℝ := Real.pi * (j : ℝ) / (N : ℝ)
  have h2θ : 2 * Real.pi * Complex.I * (j : ℂ) / (N : ℂ) = 2 * (θ : ℂ) * Complex.I := by
    simp only [θ, Complex.ofReal_div, Complex.ofReal_mul, Complex.ofReal_natCast]
    ring
  simp only [erlangCycleEig, h2θ]
  have hfac : Complex.exp (2 * (θ : ℂ) * I) - 1 =
      Complex.exp ((θ : ℂ) * I) * (Complex.exp ((θ : ℂ) * I) - Complex.exp (-(θ : ℂ) * I)) := by
    rw [mul_sub, ← Complex.exp_add, ← Complex.exp_add]
    have h1 : (θ : ℂ) * I + (θ : ℂ) * I = 2 * (θ : ℂ) * I := by ring
    have h2 : (θ : ℂ) * I + -(θ : ℂ) * I = 0 := by ring
    rw [h1, h2, Complex.exp_zero]
  have hsin : Complex.exp ((θ : ℂ) * I) - Complex.exp (-(θ : ℂ) * I) =
      2 * I * (Real.sin θ : ℂ) := by
    rw [Complex.ofReal_sin, Complex.sin]
    have hI2' : I * I = -1 := Complex.I_mul_I
    calc
      Complex.exp ((θ : ℂ) * I) - Complex.exp (-(θ : ℂ) * I)
        = (Complex.exp (-(θ : ℂ) * I) - Complex.exp ((θ : ℂ) * I)) * I * I := by
            rw [mul_assoc, hI2']; ring
      _ = 2 * I * ((Complex.exp (-(θ : ℂ) * I) - Complex.exp ((θ : ℂ) * I)) * I / 2) := by
            ring
  have hshift : Complex.exp (I * ((θ - Real.pi / 2 : ℝ) : ℂ)) =
      -I * Complex.exp ((θ : ℂ) * I) := by
    have harg : I * ((θ - Real.pi / 2 : ℝ) : ℂ) = (-(Real.pi / 2 : ℂ)) * I + (θ : ℂ) * I := by
      push_cast; ring
    have hpi : Complex.exp ((-(Real.pi / 2 : ℂ)) * I) = -I := by
      rw [Complex.exp_mul_I, Complex.cos_neg, Complex.sin_neg,
          Complex.cos_pi_div_two, Complex.sin_pi_div_two]
      ring
    rw [harg, Complex.exp_add, hpi]
  rw [hfac, hsin, hshift]
  ring

/-- **Proposition 3 (`prop:talbot`, Part 2c — Exact Erlang-`K` spectral sector half-angle)**:
For a unit-mean `V`-node pure Erlang-`K` cycle (`N = V * K ≥ 2`, `K > 0`), every nonzero
eigenvalue `λ_j` (`1 ≤ j ≤ N - 1`) satisfies `(-λ_j).re > 0`,
`|(-λ_j).im| / (-λ_j).re ≤ tan(π / 2 - π / N)`, and
`|Complex.arg (-λ_j)| ≤ π / 2 - π / N`, with exact equality attained at BOTH `j = 1` and
`j = N - 1`. -/
theorem erlangCycle_max_sector_angle {N : ℕ} [NeZero N] (hN : 2 ≤ N) {K : ℝ} (hK : 0 < K) :
    (∀ j : ℕ, 1 ≤ j → j ≤ N - 1 →
      0 < (-erlangCycleEig N K j).re ∧
      |(-erlangCycleEig N K j).im| / (-erlangCycleEig N K j).re ≤
        Real.tan (Real.pi / 2 - Real.pi / (N : ℝ)) ∧
      |Complex.arg (-erlangCycleEig N K j)| ≤ Real.pi / 2 - Real.pi / (N : ℝ)) ∧
    (|(-erlangCycleEig N K 1).im| / (-erlangCycleEig N K 1).re =
      Real.tan (Real.pi / 2 - Real.pi / (N : ℝ)) ∧
     |Complex.arg (-erlangCycleEig N K 1)| = Real.pi / 2 - Real.pi / (N : ℝ)) ∧
    (|(-erlangCycleEig N K (N - 1)).im| / (-erlangCycleEig N K (N - 1)).re =
      Real.tan (Real.pi / 2 - Real.pi / (N : ℝ)) ∧
     |Complex.arg (-erlangCycleEig N K (N - 1))| = Real.pi / 2 - Real.pi / (N : ℝ)) := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hangle_in : Real.pi / 2 - Real.pi / (N : ℝ) ∈ Set.Ioo (-(Real.pi / 2)) (Real.pi / 2) := by
    have hπN_pos : 0 < Real.pi / (N : ℝ) := div_pos Real.pi_pos hN_pos
    have hπN_le : Real.pi / (N : ℝ) ≤ Real.pi / 2 := by
      rw [div_le_div_iff₀ hN_pos (by norm_num : (0 : ℝ) < 2)]
      have h2N : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
      nlinarith [Real.pi_pos]
    exact ⟨by linarith [Real.pi_pos], by linarith⟩
  have hratio : ∀ j : ℕ, 1 ≤ j → j ≤ N - 1 →
      0 < (-erlangCycleEig N K j).re ∧
      |(-erlangCycleEig N K j).im| / (-erlangCycleEig N K j).re =
        |Real.cos (Real.pi * (j : ℝ) / (N : ℝ))| / Real.sin (Real.pi * (j : ℝ) / (N : ℝ)) := by
    intro j hj1 hj2
    let θ : ℝ := Real.pi * (j : ℝ) / (N : ℝ)
    have hθ_pos : 0 < θ := div_pos (mul_pos Real.pi_pos (Nat.cast_pos.mpr (by omega))) hN_pos
    have hθ_lt : θ < Real.pi := by
      unfold θ
      rw [div_lt_iff₀ hN_pos]
      have hjN : (j : ℝ) < (N : ℝ) := by exact_mod_cast (by omega : j < N)
      nlinarith [Real.pi_pos]
    have hsin_pos : 0 < Real.sin θ := Real.sin_pos_of_pos_of_lt_pi hθ_pos hθ_lt
    have hneg_eig : -erlangCycleEig N K j =
        ((2 * K * Real.sin θ : ℝ) : ℂ) *
          Complex.exp (((θ - Real.pi / 2 : ℝ) : ℂ) * I) := by
      rw [erlangCycle_eigenvalue_phase_identity]
      change -(-(2 : ℂ) * (K : ℂ) * (Real.sin θ : ℂ) * Complex.exp (I * ((θ - Real.pi / 2 : ℝ) : ℂ))) = _
      push_cast; ring_nf
    rw [hneg_eig, Complex.exp_mul_I]
    have hcos_sub : Complex.cos ((θ - Real.pi / 2 : ℝ) : ℂ) = (Real.sin θ : ℂ) := by
      rw [← Complex.ofReal_cos, Real.cos_sub_pi_div_two]
    have hsin_sub : Complex.sin ((θ - Real.pi / 2 : ℝ) : ℂ) = (-Real.cos θ : ℂ) := by
      rw [← Complex.ofReal_sin, Real.sin_sub_pi_div_two]; simp
    rw [hcos_sub, hsin_sub]
    have hre : (((2 * K * Real.sin θ : ℝ) : ℂ) *
        ((Real.sin θ : ℂ) + (-Real.cos θ : ℂ) * I)).re =
        2 * K * (Real.sin θ) ^ 2 := by
      simp only [Complex.mul_re, Complex.add_re, Complex.add_im, Complex.mul_im,
        Complex.neg_re, Complex.neg_im, Complex.ofReal_re, Complex.ofReal_im,
        Complex.I_re, Complex.I_im, mul_zero, zero_mul, neg_zero, sub_zero, add_zero, mul_one]
      ring
    have him : (((2 * K * Real.sin θ : ℝ) : ℂ) *
        ((Real.sin θ : ℂ) + (-Real.cos θ : ℂ) * I)).im =
        -(2 * K * Real.sin θ * Real.cos θ) := by
      simp only [Complex.mul_im, Complex.add_re, Complex.add_im, Complex.mul_re,
        Complex.neg_re, Complex.neg_im, Complex.ofReal_re, Complex.ofReal_im,
        Complex.I_re, Complex.I_im, mul_zero, zero_mul, neg_zero, add_zero, mul_one]
      ring
    rw [hre, him]
    have hre_pos : 0 < 2 * K * (Real.sin θ) ^ 2 := by positivity
    refine ⟨hre_pos, ?_⟩
    rw [abs_neg, abs_mul, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2 * K),
        abs_of_pos hsin_pos]
    change 2 * K * Real.sin θ * |Real.cos θ| / (2 * K * Real.sin θ ^ 2) =
      |Real.cos θ| / Real.sin θ
    have hK2 : 2 * K ≠ 0 := by positivity
    field_simp [hK2, hsin_pos.ne']
  have harg_eq_arctan : ∀ z : ℂ, 0 < z.re → |Complex.arg z| = Real.arctan (|z.im| / z.re) := by
    intro z hz
    rw [Complex.arg_of_re_nonneg hz.le]
    have hsin_eq : Real.arcsin (z.im / ‖z‖) = Real.arctan (z.im / z.re) := by
      have hnorm : ‖z‖ = Real.sqrt (z.re ^ 2 + z.im ^ 2) := by
        rw [Complex.norm_def, Complex.normSq_apply]; ring_nf
      refine Real.strictMonoOn_tan.injOn ?_ ?_ ?_
      · have hlt : |z.im / ‖z‖| < 1 := by
          rw [abs_div, abs_of_pos (norm_pos_iff.mpr (fun h => by simp [h] at hz)),
            div_lt_one (norm_pos_iff.mpr (fun h => by simp [h] at hz))]
          have hsq : z.im ^ 2 < ‖z‖ ^ 2 := by
            rw [Complex.sq_norm, Complex.normSq_apply]; nlinarith
          have hnn : 0 ≤ ‖z‖ := norm_nonneg z
          nlinarith [sq_abs z.im]
        rw [abs_lt] at hlt
        exact ⟨Real.neg_pi_div_two_lt_arcsin.mpr hlt.1, Real.arcsin_lt_pi_div_two.mpr hlt.2⟩
      · exact ⟨Real.neg_pi_div_two_lt_arctan _, Real.arctan_lt_pi_div_two _⟩
      · rw [Real.tan_arctan, Real.tan_arcsin]
        have hpos_norm : 0 < ‖z‖ := norm_pos_iff.mpr (fun h => by simp [h] at hz)
        have h1 : 1 - (z.im / ‖z‖) ^ 2 = (z.re / ‖z‖) ^ 2 := by
          have hsq : ‖z‖ ^ 2 = z.re ^ 2 + z.im ^ 2 := by
            rw [hnorm, Real.sq_sqrt (by positivity)]
          field_simp [hpos_norm.ne']
          linarith
        rw [h1, Real.sqrt_sq (div_nonneg hz.le hpos_norm.le)]
        field_simp [hpos_norm.ne', hz.ne']
    rw [hsin_eq]
    by_cases him : 0 ≤ z.im
    · rw [abs_of_nonneg (Real.arctan_nonneg.mpr (div_nonneg him hz.le)), abs_of_nonneg him]
    · push Not at him
      have hdiv_neg : z.im / z.re < 0 := div_neg_of_neg_of_pos him hz
      rw [abs_of_neg (Real.arctan_lt_zero.mpr hdiv_neg), ← Real.arctan_neg, ← neg_div,
        abs_of_neg him]
  have htan_eq : Real.tan (Real.pi / 2 - Real.pi / (N : ℝ)) =
      Real.cos (Real.pi / (N : ℝ)) / Real.sin (Real.pi / (N : ℝ)) := by
    rw [Real.tan_eq_sin_div_cos, Real.sin_pi_div_two_sub, Real.cos_pi_div_two_sub]
  have hπN_pos : 0 < Real.pi / (N : ℝ) := div_pos Real.pi_pos hN_pos
  have hπN_le : Real.pi / (N : ℝ) ≤ Real.pi / 2 := by
    rw [div_le_div_iff₀ hN_pos (by norm_num : (0 : ℝ) < 2)]
    have h2N : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
    nlinarith [Real.pi_pos]
  have hcos_nn : 0 ≤ Real.cos (Real.pi / (N : ℝ)) :=
    Real.cos_nonneg_of_mem_Icc ⟨by linarith [Real.pi_pos], hπN_le⟩
  refine ⟨?_, ?_, ?_⟩
  · intro j hj1 hj2
    obtain ⟨hre, hrat⟩ := hratio j hj1 hj2
    have hle_tan : |(-erlangCycleEig N K j).im| / (-erlangCycleEig N K j).re ≤
        Real.tan (Real.pi / 2 - Real.pi / (N : ℝ)) := by
      rw [hrat, htan_eq]
      let θ : ℝ := Real.pi * (j : ℝ) / (N : ℝ)
      let θ₁ : ℝ := Real.pi / (N : ℝ)
      have hθ₁_le_θ : θ₁ ≤ θ := by
        unfold θ θ₁
        rw [div_le_div_iff₀ hN_pos hN_pos]
        have h1j : (1 : ℝ) ≤ (j : ℝ) := by exact_mod_cast hj1
        nlinarith [mul_pos Real.pi_pos hN_pos]
      have hθ_le_pi_sub : θ ≤ Real.pi - θ₁ := by
        unfold θ θ₁
        have hjN : (j : ℝ) ≤ (N : ℝ) - 1 := by
          have h : (j : ℝ) + 1 ≤ (N : ℝ) := by exact_mod_cast (by omega : j + 1 ≤ N)
          linarith
        rw [div_le_iff₀ hN_pos]
        have h1 : (Real.pi - Real.pi / (N : ℝ)) * (N : ℝ) = Real.pi * ((N : ℝ) - 1) := by
          field_simp [hN_pos.ne']
        rw [h1]
        exact mul_le_mul_of_nonneg_left hjN Real.pi_pos.le
      have hsin1_pos : 0 < Real.sin θ₁ := Real.sin_pos_of_pos_of_lt_pi hπN_pos (by linarith [Real.pi_pos])
      have hsin_pos : 0 < Real.sin θ :=
        Real.sin_pos_of_pos_of_lt_pi (lt_of_lt_of_le hπN_pos hθ₁_le_θ) (by linarith)
      change |Real.cos θ| / Real.sin θ ≤ Real.cos θ₁ / Real.sin θ₁
      rw [div_le_div_iff₀ hsin_pos hsin1_pos]
      have habs : |Real.cos θ| ≤ Real.cos θ₁ * Real.sin θ / Real.sin θ₁ := by
        rw [abs_le]
        constructor
        · rw [← neg_div, div_le_iff₀ hsin1_pos]
          have hsum_pos : 0 ≤ Real.sin (θ + θ₁) :=
            Real.sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith)
          rw [Real.sin_add] at hsum_pos
          linarith
        · rw [le_div_iff₀ hsin1_pos]
          have hdiff_pos : 0 ≤ Real.sin (θ - θ₁) :=
            Real.sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith)
          rw [Real.sin_sub] at hdiff_pos
          linarith
      exact (le_div_iff₀ hsin1_pos).mp habs
    refine ⟨hre, hle_tan, ?_⟩
    rw [harg_eq_arctan _ hre, ← Real.arctan_tan hangle_in.1 hangle_in.2]
    exact Real.arctan_mono hle_tan
  · obtain ⟨hre1, hrat1⟩ := hratio 1 le_rfl (by omega)
    have heq1 : |(-erlangCycleEig N K 1).im| / (-erlangCycleEig N K 1).re =
        Real.tan (Real.pi / 2 - Real.pi / (N : ℝ)) := by
      rw [hrat1, htan_eq]
      simp only [Nat.cast_one, mul_one, abs_of_nonneg hcos_nn]
    exact ⟨heq1, by rw [harg_eq_arctan _ hre1, heq1, Real.arctan_tan hangle_in.1 hangle_in.2]⟩
  · obtain ⟨hreN, hratN⟩ := hratio (N - 1) (by omega) le_rfl
    have heqN : |(-erlangCycleEig N K (N - 1)).im| / (-erlangCycleEig N K (N - 1)).re =
        Real.tan (Real.pi / 2 - Real.pi / (N : ℝ)) := by
      rw [hratN, htan_eq]
      have harg : Real.pi * ((N - 1 : ℕ) : ℝ) / (N : ℝ) = Real.pi - Real.pi / (N : ℝ) := by
        rw [Nat.cast_sub (by omega : 1 ≤ N), Nat.cast_one]
        field_simp [hN_pos.ne']
      rw [harg, Real.cos_pi_sub, Real.sin_pi_sub, abs_neg, abs_of_nonneg hcos_nn]
    exact ⟨heqN, by rw [harg_eq_arctan _ hreN, heqN, Real.arctan_tan hangle_in.1 hangle_in.2]⟩

end Part2ErlangCycleSpectrum

section Part3TalbotConvergenceAndCertificate

/-- Implemented truncated Weideman–Talbot arc `q(u) = σ + μ u cot(κ u) + i ν u`, using the
removable limit value `σ + μ / κ` at `u = 0` (`Proposition 3, Part 3`). -/
noncomputable def talbotQ (σ μ κ ν : ℝ) (u : ℂ) : ℂ :=
  if u = 0 then ((σ + μ / κ : ℝ) : ℂ)
  else (σ : ℂ) + (μ : ℂ) * u * Complex.cot ((κ : ℂ) * u) + Complex.I * (ν : ℂ) * u

/-- Scaled Talbot contour map `z_N(u) = (η N / h) q(u)`. -/
noncomputable def talbotZ (σ μ κ ν η h : ℝ) (N : ℕ) (u : ℂ) : ℂ :=
  ((η * (N : ℝ) / h : ℝ) : ℂ) * talbotQ σ μ κ ν u

/-- Closed analyticity rectangle `R_d = {u ∈ ℂ : |Re u| ≤ π, |Im u| ≤ d}`. -/
def talbotRect (d : ℝ) : Set ℂ :=
  {u : ℂ | |u.re| ≤ Real.pi ∧ |u.im| ≤ d}

/-- Closed left-half-plane spectral sector `Σ_α = {0} ∪ {s ≠ 0 : Re s ≤ 0, |Im s| ≤ tan α (-Re s)}`
for `0 ≤ α < π/2`. -/
def spectralSector (α : ℝ) : Set ℂ :=
  {s : ℂ | s.re ≤ 0 ∧ |s.im| ≤ Real.tan α * (-s.re)}

/-- Midpoint quadrature node `u_j = -π + (j + 1/2) (2π / N)`. -/
noncomputable def talbotMidpointNode (N : ℕ) (j : ℕ) : ℝ :=
  -Real.pi + ((j : ℝ) + 1 / 2) * (2 * Real.pi / (N : ℝ))

/-- Raw `N`-node midpoint quadrature rule `Δ ∑_{j=0}^{N-1} g(u_j)` with `Δ = 2π / N`. -/
noncomputable def talbotMidpointQuad (N : ℕ) (g : ℂ → ℂ) : ℂ :=
  ((2 * Real.pi / (N : ℝ) : ℝ) : ℂ) * ∑ j ∈ Finset.range N, g (talbotMidpointNode N j)

/-- Midpoint-quadrature trigonometric kernel `K_Δ(u) = -π tan(π (u + π) / Δ)` with `Δ = 2π / N`,
whose argument is `w(u) = N (u + π) / 2`. -/
noncomputable def midpointKernel (N : ℕ) (u : ℂ) : ℂ :=
  -(Real.pi : ℂ) * Complex.tan ((N : ℂ) * (u + (Real.pi : ℂ)) / 2)

/-- Upper horizontal-edge exponential decay bound (`Proposition 3, Part 3`):
on `u = x + i d` (`d > 0`, `N ≥ 1`), `‖K_Δ(x + i d) + i π‖ ≤ 2π / (e^{d N} - 1)`. -/
theorem midpoint_kernel_horizontal_bound {N : ℕ} (hN : 1 ≤ N) {d : ℝ} (hd : 0 < d) (x : ℝ) :
    ‖midpointKernel N ((x : ℂ) + (d : ℂ) * Complex.I) + (Real.pi : ℂ) * Complex.I‖ ≤
      2 * Real.pi / (Real.exp (d * (N : ℝ)) - 1) := by
  let w : ℂ := (N : ℂ) * (((x : ℂ) + (d : ℂ) * I) + (Real.pi : ℂ)) / 2
  have h2iw_re : (2 * w * I).re = -(d * (N : ℝ)) := by
    simp only [w]
    have h1 : 2 * ((N : ℂ) * ((x : ℂ) + (d : ℂ) * I + (Real.pi : ℂ)) / 2) * I =
        -(d * (N : ℝ) : ℂ) + ((N : ℝ) * (x + Real.pi) : ℂ) * I := by
      push_cast; ring_nf; rw [Complex.I_sq]; ring
    rw [h1]; simp
  have hnorm_e : ‖Complex.exp (2 * w * I)‖ = Real.exp (-(d * (N : ℝ))) := by
    rw [Complex.norm_exp, h2iw_re]
  have hdN_pos : 0 < d * (N : ℝ) := mul_pos hd (Nat.cast_pos.mpr (by omega))
  have he_lt_one : Real.exp (-(d * (N : ℝ))) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
  have hden_ne : Complex.exp (2 * w * I) + 1 ≠ 0 := by
    intro h0
    have heq : Complex.exp (2 * w * I) = -1 := eq_neg_of_add_eq_zero_left h0
    have hn : ‖Complex.exp (2 * w * I)‖ = 1 := by rw [heq, norm_neg, norm_one]
    linarith [hnorm_e]
  have hneg_wI : (-w) * I = -(w * I) := by ring
  have hident : midpointKernel N ((x : ℂ) + (d : ℂ) * I) + (Real.pi : ℂ) * I =
      2 * (Real.pi : ℂ) * I * Complex.exp (2 * w * I) / (Complex.exp (2 * w * I) + 1) := by
    change -(Real.pi : ℂ) * Complex.tan w + (Real.pi : ℂ) * I = _
    rw [Complex.tan_eq_sin_div_cos, Complex.sin, Complex.cos, hneg_wI]
    have hmul_eq :
        (Complex.exp (w * I) + Complex.exp (-(w * I))) =
        Complex.exp (-(w * I)) * (Complex.exp (2 * w * I) + 1) := by
      rw [mul_add, mul_one, ← Complex.exp_add]; congr 2; ring
    have hsub_eq :
        (Complex.exp (-(w * I)) - Complex.exp (w * I)) =
        Complex.exp (-(w * I)) * (1 - Complex.exp (2 * w * I)) := by
      rw [mul_sub, mul_one, ← Complex.exp_add]; congr 2; ring
    have heneg_ne : Complex.exp (-(w * I)) ≠ 0 := Complex.exp_ne_zero _
    rw [hsub_eq, hmul_eq]
    set E : ℂ := Complex.exp (2 * w * I)
    set F : ℂ := Complex.exp (-(w * I))
    field_simp [hden_ne, heneg_ne, (two_ne_zero : (2 : ℂ) ≠ 0)]
    ring
  rw [hident, norm_div, norm_mul, norm_mul, norm_mul, Complex.norm_ofNat,
      Complex.norm_real, Real.norm_of_nonneg Real.pi_pos.le, Complex.norm_I, mul_one, hnorm_e]
  have hden_lb : 1 - Real.exp (-(d * (N : ℝ))) ≤ ‖Complex.exp (2 * w * I) + 1‖ := by
    have h1 := norm_sub_norm_le (1 : ℂ) (-Complex.exp (2 * w * I))
    simp only [sub_neg_eq_add, norm_one, norm_neg, hnorm_e, add_comm (1 : ℂ)] at h1
    exact h1
  have h1me_pos : 0 < 1 - Real.exp (-(d * (N : ℝ))) := by linarith
  calc
    2 * Real.pi * Real.exp (-(d * (N : ℝ))) / ‖Complex.exp (2 * w * I) + 1‖
      ≤ 2 * Real.pi * Real.exp (-(d * (N : ℝ))) / (1 - Real.exp (-(d * (N : ℝ)))) :=
        div_le_div_of_nonneg_left (by positivity) h1me_pos hden_lb
    _ = 2 * Real.pi / (Real.exp (d * (N : ℝ)) - 1) := by
        rw [Real.exp_neg]
        have hexp_pos : 0 < Real.exp (d * (N : ℝ)) := Real.exp_pos _
        have hexp_gt1 : 1 < Real.exp (d * (N : ℝ)) := Real.one_lt_exp_iff.mpr hdN_pos
        field_simp [hexp_pos.ne', (sub_pos.mpr hexp_gt1).ne']

/-- Lower horizontal-edge exponential decay bound (`Proposition 3, Part 3`):
on `u = x - i d` (`d > 0`, `N ≥ 1`), `‖K_Δ(x - i d) - i π‖ ≤ 2π / (e^{d N} - 1)`
(obtained from the upper-edge bound by complex conjugation). -/
theorem midpoint_kernel_horizontal_bound_lower {N : ℕ} (hN : 1 ≤ N) {d : ℝ} (hd : 0 < d) (x : ℝ) :
    ‖midpointKernel N ((x : ℂ) - (d : ℂ) * Complex.I) - (Real.pi : ℂ) * Complex.I‖ ≤
      2 * Real.pi / (Real.exp (d * (N : ℝ)) - 1) := by
  have hconj : star (midpointKernel N ((x : ℂ) + (d : ℂ) * I) + (Real.pi : ℂ) * I) =
      midpointKernel N ((x : ℂ) - (d : ℂ) * I) - (Real.pi : ℂ) * I := by
    simp only [midpointKernel, RCLike.star_def, map_add, map_mul, map_neg,
      Complex.conj_ofReal, Complex.conj_I]
    have htan_conj : ∀ z : ℂ, starRingEnd ℂ (Complex.tan z) = Complex.tan (starRingEnd ℂ z) := by
      intro z
      rw [Complex.tan_eq_sin_div_cos, Complex.tan_eq_sin_div_cos, map_div₀,
        Complex.sin_conj, Complex.cos_conj]
    rw [htan_conj]
    simp only [map_div₀, map_mul, map_add, Complex.conj_ofReal, Complex.conj_I,
      map_natCast, map_ofNat]
    ring_nf
  rw [← hconj, norm_star]
  exact midpoint_kernel_horizontal_bound hN hd x

/-- Left vertical-edge kernel bound (`Proposition 3, Part 3`):
on `u = -π + i v`, `‖K_Δ(-π + i v)‖ ≤ π`. -/
theorem midpoint_kernel_vertical_bound (N : ℕ) (v : ℝ) :
    ‖midpointKernel N (-(Real.pi : ℂ) + (v : ℂ) * Complex.I)‖ ≤ Real.pi := by
  let y : ℝ := (N : ℝ) * v / 2
  have harg : (N : ℂ) * (-(Real.pi : ℂ) + (v : ℂ) * I + (Real.pi : ℂ)) / 2 = (y : ℂ) * I := by
    simp only [y]; push_cast; ring
  simp only [midpointKernel, harg]
  rw [norm_mul, norm_neg, Complex.norm_real, Real.norm_of_nonneg Real.pi_pos.le]
  have htan_le : ‖Complex.tan ((y : ℂ) * I)‖ ≤ 1 := by
    rw [Complex.tan_eq_sin_div_cos, Complex.sin, Complex.cos]
    have hyI : (y : ℂ) * I * I = -(y : ℂ) := by rw [mul_assoc, Complex.I_mul_I]; ring
    have hnyI : -((y : ℂ) * I) * I = (y : ℂ) := by rw [neg_mul, hyI, neg_neg]
    rw [hyI, hnyI]
    have hnum_eq : (Complex.exp (y : ℂ) - Complex.exp (-(y : ℂ))) * I / 2 /
        ((Complex.exp (-(y : ℂ)) + Complex.exp (y : ℂ)) / 2) =
        ((Real.exp y - Real.exp (-y)) / (Real.exp (-y) + Real.exp y) : ℝ) * I := by
      rw [← Complex.ofReal_exp, ← Complex.ofReal_neg, ← Complex.ofReal_exp]
      have hpos : ((Real.exp (-y) + Real.exp y : ℝ) : ℂ) ≠ 0 :=
        Complex.ofReal_ne_zero.mpr (add_pos (Real.exp_pos _) (Real.exp_pos _)).ne'
      push_cast; field_simp [hpos]
    rw [hnum_eq, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs]
    have hden_pos : 0 < Real.exp (-y) + Real.exp y := add_pos (Real.exp_pos _) (Real.exp_pos _)
    rw [abs_div, abs_of_pos hden_pos, div_le_one hden_pos, abs_le]
    constructor <;> linarith [Real.exp_pos y, Real.exp_pos (-y)]
  calc Real.pi * ‖Complex.tan ((y : ℂ) * I)‖ ≤ Real.pi * 1 :=
        mul_le_mul_of_nonneg_left htan_le Real.pi_pos.le
    _ = Real.pi := mul_one _

/-- Right vertical-edge kernel bound (`Proposition 3, Part 3`):
on `u = +π + i v`, `‖K_Δ(π + i v)‖ ≤ π` (by `π`-periodicity of `tan`). -/
theorem midpoint_kernel_vertical_bound_right (N : ℕ) (v : ℝ) :
    ‖midpointKernel N ((Real.pi : ℂ) + (v : ℂ) * Complex.I)‖ ≤ Real.pi := by
  have hshift : midpointKernel N ((Real.pi : ℂ) + (v : ℂ) * I) =
      midpointKernel N (-(Real.pi : ℂ) + (v : ℂ) * I) := by
    simp only [midpointKernel]
    congr 1
    have harg : (N : ℂ) * ((Real.pi : ℂ) + (v : ℂ) * I + (Real.pi : ℂ)) / 2 =
        (N : ℂ) * (-(Real.pi : ℂ) + (v : ℂ) * I + (Real.pi : ℂ)) / 2 + (N : ℂ) * (Real.pi : ℂ) := by
      ring
    rw [harg]
    have hper : ∀ z : ℂ, ∀ k : ℕ, Complex.tan (z + (k : ℂ) * (Real.pi : ℂ)) = Complex.tan z := by
      intro z k
      induction k with
      | zero => simp
      | succ k ih =>
        rw [Nat.cast_succ, add_mul, one_mul, ← add_assoc, Complex.tan_add_pi, ih]
    exact hper _ N
  rw [hshift]
  exact midpoint_kernel_vertical_bound N v

/-- **Proposition 3 (`prop:talbot`, Part 3 — Omitted-ray exponential tail bound)**:
On an appended ray `q_±(v) = q(±π) + v (-cos γ ± i sin γ)` (`v ≥ 0`, `cos γ > 0`) where the
scaled Bromwich integrand satisfies `‖g_ray(v)‖ ≤ C_ray exp(-η N (b + v cos γ))`, the improper
integral over `v ∈ (0, ∞)` has norm at most `(C_ray / (η cos γ)) exp(-η b N) / N`. -/
theorem talbot_ray_tail_bound
    {g_ray : ℝ → ℂ} {η b γ C_ray : ℝ} {N : ℕ}
    (hN : 1 ≤ N) (hη : 0 < η) (hcos : 0 < Real.cos γ)
    (hInt : IntegrableOn g_ray (Set.Ioi 0) volume)
    (hbd : ∀ v ∈ Set.Ioi (0 : ℝ),
      ‖g_ray v‖ ≤ C_ray * Real.exp (-(η * (N : ℝ) * (b + v * Real.cos γ)))) :
    ‖∫ v in Set.Ioi (0 : ℝ), g_ray v‖ ≤
      (C_ray / (η * Real.cos γ)) * Real.exp (-(η * b) * (N : ℝ)) / (N : ℝ) := by
  let a : ℝ := -(η * (N : ℝ) * Real.cos γ)
  have ha_neg : a < 0 := by
    have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
    dsimp [a]; nlinarith [mul_pos (mul_pos hη hNpos) hcos]
  have hDom_int : IntegrableOn (fun v : ℝ => C_ray * Real.exp (-(η * b) * (N : ℝ)) * Real.exp (a * v))
      (Set.Ioi 0) volume :=
    (integrableOn_exp_mul_Ioi ha_neg 0).const_mul _
  have hnorm_le : ‖∫ v in Set.Ioi (0 : ℝ), g_ray v‖ ≤
      ∫ v in Set.Ioi (0 : ℝ), C_ray * Real.exp (-(η * b) * (N : ℝ)) * Real.exp (a * v) := by
    calc
      ‖∫ v in Set.Ioi (0 : ℝ), g_ray v‖
        ≤ ∫ v in Set.Ioi (0 : ℝ), ‖g_ray v‖ := norm_integral_le_integral_norm _
      _ ≤ ∫ v in Set.Ioi (0 : ℝ), C_ray * Real.exp (-(η * b) * (N : ℝ)) * Real.exp (a * v) := by
          refine setIntegral_mono_on hInt.norm hDom_int measurableSet_Ioi fun v hv => ?_
          have hexp : Real.exp (-(η * (N : ℝ) * (b + v * Real.cos γ))) =
              Real.exp (-(η * b) * (N : ℝ)) * Real.exp (a * v) := by
            rw [← Real.exp_add]; congr 1; dsimp [a]; ring
          have hb := hbd v hv
          rw [hexp, ← mul_assoc] at hb
          exact hb
  rw [MeasureTheory.integral_const_mul, integral_exp_mul_Ioi ha_neg 0, mul_zero, Real.exp_zero] at hnorm_le
  have hN_ne : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hη_ne : η ≠ 0 := hη.ne'
  have hcos_ne : Real.cos γ ≠ 0 := hcos.ne'
  have hrhs : C_ray * Real.exp (-(η * b) * (N : ℝ)) * (-1 / a) =
      (C_ray / (η * Real.cos γ)) * Real.exp (-(η * b) * (N : ℝ)) / (N : ℝ) := by
    dsimp [a]; field_simp [hN_ne, hη_ne, hcos_ne]
  linarith

/-- **Proposition 3 (`prop:talbot`, Part 3a — Midpoint quadrature error bound from the residue
contour identity)**:
Given an integrand `g : ℂ → ℂ` bounded on the horizontal edges `x ± i d` by `C₂ exp(η M_q N)` and
on the vertical edges `±π + i v` by `C₂ exp(-η b N)`, whose midpoint quadrature error admits the
standard Cauchy residue boundary decomposition on `∂R_d` (horizontal kernel residuals
`K_Δ(x ± i d) ± i π` plus vertical edges `±π + i v` with `K_Δ ± i π`), wires
`midpoint_kernel_horizontal_bound`, `midpoint_kernel_horizontal_bound_lower`,
`midpoint_kernel_vertical_bound`, and `midpoint_kernel_vertical_bound_right` to prove the exact
two-term exponential error bound `≤ C_h exp(-(d - η M_q) N) + C_v exp(-η b N)`. -/
theorem talbot_midpoint_quadrature_error_from_residue
    {N : ℕ} (hN : 1 ≤ N) {d η M_q b C₂ : ℝ} (hd : 0 < d) (hC₂ : 0 ≤ C₂)
    (g : ℂ → ℂ)
    (hHorUp : ∀ x ∈ Set.Icc (-Real.pi) Real.pi,
      ‖g ((x : ℂ) + (d : ℂ) * I)‖ ≤ C₂ * Real.exp (η * M_q * (N : ℝ)))
    (hHorLo : ∀ x ∈ Set.Icc (-Real.pi) Real.pi,
      ‖g ((x : ℂ) - (d : ℂ) * I)‖ ≤ C₂ * Real.exp (η * M_q * (N : ℝ)))
    (hVertL : ∀ v ∈ Set.Icc (-d) d,
      ‖g (-(Real.pi : ℂ) + (v : ℂ) * I)‖ ≤ C₂ * Real.exp (-(η * b) * (N : ℝ)))
    (hVertR : ∀ v ∈ Set.Icc (-d) d,
      ‖g ((Real.pi : ℂ) + (v : ℂ) * I)‖ ≤ C₂ * Real.exp (-(η * b) * (N : ℝ)))
    -- Cauchy residue boundary representation of `Δ ∑ g(u_j) - ∫_{-π}^π g(x) dx` on `∂R_d`
    (hResidue :
      talbotMidpointQuad N g - ∫ x in (-Real.pi)..Real.pi, g (x : ℂ) =
        (1 / (2 * Real.pi * I)) * (
          - (∫ x in (-Real.pi)..Real.pi,
              g ((x : ℂ) + (d : ℂ) * I) * (midpointKernel N ((x : ℂ) + (d : ℂ) * I) + (Real.pi : ℂ) * I))
          + (∫ x in (-Real.pi)..Real.pi,
              g ((x : ℂ) - (d : ℂ) * I) * (midpointKernel N ((x : ℂ) - (d : ℂ) * I) - (Real.pi : ℂ) * I))
          + I * (∫ v in (-d)..d,
              g ((Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N ((Real.pi : ℂ) + (v : ℂ) * I))
          - I * (∫ v in (-d)..d,
              g (-(Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N (-(Real.pi : ℂ) + (v : ℂ) * I)))
        + (1 / 2) * I * (
            (∫ v in (0 : ℝ)..d, g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I))
          - (∫ v in (-d)..0, g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I)))) :
    let C_h : ℝ := (4 * Real.pi * C₂) / (1 - Real.exp (-d))
    let C_v : ℝ := 4 * d * C₂
    ‖talbotMidpointQuad N g - ∫ x in (-Real.pi)..Real.pi, g (x : ℂ)‖ ≤
      C_h * Real.exp (-((d - η * M_q) * (N : ℝ))) + C_v * Real.exp (-(η * b) * (N : ℝ)) := by
  intro C_h C_v
  have hpi : 0 < Real.pi := Real.pi_pos
  have h1me_pos : 0 < 1 - Real.exp (-d) := by
    have : Real.exp (-d) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
    linarith
  have hkern_exp : 2 * Real.pi / (Real.exp (d * (N : ℝ)) - 1) ≤
      (2 * Real.pi / (1 - Real.exp (-d))) * Real.exp (-(d * (N : ℝ))) := by
    have hdN_ge : d ≤ d * (N : ℝ) := by
      have h1N : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
      nlinarith
    have hexp_pos : 0 < Real.exp (d * (N : ℝ)) := Real.exp_pos _
    have hexp_gt1 : 1 < Real.exp (d * (N : ℝ)) := Real.one_lt_exp_iff.mpr (by linarith)
    have hle : Real.exp (-(d * (N : ℝ))) ≤ Real.exp (-d) := Real.exp_le_exp.mpr (by linarith)
    have hrewrite : 2 * Real.pi / (Real.exp (d * (N : ℝ)) - 1) =
        (2 * Real.pi / (1 - Real.exp (-(d * (N : ℝ))))) * Real.exp (-(d * (N : ℝ))) := by
      rw [Real.exp_neg]
      have hne1 : 1 - (Real.exp (d * (N : ℝ)))⁻¹ ≠ 0 := by
        have hinv_lt : (Real.exp (d * (N : ℝ)))⁻¹ < 1 := inv_lt_one_of_one_lt₀ hexp_gt1
        linarith
      field_simp [hexp_pos.ne', (sub_pos.mpr hexp_gt1).ne', hne1]
    rw [hrewrite]
    refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le
    exact div_le_div_of_nonneg_left (by positivity) h1me_pos (by linarith)
  have hHor_bound : ∀ (sgn : ℝ), (sgn = 1 ∨ sgn = -1) →
      ‖∫ x in (-Real.pi)..Real.pi,
        g ((x : ℂ) + (sgn * d : ℂ) * I) *
          (midpointKernel N ((x : ℂ) + (sgn * d : ℂ) * I) + (sgn * Real.pi : ℂ) * I)‖ ≤
      (4 * Real.pi ^ 2 * C₂ / (1 - Real.exp (-d))) * Real.exp (-((d - η * M_q) * (N : ℝ))) := by
    intro sgn hsgn
    have hpt : ∀ x ∈ Set.uIoc (-Real.pi) Real.pi,
        ‖g ((x : ℂ) + (sgn * d : ℂ) * I) *
          (midpointKernel N ((x : ℂ) + (sgn * d : ℂ) * I) + (sgn * Real.pi : ℂ) * I)‖ ≤
        (C₂ * Real.exp (η * M_q * (N : ℝ))) *
          ((2 * Real.pi / (1 - Real.exp (-d))) * Real.exp (-(d * (N : ℝ)))) := by
      intro x hx
      rw [Set.uIoc_of_le (by linarith)] at hx
      have hxIcc : x ∈ Set.Icc (-Real.pi) Real.pi := ⟨hx.1.le, hx.2⟩
      rw [norm_mul]
      rcases hsgn with rfl | rfl
      · simp only [one_mul, Complex.ofReal_one]
        refine mul_le_mul (hHorUp x hxIcc) ((midpoint_kernel_horizontal_bound hN hd x).trans hkern_exp)
          (norm_nonneg _) (by positivity)
      · have harg : (x : ℂ) + ((-1 : ℂ) * (d : ℂ)) * I = (x : ℂ) - (d : ℂ) * I := by ring
        have hg : ‖g ((x : ℂ) + ((-1 : ℂ) * (d : ℂ)) * I)‖ ≤ C₂ * Real.exp (η * M_q * (N : ℝ)) := by
          rw [harg]; exact hHorLo x hxIcc
        have hk_eq : midpointKernel N ((x : ℂ) + ((-1 : ℂ) * (d : ℂ)) * I) + ((-1 : ℂ) * (Real.pi : ℂ)) * I =
            midpointKernel N ((x : ℂ) - (d : ℂ) * I) - (Real.pi : ℂ) * I := by
          rw [harg]; ring
        have hk : ‖midpointKernel N ((x : ℂ) + ((-1 : ℂ) * (d : ℂ)) * I) + ((-1 : ℂ) * (Real.pi : ℂ)) * I‖ ≤
            2 * Real.pi / (Real.exp (d * (N : ℝ)) - 1) := by
          rw [hk_eq]; exact midpoint_kernel_horizontal_bound_lower hN hd x
        have hgoal := mul_le_mul hg (hk.trans hkern_exp) (norm_nonneg _) (by positivity)
        simpa [Complex.ofReal_mul, Complex.ofReal_neg, Complex.ofReal_one] using hgoal
    have hint := intervalIntegral.norm_integral_le_of_norm_le_const hpt
    have hlen : |Real.pi - -Real.pi| = 2 * Real.pi := by
      rw [sub_neg_eq_add, abs_of_pos (by linarith)]
      ring
    rw [hlen] at hint
    have hexp_comb : Real.exp (η * M_q * (N : ℝ)) * Real.exp (-(d * (N : ℝ))) =
        Real.exp (-((d - η * M_q) * (N : ℝ))) := by
      rw [← Real.exp_add]; congr 1; ring
    calc
      ‖∫ x in (-Real.pi)..Real.pi, _‖
        ≤ (C₂ * Real.exp (η * M_q * (N : ℝ))) *
            ((2 * Real.pi / (1 - Real.exp (-d))) * Real.exp (-(d * (N : ℝ)))) * (2 * Real.pi) := hint
      _ = (4 * Real.pi ^ 2 * C₂ / (1 - Real.exp (-d))) *
            (Real.exp (η * M_q * (N : ℝ)) * Real.exp (-(d * (N : ℝ)))) := by ring
      _ = (4 * Real.pi ^ 2 * C₂ / (1 - Real.exp (-d))) *
            Real.exp (-((d - η * M_q) * (N : ℝ))) := by rw [hexp_comb]
  have hVertR_int : ‖∫ v in (-d)..d,
      g ((Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N ((Real.pi : ℂ) + (v : ℂ) * I)‖ ≤
      2 * d * Real.pi * C₂ * Real.exp (-(η * b) * (N : ℝ)) := by
    have hpt : ∀ v ∈ Set.uIoc (-d) d,
        ‖g ((Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N ((Real.pi : ℂ) + (v : ℂ) * I)‖ ≤
        C₂ * Real.exp (-(η * b) * (N : ℝ)) * Real.pi := by
      intro v hv
      rw [Set.uIoc_of_le (by linarith)] at hv
      rw [norm_mul]
      exact mul_le_mul (hVertR v ⟨hv.1.le, hv.2⟩) (midpoint_kernel_vertical_bound_right N v)
        (norm_nonneg _) (by positivity)
    have hint := intervalIntegral.norm_integral_le_of_norm_le_const hpt
    have hlen : |d - -d| = 2 * d := by rw [sub_neg_eq_add, abs_of_pos (by linarith)]; ring
    rw [hlen] at hint
    linarith
  have hVertL_int : ‖∫ v in (-d)..d,
      g (-(Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N (-(Real.pi : ℂ) + (v : ℂ) * I)‖ ≤
      2 * d * Real.pi * C₂ * Real.exp (-(η * b) * (N : ℝ)) := by
    have hpt : ∀ v ∈ Set.uIoc (-d) d,
        ‖g (-(Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N (-(Real.pi : ℂ) + (v : ℂ) * I)‖ ≤
        C₂ * Real.exp (-(η * b) * (N : ℝ)) * Real.pi := by
      intro v hv
      rw [Set.uIoc_of_le (by linarith)] at hv
      rw [norm_mul]
      exact mul_le_mul (hVertL v ⟨hv.1.le, hv.2⟩) (midpoint_kernel_vertical_bound N v)
        (norm_nonneg _) (by positivity)
    have hint := intervalIntegral.norm_integral_le_of_norm_le_const hpt
    have hlen : |d - -d| = 2 * d := by rw [sub_neg_eq_add, abs_of_pos (by linarith)]; ring
    rw [hlen] at hint
    linarith
  have hShift_top : ‖∫ v in (0 : ℝ)..d,
      g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I)‖ ≤
      2 * d * C₂ * Real.exp (-(η * b) * (N : ℝ)) := by
    have hpt : ∀ v ∈ Set.uIoc (0 : ℝ) d,
        ‖g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I)‖ ≤
        2 * C₂ * Real.exp (-(η * b) * (N : ℝ)) := by
      intro v hv
      rw [Set.uIoc_of_le hd.le] at hv
      have hvIcc : v ∈ Set.Icc (-d) d := ⟨by linarith [hv.1], hv.2⟩
      calc ‖g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I)‖
          ≤ ‖g ((Real.pi : ℂ) + (v : ℂ) * I)‖ + ‖g (-(Real.pi : ℂ) + (v : ℂ) * I)‖ := norm_sub_le _ _
        _ ≤ C₂ * Real.exp (-(η * b) * (N : ℝ)) + C₂ * Real.exp (-(η * b) * (N : ℝ)) :=
            add_le_add (hVertR v hvIcc) (hVertL v hvIcc)
        _ = 2 * C₂ * Real.exp (-(η * b) * (N : ℝ)) := by ring
    have hint := intervalIntegral.norm_integral_le_of_norm_le_const hpt
    have hlen : |d - 0| = d := by rw [sub_zero, abs_of_pos hd]
    rw [hlen] at hint; linarith
  have hShift_bot : ‖∫ v in (-d)..0,
      g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I)‖ ≤
      2 * d * C₂ * Real.exp (-(η * b) * (N : ℝ)) := by
    have hpt : ∀ v ∈ Set.uIoc (-d) 0,
        ‖g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I)‖ ≤
        2 * C₂ * Real.exp (-(η * b) * (N : ℝ)) := by
      intro v hv
      rw [Set.uIoc_of_le (by linarith)] at hv
      have hvIcc : v ∈ Set.Icc (-d) d := ⟨hv.1.le, by linarith [hv.2]⟩
      calc ‖g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I)‖
          ≤ ‖g ((Real.pi : ℂ) + (v : ℂ) * I)‖ + ‖g (-(Real.pi : ℂ) + (v : ℂ) * I)‖ := norm_sub_le _ _
        _ ≤ C₂ * Real.exp (-(η * b) * (N : ℝ)) + C₂ * Real.exp (-(η * b) * (N : ℝ)) :=
            add_le_add (hVertR v hvIcc) (hVertL v hvIcc)
        _ = 2 * C₂ * Real.exp (-(η * b) * (N : ℝ)) := by ring
    have hint := intervalIntegral.norm_integral_le_of_norm_le_const hpt
    have hlen : |(0 : ℝ) - -d| = d := by rw [zero_sub, neg_neg, abs_of_pos hd]
    rw [hlen] at hint; linarith
  -- Assemble triangle inequality on `hResidue`
  rw [hResidue]
  have h1_norm : ‖(1 : ℂ) / (2 * Real.pi * I)‖ = 1 / (2 * Real.pi) := by
    rw [norm_div, norm_one, norm_mul, norm_mul, Complex.norm_ofNat, Complex.norm_real,
      Real.norm_of_nonneg hpi.le, Complex.norm_I, mul_one]
  have hhalf_norm : ‖(1 / 2 : ℂ) * I‖ = 1 / 2 := by
    rw [norm_mul, norm_div, norm_one, Complex.norm_ofNat, Complex.norm_I, mul_one]
  have hUp := hHor_bound 1 (Or.inl rfl)
  have hLo := hHor_bound (-1) (Or.inr rfl)
  simp only [one_mul, Complex.ofReal_one] at hUp
  have hLo' : ‖∫ x in (-Real.pi)..Real.pi,
      g ((x : ℂ) - (d : ℂ) * I) * (midpointKernel N ((x : ℂ) - (d : ℂ) * I) - (Real.pi : ℂ) * I)‖ ≤
      (4 * Real.pi ^ 2 * C₂ / (1 - Real.exp (-d))) * Real.exp (-((d - η * M_q) * (N : ℝ))) := by
    have hfun : (fun x : ℝ => g ((x : ℂ) - (d : ℂ) * I) *
          (midpointKernel N ((x : ℂ) - (d : ℂ) * I) - (Real.pi : ℂ) * I)) =
        (fun x : ℝ => g ((x : ℂ) + ((-1 : ℂ) * (d : ℂ)) * I) *
          (midpointKernel N ((x : ℂ) + ((-1 : ℂ) * (d : ℂ)) * I) + ((-1 : ℂ) * (Real.pi : ℂ)) * I)) := by
      funext x
      have harg : (x : ℂ) - (d : ℂ) * I = (x : ℂ) + ((-1 : ℂ) * (d : ℂ)) * I := by ring
      rw [harg]; ring
    rw [hfun]
    simpa [Complex.ofReal_mul, Complex.ofReal_neg, Complex.ofReal_one] using hLo
  have hpart1 : ‖(1 / (2 * Real.pi * I)) * (
        - (∫ x in (-Real.pi)..Real.pi,
            g ((x : ℂ) + (d : ℂ) * I) * (midpointKernel N ((x : ℂ) + (d : ℂ) * I) + (Real.pi : ℂ) * I))
        + (∫ x in (-Real.pi)..Real.pi,
            g ((x : ℂ) - (d : ℂ) * I) * (midpointKernel N ((x : ℂ) - (d : ℂ) * I) - (Real.pi : ℂ) * I))
        + I * (∫ v in (-d)..d,
            g ((Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N ((Real.pi : ℂ) + (v : ℂ) * I))
        - I * (∫ v in (-d)..d,
            g (-(Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N (-(Real.pi : ℂ) + (v : ℂ) * I)))‖ ≤
      C_h * Real.exp (-((d - η * M_q) * (N : ℝ))) + 2 * d * C₂ * Real.exp (-(η * b) * (N : ℝ)) := by
    rw [norm_mul, h1_norm]
    set A1 := ∫ x in (-Real.pi)..Real.pi,
      g ((x : ℂ) + (d : ℂ) * I) * (midpointKernel N ((x : ℂ) + (d : ℂ) * I) + (Real.pi : ℂ) * I)
    set A2 := ∫ x in (-Real.pi)..Real.pi,
      g ((x : ℂ) - (d : ℂ) * I) * (midpointKernel N ((x : ℂ) - (d : ℂ) * I) - (Real.pi : ℂ) * I)
    set A3 := ∫ v in (-d)..d,
      g ((Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N ((Real.pi : ℂ) + (v : ℂ) * I)
    set A4 := ∫ v in (-d)..d,
      g (-(Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N (-(Real.pi : ℂ) + (v : ℂ) * I)
    have htri : ‖-A1 + A2 + I * A3 - I * A4‖ ≤ ‖A1‖ + ‖A2‖ + ‖A3‖ + ‖A4‖ := by
      have h1 := norm_sub_le (-A1 + A2 + I * A3) (I * A4)
      have h2 := norm_add_le (-A1 + A2) (I * A3)
      have h3 := norm_add_le (-A1) A2
      rw [norm_mul, Complex.norm_I, one_mul] at h1 h2
      rw [norm_neg] at h3
      linarith
    have hsum : ‖A1‖ + ‖A2‖ + ‖A3‖ + ‖A4‖ ≤
        2 * ((4 * Real.pi ^ 2 * C₂ / (1 - Real.exp (-d))) * Real.exp (-((d - η * M_q) * (N : ℝ)))) +
        2 * (2 * d * Real.pi * C₂ * Real.exp (-(η * b) * (N : ℝ))) := by
      linarith [hUp, hLo', hVertR_int, hVertL_int]
    have hstep := mul_le_mul_of_nonneg_left (htri.trans hsum) (by positivity : (0 : ℝ) ≤ 1 / (2 * Real.pi))
    have halg : 1 / (2 * Real.pi) *
        (2 * ((4 * Real.pi ^ 2 * C₂ / (1 - Real.exp (-d))) * Real.exp (-((d - η * M_q) * (N : ℝ)))) +
         2 * (2 * d * Real.pi * C₂ * Real.exp (-(η * b) * (N : ℝ)))) =
        C_h * Real.exp (-((d - η * M_q) * (N : ℝ))) + 2 * d * C₂ * Real.exp (-(η * b) * (N : ℝ)) := by
      dsimp [C_h]; field_simp [hpi.ne', h1me_pos.ne']
    linarith
  have hpart2 : ‖(1 / 2 : ℂ) * I * (
      (∫ v in (0 : ℝ)..d, g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I)) -
      (∫ v in (-d)..0, g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I)))‖ ≤
      2 * d * C₂ * Real.exp (-(η * b) * (N : ℝ)) := by
    rw [norm_mul, hhalf_norm]
    have htri := norm_sub_le
      (∫ v in (0 : ℝ)..d, g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I))
      (∫ v in (-d)..0, g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I))
    linarith [hShift_top, hShift_bot]
  calc
    ‖_ + _‖ ≤ ‖_‖ + ‖_‖ := norm_add_le _ _
    _ ≤ (C_h * Real.exp (-((d - η * M_q) * (N : ℝ))) + 2 * d * C₂ * Real.exp (-(η * b) * (N : ℝ))) +
        2 * d * C₂ * Real.exp (-(η * b) * (N : ℝ)) := add_le_add hpart1 hpart2
    _ = C_h * Real.exp (-((d - η * M_q) * (N : ℝ))) + C_v * Real.exp (-(η * b) * (N : ℝ)) := by
        dsimp [C_v]; ring

/-- **Proposition 3 (`prop:talbot`, Part 3b — Combined forward, Jacobian, and reverse-mode
geometric convergence)**:
Combines `talbot_midpoint_quadrature_error_from_residue` and `talbot_ray_tail_bound` for BOTH the
forward Laplace transform `P` and parameter derivative `D_θ P` (and any bounded reverse-mode
cotangent `wᵀ D_θ P`), yielding `‖P_N - P‖ + ‖D_θ P_N - D_θ P‖ ≤ C_* exp(-c N)` and
`‖w * (D_θ P_N - D_θ P)‖ ≤ ‖w‖ C_* exp(-c N)` with stiffness-independent exponent
`c = min (d - η M_q) (η b) > 0`. -/
theorem prop_talbot_geometric_convergence
    {d η M_q b γ C₂ C_ray : ℝ}
    (hd : 0 < d) (hη : 0 < η) (hcos : 0 < Real.cos γ) (hC₂ : 0 ≤ C₂) (hCray : 0 ≤ C_ray)
    (hhor : η * M_q < d) (hηb : 0 < η * b)
    (P dP : ℂ)
    (gF gG : ℕ → ℂ → ℂ)
    (rF_pos rF_neg rG_pos rG_neg : ℕ → ℝ → ℂ)
    -- Bromwich contour = finite arc `[-π, π]` + two appended rays
    (hBromF : ∀ N : ℕ, 1 ≤ N →
      P = (∫ x in (-Real.pi)..Real.pi, gF N (x : ℂ)) +
          (∫ v in Set.Ioi (0 : ℝ), rF_pos N v) + (∫ v in Set.Ioi (0 : ℝ), rF_neg N v))
    (hBromG : ∀ N : ℕ, 1 ≤ N →
      dP = (∫ x in (-Real.pi)..Real.pi, gG N (x : ℂ)) +
           (∫ v in Set.Ioi (0 : ℝ), rG_pos N v) + (∫ v in Set.Ioi (0 : ℝ), rG_neg N v))
    -- Edge bounds & residue identities for `gF` and `gG`
    (hF_edge : ∀ N : ℕ, 1 ≤ N →
      (∀ x ∈ Set.Icc (-Real.pi) Real.pi, ‖gF N ((x : ℂ) + (d : ℂ) * I)‖ ≤ C₂ * Real.exp (η * M_q * (N : ℝ))) ∧
      (∀ x ∈ Set.Icc (-Real.pi) Real.pi, ‖gF N ((x : ℂ) - (d : ℂ) * I)‖ ≤ C₂ * Real.exp (η * M_q * (N : ℝ))) ∧
      (∀ v ∈ Set.Icc (-d) d, ‖gF N (-(Real.pi : ℂ) + (v : ℂ) * I)‖ ≤ C₂ * Real.exp (-(η * b) * (N : ℝ))) ∧
      (∀ v ∈ Set.Icc (-d) d, ‖gF N ((Real.pi : ℂ) + (v : ℂ) * I)‖ ≤ C₂ * Real.exp (-(η * b) * (N : ℝ))) ∧
      (talbotMidpointQuad N (gF N) - ∫ x in (-Real.pi)..Real.pi, gF N (x : ℂ) =
        (1 / (2 * Real.pi * I)) * (
          - (∫ x in (-Real.pi)..Real.pi,
              gF N ((x : ℂ) + (d : ℂ) * I) * (midpointKernel N ((x : ℂ) + (d : ℂ) * I) + (Real.pi : ℂ) * I))
          + (∫ x in (-Real.pi)..Real.pi,
              gF N ((x : ℂ) - (d : ℂ) * I) * (midpointKernel N ((x : ℂ) - (d : ℂ) * I) - (Real.pi : ℂ) * I))
          + I * (∫ v in (-d)..d,
              gF N ((Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N ((Real.pi : ℂ) + (v : ℂ) * I))
          - I * (∫ v in (-d)..d,
              gF N (-(Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N (-(Real.pi : ℂ) + (v : ℂ) * I)))
        + (1 / 2) * I * (
            (∫ v in (0 : ℝ)..d, gF N ((Real.pi : ℂ) + (v : ℂ) * I) - gF N (-(Real.pi : ℂ) + (v : ℂ) * I))
          - (∫ v in (-d)..0, gF N ((Real.pi : ℂ) + (v : ℂ) * I) - gF N (-(Real.pi : ℂ) + (v : ℂ) * I)))))
    (hG_edge : ∀ N : ℕ, 1 ≤ N →
      (∀ x ∈ Set.Icc (-Real.pi) Real.pi, ‖gG N ((x : ℂ) + (d : ℂ) * I)‖ ≤ C₂ * Real.exp (η * M_q * (N : ℝ))) ∧
      (∀ x ∈ Set.Icc (-Real.pi) Real.pi, ‖gG N ((x : ℂ) - (d : ℂ) * I)‖ ≤ C₂ * Real.exp (η * M_q * (N : ℝ))) ∧
      (∀ v ∈ Set.Icc (-d) d, ‖gG N (-(Real.pi : ℂ) + (v : ℂ) * I)‖ ≤ C₂ * Real.exp (-(η * b) * (N : ℝ))) ∧
      (∀ v ∈ Set.Icc (-d) d, ‖gG N ((Real.pi : ℂ) + (v : ℂ) * I)‖ ≤ C₂ * Real.exp (-(η * b) * (N : ℝ))) ∧
      (talbotMidpointQuad N (gG N) - ∫ x in (-Real.pi)..Real.pi, gG N (x : ℂ) =
        (1 / (2 * Real.pi * I)) * (
          - (∫ x in (-Real.pi)..Real.pi,
              gG N ((x : ℂ) + (d : ℂ) * I) * (midpointKernel N ((x : ℂ) + (d : ℂ) * I) + (Real.pi : ℂ) * I))
          + (∫ x in (-Real.pi)..Real.pi,
              gG N ((x : ℂ) - (d : ℂ) * I) * (midpointKernel N ((x : ℂ) - (d : ℂ) * I) - (Real.pi : ℂ) * I))
          + I * (∫ v in (-d)..d,
              gG N ((Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N ((Real.pi : ℂ) + (v : ℂ) * I))
          - I * (∫ v in (-d)..d,
              gG N (-(Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N (-(Real.pi : ℂ) + (v : ℂ) * I)))
        + (1 / 2) * I * (
            (∫ v in (0 : ℝ)..d, gG N ((Real.pi : ℂ) + (v : ℂ) * I) - gG N (-(Real.pi : ℂ) + (v : ℂ) * I))
          - (∫ v in (-d)..0, gG N ((Real.pi : ℂ) + (v : ℂ) * I) - gG N (-(Real.pi : ℂ) + (v : ℂ) * I)))))
    -- Ray tail bounds
    (hRay : ∀ N : ℕ, 1 ≤ N →
      IntegrableOn (rF_pos N) (Set.Ioi 0) volume ∧
      IntegrableOn (rF_neg N) (Set.Ioi 0) volume ∧
      IntegrableOn (rG_pos N) (Set.Ioi 0) volume ∧
      IntegrableOn (rG_neg N) (Set.Ioi 0) volume ∧
      (∀ v ∈ Set.Ioi (0 : ℝ), ‖rF_pos N v‖ ≤ C_ray * Real.exp (-(η * (N : ℝ) * (b + v * Real.cos γ)))) ∧
      (∀ v ∈ Set.Ioi (0 : ℝ), ‖rF_neg N v‖ ≤ C_ray * Real.exp (-(η * (N : ℝ) * (b + v * Real.cos γ)))) ∧
      (∀ v ∈ Set.Ioi (0 : ℝ), ‖rG_pos N v‖ ≤ C_ray * Real.exp (-(η * (N : ℝ) * (b + v * Real.cos γ)))) ∧
      (∀ v ∈ Set.Ioi (0 : ℝ), ‖rG_neg N v‖ ≤ C_ray * Real.exp (-(η * (N : ℝ) * (b + v * Real.cos γ))))) :
    let c : ℝ := min (d - η * M_q) (η * b)
    let C_star : ℝ := 2 * ((4 * Real.pi * C₂) / (1 - Real.exp (-d)) + 4 * d * C₂ + 2 * C_ray / (η * Real.cos γ))
    0 < c ∧
    (∀ N : ℕ, 1 ≤ N →
      ‖talbotMidpointQuad N (gF N) - P‖ + ‖talbotMidpointQuad N (gG N) - dP‖ ≤
        C_star * Real.exp (-c * (N : ℝ))) ∧
    (∀ (w : ℂ) (N : ℕ), 1 ≤ N →
      ‖w * (talbotMidpointQuad N (gG N) - dP)‖ ≤ ‖w‖ * C_star * Real.exp (-c * (N : ℝ))) := by
  intro c C_star
  have hc_pos : 0 < c := lt_min (by linarith) hηb
  have h1me_pos : 0 < 1 - Real.exp (-d) := by
    have : Real.exp (-d) < 1 := Real.exp_lt_one_iff.mpr (by linarith); linarith
  have hCh_nn : 0 ≤ (4 * Real.pi * C₂) / (1 - Real.exp (-d)) := by positivity
  have hCv_nn : 0 ≤ 4 * d * C₂ + 2 * C_ray / (η * Real.cos γ) := by positivity
  have hsingle : ∀ (Q : ℂ) (g : ℂ → ℂ) (rp rn : ℝ → ℂ) (N : ℕ), 1 ≤ N →
      Q = (∫ x in (-Real.pi)..Real.pi, g (x : ℂ)) +
          (∫ v in Set.Ioi (0 : ℝ), rp v) + (∫ v in Set.Ioi (0 : ℝ), rn v) →
      (∀ x ∈ Set.Icc (-Real.pi) Real.pi, ‖g ((x : ℂ) + (d : ℂ) * I)‖ ≤ C₂ * Real.exp (η * M_q * (N : ℝ))) →
      (∀ x ∈ Set.Icc (-Real.pi) Real.pi, ‖g ((x : ℂ) - (d : ℂ) * I)‖ ≤ C₂ * Real.exp (η * M_q * (N : ℝ))) →
      (∀ v ∈ Set.Icc (-d) d, ‖g (-(Real.pi : ℂ) + (v : ℂ) * I)‖ ≤ C₂ * Real.exp (-(η * b) * (N : ℝ))) →
      (∀ v ∈ Set.Icc (-d) d, ‖g ((Real.pi : ℂ) + (v : ℂ) * I)‖ ≤ C₂ * Real.exp (-(η * b) * (N : ℝ))) →
      (talbotMidpointQuad N g - ∫ x in (-Real.pi)..Real.pi, g (x : ℂ) =
        (1 / (2 * Real.pi * I)) * (
          - (∫ x in (-Real.pi)..Real.pi,
              g ((x : ℂ) + (d : ℂ) * I) * (midpointKernel N ((x : ℂ) + (d : ℂ) * I) + (Real.pi : ℂ) * I))
          + (∫ x in (-Real.pi)..Real.pi,
              g ((x : ℂ) - (d : ℂ) * I) * (midpointKernel N ((x : ℂ) - (d : ℂ) * I) - (Real.pi : ℂ) * I))
          + I * (∫ v in (-d)..d,
              g ((Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N ((Real.pi : ℂ) + (v : ℂ) * I))
          - I * (∫ v in (-d)..d,
              g (-(Real.pi : ℂ) + (v : ℂ) * I) * midpointKernel N (-(Real.pi : ℂ) + (v : ℂ) * I)))
        + (1 / 2) * I * (
            (∫ v in (0 : ℝ)..d, g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I))
          - (∫ v in (-d)..0, g ((Real.pi : ℂ) + (v : ℂ) * I) - g (-(Real.pi : ℂ) + (v : ℂ) * I)))) →
      IntegrableOn rp (Set.Ioi 0) volume →
      IntegrableOn rn (Set.Ioi 0) volume →
      (∀ v ∈ Set.Ioi (0 : ℝ), ‖rp v‖ ≤ C_ray * Real.exp (-(η * (N : ℝ) * (b + v * Real.cos γ)))) →
      (∀ v ∈ Set.Ioi (0 : ℝ), ‖rn v‖ ≤ C_ray * Real.exp (-(η * (N : ℝ) * (b + v * Real.cos γ)))) →
      ‖talbotMidpointQuad N g - Q‖ ≤ (C_star / 2) * Real.exp (-c * (N : ℝ)) := by
    intro Q g rp rn N hN hQ hu hl hvl hvr hres hirp hirn hbrp hbrn
    have hmid := talbot_midpoint_quadrature_error_from_residue hN hd hC₂ g hu hl hvl hvr hres
    have hr1 := talbot_ray_tail_bound hN hη hcos hirp hbrp
    have hr2 := talbot_ray_tail_bound hN hη hcos hirn hbrn
    have hNge1 : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
    have hdivN : (C_ray / (η * Real.cos γ)) * Real.exp (-(η * b) * (N : ℝ)) / (N : ℝ) ≤
        (C_ray / (η * Real.cos γ)) * Real.exp (-(η * b) * (N : ℝ)) :=
      div_le_self (by positivity) hNge1
    have hsplit : talbotMidpointQuad N g - Q =
        (talbotMidpointQuad N g - ∫ x in (-Real.pi)..Real.pi, g (x : ℂ)) -
        (∫ v in Set.Ioi (0 : ℝ), rp v) - (∫ v in Set.Ioi (0 : ℝ), rn v) := by
      rw [hQ]; ring
    have htri : ‖talbotMidpointQuad N g - Q‖ ≤
        ‖talbotMidpointQuad N g - ∫ x in (-Real.pi)..Real.pi, g (x : ℂ)‖ +
        ‖∫ v in Set.Ioi (0 : ℝ), rp v‖ + ‖∫ v in Set.Ioi (0 : ℝ), rn v‖ := by
      rw [hsplit]
      have h1 := norm_sub_le ((talbotMidpointQuad N g - ∫ x in (-Real.pi)..Real.pi, g (x : ℂ)) -
        ∫ v in Set.Ioi (0 : ℝ), rp v) (∫ v in Set.Ioi (0 : ℝ), rn v)
      have h2 := norm_sub_le (talbotMidpointQuad N g - ∫ x in (-Real.pi)..Real.pi, g (x : ℂ))
        (∫ v in Set.Ioi (0 : ℝ), rp v)
      linarith
    have he1 : Real.exp (-((d - η * M_q) * (N : ℝ))) ≤ Real.exp (-c * (N : ℝ)) := by
      apply Real.exp_le_exp.mpr; have := min_le_left (d - η * M_q) (η * b); nlinarith
    have he2 : Real.exp (-(η * b) * (N : ℝ)) ≤ Real.exp (-c * (N : ℝ)) := by
      apply Real.exp_le_exp.mpr; have := min_le_right (d - η * M_q) (η * b); nlinarith
    have hcomb : ((4 * Real.pi * C₂) / (1 - Real.exp (-d))) * Real.exp (-((d - η * M_q) * (N : ℝ))) +
        (4 * d * C₂ + 2 * C_ray / (η * Real.cos γ)) * Real.exp (-(η * b) * (N : ℝ)) ≤
        (C_star / 2) * Real.exp (-c * (N : ℝ)) := by
      have h1 := mul_le_mul_of_nonneg_left he1 hCh_nn
      have h2 := mul_le_mul_of_nonneg_left he2 hCv_nn
      have hCeq : C_star / 2 =
          (4 * Real.pi * C₂) / (1 - Real.exp (-d)) + (4 * d * C₂ + 2 * C_ray / (η * Real.cos γ)) := by
        dsimp [C_star]; ring
      rw [hCeq]; linarith
    have hr1' := hr1.trans hdivN
    have hr2' := hr2.trans hdivN
    have hsum_eq :
        ((4 * Real.pi * C₂) / (1 - Real.exp (-d))) * Real.exp (-((d - η * M_q) * (N : ℝ))) +
        4 * d * C₂ * Real.exp (-(η * b) * (N : ℝ)) +
        (C_ray / (η * Real.cos γ)) * Real.exp (-(η * b) * (N : ℝ)) +
        (C_ray / (η * Real.cos γ)) * Real.exp (-(η * b) * (N : ℝ)) =
        ((4 * Real.pi * C₂) / (1 - Real.exp (-d))) * Real.exp (-((d - η * M_q) * (N : ℝ))) +
        (4 * d * C₂ + 2 * C_ray / (η * Real.cos γ)) * Real.exp (-(η * b) * (N : ℝ)) := by ring
    linarith
  have hmain : ∀ N : ℕ, 1 ≤ N →
      ‖talbotMidpointQuad N (gF N) - P‖ + ‖talbotMidpointQuad N (gG N) - dP‖ ≤
        C_star * Real.exp (-c * (N : ℝ)) := by
    intro N hN
    obtain ⟨hFu, hFl, hFvl, hFvr, hFres⟩ := hF_edge N hN
    obtain ⟨hGu, hGl, hGvl, hGvr, hGres⟩ := hG_edge N hN
    obtain ⟨hi1, hi2, hi3, hi4, hb1, hb2, hb3, hb4⟩ := hRay N hN
    have hF := hsingle P (gF N) (rF_pos N) (rF_neg N) N hN (hBromF N hN)
      hFu hFl hFvl hFvr hFres hi1 hi2 hb1 hb2
    have hG := hsingle dP (gG N) (rG_pos N) (rG_neg N) N hN (hBromG N hN)
      hGu hGl hGvl hGvr hGres hi3 hi4 hb3 hb4
    linarith
  refine ⟨hc_pos, hmain, fun w N hN => ?_⟩
  rw [norm_mul, mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg w)
  have hF_nn : 0 ≤ ‖talbotMidpointQuad N (gF N) - P‖ := norm_nonneg _
  linarith [hmain N hN]

/-- Mittag-Leffler series identity for `talbotQ` on the entire disk `{u : ℂ | ‖(κ : ℂ) * u‖ < π}`
(including the removable singularity at `u = 0`):
`q(u) = (σ + μ/κ) + i ν u - (2 μ / κ) ∑_{n=0}^∞ (κ u)² / ((n+1)² π² - (κ u)²)`. -/
lemma talbotQ_cot_series {σ μ κ ν : ℝ} (hκ : 0 < κ) {u : ℂ} (hu : ‖(κ : ℂ) * u‖ < Real.pi) :
    let w : ℂ := (κ : ℂ) * u
    Summable (fun n : ℕ => w ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2)) ∧
    talbotQ σ μ κ ν u =
      ((σ + μ / κ : ℝ) : ℂ) + Complex.I * (ν : ℂ) * u -
      ((2 * μ / κ : ℝ) : ℂ) *
        ∑' n : ℕ, w ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2) := by
  intro w
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have hpi_ne : (Real.pi : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hpi_pos.ne'
  have hκ_ne : (κ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hκ.ne'
  have hdom : ∀ n : ℕ,
      ‖w ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2)‖ ≤
      (‖w‖ ^ 2 / (Real.pi ^ 2 - ‖w‖ ^ 2)) * (1 / ((n + 1 : ℕ) : ℝ) ^ 2) := by
    intro n
    have hn1 : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos n
    have hn1_sq : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) ^ 2 := by nlinarith
    have hden_lb : ((n + 1 : ℕ) : ℝ) ^ 2 * (Real.pi ^ 2 - ‖w‖ ^ 2) ≤
        ‖((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2)‖ := by
      have h1 := norm_sub_norm_le ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2) (w ^ 2)
      rw [norm_pow, norm_mul, Complex.norm_natCast, Complex.norm_real,
        Real.norm_of_nonneg hpi_pos.le, norm_pow, mul_pow] at h1
      nlinarith [sq_nonneg ‖w‖, sq_lt_sq' (by linarith [norm_nonneg w]) hu]
    have hpos_rhs : 0 < ((n + 1 : ℕ) : ℝ) ^ 2 * (Real.pi ^ 2 - ‖w‖ ^ 2) := by
      have hpi2 : ‖w‖ ^ 2 < Real.pi ^ 2 := by nlinarith [norm_nonneg w]
      positivity
    rw [norm_div, norm_pow]
    calc
      ‖w‖ ^ 2 / ‖((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2)‖
        ≤ ‖w‖ ^ 2 / (((n + 1 : ℕ) : ℝ) ^ 2 * (Real.pi ^ 2 - ‖w‖ ^ 2)) :=
          div_le_div_of_nonneg_left (sq_nonneg _) hpos_rhs hden_lb
      _ = (‖w‖ ^ 2 / (Real.pi ^ 2 - ‖w‖ ^ 2)) * (1 / ((n + 1 : ℕ) : ℝ) ^ 2) := by
          have h1 : Real.pi ^ 2 - ‖w‖ ^ 2 ≠ 0 := by nlinarith [norm_nonneg w]
          have h2 : ((n + 1 : ℕ) : ℝ) ^ 2 ≠ 0 := by positivity
          field_simp [h1, h2]
  have hzeta_sum : Summable (fun n : ℕ => (1 : ℝ) / ((n + 1 : ℕ) : ℝ) ^ 2) := by
    have h0 : Summable (fun n : ℕ => (1 : ℝ) / (n : ℝ) ^ 2) := hasSum_zeta_two.summable
    exact (summable_nat_add_iff 1).mpr h0 |>.congr fun n => by push_cast; rfl
  have hsum : Summable (fun n : ℕ => w ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2)) :=
    Summable.of_norm_bounded (hzeta_sum.mul_left _) hdom
  refine ⟨hsum, ?_⟩
  by_cases hu0 : u = 0
  · subst hu0
    have hw0 : w = 0 := by simp [w]
    simp [talbotQ, hw0]
  · simp only [talbotQ, if_neg hu0]
    let z : ℂ := w / (Real.pi : ℂ)
    have hz_norm : ‖z‖ < 1 := by
      dsimp [z]; rw [norm_div, Complex.norm_real, Real.norm_of_nonneg hpi_pos.le]
      exact (div_lt_one hpi_pos).mpr hu
    have hz_ne : z ≠ 0 := by
      dsimp [z]; exact div_ne_zero (mul_ne_zero hκ_ne hu0) hpi_ne
    have hz_compl : z ∈ integerComplement := by
      simp only [integerComplement, Set.mem_compl_iff, Set.mem_range, not_exists]
      intro m hm
      by_cases hm0 : m = 0
      · subst hm0; simp at hm; exact hz_ne hm.symm
      · have hm1 : (1 : ℝ) ≤ |(m : ℝ)| := by exact_mod_cast Int.one_le_abs hm0
        have hn : ‖z‖ = |(m : ℝ)| := by rw [← hm, Complex.norm_intCast]
        linarith
    have hcot := cot_series_rep' hz_compl
    have hcot_term : ∀ n : ℕ,
        (1 / (z - ((n : ℂ) + 1)) + 1 / (z + ((n : ℂ) + 1))) =
        -(2 * z / (((n + 1 : ℕ) : ℂ) ^ 2 - z ^ 2)) := by
      intro n
      have h1 := cotTerm_identity hz_compl n
      dsimp [cotTerm] at h1
      rw [h1]
      have hne1 : (z + ((n : ℂ) + 1)) * (z - ((n : ℂ) + 1)) ≠ 0 := by
        refine mul_ne_zero ?_ ?_
        · simpa using integerComplement_add_ne_zero hz_compl ((n : ℤ) + 1)
        · simpa [sub_eq_add_neg] using integerComplement_add_ne_zero hz_compl (-(n + 1 : ℤ))
      have hne2 : (((n + 1 : ℕ) : ℂ) ^ 2 - z ^ 2) ≠ 0 := by
        intro h0
        apply hne1
        have hsq : z ^ 2 = ((n + 1 : ℕ) : ℂ) ^ 2 := (sub_eq_zero.mp h0).symm
        push_cast at hsq; linear_combination hsq
      have hprod : (z + ((n : ℂ) + 1)) * (z - ((n : ℂ) + 1)) = -((((n + 1 : ℕ) : ℂ) ^ 2 - z ^ 2)) := by
        push_cast; ring
      rw [hprod]
      field_simp [hne2]
    have hπz : (Real.pi : ℂ) * z = w := mul_div_cancel₀ w hpi_ne
    have hsum_eq : ∑' n : ℕ, (1 / (z - ((n : ℂ) + 1)) + 1 / (z + ((n : ℂ) + 1))) =
        -(2 * z) * ∑' n : ℕ, (1 : ℂ) / (((n + 1 : ℕ) : ℂ) ^ 2 - z ^ 2) := by
      simp_rw [hcot_term]
      have h1 : ∀ n : ℕ, -(2 * z / (((n + 1 : ℕ) : ℂ) ^ 2 - z ^ 2)) =
          -(2 * z) * ((1 : ℂ) / (((n + 1 : ℕ) : ℂ) ^ 2 - z ^ 2)) := fun _ => by ring
      simp_rw [h1, tsum_mul_left]
    rw [hπz, hsum_eq] at hcot
    have hterm_scale : ∀ n : ℕ,
        w ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2) =
        z ^ 2 * ((1 : ℂ) / (((n + 1 : ℕ) : ℂ) ^ 2 - z ^ 2)) := by
      intro n
      have hne_w : ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2) ≠ 0 := by
        intro h0
        have hn : ‖((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2)‖ = ‖w ^ 2‖ :=
          congrArg norm (sub_eq_zero.mp h0)
        rw [norm_pow, norm_pow, norm_mul, Complex.norm_natCast, Complex.norm_real,
          Real.norm_of_nonneg hpi_pos.le, mul_pow] at hn
        have hn1 : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos n
        have hn1_sq : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) ^ 2 := by nlinarith
        have hlt2 : ‖w‖ ^ 2 < Real.pi ^ 2 := by nlinarith [norm_nonneg w]
        nlinarith [sq_nonneg Real.pi]
      have hne_z : (((n + 1 : ℕ) : ℂ) ^ 2 - z ^ 2) ≠ 0 := by
        intro h0
        apply hne_w
        dsimp [z] at h0
        have h1 : ((((n + 1 : ℕ) : ℂ) ^ 2 - (w / (Real.pi : ℂ)) ^ 2) * (Real.pi : ℂ) ^ 2) = 0 := by
          rw [h0, zero_mul]
        have h2 : ((((n + 1 : ℕ) : ℂ) ^ 2 - (w / (Real.pi : ℂ)) ^ 2) * (Real.pi : ℂ) ^ 2) =
            (((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2 := by
          field_simp [hpi_ne]
        rw [← h2]; exact h1
      dsimp [z] at hne_z ⊢
      field_simp [hpi_ne, hne_z, hne_w]
    simp_rw [hterm_scale, tsum_mul_left]
    have hwcot : w * Complex.cot w - 1 =
        -2 * (z ^ 2 * ∑' n : ℕ, (1 : ℂ) / (((n + 1 : ℕ) : ℂ) ^ 2 - z ^ 2)) := by
      have hz_mul : z * ((Real.pi : ℂ) * Complex.cot w - 1 / z) =
          z * (-(2 * z) * ∑' n : ℕ, (1 : ℂ) / (((n + 1 : ℕ) : ℂ) ^ 2 - z ^ 2)) :=
        congrArg (fun t => z * t) hcot
      have hlhs : z * ((Real.pi : ℂ) * Complex.cot w - 1 / z) = w * Complex.cot w - 1 := by
        rw [mul_sub, mul_one_div_cancel hz_ne, ← mul_assoc, mul_comm z (Real.pi : ℂ), hπz]
      rw [hlhs] at hz_mul
      linear_combination hz_mul
    have hu_cot : u * Complex.cot w =
        (1 / (κ : ℂ)) - (2 / (κ : ℂ)) * (z ^ 2 * ∑' n : ℕ, (1 : ℂ) / (((n + 1 : ℕ) : ℂ) ^ 2 - z ^ 2)) := by
      have h1 : (κ : ℂ) * (u * Complex.cot w) =
          1 - 2 * (z ^ 2 * ∑' n : ℕ, (1 : ℂ) / (((n + 1 : ℕ) : ℂ) ^ 2 - z ^ 2)) := by
        dsimp [w] at hwcot; linear_combination hwcot
      apply mul_left_cancel₀ hκ_ne
      rw [h1]; field_simp [hκ_ne]
    rw [mul_assoc (μ : ℂ)]
    change (σ : ℂ) + (μ : ℂ) * (u * Complex.cot w) + I * (ν : ℂ) * u = _
    rw [hu_cot]
    push_cast; field_simp [hκ_ne]; ring

/-- Continuity of `talbotQ σ μ κ ν` on the disk `{u : ℂ | ‖(κ : ℂ) * u‖ < π}` (including at `u = 0`). -/
lemma continuousOn_talbotQ {σ μ κ ν : ℝ} (hκ : 0 < κ) :
    ContinuousOn (talbotQ σ μ κ ν) {u : ℂ | ‖(κ : ℂ) * u‖ < Real.pi} := by
  intro u₀ hu₀
  have hu₀' : ‖(κ : ℂ) * u₀‖ < Real.pi := hu₀
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  -- Pick `r ∈ (‖κ u₀‖, π)` so the open disk `‖κ u‖ < r` is a neighborhood of `u₀` with uniform M-test
  let r : ℝ := (‖(κ : ℂ) * u₀‖ + Real.pi) / 2
  have hr_gt : ‖(κ : ℂ) * u₀‖ < r := by dsimp [r]; linarith
  have hr_lt : r < Real.pi := by dsimp [r]; linarith
  let S : Set ℂ := {u : ℂ | ‖(κ : ℂ) * u‖ < r}
  have hS_open : IsOpen S := isOpen_lt (continuous_const.mul continuous_id).norm continuous_const
  have hu0_S : u₀ ∈ S := hr_gt
  have hS_sub : S ⊆ {u : ℂ | ‖(κ : ℂ) * u‖ < Real.pi} := fun u hu => lt_trans hu hr_lt
  have hzeta_sum : Summable (fun n : ℕ => (r ^ 2 / (Real.pi ^ 2 - r ^ 2)) * (1 / ((n + 1 : ℕ) : ℝ) ^ 2)) := by
    have h0 : Summable (fun n : ℕ => (1 : ℝ) / (n : ℝ) ^ 2) := hasSum_zeta_two.summable
    exact ((summable_nat_add_iff 1).mpr h0 |>.congr fun n => by push_cast; rfl).mul_left _
  have hterm_cont : ∀ n : ℕ, ContinuousOn
      (fun u : ℂ => ((κ : ℂ) * u) ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - ((κ : ℂ) * u) ^ 2)) S := by
    intro n
    refine ContinuousOn.div (by fun_prop) (by fun_prop) fun u hu h0 => ?_
    have hn := congrArg norm (sub_eq_zero.mp h0)
    rw [norm_pow, norm_pow, norm_mul, Complex.norm_natCast, Complex.norm_real,
      Real.norm_of_nonneg hpi_pos.le, mul_pow] at hn
    have hn1_sq : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) ^ 2 := by
      have : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos n
      nlinarith
    have hlt : ‖(κ : ℂ) * u‖ < Real.pi := lt_trans hu hr_lt
    have hlt2 : ‖(κ : ℂ) * u‖ ^ 2 < Real.pi ^ 2 := by nlinarith [norm_nonneg ((κ : ℂ) * u)]
    nlinarith [sq_nonneg Real.pi]
  have hterm_bound : ∀ n : ℕ, ∀ u ∈ S,
      ‖((κ : ℂ) * u) ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - ((κ : ℂ) * u) ^ 2)‖ ≤
      (r ^ 2 / (Real.pi ^ 2 - r ^ 2)) * (1 / ((n + 1 : ℕ) : ℝ) ^ 2) := by
    intro n u hu
    have hu' : ‖(κ : ℂ) * u‖ < r := hu
    have hr_nn : 0 ≤ r := le_trans (norm_nonneg _) hr_gt.le
    have hpi2 : r ^ 2 < Real.pi ^ 2 := by nlinarith
    have hwu2 : ‖(κ : ℂ) * u‖ ^ 2 ≤ r ^ 2 := by nlinarith [norm_nonneg ((κ : ℂ) * u)]
    have hn1_sq : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) ^ 2 := by
      have : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos n
      nlinarith
    have hden_lb : ((n + 1 : ℕ) : ℝ) ^ 2 * (Real.pi ^ 2 - r ^ 2) ≤
        ‖((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - ((κ : ℂ) * u) ^ 2)‖ := by
      have h1 := norm_sub_norm_le ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2) (((κ : ℂ) * u) ^ 2)
      rw [norm_pow, norm_mul, Complex.norm_natCast, Complex.norm_real,
        Real.norm_of_nonneg hpi_pos.le, norm_pow, mul_pow] at h1
      nlinarith
    rw [norm_div, norm_pow]
    calc
      ‖(κ : ℂ) * u‖ ^ 2 / ‖((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - ((κ : ℂ) * u) ^ 2)‖
        ≤ r ^ 2 / (((n + 1 : ℕ) : ℝ) ^ 2 * (Real.pi ^ 2 - r ^ 2)) :=
          div_le_div₀ (sq_nonneg r) hwu2 (by positivity) hden_lb
      _ = (r ^ 2 / (Real.pi ^ 2 - r ^ 2)) * (1 / ((n + 1 : ℕ) : ℝ) ^ 2) := by
          have h1 : Real.pi ^ 2 - r ^ 2 ≠ 0 := by linarith
          have h2 : ((n + 1 : ℕ) : ℝ) ^ 2 ≠ 0 := by positivity
          field_simp [h1, h2]
  have htsum_cont : ContinuousOn
      (fun u : ℂ => ∑' n : ℕ, ((κ : ℂ) * u) ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - ((κ : ℂ) * u) ^ 2)) S :=
    continuousOn_tsum hterm_cont hzeta_sum hterm_bound
  have hfull_cont : ContinuousOn (fun u : ℂ =>
      ((σ + μ / κ : ℝ) : ℂ) + Complex.I * (ν : ℂ) * u -
      ((2 * μ / κ : ℝ) : ℂ) *
        ∑' n : ℕ, ((κ : ℂ) * u) ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - ((κ : ℂ) * u) ^ 2)) S :=
    (continuousOn_const.add (by fun_prop)).sub (continuousOn_const.mul htsum_cont)
  have hcongr : ContinuousOn (talbotQ σ μ κ ν) S :=
    hfull_cont.congr fun u hu => (talbotQ_cot_series hκ (hS_sub hu)).2
  exact (hcongr.continuousAt (hS_open.mem_nhds hu0_S)).continuousWithinAt

/-- **Proposition 3 (`prop:talbot`, Part 3c — Stiffness-independent 2D rectangle existence for
every `0 ≤ α < π/2`)**:
For every sector half-angle `0 ≤ α < π/2`, choosing `σ = 0, μ = 1, κ = 3/4, ν = tan α + 1` gives
explicit `d > 0, b > 0, η > 0, M_q` such that on the ENTIRE 2D complex rectangle `talbotRect d`:
1. `talbotQ` is pole-free (`‖(κ : ℂ) * u‖ < π`) and continuous on `talbotRect d`,
2. `q(0) = 4/3 > 0`,
3. `talbotQ σ μ κ ν u ∉ spectralSector α` for every `u ∈ talbotRect d`,
4. `(talbotQ σ μ κ ν (±π + i v)).re ≤ -b` for every `|v| ≤ d`,
5. `(talbotQ σ μ κ ν u).re ≤ M_q` for all `u ∈ talbotRect d`, with `η * M_q < d` and `0 < η * b` —
   independently of stiffness ratio or state dimension. -/
theorem talbot_contour_exists_for_any_sector {α : ℝ} (hα0 : 0 ≤ α) (hα : α < Real.pi / 2) :
    let σ : ℝ := 0
    let μ : ℝ := 1
    let κ : ℝ := 3 / 4
    let ν : ℝ := Real.tan α + 1
    ∃ d b η M_q : ℝ,
      0 < d ∧ 0 < b ∧ 0 < η ∧
      (talbotQ σ μ κ ν 0).re > 0 ∧
      (∀ u ∈ talbotRect d, ‖(κ : ℂ) * u‖ < Real.pi) ∧
      (∀ u ∈ talbotRect d, talbotQ σ μ κ ν u ∉ spectralSector α) ∧
      (∀ v : ℝ, |v| ≤ d →
        (talbotQ σ μ κ ν ((Real.pi : ℂ) + (v : ℂ) * I)).re ≤ -b ∧
        (talbotQ σ μ κ ν (-(Real.pi : ℂ) + (v : ℂ) * I)).re ≤ -b) ∧
      (∀ u ∈ talbotRect d, (talbotQ σ μ κ ν u).re ≤ M_q) ∧
      η * M_q < d ∧ 0 < η * b := by
  intro σ μ κ ν
  have hκ_pos : 0 < κ := by unfold κ; norm_num
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have htan_nn : 0 ≤ Real.tan α := Real.tan_nonneg_of_nonneg_of_le_pi_div_two hα0 hα.le
  -- Step 1: On the real arc `[-π, π]`, verify `q(u)` avoids the closed sector `spectralSector α`.
  have hreal_margin : ∀ x ∈ Set.Icc (-Real.pi) Real.pi,
      0 < max (talbotQ σ μ κ ν (x : ℂ)).re
        (|(talbotQ σ μ κ ν (x : ℂ)).im| - Real.tan α * (-(talbotQ σ μ κ ν (x : ℂ)).re)) := by
    intro x hx
    by_cases hx0 : x = 0
    · subst hx0
      have hq0 : (talbotQ σ μ κ ν 0).re = 4 / 3 := by
        simp [talbotQ, σ, μ, κ]
      have hpos0 : 0 < (talbotQ σ μ κ ν ((0 : ℝ) : ℂ)).re := by
        simp [hq0]
      exact lt_of_lt_of_le hpos0 (le_max_left _ _)
    · have hx_ne : (x : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hx0
      have hre : (talbotQ σ μ κ ν (x : ℂ)).re = x * (Real.cos (κ * x) / Real.sin (κ * x)) := by
        simp only [talbotQ, if_neg hx_ne, σ, μ, Complex.ofReal_zero, Complex.ofReal_one,
          zero_add, one_mul, Complex.cot, ← Complex.ofReal_mul, ← Complex.ofReal_cos,
          ← Complex.ofReal_sin, ← Complex.ofReal_div]
        simp only [Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re, Complex.I_im,
          Complex.ofReal_im, mul_zero, zero_mul, sub_zero, add_zero]
      have him : (talbotQ σ μ κ ν (x : ℂ)).im = ν * x := by
        simp only [talbotQ, if_neg hx_ne, σ, μ, Complex.ofReal_zero, Complex.ofReal_one,
          zero_add, one_mul, Complex.cot, ← Complex.ofReal_mul, ← Complex.ofReal_cos,
          ← Complex.ofReal_sin, ← Complex.ofReal_div]
        simp only [Complex.add_im, Complex.ofReal_im, Complex.mul_im, Complex.I_re, Complex.I_im,
          Complex.ofReal_re, mul_zero, zero_mul, zero_add, one_mul, Complex.mul_re, sub_zero]
      by_cases hre_pos : 0 < (talbotQ σ μ κ ν (x : ℂ)).re
      · exact lt_of_lt_of_le hre_pos (le_max_left _ _)
      · push Not at hre_pos
        refine lt_of_lt_of_le ?_ (le_max_right _ _)
        rw [hre, him]
        let y : ℝ := |x|
        have hy_pos : 0 < y := abs_pos.mpr hx0
        have hy_le : y ≤ Real.pi := abs_le.mpr hx
        have hre_even : x * (Real.cos (κ * x) / Real.sin (κ * x)) =
            y * (Real.cos (κ * y) / Real.sin (κ * y)) := by
          rcases lt_or_gt_of_ne hx0 with hlt | hgt
          · have hy_eq : y = -x := abs_of_neg hlt
            rw [hy_eq, mul_neg, Real.cos_neg, Real.sin_neg]; ring
          · rw [show y = x from abs_of_pos hgt]
        have him_abs : |ν * x| = ν * y := by
          rw [abs_mul, abs_of_pos (by unfold ν; linarith)]
        rw [hre_even, him_abs]
        have hκy_pos : 0 < κ * y := mul_pos hκ_pos hy_pos
        have hκy_le : κ * y ≤ 3 * Real.pi / 4 := by unfold κ; nlinarith
        have hsin_pos : 0 < Real.sin (κ * y) :=
          Real.sin_pos_of_pos_of_lt_pi hκy_pos (lt_of_le_of_lt hκy_le (by linarith))
        have hneg_cos_le_sin : -Real.cos (κ * y) ≤ Real.sin (κ * y) := by
          have hshift : 0 ≤ Real.sin (κ * y + Real.pi / 4) :=
            Real.sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith)
          rw [Real.sin_add, Real.cos_pi_div_four, Real.sin_pi_div_four] at hshift
          have hsq : (0 : ℝ) < Real.sqrt 2 / 2 := by positivity
          nlinarith
        have hneg_re_le_y : -(y * (Real.cos (κ * y) / Real.sin (κ * y))) ≤ y := by
          have hdiv : -Real.cos (κ * y) / Real.sin (κ * y) ≤ 1 :=
            (div_le_one hsin_pos).mpr hneg_cos_le_sin
          have heq : -(y * (Real.cos (κ * y) / Real.sin (κ * y))) =
              y * (-Real.cos (κ * y) / Real.sin (κ * y)) := by ring
          rw [heq]; nlinarith
        unfold ν; nlinarith
  -- Step 2: Uniform continuity on the compact rectangle `talbotRect d₀` with `d₀ = 1`
  -- Since `κ * √(π² + 1²) < (3/4) * 3.31 < π`, `talbotRect 1` lies strictly inside `‖κ u‖ < π`!
  have hd0_disk : ∀ u ∈ talbotRect 1, ‖(κ : ℂ) * u‖ < Real.pi := by
    intro u hu
    rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg hκ_pos.le]
    have hnorm_sq : ‖u‖ ^ 2 ≤ Real.pi ^ 2 + 1 := by
      rw [Complex.sq_norm, Complex.normSq_apply]
      have h1 : u.re ^ 2 ≤ Real.pi ^ 2 := by nlinarith [abs_le.mp hu.1]
      have h2 : u.im ^ 2 ≤ 1 := by nlinarith [abs_le.mp hu.2]
      linarith
    have hpi_gt : (3 : ℝ) < Real.pi := Real.pi_gt_three
    have hsq : (κ * ‖u‖) ^ 2 < Real.pi ^ 2 := by
      unfold κ; nlinarith [hnorm_sq, sq_nonneg ‖u‖]
    nlinarith [norm_nonneg u, mul_nonneg hκ_pos.le (norm_nonneg u)]
  -- Define continuous margin function `φ(u) = max (Re q(u)) (|Im q(u)| - tan α (-Re q(u)))`
  let φ : ℂ → ℝ := fun u =>
    max (talbotQ σ μ κ ν u).re (|(talbotQ σ μ κ ν u).im| - Real.tan α * (-(talbotQ σ μ κ ν u).re))
  have hrect_compact : ∀ d : ℝ, IsCompact (talbotRect d) := by
    intro d
    have heq : talbotRect d = Complex.equivRealProdCLM ⁻¹' (Set.Icc (-Real.pi) Real.pi ×ˢ Set.Icc (-d) d) := by
      ext u
      simp only [talbotRect, Set.mem_setOf_eq, Set.mem_preimage, Set.mem_prod, Set.mem_Icc,
        Complex.equivRealProdCLM_apply, abs_le]
    rw [heq]
    exact Complex.equivRealProdCLM.toHomeomorph.isCompact_preimage.mpr
      (isCompact_Icc.prod isCompact_Icc)
  have hq_cont_1 : ContinuousOn (talbotQ σ μ κ ν) (talbotRect 1) :=
    (continuousOn_talbotQ hκ_pos).mono hd0_disk
  have hφ_cont_1 : ContinuousOn φ (talbotRect 1) := by
    have hre_c : ContinuousOn (fun u => (talbotQ σ μ κ ν u).re) (talbotRect 1) :=
      Complex.continuous_re.comp_continuousOn hq_cont_1
    have him_c : ContinuousOn (fun u => |(talbotQ σ μ κ ν u).im|) (talbotRect 1) :=
      (continuous_abs.comp Complex.continuous_im).comp_continuousOn hq_cont_1
    exact hre_c.sup (him_c.sub (continuousOn_const.mul hre_c.neg))
  -- Minimum of `φ` on `[-π, π]` is strictly positive!
  have hseg_compact : IsCompact ((fun x : ℝ => (x : ℂ)) '' Set.Icc (-Real.pi) Real.pi) :=
    isCompact_Icc.image Complex.continuous_ofReal
  have hseg_sub : ((fun x : ℝ => (x : ℂ)) '' Set.Icc (-Real.pi) Real.pi) ⊆ talbotRect 1 := by
    rintro _ ⟨x, hx, rfl⟩
    exact ⟨abs_le.mpr hx, by simp⟩
  have hseg_ne : (((fun x : ℝ => (x : ℂ)) '' Set.Icc (-Real.pi) Real.pi)).Nonempty :=
    ⟨0, 0, ⟨by linarith, by linarith⟩, by simp⟩
  obtain ⟨u_min, hu_min_mem, hu_min⟩ :=
    hseg_compact.exists_isMinOn hseg_ne (hφ_cont_1.mono hseg_sub)
  obtain ⟨x_min, hx_min, rfl⟩ := hu_min_mem
  have hm_pos : 0 < φ (x_min : ℂ) := hreal_margin x_min hx_min
  -- Uniform continuity of `φ` on compact `talbotRect 1` yields `δ₁ > 0`
  have hφ_uc : UniformContinuousOn φ (talbotRect 1) :=
    (hrect_compact 1).uniformContinuousOn_of_continuous hφ_cont_1
  rw [Metric.uniformContinuousOn_iff] at hφ_uc
  obtain ⟨δ₁, hδ₁_pos, hδ₁⟩ := hφ_uc (φ (x_min : ℂ) / 2) (by linarith)
  -- Continuity of `(talbotQ ... u).re` at `±π` yields `δ₂ > 0` where `Re q(±π + i v) ≤ -π/2`
  have hre_pi : (talbotQ σ μ κ ν (Real.pi : ℂ)).re = -Real.pi := by
    have hne : (Real.pi : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hpi_pos.ne'
    simp only [talbotQ, if_neg hne, σ, μ, Complex.ofReal_zero, Complex.ofReal_one,
      zero_add, one_mul, Complex.cot, ← Complex.ofReal_mul, ← Complex.ofReal_cos,
      ← Complex.ofReal_sin, ← Complex.ofReal_div]
    simp only [Complex.add_re, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
      Complex.I_re, Complex.I_im, mul_zero, zero_mul, sub_zero, add_zero]
    have harg : κ * Real.pi = Real.pi - Real.pi / 4 := by unfold κ; ring
    rw [harg, Real.cos_pi_sub, Real.sin_pi_sub, Real.cos_pi_div_four, Real.sin_pi_div_four]
    have hsq : Real.sqrt 2 / 2 ≠ 0 := by positivity
    field_simp [hsq]
  have hre_neg_pi : (talbotQ σ μ κ ν (-(Real.pi : ℂ))).re = -Real.pi := by
    have hne : ((-Real.pi : ℝ) : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (neg_ne_zero.mpr hpi_pos.ne')
    rw [show -(Real.pi : ℂ) = ((-Real.pi : ℝ) : ℂ) by push_cast; rfl]
    simp only [talbotQ, if_neg hne, σ, μ, Complex.ofReal_zero, Complex.ofReal_one,
      zero_add, one_mul, Complex.cot, ← Complex.ofReal_mul, ← Complex.ofReal_cos,
      ← Complex.ofReal_sin, ← Complex.ofReal_div]
    simp only [Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re, Complex.I_im,
      Complex.ofReal_im, mul_zero, zero_mul, sub_zero, add_zero]
    rw [mul_neg, Real.cos_neg, Real.sin_neg]
    have harg : κ * Real.pi = Real.pi - Real.pi / 4 := by unfold κ; ring
    rw [harg, Real.cos_pi_sub, Real.sin_pi_sub, Real.cos_pi_div_four, Real.sin_pi_div_four]
    have hsq : Real.sqrt 2 / 2 ≠ 0 := by positivity
    field_simp [hsq]
  have hre_uc : UniformContinuousOn (fun u => (talbotQ σ μ κ ν u).re) (talbotRect 1) :=
    (hrect_compact 1).uniformContinuousOn_of_continuous (Complex.continuous_re.comp_continuousOn hq_cont_1)
  rw [Metric.uniformContinuousOn_iff] at hre_uc
  obtain ⟨δ₂, hδ₂_pos, hδ₂⟩ := hre_uc (Real.pi / 2) (by linarith)
  -- Pick `d = min (1 / 2) (min (δ₁ / 2) (δ₂ / 2))`, `b = π / 2`
  let d : ℝ := min (1 / 2) (min (δ₁ / 2) (δ₂ / 2))
  have hd_pos : 0 < d := lt_min (by norm_num) (lt_min (by linarith) (by linarith))
  have hd_le1 : d ≤ 1 := le_trans (min_le_left _ _) (by norm_num)
  have hd_lt_δ1 : d < δ₁ := lt_of_le_of_lt (le_trans (min_le_right _ _) (min_le_left _ _)) (by linarith)
  have hd_lt_δ2 : d < δ₂ := lt_of_le_of_lt (le_trans (min_le_right _ _) (min_le_right _ _)) (by linarith)
  have hrect_sub : talbotRect d ⊆ talbotRect 1 := fun u hu => ⟨hu.1, le_trans hu.2 hd_le1⟩
  -- Maximum `M_q` of `(talbotQ ... u).re` on compact `talbotRect d`
  have hrect_ne : (talbotRect d).Nonempty := ⟨0, by simp [talbotRect, hpi_pos.le, hd_pos.le]⟩
  obtain ⟨u_max, _, hu_max⟩ := (hrect_compact d).exists_isMaxOn hrect_ne
    ((Complex.continuous_re.comp_continuousOn hq_cont_1).mono hrect_sub)
  let M_q : ℝ := max ((talbotQ σ μ κ ν u_max).re) 1
  let b : ℝ := Real.pi / 2
  let η : ℝ := d / (2 * M_q)
  have hMq_pos : 0 < M_q := lt_of_lt_of_le zero_lt_one (le_max_right _ _)
  have hη_pos : 0 < η := div_pos hd_pos (by linarith)
  refine ⟨d, b, η, M_q, hd_pos, by dsimp [b]; linarith, hη_pos, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [talbotQ, σ, μ, κ]
  · exact fun u hu => hd0_disk u (hrect_sub hu)
  · intro u hu hsec
    have hre_in : (u.re : ℂ) ∈ talbotRect 1 := ⟨by simpa using hu.1, by simp⟩
    have hdist : dist u (u.re : ℂ) < δ₁ := by
      rw [Complex.dist_eq]
      have hsub : u - (u.re : ℂ) = (u.im : ℂ) * I := by
        apply Complex.ext <;> simp
      rw [hsub, norm_mul, Complex.norm_real, Real.norm_eq_abs, Complex.norm_I, mul_one]
      exact lt_of_le_of_lt hu.2 hd_lt_δ1
    have hclose := hδ₁ u (hrect_sub hu) (u.re : ℂ) hre_in hdist
    rw [Real.dist_eq] at hclose
    have hmin_le : φ (x_min : ℂ) ≤ φ (u.re : ℂ) :=
      hu_min ⟨u.re, abs_le.mp hu.1, rfl⟩
    have hφ_pos : 0 < φ u := by linarith [(abs_lt.mp hclose).1]
    have hφ_le0 : φ u ≤ 0 := max_le hsec.1 (sub_nonpos.mpr hsec.2)
    linarith
  · intro v hv
    have hpi_in : (Real.pi : ℂ) ∈ talbotRect 1 := ⟨by simp [abs_of_pos hpi_pos], by simp⟩
    have hnpi_in : (-(Real.pi : ℂ)) ∈ talbotRect 1 := ⟨by simp [abs_of_pos hpi_pos], by simp⟩
    have hp_in : ((Real.pi : ℂ) + (v : ℂ) * I) ∈ talbotRect 1 :=
      ⟨by simp [abs_of_pos hpi_pos], by simpa using le_trans hv hd_le1⟩
    have hn_in : (-(Real.pi : ℂ) + (v : ℂ) * I) ∈ talbotRect 1 :=
      ⟨by simp [abs_of_pos hpi_pos], by simpa using le_trans hv hd_le1⟩
    have hdist_p : dist ((Real.pi : ℂ) + (v : ℂ) * I) (Real.pi : ℂ) < δ₂ := by
      rw [Complex.dist_eq, add_sub_cancel_left, norm_mul, Complex.norm_real,
        Real.norm_eq_abs, Complex.norm_I, mul_one]
      exact lt_of_le_of_lt hv hd_lt_δ2
    have hdist_n : dist (-(Real.pi : ℂ) + (v : ℂ) * I) (-(Real.pi : ℂ)) < δ₂ := by
      rw [Complex.dist_eq, add_sub_cancel_left, norm_mul, Complex.norm_real,
        Real.norm_eq_abs, Complex.norm_I, mul_one]
      exact lt_of_le_of_lt hv hd_lt_δ2
    have hcp := hδ₂ _ hp_in _ hpi_in hdist_p
    have hcn := hδ₂ _ hn_in _ hnpi_in hdist_n
    rw [Real.dist_eq, hre_pi] at hcp
    rw [Real.dist_eq, hre_neg_pi] at hcn
    exact ⟨by dsimp [b]; linarith [(abs_lt.mp hcp).2], by dsimp [b]; linarith [(abs_lt.mp hcn).2]⟩
  · intro u hu
    exact le_trans (hu_max hu) (le_max_left _ _)
  · dsimp [η]
    have hne : M_q ≠ 0 := hMq_pos.ne'
    have hcalc : d / (2 * M_q) * M_q = d / 2 := by field_simp [hne]
    linarith
  · exact mul_pos hη_pos (by dsimp [b]; linarith)

/-- Exact real-part identity for `u * cot(κ u)` at real `x` and imaginary `y`:
`Re((x + i y) cot(κ x + i κ y)) = (x sin(2 κ x) + y sinh(2 κ y)) / (cosh(2 κ y) - cos(2 κ x))`. -/
private lemma re_mul_cot_eq {κ x y : ℝ} (hden : 0 < Real.cosh (2 * κ * y) - Real.cos (2 * κ * x)) :
    (((x : ℂ) + (y : ℂ) * I) * Complex.cot ((κ : ℂ) * ((x : ℂ) + (y : ℂ) * I))).re =
      (x * Real.sin (2 * κ * x) + y * Real.sinh (2 * κ * y)) /
        (Real.cosh (2 * κ * y) - Real.cos (2 * κ * x)) := by
  let X : ℝ := κ * x
  let Y : ℝ := κ * y
  have hdenXY : 0 < Real.cosh (2 * Y) - Real.cos (2 * X) := by
    dsimp [X, Y]; convert hden using 2 <;> ring
  have hcot : Complex.cot ((X : ℂ) + (Y : ℂ) * I) =
      (((Real.sin (2 * X) / (Real.cosh (2 * Y) - Real.cos (2 * X)) : ℝ) : ℂ) -
       ((Real.sinh (2 * Y) / (Real.cosh (2 * Y) - Real.cos (2 * X)) : ℝ) : ℂ) * I) := by
    rw [Complex.cot_eq_exp_ratio]
    have hexp : Complex.exp (2 * I * ((X : ℂ) + (Y : ℂ) * I)) =
        ((Real.exp (-(2 * Y)) * Real.cos (2 * X) : ℝ) : ℂ) +
        ((Real.exp (-(2 * Y)) * Real.sin (2 * X) : ℝ) : ℂ) * I := by
      have harg : 2 * I * ((X : ℂ) + (Y : ℂ) * I) = ((-(2 * Y) : ℝ) : ℂ) + ((2 * X : ℝ) : ℂ) * I := by
        push_cast; ring_nf; rw [Complex.I_sq]; ring
      rw [harg, Complex.exp_add, ← Complex.ofReal_exp, Complex.exp_mul_I,
        ← Complex.ofReal_cos, ← Complex.ofReal_sin]
      push_cast; ring
    have he_pos : 0 < Real.exp (-(2 * Y)) := Real.exp_pos _
    have hden_eq : (1 - Real.exp (-(2 * Y)) * Real.cos (2 * X)) ^ 2 +
        (Real.exp (-(2 * Y)) * Real.sin (2 * X)) ^ 2 =
        2 * Real.exp (-(2 * Y)) * (Real.cosh (2 * Y) - Real.cos (2 * X)) := by
      rw [Real.cosh_eq]
      have hsc : Real.cos (2 * X) ^ 2 + Real.sin (2 * X) ^ 2 = 1 := Real.cos_sq_add_sin_sq _
      have hexp_inv : Real.exp (-(2 * Y)) * Real.exp (2 * Y) = 1 := by
        rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
      have hexp_sq : Real.exp (-(2 * Y)) ^ 2 = Real.exp (-(2 * Y)) * Real.exp (-(2 * Y)) := sq _
      nlinarith [hsc, hexp_inv, hexp_sq]
    have h1me_ne : 1 - Complex.exp (2 * I * ((X : ℂ) + (Y : ℂ) * I)) ≠ 0 := by
      intro h0
      have hre0 := congrArg Complex.re h0
      have him0 := congrArg Complex.im h0
      rw [hexp] at hre0 him0
      simp only [Complex.sub_re, Complex.one_re, Complex.add_re, Complex.ofReal_re, Complex.mul_re,
        Complex.I_re, Complex.I_im, Complex.ofReal_im, mul_zero, sub_zero,
        Complex.zero_re, Complex.sub_im, Complex.one_im, Complex.add_im, Complex.mul_im,
        mul_one, zero_sub, Complex.zero_im] at hre0 him0
      have hpos : 0 < 2 * Real.exp (-(2 * Y)) * (Real.cosh (2 * Y) - Real.cos (2 * X)) :=
        mul_pos (mul_pos two_pos he_pos) hdenXY
      rw [← hden_eq] at hpos
      nlinarith
    have hden_c : ((Real.cosh (2 * Y) - Real.cos (2 * X) : ℝ) : ℂ) ≠ 0 :=
      Complex.ofReal_ne_zero.mpr hdenXY.ne'
    have hrhs : (((Real.sin (2 * X) / (Real.cosh (2 * Y) - Real.cos (2 * X)) : ℝ) : ℂ) -
         ((Real.sinh (2 * Y) / (Real.cosh (2 * Y) - Real.cos (2 * X)) : ℝ) : ℂ) * I) =
        (((Real.sin (2 * X) : ℝ) : ℂ) - ((Real.sinh (2 * Y) : ℝ) : ℂ) * I) /
          ((Real.cosh (2 * Y) - Real.cos (2 * X) : ℝ) : ℂ) := by
      push_cast; ring
    rw [hrhs, div_eq_div_iff (mul_ne_zero Complex.I_ne_zero h1me_ne) hden_c, hexp]
    have hsc : Real.cos (2 * X) ^ 2 + Real.sin (2 * X) ^ 2 = 1 := Real.cos_sq_add_sin_sq _
    have hexp_inv : Real.exp (-(2 * Y)) * Real.exp (2 * Y) = 1 := by
      rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
    apply Complex.ext
    · simp only [Complex.add_re, Complex.sub_re, Complex.mul_re, Complex.ofReal_re,
        Complex.ofReal_im, Complex.I_re, Complex.I_im, Complex.one_re, Complex.one_im,
        Complex.add_im, Complex.sub_im, Complex.mul_im,
        mul_zero, zero_mul, sub_zero, add_zero, mul_one, zero_sub]
      rw [Real.sinh_eq, Real.cosh_eq]
      linear_combination
        Real.cos (2 * X) * hexp_inv - Real.exp (-(2 * Y)) * hsc
    · simp only [Complex.add_im, Complex.sub_im, Complex.mul_im, Complex.ofReal_re,
        Complex.ofReal_im, Complex.I_re, Complex.I_im, Complex.one_re, Complex.one_im,
        Complex.add_re, Complex.sub_re, Complex.mul_re,
        mul_zero, zero_mul, sub_zero, add_zero, mul_one, zero_sub]
      rw [Real.sinh_eq, Real.cosh_eq]
      linear_combination
        Real.sin (2 * X) * hexp_inv
  have harg : (κ : ℂ) * ((x : ℂ) + (y : ℂ) * I) = (X : ℂ) + (Y : ℂ) * I := by
    dsimp [X, Y]; push_cast; ring
  rw [harg, hcot]
  simp only [Complex.mul_re, Complex.add_re, Complex.sub_re, Complex.ofReal_re, Complex.ofReal_im,
    Complex.I_re, Complex.I_im, Complex.add_im, Complex.sub_im, Complex.mul_im,
    mul_zero, zero_mul, sub_zero]
  dsimp [X, Y]; ring

private lemma zeta_two_shift :
    Summable (fun n : ℕ => (1 : ℝ) / ((n + 1 : ℕ) : ℝ) ^ 2) ∧
    ∑' n : ℕ, (1 : ℝ) / ((n + 1 : ℕ) : ℝ) ^ 2 = Real.pi ^ 2 / 6 := by
  have h0 : Summable (fun n : ℕ => (1 : ℝ) / (n : ℝ) ^ 2) := hasSum_zeta_two.summable
  have h1 : Summable (fun n : ℕ => (1 : ℝ) / ((n + 1 : ℕ) : ℝ) ^ 2) :=
    ((summable_nat_add_iff 1).mpr h0).congr fun n => by push_cast; rfl
  refine ⟨h1, ?_⟩
  have hval := hasSum_zeta_two.tsum_eq
  rw [h0.tsum_eq_zero_add] at hval
  simpa [Nat.cast_add, Nat.cast_one] using hval

private lemma weideman_fterm_parts {κ x y : ℝ} {n : ℕ}
    (hX2 : (κ * x) ^ 2 < (((n + 1 : ℕ) : ℝ) * Real.pi) ^ 2) :
    let u : ℂ := (x : ℂ) + (y : ℂ) * I
    let w : ℂ := (κ : ℂ) * u
    let X : ℝ := κ * x
    let Y : ℝ := κ * y
    let a : ℝ := ((n + 1 : ℕ) : ℝ) * Real.pi
    let D : ℝ := (a ^ 2 - X ^ 2 + Y ^ 2) ^ 2 + 4 * X ^ 2 * Y ^ 2
    0 < D ∧
    (w ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2)).re =
      ((X ^ 2 - Y ^ 2) * (a ^ 2 - X ^ 2 + Y ^ 2) - 4 * X ^ 2 * Y ^ 2) / D ∧
    (w ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2)).im =
      (2 * a ^ 2 * X * Y) / D := by
  intro u w X Y a D
  have hD_pos : 0 < D := by
    dsimp [D]
    have h1 : 0 < a ^ 2 - X ^ 2 + Y ^ 2 := by linarith [sq_nonneg Y]
    positivity
  have hw_eq : w = (X : ℂ) + (Y : ℂ) * I := by
    dsimp [w, u, X, Y]; push_cast; ring
  have hw2 : w ^ 2 = ((X ^ 2 - Y ^ 2 : ℝ) : ℂ) + ((2 * X * Y : ℝ) : ℂ) * I := by
    rw [hw_eq]; apply Complex.ext <;> (simp [sq]; try ring)
  have hden_c : ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2) =
      ((a ^ 2 - X ^ 2 + Y ^ 2 : ℝ) : ℂ) + ((-(2 * X * Y) : ℝ) : ℂ) * I := by
    rw [hw2]; dsimp [a]
    apply Complex.ext <;> (simp [sq]; try ring)
  have hnormsq : Complex.normSq ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2) = D := by
    rw [hden_c, Complex.normSq_apply]; dsimp [D]; simp; ring
  refine ⟨hD_pos, ?_, ?_⟩
  · rw [Complex.div_re, hnormsq, hden_c, hw2]
    simp only [Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re, Complex.I_im,
      Complex.ofReal_im, Complex.add_im, Complex.mul_im, mul_zero, zero_mul, sub_zero, add_zero]
    ring
  · rw [Complex.div_im, hnormsq, hden_c, hw2]
    simp only [Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re, Complex.I_im,
      Complex.ofReal_im, Complex.add_im, Complex.mul_im, mul_zero, zero_mul, sub_zero, add_zero]
    ring

private lemma weideman_re_lower_gen {σ μ κ ν d q0_lo A_hi lb : ℝ} {u : ℂ}
    (hκ_pos : 0 < κ) (hμ_pos : 0 < μ) (hν_pos : 0 < ν)
    (hu : u ∈ talbotRect d)
    (hr_lt : κ ^ 2 * (Real.pi ^ 2 + d ^ 2) < Real.pi ^ 2)
    (hA_lt : μ * κ / (3 * (1 - κ ^ 2 * (Real.pi ^ 2 + d ^ 2) / Real.pi ^ 2)) < A_hi)
    (hq0_lo : q0_lo < σ + μ / κ)
    (hlb : lb < q0_lo - ν * d - A_hi * d ^ 2) :
    ‖(κ : ℂ) * u‖ < Real.pi ∧
    lb - A_hi * u.re ^ 2 < (talbotQ σ μ κ ν u).re := by
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have ⟨hzeta_sum, hzeta_val⟩ := zeta_two_shift
  set x : ℝ := u.re
  set y : ℝ := u.im
  have hx_le : |x| ≤ Real.pi := hu.1
  have hy_le : |y| ≤ d := hu.2
  have hx2_le : x ^ 2 ≤ Real.pi ^ 2 := by nlinarith [abs_le.mp hx_le]
  have hy2_le : y ^ 2 ≤ d ^ 2 := by nlinarith [abs_le.mp hy_le]
  let w : ℂ := (κ : ℂ) * u
  let r_sq : ℝ := κ ^ 2 * (Real.pi ^ 2 + d ^ 2)
  have hr_lt_pi2 : r_sq < Real.pi ^ 2 := hr_lt
  have hden_pos : 0 < 1 - r_sq / Real.pi ^ 2 := by
    have : r_sq / Real.pi ^ 2 < 1 := (div_lt_one (by positivity)).mpr hr_lt_pi2
    linarith
  have hw_sq : ‖w‖ ^ 2 ≤ r_sq := by
    dsimp only [w, r_sq]
    rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg hκ_pos.le, mul_pow,
      Complex.sq_norm, Complex.normSq_apply]
    nlinarith
  have hw_lt_pi : ‖w‖ < Real.pi := by nlinarith [norm_nonneg w, hw_sq, hr_lt_pi2]
  obtain ⟨hsum_w, hq_ser⟩ := talbotQ_cot_series (σ := σ) (μ := μ) (κ := κ) (ν := ν) hκ_pos hw_lt_pi
  let q₀ : ℝ := σ + μ / κ
  let A_star : ℝ := μ * κ / (3 * (1 - r_sq / Real.pi ^ 2))
  let fterm : ℕ → ℂ := fun n => w ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2)
  have hq_re_eq : (talbotQ σ μ κ ν u).re = q₀ - ν * y - (2 * μ / κ) * ∑' n : ℕ, (fterm n).re := by
    rw [hq_ser]
    have h1 := Complex.re_tsum hsum_w
    simp only [Complex.sub_re, Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re,
      Complex.I_im, Complex.ofReal_im, Complex.mul_im, mul_zero, zero_mul, sub_zero, zero_sub,
      one_mul]
    rw [h1]; dsimp only [q₀, fterm, w, y]; ring
  have hsum_re : Summable (fun n : ℕ => (fterm n).re) :=
    (Complex.reCLM.hasSum hsum_w.hasSum).summable
  refine ⟨hw_lt_pi, ?_⟩
  have hpt : ∀ n : ℕ, (fterm n).re ≤
      (‖w‖ ^ 2 / (Real.pi ^ 2 * (1 - r_sq / Real.pi ^ 2))) * (1 / ((n + 1 : ℕ) : ℝ) ^ 2) := by
    intro n
    have h1 : (fterm n).re ≤ ‖fterm n‖ := Complex.re_le_norm _
    have hn1_sq : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) ^ 2 := by
      have h : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos n
      nlinarith
    have hden_lb : ((n + 1 : ℕ) : ℝ) ^ 2 * (Real.pi ^ 2 - r_sq) ≤
        ‖((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2)‖ := by
      have hb := norm_sub_norm_le ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2) (w ^ 2)
      rw [norm_pow, norm_mul, Complex.norm_natCast, Complex.norm_real,
        Real.norm_of_nonneg hpi_pos.le, norm_pow, mul_pow] at hb
      nlinarith
    have hpos_r : 0 < Real.pi ^ 2 - r_sq := by linarith
    have h2 : ‖fterm n‖ ≤ ‖w‖ ^ 2 / (((n + 1 : ℕ) : ℝ) ^ 2 * (Real.pi ^ 2 - r_sq)) := by
      dsimp only [fterm]; rw [norm_div, norm_pow]
      exact div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) hden_lb
    have heq : ‖w‖ ^ 2 / (((n + 1 : ℕ) : ℝ) ^ 2 * (Real.pi ^ 2 - r_sq)) =
        (‖w‖ ^ 2 / (Real.pi ^ 2 * (1 - r_sq / Real.pi ^ 2))) * (1 / ((n + 1 : ℕ) : ℝ) ^ 2) := by
      have h1m : (1 : ℝ) - r_sq / Real.pi ^ 2 ≠ 0 := hden_pos.ne'
      have hn0 : ((n + 1 : ℕ) : ℝ) ≠ 0 := by positivity
      field_simp [hpi_pos.ne', hpos_r.ne', h1m, hn0]
    linarith
  have htsum_le : ∑' n : ℕ, (fterm n).re ≤
      (‖w‖ ^ 2 / (Real.pi ^ 2 * (1 - r_sq / Real.pi ^ 2))) * (Real.pi ^ 2 / 6) := by
    rw [← hzeta_val, ← tsum_mul_left]
    exact hsum_re.tsum_le_tsum hpt (hzeta_sum.mul_left _)
  have hcoef : (2 * μ / κ) * ((‖w‖ ^ 2 / (Real.pi ^ 2 * (1 - r_sq / Real.pi ^ 2))) * (Real.pi ^ 2 / 6)) =
      A_star * (x ^ 2 + y ^ 2) := by
    have hw2_eq : ‖w‖ ^ 2 = κ ^ 2 * (x ^ 2 + y ^ 2) := by
      dsimp only [w]; rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg hκ_pos.le, mul_pow,
        Complex.sq_norm, Complex.normSq_apply]
      ring
    rw [hw2_eq]; dsimp only [A_star]
    field_simp [hpi_pos.ne', hκ_pos.ne', hden_pos.ne']
    ring
  have hterm_le : (2 * μ / κ) * ∑' n : ℕ, (fterm n).re ≤ A_star * (x ^ 2 + d ^ 2) := by
    have h1 := mul_le_mul_of_nonneg_left htsum_le (by positivity : (0 : ℝ) ≤ 2 * μ / κ)
    have hA_nn : 0 ≤ A_star := by dsimp only [A_star]; positivity
    rw [hcoef] at h1
    nlinarith [hy2_le]
  rw [hq_re_eq]
  have hy_ub : y ≤ d := (abs_le.mp hy_le).2
  have hAd : A_star * (x ^ 2 + d ^ 2) ≤ A_hi * x ^ 2 + A_hi * d ^ 2 := by
    have h1 := mul_le_mul_of_nonneg_right hA_lt.le (by positivity : 0 ≤ x ^ 2 + d ^ 2)
    linarith
  have hνy : ν * y ≤ ν * d := mul_le_mul_of_nonneg_left hy_ub hν_pos.le
  change lb - A_hi * x ^ 2 < q₀ - ν * y - (2 * μ / κ) * ∑' n : ℕ, (fterm n).re
  linarith [hq0_lo, hlb, hterm_le, hAd, hνy]

private lemma weideman_re_upper_gen {σ μ κ ν d q0_hi ub : ℝ} {u : ℂ}
    (hκ_pos : 0 < κ) (hμ_pos : 0 < μ) (hν_pos : 0 < ν)
    (hu : u ∈ talbotRect d) (hw_lt_pi : ‖(κ : ℂ) * u‖ < Real.pi)
    (hq0_hi : σ + μ / κ < q0_hi)
    (hκ3 : κ ^ 2 * (Real.pi ^ 2 + 3 * d ^ 2) < Real.pi ^ 2)
    (hub : q0_hi + ν * d + μ * κ * d ^ 2 / 3 < ub) :
    (talbotQ σ μ κ ν u).re < ub := by
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have ⟨hzeta_sum, hzeta_val⟩ := zeta_two_shift
  set x : ℝ := u.re
  set y : ℝ := u.im
  have hu_eq : u = (x : ℂ) + (y : ℂ) * I := by apply Complex.ext <;> simp [x, y]
  have hx2_le : x ^ 2 ≤ Real.pi ^ 2 := by nlinarith [abs_le.mp hu.1]
  have hy2_le : y ^ 2 ≤ d ^ 2 := by nlinarith [abs_le.mp hu.2]
  obtain ⟨hsum_w, hq_ser⟩ := talbotQ_cot_series (σ := σ) (μ := μ) (κ := κ) (ν := ν) hκ_pos hw_lt_pi
  let w : ℂ := (κ : ℂ) * u
  let q₀ : ℝ := σ + μ / κ
  let fterm : ℕ → ℂ := fun n => w ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2)
  have hq_re_eq : (talbotQ σ μ κ ν u).re = q₀ - ν * y - (2 * μ / κ) * ∑' n : ℕ, (fterm n).re := by
    rw [hq_ser]
    have h1 := Complex.re_tsum hsum_w
    simp only [Complex.sub_re, Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re,
      Complex.I_im, Complex.ofReal_im, Complex.mul_im, mul_zero, zero_mul, sub_zero, zero_sub,
      one_mul]
    rw [h1]; dsimp only [q₀, fterm, w, y]; ring
  have hsum_re : Summable (fun n : ℕ => (fterm n).re) :=
    (Complex.reCLM.hasSum hsum_w.hasSum).summable
  let X : ℝ := κ * x
  let Y : ℝ := κ * y
  have hpt : ∀ n : ℕ, -(Y ^ 2 / Real.pi ^ 2) * (1 / ((n + 1 : ℕ) : ℝ) ^ 2) ≤ (fterm n).re := by
    intro n
    have hn1 : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos n
    have hn1_sq : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) ^ 2 := by nlinarith
    have hX2_3Y2 : X ^ 2 + 3 * Y ^ 2 < (((n + 1 : ℕ) : ℝ) * Real.pi) ^ 2 := by
      rw [mul_pow]
      have hXY : X ^ 2 + 3 * Y ^ 2 ≤ κ ^ 2 * (Real.pi ^ 2 + 3 * d ^ 2) := by
        dsimp only [X, Y]; nlinarith [hx2_le, hy2_le, sq_nonneg κ]
      nlinarith [hκ3, sq_nonneg Real.pi, hn1_sq]
    have hX2_lt : X ^ 2 < (((n + 1 : ℕ) : ℝ) * Real.pi) ^ 2 := by linarith [sq_nonneg Y]
    obtain ⟨hD_pos, hre_n, _⟩ := weideman_fterm_parts (y := y) hX2_lt
    have hfw : fterm n = ((κ : ℂ) * ((x : ℂ) + (y : ℂ) * I)) ^ 2 /
        ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - ((κ : ℂ) * ((x : ℂ) + (y : ℂ) * I)) ^ 2) := by
      dsimp only [fterm, w]; rw [← hu_eq]
    have hre_n' : (fterm n).re =
        ((X ^ 2 - Y ^ 2) * ((((n + 1 : ℕ) : ℝ) * Real.pi) ^ 2 - X ^ 2 + Y ^ 2) - 4 * X ^ 2 * Y ^ 2) /
          (((((n + 1 : ℕ) : ℝ) * Real.pi) ^ 2 - X ^ 2 + Y ^ 2) ^ 2 + 4 * X ^ 2 * Y ^ 2) := by
      rw [hfw]; exact hre_n
    set a : ℝ := ((n + 1 : ℕ) : ℝ) * Real.pi
    set D : ℝ := (a ^ 2 - X ^ 2 + Y ^ 2) ^ 2 + 4 * X ^ 2 * Y ^ 2
    have ha2_pos : 0 < a ^ 2 := by positivity
    have h1 : -(Y ^ 2 / (a ^ 2 + Y ^ 2)) ≤ (fterm n).re := by
      rw [hre_n', neg_le_iff_add_nonneg, div_add_div _ _ hD_pos.ne' (by positivity)]
      apply div_nonneg _ (by positivity)
      have hid : ((X ^ 2 - Y ^ 2) * (a ^ 2 - X ^ 2 + Y ^ 2) - 4 * X ^ 2 * Y ^ 2) * (a ^ 2 + Y ^ 2) +
          D * Y ^ 2 = X ^ 2 * a ^ 2 * (a ^ 2 - X ^ 2 - 3 * Y ^ 2) := by
        dsimp only [D]; ring
      rw [hid]
      have hpos_fac : 0 < a ^ 2 - X ^ 2 - 3 * Y ^ 2 := by linarith
      positivity
    have h2 : -(Y ^ 2 / a ^ 2) ≤ -(Y ^ 2 / (a ^ 2 + Y ^ 2)) := by
      rw [neg_le_neg_iff]
      exact div_le_div_of_nonneg_left (sq_nonneg Y) ha2_pos (by linarith [sq_nonneg Y])
    have heq : -(Y ^ 2 / Real.pi ^ 2) * (1 / ((n + 1 : ℕ) : ℝ) ^ 2) = -(Y ^ 2 / a ^ 2) := by
      dsimp only [a]; field_simp [hpi_pos.ne', (show ((n + 1 : ℕ) : ℝ) ≠ 0 by positivity)]
    linarith
  have htsum_ge : -(Y ^ 2 / Real.pi ^ 2) * (Real.pi ^ 2 / 6) ≤ ∑' n : ℕ, (fterm n).re := by
    rw [← hzeta_val, ← tsum_mul_left]
    exact (hzeta_sum.mul_left _).tsum_le_tsum hpt hsum_re
  have hcoef : (2 * μ / κ) * (-(Y ^ 2 / Real.pi ^ 2) * (Real.pi ^ 2 / 6)) = -(μ * κ * y ^ 2 / 3) := by
    dsimp only [Y]; field_simp [hpi_pos.ne', hκ_pos.ne']; ring
  have hterm_ge : -(μ * κ * d ^ 2 / 3) ≤ (2 * μ / κ) * ∑' n : ℕ, (fterm n).re := by
    have h1 := mul_le_mul_of_nonneg_left htsum_ge (by positivity : (0 : ℝ) ≤ 2 * μ / κ)
    rw [hcoef] at h1
    have h2 : μ * κ * y ^ 2 / 3 ≤ μ * κ * d ^ 2 / 3 := by
      have := mul_le_mul_of_nonneg_left hy2_le (by positivity : 0 ≤ μ * κ / 3)
      linarith
    linarith
  rw [hq_re_eq]
  have hνy : -(ν * d) ≤ ν * y := by
    have := mul_le_mul_of_nonneg_left (abs_le.mp hu.2).1 hν_pos.le
    linarith
  linarith [hq0_hi, hub, hterm_ge, hνy]

private lemma weideman_im_term_bound {κ d : ℝ} {u : ℂ} (n : ℕ)
    (hκ_pos : 0 < κ) (hκ2_lt1 : κ ^ 2 < 1) (hd_pos : 0 < d) (hu : u ∈ talbotRect d) :
    let w : ℂ := (κ : ℂ) * u
    let C_tail : ℝ := 2 * κ ^ 2 * |u.re| * d / (Real.pi ^ 2 * (1 - κ ^ 2 / 4) ^ 2)
    |(w ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2)).im| ≤
      if n = 0 then 2 * κ ^ 2 * |u.re| * d / (Real.pi ^ 2 * (1 - κ ^ 2) ^ 2)
      else C_tail * (1 / ((n + 1 : ℕ) : ℝ) ^ 2) := by
  intro w C_tail
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  set x : ℝ := u.re
  set y : ℝ := u.im
  have hu_eq : u = (x : ℂ) + (y : ℂ) * I := by apply Complex.ext <;> simp [x, y]
  have hx2_le : x ^ 2 ≤ Real.pi ^ 2 := by nlinarith [abs_le.mp hu.1]
  have hy_le : |y| ≤ d := hu.2
  let X : ℝ := κ * x
  let Y : ℝ := κ * y
  have hn1 : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos n
  have hn1_sq : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) ^ 2 := by nlinarith
  have hX2_lt : X ^ 2 < (((n + 1 : ℕ) : ℝ) * Real.pi) ^ 2 := by
    dsimp only [X]; rw [mul_pow, mul_pow]
    have h1 : κ ^ 2 * x ^ 2 ≤ κ ^ 2 * Real.pi ^ 2 := mul_le_mul_of_nonneg_left hx2_le (sq_nonneg κ)
    have h2 : κ ^ 2 * Real.pi ^ 2 < Real.pi ^ 2 := by nlinarith [sq_pos_of_pos hpi_pos]
    have h3 : Real.pi ^ 2 ≤ ((n + 1 : ℕ) : ℝ) ^ 2 * Real.pi ^ 2 :=
      le_mul_of_one_le_left (sq_nonneg Real.pi) hn1_sq
    linarith
  obtain ⟨hD_pos, _, him_n⟩ := weideman_fterm_parts (y := y) hX2_lt
  have hfw : w ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2) =
      ((κ : ℂ) * ((x : ℂ) + (y : ℂ) * I)) ^ 2 /
        ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - ((κ : ℂ) * ((x : ℂ) + (y : ℂ) * I)) ^ 2) := by
    dsimp only [w]; rw [← hu_eq]
  rw [hfw, him_n]
  set a : ℝ := ((n + 1 : ℕ) : ℝ) * Real.pi
  set D : ℝ := (a ^ 2 - X ^ 2 + Y ^ 2) ^ 2 + 4 * X ^ 2 * Y ^ 2
  have hsub_pos : 0 < ((n + 1 : ℕ) : ℝ) ^ 2 - κ ^ 2 := by linarith
  have hD_lb : (Real.pi ^ 2 * (((n + 1 : ℕ) : ℝ) ^ 2 - κ ^ 2)) ^ 2 ≤ D := by
    have h1 : Real.pi ^ 2 * (((n + 1 : ℕ) : ℝ) ^ 2 - κ ^ 2) ≤ a ^ 2 - X ^ 2 + Y ^ 2 := by
      dsimp only [a, X]; rw [mul_pow, mul_pow]
      have hkx := mul_le_mul_of_nonneg_left hx2_le (sq_nonneg κ)
      nlinarith [sq_nonneg Y]
    have hsq := pow_le_pow_left₀ (by positivity) h1 2
    dsimp only [D]; linarith [sq_nonneg (2 * X * Y)]
  rw [abs_div, abs_of_pos hD_pos]
  have hnum_le : |2 * a ^ 2 * X * Y| ≤ 2 * a ^ 2 * (κ * |x|) * (κ * d) := by
    have h1 : |2 * a ^ 2 * X * Y| = 2 * a ^ 2 * |X| * |Y| := by
      rw [abs_mul, abs_mul, abs_of_nonneg (by positivity : 0 ≤ 2 * a ^ 2)]
    rw [h1]; dsimp only [X, Y]
    rw [abs_mul, abs_mul, abs_of_pos hκ_pos]
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hy_le hκ_pos.le) (by positivity)
  have hstep : |2 * a ^ 2 * X * Y| / D ≤
      2 * a ^ 2 * (κ * |x|) * (κ * d) / (Real.pi ^ 2 * (((n + 1 : ℕ) : ℝ) ^ 2 - κ ^ 2)) ^ 2 :=
    div_le_div₀ (by positivity) hnum_le (by positivity) hD_lb
  by_cases hn0 : n = 0
  · subst hn0
    simp only [↓reduceIte, zero_add, Nat.cast_one, one_pow] at hstep ⊢
    have h1m : (1 : ℝ) - κ ^ 2 ≠ 0 := by linarith
    have ha0 : a = Real.pi := by dsimp only [a]; simp
    have heq : 2 * a ^ 2 * (κ * |x|) * (κ * d) / (Real.pi ^ 2 * (1 - κ ^ 2)) ^ 2 =
        2 * κ ^ 2 * |x| * d / (Real.pi ^ 2 * (1 - κ ^ 2) ^ 2) := by
      rw [ha0]; field_simp [hpi_pos.ne', h1m]
    exact hstep.trans_eq heq
  · simp only [if_neg hn0]
    have hn2 : (2 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 2 ≤ n + 1)
    have hn2_sq : (4 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) ^ 2 := by nlinarith
    have hsub_ge : ((n + 1 : ℕ) : ℝ) ^ 2 * (1 - κ ^ 2 / 4) ≤ ((n + 1 : ℕ) : ℝ) ^ 2 - κ ^ 2 := by
      have := mul_le_mul_of_nonneg_right hn2_sq (sq_nonneg κ); linarith
    have h1m4 : 0 < 1 - κ ^ 2 / 4 := by linarith
    have hsq_ge : (Real.pi ^ 2 * (((n + 1 : ℕ) : ℝ) ^ 2 * (1 - κ ^ 2 / 4))) ^ 2 ≤
        (Real.pi ^ 2 * (((n + 1 : ℕ) : ℝ) ^ 2 - κ ^ 2)) ^ 2 :=
      pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_left hsub_ge (sq_nonneg Real.pi)) 2
    have hstep2 : 2 * a ^ 2 * (κ * |x|) * (κ * d) /
        (Real.pi ^ 2 * (((n + 1 : ℕ) : ℝ) ^ 2 - κ ^ 2)) ^ 2 ≤
        2 * a ^ 2 * (κ * |x|) * (κ * d) /
        (Real.pi ^ 2 * (((n + 1 : ℕ) : ℝ) ^ 2 * (1 - κ ^ 2 / 4))) ^ 2 :=
      div_le_div_of_nonneg_left (by positivity) (by positivity) hsq_ge
    have heq : 2 * a ^ 2 * (κ * |x|) * (κ * d) /
        (Real.pi ^ 2 * (((n + 1 : ℕ) : ℝ) ^ 2 * (1 - κ ^ 2 / 4))) ^ 2 =
        C_tail * (1 / ((n + 1 : ℕ) : ℝ) ^ 2) := by
      dsimp only [a, C_tail, x]
      field_simp [hpi_pos.ne', (show ((n + 1 : ℕ) : ℝ) ≠ 0 by positivity), h1m4.ne']
    exact (hstep.trans hstep2).trans_eq heq

private lemma weideman_im_bound_gen {σ μ κ ν d c_im : ℝ} {u : ℂ}
    (hκ_pos : 0 < κ) (hκ2_lt1 : κ ^ 2 < 1) (hμ_pos : 0 < μ) (hν_pos : 0 < ν) (hd_pos : 0 < d)
    (hu : u ∈ talbotRect d) (hx0 : u.re ≠ 0) (hw_lt_pi : ‖(κ : ℂ) * u‖ < Real.pi)
    (hcoeff : 4 * μ * κ * d / Real.pi ^ 2 *
      (1 / (1 - κ ^ 2) ^ 2 + (Real.pi ^ 2 / 6 - 1) / (1 - κ ^ 2 / 4) ^ 2) < ν - c_im) :
    c_im * |u.re| < |(talbotQ σ μ κ ν u).im| := by
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have ⟨hzeta_sum, hzeta_val⟩ := zeta_two_shift
  set x : ℝ := u.re
  obtain ⟨hsum_w, hq_ser⟩ := talbotQ_cot_series (σ := σ) (μ := μ) (κ := κ) (ν := ν) hκ_pos hw_lt_pi
  let w : ℂ := (κ : ℂ) * u
  let fterm : ℕ → ℂ := fun n => w ^ 2 / ((((n + 1 : ℕ) : ℂ) * (Real.pi : ℂ)) ^ 2 - w ^ 2)
  have hq_im_eq : (talbotQ σ μ κ ν u).im = ν * x - (2 * μ / κ) * ∑' n : ℕ, (fterm n).im := by
    rw [hq_ser]
    have h1 := Complex.im_tsum hsum_w
    simp only [Complex.sub_im, Complex.add_im, Complex.ofReal_im, Complex.mul_im, Complex.I_re,
      Complex.I_im, Complex.ofReal_re, mul_zero, zero_mul, sub_zero, add_zero, one_mul,
      Complex.mul_re]
    rw [h1]; dsimp only [fterm, w, x]; ring
  let C_tail : ℝ := 2 * κ ^ 2 * |x| * d / (Real.pi ^ 2 * (1 - κ ^ 2 / 4) ^ 2)
  let f_dom : ℕ → ℝ := fun n =>
    if n = 0 then 2 * κ ^ 2 * |x| * d / (Real.pi ^ 2 * (1 - κ ^ 2) ^ 2)
    else C_tail * (1 / ((n + 1 : ℕ) : ℝ) ^ 2)
  have hdom_sum : Summable f_dom := by
    refine (hzeta_sum.mul_left C_tail).congr_cofinite ?_
    rw [Filter.EventuallyEq, Filter.eventually_cofinite]
    refine (Set.finite_singleton 0).subset fun n hn => ?_
    simp only [Set.mem_setOf_eq, f_dom] at hn
    by_contra h0
    have hne0 : n ≠ 0 := by simpa using h0
    exact hn (if_neg hne0).symm
  have him_pt : ∀ n : ℕ, |(fterm n).im| ≤ f_dom n := fun n =>
    weideman_im_term_bound n hκ_pos hκ2_lt1 hd_pos hu
  have htsum_dom : ∑' n : ℕ, f_dom n =
      2 * κ ^ 2 * |x| * d / Real.pi ^ 2 *
        (1 / (1 - κ ^ 2) ^ 2 + (Real.pi ^ 2 / 6 - 1) / (1 - κ ^ 2 / 4) ^ 2) := by
    rw [hdom_sum.tsum_eq_zero_add]
    have htail : ∑' n : ℕ, f_dom (n + 1) = C_tail * (Real.pi ^ 2 / 6 - 1) := by
      have heq : (fun n : ℕ => f_dom (n + 1)) =
          fun n : ℕ => C_tail * (1 / ((n + 2 : ℕ) : ℝ) ^ 2) := by
        ext n; simp only [f_dom, Nat.succ_ne_zero, ↓reduceIte]
      rw [heq, tsum_mul_left]
      have hshift : ∑' n : ℕ, (1 : ℝ) / ((n + 2 : ℕ) : ℝ) ^ 2 = Real.pi ^ 2 / 6 - 1 := by
        have h0 := hzeta_val
        rw [hzeta_sum.tsum_eq_zero_add] at h0
        simp only [zero_add, Nat.cast_one, one_pow, div_one] at h0
        linarith
      rw [hshift]
    rw [htail]
    simp only [f_dom, ↓reduceIte, C_tail]
    have h1m : (1 : ℝ) - κ ^ 2 ≠ 0 := by linarith
    have h1m4 : (1 : ℝ) - κ ^ 2 / 4 ≠ 0 := by linarith
    field_simp [hpi_pos.ne', h1m, h1m4]
  have habs_sum : |∑' n : ℕ, (fterm n).im| ≤ ∑' n : ℕ, f_dom n := by
    have hsum_abs : Summable (fun n : ℕ => |(fterm n).im|) :=
      Summable.of_nonneg_of_le (fun _ => abs_nonneg _) him_pt hdom_sum
    have hsum_norm : Summable (fun n : ℕ => ‖(fterm n).im‖) := by
      simpa only [Real.norm_eq_abs] using hsum_abs
    have h1 : |∑' n : ℕ, (fterm n).im| ≤ ∑' n : ℕ, |(fterm n).im| := by
      simpa only [Real.norm_eq_abs] using norm_tsum_le_tsum_norm hsum_norm
    exact h1.trans (hsum_abs.tsum_le_tsum him_pt hdom_sum)
  have hcorr_lt : (2 * μ / κ) * ∑' n : ℕ, f_dom n < (ν - c_im) * |x| := by
    rw [htsum_dom]
    have hfactor : (2 * μ / κ) * (2 * κ ^ 2 * |x| * d / Real.pi ^ 2 *
        (1 / (1 - κ ^ 2) ^ 2 + (Real.pi ^ 2 / 6 - 1) / (1 - κ ^ 2 / 4) ^ 2)) =
        |x| * (4 * μ * κ * d / Real.pi ^ 2 *
          (1 / (1 - κ ^ 2) ^ 2 + (Real.pi ^ 2 / 6 - 1) / (1 - κ ^ 2 / 4) ^ 2)) := by
      field_simp [hκ_pos.ne', hpi_pos.ne']; ring
    rw [hfactor]
    have hmul := mul_lt_mul_of_pos_left hcoeff (abs_pos.mpr hx0)
    linarith
  rw [hq_im_eq]
  have htri := abs_sub_abs_le_abs_sub (ν * x) ((2 * μ / κ) * ∑' n : ℕ, (fterm n).im)
  rw [abs_mul, abs_of_pos hν_pos, abs_mul, abs_of_pos (by positivity : 0 < 2 * μ / κ)] at htri
  have h2 := mul_le_mul_of_nonneg_left habs_sum (by positivity : 0 ≤ 2 * μ / κ)
  linarith

private lemma weideman_vertical_bounds_gen {σ μ κ ν d b_re : ℝ} {v : ℝ}
    (hμ_pos : 0 < μ) (hν_pos : 0 < ν) (hκ_pos : 0 < κ) (hd_pos : 0 < d)
    (hv : |v| ≤ d)
    (h2κ_lo : 5 / 4 < 2 * κ) (h2κ_hi : 2 * κ < 3 / 2)
    (h2κd : 2 * κ * d ≤ 1 / 2)
    (hd6 : d * (6 / 10) < (31415 / 10000) * (7 / 10))
    (hσν : σ + ν * d < -b_re) :
    (talbotQ σ μ κ ν ((Real.pi : ℂ) + (v : ℂ) * I)).re < -b_re ∧
    (talbotQ σ μ κ ν (-(Real.pi : ℂ) + (v : ℂ) * I)).re < -b_re := by
  have hpi_lo : (31415 / 10000 : ℝ) < Real.pi := by linarith [Real.pi_gt_d4]
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have h2κπ_lo : 5 * Real.pi / 4 < 2 * κ * Real.pi := by nlinarith
  have h2κπ_hi : 2 * κ * Real.pi < 3 * Real.pi / 2 := by nlinarith
  have hcos_neg : Real.cos (2 * κ * Real.pi) < 0 := by
    have h1 : Real.cos (2 * κ * Real.pi) = -Real.cos (2 * κ * Real.pi - Real.pi) := by
      rw [Real.cos_sub_pi]; ring
    rw [h1]
    have hpos : 0 < Real.cos (2 * κ * Real.pi - Real.pi) :=
      Real.cos_pos_of_mem_Ioo ⟨by linarith, by linarith⟩
    linarith
  have hsin_lt : Real.sin (2 * κ * Real.pi) < -(7 / 10 : ℝ) := by
    have h1 : Real.sin (2 * κ * Real.pi) = -Real.sin (2 * κ * Real.pi - Real.pi) := by
      rw [Real.sin_sub_pi]; ring
    rw [h1]
    have hmono : Real.sin (Real.pi / 4) ≤ Real.sin (2 * κ * Real.pi - Real.pi) :=
      Real.sin_le_sin_of_le_of_le_pi_div_two (by linarith) (by linarith) (by linarith)
    rw [Real.sin_pi_div_four] at hmono
    have hsq2 : (14 / 10 : ℝ) < Real.sqrt 2 := by
      rw [Real.lt_sqrt (by norm_num)]; norm_num
    linarith
  have hcosh_ge : 1 ≤ Real.cosh (2 * κ * v) := by
    rw [Real.cosh_eq]
    have h1 := Real.add_one_le_exp (2 * κ * v)
    have h2 := Real.add_one_le_exp (-(2 * κ * v))
    linarith
  have hden_pos : 0 < Real.cosh (2 * κ * v) - Real.cos (2 * κ * Real.pi) := by linarith
  have hv_sinh_lt : v * Real.sinh (2 * κ * v) < (31415 / 10000 : ℝ) * (7 / 10 : ℝ) := by
    have habs : |2 * κ * v| ≤ (1 / 2 : ℝ) := by
      rw [abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2 * κ)]
      nlinarith [hv, h2κd, hκ_pos]
    have hsinh_le : |Real.sinh (2 * κ * v)| ≤ (6 / 10 : ℝ) := by
      rw [Real.sinh_eq, abs_le]
      have he05 : Real.exp (1 / 2 : ℝ) ≤ (17 / 10 : ℝ) := by
        have h2 : Real.exp 1 < (272 / 100 : ℝ) := by linarith [Real.exp_one_lt_d9]
        have hsq : Real.exp (1 / 2 : ℝ) ^ 2 = Real.exp 1 := by
          rw [sq, ← Real.exp_add]; norm_num
        nlinarith [Real.exp_pos (1 / 2 : ℝ)]
      have he_m05 : (1 / 2 : ℝ) ≤ Real.exp (-(1 / 2 : ℝ)) := by
        rw [Real.exp_neg]
        have hpos := Real.exp_pos (1 / 2 : ℝ)
        rw [le_inv_comm₀ (by norm_num) hpos]; linarith
      have he1_ub : Real.exp (2 * κ * v) ≤ (17 / 10 : ℝ) :=
        (Real.exp_le_exp.mpr (abs_le.mp habs).2).trans he05
      have he2_ub : Real.exp (-(2 * κ * v)) ≤ (17 / 10 : ℝ) :=
        (Real.exp_le_exp.mpr (by linarith [(abs_le.mp habs).1])).trans he05
      have he1_lb : (1 / 2 : ℝ) ≤ Real.exp (2 * κ * v) :=
        he_m05.trans (Real.exp_le_exp.mpr (abs_le.mp habs).1)
      have he2_lb : (1 / 2 : ℝ) ≤ Real.exp (-(2 * κ * v)) :=
        he_m05.trans (Real.exp_le_exp.mpr (by linarith [(abs_le.mp habs).2]))
      constructor <;> linarith
    have hmul : |v * Real.sinh (2 * κ * v)| ≤ d * (6 / 10 : ℝ) := by
      rw [abs_mul]; exact mul_le_mul hv hsinh_le (abs_nonneg _) hd_pos.le
    linarith [(abs_le.mp hmul).2]
  have hnum_neg : Real.pi * Real.sin (2 * κ * Real.pi) + v * Real.sinh (2 * κ * v) < 0 := by
    nlinarith [hpi_lo, hsin_lt, hv_sinh_lt]
  have hv_lb : -d ≤ v := (abs_le.mp hv).1
  constructor
  · have hne : (Real.pi : ℂ) + (v : ℂ) * I ≠ 0 := by
      intro h0; have := congrArg Complex.re h0; simp at this
    simp only [talbotQ, if_neg hne]
    have hre_cot := re_mul_cot_eq (κ := κ) (x := Real.pi) (y := v) hden_pos
    have hcot_neg : (((Real.pi : ℂ) + (v : ℂ) * I) *
        Complex.cot ((κ : ℂ) * ((Real.pi : ℂ) + (v : ℂ) * I))).re < 0 := by
      rw [hre_cot]; exact div_neg_of_neg_of_pos hnum_neg hden_pos
    have hre_q : ((σ : ℂ) + (μ : ℂ) * ((Real.pi : ℂ) + (v : ℂ) * I) *
        Complex.cot ((κ : ℂ) * ((Real.pi : ℂ) + (v : ℂ) * I)) +
        I * (ν : ℂ) * ((Real.pi : ℂ) + (v : ℂ) * I)).re =
        σ + μ * (((Real.pi : ℂ) + (v : ℂ) * I) *
          Complex.cot ((κ : ℂ) * ((Real.pi : ℂ) + (v : ℂ) * I))).re - ν * v := by
      rw [mul_assoc (μ : ℂ)]
      simp only [Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.ofReal_im,
        Complex.I_re, Complex.I_im, Complex.add_im, Complex.mul_im,
        mul_zero, zero_mul, sub_zero, add_zero, one_mul, zero_sub]
      ring
    rw [hre_q]; nlinarith [hμ_pos, hν_pos, hcot_neg, hv_lb, hσν]
  · have hne : -(Real.pi : ℂ) + (v : ℂ) * I ≠ 0 := by
      intro h0; have := congrArg Complex.re h0; simp at this
    simp only [talbotQ, if_neg hne]
    have hden_neg : 0 < Real.cosh (2 * κ * v) - Real.cos (2 * κ * (-Real.pi)) := by
      simpa [mul_neg, Real.cos_neg] using hden_pos
    have hre_cot := re_mul_cot_eq (κ := κ) (x := -Real.pi) (y := v) hden_neg
    have hcot_neg : ((((-Real.pi : ℝ) : ℂ) + (v : ℂ) * I) *
        Complex.cot ((κ : ℂ) * (((-Real.pi : ℝ) : ℂ) + (v : ℂ) * I))).re < 0 := by
      rw [hre_cot]
      have hnum_eq : -Real.pi * Real.sin (2 * κ * -Real.pi) + v * Real.sinh (2 * κ * v) =
          Real.pi * Real.sin (2 * κ * Real.pi) + v * Real.sinh (2 * κ * v) := by
        rw [mul_neg, Real.sin_neg]; ring
      rw [hnum_eq]
      exact div_neg_of_neg_of_pos hnum_neg hden_neg
    have hre_q : ((σ : ℂ) + (μ : ℂ) * (-(Real.pi : ℂ) + (v : ℂ) * I) *
        Complex.cot ((κ : ℂ) * (-(Real.pi : ℂ) + (v : ℂ) * I)) +
        I * (ν : ℂ) * (-(Real.pi : ℂ) + (v : ℂ) * I)).re =
        σ + μ * ((((-Real.pi : ℝ) : ℂ) + (v : ℂ) * I) *
          Complex.cot ((κ : ℂ) * (((-Real.pi : ℝ) : ℂ) + (v : ℂ) * I))).re - ν * v := by
      rw [show -(Real.pi : ℂ) = ((-Real.pi : ℝ) : ℂ) by push_cast; rfl]
      rw [mul_assoc (μ : ℂ)]
      simp only [Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.ofReal_im,
        Complex.I_re, Complex.I_im, Complex.add_im, Complex.mul_im,
        mul_zero, zero_mul, sub_zero, add_zero, one_mul, zero_sub]
      ring
    rw [hre_q]; nlinarith [hμ_pos, hν_pos, hcot_neg, hv_lb, hσν]

private lemma talbot_not_in_sector_of_bounds {lb A_hi c_im θ : ℝ} {u z : ℂ}
    (hlb : 0 < lb) (hA : 0 < A_hi) (hθ_pos : 0 < θ) (hθ_lt : θ < Real.pi / 2)
    (hx_le : |u.re| ≤ Real.pi)
    (hre_lb : lb - A_hi * u.re ^ 2 < z.re)
    (him_lb : u.re ≠ 0 → c_im * |u.re| < |z.im|)
    (htan : Real.tan θ < c_im / (A_hi * Real.pi)) :
    z ∉ spectralSector θ := by
  intro hsec
  have hre_le0 : z.re ≤ 0 := hsec.1
  have hx0 : u.re ≠ 0 := by
    intro hx0
    rw [hx0] at hre_lb
    ring_nf at hre_lb
    linarith
  have hneg_re : -z.re < A_hi * u.re ^ 2 := by linarith
  have him_gt := him_lb hx0
  have hx_pos : 0 < |u.re| := abs_pos.mpr hx0
  have htan_pos : 0 < Real.tan θ := Real.tan_pos_of_pos_of_lt_pi_div_two hθ_pos hθ_lt
  have hstep1 : Real.tan θ * (-z.re) < Real.tan θ * (A_hi * u.re ^ 2) :=
    mul_lt_mul_of_pos_left hneg_re htan_pos
  have hxsq : u.re ^ 2 ≤ Real.pi * |u.re| := by
    rw [← sq_abs, sq]
    exact mul_le_mul_of_nonneg_right hx_le (abs_nonneg _)
  have hstep2 : Real.tan θ * (A_hi * u.re ^ 2) ≤ Real.tan θ * (A_hi * Real.pi) * |u.re| := by
    have h1 : A_hi * u.re ^ 2 ≤ A_hi * (Real.pi * |u.re|) := mul_le_mul_of_nonneg_left hxsq hA.le
    have h2 := mul_le_mul_of_nonneg_left h1 htan_pos.le
    linarith
  have hmul : Real.tan θ * (A_hi * Real.pi) < c_im :=
    (lt_div_iff₀ (mul_pos hA Real.pi_pos)).mp htan
  have hstep3 : Real.tan θ * (A_hi * Real.pi) * |u.re| < c_im * |u.re| :=
    mul_lt_mul_of_pos_right hmul hx_pos
  linarith [hsec.2]

/-- **Proposition 3 (`prop:talbot`, Part 3d — Genuine 2D complex-analytic certificate for the
implemented Weideman–Talbot coefficients)**:
For `(σ, μ, κ, ν, η) = (-0.6122, 0.5017, 0.6407, 0.2645, 1)` at strip half-width `d = 0.35`,
proves via the Mittag-Leffler cotangent expansion (`talbotQ_cot_series`) and `hasSum_zeta_two`
for EVERY `u ∈ talbotRect 0.35`:
1. `‖(κ : ℂ) * u‖ < π` (pole-free on `R_{0.35}`),
2. `0.055 - 0.184 * u.re ^ 2 < (talbotQ ... u).re < 0.277 < 0.278` (`q(0) > 0.055`, `M_q < 0.277`),
3. For `u.re ≠ 0`, `0.096 * |u.re| < |(talbotQ ... u).im|`,
4. `talbotQ ... u ∉ spectralSector 0.15` (entire rectangle avoids `Σ_{0.15}`),
5. For `|v| ≤ 0.35`, `(talbotQ ... (±π + i v)).re < -0.5` (`b = 0.5`),
6. Certified geometric convergence exponent `c = min (0.35 - 0.277) 0.5 > 0.072`. -/
theorem weideman_talbot_explicit_certificate :
    let σ : ℝ := -0.6122
    let μ : ℝ := 0.5017
    let κ : ℝ := 0.6407
    let ν : ℝ := 0.2645
    let d : ℝ := 0.35
    (∀ u ∈ talbotRect d,
      ‖(κ : ℂ) * u‖ < Real.pi ∧
      0.055 - 0.184 * u.re ^ 2 < (talbotQ σ μ κ ν u).re ∧
      (talbotQ σ μ κ ν u).re < 0.277 ∧
      (u.re ≠ 0 → 0.096 * |u.re| < |(talbotQ σ μ κ ν u).im|) ∧
      talbotQ σ μ κ ν u ∉ spectralSector 0.15) ∧
    (∀ v : ℝ, |v| ≤ d →
      (talbotQ σ μ κ ν ((Real.pi : ℂ) + (v : ℂ) * I)).re < -0.5 ∧
      (talbotQ σ μ κ ν (-(Real.pi : ℂ) + (v : ℂ) * I)).re < -0.5) ∧
    0.072 < min (d - 0.277) 0.5 := by
  have hσ : (-0.6122 : ℝ) = -6122 / 10000 := by norm_num
  have hμ : (0.5017 : ℝ) = 5017 / 10000 := by norm_num
  have hκ : (0.6407 : ℝ) = 6407 / 10000 := by norm_num
  have hν : (0.2645 : ℝ) = 2645 / 10000 := by norm_num
  have hd : (0.35 : ℝ) = 35 / 100 := by norm_num
  have hc055 : (0.055 : ℝ) = 55 / 1000 := by norm_num
  have hc184 : (0.184 : ℝ) = 184 / 1000 := by norm_num
  have hc277 : (0.277 : ℝ) = 277 / 1000 := by norm_num
  have hc096 : (0.096 : ℝ) = 96 / 1000 := by norm_num
  have hc015 : (0.15 : ℝ) = 15 / 100 := by norm_num
  have hc05 : (-0.5 : ℝ) = -(1 / 2 : ℝ) := by norm_num
  dsimp only
  rw [hσ, hμ, hκ, hν, hd, hc055, hc184, hc277, hc096, hc015, hc05]
  have hpi_lo : (31415 / 10000 : ℝ) < Real.pi := by linarith [Real.pi_gt_d4]
  have hpi_hi : Real.pi < (31416 / 10000 : ℝ) := by linarith [Real.pi_lt_d4]
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have hpi2_lo : (9869 / 1000 : ℝ) < Real.pi ^ 2 := by nlinarith
  have hpi2_hi : Real.pi ^ 2 < (9870 / 1000 : ℝ) := by nlinarith
  have hr_lt : (6407 / 10000 : ℝ) ^ 2 * (Real.pi ^ 2 + (35 / 100 : ℝ) ^ 2) < Real.pi ^ 2 := by
    nlinarith [hpi2_lo]
  have hden_gt : (5843 / 10000 : ℝ) <
      1 - (6407 / 10000 : ℝ) ^ 2 * (Real.pi ^ 2 + (35 / 100 : ℝ) ^ 2) / Real.pi ^ 2 := by
    have hlt : (6407 / 10000 : ℝ) ^ 2 * (Real.pi ^ 2 + (35 / 100 : ℝ) ^ 2) / Real.pi ^ 2 <
        (4157 / 10000 : ℝ) := by
      rw [div_lt_iff₀ (by positivity)]; nlinarith [hpi2_lo]
    linarith
  have hA_lt : (5017 / 10000 : ℝ) * (6407 / 10000 : ℝ) /
      (3 * (1 - (6407 / 10000 : ℝ) ^ 2 * (Real.pi ^ 2 + (35 / 100 : ℝ) ^ 2) / Real.pi ^ 2)) <
      (184 / 1000 : ℝ) := by
    rw [div_lt_iff₀ (by linarith)]; nlinarith [hden_gt]
  have hκ3 : (6407 / 10000 : ℝ) ^ 2 * (Real.pi ^ 2 + 3 * (35 / 100 : ℝ) ^ 2) < Real.pi ^ 2 := by
    nlinarith [hpi2_lo]
  have hcoeff_im : 4 * (5017 / 10000 : ℝ) * (6407 / 10000 : ℝ) * (35 / 100 : ℝ) / Real.pi ^ 2 *
      (1 / (1 - (6407 / 10000 : ℝ) ^ 2) ^ 2 +
        (Real.pi ^ 2 / 6 - 1) / (1 - (6407 / 10000 : ℝ) ^ 2 / 4) ^ 2) <
      (2645 / 10000 : ℝ) - (96 / 1000 : ℝ) := by
    have h1 : 1 / (1 - (6407 / 10000 : ℝ) ^ 2) ^ 2 < (288 / 100 : ℝ) := by norm_num
    have h2 : (Real.pi ^ 2 / 6 - 1) / (1 - (6407 / 10000 : ℝ) ^ 2 / 4) ^ 2 < (805 / 1000 : ℝ) := by
      rw [div_lt_iff₀ (by norm_num)]; linarith [hpi2_hi]
    have h3 : 4 * (5017 / 10000 : ℝ) * (6407 / 10000 : ℝ) * (35 / 100 : ℝ) / Real.pi ^ 2 <
        (456 / 10000 : ℝ) := by
      rw [div_lt_iff₀ (by positivity)]; nlinarith [hpi2_lo]
    have hsum_nn : 0 ≤ 1 / (1 - (6407 / 10000 : ℝ) ^ 2) ^ 2 +
        (Real.pi ^ 2 / 6 - 1) / (1 - (6407 / 10000 : ℝ) ^ 2 / 4) ^ 2 := by
      have : 0 ≤ Real.pi ^ 2 / 6 - 1 := by linarith [hpi2_lo]
      positivity
    nlinarith
  have htan015 : Real.tan (15 / 100 : ℝ) < (96 / 1000 : ℝ) / ((184 / 1000 : ℝ) * Real.pi) := by
    have hsin_le : Real.sin (15 / 100 : ℝ) ≤ (15 / 100 : ℝ) := Real.sin_le (by norm_num)
    have hcos_ge : (988 / 1000 : ℝ) < Real.cos (15 / 100 : ℝ) := by
      have h := Real.one_sub_sq_div_two_le_cos (x := (15 / 100 : ℝ)); linarith
    have htan_lt : Real.tan (15 / 100 : ℝ) < (152 / 1000 : ℝ) := by
      rw [Real.tan_eq_sin_div_cos, div_lt_iff₀ (by linarith)]; nlinarith
    have hrhs_gt : (152 / 1000 : ℝ) < (96 / 1000 : ℝ) / ((184 / 1000 : ℝ) * Real.pi) := by
      rw [lt_div_iff₀ (by positivity)]; nlinarith
    linarith
  refine ⟨?_, fun v hv => weideman_vertical_bounds_gen (b_re := 1 / 2) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) hv (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num), by norm_num⟩
  intro u hu
  obtain ⟨hw_lt, hre_lb⟩ := weideman_re_lower_gen
    (σ := -6122 / 10000) (μ := 5017 / 10000) (κ := 6407 / 10000) (ν := 2645 / 10000)
    (d := 35 / 100) (q0_lo := 1708 / 10000) (A_hi := 184 / 1000) (lb := 55 / 1000)
    (by norm_num) (by norm_num) (by norm_num) hu hr_lt hA_lt (by norm_num) (by norm_num)
  have hre_ub := weideman_re_upper_gen
    (σ := -6122 / 10000) (μ := 5017 / 10000) (κ := 6407 / 10000) (ν := 2645 / 10000)
    (d := 35 / 100) (q0_hi := 1709 / 10000) (ub := 277 / 1000)
    (by norm_num) (by norm_num) (by norm_num) hu hw_lt (by norm_num) hκ3 (by norm_num)
  have him_lb := fun hx0 => weideman_im_bound_gen
    (σ := -6122 / 10000) (μ := 5017 / 10000) (κ := 6407 / 10000) (ν := 2645 / 10000)
    (d := 35 / 100) (c_im := 96 / 1000)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hu hx0 hw_lt hcoeff_im
  have hnot_sec := talbot_not_in_sector_of_bounds (by norm_num) (by norm_num) (by norm_num)
    (by linarith [Real.pi_gt_three]) hu.1 hre_lb him_lb htan015
  exact ⟨hw_lt, hre_lb, hre_ub, him_lb, hnot_sec⟩

end Part3TalbotConvergenceAndCertificate

end DRN
