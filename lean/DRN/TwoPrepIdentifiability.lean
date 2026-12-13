import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic
import DRN.MathlibExt.MetzlerSemigroup

/-!
# Constructive Two-Preparation Laplace Inversion and Global Gamma Identifiability (Theorem 7)

Complete Lean 4 formalization of Supplementary Section B.6 (`thm:inverse`) of
*Differentiable renewal networks for learning interpretable non-Markovian dynamics*:

* **Part 1 — Renewal visit-count invertibility, strict positivity, and simplex normalization**:
  * `DRN.renewal_visit_matrix_invertible`: for column-stochastic `R` and `0 < φ_i < 1`,
    `M = I - R diag(φ)` is invertible.
  * `DRN.renewal_visits_nonneg` & `DRN.renewal_occ_pos`: for any `b ∈ Δ^{V-1}`, the expected
    visit vector `a_b = (I - R diag(φ))⁻¹ b` is nonnegative, strictly positive under irreducible
    routing `R`, and the exponential-time occupation vector `p_b = diag(1 - φ) a_b` lies in the
    open simplex (`p_b > 0`, `∑_i p_b i = 1`) with `b ↦ p_b` bijective.

* **Part 2 — Single-preparation linear system, 1D nullspace, and non-identifiability converse**:
  * `DRN.single_prep_linear_system`: `w_i = φ_i / (1 - φ_i)` satisfies
    `(I - R) diag(p_b) w = b - p_b`.
  * `DRN.single_prep_nullspace`: under irreducible column-stochastic `R` (via first-principles
    Perron–Frobenius `perron_frobenius_colStochastic_irreducible` in `MetzlerSemigroup.lean`),
    the homogeneous system `(I - R) diag(p_b) u = 0` has exact 1D nullspace
    `span {diag(p_b)⁻¹ π}` (`π > 0`).
  * `DRN.single_prep_nonidentifiable_converse`: for any single preparation `b ∈ Δ^{V-1}`, there
    exist infinitely many distinct valid `φ̃ ≠ φ` (`0 < φ̃_i < 1`) producing the exact same
    occupation vector `p_b`.

* **Part 3 — Full-rank uniqueness from two distinct preparations (`thm_inverse_two_preparations`)**:
  Two distinct fresh preparations `b₁ ≠ b₂ ∈ Δ^{V-1}` yield a full-rank linear system uniquely
  identifying `w_i` and hence every local Laplace transform `φ_i(s) = w_i / (1 + w_i)` directly
  from `IsColStochastic R` and `IsIrreducibleRouting R` (with Perron–Frobenius proved internally).

* **Part 4 — Global Gamma `(m_i, k_i)` identifiability from two rates `0 < s₁ < s₂`**:
  * `DRN.gamma_aux_strictMono`, `DRN.gamma_log_ratio_strictAnti`,
    `DRN.thm_inverse_gamma_identifiability`, and end-to-end
    `DRN.thm_inverse_network_gamma_identifiability`: uniquely identifies `(m_i, k_i)` at every
    node `i : V` directly from two fresh preparations and two Laplace rates `0 < s₁ < s₂`.
-/

namespace DRN

open scoped BigOperators Matrix
open Matrix

/-! ### Section 1: Invertibility, strict positivity, and simplex normalization -/

section RenewalLaplacePrep

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- Column-stochastic `R` with `0 < φ_i < 1` makes `I - R diag(φ)` invertible (`Theorem 7`). -/
theorem renewal_visit_matrix_invertible
    {R : Matrix V V ℝ} (hR : IsColStochastic R)
    {φ : V → ℝ} (hφ_pos : ∀ i, 0 < φ i) (hφ_lt : ∀ i, φ i < 1) :
    IsUnit (1 - R * Matrix.diagonal φ).det := by
  let M : Matrix V V ℝ := 1 - R * Matrix.diagonal φ
  rw [← Matrix.isUnit_iff_isUnit_det]
  have hinj : Function.Injective M.mulVec := by
    intro v₁ v₂ h12
    have hv : M.mulVec (v₁ - v₂) = 0 := by rw [Matrix.mulVec_sub, h12, sub_self]
    apply sub_eq_zero.mp
    set v := v₁ - v₂
    by_contra hv0
    have hveq : ∀ i : V, v i = ∑ j : V, R i j * φ j * v j := by
      intro i
      have hi := congrFun hv i
      change ((1 : Matrix V V ℝ) - R * Matrix.diagonal φ).mulVec v i = 0 at hi
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, Pi.sub_apply, sub_eq_zero] at hi
      simpa [Matrix.mulVec, dotProduct, Matrix.mul_diagonal, mul_assoc] using hi
    have hle : ∑ i : V, |v i| ≤ ∑ j : V, φ j * |v j| := by
      calc
        ∑ i : V, |v i|
          = ∑ i : V, |∑ j : V, R i j * φ j * v j| :=
              Finset.sum_congr rfl fun i _ => congrArg abs (hveq i)
        _ ≤ ∑ i : V, ∑ j : V, |R i j * φ j * v j| :=
              Finset.sum_le_sum fun i _ => Finset.abs_sum_le_sum_abs _ _
        _ = ∑ i : V, ∑ j : V, R i j * (φ j * |v j|) := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
              rw [abs_mul, abs_mul, abs_of_nonneg (hR.1 i j), abs_of_pos (hφ_pos j), mul_assoc]
        _ = ∑ j : V, ∑ i : V, R i j * (φ j * |v j|) := Finset.sum_comm
        _ = ∑ j : V, (∑ i : V, R i j) * (φ j * |v j|) :=
              Finset.sum_congr rfl fun j _ => (Finset.sum_mul _ _ _).symm
        _ = ∑ j : V, φ j * |v j| :=
              Finset.sum_congr rfl fun j _ => by rw [hR.2 j, one_mul]
    have hex : ∃ j : V, v j ≠ 0 := by
      by_contra hall; push Not at hall; exact hv0 (funext hall)
    obtain ⟨j0, hj0⟩ := hex
    have hlt : ∑ j : V, φ j * |v j| < ∑ j : V, |v j| := by
      refine Finset.sum_lt_sum ?_ ⟨j0, Finset.mem_univ j0, ?_⟩
      · intro j _
        exact mul_le_of_le_one_left (abs_nonneg _) (hφ_lt j).le
      · exact mul_lt_of_lt_one_left (abs_pos.mpr hj0) (hφ_lt j0)
    linarith
  exact (Matrix.mulVec_injective_iff_isUnit (A := M)).mp hinj

/-- Monotone inverse property of `M = I - R diag(φ)`: if `M a = b` with `b ≥ 0`, then `a ≥ 0`. -/
theorem renewal_visits_nonneg
    {R : Matrix V V ℝ} (hR : IsColStochastic R)
    {φ : V → ℝ} (hφ_pos : ∀ i, 0 < φ i) (hφ_lt : ∀ i, φ i < 1)
    {a b : V → ℝ} (hb : ∀ i, 0 ≤ b i)
    (heq : (1 - R * Matrix.diagonal φ).mulVec a = b) :
    ∀ i : V, 0 ≤ a i := by
  let aNeg : V → ℝ := fun i => max (-a i) 0
  have haNeg_nn : ∀ i, 0 ≤ aNeg i := fun i => le_max_right _ _
  have hpoint : ∀ i : V, aNeg i ≤ ∑ j : V, R i j * φ j * aNeg j := by
    intro i
    by_cases hneg : a i < 0
    · have hi := congrFun heq i
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, Pi.sub_apply] at hi
      have hbi : 0 ≤ b i := hb i
      have hsum_le : ∑ j : V, R i j * φ j * (-a j) ≤ ∑ j : V, R i j * φ j * aNeg j := by
        refine Finset.sum_le_sum fun j _ => ?_
        have hcoef : 0 ≤ R i j * φ j := mul_nonneg (hR.1 i j) (hφ_pos j).le
        exact mul_le_mul_of_nonneg_left (le_max_left (-a j) 0) hcoef
      have ha_eq : aNeg i = -a i := max_eq_left (by linarith)
      have hsum_id : ((R * Matrix.diagonal φ).mulVec a) i = ∑ j : V, R i j * φ j * a j := by
        simp [Matrix.mulVec, dotProduct, Matrix.mul_diagonal, mul_assoc]
      rw [hsum_id] at hi
      have hneg_sum : -∑ j : V, R i j * φ j * a j = ∑ j : V, R i j * φ j * (-a j) := by
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun j _ => by ring
      linarith
    · push Not at hneg
      have ha0 : aNeg i = 0 := max_eq_right (by linarith)
      rw [ha0]
      exact Finset.sum_nonneg fun j _ =>
        mul_nonneg (mul_nonneg (hR.1 i j) (hφ_pos j).le) (haNeg_nn j)
  have hsum_le : ∑ i : V, aNeg i ≤ ∑ j : V, φ j * aNeg j := by
    calc
      ∑ i : V, aNeg i
        ≤ ∑ i : V, ∑ j : V, R i j * φ j * aNeg j := Finset.sum_le_sum fun i _ => hpoint i
      _ = ∑ j : V, ∑ i : V, R i j * (φ j * aNeg j) := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
      _ = ∑ j : V, (∑ i : V, R i j) * (φ j * aNeg j) :=
            Finset.sum_congr rfl fun j _ => (Finset.sum_mul _ _ _).symm
      _ = ∑ j : V, φ j * aNeg j :=
            Finset.sum_congr rfl fun j _ => by rw [hR.2 j, one_mul]
  intro i
  by_contra hlt
  push Not at hlt
  have haNeg_pos : 0 < aNeg i := lt_of_lt_of_le (by linarith : (0 : ℝ) < -a i) (le_max_left _ _)
  have hstrict : ∑ j : V, φ j * aNeg j < ∑ j : V, aNeg j := by
    refine Finset.sum_lt_sum ?_ ⟨i, Finset.mem_univ i, ?_⟩
    · intro j _; exact mul_le_of_le_one_left (haNeg_nn j) (hφ_lt j).le
    · exact mul_lt_of_lt_one_left haNeg_pos (hφ_lt i)
  linarith

/-- Strict positivity and unit total mass of the exponential-time occupation vector
`p_b = diag(1 - φ) (I - R diag(φ))⁻¹ b` for any `b ∈ Δ^{V-1}` under irreducible routing `R`
(`Theorem 7`). -/
theorem renewal_occ_pos_and_simplex
    {R : Matrix V V ℝ} (hR : IsColStochastic R) (hirr : IsIrreducibleRouting R)
    {φ : V → ℝ} (hφ_pos : ∀ i, 0 < φ i) (hφ_lt : ∀ i, φ i < 1)
    {b : V → ℝ} (hb : InSimplex b) :
    let a_b := (1 - R * Matrix.diagonal φ)⁻¹.mulVec b
    let p_b := fun i => (1 - φ i) * a_b i
    (∀ i : V, 0 < a_b i) ∧ (∀ i : V, 0 < p_b i) ∧ (∑ i : V, p_b i = 1) := by
  intro a_b p_b
  have hM : IsUnit (1 - R * Matrix.diagonal φ).det :=
    renewal_visit_matrix_invertible hR hφ_pos hφ_lt
  have hMa : (1 - R * Matrix.diagonal φ).mulVec a_b = b := by
    simp only [a_b, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hM, Matrix.one_mulVec]
  have ha_nn : ∀ i, 0 ≤ a_b i := renewal_visits_nonneg hR hφ_pos hφ_lt hb.1 hMa
  have ha_eq : ∀ i, a_b i = b i + ∑ j : V, R i j * φ j * a_b j := by
    intro i
    have hi := congrFun hMa i
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, Pi.sub_apply] at hi
    have hsum_id : ((R * Matrix.diagonal φ).mulVec a_b) i = ∑ j : V, R i j * φ j * a_b j := by
      simp [Matrix.mulVec, dotProduct, Matrix.mul_diagonal, mul_assoc]
    rw [hsum_id] at hi
    linarith
  -- Strict positivity of `a_b` via irreducibility of `R`
  have ha_pos : ∀ i, 0 < a_b i := by
    let S : Finset V := Finset.univ.filter fun i => 0 < a_b i
    have hS_ne : S.Nonempty := by
      have hb_ex : ∃ i0 : V, 0 < b i0 := by
        by_contra hall; push Not at hall
        have h0 : ∑ i : V, b i = 0 := Finset.sum_eq_zero fun i _ => le_antisymm (hall i) (hb.1 i)
        linarith [hb.2]
      obtain ⟨i0, hi0⟩ := hb_ex
      refine ⟨i0, Finset.mem_filter.mpr ⟨Finset.mem_univ i0, ?_⟩⟩
      have hterm_nn : 0 ≤ ∑ j : V, R i0 j * φ j * a_b j :=
        Finset.sum_nonneg fun j _ => mul_nonneg (mul_nonneg (hR.1 i0 j) (hφ_pos j).le) (ha_nn j)
      linarith [ha_eq i0]
    have hS_univ : S = Finset.univ := by
      by_contra hne
      obtain ⟨i, hi_not, j, hj_mem, hRij⟩ := hirr S hS_ne hne
      have hj_pos : 0 < a_b j := (Finset.mem_filter.mp hj_mem).2
      have hi_le : a_b i ≤ 0 := by
        by_contra hpos; push Not at hpos
        exact hi_not (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hpos⟩)
      have hterm_pos : 0 < R i j * φ j * a_b j := mul_pos (mul_pos hRij (hφ_pos j)) hj_pos
      have hsum_pos : 0 < ∑ k : V, R i k * φ k * a_b k := by
        calc
          0 < R i j * φ j * a_b j := hterm_pos
          _ ≤ ∑ k : V, R i k * φ k * a_b k :=
              Finset.single_le_sum (fun k _ => mul_nonneg (mul_nonneg (hR.1 i k) (hφ_pos k).le) (ha_nn k))
                (Finset.mem_univ j)
      linarith [ha_eq i, hb.1 i]
    intro i
    have hi_mem : i ∈ S := hS_univ ▸ Finset.mem_univ i
    exact (Finset.mem_filter.mp hi_mem).2
  have hp_pos : ∀ i, 0 < p_b i := fun i => mul_pos (sub_pos.mpr (hφ_lt i)) (ha_pos i)
  have hp_sum : ∑ i : V, p_b i = 1 := by
    calc
      ∑ i : V, p_b i
        = ∑ i : V, a_b i - ∑ i : V, φ i * a_b i := by
            rw [← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun i _ => by simp only [p_b]; ring
      _ = ∑ i : V, a_b i - ∑ i : V, ∑ j : V, R i j * φ j * a_b j := by
            congr 1
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => ?_
            have hmul : ∑ i : V, R i j * φ j * a_b j = (∑ i : V, R i j) * (φ j * a_b j) := by
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun i _ => by ring
            rw [hmul, hR.2 j, one_mul]
      _ = ∑ i : V, (a_b i - ∑ j : V, R i j * φ j * a_b j) := (Finset.sum_sub_distrib _ _).symm
      _ = ∑ i : V, b i := Finset.sum_congr rfl fun i _ => by linarith [ha_eq i]
      _ = 1 := hb.2
  exact ⟨ha_pos, hp_pos, hp_sum⟩

/-- Bijectivity of `b ↦ p_b = diag(1 - φ) (I - R diag(φ))⁻¹ b` (`Theorem 7`). -/
theorem renewal_prep_to_occ_injective
    {R : Matrix V V ℝ} (hR : IsColStochastic R)
    {φ : V → ℝ} (hφ_pos : ∀ i, 0 < φ i) (hφ_lt : ∀ i, φ i < 1)
    {b₁ b₂ : V → ℝ}
    (hp_eq : (fun i => (1 - φ i) * ((1 - R * Matrix.diagonal φ)⁻¹.mulVec b₁ i)) =
      (fun i => (1 - φ i) * ((1 - R * Matrix.diagonal φ)⁻¹.mulVec b₂ i))) :
    b₁ = b₂ := by
  have hM : IsUnit (1 - R * Matrix.diagonal φ).det :=
    renewal_visit_matrix_invertible hR hφ_pos hφ_lt
  have ha_eq : (1 - R * Matrix.diagonal φ)⁻¹.mulVec b₁ =
      (1 - R * Matrix.diagonal φ)⁻¹.mulVec b₂ := by
    ext i
    have hi := congrFun hp_eq i
    exact mul_left_cancel₀ (sub_pos.mpr (hφ_lt i)).ne' hi
  calc
    b₁ = (1 - R * Matrix.diagonal φ).mulVec ((1 - R * Matrix.diagonal φ)⁻¹.mulVec b₁) := by
          rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hM, Matrix.one_mulVec]
    _ = (1 - R * Matrix.diagonal φ).mulVec ((1 - R * Matrix.diagonal φ)⁻¹.mulVec b₂) := by rw [ha_eq]
    _ = b₂ := by
          rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hM, Matrix.one_mulVec]

/-! ### Section 2: Single-preparation linear system & Two-preparation uniqueness -/

/-- **Theorem 7, Part 1 (`single_prep_linear_system`)**:
the transformed local Laplace odds `w_i = φ_i / (1 - φ_i)` satisfy the exact linear system
`(I - R) diag(p_b) w = b - p_b`, and conversely `φ_i = w_i / (1 + w_i)`. -/
theorem single_prep_linear_system
    {R : Matrix V V ℝ} (hR : IsColStochastic R)
    {φ : V → ℝ} (hφ_pos : ∀ i, 0 < φ i) (hφ_lt : ∀ i, φ i < 1)
    (b : V → ℝ) :
    let a_b := (1 - R * Matrix.diagonal φ)⁻¹.mulVec b
    let p_b := fun i => (1 - φ i) * a_b i
    let w := fun i => φ i / (1 - φ i)
    ((1 : Matrix V V ℝ) - R).mulVec ((Matrix.diagonal p_b).mulVec w) = b - p_b ∧
      (∀ i : V, w i / (1 + w i) = φ i) := by
  intro a_b p_b w
  have hM : IsUnit (1 - R * Matrix.diagonal φ).det :=
    renewal_visit_matrix_invertible hR hφ_pos hφ_lt
  have hMa : (1 - R * Matrix.diagonal φ).mulVec a_b = b := by
    simp only [a_b, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hM, Matrix.one_mulVec]
  have hpw : (Matrix.diagonal p_b).mulVec w = (Matrix.diagonal φ).mulVec a_b := by
    ext i
    simp only [Matrix.mulVec_diagonal, p_b, w]
    have hne : 1 - φ i ≠ 0 := (sub_pos.mpr (hφ_lt i)).ne'
    field_simp [hne]
  refine ⟨?_, ?_⟩
  · rw [hpw, Matrix.sub_mulVec, Matrix.one_mulVec]
    ext i
    have hi := congrFun hMa i
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, Pi.sub_apply] at hi
    have hdiag_a : ((Matrix.diagonal φ).mulVec a_b) i = φ i * a_b i := by
      simp [Matrix.mulVec_diagonal]
    have hRa : (R.mulVec ((Matrix.diagonal φ).mulVec a_b)) i = ((R * Matrix.diagonal φ).mulVec a_b) i := by
      rw [Matrix.mulVec_mulVec]
    simp only [Pi.sub_apply, hdiag_a, hRa, p_b]
    linarith
  · intro i
    have hne : 1 - φ i ≠ 0 := (sub_pos.mpr (hφ_lt i)).ne'
    simp only [w]
    field_simp [hne]
    ring

/-- **Theorem 7, Part 2 (`single_prep_nullspace`)**:
for a single preparation `b`, under irreducible column-stochastic `R`, Perron–Frobenius
(`perron_frobenius_colStochastic_irreducible`) yields a unique strictly positive stationary vector
`π ∈ Δ^{V-1}` and the homogeneous system `(I - R) diag(p_b) u = 0` has exact 1D nullspace
`span {diag(p_b)⁻¹ π}`. -/
theorem single_prep_nullspace [Nonempty V]
    {R : Matrix V V ℝ} (hR : IsColStochastic R) (hirr : IsIrreducibleRouting R)
    {p_b : V → ℝ} (hp_pos : ∀ i, 0 < p_b i) :
    ∃ π : V → ℝ, (∀ i, 0 < π i) ∧ InSimplex π ∧ R.mulVec π = π ∧
      ∀ u : V → ℝ,
        ((1 : Matrix V V ℝ) - R).mulVec ((Matrix.diagonal p_b).mulVec u) = 0 ↔
          ∃ c : ℝ, u = c • (fun i => π i / p_b i) := by
  obtain ⟨π, hπ_simp, hπ_pos, hRπ, hR_ker⟩ := perron_frobenius_colStochastic_irreducible hR hirr
  refine ⟨π, hπ_pos, hπ_simp, hRπ, fun u => ?_⟩
  rw [hR_ker]
  constructor
  · rintro ⟨c, hc⟩
    refine ⟨c, ?_⟩
    ext i
    have hi := congrFun hc i
    simp only [Matrix.mulVec_diagonal, Pi.smul_apply, smul_eq_mul] at hi ⊢
    rw [← mul_div_assoc, eq_div_iff (hp_pos i).ne']
    linarith
  · rintro ⟨c, rfl⟩
    refine ⟨c, ?_⟩
    ext i
    simp only [Matrix.mulVec_diagonal, Pi.smul_apply, smul_eq_mul]
    field_simp [(hp_pos i).ne']

/-- **Theorem 7, Single-preparation non-identifiability converse (`single_prep_nonidentifiable_converse`)**:
for any single fresh preparation `b ∈ Δ^{V-1}` under irreducible column-stochastic `R` and true
local Laplace transforms `0 < φ_i < 1`, there exists a distinct valid transform vector `φ̃ ≠ φ`
(`0 < φ̃_i < 1`) yielding the EXACT SAME exponential-time occupation distribution `p_b`. -/
theorem single_prep_nonidentifiable_converse [Nonempty V]
    {R : Matrix V V ℝ} (hR : IsColStochastic R) (hirr : IsIrreducibleRouting R)
    {φ : V → ℝ} (hφ_pos : ∀ i, 0 < φ i) (hφ_lt : ∀ i, φ i < 1)
    {b : V → ℝ} (hb : InSimplex b) :
    let p_b := fun i => (1 - φ i) * ((1 - R * Matrix.diagonal φ)⁻¹.mulVec b i)
    ∃ φ_tilde : V → ℝ,
      φ_tilde ≠ φ ∧
      (∀ i, 0 < φ_tilde i) ∧ (∀ i, φ_tilde i < 1) ∧
      (fun i => (1 - φ_tilde i) * ((1 - R * Matrix.diagonal φ_tilde)⁻¹.mulVec b i)) = p_b := by
  intro p_b
  have hp_props := renewal_occ_pos_and_simplex hR hirr hφ_pos hφ_lt hb
  obtain ⟨π, hπ_pos, _, _, hnull⟩ := single_prep_nullspace hR hirr hp_props.2.1
  let w : V → ℝ := fun i => φ i / (1 - φ i)
  let w_tilde : V → ℝ := fun i => w i + π i / p_b i
  let φ_tilde : V → ℝ := fun i => w_tilde i / (1 + w_tilde i)
  have hw_pos : ∀ i, 0 < w i := fun i => div_pos (hφ_pos i) (sub_pos.mpr (hφ_lt i))
  have hwt_gt : ∀ i, w i < w_tilde i := fun i =>
    lt_add_of_pos_right _ (div_pos (hπ_pos i) (hp_props.2.1 i))
  have hwt_pos : ∀ i, 0 < w_tilde i := fun i => lt_trans (hw_pos i) (hwt_gt i)
  have hφt_pos : ∀ i, 0 < φ_tilde i := fun i => div_pos (hwt_pos i) (by linarith [hwt_pos i])
  have hφt_lt : ∀ i, φ_tilde i < 1 := fun i => (div_lt_one (by linarith [hwt_pos i])).mpr (by linarith)
  have hφt_ne : φ_tilde ≠ φ := by
    obtain ⟨i0⟩ := ‹Nonempty V›
    intro hEq
    have h1 := congrFun hEq i0
    have h2 : φ_tilde i0 / (1 - φ_tilde i0) = w_tilde i0 := by
      dsimp [φ_tilde]
      have hne : 1 + w_tilde i0 ≠ 0 := by linarith [hwt_pos i0]
      field_simp [hne]; ring
    rw [h1] at h2
    exact (hwt_gt i0).ne h2
  -- Verify `p_b(φ_tilde) = p_b` using invertibility of `1 - R * diag φ_tilde`
  have hsys_wt : ((1 : Matrix V V ℝ) - R).mulVec ((Matrix.diagonal p_b).mulVec w_tilde) = b - p_b := by
    have htrue := (single_prep_linear_system hR hφ_pos hφ_lt b).1
    have h0 : ((1 : Matrix V V ℝ) - R).mulVec ((Matrix.diagonal p_b).mulVec (fun i => π i / p_b i)) = 0 :=
      (hnull (fun i => π i / p_b i)).mpr ⟨1, (one_smul ℝ _).symm⟩
    have hadd : w_tilde = w + (fun i => π i / p_b i) := rfl
    rw [hadd, Matrix.mulVec_add, Matrix.mulVec_add, htrue, h0, add_zero]
  have ha_tilde : (1 - R * Matrix.diagonal φ_tilde).mulVec (fun i => p_b i / (1 - φ_tilde i)) = b := by
    have hdiag_eq : (Matrix.diagonal φ_tilde).mulVec (fun i => p_b i / (1 - φ_tilde i)) =
        (Matrix.diagonal p_b).mulVec w_tilde := by
      ext i
      simp only [Matrix.mulVec_diagonal, φ_tilde]
      have hne : 1 + w_tilde i ≠ 0 := by linarith [hwt_pos i]
      have h1m : 1 - w_tilde i / (1 + w_tilde i) = 1 / (1 + w_tilde i) := by field_simp [hne]; ring
      rw [h1m]; field_simp [hne]
    have hp_div : (fun i => p_b i / (1 - φ_tilde i)) = p_b + (Matrix.diagonal p_b).mulVec w_tilde := by
      ext i
      simp only [Pi.add_apply, Matrix.mulVec_diagonal, φ_tilde]
      have hne : 1 + w_tilde i ≠ 0 := by linarith [hwt_pos i]
      have h1m : 1 - w_tilde i / (1 + w_tilde i) = 1 / (1 + w_tilde i) := by field_simp [hne]; ring
      rw [h1m]; field_simp [hne]
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, ← Matrix.mulVec_mulVec, hdiag_eq, hp_div]
    have hrew : p_b + (Matrix.diagonal p_b).mulVec w_tilde - R.mulVec ((Matrix.diagonal p_b).mulVec w_tilde) =
        p_b + ((1 : Matrix V V ℝ) - R).mulVec ((Matrix.diagonal p_b).mulVec w_tilde) := by
      rw [Matrix.sub_mulVec, Matrix.one_mulVec]; abel
    rw [hrew, hsys_wt, add_sub_cancel]
  have hMt : IsUnit (1 - R * Matrix.diagonal φ_tilde).det :=
    renewal_visit_matrix_invertible hR hφt_pos hφt_lt
  have hinv_eq : (1 - R * Matrix.diagonal φ_tilde)⁻¹.mulVec b = fun i => p_b i / (1 - φ_tilde i) := by
    rw [← ha_tilde, Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hMt, Matrix.one_mulVec]
  refine ⟨φ_tilde, hφt_ne, hφt_pos, hφt_lt, ?_⟩
  ext i
  rw [hinv_eq]
  exact mul_div_cancel₀ (p_b i) (sub_pos.mpr (hφt_lt i)).ne'

/-- **Theorem 7, Part 3 (`thm_inverse_two_preparations`)**:
given TWO DISTINCT fresh preparations `b₁ ≠ b₂ ∈ Δ^{V-1}` under known irreducible column-stochastic
routing `R` (with Perron–Frobenius proved internally via `perron_frobenius_colStochastic_irreducible`)
and `0 < φ_i < 1`, any vector `w̃ : V → ℝ` solving BOTH linear systems
`(I - R) diag(p_{b_ℓ}) w̃ = b_ℓ - p_{b_ℓ}` (`ℓ ∈ {1, 2}`) must equal the true odds vector
`w_i = φ_i / (1 - φ_i)`, uniquely identifying every local Laplace transform
`φ_i = w̃_i / (1 + w̃_i)`! -/
theorem thm_inverse_two_preparations [Nonempty V]
    {R : Matrix V V ℝ} (hR : IsColStochastic R) (hirr : IsIrreducibleRouting R)
    {φ : V → ℝ} (hφ_pos : ∀ i, 0 < φ i) (hφ_lt : ∀ i, φ i < 1)
    {b₁ b₂ : V → ℝ} (hb₁ : InSimplex b₁) (hb₂ : InSimplex b₂) (hb_ne : b₁ ≠ b₂) :
    let p₁ := fun i => (1 - φ i) * ((1 - R * Matrix.diagonal φ)⁻¹.mulVec b₁ i)
    let p₂ := fun i => (1 - φ i) * ((1 - R * Matrix.diagonal φ)⁻¹.mulVec b₂ i)
    let w := fun i => φ i / (1 - φ i)
    ∀ w_tilde : V → ℝ,
      ((1 : Matrix V V ℝ) - R).mulVec ((Matrix.diagonal p₁).mulVec w_tilde) = b₁ - p₁ →
      ((1 : Matrix V V ℝ) - R).mulVec ((Matrix.diagonal p₂).mulVec w_tilde) = b₂ - p₂ →
      w_tilde = w ∧ ∀ i : V, w_tilde i / (1 + w_tilde i) = φ i := by
  intro p₁ p₂ w w_tilde hsys1 hsys2
  obtain ⟨π, _, hπ_pos, _, hR_ker⟩ := perron_frobenius_colStochastic_irreducible hR hirr
  have hp1_props := renewal_occ_pos_and_simplex hR hirr hφ_pos hφ_lt hb₁
  have hp2_props := renewal_occ_pos_and_simplex hR hirr hφ_pos hφ_lt hb₂
  have htrue1 := (single_prep_linear_system hR hφ_pos hφ_lt b₁).1
  have htrue2 := (single_prep_linear_system hR hφ_pos hφ_lt b₂).1
  have htrue1_inv := (single_prep_linear_system hR hφ_pos hφ_lt b₁).2
  change ((1 : Matrix V V ℝ) - R).mulVec ((Matrix.diagonal p₁).mulVec w) = b₁ - p₁ at htrue1
  change ((1 : Matrix V V ℝ) - R).mulVec ((Matrix.diagonal p₂).mulVec w) = b₂ - p₂ at htrue2
  let u : V → ℝ := w_tilde - w
  have hu1 : ((1 : Matrix V V ℝ) - R).mulVec ((Matrix.diagonal p₁).mulVec u) = 0 := by
    rw [show u = w_tilde - w from rfl, Matrix.mulVec_sub, Matrix.mulVec_sub, hsys1, htrue1, sub_self]
  have hu2 : ((1 : Matrix V V ℝ) - R).mulVec ((Matrix.diagonal p₂).mulVec u) = 0 := by
    rw [show u = w_tilde - w from rfl, Matrix.mulVec_sub, Matrix.mulVec_sub, hsys2, htrue2, sub_self]
  have hnull_of_ker : ∀ (p_b : V → ℝ), (∀ i, 0 < p_b i) →
      ((1 : Matrix V V ℝ) - R).mulVec ((Matrix.diagonal p_b).mulVec u) = 0 →
      ∃ c : ℝ, u = c • (fun i => π i / p_b i) := by
    intro p_b hp hu
    obtain ⟨c, hc⟩ := (hR_ker _).mp hu
    refine ⟨c, ?_⟩
    ext i
    have hi := congrFun hc i
    simp only [Matrix.mulVec_diagonal, Pi.smul_apply, smul_eq_mul] at hi ⊢
    rw [← mul_div_assoc, eq_div_iff (hp i).ne']; linarith
  obtain ⟨c₁, hc₁⟩ := hnull_of_ker p₁ hp1_props.2.1 hu1
  obtain ⟨c₂, hc₂⟩ := hnull_of_ker p₂ hp2_props.2.1 hu2
  have hc1_zero : c₁ = 0 := by
    by_contra hc1_ne
    -- For every `i`, `c₁ * π i / p₁ i = c₂ * π i / p₂ i`, so `p₂ i = (c₂ / c₁) * p₁ i`!
    have hp_prop : ∀ i : V, p₂ i = (c₂ / c₁) * p₁ i := by
      intro i
      have hi := congrFun (hc₁.symm.trans hc₂) i
      simp only [Pi.smul_apply, smul_eq_mul] at hi
      have h1pos : p₁ i ≠ 0 := (hp1_props.2.1 i).ne'
      have h2pos : p₂ i ≠ 0 := (hp2_props.2.1 i).ne'
      have hπne : π i ≠ 0 := (hπ_pos i).ne'
      have hmul : c₁ * p₂ i = c₂ * p₁ i := by
        have h' : c₁ * (π i / p₁ i) * (p₁ i * p₂ i) = c₂ * (π i / p₂ i) * (p₁ i * p₂ i) :=
          congrArg (· * (p₁ i * p₂ i)) hi
        have h'' : π i * (c₁ * p₂ i) = π i * (c₂ * p₁ i) := by
          have hl : c₁ * (π i / p₁ i) * (p₁ i * p₂ i) = π i * (c₁ * p₂ i) := by
            field_simp [h1pos]
          have hr : c₂ * (π i / p₂ i) * (p₁ i * p₂ i) = π i * (c₂ * p₁ i) := by
            field_simp [h2pos]
          linarith
        exact mul_left_cancel₀ hπne h''
      field_simp [hc1_ne]
      linarith
    -- Summing over `i` using `∑ p₁ = 1 = ∑ p₂` forces `c₂ / c₁ = 1`, hence `p₂ = p₁`, hence `b₂ = b₁`!
    have hratio1 : c₂ / c₁ = 1 := by
      have hsum : ∑ i : V, p₂ i = (c₂ / c₁) * ∑ i : V, p₁ i := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => hp_prop i
      rw [hp1_props.2.2, hp2_props.2.2, mul_one] at hsum
      exact hsum.symm
    have hp_eq : p₁ = p₂ := by
      ext i
      rw [hp_prop i, hratio1, one_mul]
    exact hb_ne (renewal_prep_to_occ_injective hR hφ_pos hφ_lt hp_eq)
  have hu0 : u = 0 := by rw [hc₁, hc1_zero, zero_smul]
  have hw_eq : w_tilde = w := sub_eq_zero.mp hu0
  refine ⟨hw_eq, ?_⟩
  rw [hw_eq]
  exact htrue1_inv

end RenewalLaplacePrep

/-! ### Section 3: Global Gamma `(m, k)` identifiability from two rates `0 < s₁ < s₂` -/

section GammaIdentifiability

/-- **Theorem 7, Calculus Lemma 1 (`gamma_aux_strictMono`)**:
the function `g(x) = (1 + x) log(1 + x) / x` has strictly positive derivative
`g'(x) = (x - log(1 + x)) / x² > 0` for all `x > 0`, and is therefore strictly increasing on
`(0, ∞)`. -/
theorem gamma_aux_strictMono :
    let g : ℝ → ℝ := fun x => (1 + x) * Real.log (1 + x) / x
    (∀ x > 0, HasDerivAt g ((x - Real.log (1 + x)) / x ^ 2) x) ∧
    StrictMonoOn g (Set.Ioi (0 : ℝ)) := by
  intro g
  have hderiv : ∀ x > 0, HasDerivAt g ((x - Real.log (1 + x)) / x ^ 2) x := by
    intro x hx
    have h1x_pos : 0 < 1 + x := by linarith
    have h1x : HasDerivAt (fun t : ℝ => 1 + t) 1 x := by
      simpa using (hasDerivAt_const x (1 : ℝ)).add (hasDerivAt_id x)
    have hlog : HasDerivAt (fun t : ℝ => Real.log (1 + t)) (1 / (1 + x)) x := by
      simpa [div_eq_mul_inv] using h1x.log h1x_pos.ne'
    have hnum : HasDerivAt (fun t : ℝ => (1 + t) * Real.log (1 + t)) (Real.log (1 + x) + 1) x := by
      have hm := h1x.mul hlog
      convert hm using 1
      field_simp [h1x_pos.ne']
    have hq := hnum.div (hasDerivAt_id x) hx.ne'
    convert hq using 1
    simp only [id_eq]
    field_simp [hx.ne']
    ring
  refine ⟨hderiv, ?_⟩
  refine strictMonoOn_of_deriv_pos (convex_Ioi (0 : ℝ)) ?_ ?_
  · -- Continuity on `(0, ∞)`
    intro x hx
    exact (hderiv x hx).continuousAt.continuousWithinAt
  · intro x hx
    rw [interior_Ioi] at hx
    have hx_pos : 0 < x := hx
    rw [(hderiv x hx_pos).deriv]
    have hlog_lt : Real.log (1 + x) < x := by
      have h1 := Real.log_lt_sub_one_of_pos (by linarith : (0 : ℝ) < 1 + x) (by linarith : 1 + x ≠ 1)
      linarith
    exact div_pos (by linarith) (sq_pos_of_pos hx_pos)

/-- **Theorem 7, Calculus Lemma 2 (`gamma_log_ratio_strictAnti`)**:
for any two exponential observation rates `0 < s₁ < s₂`, the Gamma log-Laplace ratio
`H(u) = log(1 + s₂ u) / log(1 + s₁ u)` is strictly decreasing on `u ∈ (0, ∞)`. -/
theorem gamma_log_ratio_strictAnti {s₁ s₂ : ℝ} (hs₁ : 0 < s₁) (hs12 : s₁ < s₂) :
    StrictAntiOn (fun u : ℝ => Real.log (1 + s₂ * u) / Real.log (1 + s₁ * u)) (Set.Ioi (0 : ℝ)) := by
  have hs₂ : 0 < s₂ := lt_trans hs₁ hs12
  let H : ℝ → ℝ := fun u => Real.log (1 + s₂ * u) / Real.log (1 + s₁ * u)
  have hderiv : ∀ u > 0, HasDerivAt H
      (((s₂ / (1 + s₂ * u)) * Real.log (1 + s₁ * u) -
        Real.log (1 + s₂ * u) * (s₁ / (1 + s₁ * u))) / (Real.log (1 + s₁ * u)) ^ 2) u := by
    intro u hu
    have h1_pos : 0 < 1 + s₁ * u := by positivity
    have h2_pos : 0 < 1 + s₂ * u := by positivity
    have hlog1_pos : 0 < Real.log (1 + s₁ * u) := Real.log_pos (by nlinarith)
    have hlin1 : HasDerivAt (fun t : ℝ => 1 + s₁ * t) s₁ u := by
      have h := ((hasDerivAt_id u).const_mul s₁).const_add (1 : ℝ)
      simpa using h
    have hlin2 : HasDerivAt (fun t : ℝ => 1 + s₂ * t) s₂ u := by
      have h := ((hasDerivAt_id u).const_mul s₂).const_add (1 : ℝ)
      simpa using h
    have hd1 : HasDerivAt (fun t : ℝ => Real.log (1 + s₁ * t)) (s₁ / (1 + s₁ * u)) u :=
      hlin1.log h1_pos.ne'
    have hd2 : HasDerivAt (fun t : ℝ => Real.log (1 + s₂ * t)) (s₂ / (1 + s₂ * u)) u :=
      hlin2.log h2_pos.ne'
    exact hd2.div hd1 hlog1_pos.ne'
  refine strictAntiOn_of_deriv_neg (convex_Ioi (0 : ℝ)) ?_ ?_
  · intro u hu
    exact (hderiv u hu).continuousAt.continuousWithinAt
  · intro u hu
    rw [interior_Ioi] at hu
    have hu_pos : 0 < u := hu
    rw [(hderiv u hu_pos).deriv]
    have h1_pos : 0 < 1 + s₁ * u := by positivity
    have h2_pos : 0 < 1 + s₂ * u := by positivity
    have hlog1_pos : 0 < Real.log (1 + s₁ * u) := Real.log_pos (by nlinarith)
    have hs1u_pos : 0 < s₁ * u := mul_pos hs₁ hu_pos
    have hs2u_pos : 0 < s₂ * u := mul_pos hs₂ hu_pos
    have hg_lt : (1 + s₁ * u) * Real.log (1 + s₁ * u) / (s₁ * u) <
        (1 + s₂ * u) * Real.log (1 + s₂ * u) / (s₂ * u) :=
      gamma_aux_strictMono.2 hs1u_pos hs2u_pos (by nlinarith)
    have hfac_pos : 0 < (s₁ * s₂ * u) / ((1 + s₁ * u) * (1 + s₂ * u)) := by positivity
    have hmul := mul_lt_mul_of_pos_left hg_lt hfac_pos
    have hlhs : (s₁ * s₂ * u) / ((1 + s₁ * u) * (1 + s₂ * u)) *
        ((1 + s₁ * u) * Real.log (1 + s₁ * u) / (s₁ * u)) =
        (s₂ / (1 + s₂ * u)) * Real.log (1 + s₁ * u) := by
      field_simp [hs₁.ne', hu_pos.ne', h1_pos.ne', h2_pos.ne']
    have hrhs : (s₁ * s₂ * u) / ((1 + s₁ * u) * (1 + s₂ * u)) *
        ((1 + s₂ * u) * Real.log (1 + s₂ * u) / (s₂ * u)) =
        Real.log (1 + s₂ * u) * (s₁ / (1 + s₁ * u)) := by
      field_simp [hs₂.ne', hu_pos.ne', h1_pos.ne', h2_pos.ne']
    rw [hlhs, hrhs] at hmul
    exact div_neg_of_neg_of_pos (sub_neg.mpr hmul) (sq_pos_of_pos hlog1_pos)

/-- Gamma Laplace transform `φ_Gamma(s; m, k) = (1 + s * (m / k))^{-k}`. -/
noncomputable def gammaLaplace (s m k : ℝ) : ℝ :=
  (1 + s * (m / k)) ^ (-k)

/-- **Theorem 7, Part 4 (`thm_inverse_gamma_identifiability`)**:
observing the Gamma Laplace transform `(1 + s m / k)^{-k}` at two distinct positive rates
`0 < s₁ < s₂` uniquely identifies BOTH the mean `m > 0` and the shape `k > 0` globally! -/
theorem thm_inverse_gamma_identifiability
    {s₁ s₂ m₁ k₁ m₂ k₂ : ℝ}
    (hs₁ : 0 < s₁) (hs12 : s₁ < s₂)
    (hm₁ : 0 < m₁) (hk₁ : 0 < k₁) (hm₂ : 0 < m₂) (hk₂ : 0 < k₂)
    (h1 : gammaLaplace s₁ m₁ k₁ = gammaLaplace s₁ m₂ k₂)
    (h2 : gammaLaplace s₂ m₁ k₁ = gammaLaplace s₂ m₂ k₂) :
    m₁ = m₂ ∧ k₁ = k₂ := by
  let u₁ : ℝ := m₁ / k₁
  let u₂ : ℝ := m₂ / k₂
  have hu₁ : 0 < u₁ := div_pos hm₁ hk₁
  have hu₂ : 0 < u₂ := div_pos hm₂ hk₂
  have hs₂ : 0 < s₂ := lt_trans hs₁ hs12
  have hlog_eq : ∀ {s : ℝ}, 0 < s →
      gammaLaplace s m₁ k₁ = gammaLaplace s m₂ k₂ →
      k₁ * Real.log (1 + s * u₁) = k₂ * Real.log (1 + s * u₂) := by
    intro s hs heq
    have hlog := congrArg Real.log heq
    simp only [gammaLaplace, Real.log_rpow (by positivity : (0 : ℝ) < 1 + s * (m₁ / k₁)),
      Real.log_rpow (by positivity : (0 : ℝ) < 1 + s * (m₂ / k₂))] at hlog
    linarith
  have heq1 : k₁ * Real.log (1 + s₁ * u₁) = k₂ * Real.log (1 + s₁ * u₂) := hlog_eq hs₁ h1
  have heq2 : k₁ * Real.log (1 + s₂ * u₁) = k₂ * Real.log (1 + s₂ * u₂) := hlog_eq hs₂ h2
  have hlog1_1 : 0 < Real.log (1 + s₁ * u₁) := Real.log_pos (by nlinarith)
  have hlog1_2 : 0 < Real.log (1 + s₁ * u₂) := Real.log_pos (by nlinarith)
  have hratio : Real.log (1 + s₂ * u₁) / Real.log (1 + s₁ * u₁) =
      Real.log (1 + s₂ * u₂) / Real.log (1 + s₁ * u₂) := by
    have hdiv : (k₁ * Real.log (1 + s₂ * u₁)) / (k₁ * Real.log (1 + s₁ * u₁)) =
        (k₂ * Real.log (1 + s₂ * u₂)) / (k₂ * Real.log (1 + s₁ * u₂)) := by
      rw [heq1, heq2]
    rwa [mul_div_mul_left _ _ hk₁.ne', mul_div_mul_left _ _ hk₂.ne'] at hdiv
  have hu_eq : u₁ = u₂ :=
    (gamma_log_ratio_strictAnti hs₁ hs12).injOn hu₁ hu₂ hratio
  rw [hu_eq] at heq1
  have hk_eq : k₁ = k₂ := mul_right_cancel₀ hlog1_2.ne' heq1
  have hm_eq : m₁ = m₂ := by
    have h1' : m₁ = u₁ * k₁ := (div_mul_cancel₀ m₁ hk₁.ne').symm
    have h2' : m₂ = u₂ * k₂ := (div_mul_cancel₀ m₂ hk₂.ne').symm
    rw [h1', h2', hu_eq, hk_eq]
  exact ⟨hm_eq, hk_eq⟩

lemma gammaLaplace_pos_lt_one {s m k : ℝ} (hs : 0 < s) (hm : 0 < m) (hk : 0 < k) :
    0 < gammaLaplace s m k ∧ gammaLaplace s m k < 1 := by
  have hbase : 1 < 1 + s * (m / k) := by nlinarith [mul_pos hs (div_pos hm hk)]
  refine ⟨Real.rpow_pos_of_pos (by linarith) (-k), ?_⟩
  dsimp only [gammaLaplace]
  rw [Real.rpow_neg (by linarith), inv_lt_one_iff₀]
  exact Or.inr (Real.one_lt_rpow hbase hk)

/-- **Theorem 7, End-to-End Network Gamma Identifiability (`thm_inverse_network_gamma_identifiability`)**:
composing `thm_inverse_two_preparations` with `thm_inverse_gamma_identifiability`: under known
irreducible column-stochastic routing `R`, observing the exponential-time occupations `p_{b_ℓ}(s_r)`
from TWO distinct fresh preparations `b₁ ≠ b₂ ∈ Δ^{V-1}` at TWO distinct positive Laplace rates
`0 < s₁ < s₂` globally and uniquely identifies BOTH the mean `m_i > 0` and shape `k_i > 0` of
every node's Gamma waiting-time clock! -/
theorem thm_inverse_network_gamma_identifiability
    {V : Type*} [Fintype V] [DecidableEq V] [Nonempty V]
    {R : Matrix V V ℝ} (hR : IsColStochastic R) (hirr : IsIrreducibleRouting R)
    {b₁ b₂ : V → ℝ} (hb₁ : InSimplex b₁) (hb₂ : InSimplex b₂) (hb_ne : b₁ ≠ b₂)
    {s₁ s₂ : ℝ} (hs₁ : 0 < s₁) (hs12 : s₁ < s₂)
    {m₁ k₁ m₂ k₂ : V → ℝ}
    (hm₁ : ∀ i, 0 < m₁ i) (hk₁ : ∀ i, 0 < k₁ i)
    (hm₂ : ∀ i, 0 < m₂ i) (hk₂ : ∀ i, 0 < k₂ i)
    (hobs : ∀ (s : ℝ), s = s₁ ∨ s = s₂ → ∀ (b : V → ℝ), b = b₁ ∨ b = b₂ →
      (fun i => (1 - gammaLaplace s (m₁ i) (k₁ i)) *
          ((1 - R * Matrix.diagonal (fun j => gammaLaplace s (m₁ j) (k₁ j)))⁻¹.mulVec b i)) =
      (fun i => (1 - gammaLaplace s (m₂ i) (k₂ i)) *
          ((1 - R * Matrix.diagonal (fun j => gammaLaplace s (m₂ j) (k₂ j)))⁻¹.mulVec b i))) :
    m₁ = m₂ ∧ k₁ = k₂ := by
  have hs₂ : 0 < s₂ := lt_trans hs₁ hs12
  have hφ_eq : ∀ (s : ℝ), 0 < s → (s = s₁ ∨ s = s₂) →
      (fun i => gammaLaplace s (m₁ i) (k₁ i)) = (fun i => gammaLaplace s (m₂ i) (k₂ i)) := by
    intro s hs hs_mem
    let φ₁ : V → ℝ := fun i => gammaLaplace s (m₁ i) (k₁ i)
    let φ₂ : V → ℝ := fun i => gammaLaplace s (m₂ i) (k₂ i)
    have hφ1_p : ∀ i, 0 < φ₁ i := fun i => (gammaLaplace_pos_lt_one hs (hm₁ i) (hk₁ i)).1
    have hφ1_l : ∀ i, φ₁ i < 1 := fun i => (gammaLaplace_pos_lt_one hs (hm₁ i) (hk₁ i)).2
    have hφ2_p : ∀ i, 0 < φ₂ i := fun i => (gammaLaplace_pos_lt_one hs (hm₂ i) (hk₂ i)).1
    have hφ2_l : ∀ i, φ₂ i < 1 := fun i => (gammaLaplace_pos_lt_one hs (hm₂ i) (hk₂ i)).2
    let w₂ : V → ℝ := fun i => φ₂ i / (1 - φ₂ i)
    have hsys1 : ((1 : Matrix V V ℝ) - R).mulVec
        ((Matrix.diagonal (fun i => (1 - φ₁ i) * ((1 - R * Matrix.diagonal φ₁)⁻¹.mulVec b₁ i))).mulVec w₂) =
        b₁ - (fun i => (1 - φ₁ i) * ((1 - R * Matrix.diagonal φ₁)⁻¹.mulVec b₁ i)) := by
      rw [hobs s hs_mem b₁ (Or.inl rfl)]
      exact (single_prep_linear_system hR hφ2_p hφ2_l b₁).1
    have hsys2 : ((1 : Matrix V V ℝ) - R).mulVec
        ((Matrix.diagonal (fun i => (1 - φ₁ i) * ((1 - R * Matrix.diagonal φ₁)⁻¹.mulVec b₂ i))).mulVec w₂) =
        b₂ - (fun i => (1 - φ₁ i) * ((1 - R * Matrix.diagonal φ₁)⁻¹.mulVec b₂ i)) := by
      rw [hobs s hs_mem b₂ (Or.inr rfl)]
      exact (single_prep_linear_system hR hφ2_p hφ2_l b₂).1
    have huniq := thm_inverse_two_preparations hR hirr hφ1_p hφ1_l hb₁ hb₂ hb_ne w₂ hsys1 hsys2
    ext i
    have h2 := (single_prep_linear_system hR hφ2_p hφ2_l b₁).2 i
    exact (huniq.2 i).symm.trans h2
  have h1 := hφ_eq s₁ hs₁ (Or.inl rfl)
  have h2 := hφ_eq s₂ hs₂ (Or.inr rfl)
  have hpair : ∀ i : V, m₁ i = m₂ i ∧ k₁ i = k₂ i := fun i =>
    thm_inverse_gamma_identifiability hs₁ hs12 (hm₁ i) (hk₁ i) (hm₂ i) (hk₂ i)
      (congrFun h1 i) (congrFun h2 i)
  exact ⟨funext fun i => (hpair i).1, funext fun i => (hpair i).2⟩

end GammaIdentifiability

end DRN
