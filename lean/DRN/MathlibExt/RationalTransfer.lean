import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.LinearAlgebra.Charpoly.Basic
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.Tactic

/-!
# Linear Realizations, Resolvent Algebra, Matrix Determinant Lemma, and Kalman Canonical Form

Reusable algebraic and linear-system foundations supporting Theorems 1–4 and Corollary 1:

* `DRN.resolvent_sub_identity`: `(s I - A')⁻¹ - (s I - A)⁻¹ = (s I - A')⁻¹ (A' - A) (s I - A)⁻¹`.
* `DRN.transfer_gauge_invariance`: exact `GL(r)` gauge invariance of reduced realizations
  `(C V G)(s I - G⁻¹ Wᵀ A V G)⁻¹ (G⁻¹ Wᵀ B) = (C V)(s I - Wᵀ A V)⁻¹ (Wᵀ B)` (`Theorem 4`).
* `DRN.matrix_determinant_lemma_rank1`: exact determinant identity
  `det (M - b dᵀ) = det M * (1 - dᵀ M⁻¹ b)` (`Theorems 1–2`).
* `DRN.cayley_hamilton_unobs_eq`: finite observability index via Cayley–Hamilton:
  `⨅ q : ℕ, ker (M ∘ₗ Z^q) = ⨅ q : Fin (finrank K H), ker (M ∘ₗ Z^q)` (`Theorem 1`).
* `DRN.block_upper_tri_inv`, `DRN.kalman_four_block_resolvent_B`, and
  `DRN.kalman_four_block_resolvent_C`: explicit block-zero resolvent structure of the
  Kalman 4-block canonical realization (`Theorem 3`).
-/

namespace DRN

open scoped BigOperators Matrix
open Matrix

section ResolventAlgebra

variable {K : Type*} [Field K]
variable {n p q r : Type*} [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]

/-- Exact resolvent difference identity:
`L' - L = L' (A' - A) L` whenever `L = (s I - A)⁻¹` and `L' = (s I - A')⁻¹`. -/
theorem resolvent_sub_identity {A A' : Matrix n n K} {s : K}
    (hL : IsUnit (s • (1 : Matrix n n K) - A))
    (hL' : IsUnit (s • (1 : Matrix n n K) - A')) :
    (s • (1 : Matrix n n K) - A')⁻¹ - (s • (1 : Matrix n n K) - A)⁻¹ =
      (s • (1 : Matrix n n K) - A')⁻¹ * (A' - A) * (s • (1 : Matrix n n K) - A)⁻¹ := by
  have hLdet : IsUnit (s • (1 : Matrix n n K) - A).det :=
    (Matrix.isUnit_iff_isUnit_det _).mp hL
  have hL'det : IsUnit (s • (1 : Matrix n n K) - A').det :=
    (Matrix.isUnit_iff_isUnit_det _).mp hL'
  have h2 : (s • (1 : Matrix n n K) - A')⁻¹ * (s • (1 : Matrix n n K) - A') = 1 :=
    Matrix.nonsing_inv_mul _ hL'det
  have h3 : (s • (1 : Matrix n n K) - A) * (s • (1 : Matrix n n K) - A)⁻¹ = 1 :=
    Matrix.mul_nonsing_inv _ hLdet
  have hdiff : (s • (1 : Matrix n n K) - A) - (s • (1 : Matrix n n K) - A') = A' - A := by
    abel
  calc
    (s • (1 : Matrix n n K) - A')⁻¹ - (s • (1 : Matrix n n K) - A)⁻¹
      = (s • (1 : Matrix n n K) - A')⁻¹ * 1 - 1 * (s • (1 : Matrix n n K) - A)⁻¹ := by
          simp
    _ = (s • (1 : Matrix n n K) - A')⁻¹ *
          ((s • (1 : Matrix n n K) - A) * (s • (1 : Matrix n n K) - A)⁻¹) -
        ((s • (1 : Matrix n n K) - A')⁻¹ * (s • (1 : Matrix n n K) - A')) *
          (s • (1 : Matrix n n K) - A)⁻¹ := by rw [h3, h2]
    _ = (s • (1 : Matrix n n K) - A')⁻¹ *
          ((s • (1 : Matrix n n K) - A) - (s • (1 : Matrix n n K) - A')) *
          (s • (1 : Matrix n n K) - A)⁻¹ := by
          noncomm_ring
    _ = (s • (1 : Matrix n n K) - A')⁻¹ * (A' - A) * (s • (1 : Matrix n n K) - A)⁻¹ := by
          rw [hdiff]

omit [DecidableEq n] in
/-- Exact `GL(r)` gauge invariance of a biorthogonal reduced realization (`Theorem 4, Step 2`):
replacing `(V, Wᵀ)` by `(V G, G⁻¹ Wᵀ)` leaves the reduced transfer function identically unchanged. -/
theorem transfer_gauge_invariance
    (A : Matrix n n K) (B : Matrix n q K) (C : Matrix p n K)
    (V : Matrix n r K) (Wt : Matrix r n K) (G : Matrix r r K) (s : K)
    (hG : IsUnit G)
    (hR : IsUnit (s • (1 : Matrix r r K) - Wt * A * V)) :
    (C * (V * G)) *
      (s • (1 : Matrix r r K) - (G⁻¹ * Wt) * A * (V * G))⁻¹ *
      ((G⁻¹ * Wt) * B) =
    (C * V) * (s • (1 : Matrix r r K) - Wt * A * V)⁻¹ * (Wt * B) := by
  have hGdet : IsUnit G.det := (Matrix.isUnit_iff_isUnit_det G).mp hG
  have hRdet : IsUnit (s • (1 : Matrix r r K) - Wt * A * V).det :=
    (Matrix.isUnit_iff_isUnit_det _).mp hR
  have hGG : G * G⁻¹ = 1 := Matrix.mul_nonsing_inv G hGdet
  have hGG' : G⁻¹ * G = 1 := Matrix.nonsing_inv_mul G hGdet
  let M : Matrix r r K := s • (1 : Matrix r r K) - Wt * A * V
  have hconj : s • (1 : Matrix r r K) - (G⁻¹ * Wt) * A * (V * G) = G⁻¹ * M * G := by
    simp only [M, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.mul_one, Matrix.mul_assoc]
    rw [hGG']
  have hMinv : M * M⁻¹ = 1 := Matrix.mul_nonsing_inv M hRdet
  have hinv_conj : (G⁻¹ * M * G)⁻¹ = G⁻¹ * M⁻¹ * G := by
    have hprod : (G⁻¹ * M * G) * (G⁻¹ * M⁻¹ * G) = 1 := by
      calc
        (G⁻¹ * M * G) * (G⁻¹ * M⁻¹ * G)
          = G⁻¹ * M * (G * G⁻¹) * M⁻¹ * G := by simp [Matrix.mul_assoc]
        _ = G⁻¹ * (M * M⁻¹) * G := by rw [hGG]; simp [Matrix.mul_assoc]
        _ = G⁻¹ * G := by rw [hMinv]; simp
        _ = 1 := hGG'
    exact Matrix.inv_eq_right_inv hprod
  rw [hconj, hinv_conj]
  calc
    C * (V * G) * (G⁻¹ * M⁻¹ * G) * (G⁻¹ * Wt * B)
      = C * V * (G * G⁻¹) * M⁻¹ * (G * G⁻¹) * Wt * B := by simp [Matrix.mul_assoc]
    _ = C * V * M⁻¹ * Wt * B := by rw [hGG]; simp [Matrix.mul_assoc]
    _ = (C * V) * M⁻¹ * (Wt * B) := by simp [Matrix.mul_assoc]

/-- Matrix determinant lemma for rank-1 updates:
`det (M - b dᵀ) = det M * (1 - dᵀ M⁻¹ b)` for any invertible `M`. -/
theorem matrix_determinant_lemma_rank1 {M : Matrix n n K} (hM : IsUnit M.det)
    (b d : n → K) :
    (M - Matrix.of (fun i j => b i * d j)).det =
      M.det * (1 - dotProduct d (M⁻¹.mulVec b)) := by
  let Bcol : Matrix n (Fin 1) K := Matrix.of (fun i _ => b i)
  let Drow : Matrix (Fin 1) n K := Matrix.of (fun _ j => d j)
  letI : Invertible M := Matrix.invertibleOfIsUnitDet M hM
  letI : Invertible (1 : Matrix (Fin 1) (Fin 1) K) := invertibleOne
  have h1 := Matrix.det_fromBlocks₁₁ M Bcol Drow (1 : Matrix (Fin 1) (Fin 1) K)
  have h2 := Matrix.det_fromBlocks₂₂ M Bcol Drow (1 : Matrix (Fin 1) (Fin 1) K)
  have hsub22 : M - Bcol * (⅟(1 : Matrix (Fin 1) (Fin 1) K)) * Drow =
      M - Matrix.of (fun i j => b i * d j) := by
    congr 1
    ext i j
    simp [Bcol, Drow, Matrix.mul_apply]
  have hMinv : ⅟M = M⁻¹ := Matrix.invOf_eq_nonsing_inv M
  have hsub11 : ((1 : Matrix (Fin 1) (Fin 1) K) - Drow * (⅟M) * Bcol).det =
      1 - dotProduct d (M⁻¹.mulVec b) := by
    rw [hMinv, Matrix.det_fin_one]
    simp only [Matrix.sub_apply, Matrix.one_apply_eq, Matrix.mul_apply, Bcol, Drow,
      Matrix.of_apply, dotProduct, Matrix.mulVec]
    congr 1
    simp_rw [Finset.sum_mul, Finset.mul_sum, mul_assoc]
    rw [Finset.sum_comm]
  rw [hsub22, Matrix.det_one, one_mul] at h2
  rw [hsub11] at h1
  exact h2.symm.trans h1

end ResolventAlgebra

section CayleyHamiltonObservability

variable {K : Type*} [Field K]
variable {H W : Type*} [AddCommGroup H] [Module K H] [FiniteDimensional K H]
variable [AddCommGroup W] [Module K W]

/-- Finite observability index via Cayley–Hamilton (`Theorem 1, Step 1`):
the infinite unobservable intersection `⋂_{q ≥ 0} ker (M ∘ Z^q)` stabilizes after
`h = finrank K H` steps. -/
theorem cayley_hamilton_unobs_eq (Z : H →ₗ[K] H) (M : H →ₗ[K] W) :
    (⨅ q : ℕ, LinearMap.ker (M ∘ₗ Z ^ q)) =
    (⨅ q : Fin (Module.finrank K H), LinearMap.ker (M ∘ₗ Z ^ q.val)) := by
  let h : ℕ := Module.finrank K H
  apply le_antisymm
  · exact le_iInf fun q => iInf_le (fun m : ℕ => LinearMap.ker (M ∘ₗ Z ^ m)) q.val
  · refine le_iInf fun q => ?_
    intro x hx
    rw [Submodule.mem_iInf] at hx
    have hstrong : ∀ m : ℕ, M ((Z ^ m) x) = 0 := by
      intro m
      induction m using Nat.strong_induction_on with
      | h m ih =>
        by_cases hlt : m < h
        · exact hx ⟨m, hlt⟩
        · have hch : Polynomial.aeval Z (LinearMap.charpoly Z) = 0 :=
            LinearMap.aeval_self_charpoly Z
          have hdeg : (LinearMap.charpoly Z).natDegree = h :=
            LinearMap.charpoly_natDegree Z
          have hmonic : (LinearMap.charpoly Z).Monic :=
            LinearMap.charpoly_monic Z
          have hpow_h : Z ^ h = -∑ k ∈ Finset.range h,
              (LinearMap.charpoly Z).coeff k • Z ^ k := by
            have haev : Polynomial.aeval Z (LinearMap.charpoly Z) =
                ∑ k ∈ Finset.range (h + 1), (LinearMap.charpoly Z).coeff k • Z ^ k :=
              Polynomial.aeval_eq_sum_range' (by omega : (LinearMap.charpoly Z).natDegree < h + 1) Z
            rw [Finset.sum_range_succ, ← hdeg, hmonic.coeff_natDegree, one_smul, hdeg] at haev
            rw [hch] at haev
            exact eq_neg_of_add_eq_zero_right haev.symm
          have hm_split : m = (m - h) + h := by omega
          rw [hm_split, pow_add, hpow_h, mul_neg, LinearMap.neg_apply, map_neg, neg_eq_zero]
          rw [Finset.mul_sum, LinearMap.sum_apply, map_sum]
          refine Finset.sum_eq_zero fun k hk => ?_
          have hk_lt : k < h := Finset.mem_range.mp hk
          have hlt_m : (m - h) + k < m := by omega
          rw [mul_smul_comm, LinearMap.smul_apply, map_smul, ← pow_add, ih ((m - h) + k) hlt_m,
              smul_zero]
    simpa [LinearMap.mem_ker, LinearMap.comp_apply] using hstrong q

end CayleyHamiltonObservability

section KalmanFourBlock

variable {K : Type*} [Field K]
variable {n₁ n₂ n₃ n₄ p q : Type*}
variable [Fintype n₁] [DecidableEq n₁]
variable [Fintype n₂] [DecidableEq n₂]
variable [Fintype n₃] [DecidableEq n₃]
variable [Fintype n₄] [DecidableEq n₄]

/-- Stack two matrices with the same column index by rows (`Matrix (α ⊕ β) γ K`). -/
def stackRows {α β γ : Type*} (M₁ : Matrix α γ K) (M₂ : Matrix β γ K) : Matrix (α ⊕ β) γ K :=
  Sum.elim M₁ M₂

/-- Concatenate two matrices with the same row index by columns (`Matrix γ (α ⊕ β) K`). -/
def stackCols {α β γ : Type*} (M₁ : Matrix γ α K) (M₂ : Matrix γ β K) : Matrix γ (α ⊕ β) K :=
  fun i => Sum.elim (M₁ i) (M₂ i)

/-- Two-block upper-triangular resolvent inversion:
`(fromBlocks U W 0 L)⁻¹ = fromBlocks U⁻¹ (-U⁻¹ W L⁻¹) 0 L⁻¹`. -/
theorem block_upper_tri_inv
    {α β : Type*} [Fintype α] [DecidableEq α] [Fintype β] [DecidableEq β]
    (U : Matrix α α K) (W : Matrix α β K) (L : Matrix β β K)
    (hU : IsUnit U.det) (hL : IsUnit L.det) :
    (Matrix.fromBlocks U W (0 : Matrix β α K) L)⁻¹ =
      Matrix.fromBlocks U⁻¹ (-(U⁻¹ * W * L⁻¹)) (0 : Matrix β α K) L⁻¹ := by
  have hUU : U * U⁻¹ = 1 := Matrix.mul_nonsing_inv U hU
  have hLL : L * L⁻¹ = 1 := Matrix.mul_nonsing_inv L hL
  refine Matrix.inv_eq_right_inv ?_
  rw [Matrix.fromBlocks_multiply]
  simp only [Matrix.mul_zero, Matrix.zero_mul, add_zero, zero_add, hUU, hLL]
  have htop : U * -(U⁻¹ * W * L⁻¹) + W * L⁻¹ = 0 := by
    calc
      U * -(U⁻¹ * W * L⁻¹) + W * L⁻¹
        = -((U * U⁻¹) * W * L⁻¹) + W * L⁻¹ := by simp [Matrix.mul_neg, Matrix.mul_assoc]
      _ = -(W * L⁻¹) + W * L⁻¹ := by rw [hUU]; simp
      _ = 0 := neg_add_cancel _
  rw [htop]
  exact Matrix.fromBlocks_one

/-- Kalman 4-block canonical state-to-input resolvent `(sI - A₀)⁻¹ B₀` (`Theorem 3, Step 4`):
`(sI - A₀)⁻¹ B₀` vanishes identically on uncontrollable blocks `(3, 4)` and depends only on
`(sI - A₁₁)⁻¹` and `(sI - A₂₂)⁻¹` on controllable blocks `(1, 2)`. -/
theorem kalman_four_block_resolvent_B
    (A₁₁ : Matrix n₁ n₁ K) (A₁₂ : Matrix n₁ n₂ K)
    (A₂₂ : Matrix n₂ n₂ K)
    (A_ur : Matrix (n₁ ⊕ n₂) (n₃ ⊕ n₄) K)
    (A₃₃ : Matrix n₃ n₃ K) (A₃₄ : Matrix n₃ n₄ K) (A₄₄ : Matrix n₄ n₄ K)
    (B₁ : Matrix n₁ q K) (B₂ : Matrix n₂ q K) (s : K)
    (h1 : IsUnit (s • (1 : Matrix n₁ n₁ K) - A₁₁).det)
    (h2 : IsUnit (s • (1 : Matrix n₂ n₂ K) - A₂₂).det)
    (h3 : IsUnit (s • (1 : Matrix n₃ n₃ K) - A₃₃).det)
    (h4 : IsUnit (s • (1 : Matrix n₄ n₄ K) - A₄₄).det) :
    let U := s • (1 : Matrix (n₁ ⊕ n₂) (n₁ ⊕ n₂) K) -
      Matrix.fromBlocks A₁₁ A₁₂ (0 : Matrix n₂ n₁ K) A₂₂
    let L := s • (1 : Matrix (n₃ ⊕ n₄) (n₃ ⊕ n₄) K) -
      Matrix.fromBlocks A₃₃ A₃₄ (0 : Matrix n₄ n₃ K) A₄₄
    let sIA := Matrix.fromBlocks U (-A_ur) (0 : Matrix (n₃ ⊕ n₄) (n₁ ⊕ n₂) K) L
    let B₀ := stackRows (stackRows B₁ B₂) (0 : Matrix (n₃ ⊕ n₄) q K)
    sIA⁻¹ * B₀ =
      stackRows
        (stackRows
          ((s • (1 : Matrix n₁ n₁ K) - A₁₁)⁻¹ *
            (B₁ + A₁₂ * (s • (1 : Matrix n₂ n₂ K) - A₂₂)⁻¹ * B₂))
          ((s • (1 : Matrix n₂ n₂ K) - A₂₂)⁻¹ * B₂))
        (0 : Matrix (n₃ ⊕ n₄) q K) := by
  intro U L sIA B₀
  have hU_eq : U = Matrix.fromBlocks (s • 1 - A₁₁) (-A₁₂) 0 (s • 1 - A₂₂) := by
    ext (i | i) (j | j) <;> simp [U, Matrix.one_apply]
  have hL_eq : L = Matrix.fromBlocks (s • 1 - A₃₃) (-A₃₄) 0 (s • 1 - A₄₄) := by
    ext (i | i) (j | j) <;> simp [L, Matrix.one_apply]
  have hU_det : IsUnit U.det := by
    rw [hU_eq, Matrix.det_fromBlocks_zero₂₁]; exact h1.mul h2
  have hL_det : IsUnit L.det := by
    rw [hL_eq, Matrix.det_fromBlocks_zero₂₁]; exact h3.mul h4
  have hsIA_inv : sIA⁻¹ = Matrix.fromBlocks U⁻¹ (-(U⁻¹ * (-A_ur) * L⁻¹)) 0 L⁻¹ :=
    block_upper_tri_inv U (-A_ur) L hU_det hL_det
  have hU_inv : U⁻¹ = Matrix.fromBlocks (s • 1 - A₁₁)⁻¹
      (-((s • 1 - A₁₁)⁻¹ * (-A₁₂) * (s • 1 - A₂₂)⁻¹)) 0 (s • 1 - A₂₂)⁻¹ := by
    rw [hU_eq]
    exact block_upper_tri_inv (s • 1 - A₁₁) (-A₁₂) (s • 1 - A₂₂) h1 h2
  rw [hsIA_inv]
  ext (i | i) j
  · cases i with
    | inl i1 =>
      have hneg_simp :
          -((s • (1 : Matrix n₁ n₁ K) - A₁₁)⁻¹ * (-A₁₂) * (s • (1 : Matrix n₂ n₂ K) - A₂₂)⁻¹) =
          (s • (1 : Matrix n₁ n₁ K) - A₁₁)⁻¹ * A₁₂ * (s • (1 : Matrix n₂ n₂ K) - A₂₂)⁻¹ := by
        simp [Matrix.mul_neg, Matrix.neg_mul]
      have hU_inv' : U⁻¹ = Matrix.fromBlocks (s • 1 - A₁₁)⁻¹
          ((s • 1 - A₁₁)⁻¹ * A₁₂ * (s • 1 - A₂₂)⁻¹) 0 (s • 1 - A₂₂)⁻¹ := by
        rw [hU_inv, hneg_simp]
      rw [Matrix.mul_apply, Fintype.sum_sum_type]
      simp only [B₀, stackRows, Sum.elim_inl, Sum.elim_inr, Matrix.fromBlocks_apply₁₁,
        Matrix.fromBlocks_apply₁₂, Matrix.zero_apply, mul_zero, Finset.sum_const_zero, add_zero]
      rw [Fintype.sum_sum_type]
      simp only [hU_inv', Matrix.fromBlocks_apply₁₁, Matrix.fromBlocks_apply₁₂,
        Sum.elim_inl, Sum.elim_inr]
      change ((s • (1 : Matrix n₁ n₁ K) - A₁₁)⁻¹ * B₁ +
          ((s • (1 : Matrix n₁ n₁ K) - A₁₁)⁻¹ * A₁₂ * (s • (1 : Matrix n₂ n₂ K) - A₂₂)⁻¹) * B₂) i1 j =
        ((s • (1 : Matrix n₁ n₁ K) - A₁₁)⁻¹ * (B₁ + A₁₂ * (s • (1 : Matrix n₂ n₂ K) - A₂₂)⁻¹ * B₂)) i1 j
      simp only [Matrix.mul_add, Matrix.mul_assoc]
    | inr i2 =>
      simp [B₀, stackRows, Matrix.mul_apply, Fintype.sum_sum_type, hU_inv]
  · simp [B₀, stackRows, Matrix.mul_apply, Fintype.sum_sum_type]

/-- Kalman 4-block canonical output-to-state resolvent `C₀ (sI - A₀)⁻¹` (`Theorem 3, Step 4`):
`C₀ (sI - A₀)⁻¹` vanishes identically on unobservable blocks `(1, 3)` and depends only on
`(sI - A₂₂)⁻¹` and `(sI - A₄₄)⁻¹` on observable blocks `(2, 4)`. -/
theorem kalman_four_block_resolvent_C
    (A₁₁ : Matrix n₁ n₁ K) (A₁₂ : Matrix n₁ n₂ K)
    (A₁₃ : Matrix n₁ n₃ K) (A₁₄ : Matrix n₁ n₄ K)
    (A₂₂ : Matrix n₂ n₂ K) (A₂₄ : Matrix n₂ n₄ K)
    (A₃₃ : Matrix n₃ n₃ K) (A₃₄ : Matrix n₃ n₄ K) (A₄₄ : Matrix n₄ n₄ K)
    (C₂ : Matrix p n₂ K) (C₄ : Matrix p n₄ K) (s : K)
    (h1 : IsUnit (s • (1 : Matrix n₁ n₁ K) - A₁₁).det)
    (h2 : IsUnit (s • (1 : Matrix n₂ n₂ K) - A₂₂).det)
    (h3 : IsUnit (s • (1 : Matrix n₃ n₃ K) - A₃₃).det)
    (h4 : IsUnit (s • (1 : Matrix n₄ n₄ K) - A₄₄).det) :
    let U := s • (1 : Matrix (n₁ ⊕ n₂) (n₁ ⊕ n₂) K) -
      Matrix.fromBlocks A₁₁ A₁₂ (0 : Matrix n₂ n₁ K) A₂₂
    let L := s • (1 : Matrix (n₃ ⊕ n₄) (n₃ ⊕ n₄) K) -
      Matrix.fromBlocks A₃₃ A₃₄ (0 : Matrix n₄ n₃ K) A₄₄
    let Aur := Matrix.fromBlocks A₁₃ A₁₄ (0 : Matrix n₂ n₃ K) A₂₄
    let sIA := Matrix.fromBlocks U (-Aur) (0 : Matrix (n₃ ⊕ n₄) (n₁ ⊕ n₂) K) L
    let C₀ := stackCols (stackCols (0 : Matrix p n₁ K) C₂)
                        (stackCols (0 : Matrix p n₃ K) C₄)
    C₀ * sIA⁻¹ =
      stackCols
        (stackCols (0 : Matrix p n₁ K) (C₂ * (s • (1 : Matrix n₂ n₂ K) - A₂₂)⁻¹))
        (stackCols (0 : Matrix p n₃ K)
          ((C₄ + C₂ * (s • (1 : Matrix n₂ n₂ K) - A₂₂)⁻¹ * A₂₄) *
            (s • (1 : Matrix n₄ n₄ K) - A₄₄)⁻¹)) := by
  intro U L Aur sIA C₀
  have hU_eq : U = Matrix.fromBlocks (s • 1 - A₁₁) (-A₁₂) 0 (s • 1 - A₂₂) := by
    ext (i | i) (j | j) <;> simp [U, Matrix.one_apply]
  have hL_eq : L = Matrix.fromBlocks (s • 1 - A₃₃) (-A₃₄) 0 (s • 1 - A₄₄) := by
    ext (i | i) (j | j) <;> simp [L, Matrix.one_apply]
  have hU_det : IsUnit U.det := by
    rw [hU_eq, Matrix.det_fromBlocks_zero₂₁]; exact h1.mul h2
  have hL_det : IsUnit L.det := by
    rw [hL_eq, Matrix.det_fromBlocks_zero₂₁]; exact h3.mul h4
  have hsIA_inv : sIA⁻¹ = Matrix.fromBlocks U⁻¹ (-(U⁻¹ * (-Aur) * L⁻¹)) 0 L⁻¹ :=
    block_upper_tri_inv U (-Aur) L hU_det hL_det
  have hU_inv : U⁻¹ = Matrix.fromBlocks (s • 1 - A₁₁)⁻¹
      (-((s • 1 - A₁₁)⁻¹ * (-A₁₂) * (s • 1 - A₂₂)⁻¹)) 0 (s • 1 - A₂₂)⁻¹ := by
    rw [hU_eq]
    exact block_upper_tri_inv (s • 1 - A₁₁) (-A₁₂) (s • 1 - A₂₂) h1 h2
  have hL_inv : L⁻¹ = Matrix.fromBlocks (s • 1 - A₃₃)⁻¹
      (-((s • 1 - A₃₃)⁻¹ * (-A₃₄) * (s • 1 - A₄₄)⁻¹)) 0 (s • 1 - A₄₄)⁻¹ := by
    rw [hL_eq]
    exact block_upper_tri_inv (s • 1 - A₃₃) (-A₃₄) (s • 1 - A₄₄) h3 h4
  rw [hsIA_inv]
  ext i (j | j)
  · cases j with
    | inl j1 =>
      simp [C₀, stackCols, Matrix.mul_apply, Fintype.sum_sum_type, hU_inv]
    | inr j2 =>
      simp [C₀, stackCols, Matrix.mul_apply, Fintype.sum_sum_type, hU_inv]
  · cases j with
    | inl j3 =>
      simp [C₀, stackCols, Aur, Matrix.mul_apply, Fintype.sum_sum_type, hU_inv, hL_inv]
    | inr j4 =>
      have hneg_prod :
          -(U⁻¹ * (-Aur) * L⁻¹) = U⁻¹ * Aur * L⁻¹ := by
        simp [Matrix.mul_neg, Matrix.neg_mul]
      rw [hneg_prod, Matrix.mul_apply, Fintype.sum_sum_type]
      simp only [C₀, stackCols, Sum.elim_inr, Sum.elim_inl,
        Matrix.fromBlocks_apply₁₂, Matrix.fromBlocks_apply₂₂]
      rw [Fintype.sum_sum_type, Fintype.sum_sum_type]
      simp only [Sum.elim_inl, Sum.elim_inr, Matrix.zero_apply, zero_mul,
        Finset.sum_const_zero, zero_add]
      have hL22 : ∀ x : n₄, L⁻¹ (Sum.inr x) (Sum.inr j4) = (s • (1 : Matrix n₄ n₄ K) - A₄₄)⁻¹ x j4 := by
        intro x; simp [hL_inv]
      have hblk : ∀ x : n₂,
          (U⁻¹ * Aur * L⁻¹) (Sum.inr x) (Sum.inr j4) =
          ((s • (1 : Matrix n₂ n₂ K) - A₂₂)⁻¹ * A₂₄ * (s • (1 : Matrix n₄ n₄ K) - A₄₄)⁻¹) x j4 := by
        intro x
        simp only [Matrix.mul_apply, Fintype.sum_sum_type, hU_inv, hL_inv, Aur,
          Matrix.fromBlocks_apply₂₁, Matrix.fromBlocks_apply₂₂, Matrix.fromBlocks_apply₁₂,
          Matrix.zero_apply, zero_mul, mul_zero, Finset.sum_const_zero, zero_add]
      simp_rw [hblk, hL22]
      change (C₂ * ((s • (1 : Matrix n₂ n₂ K) - A₂₂)⁻¹ * A₂₄ * (s • (1 : Matrix n₄ n₄ K) - A₄₄)⁻¹) +
          C₄ * (s • (1 : Matrix n₄ n₄ K) - A₄₄)⁻¹) i j4 =
        ((C₄ + C₂ * (s • (1 : Matrix n₂ n₂ K) - A₂₂)⁻¹ * A₂₄) *
          (s • (1 : Matrix n₄ n₄ K) - A₄₄)⁻¹) i j4
      rw [Matrix.add_mul, add_comm]
      simp only [Matrix.mul_assoc]

end KalmanFourBlock

end DRN
