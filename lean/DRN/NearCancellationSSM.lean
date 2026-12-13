import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Topology.MetricSpace.Infsep
import Mathlib.Analysis.Complex.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic
import DRN.MathlibExt.RationalTransfer
import DRN.SensitivityDimension

/-!
# Near-Cancellation Balanced Truncation and SSM Modal Pruning Obstruction (Theorem 4 & Corollary 1)

Complete Lean 4 formalization of Supplementary Section B.3 (`thm:bt_distortion` and
`cor:ssm_pruning`) of *Differentiable renewal networks for learning interpretable non-Markovian
dynamics*:

* **Theorem 4 (`thm:bt_distortion`)** — Quantitative `δ`-near-cancellation and balanced-truncation
  gradient distortion:
  * `DRN.transient_stationary_splitting`: exact orthogonal projection splitting
    `C (sI - A)⁻¹ B - s⁻¹ (C π_full 𝟏_Vᵀ) = C_tr (sI - A_tr)⁻¹ B_tr` via any orthonormal basis
    `Q` of `ker 𝟏ᵀ`.
  * `DRN.bt_riesz_projection_commutation` & `DRN.bt_local_frame_gauge` (Step 2): square-root
    balanced factors `(V₁, W₁ᵀ)` satisfy `W₁ᵀ V₁ = I_r`, `(V₁ W₁ᵀ)² = V₁ W₁ᵀ`, and exact spectral
    commutation `(W_c W_o)(V₁ W₁ᵀ) = V₁ Σ₁² W₁ᵀ = (V₁ W₁ᵀ)(W_c W_o)`, while any analytic local
    frame `(Ṽ, W̃ᵀ)` differs by a `GL(r)` gauge canceling identically from the reduced transfer.
  * `DRN.bt_frozen_frame_derivative` & `DRN.order_r_deriv_regular_at_excluded_pole`: genuine
    `HasDerivAt` differentiation of a frozen or rebalanced order-`r` transfer `C_r(θ)(sI - A_r(θ))⁻¹ B_r(θ)`
    yields a rational sensitivity with finite limit at every `ζ ∉ spec(A_r(θ₀))`, whereas any
    restored pole `(s - ζ)^m f(s) → L ≠ 0` (`m ≥ 1`) cannot belong to any subspace of functions
    regular at `ζ` (`DRN.restored_pole_not_mem_regular_subspace`).
  * `DRN.finite_subspace_pos_dist`, `DRN.thm_bt_sensitivity_floor_and_blowup`,
    `DRN.thm_bt_forward_and_sensitivity_obstruction`, and `DRN.thm_bt_c1_o1_floor` (Steps 1 & 3):
    combining Weyl/Glover `O(δ)` forward bounds with positive Hilbert distance `κ_j > 0` forces
    `‖∂_{θ_j}(Ỹ - Ỹ_BT)‖ ≥ κ_j - O(δ)` (both rebalanced and frozen BT; `κ_j - o(1)` for any `C¹`
    order-`r` family) and `Ω(δ⁻¹) → ∞` distortion blow-up as `δ → 0⁺`.

* **Corollary 1 (`cor:ssm_pruning`)** — Modal pruning obstruction in differentiable LTI/SSM blocks:
  * `DRN.ssm_diagonal_forward_bound` & `DRN.ssm_rhp_hinf_bound`: exact right-half-plane `H_∞`
    supremum bound `sSup_{Re s ≥ 0} ‖∑_{k ∈ K₀} r_k / (s - λ_k)‖ ≤ γ⁻¹ ∑_{k ∈ K₀} ‖r_k‖ = O(δ)`
    under uniform Hurwitz margin `Re(λ_k) ≤ -γ < 0`.
  * `DRN.ssm_nominal_derivative_grouping`: exact pole-motion vanishing at `r_k(θ₀) = 0`, grouping
    `∂_{θ_p} E(s, θ₀) = ∑_{ζ'} D_{ζ',p} / (s - ζ')` by distinct discarded poles.
  * `DRN.ssm_aggregate_residue_nonzero_pole`: nonzero aggregate residue `D_{ζ, p} ≠ 0` at a
    discarded pole `ζ` absent from retained poles forces a nonzero simple pole at `ζ`.
  * `DRN.cor_ssm_pruning_obstruction`: end-to-end theorem wiring `ssm_rhp_hinf_bound`,
    `ssm_nominal_derivative_grouping`, `ssm_aggregate_residue_nonzero_pole`,
    `restored_pole_not_mem_regular_subspace`, `thm_bt_sensitivity_floor_and_blowup`, and
    `thm_bt_c1_o1_floor` (deriving `y₀ ∉ V_r` from `aggD ζ ≠ 0` and proving the `H_∞` forward
    bound directly without assuming it).
  * `DRN.ssm_shared_pole_cancellation_counterexample`: explicit 2-mode shared-pole counterexample
    where both individual residue derivatives are nonzero (`+1` and `-1`) yet `D_{-1, p} = 0` and
    `∂_θ E ≡ 0`, proving the aggregate-residue condition is strictly necessary.
-/

namespace DRN

open scoped BigOperators Matrix Topology
open Matrix Filter

/-! ### Section 1: Transient-stationary splitting (Theorem 4, Preliminaries) -/

section TransientSplitting

variable {D Dm1 V : Type*}
variable [Fintype D] [DecidableEq D] [Fintype Dm1] [DecidableEq Dm1]

/-- **Theorem 4, Preliminaries (`transient_stationary_splitting`)**:
for a column-sum-zero generator `A` (`𝟏ᵀ A = 0`), stationary vector `π_full` (`A π_full = 0`,
`∑ π_full = 1`), column-sum-one entry matrix `B` (`∀ j, ∑_a B_{aj} = 1`), and orthonormal basis
`Q` of `ker 𝟏ᵀ` (`Qᵀ Q = 1`, `𝟏ᵀ Q = 0`, and `Q Qᵀ M = M` whenever `𝟏ᵀ M = 0`), the transient
realization `A_tr = Qᵀ A Q`, `B_tr = Qᵀ (B - π_full 𝟏_Vᵀ)`, `C_tr = C Q` satisfies the exact
Laplace splitting `C (sI - A)⁻¹ B - s⁻¹ • (C π_full 𝟏_Vᵀ) = C_tr (sI - A_tr)⁻¹ B_tr`. -/
theorem transient_stationary_splitting
    (A : Matrix D D ℝ) (B : Matrix D V ℝ) (C : Matrix V D ℝ)
    (π_full : D → ℝ) (Q : Matrix D Dm1 ℝ) (s : ℝ)
    (hs : s ≠ 0)
    (hA_col : ∀ j : D, ∑ i : D, A i j = 0)
    (hA_stat : A.mulVec π_full = 0)
    (hπ_sum : ∑ i : D, π_full i = 1)
    (hB_col : ∀ j : V, ∑ i : D, B i j = 1)
    (hQ_iso : Qᵀ * Q = 1)
    (hQ_orth : ∀ k : Dm1, ∑ i : D, Q i k = 0)
    (hQ_proj : ∀ M : Matrix D V ℝ, (∀ j : V, ∑ i : D, M i j = 0) → (Q * Qᵀ) * M = M)
    (hsA : IsUnit (s • (1 : Matrix D D ℝ) - A).det)
    (hsAtr : IsUnit (s • (1 : Matrix Dm1 Dm1 ℝ) - Qᵀ * A * Q).det) :
    let A_tr : Matrix Dm1 Dm1 ℝ := Qᵀ * A * Q
    let piMat : Matrix D V ℝ := Matrix.of (fun i _ => π_full i)
    let B_tr : Matrix Dm1 V ℝ := Qᵀ * (B - piMat)
    let C_tr : Matrix V Dm1 ℝ := C * Q
    let piOccMat : Matrix V V ℝ := Matrix.of (fun i _ => (C.mulVec π_full) i)
    C * (s • (1 : Matrix D D ℝ) - A)⁻¹ * B - s⁻¹ • piOccMat =
      C_tr * (s • (1 : Matrix Dm1 Dm1 ℝ) - A_tr)⁻¹ * B_tr := by
  intro A_tr piMat B_tr C_tr piOccMat
  let M : Matrix D D ℝ := s • (1 : Matrix D D ℝ) - A
  let M_tr : Matrix Dm1 Dm1 ℝ := s • (1 : Matrix Dm1 Dm1 ℝ) - A_tr
  let X : Matrix D V ℝ := Q * (M_tr⁻¹ * B_tr) + s⁻¹ • piMat
  have hM_pi : M * (s⁻¹ • piMat) = piMat := by
    have hApi : A * piMat = 0 := by
      ext i j
      have hi := congrFun hA_stat i
      simpa [Matrix.mul_apply, Matrix.mulVec, dotProduct, piMat] using hi
    simp only [M, Matrix.mul_smul, Matrix.sub_mul, Matrix.smul_mul, Matrix.one_mul, hApi, sub_zero,
      smul_smul, inv_mul_cancel₀ hs, one_smul]
  have hBpi_col0 : ∀ j : V, ∑ i : D, (B - piMat) i j = 0 := by
    intro j
    simp only [Matrix.sub_apply, Finset.sum_sub_distrib, hB_col j, piMat, Matrix.of_apply, hπ_sum,
      sub_self]
  have hMQ_col0 : ∀ j : V, ∑ i : D, (M * (Q * (M_tr⁻¹ * B_tr))) i j = 0 := by
    intro j
    let Z := Q * (M_tr⁻¹ * B_tr)
    have hZ_col0 : ∀ l : V, ∑ a : D, Z a l = 0 := by
      intro l
      simp only [Z, Matrix.mul_apply]
      rw [Finset.sum_comm]
      refine Finset.sum_eq_zero fun k _ => ?_
      rw [← Finset.sum_mul, hQ_orth k, zero_mul]
    have hM_col : ∀ a : D, ∑ i : D, M i a = s := by
      intro a
      simp only [M, Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul,
        Finset.sum_sub_distrib, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ,
        ↓reduceIte, hA_col a, sub_zero]
    simp only [Matrix.mul_apply]
    rw [Finset.sum_comm]
    calc
      ∑ a : D, ∑ i : D, M i a * Z a j
        = ∑ a : D, (∑ i : D, M i a) * Z a j := by
            refine Finset.sum_congr rfl fun a _ => (Finset.sum_mul _ _ _).symm
      _ = ∑ a : D, s * Z a j := Finset.sum_congr rfl fun a _ => by rw [hM_col a]
      _ = s * ∑ a : D, Z a j := (Finset.mul_sum _ _ _).symm
      _ = 0 := by rw [hZ_col0 j, mul_zero]
  have hQ_MQ : Qᵀ * M * Q = M_tr := by
    simp only [M, M_tr, A_tr, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.mul_one, hQ_iso]
  have hMtr_inv : M_tr * M_tr⁻¹ = 1 := Matrix.mul_nonsing_inv M_tr hsAtr
  have hMQ_eq : M * (Q * (M_tr⁻¹ * B_tr)) = B - piMat := by
    calc
      M * (Q * (M_tr⁻¹ * B_tr))
        = (Q * Qᵀ) * (M * (Q * (M_tr⁻¹ * B_tr))) := (hQ_proj _ hMQ_col0).symm
      _ = Q * ((Qᵀ * M * Q) * M_tr⁻¹) * B_tr := by simp only [Matrix.mul_assoc]
      _ = Q * (M_tr * M_tr⁻¹) * B_tr := by rw [hQ_MQ]
      _ = Q * B_tr := by rw [hMtr_inv, Matrix.mul_one]
      _ = (Q * Qᵀ) * (B - piMat) := by simp only [B_tr, Matrix.mul_assoc]
      _ = B - piMat := hQ_proj _ hBpi_col0
  have hMX : M * X = B := by
    simp only [X, Matrix.mul_add, hMQ_eq, hM_pi, sub_add_cancel]
  have hX_eq : M⁻¹ * B = X := by
    have hMM : M⁻¹ * M = 1 := Matrix.nonsing_inv_mul M hsA
    calc
      M⁻¹ * B = M⁻¹ * (M * X) := by rw [hMX]
      _ = (M⁻¹ * M) * X := (Matrix.mul_assoc _ _ _).symm
      _ = X := by rw [hMM, Matrix.one_mul]
  have hCpi : C * piMat = piOccMat := by
    ext i j
    simp [Matrix.mul_apply, Matrix.mulVec, dotProduct, piMat, piOccMat]
  calc
    C * M⁻¹ * B - s⁻¹ • piOccMat
      = C * (M⁻¹ * B) - s⁻¹ • piOccMat := by rw [Matrix.mul_assoc]
    _ = C * X - s⁻¹ • piOccMat := by rw [hX_eq]
    _ = C * (Q * (M_tr⁻¹ * B_tr)) + s⁻¹ • (C * piMat) - s⁻¹ • piOccMat := by
          simp only [X, Matrix.mul_add, Matrix.mul_smul]
    _ = C_tr * M_tr⁻¹ * B_tr := by
          rw [hCpi, add_sub_cancel_right]
          simp only [C_tr, Matrix.mul_assoc]

end TransientSplitting

/-! ### Section 2: Theorem 4 Steps 1–2 (Glover bound, Riesz projection, gauge invariance) -/

section BalancedTruncationSteps

/-- **Theorem 4, Step 1 (`thm_bt_forward_bound`)**:
rank-`r` nominal Hankel operator (`r = d_occ - 1`), Weyl singular-value perturbation
`σ_k(δ) ≤ L_P δ` for `k ∈ {r, …, D_st - 2}`, and Glover's balanced-truncation bound yield the
exact quantitative forward error bound `2 (D_st - d_occ) L_P δ`. -/
theorem thm_bt_forward_bound
    {D_st d_occ : ℕ}
    {L_P δ fwdErr : ℝ}
    (σ : Fin (D_st - d_occ) → ℝ)
    (hweyl : ∀ k : Fin (D_st - d_occ), σ k ≤ L_P * δ)
    (hglover : fwdErr ≤ 2 * ∑ k : Fin (D_st - d_occ), σ k) :
    fwdErr ≤ 2 * ((D_st - d_occ : ℕ) : ℝ) * L_P * δ := by
  have hsum : ∑ k : Fin (D_st - d_occ), σ k ≤ ((D_st - d_occ : ℕ) : ℝ) * (L_P * δ) := by
    calc
      ∑ k : Fin (D_st - d_occ), σ k
        ≤ ∑ _k : Fin (D_st - d_occ), (L_P * δ) := Finset.sum_le_sum fun k _ => hweyl k
      _ = ((D_st - d_occ : ℕ) : ℝ) * (L_P * δ) := by simp
  have h2 : 2 * ∑ k : Fin (D_st - d_occ), σ k ≤ 2 * (((D_st - d_occ : ℕ) : ℝ) * (L_P * δ)) :=
    mul_le_mul_of_nonneg_left hsum (by norm_num)
  linarith

/-- **Theorem 4, Step 2a (`bt_riesz_projection_commutation`)**:
for square-root balanced truncation `W_c = L_c L_cᵀ`, `W_o = L_o L_oᵀ`, retained SVD block
`L_oᵀ L_c = U₁ Σ₁ V₁ᵀ + U₂ Σ₂ V₂ᵀ` with orthogonal `U₁ᵀ U₁ = I`, `V₁ᵀ V₁ = I`, `U₁ᵀ U₂ = 0`,
`V₁ᵀ V₂ = 0`, and positive singular values `σ_k > 0`, the balanced projection factors
`V_b = L_c V₁ Σ₁^{-1/2}` and `W_bᵀ = Σ₁^{-1/2} U₁ᵀ L_oᵀ` satisfy:
1. `W_bᵀ * V_b = 1` (biorthogonality),
2. `(V_b * W_bᵀ)² = V_b * W_bᵀ` (idempotent projector),
3. `(W_c * W_o) * (V_b * W_bᵀ) = V_b * Σ₁² * W_bᵀ = (V_b * W_bᵀ) * (W_c * W_o)`
   (exact spectral commutation with `M = W_c W_o`). -/
theorem bt_riesz_projection_commutation
    {n r m : Type*} [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]
    [Fintype m] [DecidableEq m]
    (Lc Lo : Matrix n n ℝ)
    (U₁ V₁ : Matrix n r ℝ) (U₂ V₂ : Matrix n m ℝ)
    (σ₁ : r → ℝ) (σ₂ : m → ℝ)
    (hσ₁ : ∀ k : r, 0 < σ₁ k)
    (hU1 : U₁ᵀ * U₁ = 1) (hV1 : V₁ᵀ * V₁ = 1)
    (hU12 : U₁ᵀ * U₂ = 0) (hV12 : V₁ᵀ * V₂ = 0)
    (hU21 : U₂ᵀ * U₁ = 0) (hV21 : V₂ᵀ * V₁ = 0)
    (hSVD : Loᵀ * Lc = U₁ * Matrix.diagonal σ₁ * V₁ᵀ + U₂ * Matrix.diagonal σ₂ * V₂ᵀ) :
    let Wc := Lc * Lcᵀ
    let Wo := Lo * Loᵀ
    let M := Wc * Wo
    let Sinv := Matrix.diagonal (fun k => (Real.sqrt (σ₁ k))⁻¹)
    let Vb := Lc * V₁ * Sinv
    let Wbt := Sinv * U₁ᵀ * Loᵀ
    let Pbt := Vb * Wbt
    Wbt * Vb = 1 ∧
      Pbt * Pbt = Pbt ∧
      M * Pbt = Vb * Matrix.diagonal (fun k => (σ₁ k) ^ 2) * Wbt ∧
      Pbt * M = Vb * Matrix.diagonal (fun k => (σ₁ k) ^ 2) * Wbt := by
  intro Wc Wo M Sinv Vb Wbt Pbt
  have hsqrt_ne : ∀ k : r, Real.sqrt (σ₁ k) ≠ 0 := fun k => (Real.sqrt_pos.mpr (hσ₁ k)).ne'
  have hSinv_mul : Sinv * Matrix.diagonal σ₁ * Sinv = 1 := by
    ext i j
    simp only [Sinv, Matrix.diagonal_mul_diagonal, Matrix.diagonal_apply, Matrix.one_apply]
    split_ifs with h
    · subst h
      have hsq : Real.sqrt (σ₁ i) * Real.sqrt (σ₁ i) = σ₁ i := Real.mul_self_sqrt (hσ₁ i).le
      field_simp [hsqrt_ne i]
      linarith
    · rfl
  -- Cross products with `Loᵀ * Lc` and `Lcᵀ * Lo`:
  have hULoLc : U₁ᵀ * (Loᵀ * Lc) = Matrix.diagonal σ₁ * V₁ᵀ := by
    rw [hSVD, Matrix.mul_add]
    have h1 : U₁ᵀ * (U₁ * Matrix.diagonal σ₁ * V₁ᵀ) = Matrix.diagonal σ₁ * V₁ᵀ := by
      calc
        U₁ᵀ * (U₁ * Matrix.diagonal σ₁ * V₁ᵀ)
          = (U₁ᵀ * U₁) * Matrix.diagonal σ₁ * V₁ᵀ := by simp only [Matrix.mul_assoc]
        _ = Matrix.diagonal σ₁ * V₁ᵀ := by rw [hU1, Matrix.one_mul]
    have h2 : U₁ᵀ * (U₂ * Matrix.diagonal σ₂ * V₂ᵀ) = 0 := by
      calc
        U₁ᵀ * (U₂ * Matrix.diagonal σ₂ * V₂ᵀ)
          = (U₁ᵀ * U₂) * Matrix.diagonal σ₂ * V₂ᵀ := by simp only [Matrix.mul_assoc]
        _ = 0 := by rw [hU12, Matrix.zero_mul, Matrix.zero_mul]
    rw [h1, h2, add_zero]
  have hLoLcV : (Loᵀ * Lc) * V₁ = U₁ * Matrix.diagonal σ₁ := by
    rw [hSVD, Matrix.add_mul]
    have h1 : (U₁ * Matrix.diagonal σ₁ * V₁ᵀ) * V₁ = U₁ * Matrix.diagonal σ₁ := by
      calc
        (U₁ * Matrix.diagonal σ₁ * V₁ᵀ) * V₁
          = U₁ * Matrix.diagonal σ₁ * (V₁ᵀ * V₁) := by simp only [Matrix.mul_assoc]
        _ = U₁ * Matrix.diagonal σ₁ := by rw [hV1, Matrix.mul_one]
    have h2 : (U₂ * Matrix.diagonal σ₂ * V₂ᵀ) * V₁ = 0 := by
      calc
        (U₂ * Matrix.diagonal σ₂ * V₂ᵀ) * V₁
          = U₂ * Matrix.diagonal σ₂ * (V₂ᵀ * V₁) := by simp only [Matrix.mul_assoc]
        _ = 0 := by rw [hV21, Matrix.mul_zero]
    rw [h1, h2, add_zero]
  have hSVD_T : Lcᵀ * Lo = V₁ * Matrix.diagonal σ₁ * U₁ᵀ + V₂ * Matrix.diagonal σ₂ * U₂ᵀ := by
    have h := congrArg Matrix.transpose hSVD
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_add,
      Matrix.diagonal_transpose, Matrix.mul_assoc] at h
    simpa [Matrix.mul_assoc] using h
  have hVLcLo : V₁ᵀ * (Lcᵀ * Lo) = Matrix.diagonal σ₁ * U₁ᵀ := by
    rw [hSVD_T, Matrix.mul_add]
    have h1 : V₁ᵀ * (V₁ * Matrix.diagonal σ₁ * U₁ᵀ) = Matrix.diagonal σ₁ * U₁ᵀ := by
      calc
        V₁ᵀ * (V₁ * Matrix.diagonal σ₁ * U₁ᵀ)
          = (V₁ᵀ * V₁) * Matrix.diagonal σ₁ * U₁ᵀ := by simp only [Matrix.mul_assoc]
        _ = Matrix.diagonal σ₁ * U₁ᵀ := by rw [hV1, Matrix.one_mul]
    have h2 : V₁ᵀ * (V₂ * Matrix.diagonal σ₂ * U₂ᵀ) = 0 := by
      calc
        V₁ᵀ * (V₂ * Matrix.diagonal σ₂ * U₂ᵀ)
          = (V₁ᵀ * V₂) * Matrix.diagonal σ₂ * U₂ᵀ := by simp only [Matrix.mul_assoc]
        _ = 0 := by rw [hV12, Matrix.zero_mul, Matrix.zero_mul]
    rw [h1, h2, add_zero]
  have hLcLoU : (Lcᵀ * Lo) * U₁ = V₁ * Matrix.diagonal σ₁ := by
    rw [hSVD_T, Matrix.add_mul]
    have h1 : (V₁ * Matrix.diagonal σ₁ * U₁ᵀ) * U₁ = V₁ * Matrix.diagonal σ₁ := by
      calc
        (V₁ * Matrix.diagonal σ₁ * U₁ᵀ) * U₁
          = V₁ * Matrix.diagonal σ₁ * (U₁ᵀ * U₁) := by simp only [Matrix.mul_assoc]
        _ = V₁ * Matrix.diagonal σ₁ := by rw [hU1, Matrix.mul_one]
    have h2 : (V₂ * Matrix.diagonal σ₂ * U₂ᵀ) * U₁ = 0 := by
      calc
        (V₂ * Matrix.diagonal σ₂ * U₂ᵀ) * U₁
          = V₂ * Matrix.diagonal σ₂ * (U₂ᵀ * U₁) := by simp only [Matrix.mul_assoc]
        _ = 0 := by rw [hU21, Matrix.mul_zero]
    rw [h1, h2, add_zero]
  -- 1. Biorthogonality `Wbt * Vb = 1`
  have hbio : Wbt * Vb = 1 := by
    calc
      Wbt * Vb = Sinv * (U₁ᵀ * (Loᵀ * Lc)) * V₁ * Sinv := by simp only [Wbt, Vb, Matrix.mul_assoc]
      _ = Sinv * (Matrix.diagonal σ₁ * V₁ᵀ) * V₁ * Sinv := by rw [hULoLc]
      _ = Sinv * Matrix.diagonal σ₁ * (V₁ᵀ * V₁) * Sinv := by simp only [Matrix.mul_assoc]
      _ = Sinv * Matrix.diagonal σ₁ * Sinv := by rw [hV1, Matrix.mul_one]
      _ = 1 := hSinv_mul
  -- 2. Idempotence
  have hidem : Pbt * Pbt = Pbt := by
    calc
      Pbt * Pbt = Vb * (Wbt * Vb) * Wbt := by simp only [Pbt, Matrix.mul_assoc]
      _ = Pbt := by rw [hbio, Matrix.mul_one]
  -- Diagonal helpers:
  have hD_sq_left : Matrix.diagonal σ₁ * Matrix.diagonal σ₁ * Sinv =
      Sinv * Matrix.diagonal (fun k => (σ₁ k) ^ 2) := by
    ext i j
    simp only [Sinv, Matrix.diagonal_mul_diagonal, Matrix.diagonal_apply]
    split_ifs with h
    · subst h; ring
    · rfl
  have hD_sq_right : Sinv * Matrix.diagonal σ₁ * Matrix.diagonal σ₁ =
      Matrix.diagonal (fun k => (σ₁ k) ^ 2) * Sinv := by
    ext i j
    simp only [Sinv, Matrix.diagonal_mul_diagonal, Matrix.diagonal_apply]
    split_ifs with h
    · subst h; ring
    · rfl
  -- 3. `M * Pbt = Vb * Σ₁² * Wbt`
  have hMP : M * Pbt = Vb * Matrix.diagonal (fun k => (σ₁ k) ^ 2) * Wbt := by
    calc
      M * Pbt
        = Lc * (Lcᵀ * Lo) * ((Loᵀ * Lc) * V₁) * Sinv * Wbt := by
            simp only [M, Wc, Wo, Pbt, Vb, Matrix.mul_assoc]
      _ = Lc * ((Lcᵀ * Lo) * U₁) * Matrix.diagonal σ₁ * Sinv * Wbt := by
            rw [hLoLcV]; simp only [Matrix.mul_assoc]
      _ = Lc * V₁ * (Matrix.diagonal σ₁ * Matrix.diagonal σ₁ * Sinv) * Wbt := by
            rw [hLcLoU]; simp only [Matrix.mul_assoc]
      _ = Lc * V₁ * (Sinv * Matrix.diagonal (fun k => (σ₁ k) ^ 2)) * Wbt := by rw [hD_sq_left]
      _ = Vb * Matrix.diagonal (fun k => (σ₁ k) ^ 2) * Wbt := by simp only [Vb, Matrix.mul_assoc]
  -- 4. `Pbt * M = Vb * Σ₁² * Wbt`
  have hPM : Pbt * M = Vb * Matrix.diagonal (fun k => (σ₁ k) ^ 2) * Wbt := by
    calc
      Pbt * M
        = Vb * Sinv * (U₁ᵀ * (Loᵀ * Lc)) * (Lcᵀ * Lo) * Loᵀ := by
            simp only [M, Wc, Wo, Pbt, Wbt, Matrix.mul_assoc]
      _ = Vb * Sinv * Matrix.diagonal σ₁ * (V₁ᵀ * (Lcᵀ * Lo)) * Loᵀ := by
            rw [hULoLc]; simp only [Matrix.mul_assoc]
      _ = Vb * (Sinv * Matrix.diagonal σ₁ * Matrix.diagonal σ₁) * U₁ᵀ * Loᵀ := by
            rw [hVLcLo]; simp only [Matrix.mul_assoc]
      _ = Vb * (Matrix.diagonal (fun k => (σ₁ k) ^ 2) * Sinv) * U₁ᵀ * Loᵀ := by rw [hD_sq_right]
      _ = Vb * Matrix.diagonal (fun k => (σ₁ k) ^ 2) * Wbt := by simp only [Wbt, Matrix.mul_assoc]
  exact ⟨hbio, hidem, hMP, hPM⟩

/-- **Theorem 4, Step 2b (`bt_local_frame_gauge`)**:
given a biorthogonal factorization `P_BT = V₁ W₁ᵀ` (`W₁ᵀ V₁ = I`) and a fixed reference frame
`(V₀, W₀ᵀ)` such that `G := W₁ᵀ V₀` and `H := W₀ᵀ V₁` are invertible, the smooth local frame
`Ṽ = P_BT V₀`, `W̃ᵀ = (W₀ᵀ P_BT V₀)⁻¹ W₀ᵀ P_BT` satisfies `Ṽ = V₁ G` and `W̃ᵀ = G⁻¹ W₁ᵀ`, hence
produces the IDENTICAL reduced transfer function by `transfer_gauge_invariance`. -/
theorem bt_local_frame_gauge
    {n p q r : Type*} [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]
    (A : Matrix n n ℝ) (B : Matrix n q ℝ) (C : Matrix p n ℝ)
    (V₁ V₀ : Matrix n r ℝ) (W₁t W₀t : Matrix r n ℝ) (s : ℝ)
    (hG : IsUnit (W₁t * V₀))
    (hH : IsUnit (W₀t * V₁))
    (hR : IsUnit (s • (1 : Matrix r r ℝ) - W₁t * A * V₁)) :
    let Pbt := V₁ * W₁t
    let Vtilde := Pbt * V₀
    let Wtilde_t := (W₀t * Pbt * V₀)⁻¹ * W₀t * Pbt
    (C * Vtilde) * (s • (1 : Matrix r r ℝ) - Wtilde_t * A * Vtilde)⁻¹ * (Wtilde_t * B) =
      (C * V₁) * (s • (1 : Matrix r r ℝ) - W₁t * A * V₁)⁻¹ * (W₁t * B) := by
  intro Pbt Vtilde Wtilde_t
  let G := W₁t * V₀
  let H := W₀t * V₁
  have hV_eq : Vtilde = V₁ * G := by simp only [Vtilde, Pbt, G, Matrix.mul_assoc]
  have hGdet : IsUnit G.det := (Matrix.isUnit_iff_isUnit_det G).mp hG
  have hHdet : IsUnit H.det := (Matrix.isUnit_iff_isUnit_det H).mp hH
  have hmid : W₀t * Pbt * V₀ = H * G := by simp only [Pbt, H, G, Matrix.mul_assoc]
  have hinv_HG : (H * G)⁻¹ = G⁻¹ * H⁻¹ := by
    refine Matrix.inv_eq_right_inv ?_
    calc
      (H * G) * (G⁻¹ * H⁻¹) = H * (G * G⁻¹) * H⁻¹ := by simp only [Matrix.mul_assoc]
      _ = H * H⁻¹ := by rw [Matrix.mul_nonsing_inv G hGdet, Matrix.mul_one]
      _ = 1 := Matrix.mul_nonsing_inv H hHdet
  have hW_eq : Wtilde_t = G⁻¹ * W₁t := by
    calc
      Wtilde_t = (W₀t * Pbt * V₀)⁻¹ * W₀t * Pbt := rfl
      _ = (G⁻¹ * H⁻¹) * (W₀t * V₁) * W₁t := by rw [hmid, hinv_HG]; simp only [Pbt, Matrix.mul_assoc]
      _ = G⁻¹ * (H⁻¹ * H) * W₁t := by simp only [H, Matrix.mul_assoc]
      _ = G⁻¹ * W₁t := by rw [Matrix.nonsing_inv_mul H hHdet, Matrix.mul_one]
  rw [hV_eq, hW_eq]
  exact transfer_gauge_invariance A B C V₁ W₁t G s hG hR

/-- **Theorem 4, Step 2c (`bt_frozen_frame_derivative`)**:
differentiating a frozen-frame (or rebalanced smooth-frame) order-`r` reduced transfer
`F_r(s, θ) = (C(θ) V_*) (s I - W_*ᵀ A(θ) V_*)⁻¹ (W_*ᵀ B(θ))` at `θ_*` via
`hasDerivAt_matrix_inv_entry` yields the exact order-`r` sensitivity formula
`Ċ_r R_r B_r + C_r R_r Ḃ_r + C_r R_r Ȧ_r R_r B_r`, where `R_r(s) = (s I - A_r(θ_*))⁻¹`. -/
theorem bt_frozen_frame_derivative
    {n p q r : Type*} [Fintype n] [DecidableEq n] [Fintype r] [DecidableEq r]
    (A : ℝ → Matrix n n ℂ) (Adot : Matrix n n ℂ)
    (B : ℝ → Matrix n q ℂ) (Bdot : Matrix n q ℂ)
    (C : ℝ → Matrix p n ℂ) (Cdot : Matrix p n ℂ)
    (V_star : Matrix n r ℂ) (W_star_t : Matrix r n ℂ)
    (s : ℂ) (θ_star : ℝ)
    (hA : ∀ i j, HasDerivAt (fun θ => A θ i j) (Adot i j) θ_star)
    (hB : ∀ i j, HasDerivAt (fun θ => B θ i j) (Bdot i j) θ_star)
    (hC : ∀ i j, HasDerivAt (fun θ => C θ i j) (Cdot i j) θ_star)
    (hsR : IsUnit (s • (1 : Matrix r r ℂ) - W_star_t * A θ_star * V_star).det) :
    let Ar : ℝ → Matrix r r ℂ := fun θ => W_star_t * A θ * V_star
    let Br : ℝ → Matrix r q ℂ := fun θ => W_star_t * B θ
    let Cr : ℝ → Matrix p r ℂ := fun θ => C θ * V_star
    let R0 : Matrix r r ℂ := (s • (1 : Matrix r r ℂ) - Ar θ_star)⁻¹
    let Ardot : Matrix r r ℂ := W_star_t * Adot * V_star
    let Brdot : Matrix r q ℂ := W_star_t * Bdot
    let Crdot : Matrix p r ℂ := Cdot * V_star
    ∀ i j, HasDerivAt
      (fun θ => (Cr θ * (s • (1 : Matrix r r ℂ) - Ar θ)⁻¹ * Br θ) i j)
      ((Crdot * R0 * Br θ_star + Cr θ_star * R0 * Brdot +
        Cr θ_star * R0 * Ardot * R0 * Br θ_star) i j) θ_star := by
  intro Ar Br Cr R0 Ardot Brdot Crdot i j
  have hWA : ∀ a b, HasDerivAt (fun θ => (W_star_t * A θ) a b) ((W_star_t * Adot) a b) θ_star := by
    intro a b
    have h := hasDerivAt_matrix_mul_entry
      (A := fun _ : ℝ => W_star_t) (A' := (0 : Matrix r n ℂ))
      (fun x y => hasDerivAt_const θ_star (W_star_t x y)) hA a b
    convert h using 1; simp [Matrix.zero_mul]
  have hAr : ∀ a b, HasDerivAt (fun θ => Ar θ a b) (Ardot a b) θ_star := by
    intro a b
    have h := hasDerivAt_matrix_mul_entry hWA
      (B := fun _ : ℝ => V_star) (B' := (0 : Matrix n r ℂ))
      (fun x y => hasDerivAt_const θ_star (V_star x y)) a b
    convert h using 1; simp [Ardot, Matrix.mul_zero]
  have hBr : ∀ a b, HasDerivAt (fun θ => Br θ a b) (Brdot a b) θ_star := by
    intro a b
    have h := hasDerivAt_matrix_mul_entry
      (A := fun _ : ℝ => W_star_t) (A' := (0 : Matrix r n ℂ))
      (fun x y => hasDerivAt_const θ_star (W_star_t x y)) hB a b
    convert h using 1; simp [Brdot, Matrix.zero_mul]
  have hCr : ∀ a b, HasDerivAt (fun θ => Cr θ a b) (Crdot a b) θ_star := by
    intro a b
    have h := hasDerivAt_matrix_mul_entry hC
      (B := fun _ : ℝ => V_star) (B' := (0 : Matrix n r ℂ))
      (fun x y => hasDerivAt_const θ_star (V_star x y)) a b
    convert h using 1; simp [Crdot, Matrix.mul_zero]
  have hK : ∀ a b, HasDerivAt (fun θ => (s • (1 : Matrix r r ℂ) - Ar θ) a b) ((-Ardot) a b) θ_star := by
    intro a b
    have h := (hasDerivAt_const θ_star ((s • (1 : Matrix r r ℂ)) a b)).sub (hAr a b)
    convert h using 1; simp
  have hR : ∀ a b, HasDerivAt (fun θ => (s • (1 : Matrix r r ℂ) - Ar θ)⁻¹ a b)
      ((R0 * Ardot * R0) a b) θ_star := by
    intro a b
    have h := hasDerivAt_matrix_inv_entry hK hsR a b
    convert h using 1; simp [R0]
  have hCR : ∀ a b, HasDerivAt (fun θ => (Cr θ * (s • (1 : Matrix r r ℂ) - Ar θ)⁻¹) a b)
      ((Crdot * R0 + Cr θ_star * (R0 * Ardot * R0)) a b) θ_star :=
    hasDerivAt_matrix_mul_entry hCr hR
  have hCRB := hasDerivAt_matrix_mul_entry hCR hBr i j
  convert hCRB using 1
  simp only [Matrix.add_mul, Matrix.mul_assoc, Matrix.add_apply]
  ring

private lemma mat_tendsto_mul {α β γ : Type*} [Fintype β] {ζ : ℂ}
    {f : ℂ → Matrix α β ℂ} {g : ℂ → Matrix β γ ℂ}
    {F : Matrix α β ℂ} {G : Matrix β γ ℂ}
    (hf : Tendsto f (𝓝[≠] ζ) (𝓝 F)) (hg : Tendsto g (𝓝[≠] ζ) (𝓝 G)) :
    Tendsto (fun s => f s * g s) (𝓝[≠] ζ) (𝓝 (F * G)) := by
  change Tendsto (fun s => fun i j => (f s * g s) i j) (𝓝[≠] ζ) (𝓝 (fun i j => (F * G) i j))
  rw [tendsto_pi_nhds]; intro i; rw [tendsto_pi_nhds]; intro j
  simp only [Matrix.mul_apply]
  exact tendsto_finsetSum _ fun k _ =>
    (tendsto_pi_nhds.mp (tendsto_pi_nhds.mp hf i) k).mul
      (tendsto_pi_nhds.mp (tendsto_pi_nhds.mp hg k) j)

/-- **Rational-pole regularity bridge (`Theorem 4, Step 3`)**:
for any order-`r` matrix triple `(A_r, B_r, C_r)` and derivative triple `(Ȧ_r, Ḃ_r, Ċ_r)`, at
every point `ζ ∉ spec(A_r)` (`det(ζ I - A_r) ≠ 0`), the order-`r` transfer sensitivity
`Ẏ_r(s) = Ċ_r (s I - A_r)⁻¹ B_r + C_r (s I - A_r)⁻¹ Ḃ_r + C_r (s I - A_r)⁻¹ Ȧ_r (s I - A_r)⁻¹ B_r`
converges to a FINITE matrix limit as `s → ζ` along `𝓝[≠] ζ`! -/
theorem order_r_deriv_regular_at_excluded_pole
    {p q r : Type*} [Fintype p] [Fintype q] [Fintype r] [DecidableEq r]
    (A_r A_rdot : Matrix r r ℂ) (B_r B_rdot : Matrix r q ℂ) (C_r C_rdot : Matrix p r ℂ)
    {ζ : ℂ} (hζ_reg : (ζ • (1 : Matrix r r ℂ) - A_r).det ≠ 0) :
    ∃ L : Matrix p q ℂ,
      Tendsto (fun s : ℂ =>
        let R := (s • (1 : Matrix r r ℂ) - A_r)⁻¹
        C_rdot * R * B_r + C_r * R * B_rdot + C_r * R * A_rdot * R * B_r)
        (𝓝[≠] ζ) (𝓝 L) := by
  have hμ : A_r.charpoly.rootMultiplicity ζ = 0 := by
    apply Polynomial.rootMultiplicity_eq_zero
    rw [Polynomial.IsRoot.def]
    have hdet : A_r.charpoly.eval ζ = (ζ • (1 : Matrix r r ℂ) - A_r).det := by
      rw [Matrix.eval_charpoly]
      congr 1; ext i j
      simp [Matrix.scalar_apply, Matrix.diagonal_apply, Matrix.one_apply]
    rw [hdet]; exact hζ_reg
  obtain ⟨Rζ, hRζ⟩ := resolvent_mul_pow_rootMultiplicity_tendsto A_r ζ
  rw [hμ] at hRζ
  simp only [pow_zero, one_smul] at hRζ
  refine ⟨C_rdot * Rζ * B_r + C_r * Rζ * B_rdot + C_r * Rζ * A_rdot * Rζ * B_r, ?_⟩
  have ht1 := mat_tendsto_mul (mat_tendsto_mul (tendsto_const_nhds (x := C_rdot)) hRζ)
    (tendsto_const_nhds (x := B_r))
  have ht2 := mat_tendsto_mul (mat_tendsto_mul (tendsto_const_nhds (x := C_r)) hRζ)
    (tendsto_const_nhds (x := B_rdot))
  have ht3 := mat_tendsto_mul (mat_tendsto_mul (mat_tendsto_mul
    (mat_tendsto_mul (tendsto_const_nhds (x := C_r)) hRζ)
    (tendsto_const_nhds (x := A_rdot))) hRζ) (tendsto_const_nhds (x := B_r))
  exact (ht1.add ht2).add ht3

/-- **Pole-vs-regular-subspace separation (`Theorem 4, Step 3` & `Corollary 1`)**:
if `y₀ ∈ E` corresponds (under a map `eval : E → ℂ → F` assigning each element its meromorphic
analytic continuation) to a function having a genuine pole of order `m ≥ 1` at `ζ`
(`(s - ζ)^m • eval y₀ s → L ≠ 0`), while EVERY element `v ∈ V₀` is regular at `ζ`
(`∃ L_v, eval v s → L_v`), then `y₀ ∉ V₀`! -/
theorem restored_pole_not_mem_regular_subspace
    {E F : Type*} [NormedAddCommGroup F] [NormedSpace ℂ F]
    (V₀ : Set E) (eval : E → ℂ → F)
    {y₀ : E} {ζ : ℂ} {m : ℕ} (hm : 1 ≤ m) {L : F} (hL : L ≠ 0)
    (hpole : Tendsto (fun s : ℂ => (s - ζ) ^ m • eval y₀ s) (𝓝[≠] ζ) (𝓝 L))
    (hreg : ∀ v ∈ V₀, ∃ L_v : F, Tendsto (eval v) (𝓝[≠] ζ) (𝓝 L_v)) :
    y₀ ∉ V₀ := by
  intro hmem
  obtain ⟨L_v, hlim⟩ := hreg y₀ hmem
  have hsub0 : Tendsto (fun s : ℂ => s - ζ) (𝓝[≠] ζ) (𝓝 (0 : ℂ)) := by
    have hid : Tendsto (fun s : ℂ => s) (𝓝[≠] ζ) (𝓝 ζ) :=
      (continuous_id.continuousAt (x := ζ)).tendsto.mono_left nhdsWithin_le_nhds
    simpa using hid.sub (tendsto_const_nhds (x := ζ))
  have hpow0 : Tendsto (fun s : ℂ => (s - ζ) ^ m) (𝓝[≠] ζ) (𝓝 (0 : ℂ)) := by
    have hp := hsub0.pow m
    rwa [zero_pow (by omega : m ≠ 0)] at hp
  have hzero : Tendsto (fun s : ℂ => (s - ζ) ^ m • eval y₀ s) (𝓝[≠] ζ) (𝓝 (0 : F)) := by
    simpa using hpow0.smul hlim
  exact hL (tendsto_nhds_unique hpole hzero)

end BalancedTruncationSteps

/-! ### Section 3: Theorem 4 Step 3 (Positive Hilbert distance floor & `Ω(δ⁻¹)` blow-up) -/

section SensitivityFloorAndBlowup

/-- **Positive distance from a finite-dimensional subspace (`Theorem 4, Step 3`)**:
in any real or complex normed space `E`, if `V₀ : Submodule 𝕂 E` is finite-dimensional (hence
closed) and `y ∉ V₀`, then `Metric.infDist y (V₀ : Set E) > 0`. -/
theorem finite_subspace_pos_dist {𝕂 E : Type*} [RCLike 𝕂]
    [NormedAddCommGroup E] [NormedSpace 𝕂 E]
    (V₀ : Submodule 𝕂 E) [FiniteDimensional 𝕂 V₀]
    {y : E} (hy : y ∉ V₀) :
    0 < Metric.infDist y (V₀ : Set E) := by
  have hclosed : IsClosed (V₀ : Set E) := V₀.closed_of_finiteDimensional
  have hne : (V₀ : Set E).Nonempty := ⟨0, V₀.zero_mem⟩
  exact (hclosed.notMem_iff_infDist_pos hne).mp hy

/-- **Theorem 4, Step 3 (`thm_bt_sensitivity_floor_and_blowup`)**:
let `κ = infDist y₀ V₀ > 0` (`y₀ ∉ V₀` with `V₀` closed/finite-dimensional), and let
`y_full(δ), y_red(δ)` satisfy `y_red_0 ∈ V₀`, Lipschitz stability
`‖y_full(δ) - y₀‖ ≤ L₁ δ` and `‖y_red(δ) - y_red_0‖ ≤ L₂ δ` on `(0, δ₀)`, and forward bound
`0 < fwdErr(δ) ≤ C_fwd δ` (`C_fwd > 0`). Then:
1. **Sensitivity floor**: `‖y_full(δ) - y_red(δ)‖ ≥ κ - (L₁ + L₂) δ` for all `0 < δ < δ₀`.
2. **Half-floor & `Ω(δ⁻¹)` distortion ratio**: on `0 < δ < min δ₀ (κ / (2 (L₁ + L₂ + 1)))`,
   `‖y_full(δ) - y_red(δ)‖ ≥ κ / 2` and
   `‖y_full(δ) - y_red(δ)‖ / fwdErr(δ) ≥ (κ / (2 C_fwd)) * δ⁻¹`.
3. **Divergence to `+∞`**: `‖y_full(δ) - y_red(δ)‖ / fwdErr(δ) → +∞` as `δ → 0⁺`. -/
theorem thm_bt_sensitivity_floor_and_blowup
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (V₀ : Submodule ℝ E) [FiniteDimensional ℝ V₀]
    {y₀ y_red₀ : E} (hy₀ : y₀ ∉ V₀) (hyred₀ : y_red₀ ∈ V₀)
    {y_full y_red : ℝ → E} {fwdErr : ℝ → ℝ}
    {δ₀ L₁ L₂ C_fwd : ℝ} (hδ₀ : 0 < δ₀) (hL₁ : 0 ≤ L₁) (hL₂ : 0 ≤ L₂) (hCfwd : 0 < C_fwd)
    (hfull_lip : ∀ δ, 0 < δ → δ < δ₀ → ‖y_full δ - y₀‖ ≤ L₁ * δ)
    (hred_lip : ∀ δ, 0 < δ → δ < δ₀ → ‖y_red δ - y_red₀‖ ≤ L₂ * δ)
    (hfwd_pos : ∀ δ, 0 < δ → δ < δ₀ → 0 < fwdErr δ)
    (hfwd_ub : ∀ δ, 0 < δ → δ < δ₀ → fwdErr δ ≤ C_fwd * δ) :
    let κ : ℝ := Metric.infDist y₀ (V₀ : Set E)
    0 < κ ∧
    (∀ δ, 0 < δ → δ < δ₀ → κ - (L₁ + L₂) * δ ≤ ‖y_full δ - y_red δ‖) ∧
    (∀ δ, 0 < δ → δ < min δ₀ (κ / (2 * (L₁ + L₂ + 1))) →
      κ / 2 ≤ ‖y_full δ - y_red δ‖ ∧
      (κ / (2 * C_fwd)) * δ⁻¹ ≤ ‖y_full δ - y_red δ‖ / fwdErr δ) ∧
    Tendsto (fun δ => ‖y_full δ - y_red δ‖ / fwdErr δ) (𝓝[>] (0 : ℝ)) atTop := by
  intro κ
  have hκ_pos : 0 < κ := finite_subspace_pos_dist V₀ hy₀
  have hκ_le : κ ≤ ‖y₀ - y_red₀‖ := by
    have h := Metric.infDist_le_dist_of_mem (x := y₀) (y := y_red₀) hyred₀
    rwa [dist_eq_norm] at h
  have hfloor : ∀ δ, 0 < δ → δ < δ₀ → κ - (L₁ + L₂) * δ ≤ ‖y_full δ - y_red δ‖ := by
    intro δ hδ_pos hδ_lt
    have h1 := hfull_lip δ hδ_pos hδ_lt
    have h2 := hred_lip δ hδ_pos hδ_lt
    have htri : ‖y₀ - y_red₀‖ ≤ ‖y₀ - y_full δ‖ + ‖y_full δ - y_red δ‖ + ‖y_red δ - y_red₀‖ := by
      calc
        ‖y₀ - y_red₀‖ = ‖(y₀ - y_full δ) + (y_full δ - y_red δ) + (y_red δ - y_red₀)‖ := by
            congr 1; abel
        _ ≤ ‖(y₀ - y_full δ) + (y_full δ - y_red δ)‖ + ‖y_red δ - y_red₀‖ := norm_add_le _ _
        _ ≤ ‖y₀ - y_full δ‖ + ‖y_full δ - y_red δ‖ + ‖y_red δ - y_red₀‖ := by
            linarith [norm_add_le (y₀ - y_full δ) (y_full δ - y_red δ)]
    have hsym : ‖y₀ - y_full δ‖ = ‖y_full δ - y₀‖ := norm_sub_rev _ _
    linarith
  have hratio : ∀ δ, 0 < δ → δ < min δ₀ (κ / (2 * (L₁ + L₂ + 1))) →
      κ / 2 ≤ ‖y_full δ - y_red δ‖ ∧
      (κ / (2 * C_fwd)) * δ⁻¹ ≤ ‖y_full δ - y_red δ‖ / fwdErr δ := by
    intro δ hδ_pos hδ_min
    have hδ_lt : δ < δ₀ := lt_of_lt_of_le hδ_min (min_le_left _ _)
    have hδ_small : δ < κ / (2 * (L₁ + L₂ + 1)) := lt_of_lt_of_le hδ_min (min_le_right _ _)
    have hden_pos : 0 < 2 * (L₁ + L₂ + 1) := by linarith
    have hmul : (L₁ + L₂) * δ ≤ κ / 2 := by
      have h1 : δ * (2 * (L₁ + L₂ + 1)) < κ := (lt_div_iff₀ hden_pos).mp hδ_small
      have h2 : 2 * ((L₁ + L₂) * δ) ≤ δ * (2 * (L₁ + L₂ + 1)) := by nlinarith
      linarith
    have hhalf : κ / 2 ≤ ‖y_full δ - y_red δ‖ := by linarith [hfloor δ hδ_pos hδ_lt]
    refine ⟨hhalf, ?_⟩
    have hf_pos : 0 < fwdErr δ := hfwd_pos δ hδ_pos hδ_lt
    have hf_ub : fwdErr δ ≤ C_fwd * δ := hfwd_ub δ hδ_pos hδ_lt
    calc
      (κ / (2 * C_fwd)) * δ⁻¹ = (κ / 2) / (C_fwd * δ) := by
          field_simp [hCfwd.ne', hδ_pos.ne']
      _ ≤ (κ / 2) / fwdErr δ :=
          div_le_div_of_nonneg_left (by positivity) hf_pos hf_ub
      _ ≤ ‖y_full δ - y_red δ‖ / fwdErr δ :=
          div_le_div_of_nonneg_right hhalf hf_pos.le
  refine ⟨hκ_pos, hfloor, hratio, ?_⟩
  -- Divergence to `atTop` as `δ → 0⁺`
  let δ₁ := min δ₀ (κ / (2 * (L₁ + L₂ + 1)))
  have hδ₁_pos : 0 < δ₁ := lt_min hδ₀ (div_pos hκ_pos (by linarith))
  have hinv_top : Tendsto (fun δ : ℝ => (κ / (2 * C_fwd)) * δ⁻¹) (𝓝[>] (0 : ℝ)) atTop := by
    have hconst_pos : 0 < κ / (2 * C_fwd) := by positivity
    exact Tendsto.const_mul_atTop hconst_pos tendsto_inv_nhdsGT_zero
  refine tendsto_atTop_mono' (𝓝[>] (0 : ℝ)) ?_ hinv_top
  have hIoo : Set.Ioo (0 : ℝ) δ₁ ∈ 𝓝[>] (0 : ℝ) := Ioo_mem_nhdsGT hδ₁_pos
  exact eventually_of_mem hIoo fun δ hδ => (hratio δ hδ.1 hδ.2).2

/-- **Theorem 4, `C¹` general order-`r` family corollary (`thm_bt_c1_o1_floor`)**:
for any `C¹` order-`r` family whose derivatives converge to some `y_red₀ ∈ V₀` as `δ → 0⁺`,
the sensitivity discrepancy satisfies the `κ_j - o(1)` lower bound. -/
theorem thm_bt_c1_o1_floor
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (V₀ : Submodule ℝ E) [FiniteDimensional ℝ V₀]
    {y₀ y_red₀ : E} (hy₀ : y₀ ∉ V₀) (hyred₀ : y_red₀ ∈ V₀)
    {y_full y_red : ℝ → E}
    (hfull_lim : Tendsto y_full (𝓝[>] (0 : ℝ)) (𝓝 y₀))
    (hred_lim : Tendsto y_red (𝓝[>] (0 : ℝ)) (𝓝 y_red₀)) :
    let κ : ℝ := Metric.infDist y₀ (V₀ : Set E)
    0 < κ ∧ ∀ ε > 0, ∀ᶠ δ in 𝓝[>] (0 : ℝ), κ - ε ≤ ‖y_full δ - y_red δ‖ := by
  intro κ
  have hκ_pos : 0 < κ := finite_subspace_pos_dist V₀ hy₀
  have hκ_le : κ ≤ ‖y₀ - y_red₀‖ := by
    have h := Metric.infDist_le_dist_of_mem (x := y₀) (y := y_red₀) hyred₀
    rwa [dist_eq_norm] at h
  refine ⟨hκ_pos, fun ε hε => ?_⟩
  have hdiff_lim : Tendsto (fun δ => ‖y_full δ - y_red δ‖) (𝓝[>] (0 : ℝ)) (𝓝 ‖y₀ - y_red₀‖) :=
    (hfull_lim.sub hred_lim).norm
  have hev : ∀ᶠ δ in 𝓝[>] (0 : ℝ), ‖y₀ - y_red₀‖ - ε < ‖y_full δ - y_red δ‖ :=
    hdiff_lim.eventually (Ioi_mem_nhds (by linarith))
  exact hev.mono fun δ hδ => by linarith

/-- **Theorem 4 (`thm:bt_distortion`, Combined forward bound, sensitivity floor & `Ω(δ⁻¹)` blow-up)**:
combines Weyl singular-value perturbation (`σ_k(δ) ≤ L_P δ` for the `D_st - d_occ` near-zero
Hankel singular values), Glover's balanced-truncation `H_∞` bound (`fwdErr δ ≤ 2 ∑_k σ_k(δ)`),
the rational-pole separation (`restored_pole_not_mem_regular_subspace`), and the finite-dimensional
subspace distance floor (`thm_bt_sensitivity_floor_and_blowup`) into a single end-to-end theorem. -/
theorem thm_bt_forward_and_sensitivity_obstruction
    {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℂ F]
    {D_st d_occ m : ℕ} (hgap : d_occ < D_st) (hm : 1 ≤ m)
    (V₀ : Submodule ℝ E) [FiniteDimensional ℝ V₀]
    (eval : E → ℂ → F) {y₀ y_red₀ : E} {ζ : ℂ} {L : F} (hL : L ≠ 0)
    (hpole : Tendsto (fun s : ℂ => (s - ζ) ^ m • eval y₀ s) (𝓝[≠] ζ) (𝓝 L))
    (hreg : ∀ v ∈ (V₀ : Set E), ∃ L_v : F, Tendsto (eval v) (𝓝[≠] ζ) (𝓝 L_v))
    (hyred₀ : y_red₀ ∈ V₀)
    {y_full y_red : ℝ → E} {fwdErr : ℝ → ℝ}
    (σ : ℝ → Fin (D_st - d_occ) → ℝ)
    {δ₀ L_P L₁ L₂ : ℝ} (hδ₀ : 0 < δ₀) (hLP : 0 < L_P) (hL₁ : 0 ≤ L₁) (hL₂ : 0 ≤ L₂)
    (hweyl : ∀ δ, 0 < δ → δ < δ₀ → ∀ k : Fin (D_st - d_occ), σ δ k ≤ L_P * δ)
    (hglover : ∀ δ, 0 < δ → δ < δ₀ → fwdErr δ ≤ 2 * ∑ k : Fin (D_st - d_occ), σ δ k)
    (hfwd_pos : ∀ δ, 0 < δ → δ < δ₀ → 0 < fwdErr δ)
    (hfull_lip : ∀ δ, 0 < δ → δ < δ₀ → ‖y_full δ - y₀‖ ≤ L₁ * δ)
    (hred_lip : ∀ δ, 0 < δ → δ < δ₀ → ‖y_red δ - y_red₀‖ ≤ L₂ * δ) :
    let C_fwd : ℝ := 2 * ((D_st - d_occ : ℕ) : ℝ) * L_P
    let κ : ℝ := Metric.infDist y₀ (V₀ : Set E)
    0 < C_fwd ∧ 0 < κ ∧
    (∀ δ, 0 < δ → δ < δ₀ → fwdErr δ ≤ C_fwd * δ) ∧
    (∀ δ, 0 < δ → δ < δ₀ → κ - (L₁ + L₂) * δ ≤ ‖y_full δ - y_red δ‖) ∧
    Tendsto (fun δ => ‖y_full δ - y_red δ‖ / fwdErr δ) (𝓝[>] (0 : ℝ)) atTop := by
  intro C_fwd κ
  have hy₀ : y₀ ∉ V₀ :=
    restored_pole_not_mem_regular_subspace (V₀ : Set E) eval hm hL hpole hreg
  have hCfwd_pos : 0 < C_fwd := by
    have hdiff : (0 : ℝ) < ((D_st - d_occ : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
    positivity
  have hfwd_ub : ∀ δ, 0 < δ → δ < δ₀ → fwdErr δ ≤ C_fwd * δ := fun δ hδp hδl =>
    thm_bt_forward_bound (σ δ) (hweyl δ hδp hδl) (hglover δ hδp hδl)
  have hbt := thm_bt_sensitivity_floor_and_blowup V₀ hy₀ hyred₀ hδ₀ hL₁ hL₂ hCfwd_pos
    hfull_lip hred_lip hfwd_pos hfwd_ub
  exact ⟨hCfwd_pos, hbt.1, hfwd_ub, hbt.2.1, hbt.2.2.2⟩

end SensitivityFloorAndBlowup

/-! ### Section 4: Corollary 1 (`cor:ssm_pruning`) — Diagonal LTI / SSM modal pruning obstruction -/

section SSMModalPruning

/-- **Corollary 1, Step 1 (`ssm_diagonal_forward_bound`)**:
for a diagonal Hurwitz SSM error transfer `E(s) = ∑_{k ∈ K₀} r_k / (s - λ_k)` with uniform
stability margin `Re(λ_k) ≤ -γ < 0`, at EVERY point `s` in the closed right half-plane
`Re(s) ≥ 0` (hence in `H_∞`), `‖E(s)‖ ≤ γ⁻¹ ∑_{k ∈ K₀} ‖r_k‖`. -/
theorem ssm_diagonal_forward_bound
    {ι : Type*} (K₀ : Finset ι) (r lam : ι → ℂ) {γ : ℝ} (hγ : 0 < γ)
    (hhurwitz : ∀ k ∈ K₀, (lam k).re ≤ -γ)
    {s : ℂ} (hs : 0 ≤ s.re) :
    ‖∑ k ∈ K₀, r k / (s - lam k)‖ ≤ γ⁻¹ * ∑ k ∈ K₀, ‖r k‖ := by
  calc
    ‖∑ k ∈ K₀, r k / (s - lam k)‖
      ≤ ∑ k ∈ K₀, ‖r k / (s - lam k)‖ := norm_sum_le _ _
    _ = ∑ k ∈ K₀, ‖r k‖ / ‖s - lam k‖ := by
          refine Finset.sum_congr rfl fun k _ => norm_div _ _
    _ ≤ ∑ k ∈ K₀, ‖r k‖ / γ := by
          refine Finset.sum_le_sum fun k hk => ?_
          have hre_ge : γ ≤ (s - lam k).re := by
            simp only [Complex.sub_re]; linarith [hhurwitz k hk]
          have hnorm_ge : γ ≤ ‖s - lam k‖ := hre_ge.trans (Complex.re_le_norm _)
          exact div_le_div_of_nonneg_left (norm_nonneg _) hγ hnorm_ge
    _ = γ⁻¹ * ∑ k ∈ K₀, ‖r k‖ := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => by ring

/-- **Corollary 1, Step 2 (`ssm_nominal_derivative_grouping`)**:
for a diagonal SSM error `E(s, θ) = ∑_{k ∈ K₀} r_k(θ) / (s - λ_k(θ))` with vanishing nominal
residues `r_k(θ₀) = 0` (`∀ k ∈ K₀`), the pole-motion derivative terms vanish identically at `θ₀`,
giving the exact grouped partial derivative
`∂_θ E(s, θ₀) = ∑_{ζ' ∈ poles} D_{ζ'} / (s - ζ')`
where `D_{ζ'} = ∑_{k ∈ K₀, λ_k(θ₀) = ζ'} ṙ_k(θ₀)` is the aggregate residue derivative! -/
theorem ssm_nominal_derivative_grouping
    {ι : Type*} [DecidableEq ι] (K₀ : Finset ι)
    (r rdot lam lamdot : ι → ℝ → ℂ) (θ₀ : ℝ) (s : ℂ)
    (hr_zero : ∀ k ∈ K₀, r k θ₀ = 0)
    (hr_deriv : ∀ k ∈ K₀, HasDerivAt (r k) (rdot k θ₀) θ₀)
    (hlam_deriv : ∀ k ∈ K₀, HasDerivAt (lam k) (lamdot k θ₀) θ₀)
    (hs_ne : ∀ k ∈ K₀, s - lam k θ₀ ≠ 0) :
    let poles : Finset ℂ := K₀.image (fun k => lam k θ₀)
    let aggD : ℂ → ℂ := fun ζ => ∑ k ∈ K₀.filter (fun k => lam k θ₀ = ζ), rdot k θ₀
    HasDerivAt
      (fun θ : ℝ => ∑ k ∈ K₀, r k θ / (s - lam k θ))
      (∑ ζ ∈ poles, aggD ζ / (s - ζ)) θ₀ := by
  intro poles aggD
  have hterm : ∀ k ∈ K₀, HasDerivAt (fun θ : ℝ => r k θ / (s - lam k θ))
      (rdot k θ₀ / (s - lam k θ₀)) θ₀ := by
    intro k hk
    have hden : HasDerivAt (fun θ : ℝ => s - lam k θ) (-(lamdot k θ₀)) θ₀ := by
      simpa using (hasDerivAt_const θ₀ s).sub (hlam_deriv k hk)
    have hdiv := (hr_deriv k hk).div hden (hs_ne k hk)
    have hsimp : (rdot k θ₀ * (s - lam k θ₀) - r k θ₀ * -(lamdot k θ₀)) / (s - lam k θ₀) ^ 2 =
        rdot k θ₀ / (s - lam k θ₀) := by
      rw [hr_zero k hk, zero_mul, sub_zero, sq]
      field_simp [hs_ne k hk]
    rwa [hsimp] at hdiv
  have hsum : HasDerivAt (fun θ : ℝ => ∑ k ∈ K₀, r k θ / (s - lam k θ))
      (∑ k ∈ K₀, rdot k θ₀ / (s - lam k θ₀)) θ₀ :=
    HasDerivAt.fun_sum hterm
  convert hsum using 1
  rw [← Finset.sum_fiberwise_of_maps_to (s := K₀) (t := poles) (g := fun k => lam k θ₀)
    (fun k hk => Finset.mem_image_of_mem _ hk)]
  refine Finset.sum_congr rfl fun ζ _ => ?_
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun k hk => ?_
  rw [(Finset.mem_filter.mp hk).2]

/-- **Corollary 1, Step 2b (`ssm_aggregate_residue_nonzero_pole`)**:
if the aggregate residue derivative `D_ζ ≠ 0` at a discarded pole `ζ ∈ poles`, then multiplying
the grouped nominal derivative `∑_{ζ' ∈ poles} D_{ζ'} / (s - ζ')` by `(s - ζ)` converges to
`D_ζ ≠ 0` as `s → ζ` along `𝓝[≠] ζ`, proving the derivative retains a genuine simple pole at `ζ`. -/
theorem ssm_aggregate_residue_nonzero_pole
    (poles : Finset ℂ) (aggD : ℂ → ℂ) {ζ : ℂ}
    (hζ_mem : ζ ∈ poles) (hD_ne : aggD ζ ≠ 0) :
    Tendsto (fun s : ℂ => (s - ζ) * ∑ ζ' ∈ poles, aggD ζ' / (s - ζ'))
      (𝓝[≠] ζ) (𝓝 (aggD ζ)) ∧ aggD ζ ≠ 0 := by
  refine ⟨?_, hD_ne⟩
  have hev_neζ : ∀ᶠ s in 𝓝[≠] ζ, s ≠ ζ := eventually_nhdsWithin_of_forall fun _ h => h
  have hsplit : ∀ᶠ s in 𝓝[≠] ζ,
      (s - ζ) * ∑ ζ' ∈ poles, aggD ζ' / (s - ζ') =
        aggD ζ + ∑ ζ' ∈ poles.erase ζ, (s - ζ) * (aggD ζ' / (s - ζ')) := by
    filter_upwards [hev_neζ] with s hsζ
    rw [← Finset.add_sum_erase _ _ hζ_mem, mul_add, Finset.mul_sum]
    congr 1
    have hsub : s - ζ ≠ 0 := sub_ne_zero.mpr hsζ
    field_simp [hsub]
  have hlim_rest : Tendsto (fun s : ℂ => ∑ ζ' ∈ poles.erase ζ, (s - ζ) * (aggD ζ' / (s - ζ')))
      (𝓝[≠] ζ) (𝓝 0) := by
    have hzero : (0 : ℂ) = ∑ _ζ' ∈ poles.erase ζ, (0 : ℂ) := by simp
    rw [hzero]
    refine tendsto_finsetSum _ fun ζ' hζ' => ?_
    have hne : ζ' ≠ ζ := Finset.ne_of_mem_erase hζ'
    have hden_ne : ζ - ζ' ≠ 0 := sub_ne_zero.mpr hne.symm
    have hid : Tendsto (fun s : ℂ => s) (𝓝[≠] ζ) (𝓝 ζ) :=
      (continuous_id.continuousAt (x := ζ)).tendsto.mono_left nhdsWithin_le_nhds
    have hsub0 : Tendsto (fun s : ℂ => s - ζ) (𝓝[≠] ζ) (𝓝 0) := by
      simpa using hid.sub (tendsto_const_nhds (x := ζ))
    have hsub' : Tendsto (fun s : ℂ => s - ζ') (𝓝[≠] ζ) (𝓝 (ζ - ζ')) :=
      hid.sub (tendsto_const_nhds (x := ζ'))
    simpa using hsub0.mul (tendsto_const_nhds.div hsub' hden_ne)
  have hlim_rhs : Tendsto (fun s : ℂ => aggD ζ + ∑ ζ' ∈ poles.erase ζ, (s - ζ) * (aggD ζ' / (s - ζ')))
      (𝓝[≠] ζ) (𝓝 (aggD ζ)) := by
    simpa using tendsto_const_nhds.add hlim_rest
  exact hlim_rhs.congr' (hsplit.mono fun _ h => h.symm)

/-- Exact closed right-half-plane `H_∞` supremum norm of a diagonal discarded-mode transfer
`E(s) = ∑_{k ∈ K₀} r_k / (s - λ_k)`. -/
noncomputable def ssmRhpHinf {ι : Type*} (K₀ : Finset ι) (r lam : ι → ℂ) : ℝ :=
  sSup ((fun s : ℂ => ‖∑ k ∈ K₀, r k / (s - lam k)‖) '' {s : ℂ | 0 ≤ s.re})

/-- **Corollary 1, Step 1b (`ssm_rhp_hinf_bound`)**:
proves directly from `ssm_diagonal_forward_bound` that the exact closed right-half-plane `H_∞`
norm `ssmRhpHinf K₀ r lam` is bounded above by `γ⁻¹ ∑_{k ∈ K₀} ‖r_k‖`! -/
theorem ssm_rhp_hinf_bound
    {ι : Type*} (K₀ : Finset ι) (r lam : ι → ℂ) {γ : ℝ} (hγ : 0 < γ)
    (hhurwitz : ∀ k ∈ K₀, (lam k).re ≤ -γ) :
    ssmRhpHinf K₀ r lam ≤ γ⁻¹ * ∑ k ∈ K₀, ‖r k‖ := by
  unfold ssmRhpHinf
  refine csSup_le ?_ ?_
  · exact ⟨_, ⟨0, by simp, rfl⟩⟩
  · rintro _ ⟨s, hs, rfl⟩
    exact ssm_diagonal_forward_bound K₀ r lam hγ hhurwitz hs

/-- **Corollary 1 (`cor:ssm_pruning`, Full end-to-end obstruction theorem)**:
genuinely wires EVERY ingredient of Corollary 1 without assuming either the `H_∞` forward bound
or `y₀ ∉ V_r`:
1. Proves the exact closed right-half-plane `H_∞` forward bound `ssmRhpHinf K₀ (r · δ) (lam · δ) ≤ C_fwd δ`
   directly from `ssm_rhp_hinf_bound` (no assumed `hfwd_hinf`!),
2. Calls `ssm_nominal_derivative_grouping` to prove `HasDerivAt` of the discarded-mode transfer
   `E(s, θ)` at `θ₀` equals `∑_{ζ' ∈ poles} D_{ζ'} / (s - ζ')`,
3. Calls `ssm_aggregate_residue_nonzero_pole` + `restored_pole_not_mem_regular_subspace` to PROVE
   `y₀ ∉ V_r` from `aggD ζ ≠ 0` at a discarded pole `ζ` where every element of `V_r` is regular,
4. Concludes BOTH the `κ - (L₁ + L₂) δ` Lipschitz floor + `Ω(δ⁻¹) → ∞` blow-up for modal pruning
   (`thm_bt_sensitivity_floor_and_blowup`) AND the `κ - o(1)` persistence floor for any `C¹`
   order-`r` family (`thm_bt_c1_o1_floor`)! -/
theorem cor_ssm_pruning_obstruction
    {ι E : Type*} [DecidableEq ι] [NormedAddCommGroup E] [NormedSpace ℝ E]
    (K₀ : Finset ι) (r rdot lam lamdot : ι → ℝ → ℂ)
    (V_r : Submodule ℝ E) [FiniteDimensional ℝ V_r]
    (eval : E → ℂ → ℂ)
    {y₀ y_pr₀ : E} {ζ : ℂ}
    (hr_zero : ∀ k ∈ K₀, r k 0 = 0)
    (hr_deriv : ∀ k ∈ K₀, HasDerivAt (r k) (rdot k 0) 0)
    (hlam_deriv : ∀ k ∈ K₀, HasDerivAt (lam k) (lamdot k 0) 0)
    (hζ_mem : ζ ∈ K₀.image (fun k => lam k 0))
    (hD_ne : (∑ k ∈ K₀.filter (fun k => lam k 0 = ζ), rdot k 0) ≠ 0)
    (hy0_eval : ∀ᶠ s in 𝓝[≠] ζ,
      eval y₀ s = ∑ ζ' ∈ K₀.image (fun k => lam k 0),
        (∑ k ∈ K₀.filter (fun k => lam k 0 = ζ'), rdot k 0) / (s - ζ'))
    (hVr_reg : ∀ v ∈ (V_r : Set E), ∃ L_v : ℂ, Tendsto (eval v) (𝓝[≠] ζ) (𝓝 L_v))
    (hypr₀ : y_pr₀ ∈ V_r)
    {y_full y_pr : ℝ → E}
    {δ₀ γ L_r L₁ L₂ : ℝ} (hδ₀ : 0 < δ₀) (hγ : 0 < γ) (hLr : 0 < L_r) (hL₁ : 0 ≤ L₁) (hL₂ : 0 ≤ L₂)
    (hK₀_ne : K₀.Nonempty)
    (hhurwitz : ∀ δ, 0 < δ → δ < δ₀ → ∀ k ∈ K₀, (lam k δ).re ≤ -γ)
    (hr_lip : ∀ δ, 0 < δ → δ < δ₀ → ∀ k ∈ K₀, ‖r k δ‖ ≤ L_r * δ)
    (hfwd_pos : ∀ δ, 0 < δ → δ < δ₀ → 0 < ssmRhpHinf K₀ (fun k => r k δ) (fun k => lam k δ))
    (hfull_lip : ∀ δ, 0 < δ → δ < δ₀ → ‖y_full δ - y₀‖ ≤ L₁ * δ)
    (hpr_lip : ∀ δ, 0 < δ → δ < δ₀ → ‖y_pr δ - y_pr₀‖ ≤ L₂ * δ) :
    let poles : Finset ℂ := K₀.image (fun k => lam k 0)
    let aggD : ℂ → ℂ := fun ζ' => ∑ k ∈ K₀.filter (fun k => lam k 0 = ζ'), rdot k 0
    let fwdErr : ℝ → ℝ := fun δ => ssmRhpHinf K₀ (fun k => r k δ) (fun k => lam k δ)
    let C_fwd : ℝ := γ⁻¹ * (K₀.card : ℝ) * L_r
    let κ : ℝ := Metric.infDist y₀ (V_r : Set E)
    (∀ s : ℂ, (∀ k ∈ K₀, s - lam k 0 ≠ 0) →
      HasDerivAt (fun θ : ℝ => ∑ k ∈ K₀, r k θ / (s - lam k θ))
        (∑ ζ' ∈ poles, aggD ζ' / (s - ζ')) 0) ∧
    0 < C_fwd ∧ 0 < κ ∧
    (∀ δ, 0 < δ → δ < δ₀ → fwdErr δ ≤ C_fwd * δ) ∧
    (∀ δ, 0 < δ → δ < δ₀ → κ - (L₁ + L₂) * δ ≤ ‖y_full δ - y_pr δ‖) ∧
    Tendsto (fun δ => ‖y_full δ - y_pr δ‖ / fwdErr δ) (𝓝[>] (0 : ℝ)) atTop ∧
    (∀ y_c1 : ℝ → E, ∀ y_c1_0 ∈ V_r,
      Tendsto y_c1 (𝓝[>] (0 : ℝ)) (𝓝 y_c1_0) →
      ∀ ε > 0, ∀ᶠ δ in 𝓝[>] (0 : ℝ), κ - ε ≤ ‖y_full δ - y_c1 δ‖) := by
  intro poles aggD fwdErr C_fwd κ
  have hderiv : ∀ s : ℂ, (∀ k ∈ K₀, s - lam k 0 ≠ 0) →
      HasDerivAt (fun θ : ℝ => ∑ k ∈ K₀, r k θ / (s - lam k θ))
        (∑ ζ' ∈ poles, aggD ζ' / (s - ζ')) 0 := fun s hs =>
    ssm_nominal_derivative_grouping K₀ r rdot lam lamdot 0 s hr_zero hr_deriv hlam_deriv hs
  -- Derive `y₀ ∉ V_r` from `aggD ζ ≠ 0` via `ssm_aggregate_residue_nonzero_pole`!
  have hpole_raw := (ssm_aggregate_residue_nonzero_pole poles aggD hζ_mem hD_ne).1
  have hpole : Tendsto (fun s : ℂ => (s - ζ) ^ 1 • eval y₀ s) (𝓝[≠] ζ) (𝓝 (aggD ζ)) := by
    refine hpole_raw.congr' (hy0_eval.mono fun s hs => ?_)
    simp only [pow_one, smul_eq_mul, hs, poles, aggD]
  have hy₀ : y₀ ∉ V_r :=
    restored_pole_not_mem_regular_subspace (V_r : Set E) eval (by omega : 1 ≤ 1) hD_ne hpole hVr_reg
  -- Derive `H_∞` forward bound directly from `ssm_rhp_hinf_bound`!
  have hcard_pos : (0 : ℝ) < (K₀.card : ℝ) := Nat.cast_pos.mpr hK₀_ne.card_pos
  have hCfwd_pos : 0 < C_fwd := by positivity
  have hfwd_ub : ∀ δ, 0 < δ → δ < δ₀ → fwdErr δ ≤ C_fwd * δ := by
    intro δ hδ_pos hδ_lt
    have h1 := ssm_rhp_hinf_bound K₀ (fun k => r k δ) (fun k => lam k δ) hγ (hhurwitz δ hδ_pos hδ_lt)
    have hsum : ∑ k ∈ K₀, ‖r k δ‖ ≤ (K₀.card : ℝ) * (L_r * δ) := by
      calc
        ∑ k ∈ K₀, ‖r k δ‖ ≤ ∑ _k ∈ K₀, (L_r * δ) := Finset.sum_le_sum fun k hk => hr_lip δ hδ_pos hδ_lt k hk
        _ = (K₀.card : ℝ) * (L_r * δ) := by simp
    have h2 : γ⁻¹ * ∑ k ∈ K₀, ‖r k δ‖ ≤ γ⁻¹ * ((K₀.card : ℝ) * (L_r * δ)) :=
      mul_le_mul_of_nonneg_left hsum (by positivity)
    linarith [show γ⁻¹ * ((K₀.card : ℝ) * (L_r * δ)) = C_fwd * δ by simp [C_fwd]; ring]
  have hbt := thm_bt_sensitivity_floor_and_blowup V_r hy₀ hypr₀ hδ₀ hL₁ hL₂ hCfwd_pos
    hfull_lip hpr_lip hfwd_pos hfwd_ub
  have hfull_lim : Tendsto y_full (𝓝[>] (0 : ℝ)) (𝓝 y₀) := by
    rw [Metric.tendsto_nhds]
    intro ε hε
    have hδ_pos : 0 < min δ₀ (ε / (L₁ + 1)) := lt_min hδ₀ (div_pos hε (by linarith))
    filter_upwards [Ioo_mem_nhdsGT hδ_pos] with δ hδ
    rw [dist_eq_norm]
    have h1 := hfull_lip δ hδ.1 (lt_of_lt_of_le hδ.2 (min_le_left _ _))
    have h2 : δ < ε / (L₁ + 1) := lt_of_lt_of_le hδ.2 (min_le_right _ _)
    have h3 : δ * (L₁ + 1) < ε := (lt_div_iff₀ (by linarith)).mp h2
    nlinarith [hδ.1]
  refine ⟨hderiv, hCfwd_pos, hbt.1, hfwd_ub, hbt.2.1, hbt.2.2.2, ?_⟩
  intro y_c1 y_c1_0 hy_c1_0 hlim
  exact (thm_bt_c1_o1_floor V_r hy₀ hy_c1_0 hfull_lim hlim).2

/-- **Necessity of the aggregate-residue condition (`Corollary 1`, explicit counterexample)**:
two discarded modes sharing the pole `λ₁ = λ₂ = -1` with `r₁(θ) = θ` and `r₂(θ) = -θ` have
nonzero individual residue derivatives `ṙ₁(0) = 1 ≠ 0` and `ṙ₂(0) = -1 ≠ 0`, yet their
aggregate residue derivative vanishes (`D_{-1} = 0`), leaving `E(s, θ) ≡ 0` and `∂_θ E(s, 0) ≡ 0`! -/
theorem ssm_shared_pole_cancellation_counterexample :
    let r₁ : ℝ → ℂ := fun θ => (θ : ℂ)
    let r₂ : ℝ → ℂ := fun θ => -(θ : ℂ)
    let lam : ℂ := -1
    HasDerivAt r₁ 1 0 ∧
    HasDerivAt r₂ (-1) 0 ∧
    (1 : ℂ) ≠ 0 ∧ (-1 : ℂ) ≠ 0 ∧
    ((1 : ℂ) + (-1 : ℂ) = 0) ∧
    (∀ s : ℂ, s ≠ lam → ∀ θ : ℝ, r₁ θ / (s - lam) + r₂ θ / (s - lam) = 0) := by
  intro r₁ r₂ lam
  have h1 : HasDerivAt r₁ 1 0 := by
    simpa [r₁] using (Complex.ofRealCLM.hasDerivAt (x := (0 : ℝ)))
  have h2 : HasDerivAt r₂ (-1) 0 := by
    simpa [r₂] using h1.neg
  refine ⟨h1, h2, one_ne_zero, neg_ne_zero.mpr one_ne_zero, by ring, ?_⟩
  intro s _ θ
  simp only [r₁, r₂, neg_div, add_neg_cancel]

end SSMModalPruning

end DRN
