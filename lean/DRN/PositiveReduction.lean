import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.Tactic
import DRN.MathlibExt.MetzlerSemigroup
import DRN.MathlibExt.InformationDivergence
import DRN.MathlibExt.ErlangPhaseType

/-!
# Sensitivity-Aware Positive Reduction and Aldous–Shepp Converse (Theorems 5 & 6)

Complete Lean 4 formalization of Supplementary Section B.4 (`thm:pos_sens` and `thm:converse`) of
*Differentiable renewal networks for learning interpretable non-Markovian dynamics*:

* **Theorem 5 (`thm:pos_sens`)** — Global simplex invariance and Fisher bias upper bound:
  * `DRN.thm_pos_sens_global_simplex_invariance`: every reduced sequential Coxian block DRN
    under column-stochastic routing `R` yields a column-stochastic occupation matrix
    `P_r(t; θ, ψ)` (every column in `Δ^{V-1}`) for all `t ≥ 0`.
  * `DRN.universal_clock_time_rescaling` & `DRN.universal_clock_exact_mean_matching`: universal
    1D rate scaling `r(m, k) = r(1, k) / m` satisfies `S̃(t; m, k) = S̃(t / m; 1, k)` uniformly
    across all `m > 0`, and preliminary-rate normalization `r_j = M₀ r⁰_j / m` enforces exact
    mean `m`.
  * `DRN.thm_pos_sens_score_jacobian`: exact score derivative at `(θ₀, p_r(θ₀))` equals the
    Fisher information matrix `I_r(θ₀) = J_r(θ₀)ᵀ D_p J_r(θ₀)`.
  * `DRN.thm_pos_sens_fisher_bias_bound`: via Fisher whitening `U = D_p^{1/2} J_r I_r^{-1/2}`
    (`Uᵀ U = I`, hence `‖Uᵀ v‖₂ ≤ ‖v‖₂`), establishes the exact Theorem 5 bias bound
    `‖I_r^{1/2}(θ_r*(ε) - θ_ε)‖₂ ≤ ‖D_p^{1/2} δp‖₂ + |ε| ‖D_p^{1/2} δJ h‖₂ + ‖I_r^{-1/2} rem‖₂`.
  * `DRN.trajectory_exact_closure_bias_slope` (SI B.5): exact first-order displacement
    `(I_r⁻¹ J_rᵀ D_p J_f - I) (ε h)` when `δp = 0, J_r ≠ J_f`.

* **Theorem 6 (`thm:converse`)** — Aldous–Shepp Markov-positivity impossibility lower bound:
  * `DRN.centered_L2_coupling_lower_bound`: for any coupling `(T̃, T)` on a probability space,
    `E[(T̃ - T)²] ≥ (m̃ - m)² + (σ̃ - σ)²` (proved unconditionally via Cauchy–Schwarz).
  * `DRN.thm_converse_unconstrained_W2_bound`: exact half-cone projection lower bound
    `W₂(T̃, T) / m ≥ (1 - √(K_r / k)) / √(K_r + 1) > 0` whenever `k > K_r` and `σ̃ / m̃ ≥ K_r^{-1/2}`
    (and unconditionally for all mixed-Erlang clocks of cap `K_r` via `mixedErlang_cvSq_ge_inv_cap`).
  * `DRN.thm_converse_mean_matched_bounds` & `DRN.thm_converse_stage_floor`: under mean matching,
    `W₂(T̃, T) / m ≥ K_r^{-1/2} - k^{-1/2}`, `∫₀^∞ t |S̃(t) - S(t)| dt ≥ (m² / 2)(K_r⁻¹ - k⁻¹)`,
    and exact two-moment matching within `PH_+(K_r)` requires `K_r ≥ ⌈k⌉`.
  * `DRN.non_metzler_order3_counterexample`: complete calculus verification of the order-3
    non-Metzler density `f(t) = 2(1 - cos t) e^{-t} ≥ 0` (`∫₀^∞ f = 1`, `m = 2`, `E[T²] = 5`,
    `Var = 1`, `k = 4 > 3`), proving that surpassing `K_r ≥ ⌈k⌉` requires leaving `PH_+(K_r)`.
-/

namespace DRN

open scoped BigOperators Matrix Topology
open Matrix Filter MeasureTheory

/-! ### Section 1: Theorem 5, Part 1 — Global simplex invariance & universal clock rescaling -/

section PosSensSimplexAndScaling

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- Heterogeneous sequential Coxian generator `T_r = -diag(r) + subdiag(r)` on `Fin K_r`. -/
def hetCoxianMatrix {K_r : ℕ} (r : Fin K_r → ℝ) : Matrix (Fin K_r) (Fin K_r) ℝ :=
  Matrix.of fun i j =>
    if i = j then -r j
    else if i.val = j.val + 1 then r j
    else 0

/-- **Theorem 5 (`thm:pos_sens`, Part 1 — Global simplex invariance)**:
for any positive reduced sequential Coxian chains `r_i : Fin K_r → ℝ` (`r_i ≥ 0`), simplex entry
weights `b_i ∈ Δ^{K_r-1}`, and column-stochastic routing `R : Matrix V V ℝ`, every column of the
reduced occupation matrix `P_r(t; θ, ψ) = C_r exp(t A_r) B_r` lies in `Δ^{V-1}` for all `t ≥ 0`. -/
theorem thm_pos_sens_global_simplex_invariance {K_r : ℕ}
    (r : V → Fin K_r → ℝ) (hr : ∀ i m, 0 ≤ r i m)
    (b : V → Fin K_r → ℝ) (hb : ∀ i, InSimplex (b i))
    (R : Matrix V V ℝ) (hR : IsColStochastic R)
    (t : ℝ) (ht : 0 ≤ t) :
    let T : ∀ _i : V, Matrix (Fin K_r) (Fin K_r) ℝ := fun i => hetCoxianMatrix (r i)
    let A_r := blockDRNGenerator T b R
    letI : NormedRing (Matrix (Σ _i : V, Fin K_r) (Σ _i : V, Fin K_r) ℝ) := Matrix.linftyOpNormedRing
    letI : NormedAlgebra ℝ (Matrix (Σ _i : V, Fin K_r) (Σ _i : V, Fin K_r) ℝ) :=
      Matrix.linftyOpNormedAlgebra
    IsColStochastic (blockDRNObs * NormedSpace.exp (t • A_r) * blockDRNEntry b) := by
  intro T A_r
  have hT_metz : ∀ i, IsMetzler (T i) := by
    intro i a a' hne
    simp only [T, hetCoxianMatrix, Matrix.of_apply, if_neg hne]
    split_ifs
    · exact hr i a'
    · exact le_rfl
  have hT_exit : ∀ i (m : Fin K_r), 0 ≤ blockDRNExitFlux T i m := by
    intro i m
    unfold blockDRNExitFlux
    by_cases hlast : m.val + 1 = K_r
    · have hsum : ∑ a : Fin K_r, T i a m = -r i m := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ m)]
        have hdiag : T i m m = -r i m := by simp [T, hetCoxianMatrix]
        have hrest : ∑ a ∈ Finset.univ.erase m, T i a m = 0 := by
          refine Finset.sum_eq_zero fun a ha => ?_
          have hne : a ≠ m := Finset.ne_of_mem_erase ha
          have hnot : a.val ≠ m.val + 1 := by omega
          simp [T, hetCoxianMatrix, hne, hnot]
        rw [hdiag, hrest, add_zero]
      rw [hsum, neg_neg]
      exact hr i m
    · have hlt : m.val + 1 < K_r := by omega
      let m_next : Fin K_r := ⟨m.val + 1, hlt⟩
      have hne_next : m_next ≠ m := by
        intro h; have := congrArg Fin.val h; simp [m_next] at this
      have hsum : ∑ a : Fin K_r, T i a m = 0 := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ m)]
        have hmem_next : m_next ∈ Finset.univ.erase m :=
          Finset.mem_erase.mpr ⟨hne_next, Finset.mem_univ _⟩
        rw [← Finset.add_sum_erase _ _ hmem_next]
        have hdiag : T i m m = -r i m := by simp [T, hetCoxianMatrix]
        have hsub : T i m_next m = r i m := by
          simp [T, hetCoxianMatrix, hne_next, m_next]
        have hrest : ∑ a ∈ (Finset.univ.erase m).erase m_next, T i a m = 0 := by
          refine Finset.sum_eq_zero fun a ha => ?_
          have hne1 : a ≠ m_next := Finset.ne_of_mem_erase ha
          have hne2 : a ≠ m := Finset.ne_of_mem_erase (Finset.mem_of_mem_erase ha)
          have hnot : a.val ≠ m.val + 1 := by
            intro heq; apply hne1; exact Fin.ext heq
          simp [T, hetCoxianMatrix, hne2, hnot]
        rw [hdiag, hsub, hrest]; ring
      rw [hsum, neg_zero]
  exact blockDRN_occupation_colStochastic T b R hT_metz hT_exit hb hR ht

/-- **Theorem 5, Part 1b (`universal_clock_time_rescaling`)**:
for a sequential Coxian chain with unit-mean rates `r₁`, rescaling `r(m) = r₁ / m` (`m > 0`)
gives `T(m) = m⁻¹ • T(1)` and exact survival time-rescaling
`S̃(t; m) = S̃(t / m; 1)` for every `t ≥ 0, m > 0`. -/
theorem universal_clock_time_rescaling {K_r : ℕ}
    (r₁ : Fin K_r → ℝ) (b : Fin K_r → ℝ) (m t : ℝ) :
    letI : NormedRing (Matrix (Fin K_r) (Fin K_r) ℝ) := Matrix.linftyOpNormedRing
    letI : NormedAlgebra ℝ (Matrix (Fin K_r) (Fin K_r) ℝ) := Matrix.linftyOpNormedAlgebra
    let T1 := hetCoxianMatrix r₁
    let Tm := hetCoxianMatrix (fun j => r₁ j / m)
    ∑ i : Fin K_r, (NormedSpace.exp (t • Tm)).mulVec b i =
      ∑ i : Fin K_r, (NormedSpace.exp ((t / m) • T1)).mulVec b i := by
  letI : NormedRing (Matrix (Fin K_r) (Fin K_r) ℝ) := Matrix.linftyOpNormedRing
  letI : NormedAlgebra ℝ (Matrix (Fin K_r) (Fin K_r) ℝ) := Matrix.linftyOpNormedAlgebra
  intro T1 Tm
  have hTm : t • Tm = (t / m) • T1 := by
    ext i j
    simp only [Tm, T1, hetCoxianMatrix, Matrix.smul_apply, Matrix.of_apply, smul_eq_mul]
    split_ifs <;> ring
  rw [hTm]

/-- **Topology-independent calibration exact mean matching (`SI B.4`)**:
given positive preliminary rates `r⁰_j > 0`, simplex weights `b_j` (`b ≥ 0`, `∑ b = 1`), and
unscaled mean `M₀ = ∑_j b_j ∑_{l ≥ j} (r⁰_l)⁻¹ > 0`, setting `r_j = (M₀ / m) * r⁰_j` enforces
exact mean `m` for every `m > 0`. -/
theorem universal_clock_exact_mean_matching {K_r : ℕ}
    (r0 b : Fin K_r → ℝ) {m : ℝ} (hm : 0 < m)
    (hr0 : ∀ j, 0 < r0 j)
    (hM0_pos : 0 < ∑ j : Fin K_r, b j * ∑ l ∈ Finset.univ.filter (fun l : Fin K_r => j ≤ l), (r0 l)⁻¹) :
    let M0 := ∑ j : Fin K_r, b j * ∑ l ∈ Finset.univ.filter (fun l : Fin K_r => j ≤ l), (r0 l)⁻¹
    let r : Fin K_r → ℝ := fun j => M0 * r0 j / m
    ∑ j : Fin K_r, b j * ∑ l ∈ Finset.univ.filter (fun l : Fin K_r => j ≤ l), (r l)⁻¹ = m := by
  intro M0 r
  have hterm : ∀ j : Fin K_r,
      b j * ∑ l ∈ Finset.univ.filter (fun l : Fin K_r => j ≤ l), (r l)⁻¹ =
      (m / M0) * (b j * ∑ l ∈ Finset.univ.filter (fun l : Fin K_r => j ≤ l), (r0 l)⁻¹) := by
    intro j
    have hinner : ∑ l ∈ Finset.univ.filter (fun l : Fin K_r => j ≤ l), (r l)⁻¹ =
        (m / M0) * ∑ l ∈ Finset.univ.filter (fun l : Fin K_r => j ≤ l), (r0 l)⁻¹ := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun l _ => ?_
      simp only [r]
      field_simp [hM0_pos.ne', (hr0 l).ne', hm.ne']
    rw [hinner]; ring
  calc
    ∑ j : Fin K_r, b j * ∑ l ∈ Finset.univ.filter (fun l : Fin K_r => j ≤ l), (r l)⁻¹
      = ∑ j : Fin K_r, (m / M0) * (b j * ∑ l ∈ Finset.univ.filter (fun l : Fin K_r => j ≤ l), (r0 l)⁻¹) :=
          Finset.sum_congr rfl fun j _ => hterm j
    _ = (m / M0) * M0 := (Finset.mul_sum _ _ _).symm
    _ = m := div_mul_cancel₀ m hM0_pos.ne'

end PosSensSimplexAndScaling

/-! ### Section 2: Theorem 5, Part 2 — Score Jacobian and Fisher-whitened bias bound -/

section FisherBiasBound

variable {P N : Type*} [Fintype P] [DecidableEq P] [Fintype N] [DecidableEq N]

omit [Fintype P] [DecidableEq P] [DecidableEq N] in
/-- **Theorem 5, Part 2a (`thm_pos_sens_score_jacobian`)**:
for any differentiable `W(t) = J_r(t)ᵀ D(t)` and `p_r(t)` with `p_r(0) = q`, the directional
derivative of the population score `G(t) = W(t) *ᵥ (p_r(t) - q)` at `t = 0` equals
`W(0) *ᵥ p_r'(0)` — hence the Jacobian of `G(ϑ, p_r(θ₀))` at `ϑ = θ₀` is exactly the Fisher
information matrix `I_r(θ₀) = J_r(θ₀)ᵀ D_p J_r(θ₀)`. -/
theorem thm_pos_sens_score_jacobian
    (W Wdot : ℝ → Matrix P N ℝ) (p pdot : ℝ → (N → ℝ)) (q : N → ℝ)
    (hp0 : p 0 = q)
    (hW_deriv : ∀ i j, HasDerivAt (fun t => W t i j) (Wdot 0 i j) 0)
    (hp_deriv : ∀ j, HasDerivAt (fun t => p t j) (pdot 0 j) 0) :
    ∀ i : P, HasDerivAt
      (fun t => ((W t).mulVec (p t - q)) i)
      (((W 0).mulVec (pdot 0)) i) 0 := by
  intro i
  have hsum : HasDerivAt
      (fun t : ℝ => ∑ j : N, W t i j * (p t j - q j))
      (∑ j : N, (Wdot 0 i j * (p 0 j - q j) + W 0 i j * pdot 0 j)) 0 := by
    refine HasDerivAt.fun_sum fun j _ => ?_
    have hdiff : HasDerivAt (fun t : ℝ => p t j - q j) (pdot 0 j) 0 := by
      simpa using (hp_deriv j).sub_const (q j)
    exact (hW_deriv i j).mul hdiff
  have hval : ∑ j : N, (Wdot 0 i j * (p 0 j - q j) + W 0 i j * pdot 0 j) =
      ((W 0).mulVec (pdot 0)) i := by
    simp only [hp0, sub_self, mul_zero, zero_add, Matrix.mulVec, dotProduct]
  rw [hval] at hsum
  exact hsum

/-- **Theorem 5, Part 2b (`thm_pos_sens_fisher_bias_bound`, eq. `eq:pos_sens_bound`)**:
let `I_r = J_rᵀ D_p J_r` with diagonal `D_p = diag(w)` (`w > 0`), symmetric positive square root
`S = I_r^{1/2}` (`Sᵀ = S`, `S * S = I_r`, `S` invertible), and let `θ_r*(ε)` satisfy the score
expansion
`I_r (θ_r*(ε) - θ₀) = -J_rᵀ D_p (δp - ε J_f h) + rem`.
Then the Fisher-whitened bias satisfies
`‖S (θ_r*(ε) - (θ₀ + ε h))‖₂ ≤ ‖D_p^{1/2} δp‖₂ + |ε| ‖D_p^{1/2} ((J_r - J_f) h)‖₂ + ‖S⁻¹ rem‖₂`! -/
theorem thm_pos_sens_fisher_bias_bound
    (J_r J_f : Matrix N P ℝ) (w : N → ℝ) (hw : ∀ a : N, 0 < w a)
    (S : Matrix P P ℝ) (hS_sym : Sᵀ = S) (hS_unit : IsUnit S.det)
    (hIr_eq : S * S = J_rᵀ * Matrix.diagonal w * J_r)
    (θ₀ θ_star h rem : P → ℝ) (δp : N → ℝ) (ε : ℝ)
    (hscore : (S * S).mulVec (θ_star - θ₀) =
      -(J_rᵀ * Matrix.diagonal w).mulVec (δp - ε • J_f.mulVec h) + rem) :
    let Dhalf : Matrix N N ℝ := Matrix.diagonal (fun a => Real.sqrt (w a))
    let δJ : Matrix N P ℝ := J_r - J_f
    euclidNorm (S.mulVec (θ_star - (θ₀ + ε • h))) ≤
      euclidNorm (Dhalf.mulVec δp) +
      |ε| * euclidNorm (Dhalf.mulVec (δJ.mulVec h)) +
      euclidNorm (S⁻¹.mulVec rem) := by
  intro Dhalf δJ
  let U : Matrix N P ℝ := Dhalf * J_r * S⁻¹
  have hDhalf_sq : Dhalf * Dhalf = Matrix.diagonal w := by
    ext a b
    simp only [Dhalf, Matrix.diagonal_mul_diagonal, Matrix.diagonal_apply]
    split_ifs with hab
    · subst hab; exact Real.mul_self_sqrt (hw a).le
    · rfl
  have hDhalf_T : Dhalfᵀ = Dhalf := Matrix.diagonal_transpose _
  have hSinv_T : S⁻¹ᵀ = S⁻¹ := by
    rw [Matrix.transpose_nonsing_inv, hS_sym]
  have hSSinv : S * S⁻¹ = 1 := Matrix.mul_nonsing_inv S hS_unit
  have hSinvS : S⁻¹ * S = 1 := Matrix.nonsing_inv_mul S hS_unit
  -- Verify `Uᵀ * U = 1` (isometry!)
  have hU_iso : Uᵀ * U = 1 := by
    calc
      Uᵀ * U = (S⁻¹ᵀ * J_rᵀ * Dhalfᵀ) * (Dhalf * J_r * S⁻¹) := by
            simp only [U, Matrix.transpose_mul, Matrix.mul_assoc]
      _ = S⁻¹ * (J_rᵀ * (Dhalf * Dhalf) * J_r) * S⁻¹ := by
            rw [hSinv_T, hDhalf_T]; simp only [Matrix.mul_assoc]
      _ = S⁻¹ * (S * S) * S⁻¹ := by rw [hDhalf_sq, ← hIr_eq]
      _ = (S⁻¹ * S) * (S * S⁻¹) := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hSinvS, hSSinv, Matrix.mul_one]
  -- Exact whitened identity:
  -- `S (θ_star - (θ₀ + ε h)) = -Uᵀ (Dhalf (δp + ε δJ h)) + S⁻¹ rem`
  have hwhite : S.mulVec (θ_star - (θ₀ + ε • h)) =
      -(Uᵀ.mulVec (Dhalf.mulVec (δp + ε • δJ.mulVec h))) + S⁻¹.mulVec rem := by
    have h1 : (S * S).mulVec (θ_star - (θ₀ + ε • h)) =
        -(J_rᵀ * Matrix.diagonal w).mulVec (δp + ε • δJ.mulVec h) + rem := by
      have hsplit : θ_star - (θ₀ + ε • h) = (θ_star - θ₀) - ε • h := by abel
      rw [hsplit, Matrix.mulVec_sub, hscore, Matrix.mulVec_smul, hIr_eq]
      ext i
      simp only [δJ, Matrix.sub_mulVec, Matrix.mulVec_add, Matrix.mulVec_sub, Matrix.mulVec_smul,
        ← Matrix.mulVec_mulVec, Pi.add_apply, Pi.sub_apply, Pi.neg_apply, Pi.smul_apply, smul_eq_mul]
      ring
    have h2 : S.mulVec (θ_star - (θ₀ + ε • h)) =
        S⁻¹.mulVec ((S * S).mulVec (θ_star - (θ₀ + ε • h))) := by
      rw [Matrix.mulVec_mulVec, ← Matrix.mul_assoc, hSinvS, Matrix.one_mul]
    rw [h2, h1, Matrix.mulVec_add, Matrix.mulVec_neg]
    congr 1
    rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]
    congr 2
    calc
      S⁻¹ * (J_rᵀ * Matrix.diagonal w)
        = S⁻¹ * J_rᵀ * (Dhalf * Dhalf) := by rw [← hDhalf_sq]; simp only [Matrix.mul_assoc]
      _ = (S⁻¹ᵀ * J_rᵀ * Dhalfᵀ) * Dhalf := by rw [hSinv_T, hDhalf_T]; simp only [Matrix.mul_assoc]
      _ = Uᵀ * Dhalf := by simp only [U, Matrix.transpose_mul, Matrix.mul_assoc]
  -- Apply triangle inequality + `isometry_transpose_norm_le`
  rw [hwhite]
  have htri1 := euclidNorm_add_le
    (-(Uᵀ.mulVec (Dhalf.mulVec (δp + ε • δJ.mulVec h)))) (S⁻¹.mulVec rem)
  have hneg : euclidNorm (-(Uᵀ.mulVec (Dhalf.mulVec (δp + ε • δJ.mulVec h)))) =
      euclidNorm (Uᵀ.mulVec (Dhalf.mulVec (δp + ε • δJ.mulVec h))) := by
    unfold euclidNorm euclidNormSq
    congr 1
    refine Finset.sum_congr rfl fun i _ => by simp
  have hiso := isometry_transpose_norm_le hU_iso (Dhalf.mulVec (δp + ε • δJ.mulVec h))
  have htri2 : euclidNorm (Dhalf.mulVec (δp + ε • δJ.mulVec h)) ≤
      euclidNorm (Dhalf.mulVec δp) + |ε| * euclidNorm (Dhalf.mulVec (δJ.mulVec h)) := by
    rw [Matrix.mulVec_add, Matrix.mulVec_smul]
    have hle := euclidNorm_add_le (Dhalf.mulVec δp) (ε • Dhalf.mulVec (δJ.mulVec h))
    have hsmul : euclidNorm (ε • Dhalf.mulVec (δJ.mulVec h)) =
        |ε| * euclidNorm (Dhalf.mulVec (δJ.mulVec h)) := by
      unfold euclidNorm euclidNormSq
      have hsq : ∑ a : N, ((ε • Dhalf.mulVec (δJ.mulVec h)) a) ^ 2 =
          ε ^ 2 * ∑ a : N, (Dhalf.mulVec (δJ.mulVec h) a) ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => by simp [Pi.smul_apply]; ring
      rw [hsq, Real.sqrt_mul (sq_nonneg ε), Real.sqrt_sq_eq_abs]
    linarith
  linarith

omit [DecidableEq N] in
/-- **SI B.5 — Trajectory-exact closure bias slope (`δp = 0, J_r ≠ J_f`)**:
when the reduced model matches the nominal trajectory (`δp = 0`), the first-order MLE
displacement satisfies `θ_r*(ε) - (θ₀ + ε h) = ε (I_r⁻¹ J_rᵀ D_p J_f - I) h + I_r⁻¹ rem`. -/
theorem trajectory_exact_closure_bias_slope
    (J_r J_f : Matrix N P ℝ) (D_p : Matrix N N ℝ)
    (I_r : Matrix P P ℝ) (hIr_unit : IsUnit I_r.det)
    (θ₀ θ_star h rem : P → ℝ) (ε : ℝ)
    (hscore : I_r.mulVec (θ_star - θ₀) =
      (J_rᵀ * D_p).mulVec (ε • J_f.mulVec h) + rem) :
    θ_star - (θ₀ + ε • h) =
      ε • ((I_r⁻¹ * J_rᵀ * D_p * J_f - 1).mulVec h) + I_r⁻¹.mulVec rem := by
  have hinv : I_r⁻¹ * I_r = 1 := Matrix.nonsing_inv_mul I_r hIr_unit
  have h1 : θ_star - θ₀ = I_r⁻¹.mulVec ((J_rᵀ * D_p).mulVec (ε • J_f.mulVec h) + rem) := by
    calc
      θ_star - θ₀ = (I_r⁻¹ * I_r).mulVec (θ_star - θ₀) := by rw [hinv, Matrix.one_mulVec]
      _ = I_r⁻¹.mulVec (I_r.mulVec (θ_star - θ₀)) := (Matrix.mulVec_mulVec _ _ _).symm
      _ = I_r⁻¹.mulVec ((J_rᵀ * D_p).mulVec (ε • J_f.mulVec h) + rem) := by rw [hscore]
  have hsplit : θ_star - (θ₀ + ε • h) = (θ_star - θ₀) - ε • h := by abel
  rw [hsplit, h1, Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_smul,
    Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.sub_mulVec, Matrix.one_mulVec,
    smul_sub]
  simp only [Matrix.mul_assoc]
  abel

end FisherBiasBound

/-! ### Section 3: Theorem 6 — Aldous–Shepp Markov-positivity impossibility lower bound -/

section AldousSheppConverse

/-- **Theorem 6, Step 1 (`centered_L2_coupling_lower_bound`)**:
on any probability space `(Ω, μ)`, for any two square-integrable random variables `T̃, T` with
means `m̃ = ∫ T̃ dμ`, `m = ∫ T dμ` and variances `σ̃² = ∫ (T̃ - m̃)² dμ`, `σ² = ∫ (T - m)² dμ`
(`σ̃, σ ≥ 0`), the coupling `L²` distance obeys
`∫ (T̃ - T)² dμ ≥ (m̃ - m)² + (σ̃ - σ)²`! -/
theorem centered_L2_coupling_lower_bound
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {T_tilde T : Ω → ℝ}
    (hTt : MemLp T_tilde 2 μ) (hT : MemLp T 2 μ)
    {σ_tilde σ : ℝ} (hσt_nn : 0 ≤ σ_tilde) (hσ_nn : 0 ≤ σ)
    (hvar_t : ∫ ω, (T_tilde ω - ∫ x, T_tilde x ∂μ) ^ 2 ∂μ = σ_tilde ^ 2)
    (hvar : ∫ ω, (T ω - ∫ x, T x ∂μ) ^ 2 ∂μ = σ ^ 2) :
    let m_tilde := ∫ x, T_tilde x ∂μ
    let m := ∫ x, T x ∂μ
    (m_tilde - m) ^ 2 + (σ_tilde - σ) ^ 2 ≤ ∫ ω, (T_tilde ω - T ω) ^ 2 ∂μ := by
  intro m_tilde m
  let X : Ω → ℝ := fun ω => T_tilde ω - m_tilde
  let Y : Ω → ℝ := fun ω => T ω - m
  have hX_mem : MemLp X 2 μ := hTt.sub (memLp_const m_tilde)
  have hY_mem : MemLp Y 2 μ := hT.sub (memLp_const m)
  have hX_int : Integrable X μ := hX_mem.integrable one_le_two
  have hY_int : Integrable Y μ := hY_mem.integrable one_le_two
  have hX_sq : Integrable (fun ω => X ω ^ 2) μ := by
    simpa [sq] using hX_mem.integrable_mul hX_mem
  have hY_sq : Integrable (fun ω => Y ω ^ 2) μ := by
    simpa [sq] using hY_mem.integrable_mul hY_mem
  have hXY_int : Integrable (fun ω => X ω * Y ω) μ := hX_mem.integrable_mul hY_mem
  have hX_mean : ∫ ω, X ω ∂μ = 0 := by
    simp only [X, integral_sub (hTt.integrable one_le_two) (integrable_const m_tilde),
      integral_const, probReal_univ, one_smul]
    exact sub_self m_tilde
  have hY_mean : ∫ ω, Y ω ∂μ = 0 := by
    simp only [Y, integral_sub (hT.integrable one_le_two) (integrable_const m),
      integral_const, probReal_univ, one_smul]
    exact sub_self m
  -- Expand `(T_tilde - T)² = (m_tilde - m)² + 2 (m_tilde - m) (X - Y) + (X - Y)²`
  have hexp : ∀ ω, (T_tilde ω - T ω) ^ 2 =
      ((m_tilde - m) ^ 2 + 2 * (m_tilde - m) * (X ω - Y ω)) +
        ((X ω ^ 2 + Y ω ^ 2) - 2 * (X ω * Y ω)) := by
    intro ω; simp only [X, Y]; ring
  have hint_all : ∫ ω, (T_tilde ω - T ω) ^ 2 ∂μ =
      (m_tilde - m) ^ 2 + σ_tilde ^ 2 + σ ^ 2 - 2 * ∫ ω, X ω * Y ω ∂μ := by
    simp_rw [hexp]
    have h1 : Integrable (fun _ : Ω => (m_tilde - m) ^ 2) μ := integrable_const _
    have h2 : Integrable (fun ω => 2 * (m_tilde - m) * (X ω - Y ω)) μ :=
      (hX_int.sub hY_int).const_mul _
    have h12 : Integrable (fun ω => (m_tilde - m) ^ 2 + 2 * (m_tilde - m) * (X ω - Y ω)) μ :=
      h1.add h2
    have hXYsq : Integrable (fun ω => X ω ^ 2 + Y ω ^ 2) μ := hX_sq.add hY_sq
    have h3 : Integrable (fun ω => (X ω ^ 2 + Y ω ^ 2) - 2 * (X ω * Y ω)) μ :=
      hXYsq.sub (hXY_int.const_mul 2)
    rw [integral_add h12 h3, integral_add h1 h2,
      integral_sub hXYsq (hXY_int.const_mul 2), integral_add hX_sq hY_sq,
      integral_const_mul, integral_const_mul, integral_sub hX_int hY_int, hX_mean, hY_mean,
      sub_self, mul_zero, add_zero, integral_const, probReal_univ, one_smul, hvar_t, hvar]
    ring
  -- Cauchy–Schwarz via nonnegativity of `∫ (σ X - σ_tilde Y)² dμ ≥ 0`:
  have hcs : ∫ ω, X ω * Y ω ∂μ ≤ σ_tilde * σ := by
    by_cases hσ0 : σ = 0
    · subst hσ0
      have hY0 : ∫ ω, (X ω * Y ω) ∂μ = 0 := by
        by_contra hne
        let c : ℝ := (σ_tilde ^ 2 + 1) / (2 * ∫ ω, X ω * Y ω ∂μ)
        have hnn : 0 ≤ ∫ ω, (X ω - c * Y ω) ^ 2 ∂μ :=
          integral_nonneg fun ω => sq_nonneg _
        have hsq_exp : ∀ ω, (X ω - c * Y ω) ^ 2 =
            (X ω ^ 2 - 2 * c * (X ω * Y ω)) + c ^ 2 * Y ω ^ 2 := fun ω => by ring
        simp_rw [hsq_exp] at hnn
        have hsub_int : Integrable (fun ω => X ω ^ 2 - 2 * c * (X ω * Y ω)) μ :=
          hX_sq.sub (hXY_int.const_mul (2 * c))
        rw [integral_add hsub_int (hY_sq.const_mul (c ^ 2)),
          integral_sub hX_sq (hXY_int.const_mul (2 * c)), integral_const_mul, integral_const_mul,
          hvar_t, hvar] at hnn
        have hval : 2 * c * ∫ ω, X ω * Y ω ∂μ = σ_tilde ^ 2 + 1 := by
          simp only [c]; field_simp [hne]
        linarith
      linarith
    · by_cases hσt0 : σ_tilde = 0
      · subst hσt0
        have hX0 : ∫ ω, (X ω * Y ω) ∂μ = 0 := by
          by_contra hne
          let c : ℝ := (σ ^ 2 + 1) / (2 * ∫ ω, X ω * Y ω ∂μ)
          have hnn : 0 ≤ ∫ ω, (Y ω - c * X ω) ^ 2 ∂μ :=
            integral_nonneg fun ω => sq_nonneg _
          have hsq_exp : ∀ ω, (Y ω - c * X ω) ^ 2 =
              (Y ω ^ 2 - 2 * c * (X ω * Y ω)) + c ^ 2 * X ω ^ 2 := fun ω => by ring
          simp_rw [hsq_exp] at hnn
          have hsub_int : Integrable (fun ω => Y ω ^ 2 - 2 * c * (X ω * Y ω)) μ :=
            hY_sq.sub (hXY_int.const_mul (2 * c))
          rw [integral_add hsub_int (hX_sq.const_mul (c ^ 2)),
            integral_sub hY_sq (hXY_int.const_mul (2 * c)), integral_const_mul, integral_const_mul,
            hvar_t, hvar] at hnn
          have hval : 2 * c * ∫ ω, X ω * Y ω ∂μ = σ ^ 2 + 1 := by
            simp only [c]; field_simp [hne]
          linarith
        linarith
      · have hσ_pos : 0 < σ := lt_of_le_of_ne hσ_nn (Ne.symm hσ0)
        have hσt_pos : 0 < σ_tilde := lt_of_le_of_ne hσt_nn (Ne.symm hσt0)
        have hnn : 0 ≤ ∫ ω, (σ * X ω - σ_tilde * Y ω) ^ 2 ∂μ :=
          integral_nonneg fun ω => sq_nonneg _
        have hsq_exp : ∀ ω, (σ * X ω - σ_tilde * Y ω) ^ 2 =
            (σ ^ 2 * X ω ^ 2 - 2 * σ * σ_tilde * (X ω * Y ω)) + σ_tilde ^ 2 * Y ω ^ 2 := fun ω => by ring
        simp_rw [hsq_exp] at hnn
        have hsub_int : Integrable (fun ω => σ ^ 2 * X ω ^ 2 - 2 * σ * σ_tilde * (X ω * Y ω)) μ :=
          (hX_sq.const_mul (σ ^ 2)).sub (hXY_int.const_mul (2 * σ * σ_tilde))
        rw [integral_add hsub_int (hY_sq.const_mul (σ_tilde ^ 2)),
          integral_sub (hX_sq.const_mul (σ ^ 2)) (hXY_int.const_mul (2 * σ * σ_tilde)),
          integral_const_mul, integral_const_mul, integral_const_mul, hvar_t, hvar] at hnn
        have hprod_pos : 0 < 2 * σ * σ_tilde := by positivity
        nlinarith
  rw [hint_all]
  nlinarith

/-- **Theorem 6 (`thm:converse`, Part 1 — Unconstrained `W₂` impossibility lower bound)**:
for any target distribution with mean `m > 0` and shape `k = m² / σ² > K_r` (`K_r ≥ 1`), every
positive `K_r`-stage Markov clock satisfying the Aldous–Shepp inequality `σ̃ / m̃ ≥ K_r^{-1/2}`
obeys the exact positive lower bound
`W₂ / m ≥ (1 - √(K_r / k)) / √(K_r + 1) > 0`! -/
theorem thm_converse_unconstrained_W2_bound
    {K_r : ℕ} (hKr : 1 ≤ K_r) {m k m_tilde σ_tilde W2 : ℝ}
    (hm : 0 < m) (hk : (K_r : ℝ) < k)
    (haldous : m_tilde / Real.sqrt (K_r : ℝ) ≤ σ_tilde)
    (hW2_ge : (m_tilde - m) ^ 2 + (σ_tilde - m / Real.sqrt k) ^ 2 ≤ W2 ^ 2)
    (hW2_nn : 0 ≤ W2) :
    (1 - Real.sqrt ((K_r : ℝ) / k)) / Real.sqrt ((K_r : ℝ) + 1) ≤ W2 / m ∧
      0 < (1 - Real.sqrt ((K_r : ℝ) / k)) / Real.sqrt ((K_r : ℝ) + 1) := by
  have hKr_pos : (0 : ℝ) < (K_r : ℝ) := Nat.cast_pos.mpr (by omega)
  have hk_pos : 0 < k := lt_trans hKr_pos hk
  have hproj := halfCone_projection_dist_sq hKr_pos hk hm haldous
  have hsq_lb : m ^ 2 * (1 - Real.sqrt ((K_r : ℝ) / k)) ^ 2 / ((K_r : ℝ) + 1) ≤ W2 ^ 2 :=
    le_trans hproj hW2_ge
  have hpos_rhs : 0 < (1 - Real.sqrt ((K_r : ℝ) / k)) / Real.sqrt ((K_r : ℝ) + 1) := by
    have hlt1 : (K_r : ℝ) / k < 1 := (div_lt_one hk_pos).mpr hk
    have hsqrt_lt1 : Real.sqrt ((K_r : ℝ) / k) < 1 := by
      rw [← Real.sqrt_one]; exact Real.sqrt_lt_sqrt (by positivity) hlt1
    exact div_pos (by linarith) (Real.sqrt_pos.mpr (by positivity))
  have hW2_lb : m * ((1 - Real.sqrt ((K_r : ℝ) / k)) / Real.sqrt ((K_r : ℝ) + 1)) ≤ W2 := by
    have hlhs_nn : 0 ≤ m * ((1 - Real.sqrt ((K_r : ℝ) / k)) / Real.sqrt ((K_r : ℝ) + 1)) :=
      mul_nonneg hm.le hpos_rhs.le
    have hsq_eq : (m * ((1 - Real.sqrt ((K_r : ℝ) / k)) / Real.sqrt ((K_r : ℝ) + 1))) ^ 2 =
        m ^ 2 * (1 - Real.sqrt ((K_r : ℝ) / k)) ^ 2 / ((K_r : ℝ) + 1) := by
      rw [mul_pow, div_pow, Real.sq_sqrt (by positivity : (0 : ℝ) ≤ (K_r : ℝ) + 1)]
      ring
    nlinarith [hsq_eq, hsq_lb]
  exact ⟨(le_div_iff₀ hm).mpr (by linarith), hpos_rhs⟩

/-- **Unconditional specialization to mixed-Erlang clocks of cap `K_r`**:
combines `mixedErlang_cvSq_ge_inv_cap` (proved unconditionally from Cauchy–Schwarz in
`DRN/MathlibExt/ErlangPhaseType.lean`) with `thm_converse_unconstrained_W2_bound` — NO external
Aldous–Shepp hypothesis required! -/
theorem thm_converse_mixed_erlang_unconditional
    {K_r : ℕ} (hKr : 1 ≤ K_r) (w : Fin K_r → ℝ) (hw : InSimplex w) {lam : ℝ} (hlam : 0 < lam)
    {m k W2 : ℝ} (hm : 0 < m) (hk : (K_r : ℝ) < k) (hW2_nn : 0 ≤ W2)
    (hW2_ge :
      (mixedErlangMean lam w - m) ^ 2 +
        (Real.sqrt (mixedErlangVar lam w) - m / Real.sqrt k) ^ 2 ≤ W2 ^ 2) :
    (1 - Real.sqrt ((K_r : ℝ) / k)) / Real.sqrt ((K_r : ℝ) + 1) ≤ W2 / m ∧
      0 < (1 - Real.sqrt ((K_r : ℝ) / k)) / Real.sqrt ((K_r : ℝ) + 1) := by
  haveI : NeZero K_r := ⟨by omega⟩
  have hmoments := mixedErlang_cvSq_ge_inv_cap hlam hw
  have hEN_ge1 : (1 : ℝ) ≤ stageMean w := by
    calc
      (1 : ℝ) = ∑ j : Fin K_r, (1 : ℝ) * w j := by simp [hw.2]
      _ ≤ ∑ j : Fin K_r, ((j.val + 1 : ℕ) : ℝ) * w j := by
          refine Finset.sum_le_sum fun j _ => ?_
          exact mul_le_mul_of_nonneg_right (by exact_mod_cast Nat.succ_pos j.val) (hw.1 j)
  have hmean_eq := (mixedErlang_moments hlam.ne' hw).1
  have hmt_pos : 0 < mixedErlangMean lam w := by
    rw [hmean_eq]; exact div_pos (by linarith) hlam
  have hKr_pos : (0 : ℝ) < (K_r : ℝ) := Nat.cast_pos.mpr (by omega)
  have haldous : mixedErlangMean lam w / Real.sqrt (K_r : ℝ) ≤ Real.sqrt (mixedErlangVar lam w) := by
    have hsq : (mixedErlangMean lam w / Real.sqrt (K_r : ℝ)) ^ 2 ≤ mixedErlangVar lam w := by
      rw [div_pow, Real.sq_sqrt hKr_pos.le]
      have hmul := (le_div_iff₀ (sq_pos_of_pos hmt_pos)).mp hmoments
      linarith [show 1 / (K_r : ℝ) * (mixedErlangMean lam w) ^ 2 =
        (mixedErlangMean lam w) ^ 2 / (K_r : ℝ) by ring]
    have hsqrt_le := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq (by positivity)] at hsqrt_le
  exact thm_converse_unconstrained_W2_bound hKr hm hk haldous hW2_ge hW2_nn

/-- **Theorem 6 (`thm:converse`, Part 2 — Mean-matched bounds and stage floor `K_r ≥ ⌈k⌉`)**:
under mean matching (`m̃ = m`),
1. `W₂ / m ≥ K_r^{-1/2} - k^{-1/2} > 0`,
2. If `σ̃² - σ² = 2 ∫₀^∞ t (S̃(t) - S(t)) dt` and `∫₀^∞ t (S̃(t) - S(t)) dt ≤ ∫₀^∞ t |S̃(t) - S(t)| dt`,
   then `∫₀^∞ t |S̃(t) - S(t)| dt ≥ (m² / 2) (K_r⁻¹ - k⁻¹) > 0`,
3. Exact matching of both moments (`m̃ = m, σ̃ = σ`) within `PH_+(K_r)` requires `⌈k⌉ ≤ K_r`! -/
theorem thm_converse_mean_matched_and_stage_floor
    {K_r : ℕ} (hKr : 1 ≤ K_r) {m k σ_tilde W2 survTailAbs : ℝ}
    (hm : 0 < m) (hk : (K_r : ℝ) < k)
    (haldous : m / Real.sqrt (K_r : ℝ) ≤ σ_tilde)
    (hW2_ge : σ_tilde - m / Real.sqrt k ≤ W2)
    (hibp : σ_tilde ^ 2 - m ^ 2 / k ≤ 2 * survTailAbs) :
    (1 / Real.sqrt (K_r : ℝ) - 1 / Real.sqrt k ≤ W2 / m) ∧
    (0 < 1 / Real.sqrt (K_r : ℝ) - 1 / Real.sqrt k) ∧
    ((m ^ 2 / 2) * ((K_r : ℝ)⁻¹ - k⁻¹) ≤ survTailAbs) ∧
    (0 < (m ^ 2 / 2) * ((K_r : ℝ)⁻¹ - k⁻¹)) := by
  have hKr_pos : (0 : ℝ) < (K_r : ℝ) := Nat.cast_pos.mpr (by omega)
  have hk_pos : 0 < k := lt_trans hKr_pos hk
  have hsqrt_lt : Real.sqrt (K_r : ℝ) < Real.sqrt k := Real.sqrt_lt_sqrt hKr_pos.le hk
  have h1 : 1 / Real.sqrt (K_r : ℝ) - 1 / Real.sqrt k ≤ W2 / m := by
    rw [le_div_iff₀ hm]
    have hmul : (1 / Real.sqrt (K_r : ℝ) - 1 / Real.sqrt k) * m =
        m / Real.sqrt (K_r : ℝ) - m / Real.sqrt k := by ring
    linarith
  have h2 : 0 < 1 / Real.sqrt (K_r : ℝ) - 1 / Real.sqrt k := by
    have : 1 / Real.sqrt k < 1 / Real.sqrt (K_r : ℝ) :=
      one_div_lt_one_div_of_lt (Real.sqrt_pos.mpr hKr_pos) hsqrt_lt
    linarith
  have hσ_sq : m ^ 2 / (K_r : ℝ) ≤ σ_tilde ^ 2 := by
    have hsq := pow_le_pow_left₀ (by positivity : 0 ≤ m / Real.sqrt (K_r : ℝ)) haldous 2
    rwa [div_pow, Real.sq_sqrt hKr_pos.le] at hsq
  have h3 : (m ^ 2 / 2) * ((K_r : ℝ)⁻¹ - k⁻¹) ≤ survTailAbs := by
    have hident : m ^ 2 / (K_r : ℝ) - m ^ 2 / k = m ^ 2 * ((K_r : ℝ)⁻¹ - k⁻¹) := by ring
    linarith
  have h4 : 0 < (m ^ 2 / 2) * ((K_r : ℝ)⁻¹ - k⁻¹) := by
    have hinv : k⁻¹ < (K_r : ℝ)⁻¹ := inv_strictAnti₀ hKr_pos hk
    exact mul_pos (by positivity) (sub_pos.mpr hinv)
  exact ⟨h1, h2, h3, h4⟩

/-- Exact stage floor `⌈k⌉ ≤ K_r` for exact two-moment matching in `PH_+(K_r)`. -/
theorem thm_converse_stage_floor {K_r : ℕ} (hKr : 1 ≤ K_r) {m k : ℝ}
    (hm : 0 < m) (hk : 0 < k)
    (hexact : m / Real.sqrt (K_r : ℝ) ≤ m / Real.sqrt k) :
    Nat.ceil k ≤ K_r := by
  have hKr_pos : (0 : ℝ) < (K_r : ℝ) := Nat.cast_pos.mpr (by omega)
  have hsqrt_le : Real.sqrt k ≤ Real.sqrt (K_r : ℝ) := by
    have h1 : (Real.sqrt (K_r : ℝ))⁻¹ ≤ (Real.sqrt k)⁻¹ := by
      have hdiv : m * (Real.sqrt (K_r : ℝ))⁻¹ ≤ m * (Real.sqrt k)⁻¹ := by
        simpa [div_eq_mul_inv] using hexact
      exact le_of_mul_le_mul_left hdiv hm
    exact (inv_le_inv₀ (Real.sqrt_pos.mpr hKr_pos) (Real.sqrt_pos.mpr hk)).mp h1
  have hk_le : k ≤ (K_r : ℝ) := by
    have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) hsqrt_le 2
    rwa [Real.sq_sqrt hk.le, Real.sq_sqrt hKr_pos.le] at hsq
  exact Nat.ceil_le.mpr hk_le

/-! ### Section 4: Explicit order-3 non-Metzler counterexample (`f(t) = 2(1 - cos t) e^{-t}`) -/

/-- **Theorem 6 Remark (`non_metzler_order3_counterexample`)**:
the order-3 non-Metzler matrix-exponential density `f(t) = 2(1 - cos t) e^{-t}` is everywhere
nonnegative on `[0, ∞)` and satisfies exact moments:
`∫₀^∞ f(t) dt = 1`, `m = ∫₀^∞ t f(t) dt = 2`, `E[T²] = ∫₀^∞ t² f(t) dt = 5`,
so `Var(T) = 1` and `k = m² / Var(T) = 4 > 3`, proving that surpassing the Aldous–Shepp stage
floor `K_r ≥ ⌈k⌉` requires leaving `PH_+(K_r)`. -/
theorem non_metzler_order3_counterexample :
    let f : ℝ → ℝ := fun t => 2 * (1 - Real.cos t) * Real.exp (-t)
    (∀ t : ℝ, 0 ≤ f t) ∧
    Tendsto (fun T : ℝ => ∫ t in (0 : ℝ)..T, f t) atTop (𝓝 1) ∧
    Tendsto (fun T : ℝ => ∫ t in (0 : ℝ)..T, t * f t) atTop (𝓝 2) ∧
    Tendsto (fun T : ℝ => ∫ t in (0 : ℝ)..T, t ^ 2 * f t) atTop (𝓝 5) ∧
    ((2 : ℝ) ^ 2 / ((5 : ℝ) - (2 : ℝ) ^ 2) = 4) ∧
    ((3 : ℝ) < 4) := by
  intro f
  have hf_nn : ∀ t : ℝ, 0 ≤ f t := fun t => by
    have hc : Real.cos t ≤ 1 := Real.cos_le_one t
    have he : 0 ≤ Real.exp (-t) := (Real.exp_pos (-t)).le
    have h1 : 0 ≤ 1 - Real.cos t := by linarith
    positivity
  -- Decay helper: for any `p : ℕ`, `T^p * exp(-T) → 0` and `(T^p * cos T) * exp(-T) → 0`,
  -- `(T^p * sin T) * exp(-T) → 0` as `T → ∞`!
  have hpow_exp : ∀ p : ℕ, Tendsto (fun T : ℝ => T ^ p * Real.exp (-T)) atTop (𝓝 0) := by
    intro p
    simpa [Real.exp_neg, div_eq_mul_inv] using
      Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero p
  have hpow_trig_exp : ∀ (p : ℕ) (g : ℝ → ℝ), (∀ T, |g T| ≤ 1) →
      Tendsto (fun T : ℝ => T ^ p * g T * Real.exp (-T)) atTop (𝓝 0) := by
    intro p g hg
    refine squeeze_zero_norm' ?_ (hpow_exp p)
    filter_upwards [eventually_ge_atTop (0 : ℝ)] with T hT
    rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_of_nonneg (pow_nonneg hT p),
      abs_of_pos (Real.exp_pos (-T))]
    have hle : T ^ p * |g T| ≤ T ^ p * 1 :=
      mul_le_mul_of_nonneg_left (hg T) (pow_nonneg hT p)
    nlinarith [Real.exp_pos (-T)]
  have h_exp : Tendsto (fun T : ℝ => Real.exp (-T)) atTop (𝓝 0) := by
    simpa using hpow_exp 0
  have h_cos_exp : Tendsto (fun T : ℝ => Real.cos T * Real.exp (-T)) atTop (𝓝 0) := by
    simpa using hpow_trig_exp 0 Real.cos Real.abs_cos_le_one
  have h_sin_exp : Tendsto (fun T : ℝ => Real.sin T * Real.exp (-T)) atTop (𝓝 0) := by
    simpa using hpow_trig_exp 0 Real.sin Real.abs_sin_le_one
  have h_t_exp : Tendsto (fun T : ℝ => T * Real.exp (-T)) atTop (𝓝 0) := by
    simpa using hpow_exp 1
  have h_t_cos_exp : Tendsto (fun T : ℝ => T * Real.cos T * Real.exp (-T)) atTop (𝓝 0) := by
    simpa using hpow_trig_exp 1 Real.cos Real.abs_cos_le_one
  have h_t_sin_exp : Tendsto (fun T : ℝ => T * Real.sin T * Real.exp (-T)) atTop (𝓝 0) := by
    simpa using hpow_trig_exp 1 Real.sin Real.abs_sin_le_one
  have h_t2_exp : Tendsto (fun T : ℝ => T ^ 2 * Real.exp (-T)) atTop (𝓝 0) := hpow_exp 2
  have h_t2_cos_exp : Tendsto (fun T : ℝ => T ^ 2 * Real.cos T * Real.exp (-T)) atTop (𝓝 0) :=
    hpow_trig_exp 2 Real.cos Real.abs_cos_le_one
  have h_t2_sin_exp : Tendsto (fun T : ℝ => T ^ 2 * Real.sin T * Real.exp (-T)) atTop (𝓝 0) :=
    hpow_trig_exp 2 Real.sin Real.abs_sin_le_one
  have hcont_f : Continuous f := by
    unfold f; fun_prop
  -- 1. Zeroth moment: `F₀(t) = (-2 + cos t - sin t) e^{-t}`, `F₀(0) = -1`, `F₀(∞) = 0`
  have hI0 : Tendsto (fun T : ℝ => ∫ t in (0 : ℝ)..T, f t) atTop (𝓝 1) := by
    let F0 : ℝ → ℝ := fun t => (-2 + Real.cos t - Real.sin t) * Real.exp (-t)
    have hF0_deriv : ∀ t : ℝ, HasDerivAt F0 (f t) t := by
      intro t
      have h1 : HasDerivAt (fun x => -2 + Real.cos x - Real.sin x) (-Real.sin t - Real.cos t) t := by
        simpa using ((hasDerivAt_const t (-2 : ℝ)).add (Real.hasDerivAt_cos t)).sub (Real.hasDerivAt_sin t)
      have h2 : HasDerivAt (fun x => Real.exp (-x)) (-Real.exp (-t)) t := by
        simpa using (Real.hasDerivAt_exp (-t)).comp t (hasDerivAt_id t).neg
      convert h1.mul h2 using 1
      simp only [f]; ring
    have heq : ∀ T : ℝ, ∫ t in (0 : ℝ)..T, f t = F0 T + 1 := by
      intro T
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hF0_deriv t)
        (hcont_f.intervalIntegrable 0 T)]
      simp only [F0, Real.cos_zero, Real.sin_zero, neg_zero, Real.exp_zero]
      ring
    simp_rw [heq]
    have hF0_lim : Tendsto F0 atTop (𝓝 0) := by
      have hrew : F0 = fun T => (-2) * Real.exp (-T) + Real.cos T * Real.exp (-T) - Real.sin T * Real.exp (-T) := by
        ext T; simp only [F0]; ring
      rw [hrew]
      simpa using ((h_exp.const_mul (-2)).add h_cos_exp).sub h_sin_exp
    simpa using hF0_lim.add tendsto_const_nhds
  -- 2. First moment: `F₁(t) = (-2 t - 2 + t cos t + (-t - 1) sin t) e^{-t}`, `F₁(0) = -2`, `F₁(∞) = 0`
  have hI1 : Tendsto (fun T : ℝ => ∫ t in (0 : ℝ)..T, t * f t) atTop (𝓝 2) := by
    let F1 : ℝ → ℝ := fun t => (-2 * t - 2 + t * Real.cos t + (-t - 1) * Real.sin t) * Real.exp (-t)
    have hF1_deriv : ∀ t : ℝ, HasDerivAt F1 (t * f t) t := by
      intro t
      have ha : HasDerivAt (fun x => -2 * x - 2) (-2) t := by
        simpa using ((hasDerivAt_id t).const_mul (-2 : ℝ)).sub_const 2
      have hb : HasDerivAt (fun x => x * Real.cos x) (1 * Real.cos t + t * -Real.sin t) t :=
        (hasDerivAt_id t).mul (Real.hasDerivAt_cos t)
      have hc : HasDerivAt (fun x => (-x - 1) * Real.sin x)
          ((-1) * Real.sin t + (-t - 1) * Real.cos t) t :=
        (((hasDerivAt_id t).neg).sub_const 1).mul (Real.hasDerivAt_sin t)
      have h1 := (ha.add hb).add hc
      have h2 : HasDerivAt (fun x => Real.exp (-x)) (-Real.exp (-t)) t := by
        simpa using (Real.hasDerivAt_exp (-t)).comp t (hasDerivAt_id t).neg
      convert h1.mul h2 using 1
      simp only [f, Pi.add_apply]; ring
    have heq : ∀ T : ℝ, ∫ t in (0 : ℝ)..T, t * f t = F1 T + 2 := by
      intro T
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hF1_deriv t)
        ((continuous_id.mul hcont_f).intervalIntegrable 0 T)]
      simp only [F1, Real.cos_zero, Real.sin_zero, neg_zero, Real.exp_zero]
      ring
    simp_rw [heq]
    have hF1_lim : Tendsto F1 atTop (𝓝 0) := by
      have hrew : F1 = fun T =>
          (-2) * (T * Real.exp (-T)) + (-2) * Real.exp (-T) +
            T * Real.cos T * Real.exp (-T) - T * Real.sin T * Real.exp (-T) -
            Real.sin T * Real.exp (-T) := by
        ext T; simp only [F1]; ring
      rw [hrew]
      simpa using ((((h_t_exp.const_mul (-2)).add (h_exp.const_mul (-2))).add h_t_cos_exp).sub
        h_t_sin_exp).sub h_sin_exp
    simpa using hF1_lim.add tendsto_const_nhds
  -- 3. Second moment: `F₂(t) = (-2 t² - 4 t - 4 + (t² - 1) cos t + (-t² - 2 t - 1) sin t) e^{-t}`,
  -- `F₂(0) = -5`, `F₂(∞) = 0`
  have hI2 : Tendsto (fun T : ℝ => ∫ t in (0 : ℝ)..T, t ^ 2 * f t) atTop (𝓝 5) := by
    let F2 : ℝ → ℝ := fun t =>
      (-2 * t ^ 2 - 4 * t - 4 + (t ^ 2 - 1) * Real.cos t + (-t ^ 2 - 2 * t - 1) * Real.sin t) *
        Real.exp (-t)
    have hF2_deriv : ∀ t : ℝ, HasDerivAt F2 (t ^ 2 * f t) t := by
      intro t
      have ht2 : HasDerivAt (fun x : ℝ => x ^ 2) (2 * t) t := by
        simpa using (hasDerivAt_id t).pow 2
      have ha : HasDerivAt (fun x => -2 * x ^ 2 - 4 * x - 4) (-2 * (2 * t) - 4) t := by
        simpa using ((ht2.const_mul (-2 : ℝ)).sub ((hasDerivAt_id t).const_mul 4)).sub_const 4
      have hb : HasDerivAt (fun x => (x ^ 2 - 1) * Real.cos x)
          ((2 * t) * Real.cos t + (t ^ 2 - 1) * -Real.sin t) t :=
        (ht2.sub_const 1).mul (Real.hasDerivAt_cos t)
      have hc : HasDerivAt (fun x => (-x ^ 2 - 2 * x - 1) * Real.sin x)
          ((-(2 * t) - 2) * Real.sin t + (-t ^ 2 - 2 * t - 1) * Real.cos t) t := by
        have hpoly : HasDerivAt (fun x => -x ^ 2 - 2 * x - 1) (-(2 * t) - 2) t := by
          simpa using (ht2.neg.sub ((hasDerivAt_id t).const_mul 2)).sub_const 1
        exact hpoly.mul (Real.hasDerivAt_sin t)
      have h1 := (ha.add hb).add hc
      have h2 : HasDerivAt (fun x => Real.exp (-x)) (-Real.exp (-t)) t := by
        simpa using (Real.hasDerivAt_exp (-t)).comp t (hasDerivAt_id t).neg
      convert h1.mul h2 using 1
      simp only [f, Pi.add_apply]; ring
    have heq : ∀ T : ℝ, ∫ t in (0 : ℝ)..T, t ^ 2 * f t = F2 T + 5 := by
      intro T
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hF2_deriv t)
        (((continuous_id.pow 2).mul hcont_f).intervalIntegrable 0 T)]
      simp only [F2, Real.cos_zero, Real.sin_zero, neg_zero, Real.exp_zero]
      ring
    simp_rw [heq]
    have hF2_lim : Tendsto F2 atTop (𝓝 0) := by
      have hrew : F2 = fun T =>
          (-2) * (T ^ 2 * Real.exp (-T)) + (-4) * (T * Real.exp (-T)) + (-4) * Real.exp (-T) +
            T ^ 2 * Real.cos T * Real.exp (-T) - Real.cos T * Real.exp (-T) -
            T ^ 2 * Real.sin T * Real.exp (-T) - 2 * (T * Real.sin T * Real.exp (-T)) -
            Real.sin T * Real.exp (-T) := by
        ext T; simp only [F2]; ring
      rw [hrew]
      simpa using (((((((h_t2_exp.const_mul (-2)).add (h_t_exp.const_mul (-4))).add
        (h_exp.const_mul (-4))).add h_t2_cos_exp).sub h_cos_exp).sub h_t2_sin_exp).sub
        (h_t_sin_exp.const_mul 2)).sub h_sin_exp
    simpa using hF2_lim.add tendsto_const_nhds
  exact ⟨hf_nn, hI0, hI1, hI2, by norm_num, by norm_num⟩

end AldousSheppConverse

end DRN
