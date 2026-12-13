import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Data.Complex.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic
import DRN.MathlibExt.MetzlerSemigroup

/-!
# Erlang, Mixed-Erlang, and Sequential Coxian Phase-Type Clocks

Reusable Mathlib-style foundations for differentiable renewal clocks:

* `DRN.erlangDensity`, `DRN.mixedErlangTail`, `DRN.mixedErlangSurvival`,
  `DRN.mixedErlangDensity`: exact time-domain densities and survivals.
* `DRN.hasDerivAt_mixedErlangSurvival`: exact identity `d/dt S(t) = -f(t)`.
* `DRN.mixedErlang_moments`: exact stage-count moment & concentration identities
  `m = E[S] / Λ`, `Var(τ) = (E[S] + Var(S)) / Λ²`, `m² / Var(τ) = E[S]² / (E[S] + Var(S))`,
  and the Cauchy–Schwarz mixed-Erlang shape cap `Var(τ) / m² ≥ 1 / K`.
* `DRN.mixedErlangLaplace_norm_lt_one`: for `Re(s) > 0`, `‖φ(s)‖ < 1`.
* `DRN.shiftMatrix` and `DRN.sequentialCoxianMatrix`: exact nilpotent-shift diagonal
  similarity `D⁻¹ T_Cox D = -Λ I + Λ N`, yielding the closed-form matrix exponential
  `DRN.sequentialCoxian_exp_e0` and exact exit sub-density identity
  `DRN.sequentialCoxian_exit_density`.
* `DRN.mixedErlang_atom_approx`: constructive atom-approximation limit (`r = max 1 ⌈λ t⌉`).
-/

namespace DRN

open scoped BigOperators Matrix
open Finset Matrix

section ErlangAndMixedErlang

/-- Density of an `(n + 1)`-stage Erlang distribution with stage rate `Λ`:
`Λ^(n+1) t^n e^{-Λ t} / n!`. -/
noncomputable def erlangDensity (Λ : ℝ) (n : ℕ) (t : ℝ) : ℝ :=
  Λ ^ (n + 1) * t ^ n * Real.exp (-(Λ * t)) / (n.factorial : ℝ)

/-- Integer tail probabilities `q_j = ∑_{n ≥ j} w_n` for 0-indexed stage weights `w : Fin K → ℝ`
(where index `n` denotes `n + 1` stages). -/
def mixedErlangTail {K : ℕ} (w : Fin K → ℝ) (j : Fin K) : ℝ :=
  ∑ n : Fin K, if j.val ≤ n.val then w n else 0

/-- Survival function `S(t) = e^{-Λ t} ∑_{j=0}^{K-1} q_j (Λ t)^j / j!` of a mixed-Erlang clock. -/
noncomputable def mixedErlangSurvival {K : ℕ} (Λ : ℝ) (w : Fin K → ℝ) (t : ℝ) : ℝ :=
  Real.exp (-(Λ * t)) * ∑ j : Fin K, mixedErlangTail w j * (Λ * t) ^ j.val / (j.val.factorial : ℝ)

/-- Density `f(t) = e^{-Λ t} ∑_{j=0}^{K-1} w_j Λ (Λ t)^j / j!` of a mixed-Erlang clock. -/
noncomputable def mixedErlangDensity {K : ℕ} (Λ : ℝ) (w : Fin K → ℝ) (t : ℝ) : ℝ :=
  Real.exp (-(Λ * t)) * ∑ j : Fin K, w j * Λ * (Λ * t) ^ j.val / (j.val.factorial : ℝ)

lemma mixedErlangDensity_eq_sum_erlang {K : ℕ} (Λ : ℝ) (w : Fin K → ℝ) (t : ℝ) :
    mixedErlangDensity Λ w t = ∑ j : Fin K, w j * erlangDensity Λ j.val t := by
  simp only [mixedErlangDensity, erlangDensity, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [pow_succ, mul_pow]
  ring

lemma mixedErlangTail_zero {K : ℕ} [NeZero K] (w : Fin K → ℝ) :
    mixedErlangTail w ⟨0, Nat.pos_of_ne_zero (NeZero.ne K)⟩ = ∑ n : Fin K, w n := by
  simp [mixedErlangTail]

lemma mixedErlangTail_nonneg {K : ℕ} {w : Fin K → ℝ} (hw : ∀ j, 0 ≤ w j) (j : Fin K) :
    0 ≤ mixedErlangTail w j := by
  refine Finset.sum_nonneg fun n _ => ?_
  split_ifs
  · exact hw n
  · exact le_rfl

lemma mixedErlangTail_succ_sub {K : ℕ} (w : Fin K → ℝ) (j : Fin K) :
    mixedErlangTail w j -
      (if h : j.val + 1 < K then mixedErlangTail w ⟨j.val + 1, h⟩ else 0) = w j := by
  by_cases h : j.val + 1 < K
  · simp only [h, ↓reduceDIte, mixedErlangTail, ← Finset.sum_sub_distrib]
    rw [Finset.sum_eq_single j]
    · simp
    · intro n _ hnj
      have hne : n.val ≠ j.val := fun heq => hnj (Fin.ext heq)
      split_ifs with h1 h2
      · ring
      · omega
      · omega
      · ring
    · intro hj; exact (hj (Finset.mem_univ j)).elim
  · simp only [h, ↓reduceDIte, sub_zero, mixedErlangTail]
    rw [Finset.sum_eq_single j]
    · simp
    · intro n _ hnj
      have hne : n.val ≠ j.val := fun heq => hnj (Fin.ext heq)
      have hlt : n.val < K := n.isLt
      split_ifs with h1
      · omega
      · rfl
    · intro hj; exact (hj (Finset.mem_univ j)).elim

/-- At `t = 0`, any normalized mixed-Erlang survival function satisfies `S(0) = 1`. -/
theorem mixedErlangSurvival_zero {K : ℕ} [NeZero K] (Λ : ℝ) {w : Fin K → ℝ}
    (hw : ∑ n : Fin K, w n = 1) :
    mixedErlangSurvival Λ w 0 = 1 := by
  simp only [mixedErlangSurvival, mul_zero, neg_zero, Real.exp_zero, one_mul]
  let z : Fin K := ⟨0, Nat.pos_of_ne_zero (NeZero.ne K)⟩
  rw [Finset.sum_eq_single z]
  · simp only [z, pow_zero, Nat.factorial_zero, Nat.cast_one, mul_one, div_one]
    rw [mixedErlangTail_zero w, hw]
  · intro j _ hjz
    have hj0 : j.val ≠ 0 := fun h => hjz (Fin.ext h)
    rw [zero_pow hj0, mul_zero, zero_div]
  · intro hz; exact (hz (Finset.mem_univ z)).elim

/-- Exact time derivative of the mixed-Erlang survival function: `d/dt S(t) = -f(t)`. -/
theorem hasDerivAt_mixedErlangSurvival {K : ℕ} (Λ : ℝ) (w : Fin K → ℝ) (t : ℝ) :
    HasDerivAt (mixedErlangSurvival Λ w) (-mixedErlangDensity Λ w t) t := by
  let P : ℝ → ℝ := fun u =>
    ∑ j : Fin K, mixedErlangTail w j * (Λ * u) ^ j.val / (j.val.factorial : ℝ)
  let P' : ℝ → ℝ := fun u =>
    ∑ j : Fin K,
      if h : j.val + 1 < K then
        mixedErlangTail w ⟨j.val + 1, h⟩ * Λ * (Λ * u) ^ j.val / (j.val.factorial : ℝ)
      else 0
  have hP_deriv : HasDerivAt P (P' t) t := by
    have hterm : ∀ j : Fin K,
        HasDerivAt (fun u => mixedErlangTail w j * (Λ * u) ^ j.val / (j.val.factorial : ℝ))
          (if j.val = 0 then 0 else
            mixedErlangTail w j * Λ * (Λ * t) ^ (j.val - 1) / ((j.val - 1).factorial : ℝ)) t := by
      intro j
      cases hj : j.val with
      | zero =>
        simp only [pow_zero, Nat.factorial_zero, Nat.cast_one, mul_one, div_one, ↓reduceIte]
        exact hasDerivAt_const t _
      | succ m =>
        simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel]
        have hlin : HasDerivAt (fun u => Λ * u) Λ t := by
          simpa using (hasDerivAt_id t).const_mul Λ
        have hpow : HasDerivAt (fun u => (Λ * u) ^ (m + 1))
            (((m + 1 : ℕ) : ℝ) * (Λ * t) ^ m * Λ) t := by
          simpa [Nat.cast_add, Nat.cast_one] using hlin.pow (m + 1)
        have hscaled := (hpow.const_mul (mixedErlangTail w j)).div_const (((m + 1).factorial : ℝ))
        convert hscaled using 1
        rw [Nat.factorial_succ, Nat.cast_mul]
        have hm1 : ((m + 1 : ℕ) : ℝ) ≠ 0 := by positivity
        field_simp [hm1]
    have hsum := HasDerivAt.sum fun j (_ : j ∈ Finset.univ) => hterm j
    have hP_eq : P = ∑ j : Fin K, fun u => mixedErlangTail w j * (Λ * u) ^ j.val / (j.val.factorial : ℝ) := by
      ext u; simp [P]
    rw [hP_eq]
    convert hsum using 1
    -- Reindex the nonzero shifted sum `j = m + 1` into `P' t`
    change (∑ j : Fin K,
      if h : j.val + 1 < K then
        mixedErlangTail w ⟨j.val + 1, h⟩ * Λ * (Λ * t) ^ j.val / (j.val.factorial : ℝ)
      else 0) =
      ∑ j : Fin K,
        if j.val = 0 then 0 else
          mixedErlangTail w j * Λ * (Λ * t) ^ (j.val - 1) / ((j.val - 1).factorial : ℝ)
    refine Finset.sum_nbij'
      (fun j => if h : j.val + 1 < K then ⟨j.val + 1, h⟩ else ⟨0, by omega⟩)
      (fun j => if h : 0 < j.val then ⟨j.val - 1, by omega⟩ else ⟨K - 1, by omega⟩)
      ?_ ?_ ?_ ?_ ?_
    · intro j _; exact Finset.mem_univ _
    · intro j _; exact Finset.mem_univ _
    · intro j _
      by_cases h : j.val + 1 < K
      · simp [h]
      · have hjK : j.val = K - 1 := by omega
        ext
        simp only [dif_neg h, lt_self_iff_false, ↓reduceDIte]
        exact hjK.symm
    · intro j _
      by_cases h : 0 < j.val
      · have hlt : j.val - 1 + 1 < K := by omega
        ext
        simp only [dif_pos h, dif_pos hlt]
        exact Nat.sub_add_cancel h
      · have hj0 : j.val = 0 := by omega
        have hnot : ¬ (K - 1 + 1 < K) := by omega
        ext
        simp only [dif_neg h, dif_neg hnot]
        exact hj0.symm
    · intro j _
      by_cases h : j.val + 1 < K
      · simp [h]
      · simp [h]
  have hexp : HasDerivAt (fun u => Real.exp (-(Λ * u))) (-Λ * Real.exp (-(Λ * t))) t := by
    have h1 : HasDerivAt (fun u => -(Λ * u)) (-Λ) t := by
      simpa using ((hasDerivAt_id t).const_mul Λ).neg
    simpa [mul_comm] using h1.exp
  have hprod := hexp.mul hP_deriv
  convert hprod using 1
  simp only [mixedErlangDensity, P, P']
  have hdiff :
      Λ * (∑ j : Fin K, mixedErlangTail w j * (Λ * t) ^ j.val / (j.val.factorial : ℝ)) -
      (∑ j : Fin K,
        if h : j.val + 1 < K then
          mixedErlangTail w ⟨j.val + 1, h⟩ * Λ * (Λ * t) ^ j.val / (j.val.factorial : ℝ)
        else 0) =
      ∑ j : Fin K, w j * Λ * (Λ * t) ^ j.val / (j.val.factorial : ℝ) := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hsub := mixedErlangTail_succ_sub w j
    by_cases h : j.val + 1 < K
    · simp only [h, ↓reduceDIte] at hsub ⊢
      rw [← hsub]; ring
    · simp only [h, ↓reduceDIte, sub_zero] at hsub ⊢
      rw [← hsub]; ring
  calc
    -(Real.exp (-(Λ * t)) * ∑ j : Fin K, w j * Λ * (Λ * t) ^ j.val / (j.val.factorial : ℝ))
      = -(Real.exp (-(Λ * t)) *
          (Λ * (∑ j : Fin K, mixedErlangTail w j * (Λ * t) ^ j.val / (j.val.factorial : ℝ)) -
           ∑ j : Fin K,
             if h : j.val + 1 < K then
               mixedErlangTail w ⟨j.val + 1, h⟩ * Λ * (Λ * t) ^ j.val / (j.val.factorial : ℝ)
             else 0)) := by rw [hdiff]
    _ = -Λ * Real.exp (-(Λ * t)) *
          (∑ j : Fin K, mixedErlangTail w j * (Λ * t) ^ j.val / (j.val.factorial : ℝ)) +
        Real.exp (-(Λ * t)) *
          (∑ j : Fin K,
            if h : j.val + 1 < K then
              mixedErlangTail w ⟨j.val + 1, h⟩ * Λ * (Λ * t) ^ j.val / (j.val.factorial : ℝ)
            else 0) := by ring

end ErlangAndMixedErlang

section MixedErlangMoments

variable {K : ℕ}

/-- Discrete stage-count mean `E[S_st] = ∑ (n + 1) w_n`. -/
def stageMean (w : Fin K → ℝ) : ℝ :=
  ∑ n : Fin K, ((n.val + 1 : ℕ) : ℝ) * w n

/-- Discrete stage-count variance `Var(S_st) = ∑ (n + 1 - E[S_st])² w_n`. -/
def stageVar (w : Fin K → ℝ) : ℝ :=
  ∑ n : Fin K, (((n.val + 1 : ℕ) : ℝ) - stageMean w) ^ 2 * w n

/-- Continuous-time mean `m = E[τ]` of a mixed-Erlang clock `(Λ, w)`. -/
noncomputable def mixedErlangMean (Λ : ℝ) (w : Fin K → ℝ) : ℝ :=
  ∑ n : Fin K, w n * (((n.val + 1 : ℕ) : ℝ) / Λ)

/-- Continuous-time second moment `E[τ²]` of a mixed-Erlang clock `(Λ, w)`. -/
noncomputable def mixedErlangSecondMoment (Λ : ℝ) (w : Fin K → ℝ) : ℝ :=
  ∑ n : Fin K, w n * (((n.val + 1 : ℕ) : ℝ) * ((n.val + 2 : ℕ) : ℝ) / Λ ^ 2)

/-- Continuous-time variance `Var(τ) = E[τ²] - (E[τ])²`. -/
noncomputable def mixedErlangVar (Λ : ℝ) (w : Fin K → ℝ) : ℝ :=
  mixedErlangSecondMoment Λ w - (mixedErlangMean Λ w) ^ 2

/-- Exact mixed-Erlang stage-count moment identities (SI Section A.1):
`m = E[S] / Λ`, `Var(τ) = (E[S] + Var(S)) / Λ²`, and `m² / Var(τ) = E[S]² / (E[S] + Var(S))`. -/
theorem mixedErlang_moments {Λ : ℝ} (hΛ : Λ ≠ 0) {w : Fin K → ℝ} (hw : InSimplex w) :
    mixedErlangMean Λ w = stageMean w / Λ ∧
    mixedErlangVar Λ w = (stageMean w + stageVar w) / Λ ^ 2 ∧
    (mixedErlangMean Λ w) ^ 2 / mixedErlangVar Λ w =
      (stageMean w) ^ 2 / (stageMean w + stageVar w) := by
  have hmean : mixedErlangMean Λ w = stageMean w / Λ := by
    simp only [mixedErlangMean, stageMean, Finset.sum_div]
    refine Finset.sum_congr rfl fun n _ => by ring
  have hvar_expand : stageVar w =
      (∑ n : Fin K, ((n.val + 1 : ℕ) : ℝ) ^ 2 * w n) - (stageMean w) ^ 2 := by
    simp only [stageVar]
    have h1 : ∑ n : Fin K, (((n.val + 1 : ℕ) : ℝ) - stageMean w) ^ 2 * w n =
        (∑ n : Fin K, ((n.val + 1 : ℕ) : ℝ) ^ 2 * w n) -
        2 * stageMean w * (∑ n : Fin K, ((n.val + 1 : ℕ) : ℝ) * w n) +
        (stageMean w) ^ 2 * (∑ n : Fin K, w n) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun n _ => by ring
    rw [h1, hw.2]
    change (∑ n : Fin K, ((n.val + 1 : ℕ) : ℝ) ^ 2 * w n) -
        2 * stageMean w * stageMean w + (stageMean w) ^ 2 * 1 = _
    ring
  have hvar : mixedErlangVar Λ w = (stageMean w + stageVar w) / Λ ^ 2 := by
    rw [mixedErlangVar, hmean, hvar_expand]
    have h2 : mixedErlangSecondMoment Λ w =
        ((∑ n : Fin K, ((n.val + 1 : ℕ) : ℝ) ^ 2 * w n) + stageMean w) / Λ ^ 2 := by
      simp only [mixedErlangSecondMoment, stageMean, Finset.sum_div, add_div, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun n _ => ?_
      push_cast
      ring
    rw [h2]
    ring
  refine ⟨hmean, hvar, ?_⟩
  rw [hmean, hvar]
  have hΛ2 : Λ ^ 2 ≠ 0 := pow_ne_zero 2 hΛ
  rw [div_pow]
  field_simp [hΛ2]

/-- Direct Aldous–Shepp / Cauchy–Schwarz shape floor for any `K`-stage mixed-Erlang clock:
`Var(τ) / m² ≥ 1 / K` (equivalently `m² / Var(τ) ≤ K`). -/
theorem mixedErlang_cvSq_ge_inv_cap [NeZero K] {Λ : ℝ} (hΛ : 0 < Λ) {w : Fin K → ℝ}
    (hw : InSimplex w) :
    (1 : ℝ) / (K : ℝ) ≤ mixedErlangVar Λ w / (mixedErlangMean Λ w) ^ 2 := by
  have ⟨hmean, hvar, _⟩ := mixedErlang_moments hΛ.ne' hw
  have hK_pos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne K))
  have hS_pos : 0 < stageMean w := by
    have hle : ∑ n : Fin K, (1 : ℝ) * w n ≤ stageMean w := by
      refine Finset.sum_le_sum fun n _ => ?_
      have h1 : (1 : ℝ) ≤ ((n.val + 1 : ℕ) : ℝ) := by norm_cast; omega
      exact mul_le_mul_of_nonneg_right h1 (hw.1 n)
    simp only [one_mul, hw.2] at hle
    linarith
  have hS_le_K : stageMean w ≤ (K : ℝ) := by
    calc
      stageMean w ≤ ∑ n : Fin K, (K : ℝ) * w n := by
        refine Finset.sum_le_sum fun n _ => ?_
        have hn : ((n.val + 1 : ℕ) : ℝ) ≤ (K : ℝ) := by exact_mod_cast n.isLt
        exact mul_le_mul_of_nonneg_right hn (hw.1 n)
      _ = (K : ℝ) * ∑ n : Fin K, w n := by rw [← Finset.mul_sum]
      _ = (K : ℝ) := by rw [hw.2, mul_one]
  have hV_nn : 0 ≤ stageVar w :=
    Finset.sum_nonneg fun n _ => mul_nonneg (sq_nonneg _) (hw.1 n)
  rw [hmean, hvar, div_pow]
  have hΛ2 : Λ ^ 2 ≠ 0 := pow_ne_zero 2 hΛ.ne'
  rw [div_div_div_cancel_right₀ hΛ2]
  rw [div_le_div_iff₀ hK_pos (sq_pos_of_pos hS_pos)]
  nlinarith

end MixedErlangMoments

section LaplaceTransform

/-- Laplace–Stieltjes transform `φ(s) = ∑ w_j (Λ / (s + Λ))^{j+1}` of a mixed-Erlang clock. -/
noncomputable def mixedErlangLaplace {K : ℕ} (Λ : ℝ) (w : Fin K → ℝ) (s : ℂ) : ℂ :=
  ∑ j : Fin K, (w j : ℂ) * ((Λ : ℂ) / (s + (Λ : ℂ))) ^ (j.val + 1)

/-- For `Λ > 0` and `Re(s) > 0`, `‖Λ / (s + Λ)‖ < 1`. -/
lemma erlang_stage_laplace_norm_lt_one {Λ : ℝ} (hΛ : 0 < Λ) {s : ℂ} (hs : 0 < s.re) :
    ‖(Λ : ℂ) / (s + (Λ : ℂ))‖ < 1 := by
  have hre : Λ < (s + (Λ : ℂ)).re := by simp [hs]
  have hpos_den : 0 < ‖s + (Λ : ℂ)‖ := lt_of_lt_of_le (lt_trans hΛ hre) (Complex.re_le_norm _)
  rw [norm_div, Complex.norm_real, Real.norm_of_nonneg hΛ.le, div_lt_one hpos_den]
  exact lt_of_lt_of_le hre (Complex.re_le_norm _)

/-- For `Λ > 0`, simplex weights `w`, and `Re(s) > 0`, `‖φ(s)‖ < 1`. -/
theorem mixedErlangLaplace_norm_lt_one {K : ℕ} [NeZero K] {Λ : ℝ} (hΛ : 0 < Λ)
    {w : Fin K → ℝ} (hw : InSimplex w) {s : ℂ} (hs : 0 < s.re) :
    ‖mixedErlangLaplace Λ w s‖ < 1 := by
  have hbase := erlang_stage_laplace_norm_lt_one hΛ hs
  have hbase_nn : 0 ≤ ‖(Λ : ℂ) / (s + (Λ : ℂ))‖ := norm_nonneg _
  calc
    ‖mixedErlangLaplace Λ w s‖
      ≤ ∑ j : Fin K, ‖(w j : ℂ) * ((Λ : ℂ) / (s + (Λ : ℂ))) ^ (j.val + 1)‖ :=
        norm_sum_le _ _
    _ = ∑ j : Fin K, w j * ‖(Λ : ℂ) / (s + (Λ : ℂ))‖ ^ (j.val + 1) := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_of_nonneg (hw.1 j)]
    _ ≤ ∑ j : Fin K, w j * ‖(Λ : ℂ) / (s + (Λ : ℂ))‖ := by
        refine Finset.sum_le_sum fun j _ => ?_
        refine mul_le_mul_of_nonneg_left ?_ (hw.1 j)
        exact pow_le_of_le_one hbase_nn hbase.le (Nat.succ_ne_zero _)
    _ = (∑ j : Fin K, w j) * ‖(Λ : ℂ) / (s + (Λ : ℂ))‖ := by rw [← Finset.sum_mul]
    _ = ‖(Λ : ℂ) / (s + (Λ : ℂ))‖ := by rw [hw.2, one_mul]
    _ < 1 := hbase

end LaplaceTransform

section SequentialCoxianSemigroup

/-- Lower-subdiagonal shift matrix `N` on `Fin L`: `N i j = 1` iff `i = j + 1`. -/
def shiftMatrix (L : ℕ) : Matrix (Fin L) (Fin L) ℝ :=
  fun i j => if i.val = j.val + 1 then 1 else 0

lemma shiftMatrix_pow_apply (L : ℕ) :
    ∀ m : ℕ, ∀ i j : Fin L, ((shiftMatrix L) ^ m) i j = if i.val = j.val + m then 1 else 0
  | 0, i, j => by
    simp only [pow_zero, Matrix.one_apply, add_zero, Fin.ext_iff]
  | m + 1, i, j => by
    rw [pow_succ, Matrix.mul_apply]
    simp_rw [shiftMatrix_pow_apply L m, shiftMatrix]
    by_cases h : i.val = j.val + (m + 1)
    · have hlt : j.val + 1 < L := by omega
      let r0 : Fin L := ⟨j.val + 1, hlt⟩
      rw [Finset.sum_eq_single r0]
      · have h1 : i.val = r0.val + m := by simp [r0]; omega
        have h2 : r0.val = j.val + 1 := rfl
        rw [if_pos h1, if_pos h2, if_pos h, mul_one]
      · intro r _ hne
        have hr : r.val ≠ j.val + 1 := fun heq => hne (Fin.ext heq)
        simp [hr]
      · intro hr0; exact (hr0 (Finset.mem_univ r0)).elim
    · rw [if_neg h]
      refine Finset.sum_eq_zero fun r _ => ?_
      split_ifs with h1 h2
      · omega
      · ring
      · ring
      · ring

lemma shiftMatrix_pow_eq_zero {L m : ℕ} (hm : L ≤ m) : (shiftMatrix L) ^ m = 0 := by
  ext i j
  rw [shiftMatrix_pow_apply]
  have h : i.val ≠ j.val + m := by omega
  simp [h]

/-- Exact column-0 formula for `exp (t • (-Λ I + Λ N))`. -/
lemma exp_erlang_chain_apply {L : ℕ} [NeZero L] (Λ t : ℝ) (k : Fin L) :
    NormedSpace.exp (t • ((-Λ) • (1 : Matrix (Fin L) (Fin L) ℝ) + Λ • shiftMatrix L))
      k ⟨0, Nat.pos_of_ne_zero (NeZero.ne L)⟩ =
    (Λ * t) ^ k.val * Real.exp (-(Λ * t)) / (k.val.factorial : ℝ) := by
  letI : NormedRing (Matrix (Fin L) (Fin L) ℝ) := Matrix.linftyOpNormedRing
  letI : NormedAlgebra ℝ (Matrix (Fin L) (Fin L) ℝ) := Matrix.linftyOpNormedAlgebra
  let A1 : Matrix (Fin L) (Fin L) ℝ := (-(Λ * t)) • (1 : Matrix (Fin L) (Fin L) ℝ)
  let A2 : Matrix (Fin L) (Fin L) ℝ := (Λ * t) • shiftMatrix L
  have hsplit : t • ((-Λ) • (1 : Matrix (Fin L) (Fin L) ℝ) + Λ • shiftMatrix L) = A1 + A2 := by
    ext i j; simp [A1, A2]; ring
  have hcomm : Commute A1 A2 := by
    rw [Commute, SemiconjBy]; simp [A1, A2]
  have hexp1 : NormedSpace.exp A1 = Real.exp (-(Λ * t)) • (1 : Matrix (Fin L) (Fin L) ℝ) := by
    have hdiag : A1 = Matrix.diagonal (fun _ : Fin L => -(Λ * t)) := by
      ext i j
      by_cases hij : i = j
      · subst hij; simp [A1]
      · simp [A1, Matrix.one_apply_ne hij, Matrix.diagonal_apply_ne _ hij]
    rw [hdiag, Matrix.exp_diagonal]
    ext i j
    by_cases hij : i = j
    · subst hij; simp [Real.exp_eq_exp_ℝ]
    · simp [Matrix.one_apply_ne hij, Matrix.diagonal_apply_ne _ hij]
  rw [hsplit, Matrix.exp_add_of_commute _ _ hcomm, hexp1, Matrix.smul_mul, Matrix.one_mul,
      Matrix.smul_apply, smul_eq_mul]
  -- Compute `(exp A2) k 0` directly from the `tsum`, which vanishes for `m ≥ L`
  have hsum : HasSum (fun m : ℕ => (m.factorial : ℝ)⁻¹ • A2 ^ m) (NormedSpace.exp A2) := by
    rw [NormedSpace.exp_eq_tsum ℝ]
    exact (NormedSpace.expSeries_summable' (𝕂 := ℝ) A2).hasSum
  let z : Fin L := ⟨0, Nat.pos_of_ne_zero (NeZero.ne L)⟩
  let ev : Matrix (Fin L) (Fin L) ℝ →L[ℝ] ℝ :=
    LinearMap.toContinuousLinearMap
      { toFun := fun M => M k z
        map_add' := fun _ _ => rfl
        map_smul' := fun _ _ => rfl }
  have hev := (hsum.map ev ev.continuous).tsum_eq
  have hterm : ∀ m : ℕ, ev ((m.factorial : ℝ)⁻¹ • A2 ^ m) =
      if m = k.val then (k.val.factorial : ℝ)⁻¹ * (Λ * t) ^ k.val else 0 := by
    intro m
    have hpow : A2 ^ m = ((Λ * t) ^ m) • (shiftMatrix L) ^ m := by
      simp [A2, smul_pow]
    simp only [ev, LinearMap.coe_toContinuousLinearMap', LinearMap.coe_mk, AddHom.coe_mk,
      Matrix.smul_apply, smul_eq_mul, hpow, shiftMatrix_pow_apply, z, zero_add]
    by_cases hmk : m = k.val
    · subst hmk; simp
    · have hkm : k.val ≠ m := Ne.symm hmk
      simp [hmk, hkm]
  have hexp2 : NormedSpace.exp A2 k z = (k.val.factorial : ℝ)⁻¹ * (Λ * t) ^ k.val := by
    change ev (NormedSpace.exp A2) = _
    rw [← hev]
    simp_rw [Function.comp_apply, hterm]
    simp
  rw [hexp2]
  ring

/-- Sequential `L`-stage Coxian transient generator with uniform stage rate `Λ` and
remaining-mass profile `R : Fin L → ℝ` (continuation probability `R (k+1) / R k` from stage `k`). -/
noncomputable def sequentialCoxianMatrix {L : ℕ} (Λ : ℝ) (R : Fin L → ℝ) :
    Matrix (Fin L) (Fin L) ℝ :=
  fun i j =>
    if i = j then -Λ
    else if i.val = j.val + 1 then Λ * (R i / R j)
    else 0

lemma sequentialCoxianMatrix_isMetzler {L : ℕ} {Λ : ℝ} (hΛ : 0 ≤ Λ)
    {R : Fin L → ℝ} (hR : ∀ k, 0 < R k) :
    IsMetzler (sequentialCoxianMatrix Λ R) := by
  intro i j hij
  simp only [sequentialCoxianMatrix, if_neg hij]
  split_ifs
  · exact mul_nonneg hΛ (div_nonneg (hR i).le (hR j).le)
  · exact le_rfl

/-- Similarity identity: `sequentialCoxianMatrix Λ R = D * (-Λ I + Λ N) * D⁻¹` for `D = diag R`. -/
lemma sequentialCoxianMatrix_eq_conj {L : ℕ} (Λ : ℝ) {R : Fin L → ℝ} (hR : ∀ k, R k ≠ 0) :
    sequentialCoxianMatrix Λ R =
      Matrix.diagonal R *
        ((-Λ) • (1 : Matrix (Fin L) (Fin L) ℝ) + Λ • shiftMatrix L) *
      Matrix.diagonal (fun k => (R k)⁻¹) := by
  ext i j
  rw [Matrix.mul_diagonal, Matrix.diagonal_mul]
  simp only [sequentialCoxianMatrix, Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply,
    shiftMatrix, smul_eq_mul]
  by_cases hij : i = j
  · subst hij
    have hne : ¬ (i.val = i.val + 1) := by omega
    simp only [↓reduceIte, hne, mul_one, mul_zero, add_zero]
    field_simp [hR i]
  · simp only [if_neg hij, mul_zero, zero_add]
    split_ifs with hs
    · field_simp [hR j]
    · ring

/-- Exact closed-form state occupation vector `exp(t • T_Cox) e₀` for the sequential Coxian chain. -/
theorem sequentialCoxian_exp_e0 {L : ℕ} [NeZero L] (Λ t : ℝ)
    {R : Fin L → ℝ} (hR : ∀ k, R k ≠ 0)
    (hR0 : R ⟨0, Nat.pos_of_ne_zero (NeZero.ne L)⟩ = 1) (k : Fin L) :
    NormedSpace.exp (t • sequentialCoxianMatrix Λ R) k ⟨0, Nat.pos_of_ne_zero (NeZero.ne L)⟩ =
      R k * (Λ * t) ^ k.val * Real.exp (-(Λ * t)) / (k.val.factorial : ℝ) := by
  let D : Matrix (Fin L) (Fin L) ℝ := Matrix.diagonal R
  let Dinv : Matrix (Fin L) (Fin L) ℝ := Matrix.diagonal (fun i => (R i)⁻¹)
  have hDDinv : D * Dinv = 1 := by
    ext i j
    rw [Matrix.diagonal_mul_diagonal]
    by_cases hij : i = j
    · subst hij; simp [mul_inv_cancel₀ (hR i)]
    · simp [Matrix.diagonal_apply_ne _ hij, Matrix.one_apply_ne hij]
  have hDinvD : Dinv * D = 1 := by
    ext i j
    rw [Matrix.diagonal_mul_diagonal]
    by_cases hij : i = j
    · subst hij; simp [inv_mul_cancel₀ (hR i)]
    · simp [Matrix.diagonal_apply_ne _ hij, Matrix.one_apply_ne hij]
  let uD : (Matrix (Fin L) (Fin L) ℝ)ˣ := ⟨D, Dinv, hDDinv, hDinvD⟩
  let B : Matrix (Fin L) (Fin L) ℝ :=
    t • ((-Λ) • (1 : Matrix (Fin L) (Fin L) ℝ) + Λ • shiftMatrix L)
  have hconj : t • sequentialCoxianMatrix Λ R = (uD : Matrix (Fin L) (Fin L) ℝ) * B * (↑(uD⁻¹) : Matrix (Fin L) (Fin L) ℝ) := by
    change t • sequentialCoxianMatrix Λ R = D * B * Dinv
    rw [sequentialCoxianMatrix_eq_conj Λ hR]
    ext i j
    simp only [B, D, Dinv, Matrix.smul_apply, Matrix.mul_diagonal, Matrix.diagonal_mul,
      Matrix.add_apply, Matrix.one_apply, smul_eq_mul]
    ring
  rw [hconj, Matrix.exp_units_conj]
  change (D * NormedSpace.exp B * Dinv) k ⟨0, Nat.pos_of_ne_zero (NeZero.ne L)⟩ = _
  rw [Matrix.mul_diagonal, Matrix.diagonal_mul]
  simp only [B, exp_erlang_chain_apply, hR0, inv_one, mul_one]
  ring

/-- Exact exit sub-density of the sequential Coxian chain under mark-`e` exit weights `b_e`:
`∑_k (Λ b_{e,k} / R_k) (exp(t • T_Cox) e₀)_k = ∑_k b_{e,k} Erlang(t; k+1, Λ)`. -/
theorem sequentialCoxian_exit_density {L : ℕ} [NeZero L] (Λ t : ℝ)
    {R b : Fin L → ℝ} (hR : ∀ k, R k ≠ 0)
    (hR0 : R ⟨0, Nat.pos_of_ne_zero (NeZero.ne L)⟩ = 1) :
    ∑ k : Fin L, (Λ * (b k / R k)) *
        NormedSpace.exp (t • sequentialCoxianMatrix Λ R) k ⟨0, Nat.pos_of_ne_zero (NeZero.ne L)⟩ =
      ∑ k : Fin L, b k * erlangDensity Λ k.val t := by
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [sequentialCoxian_exp_e0 Λ t hR hR0 k]
  simp only [erlangDensity, pow_succ, mul_pow]
  have hRk : R k ≠ 0 := hR k
  field_simp [hRk]

end SequentialCoxianSemigroup

section WeakAtomApproximation

/-- Constructive Erlang atom approximation (SI Section A.1): for `t ≥ 0` and rate `Λ > 0`,
taking `r = max 1 ⌈Λ t⌉` gives mean `r / Λ` within `1 / Λ` of `t` and variance `r / Λ² → 0`. -/
theorem mixedErlang_atom_approx {t Λ : ℝ} (ht : 0 ≤ t) (hΛ : 0 < Λ) :
    let r : ℕ := max 1 ⌈Λ * t⌉₊
    |(r : ℝ) / Λ - t| ≤ 1 / Λ ∧
    (r : ℝ) / Λ ^ 2 ≤ (t + 1 / Λ) / Λ := by
  intro r
  have hr_ge : Λ * t ≤ (r : ℝ) := by
    have h1 : Λ * t ≤ (⌈Λ * t⌉₊ : ℝ) := Nat.le_ceil (Λ * t)
    have h2 : (⌈Λ * t⌉₊ : ℝ) ≤ (r : ℝ) := by exact_mod_cast le_max_right 1 ⌈Λ * t⌉₊
    linarith
  have hr_le : (r : ℝ) ≤ Λ * t + 1 := by
    have h1 : (⌈Λ * t⌉₊ : ℝ) < Λ * t + 1 := Nat.ceil_lt_add_one (mul_nonneg hΛ.le ht)
    have hmax : (r : ℝ) = max (1 : ℝ) (⌈Λ * t⌉₊ : ℝ) := by
      simp [r, Nat.cast_max]
    rw [hmax]
    exact max_le (by nlinarith) h1.le
  constructor
  · rw [abs_le]
    constructor
    · rw [le_sub_iff_add_le, le_div_iff₀ hΛ]
      have hneg : (-(1 / Λ) + t) * Λ = Λ * t - 1 := by field_simp [hΛ.ne']; ring
      linarith
    · rw [sub_le_iff_le_add, div_le_iff₀ hΛ]
      have hsub : (1 / Λ + t) * Λ = Λ * t + 1 := by field_simp [hΛ.ne']; ring
      linarith
  · rw [div_le_div_iff₀ (sq_pos_of_pos hΛ) hΛ]
    have h1 : (t + 1 / Λ) * Λ ^ 2 = (Λ * t + 1) * Λ := by field_simp [hΛ.ne']
    rw [h1]
    exact mul_le_mul_of_nonneg_right hr_le hΛ.le

end WeakAtomApproximation

end DRN
