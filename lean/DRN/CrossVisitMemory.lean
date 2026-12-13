import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Probability.ConditionalProbability
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Tactic
import DRN.MathlibExt.MetzlerSemigroup
import DRN.MathlibExt.InformationDivergence

/-!
# Cross-Visit Persistence, Return Covariance, and Effective-Age Progression

Formalizes **Proposition 4** (`prop:memory`) and the **Effective-Age vs. Non-Commutativity**
analysis from Supplementary Section A.4:

* `DRN.signTransition`, `DRN.signTransition_stationary`, `DRN.signTransition_pow`, and
  `DRN.signChain_mean_and_lag_corr`: 2-state latent sign Markov chain
  `P_ρ = ρ I + ((1 - ρ) / 2) 1 1ᵀ` with exact stationarity `(1/2, 1/2)`, `P_ρ^ℓ = P_{ρ^ℓ}`,
  `E[Z_r] = 0`, and `E[Z_r Z_{r+ℓ}] = ρ^ℓ`.
* `DRN.signChainMeasure`: explicit finite-horizon stationary Markov probability measure on
  `Fin (N + 1) → Fin 2` realizing the exact single-time and lag-`ℓ` two-time marginals.
* `DRN.single_visit_law_invariant` and `DRN.single_visit_law_invariant_measure`:
  measure-theoretic invariance of every single-visit sojourn law `(X_r, T_r)` to `ρ ∈ [-1, 1]`.
* `DRN.prop_memory_return_covariance`: **Proposition 4 (`prop:memory`, Part 1)** —
  full measure-theoretic derivation via product independence, conditional probability `μ[|E]`,
  `MeasureTheory.condExp` tower property, and `signChainMeasure` yielding
  `Cov(T_r, T_{r+ℓ} | X_r = i, X_{r+ℓ} = j) = δ² ρ^ℓ m_i m_j`.
* `DRN.prop_memory_excess_log_loss`: **Proposition 4 (`prop:memory`, Part 2)** —
  exact equal-prior minimum (with attainment and `iff` characterization at `q = ½(p₀ + p₁)`)
  and minimax excess log-loss lower bound `JS(p₀, p₁)`.
* `DRN.effective_age_ode_solution`, `DRN.effective_age_hazard_scaling`, and
  `DRN.aged_cohort_semigroup_propagation`: exact equivalence of scalar effective age
  `a_eff(t) = ∫₀ᵗ r(s) ds` under proportional generator scaling `T(u) = r(u) T₀`.
* `DRN.noncommuting_exp_order_sensitivity`: exact two-duration leading-commutator asymptotics
  `(t₁ t₂)⁻¹ (exp(t₂ T₂) exp(t₁ T₁) - exp(t₁ T₁) exp(t₂ T₂)) → [T₂, T₁]` and universal
  small-duration separation `∃ ε > 0, ∀ t₁, t₂ ∈ (0, ε), exp(t₂ T₂) exp(t₁ T₁) ≠ exp(t₁ T₁) exp(t₂ T₂)`.
-/

namespace DRN

open scoped BigOperators Matrix ProbabilityTheory
open Matrix MeasureTheory Filter Topology

section LatentSignChain

/-- Two-state symmetric latent sign Markov transition matrix
`P_ρ = ρ I + ((1 - ρ) / 2) 1 1ᵀ` on `Fin 2` (encoding states `+1` at `0` and `-1` at `1`). -/
noncomputable def signTransition (ρ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  fun i j => if i = j then (1 + ρ) / 2 else (1 - ρ) / 2

/-- Uniform stationary distribution `(1/2, 1/2)` on `{+1, -1}`. -/
noncomputable def unifSign : Fin 2 → ℝ := fun _ => (1 / 2 : ℝ)

/-- Signed value `z(0) = +1`, `z(1) = -1`. -/
def signVal : Fin 2 → ℝ := fun i => if i = 0 then 1 else -1

lemma signTransition_colStochastic {ρ : ℝ} (hρ_lo : -1 ≤ ρ) (hρ_hi : ρ ≤ 1) :
    IsColStochastic (signTransition ρ) := by
  refine ⟨fun i j => ?_, fun j => ?_⟩
  · simp only [signTransition]
    split_ifs <;> linarith
  · fin_cases j <;> simp [signTransition, Fin.sum_univ_two] <;> ring

lemma unifSign_inSimplex : InSimplex unifSign := by
  refine ⟨fun _ => by unfold unifSign; norm_num, ?_⟩
  simp [unifSign]

/-- Stationarity of `(1/2, 1/2)` under `P_ρ` for every `ρ : ℝ`. -/
theorem signTransition_stationary (ρ : ℝ) :
    (signTransition ρ).mulVec unifSign = unifSign := by
  ext i
  fin_cases i <;>
    simp [Matrix.mulVec, dotProduct, signTransition, unifSign, Fin.sum_univ_two] <;> ring

/-- Exact semigroup law: `P_ρ₁ * P_ρ₂ = P_{ρ₁ ρ₂}`. -/
lemma signTransition_mul (ρ₁ ρ₂ : ℝ) :
    signTransition ρ₁ * signTransition ρ₂ = signTransition (ρ₁ * ρ₂) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Matrix.mul_apply, signTransition, Fin.sum_univ_two] <;> ring

/-- Exact `ℓ`-step transition matrix: `P_ρ^ℓ = P_{ρ^ℓ}`. -/
theorem signTransition_pow (ρ : ℝ) : ∀ ℓ : ℕ, (signTransition ρ) ^ ℓ = signTransition (ρ ^ ℓ)
  | 0 => by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [signTransition]
  | ℓ + 1 => by
    rw [pow_succ, signTransition_pow ρ ℓ, signTransition_mul, pow_succ]

/-- Exact mean `E[Z_r] = 0` and lag-`ℓ` correlation `E[Z_r Z_{r+ℓ}] = ρ^ℓ` under the
stationary 2-state chain `P_ρ`. -/
theorem signChain_mean_and_lag_corr (ρ : ℝ) (ℓ : ℕ) :
    (∑ a : Fin 2, unifSign a * signVal a = 0) ∧
    (∑ a : Fin 2, ∑ b : Fin 2,
      unifSign a * ((signTransition ρ) ^ ℓ) b a * (signVal a * signVal b) = ρ ^ ℓ) := by
  constructor
  · simp [unifSign, signVal, Fin.sum_univ_two]
  · rw [signTransition_pow]
    simp [unifSign, signVal, signTransition, Fin.sum_univ_two]
    ring

/-- **Proposition 4 (`prop:memory`, Single-visit kernel invariance)**:
At any visit index `r`, `(P_ρ^r) (1/2, 1/2) = (1/2, 1/2)` independently of `ρ`. -/
theorem single_visit_law_invariant (ρ : ℝ) (r : ℕ) (δ v : ℝ) (φ : ℝ → ℝ) :
    ∑ a : Fin 2, ((signTransition ρ) ^ r).mulVec unifSign a * φ ((1 + δ * signVal a) * v) =
      (1 / 2 : ℝ) * φ ((1 + δ) * v) + (1 / 2 : ℝ) * φ ((1 - δ) * v) := by
  rw [signTransition_pow, signTransition_stationary]
  simp only [unifSign, signVal, Fin.sum_univ_two, Fin.isValue, ↓reduceIte, Fin.one_eq_zero_iff,
    mul_one]
  norm_num
  rw [show (1 + -δ) * v = (1 - δ) * v by ring]

/-- Finite-horizon path probability of the stationary 2-state Markov chain `P_ρ`
on `Fin (n + 1) → Fin 2`. -/
noncomputable def signPathProb (ρ : ℝ) : ∀ n : ℕ, (Fin (n + 1) → Fin 2) → ℝ
  | 0, z => unifSign (z 0)
  | n + 1, z =>
      signPathProb ρ n (Fin.init z) *
        signTransition ρ (z (Fin.last (n + 1))) (z (Fin.castSucc (Fin.last n)))

lemma signPathProb_nonneg {ρ : ℝ} (hρ_lo : -1 ≤ ρ) (hρ_hi : ρ ≤ 1) :
    ∀ (n : ℕ) (z : Fin (n + 1) → Fin 2), 0 ≤ signPathProb ρ n z
  | 0, z => unifSign_inSimplex.1 (z 0)
  | n + 1, z =>
      mul_nonneg (signPathProb_nonneg hρ_lo hρ_hi n (Fin.init z))
        ((signTransition_colStochastic hρ_lo hρ_hi).1 _ _)

private lemma sum_fin_succ_fun {n : ℕ} {α : Type*} [AddCommMonoid α]
    (f : (Fin (n + 2) → Fin 2) → α) :
    ∑ z : Fin (n + 2) → Fin 2, f z =
      ∑ z₀ : Fin (n + 1) → Fin 2, ∑ a : Fin 2, f (Fin.snoc (α := fun _ => Fin 2) z₀ a) := by
  let e : ((Fin (n + 1) → Fin 2) × Fin 2) ≃ (Fin (n + 2) → Fin 2) :=
    { toFun := fun p => Fin.snoc (α := fun _ => Fin 2) p.1 p.2
      invFun := fun z => (Fin.init z, z (Fin.last (n + 1)))
      left_inv := fun ⟨z₀, a⟩ => Prod.ext (Fin.init_snoc (α := fun _ => Fin 2) a z₀)
        (Fin.snoc_last (α := fun _ => Fin 2) a z₀)
      right_inv := fun z => Fin.snoc_init_self z }
  rw [← Fintype.sum_equiv e (fun p => f (e p)) f (fun _ => rfl), Fintype.sum_prod_type]
  rfl

lemma signPathProb_sum_last (ρ : ℝ) (n : ℕ) (z₀ : Fin (n + 1) → Fin 2) :
    ∑ a : Fin 2, signPathProb ρ (n + 1) (Fin.snoc (α := fun _ => Fin 2) z₀ a) =
      signPathProb ρ n z₀ := by
  have hterm : ∀ a : Fin 2,
      signPathProb ρ (n + 1) (Fin.snoc (α := fun _ => Fin 2) z₀ a) =
        signPathProb ρ n z₀ * signTransition ρ a (z₀ (Fin.last n)) := by
    intro a
    simp only [signPathProb, Fin.init_snoc, Fin.snoc_last, Fin.snoc_castSucc]
  simp_rw [hterm, ← Finset.mul_sum]
  have hcol : ∑ a : Fin 2, signTransition ρ a (z₀ (Fin.last n)) = 1 := by
    generalize z₀ (Fin.last n) = c
    fin_cases c <;> simp [signTransition, Fin.sum_univ_two] <;> ring
  rw [hcol, mul_one]

lemma sum_signPathProb (ρ : ℝ) : ∀ n : ℕ, ∑ z : Fin (n + 1) → Fin 2, signPathProb ρ n z = 1
  | 0 => by
      let e : Fin 2 ≃ (Fin 1 → Fin 2) :=
        { toFun := fun a _ => a
          invFun := fun z => z 0
          left_inv := fun _ => rfl
          right_inv := fun z => by ext i; fin_cases i; rfl }
      rw [← Fintype.sum_equiv e (fun a => signPathProb ρ 0 (e a)) (signPathProb ρ 0) (fun _ => rfl)]
      simpa [signPathProb, e] using unifSign_inSimplex.2
  | n + 1 => by
      rw [sum_fin_succ_fun]
      simp_rw [signPathProb_sum_last]
      exact sum_signPathProb ρ n

/-- Exact single-time marginal of `signPathProb`: `P(Z_r = a) = 1/2` for every `r` and `ρ`. -/
lemma signPathProb_marginal (ρ : ℝ) :
    ∀ (n : ℕ) (r : Fin (n + 1)) (a : Fin 2),
      ∑ z : Fin (n + 1) → Fin 2, (if z r = a then signPathProb ρ n z else 0) = unifSign a
  | 0, r, a => by
      let e : Fin 2 ≃ (Fin 1 → Fin 2) :=
        { toFun := fun b _ => b
          invFun := fun z => z 0
          left_inv := fun _ => rfl
          right_inv := fun z => by ext i; fin_cases i; rfl }
      rw [← Fintype.sum_equiv e (fun b => if e b r = a then signPathProb ρ 0 (e b) else 0) _
        (fun _ => rfl)]
      simp [e, signPathProb]
  | n + 1, r, a => by
      refine Fin.lastCases ?_ ?_ r
      · rw [sum_fin_succ_fun]
        have hstep : ∀ z₀ : Fin (n + 1) → Fin 2,
            ∑ b : Fin 2, (if Fin.snoc (α := fun _ => Fin 2) z₀ b (Fin.last (n + 1)) = a
              then signPathProb ρ (n + 1) (Fin.snoc (α := fun _ => Fin 2) z₀ b) else 0) =
            signPathProb ρ n z₀ * signTransition ρ a (z₀ (Fin.last n)) := by
          intro z₀
          simp only [Fin.snoc_last, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte,
            signPathProb, Fin.init_snoc, Fin.snoc_castSucc]
        simp_rw [hstep]
        have hsplit : ∑ z₀ : Fin (n + 1) → Fin 2,
            signPathProb ρ n z₀ * signTransition ρ a (z₀ (Fin.last n)) =
            ∑ c : Fin 2, signTransition ρ a c *
              ∑ z₀ : Fin (n + 1) → Fin 2,
                (if z₀ (Fin.last n) = c then signPathProb ρ n z₀ else 0) := by
          simp_rw [Finset.mul_sum]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun z₀ _ => ?_
          simp [mul_comm]
        rw [hsplit]
        simp_rw [signPathProb_marginal ρ n (Fin.last n)]
        have hstat := congrFun (signTransition_stationary ρ) a
        simpa [Matrix.mulVec, dotProduct] using hstat
      · intro r'
        rw [sum_fin_succ_fun]
        have hstep : ∀ z₀ : Fin (n + 1) → Fin 2,
            ∑ b : Fin 2, (if Fin.snoc (α := fun _ => Fin 2) z₀ b r'.castSucc = a
              then signPathProb ρ (n + 1) (Fin.snoc (α := fun _ => Fin 2) z₀ b) else 0) =
            if z₀ r' = a then signPathProb ρ n z₀ else 0 := by
          intro z₀
          simp only [Fin.snoc_castSucc]
          split_ifs
          · exact signPathProb_sum_last ρ n z₀
          · simp
        simp_rw [hstep]
        exact signPathProb_marginal ρ n r' a

/-- Exact two-time joint marginal of `signPathProb`: for any `r ≤ s`,
`P(Z_r = a, Z_s = b) = (1/2) * (P_ρ^{s - r})_{b, a}`. -/
lemma signPathProb_joint_marginal (ρ : ℝ) :
    ∀ (n : ℕ) (r s : Fin (n + 1)), r.val ≤ s.val → ∀ (a b : Fin 2),
      ∑ z : Fin (n + 1) → Fin 2,
        (if z r = a ∧ z s = b then signPathProb ρ n z else 0) =
      unifSign a * ((signTransition ρ) ^ (s.val - r.val)) b a
  | 0, r, s, _, a, b => by
      have hrs : r = s := by ext; omega
      subst hrs
      simp only [Nat.sub_self, pow_zero, Matrix.one_apply]
      let e : Fin 2 ≃ (Fin 1 → Fin 2) :=
        { toFun := fun c _ => c
          invFun := fun z => z 0
          left_inv := fun _ => rfl
          right_inv := fun z => by ext i; fin_cases i; rfl }
      rw [← Fintype.sum_equiv e (fun c => if e c r = a ∧ e c r = b then signPathProb ρ 0 (e c) else 0) _
        (fun _ => rfl)]
      fin_cases a <;> fin_cases b <;> simp [e, signPathProb, Fin.sum_univ_two]
  | n + 1, r, s, hrs, a, b => by
      revert hrs
      refine Fin.lastCases ?_ ?_ s
      · intro _
        by_cases heq : r.val = n + 1
        · have hr_last : r = Fin.last (n + 1) := Fin.ext heq
          subst hr_last
          simp only [Nat.sub_self, pow_zero, Matrix.one_apply]
          by_cases hab : b = a
          · subst hab
            simpa [and_self] using signPathProb_marginal ρ (n + 1) (Fin.last (n + 1)) b
          · have hzero : ∀ z : Fin (n + 2) → Fin 2,
                (if z (Fin.last (n + 1)) = a ∧ z (Fin.last (n + 1)) = b then signPathProb ρ (n + 1) z else 0) = 0 := by
              intro z
              split_ifs with h
              · exact absurd (h.2.symm.trans h.1) hab
              · rfl
            simp [hzero, hab]
        · have hr_lt : r.val < n + 1 := by have := r.isLt; omega
          let r' : Fin (n + 1) := ⟨r.val, hr_lt⟩
          have hr_eq : r = r'.castSucc := Fin.ext rfl
          rw [hr_eq]
          rw [sum_fin_succ_fun]
          have hstep : ∀ z₀ : Fin (n + 1) → Fin 2,
              ∑ c : Fin 2, (if Fin.snoc (α := fun _ => Fin 2) z₀ c r'.castSucc = a ∧
                  Fin.snoc (α := fun _ => Fin 2) z₀ c (Fin.last (n + 1)) = b
                then signPathProb ρ (n + 1) (Fin.snoc (α := fun _ => Fin 2) z₀ c) else 0) =
              if z₀ r' = a then signPathProb ρ n z₀ * signTransition ρ b (z₀ (Fin.last n)) else 0 := by
            intro z₀
            simp only [Fin.snoc_castSucc, Fin.snoc_last]
            by_cases hza : z₀ r' = a
            · simp only [hza, true_and, ↓reduceIte, Finset.sum_ite_eq', Finset.mem_univ,
                signPathProb, Fin.init_snoc, Fin.snoc_castSucc, Fin.snoc_last]
            · simp [hza]
          simp_rw [hstep]
          have hsplit : ∑ z₀ : Fin (n + 1) → Fin 2,
              (if z₀ r' = a then signPathProb ρ n z₀ * signTransition ρ b (z₀ (Fin.last n)) else 0) =
              ∑ c : Fin 2, signTransition ρ b c *
                ∑ z₀ : Fin (n + 1) → Fin 2,
                  (if z₀ r' = a ∧ z₀ (Fin.last n) = c then signPathProb ρ n z₀ else 0) := by
            simp_rw [Finset.mul_sum]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun z₀ _ => ?_
            by_cases hza : z₀ r' = a
            · simp [hza, mul_comm]
            · simp [hza]
          rw [hsplit]
          have hle_n : r'.val ≤ (Fin.last n).val := by simp [r']; omega
          simp_rw [signPathProb_joint_marginal ρ n r' (Fin.last n) hle_n a]
          have hsub : (Fin.last (n + 1)).val - r'.castSucc.val =
              ((Fin.last n).val - r'.val) + 1 := by simp [r']; omega
          rw [hsub, pow_succ', Matrix.mul_apply]
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun c _ => by ring
      · intro s' hrs
        have hr_lt : r.val < n + 1 := lt_of_le_of_lt hrs s'.isLt
        let r' : Fin (n + 1) := ⟨r.val, hr_lt⟩
        have hr_eq : r = r'.castSucc := Fin.ext rfl
        rw [hr_eq]
        rw [sum_fin_succ_fun]
        have hstep : ∀ z₀ : Fin (n + 1) → Fin 2,
            ∑ c : Fin 2, (if Fin.snoc (α := fun _ => Fin 2) z₀ c r'.castSucc = a ∧
                Fin.snoc (α := fun _ => Fin 2) z₀ c s'.castSucc = b
              then signPathProb ρ (n + 1) (Fin.snoc (α := fun _ => Fin 2) z₀ c) else 0) =
            if z₀ r' = a ∧ z₀ s' = b then signPathProb ρ n z₀ else 0 := by
          intro z₀
          simp only [Fin.snoc_castSucc]
          split_ifs
          · exact signPathProb_sum_last ρ n z₀
          · simp
        simp_rw [hstep]
        exact signPathProb_joint_marginal ρ n r' s' hrs a b

/-- Explicit stationary Markov probability measure on finite sign paths `Fin (n + 1) → Fin 2`. -/
noncomputable def signChainMeasure (ρ : ℝ) (n : ℕ) : Measure (Fin (n + 1) → Fin 2) :=
  ∑ z : Fin (n + 1) → Fin 2, ENNReal.ofReal (signPathProb ρ n z) • Measure.dirac z

lemma signChainMeasure_isProbabilityMeasure {ρ : ℝ} (hρ_lo : -1 ≤ ρ) (hρ_hi : ρ ≤ 1) (n : ℕ) :
    IsProbabilityMeasure (signChainMeasure ρ n) := by
  refine ⟨?_⟩
  simp only [signChainMeasure, Measure.coe_finsetSum, Finset.sum_apply, Measure.coe_smul,
    Pi.smul_apply, smul_eq_mul, Measure.dirac_apply' _ MeasurableSet.univ, Set.indicator_univ,
    Pi.one_apply, mul_one]
  rw [← ENNReal.ofReal_sum_of_nonneg (fun z _ => signPathProb_nonneg hρ_lo hρ_hi n z),
    sum_signPathProb, ENNReal.ofReal_one]

lemma integral_signChainMeasure {ρ : ℝ} (hρ_lo : -1 ≤ ρ) (hρ_hi : ρ ≤ 1) (n : ℕ)
    (g : (Fin (n + 1) → Fin 2) → ℝ) :
    ∫ z, g z ∂(signChainMeasure ρ n) = ∑ z : Fin (n + 1) → Fin 2, signPathProb ρ n z * g z := by
  haveI : ∀ z : Fin (n + 1) → Fin 2,
      IsFiniteMeasure (ENNReal.ofReal (signPathProb ρ n z) • Measure.dirac z) := fun z =>
    ⟨by simp [ENNReal.ofReal_lt_top]⟩
  rw [signChainMeasure, integral_finsetSum_measure (fun z _ => Integrable.of_finite)]
  refine Finset.sum_congr rfl fun z _ => ?_
  rw [integral_smul_measure, integral_dirac,
    ENNReal.toReal_ofReal (signPathProb_nonneg hρ_lo hρ_hi n z), smul_eq_mul]

/-- Exact mean `∫ Z_r = 0` and lag-`ℓ` correlation `∫ Z_r Z_{r+ℓ} = ρ^ℓ` under the
stationary Markov measure `signChainMeasure ρ n`. -/
theorem signChainMeasure_moments {ρ : ℝ} (hρ_lo : -1 ≤ ρ) (hρ_hi : ρ ≤ 1) {n : ℕ}
    (r s : Fin (n + 1)) (hrs : r.val ≤ s.val) :
    (∫ z, signVal (z r) ∂(signChainMeasure ρ n) = 0) ∧
    (∫ z, signVal (z s) ∂(signChainMeasure ρ n) = 0) ∧
    (∫ z, signVal (z r) * signVal (z s) ∂(signChainMeasure ρ n) = ρ ^ (s.val - r.val)) := by
  have h1 : ∀ k : Fin (n + 1), ∫ z, signVal (z k) ∂(signChainMeasure ρ n) = 0 := by
    intro k
    rw [integral_signChainMeasure hρ_lo hρ_hi]
    have hgroup : ∑ z : Fin (n + 1) → Fin 2, signPathProb ρ n z * signVal (z k) =
        ∑ a : Fin 2, (∑ z : Fin (n + 1) → Fin 2, if z k = a then signPathProb ρ n z else 0) *
          signVal a := by
      simp_rw [Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun z _ => by simp
    rw [hgroup]
    simp_rw [signPathProb_marginal ρ n k]
    exact (signChain_mean_and_lag_corr ρ 0).1
  refine ⟨h1 r, h1 s, ?_⟩
  rw [integral_signChainMeasure hρ_lo hρ_hi]
  have hgroup : ∑ z : Fin (n + 1) → Fin 2, signPathProb ρ n z * (signVal (z r) * signVal (z s)) =
      ∑ a : Fin 2, ∑ b : Fin 2,
        (∑ z : Fin (n + 1) → Fin 2, if z r = a ∧ z s = b then signPathProb ρ n z else 0) *
        (signVal a * signVal b) := by
    have hinner : ∀ z : Fin (n + 1) → Fin 2,
        signPathProb ρ n z * (signVal (z r) * signVal (z s)) =
          ∑ a : Fin 2, ∑ b : Fin 2,
            (if z r = a ∧ z s = b then signPathProb ρ n z else 0) * (signVal a * signVal b) := by
      intro z
      rw [Finset.sum_eq_single (z r)]
      · rw [Finset.sum_eq_single (z s)]
        · simp
        · intro b _ hb; simp [Ne.symm hb]
        · intro h; exact (h (Finset.mem_univ _)).elim
      · intro a _ ha
        refine Finset.sum_eq_zero fun b _ => ?_
        simp [Ne.symm ha]
      · intro h; exact (h (Finset.mem_univ _)).elim
    simp_rw [hinner]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => (Finset.sum_mul _ _ _).symm
  rw [hgroup]
  simp_rw [signPathProb_joint_marginal ρ n r s hrs]
  exact (signChain_mean_and_lag_corr ρ (s.val - r.val)).2

/-- **Proposition 4 (`prop:memory`, Measure-theoretic single-visit indistinguishability)**:
On the product space `(Fin (n + 1) → Fin 2) × Ω_XV` with product measure
`μ_ρ = (signChainMeasure ρ n).prod μ_XV`, the pushforward law of every single-visit pair
`(X_r, (1 + δ Z_r) V_r)` is identically independent of `ρ ∈ [-1, 1]`. -/
theorem single_visit_law_invariant_measure {Ω_XV V : Type*}
    [MeasurableSpace Ω_XV] [MeasurableSpace V]
    {μ_XV : Measure Ω_XV} [IsProbabilityMeasure μ_XV]
    {n : ℕ} (r : Fin (n + 1)) (δ : ℝ)
    (X : Ω_XV → Fin (n + 1) → V) (U : Ω_XV → Fin (n + 1) → ℝ)
    (hX : Measurable (fun ω => X ω r)) (hU : Measurable (fun ω => U ω r))
    {ρ₁ ρ₂ : ℝ} (hρ₁_lo : -1 ≤ ρ₁) (hρ₁_hi : ρ₁ ≤ 1)
    (hρ₂_lo : -1 ≤ ρ₂) (hρ₂_hi : ρ₂ ≤ 1) :
    let F : (Fin (n + 1) → Fin 2) × Ω_XV → V × ℝ :=
      fun ω => (X ω.2 r, (1 + δ * signVal (ω.1 r)) * U ω.2 r)
    Measure.map F ((signChainMeasure ρ₁ n).prod μ_XV) =
      Measure.map F ((signChainMeasure ρ₂ n).prod μ_XV) := by
  intro F
  haveI : IsProbabilityMeasure (signChainMeasure ρ₁ n) :=
    signChainMeasure_isProbabilityMeasure hρ₁_lo hρ₁_hi n
  haveI : IsProbabilityMeasure (signChainMeasure ρ₂ n) :=
    signChainMeasure_isProbabilityMeasure hρ₂_lo hρ₂_hi n
  have hF_meas : Measurable F := by
    refine Measurable.prodMk (hX.comp measurable_snd) ?_
    have hZ : Measurable (fun ω : (Fin (n + 1) → Fin 2) × Ω_XV => 1 + δ * signVal (ω.1 r)) :=
      measurable_const.add
        (measurable_const.mul ((measurable_of_finite (fun z : Fin (n + 1) → Fin 2 => signVal (z r))).comp measurable_fst))
    exact hZ.mul (hU.comp measurable_snd)
  ext S hS
  rw [Measure.map_apply hF_meas hS, Measure.map_apply hF_meas hS]
  have hpre : ∀ ρ : ℝ, -1 ≤ ρ → ρ ≤ 1 →
      ((signChainMeasure ρ n).prod μ_XV) (F ⁻¹' S) =
        ∑ a : Fin 2, ENNReal.ofReal (unifSign a) *
          μ_XV {ω | (X ω r, (1 + δ * signVal a) * U ω r) ∈ S} := by
    intro ρ hlo hhi
    haveI : IsProbabilityMeasure (signChainMeasure ρ n) :=
      signChainMeasure_isProbabilityMeasure hlo hhi n
    rw [Measure.prod_apply (hF_meas hS)]
    have hsum : ∫⁻ z, μ_XV (Prod.mk z ⁻¹' (F ⁻¹' S)) ∂(signChainMeasure ρ n) =
        ∑ z : Fin (n + 1) → Fin 2, ENNReal.ofReal (signPathProb ρ n z) *
          μ_XV {ω | (X ω r, (1 + δ * signVal (z r)) * U ω r) ∈ S} := by
      simp only [signChainMeasure, lintegral_finsetSum_measure, lintegral_smul_measure,
        lintegral_dirac, smul_eq_mul]
      rfl
    rw [hsum]
    have hgroup : ∑ z : Fin (n + 1) → Fin 2, ENNReal.ofReal (signPathProb ρ n z) *
          μ_XV {ω | (X ω r, (1 + δ * signVal (z r)) * U ω r) ∈ S} =
        ∑ a : Fin 2, (∑ z : Fin (n + 1) → Fin 2,
            if z r = a then ENNReal.ofReal (signPathProb ρ n z) else 0) *
          μ_XV {ω | (X ω r, (1 + δ * signVal a) * U ω r) ∈ S} := by
      simp_rw [Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun z _ => by simp
    rw [hgroup]
    refine Finset.sum_congr rfl fun a _ => ?_
    congr 1
    have hite : ∀ z : Fin (n + 1) → Fin 2,
        (if z r = a then ENNReal.ofReal (signPathProb ρ n z) else 0) =
          ENNReal.ofReal (if z r = a then signPathProb ρ n z else 0) := fun z => by
      split_ifs <;> simp
    simp_rw [hite]
    rw [← ENNReal.ofReal_sum_of_nonneg (fun z _ => by
      split_ifs; exact signPathProb_nonneg hlo hhi n z; exact le_rfl),
      signPathProb_marginal ρ n r a]
  rw [hpre ρ₁ hρ₁_lo hρ₁_hi, hpre ρ₂ hρ₂_lo hρ₂_hi]

end LatentSignChain

section Proposition4CovarianceAndJS

/-- **Proposition 4 (`prop:memory`, Part 1 — Measure-theoretic return covariance via Markov
chain, independence, conditioning, and tower property)**:
On the product space `(Fin (n + 1) → Fin 2) × Ω_XV` with product probability measure
`μ = (signChainMeasure ρ n).prod μ_XV` (so the stationary latent sign chain `(Z_k)` is
independent of `((X_k), (V_k))`), suppose the base sojourns `(V_k)` are conditionally
independent given the state trajectory `X` with `E[V_k | X] = m (X_k)` (expressed via
`MeasureTheory.condExp` on `mX = comap X`). Conditioned on the event
`E = {ω | X_r = i ∧ X_{r+ℓ} = j}` of positive probability (`ν = μ[|E]`), the observed visits
`T_r = (1 + δ Z_r) V_r` and `T_{r+ℓ} = (1 + δ Z_{r+ℓ}) V_{r+ℓ}` satisfy:
1. `E_ν[T_r] = m i` and `E_ν[T_{r+ℓ}] = m j`,
2. `E_ν[T_r T_{r+ℓ}] = (1 + δ² ρ^ℓ) m_i m_j`,
3. `Cov_ν(T_r, T_{r+ℓ}) = E_ν[(T_r - m_i)(T_{r+ℓ} - m_j)] = δ² ρ^ℓ m_i m_j`. -/
theorem prop_memory_return_covariance
    {Ω_XV V : Type*} [mXV : MeasurableSpace Ω_XV] [MeasurableSpace V]
    [MeasurableSingletonClass V]
    {μ_XV : Measure Ω_XV} [IsProbabilityMeasure μ_XV]
    {n r ℓ : ℕ} (hidx : r + ℓ ≤ n)
    {ρ δ : ℝ} (hρ_lo : -1 ≤ ρ) (hρ_hi : ρ ≤ 1)
    (X : Ω_XV → Fin (n + 1) → V) (hX : Measurable X)
    (U : Ω_XV → Fin (n + 1) → ℝ) (m : V → ℝ) (i j : V)
    (hInt_U1 : Integrable (fun ω => U ω ⟨r, by omega⟩) μ_XV)
    (hInt_U2 : Integrable (fun ω => U ω ⟨r + ℓ, by omega⟩) μ_XV)
    (hInt_U12 : Integrable (fun ω => U ω ⟨r, by omega⟩ * U ω ⟨r + ℓ, by omega⟩) μ_XV)
    -- Tower-property conditional expectation hypotheses given the full state trajectory `X`
    (hcond_1 : μ_XV[fun ω => U ω ⟨r, by omega⟩ | MeasurableSpace.comap X inferInstance] =ᵐ[μ_XV]
      fun ω => m (X ω ⟨r, by omega⟩))
    (hcond_2 : μ_XV[fun ω => U ω ⟨r + ℓ, by omega⟩ | MeasurableSpace.comap X inferInstance] =ᵐ[μ_XV]
      fun ω => m (X ω ⟨r + ℓ, by omega⟩))
    (hcond_12 : μ_XV[fun ω => U ω ⟨r, by omega⟩ * U ω ⟨r + ℓ, by omega⟩ |
        MeasurableSpace.comap X inferInstance] =ᵐ[μ_XV]
      fun ω => m (X ω ⟨r, by omega⟩) * m (X ω ⟨r + ℓ, by omega⟩))
    (hE_pos : μ_XV {ω | X ω ⟨r, by omega⟩ = i ∧ X ω ⟨r + ℓ, by omega⟩ = j} ≠ 0) :
    let μ := (signChainMeasure ρ n).prod μ_XV
    let rFin : Fin (n + 1) := ⟨r, by omega⟩
    let sFin : Fin (n + 1) := ⟨r + ℓ, by omega⟩
    let E : Set ((Fin (n + 1) → Fin 2) × Ω_XV) :=
      {ω | X ω.2 rFin = i ∧ X ω.2 sFin = j}
    let ν := μ[|E]
    let T₁ : (Fin (n + 1) → Fin 2) × Ω_XV → ℝ :=
      fun ω => (1 + δ * signVal (ω.1 rFin)) * U ω.2 rFin
    let T₂ : (Fin (n + 1) → Fin 2) × Ω_XV → ℝ :=
      fun ω => (1 + δ * signVal (ω.1 sFin)) * U ω.2 sFin
    (∫ ω, T₁ ω ∂ν = m i) ∧
    (∫ ω, T₂ ω ∂ν = m j) ∧
    (∫ ω, T₁ ω * T₂ ω ∂ν = (1 + δ ^ 2 * ρ ^ ℓ) * (m i * m j)) ∧
    (∫ ω, (T₁ ω - m i) * (T₂ ω - m j) ∂ν = δ ^ 2 * ρ ^ ℓ * m i * m j) := by
  intro μ rFin sFin E ν T₁ T₂
  have hmX_le : MeasurableSpace.comap X inferInstance ≤ mXV := hX.comap_le
  haveI : SigmaFinite (μ_XV.trim hmX_le) := (isFiniteMeasure_trim hmX_le).toSigmaFinite
  haveI : IsProbabilityMeasure (signChainMeasure ρ n) :=
    signChainMeasure_isProbabilityMeasure hρ_lo hρ_hi n
  let E_XV : Set Ω_XV := {ω | X ω rFin = i ∧ X ω sFin = j}
  have hE_eq : E = Set.univ ×ˢ E_XV := by ext ⟨z, ω⟩; simp [E, E_XV]
  have hE_XV_mX : MeasurableSet[MeasurableSpace.comap X inferInstance] E_XV := by
    refine ⟨{x : Fin (n + 1) → V | x rFin = i ∧ x sFin = j}, ?_, rfl⟩
    have h1 : MeasurableSet ((fun x : Fin (n + 1) → V => x rFin) ⁻¹' {i}) :=
      measurable_pi_apply rFin (measurableSet_singleton i)
    have h2 : MeasurableSet ((fun x : Fin (n + 1) → V => x sFin) ⁻¹' {j}) :=
      measurable_pi_apply sFin (measurableSet_singleton j)
    exact h1.inter h2
  have hE_XV_meas : MeasurableSet E_XV := hmX_le _ hE_XV_mX
  have hE_XV_ne_top : μ_XV E_XV ≠ ⊤ := measure_ne_top μ_XV E_XV
  have hE_XV_pos_real : 0 < (μ_XV E_XV).toReal :=
    ENNReal.toReal_pos hE_pos hE_XV_ne_top
  -- Step 1: Tower property via `setIntegral_condExp` derives conditional base-sojourn moments!
  have hU1_cond : ∫ ω, U ω rFin ∂(μ_XV[|E_XV]) = m i := by
    rw [ProbabilityTheory.cond, integral_smul_measure, smul_eq_mul,
      ENNReal.toReal_inv, ← setIntegral_condExp hmX_le hInt_U1 hE_XV_mX]
    have hcongr : ∫ ω in E_XV, μ_XV[fun ω => U ω rFin | MeasurableSpace.comap X inferInstance] ω ∂μ_XV =
        ∫ ω in E_XV, m i ∂μ_XV := by
      refine setIntegral_congr_ae hE_XV_meas ?_
      filter_upwards [hcond_1] with ω hω hmem
      rw [hω, hmem.1]
    rw [hcongr, setIntegral_const, smul_eq_mul, Measure.real,
      inv_mul_cancel_left₀ hE_XV_pos_real.ne']
  have hU2_cond : ∫ ω, U ω sFin ∂(μ_XV[|E_XV]) = m j := by
    rw [ProbabilityTheory.cond, integral_smul_measure, smul_eq_mul,
      ENNReal.toReal_inv, ← setIntegral_condExp hmX_le hInt_U2 hE_XV_mX]
    have hcongr : ∫ ω in E_XV, μ_XV[fun ω => U ω sFin | MeasurableSpace.comap X inferInstance] ω ∂μ_XV =
        ∫ ω in E_XV, m j ∂μ_XV := by
      refine setIntegral_congr_ae hE_XV_meas ?_
      filter_upwards [hcond_2] with ω hω hmem
      rw [hω, hmem.2]
    rw [hcongr, setIntegral_const, smul_eq_mul, Measure.real,
      inv_mul_cancel_left₀ hE_XV_pos_real.ne']
  have hU12_cond : ∫ ω, U ω rFin * U ω sFin ∂(μ_XV[|E_XV]) = m i * m j := by
    rw [ProbabilityTheory.cond, integral_smul_measure, smul_eq_mul,
      ENNReal.toReal_inv, ← setIntegral_condExp hmX_le hInt_U12 hE_XV_mX]
    have hcongr : ∫ ω in E_XV,
        μ_XV[fun ω => U ω rFin * U ω sFin | MeasurableSpace.comap X inferInstance] ω ∂μ_XV =
        ∫ ω in E_XV, m i * m j ∂μ_XV := by
      refine setIntegral_congr_ae hE_XV_meas ?_
      filter_upwards [hcond_12] with ω hω hmem
      rw [hω, hmem.1, hmem.2]
    rw [hcongr, setIntegral_const, smul_eq_mul, Measure.real,
      inv_mul_cancel_left₀ hE_XV_pos_real.ne']
  -- Step 2: Conditioned product measure factors as `ν = (signChainMeasure ρ n).prod (μ_XV[|E_XV])`!
  let ν_XV := μ_XV[|E_XV]
  haveI : IsProbabilityMeasure ν_XV := ProbabilityTheory.cond_isProbabilityMeasure hE_pos
  have hν_eq : ν = (signChainMeasure ρ n).prod ν_XV := by
    simp only [ν, μ, ν_XV, hE_eq, ProbabilityTheory.cond, Measure.prod_prod, measure_univ, one_mul,
      Measure.prod_smul_right]
    congr 1
    rw [← Measure.prod_restrict, Measure.restrict_univ]
  haveI : IsProbabilityMeasure ν := by rw [hν_eq]; infer_instance
  have hInt_cond : ∀ {g : Ω_XV → ℝ}, Integrable g μ_XV → Integrable g ν_XV := by
    intro g hg
    simp only [ν_XV, ProbabilityTheory.cond]
    exact hg.restrict.smul_measure (ENNReal.inv_ne_top.mpr hE_pos)
  have hInt_U1_ν : Integrable (fun ω => U ω rFin) ν_XV := hInt_cond hInt_U1
  have hInt_U2_ν : Integrable (fun ω => U ω sFin) ν_XV := hInt_cond hInt_U2
  have hInt_U12_ν : Integrable (fun ω => U ω rFin * U ω sFin) ν_XV := hInt_cond hInt_U12
  -- Step 3: Exact latent-sign moments from `signChainMeasure_moments` (`ρ ^ ℓ`!)
  have hrs : rFin.val ≤ sFin.val := by simp [rFin, sFin]
  have hsub_ℓ : sFin.val - rFin.val = ℓ := by simp [rFin, sFin]
  have hZ_mom := signChainMeasure_moments hρ_lo hρ_hi rFin sFin hrs
  rw [hsub_ℓ] at hZ_mom
  obtain ⟨hZ1, hZ2, hZ12⟩ := hZ_mom
  -- Step 4: Product-measure factorization via `integral_prod_mul` (zero assumed factorizations!)
  have hprod_int : ∀ (f : (Fin (n + 1) → Fin 2) → ℝ) (g : Ω_XV → ℝ),
      Integrable g ν_XV →
      Integrable (fun ω : (Fin (n + 1) → Fin 2) × Ω_XV => f ω.1 * g ω.2) ν ∧
      ∫ ω, f ω.1 * g ω.2 ∂ν = (∫ z, f z ∂(signChainMeasure ρ n)) * (∫ ω, g ω ∂ν_XV) := by
    intro f g hg
    rw [hν_eq]
    exact ⟨Integrable.mul_prod (Integrable.of_finite) hg, integral_prod_mul f g⟩
  have hET1_fac := hprod_int (fun z => 1 + δ * signVal (z rFin)) (fun ω => U ω rFin) hInt_U1_ν
  have hET2_fac := hprod_int (fun z => 1 + δ * signVal (z sFin)) (fun ω => U ω sFin) hInt_U2_ν
  have hET12_fac := hprod_int
    (fun z => (1 + δ * signVal (z rFin)) * (1 + δ * signVal (z sFin)))
    (fun ω => U ω rFin * U ω sFin) hInt_U12_ν
  have hZ_1 : ∫ z, (1 + δ * signVal (z rFin)) ∂(signChainMeasure ρ n) = 1 := by
    rw [integral_add (integrable_const _) (Integrable.of_finite), integral_const_mul,
      integral_const, probReal_univ, one_smul, hZ1, mul_zero, add_zero]
  have hZ_2 : ∫ z, (1 + δ * signVal (z sFin)) ∂(signChainMeasure ρ n) = 1 := by
    rw [integral_add (integrable_const _) (Integrable.of_finite), integral_const_mul,
      integral_const, probReal_univ, one_smul, hZ2, mul_zero, add_zero]
  have hZ_12 : ∫ z, (1 + δ * signVal (z rFin)) * (1 + δ * signVal (z sFin)) ∂(signChainMeasure ρ n) =
      1 + δ ^ 2 * ρ ^ ℓ := by
    have hexp : (fun z : Fin (n + 1) → Fin 2 =>
        (1 + δ * signVal (z rFin)) * (1 + δ * signVal (z sFin))) =
        fun z => ((1 + δ * signVal (z rFin)) + δ * signVal (z sFin)) +
          δ ^ 2 * (signVal (z rFin) * signVal (z sFin)) := by
      ext z; ring
    rw [hexp,
      integral_add Integrable.of_finite Integrable.of_finite,
      integral_add Integrable.of_finite Integrable.of_finite,
      integral_add (integrable_const _) Integrable.of_finite,
      integral_const_mul, integral_const_mul, integral_const_mul,
      integral_const, probReal_univ, one_smul, hZ1, hZ2, hZ12]
    ring
  have hET₁ : ∫ ω, T₁ ω ∂ν = m i := by
    change ∫ ω, (1 + δ * signVal (ω.1 rFin)) * U ω.2 rFin ∂ν = m i
    rw [hET1_fac.2, hZ_1, hU1_cond, one_mul]
  have hET₂ : ∫ ω, T₂ ω ∂ν = m j := by
    change ∫ ω, (1 + δ * signVal (ω.1 sFin)) * U ω.2 sFin ∂ν = m j
    rw [hET2_fac.2, hZ_2, hU2_cond, one_mul]
  have hT12_eq : (fun ω => T₁ ω * T₂ ω) =
      fun ω => ((1 + δ * signVal (ω.1 rFin)) * (1 + δ * signVal (ω.1 sFin))) *
        (U ω.2 rFin * U ω.2 sFin) := by
    ext ω; simp only [T₁, T₂]; ring
  have hInt_T₁ : Integrable T₁ ν := hET1_fac.1
  have hInt_T₂ : Integrable T₂ ν := hET2_fac.1
  have hInt_T₁T₂ : Integrable (fun ω => T₁ ω * T₂ ω) ν := by rw [hT12_eq]; exact hET12_fac.1
  have hET₁T₂ : ∫ ω, T₁ ω * T₂ ω ∂ν = (1 + δ ^ 2 * ρ ^ ℓ) * (m i * m j) := by
    rw [hT12_eq, hET12_fac.2, hZ_12, hU12_cond]
  have hcov : ∫ ω, (T₁ ω - m i) * (T₂ ω - m j) ∂ν = δ ^ 2 * ρ ^ ℓ * m i * m j := by
    have hce : (fun ω => (T₁ ω - m i) * (T₂ ω - m j)) =
        fun ω => ((T₁ ω * T₂ ω - m j * T₁ ω) - m i * T₂ ω) + m i * m j := by
      ext ω; ring
    have hInt_a : Integrable (fun ω => T₁ ω * T₂ ω - m j * T₁ ω) ν :=
      hInt_T₁T₂.sub (hInt_T₁.const_mul (m j))
    have hInt_b : Integrable (fun ω => (T₁ ω * T₂ ω - m j * T₁ ω) - m i * T₂ ω) ν :=
      hInt_a.sub (hInt_T₂.const_mul (m i))
    rw [hce,
        integral_add hInt_b (integrable_const _),
        integral_sub hInt_a (hInt_T₂.const_mul (m i)),
        integral_sub hInt_T₁T₂ (hInt_T₁.const_mul (m j)),
        integral_const_mul, integral_const_mul, integral_const,
        hET₁T₂, hET₁, hET₂]
    simp only [probReal_univ, one_smul]
    ring
  exact ⟨hET₁, hET₂, hET₁T₂, hcov⟩

/-- **Proposition 4 (`prop:memory`, Part 2 — Excess log-loss, minimax bound & exact attainment)**:
For any two finite-support distributions `p₀, p₁` and any `ρ`-agnostic predictor `q`:
1. Equal-prior average excess log-loss is bounded below by `JS(p₀, p₁)`,
2. Worst-case (minimax) excess log-loss is bounded below by `JS(p₀, p₁)`,
3. Equality holds in the equal-prior objective iff `q = ½(p₀ + p₁)`, and is attained by
   `m = ½(p₀ + p₁) ∈ Δ`. -/
theorem prop_memory_excess_log_loss {α : Type*} [Fintype α]
    {p₀ p₁ q : α → ℝ} (hp₀ : InSimplex p₀) (hp₁ : InSimplex p₁) (hq : InSimplex q)
    (hq₀ : ∀ a, p₀ a ≠ 0 → 0 < q a) (hq₁ : ∀ a, p₁ a ≠ 0 → 0 < q a) :
    jsDiv p₀ p₁ ≤ (1 / 2 : ℝ) * klDiv p₀ q + (1 / 2 : ℝ) * klDiv p₁ q ∧
    jsDiv p₀ p₁ ≤ max (klDiv p₀ q) (klDiv p₁ q) ∧
    (((1 / 2 : ℝ) * klDiv p₀ q + (1 / 2 : ℝ) * klDiv p₁ q = jsDiv p₀ p₁) ↔
      q = fun a => (p₀ a + p₁ a) / 2) ∧
    (let m := fun a => (p₀ a + p₁ a) / 2
     InSimplex m ∧ (1 / 2 : ℝ) * klDiv p₀ m + (1 / 2 : ℝ) * klDiv p₁ m = jsDiv p₀ p₁) :=
  ⟨avg_kl_ge_js hp₀ hp₁ hq hq₀ hq₁,
   minimax_kl_ge_js hp₀ hp₁ hq hq₀ hq₁,
   avg_kl_eq_js_iff hp₀ hp₁ hq hq₀ hq₁,
   avg_kl_at_midpoint hp₀ hp₁⟩

end Proposition4CovarianceAndJS

section EffectiveAgeAndNonCommutativity

set_option backward.isDefEq.respectTransparency false in
/-- Exact derivative of the real matrix exponential `t ↦ exp (t • T₀)` along scalar `t`. -/
theorem hasDerivAt_matrix_exp_smul {n : Type*} [Fintype n] [DecidableEq n]
    (T₀ : Matrix n n ℝ) (a : ℝ) :
    open scoped Matrix.Norms.Operator in
    HasDerivAt (fun u : ℝ => NormedSpace.exp (u • T₀)) (T₀ * NormedSpace.exp (a • T₀)) a := by
  open scoped Matrix.Norms.Operator in
  have h1 := hasDerivAt_exp_smul_const (𝕂 := ℝ) T₀ a
  have hcomm : T₀ * NormedSpace.exp (a • T₀) = NormedSpace.exp (a • T₀) * T₀ :=
    ((Commute.refl T₀).smul_right a).exp_right
  rw [hcomm]
  exact h1

set_option backward.isDefEq.respectTransparency false in
/-- **Effective-age progression equivalence (SI Section A.4)**:
Under proportional generator scaling `T(u) = r(u) T₀`, defining `a_eff'(t) = r(t)` yields
an unnormalized surviving phase vector `z(t) = exp(a_eff(t) T₀) b` solving the non-autonomous
ODE `z'(t) = r(t) T₀ z(t)` with `z(0) = exp(a_eff(0) T₀) b`. -/
theorem effective_age_ode_solution {n : Type*} [Fintype n] [DecidableEq n]
    (T₀ : Matrix n n ℝ) (b : n → ℝ) (a_eff : ℝ → ℝ) {r t : ℝ}
    (ha : HasDerivAt a_eff r t) :
    HasDerivAt (fun s => (NormedSpace.exp (a_eff s • T₀)).mulVec b)
      ((r • T₀).mulVec ((NormedSpace.exp (a_eff t • T₀)).mulVec b)) t := by
  open scoped Matrix.Norms.Operator in
  have hcomp : HasDerivAt (fun s => NormedSpace.exp (a_eff s • T₀))
      (r • (T₀ * NormedSpace.exp (a_eff t • T₀))) t :=
    (hasDerivAt_matrix_exp_smul T₀ (a_eff t)).scomp t ha
  let mv : Matrix n n ℝ →L[ℝ] (n → ℝ) :=
    LinearMap.toContinuousLinearMap
      { toFun := fun M => M.mulVec b
        map_add' := fun M₁ M₂ => Matrix.add_mulVec M₁ M₂ b
        map_smul' := fun c M => Matrix.smul_mulVec c M b }
  have hmv := mv.hasFDerivAt.comp_hasDerivAt t hcomp
  have hderiv_eq : mv (r • (T₀ * NormedSpace.exp (a_eff t • T₀))) =
      (r • T₀).mulVec ((NormedSpace.exp (a_eff t • T₀)).mulVec b) := by
    change (r • (T₀ * NormedSpace.exp (a_eff t • T₀))).mulVec b = _
    rw [← Matrix.smul_mul, Matrix.mulVec_mulVec]
  rw [← hderiv_eq]
  exact hmv

set_option backward.isDefEq.respectTransparency false in
/-- **Effective-age hazard scaling (SI Section A.4, instantiated on phase-type survival
`S₀(a) = 1ᵀ exp(a T₀) b` and `a_eff(t) = a₀ + ∫₀ᵗ r(s) ds`)**:
For any continuous rate multiplier `r : ℝ → ℝ`, the baseline survival `S₀(a) = 1ᵀ exp(a T₀) b`
and baseline hazard `h₀(a) = -(1ᵀ T₀ exp(a T₀) b) / S₀(a)` satisfy
`-d/dt log S₀(a_eff(t)) = -S'(t)/S(t) = r(t) * h₀(a_eff(t))` whenever `S₀(a_eff(t)) > 0`. -/
theorem effective_age_hazard_scaling {n : Type*} [Fintype n] [DecidableEq n]
    (T₀ : Matrix n n ℝ) (b : n → ℝ) (r : ℝ → ℝ) (a₀ t : ℝ)
    (hr : Continuous r)
    (hSpos : 0 < ∑ i : n, (NormedSpace.exp ((a₀ + ∫ s in (0 : ℝ)..t, r s) • T₀)).mulVec b i) :
    let a_eff : ℝ → ℝ := fun u => a₀ + ∫ s in (0 : ℝ)..u, r s
    let S₀ : ℝ → ℝ := fun a => ∑ i : n, (NormedSpace.exp (a • T₀)).mulVec b i
    let h₀ : ℝ → ℝ := fun a => -(∑ i : n, (T₀.mulVec ((NormedSpace.exp (a • T₀)).mulVec b)) i) / S₀ a
    HasDerivAt (fun u => S₀ (a_eff u)) (-(r t * h₀ (a_eff t)) * S₀ (a_eff t)) t ∧
    HasDerivAt (fun u => -Real.log (S₀ (a_eff u))) (r t * h₀ (a_eff t)) t ∧
    -(deriv (fun u => S₀ (a_eff u)) t) / S₀ (a_eff t) = r t * h₀ (a_eff t) := by
  open scoped Matrix.Norms.Operator in
  intro a_eff S₀ h₀
  have hSpos' : 0 < S₀ (a_eff t) := hSpos
  have ha : HasDerivAt a_eff (r t) t := by
    have hint : HasDerivAt (fun u => ∫ s in (0 : ℝ)..u, r s) (r t) t :=
      intervalIntegral.integral_hasDerivAt_right (hr.intervalIntegrable 0 t)
        (hr.stronglyMeasurableAtFilter _ _) hr.continuousAt
    have hadd : HasDerivAt a_eff (0 + r t) t := (hasDerivAt_const t a₀).add hint
    rwa [zero_add] at hadd
  have hS_deriv : HasDerivAt (fun u => S₀ (a_eff u))
      (r t * ∑ i : n, (T₀.mulVec ((NormedSpace.exp (a_eff t • T₀)).mulVec b)) i) t := by
    have hvec := effective_age_ode_solution T₀ b a_eff ha
    let sumL : (n → ℝ) →L[ℝ] ℝ :=
      LinearMap.toContinuousLinearMap
        { toFun := fun v => ∑ i : n, v i
          map_add' := fun u v => Finset.sum_add_distrib
          map_smul' := fun c v => by simp [Finset.mul_sum] }
    have hcomp := sumL.hasFDerivAt.comp_hasDerivAt t hvec
    have hval : sumL ((r t • T₀).mulVec ((NormedSpace.exp (a_eff t • T₀)).mulVec b)) =
        r t * ∑ i : n, (T₀.mulVec ((NormedSpace.exp (a_eff t • T₀)).mulVec b)) i := by
      change ∑ i : n, ((r t • T₀).mulVec ((NormedSpace.exp (a_eff t • T₀)).mulVec b)) i = _
      simp only [Matrix.smul_mulVec, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
    rwa [hval] at hcomp
  have hval_h0 : r t * ∑ i : n, (T₀.mulVec ((NormedSpace.exp (a_eff t • T₀)).mulVec b)) i =
      -(r t * h₀ (a_eff t)) * S₀ (a_eff t) := by
    simp only [h₀]
    field_simp [hSpos'.ne']
  have hd : HasDerivAt (fun u => S₀ (a_eff u)) (-(r t * h₀ (a_eff t)) * S₀ (a_eff t)) t :=
    hval_h0 ▸ hS_deriv
  have hd_log : HasDerivAt (fun u => -Real.log (S₀ (a_eff u))) (r t * h₀ (a_eff t)) t := by
    have hlog := (HasDerivAt.log hd hSpos'.ne').neg
    have hsimp : -(-(r t * h₀ (a_eff t)) * S₀ (a_eff t) / S₀ (a_eff t)) = r t * h₀ (a_eff t) := by
      field_simp [hSpos'.ne']
    rwa [hsimp] at hlog
  refine ⟨hd, hd_log, ?_⟩
  rw [hd.deriv]
  field_simp [hSpos'.ne']

/-- **Aged-cohort semigroup propagation (SI Section A.4)**:
Starting from the aged-cohort phase distribution `b_{a₀} = (1 / S₀(a₀)) exp(a₀ T₀) b` and
advancing effective age by `Δa` reproduces the exact conditional survival factor and aged
phase vector at `a₀ + Δa`. -/
theorem aged_cohort_semigroup_propagation {n : Type*} [Fintype n] [DecidableEq n]
    (T₀ : Matrix n n ℝ) (b : n → ℝ) (a₀ Δa : ℝ) :
    (NormedSpace.exp (Δa • T₀)).mulVec ((NormedSpace.exp (a₀ • T₀)).mulVec b) =
      (NormedSpace.exp ((a₀ + Δa) • T₀)).mulVec b := by
  have hcomm : Commute (Δa • T₀) (a₀ • T₀) :=
    ((Commute.refl T₀).smul_left Δa).smul_right a₀
  rw [Matrix.mulVec_mulVec, ← Matrix.exp_add_of_commute _ _ hcomm, ← add_smul, add_comm Δa a₀]

set_option backward.isDefEq.respectTransparency false in
/-- **Non-commuting exposure order sensitivity (SI Section A.4 — two-duration leading commutator
and universal small-duration separation)**:
For two consecutive exposures of distinct durations `(t₁, t₂)` under generators `(T₁, T₂)`,
define `Δ₂(t₁, t₂) = exp(t₂ T₂) exp(t₁ T₁) - exp(t₁ T₁) exp(t₂ T₂)`. Then:
1. `Δ₂(t₁, 0) = 0` and `Δ₂(0, t₂) = 0`;
2. **Exact leading commutator limit**: as `(t₁, t₂) → (0, 0)` with `t₁ ≠ 0, t₂ ≠ 0`,
   `(t₁ * t₂)⁻¹ • Δ₂(t₁, t₂) → [T₂, T₁] = T₂ T₁ - T₁ T₂`;
3. **Universal small-duration separation**: whenever `[T₂, T₁] ≠ 0`, there exists `ε > 0` such
   that for **all** `t₁ ∈ (0, ε)` and **all** `t₂ ∈ (0, ε)`,
   `exp(t₂ T₂) exp(t₁ T₁) ≠ exp(t₁ T₁) exp(t₂ T₂)`. -/
theorem noncommuting_exp_order_sensitivity {n : Type*} [Fintype n] [DecidableEq n]
    (T₁ T₂ : Matrix n n ℝ) :
    open scoped Matrix.Norms.Operator in
    let Δ₂ : ℝ → ℝ → Matrix n n ℝ := fun t₁ t₂ =>
      NormedSpace.exp (t₂ • T₂) * NormedSpace.exp (t₁ • T₁) -
      NormedSpace.exp (t₁ • T₁) * NormedSpace.exp (t₂ • T₂)
    (∀ t₁, Δ₂ t₁ 0 = 0) ∧
    (∀ t₂, Δ₂ 0 t₂ = 0) ∧
    Tendsto (fun p : ℝ × ℝ => (p.1 * p.2)⁻¹ • Δ₂ p.1 p.2)
      (𝓝[{p : ℝ × ℝ | p.1 ≠ 0 ∧ p.2 ≠ 0}] (0, 0)) (𝓝 (T₂ * T₁ - T₁ * T₂)) ∧
    (T₂ * T₁ ≠ T₁ * T₂ →
      ∃ ε > 0, ∀ t₁ ∈ Set.Ioo (0 : ℝ) ε, ∀ t₂ ∈ Set.Ioo (0 : ℝ) ε, Δ₂ t₁ t₂ ≠ 0) := by
  open scoped Matrix.Norms.Operator in
  intro Δ₂
  have hzero1 : ∀ t₁, Δ₂ t₁ 0 = 0 := fun t₁ => by simp [Δ₂]
  have hzero2 : ∀ t₂, Δ₂ 0 t₂ = 0 := fun t₂ => by simp [Δ₂]
  -- Define the continuous difference quotient `A(T, t) = (exp(t T) - 1) / t` (`A(T, 0) = T`)
  let A : Matrix n n ℝ → ℝ → Matrix n n ℝ := fun T t =>
    if t = 0 then T else t⁻¹ • (NormedSpace.exp (t • T) - 1)
  have hA_exp : ∀ T t, NormedSpace.exp (t • T) = 1 + t • A T t := by
    intro T t
    by_cases ht : t = 0
    · subst ht; simp
    · simp only [A, if_neg ht, smul_smul, mul_inv_cancel₀ ht, one_smul, add_sub_cancel]
  have hA_cont : ∀ T, ContinuousAt (A T) 0 := by
    intro T
    have hd0 : HasDerivAt (fun t : ℝ => NormedSpace.exp (t • T)) T 0 := by
      simpa using hasDerivAt_matrix_exp_smul T 0
    have hsl : Tendsto (fun t : ℝ => t⁻¹ • (NormedSpace.exp (t • T) - 1)) (𝓝[≠] (0 : ℝ)) (𝓝 T) := by
      simpa [NormedSpace.exp_zero] using hasDerivAt_iff_tendsto_slope_zero.mp hd0
    rw [ContinuousAt, show A T 0 = T by simp [A], Metric.tendsto_nhds]
    intro ε hε
    have hev := (Metric.tendsto_nhds.mp hsl) ε hε
    rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
    obtain ⟨δ, hδ, hball⟩ := hev
    rw [Metric.eventually_nhds_iff]
    refine ⟨δ, hδ, fun t ht => ?_⟩
    by_cases ht0 : t = 0
    · subst ht0; simp [A, hε]
    · simp only [A, if_neg ht0]
      exact hball ht ht0
  have hΔ_factor : ∀ t₁ t₂,
      Δ₂ t₁ t₂ = (t₁ * t₂) • (A T₂ t₂ * A T₁ t₁ - A T₁ t₁ * A T₂ t₂) := by
    intro t₁ t₂
    simp only [Δ₂]
    rw [hA_exp T₂ t₂, hA_exp T₁ t₁]
    simp only [Matrix.add_mul, Matrix.mul_add, Matrix.one_mul, Matrix.mul_one,
      Matrix.smul_mul, Matrix.mul_smul, smul_add, smul_smul, smul_sub]
    have hcomm_t : t₂ * t₁ = t₁ * t₂ := mul_comm t₂ t₁
    rw [hcomm_t]
    abel
  have hcomm_cont : ContinuousAt (fun p : ℝ × ℝ => A T₂ p.2 * A T₁ p.1 - A T₁ p.1 * A T₂ p.2) (0, 0) := by
    have h1 : ContinuousAt (fun p : ℝ × ℝ => A T₁ p.1) ((0 : ℝ), (0 : ℝ)) :=
      ContinuousAt.comp (g := A T₁) (f := Prod.fst) (x := ((0 : ℝ), (0 : ℝ)))
        (hA_cont T₁) continuousAt_fst
    have h2 : ContinuousAt (fun p : ℝ × ℝ => A T₂ p.2) ((0 : ℝ), (0 : ℝ)) :=
      ContinuousAt.comp (g := A T₂) (f := Prod.snd) (x := ((0 : ℝ), (0 : ℝ)))
        (hA_cont T₂) continuousAt_snd
    exact (h2.mul h1).sub (h1.mul h2)
  have hcomm_0 : A T₂ 0 * A T₁ 0 - A T₁ 0 * A T₂ 0 = T₂ * T₁ - T₁ * T₂ := by
    simp [A]
  have hlim : Tendsto (fun p : ℝ × ℝ => (p.1 * p.2)⁻¹ • Δ₂ p.1 p.2)
      (𝓝[{p : ℝ × ℝ | p.1 ≠ 0 ∧ p.2 ≠ 0}] (0, 0)) (𝓝 (T₂ * T₁ - T₁ * T₂)) := by
    have ht1 : Tendsto (fun p : ℝ × ℝ => A T₂ p.2 * A T₁ p.1 - A T₁ p.1 * A T₂ p.2)
        (𝓝[{p : ℝ × ℝ | p.1 ≠ 0 ∧ p.2 ≠ 0}] (0, 0)) (𝓝 (T₂ * T₁ - T₁ * T₂)) := by
      rw [← hcomm_0]
      exact hcomm_cont.tendsto.mono_left nhdsWithin_le_nhds
    refine ht1.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with p hp
    have hmul_ne : p.1 * p.2 ≠ 0 := mul_ne_zero hp.1 hp.2
    rw [hΔ_factor p.1 p.2, smul_smul, inv_mul_cancel₀ hmul_ne, one_smul]
  refine ⟨hzero1, hzero2, hlim, ?_⟩
  intro hnc
  have hne0 : A T₂ 0 * A T₁ 0 - A T₁ 0 * A T₂ 0 ≠ 0 := by
    rw [hcomm_0]; exact sub_ne_zero.mpr hnc
  have hev := hcomm_cont.eventually_ne hne0
  rw [Metric.eventually_nhds_iff] at hev
  obtain ⟨ε, hε, hball⟩ := hev
  refine ⟨ε, hε, fun t₁ ht₁ t₂ ht₂ => ?_⟩
  have hdist : dist (t₁, t₂) ((0 : ℝ), (0 : ℝ)) < ε := by
    rw [Prod.dist_eq, Real.dist_eq, Real.dist_eq, sub_zero, sub_zero,
      abs_of_pos ht₁.1, abs_of_pos ht₂.1]
    exact max_lt ht₁.2 ht₂.2
  have hnz := hball hdist
  rw [hΔ_factor t₁ t₂]
  intro h0
  have hmul_ne : t₁ * t₂ ≠ 0 := mul_ne_zero ht₁.1.ne' ht₂.1.ne'
  exact hnz ((smul_eq_zero.mp h0).resolve_left hmul_ne)

end EffectiveAgeAndNonCommutativity

end DRN
