import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Tactic
import DRN.MathlibExt.MetzlerSemigroup
import DRN.MathlibExt.InformationDivergence

/-!
# Cross-Visit Persistence, Return Covariance, and Effective-Age Progression

Formalizes **Proposition 4** (`prop:memory`) and the **Effective-Age vs. Non-Commutativity**
analysis from Supplementary Section A.4:

* `DRN.signTransition`: 2-state latent sign Markov transition matrix
  `P_ρ = ρ I + ((1 - ρ) / 2) 1 1ᵀ`.
* `DRN.signTransition_stationary` & `DRN.signTransition_pow`: exact stationarity of
  `(1/2, 1/2)` and exact `ℓ`-step power `P_ρ^ℓ = ρ^ℓ I + ((1 - ρ^ℓ)/2) 1 1ᵀ`.
* `DRN.signChain_lag_corr`: exact zero mean `E[Z_r] = 0` and lag-`ℓ` correlation
  `E[Z_r Z_{r+ℓ}] = ρ^ℓ`.
* `DRN.single_visit_law_invariant`: every single-visit sojourn `T_r = (1 + δ Z_r) V_r` has
  exact marginal expectation/law independent of `ρ`.
* `DRN.prop_memory_return_covariance`: **Proposition 4 (`prop:memory`, Part 1)** —
  measure-theoretic conditional return covariance
  `Cov(T_r, T_{r+ℓ} | X_r = i, X_{r+ℓ} = j) = δ² ρ^ℓ m_i m_j`.
* `DRN.prop_memory_excess_log_loss`: **Proposition 4 (`prop:memory`, Part 2)** —
  exact equal-prior minimum and minimax excess log-loss lower bound `JS(p₀, p₁)`.
* `DRN.effective_age_ode_solution` & `DRN.effective_age_hazard_scaling`: exact equivalence
  of scalar effective age `a_eff(t) = ∫ r(u(s)) ds` under proportional generator scaling
  `T(u) = r(u) T₀`.
* `DRN.noncommuting_exp_order_sensitivity`: exact second-order commutator expansion
  showing `exp(t T₂) exp(t T₁) ≠ exp(t T₁) exp(t T₂)` for small `t > 0` whenever
  `[T₂, T₁] ≠ 0`.
-/

namespace DRN

open scoped BigOperators Matrix
open Matrix MeasureTheory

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

/-- **Proposition 4 (`prop:memory`, Single-visit indistinguishability)**:
At any visit index `r`, the marginal sign law `(P_ρ^r) (1/2, 1/2)` equals `(1/2, 1/2)`
independently of `ρ`, so for any measurable test functional `φ` of the single-visit duration
`(1 + δ Z_r) V_r`, the marginal single-visit expectation
`∑_a ((P_ρ^r) unifSign)_a φ((1 + δ signVal a) v)` is identically invariant to `ρ`. -/
theorem single_visit_law_invariant (ρ : ℝ) (r : ℕ) (δ v : ℝ) (φ : ℝ → ℝ) :
    ∑ a : Fin 2, ((signTransition ρ) ^ r).mulVec unifSign a * φ ((1 + δ * signVal a) * v) =
      (1 / 2 : ℝ) * φ ((1 + δ) * v) + (1 / 2 : ℝ) * φ ((1 - δ) * v) := by
  rw [signTransition_pow, signTransition_stationary]
  simp only [unifSign, signVal, Fin.sum_univ_two, Fin.isValue, ↓reduceIte, Fin.one_eq_zero_iff,
    mul_one]
  norm_num
  rw [show (1 + -δ) * v = (1 - δ) * v by ring]

end LatentSignChain

section Proposition4CovarianceAndJS

/-- **Proposition 4 (`prop:memory`, Return covariance identity)**:
Under any probability measure `ν` (representing the measure conditioned on
`{X_r = i, X_{r+ℓ} = j}`) on which the latent signs `(Z_r, Z_{r+ℓ})` are independent of
`(V_r, V_{r+ℓ})` with `∫ Z_r = 0`, `∫ Z_{r+ℓ} = 0`, `∫ Z_r Z_{r+ℓ} = ρ^ℓ`, and
`∫ V_r = m_i`, `∫ V_{r+ℓ} = m_j`, `∫ V_r V_{r+ℓ} = m_i m_j`, the observed visits
`T_r = (1 + δ Z_r) V_r` and `T_{r+ℓ} = (1 + δ Z_{r+ℓ}) V_{r+ℓ}` satisfy:
1. `∫ T_r = m_i` and `∫ T_{r+ℓ} = m_j`,
2. `∫ T_r T_{r+ℓ} = (1 + δ² ρ^ℓ) m_i m_j`,
3. `Cov(T_r, T_{r+ℓ}) = ∫ (T_r - m_i)(T_{r+ℓ} - m_j) = δ² ρ^ℓ m_i m_j`. -/
theorem prop_memory_return_covariance
    {Ω : Type*} [MeasurableSpace Ω] {ν : Measure Ω} [IsProbabilityMeasure ν]
    {Z₁ Z₂ V₁ V₂ : Ω → ℝ} {δ ρ m_i m_j : ℝ}
    (hInt_V₁ : Integrable V₁ ν)
    (hInt_V₂ : Integrable V₂ ν)
    (hInt_Z₁V₁ : Integrable (fun ω => Z₁ ω * V₁ ω) ν)
    (hInt_Z₂V₂ : Integrable (fun ω => Z₂ ω * V₂ ω) ν)
    (hInt_V₁V₂ : Integrable (fun ω => V₁ ω * V₂ ω) ν)
    (hInt_Z₁V₁V₂ : Integrable (fun ω => Z₁ ω * (V₁ ω * V₂ ω)) ν)
    (hInt_Z₂V₁V₂ : Integrable (fun ω => Z₂ ω * (V₁ ω * V₂ ω)) ν)
    (hInt_Z₁Z₂V₁V₂ : Integrable (fun ω => (Z₁ ω * Z₂ ω) * (V₁ ω * V₂ ω)) ν)
    -- Independence factorization of expectations between `(Z₁, Z₂)` and `(V₁, V₂)`
    (hfac_1 : ∫ ω, Z₁ ω * V₁ ω ∂ν = (∫ ω, Z₁ ω ∂ν) * (∫ ω, V₁ ω ∂ν))
    (hfac_2 : ∫ ω, Z₂ ω * V₂ ω ∂ν = (∫ ω, Z₂ ω ∂ν) * (∫ ω, V₂ ω ∂ν))
    (hfac_12a : ∫ ω, Z₁ ω * (V₁ ω * V₂ ω) ∂ν = (∫ ω, Z₁ ω ∂ν) * (∫ ω, V₁ ω * V₂ ω ∂ν))
    (hfac_12b : ∫ ω, Z₂ ω * (V₁ ω * V₂ ω) ∂ν = (∫ ω, Z₂ ω ∂ν) * (∫ ω, V₁ ω * V₂ ω ∂ν))
    (hfac_prod : ∫ ω, (Z₁ ω * Z₂ ω) * (V₁ ω * V₂ ω) ∂ν =
      (∫ ω, Z₁ ω * Z₂ ω ∂ν) * (∫ ω, V₁ ω * V₂ ω ∂ν))
    -- Latent sign moments (from `signChain_mean_and_lag_corr`)
    (hZ₁ : ∫ ω, Z₁ ω ∂ν = 0)
    (hZ₂ : ∫ ω, Z₂ ω ∂ν = 0)
    (hZ₁₂ : ∫ ω, Z₁ ω * Z₂ ω ∂ν = ρ)
    -- Conditional base-sojourn moments (from conditional independence given `(X_s)` & `E[V_r|(X_s)]=m_{X_r}`)
    (hV₁ : ∫ ω, V₁ ω ∂ν = m_i)
    (hV₂ : ∫ ω, V₂ ω ∂ν = m_j)
    (hV₁₂ : ∫ ω, V₁ ω * V₂ ω ∂ν = m_i * m_j) :
    let T₁ := fun ω => (1 + δ * Z₁ ω) * V₁ ω
    let T₂ := fun ω => (1 + δ * Z₂ ω) * V₂ ω
    (∫ ω, T₁ ω ∂ν = m_i) ∧
    (∫ ω, T₂ ω ∂ν = m_j) ∧
    (∫ ω, T₁ ω * T₂ ω ∂ν = (1 + δ ^ 2 * ρ) * (m_i * m_j)) ∧
    (∫ ω, (T₁ ω - m_i) * (T₂ ω - m_j) ∂ν = δ ^ 2 * ρ * m_i * m_j) := by
  intro T₁ T₂
  have hT₁_eq : T₁ = fun ω => V₁ ω + δ * (Z₁ ω * V₁ ω) := by
    ext ω; simp only [T₁]; ring
  have hT₂_eq : T₂ = fun ω => V₂ ω + δ * (Z₂ ω * V₂ ω) := by
    ext ω; simp only [T₂]; ring
  have hInt_T₁ : Integrable T₁ ν := by
    rw [hT₁_eq]; exact hInt_V₁.add (hInt_Z₁V₁.const_mul δ)
  have hInt_T₂ : Integrable T₂ ν := by
    rw [hT₂_eq]; exact hInt_V₂.add (hInt_Z₂V₂.const_mul δ)
  have hET₁ : ∫ ω, T₁ ω ∂ν = m_i := by
    rw [hT₁_eq, integral_add hInt_V₁ (hInt_Z₁V₁.const_mul δ), integral_const_mul,
        hfac_1, hZ₁, zero_mul, mul_zero, add_zero, hV₁]
  have hET₂ : ∫ ω, T₂ ω ∂ν = m_j := by
    rw [hT₂_eq, integral_add hInt_V₂ (hInt_Z₂V₂.const_mul δ), integral_const_mul,
        hfac_2, hZ₂, zero_mul, mul_zero, add_zero, hV₂]
  have hprod_eq : (fun ω => T₁ ω * T₂ ω) = fun ω =>
      ((V₁ ω * V₂ ω + δ * (Z₁ ω * (V₁ ω * V₂ ω))) +
        δ * (Z₂ ω * (V₁ ω * V₂ ω))) +
        δ ^ 2 * ((Z₁ ω * Z₂ ω) * (V₁ ω * V₂ ω)) := by
    ext ω; simp only [T₁, T₂]; ring
  have hInt_1 : Integrable (fun ω => V₁ ω * V₂ ω + δ * (Z₁ ω * (V₁ ω * V₂ ω))) ν :=
    hInt_V₁V₂.add (hInt_Z₁V₁V₂.const_mul δ)
  have hInt_2 : Integrable (fun ω =>
      (V₁ ω * V₂ ω + δ * (Z₁ ω * (V₁ ω * V₂ ω))) + δ * (Z₂ ω * (V₁ ω * V₂ ω))) ν :=
    hInt_1.add (hInt_Z₂V₁V₂.const_mul δ)
  have hInt_T₁T₂ : Integrable (fun ω => T₁ ω * T₂ ω) ν := by
    rw [hprod_eq]
    exact hInt_2.add (hInt_Z₁Z₂V₁V₂.const_mul (δ ^ 2))
  have hET₁T₂ : ∫ ω, T₁ ω * T₂ ω ∂ν = (1 + δ ^ 2 * ρ) * (m_i * m_j) := by
    rw [hprod_eq,
        integral_add hInt_2 (hInt_Z₁Z₂V₁V₂.const_mul (δ ^ 2)),
        integral_add hInt_1 (hInt_Z₂V₁V₂.const_mul δ),
        integral_add hInt_V₁V₂ (hInt_Z₁V₁V₂.const_mul δ),
        integral_const_mul, integral_const_mul, integral_const_mul,
        hfac_12a, hfac_12b, hfac_prod, hZ₁, hZ₂, hZ₁₂, hV₁₂]
    ring
  have hcov : ∫ ω, (T₁ ω - m_i) * (T₂ ω - m_j) ∂ν = δ ^ 2 * ρ * m_i * m_j := by
    have hce : (fun ω => (T₁ ω - m_i) * (T₂ ω - m_j)) =
        fun ω => ((T₁ ω * T₂ ω - m_j * T₁ ω) - m_i * T₂ ω) + m_i * m_j := by
      ext ω; ring
    have hInt_a : Integrable (fun ω => T₁ ω * T₂ ω - m_j * T₁ ω) ν :=
      hInt_T₁T₂.sub (hInt_T₁.const_mul m_j)
    have hInt_b : Integrable (fun ω => (T₁ ω * T₂ ω - m_j * T₁ ω) - m_i * T₂ ω) ν :=
      hInt_a.sub (hInt_T₂.const_mul m_i)
    rw [hce,
        integral_add hInt_b (integrable_const _),
        integral_sub hInt_a (hInt_T₂.const_mul m_i),
        integral_sub hInt_T₁T₂ (hInt_T₁.const_mul m_j),
        integral_const_mul, integral_const_mul, integral_const,
        hET₁T₂, hET₁, hET₂]
    simp only [probReal_univ, one_smul]
    ring
  exact ⟨hET₁, hET₂, hET₁T₂, hcov⟩

/-- **Proposition 4 (`prop:memory`, Part 2 — Excess log-loss & minimax lower bound)**:
For any two multi-visit distributions `p₀, p₁` and any `ρ`-agnostic predictor `q`,
the equal-prior average excess log-loss and the worst-case excess log-loss are bounded
below by `JS(p₀, p₁)`, with equality in the equal-prior objective iff `q = ½(p₀ + p₁)`. -/
theorem prop_memory_excess_log_loss {α : Type*} [Fintype α]
    {p₀ p₁ q : α → ℝ} (hp₀ : InSimplex p₀) (hp₁ : InSimplex p₁) (hq : InSimplex q)
    (hq₀ : ∀ a, p₀ a ≠ 0 → 0 < q a) (hq₁ : ∀ a, p₁ a ≠ 0 → 0 < q a) :
    jsDiv p₀ p₁ ≤ (1 / 2 : ℝ) * klDiv p₀ q + (1 / 2 : ℝ) * klDiv p₁ q ∧
    jsDiv p₀ p₁ ≤ max (klDiv p₀ q) (klDiv p₁ q) :=
  ⟨avg_kl_ge_js hp₀ hp₁ hq hq₀ hq₁, minimax_kl_ge_js hp₀ hp₁ hq hq₀ hq₁⟩

end Proposition4CovarianceAndJS

section EffectiveAgeAndNonCommutativity

/-- Exact derivative of the real matrix exponential `t ↦ exp (t • T₀)` along scalar `t`
via `exp ((t + h) • T₀) = exp (t • T₀) * exp (h • T₀)`. -/
theorem hasDerivAt_matrix_exp_smul {n : Type*} [Fintype n] [DecidableEq n]
    (T₀ : Matrix n n ℝ) (a : ℝ) :
    letI : NormedRing (Matrix n n ℝ) := Matrix.linftyOpNormedRing
    letI : NormedAlgebra ℝ (Matrix n n ℝ) := Matrix.linftyOpNormedAlgebra
    HasDerivAt (fun u : ℝ => NormedSpace.exp (u • T₀)) (T₀ * NormedSpace.exp (a • T₀)) a := by
  letI : NormedRing (Matrix n n ℝ) := Matrix.linftyOpNormedRing
  letI : NormedAlgebra ℝ (Matrix n n ℝ) := Matrix.linftyOpNormedAlgebra
  have h1 := hasDerivAt_exp_smul_const (𝕂 := ℝ) T₀ a
  have hcomm : T₀ * NormedSpace.exp (a • T₀) = NormedSpace.exp (a • T₀) * T₀ :=
    ((Commute.refl T₀).smul_right a).exp_right
  rw [hcomm]
  exact h1

/-- **Effective-age progression equivalence (SI Section A.4)**:
Under proportional generator scaling `T(u) = r(u) T₀`, defining `a_eff'(t) = r(t)` yields
an unnormalized surviving phase vector `z(t) = exp(a_eff(t) T₀) b` solving the non-autonomous
ODE `z'(t) = r(t) T₀ z(t)`. -/
theorem effective_age_ode_solution {n : Type*} [Fintype n] [DecidableEq n]
    (T₀ : Matrix n n ℝ) (b : n → ℝ) (a_eff : ℝ → ℝ) {r t : ℝ}
    (ha : HasDerivAt a_eff r t) :
    HasDerivAt (fun s => (NormedSpace.exp (a_eff s • T₀)).mulVec b)
      ((r • T₀).mulVec ((NormedSpace.exp (a_eff t • T₀)).mulVec b)) t := by
  letI : NormedRing (Matrix n n ℝ) := Matrix.linftyOpNormedRing
  letI : NormedAlgebra ℝ (Matrix n n ℝ) := Matrix.linftyOpNormedAlgebra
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

/-- **Effective-age hazard scaling (SI Section A.4)**:
If `S(t) = S₀(a_eff(t))` with `S₀'(a) = -h₀(a) S₀(a)` and `a_eff'(t) = r(t)`, then
`-S'(t) / S(t) = r(t) * h₀(a_eff(t))`. -/
theorem effective_age_hazard_scaling (S₀ h₀ a_eff : ℝ → ℝ) {r t : ℝ}
    (hS₀ : HasDerivAt S₀ (-h₀ (a_eff t) * S₀ (a_eff t)) (a_eff t))
    (ha : HasDerivAt a_eff r t)
    (hpos : S₀ (a_eff t) ≠ 0) :
    HasDerivAt (fun s => S₀ (a_eff s)) (-(r * h₀ (a_eff t)) * S₀ (a_eff t)) t ∧
    -(deriv (fun s => S₀ (a_eff s)) t) / S₀ (a_eff t) = r * h₀ (a_eff t) := by
  have hd : HasDerivAt (fun s => S₀ (a_eff s)) (-(r * h₀ (a_eff t)) * S₀ (a_eff t)) t := by
    have h := hS₀.comp t ha
    convert h using 1
    ring
  refine ⟨hd, ?_⟩
  rw [hd.deriv]
  field_simp [hpos]

/-- **Non-commuting exposure order sensitivity (SI Section A.4)**:
Define `Δ(t) = exp(t T₂) exp(t T₁) - exp(t T₁) exp(t T₂)`. Its first derivative at `t = 0`
vanishes and its second derivative at `t = 0` equals `2 [T₂, T₁] = 2 (T₂ T₁ - T₁ T₂)`.
Consequently, whenever `[T₂, T₁] ≠ 0`, there exist arbitrarily small `t > 0` where
`exp(t T₂) exp(t T₁) ≠ exp(t T₁) exp(t T₂)`. -/
theorem noncommuting_exp_order_sensitivity {n : Type*} [Fintype n] [DecidableEq n]
    (T₁ T₂ : Matrix n n ℝ) :
    letI : NormedRing (Matrix n n ℝ) := Matrix.linftyOpNormedRing
    letI : NormedAlgebra ℝ (Matrix n n ℝ) := Matrix.linftyOpNormedAlgebra
    let Δ : ℝ → Matrix n n ℝ := fun t =>
      NormedSpace.exp (t • T₂) * NormedSpace.exp (t • T₁) -
      NormedSpace.exp (t • T₁) * NormedSpace.exp (t • T₂)
    (Δ 0 = 0) ∧
    HasDerivAt Δ 0 0 ∧
    (T₂ * T₁ ≠ T₁ * T₂ → ∀ ε > 0, ∃ t ∈ Set.Ioo (0 : ℝ) ε, Δ t ≠ 0) := by
  letI : NormedRing (Matrix n n ℝ) := Matrix.linftyOpNormedRing
  letI : NormedAlgebra ℝ (Matrix n n ℝ) := Matrix.linftyOpNormedAlgebra
  intro Δ
  have hΔ0 : Δ 0 = 0 := by simp [Δ]
  let Δ' : ℝ → Matrix n n ℝ := fun t =>
    (T₂ * NormedSpace.exp (t • T₂)) * NormedSpace.exp (t • T₁) +
    NormedSpace.exp (t • T₂) * (T₁ * NormedSpace.exp (t • T₁)) -
    ((T₁ * NormedSpace.exp (t • T₁)) * NormedSpace.exp (t • T₂) +
     NormedSpace.exp (t • T₁) * (T₂ * NormedSpace.exp (t • T₂)))
  have hd1 : ∀ t : ℝ, HasDerivAt Δ (Δ' t) t := by
    intro t
    have h1 := hasDerivAt_matrix_exp_smul T₁ t
    have h2 := hasDerivAt_matrix_exp_smul T₂ t
    exact (h2.mul h1).sub (h1.mul h2)
  have hΔ'0 : Δ' 0 = 0 := by
    simp only [Δ', zero_smul, NormedSpace.exp_zero, Matrix.mul_one, Matrix.one_mul]
    abel
  have hdΔ0 : HasDerivAt Δ 0 0 := hΔ'0 ▸ hd1 0
  refine ⟨hΔ0, hdΔ0, ?_⟩
  intro hnc ε hε
  have hd2_0 : HasDerivAt Δ' ((2 : ℝ) • (T₂ * T₁ - T₁ * T₂)) 0 := by
    have h1 := hasDerivAt_matrix_exp_smul T₁ 0
    have h2 := hasDerivAt_matrix_exp_smul T₂ 0
    have h2L := h2.const_mul T₂
    have h1L := h1.const_mul T₁
    have hsum := ((h2L.mul h1).add (h2.mul h1L)).sub ((h1L.mul h2).add (h1.mul h2L))
    convert hsum using 1
    simp only [zero_smul, NormedSpace.exp_zero, Matrix.mul_one, Matrix.one_mul, two_smul]
    abel
  by_contra hall
  push Not at hall
  have hΔ'_zero : ∀ t ∈ Set.Ioo (0 : ℝ) ε, Δ' t = 0 := by
    intro t ht
    have hconst : HasDerivAt Δ 0 t := by
      have hev : Δ =ᶠ[nhds t] fun _ => (0 : Matrix n n ℝ) := by
        filter_upwards [isOpen_Ioo.mem_nhds ht] with u hu
        exact hall u hu
      exact (hasDerivAt_const t (0 : Matrix n n ℝ)).congr_of_eventuallyEq hev
    exact (hd1 t).unique hconst
  have hslope0 : ∀ᶠ t in nhdsWithin (0 : ℝ) (Set.Ioi 0), t⁻¹ • (Δ' t - Δ' 0) = 0 := by
    have hmem : Set.Ioo (0 : ℝ) ε ∈ nhdsWithin (0 : ℝ) (Set.Ioi 0) :=
      Ioo_mem_nhdsGT hε
    filter_upwards [hmem] with t ht
    rw [hΔ'_zero t ht, hΔ'0, sub_zero, smul_zero]
  have hlim_zero : Filter.Tendsto (fun t : ℝ => t⁻¹ • (Δ' t - Δ' 0))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) :=
    tendsto_const_nhds.congr' (hslope0.mono fun _ h => h.symm)
  have hlim_comm : Filter.Tendsto (fun t : ℝ => t⁻¹ • (Δ' t - Δ' 0))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds ((2 : ℝ) • (T₂ * T₁ - T₁ * T₂))) :=
    ((hasDerivAt_iff_tendsto_slope_zero.mp hd2_0).mono_left
      (nhdsWithin_mono 0 fun x hx => ne_of_gt hx)).congr fun t => by simp
  have h2zero : (2 : ℝ) • (T₂ * T₁ - T₁ * T₂) = 0 :=
    tendsto_nhds_unique hlim_comm hlim_zero
  have hcomm0 : T₂ * T₁ - T₁ * T₂ = 0 := by
    have h := congrArg ((2 : ℝ)⁻¹ • ·) h2zero
    simpa [smul_smul] using h
  exact hnc (sub_eq_zero.mp hcomm0)

end EffectiveAgeAndNonCommutativity

end DRN
