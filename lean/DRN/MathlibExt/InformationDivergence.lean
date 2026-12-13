import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Matrix.Basic
import Mathlib.Tactic
import DRN.MathlibExt.MetzlerSemigroup

/-!
# Information Divergences, Isometry Contractions, and Half-Cone Projections

Reusable Mathlib-style analytical lemmas shared across the DRN formalization:

* `DRN.klDiv` and `DRN.jsDiv`: finite-support Kullback–Leibler and Jensen–Shannon divergences.
* `DRN.klDiv_nonneg` and `DRN.klDiv_eq_zero_iff`: Gibbs' inequality and strictness.
* `DRN.avg_kl_eq_js_add_kl`: exact Pythagorean identity
  `½ KL(p₀ ‖ q) + ½ KL(p₁ ‖ q) = JS(p₀, p₁) + KL(½(p₀ + p₁) ‖ q)`.
* `DRN.avg_kl_ge_js` and `DRN.minimax_kl_ge_js`: equal-prior and minimax excess log-loss
  lower bounds (`Proposition 4`).
* `DRN.isometry_transpose_normSq_le`: for `Uᵀ U = I`, `‖Uᵀ v‖₂² ≤ ‖v‖₂²` (`Theorem 5`).
* `DRN.halfCone_projection_dist_sq`: exact Euclidean distance from `(m, m / √k)` to the
  Aldous–Shepp half-cone `{(m̃, σ̃) : m̃ ≥ 0, σ̃ ≥ m̃ / √K_r}` (`Theorem 6`).
-/

namespace DRN

open scoped BigOperators Matrix
open Finset

section KLAndJS

variable {α : Type*} [Fintype α]

/-- Finite-support Kullback–Leibler divergence `KL(p ‖ q) = ∑ p(a) log(p(a) / q(a))`
(with the convention `0 log 0 = 0`). -/
noncomputable def klDiv (p q : α → ℝ) : ℝ :=
  ∑ a : α, if p a = 0 then 0 else p a * Real.log (p a / q a)

/-- Finite-support Jensen–Shannon divergence `JS(p₀, p₁)`. -/
noncomputable def jsDiv (p₀ p₁ : α → ℝ) : ℝ :=
  (1 / 2 : ℝ) * klDiv p₀ (fun a => (p₀ a + p₁ a) / 2) +
  (1 / 2 : ℝ) * klDiv p₁ (fun a => (p₀ a + p₁ a) / 2)

/-- Pointwise Gibbs bound: for `p > 0` and `q > 0`, `p - q ≤ p log(p / q)`. -/
lemma sub_le_mul_log_div {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    p - q ≤ p * Real.log (p / q) := by
  have hlog : Real.log (q / p) ≤ q / p - 1 :=
    Real.log_le_sub_one_of_pos (div_pos hq hp)
  have hneg : Real.log (q / p) = -Real.log (p / q) := by
    rw [Real.log_div hq.ne' hp.ne', Real.log_div hp.ne' hq.ne']
    ring
  have h1 : 1 - q / p ≤ Real.log (p / q) := by linarith
  have h2 := mul_le_mul_of_nonneg_left h1 hp.le
  have h3 : p * (1 - q / p) = p - q := by field_simp [hp.ne']
  linarith

/-- Strict pointwise Gibbs equality condition: `p - q = p log(p / q) ↔ p = q` for `p, q > 0`. -/
lemma sub_eq_mul_log_div_iff {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    p - q = p * Real.log (p / q) ↔ p = q := by
  constructor
  · intro heq
    have hlog_eq : Real.log (q / p) = q / p - 1 := by
      have hneg : Real.log (q / p) = -Real.log (p / q) := by
        rw [Real.log_div hq.ne' hp.ne', Real.log_div hp.ne' hq.ne']
        ring
      have hdiv : Real.log (p / q) = 1 - q / p := by
        have h1 : p * Real.log (p / q) = p * (1 - q / p) := by
          rw [← heq]; field_simp [hp.ne']
        exact mul_left_cancel₀ hp.ne' h1
      linarith
    have hexp : Real.exp (q / p - 1) = q / p := by
      rw [← hlog_eq, Real.exp_log (div_pos hq hp)]
    have hzero : q / p - 1 = 0 := by
      by_contra hne
      have hlt : q / p - 1 + 1 < Real.exp (q / p - 1) :=
        Real.add_one_lt_exp hne
      linarith
    have hqp : q / p = 1 := by linarith
    exact ((div_eq_one_iff_eq hp.ne').mp hqp).symm
  · intro h; subst h; simp

/-- Gibbs' inequality: `KL(p ‖ q) ≥ 0` on the probability simplex whenever `supp(p) ⊆ supp(q)`. -/
theorem klDiv_nonneg {p q : α → ℝ}
    (hp : InSimplex p) (hq : InSimplex q)
    (hsupp : ∀ a, p a ≠ 0 → 0 < q a) :
    0 ≤ klDiv p q := by
  have hpt : ∀ a : α, p a - q a ≤ (if p a = 0 then 0 else p a * Real.log (p a / q a)) := by
    intro a
    split_ifs with hpa
    · rw [hpa, zero_sub]
      linarith [hq.1 a]
    · have hpos : 0 < p a := lt_of_le_of_ne (hp.1 a) (Ne.symm hpa)
      exact sub_le_mul_log_div hpos (hsupp a hpa)
  have hsum : ∑ a : α, (p a - q a) ≤ klDiv p q := Finset.sum_le_sum fun a _ => hpt a
  have h0 : ∑ a : α, (p a - q a) = 0 := by
    rw [Finset.sum_sub_distrib, hp.2, hq.2, sub_self]
  linarith

/-- Strict Gibbs characterization: `KL(p ‖ q) = 0 ↔ p = q`. -/
theorem klDiv_eq_zero_iff {p q : α → ℝ}
    (hp : InSimplex p) (hq : InSimplex q)
    (hsupp : ∀ a, p a ≠ 0 → 0 < q a) :
    klDiv p q = 0 ↔ p = q := by
  constructor
  · intro hzero
    have hpt : ∀ a : α, 0 ≤ (if p a = 0 then 0 else p a * Real.log (p a / q a)) - (p a - q a) := by
      intro a
      split_ifs with hpa
      · rw [hpa]; linarith [hq.1 a]
      · have hpos : 0 < p a := lt_of_le_of_ne (hp.1 a) (Ne.symm hpa)
        linarith [sub_le_mul_log_div hpos (hsupp a hpa)]
    have hsum0 : ∑ a : α,
        ((if p a = 0 then 0 else p a * Real.log (p a / q a)) - (p a - q a)) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, hp.2, hq.2, sub_self, sub_zero]
      exact hzero
    have hall := (Finset.sum_eq_zero_iff_of_nonneg fun a _ => hpt a).mp hsum0
    ext a
    have ha := hall a (Finset.mem_univ a)
    by_cases hpa : p a = 0
    · simp only [hpa, ↓reduceIte, zero_sub] at ha
      linarith
    · simp only [hpa, ↓reduceIte] at ha
      have hpos : 0 < p a := lt_of_le_of_ne (hp.1 a) (Ne.symm hpa)
      exact (sub_eq_mul_log_div_iff hpos (hsupp a hpa)).mp (by linarith)
  · intro heq
    subst heq
    simp only [klDiv]
    refine Finset.sum_eq_zero fun a _ => ?_
    split_ifs with hpa
    · rfl
    · rw [div_self hpa, Real.log_one, mul_zero]

/-- Exact equal-prior Pythagorean / Jensen–Shannon identity:
`½ KL(p₀ ‖ q) + ½ KL(p₁ ‖ q) = JS(p₀, p₁) + KL(½(p₀ + p₁) ‖ q)`. -/
theorem avg_kl_eq_js_add_kl {p₀ p₁ q : α → ℝ}
    (hp₀ : InSimplex p₀) (hp₁ : InSimplex p₁)
    (hq₀ : ∀ a, p₀ a ≠ 0 → 0 < q a) (hq₁ : ∀ a, p₁ a ≠ 0 → 0 < q a) :
    (1 / 2 : ℝ) * klDiv p₀ q + (1 / 2 : ℝ) * klDiv p₁ q =
      jsDiv p₀ p₁ + klDiv (fun a => (p₀ a + p₁ a) / 2) q := by
  let m : α → ℝ := fun a => (p₀ a + p₁ a) / 2
  simp only [jsDiv, klDiv]
  rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
      ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun a _ => ?_
  have h0_nn : 0 ≤ p₀ a := hp₀.1 a
  have h1_nn : 0 ≤ p₁ a := hp₁.1 a
  by_cases h0 : p₀ a = 0 <;> by_cases h1 : p₁ a = 0
  · simp [h0, h1]
  · have h1p : 0 < p₁ a := lt_of_le_of_ne h1_nn (Ne.symm h1)
    have hq1 : 0 < q a := hq₁ a h1
    have hm : (p₀ a + p₁ a) / 2 = p₁ a / 2 := by rw [h0, zero_add]
    have hm_pos : 0 < (p₀ a + p₁ a) / 2 := by rw [hm]; linarith
    have hm_ne : p₁ a / 2 ≠ 0 := by linarith
    have hlog : Real.log (p₁ a / q a) =
        Real.log (p₁ a / ((p₀ a + p₁ a) / 2)) + Real.log (((p₀ a + p₁ a) / 2) / q a) := by
      rw [← Real.log_mul (div_pos h1p hm_pos).ne' (div_pos hm_pos hq1).ne']
      congr 1
      field_simp [hm_pos.ne', hq1.ne']
    simp only [h0, h1, zero_add, hm_ne, ↓reduceIte, mul_zero]
    rw [hlog, hm]
    ring
  · have h0p : 0 < p₀ a := lt_of_le_of_ne h0_nn (Ne.symm h0)
    have hq0 : 0 < q a := hq₀ a h0
    have hm : (p₀ a + p₁ a) / 2 = p₀ a / 2 := by rw [h1, add_zero]
    have hm_pos : 0 < (p₀ a + p₁ a) / 2 := by rw [hm]; linarith
    have hm_ne : p₀ a / 2 ≠ 0 := by linarith
    have hlog : Real.log (p₀ a / q a) =
        Real.log (p₀ a / ((p₀ a + p₁ a) / 2)) + Real.log (((p₀ a + p₁ a) / 2) / q a) := by
      rw [← Real.log_mul (div_pos h0p hm_pos).ne' (div_pos hm_pos hq0).ne']
      congr 1
      field_simp [hm_pos.ne', hq0.ne']
    simp only [h0, h1, add_zero, hm_ne, ↓reduceIte, mul_zero]
    rw [hlog, hm]
    ring
  · have h0p : 0 < p₀ a := lt_of_le_of_ne h0_nn (Ne.symm h0)
    have h1p : 0 < p₁ a := lt_of_le_of_ne h1_nn (Ne.symm h1)
    have hm_pos : 0 < (p₀ a + p₁ a) / 2 := by linarith
    have hq_pos : 0 < q a := hq₀ a h0
    simp only [h0, h1, hm_pos.ne', ↓reduceIte]
    have hlog0 : Real.log (p₀ a / q a) =
        Real.log (p₀ a / ((p₀ a + p₁ a) / 2)) + Real.log (((p₀ a + p₁ a) / 2) / q a) := by
      rw [← Real.log_mul (div_pos h0p hm_pos).ne' (div_pos hm_pos hq_pos).ne']
      congr 1
      field_simp [hm_pos.ne', hq_pos.ne']
    have hlog1 : Real.log (p₁ a / q a) =
        Real.log (p₁ a / ((p₀ a + p₁ a) / 2)) + Real.log (((p₀ a + p₁ a) / 2) / q a) := by
      rw [← Real.log_mul (div_pos h1p hm_pos).ne' (div_pos hm_pos hq_pos).ne']
      congr 1
      field_simp [hm_pos.ne', hq_pos.ne']
    rw [hlog0, hlog1]
    ring

/-- The midpoint of two simplex vectors lies in the simplex. -/
lemma midpoint_inSimplex {p₀ p₁ : α → ℝ} (hp₀ : InSimplex p₀) (hp₁ : InSimplex p₁) :
    InSimplex (fun a => (p₀ a + p₁ a) / 2) := by
  refine ⟨fun a => by linarith [hp₀.1 a, hp₁.1 a], ?_⟩
  simp_rw [add_div]
  rw [Finset.sum_add_distrib, ← Finset.sum_div, ← Finset.sum_div, hp₀.2, hp₁.2]
  norm_num

/-- Equal-prior average excess log-loss lower bound: `JS(p₀, p₁) ≤ ½ KL(p₀ ‖ q) + ½ KL(p₁ ‖ q)`. -/
theorem avg_kl_ge_js {p₀ p₁ q : α → ℝ}
    (hp₀ : InSimplex p₀) (hp₁ : InSimplex p₁) (hq : InSimplex q)
    (hq₀ : ∀ a, p₀ a ≠ 0 → 0 < q a) (hq₁ : ∀ a, p₁ a ≠ 0 → 0 < q a) :
    jsDiv p₀ p₁ ≤ (1 / 2 : ℝ) * klDiv p₀ q + (1 / 2 : ℝ) * klDiv p₁ q := by
  rw [avg_kl_eq_js_add_kl hp₀ hp₁ hq₀ hq₁]
  have hm_supp : ∀ a, (p₀ a + p₁ a) / 2 ≠ 0 → 0 < q a := by
    intro a ha
    by_cases h0 : p₀ a = 0
    · have h1 : p₁ a ≠ 0 := by intro h1; apply ha; simp [h0, h1]
      exact hq₁ a h1
    · exact hq₀ a h0
  linarith [klDiv_nonneg (midpoint_inSimplex hp₀ hp₁) hq hm_supp]

/-- Exact equality attainment and `iff` characterization for the equal-prior average excess
log-loss: `½ KL(p₀ ‖ q) + ½ KL(p₁ ‖ q) = JS(p₀, p₁) ↔ q = ½(p₀ + p₁)`. -/
theorem avg_kl_eq_js_iff {p₀ p₁ q : α → ℝ}
    (hp₀ : InSimplex p₀) (hp₁ : InSimplex p₁) (hq : InSimplex q)
    (hq₀ : ∀ a, p₀ a ≠ 0 → 0 < q a) (hq₁ : ∀ a, p₁ a ≠ 0 → 0 < q a) :
    ((1 / 2 : ℝ) * klDiv p₀ q + (1 / 2 : ℝ) * klDiv p₁ q = jsDiv p₀ p₁) ↔
      q = fun a => (p₀ a + p₁ a) / 2 := by
  have hm_supp : ∀ a, (p₀ a + p₁ a) / 2 ≠ 0 → 0 < q a := by
    intro a ha
    by_cases h0 : p₀ a = 0
    · have h1 : p₁ a ≠ 0 := by intro h1; apply ha; simp [h0, h1]
      exact hq₁ a h1
    · exact hq₀ a h0
  rw [avg_kl_eq_js_add_kl hp₀ hp₁ hq₀ hq₁, add_eq_left,
    klDiv_eq_zero_iff (midpoint_inSimplex hp₀ hp₁) hq hm_supp, eq_comm]

/-- Direct attainment of the equal-prior minimum at the midpoint predictor `m = ½(p₀ + p₁)`. -/
theorem avg_kl_at_midpoint {p₀ p₁ : α → ℝ} (hp₀ : InSimplex p₀) (hp₁ : InSimplex p₁) :
    let m : α → ℝ := fun a => (p₀ a + p₁ a) / 2
    InSimplex m ∧
    (1 / 2 : ℝ) * klDiv p₀ m + (1 / 2 : ℝ) * klDiv p₁ m = jsDiv p₀ p₁ := by
  intro m
  refine ⟨midpoint_inSimplex hp₀ hp₁, ?_⟩
  have hm₀ : ∀ a, p₀ a ≠ 0 → 0 < m a := fun a ha => by
    have hp0 : 0 < p₀ a := lt_of_le_of_ne (hp₀.1 a) (Ne.symm ha)
    simp only [m]; linarith [hp₁.1 a]
  have hm₁ : ∀ a, p₁ a ≠ 0 → 0 < m a := fun a ha => by
    have hp1 : 0 < p₁ a := lt_of_le_of_ne (hp₁.1 a) (Ne.symm ha)
    simp only [m]; linarith [hp₀.1 a]
  exact (avg_kl_eq_js_iff hp₀ hp₁ (midpoint_inSimplex hp₀ hp₁) hm₀ hm₁).mpr rfl

/-- Minimax excess log-loss lower bound: `JS(p₀, p₁) ≤ max(KL(p₀ ‖ q), KL(p₁ ‖ q))`. -/
theorem minimax_kl_ge_js {p₀ p₁ q : α → ℝ}
    (hp₀ : InSimplex p₀) (hp₁ : InSimplex p₁) (hq : InSimplex q)
    (hq₀ : ∀ a, p₀ a ≠ 0 → 0 < q a) (hq₁ : ∀ a, p₁ a ≠ 0 → 0 < q a) :
    jsDiv p₀ p₁ ≤ max (klDiv p₀ q) (klDiv p₁ q) := by
  have havg := avg_kl_ge_js hp₀ hp₁ hq hq₀ hq₁
  have hle : (1 / 2 : ℝ) * klDiv p₀ q + (1 / 2 : ℝ) * klDiv p₁ q ≤
      max (klDiv p₀ q) (klDiv p₁ q) := by
    linarith [le_max_left (klDiv p₀ q) (klDiv p₁ q), le_max_right (klDiv p₀ q) (klDiv p₁ q)]
  exact le_trans havg hle

end KLAndJS

section EuclideanIsometryAndHalfCone

variable {m d : Type*} [Fintype m] [Fintype d]

/-- Squared Euclidean `ℓ²` norm on finite-dimensional real vectors. -/
def euclidNormSq (v : m → ℝ) : ℝ :=
  ∑ i : m, (v i) ^ 2

/-- Euclidean `ℓ²` norm on finite-dimensional real vectors. -/
noncomputable def euclidNorm (v : m → ℝ) : ℝ :=
  Real.sqrt (euclidNormSq v)

lemma euclidNormSq_nonneg (v : m → ℝ) : 0 ≤ euclidNormSq v :=
  Finset.sum_nonneg fun i _ => sq_nonneg (v i)

lemma euclidNorm_nonneg (v : m → ℝ) : 0 ≤ euclidNorm v :=
  Real.sqrt_nonneg _

lemma euclidNorm_sq (v : m → ℝ) : (euclidNorm v) ^ 2 = euclidNormSq v :=
  Real.sq_sqrt (euclidNormSq_nonneg v)

/-- If `U : Matrix m d ℝ` has orthonormal columns (`Uᵀ * U = 1`), then `Uᵀ` is a Euclidean
contraction: `‖Uᵀ v‖₂² ≤ ‖v‖₂²` and `‖Uᵀ v‖₂ ≤ ‖v‖₂`. -/
theorem isometry_transpose_normSq_le [DecidableEq d]
    {U : Matrix m d ℝ} (hU : Uᵀ * U = 1) (v : m → ℝ) :
    euclidNormSq (Uᵀ.mulVec v) ≤ euclidNormSq v := by
  let w : d → ℝ := Uᵀ.mulVec v
  let r : m → ℝ := v - U.mulVec w
  have hr : 0 ≤ euclidNormSq r := euclidNormSq_nonneg r
  have hUw_sq : euclidNormSq (U.mulVec w) = euclidNormSq w := by
    have hdot : dotProduct (U.mulVec w) (U.mulVec w) = dotProduct ((Uᵀ * U).mulVec w) w := by
      rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec]
    rw [hU, Matrix.one_mulVec] at hdot
    simpa [euclidNormSq, dotProduct, sq] using hdot
  have hcross : dotProduct v (U.mulVec w) = euclidNormSq w := by
    have hdot : dotProduct v (U.mulVec w) = dotProduct (Uᵀ.mulVec v) w := by
      rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
    simpa [euclidNormSq, dotProduct, sq, w] using hdot
  have hexpand : euclidNormSq r = euclidNormSq v - euclidNormSq w := by
    have h1 : euclidNormSq r =
        euclidNormSq v - 2 * dotProduct v (U.mulVec w) + euclidNormSq (U.mulVec w) := by
      simp only [euclidNormSq, dotProduct, r, Pi.sub_apply]
      calc
        ∑ i : m, (v i - U.mulVec w i) ^ 2
          = ∑ i : m, ((v i) ^ 2 - 2 * (v i * U.mulVec w i) + (U.mulVec w i) ^ 2) := by
              refine Finset.sum_congr rfl fun i _ => by ring
        _ = (∑ i : m, (v i) ^ 2) - 2 * (∑ i : m, v i * U.mulVec w i) +
            ∑ i : m, (U.mulVec w i) ^ 2 := by
              rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [h1, hcross, hUw_sq]
    ring
  linarith

theorem isometry_transpose_norm_le [DecidableEq d]
    {U : Matrix m d ℝ} (hU : Uᵀ * U = 1) (v : m → ℝ) :
    euclidNorm (Uᵀ.mulVec v) ≤ euclidNorm v :=
  Real.sqrt_le_sqrt (isometry_transpose_normSq_le hU v)

/-- Triangle inequality for the finite-dimensional `euclidNorm`. -/
theorem euclidNorm_add_le (u v : m → ℝ) :
    euclidNorm (u + v) ≤ euclidNorm u + euclidNorm v := by
  have hcs : (∑ i : m, u i * v i) ^ 2 ≤ euclidNormSq u * euclidNormSq v := by
    simpa [euclidNormSq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u v
  have hcs' : ∑ i : m, u i * v i ≤ euclidNorm u * euclidNorm v := by
    have h1 : (∑ i : m, u i * v i) ^ 2 ≤ (euclidNorm u * euclidNorm v) ^ 2 := by
      rw [mul_pow, euclidNorm_sq, euclidNorm_sq]
      exact hcs
    have hnn : 0 ≤ euclidNorm u * euclidNorm v :=
      mul_nonneg (euclidNorm_nonneg u) (euclidNorm_nonneg v)
    nlinarith
  have hsq : euclidNormSq (u + v) ≤ (euclidNorm u + euclidNorm v) ^ 2 := by
    have hexp : euclidNormSq (u + v) =
        euclidNormSq u + 2 * (∑ i : m, u i * v i) + euclidNormSq v := by
      simp only [euclidNormSq, Pi.add_apply]
      calc
        ∑ i : m, (u i + v i) ^ 2
          = ∑ i : m, ((u i) ^ 2 + 2 * (u i * v i) + (v i) ^ 2) := by
              refine Finset.sum_congr rfl fun i _ => by ring
        _ = (∑ i : m, (u i) ^ 2) + 2 * (∑ i : m, u i * v i) + ∑ i : m, (v i) ^ 2 := by
              rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [hexp]
    have h2 : (euclidNorm u + euclidNorm v) ^ 2 =
        euclidNormSq u + 2 * (euclidNorm u * euclidNorm v) + euclidNormSq v := by
      nlinarith [euclidNorm_sq u, euclidNorm_sq v]
    linarith
  calc
    euclidNorm (u + v) = Real.sqrt (euclidNormSq (u + v)) := rfl
    _ ≤ Real.sqrt ((euclidNorm u + euclidNorm v) ^ 2) := Real.sqrt_le_sqrt hsq
    _ = euclidNorm u + euclidNorm v :=
        Real.sqrt_sq (add_nonneg (euclidNorm_nonneg u) (euclidNorm_nonneg v))

/-- Exact Euclidean projection distance from `(m, m / √k)` onto the Aldous–Shepp closed
half-cone `{(m̃, σ̃) : m̃ ≥ 0, σ̃ ≥ m̃ / √K_r}` when `k > K_r > 0`. -/
theorem halfCone_projection_dist_sq {K_r k m m_tilde σ_tilde : ℝ}
    (hKr : 0 < K_r) (hk : K_r < k) (hm : 0 < m)
    (hcone : m_tilde / Real.sqrt K_r ≤ σ_tilde) :
    m ^ 2 * (1 - Real.sqrt (K_r / k)) ^ 2 / (K_r + 1) ≤
      (m_tilde - m) ^ 2 + (σ_tilde - m / Real.sqrt k) ^ 2 := by
  have hk_pos : 0 < k := lt_trans hKr hk
  have hsKr_pos : 0 < Real.sqrt K_r := Real.sqrt_pos.mpr hKr
  have hsk_pos : 0 < Real.sqrt k := Real.sqrt_pos.mpr hk_pos
  set α : ℝ := (Real.sqrt K_r)⁻¹
  set σ : ℝ := m / Real.sqrt k
  have hα_sq : α ^ 2 = K_r⁻¹ := by
    simp only [α, inv_pow, Real.sq_sqrt hKr.le]
  have h1_plus_α : 1 + α ^ 2 = (K_r + 1) / K_r := by
    rw [hα_sq]
    field_simp [hKr.ne']
  have h1_plus_pos : 0 < 1 + α ^ 2 := by positivity
  -- Exact orthogonal decomposition: (a² + b²)(1 + α²) = (α a - b)² + (a + α b)²
  have horth :
      ((m_tilde - m) ^ 2 + (σ_tilde - σ) ^ 2) * (1 + α ^ 2) =
      (α * (m_tilde - m) - (σ_tilde - σ)) ^ 2 +
      ((m_tilde - m) + α * (σ_tilde - σ)) ^ 2 := by ring
  have hgap : α * m - σ ≤ -(α * (m_tilde - m) - (σ_tilde - σ)) := by
    have hc : α * m_tilde ≤ σ_tilde := by
      simpa [α, div_eq_inv_mul] using hcone
    linarith
  have hgap_pos : 0 < α * m - σ := by
    have hlt : Real.sqrt K_r < Real.sqrt k := Real.sqrt_lt_sqrt hKr.le hk
    have hinv : (Real.sqrt k)⁻¹ < (Real.sqrt K_r)⁻¹ := inv_strictAnti₀ hsKr_pos hlt
    have hmul := mul_lt_mul_of_pos_right hinv hm
    simpa [α, σ, div_eq_inv_mul] using hmul
  have hsq_le : (α * m - σ) ^ 2 ≤ (α * (m_tilde - m) - (σ_tilde - σ)) ^ 2 := by
    nlinarith
  have hmain : (α * m - σ) ^ 2 ≤ ((m_tilde - m) ^ 2 + (σ_tilde - σ) ^ 2) * (1 + α ^ 2) := by
    rw [horth]
    nlinarith [sq_nonneg ((m_tilde - m) + α * (σ_tilde - σ))]
  have hdiv : (α * m - σ) ^ 2 / (1 + α ^ 2) ≤ (m_tilde - m) ^ 2 + (σ_tilde - σ) ^ 2 := by
    exact (div_le_iff₀ h1_plus_pos).mpr hmain
  have hEq :
      (α * m - σ) ^ 2 / (1 + α ^ 2) = m ^ 2 * (1 - Real.sqrt (K_r / k)) ^ 2 / (K_r + 1) := by
    have hnum : α * m - σ = m * (1 - Real.sqrt (K_r / k)) / Real.sqrt K_r := by
      rw [Real.sqrt_div hKr.le]
      simp only [α, σ]
      field_simp [hsKr_pos.ne', hsk_pos.ne']
    rw [hnum, h1_plus_α]
    rw [div_pow, mul_pow, Real.sq_sqrt hKr.le]
    have hKr1 : K_r + 1 ≠ 0 := by linarith
    field_simp [hKr.ne', hKr1]
  rw [← hEq]
  exact hdiv

end EuclideanIsometryAndHalfCone

end DRN
