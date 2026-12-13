import Mathlib.Algebra.Polynomial.Eval.Defs
import Mathlib.Algebra.Polynomial.Degree.Operations
import Mathlib.Algebra.Polynomial.Derivative
import Mathlib.LinearAlgebra.Matrix.Charpoly.Coeff
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Polynomial
import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Data.Matrix.Block
import Mathlib.Tactic
import DRN.MathlibExt.MetzlerSemigroup
import DRN.MathlibExt.ErlangPhaseType

/-!
# Exact Compilation of Competing Mixed-Erlang and Hyper-Erlang Clocks

Formalizes **Proposition 1** (`prop:race`) and **Proposition 2** (`prop:hyper_race`)
from Supplementary Section A.2:

* `DRN.racePoly` & `DRN.raceSubDensity_eq_exp_mul_poly`: exact polynomial expansion
  `k_e(t) = f_e(t) ∏_{r ≠ e} S_r(t) = e^{-Λ t} ∑_{j=0}^{L-1} a_{e,j} t^j` with
  `Λ = ∑_e λ_e` and `L = 1 + ∑_e (K_e - 1)`.
* `DRN.raceWeight_nonneg` & `DRN.racePoly_top_coeff_pos`: nonnegativity of compiled
  Erlang weights `b_{e,n} ≥ 0` and strict positivity of top coefficient `a_{e,L-1} > 0`.
* `DRN.race_mass_conservation`: exact mass conservation `∑_e ∑_n b_{e,n} = 1`.
* `DRN.prop_race_compilation`: **Proposition 1 (`prop:race`, Part 1)** — the sequential `L`-stage
  Coxian realization is Metzler, has strictly positive remaining-mass denominators `R_n > 0`
  (`R_0 = 1`), nonnegative per-mark exit rates balancing the columns of `T_Cox`, and reproduces
  `k_e(t)` identically for all `t : ℝ`.
* `DRN.race_realization_dim_ge`: **Proposition 1 (`prop:race`, Part 2 — Minimality)** — every
  time-invariant linear realization `(ι, T', b', d')` reproducing `k_e(t)` requires dimension
  `Fintype.card ι ≥ L` (proved via Cayley–Hamilton differential-operator annihilation).
* `DRN.prop_race_real_analytic`: **Proposition 1 (`prop:race`, Part 3 — Real-analyticity)** —
  every generator entry and per-mark exit rate is `AnalyticAt ℝ` in `(λ, w)` on
  `{λ_e > 0, w_e ≥ 0, w_{e, K_e} > 0}`.
* `DRN.uniform_cap_graph_states`: uniform-cap graph compilation compiles into
  `V + (K - 1) E` states.
* `DRN.prop_hyper_race_multilinear`, `DRN.prop_hyper_race_block_coxian`,
  `DRN.hyper_race_compression_ratio`, & `DRN.prop_hyper_race_arbitrary_burstiness`:
  **Proposition 2 (`prop:hyper_race`)** — exact positive block-Coxian decomposition
  (simplex entry `b_hyper`, Metzler `T_hyper`, nonnegative exit rates, mass conservation,
  dimension `M^d (1 + d (K - 1))`, compression ratio `K^d / (1 + d (K - 1))`), plus exact
  attainment of arbitrary burstiness `CV = C` for every `M ≥ 2`, `C > 1`, and fixed cap `K ≥ 1`.
-/

namespace DRN

open scoped BigOperators Matrix
open Finset Polynomial Matrix

section Proposition1MixedErlangRace

variable {d : ℕ}

/-- Polynomial part of `mixedErlangSurvival`: `∑_{j=0}^{K-1} (q_j λ^j / j!) X^j`. -/
noncomputable def survivalPoly {K : ℕ} (lam : ℝ) (w : Fin K → ℝ) : Polynomial ℝ :=
  ∑ j : Fin K, Polynomial.C (mixedErlangTail w j * lam ^ j.val / (j.val.factorial : ℝ)) *
    Polynomial.X ^ j.val

/-- Polynomial part of `mixedErlangDensity`: `∑_{j=0}^{K-1} (w_j λ^{j+1} / j!) X^j`. -/
noncomputable def densityPoly {K : ℕ} (lam : ℝ) (w : Fin K → ℝ) : Polynomial ℝ :=
  ∑ j : Fin K, Polynomial.C (w j * lam ^ (j.val + 1) / (j.val.factorial : ℝ)) *
    Polynomial.X ^ j.val

lemma eval_survivalPoly {K : ℕ} (lam : ℝ) (w : Fin K → ℝ) (t : ℝ) :
    Real.exp (-(lam * t)) * (survivalPoly lam w).eval t = mixedErlangSurvival lam w t := by
  simp only [survivalPoly, mixedErlangSurvival, Polynomial.eval_finsetSum,
    Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_pow, Polynomial.eval_X]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [mul_pow]; ring

lemma eval_densityPoly {K : ℕ} (lam : ℝ) (w : Fin K → ℝ) (t : ℝ) :
    Real.exp (-(lam * t)) * (densityPoly lam w).eval t = mixedErlangDensity lam w t := by
  simp only [densityPoly, mixedErlangDensity, Polynomial.eval_finsetSum,
    Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_pow, Polynomial.eval_X]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [pow_succ, mul_pow]; ring

lemma survivalPoly_coeff {K : ℕ} (lam : ℝ) (w : Fin K → ℝ) (m : ℕ) :
    (survivalPoly lam w).coeff m =
      if h : m < K then mixedErlangTail w ⟨m, h⟩ * lam ^ m / (m.factorial : ℝ) else 0 := by
  simp only [survivalPoly, Polynomial.finsetSum_coeff, Polynomial.coeff_C_mul,
    Polynomial.coeff_X_pow]
  by_cases h : m < K
  · rw [dif_pos h, Finset.sum_eq_single ⟨m, h⟩]
    · simp
    · intro j _ hne
      have hjm : m ≠ j.val := fun heq => hne (Fin.ext heq.symm)
      simp [hjm]
    · intro hm; exact (hm (Finset.mem_univ _)).elim
  · rw [dif_neg h]
    refine Finset.sum_eq_zero fun j _ => ?_
    have hjm : m ≠ j.val := by omega
    simp [hjm]

lemma densityPoly_coeff {K : ℕ} (lam : ℝ) (w : Fin K → ℝ) (m : ℕ) :
    (densityPoly lam w).coeff m =
      if h : m < K then w ⟨m, h⟩ * lam ^ (m + 1) / (m.factorial : ℝ) else 0 := by
  simp only [densityPoly, Polynomial.finsetSum_coeff, Polynomial.coeff_C_mul,
    Polynomial.coeff_X_pow]
  by_cases h : m < K
  · rw [dif_pos h, Finset.sum_eq_single ⟨m, h⟩]
    · simp
    · intro j _ hne
      have hjm : m ≠ j.val := fun heq => hne (Fin.ext heq.symm)
      simp [hjm]
    · intro hm; exact (hm (Finset.mem_univ _)).elim
  · rw [dif_neg h]
    refine Finset.sum_eq_zero fun j _ => ?_
    have hjm : m ≠ j.val := by omega
    simp [hjm]

lemma survivalPoly_coeff_nonneg {K : ℕ} {lam : ℝ} (hlam : 0 ≤ lam)
    {w : Fin K → ℝ} (hw : ∀ j, 0 ≤ w j) (m : ℕ) :
    0 ≤ (survivalPoly lam w).coeff m := by
  rw [survivalPoly_coeff]
  split_ifs with h
  · exact div_nonneg (mul_nonneg (mixedErlangTail_nonneg hw _) (pow_nonneg hlam _))
      (Nat.cast_nonneg _)
  · exact le_rfl

lemma densityPoly_coeff_nonneg {K : ℕ} {lam : ℝ} (hlam : 0 ≤ lam)
    {w : Fin K → ℝ} (hw : ∀ j, 0 ≤ w j) (m : ℕ) :
    0 ≤ (densityPoly lam w).coeff m := by
  rw [densityPoly_coeff]
  split_ifs with h
  · exact div_nonneg (mul_nonneg (hw _) (pow_nonneg hlam _)) (Nat.cast_nonneg _)
  · exact le_rfl

lemma survivalPoly_natDegree_le {K : ℕ} (hK : 1 ≤ K) (lam : ℝ) (w : Fin K → ℝ) :
    (survivalPoly lam w).natDegree ≤ K - 1 := by
  refine Polynomial.natDegree_le_iff_coeff_eq_zero.mpr fun m hm => ?_
  rw [survivalPoly_coeff, dif_neg (by omega)]

lemma densityPoly_natDegree_le {K : ℕ} (hK : 1 ≤ K) (lam : ℝ) (w : Fin K → ℝ) :
    (densityPoly lam w).natDegree ≤ K - 1 := by
  refine Polynomial.natDegree_le_iff_coeff_eq_zero.mpr fun m hm => ?_
  rw [densityPoly_coeff, dif_neg (by omega)]

lemma survivalPoly_top_coeff_pos {K : ℕ} (hK : 1 ≤ K) {lam : ℝ} (hlam : 0 < lam)
    {w : Fin K → ℝ} (hw_top : 0 < w ⟨K - 1, by omega⟩) :
    0 < (survivalPoly lam w).coeff (K - 1) := by
  rw [survivalPoly_coeff, dif_pos (by omega)]
  have htail : mixedErlangTail w ⟨K - 1, by omega⟩ = w ⟨K - 1, by omega⟩ := by
    simp only [mixedErlangTail]
    rw [Finset.sum_eq_single ⟨K - 1, by omega⟩]
    · simp
    · intro n _ hne
      have hlt : ¬ (K - 1 ≤ n.val) := by
        have h1 := n.isLt
        intro hle
        apply hne; ext; dsimp; omega
      simp [hlt]
    · intro h; exact (h (Finset.mem_univ _)).elim
  rw [htail]
  exact div_pos (mul_pos hw_top (pow_pos hlam _)) (Nat.cast_pos.mpr (Nat.factorial_pos _))

lemma densityPoly_top_coeff_pos {K : ℕ} (hK : 1 ≤ K) {lam : ℝ} (hlam : 0 < lam)
    {w : Fin K → ℝ} (hw_top : 0 < w ⟨K - 1, by omega⟩) :
    0 < (densityPoly lam w).coeff (K - 1) := by
  rw [densityPoly_coeff, dif_pos (by omega)]
  exact div_pos (mul_pos hw_top (pow_pos hlam _)) (Nat.cast_pos.mpr (Nat.factorial_pos _))

/-- Helper: product of polynomials with nonnegative coefficients has nonnegative coefficients. -/
lemma poly_mul_coeff_nonneg {p q : Polynomial ℝ}
    (hp : ∀ m, 0 ≤ p.coeff m) (hq : ∀ m, 0 ≤ q.coeff m) (m : ℕ) :
    0 ≤ (p * q).coeff m := by
  rw [Polynomial.coeff_mul]
  exact Finset.sum_nonneg fun x _ => mul_nonneg (hp x.1) (hq x.2)

lemma poly_prod_coeff_nonneg {ι : Type*} (s : Finset ι) (f : ι → Polynomial ℝ)
    (hf : ∀ i ∈ s, ∀ m, 0 ≤ (f i).coeff m) :
    ∀ m, 0 ≤ (∏ i ∈ s, f i).coeff m := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    intro m
    simp only [Finset.prod_empty, Polynomial.coeff_one]
    split_ifs <;> norm_num
  | insert a s ha ih =>
    intro m
    rw [Finset.prod_insert ha]
    exact poly_mul_coeff_nonneg
      (hf a (Finset.mem_insert_self a s))
      (ih fun i hi => hf i (Finset.mem_insert_of_mem hi)) m

/-- Compiled dimension `L = 1 + ∑_e (K_e - 1)` of a marked race among `d` mixed-Erlang clocks. -/
def raceDim (K : Fin d → ℕ) : ℕ :=
  1 + ∑ e : Fin d, (K e - 1)

instance raceDim_neZero (K : Fin d → ℕ) : NeZero (raceDim K) :=
  ⟨by unfold raceDim; omega⟩

/-- Total stage rate `Λ = ∑_e λ_e`. -/
def raceRate (lam : Fin d → ℝ) : ℝ :=
  ∑ e : Fin d, lam e

/-- Cause-specific sub-density `k_e(t) = f_e(t) ∏_{r ≠ e} S_r(t)` of a competing mixed-Erlang race. -/
noncomputable def raceSubDensity (K : Fin d → ℕ) (lam : Fin d → ℝ)
    (w : ∀ e : Fin d, Fin (K e) → ℝ) (e : Fin d) (t : ℝ) : ℝ :=
  mixedErlangDensity (lam e) (w e) t *
    ∏ r ∈ Finset.univ.erase e, mixedErlangSurvival (lam r) (w r) t

/-- Polynomial part `P_e(X) = densityPoly_e(X) * ∏_{r ≠ e} survivalPoly_r(X)` of `k_e(t)`. -/
noncomputable def racePoly (K : Fin d → ℕ) (lam : Fin d → ℝ)
    (w : ∀ e : Fin d, Fin (K e) → ℝ) (e : Fin d) : Polynomial ℝ :=
  densityPoly (lam e) (w e) * ∏ r ∈ Finset.univ.erase e, survivalPoly (lam r) (w r)

/-- Exact exponential-polynomial factorization: `k_e(t) = e^{-Λ t} P_e(t)`. -/
theorem raceSubDensity_eq_exp_mul_poly (K : Fin d → ℕ) (lam : Fin d → ℝ)
    (w : ∀ e : Fin d, Fin (K e) → ℝ) (e : Fin d) (t : ℝ) :
    raceSubDensity K lam w e t =
      Real.exp (-(raceRate lam * t)) * (racePoly K lam w e).eval t := by
  simp only [raceSubDensity, racePoly, Polynomial.eval_mul, Polynomial.eval_prod]
  rw [← eval_densityPoly]
  have hprod :
      ∏ r ∈ Finset.univ.erase e, mixedErlangSurvival (lam r) (w r) t =
      (∏ r ∈ Finset.univ.erase e, Real.exp (-(lam r * t))) *
      (∏ r ∈ Finset.univ.erase e, (survivalPoly (lam r) (w r)).eval t) := by
    rw [← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun r _ => (eval_survivalPoly _ _ _).symm
  rw [hprod]
  have hexp_all :
      Real.exp (-(lam e * t)) * ∏ r ∈ Finset.univ.erase e, Real.exp (-(lam r * t)) =
      Real.exp (-(raceRate lam * t)) := by
    rw [← Real.exp_sum, ← Real.exp_add]
    congr 1
    simp only [raceRate, Finset.sum_mul, ← Finset.sum_neg_distrib]
    exact Finset.add_sum_erase Finset.univ (fun r : Fin d => -(lam r * t)) (Finset.mem_univ e)
  calc
    Real.exp (-(lam e * t)) * (densityPoly (lam e) (w e)).eval t *
        ((∏ r ∈ Finset.univ.erase e, Real.exp (-(lam r * t))) *
         ∏ r ∈ Finset.univ.erase e, (survivalPoly (lam r) (w r)).eval t)
      = (Real.exp (-(lam e * t)) * ∏ r ∈ Finset.univ.erase e, Real.exp (-(lam r * t))) *
        ((densityPoly (lam e) (w e)).eval t *
         ∏ r ∈ Finset.univ.erase e, (survivalPoly (lam r) (w r)).eval t) := by ring
    _ = Real.exp (-(raceRate lam * t)) *
        ((densityPoly (lam e) (w e)).eval t *
         ∏ r ∈ Finset.univ.erase e, (survivalPoly (lam r) (w r)).eval t) := by rw [hexp_all]

lemma racePoly_natDegree_le (K : Fin d → ℕ) (hK : ∀ e, 1 ≤ K e)
    (lam : Fin d → ℝ) (w : ∀ e : Fin d, Fin (K e) → ℝ) (e : Fin d) :
    (racePoly K lam w e).natDegree ≤ raceDim K - 1 := by
  have hprod_deg : (∏ r ∈ Finset.univ.erase e, survivalPoly (lam r) (w r)).natDegree ≤
      ∑ r ∈ Finset.univ.erase e, (K r - 1) := by
    calc
      (∏ r ∈ Finset.univ.erase e, survivalPoly (lam r) (w r)).natDegree
        ≤ ∑ r ∈ Finset.univ.erase e, (survivalPoly (lam r) (w r)).natDegree :=
          Polynomial.natDegree_prod_le _ _
      _ ≤ ∑ r ∈ Finset.univ.erase e, (K r - 1) :=
          Finset.sum_le_sum fun r _ => survivalPoly_natDegree_le (hK r) _ _
  calc
    (racePoly K lam w e).natDegree
      ≤ (densityPoly (lam e) (w e)).natDegree +
        (∏ r ∈ Finset.univ.erase e, survivalPoly (lam r) (w r)).natDegree :=
          Polynomial.natDegree_mul_le
    _ ≤ (K e - 1) + ∑ r ∈ Finset.univ.erase e, (K r - 1) :=
          add_le_add (densityPoly_natDegree_le (hK e) _ _) hprod_deg
    _ = ∑ r : Fin d, (K r - 1) :=
          Finset.add_sum_erase Finset.univ (fun r : Fin d => K r - 1) (Finset.mem_univ e)
    _ = raceDim K - 1 := by unfold raceDim; omega

/-- Strict positivity of the top coefficient `a_{e, L-1} > 0` under `λ_r > 0` and `w_{r, K_r} > 0`,
which forces exact degree `L - 1` (hence an order-`L` pole at `s = -Λ` and minimality `dim ≥ L`). -/
theorem racePoly_top_coeff_pos (K : Fin d → ℕ) (hK : ∀ e, 1 ≤ K e)
    (lam : Fin d → ℝ) (hlam : ∀ e, 0 < lam e)
    (w : ∀ e : Fin d, Fin (K e) → ℝ)
    (hw_top : ∀ e, 0 < w e ⟨K e - 1, by have := hK e; omega⟩) (e : Fin d) :
    0 < (racePoly K lam w e).coeff (raceDim K - 1) ∧
    (racePoly K lam w e).natDegree = raceDim K - 1 := by
  have hdeg_s : ∀ r : Fin d, (survivalPoly (lam r) (w r)).natDegree = K r - 1 := fun r =>
    le_antisymm (survivalPoly_natDegree_le (hK r) _ _)
      (Polynomial.le_natDegree_of_ne_zero (survivalPoly_top_coeff_pos (hK r) (hlam r) (hw_top r)).ne')
  have hdeg_d : (densityPoly (lam e) (w e)).natDegree = K e - 1 :=
    le_antisymm (densityPoly_natDegree_le (hK e) _ _)
      (Polynomial.le_natDegree_of_ne_zero (densityPoly_top_coeff_pos (hK e) (hlam e) (hw_top e)).ne')
  have hne_s : ∀ r ∈ Finset.univ.erase e, survivalPoly (lam r) (w r) ≠ 0 := fun r _ h0 => by
    have hpos := survivalPoly_top_coeff_pos (hK r) (hlam r) (hw_top r)
    rw [h0, Polynomial.coeff_zero] at hpos
    exact lt_irrefl 0 hpos
  have hne_d : densityPoly (lam e) (w e) ≠ 0 := fun h0 => by
    have hpos := densityPoly_top_coeff_pos (hK e) (hlam e) (hw_top e)
    rw [h0, Polynomial.coeff_zero] at hpos
    exact lt_irrefl 0 hpos
  have hne_prod : ∏ r ∈ Finset.univ.erase e, survivalPoly (lam r) (w r) ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr hne_s
  have hdeg_prod : (∏ r ∈ Finset.univ.erase e, survivalPoly (lam r) (w r)).natDegree =
      ∑ r ∈ Finset.univ.erase e, (K r - 1) := by
    rw [Polynomial.natDegree_prod _ _ hne_s]
    refine Finset.sum_congr rfl fun r _ => hdeg_s r
  have hdeg_race : (racePoly K lam w e).natDegree = raceDim K - 1 := by
    rw [racePoly, Polynomial.natDegree_mul hne_d hne_prod, hdeg_d, hdeg_prod,
        Finset.add_sum_erase Finset.univ (fun r : Fin d => K r - 1) (Finset.mem_univ e)]
    unfold raceDim; omega
  have hlc_pos : 0 < (racePoly K lam w e).leadingCoeff := by
    rw [racePoly, Polynomial.leadingCoeff_mul, Polynomial.leadingCoeff_prod]
    refine mul_pos ?_ (Finset.prod_pos fun r _ => ?_)
    · rw [Polynomial.leadingCoeff, hdeg_d]
      exact densityPoly_top_coeff_pos (hK e) (hlam e) (hw_top e)
    · rw [Polynomial.leadingCoeff, hdeg_s r]
      exact survivalPoly_top_coeff_pos (hK r) (hlam r) (hw_top r)
  refine ⟨?_, hdeg_race⟩
  rw [← hdeg_race]
  exact hlc_pos

/-- Compiled Erlang weights `b_{e,n} = a_{e,n} n! / Λ^{n+1}` for `n : Fin (raceDim K)`. -/
noncomputable def raceWeight (K : Fin d → ℕ) (lam : Fin d → ℝ)
    (w : ∀ e : Fin d, Fin (K e) → ℝ) (e : Fin d) (n : Fin (raceDim K)) : ℝ :=
  (racePoly K lam w e).coeff n.val * (n.val.factorial : ℝ) / (raceRate lam) ^ (n.val + 1)

lemma raceWeight_nonneg (K : Fin d → ℕ) (lam : Fin d → ℝ) (hlam : ∀ e, 0 < lam e)
    (w : ∀ e : Fin d, Fin (K e) → ℝ) (hw : ∀ e j, 0 ≤ w e j)
    (e : Fin d) (n : Fin (raceDim K)) :
    0 ≤ raceWeight K lam w e n := by
  unfold raceWeight
  have hΛ : 0 ≤ raceRate lam := Finset.sum_nonneg fun r _ => (hlam r).le
  have hcoeff : 0 ≤ (racePoly K lam w e).coeff n.val :=
    poly_mul_coeff_nonneg
      (densityPoly_coeff_nonneg (hlam e).le (hw e))
      (poly_prod_coeff_nonneg _ _ fun r _ => survivalPoly_coeff_nonneg (hlam r).le (hw r))
      n.val
  exact div_nonneg (mul_nonneg hcoeff (Nat.cast_nonneg _)) (pow_nonneg hΛ _)

/-- Exact Erlang-basis expansion of the cause-specific sub-density:
`k_e(t) = ∑_{n=0}^{L-1} b_{e,n} Erlang(t; n+1, Λ)`. -/
theorem raceSubDensity_eq_sum_erlang (K : Fin d → ℕ) (hK : ∀ e, 1 ≤ K e)
    (lam : Fin d → ℝ) (hΛ : raceRate lam ≠ 0)
    (w : ∀ e : Fin d, Fin (K e) → ℝ) (e : Fin d) (t : ℝ) :
    raceSubDensity K lam w e t =
      ∑ n : Fin (raceDim K), raceWeight K lam w e n * erlangDensity (raceRate lam) n.val t := by
  rw [raceSubDensity_eq_exp_mul_poly]
  have hdeg_lt : (racePoly K lam w e).natDegree < raceDim K := by
    have h1 := racePoly_natDegree_le K hK lam w e
    unfold raceDim at h1 ⊢; omega
  rw [Polynomial.eval_eq_sum_range' hdeg_lt, Finset.mul_sum, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun n _ => ?_
  simp only [raceWeight, erlangDensity]
  have hΛpow : (raceRate lam) ^ (n.val + 1) ≠ 0 := pow_ne_zero _ hΛ
  have hfac : (n.val.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero _)
  field_simp [hΛpow, hfac]

/-- Remaining-mass profile `R_n = ∑_{m ≥ n} ∑_e b_{e,m}` for the compiled sequential Coxian chain. -/
noncomputable def raceRemainingMass (K : Fin d → ℕ) (lam : Fin d → ℝ)
    (w : ∀ e : Fin d, Fin (K e) → ℝ) (n : Fin (raceDim K)) : ℝ :=
  ∑ m : Fin (raceDim K), if n.val ≤ m.val then ∑ e : Fin d, raceWeight K lam w e m else 0

/-- Helper: `e^{-c t} * P(t) → 0` as `t → ∞` for any `c > 0` and polynomial `P`. -/
private lemma tendsto_exp_neg_mul_poly_zero {c : ℝ} (hc : 0 < c) (P : Polynomial ℝ) :
    Filter.Tendsto (fun t : ℝ => Real.exp (-(c * t)) * P.eval t) Filter.atTop (nhds 0) := by
  have hterm : ∀ k : ℕ,
      Filter.Tendsto (fun t : ℝ => Real.exp (-(c * t)) * (P.coeff k * t ^ k))
        Filter.atTop (nhds 0) := by
    intro k
    have hpow : Filter.Tendsto (fun u : ℝ => u ^ k * Real.exp (-u)) Filter.atTop (nhds 0) := by
      simpa [Real.exp_neg, div_eq_mul_inv] using Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero k
    have hcomp : Filter.Tendsto (fun t : ℝ => (c * t) ^ k * Real.exp (-(c * t)))
        Filter.atTop (nhds 0) :=
      hpow.comp (Filter.Tendsto.const_mul_atTop hc Filter.tendsto_id)
    have hscaled : Filter.Tendsto
        (fun t : ℝ => (P.coeff k / c ^ k) * ((c * t) ^ k * Real.exp (-(c * t))))
        Filter.atTop (nhds ((P.coeff k / c ^ k) * 0)) :=
      hcomp.const_mul _
    rw [mul_zero] at hscaled
    refine hscaled.congr fun t => ?_
    rw [mul_pow]
    have hck : c ^ k ≠ 0 := pow_ne_zero k hc.ne'
    field_simp [hck]
  have hsum : Filter.Tendsto
      (fun t : ℝ => ∑ k ∈ Finset.range (P.natDegree + 1),
        Real.exp (-(c * t)) * (P.coeff k * t ^ k))
      Filter.atTop (nhds (∑ _k ∈ Finset.range (P.natDegree + 1), (0 : ℝ))) :=
    tendsto_finsetSum _ fun k _ => hterm k
  rw [Finset.sum_const_zero] at hsum
  refine hsum.congr fun t => ?_
  rw [← Finset.mul_sum, ← Polynomial.eval_eq_sum_range]

/-- Exact mass conservation of the compiled marked-race weights (`∑_e ∑_n b_{e,n} = 1`):
proved by matching the derivative of `∏_e S_e(t)` with the compiled survival function and
taking `t → ∞`. -/
theorem race_mass_conservation [NeZero d] (K : Fin d → ℕ) (hK : ∀ e, 1 ≤ K e)
    (lam : Fin d → ℝ) (hlam : ∀ e, 0 < lam e)
    (w : ∀ e : Fin d, Fin (K e) → ℝ)
    (hw_sum : ∀ e, ∑ j : Fin (K e), w e j = 1) :
    ∑ e : Fin d, ∑ n : Fin (raceDim K), raceWeight K lam w e n = 1 := by
  have hd_pos : 0 < d := Nat.pos_of_ne_zero (NeZero.ne d)
  have hΛ_pos : 0 < raceRate lam := by
    unfold raceRate
    exact Finset.sum_pos (fun e _ => hlam e) ⟨⟨0, hd_pos⟩, Finset.mem_univ _⟩
  let bTot : Fin (raceDim K) → ℝ := fun n => ∑ e : Fin d, raceWeight K lam w e n
  let G : ℝ → ℝ := fun t => ∏ e : Fin d, mixedErlangSurvival (lam e) (w e) t
  let H : ℝ → ℝ := fun t => mixedErlangSurvival (raceRate lam) bTot t
  -- Derivative of `G` equals `-∑_e k_e(t)`
  have hG_deriv : ∀ t : ℝ, HasDerivAt G (-∑ e : Fin d, raceSubDensity K lam w e t) t := by
    intro t
    have hprod := HasDerivAt.finsetProd (u := Finset.univ)
      (f := fun e u => mixedErlangSurvival (lam e) (w e) u)
      (f' := fun e => -mixedErlangDensity (lam e) (w e) t)
      fun e _ => hasDerivAt_mixedErlangSurvival (lam e) (w e) t
    have hG_eq : G = ∏ e : Fin d, fun u => mixedErlangSurvival (lam e) (w e) u := by
      ext u; simp [G]
    rw [hG_eq]
    convert hprod using 1
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun e _ => ?_
    simp [raceSubDensity, mul_comm]
  -- Derivative of `H` equals `-∑_e k_e(t)`
  have hH_deriv : ∀ t : ℝ, HasDerivAt H (-∑ e : Fin d, raceSubDensity K lam w e t) t := by
    intro t
    have hdH := hasDerivAt_mixedErlangSurvival (raceRate lam) bTot t
    convert hdH using 1
    congr 1
    rw [mixedErlangDensity_eq_sum_erlang]
    simp_rw [raceSubDensity_eq_sum_erlang K hK lam hΛ_pos.ne' w]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun n _ => ?_
    simp only [bTot, Finset.sum_mul]
  -- Hence `G - H` is constant on `ℝ`
  have hconst : ∀ t : ℝ, G t - H t = G 0 - H 0 := by
    intro t
    have hdiff : ∀ x : ℝ, HasDerivAt (fun u => G u - H u) 0 x := by
      intro x
      simpa using (hG_deriv x).sub (hH_deriv x)
    exact is_const_of_deriv_eq_zero (fun x => (hdiff x).differentiableAt)
      (fun x => (hdiff x).deriv) t 0
  -- Both `G t → 0` and `H t → 0` as `t → ∞`
  have hG_lim : Filter.Tendsto G Filter.atTop (nhds 0) := by
    have hG_eq : ∀ t : ℝ, G t = Real.exp (-(raceRate lam * t)) *
        (∏ e : Fin d, survivalPoly (lam e) (w e)).eval t := by
      intro t
      simp only [G, Polynomial.eval_prod]
      have h1 : ∏ e : Fin d, mixedErlangSurvival (lam e) (w e) t =
          (∏ e : Fin d, Real.exp (-(lam e * t))) *
          (∏ e : Fin d, (survivalPoly (lam e) (w e)).eval t) := by
        rw [← Finset.prod_mul_distrib]
        refine Finset.prod_congr rfl fun e _ => (eval_survivalPoly _ _ _).symm
      rw [h1, ← Real.exp_sum]
      congr 2
      simp only [raceRate, Finset.sum_mul, ← Finset.sum_neg_distrib]
    exact (tendsto_exp_neg_mul_poly_zero hΛ_pos _).congr fun t => (hG_eq t).symm
  have hH_lim : Filter.Tendsto H Filter.atTop (nhds 0) := by
    exact (tendsto_exp_neg_mul_poly_zero hΛ_pos (survivalPoly (raceRate lam) bTot)).congr
      fun t => eval_survivalPoly _ _ t
  have hGH_lim : Filter.Tendsto (fun t => G t - H t) Filter.atTop (nhds 0) := by
    simpa using hG_lim.sub hH_lim
  have hGH_const_lim : Filter.Tendsto (fun _ : ℝ => G 0 - H 0) Filter.atTop (nhds 0) :=
    hGH_lim.congr hconst
  have hzero : G 0 - H 0 = 0 := tendsto_nhds_unique tendsto_const_nhds hGH_const_lim
  have hG0 : G 0 = 1 := by
    simp only [G]
    refine Finset.prod_eq_one fun e _ => ?_
    haveI : NeZero (K e) := ⟨by have := hK e; omega⟩
    exact mixedErlangSurvival_zero (lam e) (hw_sum e)
  have hH0 : H 0 = ∑ e : Fin d, ∑ n : Fin (raceDim K), raceWeight K lam w e n := by
    simp only [H, mixedErlangSurvival, mul_zero, neg_zero, Real.exp_zero, one_mul]
    let z : Fin (raceDim K) := ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩
    rw [Finset.sum_eq_single z]
    · simp only [z, pow_zero, Nat.factorial_zero, Nat.cast_one, mul_one, div_one]
      rw [mixedErlangTail_zero bTot, Finset.sum_comm]
    · intro j _ hjz
      have hj0 : j.val ≠ 0 := fun h => hjz (Fin.ext h)
      rw [zero_pow hj0, mul_zero, zero_div]
    · intro hz; exact (hz (Finset.mem_univ z)).elim
  linarith

/-- **Proposition 1 (`prop:race`, Mixed-Erlang marked-race compilation)**:
Under `λ_e > 0`, `K_e ≥ 1`, simplex weights `w_e`, and `w_{e, K_e} > 0`, the compiled
`L = 1 + ∑_e (K_e - 1)`-stage sequential Coxian realization with rate `Λ = ∑_e λ_e` and
remaining-mass denominators `R_n` satisfies:
1. `R_0 = 1` and `R_n > 0` for all `n : Fin L` (so all transition rates are rational with
   strictly positive denominators);
2. `T_Cox` is Metzler, and its total column exit rates match `∑_e Λ b_{e,n} / R_n`;
3. `d_eᵀ exp(t • T_Cox) e_0 = k_e(t)` identically for every winning mark `e` and all `t : ℝ`;
4. Every `racePoly e` has exact degree `L - 1` (`a_{e, L-1} > 0`), witnessing minimality `dim ≥ L`. -/
theorem prop_race_compilation [NeZero d] (K : Fin d → ℕ) (hK : ∀ e, 1 ≤ K e)
    (lam : Fin d → ℝ) (hlam : ∀ e, 0 < lam e)
    (w : ∀ e : Fin d, Fin (K e) → ℝ)
    (hw : ∀ e, InSimplex (w e))
    (hw_top : ∀ e, 0 < w e ⟨K e - 1, by have := hK e; omega⟩) :
    let Λ := raceRate lam
    let R := raceRemainingMass K lam w
    let T := sequentialCoxianMatrix Λ R
    R ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩ = 1 ∧
    (∀ n, 0 < R n) ∧
    IsMetzler T ∧
    (∀ e n, 0 ≤ Λ * (raceWeight K lam w e n / R n)) ∧
    (∀ n, -∑ k : Fin (raceDim K), T k n =
      ∑ e : Fin d, Λ * (raceWeight K lam w e n / R n)) ∧
    (∀ e t,
      ∑ n : Fin (raceDim K), (Λ * (raceWeight K lam w e n / R n)) *
          NormedSpace.exp (t • T) n ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩ =
        raceSubDensity K lam w e t) ∧
    (∀ e, (racePoly K lam w e).natDegree = raceDim K - 1) := by
  intro Λ R T
  have hd_pos : 0 < d := Nat.pos_of_ne_zero (NeZero.ne d)
  have hΛ_pos : 0 < Λ :=
    Finset.sum_pos (fun e _ => hlam e) ⟨⟨0, hd_pos⟩, Finset.mem_univ _⟩
  have hmass := race_mass_conservation K hK lam hlam w (fun e => (hw e).2)
  have hR0 : R ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩ = 1 := by
    simp only [R, raceRemainingMass, Nat.zero_le, ↓reduceIte]
    rw [Finset.sum_comm]
    exact hmass
  have hR_pos : ∀ n : Fin (raceDim K), 0 < R n := by
    intro n
    let top : Fin (raceDim K) := ⟨raceDim K - 1, by unfold raceDim; omega⟩
    let e0 : Fin d := ⟨0, hd_pos⟩
    have htop_pos : 0 < raceWeight K lam w e0 top := by
      unfold raceWeight
      have hc := (racePoly_top_coeff_pos K hK lam hlam w hw_top e0).1
      exact div_pos (mul_pos hc (Nat.cast_pos.mpr (Nat.factorial_pos _))) (pow_pos hΛ_pos _)
    have hsum_top_pos : 0 < ∑ e : Fin d, raceWeight K lam w e top := by
      exact lt_of_lt_of_le htop_pos
        (Finset.single_le_sum (fun e _ => raceWeight_nonneg K lam hlam w (fun r => (hw r).1) e top)
          (Finset.mem_univ e0))
    have hle : n.val ≤ top.val := by have := n.isLt; simp only [top]; omega
    have hsingle : (if n.val ≤ top.val then ∑ e : Fin d, raceWeight K lam w e top else 0) ≤ R n := by
      refine Finset.single_le_sum
        (f := fun m : Fin (raceDim K) => if n.val ≤ m.val then ∑ e : Fin d, raceWeight K lam w e m else 0)
        (fun m _ => ?_) (Finset.mem_univ top)
      dsimp only
      split_ifs
      · exact Finset.sum_nonneg fun e _ => raceWeight_nonneg K lam hlam w (fun r => (hw r).1) e m
      · exact le_rfl
    rw [if_pos hle] at hsingle
    exact lt_of_lt_of_le hsum_top_pos hsingle
  have hR_ne : ∀ n, R n ≠ 0 := fun n => (hR_pos n).ne'
  have hMetz : IsMetzler T := sequentialCoxianMatrix_isMetzler hΛ_pos.le hR_pos
  have hexit_bal : ∀ n : Fin (raceDim K),
      -∑ k : Fin (raceDim K), T k n =
      ∑ e : Fin d, Λ * (raceWeight K lam w e n / R n) := by
    intro n
    -- Column `n` of `T` has `-Λ` at `k = n`, `Λ * (R (n+1) / R n)` at `k = n+1` (if `< L`), else `0`
    have hRdiff : R n - (if h : n.val + 1 < raceDim K then R ⟨n.val + 1, h⟩ else 0) =
        ∑ e : Fin d, raceWeight K lam w e n := by
      simpa [R, raceRemainingMass, mixedErlangTail] using
        mixedErlangTail_succ_sub (fun m : Fin (raceDim K) => ∑ e : Fin d, raceWeight K lam w e m) n
    by_cases hnext : n.val + 1 < raceDim K
    · let n1 : Fin (raceDim K) := ⟨n.val + 1, hnext⟩
      have hne : n1 ≠ n := fun h => by have := congrArg Fin.val h; simp [n1] at this
      have hsum_T : ∑ k : Fin (raceDim K), T k n = -Λ + Λ * (R n1 / R n) := by
        rw [← Finset.add_sum_erase Finset.univ (fun k : Fin (raceDim K) => T k n) (Finset.mem_univ n)]
        have hdiag : T n n = -Λ := by simp [T, sequentialCoxianMatrix]
        rw [hdiag]
        congr 1
        rw [Finset.sum_eq_single n1]
        · simp [T, sequentialCoxianMatrix, hne, n1]
        · intro k hk hkn1
          have hkn : k ≠ n := Finset.ne_of_mem_erase hk
          have hkval : k.val ≠ n.val + 1 := fun heq => hkn1 (Fin.ext heq)
          simp [T, sequentialCoxianMatrix, hkn, hkval]
        · intro hmem
          exact (hmem (Finset.mem_erase.mpr ⟨hne, Finset.mem_univ n1⟩)).elim
      rw [hsum_T]
      simp only [hnext, ↓reduceDIte] at hRdiff
      rw [← Finset.mul_sum, ← Finset.sum_div, ← hRdiff]
      have hRn := hR_ne n
      field_simp [hRn]
      ring
    · have hsum_T : ∑ k : Fin (raceDim K), T k n = -Λ := by
        rw [Finset.sum_eq_single n]
        · simp [T, sequentialCoxianMatrix]
        · intro k _ hkn
          have hkval : k.val ≠ n.val + 1 := by omega
          simp [T, sequentialCoxianMatrix, hkn, hkval]
        · intro hn; exact (hn (Finset.mem_univ n)).elim
      rw [hsum_T]
      simp only [hnext, ↓reduceDIte, sub_zero] at hRdiff
      rw [← Finset.mul_sum, ← Finset.sum_div, ← hRdiff]
      have hRn := hR_ne n
      field_simp [hRn]
  have hexit_nn : ∀ e n, 0 ≤ Λ * (raceWeight K lam w e n / R n) := fun e n =>
    mul_nonneg hΛ_pos.le
      (div_nonneg (raceWeight_nonneg K lam hlam w (fun r => (hw r).1) e n) (hR_pos n).le)
  refine ⟨hR0, hR_pos, hMetz, hexit_nn, hexit_bal, ?_, fun e =>
    (racePoly_top_coeff_pos K hK lam hlam w hw_top e).2⟩
  intro e t
  rw [sequentialCoxian_exit_density Λ t hR_ne hR0]
  exact (raceSubDensity_eq_sum_erlang K hK lam hΛ_pos.ne' w e t).symm

/-- Linear differentiation operator `D : ℝ[X] →ₗ[ℝ] ℝ[X]` sending `P ↦ P.derivative`. -/
private noncomputable def polyDerivLin : Module.End ℝ ℝ[X] where
  toFun := Polynomial.derivative
  map_add' _ _ := Polynomial.derivative_add
  map_smul' c p := by simp

private lemma polyDerivLin_pow_eval_exp (Λ : ℝ) :
    ∀ (k : ℕ) (Q : ℝ[X]) (t : ℝ),
      deriv^[k] (fun s : ℝ => Real.exp (-Λ * s) * Q.eval s) t =
        Real.exp (-Λ * t) * (((polyDerivLin - Λ • (1 : Module.End ℝ ℝ[X])) ^ k) Q).eval t
  | 0, Q, t => by simp
  | k + 1, Q, t => by
    rw [Function.iterate_succ_apply']
    have hfun : deriv^[k] (fun s : ℝ => Real.exp (-Λ * s) * Q.eval s) =
        fun s => Real.exp (-Λ * s) *
          (((polyDerivLin - Λ • (1 : Module.End ℝ ℝ[X])) ^ k) Q).eval s := by
      ext s; exact polyDerivLin_pow_eval_exp Λ k Q s
    rw [hfun]
    let R : ℝ[X] := ((polyDerivLin - Λ • (1 : Module.End ℝ ℝ[X])) ^ k) Q
    have hexp : HasDerivAt (fun s : ℝ => Real.exp (-Λ * s)) (Real.exp (-Λ * t) * (-Λ)) t := by
      have h1 : HasDerivAt (fun s : ℝ => -Λ * s) (-Λ) t := by
        simpa using (hasDerivAt_id t).const_mul (-Λ)
      exact (Real.hasDerivAt_exp (-Λ * t)).comp t h1
    have hR : HasDerivAt (fun s : ℝ => R.eval s) (R.derivative.eval t) t := R.hasDerivAt t
    have hmul : HasDerivAt (fun s : ℝ => Real.exp (-Λ * s) * R.eval s)
        (Real.exp (-Λ * t) * (-Λ) * R.eval t + Real.exp (-Λ * t) * R.derivative.eval t) t :=
      hexp.mul hR
    rw [hmul.deriv]
    rw [pow_succ', Module.End.mul_apply]
    change Real.exp (-Λ * t) * -Λ * R.eval t + Real.exp (-Λ * t) * R.derivative.eval t =
      Real.exp (-Λ * t) * (R.derivative - Λ • R).eval t
    simp only [Polynomial.eval_sub, Polynomial.eval_smul, smul_eq_mul]
    ring

private lemma polyDerivLin_pow_natDegree_le :
    ∀ (k : ℕ) (P : ℝ[X]), ((polyDerivLin ^ k) P).natDegree ≤ P.natDegree - k
  | 0, P => by simp
  | k + 1, P => by
    rw [pow_succ', Module.End.mul_apply]
    have h1 := Polynomial.natDegree_derivative_le ((polyDerivLin ^ k) P)
    have h2 := polyDerivLin_pow_natDegree_le k P
    change (((polyDerivLin ^ k) P).derivative).natDegree ≤ P.natDegree - (k + 1)
    omega

private lemma polyDerivLin_pow_coeff_top :
    ∀ (r : ℕ) (P : ℝ[X]), r ≤ P.natDegree →
      ((polyDerivLin ^ r) P).coeff (P.natDegree - r) =
        ((P.natDegree.descFactorial r : ℕ) : ℝ) * P.leadingCoeff
  | 0, P, _ => by
    simp only [pow_zero, Module.End.one_apply, Nat.sub_zero, Nat.descFactorial_zero, Nat.cast_one,
      one_mul]
    rfl
  | r + 1, P, hr => by
    rw [pow_succ', Module.End.mul_apply]
    change (((polyDerivLin ^ r) P).derivative).coeff (P.natDegree - (r + 1)) = _
    rw [Polynomial.coeff_derivative]
    have hsub : P.natDegree - (r + 1) + 1 = P.natDegree - r := by omega
    rw [hsub, polyDerivLin_pow_coeff_top r P (by omega)]
    rw [Nat.descFactorial_succ, Nat.cast_mul]
    have hcast : ((P.natDegree - (r + 1) : ℕ) : ℝ) + 1 = ((P.natDegree - r : ℕ) : ℝ) := by
      exact_mod_cast hsub
    rw [hcast]
    ring

private lemma polyDerivLin_pow_eq_zero_of_lt :
    ∀ (k : ℕ) (P : ℝ[X]), P.natDegree < k → (polyDerivLin ^ k) P = 0
  | 0, _, h => by omega
  | k + 1, P, h => by
    rw [pow_succ', Module.End.mul_apply]
    change ((polyDerivLin ^ k) P).derivative = 0
    by_cases h0 : (polyDerivLin ^ k) P = 0
    · rw [h0, Polynomial.derivative_zero]
    · have hle := polyDerivLin_pow_natDegree_le k P
      have hdeg0 : ((polyDerivLin ^ k) P).natDegree = 0 := by omega
      rw [Polynomial.eq_C_of_natDegree_eq_zero hdeg0, Polynomial.derivative_C]

private lemma aeval_polyDerivLin_nonzero_of_deg_lt {p P : ℝ[X]}
    (hp : p ≠ 0) (hP : P ≠ 0) (hdeg : p.natDegree ≤ P.natDegree) :
    (Polynomial.aeval polyDerivLin p) P ≠ 0 := by
  let r := p.natTrailingDegree
  have hr_ne : p.coeff r ≠ 0 := Polynomial.coeff_natTrailingDegree_ne_zero.mpr hp
  have hr_le_p : r ≤ p.natDegree := Polynomial.natTrailingDegree_le_natDegree p
  have hr_le_P : r ≤ P.natDegree := le_trans hr_le_p hdeg
  intro hzero
  have hcoeff : ((Polynomial.aeval polyDerivLin p) P).coeff (P.natDegree - r) = 0 := by
    rw [hzero, Polynomial.coeff_zero]
  rw [Polynomial.aeval_eq_sum_range, LinearMap.sum_apply] at hcoeff
  simp only [LinearMap.smul_apply, Polynomial.finsetSum_coeff, Polynomial.coeff_smul,
    smul_eq_mul] at hcoeff
  have hsingle : ∑ i ∈ Finset.range (p.natDegree + 1),
      p.coeff i * ((polyDerivLin ^ i) P).coeff (P.natDegree - r) =
      p.coeff r * ((polyDerivLin ^ r) P).coeff (P.natDegree - r) := by
    refine Finset.sum_eq_single r ?_ ?_
    · intro i _ hir
      by_cases hilt : i < r
      · rw [Polynomial.coeff_eq_zero_of_lt_natTrailingDegree hilt, zero_mul]
      · have higt : r < i := lt_of_le_of_ne (not_lt.mp hilt) (Ne.symm hir)
        by_cases hiP : i ≤ P.natDegree
        · have hdeg_lt : ((polyDerivLin ^ i) P).natDegree < P.natDegree - r := by
            have hle := polyDerivLin_pow_natDegree_le i P
            omega
          rw [Polynomial.coeff_eq_zero_of_natDegree_lt hdeg_lt, mul_zero]
        · rw [polyDerivLin_pow_eq_zero_of_lt i P (not_le.mp hiP), Polynomial.coeff_zero, mul_zero]
    · intro hnot
      exact (hnot (Finset.mem_range.mpr (Nat.lt_succ_of_le hr_le_p))).elim
  rw [hsingle, polyDerivLin_pow_coeff_top r P hr_le_P] at hcoeff
  have hdesc_pos : 0 < P.natDegree.descFactorial r :=
    Nat.descFactorial_pos.mpr hr_le_P
  have hlc_ne : P.leadingCoeff ≠ 0 := Polynomial.leadingCoeff_ne_zero.mpr hP
  exact mul_ne_zero hr_ne (mul_ne_zero (Nat.cast_ne_zero.mpr hdesc_pos.ne') hlc_ne) hcoeff

set_option backward.isDefEq.respectTransparency false in
private lemma matrix_exp_iterDeriv {ι : Type*} [Fintype ι] [DecidableEq ι]
    (T' : Matrix ι ι ℝ) (b' d' : ι → ℝ) :
    ∀ (k : ℕ) (t : ℝ),
      deriv^[k] (fun s : ℝ => dotProduct d' ((NormedSpace.exp (s • T')).mulVec b')) t =
        dotProduct d' (((T' ^ k) * NormedSpace.exp (t • T')).mulVec b')
  | 0, t => by simp
  | k + 1, t => by
    open scoped Matrix.Norms.Operator in
    rw [Function.iterate_succ_apply']
    have hfun : deriv^[k] (fun s : ℝ => dotProduct d' ((NormedSpace.exp (s • T')).mulVec b')) =
        fun s => dotProduct d' (((T' ^ k) * NormedSpace.exp (s • T')).mulVec b') := by
      ext s; exact matrix_exp_iterDeriv T' b' d' k s
    rw [hfun]
    have hdexp : HasDerivAt (fun s : ℝ => NormedSpace.exp (s • T'))
        (T' * NormedSpace.exp (t • T')) t := by
      have h1 := hasDerivAt_exp_smul_const (𝕂 := ℝ) T' t
      have hcomm : Commute (NormedSpace.exp (t • T')) T' :=
        ((Commute.refl T').smul_left t).exp_left
      rwa [hcomm.eq] at h1
    let L : Matrix ι ι ℝ →L[ℝ] ℝ :=
      LinearMap.toContinuousLinearMap
        { toFun := fun M => dotProduct d' (((T' ^ k) * M).mulVec b')
          map_add' := fun M₁ M₂ => by
            simp only [Matrix.mul_add, Matrix.add_mulVec, dotProduct_add]
          map_smul' := fun c M => by
            simp only [Matrix.mul_smul, Matrix.smul_mulVec, dotProduct_smul, RingHom.id_apply] }
    have hcomp : HasDerivAt (fun s : ℝ => dotProduct d' (((T' ^ k) * NormedSpace.exp (s • T')).mulVec b'))
        (dotProduct d' (((T' ^ k) * (T' * NormedSpace.exp (t • T'))).mulVec b')) t :=
      L.hasFDerivAt.comp_hasDerivAt t hdexp
    rw [hcomp.deriv, ← Matrix.mul_assoc, ← pow_succ]

/-- **Proposition 1 (`prop:race`, Part 2 — Strict minimality `dim ≥ L`)**:
Under `λ_e > 0`, `K_e ≥ 1`, and `w_{e, K_e} > 0`, ANY finite-dimensional time-invariant real
linear realization `(ι, T', b', d')` reproducing `k_e(t) = d'ᵀ exp(t T') b'` for all `t : ℝ`
must have dimension `Fintype.card ι ≥ L = 1 + ∑_e (K_e - 1)` (proved unconditionally via
Cayley–Hamilton differential-operator annihilation of `e^{-Λ t} P_e(t)`). -/
theorem race_realization_dim_ge [NeZero d] (K : Fin d → ℕ) (hK : ∀ e, 1 ≤ K e)
    (lam : Fin d → ℝ) (hlam : ∀ e, 0 < lam e)
    (w : ∀ e : Fin d, Fin (K e) → ℝ)
    (hw_top : ∀ e, 0 < w e ⟨K e - 1, by have := hK e; omega⟩)
    (e : Fin d)
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (T' : Matrix ι ι ℝ) (b' d' : ι → ℝ)
    (hrep : ∀ t : ℝ, dotProduct d' ((NormedSpace.exp (t • T')).mulVec b') =
      raceSubDensity K lam w e t) :
    raceDim K ≤ Fintype.card ι := by
  let Λ := raceRate lam
  let P_e := racePoly K lam w e
  have hP_top := racePoly_top_coeff_pos K hK lam hlam w hw_top e
  have hP_deg : P_e.natDegree = raceDim K - 1 := hP_top.2
  have hP_ne : P_e ≠ 0 := by
    intro h0
    have hc := hP_top.1
    simp only [P_e] at h0
    rw [h0, Polynomial.coeff_zero] at hc
    exact lt_irrefl 0 hc
  let p := T'.charpoly
  have hp_deg : p.natDegree = Fintype.card ι := Matrix.charpoly_natDegree_eq_dim T'
  have hp_monic : p.Monic := T'.charpoly_monic
  -- By Cayley–Hamilton, `p(d/dt)(d'ᵀ exp(t T') b') = 0` for all `t : ℝ`
  have hann_t : ∀ t : ℝ,
      ((Polynomial.aeval (polyDerivLin - Λ • (1 : Module.End ℝ ℝ[X])) p) P_e).eval t = 0 := by
    intro t
    have hsub_eq : (fun s : ℝ => dotProduct d' ((NormedSpace.exp (s • T')).mulVec b')) =
        fun s => Real.exp (-Λ * s) * P_e.eval s := by
      ext s
      rw [hrep s, raceSubDensity_eq_exp_mul_poly]
      simp [Λ, P_e, neg_mul]
    have hsum_zero : ∑ k ∈ Finset.range (p.natDegree + 1),
        p.coeff k * deriv^[k] (fun s : ℝ => Real.exp (-Λ * s) * P_e.eval s) t = 0 := by
      have hrewrite : ∀ k, deriv^[k] (fun s : ℝ => Real.exp (-Λ * s) * P_e.eval s) t =
          dotProduct d' (((T' ^ k) * NormedSpace.exp (t • T')).mulVec b') := by
        intro k
        rw [← hsub_eq, matrix_exp_iterDeriv]
      simp_rw [hrewrite]
      have hlin : ∑ k ∈ Finset.range (p.natDegree + 1),
            p.coeff k * dotProduct d' (((T' ^ k) * NormedSpace.exp (t • T')).mulVec b') =
          dotProduct d' (((Polynomial.aeval T' p) * NormedSpace.exp (t • T')).mulVec b') := by
        rw [Polynomial.aeval_eq_sum_range, Finset.sum_mul, Matrix.sum_mulVec, dotProduct_sum]
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [Matrix.smul_mul, Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
      rw [hlin, show Polynomial.aeval T' p = 0 from Matrix.aeval_self_charpoly T',
        Matrix.zero_mul, Matrix.zero_mulVec, dotProduct_zero]
    simp_rw [polyDerivLin_pow_eval_exp Λ] at hsum_zero
    have hfactor : Real.exp (-Λ * t) *
        ((Polynomial.aeval (polyDerivLin - Λ • (1 : Module.End ℝ ℝ[X])) p) P_e).eval t = 0 := by
      rw [Polynomial.aeval_eq_sum_range, LinearMap.sum_apply, Polynomial.eval_finsetSum,
        Finset.mul_sum]
      refine Eq.trans ?_ hsum_zero
      refine Finset.sum_congr rfl fun k _ => ?_
      simp only [LinearMap.smul_apply, Polynomial.eval_smul, smul_eq_mul]
      ring
    exact (mul_eq_zero.mp hfactor).resolve_left (Real.exp_pos _).ne'
  -- An `ℝ[X]` polynomial vanishing at every `t : ℝ` is the zero polynomial
  have hann_poly : (Polynomial.aeval (polyDerivLin - Λ • (1 : Module.End ℝ ℝ[X])) p) P_e = 0 := by
    apply Polynomial.funext
    intro t
    rw [hann_t t, Polynomial.eval_zero]
  -- Rewrite via `q := p.comp (X - C Λ)` (monic of degree `Fintype.card ι`)
  let q : ℝ[X] := p.comp (Polynomial.X - Polynomial.C Λ)
  have hcomp_aeval : Polynomial.aeval (polyDerivLin - Λ • (1 : Module.End ℝ ℝ[X])) p =
      Polynomial.aeval polyDerivLin q := by
    rw [Polynomial.aeval_comp]
    congr 1
    simp [map_sub, Polynomial.aeval_X, Polynomial.aeval_C, Algebra.algebraMap_eq_smul_one]
  rw [hcomp_aeval] at hann_poly
  have hq_monic : q.Monic := hp_monic.comp (Polynomial.monic_X_sub_C Λ) (by
    rw [Polynomial.natDegree_X_sub_C]; norm_num)
  have hq_ne : q ≠ 0 := hq_monic.ne_zero
  have hq_deg : q.natDegree = Fintype.card ι := by
    rw [show q = p.comp (Polynomial.X - Polynomial.C Λ) from rfl, Polynomial.natDegree_comp,
      Polynomial.natDegree_X_sub_C, mul_one, hp_deg]
  by_contra hlt
  push Not at hlt
  have hle : q.natDegree ≤ P_e.natDegree := by
    rw [hq_deg, hP_deg]
    unfold raceDim at hlt ⊢
    omega
  exact aeval_polyDerivLin_nonzero_of_deg_lt hq_ne hP_ne hle hann_poly

/-- Helper: polynomial coefficient of a product of analytic-coefficient polynomials is analytic. -/
private lemma analyticAt_poly_mul_coeff {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {x : E} {P Q : E → ℝ[X]}
    (hP : ∀ m, AnalyticAt ℝ (fun z => (P z).coeff m) x)
    (hQ : ∀ m, AnalyticAt ℝ (fun z => (Q z).coeff m) x) :
    ∀ m, AnalyticAt ℝ (fun z => (P z * Q z).coeff m) x := by
  intro m
  have hfun : (fun z => (P z * Q z).coeff m) =
      fun z => ∑ ij ∈ Finset.antidiagonal m, (P z).coeff ij.1 * (Q z).coeff ij.2 := by
    ext z; exact Polynomial.coeff_mul (P z) (Q z) m
  rw [hfun]
  exact Finset.analyticAt_fun_sum _ fun ij _ => (hP ij.1).mul (hQ ij.2)

private lemma analyticAt_poly_finset_prod_coeff {E ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [DecidableEq ι]
    {x : E} (s : Finset ι) (P : ι → E → ℝ[X])
    (hP : ∀ i ∈ s, ∀ m, AnalyticAt ℝ (fun z => (P i z).coeff m) x) :
    ∀ m, AnalyticAt ℝ (fun z => (∏ i ∈ s, P i z).coeff m) x := by
  induction s using Finset.induction_on with
  | empty =>
    intro m
    simp only [Finset.prod_empty]
    exact analyticAt_const
  | @insert a s ha ih =>
    intro m
    have hfun : (fun z => (∏ i ∈ insert a s, P i z).coeff m) =
        fun z => (P a z * ∏ i ∈ s, P i z).coeff m := by
      ext z; rw [Finset.prod_insert ha]
    rw [hfun]
    exact analyticAt_poly_mul_coeff (hP a (Finset.mem_insert_self a s))
      (ih fun i hi => hP i (Finset.mem_insert_of_mem hi)) m

/-- **Proposition 1 (`prop:race`, Part 3 — Real-analyticity in `(λ, w)`)**:
For any real-analytic parameterization `θ ↦ (λ(θ), w(θ))` on a real normed space `E` taking
values at `θ₀` in the positive-rate, positive-top-weight regime (`λ_e(θ₀) > 0`, `w_e(θ₀) ∈ Δ`,
`w_{e, K_e}(θ₀) > 0`), every entry of the compiled sequential Coxian generator
`T_Cox(λ(θ), w(θ))` and every per-mark exit rate `Λ(θ) * b_{e,n}(θ) / R_n(θ)` is
real-analytic (`AnalyticAt ℝ`) at `θ₀`. -/
theorem prop_race_real_analytic [NeZero d] {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (K : Fin d → ℕ) (hK : ∀ e, 1 ≤ K e)
    (lam : E → Fin d → ℝ) (w : E → ∀ e : Fin d, Fin (K e) → ℝ) (θ₀ : E)
    (hlam_an : ∀ e, AnalyticAt ℝ (fun θ => lam θ e) θ₀)
    (hw_an : ∀ e j, AnalyticAt ℝ (fun θ => w θ e j) θ₀)
    (hlam₀ : ∀ e, 0 < lam θ₀ e)
    (hw₀ : ∀ e, InSimplex (w θ₀ e))
    (hw₀_top : ∀ e, 0 < w θ₀ e ⟨K e - 1, by have := hK e; omega⟩) :
    (∀ i j : Fin (raceDim K),
      AnalyticAt ℝ (fun θ : E =>
        sequentialCoxianMatrix (raceRate (lam θ)) (raceRemainingMass K (lam θ) (w θ)) i j) θ₀) ∧
    (∀ (e : Fin d) (n : Fin (raceDim K)),
      AnalyticAt ℝ (fun θ : E =>
        raceRate (lam θ) *
          (raceWeight K (lam θ) (w θ) e n / raceRemainingMass K (lam θ) (w θ) n)) θ₀) := by
  have hcomp := prop_race_compilation K hK (lam θ₀) hlam₀ (w θ₀) hw₀ hw₀_top
  have hd_pos : 0 < d := Nat.pos_of_ne_zero (NeZero.ne d)
  have hΛ₀_pos : 0 < raceRate (lam θ₀) :=
    Finset.sum_pos (fun e _ => hlam₀ e) ⟨⟨0, hd_pos⟩, Finset.mem_univ _⟩
  have hR₀_pos : ∀ n, 0 < raceRemainingMass K (lam θ₀) (w θ₀) n := hcomp.2.1
  have hΛ_an : AnalyticAt ℝ (fun θ : E => raceRate (lam θ)) θ₀ :=
    Finset.analyticAt_fun_sum _ fun e _ => hlam_an e
  have htail_an : ∀ (e : Fin d) (j : Fin (K e)),
      AnalyticAt ℝ (fun θ : E => mixedErlangTail (w θ e) j) θ₀ := fun e j => by
    unfold mixedErlangTail
    refine Finset.analyticAt_fun_sum _ fun k _ => ?_
    split_ifs
    · exact hw_an e k
    · exact analyticAt_const
  have hsurv_an : ∀ (e : Fin d) (m : ℕ),
      AnalyticAt ℝ (fun θ : E => (survivalPoly (lam θ e) (w θ e)).coeff m) θ₀ := by
    intro e m
    have hfun : (fun θ : E => (survivalPoly (lam θ e) (w θ e)).coeff m) =
        fun θ => if hm : m < K e then
          mixedErlangTail (w θ e) ⟨m, hm⟩ * (lam θ e) ^ m / (m.factorial : ℝ) else 0 := by
      ext θ; exact survivalPoly_coeff (lam θ e) (w θ e) m
    rw [hfun]
    split_ifs with hm
    · exact (((htail_an e ⟨m, hm⟩).mul ((hlam_an e).pow m)).div analyticAt_const
        (Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero m)))
    · exact analyticAt_const
  have hdens_an : ∀ (e : Fin d) (m : ℕ),
      AnalyticAt ℝ (fun θ : E => (densityPoly (lam θ e) (w θ e)).coeff m) θ₀ := by
    intro e m
    have hfun : (fun θ : E => (densityPoly (lam θ e) (w θ e)).coeff m) =
        fun θ => if hm : m < K e then
          w θ e ⟨m, hm⟩ * (lam θ e) ^ (m + 1) / (m.factorial : ℝ) else 0 := by
      ext θ; exact densityPoly_coeff (lam θ e) (w θ e) m
    rw [hfun]
    split_ifs with hm
    · exact (((hw_an e ⟨m, hm⟩).mul ((hlam_an e).pow (m + 1))).div analyticAt_const
        (Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero m)))
    · exact analyticAt_const
  have hracePoly_an : ∀ (e : Fin d) (m : ℕ),
      AnalyticAt ℝ (fun θ : E => (racePoly K (lam θ) (w θ) e).coeff m) θ₀ := by
    intro e m
    exact analyticAt_poly_mul_coeff (hdens_an e)
      (analyticAt_poly_finset_prod_coeff (Finset.univ.erase e)
        (fun r θ => survivalPoly (lam θ r) (w θ r)) (fun r _ => hsurv_an r)) m
  have hraceW_an : ∀ (e : Fin d) (n : Fin (raceDim K)),
      AnalyticAt ℝ (fun θ : E => raceWeight K (lam θ) (w θ) e n) θ₀ := fun e n => by
    unfold raceWeight
    exact ((hracePoly_an e n.val).mul analyticAt_const).div (hΛ_an.pow (n.val + 1))
      (pow_ne_zero _ hΛ₀_pos.ne')
  have hraceR_an : ∀ n : Fin (raceDim K),
      AnalyticAt ℝ (fun θ : E => raceRemainingMass K (lam θ) (w θ) n) θ₀ := fun n => by
    unfold raceRemainingMass
    refine Finset.analyticAt_fun_sum _ fun m _ => ?_
    split_ifs
    · exact Finset.analyticAt_fun_sum _ fun e _ => hraceW_an e m
    · exact analyticAt_const
  refine ⟨fun i j => ?_, fun e n => ?_⟩
  · unfold sequentialCoxianMatrix
    split_ifs
    · exact hΛ_an.neg
    · exact hΛ_an.mul ((hraceR_an i).div (hraceR_an j) (hR₀_pos j).ne')
    · exact analyticAt_const
  · exact hΛ_an.mul ((hraceW_an e n).div (hraceR_an n) (hR₀_pos n).ne')

/-- Uniform-cap graph state count (`Proposition 1`): compiling a graph with `V` nodes,
outdegrees `outdeg v`, total edges `E = ∑_v outdeg v`, and uniform stage cap `K ≥ 1`
produces `V + (K - 1) E` latent states (wired directly to `raceDim`). -/
theorem uniform_cap_graph_states {V : Type*} [Fintype V] (K : ℕ) (outdeg : V → ℕ) :
    ∑ v : V, raceDim (fun _ : Fin (outdeg v) => K) =
      Fintype.card V + (K - 1) * ∑ v : V, outdeg v := by
  have hnode : ∀ v : V, raceDim (fun _ : Fin (outdeg v) => K) = 1 + (K - 1) * outdeg v := by
    intro v; simp [raceDim, mul_comm]
  simp_rw [hnode]
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, smul_eq_mul, mul_one,
      ← Finset.mul_sum]

end Proposition1MixedErlangRace

section Proposition2HyperErlangRace

/-- Cause-specific sub-density of `d` competing `M`-branch Hyper-Erlang clocks. -/
noncomputable def hyperRaceSubDensity {d M K : ℕ}
    (alpha : Fin d → Fin M → ℝ)
    (lam : Fin d → Fin M → ℝ)
    (w : Fin d → Fin M → Fin K → ℝ)
    (e : Fin d) (t : ℝ) : ℝ :=
  (∑ m : Fin M, alpha e m * mixedErlangDensity (lam e m) (w e m) t) *
  ∏ r ∈ Finset.univ.erase e, ∑ m : Fin M, alpha r m * mixedErlangSurvival (lam r m) (w r m) t

/-- Joint branch-assignment weight `α_m = ∏_{r=1}^d α_{r, m_r}`. -/
def jointBranchWeight {d M : ℕ} (alpha : Fin d → Fin M → ℝ) (m : Fin d → Fin M) : ℝ :=
  ∏ r : Fin d, alpha r (m r)

lemma jointBranchWeight_nonneg {d M : ℕ} {alpha : Fin d → Fin M → ℝ}
    (hα : ∀ r m, 0 ≤ alpha r m) (m : Fin d → Fin M) :
    0 ≤ jointBranchWeight alpha m :=
  Finset.prod_nonneg fun r _ => hα r (m r)

lemma sum_jointBranchWeight {d M : ℕ} {alpha : Fin d → Fin M → ℝ}
    (hα : ∀ r, ∑ m : Fin M, alpha r m = 1) :
    ∑ m : Fin d → Fin M, jointBranchWeight alpha m = 1 := by
  unfold jointBranchWeight
  rw [← Fintype.prod_sum]
  exact Finset.prod_eq_one fun r _ => hα r

/-- **Proposition 2 (`prop:hyper_race`, Part 1 — Exact multilinear decomposition)**:
Every competing `M`-branch Hyper-Erlang race decomposes as an exact convex combination
of pure mixed-Erlang races over branch assignments `m : Fin d → Fin M`. -/
theorem prop_hyper_race_multilinear {d M K : ℕ}
    (alpha : Fin d → Fin M → ℝ)
    (lam : Fin d → Fin M → ℝ)
    (w : Fin d → Fin M → Fin K → ℝ)
    (e : Fin d) (t : ℝ) :
    hyperRaceSubDensity alpha lam w e t =
      ∑ m : Fin d → Fin M,
        jointBranchWeight alpha m *
        raceSubDensity (fun _ => K) (fun r => lam r (m r)) (fun r => w r (m r)) e t := by
  -- Express `hyperRaceSubDensity` as a product over `Fin d` of branch-indexed sums, then apply `Fintype.prod_sum`.
  let F : Fin d → Fin M → ℝ := fun r mr =>
    alpha r mr * (if r = e then mixedErlangDensity (lam r mr) (w r mr) t
                  else mixedErlangSurvival (lam r mr) (w r mr) t)
  have hlhs : hyperRaceSubDensity alpha lam w e t = ∏ r : Fin d, ∑ mr : Fin M, F r mr := by
    rw [← Finset.mul_prod_erase Finset.univ (fun r => ∑ mr : Fin M, F r mr) (Finset.mem_univ e)]
    simp only [hyperRaceSubDensity, F, ↓reduceIte]
    congr 1
    refine Finset.prod_congr rfl fun r hr => ?_
    have hne : r ≠ e := Finset.ne_of_mem_erase hr
    simp [hne]
  rw [hlhs, Fintype.prod_sum]
  refine Finset.sum_congr rfl fun m _ => ?_
  simp only [F, Finset.prod_mul_distrib, jointBranchWeight, raceSubDensity]
  congr 1
  rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ e)]
  simp only [↓reduceIte]
  congr 1
  refine Finset.prod_congr rfl fun r hr => ?_
  have hne : r ≠ e := Finset.ne_of_mem_erase hr
  simp [hne]

/-- **Proposition 2 (`prop:hyper_race`, Part 2 — Exact positive block-Coxian realization)**:
Under simplex branch weights `α_r ∈ Δ^{M-1}`, assembling the block-diagonal sequential Coxian
matrix `T_hyper = blockDiagonal T_m` over all `M^d` branch assignments gives an exact **positive**
block-Coxian realization:
1. Total dimension `M^d * (1 + d * (K - 1))`;
2. `T_hyper` is Metzler, entry vector `b_hyper` lies in the probability simplex, per-mark exit
   rates `d_hyper e` are nonnegative, and column exit balance `-1ᵀ T_hyper = ∑_e d_hyper eᵀ` holds;
3. `d_hyper eᵀ exp(t • T_hyper) b_hyper = hyperRaceSubDensity e t` identically for all `e, t`. -/
theorem prop_hyper_race_block_coxian {d M K : ℕ} [NeZero d] (hK : 1 ≤ K)
    (alpha : Fin d → Fin M → ℝ) (hα : ∀ r, InSimplex (alpha r))
    (lam : Fin d → Fin M → ℝ) (hlam : ∀ r m, 0 < lam r m)
    (w : Fin d → Fin M → Fin K → ℝ)
    (hw : ∀ r m, InSimplex (w r m))
    (hw_top : ∀ r m, 0 < w r m ⟨K - 1, by omega⟩) :
    let L := raceDim (fun _ : Fin d => K)
    let Λm := fun m : Fin d → Fin M => raceRate (fun r => lam r (m r))
    let Rm := fun m : Fin d → Fin M =>
      raceRemainingMass (fun _ => K) (fun r => lam r (m r)) (fun r => w r (m r))
    let Thyper : Matrix (Fin L × (Fin d → Fin M)) (Fin L × (Fin d → Fin M)) ℝ :=
      Matrix.blockDiagonal (fun m => sequentialCoxianMatrix (Λm m) (Rm m))
    let b_hyper : Fin L × (Fin d → Fin M) → ℝ :=
      fun p => if p.1 = ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩ then jointBranchWeight alpha p.2 else 0
    let d_hyper : Fin d → Fin L × (Fin d → Fin M) → ℝ := fun e p =>
      Λm p.2 * (raceWeight (fun _ => K) (fun r => lam r (p.2 r)) (fun r => w r (p.2 r)) e p.1 /
        Rm p.2 p.1)
    L = 1 + d * (K - 1) ∧
    Fintype.card (Fin L × (Fin d → Fin M)) = M ^ d * (1 + d * (K - 1)) ∧
    IsMetzler Thyper ∧
    InSimplex b_hyper ∧
    (∀ e p, 0 ≤ d_hyper e p) ∧
    (∀ q, -∑ p, Thyper p q = ∑ e : Fin d, d_hyper e q) ∧
    (∀ e t,
      ∑ m : Fin d → Fin M, ∑ n : Fin L,
        d_hyper e (n, m) * (NormedSpace.exp (t • Thyper)).mulVec b_hyper (n, m) =
        hyperRaceSubDensity alpha lam w e t) := by
  intro L Λm Rm Thyper b_hyper d_hyper
  have hL : L = 1 + d * (K - 1) := by
    simp [L, raceDim]
  have hcard : Fintype.card (Fin L × (Fin d → Fin M)) = M ^ d * (1 + d * (K - 1)) := by
    rw [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin,
        Fintype.card_fin, hL, mul_comm]
  have hMetz : IsMetzler Thyper := by
    intro ⟨i, m1⟩ ⟨j, m2⟩ hne
    simp only [Thyper, Matrix.blockDiagonal_apply]
    split_ifs with hm
    · subst hm
      have hij : i ≠ j := fun h => hne (by subst h; rfl)
      have hpr := prop_race_compilation (fun _ : Fin d => K) (fun _ => hK)
        (fun r => lam r (m1 r)) (fun r => hlam r (m1 r))
        (fun r => w r (m1 r)) (fun r => hw r (m1 r)) (fun r => hw_top r (m1 r))
      exact hpr.2.2.1 i j hij
    · exact le_rfl
  have hb_simp : InSimplex b_hyper := by
    refine ⟨fun p => ?_, ?_⟩
    · simp only [b_hyper]
      split_ifs
      · exact jointBranchWeight_nonneg (fun r => (hα r).1) p.2
      · exact le_rfl
    · rw [Fintype.sum_prod_type]
      let z : Fin L := ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩
      rw [Finset.sum_eq_single z]
      · simp only [b_hyper, z, ↓reduceIte]
        exact sum_jointBranchWeight (fun r => (hα r).2)
      · intro k _ hkz
        refine Finset.sum_eq_zero fun m _ => ?_
        simp only [b_hyper]
        rw [if_neg hkz]
      · intro hz; exact (hz (Finset.mem_univ z)).elim
  have hd_nn : ∀ e p, 0 ≤ d_hyper e p := by
    intro e ⟨n, m⟩
    have hpr := prop_race_compilation (fun _ : Fin d => K) (fun _ => hK)
      (fun r => lam r (m r)) (fun r => hlam r (m r))
      (fun r => w r (m r)) (fun r => hw r (m r)) (fun r => hw_top r (m r))
    exact hpr.2.2.2.1 e n
  have hbal : ∀ q, -∑ p, Thyper p q = ∑ e : Fin d, d_hyper e q := by
    intro ⟨n, m⟩
    have hpr := prop_race_compilation (fun _ : Fin d => K) (fun _ => hK)
      (fun r => lam r (m r)) (fun r => hlam r (m r))
      (fun r => w r (m r)) (fun r => hw r (m r)) (fun r => hw_top r (m r))
    rw [Fintype.sum_prod_type_right, Finset.sum_eq_single m]
    · simp only [Thyper, Matrix.blockDiagonal_apply, ↓reduceIte]
      exact hpr.2.2.2.2.1 n
    · intro m' _ hm'
      refine Finset.sum_eq_zero fun k _ => ?_
      simp [Thyper, Matrix.blockDiagonal_apply, hm']
    · intro hm; exact (hm (Finset.mem_univ m)).elim
  refine ⟨hL, hcard, hMetz, hb_simp, hd_nn, hbal, ?_⟩
  intro e t
  rw [prop_hyper_race_multilinear]
  refine Finset.sum_congr rfl fun m _ => ?_
  have hpr := prop_race_compilation (fun _ : Fin d => K) (fun _ => hK)
    (fun r => lam r (m r)) (fun r => hlam r (m r))
    (fun r => w r (m r)) (fun r => hw r (m r)) (fun r => hw_top r (m r))
  have hexp_blk : NormedSpace.exp (t • Thyper) =
      Matrix.blockDiagonal (fun m' => NormedSpace.exp (t • sequentialCoxianMatrix (Λm m') (Rm m'))) := by
    have hsmul : t • Thyper =
        Matrix.blockDiagonal (fun m' => t • sequentialCoxianMatrix (Λm m') (Rm m')) := by
      ext ⟨i, m1⟩ ⟨j, m2⟩
      simp only [Thyper, Matrix.smul_apply, Matrix.blockDiagonal_apply, smul_eq_mul]
      split_ifs <;> ring
    rw [hsmul, Matrix.exp_blockDiagonal]
    congr 1
    ext m' i j
    letI : NormedRing (Matrix (Fin L) (Fin L) ℝ) := Matrix.linftyOpNormedRing
    letI : NormedAlgebra ℝ (Matrix (Fin L) (Fin L) ℝ) := Matrix.linftyOpNormedAlgebra
    let F : (Fin d → Fin M) → Matrix (Fin L) (Fin L) ℝ :=
      fun m'' => t • sequentialCoxianMatrix (Λm m'') (Rm m'')
    have hsum1 : HasSum (fun k : ℕ => (k.factorial : ℝ)⁻¹ • F ^ k) (NormedSpace.exp F) := by
      rw [NormedSpace.exp_eq_tsum ℝ]
      exact (NormedSpace.expSeries_summable' (𝕂 := ℝ) F).hasSum
    have hsum2 : HasSum (fun k : ℕ => (k.factorial : ℝ)⁻¹ • (F m') ^ k) (NormedSpace.exp (F m')) := by
      rw [NormedSpace.exp_eq_tsum ℝ]
      exact (NormedSpace.expSeries_summable' (𝕂 := ℝ) (F m')).hasSum
    have hmap := hsum1.map (Pi.evalRingHom (fun _ => Matrix (Fin L) (Fin L) ℝ) m') (continuous_apply m')
    have heq : NormedSpace.exp F m' = NormedSpace.exp (F m') := hmap.unique hsum2
    exact congrFun (congrFun heq i) j
  have hmv : ∀ n : Fin L,
      (NormedSpace.exp (t • Thyper)).mulVec b_hyper (n, m) =
      jointBranchWeight alpha m *
        NormedSpace.exp (t • sequentialCoxianMatrix (Λm m) (Rm m))
          n ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩ := by
    intro n
    rw [hexp_blk, Matrix.mulVec, dotProduct, Fintype.sum_prod_type]
    let z : Fin L := ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩
    rw [Finset.sum_eq_single z]
    · rw [Finset.sum_eq_single m]
      · simp [b_hyper, z, Matrix.blockDiagonal_apply, mul_comm]
      · intro m' _ hm'
        simp [Matrix.blockDiagonal_apply, Ne.symm hm']
      · intro hm; exact (hm (Finset.mem_univ m)).elim
    · intro k _ hkz
      refine Finset.sum_eq_zero fun m' _ => ?_
      simp only [b_hyper]
      rw [if_neg hkz, mul_zero]
    · intro hz; exact (hz (Finset.mem_univ z)).elim
  simp_rw [hmv]
  calc
    ∑ n : Fin L,
        d_hyper e (n, m) *
          (jointBranchWeight alpha m *
            NormedSpace.exp (t • sequentialCoxianMatrix (Λm m) (Rm m)) n
              ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩)
      = jointBranchWeight alpha m *
        ∑ n : Fin L,
          d_hyper e (n, m) *
            NormedSpace.exp (t • sequentialCoxianMatrix (Λm m) (Rm m)) n
              ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩ := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun n _ => by ring
    _ = jointBranchWeight alpha m *
          raceSubDensity (fun _ => K) (fun r => lam r (m r)) (fun r => w r (m r)) e t := by
          rw [hpr.2.2.2.2.2.1 e t]

/-- Compression ratio identity for uniform `(M, K)`:
`(M * K)^d / (M^d * (1 + d * (K - 1))) = K^d / (1 + d * (K - 1))`. -/
theorem hyper_race_compression_ratio {d M K : ℕ} (hM : 0 < M) :
    (((M * K : ℕ) : ℝ) ^ d) / (((M ^ d * (1 + d * (K - 1)) : ℕ) : ℝ)) =
      ((K : ℝ) ^ d) / ((1 + d * (K - 1) : ℕ) : ℝ) := by
  push_cast
  rw [mul_pow]
  have hMd : (M : ℝ) ^ d ≠ 0 := pow_ne_zero d (Nat.cast_ne_zero.mpr hM.ne')
  field_simp [hMd]

/-- **Proposition 2 (`prop:hyper_race`, Part 3 — Exact attainment of arbitrary burstiness for `M ≥ 2`)**:
For every number of branches `M ≥ 2`, fixed cap `K ≥ 1`, target mean `m > 0`, and arbitrary
target `C > 1`, there exists an `M`-branch Hyper-Erlang mixture (`InSimplex α`, `∀ b, 0 < lam b`,
cap-`K` simplex weights `wTop` with top weight `1 > 0`) attaining **exact** mean `m` and **exact**
squared coefficient of variation `CV² = Var(T) / m² = C²`. -/
theorem prop_hyper_race_arbitrary_burstiness (M K : ℕ) (hM : 2 ≤ M) (hK : 1 ≤ K)
    {m C : ℝ} (hm : 0 < m) (hC : 1 < C) :
    ∃ (α lam : Fin M → ℝ),
      InSimplex α ∧ (∀ b, 0 < lam b) ∧
      let wTop : Fin K → ℝ := fun j => if j.val = K - 1 then 1 else 0
      InSimplex wTop ∧ 0 < wTop ⟨K - 1, by omega⟩ ∧
      let meanMix := ∑ b : Fin M, α b * mixedErlangMean (lam b) wTop
      let secMix := ∑ b : Fin M, α b * mixedErlangSecondMoment (lam b) wTop
      meanMix = m ∧ (secMix - meanMix ^ 2) / meanMix ^ 2 = C ^ 2 := by
  let wTop : Fin K → ℝ := fun j => if j.val = K - 1 then 1 else 0
  have hK_pos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (by omega)
  have hK_ge1 : (1 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
  have hwTop_simp : InSimplex wTop := by
    refine ⟨fun j => by unfold wTop; split_ifs <;> norm_num, ?_⟩
    let top : Fin K := ⟨K - 1, by omega⟩
    rw [Finset.sum_eq_single top]
    · simp [wTop, top]
    · intro j _ hne; have hj : j.val ≠ K - 1 := fun h => hne (Fin.ext h); simp [wTop, hj]
    · intro h; exact (h (Finset.mem_univ top)).elim
  have hwTop_pos : 0 < wTop ⟨K - 1, by omega⟩ := by simp [wTop]
  have hw_mean : ∀ lam : ℝ, mixedErlangMean lam wTop = (K : ℝ) / lam := by
    intro lam
    simp only [mixedErlangMean, wTop]
    let top : Fin K := ⟨K - 1, by omega⟩
    rw [Finset.sum_eq_single top]
    · simp [top, Nat.sub_add_cancel hK]
    · intro j _ hne
      have hj : j.val ≠ K - 1 := fun h => hne (Fin.ext h)
      simp [hj]
    · intro h; exact (h (Finset.mem_univ top)).elim
  have hw_sec : ∀ lam : ℝ, mixedErlangSecondMoment lam wTop = (K : ℝ) * ((K : ℝ) + 1) / lam ^ 2 := by
    intro lam
    simp only [mixedErlangSecondMoment, wTop]
    let top : Fin K := ⟨K - 1, by omega⟩
    rw [Finset.sum_eq_single top]
    · have h1 : K - 1 + 1 = K := Nat.sub_add_cancel hK
      have h2 : K - 1 + 2 = K + 1 := by omega
      simp [top, h1, h2]
    · intro j _ hne
      have hj : j.val ≠ K - 1 := fun h => hne (Fin.ext h)
      simp [hj]
    · intro h; exact (h (Finset.mem_univ top)).elim
  -- Exact closed-form inversion: with `m₀ = m / (2(1 - a))`, `m₁ = m / (2a)`,
  -- `secMix / m² = ((K + 1) / (4 K)) * (1 / (a (1 - a)))`, so `a (1 - a) = (K + 1) / (4 K (C² + 1))`
  -- gives exact `CV² = C²`! Since `C > 1`, `r := (K + 1) / (K * (C² + 1)) < 2 / 2 = 1`!
  have hC2_gt1 : 1 < C ^ 2 := by nlinarith
  have hC2p1_pos : 0 < C ^ 2 + 1 := by linarith
  let r : ℝ := ((K : ℝ) + 1) / ((K : ℝ) * (C ^ 2 + 1))
  have hr_pos : 0 < r := by positivity
  have hr_lt1 : r < 1 := by
    unfold r
    rw [div_lt_one (by positivity)]
    nlinarith
  let a : ℝ := (1 - Real.sqrt (1 - r)) / 2
  have h1mr_pos : 0 < 1 - r := by linarith
  have hsqrt_pos : 0 < Real.sqrt (1 - r) := Real.sqrt_pos.mpr h1mr_pos
  have hsqrt_lt1 : Real.sqrt (1 - r) < 1 := by
    rw [Real.sqrt_lt' (by norm_num)]; linarith
  have ha_pos : 0 < a := by simp only [a]; linarith
  have ha_lt1 : a < 1 := by simp only [a]; linarith
  have h1ma_pos : 0 < 1 - a := by linarith
  have ha_prod : 4 * a * (1 - a) = r := by
    have hsq : Real.sqrt (1 - r) ^ 2 = 1 - r := Real.sq_sqrt h1mr_pos.le
    simp only [a]
    nlinarith
  let m₀ : ℝ := m / (2 * (1 - a))
  let m₁ : ℝ := m / (2 * a)
  let lam₀ : ℝ := (K : ℝ) / m₀
  let lam₁ : ℝ := (K : ℝ) / m₁
  have hm₀_pos : 0 < m₀ := by positivity
  have hm₁_pos : 0 < m₁ := by positivity
  have hlam₀_pos : 0 < lam₀ := div_pos hK_pos hm₀_pos
  have hlam₁_pos : 0 < lam₁ := div_pos hK_pos hm₁_pos
  let b0 : Fin M := ⟨0, by omega⟩
  let b1 : Fin M := ⟨1, by omega⟩
  have hb01 : b0 ≠ b1 := fun h => by have := congrArg Fin.val h; simp [b0, b1] at this
  let α : Fin M → ℝ := fun b => if b = b0 then 1 - a else if b = b1 then a else 0
  let lam : Fin M → ℝ := fun b => if b = b0 then lam₀ else if b = b1 then lam₁ else 1
  have hα_simp : InSimplex α := by
    refine ⟨fun b => by simp only [α]; split_ifs <;> linarith, ?_⟩
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ b0)]
    have hb1_mem : b1 ∈ Finset.univ.erase b0 := Finset.mem_erase.mpr ⟨hb01.symm, Finset.mem_univ b1⟩
    rw [← Finset.add_sum_erase _ _ hb1_mem]
    have hrest : ∑ b ∈ (Finset.univ.erase b0).erase b1, α b = 0 := by
      refine Finset.sum_eq_zero fun b hb => ?_
      have hnb1 : b ≠ b1 := Finset.ne_of_mem_erase hb
      have hnb0 : b ≠ b0 := Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hb)
      simp [α, hnb0, hnb1]
    rw [hrest]
    simp [α, hb01.symm]
  have hlam_pos : ∀ b, 0 < lam b := fun b => by
    simp only [lam]; split_ifs <;> first | exact hlam₀_pos | exact hlam₁_pos | norm_num
  have hsum2 : ∀ g : Fin M → ℝ,
      ∑ b : Fin M, α b * g b = (1 - a) * g b0 + a * g b1 := by
    intro g
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ b0)]
    have hb1_mem : b1 ∈ Finset.univ.erase b0 := Finset.mem_erase.mpr ⟨hb01.symm, Finset.mem_univ b1⟩
    rw [← Finset.add_sum_erase _ _ hb1_mem]
    have hrest : ∑ b ∈ (Finset.univ.erase b0).erase b1, α b * g b = 0 := by
      refine Finset.sum_eq_zero fun b hb => ?_
      have hnb1 : b ≠ b1 := Finset.ne_of_mem_erase hb
      have hnb0 : b ≠ b0 := Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hb)
      simp [α, hnb0, hnb1]
    rw [hrest, add_zero]
    simp [α, hb01.symm]
  have hmean_eq : ∑ b : Fin M, α b * mixedErlangMean (lam b) wTop = m := by
    rw [hsum2]
    simp only [lam, ↓reduceIte, hb01.symm, hw_mean]
    have h1 : (K : ℝ) / lam₀ = m₀ := by simp only [lam₀]; field_simp [hK_pos.ne', hm₀_pos.ne']
    have h2 : (K : ℝ) / lam₁ = m₁ := by simp only [lam₁]; field_simp [hK_pos.ne', hm₁_pos.ne']
    rw [h1, h2]
    simp only [m₀, m₁]
    field_simp [ha_pos.ne', h1ma_pos.ne']
    ring
  refine ⟨α, lam, hα_simp, hlam_pos, hwTop_simp, hwTop_pos, hmean_eq, ?_⟩
  rw [hmean_eq, hsum2]
  simp only [lam, ↓reduceIte, hb01.symm]
  change (((1 - a) * mixedErlangSecondMoment lam₀ wTop + a * mixedErlangSecondMoment lam₁ wTop) -
    m ^ 2) / m ^ 2 = C ^ 2
  rw [hw_sec, hw_sec]
  have hsec_eq : (1 - a) * ((K : ℝ) * ((K : ℝ) + 1) / lam₀ ^ 2) +
      a * ((K : ℝ) * ((K : ℝ) + 1) / lam₁ ^ 2) = (C ^ 2 + 1) * m ^ 2 := by
    have hratio : ((K : ℝ) + 1) / ((K : ℝ) * (4 * a * (1 - a))) = C ^ 2 + 1 := by
      rw [ha_prod]
      simp only [r]
      field_simp [hK_pos.ne', hC2p1_pos.ne']
    have hlhs : (1 - a) * ((K : ℝ) * ((K : ℝ) + 1) / lam₀ ^ 2) +
        a * ((K : ℝ) * ((K : ℝ) + 1) / lam₁ ^ 2) =
        ((K : ℝ) + 1) / ((K : ℝ) * (4 * a * (1 - a))) * m ^ 2 := by
      simp only [lam₀, lam₁, m₀, m₁]
      field_simp [hK_pos.ne', ha_pos.ne', h1ma_pos.ne', hm.ne']
      ring
    rw [hlhs, hratio]
  rw [hsec_eq]
  field_simp [hm.ne']
  ring

end Proposition2HyperErlangRace

end DRN
