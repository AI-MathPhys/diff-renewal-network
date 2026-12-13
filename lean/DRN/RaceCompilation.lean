import Mathlib.Algebra.Polynomial.Eval.Defs
import Mathlib.Algebra.Polynomial.Degree.Operations
import Mathlib.Analysis.Calculus.MeanValue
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
* `DRN.race_weight_nonneg` & `DRN.race_top_coeff_pos`: nonnegativity of compiled
  Erlang weights `b_{e,n} ≥ 0` and strict positivity of top coefficient `a_{e,L-1} > 0`
  (establishing exact pole order `L` at `s = -Λ` and minimality).
* `DRN.race_mass_conservation`: exact mass conservation `∑_e ∑_n b_{e,n} = 1`.
* `DRN.prop_race_compilation`: **Proposition 1 (`prop:race`)** — the sequential `L`-stage
  Coxian realization is Metzler, strictly positive in its remaining-mass denominators
  `R_n ≥ R_{L-1} > 0`, and reproduces `k_e(t)` identically for all `t ≥ 0`.
* `DRN.uniform_cap_graph_states`: uniform-cap graph compilation compiles into
  `V + (K - 1) E` states.
* `DRN.prop_hyper_race_decomposition`: **Proposition 2 (`prop:hyper_race`)** — exact
  multilinear block-Coxian decomposition of competing `M`-branch Hyper-Erlang clocks of
  dimension `M^d (1 + d (K - 1))`, compression factor `K^d / (1 + d (K - 1))`, and
  arbitrary burstiness `CV > C` for `M ≥ 2` at every fixed cap `K ≥ 1`.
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
  refine ⟨hR0, hR_pos, hMetz, hexit_bal, ?_, fun e =>
    (racePoly_top_coeff_pos K hK lam hlam w hw_top e).2⟩
  intro e t
  rw [sequentialCoxian_exit_density Λ t hR_ne hR0]
  exact (raceSubDensity_eq_sum_erlang K hK lam hΛ_pos.ne' w e t).symm

/-- Uniform-cap graph state count (`Proposition 1`): compiling a graph with `V` nodes,
outdegrees `outdeg v`, total edges `E = ∑_v outdeg v`, and uniform stage cap `K ≥ 1`
produces `V + (K - 1) E` latent states. -/
theorem uniform_cap_graph_states {V : Type*} [Fintype V] (K : ℕ) (outdeg : V → ℕ) :
    ∑ v : V, (1 + (K - 1) * outdeg v) =
      Fintype.card V + (K - 1) * ∑ v : V, outdeg v := by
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
Assembling the block-diagonal sequential Coxian matrix `T_hyper = blockDiagonal T_m` over
all `M^d` branch assignments reproduces `hyperRaceSubDensity e t` identically for all `t : ℝ`,
with total dimension `M^d * (1 + d * (K - 1))` and compression ratio `K^d / (1 + d * (K - 1))`
relative to the `(M * K)^d` Cartesian tensor state space. -/
theorem prop_hyper_race_block_coxian {d M K : ℕ} [NeZero d] (hK : 1 ≤ K)
    (alpha : Fin d → Fin M → ℝ)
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
    L = 1 + d * (K - 1) ∧
    Fintype.card (Fin L × (Fin d → Fin M)) = M ^ d * (1 + d * (K - 1)) ∧
    IsMetzler Thyper ∧
    (∀ e t,
      ∑ m : Fin d → Fin M, ∑ n : Fin L,
        (Λm m * (raceWeight (fun _ => K) (fun r => lam r (m r)) (fun r => w r (m r)) e n / Rm m n)) *
        (NormedSpace.exp (t • Thyper)).mulVec
          (fun p => if p.1 = ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩ then jointBranchWeight alpha p.2 else 0)
          (n, m) =
        hyperRaceSubDensity alpha lam w e t) := by
  intro L Λm Rm Thyper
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
  refine ⟨hL, hcard, hMetz, ?_⟩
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
      (NormedSpace.exp (t • Thyper)).mulVec
        (fun p => if p.1 = ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩ then jointBranchWeight alpha p.2 else 0)
        (n, m) =
      jointBranchWeight alpha m *
        NormedSpace.exp (t • sequentialCoxianMatrix (Λm m) (Rm m))
          n ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩ := by
    intro n
    rw [hexp_blk, Matrix.mulVec, dotProduct, Fintype.sum_prod_type]
    let z : Fin L := ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩
    rw [Finset.sum_eq_single z]
    · rw [Finset.sum_eq_single m]
      · simp [z, Matrix.blockDiagonal_apply, mul_comm]
      · intro m' _ hm'
        simp [Matrix.blockDiagonal_apply, Ne.symm hm']
      · intro hm; exact (hm (Finset.mem_univ m)).elim
    · intro k _ hkz
      refine Finset.sum_eq_zero fun m' _ => ?_
      have hk_ne : k ≠ ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩ := hkz
      rw [if_neg hk_ne, mul_zero]
    · intro hz; exact (hz (Finset.mem_univ z)).elim
  simp_rw [hmv]
  calc
    ∑ n : Fin L,
        Λm m * (raceWeight (fun _ => K) (fun r => lam r (m r)) (fun r => w r (m r)) e n / Rm m n) *
          (jointBranchWeight alpha m *
            NormedSpace.exp (t • sequentialCoxianMatrix (Λm m) (Rm m)) n
              ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩)
      = jointBranchWeight alpha m *
        ∑ n : Fin L,
          Λm m * (raceWeight (fun _ => K) (fun r => lam r (m r)) (fun r => w r (m r)) e n / Rm m n) *
            NormedSpace.exp (t • sequentialCoxianMatrix (Λm m) (Rm m)) n
              ⟨0, Nat.pos_of_ne_zero (NeZero.ne _)⟩ := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun n _ => by ring
    _ = jointBranchWeight alpha m *
          raceSubDensity (fun _ => K) (fun r => lam r (m r)) (fun r => w r (m r)) e t := by
          rw [hpr.2.2.2.2.1 e t]

/-- Compression ratio identity for uniform `(M, K)`:
`(M * K)^d / (M^d * (1 + d * (K - 1))) = K^d / (1 + d * (K - 1))`. -/
theorem hyper_race_compression_ratio {d M K : ℕ} (hM : 0 < M) :
    (((M * K : ℕ) : ℝ) ^ d) / (((M ^ d * (1 + d * (K - 1)) : ℕ) : ℝ)) =
      ((K : ℝ) ^ d) / ((1 + d * (K - 1) : ℕ) : ℝ) := by
  push_cast
  rw [mul_pow]
  have hMd : (M : ℝ) ^ d ≠ 0 := pow_ne_zero d (Nat.cast_ne_zero.mpr hM.ne')
  field_simp [hMd]

/-- **Proposition 2 (`prop:hyper_race`, Part 3 — Arbitrary burstiness for `M ≥ 2`)**:
For every fixed cap `K ≥ 1`, target mean `m > 0`, and arbitrary target `C : ℝ`, there exists
a 2-branch Hyper-Erlang mixture (with `α ∈ (0, 1)`, strictly positive branch rates `λ₁, λ₂ > 0`,
and pure cap-`K` branches with top weight `1 > 0`) attaining exact mean `m` and squared
coefficient of variation `CV² = Var(T) / m² > C²`. -/
theorem prop_hyper_race_arbitrary_burstiness (K : ℕ) (hK : 1 ≤ K) {m C : ℝ} (hm : 0 < m) :
    ∃ (α lam₁ lam₂ : ℝ),
      0 < α ∧ α < 1 ∧ 0 < lam₁ ∧ 0 < lam₂ ∧
      let wTop : Fin K → ℝ := fun j => if j.val = K - 1 then 1 else 0
      let meanMix := (1 - α) * mixedErlangMean lam₁ wTop + α * mixedErlangMean lam₂ wTop
      let secMix := (1 - α) * mixedErlangSecondMoment lam₁ wTop + α * mixedErlangSecondMoment lam₂ wTop
      meanMix = m ∧ (secMix - meanMix ^ 2) / meanMix ^ 2 > C ^ 2 := by
  let wTop : Fin K → ℝ := fun j => if j.val = K - 1 then 1 else 0
  have hK_pos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (by omega)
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
  -- Choose `α = 1 / (2 * (C² + 2)) ∈ (0, 1/4]`, slow branch mean `m₂ = m / (2 α)`, fast branch mean `m₁ = m / (2 (1 - α))`
  -- Then `meanMix = (1 - α) m₁ + α m₂ = m/2 + m/2 = m`, and `secMix ≥ α * (1 + 1/K) * m₂² = (1 + 1/K) * m² / (4 α) > (C² + 1) m²`!
  let α : ℝ := 1 / (4 * (C ^ 2 + 2))
  have hC2 : 0 < C ^ 2 + 2 := by positivity
  have hα_pos : 0 < α := by positivity
  have hα_lt : α < 1 := by
    unfold α
    rw [div_lt_one (by positivity)]
    nlinarith [sq_nonneg C]
  have h1mα_pos : 0 < 1 - α := by linarith
  let m₁ : ℝ := m / (2 * (1 - α))
  let m₂ : ℝ := m / (2 * α)
  let lam₁ : ℝ := (K : ℝ) / m₁
  let lam₂ : ℝ := (K : ℝ) / m₂
  have hm₁_pos : 0 < m₁ := by positivity
  have hm₂_pos : 0 < m₂ := by positivity
  have hlam₁_pos : 0 < lam₁ := div_pos hK_pos hm₁_pos
  have hlam₂_pos : 0 < lam₂ := div_pos hK_pos hm₂_pos
  refine ⟨α, lam₁, lam₂, hα_pos, hα_lt, hlam₁_pos, hlam₂_pos, ?_, ?_⟩
  · dsimp only
    change (1 - α) * mixedErlangMean lam₁ wTop + α * mixedErlangMean lam₂ wTop = m
    rw [hw_mean, hw_mean]
    have h1 : (K : ℝ) / lam₁ = m₁ := by
      simp only [lam₁]; field_simp [hK_pos.ne', hm₁_pos.ne']
    have h2 : (K : ℝ) / lam₂ = m₂ := by
      simp only [lam₂]; field_simp [hK_pos.ne', hm₂_pos.ne']
    rw [h1, h2]
    simp only [m₁, m₂]
    field_simp [hα_pos.ne', h1mα_pos.ne']
    ring
  · dsimp only
    change (((1 - α) * mixedErlangSecondMoment lam₁ wTop + α * mixedErlangSecondMoment lam₂ wTop) -
      ((1 - α) * mixedErlangMean lam₁ wTop + α * mixedErlangMean lam₂ wTop) ^ 2) /
      ((1 - α) * mixedErlangMean lam₁ wTop + α * mixedErlangMean lam₂ wTop) ^ 2 > C ^ 2
    rw [hw_mean, hw_mean, hw_sec, hw_sec]
    have h1 : (K : ℝ) / lam₁ = m₁ := by simp only [lam₁]; field_simp [hK_pos.ne', hm₁_pos.ne']
    have h2 : (K : ℝ) / lam₂ = m₂ := by simp only [lam₂]; field_simp [hK_pos.ne', hm₂_pos.ne']
    have hmean : (1 - α) * ((K : ℝ) / lam₁) + α * ((K : ℝ) / lam₂) = m := by
      rw [h1, h2]; simp only [m₁, m₂]; field_simp [hα_pos.ne', h1mα_pos.ne']; ring
    rw [hmean, gt_iff_lt, lt_div_iff₀ (sq_pos_of_pos hm)]
    have hs1_nn : 0 ≤ (1 - α) * ((K : ℝ) * ((K : ℝ) + 1) / lam₁ ^ 2) := by positivity
    have hs2 : α * ((K : ℝ) * ((K : ℝ) + 1) / lam₂ ^ 2) =
        ((K : ℝ) + 1) / (K : ℝ) * (m ^ 2 / (4 * α)) := by
      simp only [lam₂, m₂]
      field_simp [hK_pos.ne', hα_pos.ne', hm.ne']
      ring
    have hK_ratio : (1 : ℝ) < ((K : ℝ) + 1) / (K : ℝ) := by
      rw [one_lt_div hK_pos]; linarith
    have h4α : 1 / (4 * α) = C ^ 2 + 2 := by
      simp only [α]; field_simp [hC2.ne']
    have hbig : m ^ 2 * (C ^ 2 + 2) < ((K : ℝ) + 1) / (K : ℝ) * (m ^ 2 / (4 * α)) := by
      have hm2_eq : m ^ 2 / (4 * α) = m ^ 2 * (C ^ 2 + 2) := by
        calc
          m ^ 2 / (4 * α) = m ^ 2 * (1 / (4 * α)) := by ring
          _ = m ^ 2 * (C ^ 2 + 2) := by rw [h4α]
      rw [hm2_eq]
      have hpos : 0 < m ^ 2 * (C ^ 2 + 2) := by positivity
      nlinarith
    nlinarith [sq_pos_of_pos hm]

end Proposition2HyperErlangRace

end DRN
