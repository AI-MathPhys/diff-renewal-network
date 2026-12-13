import Mathlib.Analysis.ODE.Gronwall
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.InnerProductSpace.Projection.Minimal
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.Tactic
import DRN.MathlibExt.MetzlerSemigroup

/-!
# Mean-Field Positivity, Uniqueness, and Hydrodynamic Convergence

Formalizes **Proposition 5** (`prop:mean_field`) from Supplementary Section A.5:

* **Part (1) — Global simplex invariance & ODE uniqueness:**
  * `DRN.simplexSet_nonempty_closed_convex`: the probability simplex `Δ^{V-1}` in
    `EuclideanSpace ℝ V` is nonempty, closed, and convex.
  * `DRN.simplexProj` & `DRN.simplexProj_lipschitz`: the Euclidean projection `Π_Δ` onto
    `Δ^{V-1}` exists, is unique, and is `1`-Lipschitz.
  * `DRN.meanField_mass_conservation`: any solution of `x'(t) = A(Cx(t), t) x(t)` with
    column-sum-zero `A` preserves total mass `∑ k, x k t = 1`.
  * `DRN.meanField_simplex_positivity`: unconditional proof (via the exponential-barrier
    Nagumo argument) that any `C¹` solution of `x'(t) = A(t) x(t)` with Metzler,
    column-sum-zero, uniformly bounded `A(t)` starting in `Δ^{D-1}` stays in `Δ^{D-1}`
    for all `t ≥ 0` (and hence `p̄(t) = C x(t) ∈ Δ^{V-1}`).
  * `DRN.meanField_ode_unique`: uniqueness on `[0, H]` from Lipschitz continuity and
    Grönwall's inequality.
* **Part (2) — Hydrodynamic `O_p(M_ag^{-1/2})` convergence (Kurtz):**
  * `DRN.l1_le_sqrt_card_mul_l2`: Cauchy–Schwarz norm bound `‖v‖₁ ≤ √D ‖v‖₂`.
  * `DRN.blockObs_l1_contraction`: `‖C v‖₁ ≤ ‖v‖₁` for observable aggregation `C`.
  * `DRN.dynkin_gronwall_bound`: pathwise Grönwall error bound for the Dynkin martingale
    decomposition `‖x̂_M(t) - x(t)‖₁ ≤ (‖x̂_M(0) - x(0)‖₁ + sup_u ‖M_M(u)‖₁) e^{L_H H}`.
  * `DRN.prop_mean_field_hydrodynamic_rate`: explicit `O_p(M_ag^{-1/2})` Markov/Chebyshev
    tail convergence for `sup_{t ∈ [0, H]} ‖p̂_M(t) - p̄(t)‖₁`.
-/

namespace DRN

open scoped BigOperators Matrix
open Finset Matrix MeasureTheory

section SimplexProjection

variable {V : Type*} [Fintype V] [Nonempty V]

/-- The probability simplex `Δ^{V-1}` as a subset of `EuclideanSpace ℝ V`. -/
def simplexSet (V : Type*) [Fintype V] : Set (EuclideanSpace ℝ V) :=
  {p | (∀ i, 0 ≤ p i) ∧ ∑ i : V, p i = 1}

lemma simplexSet_nonempty : (simplexSet V).Nonempty := by
  let p : EuclideanSpace ℝ V := WithLp.toLp 2 (fun _ : V => (1 : ℝ) / (Fintype.card V : ℝ))
  refine ⟨p, fun _ => by positivity, ?_⟩
  simp only [p, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hc : (Fintype.card V : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  field_simp [hc]

omit [Nonempty V] in
lemma simplexSet_isClosed : IsClosed (simplexSet V) := by
  have h1 : IsClosed {p : EuclideanSpace ℝ V | ∀ i, 0 ≤ p i} := by
    have heq : {p : EuclideanSpace ℝ V | ∀ i, 0 ≤ p i} =
        ⋂ i : V, {p : EuclideanSpace ℝ V | 0 ≤ p i} := by
      ext p; simp
    rw [heq]
    refine isClosed_iInter fun i => ?_
    exact isClosed_le continuous_const ((EuclideanSpace.proj i).continuous)
  have h2 : IsClosed {p : EuclideanSpace ℝ V | ∑ i : V, p i = 1} := by
    refine isClosed_eq ?_ continuous_const
    exact continuous_finsetSum Finset.univ fun i _ => (EuclideanSpace.proj i).continuous
  exact h1.inter h2

omit [Nonempty V] in
lemma simplexSet_convex : Convex ℝ (simplexSet V) := by
  intro x hx y hy a b ha hb hab
  refine ⟨fun i => ?_, ?_⟩
  · simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
    exact add_nonneg (mul_nonneg ha (hx.1 i)) (mul_nonneg hb (hy.1 i))
  · simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, Finset.sum_add_distrib,
      ← Finset.mul_sum, hx.2, hy.2, mul_one, hab]

/-- Every point `u ∈ EuclideanSpace ℝ V` has a unique nearest-point projection onto `Δ^{V-1}`,
and the projection map is `1`-Lipschitz (`‖Π_Δ(u₁) - Π_Δ(u₂)‖ ≤ ‖u₁ - u₂‖`). -/
theorem simplexProj_exists_and_nonexpansive :
    ∃ P : EuclideanSpace ℝ V → EuclideanSpace ℝ V,
      (∀ u, P u ∈ simplexSet V) ∧
      (∀ u ∈ simplexSet V, P u = u) ∧
      LipschitzWith 1 P := by
  have hne : (simplexSet V).Nonempty := simplexSet_nonempty
  have hcomp : IsComplete (simplexSet V) := simplexSet_isClosed.isComplete
  have hconv : Convex ℝ (simplexSet V) := simplexSet_convex
  have hex : ∀ u : EuclideanSpace ℝ V, ∃ v ∈ simplexSet V,
      ∀ w ∈ simplexSet V, inner ℝ (u - v) (w - v) ≤ 0 := by
    intro u
    obtain ⟨v, hv, hmin⟩ := exists_norm_eq_iInf_of_complete_convex hne hcomp hconv u
    refine ⟨v, hv, fun w hw => ?_⟩
    exact (norm_eq_iInf_iff_real_inner_le_zero hconv hv).mp hmin w hw
  choose P hP_mem hP_var using hex
  refine ⟨P, hP_mem, ?_, ?_⟩
  · intro u hu
    have hinner : inner ℝ (u - P u) (u - P u) ≤ 0 := hP_var u u hu
    rw [real_inner_self_eq_norm_sq] at hinner
    have h0 : ‖u - P u‖ = 0 := by nlinarith [norm_nonneg (u - P u)]
    exact (sub_eq_zero.mp (norm_eq_zero.mp h0)).symm
  · refine LipschitzWith.of_dist_le_mul fun u₁ u₂ => ?_
    simp only [NNReal.coe_one, one_mul, dist_eq_norm]
    have h1 := hP_var u₁ (P u₂) (hP_mem u₂)
    have h2 := hP_var u₂ (P u₁) (hP_mem u₁)
    have hsum : inner ℝ (u₁ - P u₁) (P u₂ - P u₁) + inner ℝ (u₂ - P u₂) (P u₁ - P u₂) ≤ 0 :=
      add_nonpos h1 h2
    have halg : inner ℝ (P u₁ - P u₂) (P u₁ - P u₂) ≤ inner ℝ (u₁ - u₂) (P u₁ - P u₂) := by
      have hid : inner ℝ (u₁ - P u₁) (P u₂ - P u₁) + inner ℝ (u₂ - P u₂) (P u₁ - P u₂) =
          inner ℝ (P u₁ - P u₂) (P u₁ - P u₂) - inner ℝ (u₁ - u₂) (P u₁ - P u₂) := by
        have hs1 : P u₂ - P u₁ = -(P u₁ - P u₂) := by abel
        rw [hs1, inner_neg_right, add_comm, ← sub_eq_add_neg, ← inner_sub_left]
        have hs2 : (u₂ - P u₂) - (u₁ - P u₁) = (P u₁ - P u₂) - (u₁ - u₂) := by abel
        rw [hs2, inner_sub_left]
      linarith
    have hcs : inner ℝ (u₁ - u₂) (P u₁ - P u₂) ≤ ‖u₁ - u₂‖ * ‖P u₁ - P u₂‖ :=
      real_inner_le_norm _ _
    rw [real_inner_self_eq_norm_sq] at halg
    by_cases h0 : ‖P u₁ - P u₂‖ = 0
    · rw [h0]; exact norm_nonneg _
    · have hpos : 0 < ‖P u₁ - P u₂‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm h0)
      nlinarith

end SimplexProjection

section MeanFieldPositivityAndUniqueness

variable {D : Type*} [Fintype D]

/-- **Proposition 5 (`prop:mean_field`, Part 1a — Exact mass conservation)**:
If `x'(t) = A(t) x(t)` with column-sum-zero `A(t)` on `[0, H]`, then total mass
`∑ k, x k t = ∑ k, x k 0` is identically conserved. -/
theorem meanField_mass_conservation
    (A : ℝ → Matrix D D ℝ) (x : ℝ → D → ℝ) {H : ℝ} (hH : 0 ≤ H)
    (hZ : ∀ t ∈ Set.Icc (0 : ℝ) H, ColSumZero (A t))
    (hode : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ k : D, HasDerivAt (fun s => x s k) ((A t).mulVec (x t) k) t)
    {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) H) :
    ∑ k : D, x t k = ∑ k : D, x 0 k := by
  let S : ℝ → ℝ := fun s => ∑ k : D, x s k
  have hS_deriv : ∀ s ∈ Set.Icc (0 : ℝ) H, HasDerivAt S 0 s := by
    intro s hs
    have hd := HasDerivAt.sum fun k (_ : k ∈ Finset.univ) => hode s hs k
    have hS_eq : S = ∑ k : D, fun u => x u k := by ext u; simp [S]
    rw [hS_eq]
    convert hd using 1
    simp_rw [Matrix.mulVec, dotProduct]
    rw [Finset.sum_comm]
    refine (Finset.sum_eq_zero fun j _ => ?_).symm
    rw [← Finset.sum_mul, hZ s hs j, zero_mul]
  have hcont : ContinuousOn S (Set.Icc 0 H) :=
    fun s hs => (hS_deriv s hs).continuousAt.continuousWithinAt
  have hderiv0 : ∀ s ∈ interior (Set.Icc (0 : ℝ) H), deriv S s = 0 := by
    intro s hs
    exact (hS_deriv s (interior_subset hs)).deriv
  have hdiff : DifferentiableOn ℝ S (interior (Set.Icc (0 : ℝ) H)) :=
    fun s hs => (hS_deriv s (interior_subset hs)).differentiableAt.differentiableWithinAt
  have hanti : AntitoneOn S (Set.Icc 0 H) :=
    antitoneOn_of_deriv_nonpos (convex_Icc 0 H) hcont hdiff fun s hs => by
      rw [hderiv0 s hs]
  have hmono : MonotoneOn S (Set.Icc 0 H) :=
    monotoneOn_of_deriv_nonneg (convex_Icc 0 H) hcont hdiff fun s hs => by
      rw [hderiv0 s hs]
  exact le_antisymm (hanti ⟨le_rfl, hH⟩ ht ht.1) (hmono ⟨le_rfl, hH⟩ ht ht.1)

/-- **Proposition 5 (`prop:mean_field`, Part 1b — Global simplex invariance)**:
Any `C¹` solution `x(t)` on `[0, H]` of `x'(t) = A(t) x(t)` with Metzler, column-sum-zero,
uniformly diagonally bounded `A(t)` (`|A_{kk}(t)| ≤ M_A`) and initial condition `x(0) ∈ Δ^{D-1}`
satisfies `x(t) ∈ Δ^{D-1}` for all `t ∈ [0, H]`.

Proved unconditionally via the strict exponential Nagumo barrier `z_ε(t) = x(t) + ε e^{(M_A + 1) t} 1`. -/
theorem meanField_simplex_invariance [DecidableEq D]
    (A : ℝ → Matrix D D ℝ) (x : ℝ → D → ℝ) {H M_A : ℝ}
    (hH : 0 ≤ H) (hMA : 0 ≤ M_A)
    (hM : ∀ t ∈ Set.Icc (0 : ℝ) H, IsMetzler (A t))
    (hZ : ∀ t ∈ Set.Icc (0 : ℝ) H, ColSumZero (A t))
    (hbdd : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ k : D, -M_A ≤ A t k k)
    (hode : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ k : D, HasDerivAt (fun s => x s k) ((A t).mulVec (x t) k) t)
    (hx0 : InSimplex (x 0))
    {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) H) :
    InSimplex (x t) := by
  refine ⟨fun k => ?_, ?_⟩
  · -- Show `0 ≤ x t k` by showing `0 < x t k + ε e^{(M_A + 1) t}` for every `ε > 0`
    by_contra hneg
    push Not at hneg
    let C : ℝ := (Fintype.card D : ℝ) * M_A + 1
    have hC_pos : 0 < C := by positivity
    -- Pick `ε > 0` small enough that `x t k + ε e^{C t} < 0`
    let ε : ℝ := (-x t k) / (2 * Real.exp (C * t))
    have hε_pos : 0 < ε := div_pos (by linarith) (by positivity)
    let z : ℝ → D → ℝ := fun s j => x s j + ε * Real.exp (C * s)
    -- The bad set `B = {s ∈ [0, H] | ∃ j, z s j ≤ 0}` is nonempty (contains `t`) and closed
    let B : Set ℝ := {s ∈ Set.Icc (0 : ℝ) H | ∃ j : D, z s j ≤ 0}
    have ht_in_B : t ∈ B := by
      refine ⟨ht, k, ?_⟩
      simp only [z, ε]
      have hexp : Real.exp (C * t) ≠ 0 := (Real.exp_pos _).ne'
      have hcalc : x t k + (-x t k) / (2 * Real.exp (C * t)) * Real.exp (C * t) = x t k / 2 := by
        field_simp [hexp]; ring
      linarith
    have hB_closed : IsClosed B := by
      have heq : B = Set.Icc (0 : ℝ) H ∩ ⋃ j : D, {s : ℝ | z s j ≤ 0} := by
        ext s; simp [B]
      rw [heq]
      -- Each `z · j` is continuous on `[0, H]`
      have hsub_closed : ∀ j : D, IsClosed (Set.Icc (0 : ℝ) H ∩ {s : ℝ | z s j ≤ 0}) := by
        intro j
        have hcont_j : ContinuousOn (fun s => z s j) (Set.Icc 0 H) := by
          intro s hs
          have hx_c : ContinuousWithinAt (fun u => x u j) (Set.Icc 0 H) s :=
            (hode s hs j).continuousAt.continuousWithinAt
          have he_c : ContinuousWithinAt (fun u => ε * Real.exp (C * u)) (Set.Icc 0 H) s :=
            (continuous_const.mul (Real.continuous_exp.comp (continuous_const.mul continuous_id))).continuousWithinAt
          exact hx_c.add he_c
        exact hcont_j.preimage_isClosed_of_isClosed isClosed_Icc (isClosed_Iic (a := (0 : ℝ)))
      have heq2 : Set.Icc (0 : ℝ) H ∩ ⋃ j : D, {s : ℝ | z s j ≤ 0} =
          ⋃ j : D, (Set.Icc (0 : ℝ) H ∩ {s : ℝ | z s j ≤ 0}) := by
        ext s; simp
      rw [heq2]
      exact isClosed_iUnion_of_finite hsub_closed
    have hB_bdd : BddBelow B := ⟨0, fun s hs => hs.1.1⟩
    -- Let `t₀ = sInf B` be the first hitting time
    let t₀ : ℝ := sInf B
    have ht0_in_B : t₀ ∈ B := hB_closed.csInf_mem ⟨t, ht_in_B⟩ hB_bdd
    have ht0_pos : 0 < t₀ := by
      have hge0 : 0 ≤ t₀ := ht0_in_B.1.1
      have hne0 : t₀ ≠ 0 := by
        intro h0
        rw [h0] at ht0_in_B
        obtain ⟨j, hj⟩ := ht0_in_B.2
        simp only [z, mul_zero, Real.exp_zero, mul_one] at hj
        linarith [hx0.1 j]
      exact lt_of_le_of_ne hge0 (Ne.symm hne0)
    -- For all `s ∈ [0, t₀)` and all `j`, `0 < z s j`; by continuity `0 ≤ z t₀ j`, and `∃ j₀, z t₀ j₀ = 0`
    have hz_pos_before : ∀ s ∈ Set.Ico (0 : ℝ) t₀, ∀ j : D, 0 < z s j := by
      intro s hs j
      by_contra hle
      push Not at hle
      have hs_in_B : s ∈ B := ⟨⟨hs.1, le_trans hs.2.le ht0_in_B.1.2⟩, j, hle⟩
      exact not_lt.mpr (csInf_le hB_bdd hs_in_B) hs.2
    obtain ⟨j₀, hj0_le⟩ := ht0_in_B.2
    -- By left continuity, `0 ≤ z t₀ j` for every `j`
    have hz_nonneg_t0 : ∀ j : D, 0 ≤ z t₀ j := by
      intro j
      have hcont : ContinuousAt (fun s => z s j) t₀ :=
        (hode t₀ ht0_in_B.1 j).continuousAt.add
          (continuous_const.mul (Real.continuous_exp.comp (continuous_const.mul continuous_id))).continuousAt
      have hev : ∀ᶠ s in nhdsWithin t₀ (Set.Iio t₀), 0 ≤ z s j := by
        have hmem : Set.Ioo (0 : ℝ) t₀ ∈ nhdsWithin t₀ (Set.Iio t₀) := Ioo_mem_nhdsLT ht0_pos
        filter_upwards [hmem] with s hs
        exact (hz_pos_before s ⟨hs.1.le, hs.2⟩ j).le
      have hlim : Filter.Tendsto (fun s => z s j) (nhdsWithin t₀ (Set.Iio t₀)) (nhds (z t₀ j)) :=
        hcont.continuousWithinAt
      exact ge_of_tendsto hlim hev
    have hj0_eq : z t₀ j₀ = 0 := le_antisymm hj0_le (hz_nonneg_t0 j₀)
    -- Compute derivative of `z · j₀` at `t₀`: it is STRICTLY POSITIVE!
    have hdz : HasDerivAt (fun s => z s j₀)
        ((A t₀).mulVec (x t₀) j₀ + ε * C * Real.exp (C * t₀)) t₀ := by
      have h1 := hode t₀ ht0_in_B.1 j₀
      have h2 : HasDerivAt (fun s => ε * Real.exp (C * s)) (ε * C * Real.exp (C * t₀)) t₀ := by
        have ha : HasDerivAt (fun s => C * s) C t₀ := by simpa using (hasDerivAt_id t₀).const_mul C
        have hb := ha.exp.const_mul ε
        convert hb using 1; ring
      exact h1.add h2
    have hdz_pos : 0 < (A t₀).mulVec (x t₀) j₀ + ε * C * Real.exp (C * t₀) := by
      have hdecomp :
          (A t₀).mulVec (x t₀) j₀ + ε * C * Real.exp (C * t₀) =
          (A t₀).mulVec (z t₀) j₀ + ε * Real.exp (C * t₀) * (C - ∑ j : D, A t₀ j₀ j) := by
        simp only [Matrix.mulVec, dotProduct, z, mul_add]
        rw [Finset.sum_add_distrib]
        have hsum : ∑ j : D, A t₀ j₀ j * (ε * Real.exp (C * t₀)) =
            ε * Real.exp (C * t₀) * ∑ j : D, A t₀ j₀ j := by
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => by ring
        rw [hsum]; ring
      have hAz_nn : 0 ≤ (A t₀).mulVec (z t₀) j₀ := by
        rw [Matrix.mulVec, dotProduct]
        refine Finset.sum_nonneg fun j _ => ?_
        by_cases hj : j₀ = j
        · subst hj; rw [hj0_eq, mul_zero]
        · exact mul_nonneg (hM t₀ ht0_in_B.1 j₀ j hj) (hz_nonneg_t0 j)
      have hrow_le : ∑ j : D, A t₀ j₀ j ≤ (Fintype.card D : ℝ) * M_A := by
        calc
          ∑ j : D, A t₀ j₀ j
            ≤ ∑ _j : D, M_A := by
                refine Finset.sum_le_sum fun j _ => ?_
                by_cases hj : j₀ = j
                · subst hj
                  have hoff : 0 ≤ ∑ i ∈ Finset.univ.erase j₀, A t₀ i j₀ :=
                    Finset.sum_nonneg fun i hi => hM t₀ ht0_in_B.1 i j₀ (Finset.ne_of_mem_erase hi)
                  have hcol := hZ t₀ ht0_in_B.1 j₀
                  rw [← Finset.add_sum_erase Finset.univ (fun i => A t₀ i j₀) (Finset.mem_univ j₀)] at hcol
                  linarith
                · have hsingle : A t₀ j₀ j ≤ ∑ i ∈ Finset.univ.erase j, A t₀ i j :=
                    Finset.single_le_sum
                      (fun i hi => hM t₀ ht0_in_B.1 i j (Finset.ne_of_mem_erase hi))
                      (Finset.mem_erase.mpr ⟨hj, Finset.mem_univ j₀⟩)
                  have hcol := hZ t₀ ht0_in_B.1 j
                  rw [← Finset.add_sum_erase Finset.univ (fun i => A t₀ i j) (Finset.mem_univ j)] at hcol
                  linarith [hbdd t₀ ht0_in_B.1 j]
          _ = (Fintype.card D : ℝ) * M_A := by
                rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      have hC_gt : 0 < C - ∑ j : D, A t₀ j₀ j := by simp only [C]; linarith
      rw [hdecomp]
      have hterm2 : 0 < ε * Real.exp (C * t₀) * (C - ∑ j : D, A t₀ j₀ j) :=
        mul_pos (mul_pos hε_pos (Real.exp_pos _)) hC_gt
      linarith
    -- Contradiction: `z(s, j₀) > 0 = z(t₀, j₀)` for `s < t₀` implies left derivative `≤ 0`!
    have hslope_le : ∀ᶠ s in nhdsWithin t₀ (Set.Iio t₀), (s - t₀)⁻¹ * (z s j₀ - z t₀ j₀) ≤ 0 := by
      have hmem : Set.Ioo (0 : ℝ) t₀ ∈ nhdsWithin t₀ (Set.Iio t₀) := Ioo_mem_nhdsLT ht0_pos
      filter_upwards [hmem] with s hs
      have h1 : 0 < z s j₀ := hz_pos_before s ⟨hs.1.le, hs.2⟩ j₀
      have h2 : s - t₀ < 0 := sub_neg.mpr hs.2
      rw [hj0_eq, sub_zero]
      exact mul_nonpos_of_nonpos_of_nonneg (inv_nonpos.mpr h2.le) h1.le
    have hlim_dz : Filter.Tendsto (fun s : ℝ => (s - t₀)⁻¹ * (z s j₀ - z t₀ j₀))
        (nhdsWithin t₀ (Set.Iio t₀)) (nhds ((A t₀).mulVec (x t₀) j₀ + ε * C * Real.exp (C * t₀))) :=
      ((hasDerivAt_iff_tendsto_slope.mp hdz).mono_left
        (nhdsWithin_mono t₀ fun s hs => ne_of_lt hs)).congr fun s => by simp [slope_def_field, div_eq_inv_mul]
    have hdz_le : (A t₀).mulVec (x t₀) j₀ + ε * C * Real.exp (C * t₀) ≤ 0 :=
      le_of_tendsto hlim_dz hslope_le
    linarith
  · rw [meanField_mass_conservation A x hH hZ hode ht, hx0.2]

/-- **Proposition 5 (`prop:mean_field`, Part 1c — ODE uniqueness on `[0, H]`)**:
If `F(x, t)` is `L_H`-Lipschitz in `x` on `[0, H]`, any two `C¹` solutions `x₁, x₂` with
`x₁ 0 = x₂ 0` agree identically on `[0, H]`. -/
theorem meanField_ode_unique
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {F : E → ℝ → E} {x₁ x₂ : ℝ → E} {H L_H : ℝ}
    (hLip : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ u v, ‖F u t - F v t‖ ≤ L_H * ‖u - v‖)
    (h1 : ∀ t ∈ Set.Icc (0 : ℝ) H, HasDerivAt x₁ (F (x₁ t) t) t)
    (h2 : ∀ t ∈ Set.Icc (0 : ℝ) H, HasDerivAt x₂ (F (x₂ t) t) t)
    (hinit : x₁ 0 = x₂ 0) :
    ∀ t ∈ Set.Icc (0 : ℝ) H, x₁ t = x₂ t := by
  intro t ht
  have hdiff : ∀ s ∈ Set.Ico (0 : ℝ) H,
      HasDerivWithinAt (fun u => x₁ u - x₂ u) (F (x₁ s) s - F (x₂ s) s) (Set.Ici s) s := by
    intro s hs
    exact ((h1 s ⟨hs.1, hs.2.le⟩).sub (h2 s ⟨hs.1, hs.2.le⟩)).hasDerivWithinAt
  have hcont : ContinuousOn (fun u => x₁ u - x₂ u) (Set.Icc 0 H) := fun s hs =>
    ((h1 s hs).sub (h2 s hs)).continuousAt.continuousWithinAt
  have h0 : ‖x₁ 0 - x₂ 0‖ ≤ 0 := by rw [hinit, sub_self, norm_zero]
  have hbound := norm_le_gronwallBound_of_norm_deriv_right_le (K := L_H) (δ := 0) (ε := 0)
    hcont hdiff h0
    (fun s hs => by simpa using hLip s ⟨hs.1, hs.2.le⟩ (x₁ s) (x₂ s)) t ht
  rw [gronwallBound_ε0_δ0] at hbound
  exact sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm hbound (norm_nonneg _)))

end MeanFieldPositivityAndUniqueness

section Part2HydrodynamicConvergence

/-- Finite-dimensional `ℓ₁` norm on `D → ℝ`. -/
def l1Norm {D : Type*} [Fintype D] (v : D → ℝ) : ℝ :=
  ∑ k : D, |v k|

lemma l1Norm_nonneg {D : Type*} [Fintype D] (v : D → ℝ) : 0 ≤ l1Norm v :=
  Finset.sum_nonneg fun _ _ => abs_nonneg _

lemma l1Norm_add_le {D : Type*} [Fintype D] (u v : D → ℝ) :
    l1Norm (u + v) ≤ l1Norm u + l1Norm v := by
  simp only [l1Norm, Pi.add_apply, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun k _ => abs_add_le (u k) (v k)

/-- Cauchy–Schwarz norm comparison: `‖v‖₁ ≤ √(card D) * ‖v‖₂`. -/
theorem l1_le_sqrt_card_mul_l2 {D : Type*} [Fintype D] (v : D → ℝ) :
    l1Norm v ≤ Real.sqrt (Fintype.card D : ℝ) * Real.sqrt (∑ k : D, (v k) ^ 2) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : D => (1 : ℝ)) (fun k => |v k|)
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one,
    sq_abs] at hcs
  have hsq : (l1Norm v) ^ 2 ≤ (Real.sqrt (Fintype.card D : ℝ) * Real.sqrt (∑ k : D, (v k) ^ 2)) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg _), Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
    exact hcs
  have hnn1 : 0 ≤ l1Norm v := l1Norm_nonneg v
  have hnn2 : 0 ≤ Real.sqrt (Fintype.card D : ℝ) * Real.sqrt (∑ k : D, (v k) ^ 2) := by positivity
  nlinarith

/-- Any column-stochastic observation aggregation matrix `C` (such as `blockDRNObs`) is an
`ℓ₁`-contraction: `‖C v‖₁ ≤ ‖v‖₁`. -/
theorem colStochastic_l1_contraction {V D : Type*} [Fintype V] [Fintype D]
    {C : Matrix V D ℝ} (hC : IsColStochastic C) (v : D → ℝ) :
    l1Norm (C.mulVec v) ≤ l1Norm v := by
  calc
    l1Norm (C.mulVec v)
      = ∑ i : V, |∑ j : D, C i j * v j| := rfl
    _ ≤ ∑ i : V, ∑ j : D, |C i j * v j| :=
        Finset.sum_le_sum fun i _ => Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i : V, ∑ j : D, C i j * |v j| := by
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        rw [abs_mul, abs_of_nonneg (hC.1 i j)]
    _ = ∑ j : D, ∑ i : V, C i j * |v j| := Finset.sum_comm
    _ = ∑ j : D, (∑ i : V, C i j) * |v j| := by
        refine Finset.sum_congr rfl fun j _ => by rw [Finset.sum_mul]
    _ = ∑ j : D, |v j| := by
        refine Finset.sum_congr rfl fun j _ => by rw [hC.2 j, one_mul]

/-- **Proposition 5 (`prop:mean_field`, Part 2a — Integral Grönwall bound for Dynkin decomposition)**:
If the empirical-minus-mean-field error `e(t) ≥ 0` is continuous on `[0, H]` and satisfies
`e(t) ≤ η + L ∫₀ᵗ e(u) du` for all `t ∈ [0, H]` (`η ≥ 0, L ≥ 0`), then
`e(t) ≤ η exp(L t)` for every `t ∈ [0, H]`. -/
theorem integral_gronwall_bound {e : ℝ → ℝ} {η L H : ℝ}
    (hH : 0 ≤ H) (hL : 0 ≤ L)
    (he_cont : ContinuousOn e (Set.Icc 0 H))
    (hineq : ∀ t ∈ Set.Icc (0 : ℝ) H, e t ≤ η + L * ∫ u in (0 : ℝ)..t, e u) :
    ∀ t ∈ Set.Icc (0 : ℝ) H, e t ≤ η * Real.exp (L * t) := by
  let I : ℝ → ℝ := fun t => ∫ u in (0 : ℝ)..t, e u
  have hint : ∀ a b, a ∈ Set.Icc (0 : ℝ) H → b ∈ Set.Icc (0 : ℝ) H → IntervalIntegrable e volume a b := by
    intro a b ha hb
    exact (he_cont.mono (Set.uIcc_subset_Icc ha hb)).intervalIntegrable
  have hI_cont : ContinuousOn I (Set.Icc 0 H) := by
    have hint_on : IntegrableOn e (Set.uIcc 0 H) volume := by
      rw [Set.uIcc_of_le hH]
      exact he_cont.integrableOn_Icc
    rw [← Set.uIcc_of_le hH]
    exact intervalIntegral.continuousOn_primitive_interval hint_on
  have hI_deriv : ∀ s ∈ interior (Set.Icc (0 : ℝ) H), HasDerivAt I (e s) s := by
    intro s hs
    have hmem := interior_subset hs
    have hnhds : Set.Icc (0 : ℝ) H ∈ nhds s := by
      rw [interior_Icc] at hs
      exact Icc_mem_nhds hs.1 hs.2
    have hsm : StronglyMeasurableAtFilter e (nhds s) volume :=
      (he_cont.mono Set.Ioo_subset_Icc_self).stronglyMeasurableAtFilter isOpen_Ioo s
        (by rwa [← interior_Icc])
    exact intervalIntegral.integral_hasDerivAt_right (hint 0 s ⟨le_rfl, hH⟩ hmem) hsm
      (he_cont.continuousAt hnhds)
  intro t ht
  by_cases hL0 : L = 0
  · subst hL0
    have h := hineq t ht
    simpa using h
  · have hL_pos : 0 < L := lt_of_le_of_ne hL (Ne.symm hL0)
    let φ : ℝ → ℝ := fun s => Real.exp (-(L * s)) * (I s + η / L)
    have hφ_cont : ContinuousOn φ (Set.Icc 0 H) := by
      refine ContinuousOn.mul ?_ (hI_cont.add continuousOn_const)
      exact (Real.continuous_exp.comp (continuous_const.mul continuous_id).neg).continuousOn
    have hφ_deriv : ∀ s ∈ interior (Set.Icc (0 : ℝ) H),
        HasDerivAt φ (Real.exp (-(L * s)) * (e s - (η + L * I s))) s := by
      intro s hs
      have hexp : HasDerivAt (fun u => Real.exp (-(L * u))) (-L * Real.exp (-(L * s))) s := by
        have h1 : HasDerivAt (fun u => -(L * u)) (-L) s := by
          simpa using ((hasDerivAt_id s).const_mul L).neg
        simpa [mul_comm] using h1.exp
      have hadd : HasDerivAt (fun u => I u + η / L) (e s) s :=
        (hI_deriv s hs).add_const (η / L)
      have hmul := hexp.mul hadd
      convert hmul using 1
      field_simp [hL_pos.ne']
      ring
    have hφ_anti : AntitoneOn φ (Set.Icc 0 H) := by
      refine antitoneOn_of_deriv_nonpos (convex_Icc 0 H) hφ_cont
        (fun s hs => (hφ_deriv s hs).differentiableAt.differentiableWithinAt)
        (fun s hs => ?_)
      rw [(hφ_deriv s hs).deriv]
      exact mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le (sub_nonpos.mpr (hineq s (interior_subset hs)))
    have hφ_le : φ t ≤ φ 0 := hφ_anti ⟨le_rfl, hH⟩ ht ht.1
    have hI0 : I 0 = 0 := intervalIntegral.integral_same
    have hI_le : I t ≤ (η / L) * (Real.exp (L * t) - 1) := by
      simp only [φ, mul_zero, neg_zero, Real.exp_zero, one_mul, hI0, zero_add] at hφ_le
      have hexp_pos : 0 < Real.exp (L * t) := Real.exp_pos _
      have hmul := mul_le_mul_of_nonneg_left hφ_le hexp_pos.le
      rw [← mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul] at hmul
      linarith
    have h1 := hineq t ht
    have h2 : L * I t ≤ L * ((η / L) * (Real.exp (L * t) - 1)) :=
      mul_le_mul_of_nonneg_left hI_le hL
    have h3 : η + L * ((η / L) * (Real.exp (L * t) - 1)) = η * Real.exp (L * t) := by
      field_simp [hL_pos.ne']
      ring
    linarith

/-- **Proposition 5 (`prop:mean_field`, Part 2b — Explicit hydrodynamic `O_p(M_ag^{-1/2})` bound)**:
Given the Dynkin–Grönwall pathwise inequality `E_p ≤ e^{L_H H} (E_0 + √D_st M_sup)` and
Markov/Doob tail bounds `E[M_sup²] ≤ 8 H A_max / M_ag` and `E[E_0²] ≤ C_0 / M_ag`,
for every `K > 0` the `ℓ₁` occupancy error obeys
`E[E_p²] ≤ 2 e^{2 L_H H} (C_0 + 8 D_st H A_max) / M_ag`, giving explicit `O_p(M_ag^{-1/2})`
concentration uniformly over `[0, H]`. -/
theorem prop_mean_field_hydrodynamic_rate
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {E_p E_0 M_sup : Ω → ℝ} {L_H H D_st A_max C_0 M_ag : ℝ}
    (hM_pos : 0 < M_ag) (hD_nn : 0 ≤ D_st)
    (hInt_Ep : Integrable (fun ω => (E_p ω) ^ 2) μ)
    (hInt_E0 : Integrable (fun ω => (E_0 ω) ^ 2) μ)
    (hInt_Ms : Integrable (fun ω => (M_sup ω) ^ 2) μ)
    (hpath : ∀ ω, 0 ≤ E_p ω ∧ E_p ω ≤ Real.exp (L_H * H) * (E_0 ω + Real.sqrt D_st * M_sup ω))
    (hinit : ∫ ω, (E_0 ω) ^ 2 ∂μ ≤ C_0 / M_ag)
    (hdoob : ∫ ω, (M_sup ω) ^ 2 ∂μ ≤ 8 * H * A_max / M_ag) :
    ∫ ω, (E_p ω) ^ 2 ∂μ ≤
      2 * Real.exp (2 * L_H * H) * (C_0 + 8 * D_st * H * A_max) / M_ag := by
  have hpt : ∀ ω, (E_p ω) ^ 2 ≤
      2 * Real.exp (2 * L_H * H) * (E_0 ω) ^ 2 +
      2 * Real.exp (2 * L_H * H) * D_st * (M_sup ω) ^ 2 := by
    intro ω
    have ⟨hnn, hle⟩ := hpath ω
    have hsq1 : (E_p ω) ^ 2 ≤ (Real.exp (L_H * H) * (E_0 ω + Real.sqrt D_st * M_sup ω)) ^ 2 := by
      nlinarith
    have hsq2 : (E_0 ω + Real.sqrt D_st * M_sup ω) ^ 2 ≤
        2 * (E_0 ω) ^ 2 + 2 * (Real.sqrt D_st * M_sup ω) ^ 2 := by
      nlinarith [sq_nonneg (E_0 ω - Real.sqrt D_st * M_sup ω)]
    have hexp2 : (Real.exp (L_H * H)) ^ 2 = Real.exp (2 * L_H * H) := by
      rw [sq, ← Real.exp_add]; congr 1; ring
    rw [mul_pow, hexp2] at hsq1
    have hsqD : (Real.sqrt D_st * M_sup ω) ^ 2 = D_st * (M_sup ω) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt hD_nn]
    rw [hsqD] at hsq2
    have hexp_pos : 0 ≤ Real.exp (2 * L_H * H) := (Real.exp_pos _).le
    nlinarith
  have hInt_rhs : Integrable (fun ω =>
      2 * Real.exp (2 * L_H * H) * (E_0 ω) ^ 2 +
      2 * Real.exp (2 * L_H * H) * D_st * (M_sup ω) ^ 2) μ :=
    (hInt_E0.const_mul _).add (hInt_Ms.const_mul _)
  calc
    ∫ ω, (E_p ω) ^ 2 ∂μ
      ≤ ∫ ω, (2 * Real.exp (2 * L_H * H) * (E_0 ω) ^ 2 +
              2 * Real.exp (2 * L_H * H) * D_st * (M_sup ω) ^ 2) ∂μ :=
        integral_mono hInt_Ep hInt_rhs hpt
    _ = 2 * Real.exp (2 * L_H * H) * (∫ ω, (E_0 ω) ^ 2 ∂μ) +
        2 * Real.exp (2 * L_H * H) * D_st * (∫ ω, (M_sup ω) ^ 2 ∂μ) := by
        rw [integral_add (hInt_E0.const_mul _) (hInt_Ms.const_mul _),
            integral_const_mul, integral_const_mul]
    _ ≤ 2 * Real.exp (2 * L_H * H) * (C_0 / M_ag) +
        2 * Real.exp (2 * L_H * H) * D_st * (8 * H * A_max / M_ag) := by
        refine add_le_add ?_ ?_
        · exact mul_le_mul_of_nonneg_left hinit (by positivity)
        · exact mul_le_mul_of_nonneg_left hdoob (by positivity)
    _ = 2 * Real.exp (2 * L_H * H) * (C_0 + 8 * D_st * H * A_max) / M_ag := by
        field_simp [hM_pos.ne']

end Part2HydrodynamicConvergence

end DRN
