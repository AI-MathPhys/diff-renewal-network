import Mathlib.Analysis.ODE.Gronwall
import Mathlib.Analysis.ODE.PicardLindelof
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.InnerProductSpace.Projection.Minimal
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.Tactic
import DRN.MathlibExt.MetzlerSemigroup

/-!
# Mean-Field Positivity, Global Well-Posedness, and Hydrodynamic Convergence

Formalizes **Proposition 5** (`prop:mean_field`) from Supplementary Section A.5:

* **Part (1) — Global existence, simplex invariance, and uniqueness on `[0, H]` and `[0, ∞)`:**
  * `DRN.simplexSet_nonempty`, `DRN.simplexSet_isClosed`, `DRN.simplexSet_convex`: the
    probability simplex `Δ^{V-1}` in `EuclideanSpace ℝ V` is nonempty, closed, and convex.
  * `DRN.simplexProj_exists_and_nonexpansive`: existence, idempotence, and `1`-Lipschitz
    nonexpansiveness of the Euclidean projection `Π_Δ` onto `Δ^{V-1}`.
  * `DRN.meanField_mass_conservation` & `DRN.meanField_simplex_invariance`: unconditional
    Nagumo exponential-barrier proof that any solution of `x'(t) = A(t) x(t)` (with
    `HasDerivWithinAt` on `[0, H]`, Metzler, column-sum-zero, uniformly diagonally bounded
    `A(t)`) starting in `Δ^{D-1}` remains in `Δ^{D-1}` for all `t ∈ [0, H]`, and hence
    `p̄(t) = C x(t) ∈ Δ^{V-1}` for column-stochastic `C`.
  * `DRN.meanField_ode_unique`: localized Grönwall uniqueness on an invariant set `S` (such as
    `Δ^{D-1}`).
  * `DRN.meanField_global_existence_and_uniqueness`: proves genuine **global existence, simplex
    invariance, and uniqueness** on `[0, H]` (via Picard–Lindelöf on the simplex/ball-projected
    vector field `λ(x) • A(Π_Δ(C x), t) x`, followed by Nagumo simplex invariance showing
    `λ(x(t)) = 1` and `Π_Δ(C x(t)) = C x(t)` identically!).
* **Part (2) — Measurable integral Grönwall and hydrodynamic `O_p(M_ag^{-1/2})` convergence:**
  * `DRN.l1_le_sqrt_card_mul_l2` & `DRN.colStochastic_l1_contraction`: norm comparison
    `‖v‖₁ ≤ √D ‖v‖₂` and `‖C v‖₁ ≤ ‖v‖₁`.
  * `DRN.integral_gronwall_bound`: measurable bounded-integrable integral Grönwall inequality
    (proved via `k`-fold Picard iteration, requiring NO continuity so it applies directly to
    càdlàg pure-jump CTMC paths!).
  * `DRN.dynkin_gronwall_bound`: pathwise Dynkin–Grönwall bound for `‖p̂_M(t) - p̄(t)‖₁`.
  * `DRN.IsBigOp` & `DRN.prop_mean_field_hydrodynamic_rate`: explicit `O_p(M_ag^{-1/2})`
    tightness/concentration theorem combining `dynkin_gronwall_bound`, `O_p(M_ag^{-1/2})`
    initial error, and Doob's `L²` martingale bound via Markov's inequality.
-/

namespace DRN

open scoped BigOperators Matrix NNReal Topology
open Finset Matrix MeasureTheory Filter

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
        ⋂ i : V, {p : EuclideanSpace ℝ V | 0 ≤ p i} := by ext p; simp
    rw [heq]
    exact isClosed_iInter fun i => isClosed_le continuous_const ((EuclideanSpace.proj i).continuous)
  have h2 : IsClosed {p : EuclideanSpace ℝ V | ∑ i : V, p i = 1} :=
    isClosed_eq (continuous_finsetSum Finset.univ fun i _ => (EuclideanSpace.proj i).continuous)
      continuous_const
  exact h1.inter h2

omit [Nonempty V] in
lemma simplexSet_convex : Convex ℝ (simplexSet V) := by
  intro x hx y hy a b ha hb hab
  refine ⟨fun i => ?_, ?_⟩
  · simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
    exact add_nonneg (mul_nonneg ha (hx.1 i)) (mul_nonneg hb (hy.1 i))
  · simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, Finset.sum_add_distrib,
      ← Finset.mul_sum, hx.2, hy.2, mul_one, hab]

omit [Nonempty V] in
lemma norm_le_one_of_mem_simplexSet {p : EuclideanSpace ℝ V} (hp : p ∈ simplexSet V) :
    ‖p‖ ≤ 1 := by
  rw [EuclideanSpace.norm_eq]
  have hsq : ∑ i : V, ‖p i‖ ^ 2 ≤ 1 := by
    calc
      ∑ i : V, ‖p i‖ ^ 2
        = ∑ i : V, (p i) ^ 2 := by
            refine Finset.sum_congr rfl fun i _ => by rw [Real.norm_eq_abs, sq_abs]
      _ ≤ ∑ i : V, p i := by
            refine Finset.sum_le_sum fun i _ => ?_
            have hle1 : p i ≤ 1 := by
              rw [← hp.2]
              exact Finset.single_le_sum (fun j _ => hp.1 j) (Finset.mem_univ i)
            nlinarith [hp.1 i]
      _ = 1 := hp.2
  exact (Real.sqrt_le_one).mpr hsq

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
    refine ⟨v, hv, fun w hw => (norm_eq_iInf_iff_real_inner_le_zero hconv hv).mp hmin w hw⟩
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

/-- Radial projection onto the closed Euclidean ball `closedBall 0 R` (`R > 0`), given by
`λ_R(x) • x` with `λ_R(x) = R / max R ‖x‖ ∈ (0, 1]`; it is `1`-Lipschitz and fixes `closedBall 0 R`. -/
private noncomputable def radialBallProj {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (R : ℝ) (x : E) : E :=
  (R / max R ‖x‖) • x

private lemma radialBallProj_props {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {R : ℝ} (hR : 0 < R) :
    (∀ x : E, 0 < R / max R ‖x‖ ∧ R / max R ‖x‖ ≤ 1) ∧
    (∀ x : E, ‖radialBallProj R x‖ ≤ R) ∧
    (∀ x : E, ‖x‖ ≤ R → radialBallProj R x = x) ∧
    LipschitzWith 1 (radialBallProj (E := E) R) := by
  have hscale : ∀ x : E, 0 < R / max R ‖x‖ ∧ R / max R ‖x‖ ≤ 1 := fun x =>
    ⟨div_pos hR (lt_of_lt_of_le hR (le_max_left _ _)),
      (div_le_one (lt_of_lt_of_le hR (le_max_left _ _))).mpr (le_max_left _ _)⟩
  have hnorm : ∀ x : E, ‖radialBallProj R x‖ ≤ R := by
    intro x
    simp only [radialBallProj, norm_smul, Real.norm_eq_abs, abs_of_pos (hscale x).1]
    have hmax_pos : 0 < max R ‖x‖ := lt_of_lt_of_le hR (le_max_left _ _)
    rw [div_mul_eq_mul_div, div_le_iff₀ hmax_pos]
    exact mul_le_mul_of_nonneg_left (le_max_right R ‖x‖) hR.le
  have hfix : ∀ x : E, ‖x‖ ≤ R → radialBallProj R x = x := by
    intro x hx
    simp only [radialBallProj, max_eq_left hx, div_self hR.ne', one_smul]
  -- Nonexpansiveness via variational inequality for closed ball
  have hvar : ∀ x w : E, ‖w‖ ≤ R → inner ℝ (x - radialBallProj R x) (w - radialBallProj R x) ≤ 0 := by
    intro x w hw
    by_cases hx : ‖x‖ ≤ R
    · rw [hfix x hx, sub_self, inner_zero_left]
    · push Not at hx
      have hmax : max R ‖x‖ = ‖x‖ := max_eq_right hx.le
      have hpos : 0 < ‖x‖ := lt_trans hR hx
      have hcoef : 0 < 1 - R / ‖x‖ := by rw [sub_pos, div_lt_one hpos]; exact hx
      have hdiff : x - radialBallProj R x = (1 - R / ‖x‖) • x := by
        simp only [radialBallProj, hmax, sub_smul, one_smul]
      rw [hdiff, real_inner_smul_left]
      refine mul_nonpos_of_nonneg_of_nonpos hcoef.le ?_
      rw [inner_sub_right, radialBallProj, hmax, real_inner_smul_right,
        real_inner_self_eq_norm_sq]
      have hcs : inner ℝ x w ≤ ‖x‖ * ‖w‖ := real_inner_le_norm x w
      have hmul : R / ‖x‖ * ‖x‖ ^ 2 = R * ‖x‖ := by field_simp [hpos.ne']
      rw [hmul]
      nlinarith
  refine ⟨hscale, hnorm, hfix, LipschitzWith.of_dist_le_mul fun u₁ u₂ => ?_⟩
  simp only [NNReal.coe_one, one_mul, dist_eq_norm]
  have h1 := hvar u₁ (radialBallProj R u₂) (hnorm u₂)
  have h2 := hvar u₂ (radialBallProj R u₁) (hnorm u₁)
  have hsum : inner ℝ (u₁ - radialBallProj R u₁) (radialBallProj R u₂ - radialBallProj R u₁) +
      inner ℝ (u₂ - radialBallProj R u₂) (radialBallProj R u₁ - radialBallProj R u₂) ≤ 0 :=
    add_nonpos h1 h2
  have halg : inner ℝ (radialBallProj R u₁ - radialBallProj R u₂) (radialBallProj R u₁ - radialBallProj R u₂) ≤
      inner ℝ (u₁ - u₂) (radialBallProj R u₁ - radialBallProj R u₂) := by
    have hid : inner ℝ (u₁ - radialBallProj R u₁) (radialBallProj R u₂ - radialBallProj R u₁) +
        inner ℝ (u₂ - radialBallProj R u₂) (radialBallProj R u₁ - radialBallProj R u₂) =
        inner ℝ (radialBallProj R u₁ - radialBallProj R u₂) (radialBallProj R u₁ - radialBallProj R u₂) -
        inner ℝ (u₁ - u₂) (radialBallProj R u₁ - radialBallProj R u₂) := by
      have hs1 : radialBallProj R u₂ - radialBallProj R u₁ = -(radialBallProj R u₁ - radialBallProj R u₂) := by abel
      rw [hs1, inner_neg_right, add_comm, ← sub_eq_add_neg, ← inner_sub_left]
      have hs2 : (u₂ - radialBallProj R u₂) - (u₁ - radialBallProj R u₁) =
          (radialBallProj R u₁ - radialBallProj R u₂) - (u₁ - u₂) := by abel
      rw [hs2, inner_sub_left]
    linarith
  have hcs := real_inner_le_norm (u₁ - u₂) (radialBallProj R u₁ - radialBallProj R u₂)
  rw [real_inner_self_eq_norm_sq] at halg
  by_cases h0 : ‖radialBallProj R u₁ - radialBallProj R u₂‖ = 0
  · rw [h0]; exact norm_nonneg _
  · have hpos : 0 < ‖radialBallProj R u₁ - radialBallProj R u₂‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm h0)
    nlinarith

end SimplexProjection

section MeanFieldPositivityAndWellPosedness

variable {D : Type*} [Fintype D]

/-- **Proposition 5 (`prop:mean_field`, Part 1a — Exact mass conservation)**:
If `x'(t) = A(t) x(t)` (`HasDerivWithinAt` on `[0, H]`) with column-sum-zero `A(t)` on `[0, H]`,
then total mass `∑ k, x t k = ∑ k, x 0 k` is identically conserved. -/
theorem meanField_mass_conservation
    (A : ℝ → Matrix D D ℝ) (x : ℝ → D → ℝ) {H : ℝ} (hH : 0 ≤ H)
    (hZ : ∀ t ∈ Set.Icc (0 : ℝ) H, ColSumZero (A t))
    (hode : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ k : D,
      HasDerivWithinAt (fun s => x s k) ((A t).mulVec (x t) k) (Set.Icc 0 H) t)
    {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) H) :
    ∑ k : D, x t k = ∑ k : D, x 0 k := by
  let S : ℝ → ℝ := fun s => ∑ k : D, x s k
  have hS_deriv : ∀ s ∈ Set.Icc (0 : ℝ) H, HasDerivWithinAt S 0 (Set.Icc 0 H) s := by
    intro s hs
    have hd := HasDerivWithinAt.sum fun k (_ : k ∈ Finset.univ) => hode s hs k
    have hS_eq : S = ∑ k : D, fun u => x u k := by ext u; simp [S]
    rw [hS_eq]
    convert hd using 1
    simp_rw [Matrix.mulVec, dotProduct]
    rw [Finset.sum_comm]
    refine (Finset.sum_eq_zero fun j _ => ?_).symm
    rw [← Finset.sum_mul, hZ s hs j, zero_mul]
  have hcont : ContinuousOn S (Set.Icc 0 H) :=
    fun s hs => (hS_deriv s hs).continuousWithinAt
  have hderiv0 : ∀ s ∈ interior (Set.Icc (0 : ℝ) H), deriv S s = 0 := by
    intro s hs
    exact ((hS_deriv s (interior_subset hs)).hasDerivAt
      (Filter.mem_of_superset (isOpen_interior.mem_nhds hs) interior_subset)).deriv
  have hdiff : DifferentiableOn ℝ S (interior (Set.Icc (0 : ℝ) H)) := fun s hs =>
    ((hS_deriv s (interior_subset hs)).hasDerivAt
      (Filter.mem_of_superset (isOpen_interior.mem_nhds hs) interior_subset)).differentiableAt.differentiableWithinAt
  have hanti : AntitoneOn S (Set.Icc 0 H) :=
    antitoneOn_of_deriv_nonpos (convex_Icc 0 H) hcont hdiff fun s hs => by rw [hderiv0 s hs]
  have hmono : MonotoneOn S (Set.Icc 0 H) :=
    monotoneOn_of_deriv_nonneg (convex_Icc 0 H) hcont hdiff fun s hs => by rw [hderiv0 s hs]
  exact le_antisymm (hanti ⟨le_rfl, hH⟩ ht ht.1) (hmono ⟨le_rfl, hH⟩ ht ht.1)

/-- **Proposition 5 (`prop:mean_field`, Part 1b — Global simplex invariance)**:
Any solution `x(t)` on `[0, H]` (`HasDerivWithinAt` on `Icc 0 H`) of `x'(t) = A(t) x(t)` with
Metzler, column-sum-zero, uniformly diagonally bounded `A(t)` (`-M_A ≤ A_{kk}(t)`) and initial
condition `x(0) ∈ Δ^{D-1}` satisfies `x(t) ∈ Δ^{D-1}` for all `t ∈ [0, H]`.
Proved unconditionally via the strict exponential Nagumo barrier `z_ε(t) = x(t) + ε e^{C t} 1`. -/
theorem meanField_simplex_invariance [DecidableEq D]
    (A : ℝ → Matrix D D ℝ) (x : ℝ → D → ℝ) {H M_A : ℝ}
    (hH : 0 ≤ H) (hMA : 0 ≤ M_A)
    (hM : ∀ t ∈ Set.Icc (0 : ℝ) H, IsMetzler (A t))
    (hZ : ∀ t ∈ Set.Icc (0 : ℝ) H, ColSumZero (A t))
    (hbdd : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ k : D, -M_A ≤ A t k k)
    (hode : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ k : D,
      HasDerivWithinAt (fun s => x s k) ((A t).mulVec (x t) k) (Set.Icc 0 H) t)
    (hx0 : InSimplex (x 0))
    {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) H) :
    InSimplex (x t) := by
  refine ⟨fun k => ?_, ?_⟩
  · by_contra hneg
    push Not at hneg
    let C : ℝ := (Fintype.card D : ℝ) * M_A + 1
    have hC_pos : 0 < C := by positivity
    let ε : ℝ := (-x t k) / (2 * Real.exp (C * t))
    have hε_pos : 0 < ε := div_pos (by linarith) (by positivity)
    let z : ℝ → D → ℝ := fun s j => x s j + ε * Real.exp (C * s)
    let B : Set ℝ := {s ∈ Set.Icc (0 : ℝ) H | ∃ j : D, z s j ≤ 0}
    have ht_in_B : t ∈ B := by
      refine ⟨ht, k, ?_⟩
      simp only [z, ε]
      have hexp : Real.exp (C * t) ≠ 0 := (Real.exp_pos _).ne'
      have hcalc : x t k + (-x t k) / (2 * Real.exp (C * t)) * Real.exp (C * t) = x t k / 2 := by
        field_simp [hexp]; ring
      linarith
    have hB_closed : IsClosed B := by
      have heq : B = ⋃ j : D, (Set.Icc (0 : ℝ) H ∩ {s : ℝ | z s j ≤ 0}) := by ext s; simp [B]
      rw [heq]
      refine isClosed_iUnion_of_finite fun j => ?_
      have hcont_j : ContinuousOn (fun s => z s j) (Set.Icc 0 H) := fun s hs =>
        (hode s hs j).continuousWithinAt.add
          (continuous_const.mul (Real.continuous_exp.comp (continuous_const.mul continuous_id))).continuousWithinAt
      exact hcont_j.preimage_isClosed_of_isClosed isClosed_Icc (isClosed_Iic (a := (0 : ℝ)))
    have hB_bdd : BddBelow B := ⟨0, fun s hs => hs.1.1⟩
    let t₀ : ℝ := sInf B
    have ht0_in_B : t₀ ∈ B := hB_closed.csInf_mem ⟨t, ht_in_B⟩ hB_bdd
    have ht0_pos : 0 < t₀ := by
      have hge0 : 0 ≤ t₀ := ht0_in_B.1.1
      have hne0 : t₀ ≠ 0 := by
        intro h0; rw [h0] at ht0_in_B
        obtain ⟨j, hj⟩ := ht0_in_B.2
        simp only [z, mul_zero, Real.exp_zero, mul_one] at hj
        linarith [hx0.1 j]
      exact lt_of_le_of_ne hge0 (Ne.symm hne0)
    have hz_pos_before : ∀ s ∈ Set.Ico (0 : ℝ) t₀, ∀ j : D, 0 < z s j := by
      intro s hs j
      by_contra hle; push Not at hle
      have hs_in_B : s ∈ B := ⟨⟨hs.1, le_trans hs.2.le ht0_in_B.1.2⟩, j, hle⟩
      exact not_lt.mpr (csInf_le hB_bdd hs_in_B) hs.2
    obtain ⟨j₀, hj0_le⟩ := ht0_in_B.2
    have hIoo_mem : Set.Ioo (0 : ℝ) t₀ ∈ nhdsWithin t₀ (Set.Iio t₀) := Ioo_mem_nhdsLT ht0_pos
    have hIoo_sub : Set.Ioo (0 : ℝ) t₀ ⊆ Set.Icc (0 : ℝ) H :=
      fun s hs => ⟨hs.1.le, le_trans hs.2.le ht0_in_B.1.2⟩
    have hz_nonneg_t0 : ∀ j : D, 0 ≤ z t₀ j := by
      intro j
      have hcont_w : ContinuousWithinAt (fun s => z s j) (Set.Icc 0 H) t₀ :=
        (hode t₀ ht0_in_B.1 j).continuousWithinAt.add
          (continuous_const.mul (Real.continuous_exp.comp (continuous_const.mul continuous_id))).continuousWithinAt
      have hlim : Tendsto (fun s => z s j) (nhdsWithin t₀ (Set.Ioo 0 t₀)) (nhds (z t₀ j)) :=
        hcont_w.mono hIoo_sub
      have hev : ∀ᶠ s in nhdsWithin t₀ (Set.Ioo 0 t₀), 0 ≤ z s j := by
        filter_upwards [self_mem_nhdsWithin] with s hs
        exact (hz_pos_before s ⟨hs.1.le, hs.2⟩ j).le
      have hnebot : (nhdsWithin t₀ (Set.Ioo (0 : ℝ) t₀)).NeBot := by
        rw [nhdsWithin_Ioo_eq_nhdsLT ht0_pos]; exact nhdsLT_neBot t₀
      exact ge_of_tendsto hlim hev
    have hj0_eq : z t₀ j₀ = 0 := le_antisymm hj0_le (hz_nonneg_t0 j₀)
    have hdz : HasDerivWithinAt (fun s => z s j₀)
        ((A t₀).mulVec (x t₀) j₀ + ε * C * Real.exp (C * t₀)) (Set.Icc 0 H) t₀ := by
      have h1 := hode t₀ ht0_in_B.1 j₀
      have h2 : HasDerivWithinAt (fun s => ε * Real.exp (C * s))
          (ε * C * Real.exp (C * t₀)) (Set.Icc 0 H) t₀ := by
        have ha : HasDerivAt (fun s => C * s) C t₀ := by simpa using (hasDerivAt_id t₀).const_mul C
        have hb := ha.exp.const_mul ε
        convert hb.hasDerivWithinAt using 1; ring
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
    have hslope_le : ∀ᶠ s in nhdsWithin t₀ (Set.Ioo (0 : ℝ) t₀),
        (s - t₀)⁻¹ * (z s j₀ - z t₀ j₀) ≤ 0 := by
      filter_upwards [self_mem_nhdsWithin] with s hs
      have h1 : 0 < z s j₀ := hz_pos_before s ⟨hs.1.le, hs.2⟩ j₀
      have h2 : s - t₀ < 0 := sub_neg.mpr hs.2
      rw [hj0_eq, sub_zero]
      exact mul_nonpos_of_nonpos_of_nonneg (inv_nonpos.mpr h2.le) h1.le
    have hlim_dz : Tendsto (fun s : ℝ => (s - t₀)⁻¹ * (z s j₀ - z t₀ j₀))
        (nhdsWithin t₀ (Set.Ioo (0 : ℝ) t₀))
        (nhds ((A t₀).mulVec (x t₀) j₀ + ε * C * Real.exp (C * t₀))) := by
      have hsub_ne : Set.Ioo (0 : ℝ) t₀ ⊆ Set.Icc (0 : ℝ) H \ {t₀} :=
        fun s hs => ⟨hIoo_sub hs, ne_of_lt hs.2⟩
      exact ((hasDerivWithinAt_iff_tendsto_slope.mp hdz).mono_left
        (nhdsWithin_mono t₀ hsub_ne)).congr fun s => by simp [slope_def_field, div_eq_inv_mul]
    have hnebot : (nhdsWithin t₀ (Set.Ioo (0 : ℝ) t₀)).NeBot := by
      rw [nhdsWithin_Ioo_eq_nhdsLT ht0_pos]; exact nhdsLT_neBot t₀
    have hdz_le : (A t₀).mulVec (x t₀) j₀ + ε * C * Real.exp (C * t₀) ≤ 0 :=
      le_of_tendsto hlim_dz hslope_le
    linarith
  · rw [meanField_mass_conservation A x hH hZ hode ht, hx0.2]

/-- **Proposition 5 (`prop:mean_field`, Part 1c — Localized ODE uniqueness on an invariant set `S`)**:
If `F(x, t)` is `L_H`-Lipschitz in `x` on a subset `S ⊆ E` uniformly for `t ∈ [0, H]`, then any
two solutions `x₁, x₂` remaining in `S` on `[0, H]` (`HasDerivWithinAt` on `Icc 0 H`) with
`x₁ 0 = x₂ 0` agree identically on `[0, H]`. -/
theorem meanField_ode_unique
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {S : Set E} {F : E → ℝ → E} {x₁ x₂ : ℝ → E} {H L_H : ℝ}
    (hLip : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ u ∈ S, ∀ v ∈ S, ‖F u t - F v t‖ ≤ L_H * ‖u - v‖)
    (hmem1 : ∀ t ∈ Set.Icc (0 : ℝ) H, x₁ t ∈ S)
    (hmem2 : ∀ t ∈ Set.Icc (0 : ℝ) H, x₂ t ∈ S)
    (h1 : ∀ t ∈ Set.Icc (0 : ℝ) H, HasDerivWithinAt x₁ (F (x₁ t) t) (Set.Icc 0 H) t)
    (h2 : ∀ t ∈ Set.Icc (0 : ℝ) H, HasDerivWithinAt x₂ (F (x₂ t) t) (Set.Icc 0 H) t)
    (hinit : x₁ 0 = x₂ 0) :
    ∀ t ∈ Set.Icc (0 : ℝ) H, x₁ t = x₂ t := by
  intro t ht
  have hdiff : ∀ s ∈ Set.Ico (0 : ℝ) H,
      HasDerivWithinAt (fun u => x₁ u - x₂ u) (F (x₁ s) s - F (x₂ s) s) (Set.Ici s) s := by
    intro s hs
    have hsub := (h1 s ⟨hs.1, hs.2.le⟩).sub (h2 s ⟨hs.1, hs.2.le⟩)
    have hmem : Set.Ico s H ∈ nhdsWithin s (Set.Ici s) := Ico_mem_nhdsGE hs.2
    have hmono : Set.Ico s H ⊆ Set.Icc (0 : ℝ) H := fun u hu => ⟨le_trans hs.1 hu.1, hu.2.le⟩
    exact (hsub.mono hmono).mono_of_mem_nhdsWithin hmem
  have hcont : ContinuousOn (fun u => x₁ u - x₂ u) (Set.Icc 0 H) := fun s hs =>
    ((h1 s hs).sub (h2 s hs)).continuousWithinAt
  have h0 : ‖x₁ 0 - x₂ 0‖ ≤ 0 := by rw [hinit, sub_self, norm_zero]
  have hbound := norm_le_gronwallBound_of_norm_deriv_right_le (K := L_H) (δ := 0) (ε := 0)
    hcont hdiff h0
    (fun s hs => by
      have hs' : s ∈ Set.Icc (0 : ℝ) H := ⟨hs.1, hs.2.le⟩
      simpa using hLip s hs' (x₁ s) (hmem1 s hs') (x₂ s) (hmem2 s hs')) t ht
  rw [gronwallBound_ε0_δ0] at hbound
  exact sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm hbound (norm_nonneg _)))

/-- **Proposition 5 (`prop:mean_field`, Part 1d — Global existence, simplex invariance, and
uniqueness on `[0, H]`)**:
Given a column-stochastic observation aggregation matrix `C : Matrix V D ℝ` and a mean-field
generator `A : (V → ℝ) → ℝ → Matrix D D ℝ` that is Metzler, column-sum-zero, continuous in `t`,
uniformly bounded (`‖A p t‖_F ≤ M_op`), and uniformly Lipschitz in `p ∈ Δ^{V-1}` on `[0, H]`,
every initial state `x₀ ∈ Δ^{D-1}` admits a **unique** solution `x : ℝ → D → ℝ` of
`x'(t) = A(C x(t), t) x(t)` on `[0, H]` with `x(t) ∈ Δ^{D-1}` and `C x(t) ∈ Δ^{V-1}` for all
`t ∈ [0, H]`.

Proof: extends the vector field via the `1`-Lipschitz simplex projection `Π_Δ` (from
`simplexProj_exists_and_nonexpansive`) and `1`-Lipschitz radial ball projection `radialBallProj 2`,
obtains a global solution on `[0, H]` in one call to `IsPicardLindelof.exists_eq_forall_mem_Icc_hasDerivWithinAt₀`,
applies `meanField_simplex_invariance` to the positively-scaled Metzler generator to conclude
`x(t) ∈ Δ^{D-1}` (whence `‖x(t)‖₂ ≤ 1 ≤ 2` and `C x(t) ∈ Δ^{V-1}`, removing both projections),
and concludes uniqueness by `meanField_ode_unique`. -/
theorem meanField_global_existence_and_uniqueness
    {V : Type*} [Fintype V] [Nonempty V] [DecidableEq D]
    (C : Matrix V D ℝ) (hC : IsColStochastic C)
    (A : (V → ℝ) → ℝ → Matrix D D ℝ) {H M_A L_A : ℝ}
    (hH : 0 ≤ H) (hMA : 0 ≤ M_A) (hLA : 0 ≤ L_A)
    (hM : ∀ p, InSimplex p → ∀ t ∈ Set.Icc (0 : ℝ) H, IsMetzler (A p t))
    (hZ : ∀ p, InSimplex p → ∀ t ∈ Set.Icc (0 : ℝ) H, ColSumZero (A p t))
    (hcont : ∀ p, InSimplex p → ∀ i j : D, ContinuousOn (fun t => A p t i j) (Set.Icc 0 H))
    (hbdd : ∀ p, InSimplex p → ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ i j : D, |A p t i j| ≤ M_A)
    (hLip : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ p q, InSimplex p → InSimplex q → ∀ i j : D,
      |A p t i j - A q t i j| ≤ L_A * ‖WithLp.toLp 2 p - WithLp.toLp 2 q‖)
    (x₀ : D → ℝ) (hx₀ : InSimplex x₀) :
    ∃ x : ℝ → D → ℝ,
      x 0 = x₀ ∧
      (∀ t ∈ Set.Icc (0 : ℝ) H, InSimplex (x t) ∧ InSimplex (C.mulVec (x t))) ∧
      (∀ t ∈ Set.Icc (0 : ℝ) H, ∀ k : D,
        HasDerivWithinAt (fun s => x s k) ((A (C.mulVec (x t)) t).mulVec (x t) k) (Set.Icc 0 H) t) ∧
      (∀ y : ℝ → D → ℝ, y 0 = x₀ →
        (∀ t ∈ Set.Icc (0 : ℝ) H, InSimplex (y t)) →
        (∀ t ∈ Set.Icc (0 : ℝ) H, ∀ k : D,
          HasDerivWithinAt (fun s => y s k) ((A (C.mulVec (y t)) t).mulVec (y t) k) (Set.Icc 0 H) t) →
        ∀ t ∈ Set.Icc (0 : ℝ) H, y t = x t) := by
  -- Step 1: Obtain 1-Lipschitz projection `Π_Δ` onto `simplexSet V`
  obtain ⟨P_V, hPV_mem, hPV_fix, hPV_lip⟩ := simplexProj_exists_and_nonexpansive (V := V)
  have hPV_inSimplex : ∀ u : EuclideanSpace ℝ V, InSimplex (P_V u).ofLp := fun u => hPV_mem u
  -- Observation operator `C_lin : EuclideanSpace ℝ D → EuclideanSpace ℝ V` with Lipschitz bound `√(card V * card D)`
  let C_op : EuclideanSpace ℝ D → EuclideanSpace ℝ V := fun u => WithLp.toLp 2 (C.mulVec u.ofLp)
  have hC_lip : ∀ u v : EuclideanSpace ℝ D,
      ‖C_op u - C_op v‖ ≤ (Fintype.card D : ℝ) * ‖u - v‖ := by
    intro u v
    have hcomp : ∀ i : V, |C_op u i - C_op v i| ≤ ∑ j : D, C i j * |u j - v j| := by
      intro i
      have hsub : C_op u i - C_op v i = C.mulVec (u.ofLp - v.ofLp) i := by
        change C.mulVec u.ofLp i - C.mulVec v.ofLp i = _
        rw [Matrix.mulVec_sub]; rfl
      rw [hsub]
      calc |∑ j : D, C i j * (u.ofLp - v.ofLp) j|
          ≤ ∑ j : D, |C i j * (u.ofLp - v.ofLp) j| := Finset.abs_sum_le_sum_abs _ _
        _ = ∑ j : D, C i j * |u j - v j| := by
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [abs_mul, abs_of_nonneg (hC.1 i j)]; rfl
    have hsum_abs : ∑ i : V, |C_op u i - C_op v i| ≤ ∑ j : D, |u j - v j| := by
      calc ∑ i : V, |C_op u i - C_op v i|
          ≤ ∑ i : V, ∑ j : D, C i j * |u j - v j| := Finset.sum_le_sum fun i _ => hcomp i
        _ = ∑ j : D, (∑ i : V, C i j) * |u j - v j| := by
            rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun j _ => by rw [Finset.sum_mul]
        _ = ∑ j : D, |u j - v j| := by refine Finset.sum_congr rfl fun j _ => by rw [hC.2 j, one_mul]
    have hcoord_le : ∀ j : D, |u j - v j| ≤ ‖u - v‖ := fun j => by
      simpa [Real.norm_eq_abs] using PiLp.norm_apply_le (u - v) j
    have h2le1 : ‖C_op u - C_op v‖ ≤ ∑ i : V, |C_op u i - C_op v i| := by
      rw [EuclideanSpace.norm_eq]
      have hsq : ∑ i : V, ‖(C_op u - C_op v) i‖ ^ 2 ≤ (∑ i : V, |C_op u i - C_op v i|) ^ 2 := by
        have h1 : ∀ i : V, ‖(C_op u - C_op v) i‖ = |C_op u i - C_op v i| :=
          fun i => by simp [Real.norm_eq_abs]
        simp_rw [h1]
        exact Finset.sum_sq_le_sq_sum_of_nonneg fun i _ => abs_nonneg _
      exact Real.sqrt_le_iff.mpr ⟨Finset.sum_nonneg fun _ _ => abs_nonneg _, hsq⟩
    calc ‖C_op u - C_op v‖ ≤ ∑ j : D, |u j - v j| := h2le1.trans hsum_abs
      _ ≤ ∑ _j : D, ‖u - v‖ := Finset.sum_le_sum fun j _ => hcoord_le j
      _ = (Fintype.card D : ℝ) * ‖u - v‖ := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  -- Define modified vector field `F_mod(t, u) = A(P_V(C_op u), t) * (radialBallProj 2 u)`
  let pOf : EuclideanSpace ℝ D → (V → ℝ) := fun u => (P_V (C_op u)).ofLp
  let F_mod : ℝ → EuclideanSpace ℝ D → EuclideanSpace ℝ D :=
    fun t u => WithLp.toLp 2 ((A (pOf u) t).mulVec (radialBallProj (2 : ℝ) u).ofLp)
  have ⟨hB_scale, hB_norm, hB_fix, hB_lip⟩ :=
    radialBallProj_props (E := EuclideanSpace ℝ D) (R := 2) (by norm_num)
  -- Helper: matrix-vector L2 norm bound `‖M v‖₂ ≤ (card D) * B * ‖v‖₂` from `|M i j| ≤ B`
  have hmat_bound : ∀ (M : Matrix D D ℝ) (B : ℝ), 0 ≤ B → (∀ i j, |M i j| ≤ B) →
      ∀ v : EuclideanSpace ℝ D, ‖WithLp.toLp 2 (M.mulVec v.ofLp)‖ ≤ (Fintype.card D : ℝ) * B * ‖v‖ := by
    intro M B hB hMB v
    rw [EuclideanSpace.norm_eq]
    have hrow_sq : ∀ i : D, (M.mulVec v.ofLp i) ^ 2 ≤ (Fintype.card D : ℝ) * B ^ 2 * ‖v‖ ^ 2 := by
      intro i
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j : D => M i j) (fun j : D => v.ofLp j)
      have hM_sq : ∑ j : D, (M i j) ^ 2 ≤ (Fintype.card D : ℝ) * B ^ 2 := by
        calc ∑ j : D, (M i j) ^ 2
            ≤ ∑ _j : D, B ^ 2 := Finset.sum_le_sum fun j _ => by
                rw [← sq_abs (M i j)]; nlinarith [hMB i j, abs_nonneg (M i j)]
          _ = (Fintype.card D : ℝ) * B ^ 2 := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      have hv_sq : ∑ j : D, (v.ofLp j) ^ 2 = ‖v‖ ^ 2 := by
        rw [EuclideanSpace.norm_eq, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
        refine Finset.sum_congr rfl fun j _ => by rw [Real.norm_eq_abs, sq_abs]
      rw [hv_sq] at hcs
      have h1 : (M.mulVec v.ofLp i) ^ 2 ≤ (∑ j : D, (M i j) ^ 2) * ‖v‖ ^ 2 := hcs
      nlinarith [sq_nonneg ‖v‖]
    have hsum_sq : ∑ i : D, ‖M.mulVec v.ofLp i‖ ^ 2 ≤ ((Fintype.card D : ℝ) * B * ‖v‖) ^ 2 := by
      calc ∑ i : D, ‖M.mulVec v.ofLp i‖ ^ 2
          = ∑ i : D, (M.mulVec v.ofLp i) ^ 2 :=
              Finset.sum_congr rfl fun i _ => by rw [Real.norm_eq_abs, sq_abs]
        _ ≤ ∑ _i : D, (Fintype.card D : ℝ) * B ^ 2 * ‖v‖ ^ 2 := Finset.sum_le_sum fun i _ => hrow_sq i
        _ = ((Fintype.card D : ℝ) * B * ‖v‖) ^ 2 := by
              rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; ring
    exact Real.sqrt_le_iff.mpr ⟨by positivity, hsum_sq⟩
  -- Step 2: Verify `IsPicardLindelof` for `F_mod` on the ENTIRE interval `[0, H]`!
  let L_val : ℝ := 2 * (Fintype.card D : ℝ) * M_A
  let K_val : ℝ := 2 * (Fintype.card D : ℝ) ^ 2 * L_A + (Fintype.card D : ℝ) * M_A
  let L_nn : ℝ≥0 := ⟨L_val, by dsimp [L_val]; positivity⟩
  let K_nn : ℝ≥0 := ⟨K_val, by dsimp [K_val]; positivity⟩
  let a_nn : ℝ≥0 := ⟨L_val * H + 1, by dsimp [L_val]; positivity⟩
  let x₀_euc : EuclideanSpace ℝ D := WithLp.toLp 2 x₀
  -- Global Lipschitz bound for `F_mod` on ALL of `EuclideanSpace ℝ D`
  have hF_mod_lip : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ u v : EuclideanSpace ℝ D,
      ‖F_mod t u - F_mod t v‖ ≤ K_val * ‖u - v‖ := by
    intro t ht u v
    let bu := radialBallProj (2 : ℝ) u
    let bv := radialBallProj (2 : ℝ) v
    have hdecomp : F_mod t u - F_mod t v =
        WithLp.toLp 2 ((A (pOf u) t - A (pOf v) t).mulVec bu.ofLp) +
        WithLp.toLp 2 ((A (pOf v) t).mulVec (bu - bv).ofLp) := by
      ext k
      simp only [F_mod, bu, bv]
      change (A (pOf u) t *ᵥ (radialBallProj (2 : ℝ) u).ofLp) k -
          (A (pOf v) t *ᵥ (radialBallProj (2 : ℝ) v).ofLp) k =
        ((A (pOf u) t - A (pOf v) t) *ᵥ (radialBallProj (2 : ℝ) u).ofLp) k +
          (A (pOf v) t *ᵥ ((radialBallProj (2 : ℝ) u).ofLp - (radialBallProj (2 : ℝ) v).ofLp)) k
      rw [Matrix.sub_mulVec, Matrix.mulVec_sub]
      simp only [Pi.sub_apply]
      ring
    have hterm1 : ‖WithLp.toLp 2 ((A (pOf u) t - A (pOf v) t).mulVec bu.ofLp)‖ ≤
        2 * (Fintype.card D : ℝ) ^ 2 * L_A * ‖u - v‖ := by
      have hB1 : ∀ i j, |(A (pOf u) t - A (pOf v) t) i j| ≤
          L_A * ((Fintype.card D : ℝ) * ‖u - v‖) := by
        intro i j
        have h1 := hLip t ht (pOf u) (pOf v) (hPV_inSimplex _) (hPV_inSimplex _) i j
        have h2 : ‖WithLp.toLp 2 (pOf u) - WithLp.toLp 2 (pOf v)‖ =
            ‖P_V (C_op u) - P_V (C_op v)‖ := rfl
        rw [h2] at h1
        have h3 : ‖P_V (C_op u) - P_V (C_op v)‖ ≤ ‖C_op u - C_op v‖ := by
          simpa [dist_eq_norm] using hPV_lip.dist_le_mul (C_op u) (C_op v)
        have h4 := h3.trans (hC_lip u v)
        calc |(A (pOf u) t - A (pOf v) t) i j|
            ≤ L_A * ‖P_V (C_op u) - P_V (C_op v)‖ := h1
          _ ≤ L_A * ((Fintype.card D : ℝ) * ‖u - v‖) := mul_le_mul_of_nonneg_left h4 hLA
      have hb := hmat_bound (A (pOf u) t - A (pOf v) t)
        (L_A * ((Fintype.card D : ℝ) * ‖u - v‖)) (by positivity) hB1 bu
      have hbu : ‖bu‖ ≤ 2 := hB_norm u
      calc ‖WithLp.toLp 2 ((A (pOf u) t - A (pOf v) t).mulVec bu.ofLp)‖
          ≤ (Fintype.card D : ℝ) * (L_A * ((Fintype.card D : ℝ) * ‖u - v‖)) * ‖bu‖ := hb
        _ ≤ (Fintype.card D : ℝ) * (L_A * ((Fintype.card D : ℝ) * ‖u - v‖)) * 2 :=
            mul_le_mul_of_nonneg_left hbu (by positivity)
        _ = 2 * (Fintype.card D : ℝ) ^ 2 * L_A * ‖u - v‖ := by ring
    have hterm2 : ‖WithLp.toLp 2 ((A (pOf v) t).mulVec (bu - bv).ofLp)‖ ≤
        (Fintype.card D : ℝ) * M_A * ‖u - v‖ := by
      have hb := hmat_bound (A (pOf v) t) M_A hMA (hbdd (pOf v) (hPV_inSimplex _) t ht) (bu - bv)
      have hlipB : ‖bu - bv‖ ≤ ‖u - v‖ := by
        simpa [dist_eq_norm, bu, bv] using hB_lip.dist_le_mul u v
      exact hb.trans (mul_le_mul_of_nonneg_left hlipB (by positivity))
    calc ‖F_mod t u - F_mod t v‖
        ≤ ‖WithLp.toLp 2 ((A (pOf u) t - A (pOf v) t).mulVec bu.ofLp)‖ +
          ‖WithLp.toLp 2 ((A (pOf v) t).mulVec (bu - bv).ofLp)‖ := by
            rw [hdecomp]; exact norm_add_le _ _
      _ ≤ 2 * (Fintype.card D : ℝ) ^ 2 * L_A * ‖u - v‖ + (Fintype.card D : ℝ) * M_A * ‖u - v‖ :=
          add_le_add hterm1 hterm2
      _ = K_val * ‖u - v‖ := by dsimp [K_val]; ring
  have hPL : IsPicardLindelof F_mod (⟨0, ⟨le_rfl, hH⟩⟩ : Set.Icc (0 : ℝ) H) x₀_euc a_nn 0 L_nn K_nn := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro t ht
      refine LipschitzOnWith.of_dist_le_mul fun u _ v _ => ?_
      simpa [dist_eq_norm, K_nn] using hF_mod_lip t ht u v
    · intro u _
      have hpi : ContinuousOn (fun t i => ∑ j : D, A (pOf u) t i j * (radialBallProj (2 : ℝ) u).ofLp j)
          (Set.Icc 0 H) := continuousOn_pi.mpr fun i =>
        continuousOn_finsetSum _ fun j _ =>
          (hcont (pOf u) (hPV_inSimplex _) i j).mul continuousOn_const
      exact (EuclideanSpace.equiv D ℝ).symm.continuous.comp_continuousOn hpi
    · intro t ht u _
      have hb := hmat_bound (A (pOf u) t) M_A hMA (hbdd (pOf u) (hPV_inSimplex _) t ht)
        (radialBallProj (2 : ℝ) u)
      have hbu : ‖radialBallProj (2 : ℝ) u‖ ≤ 2 := hB_norm u
      calc ‖F_mod t u‖
          ≤ (Fintype.card D : ℝ) * M_A * ‖radialBallProj (2 : ℝ) u‖ := hb
        _ ≤ (Fintype.card D : ℝ) * M_A * 2 := mul_le_mul_of_nonneg_left hbu (by positivity)
        _ = (L_nn : ℝ) := by
            change (Fintype.card D : ℝ) * M_A * 2 = 2 * (Fintype.card D : ℝ) * M_A
            ring
    · change (L_val : ℝ) * max (H - (0 : ℝ)) ((0 : ℝ) - 0) ≤ (L_val * H + 1) - 0
      rw [sub_zero, sub_self, max_eq_left hH]
      linarith
  -- Step 3: Apply Picard–Lindelöf to obtain global solution `α : ℝ → EuclideanSpace ℝ D` on `[0, H]`
  obtain ⟨α, hα0, hα_ode⟩ := hPL.exists_eq_forall_mem_Icc_hasDerivWithinAt₀
  let x : ℝ → D → ℝ := fun t k => α t k
  have hx0_eq : x 0 = x₀ := by ext k; simp [x, hα0, x₀_euc]
  -- Step 4: Observe `F_mod t (α t) = (scale t • A(pOf(α t), t)) * (x t)` with `scale t ∈ (0, 1]`,
  -- so `meanField_simplex_invariance` applies directly and forces `x t ∈ Δ^{D-1}`!
  let scale : ℝ → ℝ := fun t => 2 / max 2 ‖α t‖
  let A_eff : ℝ → Matrix D D ℝ := fun t => scale t • A (pOf (α t)) t
  have hx_ode_eff : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ k : D,
      HasDerivWithinAt (fun s => x s k) ((A_eff t).mulVec (x t) k) (Set.Icc 0 H) t := by
    intro t ht k
    have hk := (EuclideanSpace.proj k).hasFDerivAt.comp_hasDerivWithinAt t (hα_ode t ht)
    convert hk using 1
    change ∑ j : D, (scale t * A (pOf (α t)) t k j) * α t j =
      ∑ j : D, A (pOf (α t)) t k j * (scale t * α t j)
    refine Finset.sum_congr rfl fun j _ => by ring
  have hx_simplex : ∀ t ∈ Set.Icc (0 : ℝ) H, InSimplex (x t) := by
    intro t ht
    refine meanField_simplex_invariance A_eff x hH hMA ?_ ?_ ?_ hx_ode_eff (by rw [hx0_eq]; exact hx₀) ht
    · intro s hs i j hij
      exact mul_nonneg (hB_scale (α s)).1.le (hM _ (hPV_inSimplex _) s hs i j hij)
    · intro s hs j
      simp only [A_eff, Matrix.smul_apply, smul_eq_mul, ← Finset.mul_sum]
      rw [hZ _ (hPV_inSimplex _) s hs j, mul_zero]
    · intro s hs k
      simp only [A_eff, Matrix.smul_apply, smul_eq_mul]
      have h1 : -M_A ≤ A (pOf (α s)) s k k := (abs_le.mp (hbdd _ (hPV_inSimplex _) s hs k k)).1
      have hsc_pos := (hB_scale (α s)).1
      have hsc_le1 := (hB_scale (α s)).2
      nlinarith
  have hCx_simplex : ∀ p : D → ℝ, InSimplex p → InSimplex (C.mulVec p) := by
    intro p hp
    refine ⟨fun i => Finset.sum_nonneg fun j _ => mul_nonneg (hC.1 i j) (hp.1 j), ?_⟩
    calc ∑ i : V, ∑ j : D, C i j * p j
        = ∑ j : D, (∑ i : V, C i j) * p j := by
            rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun j _ => by rw [Finset.sum_mul]
      _ = ∑ j : D, p j := Finset.sum_congr rfl fun j _ => by rw [hC.2 j, one_mul]
      _ = 1 := hp.2
  -- Step 5: Since `x t ∈ Δ^{D-1}`, `‖α t‖ ≤ 1 ≤ 2` and `C_op (α t) ∈ Δ^{V-1}`, so projections vanish!
  have hremove_proj : ∀ t ∈ Set.Icc (0 : ℝ) H,
      scale t = 1 ∧ pOf (α t) = C.mulVec (x t) := by
    intro t ht
    have hα_norm : ‖α t‖ ≤ 1 := norm_le_one_of_mem_simplexSet (hx_simplex t ht)
    have hsc1 : scale t = 1 := by
      dsimp [scale]; rw [max_eq_left (by linarith : ‖α t‖ ≤ 2)]; norm_num
    have hp_eq : pOf (α t) = C.mulVec (x t) := by
      have hmem : C_op (α t) ∈ simplexSet V := hCx_simplex (x t) (hx_simplex t ht)
      dsimp [pOf]; rw [hPV_fix (C_op (α t)) hmem]
    exact ⟨hsc1, hp_eq⟩
  have hx_ode_true : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ k : D,
      HasDerivWithinAt (fun s => x s k) ((A (C.mulVec (x t)) t).mulVec (x t) k) (Set.Icc 0 H) t := by
    intro t ht k
    obtain ⟨hsc1, hp_eq⟩ := hremove_proj t ht
    have h := hx_ode_eff t ht k
    simpa [A_eff, hsc1, hp_eq] using h
  -- Step 6: Uniqueness via localized `meanField_ode_unique` on `S = simplexSet D`
  refine ⟨x, hx0_eq, fun t ht => ⟨hx_simplex t ht, hCx_simplex (x t) (hx_simplex t ht)⟩,
    hx_ode_true, ?_⟩
  intro y hy0 hy_simp hy_ode t ht
  let F_true : EuclideanSpace ℝ D → ℝ → EuclideanSpace ℝ D :=
    fun u s => WithLp.toLp 2 ((A (C.mulVec u.ofLp) s).mulVec u.ofLp)
  have hF_lip : ∀ s ∈ Set.Icc (0 : ℝ) H, ∀ u ∈ simplexSet D, ∀ v ∈ simplexSet D,
      ‖F_true u s - F_true v s‖ ≤ (K_nn : ℝ) * ‖u - v‖ := by
    intro s hs u hu v hv
    have hu_mod : F_true u s = F_mod s u := by
      have h1 : radialBallProj (2 : ℝ) u = u := hB_fix u (le_trans (norm_le_one_of_mem_simplexSet hu) (by norm_num))
      have h2 : pOf u = C.mulVec u.ofLp := by
        dsimp [pOf]; rw [hPV_fix (C_op u) (hCx_simplex u.ofLp hu)]
      simp [F_true, F_mod, h1, h2]
    have hv_mod : F_true v s = F_mod s v := by
      have h1 : radialBallProj (2 : ℝ) v = v := hB_fix v (le_trans (norm_le_one_of_mem_simplexSet hv) (by norm_num))
      have h2 : pOf v = C.mulVec v.ofLp := by
        dsimp [pOf]; rw [hPV_fix (C_op v) (hCx_simplex v.ofLp hv)]
      simp [F_true, F_mod, h1, h2]
    rw [hu_mod, hv_mod]
    simpa [K_nn] using hF_mod_lip s hs u v
  let y_euc : ℝ → EuclideanSpace ℝ D := fun s => WithLp.toLp 2 (y s)
  let x_euc : ℝ → EuclideanSpace ℝ D := fun s => WithLp.toLp 2 (x s)
  have huniq := meanField_ode_unique (S := simplexSet D) (F := F_true) (L_H := (K_nn : ℝ))
    hF_lip
    (fun s hs => hy_simp s hs)
    (fun s hs => hx_simplex s hs)
    (fun s hs => by
      have hpi : HasDerivWithinAt (fun u k => y u k) (fun k => (A (C.mulVec (y s)) s).mulVec (y s) k)
          (Set.Icc 0 H) s := hasDerivWithinAt_pi.mpr fun k => hy_ode s hs k
      exact (EuclideanSpace.equiv D ℝ).symm.hasFDerivAt.comp_hasDerivWithinAt s hpi)
    (fun s hs => by
      have hpi : HasDerivWithinAt (fun u k => x u k) (fun k => (A (C.mulVec (x s)) s).mulVec (x s) k)
          (Set.Icc 0 H) s := hasDerivWithinAt_pi.mpr fun k => hx_ode_true s hs k
      exact (EuclideanSpace.equiv D ℝ).symm.hasFDerivAt.comp_hasDerivWithinAt s hpi)
    (by
      ext k
      have h0 := congrFun (hy0.trans hx0_eq.symm) k
      exact h0) t ht
  ext k
  exact congrFun (congrArg WithLp.ofLp huniq) k

end MeanFieldPositivityAndWellPosedness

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
    _ = ∑ j : D, (∑ i : V, C i j) * |v j| :=
        Finset.sum_congr rfl fun j _ => by rw [Finset.sum_mul]
    _ = ∑ j : D, |v j| :=
        Finset.sum_congr rfl fun j _ => by rw [hC.2 j, one_mul]

/-- **Proposition 5 (`prop:mean_field`, Part 2a — Measurable bounded-integrable integral Grönwall
bound for càdlàg/pure-jump CTMC paths)**:
If `e : ℝ → ℝ` is bounded (`∀ t ∈ [0, H], e t ≤ M`) and `IntegrableOn e (Set.Icc 0 H) volume`
(requiring NO continuity, hence applying directly to pure-jump CTMC paths!) and satisfies
`e(t) ≤ η + L ∫₀ᵗ e(u) du` for all `t ∈ [0, H]` (`L ≥ 0`), then `e(t) ≤ η exp(L t)` for every
`t ∈ [0, H]`. Proved via `k`-fold Picard iteration. -/
theorem integral_gronwall_bound {e : ℝ → ℝ} {η L H M : ℝ}
    (hL : 0 ≤ L) (hM : ∀ t ∈ Set.Icc (0 : ℝ) H, e t ≤ M)
    (he_int : IntegrableOn e (Set.Icc 0 H) volume)
    (hineq : ∀ t ∈ Set.Icc (0 : ℝ) H, e t ≤ η + L * ∫ u in (0 : ℝ)..t, e u) :
    ∀ t ∈ Set.Icc (0 : ℝ) H, e t ≤ η * Real.exp (L * t) := by
  have hint_sub : ∀ t ∈ Set.Icc (0 : ℝ) H, IntervalIntegrable e volume 0 t := by
    intro t ht
    rw [intervalIntegrable_iff_integrableOn_Ioc_of_le ht.1]
    exact he_int.mono_set fun u hu => ⟨hu.1.le, le_trans hu.2 ht.2⟩
  -- Key Picard iteration lemma: for every `k : ℕ` and `t ∈ [0, H]`,
  -- `e t ≤ η * (∑ j ∈ range k, (L * t)^j / j!) + M * (L * t)^k / k!`
  have hiter : ∀ k : ℕ, ∀ t ∈ Set.Icc (0 : ℝ) H,
      e t ≤ η * (∑ j ∈ Finset.range k, (L * t) ^ j / (j.factorial : ℝ)) +
            M * (L * t) ^ k / (k.factorial : ℝ) := by
    intro k
    induction k with
    | zero =>
      intro t ht; simp [hM t ht]
    | succ k ih =>
      intro t ht
      have hpow_int : ∀ j : ℕ,
          ∫ u in (0 : ℝ)..t, (L * u) ^ j / (j.factorial : ℝ) =
            (L ^ j / (j.factorial : ℝ)) * (t ^ (j + 1) / ((j + 1 : ℕ) : ℝ)) := by
        intro j
        have h1 : (fun u : ℝ => (L * u) ^ j / (j.factorial : ℝ)) =
            fun u : ℝ => (L ^ j / (j.factorial : ℝ)) * u ^ j := by
          ext u; rw [mul_pow]; ring
        rw [h1, intervalIntegral.integral_const_mul, integral_pow, zero_pow (Nat.succ_ne_zero j), sub_zero]
        push_cast; rfl
      have hcont1 : Continuous (fun u : ℝ => η * ∑ j ∈ Finset.range k, (L * u) ^ j / (j.factorial : ℝ)) := by
        fun_prop
      have hcont2 : Continuous (fun u : ℝ => M * (L * u) ^ k / (k.factorial : ℝ)) := by
        fun_prop
      have hsum_int :
          L * ∫ u in (0 : ℝ)..t,
            (η * (∑ j ∈ Finset.range k, (L * u) ^ j / (j.factorial : ℝ)) +
             M * (L * u) ^ k / (k.factorial : ℝ)) =
          η * (∑ j ∈ Finset.range k, (L * t) ^ (j + 1) / ((j + 1).factorial : ℝ)) +
          M * (L * t) ^ (k + 1) / ((k + 1).factorial : ℝ) := by
        rw [intervalIntegral.integral_add (hcont1.intervalIntegrable 0 t) (hcont2.intervalIntegrable 0 t)]
        rw [intervalIntegral.integral_const_mul,
          intervalIntegral.integral_finsetSum (fun j _ =>
            (by fun_prop : Continuous (fun u : ℝ => (L * u) ^ j / (j.factorial : ℝ))).intervalIntegrable 0 t)]
        simp_rw [hpow_int]
        have hlast : ∫ u in (0 : ℝ)..t, M * (L * u) ^ k / (k.factorial : ℝ) =
            M * ((L ^ k / (k.factorial : ℝ)) * (t ^ (k + 1) / ((k + 1 : ℕ) : ℝ))) := by
          have h1 : (fun u : ℝ => M * (L * u) ^ k / (k.factorial : ℝ)) =
              fun u : ℝ => M * ((L * u) ^ k / (k.factorial : ℝ)) := by ext u; ring
          rw [h1, intervalIntegral.integral_const_mul, hpow_int]
        rw [hlast, mul_add]
        congr 1
        · rw [← mul_assoc, mul_comm L η, mul_assoc, Finset.mul_sum]
          congr 1
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Nat.factorial_succ, Nat.cast_mul, mul_pow, pow_succ', pow_succ]
          have hfac : (j.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero j)
          have hj1 : ((j + 1 : ℕ) : ℝ) ≠ 0 := by positivity
          field_simp [hfac, hj1]
        · rw [Nat.factorial_succ, Nat.cast_mul, mul_pow, pow_succ', pow_succ]
          have hfac : (k.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero k)
          have hk1 : ((k + 1 : ℕ) : ℝ) ≠ 0 := by positivity
          field_simp [hfac, hk1]
      have hmono : ∫ u in (0 : ℝ)..t, e u ≤
          ∫ u in (0 : ℝ)..t,
            (η * (∑ j ∈ Finset.range k, (L * u) ^ j / (j.factorial : ℝ)) +
             M * (L * u) ^ k / (k.factorial : ℝ)) := by
        refine intervalIntegral.integral_mono_on ht.1 (hint_sub t ht)
          ((hcont1.add hcont2).intervalIntegrable 0 t) fun u hu => ?_
        exact ih u ⟨hu.1, le_trans hu.2 ht.2⟩
      have hstep := hineq t ht
      have hmul := mul_le_mul_of_nonneg_left hmono hL
      rw [hsum_int] at hmul
      have hshift : η + η * (∑ j ∈ Finset.range k, (L * t) ^ (j + 1) / ((j + 1).factorial : ℝ)) =
          η * (∑ j ∈ Finset.range (k + 1), (L * t) ^ j / (j.factorial : ℝ)) := by
        rw [Finset.sum_range_succ']
        simp only [pow_zero, Nat.factorial_zero, Nat.cast_one, div_one]
        ring
      linarith
  intro t ht
  -- Pass `k → ∞`: `∑_{j < k} (L t)^j / j! → exp(L t)` and `(L t)^k / k! → 0`
  have hexp_hasSum : HasSum (fun k : ℕ => (L * t) ^ k / (k.factorial : ℝ)) (Real.exp (L * t)) := by
    rw [Real.exp_eq_exp_ℝ]
    exact NormedSpace.expSeries_div_hasSum_exp (L * t)
  have hexp_lim : Tendsto (fun k : ℕ => ∑ j ∈ Finset.range k, (L * t) ^ j / (j.factorial : ℝ))
      atTop (nhds (Real.exp (L * t))) := hexp_hasSum.tendsto_sum_nat
  have hrem_lim : Tendsto (fun k : ℕ => M * (L * t) ^ k / (k.factorial : ℝ)) atTop (nhds 0) := by
    have h0 := hexp_hasSum.summable.tendsto_atTop_zero
    simpa [mul_div_assoc] using h0.const_mul M
  have hrhs_lim : Tendsto (fun k : ℕ =>
      η * (∑ j ∈ Finset.range k, (L * t) ^ j / (j.factorial : ℝ)) +
      M * (L * t) ^ k / (k.factorial : ℝ)) atTop (nhds (η * Real.exp (L * t))) := by
    simpa using (hexp_lim.const_mul η).add hrem_lim
  exact ge_of_tendsto' hrhs_lim fun k => hiter k t ht

/-- **Proposition 5 (`prop:mean_field`, Part 2b — Pathwise Dynkin–Grönwall bound)**:
For any measurable bounded empirical trajectory `x̂ : ℝ → D → ℝ`, mean-field trajectory
`x : ℝ → D → ℝ`, and martingale remainder `M_mart : ℝ → D → ℝ` obeying the Dynkin integral
identity `x̂(t) - x(t) = (x̂(0) - x(0)) + ∫₀ᵗ (F(x̂(u), u) - F(x(u), u)) du + M_mart(t)` on `[0, H]`
with `L_H`-Lipschitz drift `F` in `ℓ₁`, wires `integral_gronwall_bound`, `l1_le_sqrt_card_mul_l2`,
and `colStochastic_l1_contraction` to prove for every `t ∈ [0, H]`:
`‖C x̂(t) - C x(t)‖₁ ≤ ‖x̂(t) - x(t)‖₁ ≤ e^{L_H H} (‖x̂(0) - x(0)‖₁ + √D_st * M_sup)`. -/
theorem dynkin_gronwall_bound
    {V D : Type*} [Fintype V] [Fintype D]
    {C : Matrix V D ℝ} (hC : IsColStochastic C)
    {xhat x M_mart : ℝ → D → ℝ} {F : (D → ℝ) → ℝ → D → ℝ}
    {H L_H M_bound M_sup : ℝ}
    (hH : 0 ≤ H) (hL : 0 ≤ L_H)
    (hInt_e : IntegrableOn (fun u => l1Norm (xhat u - x u)) (Set.Icc 0 H) volume)
    (hBdd_e : ∀ t ∈ Set.Icc (0 : ℝ) H, l1Norm (xhat t - x t) ≤ M_bound)
    (hInt_F : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ k : D,
      IntervalIntegrable (fun u => F (xhat u) u k - F (x u) u k) volume 0 t)
    (hLip : ∀ u ∈ Set.Icc (0 : ℝ) H, l1Norm (F (xhat u) u - F (x u) u) ≤ L_H * l1Norm (xhat u - x u))
    (hDynkin : ∀ t ∈ Set.Icc (0 : ℝ) H, ∀ k : D,
      xhat t k - x t k = (xhat 0 k - x 0 k) +
        (∫ u in (0 : ℝ)..t, (F (xhat u) u k - F (x u) u k)) + M_mart t k)
    (hM_sup : ∀ t ∈ Set.Icc (0 : ℝ) H, Real.sqrt (∑ k : D, (M_mart t k) ^ 2) ≤ M_sup) :
    ∀ t ∈ Set.Icc (0 : ℝ) H,
      l1Norm (C.mulVec (xhat t) - C.mulVec (x t)) ≤
        Real.exp (L_H * H) *
          (l1Norm (xhat 0 - x 0) + Real.sqrt (Fintype.card D : ℝ) * M_sup) := by
  let e : ℝ → ℝ := fun u => l1Norm (xhat u - x u)
  let η : ℝ := l1Norm (xhat 0 - x 0) + Real.sqrt (Fintype.card D : ℝ) * M_sup
  have hineq : ∀ t ∈ Set.Icc (0 : ℝ) H, e t ≤ η + L_H * ∫ u in (0 : ℝ)..t, e u := by
    intro t ht
    have hM_l1 : l1Norm (M_mart t) ≤ Real.sqrt (Fintype.card D : ℝ) * M_sup :=
      (l1_le_sqrt_card_mul_l2 (M_mart t)).trans
        (mul_le_mul_of_nonneg_left (hM_sup t ht) (Real.sqrt_nonneg _))
    have hstep1 : e t ≤ l1Norm (xhat 0 - x 0) +
        (∑ k : D, |∫ u in (0 : ℝ)..t, (F (xhat u) u k - F (x u) u k)|) + l1Norm (M_mart t) := by
      dsimp [e, l1Norm]
      calc ∑ k : D, |(xhat t - x t) k|
          = ∑ k : D, |(xhat 0 k - x 0 k) + (∫ u in (0 : ℝ)..t, (F (xhat u) u k - F (x u) u k)) + M_mart t k| :=
              Finset.sum_congr rfl fun k _ => congrArg abs (hDynkin t ht k)
        _ ≤ ∑ k : D, (|(xhat 0 - x 0) k| + |∫ u in (0 : ℝ)..t, (F (xhat u) u k - F (x u) u k)| + |M_mart t k|) := by
              refine Finset.sum_le_sum fun k _ => ?_
              have h1 := abs_add_le ((xhat 0 k - x 0 k) + ∫ u in (0 : ℝ)..t, (F (xhat u) u k - F (x u) u k)) (M_mart t k)
              have h2 := abs_add_le (xhat 0 k - x 0 k) (∫ u in (0 : ℝ)..t, (F (xhat u) u k - F (x u) u k))
              change _ ≤ |xhat 0 k - x 0 k| + |∫ u in (0 : ℝ)..t, (F (xhat u) u k - F (x u) u k)| + |M_mart t k|
              linarith
        _ = (∑ k : D, |(xhat 0 - x 0) k|) +
            (∑ k : D, |∫ u in (0 : ℝ)..t, (F (xhat u) u k - F (x u) u k)|) +
            (∑ k : D, |M_mart t k|) := by
              simp only [Finset.sum_add_distrib]
    have hstep2 : ∑ k : D, |∫ u in (0 : ℝ)..t, (F (xhat u) u k - F (x u) u k)| ≤
        L_H * ∫ u in (0 : ℝ)..t, e u := by
      have habs_int : ∀ k : D,
          |∫ u in (0 : ℝ)..t, (F (xhat u) u k - F (x u) u k)| ≤
          ∫ u in (0 : ℝ)..t, |F (xhat u) u k - F (x u) u k| := fun k => by
        simpa [Real.norm_eq_abs] using
          intervalIntegral.norm_integral_le_integral_norm ht.1 (f := fun u => F (xhat u) u k - F (x u) u k)
      have hint_abs : ∀ k : D, IntervalIntegrable (fun u => |F (xhat u) u k - F (x u) u k|) volume 0 t :=
        fun k => (hInt_F t ht k).abs
      calc ∑ k : D, |∫ u in (0 : ℝ)..t, (F (xhat u) u k - F (x u) u k)|
          ≤ ∑ k : D, ∫ u in (0 : ℝ)..t, |F (xhat u) u k - F (x u) u k| :=
              Finset.sum_le_sum fun k _ => habs_int k
        _ = ∫ u in (0 : ℝ)..t, ∑ k : D, |F (xhat u) u k - F (x u) u k| :=
              (intervalIntegral.integral_finsetSum fun k _ => hint_abs k).symm
        _ ≤ ∫ u in (0 : ℝ)..t, L_H * e u := by
              have hint_e_sub : IntervalIntegrable e volume 0 t := by
                rw [intervalIntegrable_iff_integrableOn_Ioc_of_le ht.1]
                exact hInt_e.mono_set fun u hu => ⟨hu.1.le, le_trans hu.2 ht.2⟩
              have hint_sum : IntervalIntegrable (fun u => ∑ k : D, |F (xhat u) u k - F (x u) u k|) volume 0 t := by
                have hfn : (fun u => ∑ k : D, |F (xhat u) u k - F (x u) u k|) =
                    ∑ k : D, fun u => |F (xhat u) u k - F (x u) u k| := by ext u; simp
                rw [hfn]
                exact IntervalIntegrable.sum Finset.univ fun k _ => hint_abs k
              refine intervalIntegral.integral_mono_on ht.1 hint_sum (hint_e_sub.const_mul L_H) fun u hu => ?_
              exact hLip u ⟨hu.1, le_trans hu.2 ht.2⟩
        _ = L_H * ∫ u in (0 : ℝ)..t, e u := intervalIntegral.integral_const_mul L_H _
    dsimp [η]; linarith
  have hgron := integral_gronwall_bound hL hBdd_e hInt_e hineq
  intro t ht
  have hC_sub : C.mulVec (xhat t) - C.mulVec (x t) = C.mulVec (xhat t - x t) :=
    (Matrix.mulVec_sub C (xhat t) (x t)).symm
  rw [hC_sub]
  have hη_nn : 0 ≤ η := by
    have h0 := hM_sup 0 ⟨le_rfl, hH⟩
    have hM_nn : 0 ≤ M_sup := le_trans (Real.sqrt_nonneg _) h0
    dsimp [η]; exact add_nonneg (l1Norm_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) hM_nn)
  have hexp_le : Real.exp (L_H * t) ≤ Real.exp (L_H * H) :=
    Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left ht.2 hL)
  calc l1Norm (C.mulVec (xhat t - x t))
      ≤ l1Norm (xhat t - x t) := colStochastic_l1_contraction hC _
    _ ≤ η * Real.exp (L_H * t) := hgron t ht
    _ ≤ η * Real.exp (L_H * H) := mul_le_mul_of_nonneg_left hexp_le hη_nn
    _ = Real.exp (L_H * H) * η := mul_comm _ _

/-- Standard stochastic boundedness in probability (`X_M = O_p(a_M)`):
for every `ε > 0`, there exists `K > 0` such that `ℙ(|X_M| > K · a_M) ≤ ε` for all `M ≥ 1`. -/
def IsBigOp {Ω : ℕ → Type*} [∀ M, MeasurableSpace (Ω M)]
    (μ : ∀ M, Measure (Ω M)) (X : ∀ M, Ω M → ℝ) (a : ℕ → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ K : ℝ, 0 < K ∧
    ∀ M : ℕ, 1 ≤ M → μ M {ω | K * a M < |X M ω|} ≤ ENNReal.ofReal ε

/-- **Proposition 5 (`prop:mean_field`, Part 2c — Explicit hydrodynamic `O_p(M_ag^{-1/2})`
convergence)**:
Combines `dynkin_gronwall_bound` (yielding pathwise `E_p M ω ≤ e^{L_H H} (E_0 M ω + √D_st M_sup M ω)`),
stochastic boundedness of the initial error `‖x̂_M(0) - x(0)‖₁ = O_p(M^{-1/2})`, and Doob's `L²`
maximal martingale bound `E[M_sup(M)²] ≤ 8 H A_max / M` (via Markov's inequality) to prove
`sup_{t ∈ [0, H]} ‖p̂_M(t) - p̄(t)‖₁ = O_p(M^{-1/2})`! -/
theorem prop_mean_field_hydrodynamic_rate
    {Ω : ℕ → Type*} [∀ M, MeasurableSpace (Ω M)]
    (μ : ∀ M, Measure (Ω M))
    (E_p E_0 M_sup : ∀ M, Ω M → ℝ)
    {L_H H D_st A_max : ℝ}
    (hH : 0 ≤ H) (hA_nn : 0 ≤ A_max)
    (hpath : ∀ M, 1 ≤ M → ∀ ω,
      0 ≤ E_p M ω ∧ E_p M ω ≤ Real.exp (L_H * H) * (E_0 M ω + Real.sqrt D_st * M_sup M ω))
    (hM_nn : ∀ M, 1 ≤ M → ∀ ω, 0 ≤ M_sup M ω)
    (hE0_Op : IsBigOp μ E_0 (fun M => (M : ℝ) ^ (-(1 / 2 : ℝ))))
    (hInt_Ms : ∀ M, 1 ≤ M → Integrable (fun ω => (M_sup M ω) ^ 2) (μ M))
    (hdoob : ∀ M, 1 ≤ M → ∫ ω, (M_sup M ω) ^ 2 ∂(μ M) ≤ 8 * H * A_max / (M : ℝ)) :
    IsBigOp μ E_p (fun M => (M : ℝ) ^ (-(1 / 2 : ℝ))) := by
  intro ε hε
  obtain ⟨K₀, hK₀_pos, hK₀⟩ := hE0_Op (ε / 2) (by linarith)
  let B : ℝ := Real.sqrt (16 * H * A_max / ε) + 1
  have hB_pos : 0 < B := by dsimp [B]; positivity
  let K : ℝ := Real.exp (L_H * H) * (K₀ + Real.sqrt D_st * B)
  have hK_pos : 0 < K := by dsimp [K]; positivity
  refine ⟨K, hK_pos, fun M hM => ?_⟩
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
  let aM : ℝ := (M : ℝ) ^ (-(1 / 2 : ℝ))
  have haM_pos : 0 < aM := Real.rpow_pos_of_pos hM_pos _
  have haM_sq : aM ^ 2 = 1 / (M : ℝ) := by
    dsimp [aM]
    rw [← Real.rpow_natCast, ← Real.rpow_mul hM_pos.le]
    norm_num
    rw [Real.rpow_neg_one]
  -- Event inclusion: `{|E_p| > K aM} ⊆ {|E_0| > K₀ aM} ∪ {M_sup > B aM}`
  have hsub : {ω | K * aM < |E_p M ω|} ⊆
      {ω | K₀ * aM < |E_0 M ω|} ∪ {ω | (B * aM) ^ 2 ≤ (M_sup M ω) ^ 2} := by
    intro ω hω
    simp only [Set.mem_setOf_eq, Set.mem_union] at hω ⊢
    by_contra hnot
    push Not at hnot
    obtain ⟨h1, h2⟩ := hnot
    have ⟨hEp_nn, hEp_le⟩ := hpath M hM ω
    have hE0_le : E_0 M ω ≤ K₀ * aM := (le_abs_self _).trans h1
    have hMs_le : M_sup M ω ≤ B * aM := by
      have hnn := hM_nn M hM ω
      have hBa_nn : 0 ≤ B * aM := mul_nonneg hB_pos.le haM_pos.le
      nlinarith
    have hexp_pos : 0 < Real.exp (L_H * H) := Real.exp_pos _
    have hcomb : E_p M ω ≤ K * aM := by
      calc E_p M ω
          ≤ Real.exp (L_H * H) * (E_0 M ω + Real.sqrt D_st * M_sup M ω) := hEp_le
        _ ≤ Real.exp (L_H * H) * (K₀ * aM + Real.sqrt D_st * (B * aM)) := by
            refine mul_le_mul_of_nonneg_left (add_le_add hE0_le ?_) hexp_pos.le
            exact mul_le_mul_of_nonneg_left hMs_le (Real.sqrt_nonneg _)
        _ = K * aM := by dsimp [K]; ring
    rw [abs_of_nonneg hEp_nn] at hω
    linarith
  -- Markov's inequality on `{ω | (B * aM)^2 ≤ (M_sup M ω)^2}` via `mul_meas_ge_le_lintegral₀`
  have hmarkov : μ M {ω | (B * aM) ^ 2 ≤ (M_sup M ω) ^ 2} ≤ ENNReal.ofReal (ε / 2) := by
    have hc_pos : 0 < (B * aM) ^ 2 := sq_pos_of_pos (mul_pos hB_pos haM_pos)
    have hset_eq : {ω | (B * aM) ^ 2 ≤ (M_sup M ω) ^ 2} =
        {ω | ENNReal.ofReal ((B * aM) ^ 2) ≤ ENNReal.ofReal ((M_sup M ω) ^ 2)} := by
      ext ω; simp [ENNReal.ofReal_le_ofReal_iff (sq_nonneg _)]
    have haemeas : AEMeasurable (fun ω => ENNReal.ofReal ((M_sup M ω) ^ 2)) (μ M) :=
      (hInt_Ms M hM).aemeasurable.ennreal_ofReal
    have hmk := mul_meas_ge_le_lintegral₀ haemeas (ENNReal.ofReal ((B * aM) ^ 2))
    rw [← hset_eq, ← ofReal_integral_eq_lintegral_ofReal (hInt_Ms M hM) (ae_of_all _ fun ω => sq_nonneg _)] at hmk
    have hmk_le : ENNReal.ofReal ((B * aM) ^ 2) * μ M {ω | (B * aM) ^ 2 ≤ (M_sup M ω) ^ 2} ≤
        ENNReal.ofReal (8 * H * A_max / (M : ℝ)) :=
      hmk.trans (ENNReal.ofReal_le_ofReal (hdoob M hM))
    have hc_ne0 : ENNReal.ofReal ((B * aM) ^ 2) ≠ 0 :=
      (ENNReal.ofReal_pos.mpr hc_pos).ne'
    have hc_ne_top : ENNReal.ofReal ((B * aM) ^ 2) ≠ ⊤ := ENNReal.ofReal_ne_top
    have hdiv : μ M {ω | (B * aM) ^ 2 ≤ (M_sup M ω) ^ 2} ≤
        ENNReal.ofReal (8 * H * A_max / (M : ℝ)) / ENNReal.ofReal ((B * aM) ^ 2) :=
      (ENNReal.le_div_iff_mul_le (Or.inl hc_ne0) (Or.inl hc_ne_top)).mpr (by rwa [mul_comm])
    rw [← ENNReal.ofReal_div_of_pos hc_pos] at hdiv
    refine hdiv.trans (ENNReal.ofReal_le_ofReal ?_)
    rw [mul_pow, haM_sq]
    have hB_sq : 16 * H * A_max / ε ≤ B ^ 2 := by
      have hsq_nn : 0 ≤ Real.sqrt (16 * H * A_max / ε) := Real.sqrt_nonneg _
      have hsq : Real.sqrt (16 * H * A_max / ε) ^ 2 = 16 * H * A_max / ε :=
        Real.sq_sqrt (by positivity)
      dsimp [B]; nlinarith
    have hratio : 8 * H * A_max / (M : ℝ) / (B ^ 2 * (1 / (M : ℝ))) = 8 * H * A_max / B ^ 2 := by
      field_simp [hM_pos.ne', (sq_pos_of_pos hB_pos).ne']
    rw [hratio, div_le_iff₀ (sq_pos_of_pos hB_pos)]
    have hε_ne : ε ≠ 0 := hε.ne'
    have h1 : 8 * H * A_max = (ε / 2) * (16 * H * A_max / ε) := by field_simp [hε_ne]; ring
    rw [h1]
    exact mul_le_mul_of_nonneg_left hB_sq (by linarith)
  calc
    μ M {ω | K * aM < |E_p M ω|}
      ≤ μ M ({ω | K₀ * aM < |E_0 M ω|} ∪ {ω | (B * aM) ^ 2 ≤ (M_sup M ω) ^ 2}) := measure_mono hsub
    _ ≤ μ M {ω | K₀ * aM < |E_0 M ω|} + μ M {ω | (B * aM) ^ 2 ≤ (M_sup M ω) ^ 2} :=
        measure_union_le _ _
    _ ≤ ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 2) := add_le_add (hK₀ M hM) hmarkov
    _ = ENNReal.ofReal ε := by
        rw [← ENNReal.ofReal_add (by linarith) (by linarith)]; congr 1; ring

end Part2HydrodynamicConvergence

end DRN
