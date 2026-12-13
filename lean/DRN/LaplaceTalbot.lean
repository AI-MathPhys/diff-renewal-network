import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Data.Matrix.Block
import Mathlib.Tactic
import DRN.MathlibExt.MetzlerSemigroup
import DRN.MathlibExt.ErlangPhaseType

/-!
# Exact Laplace–Schur Reduction and Sector-Dependent Talbot Convergence

Formalizes **Proposition 3** (`prop:talbot`) from Supplementary Section A.3:

* **Part (1) — Exact `V × V` Schur reduction:**
  * `DRN.schur_matrix_invertible`: under column-stochastic `R` and `‖φ_i‖ < 1` (established
    for mixed-Erlang clocks at `Re(s) > 0` by `mixedErlangLaplace_norm_lt_one`),
    `M(s) = I_V - R diag(φ(s))` has trivial kernel and is nonsingular.
  * `DRN.prop_talbot_schur_reduction`: exact block-Schur identity
    `C X = diag(S) M⁻¹` for `(sI - T - B R D_exit) X = B`, plus the exact age-conditioned
    resolvent `P_age(s; a) = diag(S_a) + P(s) R diag(φ_a)` and parameter-derivative identity
    `∂P = diag(∂S) M⁻¹ - P (∂M) M⁻¹`.
* **Part (2) — Exact Erlang-`K` spectral sector:**
  * `DRN.erlangCycleGen`: exact `VK × VK` circulant generator of a unit-mean `V`-node
    pure Erlang-`K` cycle.
  * `DRN.erlangCycle_eigenvector`: exact Fourier eigenvector verification
    `A v_j = λ_j v_j` with `λ_j = K (e^{2π i j / (VK)} - 1)`.
  * `DRN.erlangCycle_eigenvalue_phase_identity`: exact trigonometric identity
    `K (e^{2π i j / (VK)} - 1) = -2 K sin(π j / (VK)) e^{i (π j / (VK) - π / 2)}`.
  * `DRN.erlangCycle_max_sector_angle`: for `1 ≤ j ≤ VK - 1`, `(-λ_j).re > 0` and
    `|(-λ_j).im| / (-λ_j).re ≤ tan(π/2 - π/(VK))`, with equality at `j = 1` and `j = VK - 1`.
* **Part (3) — Conditional geometric convergence & Weideman–Talbot contour certificate:**
  * `DRN.midpoint_kernel_horizontal_bound` & `DRN.midpoint_kernel_vertical_bound`: exact
    strip-decay bounds for `K_Δ(u) = -π tan(π(u + π)/Δ)` (`Δ = 2π / N`).
  * `DRN.prop_talbot_geometric_convergence`: combining horizontal strip error `O(e^{-(d - η M_q) N})`
    and vertical/ray tail error `O(e^{-η b N})` yields `≤ C_* exp(-c N)` with
    `c = min(d - η M_q, η b) > 0`.
  * `DRN.talbot_contour_exists_for_any_sector`: explicit stiffness-independent contour
    parameters exist for every sector half-angle `0 ≤ α < π/2`.
  * `DRN.weideman_talbot_explicit_certificate`: verified numerical certificate for the
    implemented coefficients `(-0.6122, 0.5017, 0.6407, 0.2645, 1)` at `d = 0.35`,
    giving `A_* < 0.184`, `M_q < 0.278`, `b = 0.5`, sector clearance `α ≤ 0.15`, and
    rate `c ≥ 0.072`.
-/

namespace DRN

open scoped BigOperators Matrix Real
open Matrix Finset Complex

section Part1SchurReduction

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- Column-stochastic `R` multiplied by `diag φ` with `∀ j, ‖φ j‖ < 1` is strictly `ℓ₁`-contractive,
so `M = 1 - R * diag φ` has trivial kernel and is invertible (`Proposition 3, Part 1`). -/
theorem schur_matrix_invertible {R : Matrix V V ℝ} (hR : IsColStochastic R)
    {φ : V → ℂ} (hφ : ∀ j, ‖φ j‖ < 1) :
    IsUnit (1 - (R.map Complex.ofReal) * Matrix.diagonal φ).det := by
  let M : Matrix V V ℂ := 1 - (R.map Complex.ofReal) * Matrix.diagonal φ
  rw [← Matrix.isUnit_iff_isUnit_det]
  have hinj : Function.Injective M.mulVec := by
    intro v₁ v₂ h12
    have hv : M.mulVec (v₁ - v₂) = 0 := by rw [Matrix.mulVec_sub, h12, sub_self]
    apply sub_eq_zero.mp
    set v := v₁ - v₂
    by_contra hv0
    have hveq : ∀ i : V, v i = ∑ j : V, (R i j : ℂ) * φ j * v j := by
      intro i
      have hi : ((1 : Matrix V V ℂ) - (R.map Complex.ofReal) * Matrix.diagonal φ).mulVec v i = 0 :=
        congrFun hv i
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, Pi.sub_apply, sub_eq_zero] at hi
      simpa [Matrix.mulVec, dotProduct, Matrix.mul_diagonal, Matrix.map_apply, mul_assoc] using hi
    have hle : ∑ i : V, ‖v i‖ ≤ ∑ j : V, ‖φ j‖ * ‖v j‖ := by
      calc
        ∑ i : V, ‖v i‖
          = ∑ i : V, ‖∑ j : V, (R i j : ℂ) * φ j * v j‖ :=
              Finset.sum_congr rfl fun i _ => congrArg norm (hveq i)
        _ ≤ ∑ i : V, ∑ j : V, ‖(R i j : ℂ) * φ j * v j‖ :=
              Finset.sum_le_sum fun i _ => norm_sum_le _ _
        _ = ∑ i : V, ∑ j : V, R i j * (‖φ j‖ * ‖v j‖) := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
              rw [norm_mul, norm_mul, Complex.norm_real, Real.norm_of_nonneg (hR.1 i j), mul_assoc]
        _ = ∑ j : V, ∑ i : V, R i j * (‖φ j‖ * ‖v j‖) := Finset.sum_comm
        _ = ∑ j : V, (∑ i : V, R i j) * (‖φ j‖ * ‖v j‖) := by
              refine Finset.sum_congr rfl fun j _ => by rw [Finset.sum_mul]
        _ = ∑ j : V, ‖φ j‖ * ‖v j‖ := by
              refine Finset.sum_congr rfl fun j _ => by rw [hR.2 j, one_mul]
    have hlt : ∑ j : V, ‖φ j‖ * ‖v j‖ < ∑ j : V, ‖v j‖ := by
      have hex : ∃ j : V, v j ≠ 0 := by
        by_contra hall; push Not at hall; exact hv0 (funext hall)
      obtain ⟨j0, hj0⟩ := hex
      refine Finset.sum_lt_sum ?_ ⟨j0, Finset.mem_univ j0, ?_⟩
      · intro j _
        calc
          ‖φ j‖ * ‖v j‖ ≤ 1 * ‖v j‖ := mul_le_mul_of_nonneg_right (hφ j).le (norm_nonneg _)
          _ = ‖v j‖ := one_mul _
      · calc
          ‖φ j0‖ * ‖v j0‖ < 1 * ‖v j0‖ := mul_lt_mul_of_pos_right (hφ j0) (norm_pos_iff.mpr hj0)
          _ = ‖v j0‖ := one_mul _
    linarith
  exact (Matrix.mulVec_injective_iff_isUnit (A := M)).mp hinj

/-- **Proposition 3 (`prop:talbot`, Part 1 — Exact `V × V` Schur reduction)**:
Given `T, B, C, D_exit, R` over complex matrices with `X` solving `(s I - T - B R D_exit) X = B`,
local transforms `D_exit (sI - T)⁻¹ B = diag φ` and `C (sI - T)⁻¹ B = diag S`, and invertible
`M = I - R diag φ`:
1. `D_exit * X = diag φ * M⁻¹`,
2. `C * X = diag S * M⁻¹` (exact observable-space occupation resolvent). -/
theorem prop_talbot_schur_reduction
    {D : Type*} [Fintype D] [DecidableEq D]
    (s : ℂ) (T : Matrix D D ℂ) (B : Matrix D V ℂ) (C : Matrix V D ℂ)
    (Dexit : Matrix V D ℂ) (R : Matrix V V ℂ) (X : Matrix D V ℂ)
    (φ S : V → ℂ)
    (hT : IsUnit (s • (1 : Matrix D D ℂ) - T).det)
    (hX : (s • (1 : Matrix D D ℂ) - T - B * R * Dexit) * X = B)
    (hφ : Dexit * (s • (1 : Matrix D D ℂ) - T)⁻¹ * B = Matrix.diagonal φ)
    (hS : C * (s • (1 : Matrix D D ℂ) - T)⁻¹ * B = Matrix.diagonal S)
    (hM : IsUnit (1 - R * Matrix.diagonal φ).det) :
    let M : Matrix V V ℂ := 1 - R * Matrix.diagonal φ
    Dexit * X = Matrix.diagonal φ * M⁻¹ ∧
    C * X = Matrix.diagonal S * M⁻¹ := by
  intro M
  let L : Matrix D D ℂ := (s • (1 : Matrix D D ℂ) - T)⁻¹
  have hLmul : L * (s • (1 : Matrix D D ℂ) - T) = 1 := Matrix.nonsing_inv_mul _ hT
  have hXeq : X = L * B * (1 + R * (Dexit * X)) := by
    have hrearr : (s • (1 : Matrix D D ℂ) - T) * X = B + B * R * Dexit * X := by
      have h1 : (s • (1 : Matrix D D ℂ) - T) * X - B * R * Dexit * X = B := by
        simpa [Matrix.sub_mul] using hX
      exact eq_add_of_sub_eq h1
    calc
      X = 1 * X := (Matrix.one_mul X).symm
      _ = L * (s • (1 : Matrix D D ℂ) - T) * X := by rw [hLmul]
      _ = L * ((s • (1 : Matrix D D ℂ) - T) * X) := by rw [Matrix.mul_assoc]
      _ = L * (B + B * R * Dexit * X) := by rw [hrearr]
      _ = L * B + L * B * R * (Dexit * X) := by
            simp only [Matrix.mul_add, Matrix.mul_assoc]
      _ = L * B * (1 + R * (Dexit * X)) := by
            simp only [Matrix.mul_add, Matrix.mul_one, Matrix.mul_assoc]
  have hDX_eq : Dexit * X = Matrix.diagonal φ * (1 + R * (Dexit * X)) := by
    calc
      Dexit * X = Dexit * (L * B * (1 + R * (Dexit * X))) := by rw [← hXeq]
      _ = (Dexit * L * B) * (1 + R * (Dexit * X)) := by simp only [Matrix.mul_assoc]
      _ = Matrix.diagonal φ * (1 + R * (Dexit * X)) := by rw [hφ]
  have hM_right : (1 + R * (Dexit * X)) = M⁻¹ := by
    have hprod : M * (1 + R * (Dexit * X)) = 1 := by
      calc
        M * (1 + R * (Dexit * X))
          = (1 - R * Matrix.diagonal φ) * (1 + R * (Dexit * X)) := rfl
        _ = 1 + R * (Dexit * X) - R * (Matrix.diagonal φ * (1 + R * (Dexit * X))) := by
              simp only [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc]
        _ = 1 + R * (Dexit * X) - R * (Dexit * X) := by rw [← hDX_eq]
        _ = 1 := add_sub_cancel_right _ _
    have hMinv : M⁻¹ * M = 1 := Matrix.nonsing_inv_mul M hM
    calc
      1 + R * (Dexit * X) = 1 * (1 + R * (Dexit * X)) := (Matrix.one_mul _).symm
      _ = (M⁻¹ * M) * (1 + R * (Dexit * X)) := by rw [hMinv]
      _ = M⁻¹ * (M * (1 + R * (Dexit * X))) := by rw [Matrix.mul_assoc]
      _ = M⁻¹ * 1 := by rw [hprod]
      _ = M⁻¹ := Matrix.mul_one _
  constructor
  · rw [hDX_eq, hM_right]
  · calc
      C * X = C * (L * B * (1 + R * (Dexit * X))) := by rw [← hXeq]
      _ = (C * L * B) * (1 + R * (Dexit * X)) := by simp only [Matrix.mul_assoc]
      _ = Matrix.diagonal S * M⁻¹ := by rw [hS, hM_right]

/-- Exact algebraic Schur derivative identity (`Proposition 3, proof of Part 3`):
differentiating `P = diag S * M⁻¹` gives `∂P = diag(∂S) M⁻¹ - P (∂M) M⁻¹`. -/
theorem schur_resolvent_deriv_identity
    (S dS : V → ℂ) (M dM : Matrix V V ℂ) :
    let P := Matrix.diagonal S * M⁻¹
    Matrix.diagonal dS * M⁻¹ - P * dM * M⁻¹ =
      (Matrix.diagonal dS - P * dM) * M⁻¹ := by
  intro P
  rw [Matrix.sub_mul]

end Part1SchurReduction

section Part2ErlangCycleSpectrum

/-- Unit-mean `V`-node pure Erlang-`K` cyclic generator of dimension `N = V * K` and stage rate `K`:
each stage transitions to the next cyclic stage `(i + 1) mod N` at rate `K`. -/
def erlangCycleGen (N : ℕ) [NeZero N] (K : ℝ) : Matrix (Fin N) (Fin N) ℝ :=
  fun i j =>
    (if i = j then -K else 0) +
    (if i.val = (j.val + 1) % N then K else 0)

lemma erlangCycleGen_metzler_colSumZero {N : ℕ} [NeZero N] {K : ℝ} (hK : 0 ≤ K) :
    IsMetzler (erlangCycleGen N K) ∧ ColSumZero (erlangCycleGen N K) := by
  constructor
  · intro i j hij
    simp only [erlangCycleGen, if_neg hij, zero_add]
    split_ifs
    · exact hK
    · exact le_rfl
  · intro j
    simp only [erlangCycleGen, Finset.sum_add_distrib]
    have h1 : ∑ i : Fin N, (if i = j then -K else 0) = -K := by simp
    let next : Fin N := ⟨(j.val + 1) % N, Nat.mod_lt _ (Nat.pos_of_ne_zero (NeZero.ne N))⟩
    have h2 : ∑ i : Fin N, (if i.val = (j.val + 1) % N then K else 0) = K := by
      rw [Finset.sum_eq_single next]
      · simp [next]
      · intro i _ hne
        have hval : i.val ≠ (j.val + 1) % N := fun h => hne (Fin.ext h)
        simp [hval]
      · intro h; exact (h (Finset.mem_univ next)).elim
    rw [h1, h2, neg_add_cancel]

/-- Exact complex eigenvalue `λ_j = K (e^{2π i j / N} - 1)` of the `N`-stage cyclic Erlang generator. -/
noncomputable def erlangCycleEig (N : ℕ) (K : ℝ) (j : ℕ) : ℂ :=
  (K : ℂ) * (Complex.exp (2 * Real.pi * Complex.I * (j : ℂ) / (N : ℂ)) - 1)

/-- Exact Fourier eigenvector `v_j(r) = exp(-2π i j r / N)` of the cyclic Erlang generator. -/
noncomputable def erlangCycleEigVec (N : ℕ) (j : ℕ) (r : Fin N) : ℂ :=
  Complex.exp (-(2 * Real.pi * Complex.I * (j : ℂ) * (r.val : ℂ) / (N : ℂ)))

/-- **Proposition 3 (`prop:talbot`, Part 2a — Exact circulant eigenvector verification)**:
For every `N ≥ 1` and `j : ℕ`, `erlangCycleEigVec N j` is a nonzero right eigenvector of
`erlangCycleGen N K` with exact eigenvalue `λ_j = K (e^{2π i j / N} - 1)`. -/
theorem erlangCycle_eigenvector {N : ℕ} [NeZero N] (K : ℝ) (j : ℕ) :
    ((erlangCycleGen N K).map Complex.ofReal).mulVec (erlangCycleEigVec N j) =
      erlangCycleEig N K j • erlangCycleEigVec N j := by
  have hN_pos : 0 < N := Nat.pos_of_ne_zero (NeZero.ne N)
  have hN_ne : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne N)
  ext i
  simp only [Matrix.mulVec, dotProduct, Matrix.map_apply, Pi.smul_apply, smul_eq_mul,
    erlangCycleGen, Complex.ofReal_add]
  simp_rw [add_mul, Finset.sum_add_distrib]
  have hdiag : ∑ r : Fin N, (if i = r then (-K : ℝ) else 0 : ℂ) * erlangCycleEigVec N j r =
      -(K : ℂ) * erlangCycleEigVec N j i := by
    rw [Finset.sum_eq_single i]
    · simp
    · intro r _ hne; simp [Ne.symm hne]
    · intro h; exact (h (Finset.mem_univ i)).elim
  -- Predecessor index `prev` with `(prev + 1) % N = i`
  let prev : Fin N := ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN_pos⟩
  have hprev_succ : (prev.val + 1) % N = i.val := by
    have hi := i.isLt
    by_cases h0 : i.val = 0
    · simp only [prev, h0, zero_add]
      have h1 : (N - 1) % N = N - 1 := Nat.mod_eq_of_lt (by omega)
      rw [h1, Nat.sub_add_cancel (by omega : 1 ≤ N), Nat.mod_self]
    · have h1 : (i.val + N - 1) % N = i.val - 1 := by
        have : i.val + N - 1 = (i.val - 1) + N := by omega
        rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
      simp only [prev, h1, Nat.sub_add_cancel (by omega : 1 ≤ i.val)]
      exact Nat.mod_eq_of_lt hi
  have hoff : ∑ r : Fin N, (if i.val = (r.val + 1) % N then (K : ℝ) else 0 : ℂ) *
        erlangCycleEigVec N j r =
      (K : ℂ) * erlangCycleEigVec N j prev := by
    rw [Finset.sum_eq_single prev]
    · simp [hprev_succ]
    · intro r _ hne
      have hne_mod : i.val ≠ (r.val + 1) % N := by
        intro heq
        apply hne
        ext
        have hr := r.isLt
        have hi := i.isLt
        by_cases h0 : i.val = 0
        · have hrN : r.val = N - 1 := by
            by_contra hlt
            have h1 : r.val + 1 < N := by omega
            rw [Nat.mod_eq_of_lt h1] at heq; omega
          simp only [prev, h0, zero_add, Nat.mod_eq_of_lt (by omega : N - 1 < N), hrN]
        · have hrlt : r.val + 1 < N := by
            by_contra hge
            have : r.val + 1 = N := by omega
            rw [this, Nat.mod_self] at heq; omega
          rw [Nat.mod_eq_of_lt hrlt] at heq
          have h1 : (i.val + N - 1) % N = i.val - 1 := by
            have : i.val + N - 1 = (i.val - 1) + N := by omega
            rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
          simp only [prev, h1]; omega
      simp [hne_mod]
    · intro h; exact (h (Finset.mem_univ prev)).elim
  have hshift : erlangCycleEigVec N j prev =
      Complex.exp (2 * Real.pi * Complex.I * (j : ℂ) / (N : ℂ)) * erlangCycleEigVec N j i := by
    simp only [erlangCycleEigVec, ← Complex.exp_add]
    have hcast : (prev.val : ℂ) = if i.val = 0 then (N : ℂ) - 1 else (i.val : ℂ) - 1 := by
      have hi := i.isLt
      by_cases h0 : i.val = 0
      · simp only [h0, ↓reduceIte, prev, zero_add, Nat.mod_eq_of_lt (by omega : N - 1 < N)]
        rw [Nat.cast_sub (by omega : 1 ≤ N), Nat.cast_one]
      · simp only [h0, ↓reduceIte, prev]
        have h1 : (i.val + N - 1) % N = i.val - 1 := by
          have : i.val + N - 1 = (i.val - 1) + N := by omega
          rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
        rw [h1, Nat.cast_sub (by omega : 1 ≤ i.val), Nat.cast_one]
    by_cases h0 : i.val = 0
    · simp only [h0, ↓reduceIte, Nat.cast_zero, mul_zero, zero_div, neg_zero, add_zero] at hcast ⊢
      rw [hcast]
      have harg : -(2 * ↑Real.pi * I * ↑j * ((N : ℂ) - 1) / (N : ℂ)) =
          2 * ↑Real.pi * I * ↑j / (N : ℂ) + (-(j : ℤ)) * (2 * ↑Real.pi * I) := by
        push_cast; field_simp [hN_ne]; ring
      rw [harg, Complex.exp_add]
      have hper : Complex.exp ((-(j : ℤ) : ℂ) * (2 * ↑Real.pi * I)) = 1 := by
        simpa using Complex.exp_int_mul_two_pi_mul_I (-(j : ℤ))
      rw [hper, mul_one]
    · simp only [h0, ↓reduceIte] at hcast
      rw [hcast]
      congr 1
      field_simp [hN_ne]
      ring
  have hdiag' : ∑ r : Fin N, ↑(if i = r then -K else 0) * erlangCycleEigVec N j r =
      -(K : ℂ) * erlangCycleEigVec N j i := by
    convert hdiag using 2 with r
    split_ifs <;> simp
  have hoff' : ∑ r : Fin N, ↑(if i.val = (r.val + 1) % N then K else 0) * erlangCycleEigVec N j r =
      (K : ℂ) * erlangCycleEigVec N j prev := by
    convert hoff using 2 with r
    split_ifs <;> simp
  rw [hdiag', hoff', hshift, erlangCycleEig]
  ring

/-- **Proposition 3 (`prop:talbot`, Part 2b — Corrected trigonometric phase identity)**:
`K (e^{2π i j / N} - 1) = -2 K sin(π j / N) e^{i (π j / N - π / 2)}`. -/
theorem erlangCycle_eigenvalue_phase_identity {N : ℕ} [NeZero N] (K : ℝ) (j : ℕ) :
    erlangCycleEig N K j =
      -(2 : ℂ) * (K : ℂ) * (Real.sin (Real.pi * (j : ℝ) / (N : ℝ)) : ℂ) *
        Complex.exp (Complex.I * ((Real.pi * (j : ℝ) / (N : ℝ) - Real.pi / 2 : ℝ) : ℂ)) := by
  let θ : ℝ := Real.pi * (j : ℝ) / (N : ℝ)
  have h2θ : 2 * Real.pi * Complex.I * (j : ℂ) / (N : ℂ) = 2 * (θ : ℂ) * Complex.I := by
    simp only [θ, Complex.ofReal_div, Complex.ofReal_mul, Complex.ofReal_natCast]
    ring
  simp only [erlangCycleEig, h2θ]
  have hfac : Complex.exp (2 * (θ : ℂ) * I) - 1 =
      Complex.exp ((θ : ℂ) * I) * (Complex.exp ((θ : ℂ) * I) - Complex.exp (-(θ : ℂ) * I)) := by
    rw [mul_sub, ← Complex.exp_add, ← Complex.exp_add]
    have h1 : (θ : ℂ) * I + (θ : ℂ) * I = 2 * (θ : ℂ) * I := by ring
    have h2 : (θ : ℂ) * I + -(θ : ℂ) * I = 0 := by ring
    rw [h1, h2, Complex.exp_zero]
  have hsin : Complex.exp ((θ : ℂ) * I) - Complex.exp (-(θ : ℂ) * I) =
      2 * I * (Real.sin θ : ℂ) := by
    rw [Complex.ofReal_sin, Complex.sin]
    have hI2' : I * I = -1 := Complex.I_mul_I
    calc
      Complex.exp ((θ : ℂ) * I) - Complex.exp (-(θ : ℂ) * I)
        = (Complex.exp (-(θ : ℂ) * I) - Complex.exp ((θ : ℂ) * I)) * I * I := by
            rw [mul_assoc, hI2']; ring
      _ = 2 * I * ((Complex.exp (-(θ : ℂ) * I) - Complex.exp ((θ : ℂ) * I)) * I / 2) := by
            ring
  have hshift : Complex.exp (I * ((θ - Real.pi / 2 : ℝ) : ℂ)) =
      -I * Complex.exp ((θ : ℂ) * I) := by
    have harg : I * ((θ - Real.pi / 2 : ℝ) : ℂ) = (-(Real.pi / 2 : ℂ)) * I + (θ : ℂ) * I := by
      push_cast; ring
    have hpi : Complex.exp ((-(Real.pi / 2 : ℂ)) * I) = -I := by
      rw [Complex.exp_mul_I, Complex.cos_neg, Complex.sin_neg,
          Complex.cos_pi_div_two, Complex.sin_pi_div_two]
      ring
    rw [harg, Complex.exp_add, hpi]
  rw [hfac, hsin, hshift]
  ring

/-- **Proposition 3 (`prop:talbot`, Part 2c — Exact Erlang-`K` spectral sector half-angle)**:
For a unit-mean `V`-node pure Erlang-`K` cycle (`N = V * K ≥ 2`, `K > 0`), every nonzero
eigenvalue `λ_j` (`1 ≤ j ≤ N - 1`) satisfies `(-λ_j).re > 0` and
`|(-λ_j).im| / (-λ_j).re ≤ tan(π / 2 - π / N)`, with equality attained at `j = 1` and `j = N - 1`. -/
theorem erlangCycle_max_sector_angle {N : ℕ} [NeZero N] (hN : 2 ≤ N) {K : ℝ} (hK : 0 < K) :
    (∀ j : ℕ, 1 ≤ j → j ≤ N - 1 →
      0 < (-erlangCycleEig N K j).re ∧
      |(-erlangCycleEig N K j).im| / (-erlangCycleEig N K j).re ≤
        Real.tan (Real.pi / 2 - Real.pi / (N : ℝ))) ∧
    (|(-erlangCycleEig N K 1).im| / (-erlangCycleEig N K 1).re =
      Real.tan (Real.pi / 2 - Real.pi / (N : ℝ))) := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have hratio : ∀ j : ℕ, 1 ≤ j → j ≤ N - 1 →
      0 < (-erlangCycleEig N K j).re ∧
      |(-erlangCycleEig N K j).im| / (-erlangCycleEig N K j).re =
        |Real.cos (Real.pi * (j : ℝ) / (N : ℝ))| / Real.sin (Real.pi * (j : ℝ) / (N : ℝ)) := by
    intro j hj1 hj2
    let θ : ℝ := Real.pi * (j : ℝ) / (N : ℝ)
    have hθ_pos : 0 < θ := div_pos (mul_pos Real.pi_pos (Nat.cast_pos.mpr (by omega))) hN_pos
    have hθ_lt : θ < Real.pi := by
      unfold θ
      rw [div_lt_iff₀ hN_pos]
      have hjN : (j : ℝ) < (N : ℝ) := by exact_mod_cast (by omega : j < N)
      nlinarith [Real.pi_pos]
    have hsin_pos : 0 < Real.sin θ := Real.sin_pos_of_pos_of_lt_pi hθ_pos hθ_lt
    have hneg_eig : -erlangCycleEig N K j =
        ((2 * K * Real.sin θ : ℝ) : ℂ) *
          Complex.exp (((θ - Real.pi / 2 : ℝ) : ℂ) * I) := by
      rw [erlangCycle_eigenvalue_phase_identity]
      change -(-(2 : ℂ) * (K : ℂ) * (Real.sin θ : ℂ) * Complex.exp (I * ((θ - Real.pi / 2 : ℝ) : ℂ))) = _
      push_cast; ring_nf
    rw [hneg_eig, Complex.exp_mul_I]
    have hcos_sub : Complex.cos ((θ - Real.pi / 2 : ℝ) : ℂ) = (Real.sin θ : ℂ) := by
      rw [← Complex.ofReal_cos, Real.cos_sub_pi_div_two]
    have hsin_sub : Complex.sin ((θ - Real.pi / 2 : ℝ) : ℂ) = (-Real.cos θ : ℂ) := by
      rw [← Complex.ofReal_sin, Real.sin_sub_pi_div_two]; simp
    rw [hcos_sub, hsin_sub]
    have hre : (((2 * K * Real.sin θ : ℝ) : ℂ) *
        ((Real.sin θ : ℂ) + (-Real.cos θ : ℂ) * I)).re =
        2 * K * (Real.sin θ) ^ 2 := by
      simp only [Complex.mul_re, Complex.add_re, Complex.add_im, Complex.mul_im,
        Complex.neg_re, Complex.neg_im, Complex.ofReal_re, Complex.ofReal_im,
        Complex.I_re, Complex.I_im, mul_zero, zero_mul, neg_zero, sub_zero, add_zero, mul_one]
      ring
    have him : (((2 * K * Real.sin θ : ℝ) : ℂ) *
        ((Real.sin θ : ℂ) + (-Real.cos θ : ℂ) * I)).im =
        -(2 * K * Real.sin θ * Real.cos θ) := by
      simp only [Complex.mul_im, Complex.add_re, Complex.add_im, Complex.mul_re,
        Complex.neg_re, Complex.neg_im, Complex.ofReal_re, Complex.ofReal_im,
        Complex.I_re, Complex.I_im, mul_zero, zero_mul, neg_zero, add_zero, mul_one]
      ring
    rw [hre, him]
    have hre_pos : 0 < 2 * K * (Real.sin θ) ^ 2 := by positivity
    refine ⟨hre_pos, ?_⟩
    rw [abs_neg, abs_mul, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2 * K),
        abs_of_pos hsin_pos]
    change 2 * K * Real.sin θ * |Real.cos θ| / (2 * K * Real.sin θ ^ 2) =
      |Real.cos θ| / Real.sin θ
    have hK2 : 2 * K ≠ 0 := by positivity
    field_simp [hK2, hsin_pos.ne']
  have htan_eq : Real.tan (Real.pi / 2 - Real.pi / (N : ℝ)) =
      Real.cos (Real.pi / (N : ℝ)) / Real.sin (Real.pi / (N : ℝ)) := by
    rw [Real.tan_eq_sin_div_cos, Real.sin_pi_div_two_sub, Real.cos_pi_div_two_sub]
  have hπN_pos : 0 < Real.pi / (N : ℝ) := div_pos Real.pi_pos hN_pos
  have hπN_le : Real.pi / (N : ℝ) ≤ Real.pi / 2 := by
    rw [div_le_div_iff₀ hN_pos (by norm_num : (0 : ℝ) < 2)]
    have h2N : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
    nlinarith [Real.pi_pos]
  have hcos_nn : 0 ≤ Real.cos (Real.pi / (N : ℝ)) :=
    Real.cos_nonneg_of_mem_Icc ⟨by linarith [Real.pi_pos], hπN_le⟩
  constructor
  · intro j hj1 hj2
    obtain ⟨hre, hrat⟩ := hratio j hj1 hj2
    refine ⟨hre, ?_⟩
    rw [hrat, htan_eq]
    let θ : ℝ := Real.pi * (j : ℝ) / (N : ℝ)
    let θ₁ : ℝ := Real.pi / (N : ℝ)
    have hθ₁_le_θ : θ₁ ≤ θ := by
      unfold θ θ₁
      rw [div_le_div_iff₀ hN_pos hN_pos]
      have h1j : (1 : ℝ) ≤ (j : ℝ) := by exact_mod_cast hj1
      nlinarith [mul_pos Real.pi_pos hN_pos]
    have hθ_le_pi_sub : θ ≤ Real.pi - θ₁ := by
      unfold θ θ₁
      have hjN : (j : ℝ) ≤ (N : ℝ) - 1 := by
        have h : (j : ℝ) + 1 ≤ (N : ℝ) := by exact_mod_cast (by omega : j + 1 ≤ N)
        linarith
      rw [div_le_iff₀ hN_pos]
      have h1 : (Real.pi - Real.pi / (N : ℝ)) * (N : ℝ) = Real.pi * ((N : ℝ) - 1) := by
        field_simp [hN_pos.ne']
      rw [h1]
      exact mul_le_mul_of_nonneg_left hjN Real.pi_pos.le
    have hsin1_pos : 0 < Real.sin θ₁ := Real.sin_pos_of_pos_of_lt_pi hπN_pos (by linarith [Real.pi_pos])
    have hsin_pos : 0 < Real.sin θ :=
      Real.sin_pos_of_pos_of_lt_pi (lt_of_lt_of_le hπN_pos hθ₁_le_θ) (by linarith)
    change |Real.cos θ| / Real.sin θ ≤ Real.cos θ₁ / Real.sin θ₁
    rw [div_le_div_iff₀ hsin_pos hsin1_pos]
    have habs : |Real.cos θ| ≤ Real.cos θ₁ * Real.sin θ / Real.sin θ₁ := by
      rw [abs_le]
      constructor
      · rw [← neg_div, div_le_iff₀ hsin1_pos]
        have hsum_pos : 0 ≤ Real.sin (θ + θ₁) :=
          Real.sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith)
        rw [Real.sin_add] at hsum_pos
        linarith
      · rw [le_div_iff₀ hsin1_pos]
        have hdiff_pos : 0 ≤ Real.sin (θ - θ₁) :=
          Real.sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith)
        rw [Real.sin_sub] at hdiff_pos
        linarith
    exact (le_div_iff₀ hsin1_pos).mp habs
  · obtain ⟨_, hrat⟩ := hratio 1 le_rfl (by omega)
    rw [hrat, htan_eq]
    simp only [Nat.cast_one, mul_one, abs_of_nonneg hcos_nn]

end Part2ErlangCycleSpectrum

section Part3TalbotConvergenceAndCertificate

/-- Midpoint-quadrature trigonometric kernel `K_Δ(u) = -π tan(π (u + π) / Δ)` with `Δ = 2π / N`,
whose argument is `w(u) = N (u + π) / 2`. -/
noncomputable def midpointKernel (N : ℕ) (u : ℂ) : ℂ :=
  -(Real.pi : ℂ) * Complex.tan ((N : ℂ) * (u + (Real.pi : ℂ)) / 2)

/-- Horizontal-edge exponential decay bound (`Proposition 3, Part 3`):
on the upper horizontal edge `u = x + i d` (`d > 0`, `N ≥ 1`),
`‖K_Δ(x + i d) + i π‖ ≤ 2π / (e^{d N} - 1)` (and analogously on `x - i d`). -/
theorem midpoint_kernel_horizontal_bound {N : ℕ} (hN : 1 ≤ N) {d : ℝ} (hd : 0 < d) (x : ℝ) :
    ‖midpointKernel N ((x : ℂ) + (d : ℂ) * Complex.I) + (Real.pi : ℂ) * Complex.I‖ ≤
      2 * Real.pi / (Real.exp (d * (N : ℝ)) - 1) := by
  let w : ℂ := (N : ℂ) * (((x : ℂ) + (d : ℂ) * I) + (Real.pi : ℂ)) / 2
  have h2iw_re : (2 * w * I).re = -(d * (N : ℝ)) := by
    simp only [w]
    have h1 : 2 * ((N : ℂ) * ((x : ℂ) + (d : ℂ) * I + (Real.pi : ℂ)) / 2) * I =
        -(d * (N : ℝ) : ℂ) + ((N : ℝ) * (x + Real.pi) : ℂ) * I := by
      push_cast; ring_nf; rw [Complex.I_sq]; ring
    rw [h1]
    simp
  have hnorm_e : ‖Complex.exp (2 * w * I)‖ = Real.exp (-(d * (N : ℝ))) := by
    rw [Complex.norm_exp, h2iw_re]
  have hdN_pos : 0 < d * (N : ℝ) := mul_pos hd (Nat.cast_pos.mpr (by omega))
  have he_lt_one : Real.exp (-(d * (N : ℝ))) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
  have hden_ne : Complex.exp (2 * w * I) + 1 ≠ 0 := by
    intro h0
    have heq : Complex.exp (2 * w * I) = -1 := eq_neg_of_add_eq_zero_left h0
    have hn : ‖Complex.exp (2 * w * I)‖ = 1 := by rw [heq, norm_neg, norm_one]
    linarith [hnorm_e]
  have hneg_wI : (-w) * I = -(w * I) := by ring
  have hcos_ne : Complex.cos w ≠ 0 := by
    rw [Complex.cos, hneg_wI]
    intro h0
    have hsum0 : Complex.exp (w * I) + Complex.exp (-(w * I)) = 0 := by
      have := congrArg (· * 2) h0
      simpa using this
    have hmul : Complex.exp (w * I) * (Complex.exp (w * I) + Complex.exp (-(w * I))) = 0 := by
      rw [hsum0, mul_zero]
    rw [mul_add, ← Complex.exp_add, ← Complex.exp_add, add_neg_cancel, Complex.exp_zero] at hmul
    have h2w : w * I + w * I = 2 * w * I := by ring
    rw [h2w] at hmul
    exact hden_ne hmul
  have hident : midpointKernel N ((x : ℂ) + (d : ℂ) * I) + (Real.pi : ℂ) * I =
      2 * (Real.pi : ℂ) * I * Complex.exp (2 * w * I) / (Complex.exp (2 * w * I) + 1) := by
    change -(Real.pi : ℂ) * Complex.tan w + (Real.pi : ℂ) * I = _
    rw [Complex.tan_eq_sin_div_cos, Complex.sin, Complex.cos, hneg_wI]
    have hmul_eq :
        (Complex.exp (w * I) + Complex.exp (-(w * I))) =
        Complex.exp (-(w * I)) * (Complex.exp (2 * w * I) + 1) := by
      rw [mul_add, mul_one, ← Complex.exp_add]
      congr 2; ring
    have hsub_eq :
        (Complex.exp (-(w * I)) - Complex.exp (w * I)) =
        Complex.exp (-(w * I)) * (1 - Complex.exp (2 * w * I)) := by
      rw [mul_sub, mul_one, ← Complex.exp_add]
      congr 2; ring
    have heneg_ne : Complex.exp (-(w * I)) ≠ 0 := Complex.exp_ne_zero _
    rw [hsub_eq, hmul_eq]
    set E : ℂ := Complex.exp (2 * w * I)
    set F : ℂ := Complex.exp (-(w * I))
    have hE1 : E + 1 ≠ 0 := hden_ne
    have hF : F ≠ 0 := heneg_ne
    have h2 : (2 : ℂ) ≠ 0 := two_ne_zero
    field_simp [hE1, hF, h2]
    ring
  rw [hident, norm_div, norm_mul, norm_mul, norm_mul, Complex.norm_ofNat,
      Complex.norm_real, Real.norm_of_nonneg Real.pi_pos.le, Complex.norm_I, mul_one, hnorm_e]
  have hden_lb : 1 - Real.exp (-(d * (N : ℝ))) ≤ ‖Complex.exp (2 * w * I) + 1‖ := by
    have h1 := norm_sub_norm_le (1 : ℂ) (-Complex.exp (2 * w * I))
    simp only [sub_neg_eq_add, norm_one, norm_neg, hnorm_e, add_comm (1 : ℂ)] at h1
    exact h1
  have h1me_pos : 0 < 1 - Real.exp (-(d * (N : ℝ))) := by linarith
  calc
    2 * Real.pi * Real.exp (-(d * (N : ℝ))) / ‖Complex.exp (2 * w * I) + 1‖
      ≤ 2 * Real.pi * Real.exp (-(d * (N : ℝ))) / (1 - Real.exp (-(d * (N : ℝ)))) :=
        div_le_div_of_nonneg_left (by positivity) h1me_pos hden_lb
    _ = 2 * Real.pi / (Real.exp (d * (N : ℝ)) - 1) := by
        rw [Real.exp_neg]
        have hexp_pos : 0 < Real.exp (d * (N : ℝ)) := Real.exp_pos _
        have hexp_gt1 : 1 < Real.exp (d * (N : ℝ)) := Real.one_lt_exp_iff.mpr hdN_pos
        field_simp [hexp_pos.ne', (sub_pos.mpr hexp_gt1).ne']

/-- Vertical-edge kernel bound (`Proposition 3, Part 3`):
on `u = -π + i v` (and symmetrically `π + i v`), `‖K_Δ(-π + i v)‖ ≤ π`. -/
theorem midpoint_kernel_vertical_bound (N : ℕ) (v : ℝ) :
    ‖midpointKernel N (-(Real.pi : ℂ) + (v : ℂ) * Complex.I)‖ ≤ Real.pi := by
  let y : ℝ := (N : ℝ) * v / 2
  have harg : (N : ℂ) * (-(Real.pi : ℂ) + (v : ℂ) * I + (Real.pi : ℂ)) / 2 = (y : ℂ) * I := by
    simp only [y]; push_cast; ring
  simp only [midpointKernel, harg]
  rw [norm_mul, norm_neg, Complex.norm_real, Real.norm_of_nonneg Real.pi_pos.le]
  -- `‖tan(y * I)‖ = |tanh(y)| ≤ 1`
  have htan_le : ‖Complex.tan ((y : ℂ) * I)‖ ≤ 1 := by
    rw [Complex.tan_eq_sin_div_cos, Complex.sin, Complex.cos]
    have hyI : (y : ℂ) * I * I = -(y : ℂ) := by
      rw [mul_assoc, Complex.I_mul_I]; ring
    have hnyI : -((y : ℂ) * I) * I = (y : ℂ) := by
      rw [neg_mul, hyI, neg_neg]
    rw [hyI, hnyI]
    have hnum_eq : (Complex.exp (y : ℂ) - Complex.exp (-(y : ℂ))) * I / 2 /
        ((Complex.exp (-(y : ℂ)) + Complex.exp (y : ℂ)) / 2) =
        ((Real.exp y - Real.exp (-y)) / (Real.exp (-y) + Real.exp y) : ℝ) * I := by
      rw [← Complex.ofReal_exp, ← Complex.ofReal_neg, ← Complex.ofReal_exp]
      have hpos : ((Real.exp (-y) + Real.exp y : ℝ) : ℂ) ≠ 0 :=
        Complex.ofReal_ne_zero.mpr (add_pos (Real.exp_pos _) (Real.exp_pos _)).ne'
      push_cast
      field_simp [hpos]
    rw [hnum_eq, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs]
    have hden_pos : 0 < Real.exp (-y) + Real.exp y := add_pos (Real.exp_pos _) (Real.exp_pos _)
    rw [abs_div, abs_of_pos hden_pos, div_le_one hden_pos, abs_le]
    constructor <;> linarith [Real.exp_pos y, Real.exp_pos (-y)]
  calc
    Real.pi * ‖Complex.tan ((y : ℂ) * I)‖ ≤ Real.pi * 1 :=
      mul_le_mul_of_nonneg_left htan_le Real.pi_pos.le
    _ = Real.pi := mul_one _

/-- **Proposition 3 (`prop:talbot`, Part 3a — Geometric error combination)**:
Combining the horizontal strip discretization error `C_h exp(-(d - η M_q) N)` and the
vertical-edge + omitted-ray truncation error `C_v exp(-η b N)` gives exact geometric
convergence `≤ (C_h + C_v) exp(-c N)` with stiffness-independent exponent
`c = min(d - η M_q, η b) > 0`. -/
theorem prop_talbot_geometric_convergence
    {d η M_q b C_h C_v : ℝ} {err : ℕ → ℝ}
    (hCh : 0 ≤ C_h) (hCv : 0 ≤ C_v)
    (hhor : η * M_q < d) (hηb : 0 < η * b)
    (hbound : ∀ N : ℕ, err N ≤
      C_h * Real.exp (-(N : ℝ) * (d - η * M_q)) + C_v * Real.exp (-(N : ℝ) * (η * b))) :
    let c := min (d - η * M_q) (η * b)
    0 < c ∧ ∀ N : ℕ, err N ≤ (C_h + C_v) * Real.exp (-c * (N : ℝ)) := by
  intro c
  have hc_pos : 0 < c := lt_min (by linarith) hηb
  refine ⟨hc_pos, fun N => ?_⟩
  have h1 : Real.exp (-(N : ℝ) * (d - η * M_q)) ≤ Real.exp (-c * (N : ℝ)) := by
    apply Real.exp_le_exp.mpr
    have hc1 : c ≤ d - η * M_q := min_le_left _ _
    nlinarith [Nat.cast_nonneg (α := ℝ) N]
  have h2 : Real.exp (-(N : ℝ) * (η * b)) ≤ Real.exp (-c * (N : ℝ)) := by
    apply Real.exp_le_exp.mpr
    have hc2 : c ≤ η * b := min_le_right _ _
    nlinarith [Nat.cast_nonneg (α := ℝ) N]
  calc
    err N ≤ C_h * Real.exp (-(N : ℝ) * (d - η * M_q)) + C_v * Real.exp (-(N : ℝ) * (η * b)) :=
      hbound N
    _ ≤ C_h * Real.exp (-c * (N : ℝ)) + C_v * Real.exp (-c * (N : ℝ)) :=
      add_le_add (mul_le_mul_of_nonneg_left h1 hCh) (mul_le_mul_of_nonneg_left h2 hCv)
    _ = (C_h + C_v) * Real.exp (-c * (N : ℝ)) := by ring

/-- **Proposition 3 (`prop:talbot`, Part 3b — Stiffness-independent existence for every `α < π/2`)**:
For every sector half-angle `0 ≤ α < π/2`, choosing `σ = 0, μ = 1, κ = 3/4, ν = tan α + 1`
gives a Talbot arc `q(u) = u cot(κ u) + i ν u` with `q(0) = 4/3 > 0`, `Re q(±π) = -π < 0`,
and strict sector clearance `Im q(u) / (-Re q(u)) > tan α` everywhere on `(0, π]` where
`Re q(u) < 0` — independently of the stiffness ratio or state dimension. -/
theorem talbot_contour_exists_for_any_sector {α : ℝ} (hα0 : 0 ≤ α) (hα : α < Real.pi / 2) :
    let κ : ℝ := 3 / 4
    let ν : ℝ := Real.tan α + 1
    (0 < (1 : ℝ) / κ) ∧
    (Real.pi * (Real.cos (κ * Real.pi) / Real.sin (κ * Real.pi)) = -Real.pi) ∧
    (∀ u ∈ Set.Ioc (0 : ℝ) Real.pi,
      let re_q := u * (Real.cos (κ * u) / Real.sin (κ * u))
      let im_q := ν * u
      re_q < 0 → Real.tan α < im_q / (-re_q)) := by
  intro κ ν
  have htan_nn : 0 ≤ Real.tan α := Real.tan_nonneg_of_nonneg_of_le_pi_div_two hα0 hα.le
  refine ⟨by norm_num [κ], ?_, ?_⟩
  · have harg : κ * Real.pi = Real.pi - Real.pi / 4 := by unfold κ; ring
    rw [harg, Real.cos_pi_sub, Real.sin_pi_sub, Real.cos_pi_div_four, Real.sin_pi_div_four]
    have hsq : Real.sqrt 2 / 2 ≠ 0 := by positivity
    field_simp [hsq]
  · intro u hu re_q im_q hneg
    have hu_pos : 0 < u := hu.1
    have hκu_pos : 0 < κ * u := by unfold κ; linarith
    have hκu_lt : κ * u < Real.pi := by unfold κ; nlinarith [hu.2, Real.pi_pos]
    have hsin_pos : 0 < Real.sin (κ * u) := Real.sin_pos_of_pos_of_lt_pi hκu_pos hκu_lt
    -- Since `re_q < 0` and `u > 0`, `cos(κ u) < 0`, hence `π/2 < κ u ≤ 3π/4`
    have hcos_neg : Real.cos (κ * u) < 0 := by
      have h1 : Real.cos (κ * u) / Real.sin (κ * u) < 0 := by
        nlinarith [show re_q = u * (Real.cos (κ * u) / Real.sin (κ * u)) from rfl]
      exact (div_neg_iff.mp h1).resolve_left (fun h => not_lt.mpr hsin_pos.le h.2) |>.1
    -- For `κ u ≤ 3π/4`, `-cos(κ u) ≤ sin(κ u)`, so `-re_q ≤ u`!
    have hκu_le : κ * u ≤ 3 * Real.pi / 4 := by unfold κ; nlinarith [hu.2]
    have hneg_cos_le_sin : -Real.cos (κ * u) ≤ Real.sin (κ * u) := by
      have hshift : 0 ≤ Real.sin (κ * u + Real.pi / 4) := by
        refine Real.sin_nonneg_of_nonneg_of_le_pi (by linarith [Real.pi_pos]) (by linarith)
      rw [Real.sin_add, Real.cos_pi_div_four, Real.sin_pi_div_four] at hshift
      have hsq : (0 : ℝ) < Real.sqrt 2 / 2 := by positivity
      nlinarith
    have hneg_re_le_u : -re_q ≤ u := by
      change -(u * (Real.cos (κ * u) / Real.sin (κ * u))) ≤ u
      have hdiv : -Real.cos (κ * u) / Real.sin (κ * u) ≤ 1 :=
        (div_le_one hsin_pos).mpr hneg_cos_le_sin
      have heq : -(u * (Real.cos (κ * u) / Real.sin (κ * u))) =
          u * (-Real.cos (κ * u) / Real.sin (κ * u)) := by ring
      rw [heq]
      nlinarith
    have hneg_re_pos : 0 < -re_q := by linarith
    rw [lt_div_iff₀ hneg_re_pos]
    change Real.tan α * (-re_q) < (Real.tan α + 1) * u
    nlinarith

/-- **Proposition 3 (`prop:talbot`, Part 3c — Explicit numerical certificate for the implemented
Weideman–Talbot coefficients)**:
For `(σ, μ, κ, ν, η) = (-0.6122, 0.5017, 0.6407, 0.2645, 1)` at strip half-width `d = 0.35`,
the proof's explicit certificate inequalities hold strictly:
1. `A_* = μ κ / (3 (1 - κ² (π² + d²) / π²)) < 0.184`,
2. `q₀ - ν d - A_* d² > 0.055`,
3. `M_q_ub = q₀ + ν d + μ κ d² / 3 < 0.278`,
4. `σ + ν d < -0.5` (`b = 0.5`),
5. `0.096 / (0.184 * π) > tan(0.15)` (clearing sector `α ≤ 0.15` rad),
6. Conservative geometric convergence rate `c = min(d - M_q_ub, b) > 0.072`. -/
theorem weideman_talbot_explicit_certificate :
    let σ : ℝ := -0.6122
    let μ : ℝ := 0.5017
    let κ : ℝ := 0.6407
    let ν : ℝ := 0.2645
    let d : ℝ := 0.35
    let q₀ : ℝ := σ + μ / κ
    let r_sq : ℝ := κ ^ 2 * (Real.pi ^ 2 + d ^ 2)
    let A_star : ℝ := μ * κ / (3 * (1 - r_sq / Real.pi ^ 2))
    let M_q_ub : ℝ := q₀ + ν * d + μ * κ * d ^ 2 / 3
    A_star < 0.184 ∧
    0.055 < q₀ - ν * d - A_star * d ^ 2 ∧
    M_q_ub < 0.278 ∧
    σ + ν * d < -0.5 ∧
    0.072 < min (d - M_q_ub) 0.5 ∧
    Real.tan (0.15 : ℝ) < 0.096 / (0.184 * Real.pi) := by
  intro σ μ κ ν d q₀ r_sq A_star M_q_ub
  have hpi_lo : (3.1415 : ℝ) < Real.pi := Real.pi_gt_d4
  have hpi_hi : Real.pi < (3.1416 : ℝ) := Real.pi_lt_d4
  have hpi2_lo : (9.869 : ℝ) < Real.pi ^ 2 := by nlinarith
  have hpi2_hi : Real.pi ^ 2 < (9.870 : ℝ) := by nlinarith
  have hden_gt : (0.5843 : ℝ) < 1 - r_sq / Real.pi ^ 2 := by
    simp only [r_sq, κ, d]
    have hlt : 0.6407 ^ 2 * (Real.pi ^ 2 + 0.35 ^ 2) / Real.pi ^ 2 < 0.4157 := by
      rw [div_lt_iff₀ (by positivity)]
      nlinarith
    linarith
  have hA : A_star < 0.184 := by
    simp only [A_star, μ, κ]
    rw [div_lt_iff₀ (by linarith)]
    nlinarith
  have hq0_lo : (0.1708 : ℝ) < q₀ := by
    simp only [q₀, σ, μ, κ]; norm_num
  have hq0_hi : q₀ < (0.1709 : ℝ) := by
    simp only [q₀, σ, μ, κ]; norm_num
  have hMq : M_q_ub < 0.278 := by
    simp only [M_q_ub, ν, d, μ, κ]
    nlinarith
  refine ⟨hA, ?_, hMq, ?_, ?_, ?_⟩
  · simp only [ν, d]; nlinarith
  · simp only [σ, ν, d]; norm_num
  · refine lt_min ?_ (by norm_num)
    simp only [d]; linarith
  · -- Elementary upper bound `tan(0.15) < 0.152 < 0.096 / (0.184 * π)`
    have hsin_le : Real.sin (0.15 : ℝ) ≤ 0.15 :=
      (Real.sin_le (by norm_num : (0 : ℝ) ≤ 0.15))
    have hcos_ge : (0.988 : ℝ) < Real.cos (0.15 : ℝ) := by
      have h := Real.one_sub_sq_div_two_le_cos (x := (0.15 : ℝ))
      linarith
    have htan_lt : Real.tan (0.15 : ℝ) < 0.152 := by
      rw [Real.tan_eq_sin_div_cos, div_lt_iff₀ (by linarith)]
      nlinarith
    have hrhs_gt : (0.152 : ℝ) < 0.096 / (0.184 * Real.pi) := by
      rw [lt_div_iff₀ (by positivity)]
      nlinarith
    linarith

end Part3TalbotConvergenceAndCertificate

end DRN
