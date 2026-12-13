import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Data.Complex.Basic
import Mathlib.Data.Matrix.Block
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Metzler Generators, Column-Stochastic Semigroups, and Simplex Invariance

Reusable Mathlib-style infrastructure for continuous-time finite-state Markov / phase-type
renewal generators acting on column probability vectors:

* `DRN.IsMetzler`: off-diagonal entries are nonnegative (`i ≠ j → 0 ≤ A i j`).
* `DRN.ColSumZero`: every column sums to zero (`∑ i, A i j = 0`).
* `DRN.IsColStochastic`: entrywise nonnegative with unit column sums.
* `DRN.InSimplex`: nonnegative vector summing to `1`.
* `DRN.isMetzler_exp_nonneg`: for Metzler `A` and `t ≥ 0`, `NormedSpace.exp (t • A)` is
  entrywise nonnegative (via shift `A + α I ≥ 0`).
* `DRN.colSumZero_exp_colSumOne`: for column-sum-zero `A`, `NormedSpace.exp (t • A)` has
  unit column sums for all `t : ℝ`.
* `DRN.metzler_colSumZero_exp_stochastic`: `NormedSpace.exp (t • A)` is column-stochastic
  for all `t ≥ 0`, hence leaves the probability simplex globally invariant.
* `DRN.blockDRNGenerator_metzler_colSumZero`: block-assembled renewal generator
  `A = T + B R D_exit` is Metzler and column-sum zero, so `P(t) = C exp(t A) B` is
  column-stochastic for every `t ≥ 0`.
* `DRN.simplex_nagumo_inward`: Nagumo inward-pointing boundary condition and mass
  conservation for Metzler column-sum-zero generators on the simplex.
* `DRN.gershgorin_metzler_re_nonpos` and `DRN.gershgorin_metzler_re_neg_of_ne_zero`: every
  complex eigenvalue of a Metzler column-sum-zero matrix satisfies `Re(μ) ≤ 0`, and every
  nonzero eigenvalue satisfies `Re(μ) < 0`.
* `DRN.IsIrreducibleRouting`, `DRN.perron_frobenius_colStochastic_irreducible`, and
  `DRN.perron_frobenius_colStochastic_irreducible_complex`: elementary first-principles
  Perron–Frobenius theorem for irreducible column-stochastic matrices (unique strictly positive
  stationary distribution `π ∈ Δ^{V-1}` and 1D fixed-point eigenspace over `ℝ` and `ℂ`).
-/

namespace DRN

open scoped BigOperators Matrix
open Matrix Finset

section BasicDefinitions

variable {m n : Type*} [Fintype m] [Fintype n]

/-- A real square matrix is *Metzler* if all its off-diagonal entries are nonnegative. -/
def IsMetzler (A : Matrix n n ℝ) : Prop :=
  ∀ i j : n, i ≠ j → 0 ≤ A i j

/-- A real square matrix has *zero column sums* (`1ᵀ A = 0`). -/
def ColSumZero (A : Matrix n n ℝ) : Prop :=
  ∀ j : n, ∑ i : n, A i j = 0

/-- A real matrix is *column-stochastic* if its entries are nonnegative and every column sums to `1`. -/
def IsColStochastic (M : Matrix m n ℝ) : Prop :=
  (∀ i j, 0 ≤ M i j) ∧ (∀ j, ∑ i : m, M i j = 1)

/-- A real vector lies in the probability simplex `Δ^{n-1}`. -/
def InSimplex (x : n → ℝ) : Prop :=
  (∀ i, 0 ≤ x i) ∧ ∑ i : n, x i = 1

end BasicDefinitions

section MatrixEntrywisePositivity

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k]

omit [Fintype m] [Fintype k] in
lemma entrywise_nonneg_mul {A : Matrix m n ℝ} {B : Matrix n k ℝ}
    (hA : ∀ i j, 0 ≤ A i j) (hB : ∀ i j, 0 ≤ B i j) :
    ∀ i j, 0 ≤ (A * B) i j := by
  intro i j
  rw [Matrix.mul_apply]
  exact Finset.sum_nonneg fun r _ => mul_nonneg (hA i r) (hB r j)

lemma entrywise_nonneg_pow [DecidableEq n] {A : Matrix n n ℝ}
    (hA : ∀ i j, 0 ≤ A i j) : ∀ p : ℕ, ∀ i j, 0 ≤ (A ^ p) i j
  | 0, i, j => by
    simp only [pow_zero, Matrix.one_apply]
    split_ifs <;> norm_num
  | p + 1, i, j => by
    rw [pow_succ]
    exact entrywise_nonneg_mul (entrywise_nonneg_pow hA p) hA i j

omit [Fintype k] in
lemma isColStochastic_mul {A : Matrix m n ℝ} {B : Matrix n k ℝ}
    (hA : IsColStochastic A) (hB : IsColStochastic B) :
    IsColStochastic (A * B) := by
  refine ⟨entrywise_nonneg_mul hA.1 hB.1, fun j => ?_⟩
  simp_rw [Matrix.mul_apply]
  rw [Finset.sum_comm]
  calc
    ∑ r : n, ∑ i : m, A i r * B r j
      = ∑ r : n, (∑ i : m, A i r) * B r j := by
          refine Finset.sum_congr rfl fun r _ => ?_
          rw [Finset.sum_mul]
    _ = ∑ r : n, B r j := by
          refine Finset.sum_congr rfl fun r _ => by rw [hA.2 r, one_mul]
    _ = 1 := hB.2 j

lemma isColStochastic_mulVec_simplex {M : Matrix m n ℝ} {x : n → ℝ}
    (hM : IsColStochastic M) (hx : InSimplex x) :
    InSimplex (M.mulVec x) := by
  refine ⟨fun i => ?_, ?_⟩
  · rw [Matrix.mulVec]
    exact Finset.sum_nonneg fun j _ => mul_nonneg (hM.1 i j) (hx.1 j)
  · simp_rw [Matrix.mulVec, dotProduct]
    rw [Finset.sum_comm]
    calc
      ∑ j : n, ∑ i : m, M i j * x j
        = ∑ j : n, (∑ i : m, M i j) * x j := by
            refine Finset.sum_congr rfl fun j _ => by rw [Finset.sum_mul]
      _ = ∑ j : n, x j := by
            refine Finset.sum_congr rfl fun j _ => by rw [hM.2 j, one_mul]
      _ = 1 := hx.2

omit [Fintype k] in
/-- Column-sum-zero property is preserved under right multiplication by any matrix. -/
lemma colSumZero_mul_right {A : Matrix n n ℝ} (hA : ColSumZero A) (B : Matrix n k ℝ) :
    ∀ j : k, ∑ i : n, (A * B) i j = 0 := by
  intro j
  simp_rw [Matrix.mul_apply]
  rw [Finset.sum_comm]
  calc
    ∑ r : n, ∑ i : n, A i r * B r j
      = ∑ r : n, (∑ i : n, A i r) * B r j := by
          refine Finset.sum_congr rfl fun r _ => by rw [Finset.sum_mul]
    _ = ∑ r : n, 0 * B r j := by
          refine Finset.sum_congr rfl fun r _ => by rw [hA r]
    _ = 0 := by simp

lemma colSumZero_smul {A : Matrix n n ℝ} (hA : ColSumZero A) (c : ℝ) :
    ColSumZero (c • A) := by
  intro j
  simp_rw [Matrix.smul_apply, smul_eq_mul, ← Finset.mul_sum, hA j, mul_zero]

lemma colSumZero_pow_succ [DecidableEq n] {A : Matrix n n ℝ} (hA : ColSumZero A) (p : ℕ) :
    ColSumZero (A ^ (p + 1)) := by
  intro j
  rw [pow_succ']
  exact colSumZero_mul_right hA (A ^ p) j

end MatrixEntrywisePositivity

section MatrixExponentialSemigroup

variable {n : Type*} [Fintype n] [DecidableEq n]

private lemma matrix_exp_entry_eq_tsum (B : Matrix n n ℝ) (i j : n) :
    NormedSpace.exp B i j = ∑' k : ℕ, ((k.factorial : ℝ)⁻¹ * (B ^ k) i j) := by
  letI : NormedRing (Matrix n n ℝ) := Matrix.linftyOpNormedRing
  letI : NormedAlgebra ℝ (Matrix n n ℝ) := Matrix.linftyOpNormedAlgebra
  have hsum : HasSum (fun k : ℕ => (k.factorial : ℝ)⁻¹ • B ^ k) (NormedSpace.exp B) := by
    rw [NormedSpace.exp_eq_tsum ℝ]
    exact (NormedSpace.expSeries_summable' (𝕂 := ℝ) B).hasSum
  let ev : Matrix n n ℝ →L[ℝ] ℝ :=
    LinearMap.toContinuousLinearMap
      { toFun := fun M => M i j
        map_add' := fun _ _ => rfl
        map_smul' := fun _ _ => rfl }
  have hev := hsum.map ev ev.continuous
  simpa [ev, Matrix.smul_apply, smul_eq_mul] using hev.tsum_eq.symm

/-- If every entry of `B` is nonnegative, then every entry of `exp B` is nonnegative. -/
theorem exp_nonneg_of_entrywise_nonneg {B : Matrix n n ℝ} (hB : ∀ i j, 0 ≤ B i j) :
    ∀ i j, 0 ≤ NormedSpace.exp B i j := by
  intro i j
  rw [matrix_exp_entry_eq_tsum]
  refine tsum_nonneg fun k => mul_nonneg (inv_nonneg.mpr (Nat.cast_nonneg _)) ?_
  exact entrywise_nonneg_pow hB k i j

/-- For any Metzler matrix `A` and `t ≥ 0`, `exp (t • A)` is entrywise nonnegative. -/
theorem isMetzler_exp_nonneg {A : Matrix n n ℝ} (hA : IsMetzler A) {t : ℝ} (ht : 0 ≤ t) :
    ∀ i j, 0 ≤ NormedSpace.exp (t • A) i j := by
  let α : ℝ := ∑ r : n, |A r r|
  have hα_ge : ∀ i : n, -A i i ≤ α := by
    intro i
    have hi : |A i i| ≤ ∑ r : n, |A r r| :=
      Finset.single_le_sum (fun r _ => abs_nonneg (A r r)) (Finset.mem_univ i)
    linarith [neg_le_abs (A i i)]
  let B : Matrix n n ℝ := t • A + (t * α) • (1 : Matrix n n ℝ)
  have hB : ∀ i j, 0 ≤ B i j := by
    intro i j
    by_cases hij : i = j
    · subst hij
      simp only [B, Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply_eq, smul_eq_mul, mul_one]
      have h1 : 0 ≤ A i i + α := by linarith [hα_ge i]
      nlinarith
    · simp only [B, Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply_ne hij, smul_eq_mul,
        mul_zero, add_zero]
      exact mul_nonneg ht (hA i j hij)
  have hcomm : Commute ((-(t * α)) • (1 : Matrix n n ℝ)) B := by
    rw [Commute, SemiconjBy]
    simp
  have hsplit : t • A = (-(t * α)) • (1 : Matrix n n ℝ) + B := by
    ext i j
    simp [B]
  have hexp_diag : NormedSpace.exp ((-(t * α)) • (1 : Matrix n n ℝ)) =
      Real.exp (-(t * α)) • (1 : Matrix n n ℝ) := by
    have hdiag : (-(t * α)) • (1 : Matrix n n ℝ) = Matrix.diagonal (fun _ : n => -(t * α)) := by
      ext i j
      by_cases hij : i = j
      · subst hij; simp
      · simp [Matrix.one_apply_ne hij, Matrix.diagonal_apply_ne _ hij]
    rw [hdiag, Matrix.exp_diagonal]
    ext i j
    by_cases hij : i = j
    · subst hij; simp [Real.exp_eq_exp_ℝ]
    · simp [Matrix.one_apply_ne hij, Matrix.diagonal_apply_ne _ hij]
  have hmul : NormedSpace.exp (t • A) =
      Real.exp (-(t * α)) • NormedSpace.exp B := by
    rw [hsplit, Matrix.exp_add_of_commute _ _ hcomm, hexp_diag, Matrix.smul_mul, Matrix.one_mul]
  intro i j
  rw [hmul, Matrix.smul_apply, smul_eq_mul]
  exact mul_nonneg (Real.exp_pos _).le (exp_nonneg_of_entrywise_nonneg hB i j)

/-- For any column-sum-zero matrix `A` and any `t : ℝ`, every column of `exp (t • A)` sums to `1`. -/
theorem colSumZero_exp_colSumOne {A : Matrix n n ℝ} (hA : ColSumZero A) (t : ℝ) :
    ∀ j : n, ∑ i : n, NormedSpace.exp (t • A) i j = 1 := by
  letI : NormedRing (Matrix n n ℝ) := Matrix.linftyOpNormedRing
  letI : NormedAlgebra ℝ (Matrix n n ℝ) := Matrix.linftyOpNormedAlgebra
  intro j
  have hsum : HasSum (fun k : ℕ => (k.factorial : ℝ)⁻¹ • (t • A) ^ k) (NormedSpace.exp (t • A)) := by
    rw [NormedSpace.exp_eq_tsum ℝ]
    exact (NormedSpace.expSeries_summable' (𝕂 := ℝ) (t • A)).hasSum
  let colSum : Matrix n n ℝ →L[ℝ] ℝ :=
    LinearMap.toContinuousLinearMap
      { toFun := fun M => ∑ i : n, M i j
        map_add' := fun M₁ M₂ => by simp [Finset.sum_add_distrib]
        map_smul' := fun c M => by simp [Finset.mul_sum] }
  have hcol := hsum.map colSum colSum.continuous
  have hterm : ∀ k : ℕ, colSum ((k.factorial : ℝ)⁻¹ • (t • A) ^ k) = if k = 0 then 1 else 0 := by
    intro k
    cases k with
    | zero =>
      simp [colSum, Matrix.one_apply]
    | succ m =>
      have hzm : ColSumZero ((t • A) ^ (m + 1)) := colSumZero_pow_succ (colSumZero_smul hA t) m
      simp [colSum, hzm j]
  have htsum := hcol.tsum_eq
  change colSum (NormedSpace.exp (t • A)) = 1
  rw [← htsum]
  simp_rw [Function.comp_apply, hterm]
  simp

/-- Any Metzler, column-sum-zero generator generates a column-stochastic semigroup `exp(t • A)`. -/
theorem metzler_colSumZero_exp_stochastic {A : Matrix n n ℝ}
    (hM : IsMetzler A) (hZ : ColSumZero A) {t : ℝ} (ht : 0 ≤ t) :
    IsColStochastic (NormedSpace.exp (t • A)) :=
  ⟨isMetzler_exp_nonneg hM ht, colSumZero_exp_colSumOne hZ t⟩

/-- Global simplex invariance for `x(t) = exp(t • A) x₀`. -/
theorem metzler_colSumZero_simplex_invariant {A : Matrix n n ℝ}
    (hM : IsMetzler A) (hZ : ColSumZero A) {t : ℝ} (ht : 0 ≤ t)
    {x₀ : n → ℝ} (hx₀ : InSimplex x₀) :
    InSimplex ((NormedSpace.exp (t • A)).mulVec x₀) :=
  isColStochastic_mulVec_simplex (metzler_colSumZero_exp_stochastic hM hZ ht) hx₀

end MatrixExponentialSemigroup

section BlockDRNGenerator

/-- Assembled block phase-type DRN generator `A = T + B R D_exit` on `Σ i : V, P i`.
For each node `i : V`, `T i` is the transient phase generator on `P i`, `b i` is the entry
distribution, and `R : Matrix V V ℝ` is the column-stochastic routing matrix. -/
def blockDRNExitFlux {V : Type*} {P : V → Type*} [∀ i, Fintype (P i)]
    (T : ∀ i, Matrix (P i) (P i) ℝ) (i : V) (p : P i) : ℝ :=
  -∑ q : P i, T i q p

/-- The assembled block DRN generator `A = T + B R D_exit` on the disjoint union of latent phases. -/
def blockDRNGenerator {V : Type*} [DecidableEq V] {P : V → Type*} [∀ i, Fintype (P i)]
    (T : ∀ i, Matrix (P i) (P i) ℝ)
    (b : ∀ i, P i → ℝ)
    (R : Matrix V V ℝ) :
    Matrix (Σ i : V, P i) (Σ i : V, P i) ℝ :=
  fun ⟨i, p⟩ ⟨j, q⟩ =>
    (if h : i = j then T j (h ▸ p) q else 0) +
      b i p * R i j * blockDRNExitFlux T j q

/-- Entry injection matrix `B` mapping observable nodes `V` into latent phases `Σ i, P i`. -/
def blockDRNEntry {V : Type*} [DecidableEq V] {P : V → Type*}
    (b : ∀ i, P i → ℝ) : Matrix (Σ i : V, P i) V ℝ :=
  fun ⟨i, p⟩ j => if i = j then b i p else 0

/-- Observation aggregation matrix `C` summing latent phases at each observable node `V`. -/
def blockDRNObs {V : Type*} [DecidableEq V] {P : V → Type*} :
    Matrix V (Σ i : V, P i) ℝ :=
  fun i ⟨j, _⟩ => if i = j then 1 else 0

/-- Assembled DRN generator `A = T + B R D_exit` is Metzler and column-sum zero. -/
theorem blockDRNGenerator_metzler_colSumZero
    {V : Type*} [Fintype V] [DecidableEq V]
    {P : V → Type*} [∀ i, Fintype (P i)] [∀ i, DecidableEq (P i)]
    (T : ∀ i, Matrix (P i) (P i) ℝ)
    (b : ∀ i, P i → ℝ)
    (R : Matrix V V ℝ)
    (hT_metz : ∀ i, IsMetzler (T i))
    (hT_exit : ∀ i p, 0 ≤ blockDRNExitFlux T i p)
    (hb : ∀ i, InSimplex (b i))
    (hR : IsColStochastic R) :
    IsMetzler (blockDRNGenerator T b R) ∧ ColSumZero (blockDRNGenerator T b R) := by
  constructor
  · intro ⟨i, p⟩ ⟨j, q⟩ hne
    simp only [blockDRNGenerator]
    have h2 : 0 ≤ b i p * R i j * blockDRNExitFlux T j q :=
      mul_nonneg (mul_nonneg ((hb i).1 p) (hR.1 i j)) (hT_exit j q)
    by_cases hij : i = j
    · subst hij
      have hpq : p ≠ q := fun h => hne (by subst h; rfl)
      simp only [↓reduceDIte]
      exact add_nonneg (hT_metz i p q hpq) h2
    · simp only [dif_neg hij, zero_add]
      exact h2
  · intro ⟨j, q⟩
    rw [Fintype.sum_sigma]
    simp only [blockDRNGenerator]
    have hsplit :
        ∑ i : V, ∑ p : P i,
          ((if h : i = j then T j (h ▸ p) q else 0) +
            b i p * R i j * blockDRNExitFlux T j q) =
        (∑ i : V, ∑ p : P i, (if h : i = j then T j (h ▸ p) q else 0)) +
        (∑ i : V, ∑ p : P i, b i p * R i j * blockDRNExitFlux T j q) := by
      simp_rw [Finset.sum_add_distrib]
    rw [hsplit]
    have hfirst :
        ∑ i : V, ∑ p : P i, (if h : i = j then T j (h ▸ p) q else 0) =
        ∑ p : P j, T j p q := by
      rw [Finset.sum_eq_single j]
      · simp
      · intro i _ hij; simp [hij]
      · intro hj; exact (hj (Finset.mem_univ j)).elim
    have hsecond :
        ∑ i : V, ∑ p : P i, b i p * R i j * blockDRNExitFlux T j q =
        blockDRNExitFlux T j q := by
      calc
        ∑ i : V, ∑ p : P i, b i p * R i j * blockDRNExitFlux T j q
          = ∑ i : V, (∑ p : P i, b i p) * (R i j * blockDRNExitFlux T j q) := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun p _ => by ring
        _ = ∑ i : V, R i j * blockDRNExitFlux T j q := by
              refine Finset.sum_congr rfl fun i _ => by rw [(hb i).2, one_mul]
        _ = (∑ i : V, R i j) * blockDRNExitFlux T j q := by rw [Finset.sum_mul]
        _ = blockDRNExitFlux T j q := by rw [hR.2 j, one_mul]
    rw [hfirst, hsecond, blockDRNExitFlux]
    ring

lemma blockDRNEntry_colStochastic
    {V : Type*} [Fintype V] [DecidableEq V]
    {P : V → Type*} [∀ i, Fintype (P i)]
    (b : ∀ i, P i → ℝ) (hb : ∀ i, InSimplex (b i)) :
    IsColStochastic (blockDRNEntry b) := by
  refine ⟨fun ⟨i, p⟩ j => ?_, fun j => ?_⟩
  · simp only [blockDRNEntry]
    split_ifs
    · exact (hb i).1 p
    · exact le_rfl
  · rw [Fintype.sum_sigma]
    rw [Finset.sum_eq_single j]
    · simp only [blockDRNEntry, ↓reduceIte]
      exact (hb j).2
    · intro i _ hij; simp [blockDRNEntry, hij]
    · intro hj; exact (hj (Finset.mem_univ j)).elim

lemma blockDRNObs_colStochastic
    {V : Type*} [Fintype V] [DecidableEq V]
    {P : V → Type*} [∀ i, Fintype (P i)] :
    IsColStochastic (blockDRNObs (V := V) (P := P)) := by
  refine ⟨fun i ⟨j, _⟩ => ?_, fun ⟨j, _⟩ => ?_⟩
  · simp only [blockDRNObs]
    split_ifs <;> norm_num
  · simp [blockDRNObs]

/-- Every column of `P(t) = C exp(t A) B` lies in the observable probability simplex `Δ^{V-1}`
for all `t ≥ 0`. -/
theorem blockDRN_occupation_colStochastic
    {V : Type*} [Fintype V] [DecidableEq V]
    {P : V → Type*} [∀ i, Fintype (P i)] [∀ i, DecidableEq (P i)]
    (T : ∀ i, Matrix (P i) (P i) ℝ)
    (b : ∀ i, P i → ℝ)
    (R : Matrix V V ℝ)
    (hT_metz : ∀ i, IsMetzler (T i))
    (hT_exit : ∀ i p, 0 ≤ blockDRNExitFlux T i p)
    (hb : ∀ i, InSimplex (b i))
    (hR : IsColStochastic R)
    {t : ℝ} (ht : 0 ≤ t) :
    IsColStochastic (blockDRNObs * NormedSpace.exp (t • blockDRNGenerator T b R) * blockDRNEntry b) := by
  have ⟨hM, hZ⟩ := blockDRNGenerator_metzler_colSumZero T b R hT_metz hT_exit hb hR
  exact isColStochastic_mul
    (isColStochastic_mul blockDRNObs_colStochastic (metzler_colSumZero_exp_stochastic hM hZ ht))
    (blockDRNEntry_colStochastic b hb)

end BlockDRNGenerator

section NagumoAndGershgorin

variable {n : Type*} [Fintype n]

/-- Nagumo inward-pointing condition and total-mass conservation on the probability simplex
for any Metzler column-sum-zero generator `A`. -/
theorem simplex_nagumo_inward {A : Matrix n n ℝ}
    (hM : IsMetzler A) (hZ : ColSumZero A) {x : n → ℝ} (hx : InSimplex x) :
    (∀ k : n, x k = 0 → 0 ≤ A.mulVec x k) ∧ ∑ k : n, A.mulVec x k = 0 := by
  constructor
  · intro k hxk
    rw [Matrix.mulVec, dotProduct]
    refine Finset.sum_nonneg fun j _ => ?_
    by_cases hkj : k = j
    · subst hkj; simp [hxk]
    · exact mul_nonneg (hM k j hkj) (hx.1 j)
  · simp_rw [Matrix.mulVec, dotProduct]
    rw [Finset.sum_comm]
    calc
      ∑ j : n, ∑ k : n, A k j * x j
        = ∑ j : n, (∑ k : n, A k j) * x j := by
            refine Finset.sum_congr rfl fun j _ => by rw [Finset.sum_mul]
      _ = ∑ j : n, 0 * x j := by
            refine Finset.sum_congr rfl fun j _ => by rw [hZ j]
      _ = 0 := by simp

/-- Gershgorin disc containment for a Metzler column-sum-zero matrix: every complex eigenvalue
`μ` lies in some disc `‖μ - A j j‖ ≤ -A j j`. -/
lemma gershgorin_metzler_disc [DecidableEq n] {A : Matrix n n ℝ}
    (hM : IsMetzler A) (hZ : ColSumZero A)
    {μ : ℂ} {w : n → ℂ} (hw : w ≠ 0)
    (heig : ∀ j : n, ∑ i : n, w i * (A i j : ℂ) = μ * w j) :
    ∃ j : n, ‖μ - (A j j : ℂ)‖ ≤ -A j j := by
  have hne_univ : (Finset.univ : Finset n).Nonempty := by
    by_contra hempty
    rw [Finset.not_nonempty_iff_eq_empty] at hempty
    apply hw
    ext i
    exact (Finset.notMem_empty i (hempty ▸ Finset.mem_univ i)).elim
  obtain ⟨j, _, hjmax⟩ := Finset.exists_max_image Finset.univ (fun i => ‖w i‖) hne_univ
  have hwj_pos : 0 < ‖w j‖ := by
    by_contra hle
    push Not at hle
    have h0 : ‖w j‖ = 0 := le_antisymm hle (norm_nonneg _)
    apply hw
    ext i
    have hi : ‖w i‖ ≤ 0 := h0 ▸ hjmax i (Finset.mem_univ i)
    exact norm_eq_zero.mp (le_antisymm hi (norm_nonneg _))
  have hsum_split :
      (μ - (A j j : ℂ)) * w j = ∑ i ∈ Finset.univ.erase j, w i * (A i j : ℂ) := by
    have h := heig j
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j)] at h
    linear_combination -h
  have hnorm_le :
      ‖μ - (A j j : ℂ)‖ * ‖w j‖ ≤ (∑ i ∈ Finset.univ.erase j, A i j) * ‖w j‖ := by
    calc
      ‖μ - (A j j : ℂ)‖ * ‖w j‖
        = ‖(μ - (A j j : ℂ)) * w j‖ := (norm_mul _ _).symm
      _ = ‖∑ i ∈ Finset.univ.erase j, w i * (A i j : ℂ)‖ := by rw [hsum_split]
      _ ≤ ∑ i ∈ Finset.univ.erase j, ‖w i * (A i j : ℂ)‖ := norm_sum_le _ _
      _ = ∑ i ∈ Finset.univ.erase j, ‖w i‖ * A i j := by
            refine Finset.sum_congr rfl fun i hi => ?_
            have hij : i ≠ j := Finset.ne_of_mem_erase hi
            rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg (hM i j hij)]
      _ ≤ ∑ i ∈ Finset.univ.erase j, ‖w j‖ * A i j := by
            refine Finset.sum_le_sum fun i hi => ?_
            have hij : i ≠ j := Finset.ne_of_mem_erase hi
            exact mul_le_mul_of_nonneg_right (hjmax i (Finset.mem_univ i)) (hM i j hij)
      _ = (∑ i ∈ Finset.univ.erase j, A i j) * ‖w j‖ := by
            rw [← Finset.mul_sum, mul_comm]
  have hdisc : ‖μ - (A j j : ℂ)‖ ≤ ∑ i ∈ Finset.univ.erase j, A i j :=
    le_of_mul_le_mul_right hnorm_le hwj_pos
  have hoff : ∑ i ∈ Finset.univ.erase j, A i j = -A j j := by
    have h := hZ j
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j)] at h
    linarith
  exact ⟨j, hoff ▸ hdisc⟩

/-- Gershgorin spectral half-plane bound: every complex eigenvalue `μ` (witnessed by a nonzero
left eigenvector `wᵀ A = μ wᵀ`) of a Metzler column-sum-zero matrix satisfies `μ.re ≤ 0`. -/
theorem gershgorin_metzler_re_nonpos [DecidableEq n] {A : Matrix n n ℝ}
    (hM : IsMetzler A) (hZ : ColSumZero A)
    {μ : ℂ} {w : n → ℂ} (hw : w ≠ 0)
    (heig : ∀ j : n, ∑ i : n, w i * (A i j : ℂ) = μ * w j) :
    μ.re ≤ 0 := by
  obtain ⟨j, hdisc⟩ := gershgorin_metzler_disc hM hZ hw heig
  have hre : μ.re - A j j ≤ ‖μ - (A j j : ℂ)‖ := by
    simpa using Complex.re_le_norm (μ - (A j j : ℂ))
  linarith

/-- Strict left half-plane spectral bound: every **nonzero** complex eigenvalue `μ ≠ 0` of a
Metzler column-sum-zero matrix satisfies `μ.re < 0` (`Proposition 3`, `spec(A) \ {0} ⊂ {Re z < 0}`). -/
theorem gershgorin_metzler_re_neg_of_ne_zero [DecidableEq n] {A : Matrix n n ℝ}
    (hM : IsMetzler A) (hZ : ColSumZero A)
    {μ : ℂ} {w : n → ℂ} (hw : w ≠ 0)
    (heig : ∀ j : n, ∑ i : n, w i * (A i j : ℂ) = μ * w j)
    (hμ : μ ≠ 0) :
    μ.re < 0 := by
  obtain ⟨j, hdisc⟩ := gershgorin_metzler_disc hM hZ hw heig
  have hle : μ.re ≤ 0 := gershgorin_metzler_re_nonpos hM hZ hw heig
  refine lt_of_le_of_ne hle fun hre0 => hμ ?_
  have hsq : ‖μ - (A j j : ℂ)‖ ^ 2 ≤ (-A j j) ^ 2 := by
    have hnn : 0 ≤ -A j j := le_trans (norm_nonneg _) hdisc
    nlinarith [norm_nonneg (μ - (A j j : ℂ))]
  have hnormSq : ‖μ - (A j j : ℂ)‖ ^ 2 = (μ.re - A j j) ^ 2 + μ.im ^ 2 := by
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
    simp [sq]
  rw [hnormSq, hre0] at hsq
  have him0 : μ.im = 0 := by nlinarith
  exact Complex.ext hre0 him0

end NagumoAndGershgorin

section PerronFrobenius

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- A column-acting routing matrix `R` is **irreducible** if its directed graph is strongly
connected: for every proper nonempty subset `S ⊂ V`, there is an edge `j → i` (`R i j > 0`)
leaving `S` (`j ∈ S`, `i ∉ S`). -/
def IsIrreducibleRouting (R : Matrix V V ℝ) : Prop :=
  ∀ S : Finset V, S.Nonempty → S ≠ Finset.univ → ∃ i ∉ S, ∃ j ∈ S, 0 < R i j

/-- For an irreducible nonnegative matrix `R`, any nonnegative fixed vector `R v = v` is either
identically zero or strictly positive everywhere. -/
lemma irreducible_fixed_nonneg_eq_zero_or_pos {R : Matrix V V ℝ}
    (hR_nn : ∀ i j, 0 ≤ R i j) (hirr : IsIrreducibleRouting R)
    {v : V → ℝ} (hv_nn : ∀ i, 0 ≤ v i) (hfix : R.mulVec v = v) :
    v = 0 ∨ ∀ i, 0 < v i := by
  let S : Finset V := Finset.univ.filter fun i => 0 < v i
  by_cases hSne : S.Nonempty
  · by_cases hSuniv : S = Finset.univ
    · right
      intro i
      have hi : i ∈ S := hSuniv.symm ▸ Finset.mem_univ i
      exact (Finset.mem_filter.mp hi).2
    · exfalso
      obtain ⟨i, hiS, j, hjS, hRij⟩ := hirr S hSne hSuniv
      have hvi0 : v i = 0 := by
        have hnot : ¬ (0 < v i) := fun hp => hiS (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hp⟩)
        linarith [hv_nn i]
      have hvj_pos : 0 < v j := (Finset.mem_filter.mp hjS).2
      have hfix_i : ∑ k : V, R i k * v k = v i := congrFun hfix i
      have hterm_le : R i j * v j ≤ ∑ k : V, R i k * v k :=
        Finset.single_le_sum (fun k _ => mul_nonneg (hR_nn i k) (hv_nn k)) (Finset.mem_univ j)
      have hpos : 0 < R i j * v j := mul_pos hRij hvj_pos
      linarith
  · left
    ext i
    simp only [Pi.zero_apply]
    have hnot : ¬ (0 < v i) := fun hp => hSne ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, hp⟩⟩
    linarith [hv_nn i]

omit [DecidableEq V] in
/-- For a column-stochastic matrix `R`, if `R f = f` then `R |f| = |f|`. -/
lemma colStochastic_fixed_abs {R : Matrix V V ℝ} (hR : IsColStochastic R)
    {f : V → ℝ} (hfix : R.mulVec f = f) :
    R.mulVec (fun i => |f i|) = fun i => |f i| := by
  have hle : ∀ i : V, |f i| ≤ (R.mulVec (fun j => |f j|)) i := by
    intro i
    have hi : f i = ∑ j : V, R i j * f j := (congrFun hfix i).symm
    rw [hi]
    calc
      |∑ j : V, R i j * f j|
        ≤ ∑ j : V, |R i j * f j| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j : V, R i j * |f j| := by
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [abs_mul, abs_of_nonneg (hR.1 i j)]
      _ = (R.mulVec (fun j => |f j|)) i := rfl
  have hsum : ∑ i : V, |f i| = ∑ i : V, (R.mulVec (fun j => |f j|)) i := by
    simp only [Matrix.mulVec, dotProduct]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.sum_mul, hR.2 j, one_mul]
  have heq : ∀ i ∈ (Finset.univ : Finset V), |f i| = (R.mulVec (fun j => |f j|)) i :=
    (Finset.sum_eq_sum_iff_of_le (fun i _ => hle i)).mp hsum
  ext i
  exact (heq i (Finset.mem_univ i)).symm

/-- **First-principles Perron–Frobenius theorem for irreducible column-stochastic matrices**:
every irreducible column-stochastic matrix `R` on a nonempty finite state space `V` admits a
unique stationary distribution `π ∈ Δ^{V-1}` which is strictly positive (`∀ i, 0 < π i`),
satisfies `R *ᵥ π = π`, and spans the entire fixed-point eigenspace `ker (I - R)`. -/
theorem perron_frobenius_colStochastic_irreducible [Nonempty V]
    {R : Matrix V V ℝ} (hR : IsColStochastic R) (hirr : IsIrreducibleRouting R) :
    ∃ π : V → ℝ,
      InSimplex π ∧
      (∀ i : V, 0 < π i) ∧
      R.mulVec π = π ∧
      (∀ f : V → ℝ, ((1 : Matrix V V ℝ) - R).mulVec f = 0 ↔ ∃ c : ℝ, f = c • π) := by
  -- Step 1: `1ᵀ (I - R) = 0`, so `(I - R)ᵀ *ᵥ 1 = 0`, hence `det (I - R) = 0`, giving nonzero `f₀`
  have hdet0 : ((1 : Matrix V V ℝ) - R).det = 0 := by
    have hT_vec : ((1 : Matrix V V ℝ) - R)ᵀ.mulVec (fun _ => (1 : ℝ)) = 0 := by
      ext j
      simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, Matrix.sub_apply,
        Matrix.one_apply, mul_one, Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ,
        ↓reduceIte, hR.2 j, sub_self, Pi.zero_apply]
    have hone_ne : (fun _ : V => (1 : ℝ)) ≠ 0 := by
      intro h
      obtain ⟨v₀⟩ := ‹Nonempty V›
      have hv := congrFun h v₀
      norm_num at hv
    have hTdet0 : ((1 : Matrix V V ℝ) - R)ᵀ.det = 0 := by
      by_contra hne
      have hu : IsUnit ((1 : Matrix V V ℝ) - R)ᵀ.det := isUnit_iff_ne_zero.mpr hne
      have h0 : (fun _ : V => (1 : ℝ)) = 0 := by
        have hm := congrArg (((1 : Matrix V V ℝ) - R)ᵀ⁻¹.mulVec) hT_vec
        rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hu, Matrix.one_mulVec,
          Matrix.mulVec_zero] at hm
        exact hm
      exact hone_ne h0
    rwa [Matrix.det_transpose] at hTdet0
  have hex_ker : ∃ f : V → ℝ, f ≠ 0 ∧ ((1 : Matrix V V ℝ) - R).mulVec f = 0 := by
    by_contra hall
    push Not at hall
    have hinj : Function.Injective ((1 : Matrix V V ℝ) - R).mulVecLin := by
      rw [← LinearMap.ker_eq_bot, Submodule.eq_bot_iff]
      intro f hf
      by_contra hne
      exact hall f hne hf
    have hbij : Function.Bijective ((1 : Matrix V V ℝ) - R).mulVecLin :=
      ⟨hinj, LinearMap.injective_iff_surjective.mp hinj⟩
    have hu : IsUnit ((1 : Matrix V V ℝ) - R).det := by
      rw [← Matrix.isUnit_iff_isUnit_det]
      let hlin := LinearEquiv.ofBijective _ hbij
      let B : Matrix V V ℝ := LinearMap.toMatrix' hlin.symm.toLinearMap
      have hAB : ((1 : Matrix V V ℝ) - R) * B = 1 := by
        apply Matrix.toLin'.injective
        apply LinearMap.ext
        intro v
        rw [Matrix.toLin'_mul, LinearMap.comp_apply, Matrix.toLin'_toMatrix',
          Matrix.toLin'_one, LinearMap.id_apply]
        exact hlin.apply_symm_apply v
      have hBA : B * ((1 : Matrix V V ℝ) - R) = 1 := by
        apply Matrix.toLin'.injective
        apply LinearMap.ext
        intro v
        rw [Matrix.toLin'_mul, LinearMap.comp_apply, Matrix.toLin'_toMatrix',
          Matrix.toLin'_one, LinearMap.id_apply]
        exact hlin.symm_apply_apply v
      exact ⟨⟨(1 : Matrix V V ℝ) - R, B, hAB, hBA⟩, rfl⟩
    exact hu.ne_zero hdet0
  obtain ⟨f₀, hf₀_ne, hf₀_ker⟩ := hex_ker
  have hf₀_fix : R.mulVec f₀ = f₀ := by
    have h := hf₀_ker
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_zero] at h
    exact h.symm
  -- Step 2: `|f₀|` is a strictly positive fixed vector; normalize to `π ∈ Δ^{V-1}`
  have habs_fix : R.mulVec (fun i => |f₀ i|) = fun i => |f₀ i| :=
    colStochastic_fixed_abs hR hf₀_fix
  have habs_pos : ∀ i : V, 0 < |f₀ i| := by
    rcases irreducible_fixed_nonneg_eq_zero_or_pos hR.1 hirr (fun i => abs_nonneg _) habs_fix with
      h0 | hpos
    · exfalso
      apply hf₀_ne
      ext i
      exact abs_eq_zero.mp (congrFun h0 i)
    · exact hpos
  let Z : ℝ := ∑ i : V, |f₀ i|
  have hZ_pos : 0 < Z := Finset.sum_pos (fun i _ => habs_pos i) Finset.univ_nonempty
  let π : V → ℝ := fun i => |f₀ i| / Z
  have hπ_pos : ∀ i : V, 0 < π i := fun i => div_pos (habs_pos i) hZ_pos
  have hπ_simplex : InSimplex π := by
    refine ⟨fun i => (hπ_pos i).le, ?_⟩
    simp only [π, ← Finset.sum_div]
    exact div_self hZ_pos.ne'
  have hπ_fix : R.mulVec π = π := by
    have hsm : π = Z⁻¹ • (fun i => |f₀ i|) := by ext i; simp [π, div_eq_inv_mul]
    rw [hsm, Matrix.mulVec_smul, habs_fix]
  refine ⟨π, hπ_simplex, hπ_pos, hπ_fix, ?_⟩
  -- Step 3: 1D eigenspace via minimum-ratio subtraction
  intro f
  constructor
  · intro hf_ker
    have hf_fix : R.mulVec f = f := by
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_zero] at hf_ker
      exact hf_ker.symm
    obtain ⟨i₀, _, hi₀_min⟩ :=
      Finset.exists_min_image Finset.univ (fun i => f i / π i) Finset.univ_nonempty
    let c : ℝ := f i₀ / π i₀
    let v : V → ℝ := f - c • π
    have hv_nn : ∀ i : V, 0 ≤ v i := by
      intro i
      have hle : c ≤ f i / π i := hi₀_min i (Finset.mem_univ i)
      have hmul : c * π i ≤ f i := (le_div_iff₀ (hπ_pos i)).mp hle
      simp only [v, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      linarith
    have hv_fix : R.mulVec v = v := by
      simp only [v, Matrix.mulVec_sub, Matrix.mulVec_smul, hf_fix, hπ_fix]
    have hv_i0 : v i₀ = 0 := by
      simp only [v, c, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      rw [div_mul_cancel₀ _ (hπ_pos i₀).ne', sub_self]
    rcases irreducible_fixed_nonneg_eq_zero_or_pos hR.1 hirr hv_nn hv_fix with hv0 | hvpos
    · refine ⟨c, ?_⟩
      ext i
      have hi := congrFun hv0 i
      simp only [v, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply, sub_eq_zero] at hi
      exact hi
    · exact absurd hv_i0 (hvpos i₀).ne'
  · rintro ⟨c, rfl⟩
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.mulVec_smul, hπ_fix, sub_self]

/-- Complex lift of Perron–Frobenius: for an irreducible column-stochastic real matrix `R`,
the complex fixed-point eigenspace of `R` is 1-dimensional and spanned by the strictly positive
real stationary distribution `π`. -/
theorem perron_frobenius_colStochastic_irreducible_complex [Nonempty V]
    {R : Matrix V V ℝ} (hR : IsColStochastic R) (hirr : IsIrreducibleRouting R) :
    ∃ π : V → ℝ,
      InSimplex π ∧
      (∀ i : V, 0 < π i) ∧
      R.mulVec π = π ∧
      (∀ f : V → ℂ, (R.map Complex.ofReal).mulVec f = f ↔
        ∃ c : ℂ, f = c • fun i => (π i : ℂ)) := by
  obtain ⟨π, hsimp, hpos, hfix, hker⟩ := perron_frobenius_colStochastic_irreducible hR hirr
  refine ⟨π, hsimp, hpos, hfix, fun f => ?_⟩
  constructor
  · intro hRf
    have hre : ((1 : Matrix V V ℝ) - R).mulVec (fun i => (f i).re) = 0 := by
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_zero]
      ext i
      have hi := congrArg Complex.re (congrFun hRf i)
      simp only [Matrix.mulVec, dotProduct, Matrix.map_apply, Complex.re_sum,
        Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero] at hi
      exact hi.symm
    have him : ((1 : Matrix V V ℝ) - R).mulVec (fun i => (f i).im) = 0 := by
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_zero]
      ext i
      have hi := congrArg Complex.im (congrFun hRf i)
      simp only [Matrix.mulVec, dotProduct, Matrix.map_apply, Complex.im_sum,
        Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, zero_mul, add_zero] at hi
      exact hi.symm
    obtain ⟨c₁, hc₁⟩ := (hker _).mp hre
    obtain ⟨c₂, hc₂⟩ := (hker _).mp him
    refine ⟨(c₁ : ℂ) + (c₂ : ℂ) * Complex.I, ?_⟩
    ext i
    apply Complex.ext
    · have hi := congrFun hc₁ i
      simp only [Pi.smul_apply, smul_eq_mul] at hi
      simp [hi]
    · have hi := congrFun hc₂ i
      simp only [Pi.smul_apply, smul_eq_mul] at hi
      simp [hi]
  · rintro ⟨c, rfl⟩
    rw [Matrix.mulVec_smul]
    congr 1
    ext i
    have hi := congrFun hfix i
    simp only [Matrix.mulVec, dotProduct] at hi
    simp only [Matrix.mulVec, dotProduct, Matrix.map_apply]
    rw [← Complex.ofReal_inj] at hi
    simpa [Complex.ofReal_sum, Complex.ofReal_mul] using hi

end PerronFrobenius

end DRN
