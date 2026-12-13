import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Charpoly.Basic
import Mathlib.LinearAlgebra.Charpoly.ToMatrix
import Mathlib.Analysis.Complex.Polynomial.Basic
import Mathlib.LinearAlgebra.Eigenspace.Basic
import Mathlib.LinearAlgebra.Eigenspace.Triangularizable
import Mathlib.Algebra.Polynomial.FieldDivision
import Mathlib.Algebra.GCDMonoid.Finset
import Mathlib.Algebra.EuclideanDomain.Basic
import Mathlib.Tactic
import DRN.MathlibExt.MetzlerSemigroup
import DRN.MathlibExt.RationalTransfer

/-!
# Predictive Minimality, Balanced Hidden Fluxes, and Common Survival Zeros (Theorems 1 & 2)

Complete Lean 4 formalization of Supplementary Section B.1 of
*Differentiable renewal networks for learning interpretable non-Markovian dynamics*:

* **Theorem 1 (`thm:balance`)** — Occupation minimality via balanced hidden fluxes:
  * `DRN.LocalClock.localClock_Z_maps_to_H`: local balanced generator `Z_i = T_i + b_i d_iᵀ` satisfies
    `c_iᵀ Z_i = 0` identically and hence preserves `H_i = ker c_iᵀ`.
  * `DRN.LocalClock.localClock_det_Z_eq` & `DRN.LocalClock.localClock_survival_eq_ratio`: via the
    matrix determinant lemma and block triangularization,
    `det(s I - Z_i) = det(s I - T_i) * (s * S_i(s)) = s * charpoly(Z_i|_{H_i})(s)`, giving
    `S_i(s) = charpoly(Z_i|_{H_i})(s) / charpoly(T_i)(s)`.
  * `DRN.LocalClock.localClock_survival_coprime_of_minimal`: local PBH controllability + PBH
    observability implies `charpoly(Z_i|_{H_i})` and `charpoly(T_i)` are coprime over `ℂ`.
  * `DRN.LocalClock.localClock_pbh_observable`: PBH observability of `(c_iᵀ, T_i)` implies PBH
    observability of `(d_iᵀ|_{H_i}, Z_i|_{H_i})`.
  * `DRN.ClockNetwork.reachable_of_local_reachable`: state-feedback invariance of reachability
    under `A = T + B ∘ J`, proving `(A, B)` is reachable whenever every local clock `(T_i, b_i)` is.
  * `DRN.ClockNetwork.mem_unobsSubspace_iff` & `DRN.ClockNetwork.thm_balance_dimension`: under
    `C ∘ B = I_V`, the largest `A`-invariant subspace inside `ker C = H` equals
    `⋂_{q=0}^{h-1} ker (M_fl ∘ Z^q)` (`⊥` if `h = 0`), giving exact occupation dimension
    `d_occ = ∑_i n_i - dim ⋂_{q=0}^{h-1} ker (M_fl ∘ Z^q)`.
  * `DRN.thm_balance_dag_criterion`: over `ℂ`, if for every `ζ ∈ ℂ` the zero-node set
    `{i : N_i(ζ) = 0}` induces a finite DAG without self-loops on active flux edges
    `{j → i : d_{ji} ≠ 0}`, then `U_unobs = ⊥` and `d_occ = ∑_i n_i`.

* **Theorem 2 (`thm:gcd`)** — Common survival-zero formula:
  * `DRN.recKer_finrank`: for any nonzero polynomial `P ∈ ℂ[X]`, the linear-recurrence shift kernel
    `recKer P = {g : ℕ → ℂ | P(S) g = 0}` has exact dimension `P.natDegree`.
  * `DRN.recKer_polyListGcd`: finite intersection `⋂_i recKer (N_i) = recKer (gcd_i N_i)` via
    Bézout's identity in the Euclidean domain `ℂ[X]`.
  * `DRN.thm_gcd_common_survival_zero` & `DRN.thm_gcd_common_survival_zero_irreducible`: under
    irreducible duration-independent column-stochastic routing `R` (with Perron–Frobenius proved
    internally via `perron_frobenius_colStochastic_irreducible_complex`), invisible hidden
    trajectories balance fluxes proportionally to `π` and satisfy
    `d_occ = ∑_i n_i - deg gcd(N_1, …, N_V)`.
  * `DRN.thm_gcd_identical_clocks` & `DRN.erlang16_three_cycle_occ_dim`: for `V` identical
    order-`n` clocks, `d_occ = V * n - (n - 1)`, instantiated on the actual constructed 48-state
    3-cycle Erlang-16 `ClockNetwork` (`48 → 33`, `15` canceled modes).
-/

namespace DRN

open scoped BigOperators Matrix
open Matrix Polynomial

/-! ### Section 1: Linear-recurrence shift kernels and Bézout GCD intersection -/

section ShiftRecurrence

/-- Left-shift linear endomorphism `(shiftOp g) k = g (k + 1)` on scalar sequences `ℕ → K`. -/
def shiftOp (K : Type*) [Field K] : (ℕ → K) →ₗ[K] (ℕ → K) where
  toFun g k := g (k + 1)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

@[simp]
lemma shiftOp_pow_apply {K : Type*} [Field K] (m : ℕ) (g : ℕ → K) (k : ℕ) :
    ((shiftOp K ^ m) g) k = g (k + m) := by
  induction m generalizing k with
  | zero => simp
  | succ m ih =>
    rw [pow_succ', Module.End.mul_apply]
    change ((shiftOp K ^ m) g) (k + 1) = g (k + (m + 1))
    rw [ih (k + 1)]
    congr 1; omega

/-- Action of a polynomial `P ∈ K[X]` via the shift operator `shiftOp K`. -/
noncomputable def polyShift {K : Type*} [Field K] (P : K[X]) : (ℕ → K) →ₗ[K] (ℕ → K) :=
  Polynomial.aeval (shiftOp K) P

lemma polyShift_mul {K : Type*} [Field K] (P Q : K[X]) :
    polyShift (P * Q) = polyShift P ∘ₗ polyShift Q := by
  ext g n
  simp [polyShift, map_mul, Module.End.mul_apply]

lemma polyShift_add {K : Type*} [Field K] (P Q : K[X]) :
    polyShift (P + Q) = polyShift P + polyShift Q := by
  simp [polyShift, map_add]

/-- Kernel of `P(shiftOp)` on `ℕ → K`: the space of all solutions to the homogeneous linear
recurrence with characteristic polynomial `P`. -/
noncomputable def recKer {K : Type*} [Field K] (P : K[X]) : Submodule K (ℕ → K) :=
  LinearMap.ker (polyShift P)

lemma mem_recKer_iff {K : Type*} [Field K] {P : K[X]} {g : ℕ → K} :
    g ∈ recKer P ↔ ∀ n : ℕ, ∑ k ∈ Finset.range (P.natDegree + 1), P.coeff k * g (n + k) = 0 := by
  rw [recKer, LinearMap.mem_ker, polyShift]
  rw [Polynomial.aeval_eq_sum_range' (Nat.lt_succ_self P.natDegree)]
  simp only [LinearMap.sum_apply, LinearMap.smul_apply]
  constructor
  · intro h n
    have hn := congrFun h n
    simpa [Finset.sum_apply, shiftOp_pow_apply] using hn
  · intro h
    funext n
    simpa [Finset.sum_apply, shiftOp_pow_apply] using h n

lemma recKer_le_of_dvd {K : Type*} [Field K] {P Q : K[X]} (h : P ∣ Q) :
    recKer P ≤ recKer Q := by
  rcases h with ⟨R, rfl⟩
  intro g hg
  rw [recKer, LinearMap.mem_ker] at hg ⊢
  rw [mul_comm, polyShift_mul, LinearMap.comp_apply, hg, map_zero]

lemma recKer_gcd_eq_inf {K : Type*} [Field K] [DecidableEq K] (P Q : K[X]) :
    recKer (EuclideanDomain.gcd P Q) = recKer P ⊓ recKer Q := by
  apply le_antisymm
  · exact le_inf (recKer_le_of_dvd (EuclideanDomain.gcd_dvd_left P Q))
      (recKer_le_of_dvd (EuclideanDomain.gcd_dvd_right P Q))
  · intro g ⟨hgP, hgQ⟩
    change polyShift P g = 0 at hgP
    change polyShift Q g = 0 at hgQ
    change polyShift (EuclideanDomain.gcd P Q) g = 0
    rw [EuclideanDomain.gcd_eq_gcd_ab P Q, polyShift_add, polyShift_mul, polyShift_mul]
    simp only [LinearMap.add_apply, LinearMap.comp_apply]
    have h1 : polyShift (EuclideanDomain.gcdA P Q) (polyShift P g) = 0 := by rw [hgP, map_zero]
    have h2 : polyShift (EuclideanDomain.gcdB P Q) (polyShift Q g) = 0 := by rw [hgQ, map_zero]
    have hP : polyShift P (polyShift (EuclideanDomain.gcdA P Q) g) =
        polyShift (EuclideanDomain.gcdA P Q) (polyShift P g) := by
      rw [← LinearMap.comp_apply, ← polyShift_mul, mul_comm, polyShift_mul, LinearMap.comp_apply]
    have hQ : polyShift Q (polyShift (EuclideanDomain.gcdB P Q) g) =
        polyShift (EuclideanDomain.gcdB P Q) (polyShift Q g) := by
      rw [← LinearMap.comp_apply, ← polyShift_mul, mul_comm, polyShift_mul, LinearMap.comp_apply]
    rw [hP, hQ, h1, h2, add_zero]

/-- Folded Euclidean GCD of a finite family of polynomials over a field. -/
noncomputable def polyListGcd {K : Type*} [Field K] [DecidableEq K] : List K[X] → K[X]
  | [] => 0
  | P :: Ps => EuclideanDomain.gcd P (polyListGcd Ps)

lemma polyListGcd_dvd {K : Type*} [Field K] [DecidableEq K] :
    ∀ (L : List K[X]) {P : K[X]}, P ∈ L → polyListGcd L ∣ P
  | [], _, h => by simp at h
  | Q :: Qs, P, h => by
    simp only [List.mem_cons] at h
    rcases h with hPQ | hmem
    · subst hPQ; exact EuclideanDomain.gcd_dvd_left P (polyListGcd Qs)
    · exact dvd_trans (EuclideanDomain.gcd_dvd_right Q (polyListGcd Qs)) (polyListGcd_dvd Qs hmem)

lemma dvd_polyListGcd {K : Type*} [Field K] [DecidableEq K] :
    ∀ (L : List K[X]) {D : K[X]}, (∀ P ∈ L, D ∣ P) → D ∣ polyListGcd L
  | [], _, _ => dvd_zero _
  | Q :: Qs, D, h => by
    apply EuclideanDomain.dvd_gcd
    · exact h Q (by simp)
    · exact dvd_polyListGcd Qs fun P hP => h P (by simp [hP])

lemma recKer_polyListGcd {K : Type*} [Field K] [DecidableEq K] :
    ∀ (L : List K[X]), recKer (polyListGcd L) = ⨅ P ∈ L, recKer P
  | [] => by
    ext g
    simp [polyListGcd, recKer, polyShift]
  | Q :: Qs => by
    rw [polyListGcd, recKer_gcd_eq_inf, recKer_polyListGcd Qs]
    ext g
    simp

lemma polyListGcd_ne_zero {K : Type*} [Field K] [DecidableEq K]
    {L : List K[X]} {P : K[X]} (hmem : P ∈ L) (hP : P ≠ 0) :
    polyListGcd L ≠ 0 := by
  intro h0
  have hdvd := polyListGcd_dvd L hmem
  rw [h0, zero_dvd_iff] at hdvd
  exact hP hdvd

/-- Recurrence-extension builder: given a monic polynomial `P` of degree `d` and initial values
`v : Fin d → K`, construct the unique sequence `g : ℕ → K` in `recKer P` matching `v` on
`0, …, d - 1`. -/
noncomputable def extendRecClean {K : Type*} [Field K] (P : K[X])
    (v : Fin P.natDegree → K) : ℕ → K :=
  Nat.strongRec fun n ih =>
    if h : n < P.natDegree then v ⟨n, h⟩
    else -∑ k : Fin P.natDegree,
      P.coeff k.val * ih (n - P.natDegree + k.val) (by omega)

lemma extendRecClean_lt {K : Type*} [Field K] (P : K[X]) (v : Fin P.natDegree → K)
    (k : Fin P.natDegree) : extendRecClean P v k.val = v k := by
  unfold extendRecClean
  rw [Nat.strongRec_eq]
  simp [k.isLt]

lemma extendRecClean_ge {K : Type*} [Field K] (P : K[X]) (v : Fin P.natDegree → K)
    {n : ℕ} (hn : P.natDegree ≤ n) :
    extendRecClean P v n =
      -∑ k : Fin P.natDegree, P.coeff k.val * extendRecClean P v (n - P.natDegree + k.val) := by
  conv_lhs => unfold extendRecClean; rw [Nat.strongRec_eq]
  have hnot : ¬ n < P.natDegree := Nat.not_lt.mpr hn
  simp [hnot, extendRecClean]

lemma extendRecClean_mem_recKer {K : Type*} [Field K] {P : K[X]} (hP : P.Monic)
    (v : Fin P.natDegree → K) :
    extendRecClean P v ∈ recKer P := by
  rw [mem_recKer_iff]
  intro n
  rw [Finset.sum_range_succ, hP.coeff_natDegree, one_mul]
  have hge : P.natDegree ≤ n + P.natDegree := Nat.le_add_left _ _
  rw [extendRecClean_ge P v hge]
  have hsub : n + P.natDegree - P.natDegree = n := Nat.add_sub_cancel n P.natDegree
  simp_rw [hsub]
  rw [← Fin.sum_univ_eq_sum_range (fun k => P.coeff k * extendRecClean P v (n + k))]
  ring

/-- Initial-condition evaluation map `recKer P →ₗ[K] (Fin P.natDegree → K)` is a linear
isomorphism whenever `P` is monic (`P ≠ 0` over a field). -/
noncomputable def recKerInitEquiv {K : Type*} [Field K] {P : K[X]} (hP : P.Monic) :
    recKer P ≃ₗ[K] (Fin P.natDegree → K) := by
  let f : recKer P →ₗ[K] (Fin P.natDegree → K) :=
    { toFun := fun g k => g.1 k.val
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  refine LinearEquiv.ofBijective f ⟨?_, ?_⟩
  · -- Injectivity by strong induction on `n`
    rw [← LinearMap.ker_eq_bot]
    rw [Submodule.eq_bot_iff]
    intro g hg
    ext n
    have hg0 : ∀ k : Fin P.natDegree, g.1 k.val = 0 := fun k => congrFun hg k
    have hrec := (mem_recKer_iff.mp g.2)
    induction n using Nat.strong_induction_on with
    | h n ih =>
      by_cases hlt : n < P.natDegree
      · exact hg0 ⟨n, hlt⟩
      · have hge : P.natDegree ≤ n := Nat.le_of_not_lt hlt
        have hstep := hrec (n - P.natDegree)
        rw [Finset.sum_range_succ, hP.coeff_natDegree, one_mul, Nat.sub_add_cancel hge] at hstep
        have hsum0 : ∑ k ∈ Finset.range P.natDegree, P.coeff k * g.1 (n - P.natDegree + k) = 0 := by
          refine Finset.sum_eq_zero fun k hk => ?_
          have hklt : k < P.natDegree := Finset.mem_range.mp hk
          simp [ih (n - P.natDegree + k) (by omega)]
        rw [hsum0, zero_add] at hstep
        exact hstep
  · -- Surjectivity via `extendRecClean`
    intro v
    refine ⟨⟨extendRecClean P v, extendRecClean_mem_recKer hP v⟩, ?_⟩
    ext k
    exact extendRecClean_lt P v k

/-- Exact dimension of the linear-recurrence kernel for any nonzero polynomial `P ∈ K[X]`:
`finrank K (recKer P) = P.natDegree`. -/
theorem recKer_finrank {K : Type*} [Field K] {P : K[X]} (hP : P ≠ 0) :
    Module.finrank K (recKer P) = P.natDegree := by
  let Q : K[X] := Polynomial.C (P.leadingCoeff⁻¹) * P
  have hlc : P.leadingCoeff ≠ 0 := Polynomial.leadingCoeff_ne_zero.mpr hP
  have hQ_monic : Q.Monic := by
    rw [Polynomial.Monic, Polynomial.leadingCoeff_mul, Polynomial.leadingCoeff_C]
    exact inv_mul_cancel₀ hlc
  have hQ_deg : Q.natDegree = P.natDegree := by
    rw [Polynomial.natDegree_mul (by simp [hlc]) hP, Polynomial.natDegree_C, zero_add]
  have heq : recKer P = recKer Q := by
    apply le_antisymm
    · exact recKer_le_of_dvd ⟨Polynomial.C P.leadingCoeff⁻¹, by ring⟩
    · refine recKer_le_of_dvd ⟨Polynomial.C P.leadingCoeff, ?_⟩
      calc
        P = 1 * P := (one_mul P).symm
        _ = Polynomial.C (P.leadingCoeff⁻¹ * P.leadingCoeff) * P := by
              rw [inv_mul_cancel₀ hlc, map_one]
        _ = Q * Polynomial.C P.leadingCoeff := by
              simp only [Q, map_mul]; ring
  rw [heq, (recKerInitEquiv hQ_monic).finrank_eq, Module.finrank_fin_fun, hQ_deg]

end ShiftRecurrence

/-! ### Section 2: Local clock linear realization and Theorem 1 Steps 1–2 -/

section LocalClockStructure

variable {K : Type*} [Field K]

/-- Linear realization `(T, b, cᵀ)` of a local node clock of order `m` with `cᵀ b = 1`. -/
structure LocalClock (K : Type*) [Field K] (m : ℕ) where
  T : Matrix (Fin m) (Fin m) K
  b : Fin m → K
  c : Fin m → K
  hcb : dotProduct c b = 1

namespace LocalClock

variable {m : ℕ} (cl : LocalClock K m)

/-- Exit-rate row vector `dᵀ = -cᵀ T`, represented as `d = -Tᵀ c`. -/
def exitVec : Fin m → K := -(cl.Tᵀ.mulVec cl.c)

lemma dotProduct_exitVec (v : Fin m → K) :
    dotProduct cl.exitVec v = -dotProduct cl.c (cl.T.mulVec v) := by
  simp only [exitVec, neg_dotProduct]
  congr 1
  rw [Matrix.dotProduct_mulVec, ← Matrix.vecMul_transpose, Matrix.transpose_transpose]

/-- Within-node flux-balanced operator `Z = T + b dᵀ`. -/
def Zmat : Matrix (Fin m) (Fin m) K :=
  cl.T + Matrix.of (fun i j => cl.b i * cl.exitVec j)

lemma Zmat_mulVec (v : Fin m → K) :
    cl.Zmat.mulVec v = cl.T.mulVec v + (dotProduct cl.exitVec v) • cl.b := by
  rw [Zmat, Matrix.add_mulVec]
  ext i
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec, dotProduct, Matrix.of_apply]
  congr 1
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => by ring

/-- Instantaneous observation functional `v ↦ cᵀ v`. -/
def obsLin : (Fin m → K) →ₗ[K] K where
  toFun v := dotProduct cl.c v
  map_add' u v := dotProduct_add cl.c u v
  map_smul' a v := by simp [dotProduct_smul]

/-- Hidden within-node subspace `H = ker cᵀ`. -/
def hiddenSubspace : Submodule K (Fin m → K) :=
  LinearMap.ker cl.obsLin

lemma mem_hiddenSubspace {v : Fin m → K} :
    v ∈ cl.hiddenSubspace ↔ dotProduct cl.c v = 0 := Iff.rfl

/-- `cᵀ (Z v) = 0` for every vector `v`, so `Z` maps all of `K^m` into `H = ker cᵀ`
and in particular preserves `H` (`Theorem 1, Step 1`). -/
theorem localClock_Z_maps_to_H (v : Fin m → K) :
    cl.Zmat.mulVec v ∈ cl.hiddenSubspace := by
  rw [mem_hiddenSubspace, Zmat_mulVec, dotProduct_add, dotProduct_smul, cl.hcb,
    smul_eq_mul, mul_one, dotProduct_exitVec]
  ring

/-- `Z` restricts to a linear endomorphism `Z|_H : H →ₗ[K] H`. -/
def Zrestrict : cl.hiddenSubspace →ₗ[K] cl.hiddenSubspace where
  toFun v := ⟨cl.Zmat.mulVec v.1, cl.localClock_Z_maps_to_H v.1⟩
  map_add' u v := by ext i; simp [Matrix.mulVec_add]
  map_smul' a v := by ext i; simp [Matrix.mulVec_smul]

/-- Exit-flux functional restricted to `H`: `dᵀ|_H : H →ₗ[K] K`. -/
def exitRestrict : cl.hiddenSubspace →ₗ[K] K where
  toFun v := dotProduct cl.exitVec v.1
  map_add' u v := dotProduct_add cl.exitVec u.1 v.1
  map_smul' a v := by simp [dotProduct_smul]

/-- Exact dimension of `H = ker cᵀ` is `m - 1` (since `cᵀ b = 1` implies `obsLin` is surjective). -/
theorem hiddenSubspace_finrank (hm : 1 ≤ m) :
    Module.finrank K cl.hiddenSubspace = m - 1 := by
  have hsurj : Function.Surjective cl.obsLin := by
    intro y
    refine ⟨y • cl.b, ?_⟩
    simp [obsLin, cl.hcb]
  have hrange : LinearMap.range cl.obsLin = ⊤ := LinearMap.range_eq_top.mpr hsurj
  have hrm := LinearMap.finrank_range_add_finrank_ker cl.obsLin
  rw [hrange, finrank_top, Module.finrank_self, Module.finrank_fin_fun] at hrm
  change Module.finrank K (LinearMap.ker cl.obsLin) = m - 1
  omega

/-- Local survival Laplace transfer `S(s) = cᵀ (s I - T)⁻¹ b`. -/
noncomputable def survivalTransfer (s : K) : K :=
  dotProduct cl.c ((s • (1 : Matrix (Fin m) (Fin m) K) - cl.T)⁻¹.mulVec cl.b)

/-- **Matrix determinant lemma identity for local clocks (`Theorem 1, Step 2`)**:
for any `s` not in `spec(T)`, `det(s I - Z) = det(s I - T) * (s * S(s))`. -/
theorem localClock_det_Z_eq (s : K)
    (hs : IsUnit (s • (1 : Matrix (Fin m) (Fin m) K) - cl.T).det) :
    (s • (1 : Matrix (Fin m) (Fin m) K) - cl.Zmat).det =
      (s • (1 : Matrix (Fin m) (Fin m) K) - cl.T).det * (s * cl.survivalTransfer s) := by
  let M : Matrix (Fin m) (Fin m) K := s • (1 : Matrix (Fin m) (Fin m) K) - cl.T
  have hsub : s • (1 : Matrix (Fin m) (Fin m) K) - cl.Zmat =
      M - Matrix.of (fun i j => cl.b i * cl.exitVec j) := by
    simp [M, Zmat, sub_add_eq_sub_sub]
  rw [hsub, matrix_determinant_lemma_rank1 hs cl.b cl.exitVec]
  congr 1
  have hMM : M * M⁻¹ = 1 := Matrix.mul_nonsing_inv M hs
  have h_id : dotProduct cl.exitVec (M⁻¹.mulVec cl.b) = 1 - s * cl.survivalTransfer s := by
    rw [dotProduct_exitVec]
    have hT_eq : cl.T.mulVec (M⁻¹.mulVec cl.b) =
        s • (M⁻¹.mulVec cl.b) - cl.b := by
      have hmul : M.mulVec (M⁻¹.mulVec cl.b) = cl.b := by
        rw [Matrix.mulVec_mulVec, hMM, Matrix.one_mulVec]
      have hM_expand : M.mulVec (M⁻¹.mulVec cl.b) =
          s • (M⁻¹.mulVec cl.b) - cl.T.mulVec (M⁻¹.mulVec cl.b) := by
        show (s • (1 : Matrix (Fin m) (Fin m) K) - cl.T).mulVec (M⁻¹.mulVec cl.b) = _
        rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec]
      rw [hM_expand] at hmul
      ext i
      have hi := congrFun hmul i
      simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul] at hi ⊢
      linear_combination -hi
    rw [hT_eq, dotProduct_sub, dotProduct_smul, cl.hcb, smul_eq_mul]
    simp [survivalTransfer, M]
  rw [h_id]
  ring

/-- Characteristic-polynomial relation: `X * charpoly (Z|_H) = charpoly Z` (proved directly
via the direct sum `K^m = span{b} ⊕ H` where `Z` maps into `H`). -/
theorem localClock_det_Z_eq_mul_Zrestrict (s : K) :
    (s • (1 : Matrix (Fin m) (Fin m) K) - cl.Zmat).det =
      s * (cl.Zrestrict.charpoly.eval s) := by
  -- Use `LinearMap.charpoly` on `Zmat.toLin'`:
  -- `K^m ≃ₗ K × H` via `v ↦ (cᵀ v, v - (cᵀ v) • b)`, under which `Zmat` sends `(α, h)` to
  -- `(0, α • Z b + Z h)` — upper-zero first coordinate!
  let e : (Fin m → K) ≃ₗ[K] (K × cl.hiddenSubspace) :=
    { toFun := fun v =>
        (dotProduct cl.c v,
          ⟨v - (dotProduct cl.c v) • cl.b, by
            rw [mem_hiddenSubspace, dotProduct_sub, dotProduct_smul, cl.hcb,
              smul_eq_mul, mul_one, sub_self]⟩)
      invFun := fun p => p.1 • cl.b + p.2.1
      map_add' := fun u v => by
        ext
        · exact dotProduct_add cl.c u v
        · simp only [Prod.snd_add, Submodule.coe_add, Pi.add_apply, Pi.sub_apply,
            Pi.smul_apply, smul_eq_mul, dotProduct_add]
          ring
      map_smul' := fun a v => by
        ext
        · simp [dotProduct_smul]
        · simp only [RingHom.id_apply, Prod.smul_snd, Submodule.coe_smul, Pi.smul_apply,
            Pi.sub_apply, dotProduct_smul, smul_eq_mul]
          ring
      left_inv := fun v => by
        ext i; simp
      right_inv := fun ⟨a, ⟨h, hh⟩⟩ => by
        rw [mem_hiddenSubspace] at hh
        ext
        · simp [dotProduct_add, dotProduct_smul, cl.hcb, hh]
        · simp [dotProduct_add, dotProduct_smul, cl.hcb, hh] }
  let L : (Fin m → K) →ₗ[K] (Fin m → K) := Matrix.toLin' cl.Zmat
  let M_prod : (K × cl.hiddenSubspace) →ₗ[K] (K × cl.hiddenSubspace) := e.conj L
  -- Express `M_prod` on `K × H`: its `K`-component is identically `0`, and on `(0, h)` it is `(0, Z|_H h)`.
  have hM_fst : ∀ p : K × cl.hiddenSubspace, (M_prod p).1 = 0 := by
    intro p
    change dotProduct cl.c (cl.Zmat.mulVec (p.1 • cl.b + p.2.1)) = 0
    exact cl.localClock_Z_maps_to_H _
  have hM_snd_zero : ∀ h : cl.hiddenSubspace, (M_prod (0, h)).2 = cl.Zrestrict h := by
    intro h
    ext i
    have h0 : dotProduct cl.c (cl.Zmat.mulVec ((0 : K) • cl.b + h.1)) = 0 :=
      cl.localClock_Z_maps_to_H _
    change (cl.Zmat.mulVec ((0 : K) • cl.b + h.1) -
        (dotProduct cl.c (cl.Zmat.mulVec ((0 : K) • cl.b + h.1))) • cl.b) i =
      (cl.Zmat.mulVec h.1) i
    rw [h0]
    simp
  -- Pick a basis of `H` (`Fin k`) and compute `L.charpoly` directly via `bProd.map e.symm`!
  let bH := Module.finBasis K cl.hiddenSubspace
  let bK : Module.Basis (Fin 1) K K := Module.Basis.singleton (Fin 1) K
  let bProd : Module.Basis (Fin 1 ⊕ Fin (Module.finrank K cl.hiddenSubspace)) K
      (K × cl.hiddenSubspace) := bK.prod bH
  let bImg : Module.Basis (Fin 1 ⊕ Fin (Module.finrank K cl.hiddenSubspace)) K (Fin m → K) :=
    bProd.map e.symm
  let A_mat := LinearMap.toMatrix bProd bProd M_prod
  have hA_eq_L : LinearMap.toMatrix bImg bImg L = A_mat := by
    ext i j
    simp only [A_mat, LinearMap.toMatrix_apply, bImg, Module.Basis.map_apply,
      Module.Basis.map_repr, LinearEquiv.trans_apply, LinearEquiv.symm_symm, M_prod,
      LinearEquiv.conj_apply, LinearMap.comp_apply, LinearEquiv.coe_coe]
  have hchar_eq : L.charpoly = M_prod.charpoly := by
    rw [← LinearMap.charpoly_toMatrix L bImg, ← LinearMap.charpoly_toMatrix M_prod bProd, hA_eq_L]
  have hA_top : ∀ i : Fin 1, ∀ j : Fin 1 ⊕ Fin (Module.finrank K cl.hiddenSubspace),
      A_mat (Sum.inl i) j = 0 := by
    intro i j
    dsimp only [A_mat]
    rw [LinearMap.toMatrix_apply]
    have hrep : (bProd.repr (M_prod (bProd j))) (Sum.inl i) = (M_prod (bProd j)).1 := by
      simp [bProd, bK]
    rw [hrep, hM_fst]
  have hA_br : ∀ i j : Fin (Module.finrank K cl.hiddenSubspace),
      A_mat (Sum.inr i) (Sum.inr j) = LinearMap.toMatrix bH bH cl.Zrestrict i j := by
    intro i j
    dsimp only [A_mat]
    rw [LinearMap.toMatrix_apply, LinearMap.toMatrix_apply]
    have hb : bProd (Sum.inr j) = (0, bH j) := by simp [bProd]
    rw [hb]
    have hrep : (bProd.repr (M_prod (0, bH j))) (Sum.inr i) = bH.repr (M_prod (0, bH j)).2 i := by
      simp [bProd]
    rw [hrep, hM_snd_zero]
  have hchar_mat : M_prod.charpoly = Polynomial.X * cl.Zrestrict.charpoly := by
    rw [← LinearMap.charpoly_toMatrix M_prod bProd, ← LinearMap.charpoly_toMatrix cl.Zrestrict bH]
    let A11 : Matrix (Fin 1) (Fin 1) K := 0
    let A21 : Matrix (Fin (Module.finrank K cl.hiddenSubspace)) (Fin 1) K :=
      fun i j => A_mat (Sum.inr i) (Sum.inl j)
    let A22 : Matrix (Fin (Module.finrank K cl.hiddenSubspace))
        (Fin (Module.finrank K cl.hiddenSubspace)) K := LinearMap.toMatrix bH bH cl.Zrestrict
    have hA_blk : A_mat = Matrix.fromBlocks A11 0 A21 A22 := by
      ext (i | i) (j | j)
      · exact hA_top i (Sum.inl j)
      · exact hA_top i (Sum.inr j)
      · rfl
      · exact hA_br i j
    change A_mat.charpoly = Polynomial.X * A22.charpoly
    rw [hA_blk, Matrix.charpoly_fromBlocks_zero₁₂]
    have hA11_char : A11.charpoly = Polynomial.X := by
      simp [A11, Matrix.charpoly, Matrix.charmatrix]
    rw [hA11_char]
  have hdet_char : (s • (1 : Matrix (Fin m) (Fin m) K) - cl.Zmat).det =
      L.charpoly.eval s := by
    have hL : L.charpoly = cl.Zmat.charpoly := Matrix.charpoly_toLin' cl.Zmat
    rw [hL, Matrix.eval_charpoly]
    congr 1
    ext i j
    simp [Matrix.scalar_apply, Matrix.diagonal_apply, Matrix.one_apply]
  rw [hdet_char, hchar_eq, hchar_mat, Polynomial.eval_mul, Polynomial.eval_X]

/-- **PBH observability of `(dᵀ|_H, Z|_H)` (`Theorem 1, Step 2`)**:
if `(cᵀ, T)` is PBH-observable (no nonzero eigenvector of `T` lies in `ker cᵀ`), then
`(dᵀ|_H, Z|_H)` is PBH-observable (no nonzero eigenvector of `Z|_H` lies in `ker dᵀ|_H`). -/
theorem localClock_pbh_observable
    (hobs : ∀ (ζ : K) (v : Fin m → K), cl.T.mulVec v = ζ • v → dotProduct cl.c v = 0 → v = 0) :
    ∀ (ζ : K) (v : cl.hiddenSubspace),
      cl.Zrestrict v = ζ • v → cl.exitRestrict v = 0 → v = 0 := by
  intro ζ v hZ hd
  have hTv : cl.T.mulVec v.1 = ζ • v.1 := by
    have hZv : cl.Zmat.mulVec v.1 = ζ • v.1 := congrArg Subtype.val hZ
    rw [cl.Zmat_mulVec] at hZv
    change dotProduct cl.exitVec v.1 = 0 at hd
    rw [hd, zero_smul, add_zero] at hZv
    exact hZv
  have hv0 : v.1 = 0 := hobs ζ v.1 hTv v.2
  exact Subtype.ext hv0

/-- **Exact rational survival ratio (`Theorem 1, Step 2`)**:
for any `s ≠ 0` outside `spec(T)`, combining `localClock_det_Z_eq` and
`localClock_det_Z_eq_mul_Zrestrict` identifies the survival transfer function as the exact
rational ratio `S(s) = charpoly(Z|_H)(s) / charpoly(T)(s)`. -/
theorem localClock_survival_eq_ratio (s : K) (hs0 : s ≠ 0)
    (hsT : IsUnit (s • (1 : Matrix (Fin m) (Fin m) K) - cl.T).det) :
    cl.survivalTransfer s = cl.Zrestrict.charpoly.eval s / cl.T.charpoly.eval s := by
  have h1 := cl.localClock_det_Z_eq s hsT
  have h2 := cl.localClock_det_Z_eq_mul_Zrestrict s
  have hdetT : (s • (1 : Matrix (Fin m) (Fin m) K) - cl.T).det = cl.T.charpoly.eval s := by
    rw [Matrix.eval_charpoly]
    congr 1; ext i j
    simp [Matrix.scalar_apply, Matrix.diagonal_apply, Matrix.one_apply]
  rw [hdetT] at h1 hsT
  have hTne : cl.T.charpoly.eval s ≠ 0 := isUnit_iff_ne_zero.mp hsT
  have heq : s * (cl.T.charpoly.eval s * cl.survivalTransfer s) = s * cl.Zrestrict.charpoly.eval s := by
    linear_combination h1.symm.trans h2
  have hcancel := mul_left_cancel₀ hs0 heq
  rw [eq_div_iff hTne, mul_comm]
  exact hcancel

/-- **Coprimality of survival numerator `N = charpoly(Z|_H)` and denominator `D = charpoly(T)`
under local minimality (`Theorem 1, Step 2`)**:
over `ℂ`, if `(T, b)` is PBH-controllable and `(cᵀ, T)` is PBH-observable, then `N` and `D` share
no common complex root and hence satisfy `IsCoprime N D` in `ℂ[X]`. -/
theorem localClock_survival_coprime_of_minimal {m : ℕ} (cl : LocalClock ℂ m)
    (hctrl : ∀ (ζ : ℂ) (u : Fin m → ℂ),
      cl.Tᵀ.mulVec u = ζ • u → dotProduct u cl.b = 0 → u = 0)
    (hobs : ∀ (ζ : ℂ) (v : Fin m → ℂ),
      cl.T.mulVec v = ζ • v → dotProduct cl.c v = 0 → v = 0) :
    (∀ ζ : ℂ, cl.T.charpoly.eval ζ = 0 → cl.Zrestrict.charpoly.eval ζ ≠ 0) ∧
      IsCoprime cl.Zrestrict.charpoly cl.T.charpoly := by
  have hno_root : ∀ ζ : ℂ, cl.T.charpoly.eval ζ = 0 → cl.Zrestrict.charpoly.eval ζ ≠ 0 := by
    intro ζ hD0 hN0
    -- `N(ζ) = 0` gives a nonzero eigenvector `v ∈ H` of `Z|_H` with eigenvalue `ζ`.
    let bH := Module.finBasis ℂ cl.hiddenSubspace
    let MZ := LinearMap.toMatrix bH bH cl.Zrestrict
    have hdetZ : (ζ • (1 : Matrix _ _ ℂ) - MZ).det = 0 := by
      have h1 : (ζ • (1 : Matrix _ _ ℂ) - MZ).det = MZ.charpoly.eval ζ := by
        rw [Matrix.eval_charpoly]
        congr 1; ext i j
        simp [Matrix.scalar_apply, Matrix.diagonal_apply, Matrix.one_apply]
      rw [h1, LinearMap.charpoly_toMatrix, hN0]
    obtain ⟨w, hw_ne, hw_ker⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hdetZ
    have hMZw : MZ.mulVec w = ζ • w := by
      rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, sub_eq_zero] at hw_ker
      exact hw_ker.symm
    let v : cl.hiddenSubspace := bH.equivFun.symm w
    have hv_ne : v ≠ 0 := by
      intro h0
      apply hw_ne
      have h1 := congrArg bH.equivFun h0
      rw [bH.equivFun.apply_symm_apply w, map_zero] at h1
      exact h1
    have hZv : cl.Zrestrict v = ζ • v := by
      apply bH.equivFun.injective
      have hrepr : bH.equivFun (cl.Zrestrict v) = MZ.mulVec (bH.equivFun v) := by
        ext i
        exact (congrFun (LinearMap.toMatrix_mulVec_repr bH bH cl.Zrestrict v) i).symm
      rw [hrepr, map_smul, bH.equivFun.apply_symm_apply w]
      exact hMZw
    have hd_ne : cl.exitRestrict v ≠ 0 := by
      intro hd0
      exact hv_ne (cl.localClock_pbh_observable hobs ζ v hZv hd0)
    -- `D(ζ) = 0` gives a nonzero left eigenvector `u` of `T` (`Tᵀ u = ζ • u`).
    have hdetT : (ζ • (1 : Matrix (Fin m) (Fin m) ℂ) - cl.Tᵀ).det = 0 := by
      rw [← Matrix.det_transpose, Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_one,
        Matrix.transpose_transpose]
      have h1 : (ζ • (1 : Matrix (Fin m) (Fin m) ℂ) - cl.T).det = cl.T.charpoly.eval ζ := by
        rw [Matrix.eval_charpoly]
        congr 1; ext i j
        simp [Matrix.scalar_apply, Matrix.diagonal_apply, Matrix.one_apply]
      rw [h1, hD0]
    obtain ⟨u, hu_ne, hu_ker⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hdetT
    have hTu : cl.Tᵀ.mulVec u = ζ • u := by
      rw [Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, sub_eq_zero] at hu_ker
      exact hu_ker.symm
    -- Pair `u` with `(ζ I - T) v = (dᵀ v) • b` to deduce `uᵀ b = 0`, contradicting `hctrl`!
    have hZv_vec : cl.T.mulVec v.1 + (cl.exitRestrict v) • cl.b = ζ • v.1 := by
      have h := congrArg Subtype.val hZv
      simpa [Zrestrict, exitRestrict, cl.Zmat_mulVec] using h
    have hub0 : dotProduct u cl.b = 0 := by
      have hdot := congrArg (fun w => dotProduct u w) hZv_vec
      simp only [dotProduct_add, dotProduct_smul, smul_eq_mul] at hdot
      have hpair : dotProduct u (cl.T.mulVec v.1) = ζ * dotProduct u v.1 := by
        rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hTu, smul_dotProduct, smul_eq_mul]
      rw [hpair] at hdot
      have hmul0 : cl.exitRestrict v * dotProduct u cl.b = 0 := by linear_combination hdot
      exact (mul_eq_zero.mp hmul0).resolve_left hd_ne
    exact hu_ne (hctrl ζ u hTu hub0)
  refine ⟨hno_root, ?_⟩
  -- In the Euclidean domain `ℂ[X]`, `gcd N D` is a nonzero polynomial; if `deg (gcd N D) ≥ 1`,
  -- algebraically closed `ℂ` provides a common root `ζ`, contradicting `hno_root`.
  let G := EuclideanDomain.gcd cl.Zrestrict.charpoly cl.T.charpoly
  have hG_dvd_N : G ∣ cl.Zrestrict.charpoly := EuclideanDomain.gcd_dvd_left _ _
  have hG_dvd_D : G ∣ cl.T.charpoly := EuclideanDomain.gcd_dvd_right _ _
  have hG_ne : G ≠ 0 := by
    intro h0
    rw [h0, zero_dvd_iff] at hG_dvd_D
    exact cl.T.charpoly_monic.ne_zero hG_dvd_D
  have hG_deg0 : G.natDegree = 0 := by
    by_contra hpos
    have hdeg_ne0 : G.degree ≠ 0 := by
      intro h0
      rw [Polynomial.degree_eq_natDegree hG_ne] at h0
      exact hpos (Nat.cast_eq_zero.mp h0)
    obtain ⟨ζ, hζ⟩ := IsAlgClosed.exists_root G hdeg_ne0
    have hN0 : cl.Zrestrict.charpoly.eval ζ = 0 := by
      rcases hG_dvd_N with ⟨Q, hQ⟩
      rw [hQ, Polynomial.eval_mul, hζ, zero_mul]
    have hD0 : cl.T.charpoly.eval ζ = 0 := by
      rcases hG_dvd_D with ⟨Q, hQ⟩
      rw [hQ, Polynomial.eval_mul, hζ, zero_mul]
    exact hno_root ζ hD0 hN0
  have hG_unit : IsUnit G := by
    rw [Polynomial.eq_C_of_natDegree_eq_zero hG_deg0]
    refine Polynomial.isUnit_C.mpr (isUnit_iff_ne_zero.mpr ?_)
    intro h0
    apply hG_ne
    rw [Polynomial.eq_C_of_natDegree_eq_zero hG_deg0, h0, map_zero]
  obtain ⟨u, hu⟩ := hG_unit
  let uInv : ℂ[X] := ((u⁻¹ : ℂ[X]ˣ) : ℂ[X])
  refine ⟨uInv * EuclideanDomain.gcdA cl.Zrestrict.charpoly cl.T.charpoly,
    uInv * EuclideanDomain.gcdB cl.Zrestrict.charpoly cl.T.charpoly, ?_⟩
  have hbez := EuclideanDomain.gcd_eq_gcd_ab cl.Zrestrict.charpoly cl.T.charpoly
  calc
    uInv * EuclideanDomain.gcdA cl.Zrestrict.charpoly cl.T.charpoly * cl.Zrestrict.charpoly +
        uInv * EuclideanDomain.gcdB cl.Zrestrict.charpoly cl.T.charpoly * cl.T.charpoly
      = uInv * (cl.Zrestrict.charpoly * EuclideanDomain.gcdA cl.Zrestrict.charpoly cl.T.charpoly +
          cl.T.charpoly * EuclideanDomain.gcdB cl.Zrestrict.charpoly cl.T.charpoly) := by ring
    _ = uInv * G := by rw [← hbez]
    _ = ((u⁻¹ : ℂ[X]ˣ) : ℂ[X]) * (u : ℂ[X]) := by rw [hu]
    _ = 1 := by exact_mod_cast Units.inv_mul u

end LocalClock

end LocalClockStructure

/-! ### Section 3: Theorem 1 — Hidden-flux characterization and DAG zero-unobservability criterion -/

section TheoremOneBalance

variable {K : Type*} [Field K]
variable {V : Type*} [Fintype V] [DecidableEq V]

/-- Network of local clocks indexed by nodes `i : V`, with arbitrary linear routing-flux map
`J : (∀ i, Fin (n i) → K) →ₗ[K] (V → K)`. -/
structure ClockNetwork (K : Type*) [Field K] (V : Type*) [Fintype V] [DecidableEq V] where
  n : V → ℕ
  clock : ∀ i : V, LocalClock K (n i)
  J : ((i : V) → (Fin (n i) → K)) →ₗ[K] (V → K)

namespace ClockNetwork

variable (net : ClockNetwork K V)

/-- Total state vector space `X = ∏ i : V, (Fin (n i) → K)` (dimension `∑ i, n i`). -/
abbrev StateSpace := (i : V) → (Fin (net.n i) → K)

/-- Block-diagonal local generator `T`. -/
def blockT : net.StateSpace →ₗ[K] net.StateSpace where
  toFun x i := (net.clock i).T.mulVec (x i)
  map_add' x y := by ext i k; simp [Matrix.mulVec_add]
  map_smul' a x := by ext i k; simp [Matrix.mulVec_smul]

/-- Block-diagonal entry map `B : (V → K) →ₗ[K] X`, `(B u)_i = u_i • b_i`. -/
def blockB : (V → K) →ₗ[K] net.StateSpace where
  toFun u i := u i • (net.clock i).b
  map_add' u v := by ext i k; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  map_smul' a u := by ext i k; simp only [RingHom.id_apply, Pi.smul_apply, smul_eq_mul]; ring

/-- Block-diagonal observation map `C : X →ₗ[K] (V → K)`, `(C x)_i = c_iᵀ x_i`. -/
def blockC : net.StateSpace →ₗ[K] (V → K) where
  toFun x i := dotProduct (net.clock i).c (x i)
  map_add' x y := by ext i; exact dotProduct_add _ _ _
  map_smul' a x := by ext i; simp [dotProduct_smul]

/-- Block-diagonal exit-flux map `D_exit : X →ₗ[K] (V → K)`, `(D_exit x)_i = d_iᵀ x_i`. -/
def blockDexit : net.StateSpace →ₗ[K] (V → K) where
  toFun x i := dotProduct (net.clock i).exitVec (x i)
  map_add' x y := by ext i; exact dotProduct_add _ _ _
  map_smul' a x := by ext i; simp [dotProduct_smul]

/-- Full network generator `A = T + B ∘ J`. -/
def fullA : net.StateSpace →ₗ[K] net.StateSpace :=
  net.blockT + net.blockB ∘ₗ net.J

/-- Instantaneous observation kernel `H = ker C`. -/
def Hsub : Submodule K net.StateSpace :=
  LinearMap.ker net.blockC

lemma mem_Hsub {x : net.StateSpace} :
    x ∈ net.Hsub ↔ ∀ i : V, dotProduct (net.clock i).c (x i) = 0 := by
  simp [Hsub, blockC, funext_iff]

/-- `C ∘ B = id_V` because `c_iᵀ b_i = 1` at every node `i`. -/
lemma blockC_comp_blockB (u : V → K) : net.blockC (net.blockB u) = u := by
  ext i
  simp [blockC, blockB, dotProduct_smul, (net.clock i).hcb]

/-- `C ∘ A = J - D_exit` on all of `X`. -/
lemma blockC_comp_fullA (x : net.StateSpace) :
    net.blockC (net.fullA x) = net.J x - net.blockDexit x := by
  rw [fullA, LinearMap.add_apply, LinearMap.comp_apply, map_add, net.blockC_comp_blockB]
  ext i
  simp only [Pi.add_apply, Pi.sub_apply, blockC, blockT, blockDexit, LinearMap.coe_mk,
    AddHom.coe_mk, LocalClock.dotProduct_exitVec]
  ring

/-- Block-diagonal local balanced generator `Z` restricted to `H = ker C`. -/
def Zop : net.Hsub →ₗ[K] net.Hsub where
  toFun x :=
    ⟨fun i => (net.clock i).Zmat.mulVec (x.1 i), by
      rw [mem_Hsub]
      intro i
      exact (net.clock i).localClock_Z_maps_to_H (x.1 i)⟩
  map_add' x y := by ext i k; simp [Matrix.mulVec_add]
  map_smul' a x := by ext i k; simp [Matrix.mulVec_smul]

/-- Flux-imbalance operator `M_fl = (J - D_exit)|_H : H →ₗ[K] (V → K)`. -/
def Mfl : net.Hsub →ₗ[K] (V → K) where
  toFun x := net.J x.1 - net.blockDexit x.1
  map_add' x y := by simp [sub_add_sub_comm]
  map_smul' a x := by simp [smul_sub]

/-- On `ker M_fl ⊆ H`, the full generator `A` coincides with `Z`. -/
lemma fullA_eq_Zop_of_mem_ker_Mfl {x : net.Hsub} (hx : net.Mfl x = 0) :
    net.fullA x.1 = (net.Zop x).1 := by
  have hJ : net.J x.1 = net.blockDexit x.1 := sub_eq_zero.mp hx
  ext i k
  simp only [fullA, LinearMap.add_apply, LinearMap.comp_apply, hJ, Pi.add_apply,
    blockT, blockB, blockDexit, Zop, LinearMap.coe_mk, AddHom.coe_mk,
    LocalClock.Zmat_mulVec, Pi.smul_apply]

/-- Reachable subspace `R_A = ⨆ q : ℕ, range (A^q ∘ B)` of the coupled network `(A, B)`. -/
def reachableSubspace : Submodule K net.StateSpace :=
  ⨆ q : ℕ, LinearMap.range ((net.fullA ^ q) ∘ₗ net.blockB)

/-- Local block-diagonal reachable subspace `R_T = ⨆ q : ℕ, range (T^q ∘ B)`. -/
def localReachableSubspace : Submodule K net.StateSpace :=
  ⨆ q : ℕ, LinearMap.range ((net.blockT ^ q) ∘ₗ net.blockB)

/-- **Theorem 1, Step 0a (State-feedback invariance of reachability)**:
because `A = T + B ∘ J` differs from `blockT` by state feedback through `B`, the coupled
reachable subspace equals the local block-diagonal reachable subspace: `R_A = R_T`. -/
theorem reachable_eq_localReachable :
    net.reachableSubspace = net.localReachableSubspace := by
  have hB_le_RA : LinearMap.range net.blockB ≤ net.reachableSubspace := by
    have h0 : LinearMap.range ((net.fullA ^ 0) ∘ₗ net.blockB) ≤ net.reachableSubspace :=
      le_iSup (fun q : ℕ => LinearMap.range ((net.fullA ^ q) ∘ₗ net.blockB)) 0
    simpa using h0
  have hB_le_RT : LinearMap.range net.blockB ≤ net.localReachableSubspace := by
    have h0 : LinearMap.range ((net.blockT ^ 0) ∘ₗ net.blockB) ≤ net.localReachableSubspace :=
      le_iSup (fun q : ℕ => LinearMap.range ((net.blockT ^ q) ∘ₗ net.blockB)) 0
    simpa using h0
  have hRA_Ainv : ∀ x ∈ net.reachableSubspace, net.fullA x ∈ net.reachableSubspace := by
    have hmap : Submodule.map net.fullA net.reachableSubspace ≤ net.reachableSubspace := by
      rw [reachableSubspace, Submodule.map_iSup]
      refine iSup_le fun q => ?_
      rw [← LinearMap.range_comp]
      refine le_iSup_of_le (q + 1) ?_
      rw [pow_succ', Module.End.mul_eq_comp, LinearMap.comp_assoc]
    exact fun x hx => hmap ⟨x, hx, rfl⟩
  have hRT_Tinv : ∀ x ∈ net.localReachableSubspace, net.blockT x ∈ net.localReachableSubspace := by
    have hmap : Submodule.map net.blockT net.localReachableSubspace ≤ net.localReachableSubspace := by
      rw [localReachableSubspace, Submodule.map_iSup]
      refine iSup_le fun q => ?_
      rw [← LinearMap.range_comp]
      refine le_iSup_of_le (q + 1) ?_
      rw [pow_succ', Module.End.mul_eq_comp, LinearMap.comp_assoc]
    exact fun x hx => hmap ⟨x, hx, rfl⟩
  apply le_antisymm
  · -- `R_A ≤ R_T`: `R_T` is `A`-invariant since `A x = T x + B (J x) ∈ R_T`.
    refine iSup_le fun q => ?_
    induction q with
    | zero => simpa using hB_le_RT
    | succ q ih =>
      rintro _ ⟨u, rfl⟩
      have hprev : (net.fullA ^ q) (net.blockB u) ∈ net.localReachableSubspace := ih ⟨u, rfl⟩
      have hstep : (net.fullA ^ (q + 1)) (net.blockB u) =
          net.blockT ((net.fullA ^ q) (net.blockB u)) +
            net.blockB (net.J ((net.fullA ^ q) (net.blockB u))) := by
        rw [pow_succ', Module.End.mul_apply, fullA, LinearMap.add_apply, LinearMap.comp_apply]
      change (net.fullA ^ (q + 1)) (net.blockB u) ∈ net.localReachableSubspace
      rw [hstep]
      exact Submodule.add_mem _ (hRT_Tinv _ hprev) (hB_le_RT ⟨_, rfl⟩)
  · -- `R_T ≤ R_A`: `R_A` is `T`-invariant since `T x = A x - B (J x) ∈ R_A`.
    refine iSup_le fun q => ?_
    induction q with
    | zero => simpa using hB_le_RA
    | succ q ih =>
      rintro _ ⟨u, rfl⟩
      have hprev : (net.blockT ^ q) (net.blockB u) ∈ net.reachableSubspace := ih ⟨u, rfl⟩
      have hstep : (net.blockT ^ (q + 1)) (net.blockB u) =
          net.fullA ((net.blockT ^ q) (net.blockB u)) -
            net.blockB (net.J ((net.blockT ^ q) (net.blockB u))) := by
        rw [pow_succ', Module.End.mul_apply, fullA, LinearMap.add_apply, LinearMap.comp_apply,
          add_sub_cancel_right]
      change (net.blockT ^ (q + 1)) (net.blockB u) ∈ net.reachableSubspace
      rw [hstep]
      exact Submodule.sub_mem _ (hRA_Ainv _ hprev) (hB_le_RA ⟨_, rfl⟩)

/-- **Theorem 1, Step 0b (`reachable_of_local_reachable`)**:
if every local clock `(T_i, b_i)` is reachable (`span {T_i^q b_i} = K^{n_i}`), then the coupled
network `(A, B)` is completely reachable (`reachableSubspace = ⊤`), so its Kalman minimal
realization dimension equals `dim X - dim U_unobs`. -/
theorem reachable_of_local_reachable
    (hloc : ∀ i : V,
      Submodule.span K (Set.range fun q : ℕ => ((net.clock i).T ^ q).mulVec (net.clock i).b) = ⊤) :
    net.reachableSubspace = ⊤ := by
  rw [net.reachable_eq_localReachable, eq_top_iff]
  intro x _
  -- Decompose `x = ∑ i, ι_i (x i)` and show each coordinate injection lies in `localReachableSubspace`.
  have hcoord : ∀ (i : V) (v : Fin (net.n i) → K),
      (fun j => if h : j = i then h ▸ v else 0) ∈ net.localReachableSubspace := by
    intro i v
    have hv_mem : v ∈ Submodule.span K
        (Set.range fun q : ℕ => ((net.clock i).T ^ q).mulVec (net.clock i).b) := by
      rw [hloc i]; trivial
    let emb : (Fin (net.n i) → K) →ₗ[K] net.StateSpace :=
      { toFun := fun w j => if h : j = i then h ▸ w else 0
        map_add' := fun w₁ w₂ => by
          ext j k; by_cases h : j = i
          · subst h; simp
          · simp [h]
        map_smul' := fun a w => by
          ext j k; by_cases h : j = i
          · subst h; simp
          · simp [h] }
    change emb v ∈ net.localReachableSubspace
    refine Submodule.span_induction ?_ (by simp)
      (fun a b _ _ ha hb => by rw [map_add]; exact Submodule.add_mem _ ha hb)
      (fun c a _ ha => by rw [map_smul]; exact Submodule.smul_mem _ c ha) hv_mem
    rintro _ ⟨q, rfl⟩
    refine Submodule.mem_iSup_of_mem q ?_
    refine ⟨Pi.single i 1, ?_⟩
    have hpow : ∀ (m : ℕ) (u : net.StateSpace) (j : V),
        ((net.blockT ^ m) u) j = ((net.clock j).T ^ m).mulVec (u j) := by
      intro m u j
      induction m with
      | zero => simp
      | succ m ih =>
        rw [pow_succ', Module.End.mul_apply, pow_succ', ← Matrix.mulVec_mulVec]
        change (net.clock j).T.mulVec (((net.blockT ^ m) u) j) = _
        rw [ih]
    ext j k
    change ((net.blockT ^ q) (net.blockB (Pi.single i 1))) j k = emb (((net.clock i).T ^ q).mulVec (net.clock i).b) j k
    rw [hpow]
    by_cases hji : j = i
    · subst hji; simp [blockB, emb]
    · simp [blockB, emb, hji]
  have hx_eq : x = ∑ i : V, (fun j => if h : j = i then h ▸ x i else 0) := by
    ext j k
    rw [Finset.sum_apply, Finset.sum_apply, Finset.sum_eq_single j]
    · simp
    · intro i _ hij; simp [hij.symm]
    · intro h; exact absurd (Finset.mem_univ j) h
  rw [hx_eq]
  exact Submodule.sum_mem _ fun i _ => hcoord i (x i)

/-- Unobservable subspace `U_unobs = ⋂_{q ≥ 0} ker (C ∘ A^q)` (the largest `A`-invariant
subspace contained in `ker C`). -/
def unobsSubspace : Submodule K net.StateSpace :=
  ⨅ q : ℕ, LinearMap.ker (net.blockC ∘ₗ net.fullA ^ q)

/-- Hidden-flux unobservable subspace inside `H`: `⋂_{q ≥ 0} ker (M_fl ∘ Z^q)`. -/
def hiddenFluxUnobs : Submodule K net.Hsub :=
  ⨅ q : ℕ, LinearMap.ker (net.Mfl ∘ₗ net.Zop ^ q)

/-- **Theorem 1, Step 1 (Exact equivalence of `U_unobs` and hidden-flux kernels)**:
a vector `x ∈ X` lies in `U_unobs` if and only if `x ∈ H` and `⟨x, hx⟩ ∈ ⋂_{q=0}^{h-1} ker(M_fl Z^q)`. -/
theorem mem_unobsSubspace_iff (x : net.StateSpace) :
    x ∈ net.unobsSubspace ↔
      ∃ hx : x ∈ net.Hsub,
        (⟨x, hx⟩ : net.Hsub) ∈
          ⨅ q : Fin (Module.finrank K net.Hsub), LinearMap.ker (net.Mfl ∘ₗ net.Zop ^ q.val) := by
  rw [← cayley_hamilton_unobs_eq net.Zop net.Mfl]
  constructor
  · intro hx
    rw [unobsSubspace, Submodule.mem_iInf] at hx
    have hxH : x ∈ net.Hsub := by
      have h0 := hx 0
      simpa [Hsub] using h0
    refine ⟨hxH, ?_⟩
    rw [Submodule.mem_iInf]
    have hpow : ∀ q : ℕ, (net.fullA ^ q) x = ((net.Zop ^ q) ⟨x, hxH⟩).1 ∧
        net.Mfl ((net.Zop ^ q) ⟨x, hxH⟩) = 0 := by
      intro q
      induction q with
      | zero =>
        refine ⟨rfl, ?_⟩
        have h1 := hx 1
        simp only [LinearMap.mem_ker, LinearMap.comp_apply, pow_one, net.blockC_comp_fullA] at h1
        exact h1
      | succ q ih =>
        have hstep : (net.fullA ^ (q + 1)) x = ((net.Zop ^ (q + 1)) ⟨x, hxH⟩).1 := by
          rw [pow_succ', Module.End.mul_apply, ih.1, net.fullA_eq_Zop_of_mem_ker_Mfl ih.2]
          rw [pow_succ', Module.End.mul_apply]
        refine ⟨hstep, ?_⟩
        have hq2 := hx (q + 2)
        simp only [LinearMap.mem_ker, LinearMap.comp_apply] at hq2
        rw [show q + 2 = (q + 1) + 1 from rfl, pow_succ', Module.End.mul_apply,
          net.blockC_comp_fullA, hstep] at hq2
        exact hq2
    intro q
    exact (hpow q).2
  · rintro ⟨hxH, hM⟩
    rw [Submodule.mem_iInf] at hM
    have hpow : ∀ q : ℕ, (net.fullA ^ q) x = ((net.Zop ^ q) ⟨x, hxH⟩).1 := by
      intro q
      induction q with
      | zero => rfl
      | succ q ih =>
        rw [pow_succ', Module.End.mul_apply, ih]
        have hMq : net.Mfl ((net.Zop ^ q) ⟨x, hxH⟩) = 0 := hM q
        rw [net.fullA_eq_Zop_of_mem_ker_Mfl hMq]
        rw [pow_succ', Module.End.mul_apply]
    rw [unobsSubspace, Submodule.mem_iInf]
    intro q
    simp only [LinearMap.mem_ker, LinearMap.comp_apply, hpow q]
    exact ((net.Zop ^ q) ⟨x, hxH⟩).2

/-- **Theorem 1 (`thm:balance`, Part 1 — Dimension formula)**:
the occupation minimal dimension `d_occ = finrank X - finrank U_unobs` equals
`∑_i n_i - finrank (⋂_{q=0}^{h-1} ker (M_fl ∘ Z^q))`. -/
theorem thm_balance_dimension :
    Module.finrank K net.StateSpace - Module.finrank K net.unobsSubspace =
      (∑ i : V, net.n i) -
        Module.finrank K
          (⨅ q : Fin (Module.finrank K net.Hsub),
            LinearMap.ker (net.Mfl ∘ₗ net.Zop ^ q.val) : Submodule K net.Hsub) := by
  have hX : Module.finrank K net.StateSpace = ∑ i : V, net.n i := by
    simp [StateSpace, Module.finrank_pi_fintype]
  let U_H : Submodule K net.Hsub :=
    ⨅ q : Fin (Module.finrank K net.Hsub), LinearMap.ker (net.Mfl ∘ₗ net.Zop ^ q.val)
  let e : U_H ≃ₗ[K] net.unobsSubspace :=
    { toFun := fun v => ⟨v.1.1, (net.mem_unobsSubspace_iff v.1.1).mpr ⟨v.1.2, v.2⟩⟩
      invFun := fun v =>
        ⟨⟨v.1, ((net.mem_unobsSubspace_iff v.1).mp v.2).1⟩,
          ((net.mem_unobsSubspace_iff v.1).mp v.2).2⟩
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }
  rw [hX, e.finrank_eq]

/-- `U_unobs = ⊥` trivially when `h = finrank K H = 0`. -/
theorem thm_balance_zero_hidden (h0 : Module.finrank K net.Hsub = 0) :
    net.unobsSubspace = ⊥ := by
  rw [Submodule.eq_bot_iff]
  intro x hx
  have hxH := ((net.mem_unobsSubspace_iff x).mp hx).1
  have hbot : net.Hsub = ⊥ := Submodule.finrank_eq_zero.mp h0
  rw [hbot] at hxH
  exact hxH

end ClockNetwork

/-- **Theorem 1 (`thm:balance`, Part 2 — DAG zero-unobservability criterion)**:
over `ℂ`, if every local clock `(c_iᵀ, T_i)` is PBH-observable, the routing flux has block form
`(J x)_i = ∑ j, d_{ji}ᵀ x_j`, and for every `ζ ∈ ℂ` the zero-node set
`S_ζ = {i : det(ζ I - Z_i|_{H_i}) = 0}` admits a strict DAG ordering `ord : V → ℕ` on active edges
`{j → i : d_{ji} ≠ 0}` (no directed cycles and no self-loops), then `U_unobs = ⊥` and
`d_occ = ∑_i n_i`. -/
theorem thm_balance_dag_criterion (net : ClockNetwork ℂ V)
    (dEdge : (j : V) → V → (Fin (net.n j) → ℂ))
    (hJ_form : ∀ x i, net.J x i = ∑ j : V, dotProduct (dEdge j i) (x j))
    (hobs : ∀ i (ζ : ℂ) (v : Fin (net.n i) → ℂ),
      (net.clock i).T.mulVec v = ζ • v → dotProduct (net.clock i).c v = 0 → v = 0)
    (hdag : ∀ ζ : ℂ, ∃ ord : V → ℕ, ∀ j i : V,
      (net.clock j).Zrestrict.charpoly.eval ζ = 0 →
      (net.clock i).Zrestrict.charpoly.eval ζ = 0 →
      dEdge j i ≠ 0 → ord j < ord i) :
    net.unobsSubspace = ⊥ ∧
      Module.finrank ℂ net.StateSpace - Module.finrank ℂ net.unobsSubspace =
        ∑ i : V, net.n i := by
  -- Show `hiddenFluxUnobs = ⊥`
  have hU_bot : net.hiddenFluxUnobs = ⊥ := by
    by_contra hne
    -- `hiddenFluxUnobs` is `Zop`-invariant!
    have hZ_inv : ∀ x ∈ net.hiddenFluxUnobs, net.Zop x ∈ net.hiddenFluxUnobs := by
      intro x hx
      rw [ClockNetwork.hiddenFluxUnobs, Submodule.mem_iInf] at hx ⊢
      intro q
      have hq1 := hx (q + 1)
      simpa [LinearMap.mem_ker, LinearMap.comp_apply, pow_succ] using hq1
    let Z_U : Module.End ℂ net.hiddenFluxUnobs :=
      { toFun := fun x => ⟨net.Zop x.1, hZ_inv x.1 x.2⟩
        map_add' := fun x y => Subtype.ext (map_add net.Zop x.1 y.1)
        map_smul' := fun a x => Subtype.ext (map_smul net.Zop a x.1) }
    haveI : Nontrivial net.hiddenFluxUnobs := Submodule.nontrivial_iff_ne_bot.mpr hne
    obtain ⟨ζ, hζ⟩ := Module.End.exists_eigenvalue (K := ℂ) (V := ↥net.hiddenFluxUnobs) Z_U
    obtain ⟨⟨v, hvU⟩, hv_eig⟩ := hζ.exists_hasEigenvector
    have hv_ne : (⟨v, hvU⟩ : net.hiddenFluxUnobs) ≠ 0 := hv_eig.2
    have hv0 : v ≠ 0 := fun h => hv_ne (Subtype.ext h)
    have hZv : net.Zop v = ζ • v := congrArg Subtype.val hv_eig.apply_eq_smul
    have hMv : net.Mfl v = 0 := by
      rw [ClockNetwork.hiddenFluxUnobs, Submodule.mem_iInf] at hvU
      have h0 := hvU 0
      simpa [LinearMap.mem_ker] using h0
    -- Support of `v`
    let supp : Finset V := Finset.univ.filter fun i => v.1 i ≠ 0
    have hsupp_ne : supp.Nonempty := by
      by_contra hempty
      rw [Finset.not_nonempty_iff_eq_empty] at hempty
      apply hv0
      ext i k
      have hi : v.1 i = 0 := by
        by_contra hvi
        have hmem : i ∈ supp := Finset.mem_filter.mpr ⟨Finset.mem_univ i, hvi⟩
        rw [hempty] at hmem
        exact Finset.notMem_empty i hmem
      simp [hi]
    -- Every `i ∈ supp` has `N_i(ζ) = 0` and `d_iᵀ v_i ≠ 0`
    have hsupp_props : ∀ i ∈ supp,
        (net.clock i).Zrestrict.charpoly.eval ζ = 0 ∧
        dotProduct (net.clock i).exitVec (v.1 i) ≠ 0 := by
      intro i hi
      have hvi_ne : v.1 i ≠ 0 := (Finset.mem_filter.mp hi).2
      have hvi_H : v.1 i ∈ (net.clock i).hiddenSubspace :=
        (ClockNetwork.mem_Hsub net).mp v.2 i
      let vi : (net.clock i).hiddenSubspace := ⟨v.1 i, hvi_H⟩
      have hZvi : (net.clock i).Zrestrict vi = ζ • vi := by
        ext k
        have hk := congrFun (congrFun (congrArg Subtype.val hZv) i) k
        exact hk
      have hvi_ne' : vi ≠ 0 := fun h => hvi_ne (congrArg Subtype.val h)
      have hroot : (net.clock i).Zrestrict.charpoly.eval ζ = 0 := by
        let P := (net.clock i).Zrestrict.charpoly
        have hpow_eig : ∀ k : ℕ, ((net.clock i).Zrestrict ^ k) vi = ζ ^ k • vi := by
          intro k
          induction k with
          | zero => simp
          | succ k ih =>
            rw [pow_succ', Module.End.mul_apply, ih, map_smul, hZvi, smul_smul, pow_succ', mul_comm]
        have haev : (Polynomial.aeval (net.clock i).Zrestrict P) vi = P.eval ζ • vi := by
          rw [Polynomial.aeval_eq_sum_range' (Nat.lt_succ_self P.natDegree),
            Polynomial.eval_eq_sum_range' (Nat.lt_succ_self P.natDegree)]
          simp only [LinearMap.sum_apply, LinearMap.smul_apply, hpow_eig, smul_smul,
            Finset.sum_smul]
        have hch : Polynomial.aeval (net.clock i).Zrestrict P = 0 :=
          LinearMap.aeval_self_charpoly _
        rw [hch, LinearMap.zero_apply] at haev
        exact (smul_eq_zero.mp haev.symm).resolve_right hvi_ne'
      have hd_ne : dotProduct (net.clock i).exitVec (v.1 i) ≠ 0 := by
        intro hd0
        exact hvi_ne' ((net.clock i).localClock_pbh_observable (hobs i) ζ vi hZvi hd0)
      exact ⟨hroot, hd_ne⟩
    -- Pick a source node `i* ∈ supp` minimizing `ord`
    obtain ⟨ord, hord⟩ := hdag ζ
    obtain ⟨iStar, hiStar_mem, hiStar_min⟩ := Finset.exists_min_image supp ord hsupp_ne
    have hiStar_props := hsupp_props iStar hiStar_mem
    -- Compute `(J v)_{i*} = 0`
    have hJv0 : net.J v.1 iStar = 0 := by
      rw [hJ_form]
      refine Finset.sum_eq_zero fun j _ => ?_
      by_cases hj : v.1 j = 0
      · simp [hj]
      · have hj_mem : j ∈ supp := Finset.mem_filter.mpr ⟨Finset.mem_univ j, hj⟩
        have hj_root := (hsupp_props j hj_mem).1
        have hle : ord iStar ≤ ord j := hiStar_min j hj_mem
        have hedge0 : dEdge j iStar = 0 := by
          by_contra hne_edge
          have hlt := hord j iStar hj_root hiStar_props.1 hne_edge
          omega
        simp [hedge0]
    -- Contradict `0 = (M_fl v)_{i*} = (J v)_{i*} - d_{i*}ᵀ v_{i*}`
    have hMiStar := congrFun hMv iStar
    simp only [ClockNetwork.Mfl, LinearMap.coe_mk, AddHom.coe_mk, Pi.sub_apply, Pi.zero_apply,
      ClockNetwork.blockDexit, hJv0, zero_sub, neg_eq_zero] at hMiStar
    exact hiStar_props.2 hMiStar
  have hunobs_bot : net.unobsSubspace = ⊥ := by
    rw [Submodule.eq_bot_iff]
    intro x hx
    rw [net.mem_unobsSubspace_iff, ← cayley_hamilton_unobs_eq net.Zop net.Mfl] at hx
    rcases hx with ⟨hxH, hxU⟩
    change (⟨x, hxH⟩ : net.Hsub) ∈ net.hiddenFluxUnobs at hxU
    rw [hU_bot, Submodule.mem_bot] at hxU
    exact congrArg Subtype.val hxU
  refine ⟨hunobs_bot, ?_⟩
  rw [hunobs_bot, finrank_bot, Nat.sub_zero]
  simp [ClockNetwork.StateSpace, Module.finrank_pi_fintype]

end TheoremOneBalance

/-! ### Section 4: Theorem 2 — Common survival-zero dimension formula -/

section TheoremTwoGcd

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- Exit-flux Taylor sequence map `Φ_i : H_i →ₗ[ℂ] recKer N_i`,
`Φ_i(y)(q) = d_iᵀ (Z_i^q y)`, where `N_i = charpoly (Z_i|_{H_i})`. -/
noncomputable def exitFluxSeq {m : ℕ} (cl : LocalClock ℂ m) :
    cl.hiddenSubspace →ₗ[ℂ] recKer cl.Zrestrict.charpoly where
  toFun y :=
    ⟨fun q => cl.exitRestrict ((cl.Zrestrict ^ q) y), by
      rw [mem_recKer_iff]
      intro n
      let P := cl.Zrestrict.charpoly
      have hch : Polynomial.aeval cl.Zrestrict P = 0 := LinearMap.aeval_self_charpoly cl.Zrestrict
      have haev : Polynomial.aeval cl.Zrestrict P =
          ∑ k ∈ Finset.range (P.natDegree + 1), P.coeff k • cl.Zrestrict ^ k :=
        Polynomial.aeval_eq_sum_range' (Nat.lt_succ_self P.natDegree) cl.Zrestrict
      have h0 : cl.exitRestrict ((Polynomial.aeval cl.Zrestrict P) ((cl.Zrestrict ^ n) y)) = 0 := by
        rw [hch, LinearMap.zero_apply, map_zero]
      rw [haev, LinearMap.sum_apply, map_sum] at h0
      convert h0 using 2 with k _
      rw [LinearMap.smul_apply, map_smul, smul_eq_mul, ← Module.End.mul_apply, ← pow_add,
        add_comm k n]⟩
  map_add' x y := by ext q; simp [map_add]
  map_smul' a x := by ext q; simp [map_smul]

/-- Under PBH observability of `(c_iᵀ, T_i)`, the exit-flux sequence map `Φ_i : H_i → recKer N_i`
is a linear isomorphism (`Theorem 2, Step 3`). -/
noncomputable def exitFluxIso {m : ℕ} (cl : LocalClock ℂ m)
    (hobs : ∀ (ζ : ℂ) (v : Fin m → ℂ),
      cl.T.mulVec v = ζ • v → dotProduct cl.c v = 0 → v = 0) :
    cl.hiddenSubspace ≃ₗ[ℂ] recKer cl.Zrestrict.charpoly := by
  have hinj : Function.Injective (exitFluxSeq cl) := by
    rw [← LinearMap.ker_eq_bot]
    by_contra hne
    have hinv : ∀ y ∈ LinearMap.ker (exitFluxSeq cl),
        cl.Zrestrict y ∈ LinearMap.ker (exitFluxSeq cl) := by
      intro y hy
      rw [LinearMap.mem_ker] at hy ⊢
      ext q
      have hq1 := congrFun (congrArg Subtype.val hy) (q + 1)
      simpa [exitFluxSeq, pow_succ] using hq1
    let Zk : Module.End ℂ (LinearMap.ker (exitFluxSeq cl)) :=
      { toFun := fun x => ⟨cl.Zrestrict x.1, hinv x.1 x.2⟩
        map_add' := fun x y => Subtype.ext (map_add cl.Zrestrict x.1 y.1)
        map_smul' := fun a x => Subtype.ext (map_smul cl.Zrestrict a x.1) }
    haveI : Nontrivial (LinearMap.ker (exitFluxSeq cl)) :=
      Submodule.nontrivial_iff_ne_bot.mpr hne
    obtain ⟨ζ, hζ⟩ := Module.End.exists_eigenvalue (K := ℂ) (V := ↥(LinearMap.ker (exitFluxSeq cl))) Zk
    obtain ⟨⟨v, hvK⟩, hv_eig⟩ := hζ.exists_hasEigenvector
    have hv_ne : (⟨v, hvK⟩ : LinearMap.ker (exitFluxSeq cl)) ≠ 0 := hv_eig.2
    have hv0 : v ≠ 0 := fun h => hv_ne (Subtype.ext h)
    have hZv : cl.Zrestrict v = ζ • v := congrArg Subtype.val hv_eig.apply_eq_smul
    have hd0 : cl.exitRestrict v = 0 := by
      rw [LinearMap.mem_ker] at hvK
      have h0 := congrFun (congrArg Subtype.val hvK) 0
      simpa [exitFluxSeq] using h0
    exact hv0 (cl.localClock_pbh_observable hobs ζ v hZv hd0)
  haveI : FiniteDimensional ℂ (recKer cl.Zrestrict.charpoly) :=
    LinearEquiv.finiteDimensional (recKerInitEquiv cl.Zrestrict.charpoly_monic).symm
  have hfin : Module.finrank ℂ cl.hiddenSubspace =
      Module.finrank ℂ (recKer cl.Zrestrict.charpoly) := by
    have hP_ne : cl.Zrestrict.charpoly ≠ 0 := cl.Zrestrict.charpoly_monic.ne_zero
    rw [recKer_finrank hP_ne, LinearMap.charpoly_natDegree]
  exact LinearEquiv.ofBijective (exitFluxSeq cl)
    ⟨hinj, (LinearMap.injective_iff_surjective_of_finrank_eq_finrank hfin).mp hinj⟩

/-- **Theorem 2 (`thm:gcd`, Common survival-zero formula)**:
under duration-independent irreducible routing `R` (`R π = π`, `ker (R - I) = span {π}`,
`∀ i, π i ≠ 0`) and locally PBH-observable clocks with survival numerators
`N_i = charpoly (Z_i|_{H_i})`, the unobservable subspace is linearly isomorphic to
`recKer G` where `G = gcd(N_1, …, N_V)`, so invisible trajectories balance fluxes proportionally
to `π` and the exact occupation minimal dimension is
`d_occ = ∑_i n_i - deg G`. -/
theorem thm_gcd_common_survival_zero [Nonempty V]
    (net : ClockNetwork ℂ V)
    (R : Matrix V V ℂ) (π : V → ℂ)
    (hJ_R : ∀ x, net.J x = R.mulVec (net.blockDexit x))
    (hπ_ne : ∀ i : V, π i ≠ 0)
    (hR_ker : ∀ f : V → ℂ, R.mulVec f = f ↔ ∃ c : ℂ, f = c • π)
    (hobs : ∀ i (ζ : ℂ) (v : Fin (net.n i) → ℂ),
      (net.clock i).T.mulVec v = ζ • v → dotProduct (net.clock i).c v = 0 → v = 0) :
    let polyList : List ℂ[X] := (Finset.univ.toList).map fun i => (net.clock i).Zrestrict.charpoly
    let G : ℂ[X] := polyListGcd polyList
    (∀ x ∈ net.unobsSubspace, ∀ q : ℕ, ∃ c : ℂ,
      net.blockDexit ((net.fullA ^ q) x) = c • π) ∧
    Module.finrank ℂ net.StateSpace - Module.finrank ℂ net.unobsSubspace =
      (∑ i : V, net.n i) - G.natDegree := by
  intro polyList G
  have hG_rec : recKer G = ⨅ i : V, recKer (net.clock i).Zrestrict.charpoly := by
    rw [show recKer G = ⨅ P ∈ polyList, recKer P from recKer_polyListGcd polyList]
    ext g
    simp [polyList]
  have hG_ne : G ≠ 0 := by
    obtain ⟨i0⟩ := ‹Nonempty V›
    refine polyListGcd_ne_zero ?_ (net.clock i0).Zrestrict.charpoly_monic.ne_zero
    exact List.mem_map.mpr ⟨i0, Finset.mem_toList.mpr (Finset.mem_univ i0), rfl⟩
  -- Build isomorphism `recKer G ≃ₗ[ℂ] net.hiddenFluxUnobs`
  let iso : ∀ i : V, (net.clock i).hiddenSubspace ≃ₗ[ℂ]
      recKer (net.clock i).Zrestrict.charpoly :=
    fun i => exitFluxIso (net.clock i) (hobs i)
  have hZpow_coord : ∀ (y : net.Hsub) (q : ℕ) (i : V),
      ((net.Zop ^ q) y).1 i =
        (((net.clock i).Zrestrict ^ q) ⟨y.1 i, (ClockNetwork.mem_Hsub net).mp y.2 i⟩).1 := by
    intro y q i
    induction q with
    | zero => rfl
    | succ q ih =>
      rw [pow_succ', pow_succ', Module.End.mul_apply, Module.End.mul_apply]
      change (net.clock i).Zmat.mulVec (((net.Zop ^ q) y).1 i) =
        (net.clock i).Zmat.mulVec
          ((((net.clock i).Zrestrict ^ q) ⟨y.1 i, (ClockNetwork.mem_Hsub net).mp y.2 i⟩).1)
      rw [ih]
  -- Forward map `Φ_glob : recKer G →ₗ[ℂ] hiddenFluxUnobs`
  let fwdFun : recKer G → net.Hsub := fun g =>
    ⟨fun i => ((iso i).symm ⟨π i • g.1, by
        have hg : g.1 ∈ recKer (net.clock i).Zrestrict.charpoly := by
          have hg' : g.1 ∈ ⨅ j : V, recKer (net.clock j).Zrestrict.charpoly := hG_rec ▸ g.2
          exact (Submodule.mem_iInf _).mp hg' i
        exact Submodule.smul_mem _ (π i) hg⟩).1,
      by
        rw [ClockNetwork.mem_Hsub]
        intro i
        exact ((iso i).symm _).2⟩
  have hfwd_exit : ∀ (g : recKer G) (q : ℕ) (i : V),
      net.blockDexit ((net.Zop ^ q) (fwdFun g)).1 i = g.1 q * π i := by
    intro g q i
    have hz := hZpow_coord (fwdFun g) q i
    change dotProduct (net.clock i).exitVec (((net.Zop ^ q) (fwdFun g)).1 i) = g.1 q * π i
    rw [hz]
    let hi_arg : recKer (net.clock i).Zrestrict.charpoly :=
      ⟨π i • g.1, by
        have hg' : g.1 ∈ ⨅ j : V, recKer (net.clock j).Zrestrict.charpoly := hG_rec ▸ g.2
        exact Submodule.smul_mem _ (π i) ((Submodule.mem_iInf _).mp hg' i)⟩
    have heq := congrFun (congrArg Subtype.val ((iso i).apply_symm_apply hi_arg)) q
    change (exitFluxSeq (net.clock i) ((iso i).symm hi_arg)).1 q = g.1 q * π i
    have heq' : (exitFluxSeq (net.clock i) ((iso i).symm hi_arg)).1 q = π i * g.1 q := by
      simp only [iso, exitFluxIso, hi_arg] at heq
      exact heq
    rw [heq', mul_comm]
  have hfwd_mem : ∀ g : recKer G, fwdFun g ∈ net.hiddenFluxUnobs := by
    intro g
    rw [ClockNetwork.hiddenFluxUnobs, Submodule.mem_iInf]
    intro q
    change net.J ((net.Zop ^ q) (fwdFun g)).1 - net.blockDexit ((net.Zop ^ q) (fwdFun g)).1 = 0
    rw [sub_eq_zero, hJ_R]
    have hvec : net.blockDexit ((net.Zop ^ q) (fwdFun g)).1 = g.1 q • π := by
      ext i
      exact hfwd_exit g q i
    exact (hR_ker _).mpr ⟨g.1 q, hvec⟩
  let toUnobs : recKer G →ₗ[ℂ] net.hiddenFluxUnobs :=
    { toFun := fun g => ⟨fwdFun g, hfwd_mem g⟩
      map_add' := fun g1 g2 => by
        ext i k
        change (((iso i).symm ⟨π i • (g1.1 + g2.1), _⟩).1) k =
          (((iso i).symm ⟨π i • g1.1, _⟩).1 + ((iso i).symm ⟨π i • g2.1, _⟩).1) k
        have hsum : (⟨π i • (g1.1 + g2.1), by
              have hg' : (g1 + g2).1 ∈ ⨅ j : V, recKer (net.clock j).Zrestrict.charpoly :=
                hG_rec ▸ (g1 + g2).2
              exact Submodule.smul_mem _ (π i) ((Submodule.mem_iInf _).mp hg' i)⟩ :
              recKer (net.clock i).Zrestrict.charpoly) =
            ⟨π i • g1.1, by
              have hg' : g1.1 ∈ ⨅ j : V, recKer (net.clock j).Zrestrict.charpoly := hG_rec ▸ g1.2
              exact Submodule.smul_mem _ (π i) ((Submodule.mem_iInf _).mp hg' i)⟩ +
            ⟨π i • g2.1, by
              have hg' : g2.1 ∈ ⨅ j : V, recKer (net.clock j).Zrestrict.charpoly := hG_rec ▸ g2.2
              exact Submodule.smul_mem _ (π i) ((Submodule.mem_iInf _).mp hg' i)⟩ := by
          ext q; simp only [Submodule.coe_add, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
        rw [hsum, map_add]
        rfl
      map_smul' := fun a g => by
        ext i k
        have hsm : (⟨π i • (a • g).1, by
              have hg' : (a • g).1 ∈ ⨅ j : V, recKer (net.clock j).Zrestrict.charpoly :=
                hG_rec ▸ (a • g).2
              exact Submodule.smul_mem _ (π i) ((Submodule.mem_iInf _).mp hg' i)⟩ :
              recKer (net.clock i).Zrestrict.charpoly) =
            a • ⟨π i • g.1, by
              have hg' : g.1 ∈ ⨅ j : V, recKer (net.clock j).Zrestrict.charpoly := hG_rec ▸ g.2
              exact Submodule.smul_mem _ (π i) ((Submodule.mem_iInf _).mp hg' i)⟩ := by
          ext q; simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul]; ring
        change (((iso i).symm _).1) k = a * (((iso i).symm _).1) k
        rw [hsm, map_smul]
        rfl }
  have hbij : Function.Bijective toUnobs := by
    constructor
    · -- Injectivity
      intro g1 g2 h12
      obtain ⟨i0⟩ := ‹Nonempty V›
      ext q
      have heq := congrArg (fun u : net.hiddenFluxUnobs =>
        net.blockDexit ((net.Zop ^ q) u.1).1 i0) h12
      change net.blockDexit ((net.Zop ^ q) (fwdFun g1)).1 i0 =
        net.blockDexit ((net.Zop ^ q) (fwdFun g2)).1 i0 at heq
      rw [hfwd_exit g1 q i0, hfwd_exit g2 q i0] at heq
      exact mul_right_cancel₀ (hπ_ne i0) heq
    · -- Surjectivity: every `y ∈ hiddenFluxUnobs` has `(R - I) f(q) = 0`, hence `f(q) = g(q) • π`
      intro ⟨y, hyU⟩
      rw [ClockNetwork.hiddenFluxUnobs, Submodule.mem_iInf] at hyU
      have hprop : ∀ q : ℕ, ∃ c : ℂ, net.blockDexit ((net.Zop ^ q) y).1 = c • π := by
        intro q
        have hMq : net.J ((net.Zop ^ q) y).1 - net.blockDexit ((net.Zop ^ q) y).1 = 0 := hyU q
        rw [sub_eq_zero, hJ_R] at hMq
        exact (hR_ker _).mp hMq
      choose g hg using hprop
      have hg_i : ∀ i : V,
          (iso i ⟨y.1 i, (ClockNetwork.mem_Hsub net).mp y.2 i⟩).1 = π i • g := by
        intro i
        ext q
        have hq := congrFun (hg q) i
        have hz := hZpow_coord y q i
        change dotProduct (net.clock i).exitVec
          ((((net.clock i).Zrestrict ^ q) ⟨y.1 i, (ClockNetwork.mem_Hsub net).mp y.2 i⟩).1) =
          π i * g q
        rw [← hz]
        simpa [mul_comm] using hq
      have hg_mem : g ∈ recKer G := by
        rw [hG_rec, Submodule.mem_iInf]
        intro i
        have hmem_pi : π i • g ∈ recKer (net.clock i).Zrestrict.charpoly := by
          rw [← hg_i i]
          exact (iso i ⟨y.1 i, (ClockNetwork.mem_Hsub net).mp y.2 i⟩).2
        have hsm := Submodule.smul_mem _ (π i)⁻¹ hmem_pi
        simpa [inv_smul_smul₀ (hπ_ne i)] using hsm
      refine ⟨⟨g, hg_mem⟩, ?_⟩
      apply Subtype.ext
      apply Subtype.ext
      ext i k
      have hsub : (⟨y.1 i, (ClockNetwork.mem_Hsub net).mp y.2 i⟩ :
          (net.clock i).hiddenSubspace) =
          (iso i).symm ⟨π i • g, by
            have hg' : g ∈ ⨅ j : V, recKer (net.clock j).Zrestrict.charpoly := hG_rec ▸ hg_mem
            exact Submodule.smul_mem _ (π i) ((Submodule.mem_iInf _).mp hg' i)⟩ := by
        apply (iso i).injective
        rw [(iso i).apply_symm_apply]
        exact Subtype.ext (hg_i i)
      exact (congrFun (congrArg Subtype.val hsub) k).symm
  -- Assemble both conclusions
  let eG : recKer G ≃ₗ[ℂ] net.hiddenFluxUnobs := LinearEquiv.ofBijective toUnobs hbij
  let eU : net.hiddenFluxUnobs ≃ₗ[ℂ] net.unobsSubspace :=
    { toFun := fun v =>
        ⟨v.1.1, (net.mem_unobsSubspace_iff v.1.1).mpr
          ⟨v.1.2, by rw [← cayley_hamilton_unobs_eq net.Zop net.Mfl]; exact v.2⟩⟩
      invFun := fun v =>
        ⟨⟨v.1, ((net.mem_unobsSubspace_iff v.1).mp v.2).1⟩,
          by
            rw [ClockNetwork.hiddenFluxUnobs, cayley_hamilton_unobs_eq net.Zop net.Mfl]
            exact ((net.mem_unobsSubspace_iff v.1).mp v.2).2⟩
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }
  refine ⟨?_, ?_⟩
  · -- Part 1: invisible trajectories balance fluxes proportionally to `π`
    intro x hx q
    have hxH := ((net.mem_unobsSubspace_iff x).mp hx).1
    have hxU : (⟨x, hxH⟩ : net.Hsub) ∈ net.hiddenFluxUnobs := by
      rw [ClockNetwork.hiddenFluxUnobs, cayley_hamilton_unobs_eq net.Zop net.Mfl]
      exact ((net.mem_unobsSubspace_iff x).mp hx).2
    have hpow : ∀ m : ℕ, (net.fullA ^ m) x = ((net.Zop ^ m) ⟨x, hxH⟩).1 := by
      intro m
      induction m with
      | zero => rfl
      | succ m ih =>
        rw [pow_succ', Module.End.mul_apply, ih]
        rw [ClockNetwork.hiddenFluxUnobs, Submodule.mem_iInf] at hxU
        rw [net.fullA_eq_Zop_of_mem_ker_Mfl (hxU m)]
        rw [pow_succ', Module.End.mul_apply]
    rw [hpow q]
    rw [ClockNetwork.hiddenFluxUnobs, Submodule.mem_iInf] at hxU
    have hMq : net.J ((net.Zop ^ q) ⟨x, hxH⟩).1 - net.blockDexit ((net.Zop ^ q) ⟨x, hxH⟩).1 = 0 :=
      hxU q
    rw [sub_eq_zero, hJ_R] at hMq
    exact (hR_ker _).mp hMq
  · -- Part 2: exact dimension formula
    have hX : Module.finrank ℂ net.StateSpace = ∑ i : V, net.n i := by
      simp [ClockNetwork.StateSpace, Module.finrank_pi_fintype]
    have hdimU : Module.finrank ℂ net.unobsSubspace = G.natDegree := by
      rw [← (eG.trans eU).finrank_eq, recKer_finrank hG_ne]
    rw [hX, hdimU]

/-- **Theorem 2 Corollary (`thm:gcd`, Identical clocks)**:
for `V ≥ 1` identical order-`n` (`n ≥ 1`) clocks, `G` is associated to the shared degree-`(n - 1)`
polynomial `N`, so `d_occ = V * n - (n - 1)`. -/
theorem thm_gcd_identical_clocks [Nonempty V] {n : ℕ} (hn : 1 ≤ n)
    (cl : LocalClock ℂ n) (R : Matrix V V ℂ) (π : V → ℂ)
    (hπ_ne : ∀ i : V, π i ≠ 0)
    (hR_ker : ∀ f : V → ℂ, R.mulVec f = f ↔ ∃ c : ℂ, f = c • π)
    (hobs : ∀ (ζ : ℂ) (v : Fin n → ℂ),
      cl.T.mulVec v = ζ • v → dotProduct cl.c v = 0 → v = 0) :
    let net : ClockNetwork ℂ V :=
      { n := fun _ => n
        clock := fun _ => cl
        J :=
          { toFun := fun x => R.mulVec (fun j => dotProduct cl.exitVec (x j))
            map_add' := fun x y => by
              have hadd : (fun j => dotProduct cl.exitVec (x j + y j)) =
                  (fun j => dotProduct cl.exitVec (x j)) + (fun j => dotProduct cl.exitVec (y j)) := by
                ext j; exact dotProduct_add _ _ _
              simpa [hadd] using Matrix.mulVec_add R _ _
            map_smul' := fun a x => by
              have hsm : (fun j => dotProduct cl.exitVec (a • x j)) =
                  a • (fun j => dotProduct cl.exitVec (x j)) := by
                ext j; simp [dotProduct_smul]
              simpa [hsm] using Matrix.mulVec_smul R a _ } }
    Module.finrank ℂ net.StateSpace - Module.finrank ℂ net.unobsSubspace =
      Fintype.card V * n - (n - 1) := by
  intro net
  have hmain := thm_gcd_common_survival_zero net R π (fun _ => rfl) hπ_ne hR_ker (fun _ => hobs)
  rw [hmain.2]
  have hsum : ∑ _i : V, net.n _i = Fintype.card V * n := by simp [net]
  rw [hsum]
  congr 1
  -- Show `deg (polyListGcd (map (const N))) = n - 1`
  let N := cl.Zrestrict.charpoly
  have hN_ne : N ≠ 0 := cl.Zrestrict.charpoly_monic.ne_zero
  have hN_deg : N.natDegree = n - 1 := by
    rw [LinearMap.charpoly_natDegree, cl.hiddenSubspace_finrank hn]
  let L : List ℂ[X] := ((Finset.univ : Finset V).toList).map fun _ => N
  have hdvd1 : polyListGcd L ∣ N := by
    obtain ⟨i0⟩ := ‹Nonempty V›
    exact polyListGcd_dvd L (List.mem_map.mpr ⟨i0, Finset.mem_toList.mpr (Finset.mem_univ i0), rfl⟩)
  have hdvd2 : N ∣ polyListGcd L := by
    refine dvd_polyListGcd L fun P hP => ?_
    rcases List.mem_map.mp hP with ⟨_, _, rfl⟩
    exact dvd_refl N
  have hG_ne : polyListGcd L ≠ 0 := by
    obtain ⟨i0⟩ := ‹Nonempty V›
    exact polyListGcd_ne_zero
      (List.mem_map.mpr ⟨i0, Finset.mem_toList.mpr (Finset.mem_univ i0), rfl⟩) hN_ne
  have hle1 : (polyListGcd L).natDegree ≤ N.natDegree := Polynomial.natDegree_le_of_dvd hdvd1 hN_ne
  have hle2 : N.natDegree ≤ (polyListGcd L).natDegree := Polynomial.natDegree_le_of_dvd hdvd2 hG_ne
  change (polyListGcd L).natDegree = n - 1
  omega

/-- **Theorem 2 (`thm:gcd`, Irreducible real column-stochastic routing version)**:
derives the strictly positive Perron–Frobenius vector `π` and 1D fixed-point space
`ker (R - I) = span {π}` internally via `perron_frobenius_colStochastic_irreducible_complex`
from `IsColStochastic R` and `IsIrreducibleRouting R`, eliminating all assumed Perron hypotheses! -/
theorem thm_gcd_common_survival_zero_irreducible [Nonempty V]
    (net : ClockNetwork ℂ V)
    (R : Matrix V V ℝ) (hR : IsColStochastic R) (hirr : IsIrreducibleRouting R)
    (hJ_R : ∀ x, net.J x = (R.map Complex.ofReal).mulVec (net.blockDexit x))
    (hobs : ∀ i (ζ : ℂ) (v : Fin (net.n i) → ℂ),
      (net.clock i).T.mulVec v = ζ • v → dotProduct (net.clock i).c v = 0 → v = 0) :
    let polyList : List ℂ[X] := (Finset.univ.toList).map fun i => (net.clock i).Zrestrict.charpoly
    let G : ℂ[X] := polyListGcd polyList
    ∃ π : V → ℂ, (∀ i : V, π i ≠ 0) ∧
      (∀ x ∈ net.unobsSubspace, ∀ q : ℕ, ∃ c : ℂ,
        net.blockDexit ((net.fullA ^ q) x) = c • π) ∧
      Module.finrank ℂ net.StateSpace - Module.finrank ℂ net.unobsSubspace =
        (∑ i : V, net.n i) - G.natDegree := by
  obtain ⟨π, hπ_simp, hπ_pos, _, hR_ker⟩ :=
    perron_frobenius_colStochastic_irreducible_complex hR hirr
  let πC : V → ℂ := fun i => (π i : ℂ)
  have hπC_ne : ∀ i : V, πC i ≠ 0 := fun i => Complex.ofReal_ne_zero.mpr (hπ_pos i).ne'
  have hmain := thm_gcd_common_survival_zero net (R.map Complex.ofReal) πC hJ_R hπC_ne hR_ker hobs
  exact ⟨πC, hπC_ne, hmain.1, hmain.2⟩

/-- Pure `n`-stage Erlang local clock of rate `r ≠ 0` (`n ≥ 1`): `T = -r I + r subdiag`,
`b = e_0`, `c = 𝟏`. -/
def erlangLocalClock (n : ℕ) [NeZero n] (r : ℂ) : LocalClock ℂ n where
  T := Matrix.of fun i j =>
    (if i = j then -r else 0) + (if i.val = j.val + 1 then r else 0)
  b := Pi.single ⟨0, NeZero.pos n⟩ 1
  c := fun _ => 1
  hcb := by simp [dotProduct]

/-- PBH observability and controllability of every nonzero-rate Erlang-`n` clock. -/
lemma erlangLocalClock_pbh_observable_and_controllable (n : ℕ) [NeZero n] {r : ℂ} (hr : r ≠ 0) :
    (∀ (ζ : ℂ) (v : Fin n → ℂ),
      (erlangLocalClock n r).T.mulVec v = ζ • v →
        dotProduct (erlangLocalClock n r).c v = 0 → v = 0) ∧
    (∀ (ζ : ℂ) (u : Fin n → ℂ),
      (erlangLocalClock n r).Tᵀ.mulVec u = ζ • u →
        dotProduct u (erlangLocalClock n r).b = 0 → u = 0) := by
  have hTv : ∀ (v : Fin n → ℂ) (k : Fin n),
      (erlangLocalClock n r).T.mulVec v k =
        -r * v k + if h : 0 < k.val then r * v ⟨k.val - 1, by omega⟩ else 0 := by
    intro v k
    simp only [erlangLocalClock, Matrix.mulVec, dotProduct, Matrix.of_apply, add_mul,
      Finset.sum_add_distrib, ite_mul, zero_mul]
    have h1 : ∑ j : Fin n, (if k = j then -r * v j else 0) = -r * v k := by
      simp
    rw [h1]
    congr 1
    by_cases hk : 0 < k.val
    · rw [dif_pos hk]
      let p : Fin n := ⟨k.val - 1, by omega⟩
      rw [Finset.sum_eq_single p]
      · have hp : k.val = p.val + 1 := by dsimp [p]; omega
        simp [hp]
      · intro j _ hjp
        have hne : k.val ≠ j.val + 1 := by
          intro h; apply hjp; ext; dsimp [p]; omega
        simp [hne]
      · intro h; exact absurd (Finset.mem_univ p) h
    · rw [dif_neg hk]
      refine Finset.sum_eq_zero fun j _ => ?_
      have hne : k.val ≠ j.val + 1 := by omega
      simp [hne]
  constructor
  · intro ζ v hEig hc0
    by_cases hzr : ζ + r = 0
    · have hv_lt : ∀ k : Fin n, k.val + 1 < n → v k = 0 := by
        intro k hk
        let kn : Fin n := ⟨k.val + 1, hk⟩
        have hkn := congrFun hEig kn
        rw [hTv v kn] at hkn
        have hpos : 0 < kn.val := by dsimp [kn]; omega
        rw [dif_pos hpos] at hkn
        have hprev : (⟨kn.val - 1, by omega⟩ : Fin n) = k := by ext; dsimp [kn]
        rw [hprev] at hkn
        simp only [Pi.smul_apply, smul_eq_mul] at hkn
        have hrv : r * v k = (ζ + r) * v kn := by linear_combination hkn
        rw [hzr, zero_mul] at hrv
        exact (mul_eq_zero.mp hrv).resolve_left hr
      have hlast_idx : n - 1 < n := by have := NeZero.pos n; omega
      let kl : Fin n := ⟨n - 1, hlast_idx⟩
      have hsum : ∑ k : Fin n, v k = v kl := by
        rw [Finset.sum_eq_single kl]
        · intro k _ hkl
          exact hv_lt k (by have := k.isLt; have : k.val ≠ n - 1 := fun h => hkl (Fin.ext h); omega)
        · intro h; exact absurd (Finset.mem_univ kl) h
      have hvl0 : v kl = 0 := by
        rw [← hsum]
        simpa [erlangLocalClock, dotProduct] using hc0
      ext k
      by_cases hkl : k = kl
      · subst hkl; exact hvl0
      · exact hv_lt k (by have := k.isLt; have : k.val ≠ n - 1 := fun h => hkl (Fin.ext h); omega)
    · have hzero : ∀ m : ℕ, ∀ hm : m < n, v ⟨m, hm⟩ = 0 := by
        intro m
        induction m with
        | zero =>
          intro hm
          have h0 := congrFun hEig ⟨0, hm⟩
          rw [hTv v ⟨0, hm⟩, dif_neg (by simp)] at h0
          simp only [Pi.smul_apply, smul_eq_mul, add_zero] at h0
          have hmul : (ζ + r) * v ⟨0, hm⟩ = 0 := by linear_combination -h0
          exact (mul_eq_zero.mp hmul).resolve_left hzr
        | succ m ih =>
          intro hm
          have hs := congrFun hEig ⟨m + 1, hm⟩
          rw [hTv v ⟨m + 1, hm⟩, dif_pos (Nat.succ_pos m)] at hs
          have hprev : v ⟨m, by omega⟩ = 0 := ih (by omega)
          simp only [Pi.smul_apply, smul_eq_mul, Nat.add_sub_cancel, hprev, mul_zero, add_zero] at hs
          have hmul : (ζ + r) * v ⟨m + 1, hm⟩ = 0 := by linear_combination -hs
          exact (mul_eq_zero.mp hmul).resolve_left hzr
      ext k; exact hzero k.val k.isLt
  · -- Controllability: `(Tᵀ u)_k = -r u_k + r u_{k+1}` (for `k + 1 < n`), `u_0 = 0 ⇒ u = 0`
    intro ζ u hEig hb0
    have hu0 : u ⟨0, NeZero.pos n⟩ = 0 := by
      have hdot : dotProduct u (erlangLocalClock n r).b = u ⟨0, NeZero.pos n⟩ := by
        simp [erlangLocalClock, dotProduct_single]
      rwa [hdot] at hb0
    have hTtu : ∀ (k : Fin n) (hk : k.val + 1 < n),
        (erlangLocalClock n r).Tᵀ.mulVec u k = -r * u k + r * u ⟨k.val + 1, hk⟩ := by
      intro k hk
      simp only [erlangLocalClock, Matrix.mulVec, dotProduct, Matrix.transpose_apply,
        Matrix.of_apply, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul]
      have h1 : ∑ j : Fin n, (if j = k then -r * u j else 0) = -r * u k := by simp
      rw [h1]; congr 1
      let kn : Fin n := ⟨k.val + 1, hk⟩
      rw [Finset.sum_eq_single kn]
      · simp [kn]
      · intro j _ hj
        have hne : j.val ≠ k.val + 1 := fun h => hj (Fin.ext h)
        simp [hne]
      · intro h; exact absurd (Finset.mem_univ kn) h
    have hzero : ∀ m : ℕ, ∀ hm : m < n, u ⟨m, hm⟩ = 0 := by
      intro m
      induction m with
      | zero => intro _; exact hu0
      | succ m ih =>
        intro hm
        have hprev : u ⟨m, by omega⟩ = 0 := ih (by omega)
        have hm_eq := congrFun hEig ⟨m, by omega⟩
        rw [hTtu ⟨m, by omega⟩ hm] at hm_eq
        simp only [Pi.smul_apply, smul_eq_mul, hprev, mul_zero, zero_add] at hm_eq
        exact (mul_eq_zero.mp hm_eq).resolve_left hr
    ext k; exact hzero k.val k.isLt

/-- **Concrete headline instance (`Figure 2a`, Theorems 1 & 2)**:
the constructed 3-node cyclic network of identical 16-stage Erlang clocks (`erlangLocalClock 16 16`)
under the irreducible column-stochastic 3-cycle shift matrix `R_3` has `48` physical states,
`15`-dimensional unobservable subspace, and exact occupation minimal dimension `48 - 15 = 33`
(proved end-to-end via `thm_gcd_common_survival_zero_irreducible`, NOT `norm_num`)! -/
theorem erlang16_three_cycle_occ_dim :
    let R3 : Matrix (Fin 3) (Fin 3) ℝ :=
      Matrix.of fun i j => if i.val = (j.val + 1) % 3 then 1 else 0
    let cl := erlangLocalClock 16 (16 : ℂ)
    let net : ClockNetwork ℂ (Fin 3) :=
      { n := fun _ => 16
        clock := fun _ => cl
        J :=
          { toFun := fun x => (R3.map Complex.ofReal).mulVec (fun j => dotProduct cl.exitVec (x j))
            map_add' := fun x y => by
              have hadd : (fun j => dotProduct cl.exitVec (x j + y j)) =
                  (fun j => dotProduct cl.exitVec (x j)) + (fun j => dotProduct cl.exitVec (y j)) := by
                ext j; exact dotProduct_add _ _ _
              simpa [hadd] using Matrix.mulVec_add (R3.map Complex.ofReal) _ _
            map_smul' := fun a x => by
              have hsm : (fun j => dotProduct cl.exitVec (a • x j)) =
                  a • (fun j => dotProduct cl.exitVec (x j)) := by
                ext j; simp [dotProduct_smul]
              simpa [hsm] using Matrix.mulVec_smul (R3.map Complex.ofReal) a _ } }
    IsColStochastic R3 ∧ IsIrreducibleRouting R3 ∧
      Module.finrank ℂ net.StateSpace = 48 ∧
      Module.finrank ℂ net.unobsSubspace = 15 ∧
      Module.finrank ℂ net.StateSpace - Module.finrank ℂ net.unobsSubspace = 33 := by
  intro R3 cl net
  have hR3_col : IsColStochastic R3 := by
    refine ⟨fun i j => by simp only [R3, Matrix.of_apply]; split_ifs <;> norm_num, fun j => ?_⟩
    fin_cases j
    · rw [Fin.sum_univ_three]; norm_num [R3]
    · rw [Fin.sum_univ_three]; norm_num [R3]
    · rw [Fin.sum_univ_three]; norm_num [R3]
  have hR3_irr : IsIrreducibleRouting R3 := by
    intro S hS_ne hS_univ
    obtain ⟨j, hjS⟩ := hS_ne
    let j1 : Fin 3 := ⟨(j.val + 1) % 3, Nat.mod_lt _ (by omega)⟩
    let j2 : Fin 3 := ⟨(j1.val + 1) % 3, Nat.mod_lt _ (by omega)⟩
    by_cases h1 : j1 ∉ S
    · exact ⟨j1, h1, j, hjS, by simp [R3, j1]⟩
    · push Not at h1
      by_cases h2 : j2 ∉ S
      · exact ⟨j2, h2, j1, h1, by simp [R3, j2]⟩
      · push Not at h2
        exfalso
        apply hS_univ
        ext x
        simp only [Finset.mem_univ, iff_true]
        dsimp only [j1, j2] at h1 h2
        fin_cases j <;> fin_cases x <;> first | exact hjS | exact h1 | exact h2
  have hobs : ∀ (ζ : ℂ) (v : Fin 16 → ℂ),
      cl.T.mulVec v = ζ • v → dotProduct cl.c v = 0 → v = 0 :=
    (erlangLocalClock_pbh_observable_and_controllable 16 (by norm_num : (16 : ℂ) ≠ 0)).1
  obtain ⟨π, _, hπ_pos, _, hR_ker⟩ :=
    perron_frobenius_colStochastic_irreducible_complex hR3_col hR3_irr
  have hident := thm_gcd_identical_clocks (V := Fin 3) (by omega : 1 ≤ 16) cl
    (R3.map Complex.ofReal) (fun i => (π i : ℂ))
    (fun i => Complex.ofReal_ne_zero.mpr (hπ_pos i).ne') hR_ker hobs
  have hdim_X : Module.finrank ℂ net.StateSpace = 48 := by
    simp [net, ClockNetwork.StateSpace, Module.finrank_pi_fintype]
  have hdiff : Module.finrank ℂ net.StateSpace - Module.finrank ℂ net.unobsSubspace = 33 := by
    simpa [net] using hident
  have hle : Module.finrank ℂ net.unobsSubspace ≤ Module.finrank ℂ net.StateSpace :=
    Submodule.finrank_le net.unobsSubspace
  refine ⟨hR3_col, hR3_irr, hdim_X, by omega, hdiff⟩

end TheoremTwoGcd

end DRN
