import DirichletDivisor.AlgorithmSpec
import DirichletDivisor.ShellCost

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor

/-! # DRAFT (not compiled): concrete cost model for the block / table / row stages

Per-shell costs are summed over the shells `X_j = N^{9/28} 2^j ≤ M`, each multiplied by a
polylog unit-work factor `(log N)^w` (the note's `(log N)^{O(1)}` bit-operation overhead;
any fixed `w` works).  The per-shell bounds come from `ShellCost.lean`.
-/

/-- Polylog factor `P = ((A+6) ln N)^4 / 4`, so that `M = N^{5/14} · P`. -/
noncomputable def Ppar (A N : ℝ) : ℝ := ((A + 6) * Real.log N) ^ 4 / 4

theorem Mpar_eq (A N : ℝ) (hN : 0 < N) : Mpar A N = N ^ (5 / 14 : ℝ) * Ppar A N := by
  have h1 : Hpar N ^ 2 = N ^ (9 / 14 : ℝ) := by
    unfold Hpar
    rw [← Real.rpow_natCast, ← Real.rpow_mul hN.le]
    norm_num
  have h2 : N / N ^ (9 / 14 : ℝ) = N ^ (5 / 14 : ℝ) := by
    rw [show (5 / 14 : ℝ) = 1 - 9 / 14 by norm_num, Real.rpow_sub hN, Real.rpow_one]
  unfold Mpar Ppar
  rw [h1, ← h2]
  ring

theorem Ppar_ge_one (A N : ℝ) (hA : 0 ≤ A) (hN : 2 ≤ N) : 1 ≤ Ppar A N := by
  have hl : (0.69 : ℝ) ≤ Real.log N := by
    have h1 := Real.log_le_log (by norm_num : (0 : ℝ) < 2) hN
    have h2 := Real.log_two_gt_d9
    linarith
  have hT : (4 : ℝ) ≤ (A + 6) * Real.log N := by nlinarith
  have h4 := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 4) hT 4
  unfold Ppar
  linarith

theorem rpow_le_pow3 (P r : ℝ) (hP : 1 ≤ P) (hr : r ≤ 3) : P ^ r ≤ P ^ 3 := by
  rw [← Real.rpow_natCast]
  exact Real.rpow_le_rpow_of_exponent_le hP (by exact_mod_cast hr)

theorem blkLen_nonneg (N X : ℝ) (hN : 0 ≤ N) (hX : 0 ≤ X) : 0 ≤ blkLen N X :=
  mul_nonneg (Real.rpow_nonneg hN _) (Real.rpow_nonneg hX _)

theorem floor_blk_le (N X : ℝ) (hN : 0 ≤ N) (hX : 0 ≤ X) :
    (⌊blkLen N X⌋₊ : ℝ) ≤ blkLen N X :=
  Nat.floor_le (blkLen_nonneg N X hN hX)

theorem Q_nonneg (A N e : ℝ) (hA : 0 ≤ A) (hN : 2 ≤ N) :
    0 ≤ 2 * (N ^ e * Ppar A N ^ 3) := by
  have hP := Ppar_ge_one A N hA hN
  have h3 : 0 ≤ Ppar A N ^ 3 := pow_nonneg (by linarith) 3
  have hNe : 0 ≤ N ^ e := Real.rpow_nonneg (by linarith) _
  exact mul_nonneg (by norm_num) (mul_nonneg hNe h3)

/-! ## Per-shell bounds (uniform in the shell) -/

theorem shell_ctx (A N X : ℝ) (hA : 0 ≤ A) (hN : 2 ≤ N)
    (hXlo : N ^ (9 / 28 : ℝ) ≤ X) (hXhi : X ≤ Mpar A N) :
    1 ≤ N ∧ 1 ≤ Ppar A N ∧ 0 < X ∧ X ≤ N ^ (5 / 14 : ℝ) * Ppar A N := by
  have hN0 : 0 < N := by linarith
  refine ⟨by linarith, Ppar_ge_one A N hA hN, ?_, ?_⟩
  · exact lt_of_lt_of_le (Real.rpow_pos_of_pos hN0 _) hXlo
  · rw [← Mpar_eq A N hN0]
    exact hXhi

theorem shell_block_Q (A N X : ℝ) (hA : 0 ≤ A) (hN : 2 ≤ N)
    (hXlo : N ^ (9 / 28 : ℝ) ≤ X) (hXhi : X ≤ Mpar A N) :
    X / (⌊blkLen N X⌋₊ : ℝ) ≤ 2 * (N ^ (9 / 28 : ℝ) * Ppar A N ^ 3) := by
  obtain ⟨hN1, hP, hX, hXhi'⟩ := shell_ctx A N X hA hN hXlo hXhi
  have h := shell_blocks_floor N (Ppar A N) X hN1 hP hX hXlo hXhi'
  have hp : Ppar A N ^ (5 / 8 : ℝ) ≤ Ppar A N ^ 3 := rpow_le_pow3 _ _ hP (by norm_num)
  have hNn : 0 ≤ N ^ (9 / 28 : ℝ) := Real.rpow_nonneg (by linarith) _
  have := mul_le_mul_of_nonneg_left hp hNn
  linarith

theorem shell_table_Q (A N X : ℝ) (hA : 0 ≤ A) (hN : 2 ≤ N)
    (hXlo : N ^ (9 / 28 : ℝ) ≤ X) (hXhi : X ≤ Mpar A N) :
    (⌊blkLen N X⌋₊ : ℝ) ^ 6 * min ((⌊blkLen N X⌋₊ : ℝ) ^ 4) (1 + AX N X)
      ≤ 2 * (N ^ (9 / 28 : ℝ) * Ppar A N ^ 3) := by
  obtain ⟨hN1, hP, hX, hXhi'⟩ := shell_ctx A N X hA hN hXlo hXhi
  have hN0 : 0 < N := by linarith
  have hK0 : (0 : ℝ) ≤ (⌊blkLen N X⌋₊ : ℝ) := Nat.cast_nonneg _
  have hKle := floor_blk_le N X hN0.le hX.le
  have hA' : AX N X ≤ N ^ (3 / 28 : ℝ) := by
    unfold AX KX
    calc Real.sqrt N * (⌊blkLen N X⌋₊ : ℝ) ^ 4 * X ^ (-(3 / 2 : ℝ))
        ≤ Real.sqrt N * blkLen N X ^ 4 * X ^ (-(3 / 2 : ℝ)) :=
          mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hK0 hKle 4) (Real.sqrt_nonneg _))
            (Real.rpow_nonneg hX.le _)
      _ = N ^ (3 / 28 : ℝ) := shell_A N X hN0 hX
  have h1 : 1 + N ^ (3 / 28 : ℝ) ≤ 2 * N ^ (3 / 28 : ℝ) := one_add_A_le N hN1
  have hmin : min ((⌊blkLen N X⌋₊ : ℝ) ^ 4) (1 + AX N X) ≤ 2 * N ^ (3 / 28 : ℝ) :=
    (min_le_right _ _).trans (by linarith)
  have h2 := shell_table N (Ppar A N) X hN0 hP hX hXhi'
  have hNn : 0 ≤ N ^ (3 / 28 : ℝ) := Real.rpow_nonneg hN0.le _
  have hNn' : 0 ≤ N ^ (9 / 28 : ℝ) := Real.rpow_nonneg hN0.le _
  have hp : Ppar A N ^ (9 / 4 : ℝ) ≤ Ppar A N ^ 3 := rpow_le_pow3 _ _ hP (by norm_num)
  have hp' := mul_le_mul_of_nonneg_left hp hNn'
  calc (⌊blkLen N X⌋₊ : ℝ) ^ 6 * min ((⌊blkLen N X⌋₊ : ℝ) ^ 4) (1 + AX N X)
      ≤ (⌊blkLen N X⌋₊ : ℝ) ^ 6 * (2 * N ^ (3 / 28 : ℝ)) :=
        mul_le_mul_of_nonneg_left hmin (pow_nonneg hK0 6)
    _ ≤ blkLen N X ^ 6 * (2 * N ^ (3 / 28 : ℝ)) :=
        mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hK0 hKle 6) (by linarith)
    _ = 2 * (blkLen N X ^ 6 * N ^ (3 / 28 : ℝ)) := by ring
    _ ≤ 2 * (N ^ (9 / 28 : ℝ) * Ppar A N ^ (9 / 4 : ℝ)) := by linarith
    _ ≤ 2 * (N ^ (9 / 28 : ℝ) * Ppar A N ^ 3) := by linarith

theorem shell_term_Q (A N X : ℝ) (hA : 0 ≤ A) (hN : 2 ≤ N)
    (hXlo : N ^ (9 / 28 : ℝ) ≤ X) (hXhi : X ≤ Mpar A N) :
    (⌊blkLen N X⌋₊ : ℝ) * Real.sqrt X ≤ 2 * (N ^ (6 / 28 : ℝ) * Ppar A N ^ 3) := by
  obtain ⟨hN1, hP, hX, hXhi'⟩ := shell_ctx A N X hA hN hXlo hXhi
  have hN0 : 0 < N := by linarith
  have h := shell_terminal N (Ppar A N) X hN0 hP hX hXhi'
  have hle : (⌊blkLen N X⌋₊ : ℝ) * Real.sqrt X ≤ blkLen N X * Real.sqrt X :=
    mul_le_mul_of_nonneg_right (floor_blk_le N X hN0.le hX.le) (Real.sqrt_nonneg _)
  have e : (3 / 14 : ℝ) = 6 / 28 := by norm_num
  rw [e] at h
  have hp : Ppar A N ^ (7 / 8 : ℝ) ≤ Ppar A N ^ 3 := rpow_le_pow3 _ _ hP (by norm_num)
  have hNn : 0 ≤ N ^ (6 / 28 : ℝ) := Real.rpow_nonneg hN0.le _
  have h3 := mul_le_mul_of_nonneg_left hp hNn
  have hpos : 0 ≤ N ^ (6 / 28 : ℝ) * Ppar A N ^ 3 :=
    mul_nonneg hNn (pow_nonneg (by linarith) 3)
  linarith

/-! ## Shell schedule and the sum over shells -/

/-- `j`-th shell start: `X_j = N^{9/28} 2^j`. -/
noncomputable def shellX (N : ℝ) (j : ℕ) : ℝ := N ^ (9 / 28 : ℝ) * 2 ^ j

/-- Enough indices to cover `[N^{9/28}, M]`. -/
noncomputable def nShells (M : ℝ) : ℕ := ⌈Real.logb 2 M⌉₊ + 1

/-- Indices of the shells that start at or below `M`. -/
noncomputable def shellSet (A N : ℝ) : Finset ℕ :=
  (range (nShells (Mpar A N))).filter (fun j => shellX N j ≤ Mpar A N)

theorem shellX_ge (N : ℝ) (hN : 0 ≤ N) (j : ℕ) : N ^ (9 / 28 : ℝ) ≤ shellX N j := by
  unfold shellX
  exact le_mul_of_one_le_right (Real.rpow_nonneg hN _) (one_le_pow₀ (by norm_num))

theorem shellSum_le (A N Q : ℝ) (hQ : 0 ≤ Q) (c : ℝ → ℝ) (hN : 0 ≤ N)
    (hc : ∀ X, N ^ (9 / 28 : ℝ) ≤ X → X ≤ Mpar A N → c X ≤ Q) :
    ∑ j ∈ shellSet A N, c (shellX N j) ≤ (nShells (Mpar A N) : ℝ) * Q := by
  have h1 : ∑ j ∈ shellSet A N, c (shellX N j) ≤ (shellSet A N).card • Q :=
    Finset.sum_le_card_nsmul _ _ _ (fun j hj => by
      have hj' := (Finset.mem_filter.mp hj).2
      exact hc _ (shellX_ge N hN j) hj')
  have h2 : (shellSet A N).card ≤ nShells (Mpar A N) := by
    unfold shellSet
    exact (Finset.card_filter_le _ _).trans (by simp)
  rw [nsmul_eq_mul] at h1
  exact h1.trans (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr h2) hQ)

/-- The number of shells is `O(log N)`. -/
theorem nShells_le (A N : ℝ) (hA : 0 ≤ A) (hN : 2 ≤ N) :
    (nShells (Mpar A N) : ℝ)
      ≤ ((5 / 14 + 4 * (A + 6) + 2) / Real.log 2) * Real.log N := by
  have hN0 : 0 < N := by linarith
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlogN : Real.log 2 ≤ Real.log N := Real.log_le_log (by norm_num) hN
  have hlogpos : 0 < Real.log N := by linarith
  have hP1 := Ppar_ge_one A N hA hN
  have hP0 : 0 < Ppar A N := by linarith
  have hT : 0 < (A + 6) * Real.log N := by
    apply mul_pos (by linarith) hlogpos
  have hM : Mpar A N = N ^ (5 / 14 : ℝ) * Ppar A N := Mpar_eq A N hN0
  have hlogP : Real.log (Ppar A N) ≤ 4 * ((A + 6) * Real.log N) := by
    have h1 : Ppar A N ≤ ((A + 6) * Real.log N) ^ 4 := by
      unfold Ppar
      nlinarith [pow_nonneg hT.le 4]
    calc Real.log (Ppar A N) ≤ Real.log (((A + 6) * Real.log N) ^ 4) :=
          Real.log_le_log hP0 h1
      _ = 4 * Real.log ((A + 6) * Real.log N) := by
          rw [Real.log_pow]
          norm_num
      _ ≤ 4 * ((A + 6) * Real.log N - 1) := by
          have := Real.log_le_sub_one_of_pos hT
          linarith
      _ ≤ 4 * ((A + 6) * Real.log N) := by linarith
  have hlogM : Real.log (Mpar A N) ≤ (5 / 14 + 4 * (A + 6)) * Real.log N := by
    rw [hM, Real.log_mul (Real.rpow_pos_of_pos hN0 _).ne' hP0.ne', Real.log_rpow hN0]
    nlinarith
  have hMge1 : 1 ≤ Mpar A N := by
    rw [hM]
    exact one_le_mul_of_one_le_of_one_le
      (Real.one_le_rpow (by linarith) (by norm_num)) hP1
  have hlb0 : 0 ≤ Real.logb 2 (Mpar A N) := Real.logb_nonneg (by norm_num) hMge1
  have hc := Nat.ceil_lt_add_one hlb0
  have hlogb : Real.logb 2 (Mpar A N) = Real.log (Mpar A N) / Real.log 2 := rfl
  have hdiv : Real.logb 2 (Mpar A N)
      ≤ ((5 / 14 + 4 * (A + 6)) * Real.log N) / Real.log 2 := by
    rw [hlogb]
    exact div_le_div_of_nonneg_right hlogM hl2.le
  have h2 : 2 ≤ 2 * Real.log N / Real.log 2 := by
    rw [le_div_iff₀ hl2]
    linarith
  have hfin : ((5 / 14 + 4 * (A + 6) + 2) / Real.log 2) * Real.log N
      = ((5 / 14 + 4 * (A + 6)) * Real.log N) / Real.log 2 + 2 * Real.log N / Real.log 2 := by
    ring
  unfold nShells
  push_cast
  rw [hfin]
  linarith

/-! ## Concrete cost functions -/

noncomputable def blockCostM (w : ℕ) (A N : ℝ) : ℝ :=
  Real.log N ^ w * ∑ j ∈ shellSet A N, shellX N j / (⌊blkLen N (shellX N j)⌋₊ : ℝ)

noncomputable def tableCostM (w : ℕ) (A N : ℝ) : ℝ :=
  Real.log N ^ w * ∑ j ∈ shellSet A N,
    (⌊blkLen N (shellX N j)⌋₊ : ℝ) ^ 6 *
      min ((⌊blkLen N (shellX N j)⌋₊ : ℝ) ^ 4) (1 + AX N (shellX N j))

noncomputable def rowCostM (w : ℕ) (A N : ℝ) : ℝ :=
  Real.log N ^ w * ∑ j ∈ shellSet A N,
    (⌊blkLen N (shellX N j)⌋₊ : ℝ) * Real.sqrt (shellX N j)

/-- Constant in the final polylog bound. -/
noncomputable def Cshell (A : ℝ) : ℝ :=
  ((5 / 14 + 4 * (A + 6) + 2) / Real.log 2) * (2 * (A + 6) ^ 12 / 64)

theorem Cshell_nonneg (A : ℝ) (hA : 0 ≤ A) : 0 ≤ Cshell A := by
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have h1 : 0 ≤ (5 / 14 + 4 * (A + 6) + 2) / Real.log 2 :=
    div_nonneg (by linarith) hl2.le
  have h2 : 0 ≤ 2 * (A + 6) ^ 12 / 64 := by positivity
  exact mul_nonneg h1 h2

theorem total_le (w : ℕ) (A : ℝ) (hA : 0 ≤ A) (e N : ℝ) (hN : 2 ≤ N) (S : ℝ)
    (hS : S ≤ (nShells (Mpar A N) : ℝ) * (2 * (N ^ e * Ppar A N ^ 3))) :
    Real.log N ^ w * S ≤ Cshell A * N ^ e * Real.log N ^ (w + 13) := by
  have hlog : 0 < Real.log N := Real.log_pos (by linarith)
  have hnS := nShells_le A N hA hN
  have hQ := Q_nonneg A N e hA hN
  calc Real.log N ^ w * S
      ≤ Real.log N ^ w * ((nShells (Mpar A N) : ℝ) * (2 * (N ^ e * Ppar A N ^ 3))) :=
        mul_le_mul_of_nonneg_left hS (pow_nonneg hlog.le w)
    _ ≤ Real.log N ^ w * ((((5 / 14 + 4 * (A + 6) + 2) / Real.log 2) * Real.log N)
          * (2 * (N ^ e * Ppar A N ^ 3))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hnS hQ)
          (pow_nonneg hlog.le w)
    _ = Cshell A * N ^ e * Real.log N ^ (w + 13) := by
        unfold Cshell Ppar
        ring

/-! ## The three `CostBound`s -/

theorem blockCostM_costBound (w : ℕ) (A : ℝ) (hA : 0 ≤ A) :
    CostBound (9 / 28) (blockCostM w A) := by
  refine ⟨Cshell A, w + 13, Cshell_nonneg A hA, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hS := shellSum_le A N (2 * (N ^ (9 / 28 : ℝ) * Ppar A N ^ 3))
    (Q_nonneg A N _ hA hN) (fun X => X / (⌊blkLen N X⌋₊ : ℝ)) hN0.le
    (fun X h1 h2 => shell_block_Q A N X hA hN h1 h2)
  exact total_le w A hA (9 / 28) N hN _ hS

theorem tableCostM_costBound (w : ℕ) (A : ℝ) (hA : 0 ≤ A) :
    CostBound (9 / 28) (tableCostM w A) := by
  refine ⟨Cshell A, w + 13, Cshell_nonneg A hA, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hS := shellSum_le A N (2 * (N ^ (9 / 28 : ℝ) * Ppar A N ^ 3))
    (Q_nonneg A N _ hA hN)
    (fun X => (⌊blkLen N X⌋₊ : ℝ) ^ 6 * min ((⌊blkLen N X⌋₊ : ℝ) ^ 4) (1 + AX N X)) hN0.le
    (fun X h1 h2 => shell_table_Q A N X hA hN h1 h2)
  exact total_le w A hA (9 / 28) N hN _ hS

theorem rowCostM_costBound (w : ℕ) (A : ℝ) (hA : 0 ≤ A) :
    CostBound (6 / 28) (rowCostM w A) := by
  refine ⟨Cshell A, w + 13, Cshell_nonneg A hA, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hS := shellSum_le A N (2 * (N ^ (6 / 28 : ℝ) * Ppar A N ^ 3))
    (Q_nonneg A N _ hA hN) (fun X => (⌊blkLen N X⌋₊ : ℝ) * Real.sqrt X) hN0.le
    (fun X h1 h2 => shell_term_Q A N X hA hN h1 h2)
  exact total_le w A hA (6 / 28) N hN _ hS

end DirichletDivisor
