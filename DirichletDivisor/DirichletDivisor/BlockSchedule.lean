import DirichletDivisor.BlockStage

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor

/-! # DRAFT (not compiled): the concrete shell schedule and `BlkValSpec` for `blockStage`

With `N = n + 1`, `X_j = N^{9/28} 2^j` (`shellX`):

* `schedS A n j = min ⌊X_j⌋ M`   (shell `j` covers products in `(s j, s (j+1)]`),
* `schedJ A n  = ⌈log₂ (M / N^{9/28})⌉`  (number of shells; all of them are live, `X_j < M`),
* `schedK n j  = ⌊blkLen N X_j⌋`   (block length `K_X`).

Facts: `s 0 = X0n n`, `s` monotone, `s J = Mn A n`, `K ≥ 1`, and `range J ⊆ shellSet`
(so the cost sums can be compared with `blockCostM` etc.).
-/

noncomputable def schedS (A : ℝ) (n j : ℕ) : ℕ :=
  min ⌊shellX ((n : ℝ) + 1) j⌋₊ (Mn A n)

noncomputable def schedJ (A : ℝ) (n : ℕ) : ℕ :=
  ⌈Real.logb 2 (Mpar A ((n : ℝ) + 1) / ((n : ℝ) + 1) ^ (9 / 28 : ℝ))⌉₊

noncomputable def schedK (n j : ℕ) : ℕ :=
  ⌊blkLen ((n : ℝ) + 1) (shellX ((n : ℝ) + 1) j)⌋₊

theorem shellX_succ_ge (N : ℝ) (hN : 0 ≤ N) (j : ℕ) : shellX N j ≤ shellX N (j + 1) := by
  unfold shellX
  exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by norm_num) (Nat.le_succ j))
    (Real.rpow_nonneg hN _)

theorem shellX_pos (N : ℝ) (hN : 0 < N) (j : ℕ) : 0 < shellX N j := by
  unfold shellX
  exact mul_pos (Real.rpow_pos_of_pos hN _) (pow_pos (by norm_num) j)

theorem schedS_zero (A : ℝ) (hA : 0 ≤ A) (n : ℕ) (hN : 2 ≤ (n : ℝ) + 1) :
    schedS A n 0 = X0n n := by
  have h0 : shellX ((n : ℝ) + 1) 0 = ((n : ℝ) + 1) ^ (9 / 28 : ℝ) := by
    simp [shellX]
  unfold schedS
  rw [h0]
  exact min_eq_left (X0n_le_Mn A hA n hN)

theorem schedS_mono (A : ℝ) (n : ℕ) : Monotone (schedS A n) := by
  refine monotone_nat_of_le_succ fun j => ?_
  unfold schedS
  have hN : (0 : ℝ) ≤ (n : ℝ) + 1 := by positivity
  exact min_le_min (Nat.floor_le_floor (shellX_succ_ge _ hN j)) le_rfl

theorem Mpar_pos (A : ℝ) (hA : 0 ≤ A) (N : ℝ) (hN : 2 ≤ N) : 0 < Mpar A N := by
  have hN0 : 0 < N := by linarith
  rw [Mpar_eq A N hN0]
  exact mul_pos (Real.rpow_pos_of_pos hN0 _) (by linarith [Ppar_ge_one A N hA hN])

theorem schedS_J (A : ℝ) (hA : 0 ≤ A) (n : ℕ) (hN : 2 ≤ (n : ℝ) + 1) :
    schedS A n (schedJ A n) = Mn A n := by
  have hN0 : 0 < (n : ℝ) + 1 := by linarith
  have hM0 := Mpar_pos A hA ((n : ℝ) + 1) hN
  have hH0 : 0 < ((n : ℝ) + 1) ^ (9 / 28 : ℝ) := Real.rpow_pos_of_pos hN0 _
  have hr : 0 < Mpar A ((n : ℝ) + 1) / ((n : ℝ) + 1) ^ (9 / 28 : ℝ) := div_pos hM0 hH0
  have h1 : Mpar A ((n : ℝ) + 1) / ((n : ℝ) + 1) ^ (9 / 28 : ℝ) ≤ (2 : ℝ) ^ (schedJ A n) := by
    calc Mpar A ((n : ℝ) + 1) / ((n : ℝ) + 1) ^ (9 / 28 : ℝ)
        = (2 : ℝ) ^ (Real.logb 2 (Mpar A ((n : ℝ) + 1) / ((n : ℝ) + 1) ^ (9 / 28 : ℝ))) :=
          (Real.rpow_logb (by norm_num) (by norm_num) hr).symm
      _ ≤ (2 : ℝ) ^ ((schedJ A n : ℕ) : ℝ) :=
          Real.rpow_le_rpow_of_exponent_le (by norm_num) (Nat.le_ceil _)
      _ = (2 : ℝ) ^ (schedJ A n) := Real.rpow_natCast 2 _
  have h2 : Mpar A ((n : ℝ) + 1) ≤ shellX ((n : ℝ) + 1) (schedJ A n) := by
    have := (div_le_iff₀ hH0).mp h1
    unfold shellX
    calc Mpar A ((n : ℝ) + 1) ≤ (2 : ℝ) ^ (schedJ A n) * ((n : ℝ) + 1) ^ (9 / 28 : ℝ) := this
      _ = _ := mul_comm _ _
  unfold schedS
  refine min_eq_right ?_
  unfold Mn
  exact Nat.floor_le_floor h2

/-- Every shell `j < J` is live: `X_j < M`. -/
theorem schedJ_live (A : ℝ) (hA : 0 ≤ A) (n : ℕ) (hN : 2 ≤ (n : ℝ) + 1) (j : ℕ)
    (hj : j < schedJ A n) : shellX ((n : ℝ) + 1) j < Mpar A ((n : ℝ) + 1) := by
  have hN0 : 0 < (n : ℝ) + 1 := by linarith
  have hM0 := Mpar_pos A hA ((n : ℝ) + 1) hN
  have hH0 : 0 < ((n : ℝ) + 1) ^ (9 / 28 : ℝ) := Real.rpow_pos_of_pos hN0 _
  have hr : 0 < Mpar A ((n : ℝ) + 1) / ((n : ℝ) + 1) ^ (9 / 28 : ℝ) := div_pos hM0 hH0
  have hjr : (j : ℝ) < Real.logb 2 (Mpar A ((n : ℝ) + 1) / ((n : ℝ) + 1) ^ (9 / 28 : ℝ)) :=
    Nat.lt_ceil.mp hj
  have h1 : (2 : ℝ) ^ j < Mpar A ((n : ℝ) + 1) / ((n : ℝ) + 1) ^ (9 / 28 : ℝ) := by
    calc (2 : ℝ) ^ j = (2 : ℝ) ^ (j : ℝ) := (Real.rpow_natCast 2 j).symm
      _ < (2 : ℝ) ^ (Real.logb 2 (Mpar A ((n : ℝ) + 1) / ((n : ℝ) + 1) ^ (9 / 28 : ℝ))) :=
          Real.rpow_lt_rpow_of_exponent_lt (by norm_num) hjr
      _ = _ := Real.rpow_logb (by norm_num) (by norm_num) hr
  have := (lt_div_iff₀ hH0).mp h1
  unfold shellX
  calc ((n : ℝ) + 1) ^ (9 / 28 : ℝ) * (2 : ℝ) ^ j
      = (2 : ℝ) ^ j * ((n : ℝ) + 1) ^ (9 / 28 : ℝ) := mul_comm _ _
    _ < _ := this

/-- The shells `j < J` are among the shells of the cost model. -/
theorem range_J_subset_shellSet (A : ℝ) (hA : 0 ≤ A) (n : ℕ) (hN : 2 ≤ (n : ℝ) + 1) :
    range (schedJ A n) ⊆ shellSet A ((n : ℝ) + 1) := by
  intro j hj
  have hj' := Finset.mem_range.mp hj
  have hN0 : 0 < (n : ℝ) + 1 := by linarith
  have hM0 := Mpar_pos A hA ((n : ℝ) + 1) hN
  have hH1 : (1 : ℝ) ≤ ((n : ℝ) + 1) ^ (9 / 28 : ℝ) :=
    Real.one_le_rpow (by linarith) (by norm_num)
  have hH0 : 0 < ((n : ℝ) + 1) ^ (9 / 28 : ℝ) := by linarith
  have hr : 0 < Mpar A ((n : ℝ) + 1) / ((n : ℝ) + 1) ^ (9 / 28 : ℝ) := div_pos hM0 hH0
  have hrM : Mpar A ((n : ℝ) + 1) / ((n : ℝ) + 1) ^ (9 / 28 : ℝ) ≤ Mpar A ((n : ℝ) + 1) :=
    div_le_self hM0.le hH1
  have hlog : Real.logb 2 (Mpar A ((n : ℝ) + 1) / ((n : ℝ) + 1) ^ (9 / 28 : ℝ))
      ≤ Real.logb 2 (Mpar A ((n : ℝ) + 1)) :=
    Real.logb_le_logb_of_le (by norm_num) hr hrM
  have hJle : schedJ A n ≤ ⌈Real.logb 2 (Mpar A ((n : ℝ) + 1))⌉₊ :=
    Nat.ceil_le.mpr (le_trans hlog (Nat.le_ceil _))
  simp only [shellSet, Finset.mem_filter, Finset.mem_range, nShells]
  exact ⟨by omega, (schedJ_live A hA n hN j hj').le⟩

theorem schedK_pos (n j : ℕ) (hN : 2 ≤ (n : ℝ) + 1) : 1 ≤ schedK n j := by
  have hN0 : 0 < (n : ℝ) + 1 := by linarith
  unfold schedK
  exact (Nat.one_le_floor_iff _).mpr
    (blkLen_ge_one _ _ (by linarith) (shellX_pos _ hN0 j) (shellX_ge _ hN0.le j))

/-! ## The concrete block program and its value spec -/

/-- The block stage of `AlgProgram`, with the concrete schedule.  Oracles are parameters:
`bo n j a B` (block oracle), `cb n` (its cost), `tc n j` (table ticks of shell `j`). -/
noncomputable def blockProg (A : ℝ) (f : ℕ → ℕ → ℝ) (bo : ℕ → ℕ → ℕ → ℕ → ℝ)
    (c cb : ℕ → ℕ) (tc : ℕ → ℕ → ℕ) (n : ℕ) : ℝ × ℕ :=
  blockStage (f n) (bo n) (c n) (cb n) (schedK n) (tc n) (schedS A n) (schedJ A n)

theorem blockProg_blkVal (P : AlgProgram) (A : ℝ) (hA : 0 ≤ A) (N0 : ℝ) (hN0 : 2 ≤ N0)
    (bo : ℕ → ℕ → ℕ → ℕ → ℝ) (cb : ℕ → ℕ) (tc : ℕ → ℕ → ℕ)
    (hP : ∀ n, P.blk n = blockProg A P.f bo P.c cb tc n)
    (hbo : ∀ n j a B, bo n j a B = ∑ i ∈ range (schedK n j), P.f n (a * (B + i))) :
    BlkValSpec P A N0 := by
  intro n hn
  have hN : 2 ≤ (n : ℝ) + 1 := hN0.trans hn
  rw [hP n]
  unfold blockProg
  rw [blockStage_val (P.f n) (bo n) (P.c n) (cb n) (schedK n) (tc n) (schedS A n) (Mn A n)
    (schedS_mono A n) (hbo n) (schedJ A n) (schedS_J A hA n hN).le,
    schedS_zero A hA n hN, schedS_J A hA n hN]

end DirichletDivisor
