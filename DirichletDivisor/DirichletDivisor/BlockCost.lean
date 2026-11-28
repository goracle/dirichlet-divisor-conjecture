import DirichletDivisor.BlockSchedule

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor

/-! # DRAFT (not compiled): cost of the concrete block stage, and the assembled theorem

Per live shell `j < J` (`X = X_j`, `K = ⌊blkLen⌋ ≥ 1`, `lo = ⌊X⌋`, `hi ≤ 2X`, `D = hi - lo ≤ 2X`,
`k = ⌊√hi⌋ ≤ (3/2)√X`, `1 + ln k ≤ cLog · ln N`), with `cb + 1 ≤ L^w`, `c + 2 ≤ L^w`,
`tc ≤ L^w · (table summand)`:

  ticks_j + tc_j ≤ 2 cLog · L^{w+1} (X/K) + 3 · L^w (K √X) + L^w · K^6 min(K^4, 1 + A_X).

Summing over `range J ⊆ shellSet` gives
  `blk ticks ≤ 2 cLog · blockCostM (w+1) + 3 · rowCostM w + tableCostM w`.
-/

noncomputable def cLog (A : ℝ) : ℝ := 1 / Real.log 2 + (5 / 14 + 4 * (A + 6))

theorem cLog_nonneg (A : ℝ) (hA : 0 ≤ A) : 0 ≤ cLog A := by
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  unfold cLog
  exact add_nonneg (one_div_nonneg.2 hl2.le) (by linarith)

/-- `ln M ≤ (5/14 + 4(A+6)) ln N` (extracted from the proof of `nShells_le`). -/
theorem log_Mpar_le (A : ℝ) (hA : 0 ≤ A) (N : ℝ) (hN : 2 ≤ N) :
    Real.log (Mpar A N) ≤ (5 / 14 + 4 * (A + 6)) * Real.log N := by
  have hN0 : 0 < N := by linarith
  have hlogN : Real.log 2 ≤ Real.log N := Real.log_le_log (by norm_num) hN
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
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
  rw [hM, Real.log_mul (Real.rpow_pos_of_pos hN0 _).ne' hP0.ne', Real.log_rpow hN0]
  nlinarith

/-! ## Geometry of live shells -/

theorem sched_lo (A : ℝ) (hA : 0 ≤ A) (n : ℕ) (hN : 2 ≤ (n : ℝ) + 1) (j : ℕ)
    (hj : j < schedJ A n) : schedS A n j = ⌊shellX ((n : ℝ) + 1) j⌋₊ := by
  unfold schedS
  apply min_eq_left
  unfold Mn
  exact Nat.floor_le_floor (schedJ_live A hA n hN j hj).le

theorem sched_hi_le (A : ℝ) (n : ℕ) (hN : 2 ≤ (n : ℝ) + 1) (j : ℕ) :
    ((schedS A n (j + 1) : ℕ) : ℝ) ≤ 2 * shellX ((n : ℝ) + 1) j := by
  have hN0 : 0 < (n : ℝ) + 1 := by linarith
  have h1 : schedS A n (j + 1) ≤ ⌊shellX ((n : ℝ) + 1) (j + 1)⌋₊ := min_le_left _ _
  have h2 : ((⌊shellX ((n : ℝ) + 1) (j + 1)⌋₊ : ℕ) : ℝ) ≤ shellX ((n : ℝ) + 1) (j + 1) :=
    Nat.floor_le (shellX_pos _ hN0 _).le
  have h3 : shellX ((n : ℝ) + 1) (j + 1) = 2 * shellX ((n : ℝ) + 1) j := by
    unfold shellX
    ring
  calc ((schedS A n (j + 1) : ℕ) : ℝ) ≤ ((⌊shellX ((n : ℝ) + 1) (j + 1)⌋₊ : ℕ) : ℝ) := by
        exact_mod_cast h1
    _ ≤ shellX ((n : ℝ) + 1) (j + 1) := h2
    _ = 2 * shellX ((n : ℝ) + 1) j := h3

theorem sched_hi_M (A : ℝ) (hA : 0 ≤ A) (n : ℕ) (hN : 2 ≤ (n : ℝ) + 1) (j : ℕ) :
    ((schedS A n (j + 1) : ℕ) : ℝ) ≤ Mpar A ((n : ℝ) + 1) := by
  have h1 : schedS A n (j + 1) ≤ Mn A n := min_le_right _ _
  have h2 : ((Mn A n : ℕ) : ℝ) ≤ Mpar A ((n : ℝ) + 1) := by
    unfold Mn
    exact Nat.floor_le (Mpar_pos A hA _ hN).le
  exact le_trans (by exact_mod_cast h1) h2

/-! ## The pure-real algebra of one shell -/

theorem shell_alg (cb c K D X k lk L Lw Lw1 c1 sX : ℝ)
    (hcb0 : 0 ≤ cb) (hc0 : 0 ≤ c) (hK : 1 ≤ K) (hD0 : 0 ≤ D) (hD : D ≤ 2 * X)
    (hk0 : 0 ≤ k) (hk : k ≤ 3 / 2 * sX) (hsX : 0 ≤ sX)
    (hlk : 1 + lk ≤ c1 * L) (h1lk : 0 ≤ 1 + lk) (hL : 0 ≤ L) (hc1 : 0 ≤ c1)
    (hLw0 : 0 ≤ Lw) (hLw1 : Lw1 = Lw * L)
    (hcb : cb + 1 ≤ Lw) (hc : c + 2 ≤ Lw) :
    ((cb + 1) / K * D) * (1 + lk) + k * ((cb + 1) / K + (K * (c + 1) + 1))
      ≤ 2 * c1 * (Lw1 * (X / K)) + 3 * (Lw * (K * sX)) := by
  have hK0 : 0 < K := by linarith
  have hq : (cb + 1) / K ≤ Lw / K := div_le_div_of_nonneg_right hcb hK0.le
  have hq0 : 0 ≤ (cb + 1) / K := div_nonneg (by linarith) hK0.le
  have hLwK : 0 ≤ Lw / K := div_nonneg hLw0 hK0.le
  have hX2 : 0 ≤ 2 * X := by linarith
  have p1 : ((cb + 1) / K * D) * (1 + lk) ≤ (Lw / K * (2 * X)) * (c1 * L) :=
    mul_le_mul (mul_le_mul hq hD hD0 hLwK) hlk h1lk (mul_nonneg hLwK hX2)
  have e1 : (Lw / K * (2 * X)) * (c1 * L) = 2 * c1 * (Lw1 * (X / K)) := by
    rw [hLw1]
    ring
  have a1 : (cb + 1) / K ≤ cb + 1 := div_le_self (by linarith) hK
  have a2 : K * (c + 2) ≤ K * Lw := mul_le_mul_of_nonneg_left hc hK0.le
  have a3 : 0 ≤ (K - 1) * Lw := mul_nonneg (by linarith) hLw0
  have hV : (cb + 1) / K + (K * (c + 1) + 1) ≤ 2 * K * Lw := by
    nlinarith [a1, a2, a3, hcb]
  have hV0 : 0 ≤ (cb + 1) / K + (K * (c + 1) + 1) := by
    have := mul_nonneg hK0.le (by linarith : 0 ≤ c + 1)
    linarith
  have p2 : k * ((cb + 1) / K + (K * (c + 1) + 1)) ≤ (3 / 2 * sX) * (2 * K * Lw) :=
    mul_le_mul hk hV hV0 (by linarith)
  have e2 : (3 / 2 * sX) * (2 * K * Lw) = 3 * (Lw * (K * sX)) := by ring
  linarith [p1, e1, p2, e2]

/-! ## Per-shell summand and bound -/

/-- Per-shell bound, in the exact shape of the summands of `blockCostM (w+1)`, `rowCostM w`,
`tableCostM w` (with `K = schedK n j`, `N = n + 1`). -/
noncomputable def gblk (w : ℕ) (A : ℝ) (n j : ℕ) : ℝ :=
  2 * cLog A * (Real.log ((n : ℝ) + 1) ^ (w + 1)
      * (shellX ((n : ℝ) + 1) j / (schedK n j : ℝ)))
  + 3 * (Real.log ((n : ℝ) + 1) ^ w
      * ((schedK n j : ℝ) * Real.sqrt (shellX ((n : ℝ) + 1) j)))
  + Real.log ((n : ℝ) + 1) ^ w
      * ((schedK n j : ℝ) ^ 6
          * min ((schedK n j : ℝ) ^ 4) (1 + AX ((n : ℝ) + 1) (shellX ((n : ℝ) + 1) j)))

theorem gblk_nonneg (w : ℕ) (A : ℝ) (hA : 0 ≤ A) (n j : ℕ) (hN : 2 ≤ (n : ℝ) + 1) :
    0 ≤ gblk w A n j := by
  have hN0 : 0 < (n : ℝ) + 1 := by linarith
  have hX0 := shellX_pos ((n : ℝ) + 1) hN0 j
  have hK0 : (0 : ℝ) ≤ (schedK n j : ℝ) := Nat.cast_nonneg _
  have hL : 0 ≤ Real.log ((n : ℝ) + 1) := Real.log_nonneg (by linarith)
  have hc1 := cLog_nonneg A hA
  unfold gblk
  refine add_nonneg (add_nonneg ?_ ?_) ?_
  · exact mul_nonneg (mul_nonneg (by norm_num) hc1)
      (mul_nonneg (pow_nonneg hL _) (div_nonneg hX0.le hK0))
  · exact mul_nonneg (by norm_num)
      (mul_nonneg (pow_nonneg hL _) (mul_nonneg hK0 (Real.sqrt_nonneg _)))
  · refine mul_nonneg (pow_nonneg hL _) (mul_nonneg (pow_nonneg hK0 6) (le_min (pow_nonneg hK0 4) ?_))
    have : 0 ≤ AX ((n : ℝ) + 1) (shellX ((n : ℝ) + 1) j) := by
      unfold AX KX
      exact mul_nonneg (mul_nonneg (Real.sqrt_nonneg _) (pow_nonneg (Nat.cast_nonneg _) 4))
        (Real.rpow_nonneg hX0.le _)
    linarith

theorem blkShell_le (A : ℝ) (hA : 0 ≤ A) (w : ℕ) (f : ℕ → ℝ) (bo : ℕ → ℕ → ℝ)
    (c cb tcj n j : ℕ) (hN : 2 ≤ (n : ℝ) + 1) (hj : j < schedJ A n)
    (hcb : (cb : ℝ) + 1 ≤ Real.log ((n : ℝ) + 1) ^ w)
    (hc : (c : ℝ) + 2 ≤ Real.log ((n : ℝ) + 1) ^ w)
    (htc : (tcj : ℝ) ≤ Real.log ((n : ℝ) + 1) ^ w
      * ((schedK n j : ℝ) ^ 6
          * min ((schedK n j : ℝ) ^ 4) (1 + AX ((n : ℝ) + 1) (shellX ((n : ℝ) + 1) j)))) :
    (((shellStage f bo c cb (schedK n j) (schedS A n j) (schedS A n (j + 1))).2 + tcj : ℕ) : ℝ)
      ≤ gblk w A n j := by
  have hN0 : 0 < (n : ℝ) + 1 := by linarith
  have hlo := schedS_mono A n (Nat.le_succ j)
  have hK := schedK_pos n j hN
  have h := shellStage_ticks_le f bo c cb (schedK n j) (schedS A n j) (schedS A n (j + 1))
    hK hlo
  have hhi := sched_hi_le A n hN j
  have hhiM := sched_hi_M A hA n hN j
  have hlo_eq := sched_lo A hA n hN j hj
  have hX1 : 1 ≤ shellX ((n : ℝ) + 1) j := by
    have h1 := shellX_ge ((n : ℝ) + 1) hN0.le j
    have h2 : (1 : ℝ) ≤ ((n : ℝ) + 1) ^ (9 / 28 : ℝ) :=
      Real.one_le_rpow (by linarith) (by norm_num)
    linarith
  have hk1 : 1 ≤ Nat.sqrt (schedS A n (j + 1)) := by
    have h1 : 0 < ⌊shellX ((n : ℝ) + 1) j⌋₊ := (Nat.one_le_floor_iff _).mpr hX1
    have h2 : ⌊shellX ((n : ℝ) + 1) j⌋₊ ≤ schedS A n (j + 1) := by
      have h := hlo
      rw [hlo_eq] at h
      exact h
    exact Nat.sqrt_pos.mpr (lt_of_lt_of_le h1 h2)
  have hD : (((schedS A n (j + 1) - schedS A n j : ℕ)) : ℝ) ≤ 2 * shellX ((n : ℝ) + 1) j :=
    le_trans (by exact_mod_cast Nat.sub_le (schedS A n (j + 1)) (schedS A n j)) hhi
  have hD0 : (0 : ℝ) ≤ (((schedS A n (j + 1) - schedS A n j : ℕ)) : ℝ) := Nat.cast_nonneg _
  have hsqrt2 : Real.sqrt 2 ≤ 3 / 2 := Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
  have hksq : ((Nat.sqrt (schedS A n (j + 1)) : ℕ) : ℝ)
      ≤ 3 / 2 * Real.sqrt (shellX ((n : ℝ) + 1) j) := by
    calc ((Nat.sqrt (schedS A n (j + 1)) : ℕ) : ℝ)
        ≤ Real.sqrt ((schedS A n (j + 1) : ℕ) : ℝ) := Real.nat_sqrt_le_real_sqrt
      _ ≤ Real.sqrt (2 * shellX ((n : ℝ) + 1) j) := Real.sqrt_le_sqrt hhi
      _ = Real.sqrt 2 * Real.sqrt (shellX ((n : ℝ) + 1) j) := Real.sqrt_mul (by norm_num) _
      _ ≤ 3 / 2 * Real.sqrt (shellX ((n : ℝ) + 1) j) :=
          mul_le_mul_of_nonneg_right hsqrt2 (Real.sqrt_nonneg _)
  have hkpos : (0 : ℝ) < ((Nat.sqrt (schedS A n (j + 1)) : ℕ) : ℝ) := Nat.cast_pos.mpr hk1
  have hkM : ((Nat.sqrt (schedS A n (j + 1)) : ℕ) : ℝ) ≤ Mpar A ((n : ℝ) + 1) :=
    le_trans (by exact_mod_cast Nat.sqrt_le_self _) hhiM
  have hlogk : Real.log ((Nat.sqrt (schedS A n (j + 1)) : ℕ) : ℝ)
      ≤ Real.log (Mpar A ((n : ℝ) + 1)) := Real.log_le_log hkpos hkM
  have hLM := log_Mpar_le A hA ((n : ℝ) + 1) hN
  have hlogN : Real.log 2 ≤ Real.log ((n : ℝ) + 1) := Real.log_le_log (by norm_num) hN
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have h1L : 1 ≤ Real.log ((n : ℝ) + 1) / Real.log 2 := (one_le_div hl2).2 hlogN
  have hlk : 1 + Real.log ((Nat.sqrt (schedS A n (j + 1)) : ℕ) : ℝ)
      ≤ cLog A * Real.log ((n : ℝ) + 1) := by
    have e : cLog A * Real.log ((n : ℝ) + 1)
        = Real.log ((n : ℝ) + 1) / Real.log 2
          + (5 / 14 + 4 * (A + 6)) * Real.log ((n : ℝ) + 1) := by
      unfold cLog
      ring
    rw [e]
    linarith
  have h1lk : 0 ≤ 1 + Real.log ((Nat.sqrt (schedS A n (j + 1)) : ℕ) : ℝ) := by
    have := Real.log_nonneg (Nat.one_le_cast.mpr hk1 :
      (1 : ℝ) ≤ ((Nat.sqrt (schedS A n (j + 1)) : ℕ) : ℝ))
    linarith
  have hL : 0 ≤ Real.log ((n : ℝ) + 1) := Real.log_nonneg (by linarith)
  have alg := shell_alg (cb : ℝ) (c : ℝ) (schedK n j : ℝ)
    (((schedS A n (j + 1) - schedS A n j : ℕ)) : ℝ) (shellX ((n : ℝ) + 1) j)
    ((Nat.sqrt (schedS A n (j + 1)) : ℕ) : ℝ)
    (Real.log ((Nat.sqrt (schedS A n (j + 1)) : ℕ) : ℝ))
    (Real.log ((n : ℝ) + 1)) (Real.log ((n : ℝ) + 1) ^ w)
    (Real.log ((n : ℝ) + 1) ^ (w + 1)) (cLog A) (Real.sqrt (shellX ((n : ℝ) + 1) j))
    (Nat.cast_nonneg _) (Nat.cast_nonneg _) (by exact_mod_cast hK) hD0 hD
    (Nat.cast_nonneg _) hksq (Real.sqrt_nonneg _) hlk h1lk hL (cLog_nonneg A hA)
    (pow_nonneg hL _) (pow_succ _ _) hcb (by linarith)
  push_cast
  unfold gblk
  linarith [h, alg, htc]

/-! ## Summing over shells -/

theorem blockProg_ticks_le (A : ℝ) (hA : 0 ≤ A) (w : ℕ) (f : ℕ → ℕ → ℝ)
    (bo : ℕ → ℕ → ℕ → ℕ → ℝ) (c cb : ℕ → ℕ) (tc : ℕ → ℕ → ℕ) (n : ℕ)
    (hN : 2 ≤ (n : ℝ) + 1)
    (hcb : (cb n : ℝ) + 1 ≤ Real.log ((n : ℝ) + 1) ^ w)
    (hc : (c n : ℝ) + 2 ≤ Real.log ((n : ℝ) + 1) ^ w)
    (htc : ∀ j, j < schedJ A n → (tc n j : ℝ) ≤ Real.log ((n : ℝ) + 1) ^ w
      * ((schedK n j : ℝ) ^ 6
          * min ((schedK n j : ℝ) ^ 4) (1 + AX ((n : ℝ) + 1) (shellX ((n : ℝ) + 1) j)))) :
    (((blockProg A f bo c cb tc n).2 : ℕ) : ℝ)
      ≤ 2 * cLog A * blockCostM (w + 1) A ((n : ℝ) + 1)
        + 3 * rowCostM w A ((n : ℝ) + 1) + tableCostM w A ((n : ℝ) + 1) := by
  have hsum : ∑ j ∈ shellSet A ((n : ℝ) + 1), gblk w A n j
      = 2 * cLog A * blockCostM (w + 1) A ((n : ℝ) + 1)
        + 3 * rowCostM w A ((n : ℝ) + 1) + tableCostM w A ((n : ℝ) + 1) := by
    simp only [gblk, schedK, blockCostM, rowCostM, tableCostM, Finset.sum_add_distrib,
      ← Finset.mul_sum]
    try ring
  unfold blockProg
  rw [blockStage_cost, Nat.cast_sum]
  calc ∑ j ∈ range (schedJ A n),
        ((((shellStage (f n) (bo n j) (c n) (cb n) (schedK n j) (schedS A n j)
          (schedS A n (j + 1))).2 + tc n j : ℕ)) : ℝ)
      ≤ ∑ j ∈ range (schedJ A n), gblk w A n j := by
        refine Finset.sum_le_sum fun j hj => ?_
        exact blkShell_le A hA w (f n) (bo n j) (c n) (cb n) (tc n j) n j hN
          (Finset.mem_range.mp hj) hcb hc (htc j (Finset.mem_range.mp hj))
    _ ≤ ∑ j ∈ shellSet A ((n : ℝ) + 1), gblk w A n j :=
        Finset.sum_le_sum_of_subset_of_nonneg (range_J_subset_shellSet A hA n hN)
          (fun j _ _ => gblk_nonneg w A hA n j hN)
    _ = _ := hsum

/-! ## Generalised tick bound for the whole run -/

theorem AlgProgram.ticks_le' (P : AlgProgram) (w : ℕ) (A : ℝ) (hA : 0 ≤ A) (N0 : ℝ)
    (hN0 : 2 ≤ N0) (factorCost : ℝ → ℝ) (Bf : ℝ → ℝ)
    (hc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → ((P.c n : ℕ) : ℝ) + 2 ≤ Real.log ((n : ℝ) + 1) ^ w)
    (hblkc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → (((P.blk n).2 : ℕ) : ℝ) ≤ Bf ((n : ℝ) + 1))
    (hlocc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → (((P.loc n).2 : ℕ) : ℝ)
      ≤ localCostM factorCost ((n : ℝ) + 1))
    (n : ℕ) (hn : N0 ≤ (n : ℝ) + 1) :
    ((P.ticks A n : ℕ) : ℝ)
      ≤ Bf ((n : ℝ) + 1) + diagCostM w A ((n : ℝ) + 1) + smallCostM w ((n : ℝ) + 1)
        + localCostM factorCost ((n : ℝ) + 1) := by
  have hN2 : 2 ≤ (n : ℝ) + 1 := hN0.trans hn
  have hc2 := hc n hn
  have hs := smallStage_le_smallCostM w ((n : ℝ) + 1) hN2 (P.f n) (P.c n) hc2
  have hd := diagStage_le_diagCostM w A ((n : ℝ) + 1) hA hN2 (P.f n) (P.c n) (by linarith)
  have hb := hblkc n hn
  have hl := hlocc n hn
  simp only [AlgProgram.ticks, Nat.cast_add]
  unfold X0n Mn
  linarith

/-! ## The assembled statement for the concrete block stage -/

theorem runAlg_correct_and_fast_concrete (P : AlgProgram) (w : ℕ) (A : ℝ) (hA : 0 ≤ A)
    (N0 : ℝ) (hN0 : 2 ≤ N0) (L : LedgerClaims) (hL : L.Ahat = P.Ahat A)
    (factorCost : ℝ → ℝ)
    (hfactor : ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → factorCost N ≤ C * N ^ ε)
    (bo : ℕ → ℕ → ℕ → ℕ → ℝ) (cb : ℕ → ℕ) (tc : ℕ → ℕ → ℕ)
    (hP : ∀ n, P.blk n = blockProg A P.f bo P.c cb tc n)
    (hbo : ∀ n j a B, bo n j a B = ∑ i ∈ range (schedK n j), P.f n (a * (B + i)))
    (hcb : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → (cb n : ℝ) + 1 ≤ Real.log ((n : ℝ) + 1) ^ w)
    (hc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → ((P.c n : ℕ) : ℝ) + 2 ≤ Real.log ((n : ℝ) + 1) ^ w)
    (htc : ∀ n j : ℕ, N0 ≤ (n : ℝ) + 1 → j < schedJ A n → (tc n j : ℝ)
      ≤ Real.log ((n : ℝ) + 1) ^ w
        * ((schedK n j : ℝ) ^ 6
            * min ((schedK n j : ℝ) ^ 4) (1 + AX ((n : ℝ) + 1) (shellX ((n : ℝ) + 1) j))))
    (hlocc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → (((P.loc n).2 : ℕ) : ℝ)
      ≤ localCostM factorCost ((n : ℝ) + 1)) :
    (∀ n : ℕ, (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1 → (hoyingSum n : ℤ) = round (P.Ahat A n)) ∧
    BlkValSpec P A N0 ∧
    (∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
      ((P.ticks A n : ℕ) : ℝ) ≤ C * ((n : ℝ) + 1) ^ (9 / 28 + ε)) := by
  have hc1 := cLog_nonneg A hA
  refine ⟨?_, blockProg_blkVal P A hA N0 hN0 bo cb tc hP hbo, fun ε hε => ?_⟩
  · obtain ⟨hcorr, _⟩ := instance_correct_and_fast w A hA L factorCost hfactor
    intro n hN
    rw [← hL]
    exact hcorr n hN
  · obtain ⟨C1, h1, e1⟩ := (blockCostM_costBound (w + 1) A hA).eps (b := 9 / 28) (le_refl _) ε hε
    obtain ⟨C2, h2, e2⟩ := (tableCostM_costBound w A hA).eps (b := 9 / 28) (le_refl _) ε hε
    obtain ⟨C3, h3, e3⟩ := (rowCostM_costBound w A hA).eps (b := 9 / 28) (by norm_num) ε hε
    obtain ⟨C4, h4, e4⟩ := (diagCostM_costBound w A hA).eps (b := 9 / 28) (by norm_num) ε hε
    obtain ⟨C5, h5, e5⟩ := (smallCostM_costBound w).eps (b := 9 / 28) (le_refl _) ε hε
    obtain ⟨C6, h6, e6⟩ := hfactor ε hε
    refine ⟨2 * cLog A * C1 + C2 + 3 * C3 + C4 + C5 + C6, by positivity, fun n hn => ?_⟩
    have hN2 : 2 ≤ (n : ℝ) + 1 := hN0.trans hn
    have hNpos : 0 < (n : ℝ) + 1 := by linarith
    have t := P.ticks_le' w A hA N0 hN0 factorCost
      (fun N => 2 * cLog A * blockCostM (w + 1) A N + 3 * rowCostM w A N + tableCostM w A N)
      hc
      (fun m hm => by
        rw [hP m]
        exact blockProg_ticks_le A hA w P.f bo P.c cb tc m (hN0.trans hm) (hcb m hm) (hc m hm)
          (fun j hj => htc m j hm hj))
      hlocc n hn
    beta_reduce at t
    have hloc : localCostM factorCost ((n : ℝ) + 1) ≤ C6 * ((n : ℝ) + 1) ^ (9 / 28 + ε) := by
      calc localCostM factorCost ((n : ℝ) + 1)
          = ((n : ℝ) + 1) ^ (9 / 28 : ℝ) * factorCost ((n : ℝ) + 1) := rfl
        _ ≤ ((n : ℝ) + 1) ^ (9 / 28 : ℝ) * (C6 * ((n : ℝ) + 1) ^ ε) :=
            mul_le_mul_of_nonneg_left (e6 _ hN2) (by positivity)
        _ = C6 * ((n : ℝ) + 1) ^ (9 / 28 + ε) := by
            rw [Real.rpow_add hNpos]
            ring
    have k1 : 2 * cLog A * blockCostM (w + 1) A ((n : ℝ) + 1)
        ≤ 2 * cLog A * (C1 * ((n : ℝ) + 1) ^ (9 / 28 + ε)) :=
      mul_le_mul_of_nonneg_left (e1 _ hN2) (by positivity)
    have k3 := e3 _ hN2
    have k2 := e2 _ hN2
    have k4 := e4 _ hN2
    have k5 := e5 _ hN2
    have hsplit : (2 * cLog A * C1 + C2 + 3 * C3 + C4 + C5 + C6)
          * ((n : ℝ) + 1) ^ (9 / 28 + ε)
        = 2 * cLog A * (C1 * ((n : ℝ) + 1) ^ (9 / 28 + ε))
          + C2 * ((n : ℝ) + 1) ^ (9 / 28 + ε) + 3 * (C3 * ((n : ℝ) + 1) ^ (9 / 28 + ε))
          + C4 * ((n : ℝ) + 1) ^ (9 / 28 + ε) + C5 * ((n : ℝ) + 1) ^ (9 / 28 + ε)
          + C6 * ((n : ℝ) + 1) ^ (9 / 28 + ε) := by ring
    rw [hsplit]
    linarith

end DirichletDivisor
