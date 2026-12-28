import DirichletDivisor.Paired.CellwiseCutoff
import DirichletDivisor.Paired.WeightedRunCut
import DirichletDivisor.HigherSplineTransition

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen
namespace FinalAssembly

open Finset

/-! ### The exact Riesz sum as a cumulative hyperbola sum -/

theorem cumSum_nested (W : ℤ → ℤ) (n : ℕ) :
    Paired.cumSum (fun k : ℕ => W (k : ℤ)) n =
      ∑ x ∈ Icc 1 n, ∑ y ∈ Icc 1 (n / x), W ((x : ℤ) * (y : ℤ)) := by
  classical
  unfold Paired.cumSum Paired.cumSet
  rw [Finset.sum_filter, Finset.sum_product]
  refine Finset.sum_congr rfl fun x hx => ?_
  have hx1 : 1 ≤ x := (Finset.mem_Icc.mp hx).1
  rw [← Finset.sum_filter]
  refine Finset.sum_congr ?_ (fun y _ => by push_cast; rfl)
  ext y
  simp only [Finset.mem_filter, Finset.mem_Icc]
  constructor
  · rintro ⟨⟨h1, _⟩, h3⟩
    exact ⟨h1, (Nat.le_div_iff_mul_le (by omega)).2 (by linarith [mul_comm x y])⟩
  · rintro ⟨h1, h2⟩
    have h3 : y * x ≤ n := (Nat.le_div_iff_mul_le (by omega)).1 h2
    refine ⟨⟨h1, ?_⟩, by linarith [mul_comm x y]⟩
    nlinarith

/-- The Riesz mean `R(T)` is the cumulative hyperbola sum of the weight `W(z) = T - z`. -/
theorem R_eq_cumSum (T : ℕ) :
    R (T : ℝ) = ((Paired.cumSum (fun k : ℕ => ((T : ℤ) - (k : ℤ))) T : ℤ) : ℝ) := by
  rw [← riesz1Q_cast_eq_R]
  have h := cumSum_nested (fun z => (T : ℤ) - z) T
  rw [h]
  have h2 := sum_pairs_eq_sum_d_rat T (fun m => (T : ℚ) - (m : ℚ))
  unfold riesz1Q
  rw [← h2]
  push_cast
  rfl

/-! ### The single parameter set

`b = N^{1/30}`; `P = ⌊b⁸⌋ ≈ N^{4/15}` (forest cutoff), `X₀ = ⌊b⁹⌋ ≈ N^{3/10}` (small columns),
`Y = ⌊√(N/(P+1))⌋ ≈ N^{11/30}` (column cutoff), `H = N^{1/15}`.

`P` is chosen first and `Y` is derived from it, so the forest cutoff satisfies `P ≤ N^{4/15}` exactly
(needed by `lowSide_charge_at_balance`) and the column cutoff satisfies `Y^30 ≤ N^11` exactly (needed
by the high-band certificate).  Defining `P := N / Y²` from a floor `Y ≈ N^{11/30}` instead would
make `P` slightly exceed `N^{4/15}`. -/

/-- `N^{1/30}`. -/
noncomputable def paramB (N : ℕ) : ℝ := (N : ℝ) ^ (1 / 30 : ℝ)

/-- Forest cutoff `P = ⌊N^{4/15}⌋`. -/
noncomputable def paramP (N : ℕ) : ℕ := ⌊paramB N ^ 8⌋₊

/-- Small-column cutoff `X₀ = ⌊N^{3/10}⌋`. -/
noncomputable def paramX0 (N : ℕ) : ℕ := ⌊paramB N ^ 9⌋₊

/-- Column cutoff `Y = ⌊√(N/(P+1))⌋ ≈ N^{11/30}`: the column at which the top loop of
`Paired.cumSum_cutoff_split` stops after `K = P` roots (see `topLoop_column_eq_Y`). -/
noncomputable def paramY (N : ℕ) : ℕ := Nat.sqrt (N / (paramP N + 1))

/-- Harmonic cutoff `H = N^{1/15}`. -/
noncomputable def paramH (N : ℕ) : ℝ := (N : ℝ) ^ (1 / 15 : ℝ)

theorem paramB_pos {N : ℕ} (hN : 0 < N) : 0 < paramB N :=
  Real.rpow_pos_of_pos (by exact_mod_cast hN) _

theorem paramB_pow30 (N : ℕ) : paramB N ^ 30 = (N : ℝ) := by
  unfold paramB
  rw [← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]
  norm_num

theorem two_le_paramB {N : ℕ} (hN : 2 ^ 36 ≤ N) : (2 : ℝ) ≤ paramB N := by
  have hb0 : 0 < paramB N := paramB_pos (by omega)
  by_contra hlt
  have hlt := not_le.mp hlt
  have h30 : paramB N ^ 30 < 2 ^ 30 := pow_lt_pow_left₀ hlt hb0.le (by norm_num)
  rw [paramB_pow30] at h30
  have : ((2 ^ 36 : ℕ) : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  push_cast at this
  nlinarith [h30, this]

theorem paramH_eq (N : ℕ) : paramH N = paramB N ^ 2 := by
  unfold paramH paramB
  rw [← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]
  norm_num

theorem paramP_le (N : ℕ) (hN : 0 < N) : (paramP N : ℝ) ≤ paramB N ^ 8 :=
  Nat.floor_le (pow_nonneg (paramB_pos hN).le _)

theorem lt_paramP_succ (N : ℕ) : paramB N ^ 8 < (paramP N : ℝ) + 1 :=
  Nat.lt_floor_add_one _

/-- `P ≤ N^{4/15}`, the hypothesis of `lowSide_charge_at_balance`. -/
theorem paramP_le_rpow {N : ℕ} (hN : 0 < N) : (paramP N : ℝ) ≤ (N : ℝ) ^ (4 / 15 : ℝ) := by
  refine (paramP_le N hN).trans (le_of_eq ?_)
  unfold paramB
  rw [← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]
  norm_num

theorem paramP_succ_le {N : ℕ} (hN : 2 ^ 36 ≤ N) : paramP N + 1 ≤ N := by
  have hb2 := two_le_paramB hN
  have hb0 : 0 < paramB N := by linarith
  have h1 := paramP_le N (by omega)
  have h8 : paramB N ^ 8 + 1 ≤ paramB N ^ 30 := by
    have : paramB N ^ 8 * 2 ≤ paramB N ^ 8 * paramB N ^ 22 := by
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      calc (2:ℝ) ≤ 2 ^ 22 := by norm_num
        _ ≤ paramB N ^ 22 := pow_le_pow_left₀ (by norm_num) hb2 _
    nlinarith [pow_pos hb0 8, pow_pos hb0 22, show paramB N ^ 8 * paramB N ^ 22 = paramB N ^ 30 by ring,
      one_le_pow₀ (show (1:ℝ) ≤ paramB N by linarith) (n := 8)]
  rw [paramB_pow30] at h8
  have : ((paramP N + 1 : ℕ) : ℝ) ≤ (N : ℝ) := by push_cast; linarith
  exact_mod_cast this

theorem paramY_sq_mul_le (N : ℕ) : paramY N ^ 2 * (paramP N + 1) ≤ N := by
  have h1 : paramY N * paramY N ≤ N / (paramP N + 1) := Nat.sqrt_le _
  have h2 := (Nat.le_div_iff_mul_le (Nat.succ_pos (paramP N))).1 h1
  nlinarith [h2]

/-- `Y^30 ≤ N^11`: the hypothesis of the high-band certificate. -/
theorem paramY_pow30_le {N : ℕ} (hN : 2 ^ 36 ≤ N) : paramY N ^ 30 ≤ N ^ 11 := by
  have hb2 := two_le_paramB hN
  have hb0 : 0 < paramB N := by linarith
  have hNpos : (0 : ℝ) < N := by exact_mod_cast (show 0 < N by omega)
  have h1 : ((paramY N : ℝ)) ^ 2 * ((paramP N : ℝ) + 1) ≤ N := by exact_mod_cast paramY_sq_mul_le N
  have h2 : paramB N ^ 8 < (paramP N : ℝ) + 1 := lt_paramP_succ N
  have hY0 : (0 : ℝ) ≤ (paramY N : ℝ) := Nat.cast_nonneg _
  -- (Y² (P+1))^15 ≤ N^15 and (P+1)^15 > b^120 = N^4
  have h3 : ((paramY N : ℝ) ^ 2 * ((paramP N : ℝ) + 1)) ^ 15 ≤ (N : ℝ) ^ 15 :=
    pow_le_pow_left₀ (by positivity) h1 _
  have h4 : (paramB N ^ 8) ^ 15 ≤ ((paramP N : ℝ) + 1) ^ 15 :=
    pow_le_pow_left₀ (by positivity) h2.le _
  have h5 : (paramB N ^ 8) ^ 15 = (N : ℝ) ^ 4 := by
    rw [← pow_mul, show 8 * 15 = 30 * 4 by norm_num, pow_mul, paramB_pow30]
  have h6 : (paramY N : ℝ) ^ 30 * (N : ℝ) ^ 4 ≤ (N : ℝ) ^ 15 := by
    calc (paramY N : ℝ) ^ 30 * (N : ℝ) ^ 4
        ≤ (paramY N : ℝ) ^ 30 * ((paramP N : ℝ) + 1) ^ 15 := by
          apply mul_le_mul_of_nonneg_left (h5 ▸ h4) (by positivity)
      _ = ((paramY N : ℝ) ^ 2 * ((paramP N : ℝ) + 1)) ^ 15 := by ring
      _ ≤ (N : ℝ) ^ 15 := h3
  have h7 : (paramY N : ℝ) ^ 30 ≤ (N : ℝ) ^ 11 := by
    have h4pos : (0 : ℝ) < (N : ℝ) ^ 4 := by positivity
    refine le_of_mul_le_mul_right ?_ h4pos
    calc (paramY N : ℝ) ^ 30 * (N : ℝ) ^ 4 ≤ (N : ℝ) ^ 15 := h6
      _ = (N : ℝ) ^ 11 * (N : ℝ) ^ 4 := by ring
  exact_mod_cast h7

/-- `X₀ ≤ Y`, and `1 ≤ X₀`: the seam `1 ≤ A ≤ Y` of the high-band certificate with `A = X₀`. -/
theorem paramX0_le_paramY {N : ℕ} (hN : 2 ^ 36 ≤ N) : paramX0 N ≤ paramY N := by
  have hb2 := two_le_paramB hN
  have hb0 : 0 < paramB N := by linarith
  have h9 : (paramX0 N : ℝ) ≤ paramB N ^ 9 := Nat.floor_le (pow_nonneg hb0.le _)
  have h8 := lt_paramP_succ N
  have hX0 : (0 : ℝ) ≤ paramX0 N := Nat.cast_nonneg _
  have hmain : paramX0 N ^ 2 * (paramP N + 1) ≤ N := by
    have : ((paramX0 N : ℝ)) ^ 2 * ((paramP N : ℝ) + 1) ≤ (N : ℝ) := by
      have hP1 : (paramP N : ℝ) + 1 ≤ paramB N ^ 8 + 1 := by
        have := paramP_le N (by omega); linarith
      calc (paramX0 N : ℝ) ^ 2 * ((paramP N : ℝ) + 1)
          ≤ (paramB N ^ 9) ^ 2 * (paramB N ^ 8 + 1) := by
            apply mul_le_mul (pow_le_pow_left₀ hX0 h9 2) hP1 (by positivity) (by positivity)
        _ ≤ (paramB N ^ 9) ^ 2 * paramB N ^ 12 := by
            apply mul_le_mul_of_nonneg_left _ (by positivity)
            have h12 : paramB N ^ 8 * 2 ≤ paramB N ^ 8 * paramB N ^ 4 := by
              apply mul_le_mul_of_nonneg_left _ (by positivity)
              calc (2:ℝ) ≤ 2 ^ 4 := by norm_num
                _ ≤ paramB N ^ 4 := pow_le_pow_left₀ (by norm_num) hb2 _
            nlinarith [one_le_pow₀ (show (1:ℝ) ≤ paramB N by linarith) (n := 8),
              show paramB N ^ 8 * paramB N ^ 4 = paramB N ^ 12 by ring]
        _ = paramB N ^ 30 := by ring
        _ = N := paramB_pow30 N
    exact_mod_cast this
  have : paramX0 N * paramX0 N ≤ N / (paramP N + 1) :=
    (Nat.le_div_iff_mul_le (Nat.succ_pos _)).2 (by nlinarith [hmain])
  exact Nat.le_sqrt.2 this

theorem one_le_paramX0 {N : ℕ} (hN : 2 ^ 36 ≤ N) : 1 ≤ paramX0 N := by
  have hb2 := two_le_paramB hN
  unfold paramX0
  apply Nat.le_floor
  push_cast
  exact one_le_pow₀ (by linarith)

theorem one_le_paramY {N : ℕ} (hN : 2 ^ 36 ≤ N) : 1 ≤ paramY N :=
  (one_le_paramX0 hN).trans (paramX0_le_paramY hN)

theorem paramY_le {N : ℕ} (hN : 2 ^ 36 ≤ N) : paramY N ≤ N := by
  have h := paramY_sq_mul_le N
  have h1 := one_le_paramY hN
  nlinarith [Nat.succ_pos (paramP N)]

/-- The harmonic cutoff dominates `N^{1/15}`, as required by the high-band certificate. -/
theorem paramH_ge (N : ℕ) : (N : ℝ) ^ (1 / 15 : ℝ) ≤ paramH N := le_rfl

end FinalAssembly
end ThreeTen
end DirichletDivisor
