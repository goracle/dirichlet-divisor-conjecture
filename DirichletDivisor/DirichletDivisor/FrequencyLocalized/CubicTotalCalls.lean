module 
public import DirichletDivisor.FrequencyLocalized.CubicDyadic
public import DirichletDivisor.FrequencyLocalized.BandCostRate

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem cubicCutoff_ge_rpow (N : ℕ) : (N : ℝ) ^ (1 / 15 : ℝ) ≤ (cubicCutoff N : ℝ) := by
  unfold cubicCutoff
  push_cast
  exact (Nat.lt_floor_add_one _).le

/-- `⌊log₂ Y⌋ ≤ 2 ln N` when `Y ≤ N` (and `N ≥ 1`). -/
theorem natLog_two_le (N Y : ℕ) (hN : 1 ≤ N) (hY : Y ≤ N) :
    (Nat.log 2 Y : ℝ) ≤ 2 * Real.log (N : ℝ) := by
  have hlogN : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg (by exact_mod_cast hN)
  rcases Nat.eq_zero_or_pos Y with h0 | hpos
  · subst h0
    simp
    positivity
  · have h1 : (Nat.log 2 Y : ℝ) ≤ Real.logb 2 (Y : ℝ) := Real.natLog_le_logb Y 2
    have h2 : Real.log (Y : ℝ) ≤ Real.log (N : ℝ) :=
      Real.log_le_log (by exact_mod_cast hpos) (by exact_mod_cast hY)
    have h3 : (1 : ℝ) / 2 ≤ Real.log 2 := by
      have := Real.log_two_gt_d9
      linarith
    have hl2 : 0 < Real.log 2 := by linarith
    have h4 : Real.logb 2 (Y : ℝ) ≤ 2 * Real.log (N : ℝ) := by
      rw [Real.logb, div_le_iff₀ hl2]
      nlinarith
    linarith

/-- **Total call count of the cubic algorithm.**  Block queries, direct columns, near-column
windows over the `⌊log₂ Y⌋+1` dyadic bands, and the low-side forest charge `F` together are at most
`C N^{3/10} (ln N + 1)²` with `C = 29 + 4A²/dilC²`.  (`F` is bounded by hypothesis; that bound is
`lowSide_charge_at_balance`.) -/
theorem cubic_total_calls_le (N Y : ℕ) (hN : 2 ^ 36 ≤ N) (hY : Y ^ 30 ≤ N ^ 11)
    (A : ℝ) (hA : 0 ≤ A) (F : ℝ)
    (hF : F ≤ 4 * (N : ℝ) ^ (3 / 10 : ℝ) * (1 + Real.log (N : ℝ) / 2)) :
    (cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)
      + (cubicShellStart N : ℝ)
      + ∑ j ∈ Finset.range (Nat.log 2 Y + 1),
          ((window (N : ℝ) ((Y : ℝ) * nearThreshold ((cubicCutoff N : ℝ) * 2 ^ j) (N : ℝ) A)).card
            : ℝ)
      + F
    ≤ (29 + 4 * A ^ 2 / dilC ^ 2) * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ) + 1) ^ 2 := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  have hNr : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN1
  have hL : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg hNr
  set L := Real.log (N : ℝ) with hLdef
  set P := (N : ℝ) ^ (3 / 10 : ℝ) with hP
  have hP1 : 1 ≤ P := one_le_rpow_three_tenths N hN1
  have hYr : (Y : ℝ) ≤ (N : ℝ) ^ (11 / 30 : ℝ) := cubic_nat_le_rpow_of_pow30 N Y hY
  have hYN : Y ≤ N := by
    have h1 : (N : ℝ) ^ (11 / 30 : ℝ) ≤ (N : ℝ) ^ (1 : ℝ) :=
      Real.rpow_le_rpow_of_exponent_le hNr (by norm_num)
    rw [Real.rpow_one] at h1
    exact_mod_cast hYr.trans h1
  have hlog := natLog_two_le N Y hN1 hYN
  have hq := cubicDyadicBlocks_queryCount_le N Y hN
  have hstart := cubicShellStart_le_rpow N hN1
  have hwin := band_windows_total_le_rate (N : ℝ) (Y : ℝ) (cubicCutoff N : ℝ) A hNr
    (Nat.cast_nonneg Y) hYr (cubicCutoff_ge_rpow N) hA (Nat.log 2 Y + 1)
  have hd := dilC_pos
  set q := 4 * (A * L / dilC) ^ 2 with hqdef
  have hqexp : 4 * (A * L / dilC) ^ 2 = (4 * A ^ 2 / dilC ^ 2) * L ^ 2 := by
    field_simp
  have hq0 : 0 ≤ 4 * A ^ 2 / dilC ^ 2 := by positivity
  have hJ : ((Nat.log 2 Y + 1 : ℕ) : ℝ) ≤ 2 * L + 1 := by
    push_cast
    linarith
  -- assemble
  have h1 : (cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)
      ≤ 6 * P * (2 * L + 1) := by
    refine hq.trans ?_
    have : 0 ≤ 6 * P := by positivity
    nlinarith
  have h2 : ∑ j ∈ Finset.range (Nat.log 2 Y + 1),
      ((window (N : ℝ) ((Y : ℝ) * nearThreshold ((cubicCutoff N : ℝ) * 2 ^ j) (N : ℝ) A)).card
        : ℝ) ≤ (4 * A ^ 2 / dilC ^ 2) * L ^ 2 * P + (2 * L + 1) := by
    have hqc : q = (4 * A ^ 2 / dilC ^ 2) * L ^ 2 := by rw [hqdef]; exact hqexp
    have := hwin
    rw [hqc, ← hP] at this
    linarith
  have hC : 0 ≤ 4 * A ^ 2 / dilC ^ 2 := hq0
  set c := 4 * A ^ 2 / dilC ^ 2 with hc
  have hsum : (cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)
      + (cubicShellStart N : ℝ) + ∑ j ∈ Finset.range (Nat.log 2 Y + 1),
        ((window (N : ℝ) ((Y : ℝ) * nearThreshold ((cubicCutoff N : ℝ) * 2 ^ j) (N : ℝ) A)).card
          : ℝ) + F
      ≤ 6 * P * (2 * L + 1) + 2 * P + (c * L ^ 2 * P + (2 * L + 1))
          + 4 * P * (1 + L / 2) := by
    linarith
  refine hsum.trans ?_
  have hPL : 2 * L + 1 ≤ P * (2 * L + 1) := by nlinarith
  have key : 6 * P * (2 * L + 1) + 2 * P + (c * L ^ 2 * P + (2 * L + 1))
      + 4 * P * (1 + L / 2)
      ≤ P * (14 * L + 12 + c * L ^ 2 + (2 * L + 1)) := by
    nlinarith
  refine key.trans ?_
  have hfin : 14 * L + 12 + c * L ^ 2 + (2 * L + 1) ≤ (29 + c) * (L + 1) ^ 2 := by
    nlinarith [sq_nonneg L, mul_nonneg hC (sq_nonneg L)]
  calc P * (14 * L + 12 + c * L ^ 2 + (2 * L + 1)) ≤ P * ((29 + c) * (L + 1) ^ 2) :=
        mul_le_mul_of_nonneg_left hfin (by positivity)
    _ = (29 + c) * P * (L + 1) ^ 2 := by ring

end ThreeTen
end DirichletDivisor
