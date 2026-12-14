import DirichletDivisor.BandFastColumnP
import DirichletDivisor.BandFastTotalP

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

noncomputable def fastColumnFactor : ℝ :=
  3 * (1 + (1 + 768 / dilC ^ 4)) * (1 / 2)
    + (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * (1 / 2)

/-- A uniform growth constant after choosing the local cap for each monomial. -/
noncomputable def fastGrowthConstant : ℝ :=
  (16 * (2 : ℝ) ^ 16) * (fastColumnFactor + 1) + 3

theorem fastColumnFactor_nonneg : 0 ≤ fastColumnFactor := by
  have hdc := dilC_pos
  unfold fastColumnFactor
  positivity

theorem fastGrowthConstant_nonneg : 0 ≤ fastGrowthConstant := by
  unfold fastGrowthConstant
  have h := fastColumnFactor_nonneg
  positivity

theorem local_dilKP_growth_le (k : ℕ) :
    dilKP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 1)
      ≤ (16 * (2 : ℝ) ^ 16) * (4 : ℝ) ^ (k : ℝ) := by
  have hk0 : 0 ≤ (k : ℝ) := Nat.cast_nonneg k
  have hcap : max 0 ((k : ℝ) - 1) ≤ (k : ℝ) := by
    apply max_le
    · exact hk0
    · linarith
  have hpowCap :
      (3 / 2 : ℝ) ^ max 0 ((k : ℝ) - 1) ≤ (2 : ℝ) ^ (k : ℝ) :=
    (Real.rpow_le_rpow_of_exponent_le (by norm_num) hcap).trans
      (Real.rpow_le_rpow (by norm_num) (by norm_num) hk0)
  have hpowMon :
      (3 / 2 : ℝ) ^ ((k : ℝ) - 1) ≤ (2 : ℝ) ^ (k : ℝ) :=
    (Real.rpow_le_rpow_of_exponent_le (by norm_num) (by linarith)).trans
      (Real.rpow_le_rpow (by norm_num) (by norm_num) hk0)
  have hprod :
      (3 / 2 : ℝ) ^ max 0 ((k : ℝ) - 1) *
        (3 / 2 : ℝ) ^ ((k : ℝ) - 1)
        ≤ (4 : ℝ) ^ (k : ℝ) := by
    calc
      _ ≤ (2 : ℝ) ^ (k : ℝ) * (2 : ℝ) ^ (k : ℝ) :=
        mul_le_mul hpowCap hpowMon (by positivity) (by positivity)
      _ = (4 : ℝ) ^ (k : ℝ) := by
        rw [← Real.mul_rpow (by norm_num) (by norm_num)]
        norm_num
  unfold dilKP
  calc
    (3 / 2 : ℝ) ^ ((k : ℝ) - 1) *
        ((16 * (3 / 2 : ℝ) ^ max 0 ((k : ℝ) - 1)) * 2 ^ 16)
      = (16 * (2 : ℝ) ^ 16) *
          ((3 / 2 : ℝ) ^ max 0 ((k : ℝ) - 1) *
            (3 / 2 : ℝ) ^ ((k : ℝ) - 1)) := by ring
    _ ≤ (16 * (2 : ℝ) ^ 16) * (4 : ℝ) ^ (k : ℝ) :=
      mul_le_mul_of_nonneg_left hprod (by positivity)

/-- The polynomial weight factor for the k-th Taylor monomial has at most
one extra factor of two beyond 2^k. -/
theorem wCap_local_growth_le (k : ℕ) :
    wCap ((k : ℝ) - 1) ≤ 2 * (2 : ℝ) ^ (k : ℝ) := by
  unfold wCap
  have hk0 : 0 ≤ (k : ℝ) := Nat.cast_nonneg k
  have hExp : |(k : ℝ) - 1| ≤ (k : ℝ) + 1 := by
    apply abs_le.mpr
    constructor <;> linarith
  have hpow := Real.rpow_le_rpow_of_exponent_le (x := (2 : ℝ)) (by norm_num) hExp
  have hshift : (2 : ℝ) ^ ((k : ℝ) + 1) =
      2 * (2 : ℝ) ^ (k : ℝ) := by
    rw [Real.rpow_add (by norm_num), Real.rpow_one]
    ring
  exact hpow.trans_eq hshift

theorem bandKP_local_growth_le (T : ℝ) (k : ℕ) (hT : 1 ≤ T) :
    bandKP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T
      ≤ (16 * (2 : ℝ) ^ 16) * (8 * T) ^ (k : ℝ) := by
  have hT0 : 0 < T := by linarith
  have hk0 : 0 ≤ (k : ℝ) := Nat.cast_nonneg k
  have hbase : 0 ≤ (2 * T : ℝ) := by positivity
  have hbandExp : ((k : ℝ) - 2) + 1 + 1 = (k : ℝ) := by ring
  unfold bandKP
  rw [hbandExp, show ((k : ℝ) - 2) + 1 = (k : ℝ) - 1 by ring]
  calc
    (2 * T) ^ (k : ℝ) *
        dilKP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 1)
      ≤ (2 * T) ^ (k : ℝ) *
          ((16 * (2 : ℝ) ^ 16) * (4 : ℝ) ^ (k : ℝ)) :=
        mul_le_mul_of_nonneg_left (local_dilKP_growth_le k)
          (Real.rpow_nonneg hbase _)
    _ = (16 * (2 : ℝ) ^ 16) * ((2 * T) ^ (k : ℝ) * (4 : ℝ) ^ (k : ℝ)) := by ring
    _ = (16 * (2 : ℝ) ^ 16) * ((2 * T) * 4) ^ (k : ℝ) := by
      rw [← Real.mul_rpow (by positivity) (by norm_num)]
    _ = (16 * (2 : ℝ) ^ 16) * (8 * T) ^ (k : ℝ) := by
      rw [show (2 * T) * 4 = 8 * T by ring]

theorem fastWeight_local_growth_le (T : ℝ) (k : ℕ) (hT : 1 ≤ T) :
    (2 * T) ^ (((k : ℝ) - 2) + 1 + 1) *
        wCap (((k : ℝ) - 2) + 1)
      ≤ 2 * (8 * T) ^ (k : ℝ) := by
  have hk0 : 0 ≤ (k : ℝ) := Nat.cast_nonneg k
  have hT0 : 0 < T := by linarith
  have hbase : 0 ≤ (2 * T : ℝ) := by positivity
  rw [show ((k : ℝ) - 2) + 1 + 1 = (k : ℝ) by ring,
      show ((k : ℝ) - 2) + 1 = (k : ℝ) - 1 by ring]
  calc
    (2 * T) ^ (k : ℝ) * wCap ((k : ℝ) - 1)
      ≤ (2 * T) ^ (k : ℝ) * (2 * (2 : ℝ) ^ (k : ℝ)) :=
        mul_le_mul_of_nonneg_left (wCap_local_growth_le k)
          (Real.rpow_nonneg hbase _)
    _ = 2 * ((2 * T) ^ (k : ℝ) * (2 : ℝ) ^ (k : ℝ)) := by ring
    _ = 2 * ((2 * T) * 2) ^ (k : ℝ) := by
      rw [← Real.mul_rpow (by positivity) (by norm_num)]
    _ ≤ 2 * (8 * T) ^ (k : ℝ) := by
      apply mul_le_mul_of_nonneg_left _ (by norm_num)
      apply Real.rpow_le_rpow
      · positivity
      · nlinarith
      · exact hk0

theorem fastConstP_local_growth_le (T : ℝ) (k : ℕ) (hT : 1 ≤ T) :
    fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T
      ≤ fastGrowthConstant * (8 * T) ^ k := by
  let Q : ℝ := (8 * T) ^ k
  have hQ1 : 1 ≤ Q := by
    dsimp [Q]
    exact one_le_pow₀ (by linarith)
  have hBand :
      bandKP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T
        ≤ (16 * (2 : ℝ) ^ 16) * Q := by
    have h := bandKP_local_growth_le T k hT
    simpa only [Real.rpow_natCast, Q] using h
  have hWeight :
      (2 * T) ^ (((k : ℝ) - 2) + 1 + 1) *
          wCap (((k : ℝ) - 2) + 1)
        ≤ 2 * Q := by
    have h := fastWeight_local_growth_le T k hT
    simpa only [Real.rpow_natCast, Q] using h
  have hC : 0 ≤ fastColumnFactor := fastColumnFactor_nonneg
  have hcol :
      colConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T
        ≤ (16 * (2 : ℝ) ^ 16) * Q * fastColumnFactor := by
    rw [colConstP_eq]
    dsimp [fastColumnFactor]
    exact mul_le_mul_of_nonneg_right hBand hC
  have hOne : 1 ≤ Q := hQ1
  calc
    fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T
      = (colConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T
          + bandKP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T) +
        ((2 * T) ^ (((k : ℝ) - 2) + 1 + 1) *
          wCap (((k : ℝ) - 2) + 1) + 1) := by
          unfold fastConstP
          ring
    _ ≤ ((16 * (2 : ℝ) ^ 16) * Q * fastColumnFactor
          + (16 * (2 : ℝ) ^ 16) * Q) + (2 * Q + Q) :=
      add_le_add (add_le_add hcol hBand) (add_le_add hWeight hOne)
    _ = fastGrowthConstant * Q := by
      unfold fastGrowthConstant
      ring


end ThreeTen
end DirichletDivisor
