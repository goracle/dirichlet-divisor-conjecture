module
public import Mathlib

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-! # Cubic shell parameters: `R = N^(7/30)`, `H = ⌊N^(1/15)⌋ + 1`, shells `X ≥ N^(3/10)`

Real-exponent bookkeeping for the cubic route: the block length is `K = ⌊X/R⌋`, and on every
shell the cubic parameters satisfy `lam = K/B ≤ 1` and `β = hNK⁴/B⁵ ≤ 2 N^(-1/6)`. -/

noncomputable def cubicScale (N : ℕ) : ℝ := (N : ℝ) ^ (7 / 30 : ℝ)

noncomputable def cubicBlockLength (N X : ℕ) : ℕ := Nat.floor ((X : ℝ) / cubicScale N)

noncomputable def cubicCutoff (N : ℕ) : ℕ := Nat.floor ((N : ℝ) ^ (1 / 15 : ℝ)) + 1

theorem cubicScale_pos (N : ℕ) (hN : 0 < N) : 0 < cubicScale N := by
  unfold cubicScale
  exact Real.rpow_pos_of_pos (by exact_mod_cast hN) _

theorem one_le_cubicScale (N : ℕ) (hN : 0 < N) : 1 ≤ cubicScale N := by
  unfold cubicScale
  exact Real.one_le_rpow (by exact_mod_cast hN) (by norm_num)

theorem cubicBlockLength_le (N X : ℕ) (hN : 0 < N) :
    (cubicBlockLength N X : ℝ) ≤ (X : ℝ) / cubicScale N := by
  unfold cubicBlockLength
  exact Nat.floor_le (div_nonneg (Nat.cast_nonneg X) (cubicScale_pos N hN).le)

theorem cubicCutoff_le (N : ℕ) (hN : 0 < N) :
    (cubicCutoff N : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ) := by
  unfold cubicCutoff
  have hpos : (1 : ℝ) ≤ (N : ℝ) ^ (1 / 15 : ℝ) :=
    Real.one_le_rpow (by exact_mod_cast hN) (by norm_num)
  have hfl : (Nat.floor ((N : ℝ) ^ (1 / 15 : ℝ)) : ℝ) ≤ (N : ℝ) ^ (1 / 15 : ℝ) :=
    Nat.floor_le (by linarith)
  push_cast
  linarith

theorem one_le_cubicCutoff (N : ℕ) : 1 ≤ cubicCutoff N := by
  unfold cubicCutoff
  omega

/-- On a shell `X ≥ N^(3/10)`, `lam = K/B ≤ 1`. -/
theorem cubic_lam_le_one (N : ℕ) (hN : 0 < N) (K B X : ℝ) (hK0 : 0 ≤ K)
    (hK : K ≤ X / cubicScale N) (hXB : X ≤ B) (hX : 0 < X) : K / B ≤ 1 := by
  have hR := one_le_cubicScale N hN
  have hRpos : 0 < cubicScale N := cubicScale_pos N hN
  have hB : 0 < B := lt_of_lt_of_le hX hXB
  have h1 : X / cubicScale N ≤ X := div_le_self hX.le hR
  rw [div_le_one hB]
  linarith

/-- The quartic-remainder size `β = h N K⁴ / B⁵ ≤ 2 N^(-1/6)` on every shell `X ≥ N^(3/10)`. -/
theorem cubic_beta_le (N : ℕ) (hN : 0 < N) (h K B X : ℝ) (hh : 0 ≤ h)
    (hhH : h ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ)) (hK0 : 0 ≤ K)
    (hK : K ≤ X / cubicScale N) (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ X) (hXB : X ≤ B) :
    h * (N : ℝ) * K ^ 4 / B ^ 5 ≤ 2 * (N : ℝ) ^ (-(1 / 6) : ℝ) := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hRpos : 0 < cubicScale N := cubicScale_pos N hN
  have hXpos : 0 < X := lt_of_lt_of_le (Real.rpow_pos_of_pos hNpos _) hXlow
  have hBpos : 0 < B := lt_of_lt_of_le hXpos hXB
  have hR4 : cubicScale N ^ 4 = (N : ℝ) ^ (14 / 15 : ℝ) := by
    unfold cubicScale
    rw [← Real.rpow_natCast, ← Real.rpow_mul hNpos.le]
    norm_num
  have hK4 : K ^ 4 ≤ X ^ 4 / cubicScale N ^ 4 := by
    rw [← div_pow]
    exact pow_le_pow_left₀ hK0 hK 4
  have hR4pos : 0 < cubicScale N ^ 4 := pow_pos hRpos 4
  have hstep1 : h * (N : ℝ) * K ^ 4 / B ^ 5 ≤ h * (N : ℝ) * (X ^ 4 / cubicScale N ^ 4) / X ^ 5 := by
    have hnum : h * (N : ℝ) * K ^ 4 ≤ h * (N : ℝ) * (X ^ 4 / cubicScale N ^ 4) :=
      mul_le_mul_of_nonneg_left hK4 (mul_nonneg hh hNpos.le)
    have hden : X ^ 5 ≤ B ^ 5 := pow_le_pow_left₀ hXpos.le hXB 5
    calc h * (N : ℝ) * K ^ 4 / B ^ 5
        ≤ h * (N : ℝ) * (X ^ 4 / cubicScale N ^ 4) / B ^ 5 :=
          div_le_div_of_nonneg_right hnum (by positivity)
      _ ≤ h * (N : ℝ) * (X ^ 4 / cubicScale N ^ 4) / X ^ 5 := by
          apply div_le_div_of_nonneg_left _ (by positivity) hden
          positivity
  have hstep2 : h * (N : ℝ) * (X ^ 4 / cubicScale N ^ 4) / X ^ 5 =
      h * (N : ℝ) / (cubicScale N ^ 4 * X) := by
    field_simp
  have hstep3 : h * (N : ℝ) / (cubicScale N ^ 4 * X) ≤
      2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) / (cubicScale N ^ 4 * X) :=
    div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_right hhH hNpos.le) (by positivity)
  have hstep4 : 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) / (cubicScale N ^ 4 * X) ≤
      2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) / (cubicScale N ^ 4 * (N : ℝ) ^ (3 / 10 : ℝ)) := by
    apply div_le_div_of_nonneg_left (by positivity) (by positivity)
    exact mul_le_mul_of_nonneg_left hXlow hR4pos.le
  have e1 : (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) = (N : ℝ) ^ (16 / 15 : ℝ) := by
    rw [show (16 / 15 : ℝ) = 1 / 15 + 1 by norm_num, Real.rpow_add hNpos, Real.rpow_one]
  have e2 : (N : ℝ) ^ (14 / 15 : ℝ) * (N : ℝ) ^ (3 / 10 : ℝ) = (N : ℝ) ^ (37 / 30 : ℝ) := by
    rw [← Real.rpow_add hNpos]
    norm_num
  have e3 : (N : ℝ) ^ (16 / 15 : ℝ) / (N : ℝ) ^ (37 / 30 : ℝ) = (N : ℝ) ^ (-(1 / 6) : ℝ) := by
    rw [← Real.rpow_sub hNpos]
    norm_num
  have hfinal : 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) /
      (cubicScale N ^ 4 * (N : ℝ) ^ (3 / 10 : ℝ)) = 2 * (N : ℝ) ^ (-(1 / 6) : ℝ) := by
    rw [hR4, e2, mul_assoc, e1, ← e3]
    ring
  calc h * (N : ℝ) * K ^ 4 / B ^ 5
      ≤ h * (N : ℝ) * (X ^ 4 / cubicScale N ^ 4) / X ^ 5 := hstep1
    _ = h * (N : ℝ) / (cubicScale N ^ 4 * X) := hstep2
    _ ≤ _ := hstep3
    _ ≤ _ := hstep4
    _ = 2 * (N : ℝ) ^ (-(1 / 6) : ℝ) := hfinal

/-- For `N ≥ 2^36`, `N^(-1/6) ≤ 1/64`. -/
theorem rpow_neg_sixth_le (N : ℕ) (hN : 2 ^ 36 ≤ N) : (N : ℝ) ^ (-(1 / 6) : ℝ) ≤ 1 / 64 := by
  have hNr : ((2 : ℝ) ^ (36 : ℕ)) ≤ (N : ℝ) := by exact_mod_cast hN
  have hbase : (64 : ℝ) ≤ (N : ℝ) ^ (1 / 6 : ℝ) := by
    have h1 : ((2 : ℝ) ^ (36 : ℕ)) ^ (1 / 6 : ℝ) ≤ (N : ℝ) ^ (1 / 6 : ℝ) :=
      Real.rpow_le_rpow (by positivity) hNr (by norm_num)
    have h2 : ((2 : ℝ) ^ (36 : ℕ)) ^ (1 / 6 : ℝ) = 64 := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
      have h6 : ((36 : ℕ) : ℝ) * (1 / 6 : ℝ) = ((6 : ℕ) : ℝ) := by norm_num
      rw [h6, Real.rpow_natCast]
      norm_num
    linarith
  have hNpos : (0 : ℝ) < N := lt_of_lt_of_le (by positivity) hNr
  rw [Real.rpow_neg hNpos.le]
  have hp : (0 : ℝ) < (N : ℝ) ^ (1 / 6 : ℝ) := Real.rpow_pos_of_pos hNpos _
  calc ((N : ℝ) ^ (1 / 6 : ℝ))⁻¹ ≤ (64 : ℝ)⁻¹ := inv_anti₀ (by norm_num) hbase
    _ = 1 / 64 := by norm_num

/-- The three uniform hypotheses of `cubicResidualModel_weightedTaylor_error`'s `β` and `lam`
inputs: `|β| ≤ 1/32`, `0 ≤ lam ≤ 1`. -/
theorem cubic_shell_beta_lam (N : ℕ) (hN : 2 ^ 36 ≤ N) (h K B X : ℝ) (hh : 0 ≤ h)
    (hhH : h ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ)) (hK0 : 0 ≤ K)
    (hK : K ≤ X / cubicScale N) (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ X) (hXB : X ≤ B) :
    |h * (N : ℝ) * K ^ 4 / B ^ 5| ≤ 1 / 32 ∧ 0 ≤ K / B ∧ K / B ≤ 1 := by
  have hNpos : 0 < N := lt_of_lt_of_le (by positivity) hN
  have hNr : (0 : ℝ) < N := by exact_mod_cast hNpos
  have hXpos : 0 < X := lt_of_lt_of_le (Real.rpow_pos_of_pos hNr _) hXlow
  have hBpos : 0 < B := lt_of_lt_of_le hXpos hXB
  have hb := cubic_beta_le N hNpos h K B X hh hhH hK0 hK hXlow hXB
  have hsmall := rpow_neg_sixth_le N hN
  have hnonneg : 0 ≤ h * (N : ℝ) * K ^ 4 / B ^ 5 := by positivity
  refine ⟨?_, div_nonneg hK0 hBpos.le, cubic_lam_le_one N hNpos K B X hK0 hK hXB hXpos⟩
  rw [abs_of_nonneg hnonneg]
  linarith

end ThreeTen
end DirichletDivisor
