module

public import DirichletDivisor.FrequencyLocalized.CubicNearExplicitT

@[expose] public section

set_option linter.style.whitespace false

/-!
# Hiary ranges for the near partition (Lemma 5.3, near part)

In Hiary's Lemma 5.3 the `k`-sum is split at `|τ + αk| ≤ 2l+2`; only the near part
(`|t| ≤ 2l+2`, interval inside `[-1,1]`) is treated by Taylor pieces.  With
`N = 4l+4` pieces the Taylor condition `hT` of `near_partition_explicit_T` holds as soon as
`T ≥ 6`, and the precision growth `exp(2π|t|(R+1))` is at most `exp(26(l+1))`, so `|t|·R` and
`|t|·(z-w)` are polynomial in `l`, hence polylogarithmic in the Hiary ranges.
-/

namespace DirichletDivisor.ThreeTen

theorem near_range_hT (l T : ℕ) (hT : 6 ≤ T) (t w z : ℝ) (hwz : w ≤ z) (hz : z - w ≤ 2)
    (ht : |t| ≤ 2 * l + 2) :
    2 * Real.pi * |t| * (((z - w) / ((4 * l + 4 : ℕ) : ℝ)) / 2) / ((T : ℝ) + 1) ≤ 1 / 2 := by
  have hN' : ((4 * l + 4 : ℕ) : ℝ) = 4 * l + 4 := by push_cast; ring
  rw [hN']
  have hl : (0 : ℝ) ≤ l := Nat.cast_nonneg l
  have h1 : |t| * (z - w) ≤ (2 * l + 2) * 2 :=
    mul_le_mul ht hz (sub_nonneg.2 hwz) (by positivity)
  have hu : |t| * (((z - w) / (4 * l + 4)) / 2) ≤ 1 / 2 := by
    have e : |t| * (((z - w) / (4 * l + 4)) / 2) = |t| * (z - w) / (8 * l + 8) := by
      field_simp; ring
    rw [e, div_le_iff₀ (by positivity)]
    nlinarith
  have e2 : 2 * Real.pi * |t| * (((z - w) / (4 * l + 4)) / 2) =
      2 * Real.pi * (|t| * (((z - w) / (4 * l + 4)) / 2)) := by ring
  rw [e2, div_le_iff₀ (by positivity)]
  have h3 := mul_le_mul_of_nonneg_left hu (by positivity : (0 : ℝ) ≤ 2 * Real.pi)
  have hT' : (6 : ℝ) ≤ T := by exact_mod_cast hT
  nlinarith [Real.pi_lt_d2, Real.pi_pos]

theorem near_range_exp (l : ℕ) (t R : ℝ) (ht : |t| ≤ 2 * l + 2) (hR : R ≤ 1) (hR0 : 0 ≤ R) :
    Real.exp (2 * Real.pi * |t| * (R + 1)) ≤ Real.exp (26 * ((l : ℝ) + 1)) := by
  apply Real.exp_le_exp.2
  have hl : (0 : ℝ) ≤ l := Nat.cast_nonneg l
  have h1 : |t| * (R + 1) ≤ (2 * l + 2) * 2 :=
    mul_le_mul ht (by linarith) (by linarith) (by positivity)
  have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ 2 * Real.pi)
  nlinarith [Real.pi_lt_d2, Real.pi_pos]

end DirichletDivisor.ThreeTen
