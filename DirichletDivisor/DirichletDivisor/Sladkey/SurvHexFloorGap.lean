import DirichletDivisor.Sladkey.SurvHexRootGap
import DirichletDivisor.Sladkey.RootEntry

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The floor-division part of the root gap is purely algebraic once the two
square-root floors are separated enough.

Here `x2 = floor sqrt(n/s)` and `x5` is the *next* integer after
`floor sqrt(n/(s+1))`.  The square inequalities give
`s*x2^2 ≤ n < (s+1)*x5^2`.  The additional dominance condition
`x2 < s*(x2-x5)^2` absorbs the two errors of size less than one coming from
`floor (n/x2)` and `floor (n/x5)`.
-/
theorem rootGap_of_floor_dominance
    (n s x2 x5 y2 y5 : ℕ)
    (hs : 0 < s) (hx5 : 0 < x5) (hx5x2 : x5 < x2)
    (hy2 : y2 = n / x2) (hy5 : y5 = n / x5)
    (hSqLo : s * x2 * x2 ≤ n)
    (hSqHi : n < (s + 1) * x5 * x5)
    (hDom : x2 < s * (x2 - x5) * (x2 - x5)) :
    (s : ℤ) * ((x2 : ℤ) - (x5 : ℤ)) < (y5 : ℤ) - (y2 : ℤ) ∧
      (y5 : ℤ) - (y2 : ℤ) < ((s : ℤ) + 1) * ((x2 : ℤ) - (x5 : ℤ)) := by
  have hx2 : 0 < x2 := lt_trans hx5 hx5x2
  let d : ℕ := x2 - x5
  have hxd : x2 = d + x5 := by
    dsimp [d]
    omega
  have hdpos : 0 < d := by
    dsimp [d]
    omega
  have hsR : (0 : ℝ) < s := by exact_mod_cast hs
  have hx2R : (0 : ℝ) < x2 := by exact_mod_cast hx2
  have hx5R : (0 : ℝ) < x5 := by exact_mod_cast hx5
  have hdR : (0 : ℝ) < d := by exact_mod_cast hdpos
  have hxdR : (x2 : ℝ) = (d : ℝ) + x5 := by
    exact_mod_cast hxd
  have hSqLoR : (s : ℝ) * (x2 : ℝ) * x2 ≤ n := by
    exact_mod_cast hSqLo
  have hSqHiR : (n : ℝ) < ((s : ℝ) + 1) * (x5 : ℝ) * x5 := by
    exact_mod_cast hSqHi
  have hDomNat : x2 < s * d * d := by
    simpa [d, Nat.mul_assoc] using hDom
  have hDomR0 : (x2 : ℝ) < (s : ℝ) * (d : ℝ) * d := by
    exact_mod_cast hDomNat
  have hDomR : (x2 : ℝ) < (s : ℝ) * (d : ℝ) ^ 2 := by
    nlinarith [hDomR0]

  have hY2lo : (n : ℝ) / x2 < (y2 : ℝ) + 1 := by
    rw [hy2]
    exact real_div_lt_natdiv_add_one n x2 hx2
  have hY2hi : (y2 : ℝ) ≤ (n : ℝ) / x2 := by
    rw [hy2]
    exact Nat.cast_div_le
  have hY5lo : (n : ℝ) / x5 < (y5 : ℝ) + 1 := by
    rw [hy5]
    exact real_div_lt_natdiv_add_one n x5 hx5
  have hY5hi : (y5 : ℝ) ≤ (n : ℝ) / x5 := by
    rw [hy5]
    exact Nat.cast_div_le

  have hRatioLo : (s : ℝ) * x2 / x5 ≤ (n : ℝ) / (x2 * x5) := by
    rw [div_le_div_iff₀ hx5R (mul_pos hx2R hx5R)]
    have hmul := mul_le_mul_of_nonneg_right hSqLoR hx5R.le
    nlinarith [hmul]
  have hRatioHi : (n : ℝ) / (x2 * x5) < ((s : ℝ) + 1) * x5 / x2 := by
    rw [div_lt_div_iff₀ (mul_pos hx2R hx5R) hx2R]
    have hmul := mul_lt_mul_of_pos_right hSqHiR hx2R
    nlinarith [hmul]

  have hBase : (n : ℝ) / x5 - n / x2 =
      ((n : ℝ) / (x2 * x5)) * d := by
    rw [hxdR]
    field_simp
    ring
  have hRatioLo' : (s : ℝ) * d / x5 ≤ (n : ℝ) / (x2 * x5) - s := by
    have heq : (s : ℝ) * d / x5 = s * x2 / x5 - s := by
      rw [hxdR]
      field_simp
      ring
    rw [heq]
    linarith [hRatioLo]
  have hRatioHi' : ((s : ℝ) + 1) * d / x2 <
      ((s : ℝ) + 1) - (n : ℝ) / (x2 * x5) := by
    have heq : ((s : ℝ) + 1) * d / x2 =
        ((s : ℝ) + 1) - ((s : ℝ) + 1) * x5 / x2 := by
      rw [hxdR]
      field_simp
      ring
    rw [heq]
    linarith [hRatioHi]

  have hdSqLo : (1 : ℝ) < (s : ℝ) * d ^ 2 / x5 := by
    rw [lt_div_iff₀ hx5R]
    have hx5ltx2 : (x5 : ℝ) < (x2 : ℝ) := by
      exact_mod_cast hx5x2
    have hlt : (x5 : ℝ) < (s : ℝ) * (d : ℝ) ^ 2 :=
      hx5ltx2.trans hDomR
    simpa only [one_mul] using hlt
  have hdSqHi : (1 : ℝ) < ((s : ℝ) + 1) * d ^ 2 / x2 := by
    rw [lt_div_iff₀ hx2R]
    have hle : (s : ℝ) * d ^ 2 ≤ ((s : ℝ) + 1) * d ^ 2 := by
      exact mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg (d : ℝ))
    have hlt : (x2 : ℝ) < ((s : ℝ) + 1) * (d : ℝ) ^ 2 :=
      lt_of_lt_of_le hDomR hle
    simpa only [one_mul] using hlt

  have hBaseLo : 1 < ((n : ℝ) / x5 - n / x2) - (s : ℝ) * d := by
    rw [hBase]
    have hmul := mul_le_mul_of_nonneg_right hRatioLo' hdR.le
    have hEq : ((s : ℝ) * d / x5) * d = (s : ℝ) * d ^ 2 / x5 := by
      field_simp
    rw [hEq] at hmul
    nlinarith [hdSqLo, hmul]
  have hBaseHi : 1 < ((s : ℝ) + 1) * d - ((n : ℝ) / x5 - n / x2) := by
    rw [hBase]
    have hmul := mul_lt_mul_of_pos_right hRatioHi' hdR
    have hEq : (((s : ℝ) + 1) * d / x2) * d =
        ((s : ℝ) + 1) * d ^ 2 / x2 := by
      field_simp
    rw [hEq] at hmul
    nlinarith [hdSqHi, hmul]

  have hELo : (n : ℝ) / x5 - n / x2 - 1 < (y5 : ℝ) - y2 := by
    linarith [hY5lo, hY2hi]
  have hEHi : (y5 : ℝ) - y2 < (n : ℝ) / x5 - n / x2 + 1 := by
    linarith [hY5hi, hY2lo]
  have hLoR : (s : ℝ) * d < (y5 : ℝ) - y2 := by
    linarith [hBaseLo, hELo]
  have hHiR : (y5 : ℝ) - y2 < ((s : ℝ) + 1) * d := by
    linarith [hBaseHi, hEHi]
  have hdZ : (d : ℤ) = (x2 : ℤ) - x5 := by
    dsimp [d]
    exact Nat.cast_sub (Nat.le_of_lt hx5x2)
  have hLoZ : (s : ℤ) * (d : ℤ) < (y5 : ℤ) - (y2 : ℤ) := by
    exact_mod_cast hLoR
  have hHiZ : (y5 : ℤ) - (y2 : ℤ) < ((s : ℤ) + 1) * (d : ℤ) := by
    exact_mod_cast hHiR
  constructor
  · simpa [hdZ] using hLoZ
  · simpa [hdZ] using hHiZ

end Sladkey
end DirichletDivisor
