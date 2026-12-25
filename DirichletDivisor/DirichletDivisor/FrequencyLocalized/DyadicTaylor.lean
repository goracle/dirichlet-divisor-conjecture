module

public import DirichletDivisor.FrequencyLocalized.MordellPhase2Size

@[expose] public section

set_option linter.style.whitespace false

/-!
# Taylor expansion of `1/(A+x)` on a dyadic block

For `A > 0` and `|x| ≤ A/2`: `1/(A+x) = ∑_{r<d} (-1)^r x^r / A^{r+1} + E_d` with `|E_d| ≤ 2 (1/2)^d / A`.
This is the elementary step behind Hiary's (4.23): on `[A, 3A/2)`-type blocks the coefficients decay
like `A^{-r}` and the truncation error like `2^{-d}`.
-/

open Finset

namespace DirichletDivisor

theorem recip_geom_exact (A x : ℝ) (hA : 0 < A) (hx : A + x ≠ 0) (d : ℕ) :
    1 / (A + x) - ∑ r ∈ range d, (-1 : ℝ) ^ r * x ^ r / A ^ (r + 1) =
      (-x) ^ d / (A ^ d * (A + x)) := by
  induction d with
  | zero => simp
  | succ d ih =>
    rw [Finset.sum_range_succ, ← sub_sub, ih]
    have hA' : A ≠ 0 := hA.ne'
    field_simp
    ring

theorem recip_taylor_err (A x : ℝ) (hA : 0 < A) (hx : |x| ≤ A / 2) (d : ℕ) :
    |1 / (A + x) - ∑ r ∈ range d, (-1 : ℝ) ^ r * x ^ r / A ^ (r + 1)| ≤ 2 * (1 / 2 : ℝ) ^ d / A := by
  have hAx : A / 2 ≤ A + x := by linarith [(abs_le.mp hx).1]
  have hpos : 0 < A + x := by linarith
  rw [recip_geom_exact A x hA hpos.ne' d, abs_div, abs_mul, abs_of_pos (pow_pos hA d),
    abs_of_pos hpos, abs_pow, abs_neg]
  have hAd : 0 < A ^ d := pow_pos hA d
  rw [div_le_iff₀ (mul_pos hAd hpos)]
  have h1 : |x| ^ d ≤ (A / 2) ^ d := pow_le_pow_left₀ (abs_nonneg x) hx d
  have h2 : (A / 2) ^ d = A ^ d * (1 / 2 : ℝ) ^ d := by rw [div_eq_mul_one_div, mul_pow]
  have h3 : 2 * (1 / 2 : ℝ) ^ d / A * (A ^ d * (A + x)) ≥ 2 * (1 / 2 : ℝ) ^ d / A * (A ^ d * (A / 2)) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hAx hAd.le) (by positivity)
  have h4 : 2 * (1 / 2 : ℝ) ^ d / A * (A ^ d * (A / 2)) = A ^ d * (1 / 2 : ℝ) ^ d := by
    field_simp
  linarith

end DirichletDivisor
