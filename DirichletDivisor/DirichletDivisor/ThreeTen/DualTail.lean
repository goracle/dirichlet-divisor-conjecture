module
public import DirichletDivisor.ThreeTen.BoxSplineFourier

@[expose] public section
set_option linter.style.whitespace false

/-!
# The dual tail of the box-spline Fourier sum

In `oscS_boxSpline` the inner sum over `n` carries the multiplier
`sinc(2πnh/a)^r`, with `|sinc(2πnh/a)| ≤ a/(2πnh)`.  Truncating at `n ≤ M` therefore costs

  `|Σ_{n > M} n^{-2} cos(θ_n) sinc(2πnh/a)^r| ≤ (a/(2πhM))^r / M`     (`box_tail_le`),

uniformly in the phases `θ_n`.  The only analytic input is the telescoping bound
`Σ_{n > M} n^{-2} ≤ 1/M` (`tsum_inv_sq_shift_le`).
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Real Finset

/-- `1/(y+1)² ≤ 1/y − 1/(y+1)` for `y > 0`. -/
theorem inv_sq_le_tele {y : ℝ} (hy : 0 < y) : 1 / (y + 1) ^ 2 ≤ 1 / y - 1 / (y + 1) := by
  have hy0 : y ≠ 0 := hy.ne'
  have hy1 : y + 1 ≠ 0 := by linarith
  have h1 : 1 / y - 1 / (y + 1) = 1 / (y * (y + 1)) := by
    first
      | (field_simp; ring)
      | field_simp
  rw [h1]
  apply one_div_le_one_div_of_le (mul_pos hy (by linarith))
  nlinarith

/-- Partial sums: `Σ_{k<K} 1/(k+M+1)² ≤ 1/M − 1/(K+M)`. -/
theorem sum_inv_sq_shift_le (M : ℕ) (hM : 1 ≤ (M : ℝ)) (K : ℕ) :
    ∑ k ∈ range K, 1 / ((k : ℝ) + M + 1) ^ 2 ≤ 1 / (M : ℝ) - 1 / ((K : ℝ) + M) := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [Finset.sum_range_succ,
      show ((K + 1 : ℕ) : ℝ) + M = (K : ℝ) + M + 1 by push_cast; ring]
    have key := inv_sq_le_tele (show (0 : ℝ) < (K : ℝ) + M by
      have := (K.cast_nonneg : (0 : ℝ) ≤ K)
      linarith)
    linarith

/-- **Telescoping tail.**  `Σ_{k ≥ 0} 1/(k+M+1)² ≤ 1/M`, and the series converges. -/
theorem tsum_inv_sq_shift_le (M : ℕ) (hM : 1 ≤ (M : ℝ)) :
    Summable (fun k : ℕ => 1 / ((k : ℝ) + M + 1) ^ 2)
      ∧ ∑' k : ℕ, 1 / ((k : ℝ) + M + 1) ^ 2 ≤ 1 / (M : ℝ) := by
  have hf : ∀ k : ℕ, 0 ≤ 1 / ((k : ℝ) + M + 1) ^ 2 := fun k => by positivity
  have hsum : ∀ K : ℕ, ∑ k ∈ range K, 1 / ((k : ℝ) + M + 1) ^ 2 ≤ 1 / (M : ℝ) := fun K =>
    (sum_inv_sq_shift_le M hM K).trans (sub_le_self _ (by positivity))
  exact ⟨summable_of_sum_range_le hf hsum, Real.tsum_le_of_sum_range_le hf hsum⟩

/-- One term of the tail. -/
theorem abs_box_term_le {h a : ℝ} (hh : 0 < h) (ha : 0 < a) {M : ℕ} (hM : 1 ≤ (M : ℝ))
    (r : ℕ) (θ : ℝ) (k : ℕ) :
    |1 / ((k : ℝ) + M + 1) ^ 2
        * (Real.cos θ * cosM (unifH h) (2 * π * (((k : ℝ) + M + 1) / a)) ^ r)|
      ≤ (a / (2 * π * h * M)) ^ r * (1 / ((k : ℝ) + M + 1) ^ 2) := by
  set x : ℝ := (k : ℝ) + M + 1 with hxdef
  have hMx : (M : ℝ) ≤ x := by
    have := (k.cast_nonneg : (0 : ℝ) ≤ k)
    linarith
  have hxpos : 0 < x := by linarith
  have h2π : 0 < 2 * π := mul_pos two_pos Real.pi_pos
  have hcpos : 0 < 2 * π * (x / a) := mul_pos h2π (div_pos hxpos ha)
  have hD : 0 < 2 * π * h * (M : ℝ) := mul_pos (mul_pos h2π hh) (by linarith)
  have h1 : |cosM (unifH h) (2 * π * (x / a))| ≤ a / (2 * π * h * M) := by
    refine (abs_cosM_unifH_le hh hcpos.ne').trans ?_
    have he : 1 / (|2 * π * (x / a)| * h) = a / (2 * π * h * x) := by
      rw [abs_of_pos hcpos]
      have ha0 : a ≠ 0 := ha.ne'
      have hx0 : x ≠ 0 := hxpos.ne'
      have hh0 : h ≠ 0 := hh.ne'
      have hπ : π ≠ 0 := Real.pi_ne_zero
      first
        | (field_simp; ring)
        | field_simp
    rw [he]
    exact div_le_div_of_nonneg_left ha.le hD
      (mul_le_mul_of_nonneg_left hMx (mul_pos h2π hh).le)
  have h2 : |cosM (unifH h) (2 * π * (x / a))| ^ r ≤ (a / (2 * π * h * M)) ^ r :=
    pow_le_pow_left₀ (abs_nonneg _) h1 r
  have hx2 : 0 < 1 / x ^ 2 := one_div_pos.mpr (pow_pos hxpos 2)
  rw [abs_mul, abs_mul, abs_pow, abs_of_pos hx2]
  calc 1 / x ^ 2 * (|Real.cos θ| * |cosM (unifH h) (2 * π * (x / a))| ^ r)
      ≤ 1 / x ^ 2 * (1 * (a / (2 * π * h * M)) ^ r) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul (Real.abs_cos_le_one _) h2 (pow_nonneg (abs_nonneg _) r) zero_le_one)
          hx2.le
    _ = (a / (2 * π * h * M)) ^ r * (1 / x ^ 2) := by ring

/-- **Dual tail.**  Uniformly in the phases,
`|Σ_{n > M} n^{-2} cos(θ_n) sinc(2πnh/a)^r| ≤ (a/(2πhM))^r / M`. -/
theorem box_tail_le {h a : ℝ} (hh : 0 < h) (ha : 0 < a) {M : ℕ} (hM : 1 ≤ (M : ℝ))
    (r : ℕ) (θ : ℕ → ℝ) :
    |∑' k : ℕ, 1 / ((k : ℝ) + M + 1) ^ 2
        * (Real.cos (θ k) * cosM (unifH h) (2 * π * (((k : ℝ) + M + 1) / a)) ^ r)|
      ≤ (a / (2 * π * h * M)) ^ r * (1 / (M : ℝ)) := by
  obtain ⟨hs, hle⟩ := tsum_inv_sq_shift_le M hM
  have hD : 0 < 2 * π * h * (M : ℝ) :=
    mul_pos (mul_pos (mul_pos two_pos Real.pi_pos) hh) (by linarith)
  have hB : 0 ≤ (a / (2 * π * h * M)) ^ r := pow_nonneg (div_nonneg ha.le hD.le) r
  have hg := hs.hasSum.mul_left ((a / (2 * π * h * M)) ^ r)
  calc |∑' k : ℕ, 1 / ((k : ℝ) + M + 1) ^ 2
          * (Real.cos (θ k) * cosM (unifH h) (2 * π * (((k : ℝ) + M + 1) / a)) ^ r)|
      ≤ (a / (2 * π * h * M)) ^ r * ∑' k : ℕ, 1 / ((k : ℝ) + M + 1) ^ 2 := by
        rw [← Real.norm_eq_abs]
        exact tsum_of_norm_bounded hg (fun k => by
          rw [Real.norm_eq_abs]
          exact abs_box_term_le hh ha hM r (θ k) k)
    _ ≤ (a / (2 * π * h * M)) ^ r * (1 / (M : ℝ)) :=
        mul_le_mul_of_nonneg_left hle hB

end ThreeTen
end DirichletDivisor
