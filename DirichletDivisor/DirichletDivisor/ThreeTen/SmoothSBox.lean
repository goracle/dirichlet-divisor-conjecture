module 
public import DirichletDivisor.ThreeTen.DualTail

@[expose] public section
set_option linter.style.whitespace false

/-!
# The smoothed partial mean `S` for the box spline: elementary part + truncated Fourier sum

Combining `smoothS_split` (`S = Elem + Osc`), `moment2_boxSpline` (`m₂ = r h²/3`) and
`oscS_boxSpline` (`ψ̂ = sinc^r`):

* `smoothS_boxSpline` : `S = (N² + r h²/3)/2 · H_Y − NY/2 + Y(Y+1)/24 + Osc` exactly;
* `oscS_box_trunc` : truncating every inner Fourier sum at `n ≤ M` costs at most
  `(2π²)⁻¹ Σ_{a ≤ Y} a · (a/(2πhM))^r / M`  (the dual tail, `box_tail_le`).

So `S` is `Elem` (closed form) plus a **finite** double sum `Σ_{a ≤ Y} Σ_{n ≤ M}` up to an
explicit error; what remains of `hS` is the B-process evaluation of that finite sum.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Real Finset

/-- The elementary (non-oscillatory) part of `S` for the box spline. -/
noncomputable def elemBox (h : ℝ) (r : ℕ) (N : ℝ) (Y : ℕ) : ℝ :=
  (N ^ 2 + r * h ^ 2 / 3) / 2 * harm Y - N * (Y : ℝ) / 2 + (Y : ℝ) * ((Y : ℝ) + 1) / 24

/-- **`S` for the box spline.**  For `r h ≤ N` and `N + r h ≤ X`. -/
theorem smoothS_boxSpline {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) (hN : (r : ℝ) * h ≤ N)
    (Y X : ℕ) (hX : N + r * h ≤ (X : ℝ)) :
    smoothS (boxSpline h r) N Y X = elemBox h r N Y + oscS (boxSpline h r) N Y := by
  rw [smoothS_split (compactMeanZero_boxSpline hh r) N hN Y X hX, moment2_boxSpline hh r]
  rfl

/-- The `n`-th term of the inner Fourier sum for column `a`. -/
noncomputable def oscInner (h : ℝ) (r : ℕ) (N a : ℝ) (n : ℕ) : ℝ :=
  1 / (n : ℝ) ^ 2 * (Real.cos (2 * π * n * N / a) * cosM (unifH h) (2 * π * (n / a)) ^ r)

theorem summable_oscInner {h : ℝ} (hh : 0 < h) (r : ℕ) (N a : ℝ) :
    Summable (oscInner h r N a) := by
  haveI : IsProbabilityMeasure (unifH h) := (compactMeanZero_unifH hh).prob
  refine Summable.of_norm_bounded (summable_one_div_nat_pow.mpr one_lt_two) (fun n => ?_)
  have hC : |cosM (unifH h) (2 * π * (n / a))| ^ r ≤ 1 :=
    pow_le_one₀ (abs_nonneg _) (abs_cosM_le_one _ _)
  have hn : 0 ≤ 1 / (n : ℝ) ^ 2 := by positivity
  unfold oscInner
  rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_pow, abs_of_nonneg hn]
  calc 1 / (n : ℝ) ^ 2 * (|Real.cos (2 * π * n * N / a)| * |cosM (unifH h) (2 * π * (n / a))| ^ r)
      ≤ 1 / (n : ℝ) ^ 2 * (1 * 1) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul (Real.abs_cos_le_one _) hC (pow_nonneg (abs_nonneg _) r) zero_le_one) hn
    _ = 1 / (n : ℝ) ^ 2 := by ring

/-- The tail `n > M` of one inner sum. -/
theorem tail_oscInner {h a : ℝ} (hh : 0 < h) (ha : 0 < a) (r : ℕ) (N : ℝ) {M : ℕ}
    (hM : 1 ≤ (M : ℝ)) :
    |∑' k : ℕ, oscInner h r N a (k + (M + 1))| ≤ (a / (2 * π * h * M)) ^ r * (1 / (M : ℝ)) := by
  have hfun : (fun k : ℕ => oscInner h r N a (k + (M + 1)))
      = fun k : ℕ => 1 / ((k : ℝ) + M + 1) ^ 2
          * (Real.cos (2 * π * ((k : ℝ) + M + 1) * N / a)
            * cosM (unifH h) (2 * π * (((k : ℝ) + M + 1) / a)) ^ r) := by
    funext k
    unfold oscInner
    rw [show ((k + (M + 1) : ℕ) : ℝ) = (k : ℝ) + M + 1 by push_cast; ring]
  rw [hfun]
  exact box_tail_le hh ha hM r (fun k : ℕ => 2 * π * ((k : ℝ) + M + 1) * N / a)

/-- Truncating one inner sum at `n ≤ M`. -/
theorem inner_trunc {h a : ℝ} (hh : 0 < h) (ha : 0 < a) (r : ℕ) (N : ℝ) {M : ℕ}
    (hM : 1 ≤ (M : ℝ)) :
    |(∑' n : ℕ, oscInner h r N a n) - ∑ n ∈ range (M + 1), oscInner h r N a n|
      ≤ (a / (2 * π * h * M)) ^ r * (1 / (M : ℝ)) := by
  rw [← (summable_oscInner hh r N a).sum_add_tsum_nat_add (M + 1), add_sub_cancel_left]
  exact tail_oscInner hh ha r N hM

/-- The truncated oscillatory part `−(2π²)⁻¹ Σ_{a ≤ Y} a Σ_{n ≤ M} …`. -/
noncomputable def oscTrunc (h : ℝ) (r : ℕ) (N : ℝ) (Y M : ℕ) : ℝ :=
  -(1 / (2 * π ^ 2)) * ∑ a ∈ Ioc 0 Y, (a : ℝ) * ∑ n ∈ range (M + 1), oscInner h r N a n

/-- **Truncation of `Osc`.**  For `r h ≤ N` and `M ≥ 1`:
`|Osc − oscTrunc M| ≤ (2π²)⁻¹ Σ_{a ≤ Y} a · (a/(2πhM))^r / M`. -/
theorem oscS_box_trunc {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) (hN : (r : ℝ) * h ≤ N) (Y : ℕ)
    {M : ℕ} (hM : 1 ≤ (M : ℝ)) :
    |oscS (boxSpline h r) N Y - oscTrunc h r N Y M|
      ≤ 1 / (2 * π ^ 2)
        * ∑ a ∈ Ioc 0 Y, (a : ℝ) * ((a / (2 * π * h * M)) ^ r * (1 / (M : ℝ))) := by
  have hc : 0 < 1 / (2 * π ^ 2) := by
    have := Real.pi_pos
    positivity
  have key : ∀ a ∈ Ioc 0 Y,
      |(a : ℝ) * (∑' n : ℕ, oscInner h r N a n)
          - (a : ℝ) * ∑ n ∈ range (M + 1), oscInner h r N a n|
        ≤ (a : ℝ) * ((a / (2 * π * h * M)) ^ r * (1 / (M : ℝ))) := by
    intro a ha
    have ha0 : (0 : ℝ) < a := by
      have := (Finset.mem_Ioc.mp ha).1
      exact_mod_cast this
    rw [← mul_sub, abs_mul, abs_of_pos ha0]
    exact mul_le_mul_of_nonneg_left (inner_trunc hh ha0 r N hM) ha0.le
  have hosc : oscS (boxSpline h r) N Y
      = -(1 / (2 * π ^ 2)) * ∑ a ∈ Ioc 0 Y, (a : ℝ) * ∑' n : ℕ, oscInner h r N a n :=
    oscS_boxSpline hh r N hN Y
  rw [hosc]
  unfold oscTrunc
  rw [← mul_sub, ← Finset.sum_sub_distrib, abs_mul, abs_neg, abs_of_pos hc]
  exact mul_le_mul_of_nonneg_left
    ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum key)) hc.le

/-- **`S` up to the truncation error.**  `S = elemBox + oscTrunc M + O(tail)`. -/
theorem smoothS_box_approx {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) (hN : (r : ℝ) * h ≤ N)
    (Y X : ℕ) (hX : N + r * h ≤ (X : ℝ)) {M : ℕ} (hM : 1 ≤ (M : ℝ)) :
    |smoothS (boxSpline h r) N Y X - (elemBox h r N Y + oscTrunc h r N Y M)|
      ≤ 1 / (2 * π ^ 2)
        * ∑ a ∈ Ioc 0 Y, (a : ℝ) * ((a / (2 * π * h * M)) ^ r * (1 / (M : ℝ))) := by
  rw [smoothS_boxSpline hh r N hN Y X hX,
    show elemBox h r N Y + oscS (boxSpline h r) N Y - (elemBox h r N Y + oscTrunc h r N Y M)
      = oscS (boxSpline h r) N Y - oscTrunc h r N Y M by ring]
  exact oscS_box_trunc hh r N hN Y hM

end ThreeTen
end DirichletDivisor
