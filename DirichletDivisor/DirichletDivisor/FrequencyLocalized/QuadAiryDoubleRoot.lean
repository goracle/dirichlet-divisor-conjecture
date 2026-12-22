module

public import DirichletDivisor.FrequencyLocalized.QuadAiryNoSaddle

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

open scoped Real

theorem airyPhaseTerm_norm (c η4 η3 η0 : ℝ) (j : ℕ) (y : ℝ) :
    ‖airyPhaseTerm c η4 η3 η0 j y‖ = |y| ^ j := by
  unfold airyPhaseTerm
  have h : 2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * (y : ℂ) ^ 3 + (η4 : ℂ) * (y : ℂ) ^ 2 + (η3 : ℂ) * (y : ℂ) + (η0 : ℂ)) =
      ((2 * Real.pi * (c * y ^ 3 + η4 * y ^ 2 + η3 * y + η0) : ℝ) : ℂ) * Complex.I := by
    push_cast
    ring
  rw [norm_mul, norm_pow, Complex.norm_real, h, Complex.norm_exp_ofReal_mul_I, mul_one,
    Real.norm_eq_abs]

/-- Trivial bound on a short interval. -/
theorem airy_trivial_bound (c η4 η3 η0 a b : ℝ) (j : ℕ) (hab : a ≤ b) (ha : 0 ≤ a) :
    ‖∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤ b ^ j * (b - a) := by
  have h := intervalIntegral.norm_integral_le_of_norm_le_const (a := a) (b := b)
    (f := airyPhaseTerm c η4 η3 η0 j) (C := b ^ j) (by
      intro y hy
      rw [Set.uIoc_of_le hab] at hy
      rw [airyPhaseTerm_norm, abs_of_nonneg (ha.trans hy.1.le)]
      exact pow_le_pow_left₀ (ha.trans hy.1.le) hy.2 j)
  rwa [abs_of_nonneg (sub_nonneg.2 hab)] at h

/-- **Double root, right tail.** `φ' = 3c (y-m)²`, `φ'' = 6c(y-m)`. -/
theorem airy_dr_tail_right (c η4 η3 η0 m δ b : ℝ) (j : ℕ) (hc : c ≠ 0)
    (hη4 : η4 = -(3 * c * m)) (hη3 : η3 = 3 * c * m ^ 2) (hδ : 0 < δ) (hb : m + δ ≤ b)
    (ha : 0 ≤ m + δ) :
    ‖∫ y in (m + δ)..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * b ^ j * (3 / (2 * Real.pi * (3 * |c| * δ ^ 2))) := by
  have hcp : 0 < |c| := abs_pos.2 hc
  have hlam : 0 < 3 * |c| * δ ^ 2 := by positivity
  apply airy_no_saddle_bound_two c η4 η3 η0 (m + δ) b _ j hb ha hlam
  · have hd : ∀ x : ℝ, 3 * c * x ^ 2 + 2 * η4 * x + η3 = 3 * c * (x - m) ^ 2 := fun x => by
      rw [hη4, hη3]; ring
    rcases lt_or_gt_of_ne hc with hn | hp
    · right
      intro x hx
      rw [hd, abs_of_neg hn]
      nlinarith [pow_le_pow_left₀ hδ.le (by linarith [hx.1] : δ ≤ x - m) 2]
    · left
      intro x hx
      rw [hd, abs_of_pos hp]
      nlinarith [pow_le_pow_left₀ hδ.le (by linarith [hx.1] : δ ≤ x - m) 2]
  · have hd : ∀ x : ℝ, 6 * c * x + 2 * η4 = 6 * c * (x - m) := fun x => by rw [hη4]; ring
    rcases lt_or_gt_of_ne hc with hn | hp
    · right; intro x hx; rw [hd]; nlinarith [hx.1]
    · left; intro x hx; rw [hd]; nlinarith [hx.1]

/-- **Double root, left tail.** -/
theorem airy_dr_tail_left (c η4 η3 η0 m δ a : ℝ) (j : ℕ) (hc : c ≠ 0)
    (hη4 : η4 = -(3 * c * m)) (hη3 : η3 = 3 * c * m ^ 2) (hδ : 0 < δ) (hab : a ≤ m - δ)
    (ha : 0 ≤ a) :
    ‖∫ y in a..(m - δ), airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * (m - δ) ^ j * (3 / (2 * Real.pi * (3 * |c| * δ ^ 2))) := by
  have hcp : 0 < |c| := abs_pos.2 hc
  have hlam : 0 < 3 * |c| * δ ^ 2 := by positivity
  apply airy_no_saddle_bound_two c η4 η3 η0 a (m - δ) _ j hab ha hlam
  · have hd : ∀ x : ℝ, 3 * c * x ^ 2 + 2 * η4 * x + η3 = 3 * c * (x - m) ^ 2 := fun x => by
      rw [hη4, hη3]; ring
    rcases lt_or_gt_of_ne hc with hn | hp
    · right
      intro x hx
      rw [hd, abs_of_neg hn]
      nlinarith [pow_le_pow_left₀ hδ.le (by linarith [hx.2] : δ ≤ m - x) 2]
    · left
      intro x hx
      rw [hd, abs_of_pos hp]
      nlinarith [pow_le_pow_left₀ hδ.le (by linarith [hx.2] : δ ≤ m - x) 2]
  · have hd : ∀ x : ℝ, 6 * c * x + 2 * η4 = 6 * c * (x - m) := fun x => by rw [hη4]; ring
    rcases lt_or_gt_of_ne hc with hn | hp
    · left; intro x hx; rw [hd]; nlinarith [hx.2]
    · right; intro x hx; rw [hd]; nlinarith [hx.2]

/-- **Double root, whole interval.** Left tail + trivial middle `[m-δ, m+δ]` + right tail. -/
theorem airy_dr_three_piece (c η4 η3 η0 m δ a b : ℝ) (j : ℕ) (hc : c ≠ 0)
    (hη4 : η4 = -(3 * c * m)) (hη3 : η3 = 3 * c * m ^ 2) (hδ : 0 < δ)
    (ha : 0 ≤ a) (ham : a ≤ m - δ) (hmb : m + δ ≤ b) :
    ‖∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * (m - δ) ^ j * (3 / (2 * Real.pi * (3 * |c| * δ ^ 2))) +
      (m + δ) ^ j * (2 * δ) +
      2 * b ^ j * (3 / (2 * Real.pi * (3 * |c| * δ ^ 2))) := by
  have hcont := airyPhaseTerm_continuous c η4 η3 η0 j
  have hI : ∀ x y : ℝ, IntervalIntegrable (airyPhaseTerm c η4 η3 η0 j) MeasureTheory.volume x y :=
    fun x y => hcont.intervalIntegrable x y
  have s1 := intervalIntegral.integral_add_adjacent_intervals (hI a (m - δ)) (hI (m - δ) (m + δ))
  have s2 := intervalIntegral.integral_add_adjacent_intervals (hI a (m + δ)) (hI (m + δ) b)
  have hm0 : 0 ≤ m - δ := ha.trans ham
  have hA := airy_dr_tail_left c η4 η3 η0 m δ a j hc hη4 hη3 hδ ham ha
  have hM := airy_trivial_bound c η4 η3 η0 (m - δ) (m + δ) j (by linarith) hm0
  have hC := airy_dr_tail_right c η4 η3 η0 m δ b j hc hη4 hη3 hδ hmb (by linarith)
  have htot : (∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y) =
      (∫ y in a..(m - δ), airyPhaseTerm c η4 η3 η0 j y) +
      (∫ y in (m - δ)..(m + δ), airyPhaseTerm c η4 η3 η0 j y) +
      (∫ y in (m + δ)..b, airyPhaseTerm c η4 η3 η0 j y) := by
    rw [← s2, ← s1]
  rw [htot]
  have hw : (m + δ) - (m - δ) = 2 * δ := by ring
  rw [hw] at hM
  calc _ ≤ ‖∫ y in a..(m - δ), airyPhaseTerm c η4 η3 η0 j y +
            ∫ y in (m - δ)..(m + δ), airyPhaseTerm c η4 η3 η0 j y‖ +
          ‖∫ y in (m + δ)..b, airyPhaseTerm c η4 η3 η0 j y‖ := norm_add_le _ _
    _ ≤ (‖∫ y in a..(m - δ), airyPhaseTerm c η4 η3 η0 j y‖ +
          ‖∫ y in (m - δ)..(m + δ), airyPhaseTerm c η4 η3 η0 j y‖) +
          ‖∫ y in (m + δ)..b, airyPhaseTerm c η4 η3 η0 j y‖ := by
        gcongr; exact norm_add_le _ _
    _ ≤ _ := by linarith

end ThreeTen
end DirichletDivisor
