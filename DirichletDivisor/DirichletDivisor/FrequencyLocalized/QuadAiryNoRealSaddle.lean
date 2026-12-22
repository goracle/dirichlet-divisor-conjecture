module

public import DirichletDivisor.FrequencyLocalized.QuadAiryNoSaddle

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

open scoped Real

/-- **No real saddle (disc < 0).** If `η4² < 3 c η3` and `c ≠ 0`, then `φ'` has constant sign with
`|φ'| ≥ (3cη3 − η4²)/(3|c|)` everywhere; on any interval where `φ''` has constant sign the integral
of `airyPhaseTerm` is bounded by `2 b^j · 3/(2π lam)`. -/
theorem airy_no_real_saddle_bound (c η4 η3 η0 a b : ℝ) (j : ℕ) (hab : a ≤ b) (ha : 0 ≤ a)
    (hc : c ≠ 0) (hD : η4 ^ 2 < 3 * c * η3)
    (hmono : (∀ x ∈ Set.Icc a b, 0 ≤ 6 * c * x + 2 * η4) ∨
      (∀ x ∈ Set.Icc a b, 6 * c * x + 2 * η4 ≤ 0)) :
    ‖∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * b ^ j * (3 / (2 * Real.pi * ((3 * c * η3 - η4 ^ 2) / (3 * |c|)))) := by
  have hD0 : 0 < 3 * c * η3 - η4 ^ 2 := by linarith
  have hcpos : 0 < |c| := abs_pos.2 hc
  have hlam : 0 < (3 * c * η3 - η4 ^ 2) / (3 * |c|) := by positivity
  apply airy_no_saddle_bound_two c η4 η3 η0 a b _ j hab ha hlam _ hmono
  rcases lt_or_gt_of_ne hc with hneg | hpos
  · right
    intro x _
    have habs : |c| = -c := abs_of_neg hneg
    have hden : 3 * c < 0 := mul_neg_of_pos_of_neg (by norm_num : 0 < (3 : ℝ)) hneg
    have htarget : -((3 * c * η3 - η4 ^ 2) / (3 * -c)) =
        (3 * c * η3 - η4 ^ 2) / (3 * c) := by
      rw [show 3 * -c = -(3 * c) by ring]
      field_simp
      <;> ring
    rw [habs, htarget]
    apply (le_div_iff_of_neg hden).2
    nlinarith [sq_nonneg (3 * c * x + η4)]
  · left
    intro x _
    have habs : |c| = c := abs_of_pos hpos
    rw [habs, div_le_iff₀ (by linarith)]
    nlinarith [sq_nonneg (3 * c * x + η4)]

end ThreeTen
end DirichletDivisor
