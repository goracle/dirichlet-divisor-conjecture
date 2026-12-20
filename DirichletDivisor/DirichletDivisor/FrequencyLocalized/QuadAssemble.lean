module

public import DirichletDivisor.FrequencyLocalized.LinearPhaseMoments

@[expose] public section

set_option linter.style.whitespace false

/-!
# Assembling Hiary Lemma 5.5 / 5.6 for the quadratic phase (WP C6)

`∫₀^b e(αx - βx²) dx` is split at a point `a ≤ b` with `α < 2βa` (no stationary point to the
right of `a`).  The tail `∫_a^b` is bounded by the first-derivative estimate
`quad_interval_le`; the head `∫₀^a` is bounded either by the large-`β` Gaussian estimate
`quad_zero_le` or by the small-`β` Taylor/Airy estimate `quad_small_beta_explicit`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Large-`β` head bound in terms of the endpoint `a`. -/
theorem quad_zero_le (α β a : ℝ) (hβ : 0 < β) (ha : 0 < a) (hα : α < 2 * β * a) :
    ‖∫ x in (0 : ℝ)..a, quadPhase α β (x : ℂ)‖ ≤
      Real.exp (2 * Real.pi * β * (Real.pi * Real.sqrt 2 * α / (4 * Real.pi * β)) ^ 2) *
          Real.sqrt (Real.pi / (2 * Real.pi * β)) +
        1 / (2 * Real.pi * (2 * β * a - α)) := by
  have hs : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hK : (a * Real.sqrt 2) * (Real.sqrt 2 / 2) = a := by
    calc (a * Real.sqrt 2) * (Real.sqrt 2 / 2)
        = a * (Real.sqrt 2 * Real.sqrt 2) / 2 := by ring
      _ = a := by rw [h2]; ring
  have hR : 0 < a * Real.sqrt 2 := mul_pos ha hs
  have h := quad_integral_le α β (a * Real.sqrt 2) hβ hR (by rw [hK]; exact hα)
  rw [hK] at h
  exact h

/-- Split at `a`: head plus first-derivative tail. -/
theorem quad_split_le (α β a b : ℝ) (hβ : 0 < β) (hab : a ≤ b) (hα : α < 2 * β * a) :
    ‖∫ x in (0 : ℝ)..b, quadPhase α β (x : ℂ)‖ ≤
      ‖∫ x in (0 : ℝ)..a, quadPhase α β (x : ℂ)‖ +
        (1 / (Real.sqrt 2 * Real.pi * (2 * β * a - α)) +
          1 / (2 * Real.pi * (2 * β * a - α))) := by
  have hc : Continuous fun x : ℝ => quadPhase α β (x : ℂ) :=
    (quadPhase_differentiable α β).continuous.comp Complex.continuous_ofReal
  rw [← intervalIntegral.integral_add_adjacent_intervals (hc.intervalIntegrable 0 a)
    (hc.intervalIntegrable a b)]
  exact (norm_add_le _ _).trans (add_le_add_left (quad_interval_le α β a b hβ hab hα) _)

/-- **Lemma 5.5 / 5.6, large `β` assembled.** -/
theorem quad_large_beta_assembled (α β a b : ℝ) (hβ : 0 < β) (ha : 0 < a) (hab : a ≤ b)
    (hα : α < 2 * β * a) :
    ‖∫ x in (0 : ℝ)..b, quadPhase α β (x : ℂ)‖ ≤
      (Real.exp (2 * Real.pi * β * (Real.pi * Real.sqrt 2 * α / (4 * Real.pi * β)) ^ 2) *
          Real.sqrt (Real.pi / (2 * Real.pi * β)) +
        1 / (2 * Real.pi * (2 * β * a - α))) +
      (1 / (Real.sqrt 2 * Real.pi * (2 * β * a - α)) +
        1 / (2 * Real.pi * (2 * β * a - α))) :=
  (quad_split_le α β a b hβ hab hα).trans
    (add_le_add_right (quad_zero_le α β a hβ ha hα) _)

/-- **Lemma 5.5 / 5.6, small `β` assembled.** -/
theorem quad_small_beta_assembled (α β a b c : ℝ) (n : ℕ) (hn : 0 < n) (hα0 : α ≠ 0)
    (hβ : 0 < β) (ha : 0 ≤ a) (hab : a ≤ b) (hα : α < 2 * β * a)
    (hz : 2 * Real.pi * β * a ^ 2 ≤ 1) (hc : c = (2 * Real.pi * |α|)⁻¹) :
    ‖∫ x in (0 : ℝ)..b, quadPhase α β (x : ℂ)‖ ≤
      (∑ m ∈ Finset.range n, ((2 * Real.pi * β) ^ m / (m.factorial : ℝ)) *
          (2 * (((2 * m + 1).factorial : ℕ) : ℝ) * c * (max a c) ^ (2 * m)) +
        a * ((2 * Real.pi * β * a ^ 2) ^ n * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹))) +
      (1 / (Real.sqrt 2 * Real.pi * (2 * β * a - α)) +
        1 / (2 * Real.pi * (2 * β * a - α))) :=
  (quad_split_le α β a b hβ hab hα).trans
    (add_le_add_right
      (quad_small_beta_explicit α β a c n hn hα0 hβ.le ha hz hc) _)

end ThreeTen
end DirichletDivisor
