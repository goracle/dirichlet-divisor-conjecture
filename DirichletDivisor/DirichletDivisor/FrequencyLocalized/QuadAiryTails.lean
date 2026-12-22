module

public import DirichletDivisor.FrequencyLocalized.QuadAiryNoSaddle
public import DirichletDivisor.FrequencyLocalized.QuadAirySaddleBridge

@[expose] public section

set_option linter.style.whitespace false

/-!
# Tails of the (5.27) integral away from the saddle

At the saddle `y0` (`3 c y0 + η₄ = -s`, `φ'(y0) = 0`, `s > 0`) the phase derivative factors as
`φ'(y) = (y - y0)(3c(y - y0) - 2s)` and `φ''(y) = 6c(y - y0) - 2s`.  On `|y - y0| ≤ U` with
`3|c|U ≤ s` one has `φ'' ≤ 0` and `|φ'| ≥ s |y - y0|`, so for `δ ≤ |y - y0| ≤ U` the first-derivative
test gives `‖∫‖ ≤ 2 (·)^j · 3/(2π s δ)` on each tail.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem airy_phase_deriv_factor (c η4 η3 y0 s : ℝ) (hp : 3 * c * y0 + η4 = -s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (y : ℝ) :
    3 * c * y ^ 2 + 2 * η4 * y + η3 = (y - y0) * (3 * c * (y - y0) - 2 * s) := by
  have hη4 : η4 = -s - 3 * c * y0 := by linarith
  have hη3 : η3 = -(3 * c * y0 ^ 2) - 2 * η4 * y0 := by linarith
  rw [hη3, hη4]
  ring

theorem airy_phase_curv_factor (c η4 y0 s : ℝ) (hp : 3 * c * y0 + η4 = -s) (y : ℝ) :
    6 * c * y + 2 * η4 = 6 * c * (y - y0) - 2 * s := by
  have hη4 : η4 = -s - 3 * c * y0 := by linarith
  rw [hη4]
  ring

theorem airy_tail_right (c η4 η3 η0 y0 s δ U : ℝ) (j : ℕ) (hp : 3 * c * y0 + η4 = -s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (hs : 0 < s) (hδ : 0 < δ) (hδU : δ ≤ U)
    (hcU : 3 * |c| * U ≤ s) (ha : 0 ≤ y0 + δ) :
    ‖∫ y in (y0 + δ)..(y0 + U), airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * (y0 + U) ^ j * (3 / (2 * Real.pi * (s * δ))) := by
  have hU : 0 ≤ U := hδ.le.trans hδU
  have key : ∀ x ∈ Set.Icc (y0 + δ) (y0 + U), δ ≤ x - y0 ∧ x - y0 ≤ U ∧
      3 * c * (x - y0) ≤ s := by
    intro x hx
    have h1 : δ ≤ x - y0 := by linarith [hx.1]
    have h2 : x - y0 ≤ U := by linarith [hx.2]
    have h0 : 0 ≤ x - y0 := by linarith
    have h3 : c * (x - y0) ≤ |c| * (x - y0) :=
      mul_le_mul_of_nonneg_right (le_abs_self c) h0
    have h4 : 3 * |c| * (x - y0) ≤ 3 * |c| * U :=
      mul_le_mul_of_nonneg_left h2 (by positivity)
    exact ⟨h1, h2, by nlinarith⟩
  refine airy_no_saddle_bound_two c η4 η3 η0 (y0 + δ) (y0 + U) (s * δ) j (by linarith) ha
    (mul_pos hs hδ) (Or.inr ?_) (Or.inr ?_)
  · intro x hx
    obtain ⟨h1, h2, h3⟩ := key x hx
    rw [airy_phase_deriv_factor c η4 η3 y0 s hp hq x]
    have h5 : (x - y0) * (3 * c * (x - y0) - 2 * s) ≤ (x - y0) * (-s) :=
      mul_le_mul_of_nonneg_left (by linarith) (by linarith)
    nlinarith [mul_le_mul_of_nonneg_left h1 hs.le]
  · intro x hx
    obtain ⟨h1, h2, h3⟩ := key x hx
    rw [airy_phase_curv_factor c η4 y0 s hp x]
    linarith

theorem airy_tail_left (c η4 η3 η0 y0 s δ U : ℝ) (j : ℕ) (hp : 3 * c * y0 + η4 = -s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (hs : 0 < s) (hδ : 0 < δ) (hδU : δ ≤ U)
    (hcU : 3 * |c| * U ≤ s) (ha : 0 ≤ y0 - U) :
    ‖∫ y in (y0 - U)..(y0 - δ), airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * (y0 - δ) ^ j * (3 / (2 * Real.pi * (s * δ))) := by
  have hU : 0 ≤ U := hδ.le.trans hδU
  have key : ∀ x ∈ Set.Icc (y0 - U) (y0 - δ), x - y0 ≤ -δ ∧ -U ≤ x - y0 ∧
      3 * c * (x - y0) ≤ s := by
    intro x hx
    have h1 : x - y0 ≤ -δ := by linarith [hx.2]
    have h2 : -U ≤ x - y0 := by linarith [hx.1]
    have h0 : 0 ≤ -(x - y0) := by linarith
    have h3 : c * (-(x - y0)) ≥ -(|c| * (-(x - y0))) := by
      have := mul_le_mul_of_nonneg_right (neg_abs_le c) h0
      linarith
    have h4 : 3 * |c| * (-(x - y0)) ≤ 3 * |c| * U :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    have h6 : c * (x - y0) ≤ |c| * (-(x - y0)) := by
      have := mul_le_mul_of_nonneg_right (le_abs_self (-c)) h0
      nlinarith [abs_neg c]
    exact ⟨h1, h2, by nlinarith⟩
  refine airy_no_saddle_bound_two c η4 η3 η0 (y0 - U) (y0 - δ) (s * δ) j (by linarith) ha
    (mul_pos hs hδ) (Or.inl ?_) (Or.inr ?_)
  · intro x hx
    obtain ⟨h1, h2, h3⟩ := key x hx
    rw [airy_phase_deriv_factor c η4 η3 y0 s hp hq x]
    have hf : 3 * c * (x - y0) - 2 * s ≤ -s := by linarith
    nlinarith [mul_nonneg (by linarith : 0 ≤ -(x - y0) - δ) (by linarith : 0 ≤ -(3 * c * (x - y0) - 2 * s) - s)]
  · intro x hx
    obtain ⟨h1, h2, h3⟩ := key x hx
    rw [airy_phase_curv_factor c η4 y0 s hp x]
    linarith

end ThreeTen
end DirichletDivisor
