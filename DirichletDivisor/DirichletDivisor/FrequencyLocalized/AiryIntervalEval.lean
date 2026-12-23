module

public import DirichletDivisor.FrequencyLocalized.QuadAiryNoRealSaddle
public import DirichletDivisor.FrequencyLocalized.QuadAirySaddleBridge
public import DirichletDivisor.FrequencyLocalized.QuadAiryDoubleRoot

@[expose] public section

set_option linter.style.whitespace false

/-!
# Dispatcher for the Airy integral `(5.27)` on an arbitrary interval

Case `η4² < 3 c η3` (no real saddle): the integral over any `[a,b] ⊂ [0,∞)` is
`O(M^j / λ)` with `λ = (3cη3 - η4²)/(3|c|)` and `M = max(-η4/(3c), b)`.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

/-- Sign of the phase curvature `6cx + 2η4` is constant on one side of the inflection point. -/
theorem airy_curv_sign_right (c η4 a b : ℝ) (hc : c ≠ 0) (ham : -η4 / (3 * c) ≤ a) :
    (∀ x ∈ Set.Icc a b, 0 ≤ 6 * c * x + 2 * η4) ∨
      (∀ x ∈ Set.Icc a b, 6 * c * x + 2 * η4 ≤ 0) := by
  have hη : η4 = -(3 * c * (-η4 / (3 * c))) := by field_simp
  have hcurv : ∀ x : ℝ, 6 * c * x + 2 * η4 = 6 * c * (x - (-η4 / (3 * c))) := fun x => by
    nth_rewrite 1 [hη]; ring
  rcases lt_or_gt_of_ne hc with hn | hp
  · right
    intro x hx
    rw [hcurv]
    have : 0 ≤ x - (-η4 / (3 * c)) := sub_nonneg.mpr (ham.trans hx.1)
    nlinarith
  · left
    intro x hx
    rw [hcurv]
    have : 0 ≤ x - (-η4 / (3 * c)) := sub_nonneg.mpr (ham.trans hx.1)
    nlinarith

theorem airy_curv_sign_left (c η4 a b : ℝ) (hc : c ≠ 0) (hmb : b ≤ -η4 / (3 * c)) :
    (∀ x ∈ Set.Icc a b, 0 ≤ 6 * c * x + 2 * η4) ∨
      (∀ x ∈ Set.Icc a b, 6 * c * x + 2 * η4 ≤ 0) := by
  have hη : η4 = -(3 * c * (-η4 / (3 * c))) := by field_simp
  have hcurv : ∀ x : ℝ, 6 * c * x + 2 * η4 = 6 * c * (x - (-η4 / (3 * c))) := fun x => by
    nth_rewrite 1 [hη]; ring
  rcases lt_or_gt_of_ne hc with hn | hp
  · left
    intro x hx
    rw [hcurv]
    have : x - (-η4 / (3 * c)) ≤ 0 := sub_nonpos.mpr (hx.2.trans hmb)
    nlinarith
  · right
    intro x hx
    rw [hcurv]
    have : x - (-η4 / (3 * c)) ≤ 0 := sub_nonpos.mpr (hx.2.trans hmb)
    nlinarith

/-- **No real saddle, any interval.** -/
theorem airy_no_saddle_any (c η4 η3 η0 a b : ℝ) (j : ℕ) (hab : a ≤ b) (ha : 0 ≤ a)
    (hc : c ≠ 0) (hD : η4 ^ 2 < 3 * c * η3) :
    ‖∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      4 * (max (-η4 / (3 * c)) b) ^ j *
        (3 / (2 * Real.pi * ((3 * c * η3 - η4 ^ 2) / (3 * |c|)))) := by
  set m := -η4 / (3 * c) with hm
  set Kc := 3 / (2 * Real.pi * ((3 * c * η3 - η4 ^ 2) / (3 * |c|))) with hKc
  have hD0 : 0 < 3 * c * η3 - η4 ^ 2 := by linarith
  have hKpos : 0 ≤ Kc := by
    rw [hKc]
    have : 0 < |c| := abs_pos.2 hc
    positivity
  have hb0 : 0 ≤ b := ha.trans hab
  have hbM : b ≤ max m b := le_max_right _ _
  have hbpow : b ^ j ≤ (max m b) ^ j := pow_le_pow_left₀ hb0 hbM j
  rcases le_total b m with h1 | h1
  · have := airy_no_real_saddle_bound c η4 η3 η0 a b j hab ha hc hD
      (airy_curv_sign_left c η4 a b hc h1)
    calc _ ≤ 2 * b ^ j * Kc := this
      _ ≤ 4 * (max m b) ^ j * Kc := by nlinarith [pow_nonneg hb0 j]
  · rcases le_total m a with h2 | h2
    · have := airy_no_real_saddle_bound c η4 η3 η0 a b j hab ha hc hD
        (airy_curv_sign_right c η4 a b hc h2)
      calc _ ≤ 2 * b ^ j * Kc := this
        _ ≤ 4 * (max m b) ^ j * Kc := by nlinarith [pow_nonneg hb0 j]
    · have := airy_no_real_saddle_bound_cut c η4 η3 η0 a b j ha hc hD h2 h1
      have hm0 : 0 ≤ m := ha.trans h2
      have hmpow : m ^ j ≤ (max m b) ^ j := pow_le_pow_left₀ hm0 (le_max_left _ _) j
      calc _ ≤ 2 * m ^ j * Kc + 2 * b ^ j * Kc := this
        _ ≤ 4 * (max m b) ^ j * Kc := by nlinarith [pow_nonneg hb0 j, pow_nonneg hm0 j]


/-- **Double root, interval left of the window.** -/
theorem airy_dr_left_of_window (c η4 η3 η0 m δ a b : ℝ) (j : ℕ) (hc : c ≠ 0)
    (hη4 : η4 = -(3 * c * m)) (hη3 : η3 = 3 * c * m ^ 2) (hδ : 0 < δ)
    (ha : 0 ≤ a) (hab : a ≤ b) (hbm : b ≤ m - δ) :
    ‖∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      4 * (m - δ) ^ j * (3 / (2 * Real.pi * (3 * |c| * δ ^ 2))) := by
  have hcont := airyPhaseTerm_continuous c η4 η3 η0 j
  have hI : ∀ x y : ℝ, IntervalIntegrable (airyPhaseTerm c η4 η3 η0 j) MeasureTheory.volume x y :=
    fun x y => hcont.intervalIntegrable x y
  have hs := intervalIntegral.integral_add_adjacent_intervals (hI a b) (hI b (m - δ))
  have h1 := airy_dr_tail_left c η4 η3 η0 m δ a j hc hη4 hη3 hδ (hab.trans hbm) ha
  have h2 := airy_dr_tail_left c η4 η3 η0 m δ b j hc hη4 hη3 hδ hbm (ha.trans hab)
  have hb0 : 0 ≤ b := ha.trans hab
  have hp : b ^ j ≤ (m - δ) ^ j := pow_le_pow_left₀ hb0 hbm j
  have heq : (∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y) =
      (∫ y in a..(m - δ), airyPhaseTerm c η4 η3 η0 j y) -
        ∫ y in b..(m - δ), airyPhaseTerm c η4 η3 η0 j y := by
    rw [← hs]; ring
  rw [heq]
  refine (norm_sub_le _ _).trans ?_
  have hK : 0 ≤ 3 / (2 * Real.pi * (3 * |c| * δ ^ 2)) := by
    have : 0 < |c| := abs_pos.2 hc
    positivity
  linarith

/-- **Double root, interval right of the window.** -/
theorem airy_dr_right_of_window (c η4 η3 η0 m δ a b : ℝ) (j : ℕ) (hc : c ≠ 0)
    (hη4 : η4 = -(3 * c * m)) (hη3 : η3 = 3 * c * m ^ 2) (hδ : 0 < δ)
    (hab : a ≤ b) (hma : m + δ ≤ a) (hq : 0 ≤ m + δ) :
    ‖∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      4 * b ^ j * (3 / (2 * Real.pi * (3 * |c| * δ ^ 2))) := by
  have hcont := airyPhaseTerm_continuous c η4 η3 η0 j
  have hI : ∀ x y : ℝ, IntervalIntegrable (airyPhaseTerm c η4 η3 η0 j) MeasureTheory.volume x y :=
    fun x y => hcont.intervalIntegrable x y
  have hs := intervalIntegral.integral_add_adjacent_intervals (hI (m + δ) a) (hI a b)
  have ha : 0 ≤ a := hq.trans hma
  have h1 := airy_dr_tail_right c η4 η3 η0 m δ a j hc hη4 hη3 hδ hma hq
  have h2 := airy_dr_tail_right c η4 η3 η0 m δ b j hc hη4 hη3 hδ (hma.trans hab) hq
  have hb0 : 0 ≤ b := ha.trans hab
  have hp : a ^ j ≤ b ^ j := pow_le_pow_left₀ ha hab j
  have heq : (∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y) =
      (∫ y in (m + δ)..b, airyPhaseTerm c η4 η3 η0 j y) -
        ∫ y in (m + δ)..a, airyPhaseTerm c η4 η3 η0 j y := by
    rw [← hs]; ring
  rw [heq]
  refine (norm_sub_le _ _).trans ?_
  have hK : 0 ≤ 3 / (2 * Real.pi * (3 * |c| * δ ^ 2)) := by
    have : 0 < |c| := abs_pos.2 hc
    positivity
  nlinarith [mul_le_mul_of_nonneg_right hp hK]

end ThreeTen
end DirichletDivisor
