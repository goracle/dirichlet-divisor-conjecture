module

public import DirichletDivisor.FrequencyLocalized.QuadOuterLeading

@[expose] public section

set_option linter.style.whitespace false

/-!
# Leading-term replacement on an outer `y`-piece with `α - θy ≥ g > 0`

On such a piece `V(a,β)`, `a = α - θy`, is replaced by `2 e(a²/(4β)) F∞ - 1/(2πi a)`.  The first
summand is `2F∞` times an Airy-type phase (after multiplying by `y^j e(c y³)`), which is the
integral (5.27) of Hiary's paper.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

/-- Leading term of `V(α - θ y, β)` for `α - θ y > 0`. -/
noncomputable def quadLeadingTermPos (α β θ : ℝ) (y : ℝ) : ℂ :=
  2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β -
    1 / (2 * (Real.pi : ℂ) * Complex.I * (((α - θ * y : ℝ)) : ℂ))

theorem quadLeadingTermPos_continuousOn (α β θ a b g : ℝ) (hg : 0 < g)
    (hgap : ∀ y ∈ Set.uIcc a b, g ≤ α - θ * y) :
    ContinuousOn (quadLeadingTermPos α β θ) (Set.uIcc a b) := by
  unfold quadLeadingTermPos
  refine ContinuousOn.sub (by fun_prop) (continuousOn_const.div (by fun_prop) fun y hy => ?_)
  have h := hgap y hy
  have hne : (α - θ * y : ℝ) ≠ 0 := by linarith
  have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_pos.ne'
  have hne' : (((α - θ * y : ℝ)) : ℂ) ≠ 0 := by exact_mod_cast hne
  exact mul_ne_zero (mul_ne_zero (mul_ne_zero (by norm_num) hπ) Complex.I_ne_zero) hne'

/-- **Leading-term replacement on an outer piece, positive side.** -/
theorem quadOuter_leadingPos_replace (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b g : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) (hg : 0 < g)
    (hgap : ∀ y ∈ Set.uIcc a b, g ≤ α - θ * y) :
    ‖(∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadLeadingTermPos α β θ y‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) * (b - a) := by
  have hfac : Continuous fun y : ℝ =>
      ((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3)) := by
    fun_prop
  have hV : Continuous fun y : ℝ => quadHalfLineValue (α - θ * y) β :=
    (quadHalfLineValue_continuous β).comp (by fun_prop)
  have hL := quadLeadingTermPos_continuousOn α β θ a b g hg hgap
  have hI1 : IntervalIntegrable (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
        quadHalfLineValue (α - θ * y) β) MeasureTheory.volume a b :=
    (hfac.mul hV).intervalIntegrable a b
  have hI2 : IntervalIntegrable (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
        quadLeadingTermPos α β θ y) MeasureTheory.volume a b :=
    (hfac.continuousOn.mul hL).intervalIntegrable
  rw [← intervalIntegral.integral_sub hI1 hI2]
  have hpt : ∀ y ∈ Set.uIoc a b,
      ‖(((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          quadHalfLineValue (α - θ * y) β -
        (((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          quadLeadingTermPos α β θ y‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) := by
    intro y hy
    rw [Set.uIoc_of_le hab] at hy
    have hy0 : 0 < y := lt_of_le_of_lt ha hy.1
    have hyK : y ≤ K := hy.2.trans hbK
    have hyU : y ∈ Set.uIcc a b := by
      rw [Set.uIcc_of_le hab]; exact ⟨hy.1.le, hy.2⟩
    have hA := hgap y hyU
    have hpos : 0 < α - θ * y := by linarith
    have hfirst := quadHalfLineValue_pos_first_order (α - θ * y) β hβ hpos
    rw [← mul_sub, norm_mul]
    have hn1 : ‖((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))‖ ≤ K ^ j := by
      rw [norm_mul, quadOuter_cubic_phase_norm, mul_one, norm_pow, Complex.norm_real,
        Real.norm_eq_abs, abs_of_pos hy0]
      exact pow_le_pow_left₀ hy0.le hyK j
    have hs : g / (2 * β) ≤ (α - θ * y) / (2 * β) :=
      div_le_div_of_nonneg_right hA (by positivity)
    have hs3 : (g / (2 * β)) ^ 3 ≤ ((α - θ * y) / (2 * β)) ^ 3 :=
      pow_le_pow_left₀ (by positivity) hs 3
    have hbound : 2 * (1 / (4 * Real.pi * β) ^ 2) / ((α - θ * y) / (2 * β)) ^ 3 ≤
        2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3 :=
      div_le_div_of_nonneg_left (by positivity) (by positivity) hs3
    have h2 : ‖quadHalfLineValue (α - θ * y) β - quadLeadingTermPos α β θ y‖ ≤
        2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3 := by
      unfold quadLeadingTermPos
      exact hfirst.trans hbound
    exact mul_le_mul hn1 h2 (norm_nonneg _) (by positivity)
  have := intervalIntegral.norm_integral_le_of_norm_le_const hpt
  rw [abs_of_nonneg (by linarith)] at this
  linarith [this]

end ThreeTen
end DirichletDivisor
