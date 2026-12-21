module

public import DirichletDivisor.FrequencyLocalized.QuadHalfLineAsymp

@[expose] public section

set_option linter.style.whitespace false

/-!
# Leading-term replacement on an outer `y`-piece (Hiary Lemma 5.5, `(α₁ - θy)⁻¹` term)

On a `y`-piece where `α - θy ≤ -g < 0`, the exact half-line value `V(α - θy, β)` is replaced by
its leading term `1/(2πi(θy - α))` at a cost of `K^j (b-a) · 2(4πβ)⁻² / (g/(2β))³`.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

/-- The leading term of the half-line value, as a function of `y`. -/
noncomputable def quadLeadingTerm (α θ : ℝ) (y : ℝ) : ℂ :=
  1 / (2 * (Real.pi : ℂ) * Complex.I * ((-(α - θ * y) : ℝ) : ℂ))

theorem quadOuter_cubic_phase_norm (c y : ℝ) :
    ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))‖ = 1 := by
  rw [show (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3)) =
      (((2 * Real.pi * (c * y ^ 3) : ℝ)) : ℂ) * Complex.I by push_cast; ring]
  exact Complex.norm_exp_ofReal_mul_I _

theorem quadLeadingTerm_continuousOn (α θ a b g : ℝ) (hg : 0 < g)
    (hgap : ∀ y ∈ Set.uIcc a b, α - θ * y ≤ -g) :
    ContinuousOn (quadLeadingTerm α θ) (Set.uIcc a b) := by
  unfold quadLeadingTerm
  refine continuousOn_const.div (by fun_prop) fun y hy => ?_
  have h := hgap y hy
  have hne : (-(α - θ * y) : ℝ) ≠ 0 := by linarith
  have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_pos.ne'
  have hne' : (((-(α - θ * y) : ℝ)) : ℂ) ≠ 0 := by exact_mod_cast hne
  exact mul_ne_zero (mul_ne_zero (mul_ne_zero (by norm_num) hπ) Complex.I_ne_zero) hne'

/-- **Leading-term replacement on an outer piece.** -/
theorem quadOuter_leading_replace (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b g : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) (hg : 0 < g)
    (hgap : ∀ y ∈ Set.uIcc a b, α - θ * y ≤ -g) :
    ‖(∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadLeadingTerm α θ y‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) * (b - a) := by
  have hfac : Continuous fun y : ℝ =>
      ((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3)) := by
    fun_prop
  have hV : Continuous fun y : ℝ => quadHalfLineValue (α - θ * y) β :=
    (quadHalfLineValue_continuous β).comp (by fun_prop)
  have hL := quadLeadingTerm_continuousOn α θ a b g hg hgap
  have hI1 : IntervalIntegrable (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
        quadHalfLineValue (α - θ * y) β) MeasureTheory.volume a b :=
    (hfac.mul hV).intervalIntegrable a b
  have hI2 : IntervalIntegrable (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
        quadLeadingTerm α θ y) MeasureTheory.volume a b :=
    (hfac.continuousOn.mul hL).intervalIntegrable
  rw [← intervalIntegral.integral_sub hI1 hI2]
  have hpt : ∀ y ∈ Set.uIoc a b,
      ‖(((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          quadHalfLineValue (α - θ * y) β -
        (((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          quadLeadingTerm α θ y‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) := by
    intro y hy
    rw [Set.uIoc_of_le hab] at hy
    have hy0 : 0 < y := lt_of_le_of_lt ha hy.1
    have hyK : y ≤ K := hy.2.trans hbK
    have hyU : y ∈ Set.uIcc a b := by
      rw [Set.uIcc_of_le hab]; exact ⟨hy.1.le, hy.2⟩
    have hA := hgap y hyU
    have hneg : α - θ * y < 0 := by linarith
    have hfirst := quadHalfLineValue_neg_first_order (α - θ * y) β hβ hneg
    rw [← mul_sub, norm_mul]
    have hn1 : ‖((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))‖ ≤ K ^ j := by
      rw [norm_mul, quadOuter_cubic_phase_norm, mul_one, norm_pow, Complex.norm_real,
        Real.norm_eq_abs, abs_of_pos hy0]
      exact pow_le_pow_left₀ hy0.le hyK j
    have hs : g / (2 * β) ≤ -(α - θ * y) / (2 * β) :=
      div_le_div_of_nonneg_right (by linarith) (by positivity)
    have hs3 : (g / (2 * β)) ^ 3 ≤ (-(α - θ * y) / (2 * β)) ^ 3 :=
      pow_le_pow_left₀ (by positivity) hs 3
    have hbound : 2 * (1 / (4 * Real.pi * β) ^ 2) / (-(α - θ * y) / (2 * β)) ^ 3 ≤
        2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3 :=
      div_le_div_of_nonneg_left (by positivity) (by positivity) hs3
    have h2 : ‖quadHalfLineValue (α - θ * y) β - quadLeadingTerm α θ y‖ ≤
        2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3 := by
      unfold quadLeadingTerm
      exact hfirst.trans hbound
    exact mul_le_mul hn1 h2 (norm_nonneg _) (by positivity)
  have := intervalIntegral.norm_integral_le_of_norm_le_const hpt
  rw [abs_of_nonneg (by linarith)] at this
  linarith [this]

end ThreeTen
end DirichletDivisor
