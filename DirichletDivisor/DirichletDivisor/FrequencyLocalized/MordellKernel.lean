module

public import DirichletDivisor.FrequencyLocalized.TruncatedThetaReduction
public import Mathlib.Analysis.SpecialFunctions.Gaussian.FourierTransform
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Mordell kernel and its step-`1` difference equation

For real `σ > 0` and real `u` put (with `θ = e^{πi/4}`)

  `mordellInt σ u = θ ∫_ℝ e^{-πσy² - 2πuθy} / cosh(πθy) dy`

(Kuznetsov's `h(u,σ)`, rotated-contour form).  This module proves `MordellDiff1` for
`K u = conj (mordellInt (2τ) u)` (Kuznetsov eq. (8)): after `1 + e^{-2πθy} = 2 e^{-πθy} cosh(πθy)`
the sum of the two integrals is a pure Gaussian integral, evaluated by
`integral_cexp_quadratic`.  Integrability uses `‖cosh(πθy)‖ ≥ 1`, which holds because
`‖cosh(a + ai)‖² = 1 + sinh²a - sin²a`.

`MordellDiff2` (eq. (9), the modular relation) is *not* proved here; it needs a contour shift.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `θ = e^{πi/4}`. -/
noncomputable def mordellTheta : ℂ := Complex.exp ((Real.pi : ℂ) / 4 * Complex.I)

theorem mordellTheta_eq : mordellTheta =
    ((Real.sqrt 2 / 2 : ℝ) : ℂ) + ((Real.sqrt 2 / 2 : ℝ) : ℂ) * Complex.I := by
  unfold mordellTheta
  have h : (Real.pi : ℂ) / 4 * Complex.I = (((Real.pi / 4 : ℝ) : ℂ)) * Complex.I := by
    push_cast
    ring
  rw [h, Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin, Real.cos_pi_div_four,
    Real.sin_pi_div_four]

theorem mordellTheta_sq : mordellTheta ^ 2 = Complex.I := by
  unfold mordellTheta
  rw [← Complex.exp_nat_mul]
  have h : ((2 : ℕ) : ℂ) * ((Real.pi : ℂ) / 4 * Complex.I) = (Real.pi : ℂ) / 2 * Complex.I := by
    push_cast
    ring
  rw [h]
  exact Complex.exp_pi_div_two_mul_I

/-- `|sin a| ≤ |sinh a|`. -/
theorem abs_sin_le_abs_sinh (a : ℝ) : |Real.sin a| ≤ |Real.sinh a| := by
  have h1 : |Real.sin a| ≤ |a| := Real.abs_sin_le_abs
  have h2 : |a| ≤ |Real.sinh a| := by
    rcases le_total 0 a with ha | ha
    · have := Real.self_le_sinh_iff.mpr ha
      rw [abs_of_nonneg ha, abs_of_nonneg (le_trans ha this)]
      exact this
    · have := Real.sinh_le_self_iff.mpr ha
      rw [abs_of_nonpos ha, abs_of_nonpos (le_trans this ha)]
      linarith
  exact le_trans h1 h2

/-- `‖cosh(πθy)‖ ≥ 1` for real `y`. -/
theorem one_le_norm_cosh_mordell (y : ℝ) :
    1 ≤ ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by
  set a : ℝ := Real.pi * y * (Real.sqrt 2 / 2) with ha
  have hz : (Real.pi : ℂ) * mordellTheta * (y : ℂ) = (a : ℂ) + (a : ℂ) * Complex.I := by
    rw [mordellTheta_eq, ha]
    push_cast
    ring
  have hc : Complex.cosh ((a : ℂ) + (a : ℂ) * Complex.I) =
      ((Real.cosh a * Real.cos a : ℝ) : ℂ) + ((Real.sinh a * Real.sin a : ℝ) : ℂ) * Complex.I := by
    rw [Complex.cosh_add, Complex.cosh_mul_I, Complex.sinh_mul_I, ← Complex.ofReal_cosh,
      ← Complex.ofReal_sinh, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    push_cast
    ring
  rw [hz, hc, Complex.norm_add_mul_I]
  rw [show (1 : ℝ) = Real.sqrt 1 by simp]
  apply Real.sqrt_le_sqrt
  have hs : Real.sin a ^ 2 ≤ Real.sinh a ^ 2 := sq_le_sq.mpr (abs_sin_le_abs_sinh a)
  have hcosh : Real.cosh a ^ 2 = Real.sinh a ^ 2 + 1 := Real.cosh_sq a
  have hcos : Real.cos a ^ 2 = 1 - Real.sin a ^ 2 := Real.cos_sq' a
  have : (Real.cosh a * Real.cos a) ^ 2 + (Real.sinh a * Real.sin a) ^ 2 =
      1 + (Real.sinh a ^ 2 - Real.sin a ^ 2) := by
    calc (Real.cosh a * Real.cos a) ^ 2 + (Real.sinh a * Real.sin a) ^ 2
        = Real.cosh a ^ 2 * Real.cos a ^ 2 + Real.sinh a ^ 2 * Real.sin a ^ 2 := by ring
      _ = (Real.sinh a ^ 2 + 1) * (1 - Real.sin a ^ 2) + Real.sinh a ^ 2 * Real.sin a ^ 2 := by
          rw [hcosh, hcos]
      _ = 1 + (Real.sinh a ^ 2 - Real.sin a ^ 2) := by ring
  rw [this]
  linarith

theorem cosh_mordell_ne_zero (y : ℝ) :
    Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) ≠ 0 := by
  intro h
  have := one_le_norm_cosh_mordell y
  rw [h, norm_zero] at this
  linarith

/-- The Gaussian-times-exponential numerator `e^{-πσy² - 2πuθy}`. -/
noncomputable def mordellNum (σ u : ℝ) (y : ℝ) : ℂ :=
  Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 +
    (-(((2 * Real.pi * u : ℝ) : ℂ) * mordellTheta)) * (y : ℂ) + 0)

/-- The Mordell integral `h(u,σ) = θ ∫ e^{-πσy²-2πuθy}/cosh(πθy) dy`. -/
noncomputable def mordellInt (σ u : ℝ) : ℂ :=
  mordellTheta * ∫ y : ℝ, mordellNum σ u y / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))

theorem integrable_mordellNum (σ u : ℝ) (hσ : 0 < σ) :
    MeasureTheory.Integrable (mordellNum σ u) := by
  have hb : 0 < (((Real.pi * σ : ℝ) : ℂ)).re := by
    rw [Complex.ofReal_re]
    exact mul_pos Real.pi_pos hσ
  exact integrable_cexp_quadratic hb _ _

theorem integrable_mordell_integrand (σ u : ℝ) (hσ : 0 < σ) :
    MeasureTheory.Integrable
      (fun y : ℝ => mordellNum σ u y /
        Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))) := by
  have hcont : Continuous
      (fun y : ℝ => (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)))⁻¹) := by
    apply Continuous.inv₀
    · exact Complex.continuous_cosh.comp (by fun_prop)
    · intro y
      exact cosh_mordell_ne_zero y
  have h := MeasureTheory.Integrable.bdd_mul (integrable_mordellNum σ u hσ)
    hcont.aestronglyMeasurable (c := 1)
    (Filter.Eventually.of_forall (fun y => by
      rw [norm_inv]
      exact inv_le_one_of_one_le₀ (one_le_norm_cosh_mordell y)))
  refine h.congr (Filter.Eventually.of_forall (fun y => ?_))
  simp [div_eq_inv_mul]

/-- Pointwise identity: `1 + e^{-2πθy} = 2 e^{-πθy} cosh(πθy)`. -/
theorem mordell_pointwise (σ u : ℝ) (y : ℝ) :
    mordellNum σ u y / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) +
      mordellNum σ (u + 1) y / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) =
    2 * Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 +
      (-(((2 * Real.pi * (u + 1 / 2) : ℝ) : ℂ) * mordellTheta)) * (y : ℂ) + 0) := by
  set z : ℂ := (Real.pi : ℂ) * mordellTheta * (y : ℂ) with hz
  have hne : Complex.cosh z ≠ 0 := cosh_mordell_ne_zero y
  set A : ℂ := mordellNum σ u y with hA
  have hA1 : mordellNum σ (u + 1) y = A * Complex.exp (-(2 * z)) := by
    unfold mordellNum
    rw [hA]
    unfold mordellNum
    rw [← Complex.exp_add, hz]
    congr 1
    push_cast
    ring
  have hA2 : A * Complex.exp (-z) =
      Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 +
        (-(((2 * Real.pi * (u + 1 / 2) : ℝ) : ℂ) * mordellTheta)) * (y : ℂ) + 0) := by
    rw [hA]
    unfold mordellNum
    rw [← Complex.exp_add, hz]
    congr 1
    push_cast
    ring
  rw [hA1, ← hA2, ← add_div, div_eq_iff hne]
  have hEE : Complex.exp z * Complex.exp (-z) = 1 := by
    rw [← Complex.exp_add, add_neg_cancel, Complex.exp_zero]
  have h2 : Complex.exp (-(2 * z)) = Complex.exp (-z) ^ 2 := by
    rw [← Complex.exp_nat_mul]
    congr 1
    push_cast
    ring
  have hcosh : 2 * Complex.cosh z = Complex.exp z + Complex.exp (-z) := Complex.two_cosh z
  calc A + A * Complex.exp (-(2 * z))
      = A * (1 + Complex.exp (-z) ^ 2) := by rw [h2]; ring
    _ = 2 * (A * Complex.exp (-z)) * Complex.cosh z := by
        have : 2 * (A * Complex.exp (-z)) * Complex.cosh z =
            A * Complex.exp (-z) * (2 * Complex.cosh z) := by ring
        rw [this, hcosh]
        linear_combination (-A) * hEE

/-- **Step-1 difference equation (Kuznetsov eq. (8)), in Gaussian form.**
`h(u,σ) + h(u+1,σ) = 2θ · (π/(πσ))^{1/2} · exp(πi (u+1/2)² / σ)`. -/
theorem mordellInt_add_one (σ u : ℝ) (hσ : 0 < σ) :
    mordellInt σ u + mordellInt σ (u + 1) =
      2 * mordellTheta * ((Real.pi : ℂ) / (Real.pi * σ : ℝ)) ^ (1 / 2 : ℂ) *
        Complex.exp (Complex.I * Real.pi * (((u : ℂ) + 1 / 2) ^ 2) / (σ : ℂ)) := by
  have hI1 := integrable_mordell_integrand σ u hσ
  have hI2 := integrable_mordell_integrand σ (u + 1) hσ
  unfold mordellInt
  rw [← mul_add, ← MeasureTheory.integral_add hI1 hI2]
  simp_rw [mordell_pointwise σ u]
  rw [MeasureTheory.integral_const_mul]
  have hb : (-((Real.pi * σ : ℝ) : ℂ)).re < 0 := by
    rw [Complex.neg_re, Complex.ofReal_re]
    have := mul_pos Real.pi_pos hσ
    linarith
  have hgauss := integral_cexp_quadratic hb
    (-(((2 * Real.pi * (u + 1 / 2) : ℝ) : ℂ) * mordellTheta)) 0
  have hint : (∫ y : ℝ, Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 +
      (-(((2 * Real.pi * (u + 1 / 2) : ℝ) : ℂ) * mordellTheta)) * (y : ℂ) + 0)) =
      ((Real.pi : ℂ) / (Real.pi * σ : ℝ)) ^ (1 / 2 : ℂ) *
        Complex.exp (Complex.I * Real.pi * (((u : ℂ) + 1 / 2) ^ 2) / (σ : ℂ)) := by
    rw [hgauss]
    congr 1
    · congr 1
      ring
    · congr 1
      have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
      have hσc : (σ : ℂ) ≠ 0 := by exact_mod_cast hσ.ne'
      have hsq := mordellTheta_sq
      have e1 : (-(((2 * Real.pi * (u + 1 / 2) : ℝ) : ℂ) * mordellTheta)) ^ 2 =
          4 * (Real.pi : ℂ) ^ 2 * ((u : ℂ) + 1 / 2) ^ 2 * mordellTheta ^ 2 := by
        push_cast
        ring
      rw [e1, hsq]
      push_cast
      field_simp
      ring
  rw [hint]
  ring

/-- The Mordell kernel used by the reduction: `K u = conj h(u, 2τ)`. -/
noncomputable def mordellK (τ : ℝ) (u : ℝ) : ℂ := (starRingEnd ℂ) (mordellInt (2 * τ) u)

theorem mordellK_diff1 (τ : ℝ) (hτ : 0 < τ) : MordellDiff1 (mordellK τ) τ := by
  intro u
  have hσ : 0 < 2 * τ := by linarith
  have h := mordellInt_add_one (2 * τ) u hσ
  have hc := congrArg (starRingEnd ℂ) h
  rw [map_add] at hc
  unfold mordellK
  rw [hc]
  -- conj(2 θ (π/(π σ))^{1/2} e^{...}) = 2/√σ · e(-1/8 - w²/(4τ))
  have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  have hσ0 : (2 * τ : ℝ) ≠ 0 := hσ.ne'
  have hrat : ((Real.pi : ℂ) / ((Real.pi * (2 * τ) : ℝ) : ℂ)) = (((1 / (2 * τ) : ℝ)) : ℂ) := by
    push_cast
    field_simp
  have hpow : ((Real.pi : ℂ) / ((Real.pi * (2 * τ) : ℝ) : ℂ)) ^ (1 / 2 : ℂ) =
      ((1 : ℂ) / (Real.sqrt (2 * τ) : ℂ)) := by
    rw [hrat]
    have h1 : ((((1 / (2 * τ) : ℝ)) : ℂ)) ^ (1 / 2 : ℂ) =
        (((1 / (2 * τ)) ^ (1 / 2 : ℝ) : ℝ) : ℂ) := by
      rw [Complex.ofReal_cpow (by positivity)]
      push_cast
      rfl
    rw [h1, ← Real.sqrt_eq_rpow, Real.sqrt_div' _ hσ.le, Real.sqrt_one]
    push_cast
    rfl
  rw [hpow]
  have h2 : (starRingEnd ℂ) (2 : ℂ) = 2 := by
    first | exact map_ofNat _ 2 | simp
  have h4 : (starRingEnd ℂ) (4 : ℂ) = 4 := by
    first | exact map_ofNat _ 4 | simp
  have hconjθ : (starRingEnd ℂ) mordellTheta = Complex.exp (-((Real.pi : ℂ) / 4 * Complex.I)) := by
    unfold mordellTheta
    rw [← Complex.exp_conj]
    congr 1
    simp only [map_mul, map_div₀, Complex.conj_ofReal, Complex.conj_I, h4]
    ring
  have hσne : (Real.sqrt (2 * τ) : ℂ) ≠ 0 := by
    exact_mod_cast (Real.sqrt_pos.mpr hσ).ne'
  have hτc : (τ : ℂ) ≠ 0 := by exact_mod_cast hτ.ne'
  have hcE : (starRingEnd ℂ) (Complex.I * Real.pi * (((u : ℂ) + 1 / 2) ^ 2) / ((2 * τ : ℝ) : ℂ)) =
      -(Complex.I * Real.pi * (((u : ℂ) + 1 / 2) ^ 2) / ((2 * τ : ℝ) : ℂ)) := by
    simp only [map_div₀, map_mul, map_pow, map_add, Complex.conj_I, Complex.conj_ofReal, map_one,
      h2]
    ring
  have hexp : Complex.exp (-((Real.pi : ℂ) / 4 * Complex.I)) *
      Complex.exp ((starRingEnd ℂ) (Complex.I * Real.pi * (((u : ℂ) + 1 / 2) ^ 2) /
        ((2 * τ : ℝ) : ℂ))) =
      unitPhase (-1 / 8 - (u + 1 / 2) ^ 2 / (4 * τ)) := by
    rw [hcE, ← Complex.exp_add]
    unfold unitPhase
    congr 1
    push_cast
    field_simp
    ring
  have hconjexp : (starRingEnd ℂ) (Complex.exp (Complex.I * Real.pi * (((u : ℂ) + 1 / 2) ^ 2) /
        ((2 * τ : ℝ) : ℂ))) =
      Complex.exp ((starRingEnd ℂ) (Complex.I * Real.pi * (((u : ℂ) + 1 / 2) ^ 2) /
        ((2 * τ : ℝ) : ℂ))) := (Complex.exp_conj _).symm
  rw [map_mul, hconjexp]
  generalize Complex.exp ((starRingEnd ℂ) (Complex.I * Real.pi * (((u : ℂ) + 1 / 2) ^ 2) /
    ((2 * τ : ℝ) : ℂ))) = W at hexp ⊢
  simp only [map_mul, map_div₀, map_one, Complex.conj_ofReal, h2, hconjθ]
  linear_combination (2 / (Real.sqrt (2 * τ) : ℂ)) * hexp

end ThreeTen
end DirichletDivisor
