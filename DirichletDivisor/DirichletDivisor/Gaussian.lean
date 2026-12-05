import DirichletDivisor.SecondDifference

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor

/-! ## Gaussian profile and its first two spatial derivatives

We first omit the normalizing factor (4πt)^(-1/2). It is independent of the
space variable, so the tent-transform identity is unchanged up to that factor.
The positivity assumption on t is kept explicit in all derivative lemmas.
-/

/-- The unnormalized one-dimensional Gaussian profile. -/
noncomputable def gaussianProfile (t x : ℝ) : ℝ :=
  Real.exp (-(x ^ 2) / (4 * t))

/-- First spatial derivative of the Gaussian profile. -/
noncomputable def gaussianProfileD (t x : ℝ) : ℝ :=
  -(x / (2 * t)) * gaussianProfile t x

/-- Second spatial derivative of the Gaussian profile. -/
noncomputable def gaussianProfileDD (t x : ℝ) : ℝ :=
  (x ^ 2 / (4 * t ^ 2) - 1 / (2 * t)) * gaussianProfile t x

theorem gaussianProfile_hasDerivAt (t x : ℝ) (ht : 0 < t) :
    HasDerivAt (gaussianProfile t) (gaussianProfileD t x) x := by
  have hq : HasDerivAt (fun y : ℝ => -(y ^ 2) / (4 * t))
      (-(2 * x) / (4 * t)) x := by
    convert ((hasDerivAt_pow 2 x).neg).div_const (4 * t) using 1 <;> ring
  have h := hq.exp
  convert h using 1 <;> dsimp [gaussianProfile, gaussianProfileD] <;>
    field_simp <;> ring

theorem gaussianProfileD_hasDerivAt (t x : ℝ) (ht : 0 < t) :
    HasDerivAt (gaussianProfileD t) (gaussianProfileDD t x) x := by
  have hlin : HasDerivAt (fun y : ℝ => -(y / (2 * t))) (-(1 / (2 * t))) x := by
    convert ((hasDerivAt_id x).div_const (2 * t)).neg using 1 <;>
      field_simp <;> ring
  have hcore := gaussianProfile_hasDerivAt t x ht
  have h := hlin.mul hcore
  convert h using 1 <;> dsimp [gaussianProfileD, gaussianProfileDD] <;>
    field_simp <;> ring

theorem continuous_gaussianProfileDD (t : ℝ) :
    Continuous (gaussianProfileDD t) := by
  unfold gaussianProfileDD gaussianProfile
  fun_prop

/-! ## The finite-interval tent transform

Two integrations by parts are encoded as one application of the fundamental
theorem of calculus to the auxiliary function G'(h) * (h-a) - G(h). This
version is deliberately finite: it records the exact endpoint error which
must later be shown to vanish.
-/

/-- Finite Gaussian tent transform, including its exact upper-endpoint terms. -/
theorem gaussian_tent_integral_truncated (t a b : ℝ)
    (ht : 0 < t) (hab : a ≤ b) :
    (∫ h in a..b, gaussianProfileDD t h * (h - a))
      = gaussianProfile t a - gaussianProfile t b
          + (b - a) * gaussianProfileD t b := by
  have hderiv :
      ∀ h ∈ Set.uIcc a b,
        HasDerivAt
          (fun y : ℝ => gaussianProfileD t y * (y - a) - gaussianProfile t y)
          (gaussianProfileDD t h * (h - a)) h := by
    intro h hh
    have hg := gaussianProfile_hasDerivAt t h ht
    have hgd := gaussianProfileD_hasDerivAt t h ht
    have hid : HasDerivAt (fun y : ℝ => y - a) 1 h := by
      simpa using (hasDerivAt_id h).sub_const a
    have hp := hgd.mul hid
    have hsub := hp.sub hg
    convert hsub using 1 <;> dsimp [gaussianProfileDD] <;> ring
  have hint : IntervalIntegrable
      (fun h : ℝ => gaussianProfileDD t h * (h - a)) volume a b := by
    exact ((continuous_gaussianProfileDD t).mul
      (continuous_id.sub continuous_const)).intervalIntegrable _ _
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint
  calc
    (∫ h in a..b, gaussianProfileDD t h * (h - a))
        = (gaussianProfileD t b * (b - a) - gaussianProfile t b)
            - (gaussianProfileD t a * (a - a) - gaussianProfile t a) := by
              simpa using hftc
    _ = gaussianProfile t a - gaussianProfile t b
          + (b - a) * gaussianProfileD t b := by ring


/-- The tent integral from zero to a finite cutoff. The piece before the tent
starts contributes zero, so this is exactly the truncated transform above. -/
theorem gaussian_tent_integral_zero_to_B (t a b : ℝ)
    (ht : 0 < t) (ha : 0 ≤ a) (hab : a ≤ b) :
    (∫ h in (0 : ℝ)..b, gaussianProfileDD t h * max (h - a) 0)
      = gaussianProfile t a - gaussianProfile t b
          + (b - a) * gaussianProfileD t b := by
  have hint (c d : ℝ) :
      IntervalIntegrable
        (fun h : ℝ => gaussianProfileDD t h * max (h - a) 0) volume c d := by
    exact ((continuous_gaussianProfileDD t).mul
      ((continuous_id.sub continuous_const).max continuous_const)).intervalIntegrable _ _
  have hfirst :
      (∫ h in (0 : ℝ)..a, gaussianProfileDD t h * max (h - a) 0) = 0 := by
    calc
      (∫ h in (0 : ℝ)..a, gaussianProfileDD t h * max (h - a) 0)
          = ∫ h in (0 : ℝ)..a, (0 : ℝ) := by
              apply intervalIntegral.integral_congr
              intro h hh
              rw [Set.uIcc_of_le ha] at hh
              rw [max_eq_right (by linarith [hh.2])]
              ring
      _ = 0 := by simp
  have hsecond :
      (∫ h in a..b, gaussianProfileDD t h * max (h - a) 0)
        = ∫ h in a..b, gaussianProfileDD t h * (h - a) := by
    apply intervalIntegral.integral_congr
    intro h hh
    rw [Set.uIcc_of_le hab] at hh
    rw [max_eq_left (by linarith [hh.1])]
  rw [← intervalIntegral.integral_add_adjacent_intervals (hint 0 a) (hint a b),
    hfirst, hsecond]
  simpa using gaussian_tent_integral_truncated t a b ht hab

end DirichletDivisor
