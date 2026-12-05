import DirichletDivisor.SecondDifference

set_option linter.style.whitespace false

open MeasureTheory Finset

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
  convert h using 1
  · rfl
  · change -(x / (2 * t)) * Real.exp (-(x ^ 2) / (4 * t))
        = Real.exp (-(x ^ 2) / (4 * t)) * (-(2 * x) / (4 * t))
    field_simp
    ring

theorem gaussianProfileD_hasDerivAt (t x : ℝ) (ht : 0 < t) :
    HasDerivAt (gaussianProfileD t) (gaussianProfileDD t x) x := by
  have hlin : HasDerivAt (fun y : ℝ => -(y / (2 * t))) (-(1 / (2 * t))) x := by
    convert (hasDerivAt_id x).const_mul (-(1 / (2 * t))) using 1
    · funext y
      change -(y / (2 * t)) = y * (-(1 / (2 * t)))
      ring
    · ring
  have hcore := gaussianProfile_hasDerivAt t x ht
  have h := hlin.mul hcore
  convert h using 1
  · rfl
  · change (x ^ 2 / (4 * t ^ 2) - 1 / (2 * t)) *
        Real.exp (-(x ^ 2) / (4 * t))
      = -(1 / (2 * t)) * Real.exp (-(x ^ 2) / (4 * t))
        - (x / (2 * t)) *
          (-(x / (2 * t)) * Real.exp (-(x ^ 2) / (4 * t)))
    field_simp
    ring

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
              have hh' : h ∈ Set.Icc (0 : ℝ) a := by
                simpa [Set.uIcc_of_le ha] using hh
              change gaussianProfileDD t h * max (h - a) 0 = 0
              rw [max_eq_right (sub_nonpos.mpr hh'.2)]
              ring
      _ = 0 := by simp
  have hsecond :
      (∫ h in a..b, gaussianProfileDD t h * max (h - a) 0)
        = ∫ h in a..b, gaussianProfileDD t h * (h - a) := by
    apply intervalIntegral.integral_congr
    intro h hh
    have hh' : h ∈ Set.Icc a b := by
      simpa [Set.uIcc_of_le hab] using hh
    change gaussianProfileDD t h * max (h - a) 0
      = gaussianProfileDD t h * (h - a)
    rw [max_eq_left (sub_nonneg.mpr hh'.1)]
  rw [← intervalIntegral.integral_add_adjacent_intervals (hint 0 a) (hint a b),
    hfirst, hsecond]
  simpa using gaussian_tent_integral_truncated t a b ht hab


/-- Integrating the Gaussian curvature against the symmetric second difference
of the first Riesz mean produces the finite Gaussian divisor sum, with the
exact endpoint correction at the cutoff B. The floor hypotheses ensure that
the same finite divisor sum represents R at every point of the interval. -/
theorem gaussian_R_second_difference_integral (t x b : ℝ) (K : ℕ)
    (ht : 0 < t) (hb : 0 ≤ b)
    (hdom : ∀ h ∈ Set.Icc (0 : ℝ) b,
      ⌊x + h⌋₊ ≤ K ∧ ⌊x⌋₊ ≤ K ∧ ⌊x - h⌋₊ ≤ K)
    (hdist : ∀ k ∈ Icc 1 K, |x - (k : ℝ)| ≤ b) :
    (∫ h in (0 : ℝ)..b,
        gaussianProfileDD t h * (R (x + h) - 2 * R x + R (x - h)))
      = ∑ k ∈ Icc 1 K, (d k : ℝ) *
          (gaussianProfile t |x - (k : ℝ)| - gaussianProfile t b
            + (b - |x - (k : ℝ)|) * gaussianProfileD t b) := by
  have hpoint :
      ∀ h ∈ Set.uIcc (0 : ℝ) b,
        gaussianProfileDD t h * (R (x + h) - 2 * R x + R (x - h))
          = ∑ k ∈ Icc 1 K,
              (d k : ℝ) *
                (gaussianProfileDD t h * max (h - |x - (k : ℝ)|) 0) := by
    intro h hh
    rw [Set.uIcc_of_le hb] at hh
    obtain ⟨hplus, hcenter, hminus⟩ := hdom h hh
    rw [R_second_difference x h hh.1 K hplus hcenter hminus,
      Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro k hk
    ring
  have hcongr :
      (∫ h in (0 : ℝ)..b,
          gaussianProfileDD t h * (R (x + h) - 2 * R x + R (x - h)))
        = ∫ h in (0 : ℝ)..b,
            ∑ k ∈ Icc 1 K,
              (d k : ℝ) *
                (gaussianProfileDD t h * max (h - |x - (k : ℝ)|) 0) := by
    apply intervalIntegral.integral_congr
    exact hpoint
  have hcont (k : ℕ) :
      Continuous (fun h : ℝ =>
        (d k : ℝ) *
          (gaussianProfileDD t h * max (h - |x - (k : ℝ)|) 0)) := by
    exact continuous_const.mul
      ((continuous_gaussianProfileDD t).mul
        ((continuous_id.sub continuous_const).max continuous_const))
  have hint : ∀ k ∈ Icc 1 K,
      IntervalIntegrable
        (fun h : ℝ =>
          (d k : ℝ) *
            (gaussianProfileDD t h * max (h - |x - (k : ℝ)|) 0))
        volume 0 b := by
    intro k hk
    exact (hcont k).intervalIntegrable _ _
  rw [hcongr, intervalIntegral.integral_finsetSum hint]
  refine Finset.sum_congr rfl ?_
  intro k hk
  rw [intervalIntegral.integral_const_mul]
  rw [gaussian_tent_integral_zero_to_B t |x - (k : ℝ)| b ht
    (abs_nonneg _) (hdist k hk)]


/-! ## The normalized heat kernel

The factor (4πt)^(-1/2) is constant in the space variable. We keep it as a
separate definition so that spatial differentiation and the Riesz tent
transform reduce directly to the unnormalized Gaussian results above.
-/

/-- The normalizing factor of the one-dimensional heat kernel. -/
noncomputable def heatKernelScale (t : ℝ) : ℝ :=
  1 / Real.sqrt (4 * Real.pi * t)

/-- The standard one-dimensional Gaussian heat kernel for positive time. -/
noncomputable def heatKernel (t x : ℝ) : ℝ :=
  heatKernelScale t * gaussianProfile t x

/-- First spatial derivative of the normalized heat kernel. -/
noncomputable def heatKernelD (t x : ℝ) : ℝ :=
  heatKernelScale t * gaussianProfileD t x

/-- Second spatial derivative of the normalized heat kernel. -/
noncomputable def heatKernelDD (t x : ℝ) : ℝ :=
  heatKernelScale t * gaussianProfileDD t x

theorem heatKernel_hasDerivAt (t x : ℝ) (ht : 0 < t) :
    HasDerivAt (heatKernel t) (heatKernelD t x) x := by
  have h := (gaussianProfile_hasDerivAt t x ht).const_mul (heatKernelScale t)
  convert h using 1
  · funext y
    change heatKernelScale t * gaussianProfile t y
      = gaussianProfile t y * heatKernelScale t
    ring
  · change heatKernelScale t * gaussianProfileD t x
      = gaussianProfileD t x * heatKernelScale t
    ring

theorem heatKernelD_hasDerivAt (t x : ℝ) (ht : 0 < t) :
    HasDerivAt (heatKernelD t) (heatKernelDD t x) x := by
  have h := (gaussianProfileD_hasDerivAt t x ht).const_mul (heatKernelScale t)
  convert h using 1
  · funext y
    change heatKernelScale t * gaussianProfileD t y
      = gaussianProfileD t y * heatKernelScale t
    ring
  · change heatKernelScale t * gaussianProfileDD t x
      = gaussianProfileDD t x * heatKernelScale t
    ring

theorem continuous_heatKernelDD (t : ℝ) :
    Continuous (heatKernelDD t) := by
  unfold heatKernelDD
  exact continuous_const.mul (continuous_gaussianProfileDD t)

/-- Normalized heat-kernel tent transform on a finite interval. -/
theorem heatKernel_tent_integral_truncated (t a b : ℝ)
    (ht : 0 < t) (hab : a ≤ b) :
    (∫ h in a..b, heatKernelDD t h * (h - a))
      = heatKernel t a - heatKernel t b + (b - a) * heatKernelD t b := by
  have hcongr :
      (∫ h in a..b, heatKernelDD t h * (h - a))
        = ∫ h in a..b,
            heatKernelScale t * (gaussianProfileDD t h * (h - a)) := by
    apply intervalIntegral.integral_congr
    intro h hh
    change (heatKernelScale t * gaussianProfileDD t h) * (h - a)
      = heatKernelScale t * (gaussianProfileDD t h * (h - a))
    ring
  rw [hcongr, intervalIntegral.integral_const_mul,
    gaussian_tent_integral_truncated t a b ht hab]
  simp only [heatKernel, heatKernelD]
  ring

/-- Normalized heat-kernel tent transform from zero to a finite cutoff. -/
theorem heatKernel_tent_integral_zero_to_B (t a b : ℝ)
    (ht : 0 < t) (ha : 0 ≤ a) (hab : a ≤ b) :
    (∫ h in (0 : ℝ)..b, heatKernelDD t h * max (h - a) 0)
      = heatKernel t a - heatKernel t b + (b - a) * heatKernelD t b := by
  have hcongr :
      (∫ h in (0 : ℝ)..b, heatKernelDD t h * max (h - a) 0)
        = ∫ h in (0 : ℝ)..b,
            heatKernelScale t * (gaussianProfileDD t h * max (h - a) 0) := by
    apply intervalIntegral.integral_congr
    intro h hh
    change (heatKernelScale t * gaussianProfileDD t h) * max (h - a) 0
      = heatKernelScale t * (gaussianProfileDD t h * max (h - a) 0)
    ring
  rw [hcongr, intervalIntegral.integral_const_mul,
    gaussian_tent_integral_zero_to_B t a b ht ha hab]
  simp only [heatKernel, heatKernelD]
  ring

/-- The normalized heat kernel applied to the first-Riesz-mean second
difference gives the finite divisor sum with the exact cutoff correction. -/
theorem heatKernel_R_second_difference_integral (t x b : ℝ) (K : ℕ)
    (ht : 0 < t) (hb : 0 ≤ b)
    (hdom : ∀ h ∈ Set.Icc (0 : ℝ) b,
      ⌊x + h⌋₊ ≤ K ∧ ⌊x⌋₊ ≤ K ∧ ⌊x - h⌋₊ ≤ K)
    (hdist : ∀ k ∈ Icc 1 K, |x - (k : ℝ)| ≤ b) :
    (∫ h in (0 : ℝ)..b,
        heatKernelDD t h * (R (x + h) - 2 * R x + R (x - h)))
      = ∑ k ∈ Icc 1 K, (d k : ℝ) *
          (heatKernel t |x - (k : ℝ)| - heatKernel t b
            + (b - |x - (k : ℝ)|) * heatKernelD t b) := by
  have hcongr :
      (∫ h in (0 : ℝ)..b,
          heatKernelDD t h * (R (x + h) - 2 * R x + R (x - h)))
        = heatKernelScale t *
          (∫ h in (0 : ℝ)..b,
            gaussianProfileDD t h * (R (x + h) - 2 * R x + R (x - h))) := by
    calc
      _ = ∫ h in (0 : ℝ)..b,
            heatKernelScale t *
              (gaussianProfileDD t h * (R (x + h) - 2 * R x + R (x - h))) := by
              apply intervalIntegral.integral_congr
              intro h hh
              change (heatKernelScale t * gaussianProfileDD t h) *
                  (R (x + h) - 2 * R x + R (x - h))
                = heatKernelScale t *
                  (gaussianProfileDD t h * (R (x + h) - 2 * R x + R (x - h)))
              ring
      _ = _ := by rw [intervalIntegral.integral_const_mul]
  rw [hcongr, gaussian_R_second_difference_integral t x b K ht hb hdom hdist]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl ?_
  intro k hk
  simp only [heatKernel, heatKernelD]
  ring


/-! ## The heat equation

The time derivative of the normalization contributes -1/(2t), while the
time derivative of the exponential contributes x^2/(4t^2). Together these
are exactly the coefficient in the second spatial derivative.
-/

theorem gaussianProfile_hasDerivAt_time (t x : ℝ) (ht : 0 < t) :
    HasDerivAt (fun s : ℝ => gaussianProfile s x)
      (x ^ 2 / (4 * t ^ 2) * gaussianProfile t x) t := by
  have hnum : HasDerivAt (fun _ : ℝ => -(x ^ 2)) 0 t := by
    simpa using (hasDerivAt_const (x := t) (c := -(x ^ 2)))
  have hden : HasDerivAt (fun s : ℝ => 4 * s) 4 t := by
    convert (hasDerivAt_id t).const_mul (4 : ℝ) using 1
    · funext s
      ring
    · ring
  have hden0 : (4 * t : ℝ) ≠ 0 := by positivity
  have hquot := hnum.div hden hden0
  have hexp := hquot.exp
  convert hexp using 1
  · rfl
  · simp only [gaussianProfile]
    field_simp
    ring

theorem heatKernelScale_hasDerivAt (t : ℝ) (ht : 0 < t) :
    HasDerivAt heatKernelScale
      (-(1 / (2 * t)) * heatKernelScale t) t := by
  have hq : HasDerivAt (fun s : ℝ => 4 * Real.pi * s) (4 * Real.pi) t := by
    convert (hasDerivAt_id t).const_mul (4 * Real.pi) using 1
    · funext s
      ring
    · ring
  have hqpos : 0 < 4 * Real.pi * t := by positivity
  have hsqrt := hq.sqrt hqpos.ne'
  have hsqrtpos : 0 < Real.sqrt (4 * Real.pi * t) := Real.sqrt_pos.2 hqpos
  have hinv := hsqrt.inv hsqrtpos.ne'
  have hsquares : Real.sqrt (4 * Real.pi * t) ^ 2 = 4 * Real.pi * t :=
    Real.sq_sqrt hqpos.le
  have hcoeff :
      -(4 * Real.pi / (2 * Real.sqrt (4 * Real.pi * t))) /
          Real.sqrt (4 * Real.pi * t) ^ 2
        = -(1 / (2 * t)) * (1 / Real.sqrt (4 * Real.pi * t)) := by
    rw [hsquares]
    field_simp
    ring
  convert hinv using 1
  · funext s
    simp [heatKernelScale]
  · change -(1 / (2 * t)) * (1 / Real.sqrt (4 * Real.pi * t))
      = -(4 * Real.pi / (2 * Real.sqrt (4 * Real.pi * t))) /
          Real.sqrt (4 * Real.pi * t) ^ 2
    exact hcoeff.symm

/-- The normalized Gaussian satisfies the one-dimensional heat equation:
partial_t G_t(x) = partial_x^2 G_t(x). -/
theorem heatKernel_solves_heat_equation (t x : ℝ) (ht : 0 < t) :
    deriv (fun s : ℝ => heatKernel s x) t
      = deriv (fun y : ℝ => deriv (heatKernel t) y) x := by
  have htime := (heatKernelScale_hasDerivAt t ht).mul
    (gaussianProfile_hasDerivAt_time t x ht)
  have htime' : HasDerivAt (fun s : ℝ => heatKernel s x)
      (heatKernelDD t x) t := by
    convert htime using 1
    · rfl
    · change
        -(1 / (2 * t)) * heatKernelScale t * gaussianProfile t x
          + heatKernelScale t *
            (x ^ 2 / (4 * t ^ 2) * gaussianProfile t x)
          = heatKernelScale t *
            ((x ^ 2 / (4 * t ^ 2) - 1 / (2 * t)) * gaussianProfile t x)
      ring
  have hspace2 : deriv (heatKernelD t) x = heatKernelDD t x :=
    (heatKernelD_hasDerivAt t x ht).deriv
  have hspacefun : deriv (heatKernel t) = heatKernelD t := by
    funext y
    exact (heatKernel_hasDerivAt t y ht).deriv
  calc
    deriv (fun s : ℝ => heatKernel s x) t = heatKernelDD t x :=
      htime'.deriv
    _ = deriv (heatKernelD t) x := hspace2.symm
    _ = deriv (fun y : ℝ => deriv (heatKernel t) y) x := by
      rw [hspacefun]


/-- Closed form of the first spatial derivative of the heat kernel. -/
theorem heatKernelD_eq (t x : ℝ) :
    heatKernelD t x = -(x / (2 * t)) * heatKernel t x := by
  simp only [heatKernelD, heatKernel, gaussianProfileD]
  ring

/-- The finite-cutoff error in the tent transform is exactly a Gaussian
boundary term; for nonnegative a ≤ b it is positive and has an explicit
polynomial prefactor. -/
theorem heatKernel_tent_integral_cutoff_error (t a b : ℝ)
    (ht : 0 < t) (ha : 0 ≤ a) (hab : a ≤ b) :
    (∫ h in (0 : ℝ)..b, heatKernelDD t h * max (h - a) 0)
      = heatKernel t a
          - heatKernel t b * (1 + (b - a) * b / (2 * t)) := by
  rw [heatKernel_tent_integral_zero_to_B t a b ht ha hab, heatKernelD_eq]
  ring_nf

/-- The Gaussian boundary correction is nonnegative for a nonnegative cutoff
to the right of the tent's center. -/
theorem heatKernel_cutoff_error_nonneg (t a b : ℝ)
    (ht : 0 < t) (ha : 0 ≤ a) (hab : a ≤ b) :
    0 ≤ heatKernel t b * (1 + (b - a) * b / (2 * t)) := by
  have hkernel : 0 ≤ heatKernel t b := by
    unfold heatKernel heatKernelScale gaussianProfile
    positivity
  have hfactor : 0 ≤ 1 + (b - a) * b / (2 * t) := by
    have hb : 0 ≤ b := le_trans ha hab
    positivity
  exact mul_nonneg hkernel hfactor

end DirichletDivisor
