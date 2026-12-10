module

public import DirichletDivisor.ThreeTen.SmoothDefect

set_option linter.style.whitespace false

@[expose] public section

/-!
# The box spline is a `CompactMeanZero` smoothing measure

The ledger (`Ledger.lean`) is stated for any mean-zero probability measure `ψ` supported in
`[-L, L]` (`CompactMeanZero ψ L`).  The intended instance is the `r`-fold box spline, the law
of `U₁ + ⋯ + U_r` with `U_i` uniform on `[-h, h]`.  This file proves it is an instance:

* `CompactMeanZero.conv` : the class is closed under convolution, radii adding;
* `compactMeanZero_unifH` : the uniform law on `[-h, h]` (`cond volume (Icc (-h) h)`);
* `compactMeanZero_boxSpline` : `boxSpline h r = δ₀ ∗ U ∗ ⋯ ∗ U` has radius `r h`.
-/

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-- **Convolution.**  If `μ, ν` are mean-zero probability measures supported in
`[-L₁, L₁]`, `[-L₂, L₂]`, then `μ ∗ ν` is one supported in `[-(L₁+L₂), L₁+L₂]`. -/
theorem CompactMeanZero.conv {μ ν : Measure ℝ} {L1 L2 : ℝ} (h1 : CompactMeanZero μ L1)
    (h2 : CompactMeanZero ν L2) : CompactMeanZero (Measure.conv μ ν) (L1 + L2) := by
  have := h1.prob
  have := h2.prob
  have hsupp : ∀ᵐ t ∂(Measure.conv μ ν), |t| ≤ L1 + L2 := by
    have hadd : Measurable (fun p : ℝ × ℝ => p.1 + p.2) := measurable_fst.add measurable_snd
    show ∀ᵐ t ∂(Measure.map (fun p : ℝ × ℝ => p.1 + p.2) (μ.prod ν)), |t| ≤ L1 + L2
    rw [ae_map_iff hadd.aemeasurable (measurableSet_le continuous_abs.measurable measurable_const)]
    refine (Measure.ae_prod_iff_ae_ae (p := fun z : ℝ × ℝ => |z.1 + z.2| ≤ L1 + L2)
      (measurableSet_le (f := fun z : ℝ × ℝ => |z.1 + z.2|)
        (continuous_abs.comp (continuous_fst.add continuous_snd)).measurable
        measurable_const)).mpr ?_
    filter_upwards [h1.supp] with x hx
    filter_upwards [h2.supp] with y hy
    exact (abs_add_le x y).trans (add_le_add hx hy)
  have hint : Integrable (fun t : ℝ => t) (Measure.conv μ ν) :=
    Integrable.of_bound aestronglyMeasurable_id (L1 + L2)
      (hsupp.mono fun t ht => by rwa [Real.norm_eq_abs])
  have hmean : ∫ t, t ∂(Measure.conv μ ν) = 0 := by
    rw [integral_conv hint]
    have hin : ∀ x : ℝ, ∫ y, (x + y) ∂ν = x := h2.integral_add
    simp only [hin]
    exact h1.mean
  exact ⟨inferInstance, hsupp, hint, hmean⟩

/-- The uniform law on `[-h, h]`. -/
noncomputable def unifH (h : ℝ) : Measure ℝ := ProbabilityTheory.cond volume (Set.Icc (-h) h)

theorem compactMeanZero_unifH {h : ℝ} (hh : 0 < h) : CompactMeanZero (unifH h) h := by
  have hvol : volume (Set.Icc (-h) h) = ENNReal.ofReal (h - -h) := Real.volume_Icc
  have hne0 : volume (Set.Icc (-h) h) ≠ 0 := by
    rw [hvol, Ne, ENNReal.ofReal_eq_zero, not_le]
    linarith
  have hnetop : volume (Set.Icc (-h) h) ≠ ⊤ := by
    rw [hvol]
    exact ENNReal.ofReal_ne_top
  have hprob : IsProbabilityMeasure (unifH h) :=
    ProbabilityTheory.cond_isProbabilityMeasure_of_finite hne0 hnetop
  have hsupp : ∀ᵐ t ∂(unifH h), |t| ≤ h := by
    exact ProbabilityTheory.ae_cond_of_forall_mem measurableSet_Icc
      (fun t ht => abs_le.mpr ⟨ht.1, ht.2⟩)
  have hint : Integrable (fun t : ℝ => t) (unifH h) :=
    Integrable.of_bound aestronglyMeasurable_id h
      (hsupp.mono fun t ht => by rwa [Real.norm_eq_abs])
  have hmean : ∫ t, t ∂(unifH h) = 0 := by
    show ∫ t, t ∂((volume (Set.Icc (-h) h))⁻¹ • volume.restrict (Set.Icc (-h) h)) = 0
    rw [integral_smul_measure, integral_Icc_eq_integral_Ioc,
      ← intervalIntegral.integral_of_le (by linarith : -h ≤ h), integral_id]
    simp
  exact ⟨hprob, hsupp, hint, hmean⟩

theorem compactMeanZero_dirac : CompactMeanZero (Measure.dirac (0 : ℝ)) 0 := by
  have hsupp : ∀ᵐ t ∂(Measure.dirac (0 : ℝ)), |t| ≤ 0 := by
    rw [ae_dirac_iff (measurableSet_le continuous_abs.measurable measurable_const)]
    simp
  refine ⟨inferInstance, hsupp,
    Integrable.of_bound aestronglyMeasurable_id 0
      (hsupp.mono fun t ht => by rwa [Real.norm_eq_abs]), ?_⟩
  rw [integral_dirac]

/-- The `r`-fold box spline with step `h`: `δ₀ ∗ U_h ∗ ⋯ ∗ U_h`. -/
noncomputable def boxSpline (h : ℝ) : ℕ → Measure ℝ
  | 0 => Measure.dirac 0
  | r + 1 => Measure.conv (boxSpline h r) (unifH h)

/-- **The box spline is an admissible smoothing measure** of radius `r h`. -/
theorem compactMeanZero_boxSpline {h : ℝ} (hh : 0 < h) (r : ℕ) :
    CompactMeanZero (boxSpline h r) (r * h) := by
  induction r with
  | zero => simpa [boxSpline] using compactMeanZero_dirac
  | succ r ih =>
    have hc := ih.conv (compactMeanZero_unifH hh)
    show CompactMeanZero (Measure.conv (boxSpline h r) (unifH h)) (((r + 1 : ℕ) : ℝ) * h)
    convert hc using 1
    push_cast
    ring

/-! ## Second moment `m₂(boxSpline h r) = r h²/3` -/

theorem CompactMeanZero.integrable_t_sq {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L) :
    Integrable (fun t : ℝ => t ^ 2) ψ := by
  have := h.prob
  refine Integrable.of_bound (by fun_prop) (L ^ 2) (h.supp.mono fun t ht => ?_)
  rw [Real.norm_eq_abs, abs_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) ht 2

/-- Second moments add under convolution of mean-zero laws. -/
theorem CompactMeanZero.moment2_conv {μ ν : Measure ℝ} {L1 L2 : ℝ} (h1 : CompactMeanZero μ L1)
    (h2 : CompactMeanZero ν L2) :
    ∫ t, t ^ 2 ∂(Measure.conv μ ν) = (∫ t, t ^ 2 ∂μ) + ∫ t, t ^ 2 ∂ν := by
  have := h1.prob
  have := h2.prob
  rw [integral_conv (h1.conv h2).integrable_t_sq]
  have hin : ∀ x : ℝ, ∫ y, (x + y) ^ 2 ∂ν = x ^ 2 + ∫ y, y ^ 2 ∂ν := by
    intro x
    have hfun : (fun y : ℝ => (x + y) ^ 2) = fun y : ℝ => (x ^ 2 + 2 * x * y) + y ^ 2 := by
      funext y
      ring
    have i1 : Integrable (fun y : ℝ => x ^ 2 + 2 * x * y) ν :=
      (integrable_const _).add (h2.integ.const_mul _)
    have i2 : Integrable (fun y : ℝ => 2 * x * y) ν := h2.integ.const_mul _
    rw [hfun, MeasureTheory.integral_add i1 h2.integrable_t_sq,
      MeasureTheory.integral_add (integrable_const _) i2,
      MeasureTheory.integral_const_mul, h2.mean]
    simp
  simp only [hin]
  rw [MeasureTheory.integral_add h1.integrable_t_sq (integrable_const _)]
  simp

theorem moment2_unifH {h : ℝ} (hh : 0 < h) : ∫ t, t ^ 2 ∂(unifH h) = h ^ 2 / 3 := by
  have hvol : volume (Set.Icc (-h) h) = ENNReal.ofReal (h - -h) := Real.volume_Icc
  show ∫ t, t ^ 2 ∂((volume (Set.Icc (-h) h))⁻¹ • volume.restrict (Set.Icc (-h) h)) = h ^ 2 / 3
  rw [integral_smul_measure, integral_Icc_eq_integral_Ioc,
    ← intervalIntegral.integral_of_le (by linarith : -h ≤ h), integral_pow, hvol,
    ENNReal.toReal_inv, ENNReal.toReal_ofReal (by linarith), smul_eq_mul,
    show h - -h = 2 * h by ring]
  have h2h : (2 : ℝ) * h ≠ 0 := mul_ne_zero two_ne_zero hh.ne'
  push_cast
  field_simp
  ring

/-- **`m₂` of the box spline.**  `∫ t² d(boxSpline h r) = r h²/3`. -/
theorem moment2_boxSpline {h : ℝ} (hh : 0 < h) (r : ℕ) :
    ∫ t, t ^ 2 ∂(boxSpline h r) = r * h ^ 2 / 3 := by
  induction r with
  | zero =>
    show ∫ t, t ^ 2 ∂(Measure.dirac (0 : ℝ)) = ((0 : ℕ) : ℝ) * h ^ 2 / 3
    rw [integral_dirac]
    simp
  | succ r ih =>
    show ∫ t, t ^ 2 ∂(Measure.conv (boxSpline h r) (unifH h)) = ((r + 1 : ℕ) : ℝ) * h ^ 2 / 3
    rw [(compactMeanZero_boxSpline hh r).moment2_conv (compactMeanZero_unifH hh), ih,
      moment2_unifH hh]
    push_cast
    ring

end ThreeTen
end DirichletDivisor
