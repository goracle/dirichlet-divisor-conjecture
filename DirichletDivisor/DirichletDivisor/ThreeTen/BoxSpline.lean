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
  haveI := h1.prob
  haveI := h2.prob
  have hsupp : ∀ᵐ t ∂(Measure.conv μ ν), |t| ≤ L1 + L2 := by
    have hadd : Measurable (fun p : ℝ × ℝ => p.1 + p.2) := measurable_fst.add measurable_snd
    show ∀ᵐ t ∂(Measure.map (fun p : ℝ × ℝ => p.1 + p.2) (μ.prod ν)), |t| ≤ L1 + L2
    rw [ae_map_iff hadd.aemeasurable (measurableSet_le continuous_abs.measurable measurable_const),
      ae_prod_iff_ae_ae (measurableSet_le
        (continuous_abs.comp (continuous_fst.add continuous_snd)).measurable measurable_const)]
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
  haveI hprob : IsProbabilityMeasure (unifH h) :=
    ProbabilityTheory.cond_isProbabilityMeasure_of_finite hne0 hnetop
  have hsupp : ∀ᵐ t ∂(unifH h), |t| ≤ h := by
    show ∀ᵐ t ∂((volume (Set.Icc (-h) h))⁻¹ • volume.restrict (Set.Icc (-h) h)), |t| ≤ h
    exact ae_smul_measure ((ae_restrict_mem measurableSet_Icc).mono
      (fun t ht => abs_le.mpr ⟨ht.1, ht.2⟩)) _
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

end ThreeTen
end DirichletDivisor
