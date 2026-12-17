module

public import DirichletDivisor.FrequencyLocalized.MordellWatson

@[expose] public section

set_option linter.style.whitespace false

/-!
# Watson series for `E(σ,v)`: statement and remainder bound

`mordellE_watson`: for `v > 0`, with `s = 2πvθ`,

  `‖E(σ,v) - Σ_{m<N} (-πσ)^m/m! · ((2m)!/s^{2m+1})‖ ≤ (πσ)^N/N! · ((2N)!/(Re s)^{2N+1})`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set Finset

/-- The complex rate `s = 2πvθ`. -/
noncomputable def mordellRate (v : ℝ) : ℂ := ((2 * Real.pi * v : ℝ) : ℂ) * mordellTheta

theorem mordellLin_eq_neg_S (v : ℝ) : mordellLin v = -mordellRate v := rfl

theorem mordellRate_re (v : ℝ) : (mordellRate v).re = 2 * Real.pi * v * mordellC := by
  unfold mordellRate
  rw [Complex.re_ofReal_mul, mordellTheta_re]

theorem mordellRate_re_pos (v : ℝ) (hv : 0 < v) : 0 < (mordellRate v).re := by
  rw [mordellRate_re]
  have := mordellC_pos
  have := Real.pi_pos
  positivity

/-- The `m`-th Watson summand before integration. -/
noncomputable def watsonTerm (σ v : ℝ) (m : ℕ) (y : ℝ) : ℂ :=
  (-((Real.pi * σ : ℝ) : ℂ)) ^ m / (m.factorial : ℂ) *
    ((y : ℂ) ^ (2 * m) * Complex.exp (-(mordellRate v * (y : ℂ))))

theorem watson_pointwise (σ v : ℝ) (N : ℕ) (y : ℝ) :
    mordellNum σ v y - ∑ m ∈ range N, watsonTerm σ v m y =
      ((expNegRem N (Real.pi * σ * y ^ 2) : ℝ) : ℂ) * Complex.exp (-(mordellRate v * (y : ℂ))) := by
  have hlin : Complex.exp (mordellLin v * (y : ℂ)) = Complex.exp (-(mordellRate v * (y : ℂ))) := by
    rw [mordellLin_eq_neg_S]
    congr 1
    ring
  have e1 : Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2) =
      ((Real.exp (-(Real.pi * σ * y ^ 2)) : ℝ) : ℂ) := by
    rw [Complex.ofReal_exp]
    congr 1
    push_cast
    ring
  have e2 : Real.exp (-(Real.pi * σ * y ^ 2)) =
      (∑ m ∈ range N, (-(Real.pi * σ * y ^ 2)) ^ m / (m.factorial : ℝ)) +
        expNegRem N (Real.pi * σ * y ^ 2) := by
    unfold expNegRem
    ring
  rw [mordellNum_eq_exp_mul, e1, hlin, e2]
  push_cast
  have hsum : ∑ m ∈ range N, watsonTerm σ v m y =
      (∑ m ∈ range N, (-((Real.pi : ℂ) * (σ : ℂ) * (y : ℂ) ^ 2)) ^ m / (m.factorial : ℂ)) *
        Complex.exp (-(mordellRate v * (y : ℂ))) := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun m _ => ?_)
    unfold watsonTerm
    push_cast
    ring
  rw [hsum]
  ring

theorem integrableOn_watsonTerm (σ v : ℝ) (hv : 0 < v) (m : ℕ) :
    IntegrableOn (watsonTerm σ v m) (Ioi 0) := by
  unfold watsonTerm
  exact (integrableOn_pow_mul_exp_neg_mul_complex (mordellRate v) (mordellRate_re_pos v hv)
    (2 * m)).const_mul _

theorem integral_watsonTerm (σ v : ℝ) (hv : 0 < v) (m : ℕ) :
    ∫ y in Ioi (0 : ℝ), watsonTerm σ v m y =
      (-((Real.pi * σ : ℝ) : ℂ)) ^ m / (m.factorial : ℂ) *
        (((2 * m).factorial : ℂ) / (mordellRate v) ^ (2 * m + 1)) := by
  unfold watsonTerm
  rw [integral_const_mul,
    integral_pow_mul_exp_neg_mul_complex (mordellRate v) (mordellRate_re_pos v hv) (2 * m)]

/-- **Watson series with sharp remainder.** -/
theorem mordellE_watson (σ v : ℝ) (hσ : 0 < σ) (hv : 0 < v) (N : ℕ) :
    ‖mordellE σ v - ∑ m ∈ range N,
        (-((Real.pi * σ : ℝ) : ℂ)) ^ m / (m.factorial : ℂ) *
          (((2 * m).factorial : ℂ) / (mordellRate v) ^ (2 * m + 1))‖ ≤
      (Real.pi * σ) ^ N / (N.factorial : ℝ) *
        (((2 * N).factorial : ℝ) / ((mordellRate v).re) ^ (2 * N + 1)) := by
  have hres : 0 < (mordellRate v).re := mordellRate_re_pos v hv
  have hnum : IntegrableOn (mordellNum σ v) (Ioi 0) :=
    (integrable_mordellNum σ v hσ).integrableOn
  have hTs : IntegrableOn (fun y => ∑ m ∈ range N, watsonTerm σ v m y) (Ioi 0) :=
    integrable_finsetSum _ (fun m _ => integrableOn_watsonTerm σ v hv m)
  have hE : mordellE σ v - ∑ m ∈ range N,
        (-((Real.pi * σ : ℝ) : ℂ)) ^ m / (m.factorial : ℂ) *
          (((2 * m).factorial : ℂ) / (mordellRate v) ^ (2 * m + 1)) =
      ∫ y in Ioi (0 : ℝ), (mordellNum σ v y - ∑ m ∈ range N, watsonTerm σ v m y) := by
    rw [integral_sub hnum hTs, integral_finsetSum _ (fun m _ => integrableOn_watsonTerm σ v hv m)]
    unfold mordellE
    congr 1
    refine Finset.sum_congr rfl (fun m _ => ?_)
    rw [integral_watsonTerm σ v hv m]
  rw [hE]
  set res := (mordellRate v).re with hres_def
  have hg : IntegrableOn (fun y : ℝ => (Real.pi * σ) ^ N / (N.factorial : ℝ) *
      (y ^ (2 * N) * Real.exp (-(res * y)))) (Ioi 0) :=
    (integrableOn_real_pow_mul_exp_neg res hres (2 * N)).const_mul _
  have hbound : ∀ᵐ y ∂(volume.restrict (Ioi (0 : ℝ))),
      ‖mordellNum σ v y - ∑ m ∈ range N, watsonTerm σ v m y‖ ≤
        (Real.pi * σ) ^ N / (N.factorial : ℝ) * (y ^ (2 * N) * Real.exp (-(res * y))) := by
    refine (ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall (fun y hy => ?_))
    have hy0 : 0 ≤ y := le_of_lt hy
    rw [watson_pointwise, norm_mul, Complex.norm_real, Real.norm_eq_abs, Complex.norm_exp]
    have hre : (-(mordellRate v * (y : ℂ))).re = -(res * y) := by
      simp [hres_def]
    rw [hre]
    have hx : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
    have h1 := abs_expNegRem_le N _ hx
    have h2 : (Real.pi * σ * y ^ 2) ^ N / (N.factorial : ℝ) =
        (Real.pi * σ) ^ N / (N.factorial : ℝ) * y ^ (2 * N) := by
      rw [mul_pow, ← pow_mul]
      ring
    rw [h2] at h1
    calc |expNegRem N (Real.pi * σ * y ^ 2)| * Real.exp (-(res * y))
        ≤ (Real.pi * σ) ^ N / (N.factorial : ℝ) * y ^ (2 * N) * Real.exp (-(res * y)) :=
          mul_le_mul_of_nonneg_right h1 (Real.exp_pos _).le
      _ = _ := by ring
  have := norm_integral_le_of_norm_le hg hbound
  refine this.trans (le_of_eq ?_)
  rw [integral_const_mul, integral_real_pow_mul_exp_neg res hres (2 * N)]
  try ring

end ThreeTen
end DirichletDivisor
