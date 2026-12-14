import DirichletDivisor.BandNearEval

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-- `dilKernel` is continuous (so the near-column integrand is integrable in `s`). -/
theorem dilKernel_continuous : Continuous dilKernel := by
  have hform : dilKernel = fun ζ : ℝ => ∫ u in (1 : ℝ)..2,
      rhoBump u * (max u 1) ^ (-1 : ℝ) * Real.cos (2 * Real.pi * ζ * u) := by
    funext ζ
    unfold dilKernel
    apply intervalIntegral.integral_congr
    intro u hu
    rw [Set.uIcc_of_le (by norm_num)] at hu
    simp only
    rw [max_eq_left hu.1]
  rw [hform]
  have hmax : Continuous fun u : ℝ => (max u 1) ^ (-1 : ℝ) := by
    apply Continuous.rpow_const (continuous_id.max continuous_const)
    intro u
    left
    exact (lt_of_lt_of_le one_pos (le_max_right u 1)).ne'
  have hjoint : Continuous (Function.uncurry fun (ζ u : ℝ) =>
      rhoBump u * (max u 1) ^ (-1 : ℝ) * Real.cos (2 * Real.pi * ζ * u)) := by
    have h1 : Continuous fun p : ℝ × ℝ => rhoBump p.2 := rhoBump_contDiff.continuous.comp continuous_snd
    have h2 : Continuous fun p : ℝ × ℝ => (max p.2 1) ^ (-1 : ℝ) := hmax.comp continuous_snd
    have h3 : Continuous fun p : ℝ × ℝ => Real.cos (2 * Real.pi * p.1 * p.2) := by fun_prop
    exact (h1.mul h2).mul h3
  first
    | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' hjoint 1 2
    | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous hjoint
        continuous_const

/-- The finite near-column integrand is integrable on `[1/2, 1]`. -/
theorem near_integrand_integrable (T x : ℝ) (k0 : ℕ) :
    IntervalIntegrable
      (fun s : ℝ => dilKernel (T / s * x)
        + ∑ k ∈ Finset.range k0,
            (dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1)))))
      volume (1 / 2 : ℝ) 1 := by
  apply ContinuousOn.intervalIntegrable
  have hne : ∀ s ∈ Set.uIcc (1 / 2 : ℝ) 1, s ≠ 0 := by
    intro s hs
    rw [Set.uIcc_of_le (by norm_num)] at hs
    have := hs.1
    intro h0
    rw [h0] at this
    norm_num at this
  have hdiv : ContinuousOn (fun s : ℝ => T / s) (Set.uIcc (1 / 2 : ℝ) 1) :=
    continuousOn_const.div continuousOn_id hne
  have hk : ∀ c : ℝ, ContinuousOn (fun s : ℝ => dilKernel (T / s * c)) (Set.uIcc (1 / 2 : ℝ) 1) :=
    fun c => dilKernel_continuous.comp_continuousOn (hdiv.mul continuousOn_const)
  refine (hk x).add ?_
  first
    | refine continuousOn_finset_sum _ (fun k _ => ?_)
      exact (hk _).add (hk _)
    | refine continuousOn_finsetSum _ (fun k _ => ?_)
      exact (hk _).add (hk _)

/-- **Near-column evaluation of a band, unconditional form.** -/
theorem partWeight_near_eval' (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2)
    (k0 : ℕ) :
    |∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * ∫ s in (1 / 2 : ℝ)..1,
            (dilKernel (T / s * x)
              + ∑ k ∈ Finset.range k0,
                  (dilKernel (T / s * (x + ((k : ℝ) + 1)))
                    + dilKernel (T / s * (x - ((k : ℝ) + 1)))))|
      ≤ T⁻¹ * (tailBd dilK dilC T x k0 * (1 / 2)) :=
  partWeight_near_eval T hT m M hm1 hmT hMT x hx0 hx1 k0 (near_integrand_integrable T x k0)

end ThreeTen
end DirichletDivisor
