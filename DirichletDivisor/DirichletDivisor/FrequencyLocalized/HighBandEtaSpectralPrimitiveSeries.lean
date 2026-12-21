module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralFixedPoint
public import DirichletDivisor.FrequencyLocalized.FixedPointBumpMassFourier
public import Mathlib.MeasureTheory.Integral.DominatedConvergence

@[expose] public section

open MeasureTheory
open scoped Interval

namespace DirichletDivisor
namespace ThreeTen

/-- The n-th continuous Fourier summand of the normalized eta function,
pulled back from the period-two circle to the real line. -/
noncomputable def highBandEtaFourierTerm (n : ℤ) (x : ℝ) : ℂ :=
  highBandEtaPeriodicFourierCoeff n •
    AddCircle.fourier n (x : AddCircle highBandEtaPeriod)

/-- Every Fourier character on the eta circle has unit modulus. -/
theorem highBandEtaFourierCharacter_norm (n : ℤ) (x : ℝ) :
    ‖AddCircle.fourier n (x : AddCircle highBandEtaPeriod)‖ = 1 := by
  rw [AddCircle.fourier_apply]
  exact Circle.norm_coe _

/-- The modulus of each Fourier summand is exactly the modulus of its
Fourier coefficient; this is the summable majorant for termwise integration. -/
theorem highBandEtaFourierTerm_norm (n : ℤ) (x : ℝ) :
    ‖highBandEtaFourierTerm n x‖ =
      ‖highBandEtaPeriodicFourierCoeff n‖ := by
  rw [highBandEtaFourierTerm, norm_smul,
    highBandEtaFourierCharacter_norm, mul_one]

/-- Each pulled-back Fourier summand is continuous on the real line. -/
theorem highBandEtaFourierTerm_continuous (n : ℤ) :
    Continuous (highBandEtaFourierTerm n) := by
  unfold highBandEtaFourierTerm
  exact continuous_const.smul
    ((AddCircle.fourier n).continuous.comp
      (AddCircle.continuous_mk' _))

/-- On the fundamental interval (-1,1], the periodized eta function is the
original normalized bump eta. -/
theorem highBandEtaPeriodicFunction_coe_eq_eta
    (x : ℝ) (hx : x ∈ Set.Ioc (-1 : ℝ) 1) :
    highBandEtaPeriodicFunction (x : AddCircle highBandEtaPeriod) =
      (eta x : ℂ) := by
  change AddCircle.liftIoc highBandEtaPeriod (-1 : ℝ)
    highBandEtaPeriodicIntegrand (x : AddCircle highBandEtaPeriod) = _
  have hperiod : (-1 : ℝ) + highBandEtaPeriod = 1 := by
    norm_num [highBandEtaPeriod]
  have hmem : x ∈ Set.Ioc (-1 : ℝ)
      ((-1 : ℝ) + highBandEtaPeriod) := by
    simpa [hperiod] using hx
  rw [AddCircle.liftIoc_coe_apply hmem]
  rfl

/-- The Fourier expansion of eta may be integrated term by term on every
subinterval of its support. The dominating function is the constant
`sum_n ‖c_n‖`; absolute summability of the Fourier coefficients was proved
from their stretched-exponential decay. -/
theorem highBandEtaFourierTerm_intervalIntegral_hasSum
    (x : ℝ) (hxlo : -1 ≤ x) (hxhi : x ≤ 1) :
    HasSum
      (fun n : ℤ =>
        ∫ u in (-1 : ℝ)..x, highBandEtaFourierTerm n u)
      (∫ u in (-1 : ℝ)..x, (eta u : ℂ)) := by
  let bound : ℤ → ℝ → ℝ :=
    fun n _ => ‖highBandEtaPeriodicFourierCoeff n‖
  have hFmeas :
      ∀ n : ℤ,
        AEStronglyMeasurable (highBandEtaFourierTerm n)
          (volume.restrict (Ι (-1 : ℝ) x)) := by
    intro n
    exact (highBandEtaFourierTerm_continuous n).aestronglyMeasurable
  have hbound :
      ∀ n : ℤ, ∀ᵐ u ∂volume,
        u ∈ Ι (-1 : ℝ) x →
          ‖highBandEtaFourierTerm n u‖ ≤ bound n u := by
    intro n
    filter_upwards [] with u
    intro hu
    rw [highBandEtaFourierTerm_norm]
  have hboundSummable :
      ∀ᵐ u ∂volume, u ∈ Ι (-1 : ℝ) x →
        Summable (fun n : ℤ => bound n u) := by
    filter_upwards [] with u
    intro hu
    exact highBandEtaPeriodicFourierCoeff_summable.norm
  have hboundIntegrable :
      IntervalIntegrable
        (fun u : ℝ => ∑' n : ℤ, bound n u) volume (-1) x := by
    show IntervalIntegrable
      (fun _ : ℝ => ∑' n : ℤ, ‖highBandEtaPeriodicFourierCoeff n‖) volume (-1) x
    exact intervalIntegrable_const
  have hpoint :
      ∀ᵐ u ∂volume, u ∈ Ι (-1 : ℝ) x →
        HasSum (fun n : ℤ => highBandEtaFourierTerm n u)
          (eta u : ℂ) := by
    filter_upwards [] with u
    intro hu
    have huIoc : u ∈ Set.Ioc (-1 : ℝ) x := by
      simpa [Set.uIoc_of_le hxlo] using hu
    have huSupport : u ∈ Set.Ioc (-1 : ℝ) 1 :=
      ⟨huIoc.1, le_trans huIoc.2 hxhi⟩
    have hseries :=
      highBandEtaPeriodicFunction_fourier_hasSum
        (u : AddCircle highBandEtaPeriod)
        highBandEtaPeriodicFourierCoeff_summable
    rw [highBandEtaPeriodicFunction_coe_eq_eta u huSupport] at hseries
    simpa [highBandEtaFourierTerm] using hseries
  exact intervalIntegral.hasSum_integral_of_dominated_convergence
    bound hFmeas hbound hboundSummable hboundIntegrable hpoint

/-- Closed form for the anchored primitive of one Fourier mode.
The zero mode contributes its coefficient times (x+1); a nonzero mode
contributes the endpoint difference of its exponential divided by the
Fourier derivative factor. -/
noncomputable def highBandEtaSpectralPrimitiveMode
    (n : ℤ) (x : ℝ) : ℂ :=
  if n = 0 then
    highBandEtaPeriodicFourierCoeff n * (x + 1)
  else
    highBandEtaPeriodicFourierCoeff n •
      (((highBandEtaPeriod : ℂ) /
          (-2 * Real.pi * Complex.I * (-n : ℂ))) *
        (AddCircle.fourier n (x : AddCircle highBandEtaPeriod) -
          AddCircle.fourier n
            ((-1 : ℝ) : AddCircle highBandEtaPeriod)))

/-- For a nonzero integer frequency, the anchored exponential mode has
derivative equal to the corresponding Fourier character. This is exactly
Mathlib's range-normalized derivative theorem for AddCircle.fourier. -/
theorem highBandEtaFourierModeAntiderivative_hasDerivAt
    (n : ℤ) (hn : n ≠ 0) (x : ℝ) :
    HasDerivAt
      (fun y : ℝ =>
        ((highBandEtaPeriod : ℂ) /
            (-2 * Real.pi * Complex.I * (-n : ℂ))) *
          (AddCircle.fourier n (y : AddCircle highBandEtaPeriod) -
            AddCircle.fourier n
              ((-1 : ℝ) : AddCircle highBandEtaPeriod)))
      (AddCircle.fourier n (x : AddCircle highBandEtaPeriod)) x := by
  have hbase :
      HasDerivAt
        (fun y : ℝ =>
          ((highBandEtaPeriod : ℂ) /
              (-2 * Real.pi * Complex.I * (-n : ℂ))) *
            AddCircle.fourier n (y : AddCircle highBandEtaPeriod))
        (AddCircle.fourier n (x : AddCircle highBandEtaPeriod)) x := by
    have h0 :=
      AddCircle.hasDerivAt_div_mul_fourier_neg
        (T := highBandEtaPeriod) (hT := inferInstance)
        (n := -n) (neg_ne_zero.mpr hn) x
    simpa only [neg_neg, Int.cast_neg] using h0
  have hsub := hbase.sub_const
    (((highBandEtaPeriod : ℂ) /
        (-2 * Real.pi * Complex.I * (-n : ℂ))) *
      AddCircle.fourier n
        ((-1 : ℝ) : AddCircle highBandEtaPeriod))
  have e :
      (fun y : ℝ =>
        ((highBandEtaPeriod : ℂ) /
            (-2 * Real.pi * Complex.I * (-n : ℂ))) *
          (AddCircle.fourier n (y : AddCircle highBandEtaPeriod) -
            AddCircle.fourier n
              ((-1 : ℝ) : AddCircle highBandEtaPeriod))) =
      (fun y : ℝ =>
        ((highBandEtaPeriod : ℂ) /
            (-2 * Real.pi * Complex.I * (-n : ℂ))) *
          AddCircle.fourier n (y : AddCircle highBandEtaPeriod) -
        ((highBandEtaPeriod : ℂ) /
            (-2 * Real.pi * Complex.I * (-n : ℂ))) *
          AddCircle.fourier n
            ((-1 : ℝ) : AddCircle highBandEtaPeriod)) := by
    funext y
    exact mul_sub _ _ _
  rw [e]
  exact hsub

/-- The anchored primitive mode differentiates to the nth eta Fourier
summand whenever n is nonzero. -/
theorem highBandEtaSpectralPrimitiveMode_hasDerivAt
    (n : ℤ) (hn : n ≠ 0) (x : ℝ) :
    HasDerivAt (highBandEtaSpectralPrimitiveMode n)
      (highBandEtaFourierTerm n x) x := by
  have h :=
    (highBandEtaFourierModeAntiderivative_hasDerivAt n hn x).const_mul
      (highBandEtaPeriodicFourierCoeff n)
  have hmode : highBandEtaSpectralPrimitiveMode n =
      fun y : ℝ =>
        highBandEtaPeriodicFourierCoeff n *
          (((highBandEtaPeriod : ℂ) /
              (-2 * Real.pi * Complex.I * (-n : ℂ))) *
            (AddCircle.fourier n (y : AddCircle highBandEtaPeriod) -
              AddCircle.fourier n
                ((-1 : ℝ) : AddCircle highBandEtaPeriod))) := by
    funext y
    unfold highBandEtaSpectralPrimitiveMode
    rw [if_neg hn, smul_eq_mul]
  rw [hmode]
  exact h.congr_deriv (by simp only [highBandEtaFourierTerm, smul_eq_mul])

/-- Exact closed form for the interval integral of each Fourier mode. -/
theorem highBandEtaFourierTerm_integral_eq_primitiveMode
    (n : ℤ) (x : ℝ) :
    (∫ u in (-1 : ℝ)..x, highBandEtaFourierTerm n u) =
      highBandEtaSpectralPrimitiveMode n x := by
  by_cases hn : n = 0
  · subst n
    simp [highBandEtaFourierTerm, highBandEtaSpectralPrimitiveMode,
      AddCircle.fourier_zero, intervalIntegral.integral_const]
    ring
  · rw [intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun u _ => highBandEtaSpectralPrimitiveMode_hasDerivAt n hn u)
      ((highBandEtaFourierTerm_continuous n).intervalIntegrable _ _)]
    simp [highBandEtaSpectralPrimitiveMode, hn]

/-- A single integrated Fourier mode costs at most the interval length
times its coefficient norm. On the eta support interval the length is at
most two. -/
theorem highBandEtaFourierTerm_intervalIntegral_norm_bound
    (n : ℤ) (x : ℝ) (hxlo : -1 ≤ x) (hxhi : x ≤ 1) :
    ‖∫ u in (-1 : ℝ)..x, highBandEtaFourierTerm n u‖ ≤
      2 * ‖highBandEtaPeriodicFourierCoeff n‖ := by
  have hnorm :=
    intervalIntegral.norm_integral_le_integral_norm
      (f := fun u : ℝ => highBandEtaFourierTerm n u) hxlo
  calc
    ‖∫ u in (-1 : ℝ)..x, highBandEtaFourierTerm n u‖
      ≤ ∫ u in (-1 : ℝ)..x, ‖highBandEtaFourierTerm n u‖ := hnorm
    _ = ∫ u in (-1 : ℝ)..x,
          ‖highBandEtaPeriodicFourierCoeff n‖ := by
          apply intervalIntegral.integral_congr
          intro u hu
          exact highBandEtaFourierTerm_norm n u
    _ = (x + 1) * ‖highBandEtaPeriodicFourierCoeff n‖ := by
          rw [intervalIntegral.integral_const]
          simp [smul_eq_mul]
          ring
    _ ≤ 2 * ‖highBandEtaPeriodicFourierCoeff n‖ := by
          have hlen0 : 0 ≤ x + 1 := by linarith
          have hlen2 : x + 1 ≤ 2 := by linarith
          exact mul_le_mul_of_nonneg_right hlen2 (norm_nonneg _)

/-- The integrated positive and negative Fourier tails above cutoff L.
The sequence is arranged in matched positive/negative pairs. -/
noncomputable def highBandEtaSpectralIntegratedTail
    (L : ℕ) (x : ℝ) : ℕ → ℂ :=
  fun k =>
    (∫ u in (-1 : ℝ)..x,
      highBandEtaFourierTerm ((L + 1 + k : ℕ) : ℤ) u) +
    (∫ u in (-1 : ℝ)..x,
      highBandEtaFourierTerm (-((L + 1 + k : ℕ) : ℤ)) u)

/-- Uniform two-sided tail bound for the integrated Fourier expansion of
the eta primitive. It is exactly twice the coefficient-tail majorant,
because each interval has length at most two. -/
theorem highBandEtaSpectralIntegratedTail_norm_tsum_bound
    (L : ℕ) (x : ℝ) (hxlo : -1 ≤ x) (hxhi : x ≤ 1)
    (hL : highBandEtaSpectralAliasCutoff ≤ L) :
    ‖∑' k : ℕ, highBandEtaSpectralIntegratedTail L x k‖ ≤
      2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
        (∑' k : ℕ, (((k + 1 : ℝ) ^ 2)⁻¹)) := by
  obtain ⟨N₀, hCoeffTail⟩ :=
    highBandEtaFourierCoeff_twoSided_tail_sum_bound
  have hL' : N₀ ≤ L := by
    have hspec :=
      Classical.choose_spec highBandEtaSpectralGridCoefficient_noncentral_alias_bound
    exact le_trans hspec.1 hL
  have hcoeffBound := hCoeffTail L hL'
  let cplus : ℕ → ℝ := fun k =>
    ‖highBandEtaPeriodicFourierCoeff ((L + 1 + k : ℕ) : ℤ)‖
  let cminus : ℕ → ℝ := fun k =>
    ‖highBandEtaPeriodicFourierCoeff (-((L + 1 + k : ℕ) : ℤ))‖
  let coeffPair : ℕ → ℝ := fun k => cplus k + cminus k
  let tail : ℕ → ℂ := highBandEtaSpectralIntegratedTail L x
  have hplusInj :
      Function.Injective (fun k : ℕ => ((L + 1 + k : ℕ) : ℤ)) := by
    intro a b hab
    have hcast : L + 1 + a = L + 1 + b := by
      exact_mod_cast hab
    omega
  have hminusInj :
      Function.Injective (fun k : ℕ => -((L + 1 + k : ℕ) : ℤ)) := by
    intro a b hab
    have hcast : L + 1 + a = L + 1 + b := by
      exact_mod_cast (neg_inj.mp hab)
    omega
  have hcplus : Summable cplus := by
    exact highBandEtaPeriodicFourierCoeff_summable.norm.comp_injective hplusInj
  have hcminus : Summable cminus := by
    exact highBandEtaPeriodicFourierCoeff_summable.norm.comp_injective hminusInj
  have hcoeffPair : Summable coeffPair := by
    exact hcplus.add hcminus
  have hmajor : Summable (fun k : ℕ => 2 * coeffPair k) :=
    hcoeffPair.mul_left 2
  have hpoint : ∀ k : ℕ, ‖tail k‖ ≤ 2 * coeffPair k := by
    intro k
    dsimp [tail, highBandEtaSpectralIntegratedTail, coeffPair, cplus, cminus]
    calc
      ‖(∫ u in (-1 : ℝ)..x,
            highBandEtaFourierTerm ((L + 1 + k : ℕ) : ℤ) u) +
          ∫ u in (-1 : ℝ)..x,
            highBandEtaFourierTerm (-((L + 1 + k : ℕ) : ℤ)) u‖
        ≤ ‖∫ u in (-1 : ℝ)..x,
              highBandEtaFourierTerm ((L + 1 + k : ℕ) : ℤ) u‖ +
            ‖∫ u in (-1 : ℝ)..x,
              highBandEtaFourierTerm (-((L + 1 + k : ℕ) : ℤ)) u‖ :=
          norm_add_le _ _
      _ ≤ 2 * ‖highBandEtaPeriodicFourierCoeff
              ((L + 1 + k : ℕ) : ℤ)‖ +
            2 * ‖highBandEtaPeriodicFourierCoeff
              (-((L + 1 + k : ℕ) : ℤ))‖ :=
          add_le_add
            (highBandEtaFourierTerm_intervalIntegral_norm_bound
              ((L + 1 + k : ℕ) : ℤ) x hxlo hxhi)
            (highBandEtaFourierTerm_intervalIntegral_norm_bound
              (-((L + 1 + k : ℕ) : ℤ)) x hxlo hxhi)
      _ = 2 * (cplus k + cminus k) := by ring
  have htailSummable : Summable tail :=
    hmajor.of_norm_bounded hpoint
  have htailNorm : Summable (fun k : ℕ => ‖tail k‖) :=
    htailSummable.norm
  have hsumBound :
      (∑' k : ℕ, ‖tail k‖) ≤
        2 * (∑' k : ℕ, coeffPair k) := by
    calc
      (∑' k : ℕ, ‖tail k‖)
        ≤ ∑' k : ℕ, 2 * coeffPair k :=
          Summable.tsum_le_tsum hpoint htailNorm hmajor
      _ = 2 * (∑' k : ℕ, coeffPair k) := by rw [tsum_mul_left]
  have hnormTsum : ‖∑' k : ℕ, tail k‖ ≤ ∑' k : ℕ, ‖tail k‖ :=
    norm_tsum_le_tsum_norm htailSummable
  calc
    ‖∑' k : ℕ, highBandEtaSpectralIntegratedTail L x k‖
      ≤ 2 * (∑' k : ℕ, coeffPair k) :=
        hnormTsum.trans hsumBound
    _ ≤ 2 * (∑' k : ℕ,
          (2 ^ 16 * Real.exp (-Real.sqrt (L : ℝ))) *
            (((k + 1 : ℝ) ^ 2)⁻¹)) :=
      mul_le_mul_of_nonneg_left hcoeffBound (by norm_num)
    _ = 2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
          (∑' k : ℕ, (((k + 1 : ℝ) ^ 2)⁻¹)) := by
      rw [← tsum_mul_left]
      ring

namespace GFx

/-- Exact spectral primitive identity: the normalized eta primitive is the
sum of the interval integrals of its continuous Fourier modes. This is the
analytic bridge needed before replacing the primitive by a finite spectral
table. -/
theorem highBandEtaPrimitive_eq_tsum_integrated_fourier
    (x : ℝ) (hxlo : -1 ≤ x) (hxhi : x ≤ 1) :
    (highBandEtaPrimitive x : ℂ) =
      ∑' n : ℤ,
        ∫ u in (-1 : ℝ)..x, highBandEtaFourierTerm n u := by
  have hsum :=
    highBandEtaFourierTerm_intervalIntegral_hasSum x hxlo hxhi
  have hreal :
      (∫ u in (-1 : ℝ)..x, (eta u : ℂ)) =
        (highBandEtaPrimitive x : ℂ) := by
    rw [intervalIntegral.integral_ofReal]
    rfl
  rw [hreal] at hsum
  exact hsum.tsum_eq.symm

end GFx
end ThreeTen
end DirichletDivisor
