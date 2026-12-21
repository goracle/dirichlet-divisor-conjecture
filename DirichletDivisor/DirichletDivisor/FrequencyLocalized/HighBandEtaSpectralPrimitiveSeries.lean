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
  fun_prop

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
    rfl
  have hboundSummable :
      ∀ᵐ u ∂volume, u ∈ Ι (-1 : ℝ) x →
        Summable (fun n : ℤ => bound n u) := by
    filter_upwards [] with u
    intro hu
    exact highBandEtaPeriodicFourierCoeff_summable.norm
  have hboundIntegrable :
      IntervalIntegrable
        (fun u : ℝ => ∑' n : ℤ, bound n u) volume (-1) x := by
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
