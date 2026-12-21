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
  simp only [smul_eq_mul]
  exact continuous_const.mul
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
  have h :=
    intervalIntegral.norm_integral_le_of_norm_le_const
      (f := fun u : ℝ => highBandEtaFourierTerm n u)
      (a := (-1 : ℝ)) (b := x)
      (C := ‖highBandEtaPeriodicFourierCoeff n‖)
      (fun u _ => (highBandEtaFourierTerm_norm n u).le)
  have habs : |x - (-1 : ℝ)| ≤ 2 := by
    rw [abs_le]
    constructor <;> linarith
  have hm := mul_le_mul_of_nonneg_left habs
    (norm_nonneg (highBandEtaPeriodicFourierCoeff n))
  linarith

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
theorem highBandEtaSpectralIntegratedTail_norm_tsum_bound :
    ∃ N₀ : ℕ, ∀ L : ℕ, ∀ x : ℝ,
      N₀ ≤ L → -1 ≤ x → x ≤ 1 →
      ‖∑' k : ℕ, highBandEtaSpectralIntegratedTail L x k‖ ≤
        2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
          (∑' k : ℕ, (((k + 1 : ℝ) ^ 2)⁻¹)) := by
  obtain ⟨N₀, hCoeffTail⟩ :=
    highBandEtaFourierCoeff_twoSided_tail_sum_bound
  refine ⟨N₀, ?_⟩
  intro L x hL hxlo hxhi
  have hcoeffBound := hCoeffTail L hL
  let cplus : ℕ → ℝ := fun k =>
    ‖highBandEtaPeriodicFourierCoeff ((L + 1 + k : ℕ) : ℤ)‖
  let cminus : ℕ → ℝ := fun k =>
    ‖highBandEtaPeriodicFourierCoeff (-((L + 1 + k : ℕ) : ℤ))‖
  let coeffPair : ℕ → ℝ := fun k => cplus k + cminus k
  let tail : ℕ → ℂ := highBandEtaSpectralIntegratedTail L x
  have hplusInj :
      Function.Injective (fun k : ℕ => ((L + 1 + k : ℕ) : ℤ)) := by
    intro a b hab
    have hab' : ((L + 1 + a : ℕ) : ℤ) = ((L + 1 + b : ℕ) : ℤ) := hab
    have hcast : L + 1 + a = L + 1 + b := by
      exact_mod_cast hab'
    omega
  have hminusInj :
      Function.Injective (fun k : ℕ => -((L + 1 + k : ℕ) : ℤ)) := by
    intro a b hab
    have hab' : ((L + 1 + a : ℕ) : ℤ) = ((L + 1 + b : ℕ) : ℤ) :=
      neg_inj.mp hab
    have hcast : L + 1 + a = L + 1 + b := by
      exact_mod_cast hab'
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
    norm_tsum_le_tsum_norm htailNorm
  calc
    ‖∑' k : ℕ, highBandEtaSpectralIntegratedTail L x k‖
      ≤ 2 * (∑' k : ℕ, coeffPair k) :=
        hnormTsum.trans hsumBound
    _ ≤ 2 * (∑' k : ℕ,
          (2 ^ 16 * Real.exp (-Real.sqrt (L : ℝ))) *
            (((k + 1 : ℝ) ^ 2)⁻¹)) :=
      mul_le_mul_of_nonneg_left hcoeffBound (by norm_num)
    _ = 2 * ((2 ^ 16 * Real.exp (-Real.sqrt (L : ℝ))) *
          (∑' k : ℕ, (((k + 1 : ℝ) ^ 2)⁻¹))) := by
      congr 1
      rw [tsum_mul_left]
    _ = 2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
          (∑' k : ℕ, (((k + 1 : ℝ) ^ 2)⁻¹)) := by ring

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


/-- The explicit finite spectral primitive, retaining the zero mode and
the L positive and L negative Fourier modes. -/
noncomputable def highBandEtaSpectralPrimitiveFiniteSum
    (L : ℕ) (x : ℝ) : ℂ :=
  (∑ k ∈ Finset.range L,
      highBandEtaSpectralPrimitiveMode (-((k + 1 : ℕ) : ℤ)) x) +
    highBandEtaSpectralPrimitiveMode 0 x +
  (∑ k ∈ Finset.range L,
      highBandEtaSpectralPrimitiveMode ((k + 1 : ℕ) : ℤ) x)

/-- Exact decomposition of the normalized eta primitive into its finite
symmetric Fourier truncation and the paired positive/negative integrated
tail. No approximation is involved in this identity. -/
theorem highBandEtaPrimitive_eq_finite_spectral_sum_add_tail
    (L : ℕ) (x : ℝ) (hxlo : -1 ≤ x) (hxhi : x ≤ 1) :
    (highBandEtaPrimitive x : ℂ) =
      highBandEtaSpectralPrimitiveFiniteSum L x +
        ∑' k : ℕ, highBandEtaSpectralIntegratedTail L x k := by
  let f : ℤ → ℂ := fun n =>
    ∫ u in (-1 : ℝ)..x, highBandEtaFourierTerm n u
  let posSeq : ℕ → ℂ := fun k => f ((k : ℤ) + 1)
  let negSeq : ℕ → ℂ := fun k => f (-((k : ℤ) + 1))
  let posTail : ℕ → ℂ := fun k => f ((L + 1 + k : ℕ) : ℤ)
  let negTail : ℕ → ℂ := fun k => f (-((L + 1 + k : ℕ) : ℤ))
  have hseries :=
    highBandEtaFourierTerm_intervalIntegral_hasSum x hxlo hxhi
  have hf : Summable f := by
    simpa [f] using hseries.summable
  have hposInj : Function.Injective (fun k : ℕ => (k : ℤ) + 1) := by
    intro a b hab
    have hab' : (a : ℤ) + 1 = (b : ℤ) + 1 := hab
    have hcast : (a : ℤ) = (b : ℤ) := by omega
    exact_mod_cast hcast
  have hnegInj : Function.Injective (fun k : ℕ => -((k : ℤ) + 1)) := by
    intro a b hab
    have hab' : -((a : ℤ) + 1) = -((b : ℤ) + 1) := hab
    have hcast : (a : ℤ) = (b : ℤ) := by omega
    exact_mod_cast hcast
  have hpos : Summable posSeq := by
    exact hf.comp_injective hposInj
  have hneg : Summable negSeq := by
    exact hf.comp_injective hnegInj
  have hwhole :
      (∑' n : ℤ, f n) =
        (∑' k : ℕ, posSeq k) + f 0 + (∑' k : ℕ, negSeq k) :=
    tsum_of_add_one_of_neg_add_one hpos hneg
  have hpt : ∀ k : ℕ, posTail k = posSeq (k + L) := by
    intro k
    simp only [posTail, posSeq]
    congr 1
    push_cast
    ring
  have hnt : ∀ k : ℕ, negTail k = negSeq (k + L) := by
    intro k
    simp only [negTail, negSeq]
    congr 1
    push_cast
    ring
  have hposSplit :
      (∑ k ∈ Finset.range L, posSeq k) +
          ∑' k : ℕ, posTail k =
        ∑' k : ℕ, posSeq k := by
    have h := hpos.sum_add_tsum_nat_add L
    rw [tsum_congr hpt]
    exact h
  have hnegSplit :
      (∑ k ∈ Finset.range L, negSeq k) +
          ∑' k : ℕ, negTail k =
        ∑' k : ℕ, negSeq k := by
    have h := hneg.sum_add_tsum_nat_add L
    rw [tsum_congr hnt]
    exact h
  have hposTailInj :
      Function.Injective (fun k : ℕ => ((L + 1 + k : ℕ) : ℤ)) := by
    intro a b hab
    have hab' : ((L + 1 + a : ℕ) : ℤ) = ((L + 1 + b : ℕ) : ℤ) := hab
    have hcast : L + 1 + a = L + 1 + b := by exact_mod_cast hab'
    omega
  have hnegTailInj :
      Function.Injective (fun k : ℕ => -((L + 1 + k : ℕ) : ℤ)) := by
    intro a b hab
    have hab' : ((L + 1 + a : ℕ) : ℤ) = ((L + 1 + b : ℕ) : ℤ) :=
      neg_inj.mp hab
    have hcast : L + 1 + a = L + 1 + b := by exact_mod_cast hab'
    omega
  have hposTailSummable : Summable posTail := by
    exact hf.comp_injective hposTailInj
  have hnegTailSummable : Summable negTail := by
    exact hf.comp_injective hnegTailInj
  have htailHas :
      HasSum (fun k : ℕ => posTail k + negTail k)
        ((∑' k : ℕ, posTail k) + ∑' k : ℕ, negTail k) :=
    hposTailSummable.hasSum.add hnegTailSummable.hasSum
  have htailSplit :
      (∑' k : ℕ, posTail k) + ∑' k : ℕ, negTail k =
        ∑' k : ℕ, highBandEtaSpectralIntegratedTail L x k := by
    have hd : ∀ k : ℕ,
        highBandEtaSpectralIntegratedTail L x k = posTail k + negTail k :=
      fun k => rfl
    rw [tsum_congr hd]
    exact htailHas.tsum_eq.symm
  have hnegFinite :
      (∑ k ∈ Finset.range L,
          highBandEtaSpectralPrimitiveMode
            (-((k + 1 : ℕ) : ℤ)) x) =
        ∑ k ∈ Finset.range L, negSeq k := by
    apply Finset.sum_congr rfl
    intro k _
    have e : (-((k : ℤ) + 1)) = -((k + 1 : ℕ) : ℤ) := by
      push_cast
      ring
    show _ = ∫ u in (-1 : ℝ)..x,
      highBandEtaFourierTerm (-((k : ℤ) + 1)) u
    rw [e]
    exact (highBandEtaFourierTerm_integral_eq_primitiveMode _ x).symm
  have hposFinite :
      (∑ k ∈ Finset.range L,
          highBandEtaSpectralPrimitiveMode
            ((k + 1 : ℕ) : ℤ) x) =
        ∑ k ∈ Finset.range L, posSeq k := by
    apply Finset.sum_congr rfl
    intro k _
    have e : ((k : ℤ) + 1) = ((k + 1 : ℕ) : ℤ) := by
      push_cast
      ring
    show _ = ∫ u in (-1 : ℝ)..x,
      highBandEtaFourierTerm ((k : ℤ) + 1) u
    rw [e]
    exact (highBandEtaFourierTerm_integral_eq_primitiveMode _ x).symm
  have hzero :
      highBandEtaSpectralPrimitiveMode 0 x = f 0 := by
    dsimp [f]
    exact (highBandEtaFourierTerm_integral_eq_primitiveMode 0 x).symm
  calc
    (highBandEtaPrimitive x : ℂ)
        = ∑' n : ℤ, f n := by
            exact highBandEtaPrimitive_eq_tsum_integrated_fourier
              x hxlo hxhi
    _ = (∑' k : ℕ, posSeq k) + f 0 +
          (∑' k : ℕ, negSeq k) := hwhole
    _ = ((∑ k ∈ Finset.range L, negSeq k) + f 0 +
          (∑ k ∈ Finset.range L, posSeq k)) +
          ((∑' k : ℕ, posTail k) + ∑' k : ℕ, negTail k) := by
          rw [← hposSplit, ← hnegSplit]
          abel
    _ = highBandEtaSpectralPrimitiveFiniteSum L x +
          ∑' k : ℕ, highBandEtaSpectralIntegratedTail L x k := by
          unfold highBandEtaSpectralPrimitiveFiniteSum
          rw [hnegFinite, hposFinite, hzero, ← htailSplit]
          try abel

/-- Uniform finite-mode primitive approximation error. The exact symmetric
truncation loses only the integrated positive and negative Fourier tails. -/
theorem highBandEtaSpectralPrimitiveFiniteSum_error :
    ∃ N₀ : ℕ, ∀ L : ℕ, ∀ x : ℝ,
      N₀ ≤ L → -1 ≤ x → x ≤ 1 →
      ‖(highBandEtaPrimitive x : ℂ) -
        highBandEtaSpectralPrimitiveFiniteSum L x‖ ≤
        2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
          (∑' k : ℕ, (((k + 1 : ℝ) ^ 2)⁻¹)) := by
  obtain ⟨N₀, htail⟩ :=
    highBandEtaSpectralIntegratedTail_norm_tsum_bound
  refine ⟨N₀, ?_⟩
  intro L x hL hxlo hxhi
  have hdecomp :=
    highBandEtaPrimitive_eq_finite_spectral_sum_add_tail
      L x hxlo hxhi
  have hsub :
      (highBandEtaPrimitive x : ℂ) -
          highBandEtaSpectralPrimitiveFiniteSum L x =
        ∑' k : ℕ, highBandEtaSpectralIntegratedTail L x k := by
    rw [hdecomp]
    ring
  rw [hsub]
  exact htail L x hL hxlo hxhi

end GFx
end ThreeTen
end DirichletDivisor


namespace DirichletDivisor
namespace ThreeTen
namespace GFx

/-- The real-valued primitive approximation obtained by taking the real
part of the exact symmetric spectral truncation. -/
noncomputable def highBandEtaSpectralPrimitiveFiniteSumReal
    (L : ℕ) (x : ℝ) : ℝ :=
  (highBandEtaSpectralPrimitiveFiniteSum L x).re

/-- Taking the real part does not enlarge the spectral truncation error.
This is the real-valued endpoint interface needed by the integrated cutoff. -/
theorem highBandEtaSpectralPrimitiveFiniteSumReal_error :
    ∃ N₀ : ℕ, ∀ L : ℕ, ∀ x : ℝ,
      N₀ ≤ L → -1 ≤ x → x ≤ 1 →
      |highBandEtaSpectralPrimitiveFiniteSumReal L x -
          highBandEtaPrimitive x| ≤
        2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
          (∑' k : ℕ, (((k + 1 : ℝ) ^ 2)⁻¹)) := by
  obtain ⟨N₀, hcomplex⟩ :=
    highBandEtaSpectralPrimitiveFiniteSum_error
  refine ⟨N₀, ?_⟩
  intro L x hL hxlo hxhi
  have hnorm := hcomplex L x hL hxlo hxhi
  have hreal :
      ((highBandEtaPrimitive x : ℂ) -
        highBandEtaSpectralPrimitiveFiniteSum L x).re =
        highBandEtaPrimitive x -
          highBandEtaSpectralPrimitiveFiniteSumReal L x := by
    simp [highBandEtaSpectralPrimitiveFiniteSumReal]
  calc
    |highBandEtaSpectralPrimitiveFiniteSumReal L x -
        highBandEtaPrimitive x|
      = |((highBandEtaPrimitive x : ℂ) -
          highBandEtaSpectralPrimitiveFiniteSum L x).re| := by
            rw [hreal]
            exact abs_sub_comm _ _
    _ ≤ ‖(highBandEtaPrimitive x : ℂ) -
          highBandEtaSpectralPrimitiveFiniteSum L x‖ :=
      Complex.abs_re_le_norm _
    _ ≤ 2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
          (∑' k : ℕ, (((k + 1 : ℝ) ^ 2)⁻¹)) := hnorm

end GFx
end ThreeTen
end DirichletDivisor


/-! ## Support clamping and the high-band Poisson weight -/

namespace DirichletDivisor
namespace ThreeTen
namespace GFx

/-- The anchored eta primitive vanishes to the left of the support. -/
theorem highBandEtaPrimitive_eq_zero_of_le_neg_one
    (x : ℝ) (hx : x ≤ -1) :
    highBandEtaPrimitive x = 0 := by
  have hzero :
      (∫ u in x..(-1 : ℝ), eta u) = 0 := by
    have hreplace :
        (∫ u in x..(-1 : ℝ), eta u) =
          ∫ u in x..(-1 : ℝ), (0 : ℝ) := by
      apply intervalIntegral.integral_congr
      intro u hu
      rw [Set.uIcc_of_le hx] at hu
      exact eta_eq_zero u (by
        rw [abs_of_nonpos (by linarith [hu.2])]
        linarith [hu.2])
    rw [hreplace]
    simp
  unfold highBandEtaPrimitive
  rw [intervalIntegral.integral_symm, hzero]
  simp

/-- The anchored eta primitive has reached its full mass to the right of
the support. -/
theorem highBandEtaPrimitive_eq_one_of_one_le
    (x : ℝ) (hx : 1 ≤ x) :
    highBandEtaPrimitive x = 1 := by
  have hsplit := intervalIntegral.integral_add_adjacent_intervals
    (eta_intervalIntegrable (-1 : ℝ) 1)
    (eta_intervalIntegrable 1 x)
  have hzero :
      (∫ u in (1 : ℝ)..x, eta u) = 0 := by
    have hreplace :
        (∫ u in (1 : ℝ)..x, eta u) =
          ∫ u in (1 : ℝ)..x, (0 : ℝ) := by
      apply intervalIntegral.integral_congr
      intro u hu
      rw [Set.uIcc_of_le hx] at hu
      exact eta_eq_zero u (by
        rw [abs_of_nonneg (by linarith [hu.1])]
        linarith [hu.1])
    rw [hreplace]
    simp
  unfold highBandEtaPrimitive
  rw [← hsplit, hzero, eta_integral]
  norm_num

/-- Spectral primitive evaluator with exact support clamping. Outside
[-1,1] it uses the exact saturated primitive values 0 and 1; inside the
support it uses the finite Fourier antiderivative sum. -/
noncomputable def highBandEtaSpectralPrimitiveFiniteSumClampedReal
    (L : ℕ) (x : ℝ) : ℝ :=
  if x ≤ -1 then 0
  else if 1 ≤ x then highBandEtaSpectralPrimitiveFiniteSumReal L 1
  else highBandEtaSpectralPrimitiveFiniteSumReal L x

/-- The clamped finite spectral primitive has the same uniform
stretched-exponential error on the entire real line as on the fundamental
interval. -/
theorem highBandEtaSpectralPrimitiveFiniteSumClampedReal_error :
    ∃ N₀ : ℕ, ∀ L : ℕ, ∀ x : ℝ,
      N₀ ≤ L →
      |highBandEtaSpectralPrimitiveFiniteSumClampedReal L x -
          highBandEtaPrimitive x| ≤
        2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
          (∑' k : ℕ, (((k + 1 : ℝ) ^ 2)⁻¹)) := by
  obtain ⟨N₀, hinside⟩ :=
    highBandEtaSpectralPrimitiveFiniteSumReal_error
  refine ⟨N₀, ?_⟩
  intro L x hL
  by_cases hxlo : x ≤ -1
  · simp [highBandEtaSpectralPrimitiveFiniteSumClampedReal,
      hxlo, highBandEtaPrimitive_eq_zero_of_le_neg_one x hxlo]
    first
      | positivity
      | exact mul_nonneg (by positivity) (tsum_nonneg fun k => by positivity)
  · by_cases hxhi : 1 ≤ x
    · have hendpoint := hinside L 1 hL (by norm_num) le_rfl
      rw [highBandEtaPrimitive_eq_one_of_one_le 1 le_rfl] at hendpoint
      simpa [highBandEtaSpectralPrimitiveFiniteSumClampedReal,
        hxlo, hxhi, highBandEtaPrimitive_eq_one_of_one_le x hxhi] using
          hendpoint
    · have hxlo' : -1 ≤ x := le_of_not_ge hxlo
      have hxhi' : x ≤ 1 := le_of_not_ge hxhi
      simpa [highBandEtaSpectralPrimitiveFiniteSumClampedReal,
        hxlo, hxhi] using hinside L x hL hxlo' hxhi'

/-- The complete high-band Poisson weight built from the support-clamped
finite spectral primitive. -/
noncomputable def highBandKernelWeightFromSpectralPrimitive
    (L : ℕ) (v : ℝ) : ℝ :=
  highBandKernelWeightFromPrimitive
    (highBandEtaSpectralPrimitiveFiniteSumClampedReal L) v

/-- The finite spectral primitive now gives an explicit approximation to
the full high-band Poisson weight, including the endpoint regions where
the primitive has saturated outside [-1,1]. -/
theorem highBandKernelWeightFromSpectralPrimitive_error :
    ∃ N₀ : ℕ, ∀ L : ℕ, ∀ v : ℝ,
      N₀ ≤ L → 2 / 3 ≤ v → v ≤ 2 →
      |highBandKernelWeightFromSpectralPrimitive L v -
          highThetaBand v * v ^ (-2 : ℝ)| ≤
        (9 / 2 : ℝ) * (2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
          (∑' k : ℕ, (((k + 1 : ℝ) ^ 2)⁻¹))) := by
  obtain ⟨N₀, hprimitive⟩ :=
    highBandEtaSpectralPrimitiveFiniteSumClampedReal_error
  refine ⟨N₀, ?_⟩
  intro L v hL hvlo hvhi
  let ε : ℝ :=
    2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
      (∑' k : ℕ, (((k + 1 : ℝ) ^ 2)⁻¹))
  have hseriesNonneg :
      0 ≤ (∑' k : ℕ, (((k + 1 : ℝ) ^ 2)⁻¹)) :=
    tsum_nonneg (fun k => by positivity)
  have hε : 0 ≤ ε := by
    dsimp [ε]
    exact mul_nonneg (by positivity) hseriesNonneg
  have hprimitive' : ∀ x : ℝ,
      |highBandEtaSpectralPrimitiveFiniteSumClampedReal L x -
          highBandEtaPrimitive x| ≤ ε := by
    intro x
    simpa [ε] using hprimitive L x hL
  have hweight :=
    highBandKernelWeightFromPrimitive_error
      (highBandEtaSpectralPrimitiveFiniteSumClampedReal L)
      ε v hε hvlo hvhi hprimitive'
  simpa [highBandKernelWeightFromSpectralPrimitive, ε] using hweight

end GFx
end ThreeTen
end DirichletDivisor


/-! ## An explicit logarithmic-squared cutoff -/

namespace DirichletDivisor
namespace ThreeTen
namespace GFx

/-- Fixed threshold after which the uniform integrated Fourier tail bound
holds. -/
noncomputable def highBandEtaSpectralPrimitiveCutoffThreshold : ℕ :=
  Classical.choose highBandEtaSpectralPrimitiveFiniteSumClampedReal_error

/-- The finite spectral cutoff is the larger of the analytic tail threshold
and ceil(9(log N)^2). -/
noncomputable def highBandEtaSpectralPrimitiveLogCutoff
    (N : ℕ) : ℕ :=
  max highBandEtaSpectralPrimitiveCutoffThreshold
    (Nat.ceil (9 * (Real.log (N : ℝ)) ^ 2))

/-- With the logarithmic-squared cutoff, the uniform primitive error is at
most N^(-2) for all sufficiently large N. -/
theorem highBandEtaSpectralPrimitiveLogCutoff_error :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N : ℕ, ∀ x : ℝ,
        N₀ ≤ (N : ℝ) →
        |highBandEtaSpectralPrimitiveFiniteSumClampedReal
            (highBandEtaSpectralPrimitiveLogCutoff N) x -
          highBandEtaPrimitive x| ≤
          (N : ℝ) ^ (-2 : ℝ) := by
  let S : ℝ := ∑' k : ℕ, (((k + 1 : ℝ) ^ 2)⁻¹)
  let C : ℝ := 2 ^ 17 * S
  have hS : 0 ≤ S :=
    tsum_nonneg (fun k => by positivity)
  have hC : 0 ≤ C := by
    dsimp [C]
    positivity
  have hprimitive :=
    Classical.choose_spec
      highBandEtaSpectralPrimitiveFiniteSumClampedReal_error
  refine ⟨max 2 C, le_max_left _ _, ?_⟩
  intro N x hN
  let L : ℕ := highBandEtaSpectralPrimitiveLogCutoff N
  let X : ℝ := 9 * (Real.log (N : ℝ)) ^ 2
  have hNlarge : 2 ≤ (N : ℝ) :=
    le_trans (le_max_left 2 C) hN
  have hNpos : 0 < (N : ℝ) := by linarith
  have hNge1 : 1 ≤ (N : ℝ) := by linarith
  have hlog : 0 ≤ Real.log (N : ℝ) :=
    Real.log_nonneg hNge1
  have hLthreshold :
      highBandEtaSpectralPrimitiveCutoffThreshold ≤ L := by
    dsimp [L, highBandEtaSpectralPrimitiveLogCutoff]
    exact Nat.le_max_left _ _
  have hLceil :
      Nat.ceil X ≤ L := by
    dsimp [L, X, highBandEtaSpectralPrimitiveLogCutoff]
    exact Nat.le_max_right _ _
  have hXnonneg : 0 ≤ X := by
    dsimp [X]
    positivity
  have hceil :
      X ≤ (Nat.ceil X : ℝ) := by
    exact Nat.le_ceil X
  have hceilL : (Nat.ceil X : ℝ) ≤ (L : ℝ) := by
    exact_mod_cast hLceil
  have hXL : X ≤ (L : ℝ) :=
    le_trans hceil hceilL
  have hrootX : 3 * Real.log (N : ℝ) ≤ Real.sqrt X := by
    have hsq : (3 * Real.log (N : ℝ)) ^ 2 = X := by
      dsimp [X]
      ring
    have hleftNonneg : 0 ≤ 3 * Real.log (N : ℝ) := by positivity
    rw [← hsq, Real.sqrt_sq hleftNonneg]
  have hrootL :
      3 * Real.log (N : ℝ) ≤ Real.sqrt (L : ℝ) :=
    le_trans hrootX (Real.sqrt_le_sqrt hXL)
  have hExp :
      Real.exp (-3 * Real.log (N : ℝ)) =
        (N : ℝ) ^ (-3 : ℝ) := by
    rw [Real.rpow_def_of_pos hNpos]
    congr 1
    ring
  have hExpBound :
      Real.exp (-Real.sqrt (L : ℝ)) ≤
        (N : ℝ) ^ (-3 : ℝ) := by
    calc
      Real.exp (-Real.sqrt (L : ℝ))
          ≤ Real.exp (-3 * Real.log (N : ℝ)) :=
            Real.exp_le_exp.mpr (by linarith)
      _ = (N : ℝ) ^ (-3 : ℝ) := hExp
  have hprimitive' :=
    hprimitive L x hLthreshold
  have hprimitiveC :
      |highBandEtaSpectralPrimitiveFiniteSumClampedReal L x -
          highBandEtaPrimitive x| ≤
        C * Real.exp (-Real.sqrt (L : ℝ)) := by
    simpa [C, S, mul_comm, mul_left_comm, mul_assoc] using hprimitive'
  have hCN : C ≤ (N : ℝ) :=
    le_trans (le_max_right 2 C) hN
  have hpowNonneg : 0 ≤ (N : ℝ) ^ (-3 : ℝ) :=
    Real.rpow_nonneg hNpos.le _
  have hpow :
      (N : ℝ) ^ (-3 : ℝ) * (N : ℝ) =
        (N : ℝ) ^ (-2 : ℝ) := by
    calc
      (N : ℝ) ^ (-3 : ℝ) * (N : ℝ)
          = (N : ℝ) ^ (-3 : ℝ) * (N : ℝ) ^ (1 : ℝ) := by
              rw [Real.rpow_one]
      _ = (N : ℝ) ^ ((-3 : ℝ) + 1) := by
            rw [← Real.rpow_add hNpos]
      _ = (N : ℝ) ^ (-2 : ℝ) := by congr 1 <;> norm_num
  calc
    |highBandEtaSpectralPrimitiveFiniteSumClampedReal L x -
        highBandEtaPrimitive x|
      ≤ C * Real.exp (-Real.sqrt (L : ℝ)) := hprimitiveC
    _ ≤ C * (N : ℝ) ^ (-3 : ℝ) :=
      mul_le_mul_of_nonneg_left hExpBound hC
    _ ≤ (N : ℝ) ^ (-2 : ℝ) := by
      calc
        C * (N : ℝ) ^ (-3 : ℝ)
            ≤ (N : ℝ) * (N : ℝ) ^ (-3 : ℝ) :=
              mul_le_mul_of_nonneg_right hCN hpowNonneg
        _ = (N : ℝ) ^ (-3 : ℝ) * (N : ℝ) := by ring
        _ = (N : ℝ) ^ (-2 : ℝ) := hpow

/-- The same logarithmic-squared spectral cutoff gives an N^(-2) error
for the complete high-band Poisson weight. -/
theorem highBandKernelWeightFromSpectralPrimitiveLogCutoff_error :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N : ℕ, ∀ v : ℝ,
        N₀ ≤ (N : ℝ) →
        2 / 3 ≤ v → v ≤ 2 →
        |highBandKernelWeightFromSpectralPrimitive
            (highBandEtaSpectralPrimitiveLogCutoff N) v -
          highThetaBand v * v ^ (-2 : ℝ)| ≤
          (9 / 2 : ℝ) * (N : ℝ) ^ (-2 : ℝ) := by
  obtain ⟨N₀, hprimitive⟩ :=
    highBandEtaSpectralPrimitiveLogCutoff_error
  refine ⟨N₀, hprimitive.1, ?_⟩
  intro N v hN hvlo hvhi
  let ε : ℝ := (N : ℝ) ^ (-2 : ℝ)
  have hNpos : 0 < (N : ℝ) := by
    have hNlarge : 2 ≤ (N : ℝ) := le_trans hprimitive.1 hN
    linarith
  have hε : 0 ≤ ε := by
    dsimp [ε]
    exact Real.rpow_nonneg hNpos.le _
  have hprimitive' : ∀ x : ℝ,
      |highBandEtaSpectralPrimitiveFiniteSumClampedReal
          (highBandEtaSpectralPrimitiveLogCutoff N) x -
        highBandEtaPrimitive x| ≤ ε := by
    intro x
    simpa [ε] using hprimitive.2 N x hN
  have hweight :=
    highBandKernelWeightFromPrimitive_error
      (highBandEtaSpectralPrimitiveFiniteSumClampedReal
        (highBandEtaSpectralPrimitiveLogCutoff N))
      ε v hε hvlo hvhi hprimitive'
  simpa [highBandKernelWeightFromSpectralPrimitive, ε] using hweight

end GFx
end ThreeTen
end DirichletDivisor
