module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralParameterSchedule

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- The generated fixed-point trapezoid table at an exact signed dyadic
frequency X/2^s. This is the reusable kernel table before any real-frequency
grid rounding. -/
noncomputable def highBandEtaSpectralKernelDyadicValue
    (N : ℕ) (X : ℤ) : ℝ :=
  highBandKernelFixedPointTrapezoidValue
    (highBandEtaSpectralOutputBits N)
    (highBandKernelDyadicNodeCount (N : ℝ))
    (fun j =>
      highBandKernelFixedPointSample
        (highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralKernelNodeWeightFixedPoint
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralPrimitiveCutoff N)
          (highBandKernelDyadicNodeCount (N : ℝ)) j)
        (highBandEtaSpectralKernelNodePhaseSignedFixedPoint
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralPhaseModeCutoff N)
          (highBandEtaSpectralFrequencyBits N)
          (highBandKernelDyadicNodeCount (N : ℝ)) j X))

/-- The scheduled fixed-point arithmetic remainder is independent of the
frequency index. The frequency-dependent part of the error is only the
noncentral Fourier-alias series. -/
noncomputable def highBandEtaSpectralKernelArithmeticRemainder
    (N : ℕ) : ℝ :=
  (4 / 3 : ℝ) *
    (1 / 2 ^ highBandEtaSpectralOutputBits N +
      highBandEtaSpectralKernelNodeWeightErrorBound
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralPrimitiveCutoff N) *
        (1 +
          highBandEtaSpectralPrimitivePhaseErrorBound
            (highBandEtaSpectralPiBits N)
            (highBandEtaSpectralRangeBits N)
            (highBandEtaSpectralPhaseModeCutoff N)) +
      (9 / 4 : ℝ) *
        highBandEtaSpectralPrimitivePhaseErrorBound
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralPhaseModeCutoff N))

/-- Uniform scheduled error at an exact signed dyadic frequency in the
one-cell-expanded active window. -/
theorem highBandEtaSpectralKernelDyadicScheduledError :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ (N : ℝ) →
        ∀ X : ℤ,
          |(X : ℝ) /
              2 ^ highBandEtaSpectralFrequencyBits N| ≤
            highBandEtaSpectralFrequencyEnvelope N +
              1 / 2 ^ highBandEtaSpectralFrequencyBits N →
          |highBandKernel ((X : ℝ) /
                2 ^ highBandEtaSpectralFrequencyBits N) -
            highBandEtaSpectralKernelDyadicValue N X| ≤
          highBandKernelAliasPairSeries
              ((3 / 4 : ℝ) *
                (highBandKernelDyadicNodeCount (N : ℝ) : ℝ))
              ((X : ℝ) /
                2 ^ highBandEtaSpectralFrequencyBits N) +
            highBandEtaSpectralKernelArithmeticRemainder N := by
  obtain ⟨N₀, hN₀, hscheduled⟩ :=
    highBandEtaSpectralKernelTrapezoidScheduledError
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN X hX
  have h := hscheduled N hN X hX
  simpa [highBandEtaSpectralKernelDyadicValue,
    highBandEtaSpectralKernelArithmeticRemainder] using h

/-- Generated fixed-point kernel evaluated at the lower dyadic rational
frequency with mesh 2^-s. The floor index is signed, so negative frequencies
are represented without a separate sign convention. -/
noncomputable def highBandEtaSpectralKernelFloorGridValue
    (N : ℕ) (ξ : ℝ) : ℝ :=
  highBandEtaSpectralKernelDyadicValue N
    (highBandKernelFloorGridIndex
      (2 ^ highBandEtaSpectralFrequencyBits N) ξ)

/-- The lower floor-grid point differs from the target real frequency by
at most one mesh width and lies in the frequency window enlarged by that
same width. -/
theorem highBandEtaSpectralKernelFloorGrid_bracket
    (N : ℕ) (ξ U : ℝ)
    (hU : 0 ≤ U) (hξ : |ξ| ≤ U) :
    |ξ -
        ((highBandKernelFloorGridIndex
            (2 ^ highBandEtaSpectralFrequencyBits N) ξ : ℝ) /
          2 ^ highBandEtaSpectralFrequencyBits N)| ≤
        1 / 2 ^ highBandEtaSpectralFrequencyBits N ∧
    |((highBandKernelFloorGridIndex
            (2 ^ highBandEtaSpectralFrequencyBits N) ξ : ℝ) /
          2 ^ highBandEtaSpectralFrequencyBits N)| ≤
        U + 1 / 2 ^ highBandEtaSpectralFrequencyBits N := by
  let s := highBandEtaSpectralFrequencyBits N
  let q : ℕ := 2 ^ s
  let X : ℤ := highBandKernelFloorGridIndex q ξ
  let ξgrid : ℝ := (X : ℝ) / 2 ^ s
  have hq : 0 < q := by dsimp [q]; positivity
  have hqCast : (q : ℝ) = (2 : ℝ) ^ s := by
    dsimp [q]
    norm_num
  have hbracket := highBandKernelFloorGrid_bracket q hq ξ
  have hgrid : ξgrid = highBandKernelFloorGrid q ξ := by
    simp [ξgrid, X, q, hqCast, highBandKernelFloorGrid]
  have hbracket' :
      ξgrid ≤ ξ ∧ ξ ≤ ξgrid + 1 / (2 : ℝ) ^ s := by
    constructor
    · rw [hgrid]
      exact hbracket.1
    · rw [hgrid]
      have h2 := hbracket.2
      rw [hqCast] at h2
      exact h2
  have hmesh : 0 ≤ 1 / (2 : ℝ) ^ s := by positivity
  have herr : |ξ - ξgrid| ≤ 1 / (2 : ℝ) ^ s := by
    rw [abs_le]
    constructor <;> linarith [hbracket'.1, hbracket'.2]
  have hgridBound : |ξgrid| ≤ U + 1 / (2 : ℝ) ^ s := by
    rw [abs_le]
    constructor
    · have hξlo := (abs_le.mp hξ).1
      linarith [hbracket'.2]
    · have hξhi := (abs_le.mp hξ).2
      linarith [hbracket'.1]
  exact ⟨herr, hgridBound⟩

/-- Arbitrary real frequencies in the active high-band window are now
handled by the spectral fixed-point evaluator. The only additional error
beyond the dyadic kernel certificate is the 12*pi Lipschitz loss from the
single floor-grid rounding. -/
theorem highBandEtaSpectralKernelFloorGridUniformError :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ (N : ℝ) →
        ∀ ξ : ℝ,
          |ξ| ≤ highBandEtaSpectralFrequencyEnvelope N →
          |highBandKernel ξ -
              highBandEtaSpectralKernelFloorGridValue N ξ| ≤
            12 * Real.pi /
                2 ^ highBandEtaSpectralFrequencyBits N +
              highBandKernelAliasPairSeries
                ((3 / 4 : ℝ) *
                  (highBandKernelDyadicNodeCount (N : ℝ) : ℝ))
                (highBandKernelFloorGrid
                  (2 ^ highBandEtaSpectralFrequencyBits N) ξ) +
              highBandEtaSpectralKernelArithmeticRemainder N := by
  obtain ⟨N₀, hN₀, hdyadic⟩ :=
    highBandEtaSpectralKernelDyadicScheduledError
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN ξ hξ
  let s := highBandEtaSpectralFrequencyBits N
  let q : ℕ := 2 ^ s
  let X : ℤ := highBandKernelFloorGridIndex q ξ
  let ξgrid : ℝ := highBandKernelFloorGrid q ξ
  have hU : 0 ≤ highBandEtaSpectralFrequencyEnvelope N := by
    dsimp [highBandEtaSpectralFrequencyEnvelope]
    positivity
  have hbracket :=
    highBandEtaSpectralKernelFloorGrid_bracket N ξ
      (highBandEtaSpectralFrequencyEnvelope N) hU hξ
  have hq : 0 < q := by dsimp [q]; positivity
  have hqCast : (q : ℝ) = (2 : ℝ) ^ s := by
    dsimp [q, s]
    norm_num
  have hXi :
      ξgrid = (X : ℝ) / (2 : ℝ) ^ s := by
    dsimp [ξgrid, X]
    unfold highBandKernelFloorGrid
    rw [hqCast]
  have hfloorErr :
      |ξ - ξgrid| ≤ 1 / (2 : ℝ) ^ s := by
    have h1 := hbracket.1
    rw [hXi]
    exact h1
  have hkernelGrid :
      |highBandKernel ξ - highBandKernel ξgrid| ≤
        12 * Real.pi / (2 : ℝ) ^ s := by
    have h := highBandKernel_grid_error ξ ξgrid
      (1 / (2 : ℝ) ^ s) hfloorErr
    have e : 12 * Real.pi * (1 / (2 : ℝ) ^ s) = 12 * Real.pi / (2 : ℝ) ^ s := by
      ring
    rw [e] at h
    exact h
  have hdyadic' :
      |highBandKernel ξgrid -
          highBandEtaSpectralKernelDyadicValue N X| ≤
        highBandKernelAliasPairSeries
            ((3 / 4 : ℝ) *
              (highBandKernelDyadicNodeCount (N : ℝ) : ℝ)) ξgrid +
          highBandEtaSpectralKernelArithmeticRemainder N := by
    have hfrequency :
        |(X : ℝ) / (2 : ℝ) ^ s| ≤
          highBandEtaSpectralFrequencyEnvelope N +
            1 / 2 ^ highBandEtaSpectralFrequencyBits N := by
      exact hbracket.2
    have h := hdyadic N hN X hfrequency
    rw [hXi]
    exact h
  have hvalue :
      highBandEtaSpectralKernelFloorGridValue N ξ =
        highBandEtaSpectralKernelDyadicValue N X := by
    rfl
  rw [hvalue]
  calc
    |highBandKernel ξ -
        highBandEtaSpectralKernelDyadicValue N X|
      ≤ |highBandKernel ξ - highBandKernel ξgrid| +
          |highBandKernel ξgrid -
            highBandEtaSpectralKernelDyadicValue N X| :=
        abs_sub_le _ _ _
    _ ≤ 12 * Real.pi / 2 ^ s +
          (highBandKernelAliasPairSeries
              ((3 / 4 : ℝ) *
                (highBandKernelDyadicNodeCount (N : ℝ) : ℝ)) ξgrid +
            highBandEtaSpectralKernelArithmeticRemainder N) :=
      add_le_add hkernelGrid hdyadic'
    _ = 12 * Real.pi /
          2 ^ highBandEtaSpectralFrequencyBits N +
          highBandKernelAliasPairSeries
            ((3 / 4 : ℝ) *
              (highBandKernelDyadicNodeCount (N : ℝ) : ℝ))
            (highBandKernelFloorGrid
              (2 ^ highBandEtaSpectralFrequencyBits N) ξ) +
          highBandEtaSpectralKernelArithmeticRemainder N := by
        simp [s, ξgrid, X, q, highBandKernelFloorGridIndex,
          highBandKernelFloorGrid]
        ring

end ThreeTen
end DirichletDivisor
