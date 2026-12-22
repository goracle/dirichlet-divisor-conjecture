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
  highBandEtaSpectralKernelTrapezoidValueWithPis
    (highBandEtaSpectralGridExponent N)
    (highBandEtaSpectralArgumentBits N)
    (highBandEtaSpectralPiBits N)
    (highBandEtaSpectralRangeBits N)
    (highBandEtaSpectralPrimitiveCutoff N)
    (highBandEtaSpectralPhaseModeCutoff N)
    (highBandEtaSpectralFrequencyBits N)
    (highBandKernelDyadicNodeCount (N : ℝ))
    X
    (piFx (highBandEtaSpectralPiBits N))
    (piFx (highBandEtaSpectralOutputBits N))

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
    highBandEtaSpectralKernelTrapezoidScheduledErrorWithPis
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



/-! ## Explicit uniform kernel remainder and pair-sum transfer -/

/-- The alias and arithmetic remainder after replacing the real frequency
by its lower dyadic floor-grid point. -/
noncomputable def highBandEtaSpectralKernelGlobalFloorGridError
    (N : ℕ) : ℝ :=
  12 * Real.pi /
      2 ^ highBandEtaSpectralFrequencyBits N +
    2 * highBandAliasFourierConstant *
      Real.exp
        (-Real.sqrt
          (highBandKernelDyadicNodeCount (N : ℝ) : ℝ) / 4) *
      (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) +
    highBandEtaSpectralKernelArithmeticRemainder N

/-- All terms in the explicit floor-grid kernel remainder are nonnegative. -/
theorem highBandEtaSpectralKernelGlobalFloorGridError_nonneg
    (N : ℕ) :
    0 ≤ highBandEtaSpectralKernelGlobalFloorGridError N := by
  have hseries :
      0 ≤ (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) :=
    tsum_nonneg (fun n => by positivity)
  have hweight :=
    highBandEtaSpectralKernelNodeWeightErrorBound_nonneg
      (highBandEtaSpectralGridExponent N)
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N)
      (highBandEtaSpectralPrimitiveCutoff N)
  have hphase :=
    highBandEtaSpectralPrimitivePhaseErrorBound_nonneg
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N)
      (highBandEtaSpectralPhaseModeCutoff N)
  have hArithmetic :
      0 ≤ highBandEtaSpectralKernelArithmeticRemainder N := by
    unfold highBandEtaSpectralKernelArithmeticRemainder
    positivity
  unfold highBandEtaSpectralKernelGlobalFloorGridError
  have h1 : 0 ≤ 12 * Real.pi / (2 : ℝ) ^ highBandEtaSpectralFrequencyBits N := by
    positivity
  have h2 : 0 ≤ 2 * highBandAliasFourierConstant *
      Real.exp
        (-Real.sqrt
          (highBandKernelDyadicNodeCount (N : ℝ) : ℝ) / 4) *
      (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) :=
    mul_nonneg
      (mul_nonneg (mul_nonneg (by norm_num) highBandAliasFourierConstant_pos.le)
        (Real.exp_pos _).le) hseries
  exact add_nonneg (add_nonneg h1 h2) hArithmetic

/-- The arbitrary-real floor-grid evaluator has a fully explicit,
frequency-independent error bound. The continuous Fourier alias series
has been replaced by its square-root-exponential majorant. -/
theorem highBandEtaSpectralKernelFloorGridUniformError_explicit :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ (N : ℝ) →
        ∀ ξ : ℝ,
          |ξ| ≤ highBandEtaSpectralFrequencyEnvelope N →
          |highBandKernel ξ -
              highBandEtaSpectralKernelFloorGridValue N ξ| ≤
            highBandEtaSpectralKernelGlobalFloorGridError N := by
  obtain ⟨Nfloor, hNfloor, hfloor⟩ :=
    highBandEtaSpectralKernelFloorGridUniformError
  let N₀ : ℝ := max Nfloor highBandKernelTrapezoidN0
  have hN₀ : 2 ≤ N₀ := by
    dsimp [N₀]
    exact le_trans hNfloor (le_max_left _ _)
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN ξ hξ
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let s := highBandEtaSpectralFrequencyBits N
  let U := highBandEtaSpectralFrequencyEnvelope N
  let aliasM : ℝ := (3 / 4 : ℝ) * (M : ℝ)
  let Ugrid : ℝ := U + 1 / (2 : ℝ) ^ s
  have hNfloor' : Nfloor ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) hN
  have hNkernel : highBandKernelTrapezoidN0 ≤ (N : ℝ) :=
    le_trans (le_max_right _ _) hN
  have hNexp : Real.exp 2 ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) hNkernel
  have hlog : 2 ≤ Real.log (N : ℝ) := by
    have h := Real.log_le_log (Real.exp_pos 2) hNexp
    simpa using h
  have hMlower :
      256 * (Real.log (N : ℝ)) ^ 2 ≤ (M : ℝ) := by
    dsimp [M]
    exact highBandKernelDyadicNodeCount_lower (N : ℝ)
  have hM256Real : (256 : ℝ) ≤ (M : ℝ) := by
    have hlogSq : (4 : ℝ) ≤ (Real.log (N : ℝ)) ^ 2 := by
      have h := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 2)
        hlog 2
      nlinarith
    calc
      (256 : ℝ) ≤ 256 * (Real.log (N : ℝ)) ^ 2 := by nlinarith
      _ ≤ (M : ℝ) := hMlower
  have hM256 : 256 ≤ M := by exact_mod_cast hM256Real
  have hMpos : 0 < (M : ℝ) := by positivity
  have haliasMpos : 0 < aliasM := by
    dsimp [aliasM]
    positivity
  have hU : 0 ≤ U := by
    dsimp [U, highBandEtaSpectralFrequencyEnvelope]
    positivity
  have hspos : 0 < (2 : ℝ) ^ s := by positivity
  have hdelta : 1 / (2 : ℝ) ^ s ≤ 1 := by
    apply (div_le_iff₀ hspos).2
    have hpow : 1 ≤ (2 : ℝ) ^ s := one_le_pow₀ (by norm_num)
    linarith
  have hUeq : 8 * U = 72 * (Real.log (N : ℝ)) ^ 2 := by
    dsimp [U, highBandEtaSpectralFrequencyEnvelope]
    ring
  have hwindow : 8 * Ugrid ≤ 3 * (M : ℝ) := by
    have hlogSq : (4 : ℝ) ≤ (Real.log (N : ℝ)) ^ 2 := by
      have h := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 2)
        hlog 2
      nlinarith
    have hbase :
        72 * (Real.log (N : ℝ)) ^ 2 + 8 ≤
          768 * (Real.log (N : ℝ)) ^ 2 := by
      nlinarith
    calc
      8 * Ugrid = 8 * U + 8 / (2 : ℝ) ^ s := by
        dsimp [Ugrid]
        ring
      _ ≤ 72 * (Real.log (N : ℝ)) ^ 2 + 8 := by
        rw [hUeq]
        have h8 : 8 / (2 : ℝ) ^ s ≤ 8 := by
          have h := mul_le_mul_of_nonneg_left hdelta (by norm_num : (0 : ℝ) ≤ 8)
          have e : 8 / (2 : ℝ) ^ s = 8 * (1 / (2 : ℝ) ^ s) := by ring
          linarith
        linarith
      _ ≤ 768 * (Real.log (N : ℝ)) ^ 2 := hbase
      _ = 3 * (256 * (Real.log (N : ℝ)) ^ 2) := by ring
      _ ≤ 3 * (M : ℝ) :=
        mul_le_mul_of_nonneg_left hMlower (by norm_num)
  have hAliasWindow : 2 * Ugrid ≤ aliasM := by
    dsimp [aliasM]
    linarith [hwindow]
  have hAliasScale :
      8 ≤ highBandAliasScale aliasM := by
    dsimp [aliasM]
    rw [highBandAliasScale_three_quarter M]
    have hroot : (16 : ℝ) ≤ Real.sqrt (M : ℝ) := by
      have h := Real.sqrt_le_sqrt hM256Real
      norm_num at h
      exact h
    linarith
  have hgridBracket :=
    highBandEtaSpectralKernelFloorGrid_bracket N ξ U hU hξ
  let ξgrid := highBandKernelFloorGrid
    (2 ^ highBandEtaSpectralFrequencyBits N) ξ
  have hgridFreq : |ξgrid| ≤ Ugrid := by
    show |highBandKernelFloorGrid (2 ^ highBandEtaSpectralFrequencyBits N) ξ| ≤
      U + 1 / (2 : ℝ) ^ highBandEtaSpectralFrequencyBits N
    unfold highBandKernelFloorGrid
    push_cast
    exact hgridBracket.2
  have hgridError := hfloor N hNfloor' ξ hξ
  have hUgrid : 0 ≤ Ugrid := add_nonneg hU (by positivity)
  have halias :=
    highBandKernelAliasPairSeries_le_explicit
      aliasM Ugrid ξgrid haliasMpos hUgrid hAliasWindow
      hgridFreq hAliasScale
  have hscaleEq :
      highBandAliasScale aliasM =
        Real.sqrt (M : ℝ) / 2 := by
    dsimp [aliasM]
    exact highBandAliasScale_three_quarter M
  have halias' :
      highBandKernelAliasPairSeries aliasM ξgrid ≤
        2 * highBandAliasFourierConstant *
          Real.exp (-Real.sqrt (M : ℝ) / 4) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
    have h := halias
    rw [hscaleEq,
      show -(Real.sqrt (M : ℝ) / 2) / 2 =
        -Real.sqrt (M : ℝ) / 4 by ring] at h
    exact h
  unfold highBandEtaSpectralKernelGlobalFloorGridError
  dsimp [M, s, aliasM, ξgrid] at *
  linarith [hgridError, halias']

/-- The concrete scheduled kernel evaluator propagates through every
high-band dyadic interior. It pays exactly the existing once-per-product
factorization-pair budget, not a new pair set for each band. -/
theorem highBandEtaSpectralDyadicInteriorPairSumError :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N Y : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        |(∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1)),
              highBandPairKernelContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p) -
          (∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1)),
              highBandPairKernelApproxContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p
                (highBandEtaSpectralKernelFloorGridValue N))| ≤
          (N : ℝ) *
            highBandEtaSpectralKernelGlobalFloorGridError N := by
  obtain ⟨Nfloor, hNfloor, hfloor⟩ :=
    highBandEtaSpectralKernelFloorGridUniformError_explicit
  obtain ⟨Cpair, Npair, hCpair, hNpair, hpair⟩ :=
    highBandDyadicPairBudget_le_self
  let N₀ : ℝ := max Nfloor Npair
  have hN₀ : 2 ≤ N₀ := by
    dsimp [N₀]
    exact le_trans hNfloor (le_max_left _ _)
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y H hN hY hH
  have hNfloor' : Nfloor ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) hN
  have hNpair' : Npair ≤ (N : ℝ) :=
    le_trans (le_max_right _ _) hN
  have hNreal : 0 < (N : ℝ) :=
    lt_of_lt_of_le (by linarith [hN₀]) hN
  have hHpos : 0 < H :=
    lt_of_lt_of_le (Real.rpow_pos_of_pos hNreal _) hH
  let U : ℝ := 9 * (Real.log (N : ℝ)) ^ 2
  let ε : ℝ := highBandEtaSpectralKernelGlobalFloorGridError N
  have hU : 0 ≤ U := by dsimp [U]; positivity
  have hε : 0 ≤ ε := by
    dsimp [ε]
    exact highBandEtaSpectralKernelGlobalFloorGridError_nonneg N
  have happrox : ∀ ξ : ℝ, |ξ| ≤ U →
      |highBandKernel ξ -
        highBandEtaSpectralKernelFloorGridValue N ξ| ≤ ε := by
    intro ξ hξ
    have h := hfloor N hNfloor' ξ (by simpa [U,
      highBandEtaSpectralFrequencyEnvelope] using hξ)
    simpa [ε] using h
  have hsum :=
    highBandDyadicInteriorPairSet_fixedPointKernel_sum_error
      N Y U H ε (highBandFiniteBandCount N)
      (highBandEtaSpectralKernelFloorGridValue N)
      hHpos hU hε happrox
  have hbudget :
      (highBandFiniteBandCount N : ℝ) *
        ((highBandFactorizationPairSet N Y U H).card : ℝ) *
          ((Y : ℝ) / H) ≤ (N : ℝ) := by
    have h := hpair N Y H hNpair' hY hH
    simpa [U] using h
  calc
    |(∑ j ∈ Finset.range (highBandFiniteBandCount N),
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range (highBandFiniteBandCount N),
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p
            (highBandEtaSpectralKernelFloorGridValue N))|
      ≤ (highBandFiniteBandCount N : ℝ) *
          ((highBandFactorizationPairSet N Y U H).card : ℝ) *
            ((Y : ℝ) / H) * ε := hsum
    _ ≤ (N : ℝ) * ε :=
      mul_le_mul_of_nonneg_right hbudget hε
    _ = (N : ℝ) *
        highBandEtaSpectralKernelGlobalFloorGridError N := by rfl



/-- Exponential tails dominate reciprocal powers of N once their exponent
dominates the corresponding multiple of log N. -/
theorem highBandEtaSpectral_exp_neg_le_inv_pow
    (N m : ℕ) (hN : 1 ≤ N) (x : ℝ)
    (hx : (m : ℝ) * Real.log (N : ℝ) ≤ x) :
    Real.exp (-x) ≤ 1 / (N : ℝ) ^ m := by
  have hNpos : 0 < (N : ℝ) := by exact_mod_cast (by omega : 0 < N)
  have hpow : 0 < (N : ℝ) ^ m := by positivity
  have hlogPow :
      Real.log ((N : ℝ) ^ m) =
        (m : ℝ) * Real.log (N : ℝ) := by
    rw [Real.log_pow]
  have hlogInv :
      Real.log (((N : ℝ) ^ m)⁻¹) =
        -((m : ℝ) * Real.log (N : ℝ)) := by
    rw [Real.log_inv, hlogPow]
  have hlogBound :
      -x ≤ Real.log (((N : ℝ) ^ m)⁻¹) := by
    rw [hlogInv]
    linarith
  have hexp :
      Real.exp (Real.log (((N : ℝ) ^ m)⁻¹)) =
        ((N : ℝ) ^ m)⁻¹ :=
    Real.exp_log (inv_pos.mpr hpow)
  calc
    Real.exp (-x)
        ≤ Real.exp (Real.log (((N : ℝ) ^ m)⁻¹)) :=
      Real.exp_le_exp.mpr hlogBound
    _ = 1 / (N : ℝ) ^ m := by
      rw [hexp]
      ring



/-- The dyadic logarithm is at least three once N≥8. -/
theorem highBandEtaSpectralLogBits_ge_three
    (N : ℕ) (hN : 8 ≤ N) :
    3 ≤ highBandEtaSpectralLogBits N := by
  by_contra h
  have hlam : highBandEtaSpectralLogBits N ≤ 2 := by omega
  have hNpow : N ≤ 2 ^ highBandEtaSpectralLogBits N := by
    dsimp [highBandEtaSpectralLogBits]
    exact Nat.le_pow_clog Nat.one_lt_two N
  have hpow : 2 ^ highBandEtaSpectralLogBits N ≤ 4 := by
    have h := Nat.pow_le_pow_right (by omega : 0 < 2) hlam
    norm_num at h
    exact h
  omega

/-- The primitive cutoff and the DFT alias gap both contain the
logarithmic-squared tail scale 90000(log N)^2. -/
theorem highBandEtaSpectralLogTailBounds
    (N : ℕ) :
    90000 * (Real.log (N : ℝ)) ^ 2 ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) ∧
    90000 * (Real.log (N : ℝ)) ^ 2 ≤
        ((highBandEtaSpectralGridSize N : ℝ)) ∧
    90000 * (Real.log (N : ℝ)) ^ 2 ≤
        ((highBandEtaSpectralGridSize N -
          (highBandEtaSpectralPrimitiveCutoff N + 1) : ℕ) : ℝ) := by
  have hlogPow :
      Real.log ((N : ℝ) ^ 100) =
        100 * Real.log (N : ℝ) := by
    rw [Real.log_pow]
    norm_num
  have hA :
      9 * (Real.log ((N : ℝ) ^ 100)) ^ 2 =
        90000 * (Real.log (N : ℝ)) ^ 2 := by
    rw [hlogPow]
    ring
  let A : ℝ := 9 * (Real.log ((N : ℝ) ^ 100)) ^ 2
  have hceil : A ≤ (Nat.ceil A : ℝ) := Nat.le_ceil A
  have hceilLe :
      Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) ≤
        highBandEtaSpectralPrimitiveCutoff N :=
    highBandEtaSpectralPrimitiveLogCeil_le N
  have hL :
      (Nat.ceil A : ℝ) ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) := by
    exact Nat.cast_le.mpr hceilLe
  have hAliasNat :
      Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) ≤
        highBandEtaSpectralAliasGap N := by
    dsimp [highBandEtaSpectralAliasGap]
    omega
  have hAlias :
      90000 * (Real.log (N : ℝ)) ^ 2 ≤
        (highBandEtaSpectralAliasGap N : ℝ) := by
    calc
      90000 * (Real.log (N : ℝ)) ^ 2 = A := by
        dsimp [A]
        rw [← hA]
      _ ≤ (Nat.ceil A : ℝ) := hceil
      _ ≤ (highBandEtaSpectralAliasGap N : ℝ) := by
        exact Nat.cast_le.mpr hAliasNat
  have hGridNat :
      highBandEtaSpectralAliasGap N ≤
        highBandEtaSpectralGridSize N :=
    highBandEtaSpectralAliasGap_le_gridSize N
  have hGrid :
      90000 * (Real.log (N : ℝ)) ^ 2 ≤
        (highBandEtaSpectralGridSize N : ℝ) :=
    hAlias.trans (by exact_mod_cast hGridNat)
  have hGapNat :
      highBandEtaSpectralAliasGap N ≤
        highBandEtaSpectralGridSize N -
          (highBandEtaSpectralPrimitiveCutoff N + 1) :=
    highBandEtaSpectralLogGap_le_grid_gap N
  have hsub :
      highBandEtaSpectralPrimitiveCutoff N + 1 ≤
        highBandEtaSpectralGridSize N := by
    have h := highBandEtaSpectralGridTarget_le_size N
    unfold highBandEtaSpectralGridTarget at h
    omega
  have hGap :
      90000 * (Real.log (N : ℝ)) ^ 2 ≤
        ((highBandEtaSpectralGridSize N -
          (highBandEtaSpectralPrimitiveCutoff N + 1) : ℕ) : ℝ) := by
    calc
      90000 * (Real.log (N : ℝ)) ^ 2
          ≤ (highBandEtaSpectralAliasGap N : ℝ) := hAlias
      _ ≤ ((highBandEtaSpectralGridSize N -
          (highBandEtaSpectralPrimitiveCutoff N + 1) : ℕ) : ℝ) := by
        exact_mod_cast hGapNat
  exact ⟨by
      calc
        90000 * (Real.log (N : ℝ)) ^ 2
            = A := by dsimp [A]; rw [← hA]
        _ ≤ (Nat.ceil A : ℝ) := hceil
        _ ≤ (highBandEtaSpectralPrimitiveCutoff N : ℝ) := hL,
    hGrid, hGap⟩

/-- A logarithmic exponential tail, including a fixed dyadic
coefficient, is bounded by an inverse dyadic power. -/
theorem highBandEtaSpectral_exp_coeff_le_inv_dyadic
    (N e a b : ℕ) (hN : 8 ≤ N) (x : ℝ)
    (hx : (e : ℝ) * Real.log (N : ℝ) ≤ x)
    (hmargin :
      a + b ≤ e * (highBandEtaSpectralLogBits N - 1)) :
    (2 : ℝ) ^ a * Real.exp (-x) ≤
      1 / (2 : ℝ) ^ b := by
  let lgN := highBandEtaSpectralLogBits N
  have hmargin' : a + b ≤ e * (lgN - 1) := hmargin
  have hlam : 3 ≤ lgN :=
    highBandEtaSpectralLogBits_ge_three N hN
  have hNlower : 2 ^ (lgN - 1) ≤ N := by
    have hlt : 2 ^ (lgN - 1) < N := by
      dsimp [lgN, highBandEtaSpectralLogBits]
      exact Nat.pow_pred_clog_lt_self 2 (by omega : 1 < N)
    omega
  have hExp := highBandEtaSpectral_exp_neg_le_inv_pow
    N e (by omega) x hx
  have hNpowNat : 2 ^ (e * (lgN - 1)) ≤ N ^ e := by
    have hpow := Nat.pow_le_pow_left hNlower e
    have heq : (2 ^ (lgN - 1)) ^ e = 2 ^ (e * (lgN - 1)) := by
      rw [← pow_mul, mul_comm]
    rw [heq] at hpow
    exact hpow
  have hNpow :
      (2 : ℝ) ^ (e * (lgN - 1)) ≤ (N : ℝ) ^ e := by
    exact_mod_cast hNpowNat
  have hInvN :
      1 / (N : ℝ) ^ e ≤
        1 / (2 : ℝ) ^ (e * (lgN - 1)) :=
    one_div_le_one_div_of_le (by positivity) hNpow
  have hA : a ≤ e * (lgN - 1) := by omega
  have hrem : b ≤ e * (lgN - 1) - a := by omega
  have hpowFactor :
      (2 : ℝ) ^ a /
          (2 : ℝ) ^ (e * (lgN - 1)) =
        1 / (2 : ℝ) ^ (e * (lgN - 1) - a) := by
    have h2 : (2 : ℝ) ^ (e * (lgN - 1)) =
        (2 : ℝ) ^ a * (2 : ℝ) ^ (e * (lgN - 1) - a) := by
      rw [← pow_add]
      congr 1
      omega
    rw [h2]
    field_simp
  have hpowNat :
      2 ^ b ≤ 2 ^ (e * (lgN - 1) - a) :=
    Nat.pow_le_pow_right (by omega : 0 < 2) hrem
  have hpow :
      (2 : ℝ) ^ b ≤
        (2 : ℝ) ^ (e * (lgN - 1) - a) := by
    exact_mod_cast hpowNat
  have hInv :
      1 / (2 : ℝ) ^ (e * (lgN - 1) - a) ≤
        1 / (2 : ℝ) ^ b :=
    one_div_le_one_div_of_le (by positivity) hpow
  calc
    (2 : ℝ) ^ a * Real.exp (-x)
        ≤ (2 : ℝ) ^ a * (1 / (N : ℝ) ^ e) :=
      mul_le_mul_of_nonneg_left hExp (by positivity)
    _ ≤ (2 : ℝ) ^ a *
        (1 / (2 : ℝ) ^ (e * (lgN - 1))) :=
      mul_le_mul_of_nonneg_left hInvN (by positivity)
    _ = (2 : ℝ) ^ a /
        (2 : ℝ) ^ (e * (lgN - 1)) := by ring
    _ = 1 / (2 : ℝ) ^ (e * (lgN - 1) - a) := hpowFactor
    _ ≤ 1 / (2 : ℝ) ^ b := hInv





/-- Rounding-ratio estimate for the common pArg/q schedule. -/
theorem highBandEtaSpectral_pow_ratio_le (l : ℕ) :
    (2 : ℝ) ^ (2 * (10 * l)) / (2 * (2 : ℝ) ^ (52 * l + 14)) ≤
      1 / (2 : ℝ) ^ (10 * l) := by
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  have h1 : (2 : ℝ) ^ (2 * (10 * l)) * (2 : ℝ) ^ (10 * l) =
      (2 : ℝ) ^ (30 * l) := by
    rw [← pow_add]
    congr 1
    omega
  have h2 : (2 : ℝ) ^ (30 * l) ≤ (2 : ℝ) ^ (52 * l + 14) :=
    pow_le_pow_right₀ (by norm_num) (by omega)
  have h3 : (0 : ℝ) < (2 : ℝ) ^ (52 * l + 14) := by positivity
  rw [h1]
  linarith

/-- A fixed N≥1024 forces at least ten dyadic logarithm bits. -/
theorem highBandEtaSpectralLogBits_ge_ten
    (N : ℕ) (hN : 1024 ≤ N) :
    10 ≤ highBandEtaSpectralLogBits N := by
  by_contra h
  have hlam : highBandEtaSpectralLogBits N ≤ 9 := by omega
  have hNpow : N ≤ 2 ^ highBandEtaSpectralLogBits N := by
    dsimp [highBandEtaSpectralLogBits]
    exact Nat.le_pow_clog Nat.one_lt_two N
  have hpow :
      2 ^ highBandEtaSpectralLogBits N ≤ 2 ^ 9 :=
    Nat.pow_le_pow_right (by omega : 0 < 2) hlam
  norm_num at hpow
  omega

/-- The Fourier-certified bump-mass grid error is exponentially small
at the chosen pArg=10 log₂N, q=54 log₂N+14 precision. -/
theorem highBandEtaSpectralBumpMassFourierError_le
    (N : ℕ) (hN : 8 ≤ N) :
    GFx.bumpMassFourierGridError
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralOutputBits N) ≤
      2 ^ 3 / (2 : ℝ) ^
        (10 * highBandEtaSpectralLogBits N) := by
  let lgN := highBandEtaSpectralLogBits N
  let r := highBandEtaSpectralGridExponent N
  let p := highBandEtaSpectralArgumentBits N
  let q := highBandEtaSpectralOutputBits N
  let G := highBandEtaSpectralGridSize N
  have hlam : 3 ≤ lgN := highBandEtaSpectralLogBits_ge_three N hN
  have htail := highBandEtaSpectralLogTailBounds N
  rcases htail with ⟨_hL, hG, _hgap⟩
  have hroot :
      200 * Real.log (N : ℝ) ≤
        Real.sqrt (2 * (G : ℝ)) / 2 := by
    have hlog : 0 ≤ Real.log (N : ℝ) := by
      apply Real.log_nonneg
      exact_mod_cast (show 1 ≤ N by omega)
    have hsq :
        (400 * Real.log (N : ℝ)) ^ 2 ≤ 2 * (G : ℝ) := by
      have hG' :
          180000 * (Real.log (N : ℝ)) ^ 2 ≤ 2 * (G : ℝ) := by
        nlinarith [hG]
      nlinarith
    have hsqrt := Real.sq_sqrt
      (show 0 ≤ 2 * (G : ℝ) by positivity)
    have hnonneg := Real.sqrt_nonneg (2 * (G : ℝ))
    nlinarith
  have hmassTail :
      (2 : ℝ) ^ 19 *
        Real.exp (-Real.sqrt (2 * (G : ℝ)) / 2) ≤
          1 / (2 : ℝ) ^ (10 * lgN) := by
    rw [neg_div]
    apply highBandEtaSpectral_exp_coeff_le_inv_dyadic
      N 200 19 (10 * lgN) hN _
    · push_cast
      linarith
    · have h : 19 + 10 * lgN ≤ 200 * (lgN - 1) := by omega
      exact h
  have hseries :
      0 ≤ (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ∧
      (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ≤ 2 :=
    ⟨tsum_nonneg (fun n => by positivity),
      highBandEtaSpectralReciprocalSquareSeries_le_two⟩
  have hmass :
      0 ≤ DirichletDivisor.bumpMass ∧
      DirichletDivisor.bumpMass ≤ 2 :=
    ⟨DirichletDivisor.bumpMass_pos.le,
      highBandEtaSpectralBumpMass_le_two⟩
  have hAlias :
      2 * DirichletDivisor.bumpMass *
          ((2 : ℝ) ^ 16 *
            Real.exp (-Real.sqrt (2 * (G : ℝ)) / 2) *
            (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) ≤
        1 / (2 : ℝ) ^ (10 * lgN) := by
    have hfactor : 2 * DirichletDivisor.bumpMass ≤ 4 := by
      nlinarith [hmass.1, hmass.2]
    have hprod :
        Real.exp (-Real.sqrt (2 * (G : ℝ)) / 2) *
            (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ≤
          2 * Real.exp (-Real.sqrt (2 * (G : ℝ)) / 2) :=
      by
        have := mul_le_mul_of_nonneg_left hseries.2
          (Real.exp_pos (-Real.sqrt (2 * (G : ℝ)) / 2)).le
        linarith
    calc
      2 * DirichletDivisor.bumpMass *
          ((2 : ℝ) ^ 16 *
            Real.exp (-Real.sqrt (2 * (G : ℝ)) / 2) *
            (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)))
        ≤ 4 * ((2 : ℝ) ^ 16 *
            (2 * Real.exp (-Real.sqrt (2 * (G : ℝ)) / 2))) := by
              apply mul_le_mul
              · exact hfactor
              · have := mul_le_mul_of_nonneg_left hprod
                  (by positivity : (0 : ℝ) ≤ 2 ^ 16)
                linarith
              · positivity
              · positivity
      _ = (2 : ℝ) ^ 19 *
          Real.exp (-Real.sqrt (2 * (G : ℝ)) / 2) := by ring
      _ ≤ 1 / (2 : ℝ) ^ (10 * lgN) := hmassTail
  have hp : p = 10 * lgN := by rfl
  have hq : q = 52 * lgN + 14 := by
    exact highBandEtaSpectralOutputBits_eq N
  have hround1 :
      1 / (2 : ℝ) ^ q ≤
        1 / (2 : ℝ) ^ (10 * lgN) := by
    apply one_div_le_one_div_of_le (by positivity)
    exact_mod_cast
      (Nat.pow_le_pow_right (by omega : 0 < 2)
        (by omega : 10 * lgN ≤ q))
  have hround2 :
      1 / (2 : ℝ) ^ p ≤
        1 / (2 : ℝ) ^ (10 * lgN) := by
    simp [hp]
  have hround3 :
      (2 : ℝ) ^ (2 * p) /
          (2 * (2 : ℝ) ^ q) ≤
        1 / (2 : ℝ) ^ (10 * lgN) := by
    rw [hp, hq]
    exact highBandEtaSpectral_pow_ratio_le lgN
  have hround :
      2 * (1 / (2 : ℝ) ^ p +
        (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q)) ≤
      4 / (2 : ℝ) ^ (10 * lgN) := by
    calc
      2 * (1 / (2 : ℝ) ^ p +
          (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q))
        ≤ 2 * (1 / (2 : ℝ) ^ (10 * lgN) +
            1 / (2 : ℝ) ^ (10 * lgN)) :=
          mul_le_mul_of_nonneg_left
            (add_le_add hround2 hround3) (by norm_num)
      _ = 4 / (2 : ℝ) ^ (10 * lgN) := by ring
  unfold GFx.bumpMassFourierGridError
  calc
    2 * DirichletDivisor.bumpMass *
        ((2 : ℝ) ^ 16 *
          Real.exp
            (-Real.sqrt (2 * ((2 ^ (highBandEtaSpectralGridExponent N + 1) : ℕ) : ℝ)) / 2) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) +
      1 / (2 : ℝ) ^ q +
        2 * (1 / (2 : ℝ) ^ p +
          (2 : ℝ) ^ (2 * p) /
            (2 * (2 : ℝ) ^ q))
      ≤ 1 / (2 : ℝ) ^ (10 * lgN) +
          (1 / (2 : ℝ) ^ (10 * lgN) +
            4 / (2 : ℝ) ^ (10 * lgN)) := by
          calc
            _ = (2 * DirichletDivisor.bumpMass *
                ((2 : ℝ) ^ 16 *
                  Real.exp
                    (-Real.sqrt (2 * ((2 ^ (highBandEtaSpectralGridExponent N + 1) : ℕ) : ℝ)) / 2) *
                  (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)))) +
                (1 / (2 : ℝ) ^ q +
                  2 * (1 / (2 : ℝ) ^ p +
                    (2 : ℝ) ^ (2 * p) /
                      (2 * (2 : ℝ) ^ q))) := by ring
            _ ≤ 1 / (2 : ℝ) ^ (10 * lgN) +
                (1 / (2 : ℝ) ^ (10 * lgN) +
                  4 / (2 : ℝ) ^ (10 * lgN)) :=
              add_le_add hAlias (add_le_add hround1 hround)
    _ ≤ 2 ^ 3 / (2 : ℝ) ^ (10 * lgN) := by
      calc
        _ = (6 : ℝ) / (2 : ℝ) ^ (10 * lgN) := by ring
        _ ≤ (2 : ℝ) ^ 3 / (2 : ℝ) ^ (10 * lgN) :=
          div_le_div_of_nonneg_right (by norm_num) (by positivity)



/-- The reciprocal bump-mass certificate inherits the same logarithmic
precision with only the explicit factor 32 from reciprocal propagation. -/
theorem highBandEtaSpectralBumpMassInverseError_le
    (N : ℕ) (hN : 8 ≤ N) :
    GFx.bumpMassInverseFourierError
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralOutputBits N) ≤
      2 ^ 9 / (2 : ℝ) ^
        (10 * highBandEtaSpectralLogBits N) := by
  let lgN := highBandEtaSpectralLogBits N
  let q := highBandEtaSpectralOutputBits N
  have hlam : 3 ≤ lgN := highBandEtaSpectralLogBits_ge_three N hN
  have hq : q = 52 * lgN + 14 := by
    exact highBandEtaSpectralOutputBits_eq N
  have hqle : 10 * lgN ≤ q := by omega
  have hpow :
      (2 : ℝ) ^ (10 * lgN) ≤ (2 : ℝ) ^ q := by
    exact_mod_cast
      (Nat.pow_le_pow_right (by omega : 0 < 2) hqle)
  have hround :
      1 / (2 * (2 : ℝ) ^ q) ≤
        1 / (2 : ℝ) ^ (10 * lgN) := by
    apply one_div_le_one_div_of_le (by positivity)
    linarith [hpow, (by positivity : (0 : ℝ) < (2 : ℝ) ^ q)]
  have hmass :=
    highBandEtaSpectralBumpMassFourierError_le N hN
  unfold GFx.bumpMassInverseFourierError
  have hsum :
      1 / (2 * (2 : ℝ) ^ q) +
        32 * GFx.bumpMassFourierGridError
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N) q ≤
        1 / (2 : ℝ) ^ (10 * lgN) +
          32 * (2 ^ 3 / (2 : ℝ) ^ (10 * lgN)) :=
    add_le_add hround (mul_le_mul_of_nonneg_left hmass (by norm_num))
  calc
    1 / (2 * (2 : ℝ) ^ q) +
        32 * GFx.bumpMassFourierGridError
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N) q
      ≤ 1 / (2 : ℝ) ^ (10 * lgN) +
          32 * (2 ^ 3 / (2 : ℝ) ^ (10 * lgN)) := hsum
    _ = 257 / (2 : ℝ) ^ (10 * lgN) := by ring
    _ ≤ 2 ^ 9 / (2 : ℝ) ^ (10 * lgN) :=
      div_le_div_of_nonneg_right (by norm_num) (by positivity)

/-- The normalized eta-sample evaluator is exponentially accurate under
the common pArg/q schedule. -/
theorem highBandEtaSpectralDyadicFourierError_le
    (N : ℕ) (hN : 8 ≤ N) :
    GFx.highBandEtaDyadicFourierError
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralGridExponent N) ≤
      2 ^ 10 / (2 : ℝ) ^
        (10 * highBandEtaSpectralLogBits N) := by
  let lgN := highBandEtaSpectralLogBits N
  let p := highBandEtaSpectralArgumentBits N
  let q := highBandEtaSpectralOutputBits N
  let r := highBandEtaSpectralGridExponent N
  let D : ℝ := (2 : ℝ) ^ (10 * lgN)
  have hlam : 3 ≤ lgN := highBandEtaSpectralLogBits_ge_three N hN
  have hp : p = 10 * lgN := by rfl
  have hq : q = 52 * lgN + 14 := by
    exact highBandEtaSpectralOutputBits_eq N
  have hqle : 10 * lgN ≤ q := by omega
  have hpowNat :
      2 ^ (10 * lgN) ≤ 2 ^ q :=
    Nat.pow_le_pow_right (by omega : 0 < 2) hqle
  have hpow :
      D ≤ (2 : ℝ) ^ q := by
    dsimp [D]
    exact_mod_cast hpowNat
  have hroundQ :
      1 / (2 : ℝ) ^ q ≤ 1 / D :=
    one_div_le_one_div_of_le (by positivity) hpow
  have hroundP :
      1 / (2 : ℝ) ^ p = 1 / D := by
    simp [hp, D]
  have hratio :
      (2 : ℝ) ^ (2 * p) /
          (2 * (2 : ℝ) ^ q) ≤ 1 / D := by
    rw [hp, hq]
    exact highBandEtaSpectral_pow_ratio_le lgN
  have hinv :
      GFx.bumpMassInverseFourierError r p q ≤ 2 ^ 9 / D := by
    simpa [r, p, q, D, lgN, highBandEtaSpectralArgumentBits,
      highBandEtaSpectralOutputBits] using
      highBandEtaSpectralBumpMassInverseError_le N hN
  have hinvOne :
      GFx.bumpMassInverseFourierError r p q ≤ 1 := by
    have hD : (2 : ℝ) ^ 9 ≤ D := by
      dsimp [D]
      have hnat : 9 ≤ 10 * lgN := by omega
      exact_mod_cast
        (Nat.pow_le_pow_right (by omega : 0 < 2) hnat)
    have hratio' : (2 : ℝ) ^ 9 / D ≤ 1 :=
      (div_le_one (by positivity : 0 < D)).2 hD
    exact hinv.trans hratio'
  have hgrid0 :
      0 ≤ GFx.bumpMassFourierGridError r p q := by
    unfold GFx.bumpMassFourierGridError
    have hseries :
        0 ≤ (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) :=
      tsum_nonneg (fun n => by positivity)
    have hmass : 0 ≤ DirichletDivisor.bumpMass :=
      DirichletDivisor.bumpMass_pos.le
    positivity
  have hinv0 :
      0 ≤ GFx.bumpMassInverseFourierError r p q := by
    unfold GFx.bumpMassInverseFourierError
    exact add_nonneg (by positivity)
      (mul_nonneg (by norm_num) hgrid0)
  have hsample :
      1 / (2 : ℝ) ^ q +
        (1 / (2 : ℝ) ^ p +
          (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q)) *
          (4 + GFx.bumpMassInverseFourierError r p q) ≤
        11 / D := by
    have hterm :
        1 / (2 : ℝ) ^ p +
          (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q) ≤ 2 / D := by
      calc
        _ ≤ 1 / D + 1 / D := add_le_add hroundP.le hratio
        _ = 2 / D := by ring
    have hfactor :
        4 + GFx.bumpMassInverseFourierError r p q ≤ 5 := by
      linarith [hinvOne]
    calc
      1 / (2 : ℝ) ^ q +
          (1 / (2 : ℝ) ^ p +
            (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q)) *
            (4 + GFx.bumpMassInverseFourierError r p q)
        ≤ 1 / D + (2 / D) * 5 := by
          have hprod :
              (1 / (2 : ℝ) ^ p +
                  (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q)) *
                (4 + GFx.bumpMassInverseFourierError r p q) ≤
              (2 / D) * 5 := by
            calc
              _ ≤ (2 / D) *
                  (4 + GFx.bumpMassInverseFourierError r p q) :=
                mul_le_mul_of_nonneg_right hterm (by linarith [hinv0])
              _ ≤ (2 / D) * 5 :=
                mul_le_mul_of_nonneg_left hfactor (by positivity)
          exact add_le_add hroundQ hprod
      _ = 11 / D := by ring
  have htotal :
      GFx.highBandEtaDyadicFourierError p p q r ≤ 2 ^ 10 / D := by
    unfold GFx.highBandEtaDyadicFourierError
    calc
      1 / (2 : ℝ) ^ q +
          (1 / (2 : ℝ) ^ p +
            (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q)) *
            (4 + GFx.bumpMassInverseFourierError r p q) +
          GFx.bumpMassInverseFourierError r p q
        ≤ 11 / D + 2 ^ 9 / D :=
          add_le_add hsample hinv
      _ ≤ 2 ^ 10 / D := by
        rw [← add_div]
        exact div_le_div_of_nonneg_right (by norm_num)
          (by dsimp [D]; positivity)
  simpa [p, q, r, D, lgN] using htotal



/-- The DFT coefficient error, including the finite-DFT aliases, is
uniformly bounded by 32·2^(-9lgN) under the common schedule. -/
theorem highBandEtaSpectralPrimitiveCoefficientErrorBound_le
    (N : ℕ) (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6) :
    highBandEtaSpectralPrimitiveCoefficientErrorBound
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralPrimitiveCutoff N) ≤
      2 ^ 5 / (2 : ℝ) ^
        (9 * highBandEtaSpectralLogBits N) := by
  let lgN := highBandEtaSpectralLogBits N
  let r := highBandEtaSpectralGridExponent N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let L := highBandEtaSpectralPrimitiveCutoff N
  let q := p0 + k + 2
  let G := highBandEtaSpectralGridSize N
  let gap : ℕ := G - (L + 1)
  let E : ℝ := 1 / (2 : ℝ) ^ (9 * lgN)
  have hlam : 10 ≤ lgN := highBandEtaSpectralLogBits_ge_ten N hN
  have hE0 : (0 : ℝ) ≤ E := by
    dsimp [E]
    positivity
  have hr : r ≤ 6 * lgN :=
    highBandEtaSpectralGridExponent_le_sixLogBits N hTarget
  have hL :
      (L : ℝ) ≤ (2 : ℝ) ^ (6 * lgN) :=
    highBandEtaSpectralPrimitiveCutoff_le_dyadic N hTarget
  have hLphase :
      (L : ℝ) ≤ (2 : ℝ) ^ (6 * lgN + 5) := by
    calc
      (L : ℝ) ≤ (2 : ℝ) ^ (6 * lgN) := hL
      _ ≤ (2 : ℝ) ^ (6 * lgN + 5) := by
        exact pow_le_pow_right₀ (by norm_num) (by omega)
  have hphase :
      highBandEtaSpectralPrimitivePhaseErrorBound p0 k L ≤ E := by
    dsimp [E, p0, k, lgN, highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits, highBandEtaSpectralLogBits] at *
    exact highBandEtaSpectralPrimitivePhaseErrorBound_le N L (by omega) hLphase
  have heta :
      GFx.highBandEtaDyadicFourierError pArg pArg q r ≤
        2 ^ 10 / (2 : ℝ) ^ (10 * lgN) := by
    dsimp [pArg, q, r, lgN, highBandEtaSpectralArgumentBits,
      highBandEtaSpectralOutputBits, highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits, highBandEtaSpectralLogBits]
    exact highBandEtaSpectralDyadicFourierError_le N (by omega)
  have hpowlgN :
      (2 : ℝ) ^ (10 * lgN) ≤ (2 : ℝ) ^ q := by
    have hq : q = 52 * lgN + 14 := by
      dsimp [q, p0, k, highBandEtaSpectralPiBits,
        highBandEtaSpectralRangeBits]
      omega
    rw [hq]
    exact pow_le_pow_right₀ (by norm_num) (by omega)
  have hetaE :
      GFx.highBandEtaDyadicFourierError pArg pArg q r ≤ E := by
    have hD : (2 : ℝ) ^ 10 ≤ (2 : ℝ) ^ lgN := by
      have hNat : 10 ≤ lgN := hlam
      exact_mod_cast
        (Nat.pow_le_pow_right (by omega : 0 < 2) hNat)
    have hratio :
        (2 : ℝ) ^ 10 / (2 : ℝ) ^ (10 * lgN) ≤
          1 / (2 : ℝ) ^ (9 * lgN) := by
      have hpow :
          (2 : ℝ) ^ 10 * (2 : ℝ) ^ (9 * lgN) ≤
            (2 : ℝ) ^ (10 * lgN) := by
        have hsum : 10 + 9 * lgN ≤ 10 * lgN := by omega
        have hpow' :
            (2 : ℝ) ^ (10 + 9 * lgN) ≤ (2 : ℝ) ^ (10 * lgN) := by
          exact pow_le_pow_right₀ (by norm_num) (by omega)
        have hident :
            (2 : ℝ) ^ (10 + 9 * lgN) =
              (2 : ℝ) ^ 10 * (2 : ℝ) ^ (9 * lgN) := by
          rw [pow_add]
        rw [hident] at hpow'
        exact hpow'
      apply (div_le_div_iff₀ (by positivity) (by positivity)).2
      nlinarith
    exact heta.trans (by
      dsimp [E]
      calc
        2 ^ 10 / (2 : ℝ) ^ (10 * lgN)
            = (2 : ℝ) ^ 10 / (2 : ℝ) ^ (10 * lgN) := by norm_num
        _ ≤ 1 / (2 : ℝ) ^ (9 * lgN) := hratio)
  have hphaseOne : highBandEtaSpectralPrimitivePhaseErrorBound p0 k L ≤ 1 := by
    have hpow : (2 : ℝ) ^ (9 * lgN) ≥ 1 := one_le_pow₀ (by norm_num)
    dsimp [E] at hphase
    exact hphase.trans (by
      apply (div_le_one (by positivity)).2
      linarith [hpow])
  have hgap :
      90000 * (Real.log (N : ℝ)) ^ 2 ≤ (gap : ℝ) := by
    have htail := highBandEtaSpectralLogTailBounds N
    rcases htail with ⟨_, _, hg⟩
    simpa [gap, G, highBandEtaSpectralGridSize,
      highBandEtaSpectralGridExponent,
      highBandEtaSpectralPrimitiveCutoff, r, L] using hg
  have hlog : 0 ≤ Real.log (N : ℝ) := by
    apply Real.log_nonneg
    exact_mod_cast (show 1 ≤ N by omega)
  have hgapRoot :
      300 * Real.log (N : ℝ) ≤ Real.sqrt (gap : ℝ) := by
    have hsq :
        (300 * Real.log (N : ℝ)) ^ 2 ≤ (gap : ℝ) := by
      nlinarith [hgap]
    have hsqrt := Real.sq_sqrt (show 0 ≤ (gap : ℝ) by positivity)
    have hnonneg := Real.sqrt_nonneg (gap : ℝ)
    nlinarith
  have htailAlias :
      (2 : ℝ) ^ 17 * Real.exp (-Real.sqrt (gap : ℝ)) ≤ E := by
    dsimp [E]
    apply highBandEtaSpectral_exp_coeff_le_inv_dyadic
      N 300 17 (9 * lgN) (by omega) (Real.sqrt (gap : ℝ)) _
    · have h : 17 + 9 * lgN ≤ 300 * (lgN - 1) := by omega
      exact h
    · push_cast
      linarith
  have hseries :
      0 ≤ (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) ∧
      (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) ≤ 2 :=
    ⟨tsum_nonneg (fun j => by positivity),
      by simpa [Nat.cast_add, Nat.cast_one] using
        highBandEtaSpectralReciprocalSquareSeries_le_two⟩
  have halias :
      (2 : ℝ) ^ 16 * Real.exp (-Real.sqrt (gap : ℝ)) *
          (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) ≤ E := by
    calc
      (2 : ℝ) ^ 16 * Real.exp (-Real.sqrt (gap : ℝ)) *
          (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹))
        ≤ (2 : ℝ) ^ 16 * Real.exp (-Real.sqrt (gap : ℝ)) * 2 :=
          mul_le_mul_of_nonneg_left hseries.2
            (by positivity)
      _ = (2 : ℝ) ^ 17 * Real.exp (-Real.sqrt (gap : ℝ)) := by ring
      _ ≤ E := htailAlias
  have hq : q = 52 * lgN + 14 := by
    dsimp [q, p0, k, highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits]
    omega
  have hroundQ :
      1 / (2 : ℝ) ^ q ≤ E := by
    dsimp [E]
    apply one_div_le_one_div_of_le (by positivity)
    exact_mod_cast (Nat.pow_le_pow_right (by omega : 0 < 2)
      (by rw [hq]; omega))
  have hroundR :
      4 * (2 ^ (r + 1) : ℝ) / (2 * (2 : ℝ) ^ q) ≤ E := by
    have hrNat : r + 2 + 9 * lgN ≤ q := by rw [hq]; omega
    have hpowNat :
        2 ^ (r + 2 + 9 * lgN) ≤ 2 ^ q :=
      Nat.pow_le_pow_right (by omega : 0 < 2) hrNat
    have hpow :
        (2 : ℝ) ^ (r + 2 + 9 * lgN) ≤ (2 : ℝ) ^ q := by
      exact_mod_cast hpowNat
    have hiden :
        4 * (2 ^ (r + 1) : ℝ) * (2 : ℝ) ^ (9 * lgN) =
          2 * (2 : ℝ) ^ (r + 2 + 9 * lgN) := by
      ring
    dsimp [E]
    rw [div_le_div_iff₀ (by positivity) (by positivity), hiden]
    linarith
  have hcoeff :
      highBandEtaSpectralPrimitiveCoefficientErrorBound r pArg p0 k L ≤
        2 ^ 5 * E := by
    have hEtaPhase :
        GFx.highBandEtaDyadicFourierError pArg pArg q r *
            (1 + highBandEtaSpectralPrimitivePhaseErrorBound p0 k L) ≤
          2 * E := by
      have hfac :
          1 + highBandEtaSpectralPrimitivePhaseErrorBound p0 k L ≤ 2 := by
        linarith [hphaseOne]
      calc
        GFx.highBandEtaDyadicFourierError pArg pArg q r *
            (1 + highBandEtaSpectralPrimitivePhaseErrorBound p0 k L)
          ≤ E *
              (1 + highBandEtaSpectralPrimitivePhaseErrorBound p0 k L) :=
            mul_le_mul_of_nonneg_right hetaE
              (by linarith [highBandEtaSpectralPrimitivePhaseErrorBound_nonneg p0 k L])
        _ ≤ E * 2 :=
          mul_le_mul_of_nonneg_left hfac hE0
        _ = 2 * E := by ring
    have hphase4 :
        4 * highBandEtaSpectralPrimitivePhaseErrorBound p0 k L ≤ 4 * E :=
      mul_le_mul_of_nonneg_left hphase (by positivity)
    have hsmallInside :
        1 / (2 : ℝ) ^ q +
          GFx.highBandEtaDyadicFourierError pArg pArg q r *
            (1 + highBandEtaSpectralPrimitivePhaseErrorBound p0 k L) +
          4 * highBandEtaSpectralPrimitivePhaseErrorBound p0 k L ≤
          7 * E := by
      calc
        _ ≤ E + 2 * E + 4 * E :=
          add_le_add (add_le_add hroundQ hEtaPhase) hphase4
        _ = 7 * E := by ring
    unfold highBandEtaSpectralPrimitiveCoefficientErrorBound
    dsimp [q]
    refine le_trans ?_ (show (17 : ℝ) * E ≤ 2 ^ 5 * E by linarith [hE0])
    calc
      1 / (2 : ℝ) ^ (p0 + k + 2) +
        2 * (1 / (2 : ℝ) ^ (p0 + k + 2) +
          GFx.highBandEtaDyadicFourierError pArg pArg
            (p0 + k + 2) r *
              (1 + highBandEtaSpectralPrimitivePhaseErrorBound p0 k L) +
          4 * highBandEtaSpectralPrimitivePhaseErrorBound p0 k L) +
        4 * (2 ^ (r + 1) : ℝ) /
          (2 * 2 ^ (p0 + k + 2)) +
        (2 : ℝ) ^ 16 * Real.exp (-Real.sqrt (gap : ℝ)) *
          (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹))
      ≤ E + 2 * (7 * E) + E + E := by
        have hInsideTwice := mul_le_mul_of_nonneg_left hsmallInside
          (by norm_num : (0 : ℝ) ≤ 2)
        have hFirst := add_le_add hroundQ hInsideTwice
        have hTail := add_le_add hroundR halias
        have htotal := add_le_add hFirst hTail
        simpa [q, add_assoc, add_left_comm, add_comm] using htotal
      _ = 17 * E := by ring
  simpa [r, pArg, p0, k, L, E, div_eq_mul_inv, lgN,
    highBandEtaSpectralGridExponent,
    highBandEtaSpectralArgumentBits,
    highBandEtaSpectralPiBits,
    highBandEtaSpectralRangeBits,
    highBandEtaSpectralPrimitiveCutoff] using hcoeff



/-- The per-mode scalar rounding error is also below the common
2^(-9lgN) phase/DFT precision. -/
theorem highBandEtaSpectralModeScalarError_le
    (N : ℕ) (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6) :
    highBandEtaSpectralModeScalarError
        (highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralPrimitiveCutoff N) ≤
      2 / (2 : ℝ) ^
        (9 * highBandEtaSpectralLogBits N) := by
  let lgN := highBandEtaSpectralLogBits N
  let q := highBandEtaSpectralOutputBits N
  let L := highBandEtaSpectralPrimitiveCutoff N
  have hlam : 10 ≤ lgN := highBandEtaSpectralLogBits_ge_ten N hN
  have hL :
      (L : ℝ) ≤ (2 : ℝ) ^ (6 * lgN) :=
    highBandEtaSpectralPrimitiveCutoff_le_dyadic N hTarget
  have hq : q = 52 * lgN + 14 := by
    exact highBandEtaSpectralOutputBits_eq N
  have hlinearNat :
      20 * (((q + 1 : ℕ) : ℝ)) ≤
        (2 : ℝ) ^ (10 * lgN) := by
    rw [hq]
    have hlinear := highBandEtaSpectral_linear_phase_angle lgN
      (by omega : 3 ≤ lgN)
    have hcast : (30000 : ℝ) * ((lgN : ℝ) + 1) ≤
        (2 : ℝ) ^ (10 * lgN) := by
      exact_mod_cast hlinear
    push_cast
    nlinarith
  have hlinear :
      20 * ((q : ℝ) + 1) ≤
        (2 : ℝ) ^ (10 * lgN) := by
    exact_mod_cast hlinearNat
  have hlarge :
      (L : ℝ) * (20 * ((q : ℝ) + 1)) ≤
        (2 : ℝ) ^ (16 * lgN) := by
    calc
      (L : ℝ) * (20 * ((q : ℝ) + 1))
          ≤ (2 : ℝ) ^ (6 * lgN) * (2 : ℝ) ^ (10 * lgN) :=
        mul_le_mul hL hlinear (by positivity) (by positivity)
      _ = (2 : ℝ) ^ (16 * lgN) := by
        rw [← pow_add]
        congr 1
        omega
  have hden :
      (2 : ℝ) ^ (16 * lgN) / (2 : ℝ) ^ q ≤
        1 / (2 : ℝ) ^ (9 * lgN) := by
    have hq' : 16 * lgN + 9 * lgN ≤ q := by rw [hq]; omega
    have hpow :
        (2 : ℝ) ^ (16 * lgN + 9 * lgN) ≤
          (2 : ℝ) ^ q := by
      exact pow_le_pow_right₀ (by norm_num) (by omega)
    have hident :
        (2 : ℝ) ^ (16 * lgN + 9 * lgN) =
          (2 : ℝ) ^ (16 * lgN) * (2 : ℝ) ^ (9 * lgN) := by
      rw [← pow_add]
    rw [hident] at hpow
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    linarith
  have hfirst :
      2 / (2 : ℝ) ^ q ≤
        1 / (2 : ℝ) ^ (9 * lgN) := by
    have hq' : 9 * lgN + 1 ≤ q := by rw [hq]; omega
    have hpowNat :
        2 ^ (9 * lgN + 1) ≤ 2 ^ q :=
      Nat.pow_le_pow_right (by omega : 0 < 2) hq'
    have hpow :
        (2 : ℝ) ^ (9 * lgN + 1) ≤ (2 : ℝ) ^ q := by exact_mod_cast hpowNat
    have hident :
        (2 : ℝ) ^ (9 * lgN + 1) =
          2 * (2 : ℝ) ^ (9 * lgN) := by
      ring
    rw [hident] at hpow
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    linarith
  have hsecond :
      (L : ℝ) * (20 * ((q : ℝ) + 1)) /
          (2 : ℝ) ^ q ≤
        1 / (2 : ℝ) ^ (9 * lgN) := by
    calc
      (L : ℝ) * (20 * ((q : ℝ) + 1)) /
          (2 : ℝ) ^ q
        ≤ (2 : ℝ) ^ (16 * lgN) / (2 : ℝ) ^ q :=
          div_le_div_of_nonneg_right hlarge (by positivity)
      _ ≤ 1 / (2 : ℝ) ^ (9 * lgN) := hden
  unfold highBandEtaSpectralModeScalarError
  calc
    2 / (2 : ℝ) ^ (highBandEtaSpectralOutputBits N) +
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) *
          (20 * ((highBandEtaSpectralOutputBits N : ℝ) + 1) /
            2 ^ highBandEtaSpectralOutputBits N)
      ≤ 1 / (2 : ℝ) ^ (9 * lgN) +
          1 / (2 : ℝ) ^ (9 * lgN) := by
        apply add_le_add hfirst
        simpa [div_eq_mul_inv, mul_assoc] using hsecond
    _ = 2 / (2 : ℝ) ^ (9 * lgN) := by ring

/-- The full fixed-point primitive accumulator has error
O(2^(-3 log₂N)); the O(L) mode sum is absorbed by the six-logarithm
cutoff while coefficient, scalar, and phase errors carry nine bits. -/
theorem highBandEtaSpectralPrimitiveFixedPointErrorBound_le
    (N : ℕ) (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6) :
    highBandEtaSpectralPrimitiveFixedPointErrorBound
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralPrimitiveCutoff N) ≤
      2 ^ 22 / (2 : ℝ) ^
        (3 * highBandEtaSpectralLogBits N) := by
  let lgN := highBandEtaSpectralLogBits N
  let r := highBandEtaSpectralGridExponent N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let L := highBandEtaSpectralPrimitiveCutoff N
  let q := p0 + k + 2
  let E : ℝ := 1 / (2 : ℝ) ^ (9 * lgN)
  have hlam : 10 ≤ lgN := highBandEtaSpectralLogBits_ge_ten N hN
  have hE0 : (0 : ℝ) ≤ E := by
    dsimp [E]
    positivity
  have hTarget' : highBandEtaSpectralGridTarget N ≤ N ^ 6 := hTarget
  have hL :
      (L : ℝ) ≤ (2 : ℝ) ^ (6 * lgN) :=
    highBandEtaSpectralPrimitiveCutoff_le_dyadic N hTarget'
  have hcoeff :
      highBandEtaSpectralPrimitiveCoefficientErrorBound r pArg p0 k L ≤
        2 ^ 5 * E := by
    simpa [r, pArg, p0, k, L, lgN, E, div_eq_mul_inv,
      highBandEtaSpectralGridExponent,
      highBandEtaSpectralArgumentBits,
      highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits,
      highBandEtaSpectralPrimitiveCutoff] using
      highBandEtaSpectralPrimitiveCoefficientErrorBound_le N hN hTarget'
  have hphase :
      highBandEtaSpectralPrimitivePhaseErrorBound p0 k L ≤ E := by
    have hLphase :
        (L : ℝ) ≤ (2 : ℝ) ^ (6 * lgN + 5) := by
      calc
        (L : ℝ) ≤ (2 : ℝ) ^ (6 * lgN) := hL
        _ ≤ (2 : ℝ) ^ (6 * lgN + 5) := by
          exact pow_le_pow_right₀ (by norm_num) (by omega)
    simpa [p0, k, lgN, E, div_eq_mul_inv,
      highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits,
      highBandEtaSpectralLogBits] using
      highBandEtaSpectralPrimitivePhaseErrorBound_le N L (by omega) hLphase
  have hscalar :
      highBandEtaSpectralModeScalarError q L ≤ 2 * E := by
    simpa [q, p0, k, L, lgN, E, div_eq_mul_inv,
      highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits,
      highBandEtaSpectralOutputBits] using
      highBandEtaSpectralModeScalarError_le N hN hTarget'
  have hq : q = 52 * lgN + 14 := by
    dsimp [q, p0, k, highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits]
    omega
  have hround :
      1 / (2 : ℝ) ^ q ≤ E := by
    dsimp [E]
    apply one_div_le_one_div_of_le (by positivity)
    exact_mod_cast
      (Nat.pow_le_pow_right (by omega : 0 < 2)
        (by rw [hq]; omega))
  have hround15 :
      (2 ^ 14 : ℝ) / (2 : ℝ) ^ q ≤ E := by
    dsimp [E]
    have hq' : 9 * lgN + 14 ≤ q := by rw [hq]; omega
    have hpowNat :
        2 ^ (9 * lgN + 14) ≤ 2 ^ q :=
      Nat.pow_le_pow_right (by omega : 0 < 2) hq'
    have hpow :
        (2 : ℝ) ^ (9 * lgN + 14) ≤ (2 : ℝ) ^ q := by exact_mod_cast hpowNat
    have hid :
        (2 : ℝ) ^ (9 * lgN + 14) =
          (2 ^ 14 : ℝ) * (2 : ℝ) ^ (9 * lgN) := by
      ring
    rw [hid] at hpow
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    linarith
  have hEone : E ≤ 1 / 4 := by
    have hpow : 4 ≤ (2 : ℝ) ^ (9 * lgN) := by
      have hn : 2 ≤ 9 * lgN := by omega
      have hnat : 2 ^ 2 ≤ 2 ^ (9 * lgN) :=
        Nat.pow_le_pow_right (by omega : 0 < 2) hn
      exact_mod_cast hnat
    dsimp [E]
    apply (div_le_iff₀ (by positivity : (0 : ℝ) < (2 : ℝ) ^ (9 * lgN))).2
    norm_num at hpow ⊢
    nlinarith
  have hscalarOne :
      highBandEtaSpectralModeScalarError q L ≤ 1 := by
    exact (hscalar.trans (by linarith))
  have hphaseOne :
      highBandEtaSpectralPrimitivePhaseErrorBound p0 k L ≤ 1 := by
    exact hphase.trans (by linarith)
  have hcoeff0 :
      0 ≤ highBandEtaSpectralPrimitiveCoefficientErrorBound r pArg p0 k L := by
    have hchi0 :=
      highBandEtaSpectralPrimitivePhaseErrorBound_nonneg p0 k L
    have heta0 :=
      GFx.highBandEtaDyadicFourierError_nonneg pArg pArg q r
    have hseries0 :
        0 ≤ (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) :=
      tsum_nonneg (fun j => by positivity)
    dsimp [highBandEtaSpectralPrimitiveCoefficientErrorBound]
    positivity
  have hscalar0 :
      0 ≤ highBandEtaSpectralModeScalarError q L := by
    unfold highBandEtaSpectralModeScalarError
    positivity
  have hphase0 :
      0 ≤ highBandEtaSpectralPrimitivePhaseErrorBound p0 k L :=
    highBandEtaSpectralPrimitivePhaseErrorBound_nonneg p0 k L
  have hcoeff' :
      highBandEtaSpectralPrimitiveCoefficientErrorBound r pArg p0 k L ≤
        32 * E := by
    simpa only [show (2 ^ 5 : ℝ) = 32 by norm_num] using hcoeff
  have hcoeffFactorNonneg : 0 ≤ 32 * E :=
    mul_nonneg (by norm_num) hE0
  have hzero :
      (1 / 2 ^ q +
        highBandEtaSpectralPrimitiveCoefficientErrorBound r pArg p0 k L *
          (2 + 1 / (2 * 2 ^ q)) +
        (2 ^ 15 : ℝ) * (1 / (2 * 2 ^ q))) ≤
      2 ^ 7 * E := by
    have hfac : 2 + 1 / (2 * (2 : ℝ) ^ q) ≤ 3 := by
      have hsmall : 0 ≤ 1 / (2 * (2 : ℝ) ^ q) := by positivity
      have hle : 1 / (2 * (2 : ℝ) ^ q) ≤ 1 := by
        apply (div_le_one (by positivity : (0 : ℝ) <
          2 * (2 : ℝ) ^ q)).2
        have := one_le_pow₀ (n := q) (show (1 : ℝ) ≤ 2 by norm_num)
        linarith
      linarith
    have hcoeffTerm :
        highBandEtaSpectralPrimitiveCoefficientErrorBound r pArg p0 k L *
          (2 + 1 / (2 * (2 : ℝ) ^ q)) ≤
        (32 * E) * 3 := by
      calc
        _ ≤ highBandEtaSpectralPrimitiveCoefficientErrorBound
              r pArg p0 k L * 3 :=
          mul_le_mul_of_nonneg_left hfac hcoeff0
        _ ≤ (32 * E) * 3 :=
          mul_le_mul_of_nonneg_right hcoeff' (by norm_num)
    have hround15' :
        (2 ^ 15 : ℝ) * (1 / (2 * (2 : ℝ) ^ q)) ≤ E := by
      calc
        (2 ^ 15 : ℝ) * (1 / (2 * (2 : ℝ) ^ q))
            = (2 ^ 14 : ℝ) / (2 : ℝ) ^ q := by ring
        _ ≤ E := hround15
    calc
      _ ≤ E + (32 * E) * 3 + E :=
        add_le_add (add_le_add hround hcoeffTerm) hround15'
      _ ≤ 2 ^ 7 * E := by linarith [hE0]
  have hmode :
      (1 / (2 : ℝ) ^ q +
        (1 / (2 : ℝ) ^ q +
          highBandEtaSpectralPrimitiveCoefficientErrorBound r pArg p0 k L *
            (1 + highBandEtaSpectralModeScalarError q L) +
          (2 ^ 15 : ℝ) * highBandEtaSpectralModeScalarError q L) *
          (2 + 2 * highBandEtaSpectralPrimitivePhaseErrorBound p0 k L) +
        (2 ^ 15 : ℝ) *
          (1 + highBandEtaSpectralModeScalarError q L) *
          (2 * highBandEtaSpectralPrimitivePhaseErrorBound p0 k L)) ≤
        2 ^ 20 * E := by
    have hfac1 :
        1 + highBandEtaSpectralModeScalarError q L ≤ 2 := by
      linarith [hscalarOne]
    have hfac2 :
        2 + 2 * highBandEtaSpectralPrimitivePhaseErrorBound p0 k L ≤ 4 := by
      linarith [hphaseOne]
    have hcoeffTerm :
        highBandEtaSpectralPrimitiveCoefficientErrorBound r pArg p0 k L *
          (1 + highBandEtaSpectralModeScalarError q L) ≤
          (32 * E) * 2 := by
      calc
        _ ≤ (32 * E) *
            (1 + highBandEtaSpectralModeScalarError q L) :=
          mul_le_mul_of_nonneg_right hcoeff' (by linarith [hscalar0])
        _ ≤ (32 * E) * 2 :=
          mul_le_mul_of_nonneg_left hfac1 hcoeffFactorNonneg
    have hscalarTerm :
        (2 ^ 15 : ℝ) * highBandEtaSpectralModeScalarError q L ≤
          (2 ^ 16 : ℝ) * E := by
      calc
        (2 ^ 15 : ℝ) * highBandEtaSpectralModeScalarError q L
            ≤ (2 ^ 15 : ℝ) * (2 * E) :=
          mul_le_mul_of_nonneg_left hscalar (by norm_num)
        _ = (2 ^ 16 : ℝ) * E := by ring
    have hinner :
        1 / (2 : ℝ) ^ q +
          highBandEtaSpectralPrimitiveCoefficientErrorBound r pArg p0 k L *
            (1 + highBandEtaSpectralModeScalarError q L) +
          (2 ^ 15 : ℝ) * highBandEtaSpectralModeScalarError q L ≤
          2 ^ 17 * E := by
      calc
        _ ≤ E + (32 * E) * 2 + (2 ^ 16 : ℝ) * E :=
          add_le_add (add_le_add hround hcoeffTerm) hscalarTerm
        _ ≤ 2 ^ 17 * E := by linarith [hE0]
    have hphaseTwice :
        2 * highBandEtaSpectralPrimitivePhaseErrorBound p0 k L ≤
          2 * E :=
      mul_le_mul_of_nonneg_left hphase (by norm_num)
    have hlast :
        (2 ^ 15 : ℝ) *
            (1 + highBandEtaSpectralModeScalarError q L) *
            (2 * highBandEtaSpectralPrimitivePhaseErrorBound p0 k L) ≤
          (2 ^ 17 : ℝ) * E := by
      calc
        _ ≤ (2 ^ 15 : ℝ) * 2 *
            (2 * highBandEtaSpectralPrimitivePhaseErrorBound p0 k L) :=
          mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left hfac1 (by norm_num))
            (by linarith [hphase0])
        _ ≤ (2 ^ 15 : ℝ) * 2 * (2 * E) :=
          mul_le_mul_of_nonneg_left hphaseTwice (by norm_num)
        _ = (2 ^ 17 : ℝ) * E := by ring
    have hinnerOuter :
        (1 / (2 : ℝ) ^ q +
          highBandEtaSpectralPrimitiveCoefficientErrorBound r pArg p0 k L *
            (1 + highBandEtaSpectralModeScalarError q L) +
          (2 ^ 15 : ℝ) * highBandEtaSpectralModeScalarError q L) *
            (2 + 2 * highBandEtaSpectralPrimitivePhaseErrorBound p0 k L) ≤
          (2 ^ 19 : ℝ) * E := by
      calc
        _ ≤ (2 ^ 17 : ℝ) * E *
            (2 + 2 * highBandEtaSpectralPrimitivePhaseErrorBound p0 k L) :=
          mul_le_mul_of_nonneg_right hinner (by linarith [hphase0])
        _ ≤ (2 ^ 17 : ℝ) * E * 4 :=
          mul_le_mul_of_nonneg_left hfac2
            (mul_nonneg (by norm_num) hE0)
        _ = (2 ^ 19 : ℝ) * E := by ring
    calc
      _ ≤ E + (2 ^ 19 : ℝ) * E + (2 ^ 17 : ℝ) * E :=
        add_le_add (add_le_add hround hinnerOuter) hlast
      _ ≤ (2 ^ 20 : ℝ) * E := by nlinarith

  have hbound :
      highBandEtaSpectralPrimitiveFixedPointErrorBound r pArg p0 k L ≤
        2 ^ 22 / (2 : ℝ) ^ (3 * lgN) := by
    unfold highBandEtaSpectralPrimitiveFixedPointErrorBound
    dsimp [q, E]
    have hzero' := by simpa only [q, E] using hzero
    have hmode' := by simpa only [q, E] using hmode
    have htwice :
        2 * (L : ℝ) * (2 ^ 20 / (2 : ℝ) ^ (9 * lgN)) ≤
          2 ^ 21 / (2 : ℝ) ^ (3 * lgN) := by
      have hL' : (L : ℝ) ≤ (2 : ℝ) ^ (6 * lgN) := hL
      calc
        2 * (L : ℝ) * (2 ^ 20 / (2 : ℝ) ^ (9 * lgN))
          ≤ 2 * (2 : ℝ) ^ (6 * lgN) *
              (2 ^ 20 / (2 : ℝ) ^ (9 * lgN)) :=
            mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_left hL' (by norm_num))
              (by positivity)
        _ = 2 ^ 21 / (2 : ℝ) ^ (3 * lgN) := by
          have hpow :
              (2 : ℝ) ^ (9 * lgN) =
                (2 : ℝ) ^ (6 * lgN) * (2 : ℝ) ^ (3 * lgN) := by
            rw [← pow_add]
            congr 1
            omega
          calc
            2 * (2 : ℝ) ^ (6 * lgN) *
                ((2 : ℝ) ^ 20 / (2 : ℝ) ^ (9 * lgN))
              = (2 : ℝ) ^ 21 *
                  ((2 : ℝ) ^ (6 * lgN) / (2 : ℝ) ^ (9 * lgN)) := by
                    ring
            _ = (2 : ℝ) ^ 21 / (2 : ℝ) ^ (3 * lgN) := by
              rw [hpow]
              field_simp
    have hzero'' :
        2 ^ 7 / (2 : ℝ) ^ (9 * lgN) ≤
          2 ^ 21 / (2 : ℝ) ^ (3 * lgN) := by
      apply (div_le_div_iff₀ (by positivity) (by positivity)).2
      have hpow :
          (2 : ℝ) ^ (3 * lgN) ≤ (2 : ℝ) ^ (9 * lgN) :=
        pow_le_pow_right₀ (by norm_num) (by omega)
      calc
        (2 : ℝ) ^ 7 * (2 : ℝ) ^ (3 * lgN)
          ≤ (2 : ℝ) ^ 21 * (2 : ℝ) ^ (3 * lgN) :=
            mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
        _ ≤ (2 : ℝ) ^ 21 * (2 : ℝ) ^ (9 * lgN) :=
          mul_le_mul_of_nonneg_left hpow (by positivity)
    calc
      _ ≤ 2 ^ 7 / (2 : ℝ) ^ (9 * lgN) +
          2 * (L : ℝ) *
            (2 ^ 20 / (2 : ℝ) ^ (9 * lgN)) := by
              exact add_le_add
                (by simpa only [div_eq_mul_inv, one_mul] using hzero')
                (mul_le_mul_of_nonneg_left
                  (by simpa only [div_eq_mul_inv, one_mul] using hmode')
                  (by positivity))
      _ ≤ 2 ^ 21 / (2 : ℝ) ^ (3 * lgN) +
          2 ^ 21 / (2 : ℝ) ^ (3 * lgN) :=
        add_le_add hzero'' htwice
      _ = 2 ^ 22 / (2 : ℝ) ^ (3 * lgN) := by
        rw [← add_div]
        norm_num
  simpa [r, pArg, p0, k, L, lgN,
    highBandEtaSpectralGridExponent,
    highBandEtaSpectralArgumentBits,
    highBandEtaSpectralPiBits,
    highBandEtaSpectralRangeBits,
    highBandEtaSpectralPrimitiveCutoff] using hbound

/-- The analytic part of the floor-grid error—the frequency discretization
and the outer trapezoid alias tail—is O(N^-4) for the selected schedule. -/
theorem highBandEtaSpectralKernelAnalyticFloorGridError_le_inv_fourth :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ (N : ℝ) →
        12 * Real.pi /
            2 ^ highBandEtaSpectralFrequencyBits N +
          2 * highBandAliasFourierConstant *
            Real.exp
              (-Real.sqrt
                (highBandKernelDyadicNodeCount (N : ℝ) : ℝ) / 4) *
            (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ≤
          (12 * Real.pi + 4 * highBandAliasFourierConstant) /
            (N : ℝ) ^ 4 := by
  let N₀ : ℝ := highBandKernelTrapezoidN0
  have hN₀ : 2 ≤ N₀ := by
    dsimp [N₀, highBandKernelTrapezoidN0]
    have h2 : (2 : ℝ) ≤ Real.exp 2 := by
      have h := Real.add_one_le_exp (2 : ℝ)
      linarith
    exact le_trans h2 (le_max_left _ _)
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN
  let lgN := highBandEtaSpectralLogBits N
  let s := highBandEtaSpectralFrequencyBits N
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  have hNpos : 0 < (N : ℝ) := by
    exact lt_of_lt_of_le (by norm_num) (le_trans hN₀ hN)
  have hNge1 : 1 ≤ (N : ℝ) := by linarith
  have hNexp : Real.exp 2 ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) hN
  have hlog : 2 ≤ Real.log (N : ℝ) := by
    have h := Real.log_le_log (Real.exp_pos 2) hNexp
    simpa using h
  have hlogNonneg : 0 ≤ Real.log (N : ℝ) := by linarith
  have hNpowNat : N ≤ 2 ^ lgN := by
    dsimp [lgN, highBandEtaSpectralLogBits]
    exact Nat.le_pow_clog Nat.one_lt_two N
  have hNpow : (N : ℝ) ≤ (2 : ℝ) ^ lgN := by
    exact_mod_cast hNpowNat
  have hs : s = 4 * lgN := by
    dsimp [s, lgN, highBandEtaSpectralFrequencyBits,
      highBandEtaSpectralLogBits]
  have hsPowNat : N ^ 4 ≤ 2 ^ (4 * lgN) :=
    calc N ^ 4 ≤ (2 ^ lgN) ^ 4 := Nat.pow_le_pow_left hNpowNat 4
      _ = 2 ^ (4 * lgN) := by ring
  have hsPow : (N : ℝ) ^ 4 ≤ (2 : ℝ) ^ s := by
    have hcast : (N ^ 4 : ℝ) ≤ (2 ^ (4 * lgN) : ℕ) := by
      exact_mod_cast hsPowNat
    simpa [hs] using hcast
  have hmesh :
      1 / (2 : ℝ) ^ s ≤ 1 / (N : ℝ) ^ 4 := by
    have h := one_div_le_one_div_of_le (by positivity : (0 : ℝ) < (N : ℝ) ^ 4) hsPow
    simpa using h
  have hMlower :
      256 * (Real.log (N : ℝ)) ^ 2 ≤ (M : ℝ) := by
    dsimp [M]
    exact highBandKernelDyadicNodeCount_lower (N : ℝ)
  have hMreal : (256 : ℝ) ≤ (M : ℝ) := by
    have hlogSq : (4 : ℝ) ≤ (Real.log (N : ℝ)) ^ 2 := by
      have h := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 2)
        hlog 2
      nlinarith
    calc
      (256 : ℝ) ≤ 256 * (Real.log (N : ℝ)) ^ 2 := by nlinarith
      _ ≤ (M : ℝ) := hMlower
  have hroot : 16 * Real.log (N : ℝ) ≤ Real.sqrt (M : ℝ) := by
    have hroot' :
        Real.sqrt (256 * (Real.log (N : ℝ)) ^ 2) ≤
          Real.sqrt (M : ℝ) :=
      Real.sqrt_le_sqrt hMlower
    have hsq :
        Real.sqrt (256 * (Real.log (N : ℝ)) ^ 2) =
          16 * Real.log (N : ℝ) := by
      have hEq :
          256 * (Real.log (N : ℝ)) ^ 2 =
            (16 * Real.log (N : ℝ)) ^ 2 := by ring
      rw [hEq, Real.sqrt_sq (by positivity)]
    rw [hsq] at hroot'
    exact hroot'
  have hExp :
      Real.exp (-Real.sqrt (M : ℝ) / 4) ≤
        1 / (N : ℝ) ^ 4 := by
    have hN1 : 1 ≤ N := by exact_mod_cast hNge1
    have h := highBandEtaSpectral_exp_neg_le_inv_pow N 4 hN1
      (Real.sqrt (M : ℝ) / 4) (by push_cast; linarith [hroot])
    have e : -Real.sqrt (M : ℝ) / 4 = -(Real.sqrt (M : ℝ) / 4) := by ring
    rw [e]
    exact h
  have hseries :
      0 ≤ (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ∧
      (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ≤ 2 :=
    ⟨tsum_nonneg (fun n => by positivity),
      highBandEtaSpectralReciprocalSquareSeries_le_two⟩
  have halias :
      2 * highBandAliasFourierConstant *
          Real.exp (-Real.sqrt (M : ℝ) / 4) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ≤
        4 * highBandAliasFourierConstant / (N : ℝ) ^ 4 := by
    have hseriesProduct :
        Real.exp (-Real.sqrt (M : ℝ) / 4) *
            (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ≤
          (1 / (N : ℝ) ^ 4) * 2 := by
      calc
        Real.exp (-Real.sqrt (M : ℝ) / 4) *
            (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))
          ≤ Real.exp (-Real.sqrt (M : ℝ) / 4) * 2 :=
            mul_le_mul_of_nonneg_left hseries.2
              (Real.exp_pos _).le
        _ ≤ (1 / (N : ℝ) ^ 4) * 2 :=
          mul_le_mul_of_nonneg_right hExp (by norm_num)
    calc
      2 * highBandAliasFourierConstant *
          Real.exp (-Real.sqrt (M : ℝ) / 4) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))
        = (2 * highBandAliasFourierConstant) *
            (Real.exp (-Real.sqrt (M : ℝ) / 4) *
              (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) := by ring
      _ ≤ (2 * highBandAliasFourierConstant) *
            ((1 / (N : ℝ) ^ 4) * 2) :=
          mul_le_mul_of_nonneg_left hseriesProduct
            (mul_nonneg (by norm_num) highBandAliasFourierConstant_pos.le)
      _ = 4 * highBandAliasFourierConstant / (N : ℝ) ^ 4 := by ring
  have hmeshTerm :
      12 * Real.pi / (2 : ℝ) ^ s ≤
        12 * Real.pi / (N : ℝ) ^ 4 := by
    calc 12 * Real.pi / (2 : ℝ) ^ s = 12 * Real.pi * (1 / (2 : ℝ) ^ s) := by ring
      _ ≤ 12 * Real.pi * (1 / (N : ℝ) ^ 4) :=
        mul_le_mul_of_nonneg_left hmesh (by positivity)
      _ = 12 * Real.pi / (N : ℝ) ^ 4 := by ring
  calc
    12 * Real.pi / (2 : ℝ) ^ s +
        2 * highBandAliasFourierConstant *
          Real.exp (-Real.sqrt (M : ℝ) / 4) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))
      ≤ 12 * Real.pi / (N : ℝ) ^ 4 +
          4 * highBandAliasFourierConstant / (N : ℝ) ^ 4 :=
        add_le_add hmeshTerm halias
    _ = (12 * Real.pi + 4 * highBandAliasFourierConstant) /
          (N : ℝ) ^ 4 := by ring



/-- The generated kernel-node weight error is bounded by
2^27·2^(-3 log₂N): the primitive accumulator contributes 2^22,
and the analytic truncation tail is absorbed in the same scale. -/
theorem highBandEtaSpectralKernelNodeWeightErrorBound_le
    (N : ℕ) (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6) :
    highBandEtaSpectralKernelNodeWeightErrorBound
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralPrimitiveCutoff N) ≤
      2 ^ 27 / (2 : ℝ) ^
        (3 * highBandEtaSpectralLogBits N) := by
  let lgN := highBandEtaSpectralLogBits N
  let r := highBandEtaSpectralGridExponent N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let L := highBandEtaSpectralPrimitiveCutoff N
  let q := p0 + k + 2
  let E : ℝ := 1 / (2 : ℝ) ^ (3 * lgN)
  let εP : ℝ :=
    highBandEtaSpectralPrimitiveFixedPointErrorBound r pArg p0 k L +
      2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
        (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹))
  let εR : ℝ := 1 / (2 * (2 : ℝ) ^ q)
  have hlam : 10 ≤ lgN := highBandEtaSpectralLogBits_ge_ten N hN
  have hE0 : (0 : ℝ) ≤ E := by
    dsimp [E]
    positivity
  have hfixed :
      highBandEtaSpectralPrimitiveFixedPointErrorBound r pArg p0 k L ≤
        2 ^ 22 * E := by
    simpa [r, pArg, p0, k, L, lgN, E, div_eq_mul_inv,
      highBandEtaSpectralGridExponent,
      highBandEtaSpectralArgumentBits,
      highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits,
      highBandEtaSpectralPrimitiveCutoff] using
      highBandEtaSpectralPrimitiveFixedPointErrorBound_le N hN hTarget
  have htailBounds := highBandEtaSpectralLogTailBounds N
  rcases htailBounds with ⟨hLtail, _hGrid, _hGap⟩
  have hlog : 0 ≤ Real.log (N : ℝ) := by
    apply Real.log_nonneg
    exact_mod_cast (show 1 ≤ N by omega)
  have hroot : 300 * Real.log (N : ℝ) ≤ Real.sqrt (L : ℝ) := by
    have hsq :
        (300 * Real.log (N : ℝ)) ^ 2 ≤ (L : ℝ) := by
      nlinarith [hLtail]
    have hsqrt := Real.sq_sqrt (show 0 ≤ (L : ℝ) by positivity)
    have hnonneg := Real.sqrt_nonneg (L : ℝ)
    nlinarith
  have hFourierTail :
      (2 : ℝ) ^ 18 * Real.exp (-Real.sqrt (L : ℝ)) ≤ E := by
    dsimp [E]
    apply highBandEtaSpectral_exp_coeff_le_inv_dyadic
      N 300 18 (3 * lgN) (by omega) (Real.sqrt (L : ℝ)) _
    · have h : 18 + 3 * lgN ≤ 300 * (lgN - 1) := by omega
      exact h
    · push_cast
      linarith
  have hseries :
      0 ≤ (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) ∧
      (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) ≤ 2 :=
    ⟨tsum_nonneg (fun j => by positivity),
      by simpa [Nat.cast_add, Nat.cast_one] using
        highBandEtaSpectralReciprocalSquareSeries_le_two⟩
  have htail :
      2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
          (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) ≤ E := by
    calc
      2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
          (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹))
        ≤ 2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) * 2 :=
          mul_le_mul_of_nonneg_left hseries.2 (by positivity)
      _ = 2 ^ 18 * Real.exp (-Real.sqrt (L : ℝ)) := by ring
      _ ≤ E := hFourierTail
  have hP : εP ≤ 2 ^ 23 * E := by
    dsimp [εP]
    calc
      _ ≤ 2 ^ 22 * E + E := add_le_add hfixed htail
      _ ≤ 2 ^ 23 * E := by linarith [hE0]
  have hq : q = 52 * lgN + 14 := by
    dsimp [q, p0, k, highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits]
    omega
  have hqPow : (2 : ℝ) ^ (3 * lgN) ≤ (2 : ℝ) ^ q := by
    have hqNat : 3 * lgN ≤ q := by rw [hq]; omega
    exact_mod_cast
      (Nat.pow_le_pow_right (by omega : 0 < 2) hqNat)
  have hround : 1 / (2 : ℝ) ^ q ≤ E := by
    dsimp [E]
    exact one_div_le_one_div_of_le (by positivity) hqPow
  have hR : 0 ≤ εR ∧ εR ≤ E := by
    constructor
    · dsimp [εR]
      positivity
    · dsimp [εR, E]
      apply one_div_le_one_div_of_le (by positivity)
      linarith [hqPow, (by positivity : (0 : ℝ) < (2 : ℝ) ^ q)]
  have hfactor : 9 / 4 + εR ≤ 4 := by
    have hsmall : εR ≤ 1 := by
      exact le_trans hR.2 (by
        have hpow : 1 ≤ (2 : ℝ) ^ (3 * lgN) := one_le_pow₀ (by norm_num)
        dsimp [E]
        apply (div_le_one (by positivity)).2
        linarith)
    linarith
  suffices h :
      1 / (2 : ℝ) ^ q + 2 * εP * (9 / 4 + εR) + εR ≤
        2 ^ 27 * E by
    have h2 : (2 : ℝ) ^ 27 * E =
        2 ^ 27 / (2 : ℝ) ^ (3 * highBandEtaSpectralLogBits N) := by
      dsimp [E, lgN]
      ring
    rw [← h2]
    exact h
  have hmain :
      2 * εP * (9 / 4 + εR) ≤ 2 * (2 ^ 23 * E) * 4 := by
    calc
      2 * εP * (9 / 4 + εR)
          ≤ 2 * (2 ^ 23 * E) * (9 / 4 + εR) :=
        mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hP (by norm_num))
          (by positivity)
      _ ≤ 2 * (2 ^ 23 * E) * 4 :=
        mul_le_mul_of_nonneg_left hfactor (by positivity)
  calc
    1 / (2 : ℝ) ^ q + 2 * εP * (9 / 4 + εR) + εR
        ≤ E + 2 * (2 ^ 23 * E) * 4 + E :=
      add_le_add (add_le_add hround hmain) hR.2
    _ ≤ 2 ^ 27 * E := by linarith [hE0]



/-- The complete fixed-point arithmetic remainder at a kernel node is
O(2^(-3 log₂N)); it includes the primitive-derived weight and signed phase
certificates as well as the final fixed-point product rounding. -/
theorem highBandEtaSpectralKernelArithmeticRemainder_le
    (N : ℕ) (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6) :
    highBandEtaSpectralKernelArithmeticRemainder N ≤
      2 ^ 31 / (2 : ℝ) ^
        (3 * highBandEtaSpectralLogBits N) := by
  let lgN := highBandEtaSpectralLogBits N
  let E : ℝ := 1 / (2 : ℝ) ^ (3 * lgN)
  let werr := highBandEtaSpectralKernelNodeWeightErrorBound
    (highBandEtaSpectralGridExponent N)
    (highBandEtaSpectralArgumentBits N)
    (highBandEtaSpectralPiBits N)
    (highBandEtaSpectralRangeBits N)
    (highBandEtaSpectralPrimitiveCutoff N)
  let perr := highBandEtaSpectralPrimitivePhaseErrorBound
    (highBandEtaSpectralPiBits N)
    (highBandEtaSpectralRangeBits N)
    (highBandEtaSpectralPhaseModeCutoff N)
  let q := highBandEtaSpectralOutputBits N
  have hlam : 10 ≤ lgN := highBandEtaSpectralLogBits_ge_ten N hN
  have hE0 : (0 : ℝ) ≤ E := by
    dsimp [E]
    positivity
  have hwerr : werr ≤ 2 ^ 27 * E := by
    simpa [werr, E, div_eq_mul_inv, lgN,
      highBandEtaSpectralGridExponent,
      highBandEtaSpectralArgumentBits,
      highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits,
      highBandEtaSpectralPrimitiveCutoff] using
      highBandEtaSpectralKernelNodeWeightErrorBound_le N hN hTarget
  have hperr0 : 0 ≤ perr :=
    highBandEtaSpectralPrimitivePhaseErrorBound_nonneg _ _ _
  have hphaseCut :
      (highBandEtaSpectralPhaseModeCutoff N : ℝ) ≤
        (2 : ℝ) ^
          (6 * highBandEtaSpectralLogBits N + 5) :=
    highBandEtaSpectralPhaseModeCutoff_le_dyadic N (by omega)
  have hphase :
      perr ≤ E := by
    have h := highBandEtaSpectralPrimitivePhaseErrorBound_le
      N (highBandEtaSpectralPhaseModeCutoff N) (by omega) hphaseCut
    have hstrong :
        1 / (2 : ℝ) ^
            (9 * highBandEtaSpectralLogBits N) ≤ E := by
      dsimp [E]
      apply one_div_le_one_div_of_le (by positivity)
      exact pow_le_pow_right₀ (by norm_num) (by omega)
    have h' : perr ≤ 1 / (2 : ℝ) ^ (9 * highBandEtaSpectralLogBits N) := h
    exact h'.trans hstrong
  have hq : q = 52 * lgN + 14 := by
    exact highBandEtaSpectralOutputBits_eq N
  have hround : 1 / (2 : ℝ) ^ q ≤ E := by
    dsimp [E]
    apply one_div_le_one_div_of_le (by positivity)
    exact_mod_cast
      (Nat.pow_le_pow_right (by omega : 0 < 2)
        (by rw [hq]; omega))
  have hphaseOne : perr ≤ 1 := by
    have hE : E ≤ 1 := by
      dsimp [E]
      apply (div_le_one (by positivity)).2
      exact one_le_pow₀ (by norm_num)
    exact hphase.trans hE
  have hweightFactor : 1 + perr ≤ 2 := by linarith
  have hphaseFactor : 9 / 4 * perr ≤ 3 * E := by
    calc
      9 / 4 * perr ≤ 9 / 4 * E :=
        mul_le_mul_of_nonneg_left hphase (by norm_num)
      _ ≤ 3 * E := by linarith [hE0]
  have hweightTerm :
      werr * (1 + perr) ≤ 2 ^ 28 * E := by
    calc
      werr * (1 + perr)
          ≤ (2 ^ 27 * E) * (1 + perr) :=
        mul_le_mul_of_nonneg_right hwerr (by linarith [hperr0])
      _ ≤ (2 ^ 27 * E) * 2 :=
        mul_le_mul_of_nonneg_left hweightFactor (by positivity)
      _ = 2 ^ 28 * E := by ring
  have hinside :
      1 / (2 : ℝ) ^ q +
        werr * (1 + perr) + 9 / 4 * perr ≤
      2 ^ 29 * E := by
    calc
      _ ≤ E + 2 ^ 28 * E + 3 * E :=
        add_le_add (add_le_add hround hweightTerm) hphaseFactor
      _ ≤ 2 ^ 29 * E := by linarith [hE0]
  unfold highBandEtaSpectralKernelArithmeticRemainder
  have hnonneg : 0 ≤
      1 / (2 : ℝ) ^ (highBandEtaSpectralOutputBits N) +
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
        9 / 4 *
          highBandEtaSpectralPrimitivePhaseErrorBound
            (highBandEtaSpectralPiBits N)
            (highBandEtaSpectralRangeBits N)
            (highBandEtaSpectralPhaseModeCutoff N) := by
    have hw0 := highBandEtaSpectralKernelNodeWeightErrorBound_nonneg
      (highBandEtaSpectralGridExponent N)
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N)
      (highBandEtaSpectralPrimitiveCutoff N)
    have hp0 := highBandEtaSpectralPrimitivePhaseErrorBound_nonneg
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N)
      (highBandEtaSpectralPhaseModeCutoff N)
    have h2 := mul_nonneg hw0 (add_nonneg zero_le_one hp0)
    have h3 : 0 ≤ (9 / 4 : ℝ) *
        highBandEtaSpectralPrimitivePhaseErrorBound
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralPhaseModeCutoff N) :=
      mul_nonneg (by norm_num)
        (highBandEtaSpectralPrimitivePhaseErrorBound_nonneg
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralPhaseModeCutoff N))
    have h1 : (0 : ℝ) ≤
        1 / (2 : ℝ) ^ (highBandEtaSpectralOutputBits N) := by
      positivity
    linarith
  have hfactor : (4 / 3 : ℝ) ≤ 2 := by norm_num
  calc
    (4 / 3 : ℝ) *
        (1 / (2 : ℝ) ^ (highBandEtaSpectralOutputBits N) +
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
          9 / 4 *
            highBandEtaSpectralPrimitivePhaseErrorBound
              (highBandEtaSpectralPiBits N)
              (highBandEtaSpectralRangeBits N)
              (highBandEtaSpectralPhaseModeCutoff N))
      ≤ (4 / 3 : ℝ) * (2 ^ 29 * E) := by
        exact mul_le_mul_of_nonneg_left hinside (by norm_num)
    _ ≤ 2 * (2 ^ 29 * E) := by
      exact mul_le_mul_of_nonneg_right hfactor (by positivity)
    _ = 2 ^ 30 * E := by ring
    _ ≤ 2 ^ 31 * E := by
      nlinarith [show 0 ≤ E from by positivity]
    _ = 2 ^ 31 / (2 : ℝ) ^
          (3 * highBandEtaSpectralLogBits N) := by
      dsimp [E]
      ring



/-- The complete arbitrary-real kernel floor-grid error is O(N^-3).
The analytic sampling/alias part is O(N^-4), and the fixed-point arithmetic
remainder is O(2^(-3 log₂N)) ≤ O(N^-3). -/
theorem highBandEtaSpectralKernelGlobalFloorGridError_le_inv_cube :
    ∃ C N₀ : ℝ, 0 ≤ C ∧ 1024 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ (N : ℝ) →
        highBandEtaSpectralKernelGlobalFloorGridError N ≤
          C / (N : ℝ) ^ 3 := by
  obtain ⟨Ntarget, hNtarget, htarget⟩ :=
    highBandEtaSpectralGridTarget_eventually_le_sixth_power
  obtain ⟨Nanalytic, hNanalytic, hanalytic⟩ :=
    highBandEtaSpectralKernelAnalyticFloorGridError_le_inv_fourth
  let Canalytic : ℝ :=
    12 * Real.pi + 4 * highBandAliasFourierConstant
  let C : ℝ := 2 ^ 31 + Canalytic
  let N₀ : ℝ := max Nanalytic (max (Ntarget : ℝ) 1024)
  have hCanalytic0 : 0 ≤ Canalytic := by
    dsimp [Canalytic]
    exact add_nonneg (by positivity)
      (mul_nonneg (by norm_num) highBandAliasFourierConstant_pos.le)
  have hC : 0 ≤ C := by
    dsimp [C]
    exact add_nonneg (by positivity) hCanalytic0
  have hN₀ : 1024 ≤ N₀ := by
    dsimp [N₀]
    exact le_trans (le_max_right _ _) (le_max_right _ _)
  refine ⟨C, N₀, hC, hN₀, ?_⟩
  intro N hN
  have hNanalytic' : Nanalytic ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) hN
  have hNtarget' : (Ntarget : ℝ) ≤ (N : ℝ) :=
    le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hN
  have hNtargetNat : Ntarget ≤ N := by exact_mod_cast hNtarget'
  have hN1024 : 1024 ≤ N := by
    have h : (1024 : ℝ) ≤ (N : ℝ) :=
      le_trans (le_trans (le_max_right _ _) (le_max_right _ _)) hN
    exact_mod_cast h
  have hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6 :=
    htarget N hNtargetNat
  have hArithmetic :=
    highBandEtaSpectralKernelArithmeticRemainder_le N hN1024 hTarget
  have hNpowNat :
      N ^ 3 ≤ 2 ^ (3 * highBandEtaSpectralLogBits N) := by
    have hNpow :
        N ≤ 2 ^ highBandEtaSpectralLogBits N := by
      dsimp [highBandEtaSpectralLogBits]
      exact Nat.le_pow_clog Nat.one_lt_two N
    calc
      N ^ 3 ≤ (2 ^ highBandEtaSpectralLogBits N) ^ 3 :=
        Nat.pow_le_pow_left hNpow 3
      _ = 2 ^ (3 * highBandEtaSpectralLogBits N) := by
        rw [pow_mul']
  have hNpow :
      (N : ℝ) ^ 3 ≤
        (2 : ℝ) ^ (3 * highBandEtaSpectralLogBits N) := by
    exact_mod_cast hNpowNat
  have hArithmetic' :
      highBandEtaSpectralKernelArithmeticRemainder N ≤
        (2 ^ 31 : ℝ) / (N : ℝ) ^ 3 := by
    have hpow :
        (2 : ℝ) ^ 31 /
            (2 : ℝ) ^ (3 * highBandEtaSpectralLogBits N) ≤
          (2 : ℝ) ^ 31 / (N : ℝ) ^ 3 :=
      div_le_div_of_nonneg_left (by positivity)
        (by positivity) hNpow
    exact hArithmetic.trans hpow
  have hAn :=
    hanalytic N hNanalytic'
  have hCanalytic : 0 ≤ Canalytic := hCanalytic0
  have hNge1 : (1 : ℝ) ≤ (N : ℝ) := by
    exact_mod_cast (show 1 ≤ N by omega)
  have hNpow4 :
      (N : ℝ) ^ 3 ≤ (N : ℝ) ^ 4 := by
    exact pow_le_pow_right₀ hNge1 (by norm_num)
  have hAn' :
      Canalytic / (N : ℝ) ^ 4 ≤
        Canalytic / (N : ℝ) ^ 3 :=
    div_le_div_of_nonneg_left hCanalytic
      (by positivity) hNpow4
  change
    (12 * Real.pi / (2 : ℝ) ^ highBandEtaSpectralFrequencyBits N +
      2 * highBandAliasFourierConstant *
        Real.exp
          (-Real.sqrt
            (highBandKernelDyadicNodeCount (N : ℝ) : ℝ) / 4) *
        (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) +
      highBandEtaSpectralKernelArithmeticRemainder N) ≤
      C / (N : ℝ) ^ 3
  calc
    _ ≤ Canalytic / (N : ℝ) ^ 4 +
        (2 ^ 31 : ℝ) / (N : ℝ) ^ 3 :=
      add_le_add hAn hArithmetic'
    _ ≤ Canalytic / (N : ℝ) ^ 3 +
        (2 ^ 31 : ℝ) / (N : ℝ) ^ 3 :=
      add_le_add hAn' le_rfl
    _ = C / (N : ℝ) ^ 3 := by
      dsimp [C]
      ring



/-- The spectral floor-grid replacement remains O(N^-2) after imposing
a lower bound on the first (column) coordinate.  The approximation is
proved pointwise on the retained pair set, while the same full
factorization-pair budget controls its cardinality. -/
theorem highBandEtaSpectralDyadicInteriorPairSumError_le_inv_sq_of_column_lower_bound
    (A : ℕ) :
    ∃ C N₀ : ℝ, 0 ≤ C ∧ 2 ≤ N₀ ∧
      ∀ N Y : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        |(∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ (highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
              highBandPairKernelContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p) -
          (∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ (highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
              highBandPairKernelApproxContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p
                (highBandEtaSpectralKernelFloorGridValue N))| ≤
          C / (N : ℝ) ^ 2 := by
  obtain ⟨Nfloor, hNfloor, hfloor⟩ :=
    highBandEtaSpectralKernelFloorGridUniformError_explicit
  obtain ⟨Ckernel, Nkernel, hCkernel, hNkernel, hkernel⟩ :=
    highBandEtaSpectralKernelGlobalFloorGridError_le_inv_cube
  obtain ⟨Cpair, Npair, hCpair, hNpair, hpair⟩ :=
    highBandDyadicPairBudget_le_self
  let C : ℝ := Ckernel
  let N₀ : ℝ := max Nfloor (max Nkernel Npair)
  have hC : 0 ≤ C := by dsimp [C]; exact hCkernel
  have hN₀ : 2 ≤ N₀ :=
    le_trans (le_trans (le_trans (by norm_num) hNkernel) (le_max_left _ _))
      (le_max_right _ _)
  refine ⟨C, N₀, hC, hN₀, ?_⟩
  intro N Y H hN hY hH
  have hNfloor' : Nfloor ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) hN
  have hNkernel' : Nkernel ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) (le_trans (le_max_right _ _) hN)
  have hNpair' : Npair ≤ (N : ℝ) :=
    le_trans (le_max_right _ _) (le_trans (le_max_right _ _) hN)
  have hNpos : 0 < (N : ℝ) :=
    lt_of_lt_of_le (by norm_num) (le_trans hN₀ hN)
  have hHpos : 0 < H :=
    lt_of_lt_of_le (Real.rpow_pos_of_pos hNpos _) hH
  let U : ℝ := 9 * (Real.log (N : ℝ)) ^ 2
  let ε : ℝ := highBandEtaSpectralKernelGlobalFloorGridError N
  have hU : 0 ≤ U := by dsimp [U]; positivity
  have hε : 0 ≤ ε := by
    dsimp [ε]
    exact highBandEtaSpectralKernelGlobalFloorGridError_nonneg N
  have happrox : ∀ ξ : ℝ, |ξ| ≤ U →
      |highBandKernel ξ -
        highBandEtaSpectralKernelFloorGridValue N ξ| ≤ ε := by
    intro ξ hξ
    have h := hfloor N hNfloor' ξ
      (by simpa [U, highBandEtaSpectralFrequencyEnvelope] using hξ)
    simpa [ε] using h
  have hpairApprox :
      ∀ j ∈ Finset.range (highBandFiniteBandCount N),
        ∀ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          |highBandKernel
              ((H * (2 : ℝ) ^ (j + 1) / (p.1 : ℝ)) *
                ((N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ))) -
            highBandEtaSpectralKernelFloorGridValue N
              ((H * (2 : ℝ) ^ (j + 1) / (p.1 : ℝ)) *
                ((N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)))| ≤ ε := by
    intro j hj p hp
    apply happrox
    exact highBandBandInteriorPairSet_frequency_abs_le
      N Y U H (H * (2 : ℝ) ^ (j + 1))
      (by positivity) hU hp
  have hsum :=
    highBandDyadicInteriorPairSet_approx_error_of_column_lower_bound
      N Y A U H ε (highBandFiniteBandCount N)
      (highBandEtaSpectralKernelFloorGridValue N)
      hHpos hε hpairApprox
  have hbudget :
      (highBandFiniteBandCount N : ℝ) *
        ((highBandFactorizationPairSet N Y U H).card : ℝ) *
          ((Y : ℝ) / H) ≤ (N : ℝ) := by
    have h := hpair.2.2 N Y H hNpair' hY hH
    simpa [U] using h
  calc
    |(∑ j ∈ Finset.range (highBandFiniteBandCount N),
        ∑ p ∈ (highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range (highBandFiniteBandCount N),
        ∑ p ∈ (highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p
            (highBandEtaSpectralKernelFloorGridValue N))|
      ≤ (highBandFiniteBandCount N : ℝ) *
          ((highBandFactorizationPairSet N Y U H).card : ℝ) *
            ((Y : ℝ) / H) * ε := hsum
    _ ≤ (N : ℝ) * ε :=
      mul_le_mul_of_nonneg_right hbudget hε
    _ ≤ C / (N : ℝ) ^ 2 := by
      have hkernel' :
          highBandEtaSpectralKernelGlobalFloorGridError N ≤
            C / (N : ℝ) ^ 3 := by
        simpa [C] using hkernel N hNkernel'
      calc
        (N : ℝ) * ε ≤ (N : ℝ) * (C / (N : ℝ) ^ 3) :=
          mul_le_mul_of_nonneg_left hkernel' hNpos.le
        _ ≤ C / (N : ℝ) ^ 2 := by
          calc
            (N : ℝ) * (C / (N : ℝ) ^ 3) = C / (N : ℝ) ^ 2 := by field_simp
            _ ≤ C / (N : ℝ) ^ 2 := le_rfl

/-- The complete dyadic-interior replacement by the generated spectral
floor-grid evaluator is O(N^-2). This uses the shared once-per-product
factorization pair budget; the spectral approximation itself contributes
only the O(N^-3) kernel error. -/
theorem highBandEtaSpectralDyadicInteriorPairSumError_le_inv_sq :
    ∃ C N₀ : ℝ, 0 ≤ C ∧ 2 ≤ N₀ ∧
      ∀ N Y : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        |(∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1)),
              highBandPairKernelContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p) -
          (∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1)),
              highBandPairKernelApproxContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p
                (highBandEtaSpectralKernelFloorGridValue N))| ≤
          C / (N : ℝ) ^ 2 := by
  obtain ⟨Ckernel, Nkernel, hCkernel, hNkernel, hkernel⟩ :=
    highBandEtaSpectralKernelGlobalFloorGridError_le_inv_cube
  obtain ⟨Npair, hNpair, hpair⟩ :=
    highBandEtaSpectralDyadicInteriorPairSumError
  let C : ℝ := Ckernel
  let N₀ : ℝ := max Nkernel Npair
  have hC : 0 ≤ C := by dsimp [C]; exact hCkernel
  have hN₀ : 2 ≤ N₀ :=
    le_trans (le_trans (by norm_num) hNkernel) (le_max_left _ _)
  refine ⟨C, N₀, hC, hN₀, ?_⟩
  intro N Y H hN hY hH
  have hNkernel' : Nkernel ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) hN
  have hNpair' : Npair ≤ (N : ℝ) :=
    le_trans (le_max_right _ _) hN
  have hNpos : 0 < (N : ℝ) :=
    lt_of_lt_of_le (by norm_num) (le_trans hN₀ hN)
  have hsum :=
    hpair N Y H hNpair' hY hH
  have hkernel' :
      highBandEtaSpectralKernelGlobalFloorGridError N ≤
        C / (N : ℝ) ^ 3 := by
    simpa [C] using hkernel N hNkernel'
  calc
    |(∑ j ∈ Finset.range (highBandFiniteBandCount N),
        ∑ p ∈ highBandBandInteriorPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range (highBandFiniteBandCount N),
        ∑ p ∈ highBandBandInteriorPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p
            (highBandEtaSpectralKernelFloorGridValue N))|
      ≤ (N : ℝ) *
          highBandEtaSpectralKernelGlobalFloorGridError N := hsum
    _ ≤ (N : ℝ) * (C / (N : ℝ) ^ 3) :=
      mul_le_mul_of_nonneg_left hkernel' hNpos.le
    _ = C / (N : ℝ) ^ 2 := by
      field_simp

end ThreeTen
end DirichletDivisor
