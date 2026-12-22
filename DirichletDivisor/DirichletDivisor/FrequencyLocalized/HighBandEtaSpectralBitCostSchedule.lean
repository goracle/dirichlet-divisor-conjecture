module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCost

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- Instantiate the cached setup, one-query evaluator, and one-time
factorial-backed Taylor table at the actual high-band schedule. The only
remaining analytic input is the ordinary W*S operand-width contract encoded
by the supplied W; the schedule dimensions and precision parameters are no
longer free variables. -/
theorem highBandEtaSpectralScheduledSetupAndQueryBitCost_le_of_width
    (N Cword Cwide W : ℕ) (hN : 1024 ≤ N) :
    highBandEtaSpectralSetupWordOperations
        (highBandEtaSpectralGridSize N)
        (highBandEtaSpectralPrimitiveCutoff N)
        (highBandKernelDyadicNodeCount (N : ℝ))
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralOutputBits N) *
      highBandEtaSpectralWordBitCost Cword W
        (highBandEtaSpectralScaleParameter N) +
    highBandEtaSpectralQueryWordOperations
        (highBandKernelDyadicNodeCount (N : ℝ))
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) *
      highBandEtaSpectralWordBitCost Cword W
        (highBandEtaSpectralScaleParameter N) +
    (highBandEtaSpectralOutputBits N + 5) *
      highBandEtaSpectralTaylorCoefficientBitCost Cwide
        (highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralScaleParameter N) ≤
      Cword * W ^ 2 *
        (229 * highBandEtaSpectralDimensionConstant +
          1182 * highBandEtaSpectralDimensionConstant ^ 2) *
        highBandEtaSpectralScaleParameter N ^ 7 +
      102 * Cword * highBandEtaSpectralDimensionConstant * W ^ 2 *
        highBandEtaSpectralScaleParameter N ^ 5 +
      1775000000 * Cwide *
        highBandEtaSpectralScaleParameter N ^ 5 := by
  let S := highBandEtaSpectralScaleParameter N
  let B := highBandEtaSpectralDimensionConstant
  have hS : 1 ≤ S := by
    dsimp [S, highBandEtaSpectralScaleParameter]
    omega
  have hB : 1 ≤ B := by
    dsimp [B, highBandEtaSpectralDimensionConstant]
    omega
  have hdim := highBandEtaSpectralScheduleDimensionBounds N (by omega)
  have hprec := highBandEtaSpectralSchedulePrecisionBounds N
  have hM : highBandEtaSpectralGridSize N ≤ B * S ^ 2 := by
    simpa [S, B] using hdim.2.1
  have hL : highBandEtaSpectralPrimitiveCutoff N ≤ B * S ^ 2 := by
    simpa [S, B] using hdim.1
  have hJ :
      highBandKernelDyadicNodeCount (N : ℝ) ≤ B * S ^ 2 := by
    simpa [S, B] using hdim.2.2
  have hpArg :
      highBandEtaSpectralArgumentBits N ≤ 10 * S := by
    simpa [S] using hprec.1
  have hp0 :
      highBandEtaSpectralPiBits N ≤ 36 * S := by
    simpa [S] using hprec.2.1
  have hk :
      highBandEtaSpectralRangeBits N ≤ 28 * S := by
    simpa [S] using hprec.2.2.1
  have hq :
      highBandEtaSpectralOutputBits N ≤ 66 * S := by
    simpa [S] using hprec.2.2.2
  have hsetup :=
    highBandEtaSpectralSetupPlusTaylorTableBitCost_le_of_width
      (highBandEtaSpectralGridSize N)
      (highBandEtaSpectralPrimitiveCutoff N)
      (highBandKernelDyadicNodeCount (N : ℝ))
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N)
      (highBandEtaSpectralOutputBits N)
      S B Cword W Cwide hS hB hM hL hJ hpArg hp0 hk hq
  have hquery :=
    highBandEtaSpectralQueryBitCost_le_of_width
      (highBandKernelDyadicNodeCount (N : ℝ))
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N)
      S B Cword W hS hB hJ hp0 hk
  have hcombined := Nat.add_le_add hsetup hquery
  dsimp [S, B] at hcombined ⊢
  simpa only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hcombined



end ThreeTen
end DirichletDivisor
