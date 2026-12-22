module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostSchedule
public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostPi
public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostDimension

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- Parameter bounds feeding the generic setup-and-query cost theorem. -/
theorem highBandEtaSpectralCertifiedParamBounds (N : ℕ) (hN : 8 ≤ N) :
    1 ≤ highBandEtaSpectralScaleParameter N ∧
    1 ≤ highBandEtaSpectralDimensionConstant ∧
    highBandEtaSpectralGridSize N ≤
      highBandEtaSpectralDimensionConstant * highBandEtaSpectralScaleParameter N ^ 2 ∧
    highBandEtaSpectralPrimitiveCutoff N ≤
      highBandEtaSpectralDimensionConstant * highBandEtaSpectralScaleParameter N ^ 2 ∧
    highBandKernelDyadicNodeCount (N : ℝ) ≤
      highBandEtaSpectralDimensionConstant * highBandEtaSpectralScaleParameter N ^ 2 ∧
    highBandEtaSpectralArgumentBits N ≤ 10 * highBandEtaSpectralScaleParameter N ∧
    highBandEtaSpectralPiBits N ≤ 36 * highBandEtaSpectralScaleParameter N ∧
    highBandEtaSpectralRangeBits N ≤ 28 * highBandEtaSpectralScaleParameter N ∧
    highBandEtaSpectralOutputBits N ≤ 66 * highBandEtaSpectralScaleParameter N := by
  have hdim := highBandEtaSpectralScheduleDimensionBounds N (by omega)
  have hprec := highBandEtaSpectralSchedulePrecisionBounds N
  refine ⟨?_, ?_, hdim.2.1, hdim.1, hdim.2.2, hprec.1, hprec.2.1, hprec.2.2.1, hprec.2.2.2⟩
  · unfold highBandEtaSpectralScaleParameter
    omega
  · exact le_trans (by norm_num) highBandEtaSpectralDimensionConstant_ge

/-- The setup-and-query bit-cost bound at the concrete schedule values. -/
theorem highBandEtaSpectralCertifiedCost (N : ℕ) (hN : 8 ≤ N) (Cword Cwide : ℕ) :
    highBandEtaSpectralSetupQueryTotal
      (highBandEtaSpectralGridSize N)
      (highBandEtaSpectralPrimitiveCutoff N)
      (highBandKernelDyadicNodeCount (N : ℝ))
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N)
      (highBandEtaSpectralOutputBits N)
      (highBandEtaSpectralScaleParameter N)
      highBandEtaSpectralDimensionConstant
      Cword Cwide highBandEtaSpectralWordWidthConstant := by
  obtain ⟨hS, hB, hM, hL, hJ, hpArg, hp0, hk, hq⟩ :=
    highBandEtaSpectralCertifiedParamBounds N hN
  exact highBandEtaSpectralSetupAndQueryBitCost_le_of_width _ _ _ _ _ _ _ _ _ _ _ _
    hS hB hM hL hJ hpArg hp0 hk hq

/-- End-to-end scheduled certificate: uniformly over every generated
trapezoid node, the raw arithmetic ledger and endpoint storage-width bounds
hold, while the cached setup, one-query evaluator, and exceptional Taylor
table obey the explicit schoolbook bit-cost estimate. The width parameter is
not an extra hypothesis: it is the concrete constant certified by the
primitive accumulator ledger. -/
theorem highBandEtaSpectralCertifiedSetupAndQueryBitCost_eventually
    (Cword Cwide : ℕ) :
    ∃ N₀ : ℕ, 1024 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        (∀ j, j < highBandKernelDyadicNodeCount (N : ℝ) →
          highBandEtaSpectralKernelNodeWeightOperationalWidthLedger N j) ∧
        highBandEtaSpectralSetupQueryTotal
          (highBandEtaSpectralGridSize N)
          (highBandEtaSpectralPrimitiveCutoff N)
          (highBandKernelDyadicNodeCount (N : ℝ))
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralOutputBits N)
          (highBandEtaSpectralScaleParameter N)
          highBandEtaSpectralDimensionConstant
          Cword Cwide highBandEtaSpectralWordWidthConstant := by
  obtain ⟨N₀, hN₀, hledger⟩ :=
    highBandEtaSpectralKernelNodeWeightOperationalWidthLedger_eventually
  exact ⟨N₀, hN₀, fun N hN =>
    ⟨hledger N hN, highBandEtaSpectralCertifiedCost N (by omega) Cword Cwide⟩⟩

end ThreeTen
end DirichletDivisor
