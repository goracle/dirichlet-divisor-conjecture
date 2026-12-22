module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostSchedule
public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostDimension

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

set_option maxRecDepth 16384 in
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
        highBandEtaSpectralSetupWordOperations
            (highBandEtaSpectralGridSize N)
            (highBandEtaSpectralPrimitiveCutoff N)
            (highBandKernelDyadicNodeCount (N : ℝ))
            (highBandEtaSpectralArgumentBits N)
            (highBandEtaSpectralPiBits N)
            (highBandEtaSpectralRangeBits N)
            (highBandEtaSpectralOutputBits N) *
          highBandEtaSpectralWordBitCost Cword
            highBandEtaSpectralWordWidthConstant
            (highBandEtaSpectralScaleParameter N) +
        highBandEtaSpectralQueryWordOperations
            (highBandKernelDyadicNodeCount (N : ℝ))
            (highBandEtaSpectralPiBits N)
            (highBandEtaSpectralRangeBits N) *
          highBandEtaSpectralWordBitCost Cword
            highBandEtaSpectralWordWidthConstant
            (highBandEtaSpectralScaleParameter N) +
        (highBandEtaSpectralOutputBits N + 5) *
          highBandEtaSpectralTaylorCoefficientBitCost Cwide
            (highBandEtaSpectralOutputBits N)
            (highBandEtaSpectralScaleParameter N) ≤
          Cword * highBandEtaSpectralWordWidthConstant ^ 2 *
            (229 * highBandEtaSpectralDimensionConstant +
              1182 * highBandEtaSpectralDimensionConstant ^ 2) *
            highBandEtaSpectralScaleParameter N ^ 7 +
          102 * Cword * highBandEtaSpectralDimensionConstant *
            highBandEtaSpectralWordWidthConstant ^ 2 *
            highBandEtaSpectralScaleParameter N ^ 5 +
          1775000000 * Cwide *
            highBandEtaSpectralScaleParameter N ^ 5 := by
  obtain ⟨N₀, hN₀, hledger⟩ :=
    highBandEtaSpectralKernelNodeWeightOperationalWidthLedger_eventually
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN
  have hS : 1 ≤ highBandEtaSpectralScaleParameter N := by
    dsimp [highBandEtaSpectralScaleParameter]
    omega
  have hB : 1 ≤ highBandEtaSpectralDimensionConstant := by
    dsimp [highBandEtaSpectralDimensionConstant]
    omega
  have hdim := highBandEtaSpectralScheduleDimensionBounds N (by omega)
  have hprec := highBandEtaSpectralSchedulePrecisionBounds N
  have hM :
      highBandEtaSpectralGridSize N ≤
        highBandEtaSpectralDimensionConstant *
          highBandEtaSpectralScaleParameter N ^ 2 :=
    hdim.2.1
  have hL :
      highBandEtaSpectralPrimitiveCutoff N ≤
        highBandEtaSpectralDimensionConstant *
          highBandEtaSpectralScaleParameter N ^ 2 :=
    hdim.1
  have hJ :
      highBandKernelDyadicNodeCount (N : ℝ) ≤
        highBandEtaSpectralDimensionConstant *
          highBandEtaSpectralScaleParameter N ^ 2 :=
    hdim.2.2
  have hpArg :
      highBandEtaSpectralArgumentBits N ≤
        10 * highBandEtaSpectralScaleParameter N :=
    hprec.1
  have hp0 :
      highBandEtaSpectralPiBits N ≤
        36 * highBandEtaSpectralScaleParameter N :=
    hprec.2.1
  have hk :
      highBandEtaSpectralRangeBits N ≤
        28 * highBandEtaSpectralScaleParameter N :=
    hprec.2.2.1
  have hq :
      highBandEtaSpectralOutputBits N ≤
        66 * highBandEtaSpectralScaleParameter N :=
    hprec.2.2.2
  have hcost :=
    highBandEtaSpectralSetupAndQueryBitCost_le_of_width
      (highBandEtaSpectralGridSize N)
      (highBandEtaSpectralPrimitiveCutoff N)
      (highBandKernelDyadicNodeCount (N : ℝ))
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N)
      (highBandEtaSpectralOutputBits N)
      (highBandEtaSpectralScaleParameter N)
      highBandEtaSpectralDimensionConstant
      Cword Cwide highBandEtaSpectralWordWidthConstant
      hS hB hM hL hJ hpArg hp0 hk hq
  refine ⟨hledger N hN, ?_⟩
  generalize highBandEtaSpectralWordWidthConstant = W at hcost ⊢
  generalize highBandEtaSpectralDimensionConstant = B at hcost ⊢
  generalize highBandEtaSpectralScaleParameter N = S at hcost ⊢
  exact hcost

end ThreeTen
end DirichletDivisor
