module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostSchedule
public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostDimension

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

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
  have hcost :=
    highBandEtaSpectralScheduledSetupAndQueryBitCost_le_of_width
      N Cword Cwide highBandEtaSpectralWordWidthConstant
      (le_trans hN₀ hN)
  exact ⟨hledger N hN, hcost⟩


end ThreeTen
end DirichletDivisor
