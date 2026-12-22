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

/-- The dual-cache cost contract keeps the existing DFT, phase-table,
primitive-table, and factorial-backed Taylor charges, then adds the two
shared Machin constructions. Their raw temporary widths are budgeted at
1200S bits, independently of the ordinary W*S primitive-storage width. -/
abbrev highBandEtaSpectralDualCacheSetupQueryBitCostTotal
    (M L J pArg p0 k q S B Cword Cwide W : ℕ) : Prop :=
  highBandEtaSpectralSetupWordOperations M L J pArg p0 k q *
      highBandEtaSpectralWordBitCost Cword W S +
    highBandEtaSpectralQueryWordOperations J p0 k *
      highBandEtaSpectralWordBitCost Cword W S +
    (q + 5) * highBandEtaSpectralTaylorCoefficientBitCost Cwide q S +
    (highBandEtaSpectralPiConstructionOperations p0 +
      highBandEtaSpectralPiConstructionOperations q) *
        highBandEtaSpectralWordBitCost Cword 1200 S ≤
    Cword * W ^ 2 * (229 * B + 1182 * B ^ 2) * S ^ 7 +
      102 * Cword * B * W ^ 2 * S ^ 5 +
      1775000000 * Cwide * S ^ 5 +
      66588480000 * Cword * S ^ 7

/-- The two actual precision-specific Machin computations have complete
raw integer ledgers. Every per-term temporary is bounded by 18P+10 bits,
and the final accumulators by 2P+6; both ceilings fit within 1200S bits
under p0≤36S and q≤66S. -/
theorem highBandEtaSpectralDualCachedPiRawBitLengthsAndWidth_le
    (N : ℕ) (hN : 8 ≤ N) :
    highBandEtaSpectralMachinPiRawBitLengths
        (highBandEtaSpectralPiBits N) ∧
    highBandEtaSpectralMachinPiRawBitLengths
        (highBandEtaSpectralOutputBits N) ∧
    18 * highBandEtaSpectralPiBits N + 10 ≤
      1200 * highBandEtaSpectralScaleParameter N ∧
    18 * highBandEtaSpectralOutputBits N + 10 ≤
      1200 * highBandEtaSpectralScaleParameter N := by
  obtain ⟨hS, _hB, _hM, _hL, _hJ, _hpArg, hp0, _hk, hq⟩ :=
    highBandEtaSpectralCertifiedParamBounds N hN
  refine ⟨highBandEtaSpectralMachinPiRawBitLengths_le _,
    highBandEtaSpectralMachinPiRawBitLengths_le _, ?_, ?_⟩
  · omega
  · omega


/-- Concrete scheduled bit-cost certificate for the fully dual-cached
high-band trapezoid. In addition to the previously certified evaluator
costs, this charges both Machin constructions, at p0 for endpoint phases
and q=p0+k+2 for the integrated-mode reciprocal. -/
theorem highBandEtaSpectralCertifiedDualCachedCost
    (N : ℕ) (hN : 8 ≤ N) (Cword Cwide : ℕ) :
    highBandEtaSpectralDualCacheSetupQueryBitCostTotal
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
  obtain ⟨hS, _hB, _hM, _hL, _hJ, _hpArg, hp0, _hk, hq⟩ :=
    highBandEtaSpectralCertifiedParamBounds N hN
  have hbase :=
    highBandEtaSpectralCertifiedCost N hN Cword Cwide
  generalize hSg : highBandEtaSpectralScaleParameter N = S at hS hp0 hq hbase ⊢
  change
    highBandEtaSpectralSetupWordOperations
        (highBandEtaSpectralGridSize N)
        (highBandEtaSpectralPrimitiveCutoff N)
        (highBandKernelDyadicNodeCount (N : ℝ))
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralOutputBits N) *
      highBandEtaSpectralWordBitCost Cword
        highBandEtaSpectralWordWidthConstant S +
    highBandEtaSpectralQueryWordOperations
        (highBandKernelDyadicNodeCount (N : ℝ))
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) *
      highBandEtaSpectralWordBitCost Cword
        highBandEtaSpectralWordWidthConstant S +
    (highBandEtaSpectralOutputBits N + 5) *
      highBandEtaSpectralTaylorCoefficientBitCost
        Cwide (highBandEtaSpectralOutputBits N) S ≤
    Cword * highBandEtaSpectralWordWidthConstant ^ 2 *
        (229 * highBandEtaSpectralDimensionConstant +
          1182 * highBandEtaSpectralDimensionConstant ^ 2) * S ^ 7 +
      102 * Cword * highBandEtaSpectralDimensionConstant *
        highBandEtaSpectralWordWidthConstant ^ 2 * S ^ 5 +
      1775000000 * Cwide * S ^ 5 at hbase
  generalize highBandEtaSpectralDimensionConstant = B at hbase ⊢
  generalize highBandEtaSpectralWordWidthConstant = W at hbase ⊢
  have hPiOps :=
    highBandEtaSpectralDualCachedPiSetupCharge_le_scale
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralOutputBits N) S hS hp0 hq
  have hPiOps' :
      highBandEtaSpectralPiConstructionOperations
          (highBandEtaSpectralPiBits N) +
        highBandEtaSpectralPiConstructionOperations
          (highBandEtaSpectralOutputBits N) ≤
        46242 * S ^ 2 := by
    simpa [highBandEtaSpectralDualCachedPiSetupCharge,
      highBandEtaSpectralCachedPiSetupCharge] using hPiOps
  have hS47 : S ^ 4 ≤ S ^ 7 :=
    Nat.pow_le_pow_right (by omega : 0 < S) (by omega)
  have hPiCost :
      (highBandEtaSpectralPiConstructionOperations
          (highBandEtaSpectralPiBits N) +
        highBandEtaSpectralPiConstructionOperations
          (highBandEtaSpectralOutputBits N)) *
        highBandEtaSpectralWordBitCost Cword 1200 S ≤
        66588480000 * Cword * S ^ 7 := by
    unfold highBandEtaSpectralWordBitCost
    calc
      _ ≤ (46242 * S ^ 2) * (Cword * (1200 * S) ^ 2) :=
        Nat.mul_le_mul_right _ hPiOps'
      _ = 66588480000 * Cword * S ^ 4 := by ring
      _ ≤ 66588480000 * Cword * S ^ 7 :=
        Nat.mul_le_mul_left (66588480000 * Cword) hS47
  unfold highBandEtaSpectralDualCacheSetupQueryBitCostTotal
  exact Nat.add_le_add hbase hPiCost


/-- End-to-end dual-cache schoolbook certificate: at every generated
outer node the primitive arithmetic/storage ledger holds, while the bit
cost includes the DFT/query/Taylor work and both actual shared Machin
caches. The separate raw-width clauses certify that both caches fit the
1200S-bit arithmetic width used in the cost charge. -/
theorem highBandEtaSpectralDualCachedSetupAndQueryBitCost_eventually
    (Cword Cwide : ℕ) :
    ∃ N₀ : ℕ, 1024 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        (∀ j, j < highBandKernelDyadicNodeCount (N : ℝ) →
          highBandEtaSpectralKernelNodeWeightOperationalWidthLedger N j) ∧
        highBandEtaSpectralDualCacheSetupQueryBitCostTotal
          (highBandEtaSpectralGridSize N)
          (highBandEtaSpectralPrimitiveCutoff N)
          (highBandKernelDyadicNodeCount (N : ℝ))
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralOutputBits N)
          (highBandEtaSpectralScaleParameter N)
          highBandEtaSpectralDimensionConstant
          Cword Cwide highBandEtaSpectralWordWidthConstant ∧
        highBandEtaSpectralMachinPiRawBitLengths
          (highBandEtaSpectralPiBits N) ∧
        highBandEtaSpectralMachinPiRawBitLengths
          (highBandEtaSpectralOutputBits N) ∧
        18 * highBandEtaSpectralPiBits N + 10 ≤
          1200 * highBandEtaSpectralScaleParameter N ∧
        18 * highBandEtaSpectralOutputBits N + 10 ≤
          1200 * highBandEtaSpectralScaleParameter N := by
  obtain ⟨N₀, hN₀, hledger⟩ :=
    highBandEtaSpectralKernelNodeWeightOperationalWidthLedger_eventually
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN
  have hcost :=
    highBandEtaSpectralCertifiedDualCachedCost N (by omega) Cword Cwide
  have hpi :=
    highBandEtaSpectralDualCachedPiRawBitLengthsAndWidth_le N (by omega)
  exact ⟨hledger N hN, hcost, hpi.1, hpi.2.1, hpi.2.2.1, hpi.2.2.2⟩


end ThreeTen
end DirichletDivisor
