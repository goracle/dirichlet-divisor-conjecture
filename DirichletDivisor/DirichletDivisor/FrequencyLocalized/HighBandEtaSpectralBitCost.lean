module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostOps

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- A schoolbook bit-cost contract for one fixed-point word operation:
all signed-integer operands and outputs have at most W*s bits, and the
constant number of multiplication/division/addition primitives inside one
word operation is absorbed in Cword. -/
def highBandEtaSpectralWordBitCost (Cword W S : ℕ) : ℕ :=
  Cword * (W * S) ^ 2

/-- Schoolbook bit complexity of the cached setup, conditional on the
integer-width contract. The numerical approximation theorems prove accuracy;
they do not by themselves prove this width contract. -/
theorem highBandEtaSpectralSetupBitCost_le_of_width
    (M L J pArg p0 k q S B Cword W : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralSetupWordOperations M L J pArg p0 k q *
        highBandEtaSpectralWordBitCost Cword W S ≤
      Cword * W ^ 2 * (229 * B + 1182 * B ^ 2) * S ^ 7 := by
  have hops :=
    highBandEtaSpectralSetupWordOperations_le
      M L J pArg p0 k q S B hS hB hM hL hJ hpArg hp0 hk hq
  unfold highBandEtaSpectralWordBitCost
  calc
    _ ≤ ((229 * B + 1182 * B ^ 2) * S ^ 5) *
        (Cword * (W * S) ^ 2) :=
      Nat.mul_le_mul_right _ hops
    _ = Cword * W ^ 2 * (229 * B + 1182 * B ^ 2) * S ^ 7 := by ring

/-- Schoolbook bit complexity for one new frequency after setup. -/
theorem highBandEtaSpectralQueryBitCost_le_of_width
    (J p0 k S B Cword W : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hJ : J ≤ B * S ^ 2)
    (hp0 : p0 ≤ 36 * S) (hk : k ≤ 28 * S) :
    highBandEtaSpectralQueryWordOperations J p0 k *
        highBandEtaSpectralWordBitCost Cword W S ≤
      102 * Cword * B * W ^ 2 * S ^ 5 := by
  have hops :=
    highBandEtaSpectralQueryWordOperations_le
      J p0 k S B hS hB hJ hp0 hk
  unfold highBandEtaSpectralWordBitCost
  calc
    _ ≤ (102 * B * S ^ 3) * (Cword * (W * S) ^ 2) :=
      Nat.mul_le_mul_right _ hops
    _ = 102 * Cword * B * W ^ 2 * S ^ 5 := by ring


/-- One factorial-backed Taylor-coefficient construction is charged
separately from ordinary fixed-point word operations. Its intermediate
integers have quadratic precision width (5000*S^2 bits), rather than the
linear W*S width used by the cached evaluator operations. -/
def highBandEtaSpectralTaylorCoefficientBitCost
    (Cwide q S : ℕ) : ℕ :=
  Cwide * (5000 * S ^ 2) ^ 2

/-- The complete Taylor coefficient table has q+5 entries (indices
0,...,q+4). Since q≤66S, constructing the table once costs O(S^5)
schoolbook bit operations, even though its factorial-backed intermediates
are O(S^2) bits wide. This cost must be added once to cached setup; it must
not be hidden inside the linear-width word-cost contract. -/
theorem highBandEtaSpectralTaylorCoefficientTableBitCost_le
    (q S Cwide : ℕ) (hS : 1 ≤ S) (hq : q ≤ 66 * S) :
    (q + 5) * highBandEtaSpectralTaylorCoefficientBitCost Cwide q S ≤
      1775000000 * Cwide * S ^ 5 := by
  have hcount : q + 5 ≤ 71 * S := by omega
  calc
    _ ≤ (71 * S) * highBandEtaSpectralTaylorCoefficientBitCost
        Cwide q S :=
      Nat.mul_le_mul_right _ hcount
    _ = 1775000000 * Cwide * S ^ 5 := by
      simp [highBandEtaSpectralTaylorCoefficientBitCost]
      ring


/-- Cached setup with the exceptional Taylor table charged separately.
The first summand uses the ordinary linear-width W*S word contract; the
second uses the genuine quadratic-width factorial ledger. -/
theorem highBandEtaSpectralSetupPlusTaylorTableBitCost_le_of_width
    (M L J pArg p0 k q S B Cword W Cwide : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralSetupWordOperations M L J pArg p0 k q *
        highBandEtaSpectralWordBitCost Cword W S +
      (q + 5) * highBandEtaSpectralTaylorCoefficientBitCost Cwide q S ≤
      Cword * W ^ 2 * (229 * B + 1182 * B ^ 2) * S ^ 7 +
        1775000000 * Cwide * S ^ 5 := by
  have hregular :=
    highBandEtaSpectralSetupBitCost_le_of_width
      M L J pArg p0 k q S B Cword W
      hS hB hM hL hJ hpArg hp0 hk hq
  have hTaylor :=
    highBandEtaSpectralTaylorCoefficientTableBitCost_le
      q S Cwide hS hq
  exact Nat.add_le_add hregular hTaylor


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
  omega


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
