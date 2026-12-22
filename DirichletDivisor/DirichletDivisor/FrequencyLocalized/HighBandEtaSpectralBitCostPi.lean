module

public import DirichletDivisor.FrequencyLocalized.FixedPointPi

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

/-- Conservative schoolbook operation count for one summand of
`atanInvFx P m P`. It charges for rebuilding `2^P`, the power
`m^(2k+1)`, the sign power `(-1)^k`, denominator construction,
integer division, signed term multiplication, and accumulation. -/
def highBandEtaSpectralAtanInvTermOperations
    (P k : ℕ) : ℕ :=
  P + (2 * k + 1) + k + 5

/-- Total evaluator operations in the literal `atanInvFx P m P`
definition, using the recursive-power cost convention above. -/
def highBandEtaSpectralAtanInvOperations (P : ℕ) : ℕ :=
  ∑ k ∈ Finset.range P,
    highBandEtaSpectralAtanInvTermOperations P k

/-- Every summand costs at most `4P+5`, hence one arctangent
partial sum costs at most `P(4P+5)`. -/
theorem highBandEtaSpectralAtanInvOperations_le (P : ℕ) :
    highBandEtaSpectralAtanInvOperations P ≤ P * (4 * P + 5) := by
  unfold highBandEtaSpectralAtanInvOperations
  calc
    _ ≤ ∑ k ∈ Finset.range P, (4 * P + 5) := by
      apply Finset.sum_le_sum
      intro k hk
      have hklt : k < P := Finset.mem_range.mp hk
      dsimp [highBandEtaSpectralAtanInvTermOperations]
      omega
    _ = P * (4 * P + 5) := by
      simp [Finset.sum_const, Finset.card_range, nsmul_eq_mul]

/-- Literal Machin construction cost: two length-P arctangent sums,
three final integer arithmetic operations (the two scale multiplications
and subtraction), and no caching assumption inside either sum. -/
def highBandEtaSpectralPiConstructionOperations (P : ℕ) : ℕ :=
  2 * highBandEtaSpectralAtanInvOperations P + 3

/-- The literal uncached Machin evaluator has a conservative quadratic
operation bound. In particular, the repeated construction of `2^P`
inside every summand is charged, rather than treated as a free cached
constant. -/
theorem highBandEtaSpectralPiConstructionOperations_le (P : ℕ) :
    highBandEtaSpectralPiConstructionOperations P ≤
      8 * P ^ 2 + 10 * P + 3 := by
  have h := highBandEtaSpectralAtanInvOperations_le P
  unfold highBandEtaSpectralPiConstructionOperations
  calc
    _ ≤ 2 * (P * (4 * P + 5)) + 3 :=
      Nat.add_le_add_right (Nat.mul_le_mul_left 2 h) 3
    _ = 8 * P ^ 2 + 10 * P + 3 := by ring

/-- The cached-π phase API pays the Machin construction once per setup.
This theorem isolates that one-time charge independently of the phase
and node-operation ledger. -/
theorem highBandEtaSpectralCachedPiSetupCharge_le (P : ℕ) :
    highBandEtaSpectralPiConstructionOperations P ≤
      8 * P ^ 2 + 10 * P + 3 :=
  highBandEtaSpectralPiConstructionOperations_le P

end ThreeTen
end DirichletDivisor
