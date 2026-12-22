module

public import DirichletDivisor.FrequencyLocalized.FixedPointPi
public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostOps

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
def highBandEtaSpectralCachedPiSetupCharge (P : ℕ) : ℕ :=
  highBandEtaSpectralPiConstructionOperations P

theorem highBandEtaSpectralCachedPiSetupCharge_le (P : ℕ) :
    highBandEtaSpectralCachedPiSetupCharge P ≤
      8 * P ^ 2 + 10 * P + 3 :=
  highBandEtaSpectralPiConstructionOperations_le P


/-- Under the spectral precision contract p0 ≤ 36*S, the one-time
literal Machin construction is at most 10731*S^2 word operations.
This makes its quadratic-in-p0 charge explicit at the polylogarithmic
setup scale, without changing the frozen per-node ledger. -/
theorem highBandEtaSpectralCachedPiSetupCharge_le_scale
    (p0 S : ℕ) (hS : 1 ≤ S) (hp0 : p0 ≤ 36 * S) :
    highBandEtaSpectralCachedPiSetupCharge p0 ≤ 10731 * S ^ 2 := by
  have hpi := highBandEtaSpectralCachedPiSetupCharge_le p0
  have hS2 : 1 ≤ S ^ 2 := Nat.one_le_pow 2 S hS
  have hp0sq : p0 ^ 2 ≤ (36 * S) ^ 2 := by
    calc
      p0 ^ 2 = p0 * p0 := by ring
      _ ≤ (36 * S) * (36 * S) := Nat.mul_le_mul hp0 hp0
      _ = (36 * S) ^ 2 := by ring
  have hpoly :
      8 * p0 ^ 2 + 10 * p0 + 3 ≤
        8 * (36 * S) ^ 2 + 10 * (36 * S) + 3 := by
    exact Nat.add_le_add
      (Nat.add_le_add
        (Nat.mul_le_mul_left 8 hp0sq)
        (Nat.mul_le_mul_left 10 hp0))
      le_rfl
  calc
    highBandEtaSpectralCachedPiSetupCharge p0
        ≤ 8 * p0 ^ 2 + 10 * p0 + 3 := hpi
    _ ≤ 8 * (36 * S) ^ 2 + 10 * (36 * S) + 3 := hpoly
    _ ≤ 10731 * S ^ 2 := by nlinarith

/-- Combined cached evaluator operation count: the primitive-weight
setup table, one signed node-phase table for the requested frequency,
and the one-time literal Machin construction. This is the complete
high-level table-building count for the cached trapezoid API, under the
existing word-operation conventions. -/
def highBandEtaSpectralCachedTrapezoidSetupOperations
    (M L J pArg p0 k q : ℕ) : ℕ :=
  highBandEtaSpectralSetupWordOperations M L J pArg p0 k q +
    highBandEtaSpectralQueryWordOperations J p0 k +
    highBandEtaSpectralCachedPiSetupCharge p0

/-- The cached signed trapezoid setup, including its signed phase table
and one-time Machin construction, remains polylogarithmic. The coefficient
is explicit: the audited setup contributes (229*B + 1991*B^2) S^5,
the signed phase table contributes at most 181*B*S^3, and cached pi at
most 10731*S^2; both lower powers are absorbed using B,S >= 1. -/
theorem highBandEtaSpectralCachedTrapezoidSetupOperations_le
    (M L J pArg p0 k q S B : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralCachedTrapezoidSetupOperations
        M L J pArg p0 k q ≤
      (11154 * B + 2003 * B ^ 2) * S ^ 5 := by
  have hsetup :=
    highBandEtaSpectralSetupWordOperations_le
      M L J pArg p0 k q S B hS hB hM hL hJ hpArg hp0 hk hq
  have hquery :=
    highBandEtaSpectralQueryWordOperations_le
      J p0 k S B hS hB hJ hp0 hk
  have hpi :=
    highBandEtaSpectralCachedPiSetupCharge_le_scale p0 S hS hp0
  have hS35 : S ^ 3 ≤ S ^ 5 :=
    Nat.pow_le_pow_right (by omega : 0 < S) (by omega)
  have hS25 : S ^ 2 ≤ S ^ 5 :=
    Nat.pow_le_pow_right (by omega : 0 < S) (by omega)
  have hquery' : highBandEtaSpectralQueryWordOperations J p0 k ≤
      181 * B * S ^ 5 := by
    calc
      _ ≤ 181 * B * S ^ 3 := hquery
      _ ≤ 181 * B * S ^ 5 :=
        Nat.mul_le_mul_left (181 * B) hS35
  have hpi' : highBandEtaSpectralCachedPiSetupCharge p0 ≤
      10731 * B * S ^ 5 := by
    calc
      _ ≤ 10731 * S ^ 2 := hpi
      _ ≤ 10731 * B * S ^ 2 := by
        have h := Nat.mul_le_mul_right (10731 * S ^ 2) hB
        calc 10731 * S ^ 2 = 1 * (10731 * S ^ 2) := by ring
          _ ≤ B * (10731 * S ^ 2) := h
          _ = 10731 * B * S ^ 2 := by ring
      _ ≤ 10731 * B * S ^ 5 :=
        Nat.mul_le_mul_left (10731 * B) hS25
  unfold highBandEtaSpectralCachedTrapezoidSetupOperations
  calc
    _ ≤ (242 * B + 2003 * B ^ 2) * S ^ 5 +
        181 * B * S ^ 5 + 10731 * B * S ^ 5 :=
      Nat.add_le_add (Nat.add_le_add hsetup hquery') hpi'
    _ = (11154 * B + 2003 * B ^ 2) * S ^ 5 := by ring

/-- One-time construction of the integration-precision Machin cache.
The integration scalar uses piFx q, with q bounded by 66S; its
construction is separate from the phase cache at precision p0. -/
theorem highBandEtaSpectralPiConstructionOperations_le_66_scale
    (P S : ℕ) (hS : 1 ≤ S) (hP : P ≤ 66 * S) :
    highBandEtaSpectralPiConstructionOperations P ≤ 35511 * S ^ 2 := by
  have h := highBandEtaSpectralPiConstructionOperations_le P
  have hP2 : P ^ 2 ≤ (66 * S) ^ 2 :=
    Nat.pow_le_pow_left hP 2
  have hpoly :
      8 * P ^ 2 + 10 * P + 3 ≤
        8 * (66 * S) ^ 2 + 10 * (66 * S) + 3 := by
    exact Nat.add_le_add
      (Nat.add_le_add
        (Nat.mul_le_mul_left 8 hP2)
        (Nat.mul_le_mul_left 10 hP))
      le_rfl
  have hS2 : 1 ≤ S ^ 2 := Nat.one_le_pow 2 S hS
  have hSleS2 : S ≤ S ^ 2 := by
    calc
      S = 1 * S := by omega
      _ ≤ S * S := Nat.mul_le_mul_right S hS
      _ = S ^ 2 := by ring
  calc
    highBandEtaSpectralPiConstructionOperations P
        ≤ 8 * P ^ 2 + 10 * P + 3 := h
    _ ≤ 8 * (66 * S) ^ 2 + 10 * (66 * S) + 3 := hpoly
    _ = 34848 * S ^ 2 + 660 * S + 3 := by ring
    _ ≤ 34848 * S ^ 2 + 660 * S ^ 2 + 3 * S ^ 2 := by
      exact Nat.add_le_add
        (Nat.add_le_add le_rfl (Nat.mul_le_mul_left 660 hSleS2))
        (Nat.mul_le_mul_left 3 hS2)
    _ = 35511 * S ^ 2 := by ring


/-- The actual dual-cache setup constructs both shared Machin integers:
piFx p0 for rational phase evaluation and piFx q for the integrated
Fourier-mode reciprocal. -/
def highBandEtaSpectralDualCachedPiSetupCharge
    (p0 q : ℕ) : ℕ :=
  highBandEtaSpectralCachedPiSetupCharge p0 +
    highBandEtaSpectralPiConstructionOperations q

/-- Under the scheduled precision bounds p0≤36S and q≤66S, the two
precision-specific Machin constructions together cost at most 46242S²
word operations. -/
theorem highBandEtaSpectralDualCachedPiSetupCharge_le_scale
    (p0 q S : ℕ) (hS : 1 ≤ S)
    (hp0 : p0 ≤ 36 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralDualCachedPiSetupCharge p0 q ≤ 46242 * S ^ 2 := by
  have hp0Cost :=
    highBandEtaSpectralCachedPiSetupCharge_le_scale p0 S hS hp0
  have hqCost :=
    highBandEtaSpectralPiConstructionOperations_le_66_scale q S hS hq
  unfold highBandEtaSpectralDualCachedPiSetupCharge
  calc
    highBandEtaSpectralCachedPiSetupCharge p0 +
        highBandEtaSpectralPiConstructionOperations q
        ≤ 10731 * S ^ 2 + 35511 * S ^ 2 :=
      Nat.add_le_add hp0Cost hqCost
    _ = 46242 * S ^ 2 := by ring


/-- Operation count for the fully dual-cached trapezoid setup. It includes
the DFT/weight setup, one requested-frequency query, and both shared Machin
constructions, at p0 and q respectively. -/
def highBandEtaSpectralDualCachedTrapezoidSetupOperations
    (M L J pArg p0 k q : ℕ) : ℕ :=
  highBandEtaSpectralCachedTrapezoidSetupOperations M L J pArg p0 k q +
    highBandEtaSpectralPiConstructionOperations q

/-- The fully dual-cached setup is still polylogarithmic. The second
Machin cache contributes at most 35511 B S⁵ after absorbing its S²
construction bound into the existing dimension envelope. -/
theorem highBandEtaSpectralDualCachedTrapezoidSetupOperations_le
    (M L J pArg p0 k q S B : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralDualCachedTrapezoidSetupOperations
        M L J pArg p0 k q ≤
      (46665 * B + 2003 * B ^ 2) * S ^ 5 := by
  have hbase :=
    highBandEtaSpectralCachedTrapezoidSetupOperations_le
      M L J pArg p0 k q S B
      hS hB hM hL hJ hpArg hp0 hk hq
  have hqCost :=
    highBandEtaSpectralPiConstructionOperations_le_66_scale q S hS hq
  have hS25 : S ^ 2 ≤ S ^ 5 :=
    Nat.pow_le_pow_right (by omega : 0 < S) (by omega)
  have hqCost' :
      highBandEtaSpectralPiConstructionOperations q ≤
        35511 * B * S ^ 5 := by
    calc
      highBandEtaSpectralPiConstructionOperations q ≤
          35511 * S ^ 2 := hqCost
      _ ≤ 35511 * B * S ^ 2 := by
        calc
          35511 * S ^ 2 = 1 * (35511 * S ^ 2) := by ring
          _ ≤ B * (35511 * S ^ 2) :=
            Nat.mul_le_mul_right (35511 * S ^ 2) hB
          _ = 35511 * B * S ^ 2 := by ring
      _ ≤ 35511 * B * S ^ 5 :=
        Nat.mul_le_mul_left (35511 * B) hS25
  unfold highBandEtaSpectralDualCachedTrapezoidSetupOperations
  calc
    highBandEtaSpectralCachedTrapezoidSetupOperations
        M L J pArg p0 k q +
      highBandEtaSpectralPiConstructionOperations q
        ≤ (11154 * B + 2003 * B ^ 2) * S ^ 5 +
          35511 * B * S ^ 5 :=
      Nat.add_le_add hbase hqCost'
    _ = (46665 * B + 2003 * B ^ 2) * S ^ 5 := by ring


end ThreeTen
end DirichletDivisor
