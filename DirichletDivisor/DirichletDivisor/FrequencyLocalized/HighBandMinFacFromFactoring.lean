module

public import DirichletDivisor.FrequencyLocalized.HighBandMachineContract
public import Solution

@[expose] public section

/-!
# Discharging the single-call minFac premise from the external factoring proof

`Factoring.subexponentialRate` (IsaacRudich/SubexponentialDeterministicFactoring,
pinned as a Lake dependency; not copied into this repository) supplies one
Mathlib `TM2ComputableInTime` machine for `Nat.minFac` with finite stack
alphabets and, for every `k ≥ 1`, time at most `C_k * 2 ^ (n / k)`.
This module repackages that statement as the local `HighBandMinFacMachine`
together with `HighBandSubexponentialBitTime`.

The external development is AI-generated and not human-audited, so everything
that uses this theorem is conditional on it.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- A finite-alphabet binary TM2 machine for `Nat.minFac` whose time function
is subexponential: the two hypotheses of the high-band certificates, produced
from the external `Factoring.subexponentialRate`. -/
theorem highBand_minFac_machine_subexponential :
    ∃ M : HighBandMinFacMachine,
      HighBandSubexponentialBitTime M.machine.time := by
  obtain ⟨M, hM⟩ := Factoring.subexponentialRate
  obtain ⟨C1, hfin, -⟩ := hM 1 le_rfl
  refine ⟨⟨M, hfin⟩, ?_⟩
  intro k hk
  obtain ⟨C, -, hC⟩ := hM k hk
  exact ⟨C, hC⟩

end ThreeTen
end DirichletDivisor
