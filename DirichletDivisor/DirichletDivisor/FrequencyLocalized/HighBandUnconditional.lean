import DirichletDivisor.FrequencyLocalized.HighBandBernoulliMachineBridge
import DirichletDivisor.FrequencyLocalized.HighBandMinFacFromFactoring

set_option maxHeartbeats 1000000

/-!
# The high-band certificate with the single-call `minFac` premise discharged

`highBand_splineBernS_and_spectral_large_column_total_bit_time_certificate`
takes a machine `M` and its subexponential time bound as arguments. The
pinned external theorem (`HighBandMinFacFromFactoring`) supplies both, so the
certificate holds with no algorithmic hypothesis left in this repository.
The only remaining external content is `Factoring.subexponentialRate`
(AI-generated, not human-audited).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The full high-band certificate, with `M` and its time bound produced by
the external factoring theorem rather than assumed. -/
theorem highBand_certificate_of_external_factoring
    (η : ℝ) (hη : 0 < η) (Cword Cwide : ℕ) :
    ∃ M : HighBandMinFacMachine,
      ∃ hT : HighBandSubexponentialBitTime M.machine.time,
        type_of%
          (highBand_splineBernS_and_spectral_large_column_total_bit_time_certificate
            M hT η hη Cword Cwide) := by
  obtain ⟨M, hT⟩ := highBand_minFac_machine_subexponential
  exact ⟨M, hT,
    highBand_splineBernS_and_spectral_large_column_total_bit_time_certificate
      M hT η hη Cword Cwide⟩

end ThreeTen
end DirichletDivisor

open DirichletDivisor.ThreeTen in
#print axioms highBand_certificate_of_external_factoring
