module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCost

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

/-- Packaged setup-plus-query-plus-Taylor-table bit-cost bound, so downstream
statements can refer to it without re-elaborating the arithmetic. -/
abbrev highBandEtaSpectralSetupQueryTotal
    (M L J pArg p0 k q S B Cword Cwide W : Nat) : Prop :=
  highBandEtaSpectralSetupWordOperations M L J pArg p0 k q *
        highBandEtaSpectralWordBitCost Cword W S +
      highBandEtaSpectralQueryWordOperations J p0 k *
        highBandEtaSpectralWordBitCost Cword W S +
      (q + 5) *
        highBandEtaSpectralTaylorCoefficientBitCost Cwide q S ≤
      Cword * W ^ 2 * (231 * B + 1991 * B ^ 2) * S ^ 7 +
        181 * Cword * B * W ^ 2 * S ^ 5 +
        1775000000 * Cwide * S ^ 5

/-- Compose the cached-setup/Taylor-table bound and the one-query bound.
This interface is deliberately generic in the schedule values: the
lightweight cost module should not import the analytic evaluator merely to
instantiate seven natural-number parameters. -/
theorem highBandEtaSpectralSetupAndQueryBitCost_le_of_width
    (M L J pArg p0 k q S B Cword Cwide W : Nat)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralSetupQueryTotal M L J pArg p0 k q S B Cword Cwide W := by
  have hsetup :=
    highBandEtaSpectralSetupPlusTaylorTableBitCost_le_of_width
      M L J pArg p0 k q S B Cword W Cwide
      hS hB hM hL hJ hpArg hp0 hk hq
  have hquery :=
    highBandEtaSpectralQueryBitCost_le_of_width
      J p0 k S B Cword W hS hB hJ hp0 hk
  exact highBandEtaSpectral_add_rearrange_le _ _ _ _ _ _ hsetup hquery

end ThreeTen
end DirichletDivisor
