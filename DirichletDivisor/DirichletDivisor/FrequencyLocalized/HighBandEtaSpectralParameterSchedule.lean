module

public import Mathlib.Data.Nat.Log
public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralKernelBridge
public import DirichletDivisor.FrequencyLocalized.HighBandKernelQuadraturePairBudget

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-! ## A common logarithmic precision schedule -/

/-- The natural-number ceiling of log base two. -/
def highBandEtaSpectralLogBits (N : ℕ) : ℕ :=
  Nat.clog 2 N

/-- The primitive cutoff threshold supplied by the proved uniform
fixed-point primitive theorem. -/
noncomputable def highBandEtaSpectralFixedPointCutoffThreshold : ℕ :=
  Classical.choose
    highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal_total_error

/-- The analytic and fixed-point primitive truncation is evaluated at
N^100. This deliberately over-resolves the Fourier tail so that it remains
negligible after the O(log^2 N) mode sum and the global pair multiplier. -/
noncomputable def highBandEtaSpectralPrimitiveCutoff (N : ℕ) : ℕ :=
  max highBandEtaSpectralFixedPointCutoffThreshold
    (Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2))

/-- A second logarithmic-squared gap is reserved for the noncentral DFT
aliases. The fixed 2^20 floor also makes the square-root range hypotheses
uniformly harmless at the smallest admissible input. -/
noncomputable def highBandEtaSpectralAliasGap (N : ℕ) : ℕ :=
  2 ^ 20 + Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2)

/-- The grid must contain the retained modes, the analytic primitive
cutoff, and a full noncentral-alias gap beyond that cutoff. -/
noncomputable def highBandEtaSpectralGridTarget (N : ℕ) : ℕ :=
  highBandEtaSpectralPrimitiveCutoff N + 1 +
    max highBandEtaSpectralAliasCutoff
      (highBandEtaSpectralAliasGap N)

/-- The spectral sample grid is the first power of two at least as large
as the combined primitive/alias target. The DFT grid has M=2^(r+1) points. -/
noncomputable def highBandEtaSpectralGridExponent (N : ℕ) : ℕ :=
  Nat.clog 2 (highBandEtaSpectralGridTarget N)

noncomputable def highBandEtaSpectralGridSize (N : ℕ) : ℕ :=
  2 ^ (highBandEtaSpectralGridExponent N + 1)

/-- Dyadic interpolation precision for the outer frequency floor grid. -/
def highBandEtaSpectralFrequencyBits (N : ℕ) : ℕ :=
  4 * highBandEtaSpectralLogBits N

/-- Machin-pi precision used by both the primitive characters and the
outer kernel phases. -/
def highBandEtaSpectralPiBits (N : ℕ) : ℕ :=
  30 * highBandEtaSpectralLogBits N

/-- Range-reduction depth for the largest outer dyadic phase. -/
def highBandEtaSpectralRangeBits (N : ℕ) : ℕ :=
  8 * highBandEtaSpectralLogBits N + 12

/-- Fixed-point output precision shared by the sample, DFT, reciprocal,
primitive, and kernel-node tables. -/
def highBandEtaSpectralOutputBits (N : ℕ) : ℕ :=
  highBandEtaSpectralPiBits N +
    highBandEtaSpectralRangeBits N + 2

/-- Dyadic bump argument precision for the one-time mass grid and the DFT
sample grid. -/
def highBandEtaSpectralArgumentBits (N : ℕ) : ℕ :=
  6 * highBandEtaSpectralLogBits N

/-- The active high-band frequency envelope already used by the pair
budget is 9(log N)^2. -/
noncomputable def highBandEtaSpectralFrequencyEnvelope (N : ℕ) : ℝ :=
  9 * (Real.log (N : ℝ)) ^ 2

/-- Largest nonnegative dyadic phase numerator needed for frequencies in
the active envelope, with one-cell padding for the floor operation. -/
noncomputable def highBandEtaSpectralPhaseModeCutoff (N : ℕ) : ℕ :=
  2 * (Nat.ceil
    (highBandEtaSpectralFrequencyEnvelope N *
      (2 : ℝ) ^ highBandEtaSpectralFrequencyBits N) + 1)

/-- The primitive cutoff includes both its fixed threshold and the
N^100 logarithmic tail cutoff. -/
theorem highBandEtaSpectralFixedPointCutoffThreshold_le
    (N : ℕ) :
    highBandEtaSpectralFixedPointCutoffThreshold ≤
      highBandEtaSpectralPrimitiveCutoff N := by
  exact Nat.le_max_left _ _

theorem highBandEtaSpectralPrimitiveLogCeil_le
    (N : ℕ) :
    Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) ≤
      highBandEtaSpectralPrimitiveCutoff N := by
  exact Nat.le_max_right _ _

/-- The power-of-two DFT grid always covers the combined target. -/
theorem highBandEtaSpectralGridTarget_le_size
    (N : ℕ) :
    highBandEtaSpectralGridTarget N ≤
      highBandEtaSpectralGridSize N := by
  let T := highBandEtaSpectralGridTarget N
  let r := highBandEtaSpectralGridExponent N
  have hT : T ≤ 2 ^ r := by
    dsimp [T, r, highBandEtaSpectralGridExponent]
    exact Nat.le_pow_clog Nat.one_lt_two _
  calc
    T ≤ 2 ^ r := hT
    _ ≤ 2 ^ (r + 1) := by
      rw [pow_succ]
      omega

/-- The grid leaves at least the prescribed noncentral-alias gap after the
largest retained mode. -/
theorem highBandEtaSpectralAliasCutoff_le_grid_gap
    (N : ℕ) :
    highBandEtaSpectralAliasCutoff ≤
      highBandEtaSpectralGridSize N -
        (highBandEtaSpectralPrimitiveCutoff N + 1) := by
  have htarget := highBandEtaSpectralGridTarget_le_size N
  have hmax :
      highBandEtaSpectralAliasCutoff ≤
        max highBandEtaSpectralAliasCutoff
          (highBandEtaSpectralAliasGap N) :=
    Nat.le_max_left _ _
  unfold highBandEtaSpectralGridTarget at htarget
  omega

/-- The grid leaves a logarithmic-squared gap after the retained modes,
which controls both the DFT aliases and the bump-mass aliases. -/
theorem highBandEtaSpectralLogGap_le_grid_gap
    (N : ℕ) :
    highBandEtaSpectralAliasGap N ≤
      highBandEtaSpectralGridSize N -
        (highBandEtaSpectralPrimitiveCutoff N + 1) := by
  have htarget := highBandEtaSpectralGridTarget_le_size N
  have hmax :
      highBandEtaSpectralAliasGap N ≤
        max highBandEtaSpectralAliasCutoff
          (highBandEtaSpectralAliasGap N) :=
    Nat.le_max_right _ _
  unfold highBandEtaSpectralGridTarget at htarget
  omega

/-- The grid size itself dominates the prescribed alias gap. -/
theorem highBandEtaSpectralAliasGap_le_gridSize
    (N : ℕ) :
    highBandEtaSpectralAliasGap N ≤
      highBandEtaSpectralGridSize N := by
  have hgap := highBandEtaSpectralLogGap_le_grid_gap N
  omega

/-- The next-power-of-two choice is within a factor four of its target. -/
theorem highBandEtaSpectralGridSize_lt_four_target
    (N : ℕ)
    (hTarget : 1 < highBandEtaSpectralGridTarget N) :
    highBandEtaSpectralGridSize N <
      4 * highBandEtaSpectralGridTarget N := by
  let T := highBandEtaSpectralGridTarget N
  let r := highBandEtaSpectralGridExponent N
  have hr : r = Nat.clog 2 T := by rfl
  have hpred :
      2 ^ (r - 1) < T := by
    dsimp [r, T, highBandEtaSpectralGridExponent]
    exact Nat.pow_pred_clog_lt_self 2 hTarget
  have htwo : 2 ^ r = 2 * 2 ^ (r - 1) := by
    have hpredPos : 1 ≤ r := by
      have := Nat.clog_pos Nat.one_lt_two hTarget
      omega
    have hrr : r = (r - 1) + 1 := by omega
    calc 2 ^ r = 2 ^ ((r - 1) + 1) := by rw [← hrr]
      _ = 2 * 2 ^ (r - 1) := by rw [pow_succ]; ring
  have htwo' : 2 ^ r < 2 * T := by
    rw [htwo]
    exact Nat.mul_lt_mul_of_pos_left hpred (by omega)
  dsimp [highBandEtaSpectralGridSize, r] at *
  rw [pow_succ]
  omega

/-- The common output precision has the intended simple affine form. -/
theorem highBandEtaSpectralOutputBits_eq
    (N : ℕ) :
    highBandEtaSpectralOutputBits N =
      38 * highBandEtaSpectralLogBits N + 14 := by
  simp [highBandEtaSpectralOutputBits, highBandEtaSpectralPiBits,
    highBandEtaSpectralRangeBits]
  omega

/-- The main fixed-point argument budget has a strict linear margin:
2 pArg ≤ q. -/
theorem highBandEtaSpectralArgumentBudget_le
    (N : ℕ) :
    2 * highBandEtaSpectralArgumentBits N ≤
      highBandEtaSpectralOutputBits N := by
  rw [highBandEtaSpectralOutputBits_eq]
  simp [highBandEtaSpectralArgumentBits]
  omega

/-- The pi and range precisions satisfy the minimum precision needed by
the certified complex exponential evaluator. -/
theorem highBandEtaSpectralPiRange_minimum
    (N : ℕ) :
    5 ≤
      highBandEtaSpectralPiBits N +
        highBandEtaSpectralRangeBits N := by
  simp [highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits]
  omega

/-- The argument precision dominates the natural logarithmic grid
exponent, leaving room for exact dyadic rescaling. -/
theorem highBandEtaSpectralLogBits_le_argumentBits
    (N : ℕ) :
    highBandEtaSpectralLogBits N ≤
      highBandEtaSpectralArgumentBits N := by
  simp [highBandEtaSpectralArgumentBits]
  omega

/-- The pi/range schedule also leaves room above the 2^r DFT argument
denominator for every N once the primitive/alias target is below N^6. -/
theorem highBandEtaSpectralGridExponent_le_sixLogBits
    (N : ℕ)
    (hTarget : highBandEtaSpectralGridTarget N ≤
      N ^ 6) :
    highBandEtaSpectralGridExponent N ≤
      6 * highBandEtaSpectralLogBits N := by
  apply Nat.clog_le_of_le_pow
  have hN : N ≤ 2 ^ highBandEtaSpectralLogBits N := by
    exact Nat.le_pow_clog Nat.one_lt_two N
  calc
    highBandEtaSpectralGridTarget N
        ≤ N ^ 6 := hTarget
    _ ≤ (2 ^ highBandEtaSpectralLogBits N) ^ 6 :=
      Nat.pow_le_pow_left hN 6
    _ = 2 ^ (6 * highBandEtaSpectralLogBits N) := by
      rw [pow_mul']

/-- Under the eventual N^6 target bound, the DFT exponent is no larger
than the argument precision. -/
theorem highBandEtaSpectralGridExponent_le_argumentBits
    (N : ℕ)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6) :
    highBandEtaSpectralGridExponent N ≤
      highBandEtaSpectralArgumentBits N := by
  rw [highBandEtaSpectralArgumentBits]
  exact highBandEtaSpectralGridExponent_le_sixLogBits N hTarget

/-- The phase table range cut-off is exactly the natural number required
by the rational-node phase theorem. -/
theorem highBandEtaSpectralPhaseModeCutoff_spec
    (N : ℕ) :
    2 * (Nat.ceil
      (highBandEtaSpectralFrequencyEnvelope N *
        (2 : ℝ) ^ highBandEtaSpectralFrequencyBits N) + 1) =
      highBandEtaSpectralPhaseModeCutoff N := by
  rfl

end ThreeTen
end DirichletDivisor
