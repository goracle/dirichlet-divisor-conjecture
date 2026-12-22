module

public import Mathlib.Data.Nat.Log
public import Mathlib.Analysis.SumIntegralComparisons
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
  max
    (Classical.choose
      highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal_total_error)
    (Classical.choose highBandEtaSpectralKernelTrapezoidSigned_total_error)

theorem highBandEtaSpectralFixedPointCutoffThreshold_ge_primitive :
    Classical.choose
        highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal_total_error ≤
      highBandEtaSpectralFixedPointCutoffThreshold :=
  le_max_left _ _

theorem highBandEtaSpectralFixedPointCutoffThreshold_ge_kernel :
    Classical.choose highBandEtaSpectralKernelTrapezoidSigned_total_error ≤
      highBandEtaSpectralFixedPointCutoffThreshold :=
  le_max_right _ _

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
  36 * highBandEtaSpectralLogBits N

/-- Range-reduction depth for the largest outer dyadic phase. -/
def highBandEtaSpectralRangeBits (N : ℕ) : ℕ :=
  16 * highBandEtaSpectralLogBits N + 12

/-- Fixed-point output precision shared by the sample, DFT, reciprocal,
primitive, and kernel-node tables. -/
def highBandEtaSpectralOutputBits (N : ℕ) : ℕ :=
  highBandEtaSpectralPiBits N +
    highBandEtaSpectralRangeBits N + 2

/-- Dyadic bump argument precision for the one-time mass grid and the DFT
sample grid. -/
def highBandEtaSpectralArgumentBits (N : ℕ) : ℕ :=
  10 * highBandEtaSpectralLogBits N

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
    have hpredPos : 1 ≤ r :=
      Nat.clog_pos Nat.one_lt_two hTarget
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
      52 * highBandEtaSpectralLogBits N + 14 := by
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
  have h := highBandEtaSpectralGridExponent_le_sixLogBits N hTarget
  dsimp [highBandEtaSpectralArgumentBits]
  omega

/-- The phase table range cut-off is exactly the natural number required
by the rational-node phase theorem. -/
theorem highBandEtaSpectralPhaseModeCutoff_spec
    (N : ℕ) :
    2 * (Nat.ceil
      (highBandEtaSpectralFrequencyEnvelope N *
        (2 : ℝ) ^ highBandEtaSpectralFrequencyBits N) + 1) =
      highBandEtaSpectralPhaseModeCutoff N := by
  rfl



/-- The fixed linear factor needed to dominate the argument roundoff
budget by a power of two. -/
private theorem highBandEtaSpectral_linear_roundoff_bound
    (n : ℕ) (hn : 1 ≤ n) :
    1280 * (36 * n + 1) ≤ 2 ^ (30 * n) := by
  induction n, hn using Nat.le_induction with
  | base =>
      norm_num
  | succ n hn ih =>
      have hstep :
          1280 * (36 * (n + 1) + 1) ≤
            2 ^ 30 * (1280 * (36 * n + 1)) := by
        omega
      calc
        1280 * (36 * (n + 1) + 1)
            ≤ 2 ^ 30 * (1280 * (36 * n + 1)) := hstep
        _ ≤ 2 ^ 30 * 2 ^ (30 * n) :=
          Nat.mul_le_mul_left (2 ^ 30) ih
        _ = 2 ^ (30 * (n + 1)) := by ring

/-- Once the combined grid target is at most N^6, the chosen logarithmic
precision schedule discharges the retained-mode range and small-angle
conditions of the fixed-point primitive evaluator. -/
theorem highBandEtaSpectralRetainedModePrecisionContract
    (N : ℕ) (hN : 2 ≤ N)
    (hTarget :
      highBandEtaSpectralGridTarget N ≤ N ^ 6) :
    let lgN := highBandEtaSpectralLogBits N
    let r := highBandEtaSpectralGridExponent N
    let L := highBandEtaSpectralPrimitiveCutoff N
    let pArg := highBandEtaSpectralArgumentBits N
    let p0 := highBandEtaSpectralPiBits N
    let k := highBandEtaSpectralRangeBits N
    let q := p0 + k + 2
    1 ≤ r ∧
    r ≤ pArg ∧
    r ≤ q ∧
    2 * pArg ≤ q ∧
    r ≤ p0 + k ∧
    5 ≤ p0 + k ∧
    8 ≤ q ∧
    2 ^ (r + 1) ≤ 2 ^ q ∧
    16 * (L : ℝ) ≤ 2 ^ (k + 1) ∧
    20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
      1 / (2 * 2 ^ p0) ≤ 1 ∧
    highBandEtaSpectralAliasCutoff ≤
      2 ^ (r + 1) - (L + 1) ∧
    L + 1 ≤ 2 ^ (r + 1) ∧
    8 ≤ Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) := by
  dsimp only [highBandEtaSpectralLogBits,
    highBandEtaSpectralGridExponent,
    highBandEtaSpectralPrimitiveCutoff,
    highBandEtaSpectralArgumentBits,
    highBandEtaSpectralPiBits,
    highBandEtaSpectralRangeBits]
  let lgN : ℕ := Nat.clog 2 N
  let r : ℕ := Nat.clog 2 (highBandEtaSpectralGridTarget N)
  let L : ℕ := highBandEtaSpectralPrimitiveCutoff N
  let pArg : ℕ := 10 * lgN
  let p0 : ℕ := 36 * lgN
  let k : ℕ := 16 * lgN + 12
  let q : ℕ := p0 + k + 2
  have hlgN : 1 ≤ lgN := by
    dsimp [lgN]
    exact Nat.clog_pos Nat.one_lt_two (by omega)
  have hNpow : N ≤ 2 ^ lgN := by
    dsimp [lgN]
    exact Nat.le_pow_clog Nat.one_lt_two N
  have hLtarget :
      L ≤ highBandEtaSpectralGridTarget N := by
    show highBandEtaSpectralPrimitiveCutoff N ≤ _
    unfold highBandEtaSpectralGridTarget
    omega
  have hLnat : L ≤ N ^ 6 := hLtarget.trans hTarget
  have hN6 : N ^ 6 ≤ 2 ^ (6 * lgN) := by
    calc
      N ^ 6 ≤ (2 ^ lgN) ^ 6 :=
        Nat.pow_le_pow_left hNpow 6
      _ = 2 ^ (6 * lgN) := by
        rw [pow_mul']
  have hLpowNat : L ≤ 2 ^ (6 * lgN) := hLnat.trans hN6
  have hLpow :
      (L : ℝ) ≤ (2 : ℝ) ^ (6 * lgN) := by
    exact_mod_cast hLpowNat
  have hrle : r ≤ 6 * lgN := by
    dsimp [r, lgN]
    exact highBandEtaSpectralGridExponent_le_sixLogBits
      N hTarget
  have hMtarget :=
    highBandEtaSpectralGridTarget_le_size N
  have hMgap :=
    highBandEtaSpectralAliasGap_le_gridSize N
  have hgap0 :
      2 ^ 20 ≤ highBandEtaSpectralAliasGap N := by
    dsimp [highBandEtaSpectralAliasGap]
    omega
  have hM20 : 2 ^ 20 ≤ 2 ^ (r + 1) := by
    have hgap :
        highBandEtaSpectralAliasGap N ≤
          highBandEtaSpectralGridSize N := hMgap
    simpa [r, highBandEtaSpectralGridSize,
      highBandEtaSpectralGridExponent] using hgap0.trans hgap
  have hrpos : 1 ≤ r := by
    by_contra hnot
    have hrzero : r = 0 := by omega
    rw [hrzero] at hM20
    norm_num at hM20
  have hpArg : r ≤ pArg := by
    dsimp [pArg]
    omega
  have hqval : q = 52 * lgN + 14 := by
    dsimp [q, p0, k]
    omega
  have hrq : r ≤ q := by
    rw [hqval]
    omega
  have hqp : 2 * pArg ≤ q := by
    rw [hqval]
    dsimp [pArg]
    omega
  have hrp0k : r ≤ p0 + k := by
    rw [show p0 + k = 52 * lgN + 12 by
      dsimp [p0, k]
      omega]
    omega
  have hp0k : 5 ≤ p0 + k := by
    dsimp [p0, k]
    omega
  have hq8 : 8 ≤ q := by
    rw [hqval]
    omega
  have hsize : 2 ^ (r + 1) ≤ 2 ^ q := by
    apply Nat.pow_le_pow_right (by omega : 0 < 2)
    rw [hqval]
    omega
  have hRangeL : 16 * (L : ℝ) ≤ (2 : ℝ) ^ (k + 1) := by
    have hexpNat : 6 * lgN + 4 ≤ k + 1 := by
      dsimp [k]
      omega
    have hpowNat :
        2 ^ (6 * lgN + 4) ≤ 2 ^ (k + 1) :=
      Nat.pow_le_pow_right (by omega : 0 < 2) hexpNat
    calc
      16 * (L : ℝ)
          ≤ 16 * (2 : ℝ) ^ (6 * lgN) :=
            mul_le_mul_of_nonneg_left hLpow (by norm_num)
      _ = (2 : ℝ) ^ (6 * lgN + 4) := by
            rw [show (6 * lgN + 4 : ℕ) = 4 + 6 * lgN by omega,
              pow_add]
            ring
      _ ≤ (2 : ℝ) ^ (k + 1) := by
            exact_mod_cast hpowNat
  have hangleBaseNat :
      1280 * (36 * lgN + 1) ≤ 2 ^ (30 * lgN) :=
    highBandEtaSpectral_linear_roundoff_bound lgN hlgN
  have hangleBase :
      1280 * (36 * (lgN : ℝ) + 1) ≤
        (2 : ℝ) ^ (30 * lgN) := by
    exact_mod_cast hangleBaseNat
  have hAngleFirst :
      20 * (L : ℝ) * (36 * (lgN : ℝ) + 1) /
          (2 : ℝ) ^ (36 * lgN) ≤ 1 / 2 := by
    have hmul :
        20 * (L : ℝ) * (36 * (lgN : ℝ) + 1) ≤
          20 * (2 : ℝ) ^ (6 * lgN) * (36 * (lgN : ℝ) + 1) :=
      mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left hLpow (by norm_num))
        (by positivity)
    have hexp :
        (2 : ℝ) ^ (36 * lgN) =
          (2 : ℝ) ^ (6 * lgN) * (2 : ℝ) ^ (30 * lgN) := by
      rw [← pow_add]
      congr 1
      omega
    have hdiv :
        20 * (2 : ℝ) ^ (6 * lgN) *
            (36 * (lgN : ℝ) + 1) /
          (2 : ℝ) ^ (36 * lgN) ≤ 1 / 2 := by
      rw [hexp]
      apply (div_le_iff₀ (by positivity : (0 : ℝ) <
        (2 : ℝ) ^ (6 * lgN) * (2 : ℝ) ^ (30 * lgN))).2
      have hA6 : (0 : ℝ) < (2 : ℝ) ^ (6 * lgN) := by positivity
      have hm := mul_le_mul_of_nonneg_left hangleBase hA6.le
      have hl : (0 : ℝ) ≤ (2 : ℝ) ^ (6 * lgN) * (lgN : ℝ) :=
        mul_nonneg hA6.le (Nat.cast_nonneg lgN)
      linarith [hl, hA6]
    exact (div_le_div_of_nonneg_right hmul (by positivity)).trans hdiv
  have hAngleSecond :
      1 / (2 * (2 : ℝ) ^ (36 * lgN)) ≤ 1 / 2 := by
    have hpow : 1 ≤ (2 : ℝ) ^ (36 * lgN) :=
      one_le_pow₀ (by norm_num)
    apply (div_le_iff₀ (by positivity : (0 : ℝ) <
      2 * (2 : ℝ) ^ (36 * lgN))).2
    linarith
  have hAngleSmall :
      20 * (L : ℝ) * ((p0 : ℝ) + 1) / (2 : ℝ) ^ p0 +
        1 / (2 * (2 : ℝ) ^ p0) ≤ 1 := by
    have h := (add_le_add hAngleFirst hAngleSecond).trans_eq
      (by norm_num : (1 / 2 : ℝ) + 1 / 2 = 1)
    simpa [p0] using h
  have hgrid :
      L + 1 ≤ 2 ^ (r + 1) := by
    have hLlo :
        L + 1 ≤ highBandEtaSpectralGridTarget N := by
      show highBandEtaSpectralPrimitiveCutoff N + 1 ≤ _
      unfold highBandEtaSpectralGridTarget
      omega
    have hsize' :
        highBandEtaSpectralGridTarget N ≤ 2 ^ (r + 1) := by
      simpa [r, highBandEtaSpectralGridSize,
        highBandEtaSpectralGridExponent] using hMtarget
    exact hLlo.trans hsize'
  have hcut :
      highBandEtaSpectralAliasCutoff ≤
        2 ^ (r + 1) - (L + 1) := by
    have h := highBandEtaSpectralAliasCutoff_le_grid_gap N
    simpa [r, L, highBandEtaSpectralGridSize,
      highBandEtaSpectralGridExponent,
      highBandEtaSpectralPrimitiveCutoff] using h
  have hA :
      8 ≤ Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) := by
    have hMreal :
        (2 : ℝ) ^ 20 ≤ (2 ^ (r + 1) : ℕ) := by
      exact_mod_cast hM20
    have hrootarg :
        (8 : ℝ) ^ 2 ≤
          2 * ((2 ^ (r + 1) : ℕ) : ℝ) := by
      have h1 : (8 : ℝ) ^ 2 ≤ 2 * (2 : ℝ) ^ 20 := by norm_num
      linarith
    calc (8 : ℝ) = Real.sqrt ((8 : ℝ) ^ 2) :=
          (Real.sqrt_sq (by norm_num)).symm
      _ ≤ Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) :=
          Real.sqrt_le_sqrt hrootarg
  exact ⟨hrpos,
    by simpa [r, pArg, lgN] using hpArg,
    by simpa [r, q, lgN] using hrq,
    by simpa [pArg, q, lgN] using hqp,
    by simpa [r, p0, k, lgN] using hrp0k,
    by simpa [p0, k, lgN] using hp0k,
    by simpa [q, p0, k, lgN] using hq8,
    by simpa [r, q, lgN] using hsize,
    by simpa [L, k, lgN,
      highBandEtaSpectralPrimitiveCutoff] using hRangeL,
    by simpa [L, p0, lgN,
      highBandEtaSpectralPrimitiveCutoff] using hAngleSmall,
    by simpa [L, r, lgN,
      highBandEtaSpectralPrimitiveCutoff] using hcut,
    by simpa [L, r, lgN,
      highBandEtaSpectralPrimitiveCutoff] using hgrid,
    by simpa [r] using hA⟩



/-- The fixed-point primitive tail and alias margins are only a constant
multiple of log² N, so the combined target is eventually below N^6. -/
theorem highBandEtaSpectralGridTarget_eventually_le_sixth_power :
    ∃ N₀ : ℕ, 2 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        highBandEtaSpectralGridTarget N ≤ N ^ 6 := by
  let L₀ := highBandEtaSpectralFixedPointCutoffThreshold
  let A₀ := highBandEtaSpectralAliasCutoff
  let C₀ := L₀ + A₀ + 2 ^ 20 + 10
  let N₀ := max C₀ 100
  refine ⟨N₀, ?_, ?_⟩
  · dsimp [N₀]
    omega
  intro N hN
  have hN100 : 100 ≤ N := by
    dsimp [N₀] at hN
    exact le_trans (Nat.le_max_right _ _) hN
  have hC₀ : C₀ ≤ N := by
    dsimp [N₀] at hN
    exact le_trans (Nat.le_max_left _ _) hN
  have hNpos : 0 < (N : ℝ) := by positivity
  have hNge1 : 1 ≤ (N : ℝ) := by exact_mod_cast (by omega : 1 ≤ N)
  have hlogNonneg : 0 ≤ Real.log (N : ℝ) :=
    Real.log_nonneg hNge1
  have hlogLe : Real.log (N : ℝ) ≤ (N : ℝ) := by
    calc
      Real.log (N : ℝ) ≤ (N : ℝ) - 1 :=
        Real.log_le_sub_one_of_pos hNpos
      _ ≤ (N : ℝ) := by linarith
  let A : ℝ := 9 * (Real.log ((N : ℝ) ^ 100)) ^ 2
  have hlogPow :
      Real.log ((N : ℝ) ^ 100) =
        100 * Real.log (N : ℝ) := by
    rw [Real.log_pow]
    norm_num
  have hAupper : A ≤ 90000 * (N : ℝ) ^ 2 := by
    dsimp [A]
    rw [hlogPow]
    have hprod :
        0 ≤ ((N : ℝ) - Real.log (N : ℝ)) *
          ((N : ℝ) + Real.log (N : ℝ)) :=
      mul_nonneg (sub_nonneg.mpr hlogLe)
        (by positivity)
    nlinarith
  have hceilLt :
      (Nat.ceil A : ℝ) < A + 1 :=
    Nat.ceil_lt_add_one (show 0 ≤ A by dsimp [A]; positivity)
  have hceilReal :
      (Nat.ceil A : ℝ) ≤ 90000 * (N : ℝ) ^ 2 + 1 := by
    linarith
  have hceilNat :
      Nat.ceil A ≤ 90000 * N ^ 2 + 1 := by
    exact_mod_cast hceilReal
  have hLbound :
      highBandEtaSpectralPrimitiveCutoff N ≤
        L₀ + 90000 * N ^ 2 + 1 := by
    dsimp [highBandEtaSpectralPrimitiveCutoff, L₀, A]
    calc
      max highBandEtaSpectralFixedPointCutoffThreshold
          (Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2))
        ≤ highBandEtaSpectralFixedPointCutoffThreshold +
            Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) := by omega
      _ ≤ highBandEtaSpectralFixedPointCutoffThreshold +
            (90000 * N ^ 2 + 1) :=
        Nat.add_le_add_left hceilNat _
  have hGapBound :
      highBandEtaSpectralAliasGap N ≤
        2 ^ 20 + 90000 * N ^ 2 + 1 := by
    dsimp [highBandEtaSpectralAliasGap, A]
    exact Nat.add_le_add_left hceilNat _
  have hMaxBound :
      max A₀ (highBandEtaSpectralAliasGap N) ≤
        A₀ + highBandEtaSpectralAliasGap N := by
    omega
  have hTargetBound :
      highBandEtaSpectralGridTarget N ≤
        C₀ + 180000 * N ^ 2 := by
    dsimp [highBandEtaSpectralGridTarget, C₀, L₀, A₀]
    calc
      highBandEtaSpectralPrimitiveCutoff N + 1 +
          max highBandEtaSpectralAliasCutoff
            (highBandEtaSpectralAliasGap N)
        ≤ (highBandEtaSpectralFixedPointCutoffThreshold +
              90000 * N ^ 2 + 1) + 1 +
            (highBandEtaSpectralAliasCutoff +
              highBandEtaSpectralAliasGap N) := by
                exact Nat.add_le_add
                  (Nat.add_le_add_right hLbound 1) hMaxBound
      _ ≤ (highBandEtaSpectralFixedPointCutoffThreshold +
              highBandEtaSpectralAliasCutoff + 2 ^ 20 + 10) +
            180000 * N ^ 2 := by
              rw [show 180000 * N ^ 2 =
                90000 * N ^ 2 + 90000 * N ^ 2 by omega]
              omega
  have hpow4Nat : 360000 ≤ N ^ 4 := by
    have h1004 : 360000 ≤ 100 ^ 4 := by norm_num
    exact h1004.trans (Nat.pow_le_pow_left hN100 4)
  have hpow4 : (360000 : ℝ) ≤ (N : ℝ) ^ 4 := by
    exact_mod_cast hpow4Nat
  have hC₀Real : (C₀ : ℝ) ≤ (N : ℝ) := by
    exact_mod_cast hC₀
  have hNleN2 : (N : ℝ) ≤ (N : ℝ) ^ 2 := by
    nlinarith [show 1 ≤ (N : ℝ) from hNge1]
  have htwoPow :
      2 * (N : ℝ) ^ 2 ≤ (N : ℝ) ^ 6 := by
    calc
      2 * (N : ℝ) ^ 2 ≤
          (N : ℝ) ^ 4 * (N : ℝ) ^ 2 :=
        mul_le_mul_of_nonneg_right
          (by nlinarith [hpow4]) (sq_nonneg (N : ℝ))
      _ = (N : ℝ) ^ 6 := by ring
  have hC₀Half :
      (C₀ : ℝ) ≤ (N : ℝ) ^ 6 / 2 := by
    calc
      (C₀ : ℝ) ≤ (N : ℝ) := hC₀Real
      _ ≤ (N : ℝ) ^ 2 := hNleN2
      _ ≤ (N : ℝ) ^ 6 / 2 := by nlinarith [htwoPow]
  have hTailHalf :
      180000 * (N : ℝ) ^ 2 ≤ (N : ℝ) ^ 6 / 2 := by
    have hmul :=
      mul_le_mul_of_nonneg_right hpow4 (sq_nonneg (N : ℝ))
    nlinarith
  have htotal :
      (C₀ : ℝ) + 180000 * (N : ℝ) ^ 2 ≤
        (N : ℝ) ^ 6 :=
    (add_le_add hC₀Half hTailHalf).trans_eq (by ring)
  have htotalNat :
      C₀ + 180000 * N ^ 2 ≤ N ^ 6 := by
    exact_mod_cast htotal
  exact hTargetBound.trans htotalNat



/-- The linear factor in the fixed-point Taylor/DFT arithmetic budget is
dominated by the spare logarithmic bits in q-pArg. -/
private theorem highBandEtaSpectral_budget_linear
    (n : ℕ) (hn : 1 ≤ n) :
    104 * n + 37 ≤ 2 ^ (2 * n + 14) := by
  induction n, hn using Nat.le_induction with
  | base =>
      norm_num
  | succ n hn ih =>
      have hstep :
          104 * (n + 1) + 37 ≤
            2 ^ 2 * (104 * n + 37) := by
        omega
      calc
        104 * (n + 1) + 37
            ≤ 2 ^ 2 * (104 * n + 37) := hstep
        _ ≤ 2 ^ 2 * 2 ^ (2 * n + 14) :=
          Nat.mul_le_mul_left (2 ^ 2) ih
        _ = 2 ^ (2 * (n + 1) + 14) := by ring

/-- The widened argument precision and shared output precision
satisfy the exact fixed-point arithmetic budget used by the bump and DFT
evaluators. -/
theorem highBandEtaSpectralArgumentArithmeticBudget
    (N : ℕ) (hN : 2 ≤ N) :
    (4 : ℝ) ^ (2 * highBandEtaSpectralArgumentBits N) *
        (2 * (((highBandEtaSpectralOutputBits N : ℕ) : ℝ) + 4) + 1) ≤
      (2 : ℝ) ^ highBandEtaSpectralOutputBits N /
        (2 : ℝ) ^ highBandEtaSpectralArgumentBits N := by
  let lgN : ℕ := highBandEtaSpectralLogBits N
  have hlgN : 1 ≤ lgN := by
    dsimp [lgN, highBandEtaSpectralLogBits]
    exact Nat.clog_pos Nat.one_lt_two (by omega)
  have hlinearNat :
      104 * lgN + 37 ≤ 2 ^ (2 * lgN + 14) :=
    highBandEtaSpectral_budget_linear lgN hlgN
  have hlinear :
      104 * (lgN : ℝ) + 37 ≤
        (2 : ℝ) ^ (2 * lgN + 14) := by
    exact_mod_cast hlinearNat
  have hq : highBandEtaSpectralOutputBits N = 52 * lgN + 14 := by
    show highBandEtaSpectralOutputBits N = 52 * lgN + 14
    rw [highBandEtaSpectralOutputBits_eq]
  have hp : highBandEtaSpectralArgumentBits N = 10 * lgN := by
    rfl
  have hfour :
      (4 : ℝ) ^ (2 * (10 * lgN)) = (2 : ℝ) ^ (40 * lgN) := by
    rw [show (4 : ℝ) = (2 : ℝ) ^ 2 by norm_num, ← pow_mul]
    congr 1
    omega
  have hfactor :
      2 * (((52 * lgN + 14 : ℕ) : ℝ) + 4) + 1 =
        104 * (lgN : ℝ) + 37 := by
    push_cast
    ring
  have hquot :
      (2 : ℝ) ^ (52 * lgN + 14) /
          (2 : ℝ) ^ (10 * lgN) =
        (2 : ℝ) ^ (42 * lgN + 14) := by
    have hpow :
        (2 : ℝ) ^ (52 * lgN + 14) =
          (2 : ℝ) ^ (10 * lgN) * (2 : ℝ) ^ (42 * lgN + 14) := by
      rw [← pow_add]
      congr 1
      omega
    rw [hpow, mul_div_cancel_left₀ _ (by positivity)]
  rw [hp, hq, hfour, hfactor, hquot]
  calc
    (2 : ℝ) ^ (40 * lgN) *
        (104 * (lgN : ℝ) + 37)
      ≤ (2 : ℝ) ^ (40 * lgN) *
          (2 : ℝ) ^ (2 * lgN + 14) :=
        mul_le_mul_of_nonneg_left hlinear (by positivity)
    _ = (2 : ℝ) ^ (42 * lgN + 14) := by
      rw [← pow_add]
      congr 1
      omega



/-- The spare four logarithmic bits dominate the linear coefficient in
the fixed-point Taylor/DFT arithmetic budget. -/
theorem highBandEtaSpectralBumpMass_le_two :
    DirichletDivisor.bumpMass ≤ 2 := by
  unfold DirichletDivisor.bumpMass
  have h : ∫ x in (-1 : ℝ)..1, DirichletDivisor.bump x ≤
      ∫ x in (-1 : ℝ)..1, (1 : ℝ) :=
    intervalIntegral.integral_mono_on (by norm_num)
      (DirichletDivisor.bump_continuous.intervalIntegrable _ _)
      (continuous_const.intervalIntegrable _ _)
      (fun x _ =>
        (DirichletDivisor.ThreeTen.highBandFixedPoint_bump_nonneg_le_one
          x).2)
  have h2 : ∫ x in (-1 : ℝ)..1, (1 : ℝ) = 2 := by norm_num
  linarith

/-- The reciprocal-square majorant appearing in the eta alias bound has
total mass at most two. The integral test applies to
f(x)=(x+1)^(-2), whose integral on (0,∞) is exactly one. -/
theorem highBandEtaSpectralReciprocalSquareSeries_le_two :
    (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ≤ 2 := by
  let f : ℝ → ℝ := fun x => ((x + 1) ^ 2)⁻¹
  let g : ℝ → ℝ := fun x => -((x + 1)⁻¹)
  have hanti : AntitoneOn f (Set.Ici (0 : ℝ)) := by
    intro x hx y hy hxy
    have hx0 : (0 : ℝ) ≤ x := hx
    have hy0 : (0 : ℝ) ≤ y := hy
    dsimp [f]
    apply inv_anti₀ (by positivity)
    nlinarith
  have hderiv : ∀ x ∈ Set.Ici (0 : ℝ), HasDerivAt g (f x) x := by
    intro x hx
    have hx0 : (0 : ℝ) ≤ x := hx
    have hlin : HasDerivAt (fun y : ℝ => y + 1) 1 x := by
      simpa using (hasDerivAt_id x).add_const 1
    have hne : x + 1 ≠ 0 := by positivity
    have hinv := hlin.inv hne
    refine hinv.neg.congr_deriv ?_
    dsimp only [f]
    field_simp
  have hnonneg : ∀ x ∈ Set.Ioi (0 : ℝ), 0 ≤ f x := by
    intro x hx
    dsimp [f]
    positivity
  have hlim : Filter.Tendsto g Filter.atTop (nhds 0) := by
    have hden : Filter.Tendsto (fun x : ℝ => x + 1) Filter.atTop Filter.atTop :=
      Filter.tendsto_atTop_add_const_right _ 1 Filter.tendsto_id
    have hinv :
        Filter.Tendsto (fun x : ℝ => (x + 1)⁻¹) Filter.atTop (nhds 0) :=
      tendsto_inv_atTop_zero.comp hden
    simpa [g] using hinv.neg
  have hfi : MeasureTheory.IntegrableOn f (Set.Ioi (0 : ℝ)) :=
    MeasureTheory.integrableOn_Ioi_deriv_of_nonneg'
      (a := 0) (g := g) (g' := f) hderiv hnonneg hlim
  have hI : (∫ x in Set.Ioi (0 : ℝ), f x) = 1 := by
    have h :=
      MeasureTheory.integral_Ioi_of_hasDerivAt_of_nonneg'
        (a := 0) (g := g) (g' := f) hderiv hnonneg hlim
    simpa [g] using h
  have hsum := hanti.tsum_le_integral hfi hnonneg
  change (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ≤ 2
  have hsum' :
      (∑' n : ℕ, f n) ≤ f 0 + ∫ x in Set.Ioi (0 : ℝ), f x := hsum
  have h1 : (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ≤ 1 + 1 := by
    simpa [f, hI] using hsum'
  linarith



/-- The reserved 2^20 grid floor makes the Fourier alias tail smaller
than 1/16, using only the elementary mass bounds I₀≤2 and
sum (n+1)^(-2)≤2. -/
theorem highBandEtaSpectralAliasError_le_one_sixteenth
    (N : ℕ) :
    2 * DirichletDivisor.bumpMass *
        ((2 : ℝ) ^ 16 *
          Real.exp
            (-Real.sqrt
              (2 * ((highBandEtaSpectralGridSize N : ℕ) : ℝ)) / 2) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) ≤
      1 / 16 := by
  let r := highBandEtaSpectralGridExponent N
  have hgap0 : 2 ^ 20 ≤ highBandEtaSpectralAliasGap N := by
    dsimp [highBandEtaSpectralAliasGap]
    omega
  have hgap := highBandEtaSpectralAliasGap_le_gridSize N
  have hMnat : 2 ^ 20 ≤ 2 ^ (r + 1) := by
    simpa [r, highBandEtaSpectralGridSize,
      highBandEtaSpectralGridExponent] using hgap0.trans hgap
  have hMreal :
      (2 : ℝ) ^ 20 ≤
        ((2 ^ (r + 1) : ℕ) : ℝ) := by
    exact_mod_cast hMnat
  have hrootArg :
      (2 : ℝ) ^ 20 ≤
        2 * ((2 ^ (r + 1) : ℕ) : ℝ) := by
    nlinarith
  have hroot0 :
      (2 : ℝ) ^ 10 ≤
        Real.sqrt
          (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) := by
    have hroot := Real.sqrt_le_sqrt hrootArg
    have hsquare :
        Real.sqrt ((2 : ℝ) ^ 20) = (2 : ℝ) ^ 10 := by
      have heq : (2 : ℝ) ^ 20 = ((2 : ℝ) ^ 10) ^ 2 := by norm_num
      rw [heq, Real.sqrt_sq (by positivity)]
    simpa [hsquare] using hroot
  have harg :
      (512 : ℝ) ≤
        Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2 := by
    have : (512 : ℝ) = (2 : ℝ) ^ 10 / 2 := by norm_num
    rw [this]
    exact div_le_div_of_nonneg_right hroot0 (by norm_num)
  have hExpOne : (2 : ℝ) ≤ Real.exp 1 := by
    have h := Real.add_one_le_exp (1 : ℝ)
    norm_num at h
    exact h
  have hExpPower :
      (2 : ℝ) ^ 512 ≤ Real.exp (512 : ℝ) := by
    have hpow :
        (2 : ℝ) ^ 512 ≤ Real.exp 1 ^ 512 := by
      exact pow_le_pow_left₀ (by norm_num) hExpOne 512
    have hexp : Real.exp (512 : ℝ) = Real.exp 1 ^ 512 := by
      rw [← Real.exp_nat_mul]
      norm_num
    rw [hexp]
    exact hpow
  have hExpSmall :
      Real.exp (-512 : ℝ) ≤ ((2 : ℝ) ^ 512)⁻¹ := by
    rw [Real.exp_neg]
    exact inv_anti₀ (by positivity) hExpPower
  have hExpAlias :
      (2 : ℝ) ^ 19 *
          Real.exp
            (-Real.sqrt
              (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) ≤
        1 / 16 := by
    calc
      (2 : ℝ) ^ 19 *
          Real.exp
            (-Real.sqrt
              (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2)
        ≤ (2 : ℝ) ^ 19 * Real.exp (-512 : ℝ) := by
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          exact Real.exp_le_exp.mpr (by linarith)
      _ ≤ (2 : ℝ) ^ 19 * ((2 : ℝ) ^ 512)⁻¹ :=
          mul_le_mul_of_nonneg_left hExpSmall (by positivity)
      _ ≤ 1 / 16 := by
          rw [← div_eq_mul_inv, div_le_div_iff₀ (by positivity) (by norm_num)]
          calc (2 : ℝ) ^ 19 * 16 = 2 ^ 23 := by norm_num
            _ ≤ 2 ^ 512 := pow_le_pow_right₀ (by norm_num) (by norm_num)
            _ = 1 * 2 ^ 512 := (one_mul _).symm
  have hmass :
      0 ≤ DirichletDivisor.bumpMass ∧
      DirichletDivisor.bumpMass ≤ 2 :=
    ⟨DirichletDivisor.bumpMass_pos.le,
      highBandEtaSpectralBumpMass_le_two⟩
  have hseries :
      0 ≤ (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ∧
      (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) ≤ 2 :=
    ⟨GFx.bumpMass_reciprocal_sq_series_nonneg,
      highBandEtaSpectralReciprocalSquareSeries_le_two⟩
  have hfactor :
      2 * DirichletDivisor.bumpMass ≤ 4 := by
    nlinarith [hmass.1, hmass.2]
  calc
    2 * DirichletDivisor.bumpMass *
        ((2 : ℝ) ^ 16 *
          Real.exp
            (-Real.sqrt
              (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)))
      ≤ 4 *
          ((2 : ℝ) ^ 16 *
            Real.exp
              (-Real.sqrt
                (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) * 2) := by
        apply mul_le_mul
        · exact hfactor
        · exact mul_le_mul_of_nonneg_left hseries.2 (by positivity)
        · positivity
        · positivity
    _ = (2 : ℝ) ^ 19 *
          Real.exp
            (-Real.sqrt
              (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) := by ring
    _ ≤ 1 / 16 := hExpAlias

/-- The common logarithmic precision schedule makes every arithmetic
term in the Fourier-certified bump-mass grid at most 1/16. -/
theorem highBandEtaSpectralMassGridRoundingError_le_one_sixteenth
    (N : ℕ) (hN : 2 ≤ N) :
    1 / (2 : ℝ) ^ highBandEtaSpectralOutputBits N +
      2 * (1 / (2 : ℝ) ^ highBandEtaSpectralArgumentBits N +
        (2 : ℝ) ^
          (2 * highBandEtaSpectralArgumentBits N) /
          (2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N)) ≤
      1 / 16 := by
  let lgN := highBandEtaSpectralLogBits N
  let p := highBandEtaSpectralArgumentBits N
  let q := highBandEtaSpectralOutputBits N
  have hlgN : 1 ≤ lgN := by
    dsimp [lgN, highBandEtaSpectralLogBits]
    exact Nat.clog_pos Nat.one_lt_two (by omega)
  have hp : p = 10 * lgN := by rfl
  have hq : q = 52 * lgN + 14 := by
    show highBandEtaSpectralOutputBits N = 52 * lgN + 14
    rw [highBandEtaSpectralOutputBits_eq]
  have hp6 : 6 ≤ p := by omega
  have hq6 : 6 ≤ q := by omega
  have hgap : 6 ≤ q - 2 * p := by omega
  have hpowpNat : 2 ^ 6 ≤ 2 ^ p :=
    Nat.pow_le_pow_right (by omega) hp6
  have hpowqNat : 2 ^ 6 ≤ 2 ^ q :=
    Nat.pow_le_pow_right (by omega) hq6
  have hpowp : (64 : ℝ) ≤ (2 : ℝ) ^ p := by
    exact_mod_cast hpowpNat
  have hpowq : (64 : ℝ) ≤ (2 : ℝ) ^ q := by
    exact_mod_cast hpowqNat
  have hpowgapNat : 2 * p + 6 ≤ q := by omega
  have hpowgap :
      (2 : ℝ) ^ (2 * p + 6) ≤ (2 : ℝ) ^ q := by
    exact_mod_cast
      (Nat.pow_le_pow_right (by omega) hpowgapNat)
  have hroundQuot :
      (2 : ℝ) ^ (2 * p) /
          (2 * (2 : ℝ) ^ q) ≤ 1 / 128 := by
    apply (div_le_iff₀ (by positivity : (0 : ℝ) <
      2 * (2 : ℝ) ^ q)).2
    have hpowid :
        (2 : ℝ) ^ (2 * p + 6) =
          64 * (2 : ℝ) ^ (2 * p) := by
      rw [pow_add]
      ring
    rw [hpowid] at hpowgap
    linarith
  have hqInv :
      1 / (2 : ℝ) ^ q ≤ 1 / 64 := by
    apply (div_le_div_of_nonneg_left (by norm_num : (0 : ℝ) ≤ 1)
      (by positivity) hpowq)
  have hpInv :
      1 / (2 : ℝ) ^ p ≤ 1 / 64 := by
    apply (div_le_div_of_nonneg_left (by norm_num : (0 : ℝ) ≤ 1)
      (by positivity) hpowp)
  calc
    1 / (2 : ℝ) ^ q +
        2 * (1 / (2 : ℝ) ^ p +
          (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q))
      ≤ 1 / 64 + 2 * (1 / 64 + 1 / 128) := by
          gcongr
    _ = 1 / 16 := by norm_num

/-- The scheduled DFT sample grid has a certified Fourier mass error at
most 1/8, discharging the last mass-grid hypothesis of the uniform
spectral primitive and coefficient evaluator. -/
theorem highBandEtaSpectralMassGridError_le_one_eighth
    (N : ℕ) (hN : 2 ≤ N) :
    GFx.bumpMassFourierGridError
      (highBandEtaSpectralGridExponent N)
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralOutputBits N) ≤ 1 / 8 := by
  have halias :=
    highBandEtaSpectralAliasError_le_one_sixteenth N
  have hround :=
    highBandEtaSpectralMassGridRoundingError_le_one_sixteenth N hN
  unfold GFx.bumpMassFourierGridError
  dsimp only [highBandEtaSpectralGridSize] at halias
  have hsum := add_le_add halias hround
  linarith



/-- Complete precision contract for the fixed-point spectral primitive.
The cutoff threshold, DFT arithmetic budget, and Fourier-certified
bump-mass error are discharged by this one theorem. The retained-mode
geometry is `highBandEtaSpectralRetainedModePrecisionContract`. -/
theorem highBandEtaSpectralCompletePrimitivePrecisionContract
    (N : ℕ) (hN : 2 ≤ N) :
    highBandEtaSpectralFixedPointCutoffThreshold ≤
        highBandEtaSpectralPrimitiveCutoff N ∧
    (4 : ℝ) ^ (2 * highBandEtaSpectralArgumentBits N) *
        (2 * (((highBandEtaSpectralPiBits N +
          highBandEtaSpectralRangeBits N + 2 : ℕ) : ℝ) + 4) + 1) ≤
      (2 : ℝ) ^ (highBandEtaSpectralPiBits N +
          highBandEtaSpectralRangeBits N + 2) /
        (2 : ℝ) ^ highBandEtaSpectralArgumentBits N ∧
    GFx.bumpMassFourierGridError
      (highBandEtaSpectralGridExponent N)
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralPiBits N +
        highBandEtaSpectralRangeBits N + 2) ≤ 1 / 8 := by
  refine ⟨highBandEtaSpectralFixedPointCutoffThreshold_le N, ?_, ?_⟩
  · exact highBandEtaSpectralArgumentArithmeticBudget N hN
  · exact highBandEtaSpectralMassGridError_le_one_eighth N hN

/-- Explicit bundle of the primitive precision hypotheses, with the schedule
quantities passed as variables equal to their definitions. -/
theorem highBandEtaSpectralPrimitiveContractBundle
    (N : ℕ) (hN : 2 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (r pArg p0 k L : ℕ)
    (hr : r = highBandEtaSpectralGridExponent N)
    (hpArg : pArg = highBandEtaSpectralArgumentBits N)
    (hp0 : p0 = highBandEtaSpectralPiBits N)
    (hk : k = highBandEtaSpectralRangeBits N)
    (hL : L = highBandEtaSpectralPrimitiveCutoff N) :
    highBandEtaSpectralFixedPointCutoffThreshold ≤ L ∧
    (1 ≤ r ∧
      r ≤ pArg ∧
      r ≤ p0 + k + 2 ∧
      2 * pArg ≤ p0 + k + 2 ∧
      r ≤ p0 + k ∧
      5 ≤ p0 + k ∧
      8 ≤ p0 + k + 2 ∧
      2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2) ∧
      16 * (L : ℝ) ≤ 2 ^ (k + 1) ∧
      20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1 ∧
      highBandEtaSpectralAliasCutoff ≤ 2 ^ (r + 1) - (L + 1) ∧
      L + 1 ≤ 2 ^ (r + 1) ∧
      8 ≤ Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ))) ∧
    (4 : ℝ) ^ (2 * pArg) *
        (2 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 1) ≤
      (2 : ℝ) ^ (p0 + k + 2) / (2 : ℝ) ^ pArg ∧
    GFx.bumpMassFourierGridError r pArg (p0 + k + 2) ≤ 1 / 8 := by
  subst hr hpArg hp0 hk hL
  have hcontract :=
    highBandEtaSpectralCompletePrimitivePrecisionContract N hN
  have hret :=
    highBandEtaSpectralRetainedModePrecisionContract N hN hTarget
  exact ⟨hcontract.1, hret, hcontract.2.1, hcontract.2.2⟩

/-- All hypotheses for the retained spectral primitive evaluator hold for
every sufficiently large N under the single explicit schedule above. -/
theorem highBandEtaSpectralCompletePrimitivePrecisionContract_eventually :
    ∃ N₀ : ℕ, 2 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        highBandEtaSpectralGridTarget N ≤ N ^ 6 ∧
        highBandEtaSpectralFixedPointCutoffThreshold ≤
          highBandEtaSpectralPrimitiveCutoff N ∧
        (4 : ℝ) ^ (2 * highBandEtaSpectralArgumentBits N) *
            (2 * (((highBandEtaSpectralPiBits N +
              highBandEtaSpectralRangeBits N + 2 : ℕ) : ℝ) + 4) + 1) ≤
          (2 : ℝ) ^ (highBandEtaSpectralPiBits N +
              highBandEtaSpectralRangeBits N + 2) /
            (2 : ℝ) ^ highBandEtaSpectralArgumentBits N ∧
        GFx.bumpMassFourierGridError
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N +
            highBandEtaSpectralRangeBits N + 2) ≤ 1 / 8 := by
  obtain ⟨N₀, hN₀, hTarget⟩ :=
    highBandEtaSpectralGridTarget_eventually_le_sixth_power
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN
  exact ⟨hTarget N hN,
    highBandEtaSpectralCompletePrimitivePrecisionContract N
      (le_trans hN₀ hN)⟩



/-- The actual support-clamped fixed-point spectral primitive now has an
unconditional eventual N-dependent error bound. Every arithmetic and
alias hypothesis is discharged by the common logarithmic schedule. -/
theorem highBandEtaSpectralPrimitiveScheduledError :
    ∃ N₀ : ℕ, 2 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        ∀ num den : ℤ, 0 < den →
          |highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
              (highBandEtaSpectralGridExponent N)
              (highBandEtaSpectralArgumentBits N)
              (highBandEtaSpectralPiBits N)
              (highBandEtaSpectralRangeBits N)
              (highBandEtaSpectralPrimitiveCutoff N)
              num den -
            highBandEtaPrimitive ((num : ℝ) / (den : ℝ))| ≤
          highBandEtaSpectralPrimitiveFixedPointErrorBound
              (highBandEtaSpectralGridExponent N)
              (highBandEtaSpectralArgumentBits N)
              (highBandEtaSpectralPiBits N)
              (highBandEtaSpectralRangeBits N)
              (highBandEtaSpectralPrimitiveCutoff N) +
          2 ^ 17 *
            Real.exp
              (-Real.sqrt
                (highBandEtaSpectralPrimitiveCutoff N : ℝ)) *
            (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
  obtain ⟨N₀, hN₀, hTargetEv⟩ :=
    highBandEtaSpectralGridTarget_eventually_le_sixth_power
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN num den hden
  have hN2 : 2 ≤ N := le_trans hN₀ hN
  have hT := hTargetEv N hN
  let lgN := highBandEtaSpectralLogBits N
  let r := highBandEtaSpectralGridExponent N
  let L := highBandEtaSpectralPrimitiveCutoff N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let q := p0 + k + 2
  have hbundle :=
    highBandEtaSpectralCompletePrimitivePrecisionContract N hN2
  have hret0 :=
    highBandEtaSpectralRetainedModePrecisionContract N hN2 hT
  have hbundle' :
      highBandEtaSpectralFixedPointCutoffThreshold ≤ L ∧
      (1 ≤ r ∧
        r ≤ pArg ∧
        r ≤ q ∧
        2 * pArg ≤ q ∧
        r ≤ p0 + k ∧
        5 ≤ p0 + k ∧
        8 ≤ q ∧
        2 ^ (r + 1) ≤ 2 ^ q ∧
        16 * (L : ℝ) ≤ 2 ^ (k + 1) ∧
        20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤ 1 ∧
        highBandEtaSpectralAliasCutoff ≤
          2 ^ (r + 1) - (L + 1) ∧
        L + 1 ≤ 2 ^ (r + 1) ∧
        8 ≤ Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ))) ∧
      (4 : ℝ) ^ (2 * pArg) *
          (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg ∧
      GFx.bumpMassFourierGridError r pArg q ≤ 1 / 8 :=
    ⟨hbundle.1, hret0, hbundle.2.1, hbundle.2.2⟩
  rcases hbundle' with ⟨hL₀, hret, hbudget, hsmall⟩
  rcases hret with
    ⟨hr, hrArg, hrq, hqp, hrp0k, hp0k, hq8,
      hsize, hRangeL, hAngleSmallL, hcut, hgrid, hA⟩
  have hprimitive :=
    Classical.choose_spec
      highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal_total_error
  simpa [r, L, pArg, p0, k, q] using
    hprimitive r pArg p0 k L num den
      (highBandEtaSpectralFixedPointCutoffThreshold_ge_primitive.trans hL₀) hden hq8
      hr hrArg hrq hqp hbudget hA hsmall hsize
      hRangeL hAngleSmallL hp0k hcut hgrid






/-- Linear factors in the phase error are swallowed by ten spare
logarithmic bits. -/
private theorem highBandEtaSpectral_linear_phase_small
    (n : ℕ) (hn : 1 ≤ n) :
    100 * (n + 1) ≤ 2 ^ (10 * n) := by
  induction n, hn using Nat.le_induction with
  | base =>
      norm_num
  | succ n hn ih =>
      have hstep :
          100 * (n + 1 + 1) ≤ 2 ^ 10 * (100 * (n + 1)) := by
        omega
      calc
        100 * (n + 1 + 1)
            ≤ 2 ^ 10 * (100 * (n + 1)) := hstep
        _ ≤ 2 ^ 10 * 2 ^ (10 * n) :=
          Nat.mul_le_mul_left (2 ^ 10) ih
        _ = 2 ^ (10 * (n + 1)) := by
          rw [show 10 * (n + 1) = 10 * n + 10 by omega,
            pow_add]
          ring

/-- Linear factors in the repeated-squaring exponent are swallowed by
the twelve-logarithm margin after the N^6 cutoff. -/
private theorem highBandEtaSpectral_linear_phase_square
    (n : ℕ) (hn : 3 ≤ n) :
    1000 * (n + 1) ≤ 2 ^ (10 * n - 10) := by
  induction n, hn using Nat.le_induction with
  | base =>
      norm_num
  | succ n hn ih =>
      have hstep :
          1000 * (n + 1 + 1) ≤
            2 ^ 10 * (1000 * (n + 1)) := by
        omega
      calc
        1000 * (n + 1 + 1)
            ≤ 2 ^ 10 * (1000 * (n + 1)) := hstep
        _ ≤ 2 ^ 10 * 2 ^ (10 * n - 10) :=
          Nat.mul_le_mul_left (2 ^ 10) ih
        _ = 2 ^ (10 * (n + 1) - 10) := by
          have he : 10 * (n + 1) - 10 = (10 * n - 10) + 10 := by omega
          rw [he, pow_add]
          ring

/-- With the widened (p0,k,q) schedule, the repeated-squaring part of
every rational primitive phase is at most 2^(-10 lambda). -/
theorem highBandEtaSpectralPhaseRepeatedSquaringError_le
    (N : ℕ) (hN : 8 ≤ N) :
    GFx.realExpSquareError
        (highBandEtaSpectralOutputBits N)
        ((18 * (((highBandEtaSpectralOutputBits N + 4 : ℕ) : ℝ) + 0) + 4) /
          2 ^ highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralRangeBits N) ≤
      1 / (2 : ℝ) ^ (10 * highBandEtaSpectralLogBits N) := by
  let lgN : ℕ := highBandEtaSpectralLogBits N
  let p0 : ℕ := highBandEtaSpectralPiBits N
  let k : ℕ := highBandEtaSpectralRangeBits N
  let q : ℕ := p0 + k + 2
  have hlam : 3 ≤ lgN := by
    by_contra h
    have hlam' : lgN ≤ 2 := by omega
    have hNpow : N ≤ 2 ^ lgN := by
      dsimp [lgN, highBandEtaSpectralLogBits]
      exact Nat.le_pow_clog Nat.one_lt_two N
    have hpow : 2 ^ lgN ≤ 4 := by
      have hpow' : 2 ^ lgN ≤ 2 ^ 2 :=
        Nat.pow_le_pow_right (by omega) hlam'
      norm_num at hpow'
      exact hpow'
    omega
  have hp0 : p0 = 36 * lgN := by rfl
  have hk : k = 16 * lgN + 12 := by rfl
  have hq : q = 52 * lgN + 14 := by
    dsimp [q, p0, k]
    omega
  have hNpow : N ≤ 2 ^ lgN := by
    dsimp [lgN, highBandEtaSpectralLogBits]
    exact Nat.le_pow_clog Nat.one_lt_two N
  have hnum :
      18 * (((q + 4 : ℕ) : ℝ)) + 5 ≤
        1000 * ((lgN : ℝ) + 1) := by
    rw [hq]
    push_cast
    linarith
  have heq :
      (18 * (((q + 4 : ℕ) : ℝ)) + 5) / (2 : ℝ) ^ q =
        (18 * (((q : ℕ) : ℝ) + 4) + 5) /
          (2 : ℝ) ^ q := by norm_num
  have hlinear :
      1000 * (lgN + 1) ≤ 2 ^ (10 * lgN - 10) :=
    highBandEtaSpectral_linear_phase_square lgN hlam
  have hsmallNum :
      18 * (((q : ℕ) : ℝ) + 4) + 5 ≤
        (2 : ℝ) ^ (10 * lgN - 10) := by
    have hnum' :
        18 * (((q : ℕ) : ℝ) + 4) + 5 ≤
          1000 * ((lgN : ℝ) + 1) := by
      simpa [hq] using hnum
    have hpow : 1000 * ((lgN : ℝ) + 1) ≤
        (2 : ℝ) ^ (10 * lgN - 10) := by
      exact_mod_cast hlinear
    exact hnum'.trans hpow
  have htargetDiv :
      (1 / (2 : ℝ) ^ (10 * lgN)) *
          (2 : ℝ) ^ (52 * lgN + 14) =
        (2 : ℝ) ^ (42 * lgN + 14) := by
    rw [show 52 * lgN + 14 =
      10 * lgN + (42 * lgN + 14) by omega, pow_add]
    field_simp
  have hpowNumerator :
      (2 : ℝ) ^ (42 * lgN + 14) =
        (2 : ℝ) ^ (32 * lgN + 24) *
          (2 : ℝ) ^ (10 * lgN - 10) := by
    rw [← pow_add]
    congr 1
    omega
  have hE :
      (2 : ℝ) ^ (32 * lgN + 24) *
          ((18 * (((q + 4 : ℕ) : ℝ)) + 5) /
            (2 : ℝ) ^ q) ≤
        1 / (2 : ℝ) ^ (10 * lgN) := by
    have hc : (18 * (((q + 4 : ℕ) : ℝ)) + 5) =
        18 * ((q : ℝ) + 4) + 5 := by
      push_cast
      ring
    have hs2 := hsmallNum
    rw [hc, ← mul_div_assoc, hq]
    rw [hq] at hs2
    apply (div_le_iff₀ (by positivity : (0 : ℝ) <
      (2 : ℝ) ^ (52 * lgN + 14))).2
    rw [htargetDiv, hpowNumerator]
    exact mul_le_mul_of_nonneg_left hs2 (by positivity)
  have he0 :
      0 ≤ (18 * (((q + 4 : ℕ) : ℝ)) + 4) /
        2 ^ q := by positivity
  have heRound :
      ((18 * (((q + 4 : ℕ) : ℝ)) + 4) / 2 ^ q) +
          1 / 2 ^ q ≤
        (18 * (((q + 4 : ℕ) : ℝ)) + 5) / 2 ^ q := by
    rw [← add_div]
    apply le_of_eq
    congr 1
    ring
  have hbudget :
      (4 : ℝ) ^ k *
          (((18 * (((q + 4 : ℕ) : ℝ)) + 4) / 2 ^ q) +
            1 / 2 ^ q) ≤ 1 := by
    have hkpow :
        (4 : ℝ) ^ k = (2 : ℝ) ^ (32 * lgN + 24) := by
      rw [hk]
      rw [show (4 : ℝ) = (2 : ℝ) ^ 2 by norm_num, ← pow_mul]
      congr 1
      omega
    calc
      (4 : ℝ) ^ k *
          (((18 * (((q + 4 : ℕ) : ℝ)) + 4) / 2 ^ q) +
            1 / 2 ^ q)
        ≤ (2 : ℝ) ^ (32 * lgN + 24) *
            ((18 * (((q + 4 : ℕ) : ℝ)) + 5) / 2 ^ q) := by
              rw [hkpow]
              exact mul_le_mul_of_nonneg_left heRound (by positivity)
      _ ≤ 1 / (2 : ℝ) ^ (10 * lgN) := hE
      _ ≤ 1 := by
        have hp : 1 ≤ (2 : ℝ) ^ (10 * lgN) := one_le_pow₀ (by norm_num)
        apply (div_le_one (by positivity)).2
        linarith
  have hrec := GFx.realExpSquareError_le_four_pow q k
    ((18 * (((q + 4 : ℕ) : ℝ)) + 4) / 2 ^ q) he0 hbudget
  have hresult := hrec k le_rfl
  have hresult' :
      GFx.realExpSquareError q
          ((18 * (((q + 4 : ℕ) : ℝ)) + 4) / 2 ^ q) k ≤
        (4 : ℝ) ^ k *
          ((18 * (((q + 4 : ℕ) : ℝ)) + 5) / 2 ^ q) :=
    hresult.trans (mul_le_mul_of_nonneg_left heRound (by positivity))
  have hkpow :
      (4 : ℝ) ^ k = (2 : ℝ) ^ (32 * lgN + 24) := by
    rw [hk, show (4 : ℝ) = (2 : ℝ) ^ 2 by norm_num, ← pow_mul]
    congr 1
    omega
  have hresult'' :
      GFx.realExpSquareError q
          ((18 * (((q + 4 : ℕ) : ℝ)) + 4) / 2 ^ q) k ≤
        1 / (2 : ℝ) ^ (10 * lgN) := by
    rw [hkpow] at hresult'
    exact hresult'.trans hE
  show GFx.realExpSquareError q
      ((18 * (((q + 4 : ℕ) : ℝ) + 0) + 4) / 2 ^ q) k ≤
    1 / (2 : ℝ) ^ (10 * lgN)
  rw [add_zero]
  exact hresult''



/-- The analytic primitive cutoff is at most the six-logarithm dyadic
scale whenever the combined DFT target is at most N^6. -/
theorem highBandEtaSpectralPrimitiveCutoff_le_dyadic
    (N : ℕ)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6) :
    (highBandEtaSpectralPrimitiveCutoff N : ℝ) ≤
      (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N) := by
  let lgN := highBandEtaSpectralLogBits N
  have hLtarget :
      highBandEtaSpectralPrimitiveCutoff N ≤
        highBandEtaSpectralGridTarget N := by
    unfold highBandEtaSpectralGridTarget
    omega
  have hLnat :
      highBandEtaSpectralPrimitiveCutoff N ≤ N ^ 6 :=
    hLtarget.trans hTarget
  have hNpow : N ≤ 2 ^ lgN := by
    dsimp [lgN, highBandEtaSpectralLogBits]
    exact Nat.le_pow_clog Nat.one_lt_two N
  have hN6 : N ^ 6 ≤ 2 ^ (6 * lgN) := by
    calc
      N ^ 6 ≤ (2 ^ lgN) ^ 6 := Nat.pow_le_pow_left hNpow 6
      _ = 2 ^ (6 * lgN) := by rw [pow_mul']
  exact_mod_cast hLnat.trans hN6

/-- The signed outer-frequency cutoff is bounded by the same
six-logarithm dyadic scale, up to its fixed factor 32. -/
theorem highBandEtaSpectralPhaseModeCutoff_le_dyadic
    (N : ℕ) (hN : 2 ≤ N) :
    (highBandEtaSpectralPhaseModeCutoff N : ℝ) ≤
      (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) := by
  let lgN := highBandEtaSpectralLogBits N
  let s := highBandEtaSpectralFrequencyBits N
  let A : ℝ :=
    9 * (Real.log (N : ℝ)) ^ 2 * (2 : ℝ) ^ s
  let Lphase := highBandEtaSpectralPhaseModeCutoff N
  have hlam : 1 ≤ lgN := by
    dsimp [lgN, highBandEtaSpectralLogBits]
    exact Nat.clog_pos Nat.one_lt_two hN
  have hNpow : (N : ℝ) ≤ (2 : ℝ) ^ lgN := by
    have hNat : N ≤ 2 ^ lgN := by
      dsimp [lgN, highBandEtaSpectralLogBits]
      exact Nat.le_pow_clog Nat.one_lt_two N
    exact_mod_cast hNat
  have hNpos : 0 < (N : ℝ) := by positivity
  have hlogNonneg : 0 ≤ Real.log (N : ℝ) := by
    apply Real.log_nonneg
    exact_mod_cast (show 1 ≤ N by omega)
  have hlogLe : Real.log (N : ℝ) ≤ (N : ℝ) := by
    calc
      Real.log (N : ℝ) ≤ (N : ℝ) - 1 :=
        Real.log_le_sub_one_of_pos hNpos
      _ ≤ (N : ℝ) := by linarith
  have hlogSq :
      (Real.log (N : ℝ)) ^ 2 ≤ (2 : ℝ) ^ (2 * lgN) := by
    calc
      (Real.log (N : ℝ)) ^ 2 ≤ (N : ℝ) ^ 2 := by
        nlinarith [hlogNonneg, hlogLe]
      _ ≤ ((2 : ℝ) ^ lgN) ^ 2 :=
        pow_le_pow_left₀ hNpos.le hNpow 2
      _ = (2 : ℝ) ^ (2 * lgN) := by ring
  have hs : s = 4 * lgN := rfl
  have hA :
      A ≤ 9 * (2 : ℝ) ^ (6 * lgN) := by
    dsimp [A]
    calc
      9 * (Real.log (N : ℝ)) ^ 2 * (2 : ℝ) ^ s
          ≤ 9 * (2 : ℝ) ^ (2 * lgN) * (2 : ℝ) ^ (4 * lgN) :=
        mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hlogSq (by norm_num))
          (by positivity)
      _ = 9 * (2 : ℝ) ^ (6 * lgN) := by
        ring
  have hceil :
      (Nat.ceil A : ℝ) ≤ 9 * (2 : ℝ) ^ (6 * lgN) + 1 := by
    have h := Nat.ceil_lt_add_one (show 0 ≤ A by dsimp [A]; positivity)
    linarith
  have hpow1 : (1 : ℝ) ≤ (2 : ℝ) ^ (6 * lgN) :=
    one_le_pow₀ (by norm_num)
  have hphase :
      (Lphase : ℝ) ≤ (2 : ℝ) ^ (6 * lgN + 5) := by
    dsimp [Lphase, highBandEtaSpectralPhaseModeCutoff]
    push_cast
    calc
      2 * ((Nat.ceil A : ℝ) + 1)
          ≤ 2 * (9 * (2 : ℝ) ^ (6 * lgN) + 2) :=
        mul_le_mul_of_nonneg_left (by linarith) (by norm_num)
      _ ≤ 22 * (2 : ℝ) ^ (6 * lgN) := by nlinarith [hpow1]
      _ ≤ 32 * (2 : ℝ) ^ (6 * lgN) := by nlinarith [hpow1]
      _ = (2 : ℝ) ^ (6 * lgN + 5) := by ring
  simpa [Lphase, lgN] using hphase

/-- A stronger linear absorption inequality for the outer angle error. -/
theorem highBandEtaSpectral_linear_phase_angle
    (n : ℕ) (hn : 3 ≤ n) :
    30000 * (n + 1) ≤ 2 ^ (10 * n) := by
  induction n, hn using Nat.le_induction with
  | base =>
      norm_num
  | succ n hn ih =>
      have hstep :
          30000 * (n + 1 + 1) ≤
            2 ^ 10 * (30000 * (n + 1)) := by
        omega
      calc
        30000 * (n + 1 + 1)
            ≤ 2 ^ 10 * (30000 * (n + 1)) := hstep
        _ ≤ 2 ^ 10 * 2 ^ (10 * n) :=
          Nat.mul_le_mul_left (2 ^ 10) ih
        _ = 2 ^ (10 * (n + 1)) := by
          rw [show 10 * (n + 1) = 10 * n + 10 by omega,
            pow_add]
          ring

/-- The complete signed rational-phase error is at most 2^(-9 lambda)
for either the primitive mode cutoff or the outer kernel-node cutoff. -/
theorem highBandEtaSpectralPrimitivePhaseErrorBound_le
    (N Lmode : ℕ) (hN : 8 ≤ N)
    (hLmode :
      (Lmode : ℝ) ≤
        (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5)) :
    highBandEtaSpectralPrimitivePhaseErrorBound
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) Lmode ≤
      1 / (2 : ℝ) ^ (9 * highBandEtaSpectralLogBits N) := by
  let lgN := highBandEtaSpectralLogBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let q := p0 + k + 2
  have hlam : 3 ≤ lgN := by
    by_contra h
    have hlam' : lgN ≤ 2 := by omega
    have hNpow : N ≤ 2 ^ lgN := by
      dsimp [lgN, highBandEtaSpectralLogBits]
      exact Nat.le_pow_clog Nat.one_lt_two N
    have hpow : 2 ^ lgN ≤ 4 := by
      have hpow' : 2 ^ lgN ≤ 2 ^ 2 :=
        Nat.pow_le_pow_right (by omega) hlam'
      norm_num at hpow'
      exact hpow'
    omega
  have hp0 : p0 = 36 * lgN := by rfl
  have hk : k = 16 * lgN + 12 := by rfl
  have hq : q = 52 * lgN + 14 := by
    dsimp [q, p0, k]
    omega
  have hExp :=
    highBandEtaSpectralPhaseRepeatedSquaringError_le N hN
  have hExp' :
      GFx.realExpSquareError q
          ((18 * (((q + 4 : ℕ) : ℝ)) + 4) / 2 ^ q) k ≤
        1 / (2 : ℝ) ^ (10 * lgN) := by
    have h := hExp
    rw [add_zero] at h
    exact h
  have hExp'' :
      GFx.realExpSquareError q
          ((18 * ((q : ℝ) + 4) + 4) / 2 ^ q) k ≤
        1 / (2 : ℝ) ^ (10 * lgN) := by
    have h := hExp'
    push_cast at h
    exact h
  have hlinearNat :
      30000 * (lgN + 1) ≤ 2 ^ (10 * lgN) :=
    highBandEtaSpectral_linear_phase_angle lgN hlam
  have hlinearNat' :
      (30000 * (lgN + 1) : ℕ) ≤ 2 ^ (10 * lgN) := hlinearNat
  have hlinear :
      20 * (36 * (lgN : ℝ) + 1) ≤
        (2 : ℝ) ^ (10 * lgN) := by
    have hcast : (30000 : ℝ) * ((lgN : ℝ) + 1) ≤
        (2 : ℝ) ^ (10 * lgN) := by
      exact_mod_cast hlinearNat'
    linarith
  have hAngleFirst :
      20 * (Lmode : ℝ) * (36 * (lgN : ℝ) + 1) /
          (2 : ℝ) ^ (36 * lgN) ≤
        1 / (2 : ℝ) ^ (20 * lgN - 5) := by
    have hmul :
        20 * (Lmode : ℝ) * (36 * (lgN : ℝ) + 1) ≤
          20 * (2 : ℝ) ^ (6 * lgN + 5) *
            (36 * (lgN : ℝ) + 1) := by
      exact mul_le_mul_of_nonneg_right
        (by simpa [lgN] using hLmode)
        (by positivity)
    have hbase :
        20 * (2 : ℝ) ^ (6 * lgN + 5) *
            (36 * (lgN : ℝ) + 1) ≤
          (2 : ℝ) ^ (16 * lgN + 5) := by
      have hpow :
          20 * (36 * (lgN : ℝ) + 1) ≤
            (2 : ℝ) ^ (10 * lgN) := hlinear
      calc
        20 * (2 : ℝ) ^ (6 * lgN + 5) *
            (36 * (lgN : ℝ) + 1)
          = (2 : ℝ) ^ (6 * lgN + 5) *
              (20 * (36 * (lgN : ℝ) + 1)) := by ring
        _ ≤ (2 : ℝ) ^ (6 * lgN + 5) *
            (2 : ℝ) ^ (10 * lgN) :=
          mul_le_mul_of_nonneg_left hpow (by positivity)
        _ = (2 : ℝ) ^ (16 * lgN + 5) := by
          rw [← pow_add]
          congr 1
          omega
    have hden :
        (2 : ℝ) ^ (36 * lgN) =
          (2 : ℝ) ^ (16 * lgN + 5) *
            (2 : ℝ) ^ (20 * lgN - 5) := by
      rw [← pow_add]
      congr 1
      omega
    calc
      20 * (Lmode : ℝ) * (36 * (lgN : ℝ) + 1) /
          (2 : ℝ) ^ (36 * lgN)
        ≤ (2 : ℝ) ^ (16 * lgN + 5) /
            (2 : ℝ) ^ (36 * lgN) :=
          div_le_div_of_nonneg_right (hmul.trans hbase) (by positivity)
      _ = 1 / (2 : ℝ) ^ (20 * lgN - 5) := by
        rw [hden]
        field_simp
  have hAngleSecond :
      1 / (2 * (2 : ℝ) ^ (36 * lgN)) ≤
        1 / (2 : ℝ) ^ (20 * lgN - 5) := by
    have hexp : 20 * lgN - 5 ≤ 36 * lgN := by omega
    have hpow :
        (2 : ℝ) ^ (20 * lgN - 5) ≤ (2 : ℝ) ^ (36 * lgN) := by
      exact pow_le_pow_right₀ (by norm_num) hexp
    have hden :
        (2 : ℝ) ^ (20 * lgN - 5) ≤
          2 * (2 : ℝ) ^ (36 * lgN) := by
      linarith [hpow, (by positivity : (0 : ℝ) < (2 : ℝ) ^ (36 * lgN))]
    exact one_div_le_one_div_of_le
      (by positivity : (0 : ℝ) < (2 : ℝ) ^ (20 * lgN - 5))
      hden
  have hAngle :
      2 * (20 * (Lmode : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0)) ≤
        1 / (2 : ℝ) ^ (10 * lgN) := by
    have hsum := add_le_add hAngleFirst hAngleSecond
    have hfour :
        4 * (1 / (2 : ℝ) ^ (20 * lgN - 5)) ≤
          1 / (2 : ℝ) ^ (10 * lgN) := by
      have hexp : 10 * lgN + 2 ≤ 20 * lgN - 5 := by omega
      have hpowNat :
          2 ^ (10 * lgN + 2) ≤ 2 ^ (20 * lgN - 5) :=
        Nat.pow_le_pow_right (by omega : 0 < 2) hexp
      have hpow : (2 : ℝ) ^ (10 * lgN + 2) ≤
          (2 : ℝ) ^ (20 * lgN - 5) := by exact_mod_cast hpowNat
      have hmul :
          4 * (2 : ℝ) ^ (10 * lgN) ≤
            (2 : ℝ) ^ (20 * lgN - 5) := by
        calc
          4 * (2 : ℝ) ^ (10 * lgN)
              = (2 : ℝ) ^ (10 * lgN + 2) := by
                  rw [show (4 : ℝ) = (2 : ℝ) ^ 2 by norm_num,
                    ← pow_add]
                  congr 1
                  omega
          _ ≤ (2 : ℝ) ^ (20 * lgN - 5) := hpow
      calc
        4 * (1 / (2 : ℝ) ^ (20 * lgN - 5))
            = 4 / (2 : ℝ) ^ (20 * lgN - 5) := by ring
        _ ≤ 1 / (2 : ℝ) ^ (10 * lgN) :=
          (div_le_div_iff₀ (by positivity) (by positivity)).2
            (by linarith [hmul])
    calc
      2 * (20 * (Lmode : ℝ) * ((p0 : ℝ) + 1) /
          2 ^ p0 + 1 / (2 * 2 ^ p0))
        = 2 * (20 * (Lmode : ℝ) * (36 * (lgN : ℝ) + 1) /
              (2 : ℝ) ^ (36 * lgN) +
            1 / (2 * (2 : ℝ) ^ (36 * lgN))) := by
              simp [p0, hp0]
      _ ≤ 4 * (1 / (2 : ℝ) ^ (20 * lgN - 5)) :=
        by linarith [hsum]
      _ ≤ 1 / (2 : ℝ) ^ (10 * lgN) := hfour
  calc
    highBandEtaSpectralPrimitivePhaseErrorBound p0 k Lmode
      = GFx.realExpSquareError q
          ((18 * ((q : ℝ) + 4) + 4) / 2 ^ q) k +
        2 * (20 * (Lmode : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) := by
            rfl
    _ ≤ 1 / (2 : ℝ) ^ (10 * lgN) +
        1 / (2 : ℝ) ^ (10 * lgN) :=
      add_le_add hExp'' hAngle
    _ ≤ 1 / (2 : ℝ) ^ (9 * lgN) := by
      have h2 : (2 : ℝ) ≤ (2 : ℝ) ^ lgN := by
        calc (2 : ℝ) = (2 : ℝ) ^ 1 := by norm_num
          _ ≤ (2 : ℝ) ^ lgN :=
            pow_le_pow_right₀ (by norm_num) (by omega)
      have hpowid :
          (2 : ℝ) ^ (10 * lgN) =
            (2 : ℝ) ^ (9 * lgN) * (2 : ℝ) ^ lgN := by
        rw [← pow_add]
        congr 1
        omega
      have hp9 : (0 : ℝ) < (2 : ℝ) ^ (9 * lgN) := by positivity
      have hge : 2 * (2 : ℝ) ^ (9 * lgN) ≤ (2 : ℝ) ^ (10 * lgN) := by
        have := mul_le_mul_of_nonneg_left h2 hp9.le
        rw [hpowid]
        linarith
      have h1 := one_div_le_one_div_of_le
        (by positivity : (0 : ℝ) < 2 * (2 : ℝ) ^ (9 * lgN)) hge
      have h3 : 1 / (2 * (2 : ℝ) ^ (9 * lgN)) +
          1 / (2 * (2 : ℝ) ^ (9 * lgN)) =
          1 / (2 : ℝ) ^ (9 * lgN) := by ring
      linarith

/-! ## Outer signed-frequency phase precision -/

/-- The outer phase budget has enough exponential room for the extra
frequency-window factor U=9(log N)^2. -/
private theorem highBandEtaSpectral_outer_roundoff_bound
    (n : ℕ) (hn : 1 ≤ n) :
    1280 * (36 * n + 1) ≤ 2 ^ (30 * n) := by
  induction n, hn using Nat.le_induction with
  | base =>
      norm_num
  | succ n hn ih =>
      have hstep :
          1280 * (36 * (n + 1) + 1) ≤
            2 ^ 30 * (1280 * (36 * n + 1)) := by
        omega
      calc
        1280 * (36 * (n + 1) + 1)
            ≤ 2 ^ 30 * (1280 * (36 * n + 1)) := hstep
        _ ≤ 2 ^ 30 * 2 ^ (30 * n) :=
          Nat.mul_le_mul_left (2 ^ 30) ih
        _ = 2 ^ (30 * (n + 1)) := by
          rw [show 30 * (n + 1) = 30 * n + 30 by omega,
            pow_add]
          ring

/-- The canonical outer dyadic phase cutoff satisfies the range, angle,
and signed-frequency mode hypotheses of the rational-node phase theorem. -/
theorem highBandEtaSpectralOuterPhasePrecisionContract
    (N : ℕ) (hN : 2 ≤ N) :
    let lgN := highBandEtaSpectralLogBits N
    let s := highBandEtaSpectralFrequencyBits N
    let p0 := highBandEtaSpectralPiBits N
    let k := highBandEtaSpectralRangeBits N
    let Lphase := highBandEtaSpectralPhaseModeCutoff N
    16 * (Lphase : ℝ) ≤ 2 ^ (k + 1) ∧
    20 * (Lphase : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
      1 / (2 * 2 ^ p0) ≤ 1 ∧
    ∀ X : ℤ,
      |(X : ℝ) / 2 ^ s| ≤ highBandEtaSpectralFrequencyEnvelope N →
      2 * |(X : ℝ)| ≤ Lphase := by
  dsimp only [highBandEtaSpectralLogBits,
    highBandEtaSpectralFrequencyBits,
    highBandEtaSpectralPiBits,
    highBandEtaSpectralRangeBits,
    highBandEtaSpectralPhaseModeCutoff,
    highBandEtaSpectralFrequencyEnvelope]
  let lgN : ℕ := Nat.clog 2 N
  let s : ℕ := 4 * lgN
  let p0 : ℕ := 36 * lgN
  let k : ℕ := 16 * lgN + 12
  let A : ℝ := 9 * (Real.log (N : ℝ)) ^ 2 * (2 : ℝ) ^ s
  let Lphase : ℕ := 2 * (Nat.ceil A + 1)
  have hlgN : 1 ≤ lgN := by
    dsimp [lgN]
    exact Nat.clog_pos Nat.one_lt_two (by omega)
  have hNpowNat : N ≤ 2 ^ lgN := by
    dsimp [lgN]
    exact Nat.le_pow_clog Nat.one_lt_two N
  have hNpow : (N : ℝ) ≤ (2 : ℝ) ^ lgN := by
    exact_mod_cast hNpowNat
  have hNpos : 0 < (N : ℝ) := by positivity
  have hNge1 : 1 ≤ (N : ℝ) := by exact_mod_cast (by omega : 1 ≤ N)
  have hlogNonneg : 0 ≤ Real.log (N : ℝ) :=
    Real.log_nonneg hNge1
  have hlogLe : Real.log (N : ℝ) ≤ (N : ℝ) := by
    calc
      Real.log (N : ℝ) ≤ (N : ℝ) - 1 :=
        Real.log_le_sub_one_of_pos hNpos
      _ ≤ (N : ℝ) := by linarith
  have hlogSq :
      (Real.log (N : ℝ)) ^ 2 ≤ (2 : ℝ) ^ (2 * lgN) := by
    calc
      (Real.log (N : ℝ)) ^ 2
          ≤ (N : ℝ) ^ 2 := by nlinarith [hlogNonneg, hlogLe]
      _ ≤ ((2 : ℝ) ^ lgN) ^ 2 :=
        pow_le_pow_left₀ hNpos.le hNpow 2
      _ = (2 : ℝ) ^ (2 * lgN) := by ring
  have hA :
      A ≤ 9 * (2 : ℝ) ^ (6 * lgN) := by
    dsimp [A]
    calc
      9 * (Real.log (N : ℝ)) ^ 2 * (2 : ℝ) ^ s
          ≤ 9 * (2 : ℝ) ^ (2 * lgN) * (2 : ℝ) ^ (4 * lgN) :=
            mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_left hlogSq (by norm_num))
              (by positivity)
      _ = 9 * (2 : ℝ) ^ (6 * lgN) := by ring
  have hceil :
      (Nat.ceil A : ℝ) ≤ 9 * (2 : ℝ) ^ (6 * lgN) + 1 := by
    have hceil' := Nat.ceil_lt_add_one (show 0 ≤ A by
      dsimp [A]
      positivity)
    linarith
  have hpow1 : (1 : ℝ) ≤ (2 : ℝ) ^ (6 * lgN) :=
    one_le_pow₀ (by norm_num)
  have hLphase :
      (Lphase : ℝ) ≤ (2 : ℝ) ^ (6 * lgN + 5) := by
    dsimp [Lphase]
    push_cast
    calc
      2 * ((Nat.ceil A : ℝ) + 1)
          ≤ 2 * (9 * (2 : ℝ) ^ (6 * lgN) + 2) :=
            mul_le_mul_of_nonneg_left (by linarith) (by norm_num)
      _ ≤ 22 * (2 : ℝ) ^ (6 * lgN) := by
        linarith [hpow1]
      _ ≤ 32 * (2 : ℝ) ^ (6 * lgN) := by
        linarith [hpow1]
      _ = (2 : ℝ) ^ (6 * lgN + 5) := by ring
  have hRangeExp : 6 * lgN + 9 ≤ k + 1 := by
    dsimp [k]
    omega
  have hRangePowNat :
      2 ^ (6 * lgN + 9) ≤ 2 ^ (k + 1) :=
    Nat.pow_le_pow_right (by omega : 0 < 2) hRangeExp
  have hRangePow :
      (2 : ℝ) ^ (6 * lgN + 9) ≤ (2 : ℝ) ^ (k + 1) := by
    exact_mod_cast hRangePowNat
  have hRange :
      16 * (Lphase : ℝ) ≤ (2 : ℝ) ^ (k + 1) := by
    calc
      16 * (Lphase : ℝ)
          ≤ 16 * (2 : ℝ) ^ (6 * lgN + 5) :=
        mul_le_mul_of_nonneg_left hLphase (by norm_num)
      _ = (2 : ℝ) ^ (6 * lgN + 9) := by ring
      _ ≤ (2 : ℝ) ^ (k + 1) := hRangePow
  have hlinearNat :
      1280 * (36 * lgN + 1) ≤ 2 ^ (30 * lgN) :=
    highBandEtaSpectral_outer_roundoff_bound lgN hlgN
  have hlinear :
      1280 * (36 * (lgN : ℝ) + 1) ≤
        (2 : ℝ) ^ (30 * lgN) := by
    exact_mod_cast hlinearNat
  have hpowDen :
      (2 : ℝ) ^ (36 * lgN) =
        (2 : ℝ) ^ (6 * lgN + 5) *
          (2 : ℝ) ^ (30 * lgN - 5) := by
    have hsum : (6 * lgN + 5) + (30 * lgN - 5) = 36 * lgN := by omega
    rw [← hsum, pow_add]
  have hmargin :
      40 * (36 * (lgN : ℝ) + 1) ≤
        (2 : ℝ) ^ (30 * lgN - 5) := by
    have hpowdiv :
        (2 : ℝ) ^ (30 * lgN) =
          32 * (2 : ℝ) ^ (30 * lgN - 5) := by
      have hsum : (30 * lgN - 5) + 5 = 30 * lgN := by omega
      have h5 : (2 : ℝ) ^ (30 * lgN) =
          (2 : ℝ) ^ ((30 * lgN - 5) + 5) := by rw [hsum]
      rw [h5, pow_add]
      ring
    rw [hpowdiv] at hlinear
    linarith
  have hAngleFirst :
      20 * (Lphase : ℝ) * (36 * (lgN : ℝ) + 1) /
          (2 : ℝ) ^ (36 * lgN) ≤ 1 / 2 := by
    have hmul :
        20 * (Lphase : ℝ) * (36 * (lgN : ℝ) + 1) ≤
          20 * (2 : ℝ) ^ (6 * lgN + 5) * (36 * (lgN : ℝ) + 1) :=
      mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left hLphase (by norm_num))
        (by positivity)
    have hsmall :
        20 * (2 : ℝ) ^ (6 * lgN + 5) *
            (36 * (lgN : ℝ) + 1) /
          (2 : ℝ) ^ (36 * lgN) ≤ 1 / 2 := by
      rw [hpowDen]
      apply (div_le_iff₀ (by positivity : (0 : ℝ) <
        (2 : ℝ) ^ (6 * lgN + 5) *
          (2 : ℝ) ^ (30 * lgN - 5))).2
      have hA5 : (0 : ℝ) ≤ (2 : ℝ) ^ (6 * lgN + 5) := by positivity
      have hm := mul_le_mul_of_nonneg_left hmargin hA5
      linarith
    exact (div_le_div_of_nonneg_right hmul (by positivity)).trans hsmall
  have hAngleSecond :
      1 / (2 * (2 : ℝ) ^ (36 * lgN)) ≤ 1 / 2 := by
    have hpow : 1 ≤ (2 : ℝ) ^ (36 * lgN) :=
      one_le_pow₀ (by norm_num)
    apply (div_le_iff₀ (by positivity : (0 : ℝ) <
      2 * (2 : ℝ) ^ (36 * lgN))).2
    linarith
  have hAngle :
      20 * (Lphase : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1 := by
    have h2 := add_le_add hAngleFirst hAngleSecond
    have h12 : (1 / 2 : ℝ) + 1 / 2 = 1 := by norm_num
    rw [h12] at h2
    simpa [p0] using h2
  have hMode :
      ∀ X : ℤ,
        |(X : ℝ) / 2 ^ s| ≤ 9 * (Real.log (N : ℝ)) ^ 2 →
        2 * |(X : ℝ)| ≤ Lphase := by
    intro X hX
    have hscaled :
        |(X : ℝ)| ≤ A := by
      have hdiv :
          |(X : ℝ)| / (2 : ℝ) ^ s ≤
            9 * (Real.log (N : ℝ)) ^ 2 := by
        simpa [abs_div, abs_of_pos (by positivity : (0 : ℝ) < (2 : ℝ) ^ s)] using hX
      exact (div_le_iff₀ (by positivity : (0 : ℝ) < (2 : ℝ) ^ s)).mp hdiv
    have hceilLower : A ≤ (Nat.ceil A : ℝ) :=
      Nat.le_ceil A
    have hXle :
        |(X : ℝ)| ≤ (Lphase : ℝ) / 2 := by
      dsimp [Lphase]
      push_cast
      linarith [hscaled, hceilLower]
    linarith
  exact ⟨by simpa [Lphase, k, lgN] using hRange,
    by simpa [Lphase, p0, lgN] using hAngle,
    by
      intro X hX
      simpa [s, Lphase, lgN, highBandEtaSpectralFrequencyEnvelope] using
        hMode X hX⟩

/-- The outer phase cutoff also covers the lower dyadic floor grid: its
integer numerator can be one mesh cell beyond the active real-frequency
window, and the extra +1 in the ceiling definition absorbs that cell. -/
theorem highBandEtaSpectralOuterPhasePrecisionContract_floorGrid
    (N : ℕ) (hN : 2 ≤ N) :
    16 * (highBandEtaSpectralPhaseModeCutoff N : ℝ) ≤
      2 ^ (highBandEtaSpectralRangeBits N + 1) ∧
    20 * (highBandEtaSpectralPhaseModeCutoff N : ℝ) *
        ((highBandEtaSpectralPiBits N : ℝ) + 1) /
        2 ^ highBandEtaSpectralPiBits N +
      1 / (2 * 2 ^ highBandEtaSpectralPiBits N) ≤ 1 ∧
    ∀ X : ℤ,
      |(X : ℝ) / 2 ^ highBandEtaSpectralFrequencyBits N| ≤
        highBandEtaSpectralFrequencyEnvelope N +
          1 / 2 ^ highBandEtaSpectralFrequencyBits N →
      2 * |(X : ℝ)| ≤ highBandEtaSpectralPhaseModeCutoff N := by
  rcases highBandEtaSpectralOuterPhasePrecisionContract N hN with
    ⟨hRange, hAngle, _hMode⟩
  refine ⟨?_, ?_, ?_⟩
  · simpa [highBandEtaSpectralRangeBits,
      highBandEtaSpectralPhaseModeCutoff,
      highBandEtaSpectralPiBits,
      highBandEtaSpectralFrequencyBits,
      highBandEtaSpectralLogBits,
      highBandEtaSpectralFrequencyEnvelope] using hRange
  · simpa [highBandEtaSpectralRangeBits,
      highBandEtaSpectralPhaseModeCutoff,
      highBandEtaSpectralPiBits,
      highBandEtaSpectralFrequencyBits,
      highBandEtaSpectralLogBits,
      highBandEtaSpectralFrequencyEnvelope] using hAngle
  · intro X hX
    let s := highBandEtaSpectralFrequencyBits N
    let U := highBandEtaSpectralFrequencyEnvelope N
    let A : ℝ := U * (2 : ℝ) ^ s
    have hspos : 0 < (2 : ℝ) ^ s := by positivity
    have hdiv :
        |(X : ℝ)| / (2 : ℝ) ^ s ≤ U + 1 / (2 : ℝ) ^ s := by
      simpa [s, abs_div, abs_of_pos hspos] using hX
    have hscaled :
        |(X : ℝ)| ≤ A + 1 := by
      have h := (div_le_iff₀ hspos).mp hdiv
      have e : (U + 1 / (2 : ℝ) ^ s) * (2 : ℝ) ^ s = A + 1 := by
        dsimp [A]
        rw [add_mul, one_div, inv_mul_cancel₀ hspos.ne']
      rw [e] at h
      exact h
    have hceil : A ≤ (Nat.ceil A : ℝ) :=
      Nat.le_ceil A
    have hindex :
        |(X : ℝ)| ≤ (Nat.ceil A : ℝ) + 1 := by
      dsimp [A, U, s, highBandEtaSpectralFrequencyBits,
        highBandEtaSpectralFrequencyEnvelope] at hscaled hceil ⊢
      linarith
    have hcut :
        (highBandEtaSpectralPhaseModeCutoff N : ℝ) =
          2 * ((Nat.ceil A : ℝ) + 1) := by
      simp [A, U, s, highBandEtaSpectralPhaseModeCutoff,
        highBandEtaSpectralFrequencyEnvelope,
        highBandEtaSpectralFrequencyBits]
    rw [hcut]
    linarith

/-- The generated spectral tables now give an unconditional eventual
fixed-point trapezoid approximation to the high-band kernel for every
signed dyadic frequency in the active window. The sample count is the
project's canonical ceil(256 log² N) count. -/
theorem highBandEtaSpectralKernelTrapezoidScheduledError :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ (N : ℝ) →
        ∀ X : ℤ,
          |(X : ℝ) /
              2 ^ highBandEtaSpectralFrequencyBits N| ≤
            highBandEtaSpectralFrequencyEnvelope N +
              1 / 2 ^ highBandEtaSpectralFrequencyBits N →
          |highBandKernel ((X : ℝ) /
                2 ^ highBandEtaSpectralFrequencyBits N) -
            highBandKernelFixedPointTrapezoidValue
              (highBandEtaSpectralOutputBits N)
              (highBandKernelDyadicNodeCount (N : ℝ))
              (fun j =>
                highBandKernelFixedPointSample
                  (highBandEtaSpectralOutputBits N)
                  (highBandEtaSpectralKernelNodeWeightFixedPoint
                    (highBandEtaSpectralGridExponent N)
                    (highBandEtaSpectralArgumentBits N)
                    (highBandEtaSpectralPiBits N)
                    (highBandEtaSpectralRangeBits N)
                    (highBandEtaSpectralPrimitiveCutoff N)
                    (highBandKernelDyadicNodeCount (N : ℝ)) j)
                  (highBandEtaSpectralKernelNodePhaseSignedFixedPoint
                    (highBandEtaSpectralPiBits N)
                    (highBandEtaSpectralRangeBits N)
                    (highBandEtaSpectralPhaseModeCutoff N)
                    (highBandEtaSpectralFrequencyBits N)
                    (highBandKernelDyadicNodeCount (N : ℝ)) j X))| ≤
          highBandKernelAliasPairSeries
              ((3 / 4 : ℝ) *
                (highBandKernelDyadicNodeCount (N : ℝ) : ℝ))
              ((X : ℝ) /
                2 ^ highBandEtaSpectralFrequencyBits N) +
          (4 / 3 : ℝ) *
            (1 / 2 ^ highBandEtaSpectralOutputBits N +
              highBandEtaSpectralKernelNodeWeightErrorBound
                (highBandEtaSpectralGridExponent N)
                (highBandEtaSpectralArgumentBits N)
                (highBandEtaSpectralPiBits N)
                (highBandEtaSpectralRangeBits N)
                (highBandEtaSpectralPrimitiveCutoff N) *
                (1 +
                  highBandEtaSpectralPrimitivePhaseErrorBound
                    (highBandEtaSpectralPiBits N)
                    (highBandEtaSpectralRangeBits N)
                    (highBandEtaSpectralPhaseModeCutoff N)) +
              (9 / 4 : ℝ) *
                highBandEtaSpectralPrimitivePhaseErrorBound
                  (highBandEtaSpectralPiBits N)
                  (highBandEtaSpectralRangeBits N)
                  (highBandEtaSpectralPhaseModeCutoff N)) := by
  obtain ⟨Nprec, hNprec, hPrecisionEventually⟩ :=
    highBandEtaSpectralCompletePrimitivePrecisionContract_eventually
  obtain ⟨Ntarget, hNtarget, hGridTargetEventually⟩ :=
    highBandEtaSpectralGridTarget_eventually_le_sixth_power
  let N₀ : ℝ :=
    max (max (Nprec : ℝ) (Ntarget : ℝ)) highBandKernelTrapezoidN0
  have hN₀ : 2 ≤ N₀ := by
    dsimp [N₀]
    have hprec2 : (2 : ℝ) ≤ (Nprec : ℝ) := by exact_mod_cast hNprec
    exact le_trans hprec2 (le_trans (le_max_left _ _) (le_max_left _ _))
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN X hX
  let lgN : ℕ := highBandEtaSpectralLogBits N
  let r : ℕ := highBandEtaSpectralGridExponent N
  let L : ℕ := highBandEtaSpectralPrimitiveCutoff N
  let pArg : ℕ := highBandEtaSpectralArgumentBits N
  let p0 : ℕ := highBandEtaSpectralPiBits N
  let k : ℕ := highBandEtaSpectralRangeBits N
  let q : ℕ := p0 + k + 2
  let Lphase : ℕ := highBandEtaSpectralPhaseModeCutoff N
  let s : ℕ := highBandEtaSpectralFrequencyBits N
  let M : ℕ := highBandKernelDyadicNodeCount (N : ℝ)
  let U : ℝ := highBandEtaSpectralFrequencyEnvelope N
  have hNprecReal : (Nprec : ℝ) ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) (le_trans (le_max_left _ _) hN)
  have hNprecNat : Nprec ≤ N := by exact_mod_cast hNprecReal
  have hNtargetReal : (Ntarget : ℝ) ≤ (N : ℝ) :=
    le_trans (le_trans (le_max_right _ _) (le_max_left _ _)) hN
  have hNtargetNat : Ntarget ≤ N := by exact_mod_cast hNtargetReal
  have hNkernel : highBandKernelTrapezoidN0 ≤ (N : ℝ) :=
    le_trans (le_max_right _ _) hN
  have hNexp : Real.exp 2 ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) hNkernel
  have hN2 : 2 ≤ N := by
    have hlog2 : (2 : ℝ) < Real.exp 2 := by
      have h := Real.add_one_le_exp 2
      norm_num at h
      linarith
    exact_mod_cast (le_trans hlog2.le hNexp)
  have hcontract :=
    highBandEtaSpectralPrimitiveContractBundle
      N hN2 (hGridTargetEventually N hNtargetNat)
      r pArg p0 k L rfl rfl rfl rfl rfl
  rcases hcontract with ⟨hL₀, hret, hbudget, hsmall⟩
  rcases hret with
    ⟨hr, hrArg, hrq, hqp, hrp0k, hp0k, hq8,
      hsize, hRangeL, hAngleSmallL, hcut, hgrid, hAη⟩
  have hphaseContract :=
    highBandEtaSpectralOuterPhasePrecisionContract_floorGrid N hN2
  rcases hphaseContract with
    ⟨hRangePhase, hAngleSmallPhase, hMode⟩
  have hlgPos : 1 ≤ highBandEtaSpectralLogBits N := by
    dsimp [highBandEtaSpectralLogBits]
    exact Nat.clog_pos Nat.one_lt_two hN2
  have hs : 1 ≤ s := by
    show 1 ≤ highBandEtaSpectralFrequencyBits N
    unfold highBandEtaSpectralFrequencyBits
    omega
  have hMlower :
      256 * (Real.log (N : ℝ)) ^ 2 ≤ (M : ℝ) := by
    dsimp [M]
    exact highBandKernelDyadicNodeCount_lower (N : ℝ)
  have hlog : 2 ≤ Real.log (N : ℝ) := by
    have h := Real.log_le_log (Real.exp_pos 2) hNexp
    simpa using h
  have hM256 : 256 ≤ M := by
    have h256 :
        (256 : ℝ) ≤ 256 * (Real.log (N : ℝ)) ^ 2 := by
      have hsq : (2 : ℝ) ^ 2 ≤ (Real.log (N : ℝ)) ^ 2 :=
        pow_le_pow_left₀ (by norm_num) hlog 2
      linarith [hsq]
    exact_mod_cast h256.trans hMlower
  have hM : 0 < M := by omega
  have hU : 0 ≤ U := by
    dsimp [U, highBandEtaSpectralFrequencyEnvelope]
    positivity
  have hdelta : 1 / (2 : ℝ) ^ s ≤ 1 := by
    have hsPow : 1 ≤ (2 : ℝ) ^ s := one_le_pow₀ (by norm_num)
    apply (div_le_iff₀ (by positivity : (0 : ℝ) < (2 : ℝ) ^ s)).2
    linarith
  let Ugrid : ℝ := U + 1 / (2 : ℝ) ^ s
  have hwindow : 8 * Ugrid ≤ 3 * (M : ℝ) := by
    have hUeq : 8 * U = 72 * (Real.log (N : ℝ)) ^ 2 := by
      dsimp [U, highBandEtaSpectralFrequencyEnvelope]
      ring
    have hlogSq : 4 ≤ (Real.log (N : ℝ)) ^ 2 := by
      have h2 : (2 : ℝ) ^ 2 ≤ (Real.log (N : ℝ)) ^ 2 :=
        pow_le_pow_left₀ (by norm_num) hlog 2
      linarith
    have hbase : 72 * (Real.log (N : ℝ)) ^ 2 + 8 ≤
        768 * (Real.log (N : ℝ)) ^ 2 := by
      linarith [hlogSq]
    calc
      8 * Ugrid = 8 * U + 8 / (2 : ℝ) ^ s := by
        dsimp [Ugrid]
        ring
      _ ≤ 72 * (Real.log (N : ℝ)) ^ 2 + 8 := by
        have h8 : 8 / (2 : ℝ) ^ s ≤ 8 := by
          have h := mul_le_mul_of_nonneg_left hdelta (by norm_num : (0 : ℝ) ≤ 8)
          have e : 8 / (2 : ℝ) ^ s = 8 * (1 / (2 : ℝ) ^ s) := by ring
          linarith
        rw [hUeq]
        linarith
      _ ≤ 768 * (Real.log (N : ℝ)) ^ 2 := hbase
      _ = 3 * (256 * (Real.log (N : ℝ)) ^ 2) := by ring
      _ ≤ 3 * (M : ℝ) :=
        mul_le_mul_of_nonneg_left hMlower (by norm_num)
  have hMU : 2 * Ugrid ≤ (3 / 4 : ℝ) * (M : ℝ) := by
    linarith [hwindow]
  have hUgrid : 0 ≤ Ugrid := by
    dsimp [Ugrid]
    positivity
  have hScaleEq := highBandAliasScale_three_quarter M
  have hsqrt256 : (16 : ℝ) ≤ Real.sqrt (M : ℝ) := by
    have hMreal : (256 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM256
    have hroot : Real.sqrt (256 : ℝ) ≤ Real.sqrt (M : ℝ) :=
      Real.sqrt_le_sqrt hMreal
    norm_num at hroot
    exact hroot
  have hA : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)) := by
    rw [hScaleEq]
    linarith
  have hphaseMode :
      2 * |(X : ℝ)| ≤ Lphase := by
    exact hMode X (by
      simpa [Ugrid, U, s, highBandEtaSpectralFrequencyEnvelope,
        highBandEtaSpectralFrequencyBits, lgN] using hX)
  have hresult :=
    Classical.choose_spec highBandEtaSpectralKernelTrapezoidSigned_total_error
      r pArg p0 k L Lphase s M X Ugrid
      (highBandEtaSpectralFixedPointCutoffThreshold_ge_kernel.trans hL₀)
      hq8 hM hUgrid hX hMU hA hs hr hrArg hrq hqp
      hbudget hAη hsmall hsize hRangeL hAngleSmallL hp0k
      hcut hgrid hRangePhase hAngleSmallPhase hphaseMode
  simpa [r, pArg, p0, k, L, Lphase, s, M, U, Ugrid, q,
    highBandEtaSpectralGridExponent,
    highBandEtaSpectralArgumentBits,
    highBandEtaSpectralPiBits,
    highBandEtaSpectralRangeBits,
    highBandEtaSpectralPrimitiveCutoff,
    highBandEtaSpectralPhaseModeCutoff,
    highBandEtaSpectralFrequencyBits,
    highBandEtaSpectralFrequencyEnvelope,
    highBandEtaSpectralOutputBits,
    highBandEtaSpectralOutputBits_eq] using hresult



/-- Both the primitive Fourier modes and the outer kernel-node phases
satisfy the same quantitative phase-error bound under the common schedule. -/
theorem highBandEtaSpectralScheduledPhaseErrors :
    ∃ N₀ : ℕ, 8 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        highBandEtaSpectralPrimitivePhaseErrorBound
            (highBandEtaSpectralPiBits N)
            (highBandEtaSpectralRangeBits N)
            (highBandEtaSpectralPrimitiveCutoff N) ≤
          1 / (2 : ℝ) ^
            (9 * highBandEtaSpectralLogBits N) ∧
        highBandEtaSpectralPrimitivePhaseErrorBound
            (highBandEtaSpectralPiBits N)
            (highBandEtaSpectralRangeBits N)
            (highBandEtaSpectralPhaseModeCutoff N) ≤
          1 / (2 : ℝ) ^
            (9 * highBandEtaSpectralLogBits N) := by
  obtain ⟨Ntarget, hNtarget, hTarget⟩ :=
    highBandEtaSpectralGridTarget_eventually_le_sixth_power
  let N₀ := max Ntarget 8
  have hN₀ : 8 ≤ N₀ := by
    dsimp [N₀]
    exact le_max_right _ _
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN
  have hNtarget' : Ntarget ≤ N := by
    exact le_trans (le_max_left _ _) hN
  have hN8 : 8 ≤ N := le_trans hN₀ hN
  have hTargetN : highBandEtaSpectralGridTarget N ≤ N ^ 6 :=
    hTarget N hNtarget'
  have hLdyadic :
      (highBandEtaSpectralPrimitiveCutoff N : ℝ) ≤
        (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N) :=
    highBandEtaSpectralPrimitiveCutoff_le_dyadic N hTargetN
  have hLphase :
      (highBandEtaSpectralPhaseModeCutoff N : ℝ) ≤
        (2 : ℝ) ^
          (6 * highBandEtaSpectralLogBits N + 5) :=
    highBandEtaSpectralPhaseModeCutoff_le_dyadic N (by omega)
  have hLdyadic' :
      (highBandEtaSpectralPrimitiveCutoff N : ℝ) ≤
        (2 : ℝ) ^
          (6 * highBandEtaSpectralLogBits N + 5) := by
    calc
      (highBandEtaSpectralPrimitiveCutoff N : ℝ)
          ≤ (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N) := hLdyadic
      _ ≤ (2 : ℝ) ^
          (6 * highBandEtaSpectralLogBits N + 5) := by
            exact pow_le_pow_right₀ (by norm_num) (by omega)
  exact ⟨
    highBandEtaSpectralPrimitivePhaseErrorBound_le
      N (highBandEtaSpectralPrimitiveCutoff N) hN8 hLdyadic',
    highBandEtaSpectralPrimitivePhaseErrorBound_le
      N (highBandEtaSpectralPhaseModeCutoff N) hN8 hLphase⟩



/-- The output precision is at most 66 times the logarithmic scale
parameter S=clog₂(N)+1. This is the bridge used to account for the
factorial-backed Taylor coefficient temporaries, whose widths are
quadratic in the output precision. -/
theorem highBandEtaSpectralOutputBits_le_66_scale (N : ℕ) :
    highBandEtaSpectralOutputBits N ≤
      66 * (highBandEtaSpectralLogBits N + 1) := by
  simp only [highBandEtaSpectralOutputBits,
    highBandEtaSpectralPiBits,
    highBandEtaSpectralRangeBits]
  omega


/-- Scheduled analytic trapezoid error for the fully dual-cached evaluator.
The p0 cache is used by rational phases, while the q=p0+k+2 cache is used
by the integrated-mode reciprocal scalars. The result is exactly the
previous scheduled estimate, transported through the evaluator identity. -/
theorem highBandEtaSpectralKernelTrapezoidScheduledErrorWithPis :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ (N : ℝ) →
        ∀ X : ℤ,
          |(X : ℝ) /
              2 ^ highBandEtaSpectralFrequencyBits N| ≤
            highBandEtaSpectralFrequencyEnvelope N +
              1 / 2 ^ highBandEtaSpectralFrequencyBits N →
          |highBandKernel ((X : ℝ) /
                2 ^ highBandEtaSpectralFrequencyBits N) -
              highBandEtaSpectralKernelTrapezoidValueWithPis
                (highBandEtaSpectralGridExponent N)
                (highBandEtaSpectralArgumentBits N)
                (highBandEtaSpectralPiBits N)
                (highBandEtaSpectralRangeBits N)
                (highBandEtaSpectralPrimitiveCutoff N)
                (highBandEtaSpectralPhaseModeCutoff N)
                (highBandEtaSpectralFrequencyBits N)
                (highBandKernelDyadicNodeCount (N : ℝ))
                X
                (piFx (highBandEtaSpectralPiBits N))
                (piFx (highBandEtaSpectralOutputBits N))| ≤
          highBandKernelAliasPairSeries
              ((3 / 4 : ℝ) *
                (highBandKernelDyadicNodeCount (N : ℝ) : ℝ))
              ((X : ℝ) /
                2 ^ highBandEtaSpectralFrequencyBits N) +
            (4 / 3 : ℝ) *
              (1 / 2 ^ highBandEtaSpectralOutputBits N +
                highBandEtaSpectralKernelNodeWeightErrorBound
                  (highBandEtaSpectralGridExponent N)
                  (highBandEtaSpectralArgumentBits N)
                  (highBandEtaSpectralPiBits N)
                  (highBandEtaSpectralRangeBits N)
                  (highBandEtaSpectralPrimitiveCutoff N) *
                  (1 +
                    highBandEtaSpectralPrimitivePhaseErrorBound
                      (highBandEtaSpectralPiBits N)
                      (highBandEtaSpectralRangeBits N)
                      (highBandEtaSpectralPhaseModeCutoff N)) +
                (9 / 4 : ℝ) *
                  highBandEtaSpectralPrimitivePhaseErrorBound
                    (highBandEtaSpectralPiBits N)
                    (highBandEtaSpectralRangeBits N)
                    (highBandEtaSpectralPhaseModeCutoff N)) := by
  obtain ⟨N₀, hN₀, hlegacy⟩ :=
    highBandEtaSpectralKernelTrapezoidScheduledError
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN X hX
  have h := hlegacy N hN X hX
  have e := highBandEtaSpectralKernelTrapezoidValueWithPis_eq
    (highBandEtaSpectralGridExponent N) (highBandEtaSpectralArgumentBits N)
    (highBandEtaSpectralPiBits N) (highBandEtaSpectralRangeBits N)
    (highBandEtaSpectralPrimitiveCutoff N) (highBandEtaSpectralPhaseModeCutoff N)
    (highBandEtaSpectralFrequencyBits N) (highBandKernelDyadicNodeCount (N : ℝ)) X
  have hq : highBandEtaSpectralOutputBits N =
      highBandEtaSpectralPiBits N + highBandEtaSpectralRangeBits N + 2 := rfl
  rw [hq] at h ⊢
  rw [e]
  exact h




end ThreeTen
end DirichletDivisor
