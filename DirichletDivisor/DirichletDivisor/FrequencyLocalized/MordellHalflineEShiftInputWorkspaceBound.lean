module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineEShiftWidthBound

@[expose] public section

set_option linter.style.whitespace false

/-
# Remove the derived shift cap from the complete E operand envelope

The explicit E operand sum still contains the derived shift cap M in the
selector, Watson/entire rational constructors, and entire-series ratio
widths.  This module replaces each such occurrence by the binary-width
bound for the original half-line data (u_n,u_d,K).

The output is a complete E operand-sum bound with no occurrence of M.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Widths of the fixed transcendental constructor outputs -/

/-- The binary width of a natural cast agrees with its natural width. -/
theorem mordellIntBitWidth_natCast_eq (n : ℕ) :
    mordellIntBitWidth (n : ℤ) = mordellNatBitWidth n := by
  simp [mordellIntBitWidth]

/-- The piFx output width is covered by the explicit Machin workspace
parameter envelope. -/
theorem mordellIntBitWidth_piFx_le_parameterEnvelope (P : ℕ) :
    mordellIntBitWidth (piFx P) ≤
      mordellHalflineEWorkspacePiParameterEnvelope P := by
  have hpowBudget :
      mordellPiFxBitBudget P ≠ 0 := by
    unfold mordellPiFxBitBudget mordellPiAtanSumBitBudget
    omega
  have hwidth :
      mordellNatBitWidth (piFx P).natAbs ≤ mordellPiFxBitBudget P :=
    mordellNatBitWidth_le_of_lt_pow hpowBudget (mordellPiFx_fits P)
  exact le_trans hwidth (by
    unfold mordellIntBitWidth mordellHalflineEWorkspacePiParameterEnvelope
    omega)

/-- The sqrt(2) output has at most 3(Q+1) bits. -/
theorem mordellIntBitWidth_sqrt2Fx_le_parameterEnvelope (Q : ℕ) :
    mordellIntBitWidth (sqrt2Fx Q : ℤ) ≤ 3 * (Q + 1) := by
  have hrootBudget :
      mordellSqrt2FxBitBudget Q ≠ 0 := by
    unfold mordellSqrt2FxBitBudget mordellNatMulBitBudget
    omega
  have hwidth :
      mordellNatBitWidth (sqrt2Fx Q) ≤ mordellSqrt2FxBitBudget Q :=
    mordellNatBitWidth_le_of_lt_pow hrootBudget (mordellSqrt2Fx_fits Q)
  have hcast :
      mordellIntBitWidth (sqrt2Fx Q : ℤ) =
        mordellNatBitWidth (sqrt2Fx Q) := by
    simp [mordellIntBitWidth]
  rw [hcast]
  unfold mordellSqrt2FxBitBudget mordellNatMulBitBudget
  omega

/-- A rounded division workspace is bounded by the sum of its two operand
widths plus two guard bits. -/
theorem mordellRdivGWorkspaceBitBudget_le_sum
    (A B : ℕ) :
    mordellRdivGWorkspaceBitBudget A B ≤ A + B + 2 := by
  unfold mordellRdivGWorkspaceBitBudget
  omega

/-! ## Selector width with the shift cap replaced by input widths -/

/-- The selector workspace width expressed in terms of an upper bound for
the bit width of the shifted numerator, rather than its value. -/
def mordellHalflineSelectorWorkspaceShiftInputWidthSum
    (N sn sd shiftWidth vd : ℕ) : ℕ :=
  31 + 3 + 2 +
    mordellNatBitWidth N +
    mordellNatBitWidth sn +
    mordellNatBitWidth sd +
    shiftWidth +
    mordellNatBitWidth vd +
    (3 + mordellNatBitWidth N) +
    (mordellNatBitWidth N + 7) +
    2 * mordellNatBitWidth vd +
    (mordellNatBitWidth N + 7 + 2 * mordellNatBitWidth vd) +
    (mordellNatBitWidth N + 7 +
      2 * mordellNatBitWidth vd + mordellNatBitWidth sn) +
    2 * shiftWidth +
    (2 + 2 * shiftWidth) +
    (2 + 2 * shiftWidth + mordellNatBitWidth sd)

/-- The selector width sum at the actual shift cap is bounded by the
input-width version. -/
theorem mordellHalflineSelectorWorkspaceExplicitWidthSum_le_shiftInput
    (N sn sd : ℕ) (un : ℤ) (ud K vd : ℕ) :
    mordellHalflineSelectorWorkspaceExplicitWidthSum
        N sn sd
        (mordellHalflineShiftNumeratorParameterBound un ud K) vd ≤
      mordellHalflineSelectorWorkspaceShiftInputWidthSum
        N sn sd (mordellHalflineEShiftNumeratorWidthBudget un ud K) vd := by
  have hM :=
    mordellHalflineShiftNumeratorParameterBound_bitWidth_le un ud K
  unfold mordellHalflineSelectorWorkspaceExplicitWidthSum
    mordellHalflineSelectorWorkspaceShiftInputWidthSum
  omega

/-! ## Rational input constructor workspaces -/

/-- Explicit Watson-input workspace sum with all occurrences of the
shifted numerator replaced by its input-width envelope. -/
def mordellHalflineEWatsonInputShiftWidthBudget
    (p P Q sn sd shiftWidth vd : ℕ) : ℕ :=
  mordellHalflineEWorkspacePiParameterEnvelope P +
    mordellRhoNumeratorBitBudget p P (sn : ℤ) vd +
    (2 + mordellNatBitWidth sd +
      mordellHalflineEWorkspacePiParameterEnvelope P +
      2 * shiftWidth) + 2 +
    mordellIntBitWidth (2 ^ p : ℤ) +
    3 * (Q + 1) +
    mordellIntBitWidth (2 ^ P : ℤ) +
    mordellNatBitWidth vd +
    (3 + mordellNatBitWidth (2 ^ Q) +
      mordellHalflineEWorkspacePiParameterEnvelope P +
      shiftWidth) + 2 +
    3 * (Q + 1)

/-- Explicit entire-series wFx numerator width with the shift cap
replaced by its input-width envelope. -/
def mordellHalflineEWFxNumeratorShiftWidthBudget
    (p P shiftWidth sd : ℕ) : ℕ :=
  mordellHalflineEWorkspacePiParameterEnvelope P +
    2 * shiftWidth + mordellNatBitWidth sd +
    mordellIntBitWidth (2 ^ p : ℤ)

/-- Explicit entire-series initial-root workspace using only primitive
input widths. -/
def mordellHalflineEInitialShiftInputSumBudget
    (p shiftWidth vd sn sd : ℕ) : ℕ :=
  mordellHalflineEInitialShiftWidthEnvelope
    p shiftWidth (mordellNatBitWidth vd)
    (mordellNatBitWidth sn) (mordellNatBitWidth sd)

/-- The entire-series initial constructor sum is bounded by the
shift-input version of that sum. -/
theorem mordellHalflineEWorkspaceEntireInitialSumBudget_le_shiftInput
    (p M vd sn sd : ℕ) (shiftWidth : ℕ)
    (hM : mordellNatBitWidth M ≤ shiftWidth) :
    mordellHalflineEWorkspaceEntireInitialSumBudget
        p M vd sn sd ≤
      mordellHalflineEInitialShiftInputSumBudget
        p shiftWidth vd sn sd := by
  have h2 : mordellNatBitWidth 2 = 2 := by
    norm_num [mordellNatBitWidth]
  have h4 : mordellNatBitWidth 4 = 3 := by
    norm_num [mordellNatBitWidth]
  have h4sn :
      mordellNatBitWidth (4 * sn) ≤ 3 + mordellNatBitWidth sn := by
    calc
      mordellNatBitWidth (4 * sn) ≤
          mordellNatBitWidth 4 + mordellNatBitWidth sn :=
        mordellNatBitWidth_mul_le 4 sn
      _ = 3 + mordellNatBitWidth sn := by rw [h4]
  have hMsd :
      mordellNatBitWidth (M * sd) ≤
        shiftWidth + mordellNatBitWidth sd := by
    exact le_trans (mordellNatBitWidth_mul_le M sd)
      (Nat.add_le_add_right hM _)
  have hMsdSq :
      mordellNatBitWidth ((M * sd) ^ 2) ≤
        2 * (shiftWidth + mordellNatBitWidth sd) := by
    exact le_trans (mordellNatBitWidth_sq_le (M * sd))
      (Nat.mul_le_mul_left 2 hMsd)
  have hvdsn :
      mordellNatBitWidth (vd * sn) ≤
        mordellNatBitWidth vd + mordellNatBitWidth sn :=
    mordellNatBitWidth_mul_le vd sn
  have hvdsnSq :
      mordellNatBitWidth ((vd * sn) ^ 2) ≤
        2 * (mordellNatBitWidth vd + mordellNatBitWidth sn) := by
    exact le_trans (mordellNatBitWidth_sq_le (vd * sn))
      (Nat.mul_le_mul_left 2 hvdsn)
  have hoddDivisor :
      mordellNatBitWidth (2 * (vd * sn) ^ 2) ≤
        2 + 2 * (mordellNatBitWidth vd + mordellNatBitWidth sn) := by
    calc
      mordellNatBitWidth (2 * (vd * sn) ^ 2) ≤
          mordellNatBitWidth 2 +
            mordellNatBitWidth ((vd * sn) ^ 2) :=
        mordellNatBitWidth_mul_le 2 ((vd * sn) ^ 2)
      _ ≤ 2 + 2 * (mordellNatBitWidth vd + mordellNatBitWidth sn) := by
        rw [h2]
        exact Nat.add_le_add_left hvdsnSq 2
  have hEven :
      mordellSqrtRatFxWorkspaceBitBudget p sd (4 * sn) ≤
        mordellHalflineEInitialEvenRootShiftWidthBudget
          p (mordellNatBitWidth sn) (mordellNatBitWidth sd) := by
    calc
      _ ≤ (2 * p + 1) +
          mordellNatBitWidth sd * (2 * p + 1) +
          mordellNatBitWidth (4 * sn) :=
        mordellSqrtRatFxWorkspaceBitBudget_le_sum p sd (4 * sn)
      _ ≤ mordellHalflineEInitialEvenRootShiftWidthBudget
          p (mordellNatBitWidth sn) (mordellNatBitWidth sd) := by
        unfold mordellHalflineEInitialEvenRootShiftWidthBudget
        omega
  have hOdd :
      mordellSqrtRatFxWorkspaceBitBudget p ((M * sd) ^ 2)
        (2 * (vd * sn) ^ 2) ≤
        mordellHalflineEInitialOddRootShiftWidthBudget
          p shiftWidth (mordellNatBitWidth vd)
            (mordellNatBitWidth sn) (mordellNatBitWidth sd) := by
    calc
      _ ≤ (2 * p + 1) +
          mordellNatBitWidth ((M * sd) ^ 2) * (2 * p + 1) +
          mordellNatBitWidth (2 * (vd * sn) ^ 2) :=
        mordellSqrtRatFxWorkspaceBitBudget_le_sum
          p ((M * sd) ^ 2) (2 * (vd * sn) ^ 2)
      _ ≤ mordellHalflineEInitialOddRootShiftWidthBudget
          p shiftWidth (mordellNatBitWidth vd)
            (mordellNatBitWidth sn) (mordellNatBitWidth sd) := by
        have hmul := Nat.mul_le_mul_right (2 * p + 1) hMsdSq
        unfold mordellHalflineEInitialOddRootShiftWidthBudget
        omega
  have hMsdRaw :
      mordellNatBitWidth (M * sd) ≤
        shiftWidth + mordellNatBitWidth sd := hMsd
  have hvdsnRaw :
      mordellNatBitWidth (vd * sn) ≤
        mordellNatBitWidth vd + mordellNatBitWidth sn := hvdsn
  have hvdsnSqRaw :
      mordellNatBitWidth ((vd * sn) ^ 2) ≤
        2 * (mordellNatBitWidth vd + mordellNatBitWidth sn) := hvdsnSq
  unfold mordellHalflineEWorkspaceEntireInitialSumBudget
    mordellHalflineEInitialShiftInputSumBudget
  unfold mordellHalflineEInitialShiftWidthEnvelope
  unfold mordellHalflineEInitialEvenRootShiftWidthBudget
    mordellHalflineEInitialOddRootShiftWidthBudget at hEven hOdd
  omega

/-- Entire-series input workspace with all M-dependent widths replaced
by an explicit shift-input sum. -/
def mordellHalflineEEntireInputShiftWidthBudget
    (p P shiftWidth vd sn sd : ℕ) : ℕ :=
  mordellHalflineEWorkspacePiParameterEnvelope P +
    mordellHalflineEWFxNumeratorShiftWidthBudget
      p P shiftWidth sd +
    (mordellIntBitWidth (2 ^ P : ℤ) +
      2 * mordellNatBitWidth vd + mordellNatBitWidth sn) + 2 +
    mordellHalflineEInitialShiftInputSumBudget
      p shiftWidth vd sn sd

/-! ## Pointwise domination of both rational input workspaces -/

/-- The Watson rho denominator width is bounded by the shift-input
envelope. -/
theorem mordellRhoDenominatorBitBudget_le_shiftInput
    (P sd M : ℕ) (shiftWidth : ℕ) (hM : mordellNatBitWidth M ≤ shiftWidth) :
    mordellRhoDenominatorBitBudget P sd (M : ℤ) ≤
      2 + mordellNatBitWidth sd +
        mordellHalflineEWorkspacePiParameterEnvelope P +
        2 * shiftWidth := by
  have hpi := mordellIntBitWidth_piFx_le_parameterEnvelope P
  have hcast := mordellIntBitWidth_natCast_eq M
  have h2 : mordellIntBitWidth (2 : ℤ) = 2 := by
    norm_num [mordellIntBitWidth, mordellNatBitWidth]
  unfold mordellRhoDenominatorBitBudget
  rw [hcast, h2]
  omega

/-- The reciprocal-rate denominator width is bounded by the shift-input
envelope. -/
theorem mordellRatInvDenominatorBitBudget_le_shiftInput
    (P Q M : ℕ) (shiftWidth : ℕ) (hM : mordellNatBitWidth M ≤ shiftWidth) :
    mordellRatInvDenominatorBitBudget P Q (M : ℤ) ≤
      3 + mordellNatBitWidth (2 ^ Q) +
        mordellHalflineEWorkspacePiParameterEnvelope P +
        shiftWidth := by
  have hpi := mordellIntBitWidth_piFx_le_parameterEnvelope P
  have hcast := mordellIntBitWidth_natCast_eq M
  have h4 : mordellIntBitWidth (4 : ℤ) = 3 := by
    norm_num [mordellIntBitWidth, mordellNatBitWidth]
  have hpowQ :
      mordellIntBitWidth (2 ^ Q : ℤ) =
        mordellNatBitWidth (2 ^ Q) :=
    mordellIntBitWidth_natCast_eq (2 ^ Q)
  unfold mordellRatInvDenominatorBitBudget
  rw [hcast, h4, hpowQ]
  omega

/-- The full Watson rational-input constructor sum is bounded by
its explicit shift-input operand sum. -/
theorem mordellHalflineEWorkspaceWatsonInputSumBudget_le_shiftInput
    (p P Q sn sd M vd shiftWidth : ℕ)
    (hM : mordellNatBitWidth M ≤ shiftWidth) :
    mordellHalflineEWorkspaceWatsonInputSumBudget
      p P Q sn sd M vd ≤
    mordellHalflineEWatsonInputShiftWidthBudget
      p P Q sn sd shiftWidth vd := by
  have hpi := mordellPiWorkspaceBitBudget_le_parameterEnvelope P
  have hrhoDen :=
    mordellRhoDenominatorBitBudget_le_shiftInput P sd M shiftWidth hM
  have hrateDen :=
    mordellRatInvDenominatorBitBudget_le_shiftInput P Q M shiftWidth hM
  have hrateNum :
      mordellRatInvNumeratorBitBudget p P Q vd ≤
        mordellIntBitWidth (2 ^ p : ℤ) +
          3 * (Q + 1) +
          mordellIntBitWidth (2 ^ P : ℤ) +
          mordellNatBitWidth vd := by
    have hsqrt := mordellIntBitWidth_sqrt2Fx_le_parameterEnvelope Q
    unfold mordellRatInvNumeratorBitBudget
    have hcast := mordellIntBitWidth_natCast_eq vd
    rw [hcast]
    omega
  have hrhoDiv :=
    mordellRdivGWorkspaceBitBudget_le_sum
      (mordellRhoNumeratorBitBudget p P (sn : ℤ) vd)
      (mordellRhoDenominatorBitBudget P sd (M : ℤ))
  have hrateDiv :=
    mordellRdivGWorkspaceBitBudget_le_sum
      (mordellRatInvNumeratorBitBudget p P Q vd)
      (mordellRatInvDenominatorBitBudget P Q (M : ℤ))
  have hrhoBound :
      mordellRdivGWorkspaceBitBudget
          (mordellRhoNumeratorBitBudget p P (sn : ℤ) vd)
          (mordellRhoDenominatorBitBudget P sd (M : ℤ)) ≤
        mordellRhoNumeratorBitBudget p P (sn : ℤ) vd +
          (2 + mordellNatBitWidth sd +
            mordellHalflineEWorkspacePiParameterEnvelope P +
            2 * shiftWidth) + 2 := by
    calc
      _ ≤ mordellRhoNumeratorBitBudget p P (sn : ℤ) vd +
          mordellRhoDenominatorBitBudget P sd (M : ℤ) + 2 := hrhoDiv
      _ ≤ _ := by omega
  have hrateBound :
      mordellRdivGWorkspaceBitBudget
          (mordellRatInvNumeratorBitBudget p P Q vd)
          (mordellRatInvDenominatorBitBudget P Q (M : ℤ)) ≤
        (mordellIntBitWidth (2 ^ p : ℤ) +
          3 * (Q + 1) + mordellIntBitWidth (2 ^ P : ℤ) +
          mordellNatBitWidth vd) +
        (3 + mordellNatBitWidth (2 ^ Q) +
          mordellHalflineEWorkspacePiParameterEnvelope P +
          shiftWidth) + 2 := by
    calc
      _ ≤ mordellRatInvNumeratorBitBudget p P Q vd +
          mordellRatInvDenominatorBitBudget P Q (M : ℤ) + 2 := hrateDiv
      _ ≤ _ := by omega
  unfold mordellHalflineEWorkspaceWatsonInputSumBudget
    mordellHalflineEWatsonInputShiftWidthBudget
  omega

/-- The entire-series initial workspace sum, including every raw
radicand-product word, is bounded by the shift-input envelope. -/
theorem mordellEntireInitialWorkspaceSum_le_shiftInput
    (p P M vd sn sd shiftWidth : ℕ)
    (hM : mordellNatBitWidth M ≤ shiftWidth) :
    mordellHalflineEWorkspaceEntireInitialSumBudget
      p M vd sn sd ≤
    mordellHalflineEInitialShiftInputSumBudget
      p shiftWidth vd sn sd :=
  mordellHalflineEWorkspaceEntireInitialSumBudget_le_shiftInput
    p M vd sn sd shiftWidth hM

/-- The wFx numerator width is bounded by the shift-input formula. -/
theorem mordellWFxRatNumeratorBitBudget_le_shiftInput
    (p P M sd shiftWidth : ℕ)
    (hM : mordellNatBitWidth M ≤ shiftWidth) :
    mordellWFxRatNumeratorBitBudget p P M sd ≤
      mordellHalflineEWFxNumeratorShiftWidthBudget
        p P shiftWidth sd := by
  have hpi := mordellIntBitWidth_piFx_le_parameterEnvelope P
  have hcast := mordellIntBitWidth_natCast_eq M
  have hsd := mordellIntBitWidth_natCast_eq sd
  unfold mordellWFxRatNumeratorBitBudget
    mordellHalflineEWFxNumeratorShiftWidthBudget
  rw [hcast, hsd]
  omega

/-- The full entire-series rational-input constructor sum is
bounded by its explicit shift-input operand sum. -/
theorem mordellHalflineEWorkspaceEntireInputSumBudget_le_shiftInput
    (p P M vd sn sd shiftWidth : ℕ)
    (hM : mordellNatBitWidth M ≤ shiftWidth) :
    mordellHalflineEWorkspaceEntireInputSumBudget
      p P M vd sn sd ≤
    mordellHalflineEEntireInputShiftWidthBudget
      p P shiftWidth vd sn sd := by
  have hpi := mordellPiWorkspaceBitBudget_le_parameterEnvelope P
  have hnum :=
    mordellWFxRatNumeratorBitBudget_le_shiftInput p P M sd shiftWidth hM
  have hden :
      mordellWFxRatDenominatorBitBudget P vd sn ≤
        mordellIntBitWidth (2 ^ P : ℤ) +
          2 * mordellNatBitWidth vd + mordellNatBitWidth sn := by
    have hcastV := mordellIntBitWidth_natCast_eq vd
    have hcastS := mordellIntBitWidth_natCast_eq sn
    unfold mordellWFxRatDenominatorBitBudget
    rw [hcastV, hcastS]
    omega
  have hdiv :=
    mordellRdivGWorkspaceBitBudget_le_sum
      (mordellWFxRatNumeratorBitBudget p P M sd)
      (mordellWFxRatDenominatorBitBudget P vd sn)
  have hdivBound :
      mordellRdivGWorkspaceBitBudget
          (mordellWFxRatNumeratorBitBudget p P M sd)
          (mordellWFxRatDenominatorBitBudget P vd sn) ≤
        mordellHalflineEWFxNumeratorShiftWidthBudget
          p P shiftWidth sd +
        (mordellIntBitWidth (2 ^ P : ℤ) +
          2 * mordellNatBitWidth vd + mordellNatBitWidth sn) + 2 := by
    calc
      _ ≤ mordellWFxRatNumeratorBitBudget p P M sd +
          mordellWFxRatDenominatorBitBudget P vd sn + 2 := hdiv
      _ ≤ _ := by omega
  have hinitSum :=
    mordellEntireInitialWorkspaceSum_le_shiftInput
      p P M vd sn sd shiftWidth hM
  unfold mordellHalflineEWorkspaceEntireInputSumBudget
    mordellHalflineEEntireInputShiftWidthBudget
  omega

/-! ## Remove the shift cap from every term in the E operand sum -/

/-- The entire-series initial *output* coordinate width is bounded by
the same shift-input widths. -/
def mordellHalflineEEntireStartShiftWidthBudget
    (p shiftWidth sdWidth : ℕ) : ℕ :=
  (2 * p + 1) + sdWidth +
    (2 * p + 1) + 2 * (shiftWidth + sdWidth)

/-- The entire-series ratio width is bounded by the shifted wFx
numerator width plus the constant odd-index factor. -/
def mordellHalflineEEntireRatioShiftWidthBudget
    (p P shiftWidth sdWidth : ℕ) : ℕ :=
  mordellHalflineEWFxNumeratorShiftWidthBudget
    p P shiftWidth sdWidth + 2

/-- Full E operand-sum budget expressed only through outer parameters,
original rational-input widths, and the shift-cap input-width bound.
There is no derived shift-cap value M in this definition. -/
def mordellHalflineEWorkspaceShiftInputOperandSumBudget
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K vd : ℕ) : ℕ :=
  let shiftWidth := mordellHalflineEShiftNumeratorWidthBudget un ud K
  1 +
    mordellHalflineEWatsonInputShiftWidthBudget
      p P Q sn sd shiftWidth vd +
    mordellHalflineEEntireInputShiftWidthBudget
      p P shiftWidth vd sn sd +
    mordellHalflineSelectorWorkspaceShiftInputWidthSum
      N sn sd shiftWidth vd +
    mordellFalseSelectorCutoffWorkspaceExplicitWidthSum N sn sd vd m +
    mordellRhoNumeratorBitBudget p P (sn : ℤ) vd +
    mordellWatsonFactorBitBudget N
      (mordellRhoNumeratorBitBudget p P (sn : ℤ) vd) +
    mordellIntBitWidth (2 ^ p : ℤ) +
    (mordellIntBitWidth (2 ^ p : ℤ) +
      3 * (Q + 1) + mordellIntBitWidth (2 ^ P : ℤ) +
      mordellNatBitWidth vd) +
    mordellNatBitWidth N +
    mordellHalflineEWFxNumeratorShiftWidthBudget
      p P shiftWidth sd +
    mordellHalflineEEntireStartShiftWidthBudget
      p shiftWidth (mordellNatBitWidth sd) +
    mordellHalflineEEntireRatioShiftWidthBudget
      p P shiftWidth sd +
    mordellEntireRatioDenominatorBitBudget
      (mordellFalseSelectorEntireCutoffParameterBound N m) +
    mordellNatBitWidth
      (mordellFalseSelectorEntireCutoffParameterBound N m) +
    mordellIntBitWidth (2 ^ (p + 1) : ℤ)

/-- The old selector/cutoff-reduced E operand sum at M is dominated by
the new shift-input-only operand sum. -/
theorem mordellHalflineEWorkspaceSelectorCutoffReducedOperandSumBudget_le_shiftInput
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K vd : ℕ) :
    mordellHalflineEWorkspaceSelectorCutoffReducedOperandSumBudget
      p P Q m N sn sd
      (mordellHalflineShiftNumeratorParameterBound un ud K) vd ≤
    mordellHalflineEWorkspaceShiftInputOperandSumBudget
      p P Q m N sn sd un ud K vd := by
  let M := mordellHalflineShiftNumeratorParameterBound un ud K
  let shiftWidth := mordellHalflineEShiftNumeratorWidthBudget un ud K
  have hM : mordellNatBitWidth M ≤ shiftWidth := by
    exact mordellHalflineShiftNumeratorParameterBound_bitWidth_le un ud K
  have hWatson :=
    mordellHalflineEWorkspaceWatsonInputSumBudget_le_shiftInput
      p P Q sn sd M vd shiftWidth hM
  have hEntire :=
    mordellHalflineEWorkspaceEntireInputSumBudget_le_shiftInput
      p P M vd sn sd shiftWidth hM
  have hSelector :=
    mordellHalflineSelectorWorkspaceExplicitWidthSum_le_shiftInput
      N sn sd un ud K vd
  have hRatNum :
      mordellRatInvNumeratorBitBudget p P Q vd ≤
        mordellIntBitWidth (2 ^ p : ℤ) +
          3 * (Q + 1) + mordellIntBitWidth (2 ^ P : ℤ) +
          mordellNatBitWidth vd := by
    have hsqrt := mordellIntBitWidth_sqrt2Fx_le_parameterEnvelope Q
    have hcast := mordellIntBitWidth_natCast_eq vd
    unfold mordellRatInvNumeratorBitBudget
    rw [hcast]
    omega
  have hWFx :=
    mordellWFxRatNumeratorBitBudget_le_shiftInput p P M sd shiftWidth hM
  have hStart :
      mordellEntireStartBitBudget p M sd ≤
        mordellHalflineEEntireStartShiftWidthBudget
          p shiftWidth (mordellNatBitWidth sd) := by
    have hMsd :=
      mordellHalflineShiftNumeratorMulSd_bitWidth_le un ud K sd
    have hMsd' :
        mordellNatBitWidth (M * sd) ≤
          shiftWidth + mordellNatBitWidth sd := by
      exact hMsd
    have hMsdSq :=
      mordellHalflineShiftNumeratorSqMulSd_bitWidth_le un ud K sd
    unfold mordellEntireStartBitBudget
      mordellSqrtRatFxBitBudget mordellNatMulBitBudget
      mordellHalflineEEntireStartShiftWidthBudget
    have hsdCast := mordellIntBitWidth_natCast_eq sd
    rw [hsdCast]
    omega
  have hRatio :
      mordellEntireRatioBitBudget p P M vd sn sd ≤
        mordellHalflineEEntireRatioShiftWidthBudget
          p P shiftWidth sd := by
    have h2 : mordellIntBitWidth (2 : ℤ) = 2 := by
      norm_num [mordellIntBitWidth, mordellNatBitWidth]
    unfold mordellEntireRatioBitBudget
      mordellHalflineEEntireRatioShiftWidthBudget
    rw [h2]
    exact Nat.add_le_add_right hWFx _
  unfold mordellHalflineEWorkspaceSelectorCutoffReducedOperandSumBudget
    mordellHalflineEWorkspaceShiftInputOperandSumBudget
  dsimp [M, shiftWidth]
  omega

/-- The complete half-line/remainder schoolbook estimate with every
E-side M-dependent operand width replaced by original shift-input
bit widths. -/
theorem mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_shiftInputOperandSum
    (Cword p P Q m N sn sd : ℕ) (hsd : 0 < sd)
    (un : ℤ) (ud K : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
      Cword p P Q m N sn sd un ud K vn vd Jr ≤
      (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2 *
        (mordellHalflineEWorkspaceShiftInputOperandSumBudget
          p P Q m N sn sd un ud K (2 * ud) + 1) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
  let M := mordellHalflineShiftNumeratorParameterBound un ud K
  let E := mordellHalflineEWorkspaceSelectorCutoffReducedOperandSumBudget
    p P Q m N sn sd M (2 * ud)
  let S := mordellHalflineEWorkspaceShiftInputOperandSumBudget
    p P Q m N sn sd un ud K (2 * ud)
  let A := (2 * K) * 30000 *
    mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
    Cword * (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2
  let R := mordellRemainderPolynomialOperationEnvelope p P Q Jr *
    Cword * (mordellRemainderFullWorkspaceBitBudget
      p P Q sn sd vn vd Jr) ^ 2
  have hES :
      E ≤ S := by
    exact mordellHalflineEWorkspaceSelectorCutoffReducedOperandSumBudget_le_shiftInput
      p P Q m N sn sd un ud K (2 * ud)
  have hE1 : E + 1 ≤ S + 1 := Nat.add_le_add_right hES 1
  have hSq : (E + 1) ^ 2 ≤ (S + 1) ^ 2 :=
    Nat.pow_le_pow_left hE1 2
  have hMul : A * (E + 1) ^ 2 ≤ A * (S + 1) ^ 2 :=
    Nat.mul_le_mul_left A hSq
  have hBase :=
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_selectorCutoffReducedOperandSum
      Cword p P Q m N sn sd hsd un ud K vn vd Jr
  calc
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
        Cword p P Q m N sn sd un ud K vn vd Jr
      ≤ A * (E + 1) ^ 2 + R := by
        simpa [A, E, M, R] using hBase
    _ ≤ A * (S + 1) ^ 2 + R :=
      Nat.add_le_add_right hMul R
    _ = (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellHalflineEWorkspaceShiftInputOperandSumBudget
          p P Q m N sn sd un ud K (2 * ud) + 1) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
        rfl

end ThreeTen
end DirichletDivisor
