module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineEPowerWidthReduction

@[expose] public section

set_option linter.style.whitespace false

/-
# Propagate the reduced Machin-pi workspace through the complete E envelope

The power-reduced E operand sum still repeats the general Machin-pi
workspace envelope.  Its sharper form is
  20*(P+1) + 2*bitWidth(P) + 5.
This module substitutes that bound at every use: both rational input
branches, the wFx numerator, and the entire-series ratio width.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Pi-reduced rational input workspaces -/

/-- Watson rational-input workspace with the reduced Machin-pi
parameter width substituted at all three occurrences. -/
def mordellHalflineEWatsonInputShiftPiReducedWidthBudget
    (p P Q sn sd shiftWidth vd : ℕ) : ℕ :=
  mordellHalflineEWorkspacePiParameterWidthSum P +
    mordellRhoNumeratorBitBudget p P (sn : ℤ) vd +
    (2 + mordellNatBitWidth sd +
      mordellHalflineEWorkspacePiParameterWidthSum P +
      2 * shiftWidth) + 2 +
    (p + 1) +
    3 * (Q + 1) +
    (P + 1) +
    mordellNatBitWidth vd +
    (3 + (Q + 1) +
      mordellHalflineEWorkspacePiParameterWidthSum P +
      shiftWidth) + 2 +
    3 * (Q + 1)

/-- Entire-series wFx numerator width with the reduced Machin-pi
workspace substituted. -/
def mordellHalflineEWFxNumeratorShiftPiReducedWidthBudget
    (p P shiftWidth sd : ℕ) : ℕ :=
  mordellHalflineEWorkspacePiParameterWidthSum P +
    2 * shiftWidth + mordellNatBitWidth sd + (p + 1)

/-- Entire-series rational input workspace with every Machin-pi
workspace occurrence reduced. -/
def mordellHalflineEEntireInputShiftPiReducedWidthBudget
    (p P shiftWidth vd sn sd : ℕ) : ℕ :=
  mordellHalflineEWorkspacePiParameterWidthSum P +
    mordellHalflineEWFxNumeratorShiftPiReducedWidthBudget
      p P shiftWidth sd +
    ((P + 1) +
      2 * mordellNatBitWidth vd + mordellNatBitWidth sn) + 2 +
    mordellHalflineEInitialShiftInputSumBudget
      p shiftWidth vd sn sd

/-- The entire-series ratio coordinate inherits the pi-reduced wFx
numerator width. -/
def mordellHalflineEEntireRatioShiftPiReducedWidthBudget
    (p P shiftWidth sdWidth : ℕ) : ℕ :=
  mordellHalflineEWFxNumeratorShiftPiReducedWidthBudget
    p P shiftWidth sdWidth + 2

/-! ## Pointwise comparison with the power-reduced envelopes -/

/-- Reduced Machin-pi substitution decreases the Watson input envelope. -/
theorem mordellHalflineEWatsonInputShiftPowerWidthBudget_le_piReduced
    (p P Q sn sd shiftWidth vd : ℕ) :
    mordellHalflineEWatsonInputShiftPowerWidthBudget
        p P Q sn sd shiftWidth vd ≤
      mordellHalflineEWatsonInputShiftPiReducedWidthBudget
        p P Q sn sd shiftWidth vd := by
  have hPi :=
    mordellHalflineEWorkspacePiParameterEnvelope_le_widthSum P
  unfold mordellHalflineEWatsonInputShiftPowerWidthBudget
    mordellHalflineEWatsonInputShiftPiReducedWidthBudget
  omega

/-- Reduced Machin-pi substitution decreases the wFx numerator width. -/
theorem mordellHalflineEWFxNumeratorShiftPowerWidthBudget_le_piReduced
    (p P shiftWidth sd : ℕ) :
    mordellHalflineEWFxNumeratorShiftPowerWidthBudget
        p P shiftWidth sd ≤
      mordellHalflineEWFxNumeratorShiftPiReducedWidthBudget
        p P shiftWidth sd := by
  have hPi :=
    mordellHalflineEWorkspacePiParameterEnvelope_le_widthSum P
  unfold mordellHalflineEWFxNumeratorShiftPowerWidthBudget
    mordellHalflineEWFxNumeratorShiftPiReducedWidthBudget
  omega

/-- Reduced Machin-pi substitution decreases the entire-series input
workspace, including its wFx division numerator. -/
theorem mordellHalflineEEntireInputShiftPowerWidthBudget_le_piReduced
    (p P shiftWidth vd sn sd : ℕ) :
    mordellHalflineEEntireInputShiftPowerWidthBudget
        p P shiftWidth vd sn sd ≤
      mordellHalflineEEntireInputShiftPiReducedWidthBudget
        p P shiftWidth vd sn sd := by
  have hPi :=
    mordellHalflineEWorkspacePiParameterEnvelope_le_widthSum P
  have hWFx :=
    mordellHalflineEWFxNumeratorShiftPowerWidthBudget_le_piReduced
      p P shiftWidth sd
  unfold mordellHalflineEEntireInputShiftPowerWidthBudget
    mordellHalflineEEntireInputShiftPiReducedWidthBudget
  omega

/-- Reduced Machin-pi substitution decreases the entire-series ratio
coordinate width. -/
theorem mordellHalflineEEntireRatioShiftPowerWidthBudget_le_piReduced
    (p P shiftWidth sdWidth : ℕ) :
    mordellHalflineEEntireRatioShiftWidthBudget
        p P shiftWidth sdWidth ≤
      mordellHalflineEEntireRatioShiftPiReducedWidthBudget
        p P shiftWidth sdWidth := by
  have hWFx :=
    mordellHalflineEWFxNumeratorShiftPowerWidthBudget_le_piReduced
      p P shiftWidth sdWidth
  unfold mordellHalflineEWFxNumeratorShiftPowerWidthBudget at hWFx
  unfold mordellHalflineEEntireRatioShiftWidthBudget
    mordellHalflineEEntireRatioShiftPiReducedWidthBudget
    mordellHalflineEWFxNumeratorShiftWidthBudget
  have hpow := mordellIntBitWidth_two_pow p
  omega

/-! ## The complete pi-reduced E operand sum -/

/-- Full E operand-sum envelope with all fixed power widths and every
Machin-pi workspace occurrence reduced to primitive parameters. -/
def mordellHalflineEWorkspaceShiftPiReducedOperandSumBudget
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K vd : ℕ) : ℕ :=
  let shiftWidth := mordellHalflineEShiftNumeratorWidthBudget un ud K
  1 +
    mordellHalflineEWatsonInputShiftPiReducedWidthBudget
      p P Q sn sd shiftWidth vd +
    mordellHalflineEEntireInputShiftPiReducedWidthBudget
      p P shiftWidth vd sn sd +
    mordellHalflineSelectorWorkspaceShiftInputWidthSum
      N sn sd shiftWidth vd +
    mordellFalseSelectorCutoffWorkspaceExplicitWidthSum N sn sd vd m +
    mordellRhoNumeratorBitBudget p P (sn : ℤ) vd +
    mordellWatsonFactorBitBudget N
      (mordellRhoNumeratorBitBudget p P (sn : ℤ) vd) +
    (p + 1) +
    ((p + 1) + 3 * (Q + 1) + (P + 1) +
      mordellNatBitWidth vd) +
    mordellNatBitWidth N +
    mordellHalflineEWFxNumeratorShiftPiReducedWidthBudget
      p P shiftWidth sd +
    mordellHalflineEEntireStartShiftWidthBudget
      p shiftWidth (mordellNatBitWidth sd) +
    mordellHalflineEEntireRatioShiftPiReducedWidthBudget
      p P shiftWidth sd +
    mordellEntireRatioDenominatorBitBudget
      (mordellFalseSelectorEntireCutoffParameterBound N m) +
    mordellNatBitWidth
      (mordellFalseSelectorEntireCutoffParameterBound N m) +
    (p + 2)

/-- The complete pi-reduced E sum is no larger than the previous
power-reduced sum. -/
theorem mordellHalflineEWorkspaceShiftPowerReducedOperandSumBudget_le_piReduced
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K vd : ℕ) :
    mordellHalflineEWorkspaceShiftPowerReducedOperandSumBudget
        p P Q m N sn sd un ud K vd ≤
      mordellHalflineEWorkspaceShiftPiReducedOperandSumBudget
        p P Q m N sn sd un ud K vd := by
  have hWatson :=
    mordellHalflineEWatsonInputShiftPowerWidthBudget_le_piReduced
      p P Q sn sd (mordellHalflineEShiftNumeratorWidthBudget un ud K) vd
  have hEntire :=
    mordellHalflineEEntireInputShiftPowerWidthBudget_le_piReduced
      p P (mordellHalflineEShiftNumeratorWidthBudget un ud K) vd sn sd
  have hWFx :=
    mordellHalflineEWFxNumeratorShiftPowerWidthBudget_le_piReduced
      p P (mordellHalflineEShiftNumeratorWidthBudget un ud K) sd
  have hRatio :=
    mordellHalflineEEntireRatioShiftPowerWidthBudget_le_piReduced
      p P (mordellHalflineEShiftNumeratorWidthBudget un ud K) sd
  unfold mordellHalflineEWorkspaceShiftPowerReducedOperandSumBudget
    mordellHalflineEWorkspaceShiftPiReducedOperandSumBudget
  dsimp only
  omega

/-! ## Propagate the stronger operand sum into the complete cost -/

/-- Complete half-line/remainder schoolbook bound with all E-side
power-of-two and Machin-pi workspace widths reduced. -/
theorem mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_piReducedOperandSum
    (Cword p P Q m N sn sd : ℕ) (hsd : 0 < sd)
    (un : ℤ) (ud K : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
      Cword p P Q m N sn sd un ud K vn vd Jr ≤
      (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2 *
        (mordellHalflineEWorkspaceShiftPiReducedOperandSumBudget
          p P Q m N sn sd un ud K (2 * ud) + 1) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
  let E := mordellHalflineEWorkspaceShiftPowerReducedOperandSumBudget
    p P Q m N sn sd un ud K (2 * ud)
  let S := mordellHalflineEWorkspaceShiftPiReducedOperandSumBudget
    p P Q m N sn sd un ud K (2 * ud)
  let A := (2 * K) * 30000 *
    mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
    Cword * (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2
  let R := mordellRemainderPolynomialOperationEnvelope p P Q Jr *
    Cword * (mordellRemainderFullWorkspaceBitBudget
      p P Q sn sd vn vd Jr) ^ 2
  have hES : E ≤ S := by
    exact mordellHalflineEWorkspaceShiftPowerReducedOperandSumBudget_le_piReduced
      p P Q m N sn sd un ud K (2 * ud)
  have hE1 : E + 1 ≤ S + 1 := Nat.add_le_add_right hES 1
  have hSq : (E + 1) ^ 2 ≤ (S + 1) ^ 2 :=
    Nat.pow_le_pow_left hE1 2
  have hMul : A * (E + 1) ^ 2 ≤ A * (S + 1) ^ 2 :=
    Nat.mul_le_mul_left A hSq
  have hBase :=
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_powerReducedOperandSum
      Cword p P Q m N sn sd hsd un ud K vn vd Jr
  calc
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
        Cword p P Q m N sn sd un ud K vn vd Jr
      ≤ A * (E + 1) ^ 2 + R := by
        simpa [A, E, R] using hBase
    _ ≤ A * (S + 1) ^ 2 + R :=
      Nat.add_le_add_right hMul R
    _ = (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2 *
        (mordellHalflineEWorkspaceShiftPiReducedOperandSumBudget
          p P Q m N sn sd un ud K (2 * ud) + 1) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
        rfl

end ThreeTen
end DirichletDivisor
