module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineEShiftInputWorkspaceBound

@[expose] public section

set_option linter.style.whitespace false

/-
# Exact power-of-two widths in the low-mode E operand envelope

The shift-input E envelope still writes several fixed integer and natural
operands as bitWidth(2^k).  These widths are exactly k+1.  This module
normalizes those terms and propagates the resulting expression through the
complete half-line/remainder schoolbook estimate.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Exact widths of powers of two -/

/-- A natural power of two has exactly one more bit than its exponent. -/
theorem mordellNatBitWidth_two_pow (k : ℕ) :
    mordellNatBitWidth (2 ^ k) = k + 1 := by
  unfold mordellNatBitWidth
  rw [Nat.log_pow (by norm_num : 1 < 2) k]

/-- The same exact formula holds for the corresponding integer power. -/
theorem mordellIntBitWidth_two_pow (k : ℕ) :
    mordellIntBitWidth (2 ^ k : ℤ) = k + 1 := by
  have hc : ((2 : ℤ) ^ k) = (((2 ^ k : ℕ) : ℤ)) := by push_cast; ring
  rw [hc, mordellIntBitWidth_natCast_eq (2 ^ k)]
  exact mordellNatBitWidth_two_pow k

/-! ## A smaller form of the Machin-pi parameter envelope -/

/-- The width of 2P+1 is controlled by the width of P plus a constant. -/
theorem mordellNatBitWidth_two_mul_add_one_le (P : ℕ) :
    mordellNatBitWidth (2 * P + 1) ≤
      mordellNatBitWidth P + 5 := by
  have h2 : mordellNatBitWidth 2 = 2 := by
    norm_num [mordellNatBitWidth]
  have h1 : mordellNatBitWidth 1 = 1 := by
    norm_num [mordellNatBitWidth]
  calc
    mordellNatBitWidth (2 * P + 1) ≤
        mordellNatBitWidth (2 * P) +
          mordellNatBitWidth 1 + 2 :=
      mordellNatBitWidth_add_le (2 * P) 1
    _ ≤ mordellNatBitWidth 2 +
        mordellNatBitWidth P + 1 + 2 := by
      have hmul := mordellNatBitWidth_mul_le 2 P
      omega
    _ = mordellNatBitWidth P + 5 := by
      omega

/-- Machin-pi constructor workspace with its derived 2P+1 width removed. -/
def mordellHalflineEWorkspacePiParameterWidthSum (P : ℕ) : ℕ :=
  20 * (P + 1) + 2 * mordellNatBitWidth P + 5

theorem mordellHalflineEWorkspacePiParameterEnvelope_le_widthSum
    (P : ℕ) :
    mordellHalflineEWorkspacePiParameterEnvelope P ≤
      mordellHalflineEWorkspacePiParameterWidthSum P := by
  unfold mordellHalflineEWorkspacePiParameterEnvelope
    mordellHalflineEWorkspacePiParameterWidthSum
  have h := mordellNatBitWidth_two_mul_add_one_le P
  omega

/-! ## Replace every fixed power width in the E operand sum -/

/-- Watson input workspace with all powers-of-two widths replaced by
their exact exponent-plus-one values. -/
def mordellHalflineEWatsonInputShiftPowerWidthBudget
    (p P Q sn sd shiftWidth vd : ℕ) : ℕ :=
  mordellHalflineEWorkspacePiParameterEnvelope P +
    mordellRhoNumeratorBitBudget p P (sn : ℤ) vd +
    (2 + mordellNatBitWidth sd +
      mordellHalflineEWorkspacePiParameterEnvelope P +
      2 * shiftWidth) + 2 +
    (p + 1) +
    3 * (Q + 1) +
    (P + 1) +
    mordellNatBitWidth vd +
    (3 + (Q + 1) +
      mordellHalflineEWorkspacePiParameterEnvelope P +
      shiftWidth) + 2 +
    3 * (Q + 1)

/-- Entire-series wFx numerator width with the fixed power width reduced. -/
def mordellHalflineEWFxNumeratorShiftPowerWidthBudget
    (p P shiftWidth sd : ℕ) : ℕ :=
  mordellHalflineEWorkspacePiParameterEnvelope P +
    2 * shiftWidth + mordellNatBitWidth sd + (p + 1)

/-- Entire-series input workspace with every fixed power width reduced. -/
def mordellHalflineEEntireInputShiftPowerWidthBudget
    (p P shiftWidth vd sn sd : ℕ) : ℕ :=
  mordellHalflineEWorkspacePiParameterEnvelope P +
    mordellHalflineEWFxNumeratorShiftPowerWidthBudget
      p P shiftWidth sd +
    ((P + 1) +
      2 * mordellNatBitWidth vd + mordellNatBitWidth sn) + 2 +
    mordellHalflineEInitialShiftInputSumBudget
      p shiftWidth vd sn sd

/-- Full E operand-sum envelope with each power-of-two bit width
replaced by its exact affine expression. -/
def mordellHalflineEWorkspaceShiftPowerReducedOperandSumBudget
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K vd : ℕ) : ℕ :=
  let shiftWidth := mordellHalflineEShiftNumeratorWidthBudget un ud K
  1 +
    mordellHalflineEWatsonInputShiftPowerWidthBudget
      p P Q sn sd shiftWidth vd +
    mordellHalflineEEntireInputShiftPowerWidthBudget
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
    mordellHalflineEWFxNumeratorShiftPowerWidthBudget
      p P shiftWidth sd +
    mordellHalflineEEntireStartShiftWidthBudget
      p shiftWidth (mordellNatBitWidth sd) +
    mordellHalflineEEntireRatioShiftWidthBudget
      p P shiftWidth sd +
    mordellEntireRatioDenominatorBitBudget
      (mordellFalseSelectorEntireCutoffParameterBound N m) +
    mordellNatBitWidth
      (mordellFalseSelectorEntireCutoffParameterBound N m) +
    (p + 2)

/-- The power-reduced expression is exactly the old shift-input
expression; no inequality slack is introduced by this normalization. -/
theorem mordellHalflineEWorkspaceShiftInputOperandSumBudget_eq_powerReduced
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K vd : ℕ) :
    mordellHalflineEWorkspaceShiftInputOperandSumBudget
        p P Q m N sn sd un ud K vd =
      mordellHalflineEWorkspaceShiftPowerReducedOperandSumBudget
        p P Q m N sn sd un ud K vd := by
  unfold mordellHalflineEWorkspaceShiftInputOperandSumBudget
    mordellHalflineEWorkspaceShiftPowerReducedOperandSumBudget
    mordellHalflineEWatsonInputShiftWidthBudget
    mordellHalflineEEntireInputShiftWidthBudget
    mordellHalflineEWFxNumeratorShiftWidthBudget
    mordellHalflineEWatsonInputShiftPowerWidthBudget
    mordellHalflineEEntireInputShiftPowerWidthBudget
    mordellHalflineEWFxNumeratorShiftPowerWidthBudget
  simp only [mordellIntBitWidth_two_pow, mordellNatBitWidth_two_pow]
  omega

/-! ## Propagate the normalized widths to the total schoolbook estimate -/

/-- Complete half-line/remainder schoolbook bound with all E-side
power-of-two operand widths written as exponent-plus-one. -/
theorem mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_powerReducedOperandSum
    (Cword p P Q m N sn sd : ℕ) (hsd : 0 < sd)
    (un : ℤ) (ud K : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
      Cword p P Q m N sn sd un ud K vn vd Jr ≤
      (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2 *
        (mordellHalflineEWorkspaceShiftPowerReducedOperandSumBudget
          p P Q m N sn sd un ud K (2 * ud) + 1) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
  have h :=
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_shiftInputOperandSum
      Cword p P Q m N sn sd hsd un ud K vn vd Jr
  rw [mordellHalflineEWorkspaceShiftInputOperandSumBudget_eq_powerReduced
    p P Q m N sn sd un ud K (2 * ud)] at h
  exact h

end ThreeTen
end DirichletDivisor
