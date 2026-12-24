module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineEPiWorkspaceReduction

@[expose] public section

set_option linter.style.whitespace false

/-
# Reduce the remaining derived rational widths in the low-mode E sum

The pi-reduced E operand sum still mentions widths of rational-constructor
products, Watson's odd-index factor, and the entire-series ratio
denominators.  Each is bounded by a sum of the widths of the original
integer inputs and outer parameters.  This module makes those substitutions
explicit and carries them through the complete schoolbook estimate.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Primitive widths of the raw rational constructor operands -/

/-- Exact primitive-input expression for the raw rho numerator width. -/
def mordellHalflineERhoNumeratorPrimitiveWidthBudget
    (p P : ℕ) (sn : ℤ) (vd : ℕ) : ℕ :=
  (p + 1) + mordellIntBitWidth sn +
    (P + 1) + 2 * mordellNatBitWidth vd

theorem mordellRhoNumeratorBitBudget_eq_primitiveWidth
    (p P : ℕ) (sn : ℤ) (vd : ℕ) :
    mordellRhoNumeratorBitBudget p P sn vd =
      mordellHalflineERhoNumeratorPrimitiveWidthBudget p P sn vd := by
  unfold mordellRhoNumeratorBitBudget
    mordellHalflineERhoNumeratorPrimitiveWidthBudget
  simp only [mordellIntBitWidth_two_pow, mordellIntBitWidth_natCast_eq]

/-- Primitive-input expression bounding the reciprocal-rate numerator. -/
def mordellHalflineERatInvNumeratorPrimitiveWidthBudget
    (p P Q vd : ℕ) : ℕ :=
  (p + 1) + 3 * (Q + 1) + (P + 1) +
    mordellNatBitWidth vd

theorem mordellRatInvNumeratorBitBudget_le_primitiveWidth
    (p P Q vd : ℕ) :
    mordellRatInvNumeratorBitBudget p P Q vd ≤
      mordellHalflineERatInvNumeratorPrimitiveWidthBudget
        p P Q vd := by
  have hroot :=
    mordellIntBitWidth_sqrt2Fx_le_parameterEnvelope Q
  unfold mordellRatInvNumeratorBitBudget
    mordellHalflineERatInvNumeratorPrimitiveWidthBudget
  rw [mordellIntBitWidth_two_pow p,
    mordellIntBitWidth_two_pow P,
    mordellIntBitWidth_natCast_eq vd]
  omega

/-! ## Index and cutoff denominator widths -/

/-- The odd Watson index factor adds at most width(N)+5 bits. -/
theorem mordellWatsonFactorBitBudget_le_primitiveWidth
    (N rhoWidth : ℕ) :
    mordellWatsonFactorBitBudget N rhoWidth ≤
      rhoWidth + mordellNatBitWidth N + 5 := by
  have hindex := mordellNatBitWidth_two_mul_add_one_le N
  unfold mordellWatsonFactorBitBudget
  omega

/-- The even/odd entire-series ratio denominator has at most six
more bits than its truncation index. -/
theorem mordellEntireRatioDenominatorBitBudget_le_primitiveWidth
    (K : ℕ) :
    mordellEntireRatioDenominatorBitBudget K ≤
      mordellNatBitWidth K + 6 := by
  have h2 : mordellNatBitWidth 2 = 2 := by
    norm_num [mordellNatBitWidth]
  have h3 : mordellNatBitWidth 3 = 2 := by
    norm_num [mordellNatBitWidth]
  have hmul := mordellNatBitWidth_mul_le 2 K
  have hadd := mordellNatBitWidth_add_le (2 * K) 3
  unfold mordellEntireRatioDenominatorBitBudget
  omega

/-- The false-selector cutoff width is controlled directly by N and m. -/
theorem mordellFalseSelectorEntireCutoffParameterBound_bitWidth_le
    (N m : ℕ) :
    mordellNatBitWidth
      (mordellFalseSelectorEntireCutoffParameterBound N m) ≤
        mordellNatBitWidth N + mordellNatBitWidth m + 13 := by
  have h2 : mordellNatBitWidth 2 = 2 := by
    norm_num [mordellNatBitWidth]
  have h3 : mordellNatBitWidth 3 = 2 := by
    norm_num [mordellNatBitWidth]
  have h4 : mordellNatBitWidth 4 = 3 := by
    norm_num [mordellNatBitWidth]
  have h4N :
      mordellNatBitWidth (4 * N) ≤
        3 + mordellNatBitWidth N := by
    rw [h4]
    exact mordellNatBitWidth_mul_le 4 N
  have h4N2 :
      mordellNatBitWidth (4 * N + 2) ≤
        mordellNatBitWidth N + 7 := by
    have hadd := mordellNatBitWidth_add_le (4 * N) 2
    omega
  have h8N2 :
      mordellNatBitWidth (8 * (4 * N + 2)) ≤
        mordellNatBitWidth N + 11 := by
    have h8 : mordellNatBitWidth 8 = 4 := by
      norm_num [mordellNatBitWidth]
    have hmul := mordellNatBitWidth_mul_le 8 (4 * N + 2)
    omega
  unfold mordellFalseSelectorEntireCutoffParameterBound
  have hadd :=
    mordellNatBitWidth_add_le (8 * (4 * N + 2)) m
  omega

/-! ## Primitive expression for the complete E operand sum -/

/-- Watson rational-input workspace with the rho numerator written
entirely in primitive input widths. -/
def mordellHalflineEWatsonInputShiftPiPrimitiveWidthBudget
    (p P Q snWidth sdWidth shiftWidth vd : ℕ) (sn : ℤ) : ℕ :=
  mordellHalflineEWorkspacePiParameterWidthSum P +
    mordellHalflineERhoNumeratorPrimitiveWidthBudget p P sn vd +
    (2 + sdWidth +
      mordellHalflineEWorkspacePiParameterWidthSum P +
      2 * shiftWidth) + 2 +
    (p + 1) + 3 * (Q + 1) + (P + 1) +
    mordellNatBitWidth vd +
    (3 + (Q + 1) +
      mordellHalflineEWorkspacePiParameterWidthSum P +
      shiftWidth) + 2 +
    3 * (Q + 1)

/-- Full E operand-sum envelope after eliminating widths of all
derived rational products, index factors, and cutoff denominators. -/
def mordellHalflineEWorkspaceShiftPrimitiveWidthOperandSumBudget
    (p P Q m N snWidth sdWidth : ℕ) (un : ℤ)
    (ud K vd : ℕ) : ℕ :=
  let shiftWidth := mordellHalflineEShiftNumeratorWidthBudget un ud K
  let cutoff := mordellFalseSelectorEntireCutoffParameterBound N m
  1 +
    mordellHalflineEWatsonInputShiftPiPrimitiveWidthBudget
      p P Q snWidth sdWidth shiftWidth vd (0 : ℤ) +
    mordellHalflineEEntireInputShiftPiReducedWidthBudget
      p P shiftWidth vd snWidth sdWidth +
    mordellHalflineSelectorWorkspaceShiftInputWidthSum
      N snWidth sdWidth shiftWidth vd +
    mordellFalseSelectorCutoffWorkspaceExplicitWidthSum
      N snWidth sdWidth vd m +
    mordellHalflineERhoNumeratorPrimitiveWidthBudget
      p P (0 : ℤ) vd +
    (mordellHalflineERhoNumeratorPrimitiveWidthBudget
      p P (0 : ℤ) vd + mordellNatBitWidth N + 5) +
    (p + 1) +
    mordellHalflineERatInvNumeratorPrimitiveWidthBudget p P Q vd +
    mordellNatBitWidth N +
    mordellHalflineEWFxNumeratorShiftPiReducedWidthBudget
      p P shiftWidth sdWidth +
    mordellHalflineEEntireStartShiftWidthBudget
      p shiftWidth sdWidth +
    mordellHalflineEEntireRatioShiftPiReducedWidthBudget
      p P shiftWidth sdWidth +
    (mordellNatBitWidth cutoff + 6) +
    (mordellNatBitWidth N + mordellNatBitWidth m + 13) +
    (p + 2)

/-- The new primitive-width operand sum dominates the pi-reduced sum. -/
theorem mordellHalflineEWorkspaceShiftPiReducedOperandSumBudget_le_primitiveWidth
    (p P Q m N snWidth sdWidth : ℕ) (un : ℤ)
    (ud K vd : ℕ) :
    mordellHalflineEWorkspaceShiftPiReducedOperandSumBudget
      p P Q m N snWidth sdWidth un ud K vd ≤
    mordellHalflineEWorkspaceShiftPrimitiveWidthOperandSumBudget
      p P Q m N snWidth sdWidth un ud K vd := by
  let W := mordellHalflineEShiftNumeratorWidthBudget un ud K
  let cutoff := mordellFalseSelectorEntireCutoffParameterBound N m
  have hWatson :
      mordellHalflineEWatsonInputShiftPiReducedWidthBudget
        p P Q snWidth sdWidth W vd ≤
      mordellHalflineEWatsonInputShiftPiPrimitiveWidthBudget
        p P Q snWidth sdWidth W vd (0 : ℤ) := by
    unfold mordellHalflineEWatsonInputShiftPiReducedWidthBudget
      mordellHalflineEWatsonInputShiftPiPrimitiveWidthBudget
      mordellHalflineERhoNumeratorPrimitiveWidthBudget
    rw [mordellRhoNumeratorBitBudget_eq_primitiveWidth]
  have hRho :
      mordellRhoNumeratorBitBudget p P (0 : ℤ) vd =
        mordellHalflineERhoNumeratorPrimitiveWidthBudget
          p P (0 : ℤ) vd :=
    mordellRhoNumeratorBitBudget_eq_primitiveWidth p P (0 : ℤ) vd
  have hFactor :
      mordellWatsonFactorBitBudget N
          (mordellRhoNumeratorBitBudget p P (0 : ℤ) vd) ≤
        mordellHalflineERhoNumeratorPrimitiveWidthBudget
          p P (0 : ℤ) vd + mordellNatBitWidth N + 5 := by
    rw [hRho]
    exact mordellWatsonFactorBitBudget_le_primitiveWidth N _
  have hRate :=
    mordellRatInvNumeratorBitBudget_le_primitiveWidth p P Q vd
  have hDenom :=
    mordellEntireRatioDenominatorBitBudget_le_primitiveWidth cutoff
  have hCut :=
    mordellFalseSelectorEntireCutoffParameterBound_bitWidth_le N m
  unfold mordellHalflineEWorkspaceShiftPiReducedOperandSumBudget
    mordellHalflineEWorkspaceShiftPrimitiveWidthOperandSumBudget
  dsimp only
  omega

/-! ## Carry the primitive-width expression through the total cost -/

/-- Complete half-line/remainder schoolbook bound with the remaining
derived rational and cutoff widths replaced by primitive widths. -/
theorem mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_primitiveWidthOperandSum
    (Cword p P Q m N snWidth sdWidth : ℕ) (hsd : 0 < sdWidth)
    (un : ℤ) (ud K : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
      Cword p P Q m N snWidth sdWidth un ud K vn vd Jr ≤
      (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2 *
        (mordellHalflineEWorkspaceShiftPrimitiveWidthOperandSumBudget
          p P Q m N snWidth sdWidth un ud K vd + 1) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q snWidth sdWidth vn vd Jr) ^ 2 := by
  let E := mordellHalflineEWorkspaceShiftPiReducedOperandSumBudget
    p P Q m N snWidth sdWidth un ud K vd
  let S := mordellHalflineEWorkspaceShiftPrimitiveWidthOperandSumBudget
    p P Q m N snWidth sdWidth un ud K vd
  let A := (2 * K) * 30000 *
    mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
    Cword * (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2
  let R := mordellRemainderPolynomialOperationEnvelope p P Q Jr *
    Cword * (mordellRemainderFullWorkspaceBitBudget
      p P Q snWidth sdWidth vn vd Jr) ^ 2
  have hES : E ≤ S := by
    exact mordellHalflineEWorkspaceShiftPiReducedOperandSumBudget_le_primitiveWidth
      p P Q m N snWidth sdWidth un ud K vd
  have hE1 : E + 1 ≤ S + 1 := Nat.add_le_add_right hES 1
  have hSq : (E + 1) ^ 2 ≤ (S + 1) ^ 2 :=
    Nat.pow_le_pow_left hE1 2
  have hMul : A * (E + 1) ^ 2 ≤ A * (S + 1) ^ 2 :=
    Nat.mul_le_mul_left A hSq
  have hBase :=
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_piReducedOperandSum
      Cword p P Q m N snWidth sdWidth hsd un ud K vn vd Jr
  calc
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
        Cword p P Q m N snWidth sdWidth un ud K vn vd Jr
      ≤ A * (E + 1) ^ 2 + R := by
        simpa [A, E, R] using hBase
    _ ≤ A * (S + 1) ^ 2 + R :=
      Nat.add_le_add_right hMul R
    _ = (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2 *
        (mordellHalflineEWorkspaceShiftPrimitiveWidthOperandSumBudget
          p P Q m N snWidth sdWidth un ud K vd + 1) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q snWidth sdWidth vn vd Jr) ^ 2 := by
        rfl

end ThreeTen
end DirichletDivisor
