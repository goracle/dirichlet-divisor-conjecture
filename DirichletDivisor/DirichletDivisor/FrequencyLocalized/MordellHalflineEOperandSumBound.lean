module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineEWorkspaceLinearBound

@[expose] public section

set_option linter.style.whitespace false

/-
# Explicit sum envelope for the low-mode E operand widths

The linear workspace theorem isolates one base operand width B_E.  This
module opens the remaining constructor maxima and bounds the Machin-pi
and sqrt(2) input workspaces by transparent parameter expressions.  The
result is a sum envelope for B_E which can be estimated term-by-term in
the chosen low-mode parameter schedule.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- A linear-in-P envelope for every intermediate in the literal
Machin-pi constructor.  The two remaining logarithms are the widths of
the natural inputs P and 2P+1. -/
def mordellHalflineEWorkspacePiParameterEnvelope (P : ℕ) : ℕ :=
  20 * (P + 1) +
    mordellNatBitWidth (2 * P + 1) +
    mordellNatBitWidth P

theorem mordellPiWorkspaceBitBudget_le_parameterEnvelope (P : ℕ) :
    mordellPiWorkspaceBitBudget P ≤
      mordellHalflineEWorkspacePiParameterEnvelope P := by
  have h239 : mordellNatBitWidth 239 = 8 := by
    norm_num [mordellNatBitWidth]
  have hpow :
      mordellNatBitWidth 239 * (2 * P + 1) ≤
        mordellHalflineEWorkspacePiParameterEnvelope P := by
    rw [h239]
    unfold mordellHalflineEWorkspacePiParameterEnvelope
    omega
  have hden :
      mordellPiAtanDenominatorBitBudget P ≤
        mordellHalflineEWorkspacePiParameterEnvelope P := by
    unfold mordellPiAtanDenominatorBitBudget
    rw [h239]
    unfold mordellHalflineEWorkspacePiParameterEnvelope
    omega
  have hsum :
      mordellPiAtanSumBitBudget P ≤
        mordellHalflineEWorkspacePiParameterEnvelope P := by
    unfold mordellPiAtanSumBitBudget
    unfold mordellHalflineEWorkspacePiParameterEnvelope
    omega
  have hfx0 :
      max (5 + (P + 2 + mordellNatBitWidth P))
          (3 + (P + 2 + mordellNatBitWidth P)) ≤
        P + 7 + mordellNatBitWidth P := by
    apply max_le <;> omega
  have hfx :
      mordellPiFxBitBudget P ≤
        mordellHalflineEWorkspacePiParameterEnvelope P := by
    unfold mordellPiFxBitBudget mordellPiAtanSumBitBudget
    change
      max (5 + (P + 2 + mordellNatBitWidth P))
          (3 + (P + 2 + mordellNatBitWidth P)) + 1 ≤
        mordellHalflineEWorkspacePiParameterEnvelope P
    calc
      _ ≤ P + 7 + mordellNatBitWidth P + 1 :=
        Nat.add_le_add_right hfx0 1
      _ ≤ mordellHalflineEWorkspacePiParameterEnvelope P := by
        unfold mordellHalflineEWorkspacePiParameterEnvelope
        omega
  unfold mordellPiWorkspaceBitBudget
  exact max_le (by
      unfold mordellHalflineEWorkspacePiParameterEnvelope
      omega)
    (max_le (by
        unfold mordellHalflineEWorkspacePiParameterEnvelope
        omega)
      (max_le hpow
        (max_le hden
          (max_le (by
              unfold mordellHalflineEWorkspacePiParameterEnvelope
              omega)
            (max_le hsum hfx)))))

/-- The literal sqrt(2) constructor workspace is at most 2Q+3 bits. -/
theorem mordellSqrt2FxWorkspaceBitBudget_le_parameterEnvelope (Q : ℕ) :
    mordellSqrt2FxWorkspaceBitBudget Q ≤ 3 * (Q + 1) := by
  unfold mordellSqrt2FxWorkspaceBitBudget
    mordellSqrt2FxBitBudget mordellNatMulBitBudget
  omega

/-! ## Expand the input-constructor maxima into sums -/

/-- Sum of the four Watson input-constructor components, with the
Machin-pi and sqrt(2) components already replaced by explicit bounds. -/
def mordellHalflineEWorkspaceWatsonInputSumBudget
    (p P Q sn sd M vd : ℕ) : ℕ :=
  mordellHalflineEWorkspacePiParameterEnvelope P +
    mordellRdivGWorkspaceBitBudget
      (mordellRhoNumeratorBitBudget p P (sn : ℤ) vd)
      (mordellRhoDenominatorBitBudget P sd (M : ℤ)) +
    mordellRdivGWorkspaceBitBudget
      (mordellRatInvNumeratorBitBudget p P Q vd)
      (mordellRatInvDenominatorBitBudget P Q (M : ℤ)) +
    3 * (Q + 1)

/-- The Watson input workspace is bounded by the explicit sum of its
Machin, two rounded-division, and sqrt(2) constructor workspaces. -/
theorem mordellWatsonEInputWorkspaceBitBudget_le_sum
    (p P Q sn sd M vd : ℕ) :
    mordellWatsonEInputWorkspaceBitBudget p P Q sn sd M vd ≤
      mordellHalflineEWorkspaceWatsonInputSumBudget
        p P Q sn sd M vd := by
  have hpi :=
    mordellPiWorkspaceBitBudget_le_parameterEnvelope P
  have hsqrt :=
    mordellSqrt2FxWorkspaceBitBudget_le_parameterEnvelope Q
  unfold mordellWatsonEInputWorkspaceBitBudget
    mordellHalflineEWorkspaceWatsonInputSumBudget
  apply max_le
  · exact le_trans hpi (by omega)
  · apply max_le
    · omega
    · apply max_le
      · omega
      · exact le_trans hsqrt (by omega)

/-- The sum of the five components in the entire-series initial
workspace: two square-root constructors and three rational radicand
product words. -/
def mordellHalflineEWorkspaceEntireInitialSumBudget
    (p M vd sn sd : ℕ) : ℕ :=
  mordellSqrtRatFxWorkspaceBitBudget p sd (4 * sn) +
    mordellSqrtRatFxWorkspaceBitBudget p ((M * sd) ^ 2)
      (2 * (vd * sn) ^ 2) +
    mordellNatBitWidth (M * sd) +
    mordellNatBitWidth (vd * sn) +
    mordellNatBitWidth ((vd * sn) ^ 2)

/-- Open the nested maximum in the entire-series initial workspace. -/
theorem mordellEntireEInitialWorkspaceBitBudget_le_sum
    (p M vd sn sd : ℕ) :
    mordellEntireEInitialWorkspaceBitBudget p M vd sn sd ≤
      mordellHalflineEWorkspaceEntireInitialSumBudget
        p M vd sn sd := by
  unfold mordellEntireEInitialWorkspaceBitBudget
    mordellHalflineEWorkspaceEntireInitialSumBudget
  apply max_le
  · omega
  · apply max_le
    · omega
    · apply max_le
      · omega
      · apply max_le <;> omega

/-- Sum of the three entire-series input-constructor components. -/
def mordellHalflineEWorkspaceEntireInputSumBudget
    (p P M vd sn sd : ℕ) : ℕ :=
  mordellHalflineEWorkspacePiParameterEnvelope P +
    mordellRdivGWorkspaceBitBudget
      (mordellWFxRatNumeratorBitBudget p P M sd)
      (mordellWFxRatDenominatorBitBudget P vd sn) +
    mordellHalflineEWorkspaceEntireInitialSumBudget p M vd sn sd

/-- The entire-series input workspace is bounded by the explicit sum of
its Machin, rounded-division, and initial-value constructor workspaces. -/
theorem mordellEntireEInputWorkspaceBitBudget_le_sum
    (p P M vd sn sd : ℕ) :
    mordellEntireEInputWorkspaceBitBudget p P M vd sn sd ≤
      mordellHalflineEWorkspaceEntireInputSumBudget
        p P M vd sn sd := by
  have hpi :=
    mordellPiWorkspaceBitBudget_le_parameterEnvelope P
  have hinit :=
    mordellEntireEInitialWorkspaceBitBudget_le_sum p M vd sn sd
  unfold mordellEntireEInputWorkspaceBitBudget
    mordellHalflineEWorkspaceEntireInputSumBudget
  apply max_le
  · exact le_trans hpi (by omega)
  · apply max_le
    · omega
    · exact le_trans hinit (by omega)

/-! ## A transparent sum bound for the common E operand width -/

/-- Explicit sum envelope for the common base operand width used by the
linear E workspace theorem.  Only source-level operand widths and
explicit polynomial parameter envelopes occur here; the nested
constructor maxima have been removed. -/
def mordellHalflineEWorkspaceExplicitOperandSumBudget
    (p P Q m N sn sd M vd : ℕ) : ℕ :=
  1 +
    mordellHalflineEWorkspaceWatsonInputSumBudget
      p P Q sn sd M vd +
    mordellHalflineEWorkspaceEntireInputSumBudget
      p P M vd sn sd +
    mordellHalflineSelectorWorkspaceParameterEnvelope N sn sd M vd +
    mordellFalseSelectorCutoffWorkspaceParameterEnvelope N sn sd vd m +
    mordellRhoNumeratorBitBudget p P (sn : ℤ) vd +
    mordellWatsonFactorBitBudget N
      (mordellRhoNumeratorBitBudget p P (sn : ℤ) vd) +
    mordellIntBitWidth (2 ^ p : ℤ) +
    mordellRatInvNumeratorBitBudget p P Q vd +
    mordellNatBitWidth N +
    mordellWFxRatNumeratorBitBudget p P M sd +
    mordellEntireStartBitBudget p M sd +
    mordellEntireRatioBitBudget p P M vd sn sd +
    mordellEntireRatioDenominatorBitBudget
      (mordellFalseSelectorEntireCutoffParameterBound N m) +
    mordellNatBitWidth
      (mordellFalseSelectorEntireCutoffParameterBound N m) +
    mordellIntBitWidth (2 ^ (p + 1) : ℤ)

/-- The common base operand width is bounded by the explicit sum
envelope. -/
theorem mordellHalflineEWorkspaceBaseOperandBitBudget_le_explicitSum
    (p P Q m N sn sd M vd : ℕ) :
    mordellHalflineEWorkspaceBaseOperandBitBudget
      p P Q m N sn sd M vd ≤
    mordellHalflineEWorkspaceExplicitOperandSumBudget
      p P Q m N sn sd M vd := by
  have hWatson :=
    mordellWatsonEInputWorkspaceBitBudget_le_sum p P Q sn sd M vd
  have hEntire :=
    mordellEntireEInputWorkspaceBitBudget_le_sum p P M vd sn sd
  unfold mordellHalflineEWorkspaceBaseOperandBitBudget
    mordellHalflineEWorkspaceExplicitOperandSumBudget
  omega

/-! ## Substitute the sum envelope into the complete schoolbook bound -/

/-- Full half-line/remainder schoolbook cost with the E operand width
replaced by the explicit sum envelope. The remainder workspace term is
unchanged. -/
theorem mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_explicitOperandSum
    (Cword p P Q m N sn sd : ℕ) (hsd : 0 < sd)
    (un : ℤ) (ud K : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
      Cword p P Q m N sn sd un ud K vn vd Jr ≤
      (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2 *
        (mordellHalflineEWorkspaceExplicitOperandSumBudget
          p P Q m N sn sd
          (mordellHalflineShiftNumeratorParameterBound un ud K)
          (2 * ud) + 1) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
  let M := mordellHalflineShiftNumeratorParameterBound un ud K
  let B := mordellHalflineEWorkspaceBaseOperandBitBudget
    p P Q m N sn sd M (2 * ud)
  let S := mordellHalflineEWorkspaceExplicitOperandSumBudget
    p P Q m N sn sd M (2 * ud)
  let A := (2 * K) * 30000 *
    mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
    Cword * (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2
  let R := mordellRemainderPolynomialOperationEnvelope p P Q Jr *
    Cword * (mordellRemainderFullWorkspaceBitBudget
      p P Q sn sd vn vd Jr) ^ 2
  have hB : B ≤ S := by
    exact mordellHalflineEWorkspaceBaseOperandBitBudget_le_explicitSum
      p P Q m N sn sd M (2 * ud)
  have hB1 : B + 1 ≤ S + 1 := Nat.add_le_add_right hB 1
  have hSq : (B + 1) ^ 2 ≤ (S + 1) ^ 2 :=
    Nat.pow_le_pow_left hB1 2
  have hMul : A * (B + 1) ^ 2 ≤ A * (S + 1) ^ 2 :=
    Nat.mul_le_mul_left A hSq
  have hBase :=
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_linearWorkspace
      Cword p P Q m N sn sd hsd un ud K vn vd Jr
  calc
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
        Cword p P Q m N sn sd un ud K vn vd Jr
      ≤ A * (B + 1) ^ 2 + R := by
        simpa [A, B, M, R] using hBase
    _ ≤ A * (S + 1) ^ 2 + R :=
      Nat.add_le_add_right hMul R
    _ = (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2 *
        (mordellHalflineEWorkspaceExplicitOperandSumBudget
          p P Q m N sn sd
          (mordellHalflineShiftNumeratorParameterBound un ud K)
          (2 * ud) + 1) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
        rfl

end ThreeTen
end DirichletDivisor
