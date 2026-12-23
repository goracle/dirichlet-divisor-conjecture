module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineEWorkspaceParameterEnvelope

@[expose] public section

set_option linter.style.whitespace false

/-!
# Parameter-only primitive-operation envelope for the low-mode half-line

The full E-workspace maximum is now bounded by an explicit function of
M=2*|u_n|+(2*K+1)*u_d. This module performs the same reduction for the
branch-dependent primitive-operation envelope.

The Watson count is independent of the shifted numerator. The entire
count is quadratic in its cutoff, and that cutoff is bounded by
8*M^2*sd+1+m. Taking the maximum of these two branch envelopes gives a
single bound without assuming the branch selector is constant.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Explicit operation envelope for both dispatcher branches -/

/-- The Watson and entire-series primitive-operation bounds, with
the entire cutoff replaced by the linear cap forced by selector failure. -/
def mordellHalflineEPrimitiveOperationParameterEnvelope
    (p P Q m N : ℕ) : ℕ :=
  max
    (19 * N ^ 2 + 2 * N + 16 +
      2 * mordellPiConstructionPrimitiveOperations P +
      2 * p + 2 * P + 2 * Q + 24 + 11)
    (28 * (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 +
      4 * mordellFalseSelectorEntireCutoffParameterBound N m +
      mordellPiConstructionPrimitiveOperations P + 3 * p + P + 25 + 19)

/-- The explicit sum of the Watson and selector-failure operation
bounds. This is a polynomial expression in N and m (besides the fixed
precision parameters), with no branch maximum. -/
def mordellHalflineEPrimitiveOperationPolynomialEnvelope
    (p P Q m N : ℕ) : ℕ :=
  (19 * N ^ 2 + 2 * N + 16 +
    2 * mordellPiConstructionPrimitiveOperations P +
    2 * p + 2 * P + 2 * Q + 24 + 11) +
  (28 * (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 +
    4 * mordellFalseSelectorEntireCutoffParameterBound N m +
    mordellPiConstructionPrimitiveOperations P + 3 * p + P + 25 + 19)

/-- Replacing the branch maximum by the sum gives a direct polynomial
operation envelope. -/
theorem mordellHalflineEPrimitiveOperationParameterEnvelope_le_polynomial
    (p P Q m N : ℕ) :
    mordellHalflineEPrimitiveOperationParameterEnvelope
      p P Q m N ≤
    mordellHalflineEPrimitiveOperationPolynomialEnvelope
      p P Q m N := by
  unfold mordellHalflineEPrimitiveOperationParameterEnvelope
    mordellHalflineEPrimitiveOperationPolynomialEnvelope
  exact max_le (Nat.le_add_right _ _) (Nat.le_add_left _ _)

/-- Every exact effective E-call primitive envelope, at any shifted
numerator, is bounded by the larger of the two branch operation bounds. -/
theorem mordellEFxEffectiveFullPrimitiveOperationEnvelope_le_parameter
    (p P Q m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveFullPrimitiveOperationEnvelope
      p P Q m N sn sd vn vd ≤
    mordellHalflineEPrimitiveOperationParameterEnvelope
      p P Q m N := by
  unfold mordellHalflineEPrimitiveOperationParameterEnvelope
  cases hsel : mordellWatsonSafeSelector N sn sd vn vd with
  | true =>
      rw [mordellEFxEffectiveFullPrimitiveOperationEnvelope, if_pos hsel]
      exact le_max_left _ _
  | false =>
      have hcut :=
        mordellEntireCutoff_le_of_selector_false N sn sd vn vd m hsel
      have hcutSq :
          (mordellEntireCutoff sn sd vn vd m) ^ 2 ≤
            (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 := by
        change mordellEntireCutoff sn sd vn vd m *
            mordellEntireCutoff sn sd vn vd m ≤
          mordellFalseSelectorEntireCutoffParameterBound N m *
            mordellFalseSelectorEntireCutoffParameterBound N m
        exact Nat.mul_le_mul hcut hcut
      have hquad :
          28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
              4 * mordellEntireCutoff sn sd vn vd m ≤
            28 * (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 +
              4 * mordellFalseSelectorEntireCutoffParameterBound N m := by
        exact Nat.add_le_add
          (Nat.mul_le_mul_left 28 hcutSq)
          (Nat.mul_le_mul_left 4 hcut)
      rw [mordellEFxEffectiveFullPrimitiveOperationEnvelope,
        if_neg (by simp [hsel])]
      refine le_trans ?_ (le_max_right _ _)
      calc
        _ =
            (28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
              4 * mordellEntireCutoff sn sd vn vd m) +
              (mordellPiConstructionPrimitiveOperations P +
                3 * p + P + 25 + 19) := by ring
        _ ≤
            (28 * (mordellFalseSelectorEntireCutoffParameterBound
                N m) ^ 2 +
              4 * mordellFalseSelectorEntireCutoffParameterBound N m) +
              (mordellPiConstructionPrimitiveOperations P +
                3 * p + P + 25 + 19) :=
          Nat.add_le_add_right hquad _
        _ =
            28 * (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 +
              4 * mordellFalseSelectorEntireCutoffParameterBound N m +
              mordellPiConstructionPrimitiveOperations P +
              3 * p + P + 25 + 19 := by ring

/-- The maximum primitive-operation envelope over every numerator in
[0,M] is bounded by one explicit parameter expression. -/
theorem mordellHalflineParameterEPrimitiveEnvelopeMax_le_explicit
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalflineParameterEPrimitiveEnvelopeMax
      p P Q m N sn sd un ud K ≤
    mordellHalflineEPrimitiveOperationParameterEnvelope
      p P Q m N := by
  apply mordellRemainderNatRangeMax_le_of_forall_le
  intro vn _
  exact mordellEFxEffectiveFullPrimitiveOperationEnvelope_le_parameter
    p P Q m N sn sd vn (2 * ud)

/-! ## Substitute both parameter envelopes into the schoolbook estimate -/

/-- Combined half-line/remainder schoolbook bit cost with both E-stream
maxima eliminated. The E contribution now has an explicit operation
envelope and an explicit complete workspace envelope, each depending only
on the outer sample parameters. The remainder contribution retains its
already-derived concrete workspace expression. -/
theorem mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_explicit
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ)
    (vn : ℤ) (vd Jr : ℕ) :
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
      Cword p P Q m N sn sd un ud K vn vd Jr ≤
      (2 * K) *
        mordellHalflineEPrimitiveOperationPolynomialEnvelope
          p P Q m N *
        Cword *
        (mordellHalflineEFullWorkspaceParameterEnvelope
          p P Q m N sn sd
          (mordellHalflineShiftNumeratorParameterBound un ud K)
          (2 * ud)) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
  have hOp :=
    (mordellHalflineParameterEPrimitiveEnvelopeMax_le_explicit
      p P Q m N sn sd un ud K).trans
      (mordellHalflineEPrimitiveOperationParameterEnvelope_le_polynomial
        p P Q m N)
  have hW :=
    mordellHalflineParameterEWorkspaceMax_le_explicit
      p P Q m N sn sd un ud K
  have hWsq :
      (mordellHalflineParameterEWorkspaceMax
        p P Q m N sn sd un ud K) ^ 2 ≤
      (mordellHalflineEFullWorkspaceParameterEnvelope
        p P Q m N sn sd
        (mordellHalflineShiftNumeratorParameterBound un ud K)
        (2 * ud)) ^ 2 := by
    calc
      _ = _ * _ := by simp [pow_two]
      _ ≤ _ * _ := Nat.mul_le_mul hW hW
      _ = _ := by simp [pow_two]
  have hFactor :
      (2 * K) *
        mordellHalflineParameterEPrimitiveEnvelopeMax
          p P Q m N sn sd un ud K * Cword ≤
      (2 * K) *
        mordellHalflineEPrimitiveOperationPolynomialEnvelope
          p P Q m N *
        Cword := by
    calc
      _ = ((2 * K) *
          mordellHalflineParameterEPrimitiveEnvelopeMax
            p P Q m N sn sd un ud K) * Cword := by ring
      _ ≤ ((2 * K) *
          mordellHalflineEPrimitiveOperationPolynomialEnvelope
            p P Q m N) *
          Cword :=
        Nat.mul_le_mul_right Cword
          (Nat.mul_le_mul_left (2 * K) hOp)
      _ = _ := by ring
  have hE :
      (2 * K) *
        mordellHalflineParameterEPrimitiveEnvelopeMax
          p P Q m N sn sd un ud K *
        Cword *
        (mordellHalflineParameterEWorkspaceMax
          p P Q m N sn sd un ud K) ^ 2 ≤
      (2 * K) *
        mordellHalflineEPrimitiveOperationPolynomialEnvelope
          p P Q m N *
        Cword *
        (mordellHalflineEFullWorkspaceParameterEnvelope
          p P Q m N sn sd
          (mordellHalflineShiftNumeratorParameterBound un ud K)
          (2 * ud)) ^ 2 :=
    Nat.mul_le_mul hFactor hWsq
  have hUniform :=
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_parameter
      Cword p P Q m N sn sd un ud K vn vd Jr
  unfold mordellHalfAndRemainderLiteralUniformSchoolbookBitCost at hUniform ⊢
  calc
    _ ≤
        (2 * K) *
          mordellHalflineParameterEPrimitiveEnvelopeMax
            p P Q m N sn sd un ud K *
          Cword *
          (mordellHalflineParameterEWorkspaceMax
            p P Q m N sn sd un ud K) ^ 2 +
        mordellRemainderPolynomialOperationEnvelope p P Q Jr *
          Cword *
          (mordellRemainderFullWorkspaceBitBudget
            p P Q sn sd vn vd Jr) ^ 2 := hUniform
    _ ≤
        (2 * K) *
          mordellHalflineEPrimitiveOperationPolynomialEnvelope
            p P Q m N *
          Cword *
          (mordellHalflineEFullWorkspaceParameterEnvelope
            p P Q m N sn sd
            (mordellHalflineShiftNumeratorParameterBound un ud K)
            (2 * ud)) ^ 2 +
        mordellRemainderPolynomialOperationEnvelope p P Q Jr *
          Cword *
          (mordellRemainderFullWorkspaceBitBudget
            p P Q sn sd vn vd Jr) ^ 2 :=
      Nat.add_le_add hE le_rfl

end ThreeTen
end DirichletDivisor
