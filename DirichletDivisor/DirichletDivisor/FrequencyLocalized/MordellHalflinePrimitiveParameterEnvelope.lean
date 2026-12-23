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

/-- The Watson and entire-series primitive-operation bounds, with the
entire cutoff replaced by its parameter-only quadratic cap. -/
def mordellHalflineEPrimitiveOperationParameterEnvelope
    (p P Q m N sd M : ℕ) : ℕ :=
  max
    (19 * N ^ 2 + 2 * N + 16 +
      2 * mordellPiConstructionPrimitiveOperations P +
      2 * p + 2 * P + 2 * Q + 24 + 11)
    (28 * (mordellHalflineEntireCutoffIndexParameterBound sd M m) ^ 2 +
      4 * mordellHalflineEntireCutoffIndexParameterBound sd M m +
      mordellPiConstructionPrimitiveOperations P + 3 * p + P + 25 + 19)

/-- Every exact effective E-call primitive envelope with vn≤M is
bounded by the larger of the Watson and parameter-capped entire bounds. -/
theorem mordellEFxEffectiveFullPrimitiveOperationEnvelope_le_parameter
    (p P Q m N sn sd vn vd M : ℕ) (hvn : vn ≤ M) :
    mordellEFxEffectiveFullPrimitiveOperationEnvelope
      p P Q m N sn sd vn vd ≤
    mordellHalflineEPrimitiveOperationParameterEnvelope
      p P Q m N sd M := by
  have hcut :=
    mordellEntireCutoff_le_parameter sn sd vn vd M m hvn
  have hcutSq :
      (mordellEntireCutoff sn sd vn vd m) ^ 2 ≤
        (mordellHalflineEntireCutoffIndexParameterBound sd M m) ^ 2 := by
    change mordellEntireCutoff sn sd vn vd m *
        mordellEntireCutoff sn sd vn vd m ≤
      mordellHalflineEntireCutoffIndexParameterBound sd M m *
        mordellHalflineEntireCutoffIndexParameterBound sd M m
    exact Nat.mul_le_mul hcut hcut
  have hquad :
      28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
          4 * mordellEntireCutoff sn sd vn vd m ≤
        28 * (mordellHalflineEntireCutoffIndexParameterBound
          sd M m) ^ 2 +
          4 * mordellHalflineEntireCutoffIndexParameterBound sd M m := by
    exact Nat.add_le_add
      (Nat.mul_le_mul_left 28 hcutSq)
      (Nat.mul_le_mul_left 4 hcut)
  cases hsel : mordellWatsonSafeSelector N sn sd vn vd with
  | true =>
      simp only [mordellEFxEffectiveFullPrimitiveOperationEnvelope,
        mordellHalflineEPrimitiveOperationParameterEnvelope, hsel]
      exact Nat.le_max_left _ _
  | false =>
      simp only [mordellEFxEffectiveFullPrimitiveOperationEnvelope,
        mordellHalflineEPrimitiveOperationParameterEnvelope, hsel]
      calc
        _ =
            (28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
              4 * mordellEntireCutoff sn sd vn vd m) +
              (mordellPiConstructionPrimitiveOperations P +
                3 * p + P + 25 + 19) := by ring
        _ ≤
            (28 * (mordellHalflineEntireCutoffIndexParameterBound
                sd M m) ^ 2 +
              4 * mordellHalflineEntireCutoffIndexParameterBound sd M m) +
              (mordellPiConstructionPrimitiveOperations P +
                3 * p + P + 25 + 19) :=
          Nat.add_le_add_right hquad _
        _ =
            28 * (mordellHalflineEntireCutoffIndexParameterBound
                sd M m) ^ 2 +
              4 * mordellHalflineEntireCutoffIndexParameterBound sd M m +
              mordellPiConstructionPrimitiveOperations P +
              3 * p + P + 25 + 19 := by ring
        _ ≤ mordellHalflineEPrimitiveOperationParameterEnvelope
            p P Q m N sd M :=
          Nat.le_max_right _ _

/-- The maximum primitive-operation envelope over every numerator in
[0,M] is bounded by one explicit parameter expression. -/
theorem mordellHalflineParameterEPrimitiveEnvelopeMax_le_explicit
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalflineParameterEPrimitiveEnvelopeMax
      p P Q m N sn sd un ud K ≤
    mordellHalflineEPrimitiveOperationParameterEnvelope
      p P Q m N sd
      (mordellHalflineShiftNumeratorParameterBound un ud K) := by
  apply mordellRemainderNatRangeMax_le_of_forall_le
  intro vn hvn
  exact mordellEFxEffectiveFullPrimitiveOperationEnvelope_le_parameter
    p P Q m N sn sd vn (2 * ud)
    (mordellHalflineShiftNumeratorParameterBound un ud K) hvn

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
        mordellHalflineEPrimitiveOperationParameterEnvelope
          p P Q m N sd
          (mordellHalflineShiftNumeratorParameterBound un ud K) *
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
    mordellHalflineParameterEPrimitiveEnvelopeMax_le_explicit
      p P Q m N sn sd un ud K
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
        mordellHalflineEPrimitiveOperationParameterEnvelope
          p P Q m N sd
          (mordellHalflineShiftNumeratorParameterBound un ud K) *
        Cword := by
    calc
      _ = ((2 * K) *
          mordellHalflineParameterEPrimitiveEnvelopeMax
            p P Q m N sn sd un ud K) * Cword := by ring
      _ ≤ ((2 * K) *
          mordellHalflineEPrimitiveOperationParameterEnvelope
            p P Q m N sd
            (mordellHalflineShiftNumeratorParameterBound un ud K)) *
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
        mordellHalflineEPrimitiveOperationParameterEnvelope
          p P Q m N sd
          (mordellHalflineShiftNumeratorParameterBound un ud K) *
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
          mordellHalflineEPrimitiveOperationParameterEnvelope
            p P Q m N sd
            (mordellHalflineShiftNumeratorParameterBound un ud K) *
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
