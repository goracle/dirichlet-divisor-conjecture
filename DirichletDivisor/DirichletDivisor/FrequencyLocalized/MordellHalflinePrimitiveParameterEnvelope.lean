module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineEWorkspaceParameterEnvelope

@[expose] public section

set_option linter.style.whitespace false

/-!
# Parameter-only primitive-operation envelope for the low-mode half-line

The full E-workspace maximum is now bounded by an explicit function of
M=2*|u_n|+(2*K+1)*u_d. This module gives a sharper result for primitive
operations: the Watson count is independent of the shifted numerator,
and selector failure forces the entire-series cutoff below 32*N+16+m.
Thus the primitive-operation envelope is independent of M and of the
individual half-line samples.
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

/-- Closed quadratic polynomial form obtained by replacing each
Machin-pi operation count with its explicit quadratic bound. -/
def mordellHalflineEPrimitiveClosedPolynomialEnvelope
    (p P Q m N : ℕ) : ℕ :=
  19 * N ^ 2 + 2 * N +
    28 * (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 +
    4 * mordellFalseSelectorEntireCutoffParameterBound N m +
    24 * P ^ 2 + 33 * P + 5 * p + 2 * Q + 104

/-- The sum-envelope itself is bounded by the displayed elementary
polynomial; the latter no longer mentions the Machin operation function. -/
theorem mordellHalflineEPrimitiveOperationPolynomialEnvelope_le_closed
    (p P Q m N : ℕ) :
    mordellHalflineEPrimitiveOperationPolynomialEnvelope
      p P Q m N ≤
    mordellHalflineEPrimitiveClosedPolynomialEnvelope
      p P Q m N := by
  have hpi := mordellPiConstructionPrimitiveOperations_le P
  have hWpi :
      2 * mordellPiConstructionPrimitiveOperations P ≤
        2 * (8 * P ^ 2 + 10 * P + 3) :=
    Nat.mul_le_mul_left 2 hpi
  have hW :
      19 * N ^ 2 + 2 * N + 16 +
          2 * mordellPiConstructionPrimitiveOperations P +
          2 * p + 2 * P + 2 * Q + 24 + 11 ≤
        19 * N ^ 2 + 2 * N + 16 +
          2 * (8 * P ^ 2 + 10 * P + 3) +
          2 * p + 2 * P + 2 * Q + 24 + 11 := by
    calc
      _ = (19 * N ^ 2 + 2 * N + 16 +
            2 * mordellPiConstructionPrimitiveOperations P) +
          (2 * p + 2 * P + 2 * Q + 24 + 11) := by ring
      _ ≤ (19 * N ^ 2 + 2 * N + 16 +
            2 * (8 * P ^ 2 + 10 * P + 3)) +
          (2 * p + 2 * P + 2 * Q + 24 + 11) :=
        Nat.add_le_add_right
          (Nat.add_le_add_left hWpi (19 * N ^ 2 + 2 * N + 16)) _
      _ = _ := by ring
  have hE :
      28 * (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 +
          4 * mordellFalseSelectorEntireCutoffParameterBound N m +
          mordellPiConstructionPrimitiveOperations P +
          3 * p + P + 25 + 19 ≤
        28 * (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 +
          4 * mordellFalseSelectorEntireCutoffParameterBound N m +
          (8 * P ^ 2 + 10 * P + 3) + 3 * p + P + 25 + 19 := by
    calc
      _ =
          (28 * (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 +
            4 * mordellFalseSelectorEntireCutoffParameterBound N m +
            mordellPiConstructionPrimitiveOperations P) +
            (3 * p + P + 25 + 19) := by ring
      _ ≤
          (28 * (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 +
            4 * mordellFalseSelectorEntireCutoffParameterBound N m +
            (8 * P ^ 2 + 10 * P + 3)) +
            (3 * p + P + 25 + 19) :=
        Nat.add_le_add_right
          (Nat.add_le_add_left hpi
            (28 * (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 +
              4 * mordellFalseSelectorEntireCutoffParameterBound N m)) _
      _ = _ := by ring
  unfold mordellHalflineEPrimitiveOperationPolynomialEnvelope
  calc
    _ ≤
        (19 * N ^ 2 + 2 * N + 16 +
          2 * (8 * P ^ 2 + 10 * P + 3) +
          2 * p + 2 * P + 2 * Q + 24 + 11) +
        (28 * (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 +
          4 * mordellFalseSelectorEntireCutoffParameterBound N m +
          (8 * P ^ 2 + 10 * P + 3) + 3 * p + P + 25 + 19) :=
      Nat.add_le_add hW hE
    _ = mordellHalflineEPrimitiveClosedPolynomialEnvelope
        p P Q m N := by
      unfold mordellHalflineEPrimitiveClosedPolynomialEnvelope
      ring

/-- Combined parameter scale for the E primitive-operation polynomial. -/
def mordellHalflineEPrimitiveParameterSum
    (p P Q m N : ℕ) : ℕ :=
  N + m + P + p + Q + 1

/-- The closed E primitive-operation polynomial is bounded by
30000 times the square of the sum of its natural parameters. -/
theorem mordellHalflineEPrimitiveClosedPolynomialEnvelope_le_30000_square
    (p P Q m N : ℕ) :
    mordellHalflineEPrimitiveClosedPolynomialEnvelope
      p P Q m N ≤
    30000 * mordellHalflineEPrimitiveParameterSum
      p P Q m N ^ 2 := by
  let T := mordellHalflineEPrimitiveParameterSum p P Q m N
  have hN : N ≤ T := by dsimp [T, mordellHalflineEPrimitiveParameterSum]; omega
  have hm : m ≤ T := by dsimp [T, mordellHalflineEPrimitiveParameterSum]; omega
  have hP : P ≤ T := by dsimp [T, mordellHalflineEPrimitiveParameterSum]; omega
  have hp : p ≤ T := by dsimp [T, mordellHalflineEPrimitiveParameterSum]; omega
  have hQ : Q ≤ T := by dsimp [T, mordellHalflineEPrimitiveParameterSum]; omega
  have hT : 1 ≤ T := by dsimp [T, mordellHalflineEPrimitiveParameterSum]; omega
  have hTle : T ≤ T ^ 2 := by nlinarith
  have hT2 : 1 ≤ T ^ 2 := le_trans hT hTle
  have hN2 : N ^ 2 ≤ T ^ 2 := Nat.pow_le_pow_left hN 2
  have hP2 : P ^ 2 ≤ T ^ 2 := Nat.pow_le_pow_left hP 2
  have hL :
      mordellFalseSelectorEntireCutoffParameterBound N m ≤ 32 * T := by
    unfold mordellFalseSelectorEntireCutoffParameterBound
    dsimp [T, mordellHalflineEPrimitiveParameterSum]
    omega
  have hL2 :
      (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 ≤
        (32 * T) ^ 2 := Nat.pow_le_pow_left hL 2
  have hL2' :
      (mordellFalseSelectorEntireCutoffParameterBound N m) ^ 2 ≤
        1024 * T ^ 2 := by
    calc
      _ ≤ (32 * T) ^ 2 := hL2
      _ = 1024 * T ^ 2 := by ring
  have hLsmall :
      mordellFalseSelectorEntireCutoffParameterBound N m ≤ 32 * T ^ 2 :=
    le_trans hL (Nat.mul_le_mul_left 32 hTle)
  unfold mordellHalflineEPrimitiveClosedPolynomialEnvelope
  calc
    _ ≤
        19 * T ^ 2 + 2 * T ^ 2 +
          28 * (1024 * T ^ 2) + 4 * (32 * T ^ 2) +
          24 * T ^ 2 + 33 * T ^ 2 + 5 * T ^ 2 + 2 * T ^ 2 +
          104 * T ^ 2 := by
      exact Nat.add_le_add
        (Nat.add_le_add
          (Nat.add_le_add
            (Nat.add_le_add
              (Nat.add_le_add
                (Nat.add_le_add
                  (Nat.add_le_add
                    (Nat.add_le_add
                      (Nat.mul_le_mul_left 19 hN2)
                      (Nat.mul_le_mul_left 2 (le_trans hN hTle)))
                    (Nat.mul_le_mul_left 28 hL2'))
                  (Nat.mul_le_mul_left 4 hLsmall))
                (Nat.mul_le_mul_left 24 hP2))
              (Nat.mul_le_mul_left 33 (le_trans hP hTle)))
            (Nat.mul_le_mul_left 5 (le_trans hp hTle)))
          (Nat.mul_le_mul_left 2 (le_trans hQ hTle)))
        (Nat.mul_le_mul_left 104 hT2)
    _ = 28989 * T ^ 2 := by ring
    _ ≤ 30000 * T ^ 2 := by omega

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
        exact Nat.pow_le_pow_left hcut 2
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
    (Cword p P Q m N sn sd : ℕ) (hsd : 0 < sd)
    (un : ℤ) (ud K : ℕ) (vn : ℤ) (vd Jr : ℕ) :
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
      p P Q m N sn sd hsd un ud K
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


/-- A compact aggregate form of the half-line/remainder schoolbook bound.
The complete E contribution is at most 30000 times the square of
T=N+m+P+p+Q+1, multiplied by the exact E workspace envelope. -/
theorem mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_30000_parameterSquare
    (Cword p P Q m N sn sd : ℕ) (hsd : 0 < sd)
    (un : ℤ) (ud K : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
      Cword p P Q m N sn sd un ud K vn vd Jr ≤
      (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellHalflineEFullWorkspaceParameterEnvelope
          p P Q m N sn sd
          (mordellHalflineShiftNumeratorParameterBound un ud K)
          (2 * ud)) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
  have hbase :=
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_explicit
      Cword p P Q m N sn sd hsd un ud K vn vd Jr
  have hOp :=
    (mordellHalflineEPrimitiveOperationPolynomialEnvelope_le_closed
      p P Q m N).trans
      (mordellHalflineEPrimitiveClosedPolynomialEnvelope_le_30000_square
        p P Q m N)
  have hFactor :
      (2 * K) *
        mordellHalflineEPrimitiveOperationPolynomialEnvelope
          p P Q m N *
        Cword ≤
      (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword := by
    calc
      _ = ((2 * K) *
          mordellHalflineEPrimitiveOperationPolynomialEnvelope
            p P Q m N) * Cword := by ring
      _ ≤ ((2 * K) *
          (30000 *
            mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2)) *
          Cword :=
        Nat.mul_le_mul_right Cword
          (Nat.mul_le_mul_left (2 * K) hOp)
      _ = _ := by ring
  have hW :=
    (mordellHalflineParameterEWorkspaceMax_le_explicit
      p P Q m N sn sd hsd un ud K)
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
  have hE :
      (2 * K) *
        mordellHalflineEPrimitiveOperationPolynomialEnvelope
          p P Q m N *
        Cword *
        (mordellHalflineParameterEWorkspaceMax
          p P Q m N sn sd un ud K) ^ 2 ≤
      (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellHalflineEFullWorkspaceParameterEnvelope
          p P Q m N sn sd
          (mordellHalflineShiftNumeratorParameterBound un ud K)
          (2 * ud)) ^ 2 := by
    calc
      _ = ((2 * K) *
          mordellHalflineEPrimitiveOperationPolynomialEnvelope
            p P Q m N * Cword) *
          (mordellHalflineParameterEWorkspaceMax
            p P Q m N sn sd un ud K) ^ 2 := by ring
      _ ≤ ((2 * K) * 30000 *
          mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
          Cword) *
          (mordellHalflineEFullWorkspaceParameterEnvelope
            p P Q m N sn sd
            (mordellHalflineShiftNumeratorParameterBound un ud K)
            (2 * ud)) ^ 2 :=
        Nat.mul_le_mul hFactor hWsq
      _ = _ := by ring
  unfold mordellHalfAndRemainderLiteralUniformSchoolbookBitCost at hbase ⊢
  calc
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
            p P Q sn sd vn vd Jr) ^ 2 := by
      exact hbase
    _ ≤
        (2 * K) * 30000 *
          mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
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
