module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineUniformBitCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Parameter-only envelope for the low-mode half-line samples

The positive/reflected sample numerators are natural conversions of
  ±2*u_n + (2*l+1)*u_d.
Their magnitudes are bounded by 2*|u_n|+(2K+1)*u_d for every l≤K.
We use that bound to dominate the sample-specific maxima by finite maxima
over every natural numerator in the parameter-only interval [0,M].

This does not assume monotonicity of the E dispatcher: the parameter
maximum explicitly ranges over every possible numerator up to M, so it
covers either the Watson or entire branch at every shifted sample.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## A simple bound for every exact shifted numerator -/

/-- Parameter-only upper bound for either positive or reflected shifted
sample numerator through shift index K. -/
def mordellHalflineShiftNumeratorParameterBound
    (un : ℤ) (ud K : ℕ) : ℕ :=
  2 * un.natAbs + (2 * K + 1) * ud

/-- For every integer, its natural conversion is bounded by its natAbs. -/
theorem mordellIntToNat_le_natAbs (z : ℤ) :
    z.toNat ≤ z.natAbs := by
  cases z <;> simp

/-- Positive shifted numerator is bounded by
2*|u_n|+(2K+1)u_d whenever l≤K. -/
theorem mordellHalfPositiveShiftNumerator_le_parameter
    (un : ℤ) (ud K ell : ℕ) (hell : ell ≤ K) :
    mordellHalfPositiveShiftNumerator un ud ell ≤
      mordellHalflineShiftNumeratorParameterBound un ud K := by
  have htri :
      (2 * un + (((2 * ell + 1) * ud : ℕ) : ℤ)).natAbs ≤
        2 * un.natAbs + (2 * ell + 1) * ud := by
    calc
      _ ≤ (2 * un).natAbs +
          (((2 * ell + 1) * ud : ℕ) : ℤ).natAbs :=
        Int.natAbs_add_le _ _
      _ = 2 * un.natAbs + (2 * ell + 1) * ud := by
        simp [Int.natAbs_mul]
  have hprod :
      (2 * ell + 1) * ud ≤ (2 * K + 1) * ud :=
    Nat.mul_le_mul_right ud (by omega)
  unfold mordellHalfPositiveShiftNumerator
    mordellHalflineShiftNumeratorParameterBound
  exact le_trans (mordellIntToNat_le_natAbs _)
    (le_trans htri (Nat.add_le_add_left hprod _))

/-- Reflected shifted numerator obeys the same bound. -/
theorem mordellHalfNegativeShiftNumerator_le_parameter
    (un : ℤ) (ud K ell : ℕ) (hell : ell ≤ K) :
    mordellHalfNegativeShiftNumerator un ud ell ≤
      mordellHalflineShiftNumeratorParameterBound un ud K := by
  have htri :
      (-2 * un + (((2 * ell + 1) * ud : ℕ) : ℤ)).natAbs ≤
        2 * un.natAbs + (2 * ell + 1) * ud := by
    calc
      _ ≤ (-2 * un).natAbs +
          (((2 * ell + 1) * ud : ℕ) : ℤ).natAbs :=
        Int.natAbs_add_le _ _
      _ = 2 * un.natAbs + (2 * ell + 1) * ud := by
        simp [Int.natAbs_mul]
  have hprod :
      (2 * ell + 1) * ud ≤ (2 * K + 1) * ud :=
    Nat.mul_le_mul_right ud (by omega)
  unfold mordellHalfNegativeShiftNumerator
    mordellHalflineShiftNumeratorParameterBound
  exact le_trans (mordellIntToNat_le_natAbs _)
    (le_trans htri (Nat.add_le_add_left hprod _))

/-! ## A range maximum independent of the individual sample positions -/

/-- Maximum full-E primitive envelope over every natural sample numerator
up to the parameter-only shift bound M. -/
def mordellHalflineParameterEPrimitiveEnvelopeMax
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  mordellRemainderNatRangeMax
    (mordellHalflineShiftNumeratorParameterBound un ud K)
    (fun vn =>
      mordellEFxEffectiveFullPrimitiveOperationEnvelope
        p P Q m N sn sd vn (2 * ud))

/-- Maximum complete E workspace over every natural sample numerator up
to the parameter-only shift bound M. -/
def mordellHalflineParameterEWorkspaceMax
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  mordellRemainderNatRangeMax
    (mordellHalflineShiftNumeratorParameterBound un ud K)
    (fun vn =>
      mordellEFxEffectiveSampleWorkspace
        p P Q m N sn sd vn (2 * ud))

/-- A range maximum is bounded by B when every member through its endpoint
is bounded by B. -/
theorem mordellRemainderNatRangeMax_le_of_forall_le
    (n B : ℕ) (f : ℕ → ℕ)
    (h : ∀ j, j ≤ n → f j ≤ B) :
    mordellRemainderNatRangeMax n f ≤ B := by
  induction n with
  | zero =>
      simpa [mordellRemainderNatRangeMax] using h 0 le_rfl
  | succ n ih =>
      simp only [mordellRemainderNatRangeMax]
      apply max_le
      · apply ih
        intro j hj
        exact h j (by omega)
      · exact h (n + 1) le_rfl

/-! ## The exact-stream maxima are dominated by the parameter maxima -/

theorem mordellHalflineBothEPrimitiveEnvelopeMax_le_parameter
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalflineBothEPrimitiveEnvelopeMax
      p P Q m N sn sd un ud K ≤
    mordellHalflineParameterEPrimitiveEnvelopeMax
      p P Q m N sn sd un ud K := by
  apply max_le
  · apply mordellRemainderNatRangeMax_le_of_forall_le
    intro ell hell
    exact mordellRemainderNatRangeMax_ge
      (mordellHalflineShiftNumeratorParameterBound un ud K)
      (mordellHalfPositiveShiftNumerator un ud ell)
      (fun vn =>
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd vn (2 * ud))
      (mordellHalfPositiveShiftNumerator_le_parameter un ud K ell hell)
  · apply mordellRemainderNatRangeMax_le_of_forall_le
    intro ell hell
    exact mordellRemainderNatRangeMax_ge
      (mordellHalflineShiftNumeratorParameterBound un ud K)
      (mordellHalfNegativeShiftNumerator un ud ell)
      (fun vn =>
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd vn (2 * ud))
      (mordellHalfNegativeShiftNumerator_le_parameter un ud K ell hell)

theorem mordellHalflineBothEWorkspaceMax_le_parameter
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalflineBothEWorkspaceMax
      p P Q m N sn sd un ud K ≤
    mordellHalflineParameterEWorkspaceMax
      p P Q m N sn sd un ud K := by
  apply max_le
  · apply mordellRemainderNatRangeMax_le_of_forall_le
    intro ell hell
    exact mordellRemainderNatRangeMax_ge
      (mordellHalflineShiftNumeratorParameterBound un ud K)
      (mordellHalfPositiveShiftNumerator un ud ell)
      (fun vn =>
        mordellEFxEffectiveSampleWorkspace
          p P Q m N sn sd vn (2 * ud))
      (mordellHalfPositiveShiftNumerator_le_parameter un ud K ell hell)
  · apply mordellRemainderNatRangeMax_le_of_forall_le
    intro ell hell
    exact mordellRemainderNatRangeMax_ge
      (mordellHalflineShiftNumeratorParameterBound un ud K)
      (mordellHalfNegativeShiftNumerator un ud ell)
      (fun vn =>
        mordellEFxEffectiveSampleWorkspace
          p P Q m N sn sd vn (2 * ud))
      (mordellHalfNegativeShiftNumerator_le_parameter un ud K ell hell)

/-! ## Parameter-only uniform E and complete low-mode cost bounds -/

/-- The E work over the actual 2K shifted samples is bounded using only
the parameter-only maxima over all numerators in [0,M]. -/
theorem mordellHalfBothEStreamsFullSchoolbookBitCost_le_parameter
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalfBothEStreamsFullSchoolbookBitCost
      Cword p P Q m N sn sd un ud K ≤
    (2 * K) *
      mordellHalflineParameterEPrimitiveEnvelopeMax
        p P Q m N sn sd un ud K *
      Cword *
      (mordellHalflineParameterEWorkspaceMax
        p P Q m N sn sd un ud K) ^ 2 := by
  have hOp :=
    mordellHalflineBothEPrimitiveEnvelopeMax_le_parameter
      p P Q m N sn sd un ud K
  have hW :=
    mordellHalflineBothEWorkspaceMax_le_parameter
      p P Q m N sn sd un ud K
  have hWsq :
      (mordellHalflineBothEWorkspaceMax
        p P Q m N sn sd un ud K) ^ 2 ≤
      (mordellHalflineParameterEWorkspaceMax
        p P Q m N sn sd un ud K) ^ 2 := by
    calc
      _ = _ * _ := by simp [pow_two]
      _ ≤ _ * _ := Nat.mul_le_mul hW hW
      _ = _ := by simp [pow_two]
  have hFactor :
      (2 * K) *
        mordellHalflineBothEPrimitiveEnvelopeMax
          p P Q m N sn sd un ud K * Cword ≤
      (2 * K) *
        mordellHalflineParameterEPrimitiveEnvelopeMax
          p P Q m N sn sd un ud K * Cword := by
    calc
      _ = ((2 * K) *
          mordellHalflineBothEPrimitiveEnvelopeMax
            p P Q m N sn sd un ud K) * Cword := by ring
      _ ≤ ((2 * K) *
          mordellHalflineParameterEPrimitiveEnvelopeMax
            p P Q m N sn sd un ud K) * Cword :=
        Nat.mul_le_mul_right Cword
          (Nat.mul_le_mul_left (2 * K) hOp)
      _ = _ := by ring
  calc
    _ ≤ (2 * K) *
        mordellHalflineBothEPrimitiveEnvelopeMax
          p P Q m N sn sd un ud K *
        Cword *
        (mordellHalflineBothEWorkspaceMax
          p P Q m N sn sd un ud K) ^ 2 :=
      mordellHalfBothEStreamsFullSchoolbookBitCost_le_uniform
        Cword p P Q m N sn sd un ud K
    _ ≤ (2 * K) *
        mordellHalflineParameterEPrimitiveEnvelopeMax
          p P Q m N sn sd un ud K *
        Cword *
        (mordellHalflineParameterEWorkspaceMax
          p P Q m N sn sd un ud K) ^ 2 :=
      Nat.mul_le_mul hFactor hWsq

/-- The complete low-mode half-line-plus-remainder bit cost, now bounded
by parameter-only finite maxima rather than the actual sample maxima. -/
theorem mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_parameter
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ)
    (vn : ℤ) (vd Jr : ℕ) :
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
      Cword p P Q m N sn sd un ud K vn vd Jr ≤
      (2 * K) *
        mordellHalflineParameterEPrimitiveEnvelopeMax
          p P Q m N sn sd un ud K *
        Cword *
        (mordellHalflineParameterEWorkspaceMax
          p P Q m N sn sd un ud K) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
  have hUniform :=
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le
      Cword p P Q m N sn sd un ud K vn vd Jr
  have hE :=
    mordellHalfBothEStreamsFullSchoolbookBitCost_le_parameter
      Cword p P Q m N sn sd un ud K
  unfold mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
    at hUniform ⊢
  exact le_trans hUniform (Nat.add_le_add_right hE _)

end ThreeTen
end DirichletDivisor
