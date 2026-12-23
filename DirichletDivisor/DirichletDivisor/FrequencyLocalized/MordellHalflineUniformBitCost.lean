module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderConstructorOperationCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Uniform aggregation of the actual half-line E samples

The two half-line streams contain exactly K positive and K reflected
shifted samples. Their individual E branch/workspace costs were retained
sample-by-sample in MordellHalflineSampleBitCost. This module takes finite
maxima over those exact samples and proves a single uniform schoolbook
bound. No new sample points are introduced, and the positive/reflected
selectors are still evaluated at their actual rational numerators.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## The finite maxima over the two actual sample streams -/

/-- Maximum full-E primitive envelope among the K positive shifted
half-line samples. -/
def mordellHalflinePositiveEPrimitiveEnvelopeMax
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  mordellRemainderNatRangeMax K (fun ell =>
    mordellEFxEffectiveFullPrimitiveOperationEnvelope
      p P Q m N sn sd
      (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud))

/-- Maximum full-E primitive envelope among the K reflected samples. -/
def mordellHalflineNegativeEPrimitiveEnvelopeMax
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  mordellRemainderNatRangeMax K (fun ell =>
    mordellEFxEffectiveFullPrimitiveOperationEnvelope
      p P Q m N sn sd
      (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud)

/-- One maximum primitive envelope covering both exact half-line streams. -/
def mordellHalflineBothEPrimitiveEnvelopeMax
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  max
    (mordellHalflinePositiveEPrimitiveEnvelopeMax
      p P Q m N sn sd un ud K)
    (mordellHalflineNegativeEPrimitiveEnvelopeMax
      p P Q m N sn sd un ud K)

/-- Maximum full-E workspace among the K positive shifted samples. -/
def mordellHalflinePositiveEWorkspaceMax
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  mordellRemainderNatRangeMax K (fun ell =>
    mordellEFxEffectiveSampleWorkspace
      p P Q m N sn sd
      (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud))

/-- Maximum full-E workspace among the K reflected shifted samples. -/
def mordellHalflineNegativeEWorkspaceMax
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  mordellRemainderNatRangeMax K (fun ell =>
    mordellEFxEffectiveSampleWorkspace
      p P Q m N sn sd
      (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud))

/-- One workspace bound for both actual half-line streams. -/
def mordellHalflineBothEWorkspaceMax
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  max
    (mordellHalflinePositiveEWorkspaceMax
      p P Q m N sn sd un ud K)
    (mordellHalflineNegativeEWorkspaceMax
      p P Q m N sn sd un ud K)

/-! ## Each exact sample is bounded by the corresponding finite maximum -/

theorem mordellHalflinePositiveEPrimitiveEnvelope_le_max
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K ell : ℕ)
    (hell : ell < K) :
    mordellEFxEffectiveFullPrimitiveOperationEnvelope
      p P Q m N sn sd
      (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) ≤
    mordellHalflineBothEPrimitiveEnvelopeMax
      p P Q m N sn sd un ud K := by
  exact le_trans
    (mordellRemainderNatRangeMax_ge K ell
      (fun i =>
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud i) (2 * ud))
      (Nat.le_of_lt hell))
    (Nat.le_trans (Nat.le_max_left _ _) le_rfl)

theorem mordellHalflineNegativeEPrimitiveEnvelope_le_max
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K ell : ℕ)
    (hell : ell < K) :
    mordellEFxEffectiveFullPrimitiveOperationEnvelope
      p P Q m N sn sd
      (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) ≤
    mordellHalflineBothEPrimitiveEnvelopeMax
      p P Q m N sn sd un ud K := by
  exact le_trans
    (mordellRemainderNatRangeMax_ge K ell
      (fun i =>
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud i) (2 * ud))
      (Nat.le_of_lt hell))
    (le_trans (Nat.le_max_right _ _) le_rfl)

theorem mordellHalflinePositiveEWorkspace_le_max
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K ell : ℕ)
    (hell : ell < K) :
    mordellEFxEffectiveSampleWorkspace
      p P Q m N sn sd
      (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) ≤
    mordellHalflineBothEWorkspaceMax
      p P Q m N sn sd un ud K := by
  exact le_trans
    (mordellRemainderNatRangeMax_ge K ell
      (fun i =>
        mordellEFxEffectiveSampleWorkspace
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud i) (2 * ud))
      (Nat.le_of_lt hell))
    (Nat.le_max_left _ _)

theorem mordellHalflineNegativeEWorkspace_le_max
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K ell : ℕ)
    (hell : ell < K) :
    mordellEFxEffectiveSampleWorkspace
      p P Q m N sn sd
      (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) ≤
    mordellHalflineBothEWorkspaceMax
      p P Q m N sn sd un ud K := by
  exact le_trans
    (mordellRemainderNatRangeMax_ge K ell
      (fun i =>
        mordellEFxEffectiveSampleWorkspace
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud i) (2 * ud))
      (Nat.le_of_lt hell))
    (Nat.le_max_right _ _)

/-! ## Collapse both E-stream costs to one maximum -/

/-- One sample's schoolbook cost is bounded by the product of the common
maximum primitive envelope, Cword, and the common maximum workspace
squared. -/
theorem mordellHalflineSampleSchoolbookCost_le_uniform
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K ell : ℕ)
    (hOp :
      mordellEFxEffectiveFullPrimitiveOperationEnvelope
        p P Q m N sn sd
        (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) ≤
      mordellHalflineBothEPrimitiveEnvelopeMax
        p P Q m N sn sd un ud K)
    (hW :
      mordellEFxEffectiveSampleWorkspace
        p P Q m N sn sd
        (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) ≤
      mordellHalflineBothEWorkspaceMax
        p P Q m N sn sd un ud K)
    (Cword : ℕ) :
    mordellEFxEffectiveSampleSchoolbookBitCost Cword
      p P Q m N sn sd
      (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) ≤
    mordellHalflineBothEPrimitiveEnvelopeMax
      p P Q m N sn sd un ud K *
      Cword *
      (mordellHalflineBothEWorkspaceMax
        p P Q m N sn sd un ud K) ^ 2 := by
  have hWsq :
      (mordellEFxEffectiveSampleWorkspace
        p P Q m N sn sd
        (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud)) ^ 2 ≤
      (mordellHalflineBothEWorkspaceMax
        p P Q m N sn sd un ud K) ^ 2 := by
    calc
      _ = _ * _ := by simp [pow_two]
      _ ≤ _ * _ := Nat.mul_le_mul hW hW
      _ = _ := by simp [pow_two]
  have hmul :=
    mordellEFxEffectiveSampleSchoolbookBitCost_le
      Cword p P Q m N sn sd
      (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud)
  calc
    _ ≤
      mordellEFxEffectiveFullPrimitiveOperationEnvelope
        p P Q m N sn sd
        (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) *
      Cword *
      (mordellEFxEffectiveSampleWorkspace
        p P Q m N sn sd
        (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud)) ^ 2 := hmul
    _ ≤
      mordellHalflineBothEPrimitiveEnvelopeMax
        p P Q m N sn sd un ud K *
      Cword *
      (mordellHalflineBothEWorkspaceMax
        p P Q m N sn sd un ud K) ^ 2 := by
      exact Nat.mul_le_mul
        (Nat.mul_le_mul hOp le_rfl) hWsq

/-- Positive-stream total cost is at most K times the common per-sample
maximum cost. -/
theorem mordellHalflinePositiveEStreamFullSchoolbookBitCost_le_uniform
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalfPositiveEStreamFullSchoolbookBitCost
      Cword p P Q m N sn sd un ud K ≤
    K *
      (mordellHalflineBothEPrimitiveEnvelopeMax
        p P Q m N sn sd un ud K *
       Cword *
       (mordellHalflineBothEWorkspaceMax
        p P Q m N sn sd un ud K) ^ 2) := by
  unfold mordellHalfPositiveEStreamFullSchoolbookBitCost
  calc
    _ ≤ ∑ ell ∈ Finset.range K,
        mordellHalflineBothEPrimitiveEnvelopeMax
          p P Q m N sn sd un ud K *
        Cword *
        (mordellHalflineBothEWorkspaceMax
          p P Q m N sn sd un ud K) ^ 2 := by
      apply Finset.sum_le_sum
      intro ell hell
      exact mordellHalflineSampleSchoolbookCost_le_uniform
        p P Q m N sn sd un ud K ell
        (mordellHalflinePositiveEPrimitiveEnvelope_le_max
          p P Q m N sn sd un ud K ell (Finset.mem_range.mp hell))
        (mordellHalflinePositiveEWorkspace_le_max
          p P Q m N sn sd un ud K ell (Finset.mem_range.mp hell))
        Cword
    _ = K *
        (mordellHalflineBothEPrimitiveEnvelopeMax
          p P Q m N sn sd un ud K *
         Cword *
         (mordellHalflineBothEWorkspaceMax
          p P Q m N sn sd un ud K) ^ 2) := by
      simp [Finset.sum_const, Finset.card_range, nsmul_eq_mul]

/-- Reflected-stream total cost has the same K-times-maximum bound. -/
theorem mordellHalflineNegativeEStreamFullSchoolbookBitCost_le_uniform
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalfNegativeEStreamFullSchoolbookBitCost
      Cword p P Q m N sn sd un ud K ≤
    K *
      (mordellHalflineBothEPrimitiveEnvelopeMax
        p P Q m N sn sd un ud K *
       Cword *
       (mordellHalflineBothEWorkspaceMax
        p P Q m N sn sd un ud K) ^ 2) := by
  unfold mordellHalfNegativeEStreamFullSchoolbookBitCost
  calc
    _ ≤ ∑ ell ∈ Finset.range K,
        mordellHalflineBothEPrimitiveEnvelopeMax
          p P Q m N sn sd un ud K *
        Cword *
        (mordellHalflineBothEWorkspaceMax
          p P Q m N sn sd un ud K) ^ 2 := by
      apply Finset.sum_le_sum
      intro ell hell
      have hOp :=
        mordellHalflineNegativeEPrimitiveEnvelope_le_max
          p P Q m N sn sd un ud K ell (Finset.mem_range.mp hell)
      have hW :=
        mordellHalflineNegativeEWorkspace_le_max
          p P Q m N sn sd un ud K ell (Finset.mem_range.mp hell)
      have hWsq :
          (mordellEFxEffectiveSampleWorkspace
            p P Q m N sn sd
            (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud)) ^ 2 ≤
          (mordellHalflineBothEWorkspaceMax
            p P Q m N sn sd un ud K) ^ 2 := by
        calc
          _ = _ * _ := by simp [pow_two]
          _ ≤ _ * _ := Nat.mul_le_mul hW hW
          _ = _ := by simp [pow_two]
      have hmul :=
        mordellEFxEffectiveSampleSchoolbookBitCost_le
          Cword p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud)
      calc
        _ ≤
          mordellEFxEffectiveFullPrimitiveOperationEnvelope
            p P Q m N sn sd
            (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) *
          Cword *
          (mordellEFxEffectiveSampleWorkspace
            p P Q m N sn sd
            (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud)) ^ 2 := hmul
        _ ≤
          mordellHalflineBothEPrimitiveEnvelopeMax
            p P Q m N sn sd un ud K *
          Cword *
          (mordellHalflineBothEWorkspaceMax
            p P Q m N sn sd un ud K) ^ 2 := by
          exact Nat.mul_le_mul (Nat.mul_le_mul hOp le_rfl) hWsq
    _ = K *
        (mordellHalflineBothEPrimitiveEnvelopeMax
          p P Q m N sn sd un ud K *
         Cword *
         (mordellHalflineBothEWorkspaceMax
          p P Q m N sn sd un ud K) ^ 2) := by
      simp [Finset.sum_const, Finset.card_range, nsmul_eq_mul]

/-- The complete positive/reflected E cost is bounded by exactly 2K
times the largest per-sample operation envelope and workspace squared. -/
theorem mordellHalfBothEStreamsFullSchoolbookBitCost_le_uniform
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalfBothEStreamsFullSchoolbookBitCost
      Cword p P Q m N sn sd un ud K ≤
    (2 * K) *
      mordellHalflineBothEPrimitiveEnvelopeMax
        p P Q m N sn sd un ud K *
      Cword *
      (mordellHalflineBothEWorkspaceMax
        p P Q m N sn sd un ud K) ^ 2 := by
  unfold mordellHalfBothEStreamsFullSchoolbookBitCost
  calc
    _ ≤
        K *
          (mordellHalflineBothEPrimitiveEnvelopeMax
            p P Q m N sn sd un ud K *
           Cword *
           (mordellHalflineBothEWorkspaceMax
            p P Q m N sn sd un ud K) ^ 2) +
        K *
          (mordellHalflineBothEPrimitiveEnvelopeMax
            p P Q m N sn sd un ud K *
           Cword *
           (mordellHalflineBothEWorkspaceMax
            p P Q m N sn sd un ud K) ^ 2) :=
      Nat.add_le_add
        (mordellHalflinePositiveEStreamFullSchoolbookBitCost_le_uniform
          Cword p P Q m N sn sd un ud K)
        (mordellHalflineNegativeEStreamFullSchoolbookBitCost_le_uniform
          Cword p P Q m N sn sd un ud K)
    _ = _ := by ring

/-- Combined half-line plus remainder schoolbook cost after compressing
the two sample-dependent E sums to one max over their actual 2K inputs. -/
def mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ)
    (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellHalfBothEStreamsFullSchoolbookBitCost
      Cword p P Q m N sn sd un ud K +
    mordellRemainderLiteralSourceSchoolbookBitCost
      Cword p P Q sn sd vn vd Jr

theorem mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ)
    (vn : ℤ) (vd Jr : ℕ) :
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
      Cword p P Q m N sn sd un ud K vn vd Jr ≤
      (2 * K) *
        mordellHalflineBothEPrimitiveEnvelopeMax
          p P Q m N sn sd un ud K *
        Cword *
        (mordellHalflineBothEWorkspaceMax
          p P Q m N sn sd un ud K) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
  unfold mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
  exact Nat.add_le_add
    (mordellHalfBothEStreamsFullSchoolbookBitCost_le_uniform
      Cword p P Q m N sn sd un ud K)
    (mordellRemainderLiteralSourceSchoolbookBitCost_le
      Cword p P Q sn sd vn vd Jr)

end ThreeTen
end DirichletDivisor
