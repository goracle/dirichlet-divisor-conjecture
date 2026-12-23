module

public import DirichletDivisor.FrequencyLocalized.MordellESelectorCutoffWordCost
public import DirichletDivisor.FrequencyLocalized.MordellEFixedPointCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Full bit-cost aggregation over the actual low half-line E samples

The half-line implementation evaluates exactly K positive shifted E words
and K reflected shifted E words. Their rational numerators are the literal
mordellHalfPositiveShiftNumerator and mordellHalfNegativeShiftNumerator
expressions, with common denominator 2*ud.

This module sums the full per-call effective E cost (core, rational/Machin/
sqrt constructors, selector and fallback cutoff) over those actual sample
lists. It does not replace their sample-dependent branch decisions or
workspaces by a hypothetical uniform query.

The remainder coefficient/weight module has a separate persistent
triangular rounded-product count. We convert that count to the same
16-primitive GFx.mulR schoolbook ledger, but keep its workspace Wrem
explicit: coefficient/weight constructor widths and their complete
integer constructor costs are a distinct next bridge.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## The exact per-sample full-E cost and its branch envelope -/

/-- The branch-dependent primitive-operation envelope from the full
effective dispatcher theorem. -/
def mordellEFxEffectiveFullPrimitiveOperationEnvelope
    (p P Q m N sn sd vn vd : ℕ) : ℕ :=
  if mordellWatsonSafeSelector N sn sd vn vd then
    19 * N ^ 2 + 2 * N + 16 +
      2 * mordellPiConstructionPrimitiveOperations P +
      2 * p + 2 * P + 2 * Q + 24 + 11
  else
    28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
      4 * mordellEntireCutoff sn sd vn vd m +
      mordellPiConstructionPrimitiveOperations P + 3 * p + P + 25 + 19

theorem mordellEFxEffectiveFullPrimitiveOperations_le_envelope
    (p P Q m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveFullPrimitiveOperations
      p P Q m N sn sd vn vd ≤
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd vn vd := by
  exact mordellEFxEffectiveFullPrimitiveOperations_le
    p P Q m N sn sd vn vd

/-- Full computed workspace of one effective E call at one exact rational
sample (vn/vd). -/
def mordellEFxEffectiveSampleWorkspace
    (p P Q m N sn sd vn vd : ℕ) : ℕ :=
  mordellEFxEffectiveFullWorkspaceBitBudget
    p P Q m N sn sd vn vd

/-- Complete schoolbook bit cost of one effective E call with its own
sample-dependent workspace substituted. -/
def mordellEFxEffectiveSampleSchoolbookBitCost
    (Cword p P Q m N sn sd vn vd : ℕ) : ℕ :=
  mordellEFxEffectiveFullSchoolbookBitCost
    Cword
    (mordellEFxEffectiveSampleWorkspace p P Q m N sn sd vn vd)
    p P Q m N sn sd vn vd

theorem mordellEFxEffectiveSampleSchoolbookBitCost_le
    (Cword p P Q m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveSampleSchoolbookBitCost
      Cword p P Q m N sn sd vn vd ≤
      mordellEFxEffectiveFullPrimitiveOperationEnvelope
        p P Q m N sn sd vn vd *
      Cword *
      (mordellEFxEffectiveSampleWorkspace
        p P Q m N sn sd vn vd) ^ 2 := by
  exact mordellEFxEffectiveFullSchoolbookBitCost_withWorkspace_le
    Cword p P Q m N sn sd vn vd

/-! ## Exact positive and reflected half-line sample streams -/

/-- Full primitive-operation count for all K positive shifted E samples,
using the exact rational sample numerator at each index. -/
def mordellHalfPositiveEStreamFullPrimitiveOperations
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  ∑ ell ∈ Finset.range K,
    mordellEFxEffectiveFullPrimitiveOperations
      p P Q m N sn sd
      (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud)

/-- Full primitive-operation count for all K reflected E samples. -/
def mordellHalfNegativeEStreamFullPrimitiveOperations
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  ∑ ell ∈ Finset.range K,
    mordellEFxEffectiveFullPrimitiveOperations
      p P Q m N sn sd
      (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud)

/-- Full schoolbook bit cost for all positive half-line E samples. Each
summand uses that sample's actual selected branch and computed workspace. -/
def mordellHalfPositiveEStreamFullSchoolbookBitCost
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  ∑ ell ∈ Finset.range K,
    mordellEFxEffectiveSampleSchoolbookBitCost
      Cword p P Q m N sn sd
      (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud)

/-- Full schoolbook bit cost for all reflected half-line E samples. -/
def mordellHalfNegativeEStreamFullSchoolbookBitCost
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  ∑ ell ∈ Finset.range K,
    mordellEFxEffectiveSampleSchoolbookBitCost
      Cword p P Q m N sn sd
      (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud)

/-- Positive-stream operation count is bounded by the sum of the exact
branch envelopes at its actual rational sample points. -/
theorem mordellHalfPositiveEStreamFullPrimitiveOperations_le
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalfPositiveEStreamFullPrimitiveOperations
      p P Q m N sn sd un ud K ≤
    ∑ ell ∈ Finset.range K,
      mordellEFxEffectiveFullPrimitiveOperationEnvelope
        p P Q m N sn sd
        (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) := by
  unfold mordellHalfPositiveEStreamFullPrimitiveOperations
  apply Finset.sum_le_sum
  intro ell hell
  exact mordellEFxEffectiveFullPrimitiveOperations_le_envelope
    p P Q m N sn sd
    (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud)

/-- The reflected-stream operation count has the analogous exact
sample-dependent branch-envelope bound. -/
theorem mordellHalfNegativeEStreamFullPrimitiveOperations_le
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalfNegativeEStreamFullPrimitiveOperations
      p P Q m N sn sd un ud K ≤
    ∑ ell ∈ Finset.range K,
      mordellEFxEffectiveFullPrimitiveOperationEnvelope
        p P Q m N sn sd
        (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) := by
  unfold mordellHalfNegativeEStreamFullPrimitiveOperations
  apply Finset.sum_le_sum
  intro ell hell
  exact mordellEFxEffectiveFullPrimitiveOperations_le_envelope
    p P Q m N sn sd
    (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud)

/-- Positive-stream schoolbook cost is bounded by the sum of the full
single-sample costs at its exact rational shifts. -/
theorem mordellHalfPositiveEStreamFullSchoolbookBitCost_le
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalfPositiveEStreamFullSchoolbookBitCost
      Cword p P Q m N sn sd un ud K ≤
    ∑ ell ∈ Finset.range K,
      mordellEFxEffectiveFullPrimitiveOperationEnvelope
        p P Q m N sn sd
        (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) *
      Cword *
      mordellEFxEffectiveSampleWorkspace
        p P Q m N sn sd
        (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) ^ 2 := by
  unfold mordellHalfPositiveEStreamFullSchoolbookBitCost
  apply Finset.sum_le_sum
  intro ell hell
  exact mordellEFxEffectiveSampleSchoolbookBitCost_le
    Cword p P Q m N sn sd
    (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud)

/-- Reflected-stream schoolbook cost has the corresponding samplewise
bound, with its own selector outcomes and workspaces. -/
theorem mordellHalfNegativeEStreamFullSchoolbookBitCost_le
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalfNegativeEStreamFullSchoolbookBitCost
      Cword p P Q m N sn sd un ud K ≤
    ∑ ell ∈ Finset.range K,
      mordellEFxEffectiveFullPrimitiveOperationEnvelope
        p P Q m N sn sd
        (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) *
      Cword *
      mordellEFxEffectiveSampleWorkspace
        p P Q m N sn sd
        (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) ^ 2 := by
  unfold mordellHalfNegativeEStreamFullSchoolbookBitCost
  apply Finset.sum_le_sum
  intro ell hell
  exact mordellEFxEffectiveSampleSchoolbookBitCost_le
    Cword p P Q m N sn sd
    (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud)

/-- Exact combined full-E operation count for the two streams entering
the positive and reflected half-line approximants. There are precisely
2K effective E calls, not a generic or enlarged query count. -/
def mordellHalfBothEStreamsFullPrimitiveOperations
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  mordellHalfPositiveEStreamFullPrimitiveOperations
      p P Q m N sn sd un ud K +
    mordellHalfNegativeEStreamFullPrimitiveOperations
      p P Q m N sn sd un ud K

/-- Combined half-line E operation bound, retaining each sample's
actual Nat/Bool branch decision and exact fallback cutoff. -/
theorem mordellHalfBothEStreamsFullPrimitiveOperations_le
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalfBothEStreamsFullPrimitiveOperations
      p P Q m N sn sd un ud K ≤
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud)) +
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud)) := by
  unfold mordellHalfBothEStreamsFullPrimitiveOperations
  exact Nat.add_le_add
    (mordellHalfPositiveEStreamFullPrimitiveOperations_le
      p P Q m N sn sd un ud K)
    (mordellHalfNegativeEStreamFullPrimitiveOperations_le
      p P Q m N sn sd un ud K)

/-- Combined schoolbook bit cost for the two actual half-line E sample
streams. -/
def mordellHalfBothEStreamsFullSchoolbookBitCost
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  mordellHalfPositiveEStreamFullSchoolbookBitCost
      Cword p P Q m N sn sd un ud K +
    mordellHalfNegativeEStreamFullSchoolbookBitCost
      Cword p P Q m N sn sd un ud K

/-- The combined full-E schoolbook bit cost is bounded by the sum of the
sample-specific branch envelopes and the sample-specific computed W². -/
theorem mordellHalfBothEStreamsFullSchoolbookBitCost_le
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalfBothEStreamsFullSchoolbookBitCost
      Cword p P Q m N sn sd un ud K ≤
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) *
        Cword *
        mordellEFxEffectiveSampleWorkspace
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) ^ 2) +
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) *
        Cword *
        mordellEFxEffectiveSampleWorkspace
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) ^ 2) := by
  unfold mordellHalfBothEStreamsFullSchoolbookBitCost
  exact Nat.add_le_add
    (mordellHalfPositiveEStreamFullSchoolbookBitCost_le
      Cword p P Q m N sn sd un ud K)
    (mordellHalfNegativeEStreamFullSchoolbookBitCost_le
      Cword p P Q m N sn sd un ud K)

/-! ## Persistent Taylor-remainder rounded-product core -/

/-- One GFx.mulR call costs sixteen signed-integer primitives in the
literal FixedPointArith implementation. -/
def mordellGFxMulRPrimitiveBitOperations : ℕ :=
  mordellGFxMulRPrimitiveOperations

/-- The persistent triangular coefficient table, factorial/rate powers,
weighted coefficient products, and final weighted sum contain the
previously certified number of rounded Gaussian products. -/
def mordellRemainderCorePrimitiveOperations (Jr : ℕ) : ℕ :=
  mordellGFxMulRPrimitiveBitOperations *
    mordellRemainderRoundedProductCount Jr

theorem mordellGFxMulRPrimitiveBitOperations_eq :
    mordellGFxMulRPrimitiveBitOperations = 16 := rfl

/-- The persistent remainder rounded-product core costs at most
32Jr²+32Jr signed-integer primitives. This is the operation count for the
GFx.mulR portion only; rational input and exact integer constructors are
not silently included. -/
theorem mordellRemainderCorePrimitiveOperations_le (Jr : ℕ) :
    mordellRemainderCorePrimitiveOperations Jr ≤
      32 * Jr ^ 2 + 32 * Jr := by
  unfold mordellRemainderCorePrimitiveOperations
  have h := mordellRemainderRoundedProductCount_le Jr
  calc
    16 * mordellRemainderRoundedProductCount Jr
        ≤ 16 * (2 * Jr ^ 2 + 2 * Jr) :=
      Nat.mul_le_mul_left 16 h
    _ = 32 * Jr ^ 2 + 32 * Jr := by ring

/-- Parametric schoolbook bit cost of the persistent remainder
GFx.mulR core under a Wrem-bit workspace contract. -/
def mordellRemainderCoreSchoolbookBitCost
    (Cword Wrem Jr : ℕ) : ℕ :=
  mordellRemainderCorePrimitiveOperations Jr *
    (Cword * Wrem ^ 2)

/-- Schoolbook bit-cost conversion of the remainder rounded-product core.
Wrem is explicit: the coefficient table, factorial/rate weights, and their
temporary products still need a combined raw-width certificate. -/
theorem mordellRemainderCoreSchoolbookBitCost_le
    (Cword Wrem Jr : ℕ) :
    mordellRemainderCoreSchoolbookBitCost Cword Wrem Jr ≤
      (32 * Jr ^ 2 + 32 * Jr) * Cword * Wrem ^ 2 := by
  unfold mordellRemainderCoreSchoolbookBitCost
  calc
    _ ≤ (32 * Jr ^ 2 + 32 * Jr) * (Cword * Wrem ^ 2) :=
      Nat.mul_le_mul_right _ (mordellRemainderCorePrimitiveOperations_le Jr)
    _ = _ := by ring

/-! ## Combined half-line plus remainder rounded-product accounting -/

/-- Count all full E-stream primitive operations plus the remainder's
rounded-product core primitives. The latter remains a separate term so a
future remainder workspace theorem can instantiate it independently. -/
def mordellHalfAndRemainderCorePrimitiveOperations
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K Jr : ℕ) : ℕ :=
  mordellHalfBothEStreamsFullPrimitiveOperations
      p P Q m N sn sd un ud K +
    mordellRemainderCorePrimitiveOperations Jr

/-- The combined operation ledger is bounded by the two exact sample
envelope sums plus the triangular remainder-core bound. -/
theorem mordellHalfAndRemainderCorePrimitiveOperations_le
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K Jr : ℕ) :
    mordellHalfAndRemainderCorePrimitiveOperations
      p P Q m N sn sd un ud K Jr ≤
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud)) +
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud)) +
      (32 * Jr ^ 2 + 32 * Jr) := by
  unfold mordellHalfAndRemainderCorePrimitiveOperations
  exact (Nat.add_le_add_right
    (mordellHalfBothEStreamsFullPrimitiveOperations_le
      p P Q m N sn sd un ud K) _).trans
      (Nat.add_le_add_left
        (mordellRemainderCorePrimitiveOperations_le Jr) _)


/-! ## Exact table and weighted-sum additions -/

/-- Rounded products accumulated in the persistent coefficient table
and in the factorial/rate-weighted sum have an exact closed form. The
table contributes 1+...+Jr; the per-weight stream contributes
3+...+(Jr+2). -/
theorem mordellRemainderRoundedProductCount_succ (Jr : ℕ) :
    mordellRemainderRoundedProductCount (Jr + 1) =
      mordellRemainderRoundedProductCount Jr + (2 * Jr + 4) := by
  unfold mordellRemainderRoundedProductCount
  rw [mordellCoefTableBuildRoundedProductCount_succ,
    mordellRapproxWeightAndAccumRoundedProductCount_succ]
  simp only [mordellCoefRecStepRoundedProductCount]
  omega

theorem mordellRemainderRoundedProductCount_eq (Jr : ℕ) :
    mordellRemainderRoundedProductCount Jr = Jr ^ 2 + 3 * Jr := by
  induction Jr with
  | zero =>
      simp [mordellRemainderRoundedProductCount,
        mordellCoefTableBuildRoundedProductCount,
        mordellRapproxWeightAndAccumRoundedProductCount]
  | succ Jr ih =>
      rw [mordellRemainderRoundedProductCount_succ, ih]
      ring

/-- Exact signed-integer primitive count for the GFx additions and
subtractions in the persistent table and weighted sum.

At table stage n, sumFx accumulates n+1 product words using n+1
GFx.add calls and the new diagonal entry uses one GFx.sub call.
The final Jr-term weighted sum uses Jr further GFx.add calls.
Each GFx.add/sub has two integer-coordinate primitives. -/
def mordellRemainderExactAddSubPrimitiveOperations : ℕ → ℕ
  | 0 => 0
  | Jr + 1 =>
      mordellRemainderExactAddSubPrimitiveOperations Jr +
        (2 * Jr + 6)

/-- The exact addition/subtraction primitive count is Jr²+5Jr. -/
theorem mordellRemainderExactAddSubPrimitiveOperations_eq (Jr : ℕ) :
    mordellRemainderExactAddSubPrimitiveOperations Jr =
      Jr ^ 2 + 5 * Jr := by
  induction Jr with
  | zero =>
      rfl
  | succ Jr ih =>
      simp only [mordellRemainderExactAddSubPrimitiveOperations]
      rw [ih]
      ring

/-- Total signed-integer primitive operations in the persistent
coefficient-table convolution, factorial/rate-weight product chains,
weighted coefficient products, and their exact sum/subtraction steps.
This does not include the separate rational coefficient-input constructors,
rateInv constructor, or factorial-word integer construction. -/
def mordellRemainderTableAndWeightPrimitiveOperations
    (Jr : ℕ) : ℕ :=
  16 * mordellRemainderRoundedProductCount Jr +
    mordellRemainderExactAddSubPrimitiveOperations Jr

/-- Closed-form primitive count of the persistent remainder arithmetic
core, including exact table/sum additions and subtractions. -/
theorem mordellRemainderTableAndWeightPrimitiveOperations_eq
    (Jr : ℕ) :
    mordellRemainderTableAndWeightPrimitiveOperations Jr =
      17 * Jr ^ 2 + 53 * Jr := by
  unfold mordellRemainderTableAndWeightPrimitiveOperations
  rw [mordellRemainderRoundedProductCount_eq,
    mordellRemainderExactAddSubPrimitiveOperations_eq]
  ring

/-- Schoolbook bit-cost model for the complete rounded-product plus
exact-addition remainder table/weight arithmetic under a Wrem-bit
workspace contract. -/
def mordellRemainderTableAndWeightSchoolbookBitCost
    (Cword Wrem Jr : ℕ) : ℕ :=
  mordellRemainderTableAndWeightPrimitiveOperations Jr *
    (Cword * Wrem ^ 2)

/-- Exact source-level operation count gives the following parametric
schoolbook bit-cost bound for the remainder arithmetic core. -/
theorem mordellRemainderTableAndWeightSchoolbookBitCost_le
    (Cword Wrem Jr : ℕ) :
    mordellRemainderTableAndWeightSchoolbookBitCost Cword Wrem Jr ≤
      (17 * Jr ^ 2 + 53 * Jr) * Cword * Wrem ^ 2 := by
  unfold mordellRemainderTableAndWeightSchoolbookBitCost
  rw [mordellRemainderTableAndWeightPrimitiveOperations_eq]
  exact le_of_eq (by ring)

/-- The half-line E streams plus the persistent remainder table and
weighted-sum arithmetic, with the latter's bit workspace still explicit. -/
def mordellHalfAndRemainderTableWeightPrimitiveOperations
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K Jr : ℕ) : ℕ :=
  mordellHalfBothEStreamsFullPrimitiveOperations
      p P Q m N sn sd un ud K +
    mordellRemainderTableAndWeightPrimitiveOperations Jr

/-- Combined primitive-operation bound for all actual half-line E samples
and the persistent remainder table/weight arithmetic. -/
theorem mordellHalfAndRemainderTableWeightPrimitiveOperations_le
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K Jr : ℕ) :
    mordellHalfAndRemainderTableWeightPrimitiveOperations
      p P Q m N sn sd un ud K Jr ≤
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud)) +
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud)) +
      (17 * Jr ^ 2 + 53 * Jr) := by
  unfold mordellHalfAndRemainderTableWeightPrimitiveOperations
  exact (Nat.add_le_add_right
    (mordellHalfBothEStreamsFullPrimitiveOperations_le
      p P Q m N sn sd un ud K) _).trans
      (Nat.add_le_add_left
        (by rw [mordellRemainderTableAndWeightPrimitiveOperations_eq])
        _)



/-- Combined schoolbook bit cost for both exact half-line E streams and
the persistent remainder table/weight arithmetic. The E samples use their
own computed workspaces; Wrem remains explicit for the remainder portion. -/
def mordellHalfAndRemainderTableWeightSchoolbookBitCost
    (Cword p P Q m N sn sd : ℕ) (un : ℤ)
    (ud K Jr Wrem : ℕ) : ℕ :=
  mordellHalfBothEStreamsFullSchoolbookBitCost
    Cword p P Q m N sn sd un ud K +
  mordellRemainderTableAndWeightSchoolbookBitCost Cword Wrem Jr

/-- Full sample-specific E cost plus the remainder table/weight schoolbook
cost, with its own explicit workspace contract. -/
theorem mordellHalfAndRemainderTableWeightSchoolbookBitCost_le
    (Cword p P Q m N sn sd : ℕ) (un : ℤ)
    (ud K Jr Wrem : ℕ) :
    mordellHalfAndRemainderTableWeightSchoolbookBitCost
      Cword p P Q m N sn sd un ud K Jr Wrem ≤
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) *
        Cword *
        mordellEFxEffectiveSampleWorkspace
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) ^ 2) +
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) *
        Cword *
        mordellEFxEffectiveSampleWorkspace
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) ^ 2) +
      (17 * Jr ^ 2 + 53 * Jr) * Cword * Wrem ^ 2 := by
  unfold mordellHalfAndRemainderTableWeightSchoolbookBitCost
  exact Nat.add_le_add
    (mordellHalfBothEStreamsFullSchoolbookBitCost_le
      Cword p P Q m N sn sd un ud K)
    (mordellRemainderTableAndWeightSchoolbookBitCost_le
      Cword Wrem Jr)



/-! ## Literal coefficient-input and factorial/rate constructor charges -/

/-- Upper bound for the primitive operations in one call to either
`mordellHCoefInputFx` or `mordellGaussCoefInputFx`, at any index
j≤Jr. The count assumes no sharing of `piFx P` between calls.

For the H word it includes piFx^j, 2^(P*j), j!, the two numerator/
denominator products, the scale-p numerator product, rdivG, and the
even-index phase work. For the G word it includes (-1)^k, piFx^k,
sn^k, 2^(P*k), sd^k, k!, their products, the scale-p numerator,
rdivG, and the parity/index work. The latter expression is the larger
envelope and is used for both streams. -/
def mordellCoefInputWordPrimitiveOperationEnvelope
    (p P Jr : ℕ) : ℕ :=
  mordellPiConstructionPrimitiveOperations P +
    P * Jr + 5 * Jr + p + 12

/-- Calls to the Gaussian input constructor: the initial g₀ word and one
new g_(n+1) word at each persistent coefficient-table stage. -/
def mordellCoefGaussianInputCallCount (Jr : ℕ) : ℕ :=
  Jr + 1

/-- Calls to the cosh input constructor: stage n uses h₁ through h_(n+1),
so a literal non-memoized execution makes 1+...+Jr calls. -/
def mordellCoefCoshInputCallCount (Jr : ℕ) : ℕ :=
  Jr * (Jr + 1) / 2

/-- Primitive-operation upper bound for all Gaussian and cosh coefficient
input calls made by the persistent triangular table. It deliberately
charges each function call independently, including its own piFx word. -/
def mordellCoefInputConstructorPrimitiveOperations
    (p P Jr : ℕ) : ℕ :=
  (mordellCoefGaussianInputCallCount Jr +
    mordellCoefCoshInputCallCount Jr) *
    mordellCoefInputWordPrimitiveOperationEnvelope p P Jr

/-- A weight index j calls ratInvFx once, including its own piFx and
sqrt2Fx/rational constructor; builds the one-word initial scale and exact
factorial word; and performs the factorial scale multiplication. The
j+1 reciprocal-rate chain and its two later rounded products are already
counted in mordellRemainderTableAndWeightPrimitiveOperations. -/
def mordellRemainderWeightConstructorPrimitiveOperationEnvelope
    (p P Q Jr : ℕ) : ℕ :=
  mordellPiConstructionPrimitiveOperations P +
    3 * p + P + 2 * Q + Jr + 14

/-- Literal per-index weight-constructor charge over all Jr weights.
No rateInv or piFx caching is assumed between distinct indices. -/
def mordellRemainderWeightConstructorPrimitiveOperations
    (p P Q Jr : ℕ) : ℕ :=
  Jr * mordellRemainderWeightConstructorPrimitiveOperationEnvelope
    p P Q Jr

/-- Full primitive-operation ledger for the concrete persistent
remainder table and weighted sum. It includes the rounded-product and
exact-addition core, every literal coefficient-input constructor call,
and every literal per-index rational factorial/rate constructor. -/
def mordellRemainderFullPrimitiveOperations
    (p P Q Jr : ℕ) : ℕ :=
  mordellRemainderTableAndWeightPrimitiveOperations Jr +
    mordellCoefInputConstructorPrimitiveOperations p P Jr +
    mordellRemainderWeightConstructorPrimitiveOperations p P Q Jr

/-- Expand the full remainder ledger into its three separately auditable
components. -/
theorem mordellRemainderFullPrimitiveOperations_eq
    (p P Q Jr : ℕ) :
    mordellRemainderFullPrimitiveOperations p P Q Jr =
      (17 * Jr ^ 2 + 53 * Jr) +
      (mordellCoefGaussianInputCallCount Jr +
        mordellCoefCoshInputCallCount Jr) *
        mordellCoefInputWordPrimitiveOperationEnvelope p P Jr +
      Jr * mordellRemainderWeightConstructorPrimitiveOperationEnvelope
        p P Q Jr := by
  unfold mordellRemainderFullPrimitiveOperations
    mordellCoefInputConstructorPrimitiveOperations
    mordellRemainderWeightConstructorPrimitiveOperations
  rw [mordellRemainderTableAndWeightPrimitiveOperations_eq]

/-- The full remainder's schoolbook bit-cost model under a Wrem-bit
contract covering coefficient powers/denominators, pi and rate inputs,
factorials, and all rounded-product temporaries. -/
def mordellRemainderFullSchoolbookBitCost
    (Cword Wrem p P Q Jr : ℕ) : ℕ :=
  mordellRemainderFullPrimitiveOperations p P Q Jr *
    (Cword * Wrem ^ 2)

/-- Full remainder bit-cost bound with the repeated constructor costs
included. Wrem is still explicit pending the raw width certificate for
the coefficient and factorial/rate construction trees. -/
theorem mordellRemainderFullSchoolbookBitCost_le
    (Cword Wrem p P Q Jr : ℕ) :
    mordellRemainderFullSchoolbookBitCost Cword Wrem p P Q Jr ≤
      mordellRemainderFullPrimitiveOperations p P Q Jr *
        Cword * Wrem ^ 2 := by
  unfold mordellRemainderFullSchoolbookBitCost
  exact le_of_eq (by ring)



/-- Complete half-line plus concrete remainder primitive count. The
remainder term includes its literal coefficient-input and per-weight
rational constructors, in addition to the rounded-product table/weight
core and exact additions/subtractions. -/
def mordellHalfAndRemainderFullPrimitiveOperations
    (p P Q m N sn sd : ℕ) (un : ℤ)
    (ud K Jr : ℕ) : ℕ :=
  mordellHalfBothEStreamsFullPrimitiveOperations
      p P Q m N sn sd un ud K +
    mordellRemainderFullPrimitiveOperations p P Q Jr

/-- The full half-line/remainder primitive bound retains the exact
positive and reflected sample branch envelopes, plus the explicit
remainder constructor-and-core ledger. -/
theorem mordellHalfAndRemainderFullPrimitiveOperations_le
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K Jr : ℕ) :
    mordellHalfAndRemainderFullPrimitiveOperations
      p P Q m N sn sd un ud K Jr ≤
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud)) +
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud)) +
      mordellRemainderFullPrimitiveOperations p P Q Jr := by
  unfold mordellHalfAndRemainderFullPrimitiveOperations
  exact Nat.add_le_add_right
    (mordellHalfBothEStreamsFullPrimitiveOperations_le
      p P Q m N sn sd un ud K) _

/-- Combined schoolbook bit-cost model for the two E streams and the full
literal remainder primitive ledger. Wrem covers every coefficient/rate/
factorial integer temporary; the E samples retain their own computed W. -/
def mordellHalfAndRemainderFullSchoolbookBitCost
    (Cword p P Q m N sn sd : ℕ) (un : ℤ)
    (ud K Jr Wrem : ℕ) : ℕ :=
  mordellHalfBothEStreamsFullSchoolbookBitCost
      Cword p P Q m N sn sd un ud K +
    mordellRemainderFullSchoolbookBitCost Cword Wrem p P Q Jr

/-- Combined bit-cost bound for both actual E sample streams and the full
remainder constructors/table/weight arithmetic. -/
theorem mordellHalfAndRemainderFullSchoolbookBitCost_le
    (Cword p P Q m N sn sd : ℕ) (un : ℤ)
    (ud K Jr Wrem : ℕ) :
    mordellHalfAndRemainderFullSchoolbookBitCost
      Cword p P Q m N sn sd un ud K Jr Wrem ≤
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) *
        Cword *
        mordellEFxEffectiveSampleWorkspace
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) ^ 2) +
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) *
        Cword *
        mordellEFxEffectiveSampleWorkspace
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) ^ 2) +
      mordellRemainderFullPrimitiveOperations p P Q Jr *
        Cword * Wrem ^ 2 := by
  unfold mordellHalfAndRemainderFullSchoolbookBitCost
  exact Nat.add_le_add
    (mordellHalfBothEStreamsFullSchoolbookBitCost_le
      Cword p P Q m N sn sd un ud K)
    (mordellRemainderFullSchoolbookBitCost_le
      Cword Wrem p P Q Jr)


end ThreeTen
end DirichletDivisor
