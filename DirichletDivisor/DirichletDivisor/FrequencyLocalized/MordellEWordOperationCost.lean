module

public import DirichletDivisor.FrequencyLocalized.MordellEProgramBitWidth

@[expose] public section

set_option linter.style.whitespace false

/-!
# Integer word-operation ledger for the effective Mordell E evaluator

This is the next layer after the branch-specific coordinate-width proofs.
It counts the actual integer arithmetic primitives inside the GFx evaluator,
including repeated construction of ratio/factor words.

The bit-cost conversion is deliberately parametric in W: under the contract
that every signed-integer operand and temporary in the charged core has at
most W bits, schoolbook multiplication and division cost O(W^2), while
addition, shifts, and power-of-two construction are absorbed by the same
quadratic envelope. A later workspace theorem must instantiate W for the
full chain temporaries; the present module does not silently identify a
final output width with a temporary width.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Primitive integer operations in one actual GFx.mulR.

Four coordinate products and two bilinear additions/subtractions build the
real/imaginary numerators. Each of the two literal GFx.rdiv calls is charged
five primitives: doubling its input, constructing the rounding bias,
adding that bias, constructing the dyadic divisor, and dividing. Thus the
literal, uncached source-expression charge is 4 + 2 + 2*5 = 16. -/
def mordellGFxMulRPrimitiveOperations : ℕ := 16

theorem mordellGFxMulRPrimitiveOperations_eq :
    mordellGFxMulRPrimitiveOperations = 16 := by
  norm_num [mordellGFxMulRPrimitiveOperations]

/-- Exact coordinatewise GFx.add or GFx.sub performs two signed-integer
additions/subtractions. -/
def mordellGFxAddPrimitiveOperations : ℕ := 2

theorem mordellGFxAddPrimitiveOperations_eq :
    mordellGFxAddPrimitiveOperations = 2 := by
  rfl

/-- One literal rdivG call performs four signed-integer primitives:
two doublings, the numerator addition, and the integer quotient. -/
def mordellRdivGPrimitiveOperations : ℕ := 4

theorem mordellRdivGPrimitiveOperations_eq :
    mordellRdivGPrimitiveOperations = 4 := by
  rfl

/-- Triangular number of factors rebuilt by evaluating every prefix
independently: sum_{m<N} m. -/
def mordellTriangularRebuildCount : ℕ → ℕ
  | 0 => 0
  | N + 1 => mordellTriangularRebuildCount N + N

theorem mordellTriangularRebuildCount_le (N : ℕ) :
    mordellTriangularRebuildCount N ≤ N ^ 2 := by
  induction N with
  | zero =>
      simp [mordellTriangularRebuildCount]
  | succ N ih =>
      simp only [mordellTriangularRebuildCount]
      nlinarith

/-- In watsonFx, every prefix watsonPh m is recomputed for m<N.
Each generated factor (2*j+1)*rhoRe costs three integer operations:
doubling j, adding one, and multiplying by rhoRe. -/
def mordellWatsonFactorWordPrimitiveOperations (N : ℕ) : ℕ :=
  3 * mordellTriangularRebuildCount N

theorem mordellWatsonFactorWordPrimitiveOperations_le (N : ℕ) :
    mordellWatsonFactorWordPrimitiveOperations N ≤ 3 * N ^ 2 := by
  exact Nat.mul_le_mul_left 3 (mordellTriangularRebuildCount_le N)

/-- Primitive integer-operation count for the Watson E core:
all rounded Gaussian products, the N exact sumFx additions, and every
recomputed index-dependent factor word. -/
def mordellWatsonCorePrimitiveOperations (N : ℕ) : ℕ :=
  mordellGFxMulRPrimitiveOperations *
      GFx.watsonFxRoundedProductCount N +
    mordellGFxAddPrimitiveOperations * N +
    mordellWatsonFactorWordPrimitiveOperations N

/-- The Watson core has an explicit quadratic primitive-operation bound. -/
theorem mordellWatsonCorePrimitiveOperations_le (N : ℕ) :
    mordellWatsonCorePrimitiveOperations N ≤
      19 * N ^ 2 + 2 * N + 16 := by
  have hmul := GFx.watsonFxRoundedProductCount_le N
  have hfactor := mordellWatsonFactorWordPrimitiveOperations_le N
  unfold mordellWatsonCorePrimitiveOperations
    mordellGFxMulRPrimitiveOperations
    mordellGFxAddPrimitiveOperations
  dsimp [mordellWatsonFactorWordPrimitiveOperations]
  calc
    _ ≤ 16 * (N ^ 2 + 1) + 2 * N + 3 * N ^ 2 := by
      exact Nat.add_le_add
        (Nat.add_le_add
          (Nat.mul_le_mul_left 16 hmul) le_rfl)
        hfactor
    _ = 19 * N ^ 2 + 2 * N + 16 := by ring

/-- Ratio words built by entireFx: at each output index k, both the
even and odd chains independently construct all k earlier ratios.
An even ratio costs 4 operations for rdivG and one for j+1.
An odd ratio costs 4 for rdivG, two for 2*j+3, and one for 2*wFx.
The combined charge per triangular pair is therefore 5+7=12. -/
def mordellEntireRatioWordPrimitiveOperations (K : ℕ) : ℕ :=
  12 * mordellTriangularRebuildCount K

theorem mordellEntireRatioWordPrimitiveOperations_le (K : ℕ) :
    mordellEntireRatioWordPrimitiveOperations K ≤ 12 * K ^ 2 := by
  exact Nat.mul_le_mul_left 12 (mordellTriangularRebuildCount_le K)

/-- Primitive integer-operation count for the entire-series E core:
all two-chain rounded products, K pairwise even/odd additions, K sumFx
accumulation additions, and every rebuilt even/odd ratio word. -/
def mordellEntireCorePrimitiveOperations (K : ℕ) : ℕ :=
  mordellGFxMulRPrimitiveOperations *
      GFx.entireFxRoundedProductCount K +
    mordellGFxAddPrimitiveOperations * (2 * K) +
    mordellEntireRatioWordPrimitiveOperations K

/-- The entire-series core has an explicit quadratic primitive-operation
bound. This includes the non-cached ratio-word constructions. -/
theorem mordellEntireCorePrimitiveOperations_le (K : ℕ) :
    mordellEntireCorePrimitiveOperations K ≤
      28 * K ^ 2 + 4 * K := by
  have hmul := GFx.entireFxRoundedProductCount_le K
  have hratio := mordellEntireRatioWordPrimitiveOperations_le K
  unfold mordellEntireCorePrimitiveOperations
    mordellGFxMulRPrimitiveOperations
    mordellGFxAddPrimitiveOperations
  calc
    _ ≤ 16 * K ^ 2 + 2 * (2 * K) + 12 * K ^ 2 := by
      exact Nat.add_le_add
        (Nat.add_le_add
          (Nat.mul_le_mul_left 16 hmul) le_rfl)
        hratio
    _ = 28 * K ^ 2 + 4 * K := by ring

/-- Primitive-operation count of the actual Nat/Bool E dispatcher core.
The one-time rational constructors, selector, cutoff, Machin pi word, and
initial square-root words are intentionally separate addends for the next
input-construction ledger. -/
def mordellEFxEffectiveCorePrimitiveOperations
    (m N sn sd vn vd : ℕ) : ℕ :=
  if mordellWatsonSafeSelector N sn sd vn vd then
    mordellWatsonCorePrimitiveOperations N
  else
    mordellEntireCorePrimitiveOperations
      (mordellEntireCutoff sn sd vn vd m)

/-- Branch-dependent quadratic primitive-operation envelope for the actual
effective E core. -/
theorem mordellEFxEffectiveCorePrimitiveOperations_le
    (m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveCorePrimitiveOperations m N sn sd vn vd ≤
      if mordellWatsonSafeSelector N sn sd vn vd then
        19 * N ^ 2 + 2 * N + 16
      else
        28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
          4 * mordellEntireCutoff sn sd vn vd m := by
  by_cases hsel : mordellWatsonSafeSelector N sn sd vn vd
  · simp [mordellEFxEffectiveCorePrimitiveOperations, hsel]
    exact mordellWatsonCorePrimitiveOperations_le N
  · simp [mordellEFxEffectiveCorePrimitiveOperations, hsel]
    exact mordellEntireCorePrimitiveOperations_le
      (mordellEntireCutoff sn sd vn vd m)

/-- Schoolbook bit cost of one signed-integer primitive under a W-bit
workspace contract. The constant Cword absorbs the fixed implementation
constant for the chosen schoolbook multiplication/division routines. -/
def mordellEWordPrimitiveBitCost (Cword W : ℕ) : ℕ :=
  Cword * W ^ 2

/-- Parametric schoolbook cost of the Watson E core under a uniform
W-bit workspace contract for every integer primitive. -/
def mordellWatsonCoreSchoolbookBitCost
    (Cword W N : ℕ) : ℕ :=
  mordellWatsonCorePrimitiveOperations N *
    mordellEWordPrimitiveBitCost Cword W

theorem mordellWatsonCoreSchoolbookBitCost_le
    (Cword W N : ℕ) :
    mordellWatsonCoreSchoolbookBitCost Cword W N ≤
      (19 * N ^ 2 + 2 * N + 16) * Cword * W ^ 2 := by
  unfold mordellWatsonCoreSchoolbookBitCost
    mordellEWordPrimitiveBitCost
  calc
    _ ≤ (19 * N ^ 2 + 2 * N + 16) * (Cword * W ^ 2) :=
      Nat.mul_le_mul_right _ (mordellWatsonCorePrimitiveOperations_le N)
    _ = (19 * N ^ 2 + 2 * N + 16) * Cword * W ^ 2 := by ring

/-- Parametric schoolbook cost of the entire-series E core under a
uniform W-bit workspace contract. -/
def mordellEntireCoreSchoolbookBitCost
    (Cword W K : ℕ) : ℕ :=
  mordellEntireCorePrimitiveOperations K *
    mordellEWordPrimitiveBitCost Cword W

theorem mordellEntireCoreSchoolbookBitCost_le
    (Cword W K : ℕ) :
    mordellEntireCoreSchoolbookBitCost Cword W K ≤
      (28 * K ^ 2 + 4 * K) * Cword * W ^ 2 := by
  unfold mordellEntireCoreSchoolbookBitCost
    mordellEWordPrimitiveBitCost
  calc
    _ ≤ (28 * K ^ 2 + 4 * K) * (Cword * W ^ 2) :=
      Nat.mul_le_mul_right _ (mordellEntireCorePrimitiveOperations_le K)
    _ = (28 * K ^ 2 + 4 * K) * Cword * W ^ 2 := by ring

/-- Parametric bit cost for the actual Nat/Bool E dispatcher core. -/
def mordellEFxEffectiveCoreSchoolbookBitCost
    (Cword W m N sn sd vn vd : ℕ) : ℕ :=
  mordellEFxEffectiveCorePrimitiveOperations m N sn sd vn vd *
    mordellEWordPrimitiveBitCost Cword W

theorem mordellEFxEffectiveCoreSchoolbookBitCost_le
    (Cword W m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveCoreSchoolbookBitCost
      Cword W m N sn sd vn vd ≤
      (if mordellWatsonSafeSelector N sn sd vn vd then
        19 * N ^ 2 + 2 * N + 16
       else
        28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
          4 * mordellEntireCutoff sn sd vn vd m) *
        Cword * W ^ 2 := by
  unfold mordellEFxEffectiveCoreSchoolbookBitCost
    mordellEWordPrimitiveBitCost
  calc
    _ ≤
        (if mordellWatsonSafeSelector N sn sd vn vd then
          19 * N ^ 2 + 2 * N + 16
         else
          28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
            4 * mordellEntireCutoff sn sd vn vd m) *
          (Cword * W ^ 2) :=
      Nat.mul_le_mul_right _ (
        mordellEFxEffectiveCorePrimitiveOperations_le
          m N sn sd vn vd)
    _ = _ := by ring

end ThreeTen
end DirichletDivisor
