module

public import DirichletDivisor.FrequencyLocalized.MordellECoreWorkspaceCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Machin-pi and rational E-input word-operation ledger

This module charges the literal integer constructors used before the
iterative E core. The Machin evaluator is not assumed to cache powers or
share its result between separate source occurrences: the Watson branch
constructs piFx independently in rhoRe and ratInvRe, while the entire
branch constructs it once in wFxRat.

The counts use the same integer-word primitive convention as the E-core
ledger. The selector and entire cutoff arithmetic remain separate.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Literal Machin evaluator -/

/-- Conservative operation count for one summand of atanInvFx P m P.
It charges rebuilding 2^P, the power m^(2k+1), the alternating sign
(-1)^k, odd-denominator construction, integer division, signed term
multiplication, and accumulation. -/
def mordellAtanInvTermPrimitiveOperations
    (P k : ℕ) : ℕ :=
  P + (2 * k + 1) + k + 5

/-- Literal operation count for atanInvFx P m P, with no caching between
summands. -/
def mordellAtanInvPrimitiveOperations (P : ℕ) : ℕ :=
  ∑ k ∈ Finset.range P,
    mordellAtanInvTermPrimitiveOperations P k

/-- Each term in an atanInvFx sum costs at most 4P+5 word operations. -/
theorem mordellAtanInvTermPrimitiveOperations_le
    (P k : ℕ) (hk : k < P) :
    mordellAtanInvTermPrimitiveOperations P k ≤ 4 * P + 5 := by
  dsimp [mordellAtanInvTermPrimitiveOperations]
  omega

/-- One literal atanInvFx P m P construction costs at most
P(4P+5) word operations. -/
theorem mordellAtanInvPrimitiveOperations_le (P : ℕ) :
    mordellAtanInvPrimitiveOperations P ≤ P * (4 * P + 5) := by
  unfold mordellAtanInvPrimitiveOperations
  calc
    _ ≤ ∑ k ∈ Finset.range P, (4 * P + 5) := by
      apply Finset.sum_le_sum
      intro k hk
      exact mordellAtanInvTermPrimitiveOperations_le P k
        (Finset.mem_range.mp hk)
    _ = P * (4 * P + 5) := by
      simp [Finset.sum_const, Finset.card_range, nsmul_eq_mul]

/-- Literal Machin formula: two length-P arctangent sums, two scale
multiplications, and one subtraction. -/
def mordellPiConstructionPrimitiveOperations (P : ℕ) : ℕ :=
  2 * mordellAtanInvPrimitiveOperations P + 3

/-- The uncached Machin evaluator has an explicit quadratic operation
bound, charging the repeated construction of 2^P in each summand. -/
theorem mordellPiConstructionPrimitiveOperations_le (P : ℕ) :
    mordellPiConstructionPrimitiveOperations P ≤
      8 * P ^ 2 + 10 * P + 3 := by
  have h := mordellAtanInvPrimitiveOperations_le P
  unfold mordellPiConstructionPrimitiveOperations
  calc
    _ ≤ 2 * (P * (4 * P + 5)) + 3 :=
      Nat.add_le_add_right (Nat.mul_le_mul_left 2 h) 3
    _ = 8 * P ^ 2 + 10 * P + 3 := by ring

/-! ## Rational constructor operation counts -/

/-- Operation count for rhoRe after its piFx word is available.
The two dyadic words are built in p and P doubling steps. The numerator
and denominator each contain four integer products (including the two
squares), followed by the four literal rdivG primitives. -/
def mordellRhoReConstructorPrimitiveOperations
    (p P : ℕ) : ℕ :=
  p + P + 12

/-- Operation count for ratInvRe after its piFx word is available.
This includes the p- and P-scale dyadic words, the Q-scale dyadic
denominator, the sqrt2Fx Q construction, six rational products, and
the four literal rdivG primitives. -/
def mordellRatInvReConstructorPrimitiveOperations
    (p P Q : ℕ) : ℕ :=
  p + P + 2 * Q + 12

/-- Operation count for wFxRat after its piFx word is available.
It includes both dyadic scale words, the numerator and denominator
products (including the two squares), and one literal rdivG. -/
def mordellWFxRatConstructorPrimitiveOperations
    (p P : ℕ) : ℕ :=
  p + P + 11

/-- Operation count for sqrtRatFx p n d: build 4^p by p repeated
multiplications, multiply the radicand by it, divide by d, and take the
integer square root. -/
def mordellSqrtRatFxConstructorPrimitiveOperations (p : ℕ) : ℕ :=
  p + 3

/-- The full input-construction charge of the actual Watson branch.
There are two independent Machin piFx computations in the source:
one in rhoRe and another in ratInvRe. -/
def mordellWatsonEInputConstructorPrimitiveOperations
    (p P Q : ℕ) : ℕ :=
  2 * mordellPiConstructionPrimitiveOperations P +
    mordellRhoReConstructorPrimitiveOperations p P +
    mordellRatInvReConstructorPrimitiveOperations p P Q

/-- The full input-construction charge of the actual entire-series branch.
The source computes piFx once for wFxRat, then constructs E0 and O0.
The O0 setup includes the rational numerator/denominator products and
two sign changes for its two coordinates. -/
def mordellEntireEInputConstructorPrimitiveOperations
    (p P : ℕ) : ℕ :=
  mordellPiConstructionPrimitiveOperations P +
    mordellWFxRatConstructorPrimitiveOperations p P +
    mordellSqrtRatFxConstructorPrimitiveOperations p + 1 +
    (mordellSqrtRatFxConstructorPrimitiveOperations p + 7)

/-- Closed form for the Watson constructor count. -/
theorem mordellWatsonEInputConstructorPrimitiveOperations_eq
    (p P Q : ℕ) :
    mordellWatsonEInputConstructorPrimitiveOperations p P Q =
      2 * mordellPiConstructionPrimitiveOperations P +
        2 * p + 2 * P + 2 * Q + 24 := by
  simp [mordellWatsonEInputConstructorPrimitiveOperations,
    mordellRhoReConstructorPrimitiveOperations,
    mordellRatInvReConstructorPrimitiveOperations]
  ring

/-- Closed form for the entire-series constructor count. -/
theorem mordellEntireEInputConstructorPrimitiveOperations_eq
    (p P : ℕ) :
    mordellEntireEInputConstructorPrimitiveOperations p P =
      mordellPiConstructionPrimitiveOperations P + 3 * p + P + 25 := by
  simp [mordellEntireEInputConstructorPrimitiveOperations,
    mordellWFxRatConstructorPrimitiveOperations,
    mordellSqrtRatFxConstructorPrimitiveOperations]
  ring

/-! ## The actual effective dispatcher -/

/-- Input-construction operations selected by the same Nat/Bool selector
as mordellEFxEffective. The selector and integer cutoff comparisons are
separately charged later; this definition counts the branch payload. -/
def mordellEFxEffectiveInputConstructorPrimitiveOperations
    (p P Q N sn sd vn vd : ℕ) : ℕ :=
  if mordellWatsonSafeSelector N sn sd vn vd then
    mordellWatsonEInputConstructorPrimitiveOperations p P Q
  else
    mordellEntireEInputConstructorPrimitiveOperations p P

/-- The constructor charge of the actual branch has the explicit
branch-dependent upper bound below, without assuming pi caching. -/
theorem mordellEFxEffectiveInputConstructorPrimitiveOperations_le
    (p P Q N sn sd vn vd : ℕ) :
    mordellEFxEffectiveInputConstructorPrimitiveOperations
      p P Q N sn sd vn vd ≤
      if mordellWatsonSafeSelector N sn sd vn vd then
        2 * mordellPiConstructionPrimitiveOperations P +
          2 * p + 2 * P + 2 * Q + 24
      else
        mordellPiConstructionPrimitiveOperations P + 3 * p + P + 25 := by
  by_cases hsel : mordellWatsonSafeSelector N sn sd vn vd
  · simp [mordellEFxEffectiveInputConstructorPrimitiveOperations, hsel,
      mordellWatsonEInputConstructorPrimitiveOperations_eq]
  · simp [mordellEFxEffectiveInputConstructorPrimitiveOperations, hsel,
      mordellEntireEInputConstructorPrimitiveOperations_eq]

/-- Complete branch-dependent word-operation count for the iterative E
core plus all rational/Machin/square-root input constructors. The Nat
selector and integer cutoff arithmetic are intentionally still separate. -/
def mordellEFxEffectiveCoreAndInputPrimitiveOperations
    (p P Q m N sn sd vn vd : ℕ) : ℕ :=
  mordellEFxEffectiveCorePrimitiveOperations m N sn sd vn vd +
    mordellEFxEffectiveInputConstructorPrimitiveOperations
      p P Q N sn sd vn vd

/-- The combined E-core and input-construction count has the explicit
branch-dependent upper bound below. -/
theorem mordellEFxEffectiveCoreAndInputPrimitiveOperations_le
    (p P Q m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveCoreAndInputPrimitiveOperations
      p P Q m N sn sd vn vd ≤
      (if mordellWatsonSafeSelector N sn sd vn vd then
        19 * N ^ 2 + 2 * N + 16 +
          2 * mordellPiConstructionPrimitiveOperations P +
          2 * p + 2 * P + 2 * Q + 24
       else
        28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
          4 * mordellEntireCutoff sn sd vn vd m +
          mordellPiConstructionPrimitiveOperations P + 3 * p + P + 25) := by
  have hcore :=
    mordellEFxEffectiveCorePrimitiveOperations_le m N sn sd vn vd
  have hinput :=
    mordellEFxEffectiveInputConstructorPrimitiveOperations_le
      p P Q N sn sd vn vd
  unfold mordellEFxEffectiveCoreAndInputPrimitiveOperations
  by_cases hsel : mordellWatsonSafeSelector N sn sd vn vd
  · simp [mordellEFxEffectiveCorePrimitiveOperations,
      mordellEFxEffectiveInputConstructorPrimitiveOperations,
      mordellWatsonEInputConstructorPrimitiveOperations_eq, hsel]
      at hcore hinput ⊢
    first | omega | linarith | exact Nat.add_le_add hcore hinput
  · simp [mordellEFxEffectiveCorePrimitiveOperations,
      mordellEFxEffectiveInputConstructorPrimitiveOperations,
      mordellEntireEInputConstructorPrimitiveOperations_eq, hsel]
      at hcore hinput ⊢
    first | omega | linarith | exact Nat.add_le_add hcore hinput

/-- Schoolbook bit-cost conversion for the combined E core and input
constructors under a uniform W-bit contract. -/
def mordellEFxEffectiveCoreAndInputSchoolbookBitCost
    (Cword W p P Q m N sn sd vn vd : ℕ) : ℕ :=
  mordellEFxEffectiveCoreAndInputPrimitiveOperations
    p P Q m N sn sd vn vd * (Cword * W ^ 2)

theorem mordellEFxEffectiveCoreAndInputSchoolbookBitCost_le
    (Cword W p P Q m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveCoreAndInputSchoolbookBitCost
      Cword W p P Q m N sn sd vn vd ≤
      (if mordellWatsonSafeSelector N sn sd vn vd then
        19 * N ^ 2 + 2 * N + 16 +
          2 * mordellPiConstructionPrimitiveOperations P +
          2 * p + 2 * P + 2 * Q + 24
       else
        28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
          4 * mordellEntireCutoff sn sd vn vd m +
          mordellPiConstructionPrimitiveOperations P + 3 * p + P + 25) *
      Cword * W ^ 2 := by
  unfold mordellEFxEffectiveCoreAndInputSchoolbookBitCost
  calc
    _ ≤
        (if mordellWatsonSafeSelector N sn sd vn vd then
          19 * N ^ 2 + 2 * N + 16 +
            2 * mordellPiConstructionPrimitiveOperations P +
            2 * p + 2 * P + 2 * Q + 24
         else
          28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
            4 * mordellEntireCutoff sn sd vn vd m +
            mordellPiConstructionPrimitiveOperations P + 3 * p + P + 25) *
          (Cword * W ^ 2) :=
      Nat.mul_le_mul_right _ (
        mordellEFxEffectiveCoreAndInputPrimitiveOperations_le
          p P Q m N sn sd vn vd)
    _ = _ := by ring

end ThreeTen
end DirichletDivisor
