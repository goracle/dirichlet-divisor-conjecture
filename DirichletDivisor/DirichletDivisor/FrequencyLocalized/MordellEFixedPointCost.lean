module

public import DirichletDivisor.FrequencyLocalized.MordellESelector

@[expose] public section

set_option linter.style.whitespace false

/-!
# Structural rounded-product cost of the effective Mordell E evaluator

This ledger counts calls to `GFx.mulR` in the two actual E-series programs.
It is deliberately a primitive-operation count, not yet a bit-cost theorem:
integer quotient/square-root construction, the rational input words, and
the bit width of intermediate integers are charged separately.

For the Watson program, the m-th term `watsonPh m` has m rounded products;
the outer multiplication by the reciprocal-rate word contributes one more.
For the entire-series program, each output index k independently evaluates
two length-k multiplicative chains, so the total is
2 * sum_{k<K} k rounded products.
-/

namespace DirichletDivisor
namespace ThreeTen

namespace GFx

/-- Rounded products in the recursively generated m-th Watson power. -/
def watsonPhRoundedProductCount : ℕ → ℕ
  | 0 => 0
  | n + 1 => watsonPhRoundedProductCount n + 1

@[simp] theorem watsonPhRoundedProductCount_eq (n : ℕ) :
    watsonPhRoundedProductCount n = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [watsonPhRoundedProductCount, ih]

/-- Rounded products in `watsonFx`: all independently generated powers
`watsonPh m` for m < N, plus its final multiplication by `that`. -/
def watsonFxRoundedProductCount : ℕ → ℕ
  | 0 => 1
  | n + 1 => watsonFxRoundedProductCount n + n

/-- The incremental cost is exactly the new `watsonPh n` chain. -/
theorem watsonFxRoundedProductCount_succ (n : ℕ) :
    watsonFxRoundedProductCount (n + 1) =
      watsonFxRoundedProductCount n + watsonPhRoundedProductCount n := by
  simp [watsonFxRoundedProductCount, watsonPhRoundedProductCount_eq]

/-- A simple quadratic upper bound for the Watson rounded-product count. -/
theorem watsonFxRoundedProductCount_le (N : ℕ) :
    watsonFxRoundedProductCount N ≤ N ^ 2 + 1 := by
  induction N with
  | zero =>
      simp [watsonFxRoundedProductCount]
  | succ N ih =>
      simp only [watsonFxRoundedProductCount]
      nlinarith

/-- Rounded products in one length-k multiplicative chain. -/
def chainFxRoundedProductCount : ℕ → ℕ
  | 0 => 0
  | n + 1 => chainFxRoundedProductCount n + 1

@[simp] theorem chainFxRoundedProductCount_eq (n : ℕ) :
    chainFxRoundedProductCount n = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [chainFxRoundedProductCount, ih]

/-- Rounded products in `entireFx`. For each k < K, the even and odd
chains each perform k rounded products. The addition between the chains and
the accumulation into `sumFx` are exact GFx additions. -/
def entireFxRoundedProductCount : ℕ → ℕ
  | 0 => 0
  | K + 1 => entireFxRoundedProductCount K + 2 * K

/-- The entire-series count adds the two length-K chains at each new index. -/
theorem entireFxRoundedProductCount_succ (K : ℕ) :
    entireFxRoundedProductCount (K + 1) =
      entireFxRoundedProductCount K +
        chainFxRoundedProductCount K + chainFxRoundedProductCount K := by
  simp [entireFxRoundedProductCount, chainFxRoundedProductCount_eq]

/-- The entire-series rounded-product count is at most K squared. -/
theorem entireFxRoundedProductCount_le (K : ℕ) :
    entireFxRoundedProductCount K ≤ K ^ 2 := by
  induction K with
  | zero =>
      simp [entireFxRoundedProductCount]
  | succ K ih =>
      simp only [entireFxRoundedProductCount]
      nlinarith

end GFx

/-- Rounded-product count of the actual Nat/Bool E dispatcher. The selector
chooses the same Watson and entire programs as `mordellEFxEffective`. -/
def mordellEFxEffectiveRoundedProductCount
    (m N sn sd vn vd : ℕ) : ℕ :=
  if mordellWatsonSafeSelector N sn sd vn vd then
    GFx.watsonFxRoundedProductCount N
  else
    GFx.entireFxRoundedProductCount
      (mordellEntireCutoff sn sd vn vd m)

/-- The selector-dependent rounded-product count is bounded by the square of
the active series length (plus one for the Watson final product). -/
theorem mordellEFxEffectiveRoundedProductCount_le
    (m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveRoundedProductCount m N sn sd vn vd ≤
      if mordellWatsonSafeSelector N sn sd vn vd then N ^ 2 + 1
      else (mordellEntireCutoff sn sd vn vd m) ^ 2 := by
  by_cases hsel : mordellWatsonSafeSelector N sn sd vn vd
  · simp [mordellEFxEffectiveRoundedProductCount, hsel]
    exact GFx.watsonFxRoundedProductCount_le N
  · simp [mordellEFxEffectiveRoundedProductCount, hsel]
    exact GFx.entireFxRoundedProductCount_le
      (mordellEntireCutoff sn sd vn vd m)

/-- On the Watson branch, the effective E word has at most N²+1 rounded
products. The integer selector itself is not charged as a rounded product. -/
theorem mordellEFxEffectiveRoundedProductCount_watson_le
    (m N sn sd vn vd : ℕ)
    (hsel : mordellWatsonSafeSelector N sn sd vn vd = true) :
    mordellEFxEffectiveRoundedProductCount m N sn sd vn vd ≤ N ^ 2 + 1 := by
  rw [mordellEFxEffectiveRoundedProductCount, hsel]
  exact GFx.watsonFxRoundedProductCount_le N

/-- On the entire fallback, the effective E word has at most K² rounded
products, where K is the computable integer cutoff. -/
theorem mordellEFxEffectiveRoundedProductCount_entire_le
    (m N sn sd vn vd : ℕ)
    (hsel : mordellWatsonSafeSelector N sn sd vn vd = false) :
    mordellEFxEffectiveRoundedProductCount m N sn sd vn vd ≤
      (mordellEntireCutoff sn sd vn vd m) ^ 2 := by
  rw [mordellEFxEffectiveRoundedProductCount, hsel]
  exact GFx.entireFxRoundedProductCount_le
    (mordellEntireCutoff sn sd vn vd m)

end ThreeTen
end DirichletDivisor
