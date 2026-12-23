module

public import DirichletDivisor.FrequencyLocalized.MordellESelector
public import DirichletDivisor.FrequencyLocalized.MordellHalfFixedPoint
public import DirichletDivisor.FrequencyLocalized.MordellRemainderFixedPoint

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

/-- The actual Watson program performs one rounded multiplication at
each positive index. This equation exposes the constructor counted below. -/
theorem watsonPh_succ_shape (p : ℕ) (rhoRe : ℤ) (n : ℕ) :
    watsonPh p rhoRe (n + 1) =
      mulR p (watsonPh p rhoRe n)
        ⟨0, (2 * (n : ℤ) + 1) * rhoRe⟩ := rfl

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

/-- The actual entire-series chain performs one rounded multiplication
at each positive index. -/
theorem chainFx_succ_shape (p : ℕ) (ch : ℕ → GFx)
    (T0 : GFx) (n : ℕ) :
    chainFx p ch T0 (n + 1) =
      mulR p (chainFx p ch T0 n) (ch n) := rfl

/-- One additional entire-series output index appends the two independently
computed multiplicative chains using exact fixed-point addition. -/
theorem entireFx_succ_shape
    (p : ℕ) (wFx : ℤ) (E0 O0 : GFx) (K : ℕ) :
    entireFx p wFx E0 O0 (K + 1) =
      add (entireFx p wFx E0 O0 K)
        (add
          (chainFx p (fun j => imagG (rdivG wFx ((j : ℤ) + 1))) E0 K)
          (chainFx p (fun j => imagG (rdivG (2 * wFx)
            (2 * (j : ℤ) + 3))) O0 K)) := by
  simp [entireFx, sumFx]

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
  omega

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



/-! ### Aggregate E-stream cost at the concrete half-line samples -/

/-- Rounded-product count for all positive shifted E samples in a K-term
half-line expansion. Each summand is the count of the same effective
Nat/Bool E word used by mordellHalfPositiveEWord. -/
def mordellHalfPositiveEStreamRoundedProductCount
    (m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  ∑ l ∈ Finset.range K,
    mordellEFxEffectiveRoundedProductCount m N sn sd
      (mordellHalfPositiveShiftNumerator un ud l) (2 * ud)

/-- Rounded-product count for all reflected E samples. -/
def mordellHalfNegativeEStreamRoundedProductCount
    (m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) : ℕ :=
  ∑ l ∈ Finset.range K,
    mordellEFxEffectiveRoundedProductCount m N sn sd
      (mordellHalfNegativeShiftNumerator un ud l) (2 * ud)

/-- The positive concrete E stream is bounded by the sum of the
selector-dependent quadratic costs at its actual rational sample points. -/
theorem mordellHalfPositiveEStreamRoundedProductCount_le
    (m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalfPositiveEStreamRoundedProductCount m N sn sd un ud K ≤
      ∑ l ∈ Finset.range K,
        if mordellWatsonSafeSelector N sn sd
            (mordellHalfPositiveShiftNumerator un ud l) (2 * ud)
        then N ^ 2 + 1
        else
          (mordellEntireCutoff sn sd
            (mordellHalfPositiveShiftNumerator un ud l) (2 * ud) m) ^ 2 := by
  unfold mordellHalfPositiveEStreamRoundedProductCount
  apply Finset.sum_le_sum
  intro l hl
  exact mordellEFxEffectiveRoundedProductCount_le m N sn sd
    (mordellHalfPositiveShiftNumerator un ud l) (2 * ud)

/-- The reflected concrete E stream has the analogous aggregate bound. -/
theorem mordellHalfNegativeEStreamRoundedProductCount_le
    (m N sn sd : ℕ) (un : ℤ) (ud K : ℕ) :
    mordellHalfNegativeEStreamRoundedProductCount m N sn sd un ud K ≤
      ∑ l ∈ Finset.range K,
        if mordellWatsonSafeSelector N sn sd
            (mordellHalfNegativeShiftNumerator un ud l) (2 * ud)
        then N ^ 2 + 1
        else
          (mordellEntireCutoff sn sd
            (mordellHalfNegativeShiftNumerator un ud l) (2 * ud) m) ^ 2 := by
  unfold mordellHalfNegativeEStreamRoundedProductCount
  apply Finset.sum_le_sum
  intro l hl
  exact mordellEFxEffectiveRoundedProductCount_le m N sn sd
    (mordellHalfNegativeShiftNumerator un ud l) (2 * ud)


/-! ### Fixed-point Taylor-remainder rounded-product count

The coefficient table is intended to be materialized as a persistent
triangular table: each new row is generated once from the preceding row.
The count below is for that row-by-row algorithm. It does not charge repeated
recomputation of old rows by a naive evaluator of the recursive table
expression; an implementation that fails to retain the table must add that
recomputation cost.

The factorial/rate weight for coefficient j uses j+1 rounded products to
form the reciprocal-rate power, one to multiply by j!, and the weighted
sum uses one more to multiply coefficient by weight.
-/

/-- Rounded products in one coefficient-convolution update at index n:
the finite convolution contains exactly n+1 rounded products. -/
def mordellCoefRecStepRoundedProductCount (n : ℕ) : ℕ := n + 1

/-- Total products to materialize the persistent coefficient table through
stage N, generating each new diagonal entry exactly once. -/
def mordellCoefTableBuildRoundedProductCount : ℕ → ℕ
  | 0 => 0
  | N + 1 => mordellCoefTableBuildRoundedProductCount N + (N + 1)

/-- The next coefficient-table stage adds exactly one convolution update. -/
theorem mordellCoefTableBuildRoundedProductCount_succ (N : ℕ) :
    mordellCoefTableBuildRoundedProductCount (N + 1) =
      mordellCoefTableBuildRoundedProductCount N +
        mordellCoefRecStepRoundedProductCount N := by
  rfl

/-- Materializing the coefficient table once costs at most N² rounded
products. -/
theorem mordellCoefTableBuildRoundedProductCount_le (N : ℕ) :
    mordellCoefTableBuildRoundedProductCount N ≤ N ^ 2 := by
  induction N with
  | zero =>
      simp [mordellCoefTableBuildRoundedProductCount]
  | succ N ih =>
      simp only [mordellCoefTableBuildRoundedProductCount]
      nlinarith

/-- Rounded products in the reciprocal-rate power and factorial product
for a single remainder weight of index j. -/
def mordellRapproxWeightRoundedProductCount (j : ℕ) : ℕ :=
  (j + 1) + 1

/-- Add the final coefficient-times-weight product used by the weighted sum.
The j-th weight-plus-accumulation therefore costs j+3 products. -/
def mordellRapproxWeightAndAccumRoundedProductCount : ℕ → ℕ
  | 0 => 0
  | Jr + 1 =>
      mordellRapproxWeightAndAccumRoundedProductCount Jr +
        (mordellRapproxWeightRoundedProductCount Jr + 1)

/-- Incremental cost for adding the next remainder index. -/
theorem mordellRapproxWeightAndAccumRoundedProductCount_succ (Jr : ℕ) :
    mordellRapproxWeightAndAccumRoundedProductCount (Jr + 1) =
      mordellRapproxWeightAndAccumRoundedProductCount Jr + (Jr + 3) := by
  simp [mordellRapproxWeightAndAccumRoundedProductCount,
    mordellRapproxWeightRoundedProductCount]

/-- Weight generation and weighted accumulation through Jr costs at most
Jr²+2Jr rounded products. -/
theorem mordellRapproxWeightAndAccumRoundedProductCount_le (Jr : ℕ) :
    mordellRapproxWeightAndAccumRoundedProductCount Jr ≤ Jr ^ 2 + 2 * Jr := by
  induction Jr with
  | zero =>
      simp [mordellRapproxWeightAndAccumRoundedProductCount]
  | succ Jr ih =>
      rw [mordellRapproxWeightAndAccumRoundedProductCount_succ]
      nlinarith

/-- Combined product budget for the row-by-row coefficient table, all
factorial/rate weights, and the weighted remainder sum. This is a structural
GFx product count; the integer/rational construction and operand bit widths
remain separate. -/
def mordellRemainderRoundedProductCount (Jr : ℕ) : ℕ :=
  mordellCoefTableBuildRoundedProductCount Jr +
    mordellRapproxWeightAndAccumRoundedProductCount Jr

theorem mordellRemainderRoundedProductCount_le (Jr : ℕ) :
    mordellRemainderRoundedProductCount Jr ≤
      2 * Jr ^ 2 + 2 * Jr := by
  unfold mordellRemainderRoundedProductCount
  calc
    mordellCoefTableBuildRoundedProductCount Jr +
        mordellRapproxWeightAndAccumRoundedProductCount Jr
      ≤ Jr ^ 2 + (Jr ^ 2 + 2 * Jr) :=
        Nat.add_le_add
          (mordellCoefTableBuildRoundedProductCount_le Jr)
          (mordellRapproxWeightAndAccumRoundedProductCount_le Jr)
    _ = 2 * Jr ^ 2 + 2 * Jr := by ring


end ThreeTen
end DirichletDivisor
