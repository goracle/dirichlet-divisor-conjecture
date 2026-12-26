module

public import DirichletDivisor.EndpointAlgebra.Lattice

set_option linter.style.whitespace false

@[expose] public section

open Finset Real

namespace DirichletDivisor
namespace EndpointAlgebra

/-!
# Order zero: the first-order lattice sum in closed form

This discharges the `m = 1` case of §8 of
`notes/old_notes/3-10_endpoint_pairing_all_orders.md` completely and unconditionally, using
Mathlib's cotangent partial-fraction expansion.

Mathlib's `cotTerm` is

  `cotTerm x n = 1 / (x - (n + 1)) + 1 / (x + (n + 1))`

which is `pairTerm x 1 n` on the nose — *including the index convention*, `n : ℕ`
standing for the row `n+1`. That is the same convention `ColumnPoisson.gcol_poisson`
uses, so no reindexing is needed anywhere. With `summable_cotTerm` and
`cot_series_rep'` we get both the summability and the closed form

  `S₁(x) = π cot(πx) - 1/x`

for every `x` that is not an integer, which is the §8 formula verbatim.

`m = 1` is the case that matters most and the only one that genuinely needs the
pairing: each half of the term is `O(k⁻¹)` and diverges alone (see
`Lattice.pairTerm_one_eq`). It is also the order at which the minus-pairing
diverges, which is what forces the plus sign at order zero.

`tsum_offBand_one` is then the complete order-zero statement: closed form, exact
finite band subtraction, no hypotheses beyond `x ∉ ℤ`, and no `K₀`/`K₁`.

**Still owed, for `m ≥ 2`.** Mathlib's higher-derivative version,
`iteratedDerivWithin_cot_pi_mul_eq_mul_tsum_div_pow`, is stated only for `z` in the
*upper half-plane*, because its proof runs through the `q`-expansion. Our `x` is
`f'(Y) = nN/Y²`, which is real, so that lemma does not apply and the `m ≥ 2` cases
cannot be had the same cheap way. The available route is a norm comparison against
`Real.summable_one_div_nat_add_rpow` (which needs `1 < s`, so `m ≥ 2` exactly), with
the Hurwitz closed form supplied separately. Until that is done the `m ≥ 2`
summability stays an explicit hypothesis of `Lattice.tsum_offBand_order`.
-/

/-- `pairTerm` at `m = 1` is Mathlib's `cotTerm`, with the same indexing. -/
lemma pairTerm_one_eq_cotTerm (x : ℂ) (k : ℕ) : pairTerm x 1 k = cotTerm x k := by
  simp [pairTerm, cotTerm, one_div]

/-- Summability of the first-order paired lattice sum, for `x` not an integer.

Note this is summability of the *pair*; neither half is summable on its own. -/
lemma summable_pairTerm_one {x : ℂ} (hx : x ∈ Complex.integerComplement) :
    Summable (pairTerm x 1) :=
  (summable_cotTerm hx).congr fun k => (pairTerm_one_eq_cotTerm x k).symm

/-- **The order-zero lattice sum in closed form:** `S₁(x) = π cot(πx) - 1/x`.

This is the §8 formula for `m = 1`, over the full Poisson domain `k ≥ 1`. -/
theorem tsum_pairTerm_one {x : ℂ} (hx : x ∈ Complex.integerComplement) :
    ∑' k, pairTerm x 1 k = (π : ℂ) * Complex.cot ((π : ℂ) * x) - 1 / x :=
  (tsum_congr fun k => pairTerm_one_eq_cotTerm x k).trans (cot_series_rep' hx).symm

/-- **Order zero, complete.**

The off-band first-order endpoint sum, in closed form with exact band subtraction.
Unconditional apart from `x ∉ ℤ`: the lattice sum runs over every `k ≥ 1`, and the
transition band appears only as the explicit finite correction. -/
theorem tsum_offBand_one {x : ℂ} (hx : x ∈ Complex.integerComplement)
    (B : Finset ℕ) :
    ∑' k, offBand B (pairTerm x 1) k
      = ((π : ℂ) * Complex.cot ((π : ℂ) * x) - 1 / x) - ∑ k ∈ B, pairTerm x 1 k := by
  rw [tsum_offBand B (pairTerm x 1) (summable_pairTerm_one hx), tsum_pairTerm_one hx]

end EndpointAlgebra
end DirichletDivisor
