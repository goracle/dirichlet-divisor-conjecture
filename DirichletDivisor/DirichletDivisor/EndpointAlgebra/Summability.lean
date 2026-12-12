module

public import DirichletDivisor.EndpointAlgebra.Cotangent

set_option linter.style.whitespace false

@[expose] public section

open Finset Real

namespace DirichletDivisor
namespace EndpointAlgebra

/-!
# Discharging every summability hypothesis of the full-range evaluator

`Lattice.tsum_offBand_order` needs `Summable (pairTerm x m)` for each `m ≠ 0` in
range. This module supplies all of them, so the §8 full-range evaluator becomes
unconditional at every order.

Two different sources, because the two cases are genuinely different:

* `m = 1` is conditionally convergent and needs the *pair*. It comes from
  Mathlib's cotangent expansion, in `EndpointAlgebra.Cotangent`.
* `m ≥ 2` is absolutely convergent and each half is summable on its own. It comes
  from `EisensteinSeries.linear_right_summable`, which gives summability of the
  bilateral sum `∑_{d ∈ ℤ} ((z + d)^k)⁻¹` for `2 ≤ k` — with **no hypothesis on
  `z`**, so nothing about `x` is needed here. Restricting that along the two
  injections `k ↦ k+1` and `k ↦ -(k+1)` gives the two halves of `pairTerm`.

The bilateral form is also the cleaner way to write §8 for `m ≥ 2`:
`S_m(x) = ∑_{d ∈ ℤ} (x + d)^{-m} - x^{-m}`. The `m = 1` case cannot be written that
way, since the bilateral sum is only conditionally convergent there and has to be
summed symmetrically — which is exactly what the pairing does.

What is still owed after this module is the *closed form* for `m ≥ 2` (Hurwitz
zeta) and the integer-resonance regularization. Summability — which is all the
evaluator needs to be unconditional — is now settled for every order.
-/

/-- `m ≥ 2`: both halves are absolutely summable, by restricting the bilateral
Eisenstein sum along `k ↦ k+1` and `k ↦ -(k+1)`.

No hypothesis on `x`: `EisensteinSeries.linear_right_summable` needs none, and at an
integer `x` the offending term is the junk value `0`. -/
lemma summable_pairTerm_of_two_le (x : ℂ) {m : ℕ} (hm : 2 ≤ m) :
    Summable (pairTerm x m) := by
  have hk : (2 : ℤ) ≤ (m : ℤ) := by exact_mod_cast hm
  -- the bilateral Eisenstein sum; the type is left to inference on purpose, so that
  -- nothing here depends on spelling its coercions the same way Mathlib does
  have hZ := EisensteinSeries.linear_right_summable x 1 hk
  have hinjp : Function.Injective (fun k : ℕ => ((k : ℤ) + 1)) := by
    intro a b hab
    simpa using hab
  have hinjm : Function.Injective (fun k : ℕ => (-((k : ℤ) + 1))) := by
    intro a b hab
    simpa using hab
  -- the two restrictions, left in exactly the form `comp_injective` produces, so that
  -- all the casting is done once, at the single site below
  have hplus := hZ.comp_injective hinjp
  have hminus := hZ.comp_injective hinjm
  refine (hminus.add hplus).congr fun k => ?_
  simp only [pairTerm, Function.comp_apply, one_mul, zpow_natCast, ← inv_pow]
  push_cast
  ring

/-- `m ≥ 2`: the `D₋` half alone, for later use in closed-form work.

Unlike `m = 1`, above the first order each half is summable on its own. -/
lemma summable_sub_inv_pow_of_two_le (x : ℂ) {m : ℕ} (hm : 2 ≤ m) :
    Summable (fun k : ℕ => ((x - ((k : ℂ) + 1))⁻¹) ^ m) := by
  have hk : (2 : ℤ) ≤ (m : ℤ) := by exact_mod_cast hm
  have hZ := EisensteinSeries.linear_right_summable x 1 hk
  have hinjm : Function.Injective (fun k : ℕ => (-((k : ℤ) + 1))) := by
    intro a b hab
    simpa using hab
  refine (hZ.comp_injective hinjm).congr fun k => ?_
  simp only [Function.comp_apply, one_mul, zpow_natCast, ← inv_pow]
  push_cast
  ring

/-- `m ≥ 2`: the `D₊` half alone. -/
lemma summable_add_inv_pow_of_two_le (x : ℂ) {m : ℕ} (hm : 2 ≤ m) :
    Summable (fun k : ℕ => ((x + ((k : ℂ) + 1))⁻¹) ^ m) := by
  have hk : (2 : ℤ) ≤ (m : ℤ) := by exact_mod_cast hm
  have hZ := EisensteinSeries.linear_right_summable x 1 hk
  have hinjp : Function.Injective (fun k : ℕ => ((k : ℤ) + 1)) := by
    intro a b hab
    simpa using hab
  refine (hZ.comp_injective hinjp).congr fun k => ?_
  simp only [Function.comp_apply, one_mul, zpow_natCast, ← inv_pow]
  push_cast
  ring

/-- **Every order is summable.**

`m = 1` from the cotangent expansion, `m ≥ 2` from the Eisenstein bilateral sum.
This is exactly the hypothesis `Lattice.tsum_offBand_order` asks for. -/
theorem summable_pairTerm {x : ℂ} (hx : x ∈ Complex.integerComplement) {m : ℕ}
    (hm : m ≠ 0) : Summable (pairTerm x m) := by
  rcases Nat.lt_or_ge m 2 with hlt | hge
  · have hm1 : m = 1 := by omega
    subst hm1
    exact summable_pairTerm_one hx
  · exact summable_pairTerm_of_two_le x hge

/-- **The full-range evaluator, unconditional at every order.**

The §8 statement with nothing assumed but `x ∉ ℤ` and `C 0 = 0`, the latter being
what `Coefficients.Cf_right_zero` supplies. Every `k ≥ 1` is in the `tsum`; the
transition band appears only as the explicit finite correction. -/
theorem tsum_offBand_order_of_notInt (C : ℕ → ℂ) {x : ℂ}
    (hx : x ∈ Complex.integerComplement) (n : ℕ) (B : Finset ℕ) (hC0 : C 0 = 0) :
    ∑' k, offBand B (fun k => ∑ m ∈ range n, C m * pairTerm x m k) k
      = ∑ m ∈ range n, C m * ((∑' k, pairTerm x m k) - ∑ k ∈ B, pairTerm x m k) :=
  tsum_offBand_order C x n B hC0 fun m _ hm => summable_pairTerm hx hm

/-- **Order zero, assembled.**

At `j = 0` the coefficient family of `Coefficients.Cf` is
`m ↦ if m = 1 then A * v else 0` (`Cf_zero_zero`, with `v` standing for `1/c₀`), so
the off-band order-zero endpoint sum is `A * v` times the closed-form first-order
lattice sum, minus the band. This is the four modules composed: the coefficients
from the recurrence, the band subtraction from the full-range evaluator, and the
closed form from the cotangent expansion. -/
theorem offband_order_zero (A v : ℂ) {x : ℂ}
    (hx : x ∈ Complex.integerComplement) (B : Finset ℕ) :
    ∑' k, offBand B
        (fun k => ∑ m ∈ range 2, (if m = 1 then A * v else 0) * pairTerm x m k) k
      = (A * v) * (((π : ℂ) * Complex.cot ((π : ℂ) * x) - 1 / x)
          - ∑ k ∈ B, pairTerm x 1 k) := by
  rw [tsum_offBand_order_of_notInt _ hx 2 B (by norm_num),
    Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_zero,
    tsum_pairTerm_one hx]
  norm_num

end EndpointAlgebra
end DirichletDivisor
