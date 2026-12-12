module

public import DirichletDivisor.EndpointAlgebra.Coefficients

set_option linter.style.whitespace false

@[expose] public section

open Finset

namespace DirichletDivisor
namespace EndpointAlgebra

/-!
# The Lemma-A sequence is invariant under change of variable

This is the algebraic content of the identification `B_j = Q_j^+`: the
incomplete-chirp endpoint coefficients of `3-10_incomplete_chirp_expansion.md` are
the ordinary Lemma-A coefficients, read in the Morse coordinate.

The situation being modelled. A substitution `T = X(v)` turns an oscillatory
integral in `T` into one in `v`, and in doing so

* pulls back functions of `T` to functions of `v` (`f ↦ f ∘ X`), which is a ring
  homomorphism;
* multiplies the amplitude by the Jacobian, `G(v) = X'(v) * A(X(v))`;
* multiplies the phase derivative by the Jacobian, by the chain rule.

`ChainRule` below packages exactly that: a ring homomorphism `pull`, an element
`jac`, and the chain rule `e (pull a) = pull (d a) * jac` relating the two
derivations. Nothing about `X` itself is needed.

`Q_pullback` then says the endpoint sequence is unchanged. The proof is one line of
induction, because the Jacobian introduced by the chain rule in the numerator is
cancelled by the Jacobian in the phase derivative in the denominator — which is
precisely why the factor `X'` in `G = X' * (A ∘ X)` is the right one. Note that
`d D = d x` is *not* needed here; it is needed only to expand in powers of `D⁻¹`,
which is `Q_pullback_eq_sum`.

There is no restriction on `j`, and no special formula for `X`.
-/

variable {F : Type*} [Field F]

/-- A change of variable relating two derivations: a ring-homomorphism pullback, a
Jacobian, and the chain rule between them. -/
structure ChainRule (F : Type*) [Field F] (d e : FieldDeriv F) where
  /-- Pullback along the substitution, e.g. `f ↦ f ∘ X`. -/
  pull : F →+* F
  /-- The Jacobian of the substitution, e.g. `X'`. -/
  jac : F
  /-- The chain rule. -/
  chain : ∀ a : F, e (pull a) = pull (d a) * jac

namespace ChainRule

variable {d e : FieldDeriv F} (cv : ChainRule F d e)

/-- A ring homomorphism out of a field does not kill a nonzero phase derivative.

Proved by hand rather than by citing injectivity, so that the only Mathlib inputs
are `map_one`, `map_mul` and `mul_inv_cancel₀`. -/
lemma pull_ne_zero {a : F} (ha : a ≠ 0) : cv.pull a ≠ 0 := by
  intro hzero
  have hone : (1 : F) = 0 := by
    calc (1 : F) = cv.pull 1 := (map_one cv.pull).symm
      _ = cv.pull (a * a⁻¹) := by rw [mul_inv_cancel₀ ha]
      _ = cv.pull a * cv.pull a⁻¹ := map_mul cv.pull a a⁻¹
      _ = 0 := by rw [hzero, zero_mul]
  exact one_ne_zero hone

end ChainRule

/-- **The Lemma-A endpoint sequence is invariant under change of variable.**

With the amplitude transformed by the Jacobian and the phase derivative
transformed by the chain rule, the order-`j` endpoint term in the new variable is
the pullback of the order-`j` endpoint term in the old one — at every order. -/
theorem Q_pullback {d e : FieldDeriv F} (cv : ChainRule F d e) (A D c : F)
    (hc : c ≠ 0) (hD : D ≠ 0) (hjac : cv.jac ≠ 0) (hpc : cv.pull c = c) :
    ∀ j : ℕ,
      Q e (cv.jac * cv.pull A) (cv.pull D * cv.jac) c j = cv.pull (Q d A D c j) := by
  have hpD : cv.pull D ≠ 0 := cv.pull_ne_zero hD
  intro j
  induction j with
  | zero =>
    rw [Q_zero, Q_zero, map_div₀, map_mul, hpc]
    field_simp
    ring
  | succ j ih =>
    rw [Q_succ e (cv.jac * cv.pull A) (cv.pull D * cv.jac) c j, ih, cv.chain,
      Q_succ d A D c j, map_div₀, map_neg, map_mul, hpc]
    field_simp
    ring

/-- The pulled-back sequence, expanded in powers of the pulled-back phase
derivative. Combining `Q_pullback` with `Q_eq_sum`: the coefficients in the new
variable are the pullbacks of the old coefficients, with the same support
`j+1 ≤ m ≤ 2j+1`. -/
theorem Q_pullback_eq_sum {d e : FieldDeriv F} (cv : ChainRule F d e) (A x D c : F)
    (hc : c ≠ 0) (hD : D ≠ 0) (hjac : cv.jac ≠ 0) (hpc : cv.pull c = c)
    (hdD : d D = d x) (j : ℕ) :
    Q e (cv.jac * cv.pull A) (cv.pull D * cv.jac) c j
      = ∑ m ∈ range (2 * j + 2),
          cv.pull (Cf d A x c j m) * ((cv.pull D)⁻¹) ^ m := by
  rw [Q_pullback cv A D c hc hD hjac hpc j, Q_eq_sum d A x D c hc hD hdD j,
    map_sum]
  refine Finset.sum_congr rfl ?_
  intro m _
  rw [map_mul, map_pow, map_inv₀]

/-- The paired form in the new variable: one pulled-back coefficient family, two
evaluations. This is `B_j` paired against the opposite-phase endpoint coefficient,
with the pairing established in the Morse coordinate rather than re-derived there. -/
theorem Q_pullback_add_eq_sum {d e : FieldDeriv F} (cv : ChainRule F d e)
    (A x Dp Dm c : F) (hc : c ≠ 0) (hDp : Dp ≠ 0) (hDm : Dm ≠ 0)
    (hjac : cv.jac ≠ 0) (hpc : cv.pull c = c) (hdDp : d Dp = d x)
    (hdDm : d Dm = d x) (j : ℕ) :
    Q e (cv.jac * cv.pull A) (cv.pull Dp * cv.jac) c j
        + Q e (cv.jac * cv.pull A) (cv.pull Dm * cv.jac) c j
      = ∑ m ∈ range (2 * j + 2),
          cv.pull (Cf d A x c j m)
            * (((cv.pull Dp)⁻¹) ^ m + ((cv.pull Dm)⁻¹) ^ m) := by
  rw [Q_pullback_eq_sum cv A x Dp c hc hDp hjac hpc hdDp j,
    Q_pullback_eq_sum cv A x Dm c hc hDm hjac hpc hdDm j,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro m _
  ring

end EndpointAlgebra
end DirichletDivisor
