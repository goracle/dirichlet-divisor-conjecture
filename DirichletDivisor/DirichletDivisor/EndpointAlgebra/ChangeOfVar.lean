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
* multiplies the phase derivative by the Jacobian, by the chain rule — so the
  *reciprocal* of the phase derivative is multiplied by the reciprocal `w` of the
  Jacobian.

`ChainRule` below packages exactly that: a ring homomorphism `pull`, an element
`jac`, and the chain rule `e (pull a) = pull (d a) * jac`. Nothing about `X` itself
is needed, and nothing is inverted — `w` enters as an element with `w * jac = 1`.

`Q_pullback` then says the endpoint sequence is unchanged. The proof is one line of
`linear_combination` per case, because the Jacobian introduced by the chain rule in
the numerator is cancelled by the `w` carried in the reciprocal — which is
precisely why the factor `X'` in `G = X' * (A ∘ X)` is the right one. Note that
`hdu` is *not* needed here; it is needed only to expand in powers of `u`, which is
`Q_pullback_eq_sum`.

There is no restriction on `j`, and no special formula for `X`.
-/

variable {F : Type*} [CommRing F]

/-- A change of variable relating two derivations: a ring-homomorphism pullback, a
Jacobian, and the chain rule between them. -/
structure ChainRule (F : Type*) [CommRing F] (d e : RingDeriv F) where
  /-- Pullback along the substitution, e.g. `f ↦ f ∘ X`. -/
  pull : F →+* F
  /-- The Jacobian of the substitution, e.g. `X'`. -/
  jac : F
  /-- The chain rule. -/
  chain : ∀ a : F, e (pull a) = pull (d a) * jac

/-- **The Lemma-A endpoint sequence is invariant under change of variable.**

With the amplitude transformed by the Jacobian and the reciprocal phase derivative
transformed by the reciprocal Jacobian, the order-`j` endpoint term in the new
variable is the pullback of the order-`j` endpoint term in the old one — at every
order. -/
theorem Q_pullback {d e : RingDeriv F} (cv : ChainRule F d e) (A v u w : F)
    (hw : w * cv.jac = 1) (hpv : cv.pull v = v) :
    ∀ j : ℕ,
      Q e (cv.jac * cv.pull A) v (cv.pull u * w) j = cv.pull (Q d A v u j) := by
  intro j
  induction j with
  | zero =>
    rw [Q_zero, Q_zero, map_mul, map_mul, hpv]
    linear_combination (cv.pull A * v * cv.pull u) * hw
  | succ j ih =>
    rw [Q_succ e (cv.jac * cv.pull A) v (cv.pull u * w) j, ih, cv.chain,
      Q_succ d A v u j, map_mul, map_mul, map_neg, hpv]
    linear_combination (-(cv.pull (d (Q d A v u j))) * v * cv.pull u) * hw

/-- The pulled-back sequence, expanded in powers of the pulled-back reciprocal.

Combining `Q_pullback` with `Q_eq_sum`: the coefficients in the new variable are the
pullbacks of the old coefficients, with the same support `j+1 ≤ m ≤ 2j+1`. -/
theorem Q_pullback_eq_sum {d e : RingDeriv F} (cv : ChainRule F d e) (A x v u w : F)
    (hw : w * cv.jac = 1) (hpv : cv.pull v = v) (hdu : d u = -(d x) * u ^ 2)
    (j : ℕ) :
    Q e (cv.jac * cv.pull A) v (cv.pull u * w) j
      = ∑ m ∈ range (2 * j + 2),
          cv.pull (Cf d A x v j m) * (cv.pull u) ^ m := by
  rw [Q_pullback cv A v u w hw hpv j, Q_eq_sum d A x v u hdu j, map_sum]
  refine Finset.sum_congr rfl ?_
  intro m _
  rw [map_mul, map_pow]

/-- The paired form in the new variable: one pulled-back coefficient family, two
evaluations. This is `B_j` paired against the opposite-phase endpoint coefficient,
with the pairing established in the Morse coordinate rather than re-derived
there. -/
theorem Q_pullback_add_eq_sum {d e : RingDeriv F} (cv : ChainRule F d e)
    (A x v up um w : F) (hw : w * cv.jac = 1) (hpv : cv.pull v = v)
    (hup : d up = -(d x) * up ^ 2) (hum : d um = -(d x) * um ^ 2) (j : ℕ) :
    Q e (cv.jac * cv.pull A) v (cv.pull up * w) j
        + Q e (cv.jac * cv.pull A) v (cv.pull um * w) j
      = ∑ m ∈ range (2 * j + 2),
          cv.pull (Cf d A x v j m) * ((cv.pull up) ^ m + (cv.pull um) ^ m) := by
  rw [Q_pullback_eq_sum cv A x v up w hw hpv hup j,
    Q_pullback_eq_sum cv A x v um w hw hpv hum j,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro m _
  ring

end EndpointAlgebra
end DirichletDivisor
