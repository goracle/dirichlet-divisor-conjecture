module

public import DirichletDivisor.EndpointAlgebra.Bridge
public import DirichletDivisor.EndpointAlgebra.ChangeOfVar
public import DirichletDivisor.ThreeTen.WindowNormalForm

set_option linter.style.whitespace false

@[expose] public section

namespace DirichletDivisor
namespace EndpointAlgebra

open ThreeTen

/-!
# The concrete Morse-coordinate instance of Lemma-A invariance

The abstract ChainRule in ChangeOfVar is now instantiated for the inverse
Morse coordinate X(v) = x₀ r(v)^2, with Jacobian X'(v).
Pullback is composition with X, and the Jacobian is represented as a smooth
function. The inverse Jacobian is globally smooth when x₀ > 0 because X'
is strictly positive.

Consequently the complete all-order Lemma-A sequence is invariant under the
actual row substitution. Its amplitude is multiplied by X', and its reciprocal
phase derivative is multiplied by 1/X'. The same pulled-back coefficient
family therefore controls both phase signs.
-/

/-- Pullback of a smooth function by the inverse Morse coordinate X x0. -/
noncomputable def morsePullback (x0 : ℝ) : smoothRing →+* smoothRing where
  toFun f :=
    ⟨fun v => (f : ℝ → ℂ) (X x0 v),
      mem_smoothRing.mpr
        ((contDiff_coe f).comp ((contDiff_X x0).of_le le_top))⟩
  map_one' := by
    apply Subtype.ext
    funext v
    rfl
  map_mul' := by
    intro a b
    apply Subtype.ext
    funext v
    rfl
  map_zero' := by
    apply Subtype.ext
    funext v
    rfl
  map_add' := by
    intro a b
    apply Subtype.ext
    funext v
    rfl

@[simp] lemma morsePullback_coe (x0 : ℝ) (f : smoothRing) :
    ((morsePullback x0 f : smoothRing) : ℝ → ℂ) =
      fun v => (f : ℝ → ℂ) (X x0 v) := rfl

/-- The Morse Jacobian as an element of the smooth-function ring. -/
noncomputable def morseJacobian (x0 : ℝ) : smoothRing :=
  ⟨fun v => (X' x0 v : ℂ),
    mem_smoothRing.mpr (by
      have hX' : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) (X' x0) :=
        (contDiff_X' x0).of_le le_top
      exact Complex.ofRealCLM.contDiff.comp hX')⟩

@[simp] lemma morseJacobian_coe (x0 : ℝ) :
    ((morseJacobian x0 : smoothRing) : ℝ → ℂ) =
      fun v => (X' x0 v : ℂ) := rfl

/-- The reciprocal Morse Jacobian is a globally smooth function for x₀ > 0. -/
noncomputable def morseJacobianInv (x0 : ℝ) (hx0 : 0 < x0) : smoothRing :=
  invFn (morseJacobian x0) (by
    intro v
    apply Complex.ofReal_ne_zero.mpr
    exact (Xprime_pos x0 v hx0).ne')

lemma morseJacobianInv_mul (x0 : ℝ) (hx0 : 0 < x0) :
    morseJacobianInv x0 hx0 * morseJacobian x0 = 1 := by
  exact invFn_mul (morseJacobian x0) (by
    intro v
    apply Complex.ofReal_ne_zero.mpr
    exact (Xprime_pos x0 v hx0).ne')

@[simp] lemma morsePullback_constFn (x0 : ℝ) (c : ℂ) :
    morsePullback x0 (constFn c) = constFn c := by
  apply Subtype.ext
  funext v
  rfl

/-- The concrete chain rule for the inverse Morse coordinate. -/
noncomputable def morseChainRule (x0 : ℝ) :
    ChainRule smoothRing smoothDeriv smoothDeriv where
  pull := morsePullback x0
  jac := morseJacobian x0
  chain := by
    intro a
    apply Subtype.ext
    funext v
    change deriv (fun y : ℝ => (a : ℝ → ℂ) (X x0 y)) v =
      deriv (a : ℝ → ℂ) (X x0 v) * (X' x0 v : ℂ)
    have ha : HasDerivAt (a : ℝ → ℂ)
        (deriv (a : ℝ → ℂ) (X x0 v)) (X x0 v) :=
      (differentiable_of_contDiff (contDiff_coe a) (X x0 v)).hasDerivAt
    have hX : HasDerivAt (X x0) (X' x0 v) v :=
      hasDerivAt_X x0 v
    have hcomp := ha.scomp v hX
    have hfun : (fun y : ℝ => (a : ℝ → ℂ) (X x0 y)) =
        (a : ℝ → ℂ) ∘ X x0 := rfl
    rw [hfun, hcomp.deriv, Complex.real_smul]
    ring

/-- The actual Morse substitution preserves the complete order-j endpoint
sequence. The transformed amplitude is X' * (A composed with X), and the
transformed reciprocal phase derivative is (u composed with X) / X'. -/
theorem morse_Q_pullback
    (x0 : ℝ) (hx0 : 0 < x0) (A : smoothRing) (c : ℂ)
    (u : smoothRing) (j : ℕ) :
    Q smoothDeriv (morseJacobian x0 * morsePullback x0 A) (constFn c)
        (morsePullback x0 u * morseJacobianInv x0 hx0) j =
      morsePullback x0 (Q smoothDeriv A (constFn c) u j) := by
  exact Q_pullback (morseChainRule x0) A (constFn c) u
    (morseJacobianInv x0 hx0) (morseJacobianInv_mul x0 hx0)
    (morsePullback_constFn x0 c) j

/-- The concrete Morse change of variables also transports the all-order
finite polynomial expansion. The coefficient family is exactly the pullback
of the original Lemma-A family; only the reciprocal phase derivative is
rescaled by the inverse Jacobian. -/
theorem morse_Q_pullback_eq_sum
    (x0 : ℝ) (hx0 : 0 < x0) (A x u : smoothRing) (c : ℂ)
    (hdu : smoothDeriv u = -(smoothDeriv x) * u ^ 2) (j : ℕ) :
    Q smoothDeriv (morseJacobian x0 * morsePullback x0 A) (constFn c)
        (morsePullback x0 u * morseJacobianInv x0 hx0) j =
      ∑ m ∈ Finset.range (2 * j + 2),
        morsePullback x0 (Cf smoothDeriv A x (constFn c) j m) *
          (morsePullback x0 u) ^ m := by
  exact Q_pullback_eq_sum (morseChainRule x0) A x (constFn c) u
    (morseJacobianInv x0 hx0) (morseJacobianInv_mul x0 hx0)
    (morsePullback_constFn x0 c) hdu j

/-- Paired positive/negative phases share one pulled-back coefficient family
after the actual Morse substitution. This is the all-order algebraic pairing
needed for the two row phases. -/
theorem morse_Q_pullback_add_eq_sum
    (x0 : ℝ) (hx0 : 0 < x0) (A x up um : smoothRing) (c : ℂ) (j : ℕ)
    (hup : smoothDeriv up = -(smoothDeriv x) * up ^ 2)
    (hum : smoothDeriv um = -(smoothDeriv x) * um ^ 2) :
    Q smoothDeriv (morseJacobian x0 * morsePullback x0 A) (constFn c)
        (morsePullback x0 up * morseJacobianInv x0 hx0) j
      + Q smoothDeriv (morseJacobian x0 * morsePullback x0 A) (constFn c)
        (morsePullback x0 um * morseJacobianInv x0 hx0) j =
      ∑ m ∈ Finset.range (2 * j + 2),
        morsePullback x0 (Cf smoothDeriv A x (constFn c) j m) *
          ((morsePullback x0 up) ^ m + (morsePullback x0 um) ^ m) := by
  exact Q_pullback_add_eq_sum (morseChainRule x0) A x (constFn c) up um
    (morseJacobianInv x0 hx0) (morseJacobianInv_mul x0 hx0)
    (morsePullback_constFn x0 c) hup hum j

end EndpointAlgebra
end DirichletDivisor
