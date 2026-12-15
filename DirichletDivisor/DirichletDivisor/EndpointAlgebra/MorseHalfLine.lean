module

public import DirichletDivisor.EndpointAlgebra.Bridge
public import DirichletDivisor.ThreeTen.WindowNormalForm

set_option linter.style.whitespace false

@[expose] public section

namespace DirichletDivisor
namespace EndpointAlgebra

open ThreeTen

/-!
# The physical row derivative on a logarithmic Morse half-line

Fix x₀ > 0 and a sign σ ≠ 0. The chart
  t ↦ T(t) = X(x₀, σ exp(t))
parametrizes one component of the punctured Morse line. Its derivative is
  T'(t) = X'(x₀, σ exp(t)) · σ exp(t),
which never vanishes. Therefore
  D_T = (T')⁻¹ d/dt
is a derivation on the smooth-function ring and differentiates the chart
coordinate to one.

The point of retaining D_T here is important: in the original row variable the
two phase derivatives are x(T)-k and x(T)+k, and their derivatives agree.
After the Morse substitution their derivatives with respect to v do not agree.
This module keeps the shared original derivative profile while working on a
half-line where both phase reciprocals are smooth.
-/

/-- The inverse Morse coordinate, composed with a fixed logarithmic half-line. -/
noncomputable def morseLogCoordinate (x0 σ : ℝ) : smoothRing :=
  ⟨fun t => ((X x0 (σ * Real.exp t) : ℝ) : ℂ),
    mem_smoothRing.mpr (by
      have hv : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞)
          (fun t : ℝ => σ * Real.exp t) :=
        contDiff_const.mul Real.contDiff_exp
      have hX : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) (X x0) :=
        (contDiff_X x0).of_le le_top
      have hT : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞)
          (fun t : ℝ => X x0 (σ * Real.exp t)) :=
        hX.comp hv
      exact Complex.ofRealCLM.contDiff.comp hT)⟩

/-- The Jacobian of t ↦ X(x₀, σ exp t). -/
noncomputable def morseLogJacobian (x0 σ : ℝ) : smoothRing :=
  ⟨fun t => ((X' x0 (σ * Real.exp t) * (σ * Real.exp t) : ℝ) : ℂ),
    mem_smoothRing.mpr (by
      have hv : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞)
          (fun t : ℝ => σ * Real.exp t) :=
        contDiff_const.mul Real.contDiff_exp
      have hX' : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) (X' x0) :=
        (contDiff_X' x0).of_le le_top
      have hJ : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞)
          (fun t : ℝ => X' x0 (σ * Real.exp t)) :=
        hX'.comp hv
      have hprod : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞)
          (fun t : ℝ => X' x0 (σ * Real.exp t) * (σ * Real.exp t)) :=
        hJ.mul hv
      exact Complex.ofRealCLM.contDiff.comp hprod)⟩

lemma morseLogCoordinate_ne_zero (x0 σ : ℝ) (hx0 : 0 < x0) :
    ∀ t : ℝ, (morseLogCoordinate x0 σ : ℝ → ℂ) t ≠ 0 := by
  intro t
  change ((X x0 (σ * Real.exp t) : ℝ) : ℂ) ≠ 0
  exact Complex.ofReal_ne_zero.mpr (X_pos x0 (σ * Real.exp t) hx0).ne'

lemma morseLogJacobian_ne_zero (x0 σ : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) :
    ∀ t : ℝ, (morseLogJacobian x0 σ : ℝ → ℂ) t ≠ 0 := by
  intro t
  change ((X' x0 (σ * Real.exp t) * (σ * Real.exp t) : ℝ) : ℂ) ≠ 0
  apply Complex.ofReal_ne_zero.mpr
  apply mul_ne_zero
  · exact (Xprime_pos x0 (σ * Real.exp t) hx0).ne'
  · exact mul_ne_zero hσ (Real.exp_ne_zero t)

/-- The derivative of the logarithmic Morse coordinate is its Jacobian. -/
lemma smoothDeriv_morseLogCoordinate (x0 σ : ℝ) :
    smoothDeriv (morseLogCoordinate x0 σ) = morseLogJacobian x0 σ := by
  apply Subtype.ext
  funext t
  rw [smoothDeriv_coe]
  let v : ℝ := σ * Real.exp t
  have hv : HasDerivAt (fun y : ℝ => σ * Real.exp y) v t := by
    dsimp [v]
    exact (Real.hasDerivAt_exp t).const_mul σ
  have hX : HasDerivAt (X x0) (X' x0 v) v :=
    hasDerivAt_X x0 v
  have hcomp := hX.comp t hv
  have hcompC :
      HasDerivAt (fun y : ℝ => ((X x0 (σ * Real.exp y) : ℝ) : ℂ))
        ((X' x0 v * v : ℝ) : ℂ) t := by
    simpa [v] using hcomp.ofReal_comp
  exact hcompC.deriv

/-- The globally smooth reciprocal of the logarithmic Morse Jacobian. -/
noncomputable def morseLogJacobianInv (x0 σ : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) : smoothRing :=
  invFn (morseLogJacobian x0 σ)
    (morseLogJacobian_ne_zero x0 σ hx0 hσ)

lemma morseLogJacobianInv_mul (x0 σ : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) :
    morseLogJacobianInv x0 σ hx0 hσ * morseLogJacobian x0 σ = 1 :=
  invFn_mul (morseLogJacobian x0 σ)
    (morseLogJacobian_ne_zero x0 σ hx0 hσ)

/-- Differentiation with respect to the original row variable T, represented
on the logarithmic half-line. -/
noncomputable def morseLogPhysicalDeriv (x0 σ : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) : RingDeriv smoothRing :=
  smoothDerivScaled (morseLogJacobianInv x0 σ hx0 hσ)

/-- The chart coordinate has physical derivative one. -/
lemma morseLogPhysicalDeriv_coordinate (x0 σ : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) :
    morseLogPhysicalDeriv x0 σ hx0 hσ (morseLogCoordinate x0 σ) = 1 := by
  change morseLogJacobianInv x0 σ hx0 hσ *
    smoothDeriv (morseLogCoordinate x0 σ) = 1
  rw [smoothDeriv_morseLogCoordinate]
  exact morseLogJacobianInv_mul x0 σ hx0 hσ

/-- The physical derivation kills constants. -/
lemma morseLogPhysicalDeriv_constFn (x0 σ : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) (c : ℂ) :
    morseLogPhysicalDeriv x0 σ hx0 hσ (constFn c) = 0 := by
  change morseLogJacobianInv x0 σ hx0 hσ * smoothDeriv (constFn c) = 0
  rw [smoothDeriv_constFn]
  simp

/-- The reciprocal chart coordinate has the usual derivative -u². -/
lemma morseLogPhysicalDeriv_invCoordinate (x0 σ : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) :
    morseLogPhysicalDeriv x0 σ hx0 hσ
        (invFn (morseLogCoordinate x0 σ)
          (morseLogCoordinate_ne_zero x0 σ hx0)) =
      -(invFn (morseLogCoordinate x0 σ)
          (morseLogCoordinate_ne_zero x0 σ hx0)) ^ 2 := by
  let D := morseLogPhysicalDeriv x0 σ hx0 hσ
  let T := morseLogCoordinate x0 σ
  let u := invFn T (morseLogCoordinate_ne_zero x0 σ hx0)
  have hmul : u * T = 1 := by
    exact invFn_mul T (morseLogCoordinate_ne_zero x0 σ hx0)
  have hraw := D.map_inv_of_mul_eq_one hmul
  rw [show D T = 1 from morseLogPhysicalDeriv_coordinate x0 σ hx0 hσ] at hraw
  simpa [D, T, u] using hraw

/-- The row profile x(T) = c/T² on the logarithmic Morse half-line. -/
noncomputable def morseLogRowX (x0 σ lam : ℝ)
    (hx0 : 0 < x0) : smoothRing :=
  constFn ((lam * x0 : ℝ) : ℂ) *
    (invFn (morseLogCoordinate x0 σ)
      (morseLogCoordinate_ne_zero x0 σ hx0)) ^ 2

/-- The fixed Poisson frequency k = lam/x₀, as a constant smooth function. -/
noncomputable def morseLogRowK (x0 lam : ℝ) : smoothRing :=
  constFn ((lam / x0 : ℝ) : ℂ)

/-- The stationary phase composed with the logarithmic Morse chart:
F₊(T) = -c/T - kT. -/
noncomputable def morseLogPhasePlus (x0 σ lam : ℝ)
    (hx0 : 0 < x0) : smoothRing :=
  -(constFn ((lam * x0 : ℝ) : ℂ) *
      invFn (morseLogCoordinate x0 σ)
        (morseLogCoordinate_ne_zero x0 σ hx0))
    - constFn ((lam / x0 : ℝ) : ℂ) * morseLogCoordinate x0 σ

/-- The nonstationary phase composed with the logarithmic Morse chart:
F₋(T) = kT - c/T. -/
noncomputable def morseLogPhaseMinus (x0 σ lam : ℝ)
    (hx0 : 0 < x0) : smoothRing :=
  constFn ((lam / x0 : ℝ) : ℂ) * morseLogCoordinate x0 σ
    - constFn ((lam * x0 : ℝ) : ℂ) *
      invFn (morseLogCoordinate x0 σ)
        (morseLogCoordinate_ne_zero x0 σ hx0)

/-- The stationary phase derivative in the original row variable is x(T)-k.
This derivation is the one shared with the nonstationary phase. -/
theorem morseLogPhysicalDeriv_phasePlus (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) :
    morseLogPhysicalDeriv x0 σ hx0 hσ
        (morseLogPhasePlus x0 σ lam hx0) =
      morseLogRowX x0 σ lam hx0 - morseLogRowK x0 lam := by
  let D := morseLogPhysicalDeriv x0 σ hx0 hσ
  let T := morseLogCoordinate x0 σ
  let u := invFn T (morseLogCoordinate_ne_zero x0 σ hx0)
  let c := constFn ((lam * x0 : ℝ) : ℂ)
  let k := constFn ((lam / x0 : ℝ) : ℂ)
  have hT : D T = 1 := by
    exact morseLogPhysicalDeriv_coordinate x0 σ hx0 hσ
  have hu : D u = -u ^ 2 := by
    exact morseLogPhysicalDeriv_invCoordinate x0 σ hx0 hσ
  have hc : D c = 0 := by
    exact morseLogPhysicalDeriv_constFn x0 σ hx0 hσ _
  have hk : D k = 0 := by
    exact morseLogPhysicalDeriv_constFn x0 σ hx0 hσ _
  have hcu : D (c * u) = -(c * u ^ 2) := by
    rw [D.leibniz, hc, hu]
    ring
  have hkT : D (k * T) = k := by
    rw [D.leibniz, hk, hT]
    ring
  change D (-(c * u) - k * T) = c * u ^ 2 - k
  rw [sub_eq_add_neg, D.map_add, D.map_neg, D.map_neg, hcu, hkT]
  ring

/-- The nonstationary phase derivative in the original row variable is x(T)+k.
The same derivative profile D(x) controls both reciprocal laws. -/
theorem morseLogPhysicalDeriv_phaseMinus (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) :
    morseLogPhysicalDeriv x0 σ hx0 hσ
        (morseLogPhaseMinus x0 σ lam hx0) =
      morseLogRowX x0 σ lam hx0 + morseLogRowK x0 lam := by
  let D := morseLogPhysicalDeriv x0 σ hx0 hσ
  let T := morseLogCoordinate x0 σ
  let u := invFn T (morseLogCoordinate_ne_zero x0 σ hx0)
  let c := constFn ((lam * x0 : ℝ) : ℂ)
  let k := constFn ((lam / x0 : ℝ) : ℂ)
  have hT : D T = 1 := by
    exact morseLogPhysicalDeriv_coordinate x0 σ hx0 hσ
  have hu : D u = -u ^ 2 := by
    exact morseLogPhysicalDeriv_invCoordinate x0 σ hx0 hσ
  have hc : D c = 0 := by
    exact morseLogPhysicalDeriv_constFn x0 σ hx0 hσ _
  have hk : D k = 0 := by
    exact morseLogPhysicalDeriv_constFn x0 σ hx0 hσ _
  have hkT : D (k * T) = k := by
    rw [D.leibniz, hk, hT]
    ring
  have hcu : D (c * u) = -(c * u ^ 2) := by
    rw [D.leibniz, hc, hu]
    ring
  change D (k * T - c * u) = c * u ^ 2 + k
  rw [sub_eq_add_neg, D.map_add, D.map_neg, hkT, hcu]
  ring

end EndpointAlgebra
end DirichletDivisor
