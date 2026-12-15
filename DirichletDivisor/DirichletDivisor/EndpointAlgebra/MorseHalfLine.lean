module

public import DirichletDivisor.EndpointAlgebra.Bridge
public import DirichletDivisor.EndpointAlgebra.ChangeOfVar
public import DirichletDivisor.ThreeTen.RowSplit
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

/-- The logarithmic parameter `t` is related to the Morse coordinate
`v = σ exp(t)` by the ordinary change-of-variable chain rule.
Here `expCoordinateDeriv` is exactly `d/dv = v⁻¹ d/dt`.
-/
noncomputable def expCoordinateChainRule (σ : ℝ) (hσ : σ ≠ 0) :
    ChainRule smoothRing (expCoordinateDeriv σ hσ) smoothDeriv where
  pull := RingHom.id smoothRing
  jac := expCoordinate σ
  chain := by
    intro a
    change smoothDeriv a =
      (expCoordinateInv σ hσ * smoothDeriv a) * expCoordinate σ
    have hmul : expCoordinateInv σ hσ * expCoordinate σ = 1 :=
      invFn_mul (expCoordinate σ) (expCoordinate_ne_zero hσ)
    calc
      smoothDeriv a = (1 : smoothRing) * smoothDeriv a := by simp
      _ = (expCoordinateInv σ hσ * expCoordinate σ) *
            smoothDeriv a := by rw [hmul]
      _ = (expCoordinateInv σ hσ * smoothDeriv a) *
            expCoordinate σ := by ring

/-- Re-expressing a Lemma-A sequence in `v`-derivatives as a sequence in
the logarithmic parameter multiplies its amplitude by `v` and its phase
reciprocal by `1/v`. -/
theorem expCoordinate_Q_pullback (σ : ℝ) (hσ : σ ≠ 0)
    (A : smoothRing) (c : smoothRing) (u : smoothRing) (j : ℕ) :
    Q smoothDeriv (expCoordinate σ * A) c
        (u * expCoordinateInv σ hσ) j =
      Q (expCoordinateDeriv σ hσ) A c u j := by
  exact Q_pullback (expCoordinateChainRule σ hσ) A c u
    (expCoordinateInv σ hσ) (invFn_mul (expCoordinate σ)
      (expCoordinate_ne_zero hσ)) rfl j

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

/-- The stationary phase is exactly quadratic after the inverse Morse
substitution, including on either logarithmic half-line:
`F₊(X(x₀,v)) = -2λ - λv²`. -/
theorem morseLogPhasePlus_eq_quadratic (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hlam : 0 < lam) :
    morseLogPhasePlus x0 σ lam hx0 =
      constFn ((-2 * lam : ℝ) : ℂ) -
        constFn (lam : ℂ) * expCoordinate σ ^ 2 := by
  apply Subtype.ext
  funext t
  have hc : 0 < lam * x0 := mul_pos hlam hx0
  have hν : 0 < lam / x0 := div_pos hlam hx0
  have hsqrtX : Real.sqrt ((lam * x0) / (lam / x0)) = x0 := by
    have hratio : (lam * x0) / (lam / x0) = x0 ^ 2 := by
      field_simp [hlam.ne', hx0.ne']
      <;> ring
    rw [hratio, Real.sqrt_sq hx0.le]
  have hsqrtLam : Real.sqrt ((lam * x0) * (lam / x0)) = lam := by
    have hprod : (lam * x0) * (lam / x0) = lam ^ 2 := by
      field_simp [hx0.ne']
      <;> ring
    rw [hprod, Real.sqrt_sq hlam.le]
  let v : ℝ := σ * Real.exp t
  have hquad := Fphase_X (lam * x0) (lam / x0) hc hν v
  rw [hsqrtX, hsqrtLam] at hquad
  have hcomplex := congrArg Complex.ofReal hquad
  simpa [morseLogPhasePlus, morseLogCoordinate, constFn_coe,
    invFn_coe, expCoordinate, Fphase, div_eq_mul_inv, v] using hcomplex

/-- The ordinary derivative of the quadratic phase on the logarithmic
half-line is `-2 λ v²`. -/
theorem smoothDeriv_morseLogPhasePlus (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hlam : 0 < lam) :
    smoothDeriv (morseLogPhasePlus x0 σ lam hx0) =
      -2 * constFn (lam : ℂ) * expCoordinate σ ^ 2 := by
  rw [morseLogPhasePlus_eq_quadratic x0 σ lam hx0 hlam]
  have hsquare : smoothDeriv (expCoordinate σ ^ 2) =
      2 * expCoordinate σ ^ 2 := by
    calc
      smoothDeriv (expCoordinate σ ^ 2) =
          smoothDeriv (expCoordinate σ * expCoordinate σ) := by rw [pow_two]
      _ = smoothDeriv (expCoordinate σ) * expCoordinate σ +
            expCoordinate σ * smoothDeriv (expCoordinate σ) :=
          smoothDeriv.leibniz
      _ = 2 * expCoordinate σ ^ 2 := by
          rw [smoothDeriv_expCoordinate]
          ring
  rw [sub_eq_add_neg, smoothDeriv.map_add, smoothDeriv.map_neg,
    smoothDeriv_constFn, smoothDeriv.leibniz, smoothDeriv_constFn, hsquare]
  ring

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



/-! ### Nonresonant phase reciprocals and the paired Q-polynomial -/

/-- The inverse Morse coordinate differs from its saddle value on either
punctured half-line. This is the pointwise geometric reason that the
stationary phase derivative has no zero on a fixed logarithmic chart. -/
lemma X_ne_center_of_ne_zero (x0 v : ℝ) (hx0 : 0 < x0) (hv : v ≠ 0) :
    X x0 v ≠ x0 := by
  intro hX
  have hcoord := vmap_X x0 v hx0
  have hcenter : vmap x0 x0 = 0 := by
    simp [vmap]
  rw [hX, hcenter] at hcoord
  exact hv hcoord.symm

/-- The real argument of a logarithmic half-line chart never vanishes. -/
lemma morseLogArgument_ne_zero (σ : ℝ) (hσ : σ ≠ 0) :
    ∀ t : ℝ, σ * Real.exp t ≠ 0 := by
  intro t
  exact mul_ne_zero hσ (Real.exp_ne_zero t)

/-- The stationary row profile minus the fixed frequency is nowhere zero
on a fixed logarithmic half-line, provided the row parameters are positive. -/
lemma morseLogRowX_sub_rowK_ne_zero (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam) :
    ∀ t : ℝ,
      ((morseLogRowX x0 σ lam hx0 - morseLogRowK x0 lam :
        smoothRing) : ℝ → ℂ) t ≠ 0 := by
  intro t
  let T : ℝ := X x0 (σ * Real.exp t)
  have harg : σ * Real.exp t ≠ 0 :=
    morseLogArgument_ne_zero σ hσ t
  have hTpos : 0 < T := by
    exact X_pos x0 (σ * Real.exp t) hx0
  have hTne : T ≠ x0 := by
    exact X_ne_center_of_ne_zero x0 (σ * Real.exp t) hx0 harg
  have hsq : x0 ^ 2 ≠ T ^ 2 := by
    intro h
    have h' : x0 = T := by nlinarith [hx0, hTpos, h]
    exact hTne h'.symm
  have hnum : lam * x0 ^ 2 - lam * T ^ 2 ≠ 0 := by
    rw [show lam * x0 ^ 2 - lam * T ^ 2 =
      lam * (x0 ^ 2 - T ^ 2) by ring]
    exact mul_ne_zero hlam.ne' (sub_ne_zero.mpr hsq)
  have hval :
      lam * x0 * T⁻¹ ^ 2 - lam / x0 =
        (lam * x0 ^ 2 - lam * T ^ 2) / (x0 * T ^ 2) := by
    field_simp [hx0.ne', hTpos.ne']
    <;> ring
  have hEval :
      ((morseLogRowX x0 σ lam hx0 - morseLogRowK x0 lam :
        smoothRing) : ℝ → ℂ) t =
        ((lam * x0 * T⁻¹ ^ 2 - lam / x0 : ℝ) : ℂ) := by
    simp [morseLogRowX, morseLogRowK, morseLogCoordinate,
      invFn_coe, constFn_coe, T]
  rw [hEval]
  apply Complex.ofReal_ne_zero.mpr
  rw [hval]
  exact div_ne_zero hnum
    (mul_ne_zero hx0.ne' (pow_ne_zero 2 hTpos.ne'))

/-- The nonstationary phase derivative is nowhere zero on a fixed
logarithmic half-line. -/
lemma morseLogRowX_add_rowK_ne_zero (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam) :
    ∀ t : ℝ,
      ((morseLogRowX x0 σ lam hx0 + morseLogRowK x0 lam :
        smoothRing) : ℝ → ℂ) t ≠ 0 := by
  intro t
  let T : ℝ := X x0 (σ * Real.exp t)
  have hTpos : 0 < T := X_pos x0 (σ * Real.exp t) hx0
  have hEval :
      ((morseLogRowX x0 σ lam hx0 + morseLogRowK x0 lam :
        smoothRing) : ℝ → ℂ) t =
        ((lam * x0 * T⁻¹ ^ 2 + lam / x0 : ℝ) : ℂ) := by
    simp [morseLogRowX, morseLogRowK, morseLogCoordinate,
      invFn_coe, constFn_coe, T]
  have hpos : 0 < lam * x0 * T⁻¹ ^ 2 + lam / x0 := by
    positivity
  rw [hEval]
  exact Complex.ofReal_ne_zero.mpr hpos.ne'

/-- Smooth reciprocal of the stationary phase derivative x(T)-k,
on one fixed nonresonant half-line. -/
noncomputable def morseLogPhasePlusInv (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam) : smoothRing :=
  invFn (morseLogRowX x0 σ lam hx0 - morseLogRowK x0 lam)
    (morseLogRowX_sub_rowK_ne_zero x0 σ lam hx0 hσ hlam)

/-- Smooth reciprocal of the nonstationary phase derivative x(T)+k,
on one fixed logarithmic half-line. -/
noncomputable def morseLogPhaseMinusInv (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam) : smoothRing :=
  invFn (morseLogRowX x0 σ lam hx0 + morseLogRowK x0 lam)
    (morseLogRowX_add_rowK_ne_zero x0 σ lam hx0 hσ hlam)

/-- Subtracting the fixed frequency does not change the physical derivative
of the common row profile. -/
lemma morseLogPhysicalDeriv_rowX_sub_rowK (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) :
    morseLogPhysicalDeriv x0 σ hx0 hσ
        (morseLogRowX x0 σ lam hx0 - morseLogRowK x0 lam) =
      morseLogPhysicalDeriv x0 σ hx0 hσ (morseLogRowX x0 σ lam hx0) := by
  change morseLogPhysicalDeriv x0 σ hx0 hσ
      (morseLogRowX x0 σ lam hx0 - constFn ((lam / x0 : ℝ) : ℂ)) = _
  rw [sub_eq_add_neg,
    (morseLogPhysicalDeriv x0 σ hx0 hσ).map_add,
    (morseLogPhysicalDeriv x0 σ hx0 hσ).map_neg,
    morseLogPhysicalDeriv_constFn x0 σ hx0 hσ,
    neg_zero, add_zero]

/-- Adding the fixed frequency likewise leaves the physical derivative
of the common row profile unchanged. -/
lemma morseLogPhysicalDeriv_rowX_add_rowK (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) :
    morseLogPhysicalDeriv x0 σ hx0 hσ
        (morseLogRowX x0 σ lam hx0 + morseLogRowK x0 lam) =
      morseLogPhysicalDeriv x0 σ hx0 hσ (morseLogRowX x0 σ lam hx0) := by
  change morseLogPhysicalDeriv x0 σ hx0 hσ
      (morseLogRowX x0 σ lam hx0 + constFn ((lam / x0 : ℝ) : ℂ)) = _
  rw [(morseLogPhysicalDeriv x0 σ hx0 hσ).map_add,
    morseLogPhysicalDeriv_constFn x0 σ hx0 hσ, add_zero]

/-- The two smooth reciprocals satisfy the same Lemma-A reciprocal law,
because the derivatives of x(T)-k and x(T)+k are both x'(T). -/
lemma morseLogPhysicalDeriv_phasePlusInv_hdu (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam) :
    morseLogPhysicalDeriv x0 σ hx0 hσ
        (morseLogPhasePlusInv x0 σ lam hx0 hσ hlam) =
      -(morseLogPhysicalDeriv x0 σ hx0 hσ
          (morseLogRowX x0 σ lam hx0)) *
        (morseLogPhasePlusInv x0 σ lam hx0 hσ hlam) ^ 2 := by
  have hraw :=
    (morseLogPhysicalDeriv x0 σ hx0 hσ).map_inv_of_mul_eq_one
      (invFn_mul (morseLogRowX x0 σ lam hx0 - morseLogRowK x0 lam)
        (morseLogRowX_sub_rowK_ne_zero x0 σ lam hx0 hσ hlam))
  rw [morseLogPhysicalDeriv_rowX_sub_rowK x0 σ lam hx0 hσ] at hraw
  exact hraw

/-- The matching reciprocal law for the nonstationary phase. -/
lemma morseLogPhysicalDeriv_phaseMinusInv_hdu (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam) :
    morseLogPhysicalDeriv x0 σ hx0 hσ
        (morseLogPhaseMinusInv x0 σ lam hx0 hσ hlam) =
      -(morseLogPhysicalDeriv x0 σ hx0 hσ
          (morseLogRowX x0 σ lam hx0)) *
        (morseLogPhaseMinusInv x0 σ lam hx0 hσ hlam) ^ 2 := by
  have hraw :=
    (morseLogPhysicalDeriv x0 σ hx0 hσ).map_inv_of_mul_eq_one
      (invFn_mul (morseLogRowX x0 σ lam hx0 + morseLogRowK x0 lam)
        (morseLogRowX_add_rowK_ne_zero x0 σ lam hx0 hσ hlam))
  rw [morseLogPhysicalDeriv_rowX_add_rowK x0 σ lam hx0 hσ] at hraw
  exact hraw

/-- **The actual paired all-order Lemma-A coefficient identity on a physical
Morse half-line.** For either sign of the Morse coordinate, the two original
row phases use reciprocal derivatives with the same underlying derivative
profile. Thus they share one Cf coefficient family at every finite order.
The amplitude and the constant factor v are arbitrary smooth-ring data,
so this is the full algebraic interface needed by the row-specific evaluator. -/
theorem morseLog_Q_add_eq_sum (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam)
    (A v : smoothRing) (j : ℕ) :
    Q (morseLogPhysicalDeriv x0 σ hx0 hσ) A v
        (morseLogPhasePlusInv x0 σ lam hx0 hσ hlam) j +
      Q (morseLogPhysicalDeriv x0 σ hx0 hσ) A v
        (morseLogPhaseMinusInv x0 σ lam hx0 hσ hlam) j =
      ∑ m ∈ Finset.range (2 * j + 2),
        Cf (morseLogPhysicalDeriv x0 σ hx0 hσ)
          A (morseLogRowX x0 σ lam hx0) v j m *
          ((morseLogPhasePlusInv x0 σ lam hx0 hσ hlam) ^ m +
            (morseLogPhaseMinusInv x0 σ lam hx0 hσ hlam) ^ m) := by
  exact Q_add_eq_sum (morseLogPhysicalDeriv x0 σ hx0 hσ)
    A (morseLogRowX x0 σ lam hx0) v
    (morseLogPhasePlusInv x0 σ lam hx0 hσ hlam)
    (morseLogPhaseMinusInv x0 σ lam hx0 hσ hlam)
    (morseLogPhysicalDeriv_phasePlusInv_hdu x0 σ lam hx0 hσ hlam)
    (morseLogPhysicalDeriv_phaseMinusInv_hdu x0 σ lam hx0 hσ hlam) j



/-! ### The actual Poisson-row amplitude and its Jacobian transport -/

/-- The Poisson-row amplitude T * sinc(2π n h/T)^R, pulled back to a
fixed logarithmic Morse half-line. It is globally smooth in the logarithmic
parameter because the chart stays in T > 0; no extension through T = 0
is asserted or needed. -/
noncomputable def morseLogAmpR (h x0 σ : ℝ) (R n : ℕ)
    (hh : 0 < h) (hx0 : 0 < x0) (hn : 1 ≤ n) : smoothRing :=
  ⟨fun t =>
    ((ampR h R n (X x0 (σ * Real.exp t)) : ℝ) : ℂ),
    mem_smoothRing.mpr (by
      let T : ℝ → ℝ := fun t => X x0 (σ * Real.exp t)
      have hT : ContDiff ℝ ⊤ T :=
        (contDiff_X x0).comp (contDiff_const.mul Real.contDiff_exp)
      have hTne : ∀ t : ℝ, T t ≠ 0 := by
        intro t
        exact (X_pos x0 (σ * Real.exp t) hx0).ne'
      have harg : ContDiff ℝ ⊤
          (fun t : ℝ => 2 * Real.pi * ((n : ℝ) / T t) * h) := by
        have hquot : ContDiff ℝ ⊤ (fun t : ℝ => (n : ℝ) / T t) :=
          contDiff_const.div hT hTne
        exact (contDiff_const.mul hquot).mul contDiff_const
      have hn0 : 0 < (n : ℝ) := by
        have hn' : 0 < n := by omega
        exact_mod_cast hn'
      have hargpos : ∀ t : ℝ,
          0 < 2 * Real.pi * ((n : ℝ) / T t) * h := by
        intro t
        have hTpos : 0 < T t := X_pos x0 (σ * Real.exp t) hx0
        positivity
      have hsinc : ContDiff ℝ ⊤
          (fun t : ℝ =>
            Real.sin (2 * Real.pi * ((n : ℝ) / T t) * h) /
              (2 * Real.pi * ((n : ℝ) / T t) * h)) :=
        (Real.contDiff_sin.comp harg).div harg
          (fun t => (hargpos t).ne')
      have hprod : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞)
          (fun t : ℝ =>
            T t *
              (Real.sin (2 * Real.pi * ((n : ℝ) / T t) * h) /
                (2 * Real.pi * ((n : ℝ) / T t) * h)) ^ R) :=
        (hT.mul (hsinc.pow R)).of_le le_top
      exact Complex.ofRealCLM.contDiff.comp hprod)⟩

@[simp] lemma morseLogAmpR_apply (h x0 σ : ℝ) (R n : ℕ)
    (hh : 0 < h) (hx0 : 0 < x0) (hn : 1 ≤ n) (t : ℝ) :
    ((morseLogAmpR h x0 σ R n hh hx0 hn : smoothRing) : ℝ → ℂ) t =
      ((ampR h R n (X x0 (σ * Real.exp t)) : ℝ) : ℂ) := rfl

/-- The constant 1/(2πi) in the original-variable Lemma-A recurrence. -/
noncomputable def morseLogEndpointScale : smoothRing :=
  constFn ((2 * Real.pi * Complex.I)⁻¹)

lemma morseLogEndpointScale_normalized :
    constFn (2 * Real.pi * Complex.I) * morseLogEndpointScale = 1 := by
  apply Subtype.ext
  funext t
  change (2 * Real.pi * Complex.I) * (2 * Real.pi * Complex.I)⁻¹ = 1
  apply mul_inv_cancel₀
  apply mul_ne_zero
  · apply mul_ne_zero
    · norm_num
    · exact Complex.ofReal_ne_zero.mpr Real.pi_pos.ne'
  · norm_num

/-- The concrete chain rule from the physical derivative D_T to the
ordinary derivative in the logarithmic parameter. Its Jacobian is
dT/dt = X'(x₀,σe^t) σe^t. -/
noncomputable def morseLogChainRule (x0 σ : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) :
    ChainRule smoothRing (morseLogPhysicalDeriv x0 σ hx0 hσ) smoothDeriv where
  pull := RingHom.id smoothRing
  jac := morseLogJacobian x0 σ
  chain := by
    intro a
    change smoothDeriv a =
      (morseLogJacobianInv x0 σ hx0 hσ * smoothDeriv a) *
        morseLogJacobian x0 σ
    calc
      smoothDeriv a = (1 : smoothRing) * smoothDeriv a := by simp
      _ = (morseLogJacobianInv x0 σ hx0 hσ *
            morseLogJacobian x0 σ) * smoothDeriv a := by
        rw [morseLogJacobianInv_mul x0 σ hx0 hσ]
      _ = (morseLogJacobianInv x0 σ hx0 hσ * smoothDeriv a) *
            morseLogJacobian x0 σ := by ring

/-- The amplitude density in the logarithmic parameter. This is exactly
ampR(T) dT/dt, not just the amplitude composed with the chart. -/
noncomputable def morseLogAmpRDensity (h x0 σ : ℝ) (R n : ℕ)
    (hh : 0 < h) (hx0 : 0 < x0) (hσ : σ ≠ 0) (hn : 1 ≤ n) :
    smoothRing :=
  morseLogJacobian x0 σ * morseLogAmpR h x0 σ R n hh hx0 hn

/-- The phase reciprocals in the logarithmic parameter are the physical
reciprocals multiplied by dt/dT. -/
noncomputable def morseLogPhasePlusLogInv (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam) : smoothRing :=
  morseLogPhasePlusInv x0 σ lam hx0 hσ hlam *
    morseLogJacobianInv x0 σ hx0 hσ

noncomputable def morseLogPhaseMinusLogInv (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam) : smoothRing :=
  morseLogPhaseMinusInv x0 σ lam hx0 hσ hlam *
    morseLogJacobianInv x0 σ hx0 hσ

/-- Reciprocal of the stationary phase derivative in the Morse coordinate
`v`, obtained from the logarithmic reciprocal by multiplying by `v`. -/
noncomputable def morseLogPhasePlusVInv (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam) : smoothRing :=
  morseLogPhasePlusLogInv x0 σ lam hx0 hσ hlam * expCoordinate σ

/-- The logarithmic reciprocal of the stationary phase is the inverse
of its explicit quadratic derivative `-2 λ v²`. -/
theorem morseLogPhasePlusLogInv_eq_quadratic (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam) :
    morseLogPhasePlusLogInv x0 σ lam hx0 hσ hlam =
      constFn (-(2 * (lam : ℂ))⁻¹) *
        expCoordinateInv σ hσ ^ 2 := by
  have hchain :
      smoothDeriv (morseLogPhasePlus x0 σ lam hx0) =
        morseLogPhysicalDeriv x0 σ hx0 hσ
          (morseLogPhasePlus x0 σ lam hx0) * morseLogJacobian x0 σ := by
    change smoothDeriv (morseLogPhasePlus x0 σ lam hx0) =
      (morseLogJacobianInv x0 σ hx0 hσ *
        smoothDeriv (morseLogPhasePlus x0 σ lam hx0)) *
          morseLogJacobian x0 σ
    calc
      _ = (1 : smoothRing) *
          smoothDeriv (morseLogPhasePlus x0 σ lam hx0) := by simp
      _ = (morseLogJacobianInv x0 σ hx0 hσ *
            morseLogJacobian x0 σ) *
              smoothDeriv (morseLogPhasePlus x0 σ lam hx0) := by
          rw [morseLogJacobianInv_mul]
      _ = _ := by ring
  have hphaseInv :
      morseLogPhasePlusInv x0 σ lam hx0 hσ hlam *
        (morseLogRowX x0 σ lam hx0 - morseLogRowK x0 lam) = 1 := by
    exact invFn_mul (morseLogRowX x0 σ lam hx0 - morseLogRowK x0 lam)
      (morseLogRowX_sub_rowK_ne_zero x0 σ lam hx0 hσ hlam)
  have hproduct :
      morseLogPhasePlusLogInv x0 σ lam hx0 hσ hlam *
        smoothDeriv (morseLogPhasePlus x0 σ lam hx0) = 1 := by
    rw [morseLogPhasePlusLogInv, hchain, morseLogPhysicalDeriv_phasePlus]
    calc
      _ =
          (morseLogPhasePlusInv x0 σ lam hx0 hσ hlam *
            (morseLogRowX x0 σ lam hx0 - morseLogRowK x0 lam)) *
          (morseLogJacobianInv x0 σ hx0 hσ * morseLogJacobian x0 σ) := by ring
      _ = 1 := by rw [hphaseInv, morseLogJacobianInv_mul]; simp
  rw [smoothDeriv_morseLogPhasePlus x0 σ lam hx0 hlam] at hproduct
  apply Subtype.ext
  funext t
  have hvreal : σ * Real.exp t ≠ 0 :=
    mul_ne_zero hσ (Real.exp_ne_zero t)
  have hvcomplex : ((σ * Real.exp t : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr hvreal
  have hlamcomplex : (2 * (lam : ℂ)) ≠ 0 :=
    mul_ne_zero (by norm_num) (Complex.ofReal_ne_zero.mpr hlam.ne')
  have hpoint := congrArg (fun f : smoothRing => (f : ℝ → ℂ) t) hproduct
  change ((morseLogPhasePlusLogInv x0 σ lam hx0 hσ hlam : smoothRing) : ℝ → ℂ) t *
      (-2 * (lam : ℂ) * ((σ * Real.exp t : ℝ) : ℂ) ^ 2) = 1 at hpoint
  change ((morseLogPhasePlusLogInv x0 σ lam hx0 hσ hlam : smoothRing) : ℝ → ℂ) t =
      -(2 * (lam : ℂ))⁻¹ * (((σ * Real.exp t : ℝ) : ℂ)⁻¹) ^ 2
  have htarget :
      (-(2 * (lam : ℂ))⁻¹ *
        (((σ * Real.exp t : ℝ) : ℂ)⁻¹) ^ 2) *
        (-2 * (lam : ℂ) * ((σ * Real.exp t : ℝ) : ℂ) ^ 2) = 1 := by
    field_simp [hvcomplex, hlamcomplex]
    <;> ring
  calc
    ((morseLogPhasePlusLogInv x0 σ lam hx0 hσ hlam : smoothRing) :
        ℝ → ℂ) t =
      ((morseLogPhasePlusLogInv x0 σ lam hx0 hσ hlam : smoothRing) :
        ℝ → ℂ) t * 1 := by simp
    _ = ((morseLogPhasePlusLogInv x0 σ lam hx0 hσ hlam : smoothRing) :
          ℝ → ℂ) t *
        ((-(2 * (lam : ℂ))⁻¹ *
          (((σ * Real.exp t : ℝ) : ℂ)⁻¹) ^ 2) *
          (-2 * (lam : ℂ) * ((σ * Real.exp t : ℝ) : ℂ) ^ 2)) := by
          rw [htarget]
    _ = (((morseLogPhasePlusLogInv x0 σ lam hx0 hσ hlam : smoothRing) :
          ℝ → ℂ) t *
        (-2 * (lam : ℂ) * ((σ * Real.exp t : ℝ) : ℂ) ^ 2)) *
        (-(2 * (lam : ℂ))⁻¹ *
          (((σ * Real.exp t : ℝ) : ℂ)⁻¹) ^ 2) := by ring
    _ = -(2 * (lam : ℂ))⁻¹ *
          (((σ * Real.exp t : ℝ) : ℂ)⁻¹) ^ 2 := by
          rw [hpoint]
          simp

/-- The stationary-phase reciprocal in the `v` coordinate is exactly
`-1/(2 λ v)`. -/
theorem morseLogPhasePlusVInv_eq_expCoordinateInv (x0 σ lam : ℝ)
    (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam) :
    morseLogPhasePlusVInv x0 σ lam hx0 hσ hlam =
      constFn (-(2 * (lam : ℂ))⁻¹) * expCoordinateInv σ hσ := by
  rw [morseLogPhasePlusVInv,
    morseLogPhasePlusLogInv_eq_quadratic x0 σ lam hx0 hσ hlam]
  have hmul : expCoordinateInv σ hσ * expCoordinate σ = 1 :=
    invFn_mul (expCoordinate σ) (expCoordinate_ne_zero hσ)
  calc
    constFn (-(2 * (lam : ℂ))⁻¹) * expCoordinateInv σ hσ ^ 2 *
        expCoordinate σ =
      constFn (-(2 * (lam : ℂ))⁻¹) * expCoordinateInv σ hσ := by
        congr 1
        calc
          expCoordinateInv σ hσ ^ 2 * expCoordinate σ =
              expCoordinateInv σ hσ *
                (expCoordinateInv σ hσ * expCoordinate σ) := by ring
          _ = expCoordinateInv σ hσ := by rw [hmul]; simp

/-- Actual Poisson-row all-order pairing in logarithmic Morse coordinates.
The amplitude is ampR multiplied by the exact logarithmic Jacobian; the phase
reciprocals carry the inverse Jacobian. Q_pullback_add_eq_sum cancels these
factors at every order and leaves one coefficient family from the original
physical row variable. -/
theorem morseLog_ampR_transported_Q_add_eq_sum
    (h x0 σ lam : ℝ) (R n j : ℕ)
    (hh : 0 < h) (hx0 : 0 < x0) (hσ : σ ≠ 0)
    (hlam : 0 < lam) (hn : 1 ≤ n) :
    Q smoothDeriv
        (morseLogAmpRDensity h x0 σ R n hh hx0 hσ hn)
        morseLogEndpointScale
        (morseLogPhasePlusLogInv x0 σ lam hx0 hσ hlam) j
      + Q smoothDeriv
        (morseLogAmpRDensity h x0 σ R n hh hx0 hσ hn)
        morseLogEndpointScale
        (morseLogPhaseMinusLogInv x0 σ lam hx0 hσ hlam) j
      =
      ∑ m ∈ Finset.range (2 * j + 2),
        Cf (morseLogPhysicalDeriv x0 σ hx0 hσ)
          (morseLogAmpR h x0 σ R n hh hx0 hn)
          (morseLogRowX x0 σ lam hx0)
          morseLogEndpointScale j m *
          ((morseLogPhasePlusInv x0 σ lam hx0 hσ hlam) ^ m +
            (morseLogPhaseMinusInv x0 σ lam hx0 hσ hlam) ^ m) := by
  exact Q_pullback_add_eq_sum
    (morseLogChainRule x0 σ hx0 hσ)
    (morseLogAmpR h x0 σ R n hh hx0 hn)
    (morseLogRowX x0 σ lam hx0)
    morseLogEndpointScale
    (morseLogPhasePlusInv x0 σ lam hx0 hσ hlam)
    (morseLogPhaseMinusInv x0 σ lam hx0 hσ hlam)
    (morseLogJacobianInv x0 σ hx0 hσ)
    (morseLogJacobianInv_mul x0 σ hx0 hσ)
    rfl
    (morseLogPhysicalDeriv_phasePlusInv_hdu x0 σ lam hx0 hσ hlam)
    (morseLogPhysicalDeriv_phaseMinusInv_hdu x0 σ lam hx0 hσ hlam)
    j

end EndpointAlgebra
end DirichletDivisor
