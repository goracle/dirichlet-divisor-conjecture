module

public import Mathlib
public import DirichletDivisor.EndpointAlgebra.Coefficients
public import DirichletDivisor.ThreeTen.Oscillatory

set_option linter.style.whitespace false

@[expose] public section

open Finset

namespace DirichletDivisor
namespace EndpointAlgebra

/-!
# The analytic bridge: the endpoint algebra meets `osc_ibp_iter`

`EndpointAlgebra.Coefficients` is pure algebra: an arbitrary commutative ring with
an arbitrary derivation. This module instantiates it at the ring the analysis
actually needs — the **smooth functions** `ℝ → ℂ`, with `d = deriv` — and uses the
resulting closed form to evaluate the endpoint terms of
`ThreeTen.osc_ibp_iter`.

The commutative-ring (rather than field) design of `Coefficients` is what makes
this possible at all: `ℝ → ℂ` has zero divisors and is never a field, so the
reciprocal of the phase derivative cannot be an inverse in the ring. It enters
instead as an element `u` with `hdu : d u = -(d x) * u ^ 2`.

Two results, deliberately separated:

* `osc_ibp_iter_smooth` — the **analytic** half. For a family `Qs : ℕ → smoothRing`
  satisfying one pointwise recurrence on `[a, b]`, smoothness discharges every
  differentiability and continuity hypothesis of `osc_ibp_iter` at once.
* `osc_endpoint_expansion` — the **algebraic** half on top of it. The endpoint terms
  are replaced by the Lemma-A closed form `∑_{m < 2j+2} C_{j,m} · u^m`.

Worth noting about the hypothesis `hvu`, which is the only place `u` meets the
phase: it is required **only on `Set.Icc a b`**. So `u` does not have to be the
reciprocal `1/F'` globally — which matters, because `1/(x - k)` is not a smooth
function on the line; it blows up at the saddle. On a saddle-free interval
(`ThreeTen.RowNoSaddle`) any smooth global element agreeing with the reciprocal
there will do, and `invFn` builds one when the phase derivative happens to be
nonvanishing everywhere.

What this module does **not** do, still tracked in
`notes/3-10_endpoint_pairing_all_orders.md`: the high-`α` row remainder
(obligation O-HA) and the transition-band subtraction. Those are analytic
estimates, not endpoint algebra, and nothing here asserts them.

The sign-independence of the coefficients survives the bridge intact:
`endpoint_pair_sum` is the pointwise form of `Coefficients.Q_add_eq_sum`, and its
right-hand side is exactly the summand of `Lattice.pairTerm`.

## A note on `mem_smoothRing`

Every membership proof below is routed through `mem_smoothRing` rather than through
the definitional unfolding `f ∈ smoothRing ≡ ContDiff ℝ ⊤ f`. The two are the same
proposition, but `exact ContDiff.add hf hg` with `hf : f ∈ smoothRing` asks the
unifier to unfold `Membership.mem` while the expected type is still
`ContDiff ?𝕜 ?n ?f` — all metavariables — and it will not do that. The result is an
application type mismatch inside the `Subring` literal, which leaves `smoothRing`
itself carrying metavariables and turns every later `rfl` lemma about it into a
kernel error. Keeping the `ContDiff` form and the membership form explicitly
separated costs two `have`s and makes the whole file elaborate.
-/

/-- `deriv` sends a smooth function to a smooth function. -/
lemma contDiff_deriv_of_contDiff {f : ℝ → ℂ}
    (hf : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) f) :
    ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) (deriv f) :=
  (contDiff_infty_iff_deriv.mp hf).2

/-- A smooth function is differentiable. -/
lemma differentiable_of_contDiff {f : ℝ → ℂ}
    (hf : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) f) :
    Differentiable ℝ f :=
  (contDiff_infty_iff_deriv.mp hf).1

/-- The ring of smooth complex-valued functions on the line.

This is the ring the endpoint algebra is instantiated at. It is closed under
`deriv`, which is the whole point: a ring of merely `C^n` functions would not be. -/
def smoothRing : Subring (ℝ → ℂ) where
  carrier := {f : ℝ → ℂ | ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) f}
  zero_mem' := by
    show ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) (fun _ : ℝ => (0 : ℂ))
    exact contDiff_const
  one_mem' := by
    show ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) (fun _ : ℝ => (1 : ℂ))
    exact contDiff_const
  add_mem' := by
    intro f g hf hg
    have hfs : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) f := hf
    have hgs : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) g := hg
    show ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) (fun t : ℝ => f t + g t)
    exact hfs.add hgs
  mul_mem' := by
    intro f g hf hg
    have hfs : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) f := hf
    have hgs : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) g := hg
    show ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) (fun t : ℝ => f t * g t)
    exact hfs.mul hgs
  neg_mem' := by
    intro f hf
    have hfs : ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) f := hf
    show ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) (fun t : ℝ => -(f t))
    exact hfs.neg

/-- Membership in `smoothRing`, in the form the `ContDiff` API consumes.

This is the only bridge between the two spellings; see the module docstring for why
it is stated rather than used definitionally. -/
@[simp] lemma mem_smoothRing {f : ℝ → ℂ} :
    f ∈ smoothRing ↔ ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) f := Iff.rfl

/-- Unpacking membership. -/
lemma contDiff_coe (a : smoothRing) :
    ContDiff ℝ ((⊤ : ℕ∞) : WithTop ℕ∞) ((a : ℝ → ℂ)) :=
  mem_smoothRing.mp a.2

/-- Evaluation at a point, as a ring homomorphism out of the smooth ring.

Having this as a bundled hom is what makes the pointwise translations below
mechanical: `map_sum`, `map_mul`, `map_pow` and `map_neg` do all the work, with no
coercion lemmas about subrings needed anywhere. -/
noncomputable def evalHom (t : ℝ) : smoothRing →+* ℂ :=
  (Pi.evalRingHom (fun _ : ℝ => ℂ) t).comp (Subring.subtype smoothRing)

@[simp] lemma evalHom_apply (t : ℝ) (a : smoothRing) :
    evalHom t a = (a : ℝ → ℂ) t := rfl

/-- **Pointwise differentiation is a derivation on the smooth ring.**

The Leibniz rule for `deriv` is conditional on differentiability, which is exactly
why the ring has to be cut down to the smooth functions before `RingDeriv` can be
instantiated. -/
noncomputable def smoothDeriv : RingDeriv smoothRing where
  toFun a := ⟨deriv (a : ℝ → ℂ),
    mem_smoothRing.mpr (contDiff_deriv_of_contDiff (contDiff_coe a))⟩
  map_add' := by
    intro a b
    apply Subtype.ext
    funext t
    show deriv ((a : ℝ → ℂ) + (b : ℝ → ℂ)) t
        = deriv (a : ℝ → ℂ) t + deriv (b : ℝ → ℂ) t
    exact deriv_add (differentiable_of_contDiff (contDiff_coe a) t)
      (differentiable_of_contDiff (contDiff_coe b) t)
  leibniz' := by
    intro a b
    apply Subtype.ext
    funext t
    show deriv ((a : ℝ → ℂ) * (b : ℝ → ℂ)) t
        = deriv (a : ℝ → ℂ) t * (b : ℝ → ℂ) t
          + (a : ℝ → ℂ) t * deriv (b : ℝ → ℂ) t
    exact deriv_mul (differentiable_of_contDiff (contDiff_coe a) t)
      (differentiable_of_contDiff (contDiff_coe b) t)

@[simp] lemma smoothDeriv_coe (a : smoothRing) :
    ((smoothDeriv a : smoothRing) : ℝ → ℂ) = deriv (a : ℝ → ℂ) := rfl

/-! ### Constants and reciprocals -/

/-- A constant, as an element of the smooth ring. -/
def constFn (c : ℂ) : smoothRing :=
  ⟨fun _ => c, mem_smoothRing.mpr contDiff_const⟩

@[simp] lemma constFn_coe (c : ℂ) :
    ((constFn c : smoothRing) : ℝ → ℂ) = fun _ => c := rfl

@[simp] lemma smoothDeriv_constFn (c : ℂ) : smoothDeriv (constFn c) = 0 := by
  apply Subtype.ext
  funext t
  show deriv (fun _ : ℝ => c) t = (0 : ℝ → ℂ) t
  simp

/-- Subtracting a constant does not change the derivation. This is the fact that
makes the coefficient family sign-independent: `D₊ = x - k` and `D₋ = x + k` have
the same derivative. -/
lemma smoothDeriv_sub_constFn (x : smoothRing) (c : ℂ) :
    smoothDeriv (x - constFn c) = smoothDeriv x := by
  rw [sub_eq_add_neg, smoothDeriv.map_add, smoothDeriv.map_neg, smoothDeriv_constFn,
    neg_zero, add_zero]

/-- The reciprocal of a nowhere-vanishing smooth function, as a ring element. -/
noncomputable def invFn (dD : smoothRing) (hne : ∀ t, (dD : ℝ → ℂ) t ≠ 0) :
    smoothRing :=
  ⟨fun t => ((dD : ℝ → ℂ) t)⁻¹,
    mem_smoothRing.mpr (ContDiff.inv (contDiff_coe dD) hne)⟩

@[simp] lemma invFn_coe (dD : smoothRing) (hne : ∀ t, (dD : ℝ → ℂ) t ≠ 0) :
    ((invFn dD hne : smoothRing) : ℝ → ℂ) = fun t => ((dD : ℝ → ℂ) t)⁻¹ := rfl

lemma invFn_mul (dD : smoothRing) (hne : ∀ t, (dD : ℝ → ℂ) t ≠ 0) :
    invFn dD hne * dD = 1 := by
  apply Subtype.ext
  funext t
  show ((dD : ℝ → ℂ) t)⁻¹ * (dD : ℝ → ℂ) t = (1 : ℝ → ℂ) t
  simpa using inv_mul_cancel₀ (hne t)

/-- **`hdu` for the reciprocal of `x - c`.**

This is the hypothesis `Coefficients.Q_eq_sum` runs on, produced with no division in
the ring: `map_inv_of_mul_eq_one` turns a two-sided inverse into the quotient rule,
and `smoothDeriv_sub_constFn` strips the constant. -/
lemma hdu_invFn_sub_constFn (x : smoothRing) (c : ℂ)
    (hne : ∀ t, ((x - constFn c : smoothRing) : ℝ → ℂ) t ≠ 0) :
    smoothDeriv (invFn (x - constFn c) hne)
      = -(smoothDeriv x) * (invFn (x - constFn c) hne) ^ 2 := by
  have hkey := smoothDeriv.map_inv_of_mul_eq_one (invFn_mul (x - constFn c) hne)
  rw [smoothDeriv_sub_constFn] at hkey
  exact hkey

/-! ### A globally smooth reciprocal coordinate on each punctured half-line -/

/-- Rescale the ordinary derivative by a fixed smooth function. This is again
a derivation: multiplication by the scale commutes with the Leibniz rule. -/
noncomputable def smoothDerivScaled (w : smoothRing) : RingDeriv smoothRing where
  toFun a := w * smoothDeriv a
  map_add' := by
    intro a b
    rw [smoothDeriv.map_add]
    ring
  leibniz' := by
    intro a b
    rw [smoothDeriv.leibniz]
    ring

/-- The logarithmic parameterization of one component of the punctured real
line: t ↦ σ exp(t), where σ is any fixed nonzero real number. -/
def expCoordinate (σ : ℝ) : smoothRing :=
  ⟨fun t => ((σ * Real.exp t : ℝ) : ℂ), by
    exact Complex.ofRealCLM.contDiff.comp
      (contDiff_const.mul Real.contDiff_exp)⟩

lemma expCoordinate_ne_zero {σ : ℝ} (hσ : σ ≠ 0) :
    ∀ t : ℝ, (expCoordinate σ : ℝ → ℂ) t ≠ 0 := by
  intro t
  change (σ : ℂ) * (Real.exp t : ℂ) ≠ 0
  exact mul_ne_zero (by exact_mod_cast hσ)
    (by exact_mod_cast (Real.exp_ne_zero t))

/-- The reciprocal of the logarithmic coordinate, globally smooth in t. -/
noncomputable def expCoordinateInv (σ : ℝ) (hσ : σ ≠ 0) : smoothRing :=
  invFn (expCoordinate σ) (expCoordinate_ne_zero hσ)

/-- The derivation d/dv expressed in the logarithmic parameter:
D = (σ exp t)⁻¹ d/dt. -/
noncomputable def expCoordinateDeriv (σ : ℝ) (hσ : σ ≠ 0) :
    RingDeriv smoothRing :=
  smoothDerivScaled (expCoordinateInv σ hσ)

/-- The ordinary derivative of the logarithmic coordinate is itself. -/
lemma smoothDeriv_expCoordinate (σ : ℝ) :
    smoothDeriv (expCoordinate σ) = expCoordinate σ := by
  apply Subtype.ext
  funext t
  show deriv (fun y : ℝ => ((σ * Real.exp y : ℝ) : ℂ)) t =
    ((σ * Real.exp t : ℝ) : ℂ)
  have hExp : HasDerivAt (fun y : ℝ => (Real.exp y : ℂ))
      (Real.exp t : ℂ) t :=
    (Real.hasDerivAt_exp t).ofReal_comp
  have hConst : HasDerivAt (fun _ : ℝ => (σ : ℂ)) 0 t :=
    hasDerivAt_const t (σ : ℂ)
  have hmul := hConst.mul hExp
  simpa only [Complex.ofReal_mul, zero_mul, zero_add] using hmul.deriv

/-- With respect to D, the physical coordinate has derivative one. -/
lemma expCoordinateDeriv_coordinate (σ : ℝ) (hσ : σ ≠ 0) :
    expCoordinateDeriv σ hσ (expCoordinate σ) = 1 := by
  change expCoordinateInv σ hσ * smoothDeriv (expCoordinate σ) = 1
  rw [smoothDeriv_expCoordinate]
  exact invFn_mul (expCoordinate σ) (expCoordinate_ne_zero hσ)

/-- With respect to D, the reciprocal coordinate has derivative -u². -/
lemma expCoordinateDeriv_inv (σ : ℝ) (hσ : σ ≠ 0) :
    expCoordinateDeriv σ hσ (expCoordinateInv σ hσ) =
      -(expCoordinateInv σ hσ) ^ 2 := by
  let x := expCoordinate σ
  let u := expCoordinateInv σ hσ
  have hxu : u * x = 1 := by
    exact invFn_mul x (expCoordinate_ne_zero hσ)
  have hraw : smoothDeriv u = -(smoothDeriv x) * u ^ 2 := by
    exact smoothDeriv.map_inv_of_mul_eq_one hxu
  change u * smoothDeriv u = -u ^ 2
  rw [hraw, smoothDeriv_expCoordinate]
  calc
    u * (-(x) * u ^ 2) = -(u * x) * u ^ 2 := by ring
    _ = -(1 : smoothRing) * u ^ 2 := by rw [hxu]
    _ = -u ^ 2 := by ring

/-- The rescaled derivation still kills constant functions. -/
lemma expCoordinateDeriv_const (σ : ℝ) (hσ : σ ≠ 0) (c : ℂ) :
    expCoordinateDeriv σ hσ (constFn c) = 0 := by
  change expCoordinateInv σ hσ * smoothDeriv (constFn c) = 0
  rw [smoothDeriv_constFn]
  simp

/-- The generic double-factorial correction recurrence, now instantiated for
the physical coordinate v = σ exp(t) and its reciprocal. This is a global
smooth-ring theorem on either component of the nonresonant set; no expression
is extended across v = 0. -/
theorem expCoordinate_centralCorrection_succ
    (σ : ℝ) (hσ : σ ≠ 0) (g : ℕ → ℂ) (j : ℕ) :
    expCoordinateDeriv σ hσ
        (centralCorrection (fun m => constFn (g m))
          (expCoordinateInv σ hσ) j * expCoordinateInv σ hσ)
      + constFn (g j) * (expCoordinateInv σ hσ) ^ 2 =
        centralCorrection (fun m => constFn (g m))
          (expCoordinateInv σ hσ) (j + 1) := by
  apply centralCorrection_succ
  · exact expCoordinateDeriv_coordinate σ hσ
  · exact expCoordinateDeriv_inv σ hσ
  · intro m
    exact expCoordinateDeriv_const σ hσ (g m)

/-- The saddle data of an actual stationary row, viewed as constants in the
logarithmic parameter. -/
noncomputable def stationaryRowSaddleData
    (h x0 : ℝ) (R n : ℕ) : ℕ → ℂ :=
  fun j => ThreeTen.chainF (ThreeTen.stationaryRowTower h x0 R n) j 0 0

/-- The double-factorial recurrence for the central correction of the actual
stationary-row saddle coefficients. -/
theorem stationaryRowCentralCorrection_succ
    (σ : ℝ) (hσ : σ ≠ 0) (h x0 : ℝ) (R n j : ℕ) :
    expCoordinateDeriv σ hσ
        (centralCorrection
          (fun m => constFn (stationaryRowSaddleData h x0 R n m))
          (expCoordinateInv σ hσ) j * expCoordinateInv σ hσ)
      + constFn (stationaryRowSaddleData h x0 R n j) *
          (expCoordinateInv σ hσ) ^ 2 =
        centralCorrection
          (fun m => constFn (stationaryRowSaddleData h x0 R n m))
          (expCoordinateInv σ hσ) (j + 1) := by
  exact expCoordinate_centralCorrection_succ σ hσ
    (stationaryRowSaddleData h x0 R n) j

/-- Evaluating the actual-row central correction at t gives precisely the
double-factorial sum in powers of the physical reciprocal 1/(σ exp t). -/
theorem stationaryRowCentralCorrection_apply
    (σ : ℝ) (hσ : σ ≠ 0) (h x0 : ℝ) (R n j : ℕ) (t : ℝ) :
    ((centralCorrection
        (fun m => constFn (stationaryRowSaddleData h x0 R n m))
        (expCoordinateInv σ hσ) j : smoothRing) : ℝ → ℂ) t =
      ∑ i ∈ Finset.range j,
        (-1 : ℂ) ^ i * (oddDoubleFactorial (i + 1) : ℂ) *
          stationaryRowSaddleData h x0 R n (j - (i + 1)) *
          (((σ * Real.exp t : ℝ) : ℂ)⁻¹) ^ (2 * (i + 1)) := by
  simp [centralCorrection, centralCorrectionTerm, stationaryRowSaddleData,
    expCoordinateInv, invFn_coe, constFn_coe, expCoordinate]

/-! ### The closed form, pointwise -/

/-- `Coefficients.Q_eq_sum`, evaluated at a point. -/
theorem Q_coe_apply (A x v u : smoothRing)
    (hdu : smoothDeriv u = -(smoothDeriv x) * u ^ 2) (j : ℕ) (t : ℝ) :
    ((Q smoothDeriv A v u j : smoothRing) : ℝ → ℂ) t
      = ∑ m ∈ range (2 * j + 2),
          ((Cf smoothDeriv A x v j m : smoothRing) : ℝ → ℂ) t * ((u : ℝ → ℂ) t) ^ m := by
  have hQ := Q_eq_sum smoothDeriv A x v u hdu j
  have hstep : evalHom t (Q smoothDeriv A v u j)
      = ∑ m ∈ range (2 * j + 2),
          evalHom t (Cf smoothDeriv A x v j m) * (evalHom t u) ^ m := by
    rw [hQ, map_sum]
    refine Finset.sum_congr rfl ?_
    intro m _
    rw [map_mul, map_pow]
  simpa only [evalHom_apply] using hstep

/-- The pointwise form of `Coefficients.Q_add_eq_sum`: one coefficient family, two
evaluations. The right-hand side is the summand of `Lattice.pairTerm`. -/
lemma endpoint_pair_sum (A x v up um : smoothRing) (j : ℕ) (t : ℝ) :
    (∑ m ∈ range (2 * j + 2),
        ((Cf smoothDeriv A x v j m : smoothRing) : ℝ → ℂ) t * ((up : ℝ → ℂ) t) ^ m)
      + (∑ m ∈ range (2 * j + 2),
        ((Cf smoothDeriv A x v j m : smoothRing) : ℝ → ℂ) t * ((um : ℝ → ℂ) t) ^ m)
      = ∑ m ∈ range (2 * j + 2),
        ((Cf smoothDeriv A x v j m : smoothRing) : ℝ → ℂ) t
          * (((up : ℝ → ℂ) t) ^ m + ((um : ℝ → ℂ) t) ^ m) := by
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro m _
  ring

/-! ### The expansion -/

/-- **The analytic half.** For a family of smooth ring elements satisfying the
Lemma-A recurrence pointwise on `[a, b]`, iterated integration by parts holds to
every order `J`, with no differentiability side conditions left to the caller:
smoothness supplies all four hypotheses of `ThreeTen.osc_ibp_iter`. -/
theorem osc_ibp_iter_smooth (F F1 : ℝ → ℝ) (a b : ℝ) (hab : a ≤ b)
    (hF : ∀ t ∈ Set.Icc a b, HasDerivAt F (F1 t) t)
    (hF1 : ContinuousOn F1 (Set.Icc a b))
    (Qs : ℕ → smoothRing)
    (hrec : ∀ j : ℕ, ∀ t ∈ Set.Icc a b,
      ((Qs (j + 1) : ℝ → ℂ)) t * (2 * Real.pi * Complex.I * (F1 t : ℂ))
        = -deriv ((Qs j : ℝ → ℂ)) t)
    (J : ℕ) :
    (∫ t in a..b, ((Qs 0 : ℝ → ℂ)) t * (2 * Real.pi * Complex.I * (F1 t : ℂ))
        * ThreeTen.eF F t)
      = ∑ j ∈ range J,
          (((Qs j : ℝ → ℂ)) b * ThreeTen.eF F b - ((Qs j : ℝ → ℂ)) a * ThreeTen.eF F a)
        + ∫ t in a..b, ((Qs J : ℝ → ℂ)) t * (2 * Real.pi * Complex.I * (F1 t : ℂ))
            * ThreeTen.eF F t :=
  ThreeTen.osc_ibp_iter F F1
    (fun j t => ((Qs j : ℝ → ℂ)) t * (2 * Real.pi * Complex.I * (F1 t : ℂ)))
    (fun j => ((Qs j : ℝ → ℂ)))
    (fun j => deriv ((Qs j : ℝ → ℂ)))
    a b hab hF hF1
    (fun j t _ => (differentiable_of_contDiff (contDiff_coe (Qs j)) t).hasDerivAt)
    (fun j => (contDiff_deriv_of_contDiff (contDiff_coe (Qs j))).continuous.continuousOn)
    (fun _ _ _ => rfl)
    (fun j t ht => hrec j t ht)
    J

/-- **The order-`J` endpoint expansion in closed form.**

For a smooth amplitude `A` and a phase `F` whose derivative `F1` has smooth
reciprocal data `(v, u)` on `[a, b]` — meaning `v · u · 2πi F1 = 1` there, so `v`
carries `1/(2πi)` and `u` carries `1/F1` — the oscillatory integral of `A · e(F)`
equals an order-`J` sum of endpoint terms, each one the Lemma-A polynomial in `u`
with the coefficients `Cf` of `Coefficients`, plus the order-`J` remainder.

The coefficients do not mention `u`. That is the pairing statement: run this twice,
at `u₊` and `u₋`, and `endpoint_pair_sum` collects the two endpoint terms into a
single sum over one coefficient family. -/
theorem osc_endpoint_expansion (F F1 : ℝ → ℝ) (a b : ℝ) (hab : a ≤ b)
    (hF : ∀ t ∈ Set.Icc a b, HasDerivAt F (F1 t) t)
    (hF1 : ContinuousOn F1 (Set.Icc a b))
    (A x v u : smoothRing)
    (hdu : smoothDeriv u = -(smoothDeriv x) * u ^ 2)
    (hvu : ∀ t ∈ Set.Icc a b,
      (v : ℝ → ℂ) t * (u : ℝ → ℂ) t * (2 * Real.pi * Complex.I * (F1 t : ℂ)) = 1)
    (J : ℕ) :
    (∫ t in a..b, (A : ℝ → ℂ) t * ThreeTen.eF F t)
      = ∑ j ∈ range J,
          ((∑ m ∈ range (2 * j + 2),
              ((Cf smoothDeriv A x v j m : smoothRing) : ℝ → ℂ) b * ((u : ℝ → ℂ) b) ^ m)
             * ThreeTen.eF F b
           - (∑ m ∈ range (2 * j + 2),
              ((Cf smoothDeriv A x v j m : smoothRing) : ℝ → ℂ) a * ((u : ℝ → ℂ) a) ^ m)
             * ThreeTen.eF F a)
        + ∫ t in a..b, ((Q smoothDeriv A v u J : smoothRing) : ℝ → ℂ) t
            * (2 * Real.pi * Complex.I * (F1 t : ℂ)) * ThreeTen.eF F t := by
  have hrec : ∀ j : ℕ, ∀ t ∈ Set.Icc a b,
      ((Q smoothDeriv A v u (j + 1) : smoothRing) : ℝ → ℂ) t
          * (2 * Real.pi * Complex.I * (F1 t : ℂ))
        = -deriv ((Q smoothDeriv A v u j : smoothRing) : ℝ → ℂ) t := by
    intro j t ht
    have hQstep : ((Q smoothDeriv A v u (j + 1) : smoothRing) : ℝ → ℂ) t
        = -(deriv ((Q smoothDeriv A v u j : smoothRing) : ℝ → ℂ) t)
            * (v : ℝ → ℂ) t * (u : ℝ → ℂ) t := by
      have hstep := congrArg (evalHom t) (Q_succ smoothDeriv A v u j)
      rw [map_mul, map_mul, map_neg] at hstep
      simpa only [evalHom_apply, smoothDeriv_coe] using hstep
    rw [hQstep]
    linear_combination
      (-(deriv ((Q smoothDeriv A v u j : smoothRing) : ℝ → ℂ) t)) * hvu t ht
  have hbase := osc_ibp_iter_smooth F F1 a b hab hF hF1
    (fun j => Q smoothDeriv A v u j) hrec J
  have hA : (∫ t in a..b, (A : ℝ → ℂ) t * ThreeTen.eF F t)
      = ∫ t in a..b, ((Q smoothDeriv A v u 0 : smoothRing) : ℝ → ℂ) t
          * (2 * Real.pi * Complex.I * (F1 t : ℂ)) * ThreeTen.eF F t := by
    refine intervalIntegral.integral_congr ?_
    intro t ht
    rw [Set.uIcc_of_le hab] at ht
    have hQ0 : ((Q smoothDeriv A v u 0 : smoothRing) : ℝ → ℂ) t
        = (A : ℝ → ℂ) t * (v : ℝ → ℂ) t * (u : ℝ → ℂ) t := by
      have hstep := congrArg (evalHom t) (Q_zero smoothDeriv A v u)
      rw [map_mul, map_mul] at hstep
      simpa only [evalHom_apply] using hstep
    show (A : ℝ → ℂ) t * ThreeTen.eF F t
        = ((Q smoothDeriv A v u 0 : smoothRing) : ℝ → ℂ) t
            * (2 * Real.pi * Complex.I * (F1 t : ℂ)) * ThreeTen.eF F t
    rw [hQ0]
    linear_combination (-((A : ℝ → ℂ) t * ThreeTen.eF F t)) * hvu t ht
  rw [hA, hbase]
  congr 1
  refine Finset.sum_congr rfl ?_
  intro j _
  show ((Q smoothDeriv A v u j : smoothRing) : ℝ → ℂ) b * ThreeTen.eF F b
      - ((Q smoothDeriv A v u j : smoothRing) : ℝ → ℂ) a * ThreeTen.eF F a
    = (∑ m ∈ range (2 * j + 2),
          ((Cf smoothDeriv A x v j m : smoothRing) : ℝ → ℂ) b * ((u : ℝ → ℂ) b) ^ m)
        * ThreeTen.eF F b
      - (∑ m ∈ range (2 * j + 2),
          ((Cf smoothDeriv A x v j m : smoothRing) : ℝ → ℂ) a * ((u : ℝ → ℂ) a) ^ m)
        * ThreeTen.eF F a
  rw [Q_coe_apply A x v u hdu j b, Q_coe_apply A x v u hdu j a]

end EndpointAlgebra
end DirichletDivisor
