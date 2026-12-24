module

public import DirichletDivisor.FrequencyLocalized.CubicPolyXExpand
public import DirichletDivisor.FrequencyLocalized.CubicEMClosed
public import DirichletDivisor.FrequencyLocalized.CubicEMMainContinuous

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Euler–Maclaurin endpoint terms as Lemma 5.3 objects (WP C9, part 2)

`cubic_integral_EM_split'` replaces `F · (K^{-j} · cubicSumW)` by `F · cubicEMMain` under the
`x`-integral, where

  `cubicEMMain = ∫_0^K f + ½f(0) + ½f(K) + ∑_{s<M} (B_{2s}/(2s)!)(f^{(2s-1)}(K) - f^{(2s-1)}(0))`,
  `f(y) = (y/K)^j e(c y³ + x y)`.

Everything in `cubicEMMain` *except* the leading `y`-integral is a value of `f` or of one of its
`y`-derivatives at an endpoint, hence of the form `(polynomial in x)·e(c y³ + x y)` with `y` fixed.
Expanding that polynomial in powers of `x` (`cubicP_eq_sum_x_pow`) and integrating against `F`
turns each such term into a finite combination of

  `l53Obj n l a b t w z = ∫_w^z F(x) · x^l · e(t x) dx`,

which is exactly the integral `lemma53_closed` evaluates (its `near`/`far` branches, with `t = y`).
This is the join: after this file, the only part of `∫ F · cubicEMMain` not expressed through
Lemma 5.3 is the leading `y`-integral `∫_0^K f`, which is Lemma 5.5's double-integral object.

Main results:
* `l53Obj` — the Lemma 5.3 integral, named;
* `quadSumF_mul_cubicP_integral_eq` — the core reduction for a single endpoint `y`;
* `emEndpointL53`, `quadSumF_mul_iteratedDerivWithin_integral_eq` — the same for the
  within-derivatives that the Euler–Maclaurin sum actually uses;
* `quadSumF_mul_cubicEMMain_integral_eq` — the whole `x`-integral of `F · cubicEMMain`, with every
  term but the leading `y`-integral written through `l53Obj`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Polynomial Finset
open scoped Nat

/-- **The Lemma 5.3 integral**, `∫_w^z F(x) x^l e(t x) dx` with `F = quadSumF n a b`.  This is the
left-hand side of both branches of `lemma53_closed` (there with `n = s + 1` and `t` the frequency),
so every occurrence below is something the near/far evaluators can compute. -/
noncomputable def l53Obj (n l : ℕ) (a b t w z : ℝ) : ℂ :=
  ∫ x in w..z, quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x))

theorem l53_integrand_continuous (n l : ℕ) (a b t : ℝ) :
    Continuous fun x : ℝ => quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) := by
  have hup : Continuous fun x : ℝ => unitPhase (t * x) := by
    first
      | exact unitPhase_continuous.comp (continuous_const.mul continuous_id)
      | exact unitPhase_continuous.comp (by fun_prop)
      | fun_prop
  have hpow : Continuous fun x : ℝ => ((x : ℂ)) ^ l := by
    first
      | exact (Complex.continuous_ofReal).pow l
      | fun_prop
  exact (quadSumF_continuous n a b).mul (hpow.mul hup)

theorem l53_integrand_intervalIntegrable (n l : ℕ) (a b t w z : ℝ) :
    IntervalIntegrable
      (fun x : ℝ => quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x)))
      MeasureTheory.volume w z :=
  (l53_integrand_continuous n l a b t).intervalIntegrable w z

theorem unitPhase_zero_mul (x : ℝ) : unitPhase (0 * x) = 1 := by
  rw [zero_mul]
  unfold unitPhase
  norm_num

/-- **Core reduction.**  Pairing `F` against `(cubicP K j x c m).eval y · e(c y³ + x y)` — the
`m`-th `y`-derivative of `f` at a fixed `y` — gives a finite combination of Lemma 5.3 integrals at
frequency `t = y`, with `x`-free coefficients `(cubicPX K j c m l).eval y`. -/
theorem quadSumF_mul_cubicP_integral_eq (K j n m : ℕ) (a b c : ℝ) (y : ℝ) (w z : ℝ) :
    (∫ x in w..z, quadSumF n a b x *
        ((cubicP K j x c m).eval ((y : ℂ)) * unitPhase (c * y ^ 3 + x * y)))
      = unitPhase (c * y ^ 3) *
          ∑ l ∈ range (m + 1), (cubicPX K j c m l).eval ((y : ℂ)) * l53Obj n l a b y w z := by
  have hpt : ∀ x : ℝ, quadSumF n a b x *
      ((cubicP K j x c m).eval ((y : ℂ)) * unitPhase (c * y ^ 3 + x * y))
      = ∑ l ∈ range (m + 1),
          (unitPhase (c * y ^ 3) * (cubicPX K j c m l).eval ((y : ℂ))) *
            (quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (y * x))) := by
    intro x
    have hadd : unitPhase (c * y ^ 3 + x * y) = unitPhase (c * y ^ 3) * unitPhase (y * x) := by
      rw [show c * y ^ 3 + x * y = c * y ^ 3 + y * x by ring, unitPhase_add]
    rw [hadd, cubicP_eq_sum_x_pow K j x c m]
    have heval : ((∑ l ∈ range (m + 1), C (((x : ℂ)) ^ l) * cubicPX K j c m l).eval ((y : ℂ)))
        = ∑ l ∈ range (m + 1), ((x : ℂ)) ^ l * (cubicPX K j c m l).eval ((y : ℂ)) := by
      rw [Polynomial.eval_finsetSum]
      exact Finset.sum_congr rfl fun l _ => by rw [eval_mul, eval_C]
    rw [heval]
    rw [Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by ring
  have hint : ∀ l ∈ range (m + 1), IntervalIntegrable
      (fun x : ℝ => (unitPhase (c * y ^ 3) * (cubicPX K j c m l).eval ((y : ℂ))) *
        (quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (y * x)))) MeasureTheory.volume w z := by
    intro l _
    exact (continuous_const.mul (l53_integrand_continuous n l a b y)).intervalIntegrable w z
  simp only [hpt]
  rw [intervalIntegral.integral_finsetSum hint, Finset.mul_sum]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [intervalIntegral.integral_const_mul]
  unfold l53Obj
  ring

/-- The Lemma 5.3 expansion of one Euler–Maclaurin endpoint contribution at height `y`. -/
noncomputable def emEndpointL53 (K j n m : ℕ) (a b c : ℝ) (y : ℝ) (w z : ℝ) : ℂ :=
  unitPhase (c * y ^ 3) *
    ∑ l ∈ range (m + 1), (cubicPX K j c m l).eval ((y : ℂ)) * l53Obj n l a b y w z

/-- The core reduction for the `iteratedDerivWithin` form that `cubicEMMain` actually contains. -/
theorem quadSumF_mul_iteratedDerivWithin_integral_eq (K j n m : ℕ) (hK : 0 < K) (a b c : ℝ)
    {y : ℝ} (hy : y ∈ Set.Icc (0 : ℝ) (K : ℝ)) (w z : ℝ) :
    (∫ x in w..z, quadSumF n a b x *
        iteratedDerivWithin m (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) y)
      = emEndpointL53 K j n m a b c y w z := by
  have hfun : (fun x : ℝ => quadSumF n a b x *
        iteratedDerivWithin m (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) y)
      = fun x : ℝ => quadSumF n a b x *
        ((cubicP K j x c m).eval ((y : ℂ)) * unitPhase (c * y ^ 3 + x * y)) :=
    funext fun x => by rw [cubicIntegrand_iteratedDerivWithin_eq K j hK x c m hy]
  rw [hfun, quadSumF_mul_cubicP_integral_eq K j n m a b c y w z]
  unfold emEndpointL53
  rfl

/-- Continuity in `x` of the Euler–Maclaurin main integral, extracted so that the four pieces of
`cubicEMMain` can be integrated separately. -/
theorem cubicIntegral_continuous_x (K j : ℕ) (c : ℝ) :
    Continuous fun x : ℝ => ∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y := by
  have hH : Continuous fun p : ℝ × ℝ => cubicIntegrand K j p.1 c p.2 :=
    (cubicIntegrand_joint_contDiff K j c 0).continuous
  first
    | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
        (f := fun x y => cubicIntegrand K j x c y) hH 0 (K : ℝ)
    | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous
        (f := fun x y => cubicIntegrand K j x c y) (a₀ := 0) hH continuous_const

/-- **The join.**  The whole `x`-integral of `F · cubicEMMain`, with every term except the leading
`y`-integral written through `l53Obj`, i.e. through integrals that `lemma53_closed` evaluates. -/
theorem quadSumF_mul_cubicEMMain_integral_eq (K j M n : ℕ) (hK : 0 < K) (a b c : ℝ) (w z : ℝ) :
    (∫ x in w..z, quadSumF n a b x * cubicEMMain K j M x c)
      = (∫ x in w..z, quadSumF n a b x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y))
        + (2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * l53Obj n 0 a b 0 w z)
        + (2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * l53Obj n 0 a b (K : ℝ) w z)
        + ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
            (emEndpointL53 K j n (2 * s - 1) a b c (K : ℝ) w z
              - emEndpointL53 K j n (2 * s - 1) a b c 0 w z) := by
  have hKend : (K : ℝ) ∈ Set.Icc (0 : ℝ) (K : ℝ) := ⟨Nat.cast_nonneg K, le_rfl⟩
  have h0end : (0 : ℝ) ∈ Set.Icc (0 : ℝ) (K : ℝ) := ⟨le_rfl, Nat.cast_nonneg K⟩
  -- integrability of the four pieces
  have iA : IntervalIntegrable
      (fun x : ℝ => quadSumF n a b x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y))
      MeasureTheory.volume w z :=
    ((quadSumF_continuous n a b).mul (cubicIntegral_continuous_x K j c)).intervalIntegrable _ _
  have hptC : ∀ y : ℝ, Continuous fun x : ℝ => cubicIntegrand K j x c y := fun y =>
    ((cubicIntegrand_joint_contDiff K j c 0).continuous).comp
      (continuous_id.prodMk continuous_const)
  have iB : IntervalIntegrable
      (fun x : ℝ => quadSumF n a b x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c 0))
      MeasureTheory.volume w z :=
    ((quadSumF_continuous n a b).mul
      ((continuous_const_smul ((2 : ℝ)⁻¹)).comp (hptC 0))).intervalIntegrable _ _
  have iC : IntervalIntegrable
      (fun x : ℝ => quadSumF n a b x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ)))
      MeasureTheory.volume w z :=
    ((quadSumF_continuous n a b).mul
      ((continuous_const_smul ((2 : ℝ)⁻¹)).comp (hptC (K : ℝ)))).intervalIntegrable _ _
  have iDK : ∀ s : ℕ, IntervalIntegrable
      (fun x : ℝ => quadSumF n a b x *
        iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) (K : ℝ))
      MeasureTheory.volume w z := fun s =>
    ((quadSumF_continuous n a b).mul
      (cubicIntegrand_iteratedDerivWithin_endpoint_continuous K j hK c _
        hKend)).intervalIntegrable _ _
  have iD0 : ∀ s : ℕ, IntervalIntegrable
      (fun x : ℝ => quadSumF n a b x *
        iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) 0)
      MeasureTheory.volume w z := fun s =>
    ((quadSumF_continuous n a b).mul
      (cubicIntegrand_iteratedDerivWithin_endpoint_continuous K j hK c _
        h0end)).intervalIntegrable _ _
  have iD : IntervalIntegrable
      (fun x : ℝ => quadSumF n a b x * ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
        (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
          iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) 0))
      MeasureTheory.volume w z := by
    refine ((quadSumF_continuous n a b).mul ?_).intervalIntegrable _ _
    refine continuous_finite_sum_aux _ _ fun s _ => ?_
    exact (continuous_const_smul ((_root_.bernoulli (2 * s) / (2 * s)! : ℝ))).comp
      ((cubicIntegrand_iteratedDerivWithin_endpoint_continuous K j hK c _ hKend).sub
        (cubicIntegrand_iteratedDerivWithin_endpoint_continuous K j hK c _ h0end))
  -- the zero endpoint: `f(0) = 0^j` carries no `x`
  have hB : (∫ x in w..z, quadSumF n a b x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c 0))
      = (2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * l53Obj n 0 a b 0 w z) := by
    have h1 : ∀ x : ℝ, quadSumF n a b x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c 0)
        = ((2 : ℝ)⁻¹ : ℝ) • (((0 : ℂ)) ^ j *
            (quadSumF n a b x * (((x : ℂ)) ^ 0 * unitPhase (0 * x)))) := by
      intro x
      rw [cubicIntegrand_at_zero, unitPhase_zero_mul, pow_zero, mul_one, mul_one,
        Complex.real_smul, Complex.real_smul]
      ring
    simp only [h1]
    rw [intervalIntegral.integral_smul, intervalIntegral.integral_const_mul]
    unfold l53Obj
    rfl
  -- the `K` endpoint: `f(K) = e(cK³)·e(Kx)`
  have hC : (∫ x in w..z, quadSumF n a b x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ)))
      = (2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * l53Obj n 0 a b (K : ℝ) w z) := by
    have h1 : ∀ x : ℝ, quadSumF n a b x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ))
        = ((2 : ℝ)⁻¹ : ℝ) • (unitPhase (c * (K : ℝ) ^ 3) *
            (quadSumF n a b x * (((x : ℂ)) ^ 0 * unitPhase ((K : ℝ) * x)))) := by
      intro x
      rw [cubicIntegrand_at_endpoint K j x c hK,
        show c * (K : ℝ) ^ 3 + x * (K : ℝ) = c * (K : ℝ) ^ 3 + (K : ℝ) * x by ring,
        unitPhase_add, pow_zero, Complex.real_smul, Complex.real_smul]
      ring
    simp only [h1]
    rw [intervalIntegral.integral_smul, intervalIntegral.integral_const_mul]
    unfold l53Obj
    rfl
  -- the Bernoulli sum, term by term
  have hD : (∫ x in w..z, quadSumF n a b x * ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
        (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
          iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) 0))
      = ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
          (emEndpointL53 K j n (2 * s - 1) a b c (K : ℝ) w z
            - emEndpointL53 K j n (2 * s - 1) a b c 0 w z) := by
    have hmul : ∀ x : ℝ, quadSumF n a b x *
        ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
          (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
            iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) 0)
        = ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
            (quadSumF n a b x * iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
                (Set.Icc (0 : ℝ) (K : ℝ)) (K : ℝ)
              - quadSumF n a b x * iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
                (Set.Icc (0 : ℝ) (K : ℝ)) 0) := by
      intro x
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [Complex.real_smul, Complex.real_smul]
      ring
    have hintD : ∀ s ∈ Ico 1 M, IntervalIntegrable
        (fun x : ℝ => (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
          (quadSumF n a b x * iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Set.Icc (0 : ℝ) (K : ℝ)) (K : ℝ)
            - quadSumF n a b x * iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Set.Icc (0 : ℝ) (K : ℝ)) 0)) MeasureTheory.volume w z := by
      intro s _
      exact ((iDK s).sub (iD0 s)).smul ((_root_.bernoulli (2 * s) / (2 * s)! : ℝ))
    simp only [hmul]
    rw [intervalIntegral.integral_finsetSum hintD]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [intervalIntegral.integral_smul, intervalIntegral.integral_sub (iDK s) (iD0 s),
      quadSumF_mul_iteratedDerivWithin_integral_eq K j n (2 * s - 1) hK a b c hKend w z,
      quadSumF_mul_iteratedDerivWithin_integral_eq K j n (2 * s - 1) hK a b c h0end w z]
  -- split the integral into the four pieces and substitute
  have hfun : (fun x : ℝ => quadSumF n a b x * cubicEMMain K j M x c)
      = fun x : ℝ =>
        (((quadSumF n a b x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y))
            + quadSumF n a b x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c 0))
            + quadSumF n a b x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ)))
            + quadSumF n a b x * ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
              (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
                  (Set.Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
                iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
                  (Set.Icc (0 : ℝ) (K : ℝ)) 0) :=
    funext fun x => by unfold cubicEMMain; rw [mul_add, mul_add, mul_add]
  rw [hfun, intervalIntegral.integral_add ((iA.add iB).add iC) iD,
    intervalIntegral.integral_add (iA.add iB) iC,
    intervalIntegral.integral_add iA iB, hB, hC, hD]

end ThreeTen
end DirichletDivisor
