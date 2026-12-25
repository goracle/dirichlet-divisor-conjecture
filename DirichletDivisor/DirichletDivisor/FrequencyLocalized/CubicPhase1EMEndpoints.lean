module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Rescale

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Euler–Maclaurin endpoint decomposition for an arbitrary continuous quadratic factor `G`

`CubicEndpointL53` proves `∫ F·cubicEMMain = (leading y-integral) + endpoint terms` for
`F = quadSumF n a b`.  The proof only uses continuity of `F`, so it is restated for any continuous
`G` (for Phase 1 level `i`: `G x = F(a, b; α_i x)`), with `l53G G l t w z = ∫_w^z G(x) x^l e(t x) dx`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Polynomial Finset
open scoped Nat

noncomputable def l53G (G : ℝ → ℂ) (l : ℕ) (t w z : ℝ) : ℂ :=
  ∫ x in w..z, G x * (((x : ℂ)) ^ l * unitPhase (t * x))

theorem l53G_integrand_continuous (G : ℝ → ℂ) (hG : Continuous G) (l : ℕ) (t : ℝ) :
    Continuous fun x : ℝ => G x * (((x : ℂ)) ^ l * unitPhase (t * x)) :=
  hG.mul ((Complex.continuous_ofReal.pow l).mul
    (unitPhase_continuous.comp (continuous_const.mul continuous_id)))

theorem G_mul_cubicP_integral_eq (G : ℝ → ℂ) (hG : Continuous G) (K j m : ℕ) (c : ℝ) (y : ℝ) (w z : ℝ) :
    (∫ x in w..z, G x *
        ((cubicP K j x c m).eval ((y : ℂ)) * unitPhase (c * y ^ 3 + x * y)))
      = unitPhase (c * y ^ 3) *
          ∑ l ∈ range (m + 1), (cubicPX K j c m l).eval ((y : ℂ)) * l53G G l y w z := by
  have hpt : ∀ x : ℝ, G x *
      ((cubicP K j x c m).eval ((y : ℂ)) * unitPhase (c * y ^ 3 + x * y))
      = ∑ l ∈ range (m + 1),
          (unitPhase (c * y ^ 3) * (cubicPX K j c m l).eval ((y : ℂ))) *
            (G x * (((x : ℂ)) ^ l * unitPhase (y * x))) := by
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
        (G x * (((x : ℂ)) ^ l * unitPhase (y * x)))) MeasureTheory.volume w z := by
    intro l _
    exact (continuous_const.mul (l53G_integrand_continuous G hG l y)).intervalIntegrable w z
  simp only [hpt]
  rw [intervalIntegral.integral_finsetSum hint, Finset.mul_sum]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [intervalIntegral.integral_const_mul]
  unfold l53G
  ring

/-- The Lemma 5.3 expansion of one Euler–Maclaurin endpoint contribution at height `y`. -/
noncomputable def emEndpointG (G : ℝ → ℂ) (K j m : ℕ) (c : ℝ) (y : ℝ) (w z : ℝ) : ℂ :=
  unitPhase (c * y ^ 3) *
    ∑ l ∈ range (m + 1), (cubicPX K j c m l).eval ((y : ℂ)) * l53G G l y w z

/-- The core reduction for the `iteratedDerivWithin` form that `cubicEMMain` actually contains. -/
theorem G_mul_iteratedDerivWithin_integral_eq (G : ℝ → ℂ) (hG : Continuous G) (K j m : ℕ) (hK : 0 < K) (c : ℝ)
    {y : ℝ} (hy : y ∈ Set.Icc (0 : ℝ) (K : ℝ)) (w z : ℝ) :
    (∫ x in w..z, G x *
        iteratedDerivWithin m (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) y)
      = emEndpointG G K j m c y w z := by
  have hfun : (fun x : ℝ => G x *
        iteratedDerivWithin m (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) y)
      = fun x : ℝ => G x *
        ((cubicP K j x c m).eval ((y : ℂ)) * unitPhase (c * y ^ 3 + x * y)) :=
    funext fun x => by rw [cubicIntegrand_iteratedDerivWithin_eq K j hK x c m hy]
  rw [hfun, G_mul_cubicP_integral_eq G hG K j m c y w z]
  unfold emEndpointG
  rfl


theorem G_mul_cubicEMMain_integral_eq (G : ℝ → ℂ) (hG : Continuous G) (K j M : ℕ) (hK : 0 < K) (c : ℝ) (w z : ℝ) :
    (∫ x in w..z, G x * cubicEMMain K j M x c)
      = (∫ x in w..z, G x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y))
        + (2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * l53G G 0 0 w z)
        + (2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * l53G G 0 (K : ℝ) w z)
        + ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
            (emEndpointG G K j (2 * s - 1) c (K : ℝ) w z
              - emEndpointG G K j (2 * s - 1) c 0 w z) := by
  have hKend : (K : ℝ) ∈ Set.Icc (0 : ℝ) (K : ℝ) := ⟨Nat.cast_nonneg K, le_rfl⟩
  have h0end : (0 : ℝ) ∈ Set.Icc (0 : ℝ) (K : ℝ) := ⟨le_rfl, Nat.cast_nonneg K⟩
  -- integrability of the four pieces
  have iA : IntervalIntegrable
      (fun x : ℝ => G x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y))
      MeasureTheory.volume w z :=
    ((hG).mul (cubicIntegral_continuous_x K j c)).intervalIntegrable _ _
  have hptC : ∀ y : ℝ, Continuous fun x : ℝ => cubicIntegrand K j x c y := fun y =>
    ((cubicIntegrand_joint_contDiff K j c 0).continuous).comp
      (continuous_id.prodMk continuous_const)
  have iB : IntervalIntegrable
      (fun x : ℝ => G x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c 0))
      MeasureTheory.volume w z :=
    ((hG).mul
      ((continuous_const_smul ((2 : ℝ)⁻¹)).comp (hptC 0))).intervalIntegrable _ _
  have iC : IntervalIntegrable
      (fun x : ℝ => G x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ)))
      MeasureTheory.volume w z :=
    ((hG).mul
      ((continuous_const_smul ((2 : ℝ)⁻¹)).comp (hptC (K : ℝ)))).intervalIntegrable _ _
  have iDK : ∀ s : ℕ, IntervalIntegrable
      (fun x : ℝ => G x *
        iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) (K : ℝ))
      MeasureTheory.volume w z := fun s =>
    ((hG).mul
      (cubicIntegrand_iteratedDerivWithin_endpoint_continuous K j hK c _
        hKend)).intervalIntegrable _ _
  have iD0 : ∀ s : ℕ, IntervalIntegrable
      (fun x : ℝ => G x *
        iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) 0)
      MeasureTheory.volume w z := fun s =>
    ((hG).mul
      (cubicIntegrand_iteratedDerivWithin_endpoint_continuous K j hK c _
        h0end)).intervalIntegrable _ _
  have iD : IntervalIntegrable
      (fun x : ℝ => G x * ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
        (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
          iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) 0))
      MeasureTheory.volume w z := by
    refine ((hG).mul ?_).intervalIntegrable _ _
    refine continuous_finite_sum_aux _ _ fun s _ => ?_
    exact (continuous_const_smul ((_root_.bernoulli (2 * s) / (2 * s)! : ℝ))).comp
      ((cubicIntegrand_iteratedDerivWithin_endpoint_continuous K j hK c _ hKend).sub
        (cubicIntegrand_iteratedDerivWithin_endpoint_continuous K j hK c _ h0end))
  -- the zero endpoint: `f(0) = 0^j` carries no `x`
  have hB : (∫ x in w..z, G x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c 0))
      = (2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * l53G G 0 0 w z) := by
    have h1 : ∀ x : ℝ, G x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c 0)
        = ((2 : ℝ)⁻¹ : ℝ) • (((0 : ℂ)) ^ j *
            (G x * (((x : ℂ)) ^ 0 * unitPhase (0 * x)))) := by
      intro x
      rw [cubicIntegrand_at_zero, unitPhase_zero_mul, pow_zero, mul_one, mul_one,
        Complex.real_smul, Complex.real_smul]
      ring
    simp only [h1]
    rw [intervalIntegral.integral_smul, intervalIntegral.integral_const_mul]
    unfold l53G
    rfl
  -- the `K` endpoint: `f(K) = e(cK³)·e(Kx)`
  have hC : (∫ x in w..z, G x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ)))
      = (2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * l53G G 0 (K : ℝ) w z) := by
    have h1 : ∀ x : ℝ, G x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ))
        = ((2 : ℝ)⁻¹ : ℝ) • (unitPhase (c * (K : ℝ) ^ 3) *
            (G x * (((x : ℂ)) ^ 0 * unitPhase ((K : ℝ) * x)))) := by
      intro x
      rw [cubicIntegrand_at_endpoint K j x c hK,
        show c * (K : ℝ) ^ 3 + x * (K : ℝ) = c * (K : ℝ) ^ 3 + (K : ℝ) * x by ring,
        unitPhase_add, pow_zero, Complex.real_smul, Complex.real_smul]
      ring
    simp only [h1]
    rw [intervalIntegral.integral_smul, intervalIntegral.integral_const_mul]
    unfold l53G
    rfl
  -- the Bernoulli sum, term by term
  have hD : (∫ x in w..z, G x * ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
        (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
          iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) 0))
      = ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
          (emEndpointG G K j (2 * s - 1) c (K : ℝ) w z
            - emEndpointG G K j (2 * s - 1) c 0 w z) := by
    have hmul : ∀ x : ℝ, G x *
        ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
          (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
            iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Set.Icc (0 : ℝ) (K : ℝ)) 0)
        = ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
            (G x * iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
                (Set.Icc (0 : ℝ) (K : ℝ)) (K : ℝ)
              - G x * iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
                (Set.Icc (0 : ℝ) (K : ℝ)) 0) := by
      intro x
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [Complex.real_smul, Complex.real_smul]
      ring
    have hintD : ∀ s ∈ Ico 1 M, IntervalIntegrable
        (fun x : ℝ => (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
          (G x * iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Set.Icc (0 : ℝ) (K : ℝ)) (K : ℝ)
            - G x * iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Set.Icc (0 : ℝ) (K : ℝ)) 0)) MeasureTheory.volume w z := by
      intro s _
      exact ((iDK s).sub (iD0 s)).smul ((_root_.bernoulli (2 * s) / (2 * s)! : ℝ))
    simp only [hmul]
    rw [intervalIntegral.integral_finsetSum hintD]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [intervalIntegral.integral_smul, intervalIntegral.integral_sub (iDK s) (iD0 s),
      G_mul_iteratedDerivWithin_integral_eq G hG K j (2 * s - 1) hK c hKend w z,
      G_mul_iteratedDerivWithin_integral_eq G hG K j (2 * s - 1) hK c h0end w z]
  -- split the integral into the four pieces and substitute
  have hfun : (fun x : ℝ => G x * cubicEMMain K j M x c)
      = fun x : ℝ =>
        (((G x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y))
            + G x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c 0))
            + G x * ((2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ)))
            + G x * ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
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
