module

public import DirichletDivisor.FrequencyLocalized.CubicEMMagnitude
public import DirichletDivisor.FrequencyLocalized.PhaseModulus

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `x`-dependence of the Euler–Maclaurin main term

The integrand factors exactly:

    (y/K)^j e(cy³ + xy) = [(y/K)^j e(cy³)] · e(xy),

so the `x`-dependence of the main integral is a pure Fourier factor against a weight that does not
involve `x` at all.  Two things follow.

*The modulus in `x` is immediate.*  With `|weight| ≤ 1` on `[0, K]` and `‖e(xy) - e(ty)‖ ≤ 4πy|x-t|`
from `unitPhase_sub_norm_le`, the integral moves by at most `4πK²|x - t|`, and the endpoint term
`f(K) = e(cK³ + xK)` by at most `4πK|x - t|`.  The other endpoint, `f(0) = 0^j`, does not depend on
`x` at all.

*The factorization is also the paper's route.*  Against the quadratic factor `F`, Fubini turns

    ∫_x F(x) ∫_y (y/K)^j e(cy³ + xy) dy dx   into   ∫_y (y/K)^j e(cy³) · (∫_x F(x) e(xy) dx) dy,

and the inner `x`-integral is exactly the Lemma 5.3 object that `CubicBoundaryIntegral` and the
`CubicFar*`/`CubicNear*` chain already evaluate — `∫ F(x) x^l e(tx) dx` reduced to quadratic sums.
So the `x`-integral of the product need not be quadratured at all; `QuadratureRect` is the fallback
for pieces where the swap is not available, not the main route.

Left as a hypothesis: the `x`-modulus of the Bernoulli terms.  Those carry `x` inside
`cubicP K j x c m`, polynomially of degree `m`, so a bound needs a Lipschitz estimate on that
recursion rather than the phase alone.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset Set intervalIntegral
open scoped Nat

/-- The weight carrying the `x`-free part of the cubic integrand. -/
noncomputable def cubicWeight (K j : ℕ) (c : ℝ) (y : ℝ) : ℂ :=
  (((y / (K : ℝ) : ℝ)) : ℂ) ^ j * unitPhase (c * y ^ 3)

/-- **Exact factorization of the `x`-dependence.** -/
theorem cubicIntegrand_factor_x (K j : ℕ) (x c y : ℝ) :
    cubicIntegrand K j x c y = cubicWeight K j c y * unitPhase (x * y) := by
  have hexp : Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c * y ^ 3 + x * y : ℝ) : ℂ)) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c * y ^ 3 : ℝ) : ℂ)) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((x * y : ℝ) : ℂ)) := by
    rw [← Complex.exp_add]
    congr 1
    push_cast
    ring
  unfold cubicIntegrand cubicWeight unitPhase
  rw [hexp]
  ring

/-- The weight has modulus at most one on `[0, K]`. -/
theorem cubicWeight_norm_le_one (K j : ℕ) (c : ℝ) (hK : 0 < K) {y : ℝ}
    (hy0 : 0 ≤ y) (hyK : y ≤ (K : ℝ)) : ‖cubicWeight K j c y‖ ≤ 1 := by
  have hKR : (0:ℝ) < (K : ℝ) := by exact_mod_cast hK
  have hdiv0 : (0:ℝ) ≤ y / (K : ℝ) := div_nonneg hy0 hKR.le
  have hdiv1 : y / (K : ℝ) ≤ 1 := by
    rw [div_le_one hKR]
    exact hyK
  unfold cubicWeight
  rw [norm_mul, unitPhase_norm, mul_one, norm_pow, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg hdiv0]
  first
  | exact pow_le_one₀ hdiv0 hdiv1
  | exact pow_le_one _ hdiv0 hdiv1

/-- **Modulus in `x` of the main integral.** -/
theorem cubicIntegrand_integral_sub_norm_le (K j : ℕ) (c x t : ℝ) (hK : 0 < K) :
    ‖(∫ y in (0:ℝ)..(K : ℝ), cubicIntegrand K j x c y) -
        (∫ y in (0:ℝ)..(K : ℝ), cubicIntegrand K j t c y)‖ ≤
      4 * Real.pi * (K : ℝ) ^ 2 * |x - t| := by
  have hKR : (0:ℝ) < (K : ℝ) := by exact_mod_cast hK
  have hint1 : IntervalIntegrable (fun y => cubicIntegrand K j x c y)
      MeasureTheory.volume 0 (K : ℝ) :=
    ((cubicIntegrand_contDiff K j x c 0).continuous).intervalIntegrable 0 (K : ℝ)
  have hint2 : IntervalIntegrable (fun y => cubicIntegrand K j t c y)
      MeasureTheory.volume 0 (K : ℝ) :=
    ((cubicIntegrand_contDiff K j t c 0).continuous).intervalIntegrable 0 (K : ℝ)
  rw [← intervalIntegral.integral_sub hint1 hint2]
  have hpt : ∀ y ∈ Set.uIoc (0:ℝ) (K : ℝ),
      ‖cubicIntegrand K j x c y - cubicIntegrand K j t c y‖ ≤
        4 * Real.pi * (K : ℝ) * |x - t| := by
    intro y hy
    rw [Set.uIoc_of_le hKR.le] at hy
    have hy0 : (0:ℝ) ≤ y := le_of_lt hy.1
    have hyK : y ≤ (K : ℝ) := hy.2
    rw [cubicIntegrand_factor_x, cubicIntegrand_factor_x, ← mul_sub, norm_mul]
    have hw := cubicWeight_norm_le_one K j c hK hy0 hyK
    have hph : ‖unitPhase (x * y) - unitPhase (t * y)‖ ≤ 4 * Real.pi * (K : ℝ) * |x - t| := by
      have h := unitPhase_sub_norm_le (x * y) (t * y)
      have harg : |x * y - t * y| = |x - t| * y := by
        have hre : x * y - t * y = (x - t) * y := by ring
        rw [hre, abs_mul, abs_of_nonneg hy0]
      rw [harg] at h
      have hstep : 4 * Real.pi * (|x - t| * y) ≤ 4 * Real.pi * (|x - t| * (K : ℝ)) := by
        have hmul : |x - t| * y ≤ |x - t| * (K : ℝ) :=
          mul_le_mul_of_nonneg_left hyK (abs_nonneg _)
        exact mul_le_mul_of_nonneg_left hmul (by positivity)
      calc ‖unitPhase (x * y) - unitPhase (t * y)‖ ≤ 4 * Real.pi * (|x - t| * y) := h
        _ ≤ 4 * Real.pi * (|x - t| * (K : ℝ)) := hstep
        _ = 4 * Real.pi * (K : ℝ) * |x - t| := by ring
    have hwnn : (0:ℝ) ≤ ‖cubicWeight K j c y‖ := norm_nonneg _
    have hphnn : (0:ℝ) ≤ ‖unitPhase (x * y) - unitPhase (t * y)‖ := norm_nonneg _
    calc ‖cubicWeight K j c y‖ * ‖unitPhase (x * y) - unitPhase (t * y)‖
        ≤ 1 * ‖unitPhase (x * y) - unitPhase (t * y)‖ :=
          mul_le_mul_of_nonneg_right hw hphnn
      _ = ‖unitPhase (x * y) - unitPhase (t * y)‖ := one_mul _
      _ ≤ 4 * Real.pi * (K : ℝ) * |x - t| := hph
  have hbound := intervalIntegral.norm_integral_le_of_norm_le_const hpt
  rw [abs_of_nonneg (by linarith : (0:ℝ) ≤ (K : ℝ) - 0), sub_zero] at hbound
  calc ‖∫ y in (0:ℝ)..(K : ℝ), (cubicIntegrand K j x c y - cubicIntegrand K j t c y)‖
      ≤ 4 * Real.pi * (K : ℝ) * |x - t| * (K : ℝ) := hbound
    _ = 4 * Real.pi * (K : ℝ) ^ 2 * |x - t| := by ring

/-- **Modulus in `x` of the Euler–Maclaurin main term**, given the Bernoulli part. -/
theorem cubicEMMain_sub_norm_le (K j M : ℕ) (c x t D : ℝ) (hK : 0 < K)
    (hBern : ‖(∑ s ∈ Finset.Ico 1 M, ((bernoulli (2 * s) / (2 * s)! : ℝ)) •
          (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
            iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Icc (0 : ℝ) (K : ℝ)) 0)) -
        (∑ s ∈ Finset.Ico 1 M, ((bernoulli (2 * s) / (2 * s)! : ℝ)) •
          (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j t c)
              (Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
            iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j t c)
              (Icc (0 : ℝ) (K : ℝ)) 0))‖ ≤ D) :
    ‖cubicEMMain K j M x c - cubicEMMain K j M t c‖ ≤
      4 * Real.pi * (K : ℝ) ^ 2 * |x - t| + 2 * Real.pi * (K : ℝ) * |x - t| + D := by
  have hKR : (0:ℝ) < (K : ℝ) := by exact_mod_cast hK
  have hI := cubicIntegrand_integral_sub_norm_le K j c x t hK
  -- the left endpoint does not depend on `x`
  have h0 : cubicIntegrand K j x c 0 = cubicIntegrand K j t c 0 := by
    rw [cubicIntegrand_at_zero, cubicIntegrand_at_zero]
  -- the right endpoint moves by the phase alone
  have hKe : ‖(2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ) -
      (2 : ℝ)⁻¹ • cubicIntegrand K j t c (K : ℝ)‖ ≤
        2 * Real.pi * (K : ℝ) * |x - t| := by
    rw [cubicIntegrand_at_endpoint K j x c hK, cubicIntegrand_at_endpoint K j t c hK,
      ← smul_sub, norm_smul, Real.norm_eq_abs,
      abs_of_nonneg (by norm_num : (0:ℝ) ≤ (2:ℝ)⁻¹)]
    have hph := unitPhase_sub_norm_le (c * (K : ℝ) ^ 3 + x * (K : ℝ))
      (c * (K : ℝ) ^ 3 + t * (K : ℝ))
    have harg : |(c * (K : ℝ) ^ 3 + x * (K : ℝ)) - (c * (K : ℝ) ^ 3 + t * (K : ℝ))| =
        |x - t| * (K : ℝ) := by
      have hre : (c * (K : ℝ) ^ 3 + x * (K : ℝ)) - (c * (K : ℝ) ^ 3 + t * (K : ℝ)) =
          (x - t) * (K : ℝ) := by ring
      rw [hre, abs_mul, abs_of_nonneg hKR.le]
    rw [harg] at hph
    nlinarith [Real.pi_pos, abs_nonneg (x - t)]
  unfold cubicEMMain
  have hsplit : ∀ A B C E A' B' C' E' : ℂ,
      (A + B + C + E) - (A' + B' + C' + E') = (A - A') + (B - B') + (C - C') + (E - E') := by
    intro A B C E A' B' C' E'
    ring
  rw [hsplit, h0, sub_self, add_zero]
  refine le_trans (norm_add_le _ _) ?_
  refine le_trans (add_le_add (le_trans (norm_add_le _ _) (add_le_add hI hKe)) hBern) ?_
  linarith

end ThreeTen
end DirichletDivisor
