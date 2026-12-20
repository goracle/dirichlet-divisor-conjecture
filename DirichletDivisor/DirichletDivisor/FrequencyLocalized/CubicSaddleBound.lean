module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleRay

@[expose] public section

set_option linter.style.whitespace false

/-!
# A priori bound for the perturbed Gaussian integral (Hiary Lemma 5.5; WP C7)

For `β > 0`, `|c| R ≤ β/3`, `K = R√2/2`:

  `‖∫_0^K y^i e(c y³ - β y²) dy‖ ≤ ∫_0^R r^i e^{-πβ r²} dr + (2K)^i / (2πβK)`.

The first term is the ray contribution (`saddle_ray_integral_le`), the second the closing
vertical segment (`saddle_vertical_le`).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Modulus of the integrand at `a + i s`. -/
theorem saddle_norm_pt (i : ℕ) (c β a s : ℝ) :
    ‖saddleIntegrand i c β (⟨a, s⟩ : ℂ)‖ =
      ‖(⟨a, s⟩ : ℂ)‖ ^ i *
        Real.exp (-(2 * Real.pi * c * (3 * a ^ 2 * s - s ^ 3)) + 4 * Real.pi * β * a * s) := by
  unfold saddleIntegrand
  rw [norm_mul, norm_pow, Complex.norm_exp]
  have hre : (2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * (⟨a, s⟩ : ℂ) ^ 3 - (β : ℂ) * (⟨a, s⟩ : ℂ) ^ 2)).re =
      -(2 * Real.pi * c * (3 * a ^ 2 * s - s ^ 3)) + 4 * Real.pi * β * a * s := by
    simp [Complex.mul_re, Complex.mul_im, pow_succ]
    ring
  rw [hre]

/-- Pointwise bound on the closing vertical segment. -/
theorem saddle_vertical_pt (i : ℕ) (c β K t : ℝ) (hK : 0 < K) (hβ : 0 < β)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1) (hcK : |c| * K ≤ β / 3) :
    ‖saddleIntegrand i c β (⟨K, K * (t - 1)⟩ : ℂ)‖ ≤
      (2 * K) ^ i * Real.exp (-(2 * Real.pi * β * K ^ 2) * (1 - t)) := by
  rw [saddle_norm_pt]
  have hσ : 0 ≤ K * (1 - t) := mul_nonneg hK.le (by linarith)
  have hσK : K * (1 - t) ≤ K := by nlinarith
  have hsq : ‖(⟨K, K * (t - 1)⟩ : ℂ)‖ ^ 2 = K ^ 2 + (K * (t - 1)) ^ 2 := by
    rw [Complex.sq_norm, Complex.normSq_mk]
    ring
  have hn : ‖(⟨K, K * (t - 1)⟩ : ℂ)‖ ≤ 2 * K := by
    have h0 := norm_nonneg (⟨K, K * (t - 1)⟩ : ℂ)
    by_contra hcon
    push Not at hcon
    nlinarith [sq_nonneg (K * (t - 1)), mul_pos hK hK]
  have key : c * (3 * K ^ 2 - (K * (1 - t)) ^ 2) ≤ β * K := by
    have h0 : 0 ≤ 3 * K ^ 2 - (K * (1 - t)) ^ 2 := by nlinarith
    have h1 : c * (3 * K ^ 2 - (K * (1 - t)) ^ 2) ≤ |c| * (3 * K ^ 2 - (K * (1 - t)) ^ 2) :=
      mul_le_mul_of_nonneg_right (le_abs_self c) h0
    have h2 : |c| * (3 * K ^ 2 - (K * (1 - t)) ^ 2) ≤ |c| * (3 * K ^ 2) :=
      mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg (K * (1 - t))]) (abs_nonneg c)
    have h3 := mul_le_mul_of_nonneg_left hcK (by linarith : 0 ≤ 3 * K)
    nlinarith [h1, h2, h3]
  have hm := mul_le_mul_of_nonneg_left key
    (mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * Real.pi) hσ)
  have hexp : -(2 * Real.pi * c * (3 * K ^ 2 * (K * (t - 1)) - (K * (t - 1)) ^ 3)) +
      4 * Real.pi * β * K * (K * (t - 1)) ≤ -(2 * Real.pi * β * K ^ 2) * (1 - t) := by
    have e : -(2 * Real.pi * c * (3 * K ^ 2 * (K * (t - 1)) - (K * (t - 1)) ^ 3)) +
        4 * Real.pi * β * K * (K * (t - 1)) =
        2 * Real.pi * (K * (1 - t)) * (c * (3 * K ^ 2 - (K * (1 - t)) ^ 2)) -
          4 * Real.pi * β * K ^ 2 * (1 - t) := by ring
    have e2 : 2 * Real.pi * (K * (1 - t)) * (β * K) = 2 * Real.pi * β * K ^ 2 * (1 - t) := by
      ring
    rw [e]
    nlinarith [hm, e2]
  exact mul_le_mul (pow_le_pow_left₀ (norm_nonneg _) hn i) (Real.exp_le_exp.mpr hexp)
    (Real.exp_pos _).le (by positivity)

/-- **Closing segment bound for the perturbed Gaussian.** -/
theorem saddle_vertical_le (i : ℕ) (c β R : ℝ) (hβ : 0 < β) (hR : 0 < R)
    (hcK : |c| * (R * (Real.sqrt 2 / 2)) ≤ β / 3) :
    ‖∫ t in (0 : ℝ)..1,
        saddleIntegrand i c β (((R : ℂ) * uRot) + (t : ℂ) *
          (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot))) *
          (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot))‖ ≤
      (2 * (R * (Real.sqrt 2 / 2))) ^ i / (2 * Real.pi * β * (R * (Real.sqrt 2 / 2))) := by
  set K : ℝ := R * (Real.sqrt 2 / 2) with hK
  have hs0 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hKpos : 0 < K := by positivity
  have hpt : ∀ t : ℝ, ((R : ℂ) * uRot) + (t : ℂ) * (((K : ℝ) : ℂ) - ((R : ℂ) * uRot)) =
      (⟨K, K * (t - 1)⟩ : ℂ) := by
    intro t
    apply Complex.ext <;> simp [uRot, hK] <;> ring
  have hdiff : ((K : ℝ) : ℂ) - ((R : ℂ) * uRot) = ((K : ℝ) : ℂ) * Complex.I := by
    apply Complex.ext <;> simp [uRot, hK] <;> ring
  set c' : ℝ := 2 * Real.pi * β * K ^ 2 with hc'
  have hc'pos : 0 < c' := by positivity
  have hbd : ∀ t ∈ Set.Ioc (0 : ℝ) 1,
      ‖saddleIntegrand i c β (((R : ℂ) * uRot) + (t : ℂ) *
          (((K : ℝ) : ℂ) - ((R : ℂ) * uRot))) * (((K : ℝ) : ℂ) - ((R : ℂ) * uRot))‖ ≤
        (2 * K) ^ i * K * Real.exp (-c' * (1 - t)) := by
    intro t ht
    rw [hpt t, hdiff, norm_mul, norm_mul, Complex.norm_real, Complex.norm_I, mul_one,
      Real.norm_eq_abs, abs_of_pos hKpos]
    have := saddle_vertical_pt i c β K t hKpos hβ ht.1.le ht.2 hcK
    calc ‖saddleIntegrand i c β (⟨K, K * (t - 1)⟩ : ℂ)‖ * K
        ≤ ((2 * K) ^ i * Real.exp (-(2 * Real.pi * β * K ^ 2) * (1 - t))) * K :=
          mul_le_mul_of_nonneg_right this hKpos.le
      _ = (2 * K) ^ i * K * Real.exp (-c' * (1 - t)) := by rw [hc']; ring
  have hcontg : Continuous fun t : ℝ => (2 * K) ^ i * K * Real.exp (-c' * (1 - t)) := by
    fun_prop
  refine (intervalIntegral.norm_integral_le_of_norm_le (by norm_num : (0 : ℝ) ≤ 1)
    (MeasureTheory.ae_of_all _ hbd) (hcontg.intervalIntegrable _ _)).trans ?_
  rw [intervalIntegral.integral_const_mul]
  have h := integral_exp_one_sub_le c' hc'pos
  calc (2 * K) ^ i * K * ∫ t in (0 : ℝ)..1, Real.exp (-c' * (1 - t))
      ≤ (2 * K) ^ i * K * (1 / c') :=
        mul_le_mul_of_nonneg_left h (by positivity)
    _ = (2 * K) ^ i / (2 * Real.pi * β * K) := by
        rw [hc']; field_simp

/-- **Ray part.** -/
theorem saddle_ray_integral_le (i : ℕ) (c β R : ℝ) (hβ : 0 < β) (hR : 0 < R)
    (hcR : |c| * R ≤ β / 3) :
    ‖uRot * ∫ r in (0 : ℝ)..R, saddleIntegrand i c β ((r : ℂ) * uRot)‖ ≤
      ∫ r in (0 : ℝ)..R, r ^ i * Real.exp (-(Real.pi * β * r ^ 2)) := by
  rw [norm_mul, uRot_norm, one_mul]
  have hcont : Continuous fun r : ℝ => r ^ i * Real.exp (-(Real.pi * β * r ^ 2)) := by
    fun_prop
  refine intervalIntegral.norm_integral_le_of_norm_le hR.le (MeasureTheory.ae_of_all _ ?_)
    (hcont.intervalIntegrable _ _)
  intro r hr
  have hr0 : 0 ≤ r := hr.1.le
  have hcr : c * r ≤ β / 2 := by
    have h1 : c * r ≤ |c| * r := mul_le_mul_of_nonneg_right (le_abs_self c) hr0
    have h2 : |c| * r ≤ |c| * R := mul_le_mul_of_nonneg_left hr.2 (abs_nonneg c)
    linarith
  exact saddle_ray_norm_le i c β r hr0 hβ.le hcr

/-- **A priori bound.**  Ray contribution plus closing segment. -/
theorem saddle_rotation_bound (i : ℕ) (c β R : ℝ) (hβ : 0 < β) (hR : 0 < R)
    (hcR : |c| * R ≤ β / 3) :
    ‖∫ y in (0 : ℝ)..(R * (Real.sqrt 2 / 2)), saddleIntegrand i c β (y : ℂ)‖ ≤
      (∫ r in (0 : ℝ)..R, r ^ i * Real.exp (-(Real.pi * β * r ^ 2))) +
        (2 * (R * (Real.sqrt 2 / 2))) ^ i /
          (2 * Real.pi * β * (R * (Real.sqrt 2 / 2))) := by
  have hs1 : Real.sqrt 2 / 2 ≤ 1 := by
    have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    nlinarith [Real.sqrt_nonneg 2]
  have hcK : |c| * (R * (Real.sqrt 2 / 2)) ≤ β / 3 := by
    have : R * (Real.sqrt 2 / 2) ≤ R := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left this (abs_nonneg c)]
  rw [saddle_ray_decomposition i c β (R * (Real.sqrt 2 / 2)) R hR.ne']
  refine (norm_add_le _ _).trans (add_le_add (saddle_ray_integral_le i c β R hβ hR hcR) ?_)
  exact saddle_vertical_le i c β R hβ hR hcK

end ThreeTen
end DirichletDivisor
