module

public import DirichletDivisor.FrequencyLocalized.AiryCubicPerturb

@[expose] public section

set_option linter.style.whitespace false

/-!
# Generic Taylor expansion of a small phase on a window

For a window `[a, b]` on which a real phase piece `g` satisfies `2π|g| ≤ 1`, the factor
`e(g)` can be expanded in powers of `2πi g`:

`∫ f e(g + h) = ∑_{m<n} (2πi)^m/m! ∫ f g^m e(h) + R`, `‖R‖ ≤ F (n+1)/(n! n) (b - a)`.

Used with `g(t) = c t³ + η4 t²` on unit-length pieces (Hiary §4.2/§5.5: after recentering at the
piece, the remaining phase `η3 t + η0` is linear and the moments `∫ t^k e(η3 t)` are elementary).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem window_taylor_pointwise (f : ℝ → ℂ) (g h : ℝ → ℝ) (n : ℕ) (y : ℝ) :
    f y * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((g y : ℂ) + (h y : ℂ))) -
        ∑ m ∈ Finset.range n, ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) *
          (f y * ((g y : ℂ)) ^ m *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (h y : ℂ))) =
      f y * (Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (g y : ℂ)) -
        ∑ m ∈ Finset.range n,
          (2 * (Real.pi : ℂ) * Complex.I * (g y : ℂ)) ^ m / (m.factorial : ℂ)) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (h y : ℂ)) := by
  have h1 : Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((g y : ℂ) + (h y : ℂ))) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (g y : ℂ)) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (h y : ℂ)) := by
    rw [← Complex.exp_add]
    congr 1
    ring
  have h2 : ∀ m : ℕ, ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) *
      (f y * ((g y : ℂ)) ^ m * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (h y : ℂ))) =
      f y * ((2 * (Real.pi : ℂ) * Complex.I * (g y : ℂ)) ^ m / (m.factorial : ℂ)) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (h y : ℂ)) := by
    intro m
    rw [mul_pow]
    ring
  rw [h1, Finset.sum_congr rfl (fun m _ => h2 m), mul_sub, sub_mul, Finset.mul_sum,
    Finset.sum_mul]
  ring

theorem window_taylor (f : ℝ → ℂ) (g h : ℝ → ℝ) (hf : Continuous f) (hg : Continuous g)
    (hh : Continuous h) (a b F : ℝ) (n : ℕ) (hn : 0 < n) (hab : a ≤ b)
    (hF : ∀ y ∈ Set.Icc a b, ‖f y‖ ≤ F) (hz : ∀ y ∈ Set.Icc a b, 2 * Real.pi * |g y| ≤ 1) :
    ‖(∫ y in a..b, f y * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((g y : ℂ) + (h y : ℂ)))) -
        ∑ m ∈ Finset.range n, ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) *
          ∫ y in a..b, f y * ((g y : ℂ)) ^ m *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (h y : ℂ))‖ ≤
      (F * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) * |b - a| := by
  have hcexp : Continuous fun y : ℝ =>
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (h y : ℂ)) :=
    Complex.continuous_exp.comp (continuous_const.mul (Complex.continuous_ofReal.comp hh))
  have hcg : Continuous fun y : ℝ => (g y : ℂ) := Complex.continuous_ofReal.comp hg
  have hterm : ∀ m : ℕ, Continuous fun y : ℝ =>
      f y * ((g y : ℂ)) ^ m * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (h y : ℂ)) :=
    fun m => (hf.mul (hcg.pow m)).mul hcexp
  have hmain : Continuous fun y : ℝ =>
      f y * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((g y : ℂ) + (h y : ℂ))) :=
    hf.mul (Complex.continuous_exp.comp (continuous_const.mul
      (hcg.add (Complex.continuous_ofReal.comp hh))))
  have hsum : ∑ m ∈ Finset.range n, ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) *
      ∫ y in a..b, f y * ((g y : ℂ)) ^ m *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (h y : ℂ)) =
      ∫ y in a..b, ∑ m ∈ Finset.range n,
        ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) *
          (f y * ((g y : ℂ)) ^ m * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (h y : ℂ))) := by
    first
      | rw [intervalIntegral.integral_finsetSum
          (fun m _ => ((hterm m).intervalIntegrable a b).const_mul
            ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)))]
      | rw [intervalIntegral.integral_finset_sum
          (fun m _ => ((hterm m).intervalIntegrable a b).const_mul
            ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)))]
    refine Finset.sum_congr rfl (fun m _ => ?_)
    rw [intervalIntegral.integral_const_mul]
  have hI2 : IntervalIntegrable (fun y => ∑ m ∈ Finset.range n,
      ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) *
        (f y * ((g y : ℂ)) ^ m * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (h y : ℂ))))
      MeasureTheory.volume a b :=
    (continuous_finsetSum _ (fun m _ => continuous_const.mul (hterm m))).intervalIntegrable a b
  rw [hsum, ← intervalIntegral.integral_sub (hmain.intervalIntegrable a b) hI2]
  have hF0 : 0 ≤ F := by
    have := hF a ⟨le_refl a, hab⟩
    exact (norm_nonneg _).trans this
  refine intervalIntegral.norm_integral_le_of_norm_le_const ?_
  intro y hy
  rw [Set.uIoc_of_le hab] at hy
  have hyI : y ∈ Set.Icc a b := ⟨hy.1.le, hy.2⟩
  rw [window_taylor_pointwise f g h n y]
  have hzn : ‖2 * (Real.pi : ℂ) * Complex.I * (g y : ℂ)‖ = 2 * Real.pi * |g y| := by
    have : 2 * (Real.pi : ℂ) * Complex.I * (g y : ℂ) = ((2 * Real.pi * g y : ℝ) : ℂ) * Complex.I := by
      push_cast; ring
    rw [this, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs, abs_mul,
      abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * Real.pi)]
  have hz1 : ‖2 * (Real.pi : ℂ) * Complex.I * (g y : ℂ)‖ ≤ 1 := by
    rw [hzn]; exact hz y hyI
  have hexp := Complex.exp_bound hz1 hn
  have hpow : ‖2 * (Real.pi : ℂ) * Complex.I * (g y : ℂ)‖ ^ n ≤ 1 :=
    pow_le_one₀ (norm_nonneg _) hz1
  have hEn : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (h y : ℂ))‖ = 1 := by
    have : 2 * (Real.pi : ℂ) * Complex.I * (h y : ℂ) =
        ((2 * Real.pi * h y : ℝ) : ℂ) * Complex.I := by push_cast; ring
    rw [this, Complex.norm_exp_ofReal_mul_I]
  have hC0 : 0 ≤ ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) := by positivity
  rw [norm_mul, norm_mul, hEn, mul_one]
  calc ‖f y‖ * ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (g y : ℂ)) -
        ∑ m ∈ Finset.range n, (2 * (Real.pi : ℂ) * Complex.I * (g y : ℂ)) ^ m /
          (m.factorial : ℂ)‖
      ≤ F * (1 * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) :=
        mul_le_mul (hF y hyI) (hexp.trans (mul_le_mul_of_nonneg_right hpow hC0))
          (norm_nonneg _) hF0
    _ = F * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) := by rw [one_mul]

end ThreeTen
end DirichletDivisor
