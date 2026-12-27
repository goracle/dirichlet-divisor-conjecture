module

public import DirichletDivisor.FrequencyLocalized.MordellCoeffQuadrature
public import DirichletDivisor.FrequencyLocalized.MordellHalfEPoly
public import DirichletDivisor.FrequencyLocalized.MordellCentralExplicit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Size of the central Mordell coefficients

For real `|u| ≤ 1/4` the integrand is at most `3` in modulus (independently of `σ`), so the
central Taylor coefficient of the Riemann-sum approximant is at most `3 · 2Y · (2π|β|Y)^k / k!`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem norm_cosh_mordell_ge_sinh (y : ℝ) :
    |Real.sinh (Real.pi * y * (Real.sqrt 2 / 2))| ≤
      ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by
  set a : ℝ := Real.pi * y * (Real.sqrt 2 / 2) with ha
  have hz : (Real.pi : ℂ) * mordellTheta * (y : ℂ) = (a : ℂ) + (a : ℂ) * Complex.I := by
    rw [mordellTheta_eq, ha]
    push_cast
    ring
  have hc : Complex.cosh ((a : ℂ) + (a : ℂ) * Complex.I) =
      ((Real.cosh a * Real.cos a : ℝ) : ℂ) + ((Real.sinh a * Real.sin a : ℝ) : ℂ) * Complex.I := by
    rw [Complex.cosh_add, Complex.cosh_mul_I, Complex.sinh_mul_I, ← Complex.ofReal_cosh,
      ← Complex.ofReal_sinh, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
    push_cast
    ring
  rw [hz, hc, Complex.norm_add_mul_I]
  rw [← Real.sqrt_sq_eq_abs]
  apply Real.sqrt_le_sqrt
  have hcosh : Real.cosh a ^ 2 = Real.sinh a ^ 2 + 1 := Real.cosh_sq a
  have hcos : Real.cos a ^ 2 = 1 - Real.sin a ^ 2 := Real.cos_sq' a
  have : (Real.cosh a * Real.cos a) ^ 2 + (Real.sinh a * Real.sin a) ^ 2 =
      Real.sinh a ^ 2 + Real.cos a ^ 2 := by
    calc (Real.cosh a * Real.cos a) ^ 2 + (Real.sinh a * Real.sin a) ^ 2
        = Real.cosh a ^ 2 * Real.cos a ^ 2 + Real.sinh a ^ 2 * Real.sin a ^ 2 := by ring
      _ = (Real.sinh a ^ 2 + 1) * (1 - Real.sin a ^ 2) + Real.sinh a ^ 2 * Real.sin a ^ 2 := by
          rw [hcosh, hcos]
      _ = Real.sinh a ^ 2 + (1 - Real.sin a ^ 2) := by ring
      _ = _ := by rw [hcos]
  rw [this]
  nlinarith [sq_nonneg (Real.cos a)]

theorem exp_abs_le_three_cosh (y : ℝ) :
    Real.exp |Real.pi * y * (Real.sqrt 2 / 2)| ≤
      3 * ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by
  set a : ℝ := Real.pi * y * (Real.sqrt 2 / 2) with ha
  have h1 := norm_cosh_mordell_ge_sinh y
  have h2 := one_le_norm_cosh_mordell y
  rw [← ha] at h1
  have hcos : Real.cosh a ≤ 1 + |Real.sinh a| := by
    have hsq : Real.cosh a ^ 2 = Real.sinh a ^ 2 + 1 := Real.cosh_sq a
    have hc0 : 0 < Real.cosh a := Real.cosh_pos a
    nlinarith [abs_nonneg (Real.sinh a), sq_abs (Real.sinh a)]
  have hexp : Real.exp |a| = Real.cosh a + |Real.sinh a| := by
    rcases abs_cases a with ⟨h, _⟩ | ⟨h, _⟩
    · rw [h, Real.cosh_eq, Real.sinh_eq]
      have : 0 ≤ (Real.exp a - Real.exp (-a)) / 2 := by
        have := Real.exp_le_exp.2 (show -a ≤ a by linarith); linarith
      rw [abs_of_nonneg this]; ring
    · rw [h, Real.cosh_eq, Real.sinh_eq]
      have : (Real.exp a - Real.exp (-a)) / 2 ≤ 0 := by
        have := Real.exp_le_exp.2 (show a ≤ -a by linarith); linarith
      rw [abs_of_nonpos this, Real.exp_neg]; ring
  rw [hexp]
  linarith

theorem norm_integrand_le_three (σ u y : ℝ) (hσ : 0 ≤ σ) (hu : |u| ≤ 1 / 4) :
    ‖mordellIntegrandC σ (u : ℂ) y‖ ≤ 3 := by
  unfold mordellIntegrandC
  rw [norm_div, norm_mordellNumC_eq]
  set a : ℝ := Real.pi * y * (Real.sqrt 2 / 2) with ha
  have h3 := exp_abs_le_three_cosh y
  rw [← ha] at h3
  have hre : ((u : ℂ) * mordellTheta).re = u * (Real.sqrt 2 / 2) := by
    rw [Complex.re_ofReal_mul, re_mordellTheta]
  rw [hre]
  have hcpos : 0 < ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ :=
    lt_of_lt_of_le one_pos (one_le_norm_cosh_mordell y)
  rw [div_le_iff₀ hcpos]
  set c := ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖
  have hexp : Real.exp (-(Real.pi * σ * y ^ 2) - 2 * Real.pi * y * (u * (Real.sqrt 2 / 2))) ≤
      Real.exp (|a| / 2) := by
    apply Real.exp_le_exp.2
    have h1 : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
    have h2 : -(2 * Real.pi * y * (u * (Real.sqrt 2 / 2))) ≤ |a| / 2 := by
      have hs : 0 ≤ Real.sqrt 2 / 2 := by positivity
      have e : |a| = Real.pi * |y| * (Real.sqrt 2 / 2) := by
        rw [ha, abs_mul, abs_mul, abs_of_pos Real.pi_pos, abs_of_nonneg hs]
      rw [e]
      have : |2 * Real.pi * y * (u * (Real.sqrt 2 / 2))| ≤ Real.pi * |y| * (Real.sqrt 2 / 2) / 2 := by
        rw [abs_mul, abs_mul, abs_mul, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2),
          abs_of_pos Real.pi_pos, abs_of_nonneg hs]
        have := mul_le_mul_of_nonneg_left hu (by positivity : 0 ≤ 2 * Real.pi * |y| * (Real.sqrt 2 / 2))
        nlinarith
      linarith [neg_abs_le (2 * Real.pi * y * (u * (Real.sqrt 2 / 2)))]
    linarith
  have hhalf : Real.exp (|a| / 2) * 1 ≤ Real.exp |a| := by
    rw [mul_one]; exact Real.exp_le_exp.2 (by linarith [abs_nonneg a])
  have key : Real.exp (|a| / 2) ≤ 3 * c := by
    have := Real.exp_le_exp.2 (show |a| / 2 ≤ |a| by linarith [abs_nonneg a])
    linarith
  have hinv : Real.exp (-(Real.pi * σ * y ^ 2) - 2 * Real.pi * y * (u * (Real.sqrt 2 / 2))) ≤ 3 * c :=
    hexp.trans key
  linarith

/-- **Central coefficient bound**: `‖c_k‖ ≤ 6 Y (2π|β|Y)^k / k!` for `|u0| ≤ 1/4`, `0 ≤ Y`, `0 < Nr`. -/
theorem norm_mordellCentralCoeff_le (σ Y : ℝ) (Nr : ℕ) (u0 β : ℝ) (k : ℕ) (hσ : 0 ≤ σ)
    (hY : 0 ≤ Y) (hNr : 0 < Nr) (hu : |u0| ≤ 1 / 4) :
    ‖mordellCentralCoeff σ Y Nr u0 β k‖ ≤ 6 * Y * (2 * Real.pi * |β| * Y) ^ k / (k.factorial : ℝ) := by
  unfold mordellCentralCoeff
  rw [iteratedDeriv_riemannSum]
  simp only
  set h : ℝ := (Y - -Y) / Nr with hh
  have hNr' : (0 : ℝ) < Nr := by exact_mod_cast hNr
  have hh0 : 0 ≤ h := by rw [hh]; exact div_nonneg (by linarith) hNr'.le
  have hterm : ∀ i ∈ range Nr,
      ‖(-(2 * (Real.pi : ℂ) * mordellTheta * ((-Y + i * h : ℝ) : ℂ))) ^ k *
        mordellIntegrandC σ (u0 : ℂ) (-Y + i * h)‖ ≤ 3 * (2 * Real.pi * Y) ^ k := by
    intro i hi
    have hi' : (i : ℝ) ≤ Nr := by exact_mod_cast (Finset.mem_range.1 hi).le
    have hy : |-Y + i * h| ≤ Y := by
      rw [abs_le]
      have : (i : ℝ) * h ≤ Nr * h := mul_le_mul_of_nonneg_right hi' hh0
      have e : (Nr : ℝ) * h = Y - -Y := by rw [hh]; field_simp
      constructor <;> nlinarith [mul_nonneg (Nat.cast_nonneg i) hh0]
    rw [norm_mul, norm_pow]
    have hk : ‖-(2 * (Real.pi : ℂ) * mordellTheta * ((-Y + i * h : ℝ) : ℂ))‖ ≤ 2 * Real.pi * Y := by
      rw [norm_neg, norm_mul, norm_mul, norm_mordellTheta_one, Complex.norm_real, Real.norm_eq_abs]
      have e : ‖(2 * (Real.pi : ℂ))‖ = 2 * Real.pi := by
        rw [show (2 : ℂ) * (Real.pi : ℂ) = ((2 * Real.pi : ℝ) : ℂ) by push_cast; ring,
          Complex.norm_real, Real.norm_of_nonneg (by positivity)]
      rw [e]
      nlinarith [Real.pi_pos]
    have hI := norm_integrand_le_three σ u0 (-Y + i * h) hσ hu
    calc ‖-(2 * (Real.pi : ℂ) * mordellTheta * ((-Y + i * h : ℝ) : ℂ))‖ ^ k *
          ‖mordellIntegrandC σ (u0 : ℂ) (-Y + i * h)‖
        ≤ (2 * Real.pi * Y) ^ k * 3 :=
          mul_le_mul (pow_le_pow_left₀ (norm_nonneg _) hk k) hI (norm_nonneg _) (pow_nonneg (by positivity) k)
      _ = _ := by ring
  have hsum : ‖∑ i ∈ range Nr, (-(2 * (Real.pi : ℂ) * mordellTheta * ((-Y + i * h : ℝ) : ℂ))) ^ k *
        mordellIntegrandC σ (u0 : ℂ) (-Y + i * h)‖ ≤ Nr * (3 * (2 * Real.pi * Y) ^ k) := by
    refine (norm_sum_le _ _).trans ?_
    calc _ ≤ ∑ _i ∈ range Nr, 3 * (2 * Real.pi * Y) ^ k := Finset.sum_le_sum hterm
      _ = _ := by simp
  have hfac : (Nr : ℝ) * h = 2 * Y := by rw [hh]; field_simp; ring
  simp only [norm_mul, norm_inv, Complex.norm_natCast, norm_pow, Complex.norm_real,
    Real.norm_eq_abs, abs_of_nonneg hh0]
  set F : ℝ := (k.factorial : ℝ) with hF
  have hF0 : 0 < F := by rw [hF]; exact_mod_cast Nat.factorial_pos k
  calc F⁻¹ * (|β| ^ k * (h * ‖∑ i ∈ range Nr, (-(2 * (Real.pi : ℂ) * mordellTheta *
          ((-Y + i * h : ℝ) : ℂ))) ^ k * mordellIntegrandC σ (u0 : ℂ) (-Y + i * h)‖))
      ≤ F⁻¹ * (|β| ^ k * (h * (Nr * (3 * (2 * Real.pi * Y) ^ k)))) := by
        gcongr
    _ = 6 * Y * (2 * Real.pi * |β| * Y) ^ k / F := by
        have : h * (Nr * (3 * (2 * Real.pi * Y) ^ k)) = 3 * (2 * Y) * (2 * Real.pi * Y) ^ k := by
          rw [show h * (Nr * (3 * (2 * Real.pi * Y) ^ k)) = (Nr * h) * (3 * (2 * Real.pi * Y) ^ k) by ring, hfac]
          ring
        rw [this, mul_pow, mul_pow, mul_pow]
        field_simp
        ring

end ThreeTen
end DirichletDivisor
