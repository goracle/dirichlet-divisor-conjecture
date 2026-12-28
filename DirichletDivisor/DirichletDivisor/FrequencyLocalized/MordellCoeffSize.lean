module

public import DirichletDivisor.FrequencyLocalized.MordellCoeffQuadrature
public import DirichletDivisor.FrequencyLocalized.MordellHalfEPoly
public import DirichletDivisor.FrequencyLocalized.MordellCentralExplicit
public import DirichletDivisor.FrequencyLocalized.MordellEdgeExplicit
public import DirichletDivisor.FrequencyLocalized.MordellPeeledQuad
public import DirichletDivisor.FrequencyLocalized.MordellPeeledEval
public import DirichletDivisor.FrequencyLocalized.MordellAllFixed
public import DirichletDivisor.FrequencyLocalized.MordellEdgeCoefSum
public import DirichletDivisor.FrequencyLocalized.QuadKLevelAuto
public import DirichletDivisor.FrequencyLocalized.QuadKLevelChain
public import DirichletDivisor.FrequencyLocalized.QuadErrCont
public import DirichletDivisor.FrequencyLocalized.QuadFloorBSize
public import DirichletDivisor.FrequencyLocalized.KTermDispatch
public import DirichletDivisor.FrequencyLocalized.QuadPrefixBound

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

theorem norm_integrand_le_one (σ u y : ℝ) (hσ : 0 < σ) (h : 0 ≤ y * u) :
    ‖mordellIntegrandC σ (u : ℂ) y‖ ≤ 1 := by
  unfold mordellIntegrandC
  rw [norm_div]
  have hn : ‖mordellNumC σ (u : ℂ) y‖ ≤ 1 := by
    apply norm_mordellNumC_le_one σ hσ
    rw [Complex.re_ofReal_mul, re_mordellTheta]
    have : 0 ≤ Real.sqrt 2 / 2 := by positivity
    calc 0 ≤ y * u * (Real.sqrt 2 / 2) := mul_nonneg h this
      _ = _ := by ring
  have hc := one_le_norm_cosh_mordell y
  calc _ ≤ ‖mordellNumC σ (u : ℂ) y‖ := div_le_self (norm_nonneg _) hc
    _ ≤ 1 := hn

theorem norm_peeled_deriv_le (σ Y : ℝ) (N : ℕ) (k : ℕ) (u : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y)
    (hN : 0 < N) (hu0 : u ≤ 0) (hu1 : 0 ≤ u + 1) :
    ‖iteratedDeriv k (mordellPeeledRiemann σ Y N) (u : ℂ)‖ ≤ 2 * Y * (2 * Real.pi * Y) ^ k := by
  rw [iteratedDeriv_peeledRiemann]
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  set h : ℝ := Y / N with hh
  have hh0 : 0 ≤ h := div_nonneg hY hN'.le
  have hNh : (N : ℝ) * h = Y := by rw [hh]; field_simp
  have e1 : (((0 : ℝ) - -Y) / N : ℝ) = h := by rw [hh]; ring
  have e2 : ((Y - (0 : ℝ)) / N : ℝ) = h := by rw [hh]; ring
  rw [e1, e2]
  have hk : ∀ y : ℝ, |y| ≤ Y → ‖-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ ≤ 2 * Real.pi * Y := by
    intro y hy
    rw [norm_neg, norm_mul, norm_mul, norm_mordellTheta_one, Complex.norm_real, Real.norm_eq_abs]
    have e : ‖(2 * (Real.pi : ℂ))‖ = 2 * Real.pi := by
      rw [show (2 : ℂ) * (Real.pi : ℂ) = ((2 * Real.pi : ℝ) : ℂ) by push_cast; ring,
        Complex.norm_real, Real.norm_of_nonneg (by positivity)]
    rw [e]
    nlinarith [Real.pi_pos]
  have hsum1 : ‖∑ i ∈ range N, (-(2 * (Real.pi : ℂ) * mordellTheta * ((-Y + i * h : ℝ) : ℂ))) ^ k *
      mordellIntegrandC σ (u : ℂ) (-Y + i * h)‖ ≤ N * (2 * Real.pi * Y) ^ k := by
    refine (norm_sum_le _ _).trans ?_
    calc _ ≤ ∑ _i ∈ range N, (2 * Real.pi * Y) ^ k := by
          apply Finset.sum_le_sum; intro i hi
          have hi' : (i : ℝ) ≤ N := by exact_mod_cast (Finset.mem_range.1 hi).le
          have hile : (i : ℝ) * h ≤ N * h := mul_le_mul_of_nonneg_right hi' hh0
          have hy : |-Y + i * h| ≤ Y := by
            rw [abs_le]; constructor <;> nlinarith [mul_nonneg (Nat.cast_nonneg i) hh0]
          have hy0 : -Y + i * h ≤ 0 := by nlinarith
          have hI := norm_integrand_le_one σ u (-Y + i * h) hσ (by nlinarith)
          rw [norm_mul, norm_pow]
          calc _ ≤ (2 * Real.pi * Y) ^ k * 1 :=
                mul_le_mul (pow_le_pow_left₀ (norm_nonneg _) (hk _ hy) k) hI (norm_nonneg _)
                  (pow_nonneg (by positivity) k)
            _ = _ := by ring
      _ = _ := by simp
  have hsum2 : ‖∑ i ∈ range N, (-(2 * (Real.pi : ℂ) * mordellTheta * (((0 : ℝ) + i * h : ℝ) : ℂ))) ^ k *
      mordellIntegrandC σ ((u : ℂ) + 1) ((0 : ℝ) + i * h)‖ ≤ N * (2 * Real.pi * Y) ^ k := by
    refine (norm_sum_le _ _).trans ?_
    calc _ ≤ ∑ _i ∈ range N, (2 * Real.pi * Y) ^ k := by
          apply Finset.sum_le_sum; intro i hi
          have hi' : (i : ℝ) ≤ N := by exact_mod_cast (Finset.mem_range.1 hi).le
          have hile : (i : ℝ) * h ≤ N * h := mul_le_mul_of_nonneg_right hi' hh0
          have hy : |(0 : ℝ) + i * h| ≤ Y := by
            rw [abs_le]; constructor <;> nlinarith [mul_nonneg (Nat.cast_nonneg i) hh0]
          have hI := norm_integrand_le_one σ (u + 1) ((0 : ℝ) + i * h) hσ
            (mul_nonneg (by positivity) hu1)
          have hc : (((u + 1 : ℝ)) : ℂ) = (u : ℂ) + 1 := by push_cast; ring
          rw [← hc]
          rw [norm_mul, norm_pow]
          calc _ ≤ (2 * Real.pi * Y) ^ k * 1 :=
                mul_le_mul (pow_le_pow_left₀ (norm_nonneg _) (hk _ hy) k) hI (norm_nonneg _)
                  (pow_nonneg (by positivity) k)
            _ = _ := by ring
      _ = _ := by simp
  have n1 : ‖(h : ℂ) * ∑ i ∈ range N, (-(2 * (Real.pi : ℂ) * mordellTheta * ((-Y + i * h : ℝ) : ℂ))) ^ k *
      mordellIntegrandC σ (u : ℂ) (-Y + i * h)‖ ≤ Y * (2 * Real.pi * Y) ^ k := by
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hh0]
    calc h * _ ≤ h * (N * (2 * Real.pi * Y) ^ k) := mul_le_mul_of_nonneg_left hsum1 hh0
      _ = (N * h) * (2 * Real.pi * Y) ^ k := by ring
      _ = _ := by rw [hNh]
  have n2 : ‖(h : ℂ) * ∑ i ∈ range N, (-(2 * (Real.pi : ℂ) * mordellTheta * (((0 : ℝ) + i * h : ℝ) : ℂ))) ^ k *
      mordellIntegrandC σ ((u : ℂ) + 1) ((0 : ℝ) + i * h)‖ ≤ Y * (2 * Real.pi * Y) ^ k := by
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hh0]
    calc h * _ ≤ h * (N * (2 * Real.pi * Y) ^ k) := mul_le_mul_of_nonneg_left hsum2 hh0
      _ = (N * h) * (2 * Real.pi * Y) ^ k := by ring
      _ = _ := by rw [hNh]
  calc _ ≤ _ + _ := norm_sub_le _ _
    _ ≤ Y * (2 * Real.pi * Y) ^ k + Y * (2 * Real.pi * Y) ^ k := add_le_add n1 n2
    _ = _ := by ring

theorem norm_edgeCoefQ_le (σ u0 β Y : ℝ) (N k : ℕ) (hσ : 0 ≤ σ) (hY : 0 ≤ Y) (hN : 0 < N)
    (hu : 0 ≤ 2 * u0 + 1) :
    ‖edgeCoefQ σ u0 β Y N k‖ ≤ Y * ((2 * Real.pi * |β| * Y) ^ k / (k.factorial : ℝ)) := by
  unfold edgeCoefQ
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  set h : ℝ := (Y - 0) / N with hh
  have hh0 : 0 ≤ h := div_nonneg (by linarith) hN'.le
  have hNh : (N : ℝ) * h = Y := by rw [hh]; field_simp; ring
  have hterm : ∀ i ∈ range N, ‖edgeInt σ u0 β k (0 + i * h)‖ ≤ (2 * Real.pi * |β| * Y) ^ k / (k.factorial : ℝ) := by
    intro i hi
    have hi' : (i : ℝ) ≤ N := by exact_mod_cast (Finset.mem_range.1 hi).le
    have hile : (i : ℝ) * h ≤ N * h := mul_le_mul_of_nonneg_right hi' hh0
    have hy0 : 0 ≤ 0 + (i : ℝ) * h := by nlinarith [mul_nonneg (Nat.cast_nonneg i) hh0]
    have hyY : 0 + (i : ℝ) * h ≤ Y := by nlinarith
    unfold edgeInt
    rw [norm_mul]
    have hG : ‖edgeG σ u0 (0 + i * h)‖ ≤ 1 := by
      refine (norm_edgeG_le σ u0 _ hy0 hu).trans ?_
      apply Real.exp_le_one_iff.mpr
      have : 0 ≤ Real.pi * σ * (0 + (i : ℝ) * h) ^ 2 := by positivity
      nlinarith
    have hW := norm_edgeW_le β Y (0 + i * h) k hy0 hyY
    calc _ ≤ 1 * ((2 * Real.pi * |β| * Y) ^ k / (k.factorial : ℝ)) :=
          mul_le_mul hG hW (norm_nonneg _) zero_le_one
      _ = _ := by ring
  have hsum : ‖∑ i ∈ range N, edgeInt σ u0 β k (0 + i * h)‖ ≤
      N * ((2 * Real.pi * |β| * Y) ^ k / (k.factorial : ℝ)) := by
    refine (norm_sum_le _ _).trans ?_
    calc _ ≤ ∑ _i ∈ range N, (2 * Real.pi * |β| * Y) ^ k / (k.factorial : ℝ) := Finset.sum_le_sum hterm
      _ = _ := by simp
  rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hh0]
  calc h * _ ≤ h * (N * ((2 * Real.pi * |β| * Y) ^ k / (k.factorial : ℝ))) :=
        mul_le_mul_of_nonneg_left hsum hh0
    _ = (N * h) * ((2 * Real.pi * |β| * Y) ^ k / (k.factorial : ℝ)) := by ring
    _ = _ := by rw [hNh]

/-- **Edge coefficient bound.**  For `-3/4 ≤ u0 ≤ -1/4`... in the range `u0 ≤ 0 ≤ u0 + 1`,
`0 ≤ 2 u0 + 1`: `‖c_k‖ ≤ (2 Yp + 2 Y) (2π|β| max(Yp,Y))^k / k!`. -/
theorem norm_mordellEdgeCoeff_le (σ u0 β Yp Y : ℝ) (Np NE k : ℕ) (hσ : 0 < σ) (hYp : 0 ≤ Yp)
    (hY : 0 ≤ Y) (hNp : 0 < Np) (hNE : 0 < NE) (hu0 : u0 ≤ 0) (hu1 : 0 ≤ u0 + 1)
    (hu : 0 ≤ 2 * u0 + 1) :
    ‖mordellEdgeCoeff σ u0 β Yp Y Np NE k‖ ≤
      (2 * Yp + 2 * Y) * ((2 * Real.pi * |β| * max Yp Y) ^ k / (k.factorial : ℝ)) := by
  unfold mordellEdgeCoeff
  have hF : (0 : ℝ) < k.factorial := by exact_mod_cast Nat.factorial_pos k
  have hP := norm_peeled_deriv_le σ Yp Np k u0 hσ hYp hNp hu0 hu1
  have hQ := norm_edgeCoefQ_le σ u0 β Y NE k hσ.le hY hNE hu
  have hM1 : (2 * Real.pi * |β| * Yp) ≤ 2 * Real.pi * |β| * max Yp Y := by gcongr; exact le_max_left _ _
  have hM2 : (2 * Real.pi * |β| * Y) ≤ 2 * Real.pi * |β| * max Yp Y := by gcongr; exact le_max_right _ _
  have p1 : ‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k * iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))‖ ≤
      2 * Yp * ((2 * Real.pi * |β| * max Yp Y) ^ k / (k.factorial : ℝ)) := by
    rw [norm_mul, norm_inv, Complex.norm_natCast, norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs]
    calc (k.factorial : ℝ)⁻¹ * (|β| ^ k * ‖iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ)‖)
        ≤ (k.factorial : ℝ)⁻¹ * (|β| ^ k * (2 * Yp * (2 * Real.pi * Yp) ^ k)) := by gcongr
      _ = 2 * Yp * ((2 * Real.pi * |β| * Yp) ^ k / (k.factorial : ℝ)) := by
          rw [mul_pow, mul_pow]; field_simp; ring
      _ ≤ _ := by gcongr
  have p2 : ‖2 * edgeCoefQ σ u0 β Y NE k‖ ≤ 2 * Y * ((2 * Real.pi * |β| * max Yp Y) ^ k / (k.factorial : ℝ)) := by
    rw [norm_mul]
    have h2 : ‖(2 : ℂ)‖ = 2 := by norm_num
    rw [h2]
    calc 2 * ‖edgeCoefQ σ u0 β Y NE k‖ ≤ 2 * (Y * ((2 * Real.pi * |β| * Y) ^ k / (k.factorial : ℝ))) := by gcongr
      _ ≤ _ := by
          have : (2 * Real.pi * |β| * Y) ^ k / (k.factorial : ℝ) ≤
              (2 * Real.pi * |β| * max Yp Y) ^ k / (k.factorial : ℝ) := by gcongr
          nlinarith
  calc _ ≤ _ + _ := norm_add_le _ _
    _ ≤ 2 * Yp * ((2 * Real.pi * |β| * max Yp Y) ^ k / (k.factorial : ℝ)) +
        2 * Y * ((2 * Real.pi * |β| * max Yp Y) ^ k / (k.factorial : ℝ)) := add_le_add p1 p2
    _ = _ := by ring

theorem centralY_nonneg (δ : ℝ) : 0 ≤ centralY δ := by
  unfold centralY centralLam
  have : 0 ≤ max 0 (Real.log (15 * (112 / Real.pi) / δ)) := le_max_left _ _
  positivity

theorem edgeY_nonneg (σ δ : ℝ) : 0 ≤ edgeY σ δ := by
  unfold edgeY; exact le_trans zero_le_one (le_max_left _ _)

/-- Size parameter of all Mordell coefficients at accuracy `δ`. -/
noncomputable def mordellYmax (σ δ : ℝ) : ℝ := max (max (centralY δ) (edgeYp δ)) (4 * (chebN δ : ℝ))

/-- Amplitude of all Mordell window polynomials (edge part carries the `σ^{-1/2}` of `E_σ`). -/
noncomputable def chebAmp (δ : ℝ) : ℝ :=
  max 1 (15 * 32 * (lam / 2) ^ chebN δ + 3 * (1 / 2 : ℝ) ^ chebBits δ * lam ^ chebN δ)

theorem chebAmp_pos (δ : ℝ) : 0 < chebAmp δ := lt_of_lt_of_le one_pos (le_max_left _ _)

noncomputable def mordellCoeffAmp (σ δ : ℝ) : ℝ :=
  6 * centralY δ + 2 * edgeYp δ + 2 * edgeY σ δ + 15 / Real.sqrt σ + chebAmp δ + polePoleAmp σ δ + dyadAmp σ δ

theorem mordellCoeffAmp_nonneg (σ δ : ℝ) : 0 ≤ mordellCoeffAmp σ δ := by
  have h1 := centralY_nonneg δ
  have h2 : 0 ≤ edgeYp δ := centralY_nonneg _
  have h3 := edgeY_nonneg σ δ
  unfold mordellCoeffAmp
  have : 0 ≤ 15 / Real.sqrt σ := by positivity
  have := chebAmp_pos δ
  have := polePoleAmp_nonneg σ δ
  have := dyadAmp_nonneg σ δ
  linarith

theorem mordellYmax_nonneg (σ δ : ℝ) : 0 ≤ mordellYmax σ δ := by
  unfold mordellYmax; exact le_trans (centralY_nonneg δ) (le_trans (le_max_left _ _) (le_max_left _ _))

/-- Peeled part of an edge coefficient, summed against `w^k`. -/
theorem peeled_sum_le (σ u0 β Yp w : ℝ) (Np n : ℕ) (hσ : 0 < σ) (hYp : 0 ≤ Yp) (hNp : 0 < Np)
    (hw : 0 ≤ w) (hu0 : u0 ≤ 0) (hu1 : 0 ≤ u0 + 1) :
    ∑ k ∈ range n, ‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k * iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))‖ *
      w ^ k ≤ 2 * Yp * Real.exp (2 * Real.pi * |β| * Yp * w) := by
  have hF : ∀ k : ℕ, (0 : ℝ) < k.factorial := fun k => by exact_mod_cast Nat.factorial_pos k
  calc _ ≤ ∑ k ∈ range n, 2 * Yp * ((2 * Real.pi * |β| * Yp * w) ^ k / (k.factorial : ℝ)) := by
        apply Finset.sum_le_sum; intro k _
        have h := norm_peeled_deriv_le σ Yp Np k u0 hσ hYp hNp hu0 hu1
        rw [norm_mul, norm_inv, Complex.norm_natCast, norm_mul, norm_pow, Complex.norm_real,
          Real.norm_eq_abs]
        have hk := hF k
        calc (k.factorial : ℝ)⁻¹ * (|β| ^ k * ‖iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ)‖) * w ^ k
            ≤ (k.factorial : ℝ)⁻¹ * (|β| ^ k * (2 * Yp * (2 * Real.pi * Yp) ^ k)) * w ^ k := by
              gcongr
          _ = _ := by ring
    _ = 2 * Yp * ∑ k ∈ range n, (2 * Real.pi * |β| * Yp * w) ^ k / (k.factorial : ℝ) := by
        rw [Finset.mul_sum]
    _ ≤ _ := mul_le_mul_of_nonneg_left (Real.sum_le_exp_of_nonneg (by positivity) n) (by positivity)

theorem norm_theta_inv_mul (z : ℂ) : ‖mordellTheta⁻¹ * z‖ = ‖z‖ := by
  rw [norm_mul, norm_inv, norm_mordellTheta_one]; simp

theorem sum_edgeSel_le (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w)
    (hu1 : |u0 + 1 / 2| ≤ 1 / 4) (hu0 : 0 ≤ 2 * u0 + 1) (hcell : CellL σ (u0 + 1 / 2) (|β| * w))
    (hs : |β| * w ≤ 1 / 20) (hδ : 0 < δ) :
    ∑ k ∈ range (edgeSelN σ u0 δ), ‖edgeSelCoeff σ u0 β δ k‖ * w ^ k ≤
      mordellCoeffAmp σ δ * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := by
  have habs := abs_le.1 hu1
  have hep : 0 ≤ edgeYp δ := centralY_nonneg _
  have he := edgeY_nonneg σ δ
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hexp : Real.exp (2 * Real.pi * |β| * edgeYp δ * w) ≤
      Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := by
    apply Real.exp_le_exp.2
    have : edgeYp δ ≤ mordellYmax σ δ := le_trans (le_max_right _ _) (le_max_left _ _)
    have h0 : 0 ≤ 2 * Real.pi * |β| * w := by positivity
    nlinarith
  have hE1 : 1 ≤ Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := by
    apply Real.one_le_exp
    have := mordellYmax_nonneg σ δ
    positivity
  have hpeel := fun (Np n : ℕ) (hNp : 0 < Np) => peeled_sum_le σ u0 β (edgeYp δ) w Np n hσ hep hNp hw
    (by linarith [habs.1, habs.2]) (by linarith [habs.1])
  have hA := mordellCoeffAmp_nonneg σ δ
  unfold edgeSelN edgeSelCoeff
  by_cases hσ2 : σ ≤ 1 / 2
  · simp only [if_pos hσ2]
    have hPA := polePoleAmp_nonneg σ δ
    have hDA := dyadAmp_nonneg σ δ
    have hAmpC : polePoleAmp σ δ ≤ mordellCoeffAmp σ δ ∧ dyadAmp σ δ ≤ mordellCoeffAmp σ δ := by
      unfold mordellCoeffAmp
      have h1 := centralY_nonneg δ
      have h2 : 0 ≤ edgeYp δ := centralY_nonneg _
      have h3 := edgeY_nonneg σ δ
      have h4 : 0 ≤ 15 / Real.sqrt σ := by positivity
      have h5 := chebAmp_pos δ
      constructor <;> linarith
    have hle : ∀ B : ℝ, B ≤ mordellCoeffAmp σ δ → B ≤ mordellCoeffAmp σ δ *
        Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := fun B hB =>
      hB.trans (le_mul_of_one_le_right hA hE1)
    by_cases hp : u0 + 1 / 2 ≤ edgeA σ
    · simp only [if_pos hp]
      exact hle _ ((poleSel_size_amp σ u0 β w δ hσ hσ2 hδ hw (by linarith [habs.1]) (by
        rcases hcell with ⟨_, h2⟩ | ⟨h1, _⟩
        · exact h2
        · exact absurd hp (not_le.2 h1))).trans hAmpC.1)
    · simp only [if_neg hp]
      have hc : edgeA σ < u0 + 1 / 2 := not_le.1 hp
      have hcc : |β| * w ≤ (u0 + 1 / 2) / 4 := by
        rcases hcell with ⟨h1, _⟩ | ⟨_, h2⟩
        · exact absurd h1 hp
        · exact h2
      exact hle _ ((dyadSel_size_star σ u0 β w δ hσ hσ2 hδ hw hc (by linarith [habs.2]) hs hcc).trans hAmpC.2)
  simp only [if_neg hσ2]
  by_cases hp : u0 + 1 / 2 ≤ edgeA σ
  · simp only [if_pos hp]
    unfold mordellEdgeCoeffD
    have h1 : ∑ k ∈ range (2 * poleM σ δ), ‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ)) +
        mordellTheta⁻¹ * edgeEwinCoef σ 0 (u0 + 1 / 2 - 0) β (2 * poleM σ δ) k‖ * w ^ k ≤
        ∑ k ∈ range (2 * poleM σ δ), (‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
          iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ))‖ * w ^ k +
          ‖edgeEwinCoef σ 0 (u0 + 1 / 2 - 0) β (2 * poleM σ δ) k‖ * w ^ k) := by
      apply Finset.sum_le_sum; intro k _
      have := norm_add_le ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
          iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ)))
        (mordellTheta⁻¹ * edgeEwinCoef σ 0 (u0 + 1 / 2 - 0) β (2 * poleM σ δ) k)
      rw [norm_theta_inv_mul] at this
      nlinarith [pow_nonneg hw k]
    refine h1.trans ?_
    rw [Finset.sum_add_distrib]
    have hNp : 0 < edgeNp σ δ := by unfold edgeNp; omega
    have h2 := hpeel (edgeNp σ δ) (2 * poleM σ δ) hNp
    have h3 := (ewin_sum_le σ 0 (u0 + 1 / 2 - 0) β w (2 * poleM σ δ) hw).trans
      (E_sum_pole σ (|u0 + 1 / 2 - 0| + |β| * w) (2 * poleM σ δ) hσ (by positivity) (by
        rw [sub_zero, abs_of_nonneg (by linarith [habs.1])]
        rcases hcell with ⟨_, h⟩ | ⟨h, _⟩
        · unfold edgeA at h; linarith
        · exact absurd hp (not_le.2 h)))
    have h4 : 3 / Real.sqrt σ ≤ 15 / Real.sqrt σ := by
      apply div_le_div_of_nonneg_right (by norm_num) hsq.le
    have hY := mordellCoeffAmp_nonneg σ δ
    unfold mordellCoeffAmp at hY ⊢
    have : 2 * edgeYp δ * Real.exp (2 * Real.pi * |β| * edgeYp δ * w) ≤
        2 * edgeYp δ * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) :=
      mul_le_mul_of_nonneg_left hexp (by positivity)
    have h5 : 15 / Real.sqrt σ * 1 ≤ 15 / Real.sqrt σ * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) :=
      mul_le_mul_of_nonneg_left hE1 (by positivity)
    have h6 := centralY_nonneg δ
    have h8 := chebAmp_pos δ
    have h7 : 0 ≤ (6 * centralY δ + 2 * edgeY σ δ + chebAmp δ) * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := by
      positivity
    have hPD : 0 ≤ (polePoleAmp σ δ + dyadAmp σ δ) * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := by
      have := polePoleAmp_nonneg σ δ
      have := dyadAmp_nonneg σ δ
      positivity
    nlinarith
  · simp only [if_neg hp]
    have hc : 0 < u0 + 1 / 2 := by linarith [not_le.1 hp, edgeA_nonneg σ]
    have hcc : |β| * w ≤ (u0 + 1 / 2) / 4 := by
      rcases hcell with ⟨h1, _⟩ | ⟨_, h2⟩
      · exact absurd h1 hp
      · exact h2
    unfold mordellEdgeCoeffD
    have h1 : ∑ k ∈ range (edgeNDy (u0 + 1 / 2) δ), ‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ)) +
        mordellTheta⁻¹ * edgeEwinCoef σ (u0 + 1 / 2) (u0 + 1 / 2 - (u0 + 1 / 2)) β (edgeNDy (u0 + 1 / 2) δ) k‖ * w ^ k ≤
        ∑ k ∈ range (edgeNDy (u0 + 1 / 2) δ), (‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
          iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ))‖ * w ^ k +
          ‖edgeEwinCoef σ (u0 + 1 / 2) (u0 + 1 / 2 - (u0 + 1 / 2)) β (edgeNDy (u0 + 1 / 2) δ) k‖ * w ^ k) := by
      apply Finset.sum_le_sum; intro k _
      have := norm_add_le ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
          iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ)))
        (mordellTheta⁻¹ * edgeEwinCoef σ (u0 + 1 / 2) (u0 + 1 / 2 - (u0 + 1 / 2)) β (edgeNDy (u0 + 1 / 2) δ) k)
      rw [norm_theta_inv_mul] at this
      nlinarith [pow_nonneg hw k]
    refine h1.trans ?_
    rw [Finset.sum_add_distrib]
    have hNp : 0 < edgeNp σ δ := by unfold edgeNp; omega
    have h2 := hpeel (edgeNp σ δ) (edgeNDy (u0 + 1 / 2) δ) hNp
    have h3 := (ewin_sum_le σ (u0 + 1 / 2) (u0 + 1 / 2 - (u0 + 1 / 2)) β w (edgeNDy (u0 + 1 / 2) δ) hw).trans
      (E_sum_dyadic σ (u0 + 1 / 2) (|u0 + 1 / 2 - (u0 + 1 / 2)| + |β| * w) (edgeNDy (u0 + 1 / 2) δ)
        hσ.le hc (by positivity) (by rw [sub_self, abs_zero, zero_add]; linarith))
    have h4 : 4 / (Real.pi * Real.sqrt 2 * (u0 + 1 / 2)) ≤ 15 / Real.sqrt σ := by
      have hA' : Real.sqrt σ / 16 < u0 + 1 / 2 := by unfold edgeA at hp; linarith [not_le.1 hp]
      have h2 : (1.4 : ℝ) ≤ Real.sqrt 2 := by
        exact (Real.le_sqrt' (by norm_num)).2 (by norm_num)
      have h3 : (3.1 : ℝ) ≤ Real.pi := by linarith [Real.pi_gt_d2]
      have h34 : (4.34 : ℝ) ≤ Real.pi * Real.sqrt 2 := by nlinarith
      have hprod : 4.34 * (u0 + 1 / 2) ≤ Real.pi * Real.sqrt 2 * (u0 + 1 / 2) :=
        mul_le_mul_of_nonneg_right h34 hc.le
      rw [div_le_div_iff₀ (by positivity) hsq]
      linarith
    unfold mordellCoeffAmp
    have : 2 * edgeYp δ * Real.exp (2 * Real.pi * |β| * edgeYp δ * w) ≤
        2 * edgeYp δ * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) :=
      mul_le_mul_of_nonneg_left hexp (by positivity)
    have h5 : 15 / Real.sqrt σ * 1 ≤ 15 / Real.sqrt σ * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) :=
      mul_le_mul_of_nonneg_left hE1 (by positivity)
    have h6 := centralY_nonneg δ
    have h8 := chebAmp_pos δ
    have h7 : 0 ≤ (6 * centralY δ + 2 * edgeY σ δ + chebAmp δ) * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := by
      positivity
    have hPD : 0 ≤ (polePoleAmp σ δ + dyadAmp σ δ) * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := by
      have := polePoleAmp_nonneg σ δ
      have := dyadAmp_nonneg σ δ
      positivity
    nlinarith

/-- **All Mordell coefficients, summed against `w^k`**, on one cell. -/
theorem sum_mordellAllCoeff_le (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w) (hu : |u0| ≤ 1 / 2)
    (hcell : EdgeCell σ u0 β w) (hs : |β| * w ≤ 1 / 20) (hδ : 0 < δ) :
    ∑ k ∈ range (mordellAllN σ u0 δ), ‖mordellAllCoeff σ u0 β δ k‖ * w ^ k ≤
      mordellCoeffAmp σ δ * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := by
  have hc := centralY_nonneg δ
  have hY := mordellYmax_nonneg σ δ
  have hA := mordellCoeffAmp_nonneg σ δ
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  by_cases h1 : |u0| ≤ 1 / 4
  · simp only [mordellAllN, mordellAllCoeff, if_pos h1, centralSelN]
    by_cases hs2 : σ ≤ 1 / 2
    · simp only [if_pos hs2]
      have hch := sum_chebCentralAll_le_gen (σ / 2) u0 β δ (by linarith) (by linarith) h1 w hw
      have hn2 : 2 * (chebN δ : ℝ) ≤ mordellYmax σ δ :=
        le_trans (by have := (Nat.cast_nonneg (chebN δ) : (0:ℝ) ≤ chebN δ); linarith) (le_max_right _ _)
      have hE : Real.exp (2 * Real.pi * |β| * w * (2 * chebN δ)) ≤
          Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := by
        apply Real.exp_le_exp.2
        have h0 : 0 ≤ 2 * Real.pi * |β| * w := by positivity
        nlinarith
      have hcp := chebAmp_pos δ
      have hp : 0 ≤ 6 * centralY δ + 2 * edgeYp δ + 2 * edgeY σ δ + 15 / Real.sqrt σ := by
        have := edgeY_nonneg σ δ
        have : 0 ≤ edgeYp δ := centralY_nonneg _
        positivity
      have hexp0 : 0 ≤ Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := (Real.exp_pos _).le
      have hE1 : 1 ≤ Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) :=
        Real.one_le_exp (by have := mordellYmax_nonneg σ δ; positivity)
      unfold mordellCoeffAmp
      calc _ ≤ chebAmp δ * Real.exp (2 * Real.pi * |β| * w * (2 * chebN δ)) := hch
        _ ≤ chebAmp δ * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) :=
            mul_le_mul_of_nonneg_left hE hcp.le
        _ ≤ _ := by
            have hPD : 0 ≤ (polePoleAmp σ δ + dyadAmp σ δ) * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := by
              have := polePoleAmp_nonneg σ δ
              have := dyadAmp_nonneg σ δ
              positivity
            nlinarith
    · simp only [if_neg hs2]
      have hexp : 2 * Real.pi * |β| * centralY δ * w ≤ 2 * Real.pi * |β| * mordellYmax σ δ * w := by
        have : centralY δ ≤ mordellYmax σ δ := le_trans (le_max_left _ _) (le_max_left _ _)
        have h0 : 0 ≤ 2 * Real.pi * |β| * w := by positivity
        nlinarith
      calc _ ≤ ∑ k ∈ range (centralN δ), 6 * centralY δ * ((2 * Real.pi * |β| * centralY δ * w) ^ k / (k.factorial : ℝ)) := by
            apply Finset.sum_le_sum; intro k _
            have h := norm_mordellCentralCoeff_le σ (centralY δ) (centralNr σ u0 δ) u0 β k hσ.le hc
              (by unfold centralNr; omega) h1
            have hF : (0 : ℝ) < k.factorial := by exact_mod_cast Nat.factorial_pos k
            calc _ ≤ 6 * centralY δ * (2 * Real.pi * |β| * centralY δ) ^ k / (k.factorial : ℝ) * w ^ k :=
                  mul_le_mul_of_nonneg_right h (pow_nonneg hw k)
              _ = _ := by rw [mul_pow]; ring
        _ = 6 * centralY δ * ∑ k ∈ range (centralN δ), (2 * Real.pi * |β| * centralY δ * w) ^ k / (k.factorial : ℝ) := by
            rw [Finset.mul_sum]
        _ ≤ 6 * centralY δ * Real.exp (2 * Real.pi * |β| * centralY δ * w) :=
            mul_le_mul_of_nonneg_left (Real.sum_le_exp_of_nonneg (by positivity) _) (by positivity)
        _ ≤ 6 * centralY δ * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) :=
            mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 hexp) (by positivity)
        _ ≤ _ := by
            unfold mordellCoeffAmp
            have : 0 ≤ (2 * edgeYp δ + 2 * edgeY σ δ + 15 / Real.sqrt σ + chebAmp δ) *
                Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := by
              have := edgeY_nonneg σ δ
              have : 0 ≤ edgeYp δ := centralY_nonneg _
              have := chebAmp_pos δ
              positivity
            have hPD : 0 ≤ (polePoleAmp σ δ + dyadAmp σ δ) * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) := by
              have := polePoleAmp_nonneg σ δ
              have := dyadAmp_nonneg σ δ
              positivity
            nlinarith
  · have hc' : 1 / 4 < |u0| := not_le.mp h1
    unfold EdgeCell at hcell
    have habs := abs_le.1 hu
    by_cases hn : u0 < 0
    · have hlt : u0 < -1 / 4 := by rcases abs_cases u0 with ⟨h, _⟩ | ⟨h, _⟩ <;> linarith
      simp only [mordellAllN, mordellAllCoeff, if_neg h1, if_pos hn]
      have hcl : CellL σ (u0 + 1 / 2) (|β| * w) := by
        rcases hcell with h | ⟨_, h⟩ | ⟨h1', _⟩
        · exact absurd h h1
        · exact h
        · linarith
      exact sum_edgeSel_le σ u0 β w δ hσ hw (by rw [abs_le]; constructor <;> linarith) (by linarith) hcl hs hδ
    · have hgt : 1 / 4 < u0 := by rcases abs_cases u0 with ⟨h, _⟩ | ⟨h, _⟩ <;> linarith
      simp only [mordellAllN, mordellAllCoeff, if_neg h1, if_neg hn]
      have hcl : CellL σ (-u0 + 1 / 2) (|-β| * w) := by
        rw [abs_neg]
        rcases hcell with h | ⟨h1', _⟩ | ⟨_, h⟩
        · exact absurd h h1
        · linarith
        · exact h
      have := sum_edgeSel_le σ (-u0) (-β) w δ hσ hw (by rw [abs_le]; constructor <;> linarith)
        (by linarith) hcl (by rwa [abs_neg]) hδ
      rwa [abs_neg] at this

/-- `ρ^k (k+1)! ≤ N (Nρ)^k` for `k < N`. -/
theorem fact_weight_le (N k : ℕ) (hk : k < N) (ρ : ℝ) (hρ : 0 ≤ ρ) :
    ρ ^ k * ((k + 1).factorial : ℝ) ≤ N * (N * ρ) ^ k := by
  have h1 : (k.factorial : ℝ) ≤ (N : ℝ) ^ k := by
    exact_mod_cast (Nat.factorial_le_pow k).trans (Nat.pow_le_pow_left hk.le k)
  have h2 : ((k : ℝ) + 1) ≤ N := by exact_mod_cast hk
  have hf : ((k + 1).factorial : ℝ) = (k + 1) * k.factorial := by
    rw [Nat.factorial_succ]; push_cast; ring
  rw [hf, mul_pow]
  have h3 : 0 ≤ ρ ^ k := pow_nonneg hρ k
  calc ρ ^ k * (((k : ℝ) + 1) * k.factorial) = ((k : ℝ) + 1) * k.factorial * ρ ^ k := by ring
    _ ≤ N * (N : ℝ) ^ k * ρ ^ k := by
        apply mul_le_mul_of_nonneg_right _ h3
        exact mul_le_mul h2 h1 (Nat.cast_nonneg _) (Nat.cast_nonneg _)
    _ = _ := by ring

theorem norm_mordellKCoeff_eq (τ u0 β δ : ℝ) (k : ℕ) :
    ‖mordellKCoeff τ u0 β δ k‖ = ‖mordellAllCoeff (2 * τ) u0 β δ k‖ := by
  unfold mordellKCoeff
  rw [RCLike.norm_conj, norm_mul, norm_mordellTheta_one, one_mul]

/-- **Polynomial magnitude bound** `polyBnd ≤ A e^{2π|β| Ymax w}` on one cell. -/
theorem polyBnd_le (τ u0 β δ w : ℝ) (hτ : 0 < τ) (hw : 0 ≤ w) (hu : |u0| ≤ 1 / 2)
    (hcell : EdgeCell (2 * τ) u0 β w) (hs : |β| * w ≤ 1 / 20) (hδ : 0 < δ) :
    polyBnd τ u0 β δ (mordellAllN (2 * τ) u0 δ) w ≤
      mordellCoeffAmp (2 * τ) δ * Real.exp (2 * Real.pi * |β| * mordellYmax (2 * τ) δ * w) := by
  unfold polyBnd
  simp only [norm_mordellKCoeff_eq]
  exact sum_mordellAllCoeff_le (2 * τ) u0 β w δ (by linarith) hw hu hcell hs hδ

theorem abs_intB (n : ℤ) (β : ℝ) : |intB n β| = |β| := by
  unfold intB; split_ifs <;> simp

theorem intU_branch (n : ℤ) (u0 β x : ℝ) (h : |u0 + β * x - (n : ℝ)| ≤ 1 / 2) :
    |(intU n u0 + intB n β * x) - ((n.natAbs : ℕ) : ℝ)| ≤ 1 / 2 := by
  unfold intU intB
  split_ifs with hn
  · have : ((n.natAbs : ℕ) : ℝ) = (n : ℝ) := by
      rw [← Int.cast_natCast, Int.natAbs_of_nonneg hn]
    rw [this]; exact h
  · have h2 : ((n.natAbs : ℕ) : ℝ) = -(n : ℝ) := by
      rw [← Int.cast_natCast, Int.ofNat_natAbs_of_nonpos (not_le.1 hn).le, Int.cast_neg]
    rw [h2, ← abs_neg]
    convert h using 2; ring

/-- **Window polynomial magnitude**: `lvB ≤ A e^{π Ymax / 10}` on every window of a level. -/
theorem lvB_le (τ u0 β xa xb δ : ℝ) (n0 : ℤ) (N i : ℕ) (hτ : 0 < τ) (hβ : 0 < β) (hxab : xa ≤ xb)
    (hℓ0 : ellK u0 β n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u0 β n0 1) (hℓN1 : ellK u0 β n0 (N - 1) ≤ xb)
    (hi : i < (csOf τ).W * N) (hδ : 0 < δ) :
    lvB τ (csOf τ) u0 β xa xb δ n0 i ≤
      mordellCoeffAmp (2 * τ) δ * Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10) := by
  unfold lvB
  obtain ⟨hmono, hsh, hseg, hcA, _⟩ := rSub_level_hyps (csOf τ) (by linarith : 0 < 2 * τ) u0 β xa xb n0 N hβ
    hxab hℓ0 hℓ1 hℓN1
  have hmi := rSub_mono (csOf τ) u0 β xa xb n0 i hβ
  have hbr := hseg i (Finset.mem_range.2 hi) (rSub (csOf τ) u0 β xa xb n0 i) le_rfl hmi
  have hu := intU_branch (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) u0 β _ hbr
  have hlen : 0 ≤ rSub (csOf τ) u0 β xa xb n0 (i + 1) - rSub (csOf τ) u0 β xa xb n0 i := by
    linarith
  refine (polyBnd_le τ _ _ δ _ hτ hlen hu (hcA i (Finset.mem_range.2 hi)) (by rw [abs_intB]; exact hsh i (Finset.mem_range.2 hi)) hδ).trans ?_
  apply mul_le_mul_of_nonneg_left _ (mordellCoeffAmp_nonneg _ _)
  apply Real.exp_le_exp.2
  rw [abs_intB, abs_of_pos hβ]
  have hY : 0 ≤ mordellYmax (2 * τ) δ := by
    unfold mordellYmax; exact le_trans (centralY_nonneg δ) (le_trans (le_max_left _ _) (le_max_left _ _))
  have hstep : β * (rSub (csOf τ) u0 β xa xb n0 (i + 1) - rSub (csOf τ) u0 β xa xb n0 i) ≤ 1 / 20 := by
    have := hsh i (Finset.mem_range.2 hi)
    rwa [abs_of_pos hβ] at this
  calc 2 * Real.pi * β * mordellYmax (2 * τ) δ * (rSub (csOf τ) u0 β xa xb n0 (i + 1) - rSub (csOf τ) u0 β xa xb n0 i)
      = 2 * Real.pi * mordellYmax (2 * τ) δ * (β * (rSub (csOf τ) u0 β xa xb n0 (i + 1) - rSub (csOf τ) u0 β xa xb n0 i)) := by ring
    _ ≤ 2 * Real.pi * mordellYmax (2 * τ) δ * (1 / 20) :=
        mul_le_mul_of_nonneg_left hstep (by positivity)
    _ = _ := by ring

theorem norm_bdLam (τ : ℝ) (b k : ℕ) (hτ : 0 < τ) :
    ‖bdLam τ b k‖ = 2 / Real.sqrt (2 * τ) := by
  unfold bdLam
  rw [norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul, norm_div, Complex.norm_real,
    Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)]
  simp

theorem lvB_nonneg (τ u0 β xa xb δ : ℝ) (n0 : ℤ) (i : ℕ) (hβ : 0 < β) :
    0 ≤ lvB τ (csOf τ) u0 β xa xb δ n0 i := by
  have hl : 0 ≤ rSub (csOf τ) u0 β xa xb n0 (i + 1) - rSub (csOf τ) u0 β xa xb n0 i := by
    linarith [rSub_mono (csOf τ) u0 β xa xb n0 i hβ]
  unfold lvB polyBnd
  exact Finset.sum_nonneg (fun k _ => mul_nonneg (norm_nonneg _) (pow_nonneg hl k))

/-- **η-floor of a level, explicit**: band weight `W = Γ ((bmax) · 2/√(2τ) + Bmax)`. -/
theorem lvFloorB_le_explicit (cj : Bool) (τ : ℝ) (γ : ℂ) (u0 β K xa xb δ : ℝ) (j : ℕ) (n0 : ℤ)
    (N : ℕ) (hτ : 0 < τ) (hβ : 0 < β) (hK : 0 ≤ K) (hxab : xa ≤ xb)
    (hℓ0 : ellK u0 β n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u0 β n0 1) (hℓN1 : ellK u0 β n0 (N - 1) ≤ xb) (Γ : ℝ) (hΓ : ‖γ‖ ≤ Γ)
    (bmax : ℕ) (hb : ∀ i < (csOf τ).W * N, (n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs ≤ bmax) (hδ : 0 < δ) :
    lvFloorB cj τ γ u0 β K xa xb δ j n0 N ≤
      K ^ j * K * ((xb - xa) * (2 * Real.pi * (2 * max |xa| |xb|) ^ 2)) *
        (Γ * ((bmax : ℝ) * (2 / Real.sqrt (2 * τ)) +
          mordellCoeffAmp (2 * τ) δ * Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10))) := by
  have hΓ0 : 0 ≤ Γ := le_trans (norm_nonneg _) hΓ
  have hs : 0 ≤ 2 / Real.sqrt (2 * τ) := by positivity
  have hA : 0 ≤ mordellCoeffAmp (2 * τ) δ * Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10) := by
    have h1 := centralY_nonneg δ
    have h2 : 0 ≤ edgeYp δ := centralY_nonneg _
    have h3 := edgeY_nonneg (2 * τ) δ
    have h4 := chebAmp_pos δ
    have h5 := polePoleAmp_nonneg (2 * τ) δ
    have h6 := dyadAmp_nonneg (2 * τ) δ
    unfold mordellCoeffAmp; positivity
  apply lvFloorB_le cj τ γ u0 β K xa xb δ j n0 N hβ hK hxab _ (by positivity)
  intro i hi
  have hbi := hb i hi
  have hB := lvB_le τ u0 β xa xb δ n0 N i hτ hβ hxab hℓ0 hℓ1 hℓN1 hi hδ
  have hB0 := lvB_nonneg τ u0 β xa xb δ n0 i hβ
  have hsum : (∑ k ∈ Finset.range ((n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs),
      ‖γ * bdLam τ (n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs k‖) ≤ Γ * ((bmax : ℝ) * (2 / Real.sqrt (2 * τ))) := by
    calc _ = ∑ _k ∈ Finset.range ((n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs), ‖γ‖ * (2 / Real.sqrt (2 * τ)) := by
          apply Finset.sum_congr rfl; intro k _
          rw [norm_mul, norm_bdLam _ _ _ hτ]
      _ = ((n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs : ℝ) * (‖γ‖ * (2 / Real.sqrt (2 * τ))) := by simp
      _ ≤ (bmax : ℝ) * (Γ * (2 / Real.sqrt (2 * τ))) := by
          apply mul_le_mul (by exact_mod_cast hbi) (mul_le_mul_of_nonneg_right hΓ hs)
            (by positivity) (by positivity)
      _ = _ := by ring
  have hg : ‖γ‖ * |lvB τ (csOf τ) u0 β xa xb δ n0 i| ≤ Γ * (mordellCoeffAmp (2 * τ) δ *
      Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10)) := by
    rw [abs_of_nonneg hB0]
    exact mul_le_mul hΓ hB hB0 hΓ0
  calc _ ≤ Γ * ((bmax : ℝ) * (2 / Real.sqrt (2 * τ))) + Γ * (mordellCoeffAmp (2 * τ) δ *
      Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10)) := add_le_add hsum hg
    _ = _ := by ring

/-- The common η-floor bound of one term. -/
noncomputable def floorBBound (τ Γ : ℝ) (bmax : ℕ) (K xa xb δ : ℝ) (j : ℕ) : ℝ :=
  K ^ j * K * ((xb - xa) * (2 * Real.pi * (2 * max |xa| |xb|) ^ 2)) *
    (Γ * ((bmax : ℝ) * (2 / Real.sqrt (2 * τ)) +
      mordellCoeffAmp (2 * τ) δ * Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10)))

theorem ktFloorB_le (τ : ℝ) (t : KTd) (K xa xb δ : ℝ) (j : ℕ) (hτ : 0 < τ) (hK : 0 ≤ K)
    (hxab : xa ≤ xb) (Γ : ℝ) (hΓ : ‖t.γ‖ ≤ Γ) (bmax : ℕ)
    (h1 : 0 < t.β → (nOf t.u0 t.β xa).natAbs + NOf t.u0 t.β xa xb ≤ bmax)
    (h2 : t.β < 0 → (nOf (-t.u0) (-t.β) xa).natAbs + NOf (-t.u0) (-t.β) xa xb ≤ bmax)
    (h3 : t.β = 0 → (⌊t.u0 + 1 / 2⌋).natAbs ≤ bmax) (hδ : 0 < δ) :
    ktFloorB τ t K xa xb δ j ≤ floorBBound τ Γ bmax K xa xb δ j := by
  have hbd : ∀ (u β : ℝ), 0 < β → (nOf u β xa).natAbs + NOf u β xa xb ≤ bmax →
      ∀ i < (csOf τ).W * NOf u β xa xb, (nOf u β xa + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs ≤ bmax := by
    intro u β hβ hb i hi
    have : i / (csOf τ).W < NOf u β xa xb := Nat.div_lt_of_lt_mul hi
    have h := Int.natAbs_add_le (nOf u β xa) ((i / (csOf τ).W : ℕ) : ℤ)
    simp only [Int.natAbs_natCast] at h
    omega
  unfold ktFloorB floorBBound
  split_ifs with hp hn
  · exact lvFloorB_le_explicit _ τ _ _ _ K xa xb δ j _ _ hτ hp hK hxab (nOf_ell0 _ _ _ xb hp) (nOf_ell1 _ _ _ hp)
      (NOf_ellN1 _ _ _ _ hp hxab) Γ hΓ bmax (hbd _ _ hp (h1 hp)) hδ
  · have hp' : 0 < -t.β := by linarith
    exact lvFloorB_le_explicit _ τ _ _ _ K xa xb δ j _ _ hτ hp' hK hxab (nOf_ell0 _ _ _ xb hp') (nOf_ell1 _ _ _ hp')
      (NOf_ellN1 _ _ _ _ hp' hxab) Γ (by simpa using hΓ) bmax (hbd _ _ hp' (h2 hn)) hδ
  · have hz : t.β = 0 := by linarith [not_lt.1 hp, not_lt.1 hn]
    have hb3 := h3 hz
    have hΓ0 : 0 ≤ Γ := le_trans (norm_nonneg _) hΓ
    have hs : 0 ≤ 2 / Real.sqrt (2 * τ) := by positivity
    have hE : 1 ≤ Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10) := by
      apply Real.one_le_exp
      have : 0 ≤ mordellYmax (2 * τ) δ := by
        unfold mordellYmax; exact le_trans (centralY_nonneg δ) (le_trans (le_max_left _ _) (le_max_left _ _))
      positivity
    have hA := mordellCoeffAmp_nonneg (2 * τ) δ
    have hu : |(intU ⌊t.u0 + 1 / 2⌋ t.u0 + intB ⌊t.u0 + 1 / 2⌋ 0 * xa) -
        ((⌊t.u0 + 1 / 2⌋.natAbs : ℕ) : ℝ)| ≤ 1 / 2 := by
      apply intU_branch
      have h1 := Int.floor_le (t.u0 + 1 / 2)
      have h2 := Int.lt_floor_add_one (t.u0 + 1 / 2)
      rw [abs_le]; constructor <;> linarith
    have hzb : zeroBnd τ t.u0 δ xa xb ≤ mordellCoeffAmp (2 * τ) δ := by
      unfold zeroBnd
      have hb0 : intB ⌊t.u0 + 1 / 2⌋ 0 = 0 := by unfold intB; split_ifs <;> simp
      have hcz : EdgeCell (2 * τ) ((intU ⌊t.u0 + 1 / 2⌋ t.u0 + intB ⌊t.u0 + 1 / 2⌋ 0 * xa) -
          ((⌊t.u0 + 1 / 2⌋.natAbs : ℕ) : ℝ)) (intB ⌊t.u0 + 1 / 2⌋ 0) (xb - xa) := by
        unfold EdgeCell
        have e0 : |intB ⌊t.u0 + 1 / 2⌋ 0| * (xb - xa) = 0 := by rw [hb0, abs_zero, zero_mul]
        rw [e0]; exact EdgeCellL_zero _ _ hu
      refine (polyBnd_le τ _ _ δ _ hτ (by linarith) hu hcz (by rw [hb0]; simp) hδ).trans ?_
      rw [hb0]; simp
    have hz0 : 0 ≤ zeroBnd τ t.u0 δ xa xb := by
      unfold zeroBnd polyBnd
      exact Finset.sum_nonneg (fun k _ => mul_nonneg (norm_nonneg _) (pow_nonneg (by linarith) k))
    unfold zeroFloorB kwinFloorB
    have hX : 0 ≤ K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) := by
      have : 0 ≤ xb - xa := by linarith
      positivity
    have hX2 : K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) ≤
        K ^ j * K * ((xb - xa) * (2 * Real.pi * (2 * max |xa| |xb|) ^ 2)) := by
      have : (|xa| + |xb|) ^ 2 ≤ (2 * max |xa| |xb|) ^ 2 := by
        apply pow_le_pow_left₀ (by positivity)
        linarith [le_max_left |xa| |xb|, le_max_right |xa| |xb|]
      have h0 : 0 ≤ K ^ j * K * (xb - xa) := by
        have : 0 ≤ xb - xa := by linarith
        positivity
      calc _ = K ^ j * K * (xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2) := by ring
        _ ≤ K ^ j * K * (xb - xa) * (2 * Real.pi * (2 * max |xa| |xb|) ^ 2) :=
            mul_le_mul_of_nonneg_left (by gcongr) h0
        _ = _ := by ring
    have hsum : (∑ k ∈ Finset.range (⌊t.u0 + 1 / 2⌋).natAbs, ‖t.γ * bdLam τ (⌊t.u0 + 1 / 2⌋).natAbs k‖) ≤
        Γ * ((bmax : ℝ) * (2 / Real.sqrt (2 * τ))) := by
      calc _ = ∑ _k ∈ Finset.range (⌊t.u0 + 1 / 2⌋).natAbs, ‖t.γ‖ * (2 / Real.sqrt (2 * τ)) := by
            apply Finset.sum_congr rfl; intro k _
            rw [norm_mul, norm_bdLam _ _ _ hτ]
        _ = ((⌊t.u0 + 1 / 2⌋).natAbs : ℝ) * (‖t.γ‖ * (2 / Real.sqrt (2 * τ))) := by simp
        _ ≤ (bmax : ℝ) * (Γ * (2 / Real.sqrt (2 * τ))) :=
            mul_le_mul (by exact_mod_cast hb3) (mul_le_mul_of_nonneg_right hΓ hs) (by positivity)
              (by positivity)
        _ = _ := by ring
    have hg : ‖t.γ‖ * |zeroBnd τ t.u0 δ xa xb| ≤ Γ * (mordellCoeffAmp (2 * τ) δ *
        Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10)) := by
      rw [abs_of_nonneg hz0]
      refine mul_le_mul hΓ ?_ hz0 hΓ0
      calc _ ≤ mordellCoeffAmp (2 * τ) δ := hzb
        _ = mordellCoeffAmp (2 * τ) δ * 1 := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left hE hA
    have hW : (∑ k ∈ Finset.range (⌊t.u0 + 1 / 2⌋).natAbs, ‖t.γ * bdLam τ (⌊t.u0 + 1 / 2⌋).natAbs k‖) +
        ‖t.γ‖ * |zeroBnd τ t.u0 δ xa xb| ≤ Γ * ((bmax : ℝ) * (2 / Real.sqrt (2 * τ)) +
          mordellCoeffAmp (2 * τ) δ * Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10)) := by
      have := add_le_add hsum hg; linarith
    exact (mul_le_mul_of_nonneg_right hX2 (by positivity)).trans' (mul_le_mul_of_nonneg_left hW hX)
      |>.trans (le_of_eq (by ring))

/-- Band-count condition of a term. -/
def TermBands (t : KTd) (xa xb : ℝ) (bmax : ℕ) : Prop :=
  (0 < t.β → (nOf t.u0 t.β xa).natAbs + NOf t.u0 t.β xa xb ≤ bmax) ∧
  (t.β < 0 → (nOf (-t.u0) (-t.β) xa).natAbs + NOf (-t.u0) (-t.β) xa xb ≤ bmax) ∧
  (t.β = 0 → (⌊t.u0 + 1 / 2⌋).natAbs ≤ bmax)

/-- **η-floor of the whole remainder**: a sum over levels of the common term bound. -/
theorem schedFloorB_le (s0 : RecipState) (n0 L : ℕ) (K xa xb δ : ℝ) (j : ℕ) (hK : 0 ≤ K)
    (hxab : xa ≤ xb) (Γ : ℝ) (bmax : ℕ)
    (hτ : ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|)
    (hΓ : ∀ l < L, ‖(lvTerm1 s0 n0 l).γ‖ ≤ Γ ∧ ‖(lvTerm2 s0 l).γ‖ ≤ Γ)
    (hb : ∀ l < L, TermBands (lvTerm1 s0 n0 l) xa xb bmax ∧ TermBands (lvTerm2 s0 l) xa xb bmax) (hδ : 0 < δ) :
    schedFloorB s0 n0 L K xa xb δ j ≤ ∑ l ∈ Finset.range L,
      2 * floorBBound |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| Γ bmax K xa xb δ j := by
  unfold schedFloorB
  apply Finset.sum_le_sum
  intro l hl
  have hl' := Finset.mem_range.1 hl
  have a := ktFloorB_le _ (lvTerm1 s0 n0 l) K xa xb δ j (hτ l hl') hK hxab Γ (hΓ l hl').1 bmax
    (hb l hl').1.1 (hb l hl').1.2.1 (hb l hl').1.2.2 hδ
  have b := ktFloorB_le _ (lvTerm2 s0 l) K xa xb δ j (hτ l hl') hK hxab Γ (hΓ l hl').2 bmax
    (hb l hl').2.1 (hb l hl').2.2.1 (hb l hl').2.2.2 hδ
  linarith

theorem edgeY_anti (σ σ' δ : ℝ) (h0 : 0 < σ) (h : σ ≤ σ') : edgeY σ' δ ≤ edgeY σ δ := by
  unfold edgeY
  apply max_le_max le_rfl
  have hL : 0 ≤ edgeL δ + 1 := by
    have : 0 ≤ edgeL δ := le_max_left _ _
    linarith
  exact div_le_div_of_nonneg_left hL (by positivity) (by gcongr)

theorem mordellYmax_anti (σ σ' δ : ℝ) (h0 : 0 < σ) (h : σ ≤ σ') :
    mordellYmax σ' δ ≤ mordellYmax σ δ := by
  unfold mordellYmax
  exact le_rfl

theorem mordellCoeffAmp_anti (σ σ' δ : ℝ) (h0 : 0 < σ) (h : σ ≤ σ') (hδ : 0 < δ) :
    mordellCoeffAmp σ' δ ≤ mordellCoeffAmp σ δ := by
  unfold mordellCoeffAmp
  have := edgeY_anti σ σ' δ h0 h
  have h2 : 15 / Real.sqrt σ' ≤ 15 / Real.sqrt σ :=
    div_le_div_of_nonneg_left (by norm_num) (Real.sqrt_pos.2 h0) (Real.sqrt_le_sqrt h)
  have := polePoleAmp_anti σ σ' δ h0 h
  have := dyadAmp_anti σ σ' δ h0 h hδ
  linarith

theorem floorBBound_anti (τ τ' Γ : ℝ) (bmax : ℕ) (K xa xb δ : ℝ) (j : ℕ) (hτ : 0 < τ) (h : τ ≤ τ')
    (hK : 0 ≤ K) (hx : xa ≤ xb) (hΓ : 0 ≤ Γ) (hδ : 0 < δ) :
    floorBBound τ' Γ bmax K xa xb δ j ≤ floorBBound τ Γ bmax K xa xb δ j := by
  unfold floorBBound
  have hA' := mordellCoeffAmp_nonneg (2 * τ') δ
  have hY' : 0 ≤ mordellYmax (2 * τ') δ := by
    unfold mordellYmax; exact le_trans (centralY_nonneg δ) (le_trans (le_max_left _ _) (le_max_left _ _))
  have hc : 0 ≤ K ^ j * K * ((xb - xa) * (2 * Real.pi * (2 * max |xa| |xb|) ^ 2)) := by
    have : 0 ≤ xb - xa := by linarith
    positivity
  apply mul_le_mul_of_nonneg_left _ hc
  apply mul_le_mul_of_nonneg_left _ hΓ
  have hs : 2 / Real.sqrt (2 * τ') ≤ 2 / Real.sqrt (2 * τ) := by
    apply div_le_div_of_nonneg_left (by norm_num) (Real.sqrt_pos.2 (by linarith))
    exact Real.sqrt_le_sqrt (by linarith)
  have hab := mordellCoeffAmp_anti (2 * τ) (2 * τ') δ (by linarith) (by linarith)
  have hym := mordellYmax_anti (2 * τ) (2 * τ') δ (by linarith) (by linarith)
  have he : Real.exp (Real.pi * mordellYmax (2 * τ') δ / 10) ≤
      Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10) :=
    Real.exp_le_exp.2 (by nlinarith [Real.pi_pos])
  have h1 : (bmax : ℝ) * (2 / Real.sqrt (2 * τ')) ≤ (bmax : ℝ) * (2 / Real.sqrt (2 * τ)) :=
    mul_le_mul_of_nonneg_left hs (Nat.cast_nonneg _)
  have h2 : mordellCoeffAmp (2 * τ') δ * Real.exp (Real.pi * mordellYmax (2 * τ') δ / 10) ≤
      mordellCoeffAmp (2 * τ) δ * Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10) :=
    mul_le_mul (hab hδ) he (Real.exp_pos _).le (mordellCoeffAmp_nonneg _ _)
  linarith

/-- **η-floor of the remainder, parametric in `1/τ_min = 2 n0`.** -/
theorem schedFloorB_le_param (s0 : RecipState) (n0 L : ℕ) (K xa xb δ : ℝ) (j : ℕ) (hK : 0 ≤ K)
    (hxab : xa ≤ xb) (hL : 0 < schedLens s0 n0 L) (bmax : ℕ)
    (hb : ∀ l < L, TermBands (lvTerm1 s0 n0 l) xa xb bmax ∧ TermBands (lvTerm2 s0 l) xa xb bmax) (hδ : 0 < δ) :
    schedFloorB s0 n0 L K xa xb δ j ≤
      L * (2 * floorBBound (1 / (2 * (n0 : ℝ))) (Real.sqrt n0 / 2) bmax K xa xb δ j) := by
  have hn0 : (0 : ℝ) < n0 := by
    have : 0 < n0 := by
      by_contra h
      have h0 : n0 = 0 := by omega
      have := schedLens_le s0 n0 L
      subst h0
      simp at this
      omega
    exact_mod_cast this
  have hΓ : ∀ l < L, ‖(lvTerm1 s0 n0 l).γ‖ ≤ Real.sqrt n0 / 2 ∧ ‖(lvTerm2 s0 l).γ‖ ≤ Real.sqrt n0 / 2 :=
    fun l hl => lvTerm_gamma_le s0 n0 l _ (prefix_abs_le s0 n0 l
      (lt_of_lt_of_le hL (schedLens_antitone s0 n0 hl.le)))
  refine (schedFloorB_le s0 n0 L K xa xb δ j hK hxab (Real.sqrt n0 / 2) bmax
    (fun l hl => tau_pos s0 n0 L l hl hL) hΓ hb hδ).trans ?_
  calc _ ≤ ∑ _l ∈ Finset.range L, 2 * floorBBound (1 / (2 * (n0 : ℝ))) (Real.sqrt n0 / 2) bmax K xa xb δ j := by
        apply Finset.sum_le_sum; intro l hl
        have hl' := Finset.mem_range.1 hl
        have ht := tau_lower s0 n0 L l hl' hL
        have hτ : 1 / (2 * (n0 : ℝ)) ≤ |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := by
          rw [div_le_iff₀ (by positivity)]; linarith
        have := floorBBound_anti (1 / (2 * (n0 : ℝ))) _ (Real.sqrt n0 / 2) bmax K xa xb δ j
          (by positivity) hτ hK hxab (by positivity) hδ
        linarith
    _ = _ := by simp

end ThreeTen
end DirichletDivisor
