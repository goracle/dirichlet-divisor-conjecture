module

public import DirichletDivisor.ChebInterp
public import DirichletDivisor.FrequencyLocalized.MordellChebApprox
public import DirichletDivisor.FrequencyLocalized.MordellContour

@[expose] public section

/-!
# Panel Chebyshev quadrature for the Mordell numerator `exp(-πσy² - 2πsθy)`

The numerator is entire, so on a panel `[a, a+ℓ]` (`a ≥ 0`) the rescaled function
`t ↦ g(a + ℓ t)` is bounded by an explicit `M(σ,s,ℓ)` on the Bernstein ellipse; `chebyshev_approx_E2`
gives geometric Chebyshev decay, hence `chebInterp_error`.  Panels of length `ℓ ≤ 1` keep `M` bounded,
so `O(Y)` panels of `O(log 1/δ)` nodes replace the Riemann sums.
-/

open MeasureTheory Set Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- The Mordell numerator for complex `y`. -/
noncomputable def mordellNumZ (σ s : ℝ) (y : ℂ) : ℂ :=
  Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * y ^ 2 + (-(((2 * Real.pi * s : ℝ) : ℂ) * mordellTheta)) * y)

theorem mordellNumZ_real (σ s y : ℝ) : mordellNumZ σ s (y : ℂ) = mordellNum σ s y := by
  unfold mordellNumZ mordellNum
  simp

theorem differentiable_mordellNumZ (σ s : ℝ) : Differentiable ℂ (mordellNumZ σ s) := by
  unfold mordellNumZ; fun_prop

/-- Bound for the numerator on the panel ellipse. -/
theorem norm_mordellNumZ_panel_le (σ s a ℓ : ℝ) (hσ : 0 ≤ σ) (hs : 0 ≤ s) (ha : 0 ≤ a) (hℓ : 0 ≤ ℓ)
    (t : ℂ) (ht : ‖t‖ ≤ 9 / 8) :
    ‖mordellNumZ σ s ((a : ℂ) + (ℓ : ℂ) * t)‖ ≤
      Real.exp (Real.pi * σ * (ℓ ^ 2 * (81 / 64)) + 2 * Real.pi * s * (ℓ * (9 / 8))) := by
  unfold mordellNumZ
  rw [Complex.norm_exp]
  apply Real.exp_le_exp.2
  set y : ℂ := (a : ℂ) + (ℓ : ℂ) * t with hy
  have hyre : y.re = a + ℓ * t.re := by simp [hy]
  have hyim : y.im = ℓ * t.im := by simp [hy]
  have hre : (-((Real.pi * σ : ℝ) : ℂ) * y ^ 2 + (-(((2 * Real.pi * s : ℝ) : ℂ) * mordellTheta)) * y).re =
      -(Real.pi * σ) * (y.re ^ 2 - y.im ^ 2) - (2 * Real.pi * s) * (mordellC * y.re - mordellC * y.im) := by
    simp [pow_two, mordellTheta_re, mordellTheta_im]
    ring
  rw [hre]
  have hc0 := mordellC_pos
  have hc1 : mordellC ≤ 1 := by
    unfold mordellC
    have : Real.sqrt 2 ≤ 2 := by
      rw [show (2 : ℝ) = Real.sqrt 4 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num]; simp]
      exact Real.sqrt_le_sqrt (by norm_num)
    linarith
  have hct : |t.re| ≤ 9 / 8 := (Complex.abs_re_le_norm t).trans ht
  have hti : |t.im| ≤ 9 / 8 := (Complex.abs_im_le_norm t).trans ht
  have hsum : |t.re| + |t.im| ≤ 9 / 8 * Real.sqrt 2 := by
    have h2 : (|t.re| + |t.im|) ^ 2 ≤ 2 * ‖t‖ ^ 2 := by
      have : ‖t‖ ^ 2 = t.re ^ 2 + t.im ^ 2 := by
        rw [Complex.sq_norm, Complex.normSq_apply]; ring
      nlinarith [sq_abs t.re, sq_abs t.im, sq_nonneg (|t.re| - |t.im|)]
    have h3 : 2 * ‖t‖ ^ 2 ≤ (9 / 8 * Real.sqrt 2) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (by norm_num)]
      nlinarith [norm_nonneg t]
    exact abs_le_of_sq_le_sq' (h2.trans h3) (by positivity) |>.2
  -- Gaussian part
  have hg : -(Real.pi * σ) * (y.re ^ 2 - y.im ^ 2) ≤ Real.pi * σ * (ℓ ^ 2 * (81 / 64)) := by
    have hpσ : 0 ≤ Real.pi * σ := by positivity
    have h1 : y.im ^ 2 ≤ ℓ ^ 2 * (81 / 64) := by
      rw [hyim, mul_pow]
      have : t.im ^ 2 ≤ 81 / 64 := by nlinarith [sq_abs t.im, abs_nonneg t.im]
      exact mul_le_mul_of_nonneg_left this (sq_nonneg ℓ)
    nlinarith [mul_nonneg hpσ (sq_nonneg y.re), mul_le_mul_of_nonneg_left h1 hpσ]
  -- linear part
  have hl : -((2 * Real.pi * s) * (mordellC * y.re - mordellC * y.im)) ≤ 2 * Real.pi * s * (ℓ * (9 / 8)) := by
    have hps : 0 ≤ 2 * Real.pi * s := by positivity
    have e : mordellC * y.re - mordellC * y.im = mordellC * a + mordellC * ℓ * (t.re - t.im) := by
      rw [hyre, hyim]; ring
    have hb : mordellC * ℓ * |t.re - t.im| ≤ ℓ * (9 / 8) := by
      have h1 : |t.re - t.im| ≤ 9 / 8 * Real.sqrt 2 := (abs_sub _ _).trans hsum
      have h2 : mordellC * Real.sqrt 2 = 1 := by
        unfold mordellC
        have := Real.mul_self_sqrt (show (0:ℝ) ≤ 2 by norm_num)
        nlinarith
      calc mordellC * ℓ * |t.re - t.im| ≤ mordellC * ℓ * (9 / 8 * Real.sqrt 2) :=
            mul_le_mul_of_nonneg_left h1 (by positivity)
        _ = ℓ * (9 / 8) * (mordellC * Real.sqrt 2) := by ring
        _ = _ := by rw [h2]; ring
    have h3 : -(mordellC * ℓ * (t.re - t.im)) ≤ ℓ * (9 / 8) := by
      have := neg_abs_le (mordellC * ℓ * (t.re - t.im))
      have h4 : |mordellC * ℓ * (t.re - t.im)| = mordellC * ℓ * |t.re - t.im| := by
        rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ mordellC * ℓ)]
      linarith
    have h5 : -(mordellC * y.re - mordellC * y.im) ≤ ℓ * (9 / 8) := by
      rw [e]; nlinarith [mul_nonneg hc0.le ha]
    nlinarith [mul_le_mul_of_nonneg_left h5 hps]
  linarith

/-- `∫₀¹ T_k(2x-1) dx`. -/
noncomputable def chebTInt (k : ℕ) : ℂ :=
  ∫ x in (0 : ℝ)..1, (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (x : ℂ) - 1)

/-- Panel function `t ↦ g(a + ℓ t)`. -/
noncomputable def panelFn (σ s a ℓ : ℝ) : ℂ → ℂ :=
  fun t => mordellNumZ σ s ((a : ℂ) + (ℓ : ℂ) * t)

/-- Panel quadrature value from Chebyshev samples. -/
noncomputable def panelQuad (σ s a ℓ : ℝ) (n : ℕ) : ℂ :=
  (ℓ : ℂ) * ∑ k ∈ range n, chebSample n (panelFn σ s a ℓ) k * chebTInt k

theorem panelQuad_err (σ s a ℓ : ℝ) (n : ℕ) (hn : 0 < n) (hσ : 0 ≤ σ) (hs : 0 ≤ s) (ha : 0 ≤ a)
    (hℓ : 0 < ℓ) :
    ‖(∫ y in a..(a + ℓ), mordellNum σ s y) - panelQuad σ s a ℓ n‖ ≤
      12 * Real.exp (Real.pi * σ * (ℓ ^ 2 * (81 / 64)) + 2 * Real.pi * s * (ℓ * (9 / 8))) *
        (1 / 2 : ℝ) ^ n * ℓ := by
  set M := Real.exp (Real.pi * σ * (ℓ ^ 2 * (81 / 64)) + 2 * Real.pi * s * (ℓ * (9 / 8))) with hM
  have hM0 : 0 ≤ M := (Real.exp_pos _).le
  set f := panelFn σ s a ℓ with hf
  have hfd : Differentiable ℂ f := fun z => by
    exact ((differentiable_mordellNumZ σ s).differentiableAt.comp z (by fun_prop))
  have hbd : ∀ t ∈ filledE2, ‖f t‖ ≤ M := fun t ht =>
    norm_mordellNumZ_panel_le σ s a ℓ hσ hs ha hℓ.le t (norm_filledE2_le ht)
  obtain ⟨c, hc', happ⟩ := chebyshev_approx_E2 f Set.univ isOpen_univ (fun z _ => (hfd z).differentiableWithinAt)
    (Set.subset_univ _) M hbd
  have hcont : Continuous (fun x : ℝ => f (x : ℂ)) := hfd.continuous.comp Complex.continuous_ofReal
  have hTc : ∀ k : ℕ, Continuous (fun x : ℝ =>
      (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (x : ℂ) - 1)) := fun k => by
    exact (Polynomial.continuous _).comp (by fun_prop)
  have hfx : ∀ x : ℝ, f (x : ℂ) = mordellNum σ s (ℓ * x + a) := fun x => by
    rw [hf, panelFn, ← mordellNumZ_real]; push_cast; ring_nf
  have hsub : (∫ y in a..(a + ℓ), mordellNum σ s y) = (ℓ : ℂ) * ∫ x in (0 : ℝ)..1, f (x : ℂ) := by
    have h := intervalIntegral.integral_comp_mul_add (a := (0 : ℝ)) (b := 1)
      (fun y : ℝ => mordellNum σ s y) hℓ.ne' a
    simp only [mul_zero, zero_add, mul_one] at h
    rw [show ℓ + a = a + ℓ by ring] at h
    simp_rw [hfx]
    rw [h, Complex.real_smul]
    have : (ℓ : ℂ) ≠ 0 := by exact_mod_cast hℓ.ne'
    push_cast
    field_simp
  have hint : ∫ x in (0 : ℝ)..1, chebInterp n f (x : ℂ) =
      ∑ k ∈ range n, chebSample n f k * chebTInt k := by
    unfold chebInterp chebTInt
    rw [intervalIntegral.integral_finsetSum (f := fun k (x : ℝ) => chebSample n f k * (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (x : ℂ) - 1)) (fun k _ => (continuous_const.mul (hTc k)).intervalIntegrable _ _)]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [intervalIntegral.integral_const_mul]
  have hIc : Continuous (fun x : ℝ => chebInterp n f (x : ℂ)) := by
    unfold chebInterp
    exact continuous_finsetSum _ fun k _ => continuous_const.mul (hTc k)
  have hdiff : ‖(∫ x in (0 : ℝ)..1, f (x : ℂ)) - ∫ x in (0 : ℝ)..1, chebInterp n f (x : ℂ)‖ ≤
      12 * M * (1 / 2 : ℝ) ^ n := by
    rw [← intervalIntegral.integral_sub (hcont.intervalIntegrable _ _) (hIc.intervalIntegrable _ _)]
    have := intervalIntegral.norm_integral_le_of_norm_le_const (a := (0 : ℝ)) (b := 1)
      (f := fun x : ℝ => f (x : ℂ) - chebInterp n f (x : ℂ)) (C := 12 * M * (1 / 2 : ℝ) ^ n)
      (fun x hx => by
        rw [Set.uIoc_of_le zero_le_one] at hx
        exact chebInterp_error n hn f c M hM0 hc' happ x hx.1.le hx.2)
    simpa using this
  unfold panelQuad
  rw [hsub, ← hint, ← mul_sub, norm_mul, Complex.norm_real, Real.norm_of_nonneg hℓ.le]
  calc ℓ * _ ≤ ℓ * (12 * M * (1 / 2 : ℝ) ^ n) := mul_le_mul_of_nonneg_left hdiff hℓ.le
    _ = _ := by ring

theorem continuous_mordellNum (σ s : ℝ) : Continuous (mordellNum σ s) := by
  unfold mordellNum; fun_prop

/-- Composite panel quadrature on `[0,Y]` with `P` equal panels. -/
noncomputable def compQuad (σ s Y : ℝ) (P n : ℕ) : ℂ :=
  ∑ j ∈ range P, panelQuad σ s (j * (Y / P)) (Y / P) n

theorem compQuad_err (σ s Y : ℝ) (P n : ℕ) (hP : 0 < P) (hn : 0 < n) (hσ : 0 ≤ σ) (hs : 0 ≤ s)
    (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / P ≤ L0) :
    ‖(∫ y in (0 : ℝ)..Y, mordellNum σ s y) - compQuad σ s Y P n‖ ≤
      12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * s * (L0 * (9 / 8))) * (1 / 2 : ℝ) ^ n * Y := by
  set ℓ := Y / (P : ℝ) with hℓ
  have hPpos : (0 : ℝ) < P := by exact_mod_cast hP
  have hℓ0 : 0 < ℓ := div_pos hY hPpos
  have hsum : (∫ y in (0 : ℝ)..Y, mordellNum σ s y) =
      ∑ j ∈ range P, ∫ y in ((j : ℝ) * ℓ)..(((j : ℝ) * ℓ) + ℓ), mordellNum σ s y := by
    have := intervalIntegral.sum_integral_adjacent_intervals (a := fun j : ℕ => (j : ℝ) * ℓ)
      (f := mordellNum σ s) (μ := MeasureTheory.volume) (n := P)
      (fun k _ => (continuous_mordellNum σ s).intervalIntegrable _ _)
    simp only [Nat.cast_zero, zero_mul, Nat.cast_add, Nat.cast_one] at this
    have hPℓ : (P : ℝ) * ℓ = Y := by rw [hℓ]; field_simp
    rw [hPℓ] at this
    rw [← this]
    refine Finset.sum_congr rfl fun j _ => ?_
    congr 1; ring
  unfold compQuad
  rw [hsum, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  have hM : ∀ j ∈ range P, ‖(∫ y in ((j : ℝ) * ℓ)..(((j : ℝ) * ℓ) + ℓ), mordellNum σ s y) -
      panelQuad σ s (j * ℓ) ℓ n‖ ≤ 12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * s * (L0 * (9 / 8))) *
        (1 / 2 : ℝ) ^ n * ℓ := by
    intro j _
    refine (panelQuad_err σ s (j * ℓ) ℓ n hn hσ hs (by positivity) hℓ0).trans ?_
    have h1 : Real.exp (Real.pi * σ * (ℓ ^ 2 * (81 / 64)) + 2 * Real.pi * s * (ℓ * (9 / 8))) ≤
        Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * s * (L0 * (9 / 8))) := by
      apply Real.exp_le_exp.2
      have hℓ2 : ℓ ^ 2 ≤ L0 ^ 2 := by nlinarith
      have hpσ : 0 ≤ Real.pi * σ := by positivity
      have hps : 0 ≤ 2 * Real.pi * s := by positivity
      nlinarith [mul_le_mul_of_nonneg_left hℓ2 hpσ, mul_le_mul_of_nonneg_left hYP hps]
    have h2 : 0 ≤ (1 / 2 : ℝ) ^ n * ℓ := by positivity
    nlinarith [mul_le_mul_of_nonneg_right h1 h2]
  refine (Finset.sum_le_sum hM).trans ?_
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  have : (P : ℝ) * ℓ = Y := by rw [hℓ]; field_simp
  refine le_of_eq ?_
  calc (P : ℝ) * _ = 12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * s * (L0 * (9 / 8))) *
        (1 / 2 : ℝ) ^ n * ((P : ℝ) * ℓ) := by ring
    _ = _ := by rw [this]

end ThreeTen
end DirichletDivisor
