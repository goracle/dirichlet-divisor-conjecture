module

public import DirichletDivisor.FrequencyLocalized.AiryLinearMoments

@[expose] public section

set_option linter.style.whitespace false

/-!
# Well-conditioned linear moments for a small linear coefficient

`linMomZ` evaluates `∫ t^k e^{zt}` by an integration-by-parts recursion that divides by `z` at every
step, so it loses `|z|^{-k}` digits when `|z|` is small.  On a piece where `‖z‖ M ≤ 1` (`M` a bound
for `|t|`) the exponential is instead expanded in powers of `z`, leaving only the power moments
`powMom` and no division by `z`:

`linMomTaylor z a b k n = ∑_{q<n} z^q/q! · powMom (k+q) a b`,
`‖∫_a^b t^k e^{zt} - linMomTaylor z a b k n‖ ≤ M^k (n+1)/(n! n) |b-a|`.

The two routines together cover every piece: `‖z‖ h ≤ 1` uses this one, `‖z‖ h ≥ 1` keeps the
recursion, whose loss is then bounded.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

noncomputable def powMom (a b : ℝ) (k : ℕ) : ℂ :=
  ((b : ℂ) ^ (k + 1) - (a : ℂ) ^ (k + 1)) / ((k + 1 : ℕ) : ℂ)

theorem powMom_integral (a b : ℝ) (k : ℕ) :
    ∫ t in a..b, (t : ℂ) ^ k = powMom a b k := by
  have h := airyLinMom_integral 0 a b k
  have hz : airyLinZ (0 : ℝ) = 0 := by simp [airyLinZ]
  rw [hz] at h
  simp only [zero_mul, Complex.exp_zero, mul_one] at h
  rw [h]
  simp only [airyLinMom, if_pos rfl, powMom]

noncomputable def linMomTaylor (z : ℂ) (a b : ℝ) (k n : ℕ) : ℂ :=
  ∑ q ∈ Finset.range n, (z ^ q / (q.factorial : ℂ)) * powMom a b (k + q)

theorem linMomTaylor_err (z : ℂ) (a b M : ℝ) (k n : ℕ) (hn : 0 < n) (hab : a ≤ b)
    (hM : ∀ t ∈ Set.Icc a b, |t| ≤ M) (hzM : ‖z‖ * M ≤ 1) :
    ‖(∫ t in a..b, (t : ℂ) ^ k * Complex.exp (z * (t : ℂ))) - linMomTaylor z a b k n‖ ≤
      (M ^ k * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) * |b - a| := by
  have hM0 : 0 ≤ M := by
    have := hM a ⟨le_refl a, hab⟩
    exact (abs_nonneg a).trans this
  have hterm : ∀ q : ℕ, Continuous fun t : ℝ => (z ^ q / (q.factorial : ℂ)) * (t : ℂ) ^ (k + q) :=
    fun q => continuous_const.mul (Complex.continuous_ofReal.pow (k + q))
  have hsum : linMomTaylor z a b k n =
      ∫ t in a..b, ∑ q ∈ Finset.range n, (z ^ q / (q.factorial : ℂ)) * (t : ℂ) ^ (k + q) := by
    have hint : ∀ q ∈ Finset.range n, IntervalIntegrable
        (fun t : ℝ => (z ^ q / (q.factorial : ℂ)) * (t : ℂ) ^ (k + q)) MeasureTheory.volume a b :=
      fun q _ => (hterm q).intervalIntegrable a b
    rw [intervalIntegral.integral_finsetSum hint]
    unfold linMomTaylor
    refine Finset.sum_congr rfl (fun q _ => ?_)
    rw [intervalIntegral.integral_const_mul, powMom_integral]
  have hI1 : IntervalIntegrable (fun t : ℝ => (t : ℂ) ^ k * Complex.exp (z * (t : ℂ)))
      MeasureTheory.volume a b := (linTerm_cont z k).intervalIntegrable a b
  have hI2 : IntervalIntegrable (fun t : ℝ => ∑ q ∈ Finset.range n,
      (z ^ q / (q.factorial : ℂ)) * (t : ℂ) ^ (k + q)) MeasureTheory.volume a b :=
    (continuous_finsetSum _ (fun q _ => hterm q)).intervalIntegrable a b
  rw [hsum, ← intervalIntegral.integral_sub hI1 hI2]
  refine intervalIntegral.norm_integral_le_of_norm_le_const ?_
  intro t ht
  rw [Set.uIoc_of_le hab] at ht
  have htI : t ∈ Set.Icc a b := ⟨ht.1.le, ht.2⟩
  have hpt : (t : ℂ) ^ k * Complex.exp (z * (t : ℂ)) -
      ∑ q ∈ Finset.range n, (z ^ q / (q.factorial : ℂ)) * (t : ℂ) ^ (k + q) =
      (t : ℂ) ^ k * (Complex.exp (z * (t : ℂ)) -
        ∑ q ∈ Finset.range n, (z * (t : ℂ)) ^ q / (q.factorial : ℂ)) := by
    rw [mul_sub, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl (fun q _ => ?_)
    rw [mul_pow, pow_add]
    ring
  have hzt : ‖z * (t : ℂ)‖ ≤ 1 := by
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]
    calc ‖z‖ * |t| ≤ ‖z‖ * M := mul_le_mul_of_nonneg_left (hM t htI) (norm_nonneg z)
      _ ≤ 1 := hzM
  have hexp := Complex.exp_bound hzt hn
  have hpow : ‖z * (t : ℂ)‖ ^ n ≤ 1 := pow_le_one₀ (norm_nonneg _) hzt
  have hC0 : 0 ≤ ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) := by positivity
  rw [hpt, norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs]
  calc |t| ^ k * ‖Complex.exp (z * (t : ℂ)) -
        ∑ q ∈ Finset.range n, (z * (t : ℂ)) ^ q / (q.factorial : ℂ)‖
      ≤ M ^ k * (1 * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) :=
        mul_le_mul (pow_le_pow_left₀ (abs_nonneg t) (hM t htI) k)
          (hexp.trans (mul_le_mul_of_nonneg_right hpow hC0)) (norm_nonneg _) (by positivity)
    _ = M ^ k * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) := by rw [one_mul]

/-- The two routines side by side: `linMomSel` is well conditioned on every piece. -/
noncomputable def linMomSel (η3 : ℝ) (a b M : ℝ) (k n : ℕ) : ℂ :=
  if 2 * Real.pi * |η3| * M ≤ 1 then linMomTaylor (airyLinZ η3) a b k n
  else airyLinMom η3 a b k

theorem airyLinZ_norm (η3 : ℝ) : ‖airyLinZ η3‖ = 2 * Real.pi * |η3| := by
  unfold airyLinZ
  have h : 2 * (Real.pi : ℂ) * Complex.I * (η3 : ℂ) = ((2 * Real.pi * η3 : ℝ) : ℂ) * Complex.I := by
    push_cast; ring
  rw [h, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs, abs_mul,
    abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * Real.pi)]

theorem linMomSel_err (η3 a b M : ℝ) (k n : ℕ) (hn : 0 < n) (hab : a ≤ b)
    (hM : ∀ t ∈ Set.Icc a b, |t| ≤ M) :
    ‖(∫ t in a..b, (t : ℂ) ^ k * Complex.exp (airyLinZ η3 * (t : ℂ))) -
        linMomSel η3 a b M k n‖ ≤
      (M ^ k * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) * |b - a| := by
  unfold linMomSel
  by_cases hsel : 2 * Real.pi * |η3| * M ≤ 1
  · rw [if_pos hsel]
    exact linMomTaylor_err (airyLinZ η3) a b M k n hn hab hM (by rw [airyLinZ_norm]; exact hsel)
  · rw [if_neg hsel, airyLinMom_integral]
    simp only [sub_self, norm_zero]
    have hM0 : 0 ≤ M := by
      have := hM a ⟨le_refl a, hab⟩
      exact (abs_nonneg a).trans this
    positivity

end ThreeTen
end DirichletDivisor
