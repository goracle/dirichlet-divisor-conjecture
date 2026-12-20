module

public import DirichletDivisor.FrequencyLocalized.GaussianContourShift

@[expose] public section

set_option linter.style.whitespace false

/-!
# Small-`β` Taylor expansion of the quadratic phase (Hiary Lemma 5.5, small-`β` branch; WP C6)

For `0 ≤ 2πβ w² ≤ 1` the Gaussian factor `e(-β x²)` on `[0, w]` is replaced by its degree
`n - 1` Taylor polynomial.  The main terms are the linear-phase moments
`∫₀^w x^{2m} e(α x) dx`, which are the Airy-type pieces; the error is at most
`w (2πβ w²)^n (n+1)/(n! n)`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- **Small-`β` Taylor expansion.** -/
theorem quad_small_beta (α β w : ℝ) (n : ℕ) (hn : 0 < n) (hβ : 0 ≤ β) (hw : 0 ≤ w)
    (hz : 2 * Real.pi * β * w ^ 2 ≤ 1) :
    ‖(∫ x in (0 : ℝ)..w, quadPhase α β (x : ℂ)) -
        ∑ m ∈ Finset.range n,
          ((((-(2 * Real.pi * β) : ℝ) : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) *
            ∫ x in (0 : ℝ)..w, ((x : ℂ) ^ (2 * m)) *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * (x : ℂ)))‖ ≤
      w * ((2 * Real.pi * β * w ^ 2) ^ n * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) := by
  set c0 : ℂ := (((-(2 * Real.pi * β) : ℝ) : ℂ) * Complex.I) with hc0def
  set f : ℕ → ℝ → ℂ := fun m x =>
    (c0 ^ m / (m.factorial : ℂ)) *
      (((x : ℂ) ^ (2 * m)) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * (x : ℂ)))) with hfdef
  have hfc : ∀ m, Continuous (f m) := by
    intro m
    simp only [hfdef]
    fun_prop
  have hqc : Continuous fun x : ℝ => quadPhase α β (x : ℂ) :=
    (quadPhase_differentiable α β).continuous.comp Complex.continuous_ofReal
  -- rewrite the main term as the integral of the sum
  have hmain : ∑ m ∈ Finset.range n, (c0 ^ m / (m.factorial : ℂ)) *
        ∫ x in (0 : ℝ)..w, ((x : ℂ) ^ (2 * m)) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * (x : ℂ))) =
      ∫ x in (0 : ℝ)..w, ∑ m ∈ Finset.range n, f m x := by
    rw [interval_integral_sum_aux (Finset.range n) f hfc]
    refine Finset.sum_congr rfl fun m _ => ?_
    simp only [hfdef]
    rw [intervalIntegral.integral_const_mul]
  have hsumc := continuous_sum_aux (Finset.range n) f hfc
  rw [hmain, ← intervalIntegral.integral_sub (hqc.intervalIntegrable _ _)
    (hsumc.intervalIntegrable _ _)]
  -- pointwise bound
  have hc0n : ‖c0‖ = 2 * Real.pi * β := by
    rw [hc0def, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs,
      abs_neg, abs_of_nonneg (by positivity)]
  have hpt : ∀ x : ℝ, x ∈ Set.uIoc (0 : ℝ) w →
      ‖quadPhase α β (x : ℂ) - ∑ m ∈ Finset.range n, f m x‖ ≤
        (2 * Real.pi * β * w ^ 2) ^ n * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) := by
    intro x hx
    rw [Set.uIoc_of_le hw] at hx
    obtain ⟨hx0, hxw⟩ := hx
    set lin : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * (x : ℂ))) with hlin
    set z : ℂ := c0 * (x : ℂ) ^ 2 with hzdef
    have hq : quadPhase α β (x : ℂ) = lin * Complex.exp z := by
      unfold quadPhase
      rw [hlin, hzdef, hc0def, ← Complex.exp_add]
      congr 1
      push_cast
      ring
    have hfm : ∀ m, f m x = lin * (z ^ m / (m.factorial : ℂ)) := by
      intro m
      have hz' : z ^ m = c0 ^ m * (x : ℂ) ^ (2 * m) := by
        rw [hzdef, mul_pow, ← pow_mul]
      show c0 ^ m / (m.factorial : ℂ) * (((x : ℂ) ^ (2 * m)) * lin) =
        lin * (z ^ m / (m.factorial : ℂ))
      rw [hz']
      ring
    have hid : quadPhase α β (x : ℂ) - ∑ m ∈ Finset.range n, f m x =
        lin * (Complex.exp z - ∑ m ∈ Finset.range n, z ^ m / (m.factorial : ℂ)) := by
      rw [hq, mul_sub, Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl fun m _ => hfm m
    have hlinn : ‖lin‖ = 1 := by
      rw [hlin, Complex.norm_exp]
      simp [Complex.mul_re, Complex.mul_im]
    have hzn : ‖z‖ = 2 * Real.pi * β * x ^ 2 := by
      rw [hzdef, norm_mul, hc0n, norm_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs]
    have hpb : 0 ≤ 2 * Real.pi * β := by positivity
    have hx2 : x ^ 2 ≤ w ^ 2 := by nlinarith
    have hzle : ‖z‖ ≤ 1 := by
      rw [hzn]
      exact (mul_le_mul_of_nonneg_left hx2 hpb).trans hz
    have hbd := Complex.exp_bound hzle hn
    rw [hid, norm_mul, hlinn, one_mul]
    refine hbd.trans ?_
    have hK : 0 ≤ ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) := by positivity
    refine mul_le_mul_of_nonneg_right ?_ hK
    rw [hzn]
    apply pow_le_pow_left₀ (by positivity)
    exact mul_le_mul_of_nonneg_left hx2 hpb
  have := intervalIntegral.norm_integral_le_of_norm_le_const hpt
  rw [abs_of_nonneg (by linarith : (0 : ℝ) ≤ w - 0), sub_zero] at this
  linarith

end ThreeTen
end DirichletDivisor
