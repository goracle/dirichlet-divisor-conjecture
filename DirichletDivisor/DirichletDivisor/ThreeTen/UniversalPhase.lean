module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

/-!
# The B-process phase is universal after rescaling

On a row the phase is `F(x) = −c/x − νx` (`c = nN`, Poisson frequency `ν ≥ 1`), with saddle
`x₀ = √(c/ν)` and `λ = √(cν)`.  Put `x = x₀(1 + δz)`.  Then exactly
(`Fphase_rescale`)

  `F(x₀(1 + δz)) = −2λ − λδ² · z²/(1 + δz)`,

so after removing the constant `e(−2λ)`, the integral has phase `ω f̂(z)` with
`ω = 2πλδ²` and the **parameter-free shape** `f̂(z) = −z²/(1 + δz)`.  For
`0 ≤ δ ≤ 1/4`, `|z| ≤ 2`:

* `hasDerivAt_fhat` : `f̂'(z) = −z(2 + δz)/(1 + δz)²`, so `f̂'(0) = 0`;
* `fhat_nondeg`     : `|z| ≤ (3/2) |f̂'(z)|`, which is Hörmander's uniformity condition with
  `B = 3/2`, uniformly in `n, N, ν, δ`.

So Hörmander's constant `C` (`HormanderSP`) is one constant for all rows.  `δ` is the
window scale in units of `x₀`; the window gain is `ω = 2πλδ²` (`= π(δ/g)²` with
`g = (x₀√κ)^{-1}`, see `3-10_stationary_phase_order.md` §2).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The row phase `F(x) = −c/x − νx`. -/
noncomputable def Fphase (c ν x : ℝ) : ℝ := -c / x - ν * x

/-- The universal rescaled shape `f̂(z) = −z²/(1 + δz)`. -/
noncomputable def fhat (δ z : ℝ) : ℝ := -(z * z) / (1 + δ * z)

theorem saddle_x0_lam (c ν : ℝ) (hc : 0 < c) (hν : 0 < ν) :
    Real.sqrt (c / ν) * Real.sqrt (c * ν) = c ∧ ν * Real.sqrt (c / ν) = Real.sqrt (c * ν) := by
  have hcν : 0 ≤ c / ν := (div_pos hc hν).le
  have hν0 : ν ≠ 0 := hν.ne'
  constructor
  · rw [← Real.sqrt_mul hcν, show c / ν * (c * ν) = c ^ 2 by field_simp, Real.sqrt_sq hc.le]
  · rw [show ν * Real.sqrt (c / ν) = Real.sqrt (ν ^ 2) * Real.sqrt (c / ν) by
        rw [Real.sqrt_sq hν.le]]
    rw [← Real.sqrt_mul (sq_nonneg ν), show ν ^ 2 * (c / ν) = c * ν by field_simp]

/-- **Universal rescaling of the phase.** -/
theorem Fphase_rescale (c ν δ z : ℝ) (hc : 0 < c) (hν : 0 < ν) (hz : 1 + δ * z ≠ 0) :
    Fphase c ν (Real.sqrt (c / ν) * (1 + δ * z))
      = -2 * Real.sqrt (c * ν) - Real.sqrt (c * ν) * δ ^ 2 * (z ^ 2 / (1 + δ * z)) := by
  obtain ⟨h1, h2⟩ := saddle_x0_lam c ν hc hν
  set x0 := Real.sqrt (c / ν) with hx0
  set lam := Real.sqrt (c * ν) with hlam
  have hx0pos : 0 < x0 := Real.sqrt_pos.mpr (div_pos hc hν)
  have hx0ne : x0 ≠ 0 := hx0pos.ne'
  have hcx : c = x0 * lam := h1.symm
  have hνx : ν = lam / x0 := by
    field_simp
    linarith [h2]
  unfold Fphase
  rw [hcx, hνx]
  field_simp
  ring

/-- `f̂'(z) = −z(2 + δz)/(1 + δz)²`. -/
theorem hasDerivAt_fhat (δ z : ℝ) (hz : 1 + δ * z ≠ 0) :
    HasDerivAt (fhat δ) (-(z * (2 + δ * z)) / (1 + δ * z) ^ 2) z := by
  have hn : HasDerivAt (fun y : ℝ => -(y * y)) (-(1 * z + z * 1)) z :=
    ((hasDerivAt_id' z).mul (hasDerivAt_id' z)).neg
  have hd : HasDerivAt (fun y : ℝ => 1 + δ * y) (δ * 1) z :=
    ((hasDerivAt_id' z).const_mul δ).const_add 1
  have h := hn.div hd hz
  unfold fhat
  convert h using 1
  all_goals first
    | rfl
    | ring
    | (simp only [Pi.neg_apply, Pi.mul_apply, Pi.div_apply]; ring)
    | (funext s; simp only [Pi.neg_apply, Pi.mul_apply, Pi.div_apply])

theorem fhat_zero (δ : ℝ) : fhat δ 0 = 0 := by
  simp [fhat]

/-- **Uniform nondegeneracy.**  For `0 ≤ δ ≤ 1/4`, `|z| ≤ 2`: `|z| ≤ (3/2)|f̂'(z)|`. -/
theorem fhat_nondeg (δ z : ℝ) (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1 / 4) (hz : |z| ≤ 2) :
    |z| ≤ 3 / 2 * |-(z * (2 + δ * z)) / (1 + δ * z) ^ 2| := by
  have hz' := abs_le.mp hz
  have hdz1 : -(1 / 2) ≤ δ * z := by
    nlinarith [mul_nonneg hδ0 (by linarith [hz'.1] : (0 : ℝ) ≤ z + 2)]
  have hdz2 : δ * z ≤ 1 / 2 := by
    nlinarith [mul_nonneg hδ0 (by linarith [hz'.2] : (0 : ℝ) ≤ 2 - z)]
  have hD0 : 0 < (1 + δ * z) ^ 2 := pow_pos (by linarith) 2
  have hD : (1 + δ * z) ^ 2 ≤ 9 / 4 := by
    nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ 3 / 2 - (1 + δ * z))
      (by linarith : (0 : ℝ) ≤ 3 / 2 + (1 + δ * z))]
  have hT : 3 / 2 ≤ 2 + δ * z := by linarith
  rw [abs_div, abs_neg, abs_mul, abs_of_pos hD0, abs_of_pos (by linarith : (0 : ℝ) < 2 + δ * z)]
  rw [show 3 / 2 * (|z| * (2 + δ * z) / (1 + δ * z) ^ 2)
      = (3 / 2 * |z| * (2 + δ * z)) / (1 + δ * z) ^ 2 by ring, le_div_iff₀ hD0]
  have ha := abs_nonneg z
  calc |z| * (1 + δ * z) ^ 2 ≤ |z| * (9 / 4) := mul_le_mul_of_nonneg_left hD ha
    _ = 3 / 2 * |z| * (3 / 2) := by ring
    _ ≤ 3 / 2 * |z| * (2 + δ * z) := mul_le_mul_of_nonneg_left hT (by positivity)

end ThreeTen
end DirichletDivisor
