module

public import DirichletDivisor.ThreeTen.WindowNormalForm

set_option linter.style.whitespace false

@[expose] public section

/-!
# Two-sided size bounds for the global Morse coordinate `r`

`r` is the positive root of `t² - v t - 1 = 0`. This file proves the
reflection identity `r (-v) = (r v)⁻¹` and, from it, the uniform two-sided
comparison between `r v` and `1 + |v|`:

  `(1 + |v|)⁻¹ ≤ r v ≤ 1 + |v|`  for every `v : ℝ`.

This is the bridge needed to transfer a bound on derivatives of `G` stated
in the `ρ`-coordinate (in terms of `(1 + ρ)` and `ρ⁻¹`, as produced by
`GlobalSymbolRho.lean`) into a bound stated in terms of `(1 + |v|)` after
composing with `r`, via `RhoChain.lean`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Elementary fact: for positive reals, the larger one has the smaller
inverse. Proved directly from `a⁻¹ - b⁻¹ = (b - a) / (a * b) ≥ 0`, to avoid
depending on the exact name of the corresponding `order`-typeclass lemma. -/
theorem inv_le_inv_of_pos_le {a b : ℝ} (ha : 0 < a) (hab : a ≤ b) :
    b⁻¹ ≤ a⁻¹ := by
  have hb : 0 < b := lt_of_lt_of_le ha hab
  have key : a⁻¹ - b⁻¹ = (b - a) / (a * b) := by field_simp
  have hnn : 0 ≤ (b - a) / (a * b) := div_nonneg (by linarith) (by positivity)
  linarith [key ▸ hnn]

/-- A positive root of `t² - v t - 1 = 0` must be `r v`: the quadratic has
exactly one positive root, since its two roots have product `-1`. -/
theorem pos_root_unique (v a : ℝ) (ha : 0 < a) (heq : a ^ 2 - v * a - 1 = 0) :
    a = r v := by
  have h2a_nonneg : 0 ≤ 2 * a - v := by
    by_contra h
    push_neg at h
    have hmul : (2 * a - v) * a < 0 := mul_neg_of_neg_of_pos h ha
    nlinarith [heq, hmul, sq_nonneg a]
  have hsq : (2 * a - v) ^ 2 = v ^ 2 + 4 := by nlinarith [heq]
  have hsqrt_eq : Real.sqrt (v ^ 2 + 4) = 2 * a - v := by
    rw [← hsq]
    exact Real.sqrt_sq h2a_nonneg
  unfold r
  linarith [hsqrt_eq]

/-- Reflection identity: `r (-v) = (r v)⁻¹`. Both are positive roots of the
same quadratic `t² + v t - 1 = 0` (equivalently `t² - (-v) t - 1 = 0`),
which has a unique positive root by `pos_root_unique`. -/
theorem r_neg (v : ℝ) : r (-v) = (r v)⁻¹ := by
  have hr := r_pos v
  have hq := r_quadratic v
  have ha_pos : 0 < (r v)⁻¹ := inv_pos.mpr hr
  have ha_eq : (r v)⁻¹ ^ 2 - (-v) * (r v)⁻¹ - 1 = 0 := by
    have hr2ne : r v ≠ 0 := hr.ne'
    have step : (r v)⁻¹ ^ 2 - (-v) * (r v)⁻¹ - 1 =
        (1 + v * r v - (r v) ^ 2) / (r v) ^ 2 := by
      field_simp [hr2ne]
      ring
    rw [step]
    have hz : 1 + v * r v - (r v) ^ 2 = 0 := by linarith [hq]
    rw [hz]
    simp
  exact (pos_root_unique (-v) (r v)⁻¹ ha_pos ha_eq).symm

/-- Lower bound, valid for every real `v` (sharp for `v ≥ 0`): `r v ≥ 1 + v/2`. -/
theorem one_add_half_le_r (v : ℝ) : 1 + v / 2 ≤ r v := by
  have hs : Real.sqrt (v ^ 2 + 4) ^ 2 = v ^ 2 + 4 := Real.sq_sqrt (by positivity)
  have h2 : (2 : ℝ) ≤ Real.sqrt (v ^ 2 + 4) := by
    nlinarith [hs, Real.sqrt_nonneg (v ^ 2 + 4), sq_nonneg v]
  unfold r
  linarith

/-- Upper bound for `v ≥ 0`: `r v ≤ 1 + v`. -/
theorem r_le_one_add_of_nonneg (v : ℝ) (hv : 0 ≤ v) : r v ≤ 1 + v := by
  have hnonneg : 0 ≤ v + 2 := by linarith
  have hsq : (v ^ 2 + 4 : ℝ) ≤ (v + 2) ^ 2 := by nlinarith
  have h2 : Real.sqrt (v ^ 2 + 4) ≤ v + 2 :=
    (Real.sqrt_le_sqrt hsq).trans_eq (Real.sqrt_sq hnonneg)
  unfold r
  linarith

/-- `r v ≥ 1` for `v ≥ 0`. -/
theorem one_le_r_of_nonneg (v : ℝ) (hv : 0 ≤ v) : 1 ≤ r v := by
  nlinarith [one_add_half_le_r v]

/-- **Uniform upper bound.** `r v ≤ 1 + |v|` for every `v : ℝ`. -/
theorem r_le_one_add_abs (v : ℝ) : r v ≤ 1 + |v| := by
  by_cases hv : 0 ≤ v
  · rw [abs_of_nonneg hv]
    exact r_le_one_add_of_nonneg v hv
  · have hv' : v < 0 := not_le.mp hv
    have hu : (0:ℝ) ≤ -v := by linarith
    have habs : |v| = -v := abs_of_neg hv'
    have hrv : r v = (r (-v))⁻¹ := by simpa using r_neg (-v)
    have hlow : (0:ℝ) < 1 + (-v) / 2 := by linarith
    have hrw : 1 + (-v) / 2 ≤ r (-v) := one_add_half_le_r (-v)
    have step1 : (r (-v))⁻¹ ≤ (1 + (-v) / 2)⁻¹ := inv_le_inv_of_pos_le hlow hrw
    have step2 : (1 + (-v) / 2 : ℝ)⁻¹ ≤ 1 + (-v) := by
      rw [inv_eq_one_div, div_le_iff₀ hlow]
      nlinarith
    rw [habs, hrv]
    linarith [step1, step2]

/-- **Uniform lower bound.** `(1 + |v|)⁻¹ ≤ r v` for every `v : ℝ`. -/
theorem inv_one_add_abs_le_r (v : ℝ) : (1 + |v|)⁻¹ ≤ r v := by
  by_cases hv : 0 ≤ v
  · rw [abs_of_nonneg hv]
    have h1v : (0:ℝ) < 1 + v := by linarith
    have hrv1 : 1 ≤ r v := one_le_r_of_nonneg v hv
    have hinv1 : (1 + v)⁻¹ ≤ 1 := by
      rw [inv_eq_one_div, div_le_iff₀ h1v]
      nlinarith
    linarith
  · have hv' : v < 0 := not_le.mp hv
    have hu : (0:ℝ) ≤ -v := by linarith
    have habs : |v| = -v := abs_of_neg hv'
    have hrv : r v = (r (-v))⁻¹ := by simpa using r_neg (-v)
    have hrw_pos : 0 < r (-v) := r_pos (-v)
    have hupper : r (-v) ≤ 1 + (-v) := r_le_one_add_of_nonneg (-v) hu
    rw [habs, hrv]
    exact inv_le_inv_of_pos_le hrw_pos hupper


/-- If the Morse coordinate is on the small side, then it is bounded by
the reciprocal physical scale: rho * (1 + |v|) ≤ 2. -/
theorem r_mul_one_add_abs_le_two_of_le_one (v : ℝ) (hρ : r v ≤ 1) :
    r v * (1 + |v|) ≤ 2 := by
  have hρpos := r_pos v
  have hq := r_quadratic v
  have hv : v ≤ 0 := by
    by_contra h
    have hvpos : 0 < v := lt_of_not_ge h
    have hprod : 0 < v * r v := mul_pos hvpos hρpos
    nlinarith
  rw [abs_of_nonpos hv]
  nlinarith

/-- Small-side comparison in the form used to transfer the pointwise
rho-envelope to the v-variable. -/
theorem r_le_two_div_one_add_abs_of_le_one (v : ℝ) (hρ : r v ≤ 1) :
    r v ≤ 2 / (1 + |v|) := by
  have hprod := r_mul_one_add_abs_le_two_of_le_one v hρ
  have hden : 0 < 1 + |v| := by positivity
  exact (le_div_iff₀ hden).2 hprod

/-- If the Morse coordinate is on the large side, then
1 + |v| ≤ 2 rho. -/
theorem one_add_abs_le_two_mul_r_of_one_le (v : ℝ) (hρ : 1 ≤ r v) :
    1 + |v| ≤ 2 * r v := by
  have hρpos := r_pos v
  have hq := r_quadratic v
  have hv : 0 ≤ v := by
    by_contra h
    have hvneg : v < 0 := lt_of_not_ge h
    have hprod : 0 < -v * r v := mul_pos (neg_pos.mpr hvneg) hρpos
    nlinarith
  have hdiv : v = (r v ^ 2 - 1) / r v := by
    apply (eq_div_iff hρpos.ne').2
    nlinarith
  have hvle : v ≤ r v := by
    rw [hdiv]
    apply (div_le_iff₀ hρpos).2
    nlinarith
  rw [abs_of_nonneg hv]
  linarith

/-- Large-side comparison in reciprocal form. -/
theorem inv_r_le_two_div_one_add_abs_of_one_le (v : ℝ) (hρ : 1 ≤ r v) :
    (r v)⁻¹ ≤ 2 / (1 + |v|) := by
  have h := one_add_abs_le_two_mul_r_of_one_le v hρ
  have hden : 0 < 1 + |v| := by positivity
  have hcross : (r v)⁻¹ * (1 + |v|) ≤ 2 := by
    have hmul := mul_le_mul_of_nonneg_right h
      (inv_nonneg.mpr (r_pos v).le)
    have hcancel : (2 * r v) * (r v)⁻¹ = 2 := by
      field_simp [(r_pos v).ne']
    nlinarith
  exact (le_div_iff₀ hden).2 hcross

end ThreeTen
end DirichletDivisor
