import Mathlib

/-!
# WP9(a): algebra of the saddle points (Hiary 0711.5005, §4.3, (4.28)–(4.34))

After the `x`-integral is done exactly (Fresnel formula (4.29)), each term `k` of the quadratic sum
contributes `∫ y^j e(f_k(y)) dy` with
`f_k(y) = c y³ − y²/(4α₂) + u y/(2α₂) − u²/(4α₂)`, `u = αk − α₁`.
Here: the saddle point `y_k` (4.30), `f_k'(y_k) = 0`, the closed form of `f_k(y_k)` (4.34), and the
shifted cubic `f_k(y_k + z) = f_k(y_k) + c z³ + (3c y_k − 1/(4α₂)) z²` (4.32)–(4.33).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `f_k(y)` of (4.28) with `u = α k − α₁`. -/
noncomputable def saddleF (c a2 u y : ℝ) : ℝ :=
  c * y ^ 3 - y ^ 2 / (4 * a2) + u / (2 * a2) * y - u ^ 2 / (4 * a2)

/-- The saddle point (4.30): `y_k = (1 − √(1 − 24 c α₂ u)) / (12 c α₂)`. -/
noncomputable def saddleY (c a2 u : ℝ) : ℝ := (1 - Real.sqrt (1 - 24 * c * a2 * u)) / (12 * c * a2)

/-- The shifted cubic `h_k(z) = c z³ + (3 c y_k − 1/(4α₂)) z²` of (4.33). -/
noncomputable def saddleH (c a2 yk z : ℝ) : ℝ := c * z ^ 3 + (3 * c * yk - 1 / (4 * a2)) * z ^ 2

theorem saddleY_deriv (c a2 u : ℝ) (hc : c ≠ 0) (ha : a2 ≠ 0) (h : 0 ≤ 1 - 24 * c * a2 * u) :
    3 * c * saddleY c a2 u ^ 2 - saddleY c a2 u / (2 * a2) + u / (2 * a2) = 0 := by
  unfold saddleY
  have hs := Real.sq_sqrt h
  set s := Real.sqrt (1 - 24 * c * a2 * u)
  field_simp
  nlinarith [hs]

/-- Closed form of `f_k(y_k)` (4.34). -/
theorem saddleF_at_saddle (c a2 u : ℝ) (hc : c ≠ 0) (ha : a2 ≠ 0) (h : 0 ≤ 1 - 24 * c * a2 * u) :
    saddleF c a2 u (saddleY c a2 u) =
      ((1 - 24 * c * a2 * u) * Real.sqrt (1 - 24 * c * a2 * u) - 1 + 36 * c * a2 * u
        - 216 * c ^ 2 * a2 ^ 2 * u ^ 2) / (864 * c ^ 2 * a2 ^ 3) := by
  unfold saddleF saddleY
  have hs := Real.sq_sqrt h
  set s := Real.sqrt (1 - 24 * c * a2 * u)
  clear_value s
  have hu' : u = (1 - s ^ 2) / (24 * c * a2) := by field_simp; linarith
  subst hu'
  field_simp
  ring

/-- Shift identity at any critical point of `f_k`. -/
theorem saddleF_shift (c a2 u y0 z : ℝ) (ha : a2 ≠ 0)
    (hd : 3 * c * y0 ^ 2 - y0 / (2 * a2) + u / (2 * a2) = 0) :
    saddleF c a2 u (y0 + z) = saddleF c a2 u y0 + saddleH c a2 y0 z := by
  unfold saddleF saddleH
  have : u = y0 - 6 * c * a2 * y0 ^ 2 := by field_simp at hd; linarith
  subst this
  field_simp
  ring

open MeasureTheory intervalIntegral in
/-- **Recentring at the saddle** (4.32): `∫_0^N y^j e(f_k(y)) dy
= e(f_k(y_k)) ∫_{-y_k}^{N-y_k} (y_k+z)^j e(h_k(z)) dz`. -/
theorem saddle_recentre (c a2 u y0 N : ℝ) (j : ℕ) (ha : a2 ≠ 0)
    (hd : 3 * c * y0 ^ 2 - y0 / (2 * a2) + u / (2 * a2) = 0) :
    (∫ y in (0 : ℝ)..N, (y : ℂ) ^ j * Complex.exp (2 * Real.pi * Complex.I * (saddleF c a2 u y : ℂ))) =
      Complex.exp (2 * Real.pi * Complex.I * (saddleF c a2 u y0 : ℂ)) *
        ∫ z in (-y0 : ℝ)..(N - y0), ((y0 + z : ℝ) : ℂ) ^ j *
          Complex.exp (2 * Real.pi * Complex.I * (saddleH c a2 y0 z : ℂ)) := by
  have h := intervalIntegral.integral_comp_add_left
    (fun y : ℝ => (y : ℂ) ^ j * Complex.exp (2 * Real.pi * Complex.I * (saddleF c a2 u y : ℂ))) y0
    (a := -y0) (b := N - y0)
  have e1 : y0 + -y0 = 0 := by ring
  have e2 : y0 + (N - y0) = N := by ring
  rw [e1, e2] at h
  rw [← h, ← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_congr fun z _ => ?_
  rw [saddleF_shift c a2 u y0 z ha hd]
  push_cast
  rw [mul_add, Complex.exp_add]
  ring

end ThreeTen
end DirichletDivisor
