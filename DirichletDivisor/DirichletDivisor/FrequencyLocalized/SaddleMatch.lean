import DirichletDivisor.FrequencyLocalized.SaddleAlg
import DirichletDivisor.FrequencyLocalized.CubicSaddleTotal

/-!
# WP9(a): matching the recentred integrand to the Lemma 5.5 evaluator (Hiary (4.32)–(4.39))

`h_k(z) = c z³ − β z²` with `β = 1/(4α₂) − 3 c y_k`, and `(y_k+z)^j` expands binomially, so
`∫ (y_k+z)^j e(h_k(z)) dz = Σ_i C(j,i) y_k^{j−i} ∫ saddleIntegrand i c β z dz`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory intervalIntegral

/-- The quadratic coefficient of the recentred cubic. -/
noncomputable def saddleBeta (c a2 y0 : ℝ) : ℝ := 1 / (4 * a2) - 3 * c * y0

theorem saddleH_eq (c a2 y0 z : ℝ) :
    saddleH c a2 y0 z = c * z ^ 3 - saddleBeta c a2 y0 * z ^ 2 := by
  unfold saddleH saddleBeta; ring

theorem saddle_integrand_eq (c a2 y0 : ℝ) (j : ℕ) (z : ℝ) :
    ((y0 + z : ℝ) : ℂ) ^ j * Complex.exp (2 * Real.pi * Complex.I * (saddleH c a2 y0 z : ℂ)) =
      ∑ i ∈ Finset.range (j + 1), ((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i) *
        saddleIntegrand i c (saddleBeta c a2 y0) (z : ℂ) := by
  unfold saddleIntegrand
  rw [saddleH_eq]
  push_cast
  rw [add_comm (y0 : ℂ) z, add_pow, Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring_nf

/-- At the saddle point, `β = √(1 − 24 c α₂ u) / (4 α₂)`. -/
theorem saddleBeta_at_saddle (c a2 u : ℝ) (hc : c ≠ 0) (ha : a2 ≠ 0) :
    saddleBeta c a2 (saddleY c a2 u) = Real.sqrt (1 - 24 * c * a2 * u) / (4 * a2) := by
  unfold saddleBeta saddleY
  field_simp
  ring

theorem saddleBeta_pos (c a2 u : ℝ) (hc : c ≠ 0) (ha : 0 < a2) (h : 24 * c * a2 * u < 1) :
    0 < saddleBeta c a2 (saddleY c a2 u) := by
  rw [saddleBeta_at_saddle c a2 u hc ha.ne']
  have : 0 < 1 - 24 * c * a2 * u := by linarith
  positivity

theorem saddleBeta_neg (c a2 u : ℝ) (hc : c ≠ 0) (ha : a2 < 0) (h : 24 * c * a2 * u < 1) :
    saddleBeta c a2 (saddleY c a2 u) < 0 := by
  rw [saddleBeta_at_saddle c a2 u hc ha.ne]
  have : 0 < 1 - 24 * c * a2 * u := by linarith
  have := Real.sqrt_pos.2 this
  exact div_neg_of_pos_of_neg this (by linarith)

/-- Size window for the evaluator hypothesis `|c| R ≤ β/3`: with `|t| ≤ 1/2` and `a2>0`,
`β ≥ 1/(4√2 a2)·…`; here the clean statement `β ≥ (1/4)/(a2·√2)`-free form `β ≥ 1/(8 a2)`. -/
theorem saddleBeta_ge (c a2 u : ℝ) (hc : c ≠ 0) (ha : 0 < a2) (h : |24 * c * a2 * u| ≤ 1 / 2) :
    1 / (8 * a2) ≤ saddleBeta c a2 (saddleY c a2 u) := by
  rw [saddleBeta_at_saddle c a2 u hc ha.ne']
  have h1 := (abs_le.1 h).2
  have h0 : (1 / 2 : ℝ) ≤ 1 - 24 * c * a2 * u := by linarith
  have hs : (1 / 2 : ℝ) ≤ Real.sqrt (1 - 24 * c * a2 * u) := by
    rw [show (1 / 2 : ℝ) = Real.sqrt (1 / 4) by
      rw [show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num]; exact (Real.sqrt_sq (by norm_num)).symm]
    exact Real.sqrt_le_sqrt (by linarith)
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith

end ThreeTen
end DirichletDivisor
