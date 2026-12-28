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

end ThreeTen
end DirichletDivisor
