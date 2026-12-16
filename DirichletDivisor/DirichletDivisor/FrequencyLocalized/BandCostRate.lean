module
public import DirichletDivisor.BandWindowSum

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- The balance of the high bands: `Y ≤ N^{11/30}`, `H ≥ N^{1/15}` give `Y/H ≤ N^{3/10}`. -/
theorem high_band_rate (N Y H : ℝ) (hN : 1 ≤ N) (hY0 : 0 ≤ Y) (hY : Y ≤ N ^ (11 / 30 : ℝ))
    (hH : N ^ (1 / 15 : ℝ) ≤ H) : Y / H ≤ N ^ (3 / 10 : ℝ) := by
  have hN0 : 0 < N := by linarith
  have hp : 0 < N ^ (1 / 15 : ℝ) := Real.rpow_pos_of_pos hN0 _
  have hHpos : 0 < H := lt_of_lt_of_le hp hH
  have h1 : Y / H ≤ N ^ (11 / 30 : ℝ) / N ^ (1 / 15 : ℝ) := by
    calc Y / H ≤ Y / N ^ (1 / 15 : ℝ) := by
          exact div_le_div_of_nonneg_left hY0 hp hH
      _ ≤ N ^ (11 / 30 : ℝ) / N ^ (1 / 15 : ℝ) :=
          div_le_div_of_nonneg_right hY hp.le
  have h2 : N ^ (11 / 30 : ℝ) / N ^ (1 / 15 : ℝ) = N ^ (3 / 10 : ℝ) := by
    rw [← Real.rpow_sub hN0]
    norm_num
  rwa [h2] at h1

/-- **High-band cost.**  With `Y ≤ N^{11/30}`, `H ≥ N^{1/15}`, the total near-column window over
`J` dyadic bands is at most `4 c N^{3/10} + J`, `c = (A ln N / dilC)^2`. -/
theorem band_windows_total_le_rate (N Y H A : ℝ) (hN : 1 ≤ N) (hY0 : 0 ≤ Y)
    (hY : Y ≤ N ^ (11 / 30 : ℝ)) (hH : N ^ (1 / 15 : ℝ) ≤ H) (hA : 0 ≤ A) (J : ℕ) :
    ∑ j ∈ Finset.range J, ((window N (Y * nearThreshold (H * 2 ^ j) N A)).card : ℝ)
      ≤ 4 * (A * Real.log N / dilC) ^ 2 * N ^ (3 / 10 : ℝ) + J := by
  have hN0 : 0 < N := by linarith
  have hHpos : 0 < H :=
    lt_of_lt_of_le (Real.rpow_pos_of_pos hN0 _) hH
  have h1 := band_windows_total_le N Y H A hN hY0 hHpos hA J
  have h2 := high_band_rate N Y H hN hY0 hY hH
  have hc : 0 ≤ 4 * (A * Real.log N / dilC) ^ 2 := by positivity
  have h3 : 4 * (A * Real.log N / dilC) ^ 2 * Y / H
      ≤ 4 * (A * Real.log N / dilC) ^ 2 * N ^ (3 / 10 : ℝ) := by
    rw [mul_div_assoc]
    exact mul_le_mul_of_nonneg_left h2 hc
  linarith

end ThreeTen
end DirichletDivisor
