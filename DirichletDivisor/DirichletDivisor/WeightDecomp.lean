import DirichletDivisor.FrequencyLocalized.CubicGeneralWeight
import DirichletDivisor.BandPartitionSmooth

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

theorem rpow_neg_two_eq (t : ℝ) (ht : 0 ≤ t) : t ^ (-2 : ℝ) = 1 / t ^ 2 := by
  rw [show (-2 : ℝ) = -(2 : ℝ) by norm_num, Real.rpow_neg ht, Real.rpow_two, one_div]

/-- **The weight decomposition.**  For `1 ≤ h ≤ H 2^J`,
`Θ(h/H)/h² + Σ_{j<J} ψ(h/(H 2^j)) h⁻² = 1/h²`. -/
theorem weight_decomp (H : ℝ) (hH : 0 < H) (J : ℕ) (h : ℕ) (hJ : (h : ℝ) ≤ H * 2 ^ J) :
    middleWeight H h + ∑ j ∈ Finset.range J, partWeight (H * 2 ^ j) (h : ℝ)
      = 1 / (h : ℝ) ^ 2 := by
  have hpart := thetaBand_partition (h : ℝ) H hH J hJ
  have hneg := rpow_neg_two_eq (h : ℝ) (Nat.cast_nonneg h)
  have hsum : ∑ j ∈ Finset.range J, partWeight (H * 2 ^ j) (h : ℝ)
      = (1 - thetaCut ((h : ℝ) / H)) * (1 / (h : ℝ) ^ 2) := by
    unfold partWeight
    rw [← Finset.sum_mul, hpart, hneg]
  rw [hsum]
  unfold middleWeight
  ring

/-- **Sum form.**  For any `f`, and `Hmax ≤ H 2^J`,
`Σ_{h ≤ Hmax} f(h)/h² = Σ_{h} Θ(h/H) f(h)/h² + Σ_{j<J} Σ_{h} ψ(h/(H2^j)) f(h)/h²`. -/
theorem weighted_sum_decomp (H : ℝ) (hH : 0 < H) (J : ℕ) (Hmax : ℕ)
    (hJ : (Hmax : ℝ) ≤ H * 2 ^ J) (f : ℕ → ℝ) :
    ∑ h ∈ Finset.Icc 1 Hmax, (1 / (h : ℝ) ^ 2) * f h
      = ∑ h ∈ Finset.Icc 1 Hmax, middleWeight H h * f h
        + ∑ j ∈ Finset.range J, ∑ h ∈ Finset.Icc 1 Hmax, partWeight (H * 2 ^ j) (h : ℝ) * f h := by
  have hpt : ∀ h ∈ Finset.Icc 1 Hmax, (1 / (h : ℝ) ^ 2) * f h
      = middleWeight H h * f h + ∑ j ∈ Finset.range J, partWeight (H * 2 ^ j) (h : ℝ) * f h := by
    intro h hh
    have hle : (h : ℝ) ≤ H * 2 ^ J := by
      have : h ≤ Hmax := (Finset.mem_Icc.1 hh).2
      exact le_trans (by exact_mod_cast this) hJ
    rw [← weight_decomp H hH J h hle, add_mul, Finset.sum_mul]
  rw [Finset.sum_congr rfl hpt, Finset.sum_add_distrib, Finset.sum_comm]

end ThreeTen
end DirichletDivisor
