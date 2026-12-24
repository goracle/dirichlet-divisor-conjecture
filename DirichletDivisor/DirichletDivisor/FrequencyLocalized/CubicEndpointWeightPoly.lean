module

public import DirichletDivisor.FrequencyLocalized.CubicEndpointWeightBound
public import DirichletDivisor.FrequencyLocalized.CubicEMRemainder

@[expose] public section

set_option linter.style.whitespace false

/-!
# The endpoint weight in Hiary's range (WP C9, part 5)

Combining `cubicEndpointsWeight_le` with `|B_{2s}/(2s)!| ≤ 1` and the product bound
`cubicPXProd_le_pow` gives, for `1 ≤ K`, `|c| K² ≤ 1`:

  `cubicEndpointsWeight K j M c ≤ 1 + 4 M² · (32 + 4M + j)^{2M}`.

Note this is `exp(O(M log (M + j)))`, not polylogarithmic in `N` when `M ≍ log N`.  That is harmless:
the table precision is `η = ε / weight`, so the cost sees only `log(1/η) = log(1/ε) + O(M log(M+j))`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset
open scoped Nat

/-- `|B_{2s} / (2s)!| ≤ 1` for `s ≥ 1` (indeed `≤ 4/(2π)^{2s}`). -/
theorem abs_bernoulli_div_factorial_le_one (s : ℕ) (hs : 1 ≤ s) :
    |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| ≤ 1 := by
  have h := abs_bernoulliFun_le (k := 2 * s) (by omega) (x := 0) ⟨le_rfl, zero_le_one⟩
  rw [bernoulliFun_eval_zero] at h
  have hf : (0 : ℝ) < ((2 * s)! : ℝ) := by exact_mod_cast Nat.factorial_pos _
  have hpi : (6 : ℝ) ≤ 2 * Real.pi := by linarith [Real.pi_gt_three]
  have hp : (36 : ℝ) ≤ (2 * Real.pi) ^ (2 * s) := by
    calc (36 : ℝ) = 6 ^ 2 := by norm_num
      _ ≤ 6 ^ (2 * s) := pow_le_pow_right₀ (by norm_num) (by omega)
      _ ≤ (2 * Real.pi) ^ (2 * s) := pow_le_pow_left₀ (by norm_num) hpi _
  have hp0 : (0 : ℝ) < (2 * Real.pi) ^ (2 * s) := by linarith
  rw [abs_div, abs_of_pos hf, div_le_one hf]
  refine h.trans ?_
  rw [div_le_iff₀ hp0]
  nlinarith

/-- **The endpoint weight in Hiary's range.** -/
theorem cubicEndpointsWeight_le_poly (K j M : ℕ) (hK : 1 ≤ K) (c : ℝ)
    (hc : |c| * (K : ℝ) ^ 2 ≤ 1) :
    cubicEndpointsWeight K j M c ≤
      1 + 4 * (M : ℝ) ^ 2 * ((32 : ℝ) + 4 * M + j) ^ (2 * M) := by
  refine (cubicEndpointsWeight_le K j M (by omega) c).trans ?_
  set B : ℝ := (32 : ℝ) + 4 * M + j with hB
  have hB1 : (1 : ℝ) ≤ B := by
    have : (0 : ℝ) ≤ M := Nat.cast_nonneg M
    have : (0 : ℝ) ≤ j := Nat.cast_nonneg j
    rw [hB]; linarith
  have hterm : ∀ s ∈ Ico 1 M,
      |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| * (4 * (s : ℝ)) * cubicPXProd K j c (2 * s - 1)
        ≤ 4 * (M : ℝ) * B ^ (2 * M) := by
    intro s hs
    have hs1 : 1 ≤ s := (Finset.mem_Ico.mp hs).1
    have hsM : s < M := (Finset.mem_Ico.mp hs).2
    have hb := abs_bernoulli_div_factorial_le_one s hs1
    have hP := cubicPXProd_le_pow K j M hK c hc (2 * s - 1) (by omega)
    have hP2 : cubicPXProd K j c (2 * s - 1) ≤ B ^ (2 * M) :=
      hP.trans (pow_le_pow_right₀ hB1 (by omega))
    have hsr : (s : ℝ) ≤ M := by exact_mod_cast hsM.le
    have hP0 := cubicPXProd_nonneg K j c (2 * s - 1)
    have hs0 : (0 : ℝ) ≤ s := Nat.cast_nonneg s
    calc |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| * (4 * (s : ℝ)) * cubicPXProd K j c (2 * s - 1)
        ≤ 1 * (4 * (M : ℝ)) * B ^ (2 * M) := by
          gcongr
      _ = _ := by ring
  have hsum := Finset.sum_le_sum hterm
  rw [Finset.sum_const, Nat.card_Ico, nsmul_eq_mul] at hsum
  have hM1 : ((M - 1 : ℕ) : ℝ) ≤ M := by exact_mod_cast Nat.sub_le M 1
  have hBM : (0 : ℝ) ≤ 4 * (M : ℝ) * B ^ (2 * M) := by positivity
  have : ((M - 1 : ℕ) : ℝ) * (4 * (M : ℝ) * B ^ (2 * M)) ≤ (M : ℝ) * (4 * (M : ℝ) * B ^ (2 * M)) :=
    mul_le_mul_of_nonneg_right hM1 hBM
  nlinarith

end ThreeTen
end DirichletDivisor
