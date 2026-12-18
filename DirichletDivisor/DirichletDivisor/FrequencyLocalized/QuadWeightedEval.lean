module

public import DirichletDivisor.FrequencyLocalized.QuadSumRounding
public import DirichletDivisor.FrequencyLocalized.LowModeOracleInstance

@[expose] public section

set_option linter.style.whitespace false

/-!
# Evaluating a polynomially-approximable weighted quadratic sum (WP C5 assembly)

`lowMomentEval` computes the prefix moments `∑_{k<s} (k/K)^m e(q₁k/K + q₂k²/K²)`.  This file combines
it with (i) frequency rounding (`quadSum_rounding_error`) and (ii) a polynomial approximation of the
weight, to evaluate `∑_{k<s} w_k e(a k + b k²)` for real `a, b`:

  error ≤ s W 4π(|a - q₁/K| s + |b - q₂/K²| s²)  +  s δ  +  (∑_m ‖c_m‖) 2^{-e}.

This is the interface that replaces Hiary's Theorem 2.1 for the boundary sums of Lemma 5.3
once the weights `1/(t-m)^{l+1}` have been approximated by polynomials in `m/K`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem quadWeighted_eval_error (K s D e : ℕ) (hs : s ≤ K) (w c : ℕ → ℂ) (W δ : ℝ)
    (hW : ∀ k, ‖w k‖ ≤ W)
    (hpoly : ∀ k < s, ‖w k - ∑ m ∈ range (D + 1), c m * ((k : ℂ) / (K : ℂ)) ^ m‖ ≤ δ)
    (a b : ℝ) (q₁ q₂ : ℤ) :
    ‖∑ k ∈ range s, w k * unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2) -
        ∑ m ∈ range (D + 1), c m * lowMomentEval e D K s m q₁ q₂‖ ≤
      (s : ℝ) * W * (4 * Real.pi * (|a - (q₁ : ℝ) / K| * (s : ℝ) +
        |b - (q₂ : ℝ) / (K : ℝ) ^ 2| * (s : ℝ) ^ 2)) + (s : ℝ) * δ +
        (∑ m ∈ range (D + 1), ‖c m‖) * (1 / 2 : ℝ) ^ e := by
  classical
  set a' : ℝ := (q₁ : ℝ) / K with ha'
  set b' : ℝ := (q₂ : ℝ) / (K : ℝ) ^ 2 with hb'
  have hA : ‖∑ k ∈ range s, w k * unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2) -
      ∑ k ∈ range s, w k * unitPhase (a' * (k : ℝ) + b' * (k : ℝ) ^ 2)‖ ≤
      (s : ℝ) * W * (4 * Real.pi * (|a - a'| * (s : ℝ) + |b - b'| * (s : ℝ) ^ 2)) := by
    rw [← sum_sub_distrib]
    simp_rw [← mul_sub]
    exact quadSum_rounding_error s w W hW a b a' b'
  have hB : ‖∑ k ∈ range s, w k * unitPhase (a' * (k : ℝ) + b' * (k : ℝ) ^ 2) -
      ∑ k ∈ range s, (∑ m ∈ range (D + 1), c m * ((k : ℂ) / (K : ℂ)) ^ m) *
        unitPhase (a' * (k : ℝ) + b' * (k : ℝ) ^ 2)‖ ≤ (s : ℝ) * δ := by
    rw [← sum_sub_distrib]
    simp_rw [← sub_mul]
    calc _ ≤ ∑ k ∈ range s, ‖(w k - ∑ m ∈ range (D + 1), c m * ((k : ℂ) / (K : ℂ)) ^ m) *
          unitPhase (a' * (k : ℝ) + b' * (k : ℝ) ^ 2)‖ := norm_sum_le _ _
      _ ≤ ∑ k ∈ range s, δ := by
        refine sum_le_sum fun k hk => ?_
        rw [norm_mul, unitPhase_norm, mul_one]
        exact hpoly k (mem_range.mp hk)
      _ = (s : ℝ) * δ := by simp
  have hC : ∑ k ∈ range s, (∑ m ∈ range (D + 1), c m * ((k : ℂ) / (K : ℂ)) ^ m) *
        unitPhase (a' * (k : ℝ) + b' * (k : ℝ) ^ 2) =
      ∑ m ∈ range (D + 1), c m * cubicPrefixMoment K s m q₁ q₂ 0 := by
    simp_rw [Finset.sum_mul]
    rw [Finset.sum_comm]
    refine sum_congr rfl fun m _ => ?_
    rw [cubicPrefixMoment_zero_eq, Finset.mul_sum]
    refine sum_congr rfl fun k _ => ?_
    ring
  have hD : ‖∑ m ∈ range (D + 1), c m * cubicPrefixMoment K s m q₁ q₂ 0 -
      ∑ m ∈ range (D + 1), c m * lowMomentEval e D K s m q₁ q₂‖ ≤
      (∑ m ∈ range (D + 1), ‖c m‖) * (1 / 2 : ℝ) ^ e := by
    rw [← sum_sub_distrib]
    simp_rw [← mul_sub]
    calc _ ≤ ∑ m ∈ range (D + 1), ‖c m * (cubicPrefixMoment K s m q₁ q₂ 0 -
          lowMomentEval e D K s m q₁ q₂)‖ := norm_sum_le _ _
      _ ≤ ∑ m ∈ range (D + 1), ‖c m‖ * (1 / 2 : ℝ) ^ e := by
        refine sum_le_sum fun m hm => ?_
        rw [norm_mul]
        refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
        rw [norm_sub_rev]
        exact lowMomentEval_error_le e D K s m q₁ q₂ hs (Nat.lt_succ_iff.mp (mem_range.mp hm))
      _ = _ := by rw [Finset.sum_mul]
  rw [hC] at hB
  set X := ∑ k ∈ range s, w k * unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2)
  set Y1 := ∑ k ∈ range s, w k * unitPhase (a' * (k : ℝ) + b' * (k : ℝ) ^ 2)
  set Y2 := ∑ m ∈ range (D + 1), c m * cubicPrefixMoment K s m q₁ q₂ 0
  set Z := ∑ m ∈ range (D + 1), c m * lowMomentEval e D K s m q₁ q₂
  calc ‖X - Z‖ = ‖(X - Y1) + (Y1 - Y2) + (Y2 - Z)‖ := by congr 1; ring
    _ ≤ ‖X - Y1‖ + ‖Y1 - Y2‖ + ‖Y2 - Z‖ := norm_add₃_le
    _ ≤ _ := by linarith

end ThreeTen
end DirichletDivisor
