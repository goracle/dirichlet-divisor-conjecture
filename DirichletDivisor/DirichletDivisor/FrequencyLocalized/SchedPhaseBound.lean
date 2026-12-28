module

public import DirichletDivisor.FrequencyLocalized.QuadBandSize

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase-sum sizes of the schedule

Bounds for the linear and quadratic phase coefficients `pfxQ.2.2.1`, `pfxQ.2.2.2` accumulated over
the first `l` levels, in terms of `|α₀| n₀` and `n₀`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem state_alpha_le (s0 : RecipState) (n0 l : ℕ) (hl : 0 < schedLens s0 n0 l) :
    |(schedStates s0 l).2.1| ≤ |s0.2.1| * n0 := by
  have h := alpha_len_le s0 n0 l
  have h1 : (1 : ℝ) ≤ schedLens s0 n0 l := by exact_mod_cast hl
  exact (le_mul_of_one_le_right (abs_nonneg _) h1).trans h

theorem phase_lin_le (z a t n : ℝ) (hz : |z| ≤ 1 / 2) (hn : 0 ≤ n) (ht : 1 ≤ 2 * n * |t|) :
    |-(2 * z * a) / (4 * t)| ≤ |a| * n / 2 := by
  have hp : 0 < |t| := by
    rcases (abs_nonneg t).lt_or_eq with h | h
    · exact h
    · rw [← h] at ht; simp at ht; linarith
  have e : |-(2 * z * a) / (4 * t)| = 2 * |z| * |a| / (4 * |t|) := by
    rw [abs_div, abs_neg, abs_mul, abs_mul, abs_mul]
    norm_num [abs_of_pos]
  rw [e, div_le_iff₀ (by positivity)]
  have h1 : 2 * |z| * |a| ≤ |a| := by nlinarith [abs_nonneg a]
  have h2 : |a| ≤ |a| * (2 * n * |t|) := le_mul_of_one_le_right (abs_nonneg _) ht
  nlinarith

theorem phase_quad_le (a t n : ℝ) (hn : 0 ≤ n) (ht : 1 ≤ 2 * n * |t|) :
    |-(a ^ 2) / (4 * t)| ≤ a ^ 2 * n / 2 := by
  have hp : 0 < |t| := by
    rcases (abs_nonneg t).lt_or_eq with h | h
    · exact h
    · rw [← h] at ht; simp at ht; linarith
  have e : |-(a ^ 2) / (4 * t)| = |a| ^ 2 / (4 * |t|) := by
    rw [abs_div, abs_neg, abs_pow, abs_mul]
    norm_num [abs_of_pos]
  rw [e, div_le_iff₀ (by positivity)]
  have h2 : |a| ^ 2 ≤ |a| ^ 2 * (2 * n * |t|) := le_mul_of_one_le_right (by positivity) ht
  rw [← sq_abs a]
  nlinarith

theorem coeffQ_lin_le (s0 : RecipState) (n0 L j : ℕ) (hj : j < L) (hL : 0 < schedLens s0 n0 L) :
    |(coeffQ (schedLevel (schedStates s0 j)) (schedStates s0 j)).2.2.1| ≤
      (|s0.2.1| * n0) * n0 / 2 := by
  have hj0 : 0 < schedLens s0 n0 j := lt_of_lt_of_le hL (schedLens_antitone s0 n0 hj.le)
  have hα := state_alpha_le s0 n0 j hj0
  have hz := schedLevel_z'_abs_le (schedStates s0 j)
  have ht := tau_lower s0 n0 L j hj hL
  have h := phase_lin_le _ (schedStates s0 j).2.1 ((schedLevel (schedStates s0 j)).τ' (schedStates s0 j)) n0 hz
    (Nat.cast_nonneg _) ht
  have e : (coeffQ (schedLevel (schedStates s0 j)) (schedStates s0 j)).2.2.1 =
      -(2 * (schedLevel (schedStates s0 j)).z' (schedStates s0 j) * (schedStates s0 j).2.1) /
        (4 * (schedLevel (schedStates s0 j)).τ' (schedStates s0 j)) := by
    unfold coeffQ; split_ifs <;> rfl
  rw [e]
  refine h.trans ?_
  have : (0 : ℝ) ≤ n0 := Nat.cast_nonneg _
  nlinarith [mul_le_mul_of_nonneg_right hα this]

theorem coeffQ_quad_le (s0 : RecipState) (n0 L j : ℕ) (hj : j < L) (hL : 0 < schedLens s0 n0 L) :
    |(coeffQ (schedLevel (schedStates s0 j)) (schedStates s0 j)).2.2.2| ≤
      (|s0.2.1| * n0) ^ 2 * n0 / 2 := by
  have hj0 : 0 < schedLens s0 n0 j := lt_of_lt_of_le hL (schedLens_antitone s0 n0 hj.le)
  have hα := state_alpha_le s0 n0 j hj0
  have ht := tau_lower s0 n0 L j hj hL
  have h := phase_quad_le (schedStates s0 j).2.1 ((schedLevel (schedStates s0 j)).τ' (schedStates s0 j)) n0
    (Nat.cast_nonneg _) ht
  have e : (coeffQ (schedLevel (schedStates s0 j)) (schedStates s0 j)).2.2.2 =
      -((schedStates s0 j).2.1 ^ 2) / (4 * (schedLevel (schedStates s0 j)).τ' (schedStates s0 j)) := by
    unfold coeffQ; split_ifs <;> rfl
  rw [e]
  refine h.trans ?_
  have : (0 : ℝ) ≤ n0 := Nat.cast_nonneg _
  have h2 : (schedStates s0 j).2.1 ^ 2 ≤ (|s0.2.1| * n0) ^ 2 := by
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hα 2
  nlinarith [mul_le_mul_of_nonneg_right h2 this]

theorem pfx_lin_le (s0 : RecipState) (n0 L l : ℕ) (hl : l ≤ L) (hL : 0 < schedLens s0 n0 L) :
    |(pfxQ s0 l).2.2.1| ≤ l * ((|s0.2.1| * n0) * n0 / 2) := by
  unfold pfxQ
  simp only
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc _ ≤ ∑ _j ∈ range l, ((|s0.2.1| * n0) * n0 / 2) :=
        Finset.sum_le_sum (fun j hj => coeffQ_lin_le s0 n0 L j
          (lt_of_lt_of_le (Finset.mem_range.1 hj) hl) hL)
    _ = _ := by simp

theorem pfx_quad_le (s0 : RecipState) (n0 L l : ℕ) (hl : l ≤ L) (hL : 0 < schedLens s0 n0 L) :
    |(pfxQ s0 l).2.2.2| ≤ l * ((|s0.2.1| * n0) ^ 2 * n0 / 2) := by
  unfold pfxQ
  simp only
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc _ ≤ ∑ _j ∈ range l, ((|s0.2.1| * n0) ^ 2 * n0 / 2) :=
        Finset.sum_le_sum (fun j hj => coeffQ_quad_le s0 n0 L j
          (lt_of_lt_of_le (Finset.mem_range.1 hj) hl) hL)
    _ = _ := by simp

end ThreeTen
end DirichletDivisor
