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

theorem lvKT1_b1_le (d : RecipLevel) (st : RecipState) (m n : ℕ) (A N : ℝ) (hα : |st.2.1| ≤ A) (hn : (n : ℝ) ≤ N)
    (hN : 0 ≤ N) : |(lvKT1 d st m n).b1| ≤ (N + 1) * A := by
  have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  have h1 : |(n : ℝ) - 1 / 2| ≤ N + 1 := by
    rw [abs_le]; constructor <;> linarith
  have hA : 0 ≤ A := (abs_nonneg _).trans hα
  unfold lvKT1
  split_ifs
  · simp only [btPos, abs_mul]
    exact mul_le_mul h1 hα (abs_nonneg _) (by linarith)
  · simp only [btNeg, abs_neg, abs_mul, abs_neg]
    exact mul_le_mul h1 hα (abs_nonneg _) (by linarith)

theorem lvKT1_b2 (d : RecipLevel) (st : RecipState) (m n : ℕ) : (lvKT1 d st m n).b2 = 0 := by
  unfold lvKT1; split_ifs <;> rfl

theorem lvTerm_phase_le (s0 : RecipState) (n0 L l : ℕ) (hl : l < L) (hL : 0 < schedLens s0 n0 L) :
    (|(lvTerm1 s0 n0 l).b1| ≤ l * ((|s0.2.1| * n0) * n0 / 2) + (n0 + 1) * (|s0.2.1| * n0) ∧
      |(lvTerm1 s0 n0 l).b2| ≤ l * ((|s0.2.1| * n0) ^ 2 * n0 / 2)) ∧
    (|(lvTerm2 s0 l).b1| ≤ l * ((|s0.2.1| * n0) * n0 / 2) + (n0 + 1) * (|s0.2.1| * n0) ∧
      |(lvTerm2 s0 l).b2| ≤ l * ((|s0.2.1| * n0) ^ 2 * n0 / 2)) := by
  have hj0 : 0 < schedLens s0 n0 l := lt_of_lt_of_le hL (schedLens_antitone s0 n0 hl.le)
  have hα := state_alpha_le s0 n0 l hj0
  have h1 := pfx_lin_le s0 n0 L l hl.le hL
  have h2 := pfx_quad_le s0 n0 L l hl.le hL
  have hnl : (schedLens s0 n0 (l + 1) : ℝ) ≤ n0 := by
    have := schedLens_le s0 n0 (l + 1)
    have h6 : ((2 ^ (l + 1) * schedLens s0 n0 (l + 1) : ℕ) : ℝ) ≤ n0 := by exact_mod_cast this
    push_cast at h6
    have h5 : (1 : ℝ) ≤ 2 ^ (l + 1) := one_le_pow₀ (by norm_num)
    nlinarith [Nat.cast_nonneg (α := ℝ) (schedLens s0 n0 (l + 1))]
  have hnl' : (schedLens s0 n0 l : ℝ) ≤ n0 := by
    have := schedLens_le s0 n0 l
    have h6 : ((2 ^ l * schedLens s0 n0 l : ℕ) : ℝ) ≤ n0 := by exact_mod_cast this
    push_cast at h6
    have h5 : (1 : ℝ) ≤ 2 ^ l := one_le_pow₀ (by norm_num)
    nlinarith [Nat.cast_nonneg (α := ℝ) (schedLens s0 n0 l)]
  have hn0 : (0 : ℝ) ≤ n0 := Nat.cast_nonneg _
  have k1 := lvKT1_b1_le (schedLevel (schedStates s0 l)) (schedStates s0 l) (schedLens s0 n0 (l + 1))
    (schedLens s0 n0 l) _ _ hα hnl' hn0
  have k0 := lvKT1_b1_le (schedLevel (schedStates s0 l)) (schedStates s0 l) 0 0 _ _ hα
    (by simp : ((0 : ℕ) : ℝ) ≤ n0) hn0
  have k0' : |(lvKT1 (schedLevel (schedStates s0 l)) (schedStates s0 l) 0 0).b1| ≤ (n0 + 1) * (|s0.2.1| * n0) := k0
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · show |(pfxQ s0 l).2.2.1 + (lvKT1 _ _ _ _).b1| ≤ _
    exact (abs_add_le _ _).trans (add_le_add h1 k1)
  · show |(pfxQ s0 l).2.2.2 + (lvKT1 _ _ _ _).b2| ≤ _
    rw [lvKT1_b2, add_zero]; exact h2
  · show |(pfxQ s0 l).2.2.1 + (lvKT1 _ _ _ _).b1| ≤ _
    exact (abs_add_le _ _).trans (add_le_add h1 k0')
  · show |(pfxQ s0 l).2.2.2 + (lvKT1 _ _ _ _).b2| ≤ _
    rw [lvKT1_b2, add_zero]; exact h2

/-- The size `Aα` of the three moment numerators of `winSz3_P`. -/
noncomputable def alphaBound (q1 q2 η B1 B2 X : ℝ) : ℝ := |q1| + B1 + 2 * (|q2| + B2 + |η|) * X

theorem alpha_args_le (q1 q2 η b1 b2 xa xb B1 B2 X : ℝ) (hb1 : |b1| ≤ B1) (hb2 : |b2| ≤ B2)
    (hxa : |xa| ≤ X) (hxb : |xb| ≤ X) :
    |(q1 + b1) - 2 * (-(q2 + b2)) * xa| ≤ alphaBound q1 q2 η B1 B2 X ∧
    |2 * (q2 + b2) * xb - (-(q1 + b1))| ≤ alphaBound q1 q2 η B1 B2 X ∧
    |(q1 + b1) - 2 * (-(-η)) * xa| ≤ alphaBound q1 q2 η B1 B2 X := by
  unfold alphaBound
  have hX : 0 ≤ X := (abs_nonneg _).trans hxa
  have hB2 : 0 ≤ B2 := (abs_nonneg _).trans hb2
  have h0 : |q1 + b1| ≤ |q1| + B1 := (abs_add_le _ _).trans (by linarith)
  have h2 : |q2 + b2| ≤ |q2| + B2 := (abs_add_le _ _).trans (by linarith)
  have p1 : |2 * (-(q2 + b2)) * xa| ≤ 2 * (|q2| + B2 + |η|) * X := by
    rw [abs_mul, abs_mul, abs_neg, abs_of_pos (by norm_num : (0:ℝ) < 2)]
    have := mul_le_mul h2 hxa (abs_nonneg _) (add_nonneg (abs_nonneg _) hB2)
    nlinarith [abs_nonneg η, abs_nonneg (q2 + b2), abs_nonneg xa]
  have p2 : |2 * (q2 + b2) * xb| ≤ 2 * (|q2| + B2 + |η|) * X := by
    rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 2)]
    have := mul_le_mul h2 hxb (abs_nonneg _) (add_nonneg (abs_nonneg _) hB2)
    nlinarith [abs_nonneg η, abs_nonneg (q2 + b2), abs_nonneg xb]
  have p3 : |2 * (-(-η)) * xa| ≤ 2 * (|q2| + B2 + |η|) * X := by
    rw [abs_mul, abs_mul, neg_neg, abs_of_pos (by norm_num : (0:ℝ) < 2)]
    have := mul_le_mul (le_refl |η|) hxa (abs_nonneg _) (abs_nonneg _)
    nlinarith [abs_nonneg q2, abs_nonneg xa, hb2, abs_nonneg b2]
  refine ⟨?_, ?_, ?_⟩
  · calc _ ≤ |q1 + b1| + |2 * (-(q2 + b2)) * xa| := abs_sub _ _
      _ ≤ _ := by linarith
  · calc _ ≤ |2 * (q2 + b2) * xb| + |-(q1 + b1)| := abs_sub _ _
      _ ≤ _ := by rw [abs_neg]; linarith
  · calc _ ≤ |q1 + b1| + |2 * (-(-η)) * xa| := abs_sub _ _
      _ ≤ _ := by linarith

end ThreeTen
end DirichletDivisor
