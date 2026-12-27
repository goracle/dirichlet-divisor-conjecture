module

public import DirichletDivisor.FrequencyLocalized.QuadFloorSize

@[expose] public section

set_option linter.style.whitespace false

/-!
# The prefix product of the level prefactors is at most `√n0`

`λ_l = 1/√(2|τ'_l|)` and the lengths satisfy `n_{l+1} ≤ 2 n_l |τ'_l|`, so `λ_l² n_{l+1} ≤ n_l` and
the prefix products telescope: `(∏_{j<l} λ_j)² n_l ≤ n0`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem coeffQ_fst (d : RecipLevel) (s : RecipState) :
    (coeffQ d s).1 = 1 / Real.sqrt (2 * |d.τ' s|) := by
  unfold coeffQ
  split_ifs with h
  · rw [abs_of_pos h]
  · rcases lt_or_eq_of_le (not_lt.1 h) with h' | h'
    · rw [abs_of_neg h']
    · rw [h']; simp

theorem lam_sq_len_le (s : RecipState) (n : ℕ) :
    ((coeffQ (schedLevel s) s).1) ^ 2 * (schedLen s n : ℝ) ≤ n := by
  rw [coeffQ_fst]
  set t := |(schedLevel s).τ' s| with ht
  have ht0 : 0 ≤ t := abs_nonneg _
  have hl : (schedLen s n : ℝ) ≤ 2 * (n : ℝ) * t := by
    unfold schedLen
    exact Nat.floor_le (by positivity)
  rcases eq_or_lt_of_le ht0 with h0 | hp
  · rw [← h0] at hl ⊢
    have : (schedLen s n : ℝ) ≤ 0 := by simpa using hl
    have h2 : (schedLen s n : ℝ) = 0 := le_antisymm this (Nat.cast_nonneg _)
    simp [h2]
  · have hsq : Real.sqrt (2 * t) ^ 2 = 2 * t := Real.sq_sqrt (by positivity)
    rw [div_pow, hsq, one_pow, one_div, ← div_eq_inv_mul, div_le_iff₀ (by positivity)]
    nlinarith

theorem prefix_sq_len_le (s0 : RecipState) (n0 : ℕ) (l : ℕ) :
    ((pfxQ s0 l).1) ^ 2 * (schedLens s0 n0 l : ℝ) ≤ n0 := by
  induction l with
  | zero => simp [pfxQ, schedLens]
  | succ l ih =>
    have e : (pfxQ s0 (l + 1)).1 = (pfxQ s0 l).1 *
        (coeffQ (schedLevel (schedStates s0 l)) (schedStates s0 l)).1 := by
      unfold pfxQ; rw [Finset.prod_range_succ]
    have hs : (schedLens s0 n0 (l + 1) : ℝ) = (schedLen (schedStates s0 l) (schedLens s0 n0 l) : ℝ) := rfl
    have h2 := lam_sq_len_le (schedStates s0 l) (schedLens s0 n0 l)
    rw [e, hs, mul_pow]
    have hp : 0 ≤ (pfxQ s0 l).1 ^ 2 := sq_nonneg _
    calc (pfxQ s0 l).1 ^ 2 * (coeffQ (schedLevel (schedStates s0 l)) (schedStates s0 l)).1 ^ 2 *
          (schedLen (schedStates s0 l) (schedLens s0 n0 l) : ℝ)
        = (pfxQ s0 l).1 ^ 2 * ((coeffQ (schedLevel (schedStates s0 l)) (schedStates s0 l)).1 ^ 2 *
          (schedLen (schedStates s0 l) (schedLens s0 n0 l) : ℝ)) := by ring
      _ ≤ (pfxQ s0 l).1 ^ 2 * (schedLens s0 n0 l : ℝ) := mul_le_mul_of_nonneg_left h2 hp
      _ ≤ n0 := ih

/-- **Prefix product bound**: while the length is positive, `|∏ λ| ≤ √n0`. -/
theorem prefix_abs_le (s0 : RecipState) (n0 : ℕ) (l : ℕ) (hl : 0 < schedLens s0 n0 l) :
    |(pfxQ s0 l).1| ≤ Real.sqrt n0 := by
  have h := prefix_sq_len_le s0 n0 l
  have h1 : (1 : ℝ) ≤ (schedLens s0 n0 l : ℝ) := by exact_mod_cast hl
  have h2 : (pfxQ s0 l).1 ^ 2 ≤ n0 := by nlinarith [sq_nonneg (pfxQ s0 l).1]
  calc |(pfxQ s0 l).1| = Real.sqrt ((pfxQ s0 l).1 ^ 2) := (Real.sqrt_sq_eq_abs _).symm
    _ ≤ Real.sqrt n0 := Real.sqrt_le_sqrt h2

theorem schedLens_antitone (s0 : RecipState) (n0 : ℕ) {l L : ℕ} (h : l ≤ L) :
    schedLens s0 n0 L ≤ schedLens s0 n0 l := by
  induction L, h using Nat.le_induction with
  | base => exact le_rfl
  | succ L _ ih =>
    refine le_trans ?_ ih
    have := schedLen_le_half (schedStates s0 L) (schedLens s0 n0 L)
    show schedLen (schedStates s0 L) (schedLens s0 n0 L) ≤ schedLens s0 n0 L
    omega

/-- **Floor coefficient of the remainder**, with the schedule's own prefix bound `√n0`. -/
theorem schedFloorA_le_sqrt (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ)
    (hK : 0 ≤ K) (hx : xa ≤ xb) (hL : 0 < schedLens s0 n0 L) :
    schedFloorA s0 n0 L K xa xb j ≤ L * (2 * (K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)))) :=
  schedFloorA_le_prefix s0 n0 L K xa xb j _ hK hx (fun l hl =>
    prefix_abs_le s0 n0 l (lt_of_lt_of_le hL (schedLens_antitone s0 n0 hl.le)))

/-- **Lower bound on `|τ'_l|`**: while the final length is positive, `1 ≤ 2 n0 |τ'_l|`. -/
theorem tau_lower (s0 : RecipState) (n0 L l : ℕ) (hl : l < L) (hL : 0 < schedLens s0 n0 L) :
    1 ≤ 2 * (n0 : ℝ) * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := by
  have h1 : 0 < schedLens s0 n0 (l + 1) :=
    lt_of_lt_of_le hL (schedLens_antitone s0 n0 (by omega : l + 1 ≤ L))
  have h2 : (schedLens s0 n0 (l + 1) : ℝ) ≤ 2 * (schedLens s0 n0 l : ℝ) *
      |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := by
    show (schedLen (schedStates s0 l) (schedLens s0 n0 l) : ℝ) ≤ _
    unfold schedLen
    exact Nat.floor_le (by positivity)
  have h3 : (1 : ℝ) ≤ schedLens s0 n0 (l + 1) := by exact_mod_cast h1
  have h4 : (schedLens s0 n0 l : ℝ) ≤ n0 := by
    have := schedLens_le s0 n0 l
    have h5 : (1 : ℝ) ≤ 2 ^ l := one_le_pow₀ (by norm_num)
    have h6 : ((2 ^ l * schedLens s0 n0 l : ℕ) : ℝ) ≤ n0 := by exact_mod_cast this
    push_cast at h6
    nlinarith [Nat.cast_nonneg (α := ℝ) (schedLens s0 n0 l)]
  have hτ0 := abs_nonneg ((schedLevel (schedStates s0 l)).τ' (schedStates s0 l))
  nlinarith [mul_le_mul_of_nonneg_right h4 hτ0]

theorem tau_pos (s0 : RecipState) (n0 L l : ℕ) (hl : l < L) (hL : 0 < schedLens s0 n0 L) :
    0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := by
  have := tau_lower s0 n0 L l hl hL
  rcases (abs_nonneg ((schedLevel (schedStates s0 l)).τ' (schedStates s0 l))).lt_or_eq with h | h
  · exact h
  · rw [← h] at this; norm_num at this

end ThreeTen
end DirichletDivisor
