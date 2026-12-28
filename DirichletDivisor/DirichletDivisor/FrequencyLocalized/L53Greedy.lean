module

public import DirichletDivisor.FrequencyLocalized.L53BlockTiling

@[expose] public section

set_option linter.style.whitespace false

/-!
# Greedy far tilings of an index range away from `t` (risk R8)

If every index of `[0, A)` lies at distance at least `3` to the left of `t`, then `[0, A)` tiles
into at most `k` far blocks (`2 · len ≤ |t - p|`) whenever `A + u ≤ (4/3)^k u` with `u = t - A`;
each block's length is `⌊u⌋` (its far end is at distance `u + len`) and the gap `u` grows by a factor
at least `4/3` (right side: `5/4`).  The mirrored statement tiles `[B, B+r)` to the right of `t`.
-/

open intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem blockInt_len_zero (a b t w z : ℝ) (l p : ℕ) : blockInt a b t w z l p 0 = 0 := by
  unfold blockInt
  simp [quadSumF]

theorem greedy_left (a b t w z : ℝ) (l : ℕ) :
    ∀ (k A : ℕ) (u : ℝ), 3 ≤ u → u = t - (A : ℝ) → (A : ℝ) + u ≤ (4 / 3 : ℝ) ^ k * u →
      ∃ L : List (ℕ × ℕ), L.length ≤ k ∧
        (∀ q ∈ L, 1 ≤ q.2 ∧ 2 * (q.2 : ℝ) ≤ |t - (q.1 : ℝ)| ∧ q.2 ≤ A) ∧
        (L.map fun q => blockInt a b t w z l q.1 q.2).sum = blockInt a b t w z l 0 A := by
  intro k
  induction k with
  | zero =>
    intro A u hu3 hu hA
    have hA0 : A = 0 := by
      have : (A : ℝ) ≤ 0 := by simpa using hA
      exact_mod_cast le_antisymm this (Nat.cast_nonneg A)
    subst hA0
    exact ⟨[], by simp, by simp, by simp [blockInt_len_zero]⟩
  | succ k ih =>
    intro A u hu3 hu hA
    rcases Nat.eq_zero_or_pos A with hA0 | hApos
    · subst hA0
      exact ⟨[], by simp, by simp, by simp [blockInt_len_zero]⟩
    · set ℓ : ℕ := min A ⌊u⌋₊ with hℓ
      have hfl3 : 3 ≤ ⌊u⌋₊ := by
        have := Nat.le_floor (show ((3 : ℕ) : ℝ) ≤ u by exact_mod_cast hu3)
        exact this
      have hℓ1 : 1 ≤ ℓ := by omega
      have hℓA : ℓ ≤ A := min_le_left _ _
      have hℓu : (ℓ : ℝ) ≤ u := by
        have h1 : (ℓ : ℝ) ≤ ((⌊u⌋₊ : ℕ) : ℝ) := by exact_mod_cast min_le_right A ⌊u⌋₊
        exact h1.trans (Nat.floor_le (by linarith))
      have hAℓ : ((A - ℓ : ℕ) : ℝ) = (A : ℝ) - ℓ := by
        rw [Nat.cast_sub hℓA]
      have hu' : u + ℓ = t - ((A - ℓ : ℕ) : ℝ) := by rw [hAℓ]; linarith
      have hpow : (1 : ℝ) ≤ (4 / 3 : ℝ) ^ k := one_le_pow₀ (by norm_num)
      have hgrow : (A - ℓ : ℕ) = 0 ∨ (4 / 3 : ℝ) * u ≤ u + ℓ := by
        by_cases hlt : ℓ = A
        · left; omega
        · right
          have hℓeq : ℓ = ⌊u⌋₊ := by
            rcases min_choice A ⌊u⌋₊ with h | h
            · exact absurd (hℓ ▸ h) hlt
            · exact hℓ ▸ h
          have : u - 1 < (ℓ : ℝ) := by
            rw [hℓeq]; exact Nat.sub_one_lt_floor u
          linarith
      obtain ⟨L, hL, hfar, hsum⟩ := ih (A - ℓ) (u + ℓ) (by linarith) hu' (by
        rcases hgrow with h0 | hg
        · rw [h0]; simp only [Nat.cast_zero, zero_add]
          exact le_mul_of_one_le_left (by linarith) hpow
        · have : (A : ℝ) + u ≤ (4 / 3 : ℝ) ^ k * ((4 / 3) * u) := by
            have := hA; rw [pow_succ] at this; nlinarith
          have h2 : ((A - ℓ : ℕ) : ℝ) + (u + ℓ) = (A : ℝ) + u := by rw [hAℓ]; ring
          rw [h2]
          refine this.trans ?_
          exact mul_le_mul_of_nonneg_left hg (by positivity))
      refine ⟨(A - ℓ, ℓ) :: L, ?_, ?_, ?_⟩
      · simp only [List.length_cons]; omega
      · intro q hq
        rcases List.mem_cons.1 hq with rfl | hq
        · refine ⟨hℓ1, ?_, hℓA⟩
          simp only
          have : t - ((A - ℓ : ℕ) : ℝ) = u + ℓ := hu'.symm
          rw [this, abs_of_nonneg (by linarith)]
          linarith
        · exact ⟨(hfar q hq).1, (hfar q hq).2.1, (hfar q hq).2.2.trans (Nat.sub_le _ _)⟩
      · simp only [List.map_cons, List.sum_cons]
        have hsplit : A = (A - ℓ) + ℓ := by omega
        conv_rhs => rw [hsplit, blockInt_add]
        rw [← hsum]; ring

theorem greedy_right (a b t w z : ℝ) (l : ℕ) :
    ∀ (k B r : ℕ) (u : ℝ), 3 ≤ u → u = (B : ℝ) - t → (r : ℝ) + u ≤ (5 / 4 : ℝ) ^ k * u →
      ∃ L : List (ℕ × ℕ), L.length ≤ k ∧
        (∀ q ∈ L, 1 ≤ q.2 ∧ 2 * (q.2 : ℝ) ≤ |t - (q.1 : ℝ)| ∧ q.2 ≤ r) ∧
        (L.map fun q => blockInt a b t w z l q.1 q.2).sum = blockInt a b t w z l B r := by
  intro k
  induction k with
  | zero =>
    intro B r u hu3 hu hA
    have hr0 : r = 0 := by
      have : (r : ℝ) ≤ 0 := by simpa using hA
      exact_mod_cast le_antisymm this (Nat.cast_nonneg r)
    subst hr0
    exact ⟨[], by simp, by simp, by simp [blockInt_len_zero]⟩
  | succ k ih =>
    intro B r u hu3 hu hA
    rcases Nat.eq_zero_or_pos r with hr0 | hrpos
    · subst hr0
      exact ⟨[], by simp, by simp, by simp [blockInt_len_zero]⟩
    · set ℓ : ℕ := min r ⌊u / 2⌋₊ with hℓ
      have hfl1 : 1 ≤ ⌊u / 2⌋₊ := by
        have := Nat.le_floor (show ((1 : ℕ) : ℝ) ≤ u / 2 by push_cast; linarith)
        exact this
      have hℓ1 : 1 ≤ ℓ := by omega
      have hℓr : ℓ ≤ r := min_le_left _ _
      have hℓu : 2 * (ℓ : ℝ) ≤ u := by
        have h1 : (ℓ : ℝ) ≤ ((⌊u / 2⌋₊ : ℕ) : ℝ) := by exact_mod_cast min_le_right r ⌊u / 2⌋₊
        have := h1.trans (Nat.floor_le (by linarith : 0 ≤ u / 2))
        linarith
      have hpow : (1 : ℝ) ≤ (5 / 4 : ℝ) ^ k := one_le_pow₀ (by norm_num)
      have hrℓ : ((r - ℓ : ℕ) : ℝ) = (r : ℝ) - ℓ := by rw [Nat.cast_sub hℓr]
      have hu' : u + ℓ = ((B + ℓ : ℕ) : ℝ) - t := by push_cast; linarith
      have hgrow : (r - ℓ : ℕ) = 0 ∨ (5 / 4 : ℝ) * u ≤ u + ℓ := by
        by_cases hlt : ℓ = r
        · left; omega
        · right
          have hℓeq : ℓ = ⌊u / 2⌋₊ := by
            rcases min_choice r ⌊u / 2⌋₊ with h | h
            · exact absurd (hℓ ▸ h) hlt
            · exact hℓ ▸ h
          have : u / 2 - 1 < (ℓ : ℝ) := by
            rw [hℓeq]; exact Nat.sub_one_lt_floor (u / 2)
          have h1' : (1 : ℝ) ≤ ℓ := by exact_mod_cast hℓ1
          by_cases h4 : u < 4
          · linarith
          · linarith
      obtain ⟨L, hL, hfar, hsum⟩ := ih (B + ℓ) (r - ℓ) (u + ℓ) (by linarith) hu' (by
        rcases hgrow with h0 | hg
        · rw [h0]; simp only [Nat.cast_zero, zero_add]
          exact le_mul_of_one_le_left (by linarith) hpow
        · have : (r : ℝ) + u ≤ (5 / 4 : ℝ) ^ k * ((5 / 4) * u) := by
            have := hA; rw [pow_succ] at this; nlinarith
          have h2 : ((r - ℓ : ℕ) : ℝ) + (u + ℓ) = (r : ℝ) + u := by rw [hrℓ]; ring
          rw [h2]
          refine this.trans ?_
          exact mul_le_mul_of_nonneg_left hg (by positivity))
      refine ⟨(B, ℓ) :: L, ?_, ?_, ?_⟩
      · simp only [List.length_cons]; omega
      · intro q hq
        rcases List.mem_cons.1 hq with rfl | hq
        · refine ⟨hℓ1, ?_, hℓr⟩
          simp only
          have : t - (B : ℝ) = -u := by linarith
          rw [this, abs_neg, abs_of_nonneg (by linarith)]
          linarith
        · exact ⟨(hfar q hq).1, (hfar q hq).2.1, (hfar q hq).2.2.trans (Nat.sub_le _ _)⟩
      · simp only [List.map_cons, List.sum_cons]
        have hsplit : r = ℓ + (r - ℓ) := by omega
        conv_rhs => rw [hsplit, blockInt_add]
        rw [← hsum]

end ThreeTen
end DirichletDivisor
