module

public import DirichletDivisor.FrequencyLocalized.L53Greedy

@[expose] public section

set_option linter.style.whitespace false

/-!
# Near/far tiling of the whole index range (risk R8)

`l53_tiling`: for `n ≥ 2` and any real `t`, the blocks of `[0, n)` are: at most `7 (⌊log₂ n⌋ + 1)`
far blocks (`2 · len ≤ |t - p|`, `len ≥ 1`) plus one middle block `[A, B)` of length `≤ 8`, which is
empty, far, or near (`2 ≤ len ≤ 8`, `|t - A| < 2 len`).  The `blockInt` values add up to the full
integral `blockInt … 0 n`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem pow_cover (n m : ℕ) (hm : m = Nat.log 2 n + 1) : (n : ℝ) + 1 ≤ 2 ^ m := by
  have h : n < 2 ^ m := by rw [hm]; exact Nat.lt_pow_succ_log_self (by norm_num) n
  have : n + 1 ≤ 2 ^ m := h
  exact_mod_cast this

theorem l53_tiling (a b t w z : ℝ) (l n : ℕ) (hn : 2 ≤ n) :
    ∃ (Lf : List (ℕ × ℕ)) (mid : ℕ × ℕ),
      Lf.length ≤ 7 * (Nat.log 2 n + 1) ∧
      (∀ q ∈ Lf, 1 ≤ q.2 ∧ 2 * (q.2 : ℝ) ≤ |t - (q.1 : ℝ)| ∧ q.2 ≤ n) ∧
      (mid.2 = 0 ∨ (1 ≤ mid.2 ∧ 2 * (mid.2 : ℝ) ≤ |t - (mid.1 : ℝ)|) ∨
        (2 ≤ mid.2 ∧ mid.2 ≤ 8 ∧ |t - (mid.1 : ℝ)| < 2 * (mid.2 : ℝ))) ∧
      mid.2 ≤ 8 ∧ mid.2 ≤ n ∧
      (Lf.map fun q => blockInt a b t w z l q.1 q.2).sum + blockInt a b t w z l mid.1 mid.2 =
        blockInt a b t w z l 0 n := by
  classical
  set m : ℕ := Nat.log 2 n + 1 with hm
  set z0 : ℕ := ⌊t⌋₊ with hz0
  set A : ℕ := min n (z0 - 3) with hA
  set B : ℕ := min n (z0 + 5) with hB
  have hAB : A ≤ B := by omega
  have hBn : B ≤ n := min_le_left _ _
  have hcover := pow_cover n m hm
  -- left tiling
  obtain ⟨Ll, hLl, hLlf, hLls⟩ : ∃ L : List (ℕ × ℕ), L.length ≤ 3 * m ∧
      (∀ q ∈ L, 1 ≤ q.2 ∧ 2 * (q.2 : ℝ) ≤ |t - (q.1 : ℝ)| ∧ q.2 ≤ A) ∧
      (L.map fun q => blockInt a b t w z l q.1 q.2).sum = blockInt a b t w z l 0 A := by
    rcases Nat.eq_zero_or_pos A with h0 | hpos
    · refine ⟨[], by simp, by simp, ?_⟩
      rw [h0]; simp [blockInt_len_zero]
    · have hz4 : 4 ≤ z0 := by omega
      have hzt : (z0 : ℝ) ≤ t := by
        apply Nat.floor_le
        have : 0 < ⌊t⌋₊ := by omega
        have := Nat.floor_pos.1 this
        linarith
      have hAle : (A : ℝ) ≤ (z0 : ℝ) - 3 := by
        have : A ≤ z0 - 3 := min_le_right _ _
        have h' : (A : ℝ) + 3 ≤ z0 := by exact_mod_cast (by omega : A + 3 ≤ z0)
        linarith
      have hu3 : 3 ≤ t - (A : ℝ) := by linarith
      have hAn : (A : ℝ) ≤ n := by exact_mod_cast min_le_left _ _
      refine greedy_left a b t w z l (3 * m) A (t - (A : ℝ)) hu3 rfl ?_
      have hpow : (2 : ℝ) ^ m ≤ (4 / 3 : ℝ) ^ (3 * m) := by
        rw [pow_mul]
        exact pow_le_pow_left₀ (by norm_num) (by norm_num) m
      have h1 : (A : ℝ) + (t - A) = t := by ring
      have h2 : t ≤ (A + 1 : ℝ) * (t - A) := by nlinarith
      calc (A : ℝ) + (t - A) = t := h1
        _ ≤ (A + 1 : ℝ) * (t - A) := h2
        _ ≤ (2 : ℝ) ^ m * (t - A) := by
            apply mul_le_mul_of_nonneg_right _ (by linarith)
            linarith
        _ ≤ (4 / 3 : ℝ) ^ (3 * m) * (t - A) :=
            mul_le_mul_of_nonneg_right hpow (by linarith)
  -- right tiling
  obtain ⟨Lr, hLr, hLrf, hLrs⟩ : ∃ L : List (ℕ × ℕ), L.length ≤ 4 * m ∧
      (∀ q ∈ L, 1 ≤ q.2 ∧ 2 * (q.2 : ℝ) ≤ |t - (q.1 : ℝ)| ∧ q.2 ≤ n - B) ∧
      (L.map fun q => blockInt a b t w z l q.1 q.2).sum = blockInt a b t w z l B (n - B) := by
    rcases Nat.eq_zero_or_pos (n - B) with h0 | hpos
    · refine ⟨[], by simp, by simp, ?_⟩
      rw [h0]; simp [blockInt_len_zero]
    · have hBeq : B = z0 + 5 := by
        have : B < n := by omega
        omega
      have ht1 : t < (z0 : ℝ) + 1 := by
        have := Nat.lt_floor_add_one t
        simpa [hz0] using this
      have hu3 : 3 ≤ (B : ℝ) - t := by
        have : (B : ℝ) = z0 + 5 := by exact_mod_cast hBeq
        linarith
      have hz0t : 0 ≤ t ∨ t < 0 := le_or_gt 0 t
      have hrn : ((n - B : ℕ) : ℝ) ≤ n := by exact_mod_cast Nat.sub_le n B
      refine greedy_right a b t w z l (4 * m) B (n - B) ((B : ℝ) - t) hu3 rfl ?_
      have hpow : (2 : ℝ) ^ m ≤ (5 / 4 : ℝ) ^ (4 * m) := by
        rw [pow_mul]
        exact pow_le_pow_left₀ (by norm_num) (by norm_num) m
      have hu0 : 0 < (B : ℝ) - t := by linarith
      calc ((n - B : ℕ) : ℝ) + ((B : ℝ) - t) ≤ (((n - B : ℕ) : ℝ) + 1) * ((B : ℝ) - t) := by nlinarith
        _ ≤ (2 : ℝ) ^ m * ((B : ℝ) - t) := by
            apply mul_le_mul_of_nonneg_right _ hu0.le
            linarith
        _ ≤ (5 / 4 : ℝ) ^ (4 * m) * ((B : ℝ) - t) := mul_le_mul_of_nonneg_right hpow hu0.le
  refine ⟨Ll ++ Lr, (A, B - A), ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [List.length_append]; omega
  · intro q hq
    rcases List.mem_append.1 hq with h | h
    · exact ⟨(hLlf q h).1, (hLlf q h).2.1, (hLlf q h).2.2.trans (min_le_left _ _)⟩
    · exact ⟨(hLrf q h).1, (hLrf q h).2.1, (hLrf q h).2.2.trans (Nat.sub_le _ _)⟩
  · simp only
    have hz : (z0 : ℝ) ≤ t ∨ z0 = 0 := by
      by_cases h0 : z0 = 0
      · exact Or.inr h0
      · left
        apply Nat.floor_le
        have := Nat.floor_pos.1 (Nat.pos_of_ne_zero h0)
        linarith
    by_cases hlen0 : B - A = 0
    · exact Or.inl hlen0
    by_cases hfar : 2 * ((B - A : ℕ) : ℝ) ≤ |t - (A : ℝ)|
    · exact Or.inr (Or.inl ⟨by omega, hfar⟩)
    · right; right
      have hlen2 : 2 ≤ B - A := by
        by_contra hlt
        have h1 : B - A = 1 := by omega
        apply hfar
        have hz4 : 4 ≤ z0 := by omega
        have hAeq : A = z0 - 3 := by omega
        have hzt : (z0 : ℝ) ≤ t := by
          rcases hz with h | h
          · exact h
          · omega
        have hAr : (A : ℝ) + 3 = z0 := by exact_mod_cast (by omega : A + 3 = z0)
        rw [h1, abs_of_nonneg (by linarith)]
        norm_num
        linarith
      exact ⟨hlen2, by omega, not_le.1 hfar⟩
  · simp only; omega
  · simp only; omega
  · simp only [List.map_append, List.sum_append]
    rw [hLls, hLrs]
    have : n = A + (B - A) + (n - B) := by omega
    conv_rhs => rw [this, blockInt_add, blockInt_add]
    have h2 : A + (B - A) = B := by omega
    rw [h2]; ring

end ThreeTen
end DirichletDivisor
