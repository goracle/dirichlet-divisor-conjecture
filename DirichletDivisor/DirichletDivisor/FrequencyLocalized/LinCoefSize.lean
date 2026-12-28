import DirichletDivisor.FrequencyLocalized.MomLeaf

/-!
# Size of the linear phase coefficient `b1` along the schedule
-/

namespace DirichletDivisor
namespace ThreeTen

theorem alpha_bits (B bB : ℕ) (hB : 0 < B) (hBb : B ≤ 2 ^ bB) (s0 : RecipState) (h : RatInv B s0)
    (n0 L Rn a : ℕ) (hL : 0 < schedLens s0 n0 L) (hn : n0 ≤ 2 ^ Rn) (hα : |s0.2.1| ≤ 2 ^ a) :
    ∀ l ≤ L, |(schedStates s0 l).2.1| ≤ 2 ^ (bB * Rn + a) := by
  intro l hl
  have hLR := levels_le_bits s0 n0 L Rn hL hn
  have h1 := alpha_states_le B hB s0 h n0 L hL l hl
  have hBr : (B : ℝ) ≤ 2 ^ bB := by exact_mod_cast hBb
  have hBp : (B : ℝ) ^ l ≤ 2 ^ (bB * Rn) := by
    calc (B : ℝ) ^ l ≤ ((2 : ℝ) ^ bB) ^ l := pow_le_pow_left₀ (Nat.cast_nonneg _) hBr _
      _ = 2 ^ (bB * l) := by rw [← pow_mul]
      _ ≤ 2 ^ (bB * Rn) := pow_le_pow_right₀ (by norm_num) (Nat.mul_le_mul_left _ (by omega))
  calc _ ≤ (B : ℝ) ^ l * |s0.2.1| := h1
    _ ≤ 2 ^ (bB * Rn) * 2 ^ a := mul_le_mul hBp hα (abs_nonneg _) (by positivity)
    _ = _ := by rw [← pow_add]

theorem a1_abs_le (B bB : ℕ) (hB : 0 < B) (hBb : B ≤ 2 ^ bB) (s0 : RecipState) (h : RatInv B s0)
    (n0 L Rn a : ℕ) (hL : 0 < schedLens s0 n0 L) (hn : n0 ≤ 2 ^ Rn) (hα : |s0.2.1| ≤ 2 ^ a)
    (j : ℕ) (hj : j < L) :
    |(coeffQ (schedLevel (schedStates s0 j)) (schedStates s0 j)).2.2.1| ≤ 2 ^ (bB * Rn + a + bB) := by
  have hαj := alpha_bits B bB hB hBb s0 h n0 L Rn a hL hn hα j hj.le
  have hlow := tau_low_of_lens B hB s0 h n0 L hL j hj
  have hpos := tau_pos_of_lens s0 n0 L hL j hj
  have hz := schedLevel_z'_abs_le (schedStates s0 j)
  have hBr : (B : ℝ) ≤ 2 ^ bB := by exact_mod_cast hBb
  have hBp : (0 : ℝ) < B := by exact_mod_cast hB
  set τ' := (schedLevel (schedStates s0 j)).τ' (schedStates s0 j) with hτ'
  set z' := (schedLevel (schedStates s0 j)).z' (schedStates s0 j) with hz'
  have hinv : 1 / |τ'| ≤ 2 * 2 ^ bB := by
    rw [div_le_iff₀ hpos]
    have := mul_le_mul_of_nonneg_left hlow (by positivity : (0 : ℝ) ≤ 2 * 2 ^ bB)
    have e : 2 * (B : ℝ) * (1 / (2 * B)) = 1 := by field_simp
    nlinarith [pow_pos (by norm_num : (0 : ℝ) < 2) bB]
  have key : |-(2 * z' * (schedStates s0 j).2.1) / (4 * τ')| ≤ 2 ^ (bB * Rn + a + bB) := by
    have e : |-(2 * z' * (schedStates s0 j).2.1) / (4 * τ')| =
        2 * |z'| * |(schedStates s0 j).2.1| / (4 * |τ'|) := by
      simp only [abs_div, abs_neg, abs_mul]; norm_num
    rw [e, div_le_iff₀ (by positivity)]
    have h1 : 2 * |z'| * |(schedStates s0 j).2.1| ≤ 2 ^ (bB * Rn + a) := by
      nlinarith [abs_nonneg z', abs_nonneg (schedStates s0 j).2.1]
    have h2 : (1 : ℝ) ≤ 2 ^ bB * (2 * |τ'|) := by
      have : 1 ≤ 2 * 2 ^ bB * |τ'| := by
        have := (div_le_iff₀ hpos).1 hinv; linarith
      nlinarith
    have hP : (0 : ℝ) < 2 ^ (bB * Rn + a) := by positivity
    calc 2 * |z'| * |(schedStates s0 j).2.1| ≤ 2 ^ (bB * Rn + a) := h1
      _ ≤ 2 ^ (bB * Rn + a) * (2 ^ bB * (2 * |τ'|)) := by nlinarith
      _ = 2 ^ (bB * Rn + a + bB) * (4 * |τ'|) / 2 := by rw [pow_add]; ring
      _ ≤ 2 ^ (bB * Rn + a + bB) * (4 * |τ'|) := by nlinarith [pow_pos (by norm_num : (0 : ℝ) < 2) (bB * Rn + a + bB), abs_nonneg τ']
  unfold coeffQ
  split_ifs <;> exact key

theorem pfx_a1_abs_le (B bB : ℕ) (hB : 0 < B) (hBb : B ≤ 2 ^ bB) (s0 : RecipState) (h : RatInv B s0)
    (n0 L Rn a : ℕ) (hL : 0 < schedLens s0 n0 L) (hn : n0 ≤ 2 ^ Rn) (hα : |s0.2.1| ≤ 2 ^ a)
    (l : ℕ) (hl : l ≤ L) :
    |(pfxQ s0 l).2.2.1| ≤ 2 ^ (bB * Rn + a + bB + Rn) := by
  have hLR := levels_le_bits s0 n0 L Rn hL hn
  unfold pfxQ
  calc |∑ j ∈ Finset.range l, (coeffQ (schedLevel (schedStates s0 j)) (schedStates s0 j)).2.2.1|
      ≤ ∑ j ∈ Finset.range l, |(coeffQ (schedLevel (schedStates s0 j)) (schedStates s0 j)).2.2.1| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ Finset.range l, (2 : ℝ) ^ (bB * Rn + a + bB) :=
        Finset.sum_le_sum (fun j hj => a1_abs_le B bB hB hBb s0 h n0 L Rn a hL hn hα j
          (by have := Finset.mem_range.1 hj; omega))
    _ = l * 2 ^ (bB * Rn + a + bB) := by simp
    _ ≤ 2 ^ Rn * 2 ^ (bB * Rn + a + bB) := by
        apply mul_le_mul_of_nonneg_right _ (by positivity)
        have : (l : ℝ) ≤ Rn := by exact_mod_cast (by omega : l ≤ Rn)
        exact this.trans (by exact_mod_cast (Nat.lt_two_pow_self (n := Rn)).le)
    _ = _ := by rw [← pow_add]; congr 1; omega

theorem lvKT1_b1_abs (d : RecipLevel) (s : RecipState) (m n : ℕ) :
    |(lvKT1 d s m n).b1| = |(n : ℝ) - 1 / 2| * |s.2.1| := by
  unfold lvKT1; split_ifs <;> simp [btPos, btNeg, abs_mul, abs_neg]

theorem lvTerm1_b1_le (B bB : ℕ) (hB : 0 < B) (hBb : B ≤ 2 ^ bB) (s0 : RecipState) (h : RatInv B s0)
    (n0 L Rn a : ℕ) (hL : 0 < schedLens s0 n0 L) (hn : n0 ≤ 2 ^ Rn) (hα : |s0.2.1| ≤ 2 ^ a)
    (l : ℕ) (hl : l < L) :
    |(lvTerm1 s0 n0 l).b1| ≤ 2 ^ (bB * Rn + a + bB + Rn + 2) ∧
    |(lvTerm2 s0 l).b1| ≤ 2 ^ (bB * Rn + a + bB + Rn + 2) := by
  have hp := pfx_a1_abs_le B bB hB hBb s0 h n0 L Rn a hL hn hα l hl.le
  have hαl := alpha_bits B bB hB hBb s0 h n0 L Rn a hL hn hα l hl.le
  have hn0 : (n0 : ℝ) ≤ 2 ^ Rn := by exact_mod_cast hn
  have hl0 : (schedLens s0 n0 l : ℝ) ≤ n0 := by
    exact_mod_cast schedLens_anti s0 n0 (Nat.zero_le l)
  have hq : (1 : ℝ) ≤ 2 ^ Rn := one_le_pow₀ (by norm_num)
  have hX : (0 : ℝ) < 2 ^ (bB * Rn + a) := by positivity
  have hterm : ∀ n : ℕ, (n : ℝ) ≤ 2 ^ Rn →
      |(n : ℝ) - 1 / 2| * |(schedStates s0 l).2.1| ≤ 2 ^ (bB * Rn + a + bB + Rn + 1) := by
    intro n hn'
    have h1 : |(n : ℝ) - 1 / 2| ≤ 2 ^ Rn + 1 := by
      rw [abs_le]; constructor <;> nlinarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    have e : (2 : ℝ) ^ (bB * Rn + a + bB + Rn + 1) = 2 ^ (bB * Rn + a) * 2 ^ bB * 2 ^ Rn * 2 := by
      rw [pow_succ, pow_add, pow_add, pow_add]
    have hb1 : (1 : ℝ) ≤ 2 ^ bB := one_le_pow₀ (by norm_num)
    calc |(n : ℝ) - 1 / 2| * |(schedStates s0 l).2.1| ≤ (2 ^ Rn + 1) * 2 ^ (bB * Rn + a) :=
          mul_le_mul h1 hαl (abs_nonneg _) (by positivity)
      _ ≤ _ := by
          rw [e]
          have h3 : (2 : ℝ) ^ (bB * Rn + a) * 2 ^ Rn * 1 ≤ 2 ^ (bB * Rn + a) * 2 ^ Rn * 2 ^ bB :=
            mul_le_mul_of_nonneg_left hb1 (by positivity)
          have h4 : (2 : ℝ) ^ (bB * Rn + a) * 1 ≤ 2 ^ (bB * Rn + a) * 2 ^ Rn :=
            mul_le_mul_of_nonneg_left hq hX.le
          nlinarith
  have hpf : |(pfxQ s0 l).2.2.1| ≤ 2 ^ (bB * Rn + a + bB + Rn + 1) :=
    hp.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have hfin : ∀ x y : ℝ, |x| ≤ 2 ^ (bB * Rn + a + bB + Rn + 1) → |y| ≤ 2 ^ (bB * Rn + a + bB + Rn + 1) →
      |x + y| ≤ 2 ^ (bB * Rn + a + bB + Rn + 2) := by
    intro x y hx hy
    have e : (2 : ℝ) ^ (bB * Rn + a + bB + Rn + 2) = 2 * 2 ^ (bB * Rn + a + bB + Rn + 1) := by
      rw [pow_succ _ (bB * Rn + a + bB + Rn + 1)]; ring
    rw [e]; exact (abs_add_le x y).trans (by linarith)
  constructor
  · unfold lvTerm1 KTd.mulPhase
    simp only
    rw [show (pfxQ s0 l).2.2.1 + _ = _ from rfl]
    refine hfin _ _ hpf ?_
    rw [lvKT1_b1_abs]
    exact hterm _ (hl0.trans hn0)
  · unfold lvTerm2 KTd.mulPhase lvKT2 KTd.scale
    simp only
    refine hfin _ _ hpf ?_
    rw [lvKT1_b1_abs]
    exact (hterm 0 (by simpa using hq.trans' (by norm_num))).trans le_rfl |>.trans (by simpa using le_rfl)

end ThreeTen
end DirichletDivisor
