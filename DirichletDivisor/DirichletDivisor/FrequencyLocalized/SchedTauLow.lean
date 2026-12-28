import DirichletDivisor.FrequencyLocalized.SchedRemData

/-!
# Lower bound for `|τ'_l|` along the reciprocity schedule

If `2τ₀ = a/b` is rational with `b ≥ 1`, then `w_l = 2τ_l` stays rational with denominator at most
`b`, and `|τ'_l| = 0` or `|τ'_l| ≥ 1/(2b)` for every level (the map `w ↦ -1/(w - round w)` is the
nearest-integer continued-fraction step, and denominators do not increase).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Rational invariant of the schedule: `2 τ_l = a/b` with `0 < b ≤ B`. -/
def RatInv (B : ℕ) (s : RecipState) : Prop :=
  ∃ (a : ℤ) (b : ℕ), 0 < b ∧ b ≤ B ∧ 2 * s.2.2 = (a : ℝ) / b

theorem ratInv_next2 (B : ℕ) (s : RecipState) (h : RatInv B s) (hB : 0 < B) :
    RatInv B ((schedLevel s).next2 s) := by
  obtain ⟨a, b, hb, hbB, hw⟩ := h
  have hbr : (0 : ℝ) < b := by exact_mod_cast hb
  set A : ℤ := round (2 * s.2.2) with hA
  set r : ℤ := a - A * b with hr
  have hτ' : (schedLevel s).τ' s = (r : ℝ) / (2 * b) := by
    unfold RecipLevel.τ' schedLevel
    show s.2.2 - (A : ℝ) / 2 = _
    rw [hr]; push_cast
    field_simp
    have : s.2.2 = (a : ℝ) / (2 * b) := by
      have h2 : (2 : ℝ) * s.2.2 = a / b := hw
      rw [show (a : ℝ) / (2 * b) = (a / b) / 2 by field_simp, ← h2]; ring
    rw [this]; field_simp
  by_cases h0 : r = 0
  · refine ⟨0, 1, one_pos, by omega, ?_⟩
    unfold RecipLevel.next2
    show 2 * (-1 / (4 * (schedLevel s).τ' s)) = _
    rw [hτ', h0]; simp
  · refine ⟨-(b : ℤ) * (if 0 < r then 1 else -1), r.natAbs, Int.natAbs_pos.2 h0, ?_, ?_⟩
    · have h1 := abs_sub_round (2 * s.2.2)
      have h2 : |(r : ℝ)| ≤ b / 2 := by
        have : (r : ℝ) = (2 * s.2.2 - A) * b := by rw [hr]; push_cast; rw [hw]; field_simp
        rw [this, abs_mul, abs_of_pos hbr]
        nlinarith [h1, abs_nonneg (2 * s.2.2 - A)]
      have : (r.natAbs : ℝ) ≤ b := by
        rw [Nat.cast_natAbs]; push_cast; linarith [abs_nonneg (r : ℝ)]
      exact le_trans (by exact_mod_cast this) hbB
    · unfold RecipLevel.next2
      show 2 * (-1 / (4 * (schedLevel s).τ' s)) = _
      rw [hτ']
      have hrr : (r : ℝ) ≠ 0 := by exact_mod_cast h0
      rw [Nat.cast_natAbs]
      rcases lt_or_gt_of_ne h0 with hn | hp
      · have : ¬ (0 < r) := by omega
        simp only [this, if_false]
        push_cast
        rw [abs_of_neg (by exact_mod_cast hn : (r : ℝ) < 0)]
        field_simp; norm_num
      · simp only [hp, if_true]
        push_cast
        rw [abs_of_pos (by exact_mod_cast hp : (0 : ℝ) < r)]
        field_simp; norm_num

theorem ratInv_states (B : ℕ) (hB : 0 < B) (s0 : RecipState) (h : RatInv B s0) (l : ℕ) :
    RatInv B (schedStates s0 l) := by
  induction l with
  | zero => exact h
  | succ l ih => exact ratInv_next2 B _ ih hB

theorem tau_low_of_ratInv (B : ℕ) (s : RecipState) (h : RatInv B s) :
    (schedLevel s).τ' s = 0 ∨ 1 / (2 * (B : ℝ)) ≤ |(schedLevel s).τ' s| := by
  obtain ⟨a, b, hb, hbB, hw⟩ := h
  have hbr : (0 : ℝ) < b := by exact_mod_cast hb
  set A : ℤ := round (2 * s.2.2) with hA
  set r : ℤ := a - A * b with hr
  have hτ' : (schedLevel s).τ' s = (r : ℝ) / (2 * b) := by
    unfold RecipLevel.τ' schedLevel
    show s.2.2 - (A : ℝ) / 2 = _
    rw [hr]; push_cast
    have : s.2.2 = (a : ℝ) / (2 * b) := by
      have h2 : (2 : ℝ) * s.2.2 = a / b := hw
      rw [show (a : ℝ) / (2 * b) = (a / b) / 2 by field_simp, ← h2]; ring
    rw [this]; field_simp
  by_cases h0 : r = 0
  · left; rw [hτ', h0]; simp
  · right
    rw [hτ', abs_div, abs_of_pos (by positivity : (0 : ℝ) < 2 * b)]
    have h1 : (1 : ℝ) ≤ |(r : ℝ)| := by
      rw [← Int.cast_abs]; exact_mod_cast Int.one_le_abs h0
    have hBr : (b : ℝ) ≤ B := by exact_mod_cast hbB
    have hBp : (0 : ℝ) < B := lt_of_lt_of_le hbr hBr
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith

/-- For every level before a positive length, `τ'_l ≠ 0`. -/
theorem tau_pos_of_lens (s0 : RecipState) (n0 L : ℕ) (hL : 0 < schedLens s0 n0 L) :
    ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := by
  intro l hl
  have h1 : 0 < schedLens s0 n0 (l + 1) := lt_of_lt_of_le hL (schedLens_anti s0 n0 hl)
  by_contra hcon
  have h0 : |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| = 0 :=
    le_antisymm (not_lt.1 hcon) (abs_nonneg _)
  have : schedLens s0 n0 (l + 1) = 0 := by
    simp [schedLens, schedLen, h0]
  omega

/-- Quantitative form: every level before a positive length has `|τ'_l| ≥ 1/(2B)`. -/
theorem tau_low_of_lens (B : ℕ) (hB : 0 < B) (s0 : RecipState) (h : RatInv B s0) (n0 L : ℕ)
    (hL : 0 < schedLens s0 n0 L) :
    ∀ l < L, 1 / (2 * (B : ℝ)) ≤ |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := by
  intro l hl
  have hp := tau_pos_of_lens s0 n0 L hL l hl
  rcases tau_low_of_ratInv B _ (ratInv_states B hB s0 h l) with h0 | h1
  · rw [h0] at hp; simp at hp
  · exact h1

/-- `α` grows by at most a factor `B` per level (while `τ'` is bounded below). -/
theorem alpha_states_le (B : ℕ) (hB : 0 < B) (s0 : RecipState) (h : RatInv B s0) (n0 L : ℕ)
    (hL : 0 < schedLens s0 n0 L) : ∀ l ≤ L, |(schedStates s0 l).2.1| ≤ (B : ℝ) ^ l * |s0.2.1| := by
  intro l
  induction l with
  | zero => intro _; simp [schedStates]
  | succ l ih =>
    intro hl
    have hlow := tau_low_of_lens B hB s0 h n0 L hL l (by omega)
    have hpos : (0 : ℝ) < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| :=
      tau_pos_of_lens s0 n0 L hL l (by omega)
    have hBr : (0 : ℝ) < B := by exact_mod_cast hB
    have step : |(schedStates s0 (l + 1)).2.1| = |(schedStates s0 l).2.1| /
        (2 * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) := by
      simp only [schedStates, RecipLevel.next2]
      rw [abs_div, abs_of_pos (by positivity : (0 : ℝ) < 2 * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|)]
    rw [step, div_le_iff₀ (by positivity)]
    have h1 := ih (by omega)
    have h2 : 1 ≤ 2 * (B : ℝ) * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := by
      have := mul_le_mul_of_nonneg_left hlow (by positivity : (0 : ℝ) ≤ 2 * B)
      have e : 2 * (B : ℝ) * (1 / (2 * B)) = 1 := by field_simp
      linarith
    calc |(schedStates s0 l).2.1| ≤ (B : ℝ) ^ l * |s0.2.1| := h1
      _ ≤ (B : ℝ) ^ l * |s0.2.1| * (2 * B * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) := by
          have : 0 ≤ (B : ℝ) ^ l * |s0.2.1| := by positivity
          nlinarith
      _ = (B : ℝ) ^ (l + 1) * |s0.2.1| * (2 * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) := by
          rw [pow_succ]; ring

/-- Level `z` and `τ` sizes after the first level. -/
theorem zt_states_le (B : ℕ) (hB : 0 < B) (s0 : RecipState) (h : RatInv B s0) (n0 L : ℕ)
    (hL : 0 < schedLens s0 n0 L) (l : ℕ) (hl : l < L) :
    |(schedStates s0 (l + 1)).1| ≤ B ∧ |(schedStates s0 (l + 1)).2.2| ≤ B := by
  have hlow := tau_low_of_lens B hB s0 h n0 L hL l hl
  have hpos := tau_pos_of_lens s0 n0 L hL l hl
  have hBr : (0 : ℝ) < B := by exact_mod_cast hB
  set τ' := |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| with hτ'
  have hz := schedLevel_z'_abs_le (schedStates s0 l)
  have hzz : (schedLevel (schedStates s0 l)).z' (schedStates s0 l) = (schedLevel (schedStates s0 l)).z' (schedStates s0 l) := rfl
  have hinv : 1 / (2 * τ') ≤ B := by
    rw [div_le_iff₀ (by positivity)]
    have := mul_le_mul_of_nonneg_left hlow (by positivity : (0 : ℝ) ≤ 2 * B)
    have e : 2 * (B : ℝ) * (1 / (2 * B)) = 1 := by field_simp
    nlinarith
  constructor
  · simp only [schedStates, RecipLevel.next2]
    rw [abs_div, abs_of_pos (by positivity : (0 : ℝ) < 2 * τ')]
    rw [div_le_iff₀ (by positivity)]
    have : (B : ℝ) * (2 * τ') ≥ 1 := by nlinarith [hinv, (by positivity : (0:ℝ) < 2 * τ'), div_mul_cancel₀ (1 : ℝ) (by positivity : (2 * τ') ≠ 0)]
    nlinarith
  · simp only [schedStates, RecipLevel.next2]
    rw [show |(-1 : ℝ) / (4 * (schedLevel (schedStates s0 l)).τ' (schedStates s0 l))| = 1 / (4 * τ') by
      rw [abs_div, abs_mul, abs_neg, abs_one, abs_of_pos (by norm_num : (0 : ℝ) < 4)]]
    have : 1 / (4 * τ') ≤ 1 / (2 * τ') := one_div_le_one_div_of_le (by positivity) (by nlinarith)
    linarith

end ThreeTen
end DirichletDivisor
