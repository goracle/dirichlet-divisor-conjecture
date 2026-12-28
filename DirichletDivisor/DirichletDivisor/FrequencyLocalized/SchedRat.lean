import DirichletDivisor.FrequencyLocalized.RatHeight
import DirichletDivisor.FrequencyLocalized.TermBandsSize

/-!
# Rational heights along the reciprocity schedule
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `τ'` at a state with `RatInv B` has height `bB + 1` when `B ≤ 2^bB`. -/
theorem tau'_ratH (B bB : ℕ) (hBb : B ≤ 2 ^ bB) (s : RecipState) (h : RatInv B s) :
    RatH (bB + 1) ((schedLevel s).τ' s) := by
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
  have h1 := abs_sub_round (2 * s.2.2)
  have h2 : |(r : ℝ)| ≤ b / 2 := by
    have : (r : ℝ) = (2 * s.2.2 - A) * b := by rw [hr]; push_cast; rw [hw]; field_simp
    rw [this, abs_mul, abs_of_pos hbr]
    nlinarith [h1, abs_nonneg (2 * s.2.2 - A)]
  have hrn : r.natAbs ≤ b := by
    have : (r.natAbs : ℝ) ≤ b := by
      rw [Nat.cast_natAbs]; push_cast; linarith [abs_nonneg (r : ℝ)]
    exact_mod_cast this
  refine ⟨r, 2 * b, by omega, by rw [hτ']; push_cast; rfl, ?_, ?_⟩
  · calc r.natAbs ≤ b := hrn
      _ ≤ 2 ^ bB := hbB.trans hBb
      _ ≤ 2 ^ (bB + 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
  · calc 2 * b ≤ 2 * 2 ^ bB := Nat.mul_le_mul_left _ (hbB.trans hBb)
      _ = 2 ^ (bB + 1) := by ring

/-- `2|τ'|` has height `bB + 1` as well; `α` grows by `bB + 1` bits per level. -/
theorem alpha_ratH (B bB : ℕ) (hB : 0 < B) (hBb : B ≤ 2 ^ bB) (s0 : RecipState) (h : RatInv B s0)
    (n0 L H0 : ℕ) (hL : 0 < schedLens s0 n0 L) (hα : RatH H0 s0.2.1) :
    ∀ l ≤ L, RatH (H0 + l * (2 * bB + 2)) (schedStates s0 l).2.1 := by
  intro l
  induction l with
  | zero => intro _; simpa [schedStates] using hα
  | succ l ih =>
    intro hl
    have h1 := ih (by omega)
    have ht := tau'_ratH B bB hBb _ (ratInv_states B hB s0 h l)
    have hne : (schedLevel (schedStates s0 l)).τ' (schedStates s0 l) ≠ 0 := by
      have := tau_pos_of_lens s0 n0 L hL l (by omega)
      intro h0; rw [h0] at this; simp at this
    have habs : (2 * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) ≠ 0 := by
      have := tau_pos_of_lens s0 n0 L hL l (by omega)
      positivity
    have h2 : RatH (bB + 1 + (bB + 1)) (2 * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) :=
      (RatH.nat 2 1 (by norm_num) |>.mono (by omega : 1 ≤ bB + 1)).mul ht.abs
    have h3 := h1.div_nonzero h2 habs
    simp only [schedStates, RecipLevel.next2]
    refine h3.mono ?_
    nlinarith

end ThreeTen
end DirichletDivisor
