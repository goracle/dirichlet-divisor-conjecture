import DirichletDivisor.FrequencyLocalized.LinCoefSize

/-!
# Size of the amplitude `γ` of the schedule terms
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem coeffQ_lam_le (B : ℕ) (hB : 0 < B) (s : RecipState) (hlow : 1 / (2 * (B : ℝ)) ≤ |(schedLevel s).τ' s|) :
    0 ≤ (coeffQ (schedLevel s) s).1 ∧ (coeffQ (schedLevel s) s).1 ≤ B := by
  have hB1 : (1 : ℝ) ≤ B := by exact_mod_cast hB
  have hBp : (0 : ℝ) < B := by linarith
  have hx : (1 / (B : ℝ)) ^ 2 ≤ 2 * |(schedLevel s).τ' s| := by
    have h1 : 1 / (B : ℝ) ≤ 1 := by rw [div_le_one hBp]; exact hB1
    have h2 : (1 / (B : ℝ)) ^ 2 ≤ 1 / (B : ℝ) := by nlinarith [show 0 ≤ 1 / (B : ℝ) by positivity]
    have : 1 / (B : ℝ) = 2 * (1 / (2 * (B : ℝ))) := by field_simp
    linarith
  have key : ∀ y : ℝ, (1 / (B : ℝ)) ^ 2 ≤ y → 0 ≤ 1 / Real.sqrt y ∧ 1 / Real.sqrt y ≤ B := by
    intro y hy
    have hs : 1 / (B : ℝ) ≤ Real.sqrt y := Real.le_sqrt_of_sq_le hy
    have hp : 0 < 1 / (B : ℝ) := by positivity
    refine ⟨by positivity, ?_⟩
    rw [div_le_iff₀ (lt_of_lt_of_le hp hs)]
    calc (1 : ℝ) = B * (1 / B) := by field_simp
      _ ≤ B * Real.sqrt y := mul_le_mul_of_nonneg_left hs hBp.le
  unfold coeffQ
  split_ifs with h
  · rw [abs_of_pos h] at hx; exact key _ hx
  · have : |(schedLevel s).τ' s| = -(schedLevel s).τ' s := abs_of_nonpos (not_lt.1 h)
    rw [this] at hx; exact key _ hx

theorem pfx_lam_le (B bB : ℕ) (hB : 0 < B) (hBb : B ≤ 2 ^ bB) (s0 : RecipState) (h : RatInv B s0)
    (n0 L : ℕ) (hL : 0 < schedLens s0 n0 L) :
    ∀ l ≤ L, 0 ≤ (pfxQ s0 l).1 ∧ (pfxQ s0 l).1 ≤ 2 ^ (bB * l) := by
  intro l
  induction l with
  | zero => intro _; simp [pfxQ]
  | succ l ih =>
    intro hl
    obtain ⟨h0, h1⟩ := ih (by omega)
    have hlow : 1 / (2 * (B : ℝ)) ≤ |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := by
      rcases tau_low_of_ratInv B (schedStates s0 l) (ratInv_states B hB s0 h l) with h' | h'
      · exact absurd h' (abs_pos.1 (tau_pos_of_lens s0 n0 L hL l (by omega)))
      · exact h'
    obtain ⟨c0, c1⟩ := coeffQ_lam_le B hB _ hlow
    have hBr : (B : ℝ) ≤ 2 ^ bB := by exact_mod_cast hBb
    have e : (pfxQ s0 (l + 1)).1 = (pfxQ s0 l).1 * (coeffQ (schedLevel (schedStates s0 l)) (schedStates s0 l)).1 := by
      unfold pfxQ; rw [Finset.prod_range_succ]
    rw [e]
    refine ⟨mul_nonneg h0 c0, ?_⟩
    calc (pfxQ s0 l).1 * _ ≤ 2 ^ (bB * l) * 2 ^ bB :=
          mul_le_mul h1 (c1.trans hBr) c0 (by positivity)
      _ = 2 ^ (bB * (l + 1)) := by rw [← pow_add]; ring_nf

theorem lvTerm_gamma_bits (B bB : ℕ) (hB : 0 < B) (hBb : B ≤ 2 ^ bB) (s0 : RecipState) (h : RatInv B s0)
    (n0 L Rn : ℕ) (hL : 0 < schedLens s0 n0 L) (hn : n0 ≤ 2 ^ Rn) (l : ℕ) (hl : l < L) :
    ‖(lvTerm1 s0 n0 l).γ‖ ≤ 2 ^ (bB * Rn) ∧ ‖(lvTerm2 s0 l).γ‖ ≤ 2 ^ (bB * Rn) := by
  have hlR : l ≤ Rn := (Nat.le_of_lt hl).trans (levels_le_bits s0 n0 L Rn hL hn)
  obtain ⟨p0, p1⟩ := pfx_lam_le B bB hB hBb s0 h n0 L hL l hl.le
  have p2 : |(pfxQ s0 l).1| ≤ 2 * 2 ^ (bB * Rn) := by
    rw [abs_of_nonneg p0]
    have := p1.trans (pow_le_pow_right₀ (by norm_num) (Nat.mul_le_mul_left bB hlR) : (2:ℝ) ^ (bB * l) ≤ 2 ^ (bB * Rn))
    have : (0:ℝ) ≤ 2 ^ (bB * Rn) := by positivity
    linarith
  have := lvTerm_gamma_le s0 n0 l _ p2
  constructor <;> linarith [this.1, this.2]

end ThreeTen
end DirichletDivisor
