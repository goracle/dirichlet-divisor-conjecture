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

namespace DirichletDivisor
namespace ThreeTen

theorem RatH.sq {h : ℕ} {x : ℝ} (hx : RatH h x) : RatH (h + h) (x ^ 2) := by
  rw [pow_two]; exact hx.mul hx

/-- `-(β²)/(4τ)` for rational `β`, `τ ≠ 0`. -/
theorem quadBd_ratH {hb ht : ℕ} {β τ : ℝ} (hβ : RatH hb β) (hτ : RatH ht τ) (h0 : τ ≠ 0) :
    RatH ((hb + hb) + (ht + 2)) (-(β ^ 2) / (4 * τ)) := by
  have h4 : RatH (ht + 2) (4 * τ) := by
    have := (RatH.nat 4 2 (by norm_num)).mul hτ
    exact this.mono (by omega)
  have hne : 4 * τ ≠ 0 := by positivity
  rw [neg_div]
  exact (hβ.sq.div_nonzero h4 hne).neg

/-- Quadratic coefficient `a2_j = -(α_j²)/(4τ'_j)` at level `j < L`. -/
theorem a2_ratH (B bB : ℕ) (hB : 0 < B) (hBb : B ≤ 2 ^ bB) (s0 : RecipState) (h : RatInv B s0)
    (n0 L H0 : ℕ) (hL : 0 < schedLens s0 n0 L) (hα : RatH H0 s0.2.1) (j : ℕ) (hj : j < L) :
    RatH ((H0 + L * (2 * bB + 2)) + (H0 + L * (2 * bB + 2)) + (bB + 1 + 2))
      ((coeffQ (schedLevel (schedStates s0 j)) (schedStates s0 j)).2.2.2) := by
  have hα' := (alpha_ratH B bB hB hBb s0 h n0 L H0 hL hα j hj.le).mono
    (by nlinarith : H0 + j * (2 * bB + 2) ≤ H0 + L * (2 * bB + 2))
  have ht := tau'_ratH B bB hBb _ (ratInv_states B hB s0 h j)
  have hne : (schedLevel (schedStates s0 j)).τ' (schedStates s0 j) ≠ 0 := by
    have := tau_pos_of_lens s0 n0 L hL j hj
    intro h0; rw [h0] at this; simp at this
  have key := quadBd_ratH hα' ht hne
  unfold coeffQ
  split_ifs <;> exact key

/-- The accumulated quadratic coefficient `Σ_{j<l} a2_j`. -/
theorem pfx_a2_ratH (B bB : ℕ) (hB : 0 < B) (hBb : B ≤ 2 ^ bB) (s0 : RecipState) (h : RatInv B s0)
    (n0 L H0 : ℕ) (hL : 0 < schedLens s0 n0 L) (hα : RatH H0 s0.2.1) (l : ℕ) (hl : l ≤ L) :
    RatH (L * (((H0 + L * (2 * bB + 2)) + (H0 + L * (2 * bB + 2)) + (bB + 1 + 2)) + 1))
      ((pfxQ s0 l).2.2.2) := by
  unfold pfxQ
  have hs := RatH.sum l (fun j => (coeffQ (schedLevel (schedStates s0 j)) (schedStates s0 j)).2.2.2)
    ((H0 + L * (2 * bB + 2)) + (H0 + L * (2 * bB + 2)) + (bB + 1 + 2))
    (fun j hj => a2_ratH B bB hB hBb s0 h n0 L H0 hL hα j (by omega))
  exact hs.mono (Nat.mul_le_mul_right _ hl)

theorem lvTerm1_b2 (s0 : RecipState) (n0 l : ℕ) : (lvTerm1 s0 n0 l).b2 = (pfxQ s0 l).2.2.2 := by
  unfold lvTerm1 KTd.mulPhase lvKT1
  split_ifs <;> simp [btPos, btNeg]

theorem lvTerm2_b2 (s0 : RecipState) (l : ℕ) : (lvTerm2 s0 l).b2 = (pfxQ s0 l).2.2.2 := by
  unfold lvTerm2 KTd.mulPhase lvKT2 KTd.scale lvKT1
  split_ifs <;> simp [btPos, btNeg]

/-- Height constant of the quadratic coefficient `q2 + b2`. -/
def hQ2 (hq2 H0 L bB : ℕ) : ℕ :=
  hq2 + L * (((H0 + L * (2 * bB + 2)) + (H0 + L * (2 * bB + 2)) + (bB + 1 + 2)) + 1) + 1

theorem quadMain_ratH (B bB : ℕ) (hB : 0 < B) (hBb : B ≤ 2 ^ bB) (s0 : RecipState) (h : RatInv B s0)
    (n0 L H0 hq2 : ℕ) (hL : 0 < schedLens s0 n0 L) (hα : RatH H0 s0.2.1) (q2 : ℝ) (hq : RatH hq2 q2)
    (l : ℕ) (hl : l ≤ L) (b2 : ℝ) (hb2 : b2 = (pfxQ s0 l).2.2.2) :
    RatH (hQ2 hq2 H0 L bB) (q2 + b2) := by
  rw [hb2]
  exact hq.add (pfx_a2_ratH B bB hB hBb s0 h n0 L H0 hL hα l hl)

/-- With one more boundary-term quadratic piece `±bdA2`. -/
theorem quadBd_total_ratH {hq : ℕ} {q2 b2 β τ : ℝ} {hb2 hbeta ht : ℕ} (hqq : RatH hq q2)
    (hb : RatH hb2 b2) (hβ : RatH hbeta β) (hτ : RatH ht τ) (h0 : τ ≠ 0) (sgn : Bool) :
    RatH (hq + (hb2 + ((hbeta + hbeta) + (ht + 2)) + 1) + 1)
      (q2 + (b2 + (if sgn then -(-(β ^ 2) / (4 * τ)) else (-(β ^ 2) / (4 * τ))))) := by
  have hd := quadBd_ratH hβ hτ h0
  have : RatH ((hbeta + hbeta) + (ht + 2)) (if sgn then -(-(β ^ 2) / (4 * τ)) else (-(β ^ 2) / (4 * τ))) := by
    split_ifs
    · exact hd.neg
    · exact hd
  exact hqq.add (hb.add this)

end ThreeTen
end DirichletDivisor
