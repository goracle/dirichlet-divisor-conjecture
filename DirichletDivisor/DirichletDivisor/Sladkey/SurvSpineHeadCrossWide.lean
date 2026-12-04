import DirichletDivisor.Sladkey.DLSpineRootCrossSurvivalWide
import DirichletDivisor.Sladkey.SurvCtxWideG
import DirichletDivisor.Sladkey.DLSpine

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- Derive the 23/100 and 4/5 left-spine estimates from a wide head and
curvature up to the crossing node. -/
theorem left_head_spine_hKA_cross_survival_wide
    (n C : ℕ) (hn_pos : 0 < n) (head : Node)
    (hhead : LeftHeadWideG n C head)
    (A Rr : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (h0 : A 0 = head)
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (A (j + 1)) (Rr j))
    (t : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hcurv : ∀ j, j ≤ m → 25 * (A j).F.D ^ 3 < 4 * n)
    (hpEnd : ((A (m + 1)).F.p : ℝ) ≤ t / 4000) :
    (∀ j : ℕ, j ≤ m →
      ((A (j + 1)).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) /
          ((A (j + 1)).F.p : ℝ))) := by
  have hn : 0 < n := hn_pos
  obtain ⟨hI0, hp0, hh0⟩ :=
    leftHeadWideG_spine_start n C head hhead
  have Sf : IsLeftSpine n A (m + 1) :=
    isLeftSpine_of_chain n C (m + 1) A Rr w hI0 hp0 hh0 hst
  have hs0 := hst 0 (by omega)
  have hF0 := (step_branch_F n C (A 0) (A 1) (Rr 0) (w 0) hs0).1
  have hI1 : OffInv n (A 1) :=
    (step_branch_inv n C (A 0) (A 1) (Rr 0) (w 0) hs0 hI0 hp0).1
  have hp1 : 0 < (A 1).F.p := by
    rw [hF0, Farey.leftChild_p]
    exact hp0
  have hh1 : 1 ≤ (A 1).h := by
    have hpos := step_branch_pos n C (A 0) (A 1) (Rr 0) (w 0) hs0
    omega
  have S : IsLeftSpine n (fun j => A (j + 1)) m :=
    isLeftSpine_of_chain n C m (fun j => A (j + 1))
      (fun j => Rr (j + 1)) (fun j => w (j + 1))
      hI1 hp1 hh1 (fun j hj => hst (j + 1) (by omega))
  have hpconst : (A (m + 1)).F.p = (A 1).F.p :=
    (left_K_ge n (fun j => A (j + 1)) S m le_rfl).1
  have hp1t : ((A 1).F.p : ℝ) ≤ t / 4000 := by
    calc
      ((A 1).F.p : ℝ) = ((A (m + 1)).F.p : ℝ) := by
        exact_mod_cast hpconst.symm
      _ ≤ t / 4000 := hpEnd
  have hDpar : ∀ j, j < m →
      25 * ((A (j + 1)).F.D : ℝ) ^ 3 < 4 * (n : ℝ) := by
    intro j hj
    have h := hcurv (j + 1) (by omega)
    exact_mod_cast h
  rcases hhead with hroot | ⟨P, L0, w0, hP, hPI, hpP, hqP, hDP⟩
  · obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t', hs1, ht', ht3',
      hst', hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hwr, hhr,
      hsn, hN⟩ := hroot
    have hA0 : A 0 = mkRoot s wr h c1 c2 := h0.trans hN
    have hFroot : (A 0).F = rootS s := by
      rw [hA0]
      rfl
    have hrootp : ((A 0).F.p : ℝ) ≤ t / 4000 := by
      have hpEq : (A 0).F.p = (A 1).F.p := by
        have hpEq' := (left_K_ge n A Sf 1 (by omega)).1
        simpa using hpEq'
      exact (by exact_mod_cast hpEq).le.trans hp1t
    have hrootParams : t' = t :=
      (pow_left_inj₀ (by linarith) ht.le (by norm_num)).1 (ht3'.symm.trans ht3)
    have hrootp' : ((A 0).F.p : ℝ) ≤ t / 4000 := by
      exact hrootp
    exact dl_left_root_spine_hKA_cross_survival_wide n hn_pos s hs1
      (fun j => A j) Sf hFroot t ht ht4000 ht3 hrootp' hcurv
  · have hFA0 := (step_branch_F n C P L0 (A 0) w0 hP).2
    have hA1F := (step_branch_F n C (A 0) (A 1) (Rr 0) (w 0) hs0).1
    have hA1F' : (A 1).F = P.F.rightChild.leftChild := by
      rw [hA1F, hFA0]
    have hDPle : P.F.D ≤ (A 0).F.D := by
      rw [hFA0]
      exact (dl_farey_right_D_lt P.F).le
    have hDPcube : 25 * P.F.D ^ 3 < 4 * n := by
      have hpow := Nat.pow_le_pow_left hDPle 3
      have hmul := Nat.mul_le_mul_left 25 hpow
      exact lt_of_le_of_lt hmul (hcurv 0 (Nat.zero_le _))
    have hmoNat := dl_left_two_child_product P.F hDP hqP
    have hmo0 :
        50 ≤ ((A 1).F.p : ℝ) * ((A 1).F.q : ℝ) := by
      rw [hA1F']
      exact_mod_cast hmoNat
    have hA1q : (A 1).F.q = (A 0).F.D := by
      rw [hA1F, Farey.leftChild_q]
    have hA1qCube :
        ((A 1).F.q : ℝ) ^ 3 ≤ (25 / 144 : ℝ) * (n : ℝ) := by
      have hDcube : ((A 0).F.D : ℝ) ^ 3 < (4 / 25 : ℝ) * (n : ℝ) := by
        have hNat := hcurv 0 (Nat.zero_le _)
        exact_mod_cast hNat
      rw [hA1q]
      nlinarith [hDcube]
    have hDpar' : ∀ j, j < m →
        25 * ((A (j + 1)).F.D : ℝ) ^ 3 < 4 * (n : ℝ) :=
      hDpar
    exact left_hKA_entry_cross_survival_wide n hn_pos
      (fun j => A (j + 1)) S t ht ht3 hp1t hmo0 hA1qCube hDpar'

/-- Right-spine mirror of left_head_spine_hKA_cross_survival_wide. -/
theorem right_head_spine_hKA_cross_survival_wide
    (n C : ℕ) (hn_pos : 0 < n) (head : Node)
    (hhead : RightHeadWideG n C head)
    (A Ls : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (h0 : A 0 = head)
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (Ls j) (A (j + 1)))
    (t : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hcurv : ∀ j, j ≤ m → 25 * (A j).F.D ^ 3 < 4 * n)
    (hqEnd : ((A (m + 1)).F.q : ℝ) ≤ t / 4000) :
    (∀ j : ℕ, j ≤ m →
      ((A (j + 1)).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n)) /
          ((A (j + 1)).F.q : ℝ))) := by
  have hn : 0 < n := hn_pos
  obtain ⟨hI0, hp0, hq0, hw0⟩ :=
    rightHeadWideG_spine_start n C head hhead
  have Sf : IsRightSpine n A (m + 1) :=
    isRightSpine_of_chain n C (m + 1) A Ls w hI0 hp0 hq0 hw0 hst
  have hs0 := hst 0 (by omega)
  have hF0 := (step_branch_F n C (A 0) (Ls 0) (A 1) (w 0) hs0).2
  have hI1 : OffInv n (A 1) :=
    (step_branch_inv n C (A 0) (Ls 0) (A 1) (w 0) hs0 hI0 hp0).2
  have hp1 : 0 < (A 1).F.p := by
    rw [hF0, Farey.rightChild_p]
    exact lt_trans hq0 (A 0).F.q_lt_D.le
  have hq1 : 0 < (A 1).F.q := Sf.hq 1 (by omega)
  have hw1 : 1 ≤ (A 1).w := by
    have hpos := step_branch_pos n C (A 0) (Ls 0) (A 1) (w 0) hs0
    omega
  have S : IsRightSpine n (fun j => A (j + 1)) m :=
    isRightSpine_of_chain n C m (fun j => A (j + 1))
      (fun j => Ls (j + 1)) (fun j => w (j + 1))
      hI1 (Sf.hp 1 (by omega)) hq1 hw1
      (fun j hj => hst (j + 1) (by omega))
  have hqconst : (A (m + 1)).F.q = (A 1).F.q :=
    (right_K_ge n (fun j => A (j + 1)) S m le_rfl).1
  have hq1t : ((A 1).F.q : ℝ) ≤ t / 4000 := by
    calc
      ((A 1).F.q : ℝ) = ((A (m + 1)).F.q : ℝ) := by
        exact_mod_cast hqconst.symm
      _ ≤ t / 4000 := hqEnd
  have hDpar : ∀ j, j < m →
      25 * ((A (j + 1)).F.D : ℝ) ^ 3 < 4 * (n : ℝ) := by
    intro j hj
    have h := hcurv (j + 1) (by omega)
    exact_mod_cast h
  rcases hhead with hroot | ⟨P, R0, w0, hP, hPI, hpP, hqP, hDP⟩
  · obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t', hs1, ht', ht3',
      hst', hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hwr, hhr,
      hsn, hN⟩ := hroot
    have hA0 : A 0 = mkRoot s wr h c1 c2 := h0.trans hN
    have hFroot : (A 0).F = rootS s := by
      rw [hA0]
      rfl
    have hrootq : ((A 0).F.q : ℝ) ≤ t / 4000 := by
      have hqEq : (A 0).F.q = (A 1).F.q := by
        have hqEq' := (right_K_ge n A Sf 1 (by omega)).1
        simpa using hqEq'
      exact (by exact_mod_cast hqEq).le.trans hq1t
    exact dl_right_root_spine_hKA_cross_survival_wide n hn_pos s hs1
      (fun j => A j) Sf hFroot t ht ht4000 ht3 hrootq hcurv
  · have hFA0 := (step_branch_F n C P (A 0) R0 w0 hP).1
    have hA1F := (step_branch_F n C (A 0) (Ls 0) (A 1) (w 0) hs0).2
    have hA1F' : (A 1).F = P.F.leftChild.rightChild := by
      rw [hA1F, hFA0]
    have hDPle : P.F.D ≤ (A 0).F.D := by
      rw [hFA0]
      exact (dl_farey_left_D_lt P.F).le
    have hDPcube : 25 * P.F.D ^ 3 < 4 * n := by
      have hpow := Nat.pow_le_pow_left hDPle 3
      have hmul := Nat.mul_le_mul_left 25 hpow
      exact lt_of_le_of_lt hmul (hcurv 0 (Nat.zero_le _))
    have hmoNat := dl_right_two_child_product P.F hDP hpP
    have hmo0 :
        50 ≤ ((A 1).F.q : ℝ) * ((A 1).F.p : ℝ) := by
      rw [hA1F']
      have hmoNat' := hmoNat
      rw [mul_comm] at hmoNat'
      exact_mod_cast hmoNat'
    have hA1p : (A 1).F.p = (A 0).F.D := by
      rw [hA1F, Farey.rightChild_p]
    have hA1pCube :
        ((A 1).F.p : ℝ) ^ 3 ≤ (25 / 144 : ℝ) * (n : ℝ) := by
      have hDcube : ((A 0).F.D : ℝ) ^ 3 < (4 / 25 : ℝ) * (n : ℝ) := by
        have hNat := hcurv 0 (Nat.zero_le _)
        exact_mod_cast hNat
      rw [hA1p]
      nlinarith [hDcube]
    exact right_hKA_entry_cross_survival_wide n hn_pos
      (fun j => A (j + 1)) S t ht ht3 hq1t hmo0 hA1pCube hDpar'

end Sladkey
end DirichletDivisor
