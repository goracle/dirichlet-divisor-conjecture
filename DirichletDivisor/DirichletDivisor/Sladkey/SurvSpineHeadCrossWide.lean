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
    (hpEnd : ((A (m + 1)).F.p : ℝ) ≤ t / 3700) :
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
  have hI0A : OffInv n (A 0) := by simpa [h0] using hI0
  have hp0A : 0 < (A 0).F.p := by simpa [h0] using hp0
  have hh0A : 1 ≤ (A 0).h := by simpa [h0] using hh0
  have Sf : IsLeftSpine n A (m + 1) :=
    isLeftSpine_of_chain n C (m + 1) A Rr w hI0A hp0A hh0A hst
  have hs0 := hst 0 (by omega)
  have hF0 := (step_branch_F n C (A 0) (A 1) (Rr 0) (w 0) hs0).1
  have hI1 : OffInv n (A 1) :=
    (step_branch_inv n C (A 0) (A 1) (Rr 0) (w 0) hs0 hI0A hp0A).1
  have hp1 : 0 < (A 1).F.p := by
    rw [hF0, Farey.leftChild_p]
    exact hp0A
  have hh1 : 1 ≤ (A 1).h := by
    have hpos := step_branch_pos n C (A 0) (A 1) (Rr 0) (w 0) hs0
    omega
  have S : IsLeftSpine n (fun j => A (j + 1)) m :=
    isLeftSpine_of_chain n C m (fun j => A (j + 1))
      (fun j => Rr (j + 1)) (fun j => w (j + 1))
      hI1 hp1 hh1 (fun j hj => hst (j + 1) (by omega))
  have hpconst : (A (m + 1)).F.p = (A 1).F.p :=
    (left_K_ge n (fun j => A (j + 1)) S m le_rfl).1
  have hp1t : ((A 1).F.p : ℝ) ≤ t / 3700 := by
    calc
      ((A 1).F.p : ℝ) = ((A (m + 1)).F.p : ℝ) := by
        exact_mod_cast hpconst.symm
      _ ≤ t / 3700 := hpEnd
  have hDpar : ∀ j, j < m →
      25 * ((A (j + 1)).F.D : ℝ) ^ 3 < 4 * (n : ℝ) := by
    intro j hj
    have h := hcurv (j + 1) (by omega)
    exact_mod_cast h
    have hscale3500 : t / 3700 ≤ t / 3500 := by
      calc
        t / 3700 = t * (1 / 3700 : ℝ) := by ring
        _ ≤ t * (1 / 3500 : ℝ) :=
          mul_le_mul_of_nonneg_left (by norm_num) ht.le
        _ = t / 3500 := by ring
  rcases hhead with hroot | ⟨P, L0, w0, hP, hPI, hpP, hqP, hDP⟩
  · obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t', hs1, ht', ht3',
      hst', hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hwr, hhr,
      hsn, hN⟩ := hroot
    have hA0 : A 0 = mkRoot s wr h c1 c2 := h0.trans hN
    have hFroot : (A 0).F = rootS s := by
      rw [hA0]
      rfl
    have hrootp : ((A 0).F.p : ℝ) ≤ t / 3700 := by
      have hpEq : (A 0).F.p = (A 1).F.p := by
        exact (left_K_ge n A Sf 1 (by omega)).1.symm
      have hpEqR : ((A 0).F.p : ℝ) = ((A 1).F.p : ℝ) := by
        exact_mod_cast hpEq
      exact hpEqR.le.trans hp1t
    have hrootp' : ((A 0).F.p : ℝ) ≤ t / 3700 := by
      exact hrootp
    have hrootp3500 : ((A 0).F.p : ℝ) ≤ t / 3500 :=
      hrootp'.trans hscale3500
    have hrootHKA := dl_left_root_spine_hKA_cross_survival_wide n hn_pos s hs1
      (fun j => A j) Sf hFroot t ht ht4000 ht3 hrootp3500
      (fun j hj => hcurv j (by omega))
    refine ⟨?_, ?_⟩
    · intro j hj
      exact hrootHKA.1 (j + 1) (by omega)
    · intro j hj
      have hdepth := hrootHKA.2 (j + 1) (by omega)
      have hjlt : (j : ℝ) < ((j + 1 : ℕ) : ℝ) := by
        exact_mod_cast Nat.lt_succ_self j
      linarith
  · have hPA : step n C P = .branch w0 L0 (A 0) := by
      simpa [h0] using hP
    have hFA0 := (step_branch_F n C P L0 (A 0) w0 hPA).2
    have hA1F := (step_branch_F n C (A 0) (A 1) (Rr 0) (w 0) hs0).1
    have hA1F' : (A 1).F = P.F.rightChild.leftChild := by
      rw [hA1F, hFA0]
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
        have hReal : 25 * ((A 0).F.D : ℝ) ^ 3 < 4 * (n : ℝ) := by
          exact_mod_cast hNat
        nlinarith [hReal]
      rw [hA1q]
      nlinarith [hDcube]
    have hDparNat : ∀ j, j < m →
        25 * (A (j + 1)).F.D ^ 3 < 4 * n := by
      intro j hj
      exact_mod_cast hDpar j hj
    have hp1t3500 : ((A 1).F.p : ℝ) ≤ t / 3500 :=
      hp1t.trans hscale3500
    exact left_hKA_entry_cross_survival_wide n hn_pos
      (fun j => A (j + 1)) S t ht ht3 hp1t3500 hmo0 hA1qCube hDparNat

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
    (hqEnd : ((A (m + 1)).F.q : ℝ) ≤ t / 3700) :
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
  have hI0A : OffInv n (A 0) := by simpa [h0] using hI0
  have hp0A : 0 < (A 0).F.p := by simpa [h0] using hp0
  have hq0A : 0 < (A 0).F.q := by simpa [h0] using hq0
  have hw0A : 1 ≤ (A 0).w := by simpa [h0] using hw0
  have Sf : IsRightSpine n A (m + 1) :=
    isRightSpine_of_chain n C (m + 1) A Ls w hI0A hp0A hq0A hw0A hst
  have hs0 := hst 0 (by omega)
  have hF0 := (step_branch_F n C (A 0) (Ls 0) (A 1) (w 0) hs0).2
  have hI1 : OffInv n (A 1) :=
    (step_branch_inv n C (A 0) (Ls 0) (A 1) (w 0) hs0 hI0A hp0A).2
  have hp1 : 0 < (A 1).F.p := by
    rw [hF0, Farey.rightChild_p]
    exact lt_of_lt_of_le hp0A (A 0).F.p_lt_D.le
  have hq1 : 0 < (A 1).F.q := Sf.hq 1 (by omega)
  have hw1 : 1 ≤ (A 1).w := by
    have hpos := step_branch_pos n C (A 0) (Ls 0) (A 1) (w 0) hs0
    omega
  have S : IsRightSpine n (fun j => A (j + 1)) m :=
    isRightSpine_of_chain n C m (fun j => A (j + 1))
      (fun j => Ls (j + 1)) (fun j => w (j + 1))
      hI1 hp1 hq1 hw1
      (fun j hj => hst (j + 1) (by omega))
  have hqconst : (A (m + 1)).F.q = (A 1).F.q :=
    (right_K_ge n (fun j => A (j + 1)) S m le_rfl).1
  have hq1t : ((A 1).F.q : ℝ) ≤ t / 3700 := by
    calc
      ((A 1).F.q : ℝ) = ((A (m + 1)).F.q : ℝ) := by
        exact_mod_cast hqconst.symm
      _ ≤ t / 3700 := hqEnd
  have hDpar : ∀ j, j < m →
      25 * ((A (j + 1)).F.D : ℝ) ^ 3 < 4 * (n : ℝ) := by
    intro j hj
    have h := hcurv (j + 1) (by omega)
    exact_mod_cast h
    have hscale3500 : t / 3700 ≤ t / 3500 := by
      calc
        t / 3700 = t * (1 / 3700 : ℝ) := by ring
        _ ≤ t * (1 / 3500 : ℝ) :=
          mul_le_mul_of_nonneg_left (by norm_num) ht.le
        _ = t / 3500 := by ring
  rcases hhead with hroot | ⟨P, R0, w0, hP, hPI, hpP, hqP, hDP⟩
  · obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t', hs1, ht', ht3',
      hst', hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hwr, hhr,
      hsn, hN⟩ := hroot
    have hA0 : A 0 = mkRoot s wr h c1 c2 := h0.trans hN
    have hFroot : (A 0).F = rootS s := by
      rw [hA0]
      rfl
    have hrootq : ((A 0).F.q : ℝ) ≤ t / 3700 := by
      have hqEq : (A 0).F.q = (A 1).F.q := by
        exact (right_K_ge n A Sf 1 (by omega)).1.symm
      have hqEqR : ((A 0).F.q : ℝ) = ((A 1).F.q : ℝ) := by
        exact_mod_cast hqEq
      exact hqEqR.le.trans hq1t
    have hrootq3500 : ((A 0).F.q : ℝ) ≤ t / 3500 :=
      hrootq.trans hscale3500
    have hrootHKA := dl_right_root_spine_hKA_cross_survival_wide n hn_pos s hs1
      (fun j => A j) Sf hFroot t ht ht4000 ht3 hrootq3500
      (fun j hj => hcurv j (by omega))
    refine ⟨?_, ?_⟩
    · intro j hj
      exact hrootHKA.1 (j + 1) (by omega)
    · intro j hj
      have hdepth := hrootHKA.2 (j + 1) (by omega)
      have hjlt : (j : ℝ) < ((j + 1 : ℕ) : ℝ) := by
        exact_mod_cast Nat.lt_succ_self j
      linarith
  · have hPA : step n C P = .branch w0 (A 0) R0 := by
      simpa [h0] using hP
    have hFA0 := (step_branch_F n C P (A 0) R0 w0 hPA).1
    have hA1F := (step_branch_F n C (A 0) (Ls 0) (A 1) (w 0) hs0).2
    have hA1F' : (A 1).F = P.F.leftChild.rightChild := by
      rw [hA1F, hFA0]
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
        have hReal : 25 * ((A 0).F.D : ℝ) ^ 3 < 4 * (n : ℝ) := by
          exact_mod_cast hNat
        nlinarith [hReal]
      rw [hA1p]
      nlinarith [hDcube]
    have hDparNat : ∀ j, j < m →
        25 * (A (j + 1)).F.D ^ 3 < 4 * n := by
      intro j hj
      exact_mod_cast hDpar j hj
    have hq1t3500 : ((A 1).F.q : ℝ) ≤ t / 3500 :=
      hq1t.trans hscale3500
    exact right_hKA_entry_cross_survival_wide n hn_pos
      (fun j => A (j + 1)) S t ht ht3 hq1t3500 hmo0 hA1pCube hDparNat

end Sladkey
end DirichletDivisor
