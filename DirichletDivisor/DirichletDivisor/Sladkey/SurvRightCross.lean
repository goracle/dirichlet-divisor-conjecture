import DirichletDivisor.Sladkey.SurvRightEntry
import DirichletDivisor.Sladkey.SurvCrossDims
import DirichletDivisor.Sladkey.SurvEndpoint
import DirichletDivisor.Sladkey.SurvSpineHKA
import DirichletDivisor.Sladkey.SurvLateCross

set_option linter.style.whitespace false

/-!
# Sladkey: the endpoint of a right chain at the crossing is a fallback

Mirror of `SurvLeftCross` (head `A 0` a root or a left child, `RightHeadG`).
-/

namespace DirichletDivisor
namespace Sladkey

theorem right_fallback_of_chain (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (A Ls : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hhead : RightHeadG n C (A 0))
    (hst : ∀ j, j < m + 1 → step n C (A j) = .branch (w j) (Ls j) (A (j + 1)))
    (hh : ∀ j, 1 ≤ j → j < m + 1 → 11 ≤ (A j).h)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hcurv : ∀ j, j ≤ m → 25 * (A j).F.D ^ 3 < 4 * n)
    (hbig : 4 * n ≤ 25 * (A (m + 1)).F.D ^ 3)
    (hcross : 390625 * (A (m + 1)).F.D ^ 3 < 87808 * n)
    (h1000 : 1000 * (A (m + 1)).F.q ≤ (A (m + 1)).F.D) (h400 : 400 ≤ (A (m + 1)).F.D)
    (hmq : ((A (m + 1)).F.q : ℝ) ≤ t / 10000) :
    ∃ r : FallbackReason,
      step n C (A (m + 1)) = .leaf (.fallback r)
        (1 + min (postStrip n (A (m + 1))).w (postStrip n (A (m + 1))).h) ∧
      LamOf n (((A (m + 1)).F.q : ℕ) : ℝ) (((A (m + 1)).F.p : ℕ) : ℝ) (((A (m + 1)).F.D : ℕ) : ℝ)
          - 21 / 2 < ((postStrip n (A (m + 1))).w : ℝ) ∧
      LamOf n (((A (m + 1)).F.q : ℕ) : ℝ) (((A (m + 1)).F.p : ℕ) : ℝ) (((A (m + 1)).F.D : ℕ) : ℝ)
          - 21 / 2 < ((postStrip n (A (m + 1))).h : ℝ) := by
  have hn : 0 < n := by omega
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hhead' := rightHeadG_to n C _ hhead
  obtain ⟨hI0, hp0, hq0, hw0⟩ := rightHead_spine_start n C (A 0) hhead'
  have Sf : IsRightSpine n A (m + 1) := isRightSpine_of_chain n C (m + 1) A Ls w hI0 hp0 hq0 hw0 hst
  have hs0 := hst 0 (by omega)
  have hF0 := (step_branch_F n C (A 0) (Ls 0) (A 1) (w 0) hs0).2
  have hI1 : OffInv n (A 1) :=
    (step_branch_inv n C (A 0) (Ls 0) (A 1) (w 0) hs0 hI0 hp0).2
  have hpall : ∀ j, j ≤ m + 1 → 0 < (A j).F.p := by
    intro j hj
    rcases j with _ | k
    · exact hp0
    · have hF := (step_branch_F n C (A k) (Ls k) (A (k + 1)) (w k) (hst k (by omega))).2
      rw [hF, Farey.rightChild_p]
      exact lt_of_lt_of_le (Sf.hq k (by omega)) (A k).F.q_lt_D.le
  have hp1 : 0 < (A 1).F.p := hpall 1 (by omega)
  have hq1 : 0 < (A 1).F.q := Sf.hq 1 (by omega)
  have hw1 : 1 ≤ (A 1).w := by
    have := step_branch_pos n C (A 0) (Ls 0) (A 1) (w 0) hs0
    omega
  have S : IsRightSpine n (fun j => A (j + 1)) m :=
    isRightSpine_of_chain n C m (fun j => A (j + 1)) (fun j => Ls (j + 1)) (fun j => w (j + 1))
      hI1 hp1 hq1 hw1 (fun j hj => hst (j + 1) (by omega))
  have hqconst : (A (m + 1)).F.q = (A 1).F.q := (right_K_ge n (fun j => A (j + 1)) S m le_rfl).1
  -- cube bound on the long side `p` along the whole chain
  have hp3A : ∀ j, j ≤ m + 1 → ((A j).F.p : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ) := by
    intro j hj
    cases j with
    | zero => exact cube_le_of_le_D n _ _ (A 0).F.p_lt_D.le (hcurv 0 (by omega))
    | succ j' =>
      have hF := (step_branch_F n C (A j') (Ls j') (A (j' + 1)) (w j') (hst j' (by omega))).2
      rw [hF, Farey.rightChild_p]
      exact cube_le_of_le_D n _ _ le_rfl (hcurv j' (by omega))
  -- entry facts
  obtain ⟨e0, g0, hK, hA⟩ : eps2 n (A 1) ≤ 13 / 2 ∧ -3 < gwOf n (A 1) ∧
      (∀ j : ℕ, j ≤ m →
        ((A (j + 1)).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n))) ∧
      (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
        92 / 100 * (Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n)) /
          ((A (j + 1)).F.q : ℝ))) := by
    rcases hhead with hR | ⟨P, R0, w0, hP, hPI, hpP, hqP, hDP⟩
    · obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t', hs1, ht6, ht3', hst', hX2, hX2pos, hY2, hY5,
        hC1, hC2, hW, hH', hwr, hhr, hsn, hN⟩ := hR
      have htt : t' = t :=
        (pow_left_inj₀ (by linarith) ht.le (by norm_num)).1 (ht3'.symm.trans ht3)
      have hst'' : (s : ℝ) + 1 ≤ t / 10000 := by rw [← htt]; exact hst'
      have hA0 : A 0 = mkRoot s wr h c1 c2 := hN
      have hF0r : (A 0).F = rootS s := by rw [hA0]; rfl
      have hroot := right_root_hKA_cross n s hs1 A Sf hF0r t ht ht3 hst'' hp3A
      have he0 : eps2 n (A 0) ≤ 5 := by
        rw [hA0]
        have := root_eps2_le n s wr h c1 c2 X2 Y2 t' hs1 (by linarith) ht3' (by linarith) hX2
          hX2pos hY2 hC2
        linarith
      have hg0 : -2 < gwOf n (A 0) := by
        rw [hA0]
        exact root_gw_gt n s wr h c1 c2 Y5 X2 Y2 hs1 hX2 hX2pos hY2 hC1 hW
      obtain ⟨he, hg⟩ := right_spine_entry_of n C (A 0) (Ls 0) (A 1) (w 0) hs0 hI0 hq0 he0 hg0 hw0
      refine ⟨he, hg, fun j hj => hroot.1 (j + 1) (by omega), fun j hj => ?_⟩
      have := hroot.2 (j + 1) (by omega)
      push_cast at this
      linarith
    · have hFA0 := (step_branch_F n C P (A 0) R0 w0 hP).1
      have hDPle : P.F.D ≤ (A 0).F.D := by
        rw [hFA0]
        exact (dl_farey_left_D_lt P.F).le
      have hDP' : 25 * P.F.D ^ 3 < 4 * n :=
        lt_of_le_of_lt (Nat.mul_le_mul_left 25 (Nat.pow_le_pow_left hDPle 3)) (hcurv 0 (by omega))
      have hkP := hk_of_curv n P.F.D (by omega) hn hDP'
      obtain ⟨he, hg⟩ := right_spine_entry n C hn P (A 0) R0 (A 1) (Ls 0) w0 (w 0) hP hPI hpP hkP
        hs0 hw0
      have hmoNat := dl_right_two_child_product P.F hDP hpP
      have hmo0 : 50 ≤ ((A 1).F.q : ℝ) * ((A 1).F.p : ℝ) := by
        rw [hF0, hFA0]
        have hmoNat' := hmoNat
        rw [mul_comm] at hmoNat'
        exact_mod_cast hmoNat'
      have hqt0 : ((A 1).F.q : ℝ) ≤ t / 10000 := by rw [← hqconst]; exact hmq
      have hp0c : (((fun j => A (j + 1)) 0).F.p : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ) :=
        hp3A 1 (by omega)
      have hKA := right_hKA_entry_cross n hn (fun j => A (j + 1)) S t ht ht3 hqt0 hmo0 hp0c
        (fun j hj => hcurv (j + 1) (by omega))
      exact ⟨he, hg, hKA.1, hKA.2⟩
  have hDm := hcurv m le_rfl
  have hqP : 0 < (A m).F.q := Sf.hq m (by omega)
  have hkP : ((A m).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((A m).F.D : ℝ)) :=
    hk_of_curv n _ (lt_of_lt_of_le hqP (A m).F.q_lt_D.le) hn hDm
  have hsP := hst m (by omega)
  have hpP : 0 < (A m).F.p := hpall m (by omega)
  have hIP : OffInv n (A m) := Sf.inv m (by omega)
  have hqpEnd : (A (m + 1)).F.q < (A (m + 1)).F.p := by
    have hF := (step_branch_F n C (A m) (Ls m) (A (m + 1)) (w m) hsP).2
    rw [hF, Farey.rightChild_p, Farey.rightChild_q]
    exact (A m).F.q_lt_D
  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gwOf n (A j) ≤ 0 :=
    rightHead_gw n C hn6 (A 0) hhead' A Ls w m rfl (fun j hj => hst j (by omega))
      (fun j h1 hj => hh j h1 (by omega))
  have hup_A : ∀ j, j < m → FireRow n (A (j + 1)) → UpperOKRow n (A (j + 1)) := by
    intro j hj _
    exact upperOKRow_of_gw_le n _ (Sf.hq (j + 1) (by omega)) (hg_A (j + 1) (by omega) (by omega))
      (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).2
  have hE2 : eps2 n (A (m + 1)) ≤ eps2 n (A 1) + 1 :=
    right_eps2_endpoint_le n hn (fun j => A (j + 1)) S e0 g0 hup_A hK hA
  have hp : 0 < (A (m + 1)).F.p := hpall (m + 1) le_rfl
  have hq : 0 < (A (m + 1)).F.q := Sf.hq (m + 1) le_rfl
  have hD0 : 0 < (A (m + 1)).F.D := lt_of_lt_of_le hp (A (m + 1)).F.p_lt_D.le
  -- `Λ ≥ 40` at the endpoint
  have hmq' : ((A (m + 1)).F.q : ℝ) ≤ 1 / 10000 * t := by linarith
  have hmo : 50 ≤ ((A (m + 1)).F.q : ℝ) * ((A (m + 1)).F.p : ℝ) := by
    have hDe : (A (m + 1)).F.D = (A (m + 1)).F.q + (A (m + 1)).F.p + (A (m + 1)).F.K := by
      have := (A (m + 1)).F.D_eq
      omega
    have hKe : (A (m + 1)).F.K ^ 2 = 4 * (A (m + 1)).F.q * (A (m + 1)).F.p + 1 := by
      rw [(A (m + 1)).F.K_sq]; ring
    have := pq_ge_fifty _ _ _ _ hDe hKe hq h1000
    exact_mod_cast this
  have hDt : ((A (m + 1)).F.D : ℝ) ≤ 62 / 100 * t := D_le_of_cross n _ t ht ht3 hcross
  have hΛ : 40 ≤ LamOf n (((A (m + 1)).F.q : ℕ) : ℝ) (((A (m + 1)).F.p : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) :=
    lam_ge_forty_cross n _ _ _ t (by exact_mod_cast hq) (by exact_mod_cast hp)
      (by exact_mod_cast hD0) ht ht3 hmo hDt hmq'
  -- coarse survival of the endpoint: `11 ≤ M.h`
  have hB : eps2 n (postStrip n (A (m + 1))) ≤ 17 / 2 := by
    have := (postStrip_eps2 n (A (m + 1))).2
    linarith
  have hhM := right_height_succ n C hn (A m) (Ls m) (A (m + 1)) (w m) hsP hIP hpP hqP (17 / 2)
    (by linarith) hB
  have hh11M : 11 ≤ (A (m + 1)).h := by
    have h1 := postStrip_h_le n (A (m + 1))
    have h2 : (30 : ℝ) < ((postStrip n (A (m + 1))).h : ℝ) := by linarith
    have h3 : 30 < (postStrip n (A (m + 1))).h := by exact_mod_cast h2
    omega
  have hg_B : ∀ j, 1 ≤ j → j ≤ m + 1 → gwOf n (A j) ≤ 0 := by
    refine rightHead_gw n C hn6 (A 0) hhead' A Ls w (m + 1) rfl (fun j hj => hst j hj) ?_
    intro j h1 h2
    by_cases hj : j < m + 1
    · exact hh j h1 hj
    · have hj' : j = m + 1 := by omega
      rw [hj']
      exact hh11M
  have hup : ∀ j, j ≤ m → FireRow n (A (j + 1)) → UpperOKRow n (A (j + 1)) := by
    intro j hj _
    exact upperOKRow_of_gw_le n _ (Sf.hq (j + 1) (by omega)) (hg_B (j + 1) (by omega) (by omega))
      (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).2
  have h5 := step_branch_R_eps1_le_five n C hn (A m) (Ls m) (A (m + 1)) (w m) hsP hIP hpP hkP
  have h6 := (postStrip_eps1 n (A (m + 1))).2
  have he1 : eps1 n (postStrip n (A (m + 1))) ≤ 15 / 2 := by linarith
  obtain ⟨⟨hwC, hhC⟩, hwΛ, hhΛ⟩ := right_node_dims_of_lam n C hn (by omega)
    (fun j => A (j + 1)) S (A m) (Ls m) (w m) hsP hIP hpP hqP e0 g0 hup hK hA hqpEnd hΛ he1
  have hbigR : (n : ℝ) ≤ 25 / 4 * ((A (m + 1)).F.D : ℝ) ^ 3 := by
    have h3 : (4 : ℝ) * (n : ℝ) ≤ 25 * ((A (m + 1)).F.D : ℝ) ^ 3 := by exact_mod_cast hbig
    linarith
  obtain ⟨r, hr⟩ := right_child_fallback n C (A m) (Ls m) (A (m + 1)) (w m) hsP hpP hqP hn
    (Sf.inv (m + 1) le_rfl) h1000 h400 hbigR hwC hhC
  exact ⟨r, hr, hwΛ, hhΛ⟩

end Sladkey
end DirichletDivisor
