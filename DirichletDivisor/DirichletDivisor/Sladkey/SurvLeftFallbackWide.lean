import DirichletDivisor.Sladkey.SurvSpineHeadEntryWide
import DirichletDivisor.Sladkey.SurvSpineHeadCrossWide
import DirichletDivisor.Sladkey.SurvChainWrapWide
import DirichletDivisor.Sladkey.SurvLeftWireSurvivalWide
import DirichletDivisor.Sladkey.SurvCrossSize
import DirichletDivisor.Sladkey.SurvEndpoint
import DirichletDivisor.Sladkey.SurvHexLam

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
A wide head-to-crossing spine ends in a fallback leaf. The HKA estimates
are the relaxed 23/100 and 4/5 bounds, and the crossing determinant gives
D ≤ 61t/100; the product-50 case only needs Λ ≥ 23.
-/
theorem left_fallback_of_chain_survival_wide
    (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (A Rr : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hhead : LeftHeadWideG n C (A 0))
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (A (j + 1)) (Rr j))
    (hh : ∀ j, 1 ≤ j → j < m + 1 → 11 ≤ (A j).w)
    (t : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hcurv : ∀ j, j ≤ m → 25 * (A j).F.D ^ 3 < 4 * n)
    (hbig : 4 * n ≤ 25 * (A (m + 1)).F.D ^ 3)
    (hcross : 390625 * (A (m + 1)).F.D ^ 3 < 87808 * n)
    (h1000 : 1000 * (A (m + 1)).F.p ≤ (A (m + 1)).F.D)
    (h400 : 400 ≤ (A (m + 1)).F.D)
    (hmp : ((A (m + 1)).F.p : ℝ) ≤ t / 4000) :
    ∃ r : FallbackReason,
      step n C (A (m + 1)) =
        .leaf (.fallback r) (1 + min (postStrip n (A (m + 1))).w
          (postStrip n (A (m + 1))).h) ∧
      ((A (m + 1)).F.D : ℝ) ≤ 61 / 100 * t ∧
      LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
        (((A (m + 1)).F.q : ℕ) : ℝ)
        (((A (m + 1)).F.D : ℕ) : ℝ) - 21 / 2 <
          ((postStrip n (A (m + 1))).w : ℝ) ∧
      LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
        (((A (m + 1)).F.q : ℕ) : ℝ)
        (((A (m + 1)).F.D : ℕ) : ℝ) - 21 / 2 <
          ((postStrip n (A (m + 1))).h : ℝ) := by
  have hn : 0 < n := by omega
  have hhead' := leftHeadWideG_to n C (A 0) hhead
  obtain ⟨hI0, hp0, hh0⟩ :=
    leftHeadWideG_spine_start n C (A 0) hhead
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
  have hKHA := left_head_spine_hKA_cross_survival_wide n C hn
    (A 0) hhead A Rr w m rfl hst ht ht4000 ht3 hcurv hmp
  have hEntry := left_head_entry_survival_wide n C hn6 A Rr w m
    hhead hst (hcurv 0 (Nat.zero_le _))
  obtain ⟨e0, g0⟩ := hEntry

  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gOf n (A j) ≤ 0 :=
    leftHead_g_wide n C hn6 (A 0) hhead' A Rr w m rfl hst
      (fun j h1 hj => hh j h1 (by omega))
  have hup_A :
      ∀ j, j < m → FireCol n (A (j + 1)) →
        UpperOK n (strip1 n (A (j + 1))) := by
    intro j hj _
    refine upperOK_of_g_le n _
      (by rw [strip1_F]; exact Sf.hp (j + 1) (by omega)) ?_ ?_
    · rw [gOf_strip1 n _ (Sf.hpos (j + 1) (by omega))]
      exact hg_A (j + 1) (by omega) (by omega)
    · rw [eps1_strip1]
      exact (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).1

  have hE1 : eps1 n (A (m + 1)) ≤ eps1 n (A 1) + 1 := by
    by_cases hm0 : m = 0
    · subst m
      linarith
    · have hmpos : 1 ≤ m := by omega
      have S1 : IsLeftSpine n (fun j => A (j + 1)) (m - 1) :=
        ⟨fun j hj => S.step j (by omega),
          fun j hj => S.inv j (by omega),
          fun j hj => S.hpos j (by omega),
          fun j hj => S.hp j (by omega)⟩
      have hsub : (m - 1) + 1 = m := Nat.sub_add_cancel hmpos
      have hupPrefix :
          ∀ j, j ≤ m - 1 → FireCol n (A (j + 1)) →
            UpperOK n (strip1 n (A (j + 1))) := by
        intro j hj hf
        exact hup_A j (by omega) hf
      have hPrefix := left_node_inputs_survival_wide n hn
        (fun j => A (j + 1)) S1 e0 g0 hupPrefix
        (fun j hj => by
          have hY : 0 ≤ Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) := by
            positivity
          nlinarith [hKHA.1 j (by omega), hY])
        (fun j hj => hKHA.2 j (by omega)) (m - 1) le_rfl
      obtain ⟨u, v, hv, hN⟩ := S.step (m - 1) (by omega)
      have hN' : A (m + 1) = (postStrip n (A m)).child1 u v := by
        simpa only [hsub] using hN
      have hPrefix' :
          eps1 n (postStrip n (A m)) ≤ eps1 n (A 1) + 1 := by
        simpa only [hsub] using hPrefix.1
      rw [hN', eps1_left]
      exact hPrefix'

  have hEndPos : 0 < (A (m + 1)).F.p := Sf.hp (m + 1) le_rfl
  have hDpos : 0 < (A (m + 1)).F.D :=
    lt_of_lt_of_le hEndPos (A (m + 1)).F.p_lt_D.le
  have hD61 : ((A (m + 1)).F.D : ℝ) ≤ 61 / 100 * t :=
    D_le_61_of_cross n (A (m + 1)).F.D t ht ht3 hcross
  have hpq : (A (m + 1)).F.p < (A (m + 1)).F.q := by
    have hF := (step_branch_F n C (A m) (A (m + 1))
      (Rr m) (w m) hsP).1
    rw [hF, Farey.leftChild_p, Farey.leftChild_q]
    exact (A m).F.p_lt_D
  have hqEnd : 0 < (A (m + 1)).F.q :=
    lt_trans hEndPos hpq
  have hΛ : 23 ≤ LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
      (((A (m + 1)).F.q : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) := by
    have hmoNat := pq_ge_fifty _ _ _ _
      (A (m + 1)).F.D_eq (A (m + 1)).F.K_sq hEndPos h1000
    have hmo : (50 : ℝ) ≤
        ((A (m + 1)).F.p : ℝ) * ((A (m + 1)).F.q : ℝ) := by
      exact_mod_cast hmoNat
    exact lam_ge_23_of_wide_bounds n
      ((A (m + 1)).F.p : ℝ) ((A (m + 1)).F.q : ℝ)
      ((A (m + 1)).F.D : ℝ) t ht3
      (by exact_mod_cast hEndPos)
      (by exact_mod_cast hqEnd)
      hmp hmo hDpos hD61

  have hB : eps1 n (postStrip n (A (m + 1))) ≤ 17 / 2 := by
    have hpost := (postStrip_eps1 n (A (m + 1))).2
    linarith
  have hsP := hst m (by omega)
  have hpP : 0 < (A m).F.p := Sf.hp m (by omega)
  have hwM := left_width_succ n C hn (A m) (A (m + 1))
    (Rr m) (w m) hsP hpP (17 / 2) (by linarith) hB
  have hw11M : 11 ≤ (A (m + 1)).w := by
    have hpostW : (11 : ℝ) < ((postStrip n (A (m + 1))).w : ℝ) := by
      linarith [hΛ, hwM]
    have hpostWNat : 11 < (postStrip n (A (m + 1))).w := by
      exact_mod_cast hpostW
    have hle := postStrip_w_le n (A (m + 1))
    omega

  have hg_B : ∀ j, 1 ≤ j → j ≤ m + 1 → gOf n (A j) ≤ 0 := by
    refine leftHead_g_wide n C hn6 (A 0) hhead' A Rr w (m + 1)
      rfl (fun j hj => hst j hj) ?_
    intro j h1 hj
    by_cases hj' : j < m + 1
    · exact hh j h1 hj'
    · have hj'' : j = m + 1 := by omega
      subst j
      exact hw11M
  have hup :
      ∀ j, j ≤ m → FireCol n (A (j + 1)) →
        UpperOK n (strip1 n (A (j + 1))) := by
    intro j hj hf
    refine upperOK_of_g_le n _
      (by rw [strip1_F]; exact Sf.hp (j + 1) (by omega)) ?_ ?_
    · rw [gOf_strip1 n _ (Sf.hpos (j + 1) (by omega))]
      exact hg_B (j + 1) (by omega) (by omega)
    · rw [eps1_strip1]
      exact (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).1

  have h5 := step_branch_L_eps2_le_five n C hn (A m) (A (m + 1))
    (Rr m) (w m) hsP (Sf.inv m (by omega)) hpP
    (by
      have hdm : 25 * (A m).F.D ^ 3 < 4 * n := hcurv m le_rfl
      exact hk_of_curv n (A m).F.D
        (lt_of_lt_of_le hpP (A m).F.p_lt_D.le) hn hdm)
  have h6 := eps2_post_le_succ n (A (m + 1))
  have he2 : eps2 n (postStrip n (A (m + 1))) ≤ 15 / 2 := by
    linarith

  have hDims := left_node_dims_of_lam23_wide n C hn (by omega)
    (fun j => A (j + 1)) S (A m) (Rr m) (w m) hsP hpP
    e0 g0 hup hKHA.1 hKHA.2 hpq hΛ he2
  obtain ⟨⟨hwC, hhC⟩, hwΛ, hhΛ⟩ := hDims
  have hbigR : (n : ℝ) ≤ 25 / 4 * ((A (m + 1)).F.D : ℝ) ^ 3 := by
    have h3 : (4 : ℝ) * (n : ℝ) ≤
        25 * ((A (m + 1)).F.D : ℝ) ^ 3 := by exact_mod_cast hbig
    nlinarith
  obtain ⟨r, hr⟩ := left_child_fallback n C (A m) (A (m + 1))
    (Rr m) (w m) hsP hpP hn h1000 h400 hbigR hwC hhC
  exact ⟨r, hr, hD61, hwΛ, hhΛ⟩

/-- Right-spine counterpart of left_fallback_of_chain_survival_wide. -/
theorem right_fallback_of_chain_survival_wide
    (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (A Ls : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hhead : RightHeadWideG n C (A 0))
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (Ls j) (A (j + 1)))
    (hh : ∀ j, 1 ≤ j → j < m + 1 → 11 ≤ (A j).h)
    (t : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hcurv : ∀ j, j ≤ m → 25 * (A j).F.D ^ 3 < 4 * n)
    (hbig : 4 * n ≤ 25 * (A (m + 1)).F.D ^ 3)
    (hcross : 390625 * (A (m + 1)).F.D ^ 3 < 87808 * n)
    (h1000 : 1000 * (A (m + 1)).F.q ≤ (A (m + 1)).F.D)
    (h400 : 400 ≤ (A (m + 1)).F.D)
    (hmq : ((A (m + 1)).F.q : ℝ) ≤ t / 4000) :
    ∃ r : FallbackReason,
      step n C (A (m + 1)) =
        .leaf (.fallback r) (1 + min (postStrip n (A (m + 1))).w
          (postStrip n (A (m + 1))).h) ∧
      ((A (m + 1)).F.D : ℝ) ≤ 61 / 100 * t ∧
      LamOf n (((A (m + 1)).F.q : ℕ) : ℝ)
        (((A (m + 1)).F.p : ℕ) : ℝ)
        (((A (m + 1)).F.D : ℕ) : ℝ) - 21 / 2 <
          ((postStrip n (A (m + 1))).w : ℝ) ∧
      LamOf n (((A (m + 1)).F.q : ℕ) : ℝ)
        (((A (m + 1)).F.p : ℕ) : ℝ)
        (((A (m + 1)).F.D : ℕ) : ℝ) - 21 / 2 <
          ((postStrip n (A (m + 1))).h : ℝ) := by
  have hn : 0 < n := by omega
  have hhead' := rightHeadWideG_to n C (A 0) hhead
  obtain ⟨hI0, hp0, hq0, hw0⟩ :=
    rightHeadWideG_spine_start n C (A 0) hhead
  have Sf : IsRightSpine n A (m + 1) :=
    isRightSpine_of_chain n C (m + 1) A Ls w hI0 hp0 hq0 hw0 hst
  have hs0 := hst 0 (by omega)
  have hF0 := (step_branch_F n C (A 0) (Ls 0) (A 1) (w 0) hs0).2
  have hI1 : OffInv n (A 1) :=
    (step_branch_inv n C (A 0) (Ls 0) (A 1) (w 0) hs0 hI0 hp0).2
  have hp1 : 0 < (A 1).F.p := by
    rw [hF0, Farey.rightChild_p]
    exact lt_of_lt_of_le hq0 (A 0).F.q_lt_D.le
  have hq1 : 0 < (A 1).F.q := Sf.hq 1 (by omega)
  have hw1 : 1 ≤ (A 1).w := by
    have hpos := step_branch_pos n C (A 0) (Ls 0) (A 1) (w 0) hs0
    omega
  have S : IsRightSpine n (fun j => A (j + 1)) m :=
    isRightSpine_of_chain n C m (fun j => A (j + 1))
      (fun j => Ls (j + 1)) (fun j => w (j + 1))
      hI1 hp1 hq1 hw1 (fun j hj => hst (j + 1) (by omega))
  have hKHA := right_head_spine_hKA_cross_survival_wide n C hn
    (A 0) hhead A Ls w m rfl hst ht ht4000 ht3 hcurv hmq
  have hEntry := right_head_entry_survival_wide n C hn6 A Ls w m
    hhead hst (hcurv 0 (Nat.zero_le _))
  obtain ⟨e0, g0⟩ := hEntry

  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gwOf n (A j) ≤ 0 :=
    rightHead_gw_wide n C hn6 (A 0) hhead' A Ls w m rfl hst
      (fun j h1 hj => hh j h1 (by omega))
  have hup_A :
      ∀ j, j < m → FireRow n (A (j + 1)) →
        UpperOKRow n (A (j + 1)) := by
    intro j hj _
    exact upperOKRow_of_gw_le n _ (Sf.hq (j + 1) (by omega))
      (hg_A (j + 1) (by omega) (by omega))
      (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).2

  have hE2 : eps2 n (A (m + 1)) ≤ eps2 n (A 1) + 1 := by
    by_cases hm0 : m = 0
    · subst m
      linarith
    · have hmpos : 1 ≤ m := by omega
      have S1 : IsRightSpine n (fun j => A (j + 1)) (m - 1) :=
        ⟨fun j hj => S.step j (by omega),
          fun j hj => S.inv j (by omega),
          fun j hj => S.hpos j (by omega),
          fun j hj => S.hq j (by omega)⟩
      have hsub : (m - 1) + 1 = m := Nat.sub_add_cancel hmpos
      have hupPrefix :
          ∀ j, j ≤ m - 1 → FireRow n (A (j + 1)) →
            UpperOKRow n (A (j + 1)) := by
        intro j hj hf
        exact hup_A j (by omega) hf
      have hPrefix := right_node_inputs_survival_wide n hn
        (fun j => A (j + 1)) S1 e0 g0 hupPrefix
        (fun j hj => by
          have hY : 0 ≤ Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n)) := by
            positivity
          nlinarith [hKHA.1 j (by omega), hY])
        (fun j hj => hKHA.2 j (by omega)) (m - 1) le_rfl
      obtain ⟨u, v, hu, hN⟩ := S.step (m - 1) (by omega)
      have hN' : A (m + 1) = (postStrip n (A m)).child2 u v := by
        simpa only [hsub] using hN
      have hPrefix' :
          eps2 n (postStrip n (A m)) ≤ eps2 n (A 1) + 1 := by
        simpa only [hsub] using hPrefix.1
      rw [hN', eps2_right]
      exact hPrefix'

  have hEndPos : 0 < (A (m + 1)).F.q := Sf.hq (m + 1) le_rfl
  have hDpos : 0 < (A (m + 1)).F.D :=
    lt_of_lt_of_le hEndPos (A (m + 1)).F.q_lt_D.le
  have hD61 : ((A (m + 1)).F.D : ℝ) ≤ 61 / 100 * t :=
    D_le_61_of_cross n (A (m + 1)).F.D t ht ht3 hcross
  have hqp : (A (m + 1)).F.q < (A (m + 1)).F.p := by
    have hF := (step_branch_F n C (A m) (Ls m) (A (m + 1))
      (w m) (hst m (by omega))).2
    rw [hF, Farey.rightChild_p, Farey.rightChild_q]
    exact (A m).F.q_lt_D
  have hpEnd : 0 < (A (m + 1)).F.p :=
    lt_trans hEndPos hqp
  have hΛ : 23 ≤ LamOf n (((A (m + 1)).F.q : ℕ) : ℝ)
      (((A (m + 1)).F.p : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) := by
    have hDe : (A (m + 1)).F.D =
        (A (m + 1)).F.q + (A (m + 1)).F.p + (A (m + 1)).F.K := by
      have := (A (m + 1)).F.D_eq
      omega
    have hKe : (A (m + 1)).F.K ^ 2 =
        4 * (A (m + 1)).F.q * (A (m + 1)).F.p + 1 := by
      rw [(A (m + 1)).F.K_sq]
      ring
    have hmoNat := pq_ge_fifty _ _ _ _ hDe hKe hEndPos h1000
    have hmo : (50 : ℝ) ≤
        ((A (m + 1)).F.q : ℝ) * ((A (m + 1)).F.p : ℝ) := by
      exact_mod_cast hmoNat
    exact lam_ge_23_of_wide_bounds n
      ((A (m + 1)).F.q : ℝ) ((A (m + 1)).F.p : ℝ)
      ((A (m + 1)).F.D : ℝ) t ht3
      (by exact_mod_cast hEndPos)
      (by exact_mod_cast hpEnd)
      hmq hmo hDpos hD61

  have hB : eps2 n (postStrip n (A (m + 1))) ≤ 17 / 2 := by
    have hpost := (postStrip_eps2 n (A (m + 1))).2
    linarith
  have hsP := hst m (by omega)
  have hpP : 0 < (A m).F.p := Sf.hp m (by omega)
  have hqP : 0 < (A m).F.q := Sf.hq m (by omega)
  have hkP : ((A m).F.D : ℝ) ≤
      (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((A m).F.D : ℝ)) := by
    have hdm : 25 * (A m).F.D ^ 3 < 4 * n := hcurv m le_rfl
    exact hk_of_curv n (A m).F.D
      (lt_of_lt_of_le hqP (A m).F.q_lt_D.le) hn hdm
  have hIP : OffInv n (A m) := Sf.inv m (by omega)
  have hhM := right_height_succ n C hn (A m) (Ls m) (A (m + 1))
    (w m) hsP hIP hpP hqP (17 / 2) (by linarith) hB
  have hh11M : 11 ≤ (A (m + 1)).h := by
    have hpostH : (10 : ℝ) < ((postStrip n (A (m + 1))).h : ℝ) := by
      linarith [hΛ, hhM]
    have hpostHNat : 10 < (postStrip n (A (m + 1))).h := by
      exact_mod_cast hpostH
    have hle := postStrip_h_le n (A (m + 1))
    omega

  have hg_B : ∀ j, 1 ≤ j → j ≤ m + 1 → gwOf n (A j) ≤ 0 := by
    refine rightHead_gw_wide n C hn6 (A 0) hhead' A Ls w (m + 1)
      rfl (fun j hj => hst j hj) ?_
    intro j h1 hj
    by_cases hj' : j < m + 1
    · exact hh j h1 hj'
    · have hj'' : j = m + 1 := by omega
      subst j
      exact hh11M
  have hup :
      ∀ j, j ≤ m → FireRow n (A (j + 1)) →
        UpperOKRow n (A (j + 1)) := by
    intro j hj hf
    exact upperOKRow_of_gw_le n _ (Sf.hq (j + 1) (by omega))
      (hg_B (j + 1) (by omega) (by omega))
      (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).2

  have h5 := step_branch_R_eps1_le_five n C hn (A m) (Ls m)
    (A (m + 1)) (w m) hsP hIP hpP hkP
  have h6 := (postStrip_eps1 n (A (m + 1))).2
  have he1 : eps1 n (postStrip n (A (m + 1))) ≤ 15 / 2 := by
    linarith
  have hDims := right_node_dims_of_lam23_wide n C hn (by omega)
    (fun j => A (j + 1)) S (A m) (Ls m) (w m) hsP hIP hpP hqP
    e0 g0 hup hKHA.1 hKHA.2 hqp hΛ he1
  obtain ⟨⟨hwC, hhC⟩, hwΛ, hhΛ⟩ := hDims
  have hbigR : (n : ℝ) ≤ 25 / 4 * ((A (m + 1)).F.D : ℝ) ^ 3 := by
    have h3 : (4 : ℝ) * (n : ℝ) ≤
        25 * ((A (m + 1)).F.D : ℝ) ^ 3 := by exact_mod_cast hbig
    nlinarith
  obtain ⟨r, hr⟩ := right_child_fallback n C (A m) (Ls m)
    (A (m + 1)) (w m) hsP hpP hqP hn (Sf.inv (m + 1) le_rfl)
    h1000 h400 hbigR hwC hhC
  exact ⟨r, hr, hD61, hwΛ, hhΛ⟩

/-- Prefix-level wide endpoint dichotomy used in the first-crossing induction. -/
theorem left_step_of_chain_survival_wide
    (n C : ℕ) (hn6 : 1000000 ≤ n)
    (A Rr : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hhead : LeftHeadWideG n C (A 0))
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (A (j + 1)) (Rr j))
    (hh : ∀ j, 1 ≤ j → j < m + 1 → 11 ≤ (A j).w)
    (t : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hcurv : ∀ j, j ≤ m → 25 * (A j).F.D ^ 3 < 4 * n)
    (hpEnd : ((A (m + 1)).F.p : ℝ) ≤ t / 4000)
    (hDEnd : ((A (m + 1)).F.D : ℝ) ≤ 61 / 100 * t) :
    (∃ w' L R, step n C (A (m + 1)) = .branch w' L R) ∨
    (∃ r : FallbackReason,
      step n C (A (m + 1)) =
        .leaf (.fallback r) (1 + min (postStrip n (A (m + 1))).w
          (postStrip n (A (m + 1))).h) ∧
      LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
        (((A (m + 1)).F.q : ℕ) : ℝ)
        (((A (m + 1)).F.D : ℕ) : ℝ) - 21 / 2 <
          ((postStrip n (A (m + 1))).w : ℝ) ∧
      LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
        (((A (m + 1)).F.q : ℕ) : ℝ)
        (((A (m + 1)).F.D : ℕ) : ℝ) - 21 / 2 <
          ((postStrip n (A (m + 1))).h : ℝ)) := by
  have hn : 0 < n := by omega
  have hhead' := leftHeadWideG_to n C (A 0) hhead
  obtain ⟨hI0, hp0, hh0⟩ := leftHeadWideG_spine_start n C (A 0) hhead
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
  have hKHA := left_head_spine_hKA_cross_survival_wide n C hn
    (A 0) hhead A Rr w m rfl hst ht ht4000 ht3 hcurv hpEnd
  have hEntry := left_head_entry_survival_wide n C hn6 A Rr w m
    hhead hst (hcurv 0 (Nat.zero_le _))
  obtain ⟨e0, g0⟩ := hEntry
  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gOf n (A j) ≤ 0 :=
    leftHead_g_wide n C hn6 (A 0) hhead' A Rr w m rfl hst
      (fun j h1 hj => hh j h1 (by omega))
  have hup_A :
      ∀ j, j < m → FireCol n (A (j + 1)) →
        UpperOK n (strip1 n (A (j + 1))) := by
    intro j hj _
    refine upperOK_of_g_le n _
      (by rw [strip1_F]; exact Sf.hp (j + 1) (by omega)) ?_ ?_
    · rw [gOf_strip1 n _ (Sf.hpos (j + 1) (by omega))]
      exact hg_A (j + 1) (by omega) (by omega)
    · rw [eps1_strip1]
      exact (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).1
  have hE1 : eps1 n (A (m + 1)) ≤ eps1 n (A 1) + 1 := by
    by_cases hm0 : m = 0
    · subst m
      linarith
    · have hmpos : 1 ≤ m := by omega
      have S1 : IsLeftSpine n (fun j => A (j + 1)) (m - 1) :=
        ⟨fun j hj => S.step j (by omega),
          fun j hj => S.inv j (by omega),
          fun j hj => S.hpos j (by omega),
          fun j hj => S.hp j (by omega)⟩
      have hsub : (m - 1) + 1 = m := Nat.sub_add_cancel hmpos
      have hupPrefix :
          ∀ j, j ≤ m - 1 → FireCol n (A (j + 1)) →
            UpperOK n (strip1 n (A (j + 1))) := by
        intro j hj hf
        exact hup_A j (by omega) hf
      have hPrefix := left_node_inputs_survival_wide n hn
        (fun j => A (j + 1)) S1 e0 g0 hupPrefix
        (fun j hj => by
          have hY : 0 ≤ Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) := by
            positivity
          nlinarith [hKHA.1 j (by omega), hY])
        (fun j hj => hKHA.2 j (by omega)) (m - 1) le_rfl
      obtain ⟨u, v, hv, hN⟩ := S.step (m - 1) (by omega)
      have hN' : A (m + 1) = (postStrip n (A m)).child1 u v := by
        simpa only [hsub] using hN
      have hPrefix' :
          eps1 n (postStrip n (A m)) ≤ eps1 n (A 1) + 1 := by
        simpa only [hsub] using hPrefix.1
      rw [hN', eps1_left]
      exact hPrefix'
  have hEndPos : 0 < (A (m + 1)).F.p := Sf.hp (m + 1) le_rfl
  have hqEnd : 0 < (A (m + 1)).F.q := by
    have hsP := hst m (by omega)
    have hF := (step_branch_F n C (A m) (A (m + 1)) (Rr m) (w m) hsP).1
    rw [hF, Farey.leftChild_q]
    exact lt_of_lt_of_le (Sf.hp m (by omega)) (A m).F.p_lt_D.le
  have hDpos : 0 < (A (m + 1)).F.D :=
    lt_of_lt_of_le hEndPos (A (m + 1)).F.p_lt_D.le
  have hΛ : 23 ≤ LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
      (((A (m + 1)).F.q : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) := by
    by_cases hlarge : 1000 * (A (m + 1)).F.p ≤ (A (m + 1)).F.D
    · have hmoNat := pq_ge_fifty _ _ _ _
        (A (m + 1)).F.D_eq (A (m + 1)).F.K_sq hEndPos hlarge
      have hmo : (50 : ℝ) ≤
          ((A (m + 1)).F.p : ℝ) * ((A (m + 1)).F.q : ℝ) := by
        exact_mod_cast hmoNat
      exact lam_ge_23_of_wide_bounds n
        ((A (m + 1)).F.p : ℝ) ((A (m + 1)).F.q : ℝ)
        ((A (m + 1)).F.D : ℝ) t ht3
        (by exact_mod_cast hEndPos) (by exact_mod_cast hqEnd)
        hpEnd hmo hDpos hDEnd
    · have hDleNat : (A (m + 1)).F.D ≤ 1000 * (A (m + 1)).F.p := by omega
      have hDle : ((A (m + 1)).F.D : ℝ) ≤
          1000 * ((A (m + 1)).F.p : ℝ) := by exact_mod_cast hDleNat
      exact (lam_gt_forty_of_D_le_1000m_wide n
        ((A (m + 1)).F.p : ℝ) ((A (m + 1)).F.q : ℝ)
        ((A (m + 1)).F.D : ℝ) t ht3
        (by exact_mod_cast hEndPos) (by exact_mod_cast hqEnd)
        hpEnd (by exact_mod_cast hDpos) hDle).le
  have hB : eps1 n (postStrip n (A (m + 1))) ≤ 17 / 2 := by
    have hpost := (postStrip_eps1 n (A (m + 1))).2
    linarith
  have hsP := hst m (by omega)
  have hpP : 0 < (A m).F.p := Sf.hp m (by omega)
  have hwM := left_width_succ n C hn (A m) (A (m + 1))
    (Rr m) (w m) hsP hpP (17 / 2) (by linarith) hB
  have hw11M : 11 ≤ (A (m + 1)).w := by
    have hpostW : (11 : ℝ) < ((postStrip n (A (m + 1))).w : ℝ) := by
      linarith [hΛ, hwM]
    have hpostWNat : 11 < (postStrip n (A (m + 1))).w := by
      exact_mod_cast hpostW
    have hle := postStrip_w_le n (A (m + 1))
    omega
  have hg_B : ∀ j, 1 ≤ j → j ≤ m + 1 → gOf n (A j) ≤ 0 := by
    refine leftHead_g_wide n C hn6 (A 0) hhead' A Rr w (m + 1)
      rfl (fun j hj => hst j hj) ?_
    intro j h1 hj
    by_cases hj' : j < m + 1
    · exact hh j h1 hj'
    · have hj'' : j = m + 1 := by omega
      subst j
      exact hw11M
  have hup :
      ∀ j, j ≤ m → FireCol n (A (j + 1)) →
        UpperOK n (strip1 n (A (j + 1))) := by
    intro j hj hf
    refine upperOK_of_g_le n _
      (by rw [strip1_F]; exact Sf.hp (j + 1) (by omega)) ?_ ?_
    · rw [gOf_strip1 n _ (Sf.hpos (j + 1) (by omega))]
      exact hg_B (j + 1) (by omega) (by omega)
    · rw [eps1_strip1]
      exact (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).1
  have h5 := step_branch_L_eps2_le_five n C hn (A m) (A (m + 1))
    (Rr m) (w m) hsP (Sf.inv m (by omega)) hpP
    (by
      have hdm : 25 * (A m).F.D ^ 3 < 4 * n := hcurv m le_rfl
      exact hk_of_curv n (A m).F.D
        (lt_of_lt_of_le hpP (A m).F.p_lt_D.le) hn hdm)
  have h6 := eps2_post_le_succ n (A (m + 1))
  have he2 : eps2 n (postStrip n (A (m + 1))) ≤ 15 / 2 := by
    linarith
  have hpq : (A (m + 1)).F.p < (A (m + 1)).F.q := by
    have hF := (step_branch_F n C (A m) (A (m + 1))
      (Rr m) (w m) hsP).1
    rw [hF, Farey.leftChild_p, Farey.leftChild_q]
    exact (A m).F.p_lt_D
  exact left_step_dichotomy_survival_wide n C hn (by omega)
    (fun j => A (j + 1)) S (A m) (Rr m) (w m) hsP hpP
    e0 g0 hup hKHA.1 hKHA.2 hpq hΛ he2

end Sladkey
end DirichletDivisor
