import DirichletDivisor.Sladkey.SurvSpineHeadEntryWide
import DirichletDivisor.Sladkey.SurvSpineHeadCrossWide
import DirichletDivisor.Sladkey.SurvChainWrapWide
import DirichletDivisor.Sladkey.SurvLeftWireSurvivalWide
import DirichletDivisor.Sladkey.SurvCrossSize
import DirichletDivisor.Sladkey.SurvEndpoint
import DirichletDivisor.Sladkey.SurvHexLam
import DirichletDivisor.Sladkey.SurvSpineIter2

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
    (hmp : ((A (m + 1)).F.p : ℝ) ≤ t / 3700) :
    ∃ r : FallbackReason,
      (step n C (A (m + 1)) =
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
          ((postStrip n (A (m + 1))).h : ℝ)) := by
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
    (A 0) hhead A Rr w m rfl hst t ht ht4000 ht3 hcurv hmp
  have hEntry := left_head_entry_survival_wide n C hn6 A Rr w m
    hhead hst (hcurv 0 (Nat.zero_le _))
  obtain ⟨e0, g0⟩ := hEntry

  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gOf n (A j) ≤ 0 :=
    leftHead_g_wide n C hn6 (A 0) hhead' A Rr w m rfl (fun j hj => hst j (by omega))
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
  have hsP := hst m (by omega)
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
    exact lam_ge_23_of_wide_bounds_3700 n
      ((A (m + 1)).F.p : ℝ) ((A (m + 1)).F.q : ℝ)
      ((A (m + 1)).F.D : ℝ) t ht3
      (by exact_mod_cast hEndPos)
      (by exact_mod_cast hqEnd)
      hmp hmo (by exact_mod_cast hDpos) hD61

  have hB : eps1 n (postStrip n (A (m + 1))) ≤ 17 / 2 := by
    have hpost := (postStrip_eps1 n (A (m + 1))).2
    linarith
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
    (hmq : ((A (m + 1)).F.q : ℝ) ≤ t / 3700) :
    ∃ r : FallbackReason,
      (step n C (A (m + 1)) =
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
          ((postStrip n (A (m + 1))).h : ℝ)) := by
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
    (A 0) hhead A Ls w m rfl hst t ht ht4000 ht3 hcurv hmq
  have hEntry := right_head_entry_survival_wide n C hn6 A Ls w m
    hhead hst (hcurv 0 (Nat.zero_le _))
  obtain ⟨e0, g0⟩ := hEntry

  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gwOf n (A j) ≤ 0 :=
    rightHead_gw_wide n C hn6 (A 0) hhead' A Ls w m rfl (fun j hj => hst j (by omega))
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
    exact lam_ge_23_of_wide_bounds_3700 n
      ((A (m + 1)).F.q : ℝ) ((A (m + 1)).F.p : ℝ)
      ((A (m + 1)).F.D : ℝ) t ht3
      (by exact_mod_cast hEndPos)
      (by exact_mod_cast hpEnd)
      hmq hmo (by exact_mod_cast hDpos) hD61

  have hB : eps2 n (postStrip n (A (m + 1))) ≤ 17 / 2 := by
    have hpost := (postStrip_eps2 n (A (m + 1))).2
    linarith
  have hsP := hst m (by omega)
  have hpP : 0 < (A m).F.p := by
    by_cases hm0 : m = 0
    · subst hm0
      exact hp0
    · obtain ⟨k, rfl⟩ : ∃ k, m = k + 1 := ⟨m - 1, by omega⟩
      have hsk := hst k (by omega)
      have hFk := (step_branch_F n C (A k) (Ls k) (A (k + 1)) (w k) hsk).2
      have hqk := Sf.hq k (by omega)
      have hqD := (A k).F.q_lt_D
      rw [hFk, Farey.rightChild_p]
      omega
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
    (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (A Rr : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hhead : LeftHeadWideG n C (A 0))
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (A (j + 1)) (Rr j))
    (hh : ∀ j, 1 ≤ j → j < m + 1 → 11 ≤ (A j).w)
    (t : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hcurv : ∀ j, j ≤ m → 25 * (A j).F.D ^ 3 < 4 * n)
    (hpEnd : ((A (m + 1)).F.p : ℝ) ≤ t / 3700)
    (hDEnd : ((A (m + 1)).F.D : ℝ) ≤ 61 / 100 * t) :
    (∃ w' L R, step n C (A (m + 1)) = .branch w' L R) ∨
    (∃ r : FallbackReason,
      (step n C (A (m + 1)) =
        .leaf (.fallback r) (1 + min (postStrip n (A (m + 1))).w
          (postStrip n (A (m + 1))).h) ∧
      LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
        (((A (m + 1)).F.q : ℕ) : ℝ)
        (((A (m + 1)).F.D : ℕ) : ℝ) - 21 / 2 <
          ((postStrip n (A (m + 1))).w : ℝ) ∧
      LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
        (((A (m + 1)).F.q : ℕ) : ℝ)
        (((A (m + 1)).F.D : ℕ) : ℝ) - 21 / 2 <
          ((postStrip n (A (m + 1))).h : ℝ))) := by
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
    (A 0) hhead A Rr w m rfl hst t ht ht4000 ht3 hcurv hpEnd
  have hEntry := left_head_entry_survival_wide n C hn6 A Rr w m
    hhead hst (hcurv 0 (Nat.zero_le _))
  obtain ⟨e0, g0⟩ := hEntry
  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gOf n (A j) ≤ 0 :=
    leftHead_g_wide n C hn6 (A 0) hhead' A Rr w m rfl (fun j hj => hst j (by omega))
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
      exact lam_ge_23_of_wide_bounds_3700 n
        ((A (m + 1)).F.p : ℝ) ((A (m + 1)).F.q : ℝ)
        ((A (m + 1)).F.D : ℝ) t ht3
        (by exact_mod_cast hEndPos) (by exact_mod_cast hqEnd)
        hpEnd hmo (by exact_mod_cast hDpos) hDEnd
    · have hDleNat : (A (m + 1)).F.D ≤ 1000 * (A (m + 1)).F.p := by omega
      have hDle : ((A (m + 1)).F.D : ℝ) ≤
          1000 * ((A (m + 1)).F.p : ℝ) := by exact_mod_cast hDleNat
      exact le_trans (by norm_num : (23 : ℝ) ≤ 40) (lam_gt_forty_of_D_le_1000m_wide_3700 n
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

/--
Starting from a wide left head whose first step branches, iteration along
the Farey left spine reaches a fallback. Before the first cubic crossing,
the prefix-level wide dichotomy either finds an earlier fallback or extends
the branch prefix; at the crossing, the product-50 fallback lemma applies.
-/
theorem left_spine_fallback_survival_wide
    (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (H : Node) (hhead : LeftHeadWideG n C H)
    (t : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hp : 0 < H.F.p) (hps : (H.F.p : ℝ) ≤ t / 3700)
    (hDH : (H.F.D : ℝ) ≤ 9 * t / 3700)
    (hH : ∃ w L R, step n C H = .branch w L R) :
    ∃ k M r, 1 ≤ k ∧
      pathNode n C H (List.replicate k false) = some M ∧
      M.F = spineW H.F false k ∧
      step n C M =
        .leaf (.fallback r) (1 + min (postStrip n M).w (postStrip n M).h) ∧
      (M.F.D : ℝ) ≤ 61 / 100 * t ∧
      LamOf n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) - 21 / 2 <
        ((postStrip n M).w : ℝ) ∧
      LamOf n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) - 21 / 2 <
        ((postStrip n M).h : ℝ) := by
  classical
  have hn : 0 < n := by omega
  have hpt : (H.F.p : ℝ) ≤ t / 3700 := hps
  have hlcD : H.F.leftChild.D ≤ 4 * H.F.D := by
    rw [Farey.leftChild_D, Farey.D_eq]
    omega
  have hlcR : (H.F.leftChild.D : ℝ) ≤ 9 / 1000 * t := by
    have h : (H.F.leftChild.D : ℝ) ≤ 4 * (H.F.D : ℝ) := by
      exact_mod_cast hlcD
    have hDH' : (H.F.D : ℝ) ≤ 9 / 3700 * t := by
      nlinarith [hDH]
    nlinarith [h, hDH']
  have hD1 : 25 * H.F.leftChild.D ^ 3 < 4 * n := by
    have h := cube_small_real n t (H.F.leftChild.D : ℝ)
      (9 / 1000) ht ht3 (by norm_num) (Nat.cast_nonneg _) hlcR
    exact_mod_cast h
  have hsm : 25 * (1206 * H.F.p) ^ 3 < 4 * n := by
    have hx : ((1206 * H.F.p : ℕ) : ℝ) ≤
        (1206 / 3700 : ℝ) * t := by
      push_cast
      nlinarith [hps]
    have h := cube_small_real n t ((1206 * H.F.p : ℕ) : ℝ)
      (1206 / 3700) ht ht3 (by norm_num) (Nat.cast_nonneg _) hx
    exact_mod_cast h
  have hp' : 0 < H.F.leftChild.p := by
    rw [Farey.leftChild_p]
    exact hp
  obtain ⟨jc, hj1, hj2, hj3⟩ :=
    left_spine_cross' H.F.leftChild n hp' hD1
      (by rw [Farey.leftChild_p]; exact hsm)
  have hj1' : 25 * (spineW H.F false (jc + 1)).D ^ 3 < 4 * n := by
    rw [spineW_leftChild_shift]
    exact hj1
  have hj2' : 4 * n ≤
      25 * (spineW H.F false (jc + 1 + 1)).D ^ 3 := by
    rw [spineW_leftChild_shift]
    exact hj2
  have hj3' : 390625 * (spineW H.F false (jc + 1 + 1)).D ^ 3 <
      87808 * n := by
    rw [spineW_leftChild_shift]
    exact hj3

  have hcurvG : ∀ j, j ≤ jc + 1 →
      25 * (spineW H.F false j).D ^ 3 < 4 * n := by
    intro j hj
    have hmono := spineW_D_mono H.F false hj
    have hpow := Nat.pow_le_pow_left hmono 3
    omega
  have hD61G : ∀ j, j ≤ jc + 1 + 1 →
      ((spineW H.F false j).D : ℝ) ≤ 61 / 100 * t := by
    intro j hj
    have hEnd := D_le_61_of_cross n
      (spineW H.F false (jc + 1 + 1)).D t ht ht3 hj3'
    have hmono := spineW_D_mono H.F false hj
    have hmonoR : ((spineW H.F false j).D : ℝ) ≤
        ((spineW H.F false (jc + 1 + 1)).D : ℝ) := by
      exact_mod_cast hmono
    exact hmonoR.trans hEnd
  have hDhalf : t / 2 ≤
      ((spineW H.F false (jc + 1 + 1)).D : ℝ) :=
    D_ge_of_big n _ t ht ht3 hj2'
  have hpG : ∀ j, (spineW H.F false j).p = H.F.p :=
    fun j => (spineW_left_pq H.F j).1
  have hqG1 : ∀ j, 1 ≤ (spineW H.F false (j + 1)).q := by
    intro j
    rw [spineW_succ]
    show 1 ≤ (spineW H.F false j).leftChild.q
    rw [Farey.leftChild_q]
    have h1 := (spineW H.F false j).p_lt_D
    have h2 := hpG j
    omega

  have hstA : ∀ k, BrL n C H k → ∀ j, j < k →
      step n C (leftIter n C H j) =
        .branch (widOf n C (leftIter n C H j))
          (leftIter n C H (j + 1)) (rightOf n C (leftIter n C H j)) := by
    intro k hbr j hj
    obtain ⟨w', L, R, hs⟩ := hbr j hj
    exact leftIter_step n C H j w' L R hs
  have hhA : ∀ k, BrL n C H k → ∀ j, 1 ≤ j → j < k →
      11 ≤ (leftIter n C H j).w := by
    intro k hbr j _ hj
    obtain ⟨w', L, R, hs⟩ := hbr j hj
    have h1 := (step_branch_dims n C _ L R w' hs).1
    have h2 := postStrip_w_le n (leftIter n C H j)
    omega
  have hFA : ∀ k, BrL n C H k →
      (leftIter n C H k).F = spineW H.F false k :=
    fun k hbr => leftIter_F n C H k hbr
  have hcurvA : ∀ k, BrL n C H k → ∀ j, j < k →
      j ≤ jc + 1 → 25 * (leftIter n C H j).F.D ^ 3 < 4 * n := by
    intro k hbr j hj hjc
    have hbj : BrL n C H j := fun i hi => hbr i (by omega)
    rw [hFA j hbj]
    exact hcurvG j hjc
  have hall : ∀ m, m ≤ jc + 1 →
      (∃ k M r, 1 ≤ k ∧
        pathNode n C H (List.replicate k false) = some M ∧
        M.F = spineW H.F false k ∧
        step n C M =
          .leaf (.fallback r) (1 + min (postStrip n M).w (postStrip n M).h) ∧
        (M.F.D : ℝ) ≤ 61 / 100 * t ∧
        LamOf n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) - 21 / 2 <
          ((postStrip n M).w : ℝ) ∧
        LamOf n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) - 21 / 2 <
          ((postStrip n M).h : ℝ)) ∨ BrL n C H (m + 1) := by
    intro m
    induction m with
    | zero =>
      intro hm
      right
      intro j hj
      have hj0 : j = 0 := by omega
      subst j
      exact hH
    | succ m ih =>
      intro hm
      rcases ih (by omega) with hex | hbr
      · exact Or.inl hex
      · have hcA : ∀ j, j ≤ m →
            25 * (leftIter n C H j).F.D ^ 3 < 4 * n := by
          intro j hj
          exact hcurvA (m + 1) hbr j (by omega) (by omega)
        have hpEnd : ((leftIter n C H (m + 1)).F.p : ℝ) ≤ t / 3700 := by
          rw [hFA (m + 1) hbr, hpG]
          exact hpt
        have hDEnd : ((leftIter n C H (m + 1)).F.D : ℝ) ≤
            61 / 100 * t := by
          rw [hFA (m + 1) hbr]
          exact hD61G (m + 1) (by omega)
        rcases left_step_of_chain_survival_wide n C hC hn6
            (fun j => leftIter n C H j)
            (fun j => rightOf n C (leftIter n C H j))
            (fun j => widOf n C (leftIter n C H j)) m
            (by simpa [leftIter] using hhead) (hstA (m + 1) hbr)
            (hhA (m + 1) hbr) t ht ht4000 ht3 hcA hpEnd hDEnd with hb | hfb
        · obtain ⟨w', L, R, hs⟩ := hb
          right
          intro j hj
          by_cases hjm : j < m + 1
          · exact hbr j hjm
          · have hjm' : j = m + 1 := by omega
            subst hjm'
            exact ⟨w', L, R, hs⟩
        · obtain ⟨r, hr, hwΛ, hhΛ⟩ := hfb
          apply Or.inl
          refine ⟨m + 1, leftIter n C H (m + 1), r, by omega,
            pathNode_leftIter n C (m + 1) H hbr,
            hFA (m + 1) hbr, hr, hDEnd, hwΛ, hhΛ⟩
  rcases hall (jc + 1) le_rfl with hex | hbrF
  · exact hex
  · have hcA : ∀ j, j ≤ jc + 1 →
        25 * (leftIter n C H j).F.D ^ 3 < 4 * n := by
      intro j hj
      exact hcurvA (jc + 1 + 1) hbrF j (by omega) hj
    have hFe := hFA (jc + 1 + 1) hbrF
    have hbig : 4 * n ≤
        25 * (leftIter n C H (jc + 1 + 1)).F.D ^ 3 := by
      rw [hFe]
      exact hj2'
    have hcross : 390625 *
        (leftIter n C H (jc + 1 + 1)).F.D ^ 3 < 87808 * n := by
      rw [hFe]
      exact hj3'
    have hpe : (leftIter n C H (jc + 1 + 1)).F.p = H.F.p := by
      rw [hFe]
      exact hpG _
    have hDhalf' : t / 2 ≤
        ((leftIter n C H (jc + 1 + 1)).F.D : ℝ) := by
      rw [hFe]
      exact hDhalf
    have h1000e :
        1000 * (leftIter n C H (jc + 1 + 1)).F.p ≤
          (leftIter n C H (jc + 1 + 1)).F.D := by
      have h : ((1000 * (leftIter n C H (jc + 1 + 1)).F.p : ℕ) : ℝ) ≤
          ((leftIter n C H (jc + 1 + 1)).F.D : ℝ) := by
        push_cast
        rw [hpe]
        linarith
      exact_mod_cast h
    have h400e : 400 ≤ (leftIter n C H (jc + 1 + 1)).F.D := by
      have h : (400 : ℝ) ≤
          ((leftIter n C H (jc + 1 + 1)).F.D : ℝ) := by
        push_cast
        linarith [ht4000, hDhalf']
      exact_mod_cast h
    have hmpe :
        ((leftIter n C H (jc + 1 + 1)).F.p : ℝ) ≤ t / 3700 := by
      rw [hpe]
      exact hpt
    obtain ⟨r, hr, hDend, hwΛ, hhΛ⟩ :=
      left_fallback_of_chain_survival_wide n C hC hn6
        (leftIter n C H)
        (fun j => rightOf n C (leftIter n C H j))
        (fun j => widOf n C (leftIter n C H j)) (jc + 1)
        (by simpa [leftIter] using hhead) (hstA (jc + 1 + 1) hbrF)
        (hhA (jc + 1 + 1) hbrF) t ht ht4000 ht3 hcA hbig hcross
        h1000e h400e hmpe
    refine ⟨jc + 1 + 1, leftIter n C H (jc + 1 + 1), r, by omega,
      pathNode_leftIter n C (jc + 1 + 1) H hbrF, hFe, hr,
      hDend, hwΛ, hhΛ⟩

/-- Prefix-level right endpoint dichotomy used in the first-crossing induction. -/
theorem right_step_of_chain_survival_wide
    (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (A Ls : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hhead : RightHeadWideG n C (A 0))
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (Ls j) (A (j + 1)))
    (hh : ∀ j, 1 ≤ j → j < m + 1 → 11 ≤ (A j).h)
    (t : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hcurv : ∀ j, j ≤ m → 25 * (A j).F.D ^ 3 < 4 * n)
    (hqEnd : ((A (m + 1)).F.q : ℝ) ≤ t / 3700)
    (hDEnd : ((A (m + 1)).F.D : ℝ) ≤ 61 / 100 * t) :
    (∃ w' L R, step n C (A (m + 1)) = .branch w' L R) ∨
    (∃ r : FallbackReason,
      (step n C (A (m + 1)) =
        .leaf (.fallback r) (1 + min (postStrip n (A (m + 1))).w
          (postStrip n (A (m + 1))).h) ∧
      LamOf n (((A (m + 1)).F.q : ℕ) : ℝ)
        (((A (m + 1)).F.p : ℕ) : ℝ)
        (((A (m + 1)).F.D : ℕ) : ℝ) - 21 / 2 <
          ((postStrip n (A (m + 1))).w : ℝ) ∧
      LamOf n (((A (m + 1)).F.q : ℕ) : ℝ)
        (((A (m + 1)).F.p : ℕ) : ℝ)
        (((A (m + 1)).F.D : ℕ) : ℝ) - 21 / 2 <
          ((postStrip n (A (m + 1))).h : ℝ))) := by
  have hn : 0 < n := by omega
  have hhead' := rightHeadWideG_to n C (A 0) hhead
  obtain ⟨hI0, hp0, hq0, hw0⟩ := rightHeadWideG_spine_start n C (A 0) hhead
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
    (A 0) hhead A Ls w m rfl hst t ht ht4000 ht3 hcurv hqEnd
  have hEntry := right_head_entry_survival_wide n C hn6 A Ls w m
    hhead hst (hcurv 0 (Nat.zero_le _))
  obtain ⟨e0, g0⟩ := hEntry
  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gwOf n (A j) ≤ 0 :=
    rightHead_gw_wide n C hn6 (A 0) hhead' A Ls w m rfl (fun j hj => hst j (by omega))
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
  have hpq : (A (m + 1)).F.q < (A (m + 1)).F.p := by
    have hsP := hst m (by omega)
    have hF := (step_branch_F n C (A m) (Ls m) (A (m + 1)) (w m) hsP).2
    rw [hF, Farey.rightChild_p, Farey.rightChild_q]
    exact (A m).F.q_lt_D
  have hpEnd : 0 < (A (m + 1)).F.p := lt_trans hEndPos hpq
  have hΛ : 23 ≤ LamOf n (((A (m + 1)).F.q : ℕ) : ℝ)
      (((A (m + 1)).F.p : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) := by
    by_cases hlarge : 1000 * (A (m + 1)).F.q ≤ (A (m + 1)).F.D
    · have hDe : (A (m + 1)).F.D =
          (A (m + 1)).F.q + (A (m + 1)).F.p + (A (m + 1)).F.K := by
        have := (A (m + 1)).F.D_eq
        omega
      have hKe : (A (m + 1)).F.K ^ 2 =
          4 * (A (m + 1)).F.q * (A (m + 1)).F.p + 1 := by
        rw [(A (m + 1)).F.K_sq]
        ring
      have hmoNat := pq_ge_fifty _ _ _ _ hDe hKe hEndPos hlarge
      have hmo : (50 : ℝ) ≤
          ((A (m + 1)).F.q : ℝ) * ((A (m + 1)).F.p : ℝ) := by
        exact_mod_cast hmoNat
      exact lam_ge_23_of_wide_bounds_3700 n
        ((A (m + 1)).F.q : ℝ) ((A (m + 1)).F.p : ℝ)
        ((A (m + 1)).F.D : ℝ) t ht3
        (by exact_mod_cast hEndPos) (by exact_mod_cast hpEnd)
        hqEnd hmo (by exact_mod_cast hDpos) hDEnd
    · have hDleNat : (A (m + 1)).F.D ≤ 1000 * (A (m + 1)).F.q := by omega
      have hDle : ((A (m + 1)).F.D : ℝ) ≤
          1000 * ((A (m + 1)).F.q : ℝ) := by exact_mod_cast hDleNat
      exact le_trans (by norm_num : (23 : ℝ) ≤ 40) (lam_gt_forty_of_D_le_1000m_wide_3700 n
        ((A (m + 1)).F.q : ℝ) ((A (m + 1)).F.p : ℝ)
        ((A (m + 1)).F.D : ℝ) t ht3
        (by exact_mod_cast hEndPos) (by exact_mod_cast hpEnd)
        hqEnd (by exact_mod_cast hDpos) hDle).le
  have hB : eps2 n (postStrip n (A (m + 1))) ≤ 17 / 2 := by
    have hpost := (postStrip_eps2 n (A (m + 1))).2
    linarith
  have hsP := hst m (by omega)
  have hpP : 0 < (A m).F.p := by
    by_cases hm0 : m = 0
    · subst hm0
      exact hp0
    · obtain ⟨k, rfl⟩ : ∃ k, m = k + 1 := ⟨m - 1, by omega⟩
      have hsk := hst k (by omega)
      have hFk := (step_branch_F n C (A k) (Ls k) (A (k + 1)) (w k) hsk).2
      have hqk := Sf.hq k (by omega)
      have hqD := (A k).F.q_lt_D
      rw [hFk, Farey.rightChild_p]
      omega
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
  exact right_step_dichotomy_survival_wide n C hn (by omega)
    (fun j => A (j + 1)) S (A m) (Ls m) (w m) hsP hIP hpP hqP
    e0 g0 hup hKHA.1 hKHA.2 hpq hΛ he1

/--
Starting from a wide right head whose first step branches, iteration along
the Farey right spine reaches a fallback. The first cubic crossing carries
the 61/100 determinant bound and the product-50 certificate.
-/
theorem right_spine_fallback_survival_wide
    (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (H : Node) (hhead : RightHeadWideG n C H)
    (t : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hq : 0 < H.F.q) (hqs : (H.F.q : ℝ) ≤ t / 3700)
    (hDH : (H.F.D : ℝ) ≤ 9 * t / 3700)
    (hH : ∃ w L R, step n C H = .branch w L R) :
    ∃ k M r, 1 ≤ k ∧
      pathNode n C H (List.replicate k true) = some M ∧
      M.F = spineW H.F true k ∧
      step n C M =
        .leaf (.fallback r) (1 + min (postStrip n M).w (postStrip n M).h) ∧
      (M.F.D : ℝ) ≤ 61 / 100 * t ∧
      LamOf n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) - 21 / 2 <
        ((postStrip n M).w : ℝ) ∧
      LamOf n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) - 21 / 2 <
        ((postStrip n M).h : ℝ) := by
  classical
  have hn : 0 < n := by omega
  have hqt : (H.F.q : ℝ) ≤ t / 3700 := hqs
  have hrcD : H.F.rightChild.D ≤ 4 * H.F.D := by
    rw [Farey.rightChild_D, Farey.D_eq]
    omega
  have hrcR : (H.F.rightChild.D : ℝ) ≤ 9 / 1000 * t := by
    have h : (H.F.rightChild.D : ℝ) ≤ 4 * (H.F.D : ℝ) := by
      exact_mod_cast hrcD
    have hDH' : (H.F.D : ℝ) ≤ 9 / 3700 * t := by
      nlinarith [hDH]
    nlinarith [h, hDH']
  have hD1 : 25 * H.F.rightChild.D ^ 3 < 4 * n := by
    have h := cube_small_real n t (H.F.rightChild.D : ℝ)
      (9 / 1000) ht ht3 (by norm_num) (Nat.cast_nonneg _) hrcR
    exact_mod_cast h
  have hsm : 25 * (1206 * H.F.q) ^ 3 < 4 * n := by
    have hx : ((1206 * H.F.q : ℕ) : ℝ) ≤
        (1206 / 3700 : ℝ) * t := by
      push_cast
      nlinarith [hqs]
    have h := cube_small_real n t ((1206 * H.F.q : ℕ) : ℝ)
      (1206 / 3700) ht ht3 (by norm_num) (Nat.cast_nonneg _) hx
    exact_mod_cast h
  have hq' : 0 < H.F.rightChild.q := by
    rw [Farey.rightChild_q]
    exact hq
  obtain ⟨jc, hj1, hj2, hj3⟩ :=
    right_spine_cross' H.F.rightChild n hq' hD1
      (by rw [Farey.rightChild_q]; exact hsm)
  have hj1' : 25 * (spineW H.F true (jc + 1)).D ^ 3 < 4 * n := by
    rw [spineW_rightChild_shift]
    exact hj1
  have hj2' : 4 * n ≤
      25 * (spineW H.F true (jc + 1 + 1)).D ^ 3 := by
    rw [spineW_rightChild_shift]
    exact hj2
  have hj3' : 390625 * (spineW H.F true (jc + 1 + 1)).D ^ 3 <
      87808 * n := by
    rw [spineW_rightChild_shift]
    exact hj3
  have hcurvG : ∀ j, j ≤ jc + 1 →
      25 * (spineW H.F true j).D ^ 3 < 4 * n := by
    intro j hj
    have hmono := spineW_D_mono H.F true hj
    have hpow := Nat.pow_le_pow_left hmono 3
    omega
  have hD61G : ∀ j, j ≤ jc + 1 + 1 →
      ((spineW H.F true j).D : ℝ) ≤ 61 / 100 * t := by
    intro j hj
    have hEnd := D_le_61_of_cross n
      (spineW H.F true (jc + 1 + 1)).D t ht ht3 hj3'
    have hmono := spineW_D_mono H.F true hj
    have hmonoR : ((spineW H.F true j).D : ℝ) ≤
        ((spineW H.F true (jc + 1 + 1)).D : ℝ) := by
      exact_mod_cast hmono
    exact hmonoR.trans hEnd
  have hDhalf : t / 2 ≤
      ((spineW H.F true (jc + 1 + 1)).D : ℝ) :=
    D_ge_of_big n _ t ht ht3 hj2'
  have hqG : ∀ j, (spineW H.F true j).q = H.F.q :=
    fun j => (spineW_right_pq H.F j).1
  have hpG1 : ∀ j, 1 ≤ (spineW H.F true (j + 1)).p := by
    intro j
    rw [spineW_succ]
    show 1 ≤ (spineW H.F true j).rightChild.p
    rw [Farey.rightChild_p]
    have h1 := (spineW H.F true j).q_lt_D
    have h2 := hqG j
    omega

  have hstA : ∀ k, BrR n C H k → ∀ j, j < k →
      step n C (rightIter n C H j) =
        .branch (widOf n C (rightIter n C H j))
          (leftOf n C (rightIter n C H j)) (rightIter n C H (j + 1)) := by
    intro k hbr j hj
    obtain ⟨w', L, R, hs⟩ := hbr j hj
    exact rightIter_step n C H j w' L R hs
  have hhA : ∀ k, BrR n C H k → ∀ j, 1 ≤ j → j < k →
      11 ≤ (rightIter n C H j).h := by
    intro k hbr j _ hj
    obtain ⟨w', L, R, hs⟩ := hbr j hj
    have h1 := (step_branch_dims n C _ L R w' hs).2
    have h2 := postStrip_h_le n (rightIter n C H j)
    omega
  have hFA : ∀ k, BrR n C H k →
      (rightIter n C H k).F = spineW H.F true k :=
    fun k hbr => rightIter_F n C H k hbr
  have hcurvA : ∀ k, BrR n C H k → ∀ j, j < k →
      j ≤ jc + 1 → 25 * (rightIter n C H j).F.D ^ 3 < 4 * n := by
    intro k hbr j hj hjc
    have hbj : BrR n C H j := fun i hi => hbr i (by omega)
    rw [hFA j hbj]
    exact hcurvG j hjc
  have hall : ∀ m, m ≤ jc + 1 →
      (∃ k M r, 1 ≤ k ∧
        pathNode n C H (List.replicate k true) = some M ∧
        M.F = spineW H.F true k ∧
        step n C M =
          .leaf (.fallback r) (1 + min (postStrip n M).w (postStrip n M).h) ∧
        (M.F.D : ℝ) ≤ 61 / 100 * t ∧
        LamOf n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) - 21 / 2 <
          ((postStrip n M).w : ℝ) ∧
        LamOf n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) - 21 / 2 <
          ((postStrip n M).h : ℝ)) ∨ BrR n C H (m + 1) := by
    intro m
    induction m with
    | zero =>
      intro hm
      right
      intro j hj
      have hj0 : j = 0 := by omega
      subst j
      exact hH
    | succ m ih =>
      intro hm
      rcases ih (by omega) with hex | hbr
      · exact Or.inl hex
      · have hcA : ∀ j, j ≤ m →
            25 * (rightIter n C H j).F.D ^ 3 < 4 * n := by
          intro j hj
          exact hcurvA (m + 1) hbr j (by omega) (by omega)
        have hqEnd : ((rightIter n C H (m + 1)).F.q : ℝ) ≤ t / 3700 := by
          rw [hFA (m + 1) hbr, hqG]
          exact hqt
        have hDEnd : ((rightIter n C H (m + 1)).F.D : ℝ) ≤
            61 / 100 * t := by
          rw [hFA (m + 1) hbr]
          exact hD61G (m + 1) (by omega)
        rcases right_step_of_chain_survival_wide n C hC hn6
            (fun j => rightIter n C H j)
            (fun j => leftOf n C (rightIter n C H j))
            (fun j => widOf n C (rightIter n C H j)) m
            (by simpa [rightIter] using hhead) (hstA (m + 1) hbr)
            (hhA (m + 1) hbr) t ht ht4000 ht3 hcA hqEnd hDEnd with hb | hfb
        · obtain ⟨w', L, R, hs⟩ := hb
          right
          intro j hj
          by_cases hjm : j < m + 1
          · exact hbr j hjm
          · have hjm' : j = m + 1 := by omega
            subst hjm'
            exact ⟨w', L, R, hs⟩
        · obtain ⟨r, hr, hwΛ, hhΛ⟩ := hfb
          apply Or.inl
          refine ⟨m + 1, rightIter n C H (m + 1), r, by omega,
            pathNode_rightIter n C (m + 1) H hbr,
            hFA (m + 1) hbr, hr, hDEnd, hwΛ, hhΛ⟩
  rcases hall (jc + 1) le_rfl with hex | hbrF
  · exact hex
  · have hcA : ∀ j, j ≤ jc + 1 →
        25 * (rightIter n C H j).F.D ^ 3 < 4 * n := by
      intro j hj
      exact hcurvA (jc + 1 + 1) hbrF j (by omega) hj
    have hFe := hFA (jc + 1 + 1) hbrF
    have hbig : 4 * n ≤
        25 * (rightIter n C H (jc + 1 + 1)).F.D ^ 3 := by
      rw [hFe]
      exact hj2'
    have hcross : 390625 *
        (rightIter n C H (jc + 1 + 1)).F.D ^ 3 < 87808 * n := by
      rw [hFe]
      exact hj3'
    have hqe : (rightIter n C H (jc + 1 + 1)).F.q = H.F.q := by
      rw [hFe]
      exact hqG _
    have hDhalf' : t / 2 ≤
        ((rightIter n C H (jc + 1 + 1)).F.D : ℝ) := by
      rw [hFe]
      exact hDhalf
    have h1000e :
        1000 * (rightIter n C H (jc + 1 + 1)).F.q ≤
          (rightIter n C H (jc + 1 + 1)).F.D := by
      have h : ((1000 * (rightIter n C H (jc + 1 + 1)).F.q : ℕ) : ℝ) ≤
          ((rightIter n C H (jc + 1 + 1)).F.D : ℝ) := by
        push_cast
        rw [hqe]
        nlinarith
      exact_mod_cast h
    have h400e :
        400 ≤ (rightIter n C H (jc + 1 + 1)).F.D := by
      have h : (400 : ℝ) ≤
          ((rightIter n C H (jc + 1 + 1)).F.D : ℝ) := by
        push_cast
        nlinarith [ht4000, hDhalf']
      exact_mod_cast h
    have hmqe :
        ((rightIter n C H (jc + 1 + 1)).F.q : ℝ) ≤ t / 3700 := by
      rw [hqe]
      exact hqt
    obtain ⟨r, hr, hDend, hwΛ, hhΛ⟩ :=
      right_fallback_of_chain_survival_wide n C hC hn6
        (rightIter n C H)
        (fun j => leftOf n C (rightIter n C H j))
        (fun j => widOf n C (rightIter n C H j)) (jc + 1)
        (by simpa [rightIter] using hhead) (hstA (jc + 1 + 1) hbrF)
        (hhA (jc + 1 + 1) hbrF) t ht ht4000 ht3 hcA hbig hcross
        h1000e h400e hmqe
    refine ⟨jc + 1 + 1, rightIter n C H (jc + 1 + 1), r, by omega,
      pathNode_rightIter n C (jc + 1 + 1) H hbrF, hFe, hr,
      hDend, hwΛ, hhΛ⟩

end Sladkey
end DirichletDivisor
