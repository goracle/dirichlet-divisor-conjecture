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
          (postStrip n (A (m + 1)).h) ∧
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
        (fun j hj => hKHA.1 j (by omega))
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
  have hqEnd : 0 < (A (m + 1)).F.q :=
    lt_trans hEndPos ((A (m + 1)).F.p_lt_D.trans_le (by
      have := (A (m + 1)).F.q_lt_D
      omega))
  have hDpos : 0 < (A (m + 1)).F.D :=
    lt_of_lt_of_le hEndPos (A (m + 1)).F.p_lt_D.le
  have hD61 : ((A (m + 1)).F.D : ℝ) ≤ 61 / 100 * t :=
    D_le_61_of_cross n (A (m + 1)).F.D t ht ht3 hcross
  have hΛ : 23 ≤ LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
      (((A (m + 1)).F.q : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) := by
    by_cases hlarge : 1000 * (A (m + 1)).F.p ≤ (A (m + 1)).F.D
    · have hmoNat := pq_ge_fifty _ _ _ _ (A (m + 1)).F.D_eq
        (A (m + 1)).F.K_sq hEndPos hlarge
      have hmo : (50 : ℝ) ≤
          ((A (m + 1)).F.p : ℝ) * ((A (m + 1)).F.q : ℝ) := by
        exact_mod_cast hmoNat
      exact lam_ge_23_of_wide_bounds n
        ((A (m + 1)).F.p : ℝ) ((A (m + 1)).F.q : ℝ)
        ((A (m + 1)).F.D : ℝ) t ht3
        (by exact_mod_cast hEndPos) (by
          have hq := Sf.hpos (m + 1) le_rfl
          exact_mod_cast hq)
        (by
          have hpEq : (A (m + 1)).F.p = (A 1).F.p :=
            (left_K_ge n (fun j => A (j + 1)) S m le_rfl).1
          have hpEqR : ((A (m + 1)).F.p : ℝ) = ((A 1).F.p : ℝ) := by
            exact_mod_cast hpEq.symm
          calc
            ((A (m + 1)).F.p : ℝ) = ((A 1).F.p : ℝ) := hpEqR
            _ ≤ t / 4000 := by
              -- the entry side is constant on a left spine
              have hp0' : ((A 1).F.p : ℝ) = ((A (m + 1)).F.p : ℝ) := hpEqR.symm
              linarith)
        hmo hDpos hD61
    · have hDle : ((A (m + 1)).F.D : ℝ) ≤
          1000 * ((A (m + 1)).F.p : ℝ) := by
        exact_mod_cast (Nat.le_of_not_ge hlarge)
      have hpt : ((A (m + 1)).F.p : ℝ) ≤ t / 4000 := hmp
      exact (lam_gt_forty_of_D_le_1000m_wide n
        ((A (m + 1)).F.p : ℝ) ((A (m + 1)).F.q : ℝ)
        ((A (m + 1)).F.D : ℝ) t ht3
        (by exact_mod_cast hEndPos) (by exact_mod_cast hqEnd)
        hpt (by exact_mod_cast hDpos) hDle).le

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
  have hDims := left_node_dims_of_lam23_wide n C hn hC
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

end Sladkey
end DirichletDivisor
