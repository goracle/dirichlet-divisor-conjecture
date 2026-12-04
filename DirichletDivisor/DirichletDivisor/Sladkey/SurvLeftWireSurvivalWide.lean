import DirichletDivisor.Sladkey.SurvLeftWireWide
import DirichletDivisor.Sladkey.DLSpineRootSurvivalWide
import DirichletDivisor.Sladkey.SurvCrossDimsWide
import DirichletDivisor.Sladkey.SurvLeftChildSurvivalWide

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- The complete left-spine wire in the t/4000 regime. -/
theorem left_branch_of_chain_survival_wide
    (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (A Rr : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hhead : LeftHeadWideG n C (A 0))
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (A (j + 1)) (Rr j))
    (hh : ∀ j, 1 ≤ j → j < m + 1 → 11 ≤ (A j).w)
    (e0 : eps1 n (A 1) ≤ 13 / 2) (g0 : -3 < gOf n (A 1))
    (hK : ∀ j : ℕ, j ≤ m →
      ((A (j + 1)).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      4 / 5 *
        (Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) /
          ((A (j + 1)).F.p : ℝ)))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc : c ≤ 1 / 3700)
    (hmEnd : ((A (m + 1)).F.m : ℝ) ≤ c * t)
    (hDEnd : ((A (m + 1)).F.D : ℝ) ≤ 9 * c * t) :
    ∃ (w' : ℕ) (L R : Node),
      step n C (A (m + 1)) = .branch w' L R := by
  have hn : 0 < n := by omega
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
    have := step_branch_pos n C (A 0) (A 1) (Rr 0) (w 0) hs0
    omega
  have S : IsLeftSpine n (fun j => A (j + 1)) m :=
    isLeftSpine_of_chain n C m (fun j => A (j + 1))
      (fun j => Rr (j + 1)) (fun j => w (j + 1))
      hI1 hp1 hh1 (fun j hj => hst (j + 1) (by omega))
  have hc3500 : c ≤ 1 / 3500 := le_trans hc (by norm_num)
  have hcurv := dl_left_spine_curvature_of_endpoint_survival_wide
    n A Sf t c ht ht3 hc0 hc3500 hmEnd hDEnd
  have hkP : ((A m).F.D : ℝ) ≤
      (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((A m).F.D : ℝ)) :=
    (hcurv m (by omega)).2.2
  have hsP := hst m (by omega)
  have hpP : 0 < (A m).F.p := Sf.hp m (by omega)
  have hpq : (A (m + 1)).F.p < (A (m + 1)).F.q := by
    have hF := (step_branch_F n C (A m) (A (m + 1))
      (Rr m) (w m) hsP).1
    rw [hF, Farey.leftChild_p, Farey.leftChild_q]
    exact (A m).F.p_lt_D
  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gOf n (A j) ≤ 0 :=
    leftHead_g_wide n C hn6 (A 0) (leftHeadWideG_to n C _ hhead)
      A Rr w m rfl (fun j hj => hst j (by omega))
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
  have hK' : ∀ j : ℕ, j ≤ m →
      ((A (j + 1)).F.K : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) := by
    intro j hj
    have hY : 0 ≤ Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) := by positivity
    nlinarith [hK j hj, hY]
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
      have hPrefix := left_node_inputs_survival_wide n hn
        (fun j => A (j + 1)) S1 e0 g0
        (fun j hj => hup_A j (by omega))
        (fun j hj => hK' j (by omega))
        (fun j hj => hA j (by omega))
        (m - 1) (by omega)
      obtain ⟨u, v, hv, hN⟩ := S.step (m - 1) (by omega)
      have hN' : A (m + 1) = (postStrip n (A m)).child1 u v := by
        simpa only [hsub] using hN
      have hPrefix' :
          eps1 n (postStrip n (A m)) ≤ eps1 n (A 1) + 1 := by
        simpa only [hsub] using hPrefix.1
      rw [hN', eps1_left]
      exact hPrefix'
  have hB : eps1 n (postStrip n (A (m + 1))) ≤ 17 / 2 := by
    have hpost := (postStrip_eps1 n (A (m + 1))).2
    linarith
  have hp : 0 < (A (m + 1)).F.p := Sf.hp (m + 1) le_rfl
  have hq : 0 < (A (m + 1)).F.q := lt_trans hp hpq
  have hD0 : 0 < (A (m + 1)).F.D :=
    lt_of_lt_of_le hp (A (m + 1)).F.p_lt_D.le
  have hmeq : (A (m + 1)).F.m = (A (m + 1)).F.p := by
    unfold Farey.m
    exact Nat.min_eq_left hpq.le
  have hmp : ((A (m + 1)).F.p : ℝ) ≤ c * t := by
    rw [hmeq] at hmEnd
    exact hmEnd
  have hΛ : 40 < LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
      (((A (m + 1)).F.q : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) :=
    lam_gt_forty_small_survival_wide n _ _ _ t c
      (by exact_mod_cast hp) (by exact_mod_cast hq)
      (by exact_mod_cast hD0) ht ht3 hc hmp hDEnd
  have hwM := left_width_succ n C hn (A m) (A (m + 1))
    (Rr m) (w m) hsP hpP (17 / 2) (by linarith) hB
  have hw11M : 11 ≤ (A (m + 1)).w := by
    have h1 := postStrip_w_le n (A (m + 1))
    have h2 : (31 : ℝ) <
        ((postStrip n (A (m + 1))).w : ℝ) := by linarith
    have h3 : 31 < (postStrip n (A (m + 1))).w := by exact_mod_cast h2
    omega
  have hg_B : ∀ j, 1 ≤ j → j ≤ m + 1 → gOf n (A j) ≤ 0 := by
    refine leftHead_g_wide n C hn6 (A 0)
      (leftHeadWideG_to n C _ hhead) A Rr w (m + 1)
      rfl (fun j hj => hst j hj) ?_
    intro j h1 h2
    by_cases hj : j < m + 1
    · exact hh j h1 hj
    · have hj' : j = m + 1 := by omega
      rw [hj']
      exact hw11M
  have hup :
      ∀ j, j ≤ m → FireCol n (A (j + 1)) →
        UpperOK n (strip1 n (A (j + 1))) := by
    intro j hj _
    refine upperOK_of_g_le n _
      (by rw [strip1_F]; exact Sf.hp (j + 1) (by omega)) ?_ ?_
    · rw [gOf_strip1 n _ (Sf.hpos (j + 1) (by omega))]
      exact hg_B (j + 1) (by omega) (by omega)
    · rw [eps1_strip1]
      exact (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).1
  have hgw := (step_branch_gw_left n C (A m) (A (m + 1))
    (Rr m) (w m) hsP hpP).1
  have hgw' : -1 < gwOf n (postStrip n (A (m + 1))) := by
    rw [gwOf_postStrip n _ (by omega)]
    exact hgw
  have h5 := step_branch_L_eps2_le_five n C hn
    (A m) (A (m + 1)) (Rr m) (w m) hsP
    (Sf.inv m (by omega)) hpP hkP
  have h6 := eps2_post_le_succ n (A (m + 1))
  have he2 : eps2 n (postStrip n (A (m + 1))) ≤ 15 / 2 := by
    linarith
  have hΛ23 :
      23 ≤ LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
        (((A (m + 1)).F.q : ℕ) : ℝ)
        (((A (m + 1)).F.D : ℕ) : ℝ) := by
    linarith
  obtain ⟨hDims, -, -⟩ :=
    left_node_dims_of_lam23_wide n C hn (by omega)
      (fun j => A (j + 1)) S (A m) (Rr m) (w m) hsP hpP
      e0 g0 hup hK hA hpq hΛ23 he2
  rcases hDims with ⟨hwC, hhC⟩
  exact left_child_branch_survival_wide n C hn
    (fun j => A (j + 1)) S e0 g0 hup hK hA t c ht ht3 hc hpq
    hmEnd hDEnd he2 hwC hhC hgw'

end Sladkey
end DirichletDivisor
