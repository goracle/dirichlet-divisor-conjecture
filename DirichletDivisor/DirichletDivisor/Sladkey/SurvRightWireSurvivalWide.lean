import DirichletDivisor.Sladkey.SurvRightWireWide
import DirichletDivisor.Sladkey.DLSpineRootSurvivalWide
import DirichletDivisor.Sladkey.SurvCrossDimsWide
import DirichletDivisor.Sladkey.SurvRightChildSurvivalWide

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- The complete right-spine wire in the t/4000 regime. -/
theorem right_branch_of_chain_survival_wide
    (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (A Ls : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hhead : RightHeadWideG n C (A 0))
    (hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (Ls j) (A (j + 1)))
    (hh : ∀ j, 1 ≤ j → j < m + 1 → 11 ≤ (A j).h)
    (e0 : eps2 n (A 1) ≤ 13 / 2) (g0 : -3 < gwOf n (A 1))
    (hK : ∀ j : ℕ, j ≤ m →
      ((A (j + 1)).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      4 / 5 *
        (Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n)) /
          ((A (j + 1)).F.q : ℝ)))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc : c ≤ 1 / 3700)
    (hmEnd : ((A (m + 1)).F.m : ℝ) ≤ c * t)
    (hDEnd : ((A (m + 1)).F.D : ℝ) ≤ 9 * c * t) :
    ∃ (w' : ℕ) (L R : Node),
      step n C (A (m + 1)) = .branch w' L R := by
  have hn : 0 < n := by omega
  obtain ⟨hI0, hp0, hq0, hw0⟩ :=
    rightHeadWideG_spine_start n C (A 0) hhead
  have Sf : IsRightSpine n A (m + 1) :=
    isRightSpine_of_chain n C (m + 1) A Ls w hI0 hp0 hq0 hw0 hst
  have hs0 := hst 0 (by omega)
  have hF0 := (step_branch_F n C (A 0) (Ls 0) (A 1) (w 0) hs0).2
  have hI1 : OffInv n (A 1) :=
    (step_branch_inv n C (A 0) (Ls 0) (A 1) (w 0) hs0 hI0 hp0).2
  have hpall : ∀ j, j ≤ m + 1 → 0 < (A j).F.p := by
    intro j hj
    rcases j with _ | k
    · exact hp0
    · have hF := (step_branch_F n C (A k) (Ls k)
        (A (k + 1)) (w k) (hst k (by omega))).2
      rw [hF, Farey.rightChild_p]
      exact lt_of_lt_of_le (Sf.hq k (by omega)) (A k).F.q_lt_D.le
  have hp1 : 0 < (A 1).F.p := hpall 1 (by omega)
  have hq1 : 0 < (A 1).F.q := Sf.hq 1 (by omega)
  have hw1 : 1 ≤ (A 1).w := by
    have := step_branch_pos n C (A 0) (Ls 0) (A 1) (w 0) hs0
    omega
  have S : IsRightSpine n (fun j => A (j + 1)) m :=
    isRightSpine_of_chain n C m (fun j => A (j + 1))
      (fun j => Ls (j + 1)) (fun j => w (j + 1))
      hI1 hp1 hq1 hw1 (fun j hj => hst (j + 1) (by omega))
  have hc3500 : c ≤ 1 / 3500 := le_trans hc (by norm_num)
  have hcurv := dl_right_spine_curvature_of_endpoint_survival_wide
    n A Sf t c ht ht3 hc0 hc3500 hmEnd hDEnd
  have hkP : ((A m).F.D : ℝ) ≤
      (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((A m).F.D : ℝ)) :=
    (hcurv m (by omega)).2.2
  have hsP := hst m (by omega)
  have hpP : 0 < (A m).F.p := hpall m (by omega)
  have hqP : 0 < (A m).F.q := Sf.hq m (by omega)
  have hIP : OffInv n (A m) := Sf.inv m (by omega)
  have hqp0 : (A 1).F.q < (A 1).F.p := by
    rw [hF0, Farey.rightChild_p, Farey.rightChild_q]
    exact (A 0).F.q_lt_D
  have hqpEnd : (A (m + 1)).F.q < (A (m + 1)).F.p := by
    have hF := (step_branch_F n C (A m) (Ls m)
      (A (m + 1)) (w m) hsP).2
    rw [hF, Farey.rightChild_p, Farey.rightChild_q]
    exact (A m).F.q_lt_D
  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gwOf n (A j) ≤ 0 :=
    rightHead_gw_wide n C hn6 (A 0) (rightHeadWideG_to n C _ hhead)
      A Ls w m rfl (fun j hj => hst j (by omega))
      (fun j h1 hj => hh j h1 (by omega))
  have hup_A :
      ∀ j, j < m → FireRow n (A (j + 1)) → UpperOKRow n (A (j + 1)) := by
    intro j hj _
    exact upperOKRow_of_gw_le n _ (Sf.hq (j + 1) (by omega))
      (hg_A (j + 1) (by omega) (by omega))
      (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).2
  have hK' : ∀ j : ℕ, j ≤ m →
      ((A (j + 1)).F.K : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n)) := by
    intro j hj
    have hY : 0 ≤ Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n)) := by positivity
    nlinarith [hK j hj, hY]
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
      have hPrefix := right_node_inputs_survival_wide n hn
        (fun j => A (j + 1)) S1 e0 g0
        (fun j hj => hup_A j (by omega))
        (fun j hj => hK' j (by omega))
        (fun j hj => hA j (by omega))
        (m - 1) (by omega)
      obtain ⟨u, v, hu, hN⟩ := S.step (m - 1) (by omega)
      have hN' : A (m + 1) = (postStrip n (A m)).child2 u v := by
        simpa only [hsub] using hN
      have hPrefix' :
          eps2 n (postStrip n (A m)) ≤ eps2 n (A 1) + 1 := by
        simpa only [hsub] using hPrefix.1
      rw [hN', eps2_right]
      exact hPrefix'
  have hB : eps2 n (postStrip n (A (m + 1))) ≤ 17 / 2 := by
    have hpost := (postStrip_eps2 n (A (m + 1))).2
    linarith
  have hp : 0 < (A (m + 1)).F.p := hpall (m + 1) le_rfl
  have hq : 0 < (A (m + 1)).F.q := Sf.hq (m + 1) le_rfl
  have hp1' : 1 ≤ (A (m + 1)).F.p := hp
  have hq1' : 1 ≤ (A (m + 1)).F.q := hq
  have hD0 : 0 < (A (m + 1)).F.D :=
    lt_of_lt_of_le hp (A (m + 1)).F.p_lt_D.le
  have hmeq : (A (m + 1)).F.m = (A (m + 1)).F.q := by
    unfold Farey.m
    exact Nat.min_eq_right hqpEnd.le
  have hmq : ((A (m + 1)).F.q : ℝ) ≤ c * t := by
    rw [hmeq] at hmEnd
    exact hmEnd
  have hΛ : 40 < LamOf n (((A (m + 1)).F.q : ℕ) : ℝ)
      (((A (m + 1)).F.p : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) :=
    lam_gt_forty_small_survival_wide n _ _ _ t c
      (by exact_mod_cast hq1') (by exact_mod_cast hp1')
      (by exact_mod_cast hD0) ht ht3 hc hmq hDEnd
  have hhM := right_height_succ n C hn (A m) (Ls m)
    (A (m + 1)) (w m) hsP hIP hpP hqP (17 / 2)
    (by linarith) hB
  have hh11M : 11 ≤ (A (m + 1)).h := by
    have h1 := postStrip_h_le n (A (m + 1))
    have h2 : (30 : ℝ) <
        ((postStrip n (A (m + 1))).h : ℝ) := by linarith
    have h3 : 30 < (postStrip n (A (m + 1))).h := by exact_mod_cast h2
    omega
  have hg_B : ∀ j, 1 ≤ j → j ≤ m + 1 → gwOf n (A j) ≤ 0 := by
    refine rightHead_gw_wide n C hn6 (A 0)
      (rightHeadWideG_to n C _ hhead) A Ls w (m + 1)
      rfl (fun j hj => hst j hj) ?_
    intro j h1 h2
    by_cases hj : j < m + 1
    · exact hh j h1 hj
    · have hj' : j = m + 1 := by omega
      rw [hj']
      exact hh11M
  have hup :
      ∀ j, j ≤ m → FireRow n (A (j + 1)) → UpperOKRow n (A (j + 1)) := by
    intro j hj _
    exact upperOKRow_of_gw_le n _ (Sf.hq (j + 1) (by omega))
      (hg_B (j + 1) (by omega) (by omega))
      (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).2
  have hg := step_branch_g_right n C hn
    (A m) (Ls m) (A (m + 1)) (w m) hsP hIP hpP
  have hg' : -2 < gOf n (postStrip n (A (m + 1))) := by
    rw [gOf_postStrip n _ (by omega)]
    exact hg
  have h5 := step_branch_R_eps1_le_five n C hn
    (A m) (Ls m) (A (m + 1)) (w m) hsP hIP hpP hkP
  have h6 := (postStrip_eps1 n (A (m + 1))).2
  have he1 : eps1 n (postStrip n (A (m + 1))) ≤ 15 / 2 := by
    linarith
  have hΛ23 :
      23 ≤ LamOf n (((A (m + 1)).F.q : ℕ) : ℝ)
        (((A (m + 1)).F.p : ℕ) : ℝ)
        (((A (m + 1)).F.D : ℕ) : ℝ) := by
    linarith
  obtain ⟨hDims, -, -⟩ :=
    right_node_dims_of_lam23_wide n C hn (by omega)
      (fun j => A (j + 1)) S (A m) (Ls m) (w m) hsP hIP hpP hqP
      e0 g0 hup hK hA hqpEnd hΛ23 he1
  rcases hDims with ⟨hwC, hhC⟩
  exact right_child_branch_survival_wide n C hn
    (fun j => A (j + 1)) S e0 g0 hup hK hA t c ht ht3 hc
    hqp0 hqpEnd hmEnd hDEnd he1 hwC hhC hg'

end Sladkey
end DirichletDivisor
