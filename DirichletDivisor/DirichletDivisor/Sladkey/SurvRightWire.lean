import DirichletDivisor.Sladkey.SurvRightChild
import DirichletDivisor.Sladkey.SurvPath
import DirichletDivisor.Sladkey.Prop6Eps
import DirichletDivisor.Sladkey.Prop6Final
import DirichletDivisor.Sladkey.Prop6Right
import DirichletDivisor.Sladkey.Prop6RightH
import DirichletDivisor.Sladkey.DLSpine
import DirichletDivisor.Sladkey.TreeSpan3Root
import DirichletDivisor.Sladkey.SpineBridge
import DirichletDivisor.Sladkey.RowSlack

set_option linter.style.whitespace false

/-!
# Sladkey: a right-chain node in `A` is a branch (wiring of `RCtx` to `right_child_branch`)

Mirror of `SurvLeftWire`.  `right_branch_of_chain` takes the chain `A 0, …, A (m+1)` (head `A 0`,
a root or a left child) and the spine `N j = A (j+1)` (it starts at the head's right child).  The
entry facts (`e0`, `g0`, `hK`, `hA`) are hypotheses, supplied separately for root heads and
left-child heads in `SurvRightEntry`.

Circularity at the endpoint `M = A (m+1)`: `g_w(M) ≤ 0` (needed for `hup m`) needs `11 ≤ M.h`.
This is obtained first from a coarse `ε₂(postStrip M) ≤ 17/2` (`right_eps2_endpoint_le`, which only
uses `hup` at `j < m`), then `rightHead_gw` is run up to and including `M`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem right_eps2_endpoint_le (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (e0 : eps2 n (N 0) ≤ 13 / 2) (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j < m → FireRow n (N j) → UpperOKRow n (N j))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) / ((N j).F.q : ℝ))) :
    eps2 n (N m) ≤ eps2 n (N 0) + 1 := by
  rcases m with _ | k
  · linarith
  · have S1 : IsRightSpine n N k :=
      ⟨fun j hj => S.step j (by omega), fun j hj => S.inv j (by omega),
        fun j hj => S.hpos j (by omega), fun j hj => S.hq j (by omega)⟩
    obtain ⟨u, v, hv, hN⟩ := S.step k (by omega)
    have h1 := (right_node_inputs n hn N S1 e0 g0 (fun j hj => hup j (by omega))
      (fun j hj => hK j (by omega)) (fun j hj => hA j (by omega)) k le_rfl).1
    have h2 : eps2 n (N (k + 1)) = eps2 n (postStrip n (N k)) := by
      rw [hN, eps2_right]
    rw [h2]
    exact h1

theorem right_branch_of_chain (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (A Ls : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hhead : RightHead n C (A 0))
    (hst : ∀ j, j < m + 1 → step n C (A j) = .branch (w j) (Ls j) (A (j + 1)))
    (hh : ∀ j, 1 ≤ j → j < m + 1 → 11 ≤ (A j).h)
    (e0 : eps2 n (A 1) ≤ 13 / 2) (g0 : -3 < gwOf n (A 1))
    (hK : ∀ j : ℕ, j ≤ m →
      ((A (j + 1)).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((A (j + 1)).F.q : ℝ) * n)) /
        ((A (j + 1)).F.q : ℝ)))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc0 : 0 ≤ c) (hc : c ≤ 1 / 10000)
    (hmEnd : ((A (m + 1)).F.m : ℝ) ≤ c * t) (hDEnd : ((A (m + 1)).F.D : ℝ) ≤ 9 * c * t) :
    ∃ (w' : ℕ) (L R : Node), step n C (A (m + 1)) = .branch w' L R := by
  have hn : 0 < n := by omega
  obtain ⟨hI0, hp0, hq0, hw0⟩ := rightHead_spine_start n C (A 0) hhead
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
  have hcurv := dl_right_spine_curvature_of_endpoint n A Sf t c ht ht3 hc0 hc hmEnd hDEnd
  have hkP : ((A m).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((A m).F.D : ℝ)) :=
    (hcurv m (by omega)).2.2
  have hsP := hst m (by omega)
  have hpP : 0 < (A m).F.p := hpall m (by omega)
  have hqP : 0 < (A m).F.q := Sf.hq m (by omega)
  have hIP : OffInv n (A m) := Sf.inv m (by omega)
  have hqp0 : (A 1).F.q < (A 1).F.p := by
    rw [hF0, Farey.rightChild_p, Farey.rightChild_q]
    exact (A 0).F.q_lt_D
  have hqpEnd : (A (m + 1)).F.q < (A (m + 1)).F.p := by
    have hF := (step_branch_F n C (A m) (Ls m) (A (m + 1)) (w m) hsP).2
    rw [hF, Farey.rightChild_p, Farey.rightChild_q]
    exact (A m).F.q_lt_D
  -- stage A: `g_w ≤ 0` on `A 1, …, A m`, hence `hup` at `j < m`
  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gwOf n (A j) ≤ 0 :=
    rightHead_gw n C hn6 (A 0) hhead A Ls w m rfl (fun j hj => hst j (by omega))
      (fun j h1 hj => hh j h1 (by omega))
  have hup_A : ∀ j, j < m → FireRow n (A (j + 1)) → UpperOKRow n (A (j + 1)) := by
    intro j hj _
    exact upperOKRow_of_gw_le n _ (Sf.hq (j + 1) (by omega)) (hg_A (j + 1) (by omega) (by omega))
      (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).2
  have hE2 : eps2 n (A (m + 1)) ≤ eps2 n (A 1) + 1 :=
    right_eps2_endpoint_le n hn (fun j => A (j + 1)) S e0 g0 hup_A hK hA
  -- `Λ > 40` at `M = A (m+1)`
  have hp : 0 < (A (m + 1)).F.p := hpall (m + 1) le_rfl
  have hq : 0 < (A (m + 1)).F.q := Sf.hq (m + 1) le_rfl
  have hp1' : 1 ≤ (A (m + 1)).F.p := hp
  have hq1' : 1 ≤ (A (m + 1)).F.q := hq
  have hD0 : 0 < (A (m + 1)).F.D := lt_of_lt_of_le hp (A (m + 1)).F.p_lt_D.le
  have hmeq : (A (m + 1)).F.m = (A (m + 1)).F.q := by
    unfold Farey.m
    exact Nat.min_eq_right hqpEnd.le
  have hmq : ((A (m + 1)).F.q : ℝ) ≤ c * t := by
    rw [hmeq] at hmEnd
    exact hmEnd
  have hΛ : 40 < LamOf n (((A (m + 1)).F.q : ℕ) : ℝ) (((A (m + 1)).F.p : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) :=
    lam_gt_forty_small n _ _ _ t c (by exact_mod_cast hq1') (by exact_mod_cast hp1')
      (by exact_mod_cast hD0) ht ht3 hc hmq hDEnd
  -- coarse survival of `M`: `11 ≤ M.h`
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
  -- stage B: `g_w ≤ 0` up to and including `M`
  have hg_B : ∀ j, 1 ≤ j → j ≤ m + 1 → gwOf n (A j) ≤ 0 := by
    refine rightHead_gw n C hn6 (A 0) hhead A Ls w (m + 1) rfl (fun j hj => hst j hj) ?_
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
  -- parent-level facts
  have hg := step_branch_g_right n C hn (A m) (Ls m) (A (m + 1)) (w m) hsP hIP hpP
  have hg' : -2 < gOf n (postStrip n (A (m + 1))) := by
    rw [gOf_postStrip n _ (by omega)]
    exact hg
  have h5 := step_branch_R_eps1_le_five n C hn (A m) (Ls m) (A (m + 1)) (w m) hsP hIP hpP hkP
  have h6 := (postStrip_eps1 n (A (m + 1))).2
  have he1 : eps1 n (postStrip n (A (m + 1))) ≤ 15 / 2 := by linarith
  obtain ⟨hwC, hhC⟩ := right_node_dims n C hn (by omega) (fun j => A (j + 1)) S (A m) (Ls m)
    (w m) hsP hIP hpP hqP e0 g0 hup hK hA t c ht ht3 hc hqpEnd hmEnd hDEnd he1
  exact right_child_branch n C hn (fun j => A (j + 1)) S e0 g0 hup hK hA t c ht ht3 hc hqp0
    hqpEnd hmEnd hDEnd he1 hwC hhC hg'

end Sladkey
end DirichletDivisor
