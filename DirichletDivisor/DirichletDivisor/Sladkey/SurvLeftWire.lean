import DirichletDivisor.Sladkey.SurvLeftChild
import DirichletDivisor.Sladkey.SurvPath
import DirichletDivisor.Sladkey.Prop6Eps
import DirichletDivisor.Sladkey.Prop6Final
import DirichletDivisor.Sladkey.Prop6Left
import DirichletDivisor.Sladkey.DLSpine
import DirichletDivisor.Sladkey.TreeSpan3Root

set_option linter.style.whitespace false

/-!
# Sladkey: a left-chain node in `A` is a branch (wiring of `LCtx` to `left_child_branch`)

`left_branch_of_chain` takes the chain `A 0, …, A (m+1)` (head `A 0`, a root or a right child) and
the spine `N j = A (j+1)` (it starts at the head's left child, so `hup` is only ever needed at
nodes with `j ≥ 1` of the chain).  The entry facts (`e0`, `g0`, `hK`, `hA`) are hypotheses, supplied
separately for root heads and right-child heads.

Circularity at the endpoint `M = A (m+1)`: `g(M) ≤ 0` (needed for `hup (m)`) needs `11 ≤ M.w`.
This is obtained first from a coarse `ε₁(postStrip M) ≤ 17/2` (`left_eps1_endpoint_le`, which only
uses `hup` at `j < m`), then `leftHead_g` is run up to and including `M`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem left_eps1_endpoint_le (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (e0 : eps1 n (N 0) ≤ 13 / 2) (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j < m → FireCol n (N j) → UpperOK n (strip1 n (N j)))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) / ((N j).F.p : ℝ))) :
    eps1 n (N m) ≤ eps1 n (N 0) + 1 := by
  rcases m with _ | k
  · linarith
  · have S1 : IsLeftSpine n N k :=
      ⟨fun j hj => S.step j (by omega), fun j hj => S.inv j (by omega),
        fun j hj => S.hpos j (by omega), fun j hj => S.hp j (by omega)⟩
    obtain ⟨u, v, hv, hN⟩ := S.step k (by omega)
    have h1 := (left_node_inputs n hn N S1 e0 g0 (fun j hj => hup j (by omega))
      (fun j hj => hK j (by omega)) (fun j hj => hA j (by omega)) k le_rfl).1
    have h2 : eps1 n (N (k + 1)) = eps1 n (postStrip n (N k)) := by
      rw [hN, eps1_left]
    rw [h2]
    exact h1

theorem left_branch_of_chain (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (A Rr : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hhead : LeftHead n C (A 0))
    (hst : ∀ j, j < m + 1 → step n C (A j) = .branch (w j) (A (j + 1)) (Rr j))
    (hh : ∀ j, 1 ≤ j → j < m + 1 → 11 ≤ (A j).w)
    (e0 : eps1 n (A 1) ≤ 13 / 2) (g0 : -3 < gOf n (A 1))
    (hK : ∀ j : ℕ, j ≤ m →
      ((A (j + 1)).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) /
        ((A (j + 1)).F.p : ℝ)))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc0 : 0 ≤ c) (hc : c ≤ 1 / 10000)
    (hmEnd : ((A (m + 1)).F.m : ℝ) ≤ c * t) (hDEnd : ((A (m + 1)).F.D : ℝ) ≤ 9 * c * t) :
    ∃ (w' : ℕ) (L R : Node), step n C (A (m + 1)) = .branch w' L R := by
  have hn : 0 < n := by omega
  obtain ⟨hI0, hp0, hh0⟩ := leftHead_spine_start n C (A 0) hhead
  have Sf : IsLeftSpine n A (m + 1) := isLeftSpine_of_chain n C (m + 1) A Rr w hI0 hp0 hh0 hst
  have hs0 := hst 0 (by omega)
  have hF0 := (step_branch_F n C (A 0) (A 1) (Rr 0) (w 0) hs0).1
  have hI1 : OffInv n (A 1) := (step_branch_inv n C (A 0) (A 1) (Rr 0) (w 0) hs0 hI0 hp0).1
  have hp1 : 0 < (A 1).F.p := by rw [hF0, Farey.leftChild_p]; exact hp0
  have hh1 : 1 ≤ (A 1).h := by
    have := step_branch_pos n C (A 0) (A 1) (Rr 0) (w 0) hs0
    omega
  have S : IsLeftSpine n (fun j => A (j + 1)) m :=
    isLeftSpine_of_chain n C m (fun j => A (j + 1)) (fun j => Rr (j + 1)) (fun j => w (j + 1))
      hI1 hp1 hh1 (fun j hj => hst (j + 1) (by omega))
  have hcurv := dl_left_spine_curvature_of_endpoint n A Sf t c ht ht3 hc0 hc hmEnd hDEnd
  have hkP : ((A m).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((A m).F.D : ℝ)) :=
    (hcurv m (by omega)).2.2
  have hsP := hst m (by omega)
  have hpP : 0 < (A m).F.p := Sf.hp m (by omega)
  have hpq : (A (m + 1)).F.p < (A (m + 1)).F.q := by
    have hF := (step_branch_F n C (A m) (A (m + 1)) (Rr m) (w m) hsP).1
    rw [hF, Farey.leftChild_p, Farey.leftChild_q]
    exact (A m).F.p_lt_D
  -- stage A: `g ≤ 0` on `A 1, …, A m`, hence `hup` at `j < m`
  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gOf n (A j) ≤ 0 :=
    leftHead_g n C hn6 (A 0) hhead A Rr w m rfl (fun j hj => hst j (by omega))
      (fun j h1 hj => hh j h1 (by omega))
  have hup_A : ∀ j, j < m → FireCol n (A (j + 1)) → UpperOK n (strip1 n (A (j + 1))) := by
    intro j hj _
    refine upperOK_of_g_le n _ (by rw [strip1_F]; exact Sf.hp (j + 1) (by omega)) ?_ ?_
    · rw [gOf_strip1 n _ (Sf.hpos (j + 1) (by omega))]
      exact hg_A (j + 1) (by omega) (by omega)
    · rw [eps1_strip1]
      exact (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).1
  have hE1 : eps1 n (A (m + 1)) ≤ eps1 n (A 1) + 1 :=
    left_eps1_endpoint_le n hn (fun j => A (j + 1)) S e0 g0 hup_A hK hA
  -- `Λ > 40` at `M = A (m+1)`
  have hp : 0 < (A (m + 1)).F.p := Sf.hp (m + 1) le_rfl
  have hq : 0 < (A (m + 1)).F.q := lt_trans hp hpq
  have hD0 : 0 < (A (m + 1)).F.D := lt_of_lt_of_le hp (A (m + 1)).F.p_lt_D.le
  have hmeq : (A (m + 1)).F.m = (A (m + 1)).F.p := by
    unfold Farey.m
    exact Nat.min_eq_left hpq.le
  have hmp : ((A (m + 1)).F.p : ℝ) ≤ c * t := by
    rw [hmeq] at hmEnd
    exact hmEnd
  have hΛ : 40 < LamOf n (((A (m + 1)).F.p : ℕ) : ℝ) (((A (m + 1)).F.q : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) :=
    lam_gt_forty_small n _ _ _ t c (by exact_mod_cast hp) (by exact_mod_cast hq)
      (by exact_mod_cast hD0) ht ht3 hc hmp hDEnd
  -- coarse survival of `M`: `11 ≤ M.w`
  have hB : eps1 n (postStrip n (A (m + 1))) ≤ 17 / 2 := by
    have := (postStrip_eps1 n (A (m + 1))).2
    linarith
  have hwM := left_width_succ n C hn (A m) (A (m + 1)) (Rr m) (w m) hsP hpP (17 / 2)
    (by linarith) hB
  have hw11M : 11 ≤ (A (m + 1)).w := by
    have h1 := postStrip_w_le n (A (m + 1))
    have h2 : (31 : ℝ) < ((postStrip n (A (m + 1))).w : ℝ) := by linarith
    have h3 : 31 < (postStrip n (A (m + 1))).w := by exact_mod_cast h2
    omega
  -- stage B: `g ≤ 0` up to and including `M`
  have hg_B : ∀ j, 1 ≤ j → j ≤ m + 1 → gOf n (A j) ≤ 0 := by
    refine leftHead_g n C hn6 (A 0) hhead A Rr w (m + 1) rfl (fun j hj => hst j hj) ?_
    intro j h1 h2
    by_cases hj : j < m + 1
    · exact hh j h1 hj
    · have hj' : j = m + 1 := by omega
      rw [hj']
      exact hw11M
  have hup : ∀ j, j ≤ m → FireCol n (A (j + 1)) → UpperOK n (strip1 n (A (j + 1))) := by
    intro j hj _
    refine upperOK_of_g_le n _ (by rw [strip1_F]; exact Sf.hp (j + 1) (by omega)) ?_ ?_
    · rw [gOf_strip1 n _ (Sf.hpos (j + 1) (by omega))]
      exact hg_B (j + 1) (by omega) (by omega)
    · rw [eps1_strip1]
      exact (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).1
  -- parent-level facts
  have hgw := (step_branch_gw_left n C (A m) (A (m + 1)) (Rr m) (w m) hsP hpP).1
  have hgw' : -1 < gwOf n (postStrip n (A (m + 1))) := by
    rw [gwOf_postStrip n _ (by omega)]
    exact hgw
  have h5 := step_branch_L_eps2_le_five n C hn (A m) (A (m + 1)) (Rr m) (w m) hsP
    (Sf.inv m (by omega)) hpP hkP
  have h6 := eps2_post_le_succ n (A (m + 1))
  have he2 : eps2 n (postStrip n (A (m + 1))) ≤ 15 / 2 := by linarith
  obtain ⟨hwC, hhC⟩ := left_node_dims n C hn (by omega) (fun j => A (j + 1)) S (A m) (Rr m)
    (w m) hsP hpP e0 g0 hup hK hA t c ht ht3 hc hpq hmEnd hDEnd he2
  exact left_child_branch n C hn (fun j => A (j + 1)) S e0 g0 hup hK hA t c ht ht3 hc hpq
    hmEnd hDEnd he2 hwC hhC hgw'

end Sladkey
end DirichletDivisor
