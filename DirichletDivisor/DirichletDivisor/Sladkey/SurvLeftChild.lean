import DirichletDivisor.Sladkey.SurvSpineNode
import DirichletDivisor.Sladkey.SurvInputs

set_option linter.style.whitespace false

/-!
# Sladkey: the endpoint of a left spine in `A` is a branch

`left_child_branch` assembles every input of `branch_of_inputs_left` at the endpoint `N m` of a
left spine `N 0, …, N m` whose endpoint is small (`m ≤ c t`, `D ≤ 9 c t`):

* `ε₁(postStrip N_m) ≤ 15/2`, `−3 − m < g(postStrip N_m)` : `left_node_inputs` (entry `ε₁(N₀) ≤ 13/2`);
* `Λ > 40`                                              : `lam_gt_forty_small`;
* the `m_h` witness                                     : `left_jwit`, with `2 p m ≤ K`
  (`left_two_p_j_le`);
* the parent-level facts `g_w > −1`, `ε₂ ≤ 15/2` and non-terminality are hypotheses (they come from
  the step above `N m`).
-/

namespace DirichletDivisor
namespace Sladkey

theorem left_child_branch (n C : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (e0 : eps1 n (N 0) ≤ 13 / 2) (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j ≤ m → FireCol n (N j) → UpperOK n (strip1 n (N j)))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) / ((N j).F.p : ℝ)))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000)
    (hpq : (N m).F.p < (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t) (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (he2 : eps2 n (postStrip n (N m)) ≤ 15 / 2)
    (hwC : C < (postStrip n (N m)).w) (hhC : C < (postStrip n (N m)).h)
    (hgw : -1 < gwOf n (postStrip n (N m))) :
    ∃ (w : ℕ) (L R : Node), step n C (N m) = .branch w L R := by
  have hF : (postStrip n (N m)).F = (N m).F := postStrip_F n _
  have hp : 0 < (N m).F.p := S.hp m le_rfl
  have hq : 0 < (N m).F.q := lt_trans hp hpq
  have hp' : 0 < (postStrip n (N m)).F.p := by rw [hF]; exact hp
  have hq' : 0 < (postStrip n (N m)).F.q := by rw [hF]; exact hq
  have hpq' : (postStrip n (N m)).F.p < (postStrip n (N m)).F.q := by rw [hF]; exact hpq
  have hI : OffInv n (postStrip n (N m)) := postStrip_inv n _ (S.inv m le_rfl)
  obtain ⟨hε, hg⟩ := left_node_inputs n hn N S e0 g0 hup hK hA m le_rfl
  have he1 : eps1 n (postStrip n (N m)) ≤ 15 / 2 := by linarith
  -- `Λ > 40`
  have hp1 : 1 ≤ (N m).F.p := hp
  have hq1 : 1 ≤ (N m).F.q := hq
  have hD0 : 0 < (N m).F.D := lt_of_lt_of_le hp (N m).F.p_lt_D.le
  have hmeq : (N m).F.m = (N m).F.p := by
    unfold Farey.m
    exact Nat.min_eq_left hpq.le
  have hmp : ((N m).F.p : ℝ) ≤ c * t := by
    rw [hmeq] at hmEnd
    exact hmEnd
  have hΛ : 40 < LamOf n (((N m).F.p : ℕ) : ℝ) (((N m).F.q : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ) :=
    lam_gt_forty_small n _ _ _ t c (by exact_mod_cast hp1) (by exact_mod_cast hq1)
      (by exact_mod_cast hD0) ht ht3 hc hmp hDEnd
  have hΛ' : 40 < LamOf n (((postStrip n (N m)).F.p : ℕ) : ℝ)
      (((postStrip n (N m)).F.q : ℕ) : ℝ) (((postStrip n (N m)).F.D : ℕ) : ℝ) := by
    rw [hF]; exact hΛ
  obtain ⟨mh, h1, h2, h3⟩ := left_jwit n hn (postStrip n (N m)).F hp' hpq'.le hΛ' m
    (by rw [hF]; exact left_two_p_j_le n N S m le_rfl)
  exact branch_of_inputs_left n C (N m) t c hI hp' hq' hpq' ht ht3 hc hDEnd he1 he2 hwC hhC hgw
    (m : ℝ) mh h1 h2 h3 hg

end Sladkey
end DirichletDivisor
