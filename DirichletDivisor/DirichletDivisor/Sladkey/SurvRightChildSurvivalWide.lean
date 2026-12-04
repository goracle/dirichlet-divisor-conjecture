import DirichletDivisor.Sladkey.SurvSpineNodeWide
import DirichletDivisor.Sladkey.SurvInputs

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- Wide-window right-child endpoint branch, using the 23/100 and 4/5
spine estimates throughout. -/
theorem right_child_branch_survival_wide
    (n C : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (e0 : eps2 n (N 0) ≤ 13 / 2) (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j ≤ m → FireRow n (N j) → UpperOKRow n (N j))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 23 / 100 *
        Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      4 / 5 *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ)))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc : c ≤ 1 / 4000)
    (hqp0 : (N 0).F.q < (N 0).F.p)
    (hqp : (N m).F.q < (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n (postStrip n (N m)) ≤ 15 / 2)
    (hwC : C < (postStrip n (N m)).w)
    (hhC : C < (postStrip n (N m)).h)
    (hg : -2 < gOf n (postStrip n (N m))) :
    ∃ (w : ℕ) (L R : Node), step n C (N m) = .branch w L R := by
  have hF : (postStrip n (N m)).F = (N m).F := postStrip_F n _
  have hq : 0 < (N m).F.q := S.hq m le_rfl
  have hp : 0 < (N m).F.p := lt_trans hq hqp
  have hq' : 0 < (postStrip n (N m)).F.q := by rw [hF]; exact hq
  have hp' : 0 < (postStrip n (N m)).F.p := by rw [hF]; exact hp
  have hqp' : (postStrip n (N m)).F.q < (postStrip n (N m)).F.p := by rw [hF]; exact hqp
  have hI : OffInv n (postStrip n (N m)) := postStrip_inv n _ (S.inv m le_rfl)
  have hK' : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
    intro j hj
    have hY : 0 ≤ Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by positivity
    nlinarith [hK j hj, hY]
  obtain ⟨hε, hgw⟩ :=
    right_node_inputs_survival_wide n hn N S e0 g0 hup hK' hA m le_rfl
  have he2 : eps2 n (postStrip n (N m)) ≤ 15 / 2 := by linarith
  have hp1 : 1 ≤ (N m).F.p := hp
  have hq1 : 1 ≤ (N m).F.q := hq
  have hD0 : 0 < (N m).F.D := lt_of_lt_of_le hp (N m).F.p_lt_D.le
  have hmeq : (N m).F.m = (N m).F.q := by
    unfold Farey.m
    exact Nat.min_eq_right hqp.le
  have hmq : ((N m).F.q : ℝ) ≤ c * t := by
    rw [hmeq] at hmEnd
    exact hmEnd
  have hΛ : 40 < LamOf n (((N m).F.q : ℕ) : ℝ)
      (((N m).F.p : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ) :=
    lam_gt_forty_small_survival_wide n _ _ _ t c
      (by exact_mod_cast hq1) (by exact_mod_cast hp1)
      (by exact_mod_cast hD0) ht ht3 hc hmq hDEnd
  have hΛ' : 40 < LamOf n (((postStrip n (N m)).F.q : ℕ) : ℝ)
      (((postStrip n (N m)).F.p : ℕ) : ℝ)
      (((postStrip n (N m)).F.D : ℕ) : ℝ) := by
    rw [hF]
    exact hΛ
  obtain ⟨hq_eq, hK_eq⟩ := right_K_ge n N S m le_rfl
  have hK0 : 2 * (N 0).F.q + 1 ≤ (N 0).F.K :=
    nat_K_ge (N 0).F.K (N 0).F.q (N 0).F.p
      (by rw [(N 0).F.K_sq]; ring) hqp0
  have hjK : 2 * (N m).F.q * (m + 1) ≤ (N m).F.K := by
    rw [hq_eq, hK_eq]
    nlinarith [hK0]
  obtain ⟨mw, h1, h2, h3⟩ :=
    right_jwit n hn (postStrip n (N m)).F hq' hqp'.le hΛ' (m + 1)
      (by rw [hF]; exact hjK)
  have hgw' : -2 - (((m + 1 : ℕ)) : ℝ) < gwOf n (postStrip n (N m)) := by
    push_cast
    linarith
  exact branch_of_inputs_right_wide n C (N m) t c hI hp' hq' hqp' ht ht3
    hc hDEnd he1 he2 hwC hhC hg (((m + 1 : ℕ)) : ℝ) mw h1 h2 h3 hgw'

end Sladkey
end DirichletDivisor
