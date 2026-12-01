import DirichletDivisor.Sladkey.SurvRightWire
import DirichletDivisor.Sladkey.SurvCrossDims
import DirichletDivisor.Sladkey.SurvEndpoint
import DirichletDivisor.Sladkey.SurvSpineHKA

set_option linter.style.whitespace false

/-!
# Sladkey: the endpoint of a right chain at the crossing is a fallback

Mirror of `SurvLeftCross` (`right_branch_of_chain` with the smallness of the endpoint replaced by
the crossing data of `right_spine_cross`).
-/

namespace DirichletDivisor
namespace Sladkey

theorem right_fallback_of_chain (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (A Ls : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hhead : RightHead n C (A 0))
    (hst : ∀ j, j < m + 1 → step n C (A j) = .branch (w j) (Ls j) (A (j + 1)))
    (hh : ∀ j, 1 ≤ j → j < m + 1 → 11 ≤ (A j).h)
    (e0 : eps2 n (A 1) ≤ 13 / 2) (g0 : -3 < gwOf n (A 1))
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hqt0 : ((A 1).F.q : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((A 1).F.q : ℝ) * ((A 1).F.p : ℝ))
    (hcurv : ∀ j, j ≤ m → 25 * (A j).F.D ^ 3 < 4 * n)
    (hbig : 4 * n ≤ 25 * (A (m + 1)).F.D ^ 3)
    (hcross : 390625 * (A (m + 1)).F.D ^ 3 < 87808 * n)
    (h1000 : 1000 * (A (m + 1)).F.q ≤ (A (m + 1)).F.D) (h400 : 400 ≤ (A (m + 1)).F.D) :
    ∃ r : FallbackReason,
      step n C (A (m + 1)) = .leaf (.fallback r)
        (1 + min (postStrip n (A (m + 1))).w (postStrip n (A (m + 1))).h) ∧
      LamOf n (((A (m + 1)).F.q : ℕ) : ℝ) (((A (m + 1)).F.p : ℕ) : ℝ) (((A (m + 1)).F.D : ℕ) : ℝ)
          - 21 / 2 < ((postStrip n (A (m + 1))).w : ℝ) ∧
      LamOf n (((A (m + 1)).F.q : ℕ) : ℝ) (((A (m + 1)).F.p : ℕ) : ℝ) (((A (m + 1)).F.D : ℕ) : ℝ)
          - 21 / 2 < ((postStrip n (A (m + 1))).h : ℝ) := by
  have hn : 0 < n := by omega
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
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
  -- `hK`, `hA` from the curvature at the parents
  have hp0c : (((fun j => A (j + 1)) 0).F.p : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ) := by
    show ((A 1).F.p : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ)
    rw [hF0, Farey.rightChild_p]
    exact cube_le_of_le_D n _ _ le_rfl (hcurv 0 (by omega))
  obtain ⟨hK, hA⟩ := right_hKA_entry_cross n hn (fun j => A (j + 1)) S t ht ht3 hqt0 hmo0 hp0c
    (fun j hj => hcurv (j + 1) (by omega))
  have hDm := hcurv m le_rfl
  have hqP : 0 < (A m).F.q := Sf.hq m (by omega)
  have hkP : ((A m).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((A m).F.D : ℝ)) := by
    have hDpos : (0 : ℝ) < ((A m).F.D : ℝ) := by
      have := (A m).F.q_lt_D
      exact_mod_cast (by omega : 0 < (A m).F.D)
    refine hk_of_cube _ _ _ hDpos hnR (by norm_num) ?_
    have h3 : (25 : ℝ) * ((A m).F.D : ℝ) ^ 3 < 4 * (n : ℝ) := by exact_mod_cast hDm
    have e : ((2 : ℝ) / 5) ^ 2 = 4 / 25 := by norm_num
    rw [e]
    linarith
  have hsP := hst m (by omega)
  have hpP : 0 < (A m).F.p := hpall m (by omega)
  have hIP : OffInv n (A m) := Sf.inv m (by omega)
  have hqpEnd : (A (m + 1)).F.q < (A (m + 1)).F.p := by
    have hF := (step_branch_F n C (A m) (Ls m) (A (m + 1)) (w m) hsP).2
    rw [hF, Farey.rightChild_p, Farey.rightChild_q]
    exact (A m).F.q_lt_D
  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gwOf n (A j) ≤ 0 :=
    rightHead_gw n C hn6 (A 0) hhead A Ls w m rfl (fun j hj => hst j (by omega))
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
  have hqconst : (A (m + 1)).F.q = (A 1).F.q := (right_K_ge n (fun j => A (j + 1)) S m le_rfl).1
  have hpmono : (A 1).F.p ≤ (A (m + 1)).F.p := right_p_ge n (fun j => A (j + 1)) S m le_rfl
  have hmq : ((A (m + 1)).F.q : ℝ) ≤ 1 / 10000 * t := by
    rw [hqconst]; linarith
  have hmo : 50 ≤ ((A (m + 1)).F.q : ℝ) * ((A (m + 1)).F.p : ℝ) := by
    rw [hqconst]
    have hp' : ((A 1).F.p : ℝ) ≤ ((A (m + 1)).F.p : ℝ) := by exact_mod_cast hpmono
    have hq0' : (0 : ℝ) ≤ ((A 1).F.q : ℝ) := Nat.cast_nonneg _
    nlinarith [mul_le_mul_of_nonneg_left hp' hq0']
  have hDt : ((A (m + 1)).F.D : ℝ) ≤ 62 / 100 * t := D_le_of_cross n _ t ht ht3 hcross
  have hΛ : 40 ≤ LamOf n (((A (m + 1)).F.q : ℕ) : ℝ) (((A (m + 1)).F.p : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) :=
    lam_ge_forty_cross n _ _ _ t (by exact_mod_cast hq) (by exact_mod_cast hp)
      (by exact_mod_cast hD0) ht ht3 hmo hDt hmq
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
