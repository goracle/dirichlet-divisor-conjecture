import DirichletDivisor.Sladkey.SurvLeftEntry
import DirichletDivisor.Sladkey.SurvCrossDims
import DirichletDivisor.Sladkey.SurvEndpoint
import DirichletDivisor.Sladkey.SurvSpineHKA
import DirichletDivisor.Sladkey.SurvLateCross

set_option linter.style.whitespace false

/-!
# Sladkey: the endpoint of a left chain at the crossing is a fallback

Analogue of `left_branch_of_lctxG` / `left_branch_of_chain` for the crossing endpoint
`M = A (m+1)`.  The head `A 0` is a root or a right child (`LeftHeadG`); the entry facts
(`e0`, `g0`, `hK`, `hA`) are derived from the curvature `25 D(A j)³ < 4n`, `j ≤ m` (it holds up to
the parent `A m`), never from smallness of `D` at the endpoint.  The endpoint data are

* `4n ≤ 25 D³`, `390625 D³ < 87808 n`, `1000 p ≤ D`, `400 ≤ D`, `p ≤ t/10000`.

Conclusion: `M` is a fallback leaf of work `1 + min w h` (post-strip), `Λ − 21/2 < w, h`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem left_fallback_of_chain (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (A Rr : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hhead : LeftHeadG n C (A 0))
    (hst : ∀ j, j < m + 1 → step n C (A j) = .branch (w j) (A (j + 1)) (Rr j))
    (hh : ∀ j, 1 ≤ j → j < m + 1 → 11 ≤ (A j).w)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hcurv : ∀ j, j ≤ m → 25 * (A j).F.D ^ 3 < 4 * n)
    (hbig : 4 * n ≤ 25 * (A (m + 1)).F.D ^ 3)
    (hcross : 390625 * (A (m + 1)).F.D ^ 3 < 87808 * n)
    (h1000 : 1000 * (A (m + 1)).F.p ≤ (A (m + 1)).F.D) (h400 : 400 ≤ (A (m + 1)).F.D)
    (hmp : ((A (m + 1)).F.p : ℝ) ≤ t / 10000) :
    ∃ r : FallbackReason,
      step n C (A (m + 1)) = .leaf (.fallback r)
        (1 + min (postStrip n (A (m + 1))).w (postStrip n (A (m + 1))).h) ∧
      LamOf n (((A (m + 1)).F.p : ℕ) : ℝ) (((A (m + 1)).F.q : ℕ) : ℝ) (((A (m + 1)).F.D : ℕ) : ℝ)
          - 21 / 2 < ((postStrip n (A (m + 1))).w : ℝ) ∧
      LamOf n (((A (m + 1)).F.p : ℕ) : ℝ) (((A (m + 1)).F.q : ℕ) : ℝ) (((A (m + 1)).F.D : ℕ) : ℝ)
          - 21 / 2 < ((postStrip n (A (m + 1))).h : ℝ) := by
  have hn : 0 < n := by omega
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hhead' := leftHeadG_to n C _ hhead
  obtain ⟨hI0, hp0, hh0⟩ := leftHead_spine_start n C (A 0) hhead'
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
  have hpconst : (A (m + 1)).F.p = (A 1).F.p := (left_K_ge n (fun j => A (j + 1)) S m le_rfl).1
  -- cube bound on the long side `q` along the whole chain
  have hq3A : ∀ j, j ≤ m + 1 → ((A j).F.q : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ) := by
    intro j hj
    cases j with
    | zero => exact cube_le_of_le_D n _ _ (A 0).F.q_lt_D.le (hcurv 0 (by omega))
    | succ j' =>
      have hF := (step_branch_F n C (A j') (A (j' + 1)) (Rr j') (w j') (hst j' (by omega))).1
      rw [hF, Farey.leftChild_q]
      exact cube_le_of_le_D n _ _ le_rfl (hcurv j' (by omega))
  -- entry facts
  obtain ⟨e0, g0, hK, hA⟩ : eps1 n (A 1) ≤ 13 / 2 ∧ -3 < gOf n (A 1) ∧
      (∀ j : ℕ, j ≤ m →
        ((A (j + 1)).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n))) ∧
      (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
        92 / 100 * (Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) /
          ((A (j + 1)).F.p : ℝ))) := by
    rcases hhead with hR | ⟨P, L0, w0, hP, hPI, hpP, hqP, hDP⟩
    · obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t', hs1, ht6, ht3', hst', hX2, hX2pos, hY2, hY5,
        hC1, hC2, hW, hH, hw0, hh0', hsn, hN⟩ := hR
      have htt : t' = t :=
        (pow_left_inj₀ (by linarith) ht.le (by norm_num)).1 (ht3'.symm.trans ht3)
      have hst'' : (s : ℝ) + 1 ≤ t / 10000 := by rw [← htt]; exact hst'
      have hA0 : A 0 = mkRoot s wr h c1 c2 := hN
      have hF0r : (A 0).F = rootS s := by rw [hA0]; rfl
      have hroot := left_root_hKA_cross n s hs1 A Sf hF0r t ht ht3 hst'' hq3A
      have he0 : eps1 n (A 0) ≤ 5 := by
        rw [hA0]
        have := root_eps1_le n s wr h c1 c2 Y5 t' hs1 (by linarith) ht3' hst' hY5 hC1
        linarith
      have hg0 : -2 < gOf n (A 0) := by
        rw [hA0]
        exact root_g_gt n s wr h c1 c2 Y5 X2 Y2 hs1 hY5 hH hC2
      obtain ⟨he, hg⟩ := left_spine_entry_of n C (A 0) (A 1) (Rr 0) (w 0) hs0 hI0 hp0 he0 hg0 hh0
      refine ⟨he, hg, fun j hj => hroot.1 (j + 1) (by omega), fun j hj => ?_⟩
      have := hroot.2 (j + 1) (by omega)
      push_cast at this
      linarith
    · have hFA0 := (step_branch_F n C P L0 (A 0) w0 hP).2
      have hDPle : P.F.D ≤ (A 0).F.D := by
        rw [hFA0]
        exact (dl_farey_right_D_lt P.F).le
      have hDP' : 25 * P.F.D ^ 3 < 4 * n :=
        lt_of_le_of_lt (Nat.mul_le_mul_left 25 (Nat.pow_le_pow_left hDPle 3)) (hcurv 0 (by omega))
      have hkP := hk_of_curv n P.F.D (by omega) hn hDP'
      obtain ⟨he, hg⟩ := left_spine_entry n C hn P L0 (A 0) (A 1) (Rr 0) w0 (w 0) hP hPI hpP hkP
        hs0 hh0
      have hmoNat := dl_left_two_child_product P.F hDP hqP
      have hmo0 : 50 ≤ ((A 1).F.p : ℝ) * ((A 1).F.q : ℝ) := by
        rw [hF0, hFA0]
        exact_mod_cast hmoNat
      have hpt0 : ((A 1).F.p : ℝ) ≤ t / 10000 := by rw [← hpconst]; exact hmp
      have hq0 : (((fun j => A (j + 1)) 0).F.q : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ) :=
        hq3A 1 (by omega)
      have hKA := left_hKA_entry_cross n hn (fun j => A (j + 1)) S t ht ht3 hpt0 hmo0 hq0
        (fun j hj => hcurv (j + 1) (by omega))
      exact ⟨he, hg, hKA.1, hKA.2⟩
  have hDm := hcurv m le_rfl
  have hpP : 0 < (A m).F.p := Sf.hp m (by omega)
  have hkP : ((A m).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((A m).F.D : ℝ)) :=
    hk_of_curv n _ (lt_of_lt_of_le hpP (A m).F.p_lt_D.le) hn hDm
  have hsP := hst m (by omega)
  have hpq : (A (m + 1)).F.p < (A (m + 1)).F.q := by
    have hF := (step_branch_F n C (A m) (A (m + 1)) (Rr m) (w m) hsP).1
    rw [hF, Farey.leftChild_p, Farey.leftChild_q]
    exact (A m).F.p_lt_D
  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gOf n (A j) ≤ 0 :=
    leftHead_g n C hn6 (A 0) hhead' A Rr w m rfl (fun j hj => hst j (by omega))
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
  have hp : 0 < (A (m + 1)).F.p := Sf.hp (m + 1) le_rfl
  have hq : 0 < (A (m + 1)).F.q := lt_trans hp hpq
  have hD0 : 0 < (A (m + 1)).F.D := lt_of_lt_of_le hp (A (m + 1)).F.p_lt_D.le
  -- `Λ ≥ 40` at the endpoint
  have hmp' : ((A (m + 1)).F.p : ℝ) ≤ 1 / 10000 * t := by linarith
  have hmo : 50 ≤ ((A (m + 1)).F.p : ℝ) * ((A (m + 1)).F.q : ℝ) := by
    have := pq_ge_fifty _ _ _ _ (A (m + 1)).F.D_eq (A (m + 1)).F.K_sq hp h1000
    exact_mod_cast this
  have hDt : ((A (m + 1)).F.D : ℝ) ≤ 62 / 100 * t := D_le_of_cross n _ t ht ht3 hcross
  have hΛ : 40 ≤ LamOf n (((A (m + 1)).F.p : ℕ) : ℝ) (((A (m + 1)).F.q : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) :=
    lam_ge_forty_cross n _ _ _ t (by exact_mod_cast hp) (by exact_mod_cast hq)
      (by exact_mod_cast hD0) ht ht3 hmo hDt hmp'
  -- coarse survival of the endpoint: `11 ≤ M.w`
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
  have hg_B : ∀ j, 1 ≤ j → j ≤ m + 1 → gOf n (A j) ≤ 0 := by
    refine leftHead_g n C hn6 (A 0) hhead' A Rr w (m + 1) rfl (fun j hj => hst j hj) ?_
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
  have h5 := step_branch_L_eps2_le_five n C hn (A m) (A (m + 1)) (Rr m) (w m) hsP
    (Sf.inv m (by omega)) hpP hkP
  have h6 := eps2_post_le_succ n (A (m + 1))
  have he2 : eps2 n (postStrip n (A (m + 1))) ≤ 15 / 2 := by linarith
  obtain ⟨⟨hwC, hhC⟩, hwΛ, hhΛ⟩ := left_node_dims_of_lam n C hn (by omega) (fun j => A (j + 1)) S
    (A m) (Rr m) (w m) hsP hpP e0 g0 hup hK hA hpq hΛ he2
  have hbigR : (n : ℝ) ≤ 25 / 4 * ((A (m + 1)).F.D : ℝ) ^ 3 := by
    have h3 : (4 : ℝ) * (n : ℝ) ≤ 25 * ((A (m + 1)).F.D : ℝ) ^ 3 := by exact_mod_cast hbig
    linarith
  obtain ⟨r, hr⟩ := left_child_fallback n C (A m) (A (m + 1)) (Rr m) (w m) hsP hpP hn
    h1000 h400 hbigR hwC hhC
  exact ⟨r, hr, hwΛ, hhΛ⟩

end Sladkey
end DirichletDivisor
