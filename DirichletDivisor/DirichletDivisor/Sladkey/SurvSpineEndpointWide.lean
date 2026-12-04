import DirichletDivisor.Sladkey.SurvChainWrapWide
import DirichletDivisor.Sladkey.SurvSpineHeadEntryWide
import DirichletDivisor.Sladkey.SurvSpineHeadCrossWide
import DirichletDivisor.Sladkey.SurvHexLam

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
Classify the next node after a left-spine branch prefix, using the wide
root/parent HKA entry and the product-50 crossing bound.
-/
theorem left_spine_next_dichotomy_survival_wide
    (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (H : Node) (hhead : LeftHeadWideG n C H)
    (A Rr : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (h0 : A 0 = H)
    (hbr : BrL n C H (m + 1))
    (t : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hps : ((H.F.p : ℝ) ≤ t / 4000)
    (hcurv : ∀ j, j ≤ m → 25 * (A j).F.D ^ 3 < 4 * n)
    (hDend : ((A (m + 1)).F.D : ℝ) ≤ 61 / 100 * t) :
    (∃ (w' : ℕ) (L R : Node),
      step n C (A (m + 1)) = .branch w' L R) ∨
    (∃ r : FallbackReason,
      step n C (A (m + 1)) =
        .leaf (.fallback r) (1 + min (postStrip n (A (m + 1))).w
          (postStrip n (A (m + 1))).h) ∧
      LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
          (((A (m + 1)).F.q : ℕ) : ℝ)
          (((A (m + 1)).F.D : ℕ) : ℝ) - 21 / 2 <
            ((postStrip n (A (m + 1))).w : ℝ) ∧
      LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
          (((A (m + 1)).F.q : ℕ) : ℝ)
          (((A (m + 1)).F.D : ℕ) : ℝ) - 21 / 2 <
            ((postStrip n (A (m + 1))).h : ℝ)) := by
  classical
  have hn : 0 < n := by omega
  have hst : ∀ j, j < m + 1 →
      step n C (A j) = .branch (w j) (A (j + 1)) (Rr j) := by
    intro j hj
    obtain ⟨wj, L, R, hs⟩ := hbr j hj
    exact hs
  have ⟨hI0, hp0, hh0⟩ :=
    leftHeadWideG_spine_start n C H hhead
  have Sf : IsLeftSpine n A (m + 1) :=
    isLeftSpine_of_chain n C (m + 1) A Rr w hI0 hp0 hh0 hst
  have hsM := hst m (by omega)
  have hF0 := (step_branch_F n C (A 0) (A 1) (Rr 0) (w 0) (hst 0 (by omega))).1
  have hI1 : OffInv n (A 1) :=
    (step_branch_inv n C (A 0) (A 1) (Rr 0) (w 0)
      (hst 0 (by omega)) hI0 hp0).1
  have hp1 : 0 < (A 1).F.p := by
    rw [hF0, Farey.leftChild_p]
    exact hp0
  have hh1 : 1 ≤ (A 1).h := by
    have hpos := step_branch_pos n C (A 0) (A 1) (Rr 0) (w 0)
      (hst 0 (by omega))
    omega
  have S : IsLeftSpine n (fun j => A (j + 1)) m :=
    isLeftSpine_of_chain n C m (fun j => A (j + 1))
      (fun j => Rr (j + 1)) (fun j => w (j + 1))
      hI1 hp1 hh1 (fun j hj => hst (j + 1) (by omega))

  have hpP : 0 < (A m).F.p := Sf.hp m (by omega)
  have hkP : ((A m).F.D : ℝ) ≤
      (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((A m).F.D : ℝ)) :=
    hk_of_curv n (A m).F.D (by omega) hn (hcurv m le_rfl)

  have hpq : (A (m + 1)).F.p < (A (m + 1)).F.q := by
    have hF := (step_branch_F n C (A m) (A (m + 1))
      (Rr m) (w m) hsM).1
    rw [hF, Farey.leftChild_p, Farey.leftChild_q]
    exact (A m).F.p_lt_D

  have hpEnd : ((A (m + 1)).F.p : ℝ) ≤ t / 4000 := by
    have hpeq : (A (m + 1)).F.p = H.F.p :=
      (left_K_ge n A Sf (m + 1) le_rfl).1.trans
        (by simpa [h0] using (left_K_ge n A Sf (0) (by omega)).1.symm)
    have hpeqR : ((A (m + 1)).F.p : ℝ) = (H.F.p : ℝ) := by
      exact_mod_cast hpeq
    rw [hpeqR]
    exact hps

  have hKA := left_head_spine_hKA_cross_survival_wide
    n C hn H hhead A Rr w m h0 hst t ht ht4000 ht3 hcurv hpEnd
  have hK : ∀ j : ℕ, j ≤ m →
      ((A (j + 1)).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) :=
    hKA.1
  have hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) /
          ((A (j + 1)).F.p : ℝ)) :=
    hKA.2
  have hEntry := left_head_entry_survival_wide
    n C hn6 A Rr w m hhead hst (hcurv 0 (Nat.zero_le _))
  obtain ⟨e0, g0⟩ := hEntry

  have hhA : ∀ j, 1 ≤ j → j ≤ m + 1 → 11 ≤ (A j).w := by
    intro j hj1 hj
    obtain ⟨wj, L, R, hs⟩ := hbr j (by omega)
    have hd := (step_branch_dims n C (A j) L R wj hs).1
    have hpost := postStrip_w_le n (A j)
    omega
  have hgAll := leftHead_g_wide n C hn6 H
    (leftHeadWideG_to n C H hhead) A Rr w (m + 1) h0 hst hhA
  have hup :
      ∀ j, j ≤ m → FireCol n (A (j + 1)) →
        UpperOK n (strip1 n (A (j + 1))) := by
    intro j hj _
    refine upperOK_of_g_le n _ (S.hp j hj) ?_ ?_
    · rw [gOf_strip1 n _ (S.hpos j hj)]
      exact hgAll (j + 1) (by omega) (by omega)
    · rw [eps1_strip1]
      exact (eps_pos_of_off n _ (S.inv j hj)).1
  have hK' : ∀ j : ℕ, j ≤ m →
      ((A (j + 1)).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) := by
    intro j hj
    have hY : 0 ≤ Real.sqrt (Real.sqrt (((A (j + 1)).F.p : ℝ) * n)) := by
      positivity
    nlinarith [hK j hj, hY]

  have he2post : eps2 n (postStrip n (A (m + 1))) ≤ 15 / 2 := by
    have h5 := step_branch_L_eps2_le_five n C hn
      (A m) (A (m + 1)) (Rr m) (w m) hsM (Sf.inv m (by omega)) hpP hkP
    have h6 := eps2_post_le_succ n (A (m + 1))
    linarith
  have hDpos : 0 < (A (m + 1)).F.D :=
    lt_of_lt_of_le (Sf.hp (m + 1) le_rfl) (A (m + 1)).F.p_lt_D.le
  have hqpos : 0 < (A (m + 1)).F.q :=
    lt_trans (Sf.hp (m + 1) le_rfl) (by
      have hF := (step_branch_F n C (A m) (A (m + 1))
        (Rr m) (w m) hsM).1
      rw [hF, Farey.leftChild_p, Farey.leftChild_q]
      exact (A m).F.p_lt_D)
  have hmoBig : 50 ≤ (A (m + 1)).F.p * (A (m + 1)).F.q := by
    by_contra h
    have hnot : ¬ 1000 * (A (m + 1)).F.p ≤ (A (m + 1)).F.D := by
      intro h1000
      have hmo := pq_ge_fifty
        (A (m + 1)).F.p (A (m + 1)).F.q (A (m + 1)).F.K
        (A (m + 1)).F.D (A (m + 1)).F.D_eq
        (A (m + 1)).F.K_sq (Sf.hp (m + 1) le_rfl) h1000
      exact (not_le_of_gt (by omega : 50 ≤
        (A (m + 1)).F.p * (A (m + 1)).F.q)) hmo
    have hsmall : (A (m + 1)).F.D ≤
        1000 * (A (m + 1)).F.p := by omega
    have hsmallR : ((A (m + 1)).F.D : ℝ) ≤
        1000 * ((A (m + 1)).F.p : ℝ) := by exact_mod_cast hsmall
    have hLam := lam_gt_forty_of_D_le_1000m_wide
      n ((A (m + 1)).F.p : ℝ) ((A (m + 1)).F.q : ℝ)
      ((A (m + 1)).F.D : ℝ) t ht3
      (by exact_mod_cast (Nat.succ_le_of_lt (Sf.hp (m + 1) le_rfl)))
      (by exact_mod_cast (Nat.succ_le_of_lt hqpos))
      (by rw [hpeq]; exact hps) (by exact_mod_cast hDpos) hsmallR
    have hqcast : ((A (m + 1)).F.q : ℝ) ≥ 1 := by exact_mod_cast (Nat.succ_le_of_lt hqpos)
    have hpc : ((A (m + 1)).F.p : ℝ) ≥ 1 := by
      exact_mod_cast (Nat.succ_le_of_lt (Sf.hp (m + 1) le_rfl))
    have hmcube : 50 ≤ ((A (m + 1)).F.p : ℝ) *
        ((A (m + 1)).F.q : ℝ) := by
      exact_mod_cast hmoBig
    exact (not_lt_of_ge (by linarith [hLam])) (by linarith)

  have hLambda : 23 ≤ LamOf n
      (((A (m + 1)).F.p : ℕ) : ℝ)
      (((A (m + 1)).F.q : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) := by
    have h1000 :
        1000 * (A (m + 1)).F.p ≤ (A (m + 1)).F.D :=
      le_of_not_gt (by
        intro h
        have hDle : (A (m + 1)).F.D ≤ 1000 * (A (m + 1)).F.p := by omega
        have hDleR : ((A (m + 1)).F.D : ℝ) ≤
            1000 * ((A (m + 1)).F.p : ℝ) := by exact_mod_cast hDle
        have hSmall := lam_gt_forty_of_D_le_1000m_wide
          n ((A (m + 1)).F.p : ℝ) ((A (m + 1)).F.q : ℝ)
          ((A (m + 1)).F.D : ℝ) t ht3
          (by exact_mod_cast (Nat.succ_le_of_lt (Sf.hp (m + 1) le_rfl)))
          (by exact_mod_cast (Nat.succ_le_of_lt hqpos))
          (by rw [hpeq]; exact hps) (by exact_mod_cast hDpos) hDleR
        linarith)
    have hmo := pq_ge_fifty
      (A (m + 1)).F.p (A (m + 1)).F.q (A (m + 1)).F.K
      (A (m + 1)).F.D (A (m + 1)).F.D_eq
      (A (m + 1)).F.K_sq (Sf.hp (m + 1) le_rfl) h1000
    have hmoR : (50 : ℝ) ≤ ((A (m + 1)).F.p : ℝ) *
        ((A (m + 1)).F.q : ℝ) := by exact_mod_cast hmo
    have hLamWork := lam_work_lower_wide n
      ((A (m + 1)).F.p : ℝ) ((A (m + 1)).F.q : ℝ)
      ((A (m + 1)).F.D : ℝ) t ht3
      (by exact_mod_cast (Nat.succ_le_of_lt (Sf.hp (m + 1) le_rfl)))
      (by exact_mod_cast (Nat.succ_le_of_lt hqpos))
      (by rw [hpeq]; exact hps) hmoR (by exact_mod_cast hDpos)
      (by exact_mod_cast hDend)
    have hu : 63 ≤ Real.sqrt t /
        Real.sqrt ((A (m + 1)).F.p : ℝ) := by
      rw [Real.le_div_iff₀ (Real.sqrt_pos.2 (by exact_mod_cast Sf.hp (m + 1) le_rfl))]
      have hsqrt : Real.sqrt ((A (m + 1)).F.p : ℝ) ≤ Real.sqrt (t / 4000) := by
        exact Real.sqrt_le_sqrt (by rw [← hpeq]; exact_mod_cast hps)
      have hsqrt' : Real.sqrt (t / 4000) ≤ Real.sqrt t / 63 := by
        apply Real.sqrt_le_iff.mpr
        refine ⟨by positivity, ?_⟩
        rw [div_pow, Real.sq_sqrt ht.le]
        norm_num
        nlinarith [ht4000]
      have hsqrt'' : Real.sqrt ((A (m + 1)).F.p : ℝ) ≤ Real.sqrt t / 63 :=
        hsqrt.trans hsqrt'
      nlinarith [hsqrt'']
    have hLamReal : (1 / 4 : ℝ) *
        (Real.sqrt t / Real.sqrt ((A (m + 1)).F.p : ℝ)) ≤
          LamOf n ((A (m + 1)).F.p : ℝ) ((A (m + 1)).F.q : ℝ)
            ((A (m + 1)).F.D : ℝ) - 19 / 2 := hLamWork
    have hLamNat :
        LamOf n (((A (m + 1)).F.p : ℕ) : ℝ)
          (((A (m + 1)).F.q : ℕ) : ℝ)
          (((A (m + 1)).F.D : ℕ) : ℝ) =
        LamOf n ((A (m + 1)).F.p : ℝ)
          ((A (m + 1)).F.q : ℝ) ((A (m + 1)).F.D : ℝ) := rfl
    rw [hLamNat]
    nlinarith [hLamReal, hu]

  exact left_step_dichotomy_survival_wide n C hn (by omega)
    (fun j => A (j + 1)) S (A m) (Rr m) (w m) hsM hpP
    e0 g0 hup hK hA hpq hLambda he2post

end Sladkey
end DirichletDivisor
