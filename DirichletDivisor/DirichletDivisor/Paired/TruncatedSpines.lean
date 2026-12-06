import DirichletDivisor.Paired.TruncatedCertificate

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# The two corner facts from the spine survival data

`corners_of_spines_of_fireBounds` is the weight-independent part of
`weightedRegionSpec_branch_eq_children_of_spines_of_fireBounds`; the proof body
is the same.  `truncCert_branch_of_spines` feeds it to the truncated
certificate.  The spine and `K`/`A` bounds remain hypotheses here.
-/

theorem corners_of_spines_of_fireBounds
    (n : ℕ) (N : Node)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : FireCol n N → ∀ j, j ≤ mL →
      ((j < mL ∧ FireCol n (NL (j + 1))) ∨ FireCol n (NL j)) →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : FireCol n N → ∀ j, j ≤ mL →
      ((j < mL ∧ FireCol n (NL (j + 1))) ∨ FireCol n (NL j)) →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : FireRow n N → ∀ j, j ≤ mR →
      ((j < mR ∧ FireRow n (NR (j + 1))) ∨ FireRow n (NR j)) →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : FireRow n N → ∀ j, j ≤ mR →
      ((j < mR ∧ FireRow n (NR (j + 1))) ∨ FireRow n (NR j)) →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hn : 0 < n) :
    WeightedRunInvariant n N ∧
      (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h ∧
      (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 := by
  have hI : OffInv n N := by
    rw [← hNL]
    exact SL.inv jL hjL
  have hp : 0 < N.F.p := by
    rw [← hNL]
    exact SL.hp jL hjL
  have hq : 0 < N.F.q := by
    rw [← hNR]
    exact SR.hq jR hjR
  have hBoxL : ∀ j, j ≤ mL → BoxAt' n (NL j) := by
    intro j hj
    exact (weightedBoxAt'_postStrip n (NL j) (SL.hpos j hj)).1
      (hBoxLPost j hj)
  have hBoxR : ∀ j, j ≤ mR → BoxAt n (NR j) := by
    intro j hj
    exact (weightedBoxAt_postStrip n (NR j) (SR.hpos j hj)).1
      (hBoxRPost j hj)
  have hBox : BoxAt n N := by
    rw [← hNR]
    exact hBoxR jR hjR
  have hBox' : BoxAt' n N := by
    rw [← hNL]
    exact hBoxL jL hjL
  have hupL : ∀ j, j ≤ mL → FireCol n (NL j) →
      UpperOK n (strip1 n (NL j)) := by
    intro j hj hfire
    have hIj := strip1_inv n (NL j) (SL.inv j hj)
    have hpj : 0 < (strip1 n (NL j)).F.p := by
      rw [strip1_F]
      exact SL.hp j hj
    have hBj : BoxAt' n (strip1 n (NL j)) :=
      (weightedBoxAt'_strip1 n (NL j) (SL.hpos j hj)).2 (hBoxL j hj)
    have hUpper :=
      weightedV_upperRoot_of_OffInv_BoxAt' n (strip1 n (NL j)) hpj hIj hBj
    simpa [UpperOK] using hUpper
  have hupR : ∀ j, j ≤ mR → FireRow n (NR j) →
      UpperOKRow n (NR j) := by
    intro j hj hfire
    have hIj := SR.inv j hj
    have hqj : 0 < (NR j).F.q := SR.hq j hj
    have hBj : BoxAt n (NR j) := hBoxR j hj
    have hUpper :=
      weightedU_upperRoot_of_OffInv_BoxAt n (NR j) hqj hIj hBj
    simpa [UpperOKRow] using hUpper
  have hG : -3 - (jL : ℝ) < gOf n (postStrip n N) := by
    have h := left_g_lower n NL SL gL jL hjL
    rw [← hNL, gOf_postStrip n _ (SL.hpos jL hjL)]
    exact h
  have hGw : -3 - (jR : ℝ) < gwOf n (postStrip n N) := by
    have h := right_gw_lower n NR SR gwR jR hjR
    rw [← hNR, gwOf_postStrip n _ (SR.hpos jR hjR)]
    exact h
  have hw : 1 ≤ N.w := by
    rw [← hNR]
    exact SR.hpos jR hjR
  have hh : 1 ≤ N.h := by
    rw [← hNL]
    exact SL.hpos jL hjL
  have hIP : OffInv n (postStrip n N) := postStrip_inv n N hI
  have hpP : 0 < (postStrip n N).F.p := by
    rw [postStrip_F]
    exact hp
  have hqP : 0 < (postStrip n N).F.q := by
    rw [postStrip_F]
    exact hq
  have hBoxP : BoxAt n (postStrip n N) :=
    (weightedBoxAt_postStrip n N hw).2 hBox
  have hBoxP' : BoxAt' n (postStrip n N) :=
    (weightedBoxAt'_postStrip n N hh).2 hBox'
  have hTop : (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h := by
    by_cases hFire : FireCol n N
    · have hFireL : FireCol n (NL jL) := by rw [hNL]; exact hFire
      have hOneL :=
        left_spine_one_strip_survival_wide_of_fireBounds
          n hn NL SL eL gL hupL (hKL hFire) (hAL hFire)
      have hChoiceL := hOneL jL hjL
      have hEps1 : eps1 n (postStrip n N) ≤ 15 / 2 := by
        rw [← hNL, eps1_post_exact, if_pos hFireL]
        rw [hChoiceL.2 hFireL]
        linarith
      have hRhoP : ((postStrip n N).F.K : ℝ) ≤
          (2 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) := by
        have h := (hKL hFire) jL hjL (Or.inr hFireL)
        rw [hNL] at h
        simpa [postStrip_F] using h
      have hAp : 3 + (jL : ℝ) < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((postStrip n N).F.p : ℝ) * n)) /
            ((postStrip n N).F.p : ℝ)) := by
        have h := (hAL hFire) jL hjL (Or.inr hFireL)
        rw [hNL] at h
        simpa [postStrip_F] using h
      have hUpperP :=
        weightedV_upperRoot_of_OffInv_BoxAt' n (postStrip n N)
          hpP hIP hBoxP'
      exact weightedPostStrip_topOutside_of_noSecondColumnStrip n N jL
        hn hp hI hUpperP hG hRhoP hAp hEps1
    · exact weightedPostStrip_topOutside_of_noColumnStrip n N hFire
  have hRight : (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 := by
    by_cases hFire : FireRow n N
    · have hFireR : FireRow n (NR jR) := by rw [hNR]; exact hFire
      have hOneR :=
        right_spine_one_strip_survival_wide_of_fireBounds
          n hn NR SR eR gwR hupR (hKR hFire) (hAR hFire)
      have hChoiceR := hOneR jR hjR
      have hEps2 : eps2 n (postStrip n N) ≤ 15 / 2 := by
        rw [← hNR, eps2_post_exact, if_pos hFireR]
        rw [hChoiceR.2 hFireR]
        linarith
      have hRhoQ : ((postStrip n N).F.K : ℝ) ≤
          (2 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) := by
        have h := (hKR hFire) jR hjR (Or.inr hFireR)
        rw [hNR] at h
        simpa [postStrip_F] using h
      have hAq : 3 + (jR : ℝ) < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((postStrip n N).F.q : ℝ) * n)) /
            ((postStrip n N).F.q : ℝ)) := by
        have h := (hAR hFire) jR hjR (Or.inr hFireR)
        rw [hNR] at h
        simpa [postStrip_F] using h
      have hUpperQ :=
        weightedU_upperRoot_of_OffInv_BoxAt n (postStrip n N)
          hqP hIP hBoxP
      exact weightedPostStrip_rightOutside_of_noSecondRowStrip n N jR hw
        hn hq hI hUpperQ hGw hRhoQ hAq hEps2
    · exact weightedPostStrip_rightOutside_of_noRowStrip n N hw hFire
  exact ⟨⟨hp, hq, hI, hBox, hBox', hw, hh⟩, hTop, hRight⟩

theorem truncCert_branch_of_spines
    (n C P fuel k : ℕ) (N L Rt : Node)
    (NL NR : ℕ → Node) (mL mR jL jR : ℕ)
    (SL : IsLeftSpine n NL mL) (SR : IsRightSpine n NR mR)
    (hNL : NL jL = N) (hjL : jL ≤ mL)
    (hNR : NR jR = N) (hjR : jR ≤ mR)
    (eL : eps1 n (NL 0) ≤ 13 / 2) (gL : -3 < gOf n (NL 0))
    (eR : eps2 n (NR 0) ≤ 13 / 2) (gwR : -3 < gwOf n (NR 0))
    (hBoxLPost : ∀ j, j ≤ mL → BoxAt' n (postStrip n (NL j)))
    (hBoxRPost : ∀ j, j ≤ mR → BoxAt n (postStrip n (NR j)))
    (hKL : FireCol n N → ∀ j, j ≤ mL →
      ((j < mL ∧ FireCol n (NL (j + 1))) ∨ FireCol n (NL j)) →
      ((NL j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)))
    (hAL : FireCol n N → ∀ j, j ≤ mL →
      ((j < mL ∧ FireCol n (NL (j + 1))) ∨ FireCol n (NL j)) →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NL j).F.p : ℝ) * n)) /
          ((NL j).F.p : ℝ)))
    (hKR : FireRow n N → ∀ j, j ≤ mR →
      ((j < mR ∧ FireRow n (NR (j + 1))) ∨ FireRow n (NR j)) →
      ((NR j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)))
    (hAR : FireRow n N → ∀ j, j ≤ mR →
      ((j < mR ∧ FireRow n (NR (j + 1))) ∨ FireRow n (NR j)) →
      3 + (j : ℝ) < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((NR j).F.q : ℝ) * n)) /
          ((NR j).F.q : ℝ)))
    (hn : 0 < n)
    (hstep : step n C N = .branch k L Rt)
    (hLc : mIdx L ≤ P → TruncCert n C P fuel L)
    (hRc : mIdx Rt ≤ P → TruncCert n C P fuel Rt) :
    TruncCert n C P (fuel + 1) N := by
  obtain ⟨hInv, hTop, hRight⟩ :=
    corners_of_spines_of_fireBounds n N NL NR mL mR jL jR SL SR hNL hjL hNR hjR
      eL gL eR gwR hBoxLPost hBoxRPost hKL hAL hKR hAR hn
  exact truncCert_branch n C P fuel k N L Rt hInv hstep hTop hRight hLc hRc

end Paired
end DirichletDivisor
