import DirichletDivisor.Paired.TruncatedSpines
import DirichletDivisor.Sladkey.WeightedTopRunBridgeWide

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# `TruncCert` from wide root data

Mirror of `weightedRunCertificate_of_spineDataWideBoxG` and
`weightedRunCertificate_of_rootDataWide_boxSpineData` for the truncated
recursion.  Differences from the full-tree version:

* only children with `mIdx ≤ P` are entered, so the fuel bound is only demanded
  there (`TruncFuelBound`);
* a leaf needs only `StripOK`, not the post-strip boundary data; for narrow
  leaves `StripOK` comes from the two inherited pre-strip boundaries
  (`stripOK_of_boundaries`);
* the branch needs only the two corner facts, then `truncCert_branch`.

No new analytic input.  The selected-spine provider `hData` is the same
hypothesis as in the full-tree theorem.
-/

/-- `StripOK` from the two pre-strip boundaries (no boxes needed). -/
theorem stripOK_of_boundaries (n : ℕ) (N : Node)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hTop : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (n : ℤ) < N.H u (N.h + 1))
    (hRight :
      (n : ℤ) < N.H N.w 1 ∨
        ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
          (n : ℤ) < N.H (N.w + 1) v) :
    StripOK n N := by
  classical
  constructor
  · intro hrow u hu
    have hRightFull : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        (n : ℤ) < N.H (N.w + 1) v := by
      rcases hRight with hCorner | hFull
      · exact False.elim ((not_le_of_gt hCorner) hrow)
      · exact hFull
    have hOne : (1 : ℕ) ∈ Finset.Icc (1 : ℕ) N.h :=
      Finset.mem_Icc.mpr ⟨by omega, hh⟩
    have hHiff :=
      weightedUfloor_iff_of_OffInv_rightOutside n N 1 hOne hq hI
        (hRightFull 1 hOne)
    have hRightCut : N.w ≤ (N.Ufloor n 1).toNat :=
      (hHiff N.w (Finset.mem_Icc.mpr ⟨hw, le_rfl⟩)).mp hrow
    exact (hHiff u hu).mpr
      (le_trans (Finset.mem_Icc.mp hu).2 hRightCut)
  · intro hcol v hv
    have hdata : 0 < (strip1 n N).F.p ∧ OffInv n (strip1 n N) ∧
        0 < (strip1 n N).w ∧
        ∀ u ∈ Finset.Icc (1 : ℕ) (strip1 n N).w,
          (n : ℤ) < (strip1 n N).H u ((strip1 n N).h + 1) := by
      by_cases hrow : N.H N.w 1 ≤ (n : ℤ)
      · have hP1F : (strip1 n N).F = N.F := by
          unfold strip1
          rw [if_pos hrow]
        have hP1w : (strip1 n N).w = N.w := by
          unfold strip1
          rw [if_pos hrow]
        have hP1h : (strip1 n N).h = N.h - 1 := by
          dsimp [strip1]
          rw [if_pos hrow]
        have hP1height : (strip1 n N).h + 1 = N.h := by omega
        refine ⟨by rw [hP1F]; exact hp, strip1_inv n N hI,
          by rw [hP1w]; exact hw, ?_⟩
        intro u hu
        have huN : u ∈ Finset.Icc (1 : ℕ) N.w := by
          simpa [hP1w] using hu
        rw [weightedStrip1_H_shift n N u ((strip1 n N).h + 1) hrow,
          hP1height]
        exact hTop u huN
      · have hP1 : strip1 n N = N := by
          simp [strip1, hrow]
        rw [hP1]
        exact ⟨hp, hI, hw, hTop⟩
    obtain ⟨hp1, hIP1, hw1, hTop1⟩ := hdata
    have h1 : (1 : ℕ) ∈ Finset.Icc (1 : ℕ) (strip1 n N).w :=
      Finset.mem_Icc.mpr ⟨le_rfl, hw1⟩
    have hiff := weightedVfloor_iff_of_OffInv_topOutside n (strip1 n N) 1
      h1 hp1 hIP1 (hTop1 1 h1)
    have hv' := Finset.mem_Icc.mp hv
    have htop : (strip1 n N).h ∈ Finset.Icc (1 : ℕ) (strip1 n N).h :=
      Finset.mem_Icc.mpr ⟨le_trans hv'.1 hv'.2, le_rfl⟩
    exact (hiff v hv).mpr (le_trans hv'.2 ((hiff _ htop).mp hcol))

/-- Fuel bound demanded only along children that are actually entered. -/
def TruncFuelBound (n C P : ℕ) : ℕ → Node → Prop
  | 0, N => ∃ k w, step n C N = .leaf k w
  | fuel + 1, N =>
      match step n C N with
      | .leaf _ _ => True
      | .branch _ L R =>
          (mIdx L ≤ P → TruncFuelBound n C P fuel L) ∧
            (mIdx R ≤ P → TruncFuelBound n C P fuel R)

theorem truncFuelBound_of_weighted (n C P : ℕ) :
    ∀ (fuel : ℕ) (N : Node), WeightedRunFuelBound n C fuel N →
      TruncFuelBound n C P fuel N := by
  intro fuel
  induction fuel with
  | zero =>
      intro N h
      exact h
  | succ fuel ih =>
      intro N h
      rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
      · simp only [TruncFuelBound, hs]
      · simp only [WeightedRunFuelBound, hs] at h
        simp only [TruncFuelBound, hs]
        exact ⟨fun _ => ih L h.1, fun _ => ih R h.2⟩

/--
Truncated mirror of `weightedRunCertificate_of_spineDataWideBoxG`.
-/
theorem truncCert_of_spineDataWideBoxG
    (n C P : ℕ) (hC : C = 10) (hn : 0 < n)
    (hn6 : 1000000 ≤ n) :
    ∀ (fuel : ℕ) (N : Node),
      TruncFuelBound n C P fuel N →
      (∃ w L R, step n C N = .branch w L R) →
      (∀ M (hL : LCtxWideBoxG n C 0 M) (hR : RCtxWideG n C 0 M),
        (∃ w L R, step n C M = .branch w L R) →
        (M.H M.w 1 ≤ (n : ℤ) ∨
          (strip1 n M).H 1 (strip1 n M).h ≤ (n : ℤ)) →
        WeightedRunSelectedSpineData n C M
          (weightedRunSpinePaths_of_ctxWideG n C M hL hR)) →
      LCtxWideBoxG n C 0 N → RCtxWideG n C 0 N →
      TruncCert n C P (fuel + 1) N := by
  intro fuel
  induction fuel with
  | zero =>
      intro N hFuel hBranch hData hL hR
      rcases hFuel with ⟨k, cost, hLeaf⟩
      rcases hBranch with ⟨w, L, R, hBranch⟩
      rw [hLeaf] at hBranch
      cases hBranch
  | succ fuel ih =>
      intro N hFuel hBranch hData hL hR
      rcases hBranch with ⟨w, L, R, hs⟩
      simp only [TruncFuelBound, hs] at hFuel
      have hLbase := lctxWideBoxG_to n C 0 N hL
      have hD := lctxWideG_D n C 0 N hLbase
      have hd := step_branch_dims n C N L R w hs
      rw [hC] at hd
      have hw11 : 11 ≤ N.w := by
        have hpost := postStrip_w_le n N
        omega
      have hh11 : 11 ≤ N.h := by
        have hpost := postStrip_h_le n N
        omega
      have hInv :=
        weightedRunInvariant_of_ctxWideG_of_wideEndpoint
          n C N hL hR hn6 hw11 hh11
      have hLctx1 := lctxWideBoxG_extend n C N L R w hs hw11 hL
      have hRctx1 := rctxWideG_extend n C N L R w hs hh11 hR
      have hRctxL : RCtxWideG n C 0 L :=
        rctxWideG_head n C L
          (Or.inr ⟨N, R, w, hs, hInv.hInv, hInv.hp, hInv.hq, hD⟩)
      have hParentBox : BoxAt n (postStrip n N) :=
        (weightedBoxAt_postStrip n N
          (Nat.succ_le_of_lt hInv.hw)).2 hInv.hBox
      have hLctxR : LCtxWideBoxG n C 0 R :=
        lctxWideBoxG_head n C R
          (Or.inr ⟨N, L, w, hs, hInv.hInv, hInv.hp, hInv.hq, hD,
            hParentBox⟩)
      have hChildInv :=
        weightedRunInvariant_children_of_branch_contexts
          n C N L R w hn6 hInv hs hLctx1 hRctx1
      let P0 := weightedRunSpinePaths_of_ctxWideG n C N hL hR
      have hBoxes :=
        weightedRunSpinePaths_boxFamilies_of_wideEndpoint
          n C N P0 hn6 hw11 hh11
      have hTop :
          (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h := by
        by_cases hColumn :
            (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ)
        · have hSelected :=
            hData N hL hR ⟨w, L, R, hs⟩ (Or.inr hColumn)
          have hFireColumn : FireCol n N := hColumn
          rcases hSelected.leftHKA hFireColumn with hHKA | ⟨-, hZeroTop⟩
          · exact weightedRun_postStripTopCorner_of_leftSpine_fireBounds
              n N P0.leftNodes P0.leftLength P0.leftIndex
              P0.leftSpine P0.leftNode_eq P0.leftIndex_le hFireColumn
              hSelected.leftEps hSelected.leftOffset hBoxes.1
              hHKA.1 hHKA.2 hn
          · exact hZeroTop
        · exact weightedPostStrip_topOutside_of_noColumnStrip n N hColumn
      have hRightBase :
          (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 := by
        by_cases hRow : N.H N.w 1 ≤ (n : ℤ)
        · have hSelected :=
            hData N hL hR ⟨w, L, R, hs⟩ (Or.inl hRow)
          have hFireRow : FireRow n N := hRow
          rcases hSelected.rightHKA hFireRow with hHKA | ⟨-, hZeroRight⟩
          · exact weightedRun_postStripRightCorner_of_rightSpine_fireBounds
              n N P0.rightNodes P0.rightLength P0.rightIndex
              P0.rightSpine P0.rightNode_eq P0.rightIndex_le hFireRow
              hSelected.rightEps hSelected.rightOffset hBoxes.2
              hHKA.1 hHKA.2 hn
          · exact hZeroRight
        · exact weightedPostStrip_rightOutside_of_noRowStrip n N
            (Nat.succ_le_of_lt hInv.hw) hRow
      have hChildPreBounds :=
        weightedRunBranch_preStripMixedChildBoundaries_of_invariant_and_corners
          n C N L R w hInv hs hTop hRightBase
      have hChildBasicInv :=
        step_branch_inv n C N L R w hs hInv.hInv hInv.hp
      have hChildBasicPQ :=
        step_branch_pq n C N L R w hs hInv.hp hInv.hq
      rcases hChildBasicPQ with ⟨⟨hpL, hqL⟩, ⟨hpR, hqR⟩⟩
      have hChildPos := step_branch_pos n C N L R w hs
      have hLeft : mIdx L ≤ P → TruncCert n C P (fuel + 1) L := by
        intro hm
        rcases hsL : step n C L with ⟨kL, workL⟩ | ⟨wL, LL, LR⟩
        · by_cases hLwide : 11 ≤ L.w
          · exact truncCert_leaf n C P fuel L (hChildInv.1 hLwide)
              ⟨kL, workL, hsL⟩
          · exact TruncCert.leaf
              (stripOK_of_boundaries n L hpL hqL hChildBasicInv.1
                hChildPos.1 hChildPos.2.1 hChildPreBounds.1
                (Or.inl hChildPreBounds.2.1))
              ⟨kL, workL, hsL⟩
        · exact ih L (hFuel.1 hm) ⟨wL, LL, LR, hsL⟩ hData
            (lctxWideBoxG_mono n C L hLctx1) hRctxL
      have hRight : mIdx R ≤ P → TruncCert n C P (fuel + 1) R := by
        intro hm
        rcases hsR : step n C R with ⟨kR, workR⟩ | ⟨wR, RL, RR⟩
        · by_cases hRwide : 11 ≤ R.h
          · exact truncCert_leaf n C P fuel R (hChildInv.2 hRwide)
              ⟨kR, workR, hsR⟩
          · exact TruncCert.leaf
              (stripOK_of_boundaries n R hpR hqR hChildBasicInv.2
                hChildPos.2.2.1 hChildPos.2.2.2
                hChildPreBounds.2.2.1
                (Or.inr hChildPreBounds.2.2.2))
              ⟨kR, workR, hsR⟩
        · exact ih R (hFuel.2 hm) ⟨wR, RL, RR, hsR⟩ hData hLctxR
            (rctxWideG_mono n C R hRctx1)
      exact truncCert_branch n C P (fuel + 1) w N L R hInv hs hTop
        hRightBase hLeft hRight

/--
Root-level wrapper: a wide root has a `TruncCert` at fuel `N.w + N.h + 2`,
so `truncRun_exact` applies at that fuel.  Same selected-spine provider
hypothesis as `weightedRunCertificate_of_rootDataWide_boxSpineData`.
-/
theorem truncCert_of_rootDataWide_boxSpineData
    (n P : ℕ) (N : Node) (hn : 0 < n)
    (hRoot : RootDataWide n N)
    (hData : ∀ M (hL : LCtxWideBoxG n 10 0 M)
        (hR : RCtxWideG n 10 0 M),
      (∃ w L R, step n 10 M = .branch w L R) →
      (M.H M.w 1 ≤ (n : ℤ) ∨
        (strip1 n M).H 1 (strip1 n M).h ≤ (n : ℤ)) →
      WeightedRunSelectedSpineData n 10 M
        (weightedRunSpinePaths_of_ctxWideG n 10 M hL hR)) :
    TruncCert n 10 P (N.w + N.h + 2) N := by
  have hn6 : 1000000 ≤ n := by
    obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t, hs, ht220, ht3,
      hst, hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩ := hRoot
    have htR : (220 : ℝ) ≤ t := by exact_mod_cast ht220
    have htCube : (220 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) htR 3
    have hnR : (1000000 : ℝ) ≤ (n : ℝ) := by
      rw [ht3]
      nlinarith [htCube]
    exact_mod_cast hnR
  have hFuel : WeightedRunFuelBound n 10 (N.w + N.h + 1) N :=
    weightedRunFuelBound_of_dimensions n 10 N
  have hL : LCtxWideBoxG n 10 0 N :=
    lctxWideBoxG_head n 10 N (Or.inl hRoot)
  have hR : RCtxWideG n 10 0 N :=
    rctxWideG_head n 10 N (Or.inl hRoot)
  change TruncCert n 10 P ((N.w + N.h + 1) + 1) N
  rcases hstep : step n 10 N with ⟨k, cost⟩ | ⟨w, L, R⟩
  · exact truncCert_leaf n 10 P (N.w + N.h + 1) N
      (weightedRunNodeData_of_rootDataWide n 10 N hRoot).invariant
      ⟨k, cost, hstep⟩
  · exact truncCert_of_spineDataWideBoxG n 10 P rfl hn hn6
      (N.w + N.h + 1) N
      (truncFuelBound_of_weighted n 10 P _ N hFuel)
      ⟨w, L, R, hstep⟩ hData hL hR

end Paired
end DirichletDivisor
