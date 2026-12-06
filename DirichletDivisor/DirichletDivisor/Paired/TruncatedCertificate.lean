import DirichletDivisor.Paired.TruncatedRun
import DirichletDivisor.Sladkey.WeightedTangentGeometry
import DirichletDivisor.Sladkey.WeightedRunCorrectness

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# Building `TruncCert` from the existing node geometry

At a node satisfying `WeightedRunInvariant`, the strip facts are automatic, and
a branch needs only two weight-independent corner facts about the post-strip
node: its top-left and bottom-right points lie strictly above the curve.
-/

theorem stripOK_of_invariant (n : ℕ) (N : Node)
    (hInv : WeightedRunInvariant n N) : StripOK n N := by
  have hw := hInv.hw
  have hh := hInv.hh
  constructor
  · intro h u hu
    have h1 : (1 : ℕ) ∈ Finset.Icc 1 N.h := Finset.mem_Icc.mpr ⟨le_rfl, hh⟩
    have iff := weightedUfloor_iff_of_OffInv_BoxAt n N 1 h1 hInv.hq
      hInv.hInv hInv.hBox
    have hwm : N.w ∈ Finset.Icc 1 N.w := Finset.mem_Icc.mpr ⟨hw, le_rfl⟩
    exact (iff u hu).mpr (le_trans (Finset.mem_Icc.mp hu).2 ((iff _ hwm).mp h))
  · intro h v hv
    have ew : (strip1 n N).w = N.w := by
      unfold strip1
      split_ifs <;> rfl
    have h1 : (1 : ℕ) ∈ Finset.Icc 1 (strip1 n N).w :=
      Finset.mem_Icc.mpr ⟨le_rfl, by rw [ew]; exact hw⟩
    have iff := weightedVfloor_iff_of_OffInv_BoxAt' n (strip1 n N) 1 h1
      (by rw [strip1_F]; exact hInv.hp) (strip1_inv n N hInv.hInv)
      ((weightedBoxAt'_strip1 n N (Nat.succ_le_of_lt hh)).mpr hInv.hBox')
    have hv' := Finset.mem_Icc.mp hv
    have htop : (strip1 n N).h ∈ Finset.Icc 1 (strip1 n N).h :=
      Finset.mem_Icc.mpr ⟨le_trans hv'.1 hv'.2, le_rfl⟩
    exact (iff v hv).mpr (le_trans hv'.2 ((iff _ htop).mp h))

theorem truncCert_leaf (n C P fuel : ℕ) (N : Node)
    (hInv : WeightedRunInvariant n N)
    (hstep : ∃ k w, step n C N = .leaf k w) :
    TruncCert n C P (fuel + 1) N :=
  TruncCert.leaf (stripOK_of_invariant n N hInv) hstep

theorem truncCert_branch (n C P fuel k : ℕ) (N L Rt : Node)
    (hInv : WeightedRunInvariant n N)
    (hstep : step n C N = .branch k L Rt)
    (hTop : (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h)
    (hRight : (n : ℤ) < (postStrip n N).H (postStrip n N).w 1)
    (hLc : mIdx L ≤ P → TruncCert n C P fuel L)
    (hRc : mIdx Rt ≤ P → TruncCert n C P fuel Rt) :
    TruncCert n C P (fuel + 1) N := by
  obtain ⟨u4, v4, v5, hu4, hv4, hv5, hv6h, hu7w, hu4raw, hV4, hV5⟩ :=
    step_branch_splitCoordinates n C N L Rt k hstep
  obtain ⟨hL, hR⟩ := step_branch_children_of_coordinates n C N L Rt k u4 v4 v5
    hstep hu4raw hV4 hV5
  have hp : 0 < (postStrip n N).F.p := by
    rw [postStrip_F]
    exact hInv.hp
  have hq : 0 < (postStrip n N).F.q := by
    rw [postStrip_F]
    exact hInv.hq
  have hI : OffInv n (postStrip n N) := postStrip_inv n N hInv.hInv
  have hBox : BoxAt n (postStrip n N) :=
    (weightedBoxAt_postStrip n N (Nat.succ_le_of_lt hInv.hw)).2 hInv.hBox
  have hBox' : BoxAt' n (postStrip n N) :=
    (weightedBoxAt'_postStrip n N (Nat.succ_le_of_lt hInv.hh)).2 hInv.hBox'
  have hVmono := weightedVfloor_antitone_of_OffInv_BoxAt n (postStrip n N)
    u4 (u4 + 1) (by omega) (by omega) (by omega) hp hI hBox
  have hv5h : v5 ≤ (postStrip n N).h := by omega
  have hu4' : (((postStrip n N).u4Raw n : ℤ) -
      ((postStrip n N).c1 : ℤ)).toNat = u4 := by omega
  exact TruncCert.branch L Rt u4 v4 v5 (stripOK_of_invariant n N hInv)
    ⟨k, hstep⟩ hu4' hV4 hV5 hL hR hv6h hu7w hv5h
    (weightedBranchCover_of_shifted_tangent n (postStrip n N) u4 v4 v5
      hu4 hv4 hv5 hv6h hu7w hu4raw hV5 hp hI hBox hBox' hTop hRight)
    (weightedPolyLeft_of_tangent n (postStrip n N) u4 v4
      hu4 hv4 hv6h (by omega) (by omega) hV4 hp hI hBox')
    (weightedPolyRight_of_u4Raw n (postStrip n N) u4 v5
      hu4 hv5 hu7w hv5h hu4raw hV5 hp hq hI hBox hBox')
    hLc hRc

end Paired
end DirichletDivisor
