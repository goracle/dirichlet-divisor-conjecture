import DirichletDivisor.Paired.GeneralWeightPartition

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# The `m ≤ P` truncated recursion, for any product-only weight

`truncRun` follows the `step` tree.  A child with `min p q > P` is not entered;
it is recorded in a list.  `truncRun_exact` says that the low value plus the
region sums of the recorded nodes is the region sum of the start node.

Leaf, strip and polygon values are the *specification* sums.  Nothing here
bounds the cost; closed-form moments are a separate step.  The certificate
`TruncCert` is not yet constructed from the survival proofs.
-/

variable {R : Type*} [AddCommMonoid R]

/-- The Farey index `m = min p q` that controls the cut. -/
def mIdx (N : Node) : ℕ := min N.F.p N.F.q

/-- Sum over the row and column removed by `postStrip`. -/
def stripSum (F : ℤ → R) (n : ℕ) (N : Node) : R :=
  if N.w = 0 ∨ N.h = 0 then 0
  else
    (if N.H N.w 1 ≤ (n : ℤ) then
        ∑ u ∈ Finset.Icc (1 : ℕ) N.w, F (N.H u 1) else 0) +
      (if (strip1 n N).h = 0 then 0
        else if (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ) then
          ∑ v ∈ Finset.Icc (1 : ℕ) (strip1 n N).h, F ((strip1 n N).H 1 v)
        else 0)

/-- Whenever a strip test fires, the whole row or column is under the curve. -/
def StripOK (n : ℕ) (N : Node) : Prop :=
  (N.H N.w 1 ≤ (n : ℤ) → ∀ u ∈ Finset.Icc (1 : ℕ) N.w, N.H u 1 ≤ (n : ℤ)) ∧
  ((strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ) →
    ∀ v ∈ Finset.Icc (1 : ℕ) (strip1 n N).h, (strip1 n N).H 1 v ≤ (n : ℤ))

theorem nodeWeightSum_of_dim_zero (F : ℤ → R) (n : ℕ) (N : Node)
    (h : N.w = 0 ∨ N.h = 0) : nodeWeightSum F n N = 0 := by
  unfold nodeWeightSum
  refine Finset.sum_eq_zero ?_
  rintro ⟨u, v⟩ hp
  have := (mem_pointSet n N u v).mp hp
  omega

theorem postStrip_dim_zero (n : ℕ) (N : Node) (h : N.w = 0 ∨ N.h = 0) :
    (postStrip n N).w = 0 ∨ (postStrip n N).h = 0 := by
  unfold postStrip strip2 strip1
  split_ifs <;> (try dsimp only) <;> omega

theorem nodeWeightSum_eq_strip_add_postStrip (F : ℤ → R) (n : ℕ) (N : Node)
    (hok : StripOK n N) :
    nodeWeightSum F n N =
      stripSum F n N + nodeWeightSum F n (postStrip n N) := by
  by_cases h0 : N.w = 0 ∨ N.h = 0
  · rw [nodeWeightSum_of_dim_zero F n N h0,
      nodeWeightSum_of_dim_zero F n _ (postStrip_dim_zero n N h0)]
    simp [stripSum, h0]
  have hw : 0 < N.w := by omega
  have hh : 0 < N.h := by omega
  have h1 : nodeWeightSum F n N =
      (if N.H N.w 1 ≤ (n : ℤ) then
          ∑ u ∈ Finset.Icc (1 : ℕ) N.w, F (N.H u 1) else 0) +
        nodeWeightSum F n (strip1 n N) := by
    by_cases hr : N.H N.w 1 ≤ (n : ℤ)
    · rw [if_pos hr]
      exact nodeWeightSum_strip1 F n N hh hr (hok.1 hr)
    · have e : strip1 n N = N := by
        unfold strip1
        rw [if_neg hr]
      rw [if_neg hr, e, zero_add]
  have h2 : nodeWeightSum F n (strip1 n N) =
      (if (strip1 n N).h = 0 then 0
        else if (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ) then
          ∑ v ∈ Finset.Icc (1 : ℕ) (strip1 n N).h, F ((strip1 n N).H 1 v)
        else 0) + nodeWeightSum F n (postStrip n N) := by
    have ew : (strip1 n N).w = N.w := by
      unfold strip1
      split_ifs <;> rfl
    have ep : postStrip n N = strip2 n (strip1 n N) := rfl
    by_cases hz : (strip1 n N).h = 0
    · have hz2 : (postStrip n N).h = 0 := by
        rw [ep]
        unfold strip2
        split_ifs <;> exact hz
      rw [if_pos hz, zero_add, nodeWeightSum_of_dim_zero F n _ (Or.inr hz),
        nodeWeightSum_of_dim_zero F n _ (Or.inr hz2)]
    rw [if_neg hz, ep]
    by_cases hc : (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ)
    · rw [if_pos hc]
      exact nodeWeightSum_strip2 F n _ (by rw [ew]; exact hw) hc (hok.2 hc)
    · have e : strip2 n (strip1 n N) = strip1 n N := by
        unfold strip2
        rw [if_neg hc]
      rw [if_neg hc, e, zero_add]
  rw [h1, h2, ← add_assoc]
  simp only [stripSum, if_neg h0]

/-- Low value and the list of nodes cut because `m > P`. -/
def truncRun (F : ℤ → R) (n C P : ℕ) : ℕ → Node → R × List Node
  | 0, _ => (0, [])
  | fuel + 1, N =>
      match step n C N with
      | .leaf _ _ =>
          (stripSum F n N + nodeWeightSum F n (postStrip n N), [])
      | .branch _ L Rt =>
          let l : R × List Node :=
            if mIdx L ≤ P then truncRun F n C P fuel L else (0, [L])
          let r : R × List Node :=
            if mIdx Rt ≤ P then truncRun F n C P fuel Rt else (0, [Rt])
          let S := postStrip n N
          let u4 : ℕ := ((S.u4Raw n : ℤ) - (S.c1 : ℤ)).toNat
          let v4 : ℕ := (S.Vfloor n u4).toNat
          let v5 : ℕ := (S.Vfloor n (u4 + 1)).toNat
          (stripSum F n N +
              (∑ p ∈ branchPoly S u4 v4 v5, F (S.H p.1 p.2)) + l.1 + r.1,
            l.2 ++ r.2)

/-- Local facts needed at every visited node. -/
inductive TruncCert (n C P : ℕ) : ℕ → Node → Prop
  | leaf {fuel : ℕ} {N : Node} (hok : StripOK n N)
      (hstep : ∃ k w, step n C N = .leaf k w) :
      TruncCert n C P (fuel + 1) N
  | branch {fuel : ℕ} {N : Node} (L Rt : Node) (u4 v4 v5 : ℕ)
      (hok : StripOK n N)
      (hstep : ∃ k, step n C N = .branch k L Rt)
      (hu4 : ((((postStrip n N).u4Raw n : ℤ) -
        ((postStrip n N).c1 : ℤ)).toNat) = u4)
      (hv4 : ((postStrip n N).Vfloor n u4).toNat = v4)
      (hv5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5)
      (hL : L = (postStrip n N).child1 u4 (u4 + v4))
      (hR : Rt = (postStrip n N).child2 (u4 + 1 + v5) v5)
      (hv6h : u4 + v4 ≤ (postStrip n N).h)
      (hu7w : u4 + 1 + v5 ≤ (postStrip n N).w)
      (hv5h : v5 ≤ (postStrip n N).h)
      (hCover : ∀ u ∈ Finset.Icc (1 : ℕ) (postStrip n N).w,
        ∀ v ∈ Finset.Icc (1 : ℕ) (postStrip n N).h,
          (postStrip n N).H u v ≤ (n : ℤ) →
            (u ≤ u4 ∧ u + v ≤ (postStrip n N).h) ∨
              (u4 < u ∧ v ≤ v5 ∧ u + v ≤ (postStrip n N).w))
      (hPolyLeft : ∀ u ∈ Finset.Icc (1 : ℕ) u4,
        ∀ v ∈ Finset.Icc (1 : ℕ) (u4 + v4 - u),
          (postStrip n N).H u v ≤ (n : ℤ))
      (hPolyRight : ∀ v ∈ Finset.Icc (1 : ℕ) v5,
        ∀ u ∈ Finset.Icc (u4 + 1) (u4 + 1 + v5 - v),
          (postStrip n N).H u v ≤ (n : ℤ))
      (hLc : mIdx L ≤ P → TruncCert n C P fuel L)
      (hRc : mIdx Rt ≤ P → TruncCert n C P fuel Rt) :
      TruncCert n C P (fuel + 1) N

/-- **Exactness of the truncated run.** -/
theorem truncRun_exact (F : ℤ → R) (n C P : ℕ) :
    ∀ (fuel : ℕ) (N : Node), TruncCert n C P fuel N →
      nodeWeightSum F n N =
        (truncRun F n C P fuel N).1 +
          ((truncRun F n C P fuel N).2.map (nodeWeightSum F n)).sum := by
  intro fuel
  induction fuel with
  | zero =>
      intro N h
      cases h
  | succ fuel ih =>
      intro N h
      cases h with
      | leaf hok hstep =>
          obtain ⟨k, w, hs⟩ := hstep
          rw [nodeWeightSum_eq_strip_add_postStrip F n N hok]
          simp [truncRun, hs]
      | branch L Rt u4 v4 v5 hok hstep hu4 hv4 hv5 hL hR hv6h hu7w hv5h
          hCover hPolyLeft hPolyRight hLc hRc =>
          obtain ⟨k, hs⟩ := hstep
          have child : ∀ M : Node, (mIdx M ≤ P → TruncCert n C P fuel M) →
              nodeWeightSum F n M =
                (if mIdx M ≤ P then truncRun F n C P fuel M
                  else (0, [M])).1 +
                ((if mIdx M ≤ P then truncRun F n C P fuel M
                  else (0, [M])).2.map (nodeWeightSum F n)).sum := by
            intro M hM
            by_cases hm : mIdx M ≤ P
            · simp only [if_pos hm]
              exact ih M (hM hm)
            · simp [if_neg hm]
          have hb := nodeWeightSum_branch F n (postStrip n N) u4 v4 v5
            hv6h hu7w hv5h hCover hPolyLeft hPolyRight
          rw [← hL, ← hR] at hb
          rw [nodeWeightSum_eq_strip_add_postStrip F n N hok, hb,
            child L hLc, child Rt hRc]
          simp only [truncRun, hs, hu4, hv4, hv5, List.map_append,
            List.sum_append]
          abel

/-- Every recorded node was cut for the stated reason. -/
theorem truncRun_cut_mIdx (F : ℤ → R) (n C P : ℕ) :
    ∀ (fuel : ℕ) (N : Node), ∀ M ∈ (truncRun F n C P fuel N).2, P < mIdx M := by
  intro fuel
  induction fuel with
  | zero =>
      intro N M hM
      simp [truncRun] at hM
  | succ fuel ih =>
      intro N M hM
      have child : ∀ K : Node,
          M ∈ (if mIdx K ≤ P then truncRun F n C P fuel K
            else (0, [K])).2 → P < mIdx M := by
        intro K hK
        by_cases hm : mIdx K ≤ P
        · rw [if_pos hm] at hK
          exact ih K M hK
        · rw [if_neg hm] at hK
          have e : M = K := List.mem_singleton.mp hK
          rw [e]
          omega
      cases hs : step n C N with
      | leaf k w => simp [truncRun, hs] at hM
      | branch k L Rt =>
          simp only [truncRun, hs, List.mem_append] at hM
          rcases hM with h | h
          · exact child L h
          · exact child Rt h

end Paired
end DirichletDivisor
