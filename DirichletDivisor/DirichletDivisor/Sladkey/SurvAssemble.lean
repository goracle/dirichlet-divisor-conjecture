import DirichletDivisor.Sladkey.SurvBranch
import DirichletDivisor.Sladkey.Tree
import DirichletDivisor.Sladkey.Fold
import DirichletDivisor.Sladkey.DL
import DirichletDivisor.Sladkey.TreeSpan3Root
import DirichletDivisor.Sladkey.LeftChainG

set_option linter.style.whitespace false

/-!
# Sladkey: from the per-node survival inputs to `Surv`

* `step_eq_stepCore`        : on a node whose post-strip is non-empty, `step = stepCore ∘ postStrip`;
* `stepCore_branch_left`    : left-child case (c), (d)  ⇒ branch;
* `stepCore_branch_right`   : right-child / root case (c'), (d') ⇒ branch;
* `surv_of_branch`          : if every path node in `A` (`m ≤ ct`, `D ≤ 9ct`) is a branch, then
  `Surv` (the hypothesis of `hDL_of_survival`) holds.

What remains for `Surv` is to supply the per-node inputs (`ε₁ ≤ 15/2`, `ε₂ ≤ 15/2`, the `g`/`g_w`
ranges, `C <` sides) for every path node in `A`; that is the spine induction.
-/

namespace DirichletDivisor
namespace Sladkey

theorem step_eq_stepCore (n C : ℕ) (M : Node) (hw : 0 < (postStrip n M).w)
    (hh : 0 < (postStrip n M).h) : step n C M = stepCore n C (postStrip n M) := by
  have h1 : (postStrip n M).h = (strip1 n M).h := by
    unfold postStrip strip2
    split_ifs <;> rfl
  have h2 := postStrip_w_le n M
  have h3 := postStrip_h_le n M
  unfold step
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega)]

/-- Left child: (a), (b), (c), (d) hold, so `stepCore` is a branch. -/
theorem stepCore_branch_left (n C : ℕ) (N2 : Node) (t c : ℝ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hq : 0 < N2.F.q) (hpq : N2.F.p < N2.F.q) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000) (hD : (N2.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n N2 ≤ 15 / 2) (he2 : eps2 n N2 ≤ 15 / 2)
    (hwC : C < N2.w) (hhC : C < N2.h)
    (hgw : -1 < gwOf n N2)
    (j mh : ℝ) (hj : 40 * j ≤ mh) (hmh40 : 40 < mh)
    (hmh : mh * ((N2.F.K : ℝ) +
      Real.sqrt ((N2.F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / (N2.F.p : ℝ)))
    (hg : -3 - j < gOf n N2) :
    ∃ (w : ℕ) (L R : Node), stepCore n C N2 = .branch w L R := by
  have hD0 : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hz := zT_ge_9000 N2.F n t c hp ht ht3 hc hD
  have hu := u4_ge_one n N2 hD0 he1 hz
  refine stepCore_branch_of_surv n C N2 hwC hhC hu ?_ ?_ ?_
  · intro u h1 h2
    have hd : 4 * N2.F.p * n < (u + N2.c1) ^ 2 :=
      lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left h1 2)
    have hb := (u4Raw_bounds n N2 hD0).1
    have h2' : ((u : ℕ) : ℝ) + N2.c1 ≤ ((N2.u4Raw n : ℕ) : ℝ) + 1 := by exact_mod_cast h2
    exact v_pos_of_small n N2 t c hp hq ht ht3 hc hD he2 u hd (by linarith)
  · intro u4 v5 hu4 hv5
    exact w_gt_u7_left n N2 t c hI hp hq ht ht3 hc hD he1 hgw u4 v5 hu4 hv5
  · intro u4 v4 hu4 hv4
    exact h_gt_v6_left n N2 t c hI hp hpq ht ht3 hc hD he1 j mh hj hmh40 hmh hg u4 v4 hu4 hv4

/-- Right child or root: (a), (b), (c'), (d') hold, so `stepCore` is a branch. -/
theorem stepCore_branch_right (n C : ℕ) (N2 : Node) (t c : ℝ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hq : 0 < N2.F.q) (hqp : N2.F.q < N2.F.p) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000) (hD : (N2.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n N2 ≤ 15 / 2) (he2 : eps2 n N2 ≤ 15 / 2)
    (hwC : C < N2.w) (hhC : C < N2.h)
    (hg : -2 < gOf n N2)
    (j mw : ℝ) (hj : 40 * j ≤ mw) (hmw40 : 40 < mw)
    (hmw : mw * ((N2.F.K : ℝ) +
      Real.sqrt ((N2.F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / (N2.F.q : ℝ)))
    (hgw : -2 - j < gwOf n N2) :
    ∃ (w : ℕ) (L R : Node), stepCore n C N2 = .branch w L R := by
  have hD0 : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hz := zT_ge_9000 N2.F n t c hp ht ht3 hc hD
  have hu := u4_ge_one n N2 hD0 he1 hz
  refine stepCore_branch_of_surv n C N2 hwC hhC hu ?_ ?_ ?_
  · intro u h1 h2
    have hd : 4 * N2.F.p * n < (u + N2.c1) ^ 2 :=
      lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left h1 2)
    have hb := (u4Raw_bounds n N2 hD0).1
    have h2' : ((u : ℕ) : ℝ) + N2.c1 ≤ ((N2.u4Raw n : ℕ) : ℝ) + 1 := by exact_mod_cast h2
    exact v_pos_of_small n N2 t c hp hq ht ht3 hc hD he2 u hd (by linarith)
  · intro u4 v5 hu4 hv5
    exact w_gt_u7_right n N2 t c hI hp hq hqp ht ht3 hc hD he1 j mw hj hmw40 hmw hgw u4 v5 hu4 hv5
  · intro u4 v4 hu4 hv4
    exact h_gt_v6_right n N2 t c hI hp ht ht3 hc hD he1 hg u4 v4 hu4 hv4

/-- **`Surv` from "every small path node is a branch".** -/
theorem surv_of_branch (n C : ℕ) (root : ℕ → Node) (hroot : ∀ s, (root s).F = rootS s)
    (rs : Finset ℕ) (F : ℕ) (t c : ℝ)
    (hbr : ∀ s ∈ rs, ∀ (l : List Bool) (M : Node), pathNode n C (root s) l = some M →
      ((M.F.m : ℝ) ≤ c * t ∧ (M.F.D : ℝ) ≤ 9 * (c * t)) →
      ∃ (w : ℕ) (L R : Node), step n C M = .branch w L R) :
    ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s),
      ¬ (((nodeF (s, l)).m : ℝ) ≤ c * t ∧ ((nodeF (s, l)).D : ℝ) ≤ 9 * (c * t)) := by
  intro s hs l hl hsmall
  obtain ⟨M, r, w, hM, hstep⟩ := fbP_mem n C F (root s) l hl
  have hF : M.F = nodeF (s, l) := pathNode_nodeF n C root hroot (s, l) M hM
  rw [← hF] at hsmall
  obtain ⟨w', L, R, h⟩ := hbr s hs l M hM hsmall
  rw [hstep] at h
  cases h


theorem stepCore_branch_left_wide (n C : ℕ) (N2 : Node) (t c : ℝ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hq : 0 < N2.F.q) (hpq : N2.F.p < N2.F.q) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 4000) (hD : (N2.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n N2 ≤ 15 / 2) (he2 : eps2 n N2 ≤ 15 / 2)
    (hwC : C < N2.w) (hhC : C < N2.h)
    (hgw : -1 < gwOf n N2)
    (j mh : ℝ) (hj : 40 * j ≤ mh) (hmh40 : 40 < mh)
    (hmh : mh * ((N2.F.K : ℝ) +
      Real.sqrt ((N2.F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / (N2.F.p : ℝ)))
    (hg : -3 - j < gOf n N2) :
    ∃ (w : ℕ) (L R : Node), stepCore n C N2 = .branch w L R := by
  have hD0 : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hz := zT_ge_2000_wide N2.F n t c hp ht ht3 hc hD
  have hu := u4_ge_one_wide n N2 hD0 he1 hz
  refine stepCore_branch_of_surv n C N2 hwC hhC hu ?_ ?_ ?_
  · intro u h1 h2
    have hd : 4 * N2.F.p * n < (u + N2.c1) ^ 2 :=
      lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left h1 2)
    have hb := (u4Raw_bounds n N2 hD0).1
    have h2' : ((u : ℕ) : ℝ) + N2.c1 ≤ ((N2.u4Raw n : ℕ) : ℝ) + 1 := by exact_mod_cast h2
    exact v_pos_of_small_wide n N2 t c hp hq ht ht3 hc hD he2 u hd (by linarith)
  · intro u4 v5 hu4 hv5
    exact w_gt_u7_left_wide n N2 t c hI hp hq ht ht3 hc hD he1 hgw u4 v5 hu4 hv5
  · intro u4 v4 hu4 hv4
    exact h_gt_v6_left_wide n N2 t c hI hp hpq ht ht3 hc hD he1 j mh hj hmh40 hmh hg u4 v4 hu4 hv4

/-- Right child or root: (a), (b), (c'), (d') hold, so `stepCore` is a branch. -/

theorem stepCore_branch_right_wide (n C : ℕ) (N2 : Node) (t c : ℝ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hq : 0 < N2.F.q) (hqp : N2.F.q < N2.F.p) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 4000) (hD : (N2.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n N2 ≤ 15 / 2) (he2 : eps2 n N2 ≤ 15 / 2)
    (hwC : C < N2.w) (hhC : C < N2.h)
    (hg : -2 < gOf n N2)
    (j mw : ℝ) (hj : 40 * j ≤ mw) (hmw40 : 40 < mw)
    (hmw : mw * ((N2.F.K : ℝ) +
      Real.sqrt ((N2.F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / (N2.F.q : ℝ)))
    (hgw : -2 - j < gwOf n N2) :
    ∃ (w : ℕ) (L R : Node), stepCore n C N2 = .branch w L R := by
  have hD0 : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hz := zT_ge_2000_wide N2.F n t c hp ht ht3 hc hD
  have hu := u4_ge_one_wide n N2 hD0 he1 hz
  refine stepCore_branch_of_surv n C N2 hwC hhC hu ?_ ?_ ?_
  · intro u h1 h2
    have hd : 4 * N2.F.p * n < (u + N2.c1) ^ 2 :=
      lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left h1 2)
    have hb := (u4Raw_bounds n N2 hD0).1
    have h2' : ((u : ℕ) : ℝ) + N2.c1 ≤ ((N2.u4Raw n : ℕ) : ℝ) + 1 := by exact_mod_cast h2
    exact v_pos_of_small_wide n N2 t c hp hq ht ht3 hc hD he2 u hd (by linarith)
  · intro u4 v5 hu4 hv5
    exact w_gt_u7_right_wide n N2 t c hI hp hq hqp ht ht3 hc hD he1 j mw hj hmw40 hmw hgw u4 v5 hu4 hv5
  · intro u4 v4 hu4 hv4
    exact h_gt_v6_right_wide n N2 t c hI hp ht ht3 hc hD he1 hg u4 v4 hu4 hv4

/-- **`Surv` from "every small path node is a branch".** -/

end Sladkey
end DirichletDivisor
