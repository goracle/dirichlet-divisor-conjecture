import DirichletDivisor.Sladkey.SurvAssemble

set_option linter.style.whitespace false

/-!
# Sladkey: per-node inputs ⇒ "the step at `M` is a branch"

This is the interface between the spine induction and `surv_of_branch`.
`branch_of_inputs_left` / `branch_of_inputs_right` take the facts that the spine induction must
supply at a path node `M` (all stated on `postStrip n M`, except the size bound on `M.F.D`) and
return `∃ w L R, step n C M = .branch w L R`, i.e. exactly the `hbr` shape of `surv_of_branch`.

Inputs still to be produced by the induction (not proved here):
* `OffInv n (postStrip n M)`, `0 < p`, `0 < q`, side (`p < q` left child / `q < p` right child or root);
* `eps1 ≤ 15/2`, `eps2 ≤ 15/2` after `postStrip` (Props 5, 6);
* `C < w`, `C < h` after `postStrip` (non-terminal, `Prop6Min`);
* `g`/`g_w` lower bounds (`-1 < gwOf`, `-3 - j < gOf` left; `-2 < gOf`, `-2 - j < gwOf` right).
-/

namespace DirichletDivisor
namespace Sladkey

theorem branch_of_inputs_left (n C : ℕ) (M : Node) (t c : ℝ)
    (hI : OffInv n (postStrip n M))
    (hp : 0 < (postStrip n M).F.p) (hq : 0 < (postStrip n M).F.q)
    (hpq : (postStrip n M).F.p < (postStrip n M).F.q) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000) (hD : (M.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n (postStrip n M) ≤ 15 / 2) (he2 : eps2 n (postStrip n M) ≤ 15 / 2)
    (hwC : C < (postStrip n M).w) (hhC : C < (postStrip n M).h)
    (hgw : -1 < gwOf n (postStrip n M))
    (j mh : ℝ) (hj : 40 * j ≤ mh) (hmh40 : 40 < mh)
    (hmh : mh * (((postStrip n M).F.K : ℝ) +
      Real.sqrt (((postStrip n M).F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / ((postStrip n M).F.p : ℝ)))
    (hg : -3 - j < gOf n (postStrip n M)) :
    ∃ (w : ℕ) (L R : Node), step n C M = .branch w L R := by
  have hw : 0 < (postStrip n M).w := by omega
  have hh : 0 < (postStrip n M).h := by omega
  rw [step_eq_stepCore n C M hw hh]
  refine stepCore_branch_left n C (postStrip n M) t c hI hp hq hpq ht ht3 hc ?_ he1 he2 hwC hhC
    hgw j mh hj hmh40 hmh hg
  rw [postStrip_F]
  exact hD

theorem branch_of_inputs_right (n C : ℕ) (M : Node) (t c : ℝ)
    (hI : OffInv n (postStrip n M))
    (hp : 0 < (postStrip n M).F.p) (hq : 0 < (postStrip n M).F.q)
    (hqp : (postStrip n M).F.q < (postStrip n M).F.p) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000) (hD : (M.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n (postStrip n M) ≤ 15 / 2) (he2 : eps2 n (postStrip n M) ≤ 15 / 2)
    (hwC : C < (postStrip n M).w) (hhC : C < (postStrip n M).h)
    (hg : -2 < gOf n (postStrip n M))
    (j mw : ℝ) (hj : 40 * j ≤ mw) (hmw40 : 40 < mw)
    (hmw : mw * (((postStrip n M).F.K : ℝ) +
      Real.sqrt (((postStrip n M).F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / ((postStrip n M).F.q : ℝ)))
    (hgw : -2 - j < gwOf n (postStrip n M)) :
    ∃ (w : ℕ) (L R : Node), step n C M = .branch w L R := by
  have hw : 0 < (postStrip n M).w := by omega
  have hh : 0 < (postStrip n M).h := by omega
  rw [step_eq_stepCore n C M hw hh]
  refine stepCore_branch_right n C (postStrip n M) t c hI hp hq hqp ht ht3 hc ?_ he1 he2 hwC hhC
    hg j mw hj hmw40 hmw hgw
  rw [postStrip_F]
  exact hD


theorem branch_of_inputs_left_wide (n C : ℕ) (M : Node) (t c : ℝ)
    (hI : OffInv n (postStrip n M))
    (hp : 0 < (postStrip n M).F.p) (hq : 0 < (postStrip n M).F.q)
    (hpq : (postStrip n M).F.p < (postStrip n M).F.q) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 4000) (hD : (M.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n (postStrip n M) ≤ 15 / 2) (he2 : eps2 n (postStrip n M) ≤ 15 / 2)
    (hwC : C < (postStrip n M).w) (hhC : C < (postStrip n M).h)
    (hgw : -1 < gwOf n (postStrip n M))
    (j mh : ℝ) (hj : 40 * j ≤ mh) (hmh40 : 40 < mh)
    (hmh : mh * (((postStrip n M).F.K : ℝ) +
      Real.sqrt (((postStrip n M).F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / ((postStrip n M).F.p : ℝ)))
    (hg : -3 - j < gOf n (postStrip n M)) :
    ∃ (w : ℕ) (L R : Node), step n C M = .branch w L R := by
  have hw : 0 < (postStrip n M).w := by omega
  have hh : 0 < (postStrip n M).h := by omega
  rw [step_eq_stepCore n C M hw hh]
  refine stepCore_branch_left_wide n C (postStrip n M) t c hI hp hq hpq ht ht3 hc ?_ he1 he2 hwC hhC
    hgw j mh hj hmh40 hmh hg
  rw [postStrip_F]
  exact hD

theorem branch_of_inputs_right_wide (n C : ℕ) (M : Node) (t c : ℝ)
    (hI : OffInv n (postStrip n M))
    (hp : 0 < (postStrip n M).F.p) (hq : 0 < (postStrip n M).F.q)
    (hqp : (postStrip n M).F.q < (postStrip n M).F.p) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 4000) (hD : (M.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n (postStrip n M) ≤ 15 / 2) (he2 : eps2 n (postStrip n M) ≤ 15 / 2)
    (hwC : C < (postStrip n M).w) (hhC : C < (postStrip n M).h)
    (hg : -2 < gOf n (postStrip n M))
    (j mw : ℝ) (hj : 40 * j ≤ mw) (hmw40 : 40 < mw)
    (hmw : mw * (((postStrip n M).F.K : ℝ) +
      Real.sqrt (((postStrip n M).F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / ((postStrip n M).F.q : ℝ)))
    (hgw : -2 - j < gwOf n (postStrip n M)) :
    ∃ (w : ℕ) (L R : Node), step n C M = .branch w L R := by
  have hw : 0 < (postStrip n M).w := by omega
  have hh : 0 < (postStrip n M).h := by omega
  rw [step_eq_stepCore n C M hw hh]
  refine stepCore_branch_right_wide n C (postStrip n M) t c hI hp hq hqp ht ht3 hc ?_ he1 he2 hwC hhC
    hg j mw hj hmw40 hmw hgw
  rw [postStrip_F]
  exact hD

end Sladkey
end DirichletDivisor
