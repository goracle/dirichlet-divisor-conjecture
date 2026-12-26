import DirichletDivisor.HigherSplineResidual

set_option linter.style.whitespace false

namespace DirichletDivisor

open Sladkey Paired

/-! ## Coupling `Φ` and `q` on a common cell family

The cut list of the truncated recursion does not depend on the weight.  So one
geometry serves every weight, and on it `Φ - q` is the unsmoothed ramp, cell by
cell.  See §7 of `notes/old_notes/4-15_cellwise_cutoff_transfer.md`. -/

theorem truncRun_snd_indep {R S : Type*} [AddCommMonoid R] [AddCommMonoid S]
    (F : ℤ → R) (G : ℤ → S) (n C P : ℕ) :
    ∀ (fuel : ℕ) (N : Node),
      (truncRun F n C P fuel N).2 = (truncRun G n C P fuel N).2 := by
  intro fuel
  induction fuel with
  | zero =>
      intro N
      rfl
  | succ fuel ih =>
      intro N
      cases hs : step n C N with
      | leaf k w => simp [truncRun, hs]
      | branch k L Rt =>
          have key : ∀ M : Node,
              (if mIdx M ≤ P then truncRun F n C P fuel M else (0, [M])).2 =
                (if mIdx M ≤ P then truncRun G n C P fuel M else (0, [M])).2 := by
            intro M
            by_cases hm : mIdx M ≤ P
            · rw [if_pos hm, if_pos hm]
              exact ih M
            · rw [if_neg hm, if_neg hm]
          simp only [truncRun, hs]
          rw [key L, key Rt]

theorem truncRoots_snd_indep {R : Type*} [AddCommGroup R]
    (F G : ℤ → R) (n C P fuel : ℕ) (roots : List Node) :
    (truncRoots F n C P fuel roots).2 = (truncRoots G n C P fuel roots).2 := by
  induction roots with
  | nil => rfl
  | cons N rest ih =>
      simp only [truncRoots]
      rw [truncRun_snd_indep F G n C P fuel N, ih]

theorem list_sum_nodeWeightSum_sub {R : Type*} [AddCommGroup R]
    (F G : ℤ → R) (n : ℕ) (l : List Node) :
    (l.map (nodeWeightSum (fun z => F z - G z) n)).sum =
      (l.map (nodeWeightSum F n)).sum - (l.map (nodeWeightSum G n)).sum := by
  induction l with
  | nil => simp
  | cons N rest ih =>
      have h : nodeWeightSum (fun z => F z - G z) n N =
          nodeWeightSum F n N - nodeWeightSum G n N := by
        unfold nodeWeightSum
        rw [Finset.sum_sub_distrib]
      simp only [List.map_cons, List.sum_cons]
      rw [h, ih]
      abel

/-- On one geometry the cut residual is linear in the weight. -/
theorem cut_residual_sub {R : Type*} [AddCommGroup R]
    (F G : ℤ → R) (n C P fuel : ℕ) (roots : List Node) :
    ((truncRoots (fun z => F z - G z) n C P fuel roots).2.map
        (nodeWeightSum (fun z => F z - G z) n)).sum =
      ((truncRoots F n C P fuel roots).2.map (nodeWeightSum F n)).sum -
        ((truncRoots G n C P fuel roots).2.map (nodeWeightSum G n)).sum := by
  rw [truncRoots_snd_indep (fun z => F z - G z) F, truncRoots_snd_indep G F,
    list_sum_nodeWeightSum_sub]

/-- **Coupled spline residual.**  High part of `Φ` minus high part of `q` is the high part
of the unsmoothed ramp `(T - xy)_+`.  The spline parameters drop out. -/
theorem spline_coupled_cut_residual (s h T n C P fuel : ℕ) (roots : List Node) :
    ((truncRoots (splineWeight s h T) n C P fuel roots).2.map
        (nodeWeightSum (splineWeight s h T) n)).sum -
      ((truncRoots (fun z : ℤ => higherSplineCorrection s h ((T : ℚ) - (z : ℚ)))
          n C P fuel roots).2.map
        (nodeWeightSum
          (fun z : ℤ => higherSplineCorrection s h ((T : ℚ) - (z : ℚ))) n)).sum =
      ((truncRoots (fun z : ℤ => max ((T : ℚ) - (z : ℚ)) 0) n C P fuel roots).2.map
        (nodeWeightSum (fun z : ℤ => max ((T : ℚ) - (z : ℚ)) 0) n)).sum := by
  have e : (fun z : ℤ => max ((T : ℚ) - (z : ℚ)) 0) =
      (fun z : ℤ => splineWeight s h T z -
        higherSplineCorrection s h ((T : ℚ) - (z : ℚ))) := by
    funext z
    unfold splineWeight higherSplineCorrection
    ring
  rw [e]
  exact (cut_residual_sub (splineWeight s h T)
    (fun z : ℤ => higherSplineCorrection s h ((T : ℚ) - (z : ℚ)))
    n C P fuel roots).symm

end DirichletDivisor
