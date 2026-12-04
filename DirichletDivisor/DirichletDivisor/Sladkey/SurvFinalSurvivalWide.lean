import DirichletDivisor.Sladkey.SurvFinal
import DirichletDivisor.Sladkey.SurvCtxWideG
import DirichletDivisor.Sladkey.SurvRootSurvivalWide
import DirichletDivisor.Sladkey.SurvLeftEntrySurvivalWide
import DirichletDivisor.Sladkey.SurvRightEntrySurvivalWide

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- Root-family branch certificate in the full t/4000 survival window. -/
theorem hbr_of_roots_survival_wide
    (n C : ℕ) (hC : C = 10) (root : ℕ → Node) (rs : Finset ℕ)
    (hn6 : ∀ s ∈ rs, 1000000 ≤ n)
    (hRD : ∀ s ∈ rs, RootDataWide n (root s))
    (t c : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc : c ≤ 1 / 3700) :
    ∀ s ∈ rs, ∀ (l : List Bool) (M : Node),
      pathNode n C (root s) l = some M →
      ((M.F.m : ℝ) ≤ c * t ∧ (M.F.D : ℝ) ≤ 9 * (c * t)) →
      ∃ (w : ℕ) (L R : Node), step n C M = .branch w L R := by
  intro s hs l
  have hn6s := hn6 s hs
  have hn : 0 < n := by omega
  induction l using List.reverseRecOn with
  | nil =>
      intro M hM hsm
      rw [pathNode_nil] at hM
      cases hM
      have hDEnd : ((root s).F.D : ℝ) ≤ 9 * c * t := by
        rw [mul_assoc]
        exact hsm.2
      exact root_branch_survival_wide n C hC hn (root s) (hRD s hs)
        t c ht ht3 hc hsm.1 hDEnd
  | append_singleton l' x _ =>
      intro M hM hsm
      obtain ⟨hI, hp, hq, hD, hL0, hR0, hLx, hRx⟩ :=
        path_ctxG_wide n C hC (root s) (hRD s hs) (l' ++ [x]) M hM
      have hDEnd : (M.F.D : ℝ) ≤ 9 * c * t := by
        rw [mul_assoc]
        exact hsm.2
      cases x
      · exact left_branch_of_lctxWideG_survival_wide n C hC hn6s M
          (hLx l' rfl) t c ht ht4000 ht3 hc0 hc hsm.1 hDEnd
      · exact right_branch_of_rctxWideG_survival_wide n C hC hn6s M
          (hRx l' rfl) t c ht ht4000 ht3 hc0 hc hsm.1 hDEnd

/-- The determinant lower bound from wide root data and the t/4000
branch certificate. -/
theorem hDL_of_roots_survival_wide
    (n C : ℕ) (hC : C = 10) (root : ℕ → Node)
    (hroot : ∀ s, (root s).F = rootS s)
    (rs : Finset ℕ) (F : ℕ)
    (hn6 : ∀ s ∈ rs, 1000000 ≤ n)
    (hRD : ∀ s ∈ rs, RootDataWide n (root s))
    (t c : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc : c ≤ 1 / 3700) :
    ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s),
      c * t < ((nodeF (s, l)).D : ℝ) :=
  hDL_of_survival n C root rs F t c
    (surv_of_branch n C root hroot rs F t c
      (hbr_of_roots_survival_wide n C hC root rs hn6 hRD
        t c ht ht4000 ht3 hc0 hc))

end Sladkey
end DirichletDivisor
