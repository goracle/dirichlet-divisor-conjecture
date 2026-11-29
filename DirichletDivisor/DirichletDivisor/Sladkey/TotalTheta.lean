import DirichletDivisor.Sladkey.Roots

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: total work is `Θ(n^(1/3) log n)` (cited-input form)

* `runFb_le_work`      : fallback work is part of the total work.
* `total_work_lower`   : hence the fallback lower bound (`fallback_theta'`) bounds total work below.
* `total_theta`        : lower bound `A t ln n ≤ ∑ work` and upper bound
  `∑ work ≤ 2(1+C) γ t (1 + ln c' + ln n / 3) + Ub`, where `Ub` is the fallback upper bound.
-/

namespace DirichletDivisor
namespace Sladkey

theorem runFb_le_work (n C : ℕ) : ∀ (fuel : ℕ) (N : Node),
    runFb n C fuel N ≤ (run n C fuel N).work := by
  intro fuel
  induction fuel with
  | zero => intro N; simp [runFb]
  | succ f ih =>
    intro N
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rw [run_succ_leaf n C f N k w hs]
      rcases k with _ | _ | r <;> simp [runFb, hs]
    · rw [run_succ_branch n C f N L R w hs]
      have h1 := ih L
      have h2 := ih R
      simp only [runFb, hs, Tally.add_work]
      show runFb n C f L + runFb n C f R ≤ w + (run n C f L).work + (run n C f R).work
      omega

theorem total_work_lower (n C F : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (B : ℝ)
    (h : B ≤ ∑ s ∈ rs, (runFb n C F (root s) : ℝ)) :
    B ≤ ∑ s ∈ rs, ((run n C F (root s)).work : ℝ) := by
  refine h.trans (Finset.sum_le_sum fun s _ => ?_)
  exact_mod_cast runFb_le_work n C F (root s)

/-- **Total work, two-sided**, from the fallback lower bound `hlow` and the upper-bound inputs. -/
theorem total_theta (n C F : ℕ) (hC : 1 ≤ C) (root : ℕ → Node) (rs : Finset ℕ) (R : ℕ)
    (hrs : rs ⊆ Finset.Icc 1 R) (t γ c' : ℝ) (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (hγ : 0 ≤ γ)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (hT : ∀ s ∈ rs, TreeMono n C F (root s))
    (hN : ∀ s ∈ rs, 0 < (root s).w ∧ 0 < (root s).h ∧ 0 < (root s).F.b1 ∧ 0 < (root s).F.b2)
    (hA : ∀ s ∈ rs, (spanX (root s) : ℝ) ^ 2 * (s : ℝ) ^ 3 ≤ 4 * γ ^ 3 * t ^ 3)
    (hst : ∀ s ∈ rs, stubs n C F (root s) = 0) (Ub A : ℝ)
    (hfb : (∑ s ∈ rs, (runFb n C F (root s) : ℝ)) ≤ Ub)
    (hlow : A * t * Real.log n ≤ ∑ s ∈ rs, (runFb n C F (root s) : ℝ)) :
    A * t * Real.log n ≤ ∑ s ∈ rs, ((run n C F (root s)).work : ℝ) ∧
    (∑ s ∈ rs, ((run n C F (root s)).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) * (γ * t * (1 + (Real.log c' + Real.log n / 3))) + Ub :=
  ⟨total_work_lower n C F root rs _ hlow,
    total_work_upper n C F hC root rs R hrs t γ c' hn ht hγ hR0 hRt hT hN hA hst Ub hfb⟩

end Sladkey
end DirichletDivisor
