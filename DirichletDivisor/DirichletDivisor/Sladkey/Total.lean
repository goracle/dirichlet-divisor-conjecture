import DirichletDivisor.Sladkey.Fold

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: total work = fallback work + O(#leaves)

Structural (control-flow only) part of the total-work bound; the count of non-fallback leaves
(the span budget of the research note, §5) stays a hypothesis.

* `stubs`              : number of fuel-exhaustion points of `run` (zero for sufficient fuel).
* `run_nodes_stubs`    : `nodes + 1 = 2 · leaves + stubs`   (full binary tree).
* `run_work_le`        : `work ≤ (1 + C) · nodes + runFb`   (empty ≤ 2, terminal ≤ 1 + C, branch = 1).
* `total_work_sum_bound` : `∑ work ≤ 2(1+C) · Lb + Ub` from a leaf-count bound `Lb` and the
  fallback bound `Ub`.
-/

namespace DirichletDivisor
namespace Sladkey

def stubs (n C : ℕ) : ℕ → Node → ℕ
  | 0, _ => 1
  | fuel + 1, N =>
    match step n C N with
    | .leaf _ _ => 0
    | .branch _ L R => stubs n C fuel L + stubs n C fuel R

theorem stepCore_leaf_work (n C : ℕ) (N2 : Node) (k : LeafKind) (w : ℕ)
    (h : stepCore n C N2 = .leaf k w) (hk : k.isFallback = false) : w ≤ 1 + C := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> cases h <;> first | omega | (simp [LeafKind.isFallback] at hk)

theorem stepCore_branch_work (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) : w = 1 := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  rfl

theorem step_leaf_work (n C : ℕ) (hC : 1 ≤ C) (N : Node) (k : LeafKind) (w : ℕ)
    (h : step n C N = .leaf k w) (hk : k.isFallback = false) : w ≤ 1 + C := by
  unfold step at h
  split_ifs at h <;> first | (cases h; omega) | exact stepCore_leaf_work n C _ k w h hk

theorem step_branch_work (n C : ℕ) (N L R : Node) (w : ℕ)
    (h : step n C N = .branch w L R) : w = 1 := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  exact stepCore_branch_work n C _ L R w h

theorem run_nodes_stubs (n C : ℕ) : ∀ (fuel : ℕ) (N : Node),
    (run n C fuel N).nodes + 1 = 2 * (run n C fuel N).leaves + stubs n C fuel N := by
  intro fuel
  induction fuel with
  | zero => intro N; show 0 + 1 = 2 * 0 + 1; rfl
  | succ f ih =>
    intro N
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rw [run_succ_leaf n C f N k w hs]
      simp [stubs, hs]
    · rw [run_succ_branch n C f N L R w hs]
      have h1 := ih L
      have h2 := ih R
      simp only [stubs, hs, Tally.add_nodes, Tally.add_leaves]
      show 1 + (run n C f L).nodes + (run n C f R).nodes + 1 =
        2 * (0 + (run n C f L).leaves + (run n C f R).leaves) + (stubs n C f L + stubs n C f R)
      omega

theorem run_work_le (n C : ℕ) (hC : 1 ≤ C) : ∀ (fuel : ℕ) (N : Node),
    (run n C fuel N).work ≤ (1 + C) * (run n C fuel N).nodes + runFb n C fuel N := by
  intro fuel
  induction fuel with
  | zero => intro N; simp [runFb]
  | succ f ih =>
    intro N
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rw [run_succ_leaf n C f N k w hs]
      rcases k with _ | _ | r
      · have hw := step_leaf_work n C hC N .empty w hs (by simp [LeafKind.isFallback])
        simp [runFb, hs]
        omega
      · have hw := step_leaf_work n C hC N .terminal w hs (by simp [LeafKind.isFallback])
        simp [runFb, hs]
        omega
      · simp [runFb, hs]
    · have hw1 := step_branch_work n C N L R w hs
      subst hw1
      rw [run_succ_branch n C f N L R 1 hs]
      have h1 := ih L
      have h2 := ih R
      simp only [runFb, hs, Tally.add_work, Tally.add_nodes]
      show 1 + (run n C f L).work + (run n C f R).work ≤
        (1 + C) * (1 + (run n C f L).nodes + (run n C f R).nodes) + (runFb n C f L + runFb n C f R)
      nlinarith [h1, h2]

/-- With sufficient fuel, work is at most `2(1+C)·leaves + runFb`. -/
theorem run_work_le_leaves (n C : ℕ) (hC : 1 ≤ C) (fuel : ℕ) (N : Node)
    (hst : stubs n C fuel N = 0) :
    (run n C fuel N).work ≤ 2 * (1 + C) * (run n C fuel N).leaves + runFb n C fuel N := by
  have h1 := run_work_le n C hC fuel N
  have h2 := run_nodes_stubs n C fuel N
  rw [hst] at h2
  have h3 : (run n C fuel N).nodes ≤ 2 * (run n C fuel N).leaves := by omega
  have h4 := Nat.mul_le_mul_left (1 + C) h3
  nlinarith [h1, h4]

/-- **Total work**: from a bound `Lb` on the total number of leaves and the fallback bound `Ub`. -/
theorem total_work_sum_bound (n C : ℕ) (hC : 1 ≤ C) (root : ℕ → Node) (rs : Finset ℕ) (F : ℕ)
    (hst : ∀ s ∈ rs, stubs n C F (root s) = 0) (Lb Ub : ℝ)
    (hL : (∑ s ∈ rs, ((run n C F (root s)).leaves : ℝ)) ≤ Lb)
    (hfb : (∑ s ∈ rs, (runFb n C F (root s) : ℝ)) ≤ Ub) :
    (∑ s ∈ rs, ((run n C F (root s)).work : ℝ)) ≤ 2 * (1 + (C : ℝ)) * Lb + Ub := by
  have hpt : ∀ s ∈ rs, ((run n C F (root s)).work : ℝ) ≤
      2 * (1 + (C : ℝ)) * ((run n C F (root s)).leaves : ℝ) + (runFb n C F (root s) : ℝ) := by
    intro s hs
    exact_mod_cast run_work_le_leaves n C hC F (root s) (hst s hs)
  calc (∑ s ∈ rs, ((run n C F (root s)).work : ℝ))
      ≤ ∑ s ∈ rs, (2 * (1 + (C : ℝ)) * ((run n C F (root s)).leaves : ℝ) +
          (runFb n C F (root s) : ℝ)) := Finset.sum_le_sum hpt
    _ = 2 * (1 + (C : ℝ)) * (∑ s ∈ rs, ((run n C F (root s)).leaves : ℝ)) +
          ∑ s ∈ rs, (runFb n C F (root s) : ℝ) := by
        rw [Finset.sum_add_distrib, Finset.mul_sum]
    _ ≤ 2 * (1 + (C : ℝ)) * Lb + Ub := by
        have : (0 : ℝ) ≤ 2 * (1 + (C : ℝ)) := by positivity
        nlinarith [mul_le_mul_of_nonneg_left hL this]

end Sladkey
end DirichletDivisor
