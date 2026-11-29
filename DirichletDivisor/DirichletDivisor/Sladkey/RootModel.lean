import DirichletDivisor.Sladkey.TotalTheta

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: the root family, positivity, and fuel sufficiency

The Python top level calls `SR(w, h, a1, 1, c5, a2, 1, c2)` with `a1 = a2 + 1`, so the root with
index `s = a2` is `mkRoot s w h c1 c2` with Farey pair `rootS s = ((s+1,1),(s,1))`.

* `mkRoot`, `PosNode`        : the root node; denominators are `1`, so only `w, h > 0` is needed.
* `spanX_mkRoot`             : `spanX = w + h`.
* `stubs_zero`               : with `TreeMono`, fuel `≥ spanX N` has no stubs (every branch loses
  at least `b₂ ≥ 1` of span, and a positive node has span `≥ 2`).
* `sum_work_filter`          : roots with `w = 0` or `h = 0` have work `0`, so can be dropped.
* `total_work_upper_roots`   : `total_work_upper` stated for the concrete root family.
-/

namespace DirichletDivisor
namespace Sladkey

def mkRoot (s w h c1 c2 : ℕ) : Node := ⟨w, h, c1, c2, rootS s⟩

def PosNode (N : Node) : Prop := 0 < N.w ∧ 0 < N.h ∧ 0 < N.F.b1 ∧ 0 < N.F.b2

theorem mkRoot_F (s w h c1 c2 : ℕ) : (mkRoot s w h c1 c2).F = rootS s := rfl

theorem posNode_mkRoot (s w h c1 c2 : ℕ) (hw : 0 < w) (hh : 0 < h) :
    PosNode (mkRoot s w h c1 c2) := ⟨hw, hh, Nat.one_pos, Nat.one_pos⟩

theorem spanX_mkRoot (s w h c1 c2 : ℕ) : spanX (mkRoot s w h c1 c2) = w + h := by
  simp [spanX, mkRoot, rootS]

theorem spanX_ge_two (N : Node) (hp : PosNode N) : 2 ≤ spanX N := by
  obtain ⟨hw, hh, hb1, hb2⟩ := hp
  unfold spanX
  nlinarith [Nat.mul_pos hb2 hw, Nat.mul_pos hb1 hh]

theorem posNode_children (n C : ℕ) (N L R : Node) (w : ℕ) (hs : step n C N = .branch w L R)
    (hp : PosNode N) : PosNode L ∧ PosNode R := by
  obtain ⟨pL1, pL2, pR1, pR2⟩ := step_branch_pos n C N L R w hs
  obtain ⟨e1, e2, e3, e4⟩ := step_branch_b n C N L R w hs
  obtain ⟨_, _, hb1, hb2⟩ := hp
  exact ⟨⟨pL1, pL2, by omega, by omega⟩, ⟨pR1, pR2, by omega, by omega⟩⟩

/-- **Fuel sufficiency**: with fuel at least the root span, the tree has no stubs. -/
theorem stubs_zero (n C : ℕ) : ∀ (fuel : ℕ) (N : Node), TreeMono n C fuel N → PosNode N →
    spanX N ≤ fuel → stubs n C fuel N = 0 := by
  intro fuel
  induction fuel with
  | zero =>
    intro N _ hp hs
    have := spanX_ge_two N hp
    omega
  | succ f ih =>
    intro N hT hp hs
    rcases hs' : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · simp [stubs, hs']
    · simp only [TreeMono, hs'] at hT
      obtain ⟨hm, hL, hR⟩ := hT
      have hsp := step_span n C N L R w hs' hm
      have hb2 := farey_b2_pos N.F
      obtain ⟨hpL, hpR⟩ := posNode_children n C N L R w hs' hp
      have a1 : stubs n C f L = 0 := ih L hL hpL (by omega)
      have a2 : stubs n C f R = 0 := ih R hR hpR (by omega)
      simp only [stubs, hs', a1, a2]

theorem step_empty0 (n C : ℕ) (N : Node) (h : N.w = 0 ∨ N.h = 0) :
    step n C N = .leaf .empty 0 := by
  unfold step
  rw [if_pos h]

theorem run_work_empty (n C F : ℕ) (hF : 1 ≤ F) (N : Node) (h : N.w = 0 ∨ N.h = 0) :
    (run n C F N).work = 0 := by
  obtain ⟨f, rfl⟩ : ∃ f, F = f + 1 := ⟨F - 1, by omega⟩
  rw [run_succ_leaf n C f N .empty 0 (step_empty0 n C N h)]

theorem sum_work_filter (n C F : ℕ) (hF : 1 ≤ F) (root : ℕ → Node) (rs : Finset ℕ) :
    (∑ s ∈ rs, ((run n C F (root s)).work : ℝ)) =
      ∑ s ∈ rs.filter (fun s => 0 < (root s).w ∧ 0 < (root s).h),
        ((run n C F (root s)).work : ℝ) := by
  rw [Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro s _
  split_ifs with h
  · rfl
  · have h' : (root s).w = 0 ∨ (root s).h = 0 := by omega
    rw [run_work_empty n C F hF (root s) h']
    simp

/-- **Total work upper bound for the concrete root family** `mkRoot s (W s) (H s) (C1 s) (C2 s)`:
only the root dimensions' positivity, `TreeMono`, the span input and the fuel are needed. -/
theorem total_work_upper_roots (n C F : ℕ) (hC : 1 ≤ C) (hF : 1 ≤ F)
    (W H C1 C2 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ) (hrs : rs0 ⊆ Finset.Icc 1 R)
    (t γ c' : ℝ) (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (hγ : 0 ≤ γ)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (hT : ∀ s ∈ rs0, 0 < W s → 0 < H s → TreeMono n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)))
    (hA : ∀ s ∈ rs0, 0 < W s → 0 < H s →
      ((W s : ℝ) + H s) ^ 2 * (s : ℝ) ^ 3 ≤ 4 * γ ^ 3 * t ^ 3)
    (hfuel : ∀ s ∈ rs0, 0 < W s → 0 < H s → W s + H s ≤ F) (Ub : ℝ)
    (hfb : (∑ s ∈ rs0.filter (fun s => 0 < W s ∧ 0 < H s),
      (runFb n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)) : ℝ)) ≤ Ub) :
    (∑ s ∈ rs0, ((run n C F (mkRoot s (W s) (H s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) * (γ * t * (1 + (Real.log c' + Real.log n / 3))) + Ub := by
  rw [sum_work_filter n C F hF (fun s => mkRoot s (W s) (H s) (C1 s) (C2 s)) rs0]
  have hsub : rs0.filter (fun s => 0 < (mkRoot s (W s) (H s) (C1 s) (C2 s)).w ∧
      0 < (mkRoot s (W s) (H s) (C1 s) (C2 s)).h) ⊆ Finset.Icc 1 R :=
    (Finset.filter_subset _ _).trans hrs
  have hmem : ∀ s ∈ rs0.filter (fun s => 0 < (mkRoot s (W s) (H s) (C1 s) (C2 s)).w ∧
      0 < (mkRoot s (W s) (H s) (C1 s) (C2 s)).h), s ∈ rs0 ∧ 0 < W s ∧ 0 < H s := by
    intro s hs
    rw [Finset.mem_filter] at hs
    exact ⟨hs.1, hs.2⟩
  refine total_work_upper n C F hC (fun s => mkRoot s (W s) (H s) (C1 s) (C2 s)) _ R hsub
    t γ c' hn ht hγ hR0 hRt ?_ ?_ ?_ ?_ Ub hfb
  · intro s hs
    obtain ⟨h1, h2, h3⟩ := hmem s hs
    exact hT s h1 h2 h3
  · intro s hs
    obtain ⟨h1, h2, h3⟩ := hmem s hs
    exact posNode_mkRoot s _ _ _ _ h2 h3
  · intro s hs
    obtain ⟨h1, h2, h3⟩ := hmem s hs
    rw [spanX_mkRoot]
    push_cast
    exact hA s h1 h2 h3
  · intro s hs
    obtain ⟨h1, h2, h3⟩ := hmem s hs
    refine stubs_zero n C F _ (hT s h1 h2 h3) (posNode_mkRoot s _ _ _ _ h2 h3) ?_
    rw [spanX_mkRoot]
    exact hfuel s h1 h2 h3

end Sladkey
end DirichletDivisor
