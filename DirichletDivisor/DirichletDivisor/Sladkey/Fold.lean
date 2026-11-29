import DirichletDivisor.Sladkey.Tree

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: folding the fallback cost over `run`

* `fbP n C fuel N`  : paths (relative to `N`) of the fallback leaves of the fuel-`fuel` tree.
* `runFb n C fuel N`: total work charged to fallback leaves (same recursion as `run`).
* `runFb_eq`        : `runFb` is the sum of `nodeWork` over `fbP`.
* `run_fallback_bound` : `∑_s runFb ≤ 9.6/(c√7) · t · (1 + ln n/6)` over a finite set of roots.
-/

namespace DirichletDivisor
namespace Sladkey

def fbP (n C : ℕ) : ℕ → Node → List (List Bool)
  | 0, _ => []
  | fuel + 1, N =>
    match step n C N with
    | .leaf (.fallback _) _ => [[]]
    | .leaf _ _ => []
    | .branch _ L R =>
      (fbP n C fuel L).map (List.cons false) ++ (fbP n C fuel R).map (List.cons true)

def runFb (n C : ℕ) : ℕ → Node → ℕ
  | 0, _ => 0
  | fuel + 1, N =>
    match step n C N with
    | .leaf (.fallback _) w => w
    | .leaf _ _ => 0
    | .branch _ L R => runFb n C fuel L + runFb n C fuel R

/-- Work at the node reached from `N` by `l`. -/
def wk (n C : ℕ) (N : Node) (l : List Bool) : ℕ :=
  match pathNode n C N l with
  | some M => leafWork (step n C M)
  | none => 0

theorem nodeWork_eq (n C : ℕ) (root : ℕ → Node) (x : ℕ × List Bool) :
    nodeWork n C root x = wk n C (root x.1) x.2 := rfl

theorem fbP_mem (n C : ℕ) : ∀ (fuel : ℕ) (N : Node) (l : List Bool), l ∈ fbP n C fuel N →
    ∃ M r w, pathNode n C N l = some M ∧ step n C M = .leaf (.fallback r) w := by
  intro fuel
  induction fuel with
  | zero => intro N l h; simp [fbP] at h
  | succ f ih =>
    intro N l h
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rcases k with _ | _ | r
      · simp [fbP, hs] at h
      · simp [fbP, hs] at h
      · simp [fbP, hs] at h
        subst h
        exact ⟨N, r, w, pathNode_nil n C N, hs⟩
    · simp only [fbP, hs, List.mem_append, List.mem_map] at h
      rcases h with ⟨l', hl', rfl⟩ | ⟨l', hl', rfl⟩
      · obtain ⟨M, r, w', h1, h2⟩ := ih L l' hl'
        refine ⟨M, r, w', ?_, h2⟩
        rw [pathNode_cons_branch n C N L R false l' w hs]
        exact h1
      · obtain ⟨M, r, w', h1, h2⟩ := ih R l' hl'
        refine ⟨M, r, w', ?_, h2⟩
        rw [pathNode_cons_branch n C N L R true l' w hs]
        exact h1

theorem fbP_nodup (n C : ℕ) : ∀ (fuel : ℕ) (N : Node), (fbP n C fuel N).Nodup := by
  intro fuel
  induction fuel with
  | zero => intro N; simp [fbP]
  | succ f ih =>
    intro N
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rcases k with _ | _ | r <;> simp [fbP, hs]
    · simp only [fbP, hs]
      refine List.pairwise_append.2 ⟨?_, ?_, ?_⟩
      · exact (ih L).map (fun a b h => (List.cons.inj h).2)
      · exact (ih R).map (fun a b h => (List.cons.inj h).2)
      · intro a ha b hb
        simp only [List.mem_map] at ha hb
        obtain ⟨a', _, rfl⟩ := ha
        obtain ⟨b', _, rfl⟩ := hb
        simp

theorem runFb_eq (n C : ℕ) : ∀ (fuel : ℕ) (N : Node),
    runFb n C fuel N = ((fbP n C fuel N).map (wk n C N)).sum := by
  intro fuel
  induction fuel with
  | zero => intro N; simp [runFb, fbP]
  | succ f ih =>
    intro N
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rcases k with _ | _ | r
      · simp [runFb, fbP, hs]
      · simp [runFb, fbP, hs]
      · simp [runFb, fbP, hs, wk, pathNode_nil, leafWork]
    · have e1 : (wk n C N ∘ List.cons false) = wk n C L := by
        funext l
        simp only [Function.comp, wk]
        rw [pathNode_cons_branch n C N L R false l w hs]
        rfl
      have e2 : (wk n C N ∘ List.cons true) = wk n C R := by
        funext l
        simp only [Function.comp, wk]
        rw [pathNode_cons_branch n C N L R true l w hs]
        rfl
      simp only [runFb, fbP, hs]
      rw [List.map_append, List.sum_append, List.map_map, List.map_map, e1, e2, ih L, ih R]

/-- The finite set of fallback leaves `(s, path)` of the trees rooted at `root s`, `s ∈ rs`. -/
def fbSet (n C : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (F : ℕ) : Finset (ℕ × List Bool) :=
  rs.biUnion (fun s => (fbP n C F (root s)).toFinset.image (fun l => (s, l)))

theorem mem_fbSet (n C : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (F : ℕ) (x : ℕ × List Bool) :
    x ∈ fbSet n C root rs F ↔ x.1 ∈ rs ∧ x.2 ∈ fbP n C F (root x.1) := by
  obtain ⟨s, l⟩ := x
  simp [fbSet]

theorem sum_fbSet (n C : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (F : ℕ) :
    ∑ x ∈ fbSet n C root rs F, nodeWork n C root x = ∑ s ∈ rs, runFb n C F (root s) := by
  have hdisj : (↑rs : Set ℕ).PairwiseDisjoint
      (fun s => (fbP n C F (root s)).toFinset.image (fun l => (s, l))) := by
    intro s _ s' _ hne
    simp only [Function.onFun]
    rw [Finset.disjoint_left]
    intro x hx hx'
    simp only [Finset.mem_image, List.mem_toFinset] at hx hx'
    obtain ⟨l, _, rfl⟩ := hx
    obtain ⟨l', _, h'⟩ := hx'
    exact hne (Prod.mk.inj h').1.symm
  unfold fbSet
  rw [Finset.sum_biUnion hdisj]
  apply Finset.sum_congr rfl
  intro s _
  rw [Finset.sum_image (fun a _ b _ h => (Prod.mk.inj h).2)]
  rw [List.sum_toFinset (fun l => nodeWork n C root (s, l)) (fbP_nodup n C F (root s)),
    runFb_eq]
  rfl

/-- **Fallback cost of the whole run is `O(n^(1/3) log n)`**, given (DL) and (SL) on the
fallback leaves of the trees rooted at `root s`, `s ∈ rs`. -/
theorem run_fallback_bound (n C : ℕ) (hC : C = 10) (root : ℕ → Node) (rs : Finset ℕ) (F : ℕ)
    (hrs : ∀ s ∈ rs, 1 ≤ s)
    (Nn : ℕ) (t c : ℝ) (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (hc : 0 < c) (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn) (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hDL : ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s), c * t < ((nodeF (s, l)).D : ℝ))
    (hSL : ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s), ∀ M, pathNode n C (root s) l = some M →
      (kpost l (postStrip n M) : ℝ) < mstar n (nodeF (s, l)) + 1) :
    (∑ s ∈ rs, (runFb n C F (root s) : ℝ)) ≤
      9.6 / (c * Real.sqrt 7) * t * (1 + Real.log n / 6) := by
  have hmem := mem_fbSet n C root rs F
  have hmain := fallback_run_bound n C hC root (fbSet n C root rs F)
    (fun x hx => hrs x.1 ((hmem x).1 hx).1)
    (fun x hx => fbP_mem n C F (root x.1) x.2 ((hmem x).1 hx).2)
    Nn t c hn ht hc hN hNn hNn2
    (fun x hx => hDL x.1 ((hmem x).1 hx).1 x.2 ((hmem x).1 hx).2)
    (fun x hx => hSL x.1 ((hmem x).1 hx).1 x.2 ((hmem x).1 hx).2)
  have hcast : (∑ x ∈ fbSet n C root rs F, (nodeWork n C root x : ℝ)) =
      ∑ s ∈ rs, (runFb n C F (root s) : ℝ) := by
    exact_mod_cast sum_fbSet n C root rs F
  rw [← hcast]
  exact hmain

end Sladkey
end DirichletDivisor
