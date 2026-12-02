import DirichletDivisor.Sladkey.Basic

set_option linter.style.whitespace false

/-!
# Sladkey recursion: the local step and the cost tally

A line-by-line model of `_sr_local` / `SR` from `weighted_sladkey.py`, as a
*cost model*: we do not carry the weighted sums (their correctness is a separate
theorem), only the control flow, because the complexity statement
`O(n^(1/3) log n)` is about the shape of the recursion tree.

* `floorLinSqrt`   : exact `⌊(A − √disc)/den⌋` (Python `floor_linear_minus_sqrt`).
* `Node.H`, `Node.Vfloor`, `Node.Ufloor` : the hyperbola test and the two column/row floors.
* `step n C N`     : one node; returns a leaf (with its kind and work) or a branch with two children.
* `run n C fuel N` : the whole tree, with explicit fuel (no termination proof needed up front),
  summing a `Tally` (work, nodes, fallbacks, leaves).

Work accounting: each node costs `1`; a terminal-column / terminal-row leaf costs its axis
length; a fallback costs `min w h` (the smaller axis).  `C` is the Python `C2` (default `10`).
-/

namespace DirichletDivisor
namespace Sladkey

/-- Exact `⌊(A − √disc)/den⌋` for `den > 0` (negative `disc` is clamped to `0`;
the Python raises there, which is a separate invariant to prove). -/
def floorLinSqrt (A disc den : ℤ) : ℤ :=
  let r : ℤ := (Nat.sqrt disc.toNat : ℕ)
  let q := (A - r) / den
  let rem := (A - r) % den
  if r * r ≠ disc ∧ rem = 0 then q - 1 else q

namespace Node

/-- `t = u + c₁`. -/
def tt (N : Node) (u : ℕ) : ℤ := (u : ℤ) + N.c1
/-- `s = v + c₂`. -/
def ss (N : Node) (v : ℕ) : ℤ := (v : ℤ) + N.c2

/-- The hyperbola form `H(u,v) = (b₂ t − b₁ s)(a₁ s − a₂ t)`. -/
def H (N : Node) (u v : ℕ) : ℤ :=
  ((N.F.b2 : ℤ) * N.tt u - (N.F.b1 : ℤ) * N.ss v) *
    ((N.F.a1 : ℤ) * N.ss v - (N.F.a2 : ℤ) * N.tt u)

/-- `Vfloor`: height of the hyperbola above column `u`, relative to `c₂`. -/
def Vfloor (n : ℕ) (N : Node) (u : ℕ) : ℤ :=
  let t := N.tt u
  floorLinSqrt ((N.F.K : ℤ) * t) (t ^ 2 - 4 * (N.F.p : ℤ) * n) (2 * (N.F.p : ℤ)) - N.c2

/-- `Ufloor`: width of the hyperbola in row `v`, relative to `c₁`. -/
def Ufloor (n : ℕ) (N : Node) (v : ℕ) : ℤ :=
  let s := N.ss v
  floorLinSqrt ((N.F.K : ℤ) * s) (s ^ 2 - 4 * (N.F.q : ℤ) * n) (2 * (N.F.q : ℤ)) - N.c1

end Node

/-- Why a node fell back to the exact smaller-axis sum (Python `reason` strings). -/
inductive FallbackReason
  | u4Left | u4Right | nonposV | degenerateChild
  deriving DecidableEq, Repr

/-- What kind of leaf a node is. -/
inductive LeafKind
  | empty
  | terminal
  | fallback (r : FallbackReason)
  deriving DecidableEq, Repr

def LeafKind.isFallback : LeafKind → Bool
  | .fallback _ => true
  | _ => false

/-- Result of one local step. -/
inductive Outcome
  | leaf (k : LeafKind) (work : ℕ)
  | branch (work : ℕ) (L R : Node)

/-- Remove the full row `v = 1` when its far endpoint is under the hyperbola. -/
def strip1 (n : ℕ) (N : Node) : Node :=
  if N.H N.w 1 ≤ (n : ℤ) then { N with c2 := N.c2 + 1, h := N.h - 1 } else N

/-- Remove the full column `u = 1` when its far endpoint is under the hyperbola. -/
def strip2 (n : ℕ) (N1 : Node) : Node :=
  if N1.H 1 N1.h ≤ (n : ℤ) then { N1 with c1 := N1.c1 + 1, w := N1.w - 1 } else N1

/-- The node after both strips (the `N2` of `step`). -/
def postStrip (n : ℕ) (N : Node) : Node := strip2 n (strip1 n N)

/-- The part of `step` after stripping: terminal / fallback / branch, on the post-strip node. -/
def stepCore (n C : ℕ) (N2 : Node) : Outcome :=
  if N2.w ≤ C then .leaf .terminal (1 + N2.w) else
  if N2.h ≤ C then .leaf .terminal (1 + N2.h) else
  let fb (r : FallbackReason) : Outcome := .leaf (.fallback r) (1 + min N2.w N2.h)
  let u4i : ℤ := (N2.u4Raw n : ℤ) - N2.c1
  if u4i ≤ 0 then fb .u4Left else
  if (N2.w : ℤ) ≤ u4i then fb .u4Right else
  let u4 : ℕ := u4i.toNat
  let u5 : ℕ := u4 + 1
  let v4 : ℤ := N2.Vfloor n u4
  let v5 : ℤ := N2.Vfloor n u5
  if v4 ≤ 0 ∨ v5 ≤ 0 then fb .nonposV else
  let v6 : ℕ := u4 + v4.toNat
  let u7 : ℕ := u5 + v5.toNat
  if N2.w ≤ u7 ∨ N2.h ≤ v6 then fb .degenerateChild else
  .branch 1 (N2.child1 u4 v6) (N2.child2 u7 v5.toNat)

/-- One node of the recursion (`_sr_local`).  `C` is the terminal threshold (`C2`). -/
def step (n C : ℕ) (N : Node) : Outcome :=
  if N.w = 0 ∨ N.h = 0 then .leaf .empty 0 else
  if (strip1 n N).h = 0 then .leaf .empty 1 else
  if (postStrip n N).w = 0 ∨ (postStrip n N).h = 0 then .leaf .empty 2 else
  stepCore n C (postStrip n N)

theorem strip1_F (n : ℕ) (N : Node) : (strip1 n N).F = N.F := by
  unfold strip1; split_ifs <;> rfl

theorem strip2_F (n : ℕ) (N : Node) : (strip2 n N).F = N.F := by
  unfold strip2; split_ifs <;> rfl

theorem postStrip_F (n : ℕ) (N : Node) : (postStrip n N).F = N.F := by
  unfold postStrip; rw [strip2_F, strip1_F]

/-- Cost tally of a whole run. -/
structure Tally where
  work : ℕ
  nodes : ℕ
  fallbacks : ℕ
  leaves : ℕ
  deriving DecidableEq, Repr

namespace Tally

instance : Zero Tally := ⟨⟨0, 0, 0, 0⟩⟩

instance : Add Tally :=
  ⟨fun a b => ⟨a.work + b.work, a.nodes + b.nodes, a.fallbacks + b.fallbacks,
    a.leaves + b.leaves⟩⟩

@[simp] theorem zero_work : (0 : Tally).work = 0 := rfl
@[simp] theorem add_work (a b : Tally) : (a + b).work = a.work + b.work := rfl
@[simp] theorem add_nodes (a b : Tally) : (a + b).nodes = a.nodes + b.nodes := rfl
@[simp] theorem add_fallbacks (a b : Tally) : (a + b).fallbacks = a.fallbacks + b.fallbacks := rfl
@[simp] theorem add_leaves (a b : Tally) : (a + b).leaves = a.leaves + b.leaves := rfl

end Tally

/-- The whole recursion tree with explicit fuel (`SR`).  Fuel `0` returns an empty tally. -/
def run (n C : ℕ) : ℕ → Node → Tally
  | 0, _ => 0
  | fuel + 1, N =>
    match step n C N with
    | .leaf k w =>
        ⟨w, 1, if k.isFallback then 1 else 0, 1⟩
    | .branch w L R =>
        ⟨w, 1, 0, 0⟩ + run n C fuel L + run n C fuel R

@[simp] theorem run_zero (n C : ℕ) (N : Node) : run n C 0 N = 0 := rfl

theorem run_succ_leaf (n C fuel : ℕ) (N : Node) (k : LeafKind) (w : ℕ)
    (h : step n C N = .leaf k w) :
    run n C (fuel + 1) N = ⟨w, 1, if k.isFallback then 1 else 0, 1⟩ := by
  simp [run, h]

theorem run_succ_branch (n C fuel : ℕ) (N L R : Node) (w : ℕ)
    (h : step n C N = .branch w L R) :
    run n C (fuel + 1) N = ⟨w, 1, 0, 0⟩ + run n C fuel L + run n C fuel R := by
  simp [run, h]

theorem stepCore_branch_pos (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) :
    0 < L.w ∧ 0 < L.h ∧ 0 < R.w ∧ 0 < R.h := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  simp only [Node.child1, Node.child2]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

/-- The children of a branch are exactly the Farey children of the post-strip node. -/
theorem stepCore_branch_F (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) :
    L.F = N2.F.leftChild ∧ R.F = N2.F.rightChild := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  exact ⟨rfl, rfl⟩

/-- Facts about a fallback leaf on the post-strip node. -/
theorem stepCore_fallback (n C : ℕ) (N2 : Node) (r : FallbackReason) (w : ℕ)
    (h : stepCore n C N2 = .leaf (.fallback r) w) :
    w = 1 + min N2.w N2.h ∧ C < N2.w ∧ C < N2.h := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;>
    first
    | (cases h; done)
    | (cases h; refine ⟨rfl, ?_, ?_⟩ <;> omega)

theorem step_branch_pos (n C : ℕ) (N L R : Node) (w : ℕ)
    (h : step n C N = .branch w L R) :
    0 < L.w ∧ 0 < L.h ∧ 0 < R.w ∧ 0 < R.h := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  exact stepCore_branch_pos n C _ L R w h


/--
A real branch exposes the exact column and two hyperbola heights selected by
the source algorithm.  In particular, the positivity and nondegeneracy tests
that precede the branch constructor become the coordinate hypotheses used by
the weighted-region partition.
-/
theorem stepCore_branch_splitCoordinates
    (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) :
    ∃ u4 v4 v5 : ℕ,
      0 < u4 ∧ 0 < v4 ∧ 0 < v5 ∧
      u4 + v4 ≤ N2.h ∧
      u4 + 1 + v5 ≤ N2.w ∧
      u4 + N2.c1 = N2.u4Raw n ∧
      (N2.Vfloor n u4).toNat = v4 ∧
      (N2.Vfloor n (u4 + 1)).toNat = v5 := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  let u4 : ℕ := (((N2.u4Raw n : ℤ) - N2.c1).toNat)
  let v4 : ℕ := (N2.Vfloor n u4).toNat
  let v5 : ℕ := (N2.Vfloor n (u4 + 1)).toNat
  have hu4i : 0 < (N2.u4Raw n : ℤ) - N2.c1 := by omega
  have hu4cast : (u4 : ℤ) = (N2.u4Raw n : ℤ) - N2.c1 := by
    dsimp [u4]
    exact Int.toNat_of_nonneg (by omega)
  have hu4pos : 0 < u4 := by omega
  have hu4raw : u4 + N2.c1 = N2.u4Raw n := by
    have hcast : (u4 : ℤ) + (N2.c1 : ℤ) = (N2.u4Raw n : ℤ) := by
      rw [hu4cast]
      omega
    exact_mod_cast hcast
  have hv4z : 0 < N2.Vfloor n u4 := by
    dsimp [u4]
    omega
  have hv4cast : (v4 : ℤ) = N2.Vfloor n u4 := by
    dsimp [v4]
    exact Int.toNat_of_nonneg hv4z.le
  have hv4pos : 0 < v4 := by omega
  have hv5z : 0 < N2.Vfloor n (u4 + 1) := by
    dsimp [u4]
    omega
  have hv5cast : (v5 : ℤ) = N2.Vfloor n (u4 + 1) := by
    dsimp [v5]
    exact Int.toNat_of_nonneg hv5z.le
  have hv5pos : 0 < v5 := by omega
  have hv6h : u4 + v4 ≤ N2.h := by
    dsimp [u4, v4]
    omega
  have hu7w : u4 + 1 + v5 ≤ N2.w := by
    dsimp [u4, v5]
    omega
  exact ⟨u4, v4, v5, hu4pos, hv4pos, hv5pos,
    hv6h, hu7w, hu4raw, rfl, rfl⟩

/-- The actual step branch determines the exact source split coordinates on
    the post-strip node. -/
theorem step_branch_splitCoordinates
    (n C : ℕ) (N L R : Node) (w : ℕ)
    (h : step n C N = .branch w L R) :
    ∃ u4 v4 v5 : ℕ,
      0 < u4 ∧ 0 < v4 ∧ 0 < v5 ∧
      u4 + v4 ≤ (postStrip n N).h ∧
      u4 + 1 + v5 ≤ (postStrip n N).w ∧
      u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n ∧
      ((postStrip n N).Vfloor n u4).toNat = v4 ∧
      ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5 := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  exact stepCore_branch_splitCoordinates n C _ L R w h


theorem step_branch_F (n C : ℕ) (N L R : Node) (w : ℕ)
    (h : step n C N = .branch w L R) :
    L.F = N.F.leftChild ∧ R.F = N.F.rightChild := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  have := stepCore_branch_F n C _ L R w h
  rwa [postStrip_F] at this

/-- Facts about a fallback leaf of `step`, on the post-strip node `P = postStrip n N`. -/
theorem step_fallback (n C : ℕ) (N : Node) (r : FallbackReason) (w : ℕ)
    (h : step n C N = .leaf (.fallback r) w) :
    w = 1 + min (postStrip n N).w (postStrip n N).h ∧
      C < (postStrip n N).w ∧ C < (postStrip n N).h := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  exact stepCore_fallback n C _ r w h

end Sladkey
end DirichletDivisor
