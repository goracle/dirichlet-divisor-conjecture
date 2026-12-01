import DirichletDivisor.Sladkey.Recursion

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-!
# Exact weighted algebra for the Hoying/A078567 recursion

This is the algebraic layer of `cuberoot/weighted_sladkey.py`.
The region geometry and branch decisions are inherited from `Recursion.lean`;
these definitions translate the six-moment formulas and the weighted local
contributions.  The integer weight is `n + 1 - x*y`.
-/

/-- The six moments `(M00,M10,M01,M20,M11,M02)`. -/
structure Moment6 where
  m00 : ℤ
  m10 : ℤ
  m01 : ℤ
  m20 : ℤ
  m11 : ℤ
  m02 : ℤ
  deriving DecidableEq, Repr

namespace Moment6

def add (a b : Moment6) : Moment6 :=
  ⟨a.m00 + b.m00, a.m10 + b.m10, a.m01 + b.m01,
    a.m20 + b.m20, a.m11 + b.m11, a.m02 + b.m02⟩

def sub (a b : Moment6) : Moment6 :=
  ⟨a.m00 - b.m00, a.m10 - b.m10, a.m01 - b.m01,
    a.m20 - b.m20, a.m11 - b.m11, a.m02 - b.m02⟩

/-- Two six-moment tuples are equal when their six coordinates agree. -/
@[ext]
theorem ext {a b : Moment6}
    (h00 : a.m00 = b.m00)
    (h10 : a.m10 = b.m10)
    (h01 : a.m01 = b.m01)
    (h20 : a.m20 = b.m20)
    (h11 : a.m11 = b.m11)
    (h02 : a.m02 = b.m02) : a = b := by
  cases a with
  | mk a00 a10 a01 a20 a11 a02 =>
    cases b with
    | mk b00 b10 b01 b20 b11 b02 =>
      simp_all

end Moment6

/--
The first shifted power sum.  The binomial form is the exact closed form
`q*c + q*(q+1)/2`, written without a truncated natural division.
-/
def weightedP1 (q c : ℕ) : ℕ :=
  q * c + (q + 1).choose 2

/--
The second shifted power sum.  This is
`q*c^2 + 2*c*choose(q+1,2) + 2*choose(q+1,3) + choose(q+1,2)`,
an exact division-free form of the Python square-sum formula.
-/
def weightedP2 (q c : ℕ) : ℕ :=
  q * c * c + 2 * c * (q + 1).choose 2 +
    2 * (q + 1).choose 3 + (q + 1).choose 2

/--
Moments on `{(u,v): u=r+d, v=s, r,s≥1, r+s≤L+1}`.
The formulas are the six closed forms in `tri_moments`.
-/
def triMoments (L d : ℕ) : Moment6 :=
  let m00 : ℕ := L * (L + 1) / 2
  let m10 : ℕ := L * (L + 1) * (L + 2) / 6
  let m20 : ℕ := L * (L + 1) * (L + 1) * (L + 2) / 12
  let m11 : ℕ := L * (L + 1) * (L + 2) * (L + 3) / 24
  ⟨(m00 : ℤ),
    ((m10 + d * m00 : ℕ) : ℤ),
    (m10 : ℤ),
    ((m20 + 2 * d * m10 + d * d * m00 : ℕ) : ℤ),
    ((m11 + d * m10 : ℕ) : ℤ),
    (m20 : ℤ)⟩

/-- The signed shifted-triangle decomposition of Sladkey's polygon (N). -/
def polygonNMoments (u4 v4 u5 v5 : ℕ) : Moment6 :=
  let v6 := u4 + v4
  let u7 := u5 + v5
  let d := u5 - 1
  (triMoments (v6 - 1) 0).sub (triMoments (v6 - u5) d) |>.add
    (triMoments (u7 - u5) d)

namespace Node

/-- The first original lattice coordinate represented by local coordinates `(u,v)`. -/
def weightedX (N : Node) (u v : ℕ) : ℤ :=
  (N.F.b2 : ℤ) * N.tt u - (N.F.b1 : ℤ) * N.ss v

/-- The second original lattice coordinate represented by local coordinates `(u,v)`. -/
def weightedY (N : Node) (u v : ℕ) : ℤ :=
  (N.F.a1 : ℤ) * N.ss v - (N.F.a2 : ℤ) * N.tt u

/-- The local hyperbola expression is the product of the original coordinates. -/
theorem H_eq_weightedX_mul_weightedY (N : Node) (u v : ℕ) :
    N.H u v = N.weightedX u v * N.weightedY u v := rfl

/--
The Farey coordinate transformation is unimodular: applying its inverse
recovers the shifted local coordinates exactly.
-/
theorem weightedCoordinates_inverse (N : Node) (u v : ℕ) :
    (N.F.a1 : ℤ) * N.weightedX u v +
        (N.F.b1 : ℤ) * N.weightedY u v = N.tt u ∧
      (N.F.a2 : ℤ) * N.weightedX u v +
        (N.F.b2 : ℤ) * N.weightedY u v = N.ss v := by
  have hdet : (N.F.a1 : ℤ) * N.F.b2 =
      (N.F.a2 : ℤ) * N.F.b1 + 1 := by
    exact_mod_cast N.F.det
  constructor
  · simp only [weightedX, weightedY, Node.tt, Node.ss]
    linear_combination ((u : ℤ) + (N.c1 : ℤ)) * hdet
  · simp only [weightedX, weightedY, Node.tt, Node.ss]
    linear_combination ((v : ℤ) + (N.c2 : ℤ)) * hdet


/-- The map from local coordinates to original product coordinates is injective. -/
theorem weightedCoordinates_injective (N : Node) :
    Function.Injective
      (fun p : ℕ × ℕ => (N.weightedX p.1 p.2, N.weightedY p.1 p.2)) := by
  intro p q hpq
  have hXp := (N.weightedCoordinates_inverse p.1 p.2).1
  have hYp := (N.weightedCoordinates_inverse p.1 p.2).2
  have hXq := (N.weightedCoordinates_inverse q.1 q.2).1
  have hYq := (N.weightedCoordinates_inverse q.1 q.2).2
  have hX : N.weightedX p.1 p.2 = N.weightedX q.1 q.2 :=
    congrArg Prod.fst hpq
  have hY : N.weightedY p.1 p.2 = N.weightedY q.1 q.2 :=
    congrArg Prod.snd hpq
  have ht : N.tt p.1 = N.tt q.1 := by
    calc
      N.tt p.1 =
          (N.F.a1 : ℤ) * N.weightedX p.1 p.2 +
            (N.F.b1 : ℤ) * N.weightedY p.1 p.2 := hXp.symm
      _ = (N.F.a1 : ℤ) * N.weightedX q.1 q.2 +
            (N.F.b1 : ℤ) * N.weightedY q.1 q.2 := by rw [hX, hY]
      _ = N.tt q.1 := hXq
  have hs : N.ss p.2 = N.ss q.2 := by
    calc
      N.ss p.2 =
          (N.F.a2 : ℤ) * N.weightedX p.1 p.2 +
            (N.F.b2 : ℤ) * N.weightedY p.1 p.2 := hYp.symm
      _ = (N.F.a2 : ℤ) * N.weightedX q.1 q.2 +
            (N.F.b2 : ℤ) * N.weightedY q.1 q.2 := by rw [hX, hY]
      _ = N.ss q.2 := hYq
  apply Prod.ext
  · simp only [Node.tt] at ht
    omega
  · simp only [Node.ss] at hs
    omega

end Node

/-- The quadratic summand in the local Farey coordinates. -/
def weightedPoint (n : ℕ) (N : Node) (u v : ℕ) : ℤ :=
  let t : ℤ := (u : ℤ) + (N.c1 : ℤ)
  let s : ℤ := (v : ℤ) + (N.c2 : ℤ)
  let p : ℤ := (N.F.p : ℤ)
  let q : ℤ := (N.F.q : ℤ)
  let K : ℤ := (N.F.K : ℤ)
  (n : ℤ) + 1 + q * t ^ 2 - K * t * s + p * s ^ 2

/-- Weighted contribution of the complete first row `v=1`. -/
def weightedRowV1 (n : ℕ) (N : Node) : ℤ :=
  let w : ℤ := (N.w : ℤ)
  let s : ℤ := (N.c2 : ℤ) + 1
  let p : ℤ := (N.F.p : ℤ)
  let q : ℤ := (N.F.q : ℤ)
  let K : ℤ := (N.F.K : ℤ)
  w * ((n : ℤ) + 1 + p * s ^ 2) +
    q * (weightedP2 N.w N.c1 : ℤ) -
      K * s * (weightedP1 N.w N.c1 : ℤ)

/-- Weighted contribution of the complete first column `u=1`. -/
def weightedColU1 (n : ℕ) (N : Node) : ℤ :=
  let h : ℤ := (N.h : ℤ)
  let t : ℤ := (N.c1 : ℤ) + 1
  let p : ℤ := (N.F.p : ℤ)
  let q : ℤ := (N.F.q : ℤ)
  let K : ℤ := (N.F.K : ℤ)
  h * ((n : ℤ) + 1 + q * t ^ 2) -
    K * t * (weightedP1 N.h N.c2 : ℤ) +
      p * (weightedP2 N.h N.c2 : ℤ)

/--
Weighted contribution of the polygon between the two recursive children.
The input moments are `(M00,M10,M01,M20,M11,M02)`.
-/
def weightedPolygonN (n : ℕ) (N : Node) (M : Moment6) : ℤ :=
  let c1 : ℤ := (N.c1 : ℤ)
  let c2 : ℤ := (N.c2 : ℤ)
  let p : ℤ := (N.F.p : ℤ)
  let q : ℤ := (N.F.q : ℤ)
  let K : ℤ := (N.F.K : ℤ)
  ((n : ℤ) + 1) * M.m00 +
    q * (M.m20 + 2 * c1 * M.m10 + c1 ^ 2 * M.m00) -
    K * (M.m11 + c1 * M.m01 + c2 * M.m10 + c1 * c2 * M.m00) +
    p * (M.m02 + 2 * c2 * M.m01 + c2 ^ 2 * M.m00)

/-- Weighted contribution of the terminal columns of a node. -/
def weightedTerminalColumns (n : ℕ) (N : Node) : ℤ :=
  ∑ u ∈ Finset.Icc 1 N.w,
    let q0 : ℕ := (N.Vfloor n u).toNat
    let t : ℤ := (u : ℤ) + (N.c1 : ℤ)
    let p : ℤ := (N.F.p : ℤ)
    let q : ℤ := (N.F.q : ℤ)
    let K : ℤ := (N.F.K : ℤ)
    (q0 : ℤ) * ((n : ℤ) + 1 + q * t ^ 2) -
      K * t * (weightedP1 q0 N.c2 : ℤ) +
        p * (weightedP2 q0 N.c2 : ℤ)

/-- Weighted contribution of the terminal rows of a node. -/
def weightedTerminalRows (n : ℕ) (N : Node) : ℤ :=
  ∑ v ∈ Finset.Icc 1 N.h,
    let q0 : ℕ := (N.Ufloor n v).toNat
    let s : ℤ := (v : ℤ) + (N.c2 : ℤ)
    let p : ℤ := (N.F.p : ℤ)
    let q : ℤ := (N.F.q : ℤ)
    let K : ℤ := (N.F.K : ℤ)
    (q0 : ℤ) * ((n : ℤ) + 1 + p * s ^ 2) +
      q * (weightedP2 q0 N.c1 : ℤ) -
        K * s * (weightedP1 q0 N.c1 : ℤ)

/-- Exact smaller-axis weighted fallback, matching `weighted_fallback`. -/
def weightedFallback (n : ℕ) (N : Node) : ℤ :=
  if N.w ≤ N.h then weightedTerminalColumns n N
  else weightedTerminalRows n N


/--
The weighted local-coordinate summand is exactly the original weight
`n + 1 - H(u,v)`.  This is the algebraic bridge between the Farey
coordinates used by the recursion and the A078567 lattice-point weight.
-/
theorem weightedPoint_eq_weight (n : ℕ) (N : Node) (u v : ℕ) :
    weightedPoint n N u v = (n : ℤ) + 1 - N.H u v := by
  simp only [weightedPoint, Node.H, Node.tt, Node.ss,
    Farey.p, Farey.q, Farey.K]
  push_cast
  ring


namespace Node

/--
The left Farey child preserves the first original coordinate under the
parent-local substitution (u,v)=(u',v'+v6-u'), on its natural range.
-/
theorem child1_weightedX (N : Node) (u4 v6 u v : ℕ)
    (hu : u ≤ u4) (hu4v6 : u4 ≤ v6) :
    (N.child1 u4 v6).weightedX u v =
      N.weightedX u (v + v6 - u) := by
  have hsub : u ≤ v + v6 := by omega
  simp [weightedX, tt, ss, child1, Farey.leftChild]
  rw [Nat.cast_sub hsub]
  push_cast
  ring_nf

/-- The same left-child substitution preserves the second coordinate. -/
theorem child1_weightedY (N : Node) (u4 v6 u v : ℕ)
    (hu : u ≤ u4) (hu4v6 : u4 ≤ v6) :
    (N.child1 u4 v6).weightedY u v =
      N.weightedY u (v + v6 - u) := by
  have hsub : u ≤ v + v6 := by omega
  simp [weightedY, tt, ss, child1, Farey.leftChild]
  rw [Nat.cast_sub hsub]
  push_cast
  ring_nf

/--
The right Farey child preserves the first original coordinate under the
parent-local substitution (u,v)=(u'+u7-v',v'), on its natural range.
-/
theorem child2_weightedX (N : Node) (u7 v5 u v : ℕ)
    (hv : v ≤ v5) (hv5u7 : v5 ≤ u7) :
    (N.child2 u7 v5).weightedX u v =
      N.weightedX (u + u7 - v) v := by
  have hsub : v ≤ u + u7 := by omega
  simp [weightedX, tt, ss, child2, Farey.rightChild]
  rw [Nat.cast_sub hsub]
  push_cast
  ring_nf

/-- The same right-child substitution preserves the second coordinate. -/
theorem child2_weightedY (N : Node) (u7 v5 u v : ℕ)
    (hv : v ≤ v5) (hv5u7 : v5 ≤ u7) :
    (N.child2 u7 v5).weightedY u v =
      N.weightedY (u + u7 - v) v := by
  have hsub : v ≤ u + u7 := by omega
  simp [weightedY, tt, ss, child2, Farey.rightChild]
  rw [Nat.cast_sub hsub]
  push_cast
  ring_nf

/-- The left-child point weight is the parent weight at its image. -/
theorem child1_weightedPoint (n : ℕ) (N : Node) (u4 v6 u v : ℕ)
    (hu : u ≤ u4) (hu4v6 : u4 ≤ v6) :
    weightedPoint n (N.child1 u4 v6) u v =
      weightedPoint n N u (v + v6 - u) := by
  have hH : (N.child1 u4 v6).H u v = N.H u (v + v6 - u) := by
    calc
      (N.child1 u4 v6).H u v =
          (N.child1 u4 v6).weightedX u v *
            (N.child1 u4 v6).weightedY u v :=
        Node.H_eq_weightedX_mul_weightedY _ _ _
      _ = N.weightedX u (v + v6 - u) *
            N.weightedY u (v + v6 - u) := by
              rw [child1_weightedX N u4 v6 u v hu hu4v6,
                child1_weightedY N u4 v6 u v hu hu4v6]
      _ = N.H u (v + v6 - u) :=
        (Node.H_eq_weightedX_mul_weightedY _ _ _).symm
  calc
    weightedPoint n (N.child1 u4 v6) u v =
        (n : ℤ) + 1 - (N.child1 u4 v6).H u v :=
      weightedPoint_eq_weight n (N.child1 u4 v6) u v
    _ = (n : ℤ) + 1 - N.H u (v + v6 - u) := by rw [hH]
    _ = weightedPoint n N u (v + v6 - u) :=
      (weightedPoint_eq_weight n N u (v + v6 - u)).symm

/-- The right-child point weight is the parent weight at its image. -/
theorem child2_weightedPoint (n : ℕ) (N : Node) (u7 v5 u v : ℕ)
    (hv : v ≤ v5) (hv5u7 : v5 ≤ u7) :
    weightedPoint n (N.child2 u7 v5) u v =
      weightedPoint n N (u + u7 - v) v := by
  have hH : (N.child2 u7 v5).H u v = N.H (u + u7 - v) v := by
    calc
      (N.child2 u7 v5).H u v =
          (N.child2 u7 v5).weightedX u v *
            (N.child2 u7 v5).weightedY u v :=
        Node.H_eq_weightedX_mul_weightedY _ _ _
      _ = N.weightedX (u + u7 - v) v *
            N.weightedY (u + u7 - v) v := by
              rw [child2_weightedX N u7 v5 u v hv hv5u7,
                child2_weightedY N u7 v5 u v hv hv5u7]
      _ = N.H (u + u7 - v) v :=
        (Node.H_eq_weightedX_mul_weightedY _ _ _).symm
  calc
    weightedPoint n (N.child2 u7 v5) u v =
        (n : ℤ) + 1 - (N.child2 u7 v5).H u v :=
      weightedPoint_eq_weight n (N.child2 u7 v5) u v
    _ = (n : ℤ) + 1 - N.H (u + u7 - v) v := by rw [hH]
    _ = weightedPoint n N (u + u7 - v) v :=
      (weightedPoint_eq_weight n N (u + u7 - v) v).symm

end Node

namespace Node

/-- Exact finite region represented by a weighted SR node. -/
def weightedPointSet (n : ℕ) (N : Node) : Finset (ℕ × ℕ) :=
  (Finset.Icc 1 N.w ×ˢ Finset.Icc 1 N.h).filter
    (fun p => N.H p.1 p.2 ≤ (n : ℤ))

/-- The exact weighted sum over a node region, used as the correctness specification. -/
def weightedRegionSpec (n : ℕ) (N : Node) : ℤ :=
  ∑ p ∈ weightedPointSet n N,
    weightedPoint n N p.1 p.2

/-- The weight in the node specification can be read in original lattice coordinates. -/
theorem weightedRegionSpec_eq_originalCoordinates (n : ℕ) (N : Node) :
    weightedRegionSpec n N =
      Finset.sum (weightedPointSet n N)
        (fun (p : ℕ × ℕ) =>
          (n : ℤ) + 1 - N.weightedX p.1 p.2 * N.weightedY p.1 p.2) := by
  unfold weightedRegionSpec
  change Finset.sum (weightedPointSet n N)
      (fun (p : ℕ × ℕ) => weightedPoint n N p.1 p.2) = _
  apply Finset.sum_congr rfl
  intro p hp
  rw [weightedPoint_eq_weight, Node.H_eq_weightedX_mul_weightedY]
end Node

/-- Every point below the hyperbola has strictly positive A078567 weight. -/
theorem weightedPoint_pos_of_under_hyperbola
    (n : ℕ) (N : Node) (u v : ℕ)
    (h : N.H u v ≤ (n : ℤ)) :
    0 < weightedPoint n N u v := by
  rw [weightedPoint_eq_weight]
  omega

end Sladkey
end DirichletDivisor
