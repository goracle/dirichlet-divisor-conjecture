import DirichletDivisor.Sladkey.FloorMono
import DirichletDivisor.Sladkey.WeightedFloorProofs
import DirichletDivisor.Sladkey.WeightedTop

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- The node hyperbola in the quadratic Farey form. -/
private theorem weightedDiag_H_quadratic (N : Node) (u v : ℕ) :
    (N.H u v : ℤ) =
      (N.F.K : ℤ) * ((u : ℤ) + N.c1) * ((v : ℤ) + N.c2) -
        (N.F.q : ℤ) * ((u : ℤ) + N.c1) ^ 2 -
        (N.F.p : ℤ) * ((v : ℤ) + N.c2) ^ 2 := by
  simp [Node.H, Node.tt, Node.ss, Farey.K, Farey.p, Farey.q] <;>
    push_cast <;> ring

/--
On the diagonal u+v=m, the Farey quadratic is a concave quadratic in
t=u+c1, with leading coefficient -D. This is the exact identity behind
the two triangle-containment arguments below.
-/
theorem weightedDiag_H_eq_vertex_form
    (N : Node) (m u : ℕ) (hu : u ≤ m) :
    (N.H u (m - u) : ℤ) =
      -(N.F.D : ℤ) * ((u : ℤ) + N.c1) ^ 2 +
        ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((m : ℤ) + N.c1 + N.c2) * ((u : ℤ) + N.c1) -
        (N.F.p : ℤ) * ((m : ℤ) + N.c1 + N.c2) ^ 2 := by
  have hquad := weightedDiag_H_quadratic N u (m - u)
  have hshift :
      ((m - u : ℕ) : ℤ) + N.c2 =
        ((m : ℤ) + N.c1 + N.c2) - ((u : ℤ) + N.c1) := by
    rw [Nat.cast_sub hu]
    ring
  have hD : (N.F.D : ℤ) =
      (N.F.p : ℤ) + (N.F.q : ℤ) + (N.F.K : ℤ) := by
    exact_mod_cast N.F.D_eq
  rw [hquad, hshift, hD]
  ring

/-- Difference of two values on the same diagonal. -/
theorem weightedDiag_H_sub
    (N : Node) (m u1 u2 : ℕ)
    (hu1 : u1 ≤ m) (hu2 : u2 ≤ m) :
    (N.H u1 (m - u1) : ℤ) - N.H u2 (m - u2) =
      ((u1 : ℤ) - u2) *
        (((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
            ((m : ℤ) + N.c1 + N.c2) -
          (N.F.D : ℤ) *
            (((u1 : ℤ) + N.c1) + ((u2 : ℤ) + N.c1))) := by
  rw [weightedDiag_H_eq_vertex_form N m u1 hu1,
    weightedDiag_H_eq_vertex_form N m u2 hu2]
  ring

/--
If the vertex of the diagonal quadratic lies at or to the right of u2,
then its values are nondecreasing up to u2.
-/
theorem weightedDiag_H_monoOn_left
    (N : Node) (m u1 u2 : ℕ)
    (hu1 : u1 ≤ u2) (hu2 : u2 ≤ m)
    (hvertex :
      (N.F.D : ℤ) *
          (((u1 : ℤ) + N.c1) + ((u2 : ℤ) + N.c1)) ≤
        ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((m : ℤ) + N.c1 + N.c2)) :
    N.H u1 (m - u1) ≤ N.H u2 (m - u2) := by
  have hu1m : u1 ≤ m := le_trans hu1 hu2
  have hdiff := weightedDiag_H_sub N m u1 u2 hu1m hu2
  have hsecond : 0 ≤
      ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((m : ℤ) + N.c1 + N.c2) -
        (N.F.D : ℤ) *
          (((u1 : ℤ) + N.c1) + ((u2 : ℤ) + N.c1)) := by
    linarith
  have hle12 : (u1 : ℤ) ≤ u2 := by exact_mod_cast hu1
  have hmul : 0 ≤ (u2 : ℤ) - u1 := by linarith
  have hprod : ((u1 : ℤ) - u2) *
      (((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((m : ℤ) + N.c1 + N.c2) -
        (N.F.D : ℤ) *
          (((u1 : ℤ) + N.c1) + ((u2 : ℤ) + N.c1))) ≤ 0 := by
    have hnonneg := mul_nonneg hmul hsecond
    nlinarith
  linarith [hdiff, hprod]

/--
If the vertex of the diagonal quadratic lies at or to the left of u1,
then its values are nonincreasing from u1 onward.
-/
theorem weightedDiag_H_monoOn_right
    (N : Node) (m u1 u2 : ℕ)
    (hu1 : u1 ≤ u2) (hu2 : u2 ≤ m)
    (hvertex :
      ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((m : ℤ) + N.c1 + N.c2) ≤
        (N.F.D : ℤ) *
          (((u1 : ℤ) + N.c1) + ((u2 : ℤ) + N.c1))) :
    N.H u2 (m - u2) ≤ N.H u1 (m - u1) := by
  have hu1m : u1 ≤ m := le_trans hu1 hu2
  have hdiff := weightedDiag_H_sub N m u1 u2 hu1m hu2
  have hle12 : (u1 : ℤ) ≤ u2 := by exact_mod_cast hu1
  have hfirst : (u1 : ℤ) - u2 ≤ 0 := by linarith
  have hsecond : 0 ≤
      (N.F.D : ℤ) *
          (((u1 : ℤ) + N.c1) + ((u2 : ℤ) + N.c1)) -
        ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((m : ℤ) + N.c1 + N.c2) := by
    linarith
  have hfactor :
      ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((m : ℤ) + N.c1 + N.c2) -
        (N.F.D : ℤ) *
          (((u1 : ℤ) + N.c1) + ((u2 : ℤ) + N.c1)) ≤ 0 := by
    linarith
  have hprod : 0 ≤
      ((u1 : ℤ) - u2) *
        (((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
            ((m : ℤ) + N.c1 + N.c2) -
          (N.F.D : ℤ) *
            (((u1 : ℤ) + N.c1) + ((u2 : ℤ) + N.c1))) := by
    have hmul : 0 ≤
        -((u1 : ℤ) - u2) *
          -(((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
              ((m : ℤ) + N.c1 + N.c2) -
            (N.F.D : ℤ) *
              (((u1 : ℤ) + N.c1) + ((u2 : ℤ) + N.c1))) :=
      mul_nonneg (by linarith) (by linarith [hfactor])
    nlinarith
  linarith [hdiff, hprod]

/--
The left triangle in a branch is feasible if the diagonal quadratic is
increasing up to its upper-left corner. The corner is known feasible from
Vfloor; the exact column-floor theorem propagates feasibility down each
column.
-/
theorem weightedPolyLeft_of_diagonal_vertex
    (n : ℕ) (N : Node) (u4 v4 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4)
    (hv6h : u4 + v4 ≤ N.h)
    (hu4w : u4 ≤ N.w)
    (hV4 : (N.Vfloor n u4).toNat = v4)
    (hp : 0 < N.F.p)
    (hI : OffInv n N) (hBox : BoxAt' n N)
    (hvertex :
      2 * (N.F.D : ℤ) * ((u4 : ℤ) + N.c1) -
          (N.F.D : ℤ) ≤
        ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((u4 + v4 : ℕ) : ℤ) +
        ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((N.c1 : ℤ) + N.c2)) :
    ∀ u ∈ Finset.Icc (1 : ℕ) u4,
      ∀ v ∈ Finset.Icc (1 : ℕ) (u4 + v4 - u),
        N.H u v ≤ (n : ℤ) := by
  intro u hu v hv
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
  have hu4' : u ≤ u4 := (Finset.mem_Icc.mp hu).2
  let m := u4 + v4
  let vend := m - u
  have hvEndPos : 1 ≤ vend := by
    dsimp [vend, m]
    omega
  have hvEndLe : vend ≤ N.h := by
    dsimp [vend, m]
    omega
  have hvEndMem : vend ∈ Finset.Icc (1 : ℕ) N.h :=
    Finset.mem_Icc.mpr ⟨hvEndPos, hvEndLe⟩
  have huMem : u ∈ Finset.Icc (1 : ℕ) N.w :=
    Finset.mem_Icc.mpr ⟨hu1, by omega⟩
  have hv4Mem : v4 ∈ Finset.Icc (1 : ℕ) N.h :=
    Finset.mem_Icc.mpr ⟨hv4, by omega⟩
  have hu4Mem : u4 ∈ Finset.Icc (1 : ℕ) N.w :=
    Finset.mem_Icc.mpr ⟨by omega, hu4w⟩
  have hV4iff :=
    weightedVfloor_iff_of_OffInv_BoxAt' n N u4 hu4Mem hp hI hBox
  have hCorner : N.H u4 v4 ≤ (n : ℤ) := by
    apply (hV4iff v4 hv4Mem).2
    exact hV4.symm.le
  have hEnd : N.H u vend ≤ (n : ℤ) := by
    by_cases huEq : u = u4
    · subst u
      have hvEq : vend = v4 := by
        dsimp [vend, m]
        omega
      simpa [hvEq] using hCorner
    · have huLt : u + 1 ≤ u4 := by omega
      have hD0 : 0 ≤ (N.F.D : ℤ) := Int.natCast_nonneg _
      have hsum :
          ((u : ℤ) + N.c1) + ((u4 : ℤ) + N.c1) ≤
            2 * ((u4 : ℤ) + N.c1) - 1 := by
        omega
      have hmult := mul_le_mul_of_nonneg_left hsum hD0
      have hvertex2 := hvertex
      push_cast at hvertex2
      have hvertex' :
          (N.F.D : ℤ) *
              (((u : ℤ) + N.c1) + ((u4 : ℤ) + N.c1)) ≤
            ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
              ((m : ℤ) + N.c1 + N.c2) := by
        dsimp [m]
        nlinarith [hmult, hvertex2]
      have hDiag :=
        weightedDiag_H_monoOn_left N m u u4 hu4'
          (by dsimp [m]; omega) hvertex'
      have hCorner' : N.H u4 (m - u4) ≤ (n : ℤ) := by
        simpa [m] using hCorner
      simpa [vend] using le_trans hDiag hCorner'
  have hViff :=
    weightedVfloor_iff_of_OffInv_BoxAt' n N u huMem hp hI hBox
  have hEndCut : vend ≤ (N.Vfloor n u).toNat :=
    (hViff vend hvEndMem).mp hEnd
  have hvEndEq : vend = u4 + v4 - u := rfl
  have hvle : v ≤ vend := by
    rw [hvEndEq]
    exact (Finset.mem_Icc.mp hv).2
  have hvMem : v ∈ Finset.Icc (1 : ℕ) N.h :=
    Finset.mem_Icc.mpr ⟨(Finset.mem_Icc.mp hv).1, le_trans hvle hvEndLe⟩
  have hcut : v ≤ (N.Vfloor n u).toNat := le_trans hvle hEndCut
  exact (hViff v hvMem).mpr hcut

/--
The right triangle in a branch is feasible if the diagonal quadratic is
decreasing from its lower-right corner. Vfloor gives corner feasibility;
Ufloor then propagates feasibility leftward along each row.
-/
theorem weightedPolyRight_of_diagonal_vertex
    (n : ℕ) (N : Node) (u4 v5 : ℕ)
    (hu4 : 0 < u4) (hv5 : 0 < v5)
    (hu7w : u4 + 1 + v5 ≤ N.w)
    (hv5h : v5 ≤ N.h)
    (hV5 : (N.Vfloor n (u4 + 1)).toNat = v5)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hvertex :
      ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((u4 + 1 + v5 : ℕ) : ℤ) +
        ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((N.c1 : ℤ) + N.c2) ≤
        2 * (N.F.D : ℤ) * (((u4 + 1 : ℕ) : ℤ) + N.c1)) :
    ∀ v ∈ Finset.Icc (1 : ℕ) v5,
      ∀ u ∈ Finset.Icc (u4 + 1) (u4 + 1 + v5 - v),
        N.H u v ≤ (n : ℤ) := by
  intro v hv u hu
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  have hv5' : v ≤ v5 := (Finset.mem_Icc.mp hv).2
  let u0 := u4 + 1
  let m := u4 + 1 + v5
  let uend := m - v
  have hu0 : u0 ≤ uend := by
    dsimp [u0, uend, m]
    omega
  have huEndW : uend ≤ N.w := by
    dsimp [uend, m]
    omega
  have huEndMem : uend ∈ Finset.Icc (1 : ℕ) N.w :=
    Finset.mem_Icc.mpr ⟨by dsimp [u0] at hu0; omega, huEndW⟩
  have hvMem : v ∈ Finset.Icc (1 : ℕ) N.h :=
    Finset.mem_Icc.mpr ⟨hv1, le_trans hv5' hv5h⟩
  have hu0Mem : u0 ∈ Finset.Icc (1 : ℕ) N.w := by
    apply Finset.mem_Icc.mpr
    constructor
    · dsimp [u0]
      omega
    · dsimp [u0]
      omega
  have hV5iff :=
    weightedVfloor_iff_of_OffInv_BoxAt' n N u0 hu0Mem hp hI hBox'
  have hv5Mem : v5 ∈ Finset.Icc (1 : ℕ) N.h :=
    Finset.mem_Icc.mpr ⟨hv5, hv5h⟩
  have hCorner : N.H u0 v5 ≤ (n : ℤ) := by
    apply (hV5iff v5 hv5Mem).2
    exact hV5.symm.le
  have hD0 : 0 ≤ (N.F.D : ℤ) := Int.natCast_nonneg _
  have hu0Z : ((u0 : ℕ) : ℤ) = (u4 : ℤ) + 1 := by simp [u0]
  have hmZ : ((m : ℕ) : ℤ) = (u4 : ℤ) + 1 + (v5 : ℤ) := by simp [m]
  have hsum :
      2 * (((u0 : ℕ) : ℤ) + N.c1) ≤
        (((u0 : ℕ) : ℤ) + N.c1) + ((uend : ℕ) : ℤ) + N.c1 := by
    have hu0uend : (u0 : ℤ) ≤ (uend : ℤ) := by exact_mod_cast hu0
    linarith
  have hmult := mul_le_mul_of_nonneg_left hsum hD0
  have hvertex' :
      ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((m : ℤ) + N.c1 + N.c2) ≤
        (N.F.D : ℤ) *
          ((((u0 : ℕ) : ℤ) + N.c1) +
            (((uend : ℕ) : ℤ) + N.c1)) := by
    rw [hmZ, hu0Z]
    rw [hu0Z] at hmult
    have hvertex2 := hvertex
    push_cast at hvertex2
    nlinarith [hmult, hvertex2]
  have hDiag :=
    weightedDiag_H_monoOn_right N m u0 uend hu0
      (by dsimp [uend, m]; omega) hvertex'
  have hMu : m - uend = v := by
    dsimp [uend]
    omega
  have hMu0 : m - u0 = v5 := by
    dsimp [u0, m]
    omega
  have hCorner' : N.H u0 (m - u0) ≤ (n : ℤ) := by
    simpa [hMu0] using hCorner
  have hEnd : N.H uend v ≤ (n : ℤ) := by
    rw [← hMu]
    exact le_trans hDiag hCorner'
  have hUiff :=
    weightedUfloor_iff_of_OffInv_BoxAt n N v hvMem hq hI hBox
  have hEndCut : uend ≤ (N.Ufloor n v).toNat :=
    (hUiff uend huEndMem).mp hEnd
  have huEndEq : uend = u4 + 1 + v5 - v := rfl
  have hule : u ≤ uend := by
    rw [huEndEq]
    exact (Finset.mem_Icc.mp hu).2
  have huMem : u ∈ Finset.Icc (1 : ℕ) N.w :=
    Finset.mem_Icc.mpr ⟨by have := (Finset.mem_Icc.mp hu).1; omega,
      le_trans hule huEndW⟩
  have hcut : u ≤ (N.Ufloor n v).toNat := le_trans hule hEndCut
  exact (hUiff u huMem).mpr hcut



/--
On a node satisfying OffInv and the horizontal span box, Vfloor is
nonincreasing throughout the entire node width. This is the interval
version of FloorMono.floor_mono_core.
-/
theorem weightedVfloor_step_mono_of_OffInv_BoxAt
    (n : ℕ) (N : Node) (u : ℕ)
    (hu : 1 ≤ u) (huw : u + 1 ≤ N.w)
    (hp : 0 < N.F.p) (hI : OffInv n N) (hBox : BoxAt n N) :
    N.Vfloor n (u + 1) ≤ N.Vfloor n u := by
  let t : ℤ := (u : ℤ) + N.c1
  have hK2 : (N.F.K : ℤ) ^ 2 =
      4 * (N.F.p : ℤ) * (N.F.q : ℤ) + 1 := by
    exact_mod_cast N.F.K_sq
  have hK : (0 : ℤ) < (N.F.K : ℤ) := by
    exact_mod_cast N.F.K_pos
  have hpZ : (0 : ℤ) < (N.F.p : ℤ) := by
    exact_mod_cast hp
  have hq0 : (0 : ℤ) ≤ (N.F.q : ℤ) := Int.natCast_nonneg _
  have ht0 : (0 : ℤ) ≤ t := by
    dsimp [t]
    omega
  have htLower : N.c1 + 1 ≤ u + N.c1 := by omega
  have hDnat : 4 * N.F.p * n < (u + N.c1) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left htLower 2)
  have hD : 4 * (N.F.p : ℤ) * (n : ℤ) ≤ t ^ 2 := by
    dsimp [t]
    exact_mod_cast (le_of_lt hDnat)
  have hTnat : u + 1 + N.c1 ≤ N.w + N.c1 := by omega
  have hT : ((u + 1 : ℕ) : ℤ) + N.c1 ≤
      (N.w : ℤ) + N.c1 := by
    exact_mod_cast hTnat
  have hTnonneg : (0 : ℤ) ≤ (N.w : ℤ) + N.c1 := by positivity
  have hTsquare :
      (((u + 1 : ℕ) : ℤ) + N.c1) ^ 2 ≤
        ((N.w : ℤ) + N.c1) ^ 2 := by
    have hmul := mul_nonneg
      (sub_nonneg.mpr hT)
      (show (0 : ℤ) ≤
        (((u + 1 : ℕ) : ℤ) + N.c1) + ((N.w : ℤ) + N.c1) by omega)
    nlinarith
  have hboxZ :
      (N.F.q : ℤ) * ((N.w : ℤ) + N.c1) ^ 2 ≤
        (n : ℤ) * (N.F.K : ℤ) ^ 2 := hBox
  have hq :
      (N.F.q : ℤ) * (t + 1) ^ 2 ≤
        (n : ℤ) * (N.F.K : ℤ) ^ 2 := by
    have hmul := mul_le_mul_of_nonneg_left hTsquare hq0
    push_cast at hmul
    dsimp [t]
    nlinarith [hmul, hboxZ]
  have hmono := floor_mono_core
    (N.F.K : ℤ) (N.F.p : ℤ) (N.F.q : ℤ) (n : ℤ) t
    hK2 hK hpZ hq0 ht0 hD hq
  have hshift : ((u + 1 : ℕ) : ℤ) + N.c1 = t + 1 := by
    dsimp [t]
    omega
  have hV1 : N.Vfloor n (u + 1) =
      floorLinSqrt ((N.F.K : ℤ) * (t + 1))
        ((t + 1) ^ 2 - 4 * (N.F.p : ℤ) * (n : ℤ)) (2 * (N.F.p : ℤ)) -
          (N.c2 : ℤ) := by
    rw [← hshift]
    rfl
  have hV0 : N.Vfloor n u =
      floorLinSqrt ((N.F.K : ℤ) * t)
        (t ^ 2 - 4 * (N.F.p : ℤ) * (n : ℤ)) (2 * (N.F.p : ℤ)) -
          (N.c2 : ℤ) := rfl
  rw [hV1, hV0]
  exact sub_le_sub_right hmono (N.c2 : ℤ)

/--
Vfloor is antitone between any two columns in the node rectangle, not merely
at the tangent column.
-/
theorem weightedVfloor_antitone_of_OffInv_BoxAt
    (n : ℕ) (N : Node) (u1 u2 : ℕ)
    (hu1 : 1 ≤ u1) (hu2 : u2 ≤ N.w) (h12 : u1 ≤ u2)
    (hp : 0 < N.F.p) (hI : OffInv n N) (hBox : BoxAt n N) :
    N.Vfloor n u2 ≤ N.Vfloor n u1 := by
  let d := u2 - u1
  have hInd : ∀ k : ℕ, u1 + k ≤ u2 →
      N.Vfloor n (u1 + k) ≤ N.Vfloor n u1 := by
    intro k
    induction k with
    | zero =>
        intro _
        simp
    | succ k ih =>
        intro hk
        have hk' : u1 + k ≤ u2 := by omega
        have hprev := ih hk'
        have hstep :=
          weightedVfloor_step_mono_of_OffInv_BoxAt n N (u1 + k)
            (by omega) (by omega) hp hI hBox
        exact le_trans hstep hprev
  have hd : u1 + d = u2 := by
    dsimp [d]
    omega
  rw [← hd]
  exact hInd d (by omega)



/--
The symmetric row-floor step monotonicity.  The proof is the same
`floor_mono_core` argument as for Vfloor, with p and q and the two
coordinate offsets interchanged.
-/
theorem weightedUfloor_step_antitone_of_OffInv_BoxAt'
    (n : ℕ) (N : Node) (v : ℕ)
    (hv : 1 ≤ v) (hvh : v + 1 ≤ N.h)
    (hq : 0 < N.F.q) (hI : OffInv n N) (hBox' : BoxAt' n N) :
    N.Ufloor n (v + 1) ≤ N.Ufloor n v := by
  let t : ℤ := (v : ℤ) + N.c2
  have hK2 : (N.F.K : ℤ) ^ 2 =
      4 * (N.F.q : ℤ) * (N.F.p : ℤ) + 1 := by
    have h := N.F.K_sq
    calc
      (N.F.K : ℤ) ^ 2 = 4 * (N.F.p : ℤ) * (N.F.q : ℤ) + 1 := by
        exact_mod_cast h
      _ = 4 * (N.F.q : ℤ) * (N.F.p : ℤ) + 1 := by ring
  have hK : (0 : ℤ) < (N.F.K : ℤ) := by
    exact_mod_cast N.F.K_pos
  have hqZ : (0 : ℤ) < (N.F.q : ℤ) := by
    exact_mod_cast hq
  have hp0 : (0 : ℤ) ≤ (N.F.p : ℤ) := Int.natCast_nonneg _
  have ht0 : (0 : ℤ) ≤ t := by
    dsimp [t]
    omega
  have htLower : N.c2 + 1 ≤ v + N.c2 := by omega
  have hDnat : 4 * N.F.q * n < (v + N.c2) ^ 2 :=
    lt_of_lt_of_le hI.2 (Nat.pow_le_pow_left htLower 2)
  have hD : 4 * (N.F.q : ℤ) * (n : ℤ) ≤ t ^ 2 := by
    dsimp [t]
    exact_mod_cast (le_of_lt hDnat)
  have hTnat : v + 1 + N.c2 ≤ N.h + N.c2 := by omega
  have hT : ((v + 1 : ℕ) : ℤ) + N.c2 ≤
      (N.h : ℤ) + N.c2 := by
    exact_mod_cast hTnat
  have hTsquare :
      (((v + 1 : ℕ) : ℤ) + N.c2) ^ 2 ≤
        ((N.h : ℤ) + N.c2) ^ 2 := by
    have hmul := mul_nonneg
      (sub_nonneg.mpr hT)
      (show (0 : ℤ) ≤
        (((v + 1 : ℕ) : ℤ) + N.c2) + ((N.h : ℤ) + N.c2) by omega)
    nlinarith
  have hboxZ :
      (N.F.p : ℤ) * ((N.h : ℤ) + N.c2) ^ 2 ≤
        (n : ℤ) * (N.F.K : ℤ) ^ 2 := hBox'
  have hmonoBound :
      (N.F.p : ℤ) * (t + 1) ^ 2 ≤
        (n : ℤ) * (N.F.K : ℤ) ^ 2 := by
    have hmul := mul_le_mul_of_nonneg_left hTsquare hp0
    push_cast at hmul
    dsimp [t]
    nlinarith [hmul, hboxZ]
  have hmono := floor_mono_core
    (N.F.K : ℤ) (N.F.q : ℤ) (N.F.p : ℤ) (n : ℤ) t
    hK2 hK hqZ hp0 ht0 hD hmonoBound
  have hshift : ((v + 1 : ℕ) : ℤ) + N.c2 = t + 1 := by
    dsimp [t]
    omega
  have hU1 : N.Ufloor n (v + 1) =
      floorLinSqrt ((N.F.K : ℤ) * (t + 1))
        ((t + 1) ^ 2 - 4 * (N.F.q : ℤ) * (n : ℤ))
        (2 * (N.F.q : ℤ)) - (N.c1 : ℤ) := by
    rw [← hshift]
    rfl
  have hU0 : N.Ufloor n v =
      floorLinSqrt ((N.F.K : ℤ) * t)
        (t ^ 2 - 4 * (N.F.q : ℤ) * (n : ℤ))
        (2 * (N.F.q : ℤ)) - (N.c1 : ℤ) := rfl
  rw [hU1, hU0]
  exact sub_le_sub_right hmono (N.c1 : ℤ)

/--
Ufloor is antitone between any two rows in the node rectangle.
-/
theorem weightedUfloor_antitone_of_OffInv_BoxAt'
    (n : ℕ) (N : Node) (v1 v2 : ℕ)
    (hv1 : 1 ≤ v1) (hv2 : v2 ≤ N.h) (h12 : v1 ≤ v2)
    (hq : 0 < N.F.q) (hI : OffInv n N) (hBox' : BoxAt' n N) :
    N.Ufloor n v2 ≤ N.Ufloor n v1 := by
  let d := v2 - v1
  have hInd : ∀ k : ℕ, v1 + k ≤ v2 →
      N.Ufloor n (v1 + k) ≤ N.Ufloor n v1 := by
    intro k
    induction k with
    | zero =>
        intro _
        simp
    | succ k ih =>
        intro hk
        have hk' : v1 + k ≤ v2 := by omega
        have hstep :=
          weightedUfloor_step_antitone_of_OffInv_BoxAt' n N (v1 + k)
            (by omega) (by omega) hq hI hBox'
        exact le_trans hstep (ih hk')
  have hd : v1 + d = v2 := by
    dsimp [d]
    omega
  rw [← hd]
  exact hInd d (by omega)


/--
Branch-cover geometry from two diagonal boundary exclusions and the
Vfloor antitonicity supplied by the span box.

The two boundary hypotheses say that the top edge over the left wedge and
the right edge over the right wedge are already outside the feasible region.
The diagonal vertex bounds propagate those exclusions across the two edges.
-/
theorem weightedBranchCover_of_diagonal_boundaries
    (n : ℕ) (N : Node) (u4 v5 : ℕ)
    (hu4 : 0 < u4) (hv5 : 0 < v5)
    (hu4h : u4 ≤ N.h) (hu7w : u4 + 1 + v5 ≤ N.w)
    (hv5h : v5 ≤ N.h)
    (hV5 : (N.Vfloor n (u4 + 1)).toNat = v5)
    (hp : 0 < N.F.p)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hTopBase : (n : ℤ) < N.H 1 N.h)
    (hRightBase : (n : ℤ) < N.H N.w 1)
    (hLeftVertex :
      (N.F.D : ℤ) *
          (((1 : ℕ) : ℤ) + N.c1 + ((u4 : ℕ) : ℤ) + N.c1) ≤
        ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          (((N.h + 1 : ℕ) : ℤ) + N.c1 + N.c2))
    (hRightVertex :
      ∀ u : ℕ, u4 + 1 ≤ u → u ≤ N.w → N.w + 1 - u ≤ N.h →
        ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
            (((N.w + 1 : ℕ) : ℤ) + N.c1 + N.c2) ≤
          (N.F.D : ℤ) *
            (((u : ℤ) + N.c1) + ((N.w : ℤ) + N.c1))) :
    ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        N.H u v ≤ (n : ℤ) →
          (u ≤ u4 ∧ u + v ≤ N.h) ∨
            (u4 < u ∧ v ≤ v5 ∧ u + v ≤ N.w) := by
  intro u hu v hv hUnder
  have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
  have huw : u ≤ N.w := (Finset.mem_Icc.mp hu).2
  have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
  have hvh : v ≤ N.h := (Finset.mem_Icc.mp hv).2
  have hViff :=
    weightedVfloor_iff_of_OffInv_BoxAt' n N u hu hp hI hBox'
  by_cases huLeft : u ≤ u4
  · have hsum : u + v ≤ N.h := by
      by_contra hbad
      let v0 : ℕ := N.h + 1 - u
      have hv0pos : 1 ≤ v0 := by
        dsimp [v0]
        omega
      have hv0le : v0 ≤ N.h := by
        dsimp [v0]
        omega
      have hv0v : v0 ≤ v := by
        dsimp [v0]
        omega
      have hv0mem : v0 ∈ Finset.Icc (1 : ℕ) N.h :=
        Finset.mem_Icc.mpr ⟨hv0pos, hv0le⟩
      have hD0 : 0 ≤ (N.F.D : ℤ) := Int.natCast_nonneg _
      have hsumT :
          (((1 : ℕ) : ℤ) + N.c1) + ((u : ℤ) + N.c1) ≤
            (((1 : ℕ) : ℤ) + N.c1) + ((u4 : ℤ) + N.c1) := by
        have hle : (u : ℤ) ≤ (u4 : ℤ) := by exact_mod_cast huLeft
        linarith
      have hmult := mul_le_mul_of_nonneg_left hsumT hD0
      have hvertex :
          (N.F.D : ℤ) *
              ((((1 : ℕ) : ℤ) + N.c1) + ((u : ℤ) + N.c1)) ≤
            ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
              (((N.h + 1 : ℕ) : ℤ) + N.c1 + N.c2) := by
        nlinarith [hmult, hLeftVertex]
      have hDiag :=
        weightedDiag_H_monoOn_left N (N.h + 1) 1 u
          (by omega) (by omega) hvertex
      have hEdge : N.H 1 N.h ≤ N.H u v0 := by
        simpa [v0, Nat.add_sub_cancel] using hDiag
      have hOutside : (n : ℤ) < N.H u v0 :=
        lt_of_lt_of_le hTopBase hEdge
      have hVcut : v ≤ (N.Vfloor n u).toNat :=
        (hViff v hv).mp hUnder
      have hNotCut : ¬ v0 ≤ (N.Vfloor n u).toNat := by
        intro hcut
        have hFeasible := (hViff v0 hv0mem).mpr hcut
        omega
      exact (hNotCut (le_trans hv0v hVcut)).elim
    exact Or.inl ⟨huLeft, hsum⟩
  · have huRight : u4 < u := by omega
    have hu0 : u4 + 1 ≤ u := by omega
    have hVanti :=
      weightedVfloor_antitone_of_OffInv_BoxAt n N (u4 + 1) u
        (by omega) huw hu0 hp hI hBox
    have hVantiNat :
        (N.Vfloor n u).toNat ≤ (N.Vfloor n (u4 + 1)).toNat := by
      omega
    have hVcut : v ≤ v5 := by
      have hvcut := (hViff v hv).mp hUnder
      rw [hV5] at hVantiNat
      omega
    have hsum : u + v ≤ N.w := by
      by_contra hbad
      let v0 : ℕ := N.w + 1 - u
      have hv0pos : 1 ≤ v0 := by
        dsimp [v0]
        omega
      have hv0le : v0 ≤ N.h := by
        dsimp [v0]
        omega
      have hv0v : v0 ≤ v := by
        dsimp [v0]
        omega
      have hv0mem : v0 ∈ Finset.Icc (1 : ℕ) N.h :=
        Finset.mem_Icc.mpr ⟨hv0pos, hv0le⟩
      have hRightDiag : N.H N.w 1 ≤ N.H u v0 := by
        have hvertex := hRightVertex u hu0 huw (by omega)
        have hDiag :=
          weightedDiag_H_monoOn_right N (N.w + 1) u N.w
            (by omega) (by omega) hvertex
        have hWsub : (N.w + 1) - N.w = 1 := by omega
        have hv0eq : (N.w + 1) - u = v0 := rfl
        have hline : N.H N.w ((N.w + 1) - N.w) ≤
            N.H u ((N.w + 1) - u) := hDiag
        rw [hWsub, hv0eq] at hline
        exact hline
      have hOutside : (n : ℤ) < N.H u v0 :=
        lt_of_lt_of_le hRightBase hRightDiag
      have hVcut' : v ≤ (N.Vfloor n u).toNat :=
        (hViff v hv).mp hUnder
      have hNotCut : ¬ v0 ≤ (N.Vfloor n u).toNat := by
        intro hcut
        have hFeasible := (hViff v0 hv0mem).mpr hcut
        omega
      exact (hNotCut (le_trans hv0v hVcut')).elim
    exact Or.inr ⟨huRight, hVcut, hsum⟩



/--
Fully assembled conditional branch correctness from the diagonal geometry.
The weighted polygon and child-sum algebra are the existing theorems in
WeightedTop; this wrapper supplies their three geometric hypotheses from
the explicit diagonal boundary and vertex inequalities.
-/
theorem weightedRegionSpec_branch_eq_children_of_diagonal_geometry
    (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ N.h)
    (hu7w : u4 + 1 + v5 ≤ N.w)
    (hv5h : v5 ≤ N.h)
    (hV4 : (N.Vfloor n u4).toNat = v4)
    (hV5 : (N.Vfloor n (u4 + 1)).toNat = v5)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (hI : OffInv n N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N)
    (hTopBase : (n : ℤ) < N.H 1 N.h)
    (hRightBase : (n : ℤ) < N.H N.w 1)
    (hLeftCoverVertex :
      (N.F.D : ℤ) *
          (((1 : ℕ) : ℤ) + N.c1 + ((u4 : ℕ) : ℤ) + N.c1) ≤
        ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          (((N.h + 1 : ℕ) : ℤ) + N.c1 + N.c2))
    (hRightCoverVertex :
      ∀ u : ℕ, u4 + 1 ≤ u → u ≤ N.w → N.w + 1 - u ≤ N.h →
        ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
            (((N.w + 1 : ℕ) : ℤ) + N.c1 + N.c2) ≤
          (N.F.D : ℤ) *
            (((u : ℤ) + N.c1) + ((N.w : ℤ) + N.c1)))
    (hLeftPolyVertex :
      2 * (N.F.D : ℤ) * ((u4 : ℤ) + N.c1) -
          (N.F.D : ℤ) ≤
        ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((u4 + v4 : ℕ) : ℤ) +
        ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((N.c1 : ℤ) + N.c2))
    (hRightPolyVertex :
      ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((u4 + 1 + v5 : ℕ) : ℤ) +
        ((N.F.K : ℤ) + 2 * (N.F.p : ℤ)) *
          ((N.c1 : ℤ) + N.c2) ≤
        2 * (N.F.D : ℤ) * (((u4 + 1 : ℕ) : ℤ) + N.c1)) :
    Node.weightedRegionSpec n N =
      weightedPolygonN n N (polygonNMoments u4 v4 (u4 + 1) v5) +
        Node.weightedRegionSpec n (N.child1 u4 (u4 + v4)) +
        Node.weightedRegionSpec n (N.child2 (u4 + 1 + v5) v5) := by
  apply weightedRegionSpec_eq_polygon_add_children_of_geometry
    n N u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hv5h
  · exact weightedBranchCover_of_diagonal_boundaries n N u4 v5
      hu4 hv5 (by omega) hu7w hv5h hV5 hp hI hBox hBox'
      hTopBase hRightBase hLeftCoverVertex hRightCoverVertex
  · exact weightedPolyLeft_of_diagonal_vertex n N u4 v4
      hu4 hv4 hv6h (by omega) hV4 hp hI hBox' hLeftPolyVertex
  · exact weightedPolyRight_of_diagonal_vertex n N u4 v5
      hu4 hv5 hu7w hv5h hV5 hp hq hI hBox hBox' hRightPolyVertex

end Sladkey
end DirichletDivisor
