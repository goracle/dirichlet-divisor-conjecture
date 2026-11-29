module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

/-!
# Sladkey recursion: Farey data and the exact integer identities

Step 1 of the formalization of the cube note (`n^(1/3) log n` for the Sladkey
algorithm on the Hoying sequence).  This file contains no analysis, only:

* `Farey` : the Stern–Brocot / Farey pair `(a₁,b₁),(a₂,b₂)` with `a₁b₂ = a₂b₁ + 1`
  (all in `ℕ`, so there is no subtraction anywhere);
* the two children (`leftChild`, `rightChild`), preserving the determinant;
* the derived quantities `p = a₁b₁`, `q = a₂b₂`, `K = a₁b₂ + a₂b₁`, `D = a₃b₃`;
* `K² = 4pq + 1`, `p = q → p = 0`;
* the child bookkeeping `p,q,K,D` of both children;
* the exact tangent-gap-square identities
  `(K+2p)² D_L = (K+4p)² D + (K+3p)` and its mirror.

Next files (see the roadmap): `Sladkey/Node.lean` (region 8-tuples, local step
with `Nat.sqrt`, fuel-based recursion), then span loss / `F ≤ A/2`.
-/

namespace DirichletDivisor
namespace Sladkey

/-! ### Abstract ring identities -/

section Ring
variable {R : Type*} [CommRing R]

/-- Tangent gap square, left child.  With `D = p+q+K`, `D_L = 4p+2K+q`. -/
theorem gap_left (p q K : R) (h : K ^ 2 - 4 * p * q = 1) :
    (K + 2 * p) ^ 2 * (4 * p + 2 * K + q) - (K + 4 * p) ^ 2 * (p + q + K) = K + 3 * p := by
  linear_combination (K + 3 * p) * h

/-- Tangent gap square, right child.  `D_R = p+2K+4q`. -/
theorem gap_right (p q K : R) (h : K ^ 2 - 4 * p * q = 1) :
    (K + 2 * q) ^ 2 * (p + 2 * K + 4 * q) - (K + 4 * q) ^ 2 * (p + q + K) = K + 3 * q := by
  linear_combination (K + 3 * q) * h

end Ring

/-! ### Farey pairs -/

/-- A Farey pair `(a₁,b₁),(a₂,b₂)` of naturals with `a₁ b₂ = a₂ b₁ + 1`. -/
structure Farey where
  a1 : ℕ
  b1 : ℕ
  a2 : ℕ
  b2 : ℕ
  det : a1 * b2 = a2 * b1 + 1

namespace Farey

variable (F : Farey)

/-- `p = a₁ b₁`. -/
def p : ℕ := F.a1 * F.b1
/-- `q = a₂ b₂`. -/
def q : ℕ := F.a2 * F.b2
/-- `K = a₁ b₂ + a₂ b₁`. -/
def K : ℕ := F.a1 * F.b2 + F.a2 * F.b1
/-- `D = a₃ b₃` for the mediant `(a₃,b₃) = (a₁+a₂, b₁+b₂)`. -/
def D : ℕ := (F.a1 + F.a2) * (F.b1 + F.b2)

/-- The mediant numerator/denominator. -/
def a3 : ℕ := F.a1 + F.a2
def b3 : ℕ := F.b1 + F.b2

/-- Root pair `(1,0),(0,1)`. -/
def root : Farey := ⟨1, 0, 0, 1, by simp⟩

/-- Left child: `(a₁,b₁),(a₃,b₃)`. -/
def leftChild : Farey :=
  ⟨F.a1, F.b1, F.a1 + F.a2, F.b1 + F.b2, by
    have h := F.det
    nlinarith [h]⟩

/-- Right child: `(a₃,b₃),(a₂,b₂)`. -/
def rightChild : Farey :=
  ⟨F.a1 + F.a2, F.b1 + F.b2, F.a2, F.b2, by
    have h := F.det
    nlinarith [h]⟩

theorem D_eq : F.D = F.p + F.q + F.K := by
  unfold D p q K; ring

/-- `K² = 4pq + 1`  (the discriminant identity). -/
theorem K_sq : F.K ^ 2 = 4 * F.p * F.q + 1 := by
  have h : (F.a1 : ℤ) * F.b2 = F.a2 * F.b1 + 1 := by exact_mod_cast F.det
  have : ((F.a1 : ℤ) * F.b2 + F.a2 * F.b1) ^ 2
      = 4 * ((F.a1 : ℤ) * F.b1) * (F.a2 * F.b2) + 1 := by
    linear_combination ((F.a1 : ℤ) * F.b2 - F.a2 * F.b1 + 1) * h
  unfold K p q
  exact_mod_cast this

/-- The same identity in `ℤ`, in the shape the ring lemmas want. -/
theorem K_sq_int : (F.K : ℤ) ^ 2 - 4 * F.p * F.q = 1 := by
  have h := F.K_sq
  zify at h
  linarith

theorem K_pos : 0 < F.K := by
  by_contra h
  have h0 : F.K = 0 := Nat.eq_zero_of_not_pos h
  have := F.K_sq
  rw [h0] at this
  omega

/-- `p = q` forces `p = 0` (so `p ≠ q` as soon as both are positive). -/
theorem p_eq_q_imp_zero (h : F.p = F.q) : F.p = 0 := by
  have hk := F.K_sq
  rw [← h] at hk
  by_contra hp
  have hp' : 0 < F.p := Nat.pos_of_ne_zero hp
  have h1 : 2 * F.p < F.K := by
    by_contra hle
    push_neg at hle
    nlinarith [hk, hle, Nat.zero_le F.K]
  nlinarith [hk, h1]

theorem p_ne_q (hp : 0 < F.p) : F.p ≠ F.q := fun h => by
  have := F.p_eq_q_imp_zero h
  omega

/-! ### Bookkeeping of the children -/

@[simp] theorem leftChild_p : F.leftChild.p = F.p := rfl
@[simp] theorem rightChild_q : F.rightChild.q = F.q := rfl

theorem leftChild_q : F.leftChild.q = F.D := by
  unfold leftChild q D; rfl

theorem rightChild_p : F.rightChild.p = F.D := by
  unfold rightChild p D; rfl

theorem leftChild_K : F.leftChild.K = F.K + 2 * F.p := by
  unfold leftChild K p; ring

theorem rightChild_K : F.rightChild.K = F.K + 2 * F.q := by
  unfold rightChild K q; ring

theorem leftChild_D : F.leftChild.D = 4 * F.p + 2 * F.K + F.q := by
  unfold leftChild D p K q; ring

theorem rightChild_D : F.rightChild.D = F.p + 2 * F.K + 4 * F.q := by
  unfold rightChild D p K q; ring

/-- Tangent coefficient `K + 2p` of the node, and of its left child. -/
def tang : ℕ := F.K + 2 * F.p

theorem tang_leftChild : F.leftChild.tang = F.K + 4 * F.p := by
  unfold tang; rw [leftChild_K]; simp; ring

/-- **Gap square, left.** `(K+2p)² D_L = (K+4p)² D + (K+3p)`. -/
theorem gap_left_nat :
    (F.K + 2 * F.p) ^ 2 * F.leftChild.D = (F.K + 4 * F.p) ^ 2 * F.D + (F.K + 3 * F.p) := by
  have h := gap_left (F.p : ℤ) F.q F.K F.K_sq_int
  rw [leftChild_D, D_eq]
  zify
  linarith

/-- **Gap square, right.** `(K+2q)² D_R = (K+4q)² D + (K+3q)`. -/
theorem gap_right_nat :
    (F.K + 2 * F.q) ^ 2 * F.rightChild.D = (F.K + 4 * F.q) ^ 2 * F.D + (F.K + 3 * F.q) := by
  have h := gap_right (F.p : ℤ) F.q F.K F.K_sq_int
  rw [rightChild_D, D_eq]
  zify
  linarith

/-- Strict version, the form used in the curvature estimates:
`(K+4p)² D < (K+2p)² D_L`. -/
theorem gap_left_lt : (F.K + 4 * F.p) ^ 2 * F.D < (F.K + 2 * F.p) ^ 2 * F.leftChild.D := by
  rw [gap_left_nat]
  have := F.K_pos
  omega

theorem gap_right_lt : (F.K + 4 * F.q) ^ 2 * F.D < (F.K + 2 * F.q) ^ 2 * F.rightChild.D := by
  rw [gap_right_nat]
  have := F.K_pos
  omega

end Farey

/-! ### Region nodes (data only; the recursion itself is the next file) -/

/-- An `sr` node: region dimensions `w × h`, offsets `c₁ c₂`, and the Farey pair. -/
structure Node where
  w : ℕ
  h : ℕ
  c1 : ℕ
  c2 : ℕ
  F : Farey

namespace Node

/-- The floor of `(K+2p)·√(n/D)` as in `sr_local`: `isqrt(⌊(K+2p)² n / D⌋)`. -/
def u4Raw (n : ℕ) (N : Node) : ℕ :=
  Nat.sqrt ((N.F.K + 2 * N.F.p) ^ 2 * n / N.F.D)

/-- Left child (`child1` in `_sr_local`): `(u₄, h − v₆, (a₁,b₁),(a₃,b₃), c₁, c₁+c₂+v₆)`. -/
def child1 (N : Node) (u4 v6 : ℕ) : Node :=
  ⟨u4, N.h - v6, N.c1, N.c1 + N.c2 + v6, N.F.leftChild⟩

/-- Right child (`child2`): `(w − u₇, v₅, (a₃,b₃),(a₂,b₂), c₁+c₂+u₇, c₂)`. -/
def child2 (N : Node) (u7 v5 : ℕ) : Node :=
  ⟨N.w - u7, v5, N.c1 + N.c2 + u7, N.c2, N.F.rightChild⟩

end Node

end Sladkey
end DirichletDivisor
