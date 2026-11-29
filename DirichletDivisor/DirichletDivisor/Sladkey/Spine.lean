module

public import DirichletDivisor.Sladkey.Basic

@[expose] public section

set_option linter.style.whitespace false

/-!
# Sladkey: spine facts (exact, integer)

From `spine_accounting.pdf`, §2:

* `m = min(p,q)`, `M = max(p,q)`; the left child has products `(p, D)`, the right child `(D, q)`,
  so exactly one child keeps `m` (the *spine child*).
* Lemma 1: the smaller-product vector has the smaller denominator
  (`b₁ ≤ b₂` when `p ≤ q`; `b₂ ≤ b₁` when `q ≤ p`, `q > 0`), and the ratio bound
  `R² ≤ D / m` in the form `b_w² · m ≤ D · b_s²`.
-/

namespace DirichletDivisor
namespace Sladkey
namespace Farey

variable (F : Farey)

/-- `m = min(p,q)`. -/
def m : ℕ := min F.p F.q
/-- `M = max(p,q)`. -/
def M : ℕ := max F.p F.q

theorem p_lt_D : F.p < F.D := by
  rw [D_eq]; have := F.K_pos; omega

theorem q_lt_D : F.q < F.D := by
  rw [D_eq]; have := F.K_pos; omega

/-- If `p ≤ q`, the left child is the spine child: it keeps `m`. -/
theorem leftChild_m (h : F.p ≤ F.q) : F.leftChild.m = F.m := by
  have h1 : min F.p F.D = F.p := min_eq_left F.p_lt_D.le
  have h2 : min F.p F.q = F.p := min_eq_left h
  simp only [m, leftChild_p, leftChild_q, h1, h2]

/-- If `q ≤ p`, the right child is the spine child: it keeps `m`. -/
theorem rightChild_m (h : F.q ≤ F.p) : F.rightChild.m = F.m := by
  have h1 : min F.D F.q = F.q := min_eq_right F.q_lt_D.le
  have h2 : min F.p F.q = F.q := min_eq_right h
  simp only [m, rightChild_q, rightChild_p, h1, h2]

/-- The non-spine child strictly enlarges `m`: if `q < p`, the left child has `m' = p > q = m`. -/
theorem leftChild_m_gt (h : F.q < F.p) : F.m < F.leftChild.m := by
  have h1 : F.leftChild.m = F.p := by
    simp only [m, leftChild_p, leftChild_q]
    exact min_eq_left F.p_lt_D.le
  have h2 : F.m = F.q := min_eq_right h.le
  rw [h1, h2]; exact h

/-- Mirror: if `p < q`, the right child has `m' = q > p = m`. -/
theorem rightChild_m_gt (h : F.p < F.q) : F.m < F.rightChild.m := by
  have h1 : F.rightChild.m = F.q := by
    simp only [m, rightChild_q, rightChild_p]
    exact min_eq_right F.q_lt_D.le
  have h2 : F.m = F.p := min_eq_left h.le
  rw [h1, h2]; exact h

theorem a1_pos : 0 < F.a1 := by
  refine Nat.pos_of_ne_zero fun h0 => ?_
  have h := F.det
  rw [h0, zero_mul] at h
  exact Nat.succ_ne_zero _ h.symm

theorem a2_pos_of_q_pos (hq : 0 < F.q) : 0 < F.a2 := by
  refine Nat.pos_of_ne_zero fun h0 => ?_
  simp [q, h0] at hq

/-- **Lemma 1 (a).** `p ≤ q` implies `b₁ ≤ b₂`: the smaller-product vector has the smaller denominator. -/
theorem b1_le_b2_of_p_le_q (h : F.p ≤ F.q) : F.b1 ≤ F.b2 := by
  by_contra hlt
  push_neg at hlt
  have h1 : F.b2 + 1 ≤ F.b1 := hlt
  have e1 := Nat.mul_le_mul_left F.a2 h1
  have e2 := Nat.mul_le_mul_left F.a1 h1
  have hd := F.det
  unfold p q at h
  nlinarith [e1, e2, hd, h]

/-- **Lemma 1 (b).** `q ≤ p` (and `q > 0`) implies `b₂ ≤ b₁`. -/
theorem b2_le_b1_of_q_le_p (hq : 0 < F.q) (h : F.q ≤ F.p) : F.b2 ≤ F.b1 := by
  by_contra hlt
  push_neg at hlt
  have h1 : F.b1 + 1 ≤ F.b2 := hlt
  have e1 := Nat.mul_le_mul_left F.a2 h1
  have e2 := Nat.mul_le_mul_left F.a1 h1
  have hd := F.det
  have ha1 := F.a1_pos
  have ha2 := F.a2_pos_of_q_pos hq
  unfold p q at h
  nlinarith [e1, e2, hd, h, ha1, ha2]

/-- **Lemma 1, ratio bound, case `p ≤ q`** (`m = p`, `v_s = v₁`):  `b₂² · p ≤ D · b₁²`,
i.e. `R² ≤ D/m`. -/
theorem denom_ratio_sq_left (hp : 0 < F.p) : F.b2 ^ 2 * F.p ≤ F.D * F.b1 ^ 2 := by
  have hdet : (F.a1 : ℤ) * F.b2 = F.a2 * F.b1 + 1 := by exact_mod_cast F.det
  have hp1 : (1 : ℤ) ≤ (F.a1 : ℤ) * F.b1 := by
    have : 1 ≤ F.a1 * F.b1 := hp
    exact_mod_cast this
  have key : (((F.a1 : ℤ) + F.a2) * ((F.b1 : ℤ) + F.b2) * (F.b1 : ℤ) ^ 2
        - (F.b2 : ℤ) ^ 2 * ((F.a1 : ℤ) * F.b1))
      = (F.b1 : ℤ) * ((F.b1 : ℤ) * ((F.a1 : ℤ) * F.b1 - 1)
          + (F.b2 : ℤ) * (2 * (F.a1 : ℤ) * F.b1 - 1)) := by
    linear_combination (-(F.b1 : ℤ) * ((F.b1 : ℤ) + F.b2)) * hdet
  have hnn : 0 ≤ (F.b1 : ℤ) * ((F.b1 : ℤ) * ((F.a1 : ℤ) * F.b1 - 1)
          + (F.b2 : ℤ) * (2 * (F.a1 : ℤ) * F.b1 - 1)) := by
    apply mul_nonneg (by positivity)
    apply add_nonneg
    · exact mul_nonneg (by positivity) (by linarith)
    · exact mul_nonneg (by positivity) (by linarith)
  have hfin : (F.b2 : ℤ) ^ 2 * ((F.a1 : ℤ) * F.b1)
      ≤ ((F.a1 : ℤ) + F.a2) * ((F.b1 : ℤ) + F.b2) * (F.b1 : ℤ) ^ 2 := by linarith
  unfold p D
  exact_mod_cast hfin

/-- **Lemma 1, ratio bound, case `q ≤ p`** (`m = q`, `v_s = v₂`): `b₁² · q ≤ D · b₂²`
(no positivity needed: the orientation of the determinant makes it automatic). -/
theorem denom_ratio_sq_right : F.b1 ^ 2 * F.q ≤ F.D * F.b2 ^ 2 := by
  have hdet : (F.a1 : ℤ) * F.b2 = F.a2 * F.b1 + 1 := by exact_mod_cast F.det
  have key : (((F.a1 : ℤ) + F.a2) * ((F.b1 : ℤ) + F.b2) * (F.b2 : ℤ) ^ 2
        - (F.b1 : ℤ) ^ 2 * ((F.a2 : ℤ) * F.b2))
      = (F.b2 : ℤ) * (2 * (F.a2 : ℤ) * F.b1 * F.b2 + F.b1 + F.b2
          + (F.a2 : ℤ) * F.b2 ^ 2) := by
    linear_combination ((F.b2 : ℤ) * ((F.b1 : ℤ) + F.b2)) * hdet
  have hnn : 0 ≤ (F.b2 : ℤ) * (2 * (F.a2 : ℤ) * F.b1 * F.b2 + F.b1 + F.b2
          + (F.a2 : ℤ) * F.b2 ^ 2) := by positivity
  have hfin : (F.b1 : ℤ) ^ 2 * ((F.a2 : ℤ) * F.b2)
      ≤ ((F.a1 : ℤ) + F.a2) * ((F.b1 : ℤ) + F.b2) * (F.b2 : ℤ) ^ 2 := by linarith
  unfold q D
  exact_mod_cast hfin

end Farey
end Sladkey
end DirichletDivisor
