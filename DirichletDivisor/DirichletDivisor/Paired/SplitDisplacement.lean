module

public import Mathlib
public import DirichletDivisor.Sladkey.Basic
public import DirichletDivisor.Sladkey.Spine
public import Mathlib.Analysis.SpecialFunctions.Pow.Real

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# Bounded displacement of the first split coordinate under a paired threshold

For a Farey node with products `p`, `q`, `K` and `D = p + q + K`, the split
coordinate used by the recursion is `⌊(K+2p)·√(n/D)⌋`, written in the code as
`Nat.sqrt ((K+2p)^2 * n / D)`.  Since `(K+2p)^2 = 4pD + 1`, it equals
`Nat.sqrt (4pn + ⌊n/D⌋)`.  The paired recursion compares two nearby thresholds
`n₀ < n₁ = n₀ + Δ`; this file proves the unconditional displacement bound
(ledger §4, inequality (4.1)):

  u(n₁) - u(n₀) ≤ 1 + (4pΔ + Δ/D + 1) / (4 √(p n₀)).

It says nothing about strip toggles or the paired tree as a whole.
-/

/-- The split coordinate `isqrt((K+2p)² n / D)` of a Farey node. -/
def splitCoord (F : Farey) (n : ℕ) : ℕ :=
  Nat.sqrt ((F.K + 2 * F.p) ^ 2 * n / F.D)

theorem Node_u4Raw_eq_splitCoord (n : ℕ) (N : Node) :
    N.u4Raw n = splitCoord N.F n := rfl

/-- Exact radicand form: `(K+2p)² n / D = 4pn + n / D` (natural division). -/
theorem splitRadicand_eq (F : Farey) (n : ℕ) :
    (F.K + 2 * F.p) ^ 2 * n / F.D = 4 * F.p * n + n / F.D := by
  have hD : 0 < F.D := by
    rw [F.D_eq]
    have := F.K_pos
    omega
  have hsq : (F.K + 2 * F.p) ^ 2 = 4 * F.p * F.D + 1 := by
    have h := F.K_sq_int
    rw [F.D_eq]
    zify
    linear_combination h
  have hmul : (4 * F.p * F.D + 1) * n = n + F.D * (4 * F.p * n) := by ring
  rw [hsq, hmul, Nat.add_mul_div_left _ _ hD]
  omega

theorem splitCoord_eq (F : Farey) (n : ℕ) :
    splitCoord F n = Nat.sqrt (4 * F.p * n + n / F.D) := by
  unfold splitCoord
  rw [splitRadicand_eq]

/-- Integer square roots differ by at most one more than the real square
roots, and the real difference is controlled by any lower bound `c` on the
sum of the roots. -/
theorem natSqrt_sub_le (A0 A1 : ℕ) (h : A0 ≤ A1) (c : ℝ) (hc : 0 < c)
    (hlow : c ≤ Real.sqrt (A0 : ℝ) + Real.sqrt (A1 : ℝ)) :
    ((Nat.sqrt A1 : ℕ) : ℝ) - ((Nat.sqrt A0 : ℕ) : ℝ) ≤
      1 + ((A1 : ℝ) - (A0 : ℝ)) / c := by
  have h1 : ((Nat.sqrt A1 : ℕ) : ℝ) ≤ Real.sqrt (A1 : ℝ) :=
    Real.nat_sqrt_le_real_sqrt
  have h2 : Real.sqrt (A0 : ℝ) < ((Nat.sqrt A0 : ℕ) : ℝ) + 1 :=
    Real.real_sqrt_lt_nat_sqrt_succ
  have hd : 0 ≤ Real.sqrt (A1 : ℝ) - Real.sqrt (A0 : ℝ) :=
    sub_nonneg.mpr (Real.sqrt_le_sqrt (by exact_mod_cast h))
  have hprod := mul_le_mul_of_nonneg_left hlow hd
  have hs0 := Real.sq_sqrt (Nat.cast_nonneg (α := ℝ) A0)
  have hs1 := Real.sq_sqrt (Nat.cast_nonneg (α := ℝ) A1)
  have key : Real.sqrt (A1 : ℝ) - Real.sqrt (A0 : ℝ) ≤
      ((A1 : ℝ) - (A0 : ℝ)) / c := by
    rw [le_div_iff₀ hc]
    nlinarith
  linarith

/-- **Paired split displacement (ledger (4.1)).** For `n₁ = n₀ + Δ`,
`p ≥ 1`, `n₀ ≥ 1`, `D ≥ 1`. -/
theorem splitCoord_displacement_aux (p D n0 Δ : ℕ)
    (hp : 1 ≤ p) (hn0 : 1 ≤ n0) (hD : 1 ≤ D) :
    ((Nat.sqrt (4 * p * (n0 + Δ) + (n0 + Δ) / D) : ℕ) : ℝ) -
        ((Nat.sqrt (4 * p * n0 + n0 / D) : ℕ) : ℝ) ≤
      1 + (4 * (p : ℝ) * Δ + (Δ : ℝ) / D + 1) /
        (4 * Real.sqrt ((p : ℝ) * n0)) := by
  have hDpos : (0 : ℝ) < D := by exact_mod_cast hD
  have hpn : (0 : ℝ) < (p : ℝ) * n0 := by
    have h1 : (0 : ℝ) < p := by exact_mod_cast hp
    have h2 : (0 : ℝ) < n0 := by exact_mod_cast hn0
    exact mul_pos h1 h2
  have hs : 0 < Real.sqrt ((p : ℝ) * n0) := Real.sqrt_pos.mpr hpn
  have hc : 0 < 4 * Real.sqrt ((p : ℝ) * n0) := by linarith
  have hle : 4 * p * n0 + n0 / D ≤ 4 * p * (n0 + Δ) + (n0 + Δ) / D :=
    Nat.add_le_add (Nat.mul_le_mul_left _ (Nat.le_add_right _ _))
      (Nat.div_le_div_right (Nat.le_add_right _ _))
  -- lower bound on the sum of the two roots
  have hA0r : 4 * (p : ℝ) * n0 ≤ ((4 * p * n0 + n0 / D : ℕ) : ℝ) := by
    push_cast
    linarith [Nat.cast_nonneg (α := ℝ) (n0 / D)]
  have hsq : (2 * Real.sqrt ((p : ℝ) * n0)) ^ 2 = 4 * ((p : ℝ) * n0) := by
    rw [mul_pow, Real.sq_sqrt hpn.le]
    norm_num
  have h2s : 2 * Real.sqrt ((p : ℝ) * n0) ≤
      Real.sqrt ((4 * p * n0 + n0 / D : ℕ) : ℝ) := by
    rw [Real.le_sqrt' (by linarith)]
    rw [hsq]
    linarith
  have hmono : Real.sqrt ((4 * p * n0 + n0 / D : ℕ) : ℝ) ≤
      Real.sqrt ((4 * p * (n0 + Δ) + (n0 + Δ) / D : ℕ) : ℝ) :=
    Real.sqrt_le_sqrt (by exact_mod_cast hle)
  have hlow : 4 * Real.sqrt ((p : ℝ) * n0) ≤
      Real.sqrt ((4 * p * n0 + n0 / D : ℕ) : ℝ) +
        Real.sqrt ((4 * p * (n0 + Δ) + (n0 + Δ) / D : ℕ) : ℝ) := by
    linarith
  have hmain := natSqrt_sub_le _ _ hle _ hc hlow
  -- numerator estimate
  have hq1 : (((n0 + Δ) / D : ℕ) : ℝ) ≤ ((n0 : ℝ) + Δ) / D := by
    have := Nat.cast_div_le (α := ℝ) (m := n0 + Δ) (n := D)
    push_cast at this
    exact this
  have hq0 : (n0 : ℝ) / D < ((n0 / D : ℕ) : ℝ) + 1 := by
    have hm := Nat.div_add_mod n0 D
    have hlt := Nat.mod_lt n0 (by omega : 0 < D)
    have e1 : (n0 : ℝ) = D * ((n0 / D : ℕ) : ℝ) + ((n0 % D : ℕ) : ℝ) := by
      exact_mod_cast hm.symm
    have e2 : ((n0 % D : ℕ) : ℝ) < D := by exact_mod_cast hlt
    rw [div_lt_iff₀ hDpos]
    nlinarith
  have hadd : ((n0 : ℝ) + Δ) / D = (n0 : ℝ) / D + (Δ : ℝ) / D :=
    add_div _ _ _
  have hdiff : (((4 * p * (n0 + Δ) + (n0 + Δ) / D : ℕ) : ℝ)) -
      (((4 * p * n0 + n0 / D : ℕ) : ℝ)) ≤
        4 * (p : ℝ) * Δ + (Δ : ℝ) / D + 1 := by
    push_cast
    linarith
  have hq : (((4 * p * (n0 + Δ) + (n0 + Δ) / D : ℕ) : ℝ) -
      ((4 * p * n0 + n0 / D : ℕ) : ℝ)) /
        (4 * Real.sqrt ((p : ℝ) * n0)) ≤
      (4 * (p : ℝ) * Δ + (Δ : ℝ) / D + 1) /
        (4 * Real.sqrt ((p : ℝ) * n0)) := by
    gcongr
  linarith

/-- **Paired split displacement for a Farey node.** -/
theorem splitCoord_displacement (F : Farey) (n0 Δ : ℕ)
    (hp : 1 ≤ F.p) (hn0 : 1 ≤ n0) :
    ((splitCoord F (n0 + Δ) : ℕ) : ℝ) - ((splitCoord F n0 : ℕ) : ℝ) ≤
      1 + (4 * (F.p : ℝ) * Δ + (Δ : ℝ) / F.D + 1) /
        (4 * Real.sqrt ((F.p : ℝ) * n0)) := by
  have hD : 1 ≤ F.D := by
    rw [F.D_eq]
    have := F.K_pos
    omega
  rw [splitCoord_eq, splitCoord_eq]
  exact splitCoord_displacement_aux F.p F.D n0 Δ hp hn0 hD

/-- Constant-displacement corollary: if the numerator is at most
`c · 4√(p n₀)`, the split coordinate moves by at most `1 + c`. -/
theorem splitCoord_displacement_le (F : Farey) (n0 Δ : ℕ) (c : ℝ)
    (hp : 1 ≤ F.p) (hn0 : 1 ≤ n0)
    (hX : 4 * (F.p : ℝ) * Δ + (Δ : ℝ) / F.D + 1 ≤
      c * (4 * Real.sqrt ((F.p : ℝ) * n0))) :
    ((splitCoord F (n0 + Δ) : ℕ) : ℝ) - ((splitCoord F n0 : ℕ) : ℝ) ≤
      1 + c := by
  have hpn : (0 : ℝ) < (F.p : ℝ) * n0 := by
    have h1 : (0 : ℝ) < F.p := by exact_mod_cast hp
    have h2 : (0 : ℝ) < n0 := by exact_mod_cast hn0
    exact mul_pos h1 h2
  have hc : 0 < 4 * Real.sqrt ((F.p : ℝ) * n0) := by
    have := Real.sqrt_pos.mpr hpn
    linarith
  have h := splitCoord_displacement F n0 Δ hp hn0
  have h2 : (4 * (F.p : ℝ) * Δ + (Δ : ℝ) / F.D + 1) /
      (4 * Real.sqrt ((F.p : ℝ) * n0)) ≤ c := (div_le_iff₀ hc).mpr hX
  linarith

end Paired
end DirichletDivisor
