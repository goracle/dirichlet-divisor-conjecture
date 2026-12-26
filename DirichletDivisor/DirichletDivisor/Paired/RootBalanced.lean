module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

/-!
# Balanced floor quotients and root-edge displacement

Formalizes §2 of `notes/old_notes/4-15_root_pair_stability.md`.  For a root index `r`
and threshold `n`, put `X⁻ = ⌊√(⌊n/r⌋)⌋`, `X⁺ = X⁻ + 1` and, for `x ∈ {X⁻, X⁺}`,
`Q = r·x + ⌊n/x⌋`.  Lemma 2.1: if `r ≤ x`, then `|Q - 2√(rn)| ≤ 1`.
Then the displacement of `Q` between two thresholds is at most
`2 + r·Δ/√(r·n₀)` (the parametric form of Lemma 2.2; the numerical
hypotheses at `N ≥ 10^9` are left to the caller).
-/

theorem natDiv_cast_lt (n x : ℕ) (hx : 0 < x) :
    (n : ℝ) / x < ((n / x : ℕ) : ℝ) + 1 := by
  have hxr : (0 : ℝ) < x := by exact_mod_cast hx
  have hm := Nat.div_add_mod n x
  have hlt := Nat.mod_lt n hx
  have e1 : (n : ℝ) = x * ((n / x : ℕ) : ℝ) + ((n % x : ℕ) : ℝ) := by
    exact_mod_cast hm.symm
  have e2 : ((n % x : ℕ) : ℝ) < x := by exact_mod_cast hlt
  rw [div_lt_iff₀ hxr]
  nlinarith

/-- **Lemma 2.1 (balanced floor quotient).** -/
theorem balancedQ_abs_le (r n x : ℕ) (hr : 1 ≤ r) (hx : 1 ≤ x) (hrx : r ≤ x)
    (hlo : (x : ℝ) - 1 ≤ Real.sqrt ((n : ℝ) / r))
    (hhi : Real.sqrt ((n : ℝ) / r) ≤ (x : ℝ) + 1) :
    |((r * x + n / x : ℕ) : ℝ) - 2 * Real.sqrt ((r : ℝ) * n)| ≤ 1 := by
  have hr' : (0 : ℝ) < r := by exact_mod_cast hr
  have hx' : (0 : ℝ) < x := by exact_mod_cast hx
  have hrx' : (r : ℝ) ≤ x := by exact_mod_cast hrx
  have hα0 := Real.sqrt_nonneg ((n : ℝ) / r)
  have hα2 : Real.sqrt ((n : ℝ) / r) ^ 2 = (n : ℝ) / r :=
    Real.sq_sqrt (by positivity)
  generalize hα : Real.sqrt ((n : ℝ) / r) = α at hlo hhi hα0 hα2
  have hn : (n : ℝ) = r * α ^ 2 := by
    rw [hα2]
    field_simp
  have hs : Real.sqrt ((r : ℝ) * n) = r * α := by
    have h : (r : ℝ) * n = (r * α) ^ 2 := by
      rw [hn]
      ring
    rw [h, Real.sqrt_sq (mul_nonneg hr'.le hα0)]
  have hd : ((x : ℝ) - α) ^ 2 ≤ 1 := by nlinarith
  have e : (r : ℝ) * x + n / x = 2 * r * α + r * ((x : ℝ) - α) ^ 2 / x := by
    rw [hn]
    field_simp
    ring
  have hpos : 0 ≤ (r : ℝ) * ((x : ℝ) - α) ^ 2 / x := by positivity
  have hle1 : (r : ℝ) * ((x : ℝ) - α) ^ 2 / x ≤ 1 := by
    rw [div_le_one hx']
    have := mul_le_mul_of_nonneg_left hd hr'.le
    linarith
  have hq1 : ((n / x : ℕ) : ℝ) ≤ (n : ℝ) / x := Nat.cast_div_le
  have hq2 := natDiv_cast_lt n x hx
  have hcast : ((r * x + n / x : ℕ) : ℝ) = r * x + ((n / x : ℕ) : ℝ) := by
    rw [Nat.cast_add, Nat.cast_mul]
  rw [hcast, hs, abs_le]
  constructor <;> linarith

/-- The floor-root bracket: `X ≤ √(n/r) < X + 1` for `X = isqrt ⌊n/r⌋`. -/
theorem sqrtDivFloor_bounds (r n : ℕ) (hr : 1 ≤ r) :
    ((Nat.sqrt (n / r) : ℕ) : ℝ) ≤ Real.sqrt ((n : ℝ) / r) ∧
      Real.sqrt ((n : ℝ) / r) < ((Nat.sqrt (n / r) : ℕ) : ℝ) + 1 := by
  have hr0 : 0 < r := hr
  constructor
  · have h1 : ((Nat.sqrt (n / r) : ℕ) : ℝ) ^ 2 ≤ (n : ℝ) / r := by
      have h := Nat.sqrt_le' (n / r)
      have h' : ((Nat.sqrt (n / r) ^ 2 : ℕ) : ℝ) ≤ ((n / r : ℕ) : ℝ) := by
        exact_mod_cast h
      push_cast at h'
      exact h'.trans Nat.cast_div_le
    exact (le_abs_self _).trans (Real.abs_le_sqrt h1)
  · have hlt := Nat.lt_succ_sqrt (n / r)
    have h2 : (n / r : ℕ) + 1 ≤
        (Nat.sqrt (n / r) + 1) * (Nat.sqrt (n / r) + 1) := hlt
    have h3 : ((n / r : ℕ) : ℝ) + 1 ≤ (((Nat.sqrt (n / r) : ℕ) : ℝ) + 1) ^ 2 := by
      have h' : (((n / r : ℕ) + 1 : ℕ) : ℝ) ≤
          (((Nat.sqrt (n / r) + 1) * (Nat.sqrt (n / r) + 1) : ℕ) : ℝ) := by
        exact_mod_cast h2
      push_cast at h'
      nlinarith [h']
    have h4 := natDiv_cast_lt n r hr0
    rw [Real.sqrt_lt' (by positivity)]
    linarith

/-- `Q⁻ = r X⁻ + ⌊n / X⁻⌋` is within `1` of `2√(rn)` when `r ≤ X⁻`. -/
theorem rootQ_minus_abs_le (r n : ℕ) (hr : 1 ≤ r)
    (hX : r ≤ Nat.sqrt (n / r)) :
    |((r * Nat.sqrt (n / r) + n / Nat.sqrt (n / r) : ℕ) : ℝ) -
        2 * Real.sqrt ((r : ℝ) * n)| ≤ 1 := by
  obtain ⟨h1, h2⟩ := sqrtDivFloor_bounds r n hr
  exact balancedQ_abs_le r n _ hr (le_trans hr hX) hX (by linarith) (by linarith)

/-- `Q⁺ = r X⁺ + ⌊n / X⁺⌋` is within `1` of `2√(rn)` when `r ≤ X⁺`. -/
theorem rootQ_plus_abs_le (r n : ℕ) (hr : 1 ≤ r)
    (hX : r ≤ Nat.sqrt (n / r) + 1) :
    |((r * (Nat.sqrt (n / r) + 1) + n / (Nat.sqrt (n / r) + 1) : ℕ) : ℝ) -
        2 * Real.sqrt ((r : ℝ) * n)| ≤ 1 := by
  obtain ⟨h1, h2⟩ := sqrtDivFloor_bounds r n hr
  exact balancedQ_abs_le r n _ hr (by omega) hX
    (by push_cast; linarith) (by push_cast; linarith)

/-- **Displacement of a balanced quantity between two thresholds.** If two
real quantities are each within `1` of `2√(r n_i)`, they differ by at most
`2 + r(n₁ - n₀)/√(r n₀)`. -/
theorem rootQ_displacement (r n0 n1 : ℕ) (Q0 Q1 : ℝ)
    (hr : 1 ≤ r) (hn0 : 1 ≤ n0) (h01 : n0 ≤ n1)
    (h0 : |Q0 - 2 * Real.sqrt ((r : ℝ) * n0)| ≤ 1)
    (h1 : |Q1 - 2 * Real.sqrt ((r : ℝ) * n1)| ≤ 1) :
    |Q1 - Q0| ≤
      2 + (r : ℝ) * ((n1 : ℝ) - n0) / Real.sqrt ((r : ℝ) * n0) := by
  have hrr : (0 : ℝ) < r := by exact_mod_cast hr
  have hn0r : (0 : ℝ) < n0 := by exact_mod_cast hn0
  have h01r : (n0 : ℝ) ≤ n1 := by exact_mod_cast h01
  have ha : 0 < Real.sqrt ((r : ℝ) * n0) := Real.sqrt_pos.mpr (mul_pos hrr hn0r)
  have hab : Real.sqrt ((r : ℝ) * n0) ≤ Real.sqrt ((r : ℝ) * n1) :=
    Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left h01r hrr.le)
  have hsa := Real.sq_sqrt (mul_pos hrr hn0r).le
  have hsb := Real.sq_sqrt (by positivity : (0 : ℝ) ≤ (r : ℝ) * n1)
  rw [abs_le] at h0 h1
  have key : 2 * (Real.sqrt ((r : ℝ) * n1) - Real.sqrt ((r : ℝ) * n0)) ≤
      (r : ℝ) * ((n1 : ℝ) - n0) / Real.sqrt ((r : ℝ) * n0) := by
    rw [le_div_iff₀ ha]
    nlinarith [sq_nonneg (Real.sqrt ((r : ℝ) * n1) - Real.sqrt ((r : ℝ) * n0))]
  rw [abs_le]
  constructor <;> linarith [key, hab]

/-- Root-edge displacement for `Q⁻`: both thresholds satisfy `r ≤ X⁻`. -/
theorem rootQ_minus_displacement (r n0 n1 : ℕ)
    (hr : 1 ≤ r) (hn0 : 1 ≤ n0) (h01 : n0 ≤ n1)
    (hX0 : r ≤ Nat.sqrt (n0 / r)) (hX1 : r ≤ Nat.sqrt (n1 / r)) :
    |((r * Nat.sqrt (n1 / r) + n1 / Nat.sqrt (n1 / r) : ℕ) : ℝ) -
        ((r * Nat.sqrt (n0 / r) + n0 / Nat.sqrt (n0 / r) : ℕ) : ℝ)| ≤
      2 + (r : ℝ) * ((n1 : ℝ) - n0) / Real.sqrt ((r : ℝ) * n0) :=
  rootQ_displacement r n0 n1 _ _ hr hn0 h01
    (rootQ_minus_abs_le r n0 hr hX0) (rootQ_minus_abs_le r n1 hr hX1)

/-- Root-edge displacement for `Q⁺`. -/
theorem rootQ_plus_displacement (r n0 n1 : ℕ)
    (hr : 1 ≤ r) (hn0 : 1 ≤ n0) (h01 : n0 ≤ n1)
    (hX0 : r ≤ Nat.sqrt (n0 / r) + 1) (hX1 : r ≤ Nat.sqrt (n1 / r) + 1) :
    |((r * (Nat.sqrt (n1 / r) + 1) + n1 / (Nat.sqrt (n1 / r) + 1) : ℕ) : ℝ) -
        ((r * (Nat.sqrt (n0 / r) + 1) + n0 / (Nat.sqrt (n0 / r) + 1) : ℕ) : ℝ)| ≤
      2 + (r : ℝ) * ((n1 : ℝ) - n0) / Real.sqrt ((r : ℝ) * n0) :=
  rootQ_displacement r n0 n1 _ _ hr hn0 h01
    (rootQ_plus_abs_le r n0 hr hX0) (rootQ_plus_abs_le r n1 hr hX1)

end Paired
end DirichletDivisor
