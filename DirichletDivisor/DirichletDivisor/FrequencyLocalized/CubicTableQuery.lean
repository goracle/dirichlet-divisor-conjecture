module

public import DirichletDivisor.FrequencyLocalized.CubicTableGridCount

@[expose] public section

set_option linter.style.whitespace false

/-!
# Query cost of the cubic table interpolation (WP C8)

The offset polynomial `Q = δ₁X + δ₂X² + δ₃X³` has degree at most `3`, so `Qⁿ` has degree at most
`3n` and the Taylor interpolation of `polyInterpApprox` only reads the table moments
`∑ k^{l+r} e(P₀(k))` with `r ≤ 3n ≤ 3D - 3`.  Hence one query needs

* the `3D` table entries `polyExpSum N (l+r) P₀`, `r < 3D`, at a single grid polynomial `P₀`, and
* at most `3 D²` multiply-add terms (`∑_{n<D} (3n+1)`).
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem cubicOffsetPoly_natDegree_le (a b c : ℝ) : (cubicOffsetPoly a b c).natDegree ≤ 3 := by
  unfold cubicOffsetPoly
  compute_degree

theorem cubicOffsetPoly_pow_natDegree_le (a b c : ℝ) (n : ℕ) :
    ((cubicOffsetPoly a b c) ^ n).natDegree ≤ 3 * n := by
  have h := Polynomial.natDegree_pow_le (p := cubicOffsetPoly a b c) (n := n)
  have h3 := cubicOffsetPoly_natDegree_le a b c
  calc ((cubicOffsetPoly a b c) ^ n).natDegree
      ≤ n * (cubicOffsetPoly a b c).natDegree := h
    _ ≤ n * 3 := Nat.mul_le_mul_left n h3
    _ = 3 * n := by ring

/-- The interpolation approximant only uses the moments `r ≤ 3n` at the `n`-th Taylor order. -/
theorem polyInterpApprox_cubic_range (N l D : ℕ) (P₀ : ℝ[X]) (a b c : ℝ) :
    polyInterpApprox N l D P₀ (cubicOffsetPoly a b c) =
      ∑ n ∈ Finset.range D,
        ((2 * (Real.pi : ℂ) * Complex.I) ^ n / (n.factorial : ℂ)) *
          ∑ r ∈ Finset.range (3 * n + 1),
            ((((cubicOffsetPoly a b c) ^ n).coeff r : ℝ) : ℂ) * polyExpSum N (l + r) P₀ := by
  unfold polyInterpApprox
  refine Finset.sum_congr rfl (fun n _ => ?_)
  congr 1
  apply Finset.sum_subset
  · intro r hr
    rw [Finset.mem_range] at hr ⊢
    have := cubicOffsetPoly_pow_natDegree_le a b c n
    omega
  · intro r _ hr
    rw [Finset.mem_range] at hr
    have hlt : ((cubicOffsetPoly a b c) ^ n).natDegree < r := by omega
    rw [Polynomial.coeff_eq_zero_of_natDegree_lt hlt]
    simp

/-- Every moment index read by a query is `< 3D`. -/
theorem interp_moment_index_lt (D n r : ℕ) (hn : n < D) (hr : r ∈ Finset.range (3 * n + 1)) :
    r < 3 * D := by
  rw [Finset.mem_range] at hr
  omega

/-- Number of multiply-add terms of one interpolation query. -/
theorem cubic_interp_term_count_le (D : ℕ) :
    ∑ n ∈ Finset.range D, (3 * n + 1) ≤ 3 * D ^ 2 := by
  induction D with
  | zero => simp
  | succ d ih =>
    rw [Finset.sum_range_succ]
    nlinarith [ih]

end ThreeTen
end DirichletDivisor
