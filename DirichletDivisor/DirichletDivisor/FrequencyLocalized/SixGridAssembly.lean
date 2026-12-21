module

public import DirichletDivisor.FrequencyLocalized.SixGridCellOffset
public import DirichletDivisor.FrequencyLocalized.CubicTableGrid

@[expose] public section

set_option linter.style.whitespace false

/-!
# Assembly: interpolation error for the six-variable table (Hiary §4.4)

The offset polynomial of a query relative to its grid point is
`δ₁ x + δ₂ x² + δ₃ x³ + Σ_{s<S} e_s x^{s+4}`, where `e_s = τ η_{s+1}(ρ,γ) - τ' η_{s+1}(ρ',γ')`.
If the three low coefficients satisfy `2π|δ_i| N^i ≤ 1/16` and each higher one satisfies
`2π|e_s| N^{s+4} ≤ c` with `S c ≤ 1/4`, the offset phase is `≤ 7/16 ≤ 1/2` on `k < N`, and
`polyExpSum_interp_error` gives the table error `≤ 2 N^{l+1} (1/2)^D`.
`six_cell_term_le` supplies each hypothesis on `e_s`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Polynomial

noncomputable def sixOffsetPoly (S : ℕ) (d1 d2 d3 : ℝ) (e : ℕ → ℝ) : ℝ[X] :=
  cubicOffsetPoly d1 d2 d3 + ∑ s ∈ Finset.range S, Polynomial.C (e s) * Polynomial.X ^ (s + 4)

theorem sixOffsetPoly_eval (S : ℕ) (d1 d2 d3 : ℝ) (e : ℕ → ℝ) (x : ℝ) :
    (sixOffsetPoly S d1 d2 d3 e).eval x =
      d1 * x + d2 * x ^ 2 + d3 * x ^ 3 + ∑ s ∈ Finset.range S, e s * x ^ (s + 4) := by
  unfold sixOffsetPoly
  rw [Polynomial.eval_add, cubicOffsetPoly_eval]
  first
    | rw [Polynomial.eval_finsetSum]
    | rw [Polynomial.eval_finset_sum]
  simp only [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_pow, Polynomial.eval_X]

theorem sixOffset_phase_le (N S : ℕ) (d1 d2 d3 c : ℝ) (e : ℕ → ℝ)
    (hd1 : 2 * Real.pi * |d1| * (N : ℝ) ≤ 1 / 16)
    (hd2 : 2 * Real.pi * |d2| * (N : ℝ) ^ 2 ≤ 1 / 16)
    (hd3 : 2 * Real.pi * |d3| * (N : ℝ) ^ 3 ≤ 1 / 16)
    (he : ∀ s ∈ Finset.range S, 2 * Real.pi * |e s| * (N : ℝ) ^ (s + 4) ≤ c)
    (hSc : (S : ℝ) * c ≤ 1 / 4) :
    ∀ k ∈ Finset.range N,
      2 * Real.pi * |(sixOffsetPoly S d1 d2 d3 e).eval (k : ℝ)| ≤ 7 / 16 := by
  intro k hk
  have hkN : (k : ℝ) ≤ (N : ℝ) := by exact_mod_cast (Finset.mem_range.mp hk).le
  have hk0 : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
  have hπ := Real.pi_pos
  rw [sixOffsetPoly_eval]
  have t1 : 2 * Real.pi * |d1 * (k : ℝ)| ≤ 1 / 16 := by
    rw [abs_mul, abs_of_nonneg hk0]
    calc 2 * Real.pi * (|d1| * (k : ℝ)) ≤ 2 * Real.pi * (|d1| * (N : ℝ)) := by gcongr
      _ = 2 * Real.pi * |d1| * (N : ℝ) := by ring
      _ ≤ 1 / 16 := hd1
  have t2 : 2 * Real.pi * |d2 * (k : ℝ) ^ 2| ≤ 1 / 16 := by
    rw [abs_mul, abs_of_nonneg (pow_nonneg hk0 2)]
    calc 2 * Real.pi * (|d2| * (k : ℝ) ^ 2) ≤ 2 * Real.pi * (|d2| * (N : ℝ) ^ 2) := by gcongr
      _ = 2 * Real.pi * |d2| * (N : ℝ) ^ 2 := by ring
      _ ≤ 1 / 16 := hd2
  have t3 : 2 * Real.pi * |d3 * (k : ℝ) ^ 3| ≤ 1 / 16 := by
    rw [abs_mul, abs_of_nonneg (pow_nonneg hk0 3)]
    calc 2 * Real.pi * (|d3| * (k : ℝ) ^ 3) ≤ 2 * Real.pi * (|d3| * (N : ℝ) ^ 3) := by gcongr
      _ = 2 * Real.pi * |d3| * (N : ℝ) ^ 3 := by ring
      _ ≤ 1 / 16 := hd3
  have ts : 2 * Real.pi * |∑ s ∈ Finset.range S, e s * (k : ℝ) ^ (s + 4)| ≤ (S : ℝ) * c := by
    calc 2 * Real.pi * |∑ s ∈ Finset.range S, e s * (k : ℝ) ^ (s + 4)|
        ≤ 2 * Real.pi * ∑ s ∈ Finset.range S, |e s * (k : ℝ) ^ (s + 4)| :=
          mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by positivity)
      _ = ∑ s ∈ Finset.range S, 2 * Real.pi * |e s * (k : ℝ) ^ (s + 4)| := by
          rw [Finset.mul_sum]
      _ ≤ ∑ s ∈ Finset.range S, c := by
          apply Finset.sum_le_sum
          intro s hs
          rw [abs_mul, abs_of_nonneg (pow_nonneg hk0 _)]
          calc 2 * Real.pi * (|e s| * (k : ℝ) ^ (s + 4))
              ≤ 2 * Real.pi * (|e s| * (N : ℝ) ^ (s + 4)) := by gcongr
            _ = 2 * Real.pi * |e s| * (N : ℝ) ^ (s + 4) := by ring
            _ ≤ c := he s hs
      _ = (S : ℝ) * c := by
          rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  have i1 := abs_add_le (d1 * (k : ℝ) + d2 * (k : ℝ) ^ 2 + d3 * (k : ℝ) ^ 3)
    (∑ s ∈ Finset.range S, e s * (k : ℝ) ^ (s + 4))
  have i2 := abs_add_le (d1 * (k : ℝ) + d2 * (k : ℝ) ^ 2) (d3 * (k : ℝ) ^ 3)
  have i3 := abs_add_le (d1 * (k : ℝ)) (d2 * (k : ℝ) ^ 2)
  have hsum : |d1 * (k : ℝ) + d2 * (k : ℝ) ^ 2 + d3 * (k : ℝ) ^ 3 +
        ∑ s ∈ Finset.range S, e s * (k : ℝ) ^ (s + 4)| ≤
      |d1 * (k : ℝ)| + |d2 * (k : ℝ) ^ 2| + |d3 * (k : ℝ) ^ 3| +
        |∑ s ∈ Finset.range S, e s * (k : ℝ) ^ (s + 4)| := by linarith
  calc 2 * Real.pi * |d1 * (k : ℝ) + d2 * (k : ℝ) ^ 2 + d3 * (k : ℝ) ^ 3 +
        ∑ s ∈ Finset.range S, e s * (k : ℝ) ^ (s + 4)|
      ≤ 2 * Real.pi * (|d1 * (k : ℝ)| + |d2 * (k : ℝ) ^ 2| + |d3 * (k : ℝ) ^ 3| +
        |∑ s ∈ Finset.range S, e s * (k : ℝ) ^ (s + 4)|) :=
        mul_le_mul_of_nonneg_left hsum (by positivity)
    _ = 2 * Real.pi * |d1 * (k : ℝ)| + 2 * Real.pi * |d2 * (k : ℝ) ^ 2| +
        2 * Real.pi * |d3 * (k : ℝ) ^ 3| +
        2 * Real.pi * |∑ s ∈ Finset.range S, e s * (k : ℝ) ^ (s + 4)| := by ring
    _ ≤ 7 / 16 := by linarith

/-- **Six-variable table interpolation error.** -/
theorem six_table_interp_error (N l D S : ℕ) (P₀ : ℝ[X]) (d1 d2 d3 c : ℝ) (e : ℕ → ℝ)
    (hd1 : 2 * Real.pi * |d1| * (N : ℝ) ≤ 1 / 16)
    (hd2 : 2 * Real.pi * |d2| * (N : ℝ) ^ 2 ≤ 1 / 16)
    (hd3 : 2 * Real.pi * |d3| * (N : ℝ) ^ 3 ≤ 1 / 16)
    (he : ∀ s ∈ Finset.range S, 2 * Real.pi * |e s| * (N : ℝ) ^ (s + 4) ≤ c)
    (hSc : (S : ℝ) * c ≤ 1 / 4) :
    ‖polyExpSum N l (P₀ + sixOffsetPoly S d1 d2 d3 e) -
        polyInterpApprox N l D P₀ (sixOffsetPoly S d1 d2 d3 e)‖ ≤
      2 * (N : ℝ) ^ (l + 1) * (1 / 2) ^ D := by
  have hD : (1 : ℝ) ≤ (D.succ : ℝ) := by exact_mod_cast Nat.succ_pos D
  have hρ : (7 / 16 : ℝ) / (D.succ : ℝ) ≤ 1 / 2 := by
    have : (7 / 16 : ℝ) / (D.succ : ℝ) ≤ 7 / 16 := div_le_self (by norm_num) hD
    linarith
  have herr := polyExpSum_interp_error N l D P₀ (sixOffsetPoly S d1 d2 d3 e) (7 / 16) hρ
    (sixOffset_phase_le N S d1 d2 d3 c e hd1 hd2 hd3 he hSc)
  refine le_trans herr ?_
  have hfact : (1 : ℝ) ≤ (D.factorial : ℝ) :=
    Nat.one_le_cast.2 (Nat.one_le_iff_ne_zero.2 (Nat.factorial_ne_zero D))
  have hpow : ((7 / 16 : ℝ)) ^ D ≤ (1 / 2 : ℝ) ^ D :=
    pow_le_pow_left₀ (by norm_num) (by norm_num) D
  have hdiv : ((7 / 16 : ℝ)) ^ D / (D.factorial : ℝ) ≤ (1 / 2 : ℝ) ^ D :=
    le_trans (div_le_self (by positivity) hfact) hpow
  have hN : (0 : ℝ) ≤ (N : ℝ) ^ (l + 1) := by positivity
  calc (N : ℝ) ^ (l + 1) * ((7 / 16 : ℝ) ^ D / (D.factorial : ℝ) * 2)
      ≤ (N : ℝ) ^ (l + 1) * ((1 / 2 : ℝ) ^ D * 2) := by gcongr
    _ = 2 * (N : ℝ) ^ (l + 1) * (1 / 2) ^ D := by ring

end ThreeTen
end DirichletDivisor
