module

public import DirichletDivisor.FrequencyLocalized.SixGridEtaLipschitz

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase offset inside one cell of the six-variable grid (Hiary §4.4)

Take Hiary's grid spacings `1/(16π M^i)` (`β_i`), `1/(16π M²)` (`τ`), `1/(16π N M)` (`ρ`),
`M/(16π N)` (`γ`), refined by a factor `Q` (the paper's `Q = 1`; we allow `Q = O(ν^c)`, which
only costs a polylog factor in the table size, because our Lipschitz bound carries the series
length `L`).  A query point differs from its nearest grid point by at most half a spacing.
Then the contribution of the term `τ η_{s+1}(ρ,γ) k^{s+4}` to the phase offset, for `0 ≤ k ≤ M`,
is at most `L² (S+2) / (32 Q)`, uniformly in `s + 1 ≤ S`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem six_cell_term_le (s L S : ℕ) (z : ℕ → ℝ) (hz : ∀ l, |z l| ≤ 1 / 2)
    (Q M N k tau tau' rho rho' ga ga' : ℝ) (hQ : 0 < Q) (hM : 1 ≤ M) (hN : 0 < N)
    (hk0 : 0 ≤ k) (hkM : k ≤ M) (hL : 1 ≤ L) (hsS : s + 1 ≤ S)
    (hrho : |rho| ≤ 1 / M ^ 2) (hrho' : |rho'| ≤ 1 / M ^ 2)
    (hga : |ga| ≤ 1) (hga' : |ga'| ≤ 1) (htau' : |tau'| ≤ N / M ^ 3)
    (dt : |tau - tau'| ≤ 1 / (32 * Real.pi * Q * M ^ 2))
    (dr : |rho - rho'| ≤ 1 / (32 * Real.pi * Q * N * M))
    (dg : |ga - ga'| ≤ M / (32 * Real.pi * Q * N)) :
    |2 * Real.pi * k ^ (s + 4) *
        (tau * etaS s L z rho ga - tau' * etaS s L z rho' ga')| ≤
      (L : ℝ) ^ 2 * ((S : ℝ) + 2) / (32 * Q) := by
  have hM0 : 0 < M := by linarith
  have hπ : 0 < Real.pi := Real.pi_pos
  have hπ0 : Real.pi ≠ 0 := hπ.ne'
  have hQ0 : Q ≠ 0 := hQ.ne'
  have hN0 : N ≠ 0 := hN.ne'
  have hM00 : M ≠ 0 := hM0.ne'
  have hL0 : (0 : ℝ) ≤ L := Nat.cast_nonneg L
  have key := abs_tau_etaS_sub_le s L z hz (1 / M ^ 2) (N / M ^ 3) tau tau' rho rho' ga ga'
    hrho hrho' hga hga' htau'
  rw [pow_succ (1 / M ^ 2) s] at key
  have step : |tau * etaS s L z rho ga - tau' * etaS s L z rho' ga'| ≤
      1 / (32 * Real.pi * Q * M ^ 2) * ((1 / M ^ 2) ^ s * (1 / M ^ 2) * ((L : ℝ) / 2)) +
        N / M ^ 3 * (((s : ℝ) + 1) * (1 / M ^ 2) ^ s * ((L : ℝ) / 2) *
            (1 / (32 * Real.pi * Q * N * M)) +
          (1 / M ^ 2) ^ s * (1 / M ^ 2) *
            (((L : ℝ) * L / 2) * (M / (32 * Real.pi * Q * N)))) := by
    refine le_trans key ?_
    gcongr
  have hA : M ^ s * (1 / M ^ 2) ^ s ≤ 1 := by
    rw [← mul_pow]
    apply pow_le_one₀ (by positivity)
    rw [mul_one_div, div_le_one (by positivity)]
    nlinarith
  have hk : k ^ (s + 4) ≤ M ^ (s + 4) := pow_le_pow_left₀ hk0 hkM _
  have hpos : 0 ≤ 2 * Real.pi * k ^ (s + 4) := by positivity
  rw [abs_mul, abs_of_nonneg hpos]
  have h1 : 2 * Real.pi * k ^ (s + 4) *
        |tau * etaS s L z rho ga - tau' * etaS s L z rho' ga'| ≤
      2 * Real.pi * M ^ (s + 4) *
        (1 / (32 * Real.pi * Q * M ^ 2) * ((1 / M ^ 2) ^ s * (1 / M ^ 2) * ((L : ℝ) / 2)) +
          N / M ^ 3 * (((s : ℝ) + 1) * (1 / M ^ 2) ^ s * ((L : ℝ) / 2) *
              (1 / (32 * Real.pi * Q * N * M)) +
            (1 / M ^ 2) ^ s * (1 / M ^ 2) *
              (((L : ℝ) * L / 2) * (M / (32 * Real.pi * Q * N))))) := by
    refine mul_le_mul ?_ step (abs_nonneg _) (by positivity)
    exact mul_le_mul_of_nonneg_left hk (by positivity)
  have heq : 2 * Real.pi * M ^ (s + 4) *
        (1 / (32 * Real.pi * Q * M ^ 2) * ((1 / M ^ 2) ^ s * (1 / M ^ 2) * ((L : ℝ) / 2)) +
          N / M ^ 3 * (((s : ℝ) + 1) * (1 / M ^ 2) ^ s * ((L : ℝ) / 2) *
              (1 / (32 * Real.pi * Q * N * M)) +
            (1 / M ^ 2) ^ s * (1 / M ^ 2) *
              (((L : ℝ) * L / 2) * (M / (32 * Real.pi * Q * N))))) =
      (M ^ s * (1 / M ^ 2) ^ s) * ((L : ℝ) + ((s : ℝ) + 1) * L + (L : ℝ) * L) / (32 * Q) := by
    rw [pow_add M s 4]
    generalize M ^ s = A
    generalize (1 / M ^ 2) ^ s = B
    field_simp
    ring
  have hsS' : (s : ℝ) + 1 ≤ S := by exact_mod_cast hsS
  have hL1 : (1 : ℝ) ≤ L := by exact_mod_cast hL
  have hS0 : (0 : ℝ) ≤ S := by linarith [Nat.cast_nonneg (α := ℝ) s]
  have hstuff : (L : ℝ) + ((s : ℝ) + 1) * L + (L : ℝ) * L ≤ (L : ℝ) ^ 2 * ((S : ℝ) + 2) := by
    have a1 : ((s : ℝ) + 1) * L ≤ (S : ℝ) * L := mul_le_mul_of_nonneg_right hsS' hL0
    have a2 : (S : ℝ) * L ≤ (S : ℝ) * (L * L) := by
      apply mul_le_mul_of_nonneg_left _ hS0
      nlinarith
    nlinarith
  have hstuff0 : 0 ≤ (L : ℝ) + ((s : ℝ) + 1) * L + (L : ℝ) * L := by positivity
  have h2 : (M ^ s * (1 / M ^ 2) ^ s) * ((L : ℝ) + ((s : ℝ) + 1) * L + (L : ℝ) * L) / (32 * Q) ≤
      (L : ℝ) ^ 2 * ((S : ℝ) + 2) / (32 * Q) := by
    apply div_le_div_of_nonneg_right _ (by positivity)
    calc (M ^ s * (1 / M ^ 2) ^ s) * ((L : ℝ) + ((s : ℝ) + 1) * L + (L : ℝ) * L)
        ≤ 1 * ((L : ℝ) + ((s : ℝ) + 1) * L + (L : ℝ) * L) :=
          mul_le_mul_of_nonneg_right hA hstuff0
      _ ≤ (L : ℝ) ^ 2 * ((S : ℝ) + 2) := by linarith
  calc 2 * Real.pi * k ^ (s + 4) *
        |tau * etaS s L z rho ga - tau' * etaS s L z rho' ga'|
      ≤ _ := h1
    _ = _ := heq
    _ ≤ _ := h2

end ThreeTen
end DirichletDivisor
