module

public import DirichletDivisor.FrequencyLocalized.CubicTableEntryError

@[expose] public section

set_option linter.style.whitespace false

/-!
# Query error when the Taylor coefficients are themselves approximate (WP C8/C9)

`cubicQueryApprox` multiplies the stored entries by the exact real numbers
`c_{n,r} = (2π i)^n/n! · coeff_r(Qⁿ)`.  A machine computes approximations `ĉ_{n,r}`.  If every
`‖ĉ_{n,r} - c_{n,r}‖ ≤ εc` and every stored entry has `‖T r‖ ≤ Mx`, the query changes by at most
`3 D² · εc · Mx` (there are at most `3D²` coefficient terms, `cubic_interp_term_count_le`).

* `cubicQueryCoeff`, `queryFromCoeffs`, `cubicQueryApprox_eq_coeffs`;
* `queryFromCoeffs_sub_le`: the perturbation bound;
* `polyExpSum_norm_le`: `‖∑_{k<N} k^m e(P(k))‖ ≤ N^{m+1}` (bounds `Mx`);
* `cubicQuery_coeff_total_error`: the full bound with approximate coefficients.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- The exact Taylor coefficient `(2πi)^n/n! · coeff_r (Qⁿ)`. -/
noncomputable def cubicQueryCoeff (δ₁ δ₂ δ₃ : ℝ) (n r : ℕ) : ℂ :=
  ((2 * (Real.pi : ℂ) * Complex.I) ^ n / (n.factorial : ℂ)) *
    ((((cubicOffsetPoly δ₁ δ₂ δ₃) ^ n).coeff r : ℝ) : ℂ)

/-- A query evaluated from a table of coefficients `c n r`. -/
def queryFromCoeffs (D : ℕ) (c : ℕ → ℕ → ℂ) (T : ℕ → ℂ) : ℂ :=
  ∑ n ∈ Finset.range D, ∑ r ∈ Finset.range (3 * n + 1), c n r * T r

theorem cubicQueryApprox_eq_coeffs (D : ℕ) (δ₁ δ₂ δ₃ : ℝ) (T : ℕ → ℂ) :
    cubicQueryApprox D δ₁ δ₂ δ₃ T = queryFromCoeffs D (cubicQueryCoeff δ₁ δ₂ δ₃) T := by
  unfold cubicQueryApprox queryFromCoeffs cubicQueryCoeff
  refine Finset.sum_congr rfl fun n _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  ring

theorem queryFromCoeffs_sub_le (D : ℕ) (c c' : ℕ → ℕ → ℂ) (T : ℕ → ℂ) (εc Mx : ℝ)
    (hc : ∀ n < D, ∀ r < 3 * n + 1, ‖c' n r - c n r‖ ≤ εc)
    (hT : ∀ r < 3 * D, ‖T r‖ ≤ Mx) :
    ‖queryFromCoeffs D c' T - queryFromCoeffs D c T‖ ≤ εc * Mx * (3 * (D : ℝ) ^ 2) := by
  unfold queryFromCoeffs
  rw [← Finset.sum_sub_distrib]
  have h1 : ∀ n ∈ Finset.range D,
      ‖∑ r ∈ Finset.range (3 * n + 1), c' n r * T r -
          ∑ r ∈ Finset.range (3 * n + 1), c n r * T r‖ ≤ εc * Mx * (3 * (n : ℝ) + 1) := by
    intro n hn
    have hnD := Finset.mem_range.1 hn
    rw [← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans ?_
    calc ∑ r ∈ Finset.range (3 * n + 1), ‖c' n r * T r - c n r * T r‖
        ≤ ∑ r ∈ Finset.range (3 * n + 1), εc * Mx := by
          refine Finset.sum_le_sum fun r hr => ?_
          have hr' := Finset.mem_range.1 hr
          rw [← sub_mul, norm_mul]
          have hεc : 0 ≤ εc := le_trans (norm_nonneg _) (hc n hnD r hr')
          exact mul_le_mul (hc n hnD r hr') (hT r (by omega)) (norm_nonneg _) hεc
      _ = εc * Mx * (3 * (n : ℝ) + 1) := by
          rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
          push_cast
          ring
  refine (norm_sum_le _ _).trans ((Finset.sum_le_sum h1).trans ?_)
  rw [← Finset.mul_sum]
  have hsum := cubic_interp_term_count_le D
  have hsumR : ∑ n ∈ Finset.range D, (3 * (n : ℝ) + 1) ≤ 3 * (D : ℝ) ^ 2 := by
    exact_mod_cast hsum
  by_cases hD : D = 0
  · subst hD
    simp
  · have hεM : 0 ≤ εc * Mx := by
      have hc0 := hc 0 (Nat.pos_of_ne_zero hD) 0 (by omega)
      have hT0 := hT 0 (by omega)
      exact mul_nonneg (le_trans (norm_nonneg _) hc0) (le_trans (norm_nonneg _) hT0)
    exact mul_le_mul_of_nonneg_left hsumR hεM

theorem polyExpSum_norm_le (N m : ℕ) (P : ℝ[X]) : ‖polyExpSum N m P‖ ≤ (N : ℝ) ^ (m + 1) := by
  unfold polyExpSum
  refine (norm_sum_le _ _).trans ?_
  calc ∑ k ∈ Finset.range N, ‖(((k : ℝ) : ℂ)) ^ m * unitPhase (P.eval (k : ℝ))‖
      ≤ ∑ k ∈ Finset.range N, (N : ℝ) ^ m := by
        refine Finset.sum_le_sum fun k hk => ?_
        rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs,
          abs_of_nonneg (Nat.cast_nonneg _), unitPhase_norm, mul_one]
        have h : (k : ℝ) ≤ N := by exact_mod_cast (Finset.mem_range.1 hk).le
        exact pow_le_pow_left₀ (Nat.cast_nonneg _) h m
    _ = (N : ℝ) ^ (m + 1) := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, pow_succ]
        ring

/-- **Query error with approximate coefficients and approximate entries.** -/
theorem cubicQuery_coeff_total_error (N l D : ℕ) (hN : 1 ≤ N) (P₀ : ℝ[X])
    (s δ₁ δ₂ δ₃ : ℝ) (hs : 3 * Real.pi * s ≤ 1 / 2)
    (h1 : |δ₁| * (N : ℝ) ≤ s / 2) (h2 : |δ₂| * (N : ℝ) ^ 2 ≤ s / 2)
    (h3 : |δ₃| * (N : ℝ) ^ 3 ≤ s / 2)
    (T : ℕ → ℂ) (η : ℝ) (hη : 0 ≤ η)
    (hT : ∀ r < 3 * D, ‖T r - polyExpSum N (l + r) P₀‖ ≤ η)
    (c' : ℕ → ℕ → ℂ) (εc : ℝ)
    (hc : ∀ n < D, ∀ r < 3 * n + 1, ‖c' n r - cubicQueryCoeff δ₁ δ₂ δ₃ n r‖ ≤ εc) :
    ‖queryFromCoeffs D c' T - polyExpSum N l (P₀ + cubicOffsetPoly δ₁ δ₂ δ₃)‖ ≤
      2 * η + 2 * (N : ℝ) ^ (l + 1) * (1 / 2) ^ D +
        εc * ((N : ℝ) ^ (l + 3 * D + 1) + η) * (3 * (D : ℝ) ^ 2) := by
  have hN' : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  have hbase := cubicQuery_total_error N l D hN P₀ s δ₁ δ₂ δ₃ hs h1 h2 h3 T η hη hT
  rw [cubicQueryApprox_eq_coeffs] at hbase
  have hM : ∀ r < 3 * D, ‖T r‖ ≤ (N : ℝ) ^ (l + 3 * D + 1) + η := by
    intro r hr
    have e := hT r hr
    have hS := polyExpSum_norm_le N (l + r) P₀
    have hmono : (N : ℝ) ^ (l + r + 1) ≤ (N : ℝ) ^ (l + 3 * D + 1) :=
      pow_le_pow_right₀ hN' (by omega)
    have := norm_le_norm_add_norm_sub' (T r) (polyExpSum N (l + r) P₀)
    linarith
  have hpert := queryFromCoeffs_sub_le D (cubicQueryCoeff δ₁ δ₂ δ₃) c' T εc _
    (fun n hn r hr => hc n hn r hr) hM
  have step := norm_sub_le_norm_sub_add_norm_sub (queryFromCoeffs D c' T)
    (queryFromCoeffs D (cubicQueryCoeff δ₁ δ₂ δ₃) T)
    (polyExpSum N l (P₀ + cubicOffsetPoly δ₁ δ₂ δ₃))
  linarith

end ThreeTen
end DirichletDivisor
