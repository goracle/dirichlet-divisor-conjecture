module

public import DirichletDivisor.FrequencyLocalized.PolyWeightDegree

@[expose] public section

set_option linter.style.whitespace false

/-!
# Coefficient mass of a power of a polynomial weight

The `I₁` accuracy mass needs a bound on `∑_u ‖coef' u‖` for the coefficients of `p^r`, where
`p = ∑_{u<m} c u X^u`.  The route here is the uniform (sup) bound, which multiplies with a factor
`n+1` per product:

* `coeff_mul_norm_le`: `‖(p q).coeff n‖ ≤ (n+1) ‖p‖_∞ ‖q‖_∞`.
* `coeff_pow_norm_le`: `‖(p^r).coeff n‖ ≤ ((r d + 1) M)^r` when `deg p ≤ d` and `‖p‖_∞ ≤ M`.
* `poly_weight_pow_mass`: `∑_{u<m'} ‖coef' u‖ ≤ (r m + 1) ((r m + 1) Mc)^r` for the weights of
  `poly_weight_pow`.

For the `I₁` weights `c u = θ^u/α^(u+1)` one has `Mc = 1/|α|`, so the mass is
`(rm+1)^{r+1}/|α|^r` — small whenever `|α| ≫ r m`, which the paper's `α₁ = O(K₁³)` with
`r, m = O(ν)` gives with room.  (ℓ¹-submultiplicativity would give the sharper `(1/(|α|-1))^r`;
this bound is weaker but needs no convolution reindexing.)
-/

open Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem coeff_mul_norm_le (p q : Polynomial ℂ) (Mp Mq : ℝ) (hMq : 0 ≤ Mq)
    (hp : ∀ i, ‖p.coeff i‖ ≤ Mp) (hq : ∀ k, ‖q.coeff k‖ ≤ Mq) (n : ℕ) :
    ‖(p * q).coeff n‖ ≤ ((n : ℝ) + 1) * (Mp * Mq) := by
  have hMp : 0 ≤ Mp := (norm_nonneg _).trans (hp 0)
  rw [Polynomial.coeff_mul]
  first
    | rw [Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk]
    | rw [Finset.Nat.sum_antidiagonal_eq_sum_range_succ (f := fun i k => p.coeff i * q.coeff k)]
  calc ‖∑ k ∈ Finset.range (n + 1), p.coeff k * q.coeff (n - k)‖
      ≤ ∑ k ∈ Finset.range (n + 1), ‖p.coeff k * q.coeff (n - k)‖ := norm_sum_le _ _
    _ ≤ ∑ _k ∈ Finset.range (n + 1), Mp * Mq := by
        refine Finset.sum_le_sum (fun k _ => ?_)
        rw [norm_mul]
        exact mul_le_mul (hp k) (hq (n - k)) (norm_nonneg _) hMp
    _ = ((n : ℝ) + 1) * (Mp * Mq) := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        push_cast
        ring

theorem coeff_pow_norm_le (p : Polynomial ℂ) (d : ℕ) (hd : p.natDegree ≤ d) (M : ℝ)
    (hM : 0 ≤ M) (hp : ∀ i, ‖p.coeff i‖ ≤ M) (r : ℕ) :
    ∀ n : ℕ, ‖(p ^ r).coeff n‖ ≤ (((r * d : ℕ) : ℝ) + 1) ^ r * M ^ r := by
  induction r with
  | zero =>
    intro n
    simp only [pow_zero]
    rcases Nat.eq_zero_or_pos n with hn | hn
    · subst hn
      simp
    · rw [Polynomial.coeff_one, if_neg (by omega : ¬(n = 0))]
      simp only [norm_zero]
      positivity
  | succ k ih =>
    intro n
    have hdeg : (p ^ (k + 1)).natDegree ≤ (k + 1) * d :=
      le_trans Polynomial.natDegree_pow_le (Nat.mul_le_mul_left (k + 1) hd)
    by_cases hn : (k + 1) * d < n
    · rw [Polynomial.coeff_eq_zero_of_natDegree_lt (by omega)]
      simp only [norm_zero]
      positivity
    · have hnle : (n : ℝ) + 1 ≤ ((((k + 1) * d : ℕ) : ℝ) + 1) := by
        have h1 : n ≤ (k + 1) * d := by omega
        have h2 : (n : ℝ) ≤ (((k + 1) * d : ℕ) : ℝ) := by exact_mod_cast h1
        linarith
      have hstep : (((k * d : ℕ) : ℝ) + 1) ^ k ≤ ((((k + 1) * d : ℕ) : ℝ) + 1) ^ k := by
        refine pow_le_pow_left₀ (by positivity) ?_ k
        have h1 : (k * d : ℕ) ≤ (k + 1) * d := Nat.mul_le_mul_right d (by omega)
        have h2 : (((k * d : ℕ) : ℝ)) ≤ (((k + 1) * d : ℕ) : ℝ) := by exact_mod_cast h1
        linarith
      have hpow : p ^ (k + 1) = p ^ k * p := by ring
      rw [hpow]
      refine (coeff_mul_norm_le (p ^ k) p ((((k * d : ℕ) : ℝ) + 1) ^ k * M ^ k) M hM ih hp n).trans ?_
      calc ((n : ℝ) + 1) * ((((k * d : ℕ) : ℝ) + 1) ^ k * M ^ k * M)
          ≤ ((((k + 1) * d : ℕ) : ℝ) + 1) *
              (((((k + 1) * d : ℕ) : ℝ) + 1) ^ k * M ^ k * M) := by
            refine mul_le_mul hnle ?_ (by positivity) (by positivity)
            refine mul_le_mul_of_nonneg_right ?_ hM
            exact mul_le_mul_of_nonneg_right hstep (by positivity)
        _ = ((((k + 1) * d : ℕ) : ℝ) + 1) ^ (k + 1) * M ^ (k + 1) := by ring

theorem coefPoly_coeff_norm_le (m : ℕ) (c : ℕ → ℂ) (Mc : ℝ) (hMc : 0 ≤ Mc)
    (hc : ∀ u, ‖c u‖ ≤ Mc) (i : ℕ) :
    ‖(∑ u ∈ Finset.range m, Polynomial.C (c u) * Polynomial.X ^ u).coeff i‖ ≤ Mc := by
  have hsplit : (∑ u ∈ Finset.range m, Polynomial.C (c u) * Polynomial.X ^ u).coeff i =
      ∑ u ∈ Finset.range m, (Polynomial.C (c u) * Polynomial.X ^ u).coeff i := by
    first
      | exact Polynomial.finset_sum_coeff _ _ _
      | exact Polynomial.coeff_finset_sum _ _ _
      | simpa using map_sum (Polynomial.lcoeff ℂ i)
          (fun u => Polynomial.C (c u) * Polynomial.X ^ u) (Finset.range m)
      | simp
  rw [hsplit]
  simp only [Polynomial.coeff_C_mul, Polynomial.coeff_X_pow, mul_ite, mul_one, mul_zero]
  rw [Finset.sum_ite_eq]
  by_cases hi : i ∈ Finset.range m
  · rw [if_pos hi]
    exact hc i
  · rw [if_neg hi]
    simpa using hMc

/-- `poly_weight_pow` with both the coefficient count and the coefficient mass. -/
theorem poly_weight_pow_mass (m : ℕ) (c : ℕ → ℂ) (Mc : ℝ) (hMc : 0 ≤ Mc)
    (hc : ∀ u, ‖c u‖ ≤ Mc) (r : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ r * m + 1 ∧
      (∑ u ∈ Finset.range m', ‖coef' u‖) ≤
        (((r * m : ℕ) : ℝ) + 1) * ((((r * m : ℕ) : ℝ) + 1) ^ r * Mc ^ r) ∧
      (∀ y : ℂ, (∑ u ∈ Finset.range m, c u * y ^ u) ^ r =
        ∑ u ∈ Finset.range m', coef' u * y ^ u) := by
  set p : Polynomial ℂ := ∑ u ∈ Finset.range m, Polynomial.C (c u) * Polynomial.X ^ u with hp
  have hdeg1 : p.natDegree + 1 ≤ m + 1 := polyOfCoef_natDegree_le m c
  have hdeg : p.natDegree ≤ m := by omega
  have hcoef : ∀ i, ‖p.coeff i‖ ≤ Mc := coefPoly_coeff_norm_le m c Mc hMc hc
  have hpow : (p ^ r).natDegree ≤ r * m :=
    le_trans Polynomial.natDegree_pow_le (Nat.mul_le_mul_left r hdeg)
  have hcount : (p ^ r).natDegree + 1 ≤ r * m + 1 := by omega
  have hbnd := coeff_pow_norm_le p m hdeg Mc hMc hcoef r
  have hC0 : 0 ≤ (((r * m : ℕ) : ℝ) + 1) ^ r * Mc ^ r := by positivity
  refine ⟨(p ^ r).natDegree + 1, fun u => (p ^ r).coeff u, hcount, ?_, fun y => ?_⟩
  · calc ∑ u ∈ Finset.range ((p ^ r).natDegree + 1), ‖(p ^ r).coeff u‖
        ≤ ∑ _u ∈ Finset.range ((p ^ r).natDegree + 1),
            ((((r * m : ℕ) : ℝ) + 1) ^ r * Mc ^ r) :=
          Finset.sum_le_sum (fun u _ => hbnd u)
      _ = (((p ^ r).natDegree + 1 : ℕ) : ℝ) * ((((r * m : ℕ) : ℝ) + 1) ^ r * Mc ^ r) := by
          rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      _ ≤ (((r * m : ℕ) : ℝ) + 1) * ((((r * m : ℕ) : ℝ) + 1) ^ r * Mc ^ r) := by
          refine mul_le_mul_of_nonneg_right ?_ hC0
          have h1 : (((p ^ r).natDegree + 1 : ℕ) : ℝ) ≤ ((r * m + 1 : ℕ) : ℝ) := by
            exact_mod_cast hcount
          push_cast at h1 ⊢
          linarith
  · have h1 := Polynomial.eval_eq_sum_range (p := p ^ r) y
    rw [Polynomial.eval_pow] at h1
    have h2 : p.eval y = ∑ u ∈ Finset.range m, c u * y ^ u := by
      rw [hp, Polynomial.eval_finsetSum]
      simp
    rw [h2] at h1
    exact h1

end ThreeTen
end DirichletDivisor
