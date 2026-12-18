module

public import DirichletDivisor.FrequencyLocalized.CubicPolyCoeffBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# Higher-order pole weights `1/(τ - k)^r` (Hiary Lemma 5.3 far part, `l ≥ 1`; WP C5)

The `r`-th power of the first-order polynomial approximation is a polynomial (of degree `≤ r D`)
whose coefficients are `Polynomial.coeff`; the power-difference estimate
`‖x^r - y^r‖ ≤ r M^{r-1} ‖x - y‖` transports the first-order tail bound.  The result is the same
evaluator contract with `D' = r D`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem norm_pow_sub_pow_le (x y : ℂ) (r : ℕ) (M : ℝ) (hx : ‖x‖ ≤ M) (hy : ‖y‖ ≤ M) :
    ‖x ^ r - y ^ r‖ ≤ (r : ℝ) * M ^ (r - 1) * ‖x - y‖ := by
  have hM : 0 ≤ M := (norm_nonneg _).trans hx
  rw [← geom_sum₂_mul, norm_mul]
  have hs : ‖∑ i ∈ range r, x ^ i * y ^ (r - 1 - i)‖ ≤ (r : ℝ) * M ^ (r - 1) := by
    calc _ ≤ ∑ i ∈ range r, ‖x ^ i * y ^ (r - 1 - i)‖ := norm_sum_le _ _
      _ ≤ ∑ i ∈ range r, M ^ (r - 1) := by
        refine sum_le_sum fun i hi => ?_
        have hi' : i < r := mem_range.mp hi
        rw [norm_mul, norm_pow, norm_pow]
        calc ‖x‖ ^ i * ‖y‖ ^ (r - 1 - i) ≤ M ^ i * M ^ (r - 1 - i) :=
              mul_le_mul (pow_le_pow_left₀ (norm_nonneg _) hx i)
                (pow_le_pow_left₀ (norm_nonneg _) hy _) (by positivity) (by positivity)
          _ = M ^ (r - 1) := by rw [← pow_add]; congr 1; omega
      _ = (r : ℝ) * M ^ (r - 1) := by simp
  exact mul_le_mul_of_nonneg_right hs (norm_nonneg _)

/-- Tail of the first-order approximation. -/
noncomputable def poleTail (ρ : ℝ) (D : ℕ) (τ k₀ : ℂ) : ℝ := ρ ^ (D + 1) / ((1 - ρ) * ‖τ - k₀‖)

/-- The first-order polynomial `∑_{m ≤ D} polyCoeff_m X^m`. -/
noncomputable def polePoly (K D : ℕ) (τ k₀ : ℂ) : Polynomial ℂ :=
  ∑ m ∈ range (D + 1), Polynomial.C (polyCoeff K (D + 1) τ k₀ m) * Polynomial.X ^ m

theorem polePoly_natDegree_le (K D : ℕ) (τ k₀ : ℂ) : (polePoly K D τ k₀).natDegree ≤ D := by
  unfold polePoly
  refine Polynomial.natDegree_sum_le_of_forall_le _ _ (fun m hm => ?_)
  refine (Polynomial.natDegree_C_mul_X_pow_le _ _).trans ?_
  have := mem_range.mp hm
  omega

theorem polePoly_eval (K D : ℕ) (τ k₀ x : ℂ) :
    (polePoly K D τ k₀).eval x = ∑ m ∈ range (D + 1), polyCoeff K (D + 1) τ k₀ m * x ^ m := by
  first
    | simp [polePoly, Polynomial.eval_finset_sum]
    | simp [polePoly, Polynomial.eval_finsetSum]
    | (unfold polePoly
       rw [← Polynomial.coe_evalRingHom, map_sum]
       simp)

theorem pole_pow_sum_eval_error (K s D e r : ℕ) (hK : 0 < K) (hs : s ≤ K) (τ k₀ : ℂ)
    (hτ : τ ≠ k₀) {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ : ρ < 1) (hk : ∀ k < s, ‖((k : ℂ) - k₀) / (τ - k₀)‖ ≤ ρ)
    (W : ℝ) (hW0 : 0 ≤ W) (hW : ∀ k < s, ‖1 / (τ - (k : ℂ))‖ ≤ W)
    (a b : ℝ) (q₁ q₂ : ℤ) :
    ‖∑ k ∈ range s, (1 / (τ - (k : ℂ))) ^ r *
          unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2) -
        ∑ m ∈ range (r * D + 1), ((polePoly K D τ k₀) ^ r).coeff m *
          lowMomentEval e (r * D) K s m q₁ q₂‖ ≤
      (s : ℝ) * W ^ r * (4 * Real.pi * (|a - (q₁ : ℝ) / K| * (s : ℝ) +
        |b - (q₂ : ℝ) / (K : ℝ) ^ 2| * (s : ℝ) ^ 2)) +
        (s : ℝ) * ((r : ℝ) * (W + poleTail ρ D τ k₀) ^ (r - 1) * poleTail ρ D τ k₀) +
        (∑ m ∈ range (r * D + 1), ‖((polePoly K D τ k₀) ^ r).coeff m‖) * (1 / 2 : ℝ) ^ e := by
  classical
  have hKc : (K : ℂ) ≠ 0 := by exact_mod_cast hK.ne'
  have hdeg : ((polePoly K D τ k₀) ^ r).natDegree < r * D + 1 :=
    Nat.lt_succ_of_le
      ((Polynomial.natDegree_pow_le).trans (Nat.mul_le_mul_left _ (polePoly_natDegree_le K D τ k₀)))
  have hδ0 : 0 ≤ poleTail ρ D τ k₀ := by
    unfold poleTail
    have : 0 < 1 - ρ := by linarith
    positivity
  have h := quadWeighted_eval_error K s (r * D) e hs
    (fun k => if k < s then (1 / (τ - (k : ℂ))) ^ r else 0)
    (fun m => ((polePoly K D τ k₀) ^ r).coeff m) (W ^ r)
    ((r : ℝ) * (W + poleTail ρ D τ k₀) ^ (r - 1) * poleTail ρ D τ k₀)
    (fun k => by
      by_cases hks : k < s
      · simp only [if_pos hks]
        rw [norm_pow]
        exact pow_le_pow_left₀ (norm_nonneg _) (hW k hks) r
      · simp only [if_neg hks, norm_zero]
        positivity)
    (fun k hks => by
      simp only [if_pos hks]
      rw [← Polynomial.eval_eq_sum_range' hdeg, Polynomial.eval_pow, polePoly_eval]
      have hy : ‖1 / (τ - (k : ℂ)) - ∑ m ∈ range (D + 1), polyCoeff K (D + 1) τ k₀ m *
          ((k : ℂ) / (K : ℂ)) ^ m‖ ≤ poleTail ρ D τ k₀ := by
        have := inv_pole_poly_approx τ k₀ (k : ℂ) hτ hρ (hk k hks) (D + 1)
        rw [geom_partial_eq_poly K (D + 1) hKc τ k₀ (k : ℂ)] at this
        exact this
      have hym : ‖∑ m ∈ range (D + 1), polyCoeff K (D + 1) τ k₀ m *
          ((k : ℂ) / (K : ℂ)) ^ m‖ ≤ W + poleTail ρ D τ k₀ := by
        set x : ℂ := 1 / (τ - (k : ℂ)) with hx
        set y : ℂ := ∑ m ∈ range (D + 1), polyCoeff K (D + 1) τ k₀ m *
          ((k : ℂ) / (K : ℂ)) ^ m with hy'
        have hyx : y = x - (x - y) := by ring
        have h1 : ‖y‖ ≤ ‖x‖ + ‖x - y‖ := by
          calc ‖y‖ = ‖x - (x - y)‖ := by rw [← hyx]
            _ ≤ ‖x‖ + ‖x - y‖ := norm_sub_le _ _
        linarith [hW k hks]
      have hxm : ‖1 / (τ - (k : ℂ))‖ ≤ W + poleTail ρ D τ k₀ := by
        linarith [hW k hks]
      exact (norm_pow_sub_pow_le _ _ r _ hxm hym).trans
        (mul_le_mul_of_nonneg_left hy (by positivity)))
    a b q₁ q₂
  have hsum : ∑ k ∈ range s, (if k < s then (1 / (τ - (k : ℂ))) ^ r else 0) *
        unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2) =
      ∑ k ∈ range s, (1 / (τ - (k : ℂ))) ^ r * unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2) := by
    refine sum_congr rfl fun k hk' => ?_
    rw [if_pos (mem_range.mp hk')]
  rw [hsum] at h
  exact h

end ThreeTen
end DirichletDivisor
