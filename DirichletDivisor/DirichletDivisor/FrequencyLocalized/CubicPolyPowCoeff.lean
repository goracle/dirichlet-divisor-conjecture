module

public import DirichletDivisor.FrequencyLocalized.CubicPolePowEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# Coefficient `ℓ¹`-size of `polePoly^r` (WP C5)

For polynomials over `ℂ`, the truncated coefficient `ℓ¹` norm is submultiplicative:
`∑_{n<N} ‖(pq)_n‖ ≤ (∑_{i<N} ‖p_i‖)(∑_{j<N} ‖q_j‖)`.  Hence
`∑_{m ≤ rD} ‖(polePoly^r)_m‖ ≤ (∑_{j≤D} (K+‖k₀‖)^j/‖τ-k₀‖^{j+1})^r`, which removes the last
open size term from `pole_pow_sum_eval_error`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem poly_l1_mul (p q : Polynomial ℂ) (N : ℕ) :
    ∑ n ∈ range N, ‖(p * q).coeff n‖ ≤
      (∑ i ∈ range N, ‖p.coeff i‖) * (∑ j ∈ range N, ‖q.coeff j‖) := by
  classical
  have hdisj : ((range N : Finset ℕ) : Set ℕ).PairwiseDisjoint
      (fun n : ℕ => Finset.antidiagonal n) := by
    intro m _ n _ hmn
    rw [Function.onFun, Finset.disjoint_left]
    intro x hx hx'
    apply hmn
    rw [Finset.mem_antidiagonal] at hx hx'
    omega
  have hsub : (range N).biUnion (fun n => Finset.antidiagonal n) ⊆ range N ×ˢ range N := by
    intro x hx
    simp only [Finset.mem_biUnion, Finset.mem_range, Finset.mem_antidiagonal,
      Finset.mem_product] at hx ⊢
    obtain ⟨n, hn, h⟩ := hx
    omega
  calc ∑ n ∈ range N, ‖(p * q).coeff n‖
      ≤ ∑ n ∈ range N, ∑ x ∈ Finset.antidiagonal n, ‖p.coeff x.1‖ * ‖q.coeff x.2‖ := by
        refine sum_le_sum fun n _ => ?_
        rw [Polynomial.coeff_mul]
        refine (norm_sum_le _ _).trans (le_of_eq ?_)
        simp [norm_mul]
    _ = ∑ x ∈ (range N).biUnion (fun n => Finset.antidiagonal n),
          ‖p.coeff x.1‖ * ‖q.coeff x.2‖ := (sum_biUnion hdisj).symm
    _ ≤ ∑ x ∈ range N ×ˢ range N, ‖p.coeff x.1‖ * ‖q.coeff x.2‖ :=
        sum_le_sum_of_subset_of_nonneg hsub (fun _ _ _ => by positivity)
    _ = (∑ i ∈ range N, ‖p.coeff i‖) * (∑ j ∈ range N, ‖q.coeff j‖) := by
        rw [Finset.sum_product, Finset.sum_mul_sum]

theorem poly_l1_pow (p : Polynomial ℂ) (N r : ℕ) :
    ∑ n ∈ range N, ‖(p ^ r).coeff n‖ ≤ (∑ i ∈ range N, ‖p.coeff i‖) ^ r := by
  induction r with
  | zero =>
    simp only [pow_zero, Polynomial.coeff_one]
    have : ∑ n ∈ range N, ‖(if (0 : ℕ) = n then (1 : ℂ) else 0)‖ ≤ 1 := by
      have h : ∀ n : ℕ, ‖(if (0 : ℕ) = n then (1 : ℂ) else 0)‖ =
          if (0 : ℕ) = n then 1 else 0 := fun n => by split_ifs <;> simp
      simp_rw [h]
      rw [Finset.sum_ite_eq]
      split_ifs <;> norm_num
    exact this
  | succ r ih =>
    rw [pow_succ]
    refine (poly_l1_mul _ _ N).trans ?_
    exact mul_le_mul ih le_rfl (Finset.sum_nonneg fun _ _ => norm_nonneg _)
      (pow_nonneg (Finset.sum_nonneg fun _ _ => norm_nonneg _) _)

theorem polePoly_coeff_lt (K D : ℕ) (τ k₀ : ℂ) {i : ℕ} (hi : i < D + 1) :
    (polePoly K D τ k₀).coeff i = polyCoeff K (D + 1) τ k₀ i := by
  unfold polePoly
  rw [Polynomial.finset_sum_coeff]
  simp [Polynomial.coeff_C_mul_X_pow, hi]

theorem polePoly_coeff_ge (K D : ℕ) (τ k₀ : ℂ) {i : ℕ} (hi : D < i) :
    (polePoly K D τ k₀).coeff i = 0 :=
  Polynomial.coeff_eq_zero_of_natDegree_lt
    (lt_of_le_of_lt (polePoly_natDegree_le K D τ k₀) hi)

theorem polePoly_l1_le (K D N : ℕ) (τ k₀ : ℂ) :
    ∑ i ∈ range N, ‖(polePoly K D τ k₀).coeff i‖ ≤
      ∑ j ∈ range (D + 1), ((K : ℝ) + ‖k₀‖) ^ j / ‖τ - k₀‖ ^ (j + 1) := by
  classical
  refine le_trans ?_ (polyCoeff_norm_sum_le K (D + 1) τ k₀)
  have h1 : ∑ i ∈ range N, ‖(polePoly K D τ k₀).coeff i‖ =
      ∑ i ∈ (range N).filter (fun i => i < D + 1), ‖(polePoly K D τ k₀).coeff i‖ := by
    rw [Finset.sum_filter]
    refine sum_congr rfl fun i _ => ?_
    by_cases hi : i < D + 1
    · simp [hi]
    · have : (polePoly K D τ k₀).coeff i = 0 := polePoly_coeff_ge K D τ k₀ (by omega)
      simp [hi, this]
  rw [h1]
  calc ∑ i ∈ (range N).filter (fun i => i < D + 1), ‖(polePoly K D τ k₀).coeff i‖
      ≤ ∑ i ∈ range (D + 1), ‖(polePoly K D τ k₀).coeff i‖ := by
        refine sum_le_sum_of_subset_of_nonneg ?_ (fun _ _ _ => norm_nonneg _)
        intro i hi
        simp only [Finset.mem_filter, Finset.mem_range] at hi ⊢
        exact hi.2
    _ = ∑ i ∈ range (D + 1), ‖polyCoeff K (D + 1) τ k₀ i‖ :=
        sum_congr rfl fun i hi => by rw [polePoly_coeff_lt K D τ k₀ (mem_range.mp hi)]

/-- **Explicit size bound for the coefficients of `polePoly^r`.** -/
theorem polePoly_pow_l1_le (K D r : ℕ) (τ k₀ : ℂ) :
    ∑ m ∈ range (r * D + 1), ‖((polePoly K D τ k₀) ^ r).coeff m‖ ≤
      (∑ j ∈ range (D + 1), ((K : ℝ) + ‖k₀‖) ^ j / ‖τ - k₀‖ ^ (j + 1)) ^ r := by
  refine (poly_l1_pow _ _ r).trans ?_
  exact pow_le_pow_left₀ (Finset.sum_nonneg fun _ _ => norm_nonneg _)
    (polePoly_l1_le K D _ τ k₀) r

end ThreeTen
end DirichletDivisor
