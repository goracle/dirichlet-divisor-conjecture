import DirichletDivisor.ChebCoeff

set_option linter.style.whitespace false

namespace DirichletDivisor

open Polynomial Finset

theorem natDegree_chebP_le : ∀ j : ℕ, (chebP j).natDegree ≤ j ∧ (chebP (j + 1)).natDegree ≤ j + 1 := by
  intro j
  induction j with
  | zero =>
    refine ⟨by simp [chebP_zero], ?_⟩
    have h : chebP 1 = 2 * X - 1 := by
      unfold chebP
      rw [Nat.cast_one, Polynomial.Chebyshev.T_one, Polynomial.X_comp]
    rw [h]
    compute_degree
  | succ n ih =>
    refine ⟨ih.2, ?_⟩
    rw [chebP_succ_succ]
    have h1 : (C (4 : ℂ) * X + C (-2)).natDegree ≤ 1 := by compute_degree
    have h2 := natDegree_mul_le (p := C (4 : ℂ) * X + C (-2)) (q := chebP (n + 1))
    have h3 := natDegree_sub_le ((C (4 : ℂ) * X + C (-2)) * chebP (n + 1)) (chebP n)
    have h4 := ih.1
    have h5 := ih.2
    omega

theorem natDegree_cheb_sum_le (c : ℕ → ℂ) (D : ℕ) :
    (∑ k ∈ range (D + 1), C (c k) * chebP k).natDegree ≤ D := by
  refine natDegree_sum_le_of_forall_le _ _ fun k hk => ?_
  have := (natDegree_chebP_le k).1
  exact (natDegree_C_mul_le _ _).trans (this.trans (by have := Finset.mem_range.1 hk; omega))

/-- `chebyshev_poly_approx` with the degree bound `deg P ≤ D`. -/
theorem chebyshev_poly_approx_deg (f : ℂ → ℂ) (U : Set ℂ) (hU : IsOpen U)
    (hf : DifferentiableOn ℂ f U) (hsub : filledE2 ⊆ U) (M : ℝ)
    (hM : ∀ t ∈ filledE2, ‖f t‖ ≤ M) (hM0 : 0 ≤ M) (D : ℕ) :
    ∃ P : ℂ[X], P.natDegree ≤ D ∧
      (∀ x : ℝ, 0 ≤ x → x ≤ 1 → ‖f (x : ℂ) - P.eval (x : ℂ)‖ ≤ 2 * M * (1 / 2 : ℝ) ^ D) ∧
      ∀ n, l1 n P ≤ 3 * M * (lam / 2) ^ D := by
  obtain ⟨c, hc, happ⟩ := chebyshev_approx_E2 f U hU hf hsub M hM
  refine ⟨∑ k ∈ range (D + 1), C (c k) * chebP k, natDegree_cheb_sum_le c D, fun x h0 h1 => ?_,
    fun n => cheb_coeff_l1 c M hM0 hc D n⟩
  have hs : (∑ k ∈ range (D + 1), C (c k) * chebP k).eval (x : ℂ)
      = ∑ k ∈ range (D + 1), (C (c k) * chebP k).eval (x : ℂ) := Polynomial.eval_finsetSum _ _ _
  have h : (∑ k ∈ range (D + 1), C (c k) * chebP k).eval (x : ℂ)
      = ∑ k ∈ range (D + 1),
          c k * (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (x : ℂ) - 1) := by
    rw [hs]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Polynomial.eval_mul, Polynomial.eval_C, chebP_eval]
  rw [h]
  exact happ D x h0 h1

end DirichletDivisor
