module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

/-!
# Recentring a polynomial sum along an affine change of variable
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- `Σ_{i<N} c_i (s + r t)^i = Σ_{k<n} d_k t^k` for all real `t`. -/
theorem poly_affine_recentre (N : ℕ) (c : ℕ → ℂ) (s r : ℝ) :
    ∃ (n : ℕ) (d : ℕ → ℂ), ∀ t : ℝ,
      ∑ i ∈ range N, c i * (((s + r * t : ℝ)) : ℂ) ^ i = ∑ k ∈ range n, d k * (t : ℂ) ^ k := by
  classical
  set P : Polynomial ℂ := ∑ i ∈ range N, Polynomial.C (c i) * Polynomial.X ^ i with hP
  set Q : Polynomial ℂ := P.comp (Polynomial.C (s : ℂ) + Polynomial.C (r : ℂ) * Polynomial.X) with hQ
  refine ⟨Q.natDegree + 1, fun k => Q.coeff k, fun t => ?_⟩
  have h1 : ∑ k ∈ range (Q.natDegree + 1), Q.coeff k * (t : ℂ) ^ k = Q.eval (t : ℂ) :=
    (Polynomial.eval_eq_sum_range (t : ℂ)).symm
  rw [h1, hQ, Polynomial.eval_comp, hP]
  simp [Polynomial.eval_finsetSum]

end ThreeTen
end DirichletDivisor
