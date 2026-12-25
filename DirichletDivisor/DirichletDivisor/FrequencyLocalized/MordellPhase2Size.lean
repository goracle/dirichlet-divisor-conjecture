module

public import DirichletDivisor.FrequencyLocalized.ChebSampleL1
public import DirichletDivisor.FrequencyLocalized.QuadOuterXPowStep

@[expose] public section

set_option linter.style.whitespace false

/-!
# Size of the per-piece combination `∑_r (Q.coeff r / h^r) · X_r`

`natDegree Q ≤ n-1` for `Q = ∑_{k<n} C(s_k) chebP k`, and, if `‖X_r‖ ≤ B_r ≤ S h^r` for `r < n`,
the combination is bounded by `S · l1(Q)`, hence by `S (15 M (Λ/2)^n + 3 δ Λ^n)` via `chebSampleV_l1`.
-/

open Finset Polynomial

namespace DirichletDivisor

theorem chebP_natDegree_le (k : ℕ) : (chebP k).natDegree ≤ k := by
  unfold chebP
  refine (Polynomial.natDegree_comp_le).trans ?_
  have h1 : (Polynomial.Chebyshev.T ℂ (k : ℤ)).natDegree = k := by
    rw [Polynomial.Chebyshev.natDegree_T]; simp
  have h2 : (2 * (X : ℂ[X]) - 1).natDegree ≤ 1 := by compute_degree
  rw [h1]
  nlinarith

theorem chebQ_natDegree_lt (s : ℕ → ℂ) (n : ℕ) (hn : 0 < n) :
    (∑ k ∈ range n, C (s k) * chebP k).natDegree < n := by
  refine lt_of_le_of_lt (Polynomial.natDegree_sum_le_of_forall_le _ _ (n := n - 1) ?_) (by omega)
  intro k hk
  have hk' := Finset.mem_range.mp hk
  refine (Polynomial.natDegree_C_mul_le _ _).trans ((chebP_natDegree_le k).trans (by omega))

theorem scaled_sum_bound (Q : ℂ[X]) (n : ℕ) (hdeg : Q.natDegree < n) (h : ℝ) (hh : 0 < h)
    (X : ℕ → ℂ) (B : ℕ → ℝ) (hX : ∀ r, ‖X r‖ ≤ B r) (S : ℝ) (hS : ∀ r < n, B r ≤ S * h ^ r) :
    ‖∑ r ∈ range (Q.natDegree + 1), (Q.coeff r / (h : ℂ) ^ r) * X r‖ ≤
      S * l1 (Q.natDegree + 1) Q := by
  refine (norm_sum_le _ _).trans ?_
  unfold l1
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun r hr => ?_
  have hrn : r < n := by have := Finset.mem_range.mp hr; omega
  have hp : (0 : ℝ) < h ^ r := pow_pos hh r
  rw [norm_mul, norm_div, norm_pow, Complex.norm_real, Real.norm_of_nonneg hh.le]
  calc ‖Q.coeff r‖ / h ^ r * ‖X r‖ ≤ ‖Q.coeff r‖ / h ^ r * B r :=
        mul_le_mul_of_nonneg_left (hX r) (by positivity)
    _ ≤ ‖Q.coeff r‖ / h ^ r * (S * h ^ r) :=
        mul_le_mul_of_nonneg_left (hS r hrn) (by positivity)
    _ = S * ‖Q.coeff r‖ := by field_simp

/-- **Size of a per-piece combination** from node values within `δ` of `f`. -/
theorem piece_combination_size (n : ℕ) (hn : 0 < n) (f : ℂ → ℂ) (c : ℕ → ℂ) (M : ℝ) (hM : 0 ≤ M)
    (hc : ∀ m, ‖c m‖ ≤ 2 * M * (1 / 2 : ℝ) ^ m)
    (happ : ∀ (d : ℕ) (x : ℝ), 0 ≤ x → x ≤ 1 →
      ‖f (x : ℂ) - ∑ m ∈ Finset.range (d + 1),
          c m * (Polynomial.Chebyshev.T ℂ (m : ℤ)).eval (2 * (x : ℂ) - 1)‖ ≤ 2 * M * (1 / 2 : ℝ) ^ d)
    (v : ℕ → ℂ) (δ : ℝ) (hv : ∀ j < n, ‖v j - f ((chebNode n j : ℝ) : ℂ)‖ ≤ δ)
    (h : ℝ) (hh : 0 < h) (X : ℕ → ℂ) (B : ℕ → ℝ) (hX : ∀ r, ‖X r‖ ≤ B r) (S : ℝ)
    (hS : ∀ r < n, B r ≤ S * h ^ r) (hS0 : 0 ≤ S) :
    ‖∑ r ∈ range ((∑ k ∈ range n, C (chebSampleV n v k) * chebP k).natDegree + 1),
        ((∑ k ∈ range n, C (chebSampleV n v k) * chebP k).coeff r / (h : ℂ) ^ r) * X r‖ ≤
      S * (15 * M * (lam / 2) ^ n + 3 * δ * lam ^ n) := by
  refine (scaled_sum_bound _ n (chebQ_natDegree_lt _ n hn) h hh X B hX S hS).trans ?_
  exact mul_le_mul_of_nonneg_left (chebSampleV_l1 n hn f c M hM hc happ v δ hv _) hS0

end DirichletDivisor
