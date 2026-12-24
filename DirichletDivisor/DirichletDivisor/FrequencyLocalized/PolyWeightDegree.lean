module

public import DirichletDivisor.FrequencyLocalized.QuadAiryPolyWeight

@[expose] public section

set_option linter.style.whitespace false

/-!
# Degree bound for the `I₁` Taylor weights

`poly_weight_pow` produces the coefficients of `(∑_{u<m} c u X^u)^r` but says nothing about how many
there are.  `poly_weight_pow_deg` adds `m' ≤ r * m + 1`, which is what the `I₁` operation count
needs: each `r` contributes at most `r m + 1` of the (5.27) integrals.

The companion question — a bound on `∑_{u<m'} ‖coef' u‖`, needed for the `I₁` *accuracy* mass
(`quadI1Sum_approx`'s `Cmass`) — is not settled here.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem polyOfCoef_natDegree_le (m : ℕ) (coef : ℕ → ℂ) :
    (∑ u ∈ Finset.range m, Polynomial.C (coef u) * Polynomial.X ^ u).natDegree + 1 ≤ m + 1 := by
  rcases Nat.eq_zero_or_pos m with hm | hm
  · subst hm
    simp
  · have hle : (∑ u ∈ Finset.range m, Polynomial.C (coef u) * Polynomial.X ^ u).natDegree ≤
        m - 1 := by
      refine Polynomial.natDegree_sum_le_of_forall_le _ _ (fun u hu => ?_)
      have hu' : u ≤ m - 1 := by
        have := Finset.mem_range.mp hu
        omega
      calc (Polynomial.C (coef u) * Polynomial.X ^ u).natDegree
          ≤ u := by
            refine le_trans (Polynomial.natDegree_mul_le) ?_
            simp [Polynomial.natDegree_C]
        _ ≤ m - 1 := hu'
    omega

/-- `poly_weight_pow` with an explicit bound on the number of coefficients. -/
theorem poly_weight_pow_deg (m : ℕ) (coef : ℕ → ℂ) (r : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ r * m + 1 ∧ ∀ y : ℂ,
      (∑ u ∈ Finset.range m, coef u * y ^ u) ^ r = ∑ u ∈ Finset.range m', coef' u * y ^ u := by
  set p : Polynomial ℂ := ∑ u ∈ Finset.range m, Polynomial.C (coef u) * Polynomial.X ^ u with hp
  have hdeg : p.natDegree + 1 ≤ m + 1 := polyOfCoef_natDegree_le m coef
  have hpow : (p ^ r).natDegree ≤ r * p.natDegree := Polynomial.natDegree_pow_le
  refine ⟨(p ^ r).natDegree + 1, fun u => (p ^ r).coeff u, ?_, fun y => ?_⟩
  · have hpd : p.natDegree ≤ m := by omega
    have : r * p.natDegree ≤ r * m := Nat.mul_le_mul_left r hpd
    omega
  · have h1 := Polynomial.eval_eq_sum_range (p := p ^ r) y
    rw [Polynomial.eval_pow] at h1
    have h2 : p.eval y = ∑ u ∈ Finset.range m, coef u * y ^ u := by
      rw [hp, Polynomial.eval_finsetSum]
      simp
    rw [h2] at h1
    exact h1

end ThreeTen
end DirichletDivisor
