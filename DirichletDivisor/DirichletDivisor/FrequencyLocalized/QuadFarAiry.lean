module

public import DirichletDivisor.FrequencyLocalized.QuadPolyWeightApprox
public import DirichletDivisor.FrequencyLocalized.AiryDispatch
public import DirichletDivisor.FrequencyLocalized.AiryI2Mass

@[expose] public section

set_option linter.style.whitespace false

/-!
# Polynomial weights against Airy terms (route (B), brick 5)

`∫_a^b T_j(y) (s(y-y1))^k dy` with `T_j = y^j e(c y³+η4 y²+η3 y+η0)` is approximated by combining the
Airy approximations at exponents `j, …, j+k` (binomial expansion of `(s(y-y1))^k`).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem airy_poly_weight_approx (c η4 η3 η0 : ℝ) (j k : ℕ) (a b s y1 : ℝ) (e : ℕ → ℝ)
    (h : ∀ i ∈ Finset.range (k + 1), AiryApprox c η4 η3 η0 (j + i) a b (e i)) :
    ∃ v : ℂ, ‖(∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y * ((s * (y - y1) : ℝ) : ℂ) ^ k) - v‖ ≤
      ∑ i ∈ Finset.range (k + 1),
        ‖((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)‖ * e i := by
  have hexp : ∀ y : ℝ, airyPhaseTerm c η4 η3 η0 j y * ((s * (y - y1) : ℝ) : ℂ) ^ k =
      ∑ i ∈ Finset.range (k + 1), (((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)) *
        airyPhaseTerm c η4 η3 η0 (j + i) y := by
    intro y
    have h1 : ((s * (y - y1) : ℝ) : ℂ) ^ k = ∑ i ∈ Finset.range (k + 1),
        (((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)) * (y : ℂ) ^ i := by
      have := add_pow ((y : ℂ)) (((-y1 : ℝ)) : ℂ) k
      have e2 : ((s * (y - y1) : ℝ) : ℂ) = (s : ℂ) * ((y : ℂ) + ((-y1 : ℝ) : ℂ)) := by
        push_cast; ring
      rw [e2, mul_pow, this, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      push_cast
      ring
    rw [h1, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    unfold airyPhaseTerm
    rw [pow_add]; ring
  have hint : ∀ i : ℕ, IntervalIntegrable (fun y => airyPhaseTerm c η4 η3 η0 (j + i) y) volume a b :=
    fun i => (airyPhaseTerm_continuous c η4 η3 η0 (j + i)).intervalIntegrable _ _
  have hI : (∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y * ((s * (y - y1) : ℝ) : ℂ) ^ k) =
      ∑ i ∈ Finset.range (k + 1), (((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)) *
        ∫ y in a..b, airyPhaseTerm c η4 η3 η0 (j + i) y := by
    simp_rw [hexp]
    rw [intervalIntegral.integral_finsetSum (fun i _ => (hint i).const_mul _)]
    exact Finset.sum_congr rfl (fun i _ => intervalIntegral.integral_const_mul _ _)
  rw [hI]
  exact approx_weighted_sum _ _ _ _ (fun i hi => h i hi)

/-- **Far region, Airy form.**  Combines `far_window_approx` with the binomial Airy approximation. -/
theorem far_airy_window (c η4 η3 η0 : ℝ) (j : ℕ) (a b β w m0 y1 s L B : ℝ) (N : ℕ)
    (e : ℕ → ℕ → ℝ)
    (hB : ∀ y ∈ Set.Icc a b, ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B) (hab : a ≤ b)
    (hβ : 0 < β) (hw : 0 ≤ w) (hm : 0 < m0)
    (hP : ∀ y ∈ Set.Icc a b, 0 ≤ s * (y - y1)) (hL : ∀ y ∈ Set.Icc a b, s * (y - y1) ≤ L)
    (h : ∀ k ∈ Finset.range N, ∀ i ∈ Finset.range (k + 1),
      AiryApprox c η4 η3 η0 (j + i) a b (e k i)) :
    ∃ V : ℂ, ‖(∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y * ∫ x in (0 : ℝ)..w,
        quadPhase (-(m0 + s * (y - y1))) β (x : ℂ)) - V‖ ≤
      B * (b - a) * ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + m0)) +
          1 / (2 * Real.pi * (2 * β * w + m0))) + L ^ N / (2 * Real.pi * m0 ^ (N + 1))) +
        ∑ k ∈ Finset.range N,
          (∑ i ∈ Finset.range (k + 1),
            ‖((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)‖ * e k i) /
              (2 * Real.pi * m0 ^ (k + 1)) := by
  exact far_window_approx (airyPhaseTerm c η4 η3 η0 j) B a b β w m0 y1 s L N
    (fun k => ∑ i ∈ Finset.range (k + 1),
      ‖((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)‖ * e k i)
    (airyPhaseTerm_continuous c η4 η3 η0 j) hB hab hβ hw hm hP hL
    (fun k hk => airy_poly_weight_approx c η4 η3 η0 j k a b s y1 (e k) (h k hk))

end ThreeTen
end DirichletDivisor
