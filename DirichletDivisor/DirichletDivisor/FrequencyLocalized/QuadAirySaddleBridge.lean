module

public import DirichletDivisor.FrequencyLocalized.QuadAiryRecentre
public import DirichletDivisor.FrequencyLocalized.CubicSaddleTwoSided

@[expose] public section

set_option linter.style.whitespace false

/-!
# Bridge: the recentred Airy integrand is a finite sum of `saddleIntegrand`s

At the saddle `y0` of the phase (`η₃' = 3c y0² + 2η₄ y0 + η₃ = 0`) with `η₄' = 3c y0 + η₄ = -β < 0`,
the recentred integrand `(y0+u)^j e(c u³ + η₄' u² + η₃' u + η₀')` equals
`e(η₀') · Σ_i C(j,i) y0^{j-i} · saddleIntegrand i c β u`, the form handled by
`saddle_two_sided_error`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem airy_saddle_bridge_pt (c β p q η0 y0 : ℝ) (hp : p = -β) (hq : q = 0) (j : ℕ) (u : ℝ) :
    (((y0 + u : ℝ) : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (u : ℂ) ^ 3 + (p : ℂ) * (u : ℂ) ^ 2 + (q : ℂ) * (u : ℂ) + (η0 : ℂ))) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
        ∑ i ∈ Finset.range (j + 1),
          (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) * saddleIntegrand i c β (u : ℂ) := by
  subst hp hq
  have hexp :
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (u : ℂ) ^ 3 + ((-β : ℝ) : ℂ) * (u : ℂ) ^ 2 + ((0 : ℝ) : ℂ) * (u : ℂ) +
            (η0 : ℂ))) =
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (u : ℂ) ^ 3 - (β : ℂ) * (u : ℂ) ^ 2)) := by
    rw [← Complex.exp_add]
    congr 1
    push_cast
    ring
  have hbin : (((y0 + u : ℝ) : ℂ) ^ j) =
      ∑ i ∈ Finset.range (j + 1), (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) * (u : ℂ) ^ i := by
    push_cast
    rw [add_comm, add_pow]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hexp, hbin, Finset.sum_mul, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  unfold saddleIntegrand
  ring

theorem airy_saddle_bridge_integral (c β p q η0 y0 A B : ℝ) (hp : p = -β) (hq : q = 0)
    (j : ℕ) :
    (∫ u in A..B,
        (((y0 + u : ℝ) : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (u : ℂ) ^ 3 + (p : ℂ) * (u : ℂ) ^ 2 + (q : ℂ) * (u : ℂ) + (η0 : ℂ)))) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
        ∑ i ∈ Finset.range (j + 1),
          (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
            ∫ u in A..B, saddleIntegrand i c β (u : ℂ) := by
  have hcont : ∀ i : ℕ, Continuous fun u : ℝ => saddleIntegrand i c β (u : ℂ) := fun i =>
    (saddleIntegrand_differentiable i c β).continuous.comp Complex.continuous_ofReal
  calc
    _ = ∫ u in A..B, Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) * saddleIntegrand i c β (u : ℂ) :=
      intervalIntegral.integral_congr (fun u _ => airy_saddle_bridge_pt c β p q η0 y0 hp hq j u)
    _ = _ := by
      rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_finsetSum]
      · congr 1
        apply Finset.sum_congr rfl
        intro i _
        rw [intervalIntegral.integral_const_mul]
      · intro i _
        exact ((hcont i).const_mul _).intervalIntegrable _ _

/-- Real saddle of the cubic phase when the discriminant is positive: the root with
`3 c y0 + η₄ = -β`, `β = √(η₄² - 3 c η₃) > 0`. -/
theorem airy_saddle_exists (c η4 η3 : ℝ) (hc : c ≠ 0) (hD : 0 < η4 ^ 2 - 3 * c * η3) :
    ∃ y0 β : ℝ, 0 < β ∧ β ^ 2 = η4 ^ 2 - 3 * c * η3 ∧ 3 * c * y0 + η4 = -β ∧
      3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0 := by
  set s := Real.sqrt (η4 ^ 2 - 3 * c * η3) with hsdef
  have hspos : 0 < s := Real.sqrt_pos.2 hD
  have hs : s ^ 2 = η4 ^ 2 - 3 * c * η3 := Real.sq_sqrt hD.le
  have h3c : 3 * c ≠ 0 := mul_ne_zero (by norm_num) hc
  have h : 3 * c * ((-η4 - s) / (3 * c)) = -η4 - s := by
    field_simp
  refine ⟨(-η4 - s) / (3 * c), s, hspos, hs, by linarith, ?_⟩
  have key : 3 * c * (3 * c * ((-η4 - s) / (3 * c)) ^ 2 +
      2 * η4 * ((-η4 - s) / (3 * c)) + η3) = 0 := by
    linear_combination (3 * c * ((-η4 - s) / (3 * c)) + η4 - s) * h + hs
  rcases mul_eq_zero.1 key with h0 | h0
  · exact absurd h0 h3c
  · exact h0

/-- The (5.27) integral at a real saddle, as a finite sum of `saddleIntegrand` integrals. -/
theorem airy_integral_saddle_form (c η4 η3 η0 y0 β : ℝ) (hp : 3 * c * y0 + η4 = -β)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (j : ℕ) (a b : ℝ) :
    (∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ)) *
        ∑ i ∈ Finset.range (j + 1),
          (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
            ∫ u in (a - y0)..(b - y0), saddleIntegrand i c β (u : ℂ) := by
  rw [airyPhaseTerm_integral_recentre]
  exact airy_saddle_bridge_integral c β _ _ _ y0 _ _ hp hq j

/-- **Total evaluator for (5.27) at a real saddle.** The Airy integral over `[y0 - K2, y0 + K]`
equals `e(η₀') Σ_i C(j,i) y0^{j-i}` times the explicit two-sided saddle approximations, up to
`Σ_i |C(j,i) y0^{j-i}|` times the explicit error budgets of `saddle_two_sided_error`. -/
theorem airy_saddle_total (c η4 η3 η0 y0 β : ℝ) (hp : 3 * c * y0 + η4 = -β)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (j : ℕ)
    (R K T T' : ℝ) (n nE : ℕ) (R2 K2 T2 T2' : ℝ) (n2 nE2 : ℕ)
    (hKdef : K = R * (Real.sqrt 2 / 2)) (hK2def : K2 = R2 * (Real.sqrt 2 / 2))
    (hn : 0 < n) (hnE : 0 < nE) (hn2 : 0 < n2) (hnE2 : 0 < nE2) (hβ : 0 < β)
    (hR : 0 < R) (hcR : |c| * R ≤ β / 3) (hR2 : 0 < R2) (hcR2 : |c| * R2 ≤ β / 3)
    (hT : 0 < T) (hTR : T ≤ R) (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1)
    (hT' : 0 < T') (hT'K : T' ≤ K)
    (hQ : 4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (hT2 : 0 < T2) (hT2R : T2 ≤ R2) (hz2 : 2 * Real.pi * |c| * T2 ^ 3 ≤ 1)
    (hT2' : 0 < T2') (hT2'K : T2' ≤ K2)
    (hQ2 : 4 * Real.pi * β * T2' ^ 2 + 2 * Real.pi * |c| * T2' ^ 3 ≤ 1) :
    ‖(∫ y in (y0 - K2)..(y0 + K), airyPhaseTerm c η4 η3 η0 j y) -
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) β K2 n2 nE2 +
                saddleTotalApprox i c β K n nE)‖ ≤
      ∑ i ∈ Finset.range (j + 1),
        ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖ *
          (saddleTotalErr i (-c) β K2 R2 T2 T2' n2 nE2 + saddleTotalErr i c β K R T T' n nE) := by
  rw [airy_integral_saddle_form c η4 η3 η0 y0 β hp hq j (y0 - K2) (y0 + K)]
  have e1 : y0 - K2 - y0 = -K2 := by ring
  have e2 : y0 + K - y0 = K := by ring
  rw [e1, e2]
  set E0 := Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ)) with hE0
  have hE : ‖E0‖ = 1 := by
    have h : 2 * (Real.pi : ℂ) * Complex.I *
        ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ) =
        ((2 * Real.pi * (c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0) : ℝ) : ℂ) * Complex.I := by
      push_cast
      ring
    rw [hE0, h, Complex.norm_exp_ofReal_mul_I]
  have hdiff : E0 * (∑ i ∈ Finset.range (j + 1),
        (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
          ∫ u in (-K2)..K, saddleIntegrand i c β (u : ℂ)) -
      E0 * ∑ i ∈ Finset.range (j + 1),
        (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
          ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) β K2 n2 nE2 +
            saddleTotalApprox i c β K n nE) =
      E0 * ∑ i ∈ Finset.range (j + 1),
        (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
          ((∫ u in (-K2)..K, saddleIntegrand i c β (u : ℂ)) -
            ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) β K2 n2 nE2 +
              saddleTotalApprox i c β K n nE)) := by
    rw [← mul_sub, ← Finset.sum_sub_distrib]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hdiff, norm_mul, hE, one_mul]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
  intro i _
  rw [norm_mul]
  refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
  exact saddle_two_sided_error i c β R K T T' n nE R2 K2 T2 T2' n2 nE2 hKdef hK2def hn hnE hn2
    hnE2 hβ hR hcR hR2 hcR2 hT hTR hz hT' hT'K hQ hT2 hT2R hz2 hT2' hT2'K hQ2

end ThreeTen
end DirichletDivisor
