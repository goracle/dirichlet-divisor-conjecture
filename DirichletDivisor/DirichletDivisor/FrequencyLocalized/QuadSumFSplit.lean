module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1StopMain

@[expose] public section

set_option linter.style.whitespace false

/-!
# Splitting the `k`-sum of a Lemma 5.3 integral (risk R8)

`quadSumF_add`: `quadSumF (m+n) a b x = quadSumF m a b x + e(am + bm² - xm) · quadSumF n (a+2bm) b x`.
`l53_integral_split`: the integral `∫_w^z quadSumF (m+n) a b x · x^l e(t x) dx` splits into the head
sum and a shifted tail sum with frequency `t - m` and constant phase `e(am + bm²)`.  This is the
bookkeeping behind the near/far split of the `k`-sum in Hiary's Lemma 5.3: only the `O(l)` indices
`k` with `|t - k| ≤ 2l+2` need the near (partition) evaluator, the rest are far (closed form).
-/

open intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadSumF_add (m n : ℕ) (a b x : ℝ) :
    quadSumF (m + n) a b x = quadSumF m a b x +
      unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2 - x * (m : ℝ)) *
        quadSumF n (a + 2 * b * (m : ℝ)) b x := by
  unfold quadSumF
  rw [Finset.sum_range_add, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl (fun k _ => ?_)
  rw [← unitPhase_add]
  congr 1
  push_cast
  ring

/-- **Integral split** (head sum plus shifted tail sum). -/
theorem l53_integral_split (m n l : ℕ) (a b t w z : ℝ) :
    (∫ x in w..z, quadSumF (m + n) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) =
      (∫ x in w..z, quadSumF m a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) +
        unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) *
          ∫ x in w..z, quadSumF n (a + 2 * b * (m : ℝ)) b x *
            (((x : ℂ)) ^ l * unitPhase ((t - (m : ℝ)) * x)) := by
  have hw : ∀ s' : ℝ, Continuous fun x : ℝ => ((x : ℂ)) ^ l * unitPhase (s' * x) := fun s' =>
    (Complex.continuous_ofReal.pow l).mul (unitPhase_continuous.comp (continuous_const.mul continuous_id))
  have h1 : Continuous fun x : ℝ => quadSumF m a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) :=
    (quadSumF_continuous m a b).mul (hw t)
  have h2 : Continuous fun x : ℝ => quadSumF n (a + 2 * b * (m : ℝ)) b x *
      (((x : ℂ)) ^ l * unitPhase ((t - (m : ℝ)) * x)) :=
    (quadSumF_continuous n _ b).mul (hw _)
  have hpt : ∀ x : ℝ, quadSumF (m + n) a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) =
      quadSumF m a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) +
        unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) *
          (quadSumF n (a + 2 * b * (m : ℝ)) b x *
            (((x : ℂ)) ^ l * unitPhase ((t - (m : ℝ)) * x))) := by
    intro x
    rw [quadSumF_add]
    have key : unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2 - x * (m : ℝ)) * unitPhase (t * x) =
        unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) * unitPhase ((t - (m : ℝ)) * x) := by
      rw [← unitPhase_add, ← unitPhase_add]; congr 1; ring
    calc (quadSumF m a b x + unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2 - x * (m : ℝ)) *
            quadSumF n (a + 2 * b * (m : ℝ)) b x) * (((x : ℂ)) ^ l * unitPhase (t * x))
        = quadSumF m a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) +
          quadSumF n (a + 2 * b * (m : ℝ)) b x * ((x : ℂ) ^ l) *
            (unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2 - x * (m : ℝ)) * unitPhase (t * x)) := by ring
      _ = _ := by rw [key]; ring
  simp_rw [hpt]
  rw [integral_add (h1.intervalIntegrable _ _) ((h2.const_mul _).intervalIntegrable _ _),
    integral_const_mul]

end ThreeTen
end DirichletDivisor
