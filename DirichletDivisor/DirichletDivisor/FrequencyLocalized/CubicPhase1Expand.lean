module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Lead

@[expose] public section

set_option linter.style.whitespace false

/-!
# Term-wise expansion of the endpoint integral for a quadratic-sum factor

`l53G (x ↦ F(n; a, b; αx)) 0 y u v = ∑_{m<n} e(a m + b m²) ∫_u^v e((y - α m) x) dx`,
since `F(n; a, b; z) = ∑_{m<n} e((a - z) m + b m²)`.  Each summand is an elementary exponential integral,
the form that feeds the Lemma 5.5 family evaluation after the `y`-integral is taken.
-/

open intervalIntegral MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

theorem l53G_quadSumF_expand (n : ℕ) (a b α y u v : ℝ) :
    l53G (fun x => quadSumF n a b (α * x)) 0 y u v =
      ∑ m ∈ Finset.range n, unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) *
        ∫ x in u..v, unitPhase ((y - α * (m : ℝ)) * x) := by
  unfold l53G quadSumF
  simp only [Finset.sum_mul]
  have hi : ∀ m ∈ Finset.range n, IntervalIntegrable
      (fun x : ℝ => unitPhase ((a - α * x) * (m : ℝ) + b * (m : ℝ) ^ 2) *
        ((x : ℂ) ^ 0 * unitPhase (y * x))) volume u v := by
    intro m _
    refine Continuous.intervalIntegrable ?_ _ _
    exact (unitPhase_continuous.comp (by fun_prop)).mul
      (continuous_const.mul (unitPhase_continuous.comp (by fun_prop)))
  rw [intervalIntegral.integral_finsetSum hi]
  · refine Finset.sum_congr rfl fun m _ => ?_
    rw [← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr fun x _ => ?_
    simp only [pow_zero, one_mul]
    rw [← unitPhase_add, ← unitPhase_add]
    congr 1
    ring

end ThreeTen
end DirichletDivisor
