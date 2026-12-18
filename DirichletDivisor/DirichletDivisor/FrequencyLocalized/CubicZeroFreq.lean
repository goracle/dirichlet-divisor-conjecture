module

public import DirichletDivisor.FrequencyLocalized.CubicFarEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# The zero-frequency boundary integral `∫ F · x^l` (Hiary Lemma 5.3, second family; WP C5)

For `t = 0` the closed form of `CubicFarPart` has a pole at `m = 0`.  Peeling the `m = 0` term of
`F` reduces to the already-proved case `t = -1` with one fewer term and shifted frequency:

  `F(n+1; a-x, b) = 1 + e(a+b) e(-x) F(n; a+2b-x, b)`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem quadSumF_succ_shift (n : ℕ) (a b x : ℝ) :
    quadSumF (n + 1) a b x =
      1 + unitPhase (a + b) * (unitPhase (-x) * quadSumF n (a + 2 * b) b x) := by
  unfold quadSumF
  rw [Finset.sum_range_succ']
  have h : ∀ m ∈ range n,
      unitPhase ((a - x) * (((m + 1 : ℕ) : ℝ)) + b * (((m + 1 : ℕ) : ℝ)) ^ 2) =
        unitPhase (a + b) * (unitPhase (-x) *
          unitPhase ((a + 2 * b - x) * (m : ℝ) + b * (m : ℝ) ^ 2)) := by
    intro m _
    rw [← unitPhase_add, ← unitPhase_add]
    congr 1
    push_cast
    ring
  rw [Finset.sum_congr rfl h, ← Finset.mul_sum, ← Finset.mul_sum]
  have h0 : unitPhase ((a - x) * (((0 : ℕ) : ℝ)) + b * (((0 : ℕ) : ℝ)) ^ 2) = 1 := by
    simp [unitPhase]
  rw [h0]
  ring

theorem integral_complex_pow (l : ℕ) (w z : ℝ) :
    ∫ x in w..z, ((x : ℂ)) ^ l = ((z : ℂ) ^ (l + 1) - (w : ℂ) ^ (l + 1)) / ((l : ℂ) + 1) := by
  have h : (fun x : ℝ => ((x : ℂ)) ^ l) = fun x : ℝ => (((x ^ l : ℝ)) : ℂ) := by
    funext x
    push_cast
    rfl
  rw [h, intervalIntegral.integral_ofReal, integral_pow]
  push_cast
  rfl

/-- **Zero-frequency integral as a quadratic-sum integral with a nonvanishing pole set.** -/
theorem zero_freq_integral_reduction (n l : ℕ) (a b w z : ℝ) :
    ∫ x in w..z, quadSumF (n + 1) a b x * ((x : ℂ) ^ l) =
      ((z : ℂ) ^ (l + 1) - (w : ℂ) ^ (l + 1)) / ((l : ℂ) + 1) +
        unitPhase (a + b) *
          ∫ x in w..z, quadSumF n (a + 2 * b) b x *
            ((x : ℂ) ^ l * unitPhase ((-1 : ℝ) * x)) := by
  have hc1 : Continuous fun x : ℝ => ((x : ℂ)) ^ l := by fun_prop
  have hphase : Continuous fun x : ℝ => unitPhase ((-1 : ℝ) * x) :=
    unitPhase_continuous.comp (continuous_const.mul continuous_id)
  have hF := quadSumF_continuous n (a + 2 * b) b
  have hI1 : IntervalIntegrable (fun x : ℝ => ((x : ℂ)) ^ l) MeasureTheory.volume w z :=
    hc1.intervalIntegrable _ _
  have hI2 : IntervalIntegrable
      (fun x : ℝ => unitPhase (a + b) * (quadSumF n (a + 2 * b) b x *
        ((x : ℂ) ^ l * unitPhase ((-1 : ℝ) * x)))) MeasureTheory.volume w z :=
    (continuous_const.mul (hF.mul (hc1.mul hphase))).intervalIntegrable _ _
  have e : ∀ x : ℝ, quadSumF (n + 1) a b x * ((x : ℂ) ^ l) =
      ((x : ℂ) ^ l) + unitPhase (a + b) * (quadSumF n (a + 2 * b) b x *
        ((x : ℂ) ^ l * unitPhase ((-1 : ℝ) * x))) := by
    intro x
    rw [quadSumF_succ_shift]
    have : unitPhase (-x) = unitPhase ((-1 : ℝ) * x) := by congr 1; ring
    rw [this]
    ring
  simp only [e]
  rw [intervalIntegral.integral_add hI1 hI2, integral_complex_pow,
    intervalIntegral.integral_const_mul]

/-- **Zero-frequency integral as pole sums**, via the `t = -1` closed form. -/
theorem zero_freq_integral_poleSums (n l : ℕ) (a b w z : ℝ) :
    ∫ x in w..z, quadSumF (n + 1) a b x * ((x : ℂ) ^ l) =
      ((z : ℂ) ^ (l + 1) - (w : ℂ) ^ (l + 1)) / ((l : ℂ) + 1) +
        unitPhase (a + b) *
          ∑ i ∈ range (l + 1), farCoeff l i *
            ((z : ℂ) ^ i * unitPhase ((-1 : ℝ) * z) *
                poleSum n (l - i + 1) (((-1 : ℝ) : ℝ) : ℂ) (a + 2 * b - z) b -
              (w : ℂ) ^ i * unitPhase ((-1 : ℝ) * w) *
                poleSum n (l - i + 1) (((-1 : ℝ) : ℝ) : ℂ) (a + 2 * b - w) b) := by
  rw [zero_freq_integral_reduction]
  congr 2
  exact far_integral_poleSums n l (a + 2 * b) b (-1) w z (fun m _ => by
    have : (0 : ℝ) ≤ (m : ℝ) := Nat.cast_nonneg m
    intro h
    linarith)

end ThreeTen
end DirichletDivisor
