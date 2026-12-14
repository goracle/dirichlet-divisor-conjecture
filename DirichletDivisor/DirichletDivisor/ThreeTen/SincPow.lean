module

public import DirichletDivisor.ThreeTen.SincDeriv
public import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas

set_option linter.style.whitespace false

@[expose] public section

/-!
# Derivatives of powers of `sinc`

`sinc` is smooth with all derivatives bounded by one, so by the Leibniz rule
and the binomial theorem `|(sinc^r)^{(ℓ)}| ≤ r^ℓ` everywhere on `ℝ`.  This is the
uniform (small-argument) half of the sinc-power derivative estimate (5).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem differentiable_iteratedDeriv_sinc (m : ℕ) :
    Differentiable ℝ (iteratedDeriv m Real.sinc) :=
  fun u => differentiableAt_iteratedDeriv_sinc m u

/-- `sinc` is `C^n` for every natural `n`. -/
theorem contDiff_sinc_nat (n : ℕ) : ContDiff ℝ n Real.sinc :=
  contDiff_nat_iff_iteratedDeriv.2
    ⟨fun m _ => (differentiable_iteratedDeriv_sinc m).continuous,
     fun m _ => differentiable_iteratedDeriv_sinc m⟩

/-- Uniform bound on all derivatives of `sinc^r`. -/
theorem abs_iteratedDeriv_sinc_pow_le (r : ℕ) (hr : 1 ≤ r) :
    ∀ (ℓ : ℕ) (u : ℝ),
      |iteratedDeriv ℓ (fun u : ℝ => Real.sinc u ^ r) u| ≤ (r : ℝ) ^ ℓ := by
  induction r, hr using Nat.le_induction with
  | base =>
      intro ℓ u
      simpa using abs_iteratedDeriv_sinc_le_one ℓ u
  | succ r hr ih =>
      intro ℓ u
      have heq : (fun u : ℝ => Real.sinc u ^ (r + 1)) =
          (fun u : ℝ => Real.sinc u ^ r) * Real.sinc := by
        funext u
        simp [pow_succ]
      have hf : ContDiffAt ℝ ℓ (fun u : ℝ => Real.sinc u ^ r) u :=
        ((contDiff_sinc_nat ℓ).pow r).contDiffAt
      have hg : ContDiffAt ℝ ℓ Real.sinc u := (contDiff_sinc_nat ℓ).contDiffAt
      rw [heq, iteratedDeriv_mul hf hg, Nat.cast_succ]
      calc |∑ i ∈ Finset.range (ℓ + 1), (ℓ.choose i : ℝ) *
              iteratedDeriv i (fun u : ℝ => Real.sinc u ^ r) u *
              iteratedDeriv (ℓ - i) Real.sinc u|
          ≤ ∑ i ∈ Finset.range (ℓ + 1), |(ℓ.choose i : ℝ) *
              iteratedDeriv i (fun u : ℝ => Real.sinc u ^ r) u *
              iteratedDeriv (ℓ - i) Real.sinc u| :=
            Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ i ∈ Finset.range (ℓ + 1), (ℓ.choose i : ℝ) * (r : ℝ) ^ i := by
            refine Finset.sum_le_sum fun i _ => ?_
            rw [abs_mul, abs_mul, Nat.abs_cast]
            have h1 := ih i u
            have h2 := abs_iteratedDeriv_sinc_le_one (ℓ - i) u
            have hc : (0 : ℝ) ≤ (ℓ.choose i : ℝ) := Nat.cast_nonneg _
            calc (ℓ.choose i : ℝ) *
                  |iteratedDeriv i (fun u : ℝ => Real.sinc u ^ r) u| *
                  |iteratedDeriv (ℓ - i) Real.sinc u|
                ≤ ((ℓ.choose i : ℝ) * (r : ℝ) ^ i) * 1 :=
                  mul_le_mul (mul_le_mul_of_nonneg_left h1 hc) h2
                    (abs_nonneg _) (by positivity)
              _ = (ℓ.choose i : ℝ) * (r : ℝ) ^ i := mul_one _
        _ = ((r : ℝ) + 1) ^ ℓ := by
            rw [add_pow]
            refine Finset.sum_congr rfl fun i _ => ?_
            simp only [one_pow]
            ring

end ThreeTen
end DirichletDivisor
