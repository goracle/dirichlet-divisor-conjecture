module

public import DirichletDivisor.FrequencyLocalized.HighBandKernelFourierCoefficients

@[expose] public section

open MeasureTheory
open scoped Real

/-!
# Finite-sample identity for the high-band periodic trapezoidal rule

This module performs the finite/infinite interchange in the periodic
trapezoidal rule. Assuming summability of the Fourier coefficients, the
average of M equally spaced samples is the coefficient series weighted by
the finite average of the corresponding characters. A separate arithmetic
lemma will identify those character averages with the divisibility filter.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The j-th equally spaced point on the circle of circumference 4/3. -/
noncomputable def highBandKernelGridPoint (M : ℕ) (j : Fin M) :
    AddCircle highBandKernelPeriod :=
  (((j.val : ℝ) * highBandKernelPeriod / (M : ℝ)) :
    AddCircle highBandKernelPeriod)

/-- The finite average of the n-th Fourier character over the M-point grid. -/
noncomputable def highBandKernelCharacterAverage (M : ℕ) (n : ℤ) : ℂ :=
  (M : ℂ)⁻¹ *
    ∑ j : Fin M,
      AddCircle.fourier n (highBandKernelGridPoint M j)

/-- The finite average of the periodized active integrand over the M-point grid. -/
noncomputable def highBandKernelDiscreteMean (M : ℕ) (ξ : ℝ) : ℂ :=
  (M : ℂ)⁻¹ *
    ∑ j : Fin M,
      highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)

/-- **Finite-sample Fourier identity.** The mean of the M equally spaced
samples is the Fourier-coefficient series weighted by the finite character
average. The remaining root-of-unity lemma will show that the weight is one
exactly on multiples of M and zero otherwise. -/
theorem highBandKernelDiscreteMean_eq_tsum
    (M : ℕ) (hM : 0 < M) (ξ : ℝ)
    (hcoeff : Summable (highBandKernelPeriodicFourierCoeff ξ)) :
    highBandKernelDiscreteMean M ξ =
      ∑' n : ℤ,
        highBandKernelPeriodicFourierCoeff ξ n *
          highBandKernelCharacterAverage M n := by
  letI : Fact (0 < highBandKernelPeriod) :=
    ⟨by unfold highBandKernelPeriod; norm_num⟩
  have hsample :
      ∀ j : Fin M,
        HasSum
          (fun n : ℤ =>
            highBandKernelPeriodicFourierCoeff ξ n *
              AddCircle.fourier n (highBandKernelGridPoint M j))
          (highBandKernelPeriodicFunction ξ
            (highBandKernelGridPoint M j)) := by
    intro j
    simpa only [smul_eq_mul] using
      highBandKernelPeriodicFunction_fourier_hasSum
        ξ (highBandKernelGridPoint M j) hcoeff
  have hsum :
      HasSum
        (fun n : ℤ =>
          ∑ j : Fin M,
            highBandKernelPeriodicFourierCoeff ξ n *
              AddCircle.fourier n (highBandKernelGridPoint M j))
        (∑ j : Fin M,
          highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)) := by
    simpa only [Finset.sum_apply] using
      (hasSum_sum (s := Finset.univ)
        (fun j _ => hsample j))
  have htsum := hsum.tsum_eq
  have hscaled :
      (M : ℂ)⁻¹ *
          (∑ j : Fin M,
            highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)) =
        (M : ℂ)⁻¹ *
          ∑' n : ℤ,
            ∑ j : Fin M,
              highBandKernelPeriodicFourierCoeff ξ n *
                AddCircle.fourier n (highBandKernelGridPoint M j) := by
    rw [htsum]
  rw [highBandKernelDiscreteMean, highBandKernelCharacterAverage]
  calc
    (M : ℂ)⁻¹ *
        (∑ j : Fin M,
          highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j))
      = (M : ℂ)⁻¹ *
          ∑' n : ℤ,
            ∑ j : Fin M,
              highBandKernelPeriodicFourierCoeff ξ n *
                AddCircle.fourier n (highBandKernelGridPoint M j) := hscaled
    _ = ∑' n : ℤ,
          (M : ℂ)⁻¹ *
            (∑ j : Fin M,
              highBandKernelPeriodicFourierCoeff ξ n *
                AddCircle.fourier n (highBandKernelGridPoint M j)) := by
          rw [← tsum_mul_left]
    _ = ∑' n : ℤ,
          highBandKernelPeriodicFourierCoeff ξ n *
            ((M : ℂ)⁻¹ *
              ∑ j : Fin M,
                AddCircle.fourier n (highBandKernelGridPoint M j)) := by
          congr 1
          funext n
          rw [Finset.mul_sum]
          simp only [mul_assoc]
    _ = ∑' n : ℤ,
          highBandKernelPeriodicFourierCoeff ξ n *
            highBandKernelCharacterAverage M n := by
          rfl

end ThreeTen
end DirichletDivisor
