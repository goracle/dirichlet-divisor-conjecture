module

public import DirichletDivisor.FrequencyLocalized.HighBandKernelFourierCoefficients
public import DirichletDivisor.FrequencyLocalized.HighBandKernelFourierSummability
public import Mathlib.Algebra.Field.GeomSum
public import Mathlib.Analysis.SpecialFunctions.Complex.Log

@[expose] public section

open MeasureTheory
open scoped Real

/-!
# Finite-sample identity for the high-band periodic trapezoidal rule

This module performs the finite/infinite interchange in the periodic
trapezoidal rule. Assuming summability of the Fourier coefficients, the
average of M equally spaced samples is the coefficient series weighted by
the finite average of the corresponding characters. The geometric-series
identity evaluates that average as the divisibility filter.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The j-th equally spaced point on the circle of circumference 4/3. -/
noncomputable def highBandKernelGridPoint (M j : ℕ) :
    AddCircle highBandKernelPeriod :=
  (((j : ℝ) * highBandKernelPeriod / (M : ℝ)) :
    AddCircle highBandKernelPeriod)

/-- The finite average of the n-th Fourier character over the M-point grid. -/
noncomputable def highBandKernelCharacterAverage (M : ℕ) (n : ℤ) : ℂ :=
  (M : ℂ)⁻¹ *
    ∑ j ∈ Finset.range M,
      AddCircle.fourier n (highBandKernelGridPoint M j)

/-- The finite average of the periodized active integrand over the M-point grid. -/
noncomputable def highBandKernelDiscreteMean (M : ℕ) (ξ : ℝ) : ℂ :=
  (M : ℂ)⁻¹ *
    ∑ j ∈ Finset.range M,
      highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)

/-- **Finite-sample Fourier identity.** The mean of the M equally spaced
samples is the Fourier-coefficient series weighted by the finite character
average. -/
theorem highBandKernelDiscreteMean_eq_tsum
    (M : ℕ) (ξ : ℝ)
    (hcoeff : Summable (highBandKernelPeriodicFourierCoeff ξ)) :
    highBandKernelDiscreteMean M ξ =
      ∑' n : ℤ,
        highBandKernelPeriodicFourierCoeff ξ n *
          highBandKernelCharacterAverage M n := by
  letI : Fact (0 < highBandKernelPeriod) :=
    ⟨by unfold highBandKernelPeriod; norm_num⟩
  have hsample :
      ∀ j ∈ Finset.range M,
        HasSum
          (fun n : ℤ =>
            highBandKernelPeriodicFourierCoeff ξ n *
              AddCircle.fourier n (highBandKernelGridPoint M j))
          (highBandKernelPeriodicFunction ξ
            (highBandKernelGridPoint M j)) := by
    intro j hj
    simpa only [smul_eq_mul] using
      highBandKernelPeriodicFunction_fourier_hasSum
        ξ (highBandKernelGridPoint M j) hcoeff
  have hsum :
      HasSum
        (fun n : ℤ =>
          ∑ j ∈ Finset.range M,
            highBandKernelPeriodicFourierCoeff ξ n *
              AddCircle.fourier n (highBandKernelGridPoint M j))
        (∑ j ∈ Finset.range M,
          highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)) :=
    hasSum_sum hsample
  have htsum := hsum.tsum_eq
  have hscaled :
      (M : ℂ)⁻¹ *
          (∑ j ∈ Finset.range M,
            highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j)) =
        (M : ℂ)⁻¹ *
          ∑' n : ℤ,
            ∑ j ∈ Finset.range M,
              highBandKernelPeriodicFourierCoeff ξ n *
                AddCircle.fourier n (highBandKernelGridPoint M j) := by
    rw [htsum]
  rw [highBandKernelDiscreteMean, highBandKernelCharacterAverage]
  calc
    (M : ℂ)⁻¹ *
        (∑ j ∈ Finset.range M,
          highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j))
      = (M : ℂ)⁻¹ *
          ∑' n : ℤ,
            ∑ j ∈ Finset.range M,
              highBandKernelPeriodicFourierCoeff ξ n *
                AddCircle.fourier n (highBandKernelGridPoint M j) := hscaled
    _ = ∑' n : ℤ,
          (M : ℂ)⁻¹ *
            (∑ j ∈ Finset.range M,
              highBandKernelPeriodicFourierCoeff ξ n *
                AddCircle.fourier n (highBandKernelGridPoint M j)) := by
          rw [← tsum_mul_left]
    _ = ∑' n : ℤ,
          highBandKernelPeriodicFourierCoeff ξ n *
            ((M : ℂ)⁻¹ *
              ∑ j ∈ Finset.range M,
                AddCircle.fourier n (highBandKernelGridPoint M j)) := by
          congr 1
          funext n
          have hfactor :
              (∑ j ∈ Finset.range M,
                highBandKernelPeriodicFourierCoeff ξ n *
                  AddCircle.fourier n (highBandKernelGridPoint M j)) =
                highBandKernelPeriodicFourierCoeff ξ n *
                  ∑ j ∈ Finset.range M,
                    AddCircle.fourier n (highBandKernelGridPoint M j) := by
            rw [← Finset.mul_sum]
          rw [hfactor]
          ring
    _ = ∑' n : ℤ,
          highBandKernelPeriodicFourierCoeff ξ n *
            highBandKernelCharacterAverage M n := by
          rfl

/-- The basic M-th root of unity associated to Fourier mode n. -/
noncomputable def highBandKernelGridRoot (M : ℕ) (n : ℤ) : ℂ :=
  Complex.exp
    (2 * Real.pi * Complex.I * (n : ℂ) / (M : ℂ))

/-- At the j-th grid point, the n-th circle character is the j-th power of
the basic M-th root of unity. -/
theorem highBandKernelGridPoint_character
    (M : ℕ) (hM : 0 < M) (n : ℤ) (j : ℕ) :
    AddCircle.fourier n (highBandKernelGridPoint M j) =
      highBandKernelGridRoot M n ^ j := by
  rw [AddCircle.fourier_coe_apply]
  have hMne : (M : ℂ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hM)
  have hDne : (highBandKernelPeriod : ℂ) ≠ 0 := by
    unfold highBandKernelPeriod
    norm_num
  have hphase :
      2 * Real.pi * Complex.I * (n : ℂ) *
          (((j : ℝ) * highBandKernelPeriod / (M : ℝ) : ℝ) : ℂ) /
          (highBandKernelPeriod : ℂ) =
        (2 * Real.pi * Complex.I * (n : ℂ) / (M : ℂ)) *
          (j : ℂ) := by
    push_cast
    field_simp [hMne, hDne]
    ring
  rw [highBandKernelGridPoint, hphase, Complex.exp_mul_natCast]
  rfl

/-- The basic root has M-th power one. -/
theorem highBandKernelGridRoot_pow
    (M : ℕ) (hM : 0 < M) (n : ℤ) :
    highBandKernelGridRoot M n ^ M = 1 := by
  have hMne : (M : ℂ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hM)
  have hphase :
      (M : ℂ) *
          (2 * Real.pi * Complex.I * (n : ℂ) / (M : ℂ)) =
        (n : ℂ) * (2 * Real.pi * Complex.I) := by
    field_simp [hMne]
    ring
  rw [highBandKernelGridRoot, ← Complex.exp_natCast_mul, hphase]
  exact (Complex.exp_eq_one_iff).2 ⟨n, by ring⟩

/-- If the Fourier mode is not divisible by M, the basic root is not one. -/
theorem highBandKernelGridRoot_ne_one
    (M : ℕ) (hM : 0 < M) (n : ℤ)
    (hndvd : ¬ (M : ℤ) ∣ n) :
    highBandKernelGridRoot M n ≠ 1 := by
  intro hz
  have hMne : (M : ℂ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hM)
  have hpi : (2 * Real.pi * Complex.I : ℂ) ≠ 0 := by
    exact mul_ne_zero
      (mul_ne_zero (by norm_num : (2 : ℂ) ≠ 0)
        (by exact_mod_cast Real.pi_ne_zero))
      Complex.I_ne_zero
  obtain ⟨k, hk⟩ := (Complex.exp_eq_one_iff).mp (by
    simpa [highBandKernelGridRoot] using hz)
  have hmul := congrArg (fun z : ℂ => z * (M : ℂ)) hk
  have hleft :
      (2 * Real.pi * Complex.I * (n : ℂ) / (M : ℂ)) *
          (M : ℂ) =
        (2 * Real.pi * Complex.I) * (n : ℂ) := by
    field_simp [hMne]
  rw [hleft] at hmul
  have hcast :
      (n : ℂ) = (M : ℂ) * (k : ℂ) := by
    apply (mul_left_cancel₀ hpi)
    calc
      (2 * Real.pi * Complex.I) * (n : ℂ) =
          (k : ℂ) * (2 * Real.pi * Complex.I) * (M : ℂ) := hmul
      _ = (2 * Real.pi * Complex.I) * ((M : ℂ) * (k : ℂ)) := by ring
  have hInt : n = (M : ℤ) * k := by exact_mod_cast hcast
  exact hndvd ⟨k, hInt⟩

/-- Finite geometric-series evaluation of the grid character. -/
theorem highBandKernelCharacterAverage_eq
    (M : ℕ) (hM : 0 < M) (n : ℤ) :
    highBandKernelCharacterAverage M n =
      if (M : ℤ) ∣ n then 1 else 0 := by
  let z : ℂ := highBandKernelGridRoot M n
  have hchar : ∀ j ∈ Finset.range M,
      AddCircle.fourier n (highBandKernelGridPoint M j) = z ^ j := by
    intro j hj
    exact highBandKernelGridPoint_character M hM n j
  have hzM : z ^ M = 1 := highBandKernelGridRoot_pow M hM n
  rw [highBandKernelCharacterAverage]
  by_cases hd : (M : ℤ) ∣ n
  · obtain ⟨k, hk⟩ := hd
    have hz : z = 1 := by
      dsimp [z, highBandKernelGridRoot]
      rw [hk]
      have hMne : (M : ℂ) ≠ 0 := by
        exact_mod_cast (Nat.ne_of_gt hM)
      have hphase :
          2 * Real.pi * Complex.I * ((M : ℤ) : ℂ) * (k : ℂ) /
              (M : ℂ) =
            (k : ℂ) * (2 * Real.pi * Complex.I) := by
        field_simp [hMne]
        ring
      rw [hphase]
      exact (Complex.exp_eq_one_iff).2 ⟨k, by ring⟩
    have hsum :
        (∑ j ∈ Finset.range M,
          AddCircle.fourier n (highBandKernelGridPoint M j)) = (M : ℂ) := by
      calc
        _ = ∑ j ∈ Finset.range M, z ^ j := by
          apply Finset.sum_congr rfl
          intro j hj
          exact hchar j hj
        _ = (M : ℂ) := by simp [hz]
    simp [hsum, hd, inv_mul_cancel₀ (show (M : ℂ) ≠ 0 by
      exact_mod_cast (Nat.ne_of_gt hM))]
  · have hz1 : z ≠ 1 :=
      highBandKernelGridRoot_ne_one M hM n hd
    have hgeom :
        (∑ j ∈ Finset.range M, z ^ j) * (z - 1) = z ^ M - 1 :=
      geom_sum_mul z M
    have hsumRangeZero :
        (∑ j ∈ Finset.range M, z ^ j) = 0 := by
      have hzero :
          (∑ j ∈ Finset.range M, z ^ j) * (z - 1) = 0 := by
        rw [hgeom, hzM]
        ring
      exact (mul_eq_zero.mp hzero).resolve_right (sub_ne_zero.mpr hz1)
    have hsum :
        (∑ j ∈ Finset.range M,
          AddCircle.fourier n (highBandKernelGridPoint M j)) = 0 := by
      calc
        _ = ∑ j ∈ Finset.range M, z ^ j := by
          apply Finset.sum_congr rfl
          intro j hj
          exact hchar j hj
        _ = 0 := hsumRangeZero
    simp [hsum, hd]



/-- After evaluating the finite character averages, only Fourier modes
divisible by M survive. This is the exact finite-sample alias identity
before reindexing the surviving modes by their quotient. -/
theorem highBandKernelDiscreteMean_eq_multiples_filtered_tsum
    (M : ℕ) (hM : 0 < M) (ξ : ℝ)
    (hcoeff : Summable (highBandKernelPeriodicFourierCoeff ξ)) :
    highBandKernelDiscreteMean M ξ =
      ∑' n : ℤ,
        if (M : ℤ) ∣ n then
          highBandKernelPeriodicFourierCoeff ξ n
        else 0 := by
  rw [highBandKernelDiscreteMean_eq_tsum M ξ hcoeff]
  apply tsum_congr
  intro n
  rw [highBandKernelCharacterAverage_eq M hM n]
  split_ifs <;> simp



/-- Unconditional form of the finite-sample alias identity: the coefficient
summability premise is discharged by the Gevrey-decay theorem. -/
theorem highBandKernelDiscreteMean_eq_multiples_filtered_tsum_unconditional
    (M : ℕ) (hM : 0 < M) (ξ : ℝ) :
    highBandKernelDiscreteMean M ξ =
      ∑' n : ℤ,
        if (M : ℤ) ∣ n then
          highBandKernelPeriodicFourierCoeff ξ n
        else 0 :=
  highBandKernelDiscreteMean_eq_multiples_filtered_tsum
    M hM ξ (highBandKernelPeriodicFourierCoeff_summable ξ)


/-- The set of integer frequencies divisible by M, viewed as a subtype. -/
def highBandKernelMultiples (M : ℕ) : Type :=
  {n : ℤ // (M : ℤ) ∣ n}

/-- Nonzero M identifies the integers with the integer frequencies divisible
by M. This is the exact quotient reindexing behind the trapezoidal aliases. -/
noncomputable def highBandKernelMultiplesEquiv
    (M : ℕ) (hM : 0 < M) :
    ℤ ≃ highBandKernelMultiples M where
  toFun k := ⟨(M : ℤ) * k, ⟨k, by ring⟩⟩
  invFun n := Classical.choose n.property
  left_inv k := by
    have hMne : (M : ℤ) ≠ 0 := by
      exact_mod_cast (Nat.ne_of_gt hM)
    apply (mul_left_cancel₀ hMne)
    exact (Classical.choose_spec
      (show (M : ℤ) ∣ (M : ℤ) * k from ⟨k, by ring⟩)).symm
  right_inv n := by
    apply Subtype.ext
    exact (Classical.choose_spec n.property).symm

/-- Reindex a series supported on the M-divisible frequencies by its
integer quotient. -/
theorem highBandKernelFilteredTsum_eq_integer_alias_tsum
    (M : ℕ) (hM : 0 < M) (f : ℤ → ℂ) :
    (∑' n : ℤ, if (M : ℤ) ∣ n then f n else 0) =
      ∑' k : ℤ, f ((M : ℤ) * k) := by
  classical
  let S := highBandKernelMultiples M
  calc
    (∑' n : ℤ, if (M : ℤ) ∣ n then f n else 0)
      = ∑' n : S, f n.1 := by
          rw [← tsum_subtype]
          congr 1
          funext n
          simp [S, highBandKernelMultiples, Set.indicator]
    _ = ∑' k : ℤ, f ((M : ℤ) * k) := by
          simpa [S, highBandKernelMultiples, highBandKernelMultiplesEquiv]
            using (highBandKernelMultiplesEquiv M hM).tsum_eq
              (fun n : S => f n.1) |>.symm

/-- Exact integer-alias formula for the discrete mean. Its central term is
the zero Fourier coefficient; all remaining terms are the noncentral aliases
at integer multiples of M. -/
theorem highBandKernelDiscreteMean_eq_integer_alias_tsum
    (M : ℕ) (hM : 0 < M) (ξ : ℝ) :
    highBandKernelDiscreteMean M ξ =
      ∑' k : ℤ,
        highBandKernelPeriodicFourierCoeff ξ ((M : ℤ) * k) := by
  rw [highBandKernelDiscreteMean_eq_multiples_filtered_tsum_unconditional M hM ξ]
  exact highBandKernelFilteredTsum_eq_integer_alias_tsum
    M hM (highBandKernelPeriodicFourierCoeff ξ)



/-- Split the full integer alias series into its central term and the
positive/negative noncentral aliases. This is the form consumed by the
paired square-root Fourier-tail estimate. -/
theorem highBandKernelIntegerAliasSplit
    (M : ℕ) (hM : 0 < M) (ξ : ℝ) :
    (∑' k : ℤ,
      highBandKernelPeriodicFourierCoeff ξ ((M : ℤ) * k)) =
      highBandKernelPeriodicFourierCoeff ξ 0 +
        (∑' n : ℕ+,
          highBandKernelPeriodicFourierCoeff ξ ((M : ℤ) * (n : ℤ))) +
        ∑' n : ℕ+,
          highBandKernelPeriodicFourierCoeff ξ (-((M : ℤ) * (n : ℤ))) := by
  let g : ℤ → ℂ := fun k =>
    highBandKernelPeriodicFourierCoeff ξ ((M : ℤ) * k)
  have hMne : (M : ℤ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  have hmul : Function.Injective (fun k : ℤ => (M : ℤ) * k) := by
    intro a b hab
    exact mul_left_cancel₀ hMne hab
  have hsum : Summable g := by
    exact (highBandKernelPeriodicFourierCoeff_summable ξ).comp_injective hmul
  simpa [g, mul_neg, mul_assoc] using
    (tsum_int_eq_zero_add_tsum_pnat hsum)

end ThreeTen
end DirichletDivisor
