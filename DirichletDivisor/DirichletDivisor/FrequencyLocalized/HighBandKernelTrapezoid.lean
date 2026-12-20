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
    simpa using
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
          rw [← Finset.mul_sum]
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
    (M : ℕ) (hM : 0 < M) (n : ℤ) (j : Fin M) :
    AddCircle.fourier n (highBandKernelGridPoint M j) =
      highBandKernelGridRoot M n ^ j.val := by
  rw [AddCircle.fourier_coe_apply]
  have hMne : (M : ℂ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hM)
  have hDne : (highBandKernelPeriod : ℂ) ≠ 0 := by
    unfold highBandKernelPeriod
    norm_num
  have hphase :
      2 * Real.pi * Complex.I * (n : ℂ) *
          (((j.val : ℝ) * highBandKernelPeriod / (M : ℝ) : ℝ) : ℂ) /
          (highBandKernelPeriod : ℂ) =
        (2 * Real.pi * Complex.I * (n : ℂ) / (M : ℂ)) *
          (j.val : ℂ) := by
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
    apply mul_ne_zero
    · apply mul_ne_zero
      · exact_mod_cast (mul_ne_zero (by norm_num : (2 : ℝ) ≠ 0) Real.pi_ne_zero)
      · exact Complex.I_ne_zero
    · norm_num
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
  have hchar : ∀ j : Fin M,
      AddCircle.fourier n (highBandKernelGridPoint M j) = z ^ j.val := by
    intro j
    exact highBandKernelGridPoint_character M hM n j
  have hsumRange :
      (∑ j ∈ Finset.range M, z ^ j) =
        ∑ j : Fin M, z ^ j.val := by
    simpa only [Fin.sum_univ_eq_sum_range] using
      (show (∑ j : Fin M, z ^ j.val) =
        ∑ j ∈ Finset.range M, z ^ j by
          rfl)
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
    have hsum : (∑ j : Fin M, z ^ j.val) = (M : ℂ) := by
      simp [hz]
    simp [highBandKernelCharacterAverage, hchar, hsum, hM.ne']
  · have hz1 : z ≠ 1 := by
      exact highBandKernelGridRoot_ne_one M hM n hd
    have hgeom :
        (∑ j ∈ Finset.range M, z ^ j) * (z - 1) = z ^ M - 1 :=
      geom_sum_mul z M
    have hsumRangeZero : (∑ j ∈ Finset.range M, z ^ j) = 0 := by
      have hzero : (∑ j ∈ Finset.range M, z ^ j) * (z - 1) = 0 := by
        rw [hgeom, hzM]
        ring
      exact (mul_eq_zero.mp hzero).resolve_right (sub_ne_zero.mpr hz1)
    have hsum : (∑ j : Fin M, z ^ j.val) = 0 := by
      rw [← hsumRange]
      exact hsumRangeZero
    simp [highBandKernelCharacterAverage, hchar, hsum, hd]


end ThreeTen
end DirichletDivisor
