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
  unfold highBandKernelDiscreteMean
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
  rw [highBandKernelGridPoint, AddCircle.fourier_coe_apply]
  have hMne : (M : ℂ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hM)
  have hDne : (highBandKernelPeriod : ℂ) ≠ 0 := by
    unfold highBandKernelPeriod
    norm_num
  have hphase :
      2 * Real.pi * Complex.I * (n : ℂ) *
          (((j : ℝ) * highBandKernelPeriod / (M : ℝ) : ℝ) : ℂ) /
          (highBandKernelPeriod : ℂ) =
        (j : ℂ) * (2 * Real.pi * Complex.I * (n : ℂ) / (M : ℂ)) := by
    push_cast
    field_simp [hMne, hDne]
    try ring
  rw [hphase, Complex.exp_natCast_mul]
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
  have hMne : (M : ℂ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  by_cases hd : (M : ℤ) ∣ n
  · obtain ⟨k, hk⟩ := id hd
    have hz : z = 1 := by
      show Complex.exp (2 * Real.pi * Complex.I * (n : ℂ) / (M : ℂ)) = 1
      rw [hk]
      push_cast
      have hphase :
          2 * Real.pi * Complex.I * ((M : ℂ) * (k : ℂ)) / (M : ℂ) =
            (k : ℂ) * (2 * Real.pi * Complex.I) := by
        field_simp [hMne]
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
    rw [hsum, if_pos hd, inv_mul_cancel₀ hMne]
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
    rw [hsum, if_neg hd, mul_zero]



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
  have hMne : (M : ℤ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hM)
  have hmul : Function.Injective (fun k : ℤ => (M : ℤ) * k) :=
    fun a b h => mul_left_cancel₀ hMne h
  have hsupp : Function.support (fun n : ℤ => if (M : ℤ) ∣ n then f n else 0) ⊆
      Set.range (fun k : ℤ => (M : ℤ) * k) := by
    intro n hn
    by_cases hd : (M : ℤ) ∣ n
    · obtain ⟨k, hk⟩ := hd
      exact ⟨k, hk.symm⟩
    · exact (hn (if_neg hd)).elim
  exact (hmul.tsum_eq hsupp).symm.trans (tsum_congr fun k => by
    show (if (M : ℤ) ∣ (M : ℤ) * k then f ((M : ℤ) * k) else 0) = f ((M : ℤ) * k)
    exact if_pos ⟨k, rfl⟩)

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



/-- The noncentral positive-frequency samples of the shifted kernel. -/
noncomputable def highBandKernelPositiveAliasNorm (M ξ : ℝ) (n : ℕ+) : ℝ :=
  ‖highBandKernelComplexFourier (ξ - M * (n : ℝ))‖

/-- The noncentral negative-frequency samples of the shifted kernel. -/
noncomputable def highBandKernelNegativeAliasNorm (M ξ : ℝ) (n : ℕ+) : ℝ :=
  ‖highBandKernelComplexFourier (ξ + M * (n : ℝ))‖

/-- Reindex the positive/negative alias-pair series from positive integers
to the existing natural-indexed tail ledger. -/
theorem highBandKernelAliasPairSeries_pnat
    (M ξ : ℝ) :
    (∑' n : ℕ+,
      (highBandKernelPositiveAliasNorm M ξ n +
        highBandKernelNegativeAliasNorm M ξ n)) =
      highBandKernelAliasPairSeries M ξ := by
  unfold highBandKernelAliasPairSeries
  have hcongr : ∀ n : ℕ,
      (‖highBandKernelComplexFourier (ξ - M * ((n + 1 : ℕ) : ℝ))‖ +
        ‖highBandKernelComplexFourier (ξ + M * ((n + 1 : ℕ) : ℝ))‖) =
        highBandKernelAliasPair M ξ n := by
    intro n
    unfold highBandKernelAliasPair
    rw [mul_comm M]
  calc
    (∑' n : ℕ+,
      (highBandKernelPositiveAliasNorm M ξ n +
        highBandKernelNegativeAliasNorm M ξ n))
        = ∑' n : ℕ+, (fun m : ℕ =>
            ‖highBandKernelComplexFourier (ξ - M * (m : ℝ))‖ +
              ‖highBandKernelComplexFourier (ξ + M * (m : ℝ))‖) (n : ℕ) := rfl
    _ = ∑' n : ℕ, (fun m : ℕ =>
            ‖highBandKernelComplexFourier (ξ - M * (m : ℝ))‖ +
              ‖highBandKernelComplexFourier (ξ + M * (m : ℝ))‖) (n + 1) :=
        tsum_pnat_eq_tsum_succ (f := fun m : ℕ =>
            ‖highBandKernelComplexFourier (ξ - M * (m : ℝ))‖ +
              ‖highBandKernelComplexFourier (ξ + M * (m : ℝ))‖)
    _ = ∑' n : ℕ, highBandKernelAliasPair M ξ n := tsum_congr hcongr

/-- Exact central-plus-alias decomposition with a direct norm bound. The
noncentral error is at most 3/4 times the paired complex Fourier-alias series
at spacing 3M/4. -/
theorem highBandKernelDiscreteMean_alias_norm_le
    (M : ℕ) (hM : 0 < M) (ξ : ℝ) :
    ‖highBandKernelDiscreteMean M ξ -
        highBandKernelPeriodicFourierCoeff ξ 0‖ ≤
      (3 / 4 : ℝ) *
        highBandKernelAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ := by
  let g : ℤ → ℂ := fun k =>
    highBandKernelPeriodicFourierCoeff ξ ((M : ℤ) * k)
  have hMne : (M : ℤ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  have hmul : Function.Injective (fun k : ℤ => (M : ℤ) * k) := by
    intro a b hab
    exact mul_left_cancel₀ hMne hab
  have hsumInt : Summable g := by
    exact (highBandKernelPeriodicFourierCoeff_summable ξ).comp_injective hmul
  have hpnat := (summable_int_iff_summable_nat_and_neg.mp hsumInt)
  have hposPNat : Summable (fun n : ℕ+ => g (n : ℤ)) :=
    (summable_pnat_iff_summable_nat (f := fun n : ℕ => g (n : ℤ))).mpr hpnat.1
  have hnegPNat : Summable (fun n : ℕ+ => g (-(n : ℤ))) :=
    (summable_pnat_iff_summable_nat (f := fun n : ℕ => g (-(n : ℤ)))).mpr hpnat.2
  have hposNorm := hposPNat.norm
  have hnegNorm := hnegPNat.norm
  let Meff : ℝ := (3 / 4 : ℝ) * (M : ℝ)
  have hposTerm (n : ℕ+) :
      ‖g (n : ℤ)‖ =
        (3 / 4 : ℝ) *
          ‖highBandKernelComplexFourier
            (ξ - Meff * (n : ℝ))‖ := by
    show ‖highBandKernelPeriodicFourierCoeff ξ ((M : ℤ) * (n : ℤ))‖ = _
    rw [highBandKernelPeriodicFourierCoeff_eq]
    have hfreq :
        ξ - (3 / 4 : ℝ) * (((M : ℤ) * (n : ℤ) : ℤ) : ℝ) =
          ξ - Meff * (n : ℝ) := by
      push_cast
      dsimp [Meff]
      ring
    rw [hfreq, norm_mul, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 4)]
  have hnegTerm (n : ℕ+) :
      ‖g (-(n : ℤ))‖ =
        (3 / 4 : ℝ) *
          ‖highBandKernelComplexFourier
            (ξ + Meff * (n : ℝ))‖ := by
    show ‖highBandKernelPeriodicFourierCoeff ξ ((M : ℤ) * (-(n : ℤ)))‖ = _
    rw [highBandKernelPeriodicFourierCoeff_eq]
    have hfreq :
        ξ - (3 / 4 : ℝ) * (((M : ℤ) * (-(n : ℤ)) : ℤ) : ℝ) =
          ξ + Meff * (n : ℝ) := by
      push_cast
      dsimp [Meff]
      ring
    rw [hfreq, norm_mul, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 4)]
  have hsplit := highBandKernelIntegerAliasSplit M hM ξ
  have hdiff :
      highBandKernelDiscreteMean M ξ -
          highBandKernelPeriodicFourierCoeff ξ 0 =
        (∑' n : ℕ+, g (n : ℤ)) +
          ∑' n : ℕ+, g (-(n : ℤ)) := by
    rw [highBandKernelDiscreteMean_eq_integer_alias_tsum M hM ξ, hsplit]
    dsimp only [g]
    simp only [mul_neg]
    ring
  have hpair :
      (∑' n : ℕ+, ‖g (n : ℤ)‖) +
        (∑' n : ℕ+, ‖g (-(n : ℤ))‖) =
      (3 / 4 : ℝ) *
        highBandKernelAliasPairSeries Meff ξ := by
    calc
      (∑' n : ℕ+, ‖g (n : ℤ)‖) +
          (∑' n : ℕ+, ‖g (-(n : ℤ))‖)
        = ∑' n : ℕ+,
            (‖g (n : ℤ)‖ + ‖g (-(n : ℤ))‖) := by
              rw [← Summable.tsum_add hposNorm hnegNorm]
      _ = ∑' n : ℕ+,
            ((3 / 4 : ℝ) *
              (highBandKernelPositiveAliasNorm Meff ξ n +
                highBandKernelNegativeAliasNorm Meff ξ n)) := by
              apply tsum_congr
              intro n
              rw [hposTerm, hnegTerm]
              unfold highBandKernelPositiveAliasNorm highBandKernelNegativeAliasNorm
              ring
      _ = (3 / 4 : ℝ) *
            (∑' n : ℕ+,
              (highBandKernelPositiveAliasNorm Meff ξ n +
                highBandKernelNegativeAliasNorm Meff ξ n)) := by
              rw [← tsum_mul_left]
      _ = (3 / 4 : ℝ) * highBandKernelAliasPairSeries Meff ξ := by
              rw [highBandKernelAliasPairSeries_pnat Meff ξ]
  calc
    ‖highBandKernelDiscreteMean M ξ -
        highBandKernelPeriodicFourierCoeff ξ 0‖
      = ‖(∑' n : ℕ+, g (n : ℤ)) +
          ∑' n : ℕ+, g (-(n : ℤ))‖ := by rw [hdiff]
    _ ≤ ‖∑' n : ℕ+, g (n : ℤ)‖ +
          ‖∑' n : ℕ+, g (-(n : ℤ))‖ := norm_add_le _ _
    _ ≤ (∑' n : ℕ+, ‖g (n : ℤ)‖) +
          (∑' n : ℕ+, ‖g (-(n : ℤ))‖) :=
        add_le_add (norm_tsum_le_tsum_norm hposNorm)
          (norm_tsum_le_tsum_norm hnegNorm)
    _ = (3 / 4 : ℝ) *
          highBandKernelAliasPairSeries Meff ξ := hpair

/-- The trapezoidal kernel approximation is the interval length times the
real part of the equally spaced sample mean. -/
noncomputable def highBandKernelTrapezoidValue
    (M : ℕ) (ξ : ℝ) : ℝ :=
  (4 / 3 : ℝ) * (highBandKernelDiscreteMean M ξ).re

/-- The trapezoidal approximation to the real high-band kernel has an
explicit stretched-exponential error. With effective alias spacing 3M/4,
the error is at most the paired Fourier-alias series. -/
theorem highBandKernelTrapezoidValue_error
    (M : ℕ) (hM : 0 < M) (U ξ : ℝ)
    (hU : 0 ≤ U) (hξ : |ξ| ≤ U)
    (hMU : 2 * U ≤ (3 / 4 : ℝ) * (M : ℝ))
    (hA : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ))) :
    |highBandKernel ξ - highBandKernelTrapezoidValue M ξ| ≤
      highBandKernelAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ := by
  have hcentral :
      highBandKernel ξ =
        (4 / 3 : ℝ) *
          (highBandKernelPeriodicFourierCoeff ξ 0).re := by
    have hcoeff :
        highBandKernelPeriodicFourierCoeff ξ 0 =
          ((3 / 4 : ℝ) : ℂ) *
            highBandKernelComplexFourier ξ := by
      simpa using highBandKernelPeriodicFourierCoeff_eq ξ 0
    have hreal :
        highBandKernel ξ =
          (highBandKernelComplexFourier ξ).re := by
      rw [highBandKernel_eq_complex_re]
      rfl
    rw [hcoeff, Complex.mul_re]
    simp only [Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero]
    rw [hreal]
    ring
  have hdiff :
      highBandKernel ξ - highBandKernelTrapezoidValue M ξ =
        -(4 / 3 : ℝ) *
          (highBandKernelDiscreteMean M ξ -
            highBandKernelPeriodicFourierCoeff ξ 0).re := by
    rw [highBandKernelTrapezoidValue]
    have hRe :
        (highBandKernelDiscreteMean M ξ).re =
          (highBandKernelPeriodicFourierCoeff ξ 0).re +
            (highBandKernelDiscreteMean M ξ -
              highBandKernelPeriodicFourierCoeff ξ 0).re := by
      rw [Complex.sub_re]
      ring
    rw [hRe, hcentral]
    ring
  have hkernelError :=
    highBandKernelDiscreteMean_alias_norm_le M hM ξ
  calc
    |highBandKernel ξ - highBandKernelTrapezoidValue M ξ|
      = (4 / 3 : ℝ) *
          |(highBandKernelDiscreteMean M ξ -
            highBandKernelPeriodicFourierCoeff ξ 0).re| := by
              rw [hdiff, abs_mul, abs_neg,
                abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 4 / 3)]
    _ ≤ (4 / 3 : ℝ) *
          ‖highBandKernelDiscreteMean M ξ -
            highBandKernelPeriodicFourierCoeff ξ 0‖ := by
              apply mul_le_mul_of_nonneg_left _ (by norm_num)
              exact Complex.abs_re_le_norm _
    _ ≤ (4 / 3 : ℝ) *
          ((3 / 4 : ℝ) *
            highBandKernelAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ) :=
      mul_le_mul_of_nonneg_left hkernelError (by norm_num)
    _ = highBandKernelAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ := by
      ring



/-- Fully explicit trapezoidal error bound. Once the effective alias
spacing 3M/4 exceeds twice the interior frequency cutoff, and its
square-root decay scale is at least eight, the kernel approximation error
is bounded by an exponentially small factor times the universal reciprocal
square sum. -/
theorem highBandKernelTrapezoidValue_error_le_explicit
    (M : ℕ) (hM : 0 < M) (U ξ : ℝ)
    (hU : 0 ≤ U) (hξ : |ξ| ≤ U)
    (hMU : 2 * U ≤ (3 / 4 : ℝ) * (M : ℝ))
    (hA : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ))) :
    |highBandKernel ξ - highBandKernelTrapezoidValue M ξ| ≤
      2 * highBandAliasFourierConstant *
        Real.exp (-highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)) / 2) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
  exact (highBandKernelTrapezoidValue_error M hM U ξ
    hU hξ hMU hA).trans
      (highBandKernelAliasPairSeries_le
        ((3 / 4 : ℝ) * (M : ℝ)) U ξ
        (by positivity) hU hMU hξ hA)



/-- A fixed constant controlling the square-root alias tail after summing
the universal reciprocal-square majorant. -/
noncomputable def highBandKernelTrapezoidPrecisionConstant : ℝ :=
  1 + 2 * highBandAliasFourierConstant *
    (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))

/-- The precision constant is positive. -/
theorem highBandKernelTrapezoidPrecisionConstant_pos :
    0 < highBandKernelTrapezoidPrecisionConstant := by
  unfold highBandKernelTrapezoidPrecisionConstant
  have hS : 0 ≤
      (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
    apply tsum_nonneg
    intro n
    positivity
  have hC := highBandAliasFourierConstant_pos
  have h2 : 0 ≤ 2 * highBandAliasFourierConstant *
      (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) :=
    mul_nonneg (mul_nonneg (by norm_num) hC.le) hS
  linarith

/-- A polylogarithmic number of equally spaced samples suffices for
1/N absolute kernel accuracy. More precisely, if
M >= 64*(log N)^2 and N is above a fixed absolute threshold, the
trapezoidal rule has error at most 1/N for every |xi| <= 9*(log N)^2.
The node count is O((log N)^2). -/
theorem highBandKernelTrapezoidValue_error_le_inv_of_node_budget
    (N : ℝ) (M : ℕ) (ξ : ℝ)
    (hN : highBandKernelTrapezoidPrecisionConstant ≤ N)
    (hNexp : Real.exp 2 ≤ N)
    (hM : 64 * (Real.log N) ^ 2 ≤ (M : ℝ))
    (hξ : |ξ| ≤ 9 * (Real.log N) ^ 2) :
    |highBandKernel ξ - highBandKernelTrapezoidValue M ξ| ≤ 1 / N := by
  have hNpos : 0 < N := lt_of_lt_of_le (by positivity) hNexp
  have hL : 2 ≤ Real.log N := by
    have h := Real.log_le_log (by positivity : 0 < Real.exp 2) hNexp
    simpa using h
  have hL0 : 0 ≤ Real.log N := by linarith
  have hMpos : 0 < M := by
    have hlarge : 0 < 64 * (Real.log N) ^ 2 := by positivity
    exact_mod_cast (lt_of_lt_of_le hlarge hM)
  have hU : 0 ≤ 9 * (Real.log N) ^ 2 := by positivity
  let Meff : ℝ := (3 / 4 : ℝ) * (M : ℝ)
  have hMeff : 24 * (Real.log N) ^ 2 ≤ Meff / 2 := by
    dsimp [Meff]
    nlinarith [hM]
  have hsqrt24 : Real.sqrt 24 = 2 * Real.sqrt 6 := by
    rw [show (24 : ℝ) = 4 * 6 by norm_num,
      Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4)]
    norm_num
  have hrootEq :
      Real.sqrt (24 * (Real.log N) ^ 2) =
        2 * Real.sqrt 6 * Real.log N := by
    rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 24),
      Real.sqrt_sq_eq_abs, abs_of_nonneg hL0, hsqrt24]
  have hroot :
      2 * Real.sqrt 6 * Real.log N ≤ Real.sqrt (Meff / 2) := by
    have h := Real.sqrt_le_sqrt hMeff
    rw [hrootEq] at h
    exact h
  have hsqrt6 : 0 < Real.sqrt 6 :=
    Real.sqrt_pos.2 (by norm_num)
  have hscale : 4 * Real.log N ≤ highBandAliasScale Meff := by
    calc
      4 * Real.log N =
          (2 / Real.sqrt 6) *
            (2 * Real.sqrt 6 * Real.log N) := by
              field_simp
              ring
      _ ≤ (2 / Real.sqrt 6) * Real.sqrt (Meff / 2) :=
        mul_le_mul_of_nonneg_left hroot (by positivity)
      _ = highBandAliasScale Meff := by
        simp [highBandAliasScale, highBandAliasDecayConstant]
  have hA : 8 ≤ highBandAliasScale Meff := by
    calc
      8 ≤ 4 * 2 := by norm_num
      _ ≤ 4 * Real.log N :=
        mul_le_mul_of_nonneg_left hL (by norm_num)
      _ ≤ highBandAliasScale Meff := hscale
  have hMU : 2 * (9 * (Real.log N) ^ 2) ≤ Meff := by
    dsimp [Meff]
    nlinarith [hM]
  have htrapezoid :=
    highBandKernelTrapezoidValue_error_le_explicit
      M hMpos (9 * (Real.log N) ^ 2) ξ hU hξ hMU hA
  have hExp :
      Real.exp (-highBandAliasScale Meff / 2) ≤ N ^ (-(2 : ℝ)) := by
    have hscaleHalf : 2 * Real.log N ≤ highBandAliasScale Meff / 2 := by
      nlinarith [hscale]
    calc
      Real.exp (-highBandAliasScale Meff / 2)
          ≤ Real.exp (-2 * Real.log N) :=
            Real.exp_le_exp.mpr (by nlinarith [hscaleHalf])
      _ = N ^ (-(2 : ℝ)) := by
        rw [Real.rpow_def_of_pos hNpos]
        congr 1
        ring
  have hS : 0 ≤
      (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
    apply tsum_nonneg
    intro n
    positivity
  have hC : 0 ≤ 2 * highBandAliasFourierConstant *
      (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) :=
    mul_nonneg (mul_nonneg (by norm_num)
      highBandAliasFourierConstant_pos.le) hS
  have hK :
      2 * highBandAliasFourierConstant *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))
        ≤ highBandKernelTrapezoidPrecisionConstant := by
    unfold highBandKernelTrapezoidPrecisionConstant
    linarith
  have hNinv :
      highBandKernelTrapezoidPrecisionConstant * N ^ (-(2 : ℝ)) ≤
        1 / N := by
    calc
      highBandKernelTrapezoidPrecisionConstant * N ^ (-(2 : ℝ))
          ≤ N * N ^ (-(2 : ℝ)) :=
            mul_le_mul_of_nonneg_right hN
              (Real.rpow_nonneg hNpos.le _)
      _ = 1 / N := by
        rw [Real.rpow_neg hNpos.le, Real.rpow_two]
        field_simp
        try ring
  calc
    |highBandKernel ξ - highBandKernelTrapezoidValue M ξ|
      ≤ 2 * highBandAliasFourierConstant *
          Real.exp (-highBandAliasScale Meff / 2) *
            (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
          simpa [Meff] using htrapezoid
    _ ≤ (2 * highBandAliasFourierConstant *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) *
            N ^ (-(2 : ℝ)) := by
          calc
            _ = (2 * highBandAliasFourierConstant *
                  (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) *
                  Real.exp (-highBandAliasScale Meff / 2) := by ring
            _ ≤ (2 * highBandAliasFourierConstant *
                  (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) *
                  N ^ (-(2 : ℝ)) :=
              mul_le_mul_of_nonneg_left hExp hC
    _ ≤ highBandKernelTrapezoidPrecisionConstant * N ^ (-(2 : ℝ)) :=
      mul_le_mul_of_nonneg_right hK (Real.rpow_nonneg hNpos.le _)
    _ ≤ 1 / N := hNinv



/-- Absolute threshold beyond which the O(log^2 N)-node rule has enough
samples and enough exponential alias separation for a 1/N error target. -/
noncomputable def highBandKernelTrapezoidN0 : ℝ :=
  max (Real.exp 2) highBandKernelTrapezoidPrecisionConstant

/-- Canonical node count: the least integer not smaller than
64*(log N)^2. -/
noncomputable def highBandKernelTrapezoidNodeCount (N : ℝ) : ℕ :=
  Nat.ceil (64 * (Real.log N) ^ 2)

/-- The canonical node count is at least the required logarithmic budget. -/
theorem highBandKernelTrapezoidNodeCount_lower
    (N : ℝ) :
    64 * (Real.log N) ^ 2 ≤
      (highBandKernelTrapezoidNodeCount N : ℝ) :=
  Nat.le_ceil _

/-- The canonical node count is less than one above its logarithmic budget. -/
theorem highBandKernelTrapezoidNodeCount_upper
    (N : ℝ) :
    (highBandKernelTrapezoidNodeCount N : ℝ) <
      64 * (Real.log N) ^ 2 + 1 :=
  Nat.ceil_lt_add_one (by positivity)

/-- Fully instantiated O(log^2 N)-node quadrature theorem. The canonical
ceiling node count gives kernel error at most 1/N for every frequency in the
high-band interior range [-9(log N)^2, 9(log N)^2], once N exceeds the fixed
absolute threshold. -/
theorem highBandKernelTrapezoidValue_error_le_inv
    (N ξ : ℝ)
    (hN : highBandKernelTrapezoidN0 ≤ N)
    (hξ : |ξ| ≤ 9 * (Real.log N) ^ 2) :
    |highBandKernel ξ -
        highBandKernelTrapezoidValue
          (highBandKernelTrapezoidNodeCount N) ξ| ≤ 1 / N := by
  have hNexp : Real.exp 2 ≤ N :=
    le_trans (le_max_left _ _) hN
  have hNprecision : highBandKernelTrapezoidPrecisionConstant ≤ N :=
    le_trans (le_max_right _ _) hN
  exact highBandKernelTrapezoidValue_error_le_inv_of_node_budget
    N (highBandKernelTrapezoidNodeCount N) ξ
    hNprecision hNexp
    (highBandKernelTrapezoidNodeCount_lower N) hξ

end ThreeTen
end DirichletDivisor
