module

public import DirichletDivisor.FrequencyLocalized.FixedPointBumpMass
public import DirichletDivisor.FrequencyLocalized.HighBandEtaFourierCoefficients
public import DirichletDivisor.FrequencyLocalized.HighBandKernelTrapezoid

@[expose] public section

open MeasureTheory
open scoped Real

/-!
# Fourier alias formula for the dyadic bump-mass grid

The fixed-point normalization grid is a uniform grid on the period-two circle.
After translating the periodized eta function by one, its samples are exactly
the eta values at the left endpoints used by `bumpMassGridPoint`.  This file
proves the exact finite-grid Fourier filter and its alias-series formula.
The remaining numerical step is to bound the noncentral aliases explicitly.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace GFx

/-! ## Identification with the fixed-point dyadic grid -/

/-- The exact dyadic coordinate represented by `bumpMassGridPoint`. -/
theorem bumpMassGridPoint_eq_uniform
    (r pArg j : ℕ) (hrArg : r ≤ pArg) :
    bumpMassGridPoint r pArg j =
      -1 + (j : ℝ) / (2 : ℝ) ^ r := by
  unfold bumpMassGridPoint bumpMassGridNumerator
  have hpow :
      (2 : ℝ) ^ r * (2 : ℝ) ^ (pArg - r) =
        (2 : ℝ) ^ pArg := by
    rw [← pow_add, Nat.add_sub_of_le hrArg]
  push_cast
  rw [← hpow]
  field_simp
  ring

/-- The shifted circle grid point is exactly the dyadic sample point used by
the fixed-point bump-mass sum. -/
theorem bumpMassEtaGridPoint_sub_one_eq_gridPoint
    (r pArg j : ℕ) (hrArg : r ≤ pArg) :
    bumpMassEtaGridPoint (2 ^ (r + 1)) j -
        (1 : AddCircle highBandEtaPeriod) =
      (bumpMassGridPoint r pArg j : AddCircle highBandEtaPeriod) := by
  rw [bumpMassEtaGridPoint, ← AddCircle.coe_sub]
  have hpow : (2 : ℝ) ^ (r + 1) = 2 * (2 : ℝ) ^ r := by
    rw [pow_succ]
    ring
  have hreal :
      (j : ℝ) * highBandEtaPeriod / (2 ^ (r + 1) : ℝ) - 1 =
        bumpMassGridPoint r pArg j := by
    rw [highBandEtaPeriod, hpow,
      bumpMassGridPoint_eq_uniform r pArg j hrArg]
    field_simp
    ring
  rw [hreal]

/-- The translated eta grid samples agree pointwise with eta at the exact
rational points used by the fixed-point bump-mass sum. The left endpoint is
handled using the identified endpoints of the period-two circle. -/
theorem bumpMassEtaGridSample_eq_eta
    (r pArg j : ℕ) (hrArg : r ≤ pArg)
    (hj : j < 2 ^ (r + 1)) :
    bumpMassEtaGridSample (2 ^ (r + 1)) j =
      (eta (bumpMassGridPoint r pArg j) : ℂ) := by
  rw [bumpMassEtaGridSample,
    bumpMassEtaGridPoint_sub_one_eq_gridPoint r pArg j hrArg]
  change AddCircle.liftIoc highBandEtaPeriod (-1 : ℝ)
      highBandEtaPeriodicIntegrand
      (bumpMassGridPoint r pArg j : AddCircle highBandEtaPeriod) =
    (eta (bumpMassGridPoint r pArg j) : ℂ)
  by_cases hj0 : j = 0
  · subst j
    have hpoint :
        bumpMassGridPoint r pArg 0 = -1 := by
      rw [bumpMassGridPoint_eq_uniform r pArg 0 hrArg]
      norm_num
    rw [hpoint]
    have hperiod :
        ((1 : ℝ) : AddCircle highBandEtaPeriod) =
          ((-1 : ℝ) : AddCircle highBandEtaPeriod) := by
      simpa [highBandEtaPeriod] using
        (AddCircle.coe_add_period (p := highBandEtaPeriod) (-1 : ℝ))
    rw [← hperiod]
    have hmem :
        (1 : ℝ) ∈ Set.Ioc (-1 : ℝ)
          ((-1 : ℝ) + highBandEtaPeriod) := by
      simp [highBandEtaPeriod]
    rw [AddCircle.liftIoc_coe_apply hmem]
    simp [highBandEtaPeriodicIntegrand, eta_eq_zero]
  · have hjpos : 0 < (j : ℝ) := by
      exact_mod_cast (Nat.pos_of_ne_zero hj0)
    have hjR : (j : ℝ) < (2 : ℝ) ^ (r + 1) := by
      exact_mod_cast hj
    have hpow : (2 : ℝ) ^ (r + 1) = 2 * (2 : ℝ) ^ r := by
      rw [pow_succ]
      ring
    have hden : 0 < (2 : ℝ) ^ r := by positivity
    have hfrac : (j : ℝ) / (2 : ℝ) ^ r < 2 := by
      apply (div_lt_iff₀ hden).2
      rw [hpow] at hjR
      exact hjR
    have hmem :
        bumpMassGridPoint r pArg j ∈
          Set.Ioc (-1 : ℝ) ((-1 : ℝ) + highBandEtaPeriod) := by
      rw [bumpMassGridPoint_eq_uniform r pArg j hrArg]
      simp only [highBandEtaPeriod]
      constructor <;> norm_num at *
      · linarith
      · linarith
    rw [AddCircle.liftIoc_coe_apply hmem]
    rfl

/-- The finite mean used by the Fourier alias formula is precisely the mean
of eta on the fixed-point bump-mass grid. -/
theorem bumpMassEtaGridMean_eq_dyadic_eta_mean
    (r pArg : ℕ) (hrArg : r ≤ pArg) :
    bumpMassEtaGridMean (2 ^ (r + 1)) =
      ((2 ^ (r + 1) : ℕ) : ℂ)⁻¹ *
        ∑ j ∈ Finset.range (2 ^ (r + 1)),
          (eta (bumpMassGridPoint r pArg j) : ℂ) := by
  unfold bumpMassEtaGridMean
  congr 1
  apply Finset.sum_congr rfl
  intro j hj
  exact bumpMassEtaGridSample_eq_eta r pArg j hrArg
    (Finset.mem_range.mp hj)

/-- The j-th point of the uniform M-point grid on the period-two circle. -/
noncomputable def bumpMassEtaGridPoint (M j : ℕ) :
    AddCircle highBandEtaPeriod :=
  (((j : ℝ) * highBandEtaPeriod / (M : ℝ)) :
    AddCircle highBandEtaPeriod)

/-- The translated eta value sampled at the j-th normalization-grid point.
The translation by one converts the circle grid into the interval grid
`-1 + 2j/M`. -/
noncomputable def bumpMassEtaGridSample (M j : ℕ) : ℂ :=
  highBandEtaPeriodicFunction
    (bumpMassEtaGridPoint M j - (1 : AddCircle highBandEtaPeriod))

/-- The normalized finite mean of the translated eta samples. -/
noncomputable def bumpMassEtaGridMean (M : ℕ) : ℂ :=
  (M : ℂ)⁻¹ *
    ∑ j ∈ Finset.range M, bumpMassEtaGridSample M j

/-- A Fourier coefficient after translating the periodized eta function
by one unit. -/
noncomputable def bumpMassEtaShiftedFourierCoeff (n : ℤ) : ℂ :=
  highBandEtaPeriodicFourierCoeff n *
    AddCircle.fourier n (-1 : AddCircle highBandEtaPeriod)

/-- The finite average of the n-th Fourier character on the period-two
M-point grid. -/
noncomputable def bumpMassEtaCharacterAverage (M : ℕ) (n : ℤ) : ℂ :=
  (M : ℂ)⁻¹ *
    ∑ j ∈ Finset.range M,
      AddCircle.fourier n (bumpMassEtaGridPoint M j)

/-- Fourier characters are multiplicative in their circle argument. -/
theorem bumpMassEtaFourier_add_argument
    (n : ℤ) (x y : AddCircle highBandEtaPeriod) :
    AddCircle.fourier n (x + y) =
      AddCircle.fourier n x * AddCircle.fourier n y := by
  rw [AddCircle.fourier_apply, zsmul_add, AddCircle.toCircle_add,
    AddCircle.fourier_apply, AddCircle.fourier_apply]

/-- The character at the j-th circle-grid point is the j-th power of the
same root of unity used by the high-band trapezoidal rule. -/
theorem bumpMassEtaGridPoint_character
    (M : ℕ) (hM : 0 < M) (n : ℤ) (j : ℕ) :
    AddCircle.fourier n (bumpMassEtaGridPoint M j) =
      highBandKernelGridRoot M n ^ j := by
  rw [bumpMassEtaGridPoint, AddCircle.fourier_coe_apply]
  have hMne : (M : ℂ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  have hDne : (highBandEtaPeriod : ℂ) ≠ 0 := by
    norm_num [highBandEtaPeriod]
  have hphase :
      2 * Real.pi * Complex.I * (n : ℂ) *
          (((j : ℝ) * highBandEtaPeriod / (M : ℝ) : ℝ) : ℂ) /
          (highBandEtaPeriod : ℂ) =
        (j : ℂ) *
          (2 * Real.pi * Complex.I * (n : ℂ) / (M : ℂ)) := by
    push_cast
    field_simp [hMne, hDne]
    ring
  rw [hphase, Complex.exp_natCast_mul]
  rfl

/-- The average of a Fourier character on the M-point grid is the exact
divisibility filter. -/
theorem bumpMassEtaCharacterAverage_eq
    (M : ℕ) (hM : 0 < M) (n : ℤ) :
    bumpMassEtaCharacterAverage M n =
      if (M : ℤ) ∣ n then 1 else 0 := by
  let z : ℂ := highBandKernelGridRoot M n
  have hchar : ∀ j ∈ Finset.range M,
      AddCircle.fourier n (bumpMassEtaGridPoint M j) = z ^ j := by
    intro j hj
    exact bumpMassEtaGridPoint_character M hM n j
  have hzM : z ^ M = 1 := by
    dsimp [z]
    exact highBandKernelGridRoot_pow M hM n
  rw [bumpMassEtaCharacterAverage]
  have hMne : (M : ℂ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  by_cases hd : (M : ℤ) ∣ n
  · obtain ⟨k, hk⟩ := id hd
    have hz : z = 1 := by
      show Complex.exp
        (2 * Real.pi * Complex.I * (n : ℂ) / (M : ℂ)) = 1
      rw [hk]
      push_cast
      have hphase :
          2 * Real.pi * Complex.I * ((M : ℂ) * (k : ℂ)) /
              (M : ℂ) =
            (k : ℂ) * (2 * Real.pi * Complex.I) := by
        field_simp [hMne]
      rw [hphase]
      exact (Complex.exp_eq_one_iff).2 ⟨k, by ring⟩
    have hsum :
        (∑ j ∈ Finset.range M,
          AddCircle.fourier n (bumpMassEtaGridPoint M j)) = (M : ℂ) := by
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
      exact (mul_eq_zero.mp hzero).resolve_right
        (sub_ne_zero.mpr hz1)
    have hsum :
        (∑ j ∈ Finset.range M,
          AddCircle.fourier n (bumpMassEtaGridPoint M j)) = 0 := by
      calc
        _ = ∑ j ∈ Finset.range M, z ^ j := by
          apply Finset.sum_congr rfl
          intro j hj
          exact hchar j hj
        _ = 0 := hsumRangeZero
    rw [hsum, if_neg hd, mul_zero]

/-- Fourier expansion of the translated eta function at every point. -/
theorem bumpMassEtaShiftedFourier_hasSum
    (x : AddCircle highBandEtaPeriod) :
    HasSum
      (fun n : ℤ =>
        bumpMassEtaShiftedFourierCoeff n • AddCircle.fourier n x)
      (highBandEtaPeriodicFunction
        (x - (1 : AddCircle highBandEtaPeriod))) := by
  have h :=
    highBandEtaPeriodicFunction_fourier_hasSum
      (x - (1 : AddCircle highBandEtaPeriod))
      highBandEtaPeriodicFourierCoeff_summable
  have hterms : ∀ n : ℤ,
      highBandEtaPeriodicFourierCoeff n *
          AddCircle.fourier n
            (x - (1 : AddCircle highBandEtaPeriod)) =
        bumpMassEtaShiftedFourierCoeff n *
          AddCircle.fourier n x := by
    intro n
    rw [sub_eq_add_neg, bumpMassEtaFourier_add_argument]
    simp [bumpMassEtaShiftedFourierCoeff]
    ring
  simpa only [smul_eq_mul, hterms] using h

/-- Finite-grid mean as the Fourier-coefficient series weighted by the
finite character averages. -/
theorem bumpMassEtaGridMean_eq_tsum
    (M : ℕ) :
    bumpMassEtaGridMean M =
      ∑' n : ℤ,
        bumpMassEtaShiftedFourierCoeff n *
          bumpMassEtaCharacterAverage M n := by
  let hcoeff := highBandEtaPeriodicFourierCoeff_summable
  have hsample :
      ∀ j ∈ Finset.range M,
        HasSum
          (fun n : ℤ =>
            bumpMassEtaShiftedFourierCoeff n *
              AddCircle.fourier n (bumpMassEtaGridPoint M j))
          (bumpMassEtaGridSample M j) := by
    intro j hj
    simpa only [bumpMassEtaGridSample, smul_eq_mul] using
      bumpMassEtaShiftedFourier_hasSum (bumpMassEtaGridPoint M j)
  have hsum :
      HasSum
        (fun n : ℤ =>
          ∑ j ∈ Finset.range M,
            bumpMassEtaShiftedFourierCoeff n *
              AddCircle.fourier n (bumpMassEtaGridPoint M j))
        (∑ j ∈ Finset.range M, bumpMassEtaGridSample M j) :=
    hasSum_sum hsample
  have htsum := hsum.tsum_eq
  unfold bumpMassEtaGridMean
  calc
    (M : ℂ)⁻¹ *
        (∑ j ∈ Finset.range M, bumpMassEtaGridSample M j)
      = (M : ℂ)⁻¹ *
          ∑' n : ℤ,
            ∑ j ∈ Finset.range M,
              bumpMassEtaShiftedFourierCoeff n *
                AddCircle.fourier n (bumpMassEtaGridPoint M j) := by
          rw [htsum]
    _ = ∑' n : ℤ,
          (M : ℂ)⁻¹ *
            (∑ j ∈ Finset.range M,
              bumpMassEtaShiftedFourierCoeff n *
                AddCircle.fourier n (bumpMassEtaGridPoint M j)) := by
          rw [← tsum_mul_left]
    _ = ∑' n : ℤ,
          bumpMassEtaShiftedFourierCoeff n *
            ((M : ℂ)⁻¹ *
              ∑ j ∈ Finset.range M,
                AddCircle.fourier n (bumpMassEtaGridPoint M j)) := by
          congr 1
          funext n
          rw [← Finset.mul_sum]
          ring
    _ = ∑' n : ℤ,
          bumpMassEtaShiftedFourierCoeff n *
            bumpMassEtaCharacterAverage M n := rfl

/-- Exact finite-grid alias filter for the translated eta samples. -/
theorem bumpMassEtaGridMean_eq_filtered_tsum
    (M : ℕ) (hM : 0 < M) :
    bumpMassEtaGridMean M =
      ∑' n : ℤ,
        if (M : ℤ) ∣ n then
          bumpMassEtaShiftedFourierCoeff n
        else 0 := by
  rw [bumpMassEtaGridMean_eq_tsum]
  apply tsum_congr
  intro n
  rw [bumpMassEtaCharacterAverage_eq M hM n]
  split_ifs <;> simp

/-- Reindex a Fourier series supported on M-divisible integers by the
integer quotient. -/
theorem bumpMassEtaFilteredTsum_eq_integer_alias_tsum
    (M : ℕ) (hM : 0 < M) (f : ℤ → ℂ) :
    (∑' n : ℤ, if (M : ℤ) ∣ n then f n else 0) =
      ∑' k : ℤ, f ((M : ℤ) * k) := by
  classical
  have hMne : (M : ℤ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  have hmul : Function.Injective (fun k : ℤ => (M : ℤ) * k) :=
    fun a b h => mul_left_cancel₀ hMne h
  have hsupp :
      Function.support (fun n : ℤ =>
        if (M : ℤ) ∣ n then f n else 0) ⊆
          Set.range (fun k : ℤ => (M : ℤ) * k) := by
    intro n hn
    by_cases hd : (M : ℤ) ∣ n
    · obtain ⟨k, hk⟩ := hd
      exact ⟨k, hk.symm⟩
    · exact (hn (if_neg hd)).elim
  exact (hmul.tsum_eq hsupp).symm.trans
    (tsum_congr fun k => by
      show (if (M : ℤ) ∣ (M : ℤ) * k then
          f ((M : ℤ) * k) else 0) = f ((M : ℤ) * k)
      exact if_pos ⟨k, rfl⟩)

/-- Exact integer-alias formula for the period-two eta grid. -/
theorem bumpMassEtaGridMean_eq_integer_alias_tsum
    (M : ℕ) (hM : 0 < M) :
    bumpMassEtaGridMean M =
      ∑' k : ℤ,
        bumpMassEtaShiftedFourierCoeff ((M : ℤ) * k) := by
  rw [bumpMassEtaGridMean_eq_filtered_tsum M hM]
  exact bumpMassEtaFilteredTsum_eq_integer_alias_tsum
    M hM bumpMassEtaShiftedFourierCoeff

/-- The translation phase vanishes on every M-divisible Fourier mode when
M is even. -/
theorem bumpMassEtaShiftPhase_eq_one
    (M : ℕ) (hMeven : Even M) (k : ℤ) :
    AddCircle.fourier ((M : ℤ) * k)
        (-1 : AddCircle highBandEtaPeriod) = 1 := by
  rcases hMeven with ⟨m, hm⟩
  have hM : M = 2 * m := by omega
  rw [AddCircle.fourier_coe_apply]
  have hphase :
      2 * Real.pi * Complex.I * (((M : ℤ) * k : ℤ) : ℂ) *
          (-1 : ℂ) / (highBandEtaPeriod : ℂ) =
        ((-(m : ℤ) * k : ℤ) : ℂ) *
          (2 * Real.pi * Complex.I) := by
    rw [hM]
    norm_num [highBandEtaPeriod]
    push_cast
    ring
  rw [hphase]
  exact (Complex.exp_eq_one_iff).2
    ⟨-(m : ℤ) * k, by ring⟩

/-- For an even grid, the translated eta grid mean is the ordinary Fourier
alias sum, with no residual translation phase. -/
theorem bumpMassEtaGridMean_eq_eta_alias_tsum
    (M : ℕ) (hM : 0 < M) (hMeven : Even M) :
    bumpMassEtaGridMean M =
      ∑' k : ℤ,
        highBandEtaPeriodicFourierCoeff ((M : ℤ) * k) := by
  rw [bumpMassEtaGridMean_eq_integer_alias_tsum M hM]
  apply tsum_congr
  intro k
  simp [bumpMassEtaShiftedFourierCoeff,
    bumpMassEtaShiftPhase_eq_one M hMeven k]

end GFx
end ThreeTen
end DirichletDivisor
