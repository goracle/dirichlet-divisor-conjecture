module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralPrimitive
public import DirichletDivisor.FrequencyLocalized.FixedPointBumpMassFourier

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

open GFx

/-- The finite DFT coefficient of the normalized eta values on the same
translated period-two dyadic grid used by the fixed-point bump-mass table.
The character is evaluated at the translated sample point, so no residual
translation phase appears in the alias formula. -/
noncomputable def highBandEtaSpectralGridCoefficient (M : ℕ) (m : ℤ) : ℂ :=
  (M : ℂ)⁻¹ *
    ∑ j ∈ Finset.range M,
      bumpMassEtaGridSample M j *
        AddCircle.fourier (-m)
          (bumpMassEtaGridPoint M j -
            ((1 : ℝ) : AddCircle highBandEtaPeriod))

/-- The finite average of a Fourier character on the translated grid.
For even M, the translation by -1 contributes no phase on an M-divisible
frequency, so this remains the exact divisibility filter. -/
noncomputable def highBandEtaSpectralShiftedCharacterAverage
    (M : ℕ) (d : ℤ) : ℂ :=
  (M : ℂ)⁻¹ *
    ∑ j ∈ Finset.range M,
      AddCircle.fourier d
        (bumpMassEtaGridPoint M j -
          ((1 : ℝ) : AddCircle highBandEtaPeriod))

theorem highBandEtaSpectralShiftedCharacterAverage_eq
    (M : ℕ) (hM : 0 < M) (hMeven : Even M) (d : ℤ) :
    highBandEtaSpectralShiftedCharacterAverage M d =
      if (M : ℤ) ∣ d then 1 else 0 := by
  have hsum :
      (∑ j ∈ Finset.range M,
        AddCircle.fourier d
          (bumpMassEtaGridPoint M j -
            ((1 : ℝ) : AddCircle highBandEtaPeriod))) =
      (∑ j ∈ Finset.range M,
        AddCircle.fourier d (bumpMassEtaGridPoint M j)) *
          AddCircle.fourier d ((-1 : ℝ) : AddCircle highBandEtaPeriod) := by
    calc
      _ = ∑ j ∈ Finset.range M,
          AddCircle.fourier d (bumpMassEtaGridPoint M j) *
            AddCircle.fourier d ((-1 : ℝ) : AddCircle highBandEtaPeriod) := by
              apply Finset.sum_congr rfl
              intro j hj
              rw [sub_eq_add_neg, bumpMassEtaFourier_add_argument]
      _ = _ := by rw [Finset.sum_mul]
  calc
    highBandEtaSpectralShiftedCharacterAverage M d =
        bumpMassEtaCharacterAverage M d *
          AddCircle.fourier d ((-1 : ℝ) : AddCircle highBandEtaPeriod) := by
            unfold highBandEtaSpectralShiftedCharacterAverage
              bumpMassEtaCharacterAverage
            rw [hsum]
            ring
    _ = if (M : ℤ) ∣ d then 1 else 0 := by
          rw [bumpMassEtaCharacterAverage_eq M hM d]
          by_cases hd : (M : ℤ) ∣ d
          · obtain ⟨k, hk⟩ := hd
            have hphase :
                AddCircle.fourier d
                  ((-1 : ℝ) : AddCircle highBandEtaPeriod) = 1 := by
              rw [hk]
              exact bumpMassEtaShiftPhase_eq_one M hMeven k
            simp [hd, hphase]
          · simp [hd]

/-- Reindex a filtered integer sum on one affine residue class modulo M. -/
theorem highBandEtaSpectralFilteredTsum_affine
    (M : ℕ) (hM : 0 < M) (m : ℤ) (f : ℤ → ℂ) :
    (∑' n : ℤ, if (M : ℤ) ∣ n - m then f n else 0) =
      ∑' k : ℤ, f (m + (M : ℤ) * k) := by
  classical
  have hMne : (M : ℤ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  let affine : ℤ → ℤ := fun k => m + (M : ℤ) * k
  have hinj : Function.Injective affine := by
    intro a b hab
    apply mul_left_cancel₀ hMne
    exact add_left_cancel hab
  have hsupp :
      Function.support (fun n : ℤ =>
        if (M : ℤ) ∣ n - m then f n else 0) ⊆
        Set.range affine := by
    intro n hn
    by_cases hd : (M : ℤ) ∣ n - m
    · obtain ⟨k, hk⟩ := hd
      refine ⟨k, ?_⟩
      dsimp [affine]
      linarith [hk]
    · exact (hn (if_neg hd)).elim
  exact (hinj.tsum_eq hsupp).symm.trans
    (tsum_congr fun k => by
      have hd : (M : ℤ) ∣ m + (M : ℤ) * k - m := by
        refine ⟨k, ?_⟩
        ring
      simp [affine, hd])

/-- Exact DFT/alias identity for every integer frequency. The DFT of the
normalized eta samples at mode m is the sum of all continuous Fourier
coefficients in the residue class m modulo M. -/
theorem highBandEtaSpectralGridCoefficient_eq_alias_tsum
    (M : ℕ) (hM : 0 < M) (hMeven : Even M) (m : ℤ) :
    highBandEtaSpectralGridCoefficient M m =
      ∑' k : ℤ,
        highBandEtaPeriodicFourierCoeff (m + (M : ℤ) * k) := by
  have hsample :
      ∀ j ∈ Finset.range M,
        HasSum
          (fun n : ℤ =>
            highBandEtaPeriodicFourierCoeff n *
              AddCircle.fourier (n - m)
                (bumpMassEtaGridPoint M j -
                  ((1 : ℝ) : AddCircle highBandEtaPeriod)))
          (bumpMassEtaGridSample M j *
            AddCircle.fourier (-m)
              (bumpMassEtaGridPoint M j -
                ((1 : ℝ) : AddCircle highBandEtaPeriod))) := by
    intro j hj
    let y : AddCircle highBandEtaPeriod :=
      bumpMassEtaGridPoint M j -
        ((1 : ℝ) : AddCircle highBandEtaPeriod)
    have hseries :=
      highBandEtaPeriodicFunction_fourier_hasSum y
        highBandEtaPeriodicFourierCoeff_summable
    have hweighted :=
      hseries.const_smul (AddCircle.fourier (-m) y)
    have hterms : ∀ n : ℤ,
        AddCircle.fourier (-m) y •
            (highBandEtaPeriodicFourierCoeff n • AddCircle.fourier n y) =
          highBandEtaPeriodicFourierCoeff n *
            AddCircle.fourier (n - m) y := by
      intro n
      simp only [smul_eq_mul]
      calc
        AddCircle.fourier (-m) y *
            (highBandEtaPeriodicFourierCoeff n * AddCircle.fourier n y) =
          highBandEtaPeriodicFourierCoeff n *
            (AddCircle.fourier n y * AddCircle.fourier (-m) y) := by ring
        _ = highBandEtaPeriodicFourierCoeff n *
            AddCircle.fourier (n - m) y := by
              rw [sub_eq_add_neg, ← AddCircle.fourier_add]
    have hresult :
        AddCircle.fourier (-m) y •
            highBandEtaPeriodicFunction y =
          bumpMassEtaGridSample M j * AddCircle.fourier (-m) y := by
      change AddCircle.fourier (-m) y *
          highBandEtaPeriodicFunction y =
        highBandEtaPeriodicFunction y * AddCircle.fourier (-m) y
      simp [bumpMassEtaGridSample, y]
      ring
    simpa only [hterms, hresult] using hweighted
  have hsum :
      HasSum
        (fun n : ℤ =>
          ∑ j ∈ Finset.range M,
            highBandEtaPeriodicFourierCoeff n *
              AddCircle.fourier (n - m)
                (bumpMassEtaGridPoint M j -
                  ((1 : ℝ) : AddCircle highBandEtaPeriod)))
        (∑ j ∈ Finset.range M,
          bumpMassEtaGridSample M j *
            AddCircle.fourier (-m)
              (bumpMassEtaGridPoint M j -
                ((1 : ℝ) : AddCircle highBandEtaPeriod))) :=
    hasSum_sum hsample
  calc
    highBandEtaSpectralGridCoefficient M m =
        (M : ℂ)⁻¹ *
          ∑' n : ℤ,
            ∑ j ∈ Finset.range M,
              highBandEtaPeriodicFourierCoeff n *
                AddCircle.fourier (n - m)
                  (bumpMassEtaGridPoint M j -
                    ((1 : ℝ) : AddCircle highBandEtaPeriod)) := by
              unfold highBandEtaSpectralGridCoefficient
              rw [← hsum.tsum_eq]
    _ = ∑' n : ℤ,
          (M : ℂ)⁻¹ *
            (∑ j ∈ Finset.range M,
              highBandEtaPeriodicFourierCoeff n *
                AddCircle.fourier (n - m)
                  (bumpMassEtaGridPoint M j -
                    ((1 : ℝ) : AddCircle highBandEtaPeriod))) := by
              rw [← tsum_mul_left]
    _ = ∑' n : ℤ,
          highBandEtaPeriodicFourierCoeff n *
            highBandEtaSpectralShiftedCharacterAverage M (n - m) := by
              apply tsum_congr
              intro n
              unfold highBandEtaSpectralShiftedCharacterAverage
              calc
                (M : ℂ)⁻¹ *
                    (∑ j ∈ Finset.range M,
                      highBandEtaPeriodicFourierCoeff n *
                        AddCircle.fourier (n - m)
                          (bumpMassEtaGridPoint M j -
                            ((1 : ℝ) : AddCircle highBandEtaPeriod))) =
                  highBandEtaPeriodicFourierCoeff n *
                    ((M : ℂ)⁻¹ *
                      ∑ j ∈ Finset.range M,
                        AddCircle.fourier (n - m)
                          (bumpMassEtaGridPoint M j -
                            ((1 : ℝ) : AddCircle highBandEtaPeriod))) := by
                      calc
                        _ = ∑ j ∈ Finset.range M,
                            (M : ℂ)⁻¹ *
                              (highBandEtaPeriodicFourierCoeff n *
                                AddCircle.fourier (n - m)
                                  (bumpMassEtaGridPoint M j -
                                    ((1 : ℝ) : AddCircle highBandEtaPeriod))) := by
                              rw [Finset.mul_sum]
                        _ = ∑ j ∈ Finset.range M,
                            highBandEtaPeriodicFourierCoeff n *
                              ((M : ℂ)⁻¹ *
                                AddCircle.fourier (n - m)
                                  (bumpMassEtaGridPoint M j -
                                    ((1 : ℝ) : AddCircle highBandEtaPeriod))) := by
                              apply Finset.sum_congr rfl
                              intro j hj
                              ring
                        _ = highBandEtaPeriodicFourierCoeff n *
                            ∑ j ∈ Finset.range M,
                              (M : ℂ)⁻¹ *
                                AddCircle.fourier (n - m)
                                  (bumpMassEtaGridPoint M j -
                                    ((1 : ℝ) : AddCircle highBandEtaPeriod)) := by
                              rw [← Finset.mul_sum]
                        _ = _ := by
                              congr 1
                              rw [← Finset.mul_sum]
    _ = ∑' n : ℤ,
          if (M : ℤ) ∣ n - m then
            highBandEtaPeriodicFourierCoeff n else 0 := by
              apply tsum_congr
              intro n
              rw [highBandEtaSpectralShiftedCharacterAverage_eq
                M hM hMeven (n - m)]
              split_ifs <;> simp
    _ = ∑' k : ℤ,
          highBandEtaPeriodicFourierCoeff (m + (M : ℤ) * k) := by
              exact highBandEtaSpectralFilteredTsum_affine
                M hM m highBandEtaPeriodicFourierCoeff


/-- On the power-of-two grid used by the fixed-point eta evaluator, the DFT
is literally the finite Fourier transform of the dyadic eta samples from
`bumpMassGridPoint`. This is the exact-sample input for the subsequent
fixed-point DFT arithmetic. -/
theorem highBandEtaSpectralGridCoefficient_eq_dyadic_eta_sum
    (r pArg : ℕ) (hrArg : r ≤ pArg) (m : ℤ) :
    highBandEtaSpectralGridCoefficient (2 ^ (r + 1)) m =
      ((2 ^ (r + 1) : ℕ) : ℂ)⁻¹ *
        ∑ j ∈ Finset.range (2 ^ (r + 1)),
          (eta (bumpMassGridPoint r pArg j) : ℂ) *
            AddCircle.fourier (-m)
              (bumpMassGridPoint r pArg j :
                AddCircle highBandEtaPeriod) := by
  unfold highBandEtaSpectralGridCoefficient
  congr 1
  apply Finset.sum_congr rfl
  intro j hj
  rw [bumpMassEtaGridSample_eq_eta r pArg j hrArg
      (Finset.mem_range.mp hj),
    bumpMassEtaGridPoint_sub_one_eq_gridPoint r pArg j hrArg]

end ThreeTen
end DirichletDivisor
