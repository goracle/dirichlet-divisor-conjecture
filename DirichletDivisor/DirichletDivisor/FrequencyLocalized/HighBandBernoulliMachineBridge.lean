import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralMachineCertificate
import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostCertified
import DirichletDivisor.FrequencyLocalized.HighBandSplineFourierBridge


set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open HighBandFactorizationMachineBridge
open HighBandBinaryQuotientTM2TimedCorrectness
open HighBandBinaryQuotientTM2AccumulatorCorrectness
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2InitialInput

/-- One column and one active band, restricted to the common finite prefix
and carrying the actual phase N/a. -/
noncomputable def highBandColumnPrefix (N a M : ℕ) (H : ℝ) (j : ℕ) : ℝ :=
  (a : ℝ) *
    (∑ h ∈ Finset.Icc 1 M,
      highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))

/-- The middle-transition prefix over the small columns. -/
noncomputable def highBandSmallColumnMiddlePrefix
    (N A M : ℕ) (H : ℝ) : ℝ :=
  ∑ a ∈ Finset.Icc 1 A,
    (a : ℝ) *
      (∑ h ∈ Finset.Icc 1 M,
        highBandMiddleWeight H (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))

/-- The finite-prefix high-band contribution over the small columns. -/
noncomputable def highBandSmallColumnBandPrefix
    (N A M : ℕ) (H : ℝ) : ℝ :=
  ∑ j ∈ Finset.range (highBandFiniteBandCount N),
    ∑ a ∈ Finset.Icc 1 A, highBandColumnPrefix N a M H j

/-- The full-support high-band contribution over the small columns. -/
noncomputable def highBandSmallColumnFullBands
    (N A : ℕ) (H : ℝ) : ℝ :=
  ∑ a ∈ Finset.Icc 1 A,
    ∑ j ∈ Finset.range (highBandFiniteBandCount N),
      highBandColumnBandHarmonicSum N a H j

/-- The full-support high-band contribution over all columns. -/
noncomputable def highBandAllColumnFullBands
    (N Y : ℕ) (H : ℝ) : ℝ :=
  ∑ a ∈ Finset.Icc 1 Y,
    ∑ j ∈ Finset.range (highBandFiniteBandCount N),
      highBandColumnBandHarmonicSum N a H j

/-- The sole support overhang above the common prefix: the terminal band,
whose scale is H·2^J with J=clog₂(N). -/
noncomputable def highBandSmallColumnTerminalOverhang
    (N A M : ℕ) (H : ℝ) : ℝ :=
  ∑ a ∈ Finset.Icc 1 A,
    (a : ℝ) *
      (∑ h ∈ Finset.Ioc M
        (highBandPoissonUpperIndex
          (H * (2 : ℝ) ^ highBandFiniteBandCount N)),
        highBandWeight
          (H * (2 : ℝ) ^ highBandFiniteBandCount N) (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))

/-- Exact one-band reconciliation: the canonical Poisson support is the
common prefix plus the part above that prefix. Frequencies outside the
canonical support vanish, so this is an identity, not an estimate. -/
theorem highBandColumnBandHarmonicSum_eq_prefix_add_overhang
    (N a M : ℕ) (H : ℝ) (j : ℕ)
    (hH : 0 < H) :
    highBandColumnBandHarmonicSum N a H j =
      highBandColumnPrefix N a M H j +
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc M
            (highBandPoissonUpperIndex (H * (2 : ℝ) ^ (j + 1))),
            highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))) := by
  let T : ℝ := H * (2 : ℝ) ^ (j + 1)
  let lo : ℕ := highBandPoissonLowerIndex T
  let hi : ℕ := highBandPoissonUpperIndex T
  let U : ℕ := max M hi
  let f : ℕ → ℝ := fun h =>
    highBandWeight T (h : ℝ) *
      Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))
  have hT : 0 < T := by
    dsimp [T]
    positivity
  have hloReal : (lo : ℝ) ≤ 2 * T / 3 :=
    highBandPoissonLowerIndex_le T (le_of_lt hT)
  have hhiReal : 2 * T ≤ (hi : ℝ) :=
    le_highBandPoissonUpperIndex T
  have hhiU : hi ≤ U := le_max_right M hi
  have hsupport : Finset.Ioc lo hi ⊆ Finset.Icc 1 U := by
    intro h hh
    simp only [Finset.mem_Ioc, Finset.mem_Icc] at hh ⊢
    constructor
    · omega
    · exact le_trans hh.2 hhiU
  have hzero : ∀ h ∈ Finset.Icc 1 U, h ∉ Finset.Ioc lo hi → f h = 0 := by
    intro h hh hnot
    have hnot' : ¬ (lo < h ∧ h ≤ hi) := by
      simpa only [Finset.mem_Ioc] using hnot
    have hcases : h ≤ lo ∨ hi < h := by omega
    rcases hcases with hle | hgt
    · have hleReal : (h : ℝ) ≤ 2 * T / 3 :=
        le_trans (Nat.cast_le.mpr hle) hloReal
      have hzeroWeight := highBandWeight_zero_of_le T hT (h : ℝ) hleReal
      simp [f, hzeroWeight]
    · have hgtReal : 2 * T ≤ (h : ℝ) :=
        le_trans hhiReal (Nat.cast_le.mpr (Nat.le_of_lt hgt))
      have hzeroWeight := highBandWeight_zero_of_ge T hT (h : ℝ) hgtReal
      simp [f, hzeroWeight]
  have hsumSupport :
      (∑ h ∈ Finset.Icc 1 U, f h) =
        ∑ h ∈ Finset.Ioc lo hi, f h :=
    (Finset.sum_subset hsupport hzero).symm
  have hsplitSet :
      Finset.Icc 1 U = Finset.Icc 1 M ∪ Finset.Ioc M U := by
    ext h
    simp only [Finset.mem_union, Finset.mem_Icc, Finset.mem_Ioc]
    omega
  have hdisj :
      Disjoint (Finset.Icc 1 M) (Finset.Ioc M U) := by
    apply Finset.disjoint_left.mpr
    intro h hleft hright
    simp only [Finset.mem_Icc, Finset.mem_Ioc] at hleft hright
    omega
  have hsplitSum :
      (∑ h ∈ Finset.Icc 1 U, f h) =
        (∑ h ∈ Finset.Icc 1 M, f h) +
          ∑ h ∈ Finset.Ioc M U, f h := by
    rw [hsplitSet, Finset.sum_union hdisj]
  have htail :
      (∑ h ∈ Finset.Ioc M U, f h) =
        ∑ h ∈ Finset.Ioc M hi, f h := by
    by_cases hMhi : M ≤ hi
    · have hU : U = hi := max_eq_right hMhi
      rw [hU]
    · have hhiM : hi ≤ M := by omega
      have hU : U = M := max_eq_left hhiM
      rw [hU, Finset.Ioc_eq_empty_of_le hhiM]
      simp
  have hsupportSum :
      (∑ h ∈ Finset.Ioc lo hi, f h) =
        (∑ h ∈ Finset.Icc 1 M, f h) +
          ∑ h ∈ Finset.Ioc M hi, f h := by
    calc
      (∑ h ∈ Finset.Ioc lo hi, f h) =
          ∑ h ∈ Finset.Icc 1 U, f h := hsumSupport.symm
      _ = (∑ h ∈ Finset.Icc 1 M, f h) +
            ∑ h ∈ Finset.Ioc M U, f h := hsplitSum
      _ = (∑ h ∈ Finset.Icc 1 M, f h) +
            ∑ h ∈ Finset.Ioc M hi, f h := by rw [htail]
  calc
    highBandColumnBandHarmonicSum N a H j =
        (a : ℝ) * (∑ h ∈ Finset.Ioc lo hi, f h) := by
          simp [highBandColumnBandHarmonicSum, T, lo, hi, f]
    _ = (a : ℝ) *
          ((∑ h ∈ Finset.Icc 1 M, f h) +
            ∑ h ∈ Finset.Ioc M hi, f h) :=
          congrArg (fun x : ℝ => (a : ℝ) * x) hsupportSum
    _ = (a : ℝ) * (∑ h ∈ Finset.Icc 1 M, f h) +
          (a : ℝ) * (∑ h ∈ Finset.Ioc M hi, f h) := by ring
    _ = highBandColumnPrefix N a M H j +
          (a : ℝ) *
            (∑ h ∈ Finset.Ioc M
              (highBandPoissonUpperIndex (H * (2 : ℝ) ^ (j + 1))),
              highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))) := by
          simp [highBandColumnPrefix, T, hi, f]

/-- The small-column high-band sum differs from its common finite-prefix
sum only by the terminal dyadic support overhang. Every earlier band is
identically zero above the common cutoff. -/
theorem highBandSmallColumnFullBands_eq_prefix_add_terminal
    (N A : ℕ) (H : ℝ)
    (hH : 0 < H) (hJ : 0 < highBandFiniteBandCount N) :
    highBandSmallColumnFullBands N A H =
      highBandSmallColumnBandPrefix N A
        (⌊H * (2 : ℝ) ^ highBandFiniteBandCount N⌋₊) H +
      highBandSmallColumnTerminalOverhang N A
        (⌊H * (2 : ℝ) ^ highBandFiniteBandCount N⌋₊) H := by
  let J : ℕ := highBandFiniteBandCount N
  let M : ℕ := ⌊H * (2 : ℝ) ^ J⌋₊
  let prefixAt (j : ℕ) : ℝ :=
    ∑ a ∈ Finset.Icc 1 A, highBandColumnPrefix N a M H j
  let tailAt (j : ℕ) : ℝ :=
    ∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) *
        (∑ h ∈ Finset.Ioc M
          (highBandPoissonUpperIndex (H * (2 : ℝ) ^ (j + 1))),
          highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))
  have hbandSplit : ∀ j ∈ Finset.range J,
      (∑ a ∈ Finset.Icc 1 A, highBandColumnBandHarmonicSum N a H j) =
        prefixAt j + tailAt j := by
    intro j hj
    calc
      (∑ a ∈ Finset.Icc 1 A, highBandColumnBandHarmonicSum N a H j) =
          ∑ a ∈ Finset.Icc 1 A,
            (highBandColumnPrefix N a M H j +
              (a : ℝ) *
                (∑ h ∈ Finset.Ioc M
                  (highBandPoissonUpperIndex (H * (2 : ℝ) ^ (j + 1))),
                  highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                    Real.cos (2 * Real.pi * (h : ℝ) *
                      ((N : ℝ) / (a : ℝ))))) := by
            apply Finset.sum_congr rfl
            intro a ha
            exact highBandColumnBandHarmonicSum_eq_prefix_add_overhang
              N a M H j hH
      _ = prefixAt j + tailAt j := by
            simp only [prefixAt, tailAt, Finset.sum_add_distrib]
  have htailZero : ∀ j ∈ Finset.range J, j ≠ J - 1 → tailAt j = 0 := by
    intro j hj hne
    have hjlt : j + 1 < J := by
      have := Finset.mem_range.mp hj
      omega
    have hinner :
        ∀ h ∈ Finset.Ioc M
          (highBandPoissonUpperIndex (H * (2 : ℝ) ^ (j + 1))),
          highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) = 0 := by
      intro h hh
      have hgt : M < h := (Finset.mem_Ioc.mp hh).1
      have hcut : H * (2 : ℝ) ^ J < (h : ℝ) := by
        calc
          H * (2 : ℝ) ^ J < (M : ℝ) + 1 := by
            dsimp [M]
            exact Nat.lt_floor_add_one (H * (2 : ℝ) ^ J)
          _ ≤ (h : ℝ) := by
            exact_mod_cast (Nat.succ_le_of_lt hgt)
      exact highBand_lower_bands_vanish_above_cutoff
        H hH J j hjlt h hcut
    unfold tailAt
    apply Finset.sum_eq_zero
    intro a ha
    have hinnerSum :
        (∑ h ∈ Finset.Ioc M
          (highBandPoissonUpperIndex (H * (2 : ℝ) ^ (j + 1))),
          highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))) = 0 := by
      apply Finset.sum_eq_zero
      intro h hh
      rw [hinner h hh]
      simp
    simp [hinnerSum]
  have hJ' : 0 < J := hJ
  have hJrepr : J = (J - 1) + 1 := by omega
  have hzero :
      (∑ j ∈ Finset.range (J - 1), tailAt j) = 0 := by
    apply Finset.sum_eq_zero
    intro j hj
    have hjlt : j < J - 1 := Finset.mem_range.mp hj
    have hjmem : j ∈ Finset.range J :=
      Finset.mem_range.mpr (by omega)
    have hjne : j ≠ J - 1 := by omega
    exact htailZero j hjmem hjne
  have hsumRange :
      (∑ j ∈ Finset.range ((J - 1) + 1), tailAt j) =
        (∑ j ∈ Finset.range (J - 1), tailAt j) + tailAt (J - 1) := by
    exact Finset.sum_range_succ (fun j => tailAt j) (J - 1)
  have htailSum :
      (∑ j ∈ Finset.range J, tailAt j) = tailAt (J - 1) := by
    calc
      (∑ j ∈ Finset.range J, tailAt j) =
          ∑ j ∈ Finset.range ((J - 1) + 1), tailAt j := by
            rw [Nat.sub_add_cancel hJ']
      _ = (∑ j ∈ Finset.range (J - 1), tailAt j) +
            tailAt (J - 1) := hsumRange
      _ = tailAt (J - 1) := by rw [hzero, zero_add]
  have htopScale :
      H * (2 : ℝ) ^ ((J - 1) + 1) = H * (2 : ℝ) ^ J := by
    rw [show (J - 1) + 1 = J by omega]
  calc
    highBandSmallColumnFullBands N A H =
        ∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 A, highBandColumnBandHarmonicSum N a H j := by
            simp only [highBandSmallColumnFullBands, J]
            rw [Finset.sum_comm]
    _ = ∑ j ∈ Finset.range J, (prefixAt j + tailAt j) := by
          apply Finset.sum_congr rfl
          intro j hj
          exact hbandSplit j hj
    _ = (∑ j ∈ Finset.range J, prefixAt j) +
          ∑ j ∈ Finset.range J, tailAt j := Finset.sum_add_distrib
    _ = (∑ j ∈ Finset.range J, prefixAt j) + tailAt (J - 1) := by
          rw [htailSum]
    _ = highBandSmallColumnBandPrefix N A M H +
          highBandSmallColumnTerminalOverhang N A M H := by
          simp [highBandSmallColumnBandPrefix,
            highBandSmallColumnTerminalOverhang, J, M, prefixAt, tailAt,
            htopScale]

/-- The terminal overhang estimate with the actual separate phase N/a
on each column. The proof takes absolute values before summing across
columns, so it does not replace the divisor phases by one common phase. -/
theorem highBand_terminal_overhang_phase_varying_small_columns_le
    (A : ℕ) (T : ℝ) (phase : ℕ → ℝ) (hT : 0 < T) :
    |∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) *
        (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
          highBandWeight T (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * phase a))| ≤
      (A : ℝ) ^ 2 * (2 / T) := by
  have hcolumn :
      ∀ a ∈ Finset.Icc 1 A,
        |(a : ℝ) *
          (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
            highBandWeight T (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a))| ≤
          (a : ℝ) *
            (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
              highBandWeight T (h : ℝ)) := by
    intro a ha
    have hinner :
        |∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
          highBandWeight T (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * phase a)| ≤
          ∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
            highBandWeight T (h : ℝ) := by
      calc
        |∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
            highBandWeight T (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a)|
          ≤ ∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
              |highBandWeight T (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * phase a)| :=
            Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
              highBandWeight T (h : ℝ) := by
            apply Finset.sum_le_sum
            intro h hh
            have hhpos : 0 < (h : ℝ) := by
              exact_mod_cast (show 0 < h by
                have hh' := Finset.mem_Ioc.mp hh
                omega)
            have hw := highBand_weight_nonneg_and_le_inv_sq T (h : ℝ) hT hhpos
            rw [abs_mul, abs_of_nonneg hw.1]
            calc
              highBandWeight T (h : ℝ) *
                  |Real.cos (2 * Real.pi * (h : ℝ) * phase a)| ≤
                highBandWeight T (h : ℝ) * 1 :=
                  mul_le_mul_of_nonneg_left (Real.abs_cos_le_one _) hw.1
              _ = highBandWeight T (h : ℝ) := by ring
    rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg a)]
    exact mul_le_mul_of_nonneg_left hinner (Nat.cast_nonneg a)
  have hcard : (Finset.Icc 1 A).card ≤ A := by
    rw [Nat.card_Icc]
    omega
  have hweight :
      (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) ≤ (A : ℝ) ^ 2 := by
    calc
      (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) ≤
          ∑ _a ∈ Finset.Icc 1 A, (A : ℝ) := by
            apply Finset.sum_le_sum
            intro a ha
            exact_mod_cast (Finset.mem_Icc.mp ha).2
      _ = ((Finset.Icc 1 A).card : ℝ) * (A : ℝ) := by simp
      _ ≤ (A : ℝ) * (A : ℝ) := by
            exact mul_le_mul_of_nonneg_right
              (by exact_mod_cast hcard) (by positivity)
      _ = (A : ℝ) ^ 2 := by ring
  have hcoeff :
      (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
        highBandWeight T (h : ℝ)) ≤ 2 / T := by
    exact (highBand_terminal_overhang_coeff_sum_le
      (⌊T⌋₊) (⌈2 * T⌉₊) T hT
      (highBand_terminal_canonical_endpoints_le T)).trans
      (highBand_terminal_floor_envelope_le T hT)
  have hcoeffNonneg :
      0 ≤ ∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
        highBandWeight T (h : ℝ) := by
    apply Finset.sum_nonneg
    intro h hh
    have hhpos : 0 < (h : ℝ) := by
      exact_mod_cast (show 0 < h by
        have hh' := Finset.mem_Ioc.mp hh
        omega)
    exact (highBand_weight_nonneg_and_le_inv_sq T (h : ℝ) hT hhpos).1
  have hweightNonneg : 0 ≤ ∑ a ∈ Finset.Icc 1 A, (a : ℝ) := by
    apply Finset.sum_nonneg
    intro a ha
    exact Nat.cast_nonneg a
  calc
    |∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
            highBandWeight T (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a))|
      ≤ ∑ a ∈ Finset.Icc 1 A,
          |(a : ℝ) *
            (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
              highBandWeight T (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * phase a))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) *
            (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
              highBandWeight T (h : ℝ)) := Finset.sum_le_sum hcolumn
    _ = (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) *
          (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
            highBandWeight T (h : ℝ)) := by
              rw [← Finset.sum_mul]
    _ ≤ (A : ℝ) ^ 2 * (2 / T) := by
          calc
            _ ≤ (A : ℝ) ^ 2 *
                (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
                  highBandWeight T (h : ℝ)) :=
              mul_le_mul_of_nonneg_right hweight hcoeffNonneg
            _ ≤ (A : ℝ) ^ 2 * (2 / T) :=
              mul_le_mul_of_nonneg_left hcoeff (by positivity)

/-- Complete small-column plus large-column spectral certificate. The
small-column Bernoulli/spline block is already evaluated by
HighBandSplineFourierBridge; only the top-band finite-support overhang
is charged here. The large columns use the dual-cached floor-grid evaluator
and the actual repeated-factorization TM2. The only algorithmic premise is
the external single-call subexponential Nat.minFac contract. -/
theorem highBand_splineBernS_and_spectral_large_column_certificate
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (η : ℝ) (hη : 0 < η) :
    ∃ C_time C_machine C_work N₀ : ℝ,
      0 ≤ C_time ∧ 0 ≤ C_machine ∧ 0 ≤ C_work ∧ 2 ≤ N₀ ∧
      (∀ m : ℕ, 0 < m →
        ∃ final : Turing.TM2.Cfg
            (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M)
            (QuotientLiftGlobalState M),
          ∃ totalSteps : ℕ,
            Nonempty (Turing.TM2OutputsInTime
              (highBandMinFacQuotientFinTM2 M)
              (highBandMinFacQuotientInput M m)
              (some (final.stk (factorAccumulator M))) totalSteps)
            ∧ quotientFactorAccumulatorDecode M
                (final.stk (factorAccumulator M)) =
                  some (quotientMinFacFactorSequence m)
            ∧ (quotientMinFacFactorSequence m).prod = m
            ∧ (totalSteps : ℝ) ≤ C_time * (m : ℝ) ^ (η / 3)) ∧
      ∀ N Y A : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        1 ≤ Y →
        Y ^ 30 ≤ N ^ 11 →
        1 ≤ A → A ≤ Y →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        ∃ error : ℝ,
          highBandSmallColumnMiddlePrefix N (A - 1)
              (⌊H * (2 : ℝ) ^ highBandFiniteBandCount N⌋₊) H +
            highBandAllColumnFullBands N Y H =
          (-2 * Real.pi ^ 2) *
              (splineBernS 0 1 N (A - 1) : ℝ) +
            (∑ j ∈ Finset.range (highBandFiniteBandCount N),
              ∑ p ∈ (highBandBandInteriorPairSet N Y
                  (9 * (Real.log (N : ℝ)) ^ 2) H
                  (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
                highBandPairKernelApproxContribution (N : ℝ)
                  (H * (2 : ℝ) ^ (j + 1)) p
                  (highBandEtaSpectralKernelFloorGridValue N)) +
            error
          ∧ |error| ≤
              2 / (N : ℝ) +
                ((A - 1 : ℕ) : ℝ) ^ 2 /
                  (⌊H * (2 : ℝ) ^ highBandFiniteBandCount N⌋₊ : ℝ) +
                ((A - 1 : ℕ) : ℝ) ^ 2 *
                  (2 / (H * (2 : ℝ) ^ highBandFiniteBandCount N)) ∧
          highBandFactorizationWork N Y (highBandFiniteBandCount N)
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (fun m =>
              C_machine * (m : ℝ) ^ (η / 3) +
                highBandDivisorGenerationBitCostUpperBound m) ≤
            C_work * (N : ℝ) ^ (3 / 10 + η) := by
  obtain ⟨C_time, C_machine, C_work, N₀,
      hC_time, hC_machine, hC_work, hN₀, hTimed, hMachine⟩ :=
    highBand_split_spectral_harmonic_and_minFac_tm2_rpow_certificate_of_balanced_window_and_scale
      M hTime η hη
  refine ⟨C_time, C_machine, C_work, N₀,
    hC_time, hC_machine, hC_work, hN₀, hTimed, ?_⟩
  intro N Y A H hN hY hYpow hA hAY hH
  obtain ⟨errorMachine, hMachineEq, hMachineError, hWork⟩ :=
    hMachine N Y A H hN hY hYpow hA hAY hH
  let J : ℕ := highBandFiniteBandCount N
  let Mprefix : ℕ := ⌊H * (2 : ℝ) ^ J⌋₊
  let Asmall : ℕ := A - 1
  let middle := highBandSmallColumnMiddlePrefix N Asmall Mprefix H
  let bandsPrefix := highBandSmallColumnBandPrefix N Asmall Mprefix H
  let spline := (-2 * Real.pi ^ 2) * (splineBernS 0 1 N Asmall : ℝ)
  let spectral :=
    ∑ j ∈ Finset.range J,
      ∑ p ∈ (highBandBandInteriorPairSet N Y
          (9 * (Real.log (N : ℝ)) ^ 2) H
          (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
        highBandPairKernelApproxContribution (N : ℝ)
          (H * (2 : ℝ) ^ (j + 1)) p
          (highBandEtaSpectralKernelFloorGridValue N)
  have hN2 : 2 ≤ N := by
    exact_mod_cast (show (2 : ℝ) ≤ (N : ℝ) from le_trans hN₀ hN)
  have hJpos : 0 < J := by
    dsimp [J, highBandFiniteBandCount]
    have hpow := Nat.le_pow_clog Nat.one_lt_two N
    by_contra h
    have hJzero : Nat.clog 2 N = 0 := by omega
    rw [hJzero] at hpow
    norm_num at hpow
    omega
  have hNreal : 1 ≤ (N : ℝ) := by
    exact_mod_cast (show 1 ≤ N by omega)
  have hHone : 1 ≤ H :=
    (Real.one_le_rpow hNreal (by norm_num : 0 ≤ (1 / 15 : ℝ))).trans hH
  have hHpos : 0 < H := lt_of_lt_of_le zero_lt_one hHone
  have hMpos : 1 ≤ Mprefix := by
    have hpow : 1 ≤ (2 : ℝ) ^ J := one_le_pow₀ (by norm_num)
    have hprod : 1 ≤ H * (2 : ℝ) ^ J :=
      calc
        1 ≤ H := hHone
        _ = H * 1 := (mul_one H).symm
        _ ≤ H * (2 : ℝ) ^ J :=
          mul_le_mul_of_nonneg_left hpow hHpos.le
    have hfloor : 0 < Mprefix := by
      dsimp [Mprefix]
      exact Nat.floor_pos.mpr hprod
    omega
  have hcut : (Mprefix : ℝ) ≤ H * (2 : ℝ) ^ J := by
    dsimp [Mprefix]
    exact Nat.floor_le (by positivity)
  let tail := highBandSmallColumnTerminalOverhang N Asmall Mprefix H
  have hsmallSplit :
      highBandSmallColumnFullBands N Asmall H =
        bandsPrefix + tail := by
    simpa [Asmall, bandsPrefix, tail, Mprefix, J,
      highBandSmallColumnBandPrefix, highBandSmallColumnTerminalOverhang] using
      (highBandSmallColumnFullBands_eq_prefix_add_terminal
        N (A - 1) H hHpos hJpos)
  have hBernoulli :
      |spline - (middle + bandsPrefix)| ≤
        (Asmall : ℝ) ^ 2 / (Mprefix : ℝ) := by
    simpa [spline, middle, bandsPrefix, Asmall, Mprefix, J,
      highBandSmallColumnMiddlePrefix, highBandSmallColumnBandPrefix,
      highBandColumnPrefix] using
      (highBand_splineBernS_spectral_prefix_le
        (A - 1) Mprefix N (highBandFiniteBandCount N) H
        hMpos hHpos hcut)
  have hterminal :
      |tail| ≤ (Asmall : ℝ) ^ 2 *
        (2 / (H * (2 : ℝ) ^ J)) := by
    simpa [tail, Asmall, Mprefix, J,
      highBandSmallColumnTerminalOverhang, highBandPoissonUpperIndex] using
      (highBand_terminal_overhang_phase_varying_small_columns_le
        Asmall (H * (2 : ℝ) ^ highBandFiniteBandCount N)
        (fun a => (N : ℝ) / (a : ℝ)) (by positivity))
  have hMachineEq' :
      highBandAllColumnFullBands N Y H =
        highBandSmallColumnFullBands N Asmall H +
          spectral + errorMachine := by
    simpa [highBandAllColumnFullBands, highBandSmallColumnFullBands,
      J, Asmall, spectral] using hMachineEq
  let errorBern : ℝ := middle + bandsPrefix - spline
  let error : ℝ := errorMachine + tail + errorBern
  have hdecomp :
      middle + highBandAllColumnFullBands N Y H =
        spline + spectral + error := by
    rw [hMachineEq', hsmallSplit]
    dsimp [error, errorBern]
    ring
  have hBernoulliError :
      |errorBern| ≤ (Asmall : ℝ) ^ 2 / (Mprefix : ℝ) := by
    dsimp [errorBern]
    calc
      |middle + bandsPrefix - spline| =
          |spline - (middle + bandsPrefix)| := abs_sub_comm _ _
      _ ≤ (Asmall : ℝ) ^ 2 / (Mprefix : ℝ) := hBernoulli
  have herrorBound :
      |error| ≤
        2 / (N : ℝ) +
          (Asmall : ℝ) ^ 2 / (Mprefix : ℝ) +
          (Asmall : ℝ) ^ 2 * (2 / (H * (2 : ℝ) ^ J)) := by
    dsimp [error]
    calc
      |errorMachine + tail + errorBern| ≤
          |errorMachine + tail| + |errorBern| := abs_add_le _ _
      _ ≤ (|errorMachine| + |tail|) + |errorBern| := by
          exact add_le_add (abs_add_le errorMachine tail) le_rfl
      _ ≤ (2 / (N : ℝ) +
            (Asmall : ℝ) ^ 2 * (2 / (H * (2 : ℝ) ^ J))) +
            (Asmall : ℝ) ^ 2 / (Mprefix : ℝ) := by
          exact add_le_add
            (add_le_add hMachineError hterminal) hBernoulliError
      _ = 2 / (N : ℝ) +
            (Asmall : ℝ) ^ 2 / (Mprefix : ℝ) +
            (Asmall : ℝ) ^ 2 * (2 / (H * (2 : ℝ) ^ J)) := by ring
  refine ⟨error, hdecomp, ?_, ?_⟩
  · simpa [Asmall, Mprefix, J] using herrorBound
  · simpa [J] using hWork



/-- Schoolbook bit-operation count for one materialized dual-cache
setup, Q real-frequency queries, its one-time Taylor table, and both Machin
constant constructions. -/
def highBandEtaSpectralDualCacheMultiQueryBitCost
    (Q M L J pArg p0 k q S Cword Cwide W : ℕ) : ℕ :=
  highBandEtaSpectralMultiQueryWordOperations
      Q M L J pArg p0 k q *
    highBandEtaSpectralWordBitCost Cword W S +
  (q + 5) * highBandEtaSpectralTaylorCoefficientBitCost
    Cwide q S +
  (highBandEtaSpectralPiConstructionOperations p0 +
    highBandEtaSpectralPiConstructionOperations q) *
      highBandEtaSpectralWordBitCost Cword 1200 S

/-- Shared setup, Q actual frequency queries, one Taylor table, and both
Machin-pi caches. The setup is paid once; only the node evaluation cost is
multiplied by Q. -/
def highBandEtaSpectralDualCacheMultiQueryBitCostTotal
    (Q M L J pArg p0 k q S B Cword Cwide W : ℕ) : Prop :=
  highBandEtaSpectralDualCacheMultiQueryBitCost
      Q M L J pArg p0 k q S Cword Cwide W ≤
    Cword * W ^ 2 *
      ((251 * B + 2006 * B ^ 2) * S ^ 7 +
        182 * Q * B * S ^ 5) +
    1775000000 * Cwide * S ^ 5 +
    66588480000 * Cword * S ^ 7

/-- Multi-query schoolbook bit-cost theorem for the materialized dual cache.
The Machin constants and Taylor coefficient table are built once, not once
per divisor pair and band. -/
theorem highBandEtaSpectralDualCacheMultiQueryBitCost_le_of_width
    (Q M L J pArg p0 k q S B Cword Cwide W : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralDualCacheMultiQueryBitCostTotal
      Q M L J pArg p0 k q S B Cword Cwide W := by
  have hmulti :=
    highBandEtaSpectralMultiQueryPlusTaylorTableBitCost_le_of_width
      Q M L J pArg p0 k q S B Cword W Cwide
      hS hB hM hL hJ hpArg hp0 hk hq
  have hPiOps :
      highBandEtaSpectralPiConstructionOperations p0 +
        highBandEtaSpectralPiConstructionOperations q ≤
          46242 * S ^ 2 := by
    simpa [highBandEtaSpectralDualCachedPiSetupCharge,
      highBandEtaSpectralCachedPiSetupCharge] using
      highBandEtaSpectralDualCachedPiSetupCharge_le_scale
        p0 q S hS hp0 hq
  have hpi :=
    highBandEtaSpectralDualPiCost_le
      (highBandEtaSpectralPiConstructionOperations p0)
      (highBandEtaSpectralPiConstructionOperations q)
      S Cword hS hPiOps
  exact Nat.add_le_add hmulti hpi



/-- A compact form of the dual-cache ledger: with S≥1, the complete
multi-query bit cost is at most a fixed coefficient times (Q+1)S^8.
This isolates the only Q-dependent factor for the final exponent assembly. -/
theorem highBandEtaSpectralDualCacheMultiQueryBitCost_le_polylog
    (Q M L J pArg p0 k q S B Cword Cwide W : ℕ)
    (hS : 1 ≤ S)
    (hCost : highBandEtaSpectralDualCacheMultiQueryBitCostTotal
      Q M L J pArg p0 k q S B Cword Cwide W) :
    highBandEtaSpectralMultiQueryWordOperations
        Q M L J pArg p0 k q *
      highBandEtaSpectralWordBitCost Cword W S +
    (q + 5) * highBandEtaSpectralTaylorCoefficientBitCost Cwide q S +
    (highBandEtaSpectralPiConstructionOperations p0 +
      highBandEtaSpectralPiConstructionOperations q) *
        highBandEtaSpectralWordBitCost Cword 1200 S ≤
      (Cword * W ^ 2 * (251 * B + 2006 * B ^ 2 + 182 * B) +
        1775000000 * Cwide + 66588480000 * Cword) *
        (Q + 1) * S ^ 8 := by
  have hSpos : 0 < S := by omega
  have hS58 : S ^ 5 ≤ S ^ 8 :=
    Nat.pow_le_pow_right hSpos (by omega)
  have hS78 : S ^ 7 ≤ S ^ 8 :=
    Nat.pow_le_pow_right hSpos (by omega)
  have hQ : Q ≤ Q + 1 := by omega
  have hQone : 1 ≤ Q + 1 := by omega
  have hScale : S ^ 8 ≤ (Q + 1) * S ^ 8 := by
    calc
      S ^ 8 = 1 * S ^ 8 := by omega
      _ ≤ (Q + 1) * S ^ 8 :=
        Nat.mul_le_mul_right (S ^ 8) hQone
  let A : ℕ := Cword * W ^ 2 * (251 * B + 2006 * B ^ 2)
  let Bq : ℕ := 182 * Cword * B * W ^ 2
  let C : ℕ := 1775000000 * Cwide
  let D : ℕ := 66588480000 * Cword
  have hA : A * S ^ 7 ≤ A * (Q + 1) * S ^ 8 := by
    calc
      A * S ^ 7 ≤ A * S ^ 8 :=
        Nat.mul_le_mul_left A hS78
      _ ≤ A * ((Q + 1) * S ^ 8) :=
        Nat.mul_le_mul_left A hScale
      _ = A * (Q + 1) * S ^ 8 := by ring
  have hB : Bq * Q * S ^ 5 ≤ Bq * (Q + 1) * S ^ 8 := by
    have hinner : Q * S ^ 5 ≤ (Q + 1) * S ^ 8 :=
      Nat.mul_le_mul hQ hS58
    calc
      Bq * Q * S ^ 5 = Bq * (Q * S ^ 5) := by ring
      _ ≤ Bq * ((Q + 1) * S ^ 8) :=
        Nat.mul_le_mul_left Bq hinner
      _ = Bq * (Q + 1) * S ^ 8 := by ring
  have hC : C * S ^ 5 ≤ C * (Q + 1) * S ^ 8 := by
    calc
      C * S ^ 5 ≤ C * S ^ 8 :=
        Nat.mul_le_mul_left C hS58
      _ ≤ C * ((Q + 1) * S ^ 8) :=
        Nat.mul_le_mul_left C hScale
      _ = C * (Q + 1) * S ^ 8 := by ring
  have hD : D * S ^ 7 ≤ D * (Q + 1) * S ^ 8 := by
    calc
      D * S ^ 7 ≤ D * S ^ 8 :=
        Nat.mul_le_mul_left D hS78
      _ ≤ D * ((Q + 1) * S ^ 8) :=
        Nat.mul_le_mul_left D hScale
      _ = D * (Q + 1) * S ^ 8 := by ring
  have hExpanded_le :
      highBandEtaSpectralMultiQueryWordOperations
          Q M L J pArg p0 k q *
        highBandEtaSpectralWordBitCost Cword W S +
      (q + 5) * highBandEtaSpectralTaylorCoefficientBitCost Cwide q S +
      (highBandEtaSpectralPiConstructionOperations p0 +
        highBandEtaSpectralPiConstructionOperations q) *
          highBandEtaSpectralWordBitCost Cword 1200 S ≤
        A * S ^ 7 + Bq * Q * S ^ 5 + C * S ^ 5 + D * S ^ 7 := by
    calc
      _ ≤ Cword * W ^ 2 *
            ((251 * B + 2006 * B ^ 2) * S ^ 7 +
              182 * Q * B * S ^ 5) +
          1775000000 * Cwide * S ^ 5 +
          66588480000 * Cword * S ^ 7 := hCost
      _ = _ := by dsimp [A, Bq, C, D]; ring
  calc
    _ ≤ A * S ^ 7 + Bq * Q * S ^ 5 + C * S ^ 5 + D * S ^ 7 :=
      hExpanded_le
    _ ≤ A * (Q + 1) * S ^ 8 + Bq * (Q + 1) * S ^ 8 +
        C * (Q + 1) * S ^ 8 + D * (Q + 1) * S ^ 8 :=
      add_le_add (add_le_add (add_le_add hA hB) hC) hD
    _ = (A + Bq + C + D) * (Q + 1) * S ^ 8 := by ring
    _ = (Cword * W ^ 2 * (251 * B + 2006 * B ^ 2 + 182 * B) +
          1775000000 * Cwide + 66588480000 * Cword) *
          (Q + 1) * S ^ 8 := by
      dsimp [A, Bq, C, D]
      ring


/-- The number of cached evaluator calls is the number of once-per-product
pairs times the number of active dyadic bands. The high-band work ledger
already pays for this: it includes (J+1) times the pair count, plus
nonnegative factorization and divisor-generation costs. -/
theorem highBand_spectral_query_count_le_factorization_work
    (N Y : ℕ) (H η Cmachine : ℝ)
    (hwindow : (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H < (N : ℝ))
    (hCmachine : 0 ≤ Cmachine) :
    ((highBandFiniteBandCount N *
        (highBandFactorizationPairSet N Y
          (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℕ) : ℝ) ≤
      highBandFactorizationWork N Y (highBandFiniteBandCount N)
        (9 * (Real.log (N : ℝ)) ^ 2) H
        (fun m =>
          Cmachine * (m : ℝ) ^ (η / 3) +
            highBandDivisorGenerationBitCostUpperBound m) := by
  let calls := highBandFactorizationCalls N Y
    (9 * (Real.log (N : ℝ)) ^ 2) H
  let pairs := highBandFactorizationPairSet N Y
    (9 * (Real.log (N : ℝ)) ^ 2) H
  let J := highBandFiniteBandCount N
  have hcost : ∀ m ∈ calls,
      0 ≤ Cmachine * (m : ℝ) ^ (η / 3) +
        highBandDivisorGenerationBitCostUpperBound m := by
    intro m hm
    have hmpos : 0 < m :=
      (highBand_factorization_call_mem_interval N Y
        (9 * (Real.log (N : ℝ)) ^ 2) H hm hwindow).1
    have hdiv : 0 ≤ highBandDivisorGenerationBitCostUpperBound m := by
      unfold highBandDivisorGenerationBitCostUpperBound
        highBandDivisorGenerationCostUpperBound
      positivity
    exact add_nonneg
      (mul_nonneg hCmachine
        (Real.rpow_nonneg (Nat.cast_nonneg m) (η / 3))) hdiv
  have hsum : 0 ≤ ∑ m ∈ calls,
      (Cmachine * (m : ℝ) ^ (η / 3) +
        highBandDivisorGenerationBitCostUpperBound m) := by
    apply Finset.sum_nonneg
    intro m hm
    exact hcost m hm
  have hcard : 0 ≤ (pairs.card : ℝ) := by positivity
  have hJ : (J : ℝ) ≤ (J : ℝ) + 1 := by linarith
  have hpair :
      (J : ℝ) * (pairs.card : ℝ) ≤
        ((J : ℝ) + 1) * (pairs.card : ℝ) :=
    mul_le_mul_of_nonneg_right hJ hcard
  have hcast :
      ((J * pairs.card : ℕ) : ℝ) =
        (J : ℝ) * (pairs.card : ℝ) := by
    norm_cast
  unfold highBandFactorizationWork
  rw [hcast]
  dsimp [calls, pairs, J]
  linarith



set_option maxHeartbeats 1600000 in
/-- Complete high-mode package: exact Bernoulli/spline small columns,
dual-cached spectral large columns, the signed Poisson-tail and finite-grid
errors, the actual repeated-factor TM2 witness, the divisor/factorization
work bound, and the *multi-query* schoolbook bit ledger for every pair-band
evaluation. The cache setup and both Machin constants are charged once.
The only algorithmic premise is the external single-call subexponential
Nat.minFac contract. -/
theorem highBand_splineBernS_and_spectral_large_column_bit_cost_certificate
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (η : ℝ) (hη : 0 < η) (Cword Cwide : ℕ) :
    ∃ C_time C_machine C_work N₀ : ℝ,
      0 ≤ C_time ∧ 0 ≤ C_machine ∧ 0 ≤ C_work ∧ 2 ≤ N₀ ∧
      (∀ m : ℕ, 0 < m →
        ∃ final : Turing.TM2.Cfg
            (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M)
            (QuotientLiftGlobalState M),
          ∃ totalSteps : ℕ,
            Nonempty (Turing.TM2OutputsInTime
              (highBandMinFacQuotientFinTM2 M)
              (highBandMinFacQuotientInput M m)
              (some (final.stk (factorAccumulator M))) totalSteps)
            ∧ quotientFactorAccumulatorDecode M
                (final.stk (factorAccumulator M)) =
                  some (quotientMinFacFactorSequence m)
            ∧ (quotientMinFacFactorSequence m).prod = m
            ∧ (totalSteps : ℝ) ≤ C_time * (m : ℝ) ^ (η / 3)) ∧
      ∀ N Y A : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        1 ≤ Y →
        Y ^ 30 ≤ N ^ 11 →
        1 ≤ A → A ≤ Y →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        ∃ error : ℝ,
          highBandSmallColumnMiddlePrefix N (A - 1)
              (⌊H * (2 : ℝ) ^ highBandFiniteBandCount N⌋₊) H +
            highBandAllColumnFullBands N Y H =
          (-2 * Real.pi ^ 2) *
              (splineBernS 0 1 N (A - 1) : ℝ) +
            (∑ j ∈ Finset.range (highBandFiniteBandCount N),
              ∑ p ∈ (highBandBandInteriorPairSet N Y
                  (9 * (Real.log (N : ℝ)) ^ 2) H
                  (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
                highBandPairKernelApproxContribution (N : ℝ)
                  (H * (2 : ℝ) ^ (j + 1)) p
                  (highBandEtaSpectralKernelFloorGridValue N)) +
            error
          ∧ |error| ≤
              2 / (N : ℝ) +
                ((A - 1 : ℕ) : ℝ) ^ 2 /
                  (⌊H * (2 : ℝ) ^ highBandFiniteBandCount N⌋₊ : ℝ) +
                ((A - 1 : ℕ) : ℝ) ^ 2 *
                  (2 / (H * (2 : ℝ) ^ highBandFiniteBandCount N)) ∧
          highBandFactorizationWork N Y (highBandFiniteBandCount N)
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (fun m =>
              C_machine * (m : ℝ) ^ (η / 3) +
                highBandDivisorGenerationBitCostUpperBound m) ≤
            C_work * (N : ℝ) ^ (3 / 10 + η) ∧
          ((highBandFiniteBandCount N *
              (highBandFactorizationPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℕ) : ℝ) ≤
            highBandFactorizationWork N Y (highBandFiniteBandCount N)
              (9 * (Real.log (N : ℝ)) ^ 2) H
              (fun m =>
                C_machine * (m : ℝ) ^ (η / 3) +
                  highBandDivisorGenerationBitCostUpperBound m) ∧
          highBandEtaSpectralDualCacheMultiQueryBitCostTotal
            (highBandFiniteBandCount N *
              (highBandFactorizationPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H).card)
            (highBandEtaSpectralGridSize N)
            (highBandEtaSpectralPrimitiveCutoff N)
            (highBandKernelDyadicNodeCount (N : ℝ))
            (highBandEtaSpectralArgumentBits N)
            (highBandEtaSpectralPiBits N)
            (highBandEtaSpectralRangeBits N)
            (highBandEtaSpectralOutputBits N)
            (highBandEtaSpectralScaleParameter N)
            highBandEtaSpectralDimensionConstant
            Cword Cwide highBandEtaSpectralWordWidthConstant := by
  obtain ⟨C_time, C_machine, C_work, Nbase,
      hC_time, hC_machine, hC_work, hNbase, hTimed, hBase⟩ :=
    highBand_splineBernS_and_spectral_large_column_certificate
      M hTime η hη
  obtain ⟨Nwindow, hNwindow, hWindow⟩ :=
    highBand_common_window_radius_lt_self
  let N₀ : ℝ := max (max Nbase Nwindow) 8
  have hN₀ : 2 ≤ N₀ :=
    le_trans (by norm_num : (2 : ℝ) ≤ 8) (le_max_right _ _)
  refine ⟨C_time, C_machine, C_work, N₀,
    hC_time, hC_machine, hC_work, hN₀, hTimed, ?_⟩
  intro N Y A H hN hY hYpow hA hAY hH
  have hNbase' : Nbase ≤ (N : ℝ) :=
    le_trans (le_trans (le_max_left Nbase Nwindow) (le_max_left _ 8)) hN
  have hNwindow' : Nwindow ≤ (N : ℝ) :=
    le_trans (le_trans (le_max_right Nbase Nwindow) (le_max_left _ 8)) hN
  obtain ⟨error, hIdentity, hError, hWork⟩ :=
    hBase N Y A H hNbase' hY hYpow hA hAY hH
  have hWindowBound := hWindow N Y H hNwindow' hYpow hH
  have hQueries :=
    highBand_spectral_query_count_le_factorization_work
      N Y H (η / 3) C_machine hWindowBound hC_machine
  have hN8 : 8 ≤ N := by
    have h8 : (8 : ℝ) ≤ (N : ℝ) := le_trans (le_max_right _ _) hN
    exact_mod_cast h8
  obtain ⟨hS, hB, hM, hL, hJ, hpArg, hp0, hk, hq⟩ :=
    highBandEtaSpectralCertifiedParamBounds N hN8
  have hCache :=
    highBandEtaSpectralDualCacheMultiQueryBitCost_le_of_width
      (highBandFiniteBandCount N *
        (highBandFactorizationPairSet N Y
          (9 * (Real.log (N : ℝ)) ^ 2) H).card)
      (highBandEtaSpectralGridSize N)
      (highBandEtaSpectralPrimitiveCutoff N)
      (highBandKernelDyadicNodeCount (N : ℝ))
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N)
      (highBandEtaSpectralOutputBits N)
      (highBandEtaSpectralScaleParameter N)
      highBandEtaSpectralDimensionConstant
      Cword Cwide highBandEtaSpectralWordWidthConstant
      hS hB hM hL hJ hpArg hp0 hk hq
  exact ⟨error, hIdentity, hError, hWork, hQueries, hCache⟩



/-- The eighth power of the concrete spectral precision scale is
subpolynomial. We retain an arbitrary positive exponent for the final
bit-time absorption, rather than unfolding the schedule constants. -/
theorem highBandEtaSpectralScaleParameter_pow8_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ Cscale : ℝ, 0 ≤ Cscale ∧
      ∀ N : ℕ, 2 ≤ N →
        (highBandEtaSpectralScaleParameter N : ℝ) ^ 8 ≤
          Cscale * (N : ℝ) ^ ε := by
  let θ : ℝ := ε / 4
  let c : ℝ := 3 / Real.log 2
  obtain ⟨Clog, hClog, hLog⟩ :=
    highBand_log_add_one_sq_rpow_envelope θ (by dsimp [θ]; positivity)
  let Cscale : ℝ := (c ^ 2 * Clog) ^ 4
  have hc : 0 < c := by
    dsimp [c]
    positivity
  have hCscale : 0 ≤ Cscale := by
    dsimp [Cscale]
    positivity
  refine ⟨Cscale, hCscale, ?_⟩
  intro N hN
  let S : ℕ := highBandEtaSpectralScaleParameter N
  have hNreal : 1 ≤ (N : ℝ) := by
    exact_mod_cast (show 1 ≤ N by omega)
  have hNpos : 0 < (N : ℝ) := lt_of_lt_of_le zero_lt_one hNreal
  have hJ := highBand_finite_band_count_add_one_le_log N hN
  have hSdef :
      (S : ℝ) = (highBandFiniteBandCount N : ℝ) + 1 := by
    simp [S, highBandEtaSpectralScaleParameter,
      highBandEtaSpectralLogBits, highBandFiniteBandCount]
  have hSlog :
      (S : ℝ) ≤ c * (Real.log (N : ℝ) + 1) := by
    rw [hSdef]
    calc
      (highBandFiniteBandCount N : ℝ) + 1 ≤
          c * Real.log (N : ℝ) := hJ
      _ ≤ c * (Real.log (N : ℝ) + 1) :=
        mul_le_mul_of_nonneg_left (by linarith)
          (le_of_lt hc)
  have hLog' : (Real.log (N : ℝ) + 1) ^ 2 ≤
      Clog * (N : ℝ) ^ θ :=
    hLog N (by omega)
  have hSsquare :
      (S : ℝ) ^ 2 ≤ c ^ 2 * Clog * (N : ℝ) ^ θ := by
    have hpower :=
      pow_le_pow_left₀ (Nat.cast_nonneg S) hSlog 2
    calc
      (S : ℝ) ^ 2 ≤
          (c * (Real.log (N : ℝ) + 1)) ^ 2 := hpower
      _ = c ^ 2 * (Real.log (N : ℝ) + 1) ^ 2 := by ring
      _ ≤ c ^ 2 * (Clog * (N : ℝ) ^ θ) :=
        mul_le_mul_of_nonneg_left hLog' (sq_nonneg c)
      _ = c ^ 2 * Clog * (N : ℝ) ^ θ := by ring
  have hpow :
      ((N : ℝ) ^ θ) ^ 4 = (N : ℝ) ^ ε := by
    calc
      ((N : ℝ) ^ θ) ^ 4 =
          (N : ℝ) ^ (θ * 4) :=
        (Real.rpow_mul_natCast (Nat.cast_nonneg N) θ 4).symm
      _ = (N : ℝ) ^ ε := by congr 1; dsimp [θ]; ring
  have hS8 :
      (S : ℝ) ^ 8 ≤ (c ^ 2 * Clog) ^ 4 * (N : ℝ) ^ ε := by
    calc
      (S : ℝ) ^ 8 = ((S : ℝ) ^ 2) ^ 4 := by ring
      _ ≤ (c ^ 2 * Clog * (N : ℝ) ^ θ) ^ 4 :=
        pow_le_pow_left₀ (by positivity) hSsquare 4
      _ = (c ^ 2 * Clog) ^ 4 * ((N : ℝ) ^ θ) ^ 4 := by ring
      _ = (c ^ 2 * Clog) ^ 4 * (N : ℝ) ^ ε := by rw [hpow]
  simpa [Cscale] using hS8

/-- If the actual number of spectral cache queries is at most
\(C_q N^{3/10+\eta/2}\), then the dual-cache's complete schoolbook bit cost
is \(O(N^{3/10+\eta})\). The only scale input is the already-certified
\(S=\\lceil\\log_2N\\rceil+1\) schedule. -/
theorem highBandEtaSpectralDualCacheMultiQueryBitCost_rpow_envelope
    (η Cq : ℝ) (hη : 0 < η) (hCq : 0 ≤ Cq)
    (Cword Cwide B W : ℕ) :
    ∃ Ccache : ℝ, 0 ≤ Ccache ∧
      ∀ N Q M L J pArg p0 k q : ℕ,
        2 ≤ N →
        (Q : ℝ) ≤ Cq * (N : ℝ) ^ (3 / 10 + η / 2) →
        highBandEtaSpectralDualCacheMultiQueryBitCostTotal
          Q M L J pArg p0 k q
          (highBandEtaSpectralScaleParameter N) B Cword Cwide W →
        ((highBandEtaSpectralDualCacheMultiQueryBitCost
          Q M L J pArg p0 k q
          (highBandEtaSpectralScaleParameter N) Cword Cwide W : ℕ) : ℝ) ≤
          Ccache * (N : ℝ) ^ (3 / 10 + η) := by
  obtain ⟨Cscale, hCscale, hScale⟩ :=
    highBandEtaSpectralScaleParameter_pow8_rpow_envelope
      (η / 2) (by positivity)
  let K : ℕ :=
    Cword * W ^ 2 * (251 * B + 2006 * B ^ 2 + 182 * B) +
      1775000000 * Cwide + 66588480000 * Cword
  let Ccache : ℝ :=
    (K : ℝ) * (Cq + 1) * Cscale
  have hCcache : 0 ≤ Ccache := by
    dsimp [Ccache, K]
    positivity
  refine ⟨Ccache, hCcache, ?_⟩
  intro N Q M L J pArg p0 k q hN hQ hCost
  have hS : 1 ≤ highBandEtaSpectralScaleParameter N := by
    unfold highBandEtaSpectralScaleParameter
    omega
  have hpoly :=
    highBandEtaSpectralDualCacheMultiQueryBitCost_le_polylog
      Q M L J pArg p0 k q
      (highBandEtaSpectralScaleParameter N) B Cword Cwide W hS hCost
  have hpoly' :
      highBandEtaSpectralDualCacheMultiQueryBitCost
          Q M L J pArg p0 k q
          (highBandEtaSpectralScaleParameter N) Cword Cwide W ≤
        K * (Q + 1) * highBandEtaSpectralScaleParameter N ^ 8 := by
    unfold highBandEtaSpectralDualCacheMultiQueryBitCost
    exact hpoly
  have hNreal : 1 ≤ (N : ℝ) := by
    exact_mod_cast (show 1 ≤ N by omega)
  have hNpow : 1 ≤ (N : ℝ) ^ (3 / 10 + η / 2) :=
    Real.one_le_rpow hNreal (by positivity)
  have hQplus :
      ((Q + 1 : ℕ) : ℝ) ≤
        (Cq + 1) * (N : ℝ) ^ (3 / 10 + η / 2) := by
    calc
      ((Q + 1 : ℕ) : ℝ) = (Q : ℝ) + 1 := by norm_num
      _ ≤ Cq * (N : ℝ) ^ (3 / 10 + η / 2) + 1 :=
        add_le_add hQ le_rfl
      _ ≤ (Cq + 1) * (N : ℝ) ^ (3 / 10 + η / 2) := by
        nlinarith [hCq, hNpow]
  have hS8 := hScale N hN
  have hCacheReal :
      ((highBandEtaSpectralDualCacheMultiQueryBitCost
        Q M L J pArg p0 k q
        (highBandEtaSpectralScaleParameter N) Cword Cwide W : ℕ) : ℝ) ≤
        (K : ℝ) * (Q + 1 : ℕ) *
          (highBandEtaSpectralScaleParameter N : ℝ) ^ 8 := by
    exact_mod_cast hpoly'
  have hNpos : 0 < (N : ℝ) := lt_of_lt_of_le zero_lt_one hNreal
  have hcombine :
      (N : ℝ) ^ (3 / 10 + η / 2) *
          (N : ℝ) ^ (η / 2) =
        (N : ℝ) ^ (3 / 10 + η) := by
    rw [← Real.rpow_add hNpos]
    congr 1
    ring
  have hCacheBound :
      ((highBandEtaSpectralDualCacheMultiQueryBitCost
        Q M L J pArg p0 k q
        (highBandEtaSpectralScaleParameter N) Cword Cwide W : ℕ) : ℝ) ≤
        Ccache * (N : ℝ) ^ (3 / 10 + η) := by
    calc
      _ ≤ (K : ℝ) * (Q + 1 : ℕ) *
          (highBandEtaSpectralScaleParameter N : ℝ) ^ 8 :=
        hCacheReal
      _ ≤ (K : ℝ) *
            ((Cq + 1) * (N : ℝ) ^ (3 / 10 + η / 2)) *
            (Cscale * (N : ℝ) ^ (η / 2)) := by
        have hproduct :=
          mul_le_mul hQplus hS8 (by positivity) (by positivity)
        have hK : 0 ≤ (K : ℝ) := by positivity
        calc
          (K : ℝ) * (Q + 1 : ℕ) *
              (highBandEtaSpectralScaleParameter N : ℝ) ^ 8
            = (K : ℝ) *
                (((Q + 1 : ℕ) : ℝ) *
                  (highBandEtaSpectralScaleParameter N : ℝ) ^ 8) := by ring
          _ ≤ (K : ℝ) *
                (((Cq + 1) * (N : ℝ) ^ (3 / 10 + η / 2)) *
                  (Cscale * (N : ℝ) ^ (η / 2))) :=
              mul_le_mul_of_nonneg_left hproduct hK
          _ = _ := by ring
      _ = Ccache * (N : ℝ) ^ (3 / 10 + η) := by
        dsimp [Ccache]
        calc
          (K : ℝ) * ((Cq + 1) * (N : ℝ) ^ (3 / 10 + η / 2)) *
              (Cscale * (N : ℝ) ^ (η / 2))
            = (K : ℝ) * (Cq + 1) * Cscale *
                ((N : ℝ) ^ (3 / 10 + η / 2) * (N : ℝ) ^ (η / 2)) := by ring
          _ = _ := by rw [hcombine]
  exact hCacheBound




set_option maxHeartbeats 1600000 in
/-- Final high-mode certificate with one total bit-time envelope. For every
positive slack eta, it returns the exact Bernoulli/spline plus large-column
spectral decomposition, the explicit error, the genuine repeated-factor
TM2 witness, and a combined factorization-plus-cached-evaluator cost
\(O(N^{3/10+\eta})\). The sole algorithmic premise is the external
single-call subexponential Nat.minFac contract. -/
theorem highBand_splineBernS_and_spectral_large_column_total_bit_time_certificate
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (η : ℝ) (hη : 0 < η) (Cword Cwide : ℕ) :
    ∃ C_time C_machine C_work C_cache C_total N₀ : ℝ,
      0 ≤ C_time ∧ 0 ≤ C_machine ∧ 0 ≤ C_work ∧
      0 ≤ C_cache ∧ 0 ≤ C_total ∧ 2 ≤ N₀ ∧
      (∀ m : ℕ, 0 < m →
        ∃ final : Turing.TM2.Cfg
            (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M)
            (QuotientLiftGlobalState M),
          ∃ totalSteps : ℕ,
            Nonempty (Turing.TM2OutputsInTime
              (highBandMinFacQuotientFinTM2 M)
              (highBandMinFacQuotientInput M m)
              (some (final.stk (factorAccumulator M))) totalSteps)
            ∧ quotientFactorAccumulatorDecode M
                (final.stk (factorAccumulator M)) =
                  some (quotientMinFacFactorSequence m)
            ∧ (quotientMinFacFactorSequence m).prod = m
            ∧ (totalSteps : ℝ) ≤ C_time * (m : ℝ) ^ (η / 6)) ∧
      ∀ N Y A : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        1 ≤ Y →
        Y ^ 30 ≤ N ^ 11 →
        1 ≤ A → A ≤ Y →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        ∃ error : ℝ,
          highBandSmallColumnMiddlePrefix N (A - 1)
              (⌊H * (2 : ℝ) ^ highBandFiniteBandCount N⌋₊) H +
            highBandAllColumnFullBands N Y H =
          (-2 * Real.pi ^ 2) *
              (splineBernS 0 1 N (A - 1) : ℝ) +
            (∑ j ∈ Finset.range (highBandFiniteBandCount N),
              ∑ p ∈ (highBandBandInteriorPairSet N Y
                  (9 * (Real.log (N : ℝ)) ^ 2) H
                  (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
                highBandPairKernelApproxContribution (N : ℝ)
                  (H * (2 : ℝ) ^ (j + 1)) p
                  (highBandEtaSpectralKernelFloorGridValue N)) +
            error
          ∧ |error| ≤
              2 / (N : ℝ) +
                ((A - 1 : ℕ) : ℝ) ^ 2 /
                  (⌊H * (2 : ℝ) ^ highBandFiniteBandCount N⌋₊ : ℝ) +
                ((A - 1 : ℕ) : ℝ) ^ 2 *
                  (2 / (H * (2 : ℝ) ^ highBandFiniteBandCount N)) ∧
          highBandFactorizationWork N Y (highBandFiniteBandCount N)
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (fun m =>
              C_machine * (m : ℝ) ^ (η / 6) +
                highBandDivisorGenerationBitCostUpperBound m) ≤
            C_work * (N : ℝ) ^ (3 / 10 + η / 2) ∧
          highBandFactorizationWork N Y (highBandFiniteBandCount N)
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (fun m =>
              C_machine * (m : ℝ) ^ (η / 6) +
                highBandDivisorGenerationBitCostUpperBound m) +
          ((highBandEtaSpectralDualCacheMultiQueryBitCost
            (highBandFiniteBandCount N *
              (highBandFactorizationPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H).card)
            (highBandEtaSpectralGridSize N)
            (highBandEtaSpectralPrimitiveCutoff N)
            (highBandKernelDyadicNodeCount (N : ℝ))
            (highBandEtaSpectralArgumentBits N)
            (highBandEtaSpectralPiBits N)
            (highBandEtaSpectralRangeBits N)
            (highBandEtaSpectralOutputBits N)
            (highBandEtaSpectralScaleParameter N)
            Cword Cwide highBandEtaSpectralWordWidthConstant : ℕ) : ℝ) ≤
            C_total * (N : ℝ) ^ (3 / 10 + η) := by
  have hηhalf : 0 < η / 2 := by positivity
  obtain ⟨C_time, C_machine, C_work, N₀, hC_time, hC_machine,
      hC_work, hN₀, hTimed, hFull⟩ :=
    highBand_splineBernS_and_spectral_large_column_bit_cost_certificate
      M hTime (η / 2) hηhalf Cword Cwide
  obtain ⟨C_cache, hC_cache, hCacheEnvelope⟩ :=
    highBandEtaSpectralDualCacheMultiQueryBitCost_rpow_envelope
      η C_work hη hC_work Cword Cwide
      highBandEtaSpectralDimensionConstant
      highBandEtaSpectralWordWidthConstant
  let C_total : ℝ := C_work + C_cache
  have hC_total : 0 ≤ C_total := by
    dsimp [C_total]
    exact add_nonneg hC_work hC_cache
  refine ⟨C_time, C_machine, C_work, C_cache, C_total, N₀,
    hC_time, hC_machine, hC_work, hC_cache, hC_total, hN₀,
    hTimed, ?_⟩
  intro N Y A H hN hY hYpow hA hAY hH
  obtain ⟨error, hIdentity, hError, hWork, hQueryCount, hCache⟩ :=
    hFull N Y A H hN hY hYpow hA hAY hH
  have hN2 : 2 ≤ N := by
    exact_mod_cast (show (2 : ℝ) ≤ (N : ℝ) from le_trans hN₀ hN)
  have hQbound :
      ((highBandFiniteBandCount N *
          (highBandFactorizationPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℕ) : ℝ) ≤
        C_work * (N : ℝ) ^ (3 / 10 + η / 2) :=
    hQueryCount.trans hWork
  have hCacheBound :=
    hCacheEnvelope N
      (highBandFiniteBandCount N *
        (highBandFactorizationPairSet N Y
          (9 * (Real.log (N : ℝ)) ^ 2) H).card)
      (highBandEtaSpectralGridSize N)
      (highBandEtaSpectralPrimitiveCutoff N)
      (highBandKernelDyadicNodeCount (N : ℝ))
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N)
      (highBandEtaSpectralOutputBits N)
      hN2 hQbound hCache
  have hNreal : 1 ≤ (N : ℝ) := by
    exact_mod_cast (show 1 ≤ N by omega)
  have hNpos : 0 < (N : ℝ) := lt_of_lt_of_le zero_lt_one hNreal
  have hηpow : 1 ≤ (N : ℝ) ^ (η / 2) :=
    Real.one_le_rpow hNreal (by positivity)
  have hRpow :
      (N : ℝ) ^ (3 / 10 + η / 2) ≤
        (N : ℝ) ^ (3 / 10 + η) := by
    have heq :
        (N : ℝ) ^ (3 / 10 + η) =
          (N : ℝ) ^ (3 / 10 + η / 2) *
            (N : ℝ) ^ (η / 2) := by
      rw [← Real.rpow_add hNpos]
      congr 1
      ring
    rw [heq]
    calc
      (N : ℝ) ^ (3 / 10 + η / 2) =
          (N : ℝ) ^ (3 / 10 + η / 2) * 1 := by ring
      _ ≤ (N : ℝ) ^ (3 / 10 + η / 2) *
          (N : ℝ) ^ (η / 2) :=
        mul_le_mul_of_nonneg_left hηpow (by positivity)
  have hWorkFinal :
      highBandFactorizationWork N Y (highBandFiniteBandCount N)
        (9 * (Real.log (N : ℝ)) ^ 2) H
        (fun m =>
          C_machine * (m : ℝ) ^ (η / 6) +
            highBandDivisorGenerationBitCostUpperBound m) ≤
        C_work * (N : ℝ) ^ (3 / 10 + η) :=
    hWork.trans
      (mul_le_mul_of_nonneg_left hRpow hC_work)
  have hTotalBound :
      highBandFactorizationWork N Y (highBandFiniteBandCount N)
        (9 * (Real.log (N : ℝ)) ^ 2) H
        (fun m =>
          C_machine * (m : ℝ) ^ (η / 6) +
            highBandDivisorGenerationBitCostUpperBound m) +
      ((highBandEtaSpectralDualCacheMultiQueryBitCost
        (highBandFiniteBandCount N *
          (highBandFactorizationPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H).card)
        (highBandEtaSpectralGridSize N)
        (highBandEtaSpectralPrimitiveCutoff N)
        (highBandKernelDyadicNodeCount (N : ℝ))
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralScaleParameter N)
        Cword Cwide highBandEtaSpectralWordWidthConstant : ℕ) : ℝ) ≤
        C_total * (N : ℝ) ^ (3 / 10 + η) := by
    calc
      _ ≤ C_work * (N : ℝ) ^ (3 / 10 + η) +
          C_cache * (N : ℝ) ^ (3 / 10 + η) :=
        add_le_add hWorkFinal hCacheBound
      _ = C_total * (N : ℝ) ^ (3 / 10 + η) := by
        dsimp [C_total]
        ring
  exact ⟨error, hIdentity, hError, hWork, hTotalBound⟩

end ThreeTen
end DirichletDivisor
