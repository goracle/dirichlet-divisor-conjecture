module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostPrimitive

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- One extra logarithmic bit absorbs the small additive constants in the
fixed-point precision schedule. -/
def highBandEtaSpectralScaleParameter (N : ℕ) : ℕ :=
  highBandEtaSpectralLogBits N + 1

/-- Absolute dimension constant for all three high-mode tables. It contains
only the fixed analytic thresholds and fixed alias cutoff; it is independent
of N. -/
noncomputable def highBandEtaSpectralDimensionConstant : ℕ :=
  let K :=
    highBandEtaSpectralFixedPointCutoffThreshold +
      highBandEtaSpectralAliasCutoff + 2 ^ 20 + 1
  max
    (highBandEtaSpectralFixedPointCutoffThreshold + 90000)
    (max (4 * K + 720000) 257)

/-- `log N ≤ ℓ` where `ℓ = ⌈log₂ N⌉`. -/
theorem highBandEtaSpectral_log_le_logBits (N : ℕ) (hN : 2 ≤ N) :
    Real.log (N : ℝ) ≤ (highBandEtaSpectralLogBits N : ℝ) := by
  have hNpos : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast (show 0 < N by omega)
  have hNatPow : N ≤ 2 ^ highBandEtaSpectralLogBits N := by
    unfold highBandEtaSpectralLogBits
    exact Nat.le_pow_clog Nat.one_lt_two N
  have hNatPowReal : (N : ℝ) ≤ (2 : ℝ) ^ highBandEtaSpectralLogBits N := by
    exact_mod_cast hNatPow
  have h := Real.log_le_log hNpos hNatPowReal
  rw [Real.log_pow] at h
  have hlogTwo : Real.log (2 : ℝ) ≤ 1 := by
    have h' := Real.log_two_lt_d9
    linarith
  calc
    Real.log (N : ℝ) ≤ (highBandEtaSpectralLogBits N : ℝ) * Real.log 2 := h
    _ ≤ (highBandEtaSpectralLogBits N : ℝ) * 1 :=
      mul_le_mul_of_nonneg_left hlogTwo (Nat.cast_nonneg _)
    _ = (highBandEtaSpectralLogBits N : ℝ) := by ring

/-- `(log N)^2 ≤ (ℓ + 1)^2`. -/
theorem highBandEtaSpectral_log_sq_le_scale (N : ℕ) (hN : 2 ≤ N) :
    (Real.log (N : ℝ)) ^ 2 ≤ ((highBandEtaSpectralScaleParameter N : ℕ) : ℝ) ^ 2 := by
  have hN1 : (1 : ℝ) ≤ (N : ℝ) := by
    exact_mod_cast (show 1 ≤ N by omega)
  have h0 : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg hN1
  have h1 := highBandEtaSpectral_log_le_logBits N hN
  have h2 : (highBandEtaSpectralLogBits N : ℝ) ≤
      ((highBandEtaSpectralScaleParameter N : ℕ) : ℝ) := by
    unfold highBandEtaSpectralScaleParameter
    push_cast
    linarith
  exact pow_le_pow_left₀ h0 (h1.trans h2) 2

/-- The logarithmic-square cutoff is at most `90000 S²`. -/
theorem highBandEtaSpectral_ceilLog_le_scale (N : ℕ) (hN : 2 ≤ N) :
    Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) ≤
      90000 * highBandEtaSpectralScaleParameter N ^ 2 := by
  have hsq := highBandEtaSpectral_log_sq_le_scale N hN
  have hlog100 :
      Real.log ((N : ℝ) ^ 100) = 100 * Real.log (N : ℝ) := by
    rw [Real.log_pow]
    norm_num
  have hreal :
      (Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) : ℝ) <
        ((90000 * highBandEtaSpectralScaleParameter N ^ 2 + 1 : ℕ) : ℝ) := by
    calc
      (Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) : ℝ)
          < 9 * (Real.log ((N : ℝ) ^ 100)) ^ 2 + 1 :=
        Nat.ceil_lt_add_one (by positivity)
      _ = 90000 * (Real.log (N : ℝ)) ^ 2 + 1 := by
        rw [hlog100]
        ring
      _ ≤ 90000 * ((highBandEtaSpectralScaleParameter N : ℕ) : ℝ) ^ 2 + 1 := by
        linarith [hsq]
      _ = ((90000 * highBandEtaSpectralScaleParameter N ^ 2 + 1 : ℕ) : ℝ) := by
        push_cast
        ring
  have hnat : Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) <
      90000 * highBandEtaSpectralScaleParameter N ^ 2 + 1 := by
    exact_mod_cast hreal
  exact Nat.lt_succ_iff.mp hnat

/-- The dyadic node count is at most `257 S²`. -/
theorem highBandEtaSpectral_nodeCount_le_scale (N : ℕ) (hN : 2 ≤ N) :
    highBandKernelDyadicNodeCount (N : ℝ) ≤
      257 * highBandEtaSpectralScaleParameter N ^ 2 := by
  have hsq := highBandEtaSpectral_log_sq_le_scale N hN
  have hS1 : 1 ≤ highBandEtaSpectralScaleParameter N ^ 2 :=
    Nat.one_le_pow 2 _ (by unfold highBandEtaSpectralScaleParameter; omega)
  have hS1R : (1 : ℝ) ≤ ((highBandEtaSpectralScaleParameter N : ℕ) : ℝ) ^ 2 := by
    exact_mod_cast hS1
  have hreal : (highBandKernelDyadicNodeCount (N : ℝ) : ℝ) <
      ((257 * highBandEtaSpectralScaleParameter N ^ 2 + 1 : ℕ) : ℝ) := by
    calc
      (highBandKernelDyadicNodeCount (N : ℝ) : ℝ)
          < 256 * (Real.log (N : ℝ)) ^ 2 + 1 :=
        highBandKernelDyadicNodeCount_upper (N : ℝ)
      _ ≤ 256 * ((highBandEtaSpectralScaleParameter N : ℕ) : ℝ) ^ 2 + 1 := by
        linarith [hsq]
      _ ≤ ((257 * highBandEtaSpectralScaleParameter N ^ 2 + 1 : ℕ) : ℝ) := by
        push_cast
        linarith [hS1R]
  have hnat : highBandKernelDyadicNodeCount (N : ℝ) <
      257 * highBandEtaSpectralScaleParameter N ^ 2 + 1 := by
    exact_mod_cast hreal
  exact Nat.lt_succ_iff.mp hnat

/-- The selected primitive cutoff, spectral DFT grid and outer trapezoid
node count are all bounded by one absolute constant times
(log_2 N + 1)^2. -/
theorem highBandEtaSpectralScheduleDimensionBounds
    (N : ℕ) (hN : 2 ≤ N) :
    highBandEtaSpectralPrimitiveCutoff N ≤
        highBandEtaSpectralDimensionConstant *
          highBandEtaSpectralScaleParameter N ^ 2 ∧
    highBandEtaSpectralGridSize N ≤
        highBandEtaSpectralDimensionConstant *
          highBandEtaSpectralScaleParameter N ^ 2 ∧
    highBandKernelDyadicNodeCount (N : ℝ) ≤
        highBandEtaSpectralDimensionConstant *
          highBandEtaSpectralScaleParameter N ^ 2 := by
  have hS : 1 ≤ highBandEtaSpectralScaleParameter N := by
    unfold highBandEtaSpectralScaleParameter
    omega
  have hceil := highBandEtaSpectral_ceilLog_le_scale N hN
  have hnodes := highBandEtaSpectral_nodeCount_le_scale N hN
  generalize highBandEtaSpectralScaleParameter N = S at hS hceil hnodes ⊢
  have hS2 : 1 ≤ S ^ 2 := Nat.one_le_pow 2 S hS
  have hS2' : 0 < S ^ 2 := hS2
  have hL :
      highBandEtaSpectralPrimitiveCutoff N ≤
        highBandEtaSpectralFixedPointCutoffThreshold + 90000 * S ^ 2 := by
    unfold highBandEtaSpectralPrimitiveCutoff
    exact max_le (Nat.le_add_right _ _) (hceil.trans (Nat.le_add_left _ _))
  have hAlias :
      highBandEtaSpectralAliasGap N ≤ 2 ^ 20 + 90000 * S ^ 2 := by
    unfold highBandEtaSpectralAliasGap
    exact Nat.add_le_add_left hceil _
  have hmax :
      max highBandEtaSpectralAliasCutoff (highBandEtaSpectralAliasGap N) ≤
        highBandEtaSpectralAliasCutoff + (2 ^ 20 + 90000 * S ^ 2) :=
    max_le (Nat.le_add_right _ _) (hAlias.trans (Nat.le_add_left _ _))
  have hTarget :
      highBandEtaSpectralGridTarget N ≤
        (highBandEtaSpectralFixedPointCutoffThreshold +
          highBandEtaSpectralAliasCutoff + 2 ^ 20 + 1) + 180000 * S ^ 2 := by
    unfold highBandEtaSpectralGridTarget
    calc
      _ ≤ (highBandEtaSpectralFixedPointCutoffThreshold + 90000 * S ^ 2) + 1 +
            (highBandEtaSpectralAliasCutoff + (2 ^ 20 + 90000 * S ^ 2)) :=
        Nat.add_le_add (Nat.add_le_add_right hL 1) hmax
      _ = _ := by ring
  have hTargetOne : 1 < highBandEtaSpectralGridTarget N := by
    unfold highBandEtaSpectralGridTarget
    have h1 : 2 ^ 20 ≤ highBandEtaSpectralAliasGap N := by
      unfold highBandEtaSpectralAliasGap
      exact Nat.le_add_right _ _
    calc
      1 < 2 ^ 20 := by norm_num
      _ ≤ highBandEtaSpectralAliasGap N := h1
      _ ≤ max highBandEtaSpectralAliasCutoff (highBandEtaSpectralAliasGap N) :=
        le_max_right _ _
      _ ≤ _ := Nat.le_add_left _ _
  have hGridLt :=
    highBandEtaSpectralGridSize_lt_four_target N hTargetOne
  have hB_L :
      highBandEtaSpectralFixedPointCutoffThreshold + 90000 ≤
        highBandEtaSpectralDimensionConstant := by
    dsimp only [highBandEtaSpectralDimensionConstant]
    exact le_max_left _ _
  have hB_grid :
      4 * (highBandEtaSpectralFixedPointCutoffThreshold +
          highBandEtaSpectralAliasCutoff + 2 ^ 20 + 1) + 720000 ≤
        highBandEtaSpectralDimensionConstant := by
    dsimp only [highBandEtaSpectralDimensionConstant]
    exact le_trans (le_max_left _ _) (le_max_right _ _)
  have hB_nodes : 257 ≤ highBandEtaSpectralDimensionConstant := by
    dsimp only [highBandEtaSpectralDimensionConstant]
    exact le_trans (le_max_right _ _) (le_max_right _ _)
  generalize highBandEtaSpectralFixedPointCutoffThreshold +
    highBandEtaSpectralAliasCutoff + 2 ^ 20 + 1 = K at hTarget hB_grid
  have hGrid :
      highBandEtaSpectralGridSize N ≤ 4 * K + 720000 * S ^ 2 :=
    calc
      highBandEtaSpectralGridSize N
          ≤ 4 * highBandEtaSpectralGridTarget N := hGridLt.le
      _ ≤ 4 * (K + 180000 * S ^ 2) := Nat.mul_le_mul_left 4 hTarget
      _ = 4 * K + 720000 * S ^ 2 := by ring
  have hLscaled :
      highBandEtaSpectralPrimitiveCutoff N ≤
        highBandEtaSpectralDimensionConstant * S ^ 2 := by
    calc
      highBandEtaSpectralPrimitiveCutoff N
          ≤ highBandEtaSpectralFixedPointCutoffThreshold + 90000 * S ^ 2 := hL
      _ ≤ highBandEtaSpectralFixedPointCutoffThreshold * S ^ 2 + 90000 * S ^ 2 :=
        Nat.add_le_add_right
          (Nat.le_mul_of_pos_right _ hS2') _
      _ = (highBandEtaSpectralFixedPointCutoffThreshold + 90000) * S ^ 2 := by ring
      _ ≤ highBandEtaSpectralDimensionConstant * S ^ 2 :=
        Nat.mul_le_mul_right _ hB_L
  have hGridScaled :
      highBandEtaSpectralGridSize N ≤
        highBandEtaSpectralDimensionConstant * S ^ 2 := by
    calc
      highBandEtaSpectralGridSize N ≤ 4 * K + 720000 * S ^ 2 := hGrid
      _ ≤ 4 * K * S ^ 2 + 720000 * S ^ 2 :=
        Nat.add_le_add_right (Nat.le_mul_of_pos_right _ hS2') _
      _ = (4 * K + 720000) * S ^ 2 := by ring
      _ ≤ highBandEtaSpectralDimensionConstant * S ^ 2 :=
        Nat.mul_le_mul_right _ hB_grid
  exact ⟨hLscaled, hGridScaled, hnodes.trans (Nat.mul_le_mul_right _ hB_nodes)⟩

/-- The actual precision schedule is linear in the logarithmic scale:
argument bits 10s, pi bits 36s, range bits at most 28s, output bits at
most 66s. -/
theorem highBandEtaSpectralSchedulePrecisionBounds
    (N : ℕ) :
    highBandEtaSpectralArgumentBits N ≤
        10 * highBandEtaSpectralScaleParameter N ∧
    highBandEtaSpectralPiBits N ≤
        36 * highBandEtaSpectralScaleParameter N ∧
    highBandEtaSpectralRangeBits N ≤
        28 * highBandEtaSpectralScaleParameter N ∧
    highBandEtaSpectralOutputBits N ≤
        66 * highBandEtaSpectralScaleParameter N := by
  dsimp [highBandEtaSpectralArgumentBits, highBandEtaSpectralPiBits,
    highBandEtaSpectralRangeBits, highBandEtaSpectralOutputBits,
    highBandEtaSpectralScaleParameter, highBandEtaSpectralLogBits]
  omega


end ThreeTen
end DirichletDivisor
