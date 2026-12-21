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
  let ell : ℕ := highBandEtaSpectralLogBits N
  let S : ℕ := ell + 1
  let K : ℕ :=
    highBandEtaSpectralFixedPointCutoffThreshold +
      highBandEtaSpectralAliasCutoff + 2 ^ 20 + 1
  let B : ℕ := highBandEtaSpectralDimensionConstant
  have hell : 1 ≤ ell := by
    dsimp [ell]
    exact Nat.clog_pos Nat.one_lt_two hN
  have hS : 1 ≤ S := by dsimp [S]; omega
  have hS2 : 1 ≤ S ^ 2 := Nat.one_le_pow 2 hS
  have hNpos : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast (show 0 < N by omega)
  have hN1 : (1 : ℝ) ≤ (N : ℝ) := by
    exact_mod_cast (show 1 ≤ N by omega)
  have hNatPow : N ≤ 2 ^ ell := by
    dsimp [ell, highBandEtaSpectralLogBits]
    exact Nat.le_pow_clog Nat.one_lt_two N
  have hNatPowReal : (N : ℝ) ≤ (2 : ℝ) ^ ell := by
    exact_mod_cast hNatPow
  have hlog : Real.log (N : ℝ) ≤ (ell : ℝ) := by
    have h := Real.log_le_log hNpos hNatPowReal
    rw [Real.log_pow] at h
    have hlogTwo : Real.log (2 : ℝ) ≤ 1 := by
      have h' := Real.log_two_lt_d9
      linarith
    calc
      Real.log (N : ℝ) ≤ (ell : ℝ) * Real.log 2 := h
      _ ≤ (ell : ℝ) * 1 :=
        mul_le_mul_of_nonneg_left hlogTwo (Nat.cast_nonneg ell)
      _ = (ell : ℝ) := by ring
  have hlog0 : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg hN1
  have hlogSq : (Real.log (N : ℝ)) ^ 2 ≤ (ell : ℝ) ^ 2 := by
    exact pow_le_pow_left₀ hlog0 hlog 2
  have hell0 : (0 : ℝ) ≤ (ell : ℝ) := Nat.cast_nonneg ell
  have hellS : (ell : ℝ) ≤ (S : ℝ) := by
    dsimp [S]
    push_cast
    linarith
  have hSsq : (ell : ℝ) ^ 2 ≤ (S : ℝ) ^ 2 := pow_le_pow_left₀ hell0 hellS 2
  have hS2R : (1 : ℝ) ≤ (S : ℝ) ^ 2 := by exact_mod_cast hS2
  have hlog100 :
      Real.log ((N : ℝ) ^ 100) = 100 * Real.log (N : ℝ) := by
    rw [Real.log_pow]
    norm_num
  have hceilReal :
      (Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) : ℝ) <
        90000 * (S : ℝ) ^ 2 + 1 := by
    calc
      (Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) : ℝ)
          < 9 * (Real.log ((N : ℝ) ^ 100)) ^ 2 + 1 :=
        Nat.ceil_lt_add_one (by positivity)
      _ = 90000 * (Real.log (N : ℝ)) ^ 2 + 1 := by
        rw [hlog100]
        ring
      _ ≤ 90000 * (ell : ℝ) ^ 2 + 1 := by
        linarith [hlogSq]
      _ ≤ 90000 * (S : ℝ) ^ 2 + 1 := by
        linarith [hSsq]
  have hceilNat :
      Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) ≤ 90000 * S ^ 2 := by
    have hcast :
        (Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) : ℝ) <
          ((90000 * S ^ 2 + 1 : ℕ) : ℝ) := by
      push_cast
      exact hceilReal
    have hnat :
        Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) <
          90000 * S ^ 2 + 1 := by
      exact_mod_cast hcast
    omega
  have hL :
      highBandEtaSpectralPrimitiveCutoff N ≤
        highBandEtaSpectralFixedPointCutoffThreshold + 90000 * S ^ 2 := by
    unfold highBandEtaSpectralPrimitiveCutoff
    omega
  have hAlias :
      highBandEtaSpectralAliasGap N ≤ 2 ^ 20 + 90000 * S ^ 2 := by
    unfold highBandEtaSpectralAliasGap
    omega
  have hTarget :
      highBandEtaSpectralGridTarget N ≤ K + 180000 * S ^ 2 := by
    unfold highBandEtaSpectralGridTarget K
    omega
  have hTargetOne : 1 < highBandEtaSpectralGridTarget N := by
    unfold highBandEtaSpectralGridTarget highBandEtaSpectralAliasGap
    omega
  have hGridLt :
      highBandEtaSpectralGridSize N <
        4 * highBandEtaSpectralGridTarget N :=
    highBandEtaSpectralGridSize_lt_four_target N hTargetOne
  have hGrid :
      highBandEtaSpectralGridSize N ≤ 4 * K + 720000 * S ^ 2 := by
    calc
      highBandEtaSpectralGridSize N
          < 4 * highBandEtaSpectralGridTarget N := hGridLt
      _ ≤ 4 * (K + 180000 * S ^ 2) :=
        Nat.mul_le_mul_left 4 hTarget
      _ = 4 * K + 720000 * S ^ 2 := by omega
  have hB_L :
      highBandEtaSpectralFixedPointCutoffThreshold + 90000 ≤ B := by
    dsimp [B, highBandEtaSpectralDimensionConstant]
    exact Nat.le_max_left _ _
  have hB_grid : 4 * K + 720000 ≤ B := by
    dsimp [B, highBandEtaSpectralDimensionConstant]
    exact le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)
  have hB_nodes : 257 ≤ B := by
    dsimp [B, highBandEtaSpectralDimensionConstant]
    exact le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)
  have hLscaled :
      highBandEtaSpectralPrimitiveCutoff N ≤ B * S ^ 2 := by
    calc
      highBandEtaSpectralPrimitiveCutoff N
          ≤ highBandEtaSpectralFixedPointCutoffThreshold + 90000 * S ^ 2 := hL
      _ ≤ (highBandEtaSpectralFixedPointCutoffThreshold + 90000) * S ^ 2 := by
        calc
          highBandEtaSpectralFixedPointCutoffThreshold + 90000 * S ^ 2
              ≤ highBandEtaSpectralFixedPointCutoffThreshold * S ^ 2 +
                  90000 * S ^ 2 :=
                Nat.add_le_add_right
                  (Nat.mul_le_mul_left
                    highBandEtaSpectralFixedPointCutoffThreshold hS2)
                  (90000 * S ^ 2)
          _ = (highBandEtaSpectralFixedPointCutoffThreshold + 90000) *
                S ^ 2 := by ring
      _ ≤ B * S ^ 2 := Nat.mul_le_mul_right (S ^ 2) hB_L
  have hGridScaled :
      highBandEtaSpectralGridSize N ≤ B * S ^ 2 := by
    calc
      highBandEtaSpectralGridSize N ≤ 4 * K + 720000 * S ^ 2 := hGrid
      _ ≤ (4 * K + 720000) * S ^ 2 := by
        calc
          4 * K + 720000 * S ^ 2
              ≤ 4 * K * S ^ 2 + 720000 * S ^ 2 :=
                Nat.add_le_add_right (Nat.mul_le_mul_left (4 * K) hS2)
                  (720000 * S ^ 2)
          _ = (4 * K + 720000) * S ^ 2 := by ring
      _ ≤ B * S ^ 2 := Nat.mul_le_mul_right (S ^ 2) hB_grid
  have hJreal :
      (highBandKernelDyadicNodeCount (N : ℝ) : ℝ) <
        257 * (S : ℝ) ^ 2 := by
    calc
      (highBandKernelDyadicNodeCount (N : ℝ) : ℝ)
          < 256 * (Real.log (N : ℝ)) ^ 2 + 1 :=
        highBandKernelDyadicNodeCount_upper (N : ℝ)
      _ ≤ 256 * (ell : ℝ) ^ 2 + 1 := by
        linarith [hlogSq]
      _ ≤ 257 * (S : ℝ) ^ 2 := by
        linarith [hSsq, hS2R]
  have hJnat :
      highBandKernelDyadicNodeCount (N : ℝ) ≤ 257 * S ^ 2 := by
    exact_mod_cast hJreal.le
  have hJscaled :
      highBandKernelDyadicNodeCount (N : ℝ) ≤ B * S ^ 2 :=
    le_trans hJnat (Nat.mul_le_mul_right (S ^ 2) hB_nodes)
  refine ⟨?_, ?_, ?_⟩
  · exact hLscaled
  · exact hGridScaled
  · exact hJscaled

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
