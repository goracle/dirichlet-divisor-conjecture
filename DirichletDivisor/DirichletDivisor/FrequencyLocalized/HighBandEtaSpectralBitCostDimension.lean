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
        (by
          unfold highBandKernelDyadicNodeCount
          exact Nat.ceil_lt_add_one (by positivity))
      _ ≤ 256 * ((highBandEtaSpectralScaleParameter N : ℕ) : ℝ) ^ 2 + 1 := by
        linarith [hsq]
      _ ≤ ((257 * highBandEtaSpectralScaleParameter N ^ 2 + 1 : ℕ) : ℝ) := by
        push_cast
        linarith [hS1R]
  have hnat : highBandKernelDyadicNodeCount (N : ℝ) <
      257 * highBandEtaSpectralScaleParameter N ^ 2 + 1 := by
    exact_mod_cast hreal
  exact Nat.lt_succ_iff.mp hnat

/-- Pure arithmetic for the cutoff scaling. -/
theorem highBandEtaSpectral_dim_arith_L {T c S B : ℕ} (hS : 0 < S ^ 2)
    (hL : c ≤ T + 90000 * S ^ 2) (hB : T + 90000 ≤ B) :
    c ≤ B * S ^ 2 := by
  calc
    c ≤ T + 90000 * S ^ 2 := hL
    _ ≤ T * S ^ 2 + 90000 * S ^ 2 :=
      Nat.add_le_add_right (Nat.le_mul_of_pos_right _ hS) _
    _ = (T + 90000) * S ^ 2 := by ring
    _ ≤ B * S ^ 2 := Nat.mul_le_mul_right _ hB

/-- Pure arithmetic for the grid scaling. -/
theorem highBandEtaSpectral_dim_arith_grid {G Gt K S B : ℕ} (hS : 0 < S ^ 2)
    (hG : G ≤ 4 * Gt) (hT : Gt ≤ K + 180000 * S ^ 2)
    (hB : 4 * K + 720000 ≤ B) : G ≤ B * S ^ 2 := by
  calc
    G ≤ 4 * Gt := hG
    _ ≤ 4 * (K + 180000 * S ^ 2) := Nat.mul_le_mul_left 4 hT
    _ = 4 * K + 720000 * S ^ 2 := by ring
    _ ≤ 4 * K * S ^ 2 + 720000 * S ^ 2 :=
      Nat.add_le_add_right (Nat.le_mul_of_pos_right _ hS) _
    _ = (4 * K + 720000) * S ^ 2 := by ring
    _ ≤ B * S ^ 2 := Nat.mul_le_mul_right _ hB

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
  have hLscaled :
      highBandEtaSpectralPrimitiveCutoff N ≤
        highBandEtaSpectralDimensionConstant * S ^ 2 :=
    highBandEtaSpectral_dim_arith_L hS2' hL hB_L
  have hGridScaled :
      highBandEtaSpectralGridSize N ≤
        highBandEtaSpectralDimensionConstant * S ^ 2 :=
    highBandEtaSpectral_dim_arith_grid hS2' hGridLt.le hTarget hB_grid
  exact ⟨hLscaled, hGridScaled, hnodes.trans (Nat.mul_le_mul_right _ hB_nodes)⟩

/-- Absolute coefficient for the actual signed-word width. It is
independent of N; the scale dependence is supplied by the theorem below. -/
noncomputable def highBandEtaSpectralWordWidthConstant : ℕ :=
  Nat.clog 2
    (1855 + 19794 * highBandEtaSpectralDimensionConstant) + 69

/-- The elementary inequality S≤2^S, kept explicit for the conversion
from a quadratic table-size bound to a logarithmic bit-width bound. -/
theorem highBandEtaSpectral_scale_le_two_pow (S : ℕ) :
    S ≤ 2 ^ S := by
  induction S with
  | zero => simp
  | succ S ih =>
      have hpow : 1 ≤ 2 ^ S := Nat.one_le_two_pow
      calc
        S + 1 ≤ 2 ^ S + 1 := Nat.add_le_add_right ih 1
        _ ≤ 2 ^ S + 2 ^ S := Nat.add_le_add_left hpow _
        _ = 2 ^ (S + 1) := by
          rw [pow_succ]
          omega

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

/-- The support-clamped primitive's stored real and imaginary integer
coordinates both fit in W·S signed bits for one absolute W and
S=⌈log₂N⌉+1. This is the first end-to-end use of the coordinate-derived
width ledger in the schoolbook bit-cost interface. -/
theorem highBandEtaSpectralPrimitiveWordWidth_eventually :
    ∃ N₀ : ℕ, 1024 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        ∀ num den : ℤ, 0 < den →
          highBandEtaSpectralSignedIntegerBitLength
              (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
                (highBandEtaSpectralGridExponent N)
                (highBandEtaSpectralArgumentBits N)
                (highBandEtaSpectralPiBits N)
                (highBandEtaSpectralRangeBits N)
                (highBandEtaSpectralPrimitiveCutoff N) num den).re ≤
            highBandEtaSpectralWordWidthConstant *
              highBandEtaSpectralScaleParameter N ∧
          highBandEtaSpectralSignedIntegerBitLength
              (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
                (highBandEtaSpectralGridExponent N)
                (highBandEtaSpectralArgumentBits N)
                (highBandEtaSpectralPiBits N)
                (highBandEtaSpectralRangeBits N)
                (highBandEtaSpectralPrimitiveCutoff N) num den).im ≤
            highBandEtaSpectralWordWidthConstant *
              highBandEtaSpectralScaleParameter N := by
  obtain ⟨N₀, hN₀, hbits⟩ :=
    highBandEtaSpectralPrimitiveFiniteSumClampedBitLengths_eventually
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN num den hden
  let S := highBandEtaSpectralScaleParameter N
  let K := 1855 + 19794 * highBandEtaSpectralDimensionConstant
  have hS : 1 ≤ S := by
    dsimp [S, highBandEtaSpectralScaleParameter]
    omega
  have hS2 : 0 < S ^ 2 := by positivity
  have hdim :=
    highBandEtaSpectralScheduleDimensionBounds N (by omega)
  have hL : highBandEtaSpectralPrimitiveCutoff N ≤
      highBandEtaSpectralDimensionConstant * S ^ 2 := by
    simpa [S] using hdim.1
  have hcoeff :
      1855 + 19794 * highBandEtaSpectralPrimitiveCutoff N ≤
        K * S ^ 2 := by
    calc
      _ ≤ 1855 * S ^ 2 +
          19794 * (highBandEtaSpectralDimensionConstant * S ^ 2) := by
        exact Nat.add_le_add
          (Nat.le_mul_of_pos_right _ hS2)
          (Nat.mul_le_mul_left 19794 hL)
      _ = K * S ^ 2 := by
        dsimp [K]
        ring
  have hSle : S ≤ 2 ^ S :=
    highBandEtaSpectral_scale_le_two_pow S
  have hSsq : S ^ 2 ≤ 2 ^ (2 * S) := by
    calc
      S ^ 2 = S * S := by ring
      _ ≤ 2 ^ S * 2 ^ S :=
        Nat.mul_le_mul hSle hSle
      _ = 2 ^ (2 * S) := by
        rw [← pow_add]
        congr 1
        omega
  have hk0 : K ≤ 2 ^ Nat.clog 2 K := by
    exact Nat.le_pow_clog Nat.one_lt_two K
  have hpow :
      1855 + 19794 * highBandEtaSpectralPrimitiveCutoff N ≤
        2 ^ (Nat.clog 2 K + 2 * S) := by
    calc
      _ ≤ K * S ^ 2 := hcoeff
      _ ≤ 2 ^ Nat.clog 2 K * 2 ^ (2 * S) :=
        Nat.mul_le_mul hk0 hSsq
      _ = 2 ^ (Nat.clog 2 K + 2 * S) := by
        rw [← pow_add]
  have hclog :
      Nat.clog 2
          (1855 + 19794 * highBandEtaSpectralPrimitiveCutoff N) ≤
        Nat.clog 2 K + 2 * S :=
    Nat.clog_le_of_le_pow hpow
  have hprecision :=
    highBandEtaSpectralSchedulePrecisionBounds N
  have hq : highBandEtaSpectralOutputBits N ≤ 66 * S := by
    simpa [S] using hprecision.2.2.2
  have hwidth := hbits N hN num den hden
  have htotal :
      highBandEtaSpectralOutputBits N +
          Nat.clog 2 (1855 + 19794 *
            highBandEtaSpectralPrimitiveCutoff N) + 1 ≤
        (Nat.clog 2 K + 69) * S := by
    calc
      _ ≤ 66 * S + (Nat.clog 2 K + 2 * S) + 1 :=
        Nat.add_le_add (Nat.add_le_add hq hclog) le_rfl
      _ = 68 * S + (Nat.clog 2 K + 1) := by omega
      _ ≤ 68 * S + (Nat.clog 2 K + 1) * S :=
        Nat.add_le_add_left
          (Nat.le_mul_of_pos_right _ (by omega : 0 < S)) _
      _ = (Nat.clog 2 K + 69) * S := by ring
  constructor
  · exact hwidth.1.trans htotal
  · exact hwidth.2.trans htotal


end ThreeTen
end DirichletDivisor
