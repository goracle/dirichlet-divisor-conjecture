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




/-- Scheduled raw-width ledger for every rational outer trapezoid-node
phase in the active dyadic frequency envelope. The node count is O(S²),
the node and mode magnitudes fit 2^(6ℓ+5), and the denominator contributes
only the additional 4ℓ bits from the dyadic frequency scale. Consequently
the rdivG numerator and denominator temporaries fit below the actual
p0+Qmode+Qnode scale, rather than the much coarser common-scale bound. -/
theorem highBandEtaSpectralKernelNodePhaseNumeratorRawBitLengths_le_of_schedule
    (N j : ℕ) (X : ℤ)
    (hN : 8 ≤ N)
    (hj : j < highBandKernelDyadicNodeCount (N : ℝ))
    (hfrequency :
      |(X : ℝ) /
        (2 : ℝ) ^ highBandEtaSpectralFrequencyBits N| ≤
          highBandEtaSpectralFrequencyEnvelope N) :
    highBandEtaSpectralRationalPhaseNumeratorRawBitLengthsOfIndependentScales
      (highBandEtaSpectralPiBits N)
      (6 * highBandEtaSpectralLogBits N + 5)
      (10 * highBandEtaSpectralLogBits N + 5)
      (6 * highBandEtaSpectralLogBits N + 5)
      (highBandKernelGridNodeNumerator
        (highBandKernelDyadicNodeCount (N : ℝ)) j)
      (highBandKernelGridNodeDenominator
        (highBandKernelDyadicNodeCount (N : ℝ)) *
          (2 : ℤ) ^ highBandEtaSpectralFrequencyBits N)
      (-(2 * X))
      (6 * highBandEtaSpectralDimensionConstant)
      (3 * highBandEtaSpectralDimensionConstant) 1 := by
  let ℓ := highBandEtaSpectralLogBits N
  let S := highBandEtaSpectralScaleParameter N
  let Q := 6 * ℓ + 5
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let C := highBandEtaSpectralDimensionConstant
  have hN2 : 2 ≤ N := by omega
  have hlog : 1 ≤ ℓ := by
    dsimp [ℓ, highBandEtaSpectralLogBits]
    exact Nat.clog_pos Nat.one_lt_two (by omega)
  have hS : S = ℓ + 1 := by
    rfl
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
  have h2S : 2 * S ≤ Q := by
    dsimp [S, Q, ℓ, highBandEtaSpectralScaleParameter,
      highBandEtaSpectralLogBits]
    omega
  have hpow : 2 ^ (2 * S) ≤ 2 ^ Q :=
    Nat.pow_le_pow_right (by norm_num : 0 < 2) h2S
  have hdim := highBandEtaSpectralScheduleDimensionBounds N hN2
  have hMbound : M ≤ C * 2 ^ Q := by
    calc
      M ≤ C * S ^ 2 := by simpa [M, C, S] using hdim.2.2
      _ ≤ C * 2 ^ (2 * S) :=
        Nat.mul_le_mul_left C hSsq
      _ ≤ C * 2 ^ Q :=
        Nat.mul_le_mul_left C hpow
  have hlogReal : 0 < Real.log (N : ℝ) := by
    apply Real.log_pos
    exact_mod_cast (show 1 < N by omega)
  have hMrealPos :
      (0 : ℝ) < 256 * (Real.log (N : ℝ)) ^ 2 := by
    positivity
  have hMpos : 0 < M := by
    have hlower := highBandKernelDyadicNodeCount_lower (N : ℝ)
    have hMreal : (0 : ℝ) < (M : ℝ) :=
      lt_of_lt_of_le hMrealPos hlower
    exact_mod_cast hMreal
  have houter :=
    highBandEtaSpectralOuterPhasePrecisionContract N hN2
  rcases houter with ⟨_, _, hcut⟩
  have hXcut :
      2 * |(X : ℝ)| ≤
        (highBandEtaSpectralPhaseModeCutoff N : ℝ) :=
    hcut X (by simpa [highBandEtaSpectralFrequencyBits] using hfrequency)
  have hphaseCut :=
    highBandEtaSpectralPhaseModeCutoff_le_dyadic N hN2
  have hX :
      2 * |(X : ℝ)| ≤ (2 : ℝ) ^ Q := by
    exact hXcut.trans (by simpa [Q, ℓ] using hphaseCut)
  have hp0 : 1 ≤ highBandEtaSpectralPiBits N := by
    have hlogB : 1 ≤ highBandEtaSpectralLogBits N := by
      dsimp [highBandEtaSpectralLogBits]
      exact Nat.clog_pos Nat.one_lt_two (by omega)
    have h36 : highBandEtaSpectralPiBits N =
        36 * highBandEtaSpectralLogBits N := rfl
    omega
  have hdenScale :
      Q + highBandEtaSpectralFrequencyBits N ≤
        highBandEtaSpectralPiBits N + Q + Q := by
    dsimp [Q, ℓ, highBandEtaSpectralFrequencyBits,
      highBandEtaSpectralPiBits, highBandEtaSpectralLogBits]
    omega
  simpa [ℓ, Q, M, C] using
    highBandEtaSpectralKernelNodePhaseNumeratorRawBitLengthsOfIndependentScales_le
      (highBandEtaSpectralPiBits N) Q Q
      (highBandEtaSpectralFrequencyBits N)
      (highBandKernelDyadicNodeCount (N : ℝ)) j X C
      hp0 hMpos hj hMbound hX hdenScale




/-- Complete raw integer-stage ledger for one generated outer kernel-node
phase. It includes Machin pi, rational endpoint numerator/denominator
construction, every Taylor coefficient division, all Horner stages, both
inner expIpow4 squarings, and every outer range-reduction square. -/
abbrev highBandEtaSpectralKernelNodePhaseFullRawBitLengths
    (N j : ℕ) (X : ℤ) : Prop :=
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let q := highBandEtaSpectralOutputBits N
  let S := highBandEtaSpectralLogBits N + 1
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let num := highBandKernelGridNodeNumerator M j
  let den := highBandKernelGridNodeDenominator M * (2 : ℤ) ^
    highBandEtaSpectralFrequencyBits N
  let m := -(2 * X)
  let T := highBandEtaSpectralRationalPhaseNumerator p0 num den m
  highBandEtaSpectralMachinPiRawBitLengths p0 ∧
  highBandEtaSpectralRationalPhaseNumeratorRawBitLengthsOfIndependentScales
    p0 (6 * highBandEtaSpectralLogBits N + 5)
    (10 * highBandEtaSpectralLogBits N + 5)
    (6 * highBandEtaSpectralLogBits N + 5)
    num den m
    (6 * highBandEtaSpectralDimensionConstant)
    (3 * highBandEtaSpectralDimensionConstant) 1 ∧
  (∀ a, a ≤ q + 4 →
    highBandEtaSpectralExpCoeffScaledRawBitLengths q a S) ∧
  (∀ n, n < q + 4 →
    highBandEtaSpectralHornerStepRawBitLengths
      q n (⟨0, T⟩ : GFx) (GFx.expCoeff q) 2) ∧
  (∀ s, s < 2 →
    highBandEtaSpectralMulRRawBitLengths q
      (GFx.squareN q s (GFx.expI q T))
      (GFx.squareN q s (GFx.expI q T)) 2 2 ∧
    highBandEtaSpectralMulRCoordinateBitLengths q
      (GFx.squareN q s (GFx.expI q T))
      (GFx.squareN q s (GFx.expI q T)) 2 2) ∧
  (∀ s, s < k →
    highBandEtaSpectralMulRRawBitLengths q
      (highBandEtaSpectralRationalPhaseSquarePrefix p0 k num den m s)
      (highBandEtaSpectralRationalPhaseSquarePrefix p0 k num den m s)
      2 2 ∧
    highBandEtaSpectralMulRCoordinateBitLengths q
      (highBandEtaSpectralRationalPhaseSquarePrefix p0 k num den m s)
      (highBandEtaSpectralRationalPhaseSquarePrefix p0 k num den m s)
      2 2)

/-- The full raw integer ledger for every outer trapezoid-node phase is
proved under the actual dyadic frequency envelope and the common precision
schedule. The stage widths are explicit in each conjunct, not assumed as a
word-size contract. -/
theorem highBandEtaSpectralKernelNodePhaseFullRawBitLengths_le_of_schedule
    (N j : ℕ) (X : ℤ)
    (hN : 8 ≤ N)
    (hj : j < highBandKernelDyadicNodeCount (N : ℝ))
    (hfrequency :
      |(X : ℝ) /
        (2 : ℝ) ^ highBandEtaSpectralFrequencyBits N| ≤
          highBandEtaSpectralFrequencyEnvelope N) :
    highBandEtaSpectralKernelNodePhaseFullRawBitLengths N j X := by
  let ℓ := highBandEtaSpectralLogBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let q := highBandEtaSpectralOutputBits N
  let S := highBandEtaSpectralLogBits N + 1
  let s := highBandEtaSpectralFrequencyBits N
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let num := highBandKernelGridNodeNumerator M j
  let den := highBandKernelGridNodeDenominator M * (2 : ℤ) ^ s
  let m : ℤ := -(2 * X)
  let T : ℤ := highBandEtaSpectralRationalPhaseNumerator p0 num den m
  have hN2 : 2 ≤ N := by omega
  have hℓ : 1 ≤ ℓ := by
    dsimp [ℓ, highBandEtaSpectralLogBits]
    exact Nat.clog_pos Nat.one_lt_two (by omega)
  have hS : 1 ≤ S := by
    dsimp [S]
    omega
  have hq66 : q ≤ 66 * S := by
    simpa [q, S, ℓ] using highBandEtaSpectralOutputBits_le_66_scale N
  have hp0 : 5 ≤ p0 + k := by
    change 5 ≤ 36 * ℓ + (16 * ℓ + 12)
    omega
  have hp0pos : 1 ≤ p0 := by
    change 1 ≤ 36 * ℓ
    omega
  have houter :=
    highBandEtaSpectralOuterPhasePrecisionContract N hN2
  rcases houter with ⟨hRangeL, hAngleSmallL, hcut⟩
  have hXcut :
      2 * |(X : ℝ)| ≤
        (highBandEtaSpectralPhaseModeCutoff N : ℝ) :=
    hcut X hfrequency
  have hMpos : 0 < M := by
    have hlogPos : 0 < Real.log (N : ℝ) := by
      apply Real.log_pos
      exact_mod_cast (show 1 < N by omega)
    have hlower := highBandKernelDyadicNodeCount_lower (N : ℝ)
    have hrealPos :
        (0 : ℝ) < 256 * (Real.log (N : ℝ)) ^ 2 := by
      positivity
    have hMreal : (0 : ℝ) < (M : ℝ) :=
      lt_of_lt_of_le hrealPos hlower
    exact_mod_cast hMreal
  have hnumPos :
      0 < highBandKernelGridNodeNumerator M j :=
    highBandKernelGridNodeNumerator_pos M j hMpos hj
  have hdenBase :
      0 < highBandKernelGridNodeDenominator M :=
    highBandKernelGridNodeDenominator_pos M hMpos
  have hden : 0 < den := by
    dsimp [den]
    exact mul_pos hdenBase (by positivity)
  let v : ℝ := highBandKernelGridNodeCoordinate M j
  let x : ℝ := (num : ℝ) / (den : ℝ)
  have hvMem := highBandKernelGridNodeCoordinate_mem M j
  have hvlo : 2 / 3 ≤ v := by simpa [v] using hvMem.1
  have hvhi : v ≤ 2 := by simpa [v] using hvMem.2
  have hvNode :
      v = (num : ℝ) /
        (highBandKernelGridNodeDenominator M : ℝ) := by
    simpa [v, num] using
      highBandKernelGridNodeCoordinate_eq_rational M j hMpos hj
  have hratio : x = v / (2 : ℝ) ^ s := by
    dsimp [x, den]
    rw [hvNode]
    push_cast
    field_simp [ne_of_gt (by exact_mod_cast hdenBase :
      (0 : ℝ) <
        (highBandKernelGridNodeDenominator M : ℝ))]
    <;> ring
  have hs : 1 ≤ s := by
    change 1 ≤ 4 * ℓ
    omega
  have hpowNat : 2 ≤ 2 ^ s := by
    calc
      2 = 2 ^ 1 := by norm_num
      _ ≤ 2 ^ s :=
        Nat.pow_le_pow_right (by norm_num : 0 < 2) hs
  have hpow : (2 : ℝ) ≤ (2 : ℝ) ^ s := by
    exact_mod_cast hpowNat
  have hx : |(num : ℝ) / (den : ℝ)| ≤ 1 := by
    have hx' : |x| ≤ 1 := by
      rw [hratio, abs_div,
        abs_of_pos (by positivity : (0 : ℝ) < (2 : ℝ) ^ s)]
      apply (div_le_iff₀ (by positivity : (0 : ℝ) < (2 : ℝ) ^ s)).2
      rw [abs_of_nonneg (le_trans
        (by norm_num : (0 : ℝ) ≤ 2 / 3) hvlo)]
      linarith [le_trans hvhi hpow]
    simpa [x] using hx'
  have hmAbs : |(m : ℝ)| = 2 * |(X : ℝ)| := by
    dsimp [m]
    rw [Int.cast_neg, abs_neg]
    have hcast : ((2 * X : ℤ) : ℝ) = 2 * (X : ℝ) := by
      push_cast
      ring
    rw [hcast, abs_mul,
      abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
  have hmBound :
      |(m : ℝ)| ≤
        (highBandEtaSpectralPhaseModeCutoff N : ℝ) := by
    rw [hmAbs]
    exact hXcut
  have hRange :
      16 * |(m : ℝ)| ≤ (2 : ℝ) ^ (k + 1) := by
    calc
      16 * |(m : ℝ)| ≤
          16 * (highBandEtaSpectralPhaseModeCutoff N : ℝ) :=
        mul_le_mul_of_nonneg_left hmBound (by norm_num)
      _ ≤ (2 : ℝ) ^ (k + 1) := by
        simpa [k, highBandEtaSpectralRangeBits] using hRangeL
  have hangleMul :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) ≤
        20 * (highBandEtaSpectralPhaseModeCutoff N : ℝ) *
          ((p0 : ℝ) + 1) :=
    mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left hmBound (by norm_num))
      (by positivity)
  have hAngleSmall' :
      20 * (highBandEtaSpectralPhaseModeCutoff N : ℝ) *
          ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1 := by
    simpa [p0, highBandEtaSpectralPiBits] using hAngleSmallL
  have hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤ 1 := by
    calc
      _ ≤ 20 * (highBandEtaSpectralPhaseModeCutoff N : ℝ) *
            ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) := by
            exact _root_.add_le_add
              (div_le_div_of_nonneg_right hangleMul
                (by positivity : (0 : ℝ) ≤ 2 ^ p0)) le_rfl
      _ ≤ 1 := hAngleSmall'
  have hTsmall :=
    highBandEtaSpectralRationalPhaseNumerator_abs_le_of_angle_contract
      p0 k num den m hden hx hRange hAngleSmall
  have hT : |(T : ℝ)| ≤ (2 : ℝ) ^ q := by
    calc
      |(T : ℝ)| ≤ 4 * (2 : ℝ) ^ (p0 + k) := by
        simpa [T] using hTsmall
      _ = (2 : ℝ) ^ (p0 + k + 2) := by
        rw [show (4 : ℝ) = (2 : ℝ) ^ 2 by norm_num,
          ← pow_add]
        congr 1
        omega
      _ = (2 : ℝ) ^ q := by
        simp [q, p0, k, highBandEtaSpectralOutputBits]
  have hq10 : 10 ≤ q := by
    change 10 ≤ 36 * ℓ + (16 * ℓ + 12) + 2
    omega
  have hRepeated0 :=
    highBandEtaSpectralPhaseRepeatedSquaringError_le N hN
  have hone :
      1 / (2 : ℝ) ^ (10 * ℓ) ≤ 1 := by
    apply (div_le_one (by positivity)).2
    exact one_le_pow₀ (by norm_num)
  have hRepeated :
      GFx.realExpSquareError q
        ((18 * ((q : ℝ) + 4) + 4) / 2 ^ q) k ≤ 1 := by
    have hsmall := hRepeated0.trans hone
    simpa [q, p0, k, ℓ, highBandEtaSpectralOutputBits,
      highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits,
      highBandEtaSpectralLogBits] using hsmall
  have hpi :=
    highBandEtaSpectralMachinPiRawBitLengths_le p0
  have hnumerator :=
    highBandEtaSpectralKernelNodePhaseNumeratorRawBitLengths_le_of_schedule
      N j X hN hj hfrequency
  have hcoeff :
      ∀ a, a ≤ q + 4 →
        highBandEtaSpectralExpCoeffScaledRawBitLengths q a S := by
    intro a ha
    exact highBandEtaSpectralExpCoeffScaledRawBitLengths_le
      q a S hS hq66 (by omega)
  have hhorner :=
    highBandEtaSpectralExpIHornerStepRawBitLengths_le q T hT
  have hinner :=
    highBandEtaSpectralExpIPow4RawBitLengths_le q T hq10 hT
  have houterRaw :=
    highBandEtaSpectralRationalPhaseOuterSquareRawBitLengths_le
      p0 k num den m hden hx hRange hAngleSmall hp0 hRepeated
  have hfull :
      highBandEtaSpectralMachinPiRawBitLengths p0 ∧
      highBandEtaSpectralRationalPhaseNumeratorRawBitLengthsOfIndependentScales
        p0 (6 * ℓ + 5) (10 * ℓ + 5) (6 * ℓ + 5)
        num den m
        (6 * highBandEtaSpectralDimensionConstant)
        (3 * highBandEtaSpectralDimensionConstant) 1 ∧
      (∀ a, a ≤ q + 4 →
        highBandEtaSpectralExpCoeffScaledRawBitLengths q a S) ∧
      (∀ n, n < q + 4 →
        highBandEtaSpectralHornerStepRawBitLengths
          q n (⟨0, T⟩ : GFx) (GFx.expCoeff q) 2) ∧
      (∀ s, s < 2 →
        highBandEtaSpectralMulRRawBitLengths q
          (GFx.squareN q s (GFx.expI q T))
          (GFx.squareN q s (GFx.expI q T)) 2 2 ∧
        highBandEtaSpectralMulRCoordinateBitLengths q
          (GFx.squareN q s (GFx.expI q T))
          (GFx.squareN q s (GFx.expI q T)) 2 2) ∧
      (∀ s, s < k →
        highBandEtaSpectralMulRRawBitLengths q
          (highBandEtaSpectralRationalPhaseSquarePrefix
            p0 k num den m s)
          (highBandEtaSpectralRationalPhaseSquarePrefix
            p0 k num den m s) 2 2 ∧
        highBandEtaSpectralMulRCoordinateBitLengths q
          (highBandEtaSpectralRationalPhaseSquarePrefix
            p0 k num den m s)
          (highBandEtaSpectralRationalPhaseSquarePrefix
            p0 k num den m s) 2 2) := by
    exact ⟨hpi, hnumerator, hcoeff, hhorner, hinner, houterRaw⟩
  simpa [highBandEtaSpectralKernelNodePhaseFullRawBitLengths,
    p0, k, q, S, M, num, den, m, T, ℓ] using hfull




/-- Full raw-width certificate for a rational Fourier phase used inside
the support-clamped primitive. The endpoint numerator/denominator and the
retained mode are each on the O(log N) scale; the phase numerator is
therefore strictly below the output precision budget. -/
theorem highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths_le_of_schedule
    (N : ℕ) (num den m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hnumBound :
      |(num : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5))
    (hdenBound :
      |(den : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5))
    (hmode :
      |(m : ℝ)| ≤ (highBandEtaSpectralPrimitiveCutoff N : ℝ)) :
    highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths
      N num den m := by
  let ℓ := highBandEtaSpectralLogBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let q := highBandEtaSpectralOutputBits N
  let Q := 6 * ℓ + 5
  let S := ℓ + 1
  let T := highBandEtaSpectralRationalPhaseNumerator p0 num den m
  have hN2 : 2 ≤ N := by omega
  have hcontract :=
    highBandEtaSpectralRetainedModePrecisionContract N hN2 hTarget
  rcases hcontract with
    ⟨hr, hrArg, hrq, hqp, hrp0k, hp0k, hq8, hsize,
      hRangeL, hAngleSmallL, hAlias, hLplus, hroot⟩
  have hlog : 1 ≤ ℓ := by
    dsimp [ℓ, highBandEtaSpectralLogBits]
    exact Nat.clog_pos Nat.one_lt_two (by omega)
  have hS : 1 ≤ S := by
    dsimp [S]
    omega
  have hq66 : q ≤ 66 * S := by
    simpa [q, S, ℓ] using highBandEtaSpectralOutputBits_le_66_scale N
  have hp0 : 5 ≤ p0 + k := by
    simpa [p0, k, highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits] using hp0k
  have hp0pos : 1 ≤ p0 := by
    have hlogB : 1 ≤ highBandEtaSpectralLogBits N := hlog
    have h36 : highBandEtaSpectralPiBits N =
        36 * highBandEtaSpectralLogBits N := rfl
    show 1 ≤ highBandEtaSpectralPiBits N
    omega
  have hLtarget :
      highBandEtaSpectralPrimitiveCutoff N ≤
        highBandEtaSpectralGridTarget N := by
    unfold highBandEtaSpectralGridTarget
    omega
  have hLnat :
      highBandEtaSpectralPrimitiveCutoff N ≤ N ^ 6 :=
    hLtarget.trans hTarget
  have hNpow : N ≤ 2 ^ ℓ := by
    dsimp [ℓ, highBandEtaSpectralLogBits]
    exact Nat.le_pow_clog Nat.one_lt_two N
  have hN6 : N ^ 6 ≤ 2 ^ (6 * ℓ) := by
    calc
      N ^ 6 ≤ (2 ^ ℓ) ^ 6 :=
        Nat.pow_le_pow_left hNpow 6
      _ = 2 ^ (6 * ℓ) := by
        rw [pow_mul']
  have hLpowNat :
      highBandEtaSpectralPrimitiveCutoff N ≤ 2 ^ (6 * ℓ) :=
    hLnat.trans hN6
  have hLpow :
      (highBandEtaSpectralPrimitiveCutoff N : ℝ) ≤
        (2 : ℝ) ^ (6 * ℓ) := by
    exact_mod_cast hLpowNat
  have hmodeQ :
      |(m : ℝ)| ≤ (1 : ℕ) * (2 : ℝ) ^ Q := by
    calc
      |(m : ℝ)| ≤
          (highBandEtaSpectralPrimitiveCutoff N : ℝ) := hmode
      _ ≤ (2 : ℝ) ^ (6 * ℓ) := hLpow
      _ ≤ (2 : ℝ) ^ Q := by
        have hpowNat :
            2 ^ (6 * ℓ) ≤ 2 ^ Q :=
          Nat.pow_le_pow_right (by norm_num : 0 < 2) (by
            dsimp [Q]
            omega)
        exact_mod_cast hpowNat
      _ = ((1 : ℕ) : ℝ) * (2 : ℝ) ^ Q := by
        push_cast
        ring
  have hRange :
      16 * |(m : ℝ)| ≤ (2 : ℝ) ^ (k + 1) := by
    calc
      16 * |(m : ℝ)| ≤ 16 * (highBandEtaSpectralPrimitiveCutoff N : ℝ) :=
        mul_le_mul_of_nonneg_left hmode (by norm_num)
      _ ≤ (2 : ℝ) ^ (k + 1) := by
        simpa [k, highBandEtaSpectralRangeBits] using hRangeL
  have hangleMul :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) ≤
        20 * (highBandEtaSpectralPrimitiveCutoff N : ℝ) *
          ((p0 : ℝ) + 1) :=
    mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left hmode (by norm_num))
      (by positivity)
  have hAngleSmall' :
      20 * (highBandEtaSpectralPrimitiveCutoff N : ℝ) *
          ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1 := by
    simpa [p0, highBandEtaSpectralPiBits] using hAngleSmallL
  have hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤ 1 := by
    calc
      _ ≤ 20 * (highBandEtaSpectralPrimitiveCutoff N : ℝ) *
            ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) := by
            exact _root_.add_le_add
              (div_le_div_of_nonneg_right hangleMul
                (by positivity : (0 : ℝ) ≤ 2 ^ p0)) le_rfl
      _ ≤ 1 := hAngleSmall'
  have hTsmall :=
    highBandEtaSpectralRationalPhaseNumerator_abs_le_of_angle_contract
      p0 k num den m hden hx hRange hAngleSmall
  have hT : |(T : ℝ)| ≤ (2 : ℝ) ^ q := by
    calc
      |(T : ℝ)| ≤ 4 * (2 : ℝ) ^ (p0 + k) := by
        simpa [T] using hTsmall
      _ = (2 : ℝ) ^ (p0 + k + 2) := by
        rw [show (4 : ℝ) = (2 : ℝ) ^ 2 by norm_num,
          ← pow_add]
        congr 1
        omega
      _ = (2 : ℝ) ^ q := by
        simp [q, p0, k, highBandEtaSpectralOutputBits]
  have hq10 : 10 ≤ q := by
    dsimp [q, p0, k, highBandEtaSpectralOutputBits,
      highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits,
      highBandEtaSpectralLogBits]
    omega
  have hRepeated0 :=
    highBandEtaSpectralPhaseRepeatedSquaringError_le N hN
  have hone :
      1 / (2 : ℝ) ^ (10 * ℓ) ≤ 1 := by
    apply (div_le_one (by positivity)).2
    exact one_le_pow₀ (by norm_num)
  have hRepeated :
      GFx.realExpSquareError q
        ((18 * ((q : ℝ) + 4) + 4) / 2 ^ q) k ≤ 1 := by
    have hsmall := hRepeated0.trans hone
    simpa [q, p0, k, ℓ, highBandEtaSpectralOutputBits,
      highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits,
      highBandEtaSpectralLogBits] using hsmall
  have hpi :=
    highBandEtaSpectralMachinPiRawBitLengths_le p0
  have hnumerator :=
    highBandEtaSpectralRationalPhaseNumeratorRawBitLengthsOfIndependentScales_le
      p0 Q Q Q num den m
      (3 * highBandEtaSpectralDimensionConstant)
      (3 * highBandEtaSpectralDimensionConstant) 1
      hp0pos hnumBound hdenBound hmodeQ
      (by
        dsimp [Q, p0, ℓ, highBandEtaSpectralPiBits,
          highBandEtaSpectralLogBits]
        omega)
      hden
  have hcoeff :
      ∀ a, a ≤ q + 4 →
        highBandEtaSpectralExpCoeffScaledRawBitLengths q a S := by
    intro a ha
    exact highBandEtaSpectralExpCoeffScaledRawBitLengths_le
      q a S hS hq66 (by omega)
  have hhorner :=
    highBandEtaSpectralExpIHornerStepRawBitLengths_le q T hT
  have hinner :=
    highBandEtaSpectralExpIPow4RawBitLengths_le q T hq10 hT
  have houter :=
    highBandEtaSpectralRationalPhaseOuterSquareRawBitLengths_le
      p0 k num den m hden hx hRange hAngleSmall hp0 hRepeated
  have hphaseCoord :=
    highBandEtaSpectralRationalPhasePrefixCoordinateMagnitude_le
      p0 k num den m hden hx hRange hAngleSmall hp0 hRepeated
      k (by omega)
  have hqDef : q = p0 + k + 2 := by
    simp [q, p0, k, highBandEtaSpectralOutputBits]
  have hphaseCoord' :
      highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralRationalPhase p0 k num den m) ≤
          2 * (2 : ℝ) ^ q := by
    simpa [highBandEtaSpectralRationalPhase,
      highBandEtaSpectralRationalPhaseSquarePrefix, q, T, hqDef] using hphaseCoord
  have hfull :
      highBandEtaSpectralMachinPiRawBitLengths p0 ∧
      highBandEtaSpectralRationalPhaseNumeratorRawBitLengthsOfIndependentScales
        p0 Q Q Q num den m
        (3 * highBandEtaSpectralDimensionConstant)
        (3 * highBandEtaSpectralDimensionConstant) 1 ∧
      (∀ a, a ≤ q + 4 →
        highBandEtaSpectralExpCoeffScaledRawBitLengths q a S) ∧
      (∀ n, n < q + 4 →
        highBandEtaSpectralHornerStepRawBitLengths
          q n (⟨0, T⟩ : GFx) (GFx.expCoeff q) 2) ∧
      (∀ s, s < 2 →
        highBandEtaSpectralMulRRawBitLengths q
          (GFx.squareN q s (GFx.expI q T))
          (GFx.squareN q s (GFx.expI q T)) 2 2 ∧
        highBandEtaSpectralMulRCoordinateBitLengths q
          (GFx.squareN q s (GFx.expI q T))
          (GFx.squareN q s (GFx.expI q T)) 2 2) ∧
      (∀ s, s < k →
        highBandEtaSpectralMulRRawBitLengths q
          (highBandEtaSpectralRationalPhaseSquarePrefix p0 k num den m s)
          (highBandEtaSpectralRationalPhaseSquarePrefix p0 k num den m s)
          2 2 ∧
        highBandEtaSpectralMulRCoordinateBitLengths q
          (highBandEtaSpectralRationalPhaseSquarePrefix p0 k num den m s)
          (highBandEtaSpectralRationalPhaseSquarePrefix p0 k num den m s)
          2 2) ∧
      highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralRationalPhase p0 k num den m) ≤
          2 * (2 : ℝ) ^ q := by
    exact ⟨hpi, hnumerator, hcoeff, hhorner, hinner, houter, hphaseCoord'⟩
  simpa [highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths,
    p0, k, q, Q, S, T, ℓ] using hfull






/-- Proposition-valued ledger for constructing an endpoint phase,
constructing the common -1 anchor phase, and subtracting the two words. -/
abbrev highBandEtaSpectralPrimitiveEndpointPhaseDifferenceRawBitLengths
    (N : ℕ) (num den m : ℤ) : Prop :=
  highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths
    N num den m ∧
  highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths
    N (-den) den m ∧
  highBandEtaSpectralSubRawBitLengths
    (highBandEtaSpectralOutputBits N)
    (highBandEtaSpectralRationalPhase
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N) num den m)
    (highBandEtaSpectralRationalPhase
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N) (-den) den m)
    2 2

/-- Proposition-valued ledger for both signed mode terms, including each
endpoint-to-anchor phase subtraction. -/
abbrev highBandEtaSpectralPrimitiveModeTermFullRawBitLengths
    (N m : ℕ) (num den : ℤ) : Prop :=
  highBandEtaSpectralPrimitiveEndpointPhaseDifferenceRawBitLengths
    N num den (-(m : ℤ)) ∧
  highBandEtaSpectralTwoMulRawBitLengths
    (highBandEtaSpectralOutputBits N)
    (highBandEtaSpectralFixedPointDFTCoefficient
      (highBandEtaSpectralGridExponent N)
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N) (m : ℤ))
    (highBandEtaSpectralPositiveModeScalar
      (highBandEtaSpectralOutputBits N) m)
    (GFx.sub
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) num den (-(m : ℤ)))
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) (-den) den (-(m : ℤ))))
    309 2 4 ∧
  highBandEtaSpectralPrimitiveEndpointPhaseDifferenceRawBitLengths
    N num den (m : ℤ) ∧
  highBandEtaSpectralTwoMulRawBitLengths
    (highBandEtaSpectralOutputBits N)
    (highBandEtaSpectralFixedPointDFTCoefficient
      (highBandEtaSpectralGridExponent N)
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N) (-(m : ℤ)))
    (highBandEtaSpectralNegativeModeScalar
      (highBandEtaSpectralOutputBits N) m)
    (GFx.sub
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) num den (m : ℤ))
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) (-den) den (m : ℤ)))
    309 2 4

/-- Raw certificate for the exact subtraction of an endpoint phase and
the common -1 anchor used by a primitive Fourier mode. Both rational
phase constructions are included, not just the stored subtraction. -/
theorem highBandEtaSpectralPrimitiveEndpointPhaseDifferenceRawBitLengths_le_of_schedule
    (N : ℕ) (num den m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hnumBound :
      |(num : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5))
    (hdenBound :
      |(den : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5))
    (hmode :
      |(m : ℝ)| ≤ (highBandEtaSpectralPrimitiveCutoff N : ℝ)) :
    highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths
        N num den m ∧
    highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths
        N (-den) den m ∧
    highBandEtaSpectralSubRawBitLengths
      (highBandEtaSpectralOutputBits N)
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) num den m)
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) (-den) den m)
      2 2 := by
  have hnumPhase :=
    highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths_le_of_schedule
      N num den m hN hTarget hden hx hnumBound hdenBound hmode
  have hanchorBound :
      |((-den : ℤ) : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) := by
    rw [Int.cast_neg, abs_neg]
    exact hdenBound
  have hdenRealPos : 0 < (den : ℝ) := by exact_mod_cast hden
  have hanchorRatio :
      |((-den : ℤ) : ℝ) / (den : ℝ)| ≤ 1 := by
    have hratio : (-(den : ℝ)) / (den : ℝ) = -1 := by
      field_simp [ne_of_gt hdenRealPos]
    rw [Int.cast_neg, hratio]
    norm_num
  have hanchorPhase :=
    highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths_le_of_schedule
      N (-den) den m hN hTarget hden hanchorRatio
      hanchorBound hdenBound hmode
  have hnumCoord := hnumPhase.2.2.2.2.2.2
  have hanchorCoord := hanchorPhase.2.2.2.2.2.2
  have hsub :=
    highBandEtaSpectralSubRawBitLengths_le
      (highBandEtaSpectralOutputBits N)
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) num den m)
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) (-den) den m)
      2 2 hnumCoord hanchorCoord
  exact ⟨hnumPhase, hanchorPhase, hsub⟩




/-- For each nonzero retained mode, charge both endpoint phase
constructions and their exact subtraction, followed by both rounded
products of the positive and negative Fourier-mode terms. -/
theorem highBandEtaSpectralPrimitiveModeTermFullRawBitLengths_le_of_schedule
    (N m : ℕ) (num den : ℤ)
    (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hm : 0 < m)
    (hmle : m ≤ highBandEtaSpectralPrimitiveCutoff N)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hnumBound :
      |(num : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5))
    (hdenBound :
      |(den : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5))
    (hbudget :
      (4 : ℝ) ^
          (2 * highBandEtaSpectralArgumentBits N) *
          (2 * ((highBandEtaSpectralOutputBits N : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ highBandEtaSpectralOutputBits N /
          (2 : ℝ) ^ highBandEtaSpectralArgumentBits N)
    (hsmall :
      GFx.bumpMassFourierGridError
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralOutputBits N) ≤ 1 / 8) :
    highBandEtaSpectralPrimitiveModeTermFullRawBitLengths
      N m num den := by
  have hmode : (m : ℝ) ≤
      (highBandEtaSpectralPrimitiveCutoff N : ℝ) := by
    exact_mod_cast hmle
  have hpositivePhase :=
    highBandEtaSpectralPrimitiveEndpointPhaseDifferenceRawBitLengths_le_of_schedule
      N num den (-(m : ℤ)) (by omega) hTarget hden hx
      hnumBound hdenBound
      (by
        rw [Int.cast_neg, abs_neg, Int.cast_natCast,
          abs_of_nonneg (by positivity)]
        exact hmode)
  have hnegativePhase :=
    highBandEtaSpectralPrimitiveEndpointPhaseDifferenceRawBitLengths_le_of_schedule
      N num den (m : ℤ) (by omega) hTarget hden hx
      hnumBound hdenBound
      (by
        rw [Int.cast_natCast, abs_of_nonneg (by positivity)]
        exact hmode)
  have hpositiveTerm :=
    highBandEtaSpectralPositiveModeTermRawBitLengths_le_of_schedule
      N m num den hN hTarget hm hmode hden hx hbudget hsmall
  have hnegativeTerm :=
    highBandEtaSpectralNegativeModeTermRawBitLengths_le_of_schedule
      N m num den hN hTarget hm hmode hden hx hbudget hsmall
  exact ⟨hpositivePhase, hpositiveTerm, hnegativePhase, hnegativeTerm⟩




/-- Complete raw-width ledger for a scheduled finite primitive at a
rational endpoint. Besides all individual phase and mode-product
operations, it contains the zero-mode offset division, both mode-sum
accumulators at every prefix, and the final two exact accumulator adds. -/
abbrev highBandEtaSpectralPrimitiveFiniteSumCompleteRawBitLengths
    (N : ℕ) (num den : ℤ) : Prop :=
  let q := highBandEtaSpectralOutputBits N
  let L := highBandEtaSpectralPrimitiveCutoff N
  let r := highBandEtaSpectralGridExponent N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let posTerms : ℕ → GFx := fun j =>
    highBandEtaSpectralPositiveModeTermFixedPoint
      r pArg p0 k (j + 1) num den
  let negTerms : ℕ → GFx := fun j =>
    highBandEtaSpectralNegativeModeTermFixedPoint
      r pArg p0 k (j + 1) num den
  let posSum := highBandEtaSpectralFixedPointTermSum q L posTerms
  let negSum := highBandEtaSpectralFixedPointTermSum q L negTerms
  let zeroTerm :=
    highBandEtaSpectralZeroModeTermFixedPoint r pArg p0 k num den
  let innerSum := GFx.add posSum negSum
  highBandEtaSpectralRationalOffsetRawBitLengths
    q (6 * highBandEtaSpectralLogBits N + 5)
    num den
    (3 * highBandEtaSpectralDimensionConstant)
    (3 * highBandEtaSpectralDimensionConstant) ∧
  highBandEtaSpectralMulRRawBitLengths q
    (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k 0)
    (highBandEtaSpectralRationalOffsetFixedPoint q num den)
    309 3 ∧
  (∀ m : ℕ, 0 < m → m ≤ L →
    highBandEtaSpectralPrimitiveModeTermFullRawBitLengths
      N m num den) ∧
  (∀ t : ℕ, t ≤ L →
    (highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralFixedPointTermSum q t posTerms).re ≤
      q + Nat.clog 2 (9897 * t) + 1 ∧
     highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralFixedPointTermSum q t posTerms).im ≤
      q + Nat.clog 2 (9897 * t) + 1) ∧
    (highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralFixedPointTermSum q t negTerms).re ≤
      q + Nat.clog 2 (9897 * t) + 1 ∧
     highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralFixedPointTermSum q t negTerms).im ≤
      q + Nat.clog 2 (9897 * t) + 1)) ∧
  highBandEtaSpectralAddRawBitLengths q posSum negSum
    (9897 * L) (9897 * L) ∧
  highBandEtaSpectralAddRawBitLengths q zeroTerm innerSum
    1855 (2 * 9897 * L) ∧
  (highBandEtaSpectralSignedIntegerBitLength
      (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
        r pArg p0 k L num den).re ≤
      q + Nat.clog 2 (1855 + 19794 * L) + 1 ∧
   highBandEtaSpectralSignedIntegerBitLength
      (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
        r pArg p0 k L num den).im ≤
      q + Nat.clog 2 (1855 + 19794 * L) + 1)

/-- The complete rational-endpoint primitive ledger follows from the
scheduled precision inequalities. All primitive phase construction and
mode-term multiply stages are charged for every retained positive and
negative mode; the exact finite accumulators are charged at every prefix. -/
theorem highBandEtaSpectralPrimitiveFiniteSumCompleteRawBitLengths_le_of_schedule
    (N : ℕ) (num den : ℤ)
    (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hnumBound :
      |(num : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5))
    (hdenBound :
      |(den : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5))
    (hbudget :
      (4 : ℝ) ^
          (2 * highBandEtaSpectralArgumentBits N) *
          (2 * ((highBandEtaSpectralOutputBits N : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ highBandEtaSpectralOutputBits N /
          (2 : ℝ) ^ highBandEtaSpectralArgumentBits N)
    (hsmall :
      GFx.bumpMassFourierGridError
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralOutputBits N) ≤ 1 / 8) :
    highBandEtaSpectralPrimitiveFiniteSumCompleteRawBitLengths N num den := by
  let q := highBandEtaSpectralOutputBits N
  let L := highBandEtaSpectralPrimitiveCutoff N
  let r := highBandEtaSpectralGridExponent N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let posTerms : ℕ → GFx := fun j =>
    highBandEtaSpectralPositiveModeTermFixedPoint
      r pArg p0 k (j + 1) num den
  let negTerms : ℕ → GFx := fun j =>
    highBandEtaSpectralNegativeModeTermFixedPoint
      r pArg p0 k (j + 1) num den
  let posSum := highBandEtaSpectralFixedPointTermSum q L posTerms
  let negSum := highBandEtaSpectralFixedPointTermSum q L negTerms
  let zeroTerm :=
    highBandEtaSpectralZeroModeTermFixedPoint r pArg p0 k num den
  let innerSum := GFx.add posSum negSum
  let A : ℝ := 9897 * (2 : ℝ) ^ q
  have hA : 0 ≤ A := by dsimp [A]; positivity
  have hoffset :=
    highBandEtaSpectralRationalOffsetRawBitLengths_le
      q (6 * highBandEtaSpectralLogBits N + 5)
      num den
      (3 * highBandEtaSpectralDimensionConstant)
      (3 * highBandEtaSpectralDimensionConstant)
      hnumBound hdenBound hden
  have hzeroRaw :=
    highBandEtaSpectralZeroModeTermRawBitLengths_le_of_schedule
      N num den hN hTarget hden hx hbudget hsmall
  have hmodeRaw :
      ∀ m : ℕ, 0 < m → m ≤ L →
        highBandEtaSpectralPrimitiveModeTermFullRawBitLengths
          N m num den := by
    intro m hm hmle
    exact highBandEtaSpectralPrimitiveModeTermFullRawBitLengths_le_of_schedule
      N m num den hN hTarget hm hmle hden hx
      hnumBound hdenBound hbudget hsmall
  have hposTerms :
      ∀ j, j < L →
        highBandEtaSpectralCoordinateMagnitude (posTerms j) ≤ A := by
    intro j hj
    have hm : 0 < j + 1 := by omega
    have hmNat : j + 1 ≤ L := by omega
    have hmReal : ((j + 1 : ℕ) : ℝ) ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) := by
      exact_mod_cast hmNat
    simpa [posTerms, A, q, r, pArg, p0, k,
      highBandEtaSpectralOutputBits,
      highBandEtaSpectralGridExponent,
      highBandEtaSpectralArgumentBits,
      highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits] using
      highBandEtaSpectralPositiveModeTerm_coordinateMagnitude_le_of_schedule
        N (j + 1) num den hN hTarget hm hmReal hden hx hbudget hsmall
  have hnegTerms :
      ∀ j, j < L →
        highBandEtaSpectralCoordinateMagnitude (negTerms j) ≤ A := by
    intro j hj
    have hm : 0 < j + 1 := by omega
    have hmNat : j + 1 ≤ L := by omega
    have hmReal : ((j + 1 : ℕ) : ℝ) ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) := by
      exact_mod_cast hmNat
    simpa [negTerms, A, q, r, pArg, p0, k,
      highBandEtaSpectralOutputBits,
      highBandEtaSpectralGridExponent,
      highBandEtaSpectralArgumentBits,
      highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits] using
      highBandEtaSpectralNegativeModeTerm_coordinateMagnitude_le_of_schedule
        N (j + 1) num den hN hTarget hm hmReal hden hx hbudget hsmall
  have hprefix :
      ∀ t : ℕ, t ≤ L →
        (highBandEtaSpectralSignedIntegerBitLength
            (highBandEtaSpectralFixedPointTermSum q t posTerms).re ≤
          q + Nat.clog 2 (9897 * t) + 1 ∧
         highBandEtaSpectralSignedIntegerBitLength
            (highBandEtaSpectralFixedPointTermSum q t posTerms).im ≤
          q + Nat.clog 2 (9897 * t) + 1) ∧
        (highBandEtaSpectralSignedIntegerBitLength
            (highBandEtaSpectralFixedPointTermSum q t negTerms).re ≤
          q + Nat.clog 2 (9897 * t) + 1 ∧
         highBandEtaSpectralSignedIntegerBitLength
            (highBandEtaSpectralFixedPointTermSum q t negTerms).im ≤
          q + Nat.clog 2 (9897 * t) + 1) := by
    intro t ht
    have hposCoord :=
      highBandEtaSpectralFixedPointTermSum_coordinateMagnitude_le
        q t posTerms A hA (by
          intro j hj
          exact hposTerms j (lt_of_lt_of_le hj ht))
    have hnegCoord :=
      highBandEtaSpectralFixedPointTermSum_coordinateMagnitude_le
        q t negTerms A hA (by
          intro j hj
          exact hnegTerms j (lt_of_lt_of_le hj ht))
    have hposScaled :
        highBandEtaSpectralCoordinateMagnitude
            (highBandEtaSpectralFixedPointTermSum q t posTerms) ≤
          (9897 * t : ℕ) * (2 : ℝ) ^ q := by
      calc
        _ ≤ (t : ℝ) * A := hposCoord
        _ = (9897 * t : ℕ) * (2 : ℝ) ^ q := by
          dsimp [A]
          push_cast
          ring
    have hnegScaled :
        highBandEtaSpectralCoordinateMagnitude
            (highBandEtaSpectralFixedPointTermSum q t negTerms) ≤
          (9897 * t : ℕ) * (2 : ℝ) ^ q := by
      calc
        _ ≤ (t : ℝ) * A := hnegCoord
        _ = (9897 * t : ℕ) * (2 : ℝ) ^ q := by
          dsimp [A]
          push_cast
          ring
    have hposRe :=
      highBandEtaSpectralCoordinateMagnitude_re_le
        (highBandEtaSpectralFixedPointTermSum q t posTerms)
        ((9897 * t : ℕ) * (2 : ℝ) ^ q) hposScaled
    have hposIm :=
      highBandEtaSpectralCoordinateMagnitude_im_le
        (highBandEtaSpectralFixedPointTermSum q t posTerms)
        ((9897 * t : ℕ) * (2 : ℝ) ^ q) hposScaled
    have hnegRe :=
      highBandEtaSpectralCoordinateMagnitude_re_le
        (highBandEtaSpectralFixedPointTermSum q t negTerms)
        ((9897 * t : ℕ) * (2 : ℝ) ^ q) hnegScaled
    have hnegIm :=
      highBandEtaSpectralCoordinateMagnitude_im_le
        (highBandEtaSpectralFixedPointTermSum q t negTerms)
        ((9897 * t : ℕ) * (2 : ℝ) ^ q) hnegScaled
    exact ⟨
      ⟨
        highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
          (highBandEtaSpectralFixedPointTermSum q t posTerms).re
          (9897 * t) q hposRe,
        highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
          (highBandEtaSpectralFixedPointTermSum q t posTerms).im
          (9897 * t) q hposIm
      ⟩,
      ⟨
        highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
          (highBandEtaSpectralFixedPointTermSum q t negTerms).re
          (9897 * t) q hnegRe,
        highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
          (highBandEtaSpectralFixedPointTermSum q t negTerms).im
          (9897 * t) q hnegIm
      ⟩
    ⟩
  have hposCoordAtFull :=
    highBandEtaSpectralFixedPointTermSum_coordinateMagnitude_le
      q L posTerms A hA hposTerms
  have hnegCoordAtFull :=
    highBandEtaSpectralFixedPointTermSum_coordinateMagnitude_le
      q L negTerms A hA hnegTerms
  have hposSum :
      highBandEtaSpectralCoordinateMagnitude posSum ≤
        (9897 * L : ℕ) * (2 : ℝ) ^ q := by
    calc
      _ ≤ (L : ℝ) * A := by simpa [posSum] using hposCoordAtFull
      _ = (9897 * L : ℕ) * (2 : ℝ) ^ q := by
        dsimp [A]
        push_cast
        ring
  have hnegSum :
      highBandEtaSpectralCoordinateMagnitude negSum ≤
        (9897 * L : ℕ) * (2 : ℝ) ^ q := by
    calc
      _ ≤ (L : ℝ) * A := by simpa [negSum] using hnegCoordAtFull
      _ = (9897 * L : ℕ) * (2 : ℝ) ^ q := by
        dsimp [A]
        push_cast
        ring
  have hinnerCoord' :=
    highBandEtaSpectralCoordinateMagnitude_add_le
      posSum negSum
      ((9897 * L : ℕ) * (2 : ℝ) ^ q)
      ((9897 * L : ℕ) * (2 : ℝ) ^ q) hposSum hnegSum
  have hinnerCoord :
      highBandEtaSpectralCoordinateMagnitude innerSum ≤
        (2 * 9897 * L : ℕ) * (2 : ℝ) ^ q := by
    calc
      _ ≤ (9897 * L : ℕ) * (2 : ℝ) ^ q +
          (9897 * L : ℕ) * (2 : ℝ) ^ q := hinnerCoord'
      _ = (2 * 9897 * L : ℕ) * (2 : ℝ) ^ q := by
        push_cast
        ring
  have hzeroCoord :=
    highBandEtaSpectralZeroModeTerm_coordinateMagnitude_le_of_schedule
      N num den hN hTarget hden hx hbudget hsmall
  have haddInner :=
    highBandEtaSpectralAddRawBitLengths_le
      q posSum negSum (9897 * L) (9897 * L)
      hposSum hnegSum
  have haddOuter :=
    highBandEtaSpectralAddRawBitLengths_le
      q zeroTerm innerSum 1855 (2 * 9897 * L)
      hzeroCoord hinnerCoord
  have hsumBits :=
    highBandEtaSpectralPrimitiveFiniteSumBitLengths_le_of_schedule
      N L num den hN hTarget (by rfl) hden hx hbudget hsmall
  have hfull :
      highBandEtaSpectralRationalOffsetRawBitLengths
        q (6 * highBandEtaSpectralLogBits N + 5)
        num den
        (3 * highBandEtaSpectralDimensionConstant)
        (3 * highBandEtaSpectralDimensionConstant) ∧
      highBandEtaSpectralMulRRawBitLengths q
        (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k 0)
        (highBandEtaSpectralRationalOffsetFixedPoint q num den)
        309 3 ∧
      (∀ m : ℕ, 0 < m → m ≤ L →
        highBandEtaSpectralPrimitiveModeTermFullRawBitLengths
          N m num den) ∧
      (∀ t : ℕ, t ≤ L →
        (highBandEtaSpectralSignedIntegerBitLength
            (highBandEtaSpectralFixedPointTermSum q t posTerms).re ≤
          q + Nat.clog 2 (9897 * t) + 1 ∧
         highBandEtaSpectralSignedIntegerBitLength
            (highBandEtaSpectralFixedPointTermSum q t posTerms).im ≤
          q + Nat.clog 2 (9897 * t) + 1) ∧
        (highBandEtaSpectralSignedIntegerBitLength
            (highBandEtaSpectralFixedPointTermSum q t negTerms).re ≤
          q + Nat.clog 2 (9897 * t) + 1 ∧
         highBandEtaSpectralSignedIntegerBitLength
            (highBandEtaSpectralFixedPointTermSum q t negTerms).im ≤
          q + Nat.clog 2 (9897 * t) + 1)) ∧
      highBandEtaSpectralAddRawBitLengths q posSum negSum
        (9897 * L) (9897 * L) ∧
      highBandEtaSpectralAddRawBitLengths q zeroTerm innerSum
        1855 (2 * 9897 * L) ∧
      (highBandEtaSpectralSignedIntegerBitLength
          (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
            r pArg p0 k L num den).re ≤
        q + Nat.clog 2 (1855 + 19794 * L) + 1 ∧
       highBandEtaSpectralSignedIntegerBitLength
          (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
            r pArg p0 k L num den).im ≤
        q + Nat.clog 2 (1855 + 19794 * L) + 1) := by
    refine ⟨hoffset, hzeroRaw.1, ?_, hprefix, haddInner, haddOuter, ?_⟩
    · exact hmodeRaw
    · simpa [q, r, pArg, p0, k] using hsumBits
  simpa [highBandEtaSpectralPrimitiveFiniteSumCompleteRawBitLengths,
    q, L, r, pArg, p0, k, posTerms, negTerms,
    posSum, negSum, zeroTerm, innerSum] using hfull


/-! ## Support-clamped rational primitive endpoints -/

/-- The rational endpoint represented by the support clamp. The lower
saturated branch is represented by -1 (whose primitive value is zero);
the upper saturated branch evaluates at +1; the interior branch keeps num. -/
def highBandEtaSpectralClampedPrimitiveNumerator
    (num den : ℤ) : ℤ :=
  if num ≤ -den then -den else if den ≤ num then den else num

/-- The effective numerator selected by the support clamp always lies in
the closed interval [-den,den], for positive den. -/
theorem highBandEtaSpectralClampedPrimitiveNumerator_mem
    (num den : ℤ) (hden : 0 < den) :
    -den ≤ highBandEtaSpectralClampedPrimitiveNumerator num den ∧
      highBandEtaSpectralClampedPrimitiveNumerator num den ≤ den := by
  by_cases hlow : num ≤ -den
  · simp [highBandEtaSpectralClampedPrimitiveNumerator, hlow]
    omega
  · by_cases hhigh : den ≤ num
    · simp [highBandEtaSpectralClampedPrimitiveNumerator, hlow, hhigh]
      omega
    · simp [highBandEtaSpectralClampedPrimitiveNumerator, hlow, hhigh]
      omega

/-- The effective support-clamped endpoint has absolute value at most
one after division by its positive denominator. -/
theorem highBandEtaSpectralClampedPrimitiveNumerator_abs_div_le_one
    (num den : ℤ) (hden : 0 < den) :
    |(highBandEtaSpectralClampedPrimitiveNumerator num den : ℝ) /
      (den : ℝ)| ≤ 1 := by
  have hmem :=
    highBandEtaSpectralClampedPrimitiveNumerator_mem num den hden
  have hdenR : 0 < (den : ℝ) := by exact_mod_cast hden
  have hlo :
      -(den : ℝ) ≤
        (highBandEtaSpectralClampedPrimitiveNumerator num den : ℝ) := by
    exact_mod_cast hmem.1
  have hhi :
      (highBandEtaSpectralClampedPrimitiveNumerator num den : ℝ) ≤
        (den : ℝ) := by
    exact_mod_cast hmem.2
  rw [abs_div, abs_of_pos hdenR]
  apply (div_le_iff₀ hdenR).2
  rw [abs_le]
  constructor <;> linarith

/-- The support-clamped endpoint numerator does not exceed the
denominator in absolute magnitude. -/
theorem highBandEtaSpectralClampedPrimitiveNumerator_abs_le
    (num den : ℤ) (hden : 0 < den) :
    |(highBandEtaSpectralClampedPrimitiveNumerator num den : ℝ)| ≤
      (den : ℝ) := by
  have hmem :=
    highBandEtaSpectralClampedPrimitiveNumerator_mem num den hden
  have hlo : -(den : ℝ) ≤
      (highBandEtaSpectralClampedPrimitiveNumerator num den : ℝ) := by
    exact_mod_cast hmem.1
  have hhi :
      (highBandEtaSpectralClampedPrimitiveNumerator num den : ℝ) ≤
        (den : ℝ) := by
    exact_mod_cast hmem.2
  exact abs_le.mpr ⟨by linarith, hhi⟩




/-- Schedule-sized magnitude certificate for the exact integer data of
one trapezoid node. The node numerator is at most 6M and the denominator
is exactly 3M; the analytic schedule gives M=O((log N)^2), hence both
fit in 6 log N plus a fixed number of bits. -/
theorem highBandEtaSpectralKernelNodeIntegerMagnitudeBounds_le_of_schedule
    (N j : ℕ)
    (hN : 8 ≤ N)
    (hj : j < highBandKernelDyadicNodeCount (N : ℝ)) :
    0 < highBandKernelDyadicNodeCount (N : ℝ) ∧
    0 < highBandKernelGridNodeNumerator
      (highBandKernelDyadicNodeCount (N : ℝ)) j ∧
    0 < highBandKernelGridNodeDenominator
      (highBandKernelDyadicNodeCount (N : ℝ)) ∧
    |(highBandKernelGridNodeNumerator
        (highBandKernelDyadicNodeCount (N : ℝ)) j : ℝ)| ≤
      (6 * highBandEtaSpectralDimensionConstant : ℕ) *
        (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) ∧
    |(highBandKernelGridNodeDenominator
        (highBandKernelDyadicNodeCount (N : ℝ)) : ℝ)| ≤
      (3 * highBandEtaSpectralDimensionConstant : ℕ) *
        (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) := by
  let ℓ := highBandEtaSpectralLogBits N
  let S := highBandEtaSpectralScaleParameter N
  let Q := 6 * ℓ + 5
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let C := highBandEtaSpectralDimensionConstant
  have hN2 : 2 ≤ N := by omega
  have hS : S = ℓ + 1 := by rfl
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
  have h2S : 2 * S ≤ Q := by
    dsimp [S, Q, ℓ, highBandEtaSpectralScaleParameter,
      highBandEtaSpectralLogBits]
    omega
  have hpow : 2 ^ (2 * S) ≤ 2 ^ Q :=
    Nat.pow_le_pow_right (by norm_num : 0 < 2) h2S
  have hdim := highBandEtaSpectralScheduleDimensionBounds N hN2
  have hMbound : M ≤ C * 2 ^ Q := by
    calc
      M ≤ C * S ^ 2 := by simpa [M, C, S] using hdim.2.2
      _ ≤ C * 2 ^ (2 * S) :=
        Nat.mul_le_mul_left C hSsq
      _ ≤ C * 2 ^ Q :=
        Nat.mul_le_mul_left C hpow
  have hlogPos : 0 < Real.log (N : ℝ) := by
    apply Real.log_pos
    exact_mod_cast (show 1 < N by omega)
  have hlower := highBandKernelDyadicNodeCount_lower (N : ℝ)
  have hMrealPos :
      (0 : ℝ) < 256 * (Real.log (N : ℝ)) ^ 2 := by
    positivity
  have hMreal : (0 : ℝ) < (M : ℝ) :=
    lt_of_lt_of_le hMrealPos hlower
  have hMpos : 0 < M := by exact_mod_cast hMreal
  have hnodePos :=
    highBandKernelGridNodeNumerator_pos M j hMpos hj
  have hnodeUpper :
      highBandKernelGridNodeNumerator M j ≤ 6 * (M : ℤ) := by
    by_cases hcut : 2 * j ≤ M
    · have hcutZ : 2 * (j : ℤ) ≤ (M : ℤ) := by exact_mod_cast hcut
      have hjZ : (j : ℤ) ≤ (M : ℤ) := by
        exact_mod_cast (Nat.le_of_lt hj)
      simp only [highBandKernelGridNodeNumerator, if_pos hcut]
      omega
    · have hjZ : (j : ℤ) ≤ (M : ℤ) := by
        exact_mod_cast (Nat.le_of_lt hj)
      simp only [highBandKernelGridNodeNumerator, if_neg hcut]
      omega
  have hMrealBound : (M : ℝ) ≤ (C : ℝ) * (2 : ℝ) ^ Q := by
    exact_mod_cast hMbound
  have hnodeRealNonneg :
      0 ≤ (highBandKernelGridNodeNumerator M j : ℝ) := by
    exact_mod_cast (le_of_lt hnodePos)
  have hnodeBound :
      |(highBandKernelGridNodeNumerator M j : ℝ)| ≤
        (6 * C : ℕ) * (2 : ℝ) ^ Q := by
    calc
      _ = (highBandKernelGridNodeNumerator M j : ℝ) :=
        abs_of_nonneg hnodeRealNonneg
      _ ≤ 6 * (M : ℝ) := by exact_mod_cast hnodeUpper
      _ ≤ 6 * (C : ℝ) * (2 : ℝ) ^ Q :=
        (mul_le_mul_of_nonneg_left hMrealBound
          (by norm_num : (0 : ℝ) ≤ 6)).trans_eq (by ring)
      _ = (6 * C : ℕ) * (2 : ℝ) ^ Q := by
        push_cast
        ring
  have hdenPos :=
    highBandKernelGridNodeDenominator_pos M hMpos
  have hdenEq :
      (highBandKernelGridNodeDenominator M : ℝ) =
        3 * (M : ℝ) := by
    change ((3 * (M : ℤ) : ℤ) : ℝ) = 3 * (M : ℝ)
    push_cast
    ring
  have hMrealNonneg : 0 ≤ (M : ℝ) := by positivity
  have hdenNonneg : 0 ≤ 3 * (M : ℝ) :=
    mul_nonneg (by norm_num) hMrealNonneg
  have hdenBound :
      |(highBandKernelGridNodeDenominator M : ℝ)| ≤
        (3 * C : ℕ) * (2 : ℝ) ^ Q := by
    rw [hdenEq, abs_of_nonneg hdenNonneg]
    calc
      3 * (M : ℝ) ≤ 3 * (C : ℝ) * (2 : ℝ) ^ Q :=
        (mul_le_mul_of_nonneg_left hMrealBound
          (by norm_num : (0 : ℝ) ≤ 3)).trans_eq (by ring)
      _ = (3 * C : ℕ) * (2 : ℝ) ^ Q := by
        push_cast
        ring
  refine ⟨hMpos, hnodePos, hdenPos, ?_, ?_⟩
  · change |(highBandKernelGridNodeNumerator M j : ℝ)| ≤
      (6 * C : ℕ) * (2 : ℝ) ^ Q
    exact hnodeBound
  · change |(highBandKernelGridNodeDenominator M : ℝ)| ≤
      (3 * C : ℕ) * (2 : ℝ) ^ Q
    exact hdenBound




/-- Every raw integer stage that constructs a scheduled node weight's
rational endpoints, clamp arguments, zero-mode offsets, and reciprocal
square. The two affine primitive endpoints use coefficients 51 and 33;
after clamping, both offset divisions have numerator and denominator
bounded by the common 3D node envelope. -/
abbrev highBandEtaSpectralKernelNodeWeightArithmeticRawBitLengths
    (N j : ℕ) : Prop :=
  let Q := 6 * highBandEtaSpectralLogBits N + 5
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let n := highBandKernelGridNodeNumerator M j
  let d := highBandKernelGridNodeDenominator M
  let u := 6 * n - 5 * d
  let l := 3 * n - 5 * d
  let eu := highBandEtaSpectralClampedPrimitiveNumerator u d
  let el := highBandEtaSpectralClampedPrimitiveNumerator l d
  highBandEtaSpectralSignedIntegerBitLength u ≤
    Q + Nat.clog 2 (51 * highBandEtaSpectralDimensionConstant) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength l ≤
    Q + Nat.clog 2 (33 * highBandEtaSpectralDimensionConstant) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength (u + d) ≤
    Q + Nat.clog 2 (54 * highBandEtaSpectralDimensionConstant) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength (d - u) ≤
    Q + Nat.clog 2 (54 * highBandEtaSpectralDimensionConstant) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength (l + d) ≤
    Q + Nat.clog 2 (36 * highBandEtaSpectralDimensionConstant) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength (d - l) ≤
    Q + Nat.clog 2 (36 * highBandEtaSpectralDimensionConstant) + 1 ∧
  highBandEtaSpectralRationalOffsetRawBitLengths
    (highBandEtaSpectralOutputBits N) Q eu d
    (3 * highBandEtaSpectralDimensionConstant)
    (3 * highBandEtaSpectralDimensionConstant) ∧
  highBandEtaSpectralRationalOffsetRawBitLengths
    (highBandEtaSpectralOutputBits N) Q el d
    (3 * highBandEtaSpectralDimensionConstant)
    (3 * highBandEtaSpectralDimensionConstant) ∧
  highBandEtaSpectralReciprocalSquareRawBitLengths
    (highBandEtaSpectralOutputBits N) Q n d
    (6 * highBandEtaSpectralDimensionConstant)
    (3 * highBandEtaSpectralDimensionConstant)

/-- Raw-width certificate for the two affine endpoint calculations and
the three rational divisions performed by a node-weight computation. -/
theorem highBandEtaSpectralKernelNodeWeightArithmeticRawBitLengths_le_of_schedule
    (N j : ℕ)
    (hN : 8 ≤ N)
    (hj : j < highBandKernelDyadicNodeCount (N : ℝ)) :
    highBandEtaSpectralKernelNodeWeightArithmeticRawBitLengths N j := by
  let ℓ := highBandEtaSpectralLogBits N
  let Q := 6 * ℓ + 5
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let n := highBandKernelGridNodeNumerator M j
  let d := highBandKernelGridNodeDenominator M
  let u := 6 * n - 5 * d
  let l := 3 * n - 5 * d
  let eu := highBandEtaSpectralClampedPrimitiveNumerator u d
  let el := highBandEtaSpectralClampedPrimitiveNumerator l d
  let C := highBandEtaSpectralDimensionConstant
  have hnode :=
    highBandEtaSpectralKernelNodeIntegerMagnitudeBounds_le_of_schedule
      N j hN hj
  rcases hnode with ⟨hM, hnpos, hdpos, hnBound, hdBound⟩
  have hnAbs := hnBound
  have hdAbs := hdBound
  have huAbs :
      |(u : ℝ)| ≤ (51 * C : ℕ) * (2 : ℝ) ^ Q := by
    dsimp [u, n, d]
    calc
      _ = |6 * (highBandKernelGridNodeNumerator M j : ℝ) -
            5 * (highBandKernelGridNodeDenominator M : ℝ)| := by
          push_cast
          rfl
      _ ≤ |6 * (highBandKernelGridNodeNumerator M j : ℝ)| +
            |5 * (highBandKernelGridNodeDenominator M : ℝ)| :=
          highBandEtaSpectralRealAbsSub_le
            (6 * (highBandKernelGridNodeNumerator M j : ℝ))
            (5 * (highBandKernelGridNodeDenominator M : ℝ))
      _ = 6 * |(highBandKernelGridNodeNumerator M j : ℝ)| +
            5 * |(highBandKernelGridNodeDenominator M : ℝ)| := by
          rw [abs_mul, abs_mul]
          norm_num
      _ ≤ 6 * ((6 * C : ℕ) * (2 : ℝ) ^ Q) +
            5 * ((3 * C : ℕ) * (2 : ℝ) ^ Q) :=
        add_le_add
          (mul_le_mul_of_nonneg_left hnAbs (by norm_num))
          (mul_le_mul_of_nonneg_left hdAbs (by norm_num))
      _ = (51 * C : ℕ) * (2 : ℝ) ^ Q := by
        push_cast
        ring
  have hlAbs :
      |(l : ℝ)| ≤ (33 * C : ℕ) * (2 : ℝ) ^ Q := by
    dsimp [l, n, d]
    calc
      _ = |3 * (highBandKernelGridNodeNumerator M j : ℝ) -
            5 * (highBandKernelGridNodeDenominator M : ℝ)| := by
          push_cast
          rfl
      _ ≤ |3 * (highBandKernelGridNodeNumerator M j : ℝ)| +
            |5 * (highBandKernelGridNodeDenominator M : ℝ)| :=
          highBandEtaSpectralRealAbsSub_le
            (3 * (highBandKernelGridNodeNumerator M j : ℝ))
            (5 * (highBandKernelGridNodeDenominator M : ℝ))
      _ = 3 * |(highBandKernelGridNodeNumerator M j : ℝ)| +
            5 * |(highBandKernelGridNodeDenominator M : ℝ)| := by
          rw [abs_mul, abs_mul]
          norm_num
      _ ≤ 3 * ((6 * C : ℕ) * (2 : ℝ) ^ Q) +
            5 * ((3 * C : ℕ) * (2 : ℝ) ^ Q) :=
        add_le_add
          (mul_le_mul_of_nonneg_left hnAbs (by norm_num))
          (mul_le_mul_of_nonneg_left hdAbs (by norm_num))
      _ = (33 * C : ℕ) * (2 : ℝ) ^ Q := by
        push_cast
        ring
  have huBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      u (51 * C) Q huAbs
  have hlBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      l (33 * C) Q hlAbs
  have huPlusDAbs :
      |((u + d : ℤ) : ℝ)| ≤
        (54 * C : ℕ) * (2 : ℝ) ^ Q := by
    calc
      _ ≤ |(u : ℝ)| + |(d : ℝ)| := by
        rw [Int.cast_add]
        exact highBandEtaSpectralRealAbsAdd_le _ _
      _ ≤ (51 * C : ℕ) * (2 : ℝ) ^ Q +
            (3 * C : ℕ) * (2 : ℝ) ^ Q :=
        add_le_add huAbs hdAbs
      _ = (54 * C : ℕ) * (2 : ℝ) ^ Q := by
        push_cast
        ring
  have hdSubUAbs :
      |((d - u : ℤ) : ℝ)| ≤
        (54 * C : ℕ) * (2 : ℝ) ^ Q := by
    calc
      _ ≤ |(d : ℝ)| + |(u : ℝ)| := by
        rw [Int.cast_sub]
        exact highBandEtaSpectralRealAbsSub_le (d : ℝ) (u : ℝ)
      _ ≤ (3 * C : ℕ) * (2 : ℝ) ^ Q +
            (51 * C : ℕ) * (2 : ℝ) ^ Q :=
        add_le_add hdAbs huAbs
      _ = (54 * C : ℕ) * (2 : ℝ) ^ Q := by
        push_cast
        ring
  have hlPlusDAbs :
      |((l + d : ℤ) : ℝ)| ≤
        (36 * C : ℕ) * (2 : ℝ) ^ Q := by
    calc
      _ ≤ |(l : ℝ)| + |(d : ℝ)| := by
        rw [Int.cast_add]
        exact highBandEtaSpectralRealAbsAdd_le _ _
      _ ≤ (33 * C : ℕ) * (2 : ℝ) ^ Q +
            (3 * C : ℕ) * (2 : ℝ) ^ Q :=
        add_le_add hlAbs hdAbs
      _ = (36 * C : ℕ) * (2 : ℝ) ^ Q := by
        push_cast
        ring
  have hdSubLAbs :
      |((d - l : ℤ) : ℝ)| ≤
        (36 * C : ℕ) * (2 : ℝ) ^ Q := by
    calc
      _ ≤ |(d : ℝ)| + |(l : ℝ)| := by
        rw [Int.cast_sub]
        exact highBandEtaSpectralRealAbsSub_le (d : ℝ) (l : ℝ)
      _ ≤ (3 * C : ℕ) * (2 : ℝ) ^ Q +
            (33 * C : ℕ) * (2 : ℝ) ^ Q :=
        add_le_add hdAbs hlAbs
      _ = (36 * C : ℕ) * (2 : ℝ) ^ Q := by
        push_cast
        ring
  have huPlusDBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (u + d) (54 * C) Q huPlusDAbs
  have hdSubUBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (d - u) (54 * C) Q hdSubUAbs
  have hlPlusDBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (l + d) (36 * C) Q hlPlusDAbs
  have hdSubLBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (d - l) (36 * C) Q hdSubLAbs
  have heuAbs :=
    highBandEtaSpectralClampedPrimitiveNumerator_abs_le u d hdpos
  have helAbs :=
    highBandEtaSpectralClampedPrimitiveNumerator_abs_le l d hdpos
  have hdRealPos : 0 < (d : ℝ) := by exact_mod_cast hdpos
  have hdBoundReal :
      (d : ℝ) ≤ (3 * C : ℕ) * (2 : ℝ) ^ Q := by
    rw [← abs_of_pos hdRealPos]
    exact hdAbs
  have heuBound :
      |(eu : ℝ)| ≤ (3 * C : ℕ) * (2 : ℝ) ^ Q :=
    heuAbs.trans hdBoundReal
  have helBound :
      |(el : ℝ)| ≤ (3 * C : ℕ) * (2 : ℝ) ^ Q :=
    helAbs.trans hdBoundReal
  have hoffUpper :=
    highBandEtaSpectralRationalOffsetRawBitLengths_le
      (highBandEtaSpectralOutputBits N) Q eu d
      (3 * C) (3 * C) heuBound hdAbs hdpos
  have hoffLower :=
    highBandEtaSpectralRationalOffsetRawBitLengths_le
      (highBandEtaSpectralOutputBits N) Q el d
      (3 * C) (3 * C) helBound hdAbs hdpos
  have hrecip :=
    highBandEtaSpectralReciprocalSquareRawBitLengths_le
      (highBandEtaSpectralOutputBits N) Q n d
      (6 * C) (3 * C)
      (by
        have hnOne : (1 : ℤ) ≤
            highBandKernelGridNodeNumerator M j := by
          have h : 0 < highBandKernelGridNodeNumerator M j := hnpos
          simpa using Int.add_one_le_iff.mpr h
        exact_mod_cast hnOne)
      hdAbs hnAbs
  exact ⟨huBits, hlBits, huPlusDBits, hdSubUBits,
    hlPlusDBits, hdSubLBits, hoffUpper, hoffLower, hrecip⟩




/-- The actual node reciprocal-square word has uniformly bounded
coordinates. The exact node v lies in [2/3,2], so (1/v)^2≤9/4; the
fixed-point division contributes at most one half ulp. -/
theorem highBandEtaSpectralKernelNodeReciprocalSquareCoordinateMagnitude_le_of_schedule
    (N j : ℕ)
    (hN : 8 ≤ N)
    (hj : j < highBandKernelDyadicNodeCount (N : ℝ)) :
    highBandEtaSpectralCoordinateMagnitude
      (highBandEtaSpectralReciprocalSquareFixedPoint
        (highBandEtaSpectralOutputBits N)
        (highBandKernelGridNodeNumerator
          (highBandKernelDyadicNodeCount (N : ℝ)) j)
        (highBandKernelGridNodeDenominator
          (highBandKernelDyadicNodeCount (N : ℝ))) )
      ≤ 3 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let n := highBandKernelGridNodeNumerator M j
  let d := highBandKernelGridNodeDenominator M
  let q := highBandEtaSpectralOutputBits N
  let v := highBandKernelGridNodeCoordinate M j
  have hnode :=
    highBandEtaSpectralKernelNodeIntegerMagnitudeBounds_le_of_schedule
      N j hN hj
  rcases hnode with ⟨hM, hnpos, hdpos, _hnBound, _hdBound⟩
  have hvMem := highBandKernelGridNodeCoordinate_mem M j
  have hvlo : (2 / 3 : ℝ) ≤ v := by simpa [v] using hvMem.1
  have hvhi : v ≤ 2 := by simpa [v] using hvMem.2
  have hvNode :
      v = (n : ℝ) / (d : ℝ) := by
    simpa [v, n, d] using
      highBandKernelGridNodeCoordinate_eq_rational M j hM hj
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hnpos
  have hdR : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hdpos
  have hvPos : 0 < v :=
    lt_of_lt_of_le (by norm_num : (0 : ℝ) < 2 / 3) hvlo
  have hinvEq : (d : ℝ) / (n : ℝ) = 1 / v := by
    rw [hvNode]
    field_simp [ne_of_gt hdR, ne_of_gt hnR]
  have hinvPos : 0 < (d : ℝ) / (n : ℝ) := by positivity
  have hinvLe : (d : ℝ) / (n : ℝ) ≤ 3 / 2 := by
    rw [hinvEq]
    apply (div_le_iff₀ hvPos).2
    nlinarith [hvlo]
  have htargetNorm :
      ‖((((d : ℝ) / (n : ℝ)) ^ 2 : ℝ) : ℂ)‖ ≤ 9 / 4 := by
    rw [Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg (sq_nonneg ((d : ℝ) / (n : ℝ)))]
    nlinarith [hinvLe]
  have herror :=
    highBandEtaSpectralReciprocalSquareFixedPoint_error
      q n d (by
        have hnOne : (1 : ℤ) ≤ n := by
          simpa using Int.add_one_le_iff.mpr hnpos
        exact hnOne)
  have hqPow : (1 : ℝ) ≤ (2 : ℝ) ^ q :=
    one_le_pow₀ (by norm_num)
  have hsmall :
      1 / (2 * (2 : ℝ) ^ q) ≤ 1 / 2 := by
    apply (div_le_iff₀
      (by positivity : (0 : ℝ) < 2 * (2 : ℝ) ^ q)).2
    nlinarith [hqPow]
  have hvalNorm :
      ‖GFx.val q
          (highBandEtaSpectralReciprocalSquareFixedPoint q n d)‖ ≤ 3 := by
    calc
      _ = ‖((((d : ℝ) / (n : ℝ)) ^ 2 : ℝ) : ℂ) +
          (GFx.val q
              (highBandEtaSpectralReciprocalSquareFixedPoint q n d) -
            ((((d : ℝ) / (n : ℝ)) ^ 2 : ℝ) : ℂ))‖ := by
              congr 1
              ring
      _ ≤ ‖((((d : ℝ) / (n : ℝ)) ^ 2 : ℝ) : ℂ)‖ +
          ‖GFx.val q
              (highBandEtaSpectralReciprocalSquareFixedPoint q n d) -
            ((((d : ℝ) / (n : ℝ)) ^ 2 : ℝ) : ℂ)‖ :=
        norm_add_le _ _
      _ ≤ 9 / 4 + 1 / (2 * (2 : ℝ) ^ q) :=
        add_le_add htargetNorm herror
      _ ≤ 9 / 4 + 1 / 2 := by
        nlinarith [hsmall]
      _ ≤ 3 := by norm_num
  simpa [M, n, d, q] using
    highBandEtaSpectralCoordinateMagnitude_le_of_val_norm
      q (highBandEtaSpectralReciprocalSquareFixedPoint q n d) 3 hvalNorm




/-- Full final-stage raw ledger for a scheduled kernel node weight:
endpoint affine/clamp/offset arithmetic, reciprocal-square division,
the exact subtraction of the two primitive values, and the final rounded
complex multiplication. -/
abbrev highBandEtaSpectralKernelNodeWeightFinalRawBitLengths
    (N j : ℕ) : Prop :=
  let r := highBandEtaSpectralGridExponent N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let L := highBandEtaSpectralPrimitiveCutoff N
  let q := highBandEtaSpectralOutputBits N
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let n := highBandKernelGridNodeNumerator M j
  let d := highBandKernelGridNodeDenominator M
  let u := 6 * n - 5 * d
  let l := 3 * n - 5 * d
  let upper := highBandEtaSpectralPrimitiveRealFixedPoint
    r pArg p0 k L u d
  let lower := highBandEtaSpectralPrimitiveRealFixedPoint
    r pArg p0 k L l d
  let difference := GFx.sub upper lower
  let reciprocal := highBandEtaSpectralReciprocalSquareFixedPoint q n d
  let A := 1855 + 19794 * L
  highBandEtaSpectralKernelNodeWeightArithmeticRawBitLengths N j ∧
  highBandEtaSpectralSubRawBitLengths q upper lower A A ∧
  highBandEtaSpectralMulRRawBitLengths q difference reciprocal
    (2 * A) 3 ∧
  highBandEtaSpectralMulRCoordinateBitLengths q difference reciprocal
    (2 * A) 3

/-- All raw integer widths in the generated final node-weight computation
are bounded for all sufficiently large N, uniformly over the trapezoid
nodes. The primitive values use the existing support-clamped coordinate
bound; their exact subtraction and the final rounded product are then
charged with explicit input envelopes. -/
theorem highBandEtaSpectralKernelNodeWeightFinalRawBitLengths_eventually :
    ∃ N₀ : ℕ, 1024 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        ∀ j, j < highBandKernelDyadicNodeCount (N : ℝ) →
          highBandEtaSpectralKernelNodeWeightFinalRawBitLengths N j := by
  obtain ⟨Nprim, hNprim, hprimitive⟩ :=
    highBandEtaSpectralPrimitiveFiniteSumClamped_coordinateMagnitude_eventually
  let N₀ := max Nprim 1024
  have hN₀ : 1024 ≤ N₀ := by
    dsimp [N₀]
    exact le_max_right _ _
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN j hj
  have hNbase : 1024 ≤ N :=
    le_trans hN₀ hN
  let r := highBandEtaSpectralGridExponent N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let L := highBandEtaSpectralPrimitiveCutoff N
  let q := highBandEtaSpectralOutputBits N
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let n := highBandKernelGridNodeNumerator M j
  let d := highBandKernelGridNodeDenominator M
  let u := 6 * n - 5 * d
  let l := 3 * n - 5 * d
  let upper := highBandEtaSpectralPrimitiveRealFixedPoint
    r pArg p0 k L u d
  let lower := highBandEtaSpectralPrimitiveRealFixedPoint
    r pArg p0 k L l d
  let difference := GFx.sub upper lower
  let reciprocal := highBandEtaSpectralReciprocalSquareFixedPoint q n d
  let A := 1855 + 19794 * L
  have hnode :=
    highBandEtaSpectralKernelNodeIntegerMagnitudeBounds_le_of_schedule
      N j (by omega) hj
  rcases hnode with ⟨hM, hnpos, hdpos, _hnBound, _hdBound⟩
  have hupperPrimitive :=
    hprimitive N (le_trans (le_max_left _ _) hN)
      u d hdpos
  have hlowerPrimitive :=
    hprimitive N (le_trans (le_max_left _ _) hN)
      l d hdpos
  have hupperPrimitive' :
      highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
          r pArg p0 k L u d) ≤
        (A : ℝ) * (2 : ℝ) ^ q := by
    simpa [A, q, L] using hupperPrimitive
  have hlowerPrimitive' :
      highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
          r pArg p0 k L l d) ≤
        (A : ℝ) * (2 : ℝ) ^ q := by
    simpa [A, q, L] using hlowerPrimitive
  have hupperRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
        r pArg p0 k L u d)
      ((A : ℝ) * (2 : ℝ) ^ q) hupperPrimitive'
  have hlowerRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
        r pArg p0 k L l d)
      ((A : ℝ) * (2 : ℝ) ^ q) hlowerPrimitive'
  have hupperCoord :
      highBandEtaSpectralCoordinateMagnitude upper ≤
        (A : ℝ) * (2 : ℝ) ^ q := by
    simpa [upper, highBandEtaSpectralPrimitiveRealFixedPoint,
      highBandEtaSpectralCoordinateMagnitude] using hupperRe
  have hlowerCoord :
      highBandEtaSpectralCoordinateMagnitude lower ≤
        (A : ℝ) * (2 : ℝ) ^ q := by
    simpa [lower, highBandEtaSpectralPrimitiveRealFixedPoint,
      highBandEtaSpectralCoordinateMagnitude] using hlowerRe
  have hsubCoord' :=
    highBandEtaSpectralCoordinateMagnitude_sub_le
      upper lower ((A : ℝ) * (2 : ℝ) ^ q)
      ((A : ℝ) * (2 : ℝ) ^ q) hupperCoord hlowerCoord
  have hsubCoord :
      highBandEtaSpectralCoordinateMagnitude difference ≤
        (2 * A : ℕ) * (2 : ℝ) ^ q := by
    calc
      _ ≤ (A : ℝ) * (2 : ℝ) ^ q +
            (A : ℝ) * (2 : ℝ) ^ q := hsubCoord'
      _ = (2 * A : ℕ) * (2 : ℝ) ^ q := by
        push_cast
        ring
  have hrecipCoord :=
    highBandEtaSpectralKernelNodeReciprocalSquareCoordinateMagnitude_le_of_schedule
      N j (by omega) hj
  have hsubRaw :=
    highBandEtaSpectralSubRawBitLengths_le
      q upper lower A A hupperCoord hlowerCoord
  have hmulRaw :=
    highBandEtaSpectralMulRRawBitLengths_le
      q difference reciprocal (2 * A) 3 hsubCoord hrecipCoord
  have hmulCoord :=
    highBandEtaSpectralMulRCoordinateBitLengths_le
      q difference reciprocal (2 * A) 3 hsubCoord hrecipCoord
  have harithmetic :=
    highBandEtaSpectralKernelNodeWeightArithmeticRawBitLengths_le_of_schedule
      N j (by omega) hj
  simpa [highBandEtaSpectralKernelNodeWeightFinalRawBitLengths,
    r, pArg, p0, k, L, q, M, n, d, u, l, upper, lower,
    difference, reciprocal, A] using
    (show
      highBandEtaSpectralKernelNodeWeightArithmeticRawBitLengths N j ∧
      highBandEtaSpectralSubRawBitLengths q upper lower A A ∧
      highBandEtaSpectralMulRRawBitLengths q difference reciprocal
        (2 * A) 3 ∧
      highBandEtaSpectralMulRCoordinateBitLengths q difference reciprocal
        (2 * A) 3 from
      ⟨harithmetic, hsubRaw, hmulRaw, hmulCoord⟩)




/-- All rational phases generated by the two support-clamped primitive
endpoints at one node. For every retained signed Fourier mode, this
includes both endpoints and the common -1 anchor. -/
abbrev highBandEtaSpectralKernelNodeWeightPrimitivePhasesRawBitLengths
    (N j : ℕ) : Prop :=
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let n := highBandKernelGridNodeNumerator M j
  let d := highBandKernelGridNodeDenominator M
  let u := 6 * n - 5 * d
  let l := 3 * n - 5 * d
  let eu := highBandEtaSpectralClampedPrimitiveNumerator u d
  let el := highBandEtaSpectralClampedPrimitiveNumerator l d
  ∀ m : ℤ, |(m : ℝ)| ≤
      (highBandEtaSpectralPrimitiveCutoff N : ℝ) →
    highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths
      N eu d m ∧
    highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths
      N el d m ∧
    highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths
      N (-d) d m

/-- Every retained-mode phase used in the two clamped primitive endpoint
tables has the full raw integer-width certificate. The support clamp
supplies |endpoint|≤1, while the retained-mode precision contract supplies
the phase range, angle, and repeated-squaring bounds. -/
theorem highBandEtaSpectralKernelNodeWeightPrimitivePhasesRawBitLengths_le_of_schedule
    (N j : ℕ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hj : j < highBandKernelDyadicNodeCount (N : ℝ)) :
    highBandEtaSpectralKernelNodeWeightPrimitivePhasesRawBitLengths N j := by
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let n := highBandKernelGridNodeNumerator M j
  let d := highBandKernelGridNodeDenominator M
  let u := 6 * n - 5 * d
  let l := 3 * n - 5 * d
  let eu := highBandEtaSpectralClampedPrimitiveNumerator u d
  let el := highBandEtaSpectralClampedPrimitiveNumerator l d
  have hnode :=
    highBandEtaSpectralKernelNodeIntegerMagnitudeBounds_le_of_schedule
      N j hN hj
  rcases hnode with ⟨_hM, _hnpos, hdpos, _hnBound, hdBound⟩
  have heuAbs :=
    highBandEtaSpectralClampedPrimitiveNumerator_abs_le u d hdpos
  have helAbs :=
    highBandEtaSpectralClampedPrimitiveNumerator_abs_le l d hdpos
  have hdRealPos : 0 < (d : ℝ) := by exact_mod_cast hdpos
  have hdBoundReal :
      (d : ℝ) ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) := by
    rw [← abs_of_pos hdRealPos]
    exact hdBound
  have heuBound :
      |(eu : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) :=
    heuAbs.trans hdBoundReal
  have helBound :
      |(el : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) :=
    helAbs.trans hdBoundReal
  have hanchorBound :
      |((-d : ℤ) : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) := by
    rw [Int.cast_neg, abs_neg]
    exact hdBound
  have heuRatio :
      |(eu : ℝ) / (d : ℝ)| ≤ 1 := by
    change
      |(highBandEtaSpectralClampedPrimitiveNumerator u d : ℝ) /
        (d : ℝ)| ≤ 1
    exact highBandEtaSpectralClampedPrimitiveNumerator_abs_div_le_one
      u d hdpos
  have helRatio :
      |(el : ℝ) / (d : ℝ)| ≤ 1 := by
    change
      |(highBandEtaSpectralClampedPrimitiveNumerator l d : ℝ) /
        (d : ℝ)| ≤ 1
    exact highBandEtaSpectralClampedPrimitiveNumerator_abs_div_le_one
      l d hdpos
  have hanchorRatio :
      |((-d : ℤ) : ℝ) / (d : ℝ)| ≤ 1 := by
    have hratio : (-(d : ℝ)) / (d : ℝ) = -1 := by
      field_simp [ne_of_gt hdRealPos]
    rw [Int.cast_neg, hratio]
    norm_num
  intro m hm
  have hUpper :=
    highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths_le_of_schedule
      N eu d m hN hTarget hdpos heuRatio heuBound hdBound hm
  have hLower :=
    highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths_le_of_schedule
      N el d m hN hTarget hdpos helRatio helBound hdBound hm
  have hAnchor :=
    highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths_le_of_schedule
      N (-d) d m hN hTarget hdpos hanchorRatio hanchorBound hdBound hm
  exact ⟨hUpper, hLower, hAnchor⟩




/-- Complete per-node raw ledger, including every retained-mode rational
phase in the two primitive endpoint sums as well as the final node-weight
arithmetic and rounded product. -/
abbrev highBandEtaSpectralKernelNodeWeightCompleteRawBitLengths
    (N j : ℕ) : Prop :=
  highBandEtaSpectralKernelNodeWeightFinalRawBitLengths N j ∧
  highBandEtaSpectralKernelNodeWeightPrimitivePhasesRawBitLengths N j

/-- The complete raw integer-stage ledger for every generated kernel node
holds uniformly for all sufficiently large N. This combines the two
support-clamped primitive endpoint phase tables with endpoint/offset
arithmetic, reciprocal-square division, subtraction, and final mulR. -/
theorem highBandEtaSpectralKernelNodeWeightCompleteRawBitLengths_eventually :
    ∃ N₀ : ℕ, 1024 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        ∀ j, j < highBandKernelDyadicNodeCount (N : ℝ) →
          highBandEtaSpectralKernelNodeWeightCompleteRawBitLengths N j := by
  obtain ⟨Nfinal, hNfinal, hfinal⟩ :=
    highBandEtaSpectralKernelNodeWeightFinalRawBitLengths_eventually
  obtain ⟨Ntarget, hNtarget, htarget⟩ :=
    highBandEtaSpectralGridTarget_eventually_le_sixth_power
  let N₀ := max Nfinal Ntarget
  have hN₀ : 1024 ≤ N₀ := by
    dsimp [N₀]
    exact le_trans hNfinal (le_max_left _ _)
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN j hj
  have hNfinalBound : Nfinal ≤ N :=
    le_trans (le_max_left _ _) hN
  have hNtargetBound : Ntarget ≤ N :=
    le_trans (le_max_right _ _) hN
  have hTarget := htarget N hNtargetBound
  have hbase : 8 ≤ N := by omega
  have hfinalNode := hfinal N hNfinalBound j hj
  have hphaseNode :=
    highBandEtaSpectralKernelNodeWeightPrimitivePhasesRawBitLengths_le_of_schedule
      N j hbase hTarget hj
  exact ⟨hfinalNode, hphaseNode⟩




/-- Both support-clamped primitive endpoint tables at one trapezoid node
have complete raw integer ledgers, including all retained modes and every
finite-sum accumulator prefix. -/
abbrev highBandEtaSpectralKernelNodeWeightPrimitiveSumsCompleteRawBitLengths
    (N j : ℕ) : Prop :=
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let n := highBandKernelGridNodeNumerator M j
  let d := highBandKernelGridNodeDenominator M
  let u := 6 * n - 5 * d
  let l := 3 * n - 5 * d
  highBandEtaSpectralPrimitiveFiniteSumCompleteRawBitLengths
    N (highBandEtaSpectralClampedPrimitiveNumerator u d) d ∧
  highBandEtaSpectralPrimitiveFiniteSumCompleteRawBitLengths
    N (highBandEtaSpectralClampedPrimitiveNumerator l d) d

/-- The full primitive finite-sum ledgers hold for both clamped rational
endpoints at every sufficiently large scheduled trapezoid node. -/
theorem highBandEtaSpectralKernelNodeWeightPrimitiveSumsCompleteRawBitLengths_eventually :
    ∃ N₀ : ℕ, 1024 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        ∀ j, j < highBandKernelDyadicNodeCount (N : ℝ) →
          highBandEtaSpectralKernelNodeWeightPrimitiveSumsCompleteRawBitLengths
            N j := by
  obtain ⟨Nprecision, hNprecision, hcontract⟩ :=
    highBandEtaSpectralCompletePrimitivePrecisionContract_eventually
  let N₀ := max Nprecision 1024
  have hN₀ : 1024 ≤ N₀ := by
    dsimp [N₀]
    exact le_max_right _ _
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN j hj
  have hNprecision' : Nprecision ≤ N :=
    le_trans (le_max_left _ _) hN
  have hprecision := hcontract N hNprecision'
  rcases hprecision with ⟨hTarget, _hcutoff, hbudgetRaw, hsmallRaw⟩
  have hNbase : 1024 ≤ N :=
    le_trans hN₀ hN
  have hbudget :
      (4 : ℝ) ^
          (2 * highBandEtaSpectralArgumentBits N) *
          (2 * ((highBandEtaSpectralOutputBits N : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ highBandEtaSpectralOutputBits N /
          (2 : ℝ) ^ highBandEtaSpectralArgumentBits N := by
    simpa [highBandEtaSpectralOutputBits] using hbudgetRaw
  have hsmall :
      GFx.bumpMassFourierGridError
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralOutputBits N) ≤ 1 / 8 := by
    simpa [highBandEtaSpectralOutputBits] using hsmallRaw
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let n := highBandKernelGridNodeNumerator M j
  let d := highBandKernelGridNodeDenominator M
  let u := 6 * n - 5 * d
  let l := 3 * n - 5 * d
  let eu := highBandEtaSpectralClampedPrimitiveNumerator u d
  let el := highBandEtaSpectralClampedPrimitiveNumerator l d
  have hnode :=
    highBandEtaSpectralKernelNodeIntegerMagnitudeBounds_le_of_schedule
      N j (by omega) hj
  rcases hnode with ⟨_hM, _hnpos, hdpos, _hnBound, hdBound⟩
  have hdRealPos : 0 < (d : ℝ) := by exact_mod_cast hdpos
  have hdBoundD :
      |(d : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) := by
    change
      |(highBandKernelGridNodeDenominator
        (highBandKernelDyadicNodeCount (N : ℝ)) : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5)
    exact hdBound
  have hdBoundReal :
      (d : ℝ) ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) := by
    rw [← abs_of_pos hdRealPos]
    exact hdBoundD
  have heuBound :
      |(eu : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) := by
    have hclamp :=
      highBandEtaSpectralClampedPrimitiveNumerator_abs_le u d hdpos
    exact hclamp.trans hdBoundReal
  have helBound :
      |(el : ℝ)| ≤
        (3 * highBandEtaSpectralDimensionConstant : ℕ) *
          (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) := by
    have hclamp :=
      highBandEtaSpectralClampedPrimitiveNumerator_abs_le l d hdpos
    exact hclamp.trans hdBoundReal
  have heuRatio :
      |(eu : ℝ) / (d : ℝ)| ≤ 1 := by
    change
      |(highBandEtaSpectralClampedPrimitiveNumerator u d : ℝ) /
        (d : ℝ)| ≤ 1
    exact highBandEtaSpectralClampedPrimitiveNumerator_abs_div_le_one
      u d hdpos
  have helRatio :
      |(el : ℝ) / (d : ℝ)| ≤ 1 := by
    change
      |(highBandEtaSpectralClampedPrimitiveNumerator l d : ℝ) /
        (d : ℝ)| ≤ 1
    exact highBandEtaSpectralClampedPrimitiveNumerator_abs_div_le_one
      l d hdpos
  have hupper :=
    highBandEtaSpectralPrimitiveFiniteSumCompleteRawBitLengths_le_of_schedule
      N eu d hNbase hTarget hdpos heuRatio heuBound
      hdBoundD hbudget hsmall
  have hlower :=
    highBandEtaSpectralPrimitiveFiniteSumCompleteRawBitLengths_le_of_schedule
      N el d hNbase hTarget hdpos helRatio helBound
      hdBoundD hbudget hsmall
  change
    highBandEtaSpectralPrimitiveFiniteSumCompleteRawBitLengths N eu d ∧
    highBandEtaSpectralPrimitiveFiniteSumCompleteRawBitLengths N el d
  exact ⟨hupper, hlower⟩

/-- Total per-node raw ledger: the already-complete node weight arithmetic
and the two complete support-clamped primitive finite sums. -/
abbrev highBandEtaSpectralKernelNodeWeightTotalRawBitLengths
    (N j : ℕ) : Prop :=
  highBandEtaSpectralKernelNodeWeightCompleteRawBitLengths N j ∧
  highBandEtaSpectralKernelNodeWeightPrimitiveSumsCompleteRawBitLengths N j

/-- All raw integer intermediates in the full high-band kernel node
computation are certified uniformly over every trapezoid node for all
sufficiently large N. -/
theorem highBandEtaSpectralKernelNodeWeightTotalRawBitLengths_eventually :
    ∃ N₀ : ℕ, 1024 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        ∀ j, j < highBandKernelDyadicNodeCount (N : ℝ) →
          highBandEtaSpectralKernelNodeWeightTotalRawBitLengths N j := by
  obtain ⟨N₁, hN₁, hnode⟩ :=
    highBandEtaSpectralKernelNodeWeightCompleteRawBitLengths_eventually
  obtain ⟨N₂, hN₂, hprimitive⟩ :=
    highBandEtaSpectralKernelNodeWeightPrimitiveSumsCompleteRawBitLengths_eventually
  let N₀ := max N₁ N₂
  have hN₀ : 1024 ≤ N₀ := by
    dsimp [N₀]
    exact le_trans hN₁ (le_max_left _ _)
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN j hj
  have hN₁' : N₁ ≤ N := le_trans (le_max_left _ _) hN
  have hN₂' : N₂ ≤ N := le_trans (le_max_right _ _) hN
  exact ⟨hnode N hN₁' j hj, hprimitive N hN₂' j hj⟩



/-- The node-level evaluator package combines the complete raw-stage
certificate with the actual W*S storage-width bound for both clamped
primitive endpoint accumulators. This is the interface needed by the
schoolbook cost layer: the exceptional factorial-backed Taylor table remains
visible in the raw ledger and is charged separately. -/
abbrev highBandEtaSpectralKernelNodeWeightOperationalWidthLedger
    (N j : ℕ) : Prop :=
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let n := highBandKernelGridNodeNumerator M j
  let d := highBandKernelGridNodeDenominator M
  let u := 6 * n - 5 * d
  let l := 3 * n - 5 * d
  highBandEtaSpectralKernelNodeWeightTotalRawBitLengths N j ∧
  highBandEtaSpectralSignedIntegerBitLength
      (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralPrimitiveCutoff N) u d).re ≤
    highBandEtaSpectralWordWidthConstant *
      highBandEtaSpectralScaleParameter N ∧
  highBandEtaSpectralSignedIntegerBitLength
      (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralPrimitiveCutoff N) u d).im ≤
    highBandEtaSpectralWordWidthConstant *
      highBandEtaSpectralScaleParameter N ∧
  highBandEtaSpectralSignedIntegerBitLength
      (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralPrimitiveCutoff N) l d).re ≤
    highBandEtaSpectralWordWidthConstant *
      highBandEtaSpectralScaleParameter N ∧
  highBandEtaSpectralSignedIntegerBitLength
      (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralPrimitiveCutoff N) l d).im ≤
    highBandEtaSpectralWordWidthConstant *
      highBandEtaSpectralScaleParameter N

/-- Uniformly at every generated trapezoid node, the full raw arithmetic
ledger and both endpoint accumulator storage widths hold together. This
does not collapse the factorial-backed Taylor intermediates into the
ordinary W*S word contract; those remain separately charged by the
Taylor-table bit-cost theorem. -/
theorem highBandEtaSpectralKernelNodeWeightOperationalWidthLedger_eventually :
    ∃ N₀ : ℕ, 1024 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        ∀ j, j < highBandKernelDyadicNodeCount (N : ℝ) →
          highBandEtaSpectralKernelNodeWeightOperationalWidthLedger N j := by
  obtain ⟨Nraw, hNraw, hraw⟩ :=
    highBandEtaSpectralKernelNodeWeightTotalRawBitLengths_eventually
  obtain ⟨Nwidth, hNwidth, hwidth⟩ :=
    highBandEtaSpectralPrimitiveWordWidth_eventually
  let N₀ := max Nraw Nwidth
  have hN₀ : 1024 ≤ N₀ := by
    dsimp [N₀]
    exact le_trans hNraw (le_max_left _ _)
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN j hj
  have hNraw' : Nraw ≤ N :=
    le_trans (le_max_left _ _) hN
  have hNwidth' : Nwidth ≤ N :=
    le_trans (le_max_right _ _) hN
  have hnode :=
    highBandEtaSpectralKernelNodeIntegerMagnitudeBounds_le_of_schedule
      N j (by omega) hj
  rcases hnode with ⟨_hM, _hnpos, hdpos, _hnBound, _hdBound⟩
  let M := highBandKernelDyadicNodeCount (N : ℝ)
  let n := highBandKernelGridNodeNumerator M j
  let d := highBandKernelGridNodeDenominator M
  let u := 6 * n - 5 * d
  let l := 3 * n - 5 * d
  let eu := highBandEtaSpectralClampedPrimitiveNumerator u d
  let el := highBandEtaSpectralClampedPrimitiveNumerator l d
  have hu := hwidth N hNwidth' eu d hdpos
  have hl := hwidth N hNwidth' el d hdpos
  change
    highBandEtaSpectralKernelNodeWeightTotalRawBitLengths N j ∧
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralPrimitiveCutoff N) u d).re ≤
      highBandEtaSpectralWordWidthConstant *
        highBandEtaSpectralScaleParameter N ∧
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralPrimitiveCutoff N) u d).im ≤
      highBandEtaSpectralWordWidthConstant *
        highBandEtaSpectralScaleParameter N ∧
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralPrimitiveCutoff N) l d).re ≤
      highBandEtaSpectralWordWidthConstant *
        highBandEtaSpectralScaleParameter N ∧
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralPrimitiveCutoff N) l d).im ≤
      highBandEtaSpectralWordWidthConstant *
        highBandEtaSpectralScaleParameter N
  exact ⟨hraw N hNraw' j hj, hu.1, hu.2, hl.1, hl.2⟩


end ThreeTen
end DirichletDivisor
