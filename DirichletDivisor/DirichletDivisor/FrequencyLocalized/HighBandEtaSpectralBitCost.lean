module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralFloorGrid

@[expose] public section

set_option linter.style.whitespace false

/-!
# High-band spectral evaluator: operation and bit-cost ledger

The generated evaluator has three reusable setup tables:

* the dyadic eta/bump samples and the (2L+1)-by-M finite DFT;
* the 1/(pi m) integration factors and the two primitive endpoint phases
  for each retained signed mode;
* the J rational-node Poisson weights.

After those tables are cached, one new kernel frequency needs only J outer
phases, J rounded sample products, and the finite accumulation.

The word-operation model below counts Horner stages, rounded squarings,
fixed-point products, rounded integer divisions, and table/accumulator
updates. A word operation is a fixed-size bundle of signed-integer
arithmetic primitives. Its bit cost is kept separate: schoolbook arithmetic
charges quadratically in the proved maximum operand width. The width is
an explicit contract parameter here, not a theorem silently inferred from
the numerical error bounds.
-/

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
        nlinarith [hlogSq]
      _ ≤ 90000 * (S : ℝ) ^ 2 + 1 := by
        dsimp [S]
        nlinarith
  have hceilNat :
      Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) ≤ 90000 * S ^ 2 := by
    have hcast :
        (Nat.ceil (9 * (Real.log ((N : ℝ) ^ 100)) ^ 2) : ℝ) <
          ((90000 * S ^ 2 + 1 : ℕ) : ℝ) := by
      convert hceilReal using 1 <;> push_cast <;> ring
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
        nlinarith [hlogSq]
      _ ≤ 257 * (S : ℝ) ^ 2 := by
        dsimp [S]
        nlinarith
  have hJnat :
      highBandKernelDyadicNodeCount (N : ℝ) ≤ 257 * S ^ 2 := by
    exact_mod_cast hJreal.le
  have hJscaled :
      highBandKernelDyadicNodeCount (N : ℝ) ≤ B * S ^ 2 :=
    le_trans hJnat (Nat.mul_le_mul_right (S ^ 2) hB_nodes)
  refine ⟨?_, ?_, ?_⟩
  · simpa [S, ell, B, highBandEtaSpectralScaleParameter] using hLscaled
  · simpa [S, ell, B, highBandEtaSpectralScaleParameter] using hGridScaled
  · simpa [S, ell, B, highBandEtaSpectralScaleParameter] using hJscaled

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

/-- Number of fixed-point word operations used by one phase: one integer
phase-numerator reduction, a Horner evaluation, the two extra squarings in
exp(i 4t), and the scheduled k further squarings. -/
def highBandEtaSpectralPhaseWordOperations
    (p0 k : ℕ) : ℕ :=
  p0 + 2 * k + 8

/-- Word operations for one dyadic bump evaluation plus its normalization
by the precomputed bump-mass reciprocal. -/
def highBandEtaSpectralBumpSampleWordOperations
    (pArg q : ℕ) : ℕ :=
  q + 2 * pArg + 6

/-- Cached setup work for the DFT, reciprocal/mode factors and all J
rational-node Poisson weights. The DFT has 2L+1 signed modes and M samples.
Each node weight uses two primitive endpoints; each endpoint has four phase
evaluations per positive/negative retained mode. -/
def highBandEtaSpectralSetupWordOperations
    (M L J pArg p0 k q : ℕ) : ℕ :=
  M * (2 * highBandEtaSpectralBumpSampleWordOperations pArg q + 4) +
    (2 * L + 1) *
      (M * (highBandEtaSpectralPhaseWordOperations p0 k + 2) + 3) +
    J * (8 * L * (highBandEtaSpectralPhaseWordOperations p0 k + 8) +
      12 * L + 32)

/-- After setup tables are cached, one new real frequency costs J outer
phase evaluations and J rounded node products/accumulations. -/
def highBandEtaSpectralQueryWordOperations
    (J p0 k : ℕ) : ℕ :=
  J * (highBandEtaSpectralPhaseWordOperations p0 k + 2)

/-- Under the dimension and precision contracts, cached setup takes at most
(229B+1182B^2) s^5 fixed-point word operations. This is the explicit
polylogarithmic accounting behind the O(log^5 N) setup claim. -/
theorem highBandEtaSpectralSetupWordOperations_le
    (M L J pArg p0 k q S B : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralSetupWordOperations M L J pArg p0 k q ≤
      (229 * B + 1182 * B ^ 2) * S ^ 5 := by
  have hS2 : 1 ≤ S ^ 2 := Nat.one_le_pow 2 hS
  have hS3 : 1 ≤ S ^ 3 := Nat.one_le_pow 3 hS
  have hS35 : S ^ 3 ≤ S ^ 5 :=
    Nat.pow_le_pow_right (by omega : 0 < S) (by omega)
  have hphase :
      highBandEtaSpectralPhaseWordOperations p0 k ≤ 100 * S := by
    dsimp [highBandEtaSpectralPhaseWordOperations]
    omega
  have hphase2 :
      highBandEtaSpectralPhaseWordOperations p0 k + 2 ≤ 102 * S := by
    dsimp [highBandEtaSpectralPhaseWordOperations] at hphase ⊢
    omega
  have hphase8 :
      highBandEtaSpectralPhaseWordOperations p0 k + 8 ≤ 108 * S := by
    dsimp [highBandEtaSpectralPhaseWordOperations] at hphase ⊢
    omega
  have hsample :
      highBandEtaSpectralBumpSampleWordOperations pArg q ≤ 92 * S := by
    dsimp [highBandEtaSpectralBumpSampleWordOperations]
    omega
  have hsample2 :
      2 * highBandEtaSpectralBumpSampleWordOperations pArg q + 4 ≤
        188 * S := by
    dsimp [highBandEtaSpectralBumpSampleWordOperations] at hsample ⊢
    omega
  have hBS2 : 1 ≤ B * S ^ 2 := by
    nlinarith [hB, hS2]
  have h2L : 2 * L + 1 ≤ 3 * B * S ^ 2 := by
    calc
      2 * L + 1 ≤ 2 * (B * S ^ 2) + 1 :=
        Nat.add_le_add_right (Nat.mul_le_mul_left 2 hL) 1
      _ ≤ 3 * B * S ^ 2 := by omega
  have hterm1 :
      M * (2 * highBandEtaSpectralBumpSampleWordOperations pArg q + 4) ≤
        188 * B * S ^ 5 := by
    calc
      _ ≤ (B * S ^ 2) * (188 * S) :=
        Nat.mul_le_mul hM hsample2
      _ = (188 * B) * S ^ 3 := by ring
      _ ≤ (188 * B) * S ^ 5 :=
        Nat.mul_le_mul_left (188 * B) hS35
      _ = 188 * B * S ^ 5 := by ring
  have hinnerDft :
      M * (highBandEtaSpectralPhaseWordOperations p0 k + 2) + 3 ≤
        (102 * B + 3) * S ^ 3 := by
    calc
      _ ≤ (B * S ^ 2) * (102 * S) + 3 := by
        exact Nat.add_le_add_right (Nat.mul_le_mul hM hphase2) 3
      _ = (102 * B) * S ^ 3 + 3 := by ring
      _ ≤ (102 * B) * S ^ 3 + 3 * S ^ 3 :=
        Nat.add_le_add_left (Nat.mul_le_mul_left 3 hS3) _
      _ = (102 * B + 3) * S ^ 3 := by ring
  have hterm2 :
      (2 * L + 1) *
          (M * (highBandEtaSpectralPhaseWordOperations p0 k + 2) + 3) ≤
        (306 * B ^ 2 + 9 * B) * S ^ 5 := by
    calc
      _ ≤ (3 * B * S ^ 2) * ((102 * B + 3) * S ^ 3) :=
        Nat.mul_le_mul h2L hinnerDft
      _ = (3 * B * (102 * B + 3)) * S ^ 5 := by ring
      _ = (306 * B ^ 2 + 9 * B) * S ^ 5 := by ring
  have hinnerNode :
      8 * L * (highBandEtaSpectralPhaseWordOperations p0 k + 8) +
          12 * L + 32 ≤
        (876 * B + 32) * S ^ 3 := by
    have hphaseProduct :
        8 * L * (highBandEtaSpectralPhaseWordOperations p0 k + 8) ≤
          864 * B * S ^ 3 := by
      calc
        _ ≤ (8 * B * S ^ 2) * (108 * S) :=
          Nat.mul_le_mul
            (Nat.mul_le_mul_left 8 hL) hphase8
        _ = 864 * B * S ^ 3 := by ring
    have hLterm :
        12 * L ≤ 12 * B * S ^ 3 := by
      calc
        12 * L ≤ 12 * B * S ^ 2 :=
          Nat.mul_le_mul_left 12 hL
        _ ≤ 12 * B * S ^ 3 := by
          have hpow : S ^ 2 ≤ S ^ 3 :=
            Nat.pow_le_pow_right (by omega : 0 < S) (by omega)
          exact Nat.mul_le_mul_left (12 * B) hpow
    have hconst : 32 ≤ 32 * S ^ 3 :=
      Nat.mul_le_mul_left 32 hS3
    calc
      _ ≤ 864 * B * S ^ 3 + 12 * B * S ^ 3 + 32 :=
        Nat.add_le_add (Nat.add_le_add hphaseProduct hLterm) le_rfl
      _ ≤ 864 * B * S ^ 3 + 12 * B * S ^ 3 + 32 * S ^ 3 :=
        Nat.add_le_add_left hconst _
      _ = (876 * B + 32) * S ^ 3 := by ring
  have hterm3 :
      J * (8 * L * (highBandEtaSpectralPhaseWordOperations p0 k + 8) +
          12 * L + 32) ≤
        (876 * B ^ 2 + 32 * B) * S ^ 5 := by
    calc
      _ ≤ (B * S ^ 2) * ((876 * B + 32) * S ^ 3) :=
        Nat.mul_le_mul hJ hinnerNode
      _ = (876 * B ^ 2 + 32 * B) * S ^ 5 := by ring
  unfold highBandEtaSpectralSetupWordOperations
  calc
    _ ≤ 188 * B * S ^ 5 +
        (306 * B ^ 2 + 9 * B) * S ^ 5 +
        (876 * B ^ 2 + 32 * B) * S ^ 5 :=
      Nat.add_le_add (Nat.add_le_add hterm1 hterm2) hterm3
    _ = (229 * B + 1182 * B ^ 2) * S ^ 5 := by ring

/-- Per-query word-operation cost after the reusable spectral tables have
been constructed. -/
theorem highBandEtaSpectralQueryWordOperations_le
    (J p0 k S B : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hJ : J ≤ B * S ^ 2)
    (hp0 : p0 ≤ 36 * S) (hk : k ≤ 28 * S) :
    highBandEtaSpectralQueryWordOperations J p0 k ≤
      102 * B * S ^ 3 := by
  have hphase :
      highBandEtaSpectralPhaseWordOperations p0 k + 2 ≤ 102 * S := by
    dsimp [highBandEtaSpectralPhaseWordOperations]
    omega
  unfold highBandEtaSpectralQueryWordOperations
  calc
    _ ≤ (B * S ^ 2) * (102 * S) :=
      Nat.mul_le_mul hJ hphase
    _ = 102 * B * S ^ 3 := by ring

/-- A schoolbook bit-cost contract for one fixed-point word operation:
all signed-integer operands and outputs have at most W*s bits, and the
constant number of multiplication/division/addition primitives inside one
word operation is absorbed in Cword. -/
def highBandEtaSpectralWordBitCost (Cword W S : ℕ) : ℕ :=
  Cword * (W * S) ^ 2

/-- Schoolbook bit complexity of the cached setup, conditional on the
integer-width contract. The numerical approximation theorems prove accuracy;
they do not by themselves prove this width contract. -/
theorem highBandEtaSpectralSetupBitCost_le_of_width
    (M L J pArg p0 k q S B Cword W : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S)
    (hwidth : 1 ≤ W) :
    highBandEtaSpectralSetupWordOperations M L J pArg p0 k q *
        highBandEtaSpectralWordBitCost Cword W S ≤
      Cword * W ^ 2 * (229 * B + 1182 * B ^ 2) * S ^ 7 := by
  have hops :=
    highBandEtaSpectralSetupWordOperations_le
      M L J pArg p0 k q S B hS hB hM hL hJ hpArg hp0 hk hq
  unfold highBandEtaSpectralWordBitCost
  calc
    _ ≤ ((229 * B + 1182 * B ^ 2) * S ^ 5) *
        (Cword * (W * S) ^ 2) :=
      Nat.mul_le_mul_right _ hops
    _ = Cword * W ^ 2 * (229 * B + 1182 * B ^ 2) * S ^ 7 := by ring

/-- Schoolbook bit complexity for one new frequency after setup. -/
theorem highBandEtaSpectralQueryBitCost_le_of_width
    (J p0 k S B Cword W : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hJ : J ≤ B * S ^ 2)
    (hp0 : p0 ≤ 36 * S) (hk : k ≤ 28 * S)
    (hwidth : 1 ≤ W) :
    highBandEtaSpectralQueryWordOperations J p0 k *
        highBandEtaSpectralWordBitCost Cword W S ≤
      102 * Cword * B * W ^ 2 * S ^ 5 := by
  have hops :=
    highBandEtaSpectralQueryWordOperations_le
      J p0 k S B hS hB hJ hp0 hk
  unfold highBandEtaSpectralWordBitCost
  calc
    _ ≤ (102 * B * S ^ 3) * (Cword * (W * S) ^ 2) :=
      Nat.mul_le_mul_right _ hops
    _ = 102 * Cword * B * W ^ 2 * S ^ 5 := by ring

end ThreeTen
end DirichletDivisor
