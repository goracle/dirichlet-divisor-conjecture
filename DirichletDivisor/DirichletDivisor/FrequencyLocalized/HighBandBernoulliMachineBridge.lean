import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralMachineCertificate
import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostCertified
import DirichletDivisor.FrequencyLocalized.HighBandSplineFourierBridge
import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralCachedTables


set_option linter.style.whitespace false
set_option maxHeartbeats 1000000

namespace DirichletDivisor
namespace ThreeTen

open HighBandFactorizationMachineBridge
open HighBandBinaryQuotientTM2TimedCorrectness
open HighBandBinaryQuotientTM2AccumulatorCorrectness
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2InitialInput

/-- Dyadic high-band kernel query against a caller-supplied materialized
spectral/DFT/node-weight cache. Both Machin constants are stored at their
canonical phase and output precisions. The table is an explicit input, so
one setup can be reused over the entire pair-band query batch. -/
noncomputable def highBandEtaSpectralKernelDyadicValueFromTables
    (N : ℕ) (tables : HighBandEtaSpectralKernelCachedTables)
    (X : ℤ) : ℝ :=
  highBandEtaSpectralKernelTrapezoidValueCached
    (highBandEtaSpectralGridExponent N)
    (highBandEtaSpectralArgumentBits N)
    (highBandEtaSpectralPiBits N)
    (highBandEtaSpectralRangeBits N)
    (highBandEtaSpectralPrimitiveCutoff N)
    (highBandEtaSpectralPhaseModeCutoff N)
    (highBandEtaSpectralFrequencyBits N)
    (highBandKernelDyadicNodeCount (N : ℝ))
    X (piFx (highBandEtaSpectralPiBits N)) tables

/-- With the canonical once-built table, the table-backed dyadic query is
exactly the direct scheduled dyadic evaluator. -/
theorem highBandEtaSpectralKernelDyadicValueFromTables_eq
    (N : ℕ) (X : ℤ) :
    highBandEtaSpectralKernelDyadicValueFromTables N
        (highBandEtaSpectralBuildKernelCachedTables
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralPrimitiveCutoff N)
          (highBandKernelDyadicNodeCount (N : ℝ))
          (piFx (highBandEtaSpectralPiBits N))
          (piFx (highBandEtaSpectralOutputBits N))) X =
      highBandEtaSpectralKernelDyadicValue N X := by
  have hq :
      highBandEtaSpectralOutputBits N =
        highBandEtaSpectralPiBits N +
          highBandEtaSpectralRangeBits N + 2 := by
    rfl
  rw [hq]
  simpa [highBandEtaSpectralKernelDyadicValueFromTables,
    highBandEtaSpectralKernelDyadicValue,
    highBandEtaSpectralOutputBits] using
    (highBandEtaSpectralKernelTrapezoidValueCached_eq
      (highBandEtaSpectralGridExponent N)
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N)
      (highBandEtaSpectralPrimitiveCutoff N)
      (highBandEtaSpectralPhaseModeCutoff N)
      (highBandEtaSpectralFrequencyBits N)
      (highBandKernelDyadicNodeCount (N : ℝ))
      X (piFx (highBandEtaSpectralPiBits N))
      (piFx
        (highBandEtaSpectralPiBits N +
          highBandEtaSpectralRangeBits N + 2)) rfl)

/-- Floor-grid query against a caller-supplied materialized cache. -/
noncomputable def highBandEtaSpectralKernelFloorGridValueFromTables
    (N : ℕ) (tables : HighBandEtaSpectralKernelCachedTables)
    (ξ : ℝ) : ℝ :=
  highBandEtaSpectralKernelDyadicValueFromTables N tables
    (highBandKernelFloorGridIndex
      (2 ^ highBandEtaSpectralFrequencyBits N) ξ)

/-- Exact agreement between the reusable table-backed floor-grid query
and the canonical floor-grid value used in the high-band pair sum. -/
theorem highBandEtaSpectralKernelFloorGridValueFromTables_eq
    (N : ℕ) (ξ : ℝ) :
    highBandEtaSpectralKernelFloorGridValueFromTables N
        (highBandEtaSpectralBuildKernelCachedTables
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralPrimitiveCutoff N)
          (highBandKernelDyadicNodeCount (N : ℝ))
          (piFx (highBandEtaSpectralPiBits N))
          (piFx (highBandEtaSpectralOutputBits N))) ξ =
      highBandEtaSpectralKernelFloorGridValue N ξ := by
  simpa only [highBandEtaSpectralKernelFloorGridValueFromTables,
    highBandEtaSpectralKernelFloorGridValue] using
    highBandEtaSpectralKernelDyadicValueFromTables_eq N
      (highBandKernelFloorGridIndex
        (2 ^ highBandEtaSpectralFrequencyBits N) ξ)


/-- The canonical table bundle built once for every frequency query in a
high-band batch. Both Machin constants, all DFT/scalar arrays, and every
frequency-independent node weight are shared by the entire pair sum. -/
noncomputable def highBandEtaSpectralCanonicalKernelCachedTables
    (N : ℕ) : HighBandEtaSpectralKernelCachedTables :=
  highBandEtaSpectralBuildKernelCachedTables
    (highBandEtaSpectralGridExponent N)
    (highBandEtaSpectralArgumentBits N)
    (highBandEtaSpectralPiBits N)
    (highBandEtaSpectralRangeBits N)
    (highBandEtaSpectralPrimitiveCutoff N)
    (highBandKernelDyadicNodeCount (N : ℝ))
    (piFx (highBandEtaSpectralPiBits N))
    (piFx (highBandEtaSpectralOutputBits N))

/-- One divisor-pair contribution evaluated by reading the caller's shared
kernel cache at the pair's signed frequency. -/
noncomputable def highBandEtaSpectralPairKernelApproxContributionFromTables
    (N : ℕ) (T : ℝ) (p : ℕ × ℕ)
    (tables : HighBandEtaSpectralKernelCachedTables) : ℝ :=
  highBandPairKernelApproxContribution (N : ℝ) T p
    (highBandEtaSpectralKernelFloorGridValueFromTables N tables)

/-- At the canonical cache, one table-backed pair query is exactly the
existing scheduled floor-grid pair contribution. -/
theorem highBandEtaSpectralPairKernelApproxContributionFromTables_eq
    (N : ℕ) (T : ℝ) (p : ℕ × ℕ) :
    highBandEtaSpectralPairKernelApproxContributionFromTables
        N T p (highBandEtaSpectralCanonicalKernelCachedTables N) =
      highBandPairKernelApproxContribution (N : ℝ) T p
        (highBandEtaSpectralKernelFloorGridValue N) := by
  unfold highBandEtaSpectralPairKernelApproxContributionFromTables
  simp only [highBandPairKernelApproxContribution]
  let ξ : ℝ :=
    (T / (p.1 : ℝ)) *
      ((N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ))
  have hξ :
      highBandEtaSpectralKernelFloorGridValueFromTables N
          (highBandEtaSpectralCanonicalKernelCachedTables N) ξ =
        highBandEtaSpectralKernelFloorGridValue N ξ := by
    simpa [highBandEtaSpectralCanonicalKernelCachedTables] using
      highBandEtaSpectralKernelFloorGridValueFromTables_eq N ξ
  change ((p.1 : ℝ) / T) *
      highBandEtaSpectralKernelFloorGridValueFromTables N
        (highBandEtaSpectralCanonicalKernelCachedTables N) ξ =
    ((p.1 : ℝ) / T) *
      highBandEtaSpectralKernelFloorGridValue N ξ
  rw [hξ]

/-- The restricted high-band pair batch consumes one explicit cache object.
The table argument is outside both sums, so setup is shared over every
(column, band) query rather than rebuilt inside the summand. -/
noncomputable def highBandEtaSpectralCachedPairApproxSum
    (N Y A : ℕ) (H : ℝ)
    (tables : HighBandEtaSpectralKernelCachedTables) : ℝ :=
  ∑ j ∈ Finset.range (highBandFiniteBandCount N),
    ∑ p ∈ (highBandBandInteriorPairSet N Y
        (9 * (Real.log (N : ℝ)) ^ 2) H
        (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
      highBandEtaSpectralPairKernelApproxContributionFromTables
        N (H * (2 : ℝ) ^ (j + 1)) p tables

/-- The one-cache restricted pair batch is value-identical to the direct
scheduled pair sum used in the analytic error estimate. -/
theorem highBandEtaSpectralCachedPairApproxSum_eq_direct
    (N Y A : ℕ) (H : ℝ) :
    highBandEtaSpectralCachedPairApproxSum N Y A H
        (highBandEtaSpectralCanonicalKernelCachedTables N) =
      ∑ j ∈ Finset.range (highBandFiniteBandCount N),
        ∑ p ∈ (highBandBandInteriorPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p
            (highBandEtaSpectralKernelFloorGridValue N) := by
  unfold highBandEtaSpectralCachedPairApproxSum
  apply Finset.sum_congr rfl
  intro j hj
  apply Finset.sum_congr rfl
  intro p _
  exact highBandEtaSpectralPairKernelApproxContributionFromTables_eq
    N (H * (2 : ℝ) ^ (j + 1)) p

/-- Actual schoolbook bit-operation count for one materialized dual-cache
setup, Q real-frequency queries, the shared Taylor table, and both Machin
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



/-- Complete high-mode package: exact Bernoulli/spline small columns,
dual-cached spectral large columns, the signed Poisson-tail and finite-grid
errors, the actual repeated-factor TM2 witness, the divisor/factorization
work bound, and the *multi-query* schoolbook bit ledger for every pair-band
evaluation. The cache setup and both Machin constants are charged once.
The only algorithmic premise is the external single-call subexponential
Nat.minFac contract. -/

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




/-- Scale threshold: beyond `(3/2)^15`, `N ≥ 8` and `(3/2) ≤ N^(1/15)`. -/
theorem highBand_scale_threshold :
    ∃ Nscale : ℝ, 2 ≤ Nscale ∧ ∀ N : ℕ, Nscale ≤ (N : ℝ) →
      8 ≤ N ∧ (3 / 2 : ℝ) ≤ (N : ℝ) ^ (1 / 15 : ℝ) := by
  refine ⟨(3 / 2 : ℝ) ^ 15, by norm_num, ?_⟩
  intro N hN
  have h8 : (8 : ℝ) ≤ (3 / 2 : ℝ) ^ 15 := by norm_num
  refine ⟨by exact_mod_cast (le_trans h8 hN), ?_⟩
  have hroot0 :
      ((3 / 2 : ℝ) ^ 15) ^ (1 / 15 : ℝ) ≤ (N : ℝ) ^ (1 / 15 : ℝ) :=
    Real.rpow_le_rpow (by positivity) hN (by norm_num)
  have hrootEq :
      ((3 / 2 : ℝ) ^ 15) ^ (1 / 15 : ℝ) = (3 / 2 : ℝ) := by
    rw [← Real.rpow_natCast (3 / 2 : ℝ) 15,
      ← Real.rpow_mul (by norm_num : 0 ≤ (3 / 2 : ℝ))]
    norm_num
  rw [← hrootEq]
  exact hroot0

/-- Half-slack exponent comparison, over free variables. -/
theorem highBand_rpow_half_slack_le (N η : ℝ) (hN : 1 ≤ N) (hη : 0 < η) :
    N ^ (3 / 10 + η / 2) ≤ N ^ (3 / 10 + η) :=
  Real.rpow_le_rpow_of_exponent_le hN (by linarith)

/-- The dual-cache ledger inequality at the certified parameters for `N`,
for an arbitrary query count `Q`. -/
theorem highBand_dual_cache_total_at_N (N Q Cword Cwide : ℕ) (hN8 : 8 ≤ N) :
    highBandEtaSpectralDualCacheMultiQueryBitCostTotal Q
      (highBandEtaSpectralGridSize N)
      (highBandEtaSpectralPrimitiveCutoff N)
      (highBandKernelDyadicNodeCount (N : ℝ))
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralRangeBits N)
      (highBandEtaSpectralOutputBits N)
      (highBandEtaSpectralScaleParameter N)
      highBandEtaSpectralDimensionConstant Cword Cwide
      highBandEtaSpectralWordWidthConstant := by
  obtain ⟨hS, hB, hM, hL, hJ, hpArg, hp0, hk, hq⟩ :=
    highBandEtaSpectralCertifiedParamBounds N hN8
  exact highBandEtaSpectralDualCacheMultiQueryBitCost_le_of_width
    Q (highBandEtaSpectralGridSize N)
    (highBandEtaSpectralPrimitiveCutoff N)
    (highBandKernelDyadicNodeCount (N : ℝ))
    (highBandEtaSpectralArgumentBits N)
    (highBandEtaSpectralPiBits N)
    (highBandEtaSpectralRangeBits N)
    (highBandEtaSpectralOutputBits N)
    (highBandEtaSpectralScaleParameter N)
    highBandEtaSpectralDimensionConstant Cword Cwide
    highBandEtaSpectralWordWidthConstant
    hS hB hM hL hJ hpArg hp0 hk hq

/-- Linear bookkeeping over free variables: `s + L = s + S + (L - S)`. -/
theorem highBand_add_sub_bookkeeping (s L S : ℝ) :
    s + L = s + S + (L - S) := by ring

/-- Exact small-column Bernoulli term plus the restricted large-column
high-band spectral evaluator. Small columns are not approximated by a finite
Fourier prefix: their complete B2({N/a}) contribution is evaluated exactly
by splineBernS. The remaining large-column high-band harmonic sum is replaced
by the dual-cached floor-grid evaluator with error at most 2/N. The combined
factorization and cache-query bit cost is O(N^(3/10+eta)). The only
algorithmic premise is the external single-call subexponential Nat.minFac
contract. -/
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
          ((-2 * Real.pi ^ 2) *
              (splineBernS 0 1 N (A - 1) : ℝ)) +
            (∑ a ∈ Finset.Icc A Y,
              ∑ j ∈ Finset.range (highBandFiniteBandCount N),
                highBandColumnBandHarmonicSum N a H j) =
          ((-2 * Real.pi ^ 2) *
              (splineBernS 0 1 N (A - 1) : ℝ)) +
            highBandEtaSpectralCachedPairApproxSum N Y A H
             (highBandEtaSpectralCanonicalKernelCachedTables N) +
            error
          ∧ |error| ≤ 2 / (N : ℝ)
          ∧ (-2 * Real.pi ^ 2) *
              (splineBernS 0 1 N (A - 1) : ℝ) =
            Real.pi ^ 2 *
              (∑ a ∈ Finset.Icc 1 (A - 1),
                (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ))))
          ∧ highBandFactorizationWork N Y (highBandFiniteBandCount N)
              (9 * (Real.log (N : ℝ)) ^ 2) H
              (fun m =>
                C_machine * (m : ℝ) ^ (η / 6) +
                  highBandDivisorGenerationBitCostUpperBound m) ≤
            C_work * (N : ℝ) ^ (3 / 10 + η / 2)
          ∧ highBandFactorizationWork N Y (highBandFiniteBandCount N)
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
  obtain ⟨C_time, C_machine, C_work, Nbase,
      hC_time, hC_machine, hC_work, hNbase, hTimed, hRestricted⟩ :=
    highBand_restricted_spectral_harmonic_and_minFac_tm2_rpow_certificate
      M hTime (η / 2) hηhalf
  have hexp : η / 2 / 3 = η / 6 := by ring
  simp only [hexp] at hTimed
  obtain ⟨Nwindow, hNwindow, hWindow⟩ :=
    highBand_common_window_radius_lt_self
  obtain ⟨Nscale, hNs2, hNscale⟩ := highBand_scale_threshold
  let N₀ : ℝ := max Nbase (max Nwindow Nscale)
  have hN₀ : 2 ≤ N₀ := by
    have hbase : (2 : ℝ) ≤ Nscale := hNs2
    have hscaleMax : Nscale ≤ max Nwindow Nscale := le_max_right _ _
    have hMax : max Nwindow Nscale ≤ max Nbase (max Nwindow Nscale) :=
      le_max_right _ _
    exact le_trans hbase (le_trans hscaleMax hMax)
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
  have hNbase' : Nbase ≤ (N : ℝ) :=
    le_trans (le_max_left Nbase (max Nwindow Nscale)) hN
  have hNwindow' : Nwindow ≤ (N : ℝ) :=
    le_trans
      (le_trans (le_max_left Nwindow Nscale)
        (le_max_right Nbase (max Nwindow Nscale))) hN
  have hNscale' : Nscale ≤ (N : ℝ) :=
    le_trans
      (le_trans (le_max_right Nwindow Nscale)
        (le_max_right Nbase (max Nwindow Nscale))) hN
  have hwindow := hWindow N Y H hNwindow' hYpow hH
  obtain ⟨hN8, hHscale⟩ := hNscale N hNscale'
  have hNreal : 1 ≤ (N : ℝ) := by
    exact_mod_cast (show 1 ≤ N by omega)
  have hHpoisson : (3 / 2 : ℝ) ≤ H := hHscale.trans hH
  obtain ⟨hRestrictedError, hWork⟩ :=
    hRestricted N Y A H hNbase' hY hYpow hA hAY hH hHpoisson hwindow
  let largeHarmonic : ℝ :=
    ∑ a ∈ Finset.Icc A Y,
      ∑ j ∈ Finset.range (highBandFiniteBandCount N),
        highBandColumnBandHarmonicSum N a H j
  let spectral : ℝ :=
    highBandEtaSpectralCachedPairApproxSum N Y A H
      (highBandEtaSpectralCanonicalKernelCachedTables N)
  let smallBernoulli : ℝ :=
    (-2 * Real.pi ^ 2) * (splineBernS 0 1 N (A - 1) : ℝ)
  let error : ℝ := largeHarmonic - spectral
  have hCachedSpectral :
      highBandEtaSpectralCachedPairApproxSum N Y A H
          (highBandEtaSpectralCanonicalKernelCachedTables N) =
        ∑ j ∈ Finset.range (highBandFiniteBandCount N),
          ∑ p ∈ (highBandBandInteriorPairSet N Y
              (9 * (Real.log (N : ℝ)) ^ 2) H
              (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
            highBandPairKernelApproxContribution (N : ℝ)
              (H * (2 : ℝ) ^ (j + 1)) p
              (highBandEtaSpectralKernelFloorGridValue N) :=
    highBandEtaSpectralCachedPairApproxSum_eq_direct N Y A H
  have hError : |error| ≤ 2 / (N : ℝ) := by
    rw [show error =
      largeHarmonic -
        highBandEtaSpectralCachedPairApproxSum N Y A H
          (highBandEtaSpectralCanonicalKernelCachedTables N) by rfl]
    rw [hCachedSpectral]
    exact hRestrictedError
  have hBernoulli :
      smallBernoulli =
        Real.pi ^ 2 *
          (∑ a ∈ Finset.Icc 1 (A - 1),
            (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ)))) := by
    dsimp [smallBernoulli]
    rw [highBand_splineBernS_zero_eq_real_B2]
    ring
  try rw [hexp] at hWork
  have hQueryCount0 :=
    highBand_spectral_query_count_le_factorization_work
      N Y H (η / 2) C_machine hwindow hC_machine
  rw [hexp] at hQueryCount0
  have hQbound :
      ((highBandFiniteBandCount N *
          (highBandFactorizationPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℕ) : ℝ) ≤
        C_work * (N : ℝ) ^ (3 / 10 + η / 2) :=
    hQueryCount0.trans hWork
  have hCache :=
    highBand_dual_cache_total_at_N N
      (highBandFiniteBandCount N *
        (highBandFactorizationPairSet N Y
          (9 * (Real.log (N : ℝ)) ^ 2) H).card) Cword Cwide hN8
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
      (le_trans (by norm_num : 2 ≤ 8) hN8) hQbound hCache
  have hRpow :
      (N : ℝ) ^ (3 / 10 + η / 2) ≤
        (N : ℝ) ^ (3 / 10 + η) :=
    highBand_rpow_half_slack_le (N : ℝ) η hNreal hη
  have hWorkFinal :
      highBandFactorizationWork N Y (highBandFiniteBandCount N)
        (9 * (Real.log (N : ℝ)) ^ 2) H
        (fun m =>
          C_machine * (m : ℝ) ^ (η / 6) +
            highBandDivisorGenerationBitCostUpperBound m) ≤
        C_work * (N : ℝ) ^ (3 / 10 + η) :=
    hWork.trans (mul_le_mul_of_nonneg_left hRpow hC_work)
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
  refine ⟨error, ?_, hError, hBernoulli, hWork, hTotalBound⟩
  exact highBand_add_sub_bookkeeping _ _ _


end ThreeTen
end DirichletDivisor
