module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralKernelBridge

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open GFx

/-!
# Materialized cache tables for the high-band eta spectral evaluator

The direct primitive evaluator recomputes the bump-mass reciprocal in every
eta sample, recomputes every DFT coefficient at every primitive endpoint,
and recomputes each integrated-mode reciprocal.  This file separates setup
from queries using concrete arrays.  The setup builds one mass reciprocal,
one eta-sample array, one reciprocal grid scale, positive and negative DFT
coefficient arrays, and positive and negative integration-scalar arrays.
The cached primitive and trapezoid below consume those arrays by indexed
reads.  The existing direct evaluator remains the reference implementation.
-/

/-- The one bump-mass reciprocal shared by every eta sample in a setup. -/
noncomputable def highBandEtaSpectralSharedMassInverse
    (r pArg q : ℕ) : GFx :=
  bumpMassInvFixed q (bumpMassFixed r pArg q)

/-- An eta sample evaluated with an already-computed bump-mass reciprocal. -/
def highBandEtaSpectralEtaGridSampleWithMassInverse
    (r pArg q j : ℕ) (massInverse : GFx) : GFx :=
  if j = 0 then gzero else
    highBandKernelFixedPointEtaDyadic pArg q
      (bumpMassGridNumerator r pArg j) massInverse

/-- The inverse-sharing sample is exactly the existing sample when the
caller supplies the canonical fixed-point bump-mass reciprocal. -/
theorem highBandEtaSpectralEtaGridSampleWithMassInverse_eq
    (r pArg q j : ℕ) :
    highBandEtaSpectralEtaGridSampleWithMassInverse r pArg q j
        (highBandEtaSpectralSharedMassInverse r pArg q) =
      highBandKernelFixedPointEtaGridSample r pArg q j := by
  rfl

/-- Materialized eta samples.  The bump-mass reciprocal is captured once by
the array-construction closure, rather than rebuilt for each index. -/
noncomputable def highBandEtaSpectralEtaSampleTable
    (r pArg q : ℕ) : Array GFx :=
  let massInverse := highBandEtaSpectralSharedMassInverse r pArg q
  Array.ofFn (fun j : Fin (2 ^ (r + 1)) =>
    highBandEtaSpectralEtaGridSampleWithMassInverse
      r pArg q j.val massInverse)

/-- The materialized eta table has exactly one entry per dyadic grid point. -/
theorem highBandEtaSpectralEtaSampleTable_size
    (r pArg q : ℕ) :
    (highBandEtaSpectralEtaSampleTable r pArg q).size =
      2 ^ (r + 1) := by
  simp [highBandEtaSpectralEtaSampleTable]


/-- Every in-range eta-table lookup is the canonical fixed-point sample. -/
theorem highBandEtaSpectralEtaSampleTable_getD
    (r pArg q j : ℕ) (hj : j < 2 ^ (r + 1)) :
    (highBandEtaSpectralEtaSampleTable r pArg q).getD j gzero =
      highBandKernelFixedPointEtaGridSample r pArg q j := by
  simp [highBandEtaSpectralEtaSampleTable,
    highBandEtaSpectralEtaGridSampleWithMassInverse,
    highBandEtaSpectralSharedMassInverse,
    highBandKernelFixedPointEtaGridSample,
    Array.getD, hj]

/-! ## Shared phase cache input for DFT construction -/

/-- DFT phase numerator with the caller's shared precision-p0 Machin value. -/
def highBandEtaSpectralPhaseNumeratorWithPi
    (piScaled : ℤ) (r pArg j : ℕ) (m : ℤ) : ℤ :=
  rdivG
    (-piScaled * m * bumpMassGridNumerator r pArg j)
    ((2 : ℤ) ^ pArg)

/-- DFT phase evaluated with a caller-supplied precision-p0 Machin value. -/
def highBandEtaSpectralFixedPointPhaseWithPi
    (p0 k r pArg j : ℕ) (piScaled : ℤ) (m : ℤ) : GFx :=
  squareN (p0 + k + 2) k
    (expIwide (p0 + k)
      (highBandEtaSpectralPhaseNumeratorWithPi
        piScaled r pArg j m))

/-- The explicit shared-pi phase reduces to the legacy phase for piFx p0. -/
theorem highBandEtaSpectralFixedPointPhaseWithPi_eq
    (p0 k r pArg j : ℕ) (m : ℤ) :
    highBandEtaSpectralFixedPointPhaseWithPi
        p0 k r pArg j (piFx p0) m =
      highBandEtaSpectralFixedPointPhase p0 k r pArg j m := by
  rfl

/-! ## DFT construction from an already materialized eta table -/

/-- Unnormalized DFT sum consuming eta samples from an explicit array.
Out-of-range reads use zero; the canonical table below always has the
full grid length, so no such fallback occurs in a valid setup. -/
noncomputable def highBandEtaSpectralFixedPointDFTSumFromSamples
    (r pArg p0 k : ℕ) (piScaled : ℤ)
    (samples : Array GFx) (m : ℤ) : GFx :=
  let q := p0 + k + 2
  let M := 2 ^ (r + 1)
  ⟨(Finset.range M).sum fun j =>
      (GFx.mulR q (samples.getD j gzero)
        (highBandEtaSpectralFixedPointPhaseWithPi
          p0 k r pArg j piScaled m)).re,
    (Finset.range M).sum fun j =>
      (GFx.mulR q (samples.getD j gzero)
        (highBandEtaSpectralFixedPointPhaseWithPi
          p0 k r pArg j piScaled m)).im⟩

/-- A normalized DFT coefficient built from an explicit sample table and a
caller-supplied, reusable reciprocal grid scale. -/
noncomputable def highBandEtaSpectralFixedPointDFTCoefficientFromSamples
    (r pArg p0 k : ℕ) (piScaled : ℤ)
    (gridInverse : GFx) (samples : Array GFx) (m : ℤ) : GFx :=
  GFx.mulR (p0 + k + 2) gridInverse
    (highBandEtaSpectralFixedPointDFTSumFromSamples
      r pArg p0 k piScaled samples m)

/-- If an array supplies the canonical eta sample at every grid index, the
array-backed DFT numerator is evaluator-identical to the direct DFT. -/
theorem highBandEtaSpectralFixedPointDFTSumFromSamples_eq
    (r pArg p0 k : ℕ) (piScaled : ℤ)
    (samples : Array GFx) (m : ℤ)
    (hpi : piScaled = piFx p0)
    (hsample : ∀ j < 2 ^ (r + 1),
      samples.getD j gzero =
        highBandKernelFixedPointEtaGridSample
          r pArg (p0 + k + 2) j) :
    highBandEtaSpectralFixedPointDFTSumFromSamples
        r pArg p0 k piScaled samples m =
      highBandEtaSpectralFixedPointDFTSum r pArg p0 k m := by
  unfold highBandEtaSpectralFixedPointDFTSumFromSamples
    highBandEtaSpectralFixedPointDFTSum
  rw [GFx.mk.injEq]
  constructor
  · apply Finset.sum_congr rfl
    intro j hj
    rw [hsample j (Finset.mem_range.mp hj), hpi]
    rfl
  · apply Finset.sum_congr rfl
    intro j hj
    rw [hsample j (Finset.mem_range.mp hj), hpi]
    rfl

/-- The normalized array-backed coefficient equals the direct coefficient
when the shared phase cache is canonical and the array stores the canonical
eta samples. -/
theorem highBandEtaSpectralFixedPointDFTCoefficientFromSamples_eq
    (r pArg p0 k : ℕ) (piScaled : ℤ)
    (samples : Array GFx) (m : ℤ)
    (hpi : piScaled = piFx p0)
    (hsample : ∀ j < 2 ^ (r + 1),
      samples.getD j gzero =
        highBandKernelFixedPointEtaGridSample
          r pArg (p0 + k + 2) j) :
    highBandEtaSpectralFixedPointDFTCoefficientFromSamples
        r pArg p0 k piScaled
        (highBandEtaSpectralInverseGridScale (p0 + k + 2) r)
        samples m =
      highBandEtaSpectralFixedPointDFTCoefficient
        r pArg p0 k m := by
  unfold highBandEtaSpectralFixedPointDFTCoefficientFromSamples
    highBandEtaSpectralFixedPointDFTCoefficient
  rw [highBandEtaSpectralFixedPointDFTSumFromSamples_eq
    r pArg p0 k piScaled samples m hpi hsample]

/-! ## Concrete table families -/

/-- Positive-frequency DFT coefficients, indexed by zero-based mode index. -/
noncomputable def highBandEtaSpectralPositiveCoefficientTable
    (r pArg p0 k L : ℕ) (piScaled : ℤ)
    (gridInverse : GFx) (samples : Array GFx) : Array GFx :=
  Array.ofFn (fun j : Fin L =>
    highBandEtaSpectralFixedPointDFTCoefficientFromSamples
      r pArg p0 k piScaled gridInverse samples
      ((j.val + 1 : ℕ) : ℤ))

/-- Negative-frequency DFT coefficients, indexed by zero-based mode index. -/
noncomputable def highBandEtaSpectralNegativeCoefficientTable
    (r pArg p0 k L : ℕ) (piScaled : ℤ)
    (gridInverse : GFx) (samples : Array GFx) : Array GFx :=
  Array.ofFn (fun j : Fin L =>
    highBandEtaSpectralFixedPointDFTCoefficientFromSamples
      r pArg p0 k piScaled gridInverse samples
      (-((j.val + 1 : ℕ) : ℤ)))

/-- Positive integrated-mode scalars, indexed by modes 1 through L. -/
noncomputable def highBandEtaSpectralPositiveScalarTable
    (q L : ℕ) (piScaledQ : ℤ) : Array GFx :=
  Array.ofFn (fun j : Fin L =>
    highBandEtaSpectralPositiveModeScalarWithPi
      q (j.val + 1) piScaledQ)

/-- Negative integrated-mode scalars, indexed by modes 1 through L. -/
noncomputable def highBandEtaSpectralNegativeScalarTable
    (q L : ℕ) (piScaledQ : ℤ) : Array GFx :=
  Array.ofFn (fun j : Fin L =>
    highBandEtaSpectralNegativeModeScalarWithPi
      q (j.val + 1) piScaledQ)

/-- Positive DFT coefficient table length. -/
theorem highBandEtaSpectralPositiveCoefficientTable_size
    (r pArg p0 k L : ℕ) (piScaled : ℤ)
    (gridInverse : GFx) (samples : Array GFx) :
    (highBandEtaSpectralPositiveCoefficientTable
      r pArg p0 k L piScaled gridInverse samples).size = L := by
  simp [highBandEtaSpectralPositiveCoefficientTable]

/-- Negative DFT coefficient table length. -/
theorem highBandEtaSpectralNegativeCoefficientTable_size
    (r pArg p0 k L : ℕ) (piScaled : ℤ)
    (gridInverse : GFx) (samples : Array GFx) :
    (highBandEtaSpectralNegativeCoefficientTable
      r pArg p0 k L piScaled gridInverse samples).size = L := by
  simp [highBandEtaSpectralNegativeCoefficientTable]

/-- An in-range lookup in the negative-frequency coefficient table is the
coefficient generated from the corresponding signed mode. -/
theorem highBandEtaSpectralNegativeCoefficientTable_getD
    (r pArg p0 k L : ℕ) (piScaled : ℤ)
    (samples : Array GFx)
    (hpi : piScaled = piFx p0)
    (hsample : ∀ i < 2 ^ (r + 1),
      samples.getD i gzero =
        highBandKernelFixedPointEtaGridSample
          r pArg (p0 + k + 2) i)
    (j : ℕ) (hj : j < L) :
    (highBandEtaSpectralNegativeCoefficientTable
      r pArg p0 k L piScaled
      (highBandEtaSpectralInverseGridScale (p0 + k + 2) r)
      samples).getD j gzero =
      highBandEtaSpectralFixedPointDFTCoefficient
        r pArg p0 k (-((j + 1 : ℕ) : ℤ)) := by
  have hlookup :
      (highBandEtaSpectralNegativeCoefficientTable
        r pArg p0 k L piScaled
        (highBandEtaSpectralInverseGridScale (p0 + k + 2) r)
        samples).getD j gzero =
      highBandEtaSpectralFixedPointDFTCoefficientFromSamples
        r pArg p0 k piScaled
        (highBandEtaSpectralInverseGridScale (p0 + k + 2) r)
        samples (-((j + 1 : ℕ) : ℤ)) := by
    simp only [Array.getD,
      highBandEtaSpectralNegativeCoefficientTable_size, dif_pos hj]
    have hjArray :
        j < (Array.ofFn (fun i : Fin L =>
          highBandEtaSpectralFixedPointDFTCoefficientFromSamples
            r pArg p0 k piScaled
            (highBandEtaSpectralInverseGridScale (p0 + k + 2) r)
            samples (-((i.val + 1 : ℕ) : ℤ)))).size := by
      simpa using hj
    change
      (Array.ofFn (fun i : Fin L =>
        highBandEtaSpectralFixedPointDFTCoefficientFromSamples
          r pArg p0 k piScaled
          (highBandEtaSpectralInverseGridScale (p0 + k + 2) r)
          samples (-((i.val + 1 : ℕ) : ℤ))))[j]'hjArray = _
    rw [Array.getElem_ofFn]
  rw [hlookup]
  exact highBandEtaSpectralFixedPointDFTCoefficientFromSamples_eq
    r pArg p0 k piScaled samples
    (-((j + 1 : ℕ) : ℤ)) hpi hsample

/-- Positive integration-scalar table length. -/
theorem highBandEtaSpectralPositiveScalarTable_size
    (q L : ℕ) (piScaledQ : ℤ) :
    (highBandEtaSpectralPositiveScalarTable q L piScaledQ).size = L := by
  simp [highBandEtaSpectralPositiveScalarTable]

/-- Negative integration-scalar table length. -/
theorem highBandEtaSpectralNegativeScalarTable_size
    (q L : ℕ) (piScaledQ : ℤ) :
    (highBandEtaSpectralNegativeScalarTable q L piScaledQ).size = L := by
  simp [highBandEtaSpectralNegativeScalarTable]

/-- Materialized reusable tables for one high-band spectral setup.

The arrays are genuine data fields, not function-valued aliases.  Their
lengths are fixed by construction: the eta table has 2^(r+1) entries and
each signed coefficient/scalar table has L entries. -/
structure HighBandEtaSpectralCachedTables where
  massInverse : GFx
  gridInverse : GFx
  etaSamples : Array GFx
  zeroCoefficient : GFx
  positiveCoefficients : Array GFx
  negativeCoefficients : Array GFx
  positiveScalars : Array GFx
  negativeScalars : Array GFx

/-- Build all shared high-mode tables.  Both reciprocal constructions are
performed once and captured by the table-generation closures. -/
noncomputable def highBandEtaSpectralBuildCachedTables
    (r pArg p0 k L : ℕ) (piScaled piScaledQ : ℤ) :
    HighBandEtaSpectralCachedTables :=
  let q := p0 + k + 2
  let massInverse := highBandEtaSpectralSharedMassInverse r pArg q
  let gridInverse := highBandEtaSpectralInverseGridScale q r
  let etaSamples :=
    Array.ofFn (fun j : Fin (2 ^ (r + 1)) =>
      highBandEtaSpectralEtaGridSampleWithMassInverse
        r pArg q j.val massInverse)
  let zeroCoefficient :=
    highBandEtaSpectralFixedPointDFTCoefficientFromSamples
      r pArg p0 k piScaled gridInverse etaSamples 0
  let positiveCoefficients :=
    highBandEtaSpectralPositiveCoefficientTable
      r pArg p0 k L piScaled gridInverse etaSamples
  let negativeCoefficients :=
    highBandEtaSpectralNegativeCoefficientTable
      r pArg p0 k L piScaled gridInverse etaSamples
  let positiveScalars :=
    highBandEtaSpectralPositiveScalarTable q L piScaledQ
  let negativeScalars :=
    highBandEtaSpectralNegativeScalarTable q L piScaledQ
  { massInverse := massInverse
    gridInverse := gridInverse
    etaSamples := etaSamples
    zeroCoefficient := zeroCoefficient
    positiveCoefficients := positiveCoefficients
    negativeCoefficients := negativeCoefficients
    positiveScalars := positiveScalars
    negativeScalars := negativeScalars }

/-- The generated eta sample table has the declared grid size. -/
theorem highBandEtaSpectralBuildCachedTables_etaSamples_size
    (r pArg p0 k L : ℕ) (piScaled piScaledQ : ℤ) :
    (highBandEtaSpectralBuildCachedTables
      r pArg p0 k L piScaled piScaledQ).etaSamples.size =
        2 ^ (r + 1) := by
  simp [highBandEtaSpectralBuildCachedTables]

/-- Canonical lookup theorem for the sample array stored in the cache. -/
theorem highBandEtaSpectralBuildCachedTables_etaSamples_getD
    (r pArg p0 k L : ℕ) (piScaled piScaledQ : ℤ)
    (j : ℕ) (hj : j < 2 ^ (r + 1)) :
    (highBandEtaSpectralBuildCachedTables
      r pArg p0 k L piScaled piScaledQ).etaSamples.getD j gzero =
      highBandKernelFixedPointEtaGridSample
        r pArg (p0 + k + 2) j := by
  simp [highBandEtaSpectralBuildCachedTables,
    highBandEtaSpectralEtaGridSampleWithMassInverse,
    highBandEtaSpectralSharedMassInverse,
    highBandKernelFixedPointEtaGridSample,
    Array.getD, hj]

/-- The zero-mode coefficient in a canonical cache is the existing direct
fixed-point DFT coefficient. -/
theorem highBandEtaSpectralBuildCachedTables_zeroCoefficient_eq
    (r pArg p0 k L : ℕ) (piScaled piScaledQ : ℤ)
    (hpi : piScaled = piFx p0) :
    (highBandEtaSpectralBuildCachedTables
      r pArg p0 k L piScaled piScaledQ).zeroCoefficient =
      highBandEtaSpectralFixedPointDFTCoefficient
        r pArg p0 k 0 := by
  dsimp [highBandEtaSpectralBuildCachedTables]
  apply highBandEtaSpectralFixedPointDFTCoefficientFromSamples_eq
    r pArg p0 k piScaled _ 0 hpi
  intro j hj
  exact highBandEtaSpectralEtaSampleTable_getD
    r pArg (p0 + k + 2) j hj

/-- Positive coefficient lookup from a canonical cache performs one array
read and returns the corresponding direct fixed-point DFT coefficient. -/
theorem highBandEtaSpectralBuildCachedTables_positiveCoefficient_getD
    (r pArg p0 k L : ℕ) (piScaled piScaledQ : ℤ)
    (hpi : piScaled = piFx p0)
    (j : ℕ) (hj : j < L) :
    (highBandEtaSpectralBuildCachedTables
      r pArg p0 k L piScaled piScaledQ).positiveCoefficients.getD
        j gzero =
      highBandEtaSpectralFixedPointDFTCoefficient
        r pArg p0 k ((j + 1 : ℕ) : ℤ) := by
  dsimp [highBandEtaSpectralBuildCachedTables]
  simp [highBandEtaSpectralPositiveCoefficientTable,
    Array.getD, Array.size_ofFn, hj]
  apply highBandEtaSpectralFixedPointDFTCoefficientFromSamples_eq
    r pArg p0 k piScaled _ ((j + 1 : ℕ) : ℤ) hpi
  intro i hi
  exact highBandEtaSpectralBuildCachedTables_etaSamples_getD
    r pArg p0 k L piScaled piScaledQ i hi

/-- Negative coefficient lookup from a canonical cache performs one array
read and returns the corresponding direct fixed-point DFT coefficient. -/
theorem highBandEtaSpectralBuildCachedTables_negativeCoefficient_getD
    (r pArg p0 k L : ℕ) (piScaled piScaledQ : ℤ)
    (hpi : piScaled = piFx p0)
    (j : ℕ) (hj : j < L) :
    (highBandEtaSpectralBuildCachedTables
      r pArg p0 k L piScaled piScaledQ).negativeCoefficients.getD
        j gzero =
      highBandEtaSpectralFixedPointDFTCoefficient
        r pArg p0 k (-((j + 1 : ℕ) : ℤ)) := by
  change
    (highBandEtaSpectralNegativeCoefficientTable
      r pArg p0 k L piScaled
      (highBandEtaSpectralInverseGridScale (p0 + k + 2) r)
      (highBandEtaSpectralEtaSampleTable r pArg (p0 + k + 2))).getD
        j gzero =
      highBandEtaSpectralFixedPointDFTCoefficient
        r pArg p0 k (-((j + 1 : ℕ) : ℤ))
  exact highBandEtaSpectralNegativeCoefficientTable_getD
    r pArg p0 k L piScaled
    (highBandEtaSpectralEtaSampleTable r pArg (p0 + k + 2))
    hpi
    (by
      intro i hi
      exact highBandEtaSpectralEtaSampleTable_getD
        r pArg (p0 + k + 2) i hi)
    j hj

/-- Positive scalar lookup from the cache is the dual-pi fixed-point scalar. -/
theorem highBandEtaSpectralBuildCachedTables_positiveScalar_getD
    (r pArg p0 k L : ℕ) (piScaled piScaledQ : ℤ)
    (j : ℕ) (hj : j < L) :
    (highBandEtaSpectralBuildCachedTables
      r pArg p0 k L piScaled piScaledQ).positiveScalars.getD
        j gzero =
      highBandEtaSpectralPositiveModeScalarWithPi
        (p0 + k + 2) (j + 1) piScaledQ := by
  simp [highBandEtaSpectralBuildCachedTables,
    highBandEtaSpectralPositiveScalarTable,
    Array.getD, hj]

/-- Negative scalar lookup from the cache is the dual-pi fixed-point scalar. -/
theorem highBandEtaSpectralBuildCachedTables_negativeScalar_getD
    (r pArg p0 k L : ℕ) (piScaled piScaledQ : ℤ)
    (j : ℕ) (hj : j < L) :
    (highBandEtaSpectralBuildCachedTables
      r pArg p0 k L piScaled piScaledQ).negativeScalars.getD
        j gzero =
      highBandEtaSpectralNegativeModeScalarWithPi
        (p0 + k + 2) (j + 1) piScaledQ := by
  simp [highBandEtaSpectralBuildCachedTables,
    highBandEtaSpectralNegativeScalarTable,
    Array.getD, hj]

/-- With the canonical precision-q Machin value, a positive scalar table
lookup is exactly the legacy fixed-point integration scalar. -/
theorem highBandEtaSpectralBuildCachedTables_positiveScalar_getD_legacy
    (r pArg p0 k L : ℕ) (piScaled : ℤ)
    (j : ℕ) (hj : j < L) :
    (highBandEtaSpectralBuildCachedTables
      r pArg p0 k L piScaled (piFx (p0 + k + 2))).positiveScalars.getD
        j gzero =
      highBandEtaSpectralPositiveModeScalar (p0 + k + 2) (j + 1) := by
  rw [highBandEtaSpectralBuildCachedTables_positiveScalar_getD
    r pArg p0 k L piScaled (piFx (p0 + k + 2)) j hj]
  exact highBandEtaSpectralPositiveModeScalarWithPi_eq
    (p0 + k + 2) (j + 1)

/-- Negative-mode counterpart of the canonical scalar-table lookup. -/
theorem highBandEtaSpectralBuildCachedTables_negativeScalar_getD_legacy
    (r pArg p0 k L : ℕ) (piScaled : ℤ)
    (j : ℕ) (hj : j < L) :
    (highBandEtaSpectralBuildCachedTables
      r pArg p0 k L piScaled (piFx (p0 + k + 2))).negativeScalars.getD
        j gzero =
      highBandEtaSpectralNegativeModeScalar (p0 + k + 2) (j + 1) := by
  rw [highBandEtaSpectralBuildCachedTables_negativeScalar_getD
    r pArg p0 k L piScaled (piFx (p0 + k + 2)) j hj]
  exact highBandEtaSpectralNegativeModeScalarWithPi_eq
    (p0 + k + 2) (j + 1)

/-! ## Cached primitive evaluation -/

/-- One positive primitive mode consuming precomputed coefficient and
integration-scalar table entries.  Only endpoint phases and the two rounded
products remain in the query. -/
noncomputable def highBandEtaSpectralCachedPositiveModeTerm
    (p0 k m : ℕ) (coefficient scalar : GFx)
    (piScaled num den : ℤ) : GFx :=
  let q := p0 + k + 2
  let phaseX :=
    highBandEtaSpectralRationalPhaseWithPi
      p0 k piScaled num den (-((m : ℤ)))
  let phaseStart :=
    highBandEtaSpectralRationalPhaseWithPi
      p0 k piScaled (-den) den (-((m : ℤ)))
  GFx.mulR q (GFx.mulR q coefficient scalar)
    (GFx.sub phaseX phaseStart)

/-- One negative primitive mode consuming precomputed coefficient and
integration-scalar table entries. -/
noncomputable def highBandEtaSpectralCachedNegativeModeTerm
    (p0 k m : ℕ) (coefficient scalar : GFx)
    (piScaled num den : ℤ) : GFx :=
  let q := p0 + k + 2
  let phaseX :=
    highBandEtaSpectralRationalPhaseWithPi
      p0 k piScaled num den (m : ℤ)
  let phaseStart :=
    highBandEtaSpectralRationalPhaseWithPi
      p0 k piScaled (-den) den (m : ℤ)
  GFx.mulR q (GFx.mulR q coefficient scalar)
    (GFx.sub phaseX phaseStart)

/-- Finite symmetric primitive evaluated exclusively from cached DFT
coefficients and cached integration scalars. -/
noncomputable def highBandEtaSpectralPrimitiveFiniteSumFixedPointCached
    (r pArg p0 k L : ℕ) (tables : HighBandEtaSpectralCachedTables)
    (piScaled num den : ℤ) : GFx :=
  let q := p0 + k + 2
  let zeroTerm :=
    GFx.mulR q tables.zeroCoefficient
      (highBandEtaSpectralRationalOffsetFixedPoint q num den)
  let positiveTerms :=
    highBandEtaSpectralFixedPointTermSum q L
      (fun j =>
        highBandEtaSpectralCachedPositiveModeTerm
          p0 k (j + 1)
          (tables.positiveCoefficients.getD j gzero)
          (tables.positiveScalars.getD j gzero)
          piScaled num den)
  let negativeTerms :=
    highBandEtaSpectralFixedPointTermSum q L
      (fun j =>
        highBandEtaSpectralCachedNegativeModeTerm
          p0 k (j + 1)
          (tables.negativeCoefficients.getD j gzero)
          (tables.negativeScalars.getD j gzero)
          piScaled num den)
  GFx.add zeroTerm (GFx.add positiveTerms negativeTerms)

/-- Support-clamped primitive evaluated from the same reusable cache. -/
noncomputable def highBandEtaSpectralPrimitiveFiniteSumFixedPointCachedClamped
    (r pArg p0 k L : ℕ) (tables : HighBandEtaSpectralCachedTables)
    (piScaled num den : ℤ) : GFx :=
  if num ≤ -den then gzero
  else if den ≤ num then
    highBandEtaSpectralPrimitiveFiniteSumFixedPointCached
      r pArg p0 k L tables piScaled den den
  else
    highBandEtaSpectralPrimitiveFiniteSumFixedPointCached
      r pArg p0 k L tables piScaled num den

/-- The real primitive projection of the cache-backed evaluator. -/
noncomputable def highBandEtaSpectralPrimitiveRealFixedPointCached
    (r pArg p0 k L : ℕ) (tables : HighBandEtaSpectralCachedTables)
    (piScaled num den : ℤ) : GFx :=
  ⟨(highBandEtaSpectralPrimitiveFiniteSumFixedPointCachedClamped
      r pArg p0 k L tables piScaled num den).re, 0⟩

/-- A cached term agrees with the existing positive-mode formula once the
array lookup supplies the direct DFT coefficient and integrated scalar. -/
theorem highBandEtaSpectralCachedPositiveModeTerm_eq
    (r pArg p0 k m : ℕ) (coefficient scalar : GFx)
    (piScaled piScaledQ num den : ℤ)
    (hcoeff : coefficient =
      highBandEtaSpectralFixedPointDFTCoefficient
        r pArg p0 k (m : ℤ))
    (hscalar : scalar =
      highBandEtaSpectralPositiveModeScalarWithPi
        (p0 + k + 2) m piScaledQ) :
    highBandEtaSpectralCachedPositiveModeTerm
        p0 k m coefficient scalar piScaled num den =
      highBandEtaSpectralPositiveModeTermFixedPointWithPis
        r pArg p0 k m piScaled piScaledQ num den := by
  simp [highBandEtaSpectralCachedPositiveModeTerm,
    highBandEtaSpectralPositiveModeTermFixedPointWithPis,
    hcoeff, hscalar]

/-- Negative-mode counterpart of the cached-term identity. -/
theorem highBandEtaSpectralCachedNegativeModeTerm_eq
    (r pArg p0 k m : ℕ) (coefficient scalar : GFx)
    (piScaled piScaledQ num den : ℤ)
    (hcoeff : coefficient =
      highBandEtaSpectralFixedPointDFTCoefficient
        r pArg p0 k (-((m : ℤ))))
    (hscalar : scalar =
      highBandEtaSpectralNegativeModeScalarWithPi
        (p0 + k + 2) m piScaledQ) :
    highBandEtaSpectralCachedNegativeModeTerm
        p0 k m coefficient scalar piScaled num den =
      highBandEtaSpectralNegativeModeTermFixedPointWithPis
        r pArg p0 k m piScaled piScaledQ num den := by
  simp [highBandEtaSpectralCachedNegativeModeTerm,
    highBandEtaSpectralNegativeModeTermFixedPointWithPis,
    hcoeff, hscalar]

/-- Congruence for the coordinate-wise fixed-point term accumulator. -/
theorem highBandEtaSpectralFixedPointTermSum_congr
    (q L : ℕ) (terms₁ terms₂ : ℕ → GFx)
    (hterms : ∀ j < L, terms₁ j = terms₂ j) :
    highBandEtaSpectralFixedPointTermSum q L terms₁ =
      highBandEtaSpectralFixedPointTermSum q L terms₂ := by
  unfold highBandEtaSpectralFixedPointTermSum
  congr 1
  · apply Finset.sum_congr rfl
    intro j hj
    exact congrArg GFx.re (hterms j (Finset.mem_range.mp hj))
  · apply Finset.sum_congr rfl
    intro j hj
    exact congrArg GFx.im (hterms j (Finset.mem_range.mp hj))

/-- The table-backed finite primitive equals the two-pi cached direct
primitive for a canonical precision-p0 phase cache.  No precision-q
restriction is needed: the integration scalars are built from the supplied
piScaledQ and are consumed unchanged. -/
theorem highBandEtaSpectralPrimitiveFiniteSumFixedPointCached_eq
    (r pArg p0 k L : ℕ) (piScaled piScaledQ num den : ℤ)
    (hpi : piScaled = piFx p0) :
    highBandEtaSpectralPrimitiveFiniteSumFixedPointCached
        r pArg p0 k L
        (highBandEtaSpectralBuildCachedTables
          r pArg p0 k L piScaled piScaledQ)
        piScaled num den =
      highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPis
        r pArg p0 k L piScaled piScaledQ num den := by
  let tables := highBandEtaSpectralBuildCachedTables
    r pArg p0 k L piScaled piScaledQ
  have hzero :
      tables.zeroCoefficient =
        highBandEtaSpectralFixedPointDFTCoefficient
          r pArg p0 k 0 := by
    simpa [tables] using
      highBandEtaSpectralBuildCachedTables_zeroCoefficient_eq
        r pArg p0 k L piScaled piScaledQ hpi
  have hzeroTerm :
      GFx.mulR (p0 + k + 2) tables.zeroCoefficient
        (highBandEtaSpectralRationalOffsetFixedPoint
          (p0 + k + 2) num den) =
      highBandEtaSpectralZeroModeTermFixedPoint
        r pArg p0 k num den := by
    rw [hzero]
    rfl
  have hpos :
      highBandEtaSpectralFixedPointTermSum (p0 + k + 2) L
        (fun j =>
          highBandEtaSpectralCachedPositiveModeTerm
            p0 k (j + 1)
            (tables.positiveCoefficients.getD j gzero)
            (tables.positiveScalars.getD j gzero)
            piScaled num den) =
      highBandEtaSpectralFixedPointTermSum (p0 + k + 2) L
        (fun j =>
          highBandEtaSpectralPositiveModeTermFixedPointWithPis
            r pArg p0 k (j + 1) piScaled piScaledQ num den) := by
    apply highBandEtaSpectralFixedPointTermSum_congr
    intro j hj
    have hcoeff :=
      highBandEtaSpectralBuildCachedTables_positiveCoefficient_getD
        r pArg p0 k L piScaled piScaledQ hpi j hj
    have hscalar :=
      highBandEtaSpectralBuildCachedTables_positiveScalar_getD
        r pArg p0 k L piScaled piScaledQ j hj
    exact highBandEtaSpectralCachedPositiveModeTerm_eq
      r pArg p0 k (j + 1)
      (tables.positiveCoefficients.getD j gzero)
      (tables.positiveScalars.getD j gzero)
      piScaled piScaledQ num den hcoeff hscalar
  have hneg :
      highBandEtaSpectralFixedPointTermSum (p0 + k + 2) L
        (fun j =>
          highBandEtaSpectralCachedNegativeModeTerm
            p0 k (j + 1)
            (tables.negativeCoefficients.getD j gzero)
            (tables.negativeScalars.getD j gzero)
            piScaled num den) =
      highBandEtaSpectralFixedPointTermSum (p0 + k + 2) L
        (fun j =>
          highBandEtaSpectralNegativeModeTermFixedPointWithPis
            r pArg p0 k (j + 1) piScaled piScaledQ num den) := by
    apply highBandEtaSpectralFixedPointTermSum_congr
    intro j hj
    have hcoeff :=
      highBandEtaSpectralBuildCachedTables_negativeCoefficient_getD
        r pArg p0 k L piScaled piScaledQ hpi j hj
    have hscalar :=
      highBandEtaSpectralBuildCachedTables_negativeScalar_getD
        r pArg p0 k L piScaled piScaledQ j hj
    exact highBandEtaSpectralCachedNegativeModeTerm_eq
      r pArg p0 k (j + 1)
      (tables.negativeCoefficients.getD j gzero)
      (tables.negativeScalars.getD j gzero)
      piScaled piScaledQ num den hcoeff hscalar
  unfold highBandEtaSpectralPrimitiveFiniteSumFixedPointCached
    highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPis
  dsimp only
  rw [hzeroTerm, hpos, hneg]

/-- The cache-backed support clamp is identical to the dual-pi direct clamp
for canonical precision-p0 phase data. -/
theorem highBandEtaSpectralPrimitiveFiniteSumFixedPointCachedClamped_eq
    (r pArg p0 k L : ℕ) (piScaled piScaledQ num den : ℤ)
    (hpi : piScaled = piFx p0) :
    highBandEtaSpectralPrimitiveFiniteSumFixedPointCachedClamped
        r pArg p0 k L
        (highBandEtaSpectralBuildCachedTables
          r pArg p0 k L piScaled piScaledQ)
        piScaled num den =
      highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPis
        r pArg p0 k L piScaled piScaledQ num den := by
  simp [highBandEtaSpectralPrimitiveFiniteSumFixedPointCachedClamped,
    highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPis,
    highBandEtaSpectralPrimitiveFiniteSumFixedPointCached_eq,
    hpi]

/-- The cache-backed real primitive agrees with the dual-pi direct
primitive for canonical precision-p0 phase data. -/
theorem highBandEtaSpectralPrimitiveRealFixedPointCached_eq
    (r pArg p0 k L : ℕ) (piScaled piScaledQ num den : ℤ)
    (hpi : piScaled = piFx p0) :
    highBandEtaSpectralPrimitiveRealFixedPointCached
        r pArg p0 k L
        (highBandEtaSpectralBuildCachedTables
          r pArg p0 k L piScaled piScaledQ)
        piScaled num den =
      highBandEtaSpectralPrimitiveRealFixedPointWithPis
        r pArg p0 k L piScaled piScaledQ num den := by
  simp [highBandEtaSpectralPrimitiveRealFixedPointCached,
    highBandEtaSpectralPrimitiveRealFixedPointWithPis,
    highBandEtaSpectralPrimitiveFiniteSumFixedPointCachedClamped_eq,
    hpi]

/-- With both Machin caches canonical, the cache-backed real primitive is
exactly the original fixed-point primitive (not merely the WithPis adapter). -/
theorem highBandEtaSpectralPrimitiveRealFixedPointCached_eq_legacy
    (r pArg p0 k L : ℕ) (num den : ℤ) :
    highBandEtaSpectralPrimitiveRealFixedPointCached
        r pArg p0 k L
        (highBandEtaSpectralBuildCachedTables
          r pArg p0 k L (piFx p0) (piFx (p0 + k + 2)))
        (piFx p0) num den =
      highBandEtaSpectralPrimitiveRealFixedPoint
        r pArg p0 k L num den := by
  calc
    highBandEtaSpectralPrimitiveRealFixedPointCached
        r pArg p0 k L
        (highBandEtaSpectralBuildCachedTables
          r pArg p0 k L (piFx p0) (piFx (p0 + k + 2)))
        (piFx p0) num den =
      highBandEtaSpectralPrimitiveRealFixedPointWithPis
        r pArg p0 k L (piFx p0) (piFx (p0 + k + 2)) num den :=
      highBandEtaSpectralPrimitiveRealFixedPointCached_eq
        r pArg p0 k L (piFx p0) (piFx (p0 + k + 2))
        num den rfl
    _ = highBandEtaSpectralPrimitiveRealFixedPoint
        r pArg p0 k L num den :=
      highBandEtaSpectralPrimitiveRealFixedPointWithPis_eq
        r pArg p0 k L num den

/-! ## Cached node and trapezoid evaluators -/

/-- One trapezoid-node kernel weight consuming the shared primitive tables. -/
noncomputable def highBandEtaSpectralKernelNodeWeightFixedPointCached
    (r pArg p0 k L M j : ℕ)
    (tables : HighBandEtaSpectralCachedTables) (piScaled : ℤ) : GFx :=
  let q := p0 + k + 2
  let num := highBandKernelGridNodeNumerator M j
  let den := highBandKernelGridNodeDenominator M
  let upper := highBandEtaSpectralPrimitiveRealFixedPointCached
    r pArg p0 k L tables piScaled (6 * num - 5 * den) den
  let lower := highBandEtaSpectralPrimitiveRealFixedPointCached
    r pArg p0 k L tables piScaled (3 * num - 5 * den) den
  GFx.mulR q (GFx.sub upper lower)
    (highBandEtaSpectralReciprocalSquareFixedPoint q num den)

/-- At canonical precision-p0 Machin data, cached node evaluation agrees
with the existing two-pi node evaluator. -/
theorem highBandEtaSpectralKernelNodeWeightFixedPointCached_eq
    (r pArg p0 k L M j : ℕ) (piScaled piScaledQ : ℤ)
    (hpi : piScaled = piFx p0) :
    highBandEtaSpectralKernelNodeWeightFixedPointCached
        r pArg p0 k L M j
        (highBandEtaSpectralBuildCachedTables
          r pArg p0 k L piScaled piScaledQ) piScaled =
      highBandEtaSpectralKernelNodeWeightFixedPointWithPis
        r pArg p0 k L M j piScaled piScaledQ := by
  simp [highBandEtaSpectralKernelNodeWeightFixedPointCached,
    highBandEtaSpectralKernelNodeWeightFixedPointWithPis,
    highBandEtaSpectralPrimitiveRealFixedPointCached_eq,
    hpi]

/-! ## Materialized node weights and the frequency-query path -/

/-- A trapezoid cache adds the M frequency-independent Poisson node weights
to the shared spectral coefficient/scalar tables. -/
structure HighBandEtaSpectralKernelCachedTables where
  spectral : HighBandEtaSpectralCachedTables
  nodeWeights : Array GFx

/-- Build the complete trapezoid setup.  All DFT coefficients and mode
scalars are built once by the inner spectral cache; every rational Poisson
node weight is then evaluated once and stored in its own array. -/
noncomputable def highBandEtaSpectralBuildKernelCachedTables
    (r pArg p0 k L M : ℕ) (piScaled piScaledQ : ℤ) :
    HighBandEtaSpectralKernelCachedTables :=
  let spectral :=
    highBandEtaSpectralBuildCachedTables
      r pArg p0 k L piScaled piScaledQ
  let nodeWeights :=
    Array.ofFn (fun j : Fin M =>
      highBandEtaSpectralKernelNodeWeightFixedPointCached
        r pArg p0 k L M j.val spectral piScaled)
  { spectral := spectral, nodeWeights := nodeWeights }

/-- The materialized node-weight array has exactly one entry per
trapezoid node. -/
theorem highBandEtaSpectralBuildKernelCachedTables_nodeWeights_size
    (r pArg p0 k L M : ℕ) (piScaled piScaledQ : ℤ) :
    (highBandEtaSpectralBuildKernelCachedTables
      r pArg p0 k L M piScaled piScaledQ).nodeWeights.size = M := by
  simp [highBandEtaSpectralBuildKernelCachedTables]

/-- Every in-range node-weight lookup is the corresponding cached
primitive-derived Poisson weight. -/
theorem highBandEtaSpectralBuildKernelCachedTables_nodeWeights_getD
    (r pArg p0 k L M : ℕ) (piScaled piScaledQ : ℤ)
    (j : ℕ) (hj : j < M) :
    (highBandEtaSpectralBuildKernelCachedTables
      r pArg p0 k L M piScaled piScaledQ).nodeWeights.getD j gzero =
      highBandEtaSpectralKernelNodeWeightFixedPointCached
        r pArg p0 k L M j
        (highBandEtaSpectralBuildCachedTables
          r pArg p0 k L piScaled piScaledQ) piScaled := by
  simp [highBandEtaSpectralBuildKernelCachedTables,
    Array.getD, hj]

/-- With a canonical precision-p0 Machin cache, every stored node weight
equals the existing dual-pi node evaluator. -/
theorem highBandEtaSpectralBuildKernelCachedTables_nodeWeights_getD_eq
    (r pArg p0 k L M : ℕ) (piScaled piScaledQ : ℤ)
    (hpi : piScaled = piFx p0)
    (j : ℕ) (hj : j < M) :
    (highBandEtaSpectralBuildKernelCachedTables
      r pArg p0 k L M piScaled piScaledQ).nodeWeights.getD j gzero =
      highBandEtaSpectralKernelNodeWeightFixedPointWithPis
        r pArg p0 k L M j piScaled piScaledQ := by
  rw [highBandEtaSpectralBuildKernelCachedTables_nodeWeights_getD
    r pArg p0 k L M piScaled piScaledQ j hj]
  exact highBandEtaSpectralKernelNodeWeightFixedPointCached_eq
    r pArg p0 k L M j piScaled piScaledQ hpi

/-- Trapezoid values depend only on the sample entries in the finite
summation range. -/
theorem highBandKernelFixedPointTrapezoidValue_congr_on_range
    (p M : ℕ) (samples₁ samples₂ : ℕ → GFx)
    (hsamples : ∀ j ∈ Finset.range M, samples₁ j = samples₂ j) :
    highBandKernelFixedPointTrapezoidValue p M samples₁ =
      highBandKernelFixedPointTrapezoidValue p M samples₂ := by
  unfold highBandKernelFixedPointTrapezoidValue
    highBandKernelFixedPointDiscreteMean
  apply congrArg (fun z : ℂ => (4 / 3 : ℝ) * z.re)
  apply congrArg (fun z : ℂ => (M : ℂ)⁻¹ * z)
  apply Finset.sum_congr rfl
  intro j hj
  rw [hsamples j hj]

/-- Complete frequency query over a materialized trapezoid cache.  Each node
does one array read; only its signed rational phase and the final rounded
sample product are recomputed for the new frequency. -/
noncomputable def highBandEtaSpectralKernelTrapezoidValueCached
    (r pArg p0 k L Lphase s M : ℕ)
    (X piScaled : ℤ) (tables : HighBandEtaSpectralKernelCachedTables) : ℝ :=
  highBandKernelFixedPointTrapezoidValue
    (p0 + k + 2) M
    (fun j =>
      highBandKernelFixedPointSample
        (p0 + k + 2)
        (tables.nodeWeights.getD j gzero)
        (highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi
          p0 k Lphase s M j X piScaled))

/-- The fully materialized array-backed trapezoid is evaluator-identical to
the existing dual-pi evaluator for canonical precision-p0 phase data. -/
theorem highBandEtaSpectralKernelTrapezoidValueCached_eq
    (r pArg p0 k L Lphase s M : ℕ)
    (X piScaled piScaledQ : ℤ)
    (hpi : piScaled = piFx p0) :
    highBandEtaSpectralKernelTrapezoidValueCached
        r pArg p0 k L Lphase s M X piScaled
        (highBandEtaSpectralBuildKernelCachedTables
          r pArg p0 k L M piScaled piScaledQ) =
      highBandEtaSpectralKernelTrapezoidValueWithPis
        r pArg p0 k L Lphase s M X piScaled piScaledQ := by
  unfold highBandEtaSpectralKernelTrapezoidValueCached
    highBandEtaSpectralKernelTrapezoidValueWithPis
  apply highBandKernelFixedPointTrapezoidValue_congr_on_range
  intro j hj
  rw [highBandEtaSpectralBuildKernelCachedTables_nodeWeights_getD_eq
    r pArg p0 k L M piScaled piScaledQ hpi j
    (Finset.mem_range.mp hj)]

/-- End-to-end identity with the original high-band trapezoid evaluator:
materialized sample, DFT, scalar, and node-weight tables recover the direct
canonical evaluator when both shared Machin caches are supplied canonically. -/
theorem highBandEtaSpectralKernelTrapezoidValueCached_eq_legacy
    (r pArg p0 k L Lphase s M : ℕ) (X : ℤ) :
    highBandEtaSpectralKernelTrapezoidValueCached
        r pArg p0 k L Lphase s M X (piFx p0)
        (highBandEtaSpectralBuildKernelCachedTables
          r pArg p0 k L M (piFx p0) (piFx (p0 + k + 2))) =
      highBandKernelFixedPointTrapezoidValue
        (p0 + k + 2) M
        (fun j =>
          highBandKernelFixedPointSample
            (p0 + k + 2)
            (highBandEtaSpectralKernelNodeWeightFixedPoint
              r pArg p0 k L M j)
            (highBandEtaSpectralKernelNodePhaseSignedFixedPoint
              p0 k Lphase s M j X)) := by
  calc
    highBandEtaSpectralKernelTrapezoidValueCached
        r pArg p0 k L Lphase s M X (piFx p0)
        (highBandEtaSpectralBuildKernelCachedTables
          r pArg p0 k L M (piFx p0) (piFx (p0 + k + 2))) =
      highBandEtaSpectralKernelTrapezoidValueWithPis
        r pArg p0 k L Lphase s M X
        (piFx p0) (piFx (p0 + k + 2)) :=
      highBandEtaSpectralKernelTrapezoidValueCached_eq
        r pArg p0 k L Lphase s M X (piFx p0)
        (piFx (p0 + k + 2)) rfl
    _ = highBandKernelFixedPointTrapezoidValue
        (p0 + k + 2) M
        (fun j =>
          highBandKernelFixedPointSample
            (p0 + k + 2)
            (highBandEtaSpectralKernelNodeWeightFixedPoint
              r pArg p0 k L M j)
            (highBandEtaSpectralKernelNodePhaseSignedFixedPoint
              p0 k Lphase s M j X)) :=
      highBandEtaSpectralKernelTrapezoidValueWithPis_eq
        r pArg p0 k L Lphase s M X

end ThreeTen
end DirichletDivisor
