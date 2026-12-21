module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostArithmetic

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- One DFT summand is the product of a normalized eta sample and a
unit-circle phase word. The generic rounded-product estimate therefore
bounds its integer coordinates by 77 fixed-point units. -/
theorem highBandEtaSpectralDFTSummand_coordinateMagnitude_le
    (q : ℕ) (sample phase : GFx)
    (hsample :
      highBandEtaSpectralCoordinateMagnitude sample ≤
        19 * (2 : ℝ) ^ q)
    (hphase :
      highBandEtaSpectralCoordinateMagnitude phase ≤
        2 * (2 : ℝ) ^ q) :
    highBandEtaSpectralCoordinateMagnitude (GFx.mulR q sample phase) ≤
      77 * (2 : ℝ) ^ q := by
  have hprod :=
    highBandEtaSpectralCoordinateMagnitude_mulR_le
      q sample phase 19 2 (by norm_num) (by norm_num)
      hsample hphase
  have hscale : 1 ≤ (2 : ℝ) ^ q :=
    one_le_pow₀ (by norm_num)
  calc
    _ ≤ 2 * 19 * 2 * (2 : ℝ) ^ q + 1 := by
      simpa only [mul_assoc, mul_left_comm, mul_comm] using hprod
    _ ≤ 77 * (2 : ℝ) ^ q := by nlinarith [hscale]

/-- The complete signed DFT numerator accumulator has coordinate width
linear in the number M of dyadic sample nodes. This bounds the actual
integer coordinates before the subsequent fixed-point normalization. -/
theorem highBandEtaSpectralFixedPointDFTSum_coordinateMagnitude_le
    (r pArg p0 k : ℕ) (m : ℤ)
    (hEta : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.highBandKernelFixedPointEtaGridSample
          r pArg (p0 + k + 2) j) ≤
        19 * (2 : ℝ) ^ (p0 + k + 2))
    (hPhase : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) ≤
        2 * (2 : ℝ) ^ (p0 + k + 2)) :
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m) ≤
      (2 ^ (r + 1) : ℝ) * 77 *
        (2 : ℝ) ^ (p0 + k + 2) := by
  let q : ℕ := p0 + k + 2
  let M : ℕ := 2 ^ (r + 1)
  let terms : ℕ → GFx := fun j =>
    GFx.mulR q
      (GFx.highBandKernelFixedPointEtaGridSample r pArg q j)
      (highBandEtaSpectralFixedPointPhase p0 k r pArg j m)
  have hterms : ∀ j, j < M →
      highBandEtaSpectralCoordinateMagnitude (terms j) ≤
        77 * (2 : ℝ) ^ q := by
    intro j hj
    exact highBandEtaSpectralDFTSummand_coordinateMagnitude_le
      q
      (GFx.highBandKernelFixedPointEtaGridSample r pArg q j)
      (highBandEtaSpectralFixedPointPhase p0 k r pArg j m)
      (by simpa [q, M] using hEta j hj)
      (by simpa [q, M] using hPhase j hj)
  have hsum :=
    highBandEtaSpectralCoordinateMagnitude_rangeSum_le
      M terms (77 * (2 : ℝ) ^ q) (by positivity) hterms
  simpa [highBandEtaSpectralFixedPointDFTSum, q, M, terms, mul_assoc] using hsum

/-- Any retained signed rational-mode phase has bounded integer
coordinates under the common scheduled error envelope. This is an
intermediate-width result, not merely a bound on the represented complex
value: it converts the already-proved circle-character error into a
coordinate bound at the table's fixed-point scale. -/
theorem highBandEtaSpectralFixedPointPhase_coordinateMagnitude_le_of_error_envelope
    (p0 k r pArg j L : ℕ) (m : ℤ)
    (hrArg : r ≤ pArg)
    (hj : j < 2 ^ (r + 1))
    (hmode : |(m : ℝ)| ≤ (L : ℝ))
    (hRangeL : 16 * (L : ℝ) ≤ 2 ^ (k + 1))
    (hAngleSmallL :
      20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k)
    (hEnvelope :
      GFx.realExpSquareError (p0 + k + 2)
          ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
            2 ^ (p0 + k + 2)) k +
        2 * (20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) ≤ 1) :
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) ≤
      2 * (2 : ℝ) ^ (p0 + k + 2) := by
  have hRangeM :
      16 * |(m : ℝ)| ≤ 2 ^ (k + 1) :=
    (mul_le_mul_of_nonneg_left hmode (by norm_num)).trans hRangeL
  have hangleMul :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) ≤
        20 * (L : ℝ) * ((p0 : ℝ) + 1) := by
    exact mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left hmode (by norm_num))
      (by positivity)
  have hangleM :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤
        20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) := by
    exact add_le_add
      (div_le_div_of_nonneg_right hangleMul (by positivity))
      le_rfl
  have hAngleSmallM :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1 :=
    hangleM.trans hAngleSmallL
  have hcircle :=
    highBandEtaSpectralFixedPointPhase_circle_error
      p0 k r pArg j m hrArg hj hRangeM hAngleSmallM hp0
  have herror :
      ‖GFx.val (p0 + k + 2)
          (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) -
        AddCircle.fourier (-m)
          (GFx.bumpMassGridPoint r pArg j :
            AddCircle highBandEtaPeriod)‖ ≤
        GFx.realExpSquareError (p0 + k + 2)
            ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
              2 ^ (p0 + k + 2)) k +
          2 * (20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
            1 / (2 * 2 ^ p0)) := by
    calc
      _ ≤ GFx.realExpSquareError (p0 + k + 2)
              ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                2 ^ (p0 + k + 2)) k +
            2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
              1 / (2 * 2 ^ p0)) := hcircle
      _ ≤ _ := by
        linarith [mul_le_mul_of_nonneg_left hangleM (by norm_num : (0 : ℝ) ≤ 2)]
  have hunit :
      ‖AddCircle.fourier (-m)
          (GFx.bumpMassGridPoint r pArg j :
            AddCircle highBandEtaPeriod)‖ = 1 := by
    first
      | exact Circle.norm_coe _
      | (rw [AddCircle.fourier_apply]; exact Circle.norm_coe _)
  have hphaseOne :
      GFx.realExpSquareError (p0 + k + 2)
          ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
            2 ^ (p0 + k + 2)) k +
        2 * (20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) ≤ 1 := hEnvelope
  exact highBandEtaSpectralPhase_coordinateMagnitude_le
    (p0 + k + 2)
    (highBandEtaSpectralFixedPointPhase p0 k r pArg j m)
    (AddCircle.fourier (-m)
      (GFx.bumpMassGridPoint r pArg j : AddCircle highBandEtaPeriod))
    (GFx.realExpSquareError (p0 + k + 2)
        ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
          2 ^ (p0 + k + 2)) k +
      2 * (20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0)))
    hunit herror hphaseOne

/-- The common schedule supplies the error envelope for every retained
primitive mode, so the preceding width estimate applies throughout the
actual finite DFT coefficient table. -/
theorem highBandEtaSpectralFixedPointPhase_coordinateMagnitude_le_of_schedule
    (N j : ℕ) (m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hmode :
      |(m : ℝ)| ≤ (highBandEtaSpectralPrimitiveCutoff N : ℝ))
    (hj : j < 2 ^ (highBandEtaSpectralGridExponent N + 1)) :
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralFixedPointPhase
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N) j m) ≤
      2 * (2 : ℝ) ^
        (highBandEtaSpectralOutputBits N) := by
  let lgN := highBandEtaSpectralLogBits N
  let r := highBandEtaSpectralGridExponent N
  let L := highBandEtaSpectralPrimitiveCutoff N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let q := p0 + k + 2
  have hcontract :=
    highBandEtaSpectralRetainedModePrecisionContract N (by omega) hTarget
  rcases hcontract with
    ⟨hr, hrArg, hrq, hqp, hrp0k, hp0, hq, hsize,
      hRangeL, hAngleSmallL, hcut, hgrid, hA⟩
  have hLdyadic :
      (L : ℝ) ≤
        (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) := by
    calc
      (L : ℝ) ≤ (2 : ℝ) ^ (6 * lgN) :=
        highBandEtaSpectralPrimitiveCutoff_le_dyadic N hTarget
      _ ≤ (2 : ℝ) ^ (6 * lgN + 5) :=
        pow_le_pow_right₀ (by norm_num) (by omega)
  have hphaseBound :=
    highBandEtaSpectralPrimitivePhaseErrorBound_le N L hN hLdyadic
  have hphaseBound' :
      GFx.realExpSquareError q
          ((18 * ((q : ℝ) + 4) + 4) / 2 ^ q) k +
        2 * (20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) ≤ 1 := by
    have hone :
        1 / (2 : ℝ) ^ (9 * lgN) ≤ 1 := by
      apply (div_le_one (by positivity)).2
      exact one_le_pow₀ (by norm_num)
    exact le_trans hphaseBound hone
  have hresult :=
    highBandEtaSpectralFixedPointPhase_coordinateMagnitude_le_of_error_envelope
      p0 k r pArg j L m hrArg
      (by simpa [r] using hj) hmode hRangeL hAngleSmallL hp0 hphaseBound'
  first
    | exact hresult
    | simpa [r, pArg, p0, k, q,
        highBandEtaSpectralOutputBits,
        highBandEtaSpectralPiBits,
        highBandEtaSpectralRangeBits] using hresult

/-- The direct phase-error certificate for each Fourier character
implies the coordinate-width hypothesis needed by the DFT accumulator. -/
theorem highBandEtaSpectralFixedPointDFTSum_coordinateMagnitude_le_of_phase_error
    (r pArg p0 k : ℕ) (m : ℤ) (ε : ℝ)
    (hEta : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.highBandKernelFixedPointEtaGridSample
          r pArg (p0 + k + 2) j) ≤
        19 * (2 : ℝ) ^ (p0 + k + 2))
    (hε : ε ≤ 1)
    (hPhase : ∀ j, j < 2 ^ (r + 1) →
      ‖GFx.val (p0 + k + 2)
          (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) -
        AddCircle.fourier (-m)
          (GFx.bumpMassGridPoint r pArg j :
            AddCircle highBandEtaPeriod)‖ ≤ ε) :
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m) ≤
      (2 ^ (r + 1) : ℝ) * 77 *
        (2 : ℝ) ^ (p0 + k + 2) := by
  apply highBandEtaSpectralFixedPointDFTSum_coordinateMagnitude_le
    r pArg p0 k m hEta
  intro j hj
  exact highBandEtaSpectralPhase_coordinateMagnitude_le
    (p0 + k + 2)
    (highBandEtaSpectralFixedPointPhase p0 k r pArg j m)
    (AddCircle.fourier (-m)
      (GFx.bumpMassGridPoint r pArg j : AddCircle highBandEtaPeriod))
    ε
    (by
      first
        | exact Circle.norm_coe _
        | (rw [AddCircle.fourier_apply]; exact Circle.norm_coe _))
    (hPhase j hj) hε

/-- The fixed-point reciprocal of the DFT grid size has coordinate
magnitude at most ((1/M+2^{-q})2^q). This retains the cancellation by
the grid size when it multiplies the unnormalized DFT accumulator. -/
theorem highBandEtaSpectralInverseGridScale_coordinateMagnitude_le
    (q r : ℕ) :
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralInverseGridScale q r) ≤
      (1 / (2 ^ (r + 1) : ℕ) +
        1 / (2 : ℝ) ^ q) * (2 : ℝ) ^ q := by
  let M : ℝ := (2 ^ (r + 1) : ℕ)
  have hM : 0 < M := by dsimp [M]; positivity
  have hden : (0 : ℤ) < (2 : ℤ) ^ (r + 1) := by positivity
  have hround := highBandEtaSpectralRdivGAbs_le
    ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1)) hden
  have hnum :
      |(((2 : ℤ) ^ q : ℤ) : ℝ)| = (2 : ℝ) ^ q := by
    push_cast
    exact abs_of_nonneg (by positivity)
  have hdenCast :
      (((2 : ℤ) ^ (r + 1) : ℤ) : ℝ) = M := by
    simp [M]
  have hreal :
      |((GFx.rdivG ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1)) : ℤ) : ℝ)| ≤
        (2 : ℝ) ^ q / M + 1 := by
    simpa [hnum, hdenCast] using hround
  have htarget :
      (2 : ℝ) ^ q / M + 1 =
        (1 / M + 1 / (2 : ℝ) ^ q) * (2 : ℝ) ^ q := by
    field_simp
  change max
    |((GFx.rdivG ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1)) : ℤ) : ℝ)|
    |((0 : ℤ) : ℝ)| ≤
      (1 / M + 1 / (2 : ℝ) ^ q) * (2 : ℝ) ^ q
  have h0 : (0 : ℝ) ≤ (1 / M + 1 / (2 : ℝ) ^ q) * (2 : ℝ) ^ q :=
    mul_nonneg (add_nonneg (one_div_nonneg.2 hM.le) (by positivity)) (by positivity)
  exact max_le (hreal.trans htarget.le) (by simpa using h0)

/-- The normalized finite DFT coefficient has O(2^q) integer
coordinates. The reciprocal grid factor cancels the M in the unnormalized
DFT sum; only the two rounded-product ulps remain. -/
theorem highBandEtaSpectralFixedPointDFTCoefficient_coordinateMagnitude_le
    (r pArg p0 k : ℕ) (m : ℤ)
    (hsize : 2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2))
    (hEta : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.highBandKernelFixedPointEtaGridSample
          r pArg (p0 + k + 2) j) ≤
        19 * (2 : ℝ) ^ (p0 + k + 2))
    (hPhase : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) ≤
        2 * (2 : ℝ) ^ (p0 + k + 2)) :
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralFixedPointDFTCoefficient
          r pArg p0 k m) ≤
      309 * (2 : ℝ) ^ (p0 + k + 2) := by
  let q : ℕ := p0 + k + 2
  let M : ℝ := (2 ^ (r + 1) : ℕ)
  have hsum :=
    highBandEtaSpectralFixedPointDFTSum_coordinateMagnitude_le
      r pArg p0 k m hEta hPhase
  have hsum' :
      highBandEtaSpectralCoordinateMagnitude
          (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m) ≤
        (77 * M) * (2 : ℝ) ^ q := by
    calc
      _ ≤ M * 77 * (2 : ℝ) ^ q := by
        simpa [M, q] using hsum
      _ = (77 * M) * (2 : ℝ) ^ q := by ring
  have hscaleWord :=
    highBandEtaSpectralInverseGridScale_coordinateMagnitude_le q r
  have hscaleNonneg :
      0 ≤ (1 / M + 1 / (2 : ℝ) ^ q) := by positivity
  have hprod :=
    highBandEtaSpectralCoordinateMagnitude_mulR_le
      q
      (highBandEtaSpectralInverseGridScale q r)
      (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m)
      (1 / M + 1 / (2 : ℝ) ^ q) (77 * M)
      hscaleNonneg (by positivity) hscaleWord hsum'
  have hMscale : M ≤ (2 : ℝ) ^ q := by
    have h := (Nat.cast_le (α := ℝ)).mpr hsize
    simpa [M, q] using h
  have hratio :
      (1 / M + 1 / (2 : ℝ) ^ q) * (77 * M) ≤ 154 := by
    have hsplit :
        (1 / M + 1 / (2 : ℝ) ^ q) * (77 * M) =
          77 * (1 + M / (2 : ℝ) ^ q) := by
      have hMne : M ≠ 0 := by
        have : 0 < M := by dsimp [M]; positivity
        exact this.ne'
      have hqne : (2 : ℝ) ^ q ≠ 0 := by positivity
      field_simp
    rw [hsplit]
    have hfrac : M / (2 : ℝ) ^ q ≤ 1 :=
      (div_le_one (by positivity)).2 hMscale
    nlinarith
  have hscale : (1 : ℝ) ≤ (2 : ℝ) ^ q :=
    one_le_pow₀ (by norm_num)
  calc
    _ ≤ 2 *
        ((1 / M + 1 / (2 : ℝ) ^ q) * (77 * M)) *
          (2 : ℝ) ^ q + 1 := by
      simpa [q, M, highBandEtaSpectralFixedPointDFTCoefficient, mul_assoc] using hprod
    _ ≤ 2 * 154 * (2 : ℝ) ^ q + 1 := by
      exact add_le_add
        (mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hratio (by norm_num))
          (by positivity))
        le_rfl
    _ ≤ 309 * (2 : ℝ) ^ q := by nlinarith [hscale]

/-- Under the complete numerical precision contract, every
retained signed DFT coefficient has bounded integer coordinates. This
composes the explicit mass-grid and reciprocal width bounds, the scheduled
unit-circle phase width, the O(M) numerator accumulator, and the rounded
1/M normalization. -/
theorem highBandEtaSpectralFixedPointDFTCoefficient_coordinateMagnitude_le_of_schedule
    (N : ℕ) (m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hmode :
      |(m : ℝ)| ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ))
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
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralFixedPointDFTCoefficient
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) m) ≤
      309 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  let lgN := highBandEtaSpectralLogBits N
  let r := highBandEtaSpectralGridExponent N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let q := highBandEtaSpectralOutputBits N
  have hcontract :=
    highBandEtaSpectralRetainedModePrecisionContract N (by omega) hTarget
  rcases hcontract with
    ⟨hr, hrArg, hrq, hqp, hrp0k, hp0, hq8, hsize,
      hRangeL, hAngleSmallL, hcut, hgrid, hA⟩
  have hEta : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.highBandKernelFixedPointEtaGridSample r pArg q j) ≤
        19 * (2 : ℝ) ^ q := by
    intro j hj
    exact highBandEtaSpectralEtaGridSample_coordinateMagnitude_le
      r pArg q j hr hrArg hrq hqp
      (by simpa [r, pArg, q] using hbudget)
      hA (by simpa [r, pArg, q] using hsmall) hj
  have hPhase : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) ≤
        2 * (2 : ℝ) ^ q := by
    intro j hj
    have h := highBandEtaSpectralFixedPointPhase_coordinateMagnitude_le_of_schedule
      N j m hN hTarget hmode (by simpa [r] using hj)
    simpa [p0, k, r, pArg, q,
      highBandEtaSpectralOutputBits,
      highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits] using h
  have hresult :=
    highBandEtaSpectralFixedPointDFTCoefficient_coordinateMagnitude_le
      r pArg p0 k m (by simpa [q, r, p0, k,
        highBandEtaSpectralOutputBits,
        highBandEtaSpectralPiBits,
        highBandEtaSpectralRangeBits] using hsize)
      (by first | exact hEta | simpa [q, p0, k, highBandEtaSpectralOutputBits, highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits] using hEta)
      (by first | exact hPhase | simpa [q, p0, k, highBandEtaSpectralOutputBits, highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits] using hPhase)
  simpa [r, pArg, p0, k, q,
    highBandEtaSpectralOutputBits,
    highBandEtaSpectralPiBits,
    highBandEtaSpectralRangeBits] using hresult

/-- A rational primitive endpoint phase has O(2^q) integer
coordinates under the same retained-mode phase-error envelope as the DFT
characters. -/
theorem highBandEtaSpectralRationalPhase_coordinateMagnitude_le_of_error_envelope
    (p0 k : ℕ) (num den : ℤ) (m : ℤ) (L : ℕ)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hmode : |(m : ℝ)| ≤ (L : ℝ))
    (hRangeL : 16 * (L : ℝ) ≤ 2 ^ (k + 1))
    (hAngleSmallL :
      20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k)
    (hEnvelope :
      GFx.realExpSquareError (p0 + k + 2)
          ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
            2 ^ (p0 + k + 2)) k +
        2 * (20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) ≤ 1) :
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralRationalPhase p0 k num den m) ≤
      2 * (2 : ℝ) ^ (p0 + k + 2) := by
  have hRangeM :
      16 * |(m : ℝ)| ≤ 2 ^ (k + 1) :=
    (mul_le_mul_of_nonneg_left hmode (by norm_num)).trans hRangeL
  have hangleMul :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) ≤
        20 * (L : ℝ) * ((p0 : ℝ) + 1) := by
    exact mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left hmode (by norm_num))
      (by positivity)
  have hangleM :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤
        20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) := by
    exact add_le_add
      (div_le_div_of_nonneg_right hangleMul (by positivity))
      le_rfl
  have hAngleSmallM :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1 :=
    hangleM.trans hAngleSmallL
  have hphase :=
    highBandEtaSpectralRationalPhase_error
      p0 k num den m hden hx hRangeM hAngleSmallM hp0
  have herror :
      ‖GFx.val (p0 + k + 2)
          (highBandEtaSpectralRationalPhase p0 k num den m) -
        Complex.exp
          (Complex.I *
            ((-Real.pi * (m : ℝ) *
              ((num : ℝ) / (den : ℝ)) : ℝ) : ℂ))‖ ≤
        GFx.realExpSquareError (p0 + k + 2)
            ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
              2 ^ (p0 + k + 2)) k +
          2 * (20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
            1 / (2 * 2 ^ p0)) := by
    calc
      _ ≤ GFx.realExpSquareError (p0 + k + 2)
              ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                2 ^ (p0 + k + 2)) k +
            2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
              1 / (2 * 2 ^ p0)) := hphase
      _ ≤ _ := by
        linarith [mul_le_mul_of_nonneg_left hangleM (by norm_num : (0 : ℝ) ≤ 2)]
  have hunit :
      ‖Complex.exp
          (Complex.I *
            ((-Real.pi * (m : ℝ) *
              ((num : ℝ) / (den : ℝ)) : ℝ) : ℂ))‖ = 1 := by
    rw [Complex.norm_exp]
    simp [Complex.mul_re]
  exact highBandEtaSpectralPhase_coordinateMagnitude_le
    (p0 + k + 2)
    (highBandEtaSpectralRationalPhase p0 k num den m)
    (Complex.exp
      (Complex.I *
        ((-Real.pi * (m : ℝ) *
          ((num : ℝ) / (den : ℝ)) : ℝ) : ℂ)))
    (GFx.realExpSquareError (p0 + k + 2)
        ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
          2 ^ (p0 + k + 2)) k +
      2 * (20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0)))
    hunit herror hEnvelope

/-- The common schedule supplies the phase-error envelope for every
primitive mode and every rational endpoint in the support interval. -/
theorem highBandEtaSpectralRationalPhase_coordinateMagnitude_le_of_schedule
    (N : ℕ) (num den : ℤ) (m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hmode :
      |(m : ℝ)| ≤ (highBandEtaSpectralPrimitiveCutoff N : ℝ)) :
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralRationalPhase
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) num den m) ≤
      2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  let lgN := highBandEtaSpectralLogBits N
  let L := highBandEtaSpectralPrimitiveCutoff N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let q := p0 + k + 2
  have hcontract :=
    highBandEtaSpectralRetainedModePrecisionContract N (by omega) hTarget
  rcases hcontract with
    ⟨hr, hrArg, hrq, hqp, hrp0k, hp0, hq8, hsize,
      hRangeL, hAngleSmallL, hcut, hgrid, hA⟩
  have hLdyadic :
      (L : ℝ) ≤
        (2 : ℝ) ^ (6 * highBandEtaSpectralLogBits N + 5) := by
    calc
      (L : ℝ) ≤ (2 : ℝ) ^ (6 * lgN) :=
        highBandEtaSpectralPrimitiveCutoff_le_dyadic N hTarget
      _ ≤ (2 : ℝ) ^ (6 * lgN + 5) :=
        pow_le_pow_right₀ (by norm_num) (by omega)
  have hphaseBound :=
    highBandEtaSpectralPrimitivePhaseErrorBound_le N L hN hLdyadic
  have hphaseBound' :
      GFx.realExpSquareError q
          ((18 * ((q : ℝ) + 4) + 4) / 2 ^ q) k +
        2 * (20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) ≤ 1 := by
    have hone :
        1 / (2 : ℝ) ^ (9 * lgN) ≤ 1 := by
      apply (div_le_one (by positivity)).2
      exact one_le_pow₀ (by norm_num)
    exact le_trans hphaseBound hone
  have hresult :=
    highBandEtaSpectralRationalPhase_coordinateMagnitude_le_of_error_envelope
      p0 k num den m L hden hx hmode hRangeL hAngleSmallL hp0 hphaseBound'
  simpa [p0, k, q, highBandEtaSpectralOutputBits,
    highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits] using hresult


/-- Every scheduled normalized DFT coefficient has explicit coordinate
bit widths. The coefficient's 309-unit coordinate envelope is converted
directly to a signed-integer width at the output precision. -/
theorem highBandEtaSpectralFixedPointDFTCoefficientBitLengths_le
    (r pArg p0 k : ℕ) (m : ℤ)
    (hsize : 2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2))
    (hEta : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.highBandKernelFixedPointEtaGridSample
          r pArg (p0 + k + 2) j) ≤
        19 * (2 : ℝ) ^ (p0 + k + 2))
    (hPhase : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) ≤
        2 * (2 : ℝ) ^ (p0 + k + 2)) :
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralFixedPointDFTCoefficient
          r pArg p0 k m).re ≤
      (p0 + k + 2) + Nat.clog 2 309 + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralFixedPointDFTCoefficient
          r pArg p0 k m).im ≤
      (p0 + k + 2) + Nat.clog 2 309 + 1 := by
  let q : ℕ := p0 + k + 2
  have hcoeff :=
    highBandEtaSpectralFixedPointDFTCoefficient_coordinateMagnitude_le
      r pArg p0 k m hsize hEta hPhase
  have hRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k m)
      (309 * (2 : ℝ) ^ q) (by simpa [q] using hcoeff)
  have hIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k m)
      (309 * (2 : ℝ) ^ q) (by simpa [q] using hcoeff)
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k m).re
      309 q (by simpa [q] using hRe),
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k m).im
      309 q (by simpa [q] using hIm)
  ⟩

abbrev highBandEtaSpectralInverseGridScaleRawBitLengths (q r : ℕ) : Prop :=
  (highBandEtaSpectralSignedIntegerBitLength
        (2 * (2 : ℤ) ^ q + (2 : ℤ) ^ (r + 1)) ≤
      q + Nat.clog 2 (2 * 1 + 1) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * (2 : ℤ) ^ (r + 1)) ≤
      q + Nat.clog 2 (2 * 1) + 1) ∧
    highBandEtaSpectralSignedIntegerBitLength
        (GFx.rdivG ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1))) ≤
        q + Nat.clog 2 2 + 1 ∧
      highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralInverseGridScale q r).re ≤
        q + Nat.clog 2 2 + 1 ∧
      highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralInverseGridScale q r).im ≤
        q + Nat.clog 2 2 + 1

/-- Integer-bit accounting for the reciprocal DFT grid scale.
Besides its stored coordinate, this exposes the biased numerator and doubled
denominator used by the actual rational rounded division. -/
theorem highBandEtaSpectralInverseGridScaleRawBitLengths_le
    (q r : ℕ) (hsize : 2 ^ (r + 1) ≤ 2 ^ q) :
    highBandEtaSpectralInverseGridScaleRawBitLengths q r := by
  have hdenZ : (0 : ℤ) < (2 : ℤ) ^ (r + 1) := by positivity
  have hdenReal : 1 ≤ (((2 : ℤ) ^ (r + 1) : ℤ) : ℝ) := by
    have hnat : 1 ≤ 2 ^ (r + 1) := Nat.one_le_two_pow
    exact_mod_cast hnat
  have hnumCast :
      (((2 : ℤ) ^ q : ℤ) : ℝ) = (2 : ℝ) ^ q := by
    push_cast
    rfl
  have hnumAbs :
      |(((2 : ℤ) ^ q : ℤ) : ℝ)| = (2 : ℝ) ^ q := by
    rw [hnumCast, abs_of_nonneg (by positivity)]
  have hround :=
    highBandEtaSpectralRdivGAbs_le
      ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1)) hdenZ
  have hquot :
      |((GFx.rdivG ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1)) : ℤ) : ℝ)| ≤
        (2 : ℝ) ^ q + 1 := by
    calc
      _ ≤ |(((2 : ℤ) ^ q : ℤ) : ℝ)| /
            (((2 : ℤ) ^ (r + 1) : ℤ) : ℝ) + 1 := hround
      _ ≤ (2 : ℝ) ^ q + 1 := by
        rw [hnumAbs]
        exact add_le_add
          (div_le_self (by positivity) hdenReal) le_rfl
  have hquotBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow_add_one
      (GFx.rdivG ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1))) 1 q
      (by simpa using hquot)
  have hgridCoord :=
    highBandEtaSpectralInverseGridScale_coordinateMagnitude_le q r
  let M : ℝ := (2 ^ (r + 1) : ℕ)
  have hMpos : 0 < M := by dsimp [M]; positivity
  have hMge : 1 ≤ M := by
    dsimp [M]
    exact_mod_cast (show 1 ≤ 2 ^ (r + 1) from Nat.one_le_two_pow)
  have hqpos : 0 < (2 : ℝ) ^ q := by positivity
  have hqge : 1 ≤ (2 : ℝ) ^ q := one_le_pow₀ (by norm_num)
  have hfracM : 1 / M ≤ 1 :=
    (div_le_one hMpos).2 hMge
  have hfracQ : 1 / (2 : ℝ) ^ q ≤ 1 :=
    (div_le_one hqpos).2 hqge
  have hsum : 1 / M + 1 / (2 : ℝ) ^ q ≤ 2 := by
    linarith
  have hinvCoord :
      highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralInverseGridScale q r) ≤
        2 * (2 : ℝ) ^ q := by
    calc
      _ ≤ (1 / M + 1 / (2 : ℝ) ^ q) * (2 : ℝ) ^ q := by
        simpa [M] using hgridCoord
      _ ≤ 2 * (2 : ℝ) ^ q :=
        mul_le_mul_of_nonneg_right hsum hqpos.le
  have hinvRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (highBandEtaSpectralInverseGridScale q r)
      (2 * (2 : ℝ) ^ q) hinvCoord
  have hinvIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (highBandEtaSpectralInverseGridScale q r)
      (2 * (2 : ℝ) ^ q) hinvCoord
  have hinvReBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (highBandEtaSpectralInverseGridScale q r).re 2 q hinvRe
  have hinvImBits :
      highBandEtaSpectralSignedIntegerBitLength
          (highBandEtaSpectralInverseGridScale q r).im ≤
        q + Nat.clog 2 2 + 1 := by
    simp [highBandEtaSpectralInverseGridScale,
      highBandEtaSpectralSignedIntegerBitLength]
  have hxAbs : |(((2 : ℤ) ^ q : ℤ) : ℝ)| ≤ ((1 : ℕ) : ℝ) * (2 : ℝ) ^ q := by
    rw [hnumAbs]
    simp
  have hdCast : (((2 : ℤ) ^ (r + 1) : ℤ) : ℝ) = (2 : ℝ) ^ (r + 1) := by
    norm_num
  have hdAbs : |(((2 : ℤ) ^ (r + 1) : ℤ) : ℝ)| ≤
      ((1 : ℕ) : ℝ) * (2 : ℝ) ^ q := by
    rw [hdCast, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ (r + 1))]
    have h : (2 : ℝ) ^ (r + 1) ≤ (2 : ℝ) ^ q := by exact_mod_cast hsize
    calc
      (2 : ℝ) ^ (r + 1) ≤ (2 : ℝ) ^ q := h
      _ = ((1 : ℕ) : ℝ) * (2 : ℝ) ^ q := by simp
  exact ⟨
    highBandEtaSpectralRdivGRawBitLength_bounds
      ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1)) 1 1 q hxAbs hdAbs,
    hquotBits, hinvReBits, hinvImBits
  ⟩

/-- Full raw-width ledger for the normalization step of the finite DFT.
It composes the reciprocal's integer division with every integer temporary
in the rounded multiplication by the unnormalized DFT accumulator. -/
theorem highBandEtaSpectralDFTNormalizationRawBitLengths_le
    (r pArg p0 k : ℕ) (m : ℤ)
    (hsize : 2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2))
    (hEta : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.highBandKernelFixedPointEtaGridSample
          r pArg (p0 + k + 2) j) ≤
        19 * (2 : ℝ) ^ (p0 + k + 2))
    (hPhase : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) ≤
        2 * (2 : ℝ) ^ (p0 + k + 2)) :
    highBandEtaSpectralInverseGridScaleRawBitLengths (p0 + k + 2) r ∧
    highBandEtaSpectralMulRRawBitLengths
      (p0 + k + 2)
      (highBandEtaSpectralInverseGridScale (p0 + k + 2) r)
      (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m)
      2 (77 * 2 ^ (r + 1)) ∧
    highBandEtaSpectralMulRCoordinateBitLengths
      (p0 + k + 2)
      (highBandEtaSpectralInverseGridScale (p0 + k + 2) r)
      (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m)
      2 (77 * 2 ^ (r + 1)) ∧
    (highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralFixedPointDFTCoefficient
          r pArg p0 k m).re ≤
      (p0 + k + 2) + Nat.clog 2 309 + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralFixedPointDFTCoefficient
          r pArg p0 k m).im ≤
      (p0 + k + 2) + Nat.clog 2 309 + 1) := by
  have hinv :=
    highBandEtaSpectralInverseGridScaleRawBitLengths_le
      (p0 + k + 2) r hsize
  have hsum :=
    highBandEtaSpectralFixedPointDFTSum_coordinateMagnitude_le
      r pArg p0 k m hEta hPhase
  let M : ℝ := (2 ^ (r + 1) : ℕ)
  have hMpos : 0 < M := by dsimp [M]; positivity
  have hMge : 1 ≤ M := by
    dsimp [M]
    exact_mod_cast (show 1 ≤ 2 ^ (r + 1) from Nat.one_le_two_pow)
  have hqpos : 0 < (2 : ℝ) ^ (p0 + k + 2) := by positivity
  have hqge : 1 ≤ (2 : ℝ) ^ (p0 + k + 2) :=
    one_le_pow₀ (by norm_num)
  have hfracM : 1 / M ≤ 1 := (div_le_one hMpos).2 hMge
  have hfracQ : 1 / (2 : ℝ) ^ (p0 + k + 2) ≤ 1 :=
    (div_le_one hqpos).2 hqge
  have hinvCoord :
      highBandEtaSpectralCoordinateMagnitude
          (highBandEtaSpectralInverseGridScale (p0 + k + 2) r) ≤
        2 * (2 : ℝ) ^ (p0 + k + 2) := by
    calc
      _ ≤ (1 / M + 1 / (2 : ℝ) ^ (p0 + k + 2)) *
            (2 : ℝ) ^ (p0 + k + 2) := by
          simpa [M] using
            highBandEtaSpectralInverseGridScale_coordinateMagnitude_le
              (p0 + k + 2) r
      _ ≤ 2 * (2 : ℝ) ^ (p0 + k + 2) := by
        have hsum : 1 / M + 1 / (2 : ℝ) ^ (p0 + k + 2) ≤ 2 := by
          linarith
        exact mul_le_mul_of_nonneg_right hsum hqpos.le
  have hsum' :
      highBandEtaSpectralCoordinateMagnitude
          (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m) ≤
        (77 * 2 ^ (r + 1) : ℕ) *
          (2 : ℝ) ^ (p0 + k + 2) := by
    calc
      _ ≤ (2 ^ (r + 1) : ℝ) * 77 *
            (2 : ℝ) ^ (p0 + k + 2) := by
          simpa using hsum
      _ = (77 * 2 ^ (r + 1) : ℕ) *
            (2 : ℝ) ^ (p0 + k + 2) := by
        push_cast
        ring
  have hraw :=
    highBandEtaSpectralMulRRawBitLengths_le
      (p0 + k + 2)
      (highBandEtaSpectralInverseGridScale (p0 + k + 2) r)
      (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m)
      2 (77 * 2 ^ (r + 1)) (by exact_mod_cast hinvCoord) hsum'
  have hstored :=
    highBandEtaSpectralMulRCoordinateBitLengths_le
      (p0 + k + 2)
      (highBandEtaSpectralInverseGridScale (p0 + k + 2) r)
      (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m)
      2 (77 * 2 ^ (r + 1)) (by exact_mod_cast hinvCoord) hsum'
  exact ⟨hinv, hraw, hstored,
    highBandEtaSpectralFixedPointDFTCoefficientBitLengths_le
      r pArg p0 k m hsize hEta hPhase⟩

/-- The Machin fixed-point pi integer has a linear-precision
magnitude bound. The additive Taylor truncation/rounding term is absorbed
using p+1≤2^p for positive p. -/
theorem highBandEtaSpectralPiFx_abs_le
    (p : ℕ) (hp : 1 ≤ p) :
    |(piFx p : ℝ)| ≤ 24 * (2 : ℝ) ^ p := by
  have hpow : 0 < (2 : ℝ) ^ p := by positivity
  have hpiError := piFx_error p
  have hpiAbs : |Real.pi| ≤ 4 := by
    rw [abs_of_pos Real.pi_pos]
    exact Real.pi_lt_four.le
  have hpiApprox :
      |(piFx p : ℝ) / (2 : ℝ) ^ p| ≤
        20 * ((p : ℝ) + 1) / (2 : ℝ) ^ p + 4 := by
    calc
      _ = |((piFx p : ℝ) / (2 : ℝ) ^ p - Real.pi) + Real.pi| := by
        congr 1
        ring
      _ ≤ |(piFx p : ℝ) / (2 : ℝ) ^ p - Real.pi| +
            |Real.pi| := abs_add_le _ _
      _ ≤ 20 * ((p : ℝ) + 1) / (2 : ℝ) ^ p + 4 :=
        add_le_add hpiError hpiAbs
  have hpNat : p + 1 ≤ 2 ^ p := by
    have hlt : p < 2 ^ p :=
      Nat.lt_pow_self (a := 2) (n := p) (by decide)
    omega
  have hpReal : (p : ℝ) + 1 ≤ (2 : ℝ) ^ p := by
    exact_mod_cast hpNat
  have hsmall :
      20 * ((p : ℝ) + 1) / (2 : ℝ) ^ p ≤ 20 := by
    apply (div_le_iff₀ hpow).2
    nlinarith [hpReal]
  have hpiAbsScaled :
      |(piFx p : ℝ)| / (2 : ℝ) ^ p ≤
        20 * ((p : ℝ) + 1) / (2 : ℝ) ^ p + 4 := by
    simpa [abs_div, abs_of_pos hpow] using hpiApprox
  have hscaled := (div_le_iff₀ hpow).1 hpiAbsScaled
  nlinarith

/-- Raw integer-width accounting for a spectral DFT character numerator.
The numerator contains two successive products, first piFx·m and then
multiplication by the dyadic grid numerator, followed by the rational
rounding division. All operands and division temporaries are explicit. -/
theorem highBandEtaSpectralPhaseNumeratorRawBitLengths_le
    (p0 pArg r j Q : ℕ) (m : ℤ) (C : ℕ)
    (hp0 : 1 ≤ p0) (hp0Q : p0 ≤ Q) (hArgQ : pArg ≤ Q)
    (hrArg : r ≤ pArg) (hj : j < 2 ^ (r + 1))
    (hm : |(m : ℝ)| ≤ (C : ℝ) * (2 : ℝ) ^ Q) :
    highBandEtaSpectralSignedIntegerBitLength (piFx p0) ≤
        Q + Nat.clog 2 24 + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength m ≤
        Q + Nat.clog 2 C + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (GFx.bumpMassGridNumerator r pArg j) ≤ pArg + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (-(piFx p0) * m) ≤
        2 * Q + Nat.clog 2 (24 * C) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (-(piFx p0) * m *
          GFx.bumpMassGridNumerator r pArg j) ≤
        3 * Q + Nat.clog 2 (24 * C) + 1 ∧
    highBandEtaSpectralRdivGRawBitLength_bounds
      (-(piFx p0) * m * GFx.bumpMassGridNumerator r pArg j)
      ((2 : ℤ) ^ pArg) (24 * C) 1 (3 * Q)
      (by
        have hpi := highBandEtaSpectralPiFx_abs_le p0 hp0
        have hpow : (2 : ℝ) ^ p0 ≤ (2 : ℝ) ^ Q := by
          exact_mod_cast
            (Nat.pow_le_pow_right (by norm_num : 0 < 2) hp0Q)
        have hpiQ :
            |(piFx p0 : ℝ)| ≤ 24 * (2 : ℝ) ^ Q := by
          calc
            _ ≤ 24 * (2 : ℝ) ^ p0 := hpi
            _ ≤ 24 * (2 : ℝ) ^ Q :=
              mul_le_mul_of_nonneg_left hpow (by norm_num)
        have hpoint := bumpMassGridPoint_mem_unit_interval r pArg j hrArg hj
        have hpointAbs : |bumpMassGridPoint r pArg j| ≤ 1 :=
          abs_le.mpr hpoint
        have hpointEq := bumpMassGridPoint_eq_numerator_div r pArg j
        rw [hpointEq] at hpointAbs
        have hdenPos : 0 < (2 : ℝ) ^ pArg := by positivity
        have hnumArg :
            |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
              (2 : ℝ) ^ pArg := by
          have hdiv :
              |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| /
                (2 : ℝ) ^ pArg ≤ 1 := by
            simpa [abs_div, abs_of_pos hdenPos] using hpointAbs
          exact (div_le_iff₀ hdenPos).1 hdiv
        have hArgPow : (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ Q := by
          exact_mod_cast
            (Nat.pow_le_pow_right (by norm_num : 0 < 2) hArgQ)
        have hnumArgQ :
            |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
              (1 : ℝ) * (2 : ℝ) ^ Q := by
          calc
            _ ≤ (2 : ℝ) ^ pArg := hnumArg
            _ ≤ (2 : ℝ) ^ Q := hArgPow
            _ = (1 : ℝ) * (2 : ℝ) ^ Q := by ring
        have hfirst :
            |((-(piFx p0) * m : ℤ) : ℝ)| ≤
              (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
          calc
            _ = |(piFx p0 : ℝ)| * |(m : ℝ)| := by
              push_cast
              rw [abs_mul, abs_neg]
            _ ≤ (24 * (2 : ℝ) ^ Q) *
                  ((C : ℝ) * (2 : ℝ) ^ Q) :=
              mul_le_mul hpiQ hm (abs_nonneg _) (by positivity)
            _ = (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
              rw [show 2 * Q = Q + Q by omega, ← pow_add]
              push_cast
              ring
        have hsecond :
            |((-(piFx p0) * m *
                GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
              (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) := by
          calc
            _ = |((-(piFx p0) * m : ℤ) : ℝ)| *
                  |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| := by
              push_cast
              rw [abs_mul]
            _ ≤ ((24 * C : ℕ) * (2 : ℝ) ^ (2 * Q)) *
                  ((1 : ℝ) * (2 : ℝ) ^ Q) :=
              mul_le_mul hfirst hnumArgQ (abs_nonneg _) (by positivity)
            _ = (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) := by
              rw [show 3 * Q = (2 * Q) + Q by omega, ← pow_add]
              push_cast
              ring
        have hden :
            |(((2 : ℤ) ^ pArg : ℤ) : ℝ)| ≤
              (1 : ℝ) * (2 : ℝ) ^ (3 * Q) := by
          have hcast :
              (((2 : ℤ) ^ pArg : ℤ) : ℝ) = (2 : ℝ) ^ pArg := by
            push_cast
            rfl
          rw [hcast, abs_of_nonneg (by positivity)]
          have hExp : pArg ≤ 3 * Q := by omega
          have hpow :
              (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ (3 * Q) := by
            exact_mod_cast
              (Nat.pow_le_pow_right (by norm_num : 0 < 2) hExp)
          calc
            (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ (3 * Q) := hpow
            _ = (1 : ℝ) * (2 : ℝ) ^ (3 * Q) := by ring
        exact ⟨hsecond, hden⟩)
    (by
      have hpi := highBandEtaSpectralPiFx_abs_le p0 hp0
      have hpow : (2 : ℝ) ^ p0 ≤ (2 : ℝ) ^ Q := by
        exact_mod_cast
          (Nat.pow_le_pow_right (by norm_num : 0 < 2) hp0Q)
      have hpiQ :
          |(piFx p0 : ℝ)| ≤ 24 * (2 : ℝ) ^ Q := by
        calc
          _ ≤ 24 * (2 : ℝ) ^ p0 := hpi
          _ ≤ 24 * (2 : ℝ) ^ Q :=
            mul_le_mul_of_nonneg_left hpow (by norm_num)
      exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
        (piFx p0) 24 Q hpiQ)
      (by
        exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
          m C Q hm)
      (by
        have hpoint := bumpMassGridPoint_mem_unit_interval r pArg j hrArg hj
        have hpointAbs : |bumpMassGridPoint r pArg j| ≤ 1 :=
          abs_le.mpr hpoint
        have hpointEq := bumpMassGridPoint_eq_numerator_div r pArg j
        rw [hpointEq] at hpointAbs
        have hdenPos : 0 < (2 : ℝ) ^ pArg := by positivity
        have hdiv :
            |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| /
              (2 : ℝ) ^ pArg ≤ 1 := by
          simpa [abs_div, abs_of_pos hdenPos] using hpointAbs
        have hnumAbs :
            |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
              (2 : ℝ) ^ pArg :=
          (div_le_iff₀ hdenPos).1 hdiv
        exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
          (GFx.bumpMassGridNumerator r pArg j) pArg hnumAbs)
      (by
        have hpi := highBandEtaSpectralPiFx_abs_le p0 hp0
        have hpow : (2 : ℝ) ^ p0 ≤ (2 : ℝ) ^ Q := by
          exact_mod_cast
            (Nat.pow_le_pow_right (by norm_num : 0 < 2) hp0Q)
        have hpiQ :
            |(piFx p0 : ℝ)| ≤ 24 * (2 : ℝ) ^ Q := by
          calc
            _ ≤ 24 * (2 : ℝ) ^ p0 := hpi
            _ ≤ 24 * (2 : ℝ) ^ Q :=
              mul_le_mul_of_nonneg_left hpow (by norm_num)
        have hfirst :
            |((-(piFx p0) * m : ℤ) : ℝ)| ≤
              (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
          calc
            _ = |(piFx p0 : ℝ)| * |(m : ℝ)| := by
              push_cast
              rw [abs_mul, abs_neg]
            _ ≤ (24 * (2 : ℝ) ^ Q) *
                  ((C : ℝ) * (2 : ℝ) ^ Q) :=
              mul_le_mul hpiQ hm (abs_nonneg _) (by positivity)
            _ = (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
              rw [show 2 * Q = Q + Q by omega, ← pow_add]
              push_cast
              ring
        exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
          (-(piFx p0) * m) (24 * C) (2 * Q) hfirst)
      (by
        have hpi := highBandEtaSpectralPiFx_abs_le p0 hp0
        have hpow : (2 : ℝ) ^ p0 ≤ (2 : ℝ) ^ Q := by
          exact_mod_cast
            (Nat.pow_le_pow_right (by norm_num : 0 < 2) hp0Q)
        have hpiQ :
            |(piFx p0 : ℝ)| ≤ 24 * (2 : ℝ) ^ Q := by
          calc
            _ ≤ 24 * (2 : ℝ) ^ p0 := hpi
            _ ≤ 24 * (2 : ℝ) ^ Q :=
              mul_le_mul_of_nonneg_left hpow (by norm_num)
        have hpoint := bumpMassGridPoint_mem_unit_interval r pArg j hrArg hj
        have hpointAbs : |bumpMassGridPoint r pArg j| ≤ 1 :=
          abs_le.mpr hpoint
        have hpointEq := bumpMassGridPoint_eq_numerator_div r pArg j
        rw [hpointEq] at hpointAbs
        have hdenPos : 0 < (2 : ℝ) ^ pArg := by positivity
        have hdiv :
            |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| /
              (2 : ℝ) ^ pArg ≤ 1 := by
          simpa [abs_div, abs_of_pos hdenPos] using hpointAbs
        have hnumAbs :
            |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
              (2 : ℝ) ^ pArg :=
          (div_le_iff₀ hdenPos).1 hdiv
        have hnumQ :
            |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
              (1 : ℝ) * (2 : ℝ) ^ Q := by
          have hArgPow : (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ Q := by
            exact_mod_cast
              (Nat.pow_le_pow_right (by norm_num : 0 < 2) hArgQ)
          calc
            _ ≤ (2 : ℝ) ^ pArg := hnumAbs
            _ ≤ (2 : ℝ) ^ Q := hArgPow
            _ = (1 : ℝ) * (2 : ℝ) ^ Q := by ring
        have hfirst :
            |((-(piFx p0) * m : ℤ) : ℝ)| ≤
              (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
          calc
            _ = |(piFx p0 : ℝ)| * |(m : ℝ)| := by
              push_cast
              rw [abs_mul, abs_neg]
            _ ≤ (24 * (2 : ℝ) ^ Q) *
                  ((C : ℝ) * (2 : ℝ) ^ Q) :=
              mul_le_mul hpiQ hm (abs_nonneg _) (by positivity)
            _ = (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
              rw [show 2 * Q = Q + Q by omega, ← pow_add]
              push_cast
              ring
        have hsecond :
            |((-(piFx p0) * m *
                GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
              (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) := by
          calc
            _ = |((-(piFx p0) * m : ℤ) : ℝ)| *
                  |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| := by
              push_cast
              rw [abs_mul]
            _ ≤ ((24 * C : ℕ) * (2 : ℝ) ^ (2 * Q)) *
                  ((1 : ℝ) * (2 : ℝ) ^ Q) :=
              mul_le_mul hfirst hnumQ (abs_nonneg _) (by positivity)
            _ = (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) := by
              rw [show 3 * Q = (2 * Q) + Q by omega, ← pow_add]
              push_cast
              ring
        exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
          (-(piFx p0) * m *
            GFx.bumpMassGridNumerator r pArg j)
          (24 * C) (3 * Q) hsecond)
      (by
        exact highBandEtaSpectralRdivGRawBitLength_bounds
          (-(piFx p0) * m * GFx.bumpMassGridNumerator r pArg j)
          ((2 : ℤ) ^ pArg) (24 * C) 1 (3 * Q)
          (by
            have hpi := highBandEtaSpectralPiFx_abs_le p0 hp0
            have hpow : (2 : ℝ) ^ p0 ≤ (2 : ℝ) ^ Q := by
              exact_mod_cast
                (Nat.pow_le_pow_right (by norm_num : 0 < 2) hp0Q)
            have hpiQ :
                |(piFx p0 : ℝ)| ≤ 24 * (2 : ℝ) ^ Q := by
              calc
                _ ≤ 24 * (2 : ℝ) ^ p0 := hpi
                _ ≤ 24 * (2 : ℝ) ^ Q :=
                  mul_le_mul_of_nonneg_left hpow (by norm_num)
            have hpoint := bumpMassGridPoint_mem_unit_interval r pArg j hrArg hj
            have hpointAbs : |bumpMassGridPoint r pArg j| ≤ 1 :=
              abs_le.mpr hpoint
            have hpointEq := bumpMassGridPoint_eq_numerator_div r pArg j
            rw [hpointEq] at hpointAbs
            have hdenPos : 0 < (2 : ℝ) ^ pArg := by positivity
            have hdiv :
                |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| /
                  (2 : ℝ) ^ pArg ≤ 1 := by
              simpa [abs_div, abs_of_pos hdenPos] using hpointAbs
            have hnumAbs :
                |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
                  (2 : ℝ) ^ pArg :=
              (div_le_iff₀ hdenPos).1 hdiv
            have hArgPow : (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ Q := by
              exact_mod_cast
                (Nat.pow_le_pow_right (by norm_num : 0 < 2) hArgQ)
            have hnumQ :
                |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
                  (1 : ℝ) * (2 : ℝ) ^ Q := by
              calc
                _ ≤ (2 : ℝ) ^ pArg := hnumAbs
                _ ≤ (2 : ℝ) ^ Q := hArgPow
                _ = (1 : ℝ) * (2 : ℝ) ^ Q := by ring
            have hfirst :
                |((-(piFx p0) * m : ℤ) : ℝ)| ≤
                  (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
              calc
                _ = |(piFx p0 : ℝ)| * |(m : ℝ)| := by
                  push_cast
                  rw [abs_mul, abs_neg]
                _ ≤ (24 * (2 : ℝ) ^ Q) *
                      ((C : ℝ) * (2 : ℝ) ^ Q) :=
                  mul_le_mul hpiQ hm (abs_nonneg _) (by positivity)
                _ = (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
                  rw [show 2 * Q = Q + Q by omega, ← pow_add]
                  push_cast
                  ring
            have hsecond :
                |((-(piFx p0) * m *
                    GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
                  (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) := by
              calc
                _ = |((-(piFx p0) * m : ℤ) : ℝ)| *
                      |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| := by
                  push_cast
                  rw [abs_mul]
                _ ≤ ((24 * C : ℕ) * (2 : ℝ) ^ (2 * Q)) *
                      ((1 : ℝ) * (2 : ℝ) ^ Q) :=
                  mul_le_mul hfirst hnumQ (abs_nonneg _) (by positivity)
                _ = (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) := by
                  rw [show 3 * Q = (2 * Q) + Q by omega, ← pow_add]
                  push_cast
                  ring
            exact hsecond)
          (by
            have hArgExp : pArg ≤ 3 * Q := by omega
            have hpow : (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ (3 * Q) := by
              exact_mod_cast
                (Nat.pow_le_pow_right (by norm_num : 0 < 2) hArgExp)
            have hcast :
                (((2 : ℤ) ^ pArg : ℤ) : ℝ) = (2 : ℝ) ^ pArg := by
              push_cast
              rfl
            rw [hcast, abs_of_nonneg (by positivity)]
            calc
              (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ (3 * Q) := hpow
              _ = (1 : ℝ) * (2 : ℝ) ^ (3 * Q) := by ring))
      (by
        have hpi := highBandEtaSpectralPiFx_abs_le p0 hp0
        have hpow : (2 : ℝ) ^ p0 ≤ (2 : ℝ) ^ Q := by
          exact_mod_cast
            (Nat.pow_le_pow_right (by norm_num : 0 < 2) hp0Q)
        have hpiQ :
            |(piFx p0 : ℝ)| ≤ 24 * (2 : ℝ) ^ Q := by
          calc
            _ ≤ 24 * (2 : ℝ) ^ p0 := hpi
            _ ≤ 24 * (2 : ℝ) ^ Q :=
              mul_le_mul_of_nonneg_left hpow (by norm_num)
        have hpoint := bumpMassGridPoint_mem_unit_interval r pArg j hrArg hj
        have hpointAbs : |bumpMassGridPoint r pArg j| ≤ 1 :=
          abs_le.mpr hpoint
        have hpointEq := bumpMassGridPoint_eq_numerator_div r pArg j
        rw [hpointEq] at hpointAbs
        have hdenPos : 0 < (2 : ℝ) ^ pArg := by positivity
        have hdiv :
            |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| /
              (2 : ℝ) ^ pArg ≤ 1 := by
          simpa [abs_div, abs_of_pos hdenPos] using hpointAbs
        have hnumAbs :
            |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
              (2 : ℝ) ^ pArg :=
          (div_le_iff₀ hdenPos).1 hdiv
        have hnumQ :
            |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
              (1 : ℝ) * (2 : ℝ) ^ Q := by
          have hArgPow : (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ Q := by
            exact_mod_cast
              (Nat.pow_le_pow_right (by norm_num : 0 < 2) hArgQ)
          calc
            _ ≤ (2 : ℝ) ^ pArg := hnumAbs
            _ ≤ (2 : ℝ) ^ Q := hArgPow
            _ = (1 : ℝ) * (2 : ℝ) ^ Q := by ring
        have hfirst :
            |((-(piFx p0) * m : ℤ) : ℝ)| ≤
              (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
          calc
            _ = |(piFx p0 : ℝ)| * |(m : ℝ)| := by
              push_cast
              rw [abs_mul, abs_neg]
            _ ≤ (24 * (2 : ℝ) ^ Q) *
                  ((C : ℝ) * (2 : ℝ) ^ Q) :=
              mul_le_mul hpiQ hm (abs_nonneg _) (by positivity)
            _ = (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
              rw [show 2 * Q = Q + Q by omega, ← pow_add]
              push_cast
              ring
        have hsecond :
            |((-(piFx p0) * m *
                GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
              (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) := by
          calc
            _ = |((-(piFx p0) * m : ℤ) : ℝ)| *
                  |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| := by
              push_cast
              rw [abs_mul]
            _ ≤ ((24 * C : ℕ) * (2 : ℝ) ^ (2 * Q)) *
                  ((1 : ℝ) * (2 : ℝ) ^ Q) :=
              mul_le_mul hfirst hnumQ (abs_nonneg _) (by positivity)
            _ = (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) := by
              rw [show 3 * Q = (2 * Q) + Q by omega, ← pow_add]
              push_cast
              ring
        exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow_add_one
          (highBandEtaSpectralPhaseNumerator p0 r pArg j m)
          (24 * C) (3 * Q)
          (by
            have hround :=
              highBandEtaSpectralRdivGAbs_le
                (-(piFx p0) * m * GFx.bumpMassGridNumerator r pArg j)
                ((2 : ℤ) ^ pArg) (by positivity)
            have hdenReal : 1 ≤ (((2 : ℤ) ^ pArg : ℤ) : ℝ) := by
              have hnat : 1 ≤ 2 ^ pArg := by positivity
              exact_mod_cast hnat
            calc
              |((highBandEtaSpectralPhaseNumerator p0 r pArg j m : ℤ) : ℝ)|
                  ≤ |((-(piFx p0) * m *
                        GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| /
                        (((2 : ℤ) ^ pArg : ℤ) : ℝ) + 1 := by
                    simpa [highBandEtaSpectralPhaseNumerator] using hround
              _ ≤ (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) + 1 := by
                    exact add_le_add
                      (div_le_self hsecond hdenReal) le_rfl))
      ⟩ := by
  have hpi := highBandEtaSpectralPiFx_abs_le p0 hp0
  have hp0pow : (2 : ℝ) ^ p0 ≤ (2 : ℝ) ^ Q := by
    exact_mod_cast
      (Nat.pow_le_pow_right (by norm_num : 0 < 2) hp0Q)
  have hpiQ : |(piFx p0 : ℝ)| ≤ 24 * (2 : ℝ) ^ Q := by
    calc
      _ ≤ 24 * (2 : ℝ) ^ p0 := hpi
      _ ≤ 24 * (2 : ℝ) ^ Q :=
        mul_le_mul_of_nonneg_left hp0pow (by norm_num)
  have hpoint := bumpMassGridPoint_mem_unit_interval r pArg j hrArg hj
  have hpointAbs : |bumpMassGridPoint r pArg j| ≤ 1 :=
    abs_le.mpr hpoint
  have hpointEq := bumpMassGridPoint_eq_numerator_div r pArg j
  rw [hpointEq] at hpointAbs
  have hargPos : 0 < (2 : ℝ) ^ pArg := by positivity
  have hUdiv :
      |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| /
        (2 : ℝ) ^ pArg ≤ 1 := by
    simpa [abs_div, abs_of_pos hargPos] using hpointAbs
  have hU :
      |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
        (2 : ℝ) ^ pArg :=
    (div_le_iff₀ hargPos).1 hUdiv
  have hUQ : |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
      (1 : ℝ) * (2 : ℝ) ^ Q := by
    have hargPow : (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ Q := by
      exact_mod_cast
        (Nat.pow_le_pow_right (by norm_num : 0 < 2) hArgQ)
    calc
      _ ≤ (2 : ℝ) ^ pArg := hU
      _ ≤ (2 : ℝ) ^ Q := hargPow
      _ = (1 : ℝ) * (2 : ℝ) ^ Q := by ring
  have hpiBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (piFx p0) 24 Q hpiQ
  have hmBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      m C Q hm
  have hUBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (GFx.bumpMassGridNumerator r pArg j) pArg hU
  have hfirst :
      |((-(piFx p0) * m : ℤ) : ℝ)| ≤
        (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
    calc
      _ = |(piFx p0 : ℝ)| * |(m : ℝ)| := by
        push_cast
        rw [abs_mul, abs_neg]
      _ ≤ (24 * (2 : ℝ) ^ Q) *
            ((C : ℝ) * (2 : ℝ) ^ Q) :=
        mul_le_mul hpiQ hm (abs_nonneg _) (by positivity)
      _ = (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
        rw [show 2 * Q = Q + Q by omega, ← pow_add]
        push_cast
        ring
  have hsecond :
      |((-(piFx p0) * m *
          GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
        (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) := by
    calc
      _ = |((-(piFx p0) * m : ℤ) : ℝ)| *
            |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| := by
        push_cast
        rw [abs_mul]
      _ ≤ ((24 * C : ℕ) * (2 : ℝ) ^ (2 * Q)) *
            ((1 : ℝ) * (2 : ℝ) ^ Q) :=
        mul_le_mul hfirst hUQ (abs_nonneg _) (by positivity)
      _ = (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) := by
        rw [show 3 * Q = (2 * Q) + Q by omega, ← pow_add]
        push_cast
        ring
  have hfirstBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (-(piFx p0) * m) (24 * C) (2 * Q) hfirst
  have hsecondBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (-(piFx p0) * m *
        GFx.bumpMassGridNumerator r pArg j)
      (24 * C) (3 * Q) hsecond
  have hdenPos : (0 : ℤ) < (2 : ℤ) ^ pArg := by positivity
  have hraw :=
    highBandEtaSpectralRdivGRawBitLength_bounds
      (-(piFx p0) * m * GFx.bumpMassGridNumerator r pArg j)
      ((2 : ℤ) ^ pArg) (24 * C) 1 (3 * Q) hsecond
      (by
        have hargExp : pArg ≤ 3 * Q := by omega
        have hargPow : (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ (3 * Q) := by
          exact_mod_cast
            (Nat.pow_le_pow_right (by norm_num : 0 < 2) hargExp)
        have hargCast :
            (((2 : ℤ) ^ pArg : ℤ) : ℝ) = (2 : ℝ) ^ pArg := by
          push_cast
          rfl
        rw [hargCast, abs_of_nonneg (by positivity)]
        calc
          (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ (3 * Q) := hargPow
          _ = (1 : ℝ) * (2 : ℝ) ^ (3 * Q) := by ring)
  have hround :=
    highBandEtaSpectralRdivGAbs_le
      (-(piFx p0) * m * GFx.bumpMassGridNumerator r pArg j)
      ((2 : ℤ) ^ pArg) hdenPos
  have hdenReal : 1 ≤ (((2 : ℤ) ^ pArg : ℤ) : ℝ) := by
    have hnat : 1 ≤ 2 ^ pArg := by positivity
    exact_mod_cast hnat
  have hphaseBound :
      |((highBandEtaSpectralPhaseNumerator p0 r pArg j m : ℤ) : ℝ)| ≤
        (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) + 1 := by
    calc
      _ ≤ |((-(piFx p0) * m *
            GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| /
              (((2 : ℤ) ^ pArg : ℤ) : ℝ) + 1 := by
        simpa [highBandEtaSpectralPhaseNumerator] using hround
      _ ≤ _ := add_le_add (div_le_self hsecond hdenReal) le_rfl
  have hphaseBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow_add_one
      (highBandEtaSpectralPhaseNumerator p0 r pArg j m)
      (24 * C) (3 * Q) hphaseBound
  have hrawBitsDen :
      highBandEtaSpectralRdivGRawBitLength_bounds
        (-(piFx p0) * m * GFx.bumpMassGridNumerator r pArg j)
        ((2 : ℤ) ^ pArg) (24 * C) 1 (3 * Q) hsecond
        (by
          have hargExp : pArg ≤ 3 * Q := by omega
          have hargPow : (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ (3 * Q) := by
            exact_mod_cast
              (Nat.pow_le_pow_right (by norm_num : 0 < 2) hargExp)
          have hargCast :
              (((2 : ℤ) ^ pArg : ℤ) : ℝ) = (2 : ℝ) ^ pArg := by
            push_cast
            rfl
          rw [hargCast, abs_of_nonneg (by positivity)]
          calc
            (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ (3 * Q) := hargPow
            _ = (1 : ℝ) * (2 : ℝ) ^ (3 * Q) := by ring)
  exact ⟨hpiBits, hmBits, hUBits, hfirstBits, hsecondBits,
    hrawBitsDen, hphaseBits⟩

/-- A finite DFT summand is now charged at integer-bit level, both for
all raw GFx.mulR temporaries and for the two stored rounded coordinates. -/
theorem highBandEtaSpectralDFTSummand_rawBitLengths_le
    (q : ℕ) (sample phase : GFx)
    (hsample :
      highBandEtaSpectralCoordinateMagnitude sample ≤
        19 * (2 : ℝ) ^ q)
    (hphase :
      highBandEtaSpectralCoordinateMagnitude phase ≤
        2 * (2 : ℝ) ^ q) :
    highBandEtaSpectralMulRRawBitLengths
      q sample phase 19 2 ∧
    highBandEtaSpectralMulRCoordinateBitLengths
      q sample phase 19 2 := by
  exact ⟨
    highBandEtaSpectralMulRRawBitLengths_le
      q sample phase 19 2 hsample hphase,
    highBandEtaSpectralMulRCoordinateBitLengths_le
      q sample phase 19 2 hsample hphase
  ⟩

/-- The unnormalized DFT accumulator has explicit bit widths for both
integer coordinates. Its logarithmic overhead is exactly the sample-count
factor 77·2^(r+1), not an unproved generic word-width parameter. -/
theorem highBandEtaSpectralFixedPointDFTSumBitLengths_le
    (r pArg p0 k : ℕ) (m : ℤ)
    (hEta : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.highBandKernelFixedPointEtaGridSample
          r pArg (p0 + k + 2) j) ≤
        19 * (2 : ℝ) ^ (p0 + k + 2))
    (hPhase : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) ≤
        2 * (2 : ℝ) ^ (p0 + k + 2)) :
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m).re ≤
      (p0 + k + 2) + Nat.clog 2 (77 * 2 ^ (r + 1)) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m).im ≤
      (p0 + k + 2) + Nat.clog 2 (77 * 2 ^ (r + 1)) + 1 := by
  let q : ℕ := p0 + k + 2
  have hsum :=
    highBandEtaSpectralFixedPointDFTSum_coordinateMagnitude_le
      r pArg p0 k m hEta hPhase
  have hRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m)
      ((2 ^ (r + 1) : ℝ) * 77 * (2 : ℝ) ^ q) (by simpa [q] using hsum)
  have hIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m)
      ((2 ^ (r + 1) : ℝ) * 77 * (2 : ℝ) ^ q) (by simpa [q] using hsum)
  have hRe' :
      |((highBandEtaSpectralFixedPointDFTSum r pArg p0 k m).re : ℝ)| ≤
        (77 * 2 ^ (r + 1) : ℕ) * (2 : ℝ) ^ q := by
    calc
      _ ≤ (2 ^ (r + 1) : ℝ) * 77 * (2 : ℝ) ^ q := hRe
      _ = (77 * 2 ^ (r + 1) : ℕ) * (2 : ℝ) ^ q := by
        push_cast
        ring
  have hIm' :
      |((highBandEtaSpectralFixedPointDFTSum r pArg p0 k m).im : ℝ)| ≤
        (77 * 2 ^ (r + 1) : ℕ) * (2 : ℝ) ^ q := by
    calc
      _ ≤ (2 ^ (r + 1) : ℝ) * 77 * (2 : ℝ) ^ q := hIm
      _ = (77 * 2 ^ (r + 1) : ℕ) * (2 : ℝ) ^ q := by
        push_cast
        ring
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m).re
      (77 * 2 ^ (r + 1)) q hRe',
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m).im
      (77 * 2 ^ (r + 1)) q hIm'
  ⟩

/-- Scheduled finite-DFT phases have output-width certificates in
integer bits, in addition to their real-coordinate envelopes. -/
theorem highBandEtaSpectralFixedPointPhaseBitLengths_le_of_schedule
    (N j : ℕ) (m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hmode :
      |(m : ℝ)| ≤ (highBandEtaSpectralPrimitiveCutoff N : ℝ))
    (hj : j < 2 ^ (highBandEtaSpectralGridExponent N + 1)) :
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralFixedPointPhase
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N) j m).re ≤
      highBandEtaSpectralOutputBits N + Nat.clog 2 2 + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralFixedPointPhase
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N) j m).im ≤
      highBandEtaSpectralOutputBits N + Nat.clog 2 2 + 1 := by
  have hphase :=
    highBandEtaSpectralFixedPointPhase_coordinateMagnitude_le_of_schedule
      N j m hN hTarget hmode hj
  have hRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (highBandEtaSpectralFixedPointPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N) j m)
      (2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N) hphase
  have hIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (highBandEtaSpectralFixedPointPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N) j m)
      (2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N) hphase
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (highBandEtaSpectralFixedPointPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N) j m).re
      2 (highBandEtaSpectralOutputBits N) hRe,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (highBandEtaSpectralFixedPointPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N) j m).im
      2 (highBandEtaSpectralOutputBits N) hIm
  ⟩

/-- Rational endpoint phases have the same scheduled integer-width
certificate as the DFT character phases. -/
theorem highBandEtaSpectralRationalPhaseBitLengths_le_of_schedule
    (N : ℕ) (num den : ℤ) (m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hmode :
      |(m : ℝ)| ≤ (highBandEtaSpectralPrimitiveCutoff N : ℝ)) :
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralRationalPhase
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) num den m).re ≤
      highBandEtaSpectralOutputBits N + Nat.clog 2 2 + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralRationalPhase
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) num den m).im ≤
      highBandEtaSpectralOutputBits N + Nat.clog 2 2 + 1 := by
  have hphase :=
    highBandEtaSpectralRationalPhase_coordinateMagnitude_le_of_schedule
      N num den m hN hTarget hden hx hmode
  have hRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) num den m)
      (2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N) hphase
  have hIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) num den m)
      (2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N) hphase
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) num den m).re
      2 (highBandEtaSpectralOutputBits N) hRe,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) num den m).im
      2 (highBandEtaSpectralOutputBits N) hIm
  ⟩



end ThreeTen
end DirichletDivisor
