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

abbrev highBandEtaSpectralPhaseNumeratorRawBitLengths
    (p0 pArg r j Q : ℕ) (m : ℤ) (C : ℕ) : Prop :=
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
    highBandEtaSpectralSignedIntegerBitLength ((2 : ℤ) ^ pArg) ≤
        pArg + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * (-(piFx p0) * m *
          GFx.bumpMassGridNumerator r pArg j) + (2 : ℤ) ^ pArg) ≤
        3 * Q + Nat.clog 2 (2 * (24 * C) + 1) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * ((2 : ℤ) ^ pArg)) ≤
        3 * Q + Nat.clog 2 2 + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralPhaseNumerator p0 r pArg j m) ≤
        3 * Q + Nat.clog 2 (24 * C + 1) + 1

/-- Convert a natural magnitude bound directly into a signed-integer
width certificate. This helper is useful for the nonnegative operands in
the Machin-series implementation. -/
theorem highBandEtaSpectralNatIntegerBitLength_le
    (n w : ℕ) (h : n ≤ 2 ^ w) :
    highBandEtaSpectralSignedIntegerBitLength (n : ℤ) ≤ w + 1 := by
  have hreal : |(((n : ℤ) : ℝ))| ≤ (2 : ℝ) ^ w := by
    rw [Int.cast_natCast, abs_of_nonneg (by positivity)]
    exact_mod_cast h
  exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
    (n : ℤ) w hreal

abbrev highBandEtaSpectralAtanInvTermRawBitLengths (P m k : ℕ) : Prop :=
    highBandEtaSpectralSignedIntegerBitLength (m : ℤ) ≤ 9 ∧
    highBandEtaSpectralSignedIntegerBitLength
        ((2 * k + 1 : ℕ) : ℤ) ≤ 2 * P + 2 ∧
    highBandEtaSpectralSignedIntegerBitLength
        ((m ^ (2 * k + 1) : ℕ) : ℤ) ≤ 8 * (2 * P + 1) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (((2 * k + 1) * m ^ (2 * k + 1) : ℕ) : ℤ) ≤
          18 * P + 10 ∧
    highBandEtaSpectralSignedIntegerBitLength ((2 : ℤ) ^ P) ≤ P + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        ((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℤ) ≤ P + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (((-1 : ℤ) ^ k *
          ((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℤ)) : ℤ) ≤
      P + 1

/-- Raw operand widths for one floored arctangent-series term in the
Machin pi implementation. The base is at most 239, and k<P; hence the
odd denominator factor and the fixed-base power are only O(P) bits. -/
theorem highBandEtaSpectralAtanInvTermRawBitLengths_le
    (P m k : ℕ) (hm239 : m ≤ 239) (hk : k < P) :
    highBandEtaSpectralAtanInvTermRawBitLengths P m k := by
  let e : ℕ := 2 * k + 1
  have he : e ≤ 2 * P + 1 := by
    dsimp [e]
    omega
  have hepow : e ≤ 2 ^ e := by
    have hlt : e < 2 ^ e :=
      Nat.lt_pow_self (a := 2) (n := e) (by decide)
    omega
  have hepowP : e ≤ 2 ^ (2 * P + 1) := by
    calc
      e ≤ 2 ^ e := hepow
      _ ≤ 2 ^ (2 * P + 1) :=
        Nat.pow_le_pow_right (by norm_num : 0 < 2) he
  have hm256 : m ≤ 256 := by omega
  have hmPow : m ^ e ≤ 2 ^ (8 * e) := by
    calc
      m ^ e ≤ 256 ^ e := Nat.pow_le_pow_left hm256 e
      _ = 2 ^ (8 * e) := by
        rw [show (256 : ℕ) = 2 ^ 8 by norm_num, pow_mul]
  have hmPowP : m ^ e ≤ 2 ^ (8 * (2 * P + 1)) := by
    calc
      m ^ e ≤ 2 ^ (8 * e) := hmPow
      _ ≤ 2 ^ (8 * (2 * P + 1)) :=
        Nat.pow_le_pow_right (by norm_num : 0 < 2) (by omega)
  have hdenNat : e * m ^ e ≤ 2 ^ (9 * e) := by
    calc
      e * m ^ e ≤ 2 ^ e * 2 ^ (8 * e) :=
        Nat.mul_le_mul hepow hmPow
      _ = 2 ^ (e + 8 * e) := by rw [← pow_add]
      _ = 2 ^ (9 * e) := by congr 1 <;> omega
  have hdenNatP : e * m ^ e ≤ 2 ^ (18 * P + 9) := by
    calc
      e * m ^ e ≤ 2 ^ (9 * e) := hdenNat
      _ ≤ 2 ^ (18 * P + 9) :=
        Nat.pow_le_pow_right (by norm_num : 0 < 2) (by omega)
  have hquotNat : 2 ^ P / (e * m ^ e) ≤ 2 ^ P :=
    Nat.div_le_self _ _
  have hmBits :
      highBandEtaSpectralSignedIntegerBitLength (m : ℤ) ≤ 9 := by
    have hmReal : |(m : ℝ)| ≤ (2 : ℝ) ^ 8 := by
      rw [abs_of_nonneg (by positivity)]
      have hmNat : m ≤ 2 ^ 8 := by omega
      exact_mod_cast hmNat
    exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (m : ℤ) 8 hmReal
  have heBits :
      highBandEtaSpectralSignedIntegerBitLength (e : ℤ) ≤ 2 * P + 2 := by
    have heReal : |(e : ℝ)| ≤ (2 : ℝ) ^ (2 * P + 1) := by
      rw [abs_of_nonneg (by positivity)]
      exact_mod_cast hepowP
    have h := highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (e : ℤ) (2 * P + 1) heReal
    omega
  have hmPowBits :
      highBandEtaSpectralSignedIntegerBitLength (m ^ e : ℤ) ≤
        8 * (2 * P + 1) + 1 := by
    have hreal : |((m ^ e : ℕ) : ℝ)| ≤
        (2 : ℝ) ^ (8 * (2 * P + 1)) := by
      rw [abs_of_nonneg (by positivity)]
      exact_mod_cast hmPowP
    exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (m ^ e : ℤ) (8 * (2 * P + 1)) hreal
  have hdenBits :
      highBandEtaSpectralSignedIntegerBitLength (e * m ^ e : ℤ) ≤
        18 * P + 10 := by
    have hreal : |((e * m ^ e : ℕ) : ℝ)| ≤
        (2 : ℝ) ^ (18 * P + 9) := by
      rw [abs_of_nonneg (by positivity)]
      exact_mod_cast hdenNatP
    exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (e * m ^ e : ℤ) (18 * P + 9) hreal
  have hnumBits :
      highBandEtaSpectralSignedIntegerBitLength ((2 : ℤ) ^ P) ≤ P + 1 := by
    have hcast : ((2 : ℤ) ^ P) = ((2 ^ P : ℕ) : ℤ) := by norm_cast
    rw [hcast]
    exact highBandEtaSpectralNatIntegerBitLength_le
      (2 ^ P) P (Nat.le_refl _)
  have hquotBits :
      highBandEtaSpectralSignedIntegerBitLength
          ((2 ^ P / (e * m ^ e) : ℕ) : ℤ) ≤ P + 1 :=
    highBandEtaSpectralNatIntegerBitLength_le
      (2 ^ P / (e * m ^ e)) P hquotNat
  have hquotReal :
      |(((2 ^ P / (e * m ^ e) : ℕ) : ℤ) : ℝ)| ≤
        (2 : ℝ) ^ P := by
    rw [Int.cast_natCast, abs_of_nonneg (by positivity)]
    exact_mod_cast hquotNat
  have hsign : |(((-1 : ℤ) ^ k : ℤ) : ℝ)| = 1 := by simp
  have htermMag :
      |(((-1 : ℤ) ^ k *
          ((2 ^ P / (e * m ^ e) : ℕ) : ℤ) : ℤ) : ℝ)| ≤
        (2 : ℝ) ^ P := by
    calc
      _ = |(((-1 : ℤ) ^ k : ℤ) : ℝ)| *
            |(((2 ^ P / (e * m ^ e) : ℕ) : ℤ) : ℝ)| := by
        rw [Int.cast_mul, abs_mul]
      _ = |(((2 ^ P / (e * m ^ e) : ℕ) : ℤ) : ℝ)| := by
        rw [hsign]
        ring
      _ ≤ (2 : ℝ) ^ P := hquotReal
  have htermBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      ((-1 : ℤ) ^ k *
        ((2 ^ P / (e * m ^ e) : ℕ) : ℤ)) P htermMag
  exact ⟨hmBits, heBits, hmPowBits, hdenBits, hnumBits,
    hquotBits, htermBits⟩

/-- The floored arctangent accumulator is bounded by P·2^P because it has
P summands and each quotient is at most 2^P. Its signed width is at most
2P+1 bits. -/
theorem highBandEtaSpectralAtanInvFx_abs_le
    (P m : ℕ) :
    |(atanInvFx P m P : ℝ)| ≤ (2 : ℝ) ^ (2 * P) := by
  have hterm (k : ℕ) :
      |(-1 : ℝ) ^ k *
        (((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℝ))| ≤
          (2 : ℝ) ^ P := by
    rw [abs_mul]
    have hsign : |(-1 : ℝ) ^ k| = 1 := by simp
    rw [hsign, one_mul, abs_of_nonneg (by positivity)]
    have hquot :
        2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) ≤ 2 ^ P :=
      Nat.div_le_self _ _
    exact_mod_cast hquot
  have hsum :
      |(atanInvFx P m P : ℝ)| ≤
        (P : ℝ) * (2 : ℝ) ^ P := by
    unfold atanInvFx
    simp only [Int.cast_sum, Int.cast_mul, Int.cast_pow, Int.cast_neg,
      Int.cast_one, Int.cast_natCast]
    calc
      _ ≤ ∑ k ∈ Finset.range P,
          |(-1 : ℝ) ^ k *
            (((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℝ))| :=
        Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _k ∈ Finset.range P, (2 : ℝ) ^ P := by
        apply Finset.sum_le_sum
        intro k hk
        exact hterm k
      _ = (P : ℝ) * (2 : ℝ) ^ P := by simp
  have hPnat : P ≤ 2 ^ P :=
    (Nat.lt_pow_self (a := 2) (n := P) (by decide)).le
  have hP : (P : ℝ) ≤ (2 : ℝ) ^ P := by exact_mod_cast hPnat
  calc
    |(atanInvFx P m P : ℝ)|
        ≤ (P : ℝ) * (2 : ℝ) ^ P := hsum
    _ ≤ (2 : ℝ) ^ P * (2 : ℝ) ^ P :=
      mul_le_mul_of_nonneg_right hP (by positivity)
    _ = (2 : ℝ) ^ (2 * P) := by
      rw [show 2 * P = P + P by omega, ← pow_add]

abbrev highBandEtaSpectralMachinPiRawBitLengths (P : ℕ) : Prop :=
    (∀ k, k < P →
      highBandEtaSpectralAtanInvTermRawBitLengths P 5 k) ∧
    (∀ k, k < P →
      highBandEtaSpectralAtanInvTermRawBitLengths P 239 k) ∧
    highBandEtaSpectralSignedIntegerBitLength (atanInvFx P 5 P) ≤
      2 * P + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (16 * atanInvFx P 5 P) ≤
      2 * P + 5 ∧
    highBandEtaSpectralSignedIntegerBitLength (atanInvFx P 239 P) ≤
      2 * P + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (4 * atanInvFx P 239 P) ≤
      2 * P + 3 ∧
    highBandEtaSpectralSignedIntegerBitLength (piFx P) ≤
      2 * P + 6

/-- The complete Machin construction has explicit widths for both floored
arctangent accumulators, their integer multipliers, and the final difference.
The per-term theorem above separately bounds the raw power and denominator
temporaries in each of the two actual series. -/
theorem highBandEtaSpectralMachinPiRawBitLengths_le
    (P : ℕ) :
    highBandEtaSpectralMachinPiRawBitLengths P := by
  have hA5 := highBandEtaSpectralAtanInvFx_abs_le P 5
  have hA239 := highBandEtaSpectralAtanInvFx_abs_le P 239
  have hA5Bits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (atanInvFx P 5 P) (2 * P) hA5
  have hA239Bits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (atanInvFx P 239 P) (2 * P) hA239
  have h16mag :
      |((16 * atanInvFx P 5 P : ℤ) : ℝ)| ≤
        (2 : ℝ) ^ (2 * P + 4) := by
    rw [Int.cast_mul, abs_mul]
    calc
      _ = 16 * |(atanInvFx P 5 P : ℝ)| := by norm_num
      _ ≤ 16 * (2 : ℝ) ^ (2 * P) :=
        mul_le_mul_of_nonneg_left hA5 (by norm_num)
      _ = (2 : ℝ) ^ (2 * P + 4) := by ring
  have h4mag :
      |((4 * atanInvFx P 239 P : ℤ) : ℝ)| ≤
        (2 : ℝ) ^ (2 * P + 2) := by
    rw [Int.cast_mul, abs_mul]
    calc
      _ = 4 * |(atanInvFx P 239 P : ℝ)| := by norm_num
      _ ≤ 4 * (2 : ℝ) ^ (2 * P) :=
        mul_le_mul_of_nonneg_left hA239 (by norm_num)
      _ = (2 : ℝ) ^ (2 * P + 2) := by ring
  have hpiMag :
      |(piFx P : ℝ)| ≤ (2 : ℝ) ^ (2 * P + 5) := by
    unfold piFx
    rw [Int.cast_sub]
    calc
      _ ≤ |((16 * atanInvFx P 5 P : ℤ) : ℝ)| +
          |((4 * atanInvFx P 239 P : ℤ) : ℝ)| :=
        (by rw [sub_eq_add_neg]; exact (abs_add_le _ _).trans_eq (by rw [abs_neg]))
      _ ≤ (2 : ℝ) ^ (2 * P + 4) +
          (2 : ℝ) ^ (2 * P + 2) :=
        add_le_add h16mag h4mag
      _ ≤ (2 : ℝ) ^ (2 * P + 5) := by
        have hx : 0 < (2 : ℝ) ^ (2 * P) := by positivity
        have e4 : (2 : ℝ) ^ (2 * P + 4) = 16 * (2 : ℝ) ^ (2 * P) := by ring
        have e2 : (2 : ℝ) ^ (2 * P + 2) = 4 * (2 : ℝ) ^ (2 * P) := by ring
        have e5 : (2 : ℝ) ^ (2 * P + 5) = 32 * (2 : ℝ) ^ (2 * P) := by ring
        rw [e4, e2, e5]
        linarith
  have h16bits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (16 * atanInvFx P 5 P) (2 * P + 4) h16mag
  have h4bits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (4 * atanInvFx P 239 P) (2 * P + 2) h4mag
  have hpiBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (piFx P) (2 * P + 5) hpiMag
  exact ⟨
    (by intro k hk
        exact highBandEtaSpectralAtanInvTermRawBitLengths_le
          P 5 k (by norm_num) hk),
    (by intro k hk
        exact highBandEtaSpectralAtanInvTermRawBitLengths_le
          P 239 k (by norm_num) hk),
    hA5Bits, h16bits, hA239Bits, h4bits, hpiBits
  ⟩

/-- Raw integer-width accounting for a spectral DFT character numerator.
The numerator contains two successive products, first piFx·m and then
multiplication by the dyadic grid numerator, followed by the rational
rounding division. All operands and division temporaries are explicit. -/
theorem highBandEtaSpectralPhaseNumeratorRawBitLengths_le
    (p0 pArg r j Q : ℕ) (m : ℤ) (C : ℕ)
    (hp0 : 1 ≤ p0) (hp0Q : p0 ≤ Q) (hArgQ : pArg ≤ Q)
    (hrArg : r ≤ pArg) (hj : j < 2 ^ (r + 1))
    (hm : |(m : ℝ)| ≤ (C : ℝ) * (2 : ℝ) ^ Q) :
    highBandEtaSpectralPhaseNumeratorRawBitLengths p0 pArg r j Q m C := by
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
  have hpointAbs : |GFx.bumpMassGridPoint r pArg j| ≤ 1 :=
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
    by have h := (div_le_iff₀ hargPos).1 hUdiv; linarith
  have hUQ :
      |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
        (1 : ℝ) * (2 : ℝ) ^ Q := by
    have hargPow : (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ Q := by
      exact_mod_cast
        (Nat.pow_le_pow_right (by norm_num : 0 < 2) hArgQ)
    calc
      _ ≤ (2 : ℝ) ^ pArg := hU
      _ ≤ (2 : ℝ) ^ Q := hargPow
      _ = (1 : ℝ) * (2 : ℝ) ^ Q := by ring
  have hfirst :
      |((-(piFx p0) * m : ℤ) : ℝ)| ≤
        (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
    calc
      _ = |(piFx p0 : ℝ)| * |(m : ℝ)| := by
        rw [Int.cast_mul, Int.cast_neg, abs_mul, abs_neg]
      _ ≤ (24 * (2 : ℝ) ^ Q) *
            ((C : ℝ) * (2 : ℝ) ^ Q) :=
        mul_le_mul hpiQ hm (abs_nonneg _) (by positivity)
      _ = (24 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
        push_cast
        ring
  have hsecond :
      |((-(piFx p0) * m *
          GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| ≤
        (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) := by
    calc
      _ = |((-(piFx p0) * m : ℤ) : ℝ)| *
            |((GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| := by
        rw [Int.cast_mul, abs_mul]
      _ ≤ ((24 * C : ℕ) * (2 : ℝ) ^ (2 * Q)) *
            ((1 : ℝ) * (2 : ℝ) ^ Q) :=
        mul_le_mul hfirst hUQ (abs_nonneg _) (by positivity)
      _ = (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) := by
        push_cast
        ring
  have hden :
      |(((2 : ℤ) ^ pArg : ℤ) : ℝ)| ≤
        (1 : ℝ) * (2 : ℝ) ^ (3 * Q) := by
    have hcast :
        (((2 : ℤ) ^ pArg : ℤ) : ℝ) = (2 : ℝ) ^ pArg := by
      push_cast
      rfl
    rw [hcast, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ pArg)]
    have hargExp : pArg ≤ 3 * Q := by omega
    have hargPow :
        (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ (3 * Q) := by
      exact_mod_cast
        (Nat.pow_le_pow_right (by norm_num : 0 < 2) hargExp)
    calc
      (2 : ℝ) ^ pArg ≤ (2 : ℝ) ^ (3 * Q) := hargPow
      _ = (1 : ℝ) * (2 : ℝ) ^ (3 * Q) := by ring
  have hraw :=
    highBandEtaSpectralRdivGRawBitLength_bounds
      (-(piFx p0) * m * GFx.bumpMassGridNumerator r pArg j)
      ((2 : ℤ) ^ pArg) (24 * C) 1 (3 * Q) hsecond (by exact_mod_cast hden)
  have hdenPos : (0 : ℤ) < (2 : ℤ) ^ pArg := by positivity
  have hdenReal : 1 ≤ (((2 : ℤ) ^ pArg : ℤ) : ℝ) := by
    have hnat : 1 ≤ 2 ^ pArg := Nat.one_le_two_pow
    exact_mod_cast hnat
  have hround :=
    highBandEtaSpectralRdivGAbs_le
      (-(piFx p0) * m * GFx.bumpMassGridNumerator r pArg j)
      ((2 : ℤ) ^ pArg) hdenPos
  have hphaseBound :
      |((highBandEtaSpectralPhaseNumerator p0 r pArg j m : ℤ) : ℝ)| ≤
        (24 * C : ℕ) * (2 : ℝ) ^ (3 * Q) + 1 := by
    calc
      _ ≤ |((-(piFx p0) * m *
            GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)| /
              (((2 : ℤ) ^ pArg : ℤ) : ℝ) + 1 := by
        simpa [highBandEtaSpectralPhaseNumerator] using hround
      _ ≤ _ := by
        have hdiv :=
          div_le_self (abs_nonneg
            ((-(piFx p0) * m *
              GFx.bumpMassGridNumerator r pArg j : ℤ) : ℝ)) hdenReal
        exact add_le_add (hdiv.trans hsecond) le_rfl
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (piFx p0) 24 Q hpiQ,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      m C Q hm,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (GFx.bumpMassGridNumerator r pArg j) pArg hU,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (-(piFx p0) * m) (24 * C) (2 * Q) hfirst,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (-(piFx p0) * m *
        GFx.bumpMassGridNumerator r pArg j)
      (24 * C) (3 * Q) hsecond,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      ((2 : ℤ) ^ pArg) pArg (by
        rw [show (((2 : ℤ) ^ pArg : ℤ) : ℝ) =
          (2 : ℝ) ^ pArg by push_cast; rfl,
          abs_of_nonneg (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ pArg)]),
    hraw.1,
    hraw.2,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow_add_one
      (highBandEtaSpectralPhaseNumerator p0 r pArg j m)
      (24 * C) (3 * Q) hphaseBound
  ⟩

/-- A retained mode is bounded by the output-scale power of two. -/
theorem highBandEtaSpectralModeBound_of_range
    (L k q : ℕ) (m : ℤ)
    (hmode : |(m : ℝ)| ≤ (L : ℝ))
    (hRangeL : 16 * (L : ℝ) ≤ (2 : ℝ) ^ (k + 1))
    (hkq : k + 1 ≤ q) :
    |(m : ℝ)| ≤ ((1 : ℕ) : ℝ) * (2 : ℝ) ^ q := by
  have hL0 : (0 : ℝ) ≤ (L : ℝ) := Nat.cast_nonneg L
  have hL : (L : ℝ) ≤ (2 : ℝ) ^ (k + 1) := by linarith
  have hpow : (2 : ℝ) ^ (k + 1) ≤ (2 : ℝ) ^ q :=
    pow_le_pow_right₀ (by norm_num) hkq
  calc
    |(m : ℝ)| ≤ (L : ℝ) := hmode
    _ ≤ (2 : ℝ) ^ (k + 1) := hL
    _ ≤ (2 : ℝ) ^ q := hpow
    _ = ((1 : ℕ) : ℝ) * (2 : ℝ) ^ q := by simp

/-- The common retained-mode precision contract turns the preceding
phase-numerator ledger into explicit scheduled O(log N) bit widths. -/
theorem highBandEtaSpectralPhaseNumeratorRawBitLengths_le_of_schedule
    (N j : ℕ) (m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hmode :
      |(m : ℝ)| ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ))
    (hj : j < 2 ^ (highBandEtaSpectralGridExponent N + 1)) :
    highBandEtaSpectralPhaseNumeratorRawBitLengths
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralGridExponent N) j
      (highBandEtaSpectralOutputBits N) m 1 := by
  exact highBandEtaSpectralPhaseNumeratorRawBitLengths_le
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralGridExponent N) j
      (highBandEtaSpectralOutputBits N) m 1
      (by
        dsimp [highBandEtaSpectralPiBits, highBandEtaSpectralLogBits]
        have hlog : 1 ≤ Nat.clog 2 N :=
          Nat.clog_pos (by norm_num : 1 < 2) (by omega)
        omega)
      (by
        dsimp [highBandEtaSpectralOutputBits]
        omega)
      (by
        dsimp [highBandEtaSpectralArgumentBits,
          highBandEtaSpectralOutputBits, highBandEtaSpectralPiBits,
          highBandEtaSpectralRangeBits]
        omega)
      (highBandEtaSpectralRetainedModePrecisionContract
        N (by omega) hTarget).2.1
      (by simpa using hj)
      (highBandEtaSpectralModeBound_of_range
        (highBandEtaSpectralPrimitiveCutoff N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralOutputBits N) m hmode
        (highBandEtaSpectralRetainedModePrecisionContract
          N (by omega) hTarget).2.2.2.2.2.2.2.2.1
        (by
          dsimp [highBandEtaSpectralOutputBits,
            highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits]
          omega))

/-- The complete scheduled character phase carries both its own raw
numerator/division ledger and the raw Machin-series construction of piFx.
Thus the pi word is no longer only an externally bounded input to phase
generation. -/
theorem highBandEtaSpectralScheduledPhaseAndMachinRawBitLengths_le
    (N j : ℕ) (m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hmode :
      |(m : ℝ)| ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ))
    (hj : j < 2 ^ (highBandEtaSpectralGridExponent N + 1)) :
    highBandEtaSpectralMachinPiRawBitLengths
        (highBandEtaSpectralPiBits N) ∧
    highBandEtaSpectralPhaseNumeratorRawBitLengths
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralGridExponent N) j
      (highBandEtaSpectralOutputBits N) m 1 := by
  exact ⟨
    highBandEtaSpectralMachinPiRawBitLengths_le
      (highBandEtaSpectralPiBits N),
    highBandEtaSpectralPhaseNumeratorRawBitLengths_le_of_schedule
      N j m hN hTarget hmode hj
  ⟩

/-- The repeated-squaring error is monotone in its prefix length.
This lets a bound for the final scheduled error control every actual
intermediate word, rather than only the final result. -/
theorem highBandEtaSpectralRealExpSquareError_le_of_prefix
    (q : ℕ) (e : ℝ) (he : 0 ≤ e) (j k : ℕ) (hjk : j ≤ k) :
    GFx.realExpSquareError q e j ≤
      GFx.realExpSquareError q e k := by
  have hstep (n : ℕ) :
      GFx.realExpSquareError q e n ≤
        GFx.realExpSquareError q e (n + 1) := by
    have hn := GFx.realExpSquareError_nonneg q e he n
    have h0 : (0 : ℝ) ≤ 1 / (2 : ℝ) ^ q := by positivity
    simp only [GFx.realExpSquareError]
    nlinarith [mul_nonneg hn hn, h0]
  exact (monotone_nat_of_le_succ hstep) hjk

/-- A signed phase numerator is no larger than the range-reduced
exponential's certified input range. This extracts the intermediate
range hypothesis already used in the phase-accuracy proof. -/
theorem highBandEtaSpectralPhaseNumerator_abs_le_of_schedule
    (N j : ℕ) (m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hmode :
      |(m : ℝ)| ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ))
    (hj : j < 2 ^ (highBandEtaSpectralGridExponent N + 1)) :
    |((highBandEtaSpectralPhaseNumerator
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N) j m : ℤ) : ℝ)| ≤
      4 * (2 : ℝ) ^
        (highBandEtaSpectralPiBits N +
          highBandEtaSpectralRangeBits N) := by
  let r := highBandEtaSpectralGridExponent N
  let L := highBandEtaSpectralPrimitiveCutoff N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let T := highBandEtaSpectralPhaseNumerator p0 r pArg j m
  let θ := -Real.pi * (m : ℝ) * GFx.bumpMassGridPoint r pArg j
  have hcontract :=
    highBandEtaSpectralRetainedModePrecisionContract N (by omega) hTarget
  rcases hcontract with
    ⟨hr, hrArg, hrq, hqp, hrp0k, hp0k, hq8, hsize,
      hRangeL, hAngleSmallL, hcut, hgrid, hA⟩
  have hRange : 16 * |(m : ℝ)| ≤ (2 : ℝ) ^ (k + 1) :=
    (mul_le_mul_of_nonneg_left hmode (by norm_num)).trans hRangeL
  have htheta : |θ| ≤ (2 : ℝ) ^ (k + 1) := by
    dsimp [θ]
    rw [abs_mul, abs_mul, abs_neg, abs_of_pos Real.pi_pos]
    have hxmem :=
      bumpMassGridPoint_mem_unit_interval r pArg j hrArg (by simpa [r] using hj)
    have hxabs : |GFx.bumpMassGridPoint r pArg j| ≤ 1 :=
      abs_le.mpr hxmem
    have hpi4 : Real.pi ≤ 4 := Real.pi_lt_four.le
    have hpim : Real.pi * |(m : ℝ)| ≤ 4 * |(m : ℝ)| :=
      mul_le_mul_of_nonneg_right hpi4 (abs_nonneg _)
    calc
      Real.pi * |(m : ℝ)| *
          |GFx.bumpMassGridPoint r pArg j|
        ≤ 4 * |(m : ℝ)| * 1 :=
          mul_le_mul hpim hxabs (by positivity) (by positivity)
      _ ≤ 16 * |(m : ℝ)| := by
        have := abs_nonneg (m : ℝ)
        linarith
      _ ≤ (2 : ℝ) ^ (k + 1) := hRange
  have hAngle :=
    highBandEtaSpectralPhaseNumerator_angle_error
      p0 r pArg j m hrArg (by simpa [r] using hj)
  have hangleMul :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) ≤
        20 * (L : ℝ) * ((p0 : ℝ) + 1) :=
    mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left hmode (by norm_num))
      (by positivity)
  have hangleM :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤
        20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) :=
    add_le_add (div_le_div_of_nonneg_right hangleMul (by positivity)) le_rfl
  have hAngleSmallM :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤ 1 :=
    hangleM.trans hAngleSmallL
  have htriangle :
      |(T : ℝ) / 2 ^ p0| ≤
        |(T : ℝ) / 2 ^ p0 - θ| + |θ| := by
    have h := abs_sub_abs_le_abs_sub ((T : ℝ) / 2 ^ p0) θ
    linarith
  have hTscaled :
      |(T : ℝ) / 2 ^ p0| ≤ (2 : ℝ) ^ (k + 1) + 1 :=
    by linarith [htriangle, hAngle.trans hAngleSmallM, htheta]
  have hpow : (2 : ℝ) ^ (k + 1) + 1 ≤ 4 * (2 : ℝ) ^ k := by
    have hk : 1 ≤ (2 : ℝ) ^ k := one_le_pow₀ (by norm_num)
    rw [pow_succ]
    linarith
  have hTfinal : |(T : ℝ) / 2 ^ p0| ≤ 4 * (2 : ℝ) ^ k :=
    hTscaled.trans hpow
  have hp0pos : 0 < (2 : ℝ) ^ p0 := by positivity
  have hTscaled' :
      |(T : ℝ)| ≤ (4 * (2 : ℝ) ^ k) * (2 : ℝ) ^ p0 := by
    rw [abs_div, abs_of_pos hp0pos] at hTfinal
    exact (div_le_iff₀ hp0pos).mp hTfinal
  calc
    |(T : ℝ)| ≤
        (4 * (2 : ℝ) ^ k) * (2 : ℝ) ^ p0 := hTscaled'
    _ = 4 * (2 : ℝ) ^ (p0 + k) := by rw [pow_add]; ring
    _ = 4 * (2 : ℝ) ^
        (highBandEtaSpectralPiBits N +
          highBandEtaSpectralRangeBits N) := by simp [p0, k]

/-- The s-th intermediate phase word in the actual range-squaring chain. -/
noncomputable def highBandEtaSpectralPhaseSquarePrefix
    (N j : ℕ) (m : ℤ) (s : ℕ) : GFx :=
  GFx.squareN (highBandEtaSpectralOutputBits N) s
    (GFx.expIwide
      (highBandEtaSpectralPiBits N +
        highBandEtaSpectralRangeBits N)
      (highBandEtaSpectralPhaseNumerator
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N) j m))

/-- Every prefix of the scheduled outer phase squaring chain has
O(2^q) coordinates. The schedule's final-error theorem and monotonicity
of the error recurrence certify all intermediate rounded words. -/
theorem highBandEtaSpectralPhasePrefixCoordinateMagnitude_le_of_schedule
    (N j : ℕ) (m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hmode :
      |(m : ℝ)| ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ))
    (hj : j < 2 ^ (highBandEtaSpectralGridExponent N + 1))
    (s : ℕ) (hs : s ≤ highBandEtaSpectralRangeBits N) :
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralPhaseSquarePrefix N j m s) ≤
      2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  let p := highBandEtaSpectralPiBits N +
    highBandEtaSpectralRangeBits N
  let q := highBandEtaSpectralOutputBits N
  let k := highBandEtaSpectralRangeBits N
  let T := highBandEtaSpectralPhaseNumerator
    (highBandEtaSpectralPiBits N)
    (highBandEtaSpectralGridExponent N)
    (highBandEtaSpectralArgumentBits N) j m
  let e : ℝ := (18 * ((q : ℝ) + 4) + 4) / (2 : ℝ) ^ q
  have hcontract :=
    highBandEtaSpectralRetainedModePrecisionContract N (by omega) hTarget
  rcases hcontract with
    ⟨hr, hrArg, hrq, hqp, hrp0k, hp0k, hq8, hsize,
      hRangeL, hAngleSmallL, hcut, hgrid, hA⟩
  have hTbound :
      |(T : ℝ)| ≤ 4 * (2 : ℝ) ^ p := by
    simpa [T, p, k] using
      highBandEtaSpectralPhaseNumerator_abs_le_of_schedule
        N j m hN hTarget hmode hj
  have hEbound :=
    highBandEtaSpectralPhaseRepeatedSquaringError_le N hN
  have hone : (1 / (2 : ℝ) ^
      (10 * highBandEtaSpectralLogBits N)) ≤ 1 := by
    apply (div_le_one (by positivity)).2
    exact one_le_pow₀ (by norm_num)
  have hEk :
      GFx.realExpSquareError q e k ≤ 1 := by
    have h := le_trans hEbound hone
    simpa [q, e, k, highBandEtaSpectralOutputBits,
      highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits] using h
  have hE0 : 0 ≤ e := by dsimp [e]; positivity
  have hmono :=
    highBandEtaSpectralRealExpSquareError_le_of_prefix
      q e hE0 s k hs
  have hEs : GFx.realExpSquareError q e s ≤ 1 :=
    hmono.trans hEk
  let w : ℂ := Complex.exp
    (Complex.I * (((T : ℝ) / (2 : ℝ) ^ p : ℝ) : ℂ))
  have hw : ‖w‖ = 1 := by
    dsimp [w]
    exact GFx.norm_exp_I_mul _
  have hbase :=
    GFx.expIwide_error p hp0k T hTbound
  have hbase' :
      ‖GFx.val q (GFx.expIwide p T) - w‖ ≤ e := by
    simpa [q, p, e, w, highBandEtaSpectralOutputBits,
      highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits] using hbase
  have hsquare :=
    GFx.squareN_error q s (GFx.expIwide p T) w e hw.le hE0 hbase'
  have hwpow : ‖w ^ (2 ^ s)‖ ≤ 1 := by
    rw [norm_pow]
    exact pow_le_one₀ (norm_nonneg _) hw.le
  have hnorm :
      ‖GFx.val q (GFx.squareN q s (GFx.expIwide p T))‖ ≤ 2 := by
    calc
      _ = ‖w ^ (2 ^ s) +
          (GFx.val q (GFx.squareN q s (GFx.expIwide p T)) -
            w ^ (2 ^ s))‖ := by congr 1; ring
      _ ≤ ‖w ^ (2 ^ s)‖ +
          ‖GFx.val q (GFx.squareN q s (GFx.expIwide p T)) -
            w ^ (2 ^ s)‖ := norm_add_le _ _
      _ ≤ 1 + GFx.realExpSquareError q e s :=
        add_le_add hwpow hsquare
      _ ≤ 2 := by linarith
  simpa [highBandEtaSpectralPhaseSquarePrefix,
    q, p, k, T, highBandEtaSpectralOutputBits,
    highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits] using
    highBandEtaSpectralCoordinateMagnitude_le_of_val_norm
      q (GFx.squareN q s (GFx.expIwide p T)) 2 hnorm

/-- All raw integer intermediates of every scheduled outer phase squaring
are bounded: both the four Gaussian products and the rounded division
temporaries of each rounded multiplication stage. -/
theorem highBandEtaSpectralPhaseOuterSquareRawBitLengths_le_of_schedule
    (N j : ℕ) (m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hmode :
      |(m : ℝ)| ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ))
    (hj : j < 2 ^ (highBandEtaSpectralGridExponent N + 1)) :
    ∀ s, s < highBandEtaSpectralRangeBits N →
      highBandEtaSpectralMulRRawBitLengths
        (highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralPhaseSquarePrefix N j m s)
        (highBandEtaSpectralPhaseSquarePrefix N j m s) 2 2 ∧
      highBandEtaSpectralMulRCoordinateBitLengths
        (highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralPhaseSquarePrefix N j m s)
        (highBandEtaSpectralPhaseSquarePrefix N j m s) 2 2 := by
  intro s hs
  have hmag :=
    highBandEtaSpectralPhasePrefixCoordinateMagnitude_le_of_schedule
      N j m hN hTarget hmode hj s (by omega)
  exact ⟨
    highBandEtaSpectralMulRRawBitLengths_le
      (highBandEtaSpectralOutputBits N)
      (highBandEtaSpectralPhaseSquarePrefix N j m s)
      (highBandEtaSpectralPhaseSquarePrefix N j m s)
      2 2 hmag hmag,
    highBandEtaSpectralMulRCoordinateBitLengths_le
      (highBandEtaSpectralOutputBits N)
      (highBandEtaSpectralPhaseSquarePrefix N j m s)
      (highBandEtaSpectralPhaseSquarePrefix N j m s)
      2 2 hmag hmag
  ⟩

/-- Every prefix of the two squarings used by expIpow4 has
O(2^q) coordinates. The base expI word is within its explicit Taylor error
of a unit-circle value, and the coarse recurrence budget is discharged for
q≥10. -/
theorem highBandEtaSpectralExpIPrefixCoordinateMagnitude_le
    (q : ℕ) (T : ℤ)
    (hq : 10 ≤ q)
    (hT : |(T : ℝ)| ≤ (2 : ℝ) ^ q) :
    ∀ s, s ≤ 2 →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.squareN q s (GFx.expI q T)) ≤
        2 * (2 : ℝ) ^ q := by
  let e : ℝ := 2 * ((q : ℝ) + 4) / (2 : ℝ) ^ q
  let w : ℂ := Complex.exp
    (Complex.I * (((T : ℝ) / (2 : ℝ) ^ q : ℝ) : ℂ))
  have hsmall := GFx.two_pow_ge_aux (q - 3) (by omega)
  have hsmall' : 8 * (q + 1) ≤ 2 ^ (q - 3) := by
    have heq : q - 3 + 4 = q + 1 := by omega
    simpa [heq] using hsmall
  have hpowNat : 64 * (q + 1) ≤ 2 ^ q := by
    calc
      64 * (q + 1) = 8 * (8 * (q + 1)) := by omega
      _ ≤ 8 * 2 ^ (q - 3) :=
        Nat.mul_le_mul_left 8 hsmall'
      _ = 2 ^ 3 * 2 ^ (q - 3) := by norm_num
      _ = 2 ^ q := by
        rw [← pow_add]
        congr 1
        omega
  have hpowReal :
      (64 : ℝ) * ((q : ℝ) + 1) ≤ (2 : ℝ) ^ q := by
    exact_mod_cast hpowNat
  have he : 0 ≤ e := by dsimp [e]; positivity
  have heq :
      e + 1 / (2 : ℝ) ^ q =
        (2 * ((q : ℝ) + 4) + 1) / (2 : ℝ) ^ q := by
    dsimp [e]
    ring
  have hbudget :
      (4 : ℝ) ^ 2 * (e + 1 / (2 : ℝ) ^ q) ≤ 1 := by
    rw [heq, ← mul_div_assoc, div_le_one (by positivity)]
    have hqReal : 3 ≤ (q : ℝ) := by exact_mod_cast (by omega : 3 ≤ q)
    nlinarith [hpowReal, hqReal]
  have hrec :=
    GFx.realExpSquareError_le_four_pow q 2 e he hbudget
  have hw : ‖w‖ = 1 := by
    dsimp [w]
    exact GFx.norm_exp_I_mul _
  have h0 :
      ‖GFx.val q (GFx.expI q T) - w‖ ≤ e := by
    simpa [w, e] using GFx.expI_error q T hT
  intro s hs
  have herror := hrec s hs
  have hA : 0 ≤ e + 1 / (2 : ℝ) ^ q := by positivity
  have hpow :
      (4 : ℝ) ^ s ≤ (4 : ℝ) ^ 2 :=
    pow_le_pow_right₀ (by norm_num) hs
  have hErr :
      GFx.realExpSquareError q e s ≤ 1 := by
    calc
      _ ≤ (4 : ℝ) ^ s * (e + 1 / (2 : ℝ) ^ q) := herror
      _ ≤ (4 : ℝ) ^ 2 * (e + 1 / (2 : ℝ) ^ q) :=
        mul_le_mul_of_nonneg_right hpow hA
      _ ≤ 1 := hbudget
  have hsquare :=
    GFx.squareN_error q s (GFx.expI q T) w e hw.le he h0
  have hwpow : ‖w ^ (2 ^ s)‖ ≤ 1 := by
    rw [norm_pow]
    exact pow_le_one₀ (norm_nonneg _) hw.le
  have hnorm :
      ‖GFx.val q (GFx.squareN q s (GFx.expI q T))‖ ≤ 2 := by
    calc
      _ = ‖w ^ (2 ^ s) +
          (GFx.val q (GFx.squareN q s (GFx.expI q T)) -
            w ^ (2 ^ s))‖ := by congr 1; ring
      _ ≤ ‖w ^ (2 ^ s)‖ +
          ‖GFx.val q (GFx.squareN q s (GFx.expI q T)) -
            w ^ (2 ^ s)‖ := norm_add_le _ _
      _ ≤ 1 + GFx.realExpSquareError q e s :=
        add_le_add hwpow hsquare
      _ ≤ 2 := by linarith
  exact highBandEtaSpectralCoordinateMagnitude_le_of_val_norm
    q (GFx.squareN q s (GFx.expI q T)) 2 hnorm

/-- Both raw rounded-product stages inside expIpow4 have explicit
integer-width ledgers. The prefix bound supplies the 2·2^q operand
envelope for the first and second square. -/
theorem highBandEtaSpectralExpIPow4RawBitLengths_le
    (q : ℕ) (T : ℤ)
    (hq : 10 ≤ q)
    (hT : |(T : ℝ)| ≤ (2 : ℝ) ^ q) :
    ∀ s, s < 2 →
      highBandEtaSpectralMulRRawBitLengths
        q (GFx.squareN q s (GFx.expI q T))
          (GFx.squareN q s (GFx.expI q T)) 2 2 ∧
      highBandEtaSpectralMulRCoordinateBitLengths
        q (GFx.squareN q s (GFx.expI q T))
          (GFx.squareN q s (GFx.expI q T)) 2 2 := by
  intro s hs
  have hmag :=
    highBandEtaSpectralExpIPrefixCoordinateMagnitude_le
      q T hq hT s (by omega)
  exact ⟨
    highBandEtaSpectralMulRRawBitLengths_le
      q (GFx.squareN q s (GFx.expI q T))
        (GFx.squareN q s (GFx.expI q T)) 2 2 hmag hmag,
    highBandEtaSpectralMulRCoordinateBitLengths_le
      q (GFx.squareN q s (GFx.expI q T))
        (GFx.squareN q s (GFx.expI q T)) 2 2 hmag hmag
  ⟩

/-- Complete integer-temporary ledger for a scheduled Fourier
character. It includes Machin pi construction, the two phase-numerator
products and division, every Taylor coefficient division, every Horner
step, both inner expIpow4 squarings, and every outer range-reduction square. -/
abbrev highBandEtaSpectralPhaseFullRawBitLengths
    (N j : ℕ) (m : ℤ) : Prop :=
  let q := highBandEtaSpectralOutputBits N
  let S := highBandEtaSpectralLogBits N + 1
  highBandEtaSpectralMachinPiRawBitLengths
      (highBandEtaSpectralPiBits N) ∧
  highBandEtaSpectralPhaseNumeratorRawBitLengths
      (highBandEtaSpectralPiBits N)
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralGridExponent N) j q m 1 ∧
  (∀ a, a ≤ q + 4 →
    highBandEtaSpectralExpCoeffScaledRawBitLengths q a S) ∧
  (∀ n, n < highBandEtaSpectralOutputBits N + 4 →
    highBandEtaSpectralHornerStepRawBitLengths
      (highBandEtaSpectralOutputBits N) n
      (⟨0, highBandEtaSpectralPhaseNumerator
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N) j m⟩ : GFx)
      (GFx.expCoeff (highBandEtaSpectralOutputBits N)) 2) ∧
  (∀ s, s < 2 →
    highBandEtaSpectralMulRRawBitLengths
        (highBandEtaSpectralOutputBits N)
        (GFx.squareN (highBandEtaSpectralOutputBits N) s
          (GFx.expI (highBandEtaSpectralOutputBits N)
            (highBandEtaSpectralPhaseNumerator
              (highBandEtaSpectralPiBits N)
              (highBandEtaSpectralGridExponent N)
              (highBandEtaSpectralArgumentBits N) j m)))
        (GFx.squareN (highBandEtaSpectralOutputBits N) s
          (GFx.expI (highBandEtaSpectralOutputBits N)
            (highBandEtaSpectralPhaseNumerator
              (highBandEtaSpectralPiBits N)
              (highBandEtaSpectralGridExponent N)
              (highBandEtaSpectralArgumentBits N) j m)))
        2 2 ∧
    highBandEtaSpectralMulRCoordinateBitLengths
        (highBandEtaSpectralOutputBits N)
        (GFx.squareN (highBandEtaSpectralOutputBits N) s
          (GFx.expI (highBandEtaSpectralOutputBits N)
            (highBandEtaSpectralPhaseNumerator
              (highBandEtaSpectralPiBits N)
              (highBandEtaSpectralGridExponent N)
              (highBandEtaSpectralArgumentBits N) j m)))
        (GFx.squareN (highBandEtaSpectralOutputBits N) s
          (GFx.expI (highBandEtaSpectralOutputBits N)
            (highBandEtaSpectralPhaseNumerator
              (highBandEtaSpectralPiBits N)
              (highBandEtaSpectralGridExponent N)
              (highBandEtaSpectralArgumentBits N) j m)))
        2 2) ∧
  (∀ s, s < highBandEtaSpectralRangeBits N →
    highBandEtaSpectralMulRRawBitLengths
        (highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralPhaseSquarePrefix N j m s)
        (highBandEtaSpectralPhaseSquarePrefix N j m s) 2 2 ∧
    highBandEtaSpectralMulRCoordinateBitLengths
        (highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralPhaseSquarePrefix N j m s)
        (highBandEtaSpectralPhaseSquarePrefix N j m s) 2 2)

/-- The complete scheduled Fourier-phase computation has an explicit
integer-width proof at every internal arithmetic stage. The only
superlinear local term is the factorial denominator in expCoeff, whose
width is bounded by (q+4)^2+O(1). -/
theorem highBandEtaSpectralPhaseFullRawBitLengths_le_of_schedule
    (N j : ℕ) (m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hmode :
      |(m : ℝ)| ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ))
    (hj : j < 2 ^ (highBandEtaSpectralGridExponent N + 1)) :
    highBandEtaSpectralPhaseFullRawBitLengths N j m := by
  let p := highBandEtaSpectralPiBits N +
    highBandEtaSpectralRangeBits N
  let q := highBandEtaSpectralOutputBits N
  let S := highBandEtaSpectralLogBits N + 1
  let T := highBandEtaSpectralPhaseNumerator
    (highBandEtaSpectralPiBits N)
    (highBandEtaSpectralGridExponent N)
    (highBandEtaSpectralArgumentBits N) j m
  have hTbound :=
    highBandEtaSpectralPhaseNumerator_abs_le_of_schedule
      N j m hN hTarget hmode hj
  have hpq : p + 2 = q := by
    dsimp [p, q, highBandEtaSpectralOutputBits] <;> omega
  have hTq : |(T : ℝ)| ≤ (2 : ℝ) ^ q := by
    calc
      |(T : ℝ)| ≤ 4 * (2 : ℝ) ^ p := by
        simpa [T, p] using hTbound
      _ = (2 : ℝ) ^ (p + 2) := by
        rw [show (4 : ℝ) = (2 : ℝ) ^ 2 by norm_num,
          ← pow_add]
        congr 1
        omega
      _ = (2 : ℝ) ^ q := by rw [hpq]
  have hlog : 1 ≤ highBandEtaSpectralLogBits N := by
    dsimp [highBandEtaSpectralLogBits]
    exact Nat.clog_pos (by norm_num) (by omega)
  have hS : 1 ≤ S := by
    dsimp [S]
    omega
  have hq66 : q ≤ 66 * S := by
    simpa [q, S] using highBandEtaSpectralOutputBits_le_66_scale N
  have hq10 : 10 ≤ q := by
    dsimp [q, highBandEtaSpectralOutputBits,
      highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits]
    omega
  have hpi :=
    highBandEtaSpectralMachinPiRawBitLengths_le
      (highBandEtaSpectralPiBits N)
  have hphase :=
    highBandEtaSpectralPhaseNumeratorRawBitLengths_le_of_schedule
      N j m hN hTarget hmode hj
  have hcoeff :
      ∀ a, a ≤ q + 4 →
        highBandEtaSpectralExpCoeffScaledRawBitLengths q a S := by
    intro a ha
    exact highBandEtaSpectralExpCoeffScaledRawBitLengths_le
      q a S hS hq66 (by omega)
  have hhorner :=
    highBandEtaSpectralExpIHornerStepRawBitLengths_le q T hTq
  have hinner :=
    highBandEtaSpectralExpIPow4RawBitLengths_le q T hq10 hTq
  have houter :=
    highBandEtaSpectralPhaseOuterSquareRawBitLengths_le_of_schedule
      N j m hN hTarget hmode hj
  simpa [highBandEtaSpectralPhaseFullRawBitLengths, q, S, T] using
    (show
      highBandEtaSpectralMachinPiRawBitLengths
          (highBandEtaSpectralPiBits N) ∧
      highBandEtaSpectralPhaseNumeratorRawBitLengths
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralGridExponent N) j q m 1 ∧
      (∀ a, a ≤ q + 4 →
        highBandEtaSpectralExpCoeffScaledRawBitLengths q a S) ∧
      (∀ n, n < q + 4 →
        highBandEtaSpectralHornerStepRawBitLengths q n
          (⟨0, T⟩ : GFx) (GFx.expCoeff q) 2) ∧
      (∀ s, s < 2 →
        highBandEtaSpectralMulRRawBitLengths q
          (GFx.squareN q s (GFx.expI q T))
          (GFx.squareN q s (GFx.expI q T)) 2 2 ∧
        highBandEtaSpectralMulRCoordinateBitLengths q
          (GFx.squareN q s (GFx.expI q T))
          (GFx.squareN q s (GFx.expI q T)) 2 2) ∧
      (∀ s, s < highBandEtaSpectralRangeBits N →
        highBandEtaSpectralMulRRawBitLengths q
          (highBandEtaSpectralPhaseSquarePrefix N j m s)
          (highBandEtaSpectralPhaseSquarePrefix N j m s) 2 2 ∧
        highBandEtaSpectralMulRCoordinateBitLengths q
          (highBandEtaSpectralPhaseSquarePrefix N j m s)
          (highBandEtaSpectralPhaseSquarePrefix N j m s) 2 2) from
      ⟨hpi, hphase, hcoeff, hhorner, hinner, houter⟩)

abbrev highBandEtaSpectralBumpMassGridSampleFullRawBitLengths
    (N j : ℕ) : Prop :=
    let q := highBandEtaSpectralOutputBits N
    let S := highBandEtaSpectralLogBits N + 1
    highBandEtaSpectralBumpMassGridNumeratorRawBitLengths
      (highBandEtaSpectralGridExponent N)
      (highBandEtaSpectralArgumentBits N) j ∧
    highBandEtaSpectralBumpDyadicExponentRawBitLengths
        (highBandEtaSpectralArgumentBits N) q
        (GFx.bumpMassGridNumerator
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N) j) ∧
      (∀ a, a ≤ q + 4 →
        highBandEtaSpectralExpCoeffScaledRawBitLengths q a S) ∧
      (∀ n, n < highBandEtaSpectralOutputBits N + 4 →
        highBandEtaSpectralHornerStepRawBitLengths
          (highBandEtaSpectralOutputBits N) n
          (⟨GFx.bumpDyadicExponentNumerator
            (highBandEtaSpectralArgumentBits N)
            (highBandEtaSpectralOutputBits N)
            (GFx.bumpMassGridNumerator
              (highBandEtaSpectralGridExponent N)
              (highBandEtaSpectralArgumentBits N) j), 0⟩ : GFx)
          (GFx.expCoeff (highBandEtaSpectralOutputBits N)) 2) ∧
      (∀ s, s < 2 * highBandEtaSpectralArgumentBits N →
        highBandEtaSpectralMulRRawBitLengths
          (highBandEtaSpectralOutputBits N)
          (GFx.squareN (highBandEtaSpectralOutputBits N) s
            (GFx.expReal (highBandEtaSpectralOutputBits N)
              (GFx.bumpDyadicExponentNumerator
                (highBandEtaSpectralArgumentBits N)
                (highBandEtaSpectralOutputBits N)
                (GFx.bumpMassGridNumerator
                  (highBandEtaSpectralGridExponent N)
                  (highBandEtaSpectralArgumentBits N) j))))
          (GFx.squareN (highBandEtaSpectralOutputBits N) s
            (GFx.expReal (highBandEtaSpectralOutputBits N)
              (GFx.bumpDyadicExponentNumerator
                (highBandEtaSpectralArgumentBits N)
                (highBandEtaSpectralOutputBits N)
                (GFx.bumpMassGridNumerator
                  (highBandEtaSpectralGridExponent N)
                  (highBandEtaSpectralArgumentBits N) j))))
          2 2 ∧
        highBandEtaSpectralMulRCoordinateBitLengths
          (highBandEtaSpectralOutputBits N)
          (GFx.squareN (highBandEtaSpectralOutputBits N) s
            (GFx.expReal (highBandEtaSpectralOutputBits N)
              (GFx.bumpDyadicExponentNumerator
                (highBandEtaSpectralArgumentBits N)
                (highBandEtaSpectralOutputBits N)
                (GFx.bumpMassGridNumerator
                  (highBandEtaSpectralGridExponent N)
                  (highBandEtaSpectralArgumentBits N) j))))
          (GFx.squareN (highBandEtaSpectralOutputBits N) s
            (GFx.expReal (highBandEtaSpectralOutputBits N)
              (GFx.bumpDyadicExponentNumerator
                (highBandEtaSpectralArgumentBits N)
                (highBandEtaSpectralOutputBits N)
                (GFx.bumpMassGridNumerator
                  (highBandEtaSpectralGridExponent N)
                  (highBandEtaSpectralArgumentBits N) j))))
          2 2)

/-- Complete raw-integer ledger for a nonzero dyadic bump-mass
sample. It combines the grid-numerator factors, the exact denominator and
rounded exponent division, every factorial-backed Taylor coefficient,
all Horner steps, and all 2p rounded squarings. -/
theorem highBandEtaSpectralBumpMassGridSampleFullRawBitLengths_le_of_schedule
    (N j : ℕ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hrArg :
      highBandEtaSpectralGridExponent N ≤
        highBandEtaSpectralArgumentBits N)
    (hqp :
      2 * highBandEtaSpectralArgumentBits N ≤
        highBandEtaSpectralOutputBits N)
    (hj0 : 0 < j)
    (hj : j < 2 ^ (highBandEtaSpectralGridExponent N + 1)) :
    highBandEtaSpectralBumpMassGridSampleFullRawBitLengths N j := by
  let r := highBandEtaSpectralGridExponent N
  let p := highBandEtaSpectralArgumentBits N
  let q := highBandEtaSpectralOutputBits N
  let S := highBandEtaSpectralLogBits N + 1
  let U := GFx.bumpMassGridNumerator r p j
  let T := GFx.bumpDyadicExponentNumerator p q U
  have hU :=
    GFx.bumpMassGridNumerator_sq_lt r p j hrArg hj0
      (by simpa [r] using hj)
  have hpoint := bumpMassGridPoint_mem_unit_interval r p j hrArg
    (by simpa [r] using hj)
  have hpointAbs : |GFx.bumpMassGridPoint r p j| ≤ 1 :=
    abs_le.mpr hpoint
  rw [bumpMassGridPoint_eq_numerator_div] at hpointAbs
  have hpPos : (0 : ℝ) < (2 : ℝ) ^ p := by positivity
  have hUdiv : |(U : ℝ)| / (2 : ℝ) ^ p ≤ 1 := by
    simpa [U, abs_div, abs_of_pos hpPos] using hpointAbs
  have hUabs : |(U : ℝ)| ≤ (2 : ℝ) ^ p := by
    have h := (div_le_iff₀ hpPos).1 hUdiv
    linarith
  have hcomplete :=
    highBandEtaSpectralCompletePrimitivePrecisionContract N (by omega)
  rcases hcomplete with ⟨hL₀, hbudget, hsmall⟩
  have hbudget' :
      (4 : ℝ) ^ (2 * p) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ p := by
    simpa [p, q, highBandEtaSpectralArgumentBits,
      highBandEtaSpectralOutputBits, highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits] using hbudget
  have hTbound :=
    GFx.bumpDyadicExponentNumerator_bounds p q U hqp hU
  have hTq : |(T : ℝ)| ≤ (2 : ℝ) ^ q := by
    simpa [T] using hTbound.1
  have hgridRaw :=
    highBandEtaSpectralBumpMassGridNumeratorRawBitLengths_le
      r p j hrArg (by simpa [r] using hj)
  have hexpRaw :=
    highBandEtaSpectralBumpDyadicExponentRawBitLengths_le
      p q U hqp hU hUabs
  have hS : 1 ≤ S := by
    dsimp [S]
    omega
  have hq66 : q ≤ 66 * S := by
    simpa [q, S] using highBandEtaSpectralOutputBits_le_66_scale N
  have hcoeff :
      ∀ a, a ≤ q + 4 →
        highBandEtaSpectralExpCoeffScaledRawBitLengths q a S := by
    intro a ha
    exact highBandEtaSpectralExpCoeffScaledRawBitLengths_le
      q a S hS hq66 (by omega)
  have hhorner :=
    highBandEtaSpectralExpRealHornerStepRawBitLengths_le q T hTq
  have hsquares :=
    highBandEtaSpectralBumpDyadicSquareRawBitLengths_le
      p q U hqp hU hbudget'
  exact ⟨hgridRaw, hexpRaw, hcoeff, hhorner, hsquares⟩

/-- Scheduled raw-width ledger for the complete bump-mass
normalization setup: every mass-grid sample, every finite-sum prefix,
the grid-width multiplication, and the reciprocal division. -/
theorem highBandEtaSpectralBumpMassNormalizationRawBitLengths_le_of_schedule
    (N : ℕ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hrArg :
      highBandEtaSpectralGridExponent N ≤
        highBandEtaSpectralArgumentBits N)
    (hrq :
      highBandEtaSpectralGridExponent N ≤
        highBandEtaSpectralOutputBits N)
    (hqp :
      2 * highBandEtaSpectralArgumentBits N ≤
        highBandEtaSpectralOutputBits N)
    (hbudget :
      (4 : ℝ) ^ (2 * highBandEtaSpectralArgumentBits N) *
        (2 * ((highBandEtaSpectralOutputBits N : ℝ) + 4) + 1) ≤
      (2 : ℝ) ^ highBandEtaSpectralOutputBits N /
        (2 : ℝ) ^ highBandEtaSpectralArgumentBits N)
    (hA : 8 ≤ Real.sqrt
      (2 * ((2 ^ (highBandEtaSpectralGridExponent N + 1) : ℕ) : ℝ)))
    (hsmall :
      GFx.bumpMassFourierGridError
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralOutputBits N) ≤ 1 / 8) :
    (∀ j, j < 2 ^ (highBandEtaSpectralGridExponent N + 1) →
      j = 0 ∨
        (0 < j ∧
          highBandEtaSpectralBumpMassGridSampleFullRawBitLengths N j)) ∧
    (∀ j, j < 2 ^ (highBandEtaSpectralGridExponent N + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassGridSample
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralOutputBits N) j) ≤
        2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N) ∧
    highBandEtaSpectralBumpMassFixedRawBitLengths
      (highBandEtaSpectralGridExponent N)
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralOutputBits N) ∧
    highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassFixed
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralOutputBits N)) ≤
      ((2 * 2 ^ (highBandEtaSpectralGridExponent N + 1) + 1 : ℕ) : ℝ) *
        (2 : ℝ) ^ highBandEtaSpectralOutputBits N ∧
    highBandEtaSpectralSignedIntegerBitLength
        (GFx.bumpMassFixed
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralOutputBits N)).re ≤
      highBandEtaSpectralOutputBits N +
        Nat.clog 2
          (2 * 2 ^ (highBandEtaSpectralGridExponent N + 1) + 1) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (GFx.bumpMassFixed
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralOutputBits N)).im ≤
      highBandEtaSpectralOutputBits N +
        Nat.clog 2
          (2 * 2 ^ (highBandEtaSpectralGridExponent N + 1) + 1) + 1 ∧
    highBandEtaSpectralBumpMassInvFixedRawBitLengths
      (highBandEtaSpectralOutputBits N)
      (GFx.bumpMassFixed
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralOutputBits N))
      (2 * 2 ^ (highBandEtaSpectralGridExponent N + 1) + 1) ∧
    highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassInvFixed
          (highBandEtaSpectralOutputBits N)
          (GFx.bumpMassFixed
            (highBandEtaSpectralGridExponent N)
            (highBandEtaSpectralArgumentBits N)
            (highBandEtaSpectralOutputBits N))) ≤
      9 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  let r := highBandEtaSpectralGridExponent N
  let p := highBandEtaSpectralArgumentBits N
  let q := highBandEtaSpectralOutputBits N
  let A : ℕ := 2 * 2 ^ (r + 1) + 1
  have hgrid :
      ∀ j, 0 < j → j < 2 ^ (r + 1) →
        GFx.bumpMassGridNumerator r p j *
            GFx.bumpMassGridNumerator r p j <
          (2 : ℤ) ^ (2 * p) := by
    intro j hjpos hj
    exact GFx.bumpMassGridNumerator_sq_lt r p j hrArg hjpos hj
  have hsample :
      ∀ j, j < 2 ^ (r + 1) →
        highBandEtaSpectralCoordinateMagnitude
          (GFx.bumpMassGridSample r p q j) ≤
          2 * (2 : ℝ) ^ q := by
    intro j hj
    by_cases hj0 : j = 0
    · subst j
      simp [GFx.bumpMassGridSample,
        highBandEtaSpectralCoordinateMagnitude, GFx.gzero]
    · exact highBandEtaSpectralBumpMassGridSample_coordinateMagnitude_le
        r p q j hqp
        (hgrid j (Nat.pos_of_ne_zero hj0) hj) hbudget
  have hMassFixedCoord :=
    highBandEtaSpectralBumpMassFixed_coordinateMagnitude_le_of_grid_bound
      r p q hrq hqp hbudget hgrid
  have hscale : (1 : ℝ) ≤ (2 : ℝ) ^ q :=
    one_le_pow₀ (by norm_num)
  have hMassWide :
      highBandEtaSpectralCoordinateMagnitude (GFx.bumpMassFixed r p q) ≤
        (A : ℝ) * (2 : ℝ) ^ q := by
    calc
      _ ≤ 2 * (2 ^ (r + 1) : ℝ) * (2 : ℝ) ^ q + 1 :=
        hMassFixedCoord
      _ ≤ (2 * (2 ^ (r + 1) : ℝ) + 1) * (2 : ℝ) ^ q := by
        nlinarith [hscale]
      _ = (A : ℝ) * (2 : ℝ) ^ q := by
        dsimp [A]
        push_cast
        ring
  have hMassRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (GFx.bumpMassFixed r p q) ((A : ℝ) * (2 : ℝ) ^ q) hMassWide
  have hMassIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (GFx.bumpMassFixed r p q) ((A : ℝ) * (2 : ℝ) ^ q) hMassWide
  let εM : ℝ := GFx.bumpMassFourierGridError r p q
  have hεM : 0 ≤ εM := by
    dsimp [εM, GFx.bumpMassFourierGridError]
    have hmass0 : 0 ≤ bumpMass := bumpMass_pos.le
    positivity
  have hMassErr :=
    GFx.bumpMassFixed_error_of_fourier_alias_explicit
      r p q
      (by
        have hret :=
          highBandEtaSpectralRetainedModePrecisionContract N (by omega) hTarget
        exact hret.1)
      hrArg hrq hqp hbudget hA
  have hMassErr' :
      ‖GFx.val q (GFx.bumpMassFixed r p q) -
        (bumpMass : ℂ)‖ ≤ εM := by
    simpa [εM, GFx.bumpMassFourierGridError] using hMassErr
  have hInv :=
    highBandEtaSpectralBumpMassInvFixed_coordinateMagnitude_le
      q (GFx.bumpMassFixed r p q) εM hεM hsmall hMassErr'
  have hInvRaw :=
    highBandEtaSpectralBumpMassInvFixedRawBitLengths_le
      q (GFx.bumpMassFixed r p q) A hMassWide εM hεM hsmall hMassErr'
  have hMassRaw :=
    highBandEtaSpectralBumpMassFixedRawBitLengths_le
      r p q hrq hsample
  have hSampleRaw :
      ∀ j, j < 2 ^ (r + 1) →
        j = 0 ∨ (0 < j ∧
          highBandEtaSpectralBumpMassGridSampleFullRawBitLengths N j) := by
    intro j hj
    by_cases hj0 : j = 0
    · exact Or.inl hj0
    · exact Or.inr ⟨Nat.pos_of_ne_zero hj0,
        highBandEtaSpectralBumpMassGridSampleFullRawBitLengths_le_of_schedule
          N j hN hTarget hrArg hqp (Nat.pos_of_ne_zero hj0) hj⟩
  exact ⟨hSampleRaw, hsample, hMassRaw, hMassWide,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (GFx.bumpMassFixed r p q).re A q hMassRe,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (GFx.bumpMassFixed r p q).im A q hMassIm,
    hInvRaw, hInv⟩

/-- Every scheduled eta grid output has a complete arithmetic
ledger. This joins the nonzero bump-sample evaluator, the shared mass sum,
the reciprocal division, and the final multiplication by that reciprocal. -/
theorem highBandEtaSpectralEtaGridFullRawBitLengths_le_of_schedule
    (N : ℕ) (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hr : 1 ≤ highBandEtaSpectralGridExponent N)
    (hrArg :
      highBandEtaSpectralGridExponent N ≤
        highBandEtaSpectralArgumentBits N)
    (hrq :
      highBandEtaSpectralGridExponent N ≤
        highBandEtaSpectralOutputBits N)
    (hqp :
      2 * highBandEtaSpectralArgumentBits N ≤
        highBandEtaSpectralOutputBits N)
    (hbudget :
      (4 : ℝ) ^ (2 * highBandEtaSpectralArgumentBits N) *
        (2 * ((highBandEtaSpectralOutputBits N : ℝ) + 4) + 1) ≤
      (2 : ℝ) ^ highBandEtaSpectralOutputBits N /
        (2 : ℝ) ^ highBandEtaSpectralArgumentBits N)
    (hA : 8 ≤ Real.sqrt
      (2 * ((2 ^ (highBandEtaSpectralGridExponent N + 1) : ℕ) : ℝ)))
    (hsmall :
      GFx.bumpMassFourierGridError
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralOutputBits N) ≤ 1 / 8) :
    (∀ j, j < 2 ^ (highBandEtaSpectralGridExponent N + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassGridSample
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralOutputBits N) j) ≤
        2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N) ∧
    highBandEtaSpectralBumpMassFixedRawBitLengths
      (highBandEtaSpectralGridExponent N)
      (highBandEtaSpectralArgumentBits N)
      (highBandEtaSpectralOutputBits N) ∧
    highBandEtaSpectralBumpMassInvFixedRawBitLengths
      (highBandEtaSpectralOutputBits N)
      (GFx.bumpMassFixed
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralOutputBits N))
      (2 * 2 ^ (highBandEtaSpectralGridExponent N + 1) + 1) ∧
    highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassInvFixed
          (highBandEtaSpectralOutputBits N)
          (GFx.bumpMassFixed
            (highBandEtaSpectralGridExponent N)
            (highBandEtaSpectralArgumentBits N)
            (highBandEtaSpectralOutputBits N))) ≤
      9 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N ∧
    (∀ j, j < 2 ^ (highBandEtaSpectralGridExponent N + 1) →
      j = 0 ∨
        (0 < j ∧
          highBandEtaSpectralBumpMassGridSampleFullRawBitLengths N j ∧
          highBandEtaSpectralMulRRawBitLengths
            (highBandEtaSpectralOutputBits N)
            (GFx.bumpDyadicFixed
              (highBandEtaSpectralArgumentBits N)
              (highBandEtaSpectralOutputBits N)
              (GFx.bumpMassGridNumerator
                (highBandEtaSpectralGridExponent N)
                (highBandEtaSpectralArgumentBits N) j))
            (GFx.bumpMassInvFixed
              (highBandEtaSpectralOutputBits N)
              (GFx.bumpMassFixed
                (highBandEtaSpectralGridExponent N)
                (highBandEtaSpectralArgumentBits N)
                (highBandEtaSpectralOutputBits N)))
            2 9)) := by
  let r := highBandEtaSpectralGridExponent N
  let p := highBandEtaSpectralArgumentBits N
  let q := highBandEtaSpectralOutputBits N
  have hnorm :=
    highBandEtaSpectralBumpMassNormalizationRawBitLengths_le_of_schedule
      N hN hTarget hrArg hrq hqp hbudget hA hsmall
  rcases hnorm with
    ⟨hSampleRaw, hsample, hMassRaw, hMassWide, hMassReBits, hMassImBits,
      hInvRaw, hInvCoord⟩
  refine ⟨hsample, hMassRaw, hInvRaw, hInvCoord, ?_⟩
  intro j hj
  by_cases hj0 : j = 0
  · exact Or.inl hj0
  · have hjpos : 0 < j := Nat.pos_of_ne_zero hj0
    have hU :=
      GFx.bumpMassGridNumerator_sq_lt r p j hrArg hjpos
        (by simpa [r] using hj)
    have hBump :=
      highBandEtaSpectralBumpDyadicFixed_coordinateMagnitude_le
        p q (GFx.bumpMassGridNumerator r p j) hqp hU hbudget
    rcases hSampleRaw j (by simpa [r] using hj) with hzero | ⟨_, hRawSample⟩
    · exact False.elim (hj0 hzero)
    · exact Or.inr ⟨hjpos, hRawSample,
        highBandEtaSpectralMulRRawBitLengths_le
          q (GFx.bumpDyadicFixed p q (GFx.bumpMassGridNumerator r p j))
          (GFx.bumpMassInvFixed q (GFx.bumpMassFixed r p q))
          2 9 hBump hInvCoord⟩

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





/-! ## Raw arithmetic for arbitrary rational endpoint phases -/

/-- Raw-width ledger for the numerator of
highBandEtaSpectralRationalPhase. Unlike the DFT character above, the
rational endpoint has a general integer numerator and denominator. The
ledger includes both products forming -(piFx p0) * m * num, the biased
numerator and doubled denominator used by rdivG, and the stored quotient.
The denominator is charged at the same 3Q scale as the numerator so this
statement composes directly with products used to form scaled rational
grid nodes. -/
abbrev highBandEtaSpectralRationalPhaseNumeratorRawBitLengths
    (p0 Q : ℕ) (num den m : ℤ)
    (Cnum Cden Cm : ℕ) : Prop :=
  highBandEtaSpectralSignedIntegerBitLength (piFx p0) ≤
      Q + Nat.clog 2 24 + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength m ≤
      Q + Nat.clog 2 Cm + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength num ≤
      Q + Nat.clog 2 Cnum + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength (-(piFx p0) * m) ≤
      2 * Q + Nat.clog 2 (24 * Cm) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength
      (-(piFx p0) * m * num) ≤
      3 * Q + Nat.clog 2 (24 * Cm * Cnum) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength den ≤
      3 * Q + Nat.clog 2 Cden + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength
      (2 * (-(piFx p0) * m * num) + den) ≤
      3 * Q + Nat.clog 2 (2 * (24 * Cm * Cnum) + Cden) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength (2 * den) ≤
      3 * Q + Nat.clog 2 (2 * Cden) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength
      (highBandEtaSpectralRationalPhaseNumerator p0 num den m) ≤
      3 * Q + Nat.clog 2 (24 * Cm * Cnum + 1) + 1

/-- The raw rational phase numerator has an explicit bit width whenever
its rational data and mode have a common power-of-two magnitude envelope.
The only precision assumption is p0≤Q, needed to place the Machin pi word
inside that envelope. -/
theorem highBandEtaSpectralRationalPhaseNumeratorRawBitLengths_le
    (p0 Q : ℕ) (num den m : ℤ)
    (Cnum Cden Cm : ℕ)
    (hp0 : 1 ≤ p0) (hp0Q : p0 ≤ Q)
    (hnum : |(num : ℝ)| ≤ (Cnum : ℝ) * (2 : ℝ) ^ Q)
    (hdenBound : |(den : ℝ)| ≤ (Cden : ℝ) * (2 : ℝ) ^ Q)
    (hm : |(m : ℝ)| ≤ (Cm : ℝ) * (2 : ℝ) ^ Q)
    (hden : 0 < den) :
    highBandEtaSpectralRationalPhaseNumeratorRawBitLengths
      p0 Q num den m Cnum Cden Cm := by
  have hpi := highBandEtaSpectralPiFx_abs_le p0 hp0
  have hp0pow : (2 : ℝ) ^ p0 ≤ (2 : ℝ) ^ Q := by
    exact_mod_cast
      (Nat.pow_le_pow_right (by norm_num : 0 < 2) hp0Q)
  have hpiQ :
      |(piFx p0 : ℝ)| ≤ 24 * (2 : ℝ) ^ Q := by
    calc
      _ ≤ 24 * (2 : ℝ) ^ p0 := hpi
      _ ≤ 24 * (2 : ℝ) ^ Q :=
        mul_le_mul_of_nonneg_left hp0pow (by norm_num)
  have hfirst :
      |((-(piFx p0) * m : ℤ) : ℝ)| ≤
        (24 * Cm : ℕ) * (2 : ℝ) ^ (2 * Q) := by
    calc
      _ = |(piFx p0 : ℝ)| * |(m : ℝ)| := by
        rw [Int.cast_mul, Int.cast_neg, abs_mul, abs_neg]
      _ ≤ (24 * (2 : ℝ) ^ Q) *
            ((Cm : ℝ) * (2 : ℝ) ^ Q) :=
        mul_le_mul hpiQ hm (abs_nonneg _) (by positivity)
      _ = (24 * Cm : ℕ) * (2 : ℝ) ^ (2 * Q) := by
        push_cast
        ring
  have hsecond :
      |((-(piFx p0) * m * num : ℤ) : ℝ)| ≤
        (24 * Cm * Cnum : ℕ) * (2 : ℝ) ^ (3 * Q) := by
    calc
      _ = |((-(piFx p0) * m : ℤ) : ℝ)| * |(num : ℝ)| := by
        rw [Int.cast_mul (-(piFx p0) * m) num, abs_mul]
      _ ≤ ((24 * Cm : ℕ) : ℝ) * (2 : ℝ) ^ (2 * Q) *
            ((Cnum : ℝ) * (2 : ℝ) ^ Q) :=
        mul_le_mul hfirst hnum
          (abs_nonneg _) (by positivity)
      _ = (24 * Cm * Cnum : ℕ) * (2 : ℝ) ^ (3 * Q) := by
        push_cast
        ring
  have hQle3Q : (2 : ℝ) ^ Q ≤ (2 : ℝ) ^ (3 * Q) := by
    exact_mod_cast
      (Nat.pow_le_pow_right (by norm_num : 0 < 2) (by omega : Q ≤ 3 * Q))
  have hden3 :
      |(den : ℝ)| ≤ (Cden : ℝ) * (2 : ℝ) ^ (3 * Q) := by
    calc
      _ ≤ (Cden : ℝ) * (2 : ℝ) ^ Q := hdenBound
      _ ≤ (Cden : ℝ) * (2 : ℝ) ^ (3 * Q) :=
        mul_le_mul_of_nonneg_left hQle3Q (by positivity)
  have hraw :=
    highBandEtaSpectralRdivGRawBitLength_bounds
      (-(piFx p0) * m * num) den
      (24 * Cm * Cnum) Cden (3 * Q) hsecond hden3
  have hdenZ : (1 : ℤ) ≤ den := by omega
  have hdenReal : (1 : ℝ) ≤ (den : ℝ) := by exact_mod_cast hdenZ
  have hround :=
    highBandEtaSpectralRdivGAbs_le
      (-(piFx p0) * m * num) den hden
  have hphaseBound :
      |((highBandEtaSpectralRationalPhaseNumerator
          p0 num den m : ℤ) : ℝ)| ≤
        (24 * Cm * Cnum : ℕ) * (2 : ℝ) ^ (3 * Q) + 1 := by
    calc
      _ ≤ |((-(piFx p0) * m * num : ℤ) : ℝ)| /
            (den : ℝ) + 1 := by
        simpa [highBandEtaSpectralRationalPhaseNumerator,
          highBandEtaSpectralRationalPhaseNumeratorWithPi] using hround
      _ ≤ |((-(piFx p0) * m * num : ℤ) : ℝ)| + 1 := by
        have hdiv := div_le_self
          (abs_nonneg (((-(piFx p0) * m * num : ℤ) : ℝ))) hdenReal
        linarith
      _ ≤ (24 * Cm * Cnum : ℕ) * (2 : ℝ) ^ (3 * Q) + 1 := by
        linarith [hsecond]
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (piFx p0) 24 Q hpiQ,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      m Cm Q hm,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      num Cnum Q hnum,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (-(piFx p0) * m) (24 * Cm) (2 * Q) hfirst,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (-(piFx p0) * m * num) (24 * Cm * Cnum) (3 * Q) hsecond,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      den Cden (3 * Q) hden3,
    hraw.1,
    hraw.2,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow_add_one
      (highBandEtaSpectralRationalPhaseNumerator p0 num den m)
      (24 * Cm * Cnum) (3 * Q) hphaseBound
  ⟩




/-- Raw rational-phase numerator ledger specialized to the actual
trapezoid-node representation. The node numerator is at most 6M, its
denominator is 3M, and the signed-frequency scaling contributes one
additional factor 2^s. Thus all three inputs fit an explicit 2Q-bit
magnitude envelope when M≤C·2^Q, s≤Q, and 2|X|≤2^Q. -/
theorem highBandEtaSpectralKernelNodePhaseNumeratorRawBitLengths_le
    (p0 Q s M j : ℕ) (X : ℤ) (C : ℕ)
    (hp0 : 1 ≤ p0) (hp0Q : p0 ≤ 2 * Q)
    (hM : 0 < M) (hj : j < M)
    (hMbound : M ≤ C * 2 ^ Q)
    (hs : s ≤ Q)
    (hX : 2 * |(X : ℝ)| ≤ (2 : ℝ) ^ Q) :
    highBandEtaSpectralRationalPhaseNumeratorRawBitLengths
      p0 (2 * Q)
      (highBandKernelGridNodeNumerator M j)
      (highBandKernelGridNodeDenominator M * (2 : ℤ) ^ s)
      (-(2 * X))
      (6 * C) (3 * C) 1 := by
  have hMreal : (M : ℝ) ≤ (C : ℝ) * (2 : ℝ) ^ Q := by
    exact_mod_cast hMbound
  have hQtwo : (2 : ℝ) ^ Q ≤ (2 : ℝ) ^ (2 * Q) := by
    exact_mod_cast
      (Nat.pow_le_pow_right (by norm_num : 0 < 2)
        (by omega : Q ≤ 2 * Q))
  have hnodePos :=
    highBandKernelGridNodeNumerator_pos M j hM hj
  have hnodeUpper :
      highBandKernelGridNodeNumerator M j ≤ 6 * (M : ℤ) := by
    by_cases hcut : 2 * j ≤ M
    · simp [highBandKernelGridNodeNumerator, hcut]
      omega
    · simp [highBandKernelGridNodeNumerator, hcut]
      omega
  have hnodeRealNonneg :
      0 ≤ (highBandKernelGridNodeNumerator M j : ℝ) := by
    exact_mod_cast (le_of_lt hnodePos)
  have hnumBound :
      |(highBandKernelGridNodeNumerator M j : ℝ)| ≤
        (6 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
    calc
      _ = (highBandKernelGridNodeNumerator M j : ℝ) :=
        abs_of_nonneg hnodeRealNonneg
      _ ≤ 6 * (M : ℝ) := by exact_mod_cast hnodeUpper
      _ ≤ 6 * (C : ℝ) * (2 : ℝ) ^ Q :=
        (mul_le_mul_of_nonneg_left hMreal
          (by norm_num : (0 : ℝ) ≤ 6)).trans_eq (by ring)
      _ ≤ 6 * (C : ℝ) * (2 : ℝ) ^ (2 * Q) :=
        mul_le_mul_of_nonneg_left hQtwo (by positivity : (0 : ℝ) ≤ 6 * (C : ℝ))
      _ = (6 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
        push_cast
        ring
  have hdenBaseBound :
      |(highBandKernelGridNodeDenominator M : ℝ)| ≤
        (3 * C : ℕ) * (2 : ℝ) ^ Q := by
    have hdenEq :
        (highBandKernelGridNodeDenominator M : ℝ) =
          3 * (M : ℝ) := by
      simp [highBandKernelGridNodeDenominator]
    rw [hdenEq, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 3 * (M : ℝ))]
    calc
      3 * (M : ℝ) ≤ 3 * (C : ℝ) * (2 : ℝ) ^ Q :=
        (mul_le_mul_of_nonneg_left hMreal
          (by norm_num : (0 : ℝ) ≤ 3)).trans_eq (by ring)
      _ = (3 * C : ℕ) * (2 : ℝ) ^ Q := by
        push_cast
        ring
  have hpow :
      (2 : ℝ) ^ s ≤ (2 : ℝ) ^ Q := by
    exact_mod_cast
      (Nat.pow_le_pow_right (by norm_num : 0 < 2) hs)
  have hdenCast :
      (((highBandKernelGridNodeDenominator M * (2 : ℤ) ^ s : ℤ) : ℝ)) =
        (highBandKernelGridNodeDenominator M : ℝ) *
          (2 : ℝ) ^ s := by
    push_cast
    rfl
  have hdenBound :
      |((highBandKernelGridNodeDenominator M * (2 : ℤ) ^ s : ℤ) : ℝ)| ≤
        (3 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
    rw [hdenCast, abs_mul,
      abs_of_nonneg (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ s)]
    calc
      |(highBandKernelGridNodeDenominator M : ℝ)| *
          (2 : ℝ) ^ s ≤
        ((3 * C : ℕ) * (2 : ℝ) ^ Q) * (2 : ℝ) ^ Q :=
          mul_le_mul hdenBaseBound hpow (by positivity)
            (by positivity)
      _ = (3 * C : ℕ) * (2 : ℝ) ^ (2 * Q) := by
        push_cast
        rw [show 2 * Q = Q + Q by omega]
        ring
  have hmodeBound :
      |((-(2 * X) : ℤ) : ℝ)| ≤
        (1 : ℕ) * (2 : ℝ) ^ (2 * Q) := by
    have hcast : ((2 * X : ℤ) : ℝ) = 2 * (X : ℝ) := by
      push_cast
      ring
    rw [Int.cast_neg, abs_neg, hcast, abs_mul,
      abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
    calc
      2 * |(X : ℝ)| ≤ (2 : ℝ) ^ Q := hX
      _ ≤ (2 : ℝ) ^ (2 * Q) := hQtwo
      _ = (1 : ℕ) * (2 : ℝ) ^ (2 * Q) := by ring
  have hnodeDenPos :
      0 < highBandKernelGridNodeDenominator M := by
    exact highBandKernelGridNodeDenominator_pos M hM
  have hdenPos :
      0 < highBandKernelGridNodeDenominator M * (2 : ℤ) ^ s :=
    mul_pos hnodeDenPos (by positivity)
  exact highBandEtaSpectralRationalPhaseNumeratorRawBitLengths_le
    p0 (2 * Q)
    (highBandKernelGridNodeNumerator M j)
    (highBandKernelGridNodeDenominator M * (2 : ℤ) ^ s)
    (-(2 * X))
    (6 * C) (3 * C) 1
    hp0 hp0Q hnumBound hdenBound hmodeBound hdenPos




/-- Rational phase numerator widths with the Machin precision kept
separate from the magnitudes of the rational data. This sharper scaling is
needed for the actual outer-node schedule: pi is stored at 36 log bits,
while the node and active frequency coordinates are only about 6 log bits. -/
abbrev highBandEtaSpectralRationalPhaseNumeratorRawBitLengthsOfScales
    (p0 Q : ℕ) (num den m : ℤ)
    (Cnum Cden Cm : ℕ) : Prop :=
  highBandEtaSpectralSignedIntegerBitLength (piFx p0) ≤
      p0 + Nat.clog 2 24 + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength m ≤
      Q + Nat.clog 2 Cm + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength num ≤
      Q + Nat.clog 2 Cnum + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength (-(piFx p0) * m) ≤
      p0 + Q + Nat.clog 2 (24 * Cm) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength
      (-(piFx p0) * m * num) ≤
      p0 + 2 * Q + Nat.clog 2 (24 * Cm * Cnum) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength den ≤
      p0 + 2 * Q + Nat.clog 2 Cden + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength
      (2 * (-(piFx p0) * m * num) + den) ≤
      p0 + 2 * Q +
        Nat.clog 2 (2 * (24 * Cm * Cnum) + Cden) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength (2 * den) ≤
      p0 + 2 * Q + Nat.clog 2 (2 * Cden) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength
      (highBandEtaSpectralRationalPhaseNumerator p0 num den m) ≤
      p0 + 2 * Q + Nat.clog 2 (24 * Cm * Cnum + 1) + 1

/-- The complete raw integer ledger for rational phase-numerator
construction, with distinct precision scales for pi and the rational
endpoint/mode inputs. -/
theorem highBandEtaSpectralRationalPhaseNumeratorRawBitLengthsOfScales_le
    (p0 Q : ℕ) (num den m : ℤ)
    (Cnum Cden Cm : ℕ)
    (hp0 : 1 ≤ p0)
    (hnum : |(num : ℝ)| ≤ (Cnum : ℝ) * (2 : ℝ) ^ Q)
    (hdenBound : |(den : ℝ)| ≤ (Cden : ℝ) * (2 : ℝ) ^ Q)
    (hm : |(m : ℝ)| ≤ (Cm : ℝ) * (2 : ℝ) ^ Q)
    (hden : 0 < den) :
    highBandEtaSpectralRationalPhaseNumeratorRawBitLengthsOfScales
      p0 Q num den m Cnum Cden Cm := by
  have hpi := highBandEtaSpectralPiFx_abs_le p0 hp0
  have hfirst :
      |((-(piFx p0) * m : ℤ) : ℝ)| ≤
        (24 * Cm : ℕ) * (2 : ℝ) ^ (p0 + Q) := by
    calc
      _ = |(piFx p0 : ℝ)| * |(m : ℝ)| := by
        rw [Int.cast_mul, Int.cast_neg, abs_mul, abs_neg]
      _ ≤ (24 * (2 : ℝ) ^ p0) *
            ((Cm : ℝ) * (2 : ℝ) ^ Q) :=
        mul_le_mul hpi hm (abs_nonneg _) (by positivity)
      _ = (24 * Cm : ℕ) * (2 : ℝ) ^ (p0 + Q) := by
        push_cast
        ring
  have hsecond :
      |((-(piFx p0) * m * num : ℤ) : ℝ)| ≤
        (24 * Cm * Cnum : ℕ) * (2 : ℝ) ^ (p0 + 2 * Q) := by
    calc
      _ = |((-(piFx p0) * m : ℤ) : ℝ)| * |(num : ℝ)| := by
        rw [Int.cast_mul, abs_mul]
      _ ≤ ((24 * Cm : ℕ) : ℝ) * (2 : ℝ) ^ (p0 + Q) *
            ((Cnum : ℝ) * (2 : ℝ) ^ Q) :=
        mul_le_mul hfirst hnum (abs_nonneg _) (by positivity)
      _ = (24 * Cm * Cnum : ℕ) *
            ((2 : ℝ) ^ (p0 + Q) * (2 : ℝ) ^ Q) := by
        push_cast
        ring
      _ = (24 * Cm * Cnum : ℕ) *
            (2 : ℝ) ^ (p0 + Q + Q) := by
        ring
      _ = (24 * Cm * Cnum : ℕ) *
            (2 : ℝ) ^ (p0 + 2 * Q) := by
        rw [show p0 + 2 * Q = p0 + Q + Q by omega]
  have hdenScale :
      (2 : ℝ) ^ Q ≤ (2 : ℝ) ^ (p0 + 2 * Q) := by
    exact_mod_cast
      (Nat.pow_le_pow_right (by norm_num : 0 < 2)
        (by omega : Q ≤ p0 + 2 * Q))
  have hdenWide :
      |(den : ℝ)| ≤ (Cden : ℝ) * (2 : ℝ) ^ (p0 + 2 * Q) :=
    hdenBound.trans (mul_le_mul_of_nonneg_left hdenScale (by positivity))
  have hraw :=
    highBandEtaSpectralRdivGRawBitLength_bounds
      (-(piFx p0) * m * num) den
      (24 * Cm * Cnum) Cden (p0 + 2 * Q) hsecond hdenWide
  have hdenZ : (1 : ℤ) ≤ den := by omega
  have hdenReal : (1 : ℝ) ≤ (den : ℝ) := by exact_mod_cast hdenZ
  have hround :=
    highBandEtaSpectralRdivGAbs_le
      (-(piFx p0) * m * num) den hden
  have hphaseBound :
      |((highBandEtaSpectralRationalPhaseNumerator
          p0 num den m : ℤ) : ℝ)| ≤
        (24 * Cm * Cnum : ℕ) *
          (2 : ℝ) ^ (p0 + 2 * Q) + 1 := by
    calc
      _ ≤ |((-(piFx p0) * m * num : ℤ) : ℝ)| /
            (den : ℝ) + 1 := by
        simpa [highBandEtaSpectralRationalPhaseNumerator,
          highBandEtaSpectralRationalPhaseNumeratorWithPi] using hround
      _ ≤ |((-(piFx p0) * m * num : ℤ) : ℝ)| + 1 := by
        have hdiv := div_le_self
          (abs_nonneg (((-(piFx p0) * m * num : ℤ) : ℝ))) hdenReal
        linarith
      _ ≤ (24 * Cm * Cnum : ℕ) *
          (2 : ℝ) ^ (p0 + 2 * Q) + 1 := by
        exact (add_le_add_iff_right 1).2 hsecond
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (piFx p0) 24 p0 hpi,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      m Cm Q hm,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      num Cnum Q hnum,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (-(piFx p0) * m) (24 * Cm) (p0 + Q) hfirst,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (-(piFx p0) * m * num) (24 * Cm * Cnum)
      (p0 + 2 * Q) hsecond,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      den Cden (p0 + 2 * Q) hdenWide,
    hraw.1,
    hraw.2,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow_add_one
      (highBandEtaSpectralRationalPhaseNumerator p0 num den m)
      (24 * Cm * Cnum) (p0 + 2 * Q) hphaseBound
  ⟩




/-- The most general raw rational-phase ledger used here: pi, the
endpoint numerator, the phase denominator, and the mode may live at
different binary scales. The only compatibility condition is that the
denominator scale does not exceed the scale of the product being divided. -/
abbrev highBandEtaSpectralRationalPhaseNumeratorRawBitLengthsOfIndependentScales
    (p0 Qnum Qden Qm : ℕ) (num den m : ℤ)
    (Cnum Cden Cm : ℕ) : Prop :=
  highBandEtaSpectralSignedIntegerBitLength (piFx p0) ≤
      p0 + Nat.clog 2 24 + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength m ≤
      Qm + Nat.clog 2 Cm + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength num ≤
      Qnum + Nat.clog 2 Cnum + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength (-(piFx p0) * m) ≤
      p0 + Qm + Nat.clog 2 (24 * Cm) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength
      (-(piFx p0) * m * num) ≤
      p0 + Qm + Qnum + Nat.clog 2 (24 * Cm * Cnum) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength den ≤
      p0 + Qm + Qnum + Nat.clog 2 Cden + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength
      (2 * (-(piFx p0) * m * num) + den) ≤
      p0 + Qm + Qnum +
        Nat.clog 2 (2 * (24 * Cm * Cnum) + Cden) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength (2 * den) ≤
      p0 + Qm + Qnum + Nat.clog 2 (2 * Cden) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength
      (highBandEtaSpectralRationalPhaseNumerator p0 num den m) ≤
      p0 + Qm + Qnum + Nat.clog 2 (24 * Cm * Cnum + 1) + 1

/-- Raw bit lengths of the complete rational phase-numerator construction
when the endpoint numerator, phase denominator, and mode have independent
magnitude scales. -/
theorem highBandEtaSpectralRationalPhaseNumeratorRawBitLengthsOfIndependentScales_le
    (p0 Qnum Qden Qm : ℕ) (num den m : ℤ)
    (Cnum Cden Cm : ℕ)
    (hp0 : 1 ≤ p0)
    (hnum : |(num : ℝ)| ≤ (Cnum : ℝ) * (2 : ℝ) ^ Qnum)
    (hdenBound : |(den : ℝ)| ≤ (Cden : ℝ) * (2 : ℝ) ^ Qden)
    (hm : |(m : ℝ)| ≤ (Cm : ℝ) * (2 : ℝ) ^ Qm)
    (hdenScale : Qden ≤ p0 + Qm + Qnum)
    (hden : 0 < den) :
    highBandEtaSpectralRationalPhaseNumeratorRawBitLengthsOfIndependentScales
      p0 Qnum Qden Qm num den m Cnum Cden Cm := by
  have hpi := highBandEtaSpectralPiFx_abs_le p0 hp0
  have hfirst :
      |((-(piFx p0) * m : ℤ) : ℝ)| ≤
        (24 * Cm : ℕ) * (2 : ℝ) ^ (p0 + Qm) := by
    calc
      _ = |(piFx p0 : ℝ)| * |(m : ℝ)| := by
        rw [Int.cast_mul, Int.cast_neg, abs_mul, abs_neg]
      _ ≤ (24 * (2 : ℝ) ^ p0) *
            ((Cm : ℝ) * (2 : ℝ) ^ Qm) :=
        mul_le_mul hpi hm (abs_nonneg _) (by positivity)
      _ = (24 * Cm : ℕ) * (2 : ℝ) ^ (p0 + Qm) := by
        push_cast
        ring
  have hsecond :
      |((-(piFx p0) * m * num : ℤ) : ℝ)| ≤
        (24 * Cm * Cnum : ℕ) *
          (2 : ℝ) ^ (p0 + Qm + Qnum) := by
    calc
      _ = |((-(piFx p0) * m : ℤ) : ℝ)| * |(num : ℝ)| := by
        rw [Int.cast_mul, abs_mul]
      _ ≤ ((24 * Cm : ℕ) : ℝ) * (2 : ℝ) ^ (p0 + Qm) *
            ((Cnum : ℝ) * (2 : ℝ) ^ Qnum) :=
        mul_le_mul hfirst hnum (abs_nonneg _) (by positivity)
      _ = (24 * Cm * Cnum : ℕ) *
            ((2 : ℝ) ^ (p0 + Qm) * (2 : ℝ) ^ Qnum) := by
        push_cast
        ring
      _ = (24 * Cm * Cnum : ℕ) *
            (2 : ℝ) ^ (p0 + Qm + Qnum) := by
        ring
  let P : ℕ := p0 + Qm + Qnum
  have hdenScalePow :
      (2 : ℝ) ^ Qden ≤ (2 : ℝ) ^ P := by
    exact_mod_cast
      (Nat.pow_le_pow_right (by norm_num : 0 < 2) hdenScale)
  have hdenWide :
      |(den : ℝ)| ≤ (Cden : ℝ) * (2 : ℝ) ^ P :=
    hdenBound.trans (mul_le_mul_of_nonneg_left hdenScalePow (by positivity))
  have hraw :=
    highBandEtaSpectralRdivGRawBitLength_bounds
      (-(piFx p0) * m * num) den
      (24 * Cm * Cnum) Cden P hsecond hdenWide
  have hdenZ : (1 : ℤ) ≤ den := by omega
  have hdenReal : (1 : ℝ) ≤ (den : ℝ) := by exact_mod_cast hdenZ
  have hround :=
    highBandEtaSpectralRdivGAbs_le
      (-(piFx p0) * m * num) den hden
  have hphaseBound :
      |((highBandEtaSpectralRationalPhaseNumerator
          p0 num den m : ℤ) : ℝ)| ≤
        (24 * Cm * Cnum : ℕ) * (2 : ℝ) ^ P + 1 := by
    calc
      _ ≤ |((-(piFx p0) * m * num : ℤ) : ℝ)| /
            (den : ℝ) + 1 := by
        simpa [highBandEtaSpectralRationalPhaseNumerator,
          highBandEtaSpectralRationalPhaseNumeratorWithPi] using hround
      _ ≤ |((-(piFx p0) * m * num : ℤ) : ℝ)| + 1 := by
        have hdiv := div_le_self
          (abs_nonneg (((-(piFx p0) * m * num : ℤ) : ℝ))) hdenReal
        linarith
      _ ≤ (24 * Cm * Cnum : ℕ) * (2 : ℝ) ^ P + 1 := by
        exact (add_le_add_iff_right 1).2 hsecond
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (piFx p0) 24 p0 hpi,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      m Cm Qm hm,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      num Cnum Qnum hnum,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (-(piFx p0) * m) (24 * Cm) (p0 + Qm) hfirst,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (-(piFx p0) * m * num) (24 * Cm * Cnum) P hsecond,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      den Cden P hdenWide,
    hraw.1,
    hraw.2,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow_add_one
      (highBandEtaSpectralRationalPhaseNumerator p0 num den m)
      (24 * Cm * Cnum) P hphaseBound
  ⟩




/-- Raw rational-phase numerator ledger for the concrete trapezoid nodes,
with the grid numerator, dyadic denominator, and signed frequency kept at
their natural separate scales. The integer node numerator is at most 6M,
the unscaled denominator is exactly 3M, and multiplying the latter by 2^s
adds s bits. -/
theorem highBandEtaSpectralKernelNodePhaseNumeratorRawBitLengthsOfIndependentScales_le
    (p0 Qnum Qm s M j : ℕ) (X : ℤ) (C : ℕ)
    (hp0 : 1 ≤ p0)
    (hM : 0 < M) (hj : j < M)
    (hMbound : M ≤ C * 2 ^ Qnum)
    (hX : 2 * |(X : ℝ)| ≤ (2 : ℝ) ^ Qm)
    (hdenScale : Qnum + s ≤ p0 + Qm + Qnum) :
    highBandEtaSpectralRationalPhaseNumeratorRawBitLengthsOfIndependentScales
      p0 Qnum (Qnum + s) Qm
      (highBandKernelGridNodeNumerator M j)
      (highBandKernelGridNodeDenominator M * (2 : ℤ) ^ s)
      (-(2 * X))
      (6 * C) (3 * C) 1 := by
  have hMreal : (M : ℝ) ≤ (C : ℝ) * (2 : ℝ) ^ Qnum := by
    exact_mod_cast hMbound
  have hnodePos :=
    highBandKernelGridNodeNumerator_pos M j hM hj
  have hnodeUpper :
      highBandKernelGridNodeNumerator M j ≤ 6 * (M : ℤ) := by
    by_cases hcut : 2 * j ≤ M
    · simp [highBandKernelGridNodeNumerator, hcut]
      omega
    · simp [highBandKernelGridNodeNumerator, hcut]
      omega
  have hnodeRealNonneg :
      0 ≤ (highBandKernelGridNodeNumerator M j : ℝ) := by
    exact_mod_cast (le_of_lt hnodePos)
  have hnumBound :
      |(highBandKernelGridNodeNumerator M j : ℝ)| ≤
        (6 * C : ℕ) * (2 : ℝ) ^ Qnum := by
    calc
      _ = (highBandKernelGridNodeNumerator M j : ℝ) :=
        abs_of_nonneg hnodeRealNonneg
      _ ≤ 6 * (M : ℝ) := by exact_mod_cast hnodeUpper
      _ ≤ 6 * (C : ℝ) * (2 : ℝ) ^ Qnum :=
        (mul_le_mul_of_nonneg_left hMreal
          (by norm_num : (0 : ℝ) ≤ 6)).trans_eq (by ring)
      _ = (6 * C : ℕ) * (2 : ℝ) ^ Qnum := by
        push_cast
        ring
  have hdenEq :
      (highBandKernelGridNodeDenominator M : ℝ) =
        3 * (M : ℝ) := by
    simp [highBandKernelGridNodeDenominator]
  have hdenBaseBound :
      |(highBandKernelGridNodeDenominator M : ℝ)| ≤
        (3 * C : ℕ) * (2 : ℝ) ^ Qnum := by
    rw [hdenEq, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 3 * (M : ℝ))]
    calc
      3 * (M : ℝ) ≤ 3 * (C : ℝ) * (2 : ℝ) ^ Qnum :=
        (mul_le_mul_of_nonneg_left hMreal
          (by norm_num : (0 : ℝ) ≤ 3)).trans_eq (by ring)
      _ = (3 * C : ℕ) * (2 : ℝ) ^ Qnum := by
        push_cast
        ring
  have hdenCast :
      (((highBandKernelGridNodeDenominator M * (2 : ℤ) ^ s : ℤ) : ℝ)) =
        (highBandKernelGridNodeDenominator M : ℝ) *
          (2 : ℝ) ^ s := by
    push_cast
    rfl
  have hdenBound :
      |((highBandKernelGridNodeDenominator M * (2 : ℤ) ^ s : ℤ) : ℝ)| ≤
        (3 * C : ℕ) * (2 : ℝ) ^ (Qnum + s) := by
    rw [hdenCast, abs_mul,
      abs_of_nonneg (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ s)]
    calc
      |(highBandKernelGridNodeDenominator M : ℝ)| *
          (2 : ℝ) ^ s ≤
        ((3 * C : ℕ) * (2 : ℝ) ^ Qnum) * (2 : ℝ) ^ s :=
          mul_le_mul_of_nonneg_right hdenBaseBound (by positivity)
      _ = (3 * C : ℕ) * (2 : ℝ) ^ (Qnum + s) := by
        push_cast
        ring
  have hmodeBound :
      |((-(2 * X) : ℤ) : ℝ)| ≤
        (1 : ℕ) * (2 : ℝ) ^ Qm := by
    have hcast : ((2 * X : ℤ) : ℝ) = 2 * (X : ℝ) := by
      push_cast
      ring
    rw [Int.cast_neg, abs_neg, hcast, abs_mul,
      abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
    calc
      2 * |(X : ℝ)| ≤ (2 : ℝ) ^ Qm := hX
      _ = (1 : ℕ) * (2 : ℝ) ^ Qm := by ring
  have hnodeDenPos :
      0 < highBandKernelGridNodeDenominator M :=
    highBandKernelGridNodeDenominator_pos M hM
  have hdenPos :
      0 < highBandKernelGridNodeDenominator M * (2 : ℤ) ^ s :=
    mul_pos hnodeDenPos (by positivity)
  exact highBandEtaSpectralRationalPhaseNumeratorRawBitLengthsOfIndependentScales_le
    p0 Qnum (Qnum + s) Qm
    (highBandKernelGridNodeNumerator M j)
    (highBandKernelGridNodeDenominator M * (2 : ℤ) ^ s)
    (-(2 * X))
    (6 * C) (3 * C) 1
    hp0 hnumBound hdenBound hmodeBound hdenScale hdenPos




/-- The s-th word in the outer repeated-squaring chain for a rational
endpoint phase. -/
noncomputable def highBandEtaSpectralRationalPhaseSquarePrefix
    (p0 k : ℕ) (num den m : ℤ) (s : ℕ) : GFx :=
  GFx.squareN (p0 + k + 2) s
    (GFx.expIwide (p0 + k)
      (highBandEtaSpectralRationalPhaseNumerator p0 num den m))

/-- Every prefix of a rational endpoint phase's range-squaring chain has
O(2^q) coordinates. The angle numerator is controlled by the rational
phase-angle error, and the same repeated-squaring recurrence as the DFT
characters controls all intermediate words. -/
theorem highBandEtaSpectralRationalPhasePrefixCoordinateMagnitude_le
    (p0 k : ℕ) (num den m : ℤ)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hRange : 16 * |(m : ℝ)| ≤ (2 : ℝ) ^ (k + 1))
    (hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k)
    (hRepeated :
      GFx.realExpSquareError (p0 + k + 2)
        ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
          2 ^ (p0 + k + 2)) k ≤ 1)
    (s : ℕ) (hs : s ≤ k) :
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralRationalPhaseSquarePrefix
          p0 k num den m s) ≤
      2 * (2 : ℝ) ^ (p0 + k + 2) := by
  let q : ℕ := p0 + k + 2
  let T : ℤ := highBandEtaSpectralRationalPhaseNumerator p0 num den m
  let e : ℝ := (18 * ((q : ℝ) + 4) + 4) / 2 ^ q
  let θ : ℝ := -Real.pi * (m : ℝ) * ((num : ℝ) / (den : ℝ))
  have hAngle :=
    highBandEtaSpectralRationalPhaseNumerator_angle_error
      p0 num den m hden hx
  have htheta : |θ| ≤ (2 : ℝ) ^ (k + 1) := by
    dsimp [θ]
    rw [abs_mul, abs_mul, abs_neg,
      abs_of_pos Real.pi_pos]
    have hpi4 : Real.pi ≤ 4 := Real.pi_lt_four.le
    have hpim : Real.pi * |(m : ℝ)| ≤ 4 * |(m : ℝ)| :=
      mul_le_mul_of_nonneg_right hpi4 (abs_nonneg _)
    calc
      Real.pi * |(m : ℝ)| *
          |(num : ℝ) / (den : ℝ)|
        ≤ 4 * |(m : ℝ)| * 1 :=
          mul_le_mul hpim hx (by positivity) (by positivity)
      _ ≤ 16 * |(m : ℝ)| := by
        have := abs_nonneg (m : ℝ)
        linarith
      _ ≤ (2 : ℝ) ^ (k + 1) := hRange
  have htriangle :
      |(T : ℝ) / 2 ^ p0| ≤
        |(T : ℝ) / 2 ^ p0 - θ| + |θ| := by
    have h := abs_sub_abs_le_abs_sub
      ((T : ℝ) / 2 ^ p0) θ
    linarith
  have hTscaled :
      |(T : ℝ) / 2 ^ p0| ≤
        (2 : ℝ) ^ (k + 1) + 1 := by
    have hAngleBound : |(T : ℝ) / 2 ^ p0 - θ| ≤ 1 :=
      hAngle.trans hAngleSmall
    linarith
  have hpow : (2 : ℝ) ^ (k + 1) + 1 ≤
      4 * (2 : ℝ) ^ k := by
    have hk : 1 ≤ (2 : ℝ) ^ k :=
      one_le_pow₀ (by norm_num)
    rw [pow_succ]
    linarith
  have hTfinal : |(T : ℝ) / 2 ^ p0| ≤
      4 * (2 : ℝ) ^ k :=
    hTscaled.trans hpow
  have hp0pos : 0 < (2 : ℝ) ^ p0 := by positivity
  have hTbound :
      |(T : ℝ)| ≤ 4 * (2 : ℝ) ^ (p0 + k) := by
    have hTbound' :
        |(T : ℝ)| ≤
          (4 * (2 : ℝ) ^ k) * (2 : ℝ) ^ p0 := by
      rw [abs_div, abs_of_pos hp0pos] at hTfinal
      exact (div_le_iff₀ hp0pos).mp hTfinal
    calc
      |(T : ℝ)| ≤
          (4 * (2 : ℝ) ^ k) * (2 : ℝ) ^ p0 := hTbound'
      _ = 4 * (2 : ℝ) ^ (p0 + k) := by
        rw [pow_add]
        ring
  have hq : q = p0 + k + 2 := rfl
  have hbase :=
    GFx.expIwide_error (p0 + k) hp0 T hTbound
  have hw : ‖Complex.exp
      (Complex.I * (((T : ℝ) / (2 : ℝ) ^ (p0 + k) : ℝ) : ℂ))‖ = 1 :=
    GFx.norm_exp_I_mul _
  let w : ℂ :=
    Complex.exp
      (Complex.I * (((T : ℝ) / (2 : ℝ) ^ (p0 + k) : ℝ) : ℂ))
  have hbase' :
      ‖GFx.val q (GFx.expIwide (p0 + k) T) - w‖ ≤ e := by
    simpa [q, e, w] using hbase
  have he : 0 ≤ e := by
    dsimp [e]
    positivity
  have hmono :=
    highBandEtaSpectralRealExpSquareError_le_of_prefix
      q e he s k hs
  have hEs :
      GFx.realExpSquareError q e s ≤ 1 :=
    hmono.trans (by simpa [q, e] using hRepeated)
  have hsquare :=
    GFx.squareN_error q s (GFx.expIwide (p0 + k) T)
      w e hw.le he hbase'
  have hwpow : ‖w ^ (2 ^ s)‖ ≤ 1 := by
    rw [norm_pow]
    exact pow_le_one₀ (norm_nonneg _) (by rw [hw])
  have hnorm :
      ‖GFx.val q
          (GFx.squareN q s (GFx.expIwide (p0 + k) T))‖ ≤ 2 := by
    calc
      _ = ‖w ^ (2 ^ s) +
          (GFx.val q
            (GFx.squareN q s (GFx.expIwide (p0 + k) T)) -
            w ^ (2 ^ s))‖ := by congr 1; ring
      _ ≤ ‖w ^ (2 ^ s)‖ +
          ‖GFx.val q
            (GFx.squareN q s (GFx.expIwide (p0 + k) T)) -
            w ^ (2 ^ s)‖ := norm_add_le _ _
      _ ≤ 1 + GFx.realExpSquareError q e s :=
        add_le_add hwpow hsquare
      _ ≤ 2 := by linarith
  simpa [highBandEtaSpectralRationalPhaseSquarePrefix, q, T] using
    highBandEtaSpectralCoordinateMagnitude_le_of_val_norm
      q (GFx.squareN q s (GFx.expIwide (p0 + k) T)) 2 hnorm

/-- All rounded multiplications in the outer rational-phase squaring
chain have raw integer-temporary width certificates. -/
theorem highBandEtaSpectralRationalPhaseOuterSquareRawBitLengths_le
    (p0 k : ℕ) (num den m : ℤ)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hRange : 16 * |(m : ℝ)| ≤ (2 : ℝ) ^ (k + 1))
    (hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k)
    (hRepeated :
      GFx.realExpSquareError (p0 + k + 2)
        ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
          2 ^ (p0 + k + 2)) k ≤ 1) :
    ∀ s, s < k →
      highBandEtaSpectralMulRRawBitLengths
        (p0 + k + 2)
        (highBandEtaSpectralRationalPhaseSquarePrefix
          p0 k num den m s)
        (highBandEtaSpectralRationalPhaseSquarePrefix
          p0 k num den m s) 2 2 ∧
      highBandEtaSpectralMulRCoordinateBitLengths
        (p0 + k + 2)
        (highBandEtaSpectralRationalPhaseSquarePrefix
          p0 k num den m s)
        (highBandEtaSpectralRationalPhaseSquarePrefix
          p0 k num den m s) 2 2 := by
  intro s hs
  have hmag :=
    highBandEtaSpectralRationalPhasePrefixCoordinateMagnitude_le
      p0 k num den m hden hx hRange hAngleSmall hp0 hRepeated
      s (by omega)
  exact ⟨
    highBandEtaSpectralMulRRawBitLengths_le
      (p0 + k + 2)
      (highBandEtaSpectralRationalPhaseSquarePrefix
        p0 k num den m s)
      (highBandEtaSpectralRationalPhaseSquarePrefix
        p0 k num den m s) 2 2 hmag hmag,
    highBandEtaSpectralMulRCoordinateBitLengths_le
      (p0 + k + 2)
      (highBandEtaSpectralRationalPhaseSquarePrefix
        p0 k num den m s)
      (highBandEtaSpectralRationalPhaseSquarePrefix
        p0 k num den m s) 2 2 hmag hmag
  ⟩




/-- The rational phase numerator is small enough for the scheduled
range-reduced exponential whenever the exact endpoint lies in [-1,1] and
the rational division angle error is at most one. -/
theorem highBandEtaSpectralRationalPhaseNumerator_abs_le_of_angle_contract
    (p0 k : ℕ) (num den m : ℤ)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hRange : 16 * |(m : ℝ)| ≤ (2 : ℝ) ^ (k + 1))
    (hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1) :
    |((highBandEtaSpectralRationalPhaseNumerator
        p0 num den m : ℤ) : ℝ)| ≤
      4 * (2 : ℝ) ^ (p0 + k) := by
  let T : ℤ := highBandEtaSpectralRationalPhaseNumerator p0 num den m
  let θ : ℝ := -Real.pi * (m : ℝ) * ((num : ℝ) / (den : ℝ))
  have hAngle :=
    highBandEtaSpectralRationalPhaseNumerator_angle_error
      p0 num den m hden hx
  have htheta : |θ| ≤ (2 : ℝ) ^ (k + 1) := by
    dsimp [θ]
    rw [abs_mul, abs_mul, abs_neg,
      abs_of_pos Real.pi_pos]
    have hpi4 : Real.pi ≤ 4 := Real.pi_lt_four.le
    have hpim : Real.pi * |(m : ℝ)| ≤ 4 * |(m : ℝ)| :=
      mul_le_mul_of_nonneg_right hpi4 (abs_nonneg _)
    calc
      Real.pi * |(m : ℝ)| *
          |(num : ℝ) / (den : ℝ)|
        ≤ 4 * |(m : ℝ)| * 1 :=
          mul_le_mul hpim hx (by positivity) (by positivity)
      _ ≤ 16 * |(m : ℝ)| := by
        have := abs_nonneg (m : ℝ)
        linarith
      _ ≤ (2 : ℝ) ^ (k + 1) := hRange
  have htriangle :
      |(T : ℝ) / 2 ^ p0| ≤
        |(T : ℝ) / 2 ^ p0 - θ| + |θ| := by
    have h := abs_sub_abs_le_abs_sub
      ((T : ℝ) / 2 ^ p0) θ
    linarith
  have hTscaled :
      |(T : ℝ) / 2 ^ p0| ≤
        (2 : ℝ) ^ (k + 1) + 1 := by
    have hAngleBound : |(T : ℝ) / 2 ^ p0 - θ| ≤ 1 :=
      hAngle.trans hAngleSmall
    linarith
  have hpow : (2 : ℝ) ^ (k + 1) + 1 ≤
      4 * (2 : ℝ) ^ k := by
    have hk : 1 ≤ (2 : ℝ) ^ k :=
      one_le_pow₀ (by norm_num)
    rw [pow_succ]
    linarith
  have hTfinal :
      |(T : ℝ) / 2 ^ p0| ≤ 4 * (2 : ℝ) ^ k :=
    hTscaled.trans hpow
  have hp0pos : 0 < (2 : ℝ) ^ p0 := by positivity
  have hTbound :
      |(T : ℝ)| ≤
        (4 * (2 : ℝ) ^ k) * (2 : ℝ) ^ p0 := by
    rw [abs_div, abs_of_pos hp0pos] at hTfinal
    exact (div_le_iff₀ hp0pos).mp hTfinal
  calc
    |((highBandEtaSpectralRationalPhaseNumerator
        p0 num den m : ℤ) : ℝ)|
      = |(T : ℝ)| := by simp [T]
    _ ≤ (4 * (2 : ℝ) ^ k) * (2 : ℝ) ^ p0 := hTbound
    _ = 4 * (2 : ℝ) ^ (p0 + k) := by
      rw [pow_add]
      ring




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

theorem highBandEtaSpectralDimensionConstant_ge :
    257 ≤ highBandEtaSpectralDimensionConstant :=
  le_trans (le_max_right _ _) (le_max_right _ _)

/-- Complete raw-arithmetic ledger for a scheduled rational endpoint
phase in the primitive evaluator. The endpoint numerator and denominator
have the natural node scale, while the signed Fourier mode has the
primitive-cutoff scale. The proposition includes every integer stage from
Machin pi and rdivG through Taylor/Horner evaluation and all squarings. -/
abbrev highBandEtaSpectralPrimitiveEndpointPhaseFullRawBitLengths
    (N : ℕ) (num den m : ℤ) : Prop :=
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let q := highBandEtaSpectralOutputBits N
  let Q := 6 * highBandEtaSpectralLogBits N + 5
  let S := highBandEtaSpectralLogBits N + 1
  let T := highBandEtaSpectralRationalPhaseNumerator p0 num den m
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
      2 * (2 : ℝ) ^ q


end ThreeTen
end DirichletDivisor
