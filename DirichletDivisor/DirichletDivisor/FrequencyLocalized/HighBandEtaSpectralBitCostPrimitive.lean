module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostDFT

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

abbrev highBandEtaSpectralTwoMulRawBitLengths
    (q : ℕ) (a b c : GFx) (A B C : ℕ) : Prop :=
  (highBandEtaSpectralMulRRawBitLengths q a b A B ∧
      highBandEtaSpectralMulRCoordinateBitLengths q a b A B) ∧
    (highBandEtaSpectralMulRRawBitLengths q (GFx.mulR q a b) c
        (2 * A * B + 1) C ∧
      highBandEtaSpectralMulRCoordinateBitLengths q (GFx.mulR q a b) c
        (2 * A * B + 1) C)

/-- Complete bit-level accounting for two sequential rounded
Gaussian products. The intermediate coordinate envelope is propagated using
the exact 2AB+1 bound, so the second multiplication is not charged against
an unproved temporary-width parameter. -/
theorem highBandEtaSpectralTwoMulRawBitLengths_le
    (q : ℕ) (a b c : GFx) (A B C : ℕ)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤
      (A : ℝ) * (2 : ℝ) ^ q)
    (hb : highBandEtaSpectralCoordinateMagnitude b ≤
      (B : ℝ) * (2 : ℝ) ^ q)
    (hc : highBandEtaSpectralCoordinateMagnitude c ≤
      (C : ℝ) * (2 : ℝ) ^ q) :
    highBandEtaSpectralTwoMulRawBitLengths q a b c A B C := by
  have hfirst :=
    highBandEtaSpectralCoordinateMagnitude_mulR_le
      q a b (A : ℝ) (B : ℝ) (by positivity) (by positivity) ha hb
  have hscale : 1 ≤ (2 : ℝ) ^ q :=
    one_le_pow₀ (by norm_num)
  have hfirstMag :
      highBandEtaSpectralCoordinateMagnitude (GFx.mulR q a b) ≤
        (2 * A * B + 1 : ℕ) * (2 : ℝ) ^ q := by
    calc
      _ ≤ 2 * (A : ℝ) * (B : ℝ) * (2 : ℝ) ^ q + 1 := hfirst
      _ ≤ 2 * (A : ℝ) * (B : ℝ) * (2 : ℝ) ^ q +
            (2 : ℝ) ^ q := by nlinarith [hscale]
      _ = (2 * A * B + 1 : ℕ) * (2 : ℝ) ^ q := by
        push_cast
        ring
  exact ⟨
    ⟨
      highBandEtaSpectralMulRRawBitLengths_le q a b A B ha hb,
      highBandEtaSpectralMulRCoordinateBitLengths_le q a b A B ha hb
    ⟩,
    ⟨
      highBandEtaSpectralMulRRawBitLengths_le
        q (GFx.mulR q a b) c (2 * A * B + 1) C hfirstMag hc,
      highBandEtaSpectralMulRCoordinateBitLengths_le
        q (GFx.mulR q a b) c (2 * A * B + 1) C hfirstMag hc
    ⟩
  ⟩

/-- An endpoint-to-anchor phase difference is bounded by the sum of the
two rational-phase coordinate bounds. -/
theorem highBandEtaSpectralRationalPhaseDifference_coordinateMagnitude_le_of_schedule
    (N : ℕ) (num den : ℤ) (m : ℤ)
    (hN : 8 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hmode :
      |(m : ℝ)| ≤ (highBandEtaSpectralPrimitiveCutoff N : ℝ)) :
    highBandEtaSpectralCoordinateMagnitude
        (GFx.sub
          (highBandEtaSpectralRationalPhase
            (highBandEtaSpectralPiBits N)
            (highBandEtaSpectralRangeBits N) num den m)
          (highBandEtaSpectralRationalPhase
            (highBandEtaSpectralPiBits N)
            (highBandEtaSpectralRangeBits N) (-den) den m)) ≤
      4 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  have hX :=
    highBandEtaSpectralRationalPhase_coordinateMagnitude_le_of_schedule
      N num den m hN hTarget hden hx hmode
  have hStart :=
    highBandEtaSpectralRationalPhase_coordinateMagnitude_le_of_schedule
      N (-den) den m hN hTarget hden (by
        have hd : (0 : ℝ) < (den : ℝ) := by exact_mod_cast hden
        push_cast
        simp [abs_div, abs_of_pos hd, hd.ne']) hmode
  have hsum :=
    highBandEtaSpectralCoordinateMagnitude_sub_le
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) num den m)
      (highBandEtaSpectralRationalPhase
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) (-den) den m)
      (2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N)
      (2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N)
      hX hStart
  linarith [hsum]

/-- The positive integration scalar has O(2^q) integer coordinates.
Its exact complex value has norm at most one, and its scheduled arithmetic
error is at most one. -/
theorem highBandEtaSpectralPositiveModeScalar_coordinateMagnitude_le_of_schedule
    (N m : ℕ) (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hm : 0 < m)
    (hmode : (m : ℝ) ≤
      (highBandEtaSpectralPrimitiveCutoff N : ℝ)) :
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralPositiveModeScalar
          (highBandEtaSpectralOutputBits N) m) ≤
      2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  let q := highBandEtaSpectralOutputBits N
  have hscalarL :=
    highBandEtaSpectralModeScalarError_le N hN hTarget
  have hscalar :
      highBandEtaSpectralModeScalarError q m ≤
        2 / (2 : ℝ) ^
          (9 * highBandEtaSpectralLogBits N) := by
    unfold highBandEtaSpectralModeScalarError at hscalarL ⊢
    have hm' : (m : ℝ) ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) := hmode
    have hfactor :
        0 ≤ 20 * ((q : ℝ) + 1) / (2 : ℝ) ^ q := by
      positivity
    have hmul := mul_le_mul_of_nonneg_right hm' hfactor
    exact add_le_add le_rfl hmul |>.trans (by simpa [q] using hscalarL)
  have hscalarOne :
      highBandEtaSpectralModeScalarError q m ≤ 1 := by
    have hpow :
        1 ≤ (2 : ℝ) ^
          (9 * highBandEtaSpectralLogBits N) :=
      one_le_pow₀ (by norm_num)
    have hone :
        2 / (2 : ℝ) ^
          (9 * highBandEtaSpectralLogBits N) ≤ 1 := by
      apply (div_le_one (by positivity)).2
      have hl := highBandEtaSpectralLogBits_ge_ten N hN
      have h2 : (2 : ℝ) ^ 1 ≤ (2 : ℝ) ^ (9 * highBandEtaSpectralLogBits N) :=
        pow_le_pow_right₀ (by norm_num) (by omega)
      linarith [pow_one (2 : ℝ)]
    exact hscalar.trans hone
  have htargetNorm :
      ‖(-Complex.I *
        (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖ ≤ 1 := by
    rw [norm_mul, norm_neg, Complex.norm_I, one_mul]
    have hmR : 1 ≤ (m : ℝ) := by
      exact_mod_cast (show 1 ≤ m by omega)
    have hpi : 1 ≤ Real.pi := by linarith [Real.pi_gt_three]
    have hden : 1 ≤ Real.pi * (m : ℝ) :=
      by nlinarith [hpi, hmR]
    have hinv :
        |(Real.pi * (m : ℝ))⁻¹| ≤ 1 := by
      rw [abs_of_pos (inv_pos.mpr (mul_pos Real.pi_pos (by positivity)))]
      exact (inv_le_one₀ (by positivity)).2 hden
    rw [Complex.norm_real, Real.norm_eq_abs]
    exact hinv
  have herror :=
    highBandEtaSpectralPositiveModeScalar_error
      q m (by dsimp [q, highBandEtaSpectralOutputBits,
        highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits]; omega) hm
  have hnorm :
      ‖GFx.val q (highBandEtaSpectralPositiveModeScalar q m)‖ ≤ 2 := by
    calc
      _ = ‖(-Complex.I *
          (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)) +
          (GFx.val q (highBandEtaSpectralPositiveModeScalar q m) -
            (-Complex.I *
              (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)))‖ := by
                congr 1
                ring
      _ ≤ ‖(-Complex.I *
            (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖ +
          ‖GFx.val q (highBandEtaSpectralPositiveModeScalar q m) -
            (-Complex.I *
              (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖ := norm_add_le _ _
      _ ≤ 1 + highBandEtaSpectralModeScalarError q m :=
        add_le_add htargetNorm (by simpa [q,
          highBandEtaSpectralModeScalarError] using herror)
      _ ≤ 2 := by linarith
  have hwidth :=
    highBandEtaSpectralCoordinateMagnitude_le_of_val_norm
      q (highBandEtaSpectralPositiveModeScalar q m) 2 hnorm
  simpa [q] using hwidth

/-- The negative integration scalar has the same fixed-point coordinate
bound, with the conjugate imaginary sign. -/
theorem highBandEtaSpectralNegativeModeScalar_coordinateMagnitude_le_of_schedule
    (N m : ℕ) (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hm : 0 < m)
    (hmode : (m : ℝ) ≤
      (highBandEtaSpectralPrimitiveCutoff N : ℝ)) :
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralNegativeModeScalar
          (highBandEtaSpectralOutputBits N) m) ≤
      2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  let q := highBandEtaSpectralOutputBits N
  have hscalarL :=
    highBandEtaSpectralModeScalarError_le N hN hTarget
  have hscalar :
      highBandEtaSpectralModeScalarError q m ≤
        2 / (2 : ℝ) ^
          (9 * highBandEtaSpectralLogBits N) := by
    unfold highBandEtaSpectralModeScalarError at hscalarL ⊢
    have hfactor :
        0 ≤ 20 * ((q : ℝ) + 1) / (2 : ℝ) ^ q := by
      positivity
    have hmul := mul_le_mul_of_nonneg_right hmode hfactor
    exact (add_le_add le_rfl hmul).trans (by simpa [q] using hscalarL)
  have hscalarOne :
      highBandEtaSpectralModeScalarError q m ≤ 1 := by
    have hpow :
        1 ≤ (2 : ℝ) ^
          (9 * highBandEtaSpectralLogBits N) :=
      one_le_pow₀ (by norm_num)
    have hone :
        2 / (2 : ℝ) ^
          (9 * highBandEtaSpectralLogBits N) ≤ 1 := by
      apply (div_le_one (by positivity)).2
      have hl := highBandEtaSpectralLogBits_ge_ten N hN
      have h2 : (2 : ℝ) ^ 1 ≤ (2 : ℝ) ^ (9 * highBandEtaSpectralLogBits N) :=
        pow_le_pow_right₀ (by norm_num) (by omega)
      linarith [pow_one (2 : ℝ)]
    exact hscalar.trans hone
  have htargetNorm :
      ‖(Complex.I *
        (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖ ≤ 1 := by
    rw [norm_mul, Complex.norm_I, one_mul]
    have hmR : 1 ≤ (m : ℝ) := by
      exact_mod_cast (show 1 ≤ m by omega)
    have hpi : 1 ≤ Real.pi := by linarith [Real.pi_gt_three]
    have hden : 1 ≤ Real.pi * (m : ℝ) :=
      by nlinarith [hpi, hmR]
    have hinv :
        |(Real.pi * (m : ℝ))⁻¹| ≤ 1 := by
      rw [abs_of_pos (inv_pos.mpr (mul_pos Real.pi_pos (by positivity)))]
      exact (inv_le_one₀ (by positivity)).2 hden
    rw [Complex.norm_real, Real.norm_eq_abs]
    exact hinv
  have herror :=
    highBandEtaSpectralNegativeModeScalar_error
      q m (by dsimp [q, highBandEtaSpectralOutputBits,
        highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits]; omega) hm
  have hnorm :
      ‖GFx.val q (highBandEtaSpectralNegativeModeScalar q m)‖ ≤ 2 := by
    calc
      _ = ‖(Complex.I *
          (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)) +
          (GFx.val q (highBandEtaSpectralNegativeModeScalar q m) -
            (Complex.I *
              (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)))‖ := by
                congr 1
                ring
      _ ≤ ‖(Complex.I *
            (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖ +
          ‖GFx.val q (highBandEtaSpectralNegativeModeScalar q m) -
            (Complex.I *
              (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖ := norm_add_le _ _
      _ ≤ 1 + highBandEtaSpectralModeScalarError q m :=
        add_le_add htargetNorm (by simpa [q,
          highBandEtaSpectralModeScalarError] using herror)
      _ ≤ 2 := by linarith
  have hwidth :=
    highBandEtaSpectralCoordinateMagnitude_le_of_val_norm
      q (highBandEtaSpectralNegativeModeScalar q m) 2 hnorm
  simpa [q] using hwidth

/-- Full raw-integer ledger for GFx.recip on a real-axis input.
The denominator is the exact square of the real coordinate, while the
imaginary-coordinate division has zero numerator. All scale, product, and
rounded-division temporaries are explicitly bounded. -/
theorem highBandEtaSpectralRealAxisRecipRawBitLengths_le
    (q : ℕ) (a : GFx) (A : ℕ)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤
      (A : ℝ) * (2 : ℝ) ^ q)
    (him : a.im = 0) :
    highBandEtaSpectralSignedIntegerBitLength ((2 : ℤ) ^ q) ≤ q + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        ((2 : ℤ) ^ q * (2 : ℤ) ^ q) ≤ 2 * q + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (a.re * ((2 : ℤ) ^ q * (2 : ℤ) ^ q)) ≤
          3 * q + Nat.clog 2 A + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (a.re * a.re) ≤
        2 * q + Nat.clog 2 (A * A) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * (a.re * ((2 : ℤ) ^ q * (2 : ℤ) ^ q)) +
          (a.re * a.re + a.im * a.im)) ≤
          3 * q + Nat.clog 2 (2 * A + A * A) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * (a.re * a.re + a.im * a.im)) ≤
          3 * q + Nat.clog 2 (2 * (A * A)) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * (-(a.im * ((2 : ℤ) ^ q * 2 ^ q))) +
          (a.re * a.re + a.im * a.im)) ≤
          3 * q + Nat.clog 2 (A * A) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * (a.re * a.re + a.im * a.im)) ≤
          3 * q + Nat.clog 2 (2 * (A * A)) + 1 := by
  let scale : ℤ := (2 : ℤ) ^ q * (2 : ℤ) ^ q
  have hAre :=
    highBandEtaSpectralCoordinateMagnitude_re_le a
      ((A : ℝ) * (2 : ℝ) ^ q) ha
  have hscaleCast :
      (scale : ℝ) = (2 : ℝ) ^ (2 * q) := by
    dsimp [scale]
    push_cast
    rw [show 2 * q = q + q by omega, ← pow_add]
  have hscaleAbs : |(scale : ℝ)| = (2 : ℝ) ^ (2 * q) := by
    rw [hscaleCast, abs_of_nonneg (by positivity)]
  have hnumRe :
      |((a.re * scale : ℤ) : ℝ)| ≤
        (A : ℝ) * (2 : ℝ) ^ (3 * q) := by
    calc
      _ = |(a.re : ℝ)| * |(scale : ℝ)| := by
        rw [Int.cast_mul, abs_mul]
      _ ≤ ((A : ℝ) * (2 : ℝ) ^ q) *
            (2 : ℝ) ^ (2 * q) :=
        mul_le_mul hAre hscaleAbs.le (abs_nonneg _) (by positivity)
      _ = (A : ℝ) * (2 : ℝ) ^ (3 * q) := by
        ring
  have hdenSq :
      |((a.re * a.re : ℤ) : ℝ)| ≤
        (A * A : ℕ) * (2 : ℝ) ^ (2 * q) := by
    rw [Int.cast_mul, abs_mul]
    calc
      _ ≤ ((A : ℝ) * (2 : ℝ) ^ q) *
            ((A : ℝ) * (2 : ℝ) ^ q) :=
        mul_le_mul hAre hAre (abs_nonneg _) (by positivity)
      _ = (A * A : ℕ) * (2 : ℝ) ^ (2 * q) := by
        push_cast
        ring
  have hden :
      |((a.re * a.re + a.im * a.im : ℤ) : ℝ)| ≤
        (A * A : ℕ) * (2 : ℝ) ^ (3 * q) := by
    rw [him, mul_zero, add_zero]
    have hpow : (2 : ℝ) ^ (2 * q) ≤ (2 : ℝ) ^ (3 * q) := by
      apply pow_le_pow_right₀ (by norm_num)
      omega
    calc
      _ ≤ (A * A : ℕ) * (2 : ℝ) ^ (2 * q) := hdenSq
      _ ≤ (A * A : ℕ) * (2 : ℝ) ^ (3 * q) :=
        mul_le_mul_of_nonneg_left hpow (by positivity)
  have hscaleBits :
      highBandEtaSpectralSignedIntegerBitLength scale ≤ 2 * q + 1 := by
    have hscaleBound :
        |(scale : ℝ)| ≤ (2 : ℝ) ^ (2 * q) := by
      rw [hscaleCast, abs_of_nonneg (by positivity)]
    exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      scale (2 * q) hscaleBound
  have hnumBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (a.re * scale) A (3 * q) hnumRe
  have hdenBits :=
    highBandEtaSpectralIntegerProductBitLength_le
      a.re a.re A A q hAre hAre
  have hReDiv :=
    highBandEtaSpectralRdivGRawBitLength_bounds
      (a.re * scale) (a.re * a.re + a.im * a.im)
      A (A * A) (3 * q) hnumRe hden
  have hImDiv :=
    highBandEtaSpectralRdivGRawBitLength_bounds
      (-(a.im * scale)) (a.re * a.re + a.im * a.im)
      0 (A * A) (3 * q)
      (by simp [him]) hden
  simp only [Nat.mul_zero, Nat.zero_add] at hImDiv
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      ((2 : ℤ) ^ q) q (by
        have hcast : (((2 : ℤ) ^ q : ℤ) : ℝ) = (2 : ℝ) ^ q := by
          push_cast
          rfl
        rw [hcast, abs_of_nonneg (by positivity)]),
    hscaleBits, hnumBits, hdenBits,
    hReDiv.1, hReDiv.2, hImDiv.1, hImDiv.2
  ⟩

/-- The scalar-approximation error is at most one at the scheduled
output precision. This reusable estimate also bounds the reciprocal word
before it is multiplied by the exact unit imaginary factor. -/
theorem highBandEtaSpectralModeScalarError_le_one_of_schedule
    (N m : ℕ) (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hm : 0 < m)
    (hmode : (m : ℝ) ≤
      (highBandEtaSpectralPrimitiveCutoff N : ℝ)) :
    highBandEtaSpectralModeScalarError
      (highBandEtaSpectralOutputBits N) m ≤ 1 := by
  let q := highBandEtaSpectralOutputBits N
  have hscalarL :=
    highBandEtaSpectralModeScalarError_le N hN hTarget
  have hscalar :
      highBandEtaSpectralModeScalarError q m ≤
        2 / (2 : ℝ) ^
          (9 * highBandEtaSpectralLogBits N) := by
    unfold highBandEtaSpectralModeScalarError at hscalarL ⊢
    have hfactor :
        0 ≤ 20 * ((q : ℝ) + 1) / (2 : ℝ) ^ q := by positivity
    have hmul := mul_le_mul_of_nonneg_right hmode hfactor
    exact (add_le_add le_rfl hmul).trans (by simpa [q] using hscalarL)
  have hpow :
      1 ≤ (2 : ℝ) ^ (9 * highBandEtaSpectralLogBits N) :=
    one_le_pow₀ (by norm_num)
  have hone :
      2 / (2 : ℝ) ^ (9 * highBandEtaSpectralLogBits N) ≤ 1 := by
    apply (div_le_one (by positivity)).2
    have hl := highBandEtaSpectralLogBits_ge_ten N hN
    have h2 :
        (2 : ℝ) ^ 1 ≤
          (2 : ℝ) ^ (9 * highBandEtaSpectralLogBits N) :=
      pow_le_pow_right₀ (by norm_num) (by omega)
    linarith [pow_one (2 : ℝ)]
  exact hscalar.trans hone

/-- A certified fixed-point reciprocal of πm has bounded coordinates.
The target reciprocal has norm at most one, and the scheduled
reciprocal-rounding-plus-Machin error is at most one. -/
theorem highBandEtaSpectralInversePiMode_coordinateMagnitude_le
    (q m : ℕ) (hq : 8 ≤ q) (hm : 0 < m)
    (herror : highBandEtaSpectralModeScalarError q m ≤ 1) :
    highBandEtaSpectralCoordinateMagnitude
      (highBandEtaSpectralInversePiMode q m) ≤
        2 * (2 : ℝ) ^ q := by
  have hmR : 1 ≤ (m : ℝ) := by
    exact_mod_cast (show 1 ≤ m by omega)
  have hpi : 1 ≤ Real.pi := by linarith [Real.pi_gt_three]
  have hden : 1 ≤ Real.pi * (m : ℝ) := by
    calc
      1 = 1 * 1 := by ring
      _ ≤ Real.pi * (m : ℝ) :=
        mul_le_mul hpi hmR (by norm_num) (by linarith [Real.pi_pos])
  have htargetNorm :
      ‖(((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)‖ ≤ 1 := by
    rw [Complex.norm_real, Real.norm_eq_abs]
    rw [abs_of_pos (inv_pos.mpr (mul_pos Real.pi_pos (by positivity)))]
    change 1 / (Real.pi * (m : ℝ)) ≤ 1
    exact (div_le_one (by positivity)).2 hden
  have herror' :
      ‖GFx.val q (highBandEtaSpectralInversePiMode q m) -
        (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)‖ ≤
        highBandEtaSpectralModeScalarError q m := by
    have h := highBandEtaSpectralInversePiMode_error q m hq hm
    calc
      _ ≤ 1 / (2 : ℝ) ^ q +
          (m : ℝ) * (20 * ((q : ℝ) + 1) / (2 : ℝ) ^ q) := h
      _ ≤ 2 / (2 : ℝ) ^ q +
          (m : ℝ) * (20 * ((q : ℝ) + 1) / (2 : ℝ) ^ q) := by
        apply add_le_add_right
        exact (div_le_div_of_nonneg_right
          (by norm_num : (1 : ℝ) ≤ 2) (by positivity))
  have hnorm :
      ‖GFx.val q (highBandEtaSpectralInversePiMode q m)‖ ≤ 2 := by
    calc
      _ = ‖(((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ) +
          (GFx.val q (highBandEtaSpectralInversePiMode q m) -
            (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖ := by
              congr 1
              ring
      _ ≤ ‖(((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)‖ +
          ‖GFx.val q (highBandEtaSpectralInversePiMode q m) -
            (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)‖ := norm_add_le _ _
      _ ≤ 1 + highBandEtaSpectralModeScalarError q m :=
        add_le_add htargetNorm herror'
      _ ≤ 2 := by linarith
  exact highBandEtaSpectralCoordinateMagnitude_le_of_val_norm
    q (highBandEtaSpectralInversePiMode q m) 2 hnorm

/-- The complete reciprocal input used by the integration scalar has
an explicit raw integer ledger: its real-axis numerator is m·piFx(q),
and its imaginary coordinate is exactly zero. -/
theorem highBandEtaSpectralInversePiModeRawBitLengths_le
    (q m : ℕ) (hq : 1 ≤ q) :
    highBandEtaSpectralRealAxisRecipRawBitLengths_le
      q (highBandEtaSpectralPiModeDenominator q m) (24 * m)
      (by
        have hpi := highBandEtaSpectralPiFx_abs_le q hq
        have hRe :
            |(((m : ℤ) * piFx q : ℤ) : ℝ)| ≤
              (24 * m : ℕ) * (2 : ℝ) ^ q := by
          rw [Int.cast_mul, Int.cast_natCast, abs_mul,
            abs_of_nonneg (by positivity : (0 : ℝ) ≤ (m : ℝ))]
          calc
            (m : ℝ) * |(piFx q : ℝ)| ≤
                (m : ℝ) * (24 * (2 : ℝ) ^ q) :=
              mul_le_mul_of_nonneg_left hpi (by positivity)
            _ = (24 * m : ℕ) * (2 : ℝ) ^ q := by
              push_cast
              ring
        change max
            |(((m : ℤ) * piFx q : ℤ) : ℝ)|
            |((0 : ℤ) : ℝ)| ≤
          (24 * m : ℕ) * (2 : ℝ) ^ q
        exact max_le hRe (by norm_num))
      (by rfl)

/-- The scheduled reciprocal input remains bounded before its final
unit-imaginary multiplication. -/
theorem highBandEtaSpectralInversePiMode_coordinateMagnitude_le_of_schedule
    (N m : ℕ) (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hm : 0 < m)
    (hmode : (m : ℝ) ≤
      (highBandEtaSpectralPrimitiveCutoff N : ℝ)) :
    highBandEtaSpectralCoordinateMagnitude
      (highBandEtaSpectralInversePiMode
        (highBandEtaSpectralOutputBits N) m) ≤
        2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  have hq : 8 ≤ highBandEtaSpectralOutputBits N := by
    dsimp [highBandEtaSpectralOutputBits,
      highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits]
    have hl := highBandEtaSpectralLogBits_ge_ten N hN
    omega
  exact highBandEtaSpectralInversePiMode_coordinateMagnitude_le
    (highBandEtaSpectralOutputBits N) m hq hm
    (highBandEtaSpectralModeScalarError_le_one_of_schedule
      N m hN hTarget hm hmode)

/-- Complete raw bit-width ledger for the positive and negative
integration scalars. It includes the internal pi-m reciprocal divisions,
the stored reciprocal, and both final rounded multiplications by ±i. -/
theorem highBandEtaSpectralModeScalarRawBitLengths_le_of_schedule
    (N m : ℕ) (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hm : 0 < m)
    (hmode : (m : ℝ) ≤
      (highBandEtaSpectralPrimitiveCutoff N : ℝ)) :
    highBandEtaSpectralInversePiModeRawBitLengths_le
      (highBandEtaSpectralOutputBits N) m (by
        dsimp [highBandEtaSpectralOutputBits,
          highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits]
        have hl := highBandEtaSpectralLogBits_ge_ten N hN
        omega) ∧
    (highBandEtaSpectralMulRRawBitLengths_le
        (highBandEtaSpectralOutputBits N)
        ⟨0, -((2 : ℤ) ^ highBandEtaSpectralOutputBits N)⟩
        (highBandEtaSpectralInversePiMode
          (highBandEtaSpectralOutputBits N) m)
        1 2
        (by
          unfold highBandEtaSpectralCoordinateMagnitude
          push_cast
          rw [abs_zero, abs_neg,
            abs_of_nonneg (by positivity : (0 : ℝ) ≤
              (2 : ℝ) ^ highBandEtaSpectralOutputBits N)]
          apply max_le
          · positivity
          · nlinarith) 
        (highBandEtaSpectralInversePiMode_coordinateMagnitude_le_of_schedule
          N m hN hTarget hm hmode) ∧
      highBandEtaSpectralMulRCoordinateBitLengths_le
        (highBandEtaSpectralOutputBits N)
        ⟨0, -((2 : ℤ) ^ highBandEtaSpectralOutputBits N)⟩
        (highBandEtaSpectralInversePiMode
          (highBandEtaSpectralOutputBits N) m)
        1 2
        (by
          unfold highBandEtaSpectralCoordinateMagnitude
          push_cast
          rw [abs_zero, abs_neg,
            abs_of_nonneg (by positivity : (0 : ℝ) ≤
              (2 : ℝ) ^ highBandEtaSpectralOutputBits N)]
          apply max_le
          · positivity
          · nlinarith)
        (highBandEtaSpectralInversePiMode_coordinateMagnitude_le_of_schedule
          N m hN hTarget hm hmode)) ∧
    (highBandEtaSpectralMulRRawBitLengths_le
        (highBandEtaSpectralOutputBits N)
        ⟨0, (2 : ℤ) ^ highBandEtaSpectralOutputBits N⟩
        (highBandEtaSpectralInversePiMode
          (highBandEtaSpectralOutputBits N) m)
        1 2
        (by
          unfold highBandEtaSpectralCoordinateMagnitude
          push_cast
          rw [abs_zero,
            abs_of_nonneg (by positivity : (0 : ℝ) ≤
              (2 : ℝ) ^ highBandEtaSpectralOutputBits N)]
          apply max_le
          · positivity
          · nlinarith)
        (highBandEtaSpectralInversePiMode_coordinateMagnitude_le_of_schedule
          N m hN hTarget hm hmode) ∧
      highBandEtaSpectralMulRCoordinateBitLengths_le
        (highBandEtaSpectralOutputBits N)
        ⟨0, (2 : ℤ) ^ highBandEtaSpectralOutputBits N⟩
        (highBandEtaSpectralInversePiMode
          (highBandEtaSpectralOutputBits N) m)
        1 2
        (by
          unfold highBandEtaSpectralCoordinateMagnitude
          push_cast
          rw [abs_zero,
            abs_of_nonneg (by positivity : (0 : ℝ) ≤
              (2 : ℝ) ^ highBandEtaSpectralOutputBits N)]
          apply max_le
          · positivity
          · nlinarith)
        (highBandEtaSpectralInversePiMode_coordinateMagnitude_le_of_schedule
          N m hN hTarget hm hmode)) := by
  have hq : 1 ≤ highBandEtaSpectralOutputBits N := by
    dsimp [highBandEtaSpectralOutputBits,
      highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits]
    have hl := highBandEtaSpectralLogBits_ge_ten N hN
    omega
  have hrecip :=
    highBandEtaSpectralInversePiModeRawBitLengths_le
      (highBandEtaSpectralOutputBits N) m hq
  have hinv :=
    highBandEtaSpectralInversePiMode_coordinateMagnitude_le_of_schedule
      N m hN hTarget hm hmode
  have hnegUnit :
      highBandEtaSpectralCoordinateMagnitude
        (⟨0, -((2 : ℤ) ^ highBandEtaSpectralOutputBits N)⟩ : GFx) ≤
        (1 : ℝ) * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
    unfold highBandEtaSpectralCoordinateMagnitude
    push_cast
    rw [abs_zero, abs_neg,
      abs_of_nonneg (by positivity : (0 : ℝ) ≤
        (2 : ℝ) ^ highBandEtaSpectralOutputBits N)]
    apply max_le
    · positivity
    · nlinarith
  have hposUnit :
      highBandEtaSpectralCoordinateMagnitude
        (⟨0, (2 : ℤ) ^ highBandEtaSpectralOutputBits N⟩ : GFx) ≤
        (1 : ℝ) * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
    unfold highBandEtaSpectralCoordinateMagnitude
    push_cast
    rw [abs_zero,
      abs_of_nonneg (by positivity : (0 : ℝ) ≤
        (2 : ℝ) ^ highBandEtaSpectralOutputBits N)]
    apply max_le
    · positivity
    · nlinarith
  exact ⟨hrecip,
    ⟨
      ⟨
        by simpa [highBandEtaSpectralPositiveModeScalar] using
          highBandEtaSpectralMulRRawBitLengths_le
            (highBandEtaSpectralOutputBits N)
            ⟨0, -((2 : ℤ) ^ highBandEtaSpectralOutputBits N)⟩
            (highBandEtaSpectralInversePiMode
              (highBandEtaSpectralOutputBits N) m)
            1 2 hnegUnit hinv,
        by simpa [highBandEtaSpectralPositiveModeScalar] using
          highBandEtaSpectralMulRCoordinateBitLengths_le
            (highBandEtaSpectralOutputBits N)
            ⟨0, -((2 : ℤ) ^ highBandEtaSpectralOutputBits N)⟩
            (highBandEtaSpectralInversePiMode
              (highBandEtaSpectralOutputBits N) m)
            1 2 hnegUnit hinv
      ⟩,
      ⟨
        by simpa [highBandEtaSpectralNegativeModeScalar] using
          highBandEtaSpectralMulRRawBitLengths_le
            (highBandEtaSpectralOutputBits N)
            ⟨0, (2 : ℤ) ^ highBandEtaSpectralOutputBits N⟩
            (highBandEtaSpectralInversePiMode
              (highBandEtaSpectralOutputBits N) m)
            1 2 hposUnit hinv,
        by simpa [highBandEtaSpectralNegativeModeScalar] using
          highBandEtaSpectralMulRCoordinateBitLengths_le
            (highBandEtaSpectralOutputBits N)
            ⟨0, (2 : ℤ) ^ highBandEtaSpectralOutputBits N⟩
            (highBandEtaSpectralInversePiMode
              (highBandEtaSpectralOutputBits N) m)
            1 2 hposUnit hinv
      ⟩
    ⟩
  ⟩

/-- Every raw integer temporary in both rounded products
forming a scheduled positive-frequency primitive term has an explicit
signed bit width. -/
theorem highBandEtaSpectralPositiveModeTermRawBitLengths_le_of_schedule
    (N m : ℕ) (num den : ℤ)
    (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hm : 0 < m)
    (hmode : (m : ℝ) ≤
      (highBandEtaSpectralPrimitiveCutoff N : ℝ))
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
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
      309 2 4 := by
  let hmInt : |((m : ℤ) : ℝ)| ≤
      (highBandEtaSpectralPrimitiveCutoff N : ℝ) := by
    rw [Int.cast_natCast, abs_of_nonneg (by positivity)]
    exact hmode
  exact highBandEtaSpectralTwoMulRawBitLengths_le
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
    309 2 4
    (highBandEtaSpectralFixedPointDFTCoefficient_coordinateMagnitude_le_of_schedule
      N (m : ℤ) (by omega) hTarget hmInt hbudget hsmall)
    (highBandEtaSpectralPositiveModeScalar_coordinateMagnitude_le_of_schedule
      N m hN hTarget hm hmode)
    (highBandEtaSpectralRationalPhaseDifference_coordinateMagnitude_le_of_schedule
      N num den (-(m : ℤ)) (by omega) hTarget hden hx
      (by rw [Int.cast_neg, abs_neg]; exact hmInt))

/-- Every stored positive-frequency primitive-mode term has
O(2^q) integer coordinates. This explicitly bounds the DFT coefficient,
the -i/(pi m) integration scalar, and the endpoint phase difference. -/
theorem highBandEtaSpectralPositiveModeTerm_coordinateMagnitude_le_of_schedule
    (N m : ℕ) (num den : ℤ)
    (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hm : 0 < m)
    (hmode : (m : ℝ) ≤
      (highBandEtaSpectralPrimitiveCutoff N : ℝ))
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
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
        (highBandEtaSpectralPositiveModeTermFixedPoint
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) m num den) ≤
      9897 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  let r := highBandEtaSpectralGridExponent N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let q := highBandEtaSpectralOutputBits N
  have hmInt :
      |((m : ℤ) : ℝ)| ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) := by
    rw [Int.cast_natCast, abs_of_nonneg (by positivity)]
    exact hmode
  have hcoeff :=
    highBandEtaSpectralFixedPointDFTCoefficient_coordinateMagnitude_le_of_schedule
      N (m : ℤ) (by omega) hTarget hmInt hbudget hsmall
  have hscalar :=
    highBandEtaSpectralPositiveModeScalar_coordinateMagnitude_le_of_schedule
      N m hN hTarget hm hmode
  have hphase :=
    highBandEtaSpectralRationalPhaseDifference_coordinateMagnitude_le_of_schedule
      N num den (-(m : ℤ)) (by omega) hTarget hden hx
      (by rw [Int.cast_neg, abs_neg]; exact hmInt)
  have hscale : (1 : ℝ) ≤ (2 : ℝ) ^ q :=
    one_le_pow₀ (by norm_num)
  have hfirst :=
    highBandEtaSpectralCoordinateMagnitude_mulR_le
      q
      (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k (m : ℤ))
      (highBandEtaSpectralPositiveModeScalar q m)
      309 2 (by norm_num) (by norm_num) hcoeff hscalar
  have hfirst' :
      highBandEtaSpectralCoordinateMagnitude
          (GFx.mulR q
            (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k (m : ℤ))
            (highBandEtaSpectralPositiveModeScalar q m)) ≤
        1237 * (2 : ℝ) ^ q := by
    calc
      _ ≤ 2 * 309 * 2 * (2 : ℝ) ^ q + 1 := by
        simpa only [mul_assoc, mul_left_comm, mul_comm] using hfirst
      _ ≤ 1237 * (2 : ℝ) ^ q := by nlinarith [hscale]
  have hsecond :=
    highBandEtaSpectralCoordinateMagnitude_mulR_le
      q
      (GFx.mulR q
        (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k (m : ℤ))
        (highBandEtaSpectralPositiveModeScalar q m))
      (GFx.sub
        (highBandEtaSpectralRationalPhase p0 k num den (-(m : ℤ)))
        (highBandEtaSpectralRationalPhase p0 k (-den) den (-(m : ℤ))))
      1237 4 (by norm_num) (by norm_num) hfirst' hphase
  have hsecond' :
      highBandEtaSpectralCoordinateMagnitude
          (GFx.mulR q
            (GFx.mulR q
              (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k (m : ℤ))
              (highBandEtaSpectralPositiveModeScalar q m))
            (GFx.sub
              (highBandEtaSpectralRationalPhase p0 k num den (-(m : ℤ)))
              (highBandEtaSpectralRationalPhase p0 k (-den) den (-(m : ℤ))))) ≤
        9897 * (2 : ℝ) ^ q := by
    calc
      _ ≤ 2 * 1237 * 4 * (2 : ℝ) ^ q + 1 := by
        simpa only [mul_assoc, mul_left_comm, mul_comm] using hsecond
      _ ≤ 9897 * (2 : ℝ) ^ q := by nlinarith [hscale]
  simpa [highBandEtaSpectralPositiveModeTermFixedPoint,
    r, pArg, p0, k, q,
    highBandEtaSpectralOutputBits,
    highBandEtaSpectralPiBits,
    highBandEtaSpectralRangeBits] using hsecond'

/-- Every raw integer temporary in both rounded products
forming a scheduled negative-frequency primitive term has an explicit
signed bit width. -/
theorem highBandEtaSpectralNegativeModeTermRawBitLengths_le_of_schedule
    (N m : ℕ) (num den : ℤ)
    (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hm : 0 < m)
    (hmode : (m : ℝ) ≤
      (highBandEtaSpectralPrimitiveCutoff N : ℝ))
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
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
      309 2 4 := by
  have hmPos :
      |((m : ℤ) : ℝ)| ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) := by
    rw [Int.cast_natCast, abs_of_nonneg (by positivity)]
    exact hmode
  have hmInt :
      |(((-(m : ℤ)) : ℤ) : ℝ)| ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) := by
    rw [Int.cast_neg, abs_neg]
    exact hmPos
  exact highBandEtaSpectralTwoMulRawBitLengths_le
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
    (highBandEtaSpectralFixedPointDFTCoefficient_coordinateMagnitude_le_of_schedule
      N (-(m : ℤ)) (by omega) hTarget hmInt hbudget hsmall)
    (highBandEtaSpectralNegativeModeScalar_coordinateMagnitude_le_of_schedule
      N m hN hTarget hm hmode)
    (highBandEtaSpectralRationalPhaseDifference_coordinateMagnitude_le_of_schedule
      N num den (m : ℤ) (by omega) hTarget hden hx hmPos)

/-- Every stored negative-frequency primitive-mode term has the same
integer-coordinate bound, with the conjugate DFT index and phase. -/
theorem highBandEtaSpectralNegativeModeTerm_coordinateMagnitude_le_of_schedule
    (N m : ℕ) (num den : ℤ)
    (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hm : 0 < m)
    (hmode : (m : ℝ) ≤
      (highBandEtaSpectralPrimitiveCutoff N : ℝ))
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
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
        (highBandEtaSpectralNegativeModeTermFixedPoint
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) m num den) ≤
      9897 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  let r := highBandEtaSpectralGridExponent N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let q := highBandEtaSpectralOutputBits N
  have hmPos :
      |((m : ℤ) : ℝ)| ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) := by
    rw [Int.cast_natCast, abs_of_nonneg (by positivity)]
    exact hmode
  have hmInt :
      |(((-(m : ℤ)) : ℤ) : ℝ)| ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) := by
    rw [Int.cast_neg, abs_neg]
    exact hmPos
  have hcoeff :=
    highBandEtaSpectralFixedPointDFTCoefficient_coordinateMagnitude_le_of_schedule
      N (-(m : ℤ)) (by omega) hTarget hmInt hbudget hsmall
  have hscalar :=
    highBandEtaSpectralNegativeModeScalar_coordinateMagnitude_le_of_schedule
      N m hN hTarget hm hmode
  have hphase :=
    highBandEtaSpectralRationalPhaseDifference_coordinateMagnitude_le_of_schedule
      N num den (m : ℤ) (by omega) hTarget hden hx hmPos
  have hscale : (1 : ℝ) ≤ (2 : ℝ) ^ q :=
    one_le_pow₀ (by norm_num)
  have hfirst :=
    highBandEtaSpectralCoordinateMagnitude_mulR_le
      q
      (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k (-(m : ℤ)))
      (highBandEtaSpectralNegativeModeScalar q m)
      309 2 (by norm_num) (by norm_num) hcoeff hscalar
  have hfirst' :
      highBandEtaSpectralCoordinateMagnitude
          (GFx.mulR q
            (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k (-(m : ℤ)))
            (highBandEtaSpectralNegativeModeScalar q m)) ≤
        1237 * (2 : ℝ) ^ q := by
    calc
      _ ≤ 2 * 309 * 2 * (2 : ℝ) ^ q + 1 := by
        simpa only [mul_assoc, mul_left_comm, mul_comm] using hfirst
      _ ≤ 1237 * (2 : ℝ) ^ q := by nlinarith [hscale]
  have hsecond :=
    highBandEtaSpectralCoordinateMagnitude_mulR_le
      q
      (GFx.mulR q
        (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k (-(m : ℤ)))
        (highBandEtaSpectralNegativeModeScalar q m))
      (GFx.sub
        (highBandEtaSpectralRationalPhase p0 k num den (m : ℤ))
        (highBandEtaSpectralRationalPhase p0 k (-den) den (m : ℤ)))
      1237 4 (by norm_num) (by norm_num) hfirst' hphase
  have hsecond' :
      highBandEtaSpectralCoordinateMagnitude
          (GFx.mulR q
            (GFx.mulR q
              (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k (-(m : ℤ)))
              (highBandEtaSpectralNegativeModeScalar q m))
            (GFx.sub
              (highBandEtaSpectralRationalPhase p0 k num den (m : ℤ))
              (highBandEtaSpectralRationalPhase p0 k (-den) den (m : ℤ)))) ≤
        9897 * (2 : ℝ) ^ q := by
    calc
      _ ≤ 2 * 1237 * 4 * (2 : ℝ) ^ q + 1 := by
        simpa only [mul_assoc, mul_left_comm, mul_comm] using hsecond
      _ ≤ 9897 * (2 : ℝ) ^ q := by nlinarith [hscale]
  simpa [highBandEtaSpectralNegativeModeTermFixedPoint,
    r, pArg, p0, k, q,
    highBandEtaSpectralOutputBits,
    highBandEtaSpectralPiBits,
    highBandEtaSpectralRangeBits] using hsecond'

/-- The zero-frequency primitive term also has O(2^q) integer
coordinates. Its rational offset is within one ulp of x+1, whose magnitude
is at most two on the support interval. -/
theorem highBandEtaSpectralZeroModeTerm_coordinateMagnitude_le_of_schedule
    (N : ℕ) (num den : ℤ)
    (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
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
        (highBandEtaSpectralZeroModeTermFixedPoint
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) num den) ≤
      1855 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  let r := highBandEtaSpectralGridExponent N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let q := highBandEtaSpectralOutputBits N
  have hcoeff :=
    highBandEtaSpectralFixedPointDFTCoefficient_coordinateMagnitude_le_of_schedule
      N 0 (by omega) hTarget (by simp) hbudget hsmall
  have hoffError :=
    highBandEtaSpectralRationalOffsetFixedPoint_error q num den hden
  have hxlo : -1 ≤ (num : ℝ) / (den : ℝ) := (abs_le.mp hx).1
  have hxhi : (num : ℝ) / (den : ℝ) ≤ 1 := (abs_le.mp hx).2
  have hxb := abs_le.mp hx
  have hoffTarget :
      ‖((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ)‖ ≤ 2 := by
    rw [Complex.norm_real, Real.norm_eq_abs]
    rw [abs_of_nonneg (by linarith [hxb.1] : 0 ≤ (num : ℝ) / (den : ℝ) + 1)]
    linarith [hxb.2]
  have hroundOne :
      1 / (2 * (2 : ℝ) ^ q) ≤ 1 := by
    apply (div_le_one (by positivity)).2
    have hp : (1 : ℝ) ≤ (2 : ℝ) ^ q := one_le_pow₀ (by norm_num)
    linarith
  have hoffNorm :
      ‖GFx.val q (highBandEtaSpectralRationalOffsetFixedPoint q num den)‖ ≤ 3 := by
    calc
      _ = ‖((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ) +
          (GFx.val q (highBandEtaSpectralRationalOffsetFixedPoint q num den) -
            ((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ))‖ := by
              congr 1
              ring
      _ ≤ ‖((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ)‖ +
          ‖GFx.val q (highBandEtaSpectralRationalOffsetFixedPoint q num den) -
            ((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ)‖ := norm_add_le _ _
      _ ≤ 2 + 1 := add_le_add hoffTarget (hoffError.trans hroundOne)
      _ = 3 := by norm_num
  have hoff :=
    highBandEtaSpectralCoordinateMagnitude_le_of_val_norm
      q (highBandEtaSpectralRationalOffsetFixedPoint q num den) 3 hoffNorm
  have hprod :=
    highBandEtaSpectralCoordinateMagnitude_mulR_le
      q
      (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k 0)
      (highBandEtaSpectralRationalOffsetFixedPoint q num den)
      309 3 (by norm_num) (by norm_num) hcoeff hoff
  have hscale : (1 : ℝ) ≤ (2 : ℝ) ^ q :=
    one_le_pow₀ (by norm_num)
  have hprod' :
      highBandEtaSpectralCoordinateMagnitude
          (GFx.mulR q
            (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k 0)
            (highBandEtaSpectralRationalOffsetFixedPoint q num den)) ≤
        1855 * (2 : ℝ) ^ q := by
    calc
      _ ≤ 2 * 309 * 3 * (2 : ℝ) ^ q + 1 := by
        simpa only [mul_assoc, mul_left_comm, mul_comm] using hprod
      _ ≤ 1855 * (2 : ℝ) ^ q := by nlinarith [hscale]
  simpa [highBandEtaSpectralZeroModeTermFixedPoint,
    r, pArg, p0, k, q,
    highBandEtaSpectralOutputBits,
    highBandEtaSpectralPiBits,
    highBandEtaSpectralRangeBits] using hprod'

/-- The zero-frequency primitive term has explicit widths for
the coefficient/offset product and every raw GFx.mulR temporary. -/
theorem highBandEtaSpectralZeroModeTermRawBitLengths_le_of_schedule
    (N : ℕ) (num den : ℤ)
    (_hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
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
    highBandEtaSpectralMulRRawBitLengths
        (highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralFixedPointDFTCoefficient
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) 0)
        (highBandEtaSpectralRationalOffsetFixedPoint
          (highBandEtaSpectralOutputBits N) num den)
        309 3 ∧
      highBandEtaSpectralMulRCoordinateBitLengths
        (highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralFixedPointDFTCoefficient
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) 0)
        (highBandEtaSpectralRationalOffsetFixedPoint
          (highBandEtaSpectralOutputBits N) num den)
        309 3 := by
  have hcoeff :=
    highBandEtaSpectralFixedPointDFTCoefficient_coordinateMagnitude_le_of_schedule
      N 0 (by omega) hTarget (by simp) hbudget hsmall
  have hoffError :=
    highBandEtaSpectralRationalOffsetFixedPoint_error
      (highBandEtaSpectralOutputBits N) num den hden
  have hxb := abs_le.mp hx
  have hoffTarget :
      ‖((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ)‖ ≤ 2 := by
    rw [Complex.norm_real, Real.norm_eq_abs]
    rw [abs_of_nonneg (by linarith [hxb.1] : 0 ≤ (num : ℝ) / (den : ℝ) + 1)]
    linarith [hxb.2]
  have hroundOne :
      1 / (2 * (2 : ℝ) ^ highBandEtaSpectralOutputBits N) ≤ 1 := by
    apply (div_le_one (by positivity)).2
    have hp : (1 : ℝ) ≤ (2 : ℝ) ^ highBandEtaSpectralOutputBits N :=
      one_le_pow₀ (by norm_num)
    linarith
  have hoffNorm :
      ‖GFx.val (highBandEtaSpectralOutputBits N)
          (highBandEtaSpectralRationalOffsetFixedPoint
            (highBandEtaSpectralOutputBits N) num den)‖ ≤ 3 := by
    calc
      _ = ‖((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ) +
          (GFx.val (highBandEtaSpectralOutputBits N)
              (highBandEtaSpectralRationalOffsetFixedPoint
                (highBandEtaSpectralOutputBits N) num den) -
            ((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ))‖ := by
              congr 1
              ring
      _ ≤ ‖((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ)‖ +
          ‖GFx.val (highBandEtaSpectralOutputBits N)
              (highBandEtaSpectralRationalOffsetFixedPoint
                (highBandEtaSpectralOutputBits N) num den) -
            ((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ)‖ :=
              norm_add_le _ _
      _ ≤ 2 + 1 := add_le_add hoffTarget (hoffError.trans hroundOne)
      _ = 3 := by norm_num
  have hoff :=
    highBandEtaSpectralCoordinateMagnitude_le_of_val_norm
      (highBandEtaSpectralOutputBits N)
      (highBandEtaSpectralRationalOffsetFixedPoint
        (highBandEtaSpectralOutputBits N) num den) 3 hoffNorm
  exact ⟨
      highBandEtaSpectralMulRRawBitLengths_le
        (highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralFixedPointDFTCoefficient
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) 0)
        (highBandEtaSpectralRationalOffsetFixedPoint
          (highBandEtaSpectralOutputBits N) num den)
        309 3 hcoeff hoff,
      highBandEtaSpectralMulRCoordinateBitLengths_le
        (highBandEtaSpectralOutputBits N)
        (highBandEtaSpectralFixedPointDFTCoefficient
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) 0)
        (highBandEtaSpectralRationalOffsetFixedPoint
          (highBandEtaSpectralOutputBits N) num den)
        309 3 hcoeff hoff
    ⟩

/-- The entire finite symmetric primitive table has a coordinate bound
linear in the retained mode count L. Both signs use the common per-mode
bound, and the zero mode is handled separately. -/
theorem highBandEtaSpectralPrimitiveFiniteSum_coordinateMagnitude_le_of_schedule
    (N L : ℕ) (num den : ℤ)
    (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hL : L ≤ highBandEtaSpectralPrimitiveCutoff N)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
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
        (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) L num den) ≤
      (1855 + 19794 * (L : ℝ)) *
        (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  let r := highBandEtaSpectralGridExponent N
  let pArg := highBandEtaSpectralArgumentBits N
  let p0 := highBandEtaSpectralPiBits N
  let k := highBandEtaSpectralRangeBits N
  let q := highBandEtaSpectralOutputBits N
  let A : ℝ := 9897 * (2 : ℝ) ^ q
  let posTerms : ℕ → GFx := fun j =>
    highBandEtaSpectralPositiveModeTermFixedPoint
      r pArg p0 k (j + 1) num den
  let negTerms : ℕ → GFx := fun j =>
    highBandEtaSpectralNegativeModeTermFixedPoint
      r pArg p0 k (j + 1) num den
  have hA : 0 ≤ A := by dsimp [A]; positivity
  have hpos : ∀ j, j < L →
      highBandEtaSpectralCoordinateMagnitude (posTerms j) ≤ A := by
    intro j hj
    have hm : 0 < j + 1 := by omega
    have hmodeNat : j + 1 ≤
        highBandEtaSpectralPrimitiveCutoff N := by omega
    have hmode : ((j + 1 : ℕ) : ℝ) ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) := by
      exact_mod_cast hmodeNat
    simpa [posTerms, A, r, pArg, p0, k, q,
      highBandEtaSpectralOutputBits,
      highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits] using
      highBandEtaSpectralPositiveModeTerm_coordinateMagnitude_le_of_schedule
        N (j + 1) num den hN hTarget hm hmode hden hx hbudget hsmall
  have hneg : ∀ j, j < L →
      highBandEtaSpectralCoordinateMagnitude (negTerms j) ≤ A := by
    intro j hj
    have hm : 0 < j + 1 := by omega
    have hmodeNat : j + 1 ≤
        highBandEtaSpectralPrimitiveCutoff N := by omega
    have hmode : ((j + 1 : ℕ) : ℝ) ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) := by
      exact_mod_cast hmodeNat
    simpa [negTerms, A, r, pArg, p0, k, q,
      highBandEtaSpectralOutputBits,
      highBandEtaSpectralPiBits,
      highBandEtaSpectralRangeBits] using
      highBandEtaSpectralNegativeModeTerm_coordinateMagnitude_le_of_schedule
        N (j + 1) num den hN hTarget hm hmode hden hx hbudget hsmall
  have hposSum :=
    highBandEtaSpectralFixedPointTermSum_coordinateMagnitude_le
      q L posTerms A hA hpos
  have hnegSum :=
    highBandEtaSpectralFixedPointTermSum_coordinateMagnitude_le
      q L negTerms A hA hneg
  have hinner :=
    highBandEtaSpectralCoordinateMagnitude_add_le
      (highBandEtaSpectralFixedPointTermSum q L posTerms)
      (highBandEtaSpectralFixedPointTermSum q L negTerms)
      ((L : ℝ) * A) ((L : ℝ) * A) hposSum hnegSum
  have hzero :=
    highBandEtaSpectralZeroModeTerm_coordinateMagnitude_le_of_schedule
      N num den hN hTarget hden hx hbudget hsmall
  have hwhole :=
    highBandEtaSpectralCoordinateMagnitude_add_le
      (highBandEtaSpectralZeroModeTermFixedPoint r pArg p0 k num den)
      (GFx.add
        (highBandEtaSpectralFixedPointTermSum q L posTerms)
        (highBandEtaSpectralFixedPointTermSum q L negTerms))
      (1855 * (2 : ℝ) ^ q) (2 * (L : ℝ) * A)
      hzero (hinner.trans (le_of_eq (by ring)))
  have hdef :
      highBandEtaSpectralPrimitiveFiniteSumFixedPoint r pArg p0 k L num den =
        GFx.add
          (highBandEtaSpectralZeroModeTermFixedPoint r pArg p0 k num den)
          (GFx.add
            (highBandEtaSpectralFixedPointTermSum q L posTerms)
            (highBandEtaSpectralFixedPointTermSum q L negTerms)) := by
    simp [highBandEtaSpectralPrimitiveFiniteSumFixedPoint,
      posTerms, negTerms, r, pArg, p0, k, q] <;> rfl
  rw [hdef]
  calc
    _ ≤ 1855 * (2 : ℝ) ^ q +
        2 * (L : ℝ) * (9897 * (2 : ℝ) ^ q) := by
      simpa [A, highBandEtaSpectralCoordinateMagnitude] using hwhole
    _ = (1855 + 19794 * (L : ℝ)) * (2 : ℝ) ^ q := by ring

/-- The stored finite primitive accumulator has a direct
integer-bit bound. The only loss over the output precision is the binary
width of its explicit (1855+19794L) coordinate envelope. -/
theorem highBandEtaSpectralPrimitiveFiniteSumBitLengths_le_of_schedule
    (N L : ℕ) (num den : ℤ)
    (hN : 1024 ≤ N)
    (hTarget : highBandEtaSpectralGridTarget N ≤ N ^ 6)
    (hL : L ≤ highBandEtaSpectralPrimitiveCutoff N)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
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
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) L num den).re ≤
      highBandEtaSpectralOutputBits N +
        Nat.clog 2 (1855 + 19794 * L) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) L num den).im ≤
      highBandEtaSpectralOutputBits N +
        Nat.clog 2 (1855 + 19794 * L) + 1 := by
  have hcoord :=
    highBandEtaSpectralPrimitiveFiniteSum_coordinateMagnitude_le_of_schedule
      N L num den hN hTarget hL hden hx hbudget hsmall
  have hRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) L num den)
      ((1855 + 19794 * (L : ℝ)) *
        (2 : ℝ) ^ highBandEtaSpectralOutputBits N) hcoord
  have hIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) L num den)
      ((1855 + 19794 * (L : ℝ)) *
        (2 : ℝ) ^ highBandEtaSpectralOutputBits N) hcoord
  have hRe' :
      |((highBandEtaSpectralPrimitiveFiniteSumFixedPoint
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) L num den).re : ℝ)| ≤
        (1855 + 19794 * L : ℕ) *
          (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
    calc
      _ ≤ (1855 + 19794 * (L : ℝ)) *
            (2 : ℝ) ^ highBandEtaSpectralOutputBits N := hRe
      _ = (1855 + 19794 * L : ℕ) *
            (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
        push_cast
        ring
  have hIm' :
      |((highBandEtaSpectralPrimitiveFiniteSumFixedPoint
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N) L num den).im : ℝ)| ≤
        (1855 + 19794 * L : ℕ) *
          (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
    calc
      _ ≤ (1855 + 19794 * (L : ℝ)) *
            (2 : ℝ) ^ highBandEtaSpectralOutputBits N := hIm
      _ = (1855 + 19794 * L : ℕ) *
            (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
        push_cast
        ring
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) L num den).re
      (1855 + 19794 * L)
      (highBandEtaSpectralOutputBits N) hRe',
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N) L num den).im
      (1855 + 19794 * L)
      (highBandEtaSpectralOutputBits N) hIm'
  ⟩

/-- For all sufficiently large N, the actual scheduled finite
primitive has O(L·2^q) integer coordinates at every rational point in its
support interval. Both the DFT arithmetic budget and the bump-mass
one-eighth bound are discharged by the existing complete precision
contract, rather than supplied as auxiliary hypotheses. -/
theorem highBandEtaSpectralPrimitiveFiniteSum_coordinateMagnitude_eventually :
    ∃ N₀ : ℕ, 1024 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        ∀ num den : ℤ, 0 < den →
          |(num : ℝ) / (den : ℝ)| ≤ 1 →
          highBandEtaSpectralCoordinateMagnitude
            (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
              (highBandEtaSpectralGridExponent N)
              (highBandEtaSpectralArgumentBits N)
              (highBandEtaSpectralPiBits N)
              (highBandEtaSpectralRangeBits N)
              (highBandEtaSpectralPrimitiveCutoff N) num den) ≤
          (1855 + 19794 *
            (highBandEtaSpectralPrimitiveCutoff N : ℝ)) *
            (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  obtain ⟨Nprec, hNprec, hcontract⟩ :=
    highBandEtaSpectralCompletePrimitivePrecisionContract_eventually
  let N₀ := max Nprec 1024
  have hN₀ : 1024 ≤ N₀ := by
    dsimp [N₀]
    exact le_max_right _ _
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN num den hden hx
  have hNprec' : Nprec ≤ N :=
    le_trans (le_max_left _ _) hN
  have hN1024 : 1024 ≤ N :=
    le_trans hN₀ hN
  rcases hcontract N hNprec' with
    ⟨hTarget, _hL₀, hbudget, hsmall⟩
  exact highBandEtaSpectralPrimitiveFiniteSum_coordinateMagnitude_le_of_schedule
    N (highBandEtaSpectralPrimitiveCutoff N) num den
    hN1024 hTarget le_rfl hden hx hbudget hsmall

/-- The support-clamped rational primitive has the same coordinate bound
for every rational endpoint. Outside [-1,1] the evaluator returns either
zero or the saturated right endpoint; on the interior it is the finite
primitive just bounded above. -/
theorem highBandEtaSpectralPrimitiveFiniteSumClamped_coordinateMagnitude_eventually :
    ∃ N₀ : ℕ, 1024 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ N →
        ∀ num den : ℤ, 0 < den →
          highBandEtaSpectralCoordinateMagnitude
            (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
              (highBandEtaSpectralGridExponent N)
              (highBandEtaSpectralArgumentBits N)
              (highBandEtaSpectralPiBits N)
              (highBandEtaSpectralRangeBits N)
              (highBandEtaSpectralPrimitiveCutoff N) num den) ≤
          (1855 + 19794 *
            (highBandEtaSpectralPrimitiveCutoff N : ℝ)) *
            (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
  obtain ⟨N₀, hN₀, hfinite⟩ :=
    highBandEtaSpectralPrimitiveFiniteSum_coordinateMagnitude_eventually
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN num den hden
  by_cases hlow : num ≤ -den
  · have h0 : (0 : ℝ) ≤ (1855 + 19794 *
        (highBandEtaSpectralPrimitiveCutoff N : ℝ)) *
        (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by positivity
    simp [highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped,
      hlow, GFx.gzero, highBandEtaSpectralCoordinateMagnitude, h0]
  · by_cases hhigh : den ≤ num
    · have hdenR : 0 < (den : ℝ) := by exact_mod_cast hden
      have hx : |(den : ℝ) / (den : ℝ)| ≤ 1 := by
        rw [div_self (ne_of_gt hdenR)]
        norm_num
      have h := hfinite N hN den den hden hx
      simpa [highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped,
        hlow, hhigh] using h
    · have hlo : -den < num := lt_of_not_ge hlow
      have hhi : num < den := lt_of_not_ge hhigh
      have hdenR : 0 < (den : ℝ) := by exact_mod_cast hden
      have hloR : -(den : ℝ) < (num : ℝ) := by exact_mod_cast hlo
      have hhiR : (num : ℝ) < (den : ℝ) := by exact_mod_cast hhi
      have hx : |(num : ℝ) / (den : ℝ)| ≤ 1 := by
        rw [abs_le]
        constructor
        · rw [le_div_iff₀ hdenR]
          linarith
        · rw [div_le_iff₀ hdenR]
          linarith
      have h := hfinite N hN num den hden hx
      simpa [highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped,
        hlow, hhigh] using h


/-- The support-clamped evaluator inherits the same explicit integer
width bound at every rational endpoint, including the zero and saturated
branches outside the support interval. -/
theorem highBandEtaSpectralPrimitiveFiniteSumClampedBitLengths_eventually :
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
            highBandEtaSpectralOutputBits N +
              Nat.clog 2 (1855 + 19794 *
                highBandEtaSpectralPrimitiveCutoff N) + 1 ∧
          highBandEtaSpectralSignedIntegerBitLength
              (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
                (highBandEtaSpectralGridExponent N)
                (highBandEtaSpectralArgumentBits N)
                (highBandEtaSpectralPiBits N)
                (highBandEtaSpectralRangeBits N)
                (highBandEtaSpectralPrimitiveCutoff N) num den).im ≤
            highBandEtaSpectralOutputBits N +
              Nat.clog 2 (1855 + 19794 *
                highBandEtaSpectralPrimitiveCutoff N) + 1 := by
  obtain ⟨N₀, hN₀, hcoord⟩ :=
    highBandEtaSpectralPrimitiveFiniteSumClamped_coordinateMagnitude_eventually
  refine ⟨N₀, hN₀, ?_⟩
  intro N hN num den hden
  have hmag := hcoord N hN num den hden
  have hRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralPrimitiveCutoff N) num den)
      ((1855 + 19794 *
        (highBandEtaSpectralPrimitiveCutoff N : ℝ)) *
        (2 : ℝ) ^ highBandEtaSpectralOutputBits N) hmag
  have hIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralPrimitiveCutoff N) num den)
      ((1855 + 19794 *
        (highBandEtaSpectralPrimitiveCutoff N : ℝ)) *
        (2 : ℝ) ^ highBandEtaSpectralOutputBits N) hmag
  have hRe' :
      |((highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralPrimitiveCutoff N) num den).re : ℝ)| ≤
        (1855 + 19794 *
          highBandEtaSpectralPrimitiveCutoff N : ℕ) *
          (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
    calc
      _ ≤ (1855 + 19794 *
          (highBandEtaSpectralPrimitiveCutoff N : ℝ)) *
          (2 : ℝ) ^ highBandEtaSpectralOutputBits N := hRe
      _ = (1855 + 19794 *
          highBandEtaSpectralPrimitiveCutoff N : ℕ) *
          (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
        push_cast
        ring
  have hIm' :
      |((highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
          (highBandEtaSpectralGridExponent N)
          (highBandEtaSpectralArgumentBits N)
          (highBandEtaSpectralPiBits N)
          (highBandEtaSpectralRangeBits N)
          (highBandEtaSpectralPrimitiveCutoff N) num den).im : ℝ)| ≤
        (1855 + 19794 *
          highBandEtaSpectralPrimitiveCutoff N : ℕ) *
          (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
    calc
      _ ≤ (1855 + 19794 *
          (highBandEtaSpectralPrimitiveCutoff N : ℝ)) *
          (2 : ℝ) ^ highBandEtaSpectralOutputBits N := hIm
      _ = (1855 + 19794 *
          highBandEtaSpectralPrimitiveCutoff N : ℕ) *
          (2 : ℝ) ^ highBandEtaSpectralOutputBits N := by
        push_cast
        ring
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralPrimitiveCutoff N) num den).re
      (1855 + 19794 * highBandEtaSpectralPrimitiveCutoff N)
      (highBandEtaSpectralOutputBits N) hRe',
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
        (highBandEtaSpectralGridExponent N)
        (highBandEtaSpectralArgumentBits N)
        (highBandEtaSpectralPiBits N)
        (highBandEtaSpectralRangeBits N)
        (highBandEtaSpectralPrimitiveCutoff N) num den).im
      (1855 + 19794 * highBandEtaSpectralPrimitiveCutoff N)
      (highBandEtaSpectralOutputBits N) hIm'
  ⟩


end ThreeTen
end DirichletDivisor
