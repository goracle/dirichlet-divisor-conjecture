module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralFloorGrid
public import DirichletDivisor.FrequencyLocalized.FixedPointBumpMassFourier
public import DirichletDivisor.FrequencyLocalized.HighBandKernelFixedPointSamples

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

/-- Maximum absolute signed-integer coordinate of a Gaussian fixed-point
word, viewed as a real number. -/
def highBandEtaSpectralCoordinateMagnitude (a : GFx) : ℝ :=
  max |(a.re : ℝ)| |(a.im : ℝ)|

/-- Project a coordinate bound from the maximum-coordinate envelope. -/
theorem highBandEtaSpectralCoordinateMagnitude_re_le
    (a : GFx) (B : ℝ)
    (h : highBandEtaSpectralCoordinateMagnitude a ≤ B) :
    |(a.re : ℝ)| ≤ B := by
  change max |(a.re : ℝ)| |(a.im : ℝ)| ≤ B at h
  exact (le_max_left _ _).trans h

/-- Project the imaginary-coordinate bound from the maximum-coordinate
envelope. -/
theorem highBandEtaSpectralCoordinateMagnitude_im_le
    (a : GFx) (B : ℝ)
    (h : highBandEtaSpectralCoordinateMagnitude a ≤ B) :
    |(a.im : ℝ)| ≤ B := by
  change max |(a.re : ℝ)| |(a.im : ℝ)| ≤ B at h
  exact (le_max_right _ _).trans h

/-- Real absolute-value triangle inequalities in explicit order. -/
theorem highBandEtaSpectralRealAbsAdd_le (x y : ℝ) :
    |x + y| ≤ |x| + |y| := by
  apply abs_le.mpr
  constructor
  · have hx : -|x| ≤ x := neg_abs_le x
    have hy : -|y| ≤ y := neg_abs_le y
    linarith
  · exact add_le_add (le_abs_self x) (le_abs_self y)

/-- The corresponding absolute-value bound for a difference. -/
theorem highBandEtaSpectralRealAbsSub_le (x y : ℝ) :
    |x - y| ≤ |x| + |y| := by
  calc
    |x - y| = |x + -y| := by congr 1; ring
    _ ≤ |x| + |-y| := highBandEtaSpectralRealAbsAdd_le x (-y)
    _ = |x| + |y| := by rw [abs_neg]

/-- Exact fixed-point addition adds coordinate magnitudes without
any rounding loss. -/
theorem highBandEtaSpectralCoordinateMagnitude_add_le
    (a b : GFx) (A B : ℝ)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤ A)
    (hb : highBandEtaSpectralCoordinateMagnitude b ≤ B) :
    highBandEtaSpectralCoordinateMagnitude (GFx.add a b) ≤ A + B := by
  have hAre := highBandEtaSpectralCoordinateMagnitude_re_le a A ha
  have hAim := highBandEtaSpectralCoordinateMagnitude_im_le a A ha
  have hBre := highBandEtaSpectralCoordinateMagnitude_re_le b B hb
  have hBim := highBandEtaSpectralCoordinateMagnitude_im_le b B hb
  unfold highBandEtaSpectralCoordinateMagnitude GFx.add
  apply max_le
  · exact (highBandEtaSpectralRealAbsAdd_le
      (a.re : ℝ) (b.re : ℝ)).trans (add_le_add hAre hBre)
  · exact (highBandEtaSpectralRealAbsAdd_le
      (a.im : ℝ) (b.im : ℝ)).trans (add_le_add hAim hBim)

/-- Exact subtraction obeys the same coordinate growth bound as addition. -/
theorem highBandEtaSpectralCoordinateMagnitude_sub_le
    (a b : GFx) (A B : ℝ)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤ A)
    (hb : highBandEtaSpectralCoordinateMagnitude b ≤ B) :
    highBandEtaSpectralCoordinateMagnitude (GFx.sub a b) ≤ A + B := by
  have hAre := highBandEtaSpectralCoordinateMagnitude_re_le a A ha
  have hAim := highBandEtaSpectralCoordinateMagnitude_im_le a A ha
  have hBre := highBandEtaSpectralCoordinateMagnitude_re_le b B hb
  have hBim := highBandEtaSpectralCoordinateMagnitude_im_le b B hb
  unfold highBandEtaSpectralCoordinateMagnitude GFx.sub
  apply max_le
  · exact (highBandEtaSpectralRealAbsSub_le
      (a.re : ℝ) (b.re : ℝ)).trans (add_le_add hAre hBre)
  · exact (highBandEtaSpectralRealAbsSub_le
      (a.im : ℝ) (b.im : ℝ)).trans (add_le_add hAim hBim)


/-- Coordinate growth of an exact finite sum of fixed-point words. The
bound is linear in the number of summands, with no hidden complex-norm
conversion factor. -/
theorem highBandEtaSpectralCoordinateMagnitude_rangeSum_le
    (L : ℕ) (terms : ℕ → GFx) (A : ℝ)
    (hA : 0 ≤ A)
    (hterms : ∀ j, j < L →
      highBandEtaSpectralCoordinateMagnitude (terms j) ≤ A) :
    highBandEtaSpectralCoordinateMagnitude
        (⟨(Finset.range L).sum (fun j => (terms j).re),
          (Finset.range L).sum (fun j => (terms j).im)⟩ : GFx) ≤
      (L : ℝ) * A := by
  induction L with
  | zero =>
      simp [highBandEtaSpectralCoordinateMagnitude]
  | succ L ih =>
      have hprev := ih (by
        intro j hj
        exact hterms j (by omega))
      have hlast := hterms L (by omega)
      have hprevRe :
          |(((Finset.range L).sum (fun j => (terms j).re) : ℤ) : ℝ)| ≤
            (L : ℝ) * A := by
        exact le_trans (le_max_left _ _)
          (by simpa [highBandEtaSpectralCoordinateMagnitude] using hprev)
      have hprevIm :
          |(((Finset.range L).sum (fun j => (terms j).im) : ℤ) : ℝ)| ≤
            (L : ℝ) * A := by
        exact le_trans (le_max_right _ _)
          (by simpa [highBandEtaSpectralCoordinateMagnitude] using hprev)
      have hlastRe : |((terms L).re : ℝ)| ≤ A :=
        highBandEtaSpectralCoordinateMagnitude_re_le (terms L) A hlast
      have hlastIm : |((terms L).im : ℝ)| ≤ A :=
        highBandEtaSpectralCoordinateMagnitude_im_le (terms L) A hlast
      have hReSum :
          (Finset.range (L + 1)).sum (fun j => (terms j).re) =
            (Finset.range L).sum (fun j => (terms j).re) + (terms L).re := by
        exact Finset.sum_range_succ _ _
      have hImSum :
          (Finset.range (L + 1)).sum (fun j => (terms j).im) =
            (Finset.range L).sum (fun j => (terms j).im) + (terms L).im := by
        exact Finset.sum_range_succ _ _
      have hRe :
          |((((Finset.range (L + 1)).sum
              (fun j => (terms j).re) : ℤ) : ℝ))| ≤
            ((L + 1 : ℕ) : ℝ) * A := by
        rw [hReSum, Int.cast_add]
        calc
          _ ≤ |(((Finset.range L).sum
                (fun j => (terms j).re) : ℤ) : ℝ)| +
              |((terms L).re : ℝ)| :=
            highBandEtaSpectralRealAbsAdd_le _ _
          _ ≤ (L : ℝ) * A + A := add_le_add hprevRe hlastRe
          _ = ((L + 1 : ℕ) : ℝ) * A := by push_cast; ring
      have hIm :
          |((((Finset.range (L + 1)).sum
              (fun j => (terms j).im) : ℤ) : ℝ))| ≤
            ((L + 1 : ℕ) : ℝ) * A := by
        rw [hImSum, Int.cast_add]
        calc
          _ ≤ |(((Finset.range L).sum
                (fun j => (terms j).im) : ℤ) : ℝ)| +
              |((terms L).im : ℝ)| :=
            highBandEtaSpectralRealAbsAdd_le _ _
          _ ≤ (L : ℝ) * A + A := add_le_add hprevIm hlastIm
          _ = ((L + 1 : ℕ) : ℝ) * A := by push_cast; ring
      unfold highBandEtaSpectralCoordinateMagnitude
      exact max_le hRe hIm

/-- The concrete spectral finite-mode accumulator has the same linear
coordinate bound as the generic range-sum constructor. -/
theorem highBandEtaSpectralFixedPointTermSum_coordinateMagnitude_le
    (q L : ℕ) (terms : ℕ → GFx) (A : ℝ)
    (hA : 0 ≤ A)
    (hterms : ∀ j, j < L →
      highBandEtaSpectralCoordinateMagnitude (terms j) ≤ A) :
    highBandEtaSpectralCoordinateMagnitude
        (highBandEtaSpectralFixedPointTermSum q L terms) ≤
      (L : ℝ) * A := by
  simpa [highBandEtaSpectralFixedPointTermSum] using
    highBandEtaSpectralCoordinateMagnitude_rangeSum_le L terms A hA hterms



/-- A norm bound on the represented complex value gives the
corresponding integer-coordinate bound at the fixed-point scale. -/
theorem highBandEtaSpectralCoordinateMagnitude_le_of_val_norm
    (p : ℕ) (a : GFx) (C : ℝ)
    (hval : ‖GFx.val p a‖ ≤ C) :
    highBandEtaSpectralCoordinateMagnitude a ≤
      C * (2 : ℝ) ^ p := by
  have hscale : 0 < (2 : ℝ) ^ p := by positivity
  have hRe :
      |(a.re : ℝ)| / (2 : ℝ) ^ p ≤ C := by
    calc
      |(a.re : ℝ)| / (2 : ℝ) ^ p =
          |(GFx.val p a).re| := by
            simp [GFx.val, abs_div, abs_of_pos hscale]
      _ ≤ ‖GFx.val p a‖ := Complex.abs_re_le_norm _
      _ ≤ C := hval
  have hIm :
      |(a.im : ℝ)| / (2 : ℝ) ^ p ≤ C := by
    calc
      |(a.im : ℝ)| / (2 : ℝ) ^ p =
          |(GFx.val p a).im| := by
            simp [GFx.val, abs_div, abs_of_pos hscale]
      _ ≤ ‖GFx.val p a‖ := Complex.abs_im_le_norm _
      _ ≤ C := hval
  have hRe' :
      |(a.re : ℝ)| ≤ C * (2 : ℝ) ^ p :=
    (div_le_iff₀ hscale).1 hRe
  have hIm' :
      |(a.im : ℝ)| ≤ C * (2 : ℝ) ^ p :=
    (div_le_iff₀ hscale).1 hIm
  unfold highBandEtaSpectralCoordinateMagnitude
  exact max_le hRe' hIm'

/-- The two raw integer numerators passed by GFx.mulR into
rounded division have an explicit quadratic coordinate bound. This records
the temporary integers before the output is rescaled by 2^p. -/
theorem highBandEtaSpectralMulRRawNumeratorMagnitude_le
    (p : ℕ) (a b : GFx) (A B : ℝ)
    (hA : 0 ≤ A) (hB : 0 ≤ B)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤
      A * (2 : ℝ) ^ p)
    (hb : highBandEtaSpectralCoordinateMagnitude b ≤
      B * (2 : ℝ) ^ p) :
    |((a.re * b.re - a.im * b.im : ℤ) : ℝ)| ≤
        2 * A * B * (2 : ℝ) ^ (2 * p) ∧
    |((a.re * b.im + a.im * b.re : ℤ) : ℝ)| ≤
        2 * A * B * (2 : ℝ) ^ (2 * p) := by
  let scale : ℝ := (2 : ℝ) ^ p
  have hAre := highBandEtaSpectralCoordinateMagnitude_re_le a (A * scale) ha
  have hAim := highBandEtaSpectralCoordinateMagnitude_im_le a (A * scale) ha
  have hBre := highBandEtaSpectralCoordinateMagnitude_re_le b (B * scale) hb
  have hBim := highBandEtaSpectralCoordinateMagnitude_im_le b (B * scale) hb
  have hmulRR :
      |(a.re : ℝ) * (b.re : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    have hAscale : 0 ≤ A * scale := mul_nonneg hA (by positivity)
    have hBscale : 0 ≤ B * scale := mul_nonneg hB (by positivity)
    exact mul_le_mul hAre hBre (abs_nonneg _)
      (mul_nonneg hAscale hBscale)
  have hmulII :
      |(a.im : ℝ) * (b.im : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    have hAscale : 0 ≤ A * scale := mul_nonneg hA (by positivity)
    have hBscale : 0 ≤ B * scale := mul_nonneg hB (by positivity)
    exact mul_le_mul hAim hBim (abs_nonneg _)
      (mul_nonneg hAscale hBscale)
  have hmulRI :
      |(a.re : ℝ) * (b.im : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    have hAscale : 0 ≤ A * scale := mul_nonneg hA (by positivity)
    have hBscale : 0 ≤ B * scale := mul_nonneg hB (by positivity)
    exact mul_le_mul hAre hBim (abs_nonneg _)
      (mul_nonneg hAscale hBscale)
  have hmulIR :
      |(a.im : ℝ) * (b.re : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    have hAscale : 0 ≤ A * scale := mul_nonneg hA (by positivity)
    have hBscale : 0 ≤ B * scale := mul_nonneg hB (by positivity)
    exact mul_le_mul hAim hBre (abs_nonneg _)
      (mul_nonneg hAscale hBscale)
  constructor
  · calc
      |((a.re * b.re - a.im * b.im : ℤ) : ℝ)|
          = |(a.re : ℝ) * (b.re : ℝ) -
              (a.im : ℝ) * (b.im : ℝ)| := by push_cast; rfl
      _ ≤ |(a.re : ℝ) * (b.re : ℝ)| +
            |(a.im : ℝ) * (b.im : ℝ)| := by
          exact highBandEtaSpectralRealAbsSub_le
            ((a.re : ℝ) * (b.re : ℝ))
            ((a.im : ℝ) * (b.im : ℝ))
      _ ≤ (A * scale) * (B * scale) +
            (A * scale) * (B * scale) :=
          add_le_add hmulRR hmulII
      _ = 2 * A * B * (scale * scale) := by ring
      _ = 2 * A * B * (2 : ℝ) ^ (2 * p) := by
        have hscaleSq : scale * scale = (2 : ℝ) ^ (2 * p) := by
          dsimp [scale]
          calc
            _ = (2 : ℝ) ^ (p + p) := by rw [← pow_add]
            _ = (2 : ℝ) ^ (2 * p) := by congr 1; omega
        rw [hscaleSq]
  · calc
      |((a.re * b.im + a.im * b.re : ℤ) : ℝ)|
          = |(a.re : ℝ) * (b.im : ℝ) +
              (a.im : ℝ) * (b.re : ℝ)| := by push_cast; rfl
      _ ≤ |(a.re : ℝ) * (b.im : ℝ)| +
            |(a.im : ℝ) * (b.re : ℝ)| :=
          highBandEtaSpectralRealAbsAdd_le _ _
      _ ≤ (A * scale) * (B * scale) +
            (A * scale) * (B * scale) :=
          add_le_add hmulRI hmulIR
      _ = 2 * A * B * (scale * scale) := by ring
      _ = 2 * A * B * (2 : ℝ) ^ (2 * p) := by
        have hscaleSq : scale * scale = (2 : ℝ) ^ (2 * p) := by
          dsimp [scale]
          calc
            _ = (2 : ℝ) ^ (p + p) := by rw [← pow_add]
            _ = (2 : ℝ) ^ (2 * p) := by congr 1; omega
        rw [hscaleSq]

/-- Raw numerator and denominator magnitudes for the nearest-integer
dyadic division used by GFx.rdiv. -/
theorem highBandEtaSpectralRdivRawMagnitude_bounds
    (x : ℤ) (p : ℕ) :
    |((2 * x + (2 : ℤ) ^ p : ℤ) : ℝ)| ≤
        2 * |(x : ℝ)| + (2 : ℝ) ^ p ∧
    |(((2 : ℤ) ^ (p + 1) : ℤ) : ℝ)| =
        (2 : ℝ) ^ (p + 1) := by
  constructor
  · calc
      |((2 * x + (2 : ℤ) ^ p : ℤ) : ℝ)|
          = |2 * (x : ℝ) + (2 : ℝ) ^ p| := by push_cast; rfl
      _ ≤ |2 * (x : ℝ)| + |(2 : ℝ) ^ p| :=
        highBandEtaSpectralRealAbsAdd_le _ _
      _ = 2 * |(x : ℝ)| + (2 : ℝ) ^ p := by
        rw [abs_mul, abs_of_pos (by norm_num : (0:ℝ)<2),
          abs_of_nonneg (by positivity : (0:ℝ)≤(2:ℝ)^p)]
  · norm_cast

/-- Raw numerator and denominator magnitudes for the nearest-integer
rational division used by GFx.rdivG. -/
theorem highBandEtaSpectralRdivGRawMagnitude_bounds
    (x d : ℤ) :
    |((2 * x + d : ℤ) : ℝ)| ≤
        2 * |(x : ℝ)| + |(d : ℝ)| ∧
    |((2 * d : ℤ) : ℝ)| = 2 * |(d : ℝ)| := by
  constructor
  · calc
      |((2 * x + d : ℤ) : ℝ)|
          = |2 * (x : ℝ) + (d : ℝ)| := by push_cast; rfl
      _ ≤ |2 * (x : ℝ)| + |(d : ℝ)| :=
        highBandEtaSpectralRealAbsAdd_le _ _
      _ = 2 * |(x : ℝ)| + |(d : ℝ)| := by
        rw [abs_mul, abs_of_pos (by norm_num : (0:ℝ)<2)]
  · norm_num [Int.cast_mul, abs_mul]

/-- Signed-integer storage width, counting zero as one bit.
For a signed integer x this is the binary width of its absolute value. -/
def highBandEtaSpectralSignedIntegerBitLength (x : ℤ) : ℕ :=
  Nat.log 2 x.natAbs + 1

/-- The width above is a genuine magnitude certificate. -/
theorem highBandEtaSpectralSignedIntegerBitLength_natAbs_lt_pow
    (x : ℤ) :
    x.natAbs < 2 ^ highBandEtaSpectralSignedIntegerBitLength x := by
  simpa [highBandEtaSpectralSignedIntegerBitLength] using
    (Nat.lt_pow_succ_log_self (by norm_num : 1 < 2) x.natAbs)

/-- A power-of-two magnitude bound gives an explicit signed-integer width. -/
theorem highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
    (x : ℤ) (w : ℕ)
    (h : |(x : ℝ)| ≤ (2 : ℝ) ^ w) :
    highBandEtaSpectralSignedIntegerBitLength x ≤ w + 1 := by
  have hnat : x.natAbs ≤ 2 ^ w := by
    have hcast : ((x.natAbs : ℕ) : ℝ) = |(x : ℝ)| := by
      rw [← Int.cast_abs, Int.abs_eq_natAbs]
      simp
    have h2 : ((x.natAbs : ℕ) : ℝ) ≤ ((2 ^ w : ℕ) : ℝ) := by
      rw [hcast]
      push_cast
      exact h
    exact_mod_cast h2
  have hlog : Nat.log 2 x.natAbs ≤ w := by
    calc
      Nat.log 2 x.natAbs ≤ Nat.log 2 (2 ^ w) :=
        Nat.log_mono_right hnat
      _ = w := Nat.log_pow (by norm_num : 1 < 2) w
  change Nat.log 2 x.natAbs + 1 ≤ w + 1
  omega

/-- Absorb a fixed natural coefficient into a logarithmic number of
additional binary bits. -/
theorem highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
    (x : ℤ) (C w : ℕ)
    (h : |(x : ℝ)| ≤ (C : ℝ) * (2 : ℝ) ^ w) :
    highBandEtaSpectralSignedIntegerBitLength x ≤
      w + Nat.clog 2 C + 1 := by
  have hC : (C : ℝ) ≤ (2 : ℝ) ^ Nat.clog 2 C := by
    exact_mod_cast (Nat.le_pow_clog Nat.one_lt_two C)
  have hscale :
      (C : ℝ) * (2 : ℝ) ^ w ≤
        (2 : ℝ) ^ (w + Nat.clog 2 C) := by
    calc
      (C : ℝ) * (2 : ℝ) ^ w ≤
          (2 : ℝ) ^ Nat.clog 2 C * (2 : ℝ) ^ w :=
        mul_le_mul_of_nonneg_right hC (by positivity)
      _ = (2 : ℝ) ^ (Nat.clog 2 C + w) := by
        rw [← pow_add]
      _ = (2 : ℝ) ^ (w + Nat.clog 2 C) := by
        congr 1
        omega
  exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
    x (w + Nat.clog 2 C) (h.trans hscale)

/-- Absorb the final rounding-unit additive term into one extra
binary coefficient bit. -/
theorem highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow_add_one
    (x : ℤ) (C p : ℕ)
    (h : |(x : ℝ)| ≤ (C : ℝ) * (2 : ℝ) ^ p + 1) :
    highBandEtaSpectralSignedIntegerBitLength x ≤
      p + Nat.clog 2 (C + 1) + 1 := by
  have hscale : (1 : ℝ) ≤ (2 : ℝ) ^ p :=
    one_le_pow₀ (by norm_num)
  have hbound :
      |(x : ℝ)| ≤ (C + 1 : ℕ) * (2 : ℝ) ^ p := by
    calc
      |(x : ℝ)| ≤ (C : ℝ) * (2 : ℝ) ^ p + 1 := h
      _ ≤ (C : ℝ) * (2 : ℝ) ^ p + (2 : ℝ) ^ p := by
        nlinarith [hscale]
      _ = (C + 1 : ℕ) * (2 : ℝ) ^ p := by
        push_cast
        ring
  exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
    x (C + 1) p hbound

/-- The exact integer product temporary has width at most the sum of
the operand precisions plus the logarithmic coefficient overhead. -/
theorem highBandEtaSpectralIntegerProductBitLength_le
    (x y : ℤ) (C D p : ℕ)
    (hx : |(x : ℝ)| ≤ (C : ℝ) * (2 : ℝ) ^ p)
    (hy : |(y : ℝ)| ≤ (D : ℝ) * (2 : ℝ) ^ p) :
    highBandEtaSpectralSignedIntegerBitLength (x * y) ≤
      2 * p + Nat.clog 2 (C * D) + 1 := by
  have hprod :
      |((x * y : ℤ) : ℝ)| ≤
        (C * D : ℝ) * (2 : ℝ) ^ (2 * p) := by
    calc
      |((x * y : ℤ) : ℝ)| =
          |(x : ℝ)| * |(y : ℝ)| := by
            rw [Int.cast_mul, abs_mul]
      _ ≤ ((C : ℝ) * (2 : ℝ) ^ p) *
            ((D : ℝ) * (2 : ℝ) ^ p) :=
        mul_le_mul hx hy (abs_nonneg _) (by positivity)
      _ = (C * D : ℝ) * ((2 : ℝ) ^ p * (2 : ℝ) ^ p) := by
        ring
      _ = (C * D : ℝ) * (2 : ℝ) ^ (p + p) := by
        rw [← pow_add]
      _ = (C * D : ℝ) * (2 : ℝ) ^ (2 * p) := by
        rw [show p + p = 2 * p by omega]
  exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
    (x * y) (C * D) (2 * p) (by push_cast at hprod ⊢; exact hprod)

/-- Exact integer addition has no precision loss: two coordinates
bounded by C·2^p and D·2^p produce a sum coordinate bounded by
(C+D)·2^p, hence an explicit signed bit width. -/
theorem highBandEtaSpectralIntegerAddBitLength_le
    (x y : ℤ) (C D p : ℕ)
    (hx : |(x : ℝ)| ≤ (C : ℝ) * (2 : ℝ) ^ p)
    (hy : |(y : ℝ)| ≤ (D : ℝ) * (2 : ℝ) ^ p) :
    highBandEtaSpectralSignedIntegerBitLength (x + y) ≤
      p + Nat.clog 2 (C + D) + 1 := by
  have hsum :
      |((x + y : ℤ) : ℝ)| ≤
        (C + D : ℕ) * (2 : ℝ) ^ p := by
    calc
      |((x + y : ℤ) : ℝ)| =
          |(x : ℝ) + (y : ℝ)| := by push_cast; rfl
      _ ≤ |(x : ℝ)| + |(y : ℝ)| :=
        highBandEtaSpectralRealAbsAdd_le _ _
      _ ≤ (C : ℝ) * (2 : ℝ) ^ p +
            (D : ℝ) * (2 : ℝ) ^ p := add_le_add hx hy
      _ = (C + D : ℕ) * (2 : ℝ) ^ p := by
        push_cast
        ring
  exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
    (x + y) (C + D) p hsum

/-- Exact integer subtraction has the same additive coordinate envelope. -/
theorem highBandEtaSpectralIntegerSubBitLength_le
    (x y : ℤ) (C D p : ℕ)
    (hx : |(x : ℝ)| ≤ (C : ℝ) * (2 : ℝ) ^ p)
    (hy : |(y : ℝ)| ≤ (D : ℝ) * (2 : ℝ) ^ p) :
    highBandEtaSpectralSignedIntegerBitLength (x - y) ≤
      p + Nat.clog 2 (C + D) + 1 := by
  have hsub :
      |((x - y : ℤ) : ℝ)| ≤
        (C + D : ℕ) * (2 : ℝ) ^ p := by
    calc
      |((x - y : ℤ) : ℝ)| =
          |(x : ℝ) - (y : ℝ)| := by push_cast; rfl
      _ ≤ |(x : ℝ)| + |(y : ℝ)| :=
        highBandEtaSpectralRealAbsSub_le (x : ℝ) (y : ℝ)
      _ ≤ (C : ℝ) * (2 : ℝ) ^ p +
            (D : ℝ) * (2 : ℝ) ^ p := add_le_add hx hy
      _ = (C + D : ℕ) * (2 : ℝ) ^ p := by
        push_cast
        ring
  exact highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
    (x - y) (C + D) p hsub

abbrev highBandEtaSpectralAddBitLengths
    (p : ℕ) (a b : GFx) (A B : ℕ) : Prop :=
  highBandEtaSpectralSignedIntegerBitLength (GFx.add a b).re ≤
        p + Nat.clog 2 (A + B) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (GFx.add a b).im ≤
        p + Nat.clog 2 (A + B) + 1

/-- Bit-width propagation for an exact Gaussian fixed-point addition. -/
theorem highBandEtaSpectralCoordinateMagnitude_addBitLengths_le
    (p : ℕ) (a b : GFx) (A B : ℕ)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤
      (A : ℝ) * (2 : ℝ) ^ p)
    (hb : highBandEtaSpectralCoordinateMagnitude b ≤
      (B : ℝ) * (2 : ℝ) ^ p) :
    highBandEtaSpectralAddBitLengths p a b A B := by
  have hadd :=
    highBandEtaSpectralCoordinateMagnitude_add_le
      a b ((A : ℝ) * (2 : ℝ) ^ p) ((B : ℝ) * (2 : ℝ) ^ p) ha hb
  have hRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (GFx.add a b)
      (((A : ℝ) * (2 : ℝ) ^ p) +
        (B : ℝ) * (2 : ℝ) ^ p) hadd
  have hIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (GFx.add a b)
      (((A : ℝ) * (2 : ℝ) ^ p) +
        (B : ℝ) * (2 : ℝ) ^ p) hadd
  have hRe' :
      |((GFx.add a b).re : ℝ)| ≤
        (A + B : ℕ) * (2 : ℝ) ^ p := by
    calc
      _ ≤ (A : ℝ) * (2 : ℝ) ^ p +
            (B : ℝ) * (2 : ℝ) ^ p := hRe
      _ = (A + B : ℕ) * (2 : ℝ) ^ p := by
        push_cast
        ring
  have hIm' :
      |((GFx.add a b).im : ℝ)| ≤
        (A + B : ℕ) * (2 : ℝ) ^ p := by
    calc
      _ ≤ (A : ℝ) * (2 : ℝ) ^ p +
            (B : ℝ) * (2 : ℝ) ^ p := hIm
      _ = (A + B : ℕ) * (2 : ℝ) ^ p := by
        push_cast
        ring
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (GFx.add a b).re (A + B) p hRe',
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (GFx.add a b).im (A + B) p hIm'
  ⟩

/-- Bit-width propagation for exact Gaussian fixed-point subtraction. -/
theorem highBandEtaSpectralCoordinateMagnitude_subBitLengths_le
    (p : ℕ) (a b : GFx) (A B : ℕ)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤
      (A : ℝ) * (2 : ℝ) ^ p)
    (hb : highBandEtaSpectralCoordinateMagnitude b ≤
      (B : ℝ) * (2 : ℝ) ^ p) :
    highBandEtaSpectralSignedIntegerBitLength (GFx.sub a b).re ≤
        p + Nat.clog 2 (A + B) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (GFx.sub a b).im ≤
        p + Nat.clog 2 (A + B) + 1 := by
  have hsub :=
    highBandEtaSpectralCoordinateMagnitude_sub_le
      a b ((A : ℝ) * (2 : ℝ) ^ p) ((B : ℝ) * (2 : ℝ) ^ p) ha hb
  have hRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (GFx.sub a b)
      (((A : ℝ) * (2 : ℝ) ^ p) +
        (B : ℝ) * (2 : ℝ) ^ p) hsub
  have hIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (GFx.sub a b)
      (((A : ℝ) * (2 : ℝ) ^ p) +
        (B : ℝ) * (2 : ℝ) ^ p) hsub
  have hRe' :
      |((GFx.sub a b).re : ℝ)| ≤
        (A + B : ℕ) * (2 : ℝ) ^ p := by
    calc
      _ ≤ (A : ℝ) * (2 : ℝ) ^ p +
            (B : ℝ) * (2 : ℝ) ^ p := hRe
      _ = (A + B : ℕ) * (2 : ℝ) ^ p := by
        push_cast
        ring
  have hIm' :
      |((GFx.sub a b).im : ℝ)| ≤
        (A + B : ℕ) * (2 : ℝ) ^ p := by
    calc
      _ ≤ (A : ℝ) * (2 : ℝ) ^ p +
            (B : ℝ) * (2 : ℝ) ^ p := hIm
      _ = (A + B : ℕ) * (2 : ℝ) ^ p := by
        push_cast
        ring
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (GFx.sub a b).re (A + B) p hRe',
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (GFx.sub a b).im (A + B) p hIm'
  ⟩

/-- The numerator passed to GFx.rdiv includes the rounding bias 2^p.
If its input is bounded at the (possibly larger) scale 2^q, with p≤q,
both this numerator and the exact power-of-two denominator have explicit
integer widths. -/
theorem highBandEtaSpectralRdivRawBitLength_bounds_of_input
    (x : ℤ) (C p q : ℕ) (hpq : p ≤ q)
    (hx : |(x : ℝ)| ≤ (C : ℝ) * (2 : ℝ) ^ q) :
    highBandEtaSpectralSignedIntegerBitLength
        (2 * x + (2 : ℤ) ^ p) ≤
      q + Nat.clog 2 (2 * C + 1) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        ((2 : ℤ) ^ (p + 1)) ≤ p + 2 := by
  have hraw := highBandEtaSpectralRdivRawMagnitude_bounds x p
  have hpqPow : (2 : ℝ) ^ p ≤ (2 : ℝ) ^ q := by
    exact_mod_cast
      (Nat.pow_le_pow_right (by norm_num : 0 < 2) hpq)
  have hnum :
      |((2 * x + (2 : ℤ) ^ p : ℤ) : ℝ)| ≤
        (2 * C + 1 : ℕ) * (2 : ℝ) ^ q := by
    calc
      _ ≤ 2 * |(x : ℝ)| + (2 : ℝ) ^ p := hraw.1
      _ ≤ 2 * ((C : ℝ) * (2 : ℝ) ^ q) +
            (2 : ℝ) ^ q := by
        nlinarith [hx, hpqPow]
      _ = (2 * C + 1 : ℕ) * (2 : ℝ) ^ q := by
        push_cast
        ring
  have hden :
      |(((2 : ℤ) ^ (p + 1) : ℤ) : ℝ)| ≤
        (2 : ℝ) ^ (p + 1) := by
    rw [hraw.2]
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (2 * x + (2 : ℤ) ^ p) (2 * C + 1) q hnum,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      ((2 : ℤ) ^ (p + 1)) (p + 1) hden
  ⟩

/-- The generic rational rounded division has explicit widths for its raw
biased numerator and doubled-denominator temporaries. -/
theorem highBandEtaSpectralRdivGRawBitLength_bounds
    (x d : ℤ) (Cx Cd q : ℕ)
    (hx : |(x : ℝ)| ≤ (Cx : ℝ) * (2 : ℝ) ^ q)
    (hd : |(d : ℝ)| ≤ (Cd : ℝ) * (2 : ℝ) ^ q) :
    highBandEtaSpectralSignedIntegerBitLength (2 * x + d) ≤
      q + Nat.clog 2 (2 * Cx + Cd) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (2 * d) ≤
      q + Nat.clog 2 (2 * Cd) + 1 := by
  have hraw := highBandEtaSpectralRdivGRawMagnitude_bounds x d
  have hnum :
      |((2 * x + d : ℤ) : ℝ)| ≤
        (2 * Cx + Cd : ℕ) * (2 : ℝ) ^ q := by
    calc
      _ ≤ 2 * |(x : ℝ)| + |(d : ℝ)| := hraw.1
      _ ≤ 2 * ((Cx : ℝ) * (2 : ℝ) ^ q) +
            (Cd : ℝ) * (2 : ℝ) ^ q := by
        nlinarith [hx, hd]
      _ = (2 * Cx + Cd : ℕ) * (2 : ℝ) ^ q := by
        push_cast
        ring
  have hden :
      |((2 * d : ℤ) : ℝ)| ≤
        (2 * Cd : ℕ) * (2 : ℝ) ^ q := by
    calc
      _ = 2 * |(d : ℝ)| := hraw.2
      _ ≤ 2 * ((Cd : ℝ) * (2 : ℝ) ^ q) := by
        nlinarith [hd]
      _ = (2 * Cd : ℕ) * (2 : ℝ) ^ q := by
        push_cast
        ring
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (2 * x + d) (2 * Cx + Cd) q hnum,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (2 * d) (2 * Cd) q hden
  ⟩

abbrev highBandEtaSpectralBumpMassGridNumeratorRawBitLengths
    (r pArg j : ℕ) : Prop :=
    highBandEtaSpectralSignedIntegerBitLength ((2 : ℤ) ^ r) ≤ r + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (j : ℤ) ≤ r + 2 ∧
    highBandEtaSpectralSignedIntegerBitLength (-((2 : ℤ) ^ r)) ≤ r + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (-((2 : ℤ) ^ r) + (j : ℤ)) ≤ r + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        ((2 : ℤ) ^ (pArg - r)) ≤ pArg - r + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (GFx.bumpMassGridNumerator r pArg j) ≤ pArg + 1

/-- Raw-width ledger for constructing the integer numerator of a
dyadic mass-grid point. The factors are the signed displacement j-2^r
and the dyadic scale 2^(p-r); their product is the actual numerator U. -/
theorem highBandEtaSpectralBumpMassGridNumeratorRawBitLengths_le
    (r pArg j : ℕ) (hrArg : r ≤ pArg)
    (hj : j < 2 ^ (r + 1)) :
    highBandEtaSpectralBumpMassGridNumeratorRawBitLengths r pArg j := by
  let a : ℤ := -((2 : ℤ) ^ r) + (j : ℤ)
  let b : ℤ := (2 : ℤ) ^ (pArg - r)
  have hpow : (2 : ℤ) ^ (r + 1) = 2 * (2 : ℤ) ^ r := by
    rw [pow_succ]
    ring
  have hjnonneg : 0 ≤ (j : ℤ) := by positivity
  have hjupper : (j : ℤ) ≤ (2 : ℤ) ^ (r + 1) := by
    exact_mod_cast (Nat.le_of_lt hj)
  have hjupper' : (j : ℤ) ≤ 2 * (2 : ℤ) ^ r := by
    rw [hpow] at hjupper
    exact hjupper
  have haBounds :
      -((2 : ℤ) ^ r) ≤ a ∧ a ≤ (2 : ℤ) ^ r := by
    dsimp [a]
    constructor <;> omega
  have haReal : |(a : ℝ)| ≤ (2 : ℝ) ^ r := by
    have hlo : -(2 : ℝ) ^ r ≤ (a : ℝ) := by exact_mod_cast haBounds.1
    have hhi : (a : ℝ) ≤ (2 : ℝ) ^ r := by exact_mod_cast haBounds.2
    exact abs_le.mpr ⟨hlo, hhi⟩
  have hbReal : |(b : ℝ)| ≤ (2 : ℝ) ^ (pArg - r) := by
    dsimp [b]
    rw [Int.cast_pow, Int.cast_ofNat, abs_of_nonneg (by positivity)]
  have hprodReal :
      |((a * b : ℤ) : ℝ)| ≤ (2 : ℝ) ^ pArg := by
    calc
      _ = |(a : ℝ)| * |(b : ℝ)| := by
        rw [Int.cast_mul, abs_mul]
      _ ≤ (2 : ℝ) ^ r * (2 : ℝ) ^ (pArg - r) :=
        mul_le_mul haReal hbReal (abs_nonneg _) (by positivity)
      _ = (2 : ℝ) ^ (r + (pArg - r)) := by rw [← pow_add]
      _ = (2 : ℝ) ^ pArg := by
        congr 1
        exact Nat.add_sub_of_le hrArg
  have hpowR :
      |(((2 : ℤ) ^ r : ℤ) : ℝ)| ≤ (2 : ℝ) ^ r := by
    rw [Int.cast_pow, Int.cast_ofNat, abs_of_nonneg (by positivity)]
  have hjR :
      |((j : ℤ) : ℝ)| ≤ (2 : ℝ) ^ (r + 1) := by
    rw [Int.cast_natCast, abs_of_nonneg (by positivity)]
    exact_mod_cast (Nat.le_of_lt hj)
  have hnegR :
      |(( -((2 : ℤ) ^ r) : ℤ) : ℝ)| ≤ (2 : ℝ) ^ r := by
    rw [Int.cast_neg, abs_neg]
    exact hpowR
  have haBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow a r haReal
  have hpowBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      ((2 : ℤ) ^ r) r hpowR
  have hjBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (j : ℤ) (r + 1) hjR
  have hnegBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (-((2 : ℤ) ^ r)) r hnegR
  have hbBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      b (pArg - r) hbReal
  have hUBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (GFx.bumpMassGridNumerator r pArg j) pArg (by
        simpa [a, b, GFx.bumpMassGridNumerator] using hprodReal)
  exact ⟨hpowBits, by omega, hnegBits, haBits, hbBits, hUBits⟩

abbrev highBandEtaSpectralRdivGRawBitLengths
    (x d : ℤ) (Cx Cd q : ℕ) : Prop :=
    highBandEtaSpectralSignedIntegerBitLength (2 * x + d) ≤
      q + Nat.clog 2 (2 * Cx + Cd) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (2 * d) ≤
      q + Nat.clog 2 (2 * Cd) + 1

abbrev highBandEtaSpectralBumpDyadicExponentRawBitLengths
    (p q : ℕ) (U : ℤ) : Prop :=
    highBandEtaSpectralSignedIntegerBitLength U ≤ p + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength ((2 : ℤ) ^ (2 * p)) ≤
      2 * p + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (U * U) ≤ 2 * p + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (GFx.bumpDyadicDenominator p U) ≤
      2 * p + Nat.clog 2 2 + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength ((2 : ℤ) ^ q) ≤ q + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * (-((2 : ℤ) ^ q))) ≤ q + 2 ∧
    highBandEtaSpectralRdivGRawBitLengths
      (-((2 : ℤ) ^ q)) (GFx.bumpDyadicDenominator p U) 1 1 q ∧
    highBandEtaSpectralSignedIntegerBitLength
        (GFx.bumpDyadicExponentNumerator p q U) ≤ q + 1

/-- Raw-width ledger for the rounded exponent division in one dyadic
bump sample. It includes the grid numerator, its square, the exact positive
denominator 2^(2p)-U^2, the negated 2^q dividend, the doubled dividend,
both temporaries of rdivG, and the returned exponent integer. -/
theorem highBandEtaSpectralBumpDyadicExponentRawBitLengths_le
    (p q : ℕ) (U : ℤ)
    (hqp : 2 * p ≤ q)
    (hU : U * U < (2 : ℤ) ^ (2 * p))
    (hUabs : |(U : ℝ)| ≤ (2 : ℝ) ^ p) :
    highBandEtaSpectralBumpDyadicExponentRawBitLengths p q U := by
  have hpowCast (n : ℕ) :
      (((2 : ℤ) ^ n : ℤ) : ℝ) = (2 : ℝ) ^ n := by
    push_cast
    rfl
  have hUbits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      U p hUabs
  have hAabs :
      |(((2 : ℤ) ^ (2 * p) : ℤ) : ℝ)| ≤
        (1 : ℝ) * (2 : ℝ) ^ (2 * p) := by
    rw [hpowCast, abs_of_nonneg (by positivity), one_mul]
  have hUsqAbs :
      |((U * U : ℤ) : ℝ)| ≤
        (1 : ℝ) * (2 : ℝ) ^ (2 * p) := by
    calc
      _ = |(U : ℝ)| * |(U : ℝ)| := by
        rw [Int.cast_mul, abs_mul]
      _ ≤ (2 : ℝ) ^ p * (2 : ℝ) ^ p :=
        mul_le_mul hUabs hUabs (abs_nonneg _) (by positivity)
      _ = (1 : ℝ) * (2 : ℝ) ^ (2 * p) := by
        rw [show 2 * p = p + p by omega, ← pow_add]
        ring
  have hAbits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      ((2 : ℤ) ^ (2 * p)) (2 * p) (by simpa using hAabs)
  have hUsqBits :=
    highBandEtaSpectralIntegerProductBitLength_le
      U U 1 1 p (by simpa using hUabs) (by simpa using hUabs)
  have hDbits :=
    highBandEtaSpectralIntegerSubBitLength_le
      ((2 : ℤ) ^ (2 * p)) (U * U) 1 1 (2 * p)
      (by simpa using hAabs) (by simpa using hUsqAbs)
  have hqabs :
      |(((2 : ℤ) ^ q : ℤ) : ℝ)| ≤ (1 : ℝ) * (2 : ℝ) ^ q := by
    rw [hpowCast, abs_of_nonneg (by positivity), one_mul]
  have hqbits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      ((2 : ℤ) ^ q) q (by simpa using hqabs)
  have h2xabs :
      |((2 * (-((2 : ℤ) ^ q)) : ℤ) : ℝ)| ≤
        (2 : ℝ) ^ (q + 1) := by
    have heq :
        (2 * (-((2 : ℤ) ^ q)) : ℤ) =
          -((2 : ℤ) ^ (q + 1)) := by
      rw [pow_succ]
      ring
    rw [heq, Int.cast_neg, abs_neg, hpowCast,
      abs_of_nonneg (by positivity)]
  have h2xbits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (2 * (-((2 : ℤ) ^ q))) (q + 1) h2xabs
  have hdivRaw :=
    highBandEtaSpectralRdivGRawBitLength_bounds
      (-((2 : ℤ) ^ q)) (GFx.bumpDyadicDenominator p U) 1 1 q
      (by
        have hcast := hpowCast q
        rw [Int.cast_neg, hcast, abs_neg,
          abs_of_nonneg (by positivity)]
        norm_num)
      (by
        let D : ℤ := GFx.bumpDyadicDenominator p U
        have hDpos : 0 < D := by
          exact GFx.bumpDyadicDenominator_pos p U hU
        have hpowNat : 2 ^ (2 * p) ≤ 2 ^ q :=
          Nat.pow_le_pow_right (by norm_num : 0 < 2) hqp
        have hpowInt : (2 : ℤ) ^ (2 * p) ≤ (2 : ℤ) ^ q := by
          exact_mod_cast hpowNat
        have hUsqNonneg : 0 ≤ U * U := mul_self_nonneg U
        have hDle : D ≤ (2 : ℤ) ^ q := by
          dsimp [D, GFx.bumpDyadicDenominator]
          omega
        have hDreal : |(D : ℝ)| ≤ (1 : ℝ) * (2 : ℝ) ^ q := by
          rw [abs_of_nonneg (by exact_mod_cast hDpos.le), one_mul]
          exact_mod_cast hDle
        simpa [D] using hDreal)
  have hnumBound :=
    GFx.bumpDyadicExponentNumerator_bounds p q U hqp hU
  have hTbits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (GFx.bumpDyadicExponentNumerator p q U) q (by
        simpa using hnumBound.1)
  exact ⟨hUbits, hAbits, hUsqBits, hDbits, hqbits, h2xbits,
    hdivRaw, hTbits⟩

abbrev highBandEtaSpectralMulRRawBitLengths
    (p : ℕ) (a b : GFx) (A B : ℕ) : Prop :=
    highBandEtaSpectralSignedIntegerBitLength (a.re * b.re) ≤
        2 * p + Nat.clog 2 (A * B) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (a.im * b.im) ≤
        2 * p + Nat.clog 2 (A * B) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (a.re * b.im) ≤
        2 * p + Nat.clog 2 (A * B) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (a.im * b.re) ≤
        2 * p + Nat.clog 2 (A * B) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (a.re * b.re - a.im * b.im) ≤
        2 * p + Nat.clog 2 (2 * A * B) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (a.re * b.im + a.im * b.re) ≤
        2 * p + Nat.clog 2 (2 * A * B) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * (a.re * b.re - a.im * b.im) + (2 : ℤ) ^ p) ≤
        2 * p + Nat.clog 2 (2 * (2 * A * B) + 1) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * (a.re * b.im + a.im * b.re) + (2 : ℤ) ^ p) ≤
        2 * p + Nat.clog 2 (2 * (2 * A * B) + 1) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        ((2 : ℤ) ^ (p + 1)) ≤ p + 2

/-- Every integer temporary in one GFx.mulR operation has an explicit
binary width. The statement includes the four coordinate products, the
real and imaginary product numerators, the two rounding-bias numerators,
and their shared dyadic denominator. -/
theorem highBandEtaSpectralMulRRawBitLengths_le
    (p : ℕ) (a b : GFx) (A B : ℕ)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤
      (A : ℝ) * (2 : ℝ) ^ p)
    (hb : highBandEtaSpectralCoordinateMagnitude b ≤
      (B : ℝ) * (2 : ℝ) ^ p) :
    highBandEtaSpectralMulRRawBitLengths p a b A B := by
  have hAre :=
    highBandEtaSpectralCoordinateMagnitude_re_le a
      ((A : ℝ) * (2 : ℝ) ^ p) ha
  have hAim :=
    highBandEtaSpectralCoordinateMagnitude_im_le a
      ((A : ℝ) * (2 : ℝ) ^ p) ha
  have hBre :=
    highBandEtaSpectralCoordinateMagnitude_re_le b
      ((B : ℝ) * (2 : ℝ) ^ p) hb
  have hBim :=
    highBandEtaSpectralCoordinateMagnitude_im_le b
      ((B : ℝ) * (2 : ℝ) ^ p) hb
  have hprodRR :=
    highBandEtaSpectralIntegerProductBitLength_le
      a.re b.re A B p hAre hBre
  have hprodII :=
    highBandEtaSpectralIntegerProductBitLength_le
      a.im b.im A B p hAim hBim
  have hprodRI :=
    highBandEtaSpectralIntegerProductBitLength_le
      a.re b.im A B p hAre hBim
  have hprodIR :=
    highBandEtaSpectralIntegerProductBitLength_le
      a.im b.re A B p hAim hBre
  have hraw :=
    highBandEtaSpectralMulRRawNumeratorMagnitude_le
      p a b (A : ℝ) (B : ℝ) (by positivity) (by positivity) ha hb
  have hrawRe :
      |((a.re * b.re - a.im * b.im : ℤ) : ℝ)| ≤
        (2 * A * B : ℕ) * (2 : ℝ) ^ (2 * p) := by
    calc
      _ ≤ 2 * (A : ℝ) * (B : ℝ) * (2 : ℝ) ^ (2 * p) := hraw.1
      _ = (2 * A * B : ℕ) * (2 : ℝ) ^ (2 * p) := by
        push_cast
        ring
  have hrawIm :
      |((a.re * b.im + a.im * b.re : ℤ) : ℝ)| ≤
        (2 * A * B : ℕ) * (2 : ℝ) ^ (2 * p) := by
    calc
      _ ≤ 2 * (A : ℝ) * (B : ℝ) * (2 : ℝ) ^ (2 * p) := hraw.2
      _ = (2 * A * B : ℕ) * (2 : ℝ) ^ (2 * p) := by
        push_cast
        ring
  have hrawReBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (a.re * b.re - a.im * b.im) (2 * A * B) (2 * p) hrawRe
  have hrawImBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (a.re * b.im + a.im * b.re) (2 * A * B) (2 * p) hrawIm
  have hdivRe :=
    highBandEtaSpectralRdivRawBitLength_bounds_of_input
      (a.re * b.re - a.im * b.im) (2 * A * B) p (2 * p)
      (by omega) hrawRe
  have hdivIm :=
    highBandEtaSpectralRdivRawBitLength_bounds_of_input
      (a.re * b.im + a.im * b.re) (2 * A * B) p (2 * p)
      (by omega) hrawIm
  exact ⟨hprodRR, hprodII, hprodRI, hprodIR, hrawReBits, hrawImBits,
    hdivRe.1, hdivIm.1, hdivRe.2⟩

/-- The rounded integer division used by GFx has an explicit magnitude
bound: its output is at most |x|/2^p plus one. -/
theorem highBandEtaSpectralRdivAbs_le (x : ℤ) (p : ℕ) :
    |((GFx.rdiv x p : ℤ) : ℝ)| ≤
      |(x : ℝ)| / (2 : ℝ) ^ p + 1 := by
  have hround := GFx.rdiv_error x p
  have hscale : 0 < (2 : ℝ) ^ p := by positivity
  have htriangle :
      |((GFx.rdiv x p : ℤ) : ℝ)| ≤
        |((GFx.rdiv x p : ℤ) : ℝ) - (x : ℝ) / (2 : ℝ) ^ p| +
          |(x : ℝ) / (2 : ℝ) ^ p| := by
    calc
      |((GFx.rdiv x p : ℤ) : ℝ)|
          = |(((GFx.rdiv x p : ℤ) : ℝ) - (x : ℝ) / (2 : ℝ) ^ p) +
              (x : ℝ) / (2 : ℝ) ^ p| := by congr 1 <;> ring
      _ ≤ _ := highBandEtaSpectralRealAbsAdd_le _ _
  have hdiv :
      |(x : ℝ) / (2 : ℝ) ^ p| =
        |(x : ℝ)| / (2 : ℝ) ^ p := by
    rw [abs_div, abs_of_pos hscale]
  calc
    |((GFx.rdiv x p : ℤ) : ℝ)|
        ≤ |((GFx.rdiv x p : ℤ) : ℝ) - (x : ℝ) / (2 : ℝ) ^ p| +
            |(x : ℝ) / (2 : ℝ) ^ p| := htriangle
    _ ≤ (1 / 2 : ℝ) + |(x : ℝ) / (2 : ℝ) ^ p :=
      add_le_add hround le_rfl
    _ = |(x : ℝ)| / (2 : ℝ) ^ p + 1 / 2 := by rw [hdiv]
    _ ≤ |(x : ℝ)| / (2 : ℝ) ^ p + 1 := by nlinarith

theorem highBandEtaSpectralRdivGAbs_le
    (x d : ℤ) (hd : 0 < d) :
    |((GFx.rdivG x d : ℤ) : ℝ)| ≤
      |(x : ℝ)| / (d : ℝ) + 1 := by
  have hround := GFx.rdivG_error x d hd
  have hdR : 0 < (d : ℝ) := by exact_mod_cast hd
  have htriangle :
      |((GFx.rdivG x d : ℤ) : ℝ)| ≤
        |((GFx.rdivG x d : ℤ) : ℝ) - (x : ℝ) / (d : ℝ)| +
          |(x : ℝ) / (d : ℝ)| := by
    calc
      |((GFx.rdivG x d : ℤ) : ℝ)|
          = |(((GFx.rdivG x d : ℤ) : ℝ) - (x : ℝ) / (d : ℝ)) +
              (x : ℝ) / (d : ℝ)| := by congr 1 <;> ring
      _ ≤ _ := highBandEtaSpectralRealAbsAdd_le _ _
  have hdiv :
      |(x : ℝ) / (d : ℝ)| = |(x : ℝ)| / (d : ℝ) := by
    rw [abs_div, abs_of_pos hdR]
  calc
    |((GFx.rdivG x d : ℤ) : ℝ)|
        ≤ |((GFx.rdivG x d : ℤ) : ℝ) - (x : ℝ) / (d : ℝ)| +
            |(x : ℝ) / (d : ℝ)| := htriangle
    _ ≤ (1 / 2 : ℝ) + |(x : ℝ) / (d : ℝ)| :=
      add_le_add hround le_rfl
    _ = (1 / 2 : ℝ) + |(x : ℝ)| / (d : ℝ) := by rw [hdiv]
    _ ≤ |(x : ℝ)| / (d : ℝ) + 1 := by nlinarith

/-- One rounded complex multiplication preserves a linear fixed-point
coordinate bound. If both inputs have O(2^p)-sized coordinates, then the
output coordinates also have O(2^p) size, with the exact quadratic
constant shown here. -/
theorem highBandEtaSpectralCoordinateMagnitude_mulR_le
    (p : ℕ) (a b : GFx) (A B : ℝ)
    (hA : 0 ≤ A) (hB : 0 ≤ B)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤
      A * (2 : ℝ) ^ p)
    (hb : highBandEtaSpectralCoordinateMagnitude b ≤
      B * (2 : ℝ) ^ p) :
    highBandEtaSpectralCoordinateMagnitude (GFx.mulR p a b) ≤
      2 * A * B * (2 : ℝ) ^ p + 1 := by
  let scale : ℝ := (2 : ℝ) ^ p
  have hscale : 0 < scale := by dsimp [scale]; positivity
  have hAre := highBandEtaSpectralCoordinateMagnitude_re_le a (A * scale) ha
  have hAim := highBandEtaSpectralCoordinateMagnitude_im_le a (A * scale) ha
  have hBre := highBandEtaSpectralCoordinateMagnitude_re_le b (B * scale) hb
  have hBim := highBandEtaSpectralCoordinateMagnitude_im_le b (B * scale) hb
  have hmulRR :
      |(a.re : ℝ) * (b.re : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    exact mul_le_mul hAre hBre (abs_nonneg _)
      (mul_nonneg (mul_nonneg hA hscale.le)
        (mul_nonneg hB hscale.le))
  have hmulII :
      |(a.im : ℝ) * (b.im : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    exact mul_le_mul hAim hBim (abs_nonneg _)
      (mul_nonneg (mul_nonneg hA hscale.le)
        (mul_nonneg hB hscale.le))
  have hmulRI :
      |(a.re : ℝ) * (b.im : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    exact mul_le_mul hAre hBim (abs_nonneg _)
      (mul_nonneg (mul_nonneg hA hscale.le)
        (mul_nonneg hB hscale.le))
  have hmulIR :
      |(a.im : ℝ) * (b.re : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    exact mul_le_mul hAim hBre (abs_nonneg _)
      (mul_nonneg (mul_nonneg hA hscale.le)
        (mul_nonneg hB hscale.le))
  have hnumRe :
      |((a.re * b.re - a.im * b.im : ℤ) : ℝ)| ≤
        2 * A * B * scale ^ 2 := by
    calc
      |((a.re * b.re - a.im * b.im : ℤ) : ℝ)|
          = |(a.re : ℝ) * (b.re : ℝ) -
              (a.im : ℝ) * (b.im : ℝ)| := by push_cast; rfl
      _ ≤ |(a.re : ℝ) * (b.re : ℝ)| +
            |(a.im : ℝ) * (b.im : ℝ)| := by
          exact highBandEtaSpectralRealAbsSub_le
            ((a.re : ℝ) * (b.re : ℝ))
            ((a.im : ℝ) * (b.im : ℝ))
      _ ≤ (A * scale) * (B * scale) +
            (A * scale) * (B * scale) :=
          add_le_add hmulRR hmulII
      _ = 2 * A * B * scale ^ 2 := by ring
  have hnumIm :
      |((a.re * b.im + a.im * b.re : ℤ) : ℝ)| ≤
        2 * A * B * scale ^ 2 := by
    calc
      |((a.re * b.im + a.im * b.re : ℤ) : ℝ)|
          = |(a.re : ℝ) * (b.im : ℝ) +
              (a.im : ℝ) * (b.re : ℝ)| := by push_cast; rfl
      _ ≤ |(a.re : ℝ) * (b.im : ℝ)| +
            |(a.im : ℝ) * (b.re : ℝ)| :=
          highBandEtaSpectralRealAbsAdd_le _ _
      _ ≤ (A * scale) * (B * scale) +
            (A * scale) * (B * scale) :=
          add_le_add hmulRI hmulIR
      _ = 2 * A * B * scale ^ 2 := by ring
  have hRe :
      |((GFx.mulR p a b).re : ℝ)| ≤ 2 * A * B * scale + 1 := by
    calc
      |((GFx.mulR p a b).re : ℝ)|
          = |((GFx.rdiv
              (a.re * b.re - a.im * b.im) p : ℤ) : ℝ)| := by
                simp [GFx.mulR]
      _ ≤ |((a.re * b.re - a.im * b.im : ℤ) : ℝ)| / scale + 1 := by
            simpa [scale] using
              highBandEtaSpectralRdivAbs_le
                (a.re * b.re - a.im * b.im) p
      _ ≤ (2 * A * B * scale ^ 2) / scale + 1 := by
            exact add_le_add
              (div_le_div_of_nonneg_right hnumRe hscale.le) le_rfl
      _ = 2 * A * B * scale + 1 := by field_simp
  have hIm :
      |((GFx.mulR p a b).im : ℝ)| ≤ 2 * A * B * scale + 1 := by
    calc
      |((GFx.mulR p a b).im : ℝ)|
          = |((GFx.rdiv
              (a.re * b.im + a.im * b.re) p : ℤ) : ℝ)| := by
                simp [GFx.mulR]
      _ ≤ |((a.re * b.im + a.im * b.re : ℤ) : ℝ)| / scale + 1 := by
            simpa [scale] using
              highBandEtaSpectralRdivAbs_le
                (a.re * b.im + a.im * b.re) p
      _ ≤ (2 * A * B * scale ^ 2) / scale + 1 := by
            exact add_le_add
              (div_le_div_of_nonneg_right hnumIm hscale.le) le_rfl
      _ = 2 * A * B * scale + 1 := by field_simp
  unfold highBandEtaSpectralCoordinateMagnitude
  exact max_le (by simpa [scale] using hRe)
    (by simpa [scale] using hIm)

abbrev highBandEtaSpectralMulRCoordinateBitLengths
    (p : ℕ) (a b : GFx) (A B : ℕ) : Prop :=
    highBandEtaSpectralSignedIntegerBitLength (GFx.mulR p a b).re ≤
      p + Nat.clog 2 (2 * A * B + 1) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (GFx.mulR p a b).im ≤
      p + Nat.clog 2 (2 * A * B + 1) + 1

/-- The two stored coordinates after GFx.mulR also have explicit
widths, including the one-unit rounding allowance. -/
theorem highBandEtaSpectralMulRCoordinateBitLengths_le
    (p : ℕ) (a b : GFx) (A B : ℕ)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤
      (A : ℝ) * (2 : ℝ) ^ p)
    (hb : highBandEtaSpectralCoordinateMagnitude b ≤
      (B : ℝ) * (2 : ℝ) ^ p) :
    highBandEtaSpectralMulRCoordinateBitLengths p a b A B := by
  have hmul :=
    highBandEtaSpectralCoordinateMagnitude_mulR_le
      p a b (A : ℝ) (B : ℝ) (by positivity) (by positivity) ha hb
  have hRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (GFx.mulR p a b) (2 * (A : ℝ) * (B : ℝ) * (2 : ℝ) ^ p + 1) hmul
  have hIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (GFx.mulR p a b) (2 * (A : ℝ) * (B : ℝ) * (2 : ℝ) ^ p + 1) hmul
  have hRe' :
      |((GFx.mulR p a b).re : ℝ)| ≤
        (2 * A * B : ℕ) * (2 : ℝ) ^ p + 1 := by
    calc
      _ ≤ 2 * (A : ℝ) * (B : ℝ) * (2 : ℝ) ^ p + 1 := hRe
      _ = (2 * A * B : ℕ) * (2 : ℝ) ^ p + 1 := by
        push_cast
        ring
  have hIm' :
      |((GFx.mulR p a b).im : ℝ)| ≤
        (2 * A * B : ℕ) * (2 : ℝ) ^ p + 1 := by
    calc
      _ ≤ 2 * (A : ℝ) * (B : ℝ) * (2 : ℝ) ^ p + 1 := hIm
      _ = (2 * A * B : ℕ) * (2 : ℝ) ^ p + 1 := by
        push_cast
        ring
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow_add_one
      (GFx.mulR p a b).re (2 * A * B) p hRe',
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow_add_one
      (GFx.mulR p a b).im (2 * A * B) p hIm'
  ⟩

/-- Multiplication by a word on either coordinate axis uses only
one integer product in each output coordinate. This sharper estimate is
what keeps Horner evaluation of real and purely imaginary exponentials
from accumulating an artificial factor of two at every stage. -/
theorem highBandEtaSpectralCoordinateMagnitude_mulR_axis_le
    (p : ℕ) (a b : GFx) (A B : ℝ)
    (hA : 0 ≤ A) (hB : 0 ≤ B)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤
      A * (2 : ℝ) ^ p)
    (hb : highBandEtaSpectralCoordinateMagnitude b ≤
      B * (2 : ℝ) ^ p)
    (haxis : a.re = 0 ∨ a.im = 0) :
    highBandEtaSpectralCoordinateMagnitude (GFx.mulR p a b) ≤
      A * B * (2 : ℝ) ^ p + 1 := by
  let scale : ℝ := (2 : ℝ) ^ p
  have hscale : 0 < scale := by dsimp [scale]; positivity
  have hAre := highBandEtaSpectralCoordinateMagnitude_re_le a (A * scale) ha
  have hAim := highBandEtaSpectralCoordinateMagnitude_im_le a (A * scale) ha
  have hBre := highBandEtaSpectralCoordinateMagnitude_re_le b (B * scale) hb
  have hBim := highBandEtaSpectralCoordinateMagnitude_im_le b (B * scale) hb
  have hprod : ∀ x y : ℤ,
      |(x : ℝ)| ≤ A * scale → |(y : ℝ)| ≤ B * scale →
      |((x * y : ℤ) : ℝ)| ≤ A * B * scale ^ 2 := by
    intro x y hx hy
    calc
      |((x * y : ℤ) : ℝ)| = |(x : ℝ) * (y : ℝ)| := by simp
      _ = |(x : ℝ)| * |(y : ℝ)| := abs_mul _ _
      _ ≤ (A * scale) * (B * scale) :=
        mul_le_mul hx hy (abs_nonneg _) (mul_nonneg hA hscale.le)
      _ = A * B * scale ^ 2 := by ring
  have hnumRe :
      |((a.re * b.re - a.im * b.im : ℤ) : ℝ)| ≤
        A * B * scale ^ 2 := by
    rcases haxis with hReZero | hImZero
    · simpa [hReZero] using hprod a.im b.im hAim hBim
    · simpa [hImZero] using hprod a.re b.re hAre hBre
  have hnumIm :
      |((a.re * b.im + a.im * b.re : ℤ) : ℝ)| ≤
        A * B * scale ^ 2 := by
    rcases haxis with hReZero | hImZero
    · simpa [hReZero] using hprod a.im b.re hAim hBre
    · simpa [hImZero] using hprod a.re b.im hAre hBim
  have hRe :
      |((GFx.mulR p a b).re : ℝ)| ≤ A * B * scale + 1 := by
    change |((GFx.rdiv (a.re * b.re - a.im * b.im) p : ℤ) : ℝ)| ≤
      A * B * scale + 1
    calc
      _ ≤ |((a.re * b.re - a.im * b.im : ℤ) : ℝ)| / scale + 1 := by
        simpa [scale] using
          highBandEtaSpectralRdivAbs_le
            (a.re * b.re - a.im * b.im) p
      _ ≤ (A * B * scale ^ 2) / scale + 1 := by
        exact add_le_add
          (div_le_div_of_nonneg_right hnumRe hscale.le) le_rfl
      _ = A * B * scale + 1 := by field_simp
  have hIm :
      |((GFx.mulR p a b).im : ℝ)| ≤ A * B * scale + 1 := by
    change |((GFx.rdiv (a.re * b.im + a.im * b.re) p : ℤ) : ℝ)| ≤
      A * B * scale + 1
    calc
      _ ≤ |((a.re * b.im + a.im * b.re : ℤ) : ℝ)| / scale + 1 := by
        simpa [scale] using
          highBandEtaSpectralRdivAbs_le
            (a.re * b.im + a.im * b.re) p
      _ ≤ (A * B * scale ^ 2) / scale + 1 := by
        exact add_le_add
          (div_le_div_of_nonneg_right hnumIm hscale.le) le_rfl
      _ = A * B * scale + 1 := by field_simp
  unfold highBandEtaSpectralCoordinateMagnitude
  exact max_le (by simpa [scale] using hRe)
    (by simpa [scale] using hIm)

/-- Fixed-point Gaussian multiplication is commutative at the
integer-word level: both output numerators are symmetric integer
polynomials before the same rounded division is applied. -/
theorem highBandEtaSpectralMulR_comm (p : ℕ) (a b : GFx) :
    GFx.mulR p a b = GFx.mulR p b a := by
  cases a with
  | mk ar ai =>
    cases b with
    | mk br bi =>
      change
        GFx.mk (GFx.rdiv (ar * br - ai * bi) p)
          (GFx.rdiv (ar * bi + ai * br) p) =
        GFx.mk (GFx.rdiv (br * ar - bi * ai) p)
          (GFx.rdiv (br * ai + bi * ar) p)
      congr 1 <;> ring_nf

/-- The sharp axis-multiplier estimate also applies when the real or
imaginary-axis word is the right input. Commutativity moves it to the
left input without changing any integer intermediate. -/
theorem highBandEtaSpectralCoordinateMagnitude_mulR_axis_right_le
    (p : ℕ) (a b : GFx) (A B : ℝ)
    (hA : 0 ≤ A) (hB : 0 ≤ B)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤
      A * (2 : ℝ) ^ p)
    (hb : highBandEtaSpectralCoordinateMagnitude b ≤
      B * (2 : ℝ) ^ p)
    (haxis : b.re = 0 ∨ b.im = 0) :
    highBandEtaSpectralCoordinateMagnitude (GFx.mulR p a b) ≤
      A * B * (2 : ℝ) ^ p + 1 := by
  rw [highBandEtaSpectralMulR_comm p a b]
  have h := highBandEtaSpectralCoordinateMagnitude_mulR_axis_le
    p b a B A hB hA hb ha haxis
  calc
    _ ≤ B * A * (2 : ℝ) ^ p + 1 := h
    _ = A * B * (2 : ℝ) ^ p + 1 := by ring

/-- Every rounded reciprocal-factorial coefficient used by the
exponential Horner evaluator has integer coordinates bounded by two fixed-
point units. -/
theorem highBandEtaSpectralExpCoeff_coordinateMagnitude_le
    (p k : ℕ) :
    highBandEtaSpectralCoordinateMagnitude (GFx.expCoeff p k) ≤
      2 * (2 : ℝ) ^ p := by
  have hfactNat : 1 ≤ k.factorial := by
    have hpos := Nat.factorial_pos k
    omega
  have hfactInt : 1 ≤ (k.factorial : ℤ) := by exact_mod_cast hfactNat
  have hfactReal : 1 ≤ ((k.factorial : ℤ) : ℝ) := by exact_mod_cast hfactInt
  have hscale : 1 ≤ (2 : ℝ) ^ p := one_le_pow₀ (by norm_num)
  have hround :=
    highBandEtaSpectralRdivGAbs_le
      ((2 : ℤ) ^ p) (k.factorial : ℤ) (by exact_mod_cast Nat.factorial_pos k)
  have hnum : (((2 : ℤ) ^ p : ℤ) : ℝ) = (2 : ℝ) ^ p := by
    push_cast
    rfl
  have hcoef :
      |((GFx.rdivG ((2 : ℤ) ^ p) (k.factorial : ℤ) : ℤ) : ℝ)| ≤
        2 * (2 : ℝ) ^ p := by
    calc
      _ ≤ |(((2 : ℤ) ^ p : ℤ) : ℝ)| /
            ((k.factorial : ℤ) : ℝ) + 1 := hround
      _ ≤ (2 : ℝ) ^ p + 1 := by
        rw [hnum, abs_of_nonneg (by positivity : 0 ≤ (2 : ℝ) ^ p)]
        have hdiv :
            (2 : ℝ) ^ p / ((k.factorial : ℤ) : ℝ) ≤
              (2 : ℝ) ^ p := by
          apply (div_le_iff₀ hfactReal).2
          nlinarith [hfactReal]
        nlinarith [hdiv]
      _ ≤ 2 * (2 : ℝ) ^ p := by nlinarith [hscale]
  change max
    |((GFx.rdivG ((2 : ℤ) ^ p) (k.factorial : ℤ) : ℤ) : ℝ)|
    |((0 : ℤ) : ℝ)| ≤ 2 * (2 : ℝ) ^ p
  exact max_le hcoef (by norm_num)

abbrev highBandEtaSpectralExpCoeffRawBitLengths
    (p k : ℕ) : Prop :=
    highBandEtaSpectralSignedIntegerBitLength ((2 : ℤ) ^ p) ≤
        (p + 4) ^ 2 + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (k.factorial : ℤ) ≤
        (p + 4) ^ 2 + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * ((2 : ℤ) ^ p) + (k.factorial : ℤ)) ≤
        (p + 4) ^ 2 + Nat.clog 2 3 + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * (k.factorial : ℤ)) ≤
        (p + 4) ^ 2 + Nat.clog 2 2 + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (GFx.expCoeff p k).re ≤
        p + Nat.clog 2 2 + 1

/-- The Taylor coefficient's rational division has explicit raw
widths. Its factorial denominator can require O((p+4)^2) bits, so this
bound deliberately records that larger temporary instead of silently
treating it as a p-bit fixed-point word. -/
theorem highBandEtaSpectralExpCoeffRawBitLengths_le
    (p k : ℕ) (hk : k ≤ p + 4) :
    highBandEtaSpectralExpCoeffRawBitLengths p k := by
  let q : ℕ := (p + 4) ^ 2
  have hbase : p + 4 ≤ 2 ^ (p + 4) :=
    (Nat.lt_pow_self (a := 2) (n := p + 4) (by decide)).le
  have hfac0 : k.factorial ≤ (p + 4) ^ (p + 4) := by
    exact (Nat.factorial_le hk).trans (Nat.factorial_le_pow (p + 4))
  have hfacPow :
      (p + 4) ^ (p + 4) ≤ 2 ^ q := by
    calc
      _ ≤ (2 ^ (p + 4)) ^ (p + 4) :=
        Nat.pow_le_pow_left hbase _
      _ = 2 ^ q := by
        rw [← pow_mul]
        congr 1
        dsimp [q]
        ring
  have hfac : k.factorial ≤ 2 ^ q := hfac0.trans hfacPow
  have hpq : p ≤ q := by
    dsimp [q]
    nlinarith
  have hpowNat : 2 ^ p ≤ 2 ^ q :=
    Nat.pow_le_pow_right (by norm_num : 0 < 2) hpq
  have hx :
      |(((2 : ℤ) ^ p : ℤ) : ℝ)| ≤
        (1 : ℝ) * (2 : ℝ) ^ q := by
    have hcast : (((2 : ℤ) ^ p : ℤ) : ℝ) = (2 : ℝ) ^ p := by
      push_cast
      rfl
    rw [hcast, abs_of_nonneg (by positivity), one_mul]
    exact_mod_cast hpowNat
  have hd :
      |((k.factorial : ℤ) : ℝ)| ≤
        (1 : ℝ) * (2 : ℝ) ^ q := by
    rw [Int.cast_natCast, abs_of_nonneg (by positivity), one_mul]
    exact_mod_cast hfac
  have hraw :=
    highBandEtaSpectralRdivGRawBitLength_bounds
      ((2 : ℤ) ^ p) (k.factorial : ℤ) 1 1 q (by exact_mod_cast hx) (by exact_mod_cast hd)
  have hxwidth :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      ((2 : ℤ) ^ p) q (by
        simpa [q] using hx)
  have hdwidth :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      (k.factorial : ℤ) q (by
        simpa [q] using hd)
  have hcoeff :=
    highBandEtaSpectralExpCoeff_coordinateMagnitude_le p k
  have hcoeffRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (GFx.expCoeff p k) (2 * (2 : ℝ) ^ p) hcoeff
  exact ⟨
    by simpa [q] using hxwidth,
    by simpa [q] using hdwidth,
    by simpa [q] using hraw.1,
    by simpa [q] using hraw.2,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (GFx.expCoeff p k).re 2 p hcoeffRe
  ⟩

/-- Coordinate growth for every prefix of a fixed-point Horner evaluation
whose multiplier lies on a coordinate axis. The coefficient bound B and
the unit-disk multiplier bound A≤1 give a linear O(n) growth envelope. -/
theorem highBandEtaSpectralHornerCoordinateMagnitude_le
    (p n : ℕ) (z : GFx) (coeff : ℕ → GFx) (A B : ℝ)
    (hA0 : 0 ≤ A) (hAone : A ≤ 1) (hB0 : 0 ≤ B)
    (hz : highBandEtaSpectralCoordinateMagnitude z ≤
      A * (2 : ℝ) ^ p)
    (haxis : z.re = 0 ∨ z.im = 0)
    (hcoeff : ∀ j, highBandEtaSpectralCoordinateMagnitude (coeff j) ≤
      B * (2 : ℝ) ^ p) :
    highBandEtaSpectralCoordinateMagnitude (GFx.horner p z coeff n) ≤
      (n : ℝ) * (B + 1) * (2 : ℝ) ^ p := by
  induction n generalizing coeff hcoeff with
  | zero =>
      simp [GFx.horner, GFx.gzero, highBandEtaSpectralCoordinateMagnitude]
  | succ n ih =>
      have htail := ih (fun j => coeff (j + 1))
        (by intro j; exact hcoeff (j + 1))
      have hscale : 1 ≤ (2 : ℝ) ^ p :=
        one_le_pow₀ (by norm_num)
      have hC0 : 0 ≤ (n : ℝ) * (B + 1) :=
        mul_nonneg (by positivity) (by linarith [hB0])
      have hmul :=
        highBandEtaSpectralCoordinateMagnitude_mulR_axis_le
          p z (GFx.horner p z (fun j => coeff (j + 1)) n)
          A ((n : ℝ) * (B + 1)) hA0 hC0 hz htail haxis
      have hcoeff0 := hcoeff 0
      have hadd :=
        highBandEtaSpectralCoordinateMagnitude_add_le
          (coeff 0)
          (GFx.mulR p z (GFx.horner p z (fun j => coeff (j + 1)) n))
          (B * (2 : ℝ) ^ p)
          (A * ((n : ℝ) * (B + 1)) * (2 : ℝ) ^ p + 1)
          hcoeff0 hmul
      change highBandEtaSpectralCoordinateMagnitude
        (GFx.add (coeff 0)
          (GFx.mulR p z (GFx.horner p z (fun j => coeff (j + 1)) n))) ≤
        ((n + 1 : ℕ) : ℝ) * (B + 1) * (2 : ℝ) ^ p
      calc
        _ ≤ B * (2 : ℝ) ^ p +
            (A * ((n : ℝ) * (B + 1)) * (2 : ℝ) ^ p + 1) := hadd
        _ ≤ B * (2 : ℝ) ^ p +
            ((n : ℝ) * (B + 1) * (2 : ℝ) ^ p +
              (2 : ℝ) ^ p) := by
          have hAterm :
              A * ((n : ℝ) * (B + 1)) * (2 : ℝ) ^ p ≤
                ((n : ℝ) * (B + 1)) * (2 : ℝ) ^ p := by
            simpa only [one_mul] using
              (mul_le_mul_of_nonneg_right
                (mul_le_mul_of_nonneg_right hAone hC0)
                (by positivity))
          nlinarith [hAterm, hscale]
        _ = ((n + 1 : ℕ) : ℝ) * (B + 1) * (2 : ℝ) ^ p := by
          push_cast
          ring

abbrev highBandEtaSpectralHornerStepRawBitLengths
    (p n : ℕ) (z : GFx) (coeff : ℕ → GFx) (B : ℕ) : Prop :=
  (highBandEtaSpectralMulRRawBitLengths
        p z (GFx.horner p z (fun j => coeff (j + 1)) n) 1 (n * (B + 1)) ∧
      highBandEtaSpectralMulRCoordinateBitLengths
        p z (GFx.horner p z (fun j => coeff (j + 1)) n) 1 (n * (B + 1))) ∧
    highBandEtaSpectralAddBitLengths
      p (coeff 0)
      (GFx.mulR p z (GFx.horner p z (fun j => coeff (j + 1)) n))
      B (n * (B + 1) + 1)

/-- Bit-level accounting for one Horner recurrence step. It charges
every raw multiplication/division temporary in z·tail and the subsequent
exact coefficient addition, using the O(n·2^p) tail bound from the
coordinate recurrence. -/
theorem highBandEtaSpectralHornerStepRawBitLengths_le
    (p n : ℕ) (z : GFx) (coeff : ℕ → GFx) (B : ℕ)
    (hz : highBandEtaSpectralCoordinateMagnitude z ≤
      (1 : ℝ) * (2 : ℝ) ^ p)
    (haxis : z.re = 0 ∨ z.im = 0)
    (hcoeff : ∀ j, highBandEtaSpectralCoordinateMagnitude (coeff j) ≤
      (B : ℝ) * (2 : ℝ) ^ p) :
    (highBandEtaSpectralMulRRawBitLengths
        p z (GFx.horner p z (fun j => coeff (j + 1)) n) 1 (n * (B + 1)) ∧
      highBandEtaSpectralMulRCoordinateBitLengths
        p z (GFx.horner p z (fun j => coeff (j + 1)) n) 1 (n * (B + 1))) ∧
    highBandEtaSpectralAddBitLengths
      p (coeff 0)
      (GFx.mulR p z (GFx.horner p z (fun j => coeff (j + 1)) n))
      B (n * (B + 1) + 1) := by
  have htail :=
    highBandEtaSpectralHornerCoordinateMagnitude_le
      p n z (fun j => coeff (j + 1)) 1 (B : ℝ)
      (by norm_num) (by norm_num) (by positivity)
      hz haxis (by intro j; exact hcoeff (j + 1))
  have htail' :
      highBandEtaSpectralCoordinateMagnitude
          (GFx.horner p z (fun j => coeff (j + 1)) n) ≤
        (n * (B + 1) : ℕ) * (2 : ℝ) ^ p := by
    calc
      _ ≤ (n : ℝ) * ((B : ℝ) + 1) * (2 : ℝ) ^ p := htail
      _ = (n * (B + 1) : ℕ) * (2 : ℝ) ^ p := by
        push_cast
        ring
  have hraw :=
    highBandEtaSpectralMulRRawBitLengths_le
      p z (GFx.horner p z (fun j => coeff (j + 1)) n)
      1 (n * (B + 1)) (by exact_mod_cast hz) htail'
  have hstored :=
    highBandEtaSpectralMulRCoordinateBitLengths_le
      p z (GFx.horner p z (fun j => coeff (j + 1)) n)
      1 (n * (B + 1)) (by exact_mod_cast hz) htail'
  have hmul :=
    highBandEtaSpectralCoordinateMagnitude_mulR_axis_le
      p z (GFx.horner p z (fun j => coeff (j + 1)) n)
      1 ((n : ℝ) * ((B : ℝ) + 1))
      (by norm_num) (by positivity) hz htail haxis
  have hscale : 1 ≤ (2 : ℝ) ^ p :=
    one_le_pow₀ (by norm_num)
  have hmul' :
      highBandEtaSpectralCoordinateMagnitude
          (GFx.mulR p z (GFx.horner p z (fun j => coeff (j + 1)) n)) ≤
        (n * (B + 1) + 1 : ℕ) * (2 : ℝ) ^ p := by
    calc
      _ ≤ 1 * ((n : ℝ) * ((B : ℝ) + 1)) *
            (2 : ℝ) ^ p + 1 := hmul
      _ ≤ ((n : ℝ) * ((B : ℝ) + 1)) *
            (2 : ℝ) ^ p + (2 : ℝ) ^ p := by
        nlinarith [hscale]
      _ = (n * (B + 1) + 1 : ℕ) * (2 : ℝ) ^ p := by
        push_cast
        ring
  have hadd :=
    highBandEtaSpectralCoordinateMagnitude_addBitLengths_le
      p (coeff 0)
      (GFx.mulR p z (GFx.horner p z (fun j => coeff (j + 1)) n))
      B (n * (B + 1) + 1) (hcoeff 0) hmul'
  exact ⟨⟨hraw, hstored⟩, hadd⟩

/-- The imaginary-axis exponential Horner table has O(p) integer
coordinate magnitude at every prefix, not merely at its final output. -/
theorem highBandEtaSpectralExpICoordinateMagnitude_le
    (p : ℕ) (T : ℤ)
    (hT : |(T : ℝ)| ≤ (2 : ℝ) ^ p) :
    highBandEtaSpectralCoordinateMagnitude (GFx.expI p T) ≤
      3 * ((p + 4 : ℕ) : ℝ) * (2 : ℝ) ^ p := by
  let z : GFx := ⟨0, T⟩
  have hz : highBandEtaSpectralCoordinateMagnitude z ≤
      (1 : ℝ) * (2 : ℝ) ^ p := by
    dsimp [z, highBandEtaSpectralCoordinateMagnitude]
    exact max_le (by norm_num)
      (by calc
        |(T : ℝ)| ≤ (2 : ℝ) ^ p := hT
        _ = 1 * (2 : ℝ) ^ p := by ring)
  have hcoeff : ∀ j, highBandEtaSpectralCoordinateMagnitude
      (GFx.expCoeff p j) ≤ (2 : ℝ) * (2 : ℝ) ^ p := by
    intro j
    exact highBandEtaSpectralExpCoeff_coordinateMagnitude_le p j
  have hhorner :=
    highBandEtaSpectralHornerCoordinateMagnitude_le
      p (p + 4) z (GFx.expCoeff p) 1 2
      (by norm_num) (by norm_num) (by norm_num) hz
      (Or.inl rfl) hcoeff
  have hhorner' :
      highBandEtaSpectralCoordinateMagnitude (GFx.expI p T) ≤
        ((p + 4 : ℕ) : ℝ) * (2 + 1) * (2 : ℝ) ^ p := by
    simpa [GFx.expI, z] using hhorner
  calc
    highBandEtaSpectralCoordinateMagnitude (GFx.expI p T)
        ≤ ((p + 4 : ℕ) : ℝ) * (2 + 1) * (2 : ℝ) ^ p := hhorner'
    _ = 3 * ((p + 4 : ℕ) : ℝ) * (2 : ℝ) ^ p := by norm_num

/-- The real-axis exponential Horner table has the same O(p) integer
coordinate magnitude bound at every prefix. -/
theorem highBandEtaSpectralExpRealCoordinateMagnitude_le
    (p : ℕ) (T : ℤ)
    (hT : |(T : ℝ)| ≤ (2 : ℝ) ^ p) :
    highBandEtaSpectralCoordinateMagnitude (GFx.expReal p T) ≤
      3 * ((p + 4 : ℕ) : ℝ) * (2 : ℝ) ^ p := by
  let z : GFx := ⟨T, 0⟩
  have hz : highBandEtaSpectralCoordinateMagnitude z ≤
      (1 : ℝ) * (2 : ℝ) ^ p := by
    dsimp [z, highBandEtaSpectralCoordinateMagnitude]
    exact max_le
      (by calc
        |(T : ℝ)| ≤ (2 : ℝ) ^ p := hT
        _ = 1 * (2 : ℝ) ^ p := by ring)
      (by norm_num)
  have hcoeff : ∀ j, highBandEtaSpectralCoordinateMagnitude
      (GFx.expCoeff p j) ≤ (2 : ℝ) * (2 : ℝ) ^ p := by
    intro j
    exact highBandEtaSpectralExpCoeff_coordinateMagnitude_le p j
  have hhorner :=
    highBandEtaSpectralHornerCoordinateMagnitude_le
      p (p + 4) z (GFx.expCoeff p) 1 2
      (by norm_num) (by norm_num) (by norm_num) hz
      (Or.inr rfl) hcoeff
  have hhorner' :
      highBandEtaSpectralCoordinateMagnitude (GFx.expReal p T) ≤
        ((p + 4 : ℕ) : ℝ) * (2 + 1) * (2 : ℝ) ^ p := by
    simpa [GFx.expReal, z] using hhorner
  calc
    highBandEtaSpectralCoordinateMagnitude (GFx.expReal p T)
        ≤ ((p + 4 : ℕ) : ℝ) * (2 + 1) * (2 : ℝ) ^ p := hhorner'
    _ = 3 * ((p + 4 : ℕ) : ℝ) * (2 : ℝ) ^ p := by norm_num

/-- Every Horner multiplication and exact coefficient-addition
stage in the imaginary-axis Taylor initializer has the preceding raw
temporary bit-width certificate. -/
theorem highBandEtaSpectralExpIHornerStepRawBitLengths_le
    (p : ℕ) (T : ℤ)
    (hT : |(T : ℝ)| ≤ (2 : ℝ) ^ p) :
    ∀ n, n < p + 4 →
      highBandEtaSpectralHornerStepRawBitLengths
        p n (⟨0, T⟩ : GFx) (GFx.expCoeff p) 2 := by
  intro n hn
  exact highBandEtaSpectralHornerStepRawBitLengths_le
    p n (⟨0, T⟩ : GFx) (GFx.expCoeff p) 2
    (by
      dsimp [highBandEtaSpectralCoordinateMagnitude]
      exact max_le (by norm_num) (by
        calc
          |(T : ℝ)| ≤ (2 : ℝ) ^ p := hT
          _ = 1 * (2 : ℝ) ^ p := by ring))
    (Or.inl rfl)
    (by
      intro j
      exact highBandEtaSpectralExpCoeff_coordinateMagnitude_le p j)

/-- Every Horner multiplication and exact coefficient-addition stage in
the real-axis Taylor initializer has the same raw temporary bit ledger. -/
theorem highBandEtaSpectralExpRealHornerStepRawBitLengths_le
    (p : ℕ) (T : ℤ)
    (hT : |(T : ℝ)| ≤ (2 : ℝ) ^ p) :
    ∀ n, n < p + 4 →
      highBandEtaSpectralHornerStepRawBitLengths
        p n (⟨T, 0⟩ : GFx) (GFx.expCoeff p) 2 := by
  intro n hn
  exact highBandEtaSpectralHornerStepRawBitLengths_le
    p n (⟨T, 0⟩ : GFx) (GFx.expCoeff p) 2
    (by
      dsimp [highBandEtaSpectralCoordinateMagnitude]
      exact max_le (by
        calc
          |(T : ℝ)| ≤ (2 : ℝ) ^ p := hT
          _ = 1 * (2 : ℝ) ^ p := by ring) (by norm_num))
    (Or.inr rfl)
    (by
      intro j
      exact highBandEtaSpectralExpCoeff_coordinateMagnitude_le p j)

/-- The stored imaginary-axis exponential word itself has an explicit
integer-coordinate bit width. Its O(p) coordinate envelope is converted
to a Nat.log bound, rather than left as a real magnitude contract. -/
theorem highBandEtaSpectralExpIOutputBitLengths_le
    (p : ℕ) (T : ℤ)
    (hT : |(T : ℝ)| ≤ (2 : ℝ) ^ p) :
    highBandEtaSpectralSignedIntegerBitLength (GFx.expI p T).re ≤
        p + Nat.clog 2 (3 * (p + 4)) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (GFx.expI p T).im ≤
        p + Nat.clog 2 (3 * (p + 4)) + 1 := by
  have hcoord := highBandEtaSpectralExpICoordinateMagnitude_le p T hT
  have hRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (GFx.expI p T)
      (3 * ((p + 4 : ℕ) : ℝ) * (2 : ℝ) ^ p) hcoord
  have hIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (GFx.expI p T)
      (3 * ((p + 4 : ℕ) : ℝ) * (2 : ℝ) ^ p) hcoord
  have hRe' :
      |((GFx.expI p T).re : ℝ)| ≤
        (3 * (p + 4) : ℕ) * (2 : ℝ) ^ p := by
    calc
      _ ≤ 3 * ((p + 4 : ℕ) : ℝ) * (2 : ℝ) ^ p := hRe
      _ = (3 * (p + 4) : ℕ) * (2 : ℝ) ^ p := by
        push_cast
        ring
  have hIm' :
      |((GFx.expI p T).im : ℝ)| ≤
        (3 * (p + 4) : ℕ) * (2 : ℝ) ^ p := by
    calc
      _ ≤ 3 * ((p + 4 : ℕ) : ℝ) * (2 : ℝ) ^ p := hIm
      _ = (3 * (p + 4) : ℕ) * (2 : ℝ) ^ p := by
        push_cast
        ring
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (GFx.expI p T).re (3 * (p + 4)) p hRe',
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (GFx.expI p T).im (3 * (p + 4)) p hIm'
  ⟩

/-- The stored real-axis exponential word has the same explicit
integer-coordinate bit width. -/
theorem highBandEtaSpectralExpRealOutputBitLengths_le
    (p : ℕ) (T : ℤ)
    (hT : |(T : ℝ)| ≤ (2 : ℝ) ^ p) :
    highBandEtaSpectralSignedIntegerBitLength (GFx.expReal p T).re ≤
        p + Nat.clog 2 (3 * (p + 4)) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength (GFx.expReal p T).im ≤
        p + Nat.clog 2 (3 * (p + 4)) + 1 := by
  have hcoord := highBandEtaSpectralExpRealCoordinateMagnitude_le p T hT
  have hRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (GFx.expReal p T)
      (3 * ((p + 4 : ℕ) : ℝ) * (2 : ℝ) ^ p) hcoord
  have hIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (GFx.expReal p T)
      (3 * ((p + 4 : ℕ) : ℝ) * (2 : ℝ) ^ p) hcoord
  have hRe' :
      |((GFx.expReal p T).re : ℝ)| ≤
        (3 * (p + 4) : ℕ) * (2 : ℝ) ^ p := by
    calc
      _ ≤ 3 * ((p + 4 : ℕ) : ℝ) * (2 : ℝ) ^ p := hRe
      _ = (3 * (p + 4) : ℕ) * (2 : ℝ) ^ p := by
        push_cast
        ring
  have hIm' :
      |((GFx.expReal p T).im : ℝ)| ≤
        (3 * (p + 4) : ℕ) * (2 : ℝ) ^ p := by
    calc
      _ ≤ 3 * ((p + 4 : ℕ) : ℝ) * (2 : ℝ) ^ p := hIm
      _ = (3 * (p + 4) : ℕ) * (2 : ℝ) ^ p := by
        push_cast
        ring
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (GFx.expReal p T).re (3 * (p + 4)) p hRe',
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (GFx.expReal p T).im (3 * (p + 4)) p hIm'
  ⟩

/-- Every intermediate rounded square in a range-reduced real
exponential has O(2^q) integer coordinates. The proof uses the existing
4^j error recurrence for each prefix j≤k; no final-output-only argument is
being substituted for an intermediate bound. -/
theorem highBandEtaSpectralExpRealWideIntermediateCoordinateMagnitude_le
    (p q k : ℕ) (T : ℤ)
    (hT : |(T : ℝ)| ≤ (2 : ℝ) ^ q)
    (hTneg : T ≤ 0)
    (hbudget :
      (4 : ℝ) ^ k * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ p) :
    ∀ j, j ≤ k →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.squareN q j (GFx.expReal q T)) ≤
        2 * (2 : ℝ) ^ q := by
  let e : ℝ := 2 * ((q : ℝ) + 4) / (2 : ℝ) ^ q
  let w : ℂ := Complex.exp
    ((((T : ℝ) / (2 : ℝ) ^ q : ℝ) : ℂ))
  have he : 0 ≤ e := by dsimp [e]; positivity
  have hsum :
      e + 1 / (2 : ℝ) ^ q =
        (2 * ((q : ℝ) + 4) + 1) / (2 : ℝ) ^ q := by
    dsimp [e]
    ring
  have hscaled :
      ((4 : ℝ) ^ k * (2 * ((q : ℝ) + 4) + 1)) /
          (2 : ℝ) ^ q ≤ 1 := by
    have hdiv :=
      div_le_div_of_nonneg_right hbudget
        (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ q)
    calc
      _ ≤ ((2 : ℝ) ^ q / (2 : ℝ) ^ p) / (2 : ℝ) ^ q := hdiv
      _ = 1 / (2 : ℝ) ^ p := by field_simp
      _ ≤ 1 := by
        apply (div_le_one (by positivity)).2
        exact one_le_pow₀ (by norm_num)
  have hbudgetUnit :
      (4 : ℝ) ^ k * (e + 1 / (2 : ℝ) ^ q) ≤ 1 := by
    calc
      _ = ((4 : ℝ) ^ k *
          (2 * ((q : ℝ) + 4) + 1)) / (2 : ℝ) ^ q := by
        rw [hsum]
        ring
      _ ≤ 1 := hscaled
  have hrec :=
    GFx.realExpSquareError_le_four_pow q k e he hbudgetUnit
  have hw : ‖w‖ ≤ 1 := by
    dsimp [w]
    rw [Complex.norm_exp]
    simp only [Complex.ofReal_re]
    apply Real.exp_le_one_iff.mpr
    exact div_nonpos_of_nonpos_of_nonneg
      (by exact_mod_cast hTneg) (by positivity)
  have h0 :
      ‖GFx.val q (GFx.expReal q T) - w‖ ≤ e := by
    have h := GFx.expReal_error q T hT
    rw [Complex.ofReal_exp] at h
    simpa [w, e] using h
  intro j hj
  have hErr : GFx.realExpSquareError q e j ≤ 1 := by
    have hpow :
        (4 : ℝ) ^ j ≤ (4 : ℝ) ^ k :=
      pow_le_pow_right₀ (by norm_num) hj
    have hA : 0 ≤ e + 1 / (2 : ℝ) ^ q := by positivity
    calc
      GFx.realExpSquareError q e j
          ≤ (4 : ℝ) ^ j * (e + 1 / (2 : ℝ) ^ q) :=
        hrec j hj
      _ ≤ (4 : ℝ) ^ k * (e + 1 / (2 : ℝ) ^ q) :=
        mul_le_mul_of_nonneg_right hpow hA
      _ ≤ 1 := hbudgetUnit
  have hsquare :=
    GFx.squareN_error q j (GFx.expReal q T) w e hw he h0
  have htarget : ‖w ^ (2 ^ j)‖ ≤ 1 := by
    rw [norm_pow]
    exact pow_le_one₀ (norm_nonneg _) hw
  have hnorm :
      ‖GFx.val q (GFx.squareN q j (GFx.expReal q T))‖ ≤ 2 := by
    calc
      _ = ‖w ^ (2 ^ j) +
          (GFx.val q (GFx.squareN q j (GFx.expReal q T)) -
            w ^ (2 ^ j))‖ := by congr 1; ring
      _ ≤ ‖w ^ (2 ^ j)‖ +
          ‖GFx.val q (GFx.squareN q j (GFx.expReal q T)) -
            w ^ (2 ^ j)‖ := norm_add_le _ _
      _ ≤ 1 + 1 := add_le_add htarget (by linarith [hsquare])
      _ = 2 := by norm_num
  exact highBandEtaSpectralCoordinateMagnitude_le_of_val_norm
    q (GFx.squareN q j (GFx.expReal q T)) 2 hnorm

/-- Each real-exponential squaring step has explicit widths for
all raw Gaussian-product and rdiv temporaries, as well as the stored
rounded output coordinates. The input to every square is certified by the
prefix-uniform O(2^q) bound above. -/
theorem highBandEtaSpectralExpRealWideSquareRawBitLengths_le
    (p q k : ℕ) (T : ℤ)
    (hT : |(T : ℝ)| ≤ (2 : ℝ) ^ q)
    (hTneg : T ≤ 0)
    (hbudget :
      (4 : ℝ) ^ k * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ p) :
    ∀ j, j < k →
      highBandEtaSpectralMulRRawBitLengths
        q (GFx.squareN q j (GFx.expReal q T))
          (GFx.squareN q j (GFx.expReal q T)) 2 2 ∧
      highBandEtaSpectralMulRCoordinateBitLengths
        q (GFx.squareN q j (GFx.expReal q T))
          (GFx.squareN q j (GFx.expReal q T)) 2 2 := by
  intro j hj
  have hstage :=
    highBandEtaSpectralExpRealWideIntermediateCoordinateMagnitude_le
      p q k T hT hTneg hbudget j (by omega)
  have hraw :=
    highBandEtaSpectralMulRRawBitLengths_le
      q (GFx.squareN q j (GFx.expReal q T))
        (GFx.squareN q j (GFx.expReal q T)) 2 2
        (by exact_mod_cast hstage) (by exact_mod_cast hstage)
  have hstored :=
    highBandEtaSpectralMulRCoordinateBitLengths_le
      q (GFx.squareN q j (GFx.expReal q T))
        (GFx.squareN q j (GFx.expReal q T)) 2 2
        (by exact_mod_cast hstage) (by exact_mod_cast hstage)
  exact ⟨hraw, hstored⟩

/-- The actual dyadic bump's repeated squarings inherit the same raw
temporary-width ledger, for all of its 2p rounded-square stages. -/
theorem highBandEtaSpectralBumpDyadicSquareRawBitLengths_le
    (p q : ℕ) (U : ℤ)
    (hqp : 2 * p ≤ q)
    (hU : U * U < (2 : ℤ) ^ (2 * p))
    (hbudget :
      (4 : ℝ) ^ (2 * p) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ p) :
    ∀ j, j < 2 * p →
      highBandEtaSpectralMulRRawBitLengths
        q (GFx.squareN q j
            (GFx.expReal q
              (GFx.bumpDyadicExponentNumerator p q U)))
          (GFx.squareN q j
            (GFx.expReal q
              (GFx.bumpDyadicExponentNumerator p q U))) 2 2 ∧
      highBandEtaSpectralMulRCoordinateBitLengths
        q (GFx.squareN q j
            (GFx.expReal q
              (GFx.bumpDyadicExponentNumerator p q U)))
          (GFx.squareN q j
            (GFx.expReal q
              (GFx.bumpDyadicExponentNumerator p q U))) 2 2 := by
  have hnum :=
    GFx.bumpDyadicExponentNumerator_bounds p q U hqp hU
  exact highBandEtaSpectralExpRealWideSquareRawBitLengths_le
    p q (2 * p) (GFx.bumpDyadicExponentNumerator p q U)
    hnum.1 hnum.2 hbudget

/-- Every repeated-squaring prefix in the actual dyadic bump
evaluator has O(2^q) integer coordinates. The argument range and the
2p squaring steps are exactly those of bumpDyadicFixed. -/
theorem highBandEtaSpectralBumpDyadicIntermediateCoordinateMagnitude_le
    (p q : ℕ) (U : ℤ)
    (hqp : 2 * p ≤ q)
    (hU : U * U < (2 : ℤ) ^ (2 * p))
    (hbudget :
      (4 : ℝ) ^ (2 * p) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ p) :
    ∀ j, j ≤ 2 * p →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.squareN q j
          (GFx.expReal q (GFx.bumpDyadicExponentNumerator p q U))) ≤
        2 * (2 : ℝ) ^ q := by
  have hnum :=
    GFx.bumpDyadicExponentNumerator_bounds p q U hqp hU
  exact highBandEtaSpectralExpRealWideIntermediateCoordinateMagnitude_le
    p q (2 * p) (GFx.bumpDyadicExponentNumerator p q U)
    hnum.1 hnum.2 hbudget

/-- In particular, the completed generated dyadic bump word has the same
uniform O(2^q) coordinate bound. -/
theorem highBandEtaSpectralBumpDyadicFixed_coordinateMagnitude_le
    (p q : ℕ) (U : ℤ)
    (hqp : 2 * p ≤ q)
    (hU : U * U < (2 : ℤ) ^ (2 * p))
    (hbudget :
      (4 : ℝ) ^ (2 * p) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ p) :
    highBandEtaSpectralCoordinateMagnitude (GFx.bumpDyadicFixed p q U) ≤
      2 * (2 : ℝ) ^ q := by
  have h := highBandEtaSpectralBumpDyadicIntermediateCoordinateMagnitude_le
    p q U hqp hU hbudget (2 * p) le_rfl
  simpa [GFx.bumpDyadicFixed, GFx.expRealWide] using h

/-- If every dyadic sample in the bump-mass grid has the preceding
coordinate bound, then exact accumulation and the one rounded grid-width
product give an O(M·2^q) bound for the fixed-point mass itself. -/
theorem highBandEtaSpectralBumpMassFixed_coordinateMagnitude_le
    (r pArg q : ℕ) (hrq : r ≤ q)
    (hsample : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassGridSample r pArg q j) ≤
        2 * (2 : ℝ) ^ q) :
    highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassFixed r pArg q) ≤
      2 * (2 ^ (r + 1) : ℝ) * (2 : ℝ) ^ q + 1 := by
  let M : ℕ := 2 ^ (r + 1)
  have hsum :=
    highBandEtaSpectralCoordinateMagnitude_rangeSum_le
      M (fun j => GFx.bumpMassGridSample r pArg q j)
      (2 * (2 : ℝ) ^ q) (by positivity)
      (by
        intro j hj
        exact hsample j (by simpa [M] using hj))
  have hsum' :
      highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassGridSum r pArg q) ≤
        (M : ℝ) * (2 * (2 : ℝ) ^ q) := by
    simpa [GFx.bumpMassGridSum, M] using hsum
  have hwidthNat : 2 ^ (q - r) ≤ 2 ^ q :=
    Nat.pow_le_pow_right (by omega : 0 < 2) (Nat.sub_le q r)
  have hwidthReal :
      (((2 : ℤ) ^ (q - r) : ℤ) : ℝ) ≤ (2 : ℝ) ^ q := by
    exact_mod_cast hwidthNat
  have hwidth :
      highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassGridWidth r q) ≤
        (1 : ℝ) * (2 : ℝ) ^ q := by
    change max
      |(((2 : ℤ) ^ (q - r) : ℤ) : ℝ)|
      |((0 : ℤ) : ℝ)| ≤ (1 : ℝ) * (2 : ℝ) ^ q
    rw [abs_of_nonneg (by positivity)]
    simpa using hwidthReal
  have hsum'' :
      highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassGridSum r pArg q) ≤
        (2 * (M : ℝ)) * (2 : ℝ) ^ q := by
    calc
      _ ≤ (M : ℝ) * (2 * (2 : ℝ) ^ q) := hsum'
      _ = (2 * (M : ℝ)) * (2 : ℝ) ^ q := by ring
  have hfixed :=
    highBandEtaSpectralCoordinateMagnitude_mulR_axis_le
      q (GFx.bumpMassGridWidth r q)
      (GFx.bumpMassGridSum r pArg q)
      1 (2 * (M : ℝ))
      (by norm_num) (by positivity)
      hwidth hsum'' (Or.inr rfl)
  calc
    highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassFixed r pArg q) ≤
        1 * (2 * (M : ℝ)) * (2 : ℝ) ^ q + 1 := by
      simpa [GFx.bumpMassFixed] using hfixed
    _ = 2 * (2 ^ (r + 1) : ℝ) * (2 : ℝ) ^ q + 1 := by
      simp [M]

/-- The actual mass-grid sample has O(2^q) coordinates, provided
its dyadic numerator is strictly inside the bump support. The special
left endpoint is the exact zero word. -/
theorem highBandEtaSpectralBumpMassGridSample_coordinateMagnitude_le
    (r pArg q j : ℕ)
    (hqp : 2 * pArg ≤ q)
    (hU :
      GFx.bumpMassGridNumerator r pArg j *
          GFx.bumpMassGridNumerator r pArg j <
        (2 : ℤ) ^ (2 * pArg))
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg) :
    highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassGridSample r pArg q j) ≤
      2 * (2 : ℝ) ^ q := by
  by_cases hj : j = 0
  · subst j
    simp [GFx.bumpMassGridSample,
      highBandEtaSpectralCoordinateMagnitude, GFx.gzero]
  · rw [GFx.bumpMassGridSample, if_neg hj]
    exact highBandEtaSpectralBumpDyadicFixed_coordinateMagnitude_le
      pArg q (GFx.bumpMassGridNumerator r pArg j) hqp hU hbudget

/-- Once the strict interior bound for the integer grid numerators
is supplied, the preceding bump-sample estimates instantiate the complete
fixed-point bump-mass table bound. -/
theorem highBandEtaSpectralBumpMassFixed_coordinateMagnitude_le_of_grid_bound
    (r pArg q : ℕ) (hrq : r ≤ q)
    (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hgrid : ∀ j, 0 < j → j < 2 ^ (r + 1) →
      GFx.bumpMassGridNumerator r pArg j *
          GFx.bumpMassGridNumerator r pArg j <
        (2 : ℤ) ^ (2 * pArg)) :
    highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassFixed r pArg q) ≤
      2 * (2 ^ (r + 1) : ℝ) * (2 : ℝ) ^ q + 1 := by
  apply highBandEtaSpectralBumpMassFixed_coordinateMagnitude_le
    r pArg q hrq
  intro j hj
  by_cases hj0 : j = 0
  · subst j
    simp [GFx.bumpMassGridSample,
      highBandEtaSpectralCoordinateMagnitude, GFx.gzero]
  · exact highBandEtaSpectralBumpMassGridSample_coordinateMagnitude_le
      r pArg q j hqp
      (hgrid j (Nat.pos_of_ne_zero hj0) hj) hbudget

abbrev highBandEtaSpectralBumpMassGridSumPrefixBitLengths
    (r pArg q n : ℕ) : Prop :=
    highBandEtaSpectralSignedIntegerBitLength
        ((Finset.range n).sum
          (fun j => (GFx.bumpMassGridSample r pArg q j).re)) ≤
        q + Nat.clog 2 (2 * n) + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        ((Finset.range n).sum
          (fun j => (GFx.bumpMassGridSample r pArg q j).im)) ≤
        q + Nat.clog 2 (2 * n) + 1

/-- Every prefix of the exact bump-mass grid accumulator has
explicit signed-integer widths. This accounts for all intermediate
integer additions, not only the final Finset sum. -/
theorem highBandEtaSpectralBumpMassGridSumPrefixBitLengths_le
    (r pArg q n : ℕ)
    (hn : n ≤ 2 ^ (r + 1))
    (hsample : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassGridSample r pArg q j) ≤
        2 * (2 : ℝ) ^ q) :
    highBandEtaSpectralBumpMassGridSumPrefixBitLengths r pArg q n := by
  let terms : ℕ → GFx := fun j => GFx.bumpMassGridSample r pArg q j
  have hsum :=
    highBandEtaSpectralCoordinateMagnitude_rangeSum_le
      n terms (2 * (2 : ℝ) ^ q) (by positivity)
      (by
        intro j hj
        exact hsample j (by omega))
  have hRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (⟨(Finset.range n).sum (fun j => (terms j).re),
        (Finset.range n).sum (fun j => (terms j).im)⟩ : GFx)
      (2 * (n : ℝ) * (2 : ℝ) ^ q) (by
        calc
          _ ≤ (n : ℝ) * (2 * (2 : ℝ) ^ q) := hsum
          _ = 2 * (n : ℝ) * (2 : ℝ) ^ q := by ring)
  have hIm :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      (⟨(Finset.range n).sum (fun j => (terms j).re),
        (Finset.range n).sum (fun j => (terms j).im)⟩ : GFx)
      (2 * (n : ℝ) * (2 : ℝ) ^ q) (by
        calc
          _ ≤ (n : ℝ) * (2 * (2 : ℝ) ^ q) := hsum
          _ = 2 * (n : ℝ) * (2 : ℝ) ^ q := by ring)
  have hRe'' :
      |(((Finset.range n).sum
          (fun j => (GFx.bumpMassGridSample r pArg q j).re) : ℤ) : ℝ)| ≤
        (2 * n : ℕ) * (2 : ℝ) ^ q := by
    simpa [terms] using hRe
  have hIm'' :
      |(((Finset.range n).sum
          (fun j => (GFx.bumpMassGridSample r pArg q j).im) : ℤ) : ℝ)| ≤
        (2 * n : ℕ) * (2 : ℝ) ^ q := by
    simpa [terms] using hIm
  exact ⟨
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      ((Finset.range n).sum
        (fun j => (GFx.bumpMassGridSample r pArg q j).re))
      (2 * n) q hRe'',
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      ((Finset.range n).sum
        (fun j => (GFx.bumpMassGridSample r pArg q j).im))
      (2 * n) q hIm''
  ⟩

abbrev highBandEtaSpectralBumpMassFixedRawBitLengths
    (r pArg q : ℕ) : Prop :=
    (∀ n, n ≤ 2 ^ (r + 1) →
      highBandEtaSpectralBumpMassGridSumPrefixBitLengths r pArg q n) ∧
    highBandEtaSpectralMulRRawBitLengths
      q (GFx.bumpMassGridWidth r q)
        (GFx.bumpMassGridSum r pArg q)
      1 (2 * 2 ^ (r + 1))

/-- Raw integer-width ledger for the final rounded multiplication that
forms the fixed-point bump mass. It composes the width of every partial
grid-sum accumulator with the exact dyadic grid-width word. -/
theorem highBandEtaSpectralBumpMassFixedRawBitLengths_le
    (r pArg q : ℕ) (hrq : r ≤ q)
    (hsample : ∀ j, j < 2 ^ (r + 1) →
      highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassGridSample r pArg q j) ≤
        2 * (2 : ℝ) ^ q) :
    highBandEtaSpectralBumpMassFixedRawBitLengths r pArg q := by
  have hpowNat : 2 ^ (q - r) ≤ 2 ^ q :=
    Nat.pow_le_pow_right (by omega : 0 < 2) (Nat.sub_le q r)
  have hpowReal :
      (((2 : ℤ) ^ (q - r) : ℤ) : ℝ) ≤ (2 : ℝ) ^ q := by
    exact_mod_cast hpowNat
  have hW :
      highBandEtaSpectralCoordinateMagnitude
          (GFx.bumpMassGridWidth r q) ≤
        ((1 : ℕ) : ℝ) * (2 : ℝ) ^ q := by
    rw [Nat.cast_one, one_mul]
    unfold highBandEtaSpectralCoordinateMagnitude GFx.bumpMassGridWidth
    refine max_le ?_ ?_
    · show |(((2 : ℤ) ^ (q - r) : ℤ) : ℝ)| ≤ (2 : ℝ) ^ q
      rw [abs_of_nonneg (by positivity)]
      exact hpowReal
    · show |((0 : ℤ) : ℝ)| ≤ (2 : ℝ) ^ q
      rw [Int.cast_zero, abs_zero]
      positivity
  have hS :
      highBandEtaSpectralCoordinateMagnitude
          (GFx.bumpMassGridSum r pArg q) ≤
        ((2 * 2 ^ (r + 1) : ℕ) : ℝ) * (2 : ℝ) ^ q := by
    have hsum :=
      highBandEtaSpectralCoordinateMagnitude_rangeSum_le
        (2 ^ (r + 1))
        (fun j => GFx.bumpMassGridSample r pArg q j)
        (2 * (2 : ℝ) ^ q) (by positivity)
        (fun j hj => hsample j hj)
    have hconv :
        ((2 ^ (r + 1) : ℕ) : ℝ) * (2 * (2 : ℝ) ^ q) =
          ((2 * 2 ^ (r + 1) : ℕ) : ℝ) * (2 : ℝ) ^ q := by
      push_cast
      ring
    rw [hconv] at hsum
    exact hsum
  exact ⟨fun n hn =>
      highBandEtaSpectralBumpMassGridSumPrefixBitLengths_le
        r pArg q n hn hsample,
    highBandEtaSpectralMulRRawBitLengths_le
      q (GFx.bumpMassGridWidth r q) (GFx.bumpMassGridSum r pArg q)
      1 (2 * 2 ^ (r + 1)) hW hS⟩

/-- The reciprocal-normalization word has bounded coordinates whenever
the certified mass error is at most 1/8. The lower bound bumpMass≥1/4
keeps the inverse a fixed-size real number. -/
theorem highBandEtaSpectralBumpMassInvFixed_coordinateMagnitude_le
    (q : ℕ) (massFixed : GFx) (εM : ℝ)
    (hεM : 0 ≤ εM) (hsmall : εM ≤ 1 / 8)
    (hmass :
      ‖GFx.val q massFixed - (bumpMass : ℂ)‖ ≤ εM) :
    highBandEtaSpectralCoordinateMagnitude
        (GFx.bumpMassInvFixed q massFixed) ≤
      9 * (2 : ℝ) ^ q := by
  have hinvErr := GFx.bumpMassInvFixed_error
    q massFixed εM hεM hsmall hmass
  have hmassPos : 0 < bumpMass := bumpMass_pos
  have hmassLower : 1 / 4 ≤ bumpMass := bumpMass_ge
  have htargetNorm : ‖(bumpMass⁻¹ : ℂ)‖ ≤ 4 := by
    have hinvPos : 0 < bumpMass⁻¹ := inv_pos.mpr hmassPos
    have hrealBound : |bumpMass⁻¹| ≤ 4 := by
      rw [abs_of_pos hinvPos]
      change 1 / bumpMass ≤ 4
      apply (div_le_iff₀ hmassPos).2
      nlinarith [hmassLower]
    calc
      ‖(bumpMass⁻¹ : ℂ)‖ = |bumpMass⁻¹| := by
        simpa using (Complex.norm_real bumpMass⁻¹)
      _ ≤ 4 := hrealBound
  have hpow : 1 ≤ (2 : ℝ) ^ q :=
    one_le_pow₀ (by norm_num)
  have hround :
      1 / (2 * (2 : ℝ) ^ q) ≤ 1 / 2 := by
    apply (div_le_iff₀ (by positivity : (0 : ℝ) <
      2 * (2 : ℝ) ^ q)).2
    nlinarith [hpow]
  have hmassError : 32 * εM ≤ 4 := by
    nlinarith [hsmall]
  have herror :
      ‖GFx.val q (GFx.bumpMassInvFixed q massFixed) -
        (bumpMass⁻¹ : ℂ)‖ ≤ 5 := by
    calc
      _ ≤ 1 / (2 * (2 : ℝ) ^ q) + 32 * εM := hinvErr
      _ ≤ 1 / 2 + 4 := add_le_add hround hmassError
      _ ≤ 5 := by norm_num
  have hvalNorm :
      ‖GFx.val q (GFx.bumpMassInvFixed q massFixed)‖ ≤ 9 := by
    calc
      _ = ‖(bumpMass⁻¹ : ℂ) +
          (GFx.val q (GFx.bumpMassInvFixed q massFixed) -
            (bumpMass⁻¹ : ℂ))‖ := by congr 1; ring
      _ ≤ ‖(bumpMass⁻¹ : ℂ)‖ +
          ‖GFx.val q (GFx.bumpMassInvFixed q massFixed) -
            (bumpMass⁻¹ : ℂ)‖ := norm_add_le _ _
      _ ≤ 4 + 5 := add_le_add htargetNorm herror
      _ = 9 := by norm_num
  exact highBandEtaSpectralCoordinateMagnitude_le_of_val_norm
    q (GFx.bumpMassInvFixed q massFixed) 9 hvalNorm

abbrev highBandEtaSpectralBumpMassInvFixedRawBitLengths
    (q : ℕ) (massFixed : GFx) (A : ℕ) : Prop :=
    highBandEtaSpectralSignedIntegerBitLength ((2 : ℤ) ^ (2 * q)) ≤
      2 * q + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength massFixed.re ≤
      q + Nat.clog 2 A + 1 ∧
    highBandEtaSpectralRdivGRawBitLengths
      ((2 : ℤ) ^ (2 * q)) massFixed.re 1 A (2 * q) ∧
    highBandEtaSpectralSignedIntegerBitLength
        (GFx.bumpMassInvFixed q massFixed).re ≤
      q + Nat.clog 2 9 + 1 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (GFx.bumpMassInvFixed q massFixed).im ≤ 1

/-- Raw integer-width ledger for the fixed-point reciprocal of the
bump mass. The numerator 2^(2q), the mass accumulator coordinate, the
biased numerator, doubled denominator, and stored reciprocal output are
all bounded. -/
theorem highBandEtaSpectralBumpMassInvFixedRawBitLengths_le
    (q : ℕ) (massFixed : GFx) (A : ℕ)
    (hcoord :
      highBandEtaSpectralCoordinateMagnitude massFixed ≤
        (A : ℝ) * (2 : ℝ) ^ q)
    (εM : ℝ) (hεM : 0 ≤ εM) (hsmall : εM ≤ 1 / 8)
    (hmass :
      ‖GFx.val q massFixed - (bumpMass : ℂ)‖ ≤ εM) :
    highBandEtaSpectralBumpMassInvFixedRawBitLengths q massFixed A := by
  have hpowCast (n : ℕ) :
      (((2 : ℤ) ^ n : ℤ) : ℝ) = (2 : ℝ) ^ n := by
    push_cast
    rfl
  have hnumAbs :
      |(((2 : ℤ) ^ (2 * q) : ℤ) : ℝ)| ≤
        (1 : ℝ) * (2 : ℝ) ^ (2 * q) := by
    rw [hpowCast, abs_of_nonneg (by positivity), one_mul]
  have hnumBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_pow
      ((2 : ℤ) ^ (2 * q)) (2 * q) (by simpa using hnumAbs)
  have hmassRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      massFixed ((A : ℝ) * (2 : ℝ) ^ q) hcoord
  have hmassBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      massFixed.re A q hmassRe
  have hqle : q ≤ 2 * q := by omega
  have hpow :
      (2 : ℝ) ^ q ≤ (2 : ℝ) ^ (2 * q) := by
    exact_mod_cast
      (Nat.pow_le_pow_right (by norm_num : 0 < 2) hqle)
  have hmassWide :
      |(massFixed.re : ℝ)| ≤
        (A : ℝ) * (2 : ℝ) ^ (2 * q) :=
    hmassRe.trans
      (mul_le_mul_of_nonneg_left hpow (by positivity))
  have hraw :=
    highBandEtaSpectralRdivGRawBitLength_bounds
      ((2 : ℤ) ^ (2 * q)) massFixed.re 1 A (2 * q)
      (by simpa using hnumAbs) hmassWide
  have hinv :=
    highBandEtaSpectralBumpMassInvFixed_coordinateMagnitude_le
      q massFixed εM hεM hsmall hmass
  have hinvRe :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      (GFx.bumpMassInvFixed q massFixed)
      (9 * (2 : ℝ) ^ q) hinv
  have hinvReBits :=
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      (GFx.bumpMassInvFixed q massFixed).re 9 q hinvRe
  have hinvIm :
      (GFx.bumpMassInvFixed q massFixed).im = 0 := rfl
  have hinvImBits :
      highBandEtaSpectralSignedIntegerBitLength
          (GFx.bumpMassInvFixed q massFixed).im ≤ 1 := by
    simp [hinvIm, highBandEtaSpectralSignedIntegerBitLength]
  exact ⟨hnumBits, hmassBits, hraw, hinvReBits, hinvImBits⟩

/-- The actual normalized eta grid word has O(2^q) integer
coordinates. The proof follows the generated computation: bound every
unnormalized bump word, construct the Fourier-certified mass and its
reciprocal, then apply one rounded multiplication by the real reciprocal. -/
theorem highBandEtaSpectralEtaGridSample_coordinateMagnitude_le
    (r pArg q j : ℕ)
    (hr : 1 ≤ r) (hrArg : r ≤ pArg) (hrq : r ≤ q)
    (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall : GFx.bumpMassFourierGridError r pArg q ≤ 1 / 8)
    (hj : j < 2 ^ (r + 1)) :
    highBandEtaSpectralCoordinateMagnitude
        (GFx.highBandKernelFixedPointEtaGridSample r pArg q j) ≤
      19 * (2 : ℝ) ^ q := by
  by_cases hj0 : j = 0
  · subst j
    simp [GFx.highBandKernelFixedPointEtaGridSample,
      highBandEtaSpectralCoordinateMagnitude, GFx.gzero]
  · have hjpos : 0 < j := Nat.pos_of_ne_zero hj0
    have hU := GFx.bumpMassGridNumerator_sq_lt
      r pArg j hrArg hjpos hj
    have hbump :=
      highBandEtaSpectralBumpDyadicFixed_coordinateMagnitude_le
        pArg q (GFx.bumpMassGridNumerator r pArg j) hqp hU hbudget
    let εM : ℝ := GFx.bumpMassFourierGridError r pArg q
    have hseries :
        0 ≤ (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) :=
      tsum_nonneg (fun n => by positivity)
    have hεM : 0 ≤ εM := by
      dsimp [εM, GFx.bumpMassFourierGridError]
      have hmass0 : 0 ≤ bumpMass := bumpMass_pos.le
      positivity
    have hmass :=
      GFx.bumpMassFixed_error_of_fourier_alias_explicit
        r pArg q hr hrArg hrq hqp hbudget hA
    have hmass' :
        ‖GFx.val q (GFx.bumpMassFixed r pArg q) -
          (bumpMass : ℂ)‖ ≤ εM := by
      simpa [εM, GFx.bumpMassFourierGridError] using hmass
    have hinv :=
      highBandEtaSpectralBumpMassInvFixed_coordinateMagnitude_le
        q (GFx.bumpMassFixed r pArg q) εM hεM hsmall hmass'
    have haxis :
        (GFx.bumpMassInvFixed q (GFx.bumpMassFixed r pArg q)).im = 0 := rfl
    have hmul :=
      highBandEtaSpectralCoordinateMagnitude_mulR_axis_right_le
        q
        (GFx.bumpDyadicFixed pArg q
          (GFx.bumpMassGridNumerator r pArg j))
        (GFx.bumpMassInvFixed q (GFx.bumpMassFixed r pArg q))
        2 9 (by norm_num) (by norm_num)
        hbump hinv (Or.inr haxis)
    have hscale : (1 : ℝ) ≤ (2 : ℝ) ^ q :=
      one_le_pow₀ (by norm_num)
    have hmul' :
        highBandEtaSpectralCoordinateMagnitude
            (highBandKernelFixedPointEtaDyadic pArg q
              (GFx.bumpMassGridNumerator r pArg j)
              (GFx.bumpMassInvFixed q (GFx.bumpMassFixed r pArg q))) ≤
          19 * (2 : ℝ) ^ q := by
      calc
        _ ≤ 2 * 9 * (2 : ℝ) ^ q + 1 := by
          simpa [highBandKernelFixedPointEtaDyadic] using hmul
        _ ≤ 19 * (2 : ℝ) ^ q := by nlinarith [hscale]
    simpa [GFx.highBandKernelFixedPointEtaGridSample, hj0] using hmul'

/-- A phase word approximating a unit-circle character within
absolute error at most one has integer coordinates at most twice the
fixed-point scale. -/
theorem highBandEtaSpectralPhase_coordinateMagnitude_le
    (q : ℕ) (phase : GFx) (χ : ℂ) (ε : ℝ)
    (hχ : ‖χ‖ = 1)
    (herror : ‖GFx.val q phase - χ‖ ≤ ε)
    (hε : ε ≤ 1) :
    highBandEtaSpectralCoordinateMagnitude phase ≤
      2 * (2 : ℝ) ^ q := by
  have hnorm : ‖GFx.val q phase‖ ≤ 2 := by
    calc
      _ = ‖χ + (GFx.val q phase - χ)‖ := by congr 1; ring
      _ ≤ ‖χ‖ + ‖GFx.val q phase - χ‖ := norm_add_le _ _
      _ ≤ 1 + ε := add_le_add (le_of_eq hχ) herror
      _ ≤ 2 := by linarith
  calc
    highBandEtaSpectralCoordinateMagnitude phase
        ≤ 2 * (2 : ℝ) ^ q :=
      highBandEtaSpectralCoordinateMagnitude_le_of_val_norm q phase 2 hnorm




/-! ## Rational endpoint offset division -/

/-- Raw-width ledger for the generated fixed-point representation of
x+1 at a rational endpoint x=num/den. The ledger charges the exact
endpoint addition, multiplication by 2^q, both raw rdivG temporaries,
and the returned rounded quotient. -/
abbrev highBandEtaSpectralRationalOffsetRawBitLengths
    (q R : ℕ) (num den : ℤ) (Cnum Cden : ℕ) : Prop :=
  highBandEtaSpectralSignedIntegerBitLength (num + den) ≤
    R + Nat.clog 2 (Cnum + Cden) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength
      ((2 : ℤ) ^ q * (num + den)) ≤
    q + R + Nat.clog 2 (Cnum + Cden) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength den ≤
    q + R + Nat.clog 2 Cden + 1 ∧
  highBandEtaSpectralRdivGRawBitLengths
    ((2 : ℤ) ^ q * (num + den)) den (Cnum + Cden) Cden (q + R) ∧
  highBandEtaSpectralSignedIntegerBitLength
      (GFx.rdivG ((2 : ℤ) ^ q * (num + den)) den) ≤
    q + R + Nat.clog 2 (Cnum + Cden + 1) + 1

/-- The rational offset's integer temporaries are bounded from independent
magnitude envelopes for the endpoint numerator and denominator. Positivity
of the denominator is the only division-side condition. -/
theorem highBandEtaSpectralRationalOffsetRawBitLengths_le
    (q R : ℕ) (num den : ℤ) (Cnum Cden : ℕ)
    (hnum : |(num : ℝ)| ≤ (Cnum : ℝ) * (2 : ℝ) ^ R)
    (hdenBound : |(den : ℝ)| ≤ (Cden : ℝ) * (2 : ℝ) ^ R)
    (hden : 0 < den) :
    highBandEtaSpectralRationalOffsetRawBitLengths
      q R num den Cnum Cden := by
  let Csum : ℕ := Cnum + Cden
  let x : ℤ := (2 : ℤ) ^ q * (num + den)
  have hsumAbs :
      |((num + den : ℤ) : ℝ)| ≤
        (Csum : ℕ) * (2 : ℝ) ^ R := by
    calc
      |((num + den : ℤ) : ℝ)| =
          |(num : ℝ) + (den : ℝ)| := by push_cast; rfl
      _ ≤ |(num : ℝ)| + |(den : ℝ)| :=
        abs_add_le _ _
      _ ≤ (Cnum : ℝ) * (2 : ℝ) ^ R +
            (Cden : ℝ) * (2 : ℝ) ^ R :=
        add_le_add hnum hdenBound
      _ = (Csum : ℕ) * (2 : ℝ) ^ R := by
        dsimp [Csum]
        push_cast
        ring
  have hqCast :
      (((2 : ℤ) ^ q : ℤ) : ℝ) = (2 : ℝ) ^ q := by
    push_cast
    rfl
  have hxAbs :
      |(x : ℝ)| ≤ (Csum : ℕ) * (2 : ℝ) ^ (q + R) := by
    dsimp [x]
    rw [Int.cast_mul, abs_mul, hqCast,
      abs_of_nonneg (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ q)]
    calc
      (2 : ℝ) ^ q * |((num + den : ℤ) : ℝ)|
          ≤ (2 : ℝ) ^ q *
              ((Csum : ℕ) * (2 : ℝ) ^ R) :=
        mul_le_mul_of_nonneg_left hsumAbs (by positivity)
      _ = (Csum : ℕ) * (2 : ℝ) ^ (q + R) := by
        ring
  have hRle : R ≤ q + R := by omega
  have hpow :
      (2 : ℝ) ^ R ≤ (2 : ℝ) ^ (q + R) := by
    exact_mod_cast
      (Nat.pow_le_pow_right (by norm_num : 0 < 2) hRle)
  have hdenWide :
      |(den : ℝ)| ≤ (Cden : ℝ) * (2 : ℝ) ^ (q + R) :=
    hdenBound.trans
      (mul_le_mul_of_nonneg_left hpow (by positivity))
  have hraw :=
    highBandEtaSpectralRdivGRawBitLength_bounds
      x den Csum Cden (q + R) hxAbs hdenWide
  have hdenZ : (1 : ℤ) ≤ den := by omega
  have hdenReal : (1 : ℝ) ≤ (den : ℝ) := by exact_mod_cast hdenZ
  have hround := highBandEtaSpectralRdivGAbs_le x den hden
  have houtputAbs :
      |((GFx.rdivG x den : ℤ) : ℝ)| ≤
        (Csum : ℕ) * (2 : ℝ) ^ (q + R) + 1 := by
    calc
      _ ≤ |(x : ℝ)| / (den : ℝ) + 1 := hround
      _ ≤ |(x : ℝ)| + 1 := by
        have hdiv := div_le_self (abs_nonneg (x : ℝ)) hdenReal
        linarith
      _ ≤ (Csum : ℕ) * (2 : ℝ) ^ (q + R) + 1 := by
        linarith [hxAbs]
  exact ⟨
    highBandEtaSpectralIntegerAddBitLength_le
      num den Cnum Cden R hnum hdenBound,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      x Csum (q + R) hxAbs,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      den Cden (q + R) hdenWide,
    hraw,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow_add_one
      (GFx.rdivG x den) Csum (q + R) houtputAbs
  ⟩




/-! ## Rational-node reciprocal-square division -/

/-- Raw-width ledger for the generated reciprocal-square word at a
positive rational node num/den. It charges both integer squares, the
precision-scaled numerator, the two rdivG rounding temporaries, and the
stored reciprocal-square integer. -/
abbrev highBandEtaSpectralReciprocalSquareRawBitLengths
    (q R : ℕ) (num den : ℤ) (Cnum Cden : ℕ) : Prop :=
  highBandEtaSpectralSignedIntegerBitLength (den ^ 2) ≤
    2 * R + Nat.clog 2 (Cden * Cden) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength (num ^ 2) ≤
    2 * R + Nat.clog 2 (Cnum * Cnum) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength
      ((2 : ℤ) ^ q * den ^ 2) ≤
    q + 2 * R + Nat.clog 2 (Cden * Cden) + 1 ∧
  highBandEtaSpectralRdivGRawBitLengths
      ((2 : ℤ) ^ q * den ^ 2) (num ^ 2)
      (Cden * Cden) (Cnum * Cnum) (q + 2 * R) ∧
  highBandEtaSpectralSignedIntegerBitLength
      (GFx.rdivG ((2 : ℤ) ^ q * den ^ 2) (num ^ 2)) ≤
    q + 2 * R + Nat.clog 2 (Cden * Cden + 1) + 1

/-- The reciprocal-square integer division has explicit raw widths from
magnitude bounds on a positive node numerator and its denominator. -/
theorem highBandEtaSpectralReciprocalSquareRawBitLengths_le
    (q R : ℕ) (num den : ℤ) (Cnum Cden : ℕ)
    (hnum : (1 : ℝ) ≤ (num : ℝ))
    (hdenBound : |(den : ℝ)| ≤ (Cden : ℝ) * (2 : ℝ) ^ R)
    (hnumBound : |(num : ℝ)| ≤ (Cnum : ℝ) * (2 : ℝ) ^ R) :
    highBandEtaSpectralReciprocalSquareRawBitLengths
      q R num den Cnum Cden := by
  have hdenSq :
      |((den ^ 2 : ℤ) : ℝ)| ≤
        (Cden * Cden : ℕ) * (2 : ℝ) ^ (2 * R) := by
    rw [Int.cast_pow, abs_pow]
    calc
      |(den : ℝ)| ^ 2 ≤
          ((Cden : ℝ) * (2 : ℝ) ^ R) ^ 2 :=
        pow_le_pow_left₀ (abs_nonneg _) hdenBound 2
      _ = (Cden * Cden : ℕ) * ((2 : ℝ) ^ R) ^ 2 := by
        push_cast
        ring
      _ = (Cden * Cden : ℕ) * (2 : ℝ) ^ (R + R) := by
        ring
      _ = (Cden * Cden : ℕ) * (2 : ℝ) ^ (2 * R) := by
        rw [show 2 * R = R + R by omega]
  have hnumSq :
      |((num ^ 2 : ℤ) : ℝ)| ≤
        (Cnum * Cnum : ℕ) * (2 : ℝ) ^ (2 * R) := by
    rw [Int.cast_pow, abs_pow]
    calc
      |(num : ℝ)| ^ 2 ≤
          ((Cnum : ℝ) * (2 : ℝ) ^ R) ^ 2 :=
        pow_le_pow_left₀ (abs_nonneg _) hnumBound 2
      _ = (Cnum * Cnum : ℕ) * ((2 : ℝ) ^ R) ^ 2 := by
        push_cast
        ring
      _ = (Cnum * Cnum : ℕ) * (2 : ℝ) ^ (R + R) := by
        ring
      _ = (Cnum * Cnum : ℕ) * (2 : ℝ) ^ (2 * R) := by
        rw [show 2 * R = R + R by omega]
  have hqCast :
      (((2 : ℤ) ^ q : ℤ) : ℝ) = (2 : ℝ) ^ q := by
    push_cast
    rfl
  have hscaled :
      |(((2 : ℤ) ^ q * den ^ 2 : ℤ) : ℝ)| ≤
        (Cden * Cden : ℕ) * (2 : ℝ) ^ (q + 2 * R) := by
    rw [Int.cast_mul, abs_mul, hqCast,
      abs_of_nonneg (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ q)]
    calc
      (2 : ℝ) ^ q * |((den ^ 2 : ℤ) : ℝ)|
          ≤ (2 : ℝ) ^ q *
              ((Cden * Cden : ℕ) * (2 : ℝ) ^ (2 * R)) :=
        mul_le_mul_of_nonneg_left hdenSq (by positivity)
      _ = (Cden * Cden : ℕ) *
            (2 : ℝ) ^ (q + 2 * R) := by
        ring
  have hdenWide :
      |((num ^ 2 : ℤ) : ℝ)| ≤
        (Cnum * Cnum : ℕ) * (2 : ℝ) ^ (q + 2 * R) := by
    have hpow :
        (2 : ℝ) ^ (2 * R) ≤ (2 : ℝ) ^ (q + 2 * R) := by
      exact_mod_cast
        (Nat.pow_le_pow_right (by norm_num : 0 < 2)
          (by omega : 2 * R ≤ q + 2 * R))
    exact hnumSq.trans
      (mul_le_mul_of_nonneg_left hpow (by positivity))
  have hnumPos : 0 < num := by exact_mod_cast hnum
  have hdenPos : 0 < num ^ 2 := by positivity
  have hraw :=
    highBandEtaSpectralRdivGRawBitLength_bounds
      ((2 : ℤ) ^ q * den ^ 2) (num ^ 2)
      (Cden * Cden) (Cnum * Cnum) (q + 2 * R)
      hscaled hdenWide
  have hdenReal : (1 : ℝ) ≤ (num ^ 2 : ℤ) := by
    have hnumZ : (1 : ℤ) ≤ num := by omega
    have hnumNat : (1 : ℤ) ≤ num := hnumZ
    have hnumSqZ : (1 : ℤ) ≤ num ^ 2 := by nlinarith
    exact_mod_cast hnumSqZ
  have hround :=
    highBandEtaSpectralRdivGAbs_le
      ((2 : ℤ) ^ q * den ^ 2) (num ^ 2) hdenPos
  have houtputAbs :
      |((GFx.rdivG ((2 : ℤ) ^ q * den ^ 2)
          (num ^ 2) : ℤ) : ℝ)| ≤
        (Cden * Cden : ℕ) *
          (2 : ℝ) ^ (q + 2 * R) + 1 := by
    calc
      _ ≤
          |(((2 : ℤ) ^ q * den ^ 2 : ℤ) : ℝ)| /
            ((num ^ 2 : ℤ) : ℝ) + 1 := hround
      _ ≤
          |(((2 : ℤ) ^ q * den ^ 2 : ℤ) : ℝ)| + 1 := by
        have hdiv := div_le_self
          (abs_nonneg (((2 : ℤ) ^ q * den ^ 2 : ℤ) : ℝ)) hdenReal
        linarith
      _ ≤ (Cden * Cden : ℕ) *
          (2 : ℝ) ^ (q + 2 * R) + 1 := by
        linarith [hscaled]
  exact ⟨
    (by
      rw [sq]
      exact highBandEtaSpectralIntegerProductBitLength_le
        den den Cden Cden R hdenBound hdenBound),
    (by
      rw [sq]
      exact highBandEtaSpectralIntegerProductBitLength_le
        num num Cnum Cnum R hnumBound hnumBound),
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow
      ((2 : ℤ) ^ q * den ^ 2) (Cden * Cden) (q + 2 * R) hscaled,
    hraw,
    highBandEtaSpectralSignedIntegerBitLength_le_of_abs_le_mul_pow_add_one
      (GFx.rdivG ((2 : ℤ) ^ q * den ^ 2) (num ^ 2))
      (Cden * Cden) (q + 2 * R) houtputAbs
  ⟩




/-- Raw-width ledger for the exact coordinate subtraction used when
forming a complex node weight from its two primitive endpoint values. -/
abbrev highBandEtaSpectralSubRawBitLengths
    (q : ℕ) (a b : GFx) (A B : ℕ) : Prop :=
  highBandEtaSpectralSignedIntegerBitLength (a.re - b.re) ≤
    q + Nat.clog 2 (A + B) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength (a.im - b.im) ≤
    q + Nat.clog 2 (A + B) + 1

/-- Both coordinate differences in the exact GFx subtraction have an
explicit signed width whenever the two inputs have coordinate envelopes. -/
theorem highBandEtaSpectralSubRawBitLengths_le
    (q : ℕ) (a b : GFx) (A B : ℕ)
    (ha :
      highBandEtaSpectralCoordinateMagnitude a ≤
        (A : ℝ) * (2 : ℝ) ^ q)
    (hb :
      highBandEtaSpectralCoordinateMagnitude b ≤
        (B : ℝ) * (2 : ℝ) ^ q) :
    highBandEtaSpectralSubRawBitLengths q a b A B := by
  have hAre :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      a ((A : ℝ) * (2 : ℝ) ^ q) ha
  have hAim :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      a ((A : ℝ) * (2 : ℝ) ^ q) ha
  have hBre :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      b ((B : ℝ) * (2 : ℝ) ^ q) hb
  have hBim :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      b ((B : ℝ) * (2 : ℝ) ^ q) hb
  exact ⟨
    highBandEtaSpectralIntegerSubBitLength_le
      a.re b.re A B q hAre hBre,
    highBandEtaSpectralIntegerSubBitLength_le
      a.im b.im A B q hAim hBim
  ⟩




/-- Raw-width ledger for exact coordinatewise addition of two Gaussian
fixed-point words. -/
abbrev highBandEtaSpectralAddRawBitLengths
    (q : ℕ) (a b : GFx) (A B : ℕ) : Prop :=
  highBandEtaSpectralSignedIntegerBitLength (a.re + b.re) ≤
    q + Nat.clog 2 (A + B) + 1 ∧
  highBandEtaSpectralSignedIntegerBitLength (a.im + b.im) ≤
    q + Nat.clog 2 (A + B) + 1

/-- Both coordinate sums have explicit bit lengths under the usual
coordinate-magnitude envelopes for their operands. -/
theorem highBandEtaSpectralAddRawBitLengths_le
    (q : ℕ) (a b : GFx) (A B : ℕ)
    (ha :
      highBandEtaSpectralCoordinateMagnitude a ≤
        (A : ℝ) * (2 : ℝ) ^ q)
    (hb :
      highBandEtaSpectralCoordinateMagnitude b ≤
        (B : ℝ) * (2 : ℝ) ^ q) :
    highBandEtaSpectralAddRawBitLengths q a b A B := by
  have hAre :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      a ((A : ℝ) * (2 : ℝ) ^ q) ha
  have hAim :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      a ((A : ℝ) * (2 : ℝ) ^ q) ha
  have hBre :=
    highBandEtaSpectralCoordinateMagnitude_re_le
      b ((B : ℝ) * (2 : ℝ) ^ q) hb
  have hBim :=
    highBandEtaSpectralCoordinateMagnitude_im_le
      b ((B : ℝ) * (2 : ℝ) ^ q) hb
  exact ⟨
    highBandEtaSpectralIntegerAddBitLength_le
      a.re b.re A B q hAre hBre,
    highBandEtaSpectralIntegerAddBitLength_le
      a.im b.im A B q hAim hBim
  ⟩




/-- Every raw integer temporary in a Taylor coefficient division is at
most 5000 S^2 bits under the scheduled output-precision bound p≤66S.
This deliberately preserves the factorial-denominator O(p^2) growth. -/
theorem highBandEtaSpectralExpCoeffRawBitLengths_le_5000_mul_sq
    (p k S : ℕ) (hS : 1 ≤ S)
    (hp : p ≤ 66 * S) (hk : k ≤ p + 4) :
    highBandEtaSpectralSignedIntegerBitLength ((2 : ℤ) ^ p) ≤
        5000 * S ^ 2 ∧
    highBandEtaSpectralSignedIntegerBitLength (k.factorial : ℤ) ≤
        5000 * S ^ 2 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * ((2 : ℤ) ^ p) + (k.factorial : ℤ)) ≤
        5000 * S ^ 2 ∧
    highBandEtaSpectralSignedIntegerBitLength
        (2 * (k.factorial : ℤ)) ≤
        5000 * S ^ 2 ∧
    highBandEtaSpectralSignedIntegerBitLength (GFx.expCoeff p k).re ≤
        5000 * S ^ 2 := by
  have hcoeff := highBandEtaSpectralExpCoeffRawBitLengths_le p k hk
  rcases hcoeff with ⟨hpow, hfac, hnum, hden, hout⟩
  have hp4 : p + 4 ≤ 70 * S := by omega
  have hp4sq : (p + 4) ^ 2 ≤ 4900 * S ^ 2 := by
    nlinarith
  have hbase : (p + 4) ^ 2 + 3 ≤ 5000 * S ^ 2 := by
    have hSsq : 1 ≤ S ^ 2 := Nat.one_le_pow 2 S hS
    nlinarith
  have houtBound : p + Nat.clog 2 2 + 1 ≤ 5000 * S ^ 2 := by
    norm_num [Nat.clog]
    have hSle : S ≤ S ^ 2 := by nlinarith
    omega
  exact ⟨
    hpow.trans (by omega),
    hfac.trans (by omega),
    hnum.trans (by norm_num [Nat.clog]; omega),
    hden.trans (by norm_num [Nat.clog]; omega),
    hout.trans houtBound
  ⟩




/-- Uniform quadratic-width form of the Taylor coefficient ledger. It
records the factorial-backed division intermediates without pretending
they fit in the output-precision word itself. -/
abbrev highBandEtaSpectralExpCoeffScaledRawBitLengths
    (p k S : ℕ) : Prop :=
  highBandEtaSpectralSignedIntegerBitLength ((2 : ℤ) ^ p) ≤
      5000 * S ^ 2 ∧
  highBandEtaSpectralSignedIntegerBitLength (k.factorial : ℤ) ≤
      5000 * S ^ 2 ∧
  highBandEtaSpectralSignedIntegerBitLength
      (2 * ((2 : ℤ) ^ p) + (k.factorial : ℤ)) ≤
      5000 * S ^ 2 ∧
  highBandEtaSpectralSignedIntegerBitLength
      (2 * (k.factorial : ℤ)) ≤
      5000 * S ^ 2 ∧
  highBandEtaSpectralSignedIntegerBitLength (GFx.expCoeff p k).re ≤
      5000 * S ^ 2

/-- The scheduled Taylor coefficient construction satisfies the
quadratic-width ledger whenever p≤66S. -/
theorem highBandEtaSpectralExpCoeffScaledRawBitLengths_le
    (p k S : ℕ) (hS : 1 ≤ S)
    (hp : p ≤ 66 * S) (hk : k ≤ p + 4) :
    highBandEtaSpectralExpCoeffScaledRawBitLengths p k S :=
  highBandEtaSpectralExpCoeffRawBitLengths_le_5000_mul_sq
    p k S hS hp hk


end ThreeTen
end DirichletDivisor
