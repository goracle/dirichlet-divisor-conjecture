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

/-- Maximum absolute signed-integer coordinate of a Gaussian fixed-point
word, viewed as a real number. -/
def highBandEtaSpectralCoordinateMagnitude (a : GFx) : ℝ :=
  max |(a.re : ℝ)| |(a.im : ℝ)|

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
  have hAre : |(a.re : ℝ)| ≤ A * scale :=
    le_trans (le_max_left _ _) (by simpa [scale] using ha)
  have hAim : |(a.im : ℝ)| ≤ A * scale :=
    le_trans (le_max_right _ _) (by simpa [scale] using ha)
  have hBre : |(b.re : ℝ)| ≤ B * scale :=
    le_trans (le_max_left _ _) (by simpa [scale] using hb)
  have hBim : |(b.im : ℝ)| ≤ B * scale :=
    le_trans (le_max_right _ _) (by simpa [scale] using hb)
  have hmulRR :
      |(a.re : ℝ) * (b.re : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    exact mul_le_mul hAre hBre (abs_nonneg _) (mul_nonneg hB (by positivity))
  have hmulII :
      |(a.im : ℝ) * (b.im : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    exact mul_le_mul hAim hBim (abs_nonneg _) (mul_nonneg hB (by positivity))
  have hmulRI :
      |(a.re : ℝ) * (b.im : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    exact mul_le_mul hAre hBim (abs_nonneg _) (mul_nonneg hB (by positivity))
  have hmulIR :
      |(a.im : ℝ) * (b.re : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    exact mul_le_mul hAim hBre (abs_nonneg _) (mul_nonneg hB (by positivity))
  constructor
  · calc
      |((a.re * b.re - a.im * b.im : ℤ) : ℝ)|
          = |(a.re : ℝ) * (b.re : ℝ) -
              (a.im : ℝ) * (b.im : ℝ)| := by push_cast; rfl
      _ ≤ |(a.re : ℝ) * (b.re : ℝ)| +
            |(a.im : ℝ) * (b.im : ℝ)| :=
          abs_sub_le _ _
      _ ≤ (A * scale) * (B * scale) +
            (A * scale) * (B * scale) :=
          add_le_add hmulRR hmulII
      _ = 2 * A * B * (2 : ℝ) ^ (2 * p) := by
        dsimp [scale]
        rw [← pow_mul]
        ring
  · calc
      |((a.re * b.im + a.im * b.re : ℤ) : ℝ)|
          = |(a.re : ℝ) * (b.im : ℝ) +
              (a.im : ℝ) * (b.re : ℝ)| := by push_cast; rfl
      _ ≤ |(a.re : ℝ) * (b.im : ℝ)| +
            |(a.im : ℝ) * (b.re : ℝ)| :=
          abs_add _ _
      _ ≤ (A * scale) * (B * scale) +
            (A * scale) * (B * scale) :=
          add_le_add hmulRI hmulIR
      _ = 2 * A * B * (2 : ℝ) ^ (2 * p) := by
        dsimp [scale]
        rw [← pow_mul]
        ring

/-- Raw numerator and denominator magnitudes for the nearest-integer
dyadic division used by GFx.rdiv. -/
theorem highBandEtaSpectralRdivRawMagnitude_bounds
    (x : ℤ) (p : ℕ) :
    |((2 * x + (2 : ℤ) ^ p : ℤ) : ℝ)| ≤
        2 * |(x : ℝ)| + (2 : ℝ) ^ p ∧
    |((2 : ℤ) ^ (p + 1) : ℤ) : ℝ| =
        (2 : ℝ) ^ (p + 1) := by
  constructor
  · calc
      |((2 * x + (2 : ℤ) ^ p : ℤ) : ℝ)|
          = |2 * (x : ℝ) + (2 : ℝ) ^ p| := by push_cast; rfl
      _ ≤ |2 * (x : ℝ)| + |(2 : ℝ) ^ p| := abs_add _ _
      _ = 2 * |(x : ℝ)| + (2 : ℝ) ^ p := by
        rw [abs_mul, abs_of_pos (by norm_num : (0:ℝ)<2),
          abs_of_nonneg (by positivity : (0:ℝ)≤(2:ℝ)^p)]
  · rw [abs_of_nonneg (by positivity : (0:ℝ)≤(2:ℝ)^(p+1))]
    push_cast
    rfl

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
      _ ≤ |2 * (x : ℝ)| + |(d : ℝ)| := abs_add _ _
      _ = 2 * |(x : ℝ)| + |(d : ℝ)| := by
        rw [abs_mul, abs_of_pos (by norm_num : (0:ℝ)<2)]
  · rw [Int.cast_mul, abs_mul, abs_of_pos (by norm_num : (0:ℝ)<2)]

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
      _ ≤ _ := abs_add _ _
  have hdiv :
      |(x : ℝ) / (2 : ℝ) ^ p| =
        |(x : ℝ)| / (2 : ℝ) ^ p := by
    rw [abs_div, abs_of_pos hscale]
  rw [hdiv]
  linarith

/-- The companion rounded rational division has the same magnitude
estimate, with its positive integer denominator left explicit. -/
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
      _ ≤ _ := abs_add _ _
  have hdiv :
      |(x : ℝ) / (d : ℝ)| = |(x : ℝ)| / (d : ℝ) := by
    rw [abs_div, abs_of_pos hdR]
  rw [hdiv]
  linarith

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
  have hAre : |(a.re : ℝ)| ≤ A * scale :=
    le_trans (le_max_left _ _) (by simpa [scale] using ha)
  have hAim : |(a.im : ℝ)| ≤ A * scale :=
    le_trans (le_max_right _ _) (by simpa [scale] using ha)
  have hBre : |(b.re : ℝ)| ≤ B * scale :=
    le_trans (le_max_left _ _) (by simpa [scale] using hb)
  have hBim : |(b.im : ℝ)| ≤ B * scale :=
    le_trans (le_max_right _ _) (by simpa [scale] using hb)
  have hmulRR :
      |(a.re : ℝ) * (b.re : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    exact mul_le_mul hAre hBre (abs_nonneg _) (mul_nonneg hB hscale.le)
  have hmulII :
      |(a.im : ℝ) * (b.im : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    exact mul_le_mul hAim hBim (abs_nonneg _) (mul_nonneg hB hscale.le)
  have hmulRI :
      |(a.re : ℝ) * (b.im : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    exact mul_le_mul hAre hBim (abs_nonneg _) (mul_nonneg hB hscale.le)
  have hmulIR :
      |(a.im : ℝ) * (b.re : ℝ)| ≤ (A * scale) * (B * scale) := by
    rw [abs_mul]
    exact mul_le_mul hAim hBre (abs_nonneg _) (mul_nonneg hB hscale.le)
  have hnumRe :
      |((a.re * b.re - a.im * b.im : ℤ) : ℝ)| ≤
        2 * A * B * scale ^ 2 := by
    calc
      |((a.re * b.re - a.im * b.im : ℤ) : ℝ)|
          = |(a.re : ℝ) * (b.re : ℝ) -
              (a.im : ℝ) * (b.im : ℝ)| := by push_cast; rfl
      _ ≤ |(a.re : ℝ) * (b.re : ℝ)| +
            |(a.im : ℝ) * (b.im : ℝ)| :=
          abs_sub_le _ _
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
          abs_add _ _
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
  have hAre : |(a.re : ℝ)| ≤ A * scale :=
    le_trans (le_max_left _ _) (by simpa [scale, highBandEtaSpectralCoordinateMagnitude] using ha)
  have hAim : |(a.im : ℝ)| ≤ A * scale :=
    le_trans (le_max_right _ _) (by simpa [scale, highBandEtaSpectralCoordinateMagnitude] using ha)
  have hBre : |(b.re : ℝ)| ≤ B * scale :=
    le_trans (le_max_left _ _) (by simpa [scale, highBandEtaSpectralCoordinateMagnitude] using hb)
  have hBim : |(b.im : ℝ)| ≤ B * scale :=
    le_trans (le_max_right _ _) (by simpa [scale, highBandEtaSpectralCoordinateMagnitude] using hb)
  have hprod : ∀ x y : ℤ,
      |(x : ℝ)| ≤ A * scale → |(y : ℝ)| ≤ B * scale →
      |((x * y : ℤ) : ℝ)| ≤ A * B * scale ^ 2 := by
    intro x y hx hy
    calc
      |((x * y : ℤ) : ℝ)| = |(x : ℝ) * (y : ℝ)| := by simp
      _ = |(x : ℝ)| * |(y : ℝ)| := abs_mul _ _
      _ ≤ (A * scale) * (B * scale) :=
        mul_le_mul hx hy (abs_nonneg _) (mul_nonneg hB hscale.le)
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
      congr 1 <;> ring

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
        exact add_le_add_right
          (div_le_self (by positivity) hfactReal) 1
      _ ≤ 2 * (2 : ℝ) ^ p := by nlinarith [hscale]
  change max
    |((GFx.rdivG ((2 : ℤ) ^ p) (k.factorial : ℤ) : ℤ) : ℝ)|
    |((0 : ℤ) : ℝ)| ≤ 2 * (2 : ℝ) ^ p
  exact max_le hcoef (by norm_num)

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
  induction n with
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
          apply add_le_add_left
          have hAterm :
              A * ((n : ℝ) * (B + 1)) * (2 : ℝ) ^ p ≤
                ((n : ℝ) * (B + 1)) * (2 : ℝ) ^ p := by
            exact mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_right hAone hC0)
              (by positivity)
          nlinarith [hAterm, hscale]
        _ = ((n + 1 : ℕ) : ℝ) * (B + 1) * (2 : ℝ) ^ p := by
          push_cast
          ring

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
    exact max_le (by norm_num) hT
  have hcoeff : ∀ j, highBandEtaSpectralCoordinateMagnitude
      (GFx.expCoeff p j) ≤ (2 : ℝ) * (2 : ℝ) ^ p := by
    intro j
    exact highBandEtaSpectralExpCoeff_coordinateMagnitude_le p j
  have hhorner :=
    highBandEtaSpectralHornerCoordinateMagnitude_le
      p (p + 4) z (GFx.expCoeff p) 1 2
      (by norm_num) (by norm_num) (by norm_num) hz
      (Or.inl rfl) hcoeff
  simpa [GFx.expI, z] using hhorner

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
    exact max_le hT (by norm_num)
  have hcoeff : ∀ j, highBandEtaSpectralCoordinateMagnitude
      (GFx.expCoeff p j) ≤ (2 : ℝ) * (2 : ℝ) ^ p := by
    intro j
    exact highBandEtaSpectralExpCoeff_coordinateMagnitude_le p j
  have hhorner :=
    highBandEtaSpectralHornerCoordinateMagnitude_le
      p (p + 4) z (GFx.expCoeff p) 1 2
      (by norm_num) (by norm_num) (by norm_num) hz
      (Or.inr rfl) hcoeff
  simpa [GFx.expReal, z] using hhorner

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
      ring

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
    rw [Complex.norm_real, Real.norm_eq_abs,
      abs_of_pos (inv_pos hmassPos)]
    apply (inv_le_iff₀ hmassPos).2
    nlinarith [hmassLower]
  have hpow : 1 ≤ (2 : ℝ) ^ q :=
    one_le_pow₀ (by norm_num)
  have hround :
      1 / (2 * (2 : ℝ) ^ q) ≤ 1 / 2 := by
    apply (div_le_iff₀ (by positivity : (0 : ℝ) <
      2 * (2 : ℝ) ^ q)).2
    nlinarith [hpow]
  have hmassError : 32 * εM ≤ 4 :=
    mul_le_mul_of_nonneg_left hsmall (by norm_num)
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
            (GFx.highBandKernelFixedPointEtaDyadic pArg q
              (GFx.bumpMassGridNumerator r pArg j)
              (GFx.bumpMassInvFixed q (GFx.bumpMassFixed r pArg q))) ≤
          19 * (2 : ℝ) ^ q := by
      calc
        _ ≤ 2 * 9 * (2 : ℝ) ^ q + 1 := by
          simpa [GFx.highBandKernelFixedPointEtaDyadic] using hmul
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
  simpa [highBandEtaSpectralFixedPointDFTSum, q, M, terms] using hsum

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
          (bumpMassGridPoint r pArg j :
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
      _ ≤ _ := add_le_add_left
        (mul_le_mul_of_nonneg_left hangleM (by norm_num))
        _
  have hunit :
      ‖AddCircle.fourier (-m)
          (bumpMassGridPoint r pArg j :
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
      (bumpMassGridPoint r pArg j : AddCircle highBandEtaPeriod))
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
    calc
      _ = highBandEtaSpectralPrimitivePhaseErrorBound p0 k L := by rfl
      _ ≤ 1 / (2 : ℝ) ^ (9 * lgN) := by
        simpa [p0, k, L, lgN] using hphaseBound
      _ ≤ 1 := hone
  have hresult :=
    highBandEtaSpectralFixedPointPhase_coordinateMagnitude_le_of_error_envelope
      p0 k r pArg j m L hrArg
      (by simpa [r] using hj) hmode hRangeL hAngleSmallL hp0 hphaseBound'
  simpa [r, pArg, p0, k, q,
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
          (bumpMassGridPoint r pArg j :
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
      (bumpMassGridPoint r pArg j : AddCircle highBandEtaPeriod))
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
    rw [abs_of_nonneg (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ q)]
    push_cast
    rfl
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
    ring
  change max
    |((GFx.rdivG ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1)) : ℤ) : ℝ)|
    |((0 : ℤ) : ℝ)| ≤
      (1 / M + 1 / (2 : ℝ) ^ q) * (2 : ℝ) ^ q
  rw [htarget]
  exact max_le hreal (by positivity)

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
    exact_mod_cast hsize
  have hratio :
      (1 / M + 1 / (2 : ℝ) ^ q) * (77 * M) ≤ 154 := by
    have hsplit :
        (1 / M + 1 / (2 : ℝ) ^ q) * (77 * M) =
          77 * (1 + M / (2 : ℝ) ^ q) := by
      field_simp
      ring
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
      simpa [q, M, highBandEtaSpectralFixedPointDFTCoefficient] using hprod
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
      (by simpa [q] using hEta)
      (by simpa [q] using hPhase)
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
      _ ≤ _ := add_le_add_left
        (mul_le_mul_of_nonneg_left hangleM (by norm_num))
        _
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
    calc
      _ = highBandEtaSpectralPrimitivePhaseErrorBound p0 k L := by rfl
      _ ≤ 1 / (2 : ℝ) ^ (9 * lgN) := by
        simpa [p0, k, L, lgN] using hphaseBound
      _ ≤ 1 := hone
  have hresult :=
    highBandEtaSpectralRationalPhase_coordinateMagnitude_le_of_error_envelope
      p0 k num den m L hden hx hmode hRangeL hAngleSmallL hp0 hphaseBound'
  simpa [p0, k, q, highBandEtaSpectralOutputBits,
    highBandEtaSpectralPiBits, highBandEtaSpectralRangeBits] using hresult

/-- Exact fixed-point addition adds coordinate magnitudes without
any rounding loss. -/
theorem highBandEtaSpectralCoordinateMagnitude_add_le
    (a b : GFx) (A B : ℝ)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤ A)
    (hb : highBandEtaSpectralCoordinateMagnitude b ≤ B) :
    highBandEtaSpectralCoordinateMagnitude (GFx.add a b) ≤ A + B := by
  have hAre : |(a.re : ℝ)| ≤ A :=
    le_trans (le_max_left _ _) (by simpa [highBandEtaSpectralCoordinateMagnitude] using ha)
  have hAim : |(a.im : ℝ)| ≤ A :=
    le_trans (le_max_right _ _) (by simpa [highBandEtaSpectralCoordinateMagnitude] using ha)
  have hBre : |(b.re : ℝ)| ≤ B :=
    le_trans (le_max_left _ _) (by simpa [highBandEtaSpectralCoordinateMagnitude] using hb)
  have hBim : |(b.im : ℝ)| ≤ B :=
    le_trans (le_max_right _ _) (by simpa [highBandEtaSpectralCoordinateMagnitude] using hb)
  unfold highBandEtaSpectralCoordinateMagnitude GFx.add
  apply max_le
  · simpa only [Int.cast_add] using
      (abs_add (a.re : ℝ) (b.re : ℝ)).trans (add_le_add hAre hBre)
  · simpa only [Int.cast_add] using
      (abs_add (a.im : ℝ) (b.im : ℝ)).trans (add_le_add hAim hBim)

/-- Exact subtraction obeys the same coordinate growth bound as addition. -/
theorem highBandEtaSpectralCoordinateMagnitude_sub_le
    (a b : GFx) (A B : ℝ)
    (ha : highBandEtaSpectralCoordinateMagnitude a ≤ A)
    (hb : highBandEtaSpectralCoordinateMagnitude b ≤ B) :
    highBandEtaSpectralCoordinateMagnitude (GFx.sub a b) ≤ A + B := by
  have hAre : |(a.re : ℝ)| ≤ A :=
    le_trans (le_max_left _ _) (by simpa [highBandEtaSpectralCoordinateMagnitude] using ha)
  have hAim : |(a.im : ℝ)| ≤ A :=
    le_trans (le_max_right _ _) (by simpa [highBandEtaSpectralCoordinateMagnitude] using ha)
  have hBre : |(b.re : ℝ)| ≤ B :=
    le_trans (le_max_left _ _) (by simpa [highBandEtaSpectralCoordinateMagnitude] using hb)
  have hBim : |(b.im : ℝ)| ≤ B :=
    le_trans (le_max_right _ _) (by simpa [highBandEtaSpectralCoordinateMagnitude] using hb)
  unfold highBandEtaSpectralCoordinateMagnitude GFx.sub
  apply max_le
  · simpa only [Int.cast_sub] using
      (abs_sub_le (a.re : ℝ) (b.re : ℝ)).trans (add_le_add hAre hBre)
  · simpa only [Int.cast_sub] using
      (abs_sub_le (a.im : ℝ) (b.im : ℝ)).trans (add_le_add hAim hBim)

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
        rw [neg_div, abs_neg, abs_of_pos (by exact_mod_cast hden)]
        norm_num) hmode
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
  simpa [two_mul] using hsum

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
      nlinarith [hpow]
    exact hscalar.trans hone
  have htargetNorm :
      ‖(-Complex.I *
        (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖ ≤ 1 := by
    rw [norm_mul, Complex.norm_I]
    have hmR : 1 ≤ (m : ℝ) := by
      exact_mod_cast (show 1 ≤ m by omega)
    have hpi : 1 ≤ Real.pi := by linarith [Real.pi_gt_three]
    have hden : 1 ≤ Real.pi * (m : ℝ) :=
      mul_le_mul hpi hmR (by norm_num) (by norm_num)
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
      nlinarith [hpow]
    exact hscalar.trans hone
  have htargetNorm :
      ‖(Complex.I *
        (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖ ≤ 1 := by
    rw [norm_mul, Complex.norm_I]
    have hmR : 1 ≤ (m : ℝ) := by
      exact_mod_cast (show 1 ≤ m by omega)
    have hpi : 1 ≤ Real.pi := by linarith [Real.pi_gt_three]
    have hden : 1 ≤ Real.pi * (m : ℝ) :=
      mul_le_mul hpi hmR (by norm_num) (by norm_num)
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
      (by simpa [Int.cast_natCast, abs_neg, abs_of_nonneg
        (show 0 ≤ (m : ℝ) by positivity)] using hmInt)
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
  have hmInt :
      |(-(m : ℤ) : ℝ)| ≤
        (highBandEtaSpectralPrimitiveCutoff N : ℝ) := by
    rw [Int.cast_neg, Int.cast_natCast, abs_neg,
      abs_of_nonneg (show 0 ≤ (m : ℝ) by positivity)]
    exact hmode
  have hcoeff :=
    highBandEtaSpectralFixedPointDFTCoefficient_coordinateMagnitude_le_of_schedule
      N (-(m : ℤ)) (by omega) hTarget hmInt hbudget hsmall
  have hscalar :=
    highBandEtaSpectralNegativeModeScalar_coordinateMagnitude_le_of_schedule
      N m hN hTarget hm hmode
  have hphase :=
    highBandEtaSpectralRationalPhaseDifference_coordinateMagnitude_le_of_schedule
      N num den (m : ℤ) (by omega) hTarget hden hx hmInt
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
      N 0 (by omega) hTarget (by positivity) hbudget hsmall
  have hoffError :=
    highBandEtaSpectralRationalOffsetFixedPoint_error q num den hden
  have hxlo : -1 ≤ (num : ℝ) / (den : ℝ) := (abs_le.mp hx).1
  have hxhi : (num : ℝ) / (den : ℝ) ≤ 1 := (abs_le.mp hx).2
  have hoffTarget :
      ‖((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ)‖ ≤ 2 := by
    rw [Complex.norm_real, Real.norm_eq_abs]
    rw [abs_of_nonneg (by linarith : 0 ≤ (num : ℝ) / (den : ℝ) + 1)]
    linarith
  have hroundOne :
      1 / (2 * (2 : ℝ) ^ q) ≤ 1 := by
    apply (div_le_one (by positivity)).2
    have hp := one_le_pow₀ (by norm_num : (1:ℝ) ≤ 2)
    nlinarith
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
      q (GFx.highBandEtaSpectralRationalOffsetFixedPoint q num den) 3 hoffNorm
  have hprod :=
    highBandEtaSpectralCoordinateMagnitude_mulR_le
      q
      (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k 0)
      (GFx.highBandEtaSpectralRationalOffsetFixedPoint q num den)
      309 3 (by norm_num) (by norm_num) hcoeff hoff
  have hscale : (1 : ℝ) ≤ (2 : ℝ) ^ q :=
    one_le_pow₀ (by norm_num)
  have hprod' :
      highBandEtaSpectralCoordinateMagnitude
          (GFx.mulR q
            (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k 0)
            (GFx.highBandEtaSpectralRationalOffsetFixedPoint q num den)) ≤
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
      hzero hinner
  have hdef :
      highBandEtaSpectralPrimitiveFiniteSumFixedPoint r pArg p0 k L num den =
        GFx.add
          (highBandEtaSpectralZeroModeTermFixedPoint r pArg p0 k num den)
          (GFx.add
            (highBandEtaSpectralFixedPointTermSum q L posTerms)
            (highBandEtaSpectralFixedPointTermSum q L negTerms)) := by
    simp [highBandEtaSpectralPrimitiveFiniteSumFixedPoint,
      posTerms, negTerms, r, pArg, p0, k, q]
  rw [hdef]
  calc
    _ ≤ 1855 * (2 : ℝ) ^ q +
        2 * (L : ℝ) * (9897 * (2 : ℝ) ^ q) := by
      simpa [A, highBandEtaSpectralCoordinateMagnitude] using hwhole
    _ = (1855 + 19794 * (L : ℝ)) * (2 : ℝ) ^ q := by ring
  simpa [q, r, pArg, p0, k,
    highBandEtaSpectralOutputBits,
    highBandEtaSpectralPiBits,
    highBandEtaSpectralRangeBits]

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
  · simp [highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped,
      hlow, highBandEtaSpectralCoordinateMagnitude]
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
      have hlastRe : |(terms L).re| ≤ A := by
        exact le_trans (le_max_left _ _)
          (by simpa [highBandEtaSpectralCoordinateMagnitude] using hlast)
      have hlastIm : |(terms L).im| ≤ A := by
        exact le_trans (le_max_right _ _)
          (by simpa [highBandEtaSpectralCoordinateMagnitude] using hlast)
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
              |(terms L).re| := abs_add _ _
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
              |(terms L).im| := abs_add _ _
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
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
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
    (hp0 : p0 ≤ 36 * S) (hk : k ≤ 28 * S) :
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
