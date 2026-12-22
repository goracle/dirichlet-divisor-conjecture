module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralFixedPoint
public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralPrimitiveSeries
public import DirichletDivisor.FrequencyLocalized.FixedPointRecipSqrt
public import DirichletDivisor.FrequencyLocalized.FixedPointPi

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open GFx

/-- A real fixed-point denominator for the integrated Fourier-mode factor
1/(πm). At precision q, piFx q represents an approximation to π·2^q. -/
def highBandEtaSpectralPiModeDenominator (q m : ℕ) : GFx :=
  ⟨(m : ℤ) * piFx q, 0⟩

/-- The fixed-point denominator represents m*piFx(q)/2^q exactly. -/
theorem val_highBandEtaSpectralPiModeDenominator
    (q m : ℕ) :
    val q (highBandEtaSpectralPiModeDenominator q m) =
      (((m : ℝ) * (piFx q : ℝ) / (2 : ℝ) ^ q : ℝ) : ℂ) := by
  apply Complex.ext
  · rw [Complex.ofReal_re]
    simp [val, highBandEtaSpectralPiModeDenominator]
    try ring
  · rw [Complex.ofReal_im]
    simp [val, highBandEtaSpectralPiModeDenominator]

/-- The Machin approximation to pi is above 2 at every precision q >= 8.
The crude bound 20(q+1) <= 2^q is sufficient. -/
theorem piFx_scaled_gt_two
    (q : ℕ) (hq : 8 ≤ q) :
    2 < (piFx q : ℝ) / (2 : ℝ) ^ q := by
  have hnat : 20 * (q + 1) ≤ 2 ^ q := by
    induction q, hq using Nat.le_induction with
    | base =>
        norm_num
    | succ q hq ih =>
        have hstep : 20 * (q + 1 + 1) ≤ 2 * (20 * (q + 1)) := by omega
        calc
          20 * (q + 1 + 1) ≤ 2 * (20 * (q + 1)) := hstep
          _ ≤ 2 * 2 ^ q := Nat.mul_le_mul_left 2 ih
          _ = 2 ^ (q + 1) := by rw [pow_succ]; ring
  have hnum : 20 * ((q : ℝ) + 1) ≤ (2 : ℝ) ^ q := by
    exact_mod_cast hnat
  have hden : 0 < (2 : ℝ) ^ q := by positivity
  have hsmall :
      20 * ((q : ℝ) + 1) / (2 : ℝ) ^ q ≤ 1 := by
    apply (div_le_iff₀ hden).2
    simpa using hnum
  have hpiErr := piFx_error q
  have hpiLower := (abs_le.mp hpiErr).1
  have hpi3 : 3 < Real.pi := Real.pi_gt_three
  linarith

/-- In particular, the integer denominator used by the fixed-point
reciprocal is strictly positive. -/
theorem piFx_pos_of_eight_le
    (q : ℕ) (hq : 8 ≤ q) : 0 < piFx q := by
  have hden : 0 < (2 : ℝ) ^ q := by positivity
  have hscaled := piFx_scaled_gt_two q hq
  have hreal : 0 < (piFx q : ℝ) := by
    by_contra hneg
    push Not at hneg
    have h2 := div_nonpos_of_nonpos_of_nonneg hneg hden.le
    linarith
  exact_mod_cast hreal

/-- The rounded reciprocal of πm, represented at scale 2^-q. It uses the
generic fixed-point complex reciprocal, not an external inverse oracle. -/
noncomputable def highBandEtaSpectralInversePiMode
    (q m : ℕ) : GFx :=
  GFx.recip q (highBandEtaSpectralPiModeDenominator q m)

/-- Fixed-point construction of the integrated-mode scalar 1/(πm).
The error consists of one reciprocal rounding and the certified Machin-π
error, amplified by the mode number m. -/
theorem highBandEtaSpectralInversePiMode_error
    (q m : ℕ) (hq : 8 ≤ q) (hm : 0 < m) :
    ‖val q (highBandEtaSpectralInversePiMode q m) -
      (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)‖ ≤
      1 / 2 ^ q +
        (m : ℝ) * (20 * ((q : ℝ) + 1) / 2 ^ q) := by
  let d : GFx := highBandEtaSpectralPiModeDenominator q m
  let A : ℝ := (m : ℝ) * (piFx q : ℝ) / (2 : ℝ) ^ q
  let B : ℝ := Real.pi * (m : ℝ)
  let ε : ℝ := 20 * ((q : ℝ) + 1) / (2 : ℝ) ^ q
  have hmR : 0 < (m : ℝ) := by exact_mod_cast hm
  have hmOne : 1 ≤ (m : ℝ) := by exact_mod_cast (show 1 ≤ m by omega)
  have hpiApprox := piFx_scaled_gt_two q hq
  have hpiReal : 0 < (piFx q : ℝ) := by
    have hden2 : (0 : ℝ) < (2 : ℝ) ^ q := by positivity
    by_contra hneg
    push Not at hneg
    have h2 := div_nonpos_of_nonpos_of_nonneg hneg hden2.le
    linarith
  have hmInt : 0 < (m : ℤ) := by exact_mod_cast hm
  have hpiInt : 0 < piFx q := piFx_pos_of_eight_le q hq
  have hdenInt : 0 < d.re * d.re + d.im * d.im := by
    have hmp := mul_pos hmInt hpiInt
    have hre : d.re = (m : ℤ) * piFx q := rfl
    have him : d.im = 0 := rfl
    rw [hre, him]
    nlinarith
  have hvalD :
      val q d = (A : ℂ) := by
    dsimp [d, A]
    exact val_highBandEtaSpectralPiModeDenominator q m
  have hApos : 0 < A := by
    dsimp [A]
    exact div_pos (mul_pos hmR hpiReal) (by positivity)
  have hBpos : 0 < B := by
    dsimp [B]
    exact mul_pos Real.pi_pos hmR
  have hAlo : 2 * (m : ℝ) ≤ A := by
    have h := mul_le_mul_of_nonneg_left
      (le_of_lt hpiApprox) hmR.le
    have heq :
        (m : ℝ) * ((piFx q : ℝ) / (2 : ℝ) ^ q) = A := by
      dsimp [A]
      ring
    rw [← heq]
    linarith [h]
  have hBlo : 3 * (m : ℝ) ≤ B := by
    dsimp [B]
    exact mul_le_mul_of_nonneg_right
      (le_of_lt Real.pi_gt_three) hmR.le
  have hprodMul :
      (2 * (m : ℝ)) * (3 * (m : ℝ)) ≤ A * B :=
    mul_le_mul hAlo hBlo (by positivity) hApos.le
  have hprod : 1 ≤ A * B := by
    calc
      1 ≤ (2 * (m : ℝ)) * (3 * (m : ℝ)) := by nlinarith
      _ ≤ A * B := hprodMul
  have hpiError : |(piFx q : ℝ) / (2 : ℝ) ^ q - Real.pi| ≤ ε := by
    simpa [ε] using piFx_error q
  have hAdiff : A - B =
      (m : ℝ) * ((piFx q : ℝ) / (2 : ℝ) ^ q - Real.pi) := by
    dsimp [A, B]
    ring
  have hAerr : |A - B| ≤ (m : ℝ) * ε := by
    rw [hAdiff, abs_mul, abs_of_pos hmR]
    exact mul_le_mul_of_nonneg_left hpiError hmR.le
  have hInvEq : A⁻¹ - B⁻¹ = (B - A) / (A * B) := by
    field_simp [ne_of_gt hApos, ne_of_gt hBpos]
  have hInvErr : |A⁻¹ - B⁻¹| ≤ (m : ℝ) * ε := by
    rw [hInvEq, abs_div, abs_of_pos (mul_pos hApos hBpos)]
    apply (div_le_iff₀ (mul_pos hApos hBpos)).2
    have hnum : |B - A| ≤ (m : ℝ) * ε := by
      simpa [abs_sub_comm] using hAerr
    have hnonneg : 0 ≤ (m : ℝ) * ε := by
      dsimp [ε]
      positivity
    have hden :
        (m : ℝ) * ε ≤ (m : ℝ) * ε * (A * B) := by
      calc
        (m : ℝ) * ε = (m : ℝ) * ε * 1 := by ring
        _ ≤ (m : ℝ) * ε * (A * B) :=
          mul_le_mul_of_nonneg_left hprod hnonneg
    exact le_trans hnum hden
  have hrecip := GFx.recip_error q d hdenInt
  have hrecip' :
      ‖val q (GFx.recip q d) - ((A⁻¹ : ℝ) : ℂ)‖ ≤
        1 / 2 ^ q := by
    simpa only [hvalD, Complex.ofReal_inv] using hrecip
  have hscalar :
      ‖((A⁻¹ : ℝ) : ℂ) - ((B⁻¹ : ℝ) : ℂ)‖ ≤
        (m : ℝ) * ε := by
    rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
    exact hInvErr
  calc
    ‖val q (highBandEtaSpectralInversePiMode q m) -
        (((B⁻¹ : ℝ) : ℂ))‖
      ≤ ‖val q (GFx.recip q d) - ((A⁻¹ : ℝ) : ℂ)‖ +
          ‖((A⁻¹ : ℝ) : ℂ) - ((B⁻¹ : ℝ) : ℂ)‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q + (m : ℝ) * ε :=
      add_le_add hrecip' hscalar
    _ = 1 / 2 ^ q +
        (m : ℝ) * (20 * ((q : ℝ) + 1) / 2 ^ q) := by
      rfl

/-! ## Fixed-point characters at arbitrary rational endpoints -/

/-- Rounded numerator for the character exp(-π i m x), where x is
represented exactly as num/den.  The scaled integer approximation to π is
an explicit argument so callers can share one Machin computation across
all phase evaluations in a setup. -/
def highBandEtaSpectralRationalPhaseNumeratorWithPi
    (piScaled : ℤ) (num den : ℤ) (m : ℤ) : ℤ :=
  rdivG (-piScaled * m * num) den

/-- Fixed-point rational character with a caller-supplied, cached scaled π. -/
def highBandEtaSpectralRationalPhaseWithPi
    (p0 k : ℕ) (piScaled num den : ℤ) (m : ℤ) : GFx :=
  squareN (p0 + k + 2) k
    (expIwide (p0 + k)
      (highBandEtaSpectralRationalPhaseNumeratorWithPi
        piScaled num den m))

/-- The legacy numerator computes Machin π internally. -/
def highBandEtaSpectralRationalPhaseNumerator
    (p0 : ℕ) (num den : ℤ) (m : ℤ) : ℤ :=
  highBandEtaSpectralRationalPhaseNumeratorWithPi
    (piFx p0) num den m

/-- The legacy phase constructor is exactly the cached constructor supplied
with the canonical Machin approximation. -/
def highBandEtaSpectralRationalPhase
    (p0 k : ℕ) (num den : ℤ) (m : ℤ) : GFx :=
  highBandEtaSpectralRationalPhaseWithPi
    p0 k (piFx p0) num den m

/-- Cached and legacy phase numerators agree when supplied the same π value. -/
theorem highBandEtaSpectralRationalPhaseNumeratorWithPi_eq
    (p0 : ℕ) (num den : ℤ) (m : ℤ) :
    highBandEtaSpectralRationalPhaseNumeratorWithPi
      (piFx p0) num den m =
    highBandEtaSpectralRationalPhaseNumerator p0 num den m := by
  rfl

/-- Cached and legacy rational phases agree definitionally. -/
theorem highBandEtaSpectralRationalPhaseWithPi_eq
    (p0 k : ℕ) (num den : ℤ) (m : ℤ) :
    highBandEtaSpectralRationalPhaseWithPi
      p0 k (piFx p0) num den m =
    highBandEtaSpectralRationalPhase p0 k num den m := by
  rfl

/-- The rational phase numerator approximates the exact angle after
division by 2^p0. The denominator contributes one half-ulp; the Machin π
error is multiplied by |m x|. -/
theorem highBandEtaSpectralRationalPhaseNumerator_angle_error
    (p0 : ℕ) (num den : ℤ) (m : ℤ)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1) :
    |((highBandEtaSpectralRationalPhaseNumerator p0 num den m : ℤ) : ℝ) /
          2 ^ p0 -
        (-Real.pi * (m : ℝ) * ((num : ℝ) / (den : ℝ)))| ≤
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) := by
  let T : ℝ := highBandEtaSpectralRationalPhaseNumerator p0 num den m
  let x : ℝ := (num : ℝ) / (den : ℝ)
  let D : ℝ := (den : ℝ)
  have hDpos : 0 < D := by
    show (0 : ℝ) < (den : ℝ)
    exact_mod_cast hden
  have hround :=
    rdivG_error
      (-(piFx p0) * m * num) den hden
  have hroundCast :
      |T - (-(piFx p0 : ℝ) * (m : ℝ) * (num : ℝ) / D)| ≤
        1 / 2 := by
    simpa [T, D, highBandEtaSpectralRationalPhaseNumerator,
      highBandEtaSpectralRationalPhaseNumeratorWithPi,
      Int.cast_mul, Int.cast_neg, div_eq_mul_inv,
      mul_assoc, mul_left_comm, mul_comm] using hround
  have hscale :
      (-(piFx p0 : ℝ) * (m : ℝ) * (num : ℝ) / D) /
          2 ^ p0 =
        -((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * x := by
    dsimp [x, D]
    field_simp
    try ring
  have hroundScaled :
      |T / 2 ^ p0 -
        (-((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * x)| ≤
        1 / (2 * 2 ^ p0) := by
    rw [← hscale, ← sub_div, abs_div,
      abs_of_pos (by positivity : (0 : ℝ) < 2 ^ p0)]
    calc
      |T - (-(piFx p0 : ℝ) * (m : ℝ) * (num : ℝ) / D)| /
          2 ^ p0
        ≤ (1 / 2) / 2 ^ p0 :=
          div_le_div_of_nonneg_right hroundCast (by positivity)
      _ = 1 / (2 * 2 ^ p0) := by ring
  have hpi := piFx_error p0
  have hpiScaled :
      |(-((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * x) -
        (-Real.pi * (m : ℝ) * x)| ≤
        20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 := by
    have hfactor :
        |(-((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * x) -
            (-Real.pi * (m : ℝ) * x)| =
          (|(m : ℝ)| * |x|) *
            |(piFx p0 : ℝ) / 2 ^ p0 - Real.pi| := by
      have heq :
          (-((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * x) -
              (-Real.pi * (m : ℝ) * x) =
            ((m : ℝ) * x) *
              (Real.pi - (piFx p0 : ℝ) / 2 ^ p0) := by ring
      rw [heq, abs_mul, abs_mul, abs_sub_comm]
    rw [hfactor]
    calc
      (|(m : ℝ)| * |x|) *
          |(piFx p0 : ℝ) / 2 ^ p0 - Real.pi|
        ≤ (|(m : ℝ)| * 1) *
            |(piFx p0 : ℝ) / 2 ^ p0 - Real.pi| :=
          mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left hx (abs_nonneg _))
            (abs_nonneg _)
      _ = |(m : ℝ)| *
            |(piFx p0 : ℝ) / 2 ^ p0 - Real.pi| := by ring
      _ ≤ |(m : ℝ)| *
            (20 * ((p0 : ℝ) + 1) / 2 ^ p0) :=
          mul_le_mul_of_nonneg_left hpi (abs_nonneg _)
      _ = 20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 := by ring
  calc
    |T / 2 ^ p0 -
        (-Real.pi * (m : ℝ) * x)|
      ≤ |T / 2 ^ p0 -
            (-((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * x)| +
          |(-((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * x) -
            (-Real.pi * (m : ℝ) * x)| :=
        abs_sub_le _ _ _
    _ ≤ 1 / (2 * 2 ^ p0) +
        20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 :=
      add_le_add hroundScaled hpiScaled
    _ = 20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) := by ring

/-- The rational endpoint phase is certified directly against its exact
oscillatory exponential. -/
theorem highBandEtaSpectralRationalPhase_error
    (p0 k : ℕ) (num den : ℤ) (m : ℤ)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hRange : 16 * |(m : ℝ)| ≤ 2 ^ (k + 1))
    (hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralRationalPhase p0 k num den m) -
      Complex.exp
        (Complex.I *
          ((-Real.pi * (m : ℝ) *
            ((num : ℝ) / (den : ℝ)) : ℝ) : ℂ))‖ ≤
      realExpSquareError (p0 + k + 2)
        ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
          2 ^ (p0 + k + 2)) k +
        2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) := by
  let q : ℕ := p0 + k + 2
  let T : ℤ := highBandEtaSpectralRationalPhaseNumerator p0 num den m
  let θ : ℝ := -Real.pi * (m : ℝ) * ((num : ℝ) / (den : ℝ))
  let e0 : ℝ :=
    (18 * ((q : ℝ) + 4) + 4) / 2 ^ q
  have hAngle :=
    highBandEtaSpectralRationalPhaseNumerator_angle_error
      p0 num den m hden hx
  have hTbound : |(T : ℝ)| ≤ 4 * 2 ^ (p0 + k) := by
    have htheta : |θ| ≤ 2 ^ (k + 1) := by
      dsimp [θ]
      rw [abs_mul, abs_mul, abs_neg, abs_of_pos Real.pi_pos]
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
        _ ≤ 2 ^ (k + 1) := hRange
    have hAngleBound :
        20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤ 1 := hAngleSmall
    have hTscaled :
        |(T : ℝ) / 2 ^ p0| ≤
          (2 : ℝ) ^ (k + 1) + 1 := by
      have htriangle :
          |(T : ℝ) / 2 ^ p0| ≤
            |(T : ℝ) / 2 ^ p0 - θ| + |θ| := by
        have := abs_sub_abs_le_abs_sub ((T : ℝ) / 2 ^ p0) θ
        linarith
      have hA1 := le_trans hAngle hAngleBound
      linarith [htriangle, hA1, htheta]
    have hpow : (2 : ℝ) ^ (k + 1) + 1 ≤
        4 * (2 : ℝ) ^ k := by
      have hk : 1 ≤ (2 : ℝ) ^ k :=
        one_le_pow₀ (by norm_num)
      rw [pow_succ]
      linarith
    have hfinal : |(T : ℝ) / 2 ^ p0| ≤
        4 * (2 : ℝ) ^ k :=
      le_trans hTscaled (by linarith)
    have hscalePos : 0 < (2 : ℝ) ^ p0 := by positivity
    have hfinal' :
        |(T : ℝ)| ≤
          (4 * (2 : ℝ) ^ k) * (2 : ℝ) ^ p0 := by
      have := hfinal
      rw [abs_div, abs_of_pos hscalePos] at this
      exact (div_le_iff₀ hscalePos).mp this
    calc
      |(T : ℝ)| ≤
          (4 * (2 : ℝ) ^ k) * (2 : ℝ) ^ p0 := hfinal'
      _ = 4 * 2 ^ (p0 + k) := by
        rw [pow_add]
        ring
  have hbase :=
    expIwide_error (p0 + k) hp0 T hTbound
  have hbase' :
      ‖val q (expIwide (p0 + k) T) -
        Complex.exp
          (Complex.I * (((T : ℝ) / 2 ^ (p0 + k) : ℝ) : ℂ))‖ ≤ e0 := by
    simpa [q, e0] using hbase
  have he0 : 0 ≤ e0 := by
    dsimp [e0]
    positivity
  have htargetNorm :
      ‖Complex.exp
        (Complex.I * (((T : ℝ) / 2 ^ (p0 + k) : ℝ) : ℂ))‖ = 1 :=
    norm_exp_I_mul _
  have hsquare :=
    squareN_error q k (expIwide (p0 + k) T)
      (Complex.exp
        (Complex.I * (((T : ℝ) / 2 ^ (p0 + k) : ℝ) : ℂ)))
      e0 (by rw [htargetNorm]) he0 hbase'
  have htarget :
      Complex.exp
          (Complex.I * (((T : ℝ) / 2 ^ (p0 + k) : ℝ) : ℂ)) ^
          (2 ^ k) =
        Complex.exp (Complex.I * (((T : ℝ) / 2 ^ p0 : ℝ) : ℂ)) := by
    rw [← Complex.exp_natCast_mul]
    congr 1
    push_cast
    field_simp [pow_add]
    ring
  have hangleSmall' :
      |(T : ℝ) / 2 ^ p0 - θ| ≤ 1 :=
    hAngle.trans hAngleSmall
  have hexpAngle := complexExp_I_angle_sub_le
    ((T : ℝ) / 2 ^ p0) θ hangleSmall'
  have hsquare' :
      ‖val q (squareN q k (expIwide (p0 + k) T)) -
        Complex.exp (Complex.I * (((T : ℝ) / 2 ^ p0 : ℝ) : ℂ))‖ ≤
        realExpSquareError q e0 k := by
    rw [htarget] at hsquare
    exact hsquare
  have hdef : highBandEtaSpectralRationalPhase
      p0 k num den m =
        squareN q k (expIwide (p0 + k) T) := by
    change highBandEtaSpectralRationalPhaseWithPi
        p0 k (piFx p0) num den m =
      squareN q k (expIwide (p0 + k)
        (highBandEtaSpectralRationalPhaseNumeratorWithPi
          (piFx p0) num den m))
    simp [q, T, highBandEtaSpectralRationalPhaseWithPi,
      highBandEtaSpectralRationalPhaseNumerator,
      highBandEtaSpectralRationalPhaseNumeratorWithPi]
  rw [hdef]
  calc
    ‖val q (squareN q k (expIwide (p0 + k) T)) -
        Complex.exp (Complex.I * (θ : ℂ))‖
      ≤ ‖val q (squareN q k (expIwide (p0 + k) T)) -
            Complex.exp (Complex.I * (((T : ℝ) / 2 ^ p0 : ℝ) : ℂ))‖ +
          ‖Complex.exp
            (Complex.I * (((T : ℝ) / 2 ^ p0 : ℝ) : ℂ)) -
              Complex.exp (Complex.I * (θ : ℂ))‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ realExpSquareError q e0 k +
        2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) := by
          apply add_le_add hsquare'
          have h2 :
              2 * |(T : ℝ) / 2 ^ p0 - θ| ≤
                2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
                  1 / (2 * 2 ^ p0)) := by
            linarith
          exact le_trans hexpAngle h2

/-- The fixed-point rational character approximates the corresponding
AddCircle Fourier character directly. -/
theorem highBandEtaSpectralRationalPhase_circle_error
    (p0 k : ℕ) (num den : ℤ) (m : ℤ)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hRange : 16 * |(m : ℝ)| ≤ 2 ^ (k + 1))
    (hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralRationalPhase p0 k num den m) -
      AddCircle.fourier (-m)
        (((num : ℝ) / (den : ℝ)) : AddCircle highBandEtaPeriod)‖ ≤
      realExpSquareError (p0 + k + 2)
        ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
          2 ^ (p0 + k + 2)) k +
        2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) := by
  rw [highBandEtaSpectralCircleCharacter_eq]
  exact highBandEtaSpectralRationalPhase_error
    p0 k num den m hden hx hRange hAngleSmall hp0

/-! ## Fixed-point integration factors for positive and negative modes -/

/-- The fixed-point scalar -i/(πm), used to integrate a positive Fourier
mode. The exact unit imaginary factor is represented by an integer 2^q. -/
noncomputable def highBandEtaSpectralPositiveModeScalar
    (q m : ℕ) : GFx :=
  GFx.mulR q ⟨0, -((2 : ℤ) ^ q)⟩
    (highBandEtaSpectralInversePiMode q m)

/-- The fixed-point scalar +i/(πm), used to integrate a negative Fourier
mode. -/
noncomputable def highBandEtaSpectralNegativeModeScalar
    (q m : ℕ) : GFx :=
  GFx.mulR q ⟨0, (2 : ℤ) ^ q⟩
    (highBandEtaSpectralInversePiMode q m)

/-- The π-mode denominator with a caller-supplied cached Machin value
at the same precision as the reciprocal. -/
def highBandEtaSpectralPiModeDenominatorWithPi
    (q m : ℕ) (piScaledQ : ℤ) : GFx :=
  ⟨(m : ℤ) * piScaledQ, 0⟩

/-- Reciprocal of the π-mode denominator using the shared precision-q π cache. -/
noncomputable def highBandEtaSpectralInversePiModeWithPi
    (q m : ℕ) (piScaledQ : ℤ) : GFx :=
  GFx.recip q (highBandEtaSpectralPiModeDenominatorWithPi q m piScaledQ)

/-- Positive integrated-mode scalar using the shared precision-q π cache. -/
noncomputable def highBandEtaSpectralPositiveModeScalarWithPi
    (q m : ℕ) (piScaledQ : ℤ) : GFx :=
  GFx.mulR q ⟨0, -((2 : ℤ) ^ q)⟩
    (highBandEtaSpectralInversePiModeWithPi q m piScaledQ)

/-- Negative integrated-mode scalar using the shared precision-q π cache. -/
noncomputable def highBandEtaSpectralNegativeModeScalarWithPi
    (q m : ℕ) (piScaledQ : ℤ) : GFx :=
  GFx.mulR q ⟨0, (2 : ℤ) ^ q⟩
    (highBandEtaSpectralInversePiModeWithPi q m piScaledQ)

/-- The precision-q cached reciprocal and scalar recover the legacy
evaluators when supplied with piFx q. -/
theorem highBandEtaSpectralPositiveModeScalarWithPi_eq
    (q m : ℕ) :
    highBandEtaSpectralPositiveModeScalarWithPi q m (piFx q) =
      highBandEtaSpectralPositiveModeScalar q m := by
  rfl

theorem highBandEtaSpectralNegativeModeScalarWithPi_eq
    (q m : ℕ) :
    highBandEtaSpectralNegativeModeScalarWithPi q m (piFx q) =
      highBandEtaSpectralNegativeModeScalar q m := by
  rfl

/-- The exact fixed-point representation of -i at scale q. -/
theorem val_fixedPoint_negI (q : ℕ) :
    val q ⟨0, -((2 : ℤ) ^ q)⟩ = -Complex.I := by
  apply Complex.ext <;> simp [val]

/-- The exact fixed-point representation of +i at scale q. -/
theorem val_fixedPoint_I (q : ℕ) :
    val q ⟨0, (2 : ℤ) ^ q⟩ = Complex.I := by
  apply Complex.ext <;> simp [val]

/-- The integrated positive-mode scalar has an explicit error bound. -/
theorem highBandEtaSpectralPositiveModeScalar_error
    (q m : ℕ) (hq : 8 ≤ q) (hm : 0 < m) :
    ‖val q (highBandEtaSpectralPositiveModeScalar q m) -
      (-Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖ ≤
      2 / 2 ^ q +
        (m : ℝ) * (20 * ((q : ℝ) + 1) / 2 ^ q) := by
  let inv := highBandEtaSpectralInversePiMode q m
  let unit : GFx := ⟨0, -((2 : ℤ) ^ q)⟩
  have hinv := highBandEtaSpectralInversePiMode_error q m hq hm
  have hround := GFx.mulR_error q unit inv
  have hunit : val q unit = -Complex.I := by
    exact val_fixedPoint_negI q
  have hunitNorm : ‖val q unit‖ = 1 := by
    rw [hunit]
    simp
  calc
    ‖val q (highBandEtaSpectralPositiveModeScalar q m) -
        (-Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖
      ≤ ‖val q (GFx.mulR q unit inv) - val q unit * val q inv‖ +
          ‖val q unit * val q inv -
            (-Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q +
          ‖val q unit‖ *
            ‖val q inv -
              (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)‖ := by
          apply add_le_add hround
          rw [hunit, ← mul_sub, norm_mul]
    _ ≤ 1 / 2 ^ q +
          (1 / 2 ^ q +
            (m : ℝ) * (20 * ((q : ℝ) + 1) / 2 ^ q)) := by
          rw [hunitNorm, one_mul]
          exact add_le_add le_rfl hinv
    _ = 2 / 2 ^ q +
          (m : ℝ) * (20 * ((q : ℝ) + 1) / 2 ^ q) := by ring

/-- The integrated negative-mode scalar has an explicit error bound. -/
theorem highBandEtaSpectralNegativeModeScalar_error
    (q m : ℕ) (hq : 8 ≤ q) (hm : 0 < m) :
    ‖val q (highBandEtaSpectralNegativeModeScalar q m) -
      (Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖ ≤
      2 / 2 ^ q +
        (m : ℝ) * (20 * ((q : ℝ) + 1) / 2 ^ q) := by
  let inv := highBandEtaSpectralInversePiMode q m
  let unit : GFx := ⟨0, (2 : ℤ) ^ q⟩
  have hinv := highBandEtaSpectralInversePiMode_error q m hq hm
  have hround := GFx.mulR_error q unit inv
  have hunit : val q unit = Complex.I := by
    exact val_fixedPoint_I q
  have hunitNorm : ‖val q unit‖ = 1 := by
    rw [hunit]
    simp
  calc
    ‖val q (highBandEtaSpectralNegativeModeScalar q m) -
        (Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖
      ≤ ‖val q (GFx.mulR q unit inv) - val q unit * val q inv‖ +
          ‖val q unit * val q inv -
            (Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ))‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q +
          ‖val q unit‖ *
            ‖val q inv -
              (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)‖ := by
          apply add_le_add hround
          rw [hunit, ← mul_sub, norm_mul]
    _ ≤ 1 / 2 ^ q +
          (1 / 2 ^ q +
            (m : ℝ) * (20 * ((q : ℝ) + 1) / 2 ^ q)) := by
          rw [hunitNorm, one_mul]
          exact add_le_add le_rfl hinv
    _ = 2 / 2 ^ q +
          (m : ℝ) * (20 * ((q : ℝ) + 1) / 2 ^ q) := by ring



namespace GFx

/-- Error ledger for a fixed-point product of three factors, evaluated with
two rounded multiplications. The intermediate coefficient-times-scalar
product is then multiplied by a phase difference. -/
theorem mulR_mulR_error
    (q : ℕ) (a b c : GFx) (A B C : ℂ)
    (εa εb εc Ma Mb Mc : ℝ)
    (hεa : 0 ≤ εa) (hεb : 0 ≤ εb) (hεc : 0 ≤ εc)
    (hMa : 0 ≤ Ma) (hMb : 0 ≤ Mb) (hMc : 0 ≤ Mc)
    (hA : ‖A‖ ≤ Ma) (hB : ‖B‖ ≤ Mb) (hC : ‖C‖ ≤ Mc)
    (ha : ‖val q a - A‖ ≤ εa)
    (hb : ‖val q b - B‖ ≤ εb)
    (hc : ‖val q c - C‖ ≤ εc) :
    ‖val q (mulR q (mulR q a b) c) - A * B * C‖ ≤
      1 / 2 ^ q +
        (1 / 2 ^ q + εa * (Mb + εb) + Ma * εb) *
          (Mc + εc) +
        Ma * Mb * εc := by
  let ab : GFx := mulR q a b
  let εab : ℝ := 1 / 2 ^ q + εa * (Mb + εb) + Ma * εb
  have hvalB : ‖val q b‖ ≤ Mb + εb := by
    calc
      ‖val q b‖ = ‖B + (val q b - B)‖ := by congr 1; ring
      _ ≤ ‖B‖ + ‖val q b - B‖ := norm_add_le _ _
      _ ≤ Mb + εb := add_le_add hB hb
  have hprod :
      ‖val q a * val q b - A * B‖ ≤
        εa * (Mb + εb) + Ma * εb := by
    have hdecomp :
        val q a * val q b - A * B =
          (val q a - A) * val q b + A * (val q b - B) := by ring
    rw [hdecomp]
    calc
      ‖(val q a - A) * val q b + A * (val q b - B)‖
        ≤ ‖(val q a - A) * val q b‖ +
            ‖A * (val q b - B)‖ := norm_add_le _ _
      _ = ‖val q a - A‖ * ‖val q b‖ +
            ‖A‖ * ‖val q b - B‖ := by rw [norm_mul, norm_mul]
      _ ≤ εa * (Mb + εb) + Ma * εb := by
        apply add_le_add
        · exact mul_le_mul ha hvalB (norm_nonneg _) hεa
        · exact mul_le_mul hA hb (norm_nonneg _) hMa
  have hab :
      ‖val q ab - A * B‖ ≤ εab := by
    dsimp [εab, ab]
    calc
      ‖val q (mulR q a b) - A * B‖
        ≤ ‖val q (mulR q a b) - val q a * val q b‖ +
            ‖val q a * val q b - A * B‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ 1 / 2 ^ q +
            (εa * (Mb + εb) + Ma * εb) :=
          add_le_add (mulR_error q a b) hprod
      _ = 1 / 2 ^ q + εa * (Mb + εb) + Ma * εb := by ring
  have hvalC : ‖val q c‖ ≤ Mc + εc := by
    calc
      ‖val q c‖ = ‖C + (val q c - C)‖ := by congr 1; ring
      _ ≤ ‖C‖ + ‖val q c - C‖ := norm_add_le _ _
      _ ≤ Mc + εc := add_le_add hC hc
  have hAB : ‖A * B‖ ≤ Ma * Mb := by
    rw [norm_mul]
    exact mul_le_mul hA hB (norm_nonneg _) hMa
  have hdecomp :
      val q ab * val q c - A * B * C =
        (val q ab - A * B) * val q c +
          (A * B) * (val q c - C) := by ring
  have hlast :
      ‖val q ab * val q c - A * B * C‖ ≤
        εab * (Mc + εc) + Ma * Mb * εc := by
    rw [hdecomp]
    calc
      ‖(val q ab - A * B) * val q c +
          (A * B) * (val q c - C)‖
        ≤ ‖(val q ab - A * B) * val q c‖ +
            ‖(A * B) * (val q c - C)‖ := norm_add_le _ _
      _ = ‖val q ab - A * B‖ * ‖val q c‖ +
            ‖A * B‖ * ‖val q c - C‖ := by rw [norm_mul, norm_mul]
      _ ≤ εab * (Mc + εc) + Ma * Mb * εc := by
        apply add_le_add
        · exact mul_le_mul hab hvalC (norm_nonneg _) (by positivity)
        · exact mul_le_mul hAB hc (norm_nonneg _) (mul_nonneg hMa hMb)
  calc
    ‖val q (mulR q ab c) - A * B * C‖
      ≤ ‖val q (mulR q ab c) - val q ab * val q c‖ +
          ‖val q ab * val q c - A * B * C‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q + (εab * (Mc + εc) + Ma * Mb * εc) :=
      add_le_add (mulR_error q ab c) hlast
    _ = 1 / 2 ^ q +
        (1 / 2 ^ q + εa * (Mb + εb) + Ma * εb) *
          (Mc + εc) +
        Ma * Mb * εc := by
      simp [εab]
      try ring

end GFx



/-! ## Finite fixed-point spectral primitive table -/

/-- Fixed-point representation of x+1 for an exact rational endpoint
x=num/den. -/
def highBandEtaSpectralRationalOffsetFixedPoint
    (q : ℕ) (num den : ℤ) : GFx :=
  ⟨rdivG ((2 : ℤ) ^ q * (num + den)) den, 0⟩

/-- The rational offset table approximates x+1 with half an output ulp. -/
theorem highBandEtaSpectralRationalOffsetFixedPoint_error
    (q : ℕ) (num den : ℤ) (hden : 0 < den) :
    ‖val q (highBandEtaSpectralRationalOffsetFixedPoint q num den) -
      ((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ)‖ ≤
        1 / (2 * 2 ^ q) := by
  let R : ℤ := rdivG ((2 : ℤ) ^ q * (num + den)) den
  have hround :=
    rdivG_error ((2 : ℤ) ^ q * (num + den)) den hden
  have hdenR : 0 < (den : ℝ) := by exact_mod_cast hden
  have hscale :
      |(R : ℝ) / (2 : ℝ) ^ q -
        ((num : ℝ) / (den : ℝ) + 1)| ≤ 1 / (2 * 2 ^ q) := by
    have hsum :
        ((num + den : ℤ) : ℝ) =
          (num : ℝ) + (den : ℝ) := by push_cast; ring
    have hround' :
        |(R : ℝ) -
          (2 : ℝ) ^ q * ((num : ℝ) / (den : ℝ) + 1)| ≤ 1 / 2 := by
      have h1 :
          (2 : ℝ) ^ q * ((num : ℝ) / (den : ℝ) + 1) =
            (((2 : ℤ) ^ q * (num + den) : ℤ) : ℝ) / (den : ℝ) := by
        push_cast
        field_simp
      rw [h1]
      exact hround
    have heq :
        (R : ℝ) / (2 : ℝ) ^ q -
            ((num : ℝ) / (den : ℝ) + 1) =
          ((R : ℝ) -
            (2 : ℝ) ^ q * ((num : ℝ) / (den : ℝ) + 1)) /
            (2 : ℝ) ^ q := by
      field_simp
    rw [heq, abs_div,
      abs_of_pos (by positivity : (0 : ℝ) < 2 ^ q)]
    calc
      |(R : ℝ) -
          (2 : ℝ) ^ q * ((num : ℝ) / (den : ℝ) + 1)| /
          (2 : ℝ) ^ q
        ≤ (1 / 2) / (2 : ℝ) ^ q :=
          div_le_div_of_nonneg_right hround' (by positivity)
      _ = 1 / (2 * 2 ^ q) := by ring
  have hval :
      val q (highBandEtaSpectralRationalOffsetFixedPoint q num den) =
        (((R : ℝ) / (2 : ℝ) ^ q : ℝ) : ℂ) := by
    apply Complex.ext
    · simp only [val, highBandEtaSpectralRationalOffsetFixedPoint, R,
        Complex.ofReal_re]
    · simp only [val, highBandEtaSpectralRationalOffsetFixedPoint, R,
        Complex.ofReal_im, Int.cast_zero, zero_div]
  rw [hval, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
  exact hscale

/-- One positive-frequency primitive mode: coefficient times -i/(πm),
then times the phase difference between x and the anchor -1. -/
noncomputable def highBandEtaSpectralPositiveModeTermFixedPoint
    (r pArg p0 k m : ℕ) (num den : ℤ) : GFx :=
  let q := p0 + k + 2
  let coeff := highBandEtaSpectralFixedPointDFTCoefficient
    r pArg p0 k (m : ℤ)
  let scalar := highBandEtaSpectralPositiveModeScalar q m
  let phaseX :=
    highBandEtaSpectralRationalPhase p0 k num den (-(m : ℤ))
  let phaseStart :=
    highBandEtaSpectralRationalPhase p0 k (-den) den (-(m : ℤ))
  GFx.mulR q (GFx.mulR q coeff scalar)
    (GFx.sub phaseX phaseStart)

/-- One negative-frequency primitive mode: coefficient times +i/(πm),
then times the phase difference between x and the anchor -1. -/
noncomputable def highBandEtaSpectralNegativeModeTermFixedPoint
    (r pArg p0 k m : ℕ) (num den : ℤ) : GFx :=
  let q := p0 + k + 2
  let coeff := highBandEtaSpectralFixedPointDFTCoefficient
    r pArg p0 k (-(m : ℤ))
  let scalar := highBandEtaSpectralNegativeModeScalar q m
  let phaseX :=
    highBandEtaSpectralRationalPhase p0 k num den (m : ℤ)
  let phaseStart :=
    highBandEtaSpectralRationalPhase p0 k (-den) den (m : ℤ)
  GFx.mulR q (GFx.mulR q coeff scalar)
    (GFx.sub phaseX phaseStart)

/-- The zero-frequency primitive mode is coefficient times x+1. -/
noncomputable def highBandEtaSpectralZeroModeTermFixedPoint
    (r pArg p0 k : ℕ) (num den : ℤ) : GFx :=
  let q := p0 + k + 2
  GFx.mulR q
    (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k 0)
    (highBandEtaSpectralRationalOffsetFixedPoint q num den)

/-- Coordinate-wise accumulator for a finite table of fixed-point modes.
Its represented complex value is exactly the sum of the represented terms. -/
def highBandEtaSpectralFixedPointTermSum
    (q L : ℕ) (terms : ℕ → GFx) : GFx :=
  ⟨(Finset.range L).sum fun j => (terms j).re,
   (Finset.range L).sum fun j => (terms j).im⟩

theorem val_highBandEtaSpectralFixedPointTermSum
    (q L : ℕ) (terms : ℕ → GFx) :
    val q (highBandEtaSpectralFixedPointTermSum q L terms) =
      ∑ j ∈ Finset.range L, val q (terms j) := by
  apply Complex.ext
  · simp [highBandEtaSpectralFixedPointTermSum, val, Finset.sum_div]
  · simp [highBandEtaSpectralFixedPointTermSum, val, Finset.sum_div]

/-- Finite symmetric spectral primitive, evaluated at the rational
endpoint num/den. Its nonzero modes use the generated DFT coefficients,
fixed-point reciprocal factors, and rational-node phases. -/
noncomputable def highBandEtaSpectralPrimitiveFiniteSumFixedPoint
    (r pArg p0 k L : ℕ) (num den : ℤ) : GFx :=
  let q := p0 + k + 2
  let zeroTerm :=
    highBandEtaSpectralZeroModeTermFixedPoint r pArg p0 k num den
  let positiveTerms :=
    highBandEtaSpectralFixedPointTermSum q L
      (fun j =>
        highBandEtaSpectralPositiveModeTermFixedPoint
          r pArg p0 k (j + 1) num den)
  let negativeTerms :=
    highBandEtaSpectralFixedPointTermSum q L
      (fun j =>
        highBandEtaSpectralNegativeModeTermFixedPoint
          r pArg p0 k (j + 1) num den)
  GFx.add zeroTerm (GFx.add positiveTerms negativeTerms)

/-- Positive-frequency mode using a caller-supplied cached Machin
approximation to π. This is evaluator-identical to the legacy mode when
piScaled = piFx p0, but allows a setup to share the π construction. -/
noncomputable def highBandEtaSpectralPositiveModeTermFixedPointWithPi
    (r pArg p0 k m : ℕ) (piScaled num den : ℤ) : GFx :=
  let q := p0 + k + 2
  let coeff := highBandEtaSpectralFixedPointDFTCoefficient
    r pArg p0 k (m : ℤ)
  let scalar := highBandEtaSpectralPositiveModeScalar q m
  let phaseX :=
    highBandEtaSpectralRationalPhaseWithPi p0 k piScaled num den (-(m : ℤ))
  let phaseStart :=
    highBandEtaSpectralRationalPhaseWithPi p0 k piScaled (-den) den (-(m : ℤ))
  GFx.mulR q (GFx.mulR q coeff scalar)
    (GFx.sub phaseX phaseStart)

/-- Negative-frequency mode using the setup's cached scaled π. -/
noncomputable def highBandEtaSpectralNegativeModeTermFixedPointWithPi
    (r pArg p0 k m : ℕ) (piScaled num den : ℤ) : GFx :=
  let q := p0 + k + 2
  let coeff := highBandEtaSpectralFixedPointDFTCoefficient
    r pArg p0 k (-(m : ℤ))
  let scalar := highBandEtaSpectralNegativeModeScalar q m
  let phaseX :=
    highBandEtaSpectralRationalPhaseWithPi p0 k piScaled num den (m : ℤ)
  let phaseStart :=
    highBandEtaSpectralRationalPhaseWithPi p0 k piScaled (-den) den (m : ℤ)
  GFx.mulR q (GFx.mulR q coeff scalar)
    (GFx.sub phaseX phaseStart)

/-- Positive-frequency primitive mode with separate shared π caches:
the phase cache is at precision p0, while the reciprocal-mode cache is at
precision q = p0 + k + 2. -/
noncomputable def highBandEtaSpectralPositiveModeTermFixedPointWithPis
    (r pArg p0 k m : ℕ) (piScaled piScaledQ num den : ℤ) : GFx :=
  let q := p0 + k + 2
  let coeff := highBandEtaSpectralFixedPointDFTCoefficient
    r pArg p0 k (m : ℤ)
  let scalar := highBandEtaSpectralPositiveModeScalarWithPi q m piScaledQ
  let phaseX :=
    highBandEtaSpectralRationalPhaseWithPi p0 k piScaled num den (-(m : ℤ))
  let phaseStart :=
    highBandEtaSpectralRationalPhaseWithPi p0 k piScaled (-den) den (-(m : ℤ))
  GFx.mulR q (GFx.mulR q coeff scalar)
    (GFx.sub phaseX phaseStart)

/-- Negative-frequency primitive mode with separate shared π caches. -/
noncomputable def highBandEtaSpectralNegativeModeTermFixedPointWithPis
    (r pArg p0 k m : ℕ) (piScaled piScaledQ num den : ℤ) : GFx :=
  let q := p0 + k + 2
  let coeff := highBandEtaSpectralFixedPointDFTCoefficient
    r pArg p0 k (-(m : ℤ))
  let scalar := highBandEtaSpectralNegativeModeScalarWithPi q m piScaledQ
  let phaseX :=
    highBandEtaSpectralRationalPhaseWithPi p0 k piScaled num den (m : ℤ)
  let phaseStart :=
    highBandEtaSpectralRationalPhaseWithPi p0 k piScaled (-den) den (m : ℤ)
  GFx.mulR q (GFx.mulR q coeff scalar)
    (GFx.sub phaseX phaseStart)

/-- Finite symmetric primitive with both precision-specific π caches shared
by every nonzero mode. -/
noncomputable def highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPis
    (r pArg p0 k L : ℕ) (piScaled piScaledQ num den : ℤ) : GFx :=
  let q := p0 + k + 2
  let zeroTerm :=
    highBandEtaSpectralZeroModeTermFixedPoint r pArg p0 k num den
  let positiveTerms :=
    highBandEtaSpectralFixedPointTermSum q L
      (fun j =>
        highBandEtaSpectralPositiveModeTermFixedPointWithPis
          r pArg p0 k (j + 1) piScaled piScaledQ num den)
  let negativeTerms :=
    highBandEtaSpectralFixedPointTermSum q L
      (fun j =>
        highBandEtaSpectralNegativeModeTermFixedPointWithPis
          r pArg p0 k (j + 1) piScaled piScaledQ num den)
  GFx.add zeroTerm (GFx.add positiveTerms negativeTerms)

/-- Support-clamped finite primitive with both shared π caches. -/
noncomputable def highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPis
    (r pArg p0 k L : ℕ) (piScaled piScaledQ num den : ℤ) : GFx :=
  if num ≤ -den then GFx.gzero
  else if den ≤ num then
    highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPis
      r pArg p0 k L piScaled piScaledQ den den
  else
    highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPis
      r pArg p0 k L piScaled piScaledQ num den

/-- Both-cache positive mode recovers the legacy evaluator for the canonical
precision-p0 and precision-q Machin values. -/
theorem highBandEtaSpectralPositiveModeTermFixedPointWithPis_eq
    (r pArg p0 k m : ℕ) (num den : ℤ) :
    highBandEtaSpectralPositiveModeTermFixedPointWithPis
      r pArg p0 k m (piFx p0) (piFx (p0 + k + 2)) num den =
    highBandEtaSpectralPositiveModeTermFixedPoint
      r pArg p0 k m num den := by
  simp [highBandEtaSpectralPositiveModeTermFixedPointWithPis,
    highBandEtaSpectralPositiveModeTermFixedPoint,
    highBandEtaSpectralPositiveModeScalar,
    highBandEtaSpectralPositiveModeScalarWithPi,
    highBandEtaSpectralInversePiModeWithPi,
    highBandEtaSpectralPiModeDenominatorWithPi,
    highBandEtaSpectralInversePiMode,
    highBandEtaSpectralPiModeDenominator,
    highBandEtaSpectralRationalPhaseWithPi_eq]

/-- Both-cache negative mode recovers the legacy evaluator. -/
theorem highBandEtaSpectralNegativeModeTermFixedPointWithPis_eq
    (r pArg p0 k m : ℕ) (num den : ℤ) :
    highBandEtaSpectralNegativeModeTermFixedPointWithPis
      r pArg p0 k m (piFx p0) (piFx (p0 + k + 2)) num den =
    highBandEtaSpectralNegativeModeTermFixedPoint
      r pArg p0 k m num den := by
  simp [highBandEtaSpectralNegativeModeTermFixedPointWithPis,
    highBandEtaSpectralNegativeModeTermFixedPoint,
    highBandEtaSpectralNegativeModeScalar,
    highBandEtaSpectralNegativeModeScalarWithPi,
    highBandEtaSpectralInversePiModeWithPi,
    highBandEtaSpectralPiModeDenominatorWithPi,
    highBandEtaSpectralInversePiMode,
    highBandEtaSpectralPiModeDenominator,
    highBandEtaSpectralRationalPhaseWithPi_eq]

/-- Both-cache finite primitive recovers the legacy finite primitive. -/
theorem highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPis_eq
    (r pArg p0 k L : ℕ) (num den : ℤ) :
    highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPis
      r pArg p0 k L (piFx p0) (piFx (p0 + k + 2)) num den =
    highBandEtaSpectralPrimitiveFiniteSumFixedPoint
      r pArg p0 k L num den := by
  simp [highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPis,
    highBandEtaSpectralPrimitiveFiniteSumFixedPoint,
    highBandEtaSpectralPositiveModeTermFixedPointWithPis_eq,
    highBandEtaSpectralNegativeModeTermFixedPointWithPis_eq]

/-- Finite symmetric primitive with the cached π shared by every
positive- and negative-frequency phase call. -/
noncomputable def highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPi
    (r pArg p0 k L : ℕ) (piScaled num den : ℤ) : GFx :=
  let q := p0 + k + 2
  let zeroTerm :=
    highBandEtaSpectralZeroModeTermFixedPoint r pArg p0 k num den
  let positiveTerms :=
    highBandEtaSpectralFixedPointTermSum q L
      (fun j =>
        highBandEtaSpectralPositiveModeTermFixedPointWithPi
          r pArg p0 k (j + 1) piScaled num den)
  let negativeTerms :=
    highBandEtaSpectralFixedPointTermSum q L
      (fun j =>
        highBandEtaSpectralNegativeModeTermFixedPointWithPi
          r pArg p0 k (j + 1) piScaled num den)
  GFx.add zeroTerm (GFx.add positiveTerms negativeTerms)

/-- Support-clamped finite primitive with one shared cached π value. -/
noncomputable def highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPi
    (r pArg p0 k L : ℕ) (piScaled num den : ℤ) : GFx :=
  if num ≤ -den then GFx.gzero
  else if den ≤ num then
    highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPi
      r pArg p0 k L piScaled den den
  else
    highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPi
      r pArg p0 k L piScaled num den

/-- The cached positive mode agrees with the legacy mode for Machin π. -/
theorem highBandEtaSpectralPositiveModeTermFixedPointWithPi_eq
    (r pArg p0 k m : ℕ) (num den : ℤ) :
    highBandEtaSpectralPositiveModeTermFixedPointWithPi
      r pArg p0 k m (piFx p0) num den =
    highBandEtaSpectralPositiveModeTermFixedPoint
      r pArg p0 k m num den := by
  simp [highBandEtaSpectralPositiveModeTermFixedPointWithPi,
    highBandEtaSpectralPositiveModeTermFixedPoint,
    highBandEtaSpectralRationalPhaseWithPi_eq]

/-- The cached negative mode agrees with the legacy mode for Machin π. -/
theorem highBandEtaSpectralNegativeModeTermFixedPointWithPi_eq
    (r pArg p0 k m : ℕ) (num den : ℤ) :
    highBandEtaSpectralNegativeModeTermFixedPointWithPi
      r pArg p0 k m (piFx p0) num den =
    highBandEtaSpectralNegativeModeTermFixedPoint
      r pArg p0 k m num den := by
  simp [highBandEtaSpectralNegativeModeTermFixedPointWithPi,
    highBandEtaSpectralNegativeModeTermFixedPoint,
    highBandEtaSpectralRationalPhaseWithPi_eq]

/-- The cached finite primitive agrees with the legacy evaluator when
supplied the canonical Machin approximation. -/
theorem highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPi_eq
    (r pArg p0 k L : ℕ) (num den : ℤ) :
    highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPi
      r pArg p0 k L (piFx p0) num den =
    highBandEtaSpectralPrimitiveFiniteSumFixedPoint
      r pArg p0 k L num den := by
  simp [highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPi,
    highBandEtaSpectralPrimitiveFiniteSumFixedPoint,
    highBandEtaSpectralPositiveModeTermFixedPointWithPi_eq,
    highBandEtaSpectralNegativeModeTermFixedPointWithPi_eq]

/-- The spectral primitive evaluator with exact support saturation:
outside [-1,1] it uses the saturated primitive value, and inside it uses
the rational-node finite Fourier table. -/
noncomputable def highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
    (r pArg p0 k L : ℕ) (num den : ℤ) : GFx :=
  if num ≤ -den then GFx.gzero
  else if den ≤ num then
    highBandEtaSpectralPrimitiveFiniteSumFixedPoint
      r pArg p0 k L den den
  else
    highBandEtaSpectralPrimitiveFiniteSumFixedPoint
      r pArg p0 k L num den

/-- For a positive denominator, the interior branch of the clamped
evaluator is exactly the branch where num/den lies in [-1,1]. -/
theorem highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped_interior
    (r pArg p0 k L : ℕ) (num den : ℤ) (hden : 0 < den)
    (hlo : -den < num) (hhi : num < den) :
    highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
      r pArg p0 k L num den =
      highBandEtaSpectralPrimitiveFiniteSumFixedPoint
        r pArg p0 k L num den := by
  simp [highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped,
    not_le_of_gt hlo, not_le_of_gt hhi]

/-- Both-cache clamped primitive recovers the legacy clamped primitive. -/
theorem highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPis_eq
    (r pArg p0 k L : ℕ) (num den : ℤ) :
    highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPis
      r pArg p0 k L (piFx p0) (piFx (p0 + k + 2)) num den =
    highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
      r pArg p0 k L num den := by
  simp [highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPis,
    highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped,
    highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPis_eq]

/-- The support-clamped cached primitive agrees with the legacy
support-clamped evaluator for canonical Machin π. -/
theorem highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPi_eq
    (r pArg p0 k L : ℕ) (num den : ℤ) :
    highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPi
      r pArg p0 k L (piFx p0) num den =
    highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
      r pArg p0 k L num den := by
  simp [highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPi,
    highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped,
    highBandEtaSpectralPrimitiveFiniteSumFixedPointWithPi_eq]



/-- The scalar integration-factor error at output precision q. -/
noncomputable def highBandEtaSpectralModeScalarError (q m : ℕ) : ℝ :=
  2 / 2 ^ q + (m : ℝ) * (20 * ((q : ℝ) + 1) / 2 ^ q)

/-- The positive-frequency mode's rounded coefficient/scalar/phase
product is certified against the exact continuous Fourier-mode product. -/
theorem highBandEtaSpectralPositiveModeTermFixedPoint_product_error
    (r pArg p0 k m : ℕ) (num den : ℤ)
    (hm : 0 < m) (hq : 8 ≤ p0 + k + 2)
    (εcoeff εphase : ℝ)
    (hεcoeff : 0 ≤ εcoeff) (hεphase : 0 ≤ εphase)
    (hcoeff :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralFixedPointDFTCoefficient
            r pArg p0 k (m : ℤ)) -
        highBandEtaPeriodicFourierCoeff (m : ℤ)‖ ≤ εcoeff)
    (hphaseX :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralRationalPhase
            p0 k num den (-(m : ℤ))) -
        AddCircle.fourier (m : ℤ)
          (((num : ℝ) / (den : ℝ)) :
            AddCircle highBandEtaPeriod)‖ ≤ εphase)
    (hphaseStart :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralRationalPhase
            p0 k (-den) den (-(m : ℤ))) -
        AddCircle.fourier (m : ℤ)
          ((-1 : ℝ) : AddCircle highBandEtaPeriod)‖ ≤ εphase) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralPositiveModeTermFixedPoint
          r pArg p0 k m num den) -
      highBandEtaPeriodicFourierCoeff (m : ℤ) *
        (-Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)) *
        (AddCircle.fourier (m : ℤ)
            (((num : ℝ) / (den : ℝ)) :
              AddCircle highBandEtaPeriod) -
          AddCircle.fourier (m : ℤ)
            ((-1 : ℝ) : AddCircle highBandEtaPeriod))‖ ≤
      1 / 2 ^ (p0 + k + 2) +
        (1 / 2 ^ (p0 + k + 2) +
          εcoeff *
            (1 + highBandEtaSpectralModeScalarError
              (p0 + k + 2) m) +
          (2 ^ 15 : ℝ) *
            highBandEtaSpectralModeScalarError (p0 + k + 2) m) *
          (2 + 2 * εphase) +
        (2 ^ 15 : ℝ) *
          (1 + highBandEtaSpectralModeScalarError
            (p0 + k + 2) m) * (2 * εphase) := by
  let q : ℕ := p0 + k + 2
  let a : GFx :=
    highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k (m : ℤ)
  let b : GFx := highBandEtaSpectralPositiveModeScalar q m
  let phaseX : GFx :=
    highBandEtaSpectralRationalPhase p0 k num den (-(m : ℤ))
  let phaseStart : GFx :=
    highBandEtaSpectralRationalPhase p0 k (-den) den (-(m : ℤ))
  let c : GFx := GFx.sub phaseX phaseStart
  let A : ℂ := highBandEtaPeriodicFourierCoeff (m : ℤ)
  let B : ℂ :=
    -Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)
  let χX : ℂ :=
    AddCircle.fourier (m : ℤ)
      (((num : ℝ) / (den : ℝ)) : AddCircle highBandEtaPeriod)
  let χStart : ℂ :=
    AddCircle.fourier (m : ℤ)
      ((-1 : ℝ) : AddCircle highBandEtaPeriod)
  let C : ℂ := χX - χStart
  let εs : ℝ := highBandEtaSpectralModeScalarError q m
  let εc : ℝ := 2 * εphase
  have hεs : 0 ≤ εs := by
    dsimp [εs, highBandEtaSpectralModeScalarError]
    positivity
  have hεc : 0 ≤ εc := by positivity
  have hA : ‖A‖ ≤ (2 ^ 15 : ℝ) := by
    dsimp [A]
    have h := highBandEtaPeriodicFourierCoeff_norm_le (m : ℤ)
    have hexp :
        Real.exp (-Real.sqrt (2 * |(m : ℝ)|)) ≤ 1 := by
      apply Real.exp_le_one_iff.mpr
      nlinarith [Real.sqrt_nonneg (2 * |(m : ℝ)|)]
    calc
      ‖highBandEtaPeriodicFourierCoeff (m : ℤ)‖
          ≤ 2 ^ 15 * Real.exp (-Real.sqrt (2 * |(m : ℝ)|)) := by
        simpa using h
      _ ≤ 2 ^ 15 := by nlinarith
  have hB : ‖B‖ ≤ 1 := by
    dsimp [B]
    rw [norm_mul, norm_neg, Complex.norm_I, one_mul,
      Complex.norm_real, Real.norm_eq_abs]
    have hmR : 0 < (m : ℝ) := by exact_mod_cast hm
    have hden : 1 ≤ Real.pi * (m : ℝ) := by
      have hm1 : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
      have hmul := mul_le_mul_of_nonneg_left hm1 Real.pi_pos.le
      nlinarith [Real.pi_gt_three]
    rw [abs_of_pos (inv_pos.mpr (mul_pos Real.pi_pos hmR))]
    rw [inv_eq_one_div, div_le_one (mul_pos Real.pi_pos hmR)]
    exact hden
  have hC : ‖C‖ ≤ 2 := by
    dsimp [C, χX, χStart]
    calc
      ‖AddCircle.fourier (m : ℤ)
            (((num : ℝ) / (den : ℝ)) :
              AddCircle highBandEtaPeriod) -
          AddCircle.fourier (m : ℤ)
            ((-1 : ℝ) : AddCircle highBandEtaPeriod)‖
        ≤ ‖AddCircle.fourier (m : ℤ)
              (((num : ℝ) / (den : ℝ)) :
                AddCircle highBandEtaPeriod)‖ +
            ‖AddCircle.fourier (m : ℤ)
              ((-1 : ℝ) : AddCircle highBandEtaPeriod)‖ :=
          norm_sub_le _ _
      _ = 2 := by
        rw [highBandEtaFourierCharacter_norm,
          highBandEtaFourierCharacter_norm]
        norm_num
  have hscalar :
      ‖val q b - B‖ ≤ εs := by
    dsimp [b, B, εs, highBandEtaSpectralModeScalarError, q]
    exact highBandEtaSpectralPositiveModeScalar_error
      (p0 + k + 2) m hq hm
  have hphase :
      ‖val q c - C‖ ≤ εc := by
    dsimp only [c, C, χX, χStart]
    rw [val_sub]
    have heq :
        (val q phaseX - val q phaseStart) -
            (AddCircle.fourier (m : ℤ)
                (((num : ℝ) / (den : ℝ)) :
                  AddCircle highBandEtaPeriod) -
              AddCircle.fourier (m : ℤ)
                ((-1 : ℝ) : AddCircle highBandEtaPeriod)) =
          (val q phaseX -
              AddCircle.fourier (m : ℤ)
                (((num : ℝ) / (den : ℝ)) :
                  AddCircle highBandEtaPeriod)) -
            (val q phaseStart -
              AddCircle.fourier (m : ℤ)
                ((-1 : ℝ) : AddCircle highBandEtaPeriod)) := by ring
    rw [heq]
    calc
      ‖(val q phaseX -
            AddCircle.fourier (m : ℤ)
              (((num : ℝ) / (den : ℝ)) :
                AddCircle highBandEtaPeriod)) -
          (val q phaseStart -
            AddCircle.fourier (m : ℤ)
              ((-1 : ℝ) : AddCircle highBandEtaPeriod))‖
        ≤ ‖val q phaseX -
              AddCircle.fourier (m : ℤ)
                (((num : ℝ) / (den : ℝ)) :
                  AddCircle highBandEtaPeriod)‖ +
            ‖val q phaseStart -
              AddCircle.fourier (m : ℤ)
                ((-1 : ℝ) : AddCircle highBandEtaPeriod)‖ :=
          norm_sub_le _ _
      _ ≤ εphase + εphase := add_le_add hphaseX hphaseStart
      _ = εc := by ring
  have hgeneric :=
    GFx.mulR_mulR_error q a b c A B C
      εcoeff εs εc (2 ^ 15 : ℝ) 1 2
      hεcoeff hεs hεc (by positivity) (by norm_num) (by norm_num)
      hA hB hC
      (by simpa [a, q] using hcoeff)
      (by simpa [b, B, εs, q, highBandEtaSpectralModeScalarError]
        using hscalar)
      (by simpa [c, C, q] using hphase)
  have hdef :
      highBandEtaSpectralPositiveModeTermFixedPoint
          r pArg p0 k m num den =
        GFx.mulR q (GFx.mulR q a b) c := by
    simp [highBandEtaSpectralPositiveModeTermFixedPoint,
      a, b, c, phaseX, phaseStart, q]
  change ‖val q
      (highBandEtaSpectralPositiveModeTermFixedPoint
        r pArg p0 k m num den) - A * B * C‖ ≤ _
  rw [hdef]
  have hx : 0 ≤ 2 ^ 15 * highBandEtaSpectralModeScalarError (p0 + k + 2) m *
      (2 * εphase) :=
    mul_nonneg (mul_nonneg (by norm_num) hεs) (by linarith)
  refine le_trans hgeneric ?_
  dsimp only [εs, εc, q]
  nlinarith [hx]

/-- The rounded negative-frequency mode obeys the same product error
ledger, with the conjugate sign in the integration factor and phase. -/
theorem highBandEtaSpectralNegativeModeTermFixedPoint_product_error
    (r pArg p0 k m : ℕ) (num den : ℤ)
    (hm : 0 < m) (hq : 8 ≤ p0 + k + 2)
    (εcoeff εphase : ℝ)
    (hεcoeff : 0 ≤ εcoeff) (hεphase : 0 ≤ εphase)
    (hcoeff :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralFixedPointDFTCoefficient
            r pArg p0 k (-(m : ℤ))) -
        highBandEtaPeriodicFourierCoeff (-(m : ℤ))‖ ≤ εcoeff)
    (hphaseX :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralRationalPhase
            p0 k num den (m : ℤ)) -
        AddCircle.fourier (-(m : ℤ))
          (((num : ℝ) / (den : ℝ)) :
            AddCircle highBandEtaPeriod)‖ ≤ εphase)
    (hphaseStart :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralRationalPhase
            p0 k (-den) den (m : ℤ)) -
        AddCircle.fourier (-(m : ℤ))
          ((-1 : ℝ) : AddCircle highBandEtaPeriod)‖ ≤ εphase) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralNegativeModeTermFixedPoint
          r pArg p0 k m num den) -
      highBandEtaPeriodicFourierCoeff (-(m : ℤ)) *
        (Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)) *
        (AddCircle.fourier (-(m : ℤ))
            (((num : ℝ) / (den : ℝ)) :
              AddCircle highBandEtaPeriod) -
          AddCircle.fourier (-(m : ℤ))
            ((-1 : ℝ) : AddCircle highBandEtaPeriod))‖ ≤
      1 / 2 ^ (p0 + k + 2) +
        (1 / 2 ^ (p0 + k + 2) +
          εcoeff *
            (1 + highBandEtaSpectralModeScalarError
              (p0 + k + 2) m) +
          (2 ^ 15 : ℝ) *
            highBandEtaSpectralModeScalarError (p0 + k + 2) m) *
          (2 + 2 * εphase) +
        (2 ^ 15 : ℝ) *
          (1 + highBandEtaSpectralModeScalarError
            (p0 + k + 2) m) * (2 * εphase) := by
  let q : ℕ := p0 + k + 2
  let a : GFx :=
    highBandEtaSpectralFixedPointDFTCoefficient
      r pArg p0 k (-(m : ℤ))
  let b : GFx := highBandEtaSpectralNegativeModeScalar q m
  let phaseX : GFx :=
    highBandEtaSpectralRationalPhase p0 k num den (m : ℤ)
  let phaseStart : GFx :=
    highBandEtaSpectralRationalPhase p0 k (-den) den (m : ℤ)
  let c : GFx := GFx.sub phaseX phaseStart
  let A : ℂ := highBandEtaPeriodicFourierCoeff (-(m : ℤ))
  let B : ℂ :=
    Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)
  let χX : ℂ :=
    AddCircle.fourier (-(m : ℤ))
      (((num : ℝ) / (den : ℝ)) : AddCircle highBandEtaPeriod)
  let χStart : ℂ :=
    AddCircle.fourier (-(m : ℤ))
      ((-1 : ℝ) : AddCircle highBandEtaPeriod)
  let C : ℂ := χX - χStart
  let εs : ℝ := highBandEtaSpectralModeScalarError q m
  let εc : ℝ := 2 * εphase
  have hεs : 0 ≤ εs := by
    dsimp [εs, highBandEtaSpectralModeScalarError]
    positivity
  have hεc : 0 ≤ εc := by positivity
  have hA : ‖A‖ ≤ (2 ^ 15 : ℝ) := by
    dsimp [A]
    have h := highBandEtaPeriodicFourierCoeff_norm_le (-(m : ℤ))
    have hexp :
        Real.exp (-Real.sqrt (2 * |(-(m : ℤ) : ℝ)|)) ≤ 1 := by
      apply Real.exp_le_one_iff.mpr
      nlinarith [Real.sqrt_nonneg (2 * |(-(m : ℤ) : ℝ)|)]
    calc
      ‖highBandEtaPeriodicFourierCoeff (-(m : ℤ))‖
          ≤ 2 ^ 15 * Real.exp (-Real.sqrt (2 * |(-(m : ℤ) : ℝ)|)) := by
        simpa using h
      _ ≤ 2 ^ 15 := by nlinarith
  have hB : ‖B‖ ≤ 1 := by
    dsimp [B]
    rw [norm_mul, Complex.norm_I, one_mul,
      Complex.norm_real, Real.norm_eq_abs]
    have hmR : 0 < (m : ℝ) := by exact_mod_cast hm
    have hden : 1 ≤ Real.pi * (m : ℝ) := by
      have hm1 : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
      have hmul := mul_le_mul_of_nonneg_left hm1 Real.pi_pos.le
      nlinarith [Real.pi_gt_three]
    rw [abs_of_pos (inv_pos.mpr (mul_pos Real.pi_pos hmR))]
    rw [inv_eq_one_div, div_le_one (mul_pos Real.pi_pos hmR)]
    exact hden
  have hC : ‖C‖ ≤ 2 := by
    dsimp [C, χX, χStart]
    calc
      ‖AddCircle.fourier (-(m : ℤ))
            (((num : ℝ) / (den : ℝ)) :
              AddCircle highBandEtaPeriod) -
          AddCircle.fourier (-(m : ℤ))
            ((-1 : ℝ) : AddCircle highBandEtaPeriod)‖
        ≤ ‖AddCircle.fourier (-(m : ℤ))
              (((num : ℝ) / (den : ℝ)) :
                AddCircle highBandEtaPeriod)‖ +
            ‖AddCircle.fourier (-(m : ℤ))
              ((-1 : ℝ) : AddCircle highBandEtaPeriod)‖ :=
          norm_sub_le _ _
      _ = 2 := by
        rw [highBandEtaFourierCharacter_norm,
          highBandEtaFourierCharacter_norm]
        norm_num
  have hscalar :
      ‖val q b - B‖ ≤ εs := by
    dsimp [b, B, εs, highBandEtaSpectralModeScalarError, q]
    exact highBandEtaSpectralNegativeModeScalar_error
      (p0 + k + 2) m hq hm
  have hphase :
      ‖val q c - C‖ ≤ εc := by
    dsimp only [c, C, χX, χStart]
    rw [val_sub]
    have heq :
        (val q phaseX - val q phaseStart) -
            (AddCircle.fourier (-(m : ℤ))
                (((num : ℝ) / (den : ℝ)) :
                  AddCircle highBandEtaPeriod) -
              AddCircle.fourier (-(m : ℤ))
                ((-1 : ℝ) : AddCircle highBandEtaPeriod)) =
          (val q phaseX -
              AddCircle.fourier (-(m : ℤ))
                (((num : ℝ) / (den : ℝ)) :
                  AddCircle highBandEtaPeriod)) -
            (val q phaseStart -
              AddCircle.fourier (-(m : ℤ))
                ((-1 : ℝ) : AddCircle highBandEtaPeriod)) := by ring
    rw [heq]
    calc
      ‖(val q phaseX -
            AddCircle.fourier (-(m : ℤ))
              (((num : ℝ) / (den : ℝ)) :
                AddCircle highBandEtaPeriod)) -
          (val q phaseStart -
            AddCircle.fourier (-(m : ℤ))
              ((-1 : ℝ) : AddCircle highBandEtaPeriod))‖
        ≤ ‖val q phaseX -
              AddCircle.fourier (-(m : ℤ))
                (((num : ℝ) / (den : ℝ)) :
                  AddCircle highBandEtaPeriod)‖ +
            ‖val q phaseStart -
              AddCircle.fourier (-(m : ℤ))
                ((-1 : ℝ) : AddCircle highBandEtaPeriod)‖ :=
          norm_sub_le _ _
      _ ≤ εphase + εphase := add_le_add hphaseX hphaseStart
      _ = εc := by ring
  have hgeneric :=
    GFx.mulR_mulR_error q a b c A B C
      εcoeff εs εc (2 ^ 15 : ℝ) 1 2
      hεcoeff hεs hεc (by positivity) (by norm_num) (by norm_num)
      hA hB hC
      (by simpa [a, q] using hcoeff)
      (by simpa [b, B, εs, q, highBandEtaSpectralModeScalarError]
        using hscalar)
      (by simpa [c, C, q] using hphase)
  have hdef :
      highBandEtaSpectralNegativeModeTermFixedPoint
          r pArg p0 k m num den =
        GFx.mulR q (GFx.mulR q a b) c := by
    simp [highBandEtaSpectralNegativeModeTermFixedPoint,
      a, b, c, phaseX, phaseStart, q]
  change ‖val q
      (highBandEtaSpectralNegativeModeTermFixedPoint
        r pArg p0 k m num den) - A * B * C‖ ≤ _
  rw [hdef]
  have hx : 0 ≤ 2 ^ 15 * highBandEtaSpectralModeScalarError (p0 + k + 2) m *
      (2 * εphase) :=
    mul_nonneg (mul_nonneg (by norm_num) hεs) (by linarith)
  refine le_trans hgeneric ?_
  dsimp only [εs, εc, q]
  nlinarith [hx]



/-! ## Exact identification with the analytic Fourier antiderivative -/

/-- For a positive frequency m, the Fourier antiderivative factor from
the period-two circle is exactly -i/(πm). -/
theorem highBandEtaSpectralPrimitiveMode_pos_factor
    (m : ℕ) (hm : 0 < m) :
    (highBandEtaPeriod : ℂ) /
        (-2 * Real.pi * Complex.I * (-(m : ℤ) : ℂ)) =
      -Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ) := by
  have hmC : (m : ℂ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hm)
  have hpiC : (Real.pi : ℂ) ≠ 0 := by
    exact_mod_cast Real.pi_ne_zero
  simp only [highBandEtaPeriod]
  push_cast
  field_simp [hmC, hpiC, Complex.I_ne_zero]
  ring_nf <;> simp [Complex.I_sq]

/-- For a negative frequency -m, the Fourier antiderivative factor is
exactly +i/(πm). -/
theorem highBandEtaSpectralPrimitiveMode_neg_factor
    (m : ℕ) (hm : 0 < m) :
    (highBandEtaPeriod : ℂ) /
        (-2 * Real.pi * Complex.I * (-( -(m : ℤ)) : ℂ)) =
      Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ) := by
  have hmC : (m : ℂ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hm)
  have hpiC : (Real.pi : ℂ) ≠ 0 := by
    exact_mod_cast Real.pi_ne_zero
  simp only [highBandEtaPeriod]
  push_cast
  field_simp [hmC, hpiC, Complex.I_ne_zero]
  ring_nf <;> simp [Complex.I_sq]

/-- The exact analytic positive-mode primitive agrees with the continuous
product targeted by the generated fixed-point term. -/
theorem highBandEtaSpectralPrimitiveMode_pos_eq
    (m : ℕ) (hm : 0 < m) (x : ℝ) :
    highBandEtaSpectralPrimitiveMode (m : ℤ) x =
      highBandEtaPeriodicFourierCoeff (m : ℤ) *
        (-Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)) *
        (AddCircle.fourier (m : ℤ)
            (x : AddCircle highBandEtaPeriod) -
          AddCircle.fourier (m : ℤ)
            ((-1 : ℝ) : AddCircle highBandEtaPeriod)) := by
  have hmne : (m : ℤ) ≠ 0 := by omega
  unfold highBandEtaSpectralPrimitiveMode
  rw [if_neg hmne, highBandEtaSpectralPrimitiveMode_pos_factor m hm]
  simp only [smul_eq_mul]
  ring

/-- The exact analytic negative-mode primitive agrees with the continuous
product targeted by the generated fixed-point term. -/
theorem highBandEtaSpectralPrimitiveMode_neg_eq
    (m : ℕ) (hm : 0 < m) (x : ℝ) :
    highBandEtaSpectralPrimitiveMode (-(m : ℤ)) x =
      highBandEtaPeriodicFourierCoeff (-(m : ℤ)) *
        (Complex.I * (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)) *
        (AddCircle.fourier (-(m : ℤ))
            (x : AddCircle highBandEtaPeriod) -
          AddCircle.fourier (-(m : ℤ))
            ((-1 : ℝ) : AddCircle highBandEtaPeriod)) := by
  have hmne : (-(m : ℤ)) ≠ 0 := by omega
  unfold highBandEtaSpectralPrimitiveMode
  rw [if_neg hmne]
  simp only [Int.cast_neg]
  rw [highBandEtaSpectralPrimitiveMode_neg_factor m hm]
  simp only [smul_eq_mul]
  ring



/-- Direct positive-mode correctness theorem: the generated fixed-point
term approximates the analytic integrated Fourier mode. -/
theorem highBandEtaSpectralPositiveModeTermFixedPoint_analytic_error
    (r pArg p0 k m : ℕ) (num den : ℤ)
    (hm : 0 < m) (hq : 8 ≤ p0 + k + 2)
    (εcoeff εphase : ℝ)
    (hεcoeff : 0 ≤ εcoeff) (hεphase : 0 ≤ εphase)
    (hcoeff :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralFixedPointDFTCoefficient
            r pArg p0 k (m : ℤ)) -
        highBandEtaPeriodicFourierCoeff (m : ℤ)‖ ≤ εcoeff)
    (hphaseX :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralRationalPhase
            p0 k num den (-(m : ℤ))) -
        AddCircle.fourier (m : ℤ)
          (((num : ℝ) / (den : ℝ)) :
            AddCircle highBandEtaPeriod)‖ ≤ εphase)
    (hphaseStart :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralRationalPhase
            p0 k (-den) den (-(m : ℤ))) -
        AddCircle.fourier (m : ℤ)
          ((-1 : ℝ) : AddCircle highBandEtaPeriod)‖ ≤ εphase) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralPositiveModeTermFixedPoint
          r pArg p0 k m num den) -
      highBandEtaSpectralPrimitiveMode
        (m : ℤ) ((num : ℝ) / (den : ℝ))‖ ≤
      1 / 2 ^ (p0 + k + 2) +
        (1 / 2 ^ (p0 + k + 2) +
          εcoeff *
            (1 + highBandEtaSpectralModeScalarError
              (p0 + k + 2) m) +
          (2 ^ 15 : ℝ) *
            highBandEtaSpectralModeScalarError (p0 + k + 2) m) *
          (2 + 2 * εphase) +
        (2 ^ 15 : ℝ) *
          (1 + highBandEtaSpectralModeScalarError
            (p0 + k + 2) m) * (2 * εphase) := by
  rw [highBandEtaSpectralPrimitiveMode_pos_eq
    m hm ((num : ℝ) / (den : ℝ))]
  exact highBandEtaSpectralPositiveModeTermFixedPoint_product_error
    r pArg p0 k m num den hm hq εcoeff εphase
    hεcoeff hεphase hcoeff hphaseX hphaseStart

/-- Direct negative-mode correctness theorem: the generated fixed-point
term approximates the analytic integrated Fourier mode. -/
theorem highBandEtaSpectralNegativeModeTermFixedPoint_analytic_error
    (r pArg p0 k m : ℕ) (num den : ℤ)
    (hm : 0 < m) (hq : 8 ≤ p0 + k + 2)
    (εcoeff εphase : ℝ)
    (hεcoeff : 0 ≤ εcoeff) (hεphase : 0 ≤ εphase)
    (hcoeff :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralFixedPointDFTCoefficient
            r pArg p0 k (-(m : ℤ))) -
        highBandEtaPeriodicFourierCoeff (-(m : ℤ))‖ ≤ εcoeff)
    (hphaseX :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralRationalPhase
            p0 k num den (m : ℤ)) -
        AddCircle.fourier (-(m : ℤ))
          (((num : ℝ) / (den : ℝ)) :
            AddCircle highBandEtaPeriod)‖ ≤ εphase)
    (hphaseStart :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralRationalPhase
            p0 k (-den) den (m : ℤ)) -
        AddCircle.fourier (-(m : ℤ))
          ((-1 : ℝ) : AddCircle highBandEtaPeriod)‖ ≤ εphase) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralNegativeModeTermFixedPoint
          r pArg p0 k m num den) -
      highBandEtaSpectralPrimitiveMode
        (-(m : ℤ)) ((num : ℝ) / (den : ℝ))‖ ≤
      1 / 2 ^ (p0 + k + 2) +
        (1 / 2 ^ (p0 + k + 2) +
          εcoeff *
            (1 + highBandEtaSpectralModeScalarError
              (p0 + k + 2) m) +
          (2 ^ 15 : ℝ) *
            highBandEtaSpectralModeScalarError (p0 + k + 2) m) *
          (2 + 2 * εphase) +
        (2 ^ 15 : ℝ) *
          (1 + highBandEtaSpectralModeScalarError
            (p0 + k + 2) m) * (2 * εphase) := by
  rw [highBandEtaSpectralPrimitiveMode_neg_eq
    m hm ((num : ℝ) / (den : ℝ))]
  exact highBandEtaSpectralNegativeModeTermFixedPoint_product_error
    r pArg p0 k m num den hm hq εcoeff εphase
    hεcoeff hεphase hcoeff hphaseX hphaseStart



/-- The zero-mode fixed-point product approximates c₀(x+1). -/
theorem highBandEtaSpectralZeroModeTermFixedPoint_product_error
    (r pArg p0 k : ℕ) (num den : ℤ)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (εcoeff : ℝ) (hεcoeff : 0 ≤ εcoeff)
    (hcoeff :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralFixedPointDFTCoefficient
            r pArg p0 k 0) -
        highBandEtaPeriodicFourierCoeff 0‖ ≤ εcoeff) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralZeroModeTermFixedPoint
          r pArg p0 k num den) -
      highBandEtaPeriodicFourierCoeff 0 *
        ((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ)‖ ≤
      1 / 2 ^ (p0 + k + 2) +
        εcoeff * (2 + 1 / (2 * 2 ^ (p0 + k + 2))) +
        (2 ^ 15 : ℝ) * (1 / (2 * 2 ^ (p0 + k + 2))) := by
  let q : ℕ := p0 + k + 2
  let a : GFx :=
    highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k 0
  let b : GFx := highBandEtaSpectralRationalOffsetFixedPoint q num den
  let A : ℂ := highBandEtaPeriodicFourierCoeff 0
  let x : ℝ := (num : ℝ) / (den : ℝ)
  let B : ℂ := ((x + 1 : ℝ) : ℂ)
  let εb : ℝ := 1 / (2 * 2 ^ q)
  have hεb : 0 ≤ εb := by positivity
  have hA : ‖A‖ ≤ (2 ^ 15 : ℝ) := by
    dsimp [A]
    have h := highBandEtaPeriodicFourierCoeff_norm_le (0 : ℤ)
    have hexp : Real.exp (-Real.sqrt (2 * |(0 : ℝ)|)) ≤ 1 := by
      apply Real.exp_le_one_iff.mpr
      nlinarith [Real.sqrt_nonneg (2 * |(0 : ℝ)|)]
    calc
      ‖highBandEtaPeriodicFourierCoeff 0‖
          ≤ 2 ^ 15 * Real.exp (-Real.sqrt (2 * |(0 : ℝ)|)) := by
        simpa using h
      _ ≤ 2 ^ 15 := by nlinarith
  have hB : ‖B‖ ≤ 2 := by
    dsimp [B, x]
    rw [Complex.norm_real, Real.norm_eq_abs]
    have hmem := abs_le.mp hx
    have hnonneg : 0 ≤ (num : ℝ) / (den : ℝ) + 1 := by linarith
    have hupper : (num : ℝ) / (den : ℝ) + 1 ≤ 2 := by linarith
    rw [abs_of_nonneg hnonneg]
    exact hupper
  have hvalb :
      ‖val q b - B‖ ≤ εb := by
    dsimp [b, B, x, εb, q]
    simpa [highBandEtaSpectralRationalOffsetFixedPoint] using
      highBandEtaSpectralRationalOffsetFixedPoint_error
        (p0 + k + 2) num den hden
  have hvalbNorm : ‖val q b‖ ≤ 2 + εb := by
    calc
      ‖val q b‖ = ‖B + (val q b - B)‖ := by congr 1; ring
      _ ≤ ‖B‖ + ‖val q b - B‖ := norm_add_le _ _
      _ ≤ 2 + εb := add_le_add hB hvalb
  have hprod :
      ‖val q a * val q b - A * B‖ ≤
        εcoeff * (2 + εb) + (2 ^ 15 : ℝ) * εb := by
    have hdecomp :
        val q a * val q b - A * B =
          (val q a - A) * val q b + A * (val q b - B) := by ring
    rw [hdecomp]
    calc
      ‖(val q a - A) * val q b + A * (val q b - B)‖
        ≤ ‖val q a - A‖ * ‖val q b‖ +
            ‖A‖ * ‖val q b - B‖ := by
              calc
                ‖(val q a - A) * val q b + A * (val q b - B)‖
                    ≤ ‖(val q a - A) * val q b‖ +
                        ‖A * (val q b - B)‖ := norm_add_le _ _
                _ = ‖val q a - A‖ * ‖val q b‖ +
                      ‖A‖ * ‖val q b - B‖ := by rw [norm_mul, norm_mul]
      _ ≤ εcoeff * (2 + εb) + (2 ^ 15 : ℝ) * εb := by
        apply add_le_add
        · exact mul_le_mul (by simpa [a, A, q] using hcoeff)
            hvalbNorm (norm_nonneg _) hεcoeff
        · exact mul_le_mul hA hvalb (norm_nonneg _) (by positivity)
  have hround := GFx.mulR_error q a b
  have hdef :
      highBandEtaSpectralZeroModeTermFixedPoint
          r pArg p0 k num den = GFx.mulR q a b := by
    simp [highBandEtaSpectralZeroModeTermFixedPoint, a, b, q]
  change ‖val q
      (highBandEtaSpectralZeroModeTermFixedPoint
        r pArg p0 k num den) - A * B‖ ≤ _
  rw [hdef]
  calc
    ‖val q (GFx.mulR q a b) - A * B‖
      ≤ ‖val q (GFx.mulR q a b) - val q a * val q b‖ +
          ‖val q a * val q b - A * B‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q +
        (εcoeff * (2 + εb) + (2 ^ 15 : ℝ) * εb) :=
      add_le_add hround hprod
    _ = 1 / 2 ^ (p0 + k + 2) +
        εcoeff * (2 + 1 / (2 * 2 ^ (p0 + k + 2))) +
        (2 ^ 15 : ℝ) * (1 / (2 * 2 ^ (p0 + k + 2))) := by
      simp [q, εb]
      ring

/-- A uniform per-mode certificate composes into a finite symmetric
spectral primitive certificate. The accumulator performs exact coordinate-
wise addition, so the total error is the zero-mode error plus one error
charge for each positive and negative retained mode. -/
theorem highBandEtaSpectralPrimitiveFiniteSumFixedPoint_error_of_modes
    (r pArg p0 k L : ℕ) (num den : ℤ) (x : ℝ)
    (εzero εmode : ℝ)
    (hεzero : 0 ≤ εzero) (hεmode : 0 ≤ εmode)
    (hzero :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralZeroModeTermFixedPoint
            r pArg p0 k num den) -
        highBandEtaSpectralPrimitiveMode 0 x‖ ≤ εzero)
    (hpositive :
      ∀ j ∈ Finset.range L,
        ‖val (p0 + k + 2)
            (highBandEtaSpectralPositiveModeTermFixedPoint
              r pArg p0 k (j + 1) num den) -
          highBandEtaSpectralPrimitiveMode
            ((j + 1 : ℕ) : ℤ) x‖ ≤ εmode)
    (hnegative :
      ∀ j ∈ Finset.range L,
        ‖val (p0 + k + 2)
            (highBandEtaSpectralNegativeModeTermFixedPoint
              r pArg p0 k (j + 1) num den) -
          highBandEtaSpectralPrimitiveMode
            (-((j + 1 : ℕ) : ℤ)) x‖ ≤ εmode) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
          r pArg p0 k L num den) -
      GFx.highBandEtaSpectralPrimitiveFiniteSum L x‖ ≤
      εzero + 2 * (L : ℝ) * εmode := by
  let q : ℕ := p0 + k + 2
  let zeroTerm : GFx :=
    highBandEtaSpectralZeroModeTermFixedPoint r pArg p0 k num den
  let posTerm : ℕ → GFx := fun j =>
    highBandEtaSpectralPositiveModeTermFixedPoint
      r pArg p0 k (j + 1) num den
  let negTerm : ℕ → GFx := fun j =>
    highBandEtaSpectralNegativeModeTermFixedPoint
      r pArg p0 k (j + 1) num den
  let posMode : ℕ → ℂ := fun j =>
    highBandEtaSpectralPrimitiveMode ((j + 1 : ℕ) : ℤ) x
  let negMode : ℕ → ℂ := fun j =>
    highBandEtaSpectralPrimitiveMode (-((j + 1 : ℕ) : ℤ)) x
  let P : ℂ := ∑ j ∈ Finset.range L, val q (posTerm j)
  let P0 : ℂ := ∑ j ∈ Finset.range L, posMode j
  let Q : ℂ := ∑ j ∈ Finset.range L, val q (negTerm j)
  let Q0 : ℂ := ∑ j ∈ Finset.range L, negMode j
  have hvalPos :
      val q (highBandEtaSpectralFixedPointTermSum q L posTerm) = P := by
    simpa [P, posTerm, q] using
      val_highBandEtaSpectralFixedPointTermSum q L posTerm
  have hvalNeg :
      val q (highBandEtaSpectralFixedPointTermSum q L negTerm) = Q := by
    simpa [Q, negTerm, q] using
      val_highBandEtaSpectralFixedPointTermSum q L negTerm
  have hval :
      val q
          (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
            r pArg p0 k L num den) =
        val q zeroTerm + (P + Q) := by
    simp [highBandEtaSpectralPrimitiveFiniteSumFixedPoint,
      zeroTerm, posTerm, negTerm, q, val_add, hvalPos, hvalNeg, P, Q]
  have hP :
      ‖P - P0‖ ≤ (L : ℝ) * εmode := by
    have heq :
        P - P0 = ∑ j ∈ Finset.range L,
          (val q (posTerm j) - posMode j) := by
      dsimp [P, P0]
      rw [← Finset.sum_sub_distrib]
    rw [heq]
    calc
      ‖∑ j ∈ Finset.range L,
          (val q (posTerm j) - posMode j)‖
        ≤ ∑ j ∈ Finset.range L,
            ‖val q (posTerm j) - posMode j‖ := norm_sum_le _ _
      _ ≤ ∑ _j ∈ Finset.range L, εmode := by
            apply Finset.sum_le_sum
            intro j hj
            exact hpositive j hj
      _ = (L : ℝ) * εmode := by simp
  have hQ :
      ‖Q - Q0‖ ≤ (L : ℝ) * εmode := by
    have heq :
        Q - Q0 = ∑ j ∈ Finset.range L,
          (val q (negTerm j) - negMode j) := by
      dsimp [Q, Q0]
      rw [← Finset.sum_sub_distrib]
    rw [heq]
    calc
      ‖∑ j ∈ Finset.range L,
          (val q (negTerm j) - negMode j)‖
        ≤ ∑ j ∈ Finset.range L,
            ‖val q (negTerm j) - negMode j‖ := norm_sum_le _ _
      _ ≤ ∑ _j ∈ Finset.range L, εmode := by
            apply Finset.sum_le_sum
            intro j hj
            exact hnegative j hj
      _ = (L : ℝ) * εmode := by simp
  have htarget :
      GFx.highBandEtaSpectralPrimitiveFiniteSum L x =
        highBandEtaSpectralPrimitiveMode 0 x + (P0 + Q0) := by
    unfold GFx.highBandEtaSpectralPrimitiveFiniteSum
    dsimp [P0, Q0, posMode, negMode]
    abel
  rw [hval, htarget]
  have hsum :
      ‖(val q zeroTerm + (P + Q)) -
          (highBandEtaSpectralPrimitiveMode 0 x + (P0 + Q0))‖ ≤
        εzero + (L : ℝ) * εmode + (L : ℝ) * εmode := by
    have heq :
        (val q zeroTerm + (P + Q)) -
            (highBandEtaSpectralPrimitiveMode 0 x + (P0 + Q0)) =
          (val q zeroTerm - highBandEtaSpectralPrimitiveMode 0 x) +
            ((P - P0) + (Q - Q0)) := by abel
    rw [heq]
    calc
      ‖(val q zeroTerm - highBandEtaSpectralPrimitiveMode 0 x) +
          ((P - P0) + (Q - Q0))‖
        ≤ ‖val q zeroTerm - highBandEtaSpectralPrimitiveMode 0 x‖ +
            ‖(P - P0) + (Q - Q0)‖ := norm_add_le _ _
      _ ≤ εzero + (‖P - P0‖ + ‖Q - Q0‖) := by
            have hinner := norm_add_le (P - P0) (Q - Q0)
            linarith
      _ ≤ εzero + ((L : ℝ) * εmode + (L : ℝ) * εmode) :=
            add_le_add_right (add_le_add hP hQ) εzero
      _ = εzero + (L : ℝ) * εmode + (L : ℝ) * εmode := by ring
  have hconst :
      εzero + (L : ℝ) * εmode + (L : ℝ) * εmode =
        εzero + 2 * (L : ℝ) * εmode := by ring
  rw [← hconst]
  exact hsum



/-! ## Uniform error bounds from one precision contract -/

/-- Uniform rational-phase error for all modes up to cutoff L. -/
noncomputable def highBandEtaSpectralPrimitivePhaseErrorBound
    (p0 k L : ℕ) : ℝ :=
  realExpSquareError (p0 + k + 2)
    ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
      2 ^ (p0 + k + 2)) k +
    2 * (20 * (L : ℝ) * ((p0 : ℝ) + 1) /
      2 ^ p0 + 1 / (2 * 2 ^ p0))

/-- A single range and angle contract gives the same phase-error bound for
every signed frequency |m|≤L and every rational endpoint in [-1,1]. -/
theorem highBandEtaSpectralRationalPhase_circle_error_of_mode_bound
    (p0 k L : ℕ) (num den : ℤ) (m : ℤ)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hRangeL : 16 * (L : ℝ) ≤ 2 ^ (k + 1))
    (hAngleSmallL :
      20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k)
    (hm : |(m : ℝ)| ≤ (L : ℝ)) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralRationalPhase p0 k num den m) -
      AddCircle.fourier (-m)
        (((num : ℝ) / (den : ℝ)) :
          AddCircle highBandEtaPeriod)‖ ≤
      highBandEtaSpectralPrimitivePhaseErrorBound p0 k L := by
  have hRange :
      16 * |(m : ℝ)| ≤ 2 ^ (k + 1) := by
    calc
      16 * |(m : ℝ)| ≤ 16 * (L : ℝ) :=
        mul_le_mul_of_nonneg_left hm (by norm_num)
      _ ≤ 2 ^ (k + 1) := hRangeL
  have hphaseFactor :
      0 ≤ 20 * ((p0 : ℝ) + 1) / 2 ^ p0 := by positivity
  have hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1 := by
    have hterm :
        20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 ≤
          20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 := by
      calc
        20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0
            = |(m : ℝ)| *
                (20 * ((p0 : ℝ) + 1) / 2 ^ p0) := by ring
        _ ≤ (L : ℝ) *
              (20 * ((p0 : ℝ) + 1) / 2 ^ p0) :=
          mul_le_mul_of_nonneg_right hm hphaseFactor
        _ = 20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 := by ring
    linarith
  have h :=
    highBandEtaSpectralRationalPhase_circle_error
      p0 k num den m hden hx hRange hAngleSmall hp0
  have hterm :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤
        20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) := by
    apply add_le_add_left
    calc
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0
          = |(m : ℝ)| *
              (20 * ((p0 : ℝ) + 1) / 2 ^ p0) := by ring
      _ ≤ (L : ℝ) *
            (20 * ((p0 : ℝ) + 1) / 2 ^ p0) :=
        mul_le_mul_of_nonneg_right hm hphaseFactor
      _ = 20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 := by ring
  have hterm' :
      2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) ≤
        2 * (20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) :=
    mul_le_mul_of_nonneg_left hterm (by norm_num)
  have hbound :
      realExpSquareError (p0 + k + 2)
          ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
            2 ^ (p0 + k + 2)) k +
        2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) ≤
        highBandEtaSpectralPrimitivePhaseErrorBound p0 k L := by
    dsimp [highBandEtaSpectralPrimitivePhaseErrorBound]
    exact add_le_add_right hterm' _
  exact h.trans hbound

/-- Uniform coefficient error for every Fourier mode |m|≤L, expressed
using the same parameter contract as the phase table and the noncentral
alias separation. -/
noncomputable def highBandEtaSpectralPrimitiveCoefficientErrorBound
    (r pArg p0 k L : ℕ) : ℝ :=
  let q : ℕ := p0 + k + 2
  let εχ : ℝ := highBandEtaSpectralPrimitivePhaseErrorBound p0 k L
  1 / 2 ^ q +
    2 * (1 / 2 ^ q +
      highBandEtaDyadicFourierError pArg pArg q r * (1 + εχ) +
      4 * εχ) +
    4 * (2 ^ (r + 1) : ℝ) / (2 * 2 ^ q) +
    2 ^ 16 *
      Real.exp (-Real.sqrt
        ((2 ^ (r + 1) - (L + 1) : ℕ) : ℝ)) *
      (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹))

/-- The fixed-point DFT coefficient approximation is uniform on the
entire retained band once all sample, range, precision, and alias-separation
conditions are supplied once. -/
theorem highBandEtaSpectralFixedPointDFTCoefficient_uniform_error
    (r pArg p0 k L : ℕ) (m : ℤ)
    (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ p0 + k + 2) (hqp : 2 * pArg ≤ p0 + k + 2)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) *
          (2 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ (p0 + k + 2) / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall :
      bumpMassFourierGridError r pArg (p0 + k + 2) ≤ 1 / 8)
    (hsize : 2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2))
    (hRangeL : 16 * (L : ℝ) ≤ 2 ^ (k + 1))
    (hAngleSmallL :
      20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k)
    (hcut : highBandEtaSpectralAliasCutoff ≤
      2 ^ (r + 1) - (L + 1))
    (hgrid : L + 1 ≤ 2 ^ (r + 1))
    (hm : |(m : ℝ)| ≤ (L : ℝ)) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralFixedPointDFTCoefficient
          r pArg p0 k m) -
      highBandEtaPeriodicFourierCoeff m‖ ≤
      highBandEtaSpectralPrimitiveCoefficientErrorBound
        r pArg p0 k L := by
  have hRange :
      16 * |(m : ℝ)| ≤ 2 ^ (k + 1) := by
    calc
      16 * |(m : ℝ)| ≤ 16 * (L : ℝ) :=
        mul_le_mul_of_nonneg_left hm (by norm_num)
      _ ≤ 2 ^ (k + 1) := hRangeL
  have hphaseFactor :
      0 ≤ 20 * ((p0 : ℝ) + 1) / 2 ^ p0 := by positivity
  have hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1 := by
    have hterm :
        20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 ≤
          20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 := by
      calc
        20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0
            = |(m : ℝ)| *
                (20 * ((p0 : ℝ) + 1) / 2 ^ p0) := by ring
        _ ≤ (L : ℝ) *
              (20 * ((p0 : ℝ) + 1) / 2 ^ p0) :=
          mul_le_mul_of_nonneg_right hm hphaseFactor
        _ = 20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 := by ring
    linarith
  let q : ℕ := p0 + k + 2
  let η : ℝ := highBandEtaDyadicFourierError pArg pArg q r
  let δm : ℝ :=
    20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
      1 / (2 * 2 ^ p0)
  let δL : ℝ :=
    20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
      1 / (2 * 2 ^ p0)
  let e0 : ℝ :=
    realExpSquareError q
      ((18 * ((q : ℝ) + 4) + 4) / 2 ^ q) k
  let χm : ℝ := e0 + 2 * δm
  let χL : ℝ := e0 + 2 * δL
  let Em : ℝ := η * (1 + χm) + 4 * χm
  let EL : ℝ := η * (1 + χL) + 4 * χL
  have hη : 0 ≤ η := by
    dsimp [η]
    exact highBandEtaDyadicFourierError_nonneg pArg pArg q r
  have hχ : χm ≤ χL := by
    have hδ : δm ≤ δL := by
      dsimp [δm, δL]
      calc
        20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
            1 / (2 * 2 ^ p0)
            = |(m : ℝ)| *
                (20 * ((p0 : ℝ) + 1) / 2 ^ p0) +
                1 / (2 * 2 ^ p0) := by ring
        _ ≤ (L : ℝ) *
                (20 * ((p0 : ℝ) + 1) / 2 ^ p0) +
                1 / (2 * 2 ^ p0) := by
          apply add_le_add_left
          exact mul_le_mul_of_nonneg_right hm (by positivity)
        _ = 20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
                1 / (2 * 2 ^ p0) := by ring
    dsimp [χm, χL]
    exact add_le_add_right (mul_le_mul_of_nonneg_left hδ (by norm_num)) e0
  have hE : Em ≤ EL := by
    dsimp [Em, EL]
    have hfirst :
        η * (1 + χm) ≤ η * (1 + χL) :=
      mul_le_mul_of_nonneg_left (add_le_add_right hχ 1) hη
    have hsecond : 4 * χm ≤ 4 * χL :=
      mul_le_mul_of_nonneg_left hχ (by norm_num)
    exact add_le_add hfirst hsecond
  have hfixed :=
    highBandEtaSpectralFixedPointFourierCoeff_error_of_fourier_samples
      r pArg p0 k L m hr hrArg hrq hqp hbudget hA hsmall hsize
      hRange hAngleSmall hp0 hcut hgrid hm
  have hfixed' :
      ‖val q
          (highBandEtaSpectralFixedPointDFTCoefficient
            r pArg p0 k m) -
        highBandEtaPeriodicFourierCoeff m‖ ≤
      1 / 2 ^ q +
        2 * (1 / 2 ^ q + Em) +
        4 * (2 ^ (r + 1) : ℝ) / (2 * 2 ^ q) +
        2 ^ 16 *
          Real.exp (-Real.sqrt
            ((2 ^ (r + 1) - (L + 1) : ℕ) : ℝ)) *
          (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
    first
      | simpa [q, η, δm, e0, χm, Em] using hfixed
      | (simp [q, η, δm, e0, χm, Em] at hfixed ⊢; nlinarith [hfixed])
  have htarget :
      1 / 2 ^ q +
        2 * (1 / 2 ^ q + Em) +
        4 * (2 ^ (r + 1) : ℝ) / (2 * 2 ^ q) +
        2 ^ 16 *
          Real.exp (-Real.sqrt
            ((2 ^ (r + 1) - (L + 1) : ℕ) : ℝ)) *
          (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) ≤
      1 / 2 ^ q +
        2 * (1 / 2 ^ q + EL) +
        4 * (2 ^ (r + 1) : ℝ) / (2 * 2 ^ q) +
        2 ^ 16 *
          Real.exp (-Real.sqrt
            ((2 ^ (r + 1) - (L + 1) : ℕ) : ℝ)) *
          (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
    linarith
  have hresult := hfixed'.trans htarget
  first
    | simpa [highBandEtaSpectralPrimitiveCoefficientErrorBound,
        highBandEtaSpectralPrimitivePhaseErrorBound, q, χL, EL, η, e0, δL] using hresult
    | (simp [highBandEtaSpectralPrimitiveCoefficientErrorBound,
        highBandEtaSpectralPrimitivePhaseErrorBound, q, χL, EL, η, e0, δL] at hresult ⊢
       nlinarith [hresult])


/-- One shared precision contract supplies every coefficient and endpoint
phase certificate needed by the finite primitive table. This theorem
discharges all per-mode hypotheses in the finite-sum error theorem. -/
theorem highBandEtaSpectralPrimitiveFiniteSumFixedPoint_uniform_error
    (r pArg p0 k L : ℕ) (num den : ℤ)
    (hden : 0 < den)
    (hx : |(num : ℝ) / (den : ℝ)| ≤ 1)
    (hq : 8 ≤ p0 + k + 2)
    (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ p0 + k + 2) (hqp : 2 * pArg ≤ p0 + k + 2)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) *
          (2 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ (p0 + k + 2) / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall :
      bumpMassFourierGridError r pArg (p0 + k + 2) ≤ 1 / 8)
    (hsize : 2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2))
    (hRangeL : 16 * (L : ℝ) ≤ 2 ^ (k + 1))
    (hAngleSmallL :
      20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k)
    (hcut : highBandEtaSpectralAliasCutoff ≤
      2 ^ (r + 1) - (L + 1))
    (hgrid : L + 1 ≤ 2 ^ (r + 1)) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
          r pArg p0 k L num den) -
      GFx.highBandEtaSpectralPrimitiveFiniteSum L
        ((num : ℝ) / (den : ℝ))‖ ≤
      (1 / 2 ^ (p0 + k + 2) +
        highBandEtaSpectralPrimitiveCoefficientErrorBound
          r pArg p0 k L *
          (2 + 1 / (2 * 2 ^ (p0 + k + 2))) +
        (2 ^ 15 : ℝ) *
          (1 / (2 * 2 ^ (p0 + k + 2)))) +
      2 * (L : ℝ) *
        (1 / 2 ^ (p0 + k + 2) +
          (1 / 2 ^ (p0 + k + 2) +
            highBandEtaSpectralPrimitiveCoefficientErrorBound
              r pArg p0 k L *
                (1 + highBandEtaSpectralModeScalarError
                  (p0 + k + 2) L) +
            (2 ^ 15 : ℝ) *
              highBandEtaSpectralModeScalarError
                (p0 + k + 2) L) *
              (2 + 2 * highBandEtaSpectralPrimitivePhaseErrorBound
                p0 k L) +
          (2 ^ 15 : ℝ) *
            (1 + highBandEtaSpectralModeScalarError
              (p0 + k + 2) L) *
              (2 * highBandEtaSpectralPrimitivePhaseErrorBound
                p0 k L)) := by
  let q : ℕ := p0 + k + 2
  let εcoeff : ℝ :=
    highBandEtaSpectralPrimitiveCoefficientErrorBound r pArg p0 k L
  let εphase : ℝ :=
    highBandEtaSpectralPrimitivePhaseErrorBound p0 k L
  let εzero : ℝ :=
    1 / 2 ^ q + εcoeff * (2 + 1 / (2 * 2 ^ q)) +
      (2 ^ 15 : ℝ) * (1 / (2 * 2 ^ q))
  let εmode : ℝ :=
    1 / 2 ^ q +
      (1 / 2 ^ q +
        εcoeff * (1 + highBandEtaSpectralModeScalarError q L) +
        (2 ^ 15 : ℝ) * highBandEtaSpectralModeScalarError q L) *
          (2 + 2 * εphase) +
      (2 ^ 15 : ℝ) *
        (1 + highBandEtaSpectralModeScalarError q L) *
          (2 * εphase)
  have hphaseNonneg : 0 ≤ εphase := by
    dsimp [εphase, highBandEtaSpectralPrimitivePhaseErrorBound]
    have he :
        0 ≤
          (18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
            2 ^ (p0 + k + 2) := by positivity
    exact add_nonneg
      (realExpSquareError_nonneg (p0 + k + 2) _ he k)
      (by positivity)
  have hcoeffNonneg : 0 ≤ εcoeff := by
    have hφ : 0 ≤ highBandEtaSpectralPrimitivePhaseErrorBound p0 k L :=
      hphaseNonneg
    dsimp [εcoeff, highBandEtaSpectralPrimitiveCoefficientErrorBound]
    have hη :
        0 ≤ highBandEtaDyadicFourierError pArg pArg
          (p0 + k + 2) r :=
      highBandEtaDyadicFourierError_nonneg pArg pArg (p0 + k + 2) r
    have hseries :
        0 ≤ (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) :=
      tsum_nonneg (fun j => by positivity)
    positivity
  have hcoeff :
      ∀ m : ℤ, |(m : ℝ)| ≤ (L : ℝ) →
        ‖val q (highBandEtaSpectralFixedPointDFTCoefficient
          r pArg p0 k m) - highBandEtaPeriodicFourierCoeff m‖ ≤ εcoeff := by
    intro m hm
    simpa [q, εcoeff] using
      highBandEtaSpectralFixedPointDFTCoefficient_uniform_error
        r pArg p0 k L m hr hrArg hrq hqp hbudget hA hsmall hsize
        hRangeL hAngleSmallL hp0 hcut hgrid hm
  have hphase :
      ∀ m a : ℤ, |(m : ℝ)| ≤ (L : ℝ) →
        |(a : ℝ) / (den : ℝ)| ≤ 1 →
        ‖val q (highBandEtaSpectralRationalPhase
          p0 k a den m) -
          AddCircle.fourier (-m)
            ((a : ℝ) / (den : ℝ) :
              AddCircle highBandEtaPeriod)‖ ≤ εphase := by
    intro m a hm ha
    simpa [q, εphase] using
      highBandEtaSpectralRationalPhase_circle_error_of_mode_bound
        p0 k L a den m hden ha hRangeL hAngleSmallL hp0 hm
  have hmodeBound (j : ℕ) (hj : j ∈ Finset.range L) :
      |(((j + 1 : ℕ) : ℤ) : ℝ)| ≤ (L : ℝ) := by
    have hj' : j < L := Finset.mem_range.mp hj
    have hle : j + 1 ≤ L := by omega
    have hcast : ((j + 1 : ℕ) : ℝ) ≤ (L : ℝ) := by
      exact_mod_cast hle
    rw [abs_of_nonneg (by positivity)]
    exact hcast
  have hmodeBoundNeg (j : ℕ) (hj : j ∈ Finset.range L) :
      |((-((j + 1 : ℕ) : ℤ) : ℤ) : ℝ)| ≤ (L : ℝ) := by
    rw [Int.cast_neg, abs_neg]
    exact hmodeBound j hj
  have hdenne : (den : ℝ) ≠ 0 := by
    have : (0 : ℝ) < (den : ℝ) := by exact_mod_cast hden
    exact this.ne'
  have hratio : (-(den : ℝ)) / (den : ℝ) = -1 := by
    field_simp
  have hxStart : |((-den : ℤ) : ℝ) / (den : ℝ)| ≤ 1 := by
    have hdenR : 0 < (den : ℝ) := by exact_mod_cast hden
    have hratio : ((-den : ℤ) : ℝ) / (den : ℝ) = -1 := by
      push_cast
      field_simp
    rw [hratio]
    norm_num
  have hzeroCoeff := hcoeff 0 (by simp)
  have hzero :
      ‖val q (highBandEtaSpectralZeroModeTermFixedPoint
          r pArg p0 k num den) -
        highBandEtaSpectralPrimitiveMode 0
          ((num : ℝ) / (den : ℝ))‖ ≤ εzero := by
    have hzeroProd :=
      highBandEtaSpectralZeroModeTermFixedPoint_product_error
        r pArg p0 k num den hden hx εcoeff hcoeffNonneg
        (by simpa [q, εcoeff] using hzeroCoeff)
    have hmode :
        highBandEtaSpectralPrimitiveMode 0
            ((num : ℝ) / (den : ℝ)) =
          highBandEtaPeriodicFourierCoeff 0 *
            ((((num : ℝ) / (den : ℝ) + 1 : ℝ)) : ℂ) := by
      simp [highBandEtaSpectralPrimitiveMode]
    rw [hmode]
    simpa [q, εzero] using hzeroProd
  have hpositive :
      ∀ j ∈ Finset.range L,
        ‖val q (highBandEtaSpectralPositiveModeTermFixedPoint
            r pArg p0 k (j + 1) num den) -
          highBandEtaSpectralPrimitiveMode
            ((j + 1 : ℕ) : ℤ) ((num : ℝ) / (den : ℝ))‖ ≤ εmode := by
    intro j hj
    have hm : 0 < j + 1 := by omega
    have hmBound := hmodeBound j hj
    have hmBoundNeg := hmodeBoundNeg j hj
    have hcoeff' := hcoeff ((j + 1 : ℕ) : ℤ) hmBound
    have hphaseX :=
      hphase (-( (j + 1 : ℕ) : ℤ)) num hmBoundNeg hx
    have hphaseStart :=
      hphase (-( (j + 1 : ℕ) : ℤ)) (-den) hmBoundNeg hxStart
    have hmode' :=
      highBandEtaSpectralPositiveModeTermFixedPoint_analytic_error
        r pArg p0 k (j + 1) num den hm hq
        εcoeff εphase hcoeffNonneg hphaseNonneg
        (by simpa [q, εcoeff] using hcoeff')
        (by simpa [q, εphase] using hphaseX)
        (by simpa [q, εphase, hdenne, hratio] using hphaseStart)
    have hc0 : 0 ≤ highBandEtaSpectralPrimitiveCoefficientErrorBound
        r pArg p0 k L := hcoeffNonneg
    have hφ0 : 0 ≤ highBandEtaSpectralPrimitivePhaseErrorBound p0 k L :=
      hphaseNonneg
    have hsj : highBandEtaSpectralModeScalarError (p0 + k + 2) (j + 1) ≤
        highBandEtaSpectralModeScalarError (p0 + k + 2) L := by
      unfold highBandEtaSpectralModeScalarError
      have hle : ((j + 1 : ℕ) : ℝ) ≤ (L : ℝ) := by
        exact_mod_cast Nat.succ_le_of_lt (Finset.mem_range.mp hj)
      have hpos : (0 : ℝ) ≤
          20 * (((p0 + k + 2 : ℕ) : ℝ) + 1) / 2 ^ (p0 + k + 2) := by
        positivity
      linarith [mul_le_mul_of_nonneg_right hle hpos]
    have hΔ := sub_nonneg.2 hsj
    refine le_trans hmode' ?_
    dsimp only [εmode, q]
    nlinarith [mul_nonneg (mul_nonneg hΔ hc0)
        (by linarith : (0 : ℝ) ≤ 2 + 2 *
          highBandEtaSpectralPrimitivePhaseErrorBound p0 k L),
      mul_nonneg hΔ (by linarith : (0 : ℝ) ≤ 2 + 2 *
          highBandEtaSpectralPrimitivePhaseErrorBound p0 k L),
      mul_nonneg hΔ hφ0]
  have hnegative :
      ∀ j ∈ Finset.range L,
        ‖val q (highBandEtaSpectralNegativeModeTermFixedPoint
            r pArg p0 k (j + 1) num den) -
          highBandEtaSpectralPrimitiveMode
            (-((j + 1 : ℕ) : ℤ)) ((num : ℝ) / (den : ℝ))‖ ≤ εmode := by
    intro j hj
    have hm : 0 < j + 1 := by omega
    have hmBound := hmodeBound j hj
    have hmBoundNeg := hmodeBoundNeg j hj
    have hcoeff' := hcoeff (-((j + 1 : ℕ) : ℤ)) hmBoundNeg
    have hphaseX :=
      hphase ((j + 1 : ℕ) : ℤ) num hmBound hx
    have hphaseStart :=
      hphase ((j + 1 : ℕ) : ℤ) (-den) hmBound hxStart
    have hmode' :=
      highBandEtaSpectralNegativeModeTermFixedPoint_analytic_error
        r pArg p0 k (j + 1) num den hm hq
        εcoeff εphase hcoeffNonneg hphaseNonneg
        (by simpa [q, εcoeff] using hcoeff')
        (by simpa [q, εphase] using hphaseX)
        (by simpa [q, εphase, hdenne, hratio] using hphaseStart)
    have hc0 : 0 ≤ highBandEtaSpectralPrimitiveCoefficientErrorBound
        r pArg p0 k L := hcoeffNonneg
    have hφ0 : 0 ≤ highBandEtaSpectralPrimitivePhaseErrorBound p0 k L :=
      hphaseNonneg
    have hsj : highBandEtaSpectralModeScalarError (p0 + k + 2) (j + 1) ≤
        highBandEtaSpectralModeScalarError (p0 + k + 2) L := by
      unfold highBandEtaSpectralModeScalarError
      have hle : ((j + 1 : ℕ) : ℝ) ≤ (L : ℝ) := by
        exact_mod_cast Nat.succ_le_of_lt (Finset.mem_range.mp hj)
      have hpos : (0 : ℝ) ≤
          20 * (((p0 + k + 2 : ℕ) : ℝ) + 1) / 2 ^ (p0 + k + 2) := by
        positivity
      linarith [mul_le_mul_of_nonneg_right hle hpos]
    have hΔ := sub_nonneg.2 hsj
    refine le_trans hmode' ?_
    dsimp only [εmode, q]
    nlinarith [mul_nonneg (mul_nonneg hΔ hc0)
        (by linarith : (0 : ℝ) ≤ 2 + 2 *
          highBandEtaSpectralPrimitivePhaseErrorBound p0 k L),
      mul_nonneg hΔ (by linarith : (0 : ℝ) ≤ 2 + 2 *
          highBandEtaSpectralPrimitivePhaseErrorBound p0 k L),
      mul_nonneg hΔ hφ0]
  have hεzeroNonneg : 0 ≤ εzero := by
    have h1 : 0 ≤ εcoeff * (2 + 1 / (2 * 2 ^ q)) :=
      mul_nonneg hcoeffNonneg (by positivity)
    have h2 : (0 : ℝ) ≤ 1 / 2 ^ q := by positivity
    have h3 : (0 : ℝ) ≤ 2 ^ 15 * (1 / (2 * 2 ^ q)) := by positivity
    show 0 ≤ 1 / 2 ^ q + εcoeff * (2 + 1 / (2 * 2 ^ q)) +
      2 ^ 15 * (1 / (2 * 2 ^ q))
    linarith
  have hεmodeNonneg : 0 ≤ εmode := by
    have hs : 0 ≤ highBandEtaSpectralModeScalarError q L := by
      unfold highBandEtaSpectralModeScalarError
      positivity
    have h2 : (0 : ℝ) ≤ 1 / 2 ^ q := by positivity
    have a1 : 0 ≤ εcoeff * (1 + highBandEtaSpectralModeScalarError q L) :=
      mul_nonneg hcoeffNonneg (by linarith)
    have a0 : (0 : ℝ) ≤ 2 ^ 15 * highBandEtaSpectralModeScalarError q L :=
      mul_nonneg (by norm_num) hs
    have a2 : 0 ≤ (1 / 2 ^ q +
        εcoeff * (1 + highBandEtaSpectralModeScalarError q L) +
        2 ^ 15 * highBandEtaSpectralModeScalarError q L) *
        (2 + 2 * εphase) :=
      mul_nonneg (by linarith) (by linarith)
    have a3 : 0 ≤ 2 ^ 15 * (1 + highBandEtaSpectralModeScalarError q L) *
        (2 * εphase) :=
      mul_nonneg (mul_nonneg (by norm_num) (by linarith)) (by linarith)
    show 0 ≤ 1 / 2 ^ q +
      (1 / 2 ^ q + εcoeff * (1 + highBandEtaSpectralModeScalarError q L) +
        2 ^ 15 * highBandEtaSpectralModeScalarError q L) *
        (2 + 2 * εphase) +
      2 ^ 15 * (1 + highBandEtaSpectralModeScalarError q L) * (2 * εphase)
    linarith
  have hfinite :=
    highBandEtaSpectralPrimitiveFiniteSumFixedPoint_error_of_modes
      r pArg p0 k L num den ((num : ℝ) / (den : ℝ))
      εzero εmode
      hεzeroNonneg hεmodeNonneg
      hzero hpositive hnegative
  simpa [q, εzero, εmode, εcoeff, εphase] using hfinite



/-- Explicit error budget for the complete fixed-point finite spectral
primitive, including the zero mode and both signs of all L nonzero modes. -/
noncomputable def highBandEtaSpectralPrimitiveFixedPointErrorBound
    (r pArg p0 k L : ℕ) : ℝ :=
  let q : ℕ := p0 + k + 2
  let εc : ℝ :=
    highBandEtaSpectralPrimitiveCoefficientErrorBound r pArg p0 k L
  let εχ : ℝ := highBandEtaSpectralPrimitivePhaseErrorBound p0 k L
  let ε0 : ℝ :=
    1 / 2 ^ q + εc * (2 + 1 / (2 * 2 ^ q)) +
      (2 ^ 15 : ℝ) * (1 / (2 * 2 ^ q))
  let εm : ℝ :=
    1 / 2 ^ q +
      (1 / 2 ^ q +
        εc * (1 + highBandEtaSpectralModeScalarError q L) +
        (2 ^ 15 : ℝ) * highBandEtaSpectralModeScalarError q L) *
          (2 + 2 * εχ) +
      (2 ^ 15 : ℝ) *
        (1 + highBandEtaSpectralModeScalarError q L) * (2 * εχ)
  ε0 + 2 * (L : ℝ) * εm

/-- The explicit fixed-point error budget is nonnegative. -/
theorem highBandEtaSpectralPrimitiveFixedPointErrorBound_nonneg_aux
    (r pArg p0 k L : ℕ) :
    0 ≤ highBandEtaSpectralPrimitiveFixedPointErrorBound r pArg p0 k L := by
  have he :
      0 ≤ (18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
        2 ^ (p0 + k + 2) := by positivity
  have hφ : 0 ≤ highBandEtaSpectralPrimitivePhaseErrorBound p0 k L := by
    dsimp [highBandEtaSpectralPrimitivePhaseErrorBound]
    exact add_nonneg
      (realExpSquareError_nonneg (p0 + k + 2) _ he k)
      (by positivity)
  have hη : 0 ≤ highBandEtaDyadicFourierError pArg pArg (p0 + k + 2) r :=
    highBandEtaDyadicFourierError_nonneg pArg pArg (p0 + k + 2) r
  have hc : 0 ≤ highBandEtaSpectralPrimitiveCoefficientErrorBound
      r pArg p0 k L := by
    dsimp [highBandEtaSpectralPrimitiveCoefficientErrorBound]
    positivity
  have hs : 0 ≤ highBandEtaSpectralModeScalarError (p0 + k + 2) L := by
    unfold highBandEtaSpectralModeScalarError
    positivity
  have key : ∀ (q : ℕ) (εc εχ t : ℝ), 0 ≤ εc → 0 ≤ εχ → 0 ≤ t →
      0 ≤ (1 / 2 ^ q + εc * (2 + 1 / (2 * 2 ^ q)) +
          (2 ^ 15 : ℝ) * (1 / (2 * 2 ^ q))) +
        2 * (L : ℝ) *
          (1 / 2 ^ q + (1 / 2 ^ q + εc * (1 + t) + (2 ^ 15 : ℝ) * t) *
            (2 + 2 * εχ) + (2 ^ 15 : ℝ) * (1 + t) * (2 * εχ)) := by
    intro q εc εχ t h1 h2 h3
    positivity
  exact key _ _ _ _ hc hφ hs

/-- End-to-end error of the generated finite fixed-point spectral
primitive on the support interval: fixed-point table error plus the
analytic integrated Fourier tail. -/
theorem highBandEtaSpectralPrimitiveFiniteSumFixedPoint_total_error :
    ∃ L₀ : ℕ, ∀ r pArg p0 k L : ℕ, ∀ num den : ℤ,
      L₀ ≤ L →
      0 < den →
      |(num : ℝ) / (den : ℝ)| ≤ 1 →
      8 ≤ p0 + k + 2 →
      1 ≤ r → r ≤ pArg →
      r ≤ p0 + k + 2 →
      2 * pArg ≤ p0 + k + 2 →
      (4 : ℝ) ^ (2 * pArg) *
          (2 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ (p0 + k + 2) / (2 : ℝ) ^ pArg →
      8 ≤ Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) →
      bumpMassFourierGridError r pArg (p0 + k + 2) ≤ 1 / 8 →
      2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2) →
      16 * (L : ℝ) ≤ 2 ^ (k + 1) →
      20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤ 1 →
      5 ≤ p0 + k →
      highBandEtaSpectralAliasCutoff ≤
        2 ^ (r + 1) - (L + 1) →
      L + 1 ≤ 2 ^ (r + 1) →
      ‖val (p0 + k + 2)
          (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
            r pArg p0 k L num den) -
        (highBandEtaPrimitive ((num : ℝ) / (den : ℝ)) : ℂ)‖ ≤
        highBandEtaSpectralPrimitiveFixedPointErrorBound
          r pArg p0 k L +
          2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
            (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
  obtain ⟨L₀, htail⟩ :=
    GFx.highBandEtaSpectralPrimitiveFiniteSum_error
  refine ⟨L₀, ?_⟩
  intro r pArg p0 k L num den hL hden hx hq hr hrArg hrq hqp
    hbudget hA hsmall hsize hRangeL hAngleSmallL hp0 hcut hgrid
  have hxlo : -1 ≤ (num : ℝ) / (den : ℝ) := (abs_le.mp hx).1
  have hxhi : (num : ℝ) / (den : ℝ) ≤ 1 := (abs_le.mp hx).2
  have hfinite :=
    highBandEtaSpectralPrimitiveFiniteSumFixedPoint_uniform_error
      r pArg p0 k L num den hden hx hq hr hrArg hrq hqp
      hbudget hA hsmall hsize hRangeL hAngleSmallL hp0 hcut hgrid
  have htailBound :=
    htail L ((num : ℝ) / (den : ℝ)) hL hxlo hxhi
  have hfinite' :
      ‖val (p0 + k + 2)
          (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
            r pArg p0 k L num den) -
        GFx.highBandEtaSpectralPrimitiveFiniteSum L
          ((num : ℝ) / (den : ℝ))‖ ≤
        highBandEtaSpectralPrimitiveFixedPointErrorBound
          r pArg p0 k L := by
    simpa [highBandEtaSpectralPrimitiveFixedPointErrorBound] using hfinite
  calc
    ‖val (p0 + k + 2)
        (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
          r pArg p0 k L num den) -
        (highBandEtaPrimitive ((num : ℝ) / (den : ℝ)) : ℂ)‖
      ≤ ‖val (p0 + k + 2)
            (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
              r pArg p0 k L num den) -
          GFx.highBandEtaSpectralPrimitiveFiniteSum L
            ((num : ℝ) / (den : ℝ))‖ +
          ‖GFx.highBandEtaSpectralPrimitiveFiniteSum L
              ((num : ℝ) / (den : ℝ)) -
            (highBandEtaPrimitive ((num : ℝ) / (den : ℝ)) : ℂ)‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ highBandEtaSpectralPrimitiveFixedPointErrorBound
          r pArg p0 k L +
        2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
          (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
      exact add_le_add hfinite' (by simpa [norm_sub_rev] using htailBound)



/-- The support-clamped fixed-point primitive has the same total
stretched-exponential error for every rational input, including the two
saturated exterior regions. -/
theorem highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped_total_error :
    ∃ L₀ : ℕ, ∀ r pArg p0 k L : ℕ, ∀ num den : ℤ,
      L₀ ≤ L →
      0 < den →
      8 ≤ p0 + k + 2 →
      1 ≤ r → r ≤ pArg →
      r ≤ p0 + k + 2 →
      2 * pArg ≤ p0 + k + 2 →
      (4 : ℝ) ^ (2 * pArg) *
          (2 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ (p0 + k + 2) / (2 : ℝ) ^ pArg →
      8 ≤ Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) →
      bumpMassFourierGridError r pArg (p0 + k + 2) ≤ 1 / 8 →
      2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2) →
      16 * (L : ℝ) ≤ 2 ^ (k + 1) →
      20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤ 1 →
      5 ≤ p0 + k →
      highBandEtaSpectralAliasCutoff ≤
        2 ^ (r + 1) - (L + 1) →
      L + 1 ≤ 2 ^ (r + 1) →
      ‖val (p0 + k + 2)
          (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
            r pArg p0 k L num den) -
        (highBandEtaPrimitive
          ((num : ℝ) / (den : ℝ)) : ℂ)‖ ≤
        highBandEtaSpectralPrimitiveFixedPointErrorBound
          r pArg p0 k L +
          2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
            (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
  obtain ⟨L₀, hfixed⟩ :=
    highBandEtaSpectralPrimitiveFiniteSumFixedPoint_total_error
  refine ⟨L₀, ?_⟩
  intro r pArg p0 k L num den hL hden hq hr hrArg hrq hqp
    hbudget hA hsmall hsize hRangeL hAngleSmallL hp0 hcut hgrid
  let x : ℝ := (num : ℝ) / (den : ℝ)
  by_cases hleft : num ≤ -den
  · have hdenR : 0 < (den : ℝ) := by exact_mod_cast hden
    have hxleft : x ≤ -1 := by
      dsimp [x]
      apply (div_le_iff₀ hdenR).2
      have hcast : (num : ℝ) ≤ -(den : ℝ) := by
        exact_mod_cast hleft
      linarith
    have hprimitiveZero :=
      GFx.highBandEtaPrimitive_eq_zero_of_le_neg_one x hxleft
    simp [highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped,
      hleft, GFx.val_gzero, hprimitiveZero, x]
    have hb := highBandEtaSpectralPrimitiveFixedPointErrorBound_nonneg_aux
      r pArg p0 k L
    have hser : 0 ≤ ∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹) :=
      tsum_nonneg (fun j => by positivity)
    first
      | exact add_nonneg hb (mul_nonneg (mul_nonneg (by norm_num)
          (Real.exp_pos _).le) hser)
      | positivity
  · by_cases hright : den ≤ num
    · have hdenR : 0 < (den : ℝ) := by exact_mod_cast hden
      have hxone : (den : ℝ) / (den : ℝ) = 1 := by
        field_simp
      have hxden : |(den : ℝ) / (den : ℝ)| ≤ 1 := by
        rw [hxone]
        norm_num
      have hendpoint :=
        hfixed r pArg p0 k L den den hL hden hxden hq hr hrArg hrq hqp
          hbudget hA hsmall hsize hRangeL hAngleSmallL hp0 hcut hgrid
      have hendpoint' :
          ‖val (p0 + k + 2)
              (highBandEtaSpectralPrimitiveFiniteSumFixedPoint
                r pArg p0 k L den den) - (1 : ℂ)‖ ≤
            highBandEtaSpectralPrimitiveFixedPointErrorBound
              r pArg p0 k L +
              2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
                (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
        have hp1 := GFx.highBandEtaPrimitive_eq_one_of_one_le
          ((den : ℝ) / (den : ℝ)) (le_of_eq hxone.symm)
        rw [hp1] at hendpoint
        simpa using hendpoint
      have hnotleft : ¬ den ≤ -den := by omega
      have hclamp :
          highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
              r pArg p0 k L num den =
            highBandEtaSpectralPrimitiveFiniteSumFixedPoint
              r pArg p0 k L den den := by
        simp [highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped,
          hleft, hright]
      have hxone' : x ≥ 1 := by
        dsimp [x]
        apply (le_div_iff₀ hdenR).2
        have hc : (den : ℝ) ≤ (num : ℝ) := by exact_mod_cast hright
        linarith
      have hprimitiveOne' :=
        GFx.highBandEtaPrimitive_eq_one_of_one_le x hxone'
      rw [hclamp, hprimitiveOne']
      exact hendpoint'
    · have hleft' : -den < num := lt_of_not_ge hleft
      have hright' : num < den := lt_of_not_ge hright
      have hdenR : 0 < (den : ℝ) := by exact_mod_cast hden
      have hxlo : -1 < x := by
        dsimp [x]
        apply (lt_div_iff₀ hdenR).2
        have hcast : -(den : ℝ) < (num : ℝ) := by
          exact_mod_cast hleft'
        linarith
      have hxhi : x < 1 := by
        dsimp [x]
        apply (div_lt_iff₀ hdenR).2
        have hcast : (num : ℝ) < (den : ℝ) := by
          exact_mod_cast hright'
        linarith
      have hxmem : |x| ≤ 1 := by
        rw [abs_le]
        constructor <;> linarith
      have hinterior :=
        hfixed r pArg p0 k L num den hL hden hxmem hq hr hrArg hrq hqp
          hbudget hA hsmall hsize hRangeL hAngleSmallL hp0 hcut hgrid
      have hclamp :
          highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
              r pArg p0 k L num den =
            highBandEtaSpectralPrimitiveFiniteSumFixedPoint
              r pArg p0 k L num den := by
        simp [highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped,
          not_le_of_gt hleft', not_le_of_gt hright']
      rw [hclamp]
      simpa [x] using hinterior



/-- The support-clamped fixed-point primitive has the same total
stretched-exponential error for every rational input, including the two
saturated exterior regions. -/
noncomputable def highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
    (r pArg p0 k L : ℕ) (num den : ℤ) : ℝ :=
  (val (p0 + k + 2)
    (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
      r pArg p0 k L num den)).re

/-- Taking the real part preserves the uniform support-clamped primitive
error bound. -/
theorem highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal_total_error :
    ∃ L₀ : ℕ, ∀ r pArg p0 k L : ℕ, ∀ num den : ℤ,
      L₀ ≤ L →
      0 < den →
      8 ≤ p0 + k + 2 →
      1 ≤ r → r ≤ pArg →
      r ≤ p0 + k + 2 →
      2 * pArg ≤ p0 + k + 2 →
      (4 : ℝ) ^ (2 * pArg) *
          (2 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ (p0 + k + 2) / (2 : ℝ) ^ pArg →
      8 ≤ Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) →
      bumpMassFourierGridError r pArg (p0 + k + 2) ≤ 1 / 8 →
      2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2) →
      16 * (L : ℝ) ≤ 2 ^ (k + 1) →
      20 * (L : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤ 1 →
      5 ≤ p0 + k →
      highBandEtaSpectralAliasCutoff ≤
        2 ^ (r + 1) - (L + 1) →
      L + 1 ≤ 2 ^ (r + 1) →
      |highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
          r pArg p0 k L num den -
        highBandEtaPrimitive ((num : ℝ) / (den : ℝ))| ≤
        highBandEtaSpectralPrimitiveFixedPointErrorBound
          r pArg p0 k L +
          2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
            (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
  obtain ⟨L₀, hcomplex⟩ :=
    highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped_total_error
  refine ⟨L₀, ?_⟩
  intro r pArg p0 k L num den hL hden hq hr hrArg hrq hqp
    hbudget hA hsmall hsize hRangeL hAngleSmallL hp0 hcut hgrid
  have h := hcomplex r pArg p0 k L num den hL hden hq hr hrArg hrq hqp
    hbudget hA hsmall hsize hRangeL hAngleSmallL hp0 hcut hgrid
  have hre :
      (val (p0 + k + 2)
          (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
            r pArg p0 k L num den) -
        (highBandEtaPrimitive ((num : ℝ) / (den : ℝ)) : ℂ)).re =
      highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
          r pArg p0 k L num den -
        highBandEtaPrimitive ((num : ℝ) / (den : ℝ)) := by
    simp [highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal]
  calc
    |highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
        r pArg p0 k L num den -
      highBandEtaPrimitive ((num : ℝ) / (den : ℝ))|
      = |(val (p0 + k + 2)
            (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
              r pArg p0 k L num den) -
          (highBandEtaPrimitive
            ((num : ℝ) / (den : ℝ)) : ℂ)).re| := by rw [hre]
    _ ≤ ‖val (p0 + k + 2)
          (highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
            r pArg p0 k L num den) -
          (highBandEtaPrimitive
            ((num : ℝ) / (den : ℝ)) : ℂ)‖ :=
      Complex.abs_re_le_norm _
    _ ≤ highBandEtaSpectralPrimitiveFixedPointErrorBound
          r pArg p0 k L +
        2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
          (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := h



end ThreeTen
end DirichletDivisor
