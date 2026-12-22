module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralPrimitiveFixedPoint
public import DirichletDivisor.FrequencyLocalized.HighBandKernelFixedPointSamples

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open GFx

/-- The exact real-part projection of a complex fixed-point primitive
table. Its represented complex value has zero imaginary part. -/
noncomputable def highBandEtaSpectralPrimitiveRealFixedPoint
    (r pArg p0 k L : ℕ) (num den : ℤ) : GFx :=
  ⟨(highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
      r pArg p0 k L num den).re, 0⟩

/-- Real-part projection of the primitive using a shared cached
Machin approximation to π. -/
noncomputable def highBandEtaSpectralPrimitiveRealFixedPointWithPi
    (r pArg p0 k L : ℕ) (piScaled num den : ℤ) : GFx :=
  ⟨(highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPi
      r pArg p0 k L piScaled num den).re, 0⟩

/-- The cached real primitive agrees with the legacy real primitive for
the canonical Machin approximation. -/
theorem highBandEtaSpectralPrimitiveRealFixedPointWithPi_eq
    (r pArg p0 k L : ℕ) (num den : ℤ) :
    highBandEtaSpectralPrimitiveRealFixedPointWithPi
      r pArg p0 k L (piFx p0) num den =
    highBandEtaSpectralPrimitiveRealFixedPoint
      r pArg p0 k L num den := by
  simp [highBandEtaSpectralPrimitiveRealFixedPointWithPi,
    highBandEtaSpectralPrimitiveRealFixedPoint,
    highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPi_eq]

/-- The real-part projection represents the real-valued primitive table
from the previous module exactly. -/
theorem val_highBandEtaSpectralPrimitiveRealFixedPoint
    (r pArg p0 k L : ℕ) (num den : ℤ) :
    val (p0 + k + 2)
        (highBandEtaSpectralPrimitiveRealFixedPoint
          r pArg p0 k L num den) =
      ((highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
        r pArg p0 k L num den : ℝ) : ℂ) := by
  apply Complex.ext
  · simp only [val, highBandEtaSpectralPrimitiveRealFixedPoint,
      highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal,
      Complex.ofReal_re]
  · simp only [val, highBandEtaSpectralPrimitiveRealFixedPoint,
      highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal,
      Complex.ofReal_im, Int.cast_zero, zero_div]

/-- A reciprocal-square table for a positive rational node v=num/den.
It rounds (den/num)^2 directly to the q-bit fixed-point grid. -/
def highBandEtaSpectralReciprocalSquareFixedPoint
    (q : ℕ) (num den : ℤ) : GFx :=
  ⟨rdivG ((2 : ℤ) ^ q * den ^ 2) (num ^ 2), 0⟩

/-- The reciprocal-square table has one half-ulp error. -/
theorem highBandEtaSpectralReciprocalSquareFixedPoint_error
    (q : ℕ) (num den : ℤ) (hnum : 0 < num) :
    ‖val q (highBandEtaSpectralReciprocalSquareFixedPoint
        q num den) -
      ((((den : ℝ) / (num : ℝ)) ^ 2 : ℝ) : ℂ)‖ ≤
        1 / (2 * 2 ^ q) := by
  let R : ℤ := rdivG ((2 : ℤ) ^ q * den ^ 2) (num ^ 2)
  have hnum2 : 0 < num ^ 2 := by positivity
  have hround :=
    rdivG_error ((2 : ℤ) ^ q * den ^ 2) (num ^ 2) hnum2
  have hscale :
      |(R : ℝ) / (2 : ℝ) ^ q -
        (((den : ℝ) / (num : ℝ)) ^ 2)| ≤
        1 / (2 * 2 ^ q) := by
    have hnumcast :
        ((num ^ 2 : ℤ) : ℝ) = (num : ℝ) ^ 2 := by push_cast; ring
    have hdencast :
        ((den ^ 2 : ℤ) : ℝ) = (den : ℝ) ^ 2 := by push_cast; ring
    have hround' :
        |(R : ℝ) -
          (2 : ℝ) ^ q * (((den : ℝ) / (num : ℝ)) ^ 2)| ≤
            1 / 2 := by
      have hn : (num : ℝ) ≠ 0 := by exact_mod_cast hnum.ne'
      have e : (((2 : ℤ) ^ q * den ^ 2 : ℤ) : ℝ) / ((num ^ 2 : ℤ) : ℝ) =
          (2 : ℝ) ^ q * (((den : ℝ) / (num : ℝ)) ^ 2) := by
        push_cast
        field_simp
      rw [e] at hround
      exact hround
    have heq :
        (R : ℝ) / (2 : ℝ) ^ q -
            (((den : ℝ) / (num : ℝ)) ^ 2) =
          ((R : ℝ) -
            (2 : ℝ) ^ q * (((den : ℝ) / (num : ℝ)) ^ 2)) /
            (2 : ℝ) ^ q := by
      field_simp
    rw [heq, abs_div,
      abs_of_pos (by positivity : (0 : ℝ) < 2 ^ q)]
    calc
      |(R : ℝ) -
          (2 : ℝ) ^ q * (((den : ℝ) / (num : ℝ)) ^ 2)| /
          (2 : ℝ) ^ q
        ≤ (1 / 2) / (2 : ℝ) ^ q :=
          div_le_div_of_nonneg_right hround' (by positivity)
      _ = 1 / (2 * 2 ^ q) := by ring
  have hval :
      val q (highBandEtaSpectralReciprocalSquareFixedPoint
          q num den) =
        (((R : ℝ) / (2 : ℝ) ^ q : ℝ) : ℂ) := by
    apply Complex.ext
    · simp only [val, highBandEtaSpectralReciprocalSquareFixedPoint, R,
        Complex.ofReal_re]
    · simp only [val, highBandEtaSpectralReciprocalSquareFixedPoint, R,
        Complex.ofReal_im, Int.cast_zero, zero_div]
  rw [hval, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
  exact hscale

/-- Each exact trapezoid node is positive and has the integer numerator
and denominator certified in HighBandKernelFixedPointSamples. -/
theorem highBandKernelGridNodeNumerator_pos
    (M j : ℕ) (hM : 0 < M) (hj : j < M) :
    0 < highBandKernelGridNodeNumerator M j := by
  by_cases hcut : 2 * j ≤ M
  · simp [highBandKernelGridNodeNumerator, hcut]
    positivity
  · have hjpos : 0 < j := by omega
    simp [highBandKernelGridNodeNumerator, hcut]
    positivity

/-- Common denominator of the real trapezoid node is positive. -/
theorem highBandKernelGridNodeDenominator_pos
    (M : ℕ) (hM : 0 < M) :
    0 < highBandKernelGridNodeDenominator M := by
  simp [highBandKernelGridNodeDenominator]
  omega

/-- Fixed-point spectral approximation to the actual high-band Poisson
weight at trapezoid node j. Both primitive endpoints are exact rationals
with the same denominator as the node. -/
noncomputable def highBandEtaSpectralKernelNodeWeightFixedPoint
    (r pArg p0 k L M j : ℕ) : GFx :=
  let q : ℕ := p0 + k + 2
  let num : ℤ := highBandKernelGridNodeNumerator M j
  let den : ℤ := highBandKernelGridNodeDenominator M
  let upper := highBandEtaSpectralPrimitiveRealFixedPoint
    r pArg p0 k L (6 * num - 5 * den) den
  let lower := highBandEtaSpectralPrimitiveRealFixedPoint
    r pArg p0 k L (3 * num - 5 * den) den
  GFx.mulR q (GFx.sub upper lower)
    (highBandEtaSpectralReciprocalSquareFixedPoint q num den)

/-- Kernel-node weight using one cached Machin π value shared by
both endpoint primitive evaluations. -/
noncomputable def highBandEtaSpectralKernelNodeWeightFixedPointWithPi
    (r pArg p0 k L M j : ℕ) (piScaled : ℤ) : GFx :=
  let q : ℕ := p0 + k + 2
  let num : ℤ := highBandKernelGridNodeNumerator M j
  let den : ℤ := highBandKernelGridNodeDenominator M
  let upper := highBandEtaSpectralPrimitiveRealFixedPointWithPi
    r pArg p0 k L piScaled (6 * num - 5 * den) den
  let lower := highBandEtaSpectralPrimitiveRealFixedPointWithPi
    r pArg p0 k L piScaled (3 * num - 5 * den) den
  GFx.mulR q (GFx.sub upper lower)
    (highBandEtaSpectralReciprocalSquareFixedPoint q num den)

/-- The cached node-weight evaluator agrees with the legacy evaluator
when both receive the same canonical Machin approximation. -/
theorem highBandEtaSpectralKernelNodeWeightFixedPointWithPi_eq
    (r pArg p0 k L M j : ℕ) :
    highBandEtaSpectralKernelNodeWeightFixedPointWithPi
      r pArg p0 k L M j (piFx p0) =
    highBandEtaSpectralKernelNodeWeightFixedPoint
      r pArg p0 k L M j := by
  simp [highBandEtaSpectralKernelNodeWeightFixedPointWithPi,
    highBandEtaSpectralKernelNodeWeightFixedPoint,
    highBandEtaSpectralPrimitiveRealFixedPointWithPi_eq]

/-- Exact value of the real-part fixed-point weight before its final
rounded multiplication. -/
theorem val_highBandEtaSpectralKernelNodeWeightFixedPoint
    (r pArg p0 k L M j : ℕ) :
    val (p0 + k + 2)
        (highBandEtaSpectralKernelNodeWeightFixedPoint
          r pArg p0 k L M j) =
      val (p0 + k + 2)
          (GFx.mulR (p0 + k + 2)
            (GFx.sub
              (highBandEtaSpectralPrimitiveRealFixedPoint
                r pArg p0 k L
                (6 * highBandKernelGridNodeNumerator M j -
                  5 * highBandKernelGridNodeDenominator M)
                (highBandKernelGridNodeDenominator M))
              (highBandEtaSpectralPrimitiveRealFixedPoint
                r pArg p0 k L
                (3 * highBandKernelGridNodeNumerator M j -
                  5 * highBandKernelGridNodeDenominator M)
                (highBandKernelGridNodeDenominator M)))
            (highBandEtaSpectralReciprocalSquareFixedPoint
              (p0 + k + 2)
              (highBandKernelGridNodeNumerator M j)
              (highBandKernelGridNodeDenominator M))) := by
  simp [highBandEtaSpectralKernelNodeWeightFixedPoint]



/-- Arithmetic error from the spectral primitive endpoints and the
fixed-point reciprocal square at one actual trapezoid node. -/
noncomputable def highBandEtaSpectralKernelNodeWeightErrorBound
    (r pArg p0 k L : ℕ) : ℝ :=
  let q : ℕ := p0 + k + 2
  let εP : ℝ :=
    highBandEtaSpectralPrimitiveFixedPointErrorBound r pArg p0 k L +
      2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
        (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹))
  let εR : ℝ := 1 / (2 * 2 ^ q)
  1 / 2 ^ q + 2 * εP * (9 / 4 + εR) + εR

/-- The generated spectral fixed-point table approximates the actual high-
band Poisson weight at every rational trapezoid node. The endpoint table is
clamped, so no extra support hypotheses are needed for 3v-5 or 6v-5. -/
theorem highBandEtaSpectralKernelNodeWeightFixedPoint_error :
    ∃ L₀ : ℕ, ∀ r pArg p0 k L M j : ℕ,
      L₀ ≤ L →
      0 < M → j < M →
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
          (highBandEtaSpectralKernelNodeWeightFixedPoint
            r pArg p0 k L M j) -
        (highBandKernelWeightFromPrimitive
          highBandEtaPrimitive
          (highBandKernelGridNodeCoordinate M j) : ℂ)‖ ≤
        highBandEtaSpectralKernelNodeWeightErrorBound
          r pArg p0 k L := by
  obtain ⟨L₀, hprimitive⟩ :=
    highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal_total_error
  refine ⟨L₀, ?_⟩
  intro r pArg p0 k L M j hL hM hj hq hr hrArg hrq hqp
    hbudget hA hsmall hsize hRangeL hAngleSmallL hp0 hcut hgrid
  let q : ℕ := p0 + k + 2
  let num : ℤ := highBandKernelGridNodeNumerator M j
  let den : ℤ := highBandKernelGridNodeDenominator M
  let v : ℝ := highBandKernelGridNodeCoordinate M j
  let xU : ℝ := ((6 * num - 5 * den : ℤ) : ℝ) / (den : ℝ)
  let xL : ℝ := ((3 * num - 5 * den : ℤ) : ℝ) / (den : ℝ)
  let upper : GFx :=
    highBandEtaSpectralPrimitiveRealFixedPoint
      r pArg p0 k L (6 * num - 5 * den) den
  let lower : GFx :=
    highBandEtaSpectralPrimitiveRealFixedPoint
      r pArg p0 k L (3 * num - 5 * den) den
  let cut : GFx := GFx.sub upper lower
  let recip : GFx :=
    highBandEtaSpectralReciprocalSquareFixedPoint q num den
  let θ : ℝ := highThetaBand v
  let g : ℝ := ((den : ℝ) / (num : ℝ)) ^ 2
  let εP : ℝ :=
    highBandEtaSpectralPrimitiveFixedPointErrorBound r pArg p0 k L +
      2 ^ 17 * Real.exp (-Real.sqrt (L : ℝ)) *
        (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹))
  let εR : ℝ := 1 / (2 * 2 ^ q)
  have hnum : 0 < num := by
    dsimp [num]
    exact highBandKernelGridNodeNumerator_pos M j hM hj
  have hden : 0 < den := by
    dsimp [den]
    exact highBandKernelGridNodeDenominator_pos M hM
  have hdenR : 0 < (den : ℝ) := by exact_mod_cast hden
  have hnumR : 0 < (num : ℝ) := by exact_mod_cast hnum
  have hvMem := highBandKernelGridNodeCoordinate_mem M j
  have hvLo : 2 / 3 ≤ v := by simpa [v] using hvMem.1
  have hvHi : v ≤ 2 := by simpa [v] using hvMem.2
  have hvPos : 0 < v := lt_of_lt_of_le (by norm_num) hvLo
  have hvNode : v = (num : ℝ) / (den : ℝ) := by
    simpa [v, num, den] using
      highBandKernelGridNodeCoordinate_eq_rational M j hM hj
  have hxU : xU = 6 * v - 5 := by
    dsimp [xU]
    rw [hvNode]
    push_cast
    field_simp [ne_of_gt hdenR]
    <;> ring
  have hxL : xL = 3 * v - 5 := by
    dsimp [xL]
    rw [hvNode]
    push_cast
    field_simp [ne_of_gt hdenR]
    <;> ring
  have hupper :=
    hprimitive r pArg p0 k L (6 * num - 5 * den) den
      hL hden hq hr hrArg hrq hqp hbudget hA hsmall hsize
      hRangeL hAngleSmallL hp0 hcut hgrid
  have hlower :=
    hprimitive r pArg p0 k L (3 * num - 5 * den) den
      hL hden hq hr hrArg hrq hqp hbudget hA hsmall hsize
      hRangeL hAngleSmallL hp0 hcut hgrid
  have hPupper :
      |highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
          r pArg p0 k L (6 * num - 5 * den) den -
        highBandEtaPrimitive xU| ≤ εP := by
    simpa [εP, xU] using hupper
  have hPlower :
      |highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
          r pArg p0 k L (3 * num - 5 * den) den -
        highBandEtaPrimitive xL| ≤ εP := by
    simpa [εP, xL] using hlower
  have htheta :
      θ = highBandEtaPrimitive xU -
        highBandEtaPrimitive xL := by
    dsimp [θ]
    rw [highThetaBand_eq_etaPrimitive, hxU, hxL]
  have hupperVal :
      val q upper =
        ((highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
          r pArg p0 k L (6 * num - 5 * den) den : ℝ) : ℂ) := by
    dsimp [upper, q]
    exact val_highBandEtaSpectralPrimitiveRealFixedPoint
      r pArg p0 k L (6 * num - 5 * den) den
  have hlowerVal :
      val q lower =
        ((highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
          r pArg p0 k L (3 * num - 5 * den) den : ℝ) : ℂ) := by
    dsimp [lower, q]
    exact val_highBandEtaSpectralPrimitiveRealFixedPoint
      r pArg p0 k L (3 * num - 5 * den) den
  have hcutval :
      val q cut =
        (((highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
              r pArg p0 k L (6 * num - 5 * den) den -
            highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
              r pArg p0 k L (3 * num - 5 * den) den : ℝ)) : ℂ) := by
    dsimp [cut]
    rw [val_sub, hupperVal, hlowerVal, Complex.ofReal_sub]
  have hcutErr : ‖val q cut - (θ : ℂ)‖ ≤ 2 * εP := by
    rw [hcutval, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
    rw [htheta]
    have hdecomp :
        (highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
            r pArg p0 k L (6 * num - 5 * den) den -
          highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
            r pArg p0 k L (3 * num - 5 * den) den) -
          (highBandEtaPrimitive xU -
            highBandEtaPrimitive xL) =
        (highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
            r pArg p0 k L (6 * num - 5 * den) den -
          highBandEtaPrimitive xU) -
        (highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
            r pArg p0 k L (3 * num - 5 * den) den -
          highBandEtaPrimitive xL) := by ring
    rw [hdecomp]
    calc
      |(highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
            r pArg p0 k L (6 * num - 5 * den) den -
          highBandEtaPrimitive xU) -
        (highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
            r pArg p0 k L (3 * num - 5 * den) den -
          highBandEtaPrimitive xL)|
        ≤ |highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
              r pArg p0 k L (6 * num - 5 * den) den -
            highBandEtaPrimitive xU| +
          |highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal
              r pArg p0 k L (3 * num - 5 * den) den -
            highBandEtaPrimitive xL| := abs_sub _ _
      _ ≤ εP + εP := add_le_add hPupper hPlower
      _ = 2 * εP := by ring
  have hthetaRange :=
    GFx.highThetaBand_mem_unit_interval v (le_trans (by norm_num) hvLo)
  have hthetaNorm : ‖(θ : ℂ)‖ ≤ 1 := by
    rw [Complex.norm_real, Real.norm_eq_abs]
    rw [abs_of_nonneg (by dsimp [θ]; exact hthetaRange.1)]
    exact hthetaRange.2
  have hpowEq : v ^ (-2 : ℝ) = g := by
    dsimp [g]
    rw [Real.rpow_neg hvPos.le, Real.rpow_two, hvNode]
    field_simp [ne_of_gt hnumR]
    <;> ring
  have hg0 : 0 ≤ g := by dsimp [g]; positivity
  have hgBound : g ≤ 9 / 4 := by
    rw [← hpowEq]
    calc
      v ^ (-2 : ℝ) ≤ (2 / 3 : ℝ) ^ (-2 : ℝ) :=
        Real.rpow_le_rpow_of_nonpos (by norm_num) hvLo (by norm_num)
      _ = 9 / 4 := by norm_num
  have hrecip :
      ‖val q recip - (g : ℂ)‖ ≤ εR := by
    dsimp [recip, εR, g, q]
    exact highBandEtaSpectralReciprocalSquareFixedPoint_error
      (p0 + k + 2) num den hnum
  have hrecipNorm : ‖val q recip‖ ≤ 9 / 4 + εR := by
    calc
      ‖val q recip‖ = ‖(g : ℂ) + (val q recip - (g : ℂ))‖ := by
        congr 1
        ring
      _ ≤ ‖(g : ℂ)‖ + ‖val q recip - (g : ℂ)‖ :=
        norm_add_le _ _
      _ ≤ 9 / 4 + εR := by
        rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hg0]
        linarith
  have hproduct :
      ‖val q cut * val q recip -
        (θ : ℂ) * (g : ℂ)‖ ≤
        2 * εP * (9 / 4 + εR) + εR := by
    have hdecomp :
        val q cut * val q recip - (θ : ℂ) * (g : ℂ) =
          (val q cut - (θ : ℂ)) * val q recip +
            (θ : ℂ) * (val q recip - (g : ℂ)) := by ring
    rw [hdecomp]
    calc
      ‖(val q cut - (θ : ℂ)) * val q recip +
          (θ : ℂ) * (val q recip - (g : ℂ))‖
        ≤ ‖(val q cut - (θ : ℂ)) * val q recip‖ +
            ‖(θ : ℂ) * (val q recip - (g : ℂ))‖ :=
          norm_add_le _ _
      _ = ‖val q cut - (θ : ℂ)‖ * ‖val q recip‖ +
            ‖(θ : ℂ)‖ * ‖val q recip - (g : ℂ)‖ := by
              rw [norm_mul, norm_mul]
      _ ≤ 2 * εP * (9 / 4 + εR) + εR := by
        have hεP : 0 ≤ εP := by
          have := norm_nonneg (val q cut - (θ : ℂ))
          linarith
        apply add_le_add
        · exact mul_le_mul hcutErr hrecipNorm
            (norm_nonneg _) (by linarith)
        · have h1 := mul_le_mul hthetaNorm hrecip
            (norm_nonneg _) (by norm_num : (0 : ℝ) ≤ 1)
          linarith
  have hrounded :
      ‖val q (GFx.mulR q cut recip) -
        val q cut * val q recip‖ ≤ 1 / 2 ^ q :=
    GFx.mulR_error q cut recip
  have htarget :
      highBandKernelWeightFromPrimitive highBandEtaPrimitive v =
        θ * v ^ (-2 : ℝ) := by
    dsimp only [θ]
    unfold highBandKernelWeightFromPrimitive
    rw [← highThetaBand_eq_etaPrimitive]
  change ‖val q (GFx.mulR q cut recip) -
      (highBandKernelWeightFromPrimitive
        highBandEtaPrimitive v : ℂ)‖ ≤ _
  rw [htarget, hpowEq]
  have hcθg : (((θ * g : ℝ)) : ℂ) = (θ : ℂ) * (g : ℂ) :=
    Complex.ofReal_mul _ _
  rw [hcθg]
  calc
    ‖val q (GFx.mulR q cut recip) -
        (θ : ℂ) * (g : ℂ)‖
      ≤ ‖val q (GFx.mulR q cut recip) -
            val q cut * val q recip‖ +
          ‖val q cut * val q recip -
            (θ : ℂ) * (g : ℂ)‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q +
        (2 * εP * (9 / 4 + εR) + εR) :=
      add_le_add hrounded hproduct
    _ = highBandEtaSpectralKernelNodeWeightErrorBound
        r pArg p0 k L := by
      simp [highBandEtaSpectralKernelNodeWeightErrorBound, εP, εR, q]
      ring



/-- Fixed-point oscillatory phase at the exact rational trapezoid node.
For dyadic frequency xi = X/2^s, the desired character is the Fourier
character with signed integer mode m = -2X at rational point v/2^s. -/
def highBandEtaSpectralKernelNodePhaseFixedPoint
    (p0 k Lphase s M j X : ℕ) : GFx :=
  let num : ℤ := highBandKernelGridNodeNumerator M j
  let den : ℤ := highBandKernelGridNodeDenominator M
  highBandEtaSpectralRationalPhase p0 k num
    (den * (2 : ℤ) ^ s) (-((2 * X : ℕ) : ℤ))

/-- The generated rational phase approximates the exact trapezoid-node
phase, with a uniform bound controlled by the largest retained mode. -/
theorem highBandEtaSpectralKernelNodePhaseFixedPoint_error
    (p0 k Lphase s M j X : ℕ)
    (hM : 0 < M) (hj : j < M) (hs : 1 ≤ s)
    (hRangeL : 16 * (Lphase : ℝ) ≤ 2 ^ (k + 1))
    (hAngleSmallL :
      20 * (Lphase : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k)
    (hmode : 2 * X ≤ Lphase) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralKernelNodePhaseFixedPoint
          p0 k Lphase s M j X) -
      highBandKernelGridNodePhase M j
        ((X : ℝ) / 2 ^ s)‖ ≤
      highBandEtaSpectralPrimitivePhaseErrorBound p0 k Lphase := by
  let num : ℤ := highBandKernelGridNodeNumerator M j
  let den : ℤ := highBandKernelGridNodeDenominator M
  let den' : ℤ := den * (2 : ℤ) ^ s
  let v : ℝ := highBandKernelGridNodeCoordinate M j
  let x : ℝ := (num : ℝ) / (den' : ℝ)
  let m : ℤ := -((2 * X : ℕ) : ℤ)
  have hden : 0 < den := by
    dsimp [den]
    exact highBandKernelGridNodeDenominator_pos M hM
  have hden' : 0 < den' := by
    dsimp [den']
    positivity
  have hvMem := highBandKernelGridNodeCoordinate_mem M j
  have hvlo : 2 / 3 ≤ v := by simpa [v] using hvMem.1
  have hvhi : v ≤ 2 := by simpa [v] using hvMem.2
  have hvNode : v = (num : ℝ) / (den : ℝ) := by
    simpa [v, num, den] using
      highBandKernelGridNodeCoordinate_eq_rational M j hM hj
  have hratio : x = v / (2 : ℝ) ^ s := by
    dsimp [x, den']
    rw [hvNode]
    push_cast
    field_simp [ne_of_gt (by exact_mod_cast hden : (0 : ℝ) < (den : ℝ))]
    <;> ring
  have hpowNat : 2 ≤ 2 ^ s := by
    cases s with
    | zero => omega
    | succ t =>
        rw [pow_succ]
        have htpos : 0 < 2 ^ t := by positivity
        omega
  have hpow : (2 : ℝ) ≤ (2 : ℝ) ^ s := by
    exact_mod_cast hpowNat
  have hx : |x| ≤ 1 := by
    rw [hratio, abs_div, abs_of_pos (by positivity : (0 : ℝ) < (2 : ℝ) ^ s)]
    apply (div_le_iff₀ (by positivity : (0 : ℝ) < (2 : ℝ) ^ s)).2
    rw [abs_of_nonneg (le_trans (by norm_num : (0 : ℝ) ≤ 2 / 3) hvlo)]
    linarith [le_trans hvhi hpow]
  have hmBound : |(m : ℝ)| ≤ (Lphase : ℝ) := by
    dsimp [m]
    rw [Int.cast_neg, abs_neg]
    have hcast : ((2 * X : ℕ) : ℝ) ≤ (Lphase : ℝ) := by
      exact_mod_cast hmode
    simpa using hcast
  have hphase :=
    highBandEtaSpectralRationalPhase_circle_error_of_mode_bound
      p0 k Lphase num den' m hden' hx hRangeL
      hAngleSmallL hp0 hmBound
  have hchar :
      AddCircle.fourier (-m) (x : AddCircle highBandEtaPeriod) =
        Complex.exp (Complex.I * (((-Real.pi * (m : ℝ) * x) : ℝ) : ℂ)) := by
    exact highBandEtaSpectralCircleCharacter_eq m x
  have hangle :
      -Real.pi * (m : ℝ) * x =
        2 * Real.pi * ((X : ℝ) / 2 ^ s) * v := by
    rw [hratio]
    dsimp [m]
    push_cast
    ring
  have htarget :
      Complex.exp (Complex.I * (((-Real.pi * (m : ℝ) * x) : ℝ) : ℂ)) =
        highBandKernelGridNodePhase M j ((X : ℝ) / 2 ^ s) := by
    rw [hangle]
    rfl
  have hfixed :
      highBandEtaSpectralKernelNodePhaseFixedPoint
          p0 k Lphase s M j X =
        highBandEtaSpectralRationalPhase p0 k num den' m := by
    simp [highBandEtaSpectralKernelNodePhaseFixedPoint,
      num, den, den', m]
  rw [hfixed]
  first
    | (rw [hchar, htarget] at hphase
       simpa [x, num, den'] using hphase)
    | (have hphase' := hphase
       simp only [x] at hchar
       rw [hchar, htarget] at hphase'
       simpa [x, num, den'] using hphase')



/-- The explicit fixed-point spectral primitive error budget is
nonnegative. -/
theorem highBandEtaSpectralPrimitiveFixedPointErrorBound_nonneg
    (r pArg p0 k L : ℕ) :
    0 ≤ highBandEtaSpectralPrimitiveFixedPointErrorBound
      r pArg p0 k L := by
  let q : ℕ := p0 + k + 2
  let η : ℝ := highBandEtaDyadicFourierError pArg pArg q r
  let χ : ℝ := highBandEtaSpectralPrimitivePhaseErrorBound p0 k L
  have hη : 0 ≤ η := by
    dsimp [η]
    exact highBandEtaDyadicFourierError_nonneg pArg pArg q r
  have hχ : 0 ≤ χ := by
    dsimp [χ, highBandEtaSpectralPrimitivePhaseErrorBound]
    have he :
        0 ≤ (18 * ((q : ℝ) + 4) + 4) / 2 ^ q := by positivity
    exact add_nonneg
      (realExpSquareError_nonneg q _ he k) (by positivity)
  have hcoeff :
      0 ≤ highBandEtaSpectralPrimitiveCoefficientErrorBound
        r pArg p0 k L := by
    dsimp [highBandEtaSpectralPrimitiveCoefficientErrorBound, q]
    positivity
  have hscalar :
      0 ≤ highBandEtaSpectralModeScalarError q L := by
    dsimp [highBandEtaSpectralModeScalarError]
    positivity
  dsimp [highBandEtaSpectralPrimitiveFixedPointErrorBound, q]
  dsimp [highBandEtaSpectralModeScalarError]
  positivity

/-- The total kernel-node weight error budget is nonnegative. -/
theorem highBandEtaSpectralKernelNodeWeightErrorBound_nonneg
    (r pArg p0 k L : ℕ) :
    0 ≤ highBandEtaSpectralKernelNodeWeightErrorBound
      r pArg p0 k L := by
  dsimp [highBandEtaSpectralKernelNodeWeightErrorBound]
  have hP :
      0 ≤ highBandEtaSpectralPrimitiveFixedPointErrorBound
        r pArg p0 k L :=
    highBandEtaSpectralPrimitiveFixedPointErrorBound_nonneg
      r pArg p0 k L
  have hseries :
      0 ≤ (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) :=
    tsum_nonneg (fun j => by positivity)
  positivity

/-- The rational-node phase error budget is nonnegative. -/
theorem highBandEtaSpectralPrimitivePhaseErrorBound_nonneg
    (p0 k L : ℕ) :
    0 ≤ highBandEtaSpectralPrimitivePhaseErrorBound p0 k L := by
  dsimp [highBandEtaSpectralPrimitivePhaseErrorBound]
  have he :
      0 ≤ (18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
        2 ^ (p0 + k + 2) := by positivity
  exact add_nonneg
    (realExpSquareError_nonneg (p0 + k + 2) _ he k) (by positivity)

/-- Tables generated from the spectral primitive for every trapezoid node. -/
noncomputable def highBandEtaSpectralKernelNodeWeights
    (r pArg p0 k L M : ℕ) : ℕ → GFx :=
  fun j => highBandEtaSpectralKernelNodeWeightFixedPoint
    r pArg p0 k L M j

/-- Tables generated from the spectral primitive for every trapezoid node,
with one caller-supplied Machin approximation to π shared by all nodes. -/
noncomputable def highBandEtaSpectralKernelNodeWeightsWithPi
    (r pArg p0 k L M : ℕ) (piScaled : ℤ) : ℕ → GFx :=
  fun j => highBandEtaSpectralKernelNodeWeightFixedPointWithPi
    r pArg p0 k L M j piScaled

/-- The cached node table agrees pointwise with the legacy table when its
shared π argument is the canonical Machin approximation. -/
theorem highBandEtaSpectralKernelNodeWeightsWithPi_eq
    (r pArg p0 k L M : ℕ) :
    highBandEtaSpectralKernelNodeWeightsWithPi
        r pArg p0 k L M (piFx p0) =
      highBandEtaSpectralKernelNodeWeights r pArg p0 k L M := by
  funext j
  exact highBandEtaSpectralKernelNodeWeightFixedPointWithPi_eq
    r pArg p0 k L M j

/-- Tables generated from the rational-node spectral character for every
trapezoid node, at the dyadic frequency X/2^s. -/
noncomputable def highBandEtaSpectralKernelNodePhases
    (p0 k Lphase s M X : ℕ) : ℕ → GFx :=
  fun j => highBandEtaSpectralKernelNodePhaseFixedPoint
    p0 k Lphase s M j X

/-- End-to-end trapezoid certificate using generated spectral primitive
weights and generated rational-node phases. The eventual Fourier-tail
threshold is explicit in the existential cutoff. -/
theorem highBandEtaSpectralKernelTrapezoid_total_error :
    ∃ L₀ : ℕ, ∀ r pArg p0 k L Lphase s M X : ℕ, ∀ U : ℝ,
      L₀ ≤ L →
      8 ≤ p0 + k + 2 →
      0 < M →
      0 ≤ U →
      |(X : ℝ) / 2 ^ s| ≤ U →
      2 * U ≤ (3 / 4 : ℝ) * (M : ℝ) →
      8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)) →
      1 ≤ s →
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
      16 * (Lphase : ℝ) ≤ 2 ^ (k + 1) →
      20 * (Lphase : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1 →
      2 * X ≤ Lphase →
      |highBandKernel ((X : ℝ) / 2 ^ s) -
          highBandKernelFixedPointTrapezoidValue
            (p0 + k + 2) M
            (fun j =>
              highBandKernelFixedPointSample
                (p0 + k + 2)
                (highBandEtaSpectralKernelNodeWeightFixedPoint
                  r pArg p0 k L M j)
                (highBandEtaSpectralKernelNodePhaseFixedPoint
                  p0 k Lphase s M j X))| ≤
        highBandKernelAliasPairSeries
            ((3 / 4 : ℝ) * (M : ℝ)) ((X : ℝ) / 2 ^ s) +
          (4 / 3 : ℝ) *
            (1 / 2 ^ (p0 + k + 2) +
              highBandEtaSpectralKernelNodeWeightErrorBound
                r pArg p0 k L *
                  (1 +
                    highBandEtaSpectralPrimitivePhaseErrorBound
                      p0 k Lphase) +
              (9 / 4) *
                highBandEtaSpectralPrimitivePhaseErrorBound
                  p0 k Lphase) := by
  obtain ⟨L₀, hweightBound⟩ :=
    highBandEtaSpectralKernelNodeWeightFixedPoint_error
  refine ⟨L₀, ?_⟩
  intro r pArg p0 k L Lphase s M X U hL hq hM hU hξ hMU hA hs
    hr hrArg hrq hqp hbudget hAη hsmall hsize hRangeL
    hAngleSmallL hp0 hcut hgrid hRangePhase hAngleSmallPhase hMode
  let q : ℕ := p0 + k + 2
  let εw : ℝ := highBandEtaSpectralKernelNodeWeightErrorBound
    r pArg p0 k L
  let εz : ℝ := highBandEtaSpectralPrimitivePhaseErrorBound
    p0 k Lphase
  have hεw : 0 ≤ εw := by
    dsimp [εw]
    exact highBandEtaSpectralKernelNodeWeightErrorBound_nonneg
      r pArg p0 k L
  have hεz : 0 ≤ εz := by
    dsimp [εz]
    exact highBandEtaSpectralPrimitivePhaseErrorBound_nonneg
      p0 k Lphase
  have hprimitive :
      ∀ x : ℝ,
        |highBandEtaPrimitive x -
          highBandEtaPrimitive x| ≤ 0 := by
    intro x
    simp
  have hweight :
      ∀ j ∈ Finset.range M,
        ‖val q
            (highBandEtaSpectralKernelNodeWeightFixedPoint
              r pArg p0 k L M j) -
          (highBandKernelWeightFromPrimitive
            highBandEtaPrimitive
            (highBandKernelGridNodeCoordinate M j) : ℂ)‖ ≤ εw := by
    intro j hj
    exact hweightBound r pArg p0 k L M j hL hM
      (Finset.mem_range.mp hj) hq
      hr hrArg hrq hqp hbudget hAη hsmall hsize hRangeL
      hAngleSmallL hp0 hcut hgrid
  have hphase :
      ∀ j ∈ Finset.range M,
        ‖val q
            (highBandEtaSpectralKernelNodePhaseFixedPoint
              p0 k Lphase s M j X) -
          highBandKernelGridNodePhase M j
            ((X : ℝ) / 2 ^ s)‖ ≤ εz := by
    intro j hj
    exact highBandEtaSpectralKernelNodePhaseFixedPoint_error
      p0 k Lphase s M j X hM (Finset.mem_range.mp hj) hs
      hRangePhase hAngleSmallPhase hp0 hMode
  have hgridNodes :=
    highBandKernelFixedPointTrapezoid_total_error_of_grid_nodes
      q M hM U ((X : ℝ) / 2 ^ s) hU hξ hMU hA
      highBandEtaPrimitive
      (highBandEtaSpectralKernelNodeWeights r pArg p0 k L M)
      (highBandEtaSpectralKernelNodePhases p0 k Lphase s M X)
      0 εw εz (by norm_num) hεw hεz
      hprimitive
      (by
        intro j hj
        simpa [highBandEtaSpectralKernelNodeWeights, q, εw] using
          hweight j hj)
      (by
        intro j hj
        simpa [highBandEtaSpectralKernelNodePhases, q, εz] using
          hphase j hj)
  simpa [q, εw, εz, highBandEtaSpectralKernelNodeWeights,
    highBandEtaSpectralKernelNodePhases] using hgridNodes


/-! ## Signed dyadic frequencies -/

/-- Rational-node phase for a signed dyadic frequency X/2^s. -/
def highBandEtaSpectralKernelNodePhaseSignedFixedPoint
    (p0 k Lphase s M j : ℕ) (X : ℤ) : GFx :=
  let num : ℤ := highBandKernelGridNodeNumerator M j
  let den : ℤ := highBandKernelGridNodeDenominator M
  highBandEtaSpectralRationalPhase p0 k num
    (den * (2 : ℤ) ^ s) (-(2 * X))

/-- Signed rational-node phase using a caller-supplied cached Machin
approximation to π. -/
def highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi
    (p0 k Lphase s M j : ℕ) (X piScaled : ℤ) : GFx :=
  let num : ℤ := highBandKernelGridNodeNumerator M j
  let den : ℤ := highBandKernelGridNodeDenominator M
  highBandEtaSpectralRationalPhaseWithPi p0 k piScaled num
    (den * (2 : ℤ) ^ s) (-(2 * X))

/-- The cached signed node phase agrees with the legacy evaluator for the
canonical Machin approximation. -/
theorem highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi_eq
    (p0 k Lphase s M j : ℕ) (X : ℤ) :
    highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi
        p0 k Lphase s M j X (piFx p0) =
      highBandEtaSpectralKernelNodePhaseSignedFixedPoint
        p0 k Lphase s M j X := by
  simp [highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi,
    highBandEtaSpectralKernelNodePhaseSignedFixedPoint,
    highBandEtaSpectralRationalPhaseWithPi_eq]

/-- The signed rational-node phase has the same uniform error as the
nonnegative-frequency phase, with the mode range expressed using |X|. -/
theorem highBandEtaSpectralKernelNodePhaseSignedFixedPoint_error
    (p0 k Lphase s M j : ℕ) (X : ℤ)
    (hM : 0 < M) (hj : j < M) (hs : 1 ≤ s)
    (hRangeL : 16 * (Lphase : ℝ) ≤ 2 ^ (k + 1))
    (hAngleSmallL :
      20 * (Lphase : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k)
    (hmode : 2 * |(X : ℝ)| ≤ Lphase) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralKernelNodePhaseSignedFixedPoint
          p0 k Lphase s M j X) -
      highBandKernelGridNodePhase M j
        ((X : ℝ) / 2 ^ s)‖ ≤
      highBandEtaSpectralPrimitivePhaseErrorBound p0 k Lphase := by
  let num : ℤ := highBandKernelGridNodeNumerator M j
  let den : ℤ := highBandKernelGridNodeDenominator M
  let den' : ℤ := den * (2 : ℤ) ^ s
  let v : ℝ := highBandKernelGridNodeCoordinate M j
  let x : ℝ := (num : ℝ) / (den' : ℝ)
  let m : ℤ := -(2 * X)
  have hden : 0 < den := by
    dsimp [den]
    exact highBandKernelGridNodeDenominator_pos M hM
  have hden' : 0 < den' := by
    dsimp [den']
    positivity
  have hvMem := highBandKernelGridNodeCoordinate_mem M j
  have hvlo : 2 / 3 ≤ v := by simpa [v] using hvMem.1
  have hvhi : v ≤ 2 := by simpa [v] using hvMem.2
  have hvNode : v = (num : ℝ) / (den : ℝ) := by
    simpa [v, num, den] using
      highBandKernelGridNodeCoordinate_eq_rational M j hM hj
  have hratio : x = v / (2 : ℝ) ^ s := by
    dsimp [x, den']
    rw [hvNode]
    push_cast
    field_simp [ne_of_gt (by exact_mod_cast hden : (0 : ℝ) < (den : ℝ))]
    <;> ring
  have hpowNat : 2 ≤ 2 ^ s := by
    cases s with
    | zero => omega
    | succ t =>
        rw [pow_succ]
        have htpos : 0 < 2 ^ t := by positivity
        omega
  have hpow : (2 : ℝ) ≤ (2 : ℝ) ^ s := by
    exact_mod_cast hpowNat
  have hx : |x| ≤ 1 := by
    rw [hratio, abs_div, abs_of_pos (by positivity : (0 : ℝ) < (2 : ℝ) ^ s)]
    apply (div_le_iff₀ (by positivity : (0 : ℝ) < (2 : ℝ) ^ s)).2
    rw [abs_of_nonneg (le_trans (by norm_num : (0 : ℝ) ≤ 2 / 3) hvlo)]
    linarith [le_trans hvhi hpow]
  have hmBound : |(m : ℝ)| ≤ (Lphase : ℝ) := by
    have h2 : |(m : ℝ)| = 2 * |(X : ℝ)| := by
      dsimp [m]
      push_cast
      rw [abs_neg, abs_mul]
      norm_num
    rw [h2]
    linarith [hmode]
  have hphase :=
    highBandEtaSpectralRationalPhase_circle_error_of_mode_bound
      p0 k Lphase num den' m hden' hx hRangeL
      hAngleSmallL hp0 hmBound
  have hchar :
      AddCircle.fourier (-m) (x : AddCircle highBandEtaPeriod) =
        Complex.exp (Complex.I * (((-Real.pi * (m : ℝ) * x) : ℝ) : ℂ)) := by
    exact highBandEtaSpectralCircleCharacter_eq m x
  have hangle :
      -Real.pi * (m : ℝ) * x =
        2 * Real.pi * ((X : ℝ) / 2 ^ s) * v := by
    rw [hratio]
    dsimp [m]
    push_cast
    ring
  have htarget :
      Complex.exp (Complex.I * (((-Real.pi * (m : ℝ) * x) : ℝ) : ℂ)) =
        highBandKernelGridNodePhase M j ((X : ℝ) / 2 ^ s) := by
    rw [hangle]
    rfl
  have hfixed :
      highBandEtaSpectralKernelNodePhaseSignedFixedPoint
          p0 k Lphase s M j X =
        highBandEtaSpectralRationalPhase p0 k num den' m := by
    simp [highBandEtaSpectralKernelNodePhaseSignedFixedPoint,
      num, den, den', m]
  rw [hfixed]
  first
    | (rw [hchar, htarget] at hphase
       simpa [x, num, den'] using hphase)
    | (have hphase' := hphase
       simp only [x] at hchar
       rw [hchar, htarget] at hphase'
       simpa [x, num, den'] using hphase')

/-- Generated signed-frequency phase table, usable on both sides of the
dyadic frequency origin. -/
noncomputable def highBandEtaSpectralKernelNodePhasesSigned
    (p0 k Lphase s M : ℕ) (X : ℤ) : ℕ → GFx :=
  fun j => highBandEtaSpectralKernelNodePhaseSignedFixedPoint
    p0 k Lphase s M j X

/-- Generated signed-frequency phase table using one shared cached π
approximation. -/
noncomputable def highBandEtaSpectralKernelNodePhasesSignedWithPi
    (p0 k Lphase s M : ℕ) (X piScaled : ℤ) : ℕ → GFx :=
  fun j => highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi
    p0 k Lphase s M j X piScaled

/-- The cached signed phase table is pointwise equal to the legacy table
for the canonical Machin approximation. -/
theorem highBandEtaSpectralKernelNodePhasesSignedWithPi_eq
    (p0 k Lphase s M : ℕ) (X : ℤ) :
    highBandEtaSpectralKernelNodePhasesSignedWithPi
        p0 k Lphase s M X (piFx p0) =
      highBandEtaSpectralKernelNodePhasesSigned
        p0 k Lphase s M X := by
  funext j
  exact highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi_eq
    p0 k Lphase s M j X

/-- The complete fixed-point trapezoid evaluator with one shared cached
Machin approximation to π supplied to every node weight and signed phase. -/
noncomputable def highBandEtaSpectralKernelTrapezoidValueWithPi
    (r pArg p0 k L Lphase s M : ℕ) (X piScaled : ℤ) : ℝ :=
  highBandKernelFixedPointTrapezoidValue
    (p0 + k + 2) M
    (fun j =>
      highBandKernelFixedPointSample
        (p0 + k + 2)
        (highBandEtaSpectralKernelNodeWeightFixedPointWithPi
          r pArg p0 k L M j piScaled)
        (highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi
          p0 k Lphase s M j X piScaled))

/-- Supplying the canonical Machin approximation to the cached trapezoid
evaluator recovers the legacy signed-frequency trapezoid exactly. -/
theorem highBandEtaSpectralKernelTrapezoidValueWithPi_eq
    (r pArg p0 k L Lphase s M : ℕ) (X : ℤ) :
    highBandEtaSpectralKernelTrapezoidValueWithPi
        r pArg p0 k L Lphase s M X (piFx p0) =
      highBandKernelFixedPointTrapezoidValue
        (p0 + k + 2) M
        (fun j =>
          highBandKernelFixedPointSample
            (p0 + k + 2)
            (highBandEtaSpectralKernelNodeWeightFixedPoint
              r pArg p0 k L M j)
            (highBandEtaSpectralKernelNodePhaseSignedFixedPoint
              p0 k Lphase s M j X)) := by
  unfold highBandEtaSpectralKernelTrapezoidValueWithPi
  have htable :
      (fun j =>
        highBandKernelFixedPointSample
          (p0 + k + 2)
          (highBandEtaSpectralKernelNodeWeightFixedPointWithPi
            r pArg p0 k L M j (piFx p0))
          (highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi
            p0 k Lphase s M j X (piFx p0))) =
      (fun j =>
        highBandKernelFixedPointSample
          (p0 + k + 2)
          (highBandEtaSpectralKernelNodeWeightFixedPoint
            r pArg p0 k L M j)
          (highBandEtaSpectralKernelNodePhaseSignedFixedPoint
            p0 k Lphase s M j X)) := by
    funext j
    simp [highBandEtaSpectralKernelNodeWeightFixedPointWithPi_eq,
      highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi_eq]
  rw [htable]

/-- Transport any legacy signed trapezoid error estimate to the
cached evaluator, provided the supplied cache is the canonical Machin
integer. This keeps the analytic estimate independent of the evaluator
calling convention. -/
theorem highBandEtaSpectralKernelTrapezoidValueWithPi_error_of_legacy
    (r pArg p0 k L Lphase s M : ℕ) (X piScaled : ℤ)
    (f : ℝ) (ε : ℝ)
    (hpi : piScaled = piFx p0)
    (hlegacy :
      |f -
        highBandKernelFixedPointTrapezoidValue
          (p0 + k + 2) M
          (fun j =>
            highBandKernelFixedPointSample
              (p0 + k + 2)
              (highBandEtaSpectralKernelNodeWeightFixedPoint
                r pArg p0 k L M j)
              (highBandEtaSpectralKernelNodePhaseSignedFixedPoint
                p0 k Lphase s M j X))| ≤ ε) :
    |f - highBandEtaSpectralKernelTrapezoidValueWithPi
      r pArg p0 k L Lphase s M X piScaled| ≤ ε := by
  rw [hpi, highBandEtaSpectralKernelTrapezoidValueWithPi_eq]
  exact hlegacy

/-- End-to-end trapezoid certificate with the signed-frequency spectral
phase table. -/
theorem highBandEtaSpectralKernelTrapezoidSigned_total_error :
    ∃ L₀ : ℕ, ∀ r pArg p0 k L Lphase s M : ℕ, (X : ℤ) → ∀ U : ℝ,
      L₀ ≤ L →
      8 ≤ p0 + k + 2 →
      0 < M →
      0 ≤ U →
      |(X : ℝ) / 2 ^ s| ≤ U →
      2 * U ≤ (3 / 4 : ℝ) * (M : ℝ) →
      8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)) →
      1 ≤ s →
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
      16 * (Lphase : ℝ) ≤ 2 ^ (k + 1) →
      20 * (Lphase : ℝ) * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1 →
      2 * |(X : ℝ)| ≤ Lphase →
      |highBandKernel ((X : ℝ) / 2 ^ s) -
          highBandKernelFixedPointTrapezoidValue
            (p0 + k + 2) M
            (fun j =>
              highBandKernelFixedPointSample
                (p0 + k + 2)
                (highBandEtaSpectralKernelNodeWeightFixedPoint
                  r pArg p0 k L M j)
                (highBandEtaSpectralKernelNodePhaseSignedFixedPoint
                  p0 k Lphase s M j X))| ≤
        highBandKernelAliasPairSeries
            ((3 / 4 : ℝ) * (M : ℝ)) ((X : ℝ) / 2 ^ s) +
          (4 / 3 : ℝ) *
            (1 / 2 ^ (p0 + k + 2) +
              highBandEtaSpectralKernelNodeWeightErrorBound
                r pArg p0 k L *
                  (1 +
                    highBandEtaSpectralPrimitivePhaseErrorBound
                      p0 k Lphase) +
              (9 / 4) *
                highBandEtaSpectralPrimitivePhaseErrorBound
                  p0 k Lphase) := by
  obtain ⟨L₀, hweightBound⟩ :=
    highBandEtaSpectralKernelNodeWeightFixedPoint_error
  refine ⟨L₀, ?_⟩
  intro r pArg p0 k L Lphase s M X U hL hq hM hU hξ hMU hA hs
    hr hrArg hrq hqp hbudget hAη hsmall hsize hRangeL
    hAngleSmallL hp0 hcut hgrid hRangePhase hAngleSmallPhase hMode
  let q : ℕ := p0 + k + 2
  let εw : ℝ := highBandEtaSpectralKernelNodeWeightErrorBound
    r pArg p0 k L
  let εz : ℝ := highBandEtaSpectralPrimitivePhaseErrorBound
    p0 k Lphase
  have hεw : 0 ≤ εw := by
    dsimp [εw]
    exact highBandEtaSpectralKernelNodeWeightErrorBound_nonneg
      r pArg p0 k L
  have hεz : 0 ≤ εz := by
    dsimp [εz]
    exact highBandEtaSpectralPrimitivePhaseErrorBound_nonneg
      p0 k Lphase
  have hprimitive :
      ∀ x : ℝ,
        |highBandEtaPrimitive x -
          highBandEtaPrimitive x| ≤ 0 := by
    intro x
    simp
  have hweight :
      ∀ j ∈ Finset.range M,
        ‖val q
            (highBandEtaSpectralKernelNodeWeightFixedPoint
              r pArg p0 k L M j) -
          (highBandKernelWeightFromPrimitive
            highBandEtaPrimitive
            (highBandKernelGridNodeCoordinate M j) : ℂ)‖ ≤ εw := by
    intro j hj
    exact hweightBound r pArg p0 k L M j hL hM
      (Finset.mem_range.mp hj) hq
      hr hrArg hrq hqp hbudget hAη hsmall hsize hRangeL
      hAngleSmallL hp0 hcut hgrid
  have hphase :
      ∀ j ∈ Finset.range M,
        ‖val q
            (highBandEtaSpectralKernelNodePhaseSignedFixedPoint
              p0 k Lphase s M j X) -
          highBandKernelGridNodePhase M j
            ((X : ℝ) / 2 ^ s)‖ ≤ εz := by
    intro j hj
    exact highBandEtaSpectralKernelNodePhaseSignedFixedPoint_error
      p0 k Lphase s M j X hM (Finset.mem_range.mp hj) hs
      hRangePhase hAngleSmallPhase hp0 hMode
  have hgridNodes :=
    highBandKernelFixedPointTrapezoid_total_error_of_grid_nodes
      q M hM U ((X : ℝ) / 2 ^ s) hU hξ hMU hA
      highBandEtaPrimitive
      (highBandEtaSpectralKernelNodeWeights r pArg p0 k L M)
      (highBandEtaSpectralKernelNodePhasesSigned p0 k Lphase s M X)
      0 εw εz (by norm_num) hεw hεz
      hprimitive
      (by
        intro j hj
        simpa [highBandEtaSpectralKernelNodeWeights, q, εw] using
          hweight j hj)
      (by
        intro j hj
        simpa [highBandEtaSpectralKernelNodePhasesSigned, q, εz] using
          hphase j hj)
  simpa [q, εw, εz,
    highBandEtaSpectralKernelNodeWeights,
    highBandEtaSpectralKernelNodePhasesSigned] using hgridNodes


/-- Real-part projection of the primitive using both precision-specific
cached Machin values: p0 for rational phases and q for inverse-π scalars. -/
noncomputable def highBandEtaSpectralPrimitiveRealFixedPointWithPis
    (r pArg p0 k L : ℕ) (piScaled piScaledQ num den : ℤ) : GFx :=
  ⟨(highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPis
      r pArg p0 k L piScaled piScaledQ num den).re, 0⟩

/-- The two-cache real primitive agrees with the legacy evaluator at the
canonical Machin values. -/
theorem highBandEtaSpectralPrimitiveRealFixedPointWithPis_eq
    (r pArg p0 k L : ℕ) (num den : ℤ) :
    highBandEtaSpectralPrimitiveRealFixedPointWithPis
      r pArg p0 k L (piFx p0) (piFx (p0 + k + 2)) num den =
    highBandEtaSpectralPrimitiveRealFixedPoint
      r pArg p0 k L num den := by
  simp [highBandEtaSpectralPrimitiveRealFixedPointWithPis,
    highBandEtaSpectralPrimitiveRealFixedPoint,
    highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedWithPis_eq]

/-- Kernel-node weight with both shared π caches. -/
noncomputable def highBandEtaSpectralKernelNodeWeightFixedPointWithPis
    (r pArg p0 k L M j : ℕ) (piScaled piScaledQ : ℤ) : GFx :=
  let q : ℕ := p0 + k + 2
  let num : ℤ := highBandKernelGridNodeNumerator M j
  let den : ℤ := highBandKernelGridNodeDenominator M
  let upper := highBandEtaSpectralPrimitiveRealFixedPointWithPis
    r pArg p0 k L piScaled piScaledQ (6 * num - 5 * den) den
  let lower := highBandEtaSpectralPrimitiveRealFixedPointWithPis
    r pArg p0 k L piScaled piScaledQ (3 * num - 5 * den) den
  GFx.mulR q (GFx.sub upper lower)
    (highBandEtaSpectralReciprocalSquareFixedPoint q num den)

/-- The dual-cache node weight agrees with the legacy node weight for
canonical precision-p0 and precision-q Machin values. -/
theorem highBandEtaSpectralKernelNodeWeightFixedPointWithPis_eq
    (r pArg p0 k L M j : ℕ) :
    highBandEtaSpectralKernelNodeWeightFixedPointWithPis
      r pArg p0 k L M j (piFx p0) (piFx (p0 + k + 2)) =
    highBandEtaSpectralKernelNodeWeightFixedPoint
      r pArg p0 k L M j := by
  simp [highBandEtaSpectralKernelNodeWeightFixedPointWithPis,
    highBandEtaSpectralKernelNodeWeightFixedPoint,
    highBandEtaSpectralPrimitiveRealFixedPointWithPis_eq]

/-- Complete signed trapezoid evaluator with the two cached π values shared
across every node and retained Fourier mode. -/
noncomputable def highBandEtaSpectralKernelTrapezoidValueWithPis
    (r pArg p0 k L Lphase s M : ℕ) (X piScaled piScaledQ : ℤ) : ℝ :=
  highBandKernelFixedPointTrapezoidValue
    (p0 + k + 2) M
    (fun j =>
      highBandKernelFixedPointSample
        (p0 + k + 2)
        (highBandEtaSpectralKernelNodeWeightFixedPointWithPis
          r pArg p0 k L M j piScaled piScaledQ)
        (highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi
          p0 k Lphase s M j X piScaled))

/-- Canonical dual-cache trapezoid is exactly the legacy signed trapezoid. -/
theorem highBandEtaSpectralKernelTrapezoidValueWithPis_eq
    (r pArg p0 k L Lphase s M : ℕ) (X : ℤ) :
    highBandEtaSpectralKernelTrapezoidValueWithPis
        r pArg p0 k L Lphase s M X
        (piFx p0) (piFx (p0 + k + 2)) =
      highBandKernelFixedPointTrapezoidValue
        (p0 + k + 2) M
        (fun j =>
          highBandKernelFixedPointSample
            (p0 + k + 2)
            (highBandEtaSpectralKernelNodeWeightFixedPoint
              r pArg p0 k L M j)
            (highBandEtaSpectralKernelNodePhaseSignedFixedPoint
              p0 k Lphase s M j X)) := by
  unfold highBandEtaSpectralKernelTrapezoidValueWithPis
  have htable :
      (fun j =>
        highBandKernelFixedPointSample
          (p0 + k + 2)
          (highBandEtaSpectralKernelNodeWeightFixedPointWithPis
            r pArg p0 k L M j (piFx p0) (piFx (p0 + k + 2)))
          (highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi
            p0 k Lphase s M j X (piFx p0))) =
      (fun j =>
        highBandKernelFixedPointSample
          (p0 + k + 2)
          (highBandEtaSpectralKernelNodeWeightFixedPoint
            r pArg p0 k L M j)
          (highBandEtaSpectralKernelNodePhaseSignedFixedPoint
            p0 k Lphase s M j X)) := by
    funext j
    simp [highBandEtaSpectralKernelNodeWeightFixedPointWithPis_eq,
      highBandEtaSpectralKernelNodePhaseSignedFixedPointWithPi_eq]
  rw [htable]


/-- Error transfer to the fully cached trapezoid evaluator.  The two cache
equalities are the only extra hypotheses: once the precision-p0 phase cache
and precision-(p0+k+2) inverse-π cache are the canonical Machin values, the
new evaluator is definitionally the legacy one, so every established
analytic trapezoid bound applies unchanged. -/
theorem highBandEtaSpectralKernelTrapezoidValueWithPis_error_of_legacy
    (r pArg p0 k L Lphase s M : ℕ) (X : ℤ)
    (piScaled piScaledQ : ℤ) (ξ ε : ℝ)
    (hpi0 : piScaled = piFx p0)
    (hpiq : piScaledQ = piFx (p0 + k + 2))
    (hlegacy :
      |ξ -
        highBandKernelFixedPointTrapezoidValue
          (p0 + k + 2) M
          (fun j =>
            highBandKernelFixedPointSample
              (p0 + k + 2)
              (highBandEtaSpectralKernelNodeWeightFixedPoint
                r pArg p0 k L M j)
              (highBandEtaSpectralKernelNodePhaseSignedFixedPoint
                p0 k Lphase s M j X))| ≤ ε) :
    |ξ -
      highBandEtaSpectralKernelTrapezoidValueWithPis
        r pArg p0 k L Lphase s M X piScaled piScaledQ| ≤ ε := by
  rw [hpi0, hpiq]
  rw [highBandEtaSpectralKernelTrapezoidValueWithPis_eq]
  exact hlegacy


end ThreeTen
end DirichletDivisor
