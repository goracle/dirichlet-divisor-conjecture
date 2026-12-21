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
def highBandEtaSpectralPrimitiveRealFixedPoint
    (r pArg p0 k L : ℕ) (num den : ℤ) : GFx :=
  ⟨(highBandEtaSpectralPrimitiveFiniteSumFixedPointClamped
      r pArg p0 k L num den).re, 0⟩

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
  · simp [val, highBandEtaSpectralPrimitiveRealFixedPoint,
      highBandEtaSpectralPrimitiveFiniteSumFixedPointClampedReal]
  · simp [val, highBandEtaSpectralPrimitiveRealFixedPoint]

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
      simpa [R, hnumcast, hdencast, div_eq_mul_inv,
        mul_assoc, mul_left_comm, mul_comm] using hround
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
    · simp [val, highBandEtaSpectralReciprocalSquareFixedPoint, R]
    · simp [val, highBandEtaSpectralReciprocalSquareFixedPoint, R]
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

end ThreeTen
end DirichletDivisor
