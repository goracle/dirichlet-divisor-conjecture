import DirichletDivisor.FrequencyLocalized.HighBandBernoulliPartition
import DirichletDivisor.ThreeTen.BernoulliReal
import DirichletDivisor.HigherSplineMain

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- The first higher-spline specialization is exactly the quadratic
Bernoulli remainder sum.  Here the degree-one coefficient stencil has
coefficients `(1,0)` and the normalization is `2!`; this is the
same B₂ object appearing in the reciprocal-square Fourier evaluation. -/
theorem highBand_splineBernS_zero_eq_mod_remainder
    (A N : ℕ) :
    splineBernS 0 1 N A =
      -(1 / 2 : ℚ) *
        ∑ a ∈ Finset.Icc 1 A, (a : ℚ) *
          (Polynomial.bernoulli 2).eval
            ((((N % a : ℕ) : ℚ) / (a : ℚ))) := by
  have hc0 : higherSplineCoeff 1 0 = 1 := by
    norm_num [higherSplineCoeff]
  have hc1 : higherSplineCoeff 1 1 = 0 := by
    norm_num [higherSplineCoeff]
  unfold splineBernS splineDen
  norm_num [Finset.sum_range_succ, higherSplineCoeff]


end ThreeTen
end DirichletDivisor
