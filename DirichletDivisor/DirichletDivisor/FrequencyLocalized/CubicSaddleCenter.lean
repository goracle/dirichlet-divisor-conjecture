module

public import DirichletDivisor.FrequencyLocalized.GaussianContourShift

@[expose] public section

set_option linter.style.whitespace false

/-!
# Saddle-centering of the cubic phase integral (Hiary (5.27), Lemma 5.5 step 6; WP C7)

Lemma 5.5 of Hiary reduces everything to integrals
`(1/Δ^u) ∫_0^Δ y^u e(c y³ + b y² + a y) dy`.
The saddle-point step recentres at a point `y₀` (a zero of `3c y² + 2b y + a`).  This file proves the
exact algebra, valid for every `y₀`:

* `cubicSaddleInt_center`:  
  `∫_{lo}^{hi} y^u e(c y³ + b y² + a y) dy
     = e(P₀) ∑_{i ≤ u} C(u,i) y₀^{u-i} ∫_{lo-y₀}^{hi-y₀} t^i e(P₁ t + q t² + c t³) dt`,
  with `P₀ = c y₀³ + b y₀² + a y₀`, `P₁ = 3c y₀² + 2b y₀ + a`, `q = b + 3c y₀`;
* `cubicSaddleInt_center_saddle`: when `P₁ = 0` the linear term disappears, leaving the
  quadratic-plus-small-cubic phase `e(q t² + c t³)` (a perturbed Gaussian).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- `e(x) = exp(2π i x)` for real `x`. -/
noncomputable def ePh (x : ℝ) : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (x : ℂ))

theorem ePh_add (x y : ℝ) : ePh (x + y) = ePh x * ePh y := by
  unfold ePh
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

/-- The integral `∫_{lo}^{hi} y^u e(c y³ + b y² + a y) dy`. -/
noncomputable def cubicSaddleInt (u : ℕ) (c b a lo hi : ℝ) : ℂ :=
  ∫ y in lo..hi, ((y : ℂ)) ^ u * ePh (c * y ^ 3 + b * y ^ 2 + a * y)

theorem saddle_pointwise (u : ℕ) (c b a y0 t : ℝ) :
    ((y0 + t : ℝ) : ℂ) ^ u * ePh (c * (y0 + t) ^ 3 + b * (y0 + t) ^ 2 + a * (y0 + t)) =
      ePh (c * y0 ^ 3 + b * y0 ^ 2 + a * y0) *
        ∑ i ∈ Finset.range (u + 1),
          ((u.choose i : ℂ) * (y0 : ℂ) ^ (u - i)) *
            ((t : ℂ) ^ i * ePh ((3 * c * y0 ^ 2 + 2 * b * y0 + a) * t +
              (b + 3 * c * y0) * t ^ 2 + c * t ^ 3)) := by
  have hph : c * (y0 + t) ^ 3 + b * (y0 + t) ^ 2 + a * (y0 + t) =
      (c * y0 ^ 3 + b * y0 ^ 2 + a * y0) +
        ((3 * c * y0 ^ 2 + 2 * b * y0 + a) * t + (b + 3 * c * y0) * t ^ 2 + c * t ^ 3) := by
    ring
  have hpow : ((y0 + t : ℝ) : ℂ) ^ u =
      ∑ i ∈ Finset.range (u + 1), (t : ℂ) ^ i * (y0 : ℂ) ^ (u - i) * (u.choose i : ℂ) := by
    rw [Complex.ofReal_add, add_comm (y0 : ℂ), add_pow]
  rw [hph, ePh_add, hpow, Finset.sum_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  ring

theorem cubicSaddleInt_center (u : ℕ) (c b a lo hi y0 : ℝ) :
    cubicSaddleInt u c b a lo hi =
      ePh (c * y0 ^ 3 + b * y0 ^ 2 + a * y0) *
        ∑ i ∈ Finset.range (u + 1),
          ((u.choose i : ℂ) * (y0 : ℂ) ^ (u - i)) *
            ∫ t in (lo - y0)..(hi - y0), (t : ℂ) ^ i *
              ePh ((3 * c * y0 ^ 2 + 2 * b * y0 + a) * t +
                (b + 3 * c * y0) * t ^ 2 + c * t ^ 3) := by
  have h := intervalIntegral.integral_comp_add_left
    (f := fun y : ℝ => ((y : ℂ)) ^ u * ePh (c * y ^ 3 + b * y ^ 2 + a * y))
    (a := lo - y0) (b := hi - y0) y0
  have e1 : y0 + (lo - y0) = lo := by ring
  have e2 : y0 + (hi - y0) = hi := by ring
  rw [e1, e2] at h
  unfold cubicSaddleInt
  rw [← h]
  have hcont : ∀ i : ℕ, Continuous fun t : ℝ => (t : ℂ) ^ i *
      ePh ((3 * c * y0 ^ 2 + 2 * b * y0 + a) * t + (b + 3 * c * y0) * t ^ 2 + c * t ^ 3) := by
    intro i
    unfold ePh
    fun_prop
  calc ∫ t in (lo - y0)..(hi - y0),
        ((y0 + t : ℝ) : ℂ) ^ u * ePh (c * (y0 + t) ^ 3 + b * (y0 + t) ^ 2 + a * (y0 + t))
      = ∫ t in (lo - y0)..(hi - y0), ePh (c * y0 ^ 3 + b * y0 ^ 2 + a * y0) *
          ∑ i ∈ Finset.range (u + 1),
            ((u.choose i : ℂ) * (y0 : ℂ) ^ (u - i)) *
              ((t : ℂ) ^ i * ePh ((3 * c * y0 ^ 2 + 2 * b * y0 + a) * t +
                (b + 3 * c * y0) * t ^ 2 + c * t ^ 3)) := by
        refine intervalIntegral.integral_congr (fun t _ => ?_)
        exact saddle_pointwise u c b a y0 t
    _ = _ := by
        have hint : ∀ i ∈ Finset.range (u + 1), IntervalIntegrable
            (fun t : ℝ => ((u.choose i : ℂ) * (y0 : ℂ) ^ (u - i)) *
              ((t : ℂ) ^ i * ePh ((3 * c * y0 ^ 2 + 2 * b * y0 + a) * t +
                (b + 3 * c * y0) * t ^ 2 + c * t ^ 3))) MeasureTheory.volume
            (lo - y0) (hi - y0) :=
          fun i _ => (continuous_const.mul (hcont i)).intervalIntegrable _ _
        rw [intervalIntegral.integral_const_mul]
        have hfs := by
          first
            | exact intervalIntegral.integral_finsetSum hint
            | exact intervalIntegral.integral_finset_sum hint
        rw [hfs]
        congr 1
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [intervalIntegral.integral_const_mul]

/-- At a saddle point (`P₁ = 0`) the linear term of the recentred phase vanishes. -/
theorem cubicSaddleInt_center_saddle (u : ℕ) (c b a lo hi y0 : ℝ)
    (hs : 3 * c * y0 ^ 2 + 2 * b * y0 + a = 0) :
    cubicSaddleInt u c b a lo hi =
      ePh (c * y0 ^ 3 + b * y0 ^ 2 + a * y0) *
        ∑ i ∈ Finset.range (u + 1),
          ((u.choose i : ℂ) * (y0 : ℂ) ^ (u - i)) *
            ∫ t in (lo - y0)..(hi - y0), (t : ℂ) ^ i *
              ePh ((b + 3 * c * y0) * t ^ 2 + c * t ^ 3) := by
  rw [cubicSaddleInt_center u c b a lo hi y0]
  simp only [hs, zero_mul, zero_add]

end ThreeTen
end DirichletDivisor
