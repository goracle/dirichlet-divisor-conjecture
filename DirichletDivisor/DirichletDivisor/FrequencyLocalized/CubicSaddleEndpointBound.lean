module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleEndpointExp

@[expose] public section

set_option linter.style.whitespace false

/-!
# Endpoint main bound (Hiary Lemma 5.5; WP C7)

`‖saddleEndpointInt - ∫_0^{T'} saddleEndpointPoly‖ ≤ tail + Taylor remainder`,
the analogue of `saddle_main_bound` for the closing segment.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem exp_neg_integral_le (b a e : ℝ) (hb : 0 < b) (hae : a ≤ e) :
    (∫ w in a..e, Real.exp (-(b * w))) ≤ Real.exp (-(b * a)) / b := by
  have hd : ∀ w : ℝ, HasDerivAt (fun x : ℝ => -(1 / b) * Real.exp (-(b * x)))
      (Real.exp (-(b * w))) w := by
    intro w
    have h1 : HasDerivAt (fun x : ℝ => -(b * x)) (-(b * 1)) w :=
      ((hasDerivAt_id w).const_mul b).neg
    refine (h1.exp.const_mul (-(1 / b))).congr_deriv ?_
    field_simp
  have hI := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := a) (b := e)
    (fun w _ => hd w)
    ((by fun_prop : Continuous fun w : ℝ => Real.exp (-(b * w))).intervalIntegrable _ _)
  rw [hI]
  have h1 : 0 < Real.exp (-(b * e)) := Real.exp_pos _
  have h2 : -(1 / b) * Real.exp (-(b * e)) - -(1 / b) * Real.exp (-(b * a)) =
      (Real.exp (-(b * a)) - Real.exp (-(b * e))) / b := by
    field_simp
    ring
  rw [h2]
  exact div_le_div_of_nonneg_right (by linarith) hb.le

theorem saddle_endpoint_point_eq (K w : ℝ) :
    ((K : ℂ) - Complex.I * (w : ℂ)) = (⟨K, -w⟩ : ℂ) := by
  apply Complex.ext <;> simp

theorem saddle_endpoint_norm_le (K w : ℝ) (hK : 0 < K) (hw0 : 0 ≤ w) (hwK : w ≤ K) :
    ‖(K : ℂ) - Complex.I * (w : ℂ)‖ ≤ 2 * K := by
  rw [saddle_endpoint_point_eq]
  have hsq : ‖(⟨K, -w⟩ : ℂ)‖ ^ 2 = K ^ 2 + w ^ 2 := by
    rw [Complex.sq_norm, Complex.normSq_mk]
    ring
  have h0 := norm_nonneg (⟨K, -w⟩ : ℂ)
  by_contra hcon
  push Not at hcon
  nlinarith [mul_pos hK hK]

theorem endKappa_re (c β K w : ℝ) : (endKappa c β K w).re = -(2 * Real.pi * c * w ^ 3) := by
  have h : endKappa c β K w =
      ((-(2 * Real.pi * c * w ^ 3) : ℝ) : ℂ) +
        Complex.I * ((2 * Real.pi * (β - 3 * c * K) * w ^ 2 : ℝ) : ℂ) := by
    unfold endKappa
    push_cast
    ring
  rw [h, Complex.add_re, Complex.ofReal_re, Complex.I_mul_re, Complex.ofReal_im, neg_zero,
    add_zero]

theorem endKappa_norm_le (c β K w : ℝ) (hw : 0 ≤ w) (hβ : 0 < β) (hK : 0 < K)
    (hcK : |c| * K ≤ β / 3) :
    ‖endKappa c β K w‖ ≤ 4 * Real.pi * β * w ^ 2 + 2 * Real.pi * |c| * w ^ 3 := by
  have h : endKappa c β K w =
      Complex.I * ((2 * Real.pi * (β - 3 * c * K) * w ^ 2 : ℝ) : ℂ) -
        ((2 * Real.pi * c * w ^ 3 : ℝ) : ℂ) := by
    unfold endKappa
    push_cast
    ring
  rw [h]
  refine (norm_sub_le _ _).trans ?_
  rw [norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Complex.norm_real,
    Real.norm_eq_abs, Real.norm_eq_abs]
  have hb : |β - 3 * c * K| ≤ 2 * β := by
    have h1 : |3 * c * K| ≤ β := by
      rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3), abs_of_pos hK]
      nlinarith
    rw [abs_le]
    constructor <;> linarith [abs_le.mp h1]
  have e1 : |2 * Real.pi * (β - 3 * c * K) * w ^ 2| =
      2 * Real.pi * |β - 3 * c * K| * w ^ 2 := by
    rw [abs_mul, abs_mul, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2),
      abs_of_pos Real.pi_pos, abs_of_nonneg (pow_nonneg hw 2)]
  have e2 : |2 * Real.pi * c * w ^ 3| = 2 * Real.pi * |c| * w ^ 3 := by
    rw [abs_mul, abs_mul, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2),
      abs_of_pos Real.pi_pos, abs_of_nonneg (pow_nonneg hw 3)]
  rw [e1, e2]
  have : 2 * Real.pi * |β - 3 * c * K| * w ^ 2 ≤ 2 * Real.pi * (2 * β) * w ^ 2 := by
    apply mul_le_mul_of_nonneg_right _ (pow_nonneg hw 2)
    exact mul_le_mul_of_nonneg_left hb (by positivity)
  nlinarith

/-- Pointwise modulus bound on the closing segment. -/
theorem saddle_endpoint_pt_le (i : ℕ) (c β K w : ℝ) (hβ : 0 < β) (hK : 0 < K)
    (hcK : |c| * K ≤ β / 3) (hw0 : 0 ≤ w) (hwK : w ≤ K) :
    ‖saddleIntegrand i c β ((K : ℂ) - Complex.I * (w : ℂ))‖ ≤
      (2 * K) ^ i * Real.exp (-(Real.pi * β * K * w)) := by
  rw [saddle_endpoint_factor, norm_mul, norm_mul, norm_mul, norm_pow, endPhase_norm, mul_one,
    Complex.norm_real, Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), Complex.norm_exp,
    endKappa_re]
  have hn := saddle_endpoint_norm_le K w hK hw0 hwK
  have hpow : ‖(K : ℂ) - Complex.I * (w : ℂ)‖ ^ i ≤ (2 * K) ^ i :=
    pow_le_pow_left₀ (norm_nonneg _) hn i
  have hexp : Real.exp (-(endRate c β K * w)) * Real.exp (-(2 * Real.pi * c * w ^ 3)) ≤
      Real.exp (-(Real.pi * β * K * w)) := by
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    unfold endRate
    have hc3 : |c| * K ≤ β / 3 := hcK
    have h1 : -(2 * Real.pi * c * w ^ 3) ≤ 2 * Real.pi * |c| * w ^ 3 := by
      have : -c ≤ |c| := neg_le_abs c
      nlinarith [mul_le_mul_of_nonneg_right this (pow_nonneg hw0 3), Real.pi_pos]
    have h2 : 2 * Real.pi * |c| * w ^ 3 ≤ 2 * Real.pi * (β / 3) * K * w := by
      have hcw : |c| * w ^ 3 ≤ (β / 3) * K * w := by
        have hw2 : w ^ 2 ≤ K ^ 2 := pow_le_pow_left₀ hw0 hwK 2
        have h3 : |c| * w ^ 2 ≤ |c| * K ^ 2 := mul_le_mul_of_nonneg_left hw2 (abs_nonneg c)
        nlinarith [mul_le_mul_of_nonneg_right h3 hw0, mul_le_mul_of_nonneg_right hc3
          (by positivity : (0 : ℝ) ≤ K * w), abs_nonneg c]
      nlinarith [Real.pi_pos]
    have h4 : -(2 * Real.pi * K * (2 * β - 3 * c * K) * w) =
        -(4 * Real.pi * β * K * w) + 6 * Real.pi * c * K ^ 2 * w := by ring
    have h5 : 6 * Real.pi * c * K ^ 2 * w ≤ 2 * Real.pi * β * K * w := by
      have : c * K ≤ β / 3 := le_trans (mul_le_mul_of_nonneg_right (le_abs_self c) hK.le) hcK
      nlinarith [mul_le_mul_of_nonneg_right this (mul_nonneg Real.pi_pos.le (mul_nonneg hK.le hw0))]
    have hpos : 0 ≤ Real.pi * β * K * w :=
      mul_nonneg (mul_nonneg (mul_nonneg Real.pi_pos.le hβ.le) hK.le) hw0
    linarith [h1, h2, h4, h5, hpos]
  have hE := Real.exp_pos (-(endRate c β K * w))
  calc ‖(K : ℂ) - Complex.I * (w : ℂ)‖ ^ i *
        Real.exp (-(endRate c β K * w)) * Real.exp (-(2 * Real.pi * c * w ^ 3))
      ≤ (2 * K) ^ i * (Real.exp (-(endRate c β K * w)) *
          Real.exp (-(2 * Real.pi * c * w ^ 3))) := by
        rw [mul_assoc]
        exact mul_le_mul_of_nonneg_right hpow (by positivity)
    _ ≤ (2 * K) ^ i * Real.exp (-(Real.pi * β * K * w)) :=
        mul_le_mul_of_nonneg_left hexp (by positivity)

end ThreeTen
end DirichletDivisor
