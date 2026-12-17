module

public import DirichletDivisor.FrequencyLocalized.MordellContour

@[expose] public section

set_option linter.style.whitespace false

/-!
# Half-line splitting and the geometric expansion of `1/cosh`

First step of the Kuznetsov Proposition 3 evaluator for the Mordell integral.

* `mordellInt σ u = θ (mordellHalf σ u + mordellHalf σ (-u))` (`mordellInt_split`), where
  `mordellHalf σ u = ∫_{y>0} e^{-πσy²-2πuθy}/cosh(πθy)`.
* `1/cosh w = 2 Σ_{l<k} (-1)^l e^{-(2l+1)w} + (-1)^k e^{-2kw}/cosh w` (`inv_cosh_expand`).
* Integrated against the Gaussian, this gives
  `mordellHalf σ u = 2 Σ_{l<k} (-1)^l E(σ, u+(2l+1)/2) + (-1)^k R_k`, with
  `E(σ,v) = ∫_{y>0} e^{-πσy²-2πvθy}` (complex-erfc type) and `‖R_k‖ ≤ ∫_{y>0} ‖e^{...}‖ e^{-2kπ c y}`
  (`mordellHalf_expand`).
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set

/-- The integrand. -/
noncomputable def mordellG (σ u : ℝ) (y : ℝ) : ℂ :=
  mordellNum σ u y / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))

/-- The half-line integral. -/
noncomputable def mordellHalf (σ u : ℝ) : ℂ := ∫ y in Ioi (0 : ℝ), mordellG σ u y

theorem mordellNum_neg (σ u y : ℝ) : mordellNum σ u (-y) = mordellNum σ (-u) y := by
  unfold mordellNum
  congr 1
  push_cast
  ring

theorem mordellG_neg (σ u y : ℝ) : mordellG σ u (-y) = mordellG σ (-u) y := by
  unfold mordellG
  rw [mordellNum_neg]
  congr 1
  push_cast
  rw [mul_neg, Complex.cosh_neg]

theorem mordellInt_split (σ u : ℝ) (hσ : 0 < σ) :
    mordellInt σ u = mordellTheta * (mordellHalf σ u + mordellHalf σ (-u)) := by
  have hint : Integrable (mordellG σ u) := integrable_mordell_integrand σ u hσ
  have h1 : (∫ y, mordellG σ u y) =
      (∫ y in Iic (0 : ℝ), mordellG σ u y) + ∫ y in Ioi (0 : ℝ), mordellG σ u y :=
    (intervalIntegral.integral_Iic_add_Ioi hint.integrableOn hint.integrableOn).symm
  have h2 : (∫ y in Iic (0 : ℝ), mordellG σ u y) = mordellHalf σ (-u) := by
    have := integral_comp_neg_Ioi (0 : ℝ) (mordellG σ u)
    rw [neg_zero] at this
    rw [← this]
    unfold mordellHalf
    refine setIntegral_congr_fun measurableSet_Ioi (fun y _ => ?_)
    exact mordellG_neg σ u y
  unfold mordellInt
  have : (∫ y : ℝ, mordellNum σ u y / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))) =
      ∫ y, mordellG σ u y := rfl
  rw [this, h1, h2, add_comm]
  rfl

/-! ### Geometric expansion -/

theorem inv_cosh_step (w : ℂ) (hc : Complex.cosh w ≠ 0) (k : ℕ) :
    (-1 : ℂ) ^ k * Complex.exp (-(2 * (k : ℂ) * w)) / Complex.cosh w =
      2 * ((-1 : ℂ) ^ k * Complex.exp (-((2 * (k : ℂ) + 1) * w))) +
        (-1 : ℂ) ^ (k + 1) * Complex.exp (-(2 * ((k : ℂ) + 1) * w)) / Complex.cosh w := by
  set q : ℂ := Complex.exp (-w) with hq
  set c : ℂ := Complex.cosh w with hcdef
  have e1 : Complex.exp (-(2 * (k : ℂ) * w)) = q ^ (2 * k) := by
    rw [hq, ← Complex.exp_nat_mul]; congr 1; push_cast; ring
  have e2 : Complex.exp (-((2 * (k : ℂ) + 1) * w)) = q ^ (2 * k + 1) := by
    rw [hq, ← Complex.exp_nat_mul]; congr 1; push_cast; ring
  have e3 : Complex.exp (-(2 * ((k : ℂ) + 1) * w)) = q ^ (2 * k + 2) := by
    rw [hq, ← Complex.exp_nat_mul]; congr 1; push_cast; ring
  have h1 : Complex.exp w * q = 1 := by
    rw [hq, ← Complex.exp_add, add_neg_cancel, Complex.exp_zero]
  have hqc : 2 * q * c = 1 + q ^ 2 := by
    calc 2 * q * c = q * (2 * c) := by ring
      _ = q * (Complex.exp w + q) := by rw [hcdef, Complex.two_cosh]
      _ = 1 + q ^ 2 := by linear_combination h1
  have hinv : c⁻¹ = 2 * q - q ^ 2 * c⁻¹ := by
    calc c⁻¹ = (2 * q * c - q ^ 2) * c⁻¹ := by
          rw [show 2 * q * c - q ^ 2 = 1 by linear_combination hqc]; ring
      _ = 2 * q * (c * c⁻¹) - q ^ 2 * c⁻¹ := by ring
      _ = 2 * q - q ^ 2 * c⁻¹ := by rw [mul_inv_cancel₀ hc]; ring
  rw [e1, e2, e3]
  simp only [div_eq_mul_inv]
  linear_combination ((-1 : ℂ) ^ k * q ^ (2 * k)) * hinv

theorem inv_cosh_expand (w : ℂ) (hc : Complex.cosh w ≠ 0) (k : ℕ) :
    1 / Complex.cosh w =
      2 * ∑ l ∈ Finset.range k, (-1 : ℂ) ^ l * Complex.exp (-((2 * (l : ℂ) + 1) * w)) +
        (-1 : ℂ) ^ k * Complex.exp (-(2 * (k : ℂ) * w)) / Complex.cosh w := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_range_succ, mul_add]
    have hs := inv_cosh_step w hc k
    push_cast
    linear_combination ih + hs

/-! ### The expansion at the level of integrals -/

/-- Gaussian-exponential half-line integral `E(σ,v) = ∫_{y>0} e^{-πσy²-2πvθy} dy`. -/
noncomputable def mordellE (σ v : ℝ) : ℂ := ∫ y in Ioi (0 : ℝ), mordellNum σ v y

/-- Remainder integrand. -/
noncomputable def mordellRemInt (σ u : ℝ) (k : ℕ) (y : ℝ) : ℂ :=
  (-1 : ℂ) ^ k * mordellNum σ u y *
    Complex.exp (-(2 * (k : ℂ) * ((Real.pi : ℂ) * mordellTheta * (y : ℂ)))) /
      Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))

theorem mordellNum_shift (σ u : ℝ) (l : ℕ) (y : ℝ) :
    mordellNum σ u y *
        Complex.exp (-((2 * (l : ℂ) + 1) * ((Real.pi : ℂ) * mordellTheta * (y : ℂ)))) =
      mordellNum σ (u + (2 * l + 1) / 2) y := by
  unfold mordellNum
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem mordellG_expand (σ u : ℝ) (k : ℕ) (y : ℝ) :
    mordellG σ u y =
      2 * ∑ l ∈ Finset.range k, (-1 : ℂ) ^ l * mordellNum σ (u + (2 * l + 1) / 2) y +
        mordellRemInt σ u k y := by
  unfold mordellG mordellRemInt
  have h := inv_cosh_expand ((Real.pi : ℂ) * mordellTheta * (y : ℂ))
    (cosh_mordell_ne_zero y) k
  have e : mordellNum σ u y / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) =
      mordellNum σ u y * (1 / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))) := by
    rw [mul_one_div]
  have hsum : mordellNum σ u y * ∑ l ∈ Finset.range k, (-1 : ℂ) ^ l *
        Complex.exp (-((2 * (l : ℂ) + 1) * ((Real.pi : ℂ) * mordellTheta * (y : ℂ)))) =
      ∑ l ∈ Finset.range k, (-1 : ℂ) ^ l * mordellNum σ (u + (2 * l + 1) / 2) y := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun l _ => ?_)
    rw [← mordellNum_shift σ u l y]
    ring
  rw [e, h]
  linear_combination 2 * hsum

theorem re_pi_theta_real (y : ℝ) :
    ((Real.pi : ℂ) * mordellTheta * (y : ℂ)).re = Real.pi * mordellC * y := by
  have := re_pi_theta_mul y 0
  simpa using this

theorem norm_mordellRemInt_le (σ u : ℝ) (k : ℕ) (y : ℝ) (hy : 0 ≤ y) :
    ‖mordellRemInt σ u k y‖ ≤ ‖mordellNum σ u y‖ *
      Real.exp (-(2 * (k : ℝ) * (Real.pi * mordellC * y))) := by
  unfold mordellRemInt
  rw [norm_div, norm_mul, norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul,
    Complex.norm_exp]
  have hre : (-(2 * (k : ℂ) * ((Real.pi : ℂ) * mordellTheta * (y : ℂ)))).re =
      -(2 * (k : ℝ) * (Real.pi * mordellC * y)) := by
    have h2 : (2 * (k : ℂ)) = ((2 * (k : ℝ) : ℝ) : ℂ) := by push_cast; ring
    rw [Complex.neg_re, h2, Complex.re_ofReal_mul, re_pi_theta_real]
  rw [hre]
  have h1 : 1 ≤ ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ :=
    one_le_norm_cosh_mordell y
  have h0 : 0 ≤ ‖mordellNum σ u y‖ * Real.exp (-(2 * (k : ℝ) * (Real.pi * mordellC * y))) :=
    by positivity
  calc ‖mordellNum σ u y‖ * Real.exp (-(2 * (k : ℝ) * (Real.pi * mordellC * y))) /
        ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖
      ≤ ‖mordellNum σ u y‖ * Real.exp (-(2 * (k : ℝ) * (Real.pi * mordellC * y))) / 1 :=
        div_le_div_of_nonneg_left h0 one_pos h1
    _ = _ := by rw [div_one]

theorem integrable_mordellRemInt (σ u : ℝ) (hσ : 0 < σ) (k : ℕ) :
    IntegrableOn (mordellRemInt σ u k) (Ioi (0 : ℝ)) := by
  have hn : IntegrableOn (mordellNum σ u) (Ioi (0 : ℝ)) :=
    (integrable_mordellNum σ u hσ).integrableOn
  have hcont : Continuous (mordellRemInt σ u k) := by
    unfold mordellRemInt mordellNum
    refine Continuous.div (by fun_prop) (by fun_prop) (fun y => cosh_mordell_ne_zero y)
  refine Integrable.mono' hn.norm hcont.aestronglyMeasurable ?_
  refine (ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall (fun y hy => ?_))
  have hy0 : 0 ≤ y := le_of_lt hy
  refine (norm_mordellRemInt_le σ u k y hy0).trans ?_
  have : Real.exp (-(2 * (k : ℝ) * (Real.pi * mordellC * y))) ≤ 1 := by
    apply Real.exp_le_one_iff.2
    have := mordellC_pos
    have := Real.pi_pos
    have : 0 ≤ 2 * (k : ℝ) * (Real.pi * mordellC * y) := by positivity
    linarith
  calc ‖mordellNum σ u y‖ * Real.exp (-(2 * (k : ℝ) * (Real.pi * mordellC * y)))
      ≤ ‖mordellNum σ u y‖ * 1 := mul_le_mul_of_nonneg_left this (norm_nonneg _)
    _ = ‖mordellNum σ u y‖ := mul_one _

/-- **Integrated expansion.** -/
theorem mordellHalf_expand (σ u : ℝ) (hσ : 0 < σ) (k : ℕ) :
    mordellHalf σ u =
      2 * ∑ l ∈ Finset.range k, (-1 : ℂ) ^ l * mordellE σ (u + (2 * l + 1) / 2) +
        ∫ y in Ioi (0 : ℝ), mordellRemInt σ u k y := by
  unfold mordellHalf mordellE
  have hfun : ∀ y, mordellG σ u y =
      2 * ∑ l ∈ Finset.range k, (-1 : ℂ) ^ l * mordellNum σ (u + (2 * l + 1) / 2) y +
        mordellRemInt σ u k y := mordellG_expand σ u k
  simp_rw [hfun]
  have hS : ∀ l ∈ Finset.range k, IntegrableOn
      (fun y => (-1 : ℂ) ^ l * mordellNum σ (u + (2 * l + 1) / 2) y) (Ioi (0 : ℝ)) :=
    fun l _ => ((integrable_mordellNum σ _ hσ).integrableOn).const_mul _
  have hsum : IntegrableOn (fun y => 2 * ∑ l ∈ Finset.range k,
      (-1 : ℂ) ^ l * mordellNum σ (u + (2 * l + 1) / 2) y) (Ioi (0 : ℝ)) :=
    (integrable_finsetSum _ hS).const_mul _
  rw [integral_add hsum (integrable_mordellRemInt σ u hσ k), integral_const_mul,
    integral_finsetSum _ hS]
  simp_rw [integral_const_mul]

end ThreeTen
end DirichletDivisor
