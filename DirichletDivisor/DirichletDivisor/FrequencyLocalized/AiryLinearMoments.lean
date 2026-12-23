module

public import DirichletDivisor.FrequencyLocalized.AiryWindowTaylor

@[expose] public section

set_option linter.style.whitespace false

/-!
# Linear-phase moments and the explicit unit-piece approximant

`linMomZ z a b k = ∫_a^b t^k exp(z t) dt` (for `z ≠ 0`) by the integration-by-parts recursion.
Combined with `window_taylor` (phase `g = c t³ + η4 t²`, linear remainder `h = η3 t + η0`) this gives
an explicit finite approximant `airyLinApprox` of `∫_a^b airyPhaseTerm` on any window where
`2π|c t³ + η4 t²| ≤ 1`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

noncomputable def linMomZ (z : ℂ) (a b : ℝ) : ℕ → ℂ
  | 0 => (Complex.exp (z * (b : ℂ)) - Complex.exp (z * (a : ℂ))) / z
  | k + 1 => (((b : ℂ) ^ (k + 1) * Complex.exp (z * (b : ℂ)) -
      (a : ℂ) ^ (k + 1) * Complex.exp (z * (a : ℂ))) - ((k + 1 : ℕ) : ℂ) * linMomZ z a b k) / z

theorem linTerm_cont (z : ℂ) (k : ℕ) :
    Continuous fun t : ℝ => (t : ℂ) ^ k * Complex.exp (z * (t : ℂ)) :=
  (Complex.continuous_ofReal.pow k).mul
    (Complex.continuous_exp.comp (continuous_const.mul Complex.continuous_ofReal))

theorem linMomZ_integral (z : ℂ) (hz : z ≠ 0) (a b : ℝ) (k : ℕ) :
    ∫ t in a..b, (t : ℂ) ^ k * Complex.exp (z * (t : ℂ)) = linMomZ z a b k := by
  induction k with
  | zero =>
    have hd : ∀ x ∈ Set.uIcc a b, HasDerivAt (fun t : ℝ => Complex.exp (z * (t : ℂ)) / z)
        ((x : ℂ) ^ 0 * Complex.exp (z * (x : ℂ))) x := by
      intro x _
      have h1 : HasDerivAt (fun w : ℂ => Complex.exp (z * w) / z)
          (Complex.exp (z * (x : ℂ)) * (z * 1) / z) (x : ℂ) :=
        ((hasDerivAt_id (x : ℂ)).const_mul z).cexp.div_const z
      refine (HasDerivAt.comp_ofReal h1).congr_deriv ?_
      rw [pow_zero, one_mul, mul_one]
      field_simp
    have hint : IntervalIntegrable (fun t : ℝ => (t : ℂ) ^ 0 * Complex.exp (z * (t : ℂ)))
        MeasureTheory.volume a b := (linTerm_cont z 0).intervalIntegrable a b
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd hint]
    simp only [linMomZ]
    ring
  | succ k ih =>
    have hd : ∀ x ∈ Set.uIcc a b, HasDerivAt
        (fun t : ℝ => (t : ℂ) ^ (k + 1) * Complex.exp (z * (t : ℂ)))
        (((k + 1 : ℕ) : ℂ) * ((x : ℂ) ^ k * Complex.exp (z * (x : ℂ))) +
          z * ((x : ℂ) ^ (k + 1) * Complex.exp (z * (x : ℂ)))) x := by
      intro x _
      have h1 : HasDerivAt (fun w : ℂ => w ^ (k + 1) * Complex.exp (z * w))
          (((k + 1 : ℕ) : ℂ) * (x : ℂ) ^ (k + 1 - 1) * Complex.exp (z * (x : ℂ)) +
            (x : ℂ) ^ (k + 1) * (Complex.exp (z * (x : ℂ)) * (z * 1))) (x : ℂ) :=
        (hasDerivAt_pow (k + 1) (x : ℂ)).mul (((hasDerivAt_id (x : ℂ)).const_mul z).cexp)
      refine (HasDerivAt.comp_ofReal h1).congr_deriv ?_
      rw [Nat.add_sub_cancel]
      ring
    have hA : IntervalIntegrable (fun t : ℝ => ((k + 1 : ℕ) : ℂ) *
        ((t : ℂ) ^ k * Complex.exp (z * (t : ℂ)))) MeasureTheory.volume a b :=
      (continuous_const.mul (linTerm_cont z k)).intervalIntegrable a b
    have hB : IntervalIntegrable (fun t : ℝ => z *
        ((t : ℂ) ^ (k + 1) * Complex.exp (z * (t : ℂ)))) MeasureTheory.volume a b :=
      (continuous_const.mul (linTerm_cont z (k + 1))).intervalIntegrable a b
    have hF := intervalIntegral.integral_eq_sub_of_hasDerivAt
      (f' := fun t : ℝ => ((k + 1 : ℕ) : ℂ) * ((t : ℂ) ^ k * Complex.exp (z * (t : ℂ))) +
          z * ((t : ℂ) ^ (k + 1) * Complex.exp (z * (t : ℂ)))) hd (hA.add hB)
    beta_reduce at hF
    rw [intervalIntegral.integral_add hA hB, intervalIntegral.integral_const_mul,
      intervalIntegral.integral_const_mul, ih] at hF
    simp only [linMomZ]
    rw [eq_div_iff hz]
    linear_combination hF

noncomputable def airyLinZ (η3 : ℝ) : ℂ := 2 * (Real.pi : ℂ) * Complex.I * (η3 : ℂ)

theorem airyLinZ_ne (η3 : ℝ) (h : η3 ≠ 0) : airyLinZ η3 ≠ 0 := by
  unfold airyLinZ
  have := Real.pi_ne_zero
  simp [this, h, Complex.I_ne_zero]

/-- Moments in both the `η3 ≠ 0` and `η3 = 0` cases. -/
noncomputable def airyLinMom (η3 : ℝ) (a b : ℝ) (k : ℕ) : ℂ :=
  if η3 = 0 then ((b : ℂ) ^ (k + 1) - (a : ℂ) ^ (k + 1)) / ((k + 1 : ℕ) : ℂ)
  else linMomZ (airyLinZ η3) a b k

theorem airyLinMom_integral (η3 a b : ℝ) (k : ℕ) :
    ∫ t in a..b, (t : ℂ) ^ k * Complex.exp (airyLinZ η3 * (t : ℂ)) = airyLinMom η3 a b k := by
  by_cases h : η3 = 0
  · have hz : airyLinZ η3 = 0 := by simp [airyLinZ, h]
    have hd : ∀ x ∈ Set.uIcc a b, HasDerivAt (fun t : ℝ => (t : ℂ) ^ (k + 1) / ((k + 1 : ℕ) : ℂ))
        ((x : ℂ) ^ k * Complex.exp (airyLinZ η3 * (x : ℂ))) x := by
      intro x _
      have h1 : HasDerivAt (fun w : ℂ => w ^ (k + 1) / ((k + 1 : ℕ) : ℂ))
          (((k + 1 : ℕ) : ℂ) * (x : ℂ) ^ (k + 1 - 1) / ((k + 1 : ℕ) : ℂ)) (x : ℂ) :=
        (hasDerivAt_pow (k + 1) (x : ℂ)).div_const _
      refine (HasDerivAt.comp_ofReal h1).congr_deriv ?_
      rw [hz, Nat.add_sub_cancel, zero_mul, Complex.exp_zero, mul_one]
      have : ((k + 1 : ℕ) : ℂ) ≠ 0 := by exact_mod_cast Nat.succ_ne_zero k
      exact mul_div_cancel_left₀ _ this
    have hint : IntervalIntegrable
        (fun t : ℝ => (t : ℂ) ^ k * Complex.exp (airyLinZ η3 * (t : ℂ))) MeasureTheory.volume a b :=
      (linTerm_cont _ k).intervalIntegrable a b
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd hint]
    simp only [airyLinMom, if_pos h]
    ring
  · simp only [airyLinMom, if_neg h]
    exact linMomZ_integral _ (airyLinZ_ne η3 h) a b k

/-- Explicit approximant on a window. -/
noncomputable def airyLinApprox (c η4 η3 η0 a b : ℝ) (j n : ℕ) : ℂ :=
  ∑ m ∈ Finset.range n, ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) *
    ∑ i ∈ Finset.range (m + 1), (m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) *
      (Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
        airyLinMom η3 a b (j + 2 * m + i))

theorem airy_moment_integral (c η4 η3 η0 : ℝ) (a b : ℝ) (j m : ℕ) :
    ∫ y in a..b, (y : ℂ) ^ j * (((c * y ^ 3 + η4 * y ^ 2 : ℝ) : ℂ)) ^ m *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((η3 * y + η0 : ℝ)) : ℂ)) =
      ∑ i ∈ Finset.range (m + 1), (m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) *
        (Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
          airyLinMom η3 a b (j + 2 * m + i)) := by
  have hpt : ∀ y : ℝ, (y : ℂ) ^ j * (((c * y ^ 3 + η4 * y ^ 2 : ℝ) : ℂ)) ^ m *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((η3 * y + η0 : ℝ)) : ℂ)) =
      ∑ i ∈ Finset.range (m + 1),
        ((m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ))) *
        ((y : ℂ) ^ (j + 2 * m + i) * Complex.exp (airyLinZ η3 * (y : ℂ))) := by
    intro y
    have h1 : ((c * y ^ 3 + η4 * y ^ 2 : ℝ) : ℂ) = (y : ℂ) ^ 2 * ((c : ℂ) * y + η4) := by
      push_cast; ring
    have h2 : Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((η3 * y + η0 : ℝ)) : ℂ)) =
        Complex.exp (airyLinZ η3 * (y : ℂ)) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) := by
      rw [← Complex.exp_add]
      congr 1
      unfold airyLinZ
      push_cast
      ring
    rw [h1, h2, mul_pow, add_pow]
    simp only [Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    ring
  calc ∫ y in a..b, (y : ℂ) ^ j * (((c * y ^ 3 + η4 * y ^ 2 : ℝ) : ℂ)) ^ m *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((η3 * y + η0 : ℝ)) : ℂ))
      = ∫ y in a..b, ∑ i ∈ Finset.range (m + 1),
        ((m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ))) *
        ((y : ℂ) ^ (j + 2 * m + i) * Complex.exp (airyLinZ η3 * (y : ℂ))) :=
        intervalIntegral.integral_congr (fun y _ => hpt y)
    _ = ∑ i ∈ Finset.range (m + 1), ∫ y in a..b,
        ((m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ))) *
        ((y : ℂ) ^ (j + 2 * m + i) * Complex.exp (airyLinZ η3 * (y : ℂ))) := by
        have hint : ∀ i ∈ Finset.range (m + 1), IntervalIntegrable
            (fun y : ℝ => ((m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ))) *
              ((y : ℂ) ^ (j + 2 * m + i) * Complex.exp (airyLinZ η3 * (y : ℂ))))
            MeasureTheory.volume a b :=
          fun i _ => (continuous_const.mul (linTerm_cont (airyLinZ η3) (j + 2 * m + i))).intervalIntegrable a b
        exact intervalIntegral.integral_finsetSum hint
    _ = _ := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [intervalIntegral.integral_const_mul, airyLinMom_integral]
        ring

/-- **Unit-piece approximation.** On a window where `2π|c t³ + η4 t²| ≤ 1`, the integral is
approximated by the explicit finite sum `airyLinApprox`. -/
theorem airy_unit_piece (c η4 η3 η0 a b M : ℝ) (j n : ℕ) (hn : 0 < n) (hab : a ≤ b)
    (hM : ∀ y ∈ Set.Icc a b, |y| ≤ M)
    (hz : ∀ y ∈ Set.Icc a b, 2 * Real.pi * |c * y ^ 3 + η4 * y ^ 2| ≤ 1) :
    ‖(∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y) - airyLinApprox c η4 η3 η0 a b j n‖ ≤
      (M ^ j * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) * |b - a| := by
  have hpt : ∀ y : ℝ, airyPhaseTerm c η4 η3 η0 j y = (y : ℂ) ^ j *
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        (((c * y ^ 3 + η4 * y ^ 2 : ℝ) : ℂ) + ((η3 * y + η0 : ℝ) : ℂ))) := by
    intro y
    unfold airyPhaseTerm
    congr 2
    push_cast
    ring
  have hI : ∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y = ∫ y in a..b, (y : ℂ) ^ j *
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        (((c * y ^ 3 + η4 * y ^ 2 : ℝ) : ℂ) + ((η3 * y + η0 : ℝ) : ℂ))) :=
    intervalIntegral.integral_congr (fun y _ => hpt y)
  have hW := window_taylor (fun y : ℝ => (y : ℂ) ^ j) (fun y : ℝ => c * y ^ 3 + η4 * y ^ 2)
    (fun y : ℝ => η3 * y + η0) (Complex.continuous_ofReal.pow j) (by fun_prop) (by fun_prop)
    a b (M ^ j) n hn hab
    (fun y hy => by
      rw [norm_pow, Complex.norm_real, Real.norm_eq_abs]
      exact pow_le_pow_left₀ (abs_nonneg y) (hM y hy) j) hz
  have hsum : ∑ m ∈ Finset.range n, ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) *
      ∫ y in a..b, (y : ℂ) ^ j * (((c * y ^ 3 + η4 * y ^ 2 : ℝ) : ℂ)) ^ m *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((η3 * y + η0 : ℝ)) : ℂ)) =
      airyLinApprox c η4 η3 η0 a b j n := by
    unfold airyLinApprox
    refine Finset.sum_congr rfl (fun m _ => ?_)
    rw [airy_moment_integral c η4 η3 η0 a b j m]
  rw [hI, ← hsum]
  exact hW

end ThreeTen
end DirichletDivisor
