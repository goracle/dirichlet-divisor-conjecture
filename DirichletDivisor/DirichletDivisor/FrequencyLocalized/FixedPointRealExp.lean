module

public import DirichletDivisor.FrequencyLocalized.FixedPointHorner

@[expose] public section

set_option linter.style.whitespace false

/-!
# Certified real exponential in Gaussian fixed point

The same rounded Horner chain used for exp(i t) evaluates exp(t) on the
unit interval: the input is a real fixed-point value rather than a purely
imaginary one. This is the scalar exponential primitive needed for the
positive Gevrey bump exp(-1/(1-u²)).
-/

namespace DirichletDivisor
namespace ThreeTen
namespace GFx

/-- Fixed-point exp(T/2^p) for an integer numerator in the unit range. -/
def expReal (p : ℕ) (T : ℤ) : GFx :=
  horner p ⟨T, 0⟩ (expCoeff p) (p + 4)

/-- The real fixed-point input has the expected complex value. -/
theorem val_realInput (p : ℕ) (T : ℤ) :
    val p ⟨T, 0⟩ = (((T : ℝ) / 2 ^ p : ℝ) : ℂ) := by
  apply Complex.ext
  · simp only [val, Complex.ofReal_re]
  · simp only [val, Complex.ofReal_im, Int.cast_zero, zero_div]

/-- Accuracy of n Horner steps for exp(T/2^p). -/
theorem expReal_error_aux (p n : ℕ) (hn : 0 < n) (T : ℤ)
    (hT : |(T : ℝ)| ≤ 2 ^ p) :
    ‖val p (horner p ⟨T, 0⟩ (expCoeff p) n) -
        Complex.exp ((((T : ℝ) / 2 ^ p : ℝ) : ℂ))‖ ≤
      ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) +
        n * (1 / 2 ^ (p + 1) + 1 / 2 ^ p) := by
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have hval : val p ⟨T, 0⟩ =
      (((T : ℝ) / 2 ^ p : ℝ) : ℂ) := val_realInput p T
  have hx : ‖(((T : ℝ) / 2 ^ p : ℝ) : ℂ)‖ ≤ 1 := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_div, abs_of_pos hD,
      div_le_one hD]
    exact hT
  have hz : ‖val p ⟨T, 0⟩‖ ≤ 1 := by rw [hval]; exact hx
  have hη : ‖val p ⟨T, 0⟩ -
      (((T : ℝ) / 2 ^ p : ℝ) : ℂ)‖ ≤ 0 := by
    rw [hval, sub_self]
    simp
  have h1 := horner_error p ⟨T, 0⟩
    ((((T : ℝ) / 2 ^ p : ℝ) : ℂ)) hz hx 0
    (1 / 2 ^ (p + 1)) 1 hη n (expCoeff p) invFact
    (fun k => expCoeff_error p k)
    (fun k => norm_inv_factorial_le k)
  have h2 := Complex.exp_bound hx hn
  rw [hornerC_invFact] at h1
  have hpow : ‖(((T : ℝ) / 2 ^ p : ℝ) : ℂ)‖ ^ n ≤ 1 :=
    pow_le_one₀ (norm_nonneg _) hx
  have hQ : 0 ≤
      ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) := by
    positivity
  have h3 :
      ‖(((T : ℝ) / 2 ^ p : ℝ) : ℂ)‖ ^ n *
          ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) ≤
        ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) := by
    calc
      _ ≤ 1 *
          ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) :=
        mul_le_mul_of_nonneg_right hpow hQ
      _ = _ := one_mul _
  have h4 := tri3 _ _ _ _ _ h1 (h2.trans h3)
  linarith

/-- Certified real exponential: for |T|≤2^p, expReal p T is within
2(p+4)/2^p of exp(T/2^p). -/
theorem expReal_error (p : ℕ) (T : ℤ)
    (hT : |(T : ℝ)| ≤ 2 ^ p) :
    ‖val p (expReal p T) -
        (Real.exp ((T : ℝ) / 2 ^ p) : ℂ)‖ ≤
      2 * ((p : ℝ) + 4) / 2 ^ p := by
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have hn : 0 < p + 4 := by omega
  have h := expReal_error_aux p (p + 4) hn T hT
  unfold expReal
  rw [Complex.ofReal_exp]
  refine le_trans h ?_
  have h2n : (2 : ℝ) ^ (p + 4) ≤ ((p + 4).factorial : ℝ) := by
    exact_mod_cast two_pow_le_factorial (p + 4) (by omega)
  have hn1 : (1 : ℝ) ≤ ((p + 4 : ℕ) : ℝ) := by
    exact_mod_cast hn
  have hF : (0 : ℝ) < ((p + 4).factorial : ℝ) := by
    exact_mod_cast Nat.factorial_pos _
  have hQ :
      (((p + 4).succ : ℕ) : ℝ) *
          (((p + 4).factorial : ℝ) * ((p + 4 : ℕ) : ℝ))⁻¹ ≤
        1 / (8 * 2 ^ p) := by
    rw [← div_eq_mul_inv, div_le_div_iff₀ (by positivity) (by positivity)]
    have hp : (0 : ℝ) ≤ (p : ℝ) := Nat.cast_nonneg p
    have h1 :
        (((p + 4).succ : ℕ) : ℝ) ≤ 2 * ((p + 4 : ℕ) : ℝ) := by
      push_cast
      linarith
    have h3 : (8 : ℝ) * 2 ^ p = 2 ^ (p + 4) / 2 := by
      rw [pow_add]
      ring
    rw [one_mul, h3]
    have hf0 : (0 : ℝ) ≤ ((p + 4).factorial : ℝ) := hF.le
    nlinarith [mul_le_mul_of_nonneg_right h1 hf0,
      mul_le_mul_of_nonneg_left h2n
        (Nat.cast_nonneg (α := ℝ) (p + 4).succ)]
  have e3 :
      ((p + 4 : ℕ) : ℝ) * (1 / 2 ^ (p + 1) + 1 / 2 ^ p) =
        (3 / 2 * ((p + 4 : ℕ) : ℝ)) / 2 ^ p := by
    rw [pow_succ]
    first | (field_simp; ring) | field_simp
  have e4 : (1 : ℝ) / (8 * 2 ^ p) = (1 / 8) / 2 ^ p := by
    ring
  have e5 :
      2 * ((p : ℝ) + 4) / 2 ^ p =
        (2 * ((p + 4 : ℕ) : ℝ)) / 2 ^ p := by
    push_cast
    ring
  rw [e5]
  calc
    _ ≤ 1 / (8 * 2 ^ p) +
        ((p + 4 : ℕ) : ℝ) *
          (1 / 2 ^ (p + 1) + 1 / 2 ^ p) := by
      exact add_le_add hQ le_rfl
    _ = (1 / 8 + 3 / 2 * ((p + 4 : ℕ) : ℝ)) / 2 ^ p := by
      rw [e3, e4, add_div]
    _ ≤ (2 * ((p + 4 : ℕ) : ℝ)) / 2 ^ p := by
      rw [div_le_div_iff_of_pos_right hD]
      linarith

end GFx
end ThreeTen
end DirichletDivisor
