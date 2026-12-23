module

public import DirichletDivisor.FrequencyLocalized.CubicQueryCoeffError

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Taylor coefficients by a contracting recurrence (WP C8/C9)

`c_{n,r} = (2πi)^n/n! · coeff_r(Qⁿ)` satisfies the three-term recurrence

  `c_{n+1,r} = ∑_{i=1}^{3} ω_{n,i} c_{n,r-i}`,  `ω_{n,i} = (2πi/(n+1)) δ_i`,  `c_{0,r} = [r = 0]`,

whose coefficients obey `∑_i ‖ω_{n,i}‖ = 2π(|δ₁|+|δ₂|+|δ₃|)/(n+1) ≤ 1/2` on a grid cell.  Hence if a
machine table `g` satisfies the recurrence up to a *local* error `ρ` (the rounding of the three
products and sum, including the error in the stored `ω`'s), the accumulated error is at most
`2ρ` for every `n` — it does not grow with `n`.

* `cubicQueryCoeff_succ`: the exact recurrence;
* `coeffRecurrence_error`: local error `ρ` ⟹ global error `2ρ`;
* `cubicQuery_recurrence_total_error`: the full table-query error with coefficients from `g`.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- The recurrence weight `ω_{n}(δ) = (2πi/(n+1)) δ`. -/
noncomputable def coeffOmega (n : ℕ) (δ : ℝ) : ℂ :=
  (2 * (Real.pi : ℂ) * Complex.I / ((n + 1 : ℕ) : ℂ)) * (δ : ℂ)

/-- One application of the three-term recurrence to the `n`-th coefficient row `g`. -/
noncomputable def coeffStep (n : ℕ) (δ₁ δ₂ δ₃ : ℝ) (g : ℕ → ℂ) (r : ℕ) : ℂ :=
  (if 1 ≤ r then coeffOmega n δ₁ * g (r - 1) else 0) +
  (if 2 ≤ r then coeffOmega n δ₂ * g (r - 2) else 0) +
  (if 3 ≤ r then coeffOmega n δ₃ * g (r - 3) else 0)

theorem norm_two_pi_I : ‖2 * (Real.pi : ℂ) * Complex.I‖ = 2 * Real.pi := by
  first
    | simp
    | (have h := norm_twoPiI_real 1; simpa using h)
    | (simp [norm_mul, abs_of_pos Real.pi_pos])

theorem norm_coeffOmega (n : ℕ) (δ : ℝ) :
    ‖coeffOmega n δ‖ = 2 * Real.pi / ((n : ℝ) + 1) * |δ| := by
  unfold coeffOmega
  rw [norm_mul, norm_div, norm_two_pi_I, Complex.norm_natCast, Complex.norm_real,
    Real.norm_eq_abs]
  push_cast
  ring

theorem coeff_succ_pow (δ₁ δ₂ δ₃ : ℝ) (n r : ℕ) :
    ((cubicOffsetPoly δ₁ δ₂ δ₃) ^ (n + 1)).coeff r =
      (if 1 ≤ r then ((cubicOffsetPoly δ₁ δ₂ δ₃) ^ n).coeff (r - 1) * δ₁ else 0) +
      (if 2 ≤ r then ((cubicOffsetPoly δ₁ δ₂ δ₃) ^ n).coeff (r - 2) * δ₂ else 0) +
      (if 3 ≤ r then ((cubicOffsetPoly δ₁ δ₂ δ₃) ^ n).coeff (r - 3) * δ₃ else 0) := by
  have hQ : cubicOffsetPoly δ₁ δ₂ δ₃ =
      Polynomial.C δ₁ * Polynomial.X ^ 1 + Polynomial.C δ₂ * Polynomial.X ^ 2 +
        Polynomial.C δ₃ * Polynomial.X ^ 3 := by
    unfold cubicOffsetPoly
    rw [pow_one]
  have key : ∀ (P : ℝ[X]) (a : ℝ) (k : ℕ),
      (P * (Polynomial.C a * Polynomial.X ^ k)).coeff r =
        if k ≤ r then P.coeff (r - k) * a else 0 := by
    intro P a k
    rw [← mul_assoc, Polynomial.coeff_mul_X_pow', Polynomial.coeff_mul_C]
    try (split_ifs <;> rfl)
  conv_lhs => rw [pow_succ]
  conv_lhs => rw [hQ]
  rw [mul_add, mul_add, Polynomial.coeff_add, Polynomial.coeff_add, key, key, key]
  rw [← hQ]

theorem cubicQueryCoeff_succ (δ₁ δ₂ δ₃ : ℝ) (n r : ℕ) :
    cubicQueryCoeff δ₁ δ₂ δ₃ (n + 1) r =
      coeffStep n δ₁ δ₂ δ₃ (cubicQueryCoeff δ₁ δ₂ δ₃ n) r := by
  have hn : ((n + 1 : ℕ) : ℂ) ≠ 0 := Nat.cast_ne_zero.2 (Nat.succ_ne_zero n)
  have hfac : (2 * (Real.pi : ℂ) * Complex.I) ^ (n + 1) / ((n + 1).factorial : ℂ) =
      (2 * (Real.pi : ℂ) * Complex.I) ^ n / (n.factorial : ℂ) *
        (2 * (Real.pi : ℂ) * Complex.I / ((n + 1 : ℕ) : ℂ)) := by
    rw [Nat.factorial_succ, pow_succ]
    push_cast
    have : ((n : ℂ) + 1) ≠ 0 := by exact_mod_cast hn
    have hf : (n.factorial : ℂ) ≠ 0 := Nat.cast_ne_zero.2 (Nat.factorial_ne_zero n)
    field_simp
  unfold cubicQueryCoeff coeffStep coeffOmega
  rw [hfac, coeff_succ_pow]
  by_cases h1 : 1 ≤ r <;> by_cases h2 : 2 ≤ r <;> by_cases h3 : 3 ≤ r <;>
    simp [h1, h2, h3] <;> ring

theorem norm_ite_omega_le (n k r : ℕ) (δ : ℝ) (x : ℂ) (B : ℝ) (hx : ‖x‖ ≤ B) (hB : 0 ≤ B) :
    ‖(if k ≤ r then coeffOmega n δ * x else 0)‖ ≤ 2 * Real.pi / ((n : ℝ) + 1) * |δ| * B := by
  split_ifs
  · rw [norm_mul, norm_coeffOmega]
    exact mul_le_mul_of_nonneg_left hx (by positivity)
  · rw [norm_zero]
    positivity

theorem coeffRecurrence_error (δ₁ δ₂ δ₃ : ℝ)
    (hL : 2 * Real.pi * (|δ₁| + |δ₂| + |δ₃|) ≤ 1 / 2)
    (g : ℕ → ℕ → ℂ) (ρ : ℝ) (hρ : 0 ≤ ρ)
    (h0 : ∀ r, g 0 r = if r = 0 then 1 else 0)
    (hstep : ∀ n r, ‖g (n + 1) r - coeffStep n δ₁ δ₂ δ₃ (g n) r‖ ≤ ρ) :
    ∀ n r, ‖g n r - cubicQueryCoeff δ₁ δ₂ δ₃ n r‖ ≤ 2 * ρ := by
  intro n
  induction n with
  | zero =>
    intro r
    have : g 0 r - cubicQueryCoeff δ₁ δ₂ δ₃ 0 r = 0 := by
      rw [h0]
      unfold cubicQueryCoeff
      by_cases hr : r = 0
      · subst hr
        simp
      · simp [hr, Polynomial.coeff_one, Ne.symm hr]
    rw [this, norm_zero]
    positivity
  | succ n ih =>
    intro r
    have hexact := cubicQueryCoeff_succ δ₁ δ₂ δ₃ n r
    have hsplit : g (n + 1) r - cubicQueryCoeff δ₁ δ₂ δ₃ (n + 1) r =
        (g (n + 1) r - coeffStep n δ₁ δ₂ δ₃ (g n) r) +
          (coeffStep n δ₁ δ₂ δ₃ (g n) r -
            coeffStep n δ₁ δ₂ δ₃ (cubicQueryCoeff δ₁ δ₂ δ₃ n) r) := by
      rw [hexact]
      ring
    have hdiff : coeffStep n δ₁ δ₂ δ₃ (g n) r -
        coeffStep n δ₁ δ₂ δ₃ (cubicQueryCoeff δ₁ δ₂ δ₃ n) r =
      (if 1 ≤ r then coeffOmega n δ₁ * (g n (r - 1) - cubicQueryCoeff δ₁ δ₂ δ₃ n (r - 1)) else 0) +
      (if 2 ≤ r then coeffOmega n δ₂ * (g n (r - 2) - cubicQueryCoeff δ₁ δ₂ δ₃ n (r - 2)) else 0) +
      (if 3 ≤ r then coeffOmega n δ₃ * (g n (r - 3) - cubicQueryCoeff δ₁ δ₂ δ₃ n (r - 3)) else 0) := by
      unfold coeffStep
      by_cases h1 : 1 ≤ r <;> by_cases h2 : 2 ≤ r <;> by_cases h3 : 3 ≤ r <;>
        simp [h1, h2, h3] <;> ring
    have hρ2 : 0 ≤ 2 * ρ := by positivity
    have t1 := norm_ite_omega_le n 1 r δ₁ _ (2 * ρ) (ih (r - 1)) hρ2
    have t2 := norm_ite_omega_le n 2 r δ₂ _ (2 * ρ) (ih (r - 2)) hρ2
    have t3 := norm_ite_omega_le n 3 r δ₃ _ (2 * ρ) (ih (r - 3)) hρ2
    have hc : 2 * Real.pi / ((n : ℝ) + 1) * (|δ₁| + |δ₂| + |δ₃|) ≤ 1 / 2 := by
      have hn1 : (1 : ℝ) ≤ (n : ℝ) + 1 := by
        have : (0 : ℝ) ≤ n := Nat.cast_nonneg n
        linarith
      have hle : 2 * Real.pi / ((n : ℝ) + 1) ≤ 2 * Real.pi :=
        div_le_self (by positivity) hn1
      have hL0 : 0 ≤ |δ₁| + |δ₂| + |δ₃| := by positivity
      calc 2 * Real.pi / ((n : ℝ) + 1) * (|δ₁| + |δ₂| + |δ₃|)
          ≤ 2 * Real.pi * (|δ₁| + |δ₂| + |δ₃|) := mul_le_mul_of_nonneg_right hle hL0
        _ ≤ 1 / 2 := hL
    have hsum : ‖coeffStep n δ₁ δ₂ δ₃ (g n) r -
        coeffStep n δ₁ δ₂ δ₃ (cubicQueryCoeff δ₁ δ₂ δ₃ n) r‖ ≤ ρ := by
      rw [hdiff]
      refine (norm_add_le _ _).trans ?_
      have := norm_add_le
        ((if 1 ≤ r then coeffOmega n δ₁ * (g n (r - 1) - cubicQueryCoeff δ₁ δ₂ δ₃ n (r - 1)) else 0) +
        (if 2 ≤ r then coeffOmega n δ₂ * (g n (r - 2) - cubicQueryCoeff δ₁ δ₂ δ₃ n (r - 2)) else 0))
        (if 3 ≤ r then coeffOmega n δ₃ * (g n (r - 3) - cubicQueryCoeff δ₁ δ₂ δ₃ n (r - 3)) else 0)
      have h12 := norm_add_le
        (if 1 ≤ r then coeffOmega n δ₁ * (g n (r - 1) - cubicQueryCoeff δ₁ δ₂ δ₃ n (r - 1)) else 0)
        (if 2 ≤ r then coeffOmega n δ₂ * (g n (r - 2) - cubicQueryCoeff δ₁ δ₂ δ₃ n (r - 2)) else 0)
      have key : 2 * Real.pi / ((n : ℝ) + 1) * |δ₁| * (2 * ρ) +
          2 * Real.pi / ((n : ℝ) + 1) * |δ₂| * (2 * ρ) +
          2 * Real.pi / ((n : ℝ) + 1) * |δ₃| * (2 * ρ) ≤ ρ := by
        have := mul_le_mul_of_nonneg_right hc hρ2
        nlinarith [this]
      linarith [t1, t2, t3, this, h12, key]
    rw [hsplit]
    refine (norm_add_le _ _).trans ?_
    linarith [hstep n r, hsum]

/-- **Total query error with recurrence-computed coefficients.** -/
theorem cubicQuery_recurrence_total_error (N l D : ℕ) (hN : 1 ≤ N) (P₀ : ℝ[X])
    (s δ₁ δ₂ δ₃ : ℝ) (hs : 3 * Real.pi * s ≤ 1 / 2)
    (h1 : |δ₁| * (N : ℝ) ≤ s / 2) (h2 : |δ₂| * (N : ℝ) ^ 2 ≤ s / 2)
    (h3 : |δ₃| * (N : ℝ) ^ 3 ≤ s / 2)
    (T : ℕ → ℂ) (η : ℝ) (hη : 0 ≤ η)
    (hT : ∀ r < 3 * D, ‖T r - polyExpSum N (l + r) P₀‖ ≤ η)
    (g : ℕ → ℕ → ℂ) (ρ : ℝ) (hρ : 0 ≤ ρ)
    (h0 : ∀ r, g 0 r = if r = 0 then 1 else 0)
    (hstep : ∀ n r, ‖g (n + 1) r - coeffStep n δ₁ δ₂ δ₃ (g n) r‖ ≤ ρ) :
    ‖queryFromCoeffs D g T - polyExpSum N l (P₀ + cubicOffsetPoly δ₁ δ₂ δ₃)‖ ≤
      2 * η + 2 * (N : ℝ) ^ (l + 1) * (1 / 2) ^ D +
        2 * ρ * ((N : ℝ) ^ (l + 3 * D + 1) + η) * (3 * (D : ℝ) ^ 2) := by
  have hL : 2 * Real.pi * (|δ₁| + |δ₂| + |δ₃|) ≤ 1 / 2 := by
    have hN' : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
    have hN2 : (1 : ℝ) ≤ (N : ℝ) ^ 2 := by nlinarith
    have hN3 : (1 : ℝ) ≤ (N : ℝ) ^ 3 := by nlinarith
    have a1 : |δ₁| ≤ s / 2 := (le_mul_of_one_le_right (abs_nonneg _) hN').trans h1
    have a2 : |δ₂| ≤ s / 2 := (le_mul_of_one_le_right (abs_nonneg _) hN2).trans h2
    have a3 : |δ₃| ≤ s / 2 := (le_mul_of_one_le_right (abs_nonneg _) hN3).trans h3
    have hle : |δ₁| + |δ₂| + |δ₃| ≤ 3 * s / 2 := by linarith
    calc 2 * Real.pi * (|δ₁| + |δ₂| + |δ₃|) ≤ 2 * Real.pi * (3 * s / 2) :=
          mul_le_mul_of_nonneg_left hle (by positivity)
      _ = 3 * Real.pi * s := by ring
      _ ≤ 1 / 2 := hs
  have hc := coeffRecurrence_error δ₁ δ₂ δ₃ hL g ρ hρ h0 hstep
  exact cubicQuery_coeff_total_error N l D hN P₀ s δ₁ δ₂ δ₃ hs h1 h2 h3 T η hη hT g (2 * ρ)
    (fun n _ r _ => hc n r)

end ThreeTen
end DirichletDivisor
