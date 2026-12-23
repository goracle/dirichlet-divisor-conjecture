module

public import DirichletDivisor.FrequencyLocalized.SaddleApproxRounding
public import DirichletDivisor.FrequencyLocalized.CubicSaddleEndpointSum
public import DirichletDivisor.FrequencyLocalized.CubicSaddleMomentSum

@[expose] public section

set_option linter.style.whitespace false

/-!
# Magnitude bounds for the ingredients of `saddleTotalApprox`

Explicit bounds needed to apply `saddleApprox_rounding_err`, in the paper regime
`1 ≤ 2·(2πβ)` (so the Gaussian rate `b = 2πβ ≥ 1/2`) and `1 ≤ endRate`:

* `‖saddleMomentCoeff i c m‖ ≤ exp (2π|c|)`;
* `0 ≤ saddleFullMoment b k ≤ 2·k!`;
* `‖(endPolyP …).coeff p‖ ≤ (i+3nE+1)! · (K+1)^i · exp(2π|β−3cK| + 2π|c|)`;
* `0 ≤ endMomentFull a p ≤ p!`;

and the linear-in-tolerance form `saddleApprox_rounding_err_lin` (all tolerances `= τ ≤ 1`).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem saddleMomentCoeff_norm_le (i : ℕ) (c : ℝ) (m : ℕ) :
    ‖saddleMomentCoeff i c m‖ ≤ Real.exp (2 * Real.pi * |c|) := by
  rw [saddleMomentCoeff_norm]
  exact Real.pow_div_factorial_le_exp _ (by have := Real.pi_pos; positivity) m

theorem saddleFullMoment_bounds (b : ℝ) (hb : 0 < b) (hb1 : 1 ≤ 2 * b) (k : ℕ) :
    0 ≤ saddleFullMoment b k ∧ saddleFullMoment b k ≤ 2 * (k.factorial : ℝ) := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    match k, ih with
    | 0, _ =>
      simp only [saddleFullMoment, Nat.factorial_zero, Nat.cast_one, mul_one]
      refine ⟨by positivity, ?_⟩
      have hπ : Real.pi < 4 := Real.pi_lt_four
      have h1 : Real.pi / b ≤ 16 := by
        rw [div_le_iff₀ hb]; nlinarith
      have h2 : Real.sqrt (Real.pi / b) ≤ 4 := by
        rw [show (4 : ℝ) = Real.sqrt 16 by
          rw [show (16 : ℝ) = 4 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
        exact Real.sqrt_le_sqrt h1
      linarith
    | 1, _ =>
      simp only [saddleFullMoment, Nat.factorial_one, Nat.cast_one, mul_one]
      refine ⟨by positivity, ?_⟩
      rw [div_le_iff₀ (by positivity)]
      nlinarith
    | k + 2, ih =>
      obtain ⟨h0, h1⟩ := ih k (by omega)
      simp only [saddleFullMoment]
      have hk : (0 : ℝ) ≤ (k : ℝ) + 1 := by positivity
      refine ⟨div_nonneg (mul_nonneg hk h0) (by positivity), ?_⟩
      have h2 : ((k : ℝ) + 1) * saddleFullMoment b k / (2 * b) ≤
          ((k : ℝ) + 1) * saddleFullMoment b k :=
        div_le_self (mul_nonneg hk h0) hb1
      have h3 : ((k : ℝ) + 1) * saddleFullMoment b k ≤ ((k : ℝ) + 1) * (2 * (k.factorial : ℝ)) :=
        mul_le_mul_of_nonneg_left h1 hk
      have h4 : (((k + 1).factorial : ℕ) : ℝ) = ((k : ℝ) + 1) * (k.factorial : ℝ) := by
        rw [Nat.factorial_succ]; push_cast; ring
      have h5 : (((k + 1).factorial : ℕ) : ℝ) ≤ (((k + 2).factorial : ℕ) : ℝ) := by
        exact_mod_cast Nat.factorial_le (by omega)
      nlinarith

theorem saddleFullMoment_cast_norm_le (b : ℝ) (hb : 0 < b) (hb1 : 1 ≤ 2 * b) (k : ℕ) :
    ‖((saddleFullMoment b k : ℝ) : ℂ)‖ ≤ 2 * (k.factorial : ℝ) := by
  obtain ⟨h0, h1⟩ := saddleFullMoment_bounds b hb hb1 k
  rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg h0]
  exact h1

theorem endMomentFull_bounds (a : ℝ) (ha : 1 ≤ a) (p : ℕ) :
    0 ≤ endMomentFull a p ∧ endMomentFull a p ≤ (p.factorial : ℝ) := by
  have ha0 : 0 < a := by linarith
  unfold endMomentFull
  refine ⟨by positivity, ?_⟩
  have h1 : (1 : ℝ) ≤ a ^ (p + 1) := one_le_pow₀ ha
  exact div_le_self (Nat.cast_nonneg _) h1

theorem endPolyP_coeff_norm_le (i : ℕ) (c β K : ℝ) (n : ℕ) (hK : 0 ≤ K) (p : ℕ)
    (hp : p < (endPolyP i c β K n).natDegree + 1) :
    ‖(endPolyP i c β K n).coeff p‖ ≤
      (((i + 3 * n + 1).factorial : ℕ) : ℝ) *
        ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)) := by
  refine le_trans ?_ (endPolyP_weighted_sum_closed i c β K n hK)
  have hsingle : ‖(endPolyP i c β K n).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ) ≤
      ∑ q ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
        ‖(endPolyP i c β K n).coeff q‖ * (((q + 1).factorial : ℕ) : ℝ) :=
    Finset.single_le_sum (f := fun q => ‖(endPolyP i c β K n).coeff q‖ *
      (((q + 1).factorial : ℕ) : ℝ)) (fun q _ => mul_nonneg (norm_nonneg _) (Nat.cast_nonneg _))
      (Finset.mem_range.2 hp)
  have hf : (1 : ℝ) ≤ (((p + 1).factorial : ℕ) : ℝ) := by
    exact_mod_cast Nat.one_le_iff_ne_zero.2 (Nat.factorial_ne_zero _)
  calc ‖(endPolyP i c β K n).coeff p‖ ≤ ‖(endPolyP i c β K n).coeff p‖ *
        (((p + 1).factorial : ℕ) : ℝ) := le_mul_of_one_le_right (norm_nonneg _) hf
    _ ≤ _ := hsingle

theorem tol_arith (n d τ B1 C1 B2 C2 : ℝ) (hn : 0 ≤ n) (hd : 0 ≤ d) (hτ0 : 0 ≤ τ) (hτ1 : τ ≤ 1)
    (hB1 : 0 ≤ B1) (hC1 : 0 ≤ C1) (hB2 : 0 ≤ B2) (hC2 : 0 ≤ C2) :
    n * (τ * B1 + (C1 + τ) * τ) + (τ * d * ((C2 + τ) * (B2 + τ)) +
        d * (τ * B2 + (C2 + τ) * τ)) ≤
      τ * (n * (B1 + C1 + 1) + d * ((C2 + 1) * (B2 + 1)) + d * (B2 + C2 + 1)) := by
  have e1 : n * (τ * B1 + (C1 + τ) * τ) = τ * (n * (B1 + C1 + τ)) := by ring
  have e2 : τ * d * ((C2 + τ) * (B2 + τ)) = τ * (d * ((C2 + τ) * (B2 + τ))) := by ring
  have e3 : d * (τ * B2 + (C2 + τ) * τ) = τ * (d * (B2 + C2 + τ)) := by ring
  have h1 : n * (B1 + C1 + τ) ≤ n * (B1 + C1 + 1) :=
    mul_le_mul_of_nonneg_left (by linarith) hn
  have h2 : d * ((C2 + τ) * (B2 + τ)) ≤ d * ((C2 + 1) * (B2 + 1)) := by
    apply mul_le_mul_of_nonneg_left _ hd
    exact mul_le_mul (by linarith) (by linarith) (by linarith) (by linarith)
  have h3 : d * (B2 + C2 + τ) ≤ d * (B2 + C2 + 1) :=
    mul_le_mul_of_nonneg_left (by linarith) hd
  rw [e1, e2, e3]
  have := mul_le_mul_of_nonneg_left (add_le_add (add_le_add h1 h2) h3) hτ0
  linarith

end ThreeTen
end DirichletDivisor
