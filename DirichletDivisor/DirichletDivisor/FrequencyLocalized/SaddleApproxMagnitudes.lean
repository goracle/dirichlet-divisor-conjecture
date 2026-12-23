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

and `tol_arith`, the arithmetic turning equal tolerances `τ ≤ 1` into a bound linear in `τ`.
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


/-- The size factor `Q` of the rounded saddle evaluator: total error `≤ τ · Q` for tolerance `τ ≤ 1`. -/
noncomputable def saddleRoundQ (i : ℕ) (c β K : ℝ) (n nE : ℕ) : ℝ :=
  (n : ℝ) * (2 * (((i + 3 * n).factorial : ℕ) : ℝ) + Real.exp (2 * Real.pi * |c|) + 1) +
    (((endPolyP i c β K nE).natDegree + 1 : ℕ) : ℝ) *
      ((((((i + 3 * nE + 1).factorial : ℕ) : ℝ) *
          ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|))) + 1) *
        ((((i + 3 * nE).factorial : ℕ) : ℝ) + 1)) +
    (((endPolyP i c β K nE).natDegree + 1 : ℕ) : ℝ) *
      ((((i + 3 * nE).factorial : ℕ) : ℝ) +
        (((i + 3 * nE + 1).factorial : ℕ) : ℝ) *
          ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)) + 1)

/-- **Rounded saddle evaluator, error `≤ τ·Q`.** Any ingredients within `τ ≤ 1` of the exact ones
give a rounded value within `τ · saddleRoundQ` of `saddleTotalApprox`. -/
theorem saddleApprox_rounded_close (i : ℕ) (c β K : ℝ) (n nE : ℕ)
    (x' y' z' w' : ℕ → ℂ) (ph'c : ℂ) (τ : ℝ)
    (hβ : 0 < β) (hb1 : 1 ≤ 2 * (2 * Real.pi * β)) (hK : 0 ≤ K)
    (hrate : 1 ≤ endRate c β K) (hτ0 : 0 ≤ τ) (hτ1 : τ ≤ 1)
    (hx : ∀ m < n, ‖x' m - saddleMomentCoeff i c m‖ ≤ τ)
    (hy : ∀ m < n, ‖y' m - ((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ)‖ ≤ τ)
    (hz : ∀ p < (endPolyP i c β K nE).natDegree + 1,
      ‖z' p - (endPolyP i c β K nE).coeff p‖ ≤ τ)
    (hw : ∀ p < (endPolyP i c β K nE).natDegree + 1,
      ‖w' p - ((endMomentFull (endRate c β K) p : ℝ) : ℂ)‖ ≤ τ)
    (hp : ‖ph'c - endPhase c β K‖ ≤ τ) :
    ‖saddleApproxRounded ((endPolyP i c β K nE).natDegree + 1) n x' y' z' w' ph'c -
        saddleTotalApprox i c β K n nE‖ ≤ τ * saddleRoundQ i c β K n nE := by
  have hπ := Real.pi_pos
  have hb : 0 < 2 * Real.pi * β := by positivity
  have hdeg := endPolyP_natDegree_le i c β K nE
  have hK1 : 0 ≤ (K + 1) ^ i := pow_nonneg (by linarith) i
  have hC2nn : 0 ≤ (((i + 3 * nE + 1).factorial : ℕ) : ℝ) *
      ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)) :=
    mul_nonneg (Nat.cast_nonneg _) (mul_nonneg hK1 (Real.exp_pos _).le)
  have hrt := saddleApprox_rounding_err i c β K n nE x' y' z' w' ph'c
    (Real.exp (2 * Real.pi * |c|)) (2 * (((i + 3 * n).factorial : ℕ) : ℝ)) τ τ
    ((((i + 3 * nE + 1).factorial : ℕ) : ℝ) *
      ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)))
    ((((i + 3 * nE).factorial : ℕ) : ℝ)) τ τ τ
    (fun m _ => saddleMomentCoeff_norm_le i c m)
    (fun m hm => by
      refine (saddleFullMoment_cast_norm_le _ hb hb1 _).trans ?_
      have : ((i + 3 * m).factorial : ℝ) ≤ ((i + 3 * n).factorial : ℝ) := by
        exact_mod_cast Nat.factorial_le (by omega)
      linarith)
    hx hy
    (fun p hp => endPolyP_coeff_norm_le i c β K nE hK p hp)
    (fun p hp => by
      obtain ⟨h0, _⟩ := endMomentFull_bounds (endRate c β K) hrate p
      rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg h0]
      refine (endMomentFull_bounds (endRate c β K) hrate p).2.trans ?_
      exact_mod_cast Nat.factorial_le (by omega))
    hz hw hp hτ0 hτ0 hτ0 hτ0 hτ0 hC2nn (Nat.cast_nonneg _)
  refine hrt.trans ?_
  unfold saddleRoundQ
  exact tol_arith _ _ τ _ _ _ _ (Nat.cast_nonneg _) (Nat.cast_nonneg _) hτ0 hτ1
    (by positivity) (Real.exp_pos _).le (Nat.cast_nonneg _) hC2nn

/-- Tolerance choice: `τ = min 1 (ε/(Q+1))` satisfies `τ Q ≤ ε` and `1/τ ≤ max 1 ((Q+1)/ε)`. -/
theorem round_tol_choice (Q ε : ℝ) (hQ : 0 ≤ Q) (hε : 0 < ε) :
    ∃ τ : ℝ, 0 < τ ∧ τ ≤ 1 ∧ τ * Q ≤ ε ∧ 1 / τ ≤ max 1 ((Q + 1) / ε) := by
  refine ⟨min 1 (ε / (Q + 1)), lt_min one_pos (by positivity), min_le_left _ _, ?_, ?_⟩
  · have h1 : min 1 (ε / (Q + 1)) ≤ ε / (Q + 1) := min_le_right _ _
    calc min 1 (ε / (Q + 1)) * Q ≤ ε / (Q + 1) * Q := mul_le_mul_of_nonneg_right h1 hQ
      _ ≤ ε / (Q + 1) * (Q + 1) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      _ = ε := by field_simp
  · rcases le_total 1 (ε / (Q + 1)) with h | h
    · rw [min_eq_left h]; simp
    · rw [min_eq_right h, one_div_div]; exact le_max_right _ _

end ThreeTen
end DirichletDivisor
