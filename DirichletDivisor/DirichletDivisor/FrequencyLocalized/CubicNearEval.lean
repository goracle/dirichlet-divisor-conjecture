module

public import DirichletDivisor.FrequencyLocalized.CubicMomentExpand
public import DirichletDivisor.FrequencyLocalized.CubicZeroFreqEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# Near-part evaluator on a short subinterval (Hiary Lemma 5.3, near part; WP C5)

Combines the Taylor error of `CubicNearTaylor`, the binomial expansion of `CubicMomentExpand`, and the
zero-frequency moment evaluator of `CubicZeroFreqEval`:  on `[w, z] ⊂ [x₀ - h, x₀ + h]` the
`F x^l e(t x)`-weighted integral is approximated by a finite combination of evaluator values, with
an explicit error budget (Taylor truncation + sum of the moment-evaluator budgets).
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- **Combination step, abstract moment evaluator.**  Any family `Ev j` approximating the plain
moments `∫ F x^j` to within `Bd j` gives an approximation of the near-part integral. -/
theorem near_integral_eval_error_of_moments (n l T : ℕ) (a b t w z x₀ h R : ℝ) (hwz : w ≤ z)
    (hw : x₀ - h ≤ w) (hz : z ≤ x₀ + h) (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R)
    (hT : 2 * Real.pi * |t| * h / ((T : ℝ) + 1) ≤ 1 / 2)
    (Ev : ℕ → ℂ) (Bd : ℕ → ℝ)
    (hEv : ∀ j : ℕ,
      ‖(∫ x in w..z, quadSumF n a b x * ((x : ℂ) ^ j)) - Ev j‖ ≤ Bd j) :
    ‖(∫ x in w..z, quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        unitPhase (t * x₀) * ∑ r ∈ range T,
          ((2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)) *
            ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℂ) * (-(x₀ : ℂ)) ^ (r - i) *
              Ev (l + i)‖ ≤
      (n : ℝ) * R ^ l * (2 * (2 * Real.pi * |t| * h) ^ T / (T.factorial : ℝ)) * |z - w| +
        ∑ r ∈ range T,
          ‖(2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)‖ *
            ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) * Bd (l + i) := by
  have h1 := near_taylor_integral_error n l T a b t w z x₀ h R hwz hw hz hR hT
  rw [near_taylor_integral_expand_pow] at h1
  have h2 : ‖unitPhase (t * x₀) * ∑ r ∈ range T,
          ((2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)) *
            ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℂ) * (-(x₀ : ℂ)) ^ (r - i) *
              (∫ x in w..z, quadSumF n a b x * ((x : ℂ) ^ (l + i))) -
        unitPhase (t * x₀) * ∑ r ∈ range T,
          ((2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)) *
            ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℂ) * (-(x₀ : ℂ)) ^ (r - i) *
              Ev (l + i)‖ ≤
        ∑ r ∈ range T,
          ‖(2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)‖ *
            ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) * Bd (l + i) := by
    rw [← mul_sub, norm_mul, unitPhase_norm, one_mul, ← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun r _ => ?_)
    rw [← mul_sub, norm_mul]
    refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
    rw [← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    rw [← mul_sub, norm_mul]
    have hnorm : ‖((r.choose i : ℕ) : ℂ) * (-(x₀ : ℂ)) ^ (r - i)‖ =
        ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) := by
      rw [norm_mul, norm_pow, norm_neg, Complex.norm_real, Real.norm_eq_abs]
      simp
    rw [hnorm]
    exact mul_le_mul_of_nonneg_left (hEv (l + i)) (by positivity)
  calc _ = ‖((∫ x in w..z, quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
          unitPhase (t * x₀) * ∑ r ∈ range T,
            ((2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)) *
              ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℂ) * (-(x₀ : ℂ)) ^ (r - i) *
                (∫ x in w..z, quadSumF n a b x * ((x : ℂ) ^ (l + i)))) +
          (unitPhase (t * x₀) * ∑ r ∈ range T,
            ((2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)) *
              ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℂ) * (-(x₀ : ℂ)) ^ (r - i) *
                (∫ x in w..z, quadSumF n a b x * ((x : ℂ) ^ (l + i))) -
          unitPhase (t * x₀) * ∑ r ∈ range T,
            ((2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)) *
              ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℂ) * (-(x₀ : ℂ)) ^ (r - i) *
                Ev (l + i))‖ := by rw [sub_add_sub_cancel]
    _ ≤ _ := (norm_add_le _ _).trans (add_le_add h1 h2)

/-- Zero-frequency moment evaluator value (shorthand). -/
noncomputable def zfEval (K s D e l : ℕ) (a b w z : ℝ) (k₀ : ℂ) (qz₁ qz₂ qw₁ qw₂ : ℤ) : ℂ :=
  ((z : ℂ) ^ (l + 1) - (w : ℂ) ^ (l + 1)) / ((l : ℂ) + 1) +
    unitPhase (a + b) * ∑ i ∈ range (l + 1), farCoeff l i *
      ((z : ℂ) ^ i * unitPhase ((-1 : ℝ) * z) *
          poleEval K s D e (l - i + 1) (((-1 : ℝ)) : ℂ) k₀ qz₁ qz₂ -
        (w : ℂ) ^ i * unitPhase ((-1 : ℝ) * w) *
          poleEval K s D e (l - i + 1) (((-1 : ℝ)) : ℂ) k₀ qw₁ qw₂)

/-- Zero-frequency moment evaluator error budget (shorthand). -/
noncomputable def zfBound (K s D e l : ℕ) (ρ W : ℝ) (a b w z : ℝ) (k₀ : ℂ)
    (qz₁ qz₂ qw₁ qw₂ : ℤ) : ℝ :=
  ∑ i ∈ range (l + 1), ‖farCoeff l i‖ *
    (|z| ^ i * poleBound K s D e (l - i + 1) ρ W (((-1 : ℝ)) : ℂ) k₀
        (a + 2 * b - z) b qz₁ qz₂ +
      |w| ^ i * poleBound K s D e (l - i + 1) ρ W (((-1 : ℝ)) : ℂ) k₀
        (a + 2 * b - w) b qw₁ qw₂)

/-- **Near-part evaluator.**  On `[w, z] ⊂ [x₀ - h, x₀ + h]`, with `n = s + 1` terms. -/
theorem near_integral_eval_error (K s D e l T : ℕ) (hK : 0 < K) (hs : s ≤ K)
    (a b t w z x₀ h R : ℝ) (hwz : w ≤ z)
    (hw : x₀ - h ≤ w) (hz : z ≤ x₀ + h) (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R)
    (hT : 2 * Real.pi * |t| * h / ((T : ℝ) + 1) ≤ 1 / 2)
    (k₀ : ℂ) (hτ : (((-1 : ℝ)) : ℂ) ≠ k₀)
    {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ : ρ < 1)
    (hk : ∀ k < s, ‖((k : ℂ) - k₀) / (((-1 : ℝ) : ℂ) - k₀)‖ ≤ ρ)
    (W : ℝ) (hW0 : 0 ≤ W) (hW : ∀ k < s, ‖1 / (((-1 : ℝ) : ℂ) - (k : ℂ))‖ ≤ W)
    (qz₁ qz₂ qw₁ qw₂ : ℤ) :
    ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        unitPhase (t * x₀) * ∑ r ∈ range T,
          ((2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)) *
            ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℂ) * (-(x₀ : ℂ)) ^ (r - i) *
              zfEval K s D e (l + i) a b w z k₀ qz₁ qz₂ qw₁ qw₂‖ ≤
      ((s + 1 : ℕ) : ℝ) * R ^ l * (2 * (2 * Real.pi * |t| * h) ^ T / (T.factorial : ℝ)) *
          |z - w| +
        ∑ r ∈ range T,
          ‖(2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)‖ *
            ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) *
              zfBound K s D e (l + i) ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂ :=
  near_integral_eval_error_of_moments (s + 1) l T a b t w z x₀ h R hwz hw hz hR hT
    (fun j => zfEval K s D e j a b w z k₀ qz₁ qz₂ qw₁ qw₂)
    (fun j => zfBound K s D e j ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂)
    (fun j => zero_freq_integral_eval_error K s D e j hK hs a b w z k₀ hτ hρ0 hρ hk W hW0 hW
      qz₁ qz₂ qw₁ qw₂)

end ThreeTen
end DirichletDivisor
