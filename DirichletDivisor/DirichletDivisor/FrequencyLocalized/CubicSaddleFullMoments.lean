module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleGaussBase

@[expose] public section

set_option linter.style.whitespace false

/-!
# Full Gaussian moments and the truncation error (Hiary Lemma 5.5; WP C7)

`saddleFullMoment b k = ∫_0^∞ r^k e^{-b r²} dr` is given by the closed
recursion `M_0 = √(π/b)/2`, `M_1 = 1/(2b)`, `M_{k+2} = (k+1) M_k / (2b)`.
The truncated moment `G_k(T)` of `CubicSaddleMoments` differs from `M_k` by at
most the explicit computable sequence `saddleTailBound b T k`, so the saddle
expansion can be evaluated from the single constant `√(π/b)`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Full Gaussian moments `∫_0^∞ r^k e^{-b r²}`, by recursion. -/
noncomputable def saddleFullMoment (b : ℝ) : ℕ → ℝ
  | 0 => Real.sqrt (Real.pi / b) / 2
  | 1 => 1 / (2 * b)
  | (k + 2) => ((k : ℝ) + 1) * saddleFullMoment b k / (2 * b)

/-- Explicit bound for `|M_k - G_k(T)|`. -/
noncomputable def saddleTailBound (b T : ℝ) : ℕ → ℝ
  | 0 => Real.exp (-(b * T ^ 2)) / (2 * b * T)
  | 1 => Real.exp (-(b * T ^ 2)) / (2 * b)
  | (k + 2) =>
      (((k : ℝ) + 1) * saddleTailBound b T k + T ^ (k + 1) * Real.exp (-(b * T ^ 2))) /
        (2 * b)

theorem saddleGaussMoment_one (b T : ℝ) (hb : b ≠ 0) :
    saddleGaussMoment b T 1 = (1 - Real.exp (-(b * T ^ 2))) / (2 * b) := by
  have hd : ∀ r : ℝ, HasDerivAt
      (fun x : ℝ => -(1 / (2 * b)) * Real.exp (-(b * x ^ 2)))
      (r ^ 1 * Real.exp (-(b * r ^ 2))) r := by
    intro r
    have h2 : HasDerivAt (fun x : ℝ => -(b * x ^ 2)) (-(b * (2 * r))) r :=
      (((hasDerivAt_pow 2 r).const_mul b).neg).congr_deriv (by norm_num)
    refine (h2.exp.const_mul (-(1 / (2 * b)))).congr_deriv ?_
    field_simp
  have hI := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := 0) (b := T)
    (fun r _ => hd r)
    ((by fun_prop : Continuous fun r : ℝ => r ^ 1 * Real.exp (-(b * r ^ 2))).intervalIntegrable
      _ _)
  have h0 : Real.exp (-(b * (0 : ℝ) ^ 2)) = 1 := by simp
  unfold saddleGaussMoment
  rw [hI, h0]
  field_simp
  ring

/-- **Truncation error of every Gaussian moment.** -/
theorem saddleGaussMoment_sub_full (b T : ℝ) (hb : 0 < b) (hT : 0 < T) (k : ℕ) :
    |saddleGaussMoment b T k - saddleFullMoment b k| ≤ saddleTailBound b T k := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    match k, ih with
    | 0, _ =>
      simpa [saddleFullMoment, saddleTailBound] using
        saddleGaussMoment_zero_approx b T hb hT
    | 1, _ =>
      have h1 := saddleGaussMoment_one b T hb.ne'
      have hE := (Real.exp_pos (-(b * T ^ 2)))
      have : saddleGaussMoment b T 1 - saddleFullMoment b 1 =
          -(Real.exp (-(b * T ^ 2)) / (2 * b)) := by
        rw [h1]
        simp only [saddleFullMoment]
        field_simp
        ring
      rw [this, abs_neg, abs_of_nonneg (by positivity)]
      simp [saddleTailBound]
    | k + 2, ih =>
      have hrec := saddleGaussMoment_rec b T k
      have hk := ih k (by omega)
      have hE := Real.exp_pos (-(b * T ^ 2))
      have hb2 : 0 < 2 * b := by positivity
      have hdiff : saddleGaussMoment b T (k + 2) - saddleFullMoment b (k + 2) =
          (((k : ℝ) + 1) * (saddleGaussMoment b T k - saddleFullMoment b k) -
            T ^ (k + 1) * Real.exp (-(b * T ^ 2))) / (2 * b) := by
        simp only [saddleFullMoment]
        field_simp
        have h' : saddleGaussMoment b T (k + 2) =
            (((k : ℝ) + 1) * saddleGaussMoment b T k -
              T ^ (k + 1) * Real.exp (-(b * T ^ 2))) / (2 * b) := by
          field_simp
          linarith
        rw [h']
        field_simp
        ring
      rw [hdiff, abs_div, abs_of_pos hb2]
      simp only [saddleTailBound]
      apply div_le_div_of_nonneg_right _ hb2.le
      have hTp : 0 ≤ T ^ (k + 1) * Real.exp (-(b * T ^ 2)) := by positivity
      calc
        |((k : ℝ) + 1) * (saddleGaussMoment b T k - saddleFullMoment b k) -
            T ^ (k + 1) * Real.exp (-(b * T ^ 2))|
            ≤ |((k : ℝ) + 1) * (saddleGaussMoment b T k - saddleFullMoment b k)| +
              |T ^ (k + 1) * Real.exp (-(b * T ^ 2))| := abs_sub _ _
        _ = ((k : ℝ) + 1) * |saddleGaussMoment b T k - saddleFullMoment b k| +
              T ^ (k + 1) * Real.exp (-(b * T ^ 2)) := by
          rw [abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (k : ℝ) + 1),
            abs_of_nonneg hTp]
        _ ≤ ((k : ℝ) + 1) * saddleTailBound b T k +
              T ^ (k + 1) * Real.exp (-(b * T ^ 2)) := by
          have := mul_le_mul_of_nonneg_left hk (by positivity : (0 : ℝ) ≤ (k : ℝ) + 1)
          linarith

/-- Replacing the truncated moments by the full ones in the saddle expansion
costs at most the coefficient-weighted tail bounds. -/
theorem saddle_moment_sum_error (i : ℕ) (c β T : ℝ) (n : ℕ) (hβ : 0 < β) (hT : 0 < T) :
    ‖(∑ m ∈ Finset.range n, saddleMomentCoeff i c m *
          ((saddleGaussMoment (2 * Real.pi * β) T (i + 3 * m) : ℝ) : ℂ)) -
        ∑ m ∈ Finset.range n, saddleMomentCoeff i c m *
          ((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ)‖ ≤
      ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ *
        saddleTailBound (2 * Real.pi * β) T (i + 3 * m) := by
  have hb : 0 < 2 * Real.pi * β := by positivity
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun m _ => ?_))
  rw [← mul_sub, norm_mul, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left
    (saddleGaussMoment_sub_full _ T hb hT _) (norm_nonneg _)

end ThreeTen
end DirichletDivisor
