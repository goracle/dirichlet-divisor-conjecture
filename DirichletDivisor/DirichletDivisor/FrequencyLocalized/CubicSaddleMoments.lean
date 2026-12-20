module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleTaylor

@[expose] public section

set_option linter.style.whitespace false

/-!
# Gaussian moments for the saddle contribution (Hiary Lemma 5.5; WP C7)

* `saddle_poly_integral_eq`: the Taylor-polynomial ray integral of `CubicSaddleTaylor` is an
  explicit finite combination of real Gaussian moments
  `G_k(T) = ∫_0^T r^k e^{-2πβ r²} dr`:
  `uRot ∫_0^T saddleTaylorPoly = ∑_{m<n} (u^{i+1} (2πi c u³)^m / m!) · G_{i+3m}(T)`;
* `saddleGaussMoment_rec`: integration by parts,
  `2b G_{k+2}(T) = (k+1) G_k(T) - T^{k+1} e^{-bT²}`,
  so every moment reduces to `G_0` or `G_1 = (1 - e^{-bT²})/(2b)`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- `G_k(T) = ∫_0^T r^k e^{-b r²} dr`. -/
noncomputable def saddleGaussMoment (b T : ℝ) (k : ℕ) : ℝ :=
  ∫ r in (0 : ℝ)..T, r ^ k * Real.exp (-(b * r ^ 2))

/-- Coefficient of the `m`-th Gaussian moment. -/
noncomputable def saddleMomentCoeff (i : ℕ) (c : ℝ) (m : ℕ) : ℂ :=
  uRot ^ (i + 1) * (2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * uRot ^ 3) ^ m /
    (m.factorial : ℂ)

theorem saddleTaylorPoly_eq_sum (i : ℕ) (c β : ℝ) (n : ℕ) (r : ℝ) :
    saddleTaylorPoly i c β n r =
      ∑ m ∈ Finset.range n,
        (uRot ^ i * (2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * uRot ^ 3) ^ m /
            (m.factorial : ℂ)) *
          ((r ^ (i + 3 * m) * Real.exp (-(2 * Real.pi * β * r ^ 2)) : ℝ) : ℂ) := by
  unfold saddleTaylorPoly
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun m _ => ?_)
  push_cast
  ring

theorem saddle_poly_integral_eq (i : ℕ) (c β T : ℝ) (n : ℕ) :
    uRot * ∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r =
      ∑ m ∈ Finset.range n,
        saddleMomentCoeff i c m * ((saddleGaussMoment (2 * Real.pi * β) T (i + 3 * m) : ℝ) : ℂ) := by
  have h : (∫ r in (0 : ℝ)..T, saddleTaylorPoly i c β n r) =
      ∫ r in (0 : ℝ)..T, ∑ m ∈ Finset.range n,
        (uRot ^ i * (2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * uRot ^ 3) ^ m /
            (m.factorial : ℂ)) *
          ((r ^ (i + 3 * m) * Real.exp (-(2 * Real.pi * β * r ^ 2)) : ℝ) : ℂ) :=
    intervalIntegral.integral_congr (fun r _ => saddleTaylorPoly_eq_sum i c β n r)
  have hint : ∀ m ∈ Finset.range n, IntervalIntegrable
      (fun r : ℝ => (uRot ^ i * (2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * uRot ^ 3) ^ m /
            (m.factorial : ℂ)) *
          ((r ^ (i + 3 * m) * Real.exp (-(2 * Real.pi * β * r ^ 2)) : ℝ) : ℂ))
      MeasureTheory.volume 0 T := by
    intro m _
    exact (continuous_const.mul (Complex.continuous_ofReal.comp (by fun_prop))).intervalIntegrable
      _ _
  rw [h]
  have hfs := by
    first
      | exact intervalIntegral.integral_finsetSum hint
      | exact intervalIntegral.integral_finset_sum hint
  rw [hfs, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun m _ => ?_)
  rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_ofReal]
  unfold saddleMomentCoeff saddleGaussMoment
  ring

/-- **Integration by parts for Gaussian moments.** -/
theorem saddleGaussMoment_rec (b T : ℝ) (k : ℕ) :
    2 * b * saddleGaussMoment b T (k + 2) =
      (k + 1) * saddleGaussMoment b T k - T ^ (k + 1) * Real.exp (-(b * T ^ 2)) := by
  have hd : ∀ r : ℝ, HasDerivAt (fun r : ℝ => r ^ (k + 1) * Real.exp (-(b * r ^ 2)))
      (((k : ℝ) + 1) * (r ^ k * Real.exp (-(b * r ^ 2))) -
        2 * b * (r ^ (k + 2) * Real.exp (-(b * r ^ 2)))) r := by
    intro r
    have h1 := hasDerivAt_pow (k + 1) r
    have h2 : HasDerivAt (fun r : ℝ => -(b * r ^ 2)) (-(b * (2 * r))) r :=
      (((hasDerivAt_pow 2 r).const_mul b).neg).congr_deriv (by norm_num)
    exact (h1.mul h2.exp).congr_deriv (by
      simp only [Nat.add_sub_cancel, Nat.cast_add, Nat.cast_one]
      ring)
  have hc1 : Continuous fun r : ℝ => r ^ k * Real.exp (-(b * r ^ 2)) := by fun_prop
  have hc2 : Continuous fun r : ℝ => r ^ (k + 2) * Real.exp (-(b * r ^ 2)) := by fun_prop
  have hi1 : IntervalIntegrable
      (fun r : ℝ => ((k : ℝ) + 1) * (r ^ k * Real.exp (-(b * r ^ 2))))
      MeasureTheory.volume 0 T := (continuous_const.mul hc1).intervalIntegrable _ _
  have hi2 : IntervalIntegrable
      (fun r : ℝ => 2 * b * (r ^ (k + 2) * Real.exp (-(b * r ^ 2))))
      MeasureTheory.volume 0 T := (continuous_const.mul hc2).intervalIntegrable _ _
  have hI := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := 0) (b := T)
    (fun r _ => hd r) (hi1.sub hi2)
  rw [intervalIntegral.integral_sub hi1 hi2, intervalIntegral.integral_const_mul,
    intervalIntegral.integral_const_mul] at hI
  have h0 : (0 : ℝ) ^ (k + 1) * Real.exp (-(b * (0 : ℝ) ^ 2)) = 0 := by simp
  rw [h0] at hI
  unfold saddleGaussMoment
  linarith

end ThreeTen
end DirichletDivisor
