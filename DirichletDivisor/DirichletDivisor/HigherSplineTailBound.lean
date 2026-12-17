import DirichletDivisor.HigherSplineCutoff

set_option linter.style.whitespace false

namespace DirichletDivisor

open scoped Real Nat

/-! ## The bound `|𝒮_{Φ,A}(T)| ≤ (s+1) h² (A/(πh))^{s+1}`  (`s = n + 1`) -/

/-- `∑_{m ∈ ℤ} 1/m² = π²/3` (the `m = 0` term is `0`). -/
theorem hasSum_int_one_div_sq :
    HasSum (fun m : ℤ => 1 / (m : ℝ) ^ 2) (π ^ 2 / 3) := by
  have h1 : HasSum (fun m : ℕ => 1 / (((m : ℤ)) : ℝ) ^ 2) (π ^ 2 / 6) := by
    simpa using hasSum_zeta_two
  have h2 : HasSum (fun m : ℕ => 1 / (((-(m : ℤ)) : ℤ) : ℝ) ^ 2) (π ^ 2 / 6) := by
    simpa using hasSum_zeta_two
  have h := HasSum.of_nat_of_neg (f := fun m : ℤ => 1 / (m : ℝ) ^ 2) h1 h2
  have e : π ^ 2 / 3 = π ^ 2 / 6 + π ^ 2 / 6 - 1 / (((0 : ℤ)) : ℝ) ^ 2 := by
    rw [Int.cast_zero, zero_pow two_ne_zero, div_zero]
    ring
  rw [e]
  exact h

/-- Crude uniform bound for Bernoulli polynomials on `[0,1]`. -/
theorem abs_bernoulliFun_le (k : ℕ) (hk : 2 ≤ k) (x : ℝ) (hx : x ∈ Set.Icc (0 : ℝ) 1) :
    |bernoulliFun k x| ≤ 4 * (k ! : ℝ) / (2 * π) ^ k := by
  have hf := hasSum_one_div_pow_mul_fourier_mul_bernoulliFun hk hx
  have hbound : ∀ m : ℤ,
      ‖1 / (m : ℂ) ^ k * AddCircle.fourier m (x : UnitAddCircle)‖ ≤ 1 / (m : ℝ) ^ 2 := by
    intro m
    have hfm : ‖AddCircle.fourier m (x : UnitAddCircle)‖ = 1 := by
      rw [AddCircle.fourier_apply]
      exact Circle.norm_coe _
    rw [norm_mul, hfm, mul_one, norm_div, norm_one, norm_pow, Complex.norm_intCast]
    rcases eq_or_ne m 0 with h0 | h0
    · subst h0
      have hk0 : k ≠ 0 := by omega
      simp [zero_pow hk0]
    · have h1 : (1 : ℝ) ≤ |(m : ℝ)| := by
        exact_mod_cast Int.one_le_abs h0
      have h2 : |(m : ℝ)| ^ 2 ≤ |(m : ℝ)| ^ k := pow_le_pow_right₀ h1 hk
      rw [← sq_abs (m : ℝ)]
      exact one_div_le_one_div_of_le (by positivity) h2
  have hle := HasSum.norm_le_of_bounded hf hasSum_int_one_div_sq hbound
  have hnorm : ‖-(2 * (π : ℂ) * Complex.I) ^ k / (k ! : ℂ) * (bernoulliFun k x : ℂ)‖
      = (2 * π) ^ k / (k ! : ℝ) * |bernoulliFun k x| := by
    rw [norm_mul, norm_div, norm_neg, norm_pow, norm_mul, norm_mul, Complex.norm_I,
      Complex.norm_natCast, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs,
      Real.norm_eq_abs, abs_of_pos Real.pi_pos]
    norm_num
  rw [hnorm] at hle
  have hpi : π ^ 2 / 3 ≤ 4 := by
    have h := Real.pi_lt_d2
    have h0 := Real.pi_pos
    nlinarith
  have hfac : (0 : ℝ) < (k ! : ℝ) := by positivity
  have hpow : (0 : ℝ) < (2 * π) ^ k := by positivity
  have h4 := le_trans hle hpi
  rw [div_mul_eq_mul_div, div_le_iff₀ hfac] at h4
  rw [le_div_iff₀ hpow]
  linarith

/-- `∑_j |c_j| ≤ 2^s (s+1)/2`. -/
theorem sum_abs_higherSplineCoeff_le (n : ℕ) :
    ∑ j ∈ Finset.range (n + 1 + 1), |(higherSplineCoeff (n + 1) j : ℝ)|
      ≤ 2 ^ (n + 1) * (((n : ℝ) + 2) / 2) := by
  have hterm : ∀ j ∈ Finset.range (n + 1 + 1),
      |(higherSplineCoeff (n + 1) j : ℝ)|
        ≤ ((n + 1).choose j : ℝ) * (((n : ℝ) + 2) / 2) := by
    intro j hj
    have hjn : j ≤ n + 1 := Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)
    have hs : (0 : ℝ) < (n : ℝ) + 1 := by positivity
    have hq0 : (0 : ℝ) ≤ (j : ℝ) / ((n : ℝ) + 1) := by positivity
    have hq1 : (j : ℝ) / ((n : ℝ) + 1) ≤ 1 := by
      rw [div_le_one hs]
      exact_mod_cast hjn
    have hn0 : (0 : ℝ) ≤ (n : ℝ) := by positivity
    have hcast : (higherSplineCoeff (n + 1) j : ℝ)
        = (-1 : ℝ) ^ (n + 1 + j + 1) * ((n + 1).choose j : ℝ)
          * (((n : ℝ) + 2) / 2 - (j : ℝ) / ((n : ℝ) + 1)) := by
      unfold higherSplineCoeff
      push_cast
      ring
    rw [hcast, abs_mul, abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul,
      Nat.abs_cast]
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    rw [abs_of_nonneg (by linarith)]
    linarith
  refine le_trans (Finset.sum_le_sum hterm) (le_of_eq ?_)
  rw [← Finset.sum_mul]
  congr 1
  exact_mod_cast Nat.sum_range_choose (n + 1)

/-- **The tail bound.** -/
theorem abs_splineBernS_le (n h T A : ℕ) (hh : 0 < h) :
    |(splineBernS n h T A : ℝ)|
      ≤ ((n : ℝ) + 2) * (A : ℝ) ^ (n + 2) / (π ^ (n + 2) * (h : ℝ) ^ n) := by
  set M : ℝ := 4 * ((n + 2) ! : ℝ) / (2 * π) ^ (n + 2) with hM
  set C : ℝ := 2 ^ (n + 1) * (((n : ℝ) + 2) / 2) with hC
  have hM0 : 0 ≤ M := by rw [hM]; positivity
  have hC0 : 0 ≤ C := by rw [hC]; positivity
  -- one Bernoulli value
  have hB : ∀ x ∈ Finset.Icc 1 A, ∀ j : ℕ,
      |(((Polynomial.bernoulli (n + 2)).eval
          ((((T + j * h) % x : ℕ) : ℚ) / (x : ℚ)) : ℚ) : ℝ)| ≤ M := by
    intro x hx j
    have hx0 : 0 < x := by
      have := (Finset.mem_Icc.mp hx).1
      omega
    set q : ℚ := (((T + j * h) % x : ℕ) : ℚ) / (x : ℚ) with hq
    have hq01 : (q : ℝ) ∈ Set.Icc (0 : ℝ) 1 := by
      have hqc : (q : ℝ) = (((T + j * h) % x : ℕ) : ℝ) / (x : ℝ) := by
        rw [hq, Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast]
      have hxR : (0 : ℝ) < (x : ℝ) := by exact_mod_cast hx0
      have hmod : (((T + j * h) % x : ℕ) : ℝ) ≤ (x : ℝ) := by
        exact_mod_cast (Nat.mod_lt _ hx0).le
      rw [hqc]
      constructor
      · positivity
      · rw [div_le_one hxR]
        exact hmod
    have hcast : (((Polynomial.bernoulli (n + 2)).eval q : ℚ) : ℝ)
        = bernoulliFun (n + 2) (q : ℝ) := by
      unfold bernoulliFun
      rw [← eq_ratCast (algebraMap ℚ ℝ) q, Polynomial.eval_map_apply, eq_ratCast]
    rw [hcast]
    exact abs_bernoulliFun_le (n + 2) (by omega) _ hq01
  -- one column
  have hcol : ∀ x ∈ Finset.Icc 1 A,
      |(x : ℝ) ^ (n + 1) * ∑ j ∈ Finset.range (n + 1 + 1),
          (higherSplineCoeff (n + 1) j : ℝ) *
            (((Polynomial.bernoulli (n + 2)).eval
              ((((T + j * h) % x : ℕ) : ℚ) / (x : ℚ)) : ℚ) : ℝ)|
        ≤ (A : ℝ) ^ (n + 1) * (C * M) := by
    intro x hx
    have hxA : (x : ℝ) ≤ (A : ℝ) := by exact_mod_cast (Finset.mem_Icc.mp hx).2
    rw [abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (x : ℝ) ^ (n + 1))]
    refine mul_le_mul (pow_le_pow_left₀ (by positivity) hxA _) ?_ (abs_nonneg _)
      (by positivity)
    refine le_trans (Finset.abs_sum_le_sum_abs _ _) ?_
    refine le_trans (Finset.sum_le_sum
      (g := fun j => |(higherSplineCoeff (n + 1) j : ℝ)| * M) (fun j _ => ?_)) ?_
    · rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hB x hx j) (abs_nonneg _)
    · rw [← Finset.sum_mul]
      exact mul_le_mul_of_nonneg_right (sum_abs_higherSplineCoeff_le n) hM0
  -- all columns
  have hsum : |∑ x ∈ Finset.Icc 1 A, (x : ℝ) ^ (n + 1) *
        ∑ j ∈ Finset.range (n + 1 + 1), (higherSplineCoeff (n + 1) j : ℝ) *
          (((Polynomial.bernoulli (n + 2)).eval
            ((((T + j * h) % x : ℕ) : ℚ) / (x : ℚ)) : ℚ) : ℝ)|
      ≤ (A : ℝ) ^ (n + 2) * (C * M) := by
    refine le_trans (Finset.abs_sum_le_sum_abs _ _) ?_
    refine le_trans (Finset.sum_le_sum hcol) (le_of_eq ?_)
    rw [Finset.sum_const, Nat.card_Icc, Nat.add_sub_cancel, nsmul_eq_mul]
    ring
  have hden : (0 : ℝ) < (splineDen n h : ℝ) := by
    unfold splineDen
    push_cast
    positivity
  have hS : (splineBernS n h T A : ℝ)
      = -(1 / (splineDen n h : ℝ)) *
        ∑ x ∈ Finset.Icc 1 A, (x : ℝ) ^ (n + 1) *
          ∑ j ∈ Finset.range (n + 1 + 1), (higherSplineCoeff (n + 1) j : ℝ) *
            (((Polynomial.bernoulli (n + 2)).eval
              ((((T + j * h) % x : ℕ) : ℚ) / (x : ℚ)) : ℚ) : ℝ) := by
    unfold splineBernS
    simp only [Rat.cast_mul, Rat.cast_neg, Rat.cast_div, Rat.cast_one, Rat.cast_sum,
      Rat.cast_pow, Rat.cast_natCast]
  rw [hS, abs_mul, abs_neg, abs_of_pos (one_div_pos.mpr hden)]
  refine le_trans (mul_le_mul_of_nonneg_left hsum (one_div_pos.mpr hden).le) (le_of_eq ?_)
  have hdenval : (splineDen n h : ℝ) = ((n + 2) ! : ℝ) * (h : ℝ) ^ n := by
    unfold splineDen
    push_cast
    ring
  have hfac : ((n + 2) ! : ℝ) ≠ 0 := by positivity
  have hhR : (h : ℝ) ≠ 0 := by
    have : (0 : ℝ) < (h : ℝ) := by exact_mod_cast hh
    exact this.ne'
  have hpi : (π : ℝ) ≠ 0 := Real.pi_pos.ne'
  have h2 : (2 : ℝ) ^ (n + 2) = 2 ^ (n + 1) * 2 := pow_succ 2 (n + 1)
  rw [hdenval, hC, hM, mul_pow, h2]
  field_simp
  try ring

end DirichletDivisor
