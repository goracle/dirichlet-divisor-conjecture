module

public import DirichletDivisor.FrequencyLocalized.QuadAiryPolyWeight

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

/-- **Taylor tail of the complex exponential.**  If `‖x‖ ≤ r` and `n + 1 ≥ 2 r`, then
`‖exp x - Σ_{m<n} x^m / m!‖ ≤ 2 r^n / n!`.  This is the cross-term elimination of Hiary's I2
branch (the factor `e(y x / (2(s+1)L))` with `|y/(2(s+1)L)| < 1`). -/
theorem cexp_taylor_tail (x : ℂ) (r : ℝ) (n : ℕ) (hx : ‖x‖ ≤ r) (hn : 2 * r ≤ (n : ℝ) + 1) :
    ‖Complex.exp x - ∑ m ∈ Finset.range n, x ^ m / (m.factorial : ℂ)‖ ≤
      2 * r ^ n / (n.factorial : ℝ) := by
  have h : ‖x‖ / ((n.succ : ℕ) : ℝ) ≤ 1 / 2 := by
    rw [div_le_iff₀ (by positivity)]
    push_cast
    linarith
  refine (Complex.exp_bound' h).trans ?_
  have hf : 0 < (n.factorial : ℝ) := by positivity
  have hp : ‖x‖ ^ n ≤ r ^ n := pow_le_pow_left₀ (norm_nonneg x) hx n
  rw [div_mul_eq_mul_div, mul_comm, mul_div_assoc]
  calc 2 * (‖x‖ ^ n / (n.factorial : ℝ)) ≤ 2 * (r ^ n / (n.factorial : ℝ)) := by
        gcongr
    _ = 2 * r ^ n / (n.factorial : ℝ) := by ring

/-- `∫₀¹ x^k dx = 1/(k+1)` as a complex number. -/
theorem integral_cpow_unit (k : ℕ) :
    (∫ x in (0 : ℝ)..1, (x : ℂ) ^ k) = 1 / ((k : ℂ) + 1) := by
  have h : (fun x : ℝ => (x : ℂ) ^ k) = fun x : ℝ => (((x ^ k : ℝ)) : ℂ) := by
    funext x; push_cast; rfl
  rw [h, intervalIntegral.integral_ofReal, integral_pow]
  push_cast
  simp

/-- **I2 cross-term, one-dimensional form.**  For `|κ| ≤ ρ` and `N + 1 ≥ 4π ρ`,
`∫₀¹ x^s e(κ x) dx` equals the polynomial `Σ_{m<N} (2πiκ)^m / m! · 1/(s+m+1)` up to
`2 (2πρ)^N / N!`. -/
theorem cross_term_poly (κ ρ : ℝ) (s N : ℕ) (hκ : |κ| ≤ ρ)
    (hN : 4 * Real.pi * ρ ≤ (N : ℝ) + 1) :
    ‖(∫ x in (0 : ℝ)..1, (x : ℂ) ^ s *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ : ℂ) * (x : ℂ)))) -
        ∑ m ∈ Finset.range N,
          (2 * (Real.pi : ℂ) * Complex.I * (κ : ℂ)) ^ m / (m.factorial : ℂ) *
            (1 / ((s : ℂ) + m + 1))‖ ≤
      2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ) := by
  have hpi := Real.pi_pos
  set z : ℂ := 2 * (Real.pi : ℂ) * Complex.I * (κ : ℂ) with hz
  have hznorm : ‖z‖ = 2 * Real.pi * |κ| := by
    have h2pi : (2 * (Real.pi : ℂ)) = ((2 * Real.pi : ℝ) : ℂ) := by push_cast; rfl
    rw [hz, norm_mul, norm_mul, Complex.norm_I, mul_one, h2pi, Complex.norm_real, Complex.norm_real,
      Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos (by positivity : (0 : ℝ) < 2 * Real.pi)]
  have h1 : ∀ x : ℝ, (x : ℂ) ^ s * ∑ m ∈ Finset.range N, (z * (x : ℂ)) ^ m / (m.factorial : ℂ) =
      ∑ m ∈ Finset.range N, z ^ m / (m.factorial : ℂ) * (x : ℂ) ^ (s + m) := by
    intro x
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro m _
    rw [mul_pow]
    ring
  have hcont : ∀ m : ℕ, Continuous (fun x : ℝ => z ^ m / (m.factorial : ℂ) * (x : ℂ) ^ (s + m)) :=
    fun m => by fun_prop
  have h2 : (∫ x in (0 : ℝ)..1, ∑ m ∈ Finset.range N,
        z ^ m / (m.factorial : ℂ) * (x : ℂ) ^ (s + m)) =
      ∑ m ∈ Finset.range N, z ^ m / (m.factorial : ℂ) * (1 / ((s : ℂ) + m + 1)) := by
    rw [intervalIntegral.integral_finsetSum (fun m _ => (hcont m).intervalIntegrable _ _)]
    apply Finset.sum_congr rfl
    intro m _
    rw [intervalIntegral.integral_const_mul, integral_cpow_unit]
    push_cast
    ring_nf
  have hI : (∫ x in (0 : ℝ)..1, (x : ℂ) ^ s *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ : ℂ) * (x : ℂ)))) =
      ∫ x in (0 : ℝ)..1, (x : ℂ) ^ s * Complex.exp (z * (x : ℂ)) := by
    congr 1
    funext x
    have : 2 * (Real.pi : ℂ) * Complex.I * ((κ : ℂ) * (x : ℂ)) = z * (x : ℂ) := by
      rw [hz]; ring
    rw [this]
  have hcexp : Continuous (fun x : ℝ => (x : ℂ) ^ s * Complex.exp (z * (x : ℂ))) := by
    fun_prop
  have hcsum : Continuous (fun x : ℝ => ∑ m ∈ Finset.range N,
      z ^ m / (m.factorial : ℂ) * (x : ℂ) ^ (s + m)) :=
    by
      apply continuous_finset_sum
      intro m hm
      exact hcont m
  rw [hI, ← h2, ← intervalIntegral.integral_sub (hcexp.intervalIntegrable _ _)
    (hcsum.intervalIntegrable _ _)]
  have hr : 2 * (2 * Real.pi * ρ) ≤ (N : ℝ) + 1 := by linarith
  have hb := intervalIntegral.norm_integral_le_of_norm_le_const (a := (0 : ℝ)) (b := 1)
    (f := fun x : ℝ => (x : ℂ) ^ s * Complex.exp (z * (x : ℂ)) -
      ∑ m ∈ Finset.range N, z ^ m / (m.factorial : ℂ) * (x : ℂ) ^ (s + m))
    (C := 2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ)) (by
      intro x hx
      rw [Set.uIoc_of_le zero_le_one] at hx
      have hx0 : 0 ≤ x := hx.1.le
      have hx1 : x ≤ 1 := hx.2
      rw [← h1, ← mul_sub, norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs,
        abs_of_nonneg hx0]
      have hzx : ‖z * (x : ℂ)‖ ≤ 2 * Real.pi * ρ := by
        rw [norm_mul, hznorm, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hx0]
        have : |κ| * x ≤ ρ := by nlinarith [abs_nonneg κ]
        nlinarith [Real.pi_pos]
      have htail := cexp_taylor_tail (z * (x : ℂ)) (2 * Real.pi * ρ) N hzx hr
      have hxs : x ^ s ≤ 1 := pow_le_one₀ hx0 hx1
      calc x ^ s * ‖Complex.exp (z * (x : ℂ)) -
            ∑ m ∈ Finset.range N, (z * (x : ℂ)) ^ m / (m.factorial : ℂ)‖
          ≤ 1 * (2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ)) :=
            mul_le_mul hxs htail (norm_nonneg _) zero_le_one
        _ = _ := one_mul _)
  simpa using hb

end ThreeTen
end DirichletDivisor
