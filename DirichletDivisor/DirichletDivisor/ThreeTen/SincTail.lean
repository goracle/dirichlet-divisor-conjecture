module

public import DirichletDivisor.ThreeTen.SincPow

set_option linter.style.whitespace false

@[expose] public section

/-!
# Large-argument decay of `sinc` derivatives and `sinc` powers

This is the `u ≥ 1` half of the sinc-power estimate (5) in
`notes/old_notes/3-10_global_symbol_rho_coordinate.md`, §3.

* `abs_sincD_le_div`: for `u > 0`, `|sinc^{(q)}(u)| ≤ (q+2)/u`, by one
  integration by parts in `sincD q u = ∫₀¹ t^q cos (u t + q π/2) dt`.
* `abs_iteratedDeriv_sinc_pow_tail`: for `u > 0`, `r ≥ 1` and every `ℓ ≤ L`,
  `|(sinc^r)^{(ℓ)}(u)| ≤ r^ℓ ((L+2)/u)^r`.  The proof is the Leibniz induction
  on `r` used in `SincPow`, with the uniform bound `1` replaced by `(L+2)/u`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- One integration by parts: `∫₀¹ t^q cos (u t + c) dt = O((q+2)/u)`. -/
theorem abs_integral_pow_mul_cos_le (q : ℕ) (c u : ℝ) (hu : 0 < u) :
    |∫ t in (0 : ℝ)..1, t ^ q * Real.cos (u * t + c)| ≤ ((q : ℝ) + 2) / u := by
  have hu0 : u ≠ 0 := hu.ne'
  have hf : ∀ x ∈ Set.uIcc (0 : ℝ) 1,
      HasDerivAt (fun t : ℝ => t ^ q) ((q : ℝ) * x ^ (q - 1)) x :=
    fun x _ => hasDerivAt_pow q x
  have hg : ∀ x ∈ Set.uIcc (0 : ℝ) 1,
      HasDerivAt (fun t : ℝ => Real.sin (u * t + c) / u)
        (Real.cos (u * x + c)) x := by
    intro x _
    have h1 : HasDerivAt (fun t : ℝ => u * t + c) u x := by
      simpa using ((hasDerivAt_id x).const_mul u).add_const c
    have h2 := (h1.sin).div_const u
    exact h2.congr_deriv (by field_simp)
  have key := intervalIntegral.integral_mul_deriv_eq_deriv_mul
    (u' := fun x : ℝ => (q : ℝ) * x ^ (q - 1))
    (v' := fun x : ℝ => Real.cos (u * x + c))
    hf hg
    (Continuous.intervalIntegrable (by fun_prop) 0 1)
    (Continuous.intervalIntegrable (by fun_prop) 0 1)
  rw [key]
  have hend : ∀ t : ℝ, t ∈ Set.Icc (0 : ℝ) 1 → ∀ y : ℝ,
      |t ^ q * (Real.sin y / u)| ≤ 1 / u := by
    intro t ht y
    rw [abs_mul, abs_pow, abs_div, abs_of_pos hu, abs_of_nonneg ht.1]
    have h1 : t ^ q ≤ 1 := pow_le_one₀ ht.1 ht.2
    have h2 : |Real.sin y| / u ≤ 1 / u :=
      div_le_div_of_nonneg_right (Real.abs_sin_le_one y) hu.le
    calc t ^ q * (|Real.sin y| / u) ≤ 1 * (1 / u) :=
          mul_le_mul h1 h2 (by positivity) zero_le_one
      _ = 1 / u := one_mul _
  have hA : |(1 : ℝ) ^ q * (Real.sin (u * 1 + c) / u)| ≤ 1 / u :=
    hend 1 ⟨zero_le_one, le_rfl⟩ _
  have hB : |(0 : ℝ) ^ q * (Real.sin (u * 0 + c) / u)| ≤ 1 / u :=
    hend 0 ⟨le_rfl, zero_le_one⟩ _
  have hI : |∫ x in (0 : ℝ)..1,
      (q : ℝ) * x ^ (q - 1) * (Real.sin (u * x + c) / u)| ≤ (q : ℝ) / u := by
    have h := intervalIntegral.norm_integral_le_of_norm_le_const (a := 0) (b := 1)
      (C := (q : ℝ) / u)
      (f := fun x : ℝ => (q : ℝ) * x ^ (q - 1) * (Real.sin (u * x + c) / u))
      (fun x hx => by
        have hx' : x ∈ Set.Ioc (0 : ℝ) 1 := by
          rwa [Set.uIoc_of_le zero_le_one] at hx
        rw [Real.norm_eq_abs, abs_mul, abs_mul, Nat.abs_cast, abs_pow, abs_div,
          abs_of_pos hu, abs_of_pos hx'.1]
        have h1 : x ^ (q - 1) ≤ 1 := pow_le_one₀ hx'.1.le hx'.2
        have h2 : |Real.sin (u * x + c)| / u ≤ 1 / u :=
          div_le_div_of_nonneg_right (Real.abs_sin_le_one _) hu.le
        have h3 : (0 : ℝ) ≤ (q : ℝ) := Nat.cast_nonneg q
        calc (q : ℝ) * x ^ (q - 1) * (|Real.sin (u * x + c)| / u)
            ≤ (q : ℝ) * 1 * (1 / u) :=
              mul_le_mul (mul_le_mul_of_nonneg_left h1 h3) h2
                (by positivity) (by positivity)
          _ = (q : ℝ) / u := by ring)
    simpa using h
  have hA' := abs_le.mp hA
  have hB' := abs_le.mp hB
  have hI' := abs_le.mp hI
  have hsum : ((q : ℝ) + 2) / u = 1 / u + 1 / u + (q : ℝ) / u := by ring
  rw [abs_le]
  constructor <;> linarith [hA'.1, hA'.2, hB'.1, hB'.2, hI'.1, hI'.2]

/-- `|sinc^{(q)}(u)| ≤ (q+2)/u` for `u > 0`. -/
theorem abs_sincD_le_div (q : ℕ) (u : ℝ) (hu : 0 < u) :
    |sincD q u| ≤ ((q : ℝ) + 2) / u := by
  unfold sincD
  exact abs_integral_pow_mul_cos_le q _ u hu

/-- Tail bound for derivatives of `sinc^r`: at `u > 0`, for all orders `ℓ ≤ L`,
`|(sinc^r)^{(ℓ)}(u)| ≤ r^ℓ ((L+2)/u)^r`. -/
theorem abs_iteratedDeriv_sinc_pow_tail (L : ℕ) (u : ℝ) (hu : 0 < u)
    (r : ℕ) (hr : 1 ≤ r) :
    ∀ ℓ : ℕ, ℓ ≤ L →
      |iteratedDeriv ℓ (fun u : ℝ => Real.sinc u ^ r) u| ≤
        (r : ℝ) ^ ℓ * (((L : ℝ) + 2) / u) ^ r := by
  have hB : 0 ≤ ((L : ℝ) + 2) / u := by positivity
  have hS : ∀ k : ℕ, k ≤ L →
      |iteratedDeriv k Real.sinc u| ≤ ((L : ℝ) + 2) / u := by
    intro k hk
    rw [iteratedDeriv_sinc]
    refine (abs_sincD_le_div k u hu).trans ?_
    apply div_le_div_of_nonneg_right _ hu.le
    have : (k : ℝ) ≤ L := by exact_mod_cast hk
    linarith
  induction r, hr using Nat.le_induction with
  | base =>
      intro ℓ hℓ
      have e : (fun u : ℝ => Real.sinc u ^ 1) = Real.sinc := by
        funext x
        simp
      rw [e]
      simpa using hS ℓ hℓ
  | succ r hr ih =>
      intro ℓ hℓ
      have heq : (fun u : ℝ => Real.sinc u ^ (r + 1)) =
          (fun u : ℝ => Real.sinc u ^ r) * Real.sinc := by
        funext u
        simp [pow_succ]
      have hf : ContDiffAt ℝ ℓ (fun u : ℝ => Real.sinc u ^ r) u :=
        ((contDiff_sinc_nat ℓ).pow r).contDiffAt
      have hg : ContDiffAt ℝ ℓ Real.sinc u := (contDiff_sinc_nat ℓ).contDiffAt
      rw [heq, iteratedDeriv_mul hf hg, Nat.cast_succ]
      calc |∑ i ∈ Finset.range (ℓ + 1), (ℓ.choose i : ℝ) *
              iteratedDeriv i (fun u : ℝ => Real.sinc u ^ r) u *
              iteratedDeriv (ℓ - i) Real.sinc u|
          ≤ ∑ i ∈ Finset.range (ℓ + 1), |(ℓ.choose i : ℝ) *
              iteratedDeriv i (fun u : ℝ => Real.sinc u ^ r) u *
              iteratedDeriv (ℓ - i) Real.sinc u| :=
            Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ i ∈ Finset.range (ℓ + 1), (ℓ.choose i : ℝ) *
              ((r : ℝ) ^ i * (((L : ℝ) + 2) / u) ^ (r + 1)) := by
            refine Finset.sum_le_sum fun i hi => ?_
            have hiℓ : i ≤ ℓ := Nat.lt_succ_iff.mp (Finset.mem_range.mp hi)
            rw [abs_mul, abs_mul, Nat.abs_cast]
            have h1 := ih i (hiℓ.trans hℓ)
            have h2 := hS (ℓ - i) (by omega)
            have hc : (0 : ℝ) ≤ (ℓ.choose i : ℝ) := Nat.cast_nonneg _
            calc (ℓ.choose i : ℝ) *
                  |iteratedDeriv i (fun u : ℝ => Real.sinc u ^ r) u| *
                  |iteratedDeriv (ℓ - i) Real.sinc u|
                ≤ ((ℓ.choose i : ℝ) * ((r : ℝ) ^ i * (((L : ℝ) + 2) / u) ^ r)) *
                    (((L : ℝ) + 2) / u) :=
                  mul_le_mul (mul_le_mul_of_nonneg_left h1 hc) h2
                    (abs_nonneg _) (by positivity)
              _ = (ℓ.choose i : ℝ) *
                    ((r : ℝ) ^ i * (((L : ℝ) + 2) / u) ^ (r + 1)) := by ring
        _ = ((r : ℝ) + 1) ^ ℓ * (((L : ℝ) + 2) / u) ^ (r + 1) := by
            rw [add_pow, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => ?_
            simp only [one_pow]
            ring

end ThreeTen
end DirichletDivisor
