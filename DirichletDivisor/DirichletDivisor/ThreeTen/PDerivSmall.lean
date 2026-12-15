module

public import DirichletDivisor.ThreeTen.PDeriv
public import DirichletDivisor.ThreeTen.RhoDerivNumerators

set_option linter.style.whitespace false

@[expose] public section

/-!
# Sharp small-rho bounds for derivatives of the geometric prefactor

The prefactor P(rho) = 2 rho^5 / (1 + rho^2) vanishes to order five at
rho = 0. Its ith derivative retains vanishing order 5-i for i <= 5.
This is sharper than the global PDeriv estimate near zero and is useful
when tracking the negative-v tail term-by-term.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- symPNum i vanishes to order 5-i at the origin, for i <= 5. -/
theorem X_pow_dvd_symPNum : ∀ i : ℕ, i ≤ 5 → Polynomial.X ^ (5 - i) ∣ symPNum i
  | 0, _ => by
      show Polynomial.X ^ 5 ∣ Polynomial.C 2 * Polynomial.X ^ 5
      exact dvd_mul_left _ _
  | i + 1, hi1 => by
      have hi : i ≤ 5 := by omega
      have hi4 : i ≤ 4 := by omega
      have ih : Polynomial.X ^ (5 - i) ∣ symPNum i := X_pow_dvd_symPNum i hi
      have hieq : 5 - i = (4 - i) + 1 := by omega
      rw [hieq] at ih
      have hder : Polynomial.X ^ (4 - i) ∣ (symPNum i).derivative :=
        X_pow_dvd_derivative_of_succ ih
      have hweak : Polynomial.X ^ (4 - i) ∣ symPNum i :=
        (pow_dvd_pow Polynomial.X (by omega)).trans ih
      have hT1 : Polynomial.X ^ (4 - i) ∣
          (symPNum i).derivative * (1 + Polynomial.X ^ 2) :=
        dvd_mul_of_dvd_left hder _
      have hT2 : Polynomial.X ^ (4 - i) ∣
          Polynomial.C (2 * ((i : ℝ) + 1)) * Polynomial.X * symPNum i :=
        dvd_mul_of_dvd_right hweak _
      have heq5 : 5 - (i + 1) = 4 - i := by omega
      rw [heq5, symPNum_succ]
      exact dvd_sub hT1 hT2

/-- On [0,1], the ith derivative of P is bounded by a constant times
rho^(5-i), for every i <= 5. -/
theorem abs_iteratedDeriv_symP_small (i : ℕ) (hi : i ≤ 5) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ ρ ∈ Set.Icc (0 : ℝ) 1,
      |iteratedDeriv i symP ρ| ≤ C * ρ ^ (5 - i) := by
  obtain ⟨Q, hQ⟩ := X_pow_dvd_symPNum i hi
  obtain ⟨C, hC⟩ :=
    (isCompact_Icc : IsCompact (Set.Icc (0 : ℝ) 1)).exists_bound_of_continuousOn
      Q.continuous.continuousOn
  refine ⟨max C 0, le_max_right _ _, fun ρ hρ => ?_⟩
  have hQb : |Q.eval ρ| ≤ max C 0 := by
    have := hC ρ hρ
    rw [Real.norm_eq_abs] at this
    exact this.trans (le_max_left _ _)
  have hden1 : 1 ≤ |(1 + ρ ^ 2) ^ (i + 1)| := by
    rw [abs_of_nonneg (by positivity)]
    exact one_le_pow₀ (by nlinarith [sq_nonneg ρ])
  have hpow : 0 ≤ ρ ^ (5 - i) := pow_nonneg hρ.1 _
  rw [iteratedDeriv_symP, hQ, Polynomial.eval_mul, Polynomial.eval_pow,
    Polynomial.eval_X, abs_div, abs_mul, abs_pow, abs_of_nonneg hρ.1]
  calc ρ ^ (5 - i) * |Q.eval ρ| / |(1 + ρ ^ 2) ^ (i + 1)|
      ≤ ρ ^ (5 - i) * |Q.eval ρ| :=
        div_le_self (mul_nonneg hpow (abs_nonneg _)) hden1
    _ ≤ ρ ^ (5 - i) * max C 0 := mul_le_mul_of_nonneg_left hQb hpow
    _ = max C 0 * ρ ^ (5 - i) := mul_comm _ _

end ThreeTen
end DirichletDivisor
