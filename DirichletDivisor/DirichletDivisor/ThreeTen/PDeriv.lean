module

public import DirichletDivisor.ThreeTen.RhoDerivLarge
public import Mathlib.Analysis.Calculus.IteratedDeriv.Defs

set_option linter.style.whitespace false

@[expose] public section

/-!
# Derivatives of the geometric prefactor `P(ρ) = 2ρ⁵/(1+ρ²)`

`P^{(i)} = N_i / (1+ρ²)^{i+1}` with `N_0 = 2X⁵`,
`N_{i+1} = N_i' (1+X²) - 2(i+1) X N_i`, so `deg N_i ≤ i + 6`.  From this we get
the crude global bound
`|P^{(i)}(ρ)| ≤ C_i (1+ρ)^4 (ρ⁻¹)^i` for all `ρ > 0`, which suffices for the
`m = 16` symbol estimate together with the coefficient bounds (3)-(4) and the
sinc-power bound (5).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The geometric prefactor `P(ρ) = 2ρ⁵/(1+ρ²)`. -/
noncomputable def symP (ρ : ℝ) : ℝ := 2 * ρ ^ 5 / (1 + ρ ^ 2)

/-- Numerators of the derivatives of `symP` over `(1+ρ²)^(i+1)`. -/
noncomputable def symPNum : ℕ → Polynomial ℝ
  | 0 => Polynomial.C 2 * Polynomial.X ^ 5
  | i + 1 =>
      (symPNum i).derivative * (1 + Polynomial.X ^ 2) -
        Polynomial.C (2 * ((i : ℝ) + 1)) * Polynomial.X * symPNum i

theorem symPNum_succ (i : ℕ) :
    symPNum (i + 1) =
      (symPNum i).derivative * (1 + Polynomial.X ^ 2) -
        Polynomial.C (2 * ((i : ℝ) + 1)) * Polynomial.X * symPNum i := rfl

/-- Derivative of a polynomial over a power of `1 + x²`, general exponent. -/
theorem deriv_eval_div_one_add_sq_pow_gen (P : Polynomial ℝ) (n : ℕ) (ρ : ℝ) :
    deriv (fun x : ℝ => P.eval x / (1 + x ^ 2) ^ n) ρ =
      (P.derivative.eval ρ * (1 + ρ ^ 2) - 2 * (n : ℝ) * ρ * P.eval ρ) /
        (1 + ρ ^ 2) ^ (n + 1) := by
  have hc : HasDerivAt (fun x : ℝ => P.eval x) (P.derivative.eval ρ) ρ :=
    P.hasDerivAt ρ
  have h1 : HasDerivAt (fun x : ℝ => 1 + x ^ 2) (2 * ρ) ρ := by
    simpa using ((hasDerivAt_pow 2 ρ).const_add 1)
  have hpos : 0 < 1 + ρ ^ 2 := by positivity
  cases n with
  | zero =>
      simp only [pow_zero, div_one, Nat.cast_zero, mul_zero, zero_mul, sub_zero,
        zero_add, pow_one]
      rw [hc.deriv]
      field_simp
  | succ k =>
      have hd := h1.pow (k + 1)
      have hq := hc.div hd (pow_ne_zero _ hpos.ne')
      rw [show (fun x : ℝ => P.eval x / (1 + x ^ 2) ^ (k + 1)) =
          (fun x : ℝ => P.eval x) / (fun x : ℝ => 1 + x ^ 2) ^ (k + 1) from rfl,
        hq.deriv]
      simp only [Pi.pow_apply, Nat.add_sub_cancel]
      push_cast
      rw [div_eq_div_iff (by positivity) (by positivity)]
      generalize (1 + ρ ^ 2) = a
      ring

theorem iteratedDeriv_symP (i : ℕ) (ρ : ℝ) :
    iteratedDeriv i symP ρ = (symPNum i).eval ρ / (1 + ρ ^ 2) ^ (i + 1) := by
  induction i generalizing ρ with
  | zero =>
      simp [symP, symPNum]
  | succ i ih =>
      have hfun : iteratedDeriv i symP =
          fun x : ℝ => (symPNum i).eval x / (1 + x ^ 2) ^ (i + 1) :=
        funext ih
      rw [iteratedDeriv_succ, hfun, deriv_eval_div_one_add_sq_pow_gen,
        symPNum_succ]
      simp only [Polynomial.eval_mul, Polynomial.eval_sub, Polynomial.eval_add,
        Polynomial.eval_pow, Polynomial.eval_C, Polynomial.eval_X,
        Polynomial.eval_one]
      push_cast
      ring

theorem natDegree_symPNum_le (i : ℕ) : (symPNum i).natDegree ≤ i + 6 := by
  induction i with
  | zero =>
      simp [symPNum]
  | succ i ih =>
      rw [symPNum_succ]
      have h1X2 := natDegree_one_add_X_sq_le
      have hd : (symPNum i).derivative.natDegree ≤ i + 6 - 1 :=
        (Polynomial.natDegree_derivative_le (p := symPNum i)).trans (by omega)
      have hT1 : ((symPNum i).derivative * (1 + Polynomial.X ^ 2)).natDegree ≤
          (i + 6 - 1) + 2 :=
        (Polynomial.natDegree_mul_le).trans (Nat.add_le_add hd h1X2)
      have hCX : (Polynomial.C (2 * ((i : ℝ) + 1)) * Polynomial.X :
          Polynomial ℝ).natDegree ≤ 1 := by
        refine (Polynomial.natDegree_mul_le).trans ?_
        rw [Polynomial.natDegree_C, zero_add]
        exact Polynomial.natDegree_X_le
      have hT2 : (Polynomial.C (2 * ((i : ℝ) + 1)) * Polynomial.X *
          symPNum i).natDegree ≤ 1 + (i + 6) :=
        (Polynomial.natDegree_mul_le).trans (Nat.add_le_add hCX ih)
      have hs := Polynomial.natDegree_sub_le
        ((symPNum i).derivative * (1 + Polynomial.X ^ 2))
        (Polynomial.C (2 * ((i : ℝ) + 1)) * Polynomial.X * symPNum i)
      omega

/-- `|p(x)| ≤ (∑ |coeff|) (1+x)^deg` for `x ≥ 0`. -/
theorem abs_eval_le_one_add_pow (p : Polynomial ℝ) (x : ℝ) (hx : 0 ≤ x) :
    |p.eval x| ≤
      (∑ i ∈ Finset.range (p.natDegree + 1), |p.coeff i|) *
        (1 + x) ^ p.natDegree := by
  rw [Polynomial.eval_eq_sum_range, Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi => ?_)
  rw [abs_mul, abs_pow, abs_of_nonneg hx]
  have hi' : i ≤ p.natDegree := Nat.lt_succ_iff.mp (Finset.mem_range.mp hi)
  exact mul_le_mul_of_nonneg_left
    ((pow_le_pow_left₀ hx (by linarith) i).trans
      (pow_le_pow_right₀ (by linarith) hi')) (abs_nonneg _)

/-- Crude global bound on all derivatives of `P`. -/
theorem abs_iteratedDeriv_symP_le (i : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ ρ : ℝ, 0 < ρ →
      |iteratedDeriv i symP ρ| ≤ C * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ i) := by
  set B : ℝ := ∑ k ∈ Finset.range ((symPNum i).natDegree + 1), |(symPNum i).coeff k|
    with hBdef
  have hB : 0 ≤ B := Finset.sum_nonneg fun k _ => abs_nonneg _
  refine ⟨B * 2 ^ (i + 1), by positivity, fun ρ hρ => ?_⟩
  rw [iteratedDeriv_symP]
  have h1ρ : (1 : ℝ) ≤ 1 + ρ := by linarith
  have hN := abs_eval_le_one_add_pow (symPNum i) ρ hρ.le
  have hN' : |(symPNum i).eval ρ| ≤ B * (1 + ρ) ^ (i + 6) :=
    hN.trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_right₀ h1ρ (natDegree_symPNum_le i)) hB)
  have hsq : (1 + ρ) ^ 2 ≤ 2 * (1 + ρ ^ 2) := by nlinarith [sq_nonneg (ρ - 1)]
  have hden : (1 + ρ) ^ (2 * i + 2) ≤ 2 ^ (i + 1) * (1 + ρ ^ 2) ^ (i + 1) := by
    calc (1 + ρ) ^ (2 * i + 2) = ((1 + ρ) ^ 2) ^ (i + 1) := by
          rw [← pow_mul]
          congr 1
          ring
      _ ≤ (2 * (1 + ρ ^ 2)) ^ (i + 1) := pow_le_pow_left₀ (by positivity) hsq _
      _ = 2 ^ (i + 1) * (1 + ρ ^ 2) ^ (i + 1) := mul_pow _ _ _
  have hk : 1 ≤ (1 + ρ) ^ i * (ρ⁻¹) ^ i := by
    rw [← mul_pow]
    refine one_le_pow₀ ?_
    have e : (1 + ρ) * ρ⁻¹ = ρ⁻¹ + 1 := by field_simp
    rw [e]
    linarith [inv_pos.2 hρ]
  rw [abs_div, abs_of_pos (by positivity : (0 : ℝ) < (1 + ρ ^ 2) ^ (i + 1)),
    div_le_iff₀ (by positivity)]
  calc |(symPNum i).eval ρ| ≤ B * (1 + ρ) ^ (i + 6) := hN'
    _ ≤ B * ((1 + ρ) ^ (i + 6) * ((1 + ρ) ^ i * (ρ⁻¹) ^ i)) :=
        mul_le_mul_of_nonneg_left (le_mul_of_one_le_right (by positivity) hk) hB
    _ = B * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ i * (1 + ρ) ^ (2 * i + 2)) := by
        generalize (1 + ρ) = t
        ring
    _ ≤ B * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ i * (2 ^ (i + 1) * (1 + ρ ^ 2) ^ (i + 1))) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_left hden (by positivity)) hB
    _ = B * 2 ^ (i + 1) * ((1 + ρ) ^ 4 * (ρ⁻¹) ^ i) * (1 + ρ ^ 2) ^ (i + 1) := by
        ring

end ThreeTen
end DirichletDivisor
