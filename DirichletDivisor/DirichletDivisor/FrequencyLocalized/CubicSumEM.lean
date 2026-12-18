module

public import DirichletDivisor.FrequencyLocalized.CubicEMSize
public import DirichletDivisor.FrequencyLocalized.CubicDecouple

@[expose] public section

set_option linter.style.whitespace false

/-!
# Euler–Maclaurin approximation of the weighted cubic sum (Hiary (4.4) inner step, WP C4)

For `x`, `c` in Hiary's regime (`|x| ≤ 3/4`, `|c| K² ≤ 1/48`), the normalised sum
`K^{-j} ∑_{k ≤ K} k^j e(x k + c k³)` equals the Euler–Maclaurin main part
`∫₀^K f + ½(f 0 + f K) + ∑_{s=1}^{M-1} B_{2s}/(2s)! (f^{(2s-1)}(K) - f^{(2s-1)}(0))`
up to an error `< ε`, where `f = cubicIntegrand K j x c`.  This is the pointwise (in `x`)
statement that is integrated against `F(K; a - x, b)` over `I₃` to obtain (4.4).
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset Set intervalIntegral
open scoped Nat

theorem cubicIntegrand_nat (K j : ℕ) (x c : ℝ) (k : ℕ) :
    cubicIntegrand K j x c (k : ℝ) =
      ((K : ℂ) ^ j)⁻¹ * (((k : ℕ) : ℂ) ^ j * unitPhase (x * (k : ℝ) + 0 * (k : ℝ) ^ 2 +
        c * (k : ℝ) ^ 3)) := by
  have h : c * (k : ℝ) ^ 3 + x * (k : ℝ) = x * (k : ℝ) + 0 * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3 := by
    ring
  unfold cubicIntegrand
  rw [h]
  push_cast
  ring

theorem sum_Icc_int_eq_sum_range (K : ℕ) (f : ℝ → ℂ) :
    ∑ n ∈ Icc (0 : ℤ) (K : ℤ), f (n : ℝ) = ∑ k ∈ range (K + 1), f (k : ℝ) := by
  refine Finset.sum_nbij' (fun n : ℤ => n.toNat) (fun k : ℕ => (k : ℤ)) ?_ ?_ ?_ ?_ ?_
  · intro n hn
    simp only [Finset.mem_Icc, Finset.mem_range] at hn ⊢
    omega
  · intro k hk
    simp only [Finset.mem_Icc, Finset.mem_range] at hk ⊢
    omega
  · intro n hn
    simp only [Finset.mem_Icc] at hn
    omega
  · intro k _
    simp
  · intro n hn
    simp only [Finset.mem_Icc] at hn
    have h := Int.toNat_of_nonneg hn.1
    have : ((n.toNat : ℕ) : ℝ) = (n : ℝ) := by exact_mod_cast h
    rw [this]

/-- **Euler–Maclaurin approximation of `K^{-j} ∑_{k ≤ K} k^j e(xk + ck³)`.** -/
theorem cubicSumW_eulerMaclaurin_approx (K j : ℕ) (hK : 4 ≤ K) (x c : ℝ) (hx : |x| ≤ 3 / 4)
    (hc : |c| * (K : ℝ) ^ 2 ≤ 1 / 48) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    {M : ℕ} (hM1 : 1 ≤ M) (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ))
    (hΛ : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4) :
    ‖((K : ℂ) ^ j)⁻¹ * cubicSumW (K + 1) j x 0 c -
      ((∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y) +
        (2 : ℝ)⁻¹ • cubicIntegrand K j x c 0 +
        (2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ) +
      ∑ s ∈ Ico 1 M, (bernoulli (2 * s) / (2 * s)! : ℝ) •
        (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Icc (0 : ℝ) K) (K : ℝ) -
          iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Icc (0 : ℝ) K) 0))‖ < ε := by
  have hEM := cubicIntegrand_eulerMaclaurin K j x c hM1
  have hrem := cubicIntegrand_em_remainder_lt K j hK x c hx hc hε0 hε1 hM1 hM hΛ
  simp only [Int.cast_zero, Int.cast_natCast] at hEM
  have hS : ((K : ℂ) ^ j)⁻¹ * cubicSumW (K + 1) j x 0 c =
      ∑ n ∈ Icc (0 : ℤ) (K : ℤ), cubicIntegrand K j x c (n : ℝ) := by
    rw [sum_Icc_int_eq_sum_range K (cubicIntegrand K j x c)]
    unfold cubicSumW
    rw [Finset.mul_sum]
    exact (sum_congr rfl fun k _ => (cubicIntegrand_nat K j x c k).symm)
  rw [hS, hEM, add_sub_cancel_left]
  exact hrem

end ThreeTen
end DirichletDivisor
