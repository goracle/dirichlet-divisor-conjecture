module

public import DirichletDivisor.FrequencyLocalized.CubicEMRemainder

@[expose] public section

set_option linter.style.whitespace false

/-!
# Choice of `M` in the cubic Euler–Maclaurin step (Hiary Lemma 5.2, second part)

If `M ≥ 8 log(K/ε)`, `|x| ≤ 3/4`, `|c| K² ≤ 1/48`, `K ≥ 4`, `4M + j ≤ K/4` (our explicit stand-in
for Hiary's `K > Λ(K, j, ε)`) and `0 < ε < e⁻¹`, then the Euler–Maclaurin remainder of
`cubicIntegrand` is `< ε`.  Numerics: the base ratio `B/(2π) ≤ 43/50 ≤ e^{-7/50}`, so the
remainder is `≤ 8 K exp(-(56/25) log(K/ε)) ≤ 8 ε²/K < ε`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset Set intervalIntegral
open scoped Nat

theorem cubic_em_numeric (K j : ℕ) (hK : 4 ≤ K) (x c : ℝ) (hx : |x| ≤ 3 / 4)
    (hc : |c| * (K : ℝ) ^ 2 ≤ 1 / 48) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    {M : ℕ} (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ))
    (hΛ : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4) :
    8 / (2 * Real.pi) ^ (2 * M) * ((K : ℝ) *
        (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) + (2 * ((2 * M : ℕ) : ℝ) + j) / (K : ℝ)) ^
          (2 * M)) < ε := by
  have hKr : (4 : ℝ) ≤ K := by exact_mod_cast hK
  have hKpos : (0 : ℝ) < K := by linarith
  have hpi3 := Real.pi_gt_three
  have hpipos : 0 < 2 * Real.pi := by positivity
  have hexp1 : Real.exp (-1) ≤ 1 / 2 := by
    have hm : Real.exp (-1) * Real.exp 1 = 1 := by rw [← Real.exp_add]; simp
    have h2 : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
    nlinarith [Real.exp_pos (-1)]
  have hε2 : ε < 1 / 2 := lt_of_lt_of_le hε1 hexp1
  set B : ℝ := 2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) +
    (2 * ((2 * M : ℕ) : ℝ) + j) / (K : ℝ) with hB
  have hs : (2 * ((2 * M : ℕ) : ℝ) + j) / (K : ℝ) ≤ 1 / 4 := by
    rw [div_le_iff₀ hKpos]
    push_cast
    linarith
  have h1 : |x| + 3 * |c| * (K : ℝ) ^ 2 ≤ 13 / 16 := by linarith
  have h2 := mul_le_mul_of_nonneg_left h1 hpipos.le
  have hBle : B ≤ 2 * Real.pi * (43 / 50) := by
    rw [hB]
    linarith
  have hBnn : 0 ≤ B := by positivity
  have hr : B / (2 * Real.pi) ≤ 43 / 50 := by
    rw [div_le_iff₀ hpipos]
    linarith
  have hr0 : 0 ≤ B / (2 * Real.pi) := by positivity
  have hexpr : 8 / (2 * Real.pi) ^ (2 * M) * ((K : ℝ) * B ^ (2 * M)) =
      8 * (K : ℝ) * (B / (2 * Real.pi)) ^ (2 * M) := by
    rw [div_pow]
    ring
  have hL : 0 ≤ Real.log ((K : ℝ) / ε) := by
    apply Real.log_nonneg
    rw [le_div_iff₀ hε0]
    linarith
  have hexpL : Real.exp (-Real.log ((K : ℝ) / ε)) = ε / K := by
    rw [Real.exp_neg, Real.exp_log (by positivity), inv_div]
  have hbase : (43 / 50 : ℝ) ≤ Real.exp (-(7 / 50)) := by
    have := Real.one_sub_le_exp_neg (7 / 50 : ℝ)
    linarith
  have hpow : (B / (2 * Real.pi)) ^ (2 * M) ≤ (ε / K) ^ 2 := by
    calc (B / (2 * Real.pi)) ^ (2 * M) ≤ (43 / 50 : ℝ) ^ (2 * M) :=
          pow_le_pow_left₀ hr0 hr _
      _ ≤ Real.exp (-(7 / 50)) ^ (2 * M) := pow_le_pow_left₀ (by norm_num) hbase _
      _ = Real.exp (((2 * M : ℕ) : ℝ) * (-(7 / 50))) := (Real.exp_nat_mul _ _).symm
      _ ≤ Real.exp (-(56 / 25) * Real.log ((K : ℝ) / ε)) := by
          apply Real.exp_le_exp.2
          push_cast
          linarith
      _ = Real.exp (-Real.log ((K : ℝ) / ε)) ^ 2 *
            Real.exp (-(6 / 25) * Real.log ((K : ℝ) / ε)) := by
          rw [sq, ← Real.exp_add, ← Real.exp_add]
          congr 1
          ring
      _ ≤ Real.exp (-Real.log ((K : ℝ) / ε)) ^ 2 * 1 := by
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          apply Real.exp_le_one_iff.2
          nlinarith
      _ = (ε / K) ^ 2 := by rw [mul_one, hexpL]
  rw [hexpr]
  calc 8 * (K : ℝ) * (B / (2 * Real.pi)) ^ (2 * M) ≤ 8 * (K : ℝ) * (ε / K) ^ 2 :=
        mul_le_mul_of_nonneg_left hpow (by positivity)
    _ = 8 * ε ^ 2 / K := by field_simp
    _ < ε := by
        rw [div_lt_iff₀ hKpos]
        nlinarith

/-- **Hiary Lemma 5.2 (remainder `< ε`)**, for `cubicIntegrand`. -/
theorem cubicIntegrand_em_remainder_lt (K j : ℕ) (hK : 4 ≤ K) (x c : ℝ) (hx : |x| ≤ 3 / 4)
    (hc : |c| * (K : ℝ) ^ 2 ≤ 1 / 48) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    {M : ℕ} (hM1 : 1 ≤ M) (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ))
    (hΛ : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4) :
    ‖∫ y in (0 : ℝ)..(K : ℝ),
        ((bernoulli (2 * M) - bernoulliFun (2 * M) (Int.fract y)) / (2 * M)! : ℝ) •
          iteratedDerivWithin (2 * M) (cubicIntegrand K j x c) (Icc (0 : ℝ) K) y‖ < ε :=
  lt_of_le_of_lt (cubicIntegrand_em_remainder_le K j (by omega) x c hM1)
    (cubic_em_numeric K j hK x c hx hc hε0 hε1 hM hΛ)

end ThreeTen
end DirichletDivisor
