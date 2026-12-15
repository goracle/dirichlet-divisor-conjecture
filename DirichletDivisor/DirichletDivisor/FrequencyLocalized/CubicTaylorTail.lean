module

public import DirichletDivisor.ThreeTen.ReciprocalTaylorTail
public import DirichletDivisor.FrequencyLocalized.CubicEnvelope
public import DirichletDivisor.FrequencyLocalized.CubicParameters

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-! # Fixed geometric order `J = 8` and logarithmic Taylor order for cubic shells

On a cubic shell `lam ≤ 1/R = N^(-7/30)` and `|β| ≤ 1/32`, so `lam^9 ≤ N^(-21/10) ≤ N^(-2)`.
The Taylor order is `M = 639 + 2(⌊log₂ N⌋ + 1)`; the Taylor constant is `2π(8+3) = 22π`. -/

def cubicTaylorOrder (N : ℕ) : ℕ := 639 + 2 * (Nat.log 2 N + 1)

theorem cubicTaylorOrder_large (N : ℕ) : 640 ≤ cubicTaylorOrder N + 1 := by
  unfold cubicTaylorOrder
  omega

theorem cubicTaylorOrder_power_bound (N : ℕ) : N ^ 2 ≤ 2 ^ (cubicTaylorOrder N + 1) := by
  calc N ^ 2 ≤ 2 ^ (reciprocalShellTaylorOrder N + 1) :=
        reciprocalShellTaylorOrder_power_bound N
    _ ≤ 2 ^ (cubicTaylorOrder N + 1) :=
        Nat.pow_le_pow_right (by norm_num) (by
          unfold reciprocalShellTaylorOrder cubicTaylorOrder
          omega)

theorem cubicShellTaylorRatio_J8 (M : ℕ) (hM : 640 ≤ M + 1) :
    2 * Real.pi * (((8 : ℕ) : ℝ) + 3) / ((M : ℝ) + 2) ≤ 1 / 2 := by
  have hMreal : (640 : ℝ) ≤ (M : ℝ) + 1 := by exact_mod_cast hM
  have hden : 0 < (M : ℝ) + 2 := by positivity
  apply (div_le_iff₀ hden).2
  have hpi := Real.pi_lt_four
  have h8 : ((8 : ℕ) : ℝ) = 8 := by norm_num
  rw [h8]
  linarith

/-- `lam^9 ≤ 1/N²` when `lam ≤ 1/R`. -/
theorem cubic_lam_pow_nine_le (N : ℕ) (hN : 0 < N) (lam : ℝ) (hlam : 0 ≤ lam)
    (hlamR : lam ≤ 1 / cubicScale N) : lam ^ (8 + 1) ≤ 1 / (N : ℝ) ^ 2 := by
  have hN0 : (0 : ℝ) < N := by exact_mod_cast hN
  have hN1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hRpos := cubicScale_pos N hN
  have hR9 : (N : ℝ) ^ 2 ≤ cubicScale N ^ 9 := by
    have e : cubicScale N ^ 9 = (N : ℝ) ^ (21 / 10 : ℝ) := by
      unfold cubicScale
      rw [← Real.rpow_natCast, ← Real.rpow_mul hN0.le]
      norm_num
    rw [e]
    calc (N : ℝ) ^ 2 = (N : ℝ) ^ (2 : ℝ) := (Real.rpow_two _).symm
      _ ≤ (N : ℝ) ^ (21 / 10 : ℝ) := Real.rpow_le_rpow_of_exponent_le hN1 (by norm_num)
  have h1 : lam ^ 9 ≤ (1 / cubicScale N) ^ 9 := pow_le_pow_left₀ hlam hlamR 9
  have h2 : (1 / cubicScale N) ^ 9 = 1 / cubicScale N ^ 9 := by rw [div_pow, one_pow]
  have h3 : 1 / cubicScale N ^ 9 ≤ 1 / (N : ℝ) ^ 2 :=
    one_div_le_one_div_of_le (by positivity) hR9
  calc lam ^ (8 + 1) = lam ^ 9 := by norm_num
    _ ≤ _ := h1
    _ = _ := h2
    _ ≤ _ := h3

/-- Factorial tail for the fixed Taylor constant `22π`. -/
theorem cubicShellFactorialTail_le_inv_sq (N M : ℕ) (hN : 0 < N)
    (hMlarge : 640 ≤ M + 1) (hNpower : N ^ 2 ≤ 2 ^ (M + 1)) :
    2 * (2 * Real.pi * (((8 : ℕ) : ℝ) + 3)) ^ (M + 1) / (Nat.factorial (M + 1) : ℝ) ≤
      2 / (N : ℝ) ^ 2 := by
  have hc : 2 * Real.pi * (((8 : ℕ) : ℝ) + 3) = 22 * Real.pi := by push_cast; ring
  rw [hc]
  let n : ℕ := M + 1
  have hnlarge : (640 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hMlarge
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hE : Real.exp 1 < 3 := by
    have h := Real.exp_one_lt_d9
    linarith
  have hpi : Real.pi < 4 := Real.pi_lt_four
  have hCnonneg : 0 ≤ 22 * Real.pi := by positivity
  have hCbound : 22 * Real.pi ≤ 88 := by linarith
  have hnC : 2 * Real.exp 1 * (22 * Real.pi) ≤ (n : ℝ) := by
    calc 2 * Real.exp 1 * (22 * Real.pi) ≤ 2 * 3 * (22 * Real.pi) :=
          mul_le_mul_of_nonneg_right (by linarith) hCnonneg
      _ ≤ 2 * 3 * 88 := mul_le_mul_of_nonneg_left hCbound (by norm_num)
      _ ≤ (n : ℝ) := by linarith
  have hCsmall : 22 * Real.pi ≤ (n : ℝ) / (2 * Real.exp 1) :=
    (le_div_iff₀ (by positivity : (0 : ℝ) < 2 * Real.exp 1)).2
      (by rw [mul_comm (22 * Real.pi) (2 * Real.exp 1)]; exact hnC)
  have hpow : (22 * Real.pi) ^ n ≤ ((n : ℝ) / (2 * Real.exp 1)) ^ n :=
    pow_le_pow_left₀ hCnonneg hCsmall n
  have hdivBase : (n : ℝ) / (2 * Real.exp 1) = (1 / 2 : ℝ) * ((n : ℝ) / Real.exp 1) := by
    field_simp [(Real.exp_pos 1).ne']
    <;> ring
  have hdivEq : ((n : ℝ) / (2 * Real.exp 1)) ^ n =
      (1 / 2 : ℝ) ^ n * ((n : ℝ) / Real.exp 1) ^ n := by
    rw [hdivBase, mul_pow]
  have hfactorial : ((n : ℝ) / Real.exp 1) ^ n ≤ (Nat.factorial n : ℝ) :=
    DirichletDivisor.div_exp_pow_le_factorial n
  have hfactorial_pos : 0 < (Nat.factorial n : ℝ) := by exact_mod_cast Nat.factorial_pos n
  have hprod : (22 * Real.pi) ^ n ≤ (1 / 2 : ℝ) ^ n * (Nat.factorial n : ℝ) := by
    calc (22 * Real.pi) ^ n ≤ ((n : ℝ) / (2 * Real.exp 1)) ^ n := hpow
      _ = (1 / 2 : ℝ) ^ n * ((n : ℝ) / Real.exp 1) ^ n := hdivEq
      _ ≤ (1 / 2 : ℝ) ^ n * (Nat.factorial n : ℝ) :=
        mul_le_mul_of_nonneg_left hfactorial (by positivity)
  have hquot : (22 * Real.pi) ^ n / (Nat.factorial n : ℝ) ≤ (1 / 2 : ℝ) ^ n :=
    (div_le_iff₀ hfactorial_pos).2 hprod
  have hNpowerR : (N : ℝ) ^ 2 ≤ (2 : ℝ) ^ n := by exact_mod_cast hNpower
  have hInvPower : (1 / 2 : ℝ) ^ n ≤ 1 / (N : ℝ) ^ 2 := by
    rw [div_pow, one_pow]
    apply (div_le_div_iff₀ (by positivity) (by positivity)).2
    simpa only [one_mul, mul_one] using hNpowerR
  calc 2 * (22 * Real.pi) ^ n / (Nat.factorial n : ℝ)
      = 2 * ((22 * Real.pi) ^ n / (Nat.factorial n : ℝ)) := by ring
    _ ≤ 2 * (1 / 2 : ℝ) ^ n := mul_le_mul_of_nonneg_left hquot (by norm_num)
    _ ≤ 2 * (1 / (N : ℝ) ^ 2) := mul_le_mul_of_nonneg_left hInvPower (by norm_num)
    _ = 2 / (N : ℝ) ^ 2 := by ring

/-- Pointwise `N^-2` weighted-envelope error on a cubic shell (`J = 8`). -/
theorem cubicShell_weightedTaylor_error_J8
    (N : ℕ) (B Kr δ₁ δ₂ δ₃ lam β t : ℝ)
    (hN : 2 ^ 36 ≤ N) (hB : 0 ≤ B) (hK : 0 ≤ Kr)
    (hδ₁ : |δ₁| ≤ 1 / 2) (hδ₂ : |δ₂| ≤ 1 / 2) (hδ₃ : |δ₃| ≤ 1 / 2)
    (hlam : 0 ≤ lam) (hlamR : lam ≤ 1 / cubicScale N) (hβ : |β| ≤ 1 / 32)
    (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1) :
    ‖((B + Kr * t : ℝ) : ℂ) * unitPhase (cubicResidualModel δ₁ δ₂ δ₃ lam β t) -
      (weightedTaylorPolynomial (cubicResidualGeometricPolynomial 8 δ₁ δ₂ δ₃ lam β)
        (cubicTaylorOrder N) B Kr).eval (t : ℂ)‖ ≤
      (B + Kr * t) * ((4 * Real.pi + 2) / (N : ℝ) ^ 2) := by
  have hNpos : 0 < N := lt_of_lt_of_le (by positivity) hN
  have hRge := one_le_cubicScale N hNpos
  have hRpos := cubicScale_pos N hNpos
  have hlam1 : lam ≤ 1 := by
    have : 1 / cubicScale N ≤ 1 := by
      rw [div_le_one hRpos]; exact hRge
    linarith
  have hβ1 : |β| ≤ 1 := by linarith
  have hlam9 := cubic_lam_pow_nine_le N hNpos lam hlam hlamR
  have hphase : 2 * Real.pi * |β| * lam ^ (8 + 1) ≤ 1 := by
    have hlp : lam ^ (8 + 1) ≤ 1 := pow_le_one₀ hlam hlam1
    have hpi := Real.pi_lt_four
    have h0 : 0 ≤ lam ^ (8 + 1) := pow_nonneg hlam _
    have h1 : |β| * lam ^ (8 + 1) ≤ 1 / 32 := by
      calc |β| * lam ^ (8 + 1) ≤ (1 / 32) * 1 :=
            mul_le_mul hβ hlp h0 (by norm_num)
        _ = 1 / 32 := by ring
    calc 2 * Real.pi * |β| * lam ^ (8 + 1) = 2 * Real.pi * (|β| * lam ^ (8 + 1)) := by ring
      _ ≤ 2 * 4 * (1 / 32) := by
          apply mul_le_mul (by linarith) h1 (by positivity) (by norm_num)
      _ ≤ 1 := by norm_num
  have hTaylor : 2 * Real.pi * (((8 : ℕ) : ℝ) + 3) / ((cubicTaylorOrder N : ℝ) + 2) ≤ 1 / 2 :=
    cubicShellTaylorRatio_J8 _ (cubicTaylorOrder_large N)
  have hbase := cubicResidualModel_weightedTaylor_error 8 (cubicTaylorOrder N) B Kr
    δ₁ δ₂ δ₃ lam β t hB hK hδ₁ hδ₂ hδ₃ hlam hlam1 hβ1 ht₀ ht₁ hphase hTaylor
  have htail := cubicShellFactorialTail_le_inv_sq N (cubicTaylorOrder N) hNpos
    (cubicTaylorOrder_large N) (cubicTaylorOrder_power_bound N)
  have hgeom : 4 * Real.pi * |β| * lam ^ (8 + 1) ≤ 4 * Real.pi / (N : ℝ) ^ 2 := by
    have hN2 : 0 < (N : ℝ) ^ 2 := by positivity
    calc 4 * Real.pi * |β| * lam ^ (8 + 1) = 4 * Real.pi * (|β| * lam ^ (8 + 1)) := by ring
      _ ≤ 4 * Real.pi * (1 * (1 / (N : ℝ) ^ 2)) := by
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          exact mul_le_mul hβ1 hlam9 (pow_nonneg hlam _) (by norm_num)
      _ = 4 * Real.pi / (N : ℝ) ^ 2 := by ring
  have hweight : 0 ≤ B + Kr * t := add_nonneg hB (mul_nonneg hK ht₀)
  calc _ ≤ (B + Kr * t) * (4 * Real.pi * |β| * lam ^ (8 + 1) +
          2 * (2 * Real.pi * (((8 : ℕ) : ℝ) + 3)) ^ (cubicTaylorOrder N + 1) /
            (Nat.factorial (cubicTaylorOrder N + 1) : ℝ)) := hbase
    _ ≤ (B + Kr * t) * ((4 * Real.pi + 2) / (N : ℝ) ^ 2) := by
        apply mul_le_mul_of_nonneg_left _ hweight
        calc _ ≤ 4 * Real.pi / (N : ℝ) ^ 2 + 2 / (N : ℝ) ^ 2 := add_le_add hgeom htail
          _ = (4 * Real.pi + 2) / (N : ℝ) ^ 2 := by ring

/-- Degree of the cubic weighted moment polynomial: `1 + M·(8+4)`, affine in `log₂ N`. -/
theorem cubicShellTaylorDegree_eq_log (N : ℕ) :
    1 + cubicTaylorOrder N * (8 + 4) = 7693 + 24 * Nat.log 2 N := by
  unfold cubicTaylorOrder
  omega

end ThreeTen
end DirichletDivisor
