module

public import Mathlib
public import DirichletDivisor.FrequencyLocalized.CubicEnvelope
public import DirichletDivisor.FrequencyLocalized.CubicTaylorTail
public import DirichletDivisor.FrequencyLocalized.LowMode

@[expose] public section

set_option linter.style.whitespace false

/-!
# Low-mode envelope: `q₃ = 0`, `|δ₃| ≤ L`

For `h ≤ L` the cubic key is not rounded (`q₃ = 0`), so the cubic residual coefficient `δ₃` is
`-hNK³/B⁴` with `|δ₃| ≤ L` (`low_cubic_phase_le`) instead of `≤ 1/2`.  These are the
`cubicResidualModel_weightedTaylor_error` / `cubicShell_weightedTaylor_error_J8` analogues with the
phase bound `J + 3` replaced by `J + 2 + L` and Taylor order enlarged by `56 L + 560`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Uniform bound on the geometric truncation when `|δ₃| ≤ Lam`. -/
theorem abs_cubicResidualGeometricTruncation_le_low
    (J : ℕ) (δ₁ δ₂ δ₃ lam β t Lam : ℝ)
    (hδ₁ : |δ₁| ≤ 1 / 2) (hδ₂ : |δ₂| ≤ 1 / 2) (hδ₃ : |δ₃| ≤ Lam)
    (hlam : 0 ≤ lam) (hlam1 : lam ≤ 1) (hβ : |β| ≤ 1)
    (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1) :
    |cubicResidualGeometricTruncation J δ₁ δ₂ δ₃ lam β t| ≤ (J : ℝ) + 2 + Lam := by
  have hLam0 : 0 ≤ Lam := (abs_nonneg _).trans hδ₃
  have hkernel := abs_reciprocalGeometricKernelSum_le J lam t hlam hlam1 ht₀ ht₁
  have ht₂ : t ^ 2 ≤ 1 := pow_le_one₀ ht₀ ht₁
  have ht₃ : t ^ 3 ≤ 1 := pow_le_one₀ ht₀ ht₁
  have ht₄ : t ^ 4 ≤ 1 := pow_le_one₀ ht₀ ht₁
  have hδ₁term : |δ₁ * t| ≤ 1 / 2 := by
    rw [abs_mul, abs_of_nonneg ht₀]
    calc |δ₁| * t ≤ (1 / 2) * t := mul_le_mul_of_nonneg_right hδ₁ ht₀
      _ ≤ 1 / 2 := by nlinarith
  have hδ₂term : |δ₂ * t ^ 2| ≤ 1 / 2 := by
    rw [abs_mul, abs_pow, abs_of_nonneg ht₀]
    calc |δ₂| * t ^ 2 ≤ (1 / 2) * t ^ 2 := mul_le_mul_of_nonneg_right hδ₂ (by positivity)
      _ ≤ 1 / 2 := by nlinarith
  have hδ₃term : |δ₃ * t ^ 3| ≤ Lam := by
    rw [abs_mul, abs_pow, abs_of_nonneg ht₀]
    calc |δ₃| * t ^ 3 ≤ Lam * t ^ 3 := mul_le_mul_of_nonneg_right hδ₃ (by positivity)
      _ ≤ Lam * 1 := mul_le_mul_of_nonneg_left ht₃ hLam0
      _ = Lam := mul_one _
  have hβterm : |β| * t ^ 4 ≤ 1 := by
    calc |β| * t ^ 4 ≤ 1 * 1 := mul_le_mul hβ ht₄ (pow_nonneg ht₀ 4) (by norm_num)
      _ = 1 := by ring
  have hquartic :
      |β * t ^ 4 * (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)| ≤ ((J + 1 : ℕ) : ℝ) := by
    rw [abs_mul, abs_mul, abs_of_nonneg (pow_nonneg ht₀ 4)]
    calc |β| * t ^ 4 * |∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j|
        ≤ 1 * ((J + 1 : ℕ) : ℝ) := mul_le_mul hβterm hkernel (abs_nonneg _) (by norm_num)
      _ = ((J + 1 : ℕ) : ℝ) := by ring
  have hq : ((J + 1 : ℕ) : ℝ) = (J : ℝ) + 1 := by push_cast; ring
  rw [hq] at hquartic
  obtain ⟨a1, a2⟩ := abs_le.mp hδ₁term
  obtain ⟨b1, b2⟩ := abs_le.mp hδ₂term
  obtain ⟨c1, c2⟩ := abs_le.mp hδ₃term
  obtain ⟨d1, d2⟩ := abs_le.mp hquartic
  unfold cubicResidualGeometricTruncation
  apply abs_le.mpr
  constructor <;> linarith

/-- Weighted Taylor error with `|δ₃| ≤ Lam`. -/
theorem cubicResidualModel_weightedTaylor_error_low
    (J M : ℕ) (B K δ₁ δ₂ δ₃ lam β t Lam : ℝ) (hLam0 : 0 ≤ Lam)
    (hB : 0 ≤ B) (hK : 0 ≤ K)
    (hδ₁ : |δ₁| ≤ 1 / 2) (hδ₂ : |δ₂| ≤ 1 / 2) (hδ₃ : |δ₃| ≤ Lam)
    (hlam : 0 ≤ lam) (hlam1 : lam ≤ 1) (hβ : |β| ≤ 1)
    (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1)
    (hphase : 2 * Real.pi * |β| * lam ^ (J + 1) ≤ 1)
    (hTaylor : 2 * Real.pi * ((J : ℝ) + 2 + Lam) / ((M : ℝ) + 2) ≤ 1 / 2) :
    ‖((B + K * t : ℝ) : ℂ) * unitPhase (cubicResidualModel δ₁ δ₂ δ₃ lam β t) -
      (weightedTaylorPolynomial (cubicResidualGeometricPolynomial J δ₁ δ₂ δ₃ lam β)
        M B K).eval (t : ℂ)‖ ≤
      (B + K * t) *
        (4 * Real.pi * |β| * lam ^ (J + 1) +
          2 * (2 * Real.pi * ((J : ℝ) + 2 + Lam)) ^ (M + 1) / (Nat.factorial (M + 1) : ℝ)) := by
  let x := cubicResidualModel δ₁ δ₂ δ₃ lam β t
  let y := cubicResidualGeometricTruncation J δ₁ δ₂ δ₃ lam β t
  have hxy : |x - y| ≤ |β| * lam ^ (J + 1) := by
    dsimp [x, y]
    exact abs_cubicResidualModel_sub_geometricTruncation_le J δ₁ δ₂ δ₃ lam β t hlam ht₀ ht₁
  have hphaseUpper :
      ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ ≤ 2 * Real.pi * (|β| * lam ^ (J + 1)) := by
    rw [norm_two_pi_I_mul_real]
    exact mul_le_mul_of_nonneg_left hxy (by positivity)
  have hphaseNorm : ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ ≤ 1 :=
    hphaseUpper.trans (by
      calc 2 * Real.pi * (|β| * lam ^ (J + 1)) = 2 * Real.pi * |β| * lam ^ (J + 1) := by ring
        _ ≤ 1 := hphase)
  have hyabs' : |y| ≤ (J : ℝ) + 2 + Lam := by
    dsimp [y]
    exact abs_cubicResidualGeometricTruncation_le_low J δ₁ δ₂ δ₃ lam β t Lam hδ₁ hδ₂ hδ₃ hlam hlam1 hβ
      ht₀ ht₁
  have hyNorm : ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ≤ 2 * Real.pi * ((J : ℝ) + 2 + Lam) := by
    rw [norm_two_pi_I_mul_real]
    exact mul_le_mul_of_nonneg_left hyabs' (by positivity)
  have hdenCast : (((M + 1).succ : ℕ) : ℝ) = (M : ℝ) + 2 := by push_cast; ring
  have hTaylorRatio :
      ‖2 * Real.pi * Complex.I * (y : ℂ)‖ / (((M + 1).succ : ℕ) : ℝ) ≤ 1 / 2 := by
    rw [hdenCast]
    calc ‖2 * Real.pi * Complex.I * (y : ℂ)‖ / ((M : ℝ) + 2)
        ≤ 2 * Real.pi * ((J : ℝ) + 2 + Lam) / ((M : ℝ) + 2) :=
          div_le_div_of_nonneg_right hyNorm (by positivity)
      _ ≤ 1 / 2 := hTaylor
  have hTaylorRaw := norm_unitPhase_sub_taylor_le_of_phase_error (M + 1) x y hphaseNorm hTaylorRatio
  have hpow : ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ^ (M + 1) ≤
      (2 * Real.pi * ((J : ℝ) + 2 + Lam)) ^ (M + 1) := by gcongr
  have hdiv : ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ^ (M + 1) / (Nat.factorial (M + 1) : ℝ) ≤
      (2 * Real.pi * ((J : ℝ) + 2 + Lam)) ^ (M + 1) / (Nat.factorial (M + 1) : ℝ) :=
    div_le_div_of_nonneg_right hpow (by positivity)
  have hTaylorError : ‖unitPhase x - unitPhaseTaylor (M + 1) y‖ ≤
      4 * Real.pi * |β| * lam ^ (J + 1) +
        2 * (2 * Real.pi * ((J : ℝ) + 2 + Lam)) ^ (M + 1) / (Nat.factorial (M + 1) : ℝ) := by
    calc ‖unitPhase x - unitPhaseTaylor (M + 1) y‖
        ≤ 2 * ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ +
          ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ^ (M + 1) / (Nat.factorial (M + 1) : ℝ) * 2 :=
          hTaylorRaw
      _ ≤ 2 * (2 * Real.pi * (|β| * lam ^ (J + 1))) +
          (2 * Real.pi * ((J : ℝ) + 2 + Lam)) ^ (M + 1) / (Nat.factorial (M + 1) : ℝ) * 2 := by
          linarith
      _ = 4 * Real.pi * |β| * lam ^ (J + 1) +
          2 * (2 * Real.pi * ((J : ℝ) + 2 + Lam)) ^ (M + 1) / (Nat.factorial (M + 1) : ℝ) := by ring
  have hweight : 0 ≤ B + K * t := add_nonneg hB (mul_nonneg hK ht₀)
  calc ‖((B + K * t : ℝ) : ℂ) * unitPhase x -
        (weightedTaylorPolynomial (cubicResidualGeometricPolynomial J δ₁ δ₂ δ₃ lam β)
          M B K).eval (t : ℂ)‖
      = ‖((B + K * t : ℝ) : ℂ) * (unitPhase x - unitPhaseTaylor (M + 1) y)‖ := by
          rw [weightedTaylorPolynomial_eval, cubicResidualGeometricPolynomial_eval]
          congr 1
          ring
    _ = (B + K * t) * ‖unitPhase x - unitPhaseTaylor (M + 1) y‖ := by
          rw [norm_mul, Complex.norm_of_nonneg hweight]
    _ ≤ (B + K * t) * (4 * Real.pi * |β| * lam ^ (J + 1) +
          2 * (2 * Real.pi * ((J : ℝ) + 2 + Lam)) ^ (M + 1) / (Nat.factorial (M + 1) : ℝ)) :=
          mul_le_mul_of_nonneg_left hTaylorError hweight

/-- Low-band envelope Taylor order: `lowEnvOrder N L + 1 = 56 L + 2 (log₂ N + 1) + 560`. -/
def lowEnvOrder (N L : ℕ) : ℕ := lowTaylorOrder N L + 559

theorem lowEnvOrder_succ (N L : ℕ) : lowEnvOrder N L + 1 = lowTaylorOrder N L + 560 := by
  unfold lowEnvOrder
  omega

theorem lowEnvOrder_cast (N L : ℕ) :
    (lowEnvOrder N L : ℝ) = 561 + 56 * (L : ℝ) + 2 * (Nat.log 2 N : ℝ) := by
  unfold lowEnvOrder lowTaylorOrder
  push_cast
  ring

/-- Pointwise `N^-2` weighted-envelope error on a shell for the low band (`J = 8`,
`|δ₃| ≤ L`).  Same conclusion as `cubicShell_weightedTaylor_error_J8`. -/
theorem cubicShell_weightedTaylor_error_J8_low
    (N L : ℕ) (B Kr δ₁ δ₂ δ₃ lam β t : ℝ)
    (hN : 2 ^ 36 ≤ N) (hB : 0 ≤ B) (hK : 0 ≤ Kr)
    (hδ₁ : |δ₁| ≤ 1 / 2) (hδ₂ : |δ₂| ≤ 1 / 2) (hδ₃ : |δ₃| ≤ (L : ℝ))
    (hlam : 0 ≤ lam) (hlamR : lam ≤ 1 / cubicScale N) (hβ : |β| ≤ 1 / 32)
    (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1) :
    ‖((B + Kr * t : ℝ) : ℂ) * unitPhase (cubicResidualModel δ₁ δ₂ δ₃ lam β t) -
      (weightedTaylorPolynomial (cubicResidualGeometricPolynomial 8 δ₁ δ₂ δ₃ lam β)
        (lowEnvOrder N L) B Kr).eval (t : ℂ)‖ ≤
      (B + Kr * t) * ((4 * Real.pi + 2) / (N : ℝ) ^ 2) := by
  have hNpos : 0 < N := lt_of_lt_of_le (by positivity) hN
  have hRge := one_le_cubicScale N hNpos
  have hRpos := cubicScale_pos N hNpos
  have hL0 : (0 : ℝ) ≤ (L : ℝ) := Nat.cast_nonneg _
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
  have h8 : (((8 : ℕ) : ℝ)) = 8 := by norm_num
  have hpi4 := Real.pi_lt_four
  have hA : 2 * Real.pi * (((8 : ℕ) : ℝ) + 2 + (L : ℝ)) ≤ 80 + 8 * (L : ℝ) := by
    rw [h8]
    nlinarith [mul_nonneg (sub_nonneg.2 hpi4.le) (by positivity : (0 : ℝ) ≤ 10 + (L : ℝ))]
  have hA0 : 0 ≤ 2 * Real.pi * (((8 : ℕ) : ℝ) + 2 + (L : ℝ)) := by positivity
  have hTaylor : 2 * Real.pi * (((8 : ℕ) : ℝ) + 2 + (L : ℝ)) / ((lowEnvOrder N L : ℝ) + 2)
      ≤ 1 / 2 := by
    rw [lowEnvOrder_cast, div_le_iff₀ (by positivity)]
    have hlg : (0 : ℝ) ≤ (Nat.log 2 N : ℝ) := Nat.cast_nonneg _
    exact hA.trans (by linarith)
  have hbase := cubicResidualModel_weightedTaylor_error_low 8 (lowEnvOrder N L) B Kr
    δ₁ δ₂ δ₃ lam β t (L : ℝ) hL0 hB hK hδ₁ hδ₂ hδ₃ hlam hlam1 hβ1 ht₀ ht₁ hphase hTaylor
  -- factorial tail: `2 a^(M+1)/(M+1)! ≤ 2/N²`
  have hT7 : 7 * (2 * Real.pi * (((8 : ℕ) : ℝ) + 2 + (L : ℝ))) ≤ ((lowEnvOrder N L + 1 : ℕ) : ℝ) := by
    have hc : ((lowEnvOrder N L + 1 : ℕ) : ℝ) = (lowEnvOrder N L : ℝ) + 1 := by
      push_cast
      ring
    rw [hc, lowEnvOrder_cast]
    have hlg : (0 : ℝ) ≤ (Nat.log 2 N : ℝ) := Nat.cast_nonneg _
    exact (mul_le_mul_of_nonneg_left hA (by norm_num : (0 : ℝ) ≤ 7)).trans (by linarith)
  have hhalf := pow_div_factorial_le_half_pow _ hA0 (lowEnvOrder N L + 1) hT7
  have hpowN : (N : ℝ) ^ 2 ≤ (2 : ℝ) ^ (lowEnvOrder N L + 1) := by
    have h1 := lowTaylorOrder_power_bound N L
    have h2 : 2 ^ lowTaylorOrder N L ≤ 2 ^ (lowEnvOrder N L + 1) :=
      Nat.pow_le_pow_right (by norm_num) (by rw [lowEnvOrder_succ]; omega)
    exact_mod_cast h1.trans h2
  have hNr : (0 : ℝ) < (N : ℝ) ^ 2 := by positivity
  have hq : (1 / 2 : ℝ) ^ (lowEnvOrder N L + 1) ≤ 1 / (N : ℝ) ^ 2 := by
    rw [one_div_pow]
    exact one_div_le_one_div_of_le hNr hpowN
  have htail : 2 * (2 * Real.pi * (((8 : ℕ) : ℝ) + 2 + (L : ℝ))) ^ (lowEnvOrder N L + 1)
      / (Nat.factorial (lowEnvOrder N L + 1) : ℝ) ≤ 2 / (N : ℝ) ^ 2 := by
    calc 2 * (2 * Real.pi * (((8 : ℕ) : ℝ) + 2 + (L : ℝ))) ^ (lowEnvOrder N L + 1)
          / (Nat.factorial (lowEnvOrder N L + 1) : ℝ)
        = 2 * ((2 * Real.pi * (((8 : ℕ) : ℝ) + 2 + (L : ℝ))) ^ (lowEnvOrder N L + 1)
          / (Nat.factorial (lowEnvOrder N L + 1) : ℝ)) := by ring
      _ ≤ 2 * (1 / 2 : ℝ) ^ (lowEnvOrder N L + 1) :=
          mul_le_mul_of_nonneg_left hhalf (by norm_num)
      _ ≤ 2 * (1 / (N : ℝ) ^ 2) := mul_le_mul_of_nonneg_left hq (by norm_num)
      _ = 2 / (N : ℝ) ^ 2 := by ring
  have hgeom : 4 * Real.pi * |β| * lam ^ (8 + 1) ≤ 4 * Real.pi / (N : ℝ) ^ 2 := by
    calc 4 * Real.pi * |β| * lam ^ (8 + 1) = 4 * Real.pi * (|β| * lam ^ (8 + 1)) := by ring
      _ ≤ 4 * Real.pi * (1 * (1 / (N : ℝ) ^ 2)) := by
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          exact mul_le_mul hβ1 hlam9 (pow_nonneg hlam _) (by norm_num)
      _ = 4 * Real.pi / (N : ℝ) ^ 2 := by ring
  have hweight : 0 ≤ B + Kr * t := add_nonneg hB (mul_nonneg hK ht₀)
  calc _ ≤ (B + Kr * t) * (4 * Real.pi * |β| * lam ^ (8 + 1) +
          2 * (2 * Real.pi * (((8 : ℕ) : ℝ) + 2 + (L : ℝ))) ^ (lowEnvOrder N L + 1) /
            (Nat.factorial (lowEnvOrder N L + 1) : ℝ)) := hbase
    _ ≤ (B + Kr * t) * ((4 * Real.pi + 2) / (N : ℝ) ^ 2) := by
        apply mul_le_mul_of_nonneg_left _ hweight
        calc _ ≤ 4 * Real.pi / (N : ℝ) ^ 2 + 2 / (N : ℝ) ^ 2 := add_le_add hgeom htail
          _ = (4 * Real.pi + 2) / (N : ℝ) ^ 2 := by ring

end ThreeTen
end DirichletDivisor
