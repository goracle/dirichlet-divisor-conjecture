module

public import DirichletDivisor.FrequencyLocalized.ThetaRemBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# WP1: the degenerate level `τ' = 0`

When `τ' = 0` the level's sum is the geometric series `Σ_{k<n} e(z'k)` with `0 < |z'| ≤ 1/2`
(`z' = 0` is the pole case); its modulus is `≤ 1/(2|z'|)`, so a degenerate level can be evaluated
in closed form (`thetaSum_zero_tau_closed`) or simply bounded.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem thetaSum_zero_tau_closed (n : ℕ) (z : ℝ) (hz : unitPhase z ≠ 1) :
    thetaSum n z 0 = (unitPhase z ^ n - 1) / (unitPhase z - 1) := by
  have : thetaSum n z 0 = ∑ k ∈ range n, unitPhase z ^ k := by
    unfold thetaSum
    refine sum_congr rfl fun k _ => ?_
    rw [zero_mul, add_zero, ← unitPhase_nat_mul, mul_comm]
  rw [this, geom_sum_eq hz]

theorem norm_unitPhase_sub_one (z : ℝ) : ‖unitPhase z - 1‖ = 2 * |Real.sin (Real.pi * z)| := by
  unfold unitPhase
  have : (2 * Real.pi * Complex.I * (z : ℂ)) = Complex.I * ((2 * Real.pi * z : ℝ) : ℂ) := by
    push_cast; ring
  rw [this, Complex.norm_exp_I_mul_ofReal_sub_one, Real.norm_eq_abs, abs_mul, abs_two]
  congr 2
  ring_nf

theorem norm_thetaSum_zero_tau_le (n : ℕ) (z : ℝ) (hz0 : z ≠ 0) (hz : |z| ≤ 1 / 2) :
    ‖thetaSum n z 0‖ ≤ 1 / (2 * |z|) := by
  have hsin : 2 * |z| ≤ |Real.sin (Real.pi * z)| := by
    have hz' := abs_le.mp hz
    rcases le_or_gt 0 z with h0 | h0
    · have := Real.mul_le_sin (x := Real.pi * z) (by positivity) (by nlinarith [Real.pi_pos])
      rw [abs_of_nonneg h0, abs_of_nonneg (le_trans (by positivity) this)]
      have h2 : 2 / Real.pi * (Real.pi * z) = 2 * z := by field_simp
      linarith
    · have := Real.mul_le_sin (x := Real.pi * -z) (by nlinarith [Real.pi_pos]) (by nlinarith [Real.pi_pos])
      rw [abs_of_neg h0, ← abs_neg (Real.sin (Real.pi * z))]
      have e : -Real.sin (Real.pi * z) = Real.sin (Real.pi * -z) := by rw [mul_neg, Real.sin_neg]
      have h2 : 2 / Real.pi * (Real.pi * -z) = 2 * -z := by field_simp
      have hn : 0 ≤ Real.sin (Real.pi * -z) := by linarith
      rw [e, abs_of_nonneg hn]
      linarith
  have hpos : 0 < |z| := abs_pos.mpr hz0
  have hne : unitPhase z ≠ 1 := by
    intro h
    have := norm_unitPhase_sub_one z
    rw [h, sub_self, norm_zero] at this
    nlinarith
  rw [thetaSum_zero_tau_closed n z hne, norm_div]
  have hd : 4 * |z| ≤ ‖unitPhase z - 1‖ := by rw [norm_unitPhase_sub_one]; linarith
  have hnum : ‖unitPhase z ^ n - 1‖ ≤ 2 := by
    refine (norm_sub_le _ _).trans ?_
    rw [norm_pow, unitPhase_norm]; simp; norm_num
  rw [div_le_div_iff₀ (by linarith) (by positivity)]
  nlinarith [norm_nonneg (unitPhase z ^ n - 1)]

end ThreeTen
end DirichletDivisor

namespace DirichletDivisor
namespace ThreeTen

/-- **(M, n_L) conditions for the small-β branch.** -/
theorem sched_beta_le_of_cond (s0 : RecipState) (n0 L : ℕ) (hL : 0 < schedLens s0 n0 L) (Λ : ℝ)
    (h : (|s0.2.1| * (n0 : ℝ)) ^ 2 ≤ 3 * Λ * (schedLens s0 n0 L : ℝ) ^ 2) :
    |schedB s0 L| ≤ Λ := by
  refine (sched_beta_abs_le s0 n0 L hL).trans ?_
  have hn : (0 : ℝ) < (schedLens s0 n0 L : ℝ) := by exact_mod_cast hL
  rw [div_le_iff₀ (by positivity)]
  nlinarith

/-- **(M, n_L) conditions for the large-β branch** (`4√|β| ≤ K`, `θ = 1`): `16 M² ≤ 3 K² n_L²`. -/
theorem sched_four_sqrt_beta_le (s0 : RecipState) (n0 L : ℕ) (hL : 0 < schedLens s0 n0 L) (K : ℝ)
    (hK : 0 ≤ K)
    (h : 16 * (|s0.2.1| * (n0 : ℝ)) ^ 2 ≤ 3 * K ^ 2 * (schedLens s0 n0 L : ℝ) ^ 2) :
    4 * Real.sqrt |schedB s0 L| ≤ K := by
  have hb := sched_beta_abs_le s0 n0 L hL
  have hn : (0 : ℝ) < (schedLens s0 n0 L : ℝ) := by exact_mod_cast hL
  have h2 : 16 * |schedB s0 L| ≤ K ^ 2 := by
    have : |schedB s0 L| * (3 * (schedLens s0 n0 L : ℝ) ^ 2) ≤ (|s0.2.1| * (n0 : ℝ)) ^ 2 :=
      (le_div_iff₀ (by positivity)).mp hb
    by_contra hc
    have hc' := not_le.mp hc
    nlinarith [mul_lt_mul_of_pos_right hc' (by positivity : (0 : ℝ) < 3 * (schedLens s0 n0 L : ℝ) ^ 2)]
  have : Real.sqrt (16 * |schedB s0 L|) ≤ K := Real.sqrt_le_iff.mpr ⟨hK, h2⟩
  rwa [Real.sqrt_mul (by norm_num), show Real.sqrt 16 = 4 by
    rw [show (16 : ℝ) = 4 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]] at this

end ThreeTen
end DirichletDivisor
