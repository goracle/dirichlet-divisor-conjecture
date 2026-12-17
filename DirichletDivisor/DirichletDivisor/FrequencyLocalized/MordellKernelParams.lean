module

public import DirichletDivisor.FrequencyLocalized.MordellKernelEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# Parameter choice for the Mordell kernel evaluator

For `σ ∈ (0,1]`, `0 ≤ v ≤ V`, and `48(V+1) ≤ 2^q`, taking `m = 7N+q` gives
`EerrBd σ v m N ≤ 2/(σ·2^N)` (`EerrBd_le`).  The remainder satisfies
`RerrBd ≤ 32·2^{-J}` once `32 J ≤ Re rate(u+K)` (`RerrBd_le`).  Everything is linear in
`p + log(1/σ)` for a target accuracy `2^{-p}` (`mordellK_params`).
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set Finset
open scoped Classical

theorem exp_four_N_two_le (N : ℕ) : Real.exp (4 * (N : ℝ) + 2) ≤ 2 ^ (6 * N + 3) := by
  have h1 : Real.exp 1 < 2.7182818286 := Real.exp_one_lt_d9
  have e4 : Real.exp 4 = Real.exp 1 ^ 4 := by
    rw [← Real.exp_natCast_mul]; norm_num
  have e2 : Real.exp 2 = Real.exp 1 ^ 2 := by
    rw [← Real.exp_natCast_mul]; norm_num
  have hp : (0 : ℝ) < Real.exp 1 := Real.exp_pos 1
  have h4 : Real.exp 4 ≤ 64 := by
    rw [e4]
    have : Real.exp 1 ^ 4 ≤ (2.7182818286 : ℝ) ^ 4 := pow_le_pow_left₀ hp.le h1.le 4
    refine this.trans ?_
    norm_num
  have h2 : Real.exp 2 ≤ 8 := by
    rw [e2]
    have : Real.exp 1 ^ 2 ≤ (2.7182818286 : ℝ) ^ 2 := pow_le_pow_left₀ hp.le h1.le 2
    refine this.trans ?_
    norm_num
  have : Real.exp (4 * (N : ℝ) + 2) = Real.exp 4 ^ N * Real.exp 2 := by
    rw [show 4 * (N : ℝ) + 2 = (N : ℝ) * 4 + 2 by ring, Real.exp_add, Real.exp_natCast_mul]
  rw [this]
  calc Real.exp 4 ^ N * Real.exp 2 ≤ 64 ^ N * 8 :=
        mul_le_mul (pow_le_pow_left₀ (Real.exp_pos 4).le h4 N) h2 (Real.exp_pos 2).le
          (by positivity)
    _ = 2 ^ (6 * N + 3) := by
        rw [pow_add, pow_mul]; norm_num; ring

theorem EerrBd_le (σ v V : ℝ) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (hv0 : 0 ≤ v) (hvV : v ≤ V)
    (N q : ℕ) (hq : 48 * (V + 1) ≤ 2 ^ q) :
    EerrBd σ v (7 * N + q) N ≤ 2 / (σ * 2 ^ N) := by
  unfold EerrBd
  by_cases h : useWatson σ v N
  · rw [if_pos h]
    obtain ⟨hvpos, hw⟩ := h
    have hw2 : 2 ≤ mordellW σ v := by
      have : (0 : ℝ) ≤ N := Nat.cast_nonneg N
      linarith
    have hW : mordellW σ v = Real.pi * v ^ 2 / σ := rfl
    have hsq : σ ^ 2 ≤ (Real.pi * v) ^ 2 := by
      rw [hW, le_div_iff₀ hσ0] at hw2
      nlinarith [Real.pi_gt_three]
    have hσπ : σ ≤ Real.pi * v := by
      by_contra hcon
      push Not at hcon
      nlinarith [Real.pi_pos, mul_pos Real.pi_pos hvpos]
    have hre : Real.pi * v ≤ (mordellRate v).re := by
      rw [mordellRate_re]
      have := mordellC_ge_half
      nlinarith [Real.pi_pos, mul_pos Real.pi_pos hvpos]
    have hrσ : σ ≤ (mordellRate v).re := hσπ.trans hre
    have h1 : 1 / (mordellRate v).re ≤ 1 / σ := one_div_le_one_div_of_le hσ0 hrσ
    have hpow : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ N := by positivity
    calc (1 / 2 : ℝ) ^ N * (1 / (mordellRate v).re) ≤ (1 / 2 : ℝ) ^ N * (1 / σ) :=
          mul_le_mul_of_nonneg_left h1 hpow
      _ ≤ 2 / (σ * 2 ^ N) := by
          have e : (1 / 2 : ℝ) ^ N * (1 / σ) = 1 / (σ * 2 ^ N) := by
            rw [one_div_pow]; field_simp
          rw [e]
          exact div_le_div_of_nonneg_right (by norm_num) (by positivity)
  · rw [if_neg h]
    have hw : mordellW σ v ≤ 4 * (N : ℝ) + 2 := by
      by_cases hv : 0 < v
      · push Not at h
        have := h hv
        linarith
      · have : v = 0 := le_antisymm (not_lt.1 hv) hv0
        rw [this]
        unfold mordellW
        simp
        positivity
    have hexp : Real.exp (mordellW σ v) ≤ 2 ^ (6 * N + 3) :=
      (Real.exp_le_exp.2 hw).trans (exp_four_N_two_le N)
    have hamp : mordellAmp σ v ≤ (V + 1) / σ := by
      unfold mordellAmp
      refine max_le ?_ ?_
      · set s := Real.sqrt σ with hs
        have hs0 : 0 < s := Real.sqrt_pos.2 hσ0
        have hs2 : s ^ 2 = σ := Real.sq_sqrt hσ0.le
        have hs1 : s ≤ 1 := by
          rw [hs]; rw [show (1 : ℝ) = Real.sqrt 1 by simp]
          exact Real.sqrt_le_sqrt hσ1
        have hV : 0 ≤ V := hv0.trans hvV
        rw [← hs2, div_le_div_iff₀ (by positivity) (by positivity)]
        nlinarith
      · rw [abs_of_nonneg hv0]
        exact div_le_div_of_nonneg_right (by linarith) hσ0.le
    have hpow : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ (7 * N + q) := by positivity
    have hA0 : 0 ≤ mordellAmp σ v := by
      unfold mordellAmp
      exact le_max_of_le_right (by positivity)
    calc 16 / 3 * mordellAmp σ v * Real.exp (mordellW σ v) * (1 / 2 : ℝ) ^ (7 * N + q)
        ≤ 16 / 3 * ((V + 1) / σ) * 2 ^ (6 * N + 3) * (1 / 2 : ℝ) ^ (7 * N + q) := by
          apply mul_le_mul_of_nonneg_right _ hpow
          apply mul_le_mul (mul_le_mul_of_nonneg_left hamp (by norm_num)) hexp
            (Real.exp_pos _).le (by positivity)
      _ = (128 / 3 * (V + 1)) / (σ * 2 ^ N * 2 ^ q) := by
          have h7 : (2 : ℝ) ^ (7 * N) = 2 ^ (6 * N) * 2 ^ N := by
            rw [← pow_add]; ring_nf
          have h6 : (2 : ℝ) ^ (6 * N + 3) = 2 ^ (6 * N) * 8 := by
            rw [pow_add]; norm_num
          rw [one_div_pow, pow_add (2 : ℝ) (7 * N) q, h7, h6]
          field_simp
          ring
      _ ≤ 2 / (σ * 2 ^ N) := by
          have ht : (0 : ℝ) < 2 ^ N := by positivity
          have hs : (0 : ℝ) < 2 ^ q := by positivity
          have hle : 128 / 3 * (V + 1) ≤ 2 * 2 ^ q := by linarith
          rw [div_le_div_iff₀ (by positivity) (by positivity)]
          have := mul_le_mul_of_nonneg_right hle (mul_pos hσ0 ht).le
          nlinarith [this]

end ThreeTen
end DirichletDivisor
