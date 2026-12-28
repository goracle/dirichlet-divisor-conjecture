module

public import DirichletDivisor.FrequencyLocalized.MordellCoefFixedPointInputs

@[expose] public section

set_option linter.style.whitespace false

/-!
# Schedule for the pi-approximation precision `P`

The H-input error `1/2^(p+1) + N (1+π+err)^N err(P)` is `≤ 1/2^p` as soon as
`2^(p+1) · N · 6^N · 20 (P+1) ≤ 2^P` (and `20(P+1) ≤ 2^P`), i.e. `P = p + O(N)` bits suffice.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mordellPiApproxBound_le_six (P : ℕ) (h : 20 * ((P : ℝ) + 1) ≤ 2 ^ P) :
    mordellPiApproxBound P ≤ 6 := by
  have herr : mordellPiApproxError P ≤ 1 := by
    unfold mordellPiApproxError
    rw [div_le_one (by positivity)]; exact h
  unfold mordellPiApproxBound
  have := Real.pi_lt_d2
  linarith

theorem mordellHCoefInputErrorBound_le_schedule (p P N : ℕ)
    (h1 : 20 * ((P : ℝ) + 1) ≤ 2 ^ P)
    (h2 : 2 ^ (p + 1) * (N : ℝ) * 6 ^ N * (20 * ((P : ℝ) + 1)) ≤ 2 ^ P) :
    mordellHCoefInputErrorBound p P N ≤ 1 / 2 ^ p := by
  have hb := mordellPiApproxBound_le_six P h1
  have hb0 : 0 ≤ mordellPiApproxBound P := by
    unfold mordellPiApproxBound
    have := mordellPiApproxError_nonneg P
    have := Real.pi_pos
    linarith
  have hpow : mordellPiApproxBound P ^ N ≤ 6 ^ N := pow_le_pow_left₀ hb0 hb N
  have herr : mordellPiApproxError P = 20 * ((P : ℝ) + 1) / 2 ^ P := rfl
  have hN : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  have hterm : (N : ℝ) * mordellPiApproxBound P ^ N * mordellPiApproxError P ≤ 1 / 2 ^ (p + 1) := by
    rw [herr]
    have hpos : (0 : ℝ) < 2 ^ P := by positivity
    have hq : (0 : ℝ) < 2 ^ (p + 1) := by positivity
    calc (N : ℝ) * mordellPiApproxBound P ^ N * (20 * ((P : ℝ) + 1) / 2 ^ P)
        ≤ (N : ℝ) * 6 ^ N * (20 * ((P : ℝ) + 1) / 2 ^ P) := by gcongr
      _ ≤ 1 / 2 ^ (p + 1) := by
        rw [← mul_div_assoc, div_le_div_iff₀ hpos hq]
        nlinarith [h2]
  unfold mordellHCoefInputErrorBound
  have : (1 : ℝ) / 2 ^ p = 1 / 2 ^ (p + 1) + 1 / 2 ^ (p + 1) := by
    rw [pow_succ]; field_simp; ring
  linarith

theorem mordellGaussCoefInputErrorBound_le_schedule (p P N sn sd : ℕ)
    (h1 : 20 * ((P : ℝ) + 1) ≤ 2 ^ P)
    (h2 : 2 ^ (p + 1) * (N : ℝ) * (1 + 6 * ((sn : ℝ) / sd)) ^ N * ((sn : ℝ) / sd) *
      (20 * ((P : ℝ) + 1)) ≤ 2 ^ P) :
    mordellGaussCoefInputErrorBound p P N sn sd ≤ 1 / 2 ^ p := by
  have hb := mordellPiApproxBound_le_six P h1
  have hs : (0 : ℝ) ≤ (sn : ℝ) / sd := by positivity
  have hb' : mordellGaussianPiApproxBound P sn sd ≤ 1 + 6 * ((sn : ℝ) / sd) := by
    unfold mordellGaussianPiApproxBound; nlinarith
  have hb0 : 0 ≤ mordellGaussianPiApproxBound P sn sd := by
    unfold mordellGaussianPiApproxBound
    have : 0 ≤ mordellPiApproxBound P := by
      unfold mordellPiApproxBound
      have := mordellPiApproxError_nonneg P
      have := Real.pi_pos
      linarith
    positivity
  have hpow : mordellGaussianPiApproxBound P sn sd ^ N ≤ (1 + 6 * ((sn : ℝ) / sd)) ^ N :=
    pow_le_pow_left₀ hb0 hb' N
  have herr : mordellGaussianPiApproxError P sn sd = ((sn : ℝ) / sd) * (20 * ((P : ℝ) + 1) / 2 ^ P) := rfl
  have hN : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  have hterm : (N : ℝ) * mordellGaussianPiApproxBound P sn sd ^ N * mordellGaussianPiApproxError P sn sd
      ≤ 1 / 2 ^ (p + 1) := by
    rw [herr]
    have hpos : (0 : ℝ) < 2 ^ P := by positivity
    have hq : (0 : ℝ) < 2 ^ (p + 1) := by positivity
    calc (N : ℝ) * mordellGaussianPiApproxBound P sn sd ^ N * (((sn : ℝ) / sd) * (20 * ((P : ℝ) + 1) / 2 ^ P))
        ≤ (N : ℝ) * (1 + 6 * ((sn : ℝ) / sd)) ^ N * (((sn : ℝ) / sd) * (20 * ((P : ℝ) + 1) / 2 ^ P)) := by
          gcongr
      _ ≤ 1 / 2 ^ (p + 1) := by
        rw [show (N : ℝ) * (1 + 6 * ((sn : ℝ) / sd)) ^ N * (((sn : ℝ) / sd) * (20 * ((P : ℝ) + 1) / 2 ^ P))
            = ((N : ℝ) * (1 + 6 * ((sn : ℝ) / sd)) ^ N * ((sn : ℝ) / sd) * (20 * ((P : ℝ) + 1))) / 2 ^ P by ring]
        rw [div_le_div_iff₀ hpos hq]
        nlinarith [h2]
  unfold mordellGaussCoefInputErrorBound
  have : (1 : ℝ) / 2 ^ p = 1 / 2 ^ (p + 1) + 1 / 2 ^ (p + 1) := by
    rw [pow_succ]; field_simp; ring
  linarith

end ThreeTen
end DirichletDivisor
