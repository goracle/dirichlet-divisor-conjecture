module

public import DirichletDivisor.FrequencyLocalized.BandTail

@[expose] public section

set_option linter.style.whitespace false

/-!
# High-band tail rate: `(Y²/H) · K(U) ≤ 1/N` at `U = 9 (ln N)²`

`BandTail` bounds the omitted lattice tail of the high band by the envelope
`(Y²/H) · highBandKernelTailFactor U`.  With the roadmap choice `U = 9 (ln N)²`,
`Y ≤ N^{11/30}`, `H ≥ N^{1/15}`:

* `(2/√6) · √(U/2) = √3 · ln N ≥ (17/10) ln N`, so the exponential is `≤ N^{-17/10}`;
* `Y²/H ≤ N^{11/15 - 1/15} = N^{2/3}`;
* the constant `K` of `highBandKernelTailFactor` is `≤ N^{1/30}` once `N ≥ K^{30}`.

Hence the envelope is `≤ N^{2/3 + 1/30 - 17/10} = N^{-1}` for all large `N` (the roadmap's
`N^{2/3-√3+o(1)} = o(N^{-1})`, with the slack `√3 > 17/10` used to keep exponents rational).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem highBand_tail_exponent_ge (L : ℝ) (hL : 0 ≤ L) :
    (17 / 10 : ℝ) * L ≤ (2 / Real.sqrt 6) * Real.sqrt (9 * L ^ 2 / 2) := by
  have h6 : (0 : ℝ) < Real.sqrt 6 := Real.sqrt_pos.2 (by norm_num)
  have h6sq : Real.sqrt 6 ^ 2 = 6 := Real.sq_sqrt (by norm_num)
  have hs0 : 0 ≤ Real.sqrt (9 * L ^ 2 / 2) := Real.sqrt_nonneg _
  have hssq : Real.sqrt (9 * L ^ 2 / 2) ^ 2 = 9 * L ^ 2 / 2 :=
    Real.sq_sqrt (by positivity)
  rw [div_mul_eq_mul_div (2 : ℝ) (Real.sqrt 6) (Real.sqrt (9 * L ^ 2 / 2)),
    le_div_iff₀ h6]
  by_contra hcon
  push_neg at hcon
  have hlt : (2 * Real.sqrt (9 * L ^ 2 / 2)) ^ 2 <
      (17 / 10 * L * Real.sqrt 6) ^ 2 :=
    pow_lt_pow_left₀ hcon (by positivity) (by norm_num)
  have e1 : (2 * Real.sqrt (9 * L ^ 2 / 2)) ^ 2 = 18 * L ^ 2 := by
    rw [mul_pow, hssq]
    ring
  have e2 : (17 / 10 * L * Real.sqrt 6) ^ 2 = (17 / 10) ^ 2 * L ^ 2 * 6 := by
    rw [mul_pow, mul_pow, h6sq]
  rw [e1, e2] at hlt
  nlinarith [sq_nonneg L]

/-- **High-band tail envelope is `≤ 1/N` for large `N`.** -/
theorem highBand_tail_envelope_le_inv :
    ∃ N₀ : ℝ, 1 ≤ N₀ ∧ ∀ N Y H : ℝ, N₀ ≤ N → 0 ≤ Y → Y ≤ N ^ (11 / 30 : ℝ) →
      N ^ (1 / 15 : ℝ) ≤ H →
      (Y ^ 2 / H) * highBandKernelTailFactor (9 * (Real.log N) ^ 2) ≤ 1 / N := by
  obtain ⟨K, hK⟩ : ∃ K : ℝ, K = 2 * ((3 / 5) * 2 ^ 20) *
      highBandSqrtExpConstant (2 / Real.sqrt 6) := ⟨_, rfl⟩
  have hC : 0 ≤ highBandSqrtExpConstant (2 / Real.sqrt 6) := by
    unfold highBandSqrtExpConstant
    exact tsum_nonneg (fun n => Real.exp_nonneg _)
  have hK0 : 0 ≤ K := by
    rw [hK]
    exact mul_nonneg (by norm_num) hC
  refine ⟨max 1 (K ^ 30), le_max_left _ _, ?_⟩
  intro N Y H hN hY0 hY hH
  have hN1 : 1 ≤ N := (le_max_left _ _).trans hN
  have hN0 : 0 < N := by linarith
  have hKN : K ≤ N ^ (1 / 30 : ℝ) := by
    by_contra hcon
    push_neg at hcon
    have hp : 0 ≤ N ^ (1 / 30 : ℝ) := Real.rpow_nonneg hN0.le _
    have h30 := pow_lt_pow_left₀ hcon hp (by norm_num : (30 : ℕ) ≠ 0)
    have hpow : (N ^ (1 / 30 : ℝ)) ^ (30 : ℕ) = N := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hN0.le]
      norm_num
    rw [hpow] at h30
    have := (le_max_right 1 (K ^ 30)).trans hN
    linarith
  have hL0 : 0 ≤ Real.log N := Real.log_nonneg hN1
  have hexp : Real.exp (-((2 / Real.sqrt 6) *
      Real.sqrt (9 * (Real.log N) ^ 2 / 2))) ≤ N ^ (-(17 / 10) : ℝ) := by
    have h1 := highBand_tail_exponent_ge (Real.log N) hL0
    calc Real.exp (-((2 / Real.sqrt 6) * Real.sqrt (9 * (Real.log N) ^ 2 / 2)))
        ≤ Real.exp (-((17 / 10) * Real.log N)) := Real.exp_le_exp.2 (by linarith)
      _ = N ^ (-(17 / 10) : ℝ) := by
        rw [Real.rpow_def_of_pos hN0]
        congr 1
        ring
  have hfac : highBandKernelTailFactor (9 * (Real.log N) ^ 2) =
      K * Real.exp (-((2 / Real.sqrt 6) * Real.sqrt (9 * (Real.log N) ^ 2 / 2))) := by
    unfold highBandKernelTailFactor
    rw [hK]
    ring
  have hHpos : 0 < H := lt_of_lt_of_le (Real.rpow_pos_of_pos hN0 _) hH
  have hY2 : Y ^ 2 ≤ N ^ (11 / 15 : ℝ) := by
    have h := pow_le_pow_left₀ hY0 hY 2
    have e : (N ^ (11 / 30 : ℝ)) ^ 2 = N ^ (11 / 15 : ℝ) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hN0.le]
      norm_num
    rwa [e] at h
  have hrate : Y ^ 2 / H ≤ N ^ (2 / 3 : ℝ) := by
    calc Y ^ 2 / H ≤ N ^ (11 / 15 : ℝ) / H :=
          div_le_div_of_nonneg_right hY2 hHpos.le
      _ ≤ N ^ (11 / 15 : ℝ) / N ^ (1 / 15 : ℝ) :=
          div_le_div_of_nonneg_left (Real.rpow_nonneg hN0.le _)
            (Real.rpow_pos_of_pos hN0 _) hH
      _ = N ^ (2 / 3 : ℝ) := by
          rw [← Real.rpow_sub hN0]
          norm_num
  rw [hfac]
  have hNn : 0 ≤ N ^ (2 / 3 : ℝ) := Real.rpow_nonneg hN0.le _
  calc Y ^ 2 / H * (K * Real.exp (-((2 / Real.sqrt 6) *
          Real.sqrt (9 * (Real.log N) ^ 2 / 2))))
      ≤ N ^ (2 / 3 : ℝ) * (K * N ^ (-(17 / 10) : ℝ)) :=
        mul_le_mul hrate (mul_le_mul_of_nonneg_left hexp hK0)
          (mul_nonneg hK0 (Real.exp_nonneg _)) hNn
    _ ≤ N ^ (2 / 3 : ℝ) * (N ^ (1 / 30 : ℝ) * N ^ (-(17 / 10) : ℝ)) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_right hKN (Real.rpow_nonneg hN0.le _)) hNn
    _ = 1 / N := by
        rw [← Real.rpow_add hN0, ← Real.rpow_add hN0]
        have e : (2 / 3 : ℝ) + (1 / 30 + -(17 / 10)) = -1 := by norm_num
        rw [e, Real.rpow_neg_one, one_div]

end ThreeTen
end DirichletDivisor
