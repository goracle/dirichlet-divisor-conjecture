import DirichletDivisor.BandFastLedger

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- The Taylor order is polylogarithmic: `fastOrder N A ≤ K (ln N + 1)²`. -/
theorem fastOrder_polylog (N A : ℝ) (hN : 1 ≤ N) (hA : 0 ≤ A) :
    (fastOrder N A : ℝ) ≤ (72 * Real.pi * A ^ 2 / dilC ^ 2 + A + 2) * (Real.log N + 1) ^ 2 := by
  have h := fastOrder_le N A hN hA
  have hL := Real.log_nonneg hN
  have hpi := Real.pi_pos
  set L := Real.log N with hLd
  have hq : 0 ≤ 72 * Real.pi * A ^ 2 / dilC ^ 2 := by positivity
  set q := 72 * Real.pi * A ^ 2 / dilC ^ 2 with hqd
  have e : 9 * (8 * Real.pi * (A * L / dilC) ^ 2) = q * L ^ 2 := by
    rw [hqd]; ring
  rw [e] at h
  nlinarith [mul_nonneg hq hL, mul_nonneg hA (sq_nonneg L), mul_nonneg hA hL,
    sq_nonneg L, hq, hA, hL]

/-- **Total fast-evaluation error over all high bands.**  For the `J` dyadic bands
`T_j = H 2^j` (`j < J`), replacing every band-column sum `a ≤ Y` by the polynomial evaluation
costs at most `J · N^{11/30} · C · fastConst · N^{-A}` in total. -/
theorem band_fast_total (H : ℝ) (J : ℕ) (m M : ℕ) (hm1 : 1 ≤ m) (hmH : (m : ℝ) ≤ H)
    (hM : 4 * (H * 2 ^ J) ≤ (M : ℝ)) (N A : ℝ) (hN1 : 1 ≤ N) (hA : 0 ≤ A)
    (hN : (120 * A) ^ (60 : ℝ) ≤ N) (hH : N ^ (1 / 15 : ℝ) ≤ H)
    (Y : ℕ) (hY : (Y : ℝ) ≤ N ^ (11 / 30 : ℝ)) (c : ℕ → ℝ) (C : ℝ) (hc : ∀ a, |c a| ≤ C) :
    |∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
        c a * (colSum (H * 2 ^ j) N m M a - colFast (H * 2 ^ j) N A (fastOrder N A) a)|
      ≤ (J : ℝ) * (N ^ (11 / 30 : ℝ) * (C * (fastConst * N ^ (-A)))) := by
  have hH1 : 1 ≤ H := by
    have : 1 ≤ N ^ (1 / 15 : ℝ) := Real.one_le_rpow hN1 (by norm_num)
    linarith
  have hH0 : 0 < H := by linarith
  have hterm : ∀ j ∈ Finset.range J,
      |∑ a ∈ Icc 1 Y,
        c a * (colSum (H * 2 ^ j) N m M a - colFast (H * 2 ^ j) N A (fastOrder N A) a)|
        ≤ N ^ (11 / 30 : ℝ) * (C * (fastConst * N ^ (-A))) := by
    intro j hj
    have hj' : j ≤ J := (Finset.mem_range.1 hj).le
    have h2j : (1 : ℝ) ≤ 2 ^ j := one_le_pow₀ (by norm_num)
    have h2J : (2 : ℝ) ^ j ≤ 2 ^ J := pow_le_pow_right₀ (by norm_num) hj'
    have hTj : H ≤ H * 2 ^ j := by nlinarith
    have hTJ : H * 2 ^ j ≤ H * 2 ^ J := mul_le_mul_of_nonneg_left h2J hH0.le
    exact band_fast_ledger_large (H * 2 ^ j) m M hm1 (hmH.trans hTj)
      (by linarith) N A hN1 hA hN (hH.trans hTj) Y hY c C hc
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ j ∈ Finset.range J,
        |∑ a ∈ Icc 1 Y,
          c a * (colSum (H * 2 ^ j) N m M a - colFast (H * 2 ^ j) N A (fastOrder N A) a)|
      ≤ ∑ j ∈ Finset.range J, N ^ (11 / 30 : ℝ) * (C * (fastConst * N ^ (-A))) :=
        Finset.sum_le_sum hterm
    _ = (J : ℝ) * (N ^ (11 / 30 : ℝ) * (C * (fastConst * N ^ (-A)))) := by simp

end ThreeTen
end DirichletDivisor
