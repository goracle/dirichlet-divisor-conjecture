module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleParamsAuto

@[expose] public section

set_option linter.style.whitespace false

/-!
# Instantiating the saddle budget `hB` with `K = V` and `m = log (K/ε)`

For `ε ≤ 1`, `K ≥ 1`, `m := log (K/ε) ≥ 1` and `w := (i+1) m` (so `w ≤ ν` for the paper's
`ν = (j+1) log (K/ε)` and `i ≤ j`), the polylog budget `Φ_K` is at most `25000 w²`.  Hence
`90 β₁ + 150000 w² ≤ K` implies `15 β₁ + Φ_K ≤ K/6`, the hypothesis of
`saddleTotalErr_exists_cap_simple` with `V = K`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem satNBound_le_lin_k (k : ℕ) (ε U : ℝ) (hε : 0 < ε) (hU : 1 ≤ U) :
    satNBound (24 * U ^ k) ε ≤
      (2 * |Real.log (24 / ε)| + 2) + 2 * (k : ℝ) * Real.log U := by
  have hU0 : 0 < U := by linarith
  have hl0 : 0 ≤ Real.log U := Real.log_nonneg hU
  have hy : 0 < 24 * U ^ k / ε := by positivity
  have hlogy : Real.log (24 * U ^ k / ε) = Real.log (24 / ε) + (k : ℝ) * Real.log U := by
    have e : 24 * U ^ k / ε = (24 / ε) * U ^ k := by ring
    rw [e, Real.log_mul (by positivity) (by positivity), Real.log_pow]
  have hil : 0 ≤ (k : ℝ) * Real.log U := mul_nonneg (Nat.cast_nonneg k) hl0
  have hTn : 0 ≤ |Real.log (24 / ε)| + (k : ℝ) * Real.log U := by
    have := abs_nonneg (Real.log (24 / ε)); linarith
  have hb : max 0 (Real.logb 2 (24 * U ^ k / ε)) ≤
      2 * (|Real.log (24 / ε)| + (k : ℝ) * Real.log U) := by
    apply max_le
    · linarith
    · rw [Real.logb, hlogy]
      have hs : Real.log (24 / ε) + (k : ℝ) * Real.log U ≤
          |Real.log (24 / ε)| + (k : ℝ) * Real.log U := by
        linarith [le_abs_self (Real.log (24 / ε))]
      have h2 := Real.log_two_gt_d9
      by_cases h : Real.log (24 / ε) + (k : ℝ) * Real.log U ≤ 0
      · have : (Real.log (24 / ε) + (k : ℝ) * Real.log U) / Real.log 2 ≤ 0 :=
          div_nonpos_of_nonpos_of_nonneg h (by linarith)
        linarith
      · push Not at h
        rw [div_le_iff₀ (by linarith)]
        nlinarith [mul_nonneg hTn (show (0 : ℝ) ≤ Real.log 2 - 1 / 2 by linarith)]
  unfold satNBound
  linarith

theorem saddle_hB_of_poly (i : ℕ) (β1 K ε : ℝ) (hε : 0 < ε) (hε1 : ε ≤ 1) (hK1 : 1 ≤ K)
    (hm : 1 ≤ Real.log (K / ε))
    (hK : 90 * β1 + 150000 * (((i : ℝ) + 1) * Real.log (K / ε)) ^ 2 ≤ K) :
    15 * β1 + (((i : ℝ) + 3 * satNV i K ε + 1) *
        Real.log ((i : ℝ) + 3 * satNV i K ε + 1) +
      (i : ℝ) * Real.log (2 * K) + Real.log (6 / ε)) ≤ K / 6 := by
  have hK0 : 0 < K := by linarith
  have hi0 : (0 : ℝ) ≤ (i : ℝ) := Nat.cast_nonneg i
  have hlogK0 : 0 ≤ Real.log K := Real.log_nonneg hK1
  have hlogε0 : Real.log ε ≤ 0 := Real.log_nonpos hε.le hε1
  have hdiv : Real.log (K / ε) = Real.log K - Real.log ε := Real.log_div hK0.ne' hε.ne'
  obtain ⟨m, hmdef⟩ : ∃ m : ℝ, m = Real.log (K / ε) := ⟨_, rfl⟩
  rw [← hmdef] at hm hK
  have hlogK : Real.log K ≤ m := by rw [hmdef, hdiv]; linarith
  have hlε : -Real.log ε ≤ m := by rw [hmdef, hdiv]; linarith
  have h24 : |Real.log (24 / ε)| ≤ 23 + m := by
    have e : Real.log (24 / ε) = Real.log 24 - Real.log ε := Real.log_div (by norm_num) hε.ne'
    have h1 : Real.log 24 ≤ 23 := by
      have := Real.log_le_sub_one_of_pos (show (0 : ℝ) < 24 by norm_num); linarith
    have h0 : 0 ≤ Real.log 24 := Real.log_nonneg (by norm_num)
    rw [abs_of_nonneg (by rw [e]; linarith)]
    rw [e]; linarith
  have h6 : Real.log (6 / ε) ≤ 5 + m := by
    have e : Real.log (6 / ε) = Real.log 6 - Real.log ε := Real.log_div (by norm_num) hε.ne'
    have h1 : Real.log 6 ≤ 5 := by
      have := Real.log_le_sub_one_of_pos (show (0 : ℝ) < 6 by norm_num); linarith
    rw [e]; linarith
  have h2K : Real.log (2 * K) ≤ 1 + m := by
    rw [Real.log_mul (by norm_num) hK0.ne']
    have h1 : Real.log 2 ≤ 1 := by
      have := Real.log_le_sub_one_of_pos (show (0 : ℝ) < 2 by norm_num); linarith
    linarith
  have hlog2K0 : 0 ≤ Real.log (2 * K) := Real.log_nonneg (by linarith)
  have hNlin := satNBound_le_lin_k i ε (2 * K) hε (by linarith)
  have hN2 := satNBound_ge_two (24 * (2 * K) ^ i) ε
  unfold satNV
  generalize satNBound (24 * (2 * K) ^ i) ε = N at hNlin hN2 ⊢
  obtain ⟨w, hw⟩ : ∃ w : ℝ, w = ((i : ℝ) + 1) * m := ⟨_, rfl⟩
  rw [← hw] at hK
  have hwe : w = (i : ℝ) * m + m := by rw [hw]; ring
  have him0 : (i : ℝ) ≤ (i : ℝ) * m := by nlinarith
  have him : (i : ℝ) * m ≤ w := by linarith
  have hw1 : 1 ≤ w := by linarith
  have hmw : m ≤ w := by linarith
  have hiw : (i : ℝ) ≤ w := by linarith
  have hiLog : 2 * (i : ℝ) * Real.log (2 * K) ≤ 2 * (i : ℝ) * (1 + m) :=
    mul_le_mul_of_nonneg_left h2K (by linarith)
  have hN52 : N ≤ 52 * w := by nlinarith
  have hX : (i : ℝ) + 3 * N + 1 ≤ 158 * w := by linarith
  have hXlog : Real.log ((i : ℝ) + 3 * N + 1) ≤ (i : ℝ) + 3 * N + 1 := by
    have := Real.log_le_sub_one_of_pos (show 0 < (i : ℝ) + 3 * N + 1 by linarith)
    linarith
  have hX1 : ((i : ℝ) + 3 * N + 1) * Real.log ((i : ℝ) + 3 * N + 1) ≤
      ((i : ℝ) + 3 * N + 1) * ((i : ℝ) + 3 * N + 1) :=
    mul_le_mul_of_nonneg_left hXlog (by linarith)
  have hX2 : ((i : ℝ) + 3 * N + 1) * ((i : ℝ) + 3 * N + 1) ≤ (158 * w) * (158 * w) :=
    mul_self_le_mul_self (by linarith) hX
  have hiL : (i : ℝ) * Real.log (2 * K) ≤ (i : ℝ) * (1 + m) :=
    mul_le_mul_of_nonneg_left h2K hi0
  have hww : w ≤ w ^ 2 := by nlinarith
  nlinarith

end ThreeTen
end DirichletDivisor
