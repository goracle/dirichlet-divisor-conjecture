module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderFixedPoint

@[expose] public section

set_option linter.style.whitespace false

/-!
# Schedule for the factorial/rate weight stream

For `v ≥ 1` the reciprocal-rate error is `≤ 1/2^p + 4/2^Q + 30 (P+1)/2^P`, and the summed weight error is
`≤ Jr · (2^-p + Jr^Jr (Jr+1) 2^(Jr+1) (ε_r + 2^-p))`; the `Jr^Jr 2^Jr` factor costs `O(Jr log Jr)` bits.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mordellRateInvFxErrorBound_le_of_one_le (p P Q : ℕ) (v : ℝ) (hv : 1 ≤ v) :
    mordellRateInvFxErrorBound p P Q v ≤
      1 / 2 ^ p + 4 * (1 / 2 ^ Q) + 30 * ((P : ℝ) + 1) / 2 ^ P := by
  unfold mordellRateInvFxErrorBound
  have hv0 : 0 < v := by linarith
  have hnum : 0 ≤ 4 * (1 / (2 : ℝ) ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P) := by positivity
  have hdiv : (4 * (1 / (2 : ℝ) ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (24 * v) ≤
      (4 * (1 / (2 : ℝ) ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / 24 := by
    apply div_le_div_of_nonneg_left hnum (by norm_num)
    nlinarith
  have h2 : (1 : ℝ) / 2 ^ (p + 1) = (1 / 2 ^ p) / 2 := by rw [pow_succ]; field_simp
  have e0 : 30 * ((P : ℝ) + 1) / 2 ^ P = 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P) * 1 +
      3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P) * 0 + 0 := by ring
  nlinarith [hdiv, h2, show (0:ℝ) ≤ 1 / 2 ^ p by positivity]

theorem mordellRapproxWeightFxRatErrorSum_le (p P Q Jr : ℕ) (u : ℝ) (K : ℕ) (hJ : 1 ≤ Jr)
    (hv : 1 ≤ u + K) (ρ : ℝ) (hρ1 : ρ ≤ 1)
    (hρ : mordellRateInvFxErrorBound p P Q (u + K) ≤ ρ) :
    mordellRapproxWeightFxRatErrorSum p P Q Jr u K ≤
      Jr * (1 / 2 ^ p + (Jr : ℝ) ^ Jr * ((Jr : ℝ) + 1) * (ρ + 1 / 2 ^ p) * 2 ^ (Jr + 1)) := by
  unfold mordellRapproxWeightFxRatErrorSum
  have hv0 : 0 < u + K := by linarith
  have hr0 : 0 ≤ mordellRateInvFxErrorBound p P Q (u + K) := by
    unfold mordellRateInvFxErrorBound; positivity
  have hρ0 : 0 ≤ ρ := le_trans hr0 hρ
  have hp0 : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
  have hp1 : (1 : ℝ) / 2 ^ p ≤ 1 := by
    rw [div_le_one (by positivity)]; exact one_le_pow₀ (by norm_num)
  have hterm : ∀ j ∈ Finset.range Jr, mordellRapproxWeightFxErrorBound p P Q j (u + K) ≤
      1 / 2 ^ p + (Jr : ℝ) ^ Jr * ((Jr : ℝ) + 1) * (ρ + 1 / 2 ^ p) * 2 ^ (Jr + 1) := by
    intro j hj
    have hjJ : j < Jr := Finset.mem_range.1 hj
    unfold mordellRapproxWeightFxErrorBound
    have hfac : (j.factorial : ℝ) ≤ (Jr : ℝ) ^ Jr := by
      have h1 : j.factorial ≤ j ^ j := Nat.factorial_le_pow j
      have h2 : j ^ j ≤ Jr ^ Jr :=
        le_trans (Nat.pow_le_pow_left hjJ.le j) (Nat.pow_le_pow_right hJ hjJ.le)
      exact_mod_cast h1.trans h2
    have hmax : max 1 (1 / (6 * (u + K)) + mordellRateInvFxErrorBound p P Q (u + K)) ≤ 2 := by
      apply max_le (by norm_num)
      have : 1 / (6 * (u + K)) ≤ 1 / 6 := by
        rw [div_le_div_iff₀ (by positivity) (by norm_num)]; nlinarith
      linarith
    have hm1 : 1 ≤ max 1 (1 / (6 * (u + K)) + mordellRateInvFxErrorBound p P Q (u + K)) := le_max_left _ _
    have hpow : (max 1 (1 / (6 * (u + K)) + mordellRateInvFxErrorBound p P Q (u + K))) ^ (j + 1) ≤
        2 ^ (Jr + 1) :=
      le_trans (pow_le_pow_left₀ (by linarith) hmax _)
        (pow_le_pow_right₀ (by norm_num) (by omega))
    have hj1 : ((j : ℝ) + 1) ≤ (Jr : ℝ) + 1 := by
      have : (j : ℝ) ≤ Jr := by exact_mod_cast hjJ.le
      linarith
    have hr : mordellRateInvFxErrorBound p P Q (u + K) + 1 / 2 ^ p ≤ ρ + 1 / 2 ^ p := by linarith
    have hr0' : 0 ≤ mordellRateInvFxErrorBound p P Q (u + K) + 1 / 2 ^ p := by linarith
    have hpos : (0 : ℝ) ≤ (Jr : ℝ) ^ Jr := by positivity
    have : (j.factorial : ℝ) * (((j : ℝ) + 1) * (mordellRateInvFxErrorBound p P Q (u + K) + 1 / 2 ^ p) *
        (max 1 (1 / (6 * (u + K)) + mordellRateInvFxErrorBound p P Q (u + K))) ^ (j + 1)) ≤
        (Jr : ℝ) ^ Jr * ((Jr : ℝ) + 1) * (ρ + 1 / 2 ^ p) * 2 ^ (Jr + 1) := by
      have a1 : ((j : ℝ) + 1) * (mordellRateInvFxErrorBound p P Q (u + K) + 1 / 2 ^ p) ≤
          ((Jr : ℝ) + 1) * (ρ + 1 / 2 ^ p) :=
        mul_le_mul hj1 hr hr0' (by positivity)
      have a2 := mul_le_mul a1 hpow (pow_nonneg (by linarith) _)
        (mul_nonneg (by positivity) (by linarith))
      have a3 := mul_le_mul hfac a2
        (mul_nonneg (mul_nonneg (by positivity) hr0') (pow_nonneg (by linarith) _)) hpos
      nlinarith [a3]
    push_cast at this ⊢
    linarith
  calc _ ≤ ∑ j ∈ Finset.range Jr,
        (1 / 2 ^ p + (Jr : ℝ) ^ Jr * ((Jr : ℝ) + 1) * (ρ + 1 / 2 ^ p) * 2 ^ (Jr + 1)) :=
        Finset.sum_le_sum hterm
    _ = _ := by simp; ring

/-- Rate-inverse error for `v ≥ v0 > 0` (needed in the Watson branch, where the selector only gives
`v² ≥ (4N+2) σ / 3`, so `1/v ≤ √D`-type bounds replace `v ≥ 1`). -/
theorem mordellRateInvFxErrorBound_le_of_ge (p P Q : ℕ) (v v0 : ℝ) (hv0 : 0 < v0) (hv : v0 ≤ v) :
    mordellRateInvFxErrorBound p P Q v ≤
      1 / 2 ^ p + (4 * (1 / (2 : ℝ) ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (12 * v0) := by
  unfold mordellRateInvFxErrorBound
  have hvp : 0 < v := lt_of_lt_of_le hv0 hv
  have hnum : 0 ≤ 4 * (1 / (2 : ℝ) ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P) := by positivity
  have hdiv : (4 * (1 / (2 : ℝ) ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (24 * v) ≤
      (4 * (1 / (2 : ℝ) ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (24 * v0) :=
    div_le_div_of_nonneg_left hnum (by positivity) (by nlinarith)
  have h2 : (1 : ℝ) / 2 ^ (p + 1) = (1 / 2 ^ p) / 2 := by rw [pow_succ]; field_simp
  have e : (4 * (1 / (2 : ℝ) ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (12 * v0) =
      2 * ((4 * (1 / (2 : ℝ) ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (24 * v0)) := by
    field_simp; ring
  rw [e]
  nlinarith [hdiv, h2]

/-- The norm envelope of the factorial/rate weights is at most `Jr` once `u + K ≥ Jr + 1`
(each term `j!/(6v)^{j+1} ≤ 1/(6v) ≤ 1`). -/
theorem mordellRapproxWeightFxRatNormSum_le (Jr : ℕ) (u : ℝ) (K : ℕ)
    (hv : (Jr : ℝ) + 1 ≤ u + K) :
    mordellRapproxWeightFxRatNormSum Jr u K ≤ Jr := by
  unfold mordellRapproxWeightFxRatNormSum mordellRapproxWeightNormBound
  have hv0 : 0 < u + K := by have : (0 : ℝ) ≤ Jr := Nat.cast_nonneg Jr; linarith
  have hterm : ∀ j ∈ Finset.range Jr,
      (j.factorial : ℝ) * (1 / (6 * (u + K))) ^ (j + 1) ≤ 1 := by
    intro j hj
    have hjJ : j < Jr := Finset.mem_range.1 hj
    have hj' : (j : ℝ) + 1 ≤ u + K := by
      have : (j : ℝ) + 1 ≤ Jr := by exact_mod_cast hjJ
      linarith
    have hfac : (j.factorial : ℝ) ≤ (u + K) ^ j := by
      have h1 : (j.factorial : ℝ) ≤ (j : ℝ) ^ j := by exact_mod_cast Nat.factorial_le_pow j
      exact h1.trans (pow_le_pow_left₀ (Nat.cast_nonneg j) (by linarith) j)
    have hq : 1 / (6 * (u + K)) ≤ 1 / (u + K) := by
      apply one_div_le_one_div_of_le hv0; linarith
    have hq0 : 0 ≤ 1 / (6 * (u + K)) := by positivity
    calc (j.factorial : ℝ) * (1 / (6 * (u + K))) ^ (j + 1)
        ≤ (u + K) ^ j * (1 / (u + K)) ^ (j + 1) :=
          mul_le_mul hfac (pow_le_pow_left₀ hq0 hq _) (by positivity) (by positivity)
      _ = 1 / (u + K) := by
          rw [pow_succ, one_div, inv_pow]; field_simp
      _ ≤ 1 := by
          rw [div_le_one hv0]; have : (0 : ℝ) ≤ Jr := Nat.cast_nonneg Jr; linarith
  calc _ ≤ ∑ j ∈ Finset.range Jr, (1 : ℝ) := Finset.sum_le_sum hterm
    _ = Jr := by simp

/-- **we0.**  For `u + K ≥ 1` and `1/2^p + 4/2^Q + 30(P+1)/2^P ≤ 1` the summed weight error is at most
`Jr (2^-p + Jr^Jr (Jr+1) (ρ + 2^-p) 2^(Jr+1))` with `ρ = 1/2^p + 4/2^Q + 30(P+1)/2^P`. -/
theorem mordellRapproxWeightFxRatErrorSum_le_schedule (p P Q Jr : ℕ) (u : ℝ) (K : ℕ)
    (hJ : 1 ≤ Jr) (hv : 1 ≤ u + K)
    (hρ1 : 1 / (2 : ℝ) ^ p + 4 * (1 / 2 ^ Q) + 30 * ((P : ℝ) + 1) / 2 ^ P ≤ 1) :
    mordellRapproxWeightFxRatErrorSum p P Q Jr u K ≤
      Jr * (1 / 2 ^ p + (Jr : ℝ) ^ Jr * ((Jr : ℝ) + 1) *
        ((1 / (2 : ℝ) ^ p + 4 * (1 / 2 ^ Q) + 30 * ((P : ℝ) + 1) / 2 ^ P) + 1 / 2 ^ p) *
          2 ^ (Jr + 1)) :=
  mordellRapproxWeightFxRatErrorSum_le p P Q Jr u K hJ hv _ hρ1
    (mordellRateInvFxErrorBound_le_of_one_le p P Q (u + K) hv)

end ThreeTen
end DirichletDivisor
