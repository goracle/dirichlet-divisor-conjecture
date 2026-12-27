module

public import DirichletDivisor.FrequencyLocalized.QuadExpTaylor

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit exponential Taylor tail
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem expTail_le (t : ℝ) (ht : 0 ≤ t) (n : ℕ) :
    Real.exp t - ∑ m ∈ range n, t ^ m / m.factorial ≤ t ^ n * Real.exp t / n.factorial := by
  have h := NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℝ) t
  rw [← Real.exp_eq_exp_ℝ] at h
  have hs : Summable (fun m : ℕ => t ^ m / m.factorial) := h.summable
  have h2 := hs.sum_add_tsum_nat_add n
  have h3 : ∑' m : ℕ, t ^ m / m.factorial = Real.exp t := h.tsum_eq
  rw [h3] at h2
  have h4 : Real.exp t - ∑ m ∈ range n, t ^ m / m.factorial =
      ∑' j : ℕ, t ^ (j + n) / (j + n).factorial := by linarith
  rw [h4]
  have hs2 : Summable (fun j : ℕ => t ^ n / n.factorial * (t ^ j / j.factorial)) :=
    h.summable.mul_left _
  have hsum : HasSum (fun j : ℕ => t ^ n / n.factorial * (t ^ j / j.factorial))
      (t ^ n / n.factorial * Real.exp t) := h.mul_left _
  calc ∑' j : ℕ, t ^ (j + n) / (j + n).factorial
      ≤ ∑' j : ℕ, t ^ n / n.factorial * (t ^ j / j.factorial) := by
        refine Summable.tsum_le_tsum (fun j => ?_) ((summable_nat_add_iff n).2 hs) hs2
        have hd : (n.factorial * j.factorial : ℝ) ≤ (j + n).factorial := by
          have := Nat.factorial_mul_factorial_dvd_factorial_add n j
          rw [add_comm j n]
          exact_mod_cast Nat.le_of_dvd (Nat.factorial_pos _) this
        rw [pow_add]
        calc t ^ j * t ^ n / (j + n).factorial ≤ t ^ j * t ^ n / (n.factorial * j.factorial) := by
              apply div_le_div_of_nonneg_left (by positivity) (by positivity) hd
          _ = _ := by field_simp
    _ = t ^ n / n.factorial * Real.exp t := hsum.tsum_eq
    _ = _ := by ring

end ThreeTen
end DirichletDivisor

namespace DirichletDivisor
namespace ThreeTen

theorem pow_div_factorial_le_pow (A : ℝ) (hA : 0 ≤ A) (n : ℕ) (hn : 0 < n) :
    A ^ n / n.factorial ≤ (Real.exp 1 * A / n) ^ n := by
  have h := Real.pow_div_factorial_le_exp (n : ℝ) (Nat.cast_nonneg n) n
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hf : (0 : ℝ) < n.factorial := by exact_mod_cast Nat.factorial_pos n
  rw [div_pow, mul_pow, ← Real.exp_nat_mul, mul_one]
  rw [div_le_iff₀ hf]
  have : (n : ℝ) ^ n / n.factorial ≤ Real.exp (n : ℝ) := h
  rw [div_le_iff₀ hf] at this
  calc A ^ n = A ^ n * (n : ℝ) ^ n / (n : ℝ) ^ n := by field_simp
    _ ≤ A ^ n * (Real.exp (n : ℝ) * n.factorial) / (n : ℝ) ^ n := by gcongr
    _ = _ := by ring

/-- Explicit degree for the `E` Taylor tail: `n ≥ 6Y + 2 log⁺(12Y/δ)` gives
`Y (e^a - Σ_{m<n} a^m/m!) ≤ δ/12` for `0 ≤ a ≤ πY/10`. -/
theorem edgeTail_small (Y δ a : ℝ) (n : ℕ) (hY : 0 < Y) (hδ : 0 < δ) (ha0 : 0 ≤ a)
    (ha : a ≤ Real.pi * Y / 10)
    (hn : 6 * Y + 2 * max 0 (Real.log (12 * Y / δ)) ≤ n) :
    Y * (Real.exp a - ∑ m ∈ range n, a ^ m / m.factorial) ≤ δ / 12 := by
  have hnpos : 0 < n := by
    have : (0 : ℝ) < n := by
      have := le_max_left 0 (Real.log (12 * Y / δ)); nlinarith
    exact_mod_cast this
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hnpos
  set A : ℝ := Real.pi * Y / 10 with hA
  have hA0 : 0 ≤ A := by positivity
  have hpi := Real.pi_lt_four
  have hAle : A ≤ 2 * Y / 5 := by rw [hA]; nlinarith [hpi]
  have h1 := expTail_le a ha0 n
  have h2 : a ^ n / n.factorial ≤ (Real.exp 1 * A / n) ^ n :=
    (div_le_div_of_nonneg_right (pow_le_pow_left₀ ha0 ha n) (by positivity)).trans
      (pow_div_factorial_le_pow A hA0 n hnpos)
  have hr : Real.exp 1 * A / n ≤ 1 / 2 := by
    rw [div_le_iff₀ hn0]
    have he : Real.exp 1 ≤ 3 := by have := Real.exp_one_lt_d9; linarith
    have : Real.exp 1 * A ≤ 3 * (2 * Y / 5) := mul_le_mul he hAle hA0 (by norm_num)
    nlinarith [le_max_left 0 (Real.log (12 * Y / δ))]
  have hr0 : 0 ≤ Real.exp 1 * A / n := by positivity
  have h3 : a ^ n / n.factorial ≤ (1 / 2 : ℝ) ^ n :=
    h2.trans (pow_le_pow_left₀ hr0 hr n)
  have h4 : Y * (Real.exp a - ∑ m ∈ range n, a ^ m / m.factorial) ≤
      Y * (Real.exp A * (1 / 2) ^ n) := by
    refine mul_le_mul_of_nonneg_left ?_ hY.le
    calc _ ≤ a ^ n * Real.exp a / n.factorial := h1
      _ = (a ^ n / n.factorial) * Real.exp a := by ring
      _ ≤ (1 / 2 : ℝ) ^ n * Real.exp A := mul_le_mul h3 (Real.exp_le_exp.2 ha)
            (Real.exp_pos _).le (by positivity)
      _ = _ := by ring
  refine h4.trans ?_
  -- Y e^A 2^{-n} ≤ δ/12
  have hlog2 : (1 / 2 : ℝ) < Real.log 2 := by
    have := Real.log_two_gt_d9; linarith
  have hexp : Y * (Real.exp A * (1 / 2) ^ n) = Real.exp (Real.log Y + A - n * Real.log 2) := by
    rw [Real.exp_sub, Real.exp_add, Real.exp_log hY, ← Real.log_pow, Real.exp_log (by positivity)]
    rw [one_div, inv_pow]; field_simp
  rw [hexp]
  have hL : Real.log (12 * Y / δ) = Real.log 12 + Real.log Y - Real.log δ := by
    rw [Real.log_div (by positivity) hδ.ne', Real.log_mul (by norm_num) hY.ne']
  have hle : Real.log Y + A - n * Real.log 2 ≤ Real.log (δ / 12) := by
    rw [Real.log_div hδ.ne' (by norm_num)]
    have hm := le_max_right 0 (Real.log (12 * Y / δ))
    have hm0 := le_max_left 0 (Real.log (12 * Y / δ))
    nlinarith [mul_le_mul_of_nonneg_left hlog2.le hn0.le]
  calc Real.exp (Real.log Y + A - n * Real.log 2) ≤ Real.exp (Real.log (δ / 12)) :=
        Real.exp_le_exp.2 hle
    _ = δ / 12 := Real.exp_log (by positivity)

end ThreeTen
end DirichletDivisor
