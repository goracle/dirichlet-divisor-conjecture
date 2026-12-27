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
