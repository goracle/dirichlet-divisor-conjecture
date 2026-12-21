module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleEndpointSum

@[expose] public section

set_option linter.style.whitespace false

/-!
# Logarithmic sizes of the saddle-evaluator parameters (Hiary Lemma 5.5)

The truncation orders `n`, `nE` only need `C ≤ ε 2^n`, so `n ≤ log₂(C/ε) + 2`; and the
logarithm of a factorial is at most `k log k`.  These two facts turn the conditions of
`saddleTotalErr_le_closed_final` into polylogarithmic-size requirements.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- A truncation order with `C ≤ ε 2^n` and `n ≤ max 0 (log₂ (C/ε)) + 2`. -/
theorem exists_trunc_order (ε C : ℝ) (hε : 0 < ε) (hC : 0 < C) :
    ∃ n : ℕ, 1 ≤ n ∧ C ≤ ε * 2 ^ n ∧
      (n : ℝ) ≤ max 0 (Real.logb 2 (C / ε)) + 2 := by
  set x := Real.logb 2 (C / ε) with hx
  refine ⟨⌈x⌉₊ + 1, Nat.le_add_left _ _, ?_, ?_⟩
  · have h1 : (2 : ℝ) ^ x = C / ε :=
      Real.rpow_logb (by norm_num) (by norm_num) (by positivity)
    have h2 : x ≤ (((⌈x⌉₊ + 1 : ℕ)) : ℝ) := by
      have := Nat.le_ceil x
      push_cast
      linarith
    have h3 : (2 : ℝ) ^ x ≤ (2 : ℝ) ^ (((⌈x⌉₊ + 1 : ℕ)) : ℝ) :=
      Real.rpow_le_rpow_of_exponent_le (by norm_num) h2
    rw [Real.rpow_natCast, h1] at h3
    have h4 : C ≤ 2 ^ (⌈x⌉₊ + 1) * ε := (div_le_iff₀ hε).mp h3
    linarith [mul_comm ((2 : ℝ) ^ (⌈x⌉₊ + 1)) ε]
  · have hy : 0 ≤ max 0 x := le_max_left _ _
    have hmono : ⌈x⌉₊ ≤ ⌈max 0 x⌉₊ := Nat.ceil_mono (le_max_right _ _)
    have hlt : (⌈max 0 x⌉₊ : ℝ) < max 0 x + 1 := Nat.ceil_lt_add_one hy
    have hle : (⌈x⌉₊ : ℝ) ≤ (⌈max 0 x⌉₊ : ℝ) := by exact_mod_cast hmono
    push_cast
    linarith

/-- `log k! ≤ k log k`. -/
theorem log_factorial_le (k : ℕ) :
    Real.log ((k.factorial : ℕ) : ℝ) ≤ (k : ℝ) * Real.log (k : ℝ) := by
  have hpos : (0 : ℝ) < ((k.factorial : ℕ) : ℝ) := by
    exact_mod_cast Nat.factorial_pos k
  have hle : ((k.factorial : ℕ) : ℝ) ≤ (k : ℝ) ^ k := by
    exact_mod_cast Nat.factorial_le_pow k
  calc Real.log ((k.factorial : ℕ) : ℝ) ≤ Real.log ((k : ℝ) ^ k) :=
        Real.log_le_log hpos hle
    _ = (k : ℝ) * Real.log (k : ℝ) := Real.log_pow k (k : ℝ)

end ThreeTen
end DirichletDivisor
