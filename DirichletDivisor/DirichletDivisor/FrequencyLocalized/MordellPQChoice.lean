module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit choice of the Machin precision `P`

`P = 2 b + 20` satisfies `30 (P+1) ≤ 2^(b + 10)`, hence `30 (P+1) / 2^P ≤ 2^{-(b+10)} ≤ 2^{-b}` and
`20 (P+1) ≤ 2^P`.  (A matching `Q = b + 3` makes `4/2^Q ≤ 2^{-b}/2`.)
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mordellPChoice_aux (b : ℕ) : 30 * (2 * b + 21) ≤ 2 ^ (b + 10) := by
  induction b with
  | zero => norm_num
  | succ b ih =>
    have h : 2 ^ (b + 1 + 10) = 2 * 2 ^ (b + 10) := by ring
    have : 1024 ≤ 2 ^ (b + 10) := by
      calc 1024 = 2 ^ 10 := by norm_num
        _ ≤ 2 ^ (b + 10) := Nat.pow_le_pow_right (by norm_num) (by omega)
    omega

theorem mordellPChoice_div (b : ℕ) :
    30 * (((2 * b + 20 : ℕ) : ℝ) + 1) / 2 ^ (2 * b + 20) ≤ 1 / 2 ^ b := by
  have h := mordellPChoice_aux b
  have hR : (30 : ℝ) * (2 * b + 21) ≤ 2 ^ (b + 10) := by exact_mod_cast h
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  push_cast
  have e : (2 : ℝ) ^ (2 * b + 20) = 2 ^ b * 2 ^ (b + 10) * 2 ^ 10 := by ring
  rw [e]
  have h2 : (0 : ℝ) < 2 ^ b := by positivity
  nlinarith [mul_le_mul_of_nonneg_left hR h2.le, h2]

theorem mordellPChoice_linear (b : ℕ) :
    20 * (((2 * b + 20 : ℕ) : ℝ) + 1) ≤ 2 ^ (2 * b + 20) := by
  have h := mordellPChoice_div b
  have h0 : (0 : ℝ) < 2 ^ (2 * b + 20) := by positivity
  have hb : (1 : ℝ) ≤ 2 ^ b := one_le_pow₀ (by norm_num)
  rw [div_le_div_iff₀ h0 (by positivity)] at h
  push_cast at h ⊢
  nlinarith [h]

end ThreeTen
end DirichletDivisor
