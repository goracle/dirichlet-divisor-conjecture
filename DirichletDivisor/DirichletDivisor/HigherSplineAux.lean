module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

namespace DirichletDivisor

/-! ## Part V (per-column piece): Bernoulli `B₂` residue identity -/

def bernoulli2 (u : ℚ) : ℚ := u ^ 2 - u + 1 / 6

theorem x_mul_bernoulli2_frac (T x : ℕ) (hx : 0 < x) :
    (x : ℚ) * bernoulli2 (((T % x : ℕ) : ℚ) / (x : ℚ))
      = (T : ℚ) ^ 2 / (x : ℚ) - (T : ℚ) * (2 * ((T / x : ℕ) : ℚ) + 1)
        + (x : ℚ) * (((T / x : ℕ) : ℚ) ^ 2 + ((T / x : ℕ) : ℚ) + 1 / 6) := by
  have hx0 : (x : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hT : (T : ℚ) = ((T % x : ℕ) : ℚ) + (x : ℚ) * ((T / x : ℕ) : ℚ) := by
    exact_mod_cast (Nat.mod_add_div T x).symm
  unfold bernoulli2
  generalize ((T % x : ℕ) : ℚ) = r at hT ⊢
  generalize ((T / x : ℕ) : ℚ) = q at hT ⊢
  rw [hT]
  field_simp
  ring

/-! ## Part VII (first inequality): `h √(P/N) ≤ √2` and `W √(P/N) ≤ s √2` -/

theorem sqrt_ratio_le (N h P : ℕ) (hh : 0 < h) (hN : h ^ 2 ≤ N)
    (hP : P = ⌈(N : ℝ) / (h : ℝ) ^ 2⌉₊) :
    (h : ℝ) * Real.sqrt ((P : ℝ) / (N : ℝ)) ≤ Real.sqrt 2 := by
  have hhR : (0 : ℝ) < (h : ℝ) := by exact_mod_cast hh
  have hh2 : (0 : ℝ) < (h : ℝ) ^ 2 := by positivity
  have hh2ne : (h : ℝ) ^ 2 ≠ 0 := hh2.ne'
  have hNR : (h : ℝ) ^ 2 ≤ (N : ℝ) := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < (N : ℝ) := lt_of_lt_of_le hh2 hNR
  have hPlt : (P : ℝ) < (N : ℝ) / (h : ℝ) ^ 2 + 1 := by
    rw [hP]
    exact Nat.ceil_lt_add_one (by positivity)
  have hmul := mul_lt_mul_of_pos_left hPlt hh2
  have e : (h : ℝ) ^ 2 * ((N : ℝ) / (h : ℝ) ^ 2 + 1) = (N : ℝ) + (h : ℝ) ^ 2 := by
    field_simp
  have hP2 : (h : ℝ) ^ 2 * (P : ℝ) ≤ 2 * (N : ℝ) := by linarith
  have hsq : (h : ℝ) ^ 2 * ((P : ℝ) / (N : ℝ)) ≤ 2 := by
    rw [← mul_div_assoc, div_le_iff₀ hNpos]
    linarith
  calc (h : ℝ) * Real.sqrt ((P : ℝ) / (N : ℝ))
      = Real.sqrt ((h : ℝ) ^ 2 * ((P : ℝ) / (N : ℝ))) := by
        rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hhR.le]
    _ ≤ Real.sqrt 2 := Real.sqrt_le_sqrt hsq

theorem W_sqrt_ratio_le (N s h P : ℕ) (hh : 0 < h) (hN : h ^ 2 ≤ N)
    (hP : P = ⌈(N : ℝ) / (h : ℝ) ^ 2⌉₊) :
    ((s * h : ℕ) : ℝ) * Real.sqrt ((P : ℝ) / (N : ℝ)) ≤ (s : ℝ) * Real.sqrt 2 := by
  push_cast
  calc (s : ℝ) * (h : ℝ) * Real.sqrt ((P : ℝ) / (N : ℝ))
      = (s : ℝ) * ((h : ℝ) * Real.sqrt ((P : ℝ) / (N : ℝ))) := by ring
    _ ≤ (s : ℝ) * Real.sqrt 2 :=
        mul_le_mul_of_nonneg_left (sqrt_ratio_le N h P hh hN hP) (Nat.cast_nonneg s)

end DirichletDivisor
