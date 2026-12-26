module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor

/-! ## Part VII: integer-square-root displacement with symbolic parameters

Generalization of `notes/old_notes/4-15_proof_ledger.md` (4.1): for `u(n) = isqrt(4pn + ⌊n/D⌋)`,
`u(n0+Δ) - u(n0) ≤ 1 + Δ√(p/n0) + (Δ/D+1)/(4√(p n0))`. No numerical value of any
parameter is used, so the `O(s)` bound follows by instantiation. -/

theorem sqrt_sub_sqrt_le (A0 A1 E c : ℝ) (hc : 0 < c) (hA0 : 4 * c ^ 2 ≤ A0)
    (hA1 : 4 * c ^ 2 ≤ A1) (hE : A1 - A0 ≤ E) (hE0 : 0 ≤ E) :
    Real.sqrt A1 - Real.sqrt A0 ≤ E / (4 * c) := by
  have hA0' : 0 ≤ A0 := by nlinarith [sq_nonneg c]
  have hA1' : 0 ≤ A1 := by nlinarith [sq_nonneg c]
  have ha2 : Real.sqrt A1 * Real.sqrt A1 = A1 := Real.mul_self_sqrt hA1'
  have hb2 : Real.sqrt A0 * Real.sqrt A0 = A0 := Real.mul_self_sqrt hA0'
  have ha0 := Real.sqrt_nonneg A1
  have hb0 := Real.sqrt_nonneg A0
  have hac : 2 * c ≤ Real.sqrt A1 := by
    by_contra hcon
    push Not at hcon
    nlinarith [mul_pos (sub_pos.2 hcon) (show 0 < 2 * c + Real.sqrt A1 by linarith)]
  have hbc : 2 * c ≤ Real.sqrt A0 := by
    by_contra hcon
    push Not at hcon
    nlinarith [mul_pos (sub_pos.2 hcon) (show 0 < 2 * c + Real.sqrt A0 by linarith)]
  rw [le_div_iff₀ (by positivity)]
  rcases le_total (Real.sqrt A0) (Real.sqrt A1) with hle | hle
  · nlinarith [mul_nonneg (sub_nonneg.2 hle)
      (show 0 ≤ Real.sqrt A1 + Real.sqrt A0 - 4 * c by linarith)]
  · nlinarith [mul_nonneg (sub_nonneg.2 hle) hc.le]

theorem isqrt_displacement (p D n0 Δ : ℕ) (hp : 0 < p) (hD : 0 < D) (hn0 : 0 < n0) :
    ((Nat.sqrt (4 * p * (n0 + Δ) + (n0 + Δ) / D) : ℕ) : ℝ)
        - ((Nat.sqrt (4 * p * n0 + n0 / D) : ℕ) : ℝ)
      ≤ 1 + (Δ : ℝ) * Real.sqrt ((p : ℝ) / (n0 : ℝ))
        + ((Δ : ℝ) / (D : ℝ) + 1) / (4 * Real.sqrt ((p : ℝ) * (n0 : ℝ))) := by
  have hp' : (0 : ℝ) < (p : ℝ) := by exact_mod_cast hp
  have hn' : (0 : ℝ) < (n0 : ℝ) := by exact_mod_cast hn0
  have hD' : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
  have hΔ0 : (0 : ℝ) ≤ (Δ : ℝ) := Nat.cast_nonneg Δ
  have hcpos : 0 < Real.sqrt ((p : ℝ) * (n0 : ℝ)) := Real.sqrt_pos.mpr (mul_pos hp' hn')
  have hcc : Real.sqrt ((p : ℝ) * (n0 : ℝ)) * Real.sqrt ((p : ℝ) * (n0 : ℝ))
      = (p : ℝ) * (n0 : ℝ) := Real.mul_self_sqrt (by positivity)
  generalize hcdef : Real.sqrt ((p : ℝ) * (n0 : ℝ)) = c at hcpos hcc ⊢
  -- floor bounds
  have hf1 : ((((n0 + Δ) / D : ℕ) : ℝ)) * (D : ℝ) ≤ (n0 : ℝ) + (Δ : ℝ) := by
    have := Nat.div_mul_le_self (n0 + Δ) D
    have h' : ((((n0 + Δ) / D : ℕ) : ℝ)) * (D : ℝ) ≤ ((n0 + Δ : ℕ) : ℝ) := by
      exact_mod_cast this
    push_cast at h'
    exact h'
  have hf0 : (n0 : ℝ) < (D : ℝ) * (((n0 / D : ℕ) : ℝ) + 1) := by
    have h1 := Nat.div_add_mod n0 D
    have h2 := Nat.mod_lt n0 hD
    have h1' : (D : ℝ) * ((n0 / D : ℕ) : ℝ) + ((n0 % D : ℕ) : ℝ) = (n0 : ℝ) := by
      exact_mod_cast h1
    have h2' : ((n0 % D : ℕ) : ℝ) < (D : ℝ) := by exact_mod_cast h2
    nlinarith
  have hkey : ((((n0 + Δ) / D : ℕ) : ℝ) - ((n0 / D : ℕ) : ℝ)) * (D : ℝ)
      ≤ (Δ : ℝ) + (D : ℝ) := by nlinarith
  have hdiff : ((((n0 + Δ) / D : ℕ) : ℝ) - ((n0 / D : ℕ) : ℝ)) ≤ (Δ : ℝ) / (D : ℝ) + 1 := by
    calc ((((n0 + Δ) / D : ℕ) : ℝ) - ((n0 / D : ℕ) : ℝ))
        ≤ ((Δ : ℝ) + (D : ℝ)) / (D : ℝ) := (le_div_iff₀ hD').2 hkey
      _ = (Δ : ℝ) / (D : ℝ) + 1 := by rw [add_div, div_self hD'.ne']
  have hA0r : ((4 * p * n0 + n0 / D : ℕ) : ℝ) = 4 * (p : ℝ) * (n0 : ℝ) + ((n0 / D : ℕ) : ℝ) := by
    push_cast
    try ring
  have hA1r : ((4 * p * (n0 + Δ) + (n0 + Δ) / D : ℕ) : ℝ)
      = 4 * (p : ℝ) * ((n0 : ℝ) + (Δ : ℝ)) + ((((n0 + Δ) / D : ℕ)) : ℝ) := by
    push_cast
    try ring
  have hD0 : (0 : ℝ) ≤ ((n0 / D : ℕ) : ℝ) := Nat.cast_nonneg _
  have hD1 : (0 : ℝ) ≤ ((((n0 + Δ) / D : ℕ)) : ℝ) := Nat.cast_nonneg _
  have hE0 : 0 ≤ 4 * (p : ℝ) * (Δ : ℝ) + ((Δ : ℝ) / (D : ℝ) + 1) := by positivity
  have hmain := sqrt_sub_sqrt_le
    ((4 * p * n0 + n0 / D : ℕ) : ℝ) ((4 * p * (n0 + Δ) + (n0 + Δ) / D : ℕ) : ℝ)
    (4 * (p : ℝ) * (Δ : ℝ) + ((Δ : ℝ) / (D : ℝ) + 1)) c hcpos
    (by rw [hA0r]; nlinarith) (by rw [hA1r]; nlinarith)
    (by rw [hA0r, hA1r]; nlinarith) hE0
  have hu1 : ((Nat.sqrt (4 * p * (n0 + Δ) + (n0 + Δ) / D) : ℕ) : ℝ)
      ≤ Real.sqrt ((4 * p * (n0 + Δ) + (n0 + Δ) / D : ℕ) : ℝ) := Real.nat_sqrt_le_real_sqrt
  have hu0 : Real.sqrt ((4 * p * n0 + n0 / D : ℕ) : ℝ)
      < ((Nat.sqrt (4 * p * n0 + n0 / D) : ℕ) : ℝ) + 1 := Real.real_sqrt_lt_nat_sqrt_succ
  have hp_eq : (p : ℝ) = c * c / (n0 : ℝ) := by
    rw [eq_div_iff hn'.ne']
    linarith
  have hsq : Real.sqrt ((p : ℝ) / (n0 : ℝ)) = c / (n0 : ℝ) := by
    have e : (p : ℝ) / (n0 : ℝ) = (c / (n0 : ℝ)) ^ 2 := by
      rw [div_pow, div_eq_div_iff hn'.ne' (pow_pos hn' 2).ne']
      nlinarith
    rw [e]
    exact Real.sqrt_sq (by positivity)
  have hsplit : (4 * (p : ℝ) * (Δ : ℝ) + ((Δ : ℝ) / (D : ℝ) + 1)) / (4 * c)
      = (Δ : ℝ) * (c / (n0 : ℝ)) + ((Δ : ℝ) / (D : ℝ) + 1) / (4 * c) := by
    rw [add_div]
    congr 1
    rw [hp_eq]
    first
      | (field_simp; done)
      | (field_simp; ring)
  rw [hsq]
  linarith [hmain, hsplit]

/-- Instantiation: with `Δ ≤ 3W`, `N ≤ 2 n0`, `p ≤ P` and `W√(P/N) ≤ s'`, the main
displacement term is at most `3√2 · s'`, with no numerical value of `s` used. -/
theorem displacement_main_term_le (N P p n0 Δ W : ℕ) (s' : ℝ)
    (hp : 0 < p) (hN : 0 < N) (hn0 : 0 < n0) (hn0N : N ≤ 2 * n0) (hpP : p ≤ P)
    (hΔ : Δ ≤ 3 * W)
    (hW : (W : ℝ) * Real.sqrt ((P : ℝ) / (N : ℝ)) ≤ s') :
    (Δ : ℝ) * Real.sqrt ((p : ℝ) / (n0 : ℝ)) ≤ 3 * Real.sqrt 2 * s' := by
  have hN' : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hn' : (0 : ℝ) < (n0 : ℝ) := by exact_mod_cast hn0
  have hpP' : (p : ℝ) ≤ (P : ℝ) := by exact_mod_cast hpP
  have hn0N' : (N : ℝ) ≤ 2 * (n0 : ℝ) := by exact_mod_cast hn0N
  have hΔ' : (Δ : ℝ) ≤ 3 * (W : ℝ) := by exact_mod_cast hΔ
  have hP0 : (0 : ℝ) ≤ (P : ℝ) := Nat.cast_nonneg P
  have hr : (p : ℝ) / (n0 : ℝ) ≤ 2 * ((P : ℝ) / (N : ℝ)) := by
    rw [div_le_iff₀ hn']
    have h1 : (P : ℝ) / (N : ℝ) * (N : ℝ) = (P : ℝ) := div_mul_cancel₀ _ hN'.ne'
    have h2 : 0 ≤ (P : ℝ) / (N : ℝ) := by positivity
    nlinarith
  have hs1 : Real.sqrt ((p : ℝ) / (n0 : ℝ)) ≤ Real.sqrt 2 * Real.sqrt ((P : ℝ) / (N : ℝ)) := by
    rw [← Real.sqrt_mul (by norm_num)]
    exact Real.sqrt_le_sqrt hr
  have hW0 : (0 : ℝ) ≤ (W : ℝ) := Nat.cast_nonneg W
  have hsq0 : 0 ≤ Real.sqrt ((p : ℝ) / (n0 : ℝ)) := Real.sqrt_nonneg _
  have hsqP : 0 ≤ Real.sqrt ((P : ℝ) / (N : ℝ)) := Real.sqrt_nonneg _
  have hs2 : 0 ≤ Real.sqrt 2 := Real.sqrt_nonneg 2
  calc (Δ : ℝ) * Real.sqrt ((p : ℝ) / (n0 : ℝ))
      ≤ (3 * (W : ℝ)) * (Real.sqrt 2 * Real.sqrt ((P : ℝ) / (N : ℝ))) :=
        mul_le_mul hΔ' hs1 hsq0 (by positivity)
    _ = 3 * Real.sqrt 2 * ((W : ℝ) * Real.sqrt ((P : ℝ) / (N : ℝ))) := by ring
    _ ≤ 3 * Real.sqrt 2 * s' := mul_le_mul_of_nonneg_left hW (by positivity)

end DirichletDivisor
