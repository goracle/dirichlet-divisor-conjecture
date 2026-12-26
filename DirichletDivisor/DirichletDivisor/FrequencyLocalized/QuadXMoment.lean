module

public import DirichletDivisor.FrequencyLocalized.QuadXPowRecurrence

@[expose] public section

set_option linter.style.whitespace false

/-!
# Closed form of the `x`-moments of the window integral (WP2)

`M_r = ∫₀^w x^r e(a x - β x²) dx = A_r M_0 + C_r E_w + D_r` with explicit coefficients (`A_r, C_r, D_r`
polynomial in `p = a/(2β)`, `κ = 1/(4πiβ)`, `w`), by the recurrence `quadPhase_xpow_succ`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Coefficient of `M_0`. -/
noncomputable def momA (p κ : ℂ) : ℕ → ℂ
  | 0 => 1
  | 1 => p
  | (r + 2) => p * momA p κ (r + 1) + ((r + 1 : ℕ) : ℂ) * κ * momA p κ r

/-- Coefficient of the edge phase `E_w`. -/
noncomputable def momC (p κ w : ℂ) : ℕ → ℂ
  | 0 => 0
  | 1 => -κ
  | (r + 2) => p * momC p κ w (r + 1) - κ * w ^ (r + 1) + ((r + 1 : ℕ) : ℂ) * κ * momC p κ w r

/-- Constant term. -/
noncomputable def momD (p κ : ℂ) : ℕ → ℂ
  | 0 => 0
  | 1 => κ
  | (r + 2) => p * momD p κ (r + 1) + ((r + 1 : ℕ) : ℂ) * κ * momD p κ r

theorem quadPhase_xmoment_closed (a β w : ℝ) (hβ : β ≠ 0) :
    ∀ r : ℕ, (∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * quadPhase a β (x : ℂ)) =
      momA ((a : ℂ) / (2 * (β : ℂ))) (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) r *
          (∫ x in (0 : ℝ)..w, quadPhase a β (x : ℂ)) +
        momC ((a : ℂ) / (2 * (β : ℂ))) (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) (w : ℂ) r *
          quadPhase a β (w : ℂ) +
        momD ((a : ℂ) / (2 * (β : ℂ))) (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) r := by
  have hq0 : quadPhase a β (0 : ℂ) = 1 := by simp [quadPhase]
  intro r
  induction r using Nat.strong_induction_on with
  | _ r ih =>
    match r, ih with
    | 0, _ => simp [momA, momC, momD]
    | 1, _ =>
      have h := quadPhase_xpow_succ a β w hβ 0
      simp only [zero_add, pow_one, pow_zero, one_mul, Nat.cast_zero, zero_mul, add_zero,
        hq0, mul_one] at h
      simp only [momA, momC, momD, pow_one]
      rw [h]
      ring
    | (r + 2), ih =>
      have h := quadPhase_xpow_succ a β w hβ (r + 1)
      have h0 : ((0 : ℂ)) ^ (r + 1) = 0 := zero_pow (Nat.succ_ne_zero r)
      simp only [h0, zero_mul, sub_zero, Nat.add_sub_cancel, Nat.cast_add, Nat.cast_one] at h
      have i1 := ih (r + 1) (by omega)
      have i0 := ih r (by omega)
      rw [h, i1, i0]
      simp only [momA, momC, momD, Nat.cast_add, Nat.cast_one]
      ring

end ThreeTen
end DirichletDivisor
