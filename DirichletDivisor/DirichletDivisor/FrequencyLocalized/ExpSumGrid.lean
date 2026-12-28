import DirichletDivisor.FrequencyLocalized.ExpSumPerturb
import DirichletDivisor.FrequencyLocalized.CubicTableInterp

/-!
# WP9(b'): general-degree grid interpolation for `expPolySum` (Hiary §4.4)

The generic Taylor interpolation `polyInterpApprox` (any degree) applies to `expPolySum` at every
degree `S`: write `phasePoly S β = P₀ + Q` with `P₀` a grid polynomial and `Q` the small offset.
Only the table `l' ↦ polyExpSum (M+1) l' P₀` (`l' ≤ l + S (D−1)`) is needed: `S·D` rows per grid
point (not a `D^S` count), since the offsets enter through the single-variable powers `Q^n`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Polynomial

theorem expPolySum_gridApprox (M l S D : ℕ) (β : ℕ → ℝ) (P₀ : ℝ[X]) (ρ : ℝ)
    (hρ : ρ / (D.succ : ℝ) ≤ 1 / 2)
    (hQ : ∀ k ∈ Finset.range (M + 1), 2 * Real.pi * |(phasePoly S β - P₀).eval (k : ℝ)| ≤ ρ) :
    ‖expPolySum M l S β -
        ((M : ℂ) ^ l)⁻¹ * polyInterpApprox (M + 1) l D P₀ (phasePoly S β - P₀)‖ ≤
      ((M : ℝ) ^ l)⁻¹ * (((M + 1 : ℕ) : ℝ) ^ (l + 1) * (ρ ^ D / (D.factorial : ℝ) * 2)) := by
  rw [expPolySum_eq_polyExpSum]
  have h := polyExpSum_interp_error (M + 1) l D P₀ (phasePoly S β - P₀) ρ hρ hQ
  rw [add_sub_cancel] at h
  rw [← mul_sub, norm_mul, norm_inv, norm_pow, Complex.norm_natCast]
  exact mul_le_mul_of_nonneg_left h (by positivity)

/-- Offsets bounded coefficientwise give the pointwise smallness hypothesis. -/
theorem offset_small (M S : ℕ) (β g : ℕ → ℝ) (h : ℕ → ℝ)
    (hoff : ∀ s ∈ Finset.Icc 1 S, |β s - g s| ≤ h s) (P₀ : ℝ[X]) (hP₀ : P₀ = phasePoly S g)
    (k : ℕ) (hk : k ≤ M) :
    |(phasePoly S β - P₀).eval (k : ℝ)| ≤ ∑ s ∈ Finset.Icc 1 S, h s * (M : ℝ) ^ s := by
  subst hP₀
  rw [eval_sub, phasePoly_eval, phasePoly_eval, ← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun s hs => ?_)
  rw [← sub_mul, abs_mul, abs_pow, Nat.abs_cast]
  have hkM : (k : ℝ) ≤ M := by exact_mod_cast hk
  exact mul_le_mul (hoff s hs) (pow_le_pow_left₀ (Nat.cast_nonneg _) hkM s) (by positivity)
    ((abs_nonneg _).trans (hoff s hs))

end ThreeTen
end DirichletDivisor
