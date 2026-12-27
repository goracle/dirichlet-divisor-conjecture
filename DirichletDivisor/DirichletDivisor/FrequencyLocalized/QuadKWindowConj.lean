module

public import DirichletDivisor.FrequencyLocalized.RemIGlue

@[expose] public section

set_option linter.style.whitespace false

/-!
# The conjugate Mordell-kernel window approximant
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem mordellK_window_explicit_conj (τ u0 β w δ : ℝ) (b : ℕ) (hτ : 0 < τ) (hw : 0 ≤ w)
    (hs : |β| * w ≤ 1 / 20)
    (hseg : ∀ x : ℝ, 0 ≤ x → x ≤ w → |(u0 - b) + β * x| ≤ 1 / 2) (hδ : 0 < δ)
    (hcell : EdgeCell (2 * τ) (u0 - b) β w) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖(starRingEnd ℂ) (mordellK τ (u0 + β * x)) -
        ((-1 : ℂ) ^ b * ∑ k ∈ range (mordellAllN (2 * τ) (u0 - b) δ),
            (starRingEnd ℂ) (mordellKCoeff τ (u0 - b) β δ k) * (x : ℂ) ^ k +
          ∑ j ∈ range b, (-1 : ℂ) ^ (b - 1 - j) *
            (2 / (Real.sqrt (2 * τ) : ℂ) * unitPhase (-((-1 / 8 - ((u0 - b + j) + 1 / 2) ^ 2 / (4 * τ)) +
              (-(2 * β * ((u0 - b + j) + 1 / 2)) / (4 * τ)) * x + (-(β ^ 2) / (4 * τ)) * x ^ 2))))‖
        ≤ δ := by
  intro x hx0 hxw
  have h := mordellK_window_explicit τ u0 β w δ b hτ hw hs hseg hδ hcell x hx0 hxw
  refine le_of_eq_of_le ?_ h
  rw [← Complex.norm_conj]
  congr 1
  rw [map_sub, map_add, map_mul, map_sum, map_sum, map_pow, map_neg, map_one, Complex.conj_conj]
  congr 2
  · congr 1
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [map_mul, map_pow, Complex.conj_ofReal, Complex.conj_conj]
  · refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [map_mul, map_pow, map_neg, map_one, map_mul, map_div₀, Complex.conj_ofReal, map_ofNat,
      ← unitPhase_neg_eq_conj, neg_neg]

theorem bd_phase_eq_conj (τ β u xa x : ℝ) (b j : ℕ) :
    unitPhase (-((-1 / 8 - ((u - b + j) + 1 / 2) ^ 2 / (4 * τ)) +
      (-(2 * β * ((u - b + j) + 1 / 2)) / (4 * τ)) * (x - xa) + (-(β ^ 2) / (4 * τ)) * (x - xa) ^ 2)) =
    unitPhase (-(bdA0 τ β u xa b j) + (-(bdA1 τ β u xa b j)) * x + (-(bdA2 τ β)) * x ^ 2) := by
  unfold bdA0 bdA1 bdA2
  congr 1
  ring

end ThreeTen
end DirichletDivisor
