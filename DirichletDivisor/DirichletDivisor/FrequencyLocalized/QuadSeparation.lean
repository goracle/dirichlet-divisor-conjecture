module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

/-!
# Separating the outer quadratic coefficient from a finite set of resonances

Every window term of the remainder has an effective quadratic coefficient
`q2 + c_i` with `c_i` depending only on the level.  A perturbation of `q2` by at most `σ0`
moves all of them at least `σ0/(2m+2)` away from `0`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory
open scoped ENNReal

theorem exists_separated (q σ0 : ℝ) (hσ : 0 < σ0) (m : ℕ) (c : Fin m → ℝ) :
    ∃ q' : ℝ, q ≤ q' ∧ q' ≤ q + σ0 ∧ ∀ i, σ0 / (2 * m + 2) ≤ |q' + c i| := by
  set s : ℝ := σ0 / (2 * m + 2) with hs
  have hs0 : 0 < s := by positivity
  by_contra hcon
  push_neg at hcon
  have hcov : Set.Icc q (q + σ0) ⊆ ⋃ i : Fin m, Set.Icc (-c i - s) (-c i + s) := by
    intro x hx
    obtain ⟨i, hi⟩ := hcon x hx.1 hx.2
    rw [Set.mem_iUnion]
    refine ⟨i, ?_⟩
    rw [Set.mem_Icc]
    have := abs_lt.1 hi
    constructor <;> linarith [this.1, this.2]
  have h1 : volume (Set.Icc q (q + σ0)) ≤ ∑ i : Fin m, volume (Set.Icc (-c i - s) (-c i + s)) :=
    (measure_mono hcov).trans (measure_iUnion_fintype_le _ _)
  simp only [Real.volume_Icc] at h1
  have e : ∀ i : Fin m, -c i + s - (-c i - s) = 2 * s := fun i => by ring
  simp only [e] at h1
  have h2 : ENNReal.ofReal (q + σ0 - q) ≤ ∑ _i : Fin m, ENNReal.ofReal (2 * s) := h1
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h2
  have h3 : ((m : ℝ≥0∞) * ENNReal.ofReal (2 * s)) = ENNReal.ofReal (m * (2 * s)) := by
    rw [ENNReal.ofReal_mul (Nat.cast_nonneg _)]; simp
  rw [h3, ENNReal.ofReal_le_ofReal_iff (by positivity)] at h2
  have : (m : ℝ) * (2 * s) < σ0 := by
    rw [hs]
    have : (m : ℝ) * (2 * (σ0 / (2 * m + 2))) = σ0 * (2 * m / (2 * m + 2)) := by
      field_simp
    rw [this]
    have : 2 * (m : ℝ) / (2 * m + 2) < 1 := by
      rw [div_lt_one (by positivity)]; linarith
    nlinarith
  linarith

end ThreeTen
end DirichletDivisor
