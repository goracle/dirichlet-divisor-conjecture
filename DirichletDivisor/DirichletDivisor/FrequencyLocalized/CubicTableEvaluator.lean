module

public import DirichletDivisor.FrequencyLocalized.CubicTablePrecision

@[expose] public section

set_option linter.style.whitespace false

/-!
# The concrete cubic table evaluator and its accuracy (WP C8)

Closes the accuracy side of Hiary's §4.4 table for a *rational* grid.  The paper's spacings carry
a factor `1/π` only because it works with `3π s ≤ 1/2`; any rational `s ≤ 1/(6π)` works, and we
take `s = 1/20` (`3π/20 < 1/2`).  With `20 N ≤ 2^T`:

* `β₁` is rounded on the FFT frequency grid `m₁ / 2^T` (offset `≤ 1/2^{T+1}`);
* `β₂, β₃` are rounded to multiples of `1/(20 N²)`, `1/(20 N³)`, i.e. the grid polynomial has
  integer data `a = (0, 0, m₂ N, m₃)`, `b = 20 N³`.

`cubicTableQuery` is the fixed-point query (rows `l, …, l+3D-1` from the fixed-point FFT, then the
Taylor combination).  `cubicTable_evaluator_accuracy`: for every `τ > 0` there are a Taylor order
`D` and a precision threshold `q₀` (both independent of `β`) such that for every `q ≥ q₀` and
every real `β₁, β₂, β₃` there are grid indices (in the stated boxes) for which the query is within
`τ` of `∑_{k<N} k^l e(β₁k + β₂k² + β₃k³)`.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- Integer numerators of the grid polynomial: `a = (0, 0, m₂ N, m₃)`. -/
def gridA (N : ℕ) (m₂ m₃ : ℤ) : ℕ → ℤ := fun i =>
  if i = 2 then m₂ * (N : ℤ) else if i = 3 then m₃ else 0

/-- Common denominator `20 N³` of the grid polynomial. -/
def gridB (N : ℕ) : ℤ := 20 * (N : ℤ) ^ 3

/-- The concrete fixed-point table query at grid indices `(m₁, m₂, m₃)` with offsets `δ`. -/
noncomputable def cubicTableQuery (q T N l D : ℕ) (m₁ m₂ m₃ : ℤ) (δ₁ δ₂ δ₃ : ℝ) : ℂ :=
  cubicQueryApprox D δ₁ δ₂ δ₃
    (fun r => gfxEv (q + 2) (fxEvalMX (fftMachinePairs T (q + 2) (twiddleWord q q T))
      (phaseInputFx q q (l + r) N (2 ^ T) (gridA N m₂ m₃) 3 (gridB N)))
        (-(m₁ : ZMod (2 ^ T))))

theorem polyExpSum_congr_eval (N l : ℕ) (P P' : ℝ[X])
    (h : ∀ k : ℕ, k < N → P.eval (k : ℝ) = P'.eval (k : ℝ)) :
    polyExpSum N l P = polyExpSum N l P' := by
  unfold polyExpSum
  refine Finset.sum_congr rfl fun k hk => ?_
  rw [h k (Finset.mem_range.1 hk)]

theorem gridPhase_eval (N T : ℕ) (hN : 1 ≤ N) (m₁ m₂ m₃ : ℤ) (β₁ β₂ β₃ : ℝ) (k : ℕ) :
    ((Polynomial.C ((m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ)) * Polynomial.X +
        polyPhasePoly (gridA N m₂ m₃) 3 (gridB N)) +
      cubicOffsetPoly (β₁ - (m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ))
        (β₂ - (m₂ : ℝ) / (20 * (N : ℝ) ^ 2)) (β₃ - (m₃ : ℝ) / (20 * (N : ℝ) ^ 3))).eval (k : ℝ) =
      β₁ * k + β₂ * k ^ 2 + β₃ * k ^ 3 := by
  have hN0 : (N : ℝ) ≠ 0 := by
    have : (1 : ℝ) ≤ N := by exact_mod_cast hN
    linarith
  have hT0 : ((2 ^ T : ℕ) : ℝ) ≠ 0 := by positivity
  rw [Polynomial.eval_add, Polynomial.eval_add, polyPhasePoly_eval, cubicOffsetPoly_eval]
  simp only [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X]
  unfold polyPhaseReal polyPhaseNumer gridA gridB
  simp [Finset.sum_range_succ]
  field_simp
  ring

theorem three_pi_twentieth_le : 3 * Real.pi * (1 / 20 : ℝ) ≤ 1 / 2 := by
  have := Real.pi_lt_d2
  nlinarith [Real.pi_pos]

theorem cubicTable_evaluator_accuracy (l N T : ℕ) (hN : 1 ≤ N) (h20 : 20 * N ≤ 2 ^ T)
    (τ : ℝ) (hτ : 0 < τ) :
    ∃ D q₀ : ℕ, ∀ q : ℕ, q₀ ≤ q → ∀ (β₁ β₂ β₃ B₁ B₂ B₃ : ℝ),
      |β₁| ≤ B₁ → |β₂| ≤ B₂ → |β₃| ≤ B₃ →
      ∃ m₁ m₂ m₃ : ℤ,
        |m₁| ≤ ((⌈B₁ / (1 / ((2 ^ T : ℕ) : ℝ)) + 1 / 2⌉₊ : ℕ) : ℤ) ∧
        |m₂| ≤ ((⌈B₂ / (1 / (20 * (N : ℝ) ^ 2)) + 1 / 2⌉₊ : ℕ) : ℤ) ∧
        |m₃| ≤ ((⌈B₃ / (1 / (20 * (N : ℝ) ^ 3)) + 1 / 2⌉₊ : ℕ) : ℤ) ∧
        ‖cubicTableQuery q T N l D m₁ m₂ m₃
            (β₁ - (m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ))
            (β₂ - (m₂ : ℝ) / (20 * (N : ℝ) ^ 2))
            (β₃ - (m₃ : ℝ) / (20 * (N : ℝ) ^ 3)) -
          polyExpSum N l (Polynomial.C β₁ * Polynomial.X + Polynomial.C β₂ * Polynomial.X ^ 2 +
            Polynomial.C β₃ * Polynomial.X ^ 3)‖ ≤ τ := by
  have hNR : N ≤ 2 ^ T := le_trans (by omega) h20
  obtain ⟨D, q₀, hsch⟩ := cubicTable_precision_schedule l N T hN hNR τ hτ
  refine ⟨D, q₀, fun q hq β₁ β₂ β₃ B₁ B₂ B₃ hβ₁ hβ₂ hβ₃ => ?_⟩
  have hNr : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hTr : (20 : ℝ) * N ≤ ((2 ^ T : ℕ) : ℝ) := by exact_mod_cast h20
  have hw1 : (0 : ℝ) < 1 / ((2 ^ T : ℕ) : ℝ) := by positivity
  have hw2 : (0 : ℝ) < 1 / (20 * (N : ℝ) ^ 2) := by positivity
  have hw3 : (0 : ℝ) < 1 / (20 * (N : ℝ) ^ 3) := by positivity
  obtain ⟨m₁, hm₁, hd₁⟩ := exists_grid_round _ B₁ β₁ hw1 hβ₁
  obtain ⟨m₂, hm₂, hd₂⟩ := exists_grid_round _ B₂ β₂ hw2 hβ₂
  obtain ⟨m₃, hm₃, hd₃⟩ := exists_grid_round _ B₃ β₃ hw3 hβ₃
  refine ⟨m₁, m₂, m₃, hm₁, hm₂, hm₃, ?_⟩
  have e1 : β₁ - (m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ) = β₁ - (m₁ : ℝ) * (1 / ((2 ^ T : ℕ) : ℝ)) := by ring
  have e2 : β₂ - (m₂ : ℝ) / (20 * (N : ℝ) ^ 2) =
      β₂ - (m₂ : ℝ) * (1 / (20 * (N : ℝ) ^ 2)) := by ring
  have e3 : β₃ - (m₃ : ℝ) / (20 * (N : ℝ) ^ 3) =
      β₃ - (m₃ : ℝ) * (1 / (20 * (N : ℝ) ^ 3)) := by ring
  -- offsets are inside the grid cell with s = 1/20
  have c1 : |β₁ - (m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ)| * (N : ℝ) ≤ (1 / 20 : ℝ) / 2 := by
    rw [e1]
    have h := mul_le_mul_of_nonneg_right hd₁ hNpos.le
    refine h.trans ?_
    have hX0 : (0 : ℝ) < ((2 ^ T : ℕ) : ℝ) := by positivity
    rw [show (1 / ((2 ^ T : ℕ) : ℝ)) / 2 * (N : ℝ) = (N : ℝ) / (2 * ((2 ^ T : ℕ) : ℝ)) by
      field_simp]
    rw [div_le_iff₀ (by positivity)]
    linarith
  have c2 : |β₂ - (m₂ : ℝ) / (20 * (N : ℝ) ^ 2)| * (N : ℝ) ^ 2 ≤ (1 / 20 : ℝ) / 2 := by
    rw [e2]
    have h := mul_le_mul_of_nonneg_right hd₂ (by positivity : (0 : ℝ) ≤ (N : ℝ) ^ 2)
    refine h.trans (le_of_eq ?_)
    field_simp <;> ring
  have c3 : |β₃ - (m₃ : ℝ) / (20 * (N : ℝ) ^ 3)| * (N : ℝ) ^ 3 ≤ (1 / 20 : ℝ) / 2 := by
    rw [e3]
    have h := mul_le_mul_of_nonneg_right hd₃ (by positivity : (0 : ℝ) ≤ (N : ℝ) ^ 3)
    refine h.trans (le_of_eq ?_)
    field_simp <;> ring
  have hb : (0 : ℤ) < gridB N := by
    unfold gridB
    have : (0 : ℤ) < N := by exact_mod_cast hN
    positivity
  have hmain := hsch q hq (gridA N m₂ m₃) 3 (gridB N) hb m₁ (1 / 20) _ _ _
    three_pi_twentieth_le c1 c2 c3
  have hpoly : polyExpSum N l
      ((Polynomial.C ((m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ)) * Polynomial.X +
        polyPhasePoly (gridA N m₂ m₃) 3 (gridB N)) +
      cubicOffsetPoly (β₁ - (m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ))
        (β₂ - (m₂ : ℝ) / (20 * (N : ℝ) ^ 2)) (β₃ - (m₃ : ℝ) / (20 * (N : ℝ) ^ 3))) =
      polyExpSum N l (Polynomial.C β₁ * Polynomial.X + Polynomial.C β₂ * Polynomial.X ^ 2 +
        Polynomial.C β₃ * Polynomial.X ^ 3) := by
    refine polyExpSum_congr_eval N l _ _ fun k _ => ?_
    rw [gridPhase_eval N T hN m₁ m₂ m₃ β₁ β₂ β₃ k]
    simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_pow,
      Polynomial.eval_X]
  rw [← hpoly]
  exact hmain

end ThreeTen
end DirichletDivisor
