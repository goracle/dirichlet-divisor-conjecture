module

public import DirichletDivisor.FrequencyLocalized.CubicTableQuery
public import TauCeti.Analysis.Fourier.ZMod.RadixTwo

@[expose] public section

set_option linter.style.whitespace false

/-!
# The linear direction of the cubic table is one radix-two FFT (WP C8, via Tau Ceti)

With grid length `R = 2^T ≥ 32 N`, the grid spacing of `β₁` is `1/R`, and then
`3π s ≤ 1/2` holds for `s = N/R ≤ 1/32` (the grid spacings `s/N = 1/R`, `s/N²`, `s/N³`).
For fixed quadratic and cubic coefficients `b, c` the table row
`m₁ ↦ ∑_{k<N} k^l e(m₁ k / R + b k² + c k³)` is exactly the DFT over `ZMod R`
of the zero-padded sequence `k ↦ k^l e(b k² + c k³)` (`k < N`), at frequency `-m₁`.
Tau Ceti's `TauCeti.dftMatrix_eq_prod_cooleyTukeyFactors` then writes it as the product
of the radix-two butterfly / twiddle factors, so one row costs `O(R log R)` operations and
`R` entries (all `m₁` modulo `R`) come out at once.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- Sum over `ZMod R` of a function of the representative equals the sum over `range R`. -/
theorem sum_zmod_val_eq_sum_range' (R : ℕ) [NeZero R] (f : ℕ → ℂ) :
    ∑ j : ZMod R, f j.val = ∑ k ∈ Finset.range R, f k := by
  refine Finset.sum_nbij' (fun j : ZMod R => j.val) (fun k : ℕ => (k : ZMod R))
    ?_ ?_ ?_ ?_ ?_
  · intro j _
    exact Finset.mem_range.mpr (ZMod.val_lt j)
  · intro k _
    exact Finset.mem_univ _
  · intro j _
    exact ZMod.natCast_zmod_val j
  · intro k hk
    exact ZMod.val_cast_of_lt (Finset.mem_range.mp hk)
  · intro j _
    rfl

/-- The zero-padded input of the table row. -/
noncomputable def tableRowInput (R N l : ℕ) (b c : ℝ) : ZMod R → ℂ := fun j =>
  if j.val < N then
    (((j.val : ℝ) : ℂ)) ^ l * unitPhase (b * (j.val : ℝ) ^ 2 + c * (j.val : ℝ) ^ 3)
  else 0

/-- **Table row = DFT.** -/
theorem polyExpSum_row_eq_dft (R N l : ℕ) [NeZero R] (hNR : N ≤ R) (m₁ : ℤ) (b c : ℝ) :
    polyExpSum N l (cubicOffsetPoly ((m₁ : ℝ) / (R : ℝ)) b c) =
      ZMod.dft (tableRowInput R N l b c) (-(m₁ : ZMod R)) := by
  have hR : (R : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne R)
  rw [ZMod.dft_apply]
  have hterm : ∀ j : ZMod R,
      ZMod.stdAddChar (-(j * (-(m₁ : ZMod R)))) • tableRowInput R N l b c j =
        (fun k : ℕ => if k < N then
            (((k : ℝ) : ℂ)) ^ l *
              (unitPhase ((m₁ : ℝ) / (R : ℝ) * (k : ℝ)) *
                unitPhase (b * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3)) else 0) j.val := by
    intro j
    have hchar : ZMod.stdAddChar (-(j * (-(m₁ : ZMod R)))) =
        unitPhase ((m₁ : ℝ) / (R : ℝ) * (j.val : ℝ)) := by
      have e : -(j * (-(m₁ : ZMod R))) = (((j.val : ℤ) * m₁ : ℤ) : ZMod R) := by
        push_cast
        rw [ZMod.natCast_zmod_val]
        ring
      rw [e, ZMod.stdAddChar_coe]
      unfold unitPhase
      congr 1
      push_cast
      field_simp
    rw [hchar, smul_eq_mul]
    unfold tableRowInput
    by_cases hj : j.val < N
    · simp only [hj, if_true]
      ring
    · simp only [hj, if_false]
      ring
  rw [Finset.sum_congr rfl (fun j _ => hterm j)]
  rw [sum_zmod_val_eq_sum_range' R
    (fun k : ℕ => if k < N then
            (((k : ℝ) : ℂ)) ^ l *
              (unitPhase ((m₁ : ℝ) / (R : ℝ) * (k : ℝ)) *
                unitPhase (b * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3)) else 0)]
  have hsub : Finset.range N ⊆ Finset.range R :=
    Finset.range_subset_range.mpr hNR
  have hz : ∀ k ∈ Finset.range R, k ∉ Finset.range N →
      (fun k : ℕ => if k < N then
            (((k : ℝ) : ℂ)) ^ l *
              (unitPhase ((m₁ : ℝ) / (R : ℝ) * (k : ℝ)) *
                unitPhase (b * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3)) else 0) k = 0 := by
    intro k _ hk
    rw [Finset.mem_range] at hk
    simp [hk]
  rw [← Finset.sum_subset hsub hz]
  unfold polyExpSum
  refine Finset.sum_congr rfl (fun k hk => ?_)
  rw [Finset.mem_range] at hk
  simp only [hk, if_true]
  rw [cubicOffsetPoly_eval, show (m₁ : ℝ) / (R : ℝ) * (k : ℝ) + b * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3
      = (m₁ : ℝ) / (R : ℝ) * (k : ℝ) + (b * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3) by ring,
    unitPhase_add]
  ring

/-- **Table row = radix-two FFT product.**  For `R = 2^T` the whole row (all `m₁`) is the
Cooley–Tukey product of butterfly/twiddle factors applied to the padded input. -/
theorem polyExpSum_row_eq_fft (T N l : ℕ) (hNR : N ≤ 2 ^ T) (m₁ : ℤ) (b c : ℝ) :
    polyExpSum N l (cubicOffsetPoly ((m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ)) b c) =
      (((TauCeti.cooleyTukeyFactors T).prod).mulVec
        (tableRowInput (2 ^ T) N l b c)) (-(m₁ : ZMod (2 ^ T))) := by
  rw [polyExpSum_row_eq_dft (2 ^ T) N l hNR m₁ b c,
    ← TauCeti.dftMatrix_eq_prod_cooleyTukeyFactors, TauCeti.dftMatrix_mulVec]

/-- With grid length `R ≥ 32 N` the grid scale `s = N/R` satisfies `3π s ≤ 1/2`. -/
theorem grid_scale_ok (N R : ℕ) (hR : 32 * N ≤ R) (hR0 : 0 < R) :
    3 * Real.pi * ((N : ℝ) / (R : ℝ)) ≤ 1 / 2 := by
  have hR0' : (0 : ℝ) < (R : ℝ) := by exact_mod_cast hR0
  have h32 : 32 * (N : ℝ) ≤ (R : ℝ) := by exact_mod_cast hR
  have hdiv : (N : ℝ) / (R : ℝ) ≤ 1 / 32 := by
    rw [div_le_iff₀ hR0']
    linarith
  have hπ := Real.pi_lt_d2
  have hN0 : 0 ≤ (N : ℝ) / (R : ℝ) := by positivity
  nlinarith [Real.pi_pos]

end ThreeTen
end DirichletDivisor
