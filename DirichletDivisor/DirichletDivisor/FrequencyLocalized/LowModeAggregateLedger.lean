module

public import DirichletDivisor.FrequencyLocalized.LowModeBlockLedger
public import DirichletDivisor.FrequencyLocalized.CubicAggregateLedger

@[expose] public section

set_option linter.style.whitespace false

/-!
# Low-mode aggregate block-error ledger (part two)

Low-band analogue of `CubicAggregateLedger`, summed over harmonics `1 ≤ h ≤ L` instead of
`1 ≤ h ≤ ⌊N^(1/15)⌋ + 1`, using the `q₃ = 0` per-sample transfer theorem
`lowShellSample_error_le` in place of `cubicShellSample_error_le`.  Reuses
`CubicAdmissibleSample` (the column/shell admissibility predicate does not depend on which
harmonic range is summed) and the harmonic-tail and column-sum lemmas
(`sum_Icc_inv_sq_le_two`, `sum_Icc_nat_le_sq`) from `ReciprocalBlockErrorLedger`.  Same
conclusion as the middle band, `≤ 1/N`, now for the low band with no cubic rounding table and
no external cubic-sum primitive. -/

namespace DirichletDivisor
namespace ThreeTen

/-- Aggregate low-band error ledger over harmonics `1 ≤ h ≤ L` and a family of block samples
with injective columns. -/
theorem lowBlockSamples_weighted_error_le (N Y L : ℕ)
    (hN : 2 ^ 36 ≤ N) (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ))
    (S : Finset (ℕ × ℕ × ℕ))
    (hS : ∀ s ∈ S, CubicAdmissibleSample N Y s)
    (hinj : Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2) (S : Set (ℕ × ℕ × ℕ))) :
    ∑ h ∈ Finset.Icc 1 L,
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              lowShellTaylorSample N s.1 h L s.2.1 s.2.2‖ ≤
      ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
        (∑ h ∈ Finset.Icc 1 L, (1 : ℝ) / (h : ℝ) ^ 2) *
        ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) := by
  have hNpos : 1 ≤ N := le_trans (by norm_num) hN
  have hc : 0 ≤ (4 * Real.pi + 2) / (N : ℝ) ^ 2 := by positivity
  have hcol := cubicSamples_column_sum_le N Y hNpos S hS hinj
  have hper : ∀ h ∈ Finset.Icc 1 L,
      ∑ s ∈ S,
          ‖reciprocalExactSample h N s.2.1 s.2.2 -
            lowShellTaylorSample N s.1 h L s.2.1 s.2.2‖ ≤
        ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) := by
    intro h hh
    have hhL := (Finset.mem_Icc.1 hh).2
    calc
      ∑ s ∈ S,
          ‖reciprocalExactSample h N s.2.1 s.2.2 -
            lowShellTaylorSample N s.1 h L s.2.1 s.2.2‖
          ≤ ∑ s ∈ S, ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ((s.2.1 : ℝ) + (s.2.2 : ℝ)) := by
        apply Finset.sum_le_sum
        intro s hs
        obtain ⟨h1, h2, h3, _⟩ := hS s hs
        exact lowShellSample_error_le N s.1 h L s.2.1 s.2.2 hN h1 h2 hhL hLH h3
      _ = ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ s ∈ S, ((s.2.1 : ℝ) + (s.2.2 : ℝ)) := by
        rw [Finset.mul_sum]
      _ ≤ ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) :=
        mul_le_mul_of_nonneg_left hcol hc
  calc
    ∑ h ∈ Finset.Icc 1 L,
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              lowShellTaylorSample N s.1 h L s.2.1 s.2.2‖
        ≤ ∑ h ∈ Finset.Icc 1 L,
            (1 / (h : ℝ) ^ 2) *
              (((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ a ∈ Finset.Icc 1 Y, (a : ℝ)) := by
      apply Finset.sum_le_sum
      intro h hh
      exact mul_le_mul_of_nonneg_left (hper h hh) (by positivity)
    _ = ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
        (∑ h ∈ Finset.Icc 1 L, (1 : ℝ) / (h : ℝ) ^ 2) *
        ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) := by
      rw [← Finset.sum_mul]
      ring

theorem lowBlockSamples_weighted_error_le_two (N Y L : ℕ)
    (hN : 2 ^ 36 ≤ N) (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ))
    (S : Finset (ℕ × ℕ × ℕ))
    (hS : ∀ s ∈ S, CubicAdmissibleSample N Y s)
    (hinj : Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2) (S : Set (ℕ × ℕ × ℕ))) :
    ∑ h ∈ Finset.Icc 1 L,
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              lowShellTaylorSample N s.1 h L s.2.1 s.2.2‖ ≤
      2 * (4 * Real.pi + 2) * (Y : ℝ) ^ 2 / (N : ℝ) ^ 2 := by
  have hmain := lowBlockSamples_weighted_error_le N Y L hN hLH S hS hinj
  have hc : 0 ≤ (4 * Real.pi + 2) / (N : ℝ) ^ 2 := by positivity
  have hS2 := sum_Icc_inv_sq_le_two L
  have hA := sum_Icc_nat_le_sq Y
  have hAnn : 0 ≤ ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) :=
    Finset.sum_nonneg (fun a _ => Nat.cast_nonneg a)
  calc
    _ ≤ _ := hmain
    _ ≤ ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * 2 * ((Y : ℝ) * (Y : ℝ)) := by
      apply mul_le_mul
      · exact mul_le_mul_of_nonneg_left hS2 hc
      · exact hA
      · exact hAnn
      · positivity
    _ = 2 * (4 * Real.pi + 2) * (Y : ℝ) ^ 2 / (N : ℝ) ^ 2 := by ring

/-- For `N ≥ 2^36`, `Y ≤ N^(11/30)` and `L ≤ 2 N^(1/15)`, the aggregate low-band block error
is at most `1/N` — same conclusion as `cubicBlockSamples_weighted_error_le_inv`, now for the
low-mode `q₃ = 0` evaluator. -/
theorem lowBlockSamples_weighted_error_le_inv (N Y L : ℕ)
    (hN : 2 ^ 36 ≤ N) (hY : Y ^ 30 ≤ N ^ 11) (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ))
    (S : Finset (ℕ × ℕ × ℕ))
    (hS : ∀ s ∈ S, CubicAdmissibleSample N Y s)
    (hinj : Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2) (S : Set (ℕ × ℕ × ℕ))) :
    ∑ h ∈ Finset.Icc 1 L,
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              lowShellTaylorSample N s.1 h L s.2.1 s.2.2‖ ≤
      1 / (N : ℝ) := by
  have hmain := lowBlockSamples_weighted_error_le_two N Y L hN hLH S hS hinj
  have hNpos : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast lt_of_lt_of_le (by norm_num : 0 < 2 ^ 36) hN
  have h36 : (36 : ℝ) * (Y : ℝ) ^ 2 ≤ (N : ℝ) := by
    exact_mod_cast cubic_thirtySix_mul_sq_le N Y hN hY
  have hpi := Real.pi_lt_four
  have hnum : 2 * (4 * Real.pi + 2) * (Y : ℝ) ^ 2 ≤ 36 * (Y : ℝ) ^ 2 :=
    mul_le_mul_of_nonneg_right (by linarith) (by positivity)
  refine hmain.trans ?_
  rw [div_le_iff₀ (by positivity)]
  have hid : 1 / (N : ℝ) * (N : ℝ) ^ 2 = (N : ℝ) := by
    field_simp <;> ring
  rw [hid]
  exact hnum.trans h36

end ThreeTen
end DirichletDivisor
