module

public import DirichletDivisor.FrequencyLocalized.CubicBlockLedger

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-! # Cubic aggregate block-error ledger (part two)

Aggregate over harmonics `1 ≤ h ≤ ⌊N^(1/15)⌋ + 1` and an arbitrary finite family of block
samples `(X, B, k)` with `X ≥ N^(3/10)` and pairwise distinct columns `B + k ≤ Y`.  For `Y ≤ N^(11/30)`
(`Y^30 ≤ N^11`) the total error is at most `1/N`. -/

/-- Admissibility of a cubic block sample `(X, B, k)` at height `Y`. -/
abbrev CubicAdmissibleSample (N Y : ℕ) (s : ℕ × ℕ × ℕ) : Prop :=
  (N : ℝ) ^ (3 / 10 : ℝ) ≤ (s.1 : ℝ) ∧
    s.1 ≤ s.2.1 ∧ s.2.2 < cubicBlockLength N s.1 ∧ s.2.1 + s.2.2 ≤ Y

theorem cubicShellAnchor_one_le (N X B : ℕ) (hN : 1 ≤ N)
    (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (X : ℝ)) (hXB : X ≤ B) : (1 : ℝ) ≤ (B : ℝ) := by
  have h1 : (1 : ℝ) ≤ (N : ℝ) ^ (3 / 10 : ℝ) :=
    Real.one_le_rpow (by exact_mod_cast hN) (by norm_num)
  have hXB' : (X : ℝ) ≤ (B : ℝ) := by exact_mod_cast hXB
  linarith

theorem cubicSamples_column_sum_le (N Y : ℕ) (hN : 1 ≤ N)
    (S : Finset (ℕ × ℕ × ℕ))
    (hS : ∀ s ∈ S, CubicAdmissibleSample N Y s)
    (hinj : Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2) (S : Set (ℕ × ℕ × ℕ))) :
    ∑ s ∈ S, ((s.2.1 : ℝ) + (s.2.2 : ℝ)) ≤ ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) := by
  have hcol : ∑ s ∈ S, ((s.2.1 : ℝ) + (s.2.2 : ℝ)) =
      ∑ a ∈ S.image (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2), (a : ℝ) := by
    rw [Finset.sum_image hinj]
    apply Finset.sum_congr rfl
    intro s _
    simp
  rw [hcol]
  apply Finset.sum_le_sum_of_subset_of_nonneg
  · intro a ha
    obtain ⟨s, hs, rfl⟩ := Finset.mem_image.1 ha
    obtain ⟨h1, h2, _, h4⟩ := hS s hs
    have hB1 := cubicShellAnchor_one_le N s.1 s.2.1 hN h1 h2
    have hB1' : 1 ≤ s.2.1 := by exact_mod_cast hB1
    refine Finset.mem_Icc.2 ⟨?_, h4⟩
    show 1 ≤ s.2.1 + s.2.2
    omega
  · intro a _ _
    exact Nat.cast_nonneg a

/-- Aggregate error ledger over harmonics and a family of block samples with injective columns. -/
theorem cubicBlockSamples_weighted_error_le (N Y : ℕ)
    (hN : 2 ^ 36 ≤ N)
    (S : Finset (ℕ × ℕ × ℕ))
    (hS : ∀ s ∈ S, CubicAdmissibleSample N Y s)
    (hinj : Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2) (S : Set (ℕ × ℕ × ℕ))) :
    ∑ h ∈ Finset.Icc 1 (cubicCutoff N),
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              cubicShellTaylorSample N s.1 h s.2.1 s.2.2‖ ≤
      ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
        (∑ h ∈ Finset.Icc 1 (cubicCutoff N), (1 : ℝ) / (h : ℝ) ^ 2) *
        ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) := by
  have hNpos : 1 ≤ N := le_trans (by norm_num) hN
  have hc : 0 ≤ (4 * Real.pi + 2) / (N : ℝ) ^ 2 := by positivity
  have hcol := cubicSamples_column_sum_le N Y hNpos S hS hinj
  have hper : ∀ h ∈ Finset.Icc 1 (cubicCutoff N),
      ∑ s ∈ S,
          ‖reciprocalExactSample h N s.2.1 s.2.2 -
            cubicShellTaylorSample N s.1 h s.2.1 s.2.2‖ ≤
        ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) := by
    intro h hh
    have hhH := (Finset.mem_Icc.1 hh).2
    calc
      ∑ s ∈ S,
          ‖reciprocalExactSample h N s.2.1 s.2.2 -
            cubicShellTaylorSample N s.1 h s.2.1 s.2.2‖
          ≤ ∑ s ∈ S, ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ((s.2.1 : ℝ) + (s.2.2 : ℝ)) := by
        apply Finset.sum_le_sum
        intro s hs
        obtain ⟨h1, h2, h3, _⟩ := hS s hs
        exact cubicShellSample_error_le N s.1 h s.2.1 s.2.2 hN h1 h2 hhH h3
      _ = ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ s ∈ S, ((s.2.1 : ℝ) + (s.2.2 : ℝ)) := by
        rw [Finset.mul_sum]
      _ ≤ ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) :=
        mul_le_mul_of_nonneg_left hcol hc
  calc
    ∑ h ∈ Finset.Icc 1 (cubicCutoff N),
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              cubicShellTaylorSample N s.1 h s.2.1 s.2.2‖
        ≤ ∑ h ∈ Finset.Icc 1 (cubicCutoff N),
            (1 / (h : ℝ) ^ 2) *
              (((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ a ∈ Finset.Icc 1 Y, (a : ℝ)) := by
      apply Finset.sum_le_sum
      intro h hh
      exact mul_le_mul_of_nonneg_left (hper h hh) (by positivity)
    _ = ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
        (∑ h ∈ Finset.Icc 1 (cubicCutoff N), (1 : ℝ) / (h : ℝ) ^ 2) *
        ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) := by
      rw [← Finset.sum_mul]
      ring

theorem cubicBlockSamples_weighted_error_le_two (N Y : ℕ)
    (hN : 2 ^ 36 ≤ N)
    (S : Finset (ℕ × ℕ × ℕ))
    (hS : ∀ s ∈ S, CubicAdmissibleSample N Y s)
    (hinj : Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2) (S : Set (ℕ × ℕ × ℕ))) :
    ∑ h ∈ Finset.Icc 1 (cubicCutoff N),
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              cubicShellTaylorSample N s.1 h s.2.1 s.2.2‖ ≤
      2 * (4 * Real.pi + 2) * (Y : ℝ) ^ 2 / (N : ℝ) ^ 2 := by
  have hmain := cubicBlockSamples_weighted_error_le N Y hN S hS hinj
  have hc : 0 ≤ (4 * Real.pi + 2) / (N : ℝ) ^ 2 := by positivity
  have hS2 := sum_Icc_inv_sq_le_two (cubicCutoff N)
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

/-- `Y^30 ≤ N^11` and `N ≥ 2^36` give `36 Y² ≤ N`. -/
theorem cubic_thirtySix_mul_sq_le (N Y : ℕ) (hN : 2 ^ 36 ≤ N)
    (hY : Y ^ 30 ≤ N ^ 11) : 36 * Y ^ 2 ≤ N := by
  by_contra hcon
  push Not at hcon
  have h1 : N ^ 15 < (36 * Y ^ 2) ^ 15 := Nat.pow_lt_pow_left hcon (by norm_num)
  have h2 : (36 * Y ^ 2) ^ 15 = 36 ^ 15 * Y ^ 30 := by ring
  have h3 : 36 ^ 15 * Y ^ 30 ≤ 36 ^ 15 * N ^ 11 := Nat.mul_le_mul_left _ hY
  have h5 : 36 ^ 15 ≤ N ^ 4 :=
    calc 36 ^ 15 ≤ (2 ^ 36) ^ 4 := by norm_num
      _ ≤ N ^ 4 := Nat.pow_le_pow_left hN 4
  have h6 : 36 ^ 15 * N ^ 11 ≤ N ^ 4 * N ^ 11 := Nat.mul_le_mul_right _ h5
  have h4 : N ^ 4 * N ^ 11 = N ^ 15 := by ring
  have hlt : N ^ 15 < N ^ 15 :=
    calc N ^ 15 < (36 * Y ^ 2) ^ 15 := h1
      _ = 36 ^ 15 * Y ^ 30 := h2
      _ ≤ 36 ^ 15 * N ^ 11 := h3
      _ ≤ N ^ 4 * N ^ 11 := h6
      _ = N ^ 15 := h4
  exact lt_irrefl _ hlt

/-- For `N ≥ 2^36` and `Y ≤ N^(11/30)`, the aggregate cubic block error is at most `1/N`. -/
theorem cubicBlockSamples_weighted_error_le_inv (N Y : ℕ)
    (hN : 2 ^ 36 ≤ N) (hY : Y ^ 30 ≤ N ^ 11)
    (S : Finset (ℕ × ℕ × ℕ))
    (hS : ∀ s ∈ S, CubicAdmissibleSample N Y s)
    (hinj : Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2) (S : Set (ℕ × ℕ × ℕ))) :
    ∑ h ∈ Finset.Icc 1 (cubicCutoff N),
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              cubicShellTaylorSample N s.1 h s.2.1 s.2.2‖ ≤
      1 / (N : ℝ) := by
  have hmain := cubicBlockSamples_weighted_error_le_two N Y hN S hS hinj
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
