module

public import Mathlib
public import DirichletDivisor.ThreeTen.ReciprocalDyadicFamily

set_option linter.style.whitespace false

@[expose] public section

/-!
# Counting the blocks of the explicit dyadic family

The accuracy ledger is closed on `reciprocalDyadicFamily`.  This module adds
the matching *counting* entries, so that the 11/36 budget can be read off:

* the distinct blocks `(X, B)` of the family number at most
  `3 R_N (log₂ Y + 1)`; across `H_N` harmonics, at most
  `6 N^{11/36} (log₂ Y + 1)` block queries;
* the columns `a < X₀` that no shell covers number at most `3 N^{11/36}`.

The cost of evaluating the `D+1` moments of each block is *not* counted
here; it remains a separate obligation.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The distinct blocks `(X, B)` of the dyadic family. -/
noncomputable def reciprocalDyadicBlocks (N Y : ℕ) : Finset (ℕ × ℕ) :=
  (reciprocalDyadicFamily N Y).image (fun s : ℕ × ℕ × ℕ => (s.1, s.2.1))

/-- An explicit finite superset of the blocks, indexed by shell `j` and
block number `q ≤ X_j / K_{X_j}`. -/
noncomputable def reciprocalDyadicBlockCover (N X₀ Y : ℕ) : Finset (ℕ × ℕ) :=
  (Finset.range (Nat.log 2 Y + 1)).biUnion
    (fun j =>
      (Finset.range
          (X₀ * 2 ^ j / reciprocalBlockLength N (X₀ * 2 ^ j) + 1)).image
        (fun q => (X₀ * 2 ^ j,
          X₀ * 2 ^ j + reciprocalBlockLength N (X₀ * 2 ^ j) * q)))

theorem reciprocalDyadicBlocks_subset_cover (N Y : ℕ) (hN : 1 ≤ N) :
    reciprocalDyadicBlocks N Y ⊆
      reciprocalDyadicBlockCover N (reciprocalShellStart N) Y := by
  have hX0pos := reciprocalShellStart_pos N hN
  intro p hp
  obtain ⟨s, hs, rfl⟩ := Finset.mem_image.1 hp
  obtain ⟨a, ha, rfl⟩ := Finset.mem_image.1 hs
  obtain ⟨hXa, haY⟩ := Finset.mem_Icc.1 ha
  have hle := reciprocalDyadicAnchor_le (reciprocalShellStart N) a hX0pos hXa
  have hlt := reciprocalDyadicAnchor_lt (reciprocalShellStart N) a hX0pos
  unfold reciprocalDyadicBlockCover
  refine Finset.mem_biUnion.2
    ⟨Nat.log 2 (a / reciprocalShellStart N), ?_, ?_⟩
  · apply Finset.mem_range.2
    apply Nat.lt_succ_of_le
    exact Nat.log_mono_right ((Nat.div_le_self _ _).trans haY)
  · refine Finset.mem_image.2
      ⟨(a - reciprocalDyadicAnchor (reciprocalShellStart N) a) /
          reciprocalBlockLength N
            (reciprocalDyadicAnchor (reciprocalShellStart N) a), ?_, ?_⟩
    · apply Finset.mem_range.2
      apply Nat.lt_succ_of_le
      refine Nat.div_le_div_right ?_
      show a - reciprocalDyadicAnchor (reciprocalShellStart N) a ≤
        reciprocalDyadicAnchor (reciprocalShellStart N) a
      omega
    · rfl

/-- One shell: at most `3 R_N` block numbers (this is the existing
`reciprocalBlockQueryCost_le` with one harmonic). -/
theorem reciprocal_blockCount_le (N X : ℕ) (hN : 1 ≤ N)
    (hX : 2 * reciprocalQuarterScale N ≤ (X : ℝ)) :
    ((X / reciprocalBlockLength N X : ℕ) : ℝ) + 1 ≤
      3 * reciprocalQuarterScale N := by
  have h := reciprocalBlockQueryCost_le N X 1 (by omega) hX
  have hdiv : ((X / reciprocalBlockLength N X : ℕ) : ℝ) ≤
      (X : ℝ) / (reciprocalBlockLength N X : ℝ) := Nat.cast_div_le
  simp only [Nat.cast_one, one_mul] at h
  linarith

theorem reciprocal_shellBlocks_card_le (N X : ℕ) (hN : 1 ≤ N)
    (hX : 2 * reciprocalQuarterScale N ≤ (X : ℝ)) :
    (((Finset.range (X / reciprocalBlockLength N X + 1)).image
        (fun q => (X, X + reciprocalBlockLength N X * q))).card : ℝ) ≤
      3 * reciprocalQuarterScale N := by
  have himg := Finset.card_image_le
    (s := Finset.range (X / reciprocalBlockLength N X + 1))
    (f := fun q => (X, X + reciprocalBlockLength N X * q))
  rw [Finset.card_range] at himg
  have hb := reciprocal_blockCount_le N X hN hX
  calc
    (((Finset.range (X / reciprocalBlockLength N X + 1)).image
        (fun q => (X, X + reciprocalBlockLength N X * q))).card : ℝ)
        ≤ ((X / reciprocalBlockLength N X + 1 : ℕ) : ℝ) := by
      exact_mod_cast himg
    _ = ((X / reciprocalBlockLength N X : ℕ) : ℝ) + 1 := Nat.cast_succ _
    _ ≤ 3 * reciprocalQuarterScale N := hb

theorem reciprocalShellStart_ge_two_scale (N : ℕ) (hN : 1 ≤ N) :
    2 * reciprocalQuarterScale N ≤ (reciprocalShellStart N : ℝ) := by
  have hH : (2 : ℝ) ≤ (reciprocalHarmonicCutoff N : ℝ) := by
    exact_mod_cast reciprocalHarmonicCutoff_ge_two N hN
  have hR : (0 : ℝ) ≤ reciprocalQuarterScale N :=
    (reciprocalQuarterScale_pos N (by omega)).le
  have h1 := reciprocalShellStart_ge N
  nlinarith

theorem reciprocalDyadicBlockCover_card_le (N Y : ℕ) (hN : 1 ≤ N) :
    ((reciprocalDyadicBlockCover N (reciprocalShellStart N) Y).card : ℝ) ≤
      ((Nat.log 2 Y : ℝ) + 1) * (3 * reciprocalQuarterScale N) := by
  have hstart := reciprocalShellStart_ge_two_scale N hN
  unfold reciprocalDyadicBlockCover
  have hcard := Finset.card_biUnion_le
    (s := Finset.range (Nat.log 2 Y + 1))
    (t := fun j =>
      (Finset.range
          (reciprocalShellStart N * 2 ^ j /
            reciprocalBlockLength N (reciprocalShellStart N * 2 ^ j) + 1)).image
        (fun q => (reciprocalShellStart N * 2 ^ j,
          reciprocalShellStart N * 2 ^ j +
            reciprocalBlockLength N (reciprocalShellStart N * 2 ^ j) * q)))
  calc
    _ ≤ ((∑ j ∈ Finset.range (Nat.log 2 Y + 1),
        ((Finset.range
          (reciprocalShellStart N * 2 ^ j /
            reciprocalBlockLength N (reciprocalShellStart N * 2 ^ j) + 1)).image
        (fun q => (reciprocalShellStart N * 2 ^ j,
          reciprocalShellStart N * 2 ^ j +
            reciprocalBlockLength N (reciprocalShellStart N * 2 ^ j) * q))).card
        : ℕ) : ℝ) := by exact_mod_cast hcard
    _ = ∑ j ∈ Finset.range (Nat.log 2 Y + 1),
        (((Finset.range
          (reciprocalShellStart N * 2 ^ j /
            reciprocalBlockLength N (reciprocalShellStart N * 2 ^ j) + 1)).image
        (fun q => (reciprocalShellStart N * 2 ^ j,
          reciprocalShellStart N * 2 ^ j +
            reciprocalBlockLength N (reciprocalShellStart N * 2 ^ j) * q))).card
        : ℝ) := by rw [Nat.cast_sum]
    _ ≤ ∑ _j ∈ Finset.range (Nat.log 2 Y + 1),
        3 * reciprocalQuarterScale N := by
      apply Finset.sum_le_sum
      intro j _
      have hXj : 2 * reciprocalQuarterScale N ≤
          ((reciprocalShellStart N * 2 ^ j : ℕ) : ℝ) := by
        have hge : reciprocalShellStart N ≤
            reciprocalShellStart N * 2 ^ j :=
          calc
            reciprocalShellStart N = reciprocalShellStart N * 1 :=
              (mul_one _).symm
            _ ≤ reciprocalShellStart N * 2 ^ j :=
              Nat.mul_le_mul_left _ Nat.one_le_two_pow
        exact hstart.trans (by exact_mod_cast hge)
      exact reciprocal_shellBlocks_card_le N
        (reciprocalShellStart N * 2 ^ j) hN hXj
    _ = ((Nat.log 2 Y : ℝ) + 1) * (3 * reciprocalQuarterScale N) := by
      simp [Finset.sum_const, Finset.card_range]

/-- Distinct blocks of the family: at most `3 R_N (log₂ Y + 1)`. -/
theorem reciprocalDyadicBlocks_card_le (N Y : ℕ) (hN : 1 ≤ N) :
    ((reciprocalDyadicBlocks N Y).card : ℝ) ≤
      ((Nat.log 2 Y : ℝ) + 1) * (3 * reciprocalQuarterScale N) := by
  have hsub := reciprocalDyadicBlocks_subset_cover N Y hN
  have hc : (reciprocalDyadicBlocks N Y).card ≤
      (reciprocalDyadicBlockCover N (reciprocalShellStart N) Y).card :=
    Finset.card_le_card hsub
  exact (Nat.cast_le.2 hc).trans (reciprocalDyadicBlockCover_card_le N Y hN)

/-- Block queries across all `H_N` harmonics: `O(N^{11/36} log Y)`. -/
theorem reciprocalDyadicBlocks_queryCount_le (N Y : ℕ) (hN : 1 ≤ N) :
    (reciprocalHarmonicCutoff N : ℝ) *
        ((reciprocalDyadicBlocks N Y).card : ℝ) ≤
      6 * (N : ℝ) ^ (11 / 36 : ℝ) * ((Nat.log 2 Y : ℝ) + 1) := by
  have hcard := reciprocalDyadicBlocks_card_le N Y hN
  have hbudget := reciprocalCutoffScaleBudget_le N hN
  have hH : (0 : ℝ) ≤ (reciprocalHarmonicCutoff N : ℝ) := Nat.cast_nonneg _
  have hL : (0 : ℝ) ≤ (Nat.log 2 Y : ℝ) + 1 := by positivity
  calc
    (reciprocalHarmonicCutoff N : ℝ) *
        ((reciprocalDyadicBlocks N Y).card : ℝ)
        ≤ (reciprocalHarmonicCutoff N : ℝ) *
          (((Nat.log 2 Y : ℝ) + 1) * (3 * reciprocalQuarterScale N)) :=
      mul_le_mul_of_nonneg_left hcard hH
    _ = ((Nat.log 2 Y : ℝ) + 1) *
          (3 * ((reciprocalHarmonicCutoff N : ℝ) *
            reciprocalQuarterScale N)) := by ring
    _ ≤ ((Nat.log 2 Y : ℝ) + 1) * (6 * (N : ℝ) ^ (11 / 36 : ℝ)) :=
      mul_le_mul_of_nonneg_left (by linarith) hL
    _ = 6 * (N : ℝ) ^ (11 / 36 : ℝ) * ((Nat.log 2 Y : ℝ) + 1) := by ring

/-- The columns below the first shell: at most `3 N^{11/36}` of them. -/
theorem reciprocalShellStart_le_rpow (N : ℕ) (hN : 1 ≤ N) :
    (reciprocalShellStart N : ℝ) ≤ 3 * (N : ℝ) ^ (11 / 36 : ℝ) := by
  have hlt := reciprocalShellStart_lt N (by omega)
  have hbudget := reciprocalCutoffScaleBudget_le N hN
  have hN1 : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  have hone : (1 : ℝ) ≤ (N : ℝ) ^ (11 / 36 : ℝ) :=
    Real.one_le_rpow hN1 (by norm_num)
  linarith

end ThreeTen
end DirichletDivisor
