module

public import Mathlib
public import DirichletDivisor.ThreeTen.ReciprocalBlockErrorLedger

set_option linter.style.whitespace false

@[expose] public section

/-!
# An explicit admissible dyadic block-sample family

This module exhibits the family used by
`reciprocalBlockSamples_weighted_error_le_inv`.

Start at `X₀ = ⌈H_N R_N⌉`.  Each column `a ∈ [X₀, Y]` lies in exactly one
dyadic shell `[X₀ 2^j, X₀ 2^{j+1})` with anchor `X = X₀ 2^j`.  Inside the
shell, the blocks have the actual floor length `K_X`, so `a` is the `k`-th
element of the block starting at `B = X + K_X ⌊(a-X)/K_X⌋`, with
`k = (a-X) mod K_X`.  The sample of `a` is `(X, B, k)`.

Because the sample of `a` has column `B + k = a` by `Nat.div_add_mod`, the
column map is injective on the family by construction, and the family's
columns are exactly `[X₀, Y]`.  Blocks that reach a shell boundary or `Y`
appear as truncated blocks, i.e. samples with `k` ranging over a prefix.

Not covered: columns `a < X₀`, and the harmonic tail `h > H_N`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem reciprocalHarmonicCutoff_one_le (N : ℕ) :
    1 ≤ reciprocalHarmonicCutoff N := by
  unfold reciprocalHarmonicCutoff
  omega

/-- First shell anchor `⌈H_N R_N⌉`. -/
noncomputable def reciprocalShellStart (N : ℕ) : ℕ :=
  ⌈(reciprocalHarmonicCutoff N : ℝ) * reciprocalQuarterScale N⌉₊

theorem reciprocalShellStart_ge (N : ℕ) :
    (reciprocalHarmonicCutoff N : ℝ) * reciprocalQuarterScale N ≤
      (reciprocalShellStart N : ℝ) :=
  Nat.le_ceil _

/-- The columns below the first shell number at most `H_N R_N + 1`. -/
theorem reciprocalShellStart_lt (N : ℕ) (hN : 0 < N) :
    (reciprocalShellStart N : ℝ) <
      (reciprocalHarmonicCutoff N : ℝ) * reciprocalQuarterScale N + 1 := by
  have hR := reciprocalQuarterScale_pos N hN
  exact Nat.ceil_lt_add_one (mul_nonneg (Nat.cast_nonneg _) hR.le)

theorem reciprocalShellStart_pos (N : ℕ) (hN : 1 ≤ N) :
    0 < reciprocalShellStart N := by
  have hH : (1 : ℝ) ≤ (reciprocalHarmonicCutoff N : ℝ) := by
    exact_mod_cast reciprocalHarmonicCutoff_one_le N
  have hR := reciprocalQuarterScale_ge_one N hN
  unfold reciprocalShellStart
  apply Nat.ceil_pos.2
  exact mul_pos (lt_of_lt_of_le one_pos hH) (lt_of_lt_of_le one_pos hR)

/-! ### Dyadic anchors -/

/-- The anchor `X₀ 2^j` of the shell containing column `a`. -/
noncomputable def reciprocalDyadicAnchor (X₀ a : ℕ) : ℕ :=
  X₀ * 2 ^ Nat.log 2 (a / X₀)

theorem reciprocalDyadicAnchor_ge (X₀ a : ℕ) :
    X₀ ≤ reciprocalDyadicAnchor X₀ a := by
  unfold reciprocalDyadicAnchor
  calc
    X₀ = X₀ * 1 := (mul_one _).symm
    _ ≤ X₀ * 2 ^ Nat.log 2 (a / X₀) :=
      Nat.mul_le_mul_left _ Nat.one_le_two_pow

theorem reciprocalDyadicAnchor_le (X₀ a : ℕ) (hX₀ : 0 < X₀) (ha : X₀ ≤ a) :
    reciprocalDyadicAnchor X₀ a ≤ a := by
  have hq : a / X₀ ≠ 0 := (Nat.div_pos ha hX₀).ne'
  have h1 : 2 ^ Nat.log 2 (a / X₀) ≤ a / X₀ := Nat.pow_log_le_self 2 hq
  unfold reciprocalDyadicAnchor
  calc
    X₀ * 2 ^ Nat.log 2 (a / X₀) ≤ X₀ * (a / X₀) := Nat.mul_le_mul_left _ h1
    _ ≤ a := Nat.mul_div_le a X₀

/-- The shell is dyadic: `a < 2 X`. -/
theorem reciprocalDyadicAnchor_lt (X₀ a : ℕ) (hX₀ : 0 < X₀) :
    a < 2 * reciprocalDyadicAnchor X₀ a := by
  have h2 : a / X₀ < 2 ^ (Nat.log 2 (a / X₀) + 1) :=
    Nat.lt_pow_succ_log_self (by norm_num) _
  have h3 : a < 2 ^ (Nat.log 2 (a / X₀) + 1) * X₀ :=
    (Nat.div_lt_iff_lt_mul hX₀).1 h2
  unfold reciprocalDyadicAnchor
  calc
    a < 2 ^ (Nat.log 2 (a / X₀) + 1) * X₀ := h3
    _ = 2 * (X₀ * 2 ^ Nat.log 2 (a / X₀)) := by
      rw [pow_succ]
      ring

/-! ### The sample of a column -/

/-- The sample `(X, B, k)` of column `a`. -/
noncomputable def reciprocalColumnSample (N X₀ a : ℕ) : ℕ × ℕ × ℕ :=
  (reciprocalDyadicAnchor X₀ a,
    reciprocalDyadicAnchor X₀ a +
      reciprocalBlockLength N (reciprocalDyadicAnchor X₀ a) *
        ((a - reciprocalDyadicAnchor X₀ a) /
          reciprocalBlockLength N (reciprocalDyadicAnchor X₀ a)),
    (a - reciprocalDyadicAnchor X₀ a) %
      reciprocalBlockLength N (reciprocalDyadicAnchor X₀ a))

theorem reciprocalColumnSample_column (N X₀ a : ℕ)
    (hle : reciprocalDyadicAnchor X₀ a ≤ a) :
    (reciprocalColumnSample N X₀ a).2.1 +
        (reciprocalColumnSample N X₀ a).2.2 = a := by
  have hdm := Nat.div_add_mod
    (a - reciprocalDyadicAnchor X₀ a)
    (reciprocalBlockLength N (reciprocalDyadicAnchor X₀ a))
  unfold reciprocalColumnSample
  dsimp only
  omega

/-- The explicit family: the samples of all columns `X₀ ≤ a ≤ Y`. -/
noncomputable def reciprocalDyadicFamily (N Y : ℕ) : Finset (ℕ × ℕ × ℕ) :=
  (Finset.Icc (reciprocalShellStart N) Y).image
    (reciprocalColumnSample N (reciprocalShellStart N))

theorem reciprocalColumnSample_admissible (N Y a : ℕ) (hN : 1 ≤ N)
    (hXa : reciprocalShellStart N ≤ a) (haY : a ≤ Y) :
    ReciprocalAdmissibleSample N Y
      (reciprocalColumnSample N (reciprocalShellStart N) a) := by
  have hX0pos := reciprocalShellStart_pos N hN
  have hanc_ge := reciprocalDyadicAnchor_ge (reciprocalShellStart N) a
  have hanc_le := reciprocalDyadicAnchor_le (reciprocalShellStart N) a
    hX0pos hXa
  have hcol := reciprocalColumnSample_column N (reciprocalShellStart N) a
    hanc_le
  have hH : (1 : ℝ) ≤ (reciprocalHarmonicCutoff N : ℝ) := by
    exact_mod_cast reciprocalHarmonicCutoff_one_le N
  have hRnn : (0 : ℝ) ≤ reciprocalQuarterScale N :=
    (reciprocalQuarterScale_pos N (by omega)).le
  have hlow :
      (reciprocalHarmonicCutoff N : ℝ) * reciprocalQuarterScale N ≤
        (reciprocalDyadicAnchor (reciprocalShellStart N) a : ℝ) :=
    (reciprocalShellStart_ge N).trans (by exact_mod_cast hanc_ge)
  have hRle : reciprocalQuarterScale N ≤
      (reciprocalDyadicAnchor (reciprocalShellStart N) a : ℝ) :=
    le_trans (le_mul_of_one_le_left hRnn hH) hlow
  have hKpos := reciprocalBlockLength_pos N
    (reciprocalDyadicAnchor (reciprocalShellStart N) a) (by omega) hRle
  refine ⟨hlow, ?_, ?_, ?_⟩
  · unfold reciprocalColumnSample
    dsimp only
    exact Nat.le_add_right _ _
  · unfold reciprocalColumnSample
    dsimp only
    exact Nat.mod_lt _ hKpos
  · rw [hcol]
    exact haY

theorem reciprocalDyadicFamily_admissible (N Y : ℕ) (hN : 1 ≤ N) :
    ∀ s ∈ reciprocalDyadicFamily N Y, ReciprocalAdmissibleSample N Y s := by
  intro s hs
  obtain ⟨a, ha, rfl⟩ := Finset.mem_image.1 hs
  obtain ⟨h1, h2⟩ := Finset.mem_Icc.1 ha
  exact reciprocalColumnSample_admissible N Y a hN h1 h2

theorem reciprocalDyadicFamily_injOn (N Y : ℕ) (hN : 1 ≤ N) :
    Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2)
      (reciprocalDyadicFamily N Y : Set (ℕ × ℕ × ℕ)) := by
  have hX0pos := reciprocalShellStart_pos N hN
  intro s₁ hs₁ s₂ hs₂ h
  obtain ⟨a₁, ha₁, rfl⟩ := Finset.mem_image.1 (Finset.mem_coe.1 hs₁)
  obtain ⟨a₂, ha₂, rfl⟩ := Finset.mem_image.1 (Finset.mem_coe.1 hs₂)
  have c₁ := reciprocalColumnSample_column N (reciprocalShellStart N) a₁
    (reciprocalDyadicAnchor_le _ a₁ hX0pos (Finset.mem_Icc.1 ha₁).1)
  have c₂ := reciprocalColumnSample_column N (reciprocalShellStart N) a₂
    (reciprocalDyadicAnchor_le _ a₂ hX0pos (Finset.mem_Icc.1 ha₂).1)
  have h' :
      (reciprocalColumnSample N (reciprocalShellStart N) a₁).2.1 +
          (reciprocalColumnSample N (reciprocalShellStart N) a₁).2.2 =
        (reciprocalColumnSample N (reciprocalShellStart N) a₂).2.1 +
          (reciprocalColumnSample N (reciprocalShellStart N) a₂).2.2 := h
  rw [c₁, c₂] at h'
  rw [h']

/-- The family covers exactly the columns `[X₀, Y]`. -/
theorem reciprocalDyadicFamily_columns (N Y : ℕ) (hN : 1 ≤ N) :
    (reciprocalDyadicFamily N Y).image
        (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2) =
      Finset.Icc (reciprocalShellStart N) Y := by
  have hX0pos := reciprocalShellStart_pos N hN
  ext a
  constructor
  · intro ha
    obtain ⟨s, hs, rfl⟩ := Finset.mem_image.1 ha
    obtain ⟨b, hb, rfl⟩ := Finset.mem_image.1 hs
    have c := reciprocalColumnSample_column N (reciprocalShellStart N) b
      (reciprocalDyadicAnchor_le _ b hX0pos (Finset.mem_Icc.1 hb).1)
    have c' :
        (reciprocalColumnSample N (reciprocalShellStart N) b).2.1 +
          (reciprocalColumnSample N (reciprocalShellStart N) b).2.2 = b := c
    show (reciprocalColumnSample N (reciprocalShellStart N) b).2.1 +
          (reciprocalColumnSample N (reciprocalShellStart N) b).2.2 ∈ _
    rw [c']
    exact hb
  · intro ha
    refine Finset.mem_image.2
      ⟨reciprocalColumnSample N (reciprocalShellStart N) a,
        Finset.mem_image.2 ⟨a, ha, rfl⟩, ?_⟩
    exact reciprocalColumnSample_column N (reciprocalShellStart N) a
      (reciprocalDyadicAnchor_le _ a hX0pos (Finset.mem_Icc.1 ha).1)

/-- **The aggregate ledger, closed on an actual family.**  For `N ≥ 2^36`
and `Y^36 ≤ N^13` (i.e. `Y ≤ N^{13/36}`), the weighted block error of the
explicit dyadic family over `1 ≤ h ≤ H_N` is at most `1/N`. -/
theorem reciprocalDyadicFamily_weighted_error_le_inv (N Y : ℕ)
    (hN : 2 ^ 36 ≤ N) (hY : Y ^ 36 ≤ N ^ 13) :
    ∑ h ∈ Finset.Icc 1 (reciprocalHarmonicCutoff N),
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ reciprocalDyadicFamily N Y,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              reciprocalShellTaylorSample N s.1 h s.2.1 s.2.2‖ ≤
      1 / (N : ℝ) := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  exact reciprocalBlockSamples_weighted_error_le_inv N Y hN hY
    (reciprocalDyadicFamily N Y)
    (reciprocalDyadicFamily_admissible N Y hN1)
    (reciprocalDyadicFamily_injOn N Y hN1)

/-- Same, with the sharper `2(4π+2) Y²/N²` form. -/
theorem reciprocalDyadicFamily_weighted_error_le_two (N Y : ℕ)
    (hN : 2 ^ 36 ≤ N) :
    ∑ h ∈ Finset.Icc 1 (reciprocalHarmonicCutoff N),
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ reciprocalDyadicFamily N Y,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              reciprocalShellTaylorSample N s.1 h s.2.1 s.2.2‖ ≤
      2 * (4 * Real.pi + 2) * (Y : ℝ) ^ 2 / (N : ℝ) ^ 2 := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  exact reciprocalBlockSamples_weighted_error_le_two N Y hN
    (reciprocalDyadicFamily N Y)
    (reciprocalDyadicFamily_admissible N Y hN1)
    (reciprocalDyadicFamily_injOn N Y hN1)

/-! ### Link to the table-size hypothesis -/

/-- `Y^36 ≤ N^13` gives `Y ≤ N^{13/36}`, the shell upper bound used by
`reciprocalLargeRange_of_shell_upper` and the key-count theorems. -/
theorem reciprocal_nat_le_rpow_of_pow36 (N Y : ℕ) (hY : Y ^ 36 ≤ N ^ 13) :
    (Y : ℝ) ≤ (N : ℝ) ^ (13 / 36 : ℝ) := by
  have hY' : (Y : ℝ) ^ 36 ≤ (N : ℝ) ^ 13 := by exact_mod_cast hY
  have hpow : ((N : ℝ) ^ (13 / 36 : ℝ)) ^ (36 : ℕ) = (N : ℝ) ^ 13 := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (Nat.cast_nonneg N)]
    norm_num
  rw [← hpow] at hY'
  exact (pow_le_pow_iff_left₀ (Nat.cast_nonneg Y)
    (Real.rpow_nonneg (Nat.cast_nonneg N) _) (by norm_num)).1 hY'

/-- Every anchor of the family obeys `X ≤ N^{13/36}`, as required by
`reciprocalLargeRange_of_shell_upper`. -/
theorem reciprocalDyadicFamily_anchor_le_rpow (N Y : ℕ) (hN : 1 ≤ N)
    (hY : Y ^ 36 ≤ N ^ 13) :
    ∀ s ∈ reciprocalDyadicFamily N Y,
      (s.1 : ℝ) ≤ (N : ℝ) ^ (13 / 36 : ℝ) := by
  intro s hs
  obtain ⟨_, h2, _, h4⟩ := reciprocalDyadicFamily_admissible N Y hN s hs
  have h : s.1 ≤ Y := by omega
  exact (Nat.cast_le.2 h).trans (reciprocal_nat_le_rpow_of_pow36 N Y hY)

end ThreeTen
end DirichletDivisor
