module

public import DirichletDivisor.ThreeTen.ReciprocalDyadicFamily
public import DirichletDivisor.FrequencyLocalized.CubicAggregateLedger

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-! # Explicit cubic dyadic block family and its counting

Columns `a ∈ [X₀, Y]` with `X₀ = ⌈N^(3/10)⌉` are grouped into dyadic shells `[X₀2^j, X₀2^(j+1))`;
inside a shell the blocks have length `K_X = ⌊X / N^(7/30)⌋`.  Columns `a < X₀` (at most
`N^(3/10) + 1` of them) are left to the direct `B₂` evaluation.  Counting: at most
`3 N^(7/30) (log₂ Y + 1)` distinct blocks, hence at most `6 N^(3/10) (log₂ Y + 1)` block queries
across all harmonics.  The cost of evaluating the cubic moments is *not* counted here. -/

noncomputable def cubicShellStart (N : ℕ) : ℕ := ⌈(N : ℝ) ^ (3 / 10 : ℝ)⌉₊

theorem cubicShellStart_ge (N : ℕ) : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (cubicShellStart N : ℝ) :=
  Nat.le_ceil _

theorem cubicShellStart_lt (N : ℕ) : (cubicShellStart N : ℝ) < (N : ℝ) ^ (3 / 10 : ℝ) + 1 :=
  Nat.ceil_lt_add_one (Real.rpow_nonneg (Nat.cast_nonneg N) _)

theorem one_le_rpow_three_tenths (N : ℕ) (hN : 1 ≤ N) : (1 : ℝ) ≤ (N : ℝ) ^ (3 / 10 : ℝ) :=
  Real.one_le_rpow (by exact_mod_cast hN) (by norm_num)

theorem cubicShellStart_pos (N : ℕ) (hN : 1 ≤ N) : 0 < cubicShellStart N := by
  have h := one_le_rpow_three_tenths N hN
  have h2 := cubicShellStart_ge N
  have : (0 : ℝ) < (cubicShellStart N : ℝ) := by linarith
  exact_mod_cast this

theorem cubicScale_le_rpow (N : ℕ) (hN : 1 ≤ N) :
    cubicScale N ≤ (N : ℝ) ^ (3 / 10 : ℝ) := by
  unfold cubicScale
  exact Real.rpow_le_rpow_of_exponent_le (by exact_mod_cast hN) (by norm_num)

theorem cubicBlockLength_pos (N X : ℕ) (hN : 1 ≤ N) (hXscale : cubicScale N ≤ (X : ℝ)) :
    0 < cubicBlockLength N X := by
  have hR := cubicScale_pos N hN
  have h1 : (1 : ℝ) ≤ (X : ℝ) / cubicScale N := by
    rw [le_div_iff₀ hR]
    linarith
  unfold cubicBlockLength
  exact Nat.floor_pos.2 h1

/-- The sample `(X, B, k)` of column `a`. -/
noncomputable def cubicColumnSample (N X₀ a : ℕ) : ℕ × ℕ × ℕ :=
  (reciprocalDyadicAnchor X₀ a,
    reciprocalDyadicAnchor X₀ a +
      cubicBlockLength N (reciprocalDyadicAnchor X₀ a) *
        ((a - reciprocalDyadicAnchor X₀ a) / cubicBlockLength N (reciprocalDyadicAnchor X₀ a)),
    (a - reciprocalDyadicAnchor X₀ a) % cubicBlockLength N (reciprocalDyadicAnchor X₀ a))

theorem cubicColumnSample_column (N X₀ a : ℕ) (hle : reciprocalDyadicAnchor X₀ a ≤ a) :
    (cubicColumnSample N X₀ a).2.1 + (cubicColumnSample N X₀ a).2.2 = a := by
  have hdm := Nat.div_add_mod (a - reciprocalDyadicAnchor X₀ a)
    (cubicBlockLength N (reciprocalDyadicAnchor X₀ a))
  unfold cubicColumnSample
  dsimp only
  omega

noncomputable def cubicDyadicFamily (N Y : ℕ) : Finset (ℕ × ℕ × ℕ) :=
  (Finset.Icc (cubicShellStart N) Y).image (cubicColumnSample N (cubicShellStart N))

theorem cubicColumnSample_admissible (N Y a : ℕ) (hN : 1 ≤ N)
    (hXa : cubicShellStart N ≤ a) (haY : a ≤ Y) :
    CubicAdmissibleSample N Y (cubicColumnSample N (cubicShellStart N) a) := by
  have hX0pos := cubicShellStart_pos N hN
  have hanc_ge := reciprocalDyadicAnchor_ge (cubicShellStart N) a
  have hanc_le := reciprocalDyadicAnchor_le (cubicShellStart N) a hX0pos hXa
  have hcol := cubicColumnSample_column N (cubicShellStart N) a hanc_le
  have hlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (reciprocalDyadicAnchor (cubicShellStart N) a : ℝ) :=
    (cubicShellStart_ge N).trans (by exact_mod_cast hanc_ge)
  have hRle : cubicScale N ≤ (reciprocalDyadicAnchor (cubicShellStart N) a : ℝ) :=
    (cubicScale_le_rpow N hN).trans hlow
  have hKpos := cubicBlockLength_pos N (reciprocalDyadicAnchor (cubicShellStart N) a) hN hRle
  refine ⟨hlow, ?_, ?_, ?_⟩
  · unfold cubicColumnSample
    dsimp only
    exact Nat.le_add_right _ _
  · unfold cubicColumnSample
    dsimp only
    exact Nat.mod_lt _ hKpos
  · rw [hcol]
    exact haY

theorem cubicDyadicFamily_admissible (N Y : ℕ) (hN : 1 ≤ N) :
    ∀ s ∈ cubicDyadicFamily N Y, CubicAdmissibleSample N Y s := by
  intro s hs
  obtain ⟨a, ha, rfl⟩ := Finset.mem_image.1 hs
  obtain ⟨h1, h2⟩ := Finset.mem_Icc.1 ha
  exact cubicColumnSample_admissible N Y a hN h1 h2

theorem cubicDyadicFamily_injOn (N Y : ℕ) (hN : 1 ≤ N) :
    Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2) (cubicDyadicFamily N Y : Set (ℕ × ℕ × ℕ)) := by
  have hX0pos := cubicShellStart_pos N hN
  intro s₁ hs₁ s₂ hs₂ h
  obtain ⟨a₁, ha₁, rfl⟩ := Finset.mem_image.1 (Finset.mem_coe.1 hs₁)
  obtain ⟨a₂, ha₂, rfl⟩ := Finset.mem_image.1 (Finset.mem_coe.1 hs₂)
  have c₁ := cubicColumnSample_column N (cubicShellStart N) a₁
    (reciprocalDyadicAnchor_le _ a₁ hX0pos (Finset.mem_Icc.1 ha₁).1)
  have c₂ := cubicColumnSample_column N (cubicShellStart N) a₂
    (reciprocalDyadicAnchor_le _ a₂ hX0pos (Finset.mem_Icc.1 ha₂).1)
  have h' : (cubicColumnSample N (cubicShellStart N) a₁).2.1 +
        (cubicColumnSample N (cubicShellStart N) a₁).2.2 =
      (cubicColumnSample N (cubicShellStart N) a₂).2.1 +
        (cubicColumnSample N (cubicShellStart N) a₂).2.2 := h
  rw [c₁, c₂] at h'
  rw [h']

theorem cubicDyadicFamily_columns (N Y : ℕ) (hN : 1 ≤ N) :
    (cubicDyadicFamily N Y).image (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2) =
      Finset.Icc (cubicShellStart N) Y := by
  have hX0pos := cubicShellStart_pos N hN
  ext a
  constructor
  · intro ha
    obtain ⟨s, hs, rfl⟩ := Finset.mem_image.1 ha
    obtain ⟨b, hb, rfl⟩ := Finset.mem_image.1 hs
    have c := cubicColumnSample_column N (cubicShellStart N) b
      (reciprocalDyadicAnchor_le _ b hX0pos (Finset.mem_Icc.1 hb).1)
    have c' : (cubicColumnSample N (cubicShellStart N) b).2.1 +
        (cubicColumnSample N (cubicShellStart N) b).2.2 = b := c
    show (cubicColumnSample N (cubicShellStart N) b).2.1 +
          (cubicColumnSample N (cubicShellStart N) b).2.2 ∈ _
    rw [c']
    exact hb
  · intro ha
    refine Finset.mem_image.2 ⟨cubicColumnSample N (cubicShellStart N) a,
        Finset.mem_image.2 ⟨a, ha, rfl⟩, ?_⟩
    exact cubicColumnSample_column N (cubicShellStart N) a
      (reciprocalDyadicAnchor_le _ a hX0pos (Finset.mem_Icc.1 ha).1)

/-- The aggregate ledger, closed on the explicit cubic family. -/
theorem cubicDyadicFamily_weighted_error_le_inv (N Y : ℕ)
    (hN : 2 ^ 36 ≤ N) (hY : Y ^ 30 ≤ N ^ 11) :
    ∑ h ∈ Finset.Icc 1 (cubicCutoff N),
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ cubicDyadicFamily N Y,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              cubicShellTaylorSample N s.1 h s.2.1 s.2.2‖ ≤ 1 / (N : ℝ) := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  exact cubicBlockSamples_weighted_error_le_inv N Y hN hY (cubicDyadicFamily N Y)
    (cubicDyadicFamily_admissible N Y hN1) (cubicDyadicFamily_injOn N Y hN1)

/-! ### Counting -/

noncomputable def cubicDyadicBlocks (N Y : ℕ) : Finset (ℕ × ℕ) :=
  (cubicDyadicFamily N Y).image (fun s : ℕ × ℕ × ℕ => (s.1, s.2.1))

noncomputable def cubicDyadicBlockCover (N X₀ Y : ℕ) : Finset (ℕ × ℕ) :=
  (Finset.range (Nat.log 2 Y + 1)).biUnion
    (fun j =>
      (Finset.range (X₀ * 2 ^ j / cubicBlockLength N (X₀ * 2 ^ j) + 1)).image
        (fun q => (X₀ * 2 ^ j, X₀ * 2 ^ j + cubicBlockLength N (X₀ * 2 ^ j) * q)))

theorem cubicDyadicBlocks_subset_cover (N Y : ℕ) (hN : 1 ≤ N) :
    cubicDyadicBlocks N Y ⊆ cubicDyadicBlockCover N (cubicShellStart N) Y := by
  have hX0pos := cubicShellStart_pos N hN
  intro p hp
  obtain ⟨s, hs, rfl⟩ := Finset.mem_image.1 hp
  obtain ⟨a, ha, rfl⟩ := Finset.mem_image.1 hs
  obtain ⟨hXa, haY⟩ := Finset.mem_Icc.1 ha
  have hle := reciprocalDyadicAnchor_le (cubicShellStart N) a hX0pos hXa
  have hlt := reciprocalDyadicAnchor_lt (cubicShellStart N) a hX0pos
  unfold cubicDyadicBlockCover
  refine Finset.mem_biUnion.2 ⟨Nat.log 2 (a / cubicShellStart N), ?_, ?_⟩
  · apply Finset.mem_range.2
    apply Nat.lt_succ_of_le
    exact Nat.log_mono_right ((Nat.div_le_self _ _).trans haY)
  · refine Finset.mem_image.2
      ⟨(a - reciprocalDyadicAnchor (cubicShellStart N) a) /
          cubicBlockLength N (reciprocalDyadicAnchor (cubicShellStart N) a), ?_, ?_⟩
    · apply Finset.mem_range.2
      apply Nat.lt_succ_of_le
      refine Nat.div_le_div_right ?_
      show a - reciprocalDyadicAnchor (cubicShellStart N) a ≤
        reciprocalDyadicAnchor (cubicShellStart N) a
      omega
    · rfl

/-- One shell: at most `3 R` block numbers, `R = N^(7/30)`. -/
theorem cubic_blockCount_le (N X : ℕ) (hN : 1 ≤ N) (hX : 2 * cubicScale N ≤ (X : ℝ)) :
    ((X / cubicBlockLength N X : ℕ) : ℝ) + 1 ≤ 3 * cubicScale N := by
  have hR := cubicScale_pos N hN
  have hR1 := one_le_cubicScale N hN
  have hq : (X : ℝ) / cubicScale N < (cubicBlockLength N X : ℝ) + 1 := by
    unfold cubicBlockLength
    exact Nat.lt_floor_add_one _
  have hXR : 2 ≤ (X : ℝ) / cubicScale N := by
    rw [le_div_iff₀ hR]
    linarith
  have hhalf : (X : ℝ) / (2 * cubicScale N) = ((X : ℝ) / cubicScale N) / 2 := by
    field_simp
  have hKge : (X : ℝ) / (2 * cubicScale N) ≤ (cubicBlockLength N X : ℝ) := by
    rw [hhalf]
    linarith
  have hXpos : (0 : ℝ) < X := by linarith
  have hKpos : (0 : ℝ) < (cubicBlockLength N X : ℝ) :=
    lt_of_lt_of_le (div_pos hXpos (by positivity)) hKge
  have hdiv : ((X / cubicBlockLength N X : ℕ) : ℝ) ≤ (X : ℝ) / (cubicBlockLength N X : ℝ) :=
    Nat.cast_div_le
  have hXle : (X : ℝ) ≤ (cubicBlockLength N X : ℝ) * (2 * cubicScale N) :=
    (div_le_iff₀ (by positivity)).1 hKge
  have h2R : (X : ℝ) / (cubicBlockLength N X : ℝ) ≤ 2 * cubicScale N := by
    rw [div_le_iff₀ hKpos]
    linarith
  linarith

theorem cubic_shellBlocks_card_le (N X : ℕ) (hN : 1 ≤ N) (hX : 2 * cubicScale N ≤ (X : ℝ)) :
    (((Finset.range (X / cubicBlockLength N X + 1)).image
        (fun q => (X, X + cubicBlockLength N X * q))).card : ℝ) ≤ 3 * cubicScale N := by
  have himg := Finset.card_image_le (s := Finset.range (X / cubicBlockLength N X + 1))
    (f := fun q => (X, X + cubicBlockLength N X * q))
  rw [Finset.card_range] at himg
  have hb := cubic_blockCount_le N X hN hX
  calc (((Finset.range (X / cubicBlockLength N X + 1)).image
        (fun q => (X, X + cubicBlockLength N X * q))).card : ℝ)
        ≤ ((X / cubicBlockLength N X + 1 : ℕ) : ℝ) := by exact_mod_cast himg
    _ = ((X / cubicBlockLength N X : ℕ) : ℝ) + 1 := Nat.cast_succ _
    _ ≤ 3 * cubicScale N := hb

theorem two_le_rpow_one_fifteenth (N : ℕ) (hN : 2 ^ 36 ≤ N) :
    (2 : ℝ) ≤ (N : ℝ) ^ (1 / 15 : ℝ) := by
  have hNr : ((2 : ℝ) ^ (15 : ℕ)) ≤ (N : ℝ) := by
    have : (2 : ℝ) ^ (15 : ℕ) ≤ (2 : ℝ) ^ (36 : ℕ) := pow_le_pow_right₀ (by norm_num) (by norm_num)
    have h2 : ((2 : ℝ) ^ (36 : ℕ)) ≤ (N : ℝ) := by exact_mod_cast hN
    linarith
  have h1 : ((2 : ℝ) ^ (15 : ℕ)) ^ (1 / 15 : ℝ) ≤ (N : ℝ) ^ (1 / 15 : ℝ) :=
    Real.rpow_le_rpow (by positivity) hNr (by norm_num)
  have h2 : ((2 : ℝ) ^ (15 : ℕ)) ^ (1 / 15 : ℝ) = 2 := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
    have h6 : ((15 : ℕ) : ℝ) * (1 / 15 : ℝ) = ((1 : ℕ) : ℝ) := by norm_num
    rw [h6, Real.rpow_natCast]
    norm_num
  linarith

theorem cubicScale_mul_rpow (N : ℕ) (hN : 1 ≤ N) :
    cubicScale N * (N : ℝ) ^ (1 / 15 : ℝ) = (N : ℝ) ^ (3 / 10 : ℝ) := by
  unfold cubicScale
  rw [← Real.rpow_add (by exact_mod_cast hN)]
  norm_num

theorem cubicShellStart_ge_two_scale (N : ℕ) (hN : 2 ^ 36 ≤ N) :
    2 * cubicScale N ≤ (cubicShellStart N : ℝ) := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  have hR := cubicScale_pos N hN1
  have h2 := two_le_rpow_one_fifteenth N hN
  have h3 := cubicScale_mul_rpow N hN1
  have h4 := cubicShellStart_ge N
  nlinarith

theorem cubicDyadicBlockCover_card_le (N Y : ℕ) (hN : 2 ^ 36 ≤ N) :
    ((cubicDyadicBlockCover N (cubicShellStart N) Y).card : ℝ) ≤
      ((Nat.log 2 Y : ℝ) + 1) * (3 * cubicScale N) := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  have hstart := cubicShellStart_ge_two_scale N hN
  unfold cubicDyadicBlockCover
  have hcard := Finset.card_biUnion_le
    (s := Finset.range (Nat.log 2 Y + 1))
    (t := fun j =>
      (Finset.range (cubicShellStart N * 2 ^ j /
            cubicBlockLength N (cubicShellStart N * 2 ^ j) + 1)).image
        (fun q => (cubicShellStart N * 2 ^ j, cubicShellStart N * 2 ^ j +
            cubicBlockLength N (cubicShellStart N * 2 ^ j) * q)))
  calc
    _ ≤ ((∑ j ∈ Finset.range (Nat.log 2 Y + 1),
        ((Finset.range (cubicShellStart N * 2 ^ j /
            cubicBlockLength N (cubicShellStart N * 2 ^ j) + 1)).image
        (fun q => (cubicShellStart N * 2 ^ j, cubicShellStart N * 2 ^ j +
            cubicBlockLength N (cubicShellStart N * 2 ^ j) * q))).card : ℕ) : ℝ) := by
      exact_mod_cast hcard
    _ = ∑ j ∈ Finset.range (Nat.log 2 Y + 1),
        (((Finset.range (cubicShellStart N * 2 ^ j /
            cubicBlockLength N (cubicShellStart N * 2 ^ j) + 1)).image
        (fun q => (cubicShellStart N * 2 ^ j, cubicShellStart N * 2 ^ j +
            cubicBlockLength N (cubicShellStart N * 2 ^ j) * q))).card : ℝ) := by
      rw [Nat.cast_sum]
    _ ≤ ∑ _j ∈ Finset.range (Nat.log 2 Y + 1), 3 * cubicScale N := by
      apply Finset.sum_le_sum
      intro j _
      have hXj : 2 * cubicScale N ≤ ((cubicShellStart N * 2 ^ j : ℕ) : ℝ) := by
        have hge : cubicShellStart N ≤ cubicShellStart N * 2 ^ j :=
          calc cubicShellStart N = cubicShellStart N * 1 := (mul_one _).symm
            _ ≤ cubicShellStart N * 2 ^ j := Nat.mul_le_mul_left _ Nat.one_le_two_pow
        exact hstart.trans (by exact_mod_cast hge)
      exact cubic_shellBlocks_card_le N (cubicShellStart N * 2 ^ j) hN1 hXj
    _ = ((Nat.log 2 Y : ℝ) + 1) * (3 * cubicScale N) := by
      simp [Finset.sum_const, Finset.card_range]

/-- Distinct blocks of the family: at most `3 R (log₂ Y + 1)`. -/
theorem cubicDyadicBlocks_card_le (N Y : ℕ) (hN : 2 ^ 36 ≤ N) :
    ((cubicDyadicBlocks N Y).card : ℝ) ≤ ((Nat.log 2 Y : ℝ) + 1) * (3 * cubicScale N) := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  have hsub := cubicDyadicBlocks_subset_cover N Y hN1
  have hc : (cubicDyadicBlocks N Y).card ≤
      (cubicDyadicBlockCover N (cubicShellStart N) Y).card := Finset.card_le_card hsub
  exact (Nat.cast_le.2 hc).trans (cubicDyadicBlockCover_card_le N Y hN)

/-- Block queries across all harmonics: at most `6 N^(3/10) (log₂ Y + 1)`. -/
theorem cubicDyadicBlocks_queryCount_le (N Y : ℕ) (hN : 2 ^ 36 ≤ N) :
    (cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ) ≤
      6 * (N : ℝ) ^ (3 / 10 : ℝ) * ((Nat.log 2 Y : ℝ) + 1) := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  have hNpos : 0 < N := hN1
  have hcard := cubicDyadicBlocks_card_le N Y hN
  have hH := cubicCutoff_le N hNpos
  have hmul := cubicScale_mul_rpow N hN1
  have hH0 : (0 : ℝ) ≤ (cubicCutoff N : ℝ) := Nat.cast_nonneg _
  have hL : (0 : ℝ) ≤ (Nat.log 2 Y : ℝ) + 1 := by positivity
  have hR := cubicScale_pos N hNpos
  calc (cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)
      ≤ (cubicCutoff N : ℝ) * (((Nat.log 2 Y : ℝ) + 1) * (3 * cubicScale N)) :=
        mul_le_mul_of_nonneg_left hcard hH0
    _ = ((Nat.log 2 Y : ℝ) + 1) * (3 * cubicScale N * (cubicCutoff N : ℝ)) := by ring
    _ ≤ ((Nat.log 2 Y : ℝ) + 1) * (3 * cubicScale N * (2 * (N : ℝ) ^ (1 / 15 : ℝ))) := by
        apply mul_le_mul_of_nonneg_left _ hL
        exact mul_le_mul_of_nonneg_left hH (by positivity)
    _ = 6 * (N : ℝ) ^ (3 / 10 : ℝ) * ((Nat.log 2 Y : ℝ) + 1) := by
        rw [← hmul]
        ring

/-- The columns below the first shell: at most `N^(3/10) + 1` of them. -/
theorem cubicShellStart_le_rpow (N : ℕ) (hN : 1 ≤ N) :
    (cubicShellStart N : ℝ) ≤ 2 * (N : ℝ) ^ (3 / 10 : ℝ) := by
  have h1 := cubicShellStart_lt N
  have h2 := one_le_rpow_three_tenths N hN
  linarith

/-- `Y^30 ≤ N^11` gives `Y ≤ N^(11/30)`. -/
theorem cubic_nat_le_rpow_of_pow30 (N Y : ℕ) (hY : Y ^ 30 ≤ N ^ 11) :
    (Y : ℝ) ≤ (N : ℝ) ^ (11 / 30 : ℝ) := by
  have hY' : (Y : ℝ) ^ 30 ≤ (N : ℝ) ^ 11 := by exact_mod_cast hY
  have hpow : ((N : ℝ) ^ (11 / 30 : ℝ)) ^ (30 : ℕ) = (N : ℝ) ^ 11 := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (Nat.cast_nonneg N)]
    norm_num
  rw [← hpow] at hY'
  exact (pow_le_pow_iff_left₀ (Nat.cast_nonneg Y)
    (Real.rpow_nonneg (Nat.cast_nonneg N) _) (by norm_num)).1 hY'

end ThreeTen
end DirichletDivisor
