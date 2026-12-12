module

public import DirichletDivisor.ThreeTen.ReciprocalKeyCount

set_option linter.style.whitespace false

@[expose] public section

/-!
# Floor-defined reciprocal blocks and uniform shell bounds

The natural block scale is R = N^(1/4).  We represent it as
sqrt(sqrt N), so the identities needed for the table estimate are exact
square-root identities rather than opaque real-power rewrites.

For a shell beginning at X, take K = floor(X/R).  This file derives
K ≤ X/R, positivity once X ≥ R, and NK² ≤ X² sqrt N.  It also
instantiates the 3/2 large-range condition uniformly for shells
X ≤ N^(13/36), with H = floor(N^(1/18)) + 1.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The real fourth-root scale N^(1/4), written as two square roots. -/
noncomputable def reciprocalQuarterScale (N : ℕ) : ℝ :=
  Real.sqrt (Real.sqrt (N : ℝ))

/-- Integer block length K = floor(X / N^(1/4)). -/
noncomputable def reciprocalBlockLength (N X : ℕ) : ℕ :=
  Nat.floor ((X : ℝ) / reciprocalQuarterScale N)

/-- Harmonic cutoff floor(N^(1/18)) + 1, so it is at least N^(1/18). -/
noncomputable def reciprocalHarmonicCutoff (N : ℕ) : ℕ :=
  Nat.floor ((N : ℝ) ^ (1 / 18 : ℝ)) + 1

theorem reciprocalQuarterScale_pos (N : ℕ) (hN : 0 < N) :
    0 < reciprocalQuarterScale N := by
  unfold reciprocalQuarterScale
  exact Real.sqrt_pos.2 (Real.sqrt_pos.2 (by exact_mod_cast hN))

theorem reciprocalQuarterScale_sq (N : ℕ) :
    reciprocalQuarterScale N ^ 2 = Real.sqrt (N : ℝ) := by
  unfold reciprocalQuarterScale
  exact Real.sq_sqrt (Real.sqrt_nonneg (N : ℝ))

theorem reciprocalBlockLength_le (N X : ℕ) (hN : 0 < N) :
    (reciprocalBlockLength N X : ℝ) ≤
      (X : ℝ) / reciprocalQuarterScale N := by
  unfold reciprocalBlockLength
  apply Nat.floor_le
  exact div_nonneg (Nat.cast_nonneg X)
    (le_of_lt (reciprocalQuarterScale_pos N hN))

/-- The chosen block contains at least one integer whenever the shell
starts at or above the fourth-root scale. -/
theorem reciprocalBlockLength_pos (N X : ℕ) (hN : 0 < N)
    (hXscale : reciprocalQuarterScale N ≤ (X : ℝ)) :
    0 < reciprocalBlockLength N X := by
  have hroot := reciprocalQuarterScale_pos N hN
  have hXscale' : (1 : ℝ) * reciprocalQuarterScale N ≤ (X : ℝ) := by
    simpa using hXscale
  have hratio : (1 : ℝ) ≤ (X : ℝ) / reciprocalQuarterScale N :=
    (le_div_iff₀ hroot).2 hXscale'
  have hratioNat :
      ((1 : ℕ) : ℝ) ≤ (X : ℝ) / reciprocalQuarterScale N := by
    simpa using hratio
  have hfloor : 1 ≤ reciprocalBlockLength N X := by
    unfold reciprocalBlockLength
    exact Nat.le_floor hratioNat
  omega

/-- The floor block length satisfies the quadratic-coefficient scale
inequality required by the occurring-key count. -/
theorem reciprocalBlockLength_square_bound (N X : ℕ)
    (hN : 0 < N) :
    (N : ℝ) * (reciprocalBlockLength N X : ℝ) ^ 2 ≤
      Real.sqrt (N : ℝ) * (X : ℝ) ^ 2 := by
  have hrootpos := reciprocalQuarterScale_pos N hN
  have hrootSq := reciprocalQuarterScale_sq N
  have hNroot : Real.sqrt (N : ℝ) ^ 2 = (N : ℝ) :=
    Real.sq_sqrt (Nat.cast_nonneg N)
  have hKbound := reciprocalBlockLength_le N X hN
  have hKnonneg : 0 ≤ (reciprocalBlockLength N X : ℝ) := by positivity
  have hratio_nonneg : 0 ≤ (X : ℝ) / reciprocalQuarterScale N := by
    positivity
  have hsq :
      (reciprocalBlockLength N X : ℝ) ^ 2 ≤
        ((X : ℝ) / reciprocalQuarterScale N) ^ 2 := by
    have hprod :
        0 ≤
          ((X : ℝ) / reciprocalQuarterScale N -
            (reciprocalBlockLength N X : ℝ)) *
          ((X : ℝ) / reciprocalQuarterScale N +
            (reciprocalBlockLength N X : ℝ)) :=
      mul_nonneg (sub_nonneg.mpr hKbound)
        (add_nonneg hratio_nonneg hKnonneg)
    nlinarith [hprod]
  calc
    (N : ℝ) * (reciprocalBlockLength N X : ℝ) ^ 2
        ≤ (N : ℝ) * ((X : ℝ) / reciprocalQuarterScale N) ^ 2 :=
      mul_le_mul_of_nonneg_left hsq (by positivity)
    _ = Real.sqrt (N : ℝ) * (X : ℝ) ^ 2 := by
      rw [div_pow, hrootSq]
      have hsqrtpos : 0 < Real.sqrt (N : ℝ) :=
        Real.sqrt_pos.2 (by exact_mod_cast hN)
      have hcancel :
          (N : ℝ) / Real.sqrt (N : ℝ) = Real.sqrt (N : ℝ) := by
        apply (div_eq_iff hsqrtpos.ne').2
        nlinarith [hNroot]
      calc
        (N : ℝ) * ((X : ℝ) ^ 2 / Real.sqrt (N : ℝ)) =
            ((N : ℝ) / Real.sqrt (N : ℝ)) * (X : ℝ) ^ 2 := by ring
        _ = Real.sqrt (N : ℝ) * (X : ℝ) ^ 2 := by rw [hcancel]

/-- Once X is at least twice the fourth-root scale, the floor block
length is at least half the continuous block length.  This is the lower
bound needed to turn X/K block queries into O(N^(1/4)) queries per harmonic. -/
theorem reciprocalBlockLength_ge_half (N X : ℕ) (hN : 0 < N)
    (hXlarge : 2 * reciprocalQuarterScale N ≤ (X : ℝ)) :
    (X : ℝ) / (2 * reciprocalQuarterScale N) ≤
      (reciprocalBlockLength N X : ℝ) := by
  have hrootpos := reciprocalQuarterScale_pos N hN
  have hratio : 2 ≤ (X : ℝ) / reciprocalQuarterScale N :=
    (le_div_iff₀ hrootpos).2 hXlarge
  have hfloor := Nat.lt_floor_add_one
    ((X : ℝ) / reciprocalQuarterScale N)
  have hfloor' :
      (X : ℝ) / reciprocalQuarterScale N <
        (reciprocalBlockLength N X : ℝ) + 1 := by
    simpa [reciprocalBlockLength] using hfloor
  have hhalf :
      (X : ℝ) / (2 * reciprocalQuarterScale N) =
        ((X : ℝ) / reciprocalQuarterScale N) / 2 := by
    field_simp [hrootpos.ne']
    <;> ring
  rw [hhalf]
  linarith

/-- The floor-defined block has both sides of the expected scale once
X ≥ 2 N^(1/4): K is between X/(2N^(1/4)) and X/N^(1/4). -/
theorem reciprocalBlockLength_comparable (N X : ℕ) (hN : 0 < N)
    (hXlarge : 2 * reciprocalQuarterScale N ≤ (X : ℝ)) :
    (X : ℝ) / (2 * reciprocalQuarterScale N) ≤
        (reciprocalBlockLength N X : ℝ) ∧
      (reciprocalBlockLength N X : ℝ) ≤
        (X : ℝ) / reciprocalQuarterScale N :=
  ⟨reciprocalBlockLength_ge_half N X hN hXlarge,
    reciprocalBlockLength_le N X hN⟩

/-- The block-query budget across H harmonics includes one final
partial block: H(X/K + 1) ≤ 3 H N^(1/4). -/
theorem reciprocalBlockQueryCost_le (N X H : ℕ) (hN : 0 < N)
    (hXlarge : 2 * reciprocalQuarterScale N ≤ (X : ℝ)) :
    (H : ℝ) *
        ((X : ℝ) / (reciprocalBlockLength N X : ℝ) + 1) ≤
      3 * ((H : ℝ) * reciprocalQuarterScale N) := by
  have hXscale : reciprocalQuarterScale N ≤ (X : ℝ) := by
    have hroot := reciprocalQuarterScale_pos N hN
    linarith
  have hKpos : 0 < reciprocalBlockLength N X :=
    reciprocalBlockLength_pos N X hN hXscale
  have hrootpos := reciprocalQuarterScale_pos N hN
  have hKlower := reciprocalBlockLength_ge_half N X hN hXlarge
  have hRone : 1 ≤ reciprocalQuarterScale N := by
    have hN1 : 1 ≤ N := by omega
    unfold reciprocalQuarterScale
    apply (Real.one_le_sqrt).2
    exact (Real.one_le_sqrt).2 (by exact_mod_cast hN1)
  have hXle :
      (X : ℝ) ≤ (reciprocalBlockLength N X : ℝ) *
        (2 * reciprocalQuarterScale N) :=
    (div_le_iff₀ (by positivity : (0 : ℝ) < 2 * reciprocalQuarterScale N)).1
      hKlower
  have hratio :
      (X : ℝ) / (reciprocalBlockLength N X : ℝ) ≤
        2 * reciprocalQuarterScale N :=
    (div_le_iff₀ (by exact_mod_cast hKpos)).2 (by
      simpa [mul_comm] using hXle)
  have hratioPlus :
      (X : ℝ) / (reciprocalBlockLength N X : ℝ) + 1 ≤
        3 * reciprocalQuarterScale N := by
    linarith
  calc
    (H : ℝ) *
        ((X : ℝ) / (reciprocalBlockLength N X : ℝ) + 1)
        ≤ (H : ℝ) * (3 * reciprocalQuarterScale N) :=
      mul_le_mul_of_nonneg_left hratioPlus (by positivity)
    _ = 3 * ((H : ℝ) * reciprocalQuarterScale N) := by ring

/-- The chosen integer cutoff is never smaller than N^(1/18). -/
theorem reciprocalHarmonicCutoff_ge (N : ℕ) :
    (N : ℝ) ^ (1 / 18 : ℝ) ≤ reciprocalHarmonicCutoff N := by
  have hfloor := Nat.lt_floor_add_one ((N : ℝ) ^ (1 / 18 : ℝ))
  unfold reciprocalHarmonicCutoff
  push_cast
  linarith

/-- Matching upper estimate for the integer harmonic cutoff. -/
theorem reciprocalHarmonicCutoff_le (N : ℕ) :
    (reciprocalHarmonicCutoff N : ℝ) ≤
      (N : ℝ) ^ (1 / 18 : ℝ) + 1 := by
  have hfloor := Nat.floor_le
    (show 0 ≤ (N : ℝ) ^ (1 / 18 : ℝ) by positivity)
  unfold reciprocalHarmonicCutoff
  push_cast
  linarith

/-- For N ≥ 1, the cutoff is at most twice its target power. -/
theorem reciprocalHarmonicCutoff_le_two (N : ℕ) (hN : 1 ≤ N) :
    (reciprocalHarmonicCutoff N : ℝ) ≤
      2 * (N : ℝ) ^ (1 / 18 : ℝ) := by
  have hN1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hone : (1 : ℝ) ≤ (N : ℝ) ^ (1 / 18 : ℝ) :=
    Real.one_le_rpow hN1 (by norm_num)
  calc
    (reciprocalHarmonicCutoff N : ℝ)
        ≤ (N : ℝ) ^ (1 / 18 : ℝ) + 1 :=
      reciprocalHarmonicCutoff_le N
    _ ≤ 2 * (N : ℝ) ^ (1 / 18 : ℝ) := by linarith

/-- The double-square-root scale is exactly N^(1/4). -/
theorem reciprocalQuarterScale_eq_rpow (N : ℕ) :
    reciprocalQuarterScale N = (N : ℝ) ^ (1 / 4 : ℝ) := by
  unfold reciprocalQuarterScale
  rw [Real.sqrt_eq_rpow, Real.sqrt_eq_rpow]
  rw [← Real.rpow_mul (Nat.cast_nonneg N)]
  norm_num

/-- The target harmonic-cutoff times block-scale budget is O(N^(11/36)). -/
theorem reciprocalCutoffScaleBudget_le (N : ℕ) (hN : 1 ≤ N) :
    2 * ((reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N) ≤
      4 * (N : ℝ) ^ (11 / 36 : ℝ) := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
  have hH := reciprocalHarmonicCutoff_le_two N hN
  have hscale := reciprocalQuarterScale_eq_rpow N
  have hRnonneg : 0 ≤ reciprocalQuarterScale N :=
    (reciprocalQuarterScale_pos N (by omega)).le
  calc
    2 * ((reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N)
        ≤ 2 * (2 * ((N : ℝ) ^ (1 / 18 : ℝ)) *
          reciprocalQuarterScale N) :=
      mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_right hH hRnonneg)
        (by norm_num)
    _ = 4 * ((N : ℝ) ^ (1 / 18 : ℝ) *
          (N : ℝ) ^ (1 / 4 : ℝ)) := by
      rw [hscale]
      ring
    _ = 4 * (N : ℝ) ^ (11 / 36 : ℝ) := by
      rw [← Real.rpow_add hNpos]
      congr 1
      <;> norm_num

/-- The cutoff includes at least two harmonics for N ≥ 1. -/
theorem reciprocalHarmonicCutoff_ge_two (N : ℕ) (hN : 1 ≤ N) :
    2 ≤ reciprocalHarmonicCutoff N := by
  have hN1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hpow : (1 : ℝ) ≤ (N : ℝ) ^ (1 / 18 : ℝ) :=
    Real.one_le_rpow hN1 (by norm_num)
  have hpowNat :
      ((1 : ℕ) : ℝ) ≤ (N : ℝ) ^ (1 / 18 : ℝ) := by
    simpa using hpow
  have hfloor :
      1 ≤ Nat.floor ((N : ℝ) ^ (1 / 18 : ℝ)) :=
    Nat.le_floor hpowNat
  unfold reciprocalHarmonicCutoff
  omega

/-- A concrete asymptotic threshold for the endpoint absorption:
N ≥ 2^36 implies N^(7/36) ≥ 3/2. -/
theorem reciprocalLargeThreshold_of_two_pow36 (N : ℕ)
    (hN : 2 ^ 36 ≤ N) :
    3 / 2 ≤ (N : ℝ) ^ (7 / 36 : ℝ) := by
  have hbase : (2 : ℝ) ^ 36 ≤ (N : ℝ) := by exact_mod_cast hN
  have hpow :
      ((2 : ℝ) ^ 36) ^ (7 / 36 : ℝ) ≤
        (N : ℝ) ^ (7 / 36 : ℝ) :=
    Real.rpow_le_rpow (by positivity) hbase (by norm_num)
  have hpowEq :
      ((2 : ℝ) ^ 36) ^ (7 / 36 : ℝ) = (2 : ℝ) ^ 7 := by
    rw [← Real.rpow_natCast]
    rw [← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
    norm_num
  calc
    3 / 2 ≤ (2 : ℝ) ^ 7 := by norm_num
    _ = ((2 : ℝ) ^ 36) ^ (7 / 36 : ℝ) := hpowEq.symm
    _ ≤ (N : ℝ) ^ (7 / 36 : ℝ) := hpow

/-- Uniform large-range condition for every selected shell
X ≤ N^(13/36).  The only size threshold left explicit is
N^(7/36) ≥ 3/2; the exponent arithmetic is exact. -/
theorem reciprocalLargeRange_of_shell_upper (N X : ℕ)
    (hN : 0 < N) (hX : 0 < X)
    (hXupper : (X : ℝ) ≤ (N : ℝ) ^ (13 / 36 : ℝ))
    (hthreshold : 3 / 2 ≤ (N : ℝ) ^ (7 / 36 : ℝ)) :
    3 / 2 ≤
      (reciprocalHarmonicCutoff N : ℝ) *
        Real.sqrt (N : ℝ) / (X : ℝ) := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hXpos : (0 : ℝ) < X := by exact_mod_cast hX
  have hH := reciprocalHarmonicCutoff_ge N
  have hexp :
      (N : ℝ) ^ (7 / 36 : ℝ) * (N : ℝ) ^ (13 / 36 : ℝ) =
        (N : ℝ) ^ (1 / 18 : ℝ) * Real.sqrt (N : ℝ) := by
    calc
      (N : ℝ) ^ (7 / 36 : ℝ) * (N : ℝ) ^ (13 / 36 : ℝ)
          = (N : ℝ) ^ ((7 / 36 : ℝ) + (13 / 36 : ℝ)) := by
            rw [← Real.rpow_add hNpos]
      _ = (N : ℝ) ^ ((1 / 18 : ℝ) + (1 / 2 : ℝ)) := by
            congr 1 <;> norm_num
      _ = (N : ℝ) ^ (1 / 18 : ℝ) * (N : ℝ) ^ (1 / 2 : ℝ) := by
            rw [Real.rpow_add hNpos]
      _ = (N : ℝ) ^ (1 / 18 : ℝ) * Real.sqrt (N : ℝ) := by
            rw [Real.sqrt_eq_rpow]
  have hscale :
      (N : ℝ) ^ (7 / 36 : ℝ) * (X : ℝ) ≤
        (reciprocalHarmonicCutoff N : ℝ) * Real.sqrt (N : ℝ) := by
    calc
      (N : ℝ) ^ (7 / 36 : ℝ) * (X : ℝ)
          ≤ (N : ℝ) ^ (7 / 36 : ℝ) * (N : ℝ) ^ (13 / 36 : ℝ) :=
            mul_le_mul_of_nonneg_left hXupper (by positivity)
      _ = (N : ℝ) ^ (1 / 18 : ℝ) * Real.sqrt (N : ℝ) := hexp
      _ ≤ (reciprocalHarmonicCutoff N : ℝ) * Real.sqrt (N : ℝ) :=
            mul_le_mul_of_nonneg_right hH (by positivity)
  have hratio :
      (N : ℝ) ^ (7 / 36 : ℝ) ≤
        (reciprocalHarmonicCutoff N : ℝ) *
          Real.sqrt (N : ℝ) / (X : ℝ) :=
    (le_div_iff₀ hXpos).2 hscale
  exact hthreshold.trans hratio

/-- Combining the floor block length with the occurring-key theorem gives
the advertised O(H N^(1/4)) table size, with the endpoint constant explicit. -/
theorem reciprocalBlockTableCellCount_le (pairs : Finset (ℕ × ℕ))
    (N X : ℕ) (hN : 0 < N) (hX : 0 < X)
    (hXscale : reciprocalQuarterScale N ≤ (X : ℝ))
    (H : ℕ)
    (hRange : ∀ p ∈ pairs, p.1 ≤ H ∧ X ≤ p.2)
    (hLarge :
      3 / 2 ≤ (H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ)) :
    (reciprocalBlockLength N X : ℝ) *
        (reciprocalQuadraticResidueSet pairs N
          (reciprocalBlockLength N X)).card ≤
      2 * ((H : ℝ) * reciprocalQuarterScale N) := by
  let K := reciprocalBlockLength N X
  have hK : 0 < K := by
    dsimp [K]
    exact reciprocalBlockLength_pos N X hN hXscale
  have hKbound :
      (K : ℝ) ≤ (X : ℝ) / reciprocalQuarterScale N := by
    dsimp [K]
    exact reciprocalBlockLength_le N X hN
  have hKsq :
      (N : ℝ) * (K : ℝ) ^ 2 ≤
        Real.sqrt (N : ℝ) * (X : ℝ) ^ 2 := by
    dsimp [K]
    exact reciprocalBlockLength_square_bound N X hN
  have hcount := reciprocalQuadraticResidueSet_card_le_two_sqrt_range
    pairs H N K X hK hX hKsq hRange hLarge
  have hXpos : (0 : ℝ) < X := by exact_mod_cast hX
  have hrootpos := reciprocalQuarterScale_pos N hN
  have hrootSq := reciprocalQuarterScale_sq N
  have hfactor :
      0 ≤ 2 * ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ)) := by
    positivity
  calc
    (K : ℝ) * (reciprocalQuadraticResidueSet pairs N K).card
        ≤ (K : ℝ) *
            (2 * ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ))) :=
      mul_le_mul_of_nonneg_left hcount (by positivity)
    _ ≤ ((X : ℝ) / reciprocalQuarterScale N) *
          (2 * ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ))) :=
      mul_le_mul_of_nonneg_right hKbound hfactor
    _ = 2 * ((H : ℝ) * reciprocalQuarterScale N) := by
      field_simp [hXpos.ne', hrootpos.ne']
      rw [hrootSq]
      ring

/-- Fully instantiated table-cell bound on a selected balanced shell:
the floor-defined K and H give O(N^(11/36)) cells, with only the explicit
large-N threshold and shell endpoints in the hypotheses. -/
theorem reciprocalBlockTableCellCount_le_elevenThirtySix
    (pairs : Finset (ℕ × ℕ)) (N X : ℕ)
    (hN : 2 ^ 36 ≤ N) (hX : 0 < X)
    (hXscale : reciprocalQuarterScale N ≤ (X : ℝ))
    (hXupper : (X : ℝ) ≤ (N : ℝ) ^ (13 / 36 : ℝ))
    (hRange : ∀ p ∈ pairs,
      p.1 ≤ reciprocalHarmonicCutoff N ∧ X ≤ p.2) :
    (reciprocalBlockLength N X : ℝ) *
        (reciprocalQuadraticResidueSet pairs N
          (reciprocalBlockLength N X)).card ≤
      4 * (N : ℝ) ^ (11 / 36 : ℝ) := by
  have hNpos : 0 < N := by omega
  have hN1 : 1 ≤ N := by omega
  have hthreshold := reciprocalLargeThreshold_of_two_pow36 N hN
  have hLarge := reciprocalLargeRange_of_shell_upper
    N X hNpos hX hXupper hthreshold
  have hcount := reciprocalBlockTableCellCount_le
    pairs N X hNpos hX hXscale
    (reciprocalHarmonicCutoff N) hRange hLarge
  calc
    (reciprocalBlockLength N X : ℝ) *
        (reciprocalQuadraticResidueSet pairs N
          (reciprocalBlockLength N X)).card
        ≤ 2 * ((reciprocalHarmonicCutoff N : ℝ) *
          reciprocalQuarterScale N) := hcount
    _ ≤ 4 * (N : ℝ) ^ (11 / 36 : ℝ) :=
      reciprocalCutoffScaleBudget_le N hN1

/-- Matching O(N^(11/36)) block-query count on a shell whose lower
endpoint is at least twice the fourth-root scale. -/
theorem reciprocalBlockQueryCost_le_elevenThirtySix
    (N X : ℕ) (hN : 2 ^ 36 ≤ N)
    (hXlarge : 2 * reciprocalQuarterScale N ≤ (X : ℝ)) :
    (reciprocalHarmonicCutoff N : ℝ) *
        ((X : ℝ) / (reciprocalBlockLength N X : ℝ) + 1) ≤
      6 * (N : ℝ) ^ (11 / 36 : ℝ) := by
  have hN1 : 1 ≤ N := by omega
  have hcost := reciprocalBlockQueryCost_le
    N X (reciprocalHarmonicCutoff N) (by omega) hXlarge
  calc
    (reciprocalHarmonicCutoff N : ℝ) *
        ((X : ℝ) / (reciprocalBlockLength N X : ℝ) + 1)
        ≤ 3 * ((reciprocalHarmonicCutoff N : ℝ) *
          reciprocalQuarterScale N) := hcost
    _ = (3 / 2 : ℝ) *
          (2 * ((reciprocalHarmonicCutoff N : ℝ) *
            reciprocalQuarterScale N)) := by ring
    _ ≤ (3 / 2 : ℝ) *
          (4 * (N : ℝ) ^ (11 / 36 : ℝ)) :=
      mul_le_mul_of_nonneg_left
        (reciprocalCutoffScaleBudget_le N hN1) (by norm_num)
    _ = 6 * (N : ℝ) ^ (11 / 36 : ℝ) := by ring

/-- At the actual lower endpoint X ≥ H_N N^(1/4), the
query-side shell hypothesis X ≥ 2N^(1/4) follows automatically. -/
theorem reciprocalBlockQueryCost_le_elevenThirtySix_of_balanced_shell
    (N X : ℕ) (hN : 2 ^ 36 ≤ N)
    (hXlower :
      (reciprocalHarmonicCutoff N : ℝ) * reciprocalQuarterScale N ≤
        (X : ℝ)) :
    (reciprocalHarmonicCutoff N : ℝ) *
        ((X : ℝ) / (reciprocalBlockLength N X : ℝ) + 1) ≤
      6 * (N : ℝ) ^ (11 / 36 : ℝ) := by
  have hN1 : 1 ≤ N := by omega
  have hHtwo := reciprocalHarmonicCutoff_ge_two N hN1
  have hHtwoR : (2 : ℝ) ≤ (reciprocalHarmonicCutoff N : ℝ) :=
    by exact_mod_cast hHtwo
  have hXlarge :
      2 * reciprocalQuarterScale N ≤ (X : ℝ) := by
    calc
      2 * reciprocalQuarterScale N
          ≤ (reciprocalHarmonicCutoff N : ℝ) *
            reciprocalQuarterScale N :=
        mul_le_mul_of_nonneg_right hHtwoR
          (le_of_lt (reciprocalQuarterScale_pos N (by omega)))
      _ ≤ (X : ℝ) := hXlower
  exact reciprocalBlockQueryCost_le_elevenThirtySix N X hN hXlarge

/-- A single balanced-shell package: starting at H_N N^(1/4) and
ending by N^(13/36), both the key-table size and the complete block-query
count are O(N^(11/36)). The only asymptotic threshold is N ≥ 2^36. -/
theorem reciprocalBalancedShell_bounds
    (pairs : Finset (ℕ × ℕ)) (N X : ℕ)
    (hN : 2 ^ 36 ≤ N)
    (hXlower :
      (reciprocalHarmonicCutoff N : ℝ) * reciprocalQuarterScale N ≤
        (X : ℝ))
    (hXupper : (X : ℝ) ≤ (N : ℝ) ^ (13 / 36 : ℝ))
    (hRange : ∀ p ∈ pairs,
      p.1 ≤ reciprocalHarmonicCutoff N ∧ X ≤ p.2) :
    ((reciprocalBlockLength N X : ℝ) *
        (reciprocalQuadraticResidueSet pairs N
          (reciprocalBlockLength N X)).card ≤
        4 * (N : ℝ) ^ (11 / 36 : ℝ)) ∧
      ((reciprocalHarmonicCutoff N : ℝ) *
        ((X : ℝ) / (reciprocalBlockLength N X : ℝ) + 1) ≤
        6 * (N : ℝ) ^ (11 / 36 : ℝ)) := by
  have hNpos : 0 < N := by omega
  have hN1 : 1 ≤ N := by omega
  have hHpos : 0 < reciprocalHarmonicCutoff N :=
    Nat.lt_of_lt_of_le (by norm_num) (reciprocalHarmonicCutoff_ge_two N hN1)
  have hHRpos :
      0 < (reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N :=
    mul_pos (by exact_mod_cast hHpos)
      (reciprocalQuarterScale_pos N hNpos)
  have hXposR : (0 : ℝ) < X := lt_of_lt_of_le hHRpos hXlower
  have hX : 0 < X := by exact_mod_cast hXposR
  have hHge1 : (1 : ℝ) ≤ reciprocalHarmonicCutoff N := by
    exact_mod_cast (show 1 ≤ reciprocalHarmonicCutoff N by omega)
  have hXscale :
      reciprocalQuarterScale N ≤ (X : ℝ) := by
    calc
      reciprocalQuarterScale N =
          1 * reciprocalQuarterScale N := by ring
      _ ≤ (reciprocalHarmonicCutoff N : ℝ) *
            reciprocalQuarterScale N :=
          mul_le_mul_of_nonneg_right hHge1
            (le_of_lt (reciprocalQuarterScale_pos N hNpos))
      _ ≤ (X : ℝ) := hXlower
  have htable := reciprocalBlockTableCellCount_le_elevenThirtySix
    pairs N X hN hX hXscale hXupper hRange
  have hquery :=
    reciprocalBlockQueryCost_le_elevenThirtySix_of_balanced_shell
      N X hN hXlower
  exact ⟨htable, hquery⟩

end ThreeTen
end DirichletDivisor
