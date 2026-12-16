module

public import DirichletDivisor.FrequencyLocalized.CubicParameters

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- The cubic coefficient of the block (in the block variable `t = k/K`) is at most `2K` on every
shell `X ≥ N^{3/10}` for harmonics `h ≤ 2N^{1/15}`: `h N K³ / B⁴ ≤ 2 K`.  (The constant `2` is
the zero-slack constant discussed for Hiary's Theorem 2.2; it is removed by sub-blocking, see
`cubic_Q3_subblock_le`.) -/
theorem cubic_Q3_le (N : ℕ) (hN : 0 < N) (h K B X : ℝ) (hh : 0 ≤ h)
    (hhH : h ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ)) (hK0 : 0 ≤ K)
    (hK : K ≤ X / cubicScale N) (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ X) (hXB : X ≤ B) :
    h * (N : ℝ) * K ^ 3 / B ^ 4 ≤ 2 * K := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hRpos : 0 < cubicScale N := cubicScale_pos N hN
  have hXpos : 0 < X := lt_of_lt_of_le (Real.rpow_pos_of_pos hNpos _) hXlow
  have hBpos : 0 < B := lt_of_lt_of_le hXpos hXB
  have hR2 : cubicScale N ^ 2 = (N : ℝ) ^ (7 / 15 : ℝ) := by
    unfold cubicScale
    rw [← Real.rpow_natCast, ← Real.rpow_mul hNpos.le]
    norm_num
  have hR2pos : 0 < cubicScale N ^ 2 := pow_pos hRpos 2
  -- K² ≤ X² / R²
  have hK2 : K ^ 2 ≤ X ^ 2 / cubicScale N ^ 2 := by
    rw [← div_pow]
    exact pow_le_pow_left₀ hK0 hK 2
  have hX2 : (N : ℝ) ^ (3 / 5 : ℝ) ≤ X ^ 2 := by
    have : ((N : ℝ) ^ (3 / 10 : ℝ)) ^ 2 ≤ X ^ 2 := pow_le_pow_left₀
      (Real.rpow_pos_of_pos hNpos _).le hXlow 2
    have e : ((N : ℝ) ^ (3 / 10 : ℝ)) ^ 2 = (N : ℝ) ^ (3 / 5 : ℝ) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hNpos.le]
      norm_num
    rwa [e] at this
  -- hNK³/B⁴ ≤ hNK·K²/X⁴ ≤ hNK/(R² X²)
  have hs1 : h * (N : ℝ) * K ^ 3 / B ^ 4 ≤ h * (N : ℝ) * K * (X ^ 2 / cubicScale N ^ 2) / X ^ 4 := by
    have hnum : h * (N : ℝ) * K ^ 3 ≤ h * (N : ℝ) * K * (X ^ 2 / cubicScale N ^ 2) := by
      have : h * (N : ℝ) * K ^ 3 = h * (N : ℝ) * K * K ^ 2 := by ring
      rw [this]
      exact mul_le_mul_of_nonneg_left hK2 (mul_nonneg (mul_nonneg hh hNpos.le) hK0)
    have hden : X ^ 4 ≤ B ^ 4 := pow_le_pow_left₀ hXpos.le hXB 4
    calc h * (N : ℝ) * K ^ 3 / B ^ 4
        ≤ h * (N : ℝ) * K * (X ^ 2 / cubicScale N ^ 2) / B ^ 4 :=
          div_le_div_of_nonneg_right hnum (by positivity)
      _ ≤ h * (N : ℝ) * K * (X ^ 2 / cubicScale N ^ 2) / X ^ 4 := by
          apply div_le_div_of_nonneg_left _ (by positivity) hden
          have : 0 ≤ h * (N : ℝ) * K := mul_nonneg (mul_nonneg hh hNpos.le) hK0
          positivity
  have hs2 : h * (N : ℝ) * K * (X ^ 2 / cubicScale N ^ 2) / X ^ 4
      = h * (N : ℝ) * K / (cubicScale N ^ 2 * X ^ 2) := by
    field_simp
  have hs3 : h * (N : ℝ) * K / (cubicScale N ^ 2 * X ^ 2)
      ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) * K / (cubicScale N ^ 2 * X ^ 2) := by
    apply div_le_div_of_nonneg_right _ (by positivity)
    have : h * (N : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) :=
      mul_le_mul_of_nonneg_right hhH hNpos.le
    exact mul_le_mul_of_nonneg_right this hK0
  have hs4 : 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) * K / (cubicScale N ^ 2 * X ^ 2)
      ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) * K
        / (cubicScale N ^ 2 * (N : ℝ) ^ (3 / 5 : ℝ)) := by
    apply div_le_div_of_nonneg_left _ (by positivity)
      (mul_le_mul_of_nonneg_left hX2 hR2pos.le)
    have : 0 ≤ K := hK0
    positivity
  have e1 : (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) = (N : ℝ) ^ (16 / 15 : ℝ) := by
    rw [show (16 / 15 : ℝ) = 1 / 15 + 1 by norm_num, Real.rpow_add hNpos, Real.rpow_one]
  have e2 : (N : ℝ) ^ (7 / 15 : ℝ) * (N : ℝ) ^ (3 / 5 : ℝ) = (N : ℝ) ^ (16 / 15 : ℝ) := by
    rw [← Real.rpow_add hNpos]
    norm_num
  have hs5 : 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) * K
        / (cubicScale N ^ 2 * (N : ℝ) ^ (3 / 5 : ℝ)) = 2 * K := by
    rw [hR2, e2]
    have hp : (N : ℝ) ^ (16 / 15 : ℝ) ≠ 0 := (Real.rpow_pos_of_pos hNpos _).ne'
    have : 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) * K
        = 2 * K * ((N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ)) := by ring
    rw [this, e1]
    field_simp
  linarith

/-- **Sub-blocking removes the constant.**  Cutting a block of length `K` into sub-blocks of
length `K' ≤ K/2` makes the cubic coefficient at most the sub-block length:
`h N K'³ / B⁴ ≤ K'`, which is the `μ = 1` hypothesis of Hiary's Theorem 2.2. -/
theorem cubic_Q3_subblock_le (h N K K' B : ℝ) (hh : 0 ≤ h) (hNn : 0 ≤ N) (hK' : 0 < K')
    (hKK : 2 * K' ≤ K) (hB : 0 < B) (hQ : h * N * K ^ 3 / B ^ 4 ≤ 2 * K) :
    h * N * K' ^ 3 / B ^ 4 ≤ K' := by
  have hK : 0 < K := by linarith
  have h1 : h * N * K' ^ 3 / B ^ 4 = (K' / K) ^ 3 * (h * N * K ^ 3 / B ^ 4) := by
    field_simp
  have hr0 : 0 ≤ K' / K := div_nonneg hK'.le hK.le
  have h2 : (K' / K) ^ 3 * (h * N * K ^ 3 / B ^ 4) ≤ (K' / K) ^ 3 * (2 * K) :=
    mul_le_mul_of_nonneg_left hQ (pow_nonneg hr0 3)
  have h3 : (K' / K) ^ 3 * (2 * K) = 2 * K' * (K' / K) ^ 2 := by
    field_simp
  have h4 : (K' / K) ^ 2 ≤ 1 / 4 := by
    have hle : K' / K ≤ 1 / 2 := by
      rw [div_le_iff₀ hK]; linarith
    nlinarith [hr0]
  have h5 : 2 * K' * (K' / K) ^ 2 ≤ 2 * K' * (1 / 4) :=
    mul_le_mul_of_nonneg_left h4 (by linarith)
  rw [h1]
  linarith


/-- The left length in the canonical ceil/floor split of a block. -/
def cubicLeftHalfLength (K : ℕ) : ℕ :=
  (K + 1) / 2

/-- The right length in the canonical ceil/floor split of a block. -/
def cubicRightHalfLength (K : ℕ) : ℕ :=
  K / 2

/-- The two half-block lengths add back to the original block length. -/
theorem cubicHalfLengths_add (K : ℕ) :
    cubicLeftHalfLength K + cubicRightHalfLength K = K := by
  unfold cubicLeftHalfLength cubicRightHalfLength
  omega

/-- Both pieces of the ceil/floor split are nonempty once the original block
has length at least three. -/
theorem cubicHalfLengths_pos (K : ℕ) (hK : 3 ≤ K) :
    0 < cubicLeftHalfLength K ∧ 0 < cubicRightHalfLength K := by
  unfold cubicLeftHalfLength cubicRightHalfLength
  omega

/-- The ceil and floor halves both lie below K / sqrt(2), expressed without
introducing square roots. This is the exact inequality needed for the cubic
coefficient after splitting a block with |q₃| ≤ 2K. -/
theorem cubicHalfLengths_sq_le (K : ℕ) (hK : 3 ≤ K) :
    2 * (cubicLeftHalfLength K : ℝ) ^ 2 ≤ (K : ℝ) ^ 2 ∧
    2 * (cubicRightHalfLength K : ℝ) ^ 2 ≤ (K : ℝ) ^ 2 := by
  have hleftNat :
      2 * ((K + 1) / 2) ≤ K + 1 := by
    omega
  have hrightNat :
      2 * (K / 2) ≤ K := by
    omega
  have hleft :
      2 * (cubicLeftHalfLength K : ℝ) ≤ (K : ℝ) + 1 := by
    exact_mod_cast hleftNat
  have hright :
      2 * (cubicRightHalfLength K : ℝ) ≤ (K : ℝ) := by
    exact_mod_cast hrightNat
  have hKreal : 3 ≤ (K : ℝ) := by
    exact_mod_cast hK
  have hKminus : 0 ≤ (K : ℝ) - 3 := by
    linarith
  have hKprod :
      0 ≤ ((K : ℝ) - 3) * ((K : ℝ) + 1) :=
    mul_nonneg hKminus (by positivity)
  have hKsq : 2 * (K : ℝ) + 1 ≤ (K : ℝ) ^ 2 := by
    nlinarith
  have hleftProd :
      0 ≤
        ((K : ℝ) + 1 - 2 * (cubicLeftHalfLength K : ℝ)) *
          ((K : ℝ) + 1 + 2 * (cubicLeftHalfLength K : ℝ)) :=
    mul_nonneg (by linarith) (by positivity)
  have hleftSq :
      4 * (cubicLeftHalfLength K : ℝ) ^ 2 ≤ ((K : ℝ) + 1) ^ 2 := by
    nlinarith
  have hrightProd :
      0 ≤
        ((K : ℝ) - 2 * (cubicRightHalfLength K : ℝ)) *
          ((K : ℝ) + 2 * (cubicRightHalfLength K : ℝ)) :=
    mul_nonneg (by linarith) (by positivity)
  have hrightSq :
      4 * (cubicRightHalfLength K : ℝ) ^ 2 ≤ (K : ℝ) ^ 2 := by
    nlinarith
  constructor <;> nlinarith

/-- The cubic sub-block estimate only needs the squared ratio bound
2*K'² ≤ K²; the older K' ≤ K/2 hypothesis was stronger than necessary.
This admits the ceil half when K is odd. -/
theorem cubic_Q3_subblock_le_of_sq
    (h N K K' B : ℝ) (hK : 0 < K) (hK' : 0 < K')
    (hKKsq : 2 * K' ^ 2 ≤ K ^ 2) (hB : 0 < B)
    (hQ : h * N * K ^ 3 / B ^ 4 ≤ 2 * K) :
    h * N * K' ^ 3 / B ^ 4 ≤ K' := by
  have h1 :
      h * N * K' ^ 3 / B ^ 4 =
        (K' / K) ^ 3 * (h * N * K ^ 3 / B ^ 4) := by
    field_simp
  have hr0 : 0 ≤ K' / K := div_nonneg hK'.le hK.le
  have h2 :
      (K' / K) ^ 3 * (h * N * K ^ 3 / B ^ 4) ≤
        (K' / K) ^ 3 * (2 * K) :=
    mul_le_mul_of_nonneg_left hQ (pow_nonneg hr0 3)
  have h3 : (K' / K) ^ 3 * (2 * K) = 2 * K' * (K' / K) ^ 2 := by
    field_simp
  have h4 : (K' / K) ^ 2 ≤ 1 / 2 := by
    rw [div_pow]
    apply (div_le_iff₀ (pow_pos hK 2)).2
    nlinarith [hKKsq]
  have h5 :
      2 * K' * (K' / K) ^ 2 ≤ 2 * K' * (1 / 2) :=
    mul_le_mul_of_nonneg_left h4 (by positivity)
  rw [h1]
  calc
    (K' / K) ^ 3 * (h * N * K ^ 3 / B ^ 4)
        ≤ (K' / K) ^ 3 * (2 * K) := h2
    _ = 2 * K' * (K' / K) ^ 2 := h3
    _ ≤ 2 * K' * (1 / 2) := h5
    _ = K' := by ring

/-- Applying the squared-ratio estimate to the ceil/floor split shows that
both sub-blocks meet Hiary's cubic coefficient condition. The exact phase
recentering and weighted-moment recombination are a separate theorem. -/
theorem cubic_Q3_half_subblocks_le
    (h N B : ℝ) (K : ℕ) (hK : 3 ≤ K)
    (hB : 0 < B)
    (hQ : h * N * (K : ℝ) ^ 3 / B ^ 4 ≤ 2 * (K : ℝ)) :
    h * N * (cubicLeftHalfLength K : ℝ) ^ 3 / B ^ 4 ≤
        cubicLeftHalfLength K ∧
      h * N * (cubicRightHalfLength K : ℝ) ^ 3 / B ^ 4 ≤
        cubicRightHalfLength K := by
  have hpos := cubicHalfLengths_pos K hK
  have hsq := cubicHalfLengths_sq_le K hK
  have hKpos : 0 < (K : ℝ) := by
    exact_mod_cast (show 0 < K by omega)
  constructor
  · exact cubic_Q3_subblock_le_of_sq h N (K : ℝ)
      (cubicLeftHalfLength K : ℝ) B hKpos
      (Nat.cast_pos.mpr hpos.1) hsq.1 hB hQ
  · exact cubic_Q3_subblock_le_of_sq h N (K : ℝ)
      (cubicRightHalfLength K : ℝ) B hKpos
      (Nat.cast_pos.mpr hpos.2) hsq.2 hB hQ

end ThreeTen
end DirichletDivisor
