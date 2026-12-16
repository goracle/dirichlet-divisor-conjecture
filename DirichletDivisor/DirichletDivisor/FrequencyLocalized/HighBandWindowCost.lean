module

public import DirichletDivisor.FrequencyLocalized.BandTail
public import DirichletDivisor.FrequencyLocalized.CubicDyadic

@[expose] public section

set_option linter.style.whitespace false

/-!
# High-band interior: once-per-product factorization count

The spatial cutoff is common to all bands: for a column a≤Y and every
T≥H, an interior translate satisfies |N-ab|<YU/H. Thus the factorization
call set is the single window of radius YU/H, not one separate set per band.
With Y≤N^(11/30), H≥N^(1/15), and U=9(log N)^2, its size is bounded by
N^(3/10) times an explicit quadratic logarithmic factor.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The common high-band window radius is at most
9 N^(3/10) (log N)^2 at the balanced column and frequency scales. -/
theorem highBand_common_window_radius_le
    (N Y : ℕ) (H : ℝ)
    (hN : 2 ≤ N) (hY : Y ^ 30 ≤ N ^ 11)
    (hH : (N : ℝ) ^ (1 / 15 : ℝ) ≤ H) :
    (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H ≤
      9 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2 := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
  have hHpos : 0 < H := lt_of_lt_of_le (Real.rpow_pos_of_pos hNpos _) hH
  have hYbound := cubic_nat_le_rpow_of_pow30 N Y hY
  have hlog : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg (by exact_mod_cast hN)
  have hlogsq : 0 ≤ (Real.log (N : ℝ)) ^ 2 := sq_nonneg _
  have hpower :
      (N : ℝ) ^ (3 / 10 : ℝ) * (N : ℝ) ^ (1 / 15 : ℝ) =
        (N : ℝ) ^ (11 / 30 : ℝ) := by
    rw [← Real.rpow_add hNpos]
    congr 1
    norm_num
  apply (div_le_iff₀ hHpos).2
  calc
    (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) ≤
        (N : ℝ) ^ (11 / 30 : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) :=
      mul_le_mul_of_nonneg_right hYbound (by positivity)
    _ = (9 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2) *
        (N : ℝ) ^ (1 / 15 : ℝ) := by rw [← hpower]; ring
    _ ≤ (9 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2) * H :=
      mul_le_mul_of_nonneg_left hH (by positivity)

/-- Explicit factorization-call count at the balanced scales:
the call set is the single common integer window, even when a product is
hit by several divisors and bands. -/
theorem highBand_factorization_calls_le_balanced
    (N Y : ℕ) (H : ℝ)
    (hN : 2 ≤ N) (hY : Y ^ 30 ≤ N ^ 11)
    (hH : (N : ℝ) ^ (1 / 15 : ℝ) ≤ H) :
    ((highBandFactorizationCalls N Y (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) ≤
      (N : ℝ) ^ (3 / 10 : ℝ) *
        (18 * (Real.log (N : ℝ)) ^ 2 + 1) := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
  have hHpos : 0 < H := lt_of_lt_of_le (Real.rpow_pos_of_pos hNpos _) hH
  have hlog : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg (by exact_mod_cast hN)
  have hU : 0 ≤ 9 * (Real.log (N : ℝ)) ^ 2 := by positivity
  have hrad := highBand_common_window_radius_le N Y H hN hY hH
  have hcount := highBandFactorizationCalls_card_le N Y
    (9 * (Real.log (N : ℝ)) ^ 2) H hU hHpos
  have hrough :
      ((highBandFactorizationCalls N Y (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) ≤
        18 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2 + 1 := by
    nlinarith [hcount, hrad]
  have hNpow : 1 ≤ (N : ℝ) ^ (3 / 10 : ℝ) :=
    Real.one_le_rpow (by exact_mod_cast (by omega : 1 ≤ N)) (by norm_num)
  calc
    ((highBandFactorizationCalls N Y (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) ≤
        18 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2 + 1 := hrough
    _ ≤ (N : ℝ) ^ (3 / 10 : ℝ) *
        (18 * (Real.log (N : ℝ)) ^ 2 + 1) := by
      have hfactor : 0 ≤ 18 * (Real.log (N : ℝ)) ^ 2 + 1 := by positivity
      calc
        18 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2 + 1
            ≤ 18 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2 +
                (N : ℝ) ^ (3 / 10 : ℝ) :=
              add_le_add_left hNpow _
        _ = (N : ℝ) ^ (3 / 10 : ℝ) *
              (18 * (Real.log (N : ℝ)) ^ 2 + 1) := by ring


/-- The middle-transition part of the harmonic weight at scale H. -/
noncomputable def highBandMiddleWeight (H t : ℝ) : ℝ :=
  highThetaCut (t / (2 * H)) * t ^ (-2 : ℝ)

/-- Exact weighted partition: the middle-transition weight plus all active
high-band weights equals t⁻². This is the pointwise identity needed before
summing the Poisson formulas band by band. -/
theorem highBand_weight_partition
    (t H : ℝ) (hH : 0 < H) (J : ℕ)
    (hJ : t ≤ H * 2 ^ J) :
    highBandMiddleWeight H t +
      ∑ j ∈ Finset.range J,
        highBandWeight (H * 2 ^ (j + 1)) t = t ^ (-2 : ℝ) := by
  unfold highBandMiddleWeight highBandWeight
  have hpart := highBand_transition_plus_bands_eq_one t H hH J hJ
  calc
    highThetaCut (t / (2 * H)) * t ^ (-2 : ℝ) +
        ∑ j ∈ Finset.range J,
          highThetaBand (t / (H * 2 ^ (j + 1))) * t ^ (-2 : ℝ)
        =
        (highThetaCut (t / (2 * H)) +
          ∑ j ∈ Finset.range J,
            highThetaBand (t / (H * 2 ^ (j + 1)))) * t ^ (-2 : ℝ) := by
          rw [← Finset.sum_mul]
          ring
    _ = t ^ (-2 : ℝ) := by rw [hpart]; ring

/-- For an integer harmonic h, the finite middle/high frequency partition
is exact whenever the last dyadic scale reaches h. -/
theorem highBand_integer_weight_partition
    (h : ℕ) (H : ℝ) (hH : 0 < H) (J : ℕ)
    (hJ : (h : ℝ) ≤ H * 2 ^ J) :
    highBandMiddleWeight H (h : ℝ) +
      ∑ j ∈ Finset.range J,
        highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) =
      (h : ℝ) ^ (-2 : ℝ) :=
  highBand_weight_partition (h : ℝ) H hH J hJ

/-- Above 2H, all of the inverse-square harmonic weight is carried by the
finite active high bands. -/
theorem highBand_integer_weights_eq_inv_sq_of_ge_twoH
    (h : ℕ) (H : ℝ) (hH : 0 < H) (J : ℕ)
    (h2H : 2 * H ≤ (h : ℝ))
    (hJ : (h : ℝ) ≤ H * 2 ^ J) :
    ∑ j ∈ Finset.range J,
      highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) =
      (h : ℝ) ^ (-2 : ℝ) := by
  have hcut : highBandMiddleWeight H (h : ℝ) = 0 := by
    unfold highBandMiddleWeight
    have htheta : highThetaCut ((h : ℝ) / (2 * H)) = 0 := by
      apply highThetaCut_eq_zero
      exact (le_div_iff₀ (by positivity : 0 < 2 * H)).2 h2H
    rw [htheta, zero_mul]
  have hpart := highBand_integer_weight_partition h H hH J hJ
  rw [hcut] at hpart
  simpa using hpart



/-- Finite harmonic form of the exact middle/high partition. This permits
the bandwise Poisson identities to be summed over any finite positive
harmonic interval without a transition gap. -/
theorem highBand_finite_harmonic_weight_partition
    (m M J : ℕ) (H : ℝ) (hH : 0 < H)
    (hM : (M : ℝ) ≤ H * 2 ^ J) :
    (∑ h ∈ Finset.Icc m M, highBandMiddleWeight H (h : ℝ)) +
      ∑ j ∈ Finset.range J,
        ∑ h ∈ Finset.Icc m M,
          highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) =
      ∑ h ∈ Finset.Icc m M, (h : ℝ) ^ (-2 : ℝ) := by
  have hswap :
      (∑ j ∈ Finset.range J,
        ∑ h ∈ Finset.Icc m M,
          highBandWeight (H * 2 ^ (j + 1)) (h : ℝ)) =
      ∑ h ∈ Finset.Icc m M,
        ∑ j ∈ Finset.range J,
          highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) := by
    rw [Finset.sum_comm]
  rw [hswap, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro h hh
  exact highBand_integer_weight_partition h H hH J
    (le_trans (Nat.cast_le.mpr (Finset.mem_Icc.mp hh).2) hM)


end ThreeTen
end DirichletDivisor
