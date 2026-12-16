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

end ThreeTen
end DirichletDivisor
