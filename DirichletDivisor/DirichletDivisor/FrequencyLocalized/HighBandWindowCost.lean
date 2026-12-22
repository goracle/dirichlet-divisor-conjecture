module

public import DirichletDivisor.FrequencyLocalized.BandTail
public import DirichletDivisor.FrequencyLocalized.HighBandTailRate
public import DirichletDivisor.FrequencyLocalized.CubicDyadic
public import Mathlib.Data.Nat.Log
public import Mathlib.Data.Nat.Cast.Order.Field
public import Mathlib.Data.Nat.Size
public import Mathlib.Computability.Encoding
public import Mathlib.Analysis.SpecialFunctions.Log.Base
public import Mathlib.NumberTheory.ArithmeticFunction.Misc
public import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
public import Mathlib.Algebra.Field.GeomSum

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
  have hNge1 : (1 : ℝ) ≤ (N : ℝ) := by
    exact_mod_cast (show 1 ≤ N by omega)
  have hNpos : (0 : ℝ) < (N : ℝ) := lt_of_lt_of_le zero_lt_one hNge1
  have hHpos : 0 < H := lt_of_lt_of_le (Real.rpow_pos_of_pos hNpos _) hH
  have hYbound := cubic_nat_le_rpow_of_pow30 N Y hY
  have hlog : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg hNge1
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

/-- The logarithm squared is eventually smaller than N^(1/2).
This is a direct consequence of log x = o(x^(1/4)). -/
theorem highBand_log_sq_lt_rpow_half_eventually :
    ∀ᶠ x : ℝ in Filter.atTop, (Real.log x) ^ 2 < x ^ (1 / 2 : ℝ) := by
  have hlog :=
    isLittleO_log_rpow_atTop (by norm_num : 0 < (1 / 4 : ℝ))
  have htarget : ∀ᶠ x : ℝ in Filter.atTop, 0 < ‖x ^ (1 / 4 : ℝ)‖ := by
    filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with x hx
    exact norm_pos_iff.mpr
      (ne_of_gt (Real.rpow_pos_of_pos hx (1 / 4 : ℝ)))
  have hlt := hlog.eventuallyLT_norm_of_eventually_pos htarget
  filter_upwards [hlt, Filter.eventually_gt_atTop (1 : ℝ)] with x hx hx1
  have hlogpos : 0 < Real.log x := Real.log_pos hx1
  have hpowpos : 0 < x ^ (1 / 4 : ℝ) :=
    Real.rpow_pos_of_pos (by linarith) _
  have hlinear : Real.log x < x ^ (1 / 4 : ℝ) := by
    have hnorm := hx
    rw [Real.norm_of_nonneg (le_of_lt hlogpos),
      Real.norm_of_nonneg (le_of_lt hpowpos)] at hnorm
    exact hnorm
  have hsquare :
      (Real.log x) ^ 2 < (x ^ (1 / 4 : ℝ)) ^ 2 := by
    nlinarith
  have hpow :
      (x ^ (1 / 4 : ℝ)) ^ 2 = x ^ (1 / 2 : ℝ) := by
    rw [← Real.rpow_mul_natCast (le_of_lt (by linarith : 0 < x))
      (1 / 4 : ℝ) 2]
    norm_num
  exact lt_of_lt_of_eq hsquare hpow

/-- Under the balanced column and harmonic exponents, the common high-band
product window has radius strictly smaller than N for all sufficiently
large N. This discharges the radius hypothesis used to place every
factorization input in (0,2N). -/
theorem highBand_common_window_radius_lt_self :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N Y : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H < (N : ℝ) := by
  obtain ⟨B, hB⟩ :=
    Filter.eventually_atTop.1 highBand_log_sq_lt_rpow_half_eventually
  let N₀ : ℝ := max B ((9 : ℝ) ^ 5)
  refine ⟨N₀, ?_, ?_⟩
  · dsimp [N₀]
    exact le_trans (by norm_num : (2 : ℝ) ≤ (9 : ℝ) ^ 5)
      (le_max_right B ((9 : ℝ) ^ 5))
  · intro N Y H hN₀ hY hH
    have hlarge : B ≤ (N : ℝ) :=
      le_trans (le_max_left B ((9 : ℝ) ^ 5)) hN₀
    have hlogSq := hB (N : ℝ) hlarge
    have hNlower : (9 : ℝ) ^ 5 ≤ (N : ℝ) :=
      le_trans (le_max_right B ((9 : ℝ) ^ 5)) hN₀
    have hNpos : 0 < (N : ℝ) :=
      lt_of_lt_of_le (by norm_num) hNlower
    have hNge2 : 2 ≤ N := by
      exact_mod_cast (show (2 : ℝ) ≤ (N : ℝ) by linarith)
    have hroot0 :
        ((9 : ℝ) ^ 5) ^ (1 / 5 : ℝ) ≤ (N : ℝ) ^ (1 / 5 : ℝ) :=
      Real.rpow_le_rpow (by positivity) hNlower (by norm_num)
    have hrootEq : ((9 : ℝ) ^ 5) ^ (1 / 5 : ℝ) = 9 := by
      rw [← Real.rpow_natCast (9 : ℝ) 5,
        ← Real.rpow_mul (by norm_num : 0 ≤ (9 : ℝ))]
      norm_num
    have hroot : 9 ≤ (N : ℝ) ^ (1 / 5 : ℝ) := by
      rw [← hrootEq]
      exact hroot0
    have hpower :
        (N : ℝ) ^ (4 / 5 : ℝ) * (N : ℝ) ^ (1 / 5 : ℝ) =
          (N : ℝ) := by
      rw [← Real.rpow_add hNpos]
      congr 1
      norm_num
    have hNbound :
        9 * (N : ℝ) ^ (4 / 5 : ℝ) ≤ (N : ℝ) := by
      have hmult :=
        mul_le_mul_of_nonneg_left hroot
          (Real.rpow_nonneg (le_of_lt hNpos) (4 / 5 : ℝ))
      calc
        9 * (N : ℝ) ^ (4 / 5 : ℝ)
            = (N : ℝ) ^ (4 / 5 : ℝ) * 9 := by ring
        _ ≤ (N : ℝ) ^ (4 / 5 : ℝ) *
              (N : ℝ) ^ (1 / 5 : ℝ) := hmult
        _ = (N : ℝ) := hpower
    have hrad :=
      highBand_common_window_radius_le N Y H hNge2 hY hH
    have hpowAdd :
        (N : ℝ) ^ (3 / 10 : ℝ) * (N : ℝ) ^ (1 / 2 : ℝ) =
          (N : ℝ) ^ (4 / 5 : ℝ) := by
      rw [← Real.rpow_add hNpos]
      congr 1
      norm_num
    have hsmall :
        9 * (N : ℝ) ^ (3 / 10 : ℝ) *
            (Real.log (N : ℝ)) ^ 2 <
          9 * (N : ℝ) ^ (4 / 5 : ℝ) := by
      calc
        9 * (N : ℝ) ^ (3 / 10 : ℝ) *
            (Real.log (N : ℝ)) ^ 2
            < 9 * (N : ℝ) ^ (3 / 10 : ℝ) *
                (N : ℝ) ^ (1 / 2 : ℝ) :=
              mul_lt_mul_of_pos_left hlogSq (by positivity)
        _ = 9 * ((N : ℝ) ^ (3 / 10 : ℝ) *
              (N : ℝ) ^ (1 / 2 : ℝ)) := by ring
        _ = 9 * (N : ℝ) ^ (4 / 5 : ℝ) := by rw [hpowAdd]
    exact lt_of_le_of_lt hrad (lt_of_lt_of_le hsmall hNbound)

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
  have hNge1 : (1 : ℝ) ≤ (N : ℝ) := by
    exact_mod_cast (show 1 ≤ N by omega)
  have hNpos : (0 : ℝ) < (N : ℝ) := lt_of_lt_of_le zero_lt_one hNge1
  have hHpos : 0 < H := lt_of_lt_of_le (Real.rpow_pos_of_pos hNpos _) hH
  have hlog : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg hNge1
  have hU : 0 ≤ 9 * (Real.log (N : ℝ)) ^ 2 := by positivity
  have hrad := highBand_common_window_radius_le N Y H hN hY hH
  have hcount := highBandFactorizationCalls_card_le N Y
    (9 * (Real.log (N : ℝ)) ^ 2) H hU hHpos
  have hrough :
      ((highBandFactorizationCalls N Y (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) ≤
        18 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2 + 1 := by
    nlinarith [hcount, hrad]
  have hNpow : 1 ≤ (N : ℝ) ^ (3 / 10 : ℝ) :=
    Real.one_le_rpow hNge1 (by norm_num)
  calc
    ((highBandFactorizationCalls N Y (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) ≤
        18 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2 + 1 := hrough
    _ ≤ (N : ℝ) ^ (3 / 10 : ℝ) *
        (18 * (Real.log (N : ℝ)) ^ 2 + 1) := by
      have hfactor : 0 ≤ 18 * (Real.log (N : ℝ)) ^ 2 + 1 := by positivity
      calc
        18 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2 + 1
            ≤ 18 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2 +
                (N : ℝ) ^ (3 / 10 : ℝ) := by
              calc
                _ = 1 +
                    18 * (N : ℝ) ^ (3 / 10 : ℝ) *
                      (Real.log (N : ℝ)) ^ 2 := by ring
                _ ≤ (N : ℝ) ^ (3 / 10 : ℝ) +
                    18 * (N : ℝ) ^ (3 / 10 : ℝ) *
                      (Real.log (N : ℝ)) ^ 2 :=
                  add_le_add_left hNpow _
                _ = _ := by ring
        _ = (N : ℝ) ^ (3 / 10 : ℝ) *
              (18 * (Real.log (N : ℝ)) ^ 2 + 1) := by ring


/-- Every finite-prefix translate from every active band and every
column a≤Y belongs to the same common factorization pair set. The cutoff
depends on the band, but the product window does not. -/
theorem highBand_all_column_band_prefix_pairs_mem_common_set
    (N Y J : ℕ) (U H : ℝ)
    (hU : 0 ≤ U) (hH : 0 < H)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ)) :
    ∀ j ∈ Finset.range J, ∀ a ∈ Finset.Icc 1 Y,
      (∀ n ∈ Finset.range
          ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
            highBandColumnFraction N a⌉₊,
        (a, (highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n)).toNat) ∈
          highBandFactorizationPairSet N Y U H) ∧
      (∀ n ∈ Finset.range
          ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
            (1 - highBandColumnFraction N a)⌉₊,
        (a, (highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n)).toNat) ∈
          highBandFactorizationPairSet N Y U H) := by
  intro j hj a ha
  have ha' := Finset.mem_Icc.mp ha
  have hpow : (1 : ℝ) ≤ (2 : ℝ) ^ (j + 1) :=
    one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
  have hHT : H ≤ H * (2 : ℝ) ^ (j + 1) := by
    calc
      H = H * 1 := by ring
      _ ≤ H * (2 : ℝ) ^ (j + 1) :=
        mul_le_mul_of_nonneg_left hpow hH.le
  constructor
  · intro n hn
    exact highBand_column_floor_left_prefix_mem_factorizationPairSet
      N a Y n U H (H * (2 : ℝ) ^ (j + 1))
      ha'.1 ha'.2 hU hH hHT hwindow (Finset.mem_range.mp hn)
  · intro n hn
    exact highBand_column_floor_right_prefix_mem_factorizationPairSet
      N a Y n U H (H * (2 : ℝ) ^ (j + 1))
      ha'.1 ha'.2 hU hH hHT hwindow (Finset.mem_range.mp hn)


/-- The actual Poisson contribution attached to a positive divisor pair
(a,b) in one band of scale T. -/
noncomputable def highBandPairKernelContribution
    (N : ℝ) (T : ℝ) (p : ℕ × ℕ) : ℝ :=
  ((p.1 : ℝ) / T) *
    highBandKernel
      ((T / (p.1 : ℝ)) *
        (N - (p.1 : ℝ) * (p.2 : ℝ)))

/-- The finite band-specific interior is a filter of the common once-per-
product factorization pair set. Its outer product window is independent of T;
only the local spatial cutoff changes from band to band. -/
noncomputable def highBandBandInteriorPairSet
    (N Y : ℕ) (U H T : ℝ) : Finset (ℕ × ℕ) :=
  (highBandFactorizationPairSet N Y U H).filter
    (fun p : ℕ × ℕ =>
      |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
        (p.1 : ℝ) * U / T)

/-- Weighted product-fiber decomposition for one high band. The weight
contains both the Poisson prefactor a/T and the arithmetic kernel value;
the band cutoff is retained inside each divisor fiber. -/
theorem highBand_band_interior_weighted_sum_eq_product_fibers
    (N Y : ℕ) (U H T : ℝ) :
    (∑ p ∈ highBandFactorizationPairSet N Y U H,
      if |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
          (p.1 : ℝ) * U / T then
        highBandPairKernelContribution (N : ℝ) T p else 0) =
      (∑ m ∈ highBandFactorizationCalls N Y U H,
        ∑ p ∈ (Finset.Icc 1 Y ×ˢ
            Finset.Icc 1 (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1)).filter
              (fun p : ℕ × ℕ => p.1 * p.2 = m),
          (if |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
              (p.1 : ℝ) * U / T then
            highBandPairKernelContribution (N : ℝ) T p else 0)) := by
  unfold highBandFactorizationPairSet highBandFactorizationCalls
  exact windowPairSet_sum_eq_sum_product_fibers
    (N : ℝ) ((Y : ℝ) * U / H) Y
    (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1)
    (fun p : ℕ × ℕ =>
      if |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
          (p.1 : ℝ) * U / T then
        highBandPairKernelContribution (N : ℝ) T p else 0)

/-- Every positive central divisor pair lies in every positive-width high
band interior. Thus the central product N remains in its ordinary product
fiber; it is not a separate factorization input. -/
theorem highBand_central_divisor_pair_mem_band_interior
    (N Y a b : ℕ) (U H T : ℝ)
    (ha : 1 ≤ a) (haY : a ≤ Y) (hb : 1 ≤ b)
    (hab : a * b = N)
    (hU : 0 < U) (hH : 0 < H) (hT : 0 < T) :
    (a, b) ∈ highBandBandInteriorPairSet N Y U H T := by
  have hL : 0 < (Y : ℝ) * U / H := by
    have hYpos : (0 : ℝ) < (Y : ℝ) := by exact_mod_cast (show 0 < Y by omega)
    exact div_pos (mul_pos hYpos hU) hH
  have hcommon :=
    highBand_central_divisor_pair_mem_factorizationPairSet
      N Y a b U H ha haY hb hab hL
  have hprod : (N : ℝ) = (a : ℝ) * (b : ℝ) := by
    exact_mod_cast hab.symm
  have ha0 : 0 < (a : ℝ) := by
    exact_mod_cast (show 0 < a by omega)
  have hrad : 0 < (a : ℝ) * U / T :=
    div_pos (mul_pos ha0 hU) hT
  unfold highBandBandInteriorPairSet
  rw [Finset.mem_filter]
  exact ⟨hcommon, by rw [hprod]; simpa using hrad⟩

/-- On the central fiber ab=N, the high-band contribution is exactly
(a/T)κ(0), with no extra primal diagonal term. -/
theorem highBand_central_pair_kernel_contribution
    (N a b : ℕ) (T : ℝ) (hab : a * b = N) :
    highBandPairKernelContribution (N : ℝ) T (a, b) =
      ((a : ℝ) / T) * highBandKernel 0 := by
  have hprod : (N : ℝ) = (a : ℝ) * (b : ℝ) := by
    exact_mod_cast hab.symm
  simp [highBandPairKernelContribution, hprod]

/-- A retained left-ray prefix point is in the band-specific
arithmetic interior, not merely in the larger common factorization window. -/
theorem highBand_column_floor_left_prefix_mem_band_interior
    (N a Y n : ℕ) (U H T : ℝ)
    (ha : 1 ≤ a) (haY : a ≤ Y)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ))
    (hn : n < ⌈U / T - highBandColumnFraction N a⌉₊) :
    (a, (highBandCenteredIntEquiv
      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n)).toNat) ∈
        highBandBandInteriorPairSet N Y U H T := by
  let z : ℤ := highBandCenteredIntEquiv
    (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n)
  have hTpos : 0 < T := lt_of_lt_of_le hH hHT
  have hnotcut : ¬ U ≤ T * (highBandColumnFraction N a + (n : ℝ)) := by
    intro hc
    have hn₀ := (highBand_lattice_ray_cutoff_iff U T
      (highBandColumnFraction N a) hTpos n).mp hc
    omega
  have hlocalZ :
      |(N : ℝ) - (a : ℝ) * (z : ℝ)| < (a : ℝ) * U / T := by
    have hnot :
        ¬ (a : ℝ) * U / T ≤ |(N : ℝ) - (a : ℝ) * (z : ℝ)| := by
      intro hle
      exact hnotcut
        ((highBand_column_floor_left_cutoff_iff
          N a n U T ha hTpos).2 hle)
    exact lt_of_not_ge hnot
  have hzpos := highBand_column_interior_translate_pos
    N a Y z U H T haY hU hH hHT hwindow hlocalZ
  have hzcast : (z.toNat : ℝ) = (z : ℝ) := by
    exact_mod_cast (Int.toNat_of_nonneg (le_of_lt hzpos))
  have hlocalNat :
      |(N : ℝ) - (a : ℝ) * (z.toNat : ℝ)| < (a : ℝ) * U / T := by
    rw [hzcast]
    exact hlocalZ
  have hcommon :=
    highBand_column_floor_left_prefix_mem_factorizationPairSet
      N a Y n U H T ha haY hU hH hHT hwindow hn
  unfold highBandBandInteriorPairSet
  rw [Finset.mem_filter]
  exact ⟨hcommon, by simpa [z] using hlocalNat⟩

/-- A retained right-ray prefix point is in the band-specific
arithmetic interior. -/
theorem highBand_column_floor_right_prefix_mem_band_interior
    (N a Y n : ℕ) (U H T : ℝ)
    (ha : 1 ≤ a) (haY : a ≤ Y)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ))
    (hn : n < ⌈U / T - (1 - highBandColumnFraction N a)⌉₊) :
    (a, (highBandCenteredIntEquiv
      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n)).toNat) ∈
        highBandBandInteriorPairSet N Y U H T := by
  let z : ℤ := highBandCenteredIntEquiv
    (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n)
  have hTpos : 0 < T := lt_of_lt_of_le hH hHT
  have hnotcut : ¬ U ≤ T * (1 - highBandColumnFraction N a + (n : ℝ)) := by
    intro hc
    have hn₀ := (highBand_lattice_ray_cutoff_iff U T
      (1 - highBandColumnFraction N a) hTpos n).mp hc
    omega
  have hlocalZ :
      |(N : ℝ) - (a : ℝ) * (z : ℝ)| < (a : ℝ) * U / T := by
    have hnot :
        ¬ (a : ℝ) * U / T ≤ |(N : ℝ) - (a : ℝ) * (z : ℝ)| := by
      intro hle
      exact hnotcut
        ((highBand_column_floor_right_cutoff_iff
          N a n U T ha hTpos).2 hle)
    exact lt_of_not_ge hnot
  have hzpos := highBand_column_interior_translate_pos
    N a Y z U H T haY hU hH hHT hwindow hlocalZ
  have hzcast : (z.toNat : ℝ) = (z : ℝ) := by
    exact_mod_cast (Int.toNat_of_nonneg (le_of_lt hzpos))
  have hlocalNat :
      |(N : ℝ) - (a : ℝ) * (z.toNat : ℝ)| < (a : ℝ) * U / T := by
    rw [hzcast]
    exact hlocalZ
  have hcommon :=
    highBand_column_floor_right_prefix_mem_factorizationPairSet
      N a Y n U H T ha haY hU hH hHT hwindow hn
  unfold highBandBandInteriorPairSet
  rw [Finset.mem_filter]
  exact ⟨hcommon, by simpa [z] using hlocalNat⟩

/-- All retained left- and right-ray prefix points from every active band
lie in their corresponding band-specific interior sets, which themselves
are filters of one common factorization pair set. -/
theorem highBand_all_column_band_prefix_pairs_mem_band_interiors
    (N Y J : ℕ) (U H : ℝ)
    (hU : 0 ≤ U) (hH : 0 < H)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ)) :
    ∀ j ∈ Finset.range J, ∀ a ∈ Finset.Icc 1 Y,
      (∀ n ∈ Finset.range
          ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
            highBandColumnFraction N a⌉₊,
        (a, (highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n)).toNat) ∈
          highBandBandInteriorPairSet N Y U H (H * (2 : ℝ) ^ (j + 1))) ∧
      (∀ n ∈ Finset.range
          ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
            (1 - highBandColumnFraction N a)⌉₊,
        (a, (highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n)).toNat) ∈
          highBandBandInteriorPairSet N Y U H (H * (2 : ℝ) ^ (j + 1))) := by
  intro j hj a ha
  have ha' := Finset.mem_Icc.mp ha
  have hpow : (1 : ℝ) ≤ (2 : ℝ) ^ (j + 1) :=
    one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
  have hHT : H ≤ H * (2 : ℝ) ^ (j + 1) := by
    calc
      H = H * 1 := by ring
      _ ≤ H * (2 : ℝ) ^ (j + 1) :=
        mul_le_mul_of_nonneg_left hpow hH.le
  constructor
  · intro n hn
    exact highBand_column_floor_left_prefix_mem_band_interior
      N a Y n U H (H * (2 : ℝ) ^ (j + 1))
      ha'.1 ha'.2 hU hH hHT hwindow (Finset.mem_range.mp hn)
  · intro n hn
    exact highBand_column_floor_right_prefix_mem_band_interior
      N a Y n U H (H * (2 : ℝ) ^ (j + 1))
      ha'.1 ha'.2 hU hH hHT hwindow (Finset.mem_range.mp hn)


/-- Conversely, every pair in a band-specific interior is represented
by one of the two finite floor-centered ray prefixes. The centered integer
equivalence supplies the exhaustive left/right alternative; the strict
spatial cutoff forces the corresponding index below its ceiling. -/
theorem highBand_band_interior_pair_has_prefix_index
    (N a b Y : ℕ) (U H T : ℝ)
    (hT : 0 < T)
    (hp : (a, b) ∈ highBandBandInteriorPairSet N Y U H T) :
    (∃ n < ⌈U / T - highBandColumnFraction N a⌉₊,
      b = (highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n)).toNat) ∨
    (∃ n < ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
      b = (highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n)).toNat) := by
  rcases Finset.mem_filter.mp hp with ⟨hcommon, hlocal⟩
  change (a, b) ∈ windowPairSet (N : ℝ)
    ((Y : ℝ) * U / H) Y
    (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1) at hcommon
  unfold windowPairSet at hcommon
  rcases Finset.mem_filter.mp hcommon with ⟨hbase, _⟩
  rcases Finset.mem_product.mp hbase with ⟨haMem, _⟩
  have ha : 1 ≤ a := (Finset.mem_Icc.mp haMem).1
  have hTpos : 0 < T := hT
  have hnotlocal :
      ¬ (a : ℝ) * U / T ≤
        |(N : ℝ) - (a : ℝ) * (b : ℝ)| := not_le_of_gt hlocal
  let e := highBandCenteredIntEquiv (⌊(N : ℝ) / (a : ℝ)⌋)
  cases hidx : e.symm (b : ℤ) with
  | inl n =>
      have hz :
          highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) = (b : ℤ) := by
        have hh := e.apply_symm_apply (b : ℤ)
        simpa [e, hidx] using hh
      have hnotcut :
          ¬ U ≤ T * (highBandColumnFraction N a + (n : ℝ)) := by
        intro hc
        have hc' :=
          (highBand_column_floor_left_cutoff_iff
            N a n U T ha hTpos).mp hc
        rw [hz] at hc'
        exact hnotlocal hc'
      have hn :
          n < ⌈U / T - highBandColumnFraction N a⌉₊ := by
        by_contra hn
        have hn' : ⌈U / T - highBandColumnFraction N a⌉₊ ≤ n := by omega
        exact hnotcut
          ((highBand_lattice_ray_cutoff_iff U T
            (highBandColumnFraction N a) hTpos n).mpr hn')
      have hb :
          (highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n)).toNat = b := by
        calc
          (highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n)).toNat =
              Int.toNat (b : ℤ) := congrArg Int.toNat hz
          _ = b := by simp
      exact Or.inl ⟨n, hn, hb.symm⟩
  | inr n =>
      have hz :
          highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) = (b : ℤ) := by
        have hh := e.apply_symm_apply (b : ℤ)
        simpa [e, hidx] using hh
      have hnotcut :
          ¬ U ≤ T * (1 - highBandColumnFraction N a + (n : ℝ)) := by
        intro hc
        have hc' :=
          (highBand_column_floor_right_cutoff_iff
            N a n U T ha hTpos).mp hc
        rw [hz] at hc'
        exact hnotlocal hc'
      have hn :
          n < ⌈U / T - (1 - highBandColumnFraction N a)⌉₊ := by
        by_contra hn
        have hn' :
            ⌈U / T - (1 - highBandColumnFraction N a)⌉₊ ≤ n := by omega
        exact hnotcut
          ((highBand_lattice_ray_cutoff_iff U T
            (1 - highBandColumnFraction N a) hTpos n).mpr hn')
      have hb :
          (highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n)).toNat = b := by
        calc
          (highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n)).toNat =
              Int.toNat (b : ℤ) := congrArg Int.toNat hz
          _ = b := by simp
      exact Or.inr ⟨n, hn, hb.symm⟩



/-- The two finite floor-centered ray prefixes for one column and one band,
recorded as a disjoint-sum index set. -/
noncomputable def highBandColumnBandRayIndexSet
    (N a : ℕ) (U T : ℝ) : Finset (ℕ ⊕ ℕ) :=
  Finset.image Sum.inl
      (Finset.range ⌈U / T - highBandColumnFraction N a⌉₊) ∪
    Finset.image Sum.inr
      (Finset.range ⌈U / T - (1 - highBandColumnFraction N a)⌉₊)

/-- The dependent finite set of all retained ray indices, over the
columns from 1 to Y. -/
noncomputable def highBandBandInteriorRayIndexSet
    (N Y : ℕ) (U T : ℝ) : Finset (Σ a : ℕ, ℕ ⊕ ℕ) :=
  (Finset.Icc 1 Y).sigma
    (fun a => highBandColumnBandRayIndexSet N a U T)

/-- Convert a ray index to its ordinary positive divisor-pair coordinates.
Positivity of the integer translate is proved below under the common-window
hypothesis, so Int.toNat is lossless on the finite ray-index set. -/
noncomputable def highBandBandRayIndexToPair
    (N : ℕ) (i : Σ a : ℕ, ℕ ⊕ ℕ) : ℕ × ℕ :=
  (i.1,
    (highBandCenteredIntEquiv
      (⌊(N : ℝ) / (i.1 : ℝ)⌋) i.2).toNat)

/-- Every retained ray index represents a positive integer translate.
The common window radius being smaller than N rules out zero and negative
translates; this is what makes Int.toNat injective on the ray domain. -/
theorem highBand_column_band_ray_translate_pos
    (N a Y : ℕ) (U H T : ℝ)
    (ha : 1 ≤ a) (haY : a ≤ Y)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ))
    {s : ℕ ⊕ ℕ}
    (hs : s ∈ highBandColumnBandRayIndexSet N a U T) :
    0 < highBandCenteredIntEquiv
      (⌊(N : ℝ) / (a : ℝ)⌋) s := by
  have hTpos : 0 < T := lt_of_lt_of_le hH hHT
  rcases Finset.mem_union.mp hs with hsL | hsR
  · rcases Finset.mem_image.mp hsL with ⟨n, hn, rfl⟩
    have hnlt :
        n < ⌈U / T - highBandColumnFraction N a⌉₊ :=
      Finset.mem_range.mp hn
    have hnotcut :
        ¬ U ≤ T * (highBandColumnFraction N a + (n : ℝ)) := by
      intro hc
      have hn₀ := (highBand_lattice_ray_cutoff_iff U T
        (highBandColumnFraction N a) hTpos n).mp hc
      omega
    have hlocal :
        |(N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| <
          (a : ℝ) * U / T := by
      have hnot :
          ¬ (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| := by
        intro hle
        exact hnotcut
          ((highBand_column_floor_left_cutoff_iff
            N a n U T ha hTpos).2 hle)
      exact lt_of_not_ge hnot
    exact highBand_column_interior_translate_pos
      N a Y (highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n))
      U H T haY hU hH hHT hwindow hlocal
  · rcases Finset.mem_image.mp hsR with ⟨n, hn, rfl⟩
    have hnlt :
        n < ⌈U / T - (1 - highBandColumnFraction N a)⌉₊ :=
      Finset.mem_range.mp hn
    have hnotcut :
        ¬ U ≤ T * (1 - highBandColumnFraction N a + (n : ℝ)) := by
      intro hc
      have hn₀ := (highBand_lattice_ray_cutoff_iff U T
        (1 - highBandColumnFraction N a) hTpos n).mp hc
      omega
    have hlocal :
        |(N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| <
          (a : ℝ) * U / T := by
      have hnot :
          ¬ (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| := by
        intro hle
        exact hnotcut
          ((highBand_column_floor_right_cutoff_iff
            N a n U T ha hTpos).2 hle)
      exact lt_of_not_ge hnot
    exact highBand_column_interior_translate_pos
      N a Y (highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n))
      U H T haY hU hH hHT hwindow hlocal

/-- The ray-index-to-pair map is injective on the finite retained
index set. The only possible obstruction would be a negative integer
translate collapsing under Int.toNat; the preceding positivity lemma
excludes it. -/
theorem highBand_band_ray_index_to_pair_injOn
    (N Y : ℕ) (U H T : ℝ)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ)) :
    Set.InjOn (highBandBandRayIndexToPair N)
      (highBandBandInteriorRayIndexSet N Y U T) := by
  intro x hx y hy hxy
  rcases x with ⟨a, s⟩
  rcases y with ⟨b, t⟩
  have hx' :
      a ∈ Finset.Icc 1 Y ∧
        s ∈ highBandColumnBandRayIndexSet N a U T := by
    simpa [highBandBandInteriorRayIndexSet] using
      (Finset.mem_sigma.mp hx)
  have hy' :
      b ∈ Finset.Icc 1 Y ∧
        t ∈ highBandColumnBandRayIndexSet N b U T := by
    simpa [highBandBandInteriorRayIndexSet] using
      (Finset.mem_sigma.mp hy)
  change
    (a, (highBandCenteredIntEquiv
      (⌊(N : ℝ) / (a : ℝ)⌋) s).toNat) =
    (b, (highBandCenteredIntEquiv
      (⌊(N : ℝ) / (b : ℝ)⌋) t).toNat) at hxy
  have hab : a = b := congrArg Prod.fst hxy
  subst b
  have hnat :
      (highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) s).toNat =
      (highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) t).toNat :=
    congrArg Prod.snd hxy
  have hspos := highBand_column_band_ray_translate_pos
    N a Y U H T
    (Finset.mem_Icc.mp hx'.1).1
    (Finset.mem_Icc.mp hx'.1).2
    hU hH hHT hwindow hx'.2
  have htpos := highBand_column_band_ray_translate_pos
    N a Y U H T
    (Finset.mem_Icc.mp hy'.1).1
    (Finset.mem_Icc.mp hy'.1).2
    hU hH hHT hwindow hy'.2
  have hcastS :
      ((Int.toNat (highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) s) : ℕ) : ℝ) =
        ((highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) s : ℤ) : ℝ) := by
    exact_mod_cast Int.toNat_of_nonneg (le_of_lt hspos)
  have hcastT :
      ((Int.toNat (highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) t) : ℕ) : ℝ) =
        ((highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) t : ℤ) : ℝ) := by
    exact_mod_cast Int.toNat_of_nonneg (le_of_lt htpos)
  have hnatReal :
      ((Int.toNat (highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) s) : ℕ) : ℝ) =
      ((Int.toNat (highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) t) : ℕ) : ℝ) := by
    exact_mod_cast hnat
  have hinter :
      ((highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) s : ℤ) : ℝ) =
      ((highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) t : ℤ) : ℝ) := by
    calc
      _ = ((Int.toNat (highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) s) : ℕ) : ℝ) := hcastS.symm
      _ = ((Int.toNat (highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) t) : ℕ) : ℝ) := hnatReal
      _ = _ := hcastT
  have hint :
      highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) s =
      highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) t := by
    exact_mod_cast hinter
  have hst : s = t :=
    (highBandCenteredIntEquiv
      (⌊(N : ℝ) / (a : ℝ)⌋)).injective hint
  cases hst
  rfl

/-- Exact finite-set correspondence: the two finite floor-centered ray
prefixes, over all columns, enumerate the band-specific interior pair set
bijectively. In particular, every retained positive pair occurs once. -/
theorem highBand_band_interior_pairSet_eq_ray_image
    (N Y : ℕ) (U H T : ℝ)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ)) :
    highBandBandInteriorPairSet N Y U H T =
      (highBandBandInteriorRayIndexSet N Y U T).image
        (highBandBandRayIndexToPair N) := by
  classical
  ext p
  rcases p with ⟨a, b⟩
  constructor
  · intro hp
    have hTpos : 0 < T := lt_of_lt_of_le hH hHT
    have hcommon := (Finset.mem_filter.mp
      (show (a, b) ∈ highBandBandInteriorPairSet N Y U H T from hp)).1
    change (a, b) ∈ windowPairSet (N : ℝ)
      ((Y : ℝ) * U / H) Y
      (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1) at hcommon
    unfold windowPairSet at hcommon
    rcases Finset.mem_filter.mp hcommon with ⟨hbase, _⟩
    rcases Finset.mem_product.mp hbase with ⟨haMem, _⟩
    have hprefix :=
      highBand_band_interior_pair_has_prefix_index
        N a b Y U H T hTpos hp
    rcases hprefix with hleft | hright
    · rcases hleft with ⟨n, hn, hb⟩
      apply Finset.mem_image.mpr
      refine ⟨⟨a, Sum.inl n⟩, ?_, ?_⟩
      · simp only [highBandBandInteriorRayIndexSet, Finset.mem_sigma]
        exact ⟨haMem, Finset.mem_union.mpr
          (Or.inl (Finset.mem_image.mpr
            ⟨n, Finset.mem_range.mpr hn, rfl⟩))⟩
      · simp [highBandBandRayIndexToPair, hb]
    · rcases hright with ⟨n, hn, hb⟩
      apply Finset.mem_image.mpr
      refine ⟨⟨a, Sum.inr n⟩, ?_, ?_⟩
      · simp only [highBandBandInteriorRayIndexSet, Finset.mem_sigma]
        exact ⟨haMem, Finset.mem_union.mpr
          (Or.inr (Finset.mem_image.mpr
            ⟨n, Finset.mem_range.mpr hn, rfl⟩))⟩
      · simp [highBandBandRayIndexToPair, hb]
  · intro hp
    rcases Finset.mem_image.mp hp with ⟨i, hi, hmap⟩
    rcases i with ⟨a', s⟩
    have hfst : a' = a := by
      have h := congrArg Prod.fst hmap
      exact h
    subst a'
    have hmap' :
        (a, (highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) s).toNat) = (a, b) := by
      simpa [highBandBandRayIndexToPair] using hmap
    have hnat :
        (highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) s).toNat = b :=
      congrArg Prod.snd hmap'
    have hi' :
        a ∈ Finset.Icc 1 Y ∧
          s ∈ highBandColumnBandRayIndexSet N a U T := by
      simpa [highBandBandInteriorRayIndexSet] using
        (Finset.mem_sigma.mp hi)
    rcases hi' with ⟨haMem, hsMem⟩
    rcases Finset.mem_union.mp hsMem with hsL | hsR
    · rcases Finset.mem_image.mp hsL with ⟨n, hn, rfl⟩
      have hpair :=
        highBand_column_floor_left_prefix_mem_band_interior
          N a Y n U H T
          (Finset.mem_Icc.mp haMem).1
          (Finset.mem_Icc.mp haMem).2
          hU hH hHT hwindow (Finset.mem_range.mp hn)
      have hcoordinate :
          (highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n)).toNat = b := hnat
      rw [← hcoordinate]
      exact hpair
    · rcases Finset.mem_image.mp hsR with ⟨n, hn, rfl⟩
      have hpair :=
        highBand_column_floor_right_prefix_mem_band_interior
          N a Y n U H T
          (Finset.mem_Icc.mp haMem).1
          (Finset.mem_Icc.mp haMem).2
          hU hH hHT hwindow (Finset.mem_range.mp hn)
      have hcoordinate :
          (highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n)).toNat = b := hnat
      rw [← hcoordinate]
      exact hpair



/-- The left ray's arithmetic pair contribution is exactly its
floor-centered Poisson summand, including the factor a/T. -/
theorem highBand_left_ray_pair_contribution_eq
    (N a Y n : ℕ) (U H T : ℝ)
    (ha : 1 ≤ a) (haY : a ≤ Y)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ))
    (hn : n < ⌈U / T - highBandColumnFraction N a⌉₊) :
    highBandPairKernelContribution (N : ℝ) T
      (highBandBandRayIndexToPair N ⟨a, Sum.inl n⟩) =
      ((a : ℝ) / T) *
        highBandKernel (T * (highBandColumnFraction N a + (n : ℝ))) := by
  have hs : Sum.inl n ∈ highBandColumnBandRayIndexSet N a U T := by
    unfold highBandColumnBandRayIndexSet
    exact Finset.mem_union.mpr
      (Or.inl (Finset.mem_image.mpr
        ⟨n, Finset.mem_range.mpr hn, rfl⟩))
  have hzpos := highBand_column_band_ray_translate_pos
    N a Y U H T ha haY hU hH hHT hwindow hs
  have hzcast :
      ((Int.toNat (highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n)) : ℕ) : ℝ) =
        ((highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ) := by
    exact_mod_cast Int.toNat_of_nonneg (le_of_lt hzpos)
  change ((a : ℝ) / T) *
      highBandKernel
        ((T / (a : ℝ)) *
          ((N : ℝ) - (a : ℝ) *
            ((Int.toNat (highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n)) : ℕ) : ℝ))) = _
  rw [hzcast]
  rw [← highBand_column_floor_left_kernel_eq N a n T ha]

/-- The right ray's arithmetic pair contribution is exactly its
floor-centered Poisson summand, including the factor a/T. -/
theorem highBand_right_ray_pair_contribution_eq
    (N a Y n : ℕ) (U H T : ℝ)
    (ha : 1 ≤ a) (haY : a ≤ Y)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ))
    (hn : n < ⌈U / T - (1 - highBandColumnFraction N a)⌉₊) :
    highBandPairKernelContribution (N : ℝ) T
      (highBandBandRayIndexToPair N ⟨a, Sum.inr n⟩) =
      ((a : ℝ) / T) *
        highBandKernel (T * (1 - highBandColumnFraction N a + (n : ℝ))) := by
  have hs : Sum.inr n ∈ highBandColumnBandRayIndexSet N a U T := by
    unfold highBandColumnBandRayIndexSet
    exact Finset.mem_union.mpr
      (Or.inr (Finset.mem_image.mpr
        ⟨n, Finset.mem_range.mpr hn, rfl⟩))
  have hzpos := highBand_column_band_ray_translate_pos
    N a Y U H T ha haY hU hH hHT hwindow hs
  have hzcast :
      ((Int.toNat (highBandCenteredIntEquiv
        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n)) : ℕ) : ℝ) =
        ((highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ) := by
    exact_mod_cast Int.toNat_of_nonneg (le_of_lt hzpos)
  change ((a : ℝ) / T) *
      highBandKernel
        ((T / (a : ℝ)) *
          ((N : ℝ) - (a : ℝ) *
            ((Int.toNat (highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n)) : ℕ) : ℝ))) = _
  rw [hzcast]
  rw [← highBand_column_floor_right_kernel_eq N a n T ha]

/-- For one column, the finite union of left and right ray indices sums
to the two corresponding finite prefix sums. -/
theorem highBand_column_band_ray_pair_sum_eq_prefixes
    (N a Y : ℕ) (U H T : ℝ)
    (ha : 1 ≤ a) (haY : a ≤ Y)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ)) :
    (∑ s ∈ highBandColumnBandRayIndexSet N a U T,
      highBandPairKernelContribution (N : ℝ) T
        (highBandBandRayIndexToPair N ⟨a, s⟩)) =
      (∑ n ∈ Finset.range
          ⌈U / T - highBandColumnFraction N a⌉₊,
        ((a : ℝ) / T) *
          highBandKernel (T * (highBandColumnFraction N a + (n : ℝ)))) +
      (∑ n ∈ Finset.range
          ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
        ((a : ℝ) / T) *
          highBandKernel (T * (1 - highBandColumnFraction N a + (n : ℝ)))) := by
  classical
  let nL := ⌈U / T - highBandColumnFraction N a⌉₊
  let nR := ⌈U / T - (1 - highBandColumnFraction N a)⌉₊
  let f : (ℕ ⊕ ℕ) → ℝ := fun s =>
    highBandPairKernelContribution (N : ℝ) T
      (highBandBandRayIndexToPair N ⟨a, s⟩)
  have hdisj :
      Disjoint (Finset.image Sum.inl (Finset.range nL))
        (Finset.image Sum.inr (Finset.range nR)) := by
    apply Finset.disjoint_left.mpr
    intro s hsL hsR
    rcases Finset.mem_image.mp hsL with ⟨l, _, rfl⟩
    rcases Finset.mem_image.mp hsR with ⟨r, _, h⟩
    cases h
  have hinjL :
      Set.InjOn (Sum.inl : ℕ → ℕ ⊕ ℕ)
        (↑(Finset.range nL) : Set ℕ) := by
    intro x hx y hy hxy
    exact Sum.inl.inj hxy
  have hinjR :
      Set.InjOn (Sum.inr : ℕ → ℕ ⊕ ℕ)
        (↑(Finset.range nR) : Set ℕ) := by
    intro x hx y hy hxy
    exact Sum.inr.inj hxy
  change
      (∑ s ∈
        (Finset.image Sum.inl (Finset.range nL) ∪
          Finset.image Sum.inr (Finset.range nR)), f s) = _
  rw [Finset.sum_union hdisj]
  rw [Finset.sum_image hinjL, Finset.sum_image hinjR]
  dsimp [f, nL, nR]
  congr 1
  · apply Finset.sum_congr rfl
    intro n hn
    exact highBand_left_ray_pair_contribution_eq
      N a Y n U H T ha haY hU hH hHT hwindow
      (Finset.mem_range.mp hn)
  · apply Finset.sum_congr rfl
    intro n hn
    exact highBand_right_ray_pair_contribution_eq
      N a Y n U H T ha haY hU hH hHT hwindow
      (Finset.mem_range.mp hn)

/-- The actual finite Poisson prefixes, summed over columns, are exactly
the weighted sum over the band-specific interior divisor pairs. Each pair
occurs once, and its summand includes the Poisson prefactor a/T. -/
theorem highBand_band_interior_weighted_sum_eq_ray_prefixes
    (N Y : ℕ) (U H T : ℝ)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ)) :
    (∑ p ∈ highBandBandInteriorPairSet N Y U H T,
      highBandPairKernelContribution (N : ℝ) T p) =
      ∑ a ∈ Finset.Icc 1 Y,
        ((∑ n ∈ Finset.range
            ⌈U / T - highBandColumnFraction N a⌉₊,
            ((a : ℝ) / T) *
              highBandKernel (T * (highBandColumnFraction N a + (n : ℝ)))) +
         (∑ n ∈ Finset.range
            ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
            ((a : ℝ) / T) *
              highBandKernel (T * (1 - highBandColumnFraction N a + (n : ℝ))))) := by
  classical
  rw [highBand_band_interior_pairSet_eq_ray_image
    N Y U H T hU hH hHT hwindow]
  rw [Finset.sum_image
    (highBand_band_ray_index_to_pair_injOn N Y U H T
      hU hH hHT hwindow)]
  unfold highBandBandInteriorRayIndexSet
  rw [Finset.sum_sigma]
  apply Finset.sum_congr rfl
  intro a ha
  exact highBand_column_band_ray_pair_sum_eq_prefixes
    N a Y U H T
    (Finset.mem_Icc.mp ha).1
    (Finset.mem_Icc.mp ha).2
    hU hH hHT hwindow


/-- Compose the exact ray-prefix evaluation with the common product-fiber
decomposition. Thus one high band's finite Poisson contribution is evaluated
by enumerating each product m in the shared window once, and then summing
the band-local divisor weights in that product fiber. -/
theorem highBand_band_ray_prefixes_eq_product_fibers
    (N Y : ℕ) (U H T : ℝ)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ)) :
    (∑ a ∈ Finset.Icc 1 Y,
      ((∑ n ∈ Finset.range
          ⌈U / T - highBandColumnFraction N a⌉₊,
          ((a : ℝ) / T) *
            highBandKernel (T * (highBandColumnFraction N a + (n : ℝ)))) +
       (∑ n ∈ Finset.range
          ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
          ((a : ℝ) / T) *
            highBandKernel (T * (1 - highBandColumnFraction N a + (n : ℝ)))))) =
      (∑ m ∈ highBandFactorizationCalls N Y U H,
        ∑ p ∈ (Finset.Icc 1 Y ×ˢ
            Finset.Icc 1 (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1)).filter
              (fun p : ℕ × ℕ => p.1 * p.2 = m),
          (if |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
              (p.1 : ℝ) * U / T then
            highBandPairKernelContribution (N : ℝ) T p else 0)) := by
  classical
  calc
    _ = ∑ p ∈ highBandBandInteriorPairSet N Y U H T,
          highBandPairKernelContribution (N : ℝ) T p := by
      exact (highBand_band_interior_weighted_sum_eq_ray_prefixes
        N Y U H T hU hH hHT hwindow).symm
    _ = ∑ p ∈ highBandFactorizationPairSet N Y U H,
          if |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
              (p.1 : ℝ) * U / T then
            highBandPairKernelContribution (N : ℝ) T p else 0 := by
      simp [highBandBandInteriorPairSet, Finset.sum_filter]
    _ = _ :=
      highBand_band_interior_weighted_sum_eq_product_fibers N Y U H T



/-- The ray-prefix/product-pair identity is stable under a lower
column cutoff.  The cutoff is transported through the ray-to-pair map by
its first coordinate, so no contribution from a discarded column is
reintroduced by product-fiber regrouping. -/
theorem highBand_restricted_band_ray_prefixes_eq_pair_sum
    (N Y : ℕ) (A : ℕ) (U H T : ℝ)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ)) :
    (∑ a ∈ (Finset.Icc 1 Y).filter (fun a => A ≤ a),
      ((∑ n ∈ Finset.range
          ⌈U / T - highBandColumnFraction N a⌉₊,
          ((a : ℝ) / T) *
            highBandKernel (T * (highBandColumnFraction N a + (n : ℝ)))) +
       (∑ n ∈ Finset.range
          ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
          ((a : ℝ) / T) *
            highBandKernel (T * (1 - highBandColumnFraction N a + (n : ℝ)))))) =
      ∑ p ∈ (highBandBandInteriorPairSet N Y U H T).filter
          (fun p => A ≤ p.1),
        highBandPairKernelContribution (N : ℝ) T p := by
  classical
  let R := highBandBandInteriorRayIndexSet N Y U T
  let f := highBandBandRayIndexToPair N
  have hinj : Set.InjOn f R :=
    highBand_band_ray_index_to_pair_injOn N Y U H T
      hU hH hHT hwindow
  have hfilter :
      (R.image f).filter (fun p : ℕ × ℕ => A ≤ p.1) =
        (R.filter (fun i => A ≤ i.1)).image f := by
    ext p
    constructor
    · intro hp
      rcases Finset.mem_filter.mp hp with ⟨hpimage, hA⟩
      rcases Finset.mem_image.mp hpimage with ⟨i, hi, rfl⟩
      apply Finset.mem_image.mpr
      refine ⟨i, Finset.mem_filter.mpr ⟨hi, ?_⟩, rfl⟩
      exact hA
    · intro hp
      rcases Finset.mem_image.mp hp with ⟨i, hi, rfl⟩
      rcases Finset.mem_filter.mp hi with ⟨hiR, hA⟩
      exact Finset.mem_filter.mpr
        ⟨Finset.mem_image.mpr ⟨i, hiR, rfl⟩, hA⟩
  have hfilteredInj :
      Set.InjOn f (R.filter (fun i => A ≤ i.1)) := by
    intro x hx y hy hxy
    exact hinj (Finset.mem_filter.mp hx).1
      (Finset.mem_filter.mp hy).1 hxy
  have hRfilter :
      R.filter (fun i => A ≤ i.1) =
        ((Finset.Icc 1 Y).filter (fun a => A ≤ a)).sigma
          (fun a => highBandColumnBandRayIndexSet N a U T) := by
    ext i
    rcases i with ⟨a, s⟩
    simp [R, highBandBandInteriorRayIndexSet, Finset.mem_sigma]
    aesop
  rw [highBand_band_interior_pairSet_eq_ray_image
    N Y U H T hU hH hHT hwindow]
  rw [hfilter]
  rw [Finset.sum_image hfilteredInj]
  rw [hRfilter, Finset.sum_sigma]
  apply Finset.sum_congr rfl
  intro a ha
  exact (highBand_column_band_ray_pair_sum_eq_prefixes
    N a Y U H T
    (Finset.mem_Icc.mp (Finset.mem_filter.mp ha).1).1
    (Finset.mem_Icc.mp (Finset.mem_filter.mp ha).1).2
    hU hH hHT hwindow).symm


/-- Aggregate the one-band factorization identity over all active dyadic
bands. The same product-call set is used for every j; only the local band
cutoff and Poisson kernel scale change with j. -/
theorem highBand_all_bands_ray_prefixes_eq_product_fibers
    (N Y J : ℕ) (U H : ℝ)
    (hU : 0 ≤ U) (hH : 0 < H)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ)) :
    (∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 Y,
        ((∑ n ∈ Finset.range
            ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
              highBandColumnFraction N a⌉₊,
            ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
              highBandKernel
                ((H * (2 : ℝ) ^ (j + 1)) *
                  (highBandColumnFraction N a + (n : ℝ)))) +
         (∑ n ∈ Finset.range
            ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
              (1 - highBandColumnFraction N a)⌉₊,
            ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
              highBandKernel
                ((H * (2 : ℝ) ^ (j + 1)) *
                  (1 - highBandColumnFraction N a + (n : ℝ)))))) =
      (∑ j ∈ Finset.range J,
        ∑ m ∈ highBandFactorizationCalls N Y U H,
          ∑ p ∈ (Finset.Icc 1 Y ×ˢ
              Finset.Icc 1 (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1)).filter
                (fun p : ℕ × ℕ => p.1 * p.2 = m),
            (if |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
                (p.1 : ℝ) * U / (H * (2 : ℝ) ^ (j + 1)) then
              highBandPairKernelContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p else 0)) := by
  classical
  apply Finset.sum_congr rfl
  intro j hj
  have hpow : (1 : ℝ) ≤ (2 : ℝ) ^ (j + 1) :=
    one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
  have hHT : H ≤ H * (2 : ℝ) ^ (j + 1) := by
    calc
      H = H * 1 := by ring
      _ ≤ H * (2 : ℝ) ^ (j + 1) :=
        mul_le_mul_of_nonneg_left hpow (le_of_lt hH)
  exact highBand_band_ray_prefixes_eq_product_fibers
    N Y U H (H * (2 : ℝ) ^ (j + 1)) hU hH hHT hwindow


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
      exact (le_div_iff₀ (by positivity : 0 < 2 * H)).2 (by simpa using h2H)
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



/-- First integer endpoint containing the active support interval's lower
edge 2T/3. -/
noncomputable def highBandPoissonLowerIndex (T : ℝ) : ℕ :=
  ⌊2 * T / 3⌋₊

/-- Last integer endpoint containing the active support interval's upper
edge 2T. -/
noncomputable def highBandPoissonUpperIndex (T : ℝ) : ℕ :=
  ⌈2 * T⌉₊

/-- The lower support endpoint is positive as soon as T≥3/2. -/
theorem highBandPoissonLowerIndex_one_le (T : ℝ) (hT : 3 / 2 ≤ T) :
    1 ≤ highBandPoissonLowerIndex T := by
  have hratio : 1 ≤ 2 * T / 3 := by
    rw [le_div_iff₀ (by norm_num : (0 : ℝ) < 3)]
    linarith
  have hpos : 0 < highBandPoissonLowerIndex T := by
    unfold highBandPoissonLowerIndex
    exact Nat.floor_pos.mpr hratio
  omega

/-- The lower endpoint is no larger than the support edge. -/
theorem highBandPoissonLowerIndex_le (T : ℝ) (hT : 0 ≤ T) :
    (highBandPoissonLowerIndex T : ℝ) ≤ 2 * T / 3 := by
  unfold highBandPoissonLowerIndex
  exact Nat.floor_le (div_nonneg (mul_nonneg (by norm_num) hT) (by norm_num))

/-- The upper endpoint is no smaller than the support edge. -/
theorem le_highBandPoissonUpperIndex (T : ℝ) :
    2 * T ≤ (highBandPoissonUpperIndex T : ℝ) := by
  unfold highBandPoissonUpperIndex
  exact Nat.le_ceil _

/-- The active-band arithmetic Poisson identity with canonical support
endpoints, so no arbitrary interval cutoffs remain in the interface. -/
theorem highBand_column_poisson_identity_on_support
    (N a : ℕ) (T : ℝ) (hT : 3 / 2 ≤ T) (ha : 1 ≤ a) :
    (a : ℝ) *
        (∑ n ∈ Finset.Ioc (highBandPoissonLowerIndex T)
          (highBandPoissonUpperIndex T),
          highBandWeight T (n : ℝ) *
            Real.cos (2 * Real.pi * (n : ℝ) *
              ((N : ℝ) / (a : ℝ)))) =
      ((a : ℝ) / T) *
        (∑' b : ℤ,
          highBandKernel
            ((T / (a : ℝ)) * ((N : ℝ) - (a : ℝ) * (b : ℝ)))) := by
  have hT1 : 1 ≤ T := by linarith
  exact highBand_kernel_column_poisson_identity N a T hT1
    (highBandPoissonLowerIndex T) (highBandPoissonUpperIndex T)
    (highBandPoissonLowerIndex_one_le T hT)
    (highBandPoissonLowerIndex_le T (by linarith)) (le_highBandPoissonUpperIndex T) ha



/-- Large-N arithmetic-coordinate tail theorem: the actual omitted divisor
translates, summed over every column a≤Y and every active dyadic band
Tⱼ=H·2^(j+1), contribute at most 1/N beyond an explicit threshold N₀. -/
theorem highBand_arithmetic_actual_columns_tail_le_inv :
    ∃ N₀ : ℝ, 1 ≤ N₀ ∧
      ∀ N Y J : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) → 1 ≤ Y → Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
    (∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 Y,
        ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
          ((∑' n : ℕ,
            if (a : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) /
                (H * (2 : ℝ) ^ (j + 1)) ≤
                |(N : ℝ) - (a : ℝ) *
                  ((highBandCenteredIntEquiv
                    (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
              |highBandKernel
                (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
                  ((N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))|
            else 0) +
           (∑' n : ℕ,
            if (a : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) /
                (H * (2 : ℝ) ^ (j + 1)) ≤
                |(N : ℝ) - (a : ℝ) *
                  ((highBandCenteredIntEquiv
                    (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
              |highBandKernel
                (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
                  ((N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))|
            else 0))) ≤ 1 / (N : ℝ) := by
  obtain ⟨N₀, hN₀, hrate⟩ := highBand_tail_envelope_le_inv
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y J H hN hY1 hY hH
  have hNreal : (1 : ℝ) ≤ (N : ℝ) := hN₀.trans hN
  have hNnat : 1 ≤ N := by exact_mod_cast hNreal
  have hNpos : (0 : ℝ) < (N : ℝ) := by
    have hNposNat : 0 < N := by omega
    exact_mod_cast hNposNat
  have hYbound := cubic_nat_le_rpow_of_pow30 N Y hY
  have hYnonneg : 0 ≤ (Y : ℝ) := Nat.cast_nonneg Y
  have hHpos : 0 < H := lt_of_lt_of_le
    (Real.rpow_pos_of_pos hNpos _) hH
  have hH1 : 1 ≤ H :=
    (Real.one_le_rpow hNreal (by norm_num : 0 ≤ (1 / 15 : ℝ))).trans hH
  have hU : 0 ≤ 9 * (Real.log (N : ℝ)) ^ 2 := by positivity
  have htail := highBand_arithmetic_actual_columns_dyadic_tail_le
    N Y J (9 * (Real.log (N : ℝ)) ^ 2) H hY1 hU hH1
  have hrate' := hrate (N : ℝ) (Y : ℝ) H hN hYnonneg hYbound hH
  exact htail.trans hrate'



/-- Exact finite multi-band Poisson identity for one divisor column,
using the canonical support interval of each active band. -/
theorem highBand_column_finite_dyadic_poisson_identity
    (N a J : ℕ) (H : ℝ) (hH : 3 / 2 ≤ H) (ha : 1 ≤ a) :
    (∑ j ∈ Finset.range J,
      (a : ℝ) *
        (∑ n ∈ Finset.Ioc
          (highBandPoissonLowerIndex (H * 2 ^ (j + 1)))
          (highBandPoissonUpperIndex (H * 2 ^ (j + 1))),
          highBandWeight (H * 2 ^ (j + 1)) (n : ℝ) *
            Real.cos (2 * Real.pi * (n : ℝ) *
              ((N : ℝ) / (a : ℝ))))) =
    ∑ j ∈ Finset.range J,
      ((a : ℝ) / (H * 2 ^ (j + 1))) *
        (∑' b : ℤ,
          highBandKernel
            (((H * 2 ^ (j + 1)) / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) * (b : ℝ)))) := by
  apply Finset.sum_congr rfl
  intro j hj
  have hpow : (1 : ℝ) ≤ (2 : ℝ) ^ (j + 1) :=
    one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
  have hT : 3 / 2 ≤ H * (2 : ℝ) ^ (j + 1) := by
    have hH0 : 0 ≤ H := by linarith
    nlinarith
  exact highBand_column_poisson_identity_on_support
    N a (H * (2 : ℝ) ^ (j + 1)) hT ha



/-- The finite harmonic-side contribution of one column to one active
band, using the canonical integer interval containing the band's support. -/
noncomputable def highBandColumnBandHarmonicSum
    (N a : ℕ) (H : ℝ) (j : ℕ) : ℝ :=
  (a : ℝ) *
    (∑ n ∈ Finset.Ioc
      (highBandPoissonLowerIndex (H * 2 ^ (j + 1)))
      (highBandPoissonUpperIndex (H * 2 ^ (j + 1))),
      highBandWeight (H * 2 ^ (j + 1)) (n : ℝ) *
        Real.cos (2 * Real.pi * (n : ℝ) * ((N : ℝ) / (a : ℝ))))

/-- The bilateral arithmetic-lattice contribution of one column to one
active band. -/
noncomputable def highBandColumnBandLatticeSum
    (N a : ℕ) (H : ℝ) (j : ℕ) : ℝ :=
  ((a : ℝ) / (H * 2 ^ (j + 1))) *
    (∑' b : ℤ,
      highBandKernel
        (((H * 2 ^ (j + 1)) / (a : ℝ)) *
          ((N : ℝ) - (a : ℝ) * (b : ℝ))))

/-- One active band's harmonic contribution equals its arithmetic
bilateral-lattice contribution. -/
theorem highBand_column_band_poisson_eq
    (N a : ℕ) (H : ℝ) (j : ℕ)
    (hH : 3 / 2 ≤ H) (ha : 1 ≤ a) :
    highBandColumnBandHarmonicSum N a H j =
      highBandColumnBandLatticeSum N a H j := by
  have hpow : (1 : ℝ) ≤ (2 : ℝ) ^ (j + 1) :=
    one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
  have hH0 : 0 ≤ H := by linarith
  have hT : 3 / 2 ≤ H * (2 : ℝ) ^ (j + 1) := by
    calc
      3 / 2 ≤ H := hH
      _ = H * 1 := by ring
      _ ≤ H * (2 : ℝ) ^ (j + 1) :=
        mul_le_mul_of_nonneg_left hpow hH0
  exact highBand_column_poisson_identity_on_support
    N a (H * 2 ^ (j + 1)) hT ha

/-- Exact finite multi-column, multi-band Poisson identity. This is the
assembled algebraic bridge from harmonic-side band sums to arithmetic
lattice sums; truncation to the common interior window is handled by the
separate tail and factorization theorems. -/
theorem highBand_all_columns_finite_dyadic_poisson_identity
    (N Y J : ℕ) (H : ℝ) (hH : 3 / 2 ≤ H) :
    (∑ a ∈ Finset.Icc 1 Y,
      ∑ j ∈ Finset.range J,
        highBandColumnBandHarmonicSum N a H j) =
    ∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 Y,
        highBandColumnBandLatticeSum N a H j := by
  calc
    (∑ a ∈ Finset.Icc 1 Y,
      ∑ j ∈ Finset.range J,
        highBandColumnBandHarmonicSum N a H j) =
      ∑ a ∈ Finset.Icc 1 Y,
        ∑ j ∈ Finset.range J,
          highBandColumnBandLatticeSum N a H j := by
            apply Finset.sum_congr rfl
            intro a ha
            apply Finset.sum_congr rfl
            intro j hj
            exact highBand_column_band_poisson_eq N a H j hH
              (Finset.mem_Icc.mp ha).1
    _ = ∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 Y,
            highBandColumnBandLatticeSum N a H j := by
          rw [Finset.sum_comm]


/-- The signed omitted-tail contribution of one column and one dyadic
high band, including the Poisson prefactor a/T. The two rays are written in
arithmetic coordinates so this is exactly the remainder in the
finite-prefix decomposition theorem from BandTail. -/
noncomputable def highBandColumnBandArithmeticTail
    (N a : ℕ) (U H : ℝ) (j : ℕ) : ℝ :=
  ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
    ((∑' n : ℕ,
      if (a : ℝ) * U / (H * (2 : ℝ) ^ (j + 1)) ≤
          |(N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
        highBandKernel
          (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
            ((N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))
      else 0) +
     (∑' n : ℕ,
      if (a : ℝ) * U / (H * (2 : ℝ) ^ (j + 1)) ≤
          |(N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
        highBandKernel
          (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
            ((N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))
      else 0))

/-- For one column and one active band, the full bilateral Poisson lattice
is exactly the sum of its two finite positive-divisor ray prefixes and the
signed arithmetic tail. The strict interior cutoff puts boundary points
in the tail. -/
theorem highBand_column_band_lattice_eq_prefixes_add_arithmetic_tail
    (N a : ℕ) (U H : ℝ) (j : ℕ)
    (ha : 1 ≤ a) (hU : 0 ≤ U) (hH : 3 / 2 ≤ H) :
    highBandColumnBandLatticeSum N a H j =
      ((∑ n ∈ Finset.range
          ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
            highBandColumnFraction N a⌉₊,
          ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
            highBandKernel
              ((H * (2 : ℝ) ^ (j + 1)) *
                (highBandColumnFraction N a + (n : ℝ)))) +
       (∑ n ∈ Finset.range
          ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
            (1 - highBandColumnFraction N a)⌉₊,
          ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
            highBandKernel
              ((H * (2 : ℝ) ^ (j + 1)) *
                (1 - highBandColumnFraction N a + (n : ℝ))))) +
      highBandColumnBandArithmeticTail N a U H j := by
  classical
  let T := H * (2 : ℝ) ^ (j + 1)
  have hpow : (1 : ℝ) ≤ (2 : ℝ) ^ (j + 1) :=
    one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
  have hHnonneg : 0 ≤ H := by linarith
  have hTone : 1 ≤ T := by
    dsimp [T]
    calc
      1 ≤ 3 / 2 := by norm_num
      _ ≤ H := hH
      _ = H * 1 := by ring
      _ ≤ H * (2 : ℝ) ^ (j + 1) :=
        mul_le_mul_of_nonneg_left hpow hHnonneg
  have hdecomp :=
    highBand_column_arithmetic_lattice_finite_prefix_decomp
      N a U T ha hU hTone
  have hleft :
      ((a : ℝ) / T) *
        (∑ n ∈ Finset.range
          ⌈U / T - highBandColumnFraction N a⌉₊,
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))) =
      ∑ n ∈ Finset.range
          ⌈U / T - highBandColumnFraction N a⌉₊,
        ((a : ℝ) / T) *
          highBandKernel
            (T * (highBandColumnFraction N a + (n : ℝ))) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro n hn
    rw [← highBand_column_floor_left_kernel_eq N a n T ha]
  have hright :
      ((a : ℝ) / T) *
        (∑ n ∈ Finset.range
          ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))) =
      ∑ n ∈ Finset.range
          ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
        ((a : ℝ) / T) *
          highBandKernel
            (T * (1 - highBandColumnFraction N a + (n : ℝ))) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro n hn
    rw [← highBand_column_floor_right_kernel_eq N a n T ha]
  unfold highBandColumnBandLatticeSum
  change ((a : ℝ) / T) *
      (∑' b : ℤ,
        highBandKernel
          ((T / (a : ℝ)) * ((N : ℝ) - (a : ℝ) * (b : ℝ)))) = _
  rw [hdecomp]
  change
    ((a : ℝ) / T) *
      ((∑ n ∈ Finset.range
          ⌈U / T - highBandColumnFraction N a⌉₊,
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))) +
       (∑ n ∈ Finset.range
          ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))) +
       (∑' n : ℕ,
        if (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))
        else 0) +
       (∑' n : ℕ,
        if (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))
        else 0)) =
    ((∑ n ∈ Finset.range
        ⌈U / T - highBandColumnFraction N a⌉₊,
        ((a : ℝ) / T) *
          highBandKernel
            (T * (highBandColumnFraction N a + (n : ℝ)))) +
     (∑ n ∈ Finset.range
        ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
        ((a : ℝ) / T) *
          highBandKernel
            (T * (1 - highBandColumnFraction N a + (n : ℝ))))) +
      ((a : ℝ) / T) *
        ((∑' n : ℕ,
          if (a : ℝ) * U / T ≤
              |(N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
            highBandKernel
              ((T / (a : ℝ)) *
                ((N : ℝ) - (a : ℝ) *
                  ((highBandCenteredIntEquiv
                    (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))
          else 0) +
         (∑' n : ℕ,
          if (a : ℝ) * U / T ≤
              |(N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
            highBandKernel
              ((T / (a : ℝ)) *
                ((N : ℝ) - (a : ℝ) *
                  ((highBandCenteredIntEquiv
                    (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))
          else 0))
  calc
      ((a : ℝ) / T) *
          ((∑ n ∈ Finset.range
              ⌈U / T - highBandColumnFraction N a⌉₊,
              highBandKernel
                ((T / (a : ℝ)) *
                  ((N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))) +
           (∑ n ∈ Finset.range
              ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
              highBandKernel
                ((T / (a : ℝ)) *
                  ((N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))) +
           (∑' n : ℕ,
              if (a : ℝ) * U / T ≤
                  |(N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
                highBandKernel
                  ((T / (a : ℝ)) *
                    ((N : ℝ) - (a : ℝ) *
                      ((highBandCenteredIntEquiv
                        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))
              else 0) +
           (∑' n : ℕ,
              if (a : ℝ) * U / T ≤
                  |(N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
                highBandKernel
                  ((T / (a : ℝ)) *
                    ((N : ℝ) - (a : ℝ) *
                      ((highBandCenteredIntEquiv
                        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))
              else 0)) =
        ((∑ n ∈ Finset.range
            ⌈U / T - highBandColumnFraction N a⌉₊,
            ((a : ℝ) / T) *
              highBandKernel
                (T * (highBandColumnFraction N a + (n : ℝ)))) +
         (∑ n ∈ Finset.range
            ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
            ((a : ℝ) / T) *
              highBandKernel
                (T * (1 - highBandColumnFraction N a + (n : ℝ))))) +
          ((a : ℝ) / T) *
            ((∑' n : ℕ,
                if (a : ℝ) * U / T ≤
                    |(N : ℝ) - (a : ℝ) *
                      ((highBandCenteredIntEquiv
                        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
                  highBandKernel
                    ((T / (a : ℝ)) *
                      ((N : ℝ) - (a : ℝ) *
                        ((highBandCenteredIntEquiv
                          (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))
                else 0) +
             (∑' n : ℕ,
                if (a : ℝ) * U / T ≤
                    |(N : ℝ) - (a : ℝ) *
                      ((highBandCenteredIntEquiv
                        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
                  highBandKernel
                    ((T / (a : ℝ) ) *
                      ((N : ℝ) - (a : ℝ) *
                        ((highBandCenteredIntEquiv
                          (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))
                else 0)) := by
        have hLsplit :
            (∑ n ∈ Finset.range
                ⌈U / T - highBandColumnFraction N a⌉₊,
                highBandKernel
                  ((T / (a : ℝ)) *
                    ((N : ℝ) - (a : ℝ) *
                      ((highBandCenteredIntEquiv
                        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))) =
              ∑ n ∈ Finset.range
                ⌈U / T - highBandColumnFraction N a⌉₊,
                highBandKernel
                  (T * (highBandColumnFraction N a + (n : ℝ))) := by
          apply Finset.sum_congr rfl
          intro n hn
          rw [← highBand_column_floor_left_kernel_eq N a n T ha]
        have hRsplit :
            (∑ n ∈ Finset.range
                ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
                highBandKernel
                  ((T / (a : ℝ)) *
                    ((N : ℝ) - (a : ℝ) *
                      ((highBandCenteredIntEquiv
                        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))) =
              ∑ n ∈ Finset.range
                ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
                highBandKernel
                  (T * (1 - highBandColumnFraction N a + (n : ℝ))) := by
          apply Finset.sum_congr rfl
          intro n hn
          rw [← highBand_column_floor_right_kernel_eq N a n T ha]
        rw [← Finset.mul_sum, hLsplit, ← Finset.mul_sum, hRsplit]
        ring


/-- The restricted-column lattice sum splits into the same restricted
once-per-product interior and the signed arithmetic tails. This is the
dyadic-band aggregate needed to combine the restricted Poisson identity
with the cutoff-stable tail and spectral budgets. -/
theorem highBand_restricted_columns_lattice_eq_pair_sum_add_arithmetic_tails
    (N Y A J : ℕ) (U H : ℝ)
    (hU : 0 ≤ U) (hH : 3 / 2 ≤ H)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ)) :
    (∑ j ∈ Finset.range J,
      ∑ a ∈ (Finset.Icc 1 Y).filter (fun a => A ≤ a),
        highBandColumnBandLatticeSum N a H j) =
      (∑ j ∈ Finset.range J,
        ∑ p ∈ (highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) +
      (∑ j ∈ Finset.range J,
        ∑ a ∈ (Finset.Icc 1 Y).filter (fun a => A ≤ a),
          highBandColumnBandArithmeticTail N a U H j) := by
  classical
  let S := (Finset.Icc 1 Y).filter (fun a => A ≤ a)
  let P : ℕ → ℕ → ℝ := fun a j =>
    (∑ n ∈ Finset.range
        ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
          highBandColumnFraction N a⌉₊,
        ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
          highBandKernel
            ((H * (2 : ℝ) ^ (j + 1)) *
              (highBandColumnFraction N a + (n : ℝ)))) +
    (∑ n ∈ Finset.range
        ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
          (1 - highBandColumnFraction N a)⌉₊,
        ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
          highBandKernel
            ((H * (2 : ℝ) ^ (j + 1)) *
              (1 - highBandColumnFraction N a + (n : ℝ))))
  have hHpos : 0 < H := by linarith
  have hcolumn :
      (∑ j ∈ Finset.range J,
        ∑ a ∈ S, highBandColumnBandLatticeSum N a H j) =
      ∑ j ∈ Finset.range J,
        ∑ a ∈ S,
          (P a j + highBandColumnBandArithmeticTail N a U H j) := by
    apply Finset.sum_congr rfl
    intro j hj
    apply Finset.sum_congr rfl
    intro a ha
    exact highBand_column_band_lattice_eq_prefixes_add_arithmetic_tail
      N a U H j (Finset.mem_Icc.mp (Finset.mem_filter.mp ha).1).1 hU hH
  have hprefix :
      (∑ j ∈ Finset.range J, ∑ a ∈ S, P a j) =
      ∑ j ∈ Finset.range J,
        ∑ p ∈ (highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p := by
    apply Finset.sum_congr rfl
    intro j hj
    simpa [S, P] using
      highBand_restricted_band_ray_prefixes_eq_pair_sum
        N Y A U H (H * (2 : ℝ) ^ (j + 1))
        hU hHpos
        (by
          have hpow : (1 : ℝ) ≤ (2 : ℝ) ^ (j + 1) :=
            one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
          have hHnonneg : 0 ≤ H := le_of_lt hHpos
          have hpow' : 0 ≤ (2 : ℝ) ^ (j + 1) - 1 :=
            sub_nonneg.mpr hpow
          nlinarith [mul_nonneg hHnonneg hpow'])
        hwindow
  calc
    (∑ j ∈ Finset.range J,
      ∑ a ∈ S, highBandColumnBandLatticeSum N a H j) =
      ∑ j ∈ Finset.range J,
        ∑ a ∈ S,
          (P a j + highBandColumnBandArithmeticTail N a U H j) := hcolumn
    _ =
      (∑ j ∈ Finset.range J, ∑ a ∈ S, P a j) +
      (∑ j ∈ Finset.range J,
        ∑ a ∈ S, highBandColumnBandArithmeticTail N a U H j) := by
      simp_rw [Finset.sum_add_distrib]
    _ = _ := by rw [hprefix]

/-- Summed over all columns and active dyadic bands, the full bilateral
lattice is exactly the shared once-per-product interior factorization sum
plus the signed arithmetic tails. This is the finite interior/tail split
inside the Poisson lattice, with the central product N retained in its
ordinary divisor fiber. -/
theorem highBand_all_columns_lattice_eq_product_fibers_add_arithmetic_tails
    (N Y J : ℕ) (U H : ℝ)
    (hU : 0 ≤ U) (hH : 3 / 2 ≤ H)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ)) :
    (∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 Y,
        highBandColumnBandLatticeSum N a H j) =
      (∑ j ∈ Finset.range J,
        ∑ m ∈ highBandFactorizationCalls N Y U H,
          ∑ p ∈ (Finset.Icc 1 Y ×ˢ
              Finset.Icc 1 (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1)).filter
                (fun p : ℕ × ℕ => p.1 * p.2 = m),
            (if |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
                (p.1 : ℝ) * U / (H * (2 : ℝ) ^ (j + 1)) then
              highBandPairKernelContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p else 0)) +
      (∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 Y,
          highBandColumnBandArithmeticTail N a U H j) := by
  classical
  have hHpos : 0 < H := by linarith
  have hcolumn :
      (∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 Y,
          highBandColumnBandLatticeSum N a H j) =
      ∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 Y,
          (((∑ n ∈ Finset.range
              ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
                highBandColumnFraction N a⌉₊,
              ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
                highBandKernel
                  ((H * (2 : ℝ) ^ (j + 1)) *
                    (highBandColumnFraction N a + (n : ℝ)))) +
            (∑ n ∈ Finset.range
              ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
                (1 - highBandColumnFraction N a)⌉₊,
              ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
                highBandKernel
                  ((H * (2 : ℝ) ^ (j + 1)) *
                    (1 - highBandColumnFraction N a + (n : ℝ))))) +
            highBandColumnBandArithmeticTail N a U H j) := by
    apply Finset.sum_congr rfl
    intro j hj
    apply Finset.sum_congr rfl
    intro a ha
    exact highBand_column_band_lattice_eq_prefixes_add_arithmetic_tail
      N a U H j (Finset.mem_Icc.mp ha).1 hU hH
  calc
    _ = _ := hcolumn
    _ =
        (∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 Y,
            ((∑ n ∈ Finset.range
                ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
                  highBandColumnFraction N a⌉₊,
                ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
                  highBandKernel
                    ((H * (2 : ℝ) ^ (j + 1)) *
                      (highBandColumnFraction N a + (n : ℝ)))) +
             (∑ n ∈ Finset.range
                ⌈U / (H * (2 : ℝ) ^ (j + 1)) -
                  (1 - highBandColumnFraction N a)⌉₊,
                ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
                  highBandKernel
                    ((H * (2 : ℝ) ^ (j + 1)) *
                      (1 - highBandColumnFraction N a + (n : ℝ)))))) +
         (∑ j ∈ Finset.range J,
           ∑ a ∈ Finset.Icc 1 Y,
             highBandColumnBandArithmeticTail N a U H j) := by
      simp_rw [Finset.sum_add_distrib]
    _ =
        (∑ j ∈ Finset.range J,
          ∑ m ∈ highBandFactorizationCalls N Y U H,
            ∑ p ∈ (Finset.Icc 1 Y ×ˢ
                Finset.Icc 1 (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1)).filter
                  (fun p : ℕ × ℕ => p.1 * p.2 = m),
              (if |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
                  (p.1 : ℝ) * U / (H * (2 : ℝ) ^ (j + 1)) then
                highBandPairKernelContribution (N : ℝ)
                  (H * (2 : ℝ) ^ (j + 1)) p else 0)) +
        (∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 Y,
            highBandColumnBandArithmeticTail N a U H j) := by
      rw [highBand_all_bands_ray_prefixes_eq_product_fibers
        N Y J U H hU hHpos hwindow]

/-- Directly on the harmonic side, the finite sum over all columns and
active dyadic bands equals the once-per-product divisor-fiber interior
plus the signed arithmetic tails. This combines the exact Poisson
identity with the finite interior/tail decomposition. -/
theorem highBand_all_columns_harmonic_eq_product_fibers_add_arithmetic_tails
    (N Y J : ℕ) (U H : ℝ)
    (hU : 0 ≤ U) (hH : 3 / 2 ≤ H)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ)) :
    (∑ a ∈ Finset.Icc 1 Y,
      ∑ j ∈ Finset.range J,
        highBandColumnBandHarmonicSum N a H j) =
      (∑ j ∈ Finset.range J,
        ∑ m ∈ highBandFactorizationCalls N Y U H,
          ∑ p ∈ (Finset.Icc 1 Y ×ˢ
              Finset.Icc 1 (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1)).filter
                (fun p : ℕ × ℕ => p.1 * p.2 = m),
            (if |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
                (p.1 : ℝ) * U / (H * (2 : ℝ) ^ (j + 1)) then
              highBandPairKernelContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p else 0)) +
      (∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 Y,
          highBandColumnBandArithmeticTail N a U H j) := by
  rw [highBand_all_columns_finite_dyadic_poisson_identity
    N Y J H (by linarith)]
  exact highBand_all_columns_lattice_eq_product_fibers_add_arithmetic_tails
    N Y J U H hU hH hwindow

/-- The absolute value of one signed arithmetic tail is bounded by the
corresponding sum of absolute ray terms. The proof first uses absolute
summability on the centered rays, then transfers both the signed and
absolute series to the arithmetic divisor coordinates. -/
theorem highBand_column_band_arithmetic_tail_abs_le
    (N a Y : ℕ) (U H : ℝ) (j : ℕ)
    (ha : 1 ≤ a) (haY : a ≤ Y) (hH : 1 ≤ H) :
    |highBandColumnBandArithmeticTail N a U H j| ≤
      ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
        ((∑' n : ℕ,
          if (a : ℝ) * U / (H * (2 : ℝ) ^ (j + 1)) ≤
              |(N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
            |highBandKernel
              (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
                ((N : ℝ) - (a : ℝ) *
                  ((highBandCenteredIntEquiv
                    (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))|
          else 0) +
         (∑' n : ℕ,
          if (a : ℝ) * U / (H * (2 : ℝ) ^ (j + 1)) ≤
              |(N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
            |highBandKernel
              (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
                ((N : ℝ) - (a : ℝ) *
                  ((highBandCenteredIntEquiv
                    (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))|
          else 0)) := by
  classical
  let T := H * (2 : ℝ) ^ (j + 1)
  let α := highBandColumnFraction N a
  let left : ℕ → ℝ := fun n =>
    if U ≤ T * (α + (n : ℝ)) then
      highBandKernel (T * (α + (n : ℝ))) else 0
  let right : ℕ → ℝ := fun n =>
    if U ≤ T * (1 - α + (n : ℝ)) then
      highBandKernel (T * (1 - α + (n : ℝ))) else 0
  let leftArith : ℕ → ℝ := fun n =>
    if (a : ℝ) * U / T ≤
        |(N : ℝ) - (a : ℝ) *
          ((highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
      highBandKernel
        ((T / (a : ℝ)) *
          ((N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))
    else 0
  let rightArith : ℕ → ℝ := fun n =>
    if (a : ℝ) * U / T ≤
        |(N : ℝ) - (a : ℝ) *
          ((highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
      highBandKernel
        ((T / (a : ℝ)) *
          ((N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))
    else 0
  have haIcc : a ∈ Finset.Icc 1 Y :=
    Finset.mem_Icc.mpr ⟨ha, haY⟩
  have hfrac := highBand_column_fraction_bounds N Y
  have hα0 : 0 ≤ α := by
    simpa [α] using hfrac.1 a haIcc
  have hα1 : α ≤ 1 := by
    simpa [α] using hfrac.2 a haIcc
  have hpow : (1 : ℝ) ≤ (2 : ℝ) ^ (j + 1) :=
    one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
  have hH0 : 0 ≤ H := le_trans (by norm_num) hH
  have hTge : 1 ≤ T := by
    dsimp [T]
    calc
      1 ≤ H := hH
      _ = H * 1 := by ring
      _ ≤ H * (2 : ℝ) ^ (j + 1) :=
        mul_le_mul_of_nonneg_left hpow hH0
  have hTpos : 0 < T := lt_of_lt_of_le (by norm_num) hTge
  have hleftKernel :
      Summable (fun n : ℕ =>
        highBandKernel (T * (α + (n : ℝ)))) :=
    highBand_kernel_nonneg_ray_summable T α hTge hα0
  have hrightKernel :
      Summable (fun n : ℕ =>
        highBandKernel (T * (1 - α + (n : ℝ)))) :=
    highBand_kernel_nonneg_ray_summable T (1 - α) hTge (by linarith)
  have hleftNorm : Summable (fun n : ℕ => ‖left n‖) := by
    apply Summable.of_norm_bounded hleftKernel.norm
    intro n
    by_cases hn : U ≤ T * (α + (n : ℝ))
    · simp [left, hn]
    · simp [left, hn]
  have hrightNorm : Summable (fun n : ℕ => ‖right n‖) := by
    apply Summable.of_norm_bounded hrightKernel.norm
    intro n
    by_cases hn : U ≤ T * (1 - α + (n : ℝ))
    · simp [right, hn]
    · simp [right, hn]
  have hleftRayBound :
      |∑' n : ℕ, left n| ≤
        ∑' n : ℕ,
          if U ≤ T * (α + (n : ℝ)) then
            |highBandKernel (T * (α + (n : ℝ)))| else 0 := by
    calc
      |∑' n : ℕ, left n| = ‖∑' n : ℕ, left n‖ := by
        rw [Real.norm_eq_abs]
      _ ≤ ∑' n : ℕ, ‖left n‖ :=
        norm_tsum_le_tsum_norm hleftNorm
      _ = _ := by
        apply tsum_congr
        intro n
        by_cases hn : U ≤ T * (α + (n : ℝ))
        · simp [left, hn, Real.norm_eq_abs]
        · simp [left, hn]
  have hrightRayBound :
      |∑' n : ℕ, right n| ≤
        ∑' n : ℕ,
          if U ≤ T * (1 - α + (n : ℝ)) then
            |highBandKernel (T * (1 - α + (n : ℝ)))| else 0 := by
    calc
      |∑' n : ℕ, right n| = ‖∑' n : ℕ, right n‖ := by
        rw [Real.norm_eq_abs]
      _ ≤ ∑' n : ℕ, ‖right n‖ :=
        norm_tsum_le_tsum_norm hrightNorm
      _ = _ := by
        apply tsum_congr
        intro n
        by_cases hn : U ≤ T * (1 - α + (n : ℝ))
        · simp [right, hn, Real.norm_eq_abs]
        · simp [right, hn]
  have hleftSigned :
      (∑' n : ℕ, left n) = ∑' n : ℕ, leftArith n := by
    apply tsum_congr
    intro n
    by_cases hn : U ≤ T * (α + (n : ℝ))
    · have harith :
          (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| :=
        (highBand_column_floor_left_cutoff_iff
          N a n U T ha hTpos).mp (by simpa [α] using hn)
      simp only [left, if_pos hn, leftArith, if_pos harith]
      exact highBand_column_floor_left_kernel_eq N a n T ha
    · have harith :
          ¬ ((a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)|) := by
        intro hh
        apply hn
        simpa [α] using
          (highBand_column_floor_left_cutoff_iff
            N a n U T ha hTpos).mpr hh
      simp only [left, if_neg hn, leftArith, if_neg harith]
  have hrightSigned :
      (∑' n : ℕ, right n) = ∑' n : ℕ, rightArith n := by
    apply tsum_congr
    intro n
    by_cases hn : U ≤ T * (1 - α + (n : ℝ))
    · have harith :
          (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| :=
        (highBand_column_floor_right_cutoff_iff
          N a n U T ha hTpos).mp (by simpa [α] using hn)
      simp only [right, if_pos hn, rightArith, if_pos harith]
      exact highBand_column_floor_right_kernel_eq N a n T ha
    · have harith :
          ¬ ((a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)|) := by
        intro hh
        apply hn
        simpa [α] using
          (highBand_column_floor_right_cutoff_iff
            N a n U T ha hTpos).mpr hh
      simp only [right, if_neg hn, rightArith, if_neg harith]
  have hleftAbs :
      (∑' n : ℕ,
        if U ≤ T * (α + (n : ℝ)) then
          |highBandKernel (T * (α + (n : ℝ)))| else 0) =
      ∑' n : ℕ, |leftArith n| := by
    calc
      _ = ∑' n : ℕ,
            if (a : ℝ) * U / T ≤
                |(N : ℝ) - (a : ℝ) *
                  ((highBandCenteredIntEquiv
                    (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
              |highBandKernel
                ((T / (a : ℝ)) *
                  ((N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))|
            else 0 := by
        simpa [α] using
          (highBand_column_floor_left_tail_tsum_eq N a U T ha hTpos)
      _ = ∑' n : ℕ, |leftArith n| := by
        apply tsum_congr
        intro n
        by_cases hn :
            (a : ℝ) * U / T ≤
              |(N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)|
        · simp only [leftArith, if_pos hn]
        · simp only [leftArith, if_neg hn, abs_zero]
  have hrightAbs :
      (∑' n : ℕ,
        if U ≤ T * (1 - α + (n : ℝ)) then
          |highBandKernel (T * (1 - α + (n : ℝ)))| else 0) =
      ∑' n : ℕ, |rightArith n| := by
    calc
      _ = ∑' n : ℕ,
            if (a : ℝ) * U / T ≤
                |(N : ℝ) - (a : ℝ) *
                  ((highBandCenteredIntEquiv
                    (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
              |highBandKernel
                ((T / (a : ℝ)) *
                  ((N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))|
            else 0 := by
        simpa [α] using
          (highBand_column_floor_right_tail_tsum_eq N a U T ha hTpos)
      _ = ∑' n : ℕ, |rightArith n| := by
        apply tsum_congr
        intro n
        by_cases hn :
            (a : ℝ) * U / T ≤
              |(N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)|
        · simp only [rightArith, if_pos hn]
        · simp only [rightArith, if_neg hn, abs_zero]
  have hleftBound :
      |∑' n : ℕ, leftArith n| ≤ ∑' n : ℕ, |leftArith n| := by
    calc
      |∑' n : ℕ, leftArith n| = |∑' n : ℕ, left n| := by
        rw [← hleftSigned]
      _ ≤ ∑' n : ℕ,
            if U ≤ T * (α + (n : ℝ)) then
              |highBandKernel (T * (α + (n : ℝ)))| else 0 :=
        hleftRayBound
      _ = ∑' n : ℕ, |leftArith n| := hleftAbs
  have hrightBound :
      |∑' n : ℕ, rightArith n| ≤ ∑' n : ℕ, |rightArith n| := by
    calc
      |∑' n : ℕ, rightArith n| = |∑' n : ℕ, right n| := by
        rw [← hrightSigned]
      _ ≤ ∑' n : ℕ,
            if U ≤ T * (1 - α + (n : ℝ)) then
              |highBandKernel (T * (1 - α + (n : ℝ)))| else 0 :=
        hrightRayBound
      _ = ∑' n : ℕ, |rightArith n| := hrightAbs
  have hsumBound :
      |(∑' n : ℕ, leftArith n) + (∑' n : ℕ, rightArith n)| ≤
        (∑' n : ℕ, |leftArith n|) +
          (∑' n : ℕ, |rightArith n|) := by
    calc
      |(∑' n : ℕ, leftArith n) + (∑' n : ℕ, rightArith n)| =
          ‖(∑' n : ℕ, leftArith n) + (∑' n : ℕ, rightArith n)‖ := by
            rw [Real.norm_eq_abs]
      _ ≤ ‖∑' n : ℕ, leftArith n‖ +
            ‖∑' n : ℕ, rightArith n‖ := norm_add_le _ _
      _ = |∑' n : ℕ, leftArith n| +
            |∑' n : ℕ, rightArith n| := by
              rw [Real.norm_eq_abs, Real.norm_eq_abs]
      _ ≤ _ := add_le_add hleftBound hrightBound
  have hpref : 0 ≤ (a : ℝ) / T :=
    div_nonneg (Nat.cast_nonneg a) hTpos.le
  have hsumBoundArith := hsumBound
  rw [← hleftAbs, ← hrightAbs,
    highBand_column_floor_left_tail_tsum_eq N a U T ha hTpos,
    highBand_column_floor_right_tail_tsum_eq N a U T ha hTpos] at hsumBoundArith
  unfold highBandColumnBandArithmeticTail
  rw [abs_mul, abs_of_nonneg hpref]
  exact mul_le_mul_of_nonneg_left hsumBoundArith hpref


/-- The absolute value of the aggregate signed arithmetic tail is bounded
by the absolute-tail majorant. Consequently the existing large-N
envelope theorem gives an actual signed error of size at most 1/N. -/
theorem highBand_all_columns_arithmetic_tail_abs_le_inv :
    ∃ N₀ : ℝ, 1 ≤ N₀ ∧
      ∀ N Y J : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) → 1 ≤ Y → Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
      |∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 Y,
          highBandColumnBandArithmeticTail
            N a (9 * (Real.log (N : ℝ)) ^ 2) H j| ≤
        1 / (N : ℝ) := by
  obtain ⟨N₀, hN₀, htail⟩ :=
    highBand_arithmetic_actual_columns_tail_le_inv
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y J H hN hY1 hY hH
  have hNreal : (1 : ℝ) ≤ (N : ℝ) := hN₀.trans hN
  have hH1 : 1 ≤ H :=
    (Real.one_le_rpow hNreal
      (by norm_num : 0 ≤ (1 / 15 : ℝ))).trans hH
  have haggregate :
      |∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 Y,
          highBandColumnBandArithmeticTail
            N a (9 * (Real.log (N : ℝ)) ^ 2) H j| ≤
      ∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 Y,
          ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
            ((∑' n : ℕ,
              if (a : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) /
                  (H * (2 : ℝ) ^ (j + 1)) ≤
                  |(N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
                |highBandKernel
                  (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
                    ((N : ℝ) - (a : ℝ) *
                      ((highBandCenteredIntEquiv
                        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))|
              else 0) +
             (∑' n : ℕ,
              if (a : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) /
                  (H * (2 : ℝ) ^ (j + 1)) ≤
                  |(N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
                |highBandKernel
                  (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
                    ((N : ℝ) - (a : ℝ) *
                      ((highBandCenteredIntEquiv
                        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))|
              else 0)) := by
    calc
      _ ≤ ∑ j ∈ Finset.range J,
            |∑ a ∈ Finset.Icc 1 Y,
              highBandColumnBandArithmeticTail
                N a (9 * (Real.log (N : ℝ)) ^ 2) H j| :=
        Finset.abs_sum_le_sum_abs _ _
      _ ≤ _ := by
        apply Finset.sum_le_sum
        intro j hj
        calc
          |∑ a ∈ Finset.Icc 1 Y,
              highBandColumnBandArithmeticTail
                N a (9 * (Real.log (N : ℝ)) ^ 2) H j| ≤
            ∑ a ∈ Finset.Icc 1 Y,
              |highBandColumnBandArithmeticTail
                N a (9 * (Real.log (N : ℝ)) ^ 2) H j| :=
            Finset.abs_sum_le_sum_abs _ _
          _ ≤ _ := by
            apply Finset.sum_le_sum
            intro a ha
            exact highBand_column_band_arithmetic_tail_abs_le
              N a Y (9 * (Real.log (N : ℝ)) ^ 2) H j
              (Finset.mem_Icc.mp ha).1
              (Finset.mem_Icc.mp ha).2 hH1
  exact haggregate.trans
    (htail N Y J H hN hY1 hY hH)


/-- The finite high-mode harmonic sum is its shared product-fiber
interior plus a signed arithmetic tail whose absolute value is at most
1/N, once N is sufficiently large. The common-window condition is kept
explicit here, so the theorem does not hide its range hypothesis. -/
theorem highBand_all_columns_harmonic_eq_product_fibers_error_le_inv :
    ∃ N₀ : ℝ, 1 ≤ N₀ ∧
      ∀ N Y J : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) → 1 ≤ Y → Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        3 / 2 ≤ H →
        (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H < (N : ℝ) →
      ∃ error : ℝ,
        (∑ a ∈ Finset.Icc 1 Y,
          ∑ j ∈ Finset.range J,
            highBandColumnBandHarmonicSum N a H j) =
          (∑ j ∈ Finset.range J,
            ∑ m ∈ highBandFactorizationCalls
                N Y (9 * (Real.log (N : ℝ)) ^ 2) H,
              ∑ p ∈ (Finset.Icc 1 Y ×ˢ
                  Finset.Icc 1
                    (⌊(N : ℝ) +
                      (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H⌋₊ + 1)).filter
                    (fun p : ℕ × ℕ => p.1 * p.2 = m),
                (if |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
                    (p.1 : ℝ) *
                      (9 * (Real.log (N : ℝ)) ^ 2) /
                      (H * (2 : ℝ) ^ (j + 1)) then
                  highBandPairKernelContribution
                    (N : ℝ) (H * (2 : ℝ) ^ (j + 1)) p else 0)) +
          error ∧ |error| ≤ 1 / (N : ℝ) := by
  obtain ⟨N₀, hN₀, htail⟩ :=
    highBand_all_columns_arithmetic_tail_abs_le_inv
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y J H hN hY1 hY hH hHpoisson hwindow
  have htailBound := htail N Y J H hN hY1 hY hH
  have hdecomp :=
    highBand_all_columns_harmonic_eq_product_fibers_add_arithmetic_tails
      N Y J (9 * (Real.log (N : ℝ)) ^ 2) H
      (by positivity) hHpoisson hwindow
  refine ⟨
      ∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 Y,
          highBandColumnBandArithmeticTail
            N a (9 * (Real.log (N : ℝ)) ^ 2) H j,
      hdecomp, htailBound⟩


/-- Every integer in the common high-band product window is positive
and below 2N once the window radius is smaller than N. This turns
per-input cost estimates in terms of m into uniform estimates over the
once-per-product call set. -/
theorem highBand_factorization_call_mem_interval
    (N Y : ℕ) (U H : ℝ) {m : ℕ}
    (hm : m ∈ highBandFactorizationCalls N Y U H)
    (hL : (Y : ℝ) * U / H < (N : ℝ)) :
    0 < m ∧ m < 2 * N := by
  change m ∈ window (N : ℝ) ((Y : ℝ) * U / H) at hm
  have hnear := mem_window hm
  have hbounds := abs_lt.mp hnear
  have hNpos : 0 < (N : ℝ) :=
    lt_trans (lt_of_le_of_lt (abs_nonneg ((N : ℝ) - (m : ℝ))) hnear) hL
  have hmLower :
      (N : ℝ) - (Y : ℝ) * U / H < (m : ℝ) := by
    linarith
  have hmUpper :
      (m : ℝ) < (N : ℝ) + (Y : ℝ) * U / H := by
    linarith
  have hmPosReal : 0 < (m : ℝ) := by
    linarith
  have hmPos : 0 < m := by
    exact_mod_cast hmPosReal
  have hmLtReal : (m : ℝ) < 2 * (N : ℝ) := by
    linarith
  have hmLt : m < 2 * N := by
    exact_mod_cast hmLtReal
  exact ⟨hmPos, hmLt⟩

/-- Mathlib's exact divisor-count product formula, specialized to an input
of the common high-band factorization window. -/
theorem highBand_factorization_call_tau_eq_prime_product
    (N Y : ℕ) (U H : ℝ) {m : ℕ}
    (hm : m ∈ highBandFactorizationCalls N Y U H)
    (hL : (Y : ℝ) * U / H < (N : ℝ)) :
    ((m.divisors).card : ℝ) =
      ((m.primeFactors.prod (fun p => m.factorization p + 1) : ℕ) : ℝ) := by
  have hmpos := (highBand_factorization_call_mem_interval N Y U H hm hL).1
  exact_mod_cast (Nat.card_divisors (Nat.ne_of_gt hmpos))

/-- The elementary exponent bound used on large prime factors. -/
private theorem highBand_nat_succ_le_two_pow (e : ℕ) : e + 1 ≤ 2 ^ e := by
  induction e with
  | zero => norm_num
  | succ e ih =>
      calc
        e + 1 + 1 ≤ 2 * (e + 1) := by omega
        _ ≤ 2 * 2 ^ e := Nat.mul_le_mul_left 2 ih
        _ = 2 ^ (e + 1) := by
          rw [pow_succ]
          ring

/-- For a fixed prime, the divisor factor e+1 is bounded by
(2^ε/(2^ε-1)) p^(εe). This follows by summing the geometric progression
1 + p^ε + ... + (p^ε)^e. -/
private theorem highBand_divisor_factor_geometric_bound
    (p e : ℕ) (hp : p.Prime) (ε : ℝ) (hε : 0 < ε) :
    (e : ℝ) + 1 ≤
      ((2 : ℝ) ^ ε / ((2 : ℝ) ^ ε - 1)) *
        (p : ℝ) ^ (ε * (e : ℝ)) := by
  let r : ℝ := (p : ℝ) ^ ε
  let r0 : ℝ := (2 : ℝ) ^ ε
  have hp2 : (2 : ℝ) ≤ (p : ℝ) := by
    exact_mod_cast hp.two_le
  have hr0 : 1 < r0 := Real.one_lt_rpow (by norm_num) hε
  have hr : r0 ≤ r :=
    Real.rpow_le_rpow (by norm_num) hp2 hε.le
  have hr1 : 1 < r := lt_of_lt_of_le hr0 hr
  have hrden : 0 < r - 1 := by linarith
  have hr0den : 0 < r0 - 1 := by linarith
  have hratio : r / (r - 1) ≤ r0 / (r0 - 1) := by
    apply (div_le_div_iff₀ hrden hr0den).2
    nlinarith
  have hsum :
      (e : ℝ) + 1 ≤ ∑ i ∈ Finset.range (e + 1), r ^ i := by
    calc
      (e : ℝ) + 1 =
          ∑ _i ∈ Finset.range (e + 1), (1 : ℝ) := by simp
      _ ≤ ∑ i ∈ Finset.range (e + 1), r ^ i := by
        apply Finset.sum_le_sum
        intro i hi
        exact one_le_pow₀ hr1.le
  have hgeom :
      (∑ i ∈ Finset.range (e + 1), r ^ i) =
        (r ^ (e + 1) - 1) / (r - 1) :=
    geom_sum_eq (ne_of_gt hr1) (e + 1)
  have hpow :
      r ^ e = (p : ℝ) ^ (ε * (e : ℝ)) := by
    dsimp [r]
    exact (Real.rpow_mul_natCast (by positivity : (0 : ℝ) ≤ (p : ℝ)) ε e).symm
  calc
    (e : ℝ) + 1 ≤ ∑ i ∈ Finset.range (e + 1), r ^ i := hsum
    _ = (r ^ (e + 1) - 1) / (r - 1) := hgeom
    _ ≤ r ^ (e + 1) / (r - 1) := by
      apply div_le_div_of_nonneg_right _ hrden.le
      nlinarith [pow_pos (lt_trans zero_lt_one hr1) e.succ]
    _ = (r / (r - 1)) * r ^ e := by
      rw [pow_succ]
      field_simp [ne_of_gt hrden]
    _ ≤ (r0 / (r0 - 1)) * r ^ e :=
      mul_le_mul_of_nonneg_right hratio
        (pow_nonneg (le_of_lt (lt_trans zero_lt_one hr1)) e)
    _ = ((2 : ℝ) ^ ε / ((2 : ℝ) ^ ε - 1)) *
        (p : ℝ) ^ (ε * (e : ℝ)) := by
      simpa [r0] using congrArg (fun z : ℝ => (r0 / (r0 - 1)) * z) hpow

/-- Once p^ε ≥ 2, the elementary estimate e+1 ≤ 2^e gives
e+1 ≤ p^(εe), with no multiplicative constant. -/
private theorem highBand_divisor_factor_large_bound
    (p e P : ℕ) (ε : ℝ) (hε : 0 < ε)
    (hP : 2 ≤ (P : ℝ) ^ ε) (hPp : P ≤ p) :
    (e : ℝ) + 1 ≤ (p : ℝ) ^ (ε * (e : ℝ)) := by
  have hPpReal : (P : ℝ) ≤ (p : ℝ) := by exact_mod_cast hPp
  have hpBase :
      2 ≤ (p : ℝ) ^ ε :=
    le_trans hP (Real.rpow_le_rpow (by positivity) hPpReal hε.le)
  have hnat : (e : ℝ) + 1 ≤ (2 : ℝ) ^ e := by
    exact_mod_cast highBand_nat_succ_le_two_pow e
  have hpow :
      (2 : ℝ) ^ e ≤ ((p : ℝ) ^ ε) ^ e :=
    pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 2) hpBase e
  calc
    (e : ℝ) + 1 ≤ (2 : ℝ) ^ e := hnat
    _ ≤ ((p : ℝ) ^ ε) ^ e := hpow
    _ = (p : ℝ) ^ (ε * (e : ℝ)) :=
      (Real.rpow_mul_natCast (by positivity : (0 : ℝ) ≤ (p : ℝ)) ε e).symm

/-- The divisor function has the standard subpower envelope. The cutoff P
separates the finitely many small primes, whose geometric-series constants
are absorbed into K^P, from large primes where e+1 ≤ 2^e ≤ p^(εe). -/
theorem highBand_divisor_card_le_rpow_of_cutoff
    (n P : ℕ) (ε : ℝ) (hn : n ≠ 0) (hε : 0 < ε)
    (hPbound : 2 ≤ (P : ℝ) ^ ε) :
    ((n.divisors).card : ℝ) ≤
      ((2 : ℝ) ^ ε / ((2 : ℝ) ^ ε - 1)) ^ P * (n : ℝ) ^ ε := by
  let K : ℝ := (2 : ℝ) ^ ε / ((2 : ℝ) ^ ε - 1)
  let S : Finset ℕ := n.primeFactors.filter (fun p => p < P)
  have htwoPow : 1 < (2 : ℝ) ^ ε :=
    Real.one_lt_rpow (by norm_num) hε
  have hKpos : 0 < K := by
    dsimp [K]
    exact div_pos (Real.rpow_pos_of_pos (by norm_num) ε)
      (sub_pos.mpr htwoPow)
  have hKge1 : 1 ≤ K := by
    dsimp [K]
    rw [le_div_iff₀ (sub_pos.mpr htwoPow)]
    nlinarith
  have hSsubset : S ⊆ n.primeFactors := by
    intro p hp
    exact (Finset.mem_filter.mp hp).1
  have hSsubRange : S ⊆ Finset.range P := by
    intro p hp
    exact Finset.mem_range.mpr (Finset.mem_filter.mp hp).2
  have hScard : S.card ≤ P := by
    calc
      S.card ≤ (Finset.range P).card := Finset.card_le_card hSsubRange
      _ = P := by simp
  have hlocal :
      ∀ p ∈ n.primeFactors,
        ((n.factorization p + 1 : ℕ) : ℝ) ≤
          (if p ∈ S then K else 1) *
            (p : ℝ) ^ (ε * (n.factorization p : ℝ)) := by
    intro p hp
    have hpPrime : p.Prime := Nat.prime_of_mem_primeFactors hp
    by_cases hps : p ∈ S
    · have hplt : p < P := (Finset.mem_filter.mp hps).2
      have hsmall :=
        highBand_divisor_factor_geometric_bound
          p (n.factorization p) hpPrime ε hε
      simpa [hps, K, Nat.cast_add] using hsmall
    · have hpnot : ¬ p < P := by
        intro h
        exact hps (Finset.mem_filter.mpr ⟨hp, h⟩)
      have hpge : P ≤ p := Nat.le_of_not_gt hpnot
      have hlarge :=
        highBand_divisor_factor_large_bound
          p (n.factorization p) P ε hε hPbound hpge
      simpa [hps, Nat.cast_add] using hlarge
  have hweight :
      (∏ p ∈ n.primeFactors, (if p ∈ S then K else 1)) = K ^ S.card := by
    calc
      (∏ p ∈ n.primeFactors, (if p ∈ S then K else 1))
          = ∏ p ∈ n.primeFactors ∩ S, K := by
              rw [Finset.prod_ite_mem]
      _ = ∏ p ∈ S, K := by
            rw [Finset.inter_eq_right.mpr hSsubset]
      _ = K ^ S.card := by simp
  have hweightLe : K ^ S.card ≤ K ^ P := by
    have hrest : 1 ≤ K ^ (P - S.card) := one_le_pow₀ hKge1
    calc
      K ^ S.card = K ^ S.card * 1 := by ring
      _ ≤ K ^ S.card * K ^ (P - S.card) :=
        mul_le_mul_of_nonneg_left hrest (by positivity)
      _ = K ^ P := by rw [← pow_add, Nat.add_sub_of_le hScard]
  have hprimeProduct :
      (∏ p ∈ n.primeFactors, (p : ℝ) ^ (n.factorization p)) =
        (n : ℝ) := by
    exact_mod_cast (Nat.prod_primeFactors_pow_factorization hn).symm
  have hpowerProduct :
      (∏ p ∈ n.primeFactors,
        (p : ℝ) ^ (ε * (n.factorization p : ℝ))) =
          (n : ℝ) ^ ε := by
    calc
      (∏ p ∈ n.primeFactors,
          (p : ℝ) ^ (ε * (n.factorization p : ℝ)))
          = ∏ p ∈ n.primeFactors,
              ((p : ℝ) ^ (n.factorization p : ℝ)) ^ ε := by
                apply Finset.prod_congr rfl
                intro p hp
                rw [show ε * (n.factorization p : ℝ) =
                    (n.factorization p : ℝ) * ε by ring]
                exact Real.rpow_mul (Nat.cast_nonneg p)
                  (n.factorization p : ℝ) ε
      _ = (∏ p ∈ n.primeFactors,
            (p : ℝ) ^ (n.factorization p)) ^ ε := by
              simpa only [Real.rpow_natCast] using
                (Real.finsetProd_rpow n.primeFactors
                  (fun p => (p : ℝ) ^ (n.factorization p : ℝ))
                  (by
                    intro p hp
                    positivity)
                  ε)
      _ = (n : ℝ) ^ ε := by rw [hprimeProduct]
  have hdivisorFormula :
      ((n.divisors).card : ℝ) =
        ∏ p ∈ n.primeFactors, ((n.factorization p + 1 : ℕ) : ℝ) := by
    exact_mod_cast (Nat.card_divisors hn)
  have hproductBound :
      (∏ p ∈ n.primeFactors, ((n.factorization p + 1 : ℕ) : ℝ)) ≤
        (∏ p ∈ n.primeFactors, (if p ∈ S then K else 1)) *
          (∏ p ∈ n.primeFactors,
            (p : ℝ) ^ (ε * (n.factorization p : ℝ))) := by
    calc
      (∏ p ∈ n.primeFactors, ((n.factorization p + 1 : ℕ) : ℝ))
          ≤ ∏ p ∈ n.primeFactors,
              ((if p ∈ S then K else 1) *
                (p : ℝ) ^ (ε * (n.factorization p : ℝ))) := by
                apply Finset.prod_le_prod₀
                · intro p hp
                  positivity
                · exact hlocal
      _ = (∏ p ∈ n.primeFactors, (if p ∈ S then K else 1)) *
            (∏ p ∈ n.primeFactors,
              (p : ℝ) ^ (ε * (n.factorization p : ℝ))) := by
                rw [Finset.prod_mul_distrib]
  change ((n.divisors).card : ℝ) ≤
    K ^ P * (n : ℝ) ^ ε
  calc
    ((n.divisors).card : ℝ)
        = ∏ p ∈ n.primeFactors, ((n.factorization p + 1 : ℕ) : ℝ) :=
          hdivisorFormula
    _ ≤ (∏ p ∈ n.primeFactors, (if p ∈ S then K else 1)) *
          (∏ p ∈ n.primeFactors,
            (p : ℝ) ^ (ε * (n.factorization p : ℝ))) :=
          hproductBound
    _ = K ^ S.card * (n : ℝ) ^ ε := by
          rw [hweight, hpowerProduct]
    _ ≤ K ^ P * (n : ℝ) ^ ε :=
          mul_le_mul_of_nonneg_right hweightLe (by positivity)

/-- The divisor function has a uniform C_ε n^ε bound for every positive
epsilon. The constant is explicit in terms of a cutoff P with P^ε ≥ 2. -/
theorem highBand_divisor_card_rpow_envelope (ε : ℝ) (hε : 0 < ε) :
    ∃ C : ℝ, 0 ≤ C ∧
      ∀ n : ℕ, n ≠ 0 →
        ((n.divisors).card : ℝ) ≤ C * (n : ℝ) ^ ε := by
  have hlarge :
      ∀ᶠ x : ℝ in Filter.atTop, 2 ≤ x ^ ε :=
    (tendsto_rpow_atTop hε).eventually_ge_atTop 2
  obtain ⟨B, hB⟩ := Filter.eventually_atTop.1 hlarge
  obtain ⟨Q, hQ⟩ := exists_nat_gt B
  let P : ℕ := max 2 Q
  have hBP : B ≤ (P : ℝ) := by
    calc
      B ≤ (Q : ℝ) := le_of_lt hQ
      _ ≤ (P : ℝ) := by
        exact_mod_cast (le_max_right 2 Q)
  have hPbound : 2 ≤ (P : ℝ) ^ ε := hB (P : ℝ) hBP
  let C : ℝ := ((2 : ℝ) ^ ε / ((2 : ℝ) ^ ε - 1)) ^ P
  have htwoPow : 1 < (2 : ℝ) ^ ε :=
    Real.one_lt_rpow (by norm_num) hε
  have hbasePos :
      0 < (2 : ℝ) ^ ε / ((2 : ℝ) ^ ε - 1) :=
    div_pos (Real.rpow_pos_of_pos (by norm_num) ε)
      (sub_pos.mpr htwoPow)
  have hCnonneg : 0 ≤ C := by
    dsimp [C]
    exact (pow_pos hbasePos P).le
  refine ⟨C, hCnonneg, ?_⟩
  intro n hn
  simpa [C] using
    highBand_divisor_card_le_rpow_of_cutoff n P ε hn hε hPbound

/-- A pointwise subpower cost bound in the input integer becomes a uniform
bound on the common product window, since every requested m is below 2N. -/
theorem highBand_factorization_call_rpow_envelope
    (N Y : ℕ) (U H ε C : ℝ) (f : ℕ → ℝ)
    (hε : 0 ≤ ε) (hC : 0 ≤ C)
    (hL : (Y : ℝ) * U / H < (N : ℝ))
    (hf : ∀ m : ℕ, 0 < m → f m ≤ C * (m : ℝ) ^ ε) :
    ∀ m ∈ highBandFactorizationCalls N Y U H,
      f m ≤ C * (2 * (N : ℝ)) ^ ε := by
  intro m hm
  obtain ⟨hmpos, hmLt⟩ :=
    highBand_factorization_call_mem_interval N Y U H hm hL
  have hmBound : (m : ℝ) ≤ 2 * (N : ℝ) := by
    exact_mod_cast (Nat.le_of_lt hmLt)
  have hpow :
      (m : ℝ) ^ ε ≤ (2 * (N : ℝ)) ^ ε :=
    Real.rpow_le_rpow (Nat.cast_nonneg m) hmBound hε
  exact (hf m hmpos).trans (mul_le_mul_of_nonneg_left hpow hC)

/-- Exact divisor-enumeration work ledger for the common high-band window.
The factorization request set is charged once per product, and the total
number of returned eligible divisor pairs is the sum of the restricted
divisor counts dYX over those same requests. If every fiber has at most
D pairs, the complete pair-enumeration count is at most D times the number
of distinct factorization requests. -/
theorem highBand_factorization_pair_card_le_divisor_bound
    (N Y : ℕ) (U H D : ℝ)
    (hD : ∀ m ∈ highBandFactorizationCalls N Y U H,
      (dYX Y (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1) m : ℝ) ≤ D) :
    ((highBandFactorizationPairSet N Y U H).card : ℝ) ≤
      ((highBandFactorizationCalls N Y U H).card : ℝ) * D := by
  rw [highBandFactorizationPairSet_card_eq_sum_dYX]
  push_cast
  calc
    (∑ m ∈ highBandFactorizationCalls N Y U H,
        (dYX Y (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1) m : ℝ))
        ≤ ∑ _m ∈ highBandFactorizationCalls N Y U H, D := by
          apply Finset.sum_le_sum
          intro m hm
          exact hD m hm
    _ = ((highBandFactorizationCalls N Y U H).card : ℝ) * D := by
      rw [Finset.sum_const, nsmul_eq_mul]

/-- The total high-band pair enumeration is bounded by the sum of
ordinary divisor counts over the once-per-product factorization window.
This removes the artificial uniform D parameter from the exact combinatorial
ledger; only the analytic estimate for tau(m) remains. -/
theorem highBand_factorization_pair_card_le_sum_divisor_counts
    (N Y : ℕ) (U H : ℝ) :
    (highBandFactorizationPairSet N Y U H).card ≤
      ∑ m ∈ highBandFactorizationCalls N Y U H, (m.divisors).card := by
  rw [highBandFactorizationPairSet_card_eq_sum_dYX]
  apply Finset.sum_le_sum
  intro m hm
  exact dYX_le_divisor_card Y
    (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1) m

/-- Real-valued form of the exact sum-of-divisor-counts enumeration bound. -/
theorem highBand_factorization_pair_card_le_sum_divisor_counts_real
    (N Y : ℕ) (U H : ℝ) :
    ((highBandFactorizationPairSet N Y U H).card : ℝ) ≤
      ∑ m ∈ highBandFactorizationCalls N Y U H, ((m.divisors).card : ℝ) := by
  exact_mod_cast highBand_factorization_pair_card_le_sum_divisor_counts N Y U H

/-- Operation-count model for the high-band product-window routine.
Each distinct product in the common window is factored once. Its restricted
divisor pairs are enumerated once, and each such pair is tested against the
finite family of J active dyadic bands. -/
noncomputable def highBandFactorizationWork
    (N Y J : ℕ) (U H : ℝ) (factorCost : ℕ → ℝ) : ℝ :=
  (∑ m ∈ highBandFactorizationCalls N Y U H, factorCost m) +
    ((J : ℝ) + 1) *
      ((highBandFactorizationPairSet N Y U H).card : ℝ)

/-- The full operation count can be bounded directly by actual factorization
costs plus the exact sum of divisor counts, without choosing a uniform
maximum divisor bound. -/
theorem highBand_factorization_work_le_sum_divisor_counts
    (N Y J : ℕ) (U H : ℝ) (factorCost : ℕ → ℝ) :
    highBandFactorizationWork N Y J U H factorCost ≤
      (∑ m ∈ highBandFactorizationCalls N Y U H, factorCost m) +
        ((J : ℝ) + 1) *
          (∑ m ∈ highBandFactorizationCalls N Y U H,
            ((m.divisors).card : ℝ)) := by
  have hpair :=
    highBand_factorization_pair_card_le_sum_divisor_counts_real N Y U H
  have hJ : 0 ≤ (J : ℝ) + 1 := by positivity
  unfold highBandFactorizationWork
  exact add_le_add_right
    (mul_le_mul_of_nonneg_left hpair hJ) _


/-- Charge each product once for its factorization, full divisor
enumeration, and all subsequent band-membership tests. This is the
output-sensitive per-product cost that a deterministic factorization
routine must actually provide. -/
theorem highBand_factorization_work_le_sum_package_cost
    (N Y J : ℕ) (U H : ℝ) (factorCost : ℕ → ℝ) :
    highBandFactorizationWork N Y J U H factorCost ≤
      ∑ m ∈ highBandFactorizationCalls N Y U H,
        (factorCost m +
          ((J : ℝ) + 1) * ((m.divisors).card : ℝ)) := by
  have hpair :=
    highBand_factorization_pair_card_le_sum_divisor_counts_real N Y U H
  have hJ : 0 ≤ (J : ℝ) + 1 := by positivity
  unfold highBandFactorizationWork
  calc
    (∑ m ∈ highBandFactorizationCalls N Y U H, factorCost m) +
        ((J : ℝ) + 1) *
          ((highBandFactorizationPairSet N Y U H).card : ℝ)
        ≤ (∑ m ∈ highBandFactorizationCalls N Y U H, factorCost m) +
            ((J : ℝ) + 1) *
              (∑ m ∈ highBandFactorizationCalls N Y U H,
                ((m.divisors).card : ℝ)) :=
          add_le_add (le_refl _) (mul_le_mul_of_nonneg_left hpair hJ)
    _ = ∑ m ∈ highBandFactorizationCalls N Y U H,
          (factorCost m +
            ((J : ℝ) + 1) * ((m.divisors).card : ℝ)) := by
          rw [Finset.sum_add_distrib, Finset.mul_sum]

/-- If one product's complete factorization-and-enumeration package costs
at most G, the total high-band product-window work is at most G times the
number of distinct products. This absorbs the divisor-count output size
into the cost of the output-sensitive package instead of treating it as a
separate analytic hypothesis. -/
theorem highBand_factorization_work_le_package_bound
    (N Y J : ℕ) (U H G : ℝ) (factorCost : ℕ → ℝ)
    (hG : ∀ m ∈ highBandFactorizationCalls N Y U H,
      factorCost m +
        ((J : ℝ) + 1) * ((m.divisors).card : ℝ) ≤ G) :
    highBandFactorizationWork N Y J U H factorCost ≤
      ((highBandFactorizationCalls N Y U H).card : ℝ) * G := by
  calc
    highBandFactorizationWork N Y J U H factorCost
        ≤ ∑ m ∈ highBandFactorizationCalls N Y U H,
            (factorCost m +
              ((J : ℝ) + 1) * ((m.divisors).card : ℝ)) :=
          highBand_factorization_work_le_sum_package_cost
            N Y J U H factorCost
    _ ≤ ∑ _m ∈ highBandFactorizationCalls N Y U H, G := by
          apply Finset.sum_le_sum
          intro m hm
          exact hG m hm
    _ = ((highBandFactorizationCalls N Y U H).card : ℝ) * G := by
          rw [Finset.sum_const, nsmul_eq_mul]

/-- Balanced-scale work bound for an output-sensitive product routine.
All factorization, divisor output, and band filtering for one product are
charged to one package cost G. The only per-input analytic/algorithmic
hypothesis is a uniform bound on that complete package. -/
theorem highBand_factorization_work_le_balanced_package_bound
    (N Y J : ℕ) (H G : ℝ) (factorCost : ℕ → ℝ)
    (hN : 2 ≤ N) (hY : Y ^ 30 ≤ N ^ 11)
    (hH : (N : ℝ) ^ (1 / 15 : ℝ) ≤ H)
    (hGnonneg : 0 ≤ G)
    (hG : ∀ m ∈ highBandFactorizationCalls
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H,
      factorCost m +
        ((J : ℝ) + 1) * ((m.divisors).card : ℝ) ≤ G) :
    highBandFactorizationWork N Y J (9 * (Real.log (N : ℝ)) ^ 2)
        H factorCost ≤
      (N : ℝ) ^ (3 / 10 : ℝ) *
        (18 * (Real.log (N : ℝ)) ^ 2 + 1) * G := by
  calc
    highBandFactorizationWork N Y J (9 * (Real.log (N : ℝ)) ^ 2)
        H factorCost
        ≤ ((highBandFactorizationCalls
              N Y (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) * G :=
          highBand_factorization_work_le_package_bound
            N Y J (9 * (Real.log (N : ℝ)) ^ 2) H G factorCost hG
    _ ≤ (N : ℝ) ^ (3 / 10 : ℝ) *
          (18 * (Real.log (N : ℝ)) ^ 2 + 1) * G := by
          exact mul_le_mul_of_nonneg_right
            (highBand_factorization_calls_le_balanced N Y H hN hY hH)
            hGnonneg

/-- Pointwise m^epsilon control of the complete per-product package gives
the required balanced N^(3/10+epsilon) high-band work. This is the
output-sensitive formulation: it does not require a separate tau(m)
bound, because enumerating tau(m) divisors is included in package cost. -/
theorem highBand_factorization_work_le_balanced_log_count_of_package_rpow_envelope
    (N Y : ℕ) (H ε C : ℝ) (factorCost : ℕ → ℝ)
    (hN : 2 ≤ N) (hY : Y ^ 30 ≤ N ^ 11)
    (hH : (N : ℝ) ^ (1 / 15 : ℝ) ≤ H)
    (hwindow :
      (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H < (N : ℝ))
    (hε : 0 ≤ ε) (hC : 0 ≤ C)
    (hPackage : ∀ m : ℕ, 0 < m →
      factorCost m +
        (((Nat.clog 2 N) : ℝ) + 1) *
          ((m.divisors).card : ℝ) ≤ C * (m : ℝ) ^ ε) :
    highBandFactorizationWork N Y ((Nat.clog 2 N))
        (9 * (Real.log (N : ℝ)) ^ 2) H factorCost ≤
      (N : ℝ) ^ (3 / 10 : ℝ) *
        (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
          (C * (2 * (N : ℝ)) ^ ε) := by
  let G : ℝ := C * (2 * (N : ℝ)) ^ ε
  have hGnonneg : 0 ≤ G := by
    dsimp [G]
    positivity
  have hG :
      ∀ m ∈ highBandFactorizationCalls
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H,
        factorCost m +
          (((Nat.clog 2 N) : ℝ) + 1) *
            ((m.divisors).card : ℝ) ≤ G := by
    simpa [G] using
      (highBand_factorization_call_rpow_envelope
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H ε C
        (fun m => factorCost m +
          (((Nat.clog 2 N) : ℝ) + 1) *
            ((m.divisors).card : ℝ))
        hε hC hwindow hPackage)
  have hwork :=
    highBand_factorization_work_le_balanced_package_bound
      N Y ((Nat.clog 2 N)) H G factorCost
      hN hY hH hGnonneg hG
  simpa [G] using hwork

/-- At the balanced parameters, once-per-product factorization requests
and divisor-pair enumeration are separate multiplicative charges. The
factorization-call count contributes N^(3/10) polylog(N); the remaining
factor D is the maximal number of eligible divisors enumerated per product.
Taking D=N^o(1), as supplied by the divisor-bound / factoring primitive,
gives the intended N^(3/10+o(1)) total. -/
theorem highBand_factorization_pair_card_le_balanced
    (N Y : ℕ) (H D : ℝ)
    (hN : 2 ≤ N) (hY : Y ^ 30 ≤ N ^ 11)
    (hH : (N : ℝ) ^ (1 / 15 : ℝ) ≤ H)
    (hDnonneg : 0 ≤ D)
    (hD : ∀ m ∈ highBandFactorizationCalls
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H,
      (dYX Y
        (⌊(N : ℝ) + (Y : ℝ) *
          (9 * (Real.log (N : ℝ)) ^ 2) / H⌋₊ + 1) m : ℝ) ≤ D) :
    ((highBandFactorizationPairSet
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) ≤
      (N : ℝ) ^ (3 / 10 : ℝ) *
        (18 * (Real.log (N : ℝ)) ^ 2 + 1) * D := by
  calc
    ((highBandFactorizationPairSet
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ)
        ≤ ((highBandFactorizationCalls
              N Y (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) * D :=
          highBand_factorization_pair_card_le_divisor_bound
            N Y (9 * (Real.log (N : ℝ)) ^ 2) H D hD
    _ ≤ ((N : ℝ) ^ (3 / 10 : ℝ) *
          (18 * (Real.log (N : ℝ)) ^ 2 + 1)) * D := by
          exact mul_le_mul_of_nonneg_right
            (highBand_factorization_calls_le_balanced N Y H hN hY hH)
            hDnonneg


/-- Choose the number of high dyadic bands by the natural
base-two ceiling logarithm. -/
noncomputable def highBandFiniteBandCount (N : ℕ) : ℕ := Nat.clog 2 N

/-- The first J dyadic scales with J=clog₂ N cover every harmonic
frequency h≤N, provided H≥1. -/
theorem highBand_finite_band_count_covers
    (N M : ℕ) (H : ℝ) (hMN : M ≤ N) (hH : 1 ≤ H) :
    (M : ℝ) ≤ H * (2 : ℝ) ^ highBandFiniteBandCount N := by
  have hpowNat : N ≤ 2 ^ highBandFiniteBandCount N := by
    exact Nat.le_pow_clog Nat.one_lt_two N
  have hpow : (N : ℝ) ≤ (2 : ℝ) ^ highBandFiniteBandCount N := by
    exact_mod_cast hpowNat
  have hM : (M : ℝ) ≤ (N : ℝ) := by exact_mod_cast hMN
  have hbase : 0 ≤ (2 : ℝ) ^ highBandFiniteBandCount N := by positivity
  calc
    (M : ℝ) ≤ (N : ℝ) := hM
    _ ≤ (2 : ℝ) ^ highBandFiniteBandCount N := hpow
    _ ≤ H * (2 : ℝ) ^ highBandFiniteBandCount N := by
      nlinarith [mul_nonneg (sub_nonneg.mpr hH) hbase]

/-- At the balanced frequency scale, H≥N^(1/15)≥1, so
J=clog₂ N covers every positive harmonic h≤N. -/
theorem highBand_finite_band_count_covers_balanced
    (N M : ℕ) (H : ℝ) (hN : 2 ≤ N) (hMN : M ≤ N)
    (hH : (N : ℝ) ^ (1 / 15 : ℝ) ≤ H) :
    (M : ℝ) ≤ H * (2 : ℝ) ^ highBandFiniteBandCount N := by
  have hNreal : 1 ≤ (N : ℝ) := by exact_mod_cast (show 1 ≤ N by omega)
  have hH1 : 1 ≤ H :=
    (Real.one_le_rpow hNreal (by norm_num : 0 ≤ (1 / 15 : ℝ))).trans hH
  exact highBand_finite_band_count_covers N M H hMN hH1

/-- The ceiling-log band count is at most one more than the floor-log
count. -/
theorem highBand_finite_band_count_le_nat_log (N : ℕ) :
    highBandFiniteBandCount N ≤ Nat.log 2 N + 1 := by
  unfold highBandFiniteBandCount
  apply Nat.clog_le_of_le_pow
  have h := Nat.lt_pow_succ_log_self Nat.one_lt_two N
  exact Nat.le_of_lt (by simpa [Nat.succ_eq_add_one] using h)

/-- The number of high bands is logarithmic in the harmonic cutoff. -/
theorem highBand_finite_band_count_le_logb (N : ℕ) :
    (highBandFiniteBandCount N : ℝ) ≤ Real.logb 2 (N : ℝ) + 1 := by
  calc
    (highBandFiniteBandCount N : ℝ) ≤ (Nat.log 2 N : ℝ) + 1 := by
      exact_mod_cast highBand_finite_band_count_le_nat_log N
    _ ≤ Real.logb 2 (N : ℝ) + 1 := by
      have hlog : (Nat.log 2 N : ℝ) ≤ Real.logb (2 : ℝ) (N : ℝ) := by
        exact_mod_cast (Real.natLog_le_logb N 2)
      linarith

/-- For N≥2, J=clog₂ N obeys the explicit polylogarithmic envelope
J+1 ≤ (3/log 2) log N. -/
theorem highBand_finite_band_count_add_one_le_log
    (N : ℕ) (hN : 2 ≤ N) :
    (highBandFiniteBandCount N : ℝ) + 1 ≤
      (3 / Real.log 2) * Real.log (N : ℝ) := by
  have hc := highBand_finite_band_count_le_logb N
  rw [← Real.log_div_log] at hc
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlogN : Real.log 2 ≤ Real.log (N : ℝ) :=
    Real.log_le_log (by norm_num) (by exact_mod_cast hN)
  have hratio : 1 ≤ Real.log (N : ℝ) / Real.log 2 :=
    (le_div_iff₀ hlog2).2 (by simpa using hlogN)
  have hcount :
      (highBandFiniteBandCount N : ℝ) + 1 ≤
        Real.log (N : ℝ) / Real.log 2 + 2 := by
    linarith
  have htwice : 2 ≤ 2 * Real.log (N : ℝ) / Real.log 2 := by
    rw [le_div_iff₀ hlog2]
    nlinarith
  calc
    (highBandFiniteBandCount N : ℝ) + 1
        ≤ Real.log (N : ℝ) / Real.log 2 + 2 := hcount
    _ ≤ Real.log (N : ℝ) / Real.log 2 +
        2 * Real.log (N : ℝ) / Real.log 2 := by
          exact add_le_add_right htwice (Real.log (N : ℝ) / Real.log 2)
    _ = (3 / Real.log 2) * Real.log (N : ℝ) := by ring

/-- Uniform per-product factoring and divisor-fiber bounds imply the exact
finite work estimate. The factorization term is summed once over distinct
products; the pair term is multiplied by J+1 for one enumeration plus J
band-membership tests. -/
theorem highBand_factorization_work_le
    (N Y J : ℕ) (U H F D : ℝ) (factorCost : ℕ → ℝ)
    (hF : ∀ m ∈ highBandFactorizationCalls N Y U H, factorCost m ≤ F)
    (hD : ∀ m ∈ highBandFactorizationCalls N Y U H,
      (dYX Y (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1) m : ℝ) ≤ D) :
    highBandFactorizationWork N Y J U H factorCost ≤
      ((highBandFactorizationCalls N Y U H).card : ℝ) *
        (F + ((J : ℝ) + 1) * D) := by
  have hfactor :
      (∑ m ∈ highBandFactorizationCalls N Y U H, factorCost m) ≤
        ((highBandFactorizationCalls N Y U H).card : ℝ) * F := by
    calc
      (∑ m ∈ highBandFactorizationCalls N Y U H, factorCost m)
          ≤ ∑ _m ∈ highBandFactorizationCalls N Y U H, F := by
            apply Finset.sum_le_sum
            intro m hm
            exact hF m hm
      _ = ((highBandFactorizationCalls N Y U H).card : ℝ) * F := by
            rw [Finset.sum_const, nsmul_eq_mul]
  have hpair := highBand_factorization_pair_card_le_divisor_bound
    N Y U H D hD
  have hJ : 0 ≤ (J : ℝ) + 1 := by positivity
  unfold highBandFactorizationWork
  calc
    (∑ m ∈ highBandFactorizationCalls N Y U H, factorCost m) +
        ((J : ℝ) + 1) *
          ((highBandFactorizationPairSet N Y U H).card : ℝ)
        ≤ ((highBandFactorizationCalls N Y U H).card : ℝ) * F +
            ((J : ℝ) + 1) *
              (((highBandFactorizationCalls N Y U H).card : ℝ) * D) :=
          add_le_add hfactor (mul_le_mul_of_nonneg_left hpair hJ)
    _ = ((highBandFactorizationCalls N Y U H).card : ℝ) *
          (F + ((J : ℝ) + 1) * D) := by ring

/-- Balanced-scale operation count for the high-band routine. It exposes
the two genuinely subpolynomial inputs separately: F bounds one
factorization, while D bounds one restricted divisor fiber. No polylog
claim is made for either primitive. -/
theorem highBand_factorization_work_le_balanced
    (N Y J : ℕ) (H F D : ℝ) (factorCost : ℕ → ℝ)
    (hN : 2 ≤ N) (hY : Y ^ 30 ≤ N ^ 11)
    (hH : (N : ℝ) ^ (1 / 15 : ℝ) ≤ H)
    (hFnonneg : 0 ≤ F)
    (hF : ∀ m ∈ highBandFactorizationCalls
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H, factorCost m ≤ F)
    (hD : ∀ m ∈ highBandFactorizationCalls
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H,
      (dYX Y
        (⌊(N : ℝ) + (Y : ℝ) *
          (9 * (Real.log (N : ℝ)) ^ 2) / H⌋₊ + 1) m : ℝ) ≤ D)
    (hDnonneg : 0 ≤ D) :
    highBandFactorizationWork N Y J (9 * (Real.log (N : ℝ)) ^ 2)
        H factorCost ≤
      (N : ℝ) ^ (3 / 10 : ℝ) *
        (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
          (F + ((J : ℝ) + 1) * D) := by
  have hEnvelope : 0 ≤ F + ((J : ℝ) + 1) * D :=
    add_nonneg hFnonneg (mul_nonneg (by positivity) hDnonneg)
  calc
    highBandFactorizationWork N Y J (9 * (Real.log (N : ℝ)) ^ 2)
        H factorCost
        ≤ ((highBandFactorizationCalls
              N Y (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) *
            (F + ((J : ℝ) + 1) * D) :=
          highBand_factorization_work_le N Y J
            (9 * (Real.log (N : ℝ)) ^ 2) H F D factorCost hF hD
    _ ≤ ((N : ℝ) ^ (3 / 10 : ℝ) *
          (18 * (Real.log (N : ℝ)) ^ 2 + 1)) *
            (F + ((J : ℝ) + 1) * D) :=
          mul_le_mul_of_nonneg_right
            (highBand_factorization_calls_le_balanced N Y H hN hY hH)
            hEnvelope
    _ = (N : ℝ) ^ (3 / 10 : ℝ) *
          (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
            (F + ((J : ℝ) + 1) * D) := by ring


/-- Balanced high-band work with the actual truncation J=clog₂ N. The
only divisor-enumeration hypothesis is now the standard uniform tau bound
on products in the factorization window. The extra band-filter factor is
explicitly logarithmic. -/
theorem highBand_factorization_work_le_balanced_log_count_of_tau_bound
    (N Y : ℕ) (H F D : ℝ) (factorCost : ℕ → ℝ)
    (hN : 2 ≤ N) (hY : Y ^ 30 ≤ N ^ 11)
    (hH : (N : ℝ) ^ (1 / 15 : ℝ) ≤ H)
    (hFnonneg : 0 ≤ F)
    (hF : ∀ m ∈ highBandFactorizationCalls
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H, factorCost m ≤ F)
    (hTau : ∀ m ∈ highBandFactorizationCalls
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H,
      (m.divisors.card : ℝ) ≤ D)
    (hDnonneg : 0 ≤ D) :
    highBandFactorizationWork N Y (highBandFiniteBandCount N)
        (9 * (Real.log (N : ℝ)) ^ 2) H factorCost ≤
      (N : ℝ) ^ (3 / 10 : ℝ) *
        (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
        (F + (3 / Real.log 2 * Real.log (N : ℝ)) * D) := by
  have hD : ∀ m ∈ highBandFactorizationCalls
      N Y (9 * (Real.log (N : ℝ)) ^ 2) H,
      (dYX Y
        (⌊(N : ℝ) + (Y : ℝ) *
          (9 * (Real.log (N : ℝ)) ^ 2) / H⌋₊ + 1) m : ℝ) ≤ D := by
    intro m hm
    have hdivReal := dYX_le_divisor_card_real Y
      (⌊(N : ℝ) + (Y : ℝ) *
        (9 * (Real.log (N : ℝ)) ^ 2) / H⌋₊ + 1) m
    exact hdivReal.trans (hTau m hm)
  have hJ := highBand_finite_band_count_add_one_le_log N hN
  have houter :
      0 ≤ (N : ℝ) ^ (3 / 10 : ℝ) *
        (18 * (Real.log (N : ℝ)) ^ 2 + 1) := by positivity
  have hinner :
      F + ((highBandFiniteBandCount N : ℝ) + 1) * D ≤
        F + (3 / Real.log 2 * Real.log (N : ℝ)) * D := by
    exact add_le_add_right (mul_le_mul_of_nonneg_right hJ hDnonneg) F
  calc
    highBandFactorizationWork N Y (highBandFiniteBandCount N)
        (9 * (Real.log (N : ℝ)) ^ 2) H factorCost
        ≤ (N : ℝ) ^ (3 / 10 : ℝ) *
            (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
            (F + ((highBandFiniteBandCount N : ℝ) + 1) * D) := by
              exact
                (highBand_factorization_work_le_balanced
                  N Y (highBandFiniteBandCount N) H F D factorCost
                  hN hY hH hFnonneg hF hD hDnonneg)
    _ ≤ (N : ℝ) ^ (3 / 10 : ℝ) *
          (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
          (F + (3 / Real.log 2 * Real.log (N : ℝ)) * D) := by
            exact mul_le_mul_of_nonneg_left hinner houter


/-- Balanced high-band work from per-input subpower envelopes. If both
factorization and divisor enumeration cost at most C*m^epsilon on each
input, then the common product window turns these into uniform
C*(2N)^epsilon envelopes and the total cost is
N^(3/10) times the displayed logarithmic factors. -/
theorem highBand_factorization_work_le_balanced_log_count_of_rpow_envelopes
    (N Y : ℕ) (H ε C_F C_tau : ℝ) (factorCost : ℕ → ℝ)
    (hN : 2 ≤ N) (hY : Y ^ 30 ≤ N ^ 11)
    (hH : (N : ℝ) ^ (1 / 15 : ℝ) ≤ H)
    (hwindow :
      (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H < (N : ℝ))
    (hε : 0 ≤ ε) (hCF : 0 ≤ C_F) (hCtau : 0 ≤ C_tau)
    (hFactorCost : ∀ m : ℕ, 0 < m →
      factorCost m ≤ C_F * (m : ℝ) ^ ε)
    (hTau : ∀ m : ℕ, 0 < m →
      ((m.divisors).card : ℝ) ≤ C_tau * (m : ℝ) ^ ε) :
    highBandFactorizationWork N Y (highBandFiniteBandCount N)
        (9 * (Real.log (N : ℝ)) ^ 2) H factorCost ≤
      (N : ℝ) ^ (3 / 10 : ℝ) *
        (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
        (C_F * (2 * (N : ℝ)) ^ ε +
          (3 / Real.log 2 * Real.log (N : ℝ)) *
            (C_tau * (2 * (N : ℝ)) ^ ε)) := by
  let F : ℝ := C_F * (2 * (N : ℝ)) ^ ε
  let D : ℝ := C_tau * (2 * (N : ℝ)) ^ ε
  have hFnonneg : 0 ≤ F := by
    dsimp [F]
    positivity
  have hDnonneg : 0 ≤ D := by
    dsimp [D]
    positivity
  have hF :
      ∀ m ∈ highBandFactorizationCalls
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H,
        factorCost m ≤ F := by
    simpa [F] using
      (highBand_factorization_call_rpow_envelope
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H ε C_F
        factorCost hε hCF hwindow hFactorCost)
  have hTauUniform :
      ∀ m ∈ highBandFactorizationCalls
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H,
        ((m.divisors).card : ℝ) ≤ D := by
    simpa [D] using
      (highBand_factorization_call_rpow_envelope
        N Y (9 * (Real.log (N : ℝ)) ^ 2) H ε C_tau
        (fun m => ((m.divisors).card : ℝ))
        hε hCtau hwindow hTau)
  have hwork :=
    highBand_factorization_work_le_balanced_log_count_of_tau_bound
      N Y H F D factorCost hN hY hH hFnonneg hF hTauUniform hDnonneg
  simpa [F, D] using hwork


/-- The output-sensitive high-band product routine has a complete
balanced cost theorem with no additional window-radius or small-N
hypothesis: the radius estimate above supplies the needed bound once N
is sufficiently large. -/
theorem highBand_factorization_work_eventually_balanced_log_count_of_package_rpow_envelope :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N Y : ℕ, ∀ H ε C : ℝ, ∀ factorCost : ℕ → ℝ,
        N₀ ≤ (N : ℝ) →
        Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        0 ≤ ε →
        0 ≤ C →
        (∀ m : ℕ, 0 < m →
          factorCost m +
            ((highBandFiniteBandCount N : ℝ) + 1) *
              ((m.divisors).card : ℝ) ≤ C * (m : ℝ) ^ ε) →
        highBandFactorizationWork N Y (highBandFiniteBandCount N)
            (9 * (Real.log (N : ℝ)) ^ 2) H factorCost ≤
          (N : ℝ) ^ (3 / 10 : ℝ) *
            (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
              (C * (2 * (N : ℝ)) ^ ε) := by
  obtain ⟨N₀, hN₀, hwindow⟩ := highBand_common_window_radius_lt_self
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y H ε C factorCost hN hY hH hε hC hPackage
  have hN2 : 2 ≤ N := by
    exact_mod_cast (show (2 : ℝ) ≤ (N : ℝ) from le_trans hN₀ hN)
  exact highBand_factorization_work_le_balanced_log_count_of_package_rpow_envelope
    N Y H ε C factorCost hN2 hY hH
    (hwindow N Y H hN hY hH) hε hC hPackage


/-- With the elementary divisor-function envelope in place, the only
remaining subpower hypothesis in the once-per-product high-band work
ledger is the per-integer factorization cost. The divisor enumeration
cost is no longer an independent assumption. -/
theorem highBand_factorization_work_eventually_balanced_log_count_of_factor_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∃ C_tau : ℝ, 0 ≤ C_tau ∧
        ∀ N Y : ℕ, ∀ H C_F : ℝ, ∀ factorCost : ℕ → ℝ,
          N₀ ≤ (N : ℝ) →
          Y ^ 30 ≤ N ^ 11 →
          (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
          0 ≤ C_F →
          (∀ m : ℕ, 0 < m →
            factorCost m ≤ C_F * (m : ℝ) ^ ε) →
          highBandFactorizationWork N Y (highBandFiniteBandCount N)
              (9 * (Real.log (N : ℝ)) ^ 2) H factorCost ≤
            (N : ℝ) ^ (3 / 10 : ℝ) *
              (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
              (C_F * (2 * (N : ℝ)) ^ ε +
                (3 / Real.log 2 * Real.log (N : ℝ)) *
                  (C_tau * (2 * (N : ℝ)) ^ ε)) := by
  obtain ⟨C_tau, hCtau, hTauNe⟩ :=
    highBand_divisor_card_rpow_envelope ε hε
  have hTau : ∀ m : ℕ, 0 < m →
      ((m.divisors).card : ℝ) ≤ C_tau * (m : ℝ) ^ ε := by
    intro m hm
    exact hTauNe m (Nat.ne_of_gt hm)
  obtain ⟨N₀, hN₀, hwindow⟩ :=
    highBand_common_window_radius_lt_self
  refine ⟨N₀, hN₀, C_tau, hCtau, ?_⟩
  intro N Y H C_F factorCost hN hY hH hCF hFactorCost
  have hN2 : 2 ≤ N := by
    exact_mod_cast (show (2 : ℝ) ≤ (N : ℝ) from le_trans hN₀ hN)
  exact highBand_factorization_work_le_balanced_log_count_of_rpow_envelopes
    N Y H ε C_F C_tau factorCost hN2 hY hH
    (hwindow N Y H hN hY hH) hε.le hCF hCtau hFactorCost hTau





/-- For the one-at-a-time procedure that repeatedly extracts a smallest prime
factor and divides by it, the number of extraction steps is the total
multiplicity of prime factors. This is the sum of the exponents in the
canonical factorization. -/
noncomputable def highBandRepeatedMinFacCount (n : ℕ) : ℕ :=
  ∑ p ∈ n.primeFactors, n.factorization p

/-- Explicit complete-factorization output obtained by repeated extraction of
the smallest prime factor. Mathlib defines Nat.primeFactorsList by the
recursion p :: primeFactorsList (n / p) with p = Nat.minFac n. -/
def highBandRepeatedMinFacOutput (n : ℕ) : List ℕ :=
  n.primeFactorsList

/-- The factorization output follows the minimum-prime-factor recurrence. -/
theorem highBandRepeatedMinFacOutput_add_two (n : ℕ) :
    highBandRepeatedMinFacOutput (n + 2) =
      Nat.minFac (n + 2) ::
        highBandRepeatedMinFacOutput ((n + 2) / Nat.minFac (n + 2)) := by
  simp [highBandRepeatedMinFacOutput, Nat.primeFactorsList_add_two]

/-- Every entry in the repeated-extraction output is prime. -/
theorem highBandRepeatedMinFacOutput_all_prime (n : ℕ) :
    ∀ p ∈ highBandRepeatedMinFacOutput n, Nat.Prime p := by
  intro p hp
  exact Nat.prime_of_mem_primeFactorsList hp

/-- The repeated minimum-factor output is sorted in nondecreasing order. -/
theorem highBandRepeatedMinFacOutput_sorted (n : ℕ) :
    List.SortedLE (highBandRepeatedMinFacOutput n) := by
  exact Nat.primeFactorsList_sorted n


/-- The product of the repeated minimum-factor output is exactly its input. -/
theorem highBandRepeatedMinFacOutput_prod
    (n : ℕ) (hn : n ≠ 0) :
    (highBandRepeatedMinFacOutput n).prod = n := by
  exact Nat.prod_primeFactorsList hn

/-- The output length is exactly the prime-extraction count used in the
high-band operation ledger. -/
theorem highBandRepeatedMinFacOutput_length
    (n : ℕ) :
    (highBandRepeatedMinFacOutput n).length =
      highBandRepeatedMinFacCount n := by
  rw [highBandRepeatedMinFacOutput, highBandRepeatedMinFacCount]
  calc
    n.primeFactorsList.length = ArithmeticFunction.cardFactors n := by
      exact (ArithmeticFunction.cardFactors_apply (n := n)).symm
    _ = n.factorization.sum (fun _ k => k) :=
      ArithmeticFunction.cardFactors_eq_sum_factorization
    _ = ∑ p ∈ n.primeFactors, n.factorization p := by
      simp [Finsupp.sum, Nat.support_factorization]


private theorem highBand_one_add_sum_le_prod_add_one
    {α : Type*} [DecidableEq α] (s : Finset α) (f : α → ℕ) :
    1 + ∑ a ∈ s, f a ≤ ∏ a ∈ s, (f a + 1) := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      simp
  | @insert a s ha ih =>
      rw [Finset.sum_insert ha, Finset.prod_insert ha]
      calc
        1 + (f a + ∑ b ∈ s, f b)
            ≤ (f a + 1) * (1 + ∑ b ∈ s, f b) := by
              nlinarith [Nat.zero_le (f a * ∑ b ∈ s, f b)]
        _ ≤ (f a + 1) * ∏ b ∈ s, (f b + 1) :=
          Nat.mul_le_mul_left (f a + 1) ih

/-- The number of repeated minimum-prime-factor extractions is at most the
number of divisors minus one. The product formula for tau(n) turns this into
the elementary inequality 1 + sum e_p <= product (e_p + 1). -/
theorem highBand_repeated_minFac_count_succ_le_divisor_card
    (n : ℕ) (hn : n ≠ 0) :
    highBandRepeatedMinFacCount n + 1 ≤ (n.divisors).card := by
  rw [highBandRepeatedMinFacCount, Nat.card_divisors hn]
  have h :=
    highBand_one_add_sum_le_prod_add_one n.primeFactors
      (fun p => n.factorization p)
  omega

/-- Real-valued form of the repeated-extraction count bound. -/
theorem highBand_repeated_minFac_count_le_divisor_card_real
    (n : ℕ) (hn : n ≠ 0) :
    (highBandRepeatedMinFacCount n : ℝ) ≤
      ((n.divisors).card : ℝ) := by
  have hnat : highBandRepeatedMinFacCount n ≤ (n.divisors).card := by
    have h := highBand_repeated_minFac_count_succ_le_divisor_card n hn
    omega
  exact_mod_cast hnat

/-- The arithmetic number of repeated Nat.minFac calls, with one
additional unit for loop setup/termination, is itself subpower. This closes
the iteration-count part of turning a minimum-prime-factor routine into
complete factorization; it does not assert a Turing-machine composition
theorem. -/
theorem highBand_repeated_minFac_count_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_tau : ℝ, 0 ≤ C_tau ∧
      ∀ n : ℕ, n ≠ 0 →
        ((highBandRepeatedMinFacCount n + 1 : ℕ) : ℝ) ≤
          C_tau * (n : ℝ) ^ ε := by
  obtain ⟨C_tau, hCtau, hTau⟩ :=
    highBand_divisor_card_rpow_envelope ε hε
  refine ⟨C_tau, hCtau, ?_⟩
  intro n hn
  have hcount :
      ((highBandRepeatedMinFacCount n + 1 : ℕ) : ℝ) ≤
        ((n.divisors).card : ℝ) := by
    exact_mod_cast
      (highBand_repeated_minFac_count_succ_le_divisor_card n hn)
  exact hcount.trans (hTau n hn)

/-- The number of prime factors emitted, plus the one loop-termination
unit, is bounded by the number of divisors. -/
theorem highBandRepeatedMinFacOutput_length_add_one_le_divisor_card
    (n : ℕ) (hn : n ≠ 0) :
    (highBandRepeatedMinFacOutput n).length + 1 ≤
      (n.divisors).card := by
  rw [highBandRepeatedMinFacOutput_length]
  exact highBand_repeated_minFac_count_succ_le_divisor_card n hn

/-- The exact factorization-output length inherits the divisor-function
subpower bound, including one unit for loop setup/termination. -/
theorem highBandRepeatedMinFacOutput_length_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_tau : ℝ, 0 ≤ C_tau ∧
      ∀ n : ℕ, n ≠ 0 →
        (((highBandRepeatedMinFacOutput n).length + 1 : ℕ) : ℝ) ≤
          C_tau * (n : ℝ) ^ ε := by
  obtain ⟨C_tau, hCtau, hCount⟩ :=
    highBand_repeated_minFac_count_rpow_envelope ε hε
  refine ⟨C_tau, hCtau, ?_⟩
  intro n hn
  simpa only [highBandRepeatedMinFacOutput_length] using hCount n hn

/-- Upper-bound model for the repeated minimum-factor loop: charge one
unit per extraction plus one unit for setup/termination, each at the
original-input envelope C_F * n^ε. If every remaining cofactor is at most n,
a per-call bound C_F * r^ε is covered by this common envelope. -/
noncomputable def highBandRepeatedMinFacCostUpperBound
    (n : ℕ) (C_F ε : ℝ) : ℝ :=
  ((highBandRepeatedMinFacCount n + 1 : ℕ) : ℝ) * (C_F * (n : ℝ) ^ ε)

/-- Every recursive cofactor is no larger than the original input. Thus a
pointwise per-call envelope C_F * r^ε gives the common envelope C_F * n^ε
for each call made while factoring n. -/
theorem highBand_minFac_call_cost_le_original_envelope
    (minFacCost : ℕ → ℝ) (r n : ℕ) (ε C_F : ℝ)
    (hε : 0 ≤ ε) (hCF : 0 ≤ C_F)
    (hr : 0 < r) (hrn : r ≤ n)
    (hcost : ∀ m : ℕ, 0 < m →
      minFacCost m ≤ C_F * (m : ℝ) ^ ε) :
    minFacCost r ≤ C_F * (n : ℝ) ^ ε := by
  have hrnR : (r : ℝ) ≤ (n : ℝ) := by
    exact_mod_cast hrn
  have hpow :
      (r : ℝ) ^ ε ≤ (n : ℝ) ^ ε :=
    Real.rpow_le_rpow (Nat.cast_nonneg r) hrnR hε
  exact (hcost r hr).trans (mul_le_mul_of_nonneg_left hpow hCF)


/-- The repeated minimum-factor loop has subpower total call cost whenever
one minimum-factor call has subpower cost. The second epsilon in the
exponent comes from the n^epsilon bound for the number of extraction steps. -/
theorem highBand_repeated_minFac_cost_upper_bound_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_tau : ℝ, 0 ≤ C_tau ∧
      ∀ n : ℕ, n ≠ 0 → ∀ C_F : ℝ, 0 ≤ C_F →
        highBandRepeatedMinFacCostUpperBound n C_F ε ≤
          (C_tau * C_F) * (n : ℝ) ^ (2 * ε) := by
  obtain ⟨C_tau, hCtau, hCount⟩ :=
    highBand_repeated_minFac_count_rpow_envelope ε hε
  refine ⟨C_tau, hCtau, ?_⟩
  intro n hn C_F hCF
  have hnpos : 0 < (n : ℝ) :=
    Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  calc
    highBandRepeatedMinFacCostUpperBound n C_F ε
        ≤ (C_tau * (n : ℝ) ^ ε) * (C_F * (n : ℝ) ^ ε) := by
          unfold highBandRepeatedMinFacCostUpperBound
          exact mul_le_mul_of_nonneg_right (hCount n hn) (by positivity)
    _ = (C_tau * C_F) * (n : ℝ) ^ (2 * ε) := by
          calc
            _ = (C_tau * C_F) *
                ((n : ℝ) ^ ε * (n : ℝ) ^ ε) := by ring
            _ = (C_tau * C_F) * (n : ℝ) ^ (ε + ε) := by
              rw [← Real.rpow_add hnpos]
            _ = (C_tau * C_F) * (n : ℝ) ^ (2 * ε) := by
              rw [show ε + ε = 2 * ε by ring]


/-- Conditional integration of the repeated-minimum-factor cost model into
the once-per-product high-band ledger. If one call to Nat.minFac costs
O(m^ε), repeated extraction costs O(m^(2ε)) by the previous theorem; the
ordinary divisor output and band filters are covered by the proved tau bound.
This remains an arithmetic operation-count model, not a composed TM proof. -/
theorem highBand_factorization_work_eventually_balanced_log_count_of_minFac_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∃ C_iter : ℝ, 0 ≤ C_iter ∧
        ∃ C_tau : ℝ, 0 ≤ C_tau ∧
          ∀ N Y : ℕ, ∀ H C_F : ℝ,
            N₀ ≤ (N : ℝ) →
            Y ^ 30 ≤ N ^ 11 →
            (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
            0 ≤ C_F →
            highBandFactorizationWork N Y (highBandFiniteBandCount N)
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (fun m => highBandRepeatedMinFacCostUpperBound m C_F ε) ≤
              (N : ℝ) ^ (3 / 10 : ℝ) *
                (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
                  ((C_iter * C_F) * (2 * (N : ℝ)) ^ (2 * ε) +
                    (3 / Real.log 2 * Real.log (N : ℝ)) *
                      (C_tau * (2 * (N : ℝ)) ^ (2 * ε))) := by
  obtain ⟨C_iter, hCminFac, hMinFacCost⟩ :=
    highBand_repeated_minFac_cost_upper_bound_rpow_envelope ε hε
  have hεtwo : 0 < 2 * ε := by positivity
  obtain ⟨N₀, hN₀, C_tau, hCtau, hWork⟩ :=
    highBand_factorization_work_eventually_balanced_log_count_of_factor_rpow_envelope
      (2 * ε) hεtwo
  refine ⟨N₀, hN₀, C_iter, hCminFac, C_tau, hCtau, ?_⟩
  intro N Y H C_F hN hY hH hCF
  have hCost : ∀ m : ℕ, 0 < m →
      highBandRepeatedMinFacCostUpperBound m C_F ε ≤
        (C_iter * C_F) * (m : ℝ) ^ (2 * ε) := by
    intro m hm
    exact hMinFacCost m (Nat.ne_of_gt hm) C_F hCF
  have hCproduct : 0 ≤ C_iter * C_F :=
    mul_nonneg hCminFac hCF
  exact hWork N Y H (C_iter * C_F)
    (fun m => highBandRepeatedMinFacCostUpperBound m C_F ε)
    hN hY hH hCproduct hCost


/-- Unit-cost arithmetic-operation proxy for expanding all exponent choices
of the prime-factor list into divisors. There are tau(n) partial products at
each of at most Omega(n)+1 levels. This is an operation-count model; it does
not yet charge binary multiplication bit complexity. -/
noncomputable def highBandDivisorGenerationCostUpperBound (n : ℕ) : ℝ :=
  ((n.divisors).card : ℝ) *
    ((highBandRepeatedMinFacCount n + 1 : ℕ) : ℝ)

/-- The divisor-expansion tree has subpower arithmetic-operation count:
tau(n) times the number of prime-factor levels is at most C_epsilon n^epsilon.
Both factors use the already proved divisor envelope with exponent epsilon/2. -/
theorem highBand_divisor_generation_cost_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_gen : ℝ, 0 ≤ C_gen ∧
      ∀ n : ℕ, n ≠ 0 →
        highBandDivisorGenerationCostUpperBound n ≤
          C_gen * (n : ℝ) ^ ε := by
  have hδ : 0 < ε / 2 := by positivity
  obtain ⟨C_tau, hCtau, hTau⟩ :=
    highBand_divisor_card_rpow_envelope (ε / 2) hδ
  obtain ⟨C_iter, hCiter, hIter⟩ :=
    highBand_repeated_minFac_count_rpow_envelope (ε / 2) hδ
  refine ⟨C_tau * C_iter, mul_nonneg hCtau hCiter, ?_⟩
  intro n hn
  have hnpos : 0 < (n : ℝ) :=
    Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  have hdivisors :
      ((n.divisors).card : ℝ) ≤
        C_tau * (n : ℝ) ^ (ε / 2) := hTau n hn
  have hlevels :
      ((highBandRepeatedMinFacCount n + 1 : ℕ) : ℝ) ≤
        C_iter * (n : ℝ) ^ (ε / 2) := hIter n hn
  calc
    highBandDivisorGenerationCostUpperBound n
        ≤ (C_tau * (n : ℝ) ^ (ε / 2)) *
            (C_iter * (n : ℝ) ^ (ε / 2)) := by
          unfold highBandDivisorGenerationCostUpperBound
          exact mul_le_mul hdivisors hlevels (by positivity) (by positivity)
    _ = (C_tau * C_iter) *
          ((n : ℝ) ^ (ε / 2) * (n : ℝ) ^ (ε / 2)) := by ring
    _ = (C_tau * C_iter) * (n : ℝ) ^ ((ε / 2) + (ε / 2)) := by
          rw [← Real.rpow_add hnpos]
    _ = (C_tau * C_iter) * (n : ℝ) ^ ε := by
          congr 1
          congr 1
          ring

/-- The repeated minimum-factor extraction and the divisor-expansion tree
together have subpower arithmetic-operation cost, conditional only on the
per-call minimum-factor cost envelope. The exponent epsilon is arbitrary. -/
theorem highBand_complete_factorization_arithmetic_cost_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_iter C_gen : ℝ, 0 ≤ C_iter ∧ 0 ≤ C_gen ∧
      ∀ n : ℕ, n ≠ 0 → ∀ C_F : ℝ, 0 ≤ C_F →
        highBandRepeatedMinFacCostUpperBound n C_F (ε / 2) +
            highBandDivisorGenerationCostUpperBound n ≤
          (C_iter * C_F + C_gen) * (n : ℝ) ^ ε := by
  have hδ : 0 < ε / 2 := by positivity
  obtain ⟨C_iter, hCiter, hMinFac⟩ :=
    highBand_repeated_minFac_cost_upper_bound_rpow_envelope (ε / 2) hδ
  obtain ⟨C_gen, hCgen, hDivisorGen⟩ :=
    highBand_divisor_generation_cost_rpow_envelope ε hε
  refine ⟨C_iter, C_gen, hCiter, hCgen, ?_⟩
  intro n hn C_F hCF
  have hnpos : 0 < (n : ℝ) :=
    Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  have hMinFac' :
      highBandRepeatedMinFacCostUpperBound n C_F (ε / 2) ≤
        (C_iter * C_F) * (n : ℝ) ^ ε := by
    simpa only [show (2 : ℝ) * (ε / 2) = ε by ring] using
      hMinFac n hn C_F hCF
  calc
    highBandRepeatedMinFacCostUpperBound n C_F (ε / 2) +
        highBandDivisorGenerationCostUpperBound n
        ≤ (C_iter * C_F) * (n : ℝ) ^ ε +
            C_gen * (n : ℝ) ^ ε :=
      add_le_add hMinFac' (hDivisorGen n hn)
    _ = (C_iter * C_F + C_gen) * (n : ℝ) ^ ε := by ring

/-- Full arithmetic-operation proxy for the high-band product window:
repeated minimum-factor extraction, exponent-tree divisor generation, and
the existing per-divisor band filtering are all charged once per product.
Only the minimum-factor call itself remains a conditional subpower input. -/
theorem highBand_factorization_work_eventually_balanced_log_count_of_minFac_and_divisor_generation_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∃ C_iter C_gen C_tau : ℝ,
        0 ≤ C_iter ∧ 0 ≤ C_gen ∧ 0 ≤ C_tau ∧
          ∀ N Y : ℕ, ∀ H C_F : ℝ,
            N₀ ≤ (N : ℝ) →
            Y ^ 30 ≤ N ^ 11 →
            (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
            0 ≤ C_F →
            highBandFactorizationWork N Y (highBandFiniteBandCount N)
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (fun m =>
                  highBandRepeatedMinFacCostUpperBound m C_F (ε / 2) +
                    highBandDivisorGenerationCostUpperBound m) ≤
              (N : ℝ) ^ (3 / 10 : ℝ) *
                (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
                  ((C_iter * C_F + C_gen) * (2 * (N : ℝ)) ^ ε +
                    (3 / Real.log 2 * Real.log (N : ℝ)) *
                      (C_tau * (2 * (N : ℝ)) ^ ε)) := by
  have hδ : 0 < ε / 2 := by positivity
  obtain ⟨C_iter, C_gen, hCiter, hCgen, hArithmetic⟩ :=
    highBand_complete_factorization_arithmetic_cost_rpow_envelope ε hε
  obtain ⟨N₀, hN₀, C_tau, hCtau, hWork⟩ :=
    highBand_factorization_work_eventually_balanced_log_count_of_factor_rpow_envelope
      ε hε
  refine ⟨N₀, hN₀, C_iter, C_gen, C_tau,
    hCiter, hCgen, hCtau, ?_⟩
  intro N Y H C_F hN hY hH hCF
  let C_package : ℝ := C_iter * C_F + C_gen
  have hCpackage : 0 ≤ C_package := by
    dsimp [C_package]
    positivity
  have hPackage :
      ∀ m : ℕ, 0 < m →
        highBandRepeatedMinFacCostUpperBound m C_F (ε / 2) +
            highBandDivisorGenerationCostUpperBound m ≤
          C_package * (m : ℝ) ^ ε := by
    intro m hm
    simpa [C_package] using hArithmetic m (Nat.ne_of_gt hm) C_F hCF
  exact hWork N Y H C_package
    (fun m =>
      highBandRepeatedMinFacCostUpperBound m C_F (ε / 2) +
        highBandDivisorGenerationCostUpperBound m)
    hN hY hH hCpackage hPackage


/-- For every positive exponent, the square of log(n)+1 is bounded by a
constant times n^epsilon, uniformly for all n≥1. This uses the global
inequality log x ≤ x^δ/δ rather than an eventual asymptotic estimate. -/
theorem highBand_log_add_one_sq_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_log : ℝ, 0 ≤ C_log ∧
      ∀ n : ℕ, 1 ≤ n →
        (Real.log (n : ℝ) + 1) ^ 2 ≤
          C_log * (n : ℝ) ^ ε := by
  let δ : ℝ := ε / 2
  let A : ℝ := 1 / δ + 1
  have hδ : 0 < δ := by dsimp [δ]; positivity
  refine ⟨A ^ 2, sq_nonneg A, ?_⟩
  intro n hn
  have hnreal : 1 ≤ (n : ℝ) := by exact_mod_cast hn
  have hnpos : 0 < (n : ℝ) := lt_of_lt_of_le zero_lt_one hnreal
  have hlog :
      Real.log (n : ℝ) ≤ (n : ℝ) ^ δ / δ :=
    Real.log_le_rpow_div (Nat.cast_nonneg n) hδ
  have hpowone : 1 ≤ (n : ℝ) ^ δ := by
    calc
      1 = (1 : ℝ) ^ δ := by simp
      _ ≤ (n : ℝ) ^ δ :=
        Real.rpow_le_rpow (by norm_num) hnreal hδ.le
  have hsum :
      Real.log (n : ℝ) + 1 ≤ A * (n : ℝ) ^ δ := by
    dsimp [A]
    calc
      Real.log (n : ℝ) + 1
          ≤ (n : ℝ) ^ δ / δ + (n : ℝ) ^ δ :=
            add_le_add hlog hpowone
      _ = (1 / δ + 1) * (n : ℝ) ^ δ := by ring
  have hsum_nonneg : 0 ≤ Real.log (n : ℝ) + 1 := by
    exact add_nonneg (Real.log_nonneg hnreal) zero_le_one
  have hupper_nonneg : 0 ≤ A * (n : ℝ) ^ δ := by positivity
  have hsquare :
      (Real.log (n : ℝ) + 1) ^ 2 ≤
        (A * (n : ℝ) ^ δ) ^ 2 := by
    have hprod :
        0 ≤
          (A * (n : ℝ) ^ δ - (Real.log (n : ℝ) + 1)) *
            (A * (n : ℝ) ^ δ + (Real.log (n : ℝ) + 1)) :=
      mul_nonneg (sub_nonneg.mpr hsum)
        (add_nonneg hupper_nonneg hsum_nonneg)
    nlinarith
  have hpow :
      ((n : ℝ) ^ δ) ^ 2 = (n : ℝ) ^ ε := by
    rw [← Real.rpow_mul_natCast (le_of_lt hnpos) δ 2]
    change (n : ℝ) ^ (δ * 2) = (n : ℝ) ^ ε
    congr 1
    dsimp [δ]
    ring
  calc
    (Real.log (n : ℝ) + 1) ^ 2
        ≤ (A * (n : ℝ) ^ δ) ^ 2 := hsquare
    _ = A ^ 2 * ((n : ℝ) ^ δ) ^ 2 := by ring
    _ = A ^ 2 * (n : ℝ) ^ ε := by rw [hpow]

/-- Bit-operation proxy for recursive divisor expansion using schoolbook
binary multiplication: each of tau(n)(Omega(n)+1) partial-product updates
is charged O((log n+1)^2) bit operations. -/
noncomputable def highBandDivisorGenerationBitCostUpperBound
    (n : ℕ) : ℝ :=
  highBandDivisorGenerationCostUpperBound n *
    (Real.log (n : ℝ) + 1) ^ 2

/-- The schoolbook bit-cost proxy for producing the entire divisor list is
still subpower. The proof combines the divisor-tree count with the global
logarithmic envelope. -/
theorem highBand_divisor_generation_bit_cost_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_bit : ℝ, 0 ≤ C_bit ∧
      ∀ n : ℕ, 0 < n →
        highBandDivisorGenerationBitCostUpperBound n ≤
          C_bit * (n : ℝ) ^ ε := by
  have hδ : 0 < ε / 2 := by positivity
  obtain ⟨C_gen, hCgen, hGen⟩ :=
    highBand_divisor_generation_cost_rpow_envelope (ε / 2) hδ
  obtain ⟨C_log, hClog, hLog⟩ :=
    highBand_log_add_one_sq_rpow_envelope (ε / 2) hδ
  refine ⟨C_gen * C_log, mul_nonneg hCgen hClog, ?_⟩
  intro n hn
  have hn1 : 1 ≤ n := Nat.succ_le_iff.mpr hn
  have hgen :
      highBandDivisorGenerationCostUpperBound n ≤
        C_gen * (n : ℝ) ^ (ε / 2) :=
    hGen n (Nat.ne_of_gt hn)
  have hlog :
      (Real.log (n : ℝ) + 1) ^ 2 ≤
        C_log * (n : ℝ) ^ (ε / 2) :=
    hLog n hn1
  calc
    highBandDivisorGenerationBitCostUpperBound n
        ≤ (C_gen * (n : ℝ) ^ (ε / 2)) *
            (C_log * (n : ℝ) ^ (ε / 2)) := by
          unfold highBandDivisorGenerationBitCostUpperBound
          exact mul_le_mul hgen hlog (by positivity) (by positivity)
    _ = (C_gen * C_log) *
          ((n : ℝ) ^ (ε / 2) * (n : ℝ) ^ (ε / 2)) := by ring
    _ = (C_gen * C_log) * (n : ℝ) ^ ((ε / 2) + (ε / 2)) := by
          rw [← Real.rpow_add (Nat.cast_pos.mpr hn)]
    _ = (C_gen * C_log) * (n : ℝ) ^ ε := by
          congr 1
          congr 1
          ring

/-- Stronger complete-factorization cost proxy: repeated minimum-factor
calls plus the schoolbook bit cost of expanding all divisors. Under an
arbitrary per-call m^epsilon envelope, this complete package has an
arbitrarily small power envelope as well. -/
theorem highBand_complete_factorization_bit_cost_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_iter C_bit : ℝ, 0 ≤ C_iter ∧ 0 ≤ C_bit ∧
      ∀ n : ℕ, n ≠ 0 → ∀ C_F : ℝ, 0 ≤ C_F →
        highBandRepeatedMinFacCostUpperBound n C_F (ε / 2) +
            highBandDivisorGenerationBitCostUpperBound n ≤
          (C_iter * C_F + C_bit) * (n : ℝ) ^ ε := by
  have hδ : 0 < ε / 2 := by positivity
  obtain ⟨C_iter, hCiter, hMinFac⟩ :=
    highBand_repeated_minFac_cost_upper_bound_rpow_envelope (ε / 2) hδ
  obtain ⟨C_bit, hCbit, hDivisorGen⟩ :=
    highBand_divisor_generation_bit_cost_rpow_envelope ε hε
  refine ⟨C_iter, C_bit, hCiter, hCbit, ?_⟩
  intro n hn C_F hCF
  have hMinFac' :
      highBandRepeatedMinFacCostUpperBound n C_F (ε / 2) ≤
        (C_iter * C_F) * (n : ℝ) ^ ε := by
    simpa only [show (2 : ℝ) * (ε / 2) = ε by ring] using
      hMinFac n hn C_F hCF
  calc
    highBandRepeatedMinFacCostUpperBound n C_F (ε / 2) +
        highBandDivisorGenerationBitCostUpperBound n
        ≤ (C_iter * C_F) * (n : ℝ) ^ ε +
            C_bit * (n : ℝ) ^ ε :=
      add_le_add hMinFac' (hDivisorGen n (Nat.pos_of_ne_zero hn))
    _ = (C_iter * C_F + C_bit) * (n : ℝ) ^ ε := by ring

/-- End-to-end high-band window cost with the divisor-list expansion charged
in schoolbook bit operations. The only remaining arithmetic complexity input
is the per-call cost envelope for the external minimum-factor routine. -/
theorem highBand_factorization_work_eventually_balanced_log_count_of_minFac_and_divisor_generation_bit_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∃ C_iter C_bit C_tau : ℝ,
        0 ≤ C_iter ∧ 0 ≤ C_bit ∧ 0 ≤ C_tau ∧
          ∀ N Y : ℕ, ∀ H C_F : ℝ,
            N₀ ≤ (N : ℝ) →
            Y ^ 30 ≤ N ^ 11 →
            (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
            0 ≤ C_F →
            highBandFactorizationWork N Y (highBandFiniteBandCount N)
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (fun m =>
                  highBandRepeatedMinFacCostUpperBound m C_F (ε / 2) +
                    highBandDivisorGenerationBitCostUpperBound m) ≤
              (N : ℝ) ^ (3 / 10 : ℝ) *
                (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
                  ((C_iter * C_F + C_bit) * (2 * (N : ℝ)) ^ ε +
                    (3 / Real.log 2 * Real.log (N : ℝ)) *
                      (C_tau * (2 * (N : ℝ)) ^ ε)) := by
  obtain ⟨C_iter, C_bit, hCiter, hCbit, hArithmetic⟩ :=
    highBand_complete_factorization_bit_cost_rpow_envelope ε hε
  obtain ⟨N₀, hN₀, C_tau, hCtau, hWork⟩ :=
    highBand_factorization_work_eventually_balanced_log_count_of_factor_rpow_envelope
      ε hε
  refine ⟨N₀, hN₀, C_iter, C_bit, C_tau,
    hCiter, hCbit, hCtau, ?_⟩
  intro N Y H C_F hN hY hH hCF
  let C_package : ℝ := C_iter * C_F + C_bit
  have hCpackage : 0 ≤ C_package := by
    dsimp [C_package]
    positivity
  have hPackage :
      ∀ m : ℕ, 0 < m →
        highBandRepeatedMinFacCostUpperBound m C_F (ε / 2) +
            highBandDivisorGenerationBitCostUpperBound m ≤
          C_package * (m : ℝ) ^ ε := by
    intro m hm
    simpa [C_package] using hArithmetic m (Nat.ne_of_gt hm) C_F hCF
  exact hWork N Y H C_package
    (fun m =>
      highBandRepeatedMinFacCostUpperBound m C_F (ε / 2) +
        highBandDivisorGenerationBitCostUpperBound m)
    hN hY hH hCpackage hPackage


/-- Cost of one loop iteration when the minimum-factor machine is followed
by the quotient update n := n / minFac(n). The latter is charged the
schoolbook O((log n+1)^2) bit-operation bound. -/
noncomputable def highBandMinFacAndQuotientCallCost
    (minFacCost : ℕ → ℝ) (n : ℕ) : ℝ :=
  minFacCost n + (Real.log (n : ℝ) + 1) ^ 2

/-- Upper-bound model for repeated extraction where every step includes
both a minimum-factor call and the quotient update, charged at the original
input's bit length. -/
noncomputable def highBandRepeatedMinFacAndQuotientCostUpperBound
    (n : ℕ) (minFacCost : ℕ → ℝ) : ℝ :=
  ((highBandRepeatedMinFacCount n + 1 : ℕ) : ℝ) *
    highBandMinFacAndQuotientCallCost minFacCost n

/-- If every call plus its quotient update has cost at most C*n^epsilon
at the original input size, the repeated loop is bounded by the standard
repeated-call proxy. -/
theorem highBand_repeated_minFac_and_quotient_cost_le_proxy
    (ε C_call : ℝ) (n : ℕ) (minFacCost : ℕ → ℝ)
    (hCall : highBandMinFacAndQuotientCallCost minFacCost n ≤
      C_call * (n : ℝ) ^ ε) :
    highBandRepeatedMinFacAndQuotientCostUpperBound n minFacCost ≤
      highBandRepeatedMinFacCostUpperBound n C_call ε := by
  unfold highBandRepeatedMinFacAndQuotientCostUpperBound
    highBandRepeatedMinFacCostUpperBound
  exact mul_le_mul_of_nonneg_left hCall (by positivity)

/-- A subpower minimum-factor call bound remains subpower after including
the binary quotient update. -/
theorem highBand_minFac_and_quotient_call_cost_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) (C_F : ℝ) (hCF : 0 ≤ C_F)
    (minFacCost : ℕ → ℝ)
    (hMinFac : ∀ n : ℕ, 0 < n →
      minFacCost n ≤ C_F * (n : ℝ) ^ ε) :
    ∃ C_call : ℝ, 0 ≤ C_call ∧
      ∀ n : ℕ, 0 < n →
        highBandMinFacAndQuotientCallCost minFacCost n ≤
          C_call * (n : ℝ) ^ ε := by
  obtain ⟨C_log, hClog, hLog⟩ :=
    highBand_log_add_one_sq_rpow_envelope ε hε
  refine ⟨C_F + C_log, add_nonneg hCF hClog, ?_⟩
  intro n hn
  have hn1 : 1 ≤ n := Nat.succ_le_iff.mpr hn
  calc
    highBandMinFacAndQuotientCallCost minFacCost n
        ≤ C_F * (n : ℝ) ^ ε + C_log * (n : ℝ) ^ ε :=
          add_le_add (hMinFac n hn) (hLog n hn1)
    _ = (C_F + C_log) * (n : ℝ) ^ ε := by ring

/-- End-to-end high-band product-window cost with both missing
arithmetic steps charged: each repeated minFac call includes its quotient
update, and divisor expansion includes schoolbook multiplication bit cost.
The only remaining algorithmic hypothesis is the per-call minFac time
envelope itself. -/
theorem highBand_factorization_work_eventually_balanced_log_count_of_minFac_quotient_and_divisor_bit_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∃ C_iter C_log C_bit C_tau : ℝ,
        0 ≤ C_iter ∧ 0 ≤ C_log ∧ 0 ≤ C_bit ∧ 0 ≤ C_tau ∧
          ∀ N Y : ℕ, ∀ H C_F : ℝ, ∀ minFacCost : ℕ → ℝ,
            N₀ ≤ (N : ℝ) →
            Y ^ 30 ≤ N ^ 11 →
            (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
            0 ≤ C_F →
            (∀ m : ℕ, 0 < m →
              minFacCost m ≤ C_F * (m : ℝ) ^ (ε / 2)) →
            highBandFactorizationWork N Y (highBandFiniteBandCount N)
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (fun m =>
                  highBandRepeatedMinFacAndQuotientCostUpperBound m minFacCost +
                    highBandDivisorGenerationBitCostUpperBound m) ≤
              (N : ℝ) ^ (3 / 10 : ℝ) *
                (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
                  ((C_iter * (C_F + C_log) + C_bit) *
                      (2 * (N : ℝ)) ^ ε +
                    (3 / Real.log 2 * Real.log (N : ℝ)) *
                      (C_tau * (2 * (N : ℝ)) ^ ε)) := by
  have hhalf : 0 < ε / 2 := by positivity
  obtain ⟨C_iter, hCiter, hRepeated⟩ :=
    highBand_repeated_minFac_cost_upper_bound_rpow_envelope
      (ε / 2) hhalf
  obtain ⟨C_log, hClog, hLog⟩ :=
    highBand_log_add_one_sq_rpow_envelope (ε / 2) hhalf
  obtain ⟨C_bit, hCbit, hDivisorBits⟩ :=
    highBand_divisor_generation_bit_cost_rpow_envelope ε hε
  obtain ⟨N₀, hN₀, C_tau, hCtau, hWork⟩ :=
    highBand_factorization_work_eventually_balanced_log_count_of_factor_rpow_envelope
      ε hε
  refine ⟨N₀, hN₀, C_iter, C_log, C_bit, C_tau,
    hCiter, hClog, hCbit, hCtau, ?_⟩
  intro N Y H C_F minFacCost hN hY hH hCF hMinFac
  let C_call : ℝ := C_F + C_log
  let C_package : ℝ := C_iter * C_call + C_bit
  have hCcall : 0 ≤ C_call := by
    dsimp [C_call]
    positivity
  have hCpackage : 0 ≤ C_package := by
    dsimp [C_package]
    positivity
  have hCallCost :
      ∀ m : ℕ, 0 < m →
        highBandMinFacAndQuotientCallCost minFacCost m ≤
          C_call * (m : ℝ) ^ (ε / 2) := by
    intro m hm
    have hlog : (Real.log (m : ℝ) + 1) ^ 2 ≤
        C_log * (m : ℝ) ^ (ε / 2) :=
      hLog m (Nat.succ_le_iff.mpr hm)
    calc
      highBandMinFacAndQuotientCallCost minFacCost m
          ≤ C_F * (m : ℝ) ^ (ε / 2) +
              C_log * (m : ℝ) ^ (ε / 2) :=
            add_le_add (hMinFac m hm) hlog
      _ = C_call * (m : ℝ) ^ (ε / 2) := by
            dsimp [C_call]
            ring
  have hRepeatedCost :
      ∀ m : ℕ, 0 < m →
        highBandRepeatedMinFacAndQuotientCostUpperBound m minFacCost ≤
          (C_iter * C_call) * (m : ℝ) ^ ε := by
    intro m hm
    calc
      highBandRepeatedMinFacAndQuotientCostUpperBound m minFacCost
          ≤ highBandRepeatedMinFacCostUpperBound m C_call (ε / 2) :=
            highBand_repeated_minFac_and_quotient_cost_le_proxy
              (ε / 2) C_call m minFacCost (hCallCost m hm)
      _ ≤ (C_iter * C_call) * (m : ℝ) ^ ε := by
        simpa only [show (2 : ℝ) * (ε / 2) = ε by ring] using
          hRepeated m (Nat.ne_of_gt hm) C_call hCcall
  have hPackageCost :
      ∀ m : ℕ, 0 < m →
        highBandRepeatedMinFacAndQuotientCostUpperBound m minFacCost +
            highBandDivisorGenerationBitCostUpperBound m ≤
          C_package * (m : ℝ) ^ ε := by
    intro m hm
    calc
      highBandRepeatedMinFacAndQuotientCostUpperBound m minFacCost +
          highBandDivisorGenerationBitCostUpperBound m
          ≤ (C_iter * C_call) * (m : ℝ) ^ ε +
              C_bit * (m : ℝ) ^ ε :=
            add_le_add (hRepeatedCost m hm)
              (hDivisorBits m hm)
      _ = C_package * (m : ℝ) ^ ε := by
            dsimp [C_package]
            ring
  exact hWork N Y H C_package
    (fun m =>
      highBandRepeatedMinFacAndQuotientCostUpperBound m minFacCost +
        highBandDivisorGenerationBitCostUpperBound m)
    hN hY hH hCpackage hPackageCost


/-! ### From subexponential bit-time to a real-power input-cost envelope -/

/-- Abstract form of the external minimum-factor machine guarantee: one fixed
machine has, for every k, a C_k * 2^(n/k) time bound as a function of input
bit length n. -/
def HighBandSubexponentialBitTime (time : ℕ → ℕ) : Prop :=
  ∀ k : ℕ, 1 ≤ k → ∃ C : ℕ, ∀ n : ℕ,
    time n ≤ C * 2 ^ (n / k)

/-- The bit length of Mathlib's binary natural-number encoding is exactly
Nat.size. -/
private theorem highBand_encodePosNum_length_eq_natSize :
    ∀ p : PosNum,
      (Computability.encodePosNum p).length = PosNum.natSize p
  | PosNum.one => rfl
  | PosNum.bit0 p => by
      simp [Computability.encodePosNum, PosNum.natSize,
        highBand_encodePosNum_length_eq_natSize p]
  | PosNum.bit1 p => by
      simp [Computability.encodePosNum, PosNum.natSize,
        highBand_encodePosNum_length_eq_natSize p]

private theorem highBand_encodeNum_length_eq_natSize :
    ∀ n : Num,
      (Computability.encodeNum n).length = Num.natSize n
  | Num.zero => rfl
  | Num.pos p => by
      simp [Computability.encodeNum, Num.natSize,
        highBand_encodePosNum_length_eq_natSize p]

theorem highBand_encodeNat_length_eq_size (m : ℕ) :
    (Computability.encodeNat m).length = Nat.size m := by
  change (Computability.encodeNum (m : Num)).length = Nat.size m
  rw [highBand_encodeNum_length_eq_natSize, Num.natSize_to_nat]
  rw [Num.to_of_nat]

/-- For positive m, the binary size is log₂(m)+1. -/
theorem highBand_nat_size_eq_log_two_add_one
    (m : ℕ) (hm : 0 < m) :
    Nat.size m = Nat.log 2 m + 1 := by
  have hlog_le : 2 ^ Nat.log 2 m ≤ m :=
    Nat.pow_log_le_self 2 (Nat.ne_of_gt hm)
  have hlog_lt_size : Nat.log 2 m < Nat.size m :=
    Nat.lt_size.mpr hlog_le
  have hsize_le :
      Nat.size m ≤ Nat.log 2 m + 1 :=
    Nat.size_le.mpr (Nat.lt_pow_succ_log_self (by decide) m)
  omega

/-- The power of two at the binary size of m is at most 2m. -/
theorem highBand_two_pow_size_le_two_mul
    (m : ℕ) (hm : 0 < m) :
    2 ^ Nat.size m ≤ 2 * m := by
  rw [highBand_nat_size_eq_log_two_add_one m hm, pow_succ]
  calc
    2 ^ Nat.log 2 m * 2 ≤ m * 2 :=
      Nat.mul_le_mul_right 2 (Nat.pow_log_le_self 2 (Nat.ne_of_gt hm))
    _ = 2 * m := by ring

/-- A single call to a machine with subexponential running time in its binary
input length has a pointwise m^epsilon bound. -/
theorem highBand_subexponential_bit_time_rpow_envelope
    (time : ℕ → ℕ) (htime : HighBandSubexponentialBitTime time)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_time : ℝ, 0 ≤ C_time ∧
      ∀ m : ℕ, 0 < m →
        (time (Nat.size m) : ℝ) ≤ C_time * (m : ℝ) ^ ε := by
  obtain ⟨k, hk⟩ := exists_nat_gt (1 / ε)
  have hkpos : 0 < k := by
    have hpos : (0 : ℝ) < (k : ℝ) :=
      lt_trans (one_div_pos.mpr hε) hk
    exact_mod_cast hpos
  have hkreal : (1 : ℝ) ≤ (k : ℝ) := by
    exact_mod_cast (show 1 ≤ k by omega)
  have hkinv_le_one : 1 / (k : ℝ) ≤ 1 := by
    apply (div_le_iff₀ (Nat.cast_pos.mpr hkpos)).2
    nlinarith
  have hkinv_le_ε : 1 / (k : ℝ) ≤ ε := by
    apply (div_le_iff₀ (Nat.cast_pos.mpr hkpos)).2
    have hmul : 1 ≤ (k : ℝ) * ε :=
      (div_le_iff₀ hε).mp hk.le
    nlinarith
  obtain ⟨C, hC⟩ := htime k (by omega)
  refine ⟨2 * (C : ℝ), by positivity, ?_⟩
  intro m hm
  have hmreal : (1 : ℝ) ≤ (m : ℝ) := by
    exact_mod_cast (show 1 ≤ m by omega)
  have hdiv :
      ((Nat.size m / k : ℕ) : ℝ) ≤
        (Nat.size m : ℝ) / (k : ℝ) :=
    Nat.cast_div_le
  have hbitPower :
      ((2 ^ (Nat.size m / k) : ℕ) : ℝ) ≤
        (2 : ℝ) ^ ((Nat.size m : ℝ) / (k : ℝ)) := by
    calc
      ((2 ^ (Nat.size m / k) : ℕ) : ℝ)
          = (2 : ℝ) ^ ((Nat.size m / k : ℕ) : ℝ) := by
              rw [Nat.cast_pow, ← Real.rpow_natCast]
              norm_num
      _ ≤ (2 : ℝ) ^ ((Nat.size m : ℝ) / (k : ℝ)) :=
        Real.rpow_le_rpow_of_exponent_le (by norm_num) hdiv
  have hcombine :
      (2 : ℝ) ^ ((Nat.size m : ℝ) / (k : ℝ)) =
        ((2 : ℝ) ^ (Nat.size m : ℝ)) ^ (1 / (k : ℝ)) := by
    rw [← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
    congr 1
    field_simp
  have hbase :
      (2 : ℝ) ^ (Nat.size m : ℝ) ≤ 2 * (m : ℝ) := by
    rw [Real.rpow_natCast]
    exact_mod_cast highBand_two_pow_size_le_two_mul m hm
  have hbasePow :
      ((2 : ℝ) ^ (Nat.size m : ℝ)) ^ (1 / (k : ℝ)) ≤
        (2 * (m : ℝ)) ^ (1 / (k : ℝ)) :=
    Real.rpow_le_rpow (by positivity) hbase (by positivity)
  have hsplit :
      (2 * (m : ℝ)) ^ (1 / (k : ℝ)) =
        (2 : ℝ) ^ (1 / (k : ℝ)) * (m : ℝ) ^ (1 / (k : ℝ)) :=
    Real.mul_rpow (by norm_num) (Nat.cast_nonneg m)
  have htwo :
      (2 : ℝ) ^ (1 / (k : ℝ)) ≤ 2 := by
    have h := Real.rpow_le_rpow_of_exponent_le
      (by norm_num : (1 : ℝ) ≤ 2) hkinv_le_one
    simpa only [Real.rpow_one] using h
  have hmexp :
      (m : ℝ) ^ (1 / (k : ℝ)) ≤ (m : ℝ) ^ ε :=
    Real.rpow_le_rpow_of_exponent_le hmreal hkinv_le_ε
  have hfinal :
      (2 * (m : ℝ)) ^ (1 / (k : ℝ)) ≤
        2 * (m : ℝ) ^ ε := by
    rw [hsplit]
    exact mul_le_mul htwo hmexp (by positivity) (by positivity)
  have htimeNat :
      time (Nat.size m) ≤ C * 2 ^ (Nat.size m / k) :=
    hC (Nat.size m)
  have htimeReal :
      (time (Nat.size m) : ℝ) ≤
        (C : ℝ) * ((2 ^ (Nat.size m / k) : ℕ) : ℝ) := by
    exact_mod_cast htimeNat
  calc
    (time (Nat.size m) : ℝ)
        ≤ (C : ℝ) * ((2 ^ (Nat.size m / k) : ℕ) : ℝ) :=
          htimeReal
    _ ≤ (C : ℝ) *
          ((2 : ℝ) ^ ((Nat.size m : ℝ) / (k : ℝ))) :=
      mul_le_mul_of_nonneg_left hbitPower (Nat.cast_nonneg C)
    _ = (C : ℝ) *
          (((2 : ℝ) ^ (Nat.size m : ℝ)) ^ (1 / (k : ℝ))) := by
      rw [hcombine]
    _ ≤ (C : ℝ) * ((2 * (m : ℝ)) ^ (1 / (k : ℝ))) :=
      mul_le_mul_of_nonneg_left hbasePow (Nat.cast_nonneg C)
    _ ≤ (C : ℝ) * (2 * (m : ℝ) ^ ε) :=
      mul_le_mul_of_nonneg_left hfinal (Nat.cast_nonneg C)
    _ = (2 * (C : ℝ)) * (m : ℝ) ^ ε := by ring

/-- The encoded single-call cost used by the high-band arithmetic ledger. -/
noncomputable def highBandEncodedMinFacTime
    (time : ℕ → ℕ) (m : ℕ) : ℝ :=
  (time (Nat.size m) : ℝ)

/-- The external subexponential bit-time hypothesis supplies exactly the
pointwise real-power cost input consumed by the high-band ledger. -/
theorem highBand_encoded_minFac_time_rpow_envelope
    (time : ℕ → ℕ) (htime : HighBandSubexponentialBitTime time)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_time : ℝ, 0 ≤ C_time ∧
      ∀ m : ℕ, 0 < m →
        highBandEncodedMinFacTime time m ≤ C_time * (m : ℝ) ^ ε := by
  obtain ⟨C_time, hC, hbound⟩ :=
    highBand_subexponential_bit_time_rpow_envelope time htime ε hε
  exact ⟨C_time, hC, hbound⟩


/-- The external single-call subexponential bit-time contract can be
instantiated directly in the high-band arithmetic work ledger. The remaining
machine-level task is still to compose repeated calls into one TM. -/
theorem highBand_factorization_work_eventually_balanced_log_count_of_subexponential_minFac_bit_time
    (time : ℕ → ℕ) (htime : HighBandSubexponentialBitTime time)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∃ C_iter C_log C_bit C_tau C_F : ℝ,
        0 ≤ C_iter ∧ 0 ≤ C_log ∧ 0 ≤ C_bit ∧ 0 ≤ C_tau ∧ 0 ≤ C_F ∧
          ∀ N Y : ℕ, ∀ H : ℝ,
            N₀ ≤ (N : ℝ) →
            Y ^ 30 ≤ N ^ 11 →
            (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
            highBandFactorizationWork N Y (highBandFiniteBandCount N)
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (fun m =>
                  highBandRepeatedMinFacAndQuotientCostUpperBound m
                    (highBandEncodedMinFacTime time) +
                    highBandDivisorGenerationBitCostUpperBound m) ≤
              (N : ℝ) ^ (3 / 10 : ℝ) *
                (18 * (Real.log (N : ℝ)) ^ 2 + 1) *
                  ((C_iter * (C_F + C_log) + C_bit) *
                      (2 * (N : ℝ)) ^ ε +
                    (3 / Real.log 2 * Real.log (N : ℝ)) *
                      (C_tau * (2 * (N : ℝ)) ^ ε)) := by
  obtain ⟨C_F, hCF, hMinFac⟩ :=
    highBand_encoded_minFac_time_rpow_envelope time htime (ε / 2)
      (by positivity)
  obtain ⟨N₀, hN₀, C_iter, C_log, C_bit, C_tau,
      hCiter, hClog, hCbit, hCtau, hWork⟩ :=
    highBand_factorization_work_eventually_balanced_log_count_of_minFac_quotient_and_divisor_bit_envelope
      ε hε
  refine ⟨N₀, hN₀, C_iter, C_log, C_bit, C_tau, C_F,
    hCiter, hClog, hCbit, hCtau, hCF, ?_⟩
  intro N Y H hN hY hH
  exact hWork N Y H C_F (highBandEncodedMinFacTime time)
    hN hY hH hCF hMinFac



/-- Exact finite Poisson identity on an arbitrary column interval.
This is the range-local form needed by the global assembly: the small
columns can be handled by the exact Bernoulli evaluation, while the
high-band harmonic/Poisson conversion is applied only on the complementary
large-column interval. No estimate or truncation is hidden in this identity. -/
theorem highBand_column_interval_finite_dyadic_poisson_identity
    (N A Y J : ℕ) (H : ℝ)
    (hA : 1 ≤ A) (hH : 3 / 2 ≤ H) :
    (∑ a ∈ Finset.Icc A Y,
      ∑ j ∈ Finset.range J,
        highBandColumnBandHarmonicSum N a H j) =
    ∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc A Y,
        highBandColumnBandLatticeSum N a H j := by
  calc
    (∑ a ∈ Finset.Icc A Y,
      ∑ j ∈ Finset.range J,
        highBandColumnBandHarmonicSum N a H j) =
      ∑ a ∈ Finset.Icc A Y,
        ∑ j ∈ Finset.range J,
          highBandColumnBandLatticeSum N a H j := by
            apply Finset.sum_congr rfl
            intro a ha
            apply Finset.sum_congr rfl
            intro j hj
            exact highBand_column_band_poisson_eq N a H j hH
              (le_trans hA (Finset.mem_Icc.mp ha).1)
    _ = ∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc A Y,
            highBandColumnBandLatticeSum N a H j := by
          rw [Finset.sum_comm]

/-- The all-column finite dyadic Poisson identity splits exactly at an
arbitrary positive small-column cutoff. The small-column piece and the
large-column piece are disjoint, and their sum is the original
all-column harmonic contribution. -/
theorem highBand_all_columns_harmonic_sum_split
    (N X₀ Y J : ℕ) (H : ℝ)
    (hX : 1 ≤ X₀) (hXY : X₀ ≤ Y) :
    (∑ a ∈ Finset.Icc 1 Y,
      ∑ j ∈ Finset.range J,
        highBandColumnBandHarmonicSum N a H j) =
      (∑ a ∈ Finset.Icc 1 (X₀ - 1),
        ∑ j ∈ Finset.range J,
          highBandColumnBandHarmonicSum N a H j) +
      (∑ a ∈ Finset.Icc X₀ Y,
        ∑ j ∈ Finset.range J,
          highBandColumnBandHarmonicSum N a H j) := by
  have hdisj :
      Finset.Icc 1 Y =
        Finset.Icc 1 (X₀ - 1) ∪ Finset.Icc X₀ Y := by
    ext a
    simp only [Finset.mem_Icc, Finset.mem_union]
    omega
  have hdisjoint :
      Disjoint (Finset.Icc 1 (X₀ - 1))
        (Finset.Icc X₀ Y) := by
    apply Finset.disjoint_left.mpr
    intro a ha hb
    have h₁ := (Finset.mem_Icc.mp ha).2
    have h₂ := (Finset.mem_Icc.mp hb).1
    omega
  rw [hdisj, Finset.sum_union hdisjoint]


/-- The arithmetic omitted-tail estimate is stable under a lower
column cutoff.  Unlike the signed full-range estimate, this is proved by
majorizing every retained column by the nonnegative full-range envelope. -/
theorem highBand_restricted_columns_arithmetic_tail_abs_le_inv :
    ∃ N₀ : ℝ, 1 ≤ N₀ ∧
      ∀ N Y A J : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) → 1 ≤ Y → Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        |∑ j ∈ Finset.range J,
          ∑ a ∈ (Finset.Icc 1 Y).filter (fun a => A ≤ a),
            highBandColumnBandArithmeticTail
              N a (9 * (Real.log (N : ℝ)) ^ 2) H j| ≤
          1 / (N : ℝ) := by
  obtain ⟨N₀, hN₀, hEnvelope⟩ :=
    highBand_arithmetic_actual_columns_tail_le_inv
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y A J H hN hY1 hY hH
  have hNreal : (1 : ℝ) ≤ (N : ℝ) := hN₀.trans hN
  have hH1 : 1 ≤ H :=
    (Real.one_le_rpow hNreal
      (by norm_num : 0 ≤ (1 / 15 : ℝ))).trans hH
  let E : ℕ → ℕ → ℝ := fun a j =>
    ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
      ((∑' n : ℕ,
        if (a : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) /
            (H * (2 : ℝ) ^ (j + 1)) ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
          |highBandKernel
            (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))|
        else 0) +
       (∑' n : ℕ,
        if (a : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) /
            (H * (2 : ℝ) ^ (j + 1)) ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
          |highBandKernel
            (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))|
        else 0))
  have hEfull :
      (∑ j ∈ Finset.range J, ∑ a ∈ Finset.Icc 1 Y, E a j) ≤
        1 / (N : ℝ) := by
    simpa [E] using hEnvelope N Y J H hN hY1 hY hH
  have hE_nonneg : ∀ a ∈ Finset.Icc 1 Y, ∀ j, 0 ≤ E a j := by
    intro a ha j
    dsimp [E]
    have ha0 : 0 ≤ (a : ℝ) := Nat.cast_nonneg _
    have hden : 0 ≤ H * (2 : ℝ) ^ (j + 1) := by positivity
    have hleft : 0 ≤ ∑' n : ℕ,
        if (a : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) /
            (H * (2 : ℝ) ^ (j + 1)) ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
          |highBandKernel
            (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))|
        else 0 := tsum_nonneg (fun n => by split_ifs <;> positivity)
    have hright : 0 ≤ ∑' n : ℕ,
        if (a : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) /
            (H * (2 : ℝ) ^ (j + 1)) ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
          |highBandKernel
            (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))|
        else 0 := tsum_nonneg (fun n => by split_ifs <;> positivity)
    exact mul_nonneg (div_nonneg ha0 hden) (add_nonneg hleft hright)
  have hrestricted :
      (∑ j ∈ Finset.range J,
        ∑ a ∈ (Finset.Icc 1 Y).filter (fun a => A ≤ a), E a j) ≤
      ∑ j ∈ Finset.range J, ∑ a ∈ Finset.Icc 1 Y, E a j := by
    apply Finset.sum_le_sum
    intro j hj
    apply Finset.sum_le_sum_of_subset_of_nonneg
    · exact Finset.filter_subset _ _
    · intro a ha hnot
      exact hE_nonneg a ha j
  have hcolumn :
      ∀ j ∈ Finset.range J,
        |∑ a ∈ (Finset.Icc 1 Y).filter (fun a => A ≤ a),
          highBandColumnBandArithmeticTail
            N a (9 * (Real.log (N : ℝ)) ^ 2) H j| ≤
        ∑ a ∈ (Finset.Icc 1 Y).filter (fun a => A ≤ a), E a j := by
    intro j hj
    calc
      |∑ a ∈ (Finset.Icc 1 Y).filter (fun a => A ≤ a),
          highBandColumnBandArithmeticTail
            N a (9 * (Real.log (N : ℝ)) ^ 2) H j|
          ≤ ∑ a ∈ (Finset.Icc 1 Y).filter (fun a => A ≤ a),
              |highBandColumnBandArithmeticTail
                N a (9 * (Real.log (N : ℝ)) ^ 2) H j| :=
            Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ a ∈ (Finset.Icc 1 Y).filter (fun a => A ≤ a), E a j := by
        apply Finset.sum_le_sum
        intro a ha
        exact highBand_column_band_arithmetic_tail_abs_le
          N a Y (9 * (Real.log (N : ℝ)) ^ 2) H j
          (Finset.mem_Icc.mp (Finset.mem_filter.mp ha).1).1
          (Finset.mem_Icc.mp (Finset.mem_filter.mp ha).1).2 hH1
  calc
    |∑ j ∈ Finset.range J,
        ∑ a ∈ (Finset.Icc 1 Y).filter (fun a => A ≤ a),
          highBandColumnBandArithmeticTail
            N a (9 * (Real.log (N : ℝ)) ^ 2) H j|
      ≤ ∑ j ∈ Finset.range J,
          |∑ a ∈ (Finset.Icc 1 Y).filter (fun a => A ≤ a),
            highBandColumnBandArithmeticTail
              N a (9 * (Real.log (N : ℝ)) ^ 2) H j| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ Finset.range J,
          ∑ a ∈ (Finset.Icc 1 Y).filter (fun a => A ≤ a), E a j := by
        apply Finset.sum_le_sum
        intro j hj
        exact hcolumn j hj
    _ ≤ 1 / (N : ℝ) := hrestricted.trans hEfull


/-- The high-column harmonic sum has the same once-per-product interior
representation as the restricted lattice sum, with only the signed
arithmetic tails left over. The interval form is used by the small/large
column split; the cutoff is not silently dropped. -/
theorem highBand_restricted_columns_harmonic_eq_pair_sum_add_arithmetic_tails
    (N Y A J : ℕ) (H : ℝ)
    (hA : 1 ≤ A) (hAY : A ≤ Y)
    (hH : 3 / 2 ≤ H)
    (hwindow :
      (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H < (N : ℝ)) :
    (∑ a ∈ Finset.Icc A Y,
      ∑ j ∈ Finset.range J,
        highBandColumnBandHarmonicSum N a H j) =
      (∑ j ∈ Finset.range J,
        ∑ p ∈ (highBandBandInteriorPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H
            (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) +
      (∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc A Y,
          highBandColumnBandArithmeticTail
            N a (9 * (Real.log (N : ℝ)) ^ 2) H j) := by
  classical
  have hset :
      Finset.Icc A Y =
        (Finset.Icc 1 Y).filter (fun a => A ≤ a) := by
    ext a
    simp only [Finset.mem_Icc, Finset.mem_filter]
    omega
  rw [highBand_column_interval_finite_dyadic_poisson_identity
    N A Y J H hA hH]
  rw [hset]
  exact highBand_restricted_columns_lattice_eq_pair_sum_add_arithmetic_tails
    N Y A J (9 * (Real.log (N : ℝ)) ^ 2) H
    (by positivity) hH hwindow

/-- The high-column harmonic-to-once-per-product replacement has eventual
error at most 1/N. This is the restricted counterpart of the all-column
harmonic bridge and is the interface needed to close the high-mode
spectral replacement after the small columns are handled separately. -/
theorem highBand_restricted_columns_harmonic_eq_pair_sum_error_le_inv :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N Y A J : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        1 ≤ Y → Y ^ 30 ≤ N ^ 11 →
        1 ≤ A → A ≤ Y →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        3 / 2 ≤ H →
        (Y : ℝ) * (9 * (Real.log (N : ℝ)) ^ 2) / H < (N : ℝ) →
      ∃ error : ℝ,
        (∑ a ∈ Finset.Icc A Y,
          ∑ j ∈ Finset.range J,
            highBandColumnBandHarmonicSum N a H j) =
          (∑ j ∈ Finset.range J,
            ∑ p ∈ (highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1),
              highBandPairKernelContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p) + error ∧
        |error| ≤ 1 / (N : ℝ) := by
  obtain ⟨Ntail, hNtail, htail⟩ :=
    highBand_restricted_columns_arithmetic_tail_abs_le_inv
  let N₀ := max Ntail 2
  have hN₀ : 2 ≤ N₀ := le_max_right _ _
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y A J H hN hY1 hY hA hAY hH hHpoisson hwindow
  have hNtail' : Ntail ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) hN
  have htailBound := htail N Y A J H hNtail' hY1 hY hH
  have hdecomp :=
    highBand_restricted_columns_harmonic_eq_pair_sum_add_arithmetic_tails
      N Y A J H hA hAY hHpoisson hwindow
  have hset :
      Finset.Icc A Y =
        (Finset.Icc 1 Y).filter (fun a => A ≤ a) := by
    ext a
    simp only [Finset.mem_Icc, Finset.mem_filter]
    omega
  refine ⟨
    ∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc A Y,
        highBandColumnBandArithmeticTail
          N a (9 * (Real.log (N : ℝ)) ^ 2) H j,
    hdecomp, ?_⟩
  simpa [hset] using htailBound

end ThreeTen
end DirichletDivisor
