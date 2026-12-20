module

public import DirichletDivisor.FrequencyLocalized.HighBandKernelTrapezoidError
public import DirichletDivisor.FrequencyLocalized.HighBandWindowCost

@[expose] public section

/-!
# The common high-band quadrature pair budget

The canonical trapezoidal rule needs the shared dyadic interior budget
J * |P_common| * Y/H to be at most N. This module derives that estimate
from the once-per-product factorization window and the divisor-function
subpower envelope. It does not charge a fresh product set for each band.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The once-per-product high-band dyadic pair budget is at most N for all
sufficiently large N at the balanced exponents. The proof uses the
N^(3/10) common-window count, Y/H <= N^(3/10), and a divisor-function
N^epsilon envelope; the remaining logarithmic factors are absorbed into
another N^epsilon. -/
theorem highBandDyadicPairBudget_le_self :
    ∃ C N₀ : ℝ, 0 ≤ C ∧ 2 ≤ N₀ ∧
      ∀ N Y : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        (highBandFiniteBandCount N : ℝ) *
          ((highBandFactorizationPairSet N Y
            (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) *
          ((Y : ℝ) / H) ≤ (N : ℝ) := by
  obtain ⟨Nwin, hNwin, hwindow⟩ :=
    highBand_common_window_radius_lt_self
  obtain ⟨Cτ, hCτ, hTau⟩ :=
    highBand_divisor_card_rpow_envelope (1 / 20 : ℝ) (by norm_num)
  obtain ⟨Clog, hClog, hLog⟩ :=
    highBand_log_add_one_sq_rpow_envelope (1 / 20 : ℝ) (by norm_num)
  let c : ℝ := 3 / Real.log 2
  let C : ℝ := 19 * c * Cτ * (2 : ℝ) ^ (1 / 20 : ℝ) * Clog ^ 2
  have hcpos : 0 < c := by
    dsimp [c]
    exact div_pos (by norm_num) (Real.log_pos (by norm_num))
  have hCτpos : 0 < Cτ := by
    have h := hTau 1 (by norm_num)
    norm_num at h
    linarith
  have hClogpos : 0 < Clog := by
    have h := hLog 1 (by norm_num)
    norm_num at h
    linarith
  have hCpos : 0 < C := by
    dsimp [C]
    positivity
  have hCnonneg : 0 ≤ C := hCpos.le
  let N₀ : ℝ := max Nwin (C ^ 4)
  have hN₀ : 2 ≤ N₀ := le_trans hNwin (le_max_left _ _)
  refine ⟨C, N₀, hCnonneg, hN₀, ?_⟩
  intro N Y H hN hY hH
  have hNwin' : Nwin ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) hN
  have hCfour : C ^ 4 ≤ (N : ℝ) :=
    le_trans (le_max_right _ _) hN
  have hN2 : 2 ≤ N := by
    exact_mod_cast (le_trans hNwin hNwin')
  have hN1 : 1 ≤ (N : ℝ) := by
    exact_mod_cast (show 1 ≤ N by omega)
  have hNpos : 0 < (N : ℝ) := lt_of_lt_of_le zero_lt_one hN1
  have hL0 : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg hN1
  have hL1 : 1 ≤ Real.log (N : ℝ) + 1 := by linarith
  let L : ℝ := Real.log (N : ℝ)
  let U : ℝ := 9 * L ^ 2
  have hwindowN : (Y : ℝ) * U / H < (N : ℝ) := by
    simpa [L, U] using hwindow N Y H hNwin' hY hH
  have hHpos : 0 < H :=
    lt_of_lt_of_le (Real.rpow_pos_of_pos hNpos _) hH
  have hJbound :
      (highBandFiniteBandCount N : ℝ) ≤ c * (L + 1) := by
    have hcount :=
      highBand_finite_band_count_add_one_le_log N hN2
    dsimp [c, L] at hcount ⊢
    calc
      (highBandFiniteBandCount N : ℝ)
          ≤ (highBandFiniteBandCount N : ℝ) + 1 := by linarith
      _ ≤ (3 / Real.log 2) * Real.log (N : ℝ) := hcount
      _ ≤ (3 / Real.log 2) * (Real.log (N : ℝ) + 1) := by
        exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have hlogPair :
      18 * L ^ 2 + 1 ≤ 19 * (L + 1) ^ 2 := by
    dsimp [L]
    nlinarith [sq_nonneg (Real.log (N : ℝ))]
  have hLogSq :
      (L + 1) ^ 2 ≤ Clog * (N : ℝ) ^ (1 / 20 : ℝ) := by
    exact hLog N (by omega)
  have hLogFour :
      (L + 1) ^ 4 ≤ Clog ^ 2 * (N : ℝ) ^ (1 / 10 : ℝ) := by
    calc
      (L + 1) ^ 4 = ((L + 1) ^ 2) ^ 2 := by ring
      _ ≤ (Clog * (N : ℝ) ^ (1 / 20 : ℝ)) ^ 2 := by
        exact mul_le_mul hLogSq hLogSq
          (sq_nonneg (L + 1)) (by positivity)
      _ = Clog ^ 2 * (N : ℝ) ^ (1 / 10 : ℝ) := by
        rw [mul_pow]
        congr 1
        rw [← Real.rpow_natCast, ← Real.rpow_mul hNpos.le]
        norm_num
  have hYcast : (Y : ℝ) ^ 30 ≤ (N : ℝ) ^ 11 := by
    exact_mod_cast hY
  have hYroot :
      ((Y : ℝ) ^ 30) ^ (1 / 30 : ℝ) ≤
        ((N : ℝ) ^ 11) ^ (1 / 30 : ℝ) :=
    Real.rpow_le_rpow (by positivity) hYcast (by norm_num)
  have hYrootLeft :
      ((Y : ℝ) ^ 30) ^ (1 / 30 : ℝ) = (Y : ℝ) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (Nat.cast_nonneg Y)]
    norm_num
  have hYrootRight :
      ((N : ℝ) ^ 11) ^ (1 / 30 : ℝ) =
        (N : ℝ) ^ (11 / 30 : ℝ) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (Nat.cast_nonneg N)]
    congr 1
    ring
  have hYbound : (Y : ℝ) ≤ (N : ℝ) ^ (11 / 30 : ℝ) := by
    rw [← hYrootLeft, hYrootRight]
    exact hYroot
  have hYoverH :
      (Y : ℝ) / H ≤ (N : ℝ) ^ (3 / 10 : ℝ) := by
    calc
      (Y : ℝ) / H ≤
          (N : ℝ) ^ (11 / 30 : ℝ) / H :=
        div_le_div_of_nonneg_right hYbound hHpos.le
      _ ≤ (N : ℝ) ^ (11 / 30 : ℝ) /
          (N : ℝ) ^ (1 / 15 : ℝ) :=
        div_le_div_of_nonneg_left
          (Real.rpow_nonneg hNpos.le _) (Real.rpow_pos_of_pos hNpos _) hH
      _ = (N : ℝ) ^ (3 / 10 : ℝ) := by
        rw [← Real.rpow_sub hNpos]
        congr 1
        norm_num
  let D : ℝ := Cτ * (2 * (N : ℝ)) ^ (1 / 20 : ℝ)
  have hDnonneg : 0 ≤ D := by positivity
  have hCallDivisor :
      ∀ m ∈ highBandFactorizationCalls N Y U H,
        ((m.divisors).card : ℝ) ≤ D := by
    intro m hm
    obtain ⟨hmpos, hmLt⟩ :=
      highBand_factorization_call_mem_interval N Y U H hm hwindowN
    have hmle : (m : ℝ) ≤ 2 * (N : ℝ) := by
      exact_mod_cast (Nat.le_of_lt hmLt)
    have hpow :
        (m : ℝ) ^ (1 / 20 : ℝ) ≤
          (2 * (N : ℝ)) ^ (1 / 20 : ℝ) :=
      Real.rpow_le_rpow (Nat.cast_nonneg m) hmle (by norm_num)
    calc
      ((m.divisors).card : ℝ)
          ≤ Cτ * (m : ℝ) ^ (1 / 20 : ℝ) := hTau m (Nat.ne_of_gt hmpos)
      _ ≤ D := by
        dsimp [D]
        exact mul_le_mul_of_nonneg_left hpow hCτ
  have hPairCard :
      ((highBandFactorizationPairSet N Y U H).card : ℝ) ≤
        (N : ℝ) ^ (3 / 10 : ℝ) *
          (18 * L ^ 2 + 1) * D := by
    have hD :
        ∀ m ∈ highBandFactorizationCalls N Y U H,
          (dYX Y (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1) m : ℝ) ≤ D := by
      intro m hm
      have hdx :
          (dYX Y (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1) m : ℝ) ≤
            ((m.divisors).card : ℝ) := by
        exact_mod_cast
          (dYX_le_divisor_card Y
            (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1) m)
      exact hdx.trans (hCallDivisor m hm)
    exact highBand_factorization_pair_card_le_balanced
      N Y H D hN2 hY hH hDnonneg (by simpa [U] using hD)
  have hJCard :
      (highBandFiniteBandCount N : ℝ) *
          ((highBandFactorizationPairSet N Y U H).card : ℝ) ≤
        c * (L + 1) *
          ((N : ℝ) ^ (3 / 10 : ℝ) *
            (19 * (L + 1) ^ 2) * D) := by
    calc
      (highBandFiniteBandCount N : ℝ) *
          ((highBandFactorizationPairSet N Y U H).card : ℝ)
        ≤ c * (L + 1) *
            ((highBandFactorizationPairSet N Y U H).card : ℝ) :=
          mul_le_mul_of_nonneg_right hJbound (by positivity)
      _ ≤ c * (L + 1) *
            ((N : ℝ) ^ (3 / 10 : ℝ) *
              (18 * L ^ 2 + 1) * D) :=
          mul_le_mul_of_nonneg_left hPairCard (by positivity)
      _ ≤ c * (L + 1) *
            ((N : ℝ) ^ (3 / 10 : ℝ) *
              (19 * (L + 1) ^ 2) * D) := by
          apply mul_le_mul_of_nonneg_left
          calc
            (N : ℝ) ^ (3 / 10 : ℝ) *
                (18 * L ^ 2 + 1) * D
              = ((N : ℝ) ^ (3 / 10 : ℝ) * D) *
                  (18 * L ^ 2 + 1) := by ring
            _ ≤ ((N : ℝ) ^ (3 / 10 : ℝ) * D) *
                  (19 * (L + 1) ^ 2) :=
              mul_le_mul_of_nonneg_left hlogPair (by positivity)
            _ = (N : ℝ) ^ (3 / 10 : ℝ) *
                  (19 * (L + 1) ^ 2) * D := by ring
          positivity
  have hYoverH0 : 0 ≤ (Y : ℝ) / H :=
    div_nonneg (Nat.cast_nonneg _) hHpos.le
  have hBudgetCore :
      (highBandFiniteBandCount N : ℝ) *
          ((highBandFactorizationPairSet N Y U H).card : ℝ) *
            ((Y : ℝ) / H) ≤ C * (N : ℝ) ^ (3 / 4 : ℝ) := by
    calc
      (highBandFiniteBandCount N : ℝ) *
          ((highBandFactorizationPairSet N Y U H).card : ℝ) *
            ((Y : ℝ) / H)
        ≤ c * (L + 1) *
            ((N : ℝ) ^ (3 / 10 : ℝ) *
              (19 * (L + 1) ^ 2) * D) *
            ((Y : ℝ) / H) :=
          mul_le_mul_of_nonneg_right hJCard hYoverH0
      _ ≤ c * (L + 1) *
            ((N : ℝ) ^ (3 / 10 : ℝ) *
              (19 * (L + 1) ^ 2) * D) *
            (N : ℝ) ^ (3 / 10 : ℝ) :=
          mul_le_mul_of_nonneg_left hYoverH (by positivity)
      _ = 19 * c * D *
          ((N : ℝ) ^ (3 / 10 : ℝ) *
            (N : ℝ) ^ (3 / 10 : ℝ)) *
          (L + 1) ^ 3 := by ring
      _ ≤ 19 * c * D *
          ((N : ℝ) ^ (3 / 10 : ℝ) *
            (N : ℝ) ^ (3 / 10 : ℝ)) *
          (L + 1) ^ 4 := by
          apply mul_le_mul_of_nonneg_left
          · calc
              (L + 1) ^ 3 = (L + 1) ^ 2 * (L + 1) := by ring
              _ ≤ (L + 1) ^ 2 * (L + 1) ^ 2 :=
                mul_le_mul_of_nonneg_left hL1 (sq_nonneg _)
              _ = (L + 1) ^ 4 := by ring
          · positivity
      _ ≤ 19 * c * D *
          ((N : ℝ) ^ (3 / 10 : ℝ) *
            (N : ℝ) ^ (3 / 10 : ℝ)) *
          (Clog ^ 2 * (N : ℝ) ^ (1 / 10 : ℝ)) :=
        mul_le_mul_of_nonneg_left hLogFour (by positivity)
      _ = C * (N : ℝ) ^ (3 / 4 : ℝ) := by
        dsimp [C, D]
        have h2Npow :
            (2 * (N : ℝ)) ^ (1 / 20 : ℝ) =
              (2 : ℝ) ^ (1 / 20 : ℝ) *
                (N : ℝ) ^ (1 / 20 : ℝ) :=
          Real.mul_rpow (by norm_num) hNpos.le
        rw [h2Npow]
        rw [← Real.rpow_add hNpos]
        rw [← Real.rpow_add hNpos]
        rw [← Real.rpow_add hNpos]
        congr 1
        norm_num
  have hrootC : C ≤ (N : ℝ) ^ (1 / 4 : ℝ) := by
    have hrootAux :
        (C ^ 4) ^ (1 / 4 : ℝ) ≤ (N : ℝ) ^ (1 / 4 : ℝ) :=
      Real.rpow_le_rpow (pow_nonneg hCnonneg 4) hCfour (by norm_num)
    have hrootEq :
        (C ^ 4) ^ (1 / 4 : ℝ) = C := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hCpos.le]
      norm_num
    rw [hrootEq] at hrootAux
    exact hrootAux
  calc
    (highBandFiniteBandCount N : ℝ) *
        ((highBandFactorizationPairSet N Y U H).card : ℝ) *
          ((Y : ℝ) / H)
      ≤ C * (N : ℝ) ^ (3 / 4 : ℝ) := hBudgetCore
    _ ≤ (N : ℝ) ^ (1 / 4 : ℝ) *
          (N : ℝ) ^ (3 / 4 : ℝ) :=
      mul_le_mul_of_nonneg_right hrootC
        (Real.rpow_nonneg hNpos.le _)
    _ = (N : ℝ) := by
      rw [← Real.rpow_add hNpos]
      congr 1
      norm_num



/-- End-to-end analytic discretization theorem for the balanced high-band
interior. The divisor-function envelope proves the shared pair budget
automatically, so the canonical ceiling(256 log² N) trapezoidal quadrature
has total error at most 1/N. The only remaining work is certified
bit-complexity evaluation of the sample values. -/
theorem highBandDyadicInteriorPairSet_trapezoid_error_le_inv :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N Y : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        |(∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1)),
              highBandPairKernelContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p) -
          (∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1)),
              highBandPairKernelApproxContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p
                (highBandKernelTrapezoidValue
                  (highBandKernelDyadicNodeCount (N : ℝ))))| ≤
          1 / (N : ℝ) := by
  obtain ⟨C, N₀, hC, hN₀, hBudget⟩ :=
    highBandDyadicPairBudget_le_self
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y H hN hY hH
  have hNpos : 0 < (N : ℝ) := by
    have hN2 : 2 ≤ (N : ℝ) := le_trans hN₀ hN
    linarith
  have hHpos : 0 < H :=
    lt_of_lt_of_le (Real.rpow_pos_of_pos hNpos (1 / 15 : ℝ)) hH
  have hpairBudget :
      (highBandFiniteBandCount N : ℝ) *
        ((highBandFactorizationPairSet N Y
          (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) *
          ((Y : ℝ) / H) ≤ (N : ℝ) := by
    exact hBudget N Y H hN hY hH
  exact highBandDyadicInteriorPairSet_trapezoid_error_le_inv_of_pair_budget
    N Y H (highBandFiniteBandCount N) hN hHpos hpairBudget



/-- The complete high-band dyadic interior quadrature error is at most
1/N for all sufficiently large N, with no remaining pair-budget premise.
The proof combines the once-per-product divisor count with the canonical
ceil(256 log² N) Fourier trapezoidal rule. -/
theorem highBandDyadicInterior_trapezoid_error_le_inv :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N Y : ℕ, ∀ H : ℝ,
        N₀ ≤ (N : ℝ) →
        Y ^ 30 ≤ N ^ 11 →
        (N : ℝ) ^ (1 / 15 : ℝ) ≤ H →
        |(∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1)),
              highBandPairKernelContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p) -
          (∑ j ∈ Finset.range (highBandFiniteBandCount N),
            ∑ p ∈ highBandBandInteriorPairSet N Y
                (9 * (Real.log (N : ℝ)) ^ 2) H
                (H * (2 : ℝ) ^ (j + 1)),
              highBandPairKernelApproxContribution (N : ℝ)
                (H * (2 : ℝ) ^ (j + 1)) p
                (highBandKernelTrapezoidValue
                  (highBandKernelDyadicNodeCount (N : ℝ))))| ≤
          1 / (N : ℝ) := by
  obtain ⟨C, Npair, hC, hNpair, hPairBudget⟩ :=
    highBandDyadicPairBudget_le_self
  let N₀ : ℝ := max Npair highBandKernelTrapezoidN0
  have hN₀ : 2 ≤ N₀ :=
    le_trans hNpair (le_max_left _ _)
  refine ⟨N₀, hN₀, ?_⟩
  intro N Y H hN hY hH
  have hNpair' : Npair ≤ (N : ℝ) :=
    le_trans (le_max_left _ _) hN
  have hTrapezoid' : highBandKernelTrapezoidN0 ≤ (N : ℝ) :=
    le_trans (le_max_right _ _) hN
  have hNreal : 0 < (N : ℝ) := by
    exact lt_of_lt_of_le (by norm_num) (le_trans hN₀ hN)
  have hHpos : 0 < H :=
    lt_of_lt_of_le (Real.rpow_pos_of_pos hNreal _) hH
  have hBudget :
      (highBandFiniteBandCount N : ℝ) *
        ((highBandFactorizationPairSet N Y
          (9 * (Real.log (N : ℝ)) ^ 2) H).card : ℝ) *
          ((Y : ℝ) / H) ≤ (N : ℝ) :=
    hPairBudget N Y H hNpair' hY hH
  exact highBandDyadicInteriorPairSet_trapezoid_error_le_inv_of_pair_budget
    N Y H (highBandFiniteBandCount N)
    hTrapezoid' hHpos hBudget

end ThreeTen
end DirichletDivisor
