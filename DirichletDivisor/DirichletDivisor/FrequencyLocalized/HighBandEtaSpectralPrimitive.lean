module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaFourierCoefficients

@[expose] public section

/-!
# Spectral primitive: stretched-exponential Fourier tails

The Fourier coefficients of the period-two normalized Gevrey bump decay like
exp(-sqrt(2|n|)).  This module isolates a useful tail estimate: once the
frequency lies above a cutoff L, its coefficient is bounded by
exp(-sqrt(L)) times a reciprocal-square majorant.  The same statement holds
on both sides of the integer spectrum.  It is the first uniform estimate
needed to replace the quadratic-size left-grid primitive by a logarithmic
Fourier truncation.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- For L ≤ n, split the available stretched-exponential decay into a
cutoff factor exp(-sqrt(L)) and a summable residual exp(-sqrt(n)/3). -/
theorem highBandEtaFourier_sqrt_split
    (L n : ℕ) (hLn : L ≤ n) :
    Real.sqrt (2 * (n : ℝ)) ≥
      Real.sqrt (L : ℝ) + Real.sqrt (n : ℝ) / 3 := by
  have hLnR : (L : ℝ) ≤ (n : ℝ) := by exact_mod_cast hLn
  have hn : 0 ≤ (n : ℝ) := by positivity
  have hsqrt2 : (4 / 3 : ℝ) ≤ Real.sqrt 2 := by
    have hsquare := Real.sq_sqrt (show (0 : ℝ) ≤ 2 by norm_num)
    have hsquare' : (4 / 3 : ℝ) ^ 2 ≤ 2 := by norm_num
    nlinarith [Real.sqrt_nonneg (2 : ℝ), hsquare]
  have hsqrtmul :
      Real.sqrt (2 * (n : ℝ)) =
        Real.sqrt 2 * Real.sqrt (n : ℝ) := by
    rw [Real.sqrt_mul (show (0 : ℝ) ≤ (2 : ℝ) by norm_num)]
  have hroot : Real.sqrt (L : ℝ) ≤ Real.sqrt (n : ℝ) :=
    Real.sqrt_le_sqrt hLnR
  rw [hsqrtmul]
  calc
    Real.sqrt 2 * Real.sqrt (n : ℝ)
        ≥ (4 / 3 : ℝ) * Real.sqrt (n : ℝ) :=
          mul_le_mul_of_nonneg_right hsqrt2 (Real.sqrt_nonneg _)
    _ ≥ Real.sqrt (L : ℝ) + Real.sqrt (n : ℝ) / 3 := by
          nlinarith [hroot]

/-- Positive-frequency Fourier coefficients have a reciprocal-square
majorant, with the cutoff dependence isolated as exp(-sqrt(L)). -/
theorem highBandEtaFourierCoeff_pos_cutoff_bound_eventually
    (L : ℕ) :
    ∀ᶠ n : ℕ in Filter.atTop,
      L ≤ n →
        ‖highBandEtaPeriodicFourierCoeff (n : ℤ)‖ ≤
          2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
            (((n : ℝ) ^ 2)⁻¹) := by
  have hdecay :=
    highBand_exp_neg_sqrt_nat_le_inv_sq_eventually
      (1 / 3 : ℝ) (by norm_num)
  filter_upwards [hdecay] with n hn hLn
  have hcoeff := highBandEtaPeriodicFourierCoeff_norm_le (n : ℤ)
  have habs : |((n : ℤ) : ℝ)| = (n : ℝ) :=
    abs_of_nonneg (by positivity)
  rw [habs] at hcoeff
  have hsplit := highBandEtaFourier_sqrt_split L n hLn
  have hexp :
      Real.exp (-Real.sqrt (2 * (n : ℝ))) ≤
        Real.exp (-Real.sqrt (L : ℝ)) *
          Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by
    calc
      Real.exp (-Real.sqrt (2 * (n : ℝ)))
          ≤ Real.exp (-Real.sqrt (L : ℝ) -
              (1 / 3 : ℝ) * Real.sqrt (n : ℝ)) :=
            Real.exp_le_exp.mpr (by nlinarith [hsplit])
      _ = Real.exp (-Real.sqrt (L : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by
            rw [← Real.exp_add]
            congr 1
            ring
  calc
    ‖highBandEtaPeriodicFourierCoeff (n : ℤ)‖
        ≤ 2 ^ 15 * Real.exp (-Real.sqrt (2 * (n : ℝ))) := hcoeff
    _ ≤ 2 ^ 15 *
          (Real.exp (-Real.sqrt (L : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ))) :=
          mul_le_mul_of_nonneg_left hexp (by positivity)
    _ ≤ 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
          (((n : ℝ) ^ 2)⁻¹) := by
          calc
            2 ^ 15 *
                (Real.exp (-Real.sqrt (L : ℝ)) *
                  Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)))
                = (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
                    Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by ring
            _ ≤ (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
                  (((n : ℝ) ^ 2)⁻¹) :=
              mul_le_mul_of_nonneg_left hn
                (mul_nonneg (by positivity)
                  (Real.exp_pos (-Real.sqrt (L : ℝ))).le)
            _ = 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
                  (((n : ℝ) ^ 2)⁻¹) := by ring

/-- Negative-frequency Fourier coefficients satisfy the same cutoff
majorant. -/
theorem highBandEtaFourierCoeff_neg_cutoff_bound_eventually
    (L : ℕ) :
    ∀ᶠ n : ℕ in Filter.atTop,
      L ≤ n →
        ‖highBandEtaPeriodicFourierCoeff (-(n : ℤ))‖ ≤
          2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
            (((n : ℝ) ^ 2)⁻¹) := by
  have hdecay :=
    highBand_exp_neg_sqrt_nat_le_inv_sq_eventually
      (1 / 3 : ℝ) (by norm_num)
  filter_upwards [hdecay] with n hn hLn
  have hcoeff := highBandEtaPeriodicFourierCoeff_norm_le (-(n : ℤ))
  have habs : |((-(n : ℤ) : ℤ) : ℝ)| = (n : ℝ) := by
    rw [Int.cast_neg, abs_neg]
    exact abs_of_nonneg (by positivity)
  rw [habs] at hcoeff
  have hsplit := highBandEtaFourier_sqrt_split L n hLn
  have hexp :
      Real.exp (-Real.sqrt (2 * (n : ℝ))) ≤
        Real.exp (-Real.sqrt (L : ℝ)) *
          Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by
    calc
      Real.exp (-Real.sqrt (2 * (n : ℝ)))
          ≤ Real.exp (-Real.sqrt (L : ℝ) -
              (1 / 3 : ℝ) * Real.sqrt (n : ℝ)) :=
            Real.exp_le_exp.mpr (by nlinarith [hsplit])
      _ = Real.exp (-Real.sqrt (L : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by
            rw [← Real.exp_add]
            congr 1
            ring
  calc
    ‖highBandEtaPeriodicFourierCoeff (-(n : ℤ))‖
        ≤ 2 ^ 15 * Real.exp (-Real.sqrt (2 * (n : ℝ))) := hcoeff
    _ ≤ 2 ^ 15 *
          (Real.exp (-Real.sqrt (L : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ))) :=
          mul_le_mul_of_nonneg_left hexp (by positivity)
    _ ≤ 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
          (((n : ℝ) ^ 2)⁻¹) := by
          calc
            2 ^ 15 *
                (Real.exp (-Real.sqrt (L : ℝ)) *
                  Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)))
                = (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
                    Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by ring
            _ ≤ (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
                  (((n : ℝ) ^ 2)⁻¹) := by
              exact mul_le_mul_of_nonneg_left hn
                (mul_nonneg (by positivity)
                  (Real.exp_pos (-Real.sqrt (L : ℝ))).le)
            _ = 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
                  (((n : ℝ) ^ 2)⁻¹) := by ring


/-- The complete two-sided Fourier tail above L is dominated by a
summable reciprocal-square series, uniformly once L exceeds the fixed
stretched-exponential threshold. -/
theorem highBandEtaFourierCoeff_twoSided_tail_sum_bound :
    ∃ N₀ : ℕ, ∀ L : ℕ, N₀ ≤ L →
      (∑' k : ℕ,
        (‖highBandEtaPeriodicFourierCoeff ((L + 1 + k : ℕ) : ℤ)‖ +
        ‖highBandEtaPeriodicFourierCoeff (-((L + 1 + k : ℕ) : ℤ))‖)) ≤
      ∑' k : ℕ,
        (2 ^ 16 * Real.exp (-Real.sqrt (L : ℝ))) *
          (((k + 1 : ℝ) ^ 2)⁻¹) := by
  have hdecay :=
    highBand_exp_neg_sqrt_nat_le_inv_sq_eventually
      (1 / 3 : ℝ) (by norm_num)
  obtain ⟨N₀, hN₀⟩ := Filter.eventually_atTop.1 hdecay
  refine ⟨N₀, ?_⟩
  intro L hL
  let A : ℝ := 2 ^ 16 * Real.exp (-Real.sqrt (L : ℝ))
  let f : ℕ → ℝ := fun k =>
    ‖highBandEtaPeriodicFourierCoeff ((L + 1 + k : ℕ) : ℤ)‖ +
      ‖highBandEtaPeriodicFourierCoeff (-((L + 1 + k : ℕ) : ℤ))‖
  let g : ℕ → ℝ := fun k =>
    A * (((k + 1 : ℝ) ^ 2)⁻¹)
  have hbase0 : Summable (fun k : ℕ => ((k : ℝ) ^ 2)⁻¹) :=
    Real.summable_nat_pow_inv.mpr (by norm_num : 1 < 2)
  have hbase : Summable (fun k : ℕ => (((k + 1 : ℝ) ^ 2)⁻¹)) := by
    simpa [Nat.cast_add, Nat.cast_one] using
      (_root_.summable_nat_add_iff 1).2 hbase0
  have hmajor : Summable g := by
    dsimp [g]
    exact hbase.mul_left A
  have hpoint : ∀ k : ℕ, f k ≤ g k := by
    intro k
    let m : ℕ := L + 1 + k
    have hLm : L ≤ m := by
      dsimp [m]
      omega
    have hN₀m : N₀ ≤ m := by
      dsimp [m]
      omega
    have hdecaym := hN₀ m hN₀m
    have hcoeffPos :=
      highBandEtaPeriodicFourierCoeff_norm_le (m : ℤ)
    have habsPos : |((m : ℤ) : ℝ)| = (m : ℝ) :=
      abs_of_nonneg (by positivity)
    rw [habsPos] at hcoeffPos
    have hcoeffNeg :=
      highBandEtaPeriodicFourierCoeff_norm_le (-(m : ℤ))
    have habsNeg : |((-(m : ℤ) : ℤ) : ℝ)| = (m : ℝ) := by
      rw [Int.cast_neg, abs_neg]
      exact abs_of_nonneg (by positivity)
    rw [habsNeg] at hcoeffNeg
    have hsplit := highBandEtaFourier_sqrt_split L m hLm
    have hexp :
        Real.exp (-Real.sqrt (2 * (m : ℝ))) ≤
          Real.exp (-Real.sqrt (L : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (m : ℝ)) := by
      calc
        Real.exp (-Real.sqrt (2 * (m : ℝ)))
            ≤ Real.exp (-Real.sqrt (L : ℝ) -
                (1 / 3 : ℝ) * Real.sqrt (m : ℝ)) :=
              Real.exp_le_exp.mpr (by nlinarith [hsplit])
        _ = Real.exp (-Real.sqrt (L : ℝ)) *
              Real.exp (-(1 / 3 : ℝ) * Real.sqrt (m : ℝ)) := by
              rw [← Real.exp_add]
              congr 1
              ring
    have hcoeffPosCut :
        ‖highBandEtaPeriodicFourierCoeff (m : ℤ)‖ ≤
          2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
            (((m : ℝ) ^ 2)⁻¹) := by
      calc
        ‖highBandEtaPeriodicFourierCoeff (m : ℤ)‖
            ≤ 2 ^ 15 * Real.exp (-Real.sqrt (2 * (m : ℝ))) :=
              hcoeffPos
        _ ≤ 2 ^ 15 *
              (Real.exp (-Real.sqrt (L : ℝ)) *
                Real.exp (-(1 / 3 : ℝ) * Real.sqrt (m : ℝ))) :=
              mul_le_mul_of_nonneg_left hexp (by positivity)
        _ = (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
              Real.exp (-(1 / 3 : ℝ) * Real.sqrt (m : ℝ)) := by ring
        _ ≤ (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
              (((m : ℝ) ^ 2)⁻¹) :=
              mul_le_mul_of_nonneg_left hdecaym
                (mul_nonneg (by positivity)
                  (Real.exp_pos (-Real.sqrt (L : ℝ))).le)
        _ = 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
              (((m : ℝ) ^ 2)⁻¹) := by ring
    have hcoeffNegCut :
        ‖highBandEtaPeriodicFourierCoeff (-(m : ℤ))‖ ≤
          2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
            (((m : ℝ) ^ 2)⁻¹) := by
      calc
        ‖highBandEtaPeriodicFourierCoeff (-(m : ℤ))‖
            ≤ 2 ^ 15 * Real.exp (-Real.sqrt (2 * (m : ℝ))) :=
              hcoeffNeg
        _ ≤ 2 ^ 15 *
              (Real.exp (-Real.sqrt (L : ℝ)) *
                Real.exp (-(1 / 3 : ℝ) * Real.sqrt (m : ℝ))) :=
              mul_le_mul_of_nonneg_left hexp (by positivity)
        _ = (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
              Real.exp (-(1 / 3 : ℝ) * Real.sqrt (m : ℝ)) := by ring
        _ ≤ (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
              (((m : ℝ) ^ 2)⁻¹) :=
              mul_le_mul_of_nonneg_left hdecaym
                (mul_nonneg (by positivity)
                  (Real.exp_pos (-Real.sqrt (L : ℝ))).le)
        _ = 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
              (((m : ℝ) ^ 2)⁻¹) := by ring
    have hkLE : (k : ℝ) + 1 ≤ (m : ℝ) := by
      have hkLE' : k + 1 ≤ m := by
        dsimp [m]
        omega
      exact_mod_cast hkLE'
    have hsqLE :
        ((k + 1 : ℝ) ^ 2) ≤ (m : ℝ) ^ 2 := by
      have hknonneg : 0 ≤ (k + 1 : ℝ) := by positivity
      have hmnonneg : 0 ≤ (m : ℝ) := by positivity
      nlinarith
    have hinvLE :
        (((m : ℝ) ^ 2)⁻¹) ≤ (((k + 1 : ℝ) ^ 2)⁻¹) :=
      inv_anti₀ (by positivity) hsqLE
    have hposShift :
        ‖highBandEtaPeriodicFourierCoeff (m : ℤ)‖ ≤
          2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
            (((k + 1 : ℝ) ^ 2)⁻¹) :=
      le_trans hcoeffPosCut
        (mul_le_mul_of_nonneg_left hinvLE (by positivity))
    have hnegShift :
        ‖highBandEtaPeriodicFourierCoeff (-(m : ℤ))‖ ≤
          2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
            (((k + 1 : ℝ) ^ 2)⁻¹) :=
      le_trans hcoeffNegCut
        (mul_le_mul_of_nonneg_left hinvLE (by positivity))
    dsimp [f, g, A, m]
    calc
      ‖highBandEtaPeriodicFourierCoeff ((L + 1 + k : ℕ) : ℤ)‖ +
          ‖highBandEtaPeriodicFourierCoeff (-((L + 1 + k : ℕ) : ℤ))‖
        ≤ 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
              (((k + 1 : ℝ) ^ 2)⁻¹) +
            2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
              (((k + 1 : ℝ) ^ 2)⁻¹) :=
          add_le_add hposShift hnegShift
      _ = 2 ^ 16 * Real.exp (-Real.sqrt (L : ℝ)) *
            (((k + 1 : ℝ) ^ 2)⁻¹) := by ring
  have hf : Summable f :=
    Summable.of_nonneg_of_le
      (fun k => add_nonneg (norm_nonneg _) (norm_nonneg _))
      hpoint hmajor
  have hsum := Summable.tsum_le_tsum hpoint hf hmajor
  first
    | exact hsum
    | (simp only [f, g, A] at hsum; exact hsum)
    | simpa only [f, g, A] using hsum


/-- Uniform positive-frequency cutoff bound. The threshold N₀ depends only
on the underlying stretched-exponential-to-reciprocal-square estimate, not
on the selected cutoff L. -/
theorem highBandEtaFourierCoeff_pos_cutoff_bound_uniform :
    ∃ N₀ : ℕ, ∀ L : ℕ, N₀ ≤ L →
      ∀ n : ℕ, L ≤ n →
        ‖highBandEtaPeriodicFourierCoeff (n : ℤ)‖ ≤
          2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
            (((n : ℝ) ^ 2)⁻¹) := by
  have hdecay :=
    highBand_exp_neg_sqrt_nat_le_inv_sq_eventually
      (1 / 3 : ℝ) (by norm_num)
  obtain ⟨N₀, hN₀⟩ := Filter.eventually_atTop.1 hdecay
  refine ⟨N₀, ?_⟩
  intro L hL n hn
  have hdecayn := hN₀ n (le_trans hL hn)
  have hcoeff := highBandEtaPeriodicFourierCoeff_norm_le (n : ℤ)
  have habs : |((n : ℤ) : ℝ)| = (n : ℝ) :=
    abs_of_nonneg (by positivity)
  rw [habs] at hcoeff
  have hsplit := highBandEtaFourier_sqrt_split L n hn
  have hexp :
      Real.exp (-Real.sqrt (2 * (n : ℝ))) ≤
        Real.exp (-Real.sqrt (L : ℝ)) *
          Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by
    calc
      Real.exp (-Real.sqrt (2 * (n : ℝ)))
          ≤ Real.exp (-Real.sqrt (L : ℝ) -
              (1 / 3 : ℝ) * Real.sqrt (n : ℝ)) :=
            Real.exp_le_exp.mpr (by nlinarith [hsplit])
      _ = Real.exp (-Real.sqrt (L : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by
            rw [← Real.exp_add]
            congr 1
            ring
  calc
    ‖highBandEtaPeriodicFourierCoeff (n : ℤ)‖
        ≤ 2 ^ 15 * Real.exp (-Real.sqrt (2 * (n : ℝ))) := hcoeff
    _ ≤ 2 ^ 15 *
          (Real.exp (-Real.sqrt (L : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ))) :=
          mul_le_mul_of_nonneg_left hexp (by positivity)
    _ ≤ 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
          (((n : ℝ) ^ 2)⁻¹) := by
          calc
            2 ^ 15 *
                (Real.exp (-Real.sqrt (L : ℝ)) *
                  Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)))
                = (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
                    Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by ring
            _ ≤ (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
                  (((n : ℝ) ^ 2)⁻¹) :=
              mul_le_mul_of_nonneg_left hdecayn
                (mul_nonneg (by positivity)
                  (Real.exp_pos (-Real.sqrt (L : ℝ))).le)
            _ = 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
                  (((n : ℝ) ^ 2)⁻¹) := by ring

/-- Uniform negative-frequency cutoff bound with the same threshold N₀. -/
theorem highBandEtaFourierCoeff_neg_cutoff_bound_uniform :
    ∃ N₀ : ℕ, ∀ L : ℕ, N₀ ≤ L →
      ∀ n : ℕ, L ≤ n →
        ‖highBandEtaPeriodicFourierCoeff (-(n : ℤ))‖ ≤
          2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
            (((n : ℝ) ^ 2)⁻¹) := by
  have hdecay :=
    highBand_exp_neg_sqrt_nat_le_inv_sq_eventually
      (1 / 3 : ℝ) (by norm_num)
  obtain ⟨N₀, hN₀⟩ := Filter.eventually_atTop.1 hdecay
  refine ⟨N₀, ?_⟩
  intro L hL n hn
  have hdecayn := hN₀ n (le_trans hL hn)
  have hcoeff := highBandEtaPeriodicFourierCoeff_norm_le (-(n : ℤ))
  have habs : |((-(n : ℤ) : ℤ) : ℝ)| = (n : ℝ) := by
    rw [Int.cast_neg, abs_neg]
    exact abs_of_nonneg (by positivity)
  rw [habs] at hcoeff
  have hsplit := highBandEtaFourier_sqrt_split L n hn
  have hexp :
      Real.exp (-Real.sqrt (2 * (n : ℝ))) ≤
        Real.exp (-Real.sqrt (L : ℝ)) *
          Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by
    calc
      Real.exp (-Real.sqrt (2 * (n : ℝ)))
          ≤ Real.exp (-Real.sqrt (L : ℝ) -
              (1 / 3 : ℝ) * Real.sqrt (n : ℝ)) :=
            Real.exp_le_exp.mpr (by nlinarith [hsplit])
      _ = Real.exp (-Real.sqrt (L : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by
            rw [← Real.exp_add]
            congr 1
            ring
  calc
    ‖highBandEtaPeriodicFourierCoeff (-(n : ℤ))‖
        ≤ 2 ^ 15 * Real.exp (-Real.sqrt (2 * (n : ℝ))) := hcoeff
    _ ≤ 2 ^ 15 *
          (Real.exp (-Real.sqrt (L : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ))) :=
          mul_le_mul_of_nonneg_left hexp (by positivity)
    _ ≤ 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
          (((n : ℝ) ^ 2)⁻¹) := by
          calc
            2 ^ 15 *
                (Real.exp (-Real.sqrt (L : ℝ)) *
                  Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)))
                = (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
                    Real.exp (-(1 / 3 : ℝ) * Real.sqrt (n : ℝ)) := by ring
            _ ≤ (2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ))) *
                  (((n : ℝ) ^ 2)⁻¹) :=
              mul_le_mul_of_nonneg_left hdecayn
                (mul_nonneg (by positivity)
                  (Real.exp_pos (-Real.sqrt (L : ℝ))).le)
            _ = 2 ^ 15 * Real.exp (-Real.sqrt (L : ℝ)) *
                  (((n : ℝ) ^ 2)⁻¹) := by ring


/-- A version of the stretched-exponential cutoff bound stated directly
for an arbitrary integer frequency known to be far from zero. Its threshold
is uniform in both the cutoff and the alias index. -/
theorem highBandEtaFourierCoeff_abs_lower_bound_uniform :
    ∃ N₀ : ℕ, ∀ R : ℕ, N₀ ≤ R →
      ∀ j : ℕ, ∀ n : ℤ,
        ((R + j + 1 : ℕ) : ℝ) ≤ |(n : ℝ)| →
          ‖highBandEtaPeriodicFourierCoeff n‖ ≤
            2 ^ 15 * Real.exp (-Real.sqrt (R : ℝ)) *
              (((j + 1 : ℝ) ^ 2)⁻¹) := by
  have hdecay :=
    highBand_exp_neg_sqrt_nat_le_inv_sq_eventually
      (1 / 3 : ℝ) (by norm_num)
  obtain ⟨N₀, hN₀⟩ := Filter.eventually_atTop.1 hdecay
  refine ⟨N₀, ?_⟩
  intro R hR j n hn
  let t : ℕ := R + j + 1
  have htN₀ : N₀ ≤ t := by dsimp [t]; omega
  have htpos : 0 < (t : ℝ) := by
    dsimp [t]
    positivity
  have htdecay := hN₀ t htN₀
  have hsplit := highBandEtaFourier_sqrt_split R t (by dsimp [t]; omega)
  have htwice : 2 * (t : ℝ) ≤ 2 * |(n : ℝ)| := by
    have hcast : (t : ℝ) = (R : ℝ) + (j : ℝ) + 1 := by
      dsimp [t]
      push_cast
      ring
    rw [hcast]
    nlinarith [hn]
  have hroots : Real.sqrt (2 * (t : ℝ)) ≤
      Real.sqrt (2 * |(n : ℝ)|) :=
    Real.sqrt_le_sqrt htwice
  have hsplit' :
      Real.sqrt (2 * |(n : ℝ)|) ≥
        Real.sqrt (R : ℝ) + Real.sqrt (t : ℝ) / 3 :=
    le_trans hsplit hroots
  have hexp :
      Real.exp (-Real.sqrt (2 * |(n : ℝ)|)) ≤
        Real.exp (-Real.sqrt (R : ℝ)) *
          Real.exp (-(1 / 3 : ℝ) * Real.sqrt (t : ℝ)) := by
    calc
      Real.exp (-Real.sqrt (2 * |(n : ℝ)|))
          ≤ Real.exp (-Real.sqrt (R : ℝ) -
              (1 / 3 : ℝ) * Real.sqrt (t : ℝ)) :=
            Real.exp_le_exp.mpr (by nlinarith [hsplit'])
      _ = Real.exp (-Real.sqrt (R : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (t : ℝ)) := by
            rw [← Real.exp_add]
            congr 1
            ring
  have hjt : (j + 1 : ℝ) ≤ (t : ℝ) := by
    dsimp [t]
    push_cast
    nlinarith
  have hsq : ((j + 1 : ℝ) ^ 2) ≤ (t : ℝ) ^ 2 := by
    have hj0 : 0 ≤ (j + 1 : ℝ) := by positivity
    have ht0 : 0 ≤ (t : ℝ) := by positivity
    nlinarith
  have hinv :
      (((t : ℝ) ^ 2)⁻¹) ≤ (((j + 1 : ℝ) ^ 2)⁻¹) :=
    one_div_le_one_div_of_le (by positivity) hsq
  have hcoeff := highBandEtaPeriodicFourierCoeff_norm_le n
  calc
    ‖highBandEtaPeriodicFourierCoeff n‖
        ≤ 2 ^ 15 * Real.exp (-Real.sqrt (2 * |(n : ℝ)|)) := hcoeff
    _ ≤ 2 ^ 15 *
          (Real.exp (-Real.sqrt (R : ℝ)) *
            Real.exp (-(1 / 3 : ℝ) * Real.sqrt (t : ℝ))) :=
          mul_le_mul_of_nonneg_left hexp (by positivity)
    _ ≤ 2 ^ 15 * Real.exp (-Real.sqrt (R : ℝ)) *
          (((t : ℝ) ^ 2)⁻¹) := by
          calc
            2 ^ 15 *
                (Real.exp (-Real.sqrt (R : ℝ)) *
                  Real.exp (-(1 / 3 : ℝ) * Real.sqrt (t : ℝ)))
                = (2 ^ 15 * Real.exp (-Real.sqrt (R : ℝ))) *
                    Real.exp (-(1 / 3 : ℝ) * Real.sqrt (t : ℝ)) := by ring
            _ ≤ (2 ^ 15 * Real.exp (-Real.sqrt (R : ℝ))) *
                  (((t : ℝ) ^ 2)⁻¹) :=
              mul_le_mul_of_nonneg_left htdecay
                (mul_nonneg (by positivity)
                  (Real.exp_pos (-Real.sqrt (R : ℝ))).le)
            _ = 2 ^ 15 * Real.exp (-Real.sqrt (R : ℝ)) *
                  (((t : ℝ) ^ 2)⁻¹) := by ring
    _ ≤ 2 ^ 15 * Real.exp (-Real.sqrt (R : ℝ)) *
          (((j + 1 : ℝ) ^ 2)⁻¹) :=
      mul_le_mul_of_nonneg_left hinv (by positivity)

end ThreeTen
end DirichletDivisor
