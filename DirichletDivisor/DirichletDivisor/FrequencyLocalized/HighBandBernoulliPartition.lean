module

public import DirichletDivisor.FrequencyLocalized.HighBandWindowCost
public import DirichletDivisor.FrequencyLocalized.FourierB2
public import DirichletDivisor.HigherSplineMain

@[expose] public section

set_option linter.style.whitespace false

/-!
# Bernoulli Fourier coefficients split exactly into transition and high bands

FourierB2 identifies the reciprocal-square cosine series with the
second Bernoulli function. HighBandWindowCost gives a pointwise
partition of the reciprocal-square coefficient into the middle transition
and the active high bands. This file combines those two facts at the
finite-sum level, with no discarded transition frequencies.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The active high-band multiplier is bounded by one. This
pointwise estimate controls the terminal dyadic band beyond a finite
Bernoulli cutoff. -/
theorem highBand_theta_multiplier_le_one (v : ℝ) :
    highThetaBand v ≤ 1 := by
  unfold highThetaBand highThetaCut
  have hleft := thetaCut_le_one (3 * (v / 2) - 1)
  have hright := thetaCut_nonneg (3 * v - 1)
  simp only [Function.comp_apply, Pi.sub_apply]
  linarith

/-- Every positive-frequency high-band weight is nonnegative and at most
the reciprocal-square coefficient. -/
theorem highBand_weight_nonneg_and_le_inv_sq
    (T t : ℝ) (hT : 0 < T) (ht : 0 < t) :
    0 ≤ highBandWeight T t ∧
      highBandWeight T t ≤ t ^ (-2 : ℝ) := by
  unfold highBandWeight
  have hv : 0 ≤ highThetaBand (t / T) :=
    highThetaBand_nonneg (t / T) (le_of_lt (div_pos ht hT))
  have hm : highThetaBand (t / T) ≤ 1 :=
    highBand_theta_multiplier_le_one (t / T)
  have hp : 0 ≤ t ^ (-2 : ℝ) := by positivity
  constructor
  · exact mul_nonneg hv hp
  · have h := mul_le_mul_of_nonneg_right hm hp
    rwa [one_mul] at h

/-- In a finite dyadic partition, every band except the terminal one
vanishes strictly above the common cutoff H * 2^J. Thus the only
frequency overhang of canonical per-band Poisson intervals is the top band. -/
theorem highBand_lower_bands_vanish_above_cutoff
    (H : ℝ) (hH : 0 < H) (J j : ℕ)
    (hj : j + 1 < J) (h : ℕ)
    (hcut : H * 2 ^ J < (h : ℝ)) :
    highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) = 0 := by
  have hpow : (2 : ℝ) ^ (j + 1) * 2 ≤ (2 : ℝ) ^ J := by
    have hexp : j + 1 + 1 ≤ J := by omega
    calc
      (2 : ℝ) ^ (j + 1) * 2 = 2 ^ (j + 1 + 1) := by ring
      _ ≤ 2 ^ J := by exact_mod_cast (Nat.pow_le_pow_right (by omega : 0 < 2) hexp)
  have htop : 2 * (H * 2 ^ (j + 1)) ≤ H * 2 ^ J := by
    have hpow' := mul_le_mul_of_nonneg_left hpow (le_of_lt hH)
    nlinarith [hpow']
  apply highBandWeight_zero_of_ge (H * 2 ^ (j + 1))
    (by positivity) (h : ℝ)
  linarith

/-- On every finite harmonic interval covered by the dyadic schedule,
the middle-transition and high-band cosine sums add exactly to the
corresponding partial Bernoulli Fourier sum. This is the coefficient-level
bridge from the Bernoulli oscillatory term to the high-band Poisson
decomposition; the middle term remains explicit for the middle evaluator. -/
theorem highBand_bernoulli_fourier_partition
    (M J : ℕ) (H x : ℝ) (hH : 0 < H)
    (hM : (M : ℝ) ≤ H * 2 ^ J) :
    (∑ h ∈ Finset.Icc 1 M,
      highBandMiddleWeight H (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * x)) +
    (∑ j ∈ Finset.range J,
      ∑ h ∈ Finset.Icc 1 M,
        highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * x)) =
    ∑ h ∈ Finset.Icc 1 M,
      (h : ℝ) ^ (-2 : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * x) := by
  have hswap :
      (∑ j ∈ Finset.range J,
        ∑ h ∈ Finset.Icc 1 M,
          highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x)) =
      ∑ h ∈ Finset.Icc 1 M,
        ∑ j ∈ Finset.range J,
          highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x) := by
    rw [Finset.sum_comm]
  rw [hswap, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro h hh
  have hpart := highBand_integer_weight_partition h H hH J
    (le_trans (Nat.cast_le.mpr (Finset.mem_Icc.mp hh).2) hM)
  calc
    highBandMiddleWeight H (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * x) +
      ∑ j ∈ Finset.range J,
        highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * x) =
      (highBandMiddleWeight H (h : ℝ) +
        ∑ j ∈ Finset.range J,
          highBandWeight (H * 2 ^ (j + 1)) (h : ℝ)) *
        Real.cos (2 * Real.pi * (h : ℝ) * x) := by
          rw [← Finset.sum_mul]
          ring
    _ = (h : ℝ) ^ (-2 : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * x) := by rw [hpart]


/-- The reciprocal-square majorant of the terminal band's finite
overhang. The interval is deliberately expressed with a natural upper
endpoint: the canonical terminal support endpoint is bounded by
2 * M + 2 once its scale is at most M + 1. -/
theorem highBand_terminal_overhang_coeff_sum_le
    (M U : ℕ) (T : ℝ) (hT : 0 < T)
    (hU : U ≤ 2 * M + 2) :
    (∑ h ∈ Finset.Ioc M U,
      highBandWeight T (h : ℝ)) ≤
        (M + 2 : ℝ) * (M + 1 : ℝ) ^ (-2 : ℝ) := by
  have hcard : (Finset.Ioc M U).card ≤ M + 2 := by
    rw [Nat.card_Ioc]
    omega
  have hpoint :
      ∀ h ∈ Finset.Ioc M U,
        highBandWeight T (h : ℝ) ≤
          (M + 1 : ℝ) ^ (-2 : ℝ) := by
    intro h hh
    have hhM : M + 1 ≤ h := by
      have hmem := Finset.mem_Ioc.mp hh
      omega
    have hcast : (M + 1 : ℝ) ≤ (h : ℝ) := by
      exact_mod_cast hhM
    have hM0 : (0 : ℝ) < (M : ℝ) + 1 := by positivity
    have hh0 : (0 : ℝ) < (h : ℝ) := lt_of_lt_of_le hM0 hcast
    have hcoeff :=
      (highBand_weight_nonneg_and_le_inv_sq T (h : ℝ) hT hh0).2
    calc
      highBandWeight T (h : ℝ) ≤ (h : ℝ) ^ (-2 : ℝ) := hcoeff
      _ ≤ (M + 1 : ℝ) ^ (-2 : ℝ) := by
        rw [Real.rpow_neg hh0.le, Real.rpow_neg hM0.le, Real.rpow_two, Real.rpow_two]
        exact inv_anti₀ (by positivity) (pow_le_pow_left₀ hM0.le hcast 2)
  calc
    (∑ h ∈ Finset.Ioc M U, highBandWeight T (h : ℝ)) ≤
        ∑ _h ∈ Finset.Ioc M U,
          (M + 1 : ℝ) ^ (-2 : ℝ) :=
      Finset.sum_le_sum hpoint
    _ = ((Finset.Ioc M U).card : ℝ) *
          (M + 1 : ℝ) ^ (-2 : ℝ) := by simp
    _ ≤ (M + 2 : ℝ) * (M + 1 : ℝ) ^ (-2 : ℝ) := by
      exact mul_le_mul_of_nonneg_right
        (by exact_mod_cast hcard)
        (by positivity)


/-- Summing the terminal overhang over the small-column range costs at
most the square of the column cutoff times the reciprocal-square tail.
This deliberately uses the coarse bound a ≤ A rather than introducing a
closed-form triangular-number identity. -/
theorem highBand_terminal_overhang_small_columns_le
    (A M U : ℕ) (T : ℝ) (hT : 0 < T)
    (hU : U ≤ 2 * M + 2) :
    (∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) * (∑ h ∈ Finset.Ioc M U,
        highBandWeight T (h : ℝ))) ≤
      (A : ℝ) ^ 2 * ((M + 2 : ℝ) * (M + 1 : ℝ) ^ (-2 : ℝ)) := by
  have htail := highBand_terminal_overhang_coeff_sum_le M U T hT hU
  have hcard : (Finset.Icc 1 A).card ≤ A := by
    rw [Nat.card_Icc]
    omega
  have hterm :
      ∀ a ∈ Finset.Icc 1 A,
        (a : ℝ) * (∑ h ∈ Finset.Ioc M U,
          highBandWeight T (h : ℝ)) ≤
        (A : ℝ) *
          ((M + 2 : ℝ) * (M + 1 : ℝ) ^ (-2 : ℝ)) := by
    intro a ha
    have haA : (a : ℝ) ≤ (A : ℝ) := by
      exact_mod_cast (Finset.mem_Icc.mp ha).2
    have ha0 : 0 ≤ (a : ℝ) := Nat.cast_nonneg _
    have htail0 :
        0 ≤ (∑ h ∈ Finset.Ioc M U,
          highBandWeight T (h : ℝ)) := by
      apply Finset.sum_nonneg
      intro h hh
      have hm : M + 1 ≤ h := by
        have hm' := Finset.mem_Ioc.mp hh
        omega
      have hhpos : 0 < (h : ℝ) := by
        exact_mod_cast (show 0 < h by omega)
      exact (highBand_weight_nonneg_and_le_inv_sq T (h : ℝ) hT hhpos).1
    calc
      (a : ℝ) * (∑ h ∈ Finset.Ioc M U,
          highBandWeight T (h : ℝ)) ≤
        (A : ℝ) * (∑ h ∈ Finset.Ioc M U,
          highBandWeight T (h : ℝ)) :=
        mul_le_mul_of_nonneg_right haA htail0
      _ ≤ (A : ℝ) *
          ((M + 2 : ℝ) * (M + 1 : ℝ) ^ (-2 : ℝ)) :=
        mul_le_mul_of_nonneg_left htail (by positivity)
  calc
    (∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) * (∑ h ∈ Finset.Ioc M U,
        highBandWeight T (h : ℝ))) ≤
      ∑ _a ∈ Finset.Icc 1 A,
        (A : ℝ) *
          ((M + 2 : ℝ) * (M + 1 : ℝ) ^ (-2 : ℝ)) :=
      Finset.sum_le_sum hterm
    _ = ((Finset.Icc 1 A).card : ℝ) *
        ((A : ℝ) *
          ((M + 2 : ℝ) * (M + 1 : ℝ) ^ (-2 : ℝ))) := by simp
    _ ≤ (A : ℝ) *
        ((A : ℝ) *
          ((M + 2 : ℝ) * (M + 1 : ℝ) ^ (-2 : ℝ))) := by
      exact mul_le_mul_of_nonneg_right
        (by exact_mod_cast hcard) (by positivity)
    _ = (A : ℝ) ^ 2 *
        ((M + 2 : ℝ) * (M + 1 : ℝ) ^ (-2 : ℝ)) := by ring


/-- The canonical integer support endpoints at terminal scale T satisfy
the overhang cardinality hypothesis.  This is the floor/ceiling bridge:
T < floor(T)+1, hence ceil(2T) ≤ 2 floor(T)+2. -/
theorem highBand_terminal_canonical_endpoints_le
    (T : ℝ) :
    (⌈2 * T⌉₊ : ℕ) ≤ 2 * ⌊T⌋₊ + 2 := by
  have hfloor : T < (⌊T⌋₊ : ℝ) + 1 := Nat.lt_floor_add_one T
  have hdouble : 2 * T ≤ (2 * (⌊T⌋₊ : ℝ) + 2) := by linarith
  have hdouble' :
      2 * T ≤ ((2 * ⌊T⌋₊ + 2 : ℕ) : ℝ) := by
    push_cast
    exact hdouble
  exact Nat.ceil_le.mpr hdouble'

/-- Canonical terminal-band leakage bound, with no free endpoint
parameters: the support interval is precisely the Poisson interval
[ floor(T), ceil(2T) ]. -/
theorem highBand_terminal_overhang_small_columns_canonical_le
    (A : ℕ) (T : ℝ) (hT : 0 < T) :
    (∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) * (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
        highBandWeight T (h : ℝ))) ≤
      (A : ℝ) ^ 2 *
        ((⌊T⌋₊ + 2 : ℝ) * (⌊T⌋₊ + 1 : ℝ) ^ (-2 : ℝ)) := by
  exact highBand_terminal_overhang_small_columns_le
    A (⌊T⌋₊) (⌈2 * T⌉₊) T hT
    (highBand_terminal_canonical_endpoints_le T)


/-- The canonical terminal overhang remains small after restoring the
actual cosine phase.  The estimate is uniform in the phase x and uses
only |cos|≤1, so it can be inserted directly into the small-column
oscillatory ledger. -/
theorem highBand_terminal_cosine_overhang_small_columns_le
    (A : ℕ) (T x : ℝ) (hT : 0 < T) :
    |∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) *
        (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
          highBandWeight T (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x))| ≤
      (A : ℝ) ^ 2 *
        ((⌊T⌋₊ + 2 : ℝ) * (⌊T⌋₊ + 1 : ℝ) ^ (-2 : ℝ)) := by
  have hinner :
      ∀ a ∈ Finset.Icc 1 A,
        |∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
          highBandWeight T (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x)| ≤
        ∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
          highBandWeight T (h : ℝ) := by
    intro a ha
    calc
      |∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
          highBandWeight T (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x)|
        ≤ ∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
            |highBandWeight T (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x)| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
            highBandWeight T (h : ℝ) := by
          apply Finset.sum_le_sum
          intro h hh
          have hhpos : 0 < (h : ℝ) := by
            exact_mod_cast (show 0 < h by
              have hh' := Finset.mem_Ioc.mp hh
              omega)
          have hw := highBand_weight_nonneg_and_le_inv_sq T (h : ℝ) hT hhpos
          rw [abs_mul]
          calc
            |highBandWeight T (h : ℝ)| *
                |Real.cos (2 * Real.pi * (h : ℝ) * x)| ≤
              highBandWeight T (h : ℝ) * 1 := by
                rw [abs_of_nonneg hw.1]
                exact mul_le_mul_of_nonneg_left
                  (Real.abs_cos_le_one _) hw.1
            _ = highBandWeight T (h : ℝ) := by ring
  have houter :
      |∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
            highBandWeight T (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x))| ≤
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
            highBandWeight T (h : ℝ)) := by
    calc
      |∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
            highBandWeight T (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x))|
        ≤ ∑ a ∈ Finset.Icc 1 A,
            |(a : ℝ) *
              (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
                highBandWeight T (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * x))| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
                highBandWeight T (h : ℝ)) := by
          apply Finset.sum_le_sum
          intro a ha
          have ha0 : 0 ≤ (a : ℝ) := Nat.cast_nonneg _
          rw [abs_mul, abs_of_nonneg ha0]
          exact mul_le_mul_of_nonneg_left (hinner a ha) ha0
  exact houter.trans
    (highBand_terminal_overhang_small_columns_canonical_le A T hT)


/-- The in-cutoff portion of a high band has a reciprocal-scale bound.
If the interval starts at or above 2T/3 and ends at or below T, then
there are at most T terms, each bounded by (2T/3)^(-2). -/
theorem highBand_incutoff_coeff_sum_le
    (L M : ℕ) (T : ℝ) (hT : 0 < T)
    (hL : 2 * T / 3 ≤ (L : ℝ) + 1)
    (hM : (M : ℝ) ≤ T) :
    (∑ h ∈ Finset.Ioc L M, highBandWeight T (h : ℝ)) ≤
      9 / (4 * T) := by
  have hcard : (Finset.Ioc L M).card ≤ M := by
    rw [Nat.card_Ioc]
    omega
  have hpoint :
      ∀ h ∈ Finset.Ioc L M,
        highBandWeight T (h : ℝ) ≤ (2 * T / 3) ^ (-2 : ℝ) := by
    intro h hh
    have hLh : (L : ℝ) + 1 ≤ (h : ℝ) := by
      have hn := Finset.mem_Ioc.mp hh
      exact_mod_cast (show L + 1 ≤ h by omega)
    have hfreq : 2 * T / 3 ≤ (h : ℝ) :=
      le_trans hL hLh
    have hhpos : 0 < (h : ℝ) := lt_of_lt_of_le (by positivity) hfreq
    have hbase : 0 < 2 * T / 3 := by positivity
    have hw :=
      (highBand_weight_nonneg_and_le_inv_sq T (h : ℝ) hT hhpos).2
    calc
      highBandWeight T (h : ℝ) ≤ (h : ℝ) ^ (-2 : ℝ) := hw
      _ ≤ (2 * T / 3) ^ (-2 : ℝ) := by
        rw [Real.rpow_neg hhpos.le, Real.rpow_neg hbase.le,
          Real.rpow_two, Real.rpow_two]
        exact inv_anti₀ (by positivity)
          (pow_le_pow_left₀ hbase.le hfreq 2)
  calc
    (∑ h ∈ Finset.Ioc L M, highBandWeight T (h : ℝ)) ≤
      ∑ _h ∈ Finset.Ioc L M, (2 * T / 3) ^ (-2 : ℝ) :=
      Finset.sum_le_sum hpoint
    _ = ((Finset.Ioc L M).card : ℝ) * (2 * T / 3) ^ (-2 : ℝ) := by simp
    _ ≤ (T : ℝ) * (2 * T / 3) ^ (-2 : ℝ) := by
      have hc : ((Finset.Ioc L M).card : ℝ) ≤ (M : ℝ) := by exact_mod_cast hcard
      exact mul_le_mul_of_nonneg_right (hc.trans hM) (by positivity)
    _ = 9 / (4 * T) := by
      have hT0 : T ≠ 0 := hT.ne'
      rw [Real.rpow_neg (by positivity : 0 ≤ 2 * T / 3), Real.rpow_two,
        show (2 * T / 3) ^ 2 = 4 * T ^ 2 / 9 by ring, inv_div]
      field_simp

/-- The small-column in-cutoff cosine sum for one high band is
O(A²/T), uniformly in the phase.  This is the complementary interval
to the terminal overhang estimate: its frequencies lie in (L,M] with
2T/3 ≤ L+1 and M ≤ T. -/
theorem highBand_incutoff_cosine_small_columns_le
    (A L M : ℕ) (T x : ℝ) (hT : 0 < T)
    (hL : 2 * T / 3 ≤ (L : ℝ) + 1)
    (hM : (M : ℝ) ≤ T) :
    |∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) *
        (∑ h ∈ Finset.Ioc L M,
          highBandWeight T (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x))| ≤
      (A : ℝ) ^ 2 * (9 / (4 * T)) := by
  have hinner :
      ∀ a ∈ Finset.Icc 1 A,
        |∑ h ∈ Finset.Ioc L M,
          highBandWeight T (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x)| ≤
        ∑ h ∈ Finset.Ioc L M, highBandWeight T (h : ℝ) := by
    intro a ha
    calc
      |∑ h ∈ Finset.Ioc L M,
          highBandWeight T (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x)|
        ≤ ∑ h ∈ Finset.Ioc L M,
            |highBandWeight T (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x)| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ h ∈ Finset.Ioc L M, highBandWeight T (h : ℝ) := by
        apply Finset.sum_le_sum
        intro h hh
        have hhpos : 0 < (h : ℝ) := by
          have hh' := Finset.mem_Ioc.mp hh
          exact lt_of_lt_of_le (by positivity)
            (le_trans hL (by
              have hn : L + 1 ≤ h := by omega
              exact_mod_cast hn))
        have hw :=
          (highBand_weight_nonneg_and_le_inv_sq T (h : ℝ) hT hhpos).1
        rw [abs_mul, abs_of_nonneg hw]
        exact mul_le_of_le_one_right hw (Real.abs_cos_le_one _)
  have houter :
      |∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc L M,
            highBandWeight T (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x))| ≤
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) * (∑ h ∈ Finset.Ioc L M,
          highBandWeight T (h : ℝ)) := by
    calc
      |∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc L M,
            highBandWeight T (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x))|
        ≤ ∑ a ∈ Finset.Icc 1 A,
            |(a : ℝ) *
              (∑ h ∈ Finset.Ioc L M,
                highBandWeight T (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * x))| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) * (∑ h ∈ Finset.Ioc L M,
              highBandWeight T (h : ℝ)) := by
        apply Finset.sum_le_sum
        intro a ha
        have ha0 : 0 ≤ (a : ℝ) := Nat.cast_nonneg _
        rw [abs_mul, abs_of_nonneg ha0]
        exact mul_le_mul_of_nonneg_left (hinner a ha) ha0
  have hcoeff := highBand_incutoff_coeff_sum_le L M T hT hL hM
  have hcard : (Finset.Icc 1 A).card ≤ A := by
    rw [Nat.card_Icc]
    omega
  have hterm :
      ∀ a ∈ Finset.Icc 1 A,
        (a : ℝ) * (∑ h ∈ Finset.Ioc L M,
          highBandWeight T (h : ℝ)) ≤
        (A : ℝ) * (9 / (4 * T)) := by
    intro a ha
    have haA : (a : ℝ) ≤ (A : ℝ) := by
      exact_mod_cast (Finset.mem_Icc.mp ha).2
    have ha0 : 0 ≤ (a : ℝ) := Nat.cast_nonneg _
    have hsum0 : 0 ≤ ∑ h ∈ Finset.Ioc L M,
        highBandWeight T (h : ℝ) := by
      apply Finset.sum_nonneg
      intro h hh
      have hhpos : 0 < (h : ℝ) := by
        have hn : L + 1 ≤ h := (Finset.mem_Ioc.mp hh).1
        exact lt_of_lt_of_le (by positivity)
          (le_trans hL (by exact_mod_cast hn))
      exact (highBand_weight_nonneg_and_le_inv_sq T (h : ℝ) hT hhpos).1
    calc
      (a : ℝ) * (∑ h ∈ Finset.Ioc L M,
        highBandWeight T (h : ℝ)) ≤
        (A : ℝ) * (∑ h ∈ Finset.Ioc L M,
          highBandWeight T (h : ℝ)) :=
        mul_le_mul_of_nonneg_right haA hsum0
      _ ≤ (A : ℝ) * (9 / (4 * T)) :=
        mul_le_mul_of_nonneg_left hcoeff (by positivity)
  have hsum :
      (∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) * (∑ h ∈ Finset.Ioc L M,
          highBandWeight T (h : ℝ))) ≤
      (A : ℝ) ^ 2 * (9 / (4 * T)) := by
    calc
      (∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) * (∑ h ∈ Finset.Ioc L M,
          highBandWeight T (h : ℝ))) ≤
        ∑ _a ∈ Finset.Icc 1 A, (A : ℝ) * (9 / (4 * T)) :=
        Finset.sum_le_sum hterm
      _ = ((Finset.Icc 1 A).card : ℝ) * ((A : ℝ) * (9 / (4 * T))) := by simp
      _ ≤ (A : ℝ) * ((A : ℝ) * (9 / (4 * T))) := by
        apply mul_le_mul_of_nonneg_right _ (by positivity)
        exact_mod_cast hcard
      _ = (A : ℝ) ^ 2 * (9 / (4 * T)) := by ring
  exact houter.trans hsum


/-- Canonical in-cutoff estimate for the actual support interval
[ floor(2T/3), floor(T) ]. -/
theorem highBand_incutoff_cosine_small_columns_canonical_le
    (A : ℕ) (T x : ℝ) (hT : 0 < T) :
    |∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) *
        (∑ h ∈ Finset.Ioc (⌊2 * T / 3⌋₊) (⌊T⌋₊),
          highBandWeight T (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x))| ≤
      (A : ℝ) ^ 2 * (9 / (4 * T)) := by
  apply highBand_incutoff_cosine_small_columns_le
    A (⌊2 * T / 3⌋₊) (⌊T⌋₊) T x hT
  · have hf := Nat.lt_floor_add_one (2 * T / 3)
    linarith
  · exact Nat.floor_le (le_of_lt hT)

/-- Exact finite geometric sum for the reciprocal dyadic scales. -/
theorem highBand_reciprocal_dyadic_sum (J : ℕ) :
    (∑ j ∈ Finset.range J, 1 / (2 : ℝ) ^ (j + 1)) =
      1 - 1 / (2 : ℝ) ^ J := by
  induction J with
  | zero => simp
  | succ J ih =>
    rw [Finset.sum_range_succ, ih]
    have hpow : (2 : ℝ) ^ (J + 1) = (2 : ℝ) ^ J * 2 := by
      rw [pow_succ]
    rw [hpow]
    have hden : (2 : ℝ) ^ J ≠ 0 := by positivity
    field_simp
    <;> ring

/-- Summing the in-cutoff small-column envelopes over every active
dyadic high band costs at most 9 A²/(4H).  This is independent of the
number of bands and removes the logarithmic loss from a termwise bound. -/
theorem highBand_incutoff_dyadic_small_columns_le
    (A J : ℕ) (H : ℝ) (hH : 0 < H) :
    (∑ j ∈ Finset.range J,
      (A : ℝ) ^ 2 * (9 / (4 * (H * (2 : ℝ) ^ (j + 1))))) ≤
      (A : ℝ) ^ 2 * (9 / (4 * H)) := by
  have hgeom := highBand_reciprocal_dyadic_sum J
  have hgeom_le :
      (∑ j ∈ Finset.range J, 1 / (2 : ℝ) ^ (j + 1)) ≤ 1 := by
    rw [hgeom]
    have hp : 0 < (2 : ℝ) ^ J := by positivity
    have hrec : 0 < 1 / (2 : ℝ) ^ J := by positivity
    linarith
  have hfactor :
      (∑ j ∈ Finset.range J,
        (A : ℝ) ^ 2 * (9 / (4 * (H * (2 : ℝ) ^ (j + 1))))) =
      ((A : ℝ) ^ 2 * (9 / (4 * H))) *
        (∑ j ∈ Finset.range J, 1 / (2 : ℝ) ^ (j + 1)) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j hj
    have hpow : (2 : ℝ) ^ (j + 1) ≠ 0 := by positivity
    field_simp
    <;> ring
  rw [hfactor]
  have hK : 0 ≤ (A : ℝ) ^ 2 * (9 / (4 * H)) := by positivity
  have h := mul_le_mul_of_nonneg_left hgeom_le hK
  rwa [mul_one] at h


/-- The actual sum of all in-cutoff small-column high-band oscillations
is bounded by 9A²/(4H), uniformly in the phase and independently of J.
This combines the canonical per-band estimate with the exact geometric
dyadic sum, before taking any middle-transition contribution. -/
theorem highBand_incutoff_all_bands_small_columns_le
    (A J : ℕ) (H x : ℝ) (hH : 0 < H) :
    |∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc
            (⌊2 * (H * (2 : ℝ) ^ (j + 1)) / 3⌋₊)
            (⌊H * (2 : ℝ) ^ (j + 1)⌋₊),
            highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x))| ≤
      (A : ℝ) ^ 2 * (9 / (4 * H)) := by
  calc
    |∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc
            (⌊2 * (H * (2 : ℝ) ^ (j + 1)) / 3⌋₊)
            (⌊H * (2 : ℝ) ^ (j + 1)⌋₊),
            highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x))|
      ≤ ∑ j ∈ Finset.range J,
          |∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Ioc
                (⌊2 * (H * (2 : ℝ) ^ (j + 1)) / 3⌋₊)
                (⌊H * (2 : ℝ) ^ (j + 1)⌋₊),
                highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * x))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ Finset.range J,
          (A : ℝ) ^ 2 *
            (9 / (4 * (H * (2 : ℝ) ^ (j + 1)))) := by
        apply Finset.sum_le_sum
        intro j hj
        have hT : 0 < H * (2 : ℝ) ^ (j + 1) :=
          mul_pos hH (by positivity)
        exact highBand_incutoff_cosine_small_columns_canonical_le
          A (H * (2 : ℝ) ^ (j + 1)) x hT
    _ ≤ (A : ℝ) ^ 2 * (9 / (4 * H)) :=
      highBand_incutoff_dyadic_small_columns_le A J H hH


/-- The floor-based terminal envelope is at most 2/T. -/
theorem highBand_terminal_floor_envelope_le (T : ℝ) (hT : 0 < T) :
    ((⌊T⌋₊ + 2 : ℝ) * (⌊T⌋₊ + 1 : ℝ) ^ (-2 : ℝ)) ≤
      2 / T := by
  have hm : (⌊T⌋₊ : ℝ) + 1 ≤ T + 1 := by
    have := Nat.floor_le (le_of_lt hT)
    linarith
  have hTlt : T < (⌊T⌋₊ : ℝ) + 1 := Nat.lt_floor_add_one T
  have hmpos : 0 < (⌊T⌋₊ : ℝ) + 1 := by positivity
  have hratio :
      ((⌊T⌋₊ : ℝ) + 2) ≤ 2 * ((⌊T⌋₊ : ℝ) + 1) := by
    linarith
  rw [Real.rpow_neg (by positivity : 0 ≤ (⌊T⌋₊ : ℝ) + 1),
    Real.rpow_two]
  have hleft :
      ((⌊T⌋₊ : ℝ) + 2) * (((⌊T⌋₊ : ℝ) + 1) ^ 2)⁻¹ ≤
        2 / ((⌊T⌋₊ : ℝ) + 1) := by
    apply (div_le_div_iff₀ (by positivity) (by positivity)).2
    nlinarith [sq_nonneg ((⌊T⌋₊ : ℝ) + 1)]
  have hden : 1 / ((⌊T⌋₊ : ℝ) + 1) ≤ 1 / T :=
    one_div_le_one_div_of_le hT (le_of_lt hTlt)
  calc
    ((⌊T⌋₊ : ℝ) + 2) * (((⌊T⌋₊ : ℝ) + 1) ^ 2)⁻¹
      ≤ 2 / ((⌊T⌋₊ : ℝ) + 1) := hleft
    _ ≤ 2 / T :=
      div_le_div_of_nonneg_left (by norm_num) hT (le_of_lt hTlt)

/-- The terminal overhang of a single band is O(A²/T), uniformly in
its phase. -/
theorem highBand_terminal_cosine_overhang_small_columns_le_inv_scale
    (A : ℕ) (T x : ℝ) (hT : 0 < T) :
    |∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) *
        (∑ h ∈ Finset.Ioc (⌊T⌋₊) (⌈2 * T⌉₊),
          highBandWeight T (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x))| ≤
      (A : ℝ) ^ 2 * (2 / T) := by
  exact (highBand_terminal_cosine_overhang_small_columns_le A T x hT).trans
    (mul_le_mul_of_nonneg_left
      (highBand_terminal_floor_envelope_le T hT) (by positivity))

/-- The terminal overhangs, summed over all active dyadic bands, cost
at most A²/H. Together with the in-cutoff estimate this controls the
complete high-band contribution to the small-column sum, apart from
the separately retained middle transition. -/
theorem highBand_terminal_overhang_all_bands_small_columns_le
    (A J : ℕ) (H x : ℝ) (hH : 0 < H) :
    |∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc
            (⌊H * (2 : ℝ) ^ (j + 1)⌋₊)
            (⌈2 * (H * (2 : ℝ) ^ (j + 1))⌉₊),
            highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x))| ≤
      (A : ℝ) ^ 2 * (2 / H) := by
  calc
    |∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc
            (⌊H * (2 : ℝ) ^ (j + 1)⌋₊)
            (⌈2 * (H * (2 : ℝ) ^ (j + 1))⌉₊),
            highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x))|
      ≤ ∑ j ∈ Finset.range J,
          |∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Ioc
                (⌊H * (2 : ℝ) ^ (j + 1)⌋₊)
                (⌈2 * (H * (2 : ℝ) ^ (j + 1))⌉₊),
                highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * x))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ Finset.range J,
          (A : ℝ) ^ 2 *
            (2 / (H * (2 : ℝ) ^ (j + 1))) := by
        apply Finset.sum_le_sum
        intro j hj
        have hT : 0 < H * (2 : ℝ) ^ (j + 1) :=
          mul_pos hH (by positivity)
        exact highBand_terminal_cosine_overhang_small_columns_le_inv_scale
          A (H * (2 : ℝ) ^ (j + 1)) x hT
    _ = ((A : ℝ) ^ 2 * (2 / H)) *
          (∑ j ∈ Finset.range J, 1 / (2 : ℝ) ^ (j + 1)) := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro j hj
        have hpow : (2 : ℝ) ^ (j + 1) ≠ 0 := by positivity
        field_simp
        <;> ring
    _ ≤ (A : ℝ) ^ 2 * (2 / H) := by
        have hgeom := highBand_reciprocal_dyadic_sum J
        have hgeom_le :
            (∑ j ∈ Finset.range J, 1 / (2 : ℝ) ^ (j + 1)) ≤ 1 := by
          rw [hgeom]
          have hp : 0 < (2 : ℝ) ^ J := by positivity
          have hrec : 0 < 1 / (2 : ℝ) ^ J := by positivity
          linarith
        have hK : 0 ≤ (A : ℝ) ^ 2 * (2 / H) := by positivity
        have h := mul_le_mul_of_nonneg_left hgeom_le hK
        rwa [mul_one] at h


/-- Complete high-band small-column estimate: the in-cutoff intervals
and terminal overhangs together contribute at most 17A²/(4H), uniformly
in the phase and independently of the number of dyadic bands. The
middle-transition term is intentionally not included. -/
theorem highBand_all_high_bands_small_columns_le
    (A J : ℕ) (H x : ℝ) (hH : 0 < H) :
    |(∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) *
            (∑ h ∈ Finset.Ioc
              (⌊2 * (H * (2 : ℝ) ^ (j + 1)) / 3⌋₊)
              (⌊H * (2 : ℝ) ^ (j + 1)⌋₊),
              highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * x))) +
      (∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) *
            (∑ h ∈ Finset.Ioc
              (⌊H * (2 : ℝ) ^ (j + 1)⌋₊)
              (⌈2 * (H * (2 : ℝ) ^ (j + 1))⌉₊),
              highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * x)))| ≤
      (A : ℝ) ^ 2 * (17 / (4 * H)) := by
  have hmid := highBand_incutoff_all_bands_small_columns_le A J H x hH
  have htail := highBand_terminal_overhang_all_bands_small_columns_le
    A J H x hH
  calc
    |(∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) *
            (∑ h ∈ Finset.Ioc
              (⌊2 * (H * (2 : ℝ) ^ (j + 1)) / 3⌋₊)
              (⌊H * (2 : ℝ) ^ (j + 1)⌋₊),
              highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * x))) +
      (∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) *
            (∑ h ∈ Finset.Ioc
              (⌊H * (2 : ℝ) ^ (j + 1)⌋₊)
              (⌈2 * (H * (2 : ℝ) ^ (j + 1))⌉₊),
              highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * x)))|
      ≤
      |∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) *
            (∑ h ∈ Finset.Ioc
              (⌊2 * (H * (2 : ℝ) ^ (j + 1)) / 3⌋₊)
              (⌊H * (2 : ℝ) ^ (j + 1)⌋₊),
              highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * x))| +
      |∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) *
            (∑ h ∈ Finset.Ioc
              (⌊H * (2 : ℝ) ^ (j + 1)⌋₊)
              (⌈2 * (H * (2 : ℝ) ^ (j + 1))⌉₊),
              highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * x))| := abs_add_le _ _
    _ ≤ (A : ℝ) ^ 2 * (9 / (4 * H)) +
        (A : ℝ) ^ 2 * (2 / H) :=
      add_le_add hmid htail
    _ = (A : ℝ) ^ 2 * (17 / (4 * H)) := by ring


/-- The middle-transition multiplier is between zero and one. Thus its
coefficient is a positive subweight of the reciprocal-square Fourier
coefficient; this is the basic domination needed for a separate
transition-frequency ledger. -/
theorem highBand_middle_weight_nonneg_and_le_inv_sq
    (H t : ℝ) (hH : 0 < H) (ht : 0 < t) :
    0 ≤ highBandMiddleWeight H t ∧
      highBandMiddleWeight H t ≤ t ^ (-2 : ℝ) := by
  unfold highBandMiddleWeight
  have hv : 0 ≤ highThetaCut (t / (2 * H)) :=
    thetaCut_nonneg (3 * (t / (2 * H)) - 1)
  have hm : highThetaCut (t / (2 * H)) ≤ 1 :=
    thetaCut_le_one (3 * (t / (2 * H)) - 1)
  have hp : 0 ≤ t ^ (-2 : ℝ) := by positivity
  constructor
  · exact mul_nonneg hv hp
  · calc
      highThetaCut (t / (2 * H)) * t ^ (-2 : ℝ) ≤
          1 * t ^ (-2 : ℝ) := mul_le_mul_of_nonneg_right hm hp
      _ = t ^ (-2 : ℝ) := by ring

/-- Below the transition window, the middle term is exactly the
unmodified reciprocal-square coefficient. The low-frequency core is
therefore not a small error: it is the part that must be handled by the
Bernoulli/spline evaluator. -/
theorem highBand_middle_weight_eq_inv_sq_of_le
    (H t : ℝ) (hH : 0 < H) (_ht : 0 < t)
    (hcut : t ≤ 4 * H / 3) :
    highBandMiddleWeight H t = t ^ (-2 : ℝ) := by
  unfold highBandMiddleWeight
  have harg : t / (2 * H) ≤ 2 / 3 := by
    rw [div_le_iff₀ (by positivity : 0 < 2 * H)]
    nlinarith
  rw [highThetaCut_eq_one _ harg, one_mul]

/-- The middle transition is supported in frequencies strictly below
2H. This gives an exact finite support endpoint for its harmonic sum. -/
theorem highBand_middle_weight_eq_zero_of_ge
    (H t : ℝ) (hH : 0 < H) (hcut : 2 * H ≤ t) :
    highBandMiddleWeight H t = 0 := by
  unfold highBandMiddleWeight
  have harg : 1 ≤ t / (2 * H) := by
    rw [le_div_iff₀ (by positivity : 0 < 2 * H)]
    linarith
  rw [highThetaCut_eq_zero _ harg, zero_mul]


/-- The middle-transition coefficients occupy only
(floor(4H/3), ceil(2H)]. For H≥1, reciprocal-square domination gives
O(1/H) total coefficient mass. -/
theorem highBand_middle_transition_coeff_sum_le
    (H : ℝ) (hH : 1 ≤ H) :
    (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
      highBandMiddleWeight H (h : ℝ)) ≤ 27 / (16 * H) := by
  have hcard : (Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊)).card ≤
      ⌈2 * H⌉₊ := by
    rw [Nat.card_Ioc]
    omega
  have hpoint :
      ∀ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
        highBandMiddleWeight H (h : ℝ) ≤ (4 * H / 3) ^ (-2 : ℝ) := by
    intro h hh
    have hfreq : 4 * H / 3 ≤ (h : ℝ) := by
      have hfloor : 4 * H / 3 < (⌊4 * H / 3⌋₊ : ℝ) + 1 :=
        Nat.lt_floor_add_one _
      have hnat : ⌊4 * H / 3⌋₊ + 1 ≤ h := by
        have hm := Finset.mem_Ioc.mp hh
        omega
      have hcast : (⌊4 * H / 3⌋₊ : ℝ) + 1 ≤ (h : ℝ) := by exact_mod_cast hnat
      linarith
    have hhpos : 0 < (h : ℝ) := lt_of_lt_of_le (by positivity) hfreq
    have hbase : 0 < 4 * H / 3 := by positivity
    have hw := (highBand_middle_weight_nonneg_and_le_inv_sq H (h : ℝ)
      (by linarith) hhpos).2
    calc
      highBandMiddleWeight H (h : ℝ) ≤ (h : ℝ) ^ (-2 : ℝ) := hw
      _ ≤ (4 * H / 3) ^ (-2 : ℝ) := by
        rw [Real.rpow_neg hhpos.le, Real.rpow_neg hbase.le,
          Real.rpow_two, Real.rpow_two]
        exact inv_anti₀ (by positivity)
          (pow_le_pow_left₀ hbase.le hfreq 2)
  have hceil : (⌈2 * H⌉₊ : ℝ) ≤ 2 * H + 1 := by
    exact (Nat.ceil_lt_add_one (by positivity : (0 : ℝ) ≤ 2 * H)).le
  calc
    (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
      highBandMiddleWeight H (h : ℝ))
      ≤ ∑ _h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
          (4 * H / 3) ^ (-2 : ℝ) := Finset.sum_le_sum hpoint
    _ = ((Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊)).card : ℝ) *
          (4 * H / 3) ^ (-2 : ℝ) := by simp
    _ ≤ (3 * H) * (4 * H / 3) ^ (-2 : ℝ) := by
      have hc : ((Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊)).card : ℝ) ≤ 3 * H := by
        calc
          _ ≤ (⌈2 * H⌉₊ : ℝ) := by exact_mod_cast hcard
          _ ≤ 2 * H + 1 := hceil
          _ ≤ 3 * H := by linarith
      exact mul_le_mul_of_nonneg_right hc (by positivity)
    _ = 27 / (16 * H) := by
      rw [Real.rpow_neg (by positivity : 0 ≤ 4 * H / 3), Real.rpow_two]
      field_simp
      <;> ring

/-- The transition interval's small-column cosine contribution is
O(A²/H), uniformly in phase. -/
theorem highBand_middle_transition_cosine_small_columns_le
    (A : ℕ) (H x : ℝ) (hH : 1 ≤ H) :
    |∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) *
        (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
          highBandMiddleWeight H (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x))| ≤
      (A : ℝ) ^ 2 * (27 / (16 * H)) := by
  have hinner :
      ∀ a ∈ Finset.Icc 1 A,
        |∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
          highBandMiddleWeight H (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x)| ≤
        ∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
          highBandMiddleWeight H (h : ℝ) := by
    intro a ha
    calc
      |∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
          highBandMiddleWeight H (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x)|
        ≤ ∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
            |highBandMiddleWeight H (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x)| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
            highBandMiddleWeight H (h : ℝ) := by
        apply Finset.sum_le_sum
        intro h hh
        have hfreq : 4 * H / 3 ≤ (h : ℝ) := by
          have hfloor : 4 * H / 3 < (⌊4 * H / 3⌋₊ : ℝ) + 1 :=
            Nat.lt_floor_add_one _
          have hnat : ⌊4 * H / 3⌋₊ + 1 ≤ h := by
            have hm := Finset.mem_Ioc.mp hh
            omega
          have hcast : (⌊4 * H / 3⌋₊ : ℝ) + 1 ≤ (h : ℝ) := by exact_mod_cast hnat
          linarith
        have hhpos : 0 < (h : ℝ) := lt_of_lt_of_le (by positivity) hfreq
        have hw := (highBand_middle_weight_nonneg_and_le_inv_sq H (h : ℝ)
          (by linarith) hhpos).1
        rw [abs_mul, abs_of_nonneg hw]
        exact mul_le_of_le_one_right hw (Real.abs_cos_le_one _)
  have houter :
      |∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
            highBandMiddleWeight H (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x))| ≤
        (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) *
          (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
            highBandMiddleWeight H (h : ℝ)) := by
    calc
      _ ≤ ∑ a ∈ Finset.Icc 1 A,
          |(a : ℝ) *
            (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
              highBandMiddleWeight H (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * x))| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) *
            (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
              highBandMiddleWeight H (h : ℝ)) := by
        apply Finset.sum_le_sum
        intro a ha
        rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg _)]
        exact mul_le_mul_of_nonneg_left (hinner a ha) (Nat.cast_nonneg _)
      _ = _ := by rw [Finset.sum_mul]
  have hA : (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) ≤ (A : ℝ) ^ 2 := by
    calc
      (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) ≤
          ∑ _a ∈ Finset.Icc 1 A, (A : ℝ) := by
        apply Finset.sum_le_sum
        intro a ha
        exact_mod_cast (Finset.mem_Icc.mp ha).2
      _ = ((Finset.Icc 1 A).card : ℝ) * A := by simp
      _ ≤ (A : ℝ) * A := by
        have hc : (Finset.Icc 1 A).card ≤ A := by
          rw [Nat.card_Icc]
          omega
        exact mul_le_mul_of_nonneg_right (by exact_mod_cast hc) (by positivity)
      _ = (A : ℝ) ^ 2 := by ring
  calc
    _ ≤ (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) *
        (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
          highBandMiddleWeight H (h : ℝ)) := houter
    _ ≤ (A : ℝ) ^ 2 * (27 / (16 * H)) := by
      exact mul_le_mul hA (highBand_middle_transition_coeff_sum_le H hH)
        (Finset.sum_nonneg (fun h hh =>
          (highBand_middle_weight_nonneg_and_le_inv_sq H (h : ℝ) (by linarith)
            (by
              have hm := (Finset.mem_Ioc.mp hh).1
              exact_mod_cast (by omega : 0 < h))).1))
        (by positivity)


/-- On the low-frequency plateau, the middle multiplier is exactly one.
Consequently its finite harmonic sum is the ordinary truncated
reciprocal-square Fourier sum, with no transition approximation. -/
theorem highBand_middle_low_plateau_eq_reciprocal_sum
    (M : ℕ) (H : ℝ) (hH : 0 < H)
    (hM : (M : ℝ) ≤ 4 * H / 3) (x : ℝ) :
    (∑ h ∈ Finset.Icc 1 M,
      highBandMiddleWeight H (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * x)) =
    ∑ h ∈ Finset.Icc 1 M,
      (h : ℝ) ^ (-2 : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * x) := by
  apply Finset.sum_congr rfl
  intro h hh
  have hhpos : 0 < (h : ℝ) := by
    have hn := Finset.mem_Icc.mp hh
    exact_mod_cast (show 0 < h by omega)
  have hhM : (h : ℝ) ≤ 4 * H / 3 := by
    exact le_trans (Nat.cast_le.mpr (Finset.mem_Icc.mp hh).2) hM
  rw [highBand_middle_weight_eq_inv_sq_of_le H (h : ℝ) hH hhpos hhM]

/-- The low-frequency plateau is the finite truncation of the classical
Bernoulli B₂ Fourier series. The infinite series is evaluated exactly by
the imported Fourier identity; this lemma identifies the truncation used
by the high-mode partition with its canonical reciprocal-square terms. -/
theorem highBand_middle_low_plateau_eq_bernoulli_partial
    (M : ℕ) (H : ℝ) (hH : 0 < H)
    (hM : (M : ℝ) ≤ 4 * H / 3) (x : ℝ) :
    (∑ h ∈ Finset.Icc 1 M,
      highBandMiddleWeight H (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * x)) =
    ∑ h ∈ Finset.Icc 1 M,
      1 / (h : ℝ) ^ 2 *
        Real.cos (2 * Real.pi * (h : ℝ) * x) := by
  rw [highBand_middle_low_plateau_eq_reciprocal_sum M H hH hM x]
  apply Finset.sum_congr rfl
  intro h hh
  rw [show (h : ℝ) ^ (-2 : ℝ) = 1 / (h : ℝ) ^ 2 by
    rw [Real.rpow_neg (by positivity : (0 : ℝ) ≤ (h : ℝ)), Real.rpow_two]
    ring]


/-- The complete reciprocal-square Fourier series on each small column
is exactly the Bernoulli main term.  This is the infinite-series evaluation
underlying the finite low-frequency plateau; a quantitative finite-tail
estimate is still a separate obligation. -/
theorem highBand_middle_full_bernoulli_eval
    (A N : ℕ) :
    (∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) * ∑' h : ℕ,
        1 / (h : ℝ) ^ 2 *
          Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))) =
      Real.pi ^ 2 * ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ))) := by
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro a ha
  have ha0 : 0 < (a : ℝ) := by
    exact_mod_cast (Finset.mem_Icc.mp ha).1
  have hFourier := B2_fr_hasSum
    ((N : ℝ) / (a : ℝ))
    (div_nonneg (Nat.cast_nonneg N) (le_of_lt ha0))
  calc
    (a : ℝ) * ∑' h : ℕ,
        1 / (h : ℝ) ^ 2 *
          Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))
        = (a : ℝ) * (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ)))) := by
            rw [hFourier.tsum_eq]
    _ = Real.pi ^ 2 * ((a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ)))) := by ring

/-- Integral-test tail for the reciprocal-square series, proved by
the elementary telescoping majorant.
 -/
private theorem highBand_tsum_inv_sq_tail_le (c : ℝ) (hc : 0 < c) :
    (∑' n : ℕ, 1 / (c + (n : ℝ) + 1) ^ 2) ≤ 1 / c := by
  have hpartial : ∀ n : ℕ,
      (∑ i ∈ Finset.range n, 1 / (c + (i : ℝ) + 1) ^ 2) ≤
        1 / c - 1 / (c + (n : ℝ)) := by
    intro n
    induction n with
    | zero =>
        simp
    | succ n ih =>
        rw [Finset.sum_range_succ]
        have hx : 0 < c + (n : ℝ) := by positivity
        have hstep :
            1 / (c + (n : ℝ) + 1) ^ 2 ≤
              1 / (c + (n : ℝ)) - 1 / (c + (n : ℝ) + 1) := by
          have hden :
              (c + (n : ℝ)) * (c + (n : ℝ) + 1) ≤
                (c + (n : ℝ) + 1) ^ 2 := by nlinarith
          have hrecip := one_div_le_one_div_of_le
            (mul_pos hx (by positivity)) hden
          have heq :
              1 / (c + (n : ℝ)) - 1 / (c + (n : ℝ) + 1) =
                1 / ((c + (n : ℝ)) * (c + (n : ℝ) + 1)) := by
            field_simp
            <;> ring
          rw [heq]
          exact hrecip
        calc
          (∑ i ∈ Finset.range n, 1 / (c + (i : ℝ) + 1) ^ 2) +
              1 / (c + (n : ℝ) + 1) ^ 2
              ≤ (1 / c - 1 / (c + (n : ℝ))) +
                  (1 / (c + (n : ℝ)) - 1 / (c + (n : ℝ) + 1)) :=
                add_le_add ih hstep
          _ = 1 / c - 1 / (c + ((n + 1 : ℕ) : ℝ)) := by
            rw [Nat.cast_succ]
            ring
  apply Real.tsum_le_of_sum_range_le (fun _ => by positivity)
  intro n
  exact (hpartial n).trans
    (sub_le_self _ (by positivity : 0 ≤ 1 / (c + (n : ℝ))))
/-- The finite reciprocal-square Fourier prefix approximates the
Bernoulli value with the sharp integral-test tail `1/M`.
The zero-frequency term is zero, so the natural-number tsum splits at M+1. -/
theorem highBand_reciprocal_fourier_partial_tail_le
    (M : ℕ) (hM : 1 ≤ M) (x : ℝ) (hx : 0 ≤ x) :
    |Real.pi ^ 2 * B2 (fr x) -
      ∑ h ∈ Finset.Icc 1 M,
        1 / (h : ℝ) ^ 2 * Real.cos (2 * Real.pi * (h : ℝ) * x)| ≤
      1 / (M : ℝ) := by
  let f : ℕ → ℝ := fun h =>
    1 / (h : ℝ) ^ 2 * Real.cos (2 * Real.pi * (h : ℝ) * x)
  have hseries := B2_fr_hasSum x hx
  have hsplit := hseries.summable.sum_add_tsum_nat_add (M + 1)
  have hfin : ∀ K : ℕ, (∑ h ∈ Finset.range (K + 1), f h) = ∑ h ∈ Finset.Icc 1 K, f h := by
    intro K
    induction K with
    | zero => simp [f]
    | succ K ih =>
      rw [Finset.sum_range_succ, ih, Finset.sum_Icc_succ_top (by omega)]
  have hfinite :
      (∑ h ∈ Finset.range (M + 1), f h) =
        ∑ h ∈ Finset.Icc 1 M, f h := hfin M
  have hmajor : Summable (fun n : ℕ =>
      1 / ((n + M + 1 : ℕ) : ℝ) ^ 2) := by
    have hbase : Summable (fun n : ℕ => 1 / (n : ℝ) ^ 2) :=
      (Real.summable_one_div_nat_pow (p := 2)).2 (by norm_num)
    exact (summable_nat_add_iff (M + 1)).2 hbase
  have hterm : ∀ n : ℕ,
      ‖f (n + (M + 1))‖ ≤
        1 / ((n + M + 1 : ℕ) : ℝ) ^ 2 := by
    intro n
    unfold f
    have e : n + (M + 1) = n + M + 1 := by omega
    rw [e, Real.norm_eq_abs, abs_mul]
    have hp : 0 ≤ 1 / ((n + M + 1 : ℕ) : ℝ) ^ 2 := by positivity
    rw [abs_of_nonneg hp]
    have hc : |Real.cos (2 * Real.pi * ((n + M + 1 : ℕ) : ℝ) * x)| ≤ 1 :=
      Real.abs_cos_le_one _
    exact mul_le_of_le_one_right hp hc
  have hnormSummable : Summable (fun n : ℕ => ‖f (n + (M + 1))‖) :=
    hmajor.of_nonneg_of_le (fun _ => norm_nonneg _) hterm
  have hnorm :
      ‖∑' n : ℕ, f (n + (M + 1))‖ ≤
        ∑' n : ℕ, 1 / ((n + M + 1 : ℕ) : ℝ) ^ 2 :=
    (norm_tsum_le_tsum_norm hnormSummable).trans
      (hnormSummable.tsum_le_tsum hterm hmajor)
  have htail :
      (∑' n : ℕ, 1 / ((n + M + 1 : ℕ) : ℝ) ^ 2) ≤
        1 / (M : ℝ) := by
    have h := highBand_tsum_inv_sq_tail_le (M : ℝ)
      (show 0 < (M : ℝ) by exact_mod_cast hM)
    simpa [Nat.cast_add, Nat.cast_one, add_assoc, add_comm, add_left_comm] using h
  have hsplit' :
      Real.pi ^ 2 * B2 (fr x) =
        (∑ h ∈ Finset.range (M + 1), f h) +
          ∑' n : ℕ, f (n + (M + 1)) := by
    rw [← hseries.tsum_eq]
    exact hsplit.symm
  rw [hfinite] at hsplit'
  have hdiff :
      Real.pi ^ 2 * B2 (fr x) -
        ∑ h ∈ Finset.Icc 1 M, f h =
        ∑' n : ℕ, f (n + (M + 1)) := by linarith [hsplit']
  rw [hdiff, ← Real.norm_eq_abs]
  exact hnorm.trans htail

/-- Summing the finite Fourier-tail estimate over the weighted
small columns costs at most A²/M.  This is the quantitative bridge from
the exact Bernoulli main term to its finite reciprocal-square prefix. -/
theorem highBand_reciprocal_fourier_partial_tail_small_columns_le
    (A M N : ℕ) (hM : 1 ≤ M) :
    |∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) *
        (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ))) -
          ∑ h ∈ Finset.Icc 1 M,
            1 / (h : ℝ) ^ 2 *
              Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))| ≤
      (A : ℝ) ^ 2 / (M : ℝ) := by
  have hcard : (Finset.Icc 1 A).card ≤ A := by
    have heq : Finset.Icc 1 A = (Finset.range A).image Nat.succ := by
      ext a
      constructor
      · intro ha
        rcases Finset.mem_Icc.mp ha with ⟨ha1, haA⟩
        refine Finset.mem_image.mpr ⟨a - 1, Finset.mem_range.mpr ?_, ?_⟩
        · omega
        · omega
      · intro ha
        rcases Finset.mem_image.mp ha with ⟨b, hb, hba⟩
        have hb' : b < A := Finset.mem_range.mp hb
        rw [← hba]
        exact Finset.mem_Icc.mpr ⟨by omega, Nat.succ_le_of_lt hb'⟩
    rw [heq, Finset.card_image_of_injective]
    · simp
    · exact Nat.succ_injective
  have hpoint (a : ℕ) (ha : a ∈ Finset.Icc 1 A) :
      |Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ))) -
        ∑ h ∈ Finset.Icc 1 M,
          1 / (h : ℝ) ^ 2 *
            Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))| ≤
        1 / (M : ℝ) := by
    have ha0 : 0 < a := by
      have := (Finset.mem_Icc.mp ha).1
      omega
    exact highBand_reciprocal_fourier_partial_tail_le M hM
      ((N : ℝ) / (a : ℝ))
      (div_nonneg (Nat.cast_nonneg N) (le_of_lt (by exact_mod_cast ha0)))
  have hterm (a : ℕ) (ha : a ∈ Finset.Icc 1 A) :
      |(a : ℝ) *
        (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ))) -
          ∑ h ∈ Finset.Icc 1 M,
            1 / (h : ℝ) ^ 2 *
              Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))| ≤
        (A : ℝ) / (M : ℝ) := by
    rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg a)]
    have hmul :
        (a : ℝ) * (1 / (M : ℝ)) = (a : ℝ) / (M : ℝ) := by
      ring
    calc
      (a : ℝ) * |Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ))) -
          ∑ h ∈ Finset.Icc 1 M,
            1 / (h : ℝ) ^ 2 *
              Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))|
          ≤ (a : ℝ) * (1 / (M : ℝ)) :=
        mul_le_mul_of_nonneg_left (hpoint a ha) (Nat.cast_nonneg a)
      _ = (a : ℝ) / (M : ℝ) := hmul
      _ ≤ (A : ℝ) / (M : ℝ) := by
        apply div_le_div_of_nonneg_right
        · exact_mod_cast (Finset.mem_Icc.mp ha).2
        · positivity
  calc
    |∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ))) -
            ∑ h ∈ Finset.Icc 1 M,
              1 / (h : ℝ) ^ 2 *
                Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))|
        ≤ ∑ a ∈ Finset.Icc 1 A,
          |(a : ℝ) *
            (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ))) -
              ∑ h ∈ Finset.Icc 1 M,
                1 / (h : ℝ) ^ 2 *
                  Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))| :=
          Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _a ∈ Finset.Icc 1 A, (A : ℝ) / (M : ℝ) :=
      Finset.sum_le_sum fun a ha => hterm a ha
    _ = ((Finset.Icc 1 A).card : ℝ) * ((A : ℝ) / (M : ℝ)) := by
      rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ (A : ℝ) ^ 2 / (M : ℝ) := by
      have hcard' : ((Finset.Icc 1 A).card : ℝ) ≤ (A : ℝ) := by
        exact_mod_cast hcard
      have hnonneg : 0 ≤ (A : ℝ) / (M : ℝ) := by positivity
      calc
        ((Finset.Icc 1 A).card : ℝ) * ((A : ℝ) / (M : ℝ))
            ≤ (A : ℝ) * ((A : ℝ) / (M : ℝ)) :=
              mul_le_mul_of_nonneg_right hcard' hnonneg
        _ = (A : ℝ) ^ 2 / (M : ℝ) := by ring

/-- The middle transition and every active high band together have a
uniform small-column bound.  This is the complete quantitative estimate
for the non-plateau part of the finite Bernoulli partition; the low
plateau is deliberately left as its Bernoulli main term. -/
theorem highBand_middle_transition_and_high_bands_small_columns_le
    (A J : ℕ) (H x : ℝ) (hH : 1 ≤ H) :
    |(∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
            highBandMiddleWeight H (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x))) +
      ((∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Ioc
                (⌊2 * (H * (2 : ℝ) ^ (j + 1)) / 3⌋₊)
                (⌊H * (2 : ℝ) ^ (j + 1)⌋₊),
                highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * x))) +
        (∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Ioc
                (⌊H * (2 : ℝ) ^ (j + 1)⌋₊)
                (⌈2 * (H * (2 : ℝ) ^ (j + 1))⌉₊),
                highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * x))))| ≤
      (A : ℝ) ^ 2 * (95 / (16 * H)) := by
  have htransition :=
    highBand_middle_transition_cosine_small_columns_le A H x hH
  have hhigh := highBand_all_high_bands_small_columns_le A J H x
    (by positivity)
  calc
    |(∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
            highBandMiddleWeight H (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x))) +
      ((∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Ioc
                (⌊2 * (H * (2 : ℝ) ^ (j + 1)) / 3⌋₊)
                (⌊H * (2 : ℝ) ^ (j + 1)⌋₊),
                highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * x))) +
        (∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Ioc
                (⌊H * (2 : ℝ) ^ (j + 1)⌋₊)
                (⌈2 * (H * (2 : ℝ) ^ (j + 1))⌉₊),
                highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * x))))|
        ≤
      |∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
            highBandMiddleWeight H (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * x))| +
      |(∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Ioc
                (⌊2 * (H * (2 : ℝ) ^ (j + 1)) / 3⌋₊)
                (⌊H * (2 : ℝ) ^ (j + 1)⌋₊),
                highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * x))) +
        (∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Ioc
                (⌊H * (2 : ℝ) ^ (j + 1)⌋₊)
                (⌈2 * (H * (2 : ℝ) ^ (j + 1))⌉₊),
                highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * x)))| := by
      simpa only [Real.norm_eq_abs] using
        (norm_add_le
          (∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
                highBandMiddleWeight H (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * x)))
          ((∑ j ∈ Finset.range J,
              ∑ a ∈ Finset.Icc 1 A,
                (a : ℝ) *
                  (∑ h ∈ Finset.Ioc
                    (⌊2 * (H * (2 : ℝ) ^ (j + 1)) / 3⌋₊)
                    (⌊H * (2 : ℝ) ^ (j + 1)⌋₊),
                    highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                      Real.cos (2 * Real.pi * (h : ℝ) * x))) +
            (∑ j ∈ Finset.range J,
              ∑ a ∈ Finset.Icc 1 A,
                (a : ℝ) *
                  (∑ h ∈ Finset.Ioc
                    (⌊H * (2 : ℝ) ^ (j + 1)⌋₊)
                    (⌈2 * (H * (2 : ℝ) ^ (j + 1))⌉₊),
                    highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                      Real.cos (2 * Real.pi * (h : ℝ) * x)))))
    _ ≤ (A : ℝ) ^ 2 * (27 / (16 * H)) +
        (A : ℝ) ^ 2 * (17 / (4 * H)) :=
      add_le_add htransition hhigh
    _ = (A : ℝ) ^ 2 * (95 / (16 * H)) := by ring

/-- The first higher-spline specialization is exactly the quadratic
Bernoulli remainder sum.  Here the degree-one coefficient stencil has
coefficients `(1,0)` and the normalization is `2!`; this is the
same B₂ object appearing in the reciprocal-square Fourier evaluation. -/
theorem highBand_splineBernS_zero_eq_mod_remainder
    (A N : ℕ) :
    splineBernS 0 1 N A =
      -(1 / 2 : ℚ) *
        ∑ a ∈ Finset.Icc 1 A, (a : ℚ) *
          (Polynomial.bernoulli 2).eval
            ((((N % a : ℕ) : ℚ) / (a : ℚ))) := by
  have hc0 : higherSplineCoeff 1 0 = 1 := by
    norm_num [higherSplineCoeff]
  have hc1 : higherSplineCoeff 1 1 = 0 := by
    norm_num [higherSplineCoeff]
  unfold splineBernS splineDen
  simp [hc0, hc1, higherSplineCoeff]

end ThreeTen
end DirichletDivisor



/-- For a natural quotient, the real fractional part is exactly the
remainder divided by the divisor.  The proof pins down the real floor
from the Euclidean division inequalities, so no floor-cast API lemma is
needed. -/
theorem highBand_nat_div_fr_eq_mod (N a : ℕ) (ha : 0 < a) :
    fr ((N : ℝ) / (a : ℝ)) =
      ((N % a : ℕ) : ℝ) / (a : ℝ) := by
  have haR : 0 < (a : ℝ) := by exact_mod_cast ha
  have hdivmod :
      (N : ℝ) =
        (a : ℝ) * ((N / a : ℕ) : ℝ) + ((N % a : ℕ) : ℝ) := by
    exact_mod_cast (Nat.div_add_mod N a).symm
  have hrem : ((N % a : ℕ) : ℝ) < (a : ℝ) := by
    exact_mod_cast (Nat.mod_lt N ha)
  let x : ℝ := (N : ℝ) / (a : ℝ)
  have hqle : ((N / a : ℕ) : ℝ) ≤ x := by
    dsimp [x]
    apply (le_div_iff₀ haR).2
    nlinarith [hdivmod]
  have hlt : x < ((N / a : ℕ) : ℝ) + 1 := by
    dsimp [x]
    apply (div_lt_iff₀ haR).2
    nlinarith [hdivmod, hrem]
  have hfloor : ⌊x⌋₊ = N / a := by
    apply Nat.le_antisymm
    · by_contra h
      have hnat : N / a + 1 ≤ ⌊x⌋₊ := by omega
      have hcast : ((N / a : ℕ) : ℝ) + 1 ≤ (⌊x⌋₊ : ℝ) := by
        exact_mod_cast hnat
      have hfloor_le : (⌊x⌋₊ : ℝ) ≤ x :=
        Nat.floor_le (by dsimp [x]; positivity)
      linarith
    · by_contra h
      have hnat : ⌊x⌋₊ + 1 ≤ N / a := by omega
      have hcast : (⌊x⌋₊ : ℝ) + 1 ≤ ((N / a : ℕ) : ℝ) := by
        exact_mod_cast hnat
      have hfloor_lt : x < (⌊x⌋₊ : ℝ) + 1 :=
        Nat.lt_floor_add_one x
      linarith
  change x - (⌊x⌋₊ : ℝ) = ((N % a : ℕ) : ℝ) / (a : ℝ)
  rw [hfloor]
  dsimp [x]
  field_simp [haR.ne']
  nlinarith [hdivmod]

/-- The degree-two rational Bernoulli polynomial is x² - x + 1/6. -/
theorem highBand_bernoulli2_eval_rat (x : ℚ) :
    (Polynomial.bernoulli 2).eval x = x ^ 2 - x + 1 / 6 := by
  rw [bernoulli_eval_expand 2 x]
  norm_num [Finset.sum_range_succ, bernoulli_zero, bernoulli_one,
    bernoulli_two] <;> ring

/-- Evaluation of the rational Bernoulli polynomial at the Euclidean
remainder agrees with the real periodic Bernoulli function. -/
theorem highBand_bernoulli2_mod_eval (N a : ℕ) (ha : 0 < a) :
    ((Polynomial.bernoulli 2).eval
      ((((N % a : ℕ) : ℚ) / (a : ℚ))) : ℝ) =
      B2 (fr ((N : ℝ) / (a : ℝ))) := by
  let q : ℚ := ((N % a : ℕ) : ℚ) / (a : ℚ)
  have hpoly := highBand_bernoulli2_eval_rat q
  have hpolyR :
      ((Polynomial.bernoulli 2).eval q : ℝ) =
        (q : ℝ) ^ 2 - (q : ℝ) + 1 / 6 := by
    exact_mod_cast hpoly
  have hqR :
      (q : ℝ) = ((N % a : ℕ) : ℝ) / (a : ℝ) := by
    dsimp [q]
    norm_cast
  have hfrac := highBand_nat_div_fr_eq_mod N a ha
  rw [hfrac]
  unfold B2
  rw [← hqR, hpolyR]

/-- The first higher-spline Bernoulli remainder is exactly
-1/2 times the real weighted B₂({N/a}) sum. -/
theorem highBand_splineBernS_zero_eq_real_B2 (A N : ℕ) :
    (splineBernS 0 1 N A : ℝ) =
      -(1 / 2 : ℝ) *
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ))) := by
  have hsum :
      (algebraMap ℚ ℝ)
        (∑ a ∈ Finset.Icc 1 A,
          (a : ℚ) *
            (Polynomial.bernoulli 2).eval
              ((((N % a : ℕ) : ℚ) / (a : ℚ)))) =
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ))) := by
    rw [map_sum]
    apply Finset.sum_congr rfl
    intro a ha
    have ha0 : 0 < a := by
      have := Finset.mem_Icc.mp ha
      omega
    change
      (algebraMap ℚ ℝ)
        ((a : ℚ) *
          (Polynomial.bernoulli 2).eval
            ((((N % a : ℕ) : ℚ) / (a : ℚ)))) =
        (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ)))
    rw [map_mul, map_natCast, highBand_bernoulli2_mod_eval N a ha0]
  rw [highBand_splineBernS_zero_eq_mod_remainder]
  change
    (algebraMap ℚ ℝ)
      (-(1 / 2 : ℚ) *
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℚ) *
            (Polynomial.bernoulli 2).eval
              ((((N % a : ℕ) : ℚ) / (a : ℚ)))) =
      -(1 / 2 : ℝ) *
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ)))
  have hhalf : (algebraMap ℚ ℝ) (-(1 / 2 : ℚ)) =
      -(1 / 2 : ℝ) := by
    norm_num
  rw [map_mul, hhalf, map_sum, hsum]

/-- The finite reciprocal-square prefix approximates the first
higher-spline remainder with the same A²/M error as the Bernoulli
Fourier tail. This is the actual spline-to-Fourier evaluator bridge. -/
theorem highBand_splineBernS_fourier_prefix_le
    (A M N : ℕ) (hM : 1 ≤ M) :
    |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) -
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Icc 1 M,
            1 / (h : ℝ) ^ 2 *
              Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))| ≤
      (A : ℝ) ^ 2 / (M : ℝ) := by
  have hspline := highBand_splineBernS_zero_eq_real_B2 A N
  have htail :=
    highBand_reciprocal_fourier_partial_tail_small_columns_le A M N hM
  have hscale :
      (-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) =
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) *
            (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ)))) := by
    rw [hspline]
    calc
      (-2 * Real.pi ^ 2) *
          (-(1 / 2 : ℝ) *
            ∑ a ∈ Finset.Icc 1 A,
              (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ)))) =
          Real.pi ^ 2 *
            (∑ a ∈ Finset.Icc 1 A,
              (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ)))) := by ring
      _ = ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ)))) := by
        rw [← Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro a ha
        ring
  have hidentity :
      (-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) -
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) *
            (∑ h ∈ Finset.Icc 1 M,
              1 / (h : ℝ) ^ 2 *
                Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))) =
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ))) -
            ∑ h ∈ Finset.Icc 1 M,
              1 / (h : ℝ) ^ 2 *
                Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))) := by
    rw [hscale, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro a ha
    ring
  rw [hidentity]
  exact htail
