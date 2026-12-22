import DirichletDivisor.FrequencyLocalized.HighBandBernoulliPartition
import DirichletDivisor.ThreeTen.BernoulliReal
import DirichletDivisor.HigherSplineMain

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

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
  unfold splineBernS splineDen
  norm_num [Finset.sum_range_succ, higherSplineCoeff]


/-- The degree-two Bernoulli polynomial is the usual quadratic. -/
theorem highBand_bernoulli2_eval_rat (x : ℚ) :
    (Polynomial.bernoulli 2).eval x = x ^ 2 - x + 1 / 6 := by
  norm_num [Polynomial.bernoulli_def, bernoulli_zero, bernoulli_one,
    bernoulli_two, Finset.sum_range_succ]
  ring

/-- The fractional part of a natural quotient is its Euclidean
remainder divided by the divisor. -/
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

/-- Rational Bernoulli evaluation at the remainder is the real
periodic Bernoulli function after casting to ℝ. -/
theorem highBand_bernoulli2_mod_eval (N a : ℕ) (ha : 0 < a) :
    (((Polynomial.bernoulli 2).eval
      ((((N % a : ℕ) : ℚ) / (a : ℚ)) : ℚ) : ℚ) : ℝ) =
      B2 (fr ((N : ℝ) / (a : ℝ))) := by
  let q : ℚ := ((N % a : ℕ) : ℚ) / (a : ℚ)
  have hpoly := highBand_bernoulli2_eval_rat q
  have hpolyR :
      (((Polynomial.bernoulli 2).eval q : ℚ) : ℝ) =
        (q : ℝ) ^ 2 - (q : ℝ) + 1 / 6 := by
    rw [hpoly]
    push_cast
    ring
  have hqR :
      (q : ℝ) = ((N % a : ℕ) : ℝ) / (a : ℝ) := by
    dsimp [q]
    push_cast
    rfl
  rw [highBand_nat_div_fr_eq_mod N a ha]
  change (((Polynomial.bernoulli 2).eval q : ℚ) : ℝ) =
    (((N % a : ℕ) : ℝ) / (a : ℝ)) ^ 2 -
      ((N % a : ℕ) : ℝ) / (a : ℝ) + 1 / 6
  rw [hpolyR, hqR]

/-- The first higher-spline Bernoulli remainder is exactly the real
weighted B₂({N/a}) sum. -/
theorem highBand_splineBernS_zero_eq_real_B2 (A N : ℕ) :
    (splineBernS 0 1 N A : ℝ) =
      -(1 / 2 : ℝ) *
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ))) := by
  rw [highBand_splineBernS_zero_eq_mod_remainder]
  have hsum :
      (algebraMap ℚ ℝ)
        (∑ a ∈ Finset.Icc 1 A,
          (a : ℚ) *
            ((Polynomial.bernoulli 2).eval
              ((((N % a : ℕ) : ℚ) / (a : ℚ)) : ℚ) : ℚ)) =
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ))) := by
    rw [map_sum]
    apply Finset.sum_congr rfl
    intro a ha
    have ha0 : 0 < a := by
      have := Finset.mem_Icc.mp ha
      omega
    rw [map_mul]
    change (a : ℝ) *
      (((Polynomial.bernoulli 2).eval
        ((((N % a : ℕ) : ℚ) / (a : ℚ)) : ℚ) : ℚ) : ℝ) =
      (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ)))
    rw [highBand_bernoulli2_mod_eval N a ha0]
  change (algebraMap ℚ ℝ)
      (-(1 / 2 : ℚ) *
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℚ) *
            ((Polynomial.bernoulli 2).eval
              ((((N % a : ℕ) : ℚ) / (a : ℚ)) : ℚ) : ℚ)) =
    -(1 / 2 : ℝ) *
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ)))
  rw [map_mul]
  have hhalf : (algebraMap ℚ ℝ) (-(1 / 2 : ℚ)) = -(1 / 2 : ℝ) := by
    norm_num
  rw [hhalf, hsum]


/-- The higher-spline remainder is quantitatively approximated by the
finite reciprocal-square cosine prefix.  The error is the already
established small-column Fourier tail A²/M. -/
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
  have hscale :
      (-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) =
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) *
            (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ)))) := by
    calc
      (-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) =
          Real.pi ^ 2 *
            ∑ a ∈ Finset.Icc 1 A,
              (a : ℝ) * B2 (fr ((N : ℝ) / (a : ℝ))) := by
                rw [hspline]
                ring
      _ = ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ)))) := by
                rw [Finset.mul_sum]
                apply Finset.sum_congr rfl
                intro a ha
                ring
  rw [hscale]
  have htail :=
    highBand_reciprocal_fourier_partial_tail_small_columns_le A M N hM
  rw [← Finset.sum_sub_distrib]
  change
    |∑ a ∈ Finset.Icc 1 A,
      ((a : ℝ) *
          (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ)))) -
        (a : ℝ) *
          (∑ h ∈ Finset.Icc 1 M,
            1 / (h : ℝ) ^ 2 *
              Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))))| ≤
      (A : ℝ) ^ 2 / (M : ℝ)
  have hsum :
      (∑ a ∈ Finset.Icc 1 A,
        ((a : ℝ) *
            (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ)))) -
          (a : ℝ) *
            (∑ h ∈ Finset.Icc 1 M,
              1 / (h : ℝ) ^ 2 *
                Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))) =
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ))) -
            ∑ h ∈ Finset.Icc 1 M,
              1 / (h : ℝ) ^ 2 *
                Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))) := by
    apply Finset.sum_congr rfl
    intro a ha
    ring
  calc
    |∑ a ∈ Finset.Icc 1 A,
        ((a : ℝ) *
            (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ)))) -
          (a : ℝ) *
            (∑ h ∈ Finset.Icc 1 M,
              1 / (h : ℝ) ^ 2 *
                Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))))| =
        |∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) *
            (Real.pi ^ 2 * B2 (fr ((N : ℝ) / (a : ℝ))) -
              ∑ h ∈ Finset.Icc 1 M,
                1 / (h : ℝ) ^ 2 *
                  Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))| := by
          rw [hsum]
    _ ≤ (A : ℝ) ^ 2 / (M : ℝ) := htail


/-- The finite Bernoulli Fourier prefix is resolved exactly into the
middle evaluator and the dyadic high-band evaluators, with the actual
column-dependent divisor phases. The only approximation error is the
reciprocal-square Fourier tail A²/M. -/
theorem highBand_splineBernS_spectral_prefix_le
    (A M N J : ℕ) (H : ℝ)
    (hM : 1 ≤ M) (hH : 0 < H)
    (hcut : (M : ℝ) ≤ H * 2 ^ J) :
    |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) -
      ((∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Icc 1 M,
            highBandMiddleWeight H (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))) +
       (∑ j ∈ Finset.range J,
         ∑ a ∈ Finset.Icc 1 A,
           (a : ℝ) *
             (∑ h ∈ Finset.Icc 1 M,
               highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
                 Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))))| ≤
      (A : ℝ) ^ 2 / (M : ℝ) := by
  let middle : ℕ → ℝ := fun a =>
    ∑ h ∈ Finset.Icc 1 M,
      highBandMiddleWeight H (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))
  let bands : ℕ → ℝ := fun a =>
    ∑ j ∈ Finset.range J,
      ∑ h ∈ Finset.Icc 1 M,
        highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))
  let fourier : ℕ → ℝ := fun a =>
    ∑ h ∈ Finset.Icc 1 M,
      1 / (h : ℝ) ^ 2 *
        Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))
  have hsingle (a : ℕ) : middle a + bands a = fourier a := by
    simpa [middle, bands, fourier] using
      (highBand_bernoulli_fourier_partition M J H
        ((N : ℝ) / (a : ℝ)) hH hcut)
  have hswap :
      (∑ a ∈ Finset.Icc 1 A, (a : ℝ) * bands a) =
        ∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Icc 1 M,
                highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))) := by
    dsimp [bands]
    calc
      (∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) *
            ∑ j ∈ Finset.range J,
              ∑ h ∈ Finset.Icc 1 M,
                highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))) =
        ∑ a ∈ Finset.Icc 1 A,
          ∑ j ∈ Finset.range J,
            (a : ℝ) *
              ∑ h ∈ Finset.Icc 1 M,
                highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))) := by
            apply Finset.sum_congr rfl
            intro a ha
            rw [Finset.mul_sum]
      _ = ∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              ∑ h ∈ Finset.Icc 1 M,
                highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))) := by
            rw [Finset.sum_comm]
  have hdecomp :
      (∑ a ∈ Finset.Icc 1 A, (a : ℝ) * middle a) +
        (∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Icc 1 M,
                highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))) =
      ∑ a ∈ Finset.Icc 1 A, (a : ℝ) * fourier a := by
    rw [← hswap, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro a ha
    rw [← mul_add, hsingle a]
  have hprefix :
      |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) -
        ∑ a ∈ Finset.Icc 1 A, (a : ℝ) * fourier a| ≤
        (A : ℝ) ^ 2 / (M : ℝ) := by
    simpa [fourier] using
      (highBand_splineBernS_fourier_prefix_le A M N hM)
  calc
    |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) -
        ((∑ a ∈ Finset.Icc 1 A, (a : ℝ) * middle a) +
         (∑ j ∈ Finset.range J,
           ∑ a ∈ Finset.Icc 1 A,
             (a : ℝ) *
               (∑ h ∈ Finset.Icc 1 M,
                 highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
                   Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ))))))| =
      |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) -
        ∑ a ∈ Finset.Icc 1 A, (a : ℝ) * fourier a| := by
          rw [hdecomp]
    _ ≤ (A : ℝ) ^ 2 / (M : ℝ) := hprefix


/-- The transition-plus-high-band estimate with a separate phase on each
small column.  The common-phase estimate is applied at one column and then
summed with the actual column weights.  This is the interface needed for
the divisor phases x_a = N/a; replacing them by one common phase would be
an invalid substitution. -/
theorem highBand_middle_transition_and_high_bands_phase_varying_small_columns_le
    (A J : ℕ) (H : ℝ) (phase : ℕ → ℝ) (hH : 1 ≤ H) :
    |(∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
            highBandMiddleWeight H (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a))) +
      ((∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Ioc
                (⌊2 * (H * (2 : ℝ) ^ (j + 1)) / 3⌋₊)
                (⌊H * (2 : ℝ) ^ (j + 1)⌋₊),
                highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * phase a))) +
        (∑ j ∈ Finset.range J,
          ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Ioc
                (⌊H * (2 : ℝ) ^ (j + 1)⌋₊)
                (⌈2 * (H * (2 : ℝ) ^ (j + 1))⌉₊),
                highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * phase a))))| ≤
      (A : ℝ) ^ 2 * (95 / (16 * H)) := by
  let S := Finset.Icc 1 A
  let middle : ℕ → ℝ := fun a =>
    ∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) (⌈2 * H⌉₊),
      highBandMiddleWeight H (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * phase a)
  let bandIn : ℕ → ℕ → ℝ := fun a j =>
    ∑ h ∈ Finset.Ioc
      (⌊2 * (H * (2 : ℝ) ^ (j + 1)) / 3⌋₊)
      (⌊H * (2 : ℝ) ^ (j + 1)⌋₊),
      highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * phase a)
  let bandTail : ℕ → ℕ → ℝ := fun a j =>
    ∑ h ∈ Finset.Ioc
      (⌊H * (2 : ℝ) ^ (j + 1)⌋₊)
      (⌈2 * (H * (2 : ℝ) ^ (j + 1))⌉₊),
      highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * phase a)
  change
    |(∑ a ∈ S, (a : ℝ) * middle a) +
      ((∑ j ∈ Finset.range J,
          ∑ a ∈ S, (a : ℝ) * bandIn a j) +
        (∑ j ∈ Finset.range J,
          ∑ a ∈ S, (a : ℝ) * bandTail a j))| ≤
      (A : ℝ) ^ 2 * (95 / (16 * H))
  have hsingle (a : ℕ) :
      |middle a +
        ((∑ j ∈ Finset.range J, bandIn a j) +
          (∑ j ∈ Finset.range J, bandTail a j))| ≤
        95 / (16 * H) := by
    have h :=
      highBand_middle_transition_and_high_bands_small_columns_le
        1 J H (phase a) hH
    simpa [middle, bandIn, bandTail] using h
  have hIn :
      (∑ j ∈ Finset.range J,
        ∑ a ∈ S, (a : ℝ) * bandIn a j) =
      ∑ a ∈ S, (a : ℝ) *
        (∑ j ∈ Finset.range J, bandIn a j) := by
    calc
      (∑ j ∈ Finset.range J,
        ∑ a ∈ S, (a : ℝ) * bandIn a j) =
        ∑ a ∈ S,
          ∑ j ∈ Finset.range J, (a : ℝ) * bandIn a j := by
            rw [Finset.sum_comm]
      _ = ∑ a ∈ S, (a : ℝ) *
          (∑ j ∈ Finset.range J, bandIn a j) := by
            apply Finset.sum_congr rfl
            intro a ha
            rw [Finset.mul_sum]
  have hTail :
      (∑ j ∈ Finset.range J,
        ∑ a ∈ S, (a : ℝ) * bandTail a j) =
      ∑ a ∈ S, (a : ℝ) *
        (∑ j ∈ Finset.range J, bandTail a j) := by
    calc
      (∑ j ∈ Finset.range J,
        ∑ a ∈ S, (a : ℝ) * bandTail a j) =
        ∑ a ∈ S,
          ∑ j ∈ Finset.range J, (a : ℝ) * bandTail a j := by
            rw [Finset.sum_comm]
      _ = ∑ a ∈ S, (a : ℝ) *
          (∑ j ∈ Finset.range J, bandTail a j) := by
            apply Finset.sum_congr rfl
            intro a ha
            rw [Finset.mul_sum]
  have htails :
      (∑ a ∈ S, (a : ℝ) * (∑ j ∈ Finset.range J, bandIn a j)) +
        (∑ a ∈ S, (a : ℝ) * (∑ j ∈ Finset.range J, bandTail a j)) =
      ∑ a ∈ S, (a : ℝ) *
        ((∑ j ∈ Finset.range J, bandIn a j) +
          (∑ j ∈ Finset.range J, bandTail a j)) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro a ha
    ring
  have hcombine :
      (∑ a ∈ S, (a : ℝ) * middle a) +
        ((∑ a ∈ S, (a : ℝ) * (∑ j ∈ Finset.range J, bandIn a j)) +
          (∑ a ∈ S, (a : ℝ) * (∑ j ∈ Finset.range J, bandTail a j))) =
      ∑ a ∈ S, (a : ℝ) *
        (middle a +
          ((∑ j ∈ Finset.range J, bandIn a j) +
            (∑ j ∈ Finset.range J, bandTail a j))) := by
    calc
      _ = (∑ a ∈ S, (a : ℝ) * middle a) +
          (∑ a ∈ S, (a : ℝ) *
            ((∑ j ∈ Finset.range J, bandIn a j) +
              (∑ j ∈ Finset.range J, bandTail a j))) := by
            rw [htails]
      _ = ∑ a ∈ S,
          ((a : ℝ) * middle a +
            (a : ℝ) *
              ((∑ j ∈ Finset.range J, bandIn a j) +
                (∑ j ∈ Finset.range J, bandTail a j))) := by
            rw [← Finset.sum_add_distrib]
      _ = ∑ a ∈ S, (a : ℝ) *
          (middle a +
            ((∑ j ∈ Finset.range J, bandIn a j) +
              (∑ j ∈ Finset.range J, bandTail a j))) := by
            apply Finset.sum_congr rfl
            intro a ha
            ring
  rw [hIn, hTail, hcombine]
  have hcard : S.card ≤ A := by
    dsimp [S]
    rw [Nat.card_Icc]
    omega
  have hweight :
      (∑ a ∈ S, (a : ℝ)) ≤ (A : ℝ) ^ 2 := by
    calc
      (∑ a ∈ S, (a : ℝ)) ≤
          ∑ _a ∈ S, (A : ℝ) := by
            apply Finset.sum_le_sum
            intro a ha
            exact_mod_cast (Finset.mem_Icc.mp ha).2
      _ = (S.card : ℝ) * (A : ℝ) := by simp
      _ ≤ (A : ℝ) * (A : ℝ) := by
            exact mul_le_mul_of_nonneg_right
              (by exact_mod_cast hcard) (by positivity)
      _ = (A : ℝ) ^ 2 := by ring
  have hterm (a : ℕ) (ha : a ∈ S) :
      |(a : ℝ) *
        (middle a +
          ((∑ j ∈ Finset.range J, bandIn a j) +
            (∑ j ∈ Finset.range J, bandTail a j)))| ≤
        (a : ℝ) * (95 / (16 * H)) := by
    rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg a)]
    exact mul_le_mul_of_nonneg_left (hsingle a)
      (Nat.cast_nonneg a)
  calc
    |∑ a ∈ S, (a : ℝ) *
        (middle a +
          ((∑ j ∈ Finset.range J, bandIn a j) +
            (∑ j ∈ Finset.range J, bandTail a j)))|
        ≤ ∑ a ∈ S,
            |(a : ℝ) *
              (middle a +
                ((∑ j ∈ Finset.range J, bandIn a j) +
                  (∑ j ∈ Finset.range J, bandTail a j)))| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ a ∈ S, (a : ℝ) * (95 / (16 * H)) :=
      Finset.sum_le_sum fun a ha => hterm a ha
    _ = (∑ a ∈ S, (a : ℝ)) * (95 / (16 * H)) := by
      rw [← Finset.sum_mul]
    _ ≤ (A : ℝ) ^ 2 * (95 / (16 * H)) :=
      mul_le_mul_of_nonneg_right hweight (by positivity)


end ThreeTen
end DirichletDivisor
