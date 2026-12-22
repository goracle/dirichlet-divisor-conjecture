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


end ThreeTen
end DirichletDivisor
