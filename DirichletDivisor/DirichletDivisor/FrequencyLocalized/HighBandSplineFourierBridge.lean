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
finite reciprocal-square cosine prefixSum.  The error is the already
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


/-- The finite Bernoulli Fourier prefixSum is resolved exactly into the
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


/-- A finite prefixSum of one high-band coefficient is supported inside
the canonical Poisson window. Splitting that window at floor(T) gives the
in-cutoff interval and its terminal overhang. -/
theorem highBand_finite_coeff_sum_le_canonical_windows
    (M : ℕ) (T : ℝ) (hT : 0 < T) :
    (∑ h ∈ Finset.Icc 1 M, highBandWeight T (h : ℝ)) ≤
      17 / (4 * T) := by
  let S := Finset.Icc 1 M
  let L := ⌊2 * T / 3⌋₊
  let C := ⌊T⌋₊
  let U := ⌈2 * T⌉₊
  let Q := S.filter (fun h => h ∈ Finset.Ioc L U)
  have hzero (h : ℕ) (hh : h ∈ S) (hout : h ∉ Finset.Ioc L U) :
      highBandWeight T (h : ℝ) = 0 := by
    have hout' : h ≤ L ∨ U < h := by
      simp only [Finset.mem_Ioc, not_and_or, not_lt] at hout
      exact hout.imp_right not_le.mp
    rcases hout' with hlow | hhigh
    · have hcast : (h : ℝ) ≤ (L : ℝ) := by exact_mod_cast hlow
      have hL : (L : ℝ) ≤ 2 * T / 3 := by
        dsimp [L]
        exact Nat.floor_le (by positivity)
      exact highBandWeight_zero_of_le T hT (h : ℝ) (hcast.trans hL)
    · have hcast : (U : ℝ) ≤ (h : ℝ) := by exact_mod_cast hhigh.le
      have hU : 2 * T ≤ (U : ℝ) := by
        dsimp [U]
        exact Nat.le_ceil _
      exact highBandWeight_zero_of_ge T hT (h : ℝ) (hU.trans hcast)
  have hremove :
      (∑ h ∈ S, highBandWeight T (h : ℝ)) =
        ∑ h ∈ Q, highBandWeight T (h : ℝ) := by
    calc
      (∑ h ∈ S, highBandWeight T (h : ℝ)) =
          ∑ h ∈ S,
            if h ∈ Finset.Ioc L U then highBandWeight T (h : ℝ) else 0 := by
        apply Finset.sum_congr rfl
        intro h hh
        by_cases hi : h ∈ Finset.Ioc L U
        · simp [hi]
        · simp [hi, hzero h hh hi]
      _ = ∑ h ∈ Q, highBandWeight T (h : ℝ) := by
        rw [← Finset.sum_filter]
  have hqeq :
      (Finset.Ioc L U).filter (fun h => h ∈ Q) = Q := by
    ext h
    simp [Q, and_comm, and_left_comm, and_assoc]
  have hnonneg :
      ∀ h ∈ Finset.Ioc L U, 0 ≤ highBandWeight T (h : ℝ) := by
    intro h hh
    have hhpos : 0 < h := by
      have hh' := Finset.mem_Ioc.mp hh
      omega
    have hpos : 0 < (h : ℝ) := by exact_mod_cast hhpos
    exact (highBand_weight_nonneg_and_le_inv_sq T (h : ℝ) hT hpos).1
  have hqle :
      (∑ h ∈ Q, highBandWeight T (h : ℝ)) ≤
        ∑ h ∈ Finset.Ioc L U, highBandWeight T (h : ℝ) := by
    calc
      (∑ h ∈ Q, highBandWeight T (h : ℝ)) =
          ∑ h ∈ Finset.Ioc L U,
            if h ∈ Q then highBandWeight T (h : ℝ) else 0 := by
        rw [← Finset.sum_filter, hqeq]
      _ ≤ ∑ h ∈ Finset.Ioc L U, highBandWeight T (h : ℝ) := by
        apply Finset.sum_le_sum
        intro h hh
        by_cases hq : h ∈ Q
        · simp [hq]
        · simp only [hq, if_false]
          exact hnonneg h hh
  have hLC : L ≤ C := by
    apply Nat.floor_mono
    nlinarith [hT]
  have hCcast : (C : ℝ) ≤ T := by
    dsimp [C]
    exact Nat.floor_le hT.le
  have hUcast : 2 * T ≤ (U : ℝ) := by
    dsimp [U]
    exact Nat.le_ceil _
  have hCU : C ≤ U := by
    have h : (C : ℝ) ≤ (U : ℝ) := by linarith
    exact_mod_cast h
  have hsplit :
      Finset.Ioc L U = Finset.Ioc L C ∪ Finset.Ioc C U := by
    ext h
    simp only [Finset.mem_Ioc, Finset.mem_union]
    omega
  have hdisj : Disjoint (Finset.Ioc L C) (Finset.Ioc C U) := by
    refine Finset.disjoint_left.mpr ?_
    intro h hleft hright
    simp only [Finset.mem_Ioc] at hleft hright
    omega
  have hsplitSum :
      (∑ h ∈ Finset.Ioc L U, highBandWeight T (h : ℝ)) =
        (∑ h ∈ Finset.Ioc L C, highBandWeight T (h : ℝ)) +
        (∑ h ∈ Finset.Ioc C U, highBandWeight T (h : ℝ)) := by
    rw [hsplit, Finset.sum_union hdisj]
  have hincutoff :=
    highBand_incutoff_coeff_sum_le L C T hT
      (by
        have hf := Nat.lt_floor_add_one (2 * T / 3)
        dsimp [L]
        linarith)
      hCcast
  have hUbound : U ≤ 2 * C + 2 := by
    dsimp [U, C]
    exact highBand_terminal_canonical_endpoints_le T
  have htail :=
    highBand_terminal_overhang_coeff_sum_le C U T hT hUbound
  have htail' :=
    htail.trans (highBand_terminal_floor_envelope_le T hT)
  calc
    (∑ h ∈ S, highBandWeight T (h : ℝ))
        = ∑ h ∈ Q, highBandWeight T (h : ℝ) := hremove
    _ ≤ ∑ h ∈ Finset.Ioc L U, highBandWeight T (h : ℝ) := hqle
    _ = (∑ h ∈ Finset.Ioc L C, highBandWeight T (h : ℝ)) +
        (∑ h ∈ Finset.Ioc C U, highBandWeight T (h : ℝ)) := hsplitSum
    _ ≤ 9 / (4 * T) + 2 / T := add_le_add hincutoff htail'
    _ = 17 / (4 * T) := by ring


/-- The non-plateau part of a finite middle-weight prefixSum is supported
inside the transition interval. The low plateau is deliberately removed
before applying this coefficient-mass estimate. -/
theorem highBand_middle_finite_transition_coeff_sum_le
    (M : ℕ) (H : ℝ) (hH : 1 ≤ H) :
    (∑ h ∈ Finset.Icc 1 M,
      if ⌊4 * H / 3⌋₊ < h then
        highBandMiddleWeight H (h : ℝ) else 0) ≤
      27 / (16 * H) := by
  let S := Finset.Icc 1 M
  let L := ⌊4 * H / 3⌋₊
  let U := ⌈2 * H⌉₊
  let Q := S.filter (fun h => h ∈ Finset.Ioc L U)
  have hHpos : 0 < H := lt_of_lt_of_le zero_lt_one hH
  have hzero (h : ℕ) (hh : h ∈ S) (hout : h ∉ Finset.Ioc L U) :
      (if L < h then highBandMiddleWeight H (h : ℝ) else 0) = 0 := by
    have hout' : h ≤ L ∨ U < h := by
      simp only [Finset.mem_Ioc, not_and_or, not_lt] at hout
      exact hout.imp_right not_le.mp
    rcases hout' with hlow | hhigh
    · simp [not_lt_of_ge hlow]
    · have hcast : (U : ℝ) ≤ (h : ℝ) := by exact_mod_cast hhigh.le
      have hU : 2 * H ≤ (U : ℝ) := by
        dsimp [U]
        exact Nat.le_ceil _
      have hcut : 2 * H ≤ (h : ℝ) := hU.trans hcast
      simp [show L < h by
          have hL : (L : ℝ) ≤ 4 * H / 3 := by
            dsimp [L]
            exact Nat.floor_le (by positivity)
          have hlt : (L : ℝ) < h := by linarith
          exact_mod_cast hlt,
        highBand_middle_weight_eq_zero_of_ge H (h : ℝ) hHpos hcut]
  have hremove :
      (∑ h ∈ S,
        if L < h then highBandMiddleWeight H (h : ℝ) else 0) =
        ∑ h ∈ Q, highBandMiddleWeight H (h : ℝ) := by
    calc
      (∑ h ∈ S,
        if L < h then highBandMiddleWeight H (h : ℝ) else 0) =
          ∑ h ∈ S,
            if h ∈ Finset.Ioc L U then highBandMiddleWeight H (h : ℝ) else 0 := by
        apply Finset.sum_congr rfl
        intro h hh
        by_cases hi : h ∈ Finset.Ioc L U
        · have hLh : L < h := (Finset.mem_Ioc.mp hi).1
          simp [hi, hLh]
        · simpa [hi] using hzero h hh hi
      _ = ∑ h ∈ Q, highBandMiddleWeight H (h : ℝ) := by
        rw [← Finset.sum_filter]
  have hqeq :
      (Finset.Ioc L U).filter (fun h => h ∈ Q) = Q := by
    ext h
    simp [Q, and_comm, and_left_comm, and_assoc]
  have hnonneg :
      ∀ h ∈ Finset.Ioc L U, 0 ≤ highBandMiddleWeight H (h : ℝ) := by
    intro h hh
    have hhpos : 0 < h := by
      have hh' := Finset.mem_Ioc.mp hh
      omega
    have hpos : 0 < (h : ℝ) := by exact_mod_cast hhpos
    exact (highBand_middle_weight_nonneg_and_le_inv_sq H (h : ℝ)
      hHpos hpos).1
  have hqle :
      (∑ h ∈ Q, highBandMiddleWeight H (h : ℝ)) ≤
        ∑ h ∈ Finset.Ioc L U, highBandMiddleWeight H (h : ℝ) := by
    calc
      (∑ h ∈ Q, highBandMiddleWeight H (h : ℝ)) =
          ∑ h ∈ Finset.Ioc L U,
            if h ∈ Q then highBandMiddleWeight H (h : ℝ) else 0 := by
        rw [← Finset.sum_filter, hqeq]
      _ ≤ ∑ h ∈ Finset.Ioc L U, highBandMiddleWeight H (h : ℝ) := by
        apply Finset.sum_le_sum
        intro h hh
        by_cases hq : h ∈ Q
        · simp [hq]
        · simp only [hq, if_false]
          exact hnonneg h hh
  have hcoeff := highBand_middle_transition_coeff_sum_le H hH
  exact hremove.trans_le (hqle.trans hcoeff)


/-- Across all dyadic bands, the coefficient mass in a finite harmonic
prefixSum is at most 17/(4H). This bound is independent of the cutoff M. -/
theorem highBand_all_bands_finite_prefix_coeff_mass_le
    (M J : ℕ) (H : ℝ) (hH : 1 ≤ H) :
    (∑ j ∈ Finset.range J,
      ∑ h ∈ Finset.Icc 1 M,
        highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ)) ≤
      17 / (4 * H) := by
  have hHpos : 0 < H := lt_of_lt_of_le zero_lt_one hH
  have hterm (j : ℕ) :
      (∑ h ∈ Finset.Icc 1 M,
        highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ)) ≤
        17 / (4 * (H * (2 : ℝ) ^ (j + 1))) := by
    exact highBand_finite_coeff_sum_le_canonical_windows M
      (H * (2 : ℝ) ^ (j + 1)) (mul_pos hHpos (by positivity))
  calc
    (∑ j ∈ Finset.range J,
      ∑ h ∈ Finset.Icc 1 M,
        highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ))
        ≤ ∑ j ∈ Finset.range J,
          17 / (4 * (H * (2 : ℝ) ^ (j + 1))) :=
      Finset.sum_le_sum (fun j hj => hterm j)
    _ = (17 / (4 * H)) *
        (∑ j ∈ Finset.range J, 1 / (2 : ℝ) ^ (j + 1)) := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j hj
      have hpow : (2 : ℝ) ^ (j + 1) ≠ 0 := by positivity
      field_simp
      <;> ring
    _ ≤ 17 / (4 * H) := by
      have hgeom := highBand_reciprocal_dyadic_sum J
      have hgeom_le :
          (∑ j ∈ Finset.range J, 1 / (2 : ℝ) ^ (j + 1)) ≤ 1 := by
        rw [hgeom]
        have hp : 0 < (2 : ℝ) ^ J := by positivity
        have hr : 0 < 1 / (2 : ℝ) ^ J := by positivity
        linarith
      have hconst : 0 ≤ 17 / (4 * H) := by positivity
      calc
        (17 / (4 * H)) *
            (∑ j ∈ Finset.range J, 1 / (2 : ℝ) ^ (j + 1))
            ≤ (17 / (4 * H)) * 1 :=
          mul_le_mul_of_nonneg_left hgeom_le hconst
        _ = 17 / (4 * H) := by ring


/-- The first non-plateau spectral correction to the finite Bernoulli
prefixSum is uniformly small. The finite middle transition and every finite
high-band prefixSum are controlled by their positive coefficient mass, so
this remains valid even when the top Poisson window extends past M. -/
theorem highBand_splineBernS_low_plateau_prefix_le
    (A M N J : ℕ) (H : ℝ)
    (hM : 1 ≤ M) (hH : 1 ≤ H)
    (hcut : (M : ℝ) ≤ H * 2 ^ J) :
    |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) -
      (∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Icc 1 (min M ⌊4 * H / 3⌋₊),
            1 / (h : ℝ) ^ 2 *
              Real.cos (2 * Real.pi * (h : ℝ) *
                ((N : ℝ) / (a : ℝ)))))| ≤
      (A : ℝ) ^ 2 / (M : ℝ) +
        (A : ℝ) ^ 2 * (95 / (16 * H)) := by
  let L : ℕ := ⌊4 * H / 3⌋₊
  let phase : ℕ → ℝ := fun a => (N : ℝ) / (a : ℝ)
  let low : ℕ → ℝ := fun a =>
    ∑ h ∈ Finset.Icc 1 (min M L),
      1 / (h : ℝ) ^ 2 * Real.cos (2 * Real.pi * (h : ℝ) * phase a)
  let middle : ℕ → ℝ := fun a =>
    ∑ h ∈ Finset.Icc 1 M,
      highBandMiddleWeight H (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * phase a)
  let middleTail : ℕ → ℝ := fun a =>
    ∑ h ∈ Finset.Icc 1 M,
      (if L < h then highBandMiddleWeight H (h : ℝ) else 0) *
        Real.cos (2 * Real.pi * (h : ℝ) * phase a)
  let bands : ℕ → ℝ := fun a =>
    ∑ j ∈ Finset.range J,
      ∑ h ∈ Finset.Icc 1 M,
        highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * phase a)
  let fourier : ℕ → ℝ := fun a =>
    ∑ h ∈ Finset.Icc 1 M,
      1 / (h : ℝ) ^ 2 *
        Real.cos (2 * Real.pi * (h : ℝ) * phase a)
  have hHpos : 0 < H := lt_of_lt_of_le zero_lt_one hH
  have hfloor :
      (L : ℝ) ≤ 4 * H / 3 := by
    dsimp [L]
    exact Nat.floor_le (by positivity)
  have hfilter :
      (Finset.Icc 1 M).filter (fun h => h ≤ L) =
        Finset.Icc 1 (min M L) := by
    ext h
    simp only [Finset.mem_filter, Finset.mem_Icc]
    omega
  have hlow (a : ℕ) :
      low a =
        ∑ h ∈ Finset.Icc 1 M,
          (if h ≤ L then
            1 / (h : ℝ) ^ 2 *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a)
           else 0) := by
    calc
      low a =
          ∑ h ∈ (Finset.Icc 1 M).filter (fun h => h ≤ L),
            1 / (h : ℝ) ^ 2 *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a) := by
        dsimp [low]
        rw [hfilter]
      _ = ∑ h ∈ Finset.Icc 1 M,
            (if h ≤ L then
              1 / (h : ℝ) ^ 2 *
                Real.cos (2 * Real.pi * (h : ℝ) * phase a)
             else 0) := by
        rw [Finset.sum_filter]
  have hmiddleSplit (a : ℕ) : middle a = low a + middleTail a := by
    calc
      middle a =
          (∑ h ∈ Finset.Icc 1 M,
            (if h ≤ L then
              1 / (h : ℝ) ^ 2 *
                Real.cos (2 * Real.pi * (h : ℝ) * phase a)
             else 0)) +
          (∑ h ∈ Finset.Icc 1 M,
            (if L < h then highBandMiddleWeight H (h : ℝ) else 0) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a)) := by
        dsimp [middle, middleTail]
        rw [← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro h hh
        by_cases hlow : h ≤ L
        · have hpos : 0 < (h : ℝ) := by
            exact_mod_cast (show 0 < h by
              have hm := Finset.mem_Icc.mp hh
              omega)
          have hcutH : (h : ℝ) ≤ 4 * H / 3 := by
            exact (Nat.cast_le.mpr hlow).trans hfloor
          have hinv :
              (h : ℝ) ^ (-2 : ℝ) = 1 / (h : ℝ) ^ 2 := by
            rw [Real.rpow_neg hpos.le, Real.rpow_two, one_div]
          have hweight :=
            highBand_middle_weight_eq_inv_sq_of_le H (h : ℝ)
              hHpos hpos hcutH
          simp [hlow, hweight, hinv]
        · have hhigh : L < h := by omega
          simp [hlow, hhigh]
      _ = low a + middleTail a := by
        rw [← hlow a]
  have hsingle (a : ℕ) : middle a + bands a = fourier a := by
    calc
      middle a + bands a =
          ∑ h ∈ Finset.Icc 1 M,
            (h : ℝ) ^ (-2 : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a) := by
        simpa [middle, bands, phase] using
          (highBand_bernoulli_fourier_partition M J H
            (phase a) hHpos hcut)
      _ = fourier a := by
        dsimp [fourier]
        apply Finset.sum_congr rfl
        intro h hh
        have hpos : 0 < (h : ℝ) := by
          exact_mod_cast (show 0 < h by
            have hm := Finset.mem_Icc.mp hh
            omega)
        rw [Real.rpow_neg hpos.le, Real.rpow_two, one_div]
  have hglobal :
      (∑ a ∈ Finset.Icc 1 A, (a : ℝ) * fourier a) =
        (∑ a ∈ Finset.Icc 1 A, (a : ℝ) * low a) +
          (∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) * (middleTail a + bands a)) := by
    calc
      (∑ a ∈ Finset.Icc 1 A, (a : ℝ) * fourier a) =
          ∑ a ∈ Finset.Icc 1 A, (a : ℝ) * (middle a + bands a) := by
        apply Finset.sum_congr rfl
        intro a ha
        rw [← hsingle a]
      _ = ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) * (low a + (middleTail a + bands a)) := by
        apply Finset.sum_congr rfl
        intro a ha
        rw [hmiddleSplit a]
        ring
      _ = (∑ a ∈ Finset.Icc 1 A, (a : ℝ) * low a) +
          (∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) * (middleTail a + bands a)) := by
        rw [← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro a _
        ring
  have hmiddleMass :
      (∑ h ∈ Finset.Icc 1 M,
        if L < h then highBandMiddleWeight H (h : ℝ) else 0) ≤
        27 / (16 * H) := by
    simpa [L] using
      highBand_middle_finite_transition_coeff_sum_le M H hH
  have hbandMass :
      (∑ j ∈ Finset.range J,
        ∑ h ∈ Finset.Icc 1 M,
          highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ)) ≤
        17 / (4 * H) :=
    highBand_all_bands_finite_prefix_coeff_mass_le M J H hH
  have hmiddleAbs (a : ℕ) : |middleTail a| ≤
      27 / (16 * H) := by
    calc
      |middleTail a| ≤
          ∑ h ∈ Finset.Icc 1 M,
            |(if L < h then highBandMiddleWeight H (h : ℝ) else 0) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a)| := by
        exact Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ h ∈ Finset.Icc 1 M,
            (if L < h then highBandMiddleWeight H (h : ℝ) else 0) := by
        apply Finset.sum_le_sum
        intro h hh
        have hpos : 0 < (h : ℝ) := by
          exact_mod_cast (show 0 < h by
            have hm := Finset.mem_Icc.mp hh
            omega)
        have hcoef : 0 ≤
            (if L < h then highBandMiddleWeight H (h : ℝ) else 0) := by
          split_ifs
          · exact (highBand_middle_weight_nonneg_and_le_inv_sq
              H (h : ℝ) hHpos hpos).1
          · positivity
        rw [abs_mul, abs_of_nonneg hcoef]
        exact mul_le_of_le_one_right hcoef (Real.abs_cos_le_one _)
      _ ≤ 27 / (16 * H) := hmiddleMass
  have hbandAbs (a : ℕ) : |bands a| ≤
      17 / (4 * H) := by
    calc
      |bands a| ≤
          ∑ j ∈ Finset.range J,
            |∑ h ∈ Finset.Icc 1 M,
              highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * phase a)| := by
        exact Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ j ∈ Finset.range J,
            ∑ h ∈ Finset.Icc 1 M,
              highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) := by
        apply Finset.sum_le_sum
        intro j hj
        calc
          |∑ h ∈ Finset.Icc 1 M,
              highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * phase a)|
              ≤ ∑ h ∈ Finset.Icc 1 M,
                |highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * phase a)| :=
            Finset.abs_sum_le_sum_abs _ _
          _ ≤ ∑ h ∈ Finset.Icc 1 M,
                highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) := by
            apply Finset.sum_le_sum
            intro h hh
            have hpos : 0 < (h : ℝ) := by
              exact_mod_cast (show 0 < h by
                have hm := Finset.mem_Icc.mp hh
                omega)
            have hT : 0 < H * (2 : ℝ) ^ (j + 1) :=
              mul_pos hHpos (by positivity)
            have hcoef : 0 ≤
                highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) :=
              (highBand_weight_nonneg_and_le_inv_sq
                (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) hT hpos).1
            rw [abs_mul, abs_of_nonneg hcoef]
            exact mul_le_of_le_one_right hcoef (Real.abs_cos_le_one _)
      _ ≤ 17 / (4 * H) := hbandMass
  have hcolumn (a : ℕ) :
      |middleTail a + bands a| ≤ 95 / (16 * H) := by
    calc
      |middleTail a + bands a| ≤
          |middleTail a| + |bands a| := abs_add_le _ _
      _ ≤ 27 / (16 * H) + 17 / (4 * H) :=
        add_le_add (hmiddleAbs a) (hbandAbs a)
      _ = 95 / (16 * H) := by ring
  have hweight :
      (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) ≤ (A : ℝ) ^ 2 := by
    calc
      (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) ≤
          ∑ _a ∈ Finset.Icc 1 A, (A : ℝ) := by
        apply Finset.sum_le_sum
        intro a ha
        exact_mod_cast (Finset.mem_Icc.mp ha).2
      _ = ((Finset.Icc 1 A).card : ℝ) * (A : ℝ) := by simp
      _ ≤ (A : ℝ) * (A : ℝ) := by
        have hcard : (Finset.Icc 1 A).card ≤ A := by
          rw [Nat.card_Icc]
          omega
        exact mul_le_mul_of_nonneg_right
          (by exact_mod_cast hcard) (by positivity)
      _ = (A : ℝ) ^ 2 := by ring
  have hnonplateau :
      |∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) * (middleTail a + bands a)| ≤
        (A : ℝ) ^ 2 * (95 / (16 * H)) := by
    calc
      |∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) * (middleTail a + bands a)|
          ≤ ∑ a ∈ Finset.Icc 1 A,
            |(a : ℝ) * (middleTail a + bands a)| :=
        Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) * (95 / (16 * H)) := by
        apply Finset.sum_le_sum
        intro a ha
        rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg a)]
        exact mul_le_mul_of_nonneg_left
          (hcolumn a) (Nat.cast_nonneg a)
      _ = (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) *
          (95 / (16 * H)) := by
        rw [← Finset.sum_mul]
      _ ≤ (A : ℝ) ^ 2 * (95 / (16 * H)) :=
        mul_le_mul_of_nonneg_right hweight (by positivity)
  have hprefix :
      |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) -
        ∑ a ∈ Finset.Icc 1 A, (a : ℝ) * fourier a| ≤
        (A : ℝ) ^ 2 / (M : ℝ) := by
    simpa [fourier, phase] using
      highBand_splineBernS_fourier_prefix_le A M N hM
  calc
    |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) -
        (∑ a ∈ Finset.Icc 1 A, (a : ℝ) * low a)| =
      |((-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) -
          ∑ a ∈ Finset.Icc 1 A, (a : ℝ) * fourier a) +
        ∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) * (middleTail a + bands a)| := by
            congr 1
            rw [hglobal]
            ring
    _ ≤
      |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) -
          ∑ a ∈ Finset.Icc 1 A, (a : ℝ) * fourier a| +
        |∑ a ∈ Finset.Icc 1 A,
          (a : ℝ) * (middleTail a + bands a)| := abs_add_le _ _
    _ ≤ (A : ℝ) ^ 2 / (M : ℝ) +
        (A : ℝ) ^ 2 * (95 / (16 * H)) :=
      add_le_add hprefix hnonplateau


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


/-- Coefficient mass of one active band inside an arbitrary finite
frequency prefixSum.  The multiplier is supported in (2T/3,2T), and the
integer support interval has at most 2T points for T≥3. -/
private theorem highBand_finite_prefix_band_coeff_sum_le
    (M : ℕ) (T : ℝ) (hT : 3 ≤ T) :
    (∑ h ∈ Finset.Icc 1 M, highBandWeight T (h : ℝ)) ≤
      9 / (2 * T) := by
  classical
  let L : ℕ := ⌊2 * T / 3⌋₊
  let U : ℕ := ⌈2 * T⌉₊
  let S : Finset ℕ :=
    (Finset.Icc 1 M).filter (fun h => L < h ∧ h ≤ U)
  have hTpos : 0 < T := by linarith
  have hfloor : 2 * T / 3 < (L : ℝ) + 1 := by
    exact Nat.lt_floor_add_one _
  have hfloor_le : (L : ℝ) ≤ 2 * T / 3 := by
    exact Nat.floor_le (by positivity)
  have hceil : 2 * T ≤ (U : ℝ) := by
    exact Nat.le_ceil _
  have hceil_upper : (U : ℝ) ≤ 2 * T + 1 := by
    exact (Nat.ceil_lt_add_one (by positivity : (0 : ℝ) ≤ 2 * T)).le
  have hLU : L ≤ U := by
    have hreal : (L : ℝ) ≤ (U : ℝ) :=
      le_trans hfloor_le (le_trans (by nlinarith) hceil)
    exact_mod_cast hreal
  have hcard : (S.card : ℝ) ≤ 2 * T := by
    have hsubset : S ⊆ Finset.Ioc L U := by
      intro h hh
      rcases Finset.mem_filter.mp hh with ⟨_, ⟨hL, hU⟩⟩
      exact Finset.mem_Ioc.mpr ⟨hL, hU⟩
    have hcardNat : S.card ≤ U - L := by
      calc
        S.card ≤ (Finset.Ioc L U).card := Finset.card_le_card hsubset
        _ = U - L := by rw [Nat.card_Ioc]
    have hcardReal : (S.card : ℝ) ≤ ((U - L : ℕ) : ℝ) := by
      exact_mod_cast hcardNat
    have hdiff : ((U - L : ℕ) : ℝ) = (U : ℝ) - (L : ℝ) := Nat.cast_sub hLU
    rw [hdiff] at hcardReal
    have hfloor_lower : 2 * T / 3 - 1 < (L : ℝ) := by linarith
    have hwidth : (U : ℝ) - (L : ℝ) ≤ 4 * T / 3 + 2 := by
      linarith
    have hwidth' : 4 * T / 3 + 2 ≤ 2 * T := by nlinarith [hT]
    exact hcardReal.trans (hwidth.trans hwidth')
  have hsumFilter :
      (∑ h ∈ Finset.Icc 1 M, highBandWeight T (h : ℝ)) =
        ∑ h ∈ Finset.Icc 1 M,
          if L < h ∧ h ≤ U then highBandWeight T (h : ℝ) else 0 := by
    apply Finset.sum_congr rfl
    intro h hh
    by_cases hcond : L < h ∧ h ≤ U
    · simp [hcond]
    · have hzero : highBandWeight T (h : ℝ) = 0 := by
        rcases not_and_or.mp hcond with hnotL | hnotU
        · have hnat : h ≤ L := by omega
          have hcast : (h : ℝ) ≤ (L : ℝ) := by exact_mod_cast hnat
          exact highBandWeight_zero_of_le T hTpos (h : ℝ)
            (le_trans hcast hfloor_le)
        · have hnat : U < h := by omega
          have hcast : (U : ℝ) ≤ (h : ℝ) := by exact_mod_cast (le_of_lt hnat)
          exact highBandWeight_zero_of_ge T hTpos (h : ℝ)
            (le_trans hceil hcast)
      simp [hcond, hzero]
  have hsum :
      (∑ h ∈ Finset.Icc 1 M, highBandWeight T (h : ℝ)) =
        ∑ h ∈ S, highBandWeight T (h : ℝ) := by
    calc
      _ = ∑ h ∈ Finset.Icc 1 M,
          if L < h ∧ h ≤ U then highBandWeight T (h : ℝ) else 0 :=
        hsumFilter
      _ = _ := by
        dsimp [S]
        rw [Finset.sum_filter]
  have hpoint :
      ∀ h ∈ S, highBandWeight T (h : ℝ) ≤ 9 / (4 * T ^ 2) := by
    intro h hh
    have hmem := Finset.mem_filter.mp hh
    have hnat : L + 1 ≤ h := by omega
    have hcast : (L : ℝ) + 1 ≤ (h : ℝ) := by exact_mod_cast hnat
    have hfreq : 2 * T / 3 ≤ (h : ℝ) :=
      le_of_lt (lt_of_lt_of_le hfloor hcast)
    have hhpos : 0 < (h : ℝ) :=
      lt_of_lt_of_le (by positivity) hfreq
    have hcoeff :=
      highBand_weight_nonneg_and_le_inv_sq T (h : ℝ) hTpos hhpos
    have hbase : 0 < 2 * T / 3 := by positivity
    have hpow :
        (2 * T / 3) ^ (-2 : ℝ) = 9 / (4 * T ^ 2) := by
      rw [Real.rpow_neg (by positivity : (0 : ℝ) ≤ 2 * T / 3),
        Real.rpow_two]
      field_simp
      <;> ring
    calc
      highBandWeight T (h : ℝ) ≤ (h : ℝ) ^ (-2 : ℝ) := hcoeff.2
      _ ≤ (2 * T / 3) ^ (-2 : ℝ) := by
        rw [Real.rpow_neg hhpos.le, Real.rpow_neg hbase.le,
          Real.rpow_two, Real.rpow_two]
        exact inv_anti₀ (by positivity)
          (pow_le_pow_left₀ hbase.le hfreq 2)
      _ = 9 / (4 * T ^ 2) := hpow
  calc
    (∑ h ∈ Finset.Icc 1 M, highBandWeight T (h : ℝ)) =
        ∑ h ∈ S, highBandWeight T (h : ℝ) := hsum
    _ ≤ ∑ _h ∈ S, 9 / (4 * T ^ 2) :=
      Finset.sum_le_sum hpoint
    _ = (S.card : ℝ) * (9 / (4 * T ^ 2)) := by simp
    _ ≤ (2 * T) * (9 / (4 * T ^ 2)) :=
      mul_le_mul_of_nonneg_right hcard (by positivity)
    _ = 9 / (2 * T) := by
      field_simp
      <;> ring


/-- Coefficient mass of the finite middle-transition prefixSum.  Its
support is contained in (4H/3,2H), so the number of active integer
frequencies is at most 2H. -/
private theorem highBand_finite_prefix_middle_transition_coeff_sum_le
    (M : ℕ) (H : ℝ) (hH : 3 / 2 ≤ H) :
    (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) M,
      highBandMiddleWeight H (h : ℝ)) ≤ 9 / (8 * H) := by
  classical
  let L : ℕ := ⌊4 * H / 3⌋₊
  let U : ℕ := ⌈2 * H⌉₊
  let S : Finset ℕ :=
    (Finset.Ioc L M).filter (fun h => h ≤ U)
  have hHpos : 0 < H := by linarith
  have hfloor : 4 * H / 3 < (L : ℝ) + 1 := by
    exact Nat.lt_floor_add_one _
  have hfloor_le : (L : ℝ) ≤ 4 * H / 3 := by
    exact Nat.floor_le (by positivity)
  have hceil : 2 * H ≤ (U : ℝ) := by
    exact Nat.le_ceil _
  have hceil_upper : (U : ℝ) ≤ 2 * H + 1 := by
    exact (Nat.ceil_lt_add_one (by positivity : (0 : ℝ) ≤ 2 * H)).le
  have hLU : L ≤ U := by
    have hreal : (L : ℝ) ≤ (U : ℝ) :=
      le_trans hfloor_le (le_trans (by nlinarith) hceil)
    exact_mod_cast hreal
  have hcard : (S.card : ℝ) ≤ 2 * H := by
    have hsubset : S ⊆ Finset.Ioc L U := by
      intro h hh
      rcases Finset.mem_filter.mp hh with ⟨hh', hU⟩
      exact Finset.mem_Ioc.mpr ⟨(Finset.mem_Ioc.mp hh').1, hU⟩
    have hcardNat : S.card ≤ U - L := by
      calc
        S.card ≤ (Finset.Ioc L U).card := Finset.card_le_card hsubset
        _ = U - L := by rw [Nat.card_Ioc]
    have hcardReal : (S.card : ℝ) ≤ ((U - L : ℕ) : ℝ) := by
      exact_mod_cast hcardNat
    have hdiff : ((U - L : ℕ) : ℝ) = (U : ℝ) - (L : ℝ) := Nat.cast_sub hLU
    rw [hdiff] at hcardReal
    have hfloor_lower : 4 * H / 3 - 1 < (L : ℝ) := by linarith
    have hwidth : (U : ℝ) - (L : ℝ) ≤ 2 * H / 3 + 2 := by
      linarith
    have hwidth' : 2 * H / 3 + 2 ≤ 2 * H := by nlinarith [hH]
    exact hcardReal.trans (hwidth.trans hwidth')
  have hsumFilter :
      (∑ h ∈ Finset.Ioc L M, highBandMiddleWeight H (h : ℝ)) =
        ∑ h ∈ Finset.Ioc L M,
          if h ≤ U then highBandMiddleWeight H (h : ℝ) else 0 := by
    apply Finset.sum_congr rfl
    intro h hh
    by_cases hcond : h ≤ U
    · simp [hcond]
    · have hnat : U < h := by omega
      have hcast : (U : ℝ) ≤ (h : ℝ) := by exact_mod_cast (le_of_lt hnat)
      have hzero := highBand_middle_weight_eq_zero_of_ge H
        (h : ℝ) hHpos (le_trans hceil hcast)
      simp [hcond, hzero]
  have hsum :
      (∑ h ∈ Finset.Ioc L M, highBandMiddleWeight H (h : ℝ)) =
        ∑ h ∈ S, highBandMiddleWeight H (h : ℝ) := by
    calc
      _ = ∑ h ∈ Finset.Ioc L M,
          if h ≤ U then highBandMiddleWeight H (h : ℝ) else 0 :=
        hsumFilter
      _ = _ := by
        dsimp [S]
        rw [Finset.sum_filter]
  have hpoint :
      ∀ h ∈ S, highBandMiddleWeight H (h : ℝ) ≤
        9 / (16 * H ^ 2) := by
    intro h hh
    have hh' := Finset.mem_Ioc.mp (Finset.mem_filter.mp hh).1
    have hnat : L + 1 ≤ h := by omega
    have hcast : (L : ℝ) + 1 ≤ (h : ℝ) := by exact_mod_cast hnat
    have hfreq : 4 * H / 3 ≤ (h : ℝ) :=
      le_of_lt (lt_of_lt_of_le hfloor hcast)
    have hhpos : 0 < (h : ℝ) :=
      lt_of_lt_of_le (by positivity) hfreq
    have hcoeff :=
      highBand_middle_weight_nonneg_and_le_inv_sq H (h : ℝ) hHpos hhpos
    have hbase : 0 < 4 * H / 3 := by positivity
    have hpow :
        (4 * H / 3) ^ (-2 : ℝ) = 9 / (16 * H ^ 2) := by
      rw [Real.rpow_neg (by positivity : (0 : ℝ) ≤ 4 * H / 3),
        Real.rpow_two]
      field_simp
      <;> ring
    calc
      highBandMiddleWeight H (h : ℝ) ≤ (h : ℝ) ^ (-2 : ℝ) := hcoeff.2
      _ ≤ (4 * H / 3) ^ (-2 : ℝ) := by
        rw [Real.rpow_neg hhpos.le, Real.rpow_neg hbase.le,
          Real.rpow_two, Real.rpow_two]
        exact inv_anti₀ (by positivity)
          (pow_le_pow_left₀ hbase.le hfreq 2)
      _ = 9 / (16 * H ^ 2) := hpow
  calc
    (∑ h ∈ Finset.Ioc L M, highBandMiddleWeight H (h : ℝ)) =
        ∑ h ∈ S, highBandMiddleWeight H (h : ℝ) := hsum
    _ ≤ ∑ _h ∈ S, 9 / (16 * H ^ 2) :=
      Finset.sum_le_sum hpoint
    _ = (S.card : ℝ) * (9 / (16 * H ^ 2)) := by simp
    _ ≤ (2 * H) * (9 / (16 * H ^ 2)) :=
      mul_le_mul_of_nonneg_right hcard (by positivity)
    _ = 9 / (8 * H) := by
      field_simp
      <;> ring


/-- The crude but convenient quadratic bound for the sum of the
positive column weights. -/
private theorem highBand_small_column_weight_sum_le_sq (A : ℕ) :
    (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) ≤ (A : ℝ) ^ 2 := by
  have hcard : (Finset.Icc 1 A).card ≤ A := by
    rw [Nat.card_Icc]
    omega
  calc
    (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) ≤
        ∑ _a ∈ Finset.Icc 1 A, (A : ℝ) := by
          apply Finset.sum_le_sum
          intro a ha
          exact_mod_cast (Finset.mem_Icc.mp ha).2
    _ = ((Finset.Icc 1 A).card : ℝ) * (A : ℝ) := by simp
    _ ≤ (A : ℝ) * (A : ℝ) :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast hcard) (by positivity)
    _ = (A : ℝ) ^ 2 := by ring

theorem highBand_finite_prefix_middle_transition_phase_varying_small_columns_le
    (A M : ℕ) (H : ℝ) (phase : ℕ → ℝ)
    (hH : 3 / 2 ≤ H) :
    |∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) *
        (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) M,
          highBandMiddleWeight H (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * phase a))| ≤
      (A : ℝ) ^ 2 * (9 / (8 * H)) := by
  have hHpos : 0 < H := by linarith
  have hinner (a : ℕ) :
      |∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) M,
        highBandMiddleWeight H (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * phase a)| ≤
        9 / (8 * H) := by
    calc
      |∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) M,
        highBandMiddleWeight H (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * phase a)|
        ≤ ∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) M,
            |highBandMiddleWeight H (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a)| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) M,
            highBandMiddleWeight H (h : ℝ) := by
          apply Finset.sum_le_sum
          intro h hh
          have hnat : ⌊4 * H / 3⌋₊ + 1 ≤ h := by
            exact (Finset.mem_Ioc.mp hh).1
          have hpos : 0 < h := by omega
          have hhpos : 0 < (h : ℝ) := by exact_mod_cast hpos
          have hw :=
            (highBand_middle_weight_nonneg_and_le_inv_sq H (h : ℝ)
              hHpos hhpos).1
          rw [abs_mul, abs_of_nonneg hw]
          exact mul_le_of_le_one_right hw (Real.abs_cos_le_one _)
      _ ≤ 9 / (8 * H) :=
        highBand_finite_prefix_middle_transition_coeff_sum_le M H hH
  have hweight := highBand_small_column_weight_sum_le_sq A
  have hterm (a : ℕ) (ha : a ∈ Finset.Icc 1 A) :
      |(a : ℝ) *
        (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) M,
          highBandMiddleWeight H (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * phase a))| ≤
        (a : ℝ) * (9 / (8 * H)) := by
    rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg a)]
    exact mul_le_mul_of_nonneg_left (hinner a) (Nat.cast_nonneg a)
  calc
    |∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) M,
            highBandMiddleWeight H (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a))|
      ≤ ∑ a ∈ Finset.Icc 1 A,
          |(a : ℝ) *
            (∑ h ∈ Finset.Ioc (⌊4 * H / 3⌋₊) M,
              highBandMiddleWeight H (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * phase a))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ a ∈ Finset.Icc 1 A, (a : ℝ) * (9 / (8 * H)) :=
      Finset.sum_le_sum fun a ha => hterm a ha
    _ = (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) * (9 / (8 * H)) := by
      rw [← Finset.sum_mul]
    _ ≤ (A : ℝ) ^ 2 * (9 / (8 * H)) :=
      mul_le_mul_of_nonneg_right hweight (by positivity)


/-- A single active band, cut off at an arbitrary finite harmonic M,
has coefficient mass O(1/T), uniformly in the phase of each column. -/
theorem highBand_finite_prefix_one_band_phase_varying_small_columns_le
    (A M : ℕ) (T : ℝ) (phase : ℕ → ℝ)
    (hT : 3 ≤ T) :
    |∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) *
        (∑ h ∈ Finset.Icc 1 M,
          highBandWeight T (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * phase a))| ≤
      (A : ℝ) ^ 2 * (9 / (2 * T)) := by
  have hTpos : 0 < T := by linarith
  have hinner (a : ℕ) :
      |∑ h ∈ Finset.Icc 1 M,
        highBandWeight T (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * phase a)| ≤
        9 / (2 * T) := by
    calc
      |∑ h ∈ Finset.Icc 1 M,
        highBandWeight T (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * phase a)|
        ≤ ∑ h ∈ Finset.Icc 1 M,
            |highBandWeight T (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a)| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ h ∈ Finset.Icc 1 M, highBandWeight T (h : ℝ) := by
          apply Finset.sum_le_sum
          intro h hh
          have hpos : 0 < h := by
            have hh' := Finset.mem_Icc.mp hh
            omega
          have hhpos : 0 < (h : ℝ) := by exact_mod_cast hpos
          have hw :=
            (highBand_weight_nonneg_and_le_inv_sq T (h : ℝ)
              hTpos hhpos).1
          rw [abs_mul, abs_of_nonneg hw]
          exact mul_le_of_le_one_right hw (Real.abs_cos_le_one _)
      _ ≤ 9 / (2 * T) :=
        highBand_finite_prefix_band_coeff_sum_le M T hT
  have hweight := highBand_small_column_weight_sum_le_sq A
  have hterm (a : ℕ) (ha : a ∈ Finset.Icc 1 A) :
      |(a : ℝ) *
        (∑ h ∈ Finset.Icc 1 M,
          highBandWeight T (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * phase a))| ≤
        (a : ℝ) * (9 / (2 * T)) := by
    rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg a)]
    exact mul_le_mul_of_nonneg_left (hinner a) (Nat.cast_nonneg a)
  calc
    |∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Icc 1 M,
            highBandWeight T (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a))|
      ≤ ∑ a ∈ Finset.Icc 1 A,
          |(a : ℝ) *
            (∑ h ∈ Finset.Icc 1 M,
              highBandWeight T (h : ℝ) *
                Real.cos (2 * Real.pi * (h : ℝ) * phase a))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ a ∈ Finset.Icc 1 A, (a : ℝ) * (9 / (2 * T)) :=
      Finset.sum_le_sum fun a ha => hterm a ha
    _ = (∑ a ∈ Finset.Icc 1 A, (a : ℝ)) * (9 / (2 * T)) := by
      rw [← Finset.sum_mul]
    _ ≤ (A : ℝ) ^ 2 * (9 / (2 * T)) :=
      mul_le_mul_of_nonneg_right hweight (by positivity)


/-- The complete finite dyadic high-band prefixSum is O(A²/H), uniformly
for independent phases on all divisor columns. -/
theorem highBand_finite_prefix_all_bands_phase_varying_small_columns_le
    (A M J : ℕ) (H : ℝ) (phase : ℕ → ℝ)
    (hH : 3 / 2 ≤ H) :
    |∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Icc 1 M,
            highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a))| ≤
      (A : ℝ) ^ 2 * (9 / (2 * H)) := by
  have hHpos : 0 < H := by linarith
  calc
    |∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Icc 1 M,
            highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a))|
      ≤ ∑ j ∈ Finset.range J,
          |∑ a ∈ Finset.Icc 1 A,
            (a : ℝ) *
              (∑ h ∈ Finset.Icc 1 M,
                highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
                  Real.cos (2 * Real.pi * (h : ℝ) * phase a))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ Finset.range J,
          (A : ℝ) ^ 2 *
            (9 / (2 * (H * (2 : ℝ) ^ (j + 1)))) := by
        apply Finset.sum_le_sum
        intro j hj
        have hpow : (2 : ℝ) ≤ (2 : ℝ) ^ (j + 1) := by
          have hp : (1 : ℝ) ≤ (2 : ℝ) ^ j :=
            one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
          rw [pow_succ]
          nlinarith
        have hT : 3 ≤ H * (2 : ℝ) ^ (j + 1) := by
          have := mul_le_mul_of_nonneg_left hpow (by linarith : 0 ≤ H)
          nlinarith
        exact highBand_finite_prefix_one_band_phase_varying_small_columns_le
          A M (H * (2 : ℝ) ^ (j + 1)) phase hT
    _ = ((A : ℝ) ^ 2 * (9 / (2 * H))) *
          (∑ j ∈ Finset.range J, 1 / (2 : ℝ) ^ (j + 1)) := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro j hj
        have hpow : (2 : ℝ) ^ (j + 1) ≠ 0 := by positivity
        field_simp
        <;> ring
    _ ≤ (A : ℝ) ^ 2 * (9 / (2 * H)) := by
        have hgeom := highBand_reciprocal_dyadic_sum J
        have hgeom_le :
            (∑ j ∈ Finset.range J, 1 / (2 : ℝ) ^ (j + 1)) ≤ 1 := by
          rw [hgeom]
          have hpow : 0 < (2 : ℝ) ^ J := by positivity
          have hrec : 0 < 1 / (2 : ℝ) ^ J := by positivity
          linarith
        have hconst : 0 ≤ (A : ℝ) ^ 2 * (9 / (2 * H)) := by positivity
        have h := mul_le_mul_of_nonneg_left hgeom_le hconst
        simpa using h


/-- The finite Fourier prefixSum differs from the low-frequency plateau of
the exact Bernoulli partition by a controlled transition-plus-band error.
Combining this with the spline Fourier-tail estimate gives the explicit
small-column replacement bound A²/M + 45A²/(8H), with the actual phases
N/a retained independently in every column. -/
theorem highBand_splineBernS_low_plateau_fourier_replacement_le
    (A M N J : ℕ) (H : ℝ)
    (hH : 3 / 2 ≤ H)
    (hHM : 4 * H / 3 ≤ (M : ℝ))
    (hcut : (M : ℝ) ≤ H * (2 : ℝ) ^ J) :
    |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) -
      (∑ a ∈ Finset.Icc 1 A,
        (a : ℝ) *
          (∑ h ∈ Finset.Icc 1 (⌊4 * H / 3⌋₊),
            1 / (h : ℝ) ^ 2 *
              Real.cos (2 * Real.pi * (h : ℝ) * ((N : ℝ) / (a : ℝ)))))| ≤
      (A : ℝ) ^ 2 / (M : ℝ) +
        (A : ℝ) ^ 2 * (45 / (8 * H)) := by
  let K : ℕ := ⌊4 * H / 3⌋₊
  let S : Finset ℕ := Finset.Icc 1 A
  let phase : ℕ → ℝ := fun a => (N : ℝ) / (a : ℝ)
  let prefixAt : ℕ → ℝ := fun a =>
    ∑ h ∈ Finset.Icc 1 M,
      1 / (h : ℝ) ^ 2 * Real.cos (2 * Real.pi * (h : ℝ) * phase a)
  let middleAt : ℕ → ℝ := fun a =>
    ∑ h ∈ Finset.Icc 1 M,
      highBandMiddleWeight H (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * phase a)
  let bandsAt : ℕ → ℝ := fun a =>
    ∑ j ∈ Finset.range J,
      ∑ h ∈ Finset.Icc 1 M,
        highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * phase a)
  let lowAt : ℕ → ℝ := fun a =>
    ∑ h ∈ Finset.Icc 1 K,
      1 / (h : ℝ) ^ 2 * Real.cos (2 * Real.pi * (h : ℝ) * phase a)
  let transitionAt : ℕ → ℝ := fun a =>
    ∑ h ∈ Finset.Ioc K M,
      highBandMiddleWeight H (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * phase a)
  let prefixSum : ℝ := ∑ a ∈ S, (a : ℝ) * prefixAt a
  let middle : ℝ := ∑ a ∈ S, (a : ℝ) * middleAt a
  let bands : ℝ := ∑ a ∈ S, (a : ℝ) * bandsAt a
  let low : ℝ := ∑ a ∈ S, (a : ℝ) * lowAt a
  let transition : ℝ := ∑ a ∈ S, (a : ℝ) * transitionAt a
  have hHpos : 0 < H := by linarith
  have hMtwo : 2 ≤ M := by
    have hreal : (2 : ℝ) ≤ (M : ℝ) := by nlinarith
    exact_mod_cast hreal
  have hM : 1 ≤ M := by omega
  have hKreal : (K : ℝ) ≤ 4 * H / 3 := by
    exact Nat.floor_le (by positivity)
  have hKpos : 0 < K := by
    apply Nat.floor_pos.mpr
    nlinarith [hH]
  have hKone : 1 ≤ K := by omega
  have hKMreal : (K : ℝ) ≤ (M : ℝ) :=
    le_trans hKreal hHM
  have hKM : K ≤ M := by exact_mod_cast hKMreal
  have hpartA (a : ℕ) :
      middleAt a + bandsAt a = prefixAt a := by
    simpa [middleAt, bandsAt, prefixAt, phase] using
      (highBand_bernoulli_fourier_partition M J H
        ((N : ℝ) / (a : ℝ)) hHpos hcut)
  have hpartitionWeighted : prefixSum = middle + bands := by
    calc
      prefixSum = ∑ a ∈ S, (a : ℝ) * (middleAt a + bandsAt a) := by
        apply Finset.sum_congr rfl
        intro a ha
        exact congrArg (fun z : ℝ => (a : ℝ) * z) (hpartA a).symm
      _ = middle + bands := by
        dsimp [middle, bands]
        rw [← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro a ha
        ring
  have hmiddleSplit (a : ℕ) :
      middleAt a = lowAt a + transitionAt a := by
    have hdisj : Disjoint (Finset.Icc 1 K) (Finset.Ioc K M) := by
      apply Finset.disjoint_left.mpr
      intro h hh₁ hh₂
      have h₁ := Finset.mem_Icc.mp hh₁
      have h₂ := Finset.mem_Ioc.mp hh₂
      omega
    have hunion :
        Finset.Icc 1 M = Finset.Icc 1 K ∪ Finset.Ioc K M := by
      ext h
      simp only [Finset.mem_union, Finset.mem_Icc, Finset.mem_Ioc]
      omega
    calc
      middleAt a =
          (∑ h ∈ Finset.Icc 1 K,
            highBandMiddleWeight H (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a)) +
          (∑ h ∈ Finset.Ioc K M,
            highBandMiddleWeight H (h : ℝ) *
              Real.cos (2 * Real.pi * (h : ℝ) * phase a)) := by
                dsimp [middleAt]
                rw [hunion, Finset.sum_union hdisj]
      _ = lowAt a + transitionAt a := by
        dsimp [lowAt, transitionAt]
        rw [highBand_middle_low_plateau_eq_bernoulli_partial
          K H hHpos hKreal (phase a)]
  have hmiddleWeighted : middle = low + transition := by
    calc
      middle = ∑ a ∈ S, (a : ℝ) * (lowAt a + transitionAt a) := by
        dsimp [middle]
        apply Finset.sum_congr rfl
        intro a ha
        exact congrArg (fun z : ℝ => (a : ℝ) * z) (hmiddleSplit a)
      _ = low + transition := by
        dsimp [low, transition]
        rw [← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro a ha
        ring
  have hdecomp : prefixSum = low + (transition + bands) := by
    calc
      prefixSum = middle + bands := hpartitionWeighted
      _ = (low + transition) + bands := by rw [hmiddleWeighted]
      _ = low + (transition + bands) := by ring
  have htransitionBound :=
    highBand_finite_prefix_middle_transition_phase_varying_small_columns_le
      A M H phase hH
  have hbandsBound :=
    highBand_finite_prefix_all_bands_phase_varying_small_columns_le
      A M J H phase hH
  have hbandsEq : bands = ∑ j ∈ Finset.range J, ∑ a ∈ Finset.Icc 1 A,
      (a : ℝ) * ∑ h ∈ Finset.Icc 1 M,
        highBandWeight (H * (2 : ℝ) ^ (j + 1)) (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * phase a) := by
    dsimp [bands, bandsAt, S]
    simp_rw [Finset.mul_sum]
    exact Finset.sum_comm
  have hprefixError :
      |prefixSum - low| ≤
        (A : ℝ) ^ 2 * (45 / (8 * H)) := by
    calc
      |prefixSum - low| = |transition + bands| := by
        rw [hdecomp]
        congr 1
        ring
      _ ≤ |transition| + |bands| := abs_add_le _ _
      _ ≤ (A : ℝ) ^ 2 * (9 / (8 * H)) +
          (A : ℝ) ^ 2 * (9 / (2 * H)) :=
        add_le_add htransitionBound (by rw [hbandsEq]; exact hbandsBound)
      _ = (A : ℝ) ^ 2 * (45 / (8 * H)) := by ring
  have hFourierBound :
      |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) - prefixSum| ≤
        (A : ℝ) ^ 2 / (M : ℝ) := by
    simpa [prefixSum, prefixAt, phase, S] using
      highBand_splineBernS_fourier_prefix_le A M N hM
  change
    |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) - low| ≤
      (A : ℝ) ^ 2 / (M : ℝ) +
        (A : ℝ) ^ 2 * (45 / (8 * H))
  calc
    |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) - low|
      = |((-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) - prefixSum) +
          (prefixSum - low)| := by
            congr 1
            ring
    _ ≤ |(-2 * Real.pi ^ 2) * (splineBernS 0 1 N A : ℝ) - prefixSum| +
        |prefixSum - low| := abs_add_le _ _
    _ ≤ (A : ℝ) ^ 2 / (M : ℝ) +
        (A : ℝ) ^ 2 * (45 / (8 * H)) :=
      add_le_add hFourierBound hprefixError


end ThreeTen
end DirichletDivisor
