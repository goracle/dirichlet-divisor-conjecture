module

public import DirichletDivisor.FrequencyLocalized.QuadI2Cross

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

open scoped BigOperators

/-- I2 bookkeeping: an integral of `x^s e(κx)` over `[0,N]` splits into unit
cells `[n,n+1)`, and on each cell `(x+n)^s` is expanded binomially, so that only
the unit-interval moments `∫₀¹ x^k e(κx) dx` (handled by `cross_term_poly`) remain. -/
theorem integral_pow_exp_split (κ : ℝ) (s N : ℕ) :
    (∫ x in (0 : ℝ)..(N : ℝ), (x : ℂ) ^ s *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) =
      ∑ n ∈ Finset.range N, ∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
          ∫ x in (0 : ℝ)..1, (x : ℂ) ^ k *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) := by
  set f : ℝ → ℂ := fun x => (x : ℂ) ^ s *
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) with hf
  have hfc : Continuous f := by rw [hf]; fun_prop
  have h := intervalIntegral.sum_integral_adjacent_intervals (f := f)
    (μ := MeasureTheory.volume) (a := fun n : ℕ => (n : ℝ)) (n := N)
    (fun k _ => hfc.intervalIntegrable _ _)
  beta_reduce at h
  simp only [Nat.cast_zero] at h
  rw [← h]
  refine Finset.sum_congr rfl (fun n _ => ?_)
  have h1 : (∫ x in (n : ℝ)..((n + 1 : ℕ) : ℝ), f x) = ∫ x in (0 : ℝ)..1, f (x + n) := by
    rw [intervalIntegral.integral_comp_add_right f (n : ℝ)]
    push_cast
    simp [add_comm]
  have hp : ∀ x : ℝ, f (x + n) = ∑ k ∈ Finset.range (s + 1),
      ((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
        ((x : ℂ) ^ k *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) := by
    intro x
    simp only [hf]
    have e : ((κ * (x + n) : ℝ) : ℂ) = ((κ * x : ℝ) : ℂ) + ((κ * n : ℝ) : ℂ) := by
      push_cast; ring
    rw [e, mul_add, Complex.exp_add, Complex.ofReal_add, add_pow]
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro k hk
    ac_rfl
  rw [h1, intervalIntegral.integral_congr (fun x _ => hp x),
    intervalIntegral.integral_finsetSum]
  · refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [intervalIntegral.integral_const_mul]
  · intro k _
    apply Continuous.intervalIntegrable
    fun_prop

/-- Pointwise binomial shift expansion with a real shift `d`. -/
theorem pow_exp_shift_expand (κ d x : ℝ) (s : ℕ) :
    ((x + d : ℝ) : ℂ) ^ s *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * (x + d) : ℝ) : ℂ)) =
      ∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * (d : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * d : ℝ) : ℂ))) *
          ((x : ℂ) ^ k *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) := by
  have e : ((κ * (x + d) : ℝ) : ℂ) = ((κ * x : ℝ) : ℂ) + ((κ * d : ℝ) : ℂ) := by
    push_cast; ring
  rw [e, mul_add, Complex.exp_add, Complex.ofReal_add, add_pow, Finset.sum_mul]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  ring

/-- Real upper limit `W ≥ 0`: whole cells plus one fractional cell
`∫₀^{W-⌊W⌋}`, each binomially expanded. -/
theorem integral_pow_exp_split_real (κ W : ℝ) (s : ℕ) (hW : 0 ≤ W) :
    (∫ x in (0 : ℝ)..W, (x : ℂ) ^ s *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) =
      (∑ n ∈ Finset.range ⌊W⌋₊, ∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
          ∫ x in (0 : ℝ)..1, (x : ℂ) ^ k *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) +
      ∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * ((⌊W⌋₊ : ℝ) : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * (⌊W⌋₊ : ℝ) : ℝ) : ℂ))) *
          ∫ x in (0 : ℝ)..(W - ⌊W⌋₊), (x : ℂ) ^ k *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) := by
  set f : ℝ → ℂ := fun x => (x : ℂ) ^ s *
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) with hf
  have hfc : Continuous f := by rw [hf]; fun_prop
  rw [← intervalIntegral.integral_add_adjacent_intervals (b := ((⌊W⌋₊ : ℕ) : ℝ))
    (hfc.intervalIntegrable _ _) (hfc.intervalIntegrable _ _)]
  congr 1
  · exact integral_pow_exp_split κ s ⌊W⌋₊
  · have h := intervalIntegral.integral_comp_add_right f (((⌊W⌋₊ : ℕ) : ℝ))
      (a := 0) (b := W - ⌊W⌋₊)
    rw [zero_add, sub_add_cancel] at h
    rw [← h]
    have hp := fun x : ℝ => pow_exp_shift_expand κ ((⌊W⌋₊ : ℕ) : ℝ) x s
    rw [intervalIntegral.integral_congr (fun x _ => hp x),
      intervalIntegral.integral_finsetSum]
    · refine Finset.sum_congr rfl (fun k _ => ?_)
      rw [intervalIntegral.integral_const_mul]
    · intro k _
      apply Continuous.intervalIntegrable
      fun_prop

/-- Rescaling `x = t u` of a partial-cell moment. -/
theorem integral_pow_exp_scale (κ t : ℝ) (k : ℕ) :
    (∫ x in (0 : ℝ)..t, (x : ℂ) ^ k *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) =
      (t : ℂ) ^ (k + 1) * ∫ u in (0 : ℝ)..1, (u : ℂ) ^ k *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((κ * t : ℝ) : ℂ) * (u : ℂ))) := by
  rcases eq_or_ne t 0 with rfl | ht
  · simp
  set f : ℝ → ℂ := fun x => (x : ℂ) ^ k *
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) with hf
  have h := intervalIntegral.integral_comp_mul_left f (a := 0) (b := 1) ht
  simp only [mul_zero, mul_one] at h
  have htc : (t : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr ht
  have h2 : (∫ x in (0 : ℝ)..t, f x) = (t : ℂ) * ∫ u in (0 : ℝ)..1, f (t * u) := by
    rw [h, Complex.real_smul, Complex.ofReal_inv]
    field_simp
  have h3 : ∀ u : ℝ, f (t * u) = (t : ℂ) ^ k * ((u : ℂ) ^ k *
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((κ * t : ℝ) : ℂ) * (u : ℂ)))) := by
    intro u
    have e : 2 * (Real.pi : ℂ) * Complex.I * ((κ * (t * u) : ℝ) : ℂ) =
        2 * (Real.pi : ℂ) * Complex.I * (((κ * t : ℝ) : ℂ) * (u : ℂ)) := by
      push_cast; ring
    simp only [hf]
    rw [e]
    push_cast
    rw [mul_pow]
    ring
  rw [h2, intervalIntegral.integral_congr (fun u _ => h3 u),
    intervalIntegral.integral_const_mul]
  ring

/-- Fractional cell `[0,t]`, `0 ≤ t ≤ 1`: polynomial approximation of the moment. -/
theorem frac_cell_poly (κ ρ t : ℝ) (s N : ℕ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (hκ : |κ| ≤ ρ) (hN : 4 * Real.pi * ρ ≤ (N : ℝ) + 1) :
    ‖(∫ x in (0 : ℝ)..t, (x : ℂ) ^ s *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) -
        (t : ℂ) ^ (s + 1) * ∑ m ∈ Finset.range N,
          (2 * (Real.pi : ℂ) * Complex.I * ((κ * t : ℝ) : ℂ)) ^ m / (m.factorial : ℂ) *
            (1 / ((s : ℂ) + m + 1))‖ ≤
      t ^ (s + 1) * (2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ)) := by
  rw [integral_pow_exp_scale, ← mul_sub, norm_mul, norm_pow, Complex.norm_real,
    Real.norm_eq_abs, abs_of_nonneg ht0]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  apply cross_term_poly (κ * t) ρ s N _ hN
  rw [abs_mul, abs_of_nonneg ht0]
  calc |κ| * t ≤ |κ| * 1 := mul_le_mul_of_nonneg_left ht1 (abs_nonneg κ)
    _ ≤ ρ := by linarith

/-- The Taylor polynomial of the unit-cell moment `∫₀¹ x^k e(κx) dx`. -/
noncomputable def momentPoly (κ : ℝ) (k N : ℕ) : ℂ :=
  ∑ m ∈ Finset.range N,
    (2 * (Real.pi : ℂ) * Complex.I * (κ : ℂ)) ^ m / (m.factorial : ℂ) *
      (1 / ((k : ℂ) + m + 1))

theorem norm_e_real (a : ℝ) :
    ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((a : ℝ) : ℂ))‖ = 1 := by
  have : 2 * (Real.pi : ℂ) * Complex.I * (a : ℂ) = ((2 * Real.pi * a : ℝ) : ℂ) * Complex.I := by
    push_cast; ring
  rw [this, Complex.norm_exp_ofReal_mul_I]

theorem norm_binom_coeff (s k : ℕ) (z : ℂ) (a : ℝ) :
    ‖(s.choose k : ℂ) * z ^ (s - k) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((a : ℝ) : ℂ))‖ =
      (s.choose k : ℝ) * ‖z‖ ^ (s - k) := by
  rw [norm_mul, norm_mul, norm_e_real, mul_one, norm_pow, Complex.norm_natCast]

theorem binom_sum_eq (s : ℕ) (a b : ℝ) :
    ∑ k ∈ Finset.range (s + 1), (s.choose k : ℝ) * a ^ k * b ^ (s - k) = (a + b) ^ s := by
  rw [add_pow]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  ring

/-- **I2 moment, whole cells plus fractional cell.**  For `W ≥ 0`, `|κ| ≤ ρ`,
`4πρ ≤ N+1`, the integral `∫₀^W x^s e(κx) dx` equals an explicit polynomial in `κ`
up to `(⌊W⌋+1)(W+1)^s · 2(2πρ)^N/N!`. -/
theorem moment_poly_W (κ ρ W : ℝ) (s N : ℕ) (hW : 0 ≤ W) (hκ : |κ| ≤ ρ)
    (hN : 4 * Real.pi * ρ ≤ (N : ℝ) + 1) :
    ‖(∫ x in (0 : ℝ)..W, (x : ℂ) ^ s *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) -
        ((∑ n ∈ Finset.range ⌊W⌋₊, ∑ k ∈ Finset.range (s + 1),
          ((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
            momentPoly κ k N) +
        ∑ k ∈ Finset.range (s + 1),
          ((s.choose k : ℂ) * ((⌊W⌋₊ : ℝ) : ℂ) ^ (s - k) *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((κ * (⌊W⌋₊ : ℝ) : ℝ) : ℂ))) *
            (((W - ⌊W⌋₊ : ℝ) : ℂ) ^ (k + 1) * momentPoly (κ * (W - ⌊W⌋₊)) k N))‖ ≤
      ((⌊W⌋₊ : ℝ) + 1) * ((W + 1) ^ s *
        (2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ))) := by
  have hρ : 0 ≤ ρ := le_trans (abs_nonneg κ) hκ
  have hpi := Real.pi_pos
  set E : ℝ := 2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ) with hE
  have hE0 : 0 ≤ E := by rw [hE]; positivity
  set M : ℕ := ⌊W⌋₊ with hM
  set t : ℝ := W - M with ht
  have ht0 : 0 ≤ t := by rw [ht]; linarith [Nat.floor_le hW]
  have ht1 : t ≤ 1 := by rw [ht]; linarith [Nat.lt_floor_add_one W]
  have hMW : (M : ℝ) ≤ W := Nat.floor_le hW
  have hW1 : 0 ≤ (W + 1) ^ s := by positivity
  have hI : ∀ k : ℕ, ‖(∫ x in (0 : ℝ)..1, (x : ℂ) ^ k *
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) - momentPoly κ k N‖ ≤ E := by
    intro k
    have := cross_term_poly κ ρ k N hκ hN
    simp only [Complex.ofReal_mul]
    exact this
  rw [integral_pow_exp_split_real κ W s hW]
  set A := ∑ n ∈ Finset.range M, ∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
          ∫ x in (0 : ℝ)..1, (x : ℂ) ^ k *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) with hA
  have hA : ‖(∑ n ∈ Finset.range M, ∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
          ∫ x in (0 : ℝ)..1, (x : ℂ) ^ k *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) -
      ∑ n ∈ Finset.range M, ∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
          momentPoly κ k N‖ ≤ M * ((W + 1) ^ s * E) := by
    rw [← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans ?_
    have : ∀ n ∈ Finset.range M, ‖(∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
          ∫ x in (0 : ℝ)..1, (x : ℂ) ^ k *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) -
      ∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
          momentPoly κ k N‖ ≤ (W + 1) ^ s * E := by
      intro n hn
      have hn1 : (n : ℝ) + 1 ≤ W := by
        have : n + 1 ≤ M := Finset.mem_range.mp hn
        have : ((n + 1 : ℕ) : ℝ) ≤ M := by exact_mod_cast this
        push_cast at this
        linarith
      rw [← Finset.sum_sub_distrib]
      refine (norm_sum_le _ _).trans ?_
      calc ∑ k ∈ Finset.range (s + 1), ‖((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
            (∫ x in (0 : ℝ)..1, (x : ℂ) ^ k *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) -
            ((s.choose k : ℂ) * (n : ℂ) ^ (s - k) *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * n : ℝ) : ℂ))) *
            momentPoly κ k N‖
          ≤ ∑ k ∈ Finset.range (s + 1), (s.choose k : ℝ) * (n : ℝ) ^ (s - k) * E := by
            refine Finset.sum_le_sum (fun k _ => ?_)
            rw [← mul_sub, norm_mul, norm_binom_coeff, Complex.norm_natCast]
            exact mul_le_mul_of_nonneg_left (hI k) (by positivity)
        _ = (n + 1 : ℝ) ^ s * E := by
            rw [← Finset.sum_mul]
            congr 1
            rw [add_comm (n : ℝ) 1, ← binom_sum_eq s 1 (n : ℝ)]
            refine Finset.sum_congr rfl (fun k _ => ?_)
            simp
        _ ≤ (W + 1) ^ s * E := by
            apply mul_le_mul_of_nonneg_right _ hE0
            exact pow_le_pow_left₀ (by positivity) (by linarith) s
    calc _ ≤ ∑ n ∈ Finset.range M, (W + 1) ^ s * E := Finset.sum_le_sum this
      _ = M * ((W + 1) ^ s * E) := by simp
  have hB : ‖(∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * ((M : ℝ) : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * (M : ℝ) : ℝ) : ℂ))) *
          ∫ x in (0 : ℝ)..t, (x : ℂ) ^ k *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) -
      ∑ k ∈ Finset.range (s + 1),
        ((s.choose k : ℂ) * ((M : ℝ) : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * (M : ℝ) : ℝ) : ℂ))) *
          ((t : ℂ) ^ (k + 1) * momentPoly (κ * t) k N)‖ ≤ (W + 1) ^ s * E := by
    rw [← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans ?_
    calc ∑ k ∈ Finset.range (s + 1), ‖((s.choose k : ℂ) * ((M : ℝ) : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * (M : ℝ) : ℝ) : ℂ))) *
          (∫ x in (0 : ℝ)..t, (x : ℂ) ^ k *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) -
          ((s.choose k : ℂ) * ((M : ℝ) : ℂ) ^ (s - k) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * (M : ℝ) : ℝ) : ℂ))) *
          ((t : ℂ) ^ (k + 1) * momentPoly (κ * t) k N)‖
        ≤ ∑ k ∈ Finset.range (s + 1), (s.choose k : ℝ) * (M : ℝ) ^ (s - k) * (t ^ k * E) := by
          refine Finset.sum_le_sum (fun k _ => ?_)
          rw [← mul_sub, norm_mul, norm_binom_coeff]
          have hMn : ‖((M : ℝ) : ℂ)‖ = M := by simp
          rw [hMn]
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          have h := frac_cell_poly κ ρ t k N ht0 ht1 hκ hN
          refine h.trans ?_
          calc t ^ (k + 1) * E = t ^ k * (t * E) := by ring
            _ ≤ t ^ k * (1 * E) := by
                apply mul_le_mul_of_nonneg_left _ (by positivity)
                exact mul_le_mul_of_nonneg_right ht1 hE0
            _ = t ^ k * E := by ring
      _ = (t + M) ^ s * E := by
          have := binom_sum_eq s t (M : ℝ)
          rw [← this, Finset.sum_mul]
          refine Finset.sum_congr rfl (fun k _ => ?_)
          ring
      _ ≤ (W + 1) ^ s * E := by
          apply mul_le_mul_of_nonneg_right _ hE0
          exact pow_le_pow_left₀ (by linarith) (by rw [ht]; linarith) s
  have hsplit : ∀ (A1 B1 A2 B2 : ℂ), ‖A1 + B1 - (A2 + B2)‖ ≤ ‖A1 - A2‖ + ‖B1 - B2‖ := by
    intro A1 B1 A2 B2
    calc ‖A1 + B1 - (A2 + B2)‖ = ‖(A1 - A2) + (B1 - B2)‖ := by congr 1; ring
      _ ≤ _ := norm_add_le _ _
  refine (hsplit _ _ _ _).trans ?_
  calc _ ≤ (M : ℝ) * ((W + 1) ^ s * E) + (W + 1) ^ s * E := add_le_add hA hB
    _ = ((M : ℝ) + 1) * ((W + 1) ^ s * E) := by ring

/-- **Quadratic-phase Taylor step of I2.**  Expanding `e(-βx²)` to order `T` in the inner
integral `∫₀^w quadPhase κ β`, valid when `4π|β|w² ≤ T+1`. -/
theorem quad_inner_taylor (κ β w : ℝ) (T : ℕ) (hw : 0 ≤ w)
    (hT : 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1) :
    ‖(∫ x in (0 : ℝ)..w, quadPhase κ β (x : ℂ)) -
        ∑ t ∈ Finset.range T,
          (-(2 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) ^ t / (t.factorial : ℂ) *
            ∫ x in (0 : ℝ)..w, (x : ℂ) ^ (2 * t) *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))‖ ≤
      w * (2 * (2 * Real.pi * |β| * w ^ 2) ^ T / (T.factorial : ℝ)) := by
  have hpi := Real.pi_pos
  set z : ℝ → ℂ := fun x => (-(2 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (x : ℂ) ^ 2 with hz
  have hq : ∀ x : ℝ, quadPhase κ β (x : ℂ) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) * Complex.exp (z x) := by
    intro x
    unfold quadPhase
    rw [← Complex.exp_add]
    congr 1
    simp only [hz]
    push_cast
    ring
  have hf : ∀ (t : ℕ) (x : ℝ),
      (-(2 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) ^ t / (t.factorial : ℂ) *
          ((x : ℂ) ^ (2 * t) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) =
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) *
          ((z x) ^ t / (t.factorial : ℂ)) := by
    intro t x
    simp only [hz]
    rw [mul_pow, ← pow_mul]
    ring
  have hcz : Continuous z := by rw [hz]; fun_prop
  have hce : Continuous (fun x : ℝ =>
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) := by fun_prop
  have h1 : (∑ t ∈ Finset.range T,
          (-(2 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) ^ t / (t.factorial : ℂ) *
            ∫ x in (0 : ℝ)..w, (x : ℂ) ^ (2 * t) *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ))) =
      ∫ x in (0 : ℝ)..w, Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) *
        ∑ t ∈ Finset.range T, (z x) ^ t / (t.factorial : ℂ) := by
    have h2 : ∀ t ∈ Finset.range T,
        (-(2 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) ^ t / (t.factorial : ℂ) *
            ∫ x in (0 : ℝ)..w, (x : ℂ) ^ (2 * t) *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) =
        ∫ x in (0 : ℝ)..w, Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) *
          ((z x) ^ t / (t.factorial : ℂ)) := by
      intro t _
      rw [← intervalIntegral.integral_const_mul]
      exact intervalIntegral.integral_congr (fun x _ => hf t x)
    have hint : ∀ t ∈ Finset.range T, IntervalIntegrable (fun x : ℝ =>
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) *
          ((z x) ^ t / (t.factorial : ℂ))) MeasureTheory.volume 0 w := by
      intro t _
      have hc : Continuous (fun x : ℝ =>
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) *
            ((z x) ^ t / (t.factorial : ℂ))) := hce.mul ((hcz.pow t).div_const _)
      exact hc.intervalIntegrable _ _
    rw [Finset.sum_congr rfl h2, ← intervalIntegral.integral_finsetSum hint]
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    simp only [Finset.mul_sum]
  have hqc : Continuous (fun x : ℝ => quadPhase κ β (x : ℂ)) := by
    have : (fun x : ℝ => quadPhase κ β (x : ℂ)) = fun x : ℝ =>
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((κ * x : ℝ) : ℂ)) *
          Complex.exp (z x) := funext hq
    rw [this]
    exact hce.mul (Complex.continuous_exp.comp hcz)
  have hsc : Continuous (fun x : ℝ => Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((κ * x : ℝ) : ℂ)) * ∑ t ∈ Finset.range T, (z x) ^ t / (t.factorial : ℂ)) :=
    hce.mul (continuous_finsetSum _ (fun t _ => (hcz.pow t).div_const _))
  rw [h1, ← intervalIntegral.integral_sub (hqc.intervalIntegrable _ _)
    (hsc.intervalIntegrable _ _)]
  refine le_trans (intervalIntegral.norm_integral_le_of_norm_le_const
    (C := 2 * (2 * Real.pi * |β| * w ^ 2) ^ T / (T.factorial : ℝ)) ?_) (le_of_eq ?_)
  · intro x hx
    rw [Set.uIoc_of_le hw] at hx
    have hx0 : 0 < x := hx.1
    have hxw : x ≤ w := hx.2
    rw [hq x, ← mul_sub, norm_mul, norm_e_real, one_mul]
    apply cexp_taylor_tail
    · simp only [hz]
      rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hx0]
      have hc : ‖(-(2 * (Real.pi : ℂ) * Complex.I * (β : ℂ)))‖ = 2 * Real.pi * |β| := by
        rw [norm_neg, norm_mul, norm_mul, norm_mul, Complex.norm_I, mul_one]
        simp [abs_of_pos hpi]
      rw [hc]
      have : x ^ 2 ≤ w ^ 2 := pow_le_pow_left₀ hx0.le hxw 2
      have h0 : 0 ≤ 2 * Real.pi * |β| := by positivity
      nlinarith [mul_le_mul_of_nonneg_left this h0]
    · nlinarith [hT]
  · rw [sub_zero, abs_of_nonneg hw]
    ring

/-- **Affine change of variable in the Airy phase.**  `y = p + q v` turns a cubic phase
into a cubic phase in `v` with explicit coefficients. -/
theorem airyPhase_affine (c η4 η3 η0 p q v : ℝ) :
    airyPhase c η4 η3 η0 (p + q * v) =
      airyPhase (c * q ^ 3) (3 * c * p * q ^ 2 + η4 * q ^ 2)
        (3 * c * p ^ 2 * q + 2 * η4 * p * q + η3 * q)
        (c * p ^ 3 + η4 * p ^ 2 + η3 * p + η0) v := by
  unfold airyPhase
  congr 1
  push_cast
  ring

/-- **Reflection `v = α - y` for the Airy integral (I2 substitution, `θ = 1`).**  The weighted
Airy integral in `y` equals a weighted Airy integral in `v` with the cubic coefficients of
`airyPhase_affine` (`p = α`, `q = -1`) and weight `(α - v)^j`. -/
theorem airy_reflect_integral (c η4 η3 η0 α a b : ℝ) (j : ℕ) :
    (∫ v in (α - b)..(α - a), ((α - v : ℝ) : ℂ) ^ j *
        airyPhase (c * (-1) ^ 3) (3 * c * α * (-1) ^ 2 + η4 * (-1) ^ 2)
          (3 * c * α ^ 2 * (-1) + 2 * η4 * α * (-1) + η3 * (-1))
          (c * α ^ 3 + η4 * α ^ 2 + η3 * α + η0) v) =
      ∫ y in a..b, (y : ℂ) ^ j * airyPhase c η4 η3 η0 y := by
  rw [← intervalIntegral.integral_comp_sub_left (fun v : ℝ => ((α - v : ℝ) : ℂ) ^ j *
        airyPhase (c * (-1) ^ 3) (3 * c * α * (-1) ^ 2 + η4 * (-1) ^ 2)
          (3 * c * α ^ 2 * (-1) + 2 * η4 * α * (-1) + η3 * (-1))
          (c * α ^ 3 + η4 * α ^ 2 + η3 * α + η0) v) α]
  refine intervalIntegral.integral_congr (fun y _ => ?_)
  beta_reduce
  rw [← airyPhase_affine c η4 η3 η0 α (-1) (α - y),
    show α - (α - y) = y by ring, show α + -1 * (α - y) = y by ring]

/-- **Shift `v = α + y` for the Airy integral (I2 substitution, `θ = -1`).** -/
theorem airy_shift_integral (c η4 η3 η0 α a b : ℝ) (j : ℕ) :
    (∫ v in (α + a)..(α + b), ((v - α : ℝ) : ℂ) ^ j *
        airyPhase (c * 1 ^ 3) (3 * c * (-α) * 1 ^ 2 + η4 * 1 ^ 2)
          (3 * c * (-α) ^ 2 * 1 + 2 * η4 * (-α) * 1 + η3 * 1)
          (c * (-α) ^ 3 + η4 * (-α) ^ 2 + η3 * (-α) + η0) v) =
      ∫ y in a..b, (y : ℂ) ^ j * airyPhase c η4 η3 η0 y := by
  rw [← intervalIntegral.integral_comp_add_left (fun v : ℝ => ((v - α : ℝ) : ℂ) ^ j *
        airyPhase (c * 1 ^ 3) (3 * c * (-α) * 1 ^ 2 + η4 * 1 ^ 2)
          (3 * c * (-α) ^ 2 * 1 + 2 * η4 * (-α) * 1 + η3 * 1)
          (c * (-α) ^ 3 + η4 * (-α) ^ 2 + η3 * (-α) + η0) v) α]
  refine intervalIntegral.integral_congr (fun y _ => ?_)
  beta_reduce
  rw [← airyPhase_affine c η4 η3 η0 (-α) 1 (α + y),
    show α + y - α = y by ring, show -α + 1 * (α + y) = y by ring]

/-- Binomial expansion of an affine weight against the Airy phase:
`∫ (p+qv)^j airyPhase = Σ_i C(j,i) q^i p^(j-i) ∫ airyPhaseTerm i`. -/
theorem airy_affine_weight_expand (c η4 η3 η0 p q a b : ℝ) (j : ℕ) :
    (∫ v in a..b, ((p + q * v : ℝ) : ℂ) ^ j * airyPhase c η4 η3 η0 v) =
      ∑ i ∈ Finset.range (j + 1),
        ((j.choose i : ℂ) * (q : ℂ) ^ i * (p : ℂ) ^ (j - i)) *
          ∫ v in a..b, airyPhaseTerm c η4 η3 η0 i v := by
  have hp : ∀ v : ℝ, ((p + q * v : ℝ) : ℂ) ^ j * airyPhase c η4 η3 η0 v =
      ∑ i ∈ Finset.range (j + 1),
        ((j.choose i : ℂ) * (q : ℂ) ^ i * (p : ℂ) ^ (j - i)) *
          airyPhaseTerm c η4 η3 η0 i v := by
    intro v
    push_cast
    rw [add_comm (p : ℂ) ((q : ℂ) * (v : ℂ)), add_pow, Finset.sum_mul]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [airyPhaseTerm_eq_pow_mul_phase]
    push_cast
    ring
  have hint : ∀ i ∈ Finset.range (j + 1), IntervalIntegrable (fun v : ℝ =>
      ((j.choose i : ℂ) * (q : ℂ) ^ i * (p : ℂ) ^ (j - i)) *
        airyPhaseTerm c η4 η3 η0 i v) MeasureTheory.volume a b := by
    intro i _
    exact (continuous_const.mul (airyPhaseTerm_continuous c η4 η3 η0 i)).intervalIntegrable _ _
  rw [intervalIntegral.integral_congr (fun v _ => hp v),
    intervalIntegral.integral_finsetSum hint]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [intervalIntegral.integral_const_mul]

/-- **I2 glue term.**  A weight `y^j (p+qy)^m` against `airyPhase · e(λy+μ)` integrates to a
finite combination of pure Airy moments `∫ airyPhaseTerm (j+i)` with the linear phase absorbed
into `η3, η0` (`airyPhase_mul_linear`). -/
theorem airy_shifted_poly_integral (c η4 η3 η0 lam mu p q a b : ℝ) (j m : ℕ) :
    (∫ y in a..b, (y : ℂ) ^ j * (((p + q * y : ℝ) : ℂ) ^ m *
        (airyPhase c η4 η3 η0 y *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((lam : ℂ) * (y : ℂ) + (mu : ℂ)))))) =
      ∑ i ∈ Finset.range (m + 1),
        ((m.choose i : ℂ) * (q : ℂ) ^ i * (p : ℂ) ^ (m - i)) *
          ∫ y in a..b, airyPhaseTerm c η4 (η3 + lam) (η0 + mu) (j + i) y := by
  have hp : ∀ y : ℝ, (y : ℂ) ^ j * (((p + q * y : ℝ) : ℂ) ^ m *
        (airyPhase c η4 η3 η0 y *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((lam : ℂ) * (y : ℂ) + (mu : ℂ))))) =
      ∑ i ∈ Finset.range (m + 1),
        ((m.choose i : ℂ) * (q : ℂ) ^ i * (p : ℂ) ^ (m - i)) *
          airyPhaseTerm c η4 (η3 + lam) (η0 + mu) (j + i) y := by
    intro y
    rw [airyPhase_mul_linear]
    push_cast
    rw [add_comm (p : ℂ) ((q : ℂ) * (y : ℂ)), add_pow, Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [airyPhaseTerm_eq_pow_mul_phase]
    push_cast
    ring
  have hint : ∀ i ∈ Finset.range (m + 1), IntervalIntegrable (fun y : ℝ =>
      ((m.choose i : ℂ) * (q : ℂ) ^ i * (p : ℂ) ^ (m - i)) *
        airyPhaseTerm c η4 (η3 + lam) (η0 + mu) (j + i) y) MeasureTheory.volume a b := by
    intro i _
    exact (continuous_const.mul
      (airyPhaseTerm_continuous c η4 (η3 + lam) (η0 + mu) (j + i))).intervalIntegrable _ _
  rw [intervalIntegral.integral_congr (fun y _ => hp y),
    intervalIntegral.integral_finsetSum hint]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [intervalIntegral.integral_const_mul]

end ThreeTen
end DirichletDivisor
