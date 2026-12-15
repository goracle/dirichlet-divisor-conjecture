module
public import DirichletDivisor.ThreeTen.Quadrature
public import DirichletDivisor.ThreeTen.FourierB2

@[expose] public section
set_option linter.style.whitespace false

/-!
# Poisson summation on an integer interval, with half endpoint weights

This is the exact "truncated Poisson" identity (1.1) of `3-10_finite_interval_bprocess.md`,
in the form that every B-process row starts from.  For `f : ℝ → ℂ` of class `C²` on
`[m, M]` (`m ≤ M` integers):

  `Σ_{m<k≤M} f(k) = ∫_m^M f + (f(M) − f(m))/2 + Σ_{n≥1} 2 ∫_m^M cos(2πnt) f(t) dt`,

with the `n`-series convergent (`poisson_interval`, a `HasSum`).  Equivalently
`Σ_k f(k) = Σ_{ν∈ℤ} ∫ f(t) e(−νt) dt + (f(M) − f(m))/2` (symmetric summation).

Proof: the unit-interval trapezoid identity (`trap_unit_exact`, η = 1) leaves
`∫ W f''` with `W(t) = (B₂({t}) − 1/6)/2`; the absolutely convergent Fourier series of
`B₂` (`B2_hasSum`, from Mathlib's `hasSum_one_div_nat_pow_mul_cos`) is integrated termwise
by dominated convergence; two integrations by parts against `cos(2πnt)` at integer
endpoints turn `∫ cos · f''` back into `∫ cos · f`; and `ζ(2) = π²/6` absorbs the
`f'(M) − f'(m)` terms.  The sawtooth `B₁` (only conditionally convergent) is never used.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset intervalIntegral MeasureTheory
open scoped Real

/-! ## The weights `cos(2πnt)`, `sin(2πnt)` -/

/-- `cos(2πnt)` as a complex weight. -/
noncomputable def cosW (n : ℕ) (t : ℝ) : ℂ := ((Real.cos (2 * π * n * t) : ℝ) : ℂ)

/-- `sin(2πnt)` as a complex weight. -/
noncomputable def sinW (n : ℕ) (t : ℝ) : ℂ := ((Real.sin (2 * π * n * t) : ℝ) : ℂ)

theorem continuous_cosW (n : ℕ) : Continuous (cosW n) := by
  unfold cosW
  fun_prop

theorem continuous_sinW (n : ℕ) : Continuous (sinW n) := by
  unfold sinW
  fun_prop

theorem hasDerivAt_cosW (n : ℕ) (t : ℝ) :
    HasDerivAt (cosW n) (-((2 * π * n : ℝ) : ℂ) * sinW n t) t := by
  have h := (((hasDerivAt_id' t).const_mul (2 * π * n)).cos).ofReal_comp
  unfold cosW sinW
  convert h using 1
  all_goals first
    | rfl
    | (push_cast; ring)

theorem hasDerivAt_sinW (n : ℕ) (t : ℝ) :
    HasDerivAt (sinW n) (((2 * π * n : ℝ) : ℂ) * cosW n t) t := by
  have h := (((hasDerivAt_id' t).const_mul (2 * π * n)).sin).ofReal_comp
  unfold cosW sinW
  convert h using 1
  all_goals first
    | rfl
    | (push_cast; ring)

theorem cosW_nat (n k : ℕ) : cosW n k = 1 := by
  unfold cosW
  rw [show 2 * π * (n : ℝ) * (k : ℝ) = ((n * k : ℕ) : ℝ) * (2 * π) by push_cast; ring,
    Real.cos_nat_mul_two_pi]
  simp

theorem sinW_nat (n k : ℕ) : sinW n k = 0 := by
  unfold sinW
  rw [show 2 * π * (n : ℝ) * (k : ℝ) = ((2 * n * k : ℕ) : ℝ) * π by push_cast; ring,
    Real.sin_nat_mul_pi]
  simp

theorem norm_cosW_le (n : ℕ) (t : ℝ) : ‖cosW n t‖ ≤ 1 := by
  unfold cosW
  rw [Complex.norm_real, Real.norm_eq_abs]
  exact Real.abs_cos_le_one _

/-! ## Two integrations by parts at integer endpoints -/

/-- `∫_m^M cos(2πnt) f'' = (f'(M) − f'(m)) − 4π²n² ∫_m^M cos(2πnt) f`. -/
theorem integral_cosW_f'' (f f' f'' : ℝ → ℂ) (m M n : ℕ) (hmM : m ≤ M)
    (hf : ∀ t ∈ Set.Icc (m : ℝ) M, HasDerivAt f (f' t) t)
    (hf' : ∀ t ∈ Set.Icc (m : ℝ) M, HasDerivAt f' (f'' t) t)
    (hc'' : ContinuousOn f'' (Set.Icc (m : ℝ) M)) :
    ∫ t in (m : ℝ)..M, cosW n t * f'' t
      = (f' M - f' m) - ((4 * π ^ 2 * (n : ℝ) ^ 2 : ℝ) : ℂ) * ∫ t in (m : ℝ)..M, cosW n t * f t := by
  have hle : (m : ℝ) ≤ M := by exact_mod_cast hmM
  have huIcc : Set.uIcc (m : ℝ) M = Set.Icc (m : ℝ) M := Set.uIcc_of_le hle
  have hf'c : ContinuousOn f' (Set.Icc (m : ℝ) M) :=
    fun t ht => (hf' t ht).continuousAt.continuousWithinAt
  have h1 := integral_mul_deriv_eq_deriv_mul
    (u := cosW n) (u' := fun t => -((2 * π * n : ℝ) : ℂ) * sinW n t)
    (v := f') (v' := f'') (a := (m : ℝ)) (b := (M : ℝ))
    (fun t _ => hasDerivAt_cosW n t)
    (fun t ht => hf' t (huIcc ▸ ht))
    ((continuous_const.mul (continuous_sinW n)).intervalIntegrable _ _)
    (by apply ContinuousOn.intervalIntegrable; rw [huIcc]; exact hc'')
  have h2 := integral_mul_deriv_eq_deriv_mul
    (u := sinW n) (u' := fun t => ((2 * π * n : ℝ) : ℂ) * cosW n t)
    (v := f) (v' := f') (a := (m : ℝ)) (b := (M : ℝ))
    (fun t _ => hasDerivAt_sinW n t)
    (fun t ht => hf t (huIcc ▸ ht))
    ((continuous_const.mul (continuous_cosW n)).intervalIntegrable _ _)
    (by apply ContinuousOn.intervalIntegrable; rw [huIcc]; exact hf'c)
  have e1 : ∫ t in (m : ℝ)..M, -((2 * π * n : ℝ) : ℂ) * sinW n t * f' t
      = -((2 * π * n : ℝ) : ℂ) * ∫ t in (m : ℝ)..M, sinW n t * f' t := by
    rw [← intervalIntegral.integral_const_mul]
    congr 1
    funext t
    ring
  have e2 : ∫ t in (m : ℝ)..M, ((2 * π * n : ℝ) : ℂ) * cosW n t * f t
      = ((2 * π * n : ℝ) : ℂ) * ∫ t in (m : ℝ)..M, cosW n t * f t := by
    rw [← intervalIntegral.integral_const_mul]
    congr 1
    funext t
    ring
  rw [h1, e1, h2, e2, cosW_nat, cosW_nat, sinW_nat, sinW_nat]
  push_cast
  ring

/-! ## The Fourier series of `B₂({t})` on a unit interval -/

theorem B2_shift_hasSum (k : ℕ) (t : ℝ) (ht : t ∈ Set.Icc (k : ℝ) (k + 1)) :
    HasSum (fun n : ℕ => 1 / (n : ℝ) ^ 2 * Real.cos (2 * π * n * t)) (π ^ 2 * B2 (t - k)) := by
  have h := B2_hasSum (t - k) (by
    rw [Set.mem_Icc]
    constructor <;> linarith [ht.1, ht.2])
  have hf : (fun n : ℕ => 1 / (n : ℝ) ^ 2 * Real.cos (2 * π * n * (t - k)))
      = fun n : ℕ => 1 / (n : ℝ) ^ 2 * Real.cos (2 * π * n * t) := by
    funext n
    rw [show 2 * π * (n : ℝ) * (t - k) = 2 * π * n * t - ((n * k : ℕ) : ℝ) * (2 * π) by
      push_cast; ring, Real.cos_sub_nat_mul_two_pi]
  rw [hf] at h
  exact h

/-- Termwise integration on a unit interval. -/
theorem hasSum_unit (f'' : ℝ → ℂ) (k : ℕ) (hc : ContinuousOn f'' (Set.Icc (k : ℝ) (k + 1))) :
    HasSum (fun n : ℕ => ∫ t in (k : ℝ)..(k : ℝ) + 1,
        ((1 / (n : ℝ) ^ 2 : ℝ) : ℂ) * (cosW n t * f'' t))
      (∫ t in (k : ℝ)..(k : ℝ) + 1, ((π ^ 2 * B2 (t - k) : ℝ) : ℂ) * f'' t) := by
  have hle : (k : ℝ) ≤ (k : ℝ) + 1 := by linarith
  have hIoc : Set.uIoc (k : ℝ) ((k : ℝ) + 1) = Set.Ioc (k : ℝ) ((k : ℝ) + 1) := Set.uIoc_of_le hle
  have hcont : ∀ n : ℕ, ContinuousOn
      (fun t => ((1 / (n : ℝ) ^ 2 : ℝ) : ℂ) * (cosW n t * f'' t)) (Set.Icc (k : ℝ) (k + 1)) :=
    fun n => continuousOn_const.mul ((continuous_cosW n).continuousOn.mul hc)
  refine intervalIntegral.hasSum_integral_of_dominated_convergence
    (fun n t => 1 / (n : ℝ) ^ 2 * ‖f'' t‖) (fun n => ?_) (fun n => ?_) ?_ ?_ ?_
  · rw [hIoc]
    exact ((hcont n).mono Set.Ioc_subset_Icc_self).aestronglyMeasurable measurableSet_Ioc
  · refine ae_of_all _ (fun t _ => ?_)
    show ‖((1 / (n : ℝ) ^ 2 : ℝ) : ℂ) * (cosW n t * f'' t)‖ ≤ 1 / (n : ℝ) ^ 2 * ‖f'' t‖
    have h0 : (0 : ℝ) ≤ 1 / (n : ℝ) ^ 2 := by positivity
    rw [norm_mul, norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg h0]
    have := norm_cosW_le n t
    have h2 : ‖cosW n t‖ * ‖f'' t‖ ≤ ‖f'' t‖ := by
      calc ‖cosW n t‖ * ‖f'' t‖ ≤ 1 * ‖f'' t‖ :=
            mul_le_mul_of_nonneg_right this (norm_nonneg _)
        _ = ‖f'' t‖ := one_mul _
    exact mul_le_mul_of_nonneg_left h2 h0
  · exact ae_of_all _ (fun t _ => summable_inv_sq.mul_right _)
  · show IntervalIntegrable (fun t => ∑' n : ℕ, 1 / (n : ℝ) ^ 2 * ‖f'' t‖) volume
      (k : ℝ) ((k : ℝ) + 1)
    have hfun : (fun t => ∑' n : ℕ, 1 / (n : ℝ) ^ 2 * ‖f'' t‖)
        = fun t => (∑' n : ℕ, 1 / (n : ℝ) ^ 2) * ‖f'' t‖ := by
      funext t
      exact tsum_mul_right
    rw [hfun]
    apply ContinuousOn.intervalIntegrable
    rw [Set.uIcc_of_le hle]
    exact continuousOn_const.mul hc.norm
  · refine ae_of_all _ (fun t ht => ?_)
    rw [hIoc] at ht
    have hB := B2_shift_hasSum k t ⟨ht.1.le, ht.2⟩
    have hC := (Complex.hasSum_ofReal.mpr hB).mul_right (f'' t)
    convert hC using 1
    funext n
    unfold cosW
    push_cast
    ring

/-! ## Assembly -/

/-- The trapezoid weight on `[k, k+1]` is `(B₂(t − k) − 1/6)/2`. -/
theorem trap_weight (k t : ℝ) :
    ((t - k) * (t - k) - 1 * (t - k)) / 2 = (π ^ 2 * B2 (t - k)) / (2 * π ^ 2) - 1 / 12 := by
  have hπ : π ^ 2 ≠ 0 := by positivity
  unfold B2
  field_simp
  ring

/-- Per unit interval: `∫ f = (f(k)+f(k+1))/2 + (2π²)⁻¹ ∫ π²B₂(t−k) f'' − (f'(k+1) − f'(k))/12`. -/
theorem unit_identity (f f' f'' : ℝ → ℂ) (k : ℝ)
    (hf : ∀ t ∈ Set.Icc k (k + 1), HasDerivAt f (f' t) t)
    (hf' : ∀ t ∈ Set.Icc k (k + 1), HasDerivAt f' (f'' t) t)
    (hc'' : ContinuousOn f'' (Set.Icc k (k + 1))) :
    ∫ t in k..k + 1, f t
      = (f k + f (k + 1)) / 2
        + ((1 / (2 * π ^ 2) : ℝ) : ℂ) * (∫ t in k..k + 1, ((π ^ 2 * B2 (t - k) : ℝ) : ℂ) * f'' t)
        - (f' (k + 1) - f' k) / 12 := by
  have hle : k ≤ k + 1 := by linarith
  have huIcc : Set.uIcc k (k + 1) = Set.Icc k (k + 1) := Set.uIcc_of_le hle
  have htrap := trap_unit_exact f f' f'' k 1 zero_le_one hf hf' hc''
  have hB : Continuous (fun t : ℝ => ((π ^ 2 * B2 (t - k) : ℝ) : ℂ)) := by
    unfold B2
    exact Complex.continuous_ofReal.comp (by fun_prop)
  have hi1 : IntervalIntegrable (fun t => ((π ^ 2 * B2 (t - k) : ℝ) : ℂ) * f'' t) volume k (k + 1) := by
    apply ContinuousOn.intervalIntegrable
    rw [huIcc]
    exact hB.continuousOn.mul hc''
  have hi2 : IntervalIntegrable f'' volume k (k + 1) := by
    apply ContinuousOn.intervalIntegrable
    rw [huIcc]
    exact hc''
  have hftc : ∫ t in k..k + 1, f'' t = f' (k + 1) - f' k :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t ht => hf' t (huIcc ▸ ht)) hi2
  have hW : ∫ t in k..k + 1, ((((t - k) * (t - k) - 1 * (t - k)) / 2 : ℝ) : ℂ) * f'' t
      = ((1 / (2 * π ^ 2) : ℝ) : ℂ) * (∫ t in k..k + 1, ((π ^ 2 * B2 (t - k) : ℝ) : ℂ) * f'' t)
        - (1 / 12 : ℂ) * ∫ t in k..k + 1, f'' t := by
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_sub (hi1.const_mul _) (hi2.const_mul _)]
    congr 1
    funext t
    rw [trap_weight k t]
    push_cast
    ring
  rw [htrap, hW, hftc]
  push_cast
  ring

/-- Telescoping `Σ_{k ∈ [m, M)} (g(k+1) − g(k)) = g(M) − g(m)`. -/
theorem sum_Ico_telescope (g : ℝ → ℂ) (m M : ℕ) (hmM : m ≤ M) :
    ∑ k ∈ Ico m M, (g ((k : ℝ) + 1) - g k) = g M - g m := by
  induction M, hmM using Nat.le_induction with
  | base => simp
  | succ M hmM ih =>
    rw [Finset.sum_Ico_succ_top hmM, ih]
    push_cast
    ring

/-- `Σ_{k ∈ [m, M)} (f(k) + f(k+1))/2 = Σ_{m<k≤M} f(k) − (f(M) − f(m))/2`. -/
theorem sum_Ico_trap (f : ℝ → ℂ) (m M : ℕ) (hmM : m ≤ M) :
    ∑ k ∈ Ico m M, (f k + f ((k : ℝ) + 1)) / 2 = ∑ k ∈ Ioc m M, f k - (f M - f m) / 2 := by
  induction M, hmM using Nat.le_induction with
  | base => simp
  | succ M hmM ih =>
    rw [Finset.sum_Ico_succ_top hmM, ih, Finset.sum_Ioc_succ_top hmM]
    push_cast
    ring

/-- **Poisson summation on `(m, M]` with half endpoint weights.** -/
theorem poisson_interval (f f' f'' : ℝ → ℂ) (m M : ℕ) (hmM : m ≤ M)
    (hf : ∀ t ∈ Set.Icc (m : ℝ) M, HasDerivAt f (f' t) t)
    (hf' : ∀ t ∈ Set.Icc (m : ℝ) M, HasDerivAt f' (f'' t) t)
    (hc'' : ContinuousOn f'' (Set.Icc (m : ℝ) M)) :
    HasSum (fun n : ℕ => 2 * ∫ t in (m : ℝ)..M, cosW (n + 1) t * f t)
      (∑ k ∈ Ioc m M, f k - (∫ t in (m : ℝ)..M, f t) - (f M - f m) / 2) := by
  have hmM' : (m : ℝ) ≤ M := by exact_mod_cast hmM
  -- unit intervals inside `[m, M]`
  have sub : ∀ k ∈ Ico m M, Set.Icc (k : ℝ) ((k : ℝ) + 1) ⊆ Set.Icc (m : ℝ) M := by
    intro k hk t ht
    have h1 : (m : ℝ) ≤ k := by exact_mod_cast (mem_Ico.mp hk).1
    have h2 : (k : ℝ) + 1 ≤ M := by exact_mod_cast (mem_Ico.mp hk).2
    exact ⟨h1.trans ht.1, ht.2.trans h2⟩
  have hfc : ContinuousOn f (Set.Icc (m : ℝ) M) :=
    fun t ht => (hf t ht).continuousAt.continuousWithinAt
  set G : ℂ := ∑ k ∈ Ico m M,
    ∫ t in (k : ℝ)..(k : ℝ) + 1, ((π ^ 2 * B2 (t - k) : ℝ) : ℂ) * f'' t with hG
  -- (1) the sum side, from the unit identities
  have hsum : ∑ k ∈ Ioc m M, f k - (∫ t in (m : ℝ)..M, f t) - (f M - f m) / 2
      = (f' M - f' m) / 12 - ((1 / (2 * π ^ 2) : ℝ) : ℂ) * G := by
    have hint : ∑ k ∈ Ico m M, ∫ t in (k : ℝ)..(k : ℝ) + 1, f t = ∫ t in (m : ℝ)..M, f t := by
      have := intervalIntegral.sum_integral_adjacent_intervals_Ico (f := f) (μ := volume)
        (a := fun k : ℕ => (k : ℝ)) hmM (fun k hk => by
          have hk' : m ≤ k ∧ k < M := by simpa using hk
          apply ContinuousOn.intervalIntegrable
          rw [Set.uIcc_of_le (show (k : ℝ) ≤ ((k + 1 : ℕ) : ℝ) by push_cast; linarith)]
          apply hfc.mono
          intro t ht
          push_cast at ht
          exact sub k (Finset.mem_Ico.mpr hk') ht)
      simp only [Nat.cast_add, Nat.cast_one] at this
      exact this
    have hunits : ∑ k ∈ Ico m M, ∫ t in (k : ℝ)..(k : ℝ) + 1, f t
        = ∑ k ∈ Ico m M, ((f k + f ((k : ℝ) + 1)) / 2
          + ((1 / (2 * π ^ 2) : ℝ) : ℂ)
            * (∫ t in (k : ℝ)..(k : ℝ) + 1, ((π ^ 2 * B2 (t - k) : ℝ) : ℂ) * f'' t)
          - (f' ((k : ℝ) + 1) - f' k) / 12) := by
      refine Finset.sum_congr rfl (fun k hk => ?_)
      exact unit_identity f f' f'' (k : ℝ) (fun t ht => hf t (sub k hk ht))
        (fun t ht => hf' t (sub k hk ht)) (hc''.mono (sub k hk))
    rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      sum_Ico_trap f m M hmM, ← Finset.sum_div, sum_Ico_telescope f' m M hmM, hint] at hunits
    rw [hG]
    rw [hunits]
    ring
  -- (2) termwise Fourier: `HasSum (n ↦ (1/n²) ∫_m^M cos(2πnt) f'') G`
  have hF : HasSum (fun n : ℕ => ((1 / (n : ℝ) ^ 2 : ℝ) : ℂ)
      * ∫ t in (m : ℝ)..M, cosW n t * f'' t) G := by
    have hk := hasSum_sum (s := Ico m M) (fun k hk => hasSum_unit f'' k (hc''.mono (sub k hk)))
    convert hk using 1
    funext n
    rw [← intervalIntegral.integral_const_mul]
    have := intervalIntegral.sum_integral_adjacent_intervals_Ico
      (f := fun t => ((1 / (n : ℝ) ^ 2 : ℝ) : ℂ) * (cosW n t * f'' t)) (μ := volume)
      (a := fun k : ℕ => (k : ℝ)) hmM (fun k hk => by
        have hk' : m ≤ k ∧ k < M := by simpa using hk
        apply ContinuousOn.intervalIntegrable
        rw [Set.uIcc_of_le (show (k : ℝ) ≤ ((k + 1 : ℕ) : ℝ) by push_cast; linarith)]
        apply ContinuousOn.mul continuousOn_const
        apply ((continuous_cosW n).continuousOn).mul
        apply hc''.mono
        intro t ht
        push_cast at ht
        exact sub k (Finset.mem_Ico.mpr hk') ht)
    simp only [Nat.cast_add, Nat.cast_one] at this
    rw [← this]
  -- (3) shift to `n ≥ 1` (the `n = 0` term is `0`) and integrate by parts twice
  have hF1 : HasSum (fun n : ℕ => ((1 / ((n + 1 : ℕ) : ℝ) ^ 2 : ℝ) : ℂ)
      * ∫ t in (m : ℝ)..M, cosW (n + 1) t * f'' t) G := by
    have := (hasSum_nat_add_iff' 1).mpr hF
    have h0 : ∑ i ∈ Finset.range 1, ((1 / (i : ℝ) ^ 2 : ℝ) : ℂ)
        * ∫ t in (m : ℝ)..M, cosW i t * f'' t = 0 := by simp
    rw [h0, sub_zero] at this
    exact this
  set Δ : ℂ := f' M - f' m with hΔ
  have hZ : HasSum (fun n : ℕ => ((1 / ((n + 1 : ℕ) : ℝ) ^ 2 : ℝ) : ℂ) * Δ)
      (((π ^ 2 / 6 : ℝ) : ℂ) * Δ) := by
    have hz := (hasSum_nat_add_iff' 1).mpr hasSum_zeta_two
    have h0 : ∑ i ∈ Finset.range 1, (1 : ℝ) / (i : ℝ) ^ 2 = 0 := by simp
    rw [h0, sub_zero] at hz
    exact (Complex.hasSum_ofReal.mpr hz).mul_right Δ
  have hIBP : ∀ n : ℕ, ((1 / ((n + 1 : ℕ) : ℝ) ^ 2 : ℝ) : ℂ)
      * ∫ t in (m : ℝ)..M, cosW (n + 1) t * f'' t
      = ((1 / ((n + 1 : ℕ) : ℝ) ^ 2 : ℝ) : ℂ) * Δ
        - ((4 * π ^ 2 : ℝ) : ℂ) * ∫ t in (m : ℝ)..M, cosW (n + 1) t * f t := by
    intro n
    rw [integral_cosW_f'' f f' f'' m M (n + 1) hmM hf hf' hc'', hΔ]
    have hnc : ((n : ℂ) + 1) ≠ 0 := by exact_mod_cast Nat.succ_ne_zero n
    push_cast
    field_simp
  have hD := hZ.sub hF1
  have hD' : HasSum (fun n : ℕ => ((4 * π ^ 2 : ℝ) : ℂ) * ∫ t in (m : ℝ)..M, cosW (n + 1) t * f t)
      (((π ^ 2 / 6 : ℝ) : ℂ) * Δ - G) := by
    convert hD using 1
    funext n
    rw [hIBP n]
    ring
  have hfin := hD'.mul_left (((1 / (2 * π ^ 2) : ℝ) : ℂ))
  rw [hsum]
  convert hfin using 1
  · funext n
    have hπ : (π : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
    push_cast
    field_simp
    ring
  · have hπ : (π : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
    push_cast
    field_simp
    ring

end ThreeTen
end DirichletDivisor
