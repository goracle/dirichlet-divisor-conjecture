module

public import DirichletDivisor.FrequencyLocalized.QuadPolyWeightValue
public import DirichletDivisor.FrequencyLocalized.QuadFarAiry

@[expose] public section

set_option linter.style.whitespace false

/-!
# Far-region Airy form with explicit values
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem airy_poly_weight_value (c η4 η3 η0 : ℝ) (j k : ℕ) (a b s y1 : ℝ) (e : ℕ → ℝ) (ov : ℕ → ℂ)
    (h : ∀ i ∈ Finset.range (k + 1),
      ‖(∫ y in a..b, airyPhaseTerm c η4 η3 η0 (j + i) y) - ov i‖ ≤ e i) :
    ‖(∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y * ((s * (y - y1) : ℝ) : ℂ) ^ k) -
        ∑ i ∈ Finset.range (k + 1),
          (((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)) * ov i‖ ≤
      ∑ i ∈ Finset.range (k + 1),
        ‖((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)‖ * e i := by
  have hexp : ∀ y : ℝ, airyPhaseTerm c η4 η3 η0 j y * ((s * (y - y1) : ℝ) : ℂ) ^ k =
      ∑ i ∈ Finset.range (k + 1), (((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)) *
        airyPhaseTerm c η4 η3 η0 (j + i) y := by
    intro y
    have h1 : ((s * (y - y1) : ℝ) : ℂ) ^ k = ∑ i ∈ Finset.range (k + 1),
        (((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)) * (y : ℂ) ^ i := by
      have := add_pow ((y : ℂ)) (((-y1 : ℝ)) : ℂ) k
      have e2 : ((s * (y - y1) : ℝ) : ℂ) = (s : ℂ) * ((y : ℂ) + ((-y1 : ℝ) : ℂ)) := by
        push_cast; ring
      rw [e2, mul_pow, this, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      push_cast
      ring
    rw [h1, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    unfold airyPhaseTerm
    rw [pow_add]; ring
  have hint : ∀ i : ℕ, IntervalIntegrable (fun y => airyPhaseTerm c η4 η3 η0 (j + i) y) volume a b :=
    fun i => (airyPhaseTerm_continuous c η4 η3 η0 (j + i)).intervalIntegrable _ _
  have hI : (∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y * ((s * (y - y1) : ℝ) : ℂ) ^ k) =
      ∑ i ∈ Finset.range (k + 1), (((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)) *
        ∫ y in a..b, airyPhaseTerm c η4 η3 η0 (j + i) y := by
    simp_rw [hexp]
    rw [intervalIntegral.integral_finsetSum (fun i _ => (hint i).const_mul _)]
    exact Finset.sum_congr rfl (fun i _ => intervalIntegral.integral_const_mul _ _)
  rw [hI]
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun i hi => ?_))
  rw [← mul_sub, norm_mul]
  exact mul_le_mul_of_nonneg_left (h i hi) (norm_nonneg _)


theorem poly_integral_bound (Φ : ℝ → ℂ) (B : ℝ) (a b s y1 L : ℝ) (k : ℕ) (hab : a ≤ b)
    (hΦB : ∀ y ∈ Set.Icc a b, ‖Φ y‖ ≤ B)
    (hP : ∀ y ∈ Set.Icc a b, 0 ≤ s * (y - y1)) (hL : ∀ y ∈ Set.Icc a b, s * (y - y1) ≤ L) :
    ‖∫ y in a..b, Φ y * ((s * (y - y1) : ℝ) : ℂ) ^ k‖ ≤ B * L ^ k * (b - a) := by
  have := intervalIntegral.norm_integral_le_of_norm_le_const (a := a) (b := b)
    (f := fun y => Φ y * ((s * (y - y1) : ℝ) : ℂ) ^ k) (C := B * L ^ k) (fun y hy => by
      rw [Set.uIoc_of_le hab] at hy
      have hy' : y ∈ Set.Icc a b := ⟨hy.1.le, hy.2⟩
      rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (hP y hy')]
      exact mul_le_mul (hΦB y hy') (pow_le_pow_left₀ (hP y hy') (hL y hy') k)
        (pow_nonneg (hP y hy') k) ((norm_nonneg _).trans (hΦB y hy')))
  rwa [abs_of_nonneg (sub_nonneg.2 hab)] at this

/-- Far region, Airy form, with explicit value. -/
theorem far_airy_window_value (c η4 η3 η0 : ℝ) (j : ℕ) (a b β w m0 y1 s L B : ℝ) (N : ℕ)
    (e : ℕ → ℕ → ℝ) (ov : ℕ → ℂ) (rm : ℕ → ℂ) (ρ : ℕ → ℝ)
    (hB : ∀ y ∈ Set.Icc a b, ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B) (hab : a ≤ b)
    (hβ : 0 < β) (hw : 0 ≤ w) (hm : 0 < m0)
    (hP : ∀ y ∈ Set.Icc a b, 0 ≤ s * (y - y1)) (hL : ∀ y ∈ Set.Icc a b, s * (y - y1) ≤ L)
    (h : ∀ k ∈ Finset.range N, ∀ i ∈ Finset.range (k + 1),
      ‖(∫ y in a..b, airyPhaseTerm c η4 η3 η0 (j + i) y) - ov i‖ ≤ e k i)
    (hrm : ∀ k ∈ Finset.range N, ‖rayMoment β m0 k - rm k‖ ≤ ρ k) :
    ‖(∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y * ∫ x in (0 : ℝ)..w,
        quadPhase (-(m0 + s * (y - y1))) β (x : ℂ)) -
      ∑ k ∈ Finset.range N, ((-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) *
        rm k) * (∑ i ∈ Finset.range (k + 1),
          (((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)) * ov i)‖ ≤
      B * (b - a) * ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + m0)) +
          1 / (2 * Real.pi * (2 * β * w + m0))) + L ^ N / (2 * Real.pi * m0 ^ (N + 1))) +
        ∑ k ∈ Finset.range N, (∑ i ∈ Finset.range (k + 1),
          ‖((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)‖ * e k i) /
            (2 * Real.pi * m0 ^ (k + 1)) +
      ∑ k ∈ Finset.range N, (2 * Real.pi) ^ k / (k.factorial : ℝ) * ρ k *
        (B * L ^ k * (b - a) + ∑ i ∈ Finset.range (k + 1),
          ‖((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)‖ * e k i) := by
  refine far_window_value2 (airyPhaseTerm c η4 η3 η0 j) B a b β w m0 y1 s L N
    (fun k => ∑ i ∈ Finset.range (k + 1),
      ‖((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)‖ * e k i)
    (fun k => ∑ i ∈ Finset.range (k + 1),
      (((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)) * ov i)
    rm ρ
    (fun k => B * L ^ k * (b - a) + ∑ i ∈ Finset.range (k + 1),
      ‖((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)‖ * e k i)
    (airyPhaseTerm_continuous c η4 η3 η0 j) hB hab hβ hw hm hP hL
    (fun k hk => airy_poly_weight_value c η4 η3 η0 j k a b s y1 (e k) ov (h k hk))
    hrm
    (fun k hk => by
      have h1 := airy_poly_weight_value c η4 η3 η0 j k a b s y1 (e k) ov (h k hk)
      have h2 := poly_integral_bound (airyPhaseTerm c η4 η3 η0 j) B a b s y1 L k hab hB hP hL
      have h3 := norm_sub_norm_le (∑ i ∈ Finset.range (k + 1),
          (((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)) * ov i)
        (∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y * ((s * (y - y1) : ℝ) : ℂ) ^ k)
      rw [norm_sub_rev] at h3
      linarith)


/-- Explicit value of one far window. -/
noncomputable def fawVal (N : ℕ) (s y1 : ℝ) (ov rm : ℕ → ℂ) : ℂ :=
  ∑ k ∈ Finset.range N, ((-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) *
        rm k) * (∑ i ∈ Finset.range (k + 1),
          (((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)) * ov i)

/-- Its error ledger. -/
noncomputable def fawErr (N : ℕ) (B len β w m0 y1 s L : ℝ) (e : ℕ → ℕ → ℝ) (ρ : ℕ → ℝ) : ℝ :=
  B * len * ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + m0)) +
          1 / (2 * Real.pi * (2 * β * w + m0))) + L ^ N / (2 * Real.pi * m0 ^ (N + 1))) +
        ∑ k ∈ Finset.range N, (∑ i ∈ Finset.range (k + 1),
          ‖((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)‖ * e k i) /
            (2 * Real.pi * m0 ^ (k + 1)) +
      ∑ k ∈ Finset.range N, (2 * Real.pi) ^ k / (k.factorial : ℝ) * ρ k *
        (B * L ^ k * len + ∑ i ∈ Finset.range (k + 1),
          ‖((Nat.choose k i : ℕ) : ℂ) * ((s ^ k * (-y1) ^ (k - i) : ℝ) : ℂ)‖ * e k i)

theorem far_airy_window_value' (c η4 η3 η0 : ℝ) (j : ℕ) (a b β w m0 y1 s L B : ℝ) (N : ℕ)
    (e : ℕ → ℕ → ℝ) (ov : ℕ → ℂ) (rm : ℕ → ℂ) (ρ : ℕ → ℝ)
    (hB : ∀ y ∈ Set.Icc a b, ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B) (hab : a ≤ b)
    (hβ : 0 < β) (hw : 0 ≤ w) (hm : 0 < m0)
    (hP : ∀ y ∈ Set.Icc a b, 0 ≤ s * (y - y1)) (hL : ∀ y ∈ Set.Icc a b, s * (y - y1) ≤ L)
    (h : ∀ k ∈ Finset.range N, ∀ i ∈ Finset.range (k + 1),
      ‖(∫ y in a..b, airyPhaseTerm c η4 η3 η0 (j + i) y) - ov i‖ ≤ e k i)
    (hrm : ∀ k ∈ Finset.range N, ‖rayMoment β m0 k - rm k‖ ≤ ρ k) :
    ‖(∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y * ∫ x in (0 : ℝ)..w,
        quadPhase (-(m0 + s * (y - y1))) β (x : ℂ)) - fawVal N s y1 ov rm‖ ≤
      fawErr N B (b - a) β w m0 y1 s L e ρ :=
  far_airy_window_value c η4 η3 η0 j a b β w m0 y1 s L B N e ov rm ρ hB hab hβ hw hm hP hL h hrm

end ThreeTen
end DirichletDivisor
