module

public import DirichletDivisor.FrequencyLocalized.QuadXPowRecurrence
public import DirichletDivisor.FrequencyLocalized.QuadOuterLin
public import DirichletDivisor.FrequencyLocalized.QuadOuterAiry

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `x^r`-weighted outer integral of Lemma 5.5, reduced to the unweighted one

Hiary's remainder terms (4.20)–(4.22) put `x^r` in front of the Gaussian in the `x`-integral.  With

  `T j r y = (y^j e(c y³ + η y)) · ∫₀ʷ x^r e((α - θy) x - β x²) dx`

(`quadOuterTermPow`; `r = 0` is `quadOuterTermLin`), `QuadXPowRecurrence.quadPhase_xpow_succ` with
`a = α - θ y` gives, pointwise in `y`,

  `T j (r+1) = (α/2β) T j r - (θ/2β) T (j+1) r - c₀ w^r A_w + c₀ 0^r A_0 + (r c₀) T j (r-1)`,

`c₀ = 1/(4πiβ)`, where `A_w`, `A_0` are `airyPhaseTerm`s: the endpoint `x = w` contributes the pure
cubic phase `y^j e(c y³ + (η - θw) y + (αw - βw²))` and `x = 0` contributes `y^j e(c y³ + η y)`.
Integrating over `y ∈ [0, K]` expresses the weighted integral through the unweighted ones (with
`j` raised by at most one per step) and two (5.27) integrals — exactly what the existing Lemma 5.5
and Airy evaluators compute.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The outer integrand with an `x^r` weight in the inner integral. -/
noncomputable def quadOuterTermPow (η α β θ c w : ℝ) (j r : ℕ) (y : ℝ) : ℂ :=
  (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
    ∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)

theorem quadOuterTermPow_zero (η α β θ c w : ℝ) (j : ℕ) (y : ℝ) :
    quadOuterTermPow η α β θ c w j 0 y = quadOuterTermLin η α β θ c w j y := by
  unfold quadOuterTermPow quadOuterTermLin
  simp

theorem quadOuterTermPow_continuous (η α β θ c w : ℝ) (j r : ℕ) :
    Continuous (quadOuterTermPow η α β θ c w j r) := by
  have hjoint : Continuous (Function.uncurry fun (y x : ℝ) =>
      (x : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) := by
    unfold quadPhase
    fun_prop
  have hinner : Continuous fun y : ℝ =>
      ∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ) := by
    first
      | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
          (f := fun y x => (x : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) hjoint 0 w
      | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous
          (f := fun y x => (x : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) (a₀ := 0) hjoint
          continuous_const
  have hfac : Continuous fun y : ℝ => ((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) := by
    fun_prop
  exact hfac.mul hinner

/-- The `x = w` endpoint: `y^j e(cy³ + ηy) · e((α-θy)w - βw²)` is a pure cubic phase. -/
theorem outer_endpoint_w (η α β θ c w : ℝ) (j : ℕ) (y : ℝ) :
    (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) * quadPhase (α - θ * y) β (w : ℂ) =
      airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y := by
  unfold airyPhaseTerm quadPhase
  rw [mul_assoc, ← Complex.exp_add]
  refine congrArg₂ _ rfl (congrArg Complex.exp ?_)
  push_cast
  ring

/-- The `x = 0` endpoint: `quadPhase _ _ 0 = 1`. -/
theorem outer_endpoint_zero (η α β θ c : ℝ) (j : ℕ) (y : ℝ) :
    (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) * quadPhase (α - θ * y) β 0 =
      airyPhaseTerm c 0 η 0 j y := by
  unfold airyPhaseTerm quadPhase
  rw [mul_assoc, ← Complex.exp_add]
  refine congrArg₂ _ rfl (congrArg Complex.exp ?_)
  push_cast
  ring

/-- **The recurrence, pointwise in `y`.** -/
theorem quadOuterTermPow_succ (η α β θ c w : ℝ) (hβ : β ≠ 0) (j r : ℕ) (y : ℝ) :
    quadOuterTermPow η α β θ c w j (r + 1) y =
      ((α : ℂ) / (2 * (β : ℂ))) * quadOuterTermPow η α β θ c w j r y
        + (-((θ : ℂ) / (2 * (β : ℂ)))) * quadOuterTermPow η α β θ c w (j + 1) r y
        + (-(1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (w : ℂ) ^ r) *
            airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y
        + ((1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (0 : ℂ) ^ r) *
            airyPhaseTerm c 0 η 0 j y
        + ((r : ℂ) / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) *
            quadOuterTermPow η α β θ c w j (r - 1) y := by
  have hw := outer_endpoint_w η α β θ c w j y
  have h0 := outer_endpoint_zero η α β θ c j y
  set ey : ℂ := ((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
    ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) with hey
  have hey1 : ((y : ℂ) ^ (j + 1)) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) = (y : ℂ) * ey := by
    rw [hey]; ring
  unfold quadOuterTermPow
  rw [hey1, quadPhase_xpow_succ (α - θ * y) β w hβ r]
  push_cast
  linear_combination (-(1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (w : ℂ) ^ r) * hw
    + ((1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (0 : ℂ) ^ r) * h0

/-- **The recurrence, integrated over `[0, K]`.**  The weighted outer integral is a combination of
the unweighted-in-`x`-power ones (`j` and `j + 1`, power `r` and `r - 1`) and two (5.27)
integrals. -/
theorem quadOuterTermPow_integral_succ (η α β θ c w K : ℝ) (hβ : β ≠ 0) (j r : ℕ) :
    (∫ y in (0 : ℝ)..K, quadOuterTermPow η α β θ c w j (r + 1) y) =
      ((α : ℂ) / (2 * (β : ℂ))) * (∫ y in (0 : ℝ)..K, quadOuterTermPow η α β θ c w j r y)
        + (-((θ : ℂ) / (2 * (β : ℂ)))) *
            (∫ y in (0 : ℝ)..K, quadOuterTermPow η α β θ c w (j + 1) r y)
        + (-(1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (w : ℂ) ^ r) *
            (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y)
        + ((1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (0 : ℂ) ^ r) *
            (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y)
        + ((r : ℂ) / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) *
            (∫ y in (0 : ℝ)..K, quadOuterTermPow η α β θ c w j (r - 1) y) := by
  have c1 := quadOuterTermPow_continuous η α β θ c w j r
  have c2 := quadOuterTermPow_continuous η α β θ c w (j + 1) r
  have c3 := quadOuterTermPow_continuous η α β θ c w j (r - 1)
  have a1 := airyPhaseTerm_continuous c 0 (η - θ * w) (α * w - β * w ^ 2) j
  have a2 := airyPhaseTerm_continuous c 0 η 0 j
  have hfun : quadOuterTermPow η α β θ c w j (r + 1) = fun y : ℝ =>
      ((α : ℂ) / (2 * (β : ℂ))) * quadOuterTermPow η α β θ c w j r y
        + (-((θ : ℂ) / (2 * (β : ℂ)))) * quadOuterTermPow η α β θ c w (j + 1) r y
        + (-(1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (w : ℂ) ^ r) *
            airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y
        + ((1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (0 : ℂ) ^ r) *
            airyPhaseTerm c 0 η 0 j y
        + ((r : ℂ) / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) *
            quadOuterTermPow η α β θ c w j (r - 1) y :=
    funext (quadOuterTermPow_succ η α β θ c w hβ j r)
  rw [hfun]
  have i1 := (c1.intervalIntegrable (μ := MeasureTheory.volume) (0 : ℝ) K).const_mul ((α : ℂ) / (2 * (β : ℂ)))
  have i2 := (c2.intervalIntegrable (μ := MeasureTheory.volume) (0 : ℝ) K).const_mul (-((θ : ℂ) / (2 * (β : ℂ))))
  have i3 := (a1.intervalIntegrable (μ := MeasureTheory.volume) (0 : ℝ) K).const_mul
    (-(1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (w : ℂ) ^ r)
  have i4 := (a2.intervalIntegrable (μ := MeasureTheory.volume) (0 : ℝ) K).const_mul
    ((1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (0 : ℂ) ^ r)
  have i5 := (c3.intervalIntegrable (μ := MeasureTheory.volume) (0 : ℝ) K).const_mul
    ((r : ℂ) / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ)))
  rw [intervalIntegral.integral_add (((i1.add i2).add i3).add i4) i5,
    intervalIntegral.integral_add ((i1.add i2).add i3) i4,
    intervalIntegral.integral_add (i1.add i2) i3, intervalIntegral.integral_add i1 i2,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
    intervalIntegral.integral_const_mul]


/-- The reduced value of the weighted outer integral: defined by the recurrence from the unweighted
integrals `∫ quadOuterTermLin` and the two Airy endpoint integrals only. -/
noncomputable def quadPowInt (η α β θ c w K : ℝ) : ℕ → ℕ → ℂ
  | 0, j => ∫ y in (0 : ℝ)..K, quadOuterTermLin η α β θ c w j y
  | 1, j => ((α : ℂ) / (2 * (β : ℂ))) * quadPowInt η α β θ c w K 0 j
        + (-((θ : ℂ) / (2 * (β : ℂ)))) * quadPowInt η α β θ c w K 0 (j + 1)
        + (-(1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ)))) *
            (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y)
        + (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) *
            (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y)
  | r + 2, j => ((α : ℂ) / (2 * (β : ℂ))) * quadPowInt η α β θ c w K (r + 1) j
        + (-((θ : ℂ) / (2 * (β : ℂ)))) * quadPowInt η α β θ c w K (r + 1) (j + 1)
        + (-(1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (w : ℂ) ^ (r + 1)) *
            (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y)
        + ((1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (0 : ℂ) ^ (r + 1)) *
            (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y)
        + (((r + 1 : ℕ) : ℂ) / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) *
            quadPowInt η α β θ c w K r j

/-- **Reduction of the `x^r`-weighted outer integral** to the unweighted Lemma 5.5 integrals and
Airy endpoint integrals. -/
theorem quadOuterTermPow_integral_eq (η α β θ c w K : ℝ) (hβ : β ≠ 0) :
    ∀ r j : ℕ, (∫ y in (0 : ℝ)..K, quadOuterTermPow η α β θ c w j r y) =
      quadPowInt η α β θ c w K r j := by
  intro r
  induction r using Nat.strong_induction_on with
  | _ r ih =>
    intro j
    match r, ih with
    | 0, _ =>
      simp only [quadPowInt]
      exact intervalIntegral.integral_congr (fun y _ => quadOuterTermPow_zero η α β θ c w j y)
    | 1, ih =>
      have h := quadOuterTermPow_integral_succ η α β θ c w K hβ j 0
      simp only [quadPowInt]
      rw [h, ih 0 (by omega) j, ih 0 (by omega) (j + 1)]
      simp [quadPowInt]
    | r + 2, ih =>
      have h := quadOuterTermPow_integral_succ η α β θ c w K hβ j (r + 1)
      simp only [quadPowInt]
      rw [h, ih (r + 1) (by omega) j, ih (r + 1) (by omega) (j + 1)]
      have e : r + 1 - 1 = r := by omega
      rw [e, ih r (by omega) j]


theorem norm_add_four_le (a b c d : ℂ) : ‖a + b + c + d‖ ≤ ‖a‖ + ‖b‖ + ‖c‖ + ‖d‖ := by
  have h1 := norm_add_le (a + b + c) d
  have h2 := norm_add_le (a + b) c
  have h3 := norm_add_le a b
  linarith

theorem norm_add_five_le (a b c d e : ℂ) :
    ‖a + b + c + d + e‖ ≤ ‖a‖ + ‖b‖ + ‖c‖ + ‖d‖ + ‖e‖ := by
  have h1 := norm_add_le (a + b + c + d) e
  have := norm_add_four_le a b c d
  linarith

/-- The growth bound for the recursion: `A ≥ ‖α/2β‖`, `T ≥ ‖θ/2β‖`, `κ ≥ ‖1/(4πiβ)‖`, `W ≥ |w|`,
`Λ`, `E` bound the unweighted and endpoint integrals (up to `ρ^j`). -/
noncomputable def powBound (A T κ W Λ E ρ : ℝ) : ℕ → ℝ
  | 0 => Λ
  | 1 => (A + T * ρ) * Λ + 2 * κ * E
  | r + 2 => (A + T * ρ) * powBound A T κ W Λ E ρ (r + 1) + κ * W ^ (r + 1) * E
      + ((r : ℝ) + 1) * κ * powBound A T κ W Λ E ρ r

/-- **Size of the reduced weighted integral.** -/
theorem quadPowInt_norm_le (η α β θ c w K : ℝ) (A T κ W Λ E ρ : ℝ)
    (hA0 : 0 ≤ A) (hT0 : 0 ≤ T) (hκ0 : 0 ≤ κ) (hE0 : 0 ≤ E)
    (hA : ‖(α : ℂ) / (2 * (β : ℂ))‖ ≤ A) (hT : ‖(θ : ℂ) / (2 * (β : ℂ))‖ ≤ T)
    (hκ : ‖1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))‖ ≤ κ) (hw : |w| ≤ W)
    (hL : ∀ j : ℕ, ‖∫ y in (0 : ℝ)..K, quadOuterTermLin η α β θ c w j y‖ ≤ Λ * ρ ^ j)
    (hEw : ∀ j : ℕ, ‖∫ y in (0 : ℝ)..K,
      airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y‖ ≤ E * ρ ^ j)
    (hE0' : ∀ j : ℕ, ‖∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y‖ ≤ E * ρ ^ j) :
    ∀ r j : ℕ, ‖quadPowInt η α β θ c w K r j‖ ≤ powBound A T κ W Λ E ρ r * ρ ^ j := by
  intro r
  induction r using Nat.strong_induction_on with
  | _ r ih =>
    intro j
    match r, ih with
    | 0, _ => simpa [quadPowInt, powBound] using hL j
    | 1, ih =>
      have x1 := ih 0 (by omega) j
      have x2 := ih 0 (by omega) (j + 1)
      simp only [powBound] at x1 x2
      simp only [quadPowInt]
      refine (norm_add_four_le _ _ _ _).trans ?_
      have t1 : ‖(α : ℂ) / (2 * (β : ℂ)) * quadPowInt η α β θ c w K 0 j‖ ≤ A * (Λ * ρ ^ j) := by
        rw [norm_mul]; exact mul_le_mul hA x1 (norm_nonneg _) hA0
      have t2 : ‖(-((θ : ℂ) / (2 * (β : ℂ)))) * quadPowInt η α β θ c w K 0 (j + 1)‖ ≤
          T * (Λ * ρ ^ (j + 1)) := by
        rw [norm_mul, norm_neg]; exact mul_le_mul hT x2 (norm_nonneg _) hT0
      have t3 : ‖(-(1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ)))) *
          (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y)‖ ≤
          κ * (E * ρ ^ j) := by
        rw [norm_mul, norm_neg]; exact mul_le_mul hκ (hEw j) (norm_nonneg _) hκ0
      have t4 : ‖(1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) *
          (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y)‖ ≤ κ * (E * ρ ^ j) := by
        rw [norm_mul]; exact mul_le_mul hκ (hE0' j) (norm_nonneg _) hκ0
      refine (add_le_add (add_le_add (add_le_add t1 t2) t3) t4).trans (le_of_eq ?_)
      simp only [powBound]
      rw [pow_succ]; ring
    | r + 2, ih =>
      have x1 := ih (r + 1) (by omega) j
      have x2 := ih (r + 1) (by omega) (j + 1)
      have x3 := ih r (by omega) j
      simp only [quadPowInt]
      refine (norm_add_five_le _ _ _ _ _).trans ?_
      have t1 : ‖(α : ℂ) / (2 * (β : ℂ)) * quadPowInt η α β θ c w K (r + 1) j‖ ≤
          A * (powBound A T κ W Λ E ρ (r + 1) * ρ ^ j) := by
        rw [norm_mul]; exact mul_le_mul hA x1 (norm_nonneg _) hA0
      have t2 : ‖(-((θ : ℂ) / (2 * (β : ℂ)))) * quadPowInt η α β θ c w K (r + 1) (j + 1)‖ ≤
          T * (powBound A T κ W Λ E ρ (r + 1) * ρ ^ (j + 1)) := by
        rw [norm_mul, norm_neg]; exact mul_le_mul hT x2 (norm_nonneg _) hT0
      have hwp : ‖(w : ℂ) ^ (r + 1)‖ ≤ W ^ (r + 1) := by
        rw [norm_pow, Complex.norm_real, Real.norm_eq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) hw _
      have t3 : ‖(-(1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (w : ℂ) ^ (r + 1)) *
          (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y)‖ ≤
          (κ * W ^ (r + 1)) * (E * ρ ^ j) := by
        rw [norm_mul, norm_mul, norm_neg]
        exact mul_le_mul (mul_le_mul hκ hwp (norm_nonneg _) hκ0) (hEw j) (norm_nonneg _)
          (mul_nonneg hκ0 (pow_nonneg ((abs_nonneg w).trans hw) _))
      have t4 : ‖((1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) * (0 : ℂ) ^ (r + 1)) *
          (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y)‖ ≤ 0 := by
        rw [zero_pow (by omega)]; simp
      have hd : ‖(((r + 1 : ℕ) : ℂ)) / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))‖ ≤
          ((r : ℝ) + 1) * κ := by
        rw [div_eq_mul_one_div, norm_mul, Complex.norm_natCast]
        push_cast
        exact mul_le_mul_of_nonneg_left hκ (by positivity)
      have t5 : ‖(((r + 1 : ℕ) : ℂ) / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) *
          quadPowInt η α β θ c w K r j‖ ≤
          (((r : ℝ) + 1) * κ) * (powBound A T κ W Λ E ρ r * ρ ^ j) := by
        rw [norm_mul]; exact mul_le_mul hd x3 (norm_nonneg _) (by positivity)
      have e : powBound A T κ W Λ E ρ (r + 2) * ρ ^ j =
          A * (powBound A T κ W Λ E ρ (r + 1) * ρ ^ j) +
          T * (powBound A T κ W Λ E ρ (r + 1) * ρ ^ (j + 1)) +
          (κ * W ^ (r + 1)) * (E * ρ ^ j) + 0 +
          (((r : ℝ) + 1) * κ) * (powBound A T κ W Λ E ρ r * ρ ^ j) := by
        simp only [powBound]; rw [pow_succ]; ring
      linarith [t1, t2, t3, t4, t5, e]


/-- A linear phase `e(ℓx)` just shifts the linear coefficient of the quadratic phase. -/
theorem quadPhase_mul_linear (a β ℓ : ℝ) (x : ℂ) :
    quadPhase a β x * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((ℓ : ℂ) * x)) =
      quadPhase (a + ℓ) β x := by
  unfold quadPhase
  rw [← Complex.exp_add]
  refine congrArg Complex.exp ?_
  push_cast
  ring

/-- **The (4.21)-shape**: the `x^r e(ℓx)`-weighted outer term is the plain weighted term with the
linear coefficient `α` shifted to `α + ℓ`. -/
theorem quadOuterTermPow_linear (η α β θ c w ℓ : ℝ) (j r : ℕ) (y : ℝ) :
    (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
      ∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * (quadPhase (α - θ * y) β (x : ℂ) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((ℓ : ℂ) * (x : ℂ)))) =
      quadOuterTermPow η (α + ℓ) β θ c w j r y := by
  unfold quadOuterTermPow
  congr 1
  refine intervalIntegral.integral_congr (fun x _ => ?_)
  rw [quadPhase_mul_linear]
  have : (α - θ * y) + ℓ = (α + ℓ) - θ * y := by ring
  rw [this]

/-- Integrated form of the (4.21)-shape, reduced by `quadOuterTermPow_integral_eq`. -/
theorem quadOuterTermPow_linear_integral (η α β θ c w K ℓ : ℝ) (hβ : β ≠ 0) (j r : ℕ) :
    (∫ y in (0 : ℝ)..K, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
      ∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * (quadPhase (α - θ * y) β (x : ℂ) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((ℓ : ℂ) * (x : ℂ))))) =
      quadPowInt η (α + ℓ) β θ c w K r j := by
  rw [← quadOuterTermPow_integral_eq η (α + ℓ) β θ c w K hβ r j]
  exact intervalIntegral.integral_congr (fun y _ => quadOuterTermPow_linear η α β θ c w ℓ j r y)

end ThreeTen
end DirichletDivisor
