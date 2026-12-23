module

public import DirichletDivisor.FrequencyLocalized.QuadCentral
public import DirichletDivisor.FrequencyLocalized.QuadOuterReflect
public import DirichletDivisor.FrequencyLocalized.QuadOuterAiry

@[expose] public section

set_option linter.style.whitespace false

/-!
# The outer-piece pipeline with an extra linear phase `e(η y)` in the weight

Copy of the `QuadOuter*` chain with weight `y^j e(c y³ + η y)` (generated mechanically from the
`η = 0` files; every declaration gains a trailing `Lin` and a leading parameter `η`).  The second
half-line term of the exact window identity carries the linear phase `e(-θ w y)`; the main term
becomes `airyPhaseTerm c (θ²/4β) (η - αθ/2β) (α²/4β) j`.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen


/-- The integrand of the outer `y`-integral. -/
noncomputable def quadOuterTermLin (η : ℝ) (α β θ c w : ℝ) (j : ℕ) (y : ℝ) : ℂ :=
  (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
    ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)


theorem quadOuterTerm_continuousLin (η : ℝ) (α β θ c w : ℝ) (j : ℕ) :
    Continuous (quadOuterTermLin η α β θ c w j) := by
  have hjoint : Continuous (Function.uncurry fun (y x : ℝ) =>
      quadPhase (α - θ * y) β (x : ℂ)) := by
    unfold quadPhase
    fun_prop
  have hinner : Continuous fun y : ℝ => ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ) := by
    first
      | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
          (f := fun y x => quadPhase (α - θ * y) β (x : ℂ)) hjoint 0 w
      | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous
          (f := fun y x => quadPhase (α - θ * y) β (x : ℂ)) (a₀ := 0) hjoint continuous_const
  have hfac : Continuous fun y : ℝ =>
      ((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) := by
    fun_prop
  exact hfac.mul hinner


theorem quadOuterTerm_norm_leLin (η : ℝ) (α β θ c w K : ℝ) (j : ℕ) (y : ℝ) (hy0 : 0 ≤ y) (hyK : y ≤ K) :
    ‖quadOuterTermLin η α β θ c w j y‖ ≤
      K ^ j * ‖∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ := by
  unfold quadOuterTermLin
  have hexp : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))‖ = 1 := by
    have := lin_exp_norm (c * y ^ 3 + η * y) 1
    push_cast at this
    simpa using this
  rw [norm_mul, norm_mul, hexp, mul_one, norm_pow, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg hy0]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hy0 hyK j) (norm_nonneg _)


/-- Constant bound for the inner integral on a sub-interval gives a bound for the piece. -/
theorem quadOuter_piece_leLin (η : ℝ) (α β θ c w K : ℝ) (j : ℕ) (hK : 0 ≤ K) (a b B : ℝ)
    (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K)
    (hin : ∀ y ∈ Set.Ioc a b, ‖∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ ≤ B) :
    ‖∫ y in a..b, quadOuterTermLin η α β θ c w j y‖ ≤ K ^ j * B * (b - a) := by
  have hB : ∀ y ∈ Set.uIoc a b, ‖quadOuterTermLin η α β θ c w j y‖ ≤ K ^ j * B := by
    intro y hy
    rw [Set.uIoc_of_le hab] at hy
    obtain ⟨h1, h2⟩ := hy
    exact le_trans (quadOuterTerm_norm_leLin η α β θ c w K j y (by linarith) (by linarith))
      (mul_le_mul_of_nonneg_left (hin y ⟨h1, h2⟩) (pow_nonneg hK j))
  have := intervalIntegral.norm_integral_le_of_norm_le_const hB
  rw [abs_of_nonneg (sub_nonneg.mpr hab)] at this
  exact this



theorem quadOuter_replace_innerLin (η : ℝ) (α β θ c w K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b g0 : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) (hg0 : 0 < g0)
    (hgap : ∀ y ∈ Set.Ioc a b, α - θ * y ≤ 2 * β * w - g0)
    (hint : IntervalIntegrable (fun y : ℝ =>
      (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β) MeasureTheory.volume a b) :
    ‖(∫ y in a..b, quadOuterTermLin η α β θ c w j y) -
        ∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β‖ ≤
      K ^ j * (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0)) * (b - a) := by
  have hs2 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  rw [← intervalIntegral.integral_sub
    ((quadOuterTerm_continuousLin η α β θ c w j).intervalIntegrable a b) hint]
  have hB : ∀ y ∈ Set.uIoc a b,
      ‖quadOuterTermLin η α β θ c w j y -
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β‖ ≤
        K ^ j * (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0)) := by
    intro y hy
    rw [Set.uIoc_of_le hab] at hy
    obtain ⟨h1, h2⟩ := hy
    have hy0 : 0 ≤ y := by linarith
    have hyK : y ≤ K := by linarith
    have hexp : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))‖ = 1 := by
      have := lin_exp_norm (c * y ^ 3 + η * y) 1
      push_cast at this
      simpa using this
    have hu : ‖((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))‖ ≤ K ^ j := by
      rw [norm_mul, hexp, mul_one, norm_pow, Complex.norm_real, Real.norm_eq_abs,
        abs_of_nonneg hy0]
      exact pow_le_pow_left₀ hy0 hyK j
    have hgy := hgap y ⟨h1, h2⟩
    have hlt : α - θ * y < 2 * β * w := by linarith
    have hfin := quad_finite_interval_error (α - θ * y) β w hβ hlt
    have hgpos : g0 ≤ 2 * β * w - (α - θ * y) := by linarith
    have hm1 : 1 / (Real.sqrt 2 * Real.pi * (2 * β * w - (α - θ * y))) ≤
        1 / (Real.sqrt 2 * Real.pi * g0) :=
      one_div_le_one_div_of_le (by positivity)
        (mul_le_mul_of_nonneg_left hgpos (by positivity))
    have hm2 : 1 / (2 * Real.pi * (2 * β * w - (α - θ * y))) ≤
        1 / (2 * Real.pi * g0) :=
      one_div_le_one_div_of_le (by positivity)
        (mul_le_mul_of_nonneg_left hgpos (by positivity))
    have hbound : ‖(∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)) -
        quadHalfLineValue (α - θ * y) β‖ ≤
        1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0) := by
      linarith
    unfold quadOuterTermLin
    rw [← mul_sub, norm_mul]
    exact mul_le_mul hu hbound (norm_nonneg _) (pow_nonneg hK j)
  have := intervalIntegral.norm_integral_le_of_norm_le_const hB
  rw [abs_of_nonneg (sub_nonneg.mpr hab)] at this
  exact this



/-- The outer integrand with the exact inner value is continuous, hence integrable. -/
theorem quadOuterExact_intervalIntegrableLin (η : ℝ) (α β θ c : ℝ) (j : ℕ) (a b : ℝ) :
    IntervalIntegrable (fun y : ℝ =>
      (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β) MeasureTheory.volume a b := by
  have hV : Continuous fun y : ℝ => quadHalfLineValue (α - θ * y) β :=
    (quadHalfLineValue_continuous β).comp (by fun_prop)
  have hfac : Continuous fun y : ℝ =>
      ((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) := by
    fun_prop
  exact (hfac.mul hV).intervalIntegrable a b


/-- **Outer piece = exact outer integral up to `K^j (C/g0)(b-a)`** (no integrability hypothesis). -/
theorem quadOuter_replace_inner'Lin (η : ℝ) (α β θ c w K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b g0 : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) (hg0 : 0 < g0)
    (hgap : ∀ y ∈ Set.Ioc a b, α - θ * y ≤ 2 * β * w - g0) :
    ‖(∫ y in a..b, quadOuterTermLin η α β θ c w j y) -
        ∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β‖ ≤
      K ^ j * (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0)) * (b - a) :=
  quadOuter_replace_innerLin η α β θ c w K j hβ hK a b g0 ha hab hbK hg0 hgap
    (quadOuterExact_intervalIntegrableLin η α β θ c j a b)



/-- **Phase factorization.** -/
theorem quadOuterExact_phaseLin (η : ℝ) (α β θ c : ℝ) (hβ : β ≠ 0) (j : ℕ) (y : ℝ) :
    (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β =
      airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y *
        (fresnelInf β + fresnelPrim β ((α - θ * y) / (2 * β))) := by
  rw [quadHalfLineValue_eq]
  unfold airyPhaseTerm
  have hβc : (β : ℂ) ≠ 0 := by exact_mod_cast hβ
  have hexp :
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * (y : ℂ) ^ 3 + ((θ ^ 2 / (4 * β) : ℝ) : ℂ) * (y : ℂ) ^ 2 +
          (((η + -(α * θ) / (2 * β)) : ℝ) : ℂ) * (y : ℂ) + ((α ^ 2 / (4 * β) : ℝ) : ℂ))) := by
    rw [← Complex.exp_add]
    congr 1
    push_cast
    field_simp
    ring
  calc
    (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        (Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) *
          (fresnelInf β + fresnelPrim β ((α - θ * y) / (2 * β))))
      = ((y : ℂ) ^ j) *
          (Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
              ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ))) *
          (fresnelInf β + fresnelPrim β ((α - θ * y) / (2 * β))) := by ring
    _ = _ := by rw [hexp]


/-- **Splitting the exact outer integral.**  The `F∞` part is `F∞` times the Airy-type integral
(5.27); what remains is the Airy phase against the Fresnel primitive `F((α-θy)/(2β))`. -/
theorem quadOuterExact_splitLin (η : ℝ) (α β θ c : ℝ) (hβ : β ≠ 0) (j : ℕ) (a b : ℝ) :
    (∫ y in a..b,
        (((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
          quadHalfLineValue (α - θ * y) β) =
      fresnelInf β *
          (∫ y in a..b,
            airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y) +
        ∫ y in a..b,
          airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y *
            fresnelPrim β ((α - θ * y) / (2 * β)) := by
  have hP := airyPhaseTerm_continuous c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β)))
    (α ^ 2 / (4 * β)) j
  have hF : Continuous fun y : ℝ => fresnelPrim β ((α - θ * y) / (2 * β)) :=
    (fresnelPrim_continuous β).comp (by fun_prop)
  have hcongr : ∀ y ∈ Set.uIcc a b,
      (((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
          quadHalfLineValue (α - θ * y) β =
        fresnelInf β *
            airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y +
          airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y *
            fresnelPrim β ((α - θ * y) / (2 * β)) := by
    intro y _
    rw [quadOuterExact_phaseLin η α β θ c hβ j y]
    ring
  rw [intervalIntegral.integral_congr hcongr, intervalIntegral.integral_add,
    intervalIntegral.integral_const_mul]
  · exact (continuous_const.mul hP).intervalIntegrable a b
  · exact (hP.mul hF).intervalIntegrable a b


theorem quadOuter_cubic_phase_normLin (η : ℝ) (c y : ℝ) :
    ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))‖ = 1 := by
  rw [show (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) =
      (((2 * Real.pi * (c * y ^ 3 + η * y) : ℝ)) : ℂ) * Complex.I by push_cast; ring]
  exact Complex.norm_exp_ofReal_mul_I _


/-- **Leading-term replacement on an outer piece.** -/
theorem quadOuter_leading_replaceLin (η : ℝ) (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b g : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) (hg : 0 < g)
    (hgap : ∀ y ∈ Set.uIcc a b, α - θ * y ≤ -g) :
    ‖(∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadLeadingTerm α θ y‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) * (b - a) := by
  have hfac : Continuous fun y : ℝ =>
      ((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) := by
    fun_prop
  have hV : Continuous fun y : ℝ => quadHalfLineValue (α - θ * y) β :=
    (quadHalfLineValue_continuous β).comp (by fun_prop)
  have hL := quadLeadingTerm_continuousOn α θ a b g hg hgap
  have hI1 : IntervalIntegrable (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β) MeasureTheory.volume a b :=
    (hfac.mul hV).intervalIntegrable a b
  have hI2 : IntervalIntegrable (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        quadLeadingTerm α θ y) MeasureTheory.volume a b :=
    (hfac.continuousOn.mul hL).intervalIntegrable
  rw [← intervalIntegral.integral_sub hI1 hI2]
  have hpt : ∀ y ∈ Set.uIoc a b,
      ‖(((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
          quadHalfLineValue (α - θ * y) β -
        (((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
          quadLeadingTerm α θ y‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) := by
    intro y hy
    rw [Set.uIoc_of_le hab] at hy
    have hy0 : 0 < y := lt_of_le_of_lt ha hy.1
    have hyK : y ≤ K := hy.2.trans hbK
    have hyU : y ∈ Set.uIcc a b := by
      rw [Set.uIcc_of_le hab]; exact ⟨hy.1.le, hy.2⟩
    have hA := hgap y hyU
    have hneg : α - θ * y < 0 := by linarith
    have hfirst := quadHalfLineValue_neg_first_order (α - θ * y) β hβ hneg
    rw [← mul_sub, norm_mul]
    have hn1 : ‖((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))‖ ≤ K ^ j := by
      rw [norm_mul, quadOuter_cubic_phase_normLin η, mul_one, norm_pow, Complex.norm_real,
        Real.norm_eq_abs, abs_of_pos hy0]
      exact pow_le_pow_left₀ hy0.le hyK j
    have hs : g / (2 * β) ≤ -(α - θ * y) / (2 * β) :=
      div_le_div_of_nonneg_right (by linarith) (by positivity)
    have hs3 : (g / (2 * β)) ^ 3 ≤ (-(α - θ * y) / (2 * β)) ^ 3 :=
      pow_le_pow_left₀ (by positivity) hs 3
    have hbound : 2 * (1 / (4 * Real.pi * β) ^ 2) / (-(α - θ * y) / (2 * β)) ^ 3 ≤
        2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3 :=
      div_le_div_of_nonneg_left (by positivity) (by positivity) hs3
    have h2 : ‖quadHalfLineValue (α - θ * y) β - quadLeadingTerm α θ y‖ ≤
        2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3 := by
      unfold quadLeadingTerm
      exact hfirst.trans hbound
    exact mul_le_mul hn1 h2 (norm_nonneg _) (by positivity)
  have := intervalIntegral.norm_integral_le_of_norm_le_const hpt
  rw [abs_of_nonneg (by linarith)] at this
  linarith [this]


/-- **Leading-term replacement on an outer piece, positive side.** -/
theorem quadOuter_leadingPos_replaceLin (η : ℝ) (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b g : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) (hg : 0 < g)
    (hgap : ∀ y ∈ Set.uIcc a b, g ≤ α - θ * y) :
    ‖(∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadLeadingTermPos α β θ y‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) * (b - a) := by
  have hfac : Continuous fun y : ℝ =>
      ((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) := by
    fun_prop
  have hV : Continuous fun y : ℝ => quadHalfLineValue (α - θ * y) β :=
    (quadHalfLineValue_continuous β).comp (by fun_prop)
  have hL := quadLeadingTermPos_continuousOn α β θ a b g hg hgap
  have hI1 : IntervalIntegrable (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β) MeasureTheory.volume a b :=
    (hfac.mul hV).intervalIntegrable a b
  have hI2 : IntervalIntegrable (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        quadLeadingTermPos α β θ y) MeasureTheory.volume a b :=
    (hfac.continuousOn.mul hL).intervalIntegrable
  rw [← intervalIntegral.integral_sub hI1 hI2]
  have hpt : ∀ y ∈ Set.uIoc a b,
      ‖(((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
          quadHalfLineValue (α - θ * y) β -
        (((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
          quadLeadingTermPos α β θ y‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) := by
    intro y hy
    rw [Set.uIoc_of_le hab] at hy
    have hy0 : 0 < y := lt_of_le_of_lt ha hy.1
    have hyK : y ≤ K := hy.2.trans hbK
    have hyU : y ∈ Set.uIcc a b := by
      rw [Set.uIcc_of_le hab]; exact ⟨hy.1.le, hy.2⟩
    have hA := hgap y hyU
    have hpos : 0 < α - θ * y := by linarith
    have hfirst := quadHalfLineValue_pos_first_order (α - θ * y) β hβ hpos
    rw [← mul_sub, norm_mul]
    have hn1 : ‖((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))‖ ≤ K ^ j := by
      rw [norm_mul, quadOuter_cubic_phase_normLin η, mul_one, norm_pow, Complex.norm_real,
        Real.norm_eq_abs, abs_of_pos hy0]
      exact pow_le_pow_left₀ hy0.le hyK j
    have hs : g / (2 * β) ≤ (α - θ * y) / (2 * β) :=
      div_le_div_of_nonneg_right hA (by positivity)
    have hs3 : (g / (2 * β)) ^ 3 ≤ ((α - θ * y) / (2 * β)) ^ 3 :=
      pow_le_pow_left₀ (by positivity) hs 3
    have hbound : 2 * (1 / (4 * Real.pi * β) ^ 2) / ((α - θ * y) / (2 * β)) ^ 3 ≤
        2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3 :=
      div_le_div_of_nonneg_left (by positivity) (by positivity) hs3
    have h2 : ‖quadHalfLineValue (α - θ * y) β - quadLeadingTermPos α β θ y‖ ≤
        2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3 := by
      unfold quadLeadingTermPos
      exact hfirst.trans hbound
    exact mul_le_mul hn1 h2 (norm_nonneg _) (by positivity)
  have := intervalIntegral.norm_integral_le_of_norm_le_const hpt
  rw [abs_of_nonneg (by linarith)] at this
  linarith [this]



theorem quadOuter_pos_reduce_to_airyLin (η : ℝ) (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b g : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) (hg : 0 < g)
    (hgap : ∀ y ∈ Set.uIcc a b, g ≤ α - θ * y) :
    ‖(∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) * (b - a) +
        K ^ j * (1 / (2 * Real.pi * g)) * (b - a) := by
  set f : ℝ → ℂ := fun y =>
    ((y : ℂ) ^ j) *
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) with hf
  set T : ℝ → ℂ := fun y =>
    2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β with hT
  set S : ℝ → ℂ := fun y =>
    1 / (2 * (Real.pi : ℂ) * Complex.I * (((α - θ * y : ℝ)) : ℂ)) with hS
  have hfc : Continuous f := by rw [hf]; fun_prop
  have hTc : Continuous T := by rw [hT]; fun_prop
  have hSc : ContinuousOn S (Set.uIcc a b) := by
    rw [hS]
    refine continuousOn_const.div (by fun_prop) fun y hy => ?_
    have h := hgap y hy
    have hne : (α - θ * y : ℝ) ≠ 0 := by linarith
    have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_pos.ne'
    have hne' : (((α - θ * y : ℝ)) : ℂ) ≠ 0 := by exact_mod_cast hne
    exact mul_ne_zero (mul_ne_zero (mul_ne_zero (by norm_num) hπ) Complex.I_ne_zero) hne'
  have hrep := quadOuter_leadingPos_replaceLin η α β θ c K j hβ hK a b g ha hab hbK hg hgap
  have hsm := quadOuter_smooth_integral_le α θ g (K ^ j) f a b hab hg (by positivity)
    (fun y hy => by
      have := hgap y hy
      rw [abs_of_pos (by linarith)]; exact this)
    (fun y hy => by
      have hy0 : 0 ≤ y := by
        rw [Set.uIcc_of_le hab] at hy; exact ha.trans hy.1
      have hyK : y ≤ K := by
        rw [Set.uIcc_of_le hab] at hy; exact hy.2.trans hbK
      rw [hf]
      show ‖((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))‖ ≤ K ^ j
      rw [norm_mul, quadOuter_cubic_phase_normLin η, mul_one, norm_pow, Complex.norm_real,
        Real.norm_eq_abs, abs_of_nonneg hy0]
      exact pow_le_pow_left₀ hy0 hyK j)
  have hI1 : IntervalIntegrable (fun y => f y * T y) MeasureTheory.volume a b :=
    (hfc.mul hTc).intervalIntegrable a b
  have hI2 : IntervalIntegrable (fun y => f y * S y) MeasureTheory.volume a b :=
    (hfc.continuousOn.mul hSc).intervalIntegrable
  have hL : (∫ y in a..b, f y * quadLeadingTermPos α β θ y) =
      (∫ y in a..b, f y * T y) - ∫ y in a..b, f y * S y := by
    rw [← intervalIntegral.integral_sub hI1 hI2]
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    simp only [quadLeadingTermPos, hT, hS, mul_sub]
  have hsplit :
      (∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
          (∫ y in a..b, f y * T y) =
        ((∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
          ∫ y in a..b, f y * quadLeadingTermPos α β θ y) -
        ∫ y in a..b, f y * S y := by
    rw [hL]; ring
  show ‖(∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
      ∫ y in a..b, f y * T y‖ ≤ _
  rw [hsplit]
  calc
    _ ≤ ‖(∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
          ∫ y in a..b, f y * quadLeadingTermPos α β θ y‖ +
        ‖∫ y in a..b, f y * S y‖ := norm_sub_le _ _
    _ ≤ _ := by
      have h1 : ‖(∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
          ∫ y in a..b, f y * quadLeadingTermPos α β θ y‖ ≤
          K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) * (b - a) := hrep
      have h2 : ‖∫ y in a..b, f y * S y‖ ≤
          K ^ j * (1 / (2 * Real.pi * g)) * (b - a) := hsm
      linarith



theorem quadOuter_neg_piece_smallLin (η : ℝ) (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b g : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) (hg : 0 < g)
    (hgap : ∀ y ∈ Set.uIcc a b, α - θ * y ≤ -g) :
    ‖∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β‖ ≤
      K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) * (b - a) +
        K ^ j * (1 / (2 * Real.pi * g)) * (b - a) := by
  set f : ℝ → ℂ := fun y =>
    ((y : ℂ) ^ j) *
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) with hf
  set S : ℝ → ℂ := fun y =>
    1 / (2 * (Real.pi : ℂ) * Complex.I * (((α - θ * y : ℝ)) : ℂ)) with hS
  have hrep := quadOuter_leading_replaceLin η α β θ c K j hβ hK a b g ha hab hbK hg hgap
  have hsm := quadOuter_smooth_integral_le α θ g (K ^ j) f a b hab hg (by positivity)
    (fun y hy => le_abs.mpr (Or.inr (by have := hgap y hy; linarith)))
    (fun y hy => by
      have hy0 : 0 ≤ y := by
        rw [Set.uIcc_of_le hab] at hy; exact ha.trans hy.1
      have hyK : y ≤ K := by
        rw [Set.uIcc_of_le hab] at hy; exact hy.2.trans hbK
      rw [hf]
      show ‖((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))‖ ≤ K ^ j
      rw [norm_mul, quadOuter_cubic_phase_normLin η, mul_one, norm_pow, Complex.norm_real,
        Real.norm_eq_abs, abs_of_nonneg hy0]
      exact pow_le_pow_left₀ hy0 hyK j)
  have hL : (∫ y in a..b, f y * quadLeadingTerm α θ y) = -∫ y in a..b, f y * S y := by
    rw [← intervalIntegral.integral_neg]
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    simp only [quadLeadingTerm, hS, Complex.ofReal_neg, mul_neg, div_neg]
  have hL' : ‖∫ y in a..b, f y * quadLeadingTerm α θ y‖ ≤
      K ^ j * (1 / (2 * Real.pi * g)) * (b - a) := by
    rw [hL, norm_neg]; exact hsm
  show ‖∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β‖ ≤ _
  calc
    _ = ‖((∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
          ∫ y in a..b, f y * quadLeadingTerm α θ y) +
        ∫ y in a..b, f y * quadLeadingTerm α θ y‖ := by rw [sub_add_cancel]
    _ ≤ ‖(∫ y in a..b, f y * quadHalfLineValue (α - θ * y) β) -
          ∫ y in a..b, f y * quadLeadingTerm α θ y‖ +
        ‖∫ y in a..b, f y * quadLeadingTerm α θ y‖ := norm_add_le _ _
    _ ≤ _ := add_le_add hrep hL'



theorem quadOuter_trivial_piece_leLin (η : ℝ) (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K) :
    ‖∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β‖ ≤
      K ^ j * (4 / Real.sqrt β) * (b - a) := by
  have hB : ∀ y ∈ Set.uIoc a b,
      ‖(((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β‖ ≤ K ^ j * (4 / Real.sqrt β) := by
    intro y hy
    rw [Set.uIoc_of_le hab] at hy
    have hy0 : 0 ≤ y := ha.trans hy.1.le
    have hyK : y ≤ K := hy.2.trans hbK
    rw [norm_mul]
    have h1 : ‖((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))‖ ≤ K ^ j := by
      rw [norm_mul, quadOuter_cubic_phase_normLin η, mul_one, norm_pow, Complex.norm_real,
        Real.norm_eq_abs, abs_of_nonneg hy0]
      exact pow_le_pow_left₀ hy0 hyK j
    exact mul_le_mul h1 (quadHalfLineValue_norm_le _ β hβ) (norm_nonneg _) (pow_nonneg hK j)
  have := intervalIntegral.norm_integral_le_of_norm_le_const hB
  rw [abs_of_nonneg (sub_nonneg.mpr hab)] at this
  calc _ ≤ _ := this
    _ = _ := by ring



/-- Abstract additivity step. -/
theorem outer_three_piece_splitLin (η : ℝ) (F G : ℝ → ℂ) (a b c d : ℝ)
    (hab : a ≤ b) (hbc : b ≤ c) (hcd : c ≤ d)
    (h1 : IntervalIntegrable F volume a b) (h2 : IntervalIntegrable F volume b c)
    (h3 : IntervalIntegrable F volume c d) :
    ‖(∫ y in a..d, F y) - ∫ y in c..d, G y‖ ≤
      ‖∫ y in a..b, F y‖ + ‖∫ y in b..c, F y‖ +
        ‖(∫ y in c..d, F y) - ∫ y in c..d, G y‖ := by
  have e1 : (∫ y in a..c, F y) = (∫ y in a..b, F y) + ∫ y in b..c, F y :=
    (intervalIntegral.integral_add_adjacent_intervals h1 h2).symm
  have h12 : IntervalIntegrable F volume a c := h1.trans h2
  have e2 : (∫ y in a..d, F y) = (∫ y in a..c, F y) + ∫ y in c..d, F y :=
    (intervalIntegral.integral_add_adjacent_intervals h12 h3).symm
  have e3 : (∫ y in a..d, F y) - ∫ y in c..d, G y =
      ((∫ y in a..b, F y) + ∫ y in b..c, F y) +
        ((∫ y in c..d, F y) - ∫ y in c..d, G y) := by
    rw [e2, e1]; ring
  rw [e3]
  refine (norm_add_le _ _).trans ?_
  have := norm_add_le (∫ y in a..b, F y) (∫ y in b..c, F y)
  linarith [norm_nonneg ((∫ y in c..d, F y) - ∫ y in c..d, G y)]


theorem quadOuter_three_pieceLin (η : ℝ) (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b b' d g₁ g₂ : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbb' : b ≤ b') (hb'd : b' ≤ d)
    (hdK : d ≤ K) (hg₁ : 0 < g₁) (hg₂ : 0 < g₂)
    (hneg : ∀ y ∈ Set.uIcc a b, α - θ * y ≤ -g₁)
    (hpos : ∀ y ∈ Set.uIcc b' d, g₂ ≤ α - θ * y) :
    ‖(∫ y in a..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in b'..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g₁ / (2 * β)) ^ 3) * (b - a) +
        K ^ j * (1 / (2 * Real.pi * g₁)) * (b - a)) +
      K ^ j * (4 / Real.sqrt β) * (b' - b) +
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g₂ / (2 * β)) ^ 3) * (d - b') +
        K ^ j * (1 / (2 * Real.pi * g₂)) * (d - b')) := by
  have hsplit := outer_three_piece_splitLin η
    (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β)
    (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β))
    a b b' d hab hbb' hb'd
    (quadOuterExact_intervalIntegrableLin η α β θ c j a b)
    (quadOuterExact_intervalIntegrableLin η α β θ c j b b')
    (quadOuterExact_intervalIntegrableLin η α β θ c j b' d)
  have hn := quadOuter_neg_piece_smallLin η α β θ c K j hβ hK a b g₁ ha hab (hbb'.trans (hb'd.trans hdK))
    hg₁ hneg
  have ht := quadOuter_trivial_piece_leLin η α β θ c K j hβ hK b b' (ha.trans hab) hbb'
    (hb'd.trans hdK)
  have hp := quadOuter_pos_reduce_to_airyLin η α β θ c K j hβ hK b' d g₂
    ((ha.trans hab).trans hbb') hb'd hdK hg₂ hpos
  refine hsplit.trans ?_
  linarith


/-- Mirror of `outer_three_piece_splitLin η`: the main term lives on the first piece. -/
theorem outer_three_piece_split_revLin (η : ℝ) (F G : ℝ → ℂ) (a b c d : ℝ)
    (h1 : IntervalIntegrable F volume a b) (h2 : IntervalIntegrable F volume b c)
    (h3 : IntervalIntegrable F volume c d) :
    ‖(∫ y in a..d, F y) - ∫ y in a..b, G y‖ ≤
      ‖(∫ y in a..b, F y) - ∫ y in a..b, G y‖ + ‖∫ y in b..c, F y‖ +
        ‖∫ y in c..d, F y‖ := by
  have h23 : IntervalIntegrable F volume b d := h2.trans h3
  have e1 : (∫ y in a..d, F y) = (∫ y in a..b, F y) + ∫ y in b..d, F y :=
    (intervalIntegral.integral_add_adjacent_intervals h1 h23).symm
  have e2 : (∫ y in b..d, F y) = (∫ y in b..c, F y) + ∫ y in c..d, F y :=
    (intervalIntegral.integral_add_adjacent_intervals h2 h3).symm
  have e3 : (∫ y in a..d, F y) - ∫ y in a..b, G y =
      ((∫ y in a..b, F y) - ∫ y in a..b, G y) +
        ((∫ y in b..c, F y) + ∫ y in c..d, F y) := by
    rw [e1, e2]; ring
  rw [e3]
  refine (norm_add_le _ _).trans ?_
  have := norm_add_le (∫ y in b..c, F y) (∫ y in c..d, F y)
  linarith [norm_nonneg ((∫ y in a..b, F y) - ∫ y in a..b, G y)]


/-- Orientation `θ > 0`: the `α-θy ≥ g₂` piece comes first, the negative piece last. -/
theorem quadOuter_three_piece_revLin (η : ℝ) (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (a b b' d g₁ g₂ : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hbb' : b ≤ b') (hb'd : b' ≤ d)
    (hdK : d ≤ K) (hg₁ : 0 < g₁) (hg₂ : 0 < g₂)
    (hpos : ∀ y ∈ Set.uIcc a b, g₂ ≤ α - θ * y)
    (hneg : ∀ y ∈ Set.uIcc b' d, α - θ * y ≤ -g₁) :
    ‖(∫ y in a..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in a..b,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g₂ / (2 * β)) ^ 3) * (b - a) +
        K ^ j * (1 / (2 * Real.pi * g₂)) * (b - a)) +
      K ^ j * (4 / Real.sqrt β) * (b' - b) +
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g₁ / (2 * β)) ^ 3) * (d - b') +
        K ^ j * (1 / (2 * Real.pi * g₁)) * (d - b')) := by
  have hsplit := outer_three_piece_split_revLin η
    (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β)
    (fun y : ℝ =>
      (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β))
    a b b' d
    (quadOuterExact_intervalIntegrableLin η α β θ c j a b)
    (quadOuterExact_intervalIntegrableLin η α β θ c j b b')
    (quadOuterExact_intervalIntegrableLin η α β θ c j b' d)
  have hp := quadOuter_pos_reduce_to_airyLin η α β θ c K j hβ hK a b g₂ ha hab
    (hbb'.trans (hb'd.trans hdK)) hg₂ hpos
  have ht := quadOuter_trivial_piece_leLin η α β θ c K j hβ hK b b' (ha.trans hab) hbb'
    (hb'd.trans hdK)
  have hn := quadOuter_neg_piece_smallLin η α β θ c K j hβ hK b' d g₁
    (((ha.trans hab).trans hbb')) hb'd hdK hg₁ hneg
  refine hsplit.trans ?_
  linarith



theorem quadOuter_linear_split_posθLin (η : ℝ) (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hθ : 0 < θ) (g a d : ℝ) (hg : 0 < g) (ha : 0 ≤ a)
    (hab : a ≤ (α - g) / θ) (hbd : (α + g) / θ ≤ d) (hdK : d ≤ K) :
    ‖(∫ y in a..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in a..(α - g) / θ,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) *
          ((α - g) / θ - a) +
        K ^ j * (1 / (2 * Real.pi * g)) * ((α - g) / θ - a)) +
      K ^ j * (4 / Real.sqrt β) * ((α + g) / θ - (α - g) / θ) +
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) *
          (d - (α + g) / θ) +
        K ^ j * (1 / (2 * Real.pi * g)) * (d - (α + g) / θ)) := by
  have hmid : (α - g) / θ ≤ (α + g) / θ :=
    div_le_div_of_nonneg_right (by linarith) hθ.le
  refine quadOuter_three_piece_revLin η α β θ c K j hβ hK a ((α - g) / θ) ((α + g) / θ) d g g
    ha hab hmid hbd hdK hg hg ?_ ?_
  · intro y hy
    rw [Set.uIcc_of_le hab] at hy
    nlinarith [hy.2, (le_div_iff₀ hθ).mp hy.2]
  · intro y hy
    rw [Set.uIcc_of_le hbd] at hy
    nlinarith [hy.1, (div_le_iff₀ hθ).mp hy.1]


theorem quadOuter_linear_split_negθLin (η : ℝ) (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hθ : θ < 0) (g a d : ℝ) (hg : 0 < g) (ha : 0 ≤ a)
    (hab : a ≤ (α + g) / θ) (hbd : (α - g) / θ ≤ d) (hdK : d ≤ K) :
    ‖(∫ y in a..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in (α - g) / θ..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) *
          ((α + g) / θ - a) +
        K ^ j * (1 / (2 * Real.pi * g)) * ((α + g) / θ - a)) +
      K ^ j * (4 / Real.sqrt β) * ((α - g) / θ - (α + g) / θ) +
      (K ^ j * (2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3) *
          (d - (α - g) / θ) +
        K ^ j * (1 / (2 * Real.pi * g)) * (d - (α - g) / θ)) := by
  have hmid : (α + g) / θ ≤ (α - g) / θ :=
    div_le_div_of_nonpos_of_le hθ.le (by linarith)
  refine quadOuter_three_pieceLin η α β θ c K j hβ hK a ((α + g) / θ) ((α - g) / θ) d g g
    ha hab hmid hbd hdK hg hg ?_ ?_
  · intro y hy
    rw [Set.uIcc_of_le hab] at hy
    nlinarith [hy.2, (le_div_iff_of_neg hθ).mp hy.2]
  · intro y hy
    rw [Set.uIcc_of_le hbd] at hy
    nlinarith [hy.1, (div_le_iff_of_neg hθ).mp hy.1]


theorem quadOuter_linear_split_posθ_budgetLin (η : ℝ) (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β)
    (hK : 0 ≤ K) (hθ : 0 < θ) (g a d : ℝ) (hg : 0 < g) (ha : 0 ≤ a)
    (hab : a ≤ (α - g) / θ) (hbd : (α + g) / θ ≤ d) (hdK : d ≤ K) :
    ‖(∫ y in a..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in a..(α - g) / θ,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      2 * (K ^ j * quadOuterSideRate β g) * K +
        K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) := by
  refine (quadOuter_linear_split_posθLin η α β θ c K j hβ hK hθ g a d hg ha hab hbd hdK).trans ?_
  have hmid : (α + g) / θ - (α - g) / θ = 2 * g / |θ| := by
    rw [abs_of_pos hθ]
    field_simp
    ring
  have hmid0 : (α - g) / θ ≤ (α + g) / θ :=
    div_le_div_of_nonneg_right (by linarith) hθ.le
  have hx1 : (α - g) / θ - a ≤ K := by linarith
  have hx2 : d - (α + g) / θ ≤ K := by linarith
  have hR : 0 ≤ K ^ j * quadOuterSideRate β g :=
    mul_nonneg (pow_nonneg hK j) (quadOuterSideRate_nonneg β g hβ hg)
  have h1 := mul_le_mul_of_nonneg_left hx1 hR
  have h2 := mul_le_mul_of_nonneg_left hx2 hR
  rw [hmid]
  unfold quadOuterSideRate at h1 h2 hR ⊢
  linarith [h1, h2]


theorem quadOuter_linear_split_negθ_budgetLin (η : ℝ) (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β)
    (hK : 0 ≤ K) (hθ : θ < 0) (g a d : ℝ) (hg : 0 < g) (ha : 0 ≤ a)
    (hab : a ≤ (α + g) / θ) (hbd : (α - g) / θ ≤ d) (hdK : d ≤ K) :
    ‖(∫ y in a..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in (α - g) / θ..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      2 * (K ^ j * quadOuterSideRate β g) * K +
        K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) := by
  refine (quadOuter_linear_split_negθLin η α β θ c K j hβ hK hθ g a d hg ha hab hbd hdK).trans ?_
  have hmid : (α - g) / θ - (α + g) / θ = 2 * g / |θ| := by
    rw [abs_of_neg hθ]
    field_simp
    ring
  have hmid0 : (α + g) / θ ≤ (α - g) / θ :=
    div_le_div_of_nonpos_of_le hθ.le (by linarith)
  have hx1 : (α + g) / θ - a ≤ K := by linarith
  have hx2 : d - (α - g) / θ ≤ K := by linarith
  have hR : 0 ≤ K ^ j * quadOuterSideRate β g :=
    mul_nonneg (pow_nonneg hK j) (quadOuterSideRate_nonneg β g hβ hg)
  have h1 := mul_le_mul_of_nonneg_left hx1 hR
  have h2 := mul_le_mul_of_nonneg_left hx2 hR
  rw [hmid]
  unfold quadOuterSideRate at h1 h2 hR ⊢
  linarith [h1, h2]



theorem quadOuter_mainTerm_ptLin (η : ℝ) (α β θ c : ℝ) (hβ : β ≠ 0) (j : ℕ) (y : ℝ) :
    (((y : ℂ) ^ j) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
      (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β) =
    2 * fresnelInf β *
      airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y := by
  unfold airyPhaseTerm
  have hβc : (β : ℂ) ≠ 0 := by exact_mod_cast hβ
  have hexp :
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * (y : ℂ) ^ 3 + (((θ ^ 2 / (4 * β) : ℝ)) : ℂ) * (y : ℂ) ^ 2 +
          ((((η + -(α * θ) / (2 * β)) : ℝ)) : ℂ) * (y : ℂ) + (((α ^ 2 / (4 * β) : ℝ)) : ℂ))) := by
    rw [← Complex.exp_add]
    congr 1
    push_cast
    field_simp
    ring
  calc
    _ = ((y : ℂ) ^ j) * (Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ))) * (2 * fresnelInf β) := by ring
    _ = _ := by
      rw [hexp]
      ring


theorem quadOuter_mainTerm_integralLin (η : ℝ) (α β θ c : ℝ) (hβ : β ≠ 0) (j : ℕ) (a b : ℝ) :
    ∫ y in a..b,
        (((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
          (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
              ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β) =
      2 * fresnelInf β *
        ∫ y in a..b,
          airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y := by
  rw [← intervalIntegral.integral_const_mul]
  exact intervalIntegral.integral_congr (fun y _ => quadOuter_mainTerm_ptLin η α β θ c hβ j y)


end ThreeTen
end DirichletDivisor
