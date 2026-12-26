module

public import DirichletDivisor.FrequencyLocalized.QuadWindowExact
public import DirichletDivisor.FrequencyLocalized.QuadOuterLin

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.5, `β ≥ L` regime: reduction to Airy integrals without contour rotation

The exact window identity writes the outer integrand as
`wt₀(y)·V(α-θy,β) - C·wt_η(y)·V(α'-θy,β)` with `α' = α-2βw`, `η = -θw`,
`C = e(αw-βw²)`.  Each half-line term is handled by the (linear-phase) outer pipeline.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

theorem quadWindow_phase_key (η : ℝ) (α θ β c w y : ℝ) :
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + ((η : ℝ) : ℂ) * (y : ℂ))) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((α - θ * y) * w - β * w ^ 2 : ℝ) : ℂ)) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + (((η - θ * w) : ℝ) : ℂ) * (y : ℂ))) := by
  rw [← Complex.exp_add, ← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem quadWindow_integrand (η : ℝ) (α β θ c w : ℝ) (hβ : 0 < β) (j : ℕ) (y : ℝ) :
    quadOuterTermLin η α β θ c w j y =
      (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + ((η : ℝ) : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β -
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
        ((((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (y : ℂ) ^ 3 + (((η - θ * w) : ℝ) : ℂ) * (y : ℂ)))) *
          quadHalfLineValue ((α - 2 * β * w) - θ * y) β) := by
  unfold quadOuterTermLin
  rw [quad_window_exact (α - θ * y) β w hβ]
  have h2 : α - θ * y - 2 * β * w = (α - 2 * β * w) - θ * y := by ring
  rw [h2]
  have key := quadWindow_phase_key η α θ β c w y
  linear_combination
    (-(quadHalfLineValue ((α - 2 * β * w) - θ * y) β) * ((y : ℂ) ^ j)) * key

theorem quadWindow_integrand_integrable (η : ℝ) (α β θ c w : ℝ) (j : ℕ) (a b : ℝ) :
    IntervalIntegrable (fun y : ℝ => (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + ((η : ℝ) : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β) MeasureTheory.volume a b := by
  have hV : Continuous fun y : ℝ => quadHalfLineValue (α - θ * y) β :=
    (quadHalfLineValue_continuous β).comp (by fun_prop)
  have hfac : Continuous fun y : ℝ => ((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) *
      Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + ((η : ℝ) : ℂ) * (y : ℂ))) := by fun_prop
  exact (hfac.mul hV).intervalIntegrable a b

theorem quadWindow_integrand_integrable' (α β θ c η : ℝ) (j : ℕ) (a b : ℝ) :
    IntervalIntegrable (fun y : ℝ => (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + ((η : ℝ) : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β) MeasureTheory.volume a b := by
  have hV : Continuous fun y : ℝ => quadHalfLineValue (α - θ * y) β :=
    (quadHalfLineValue_continuous β).comp (by fun_prop)
  have hfac : Continuous fun y : ℝ => ((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) *
      Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + ((η : ℝ) : ℂ) * (y : ℂ))) := by fun_prop
  exact (hfac.mul hV).intervalIntegrable a b

/-- Integral form of the window decomposition. -/
theorem quadWindow_integral_split (η : ℝ) (α β θ c w : ℝ) (hβ : 0 < β) (j : ℕ) (a d : ℝ) :
    (∫ y in a..d, quadOuterTermLin η α β θ c w j y) =
      (∫ y in a..d, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + ((η : ℝ) : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β) -
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
        ∫ y in a..d, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (y : ℂ) ^ 3 + (((η - θ * w) : ℝ) : ℂ) * (y : ℂ)))) *
          quadHalfLineValue ((α - 2 * β * w) - θ * y) β := by
  rw [intervalIntegral.integral_congr (fun y _ => quadWindow_integrand η α β θ c w hβ j y),
    intervalIntegral.integral_sub (quadWindow_integrand_integrable η α β θ c w j a d),
    intervalIntegral.integral_const_mul]
  exact (quadWindow_integrand_integrable' (α - 2 * β * w) β θ c ((η - θ * w)) j a d).const_mul _

/-- **Lemma 5.5 reduced form, `θ > 0`, no contour rotation.** -/
theorem quadWindow_pos_reduce (η : ℝ) (α β θ c K w : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hθ : 0 < θ) (g1 g2 a d : ℝ) (hg1 : 0 < g1) (hg2 : 0 < g2) (ha : 0 ≤ a)
    (hab1 : a ≤ (α - g1) / θ) (hbd1 : (α + g1) / θ ≤ d)
    (hab2 : a ≤ ((α - 2 * β * w) - g2) / θ) (hbd2 : ((α - 2 * β * w) + g2) / θ ≤ d)
    (hdK : d ≤ K) :
    ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) -
        ((2 * fresnelInf β *
            (∫ y in a..(α - g1) / θ,
              airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y)) -
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
            (2 * fresnelInf β *
              (∫ y in a..((α - 2 * β * w) - g2) / θ,
                airyPhaseTerm c (θ ^ 2 / (4 * β))
                  (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
                  ((α - 2 * β * w) ^ 2 / (4 * β)) j y)))‖ ≤
      (2 * (K ^ j * quadOuterSideRate β g1) * K + K ^ j * (4 / Real.sqrt β) * (2 * g1 / |θ|)) +
      (2 * (K ^ j * quadOuterSideRate β g2) * K + K ^ j * (4 / Real.sqrt β) * (2 * g2 / |θ|)) := by
  have h1 := quadOuter_linear_split_posθ_budgetLin η α β θ c K j hβ hK hθ g1 a d hg1 ha hab1 hbd1 hdK
  have h2 := quadOuter_linear_split_posθ_budgetLin ((η - θ * w)) (α - 2 * β * w) β θ c K j hβ hK hθ
    g2 a d hg2 ha hab2 hbd2 hdK
  rw [quadOuter_mainTerm_integralLin η α β θ c hβ.ne' j a ((α - g1) / θ)] at h1
  rw [quadOuter_mainTerm_integralLin ((η - θ * w)) (α - 2 * β * w) β θ c hβ.ne' j a
    (((α - 2 * β * w) - g2) / θ)] at h2
  rw [quadWindow_integral_split η α β θ c w hβ j a d]
  set E := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) with hE
  have hEn : ‖E‖ = 1 := by
    have := lin_exp_norm (α * w - β * w ^ 2) 1
    push_cast at this
    simpa [hE] using this
  set I1 := ∫ y in a..d, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + ((η : ℝ) : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β
  set I2 := ∫ y in a..d, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (y : ℂ) ^ 3 + (((η - θ * w) : ℝ) : ℂ) * (y : ℂ)))) *
          quadHalfLineValue ((α - 2 * β * w) - θ * y) β
  set M1 := 2 * fresnelInf β *
            ∫ y in a..(α - g1) / θ,
              airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y
  set M2 := 2 * fresnelInf β *
              ∫ y in a..((α - 2 * β * w) - g2) / θ,
                airyPhaseTerm c (θ ^ 2 / (4 * β))
                  (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
                  ((α - 2 * β * w) ^ 2 / (4 * β)) j y
  have hsplit : (I1 - E * I2) - (M1 - E * M2) = (I1 - M1) - E * (I2 - M2) := by ring
  rw [hsplit]
  refine (norm_sub_le _ _).trans ?_
  rw [norm_mul, hEn, one_mul]
  exact add_le_add h1 h2

/-- **Lemma 5.5 reduced form, `θ < 0`, no contour rotation.** -/
theorem quadWindow_neg_reduce (η : ℝ) (α β θ c K w : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hθ : θ < 0) (g1 g2 a d : ℝ) (hg1 : 0 < g1) (hg2 : 0 < g2) (ha : 0 ≤ a)
    (hab1 : a ≤ (α + g1) / θ) (hbd1 : (α - g1) / θ ≤ d)
    (hab2 : a ≤ ((α - 2 * β * w) + g2) / θ) (hbd2 : ((α - 2 * β * w) - g2) / θ ≤ d)
    (hdK : d ≤ K) :
    ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) -
        ((2 * fresnelInf β *
            (∫ y in (α - g1) / θ..d,
              airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y)) -
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
            (2 * fresnelInf β *
              (∫ y in ((α - 2 * β * w) - g2) / θ..d,
                airyPhaseTerm c (θ ^ 2 / (4 * β))
                  (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
                  ((α - 2 * β * w) ^ 2 / (4 * β)) j y)))‖ ≤
      (2 * (K ^ j * quadOuterSideRate β g1) * K + K ^ j * (4 / Real.sqrt β) * (2 * g1 / |θ|)) +
      (2 * (K ^ j * quadOuterSideRate β g2) * K + K ^ j * (4 / Real.sqrt β) * (2 * g2 / |θ|)) := by
  have h1 := quadOuter_linear_split_negθ_budgetLin η α β θ c K j hβ hK hθ g1 a d hg1 ha hab1 hbd1 hdK
  have h2 := quadOuter_linear_split_negθ_budgetLin ((η - θ * w)) (α - 2 * β * w) β θ c K j hβ hK hθ
    g2 a d hg2 ha hab2 hbd2 hdK
  rw [quadOuter_mainTerm_integralLin η α β θ c hβ.ne' j ((α - g1) / θ) d] at h1
  rw [quadOuter_mainTerm_integralLin ((η - θ * w)) (α - 2 * β * w) β θ c hβ.ne' j
    (((α - 2 * β * w) - g2) / θ) d] at h2
  rw [quadWindow_integral_split η α β θ c w hβ j a d]
  set E := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) with hE
  have hEn : ‖E‖ = 1 := by
    have := lin_exp_norm (α * w - β * w ^ 2) 1
    push_cast at this
    simpa [hE] using this
  set I1 := ∫ y in a..d, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + ((η : ℝ) : ℂ) * (y : ℂ)))) *
        quadHalfLineValue (α - θ * y) β
  set I2 := ∫ y in a..d, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (y : ℂ) ^ 3 + (((η - θ * w) : ℝ) : ℂ) * (y : ℂ)))) *
          quadHalfLineValue ((α - 2 * β * w) - θ * y) β
  set M1 := 2 * fresnelInf β *
            ∫ y in (α - g1) / θ..d,
              airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y
  set M2 := 2 * fresnelInf β *
              ∫ y in ((α - 2 * β * w) - g2) / θ..d,
                airyPhaseTerm c (θ ^ 2 / (4 * β))
                  (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
                  ((α - 2 * β * w) ^ 2 / (4 * β)) j y
  have hsplit : (I1 - E * I2) - (M1 - E * M2) = (I1 - M1) - E * (I2 - M2) := by ring
  rw [hsplit]
  refine (norm_sub_le _ _).trans ?_
  rw [norm_mul, hEn, one_mul]
  exact add_le_add h1 h2

/-- The budget the cut `g` satisfies: all `g`-dependent terms of the Lemma 5.5 error are `≤ ε/K²`. -/
def quadBudgetOK (β θ K g : ℝ) (j : ℕ) (ε : ℝ) : Prop :=
  2 * (K ^ j * quadOuterSideRate β g) * K + K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) ≤ ε / K ^ 2

/-- **Lemma 5.5 reduced form with explicit error `2ε/K²`** (`θ > 0`). -/
theorem quadWindow_pos_eps (η : ℝ) (α β θ c K w ε : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hε : 0 < ε) (hθ : 0 < θ) (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|)) :
    ∃ g : ℝ, 0 < g ∧ quadBudgetOK β θ K g j ε ∧ ∀ a d : ℝ,
      0 ≤ a → a ≤ (α - g) / θ → (α + g) / θ ≤ d →
      a ≤ ((α - 2 * β * w) - g) / θ → ((α - 2 * β * w) + g) / θ ≤ d → d ≤ K →
      ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) -
        ((2 * fresnelInf β *
            (∫ y in a..(α - g) / θ,
              airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y)) -
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
            (2 * fresnelInf β *
              (∫ y in a..((α - 2 * β * w) - g) / θ,
                airyPhaseTerm c (θ ^ 2 / (4 * β))
                  (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
                  ((α - 2 * β * w) ^ 2 / (4 * β)) j y)))‖ ≤ 2 * (ε / K ^ 2) := by
  obtain ⟨g, hg, hgβ, hb⟩ := quadOuter_budget_final β θ K ε j hβ hK hε hθ.ne' h4 hcond
  have hB : (2 * (K ^ j * quadOuterSideRate β g) * K + K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|)) ≤
      ε / K ^ 2 := (quadOuter_budget_le_simple β θ K g j hβ hK.le hg hgβ).trans hb
  refine ⟨g, hg, hB, fun a d ha hab1 hbd1 hab2 hbd2 hdK => ?_⟩
  have hmain := quadWindow_pos_reduce η α β θ c K w j hβ hK.le hθ g g a d hg hg ha hab1 hbd1 hab2 hbd2 hdK
  linarith [hmain, hB]

/-- **Lemma 5.5 reduced form with explicit error `2ε/K²`** (`θ < 0`). -/
theorem quadWindow_neg_eps (η : ℝ) (α β θ c K w ε : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hε : 0 < ε) (hθ : θ < 0) (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|)) :
    ∃ g : ℝ, 0 < g ∧ quadBudgetOK β θ K g j ε ∧ ∀ a d : ℝ,
      0 ≤ a → a ≤ (α + g) / θ → (α - g) / θ ≤ d →
      a ≤ ((α - 2 * β * w) + g) / θ → ((α - 2 * β * w) - g) / θ ≤ d → d ≤ K →
      ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) -
        ((2 * fresnelInf β *
            (∫ y in (α - g) / θ..d,
              airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y)) -
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
            (2 * fresnelInf β *
              (∫ y in ((α - 2 * β * w) - g) / θ..d,
                airyPhaseTerm c (θ ^ 2 / (4 * β))
                  (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
                  ((α - 2 * β * w) ^ 2 / (4 * β)) j y)))‖ ≤ 2 * (ε / K ^ 2) := by
  obtain ⟨g, hg, hgβ, hb⟩ := quadOuter_budget_final β θ K ε j hβ hK hε hθ.ne h4 hcond
  have hB : (2 * (K ^ j * quadOuterSideRate β g) * K + K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|)) ≤
      ε / K ^ 2 := (quadOuter_budget_le_simple β θ K g j hβ hK.le hg hgβ).trans hb
  refine ⟨g, hg, hB, fun a d ha hab1 hbd1 hab2 hbd2 hdK => ?_⟩
  have hmain := quadWindow_neg_reduce η α β θ c K w j hβ hK.le hθ g g a d hg hg ha hab1 hbd1 hab2 hbd2 hdK
  linarith [hmain, hB]

end ThreeTen
end DirichletDivisor
