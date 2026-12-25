module

public import DirichletDivisor.FrequencyLocalized.QuadOuterPolyGlue
public import DirichletDivisor.FrequencyLocalized.QuadPieceSplit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Outer integral over `N` equal `x`-pieces

`∫_0^K y^j e(cy³+ηy) ∫_0^{Nh} F(x) quadPhase(α-θy,β)(x) dx dy` equals
`∑_i C_i ∫_0^K y^j e(cy³+(η-θ s_i) y) ∫_0^h F(s_i+x) quadPhase((α-2βs_i)-θy,β)(x) dx dy`
with `s_i = i h`, `C_i = e(α s_i - β s_i²)`; each piece is fed to `quadOuter_poly_glue`
with `(η, α) ↦ (η-θ s_i, α-2β s_i)`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem continuous_inner_quad (G : ℝ → ℂ) (hG : Continuous G) (A β θ h : ℝ) :
    Continuous fun y : ℝ => ∫ x in (0 : ℝ)..h, G x * quadPhase (A - θ * y) β (x : ℂ) := by
  have hjoint : Continuous (Function.uncurry fun (y x : ℝ) =>
      G x * quadPhase (A - θ * y) β (x : ℂ)) := by
    have : Continuous fun q : ℝ × ℝ => G q.2 := hG.comp continuous_snd
    refine this.mul ?_
    unfold quadPhase
    fun_prop
  exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' hjoint 0 h

theorem outer_pieces_glue (η α β θ c h K ε : ℝ) (hβ : β ≠ 0) (hh : 0 ≤ h) (hK : 0 ≤ K)
    (F : ℝ → ℂ) (hF : Continuous F) (N : ℕ) (d : ℕ → ℕ) (p : ℕ → ℕ → ℂ)
    (hε : ∀ i < N, ∀ x ∈ Set.Icc (0 : ℝ) h,
      ‖F (i * h + x) - ∑ r ∈ Finset.range (d i), p i r * (x : ℂ) ^ r‖ ≤ ε) (j : ℕ) :
    ‖(∫ y in (0 : ℝ)..K, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        ∫ x in (0 : ℝ)..(N * h), F x * quadPhase (α - θ * y) β (x : ℂ)) -
      ∑ i ∈ Finset.range N,
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((α * (i * h) - β * (i * h) ^ 2 : ℝ) : ℂ)) *
          ∑ r ∈ Finset.range (d i), p i r *
            quadPowInt (η - θ * (i * h)) (α - 2 * β * (i * h)) β θ c h K r j‖ ≤
      N * (ε * h * K ^ (j + 1)) := by
  set Ci : ℕ → ℂ := fun i => Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((α * (i * h) - β * (i * h) ^ 2 : ℝ) : ℂ)) with hCi
  set G : ℕ → ℝ → ℂ := fun i y => (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + ((η - θ * (i * h) : ℝ) : ℂ) * (y : ℂ)))) *
        ∫ x in (0 : ℝ)..h, F (i * h + x) *
          quadPhase ((α - 2 * β * (i * h)) - θ * y) β (x : ℂ) with hG
  have hGc : ∀ i : ℕ, Continuous (G i) := by
    intro i
    refine Continuous.mul (by fun_prop) ?_
    exact continuous_inner_quad (fun x => F (i * h + x)) (by fun_prop) _ _ _ _
  -- pointwise decomposition of the integrand
  have hpt : ∀ y : ℝ, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        ∫ x in (0 : ℝ)..(N * h), F x * quadPhase (α - θ * y) β (x : ℂ) =
      ∑ i ∈ Finset.range N, Ci i * G i y := by
    intro y
    rw [weighted_split_pieces F hF (α - θ * y) β h N, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [hCi, hG]
    have e : (Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            (((α - θ * y) * (i * h) - β * (i * h) ^ 2 : ℝ) : ℂ))) =
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((α * (i * h) - β * (i * h) ^ 2 : ℝ) : ℂ)) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((-(θ * (i * h)) : ℝ) : ℂ) * (y : ℂ)) := by
      rw [← Complex.exp_add]; congr 1; push_cast; ring
    have e2 : Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((-(θ * (i * h)) : ℝ) : ℂ) * (y : ℂ)) =
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + ((η - θ * (i * h) : ℝ) : ℂ) * (y : ℂ))) := by
      rw [← Complex.exp_add]; congr 1; push_cast; ring
    have e3 : ∀ x : ℝ, quadPhase (α - θ * y - 2 * β * (i * h)) β (x : ℂ) =
        quadPhase ((α - 2 * β * (i * h)) - θ * y) β (x : ℂ) := fun x => by
      rw [show α - θ * y - 2 * β * (i * h) = (α - 2 * β * (i * h)) - θ * y by ring]
    simp only [e3, e]
    calc _ = (Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((α * (i * h) - β * (i * h) ^ 2 : ℝ) : ℂ))) *
          ((((y : ℂ) ^ j) * (Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ))) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((-(θ * (i * h)) : ℝ) : ℂ) * (y : ℂ)))) *
          ∫ x in (0 : ℝ)..h, F (i * h + x) *
            quadPhase ((α - 2 * β * (i * h)) - θ * y) β (x : ℂ)) := by ring
      _ = _ := by rw [e2]
  have hsum : (∫ y in (0 : ℝ)..K, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        ∫ x in (0 : ℝ)..(N * h), F x * quadPhase (α - θ * y) β (x : ℂ)) =
      ∑ i ∈ Finset.range N, Ci i * ∫ y in (0 : ℝ)..K, G i y := by
    rw [intervalIntegral.integral_congr (fun y _ => hpt y),
      intervalIntegral.integral_finsetSum
        (fun i _ => ((hGc i).const_mul (Ci i)).intervalIntegrable _ _)]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [intervalIntegral.integral_const_mul]
  rw [hsum, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  calc ∑ i ∈ Finset.range N, ‖(Ci i * ∫ y in (0 : ℝ)..K, G i y) -
        Ci i * ∑ r ∈ Finset.range (d i), p i r *
          quadPowInt (η - θ * (i * h)) (α - 2 * β * (i * h)) β θ c h K r j‖
      ≤ ∑ i ∈ Finset.range N, ε * h * K ^ (j + 1) := by
        refine Finset.sum_le_sum fun i hi => ?_
        rw [← mul_sub, norm_mul]
        have hn : ‖Ci i‖ = 1 := by
          simp only [hCi]
          have e0 : 2 * (Real.pi : ℂ) * Complex.I * ((α * (i * h) - β * (i * h) ^ 2 : ℝ) : ℂ) =
              ((2 * Real.pi * (α * (i * h) - β * (i * h) ^ 2) : ℝ) : ℂ) * Complex.I := by
            push_cast; ring
          rw [e0, Complex.norm_exp_ofReal_mul_I]
        rw [hn, one_mul]
        exact quadOuter_poly_glue (η - θ * (i * h)) (α - 2 * β * (i * h)) β θ c h K ε hβ hh hK
          (p i) (d i) (fun x => F (i * h + x)) (by fun_prop)
          (fun x hx => hε i (Finset.mem_range.mp hi) x hx) j
    _ = N * (ε * h * K ^ (j + 1)) := by simp

end ThreeTen
end DirichletDivisor
