module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Table

@[expose] public section

set_option linter.style.whitespace false

/-!
# The leading integral of a Phase 1 piece, with the `x`-integral inside

`Lead = ∫_u^v G(x) ∫_0^K (y/K)^j e(c y³ + x y) dy dx`.  By Fubini (everything is continuous on a
compact rectangle) it equals
`∫_0^K (y/K)^j e(c y³) · l53G G 0 y u v dy`,
the `y`-integral of the slope-one Lemma 5.3 objects `l53G G 0 y u v = ∫_u^v G(x) e(y x) dx` weighted by
the cubic phase.  This is the form in which the leading term meets the quadratic-sum evaluators.
-/

open intervalIntegral MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_lead_swap (G : ℝ → ℂ) (hG : Continuous G) (K j : ℕ) (c u v : ℝ) (huv : u ≤ v)
    (hK : (0 : ℝ) ≤ K) :
    (∫ x in u..v, G x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y)) =
      ∫ y in (0 : ℝ)..(K : ℝ),
        (((y / (K : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) * l53G G 0 y u v := by
  set F : ℝ → ℝ → ℂ := fun x y => G x * cubicIntegrand K j x c y with hF
  have hFc : Continuous (Function.uncurry F) := by
    have h1 : Continuous fun p : ℝ × ℝ => G p.1 := hG.comp continuous_fst
    have h2 : Continuous fun p : ℝ × ℝ => cubicIntegrand K j p.1 c p.2 :=
      (cubicIntegrand_joint_contDiff K j c 0).continuous
    exact h1.mul h2
  have hint : Integrable (Function.uncurry F)
      ((volume.restrict (Set.Ioc u v)).prod (volume.restrict (Set.Ioc (0 : ℝ) K))) := by
    rw [Measure.prod_restrict]
    have hc : IntegrableOn (Function.uncurry F) (Set.Icc u v ×ˢ Set.Icc (0 : ℝ) K)
        (volume.prod volume) :=
      hFc.continuousOn.integrableOn_compact (isCompact_Icc.prod isCompact_Icc)
    exact hc.mono_set (Set.prod_mono Set.Ioc_subset_Icc_self Set.Ioc_subset_Icc_self)
  have hswap := integral_integral_swap hint
  have e1 : (∫ x in Set.Ioc u v, G x * (∫ y in Set.Ioc (0 : ℝ) K, cubicIntegrand K j x c y)) =
      ∫ x in Set.Ioc u v, ∫ y in Set.Ioc (0 : ℝ) K, F x y := by
    refine setIntegral_congr_fun measurableSet_Ioc fun x _ => ?_
    simp only [hF]
    rw [MeasureTheory.integral_const_mul]
  have e0 : (∫ x in u..v, G x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y)) =
      ∫ x in Set.Ioc u v, G x * (∫ y in Set.Ioc (0 : ℝ) K, cubicIntegrand K j x c y) := by
    simp only [intervalIntegral.integral_of_le huv, intervalIntegral.integral_of_le hK]
  rw [e0, e1, hswap, intervalIntegral.integral_of_le hK]
  refine setIntegral_congr_fun measurableSet_Ioc fun y _ => ?_
  simp only [hF, cubicIntegrand]
  unfold l53G
  rw [intervalIntegral.integral_of_le huv, ← MeasureTheory.integral_const_mul]
  refine setIntegral_congr_fun measurableSet_Ioc fun x _ => ?_
  have : c * y ^ 3 + x * y = c * y ^ 3 + y * x := by ring
  rw [this, unitPhase_add]
  simp
  ring

end ThreeTen
end DirichletDivisor
