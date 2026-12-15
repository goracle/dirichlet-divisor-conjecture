module

public import DirichletDivisor.ThreeTen.GlobalSymbolChainBound
public import Mathlib.Analysis.SpecialFunctions.JapaneseBracket

set_option linter.style.whitespace false

@[expose] public section

/-!
# The global order-16 derivative envelope in the physical variable

The small- and large-rho chain estimates are transferred back to v using
the exact Morse-coordinate comparisons. The resulting majorant is
(1 + |v|)^(-12), which is integrable on the real line.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- One physical-variable envelope works on both sides of the Morse
coordinate, uniformly in R >= 16 and alpha >= 0. -/
theorem exists_symGV_order16_envelope :
    ∃ C : ℝ, 0 ≤ C ∧
      ∀ (R : ℕ) (α v : ℝ), 16 ≤ R → 0 ≤ α →
        |iteratedDeriv 16 (symGV α R) v| ≤
          C * (R : ℝ) ^ 16 * ((1 + |v|)⁻¹) ^ 12 := by
  obtain ⟨Cs, hCs, hsmall⟩ := exists_comp_r_order16_small
  obtain ⟨Cl, hCl, hlarge⟩ := exists_comp_r_order16_large
  refine ⟨max (Cs * 2 ^ 16) (Cl * 2 ^ 12), ?_, ?_⟩
  · exact max_nonneg (mul_nonneg hCs (by positivity))
      (mul_nonneg hCl (by positivity))
  · intro R α v hR hα
    set E : ℝ := ((1 + |v|)⁻¹) ^ 12
    have hden : 0 < 1 + |v| := by positivity
    have hden1 : 1 ≤ 1 + |v| := by positivity
    have hinv : (1 + |v|)⁻¹ ≤ 1 := (div_le_one hden).2 hden1
    by_cases hρsmall : r v ≤ 1
    · have hρbound := r_le_two_div_one_add_abs_of_le_one v hρsmall
      have hρpow : (r v) ^ 16 ≤ 2 ^ 16 * E := by
        calc
          (r v) ^ 16 ≤ (2 / (1 + |v|)) ^ 16 :=
            pow_le_pow_left₀ (by positivity) hρbound 16
          _ = 2 ^ 16 * E := by
            dsimp [E]
            rw [div_pow]
            field_simp [hden.ne']
            <;> ring
          _ = 2 ^ 16 * ((1 + |v|)⁻¹) ^ 12 := by
            dsimp [E]
            rw [← mul_assoc]
            exact mul_le_mul_of_nonneg_left
              (pow_le_pow_of_le_one (by positivity) hinv (by norm_num))
              (by positivity)
      have hpoint := hsmall R α v hR hα hρsmall
      have hconst : Cs * 2 ^ 16 ≤ max (Cs * 2 ^ 16) (Cl * 2 ^ 12) :=
        le_max_left _ _
      calc
        |iteratedDeriv 16 (symGV α R) v|
            ≤ Cs * (R : ℝ) ^ 16 * (r v) ^ 16 := hpoint
        _ ≤ Cs * (R : ℝ) ^ 16 * (2 ^ 16 * E) :=
          mul_le_mul_of_nonneg_left hρpow (by positivity)
        _ = (Cs * 2 ^ 16) * ((R : ℝ) ^ 16 * E) := by ring
        _ ≤ max (Cs * 2 ^ 16) (Cl * 2 ^ 12) *
              ((R : ℝ) ^ 16 * E) :=
          mul_le_mul_of_nonneg_right hconst (by positivity)
        _ = max (Cs * 2 ^ 16) (Cl * 2 ^ 12) *
              (R : ℝ) ^ 16 * E := by ring
        _ = max (Cs * 2 ^ 16) (Cl * 2 ^ 12) *
              (R : ℝ) ^ 16 * ((1 + |v|)⁻¹) ^ 12 := by rfl
    · have hρlarge : 1 ≤ r v := le_of_not_ge hρsmall
      have hinvρ := inv_r_le_two_div_one_add_abs_of_one_le v hρlarge
      have hρpow : (r v)⁻¹ ^ 12 ≤ 2 ^ 12 * E := by
        calc
          (r v)⁻¹ ^ 12 ≤ (2 / (1 + |v|)) ^ 12 :=
            pow_le_pow_left₀ (by positivity) hinvρ 12
          _ = 2 ^ 12 * E := by
            dsimp [E]
            rw [div_pow]
            field_simp [hden.ne']
            <;> ring
      have hpoint := hlarge R α v hR hα hρlarge
      have hconst : Cl * 2 ^ 12 ≤ max (Cs * 2 ^ 16) (Cl * 2 ^ 12) :=
        le_max_right _ _
      calc
        |iteratedDeriv 16 (symGV α R) v|
            ≤ Cl * (R : ℝ) ^ 16 * (r v)⁻¹ ^ 12 := hpoint
        _ ≤ Cl * (R : ℝ) ^ 16 * (2 ^ 12 * E) :=
          mul_le_mul_of_nonneg_left hρpow (by positivity)
        _ = (Cl * 2 ^ 12) * ((R : ℝ) ^ 16 * E) := by ring
        _ ≤ max (Cs * 2 ^ 16) (Cl * 2 ^ 12) *
              ((R : ℝ) ^ 16 * E) :=
          mul_le_mul_of_nonneg_right hconst (by positivity)
        _ = max (Cs * 2 ^ 16) (Cl * 2 ^ 12) *
              (R : ℝ) ^ 16 * E := by ring
        _ = max (Cs * 2 ^ 16) (Cl * 2 ^ 12) *
              (R : ℝ) ^ 16 * ((1 + |v|)⁻¹) ^ 12 := by rfl

/-- The order-16 real derivative is integrable, with the expected
R^16 dependence. -/
theorem integrable_iteratedDeriv_symGV_16 (R : ℕ) (α : ℝ)
    (hR : 16 ≤ R) (hα : 0 ≤ α) :
    Integrable (fun v : ℝ => (iteratedDeriv 16 (symGV α R) v : ℂ)) := by
  obtain ⟨C, hC, hbound⟩ := exists_symGV_order16_envelope
  have hbase : Integrable (fun v : ℝ => (1 + ‖v‖) ^ (-12 : ℝ)) :=
    integrable_one_add_norm (E := ℝ) (r := 12) (by norm_num)
  have hbase' : Integrable (fun v : ℝ => ((1 + |v|)⁻¹) ^ 12) := by
    have heq : (fun v : ℝ => (1 + ‖v‖) ^ (-12 : ℝ)) =
        fun v : ℝ => ((1 + |v|)⁻¹) ^ 12 := by
      funext v
      simp [Real.norm_eq_abs, Real.rpow_neg, Real.rpow_natCast]
    rw [heq] at hbase
    exact hbase
  have htopc : Continuous (fun v : ℝ =>
      (iteratedDeriv 16 (symGV α R) v : ℂ)) :=
    (isTower_symGVComplex α R).continuous 16
  have hmajor : Integrable (fun v : ℝ =>
      (C * (R : ℝ) ^ 16 : ℝ) * ((1 + |v|)⁻¹) ^ 12) :=
    hbase'.const_mul (C * (R : ℝ) ^ 16)
  refine Integrable.mono' hmajor htopc.aestronglyMeasurable
    (ae_of_all _ fun v => ?_)
  have hv := hbound R α v hR hα
  change ‖(iteratedDeriv 16 (symGV α R) v : ℂ)‖ ≤ _
  rw [Complex.norm_real, Real.norm_eq_abs]
  simpa [mul_assoc] using hv

end ThreeTen
end DirichletDivisor
