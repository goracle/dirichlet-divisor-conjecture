module

public import DirichletDivisor.ThreeTen.GlobalSymbolChainBound
public import DirichletDivisor.ThreeTen.FiniteChirpTopL1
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

open MeasureTheory


/-- Every iterated derivative of the composed symbol is differentiable. -/
theorem differentiableAt_iteratedDeriv_symGV (α : ℝ) (R j : ℕ) (v : ℝ) :
    DifferentiableAt ℝ (iteratedDeriv j (symGV α R)) v := by
  have hG : ∀ (k : ℕ) (ρ : ℝ), 0 < ρ →
      DifferentiableAt ℝ (iteratedDeriv k (symG α R)) ρ :=
    fun k ρ hρ => differentiableAt_iteratedDeriv_symG α R k ρ hρ
  change DifferentiableAt ℝ
    (iteratedDeriv j (fun x => symG α R (r x))) v
  rw [iteratedDeriv_comp_r (symG α R) hG j]
  have hr : HasDerivAt r (rhoA (r v)) v := hasDerivAt_r_rational v
  have hterm : ∀ i ∈ Finset.range (j + 1),
      DifferentiableAt ℝ
        (fun x => rhoDerivCoeff j i (r x) *
          iteratedDeriv i (symG α R) (r x)) v := by
    intro i hi
    have hc : HasDerivAt (fun x => rhoDerivCoeff j i (r x))
        (deriv (rhoDerivCoeff j i) (r v) * rhoA (r v)) v :=
      ((differentiable_rhoDerivCoeff j i (r v)).hasDerivAt).comp v hr
    have hg : HasDerivAt
        (fun x => iteratedDeriv i (symG α R) (r x))
        (iteratedDeriv (i + 1) (symG α R) (r v) * rhoA (r v)) v := by
      have h := ((hG i (r v) (r_pos v)).hasDerivAt).comp v hr
      rw [iteratedDeriv_succ]
      exact h
    exact (hc.mul hg).differentiableAt
  have hsum := DifferentiableAt.sum (u := Finset.range (j + 1)) (x := v)
    (A := fun i x => rhoDerivCoeff j i (r x) *
      iteratedDeriv i (symG α R) (r x)) hterm
  rwa [Finset.sum_fn] at hsum

/-- The complex derivative tower associated to the real composed symbol. -/
noncomputable def symGVComplexTower (α : ℝ) (R : ℕ) :
    ℕ → ℝ → ℂ :=
  let f : ℝ → ℝ := symGV α R
  fun k v => ((iteratedDeriv k f v : ℝ) : ℂ)

/-- The complexified iterated derivatives form a derivative tower. -/
theorem isTower_symGVComplex (α : ℝ) (R : ℕ) :
    IsTower (symGVComplexTower α R) := by
  intro k v
  let f : ℝ → ℝ := symGV α R
  change HasDerivAt
    (fun x : ℝ => ((iteratedDeriv k f x : ℝ) : ℂ))
    ((iteratedDeriv (k + 1) f v : ℝ) : ℂ) v
  rw [iteratedDeriv_succ]
  exact (differentiableAt_iteratedDeriv_symGV α R k v).hasDerivAt.ofReal_comp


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
  · exact le_trans (mul_nonneg hCs (by positivity)) (le_max_left _ _)
  · intro R α v hR hα
    set E : ℝ := ((1 + |v|)⁻¹) ^ 12
    have hden : 0 < 1 + |v| := by positivity
    have hden1 : 1 ≤ 1 + |v| := by linarith [abs_nonneg v]
    have hinv : (1 + |v|)⁻¹ ≤ 1 := by
      rw [← one_div]
      exact (div_le_one hden).2 hden1
    by_cases hρsmall : r v ≤ 1
    · have hρbound := r_le_two_div_one_add_abs_of_le_one v hρsmall
      have hρpow : (r v) ^ 16 ≤ 2 ^ 16 * E := by
        calc
          (r v) ^ 16 ≤ (2 / (1 + |v|)) ^ 16 :=
            pow_le_pow_left₀ (r_pos v).le hρbound 16
          _ = 2 ^ 16 * ((1 + |v|)⁻¹) ^ 16 := by
            rw [div_pow]
            field_simp [hden.ne']
            <;> ring
          _ ≤ 2 ^ 16 * E := by
            dsimp [E]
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
            pow_le_pow_left₀ (inv_nonneg.mpr (r_pos v).le) hinvρ 12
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


/-- The polynomially decaying physical-variable envelope is integrable. -/
theorem integrable_symGV_order16_envelope :
    Integrable (fun v : ℝ => ((1 + |v|)⁻¹) ^ 12) := by
  have hbase : Integrable (fun v : ℝ => (1 + ‖v‖) ^ (-12 : ℝ)) :=
    integrable_one_add_norm (E := ℝ) (r := 12) (by norm_num)
  have heq : (fun v : ℝ => (1 + ‖v‖) ^ (-12 : ℝ)) =
      fun v : ℝ => ((1 + |v|)⁻¹) ^ 12 := by
    funext v
    simp [Real.norm_eq_abs]
  rw [heq] at hbase
  exact hbase

/-- The order-16 real derivative is integrable, with the expected
R^16 dependence. -/
theorem integrable_iteratedDeriv_symGV_16 (R : ℕ) (α : ℝ)
    (hR : 16 ≤ R) (hα : 0 ≤ α) :
    Integrable (symGVComplexTower α R 16) := by
  obtain ⟨C, _hC, hbound⟩ := exists_symGV_order16_envelope
  have hbase' : Integrable (fun v : ℝ => ((1 + |v|)⁻¹) ^ 12) :=
    integrable_symGV_order16_envelope
  have htopc : Continuous (symGVComplexTower α R 16) :=
    (isTower_symGVComplex α R).continuous 16
  have hmajor : Integrable (fun v : ℝ =>
      (C * (R : ℝ) ^ 16 : ℝ) * ((1 + |v|)⁻¹) ^ 12) :=
    hbase'.const_mul (C * (R : ℝ) ^ 16)
  refine Integrable.mono' hmajor htopc.aestronglyMeasurable
    (ae_of_all _ fun v => ?_)
  have hv := hbound R α v hR hα
  change ‖symGVComplexTower α R 16 v‖ ≤ _
  change ‖((iteratedDeriv 16
    (fun x : ℝ => symGV α R x) v : ℝ) : ℂ)‖ ≤ _
  rw [Complex.norm_real, Real.norm_eq_abs]
  simpa [mul_assoc, mul_comm, mul_left_comm] using hv


/-- The L1 norm of the 16th derivative is bounded by the explicit
integrable envelope, with the expected R^16 factor. -/
theorem exists_integral_norm_iteratedDeriv_symGV_16_le (R : ℕ) (α : ℝ)
    (hR : 16 ≤ R) (hα : 0 ≤ α) :
    ∃ C : ℝ, 0 ≤ C ∧
      ∫ v : ℝ, ‖symGVComplexTower α R 16 v‖ ≤
        C * (R : ℝ) ^ 16 *
          ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12 := by
  obtain ⟨C, hC, hbound⟩ := exists_symGV_order16_envelope
  have hnorm : Integrable (fun v : ℝ => ‖symGVComplexTower α R 16 v‖) :=
    (integrable_iteratedDeriv_symGV_16 R α hR hα).norm
  have hmajor : Integrable (fun v : ℝ =>
      (C * (R : ℝ) ^ 16) * ((1 + |v|)⁻¹) ^ 12) :=
    (integrable_symGV_order16_envelope).const_mul (C * (R : ℝ) ^ 16)
  refine ⟨C, hC, ?_⟩
  calc
    ∫ v : ℝ, ‖symGVComplexTower α R 16 v‖
        ≤ ∫ v : ℝ, (C * (R : ℝ) ^ 16) * ((1 + |v|)⁻¹) ^ 12 :=
          integral_mono hnorm hmajor (fun v => by
            have hv := hbound R α v hR hα
            change ‖symGVComplexTower α R 16 v‖ ≤ _
            change ‖((iteratedDeriv 16
              (fun x : ℝ => symGV α R x) v : ℝ) : ℂ)‖ ≤ _
            rw [Complex.norm_real, Real.norm_eq_abs]
            simpa [mul_assoc, mul_comm, mul_left_comm] using hv)
    _ = C * (R : ℝ) ^ 16 *
          ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12 := by rw [integral_const_mul]

/-- The K=8 finite-chirp remainder for the actual composed global symbol.
Only the 16th derivative needs to be integrable. -/
theorem finite_chirp_remainder_symGV_8 (lam : ℝ) (R : ℕ) (α : ℝ)
    (hR : 16 ≤ R) (hα : 0 ≤ α) {a b : ℝ} (hab : a ≤ b) :
    ‖stepFactor lam ^ 8 *
      ∫ v in a..b, chainF (symGVComplexTower α R) 8 0 v * chirp lam v‖
      ≤ (1 / (4 * Real.pi * |lam|)) ^ 8 *
        (hadNorm 8 0 * ∫ v : ℝ, ‖symGVComplexTower α R 16 v‖) := by
  apply finite_chirp_remainder_G_top_le lam (isTower_symGVComplex α R) 8
  · simpa using integrable_iteratedDeriv_symGV_16 R α hR hα
  · exact hab


/-- Fully combined K=8 remainder estimate: the whole-interval error is
bounded by the chirp factor times R^16 and the fixed integrable envelope. -/
theorem exists_finite_chirp_remainder_symGV_8_bound
    (lam : ℝ) (R : ℕ) (α : ℝ) (hR : 16 ≤ R) (hα : 0 ≤ α)
    {a b : ℝ} (hab : a ≤ b) :
    ∃ C : ℝ, 0 ≤ C ∧
      ‖stepFactor lam ^ 8 *
        ∫ v in a..b, chainF (symGVComplexTower α R) 8 0 v * chirp lam v‖
        ≤ (1 / (4 * Real.pi * |lam|)) ^ 8 *
          (hadNorm 8 0 * (C * (R : ℝ) ^ 16 *
            ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12)) := by
  obtain ⟨C, hC, hL1⟩ :=
    exists_integral_norm_iteratedDeriv_symGV_16_le R α hR hα
  refine ⟨C, hC, ?_⟩
  calc
    ‖stepFactor lam ^ 8 *
        ∫ v in a..b, chainF (symGVComplexTower α R) 8 0 v * chirp lam v‖
      ≤ (1 / (4 * Real.pi * |lam|)) ^ 8 *
          (hadNorm 8 0 * ∫ v : ℝ, ‖symGVComplexTower α R 16 v‖) :=
        finite_chirp_remainder_symGV_8 lam R α hR hα hab
    _ ≤ (1 / (4 * Real.pi * |lam|)) ^ 8 *
          (hadNorm 8 0 * (C * (R : ℝ) ^ 16 *
            ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12)) :=
      mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hL1 (hadNorm_nonneg 8 0))
        (by positivity)

end ThreeTen
end DirichletDivisor
