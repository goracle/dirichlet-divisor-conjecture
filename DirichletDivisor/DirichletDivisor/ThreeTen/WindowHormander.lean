module

public import DirichletDivisor.ThreeTen.StationaryPhaseInput
public import DirichletDivisor.ThreeTen.Oscillatory

set_option linter.style.whitespace false

@[expose] public section

/-!
# The interior window integral from Hörmander (rescaled)

The window integral `∫_ℝ w e(F)` of `RowAssembly.row_assembly` (with `w = χφ`) is brought
to Hörmander's normal form by `x = x₀ + ℓy` and `F(x₀ + ℓy) = λ f(y)`, so that
`e(F) = exp(iωf)` with `ω = 2πλ`, and `∫_ℝ w e(F) = ℓ ∫_ℝ u(y) e^{iωf(y)} dy`,
`u(y) = w(x₀ + ℓy)`.

* `window_hormander` : under `HormanderSP`, for fixed `k, [α, β], B` there is `C` with
  `‖∫ w e(F) − ℓ · windowMain‖ ≤ ℓ C ω^{-k} U` for every admissible rescaled pair `(f, u)`.

This produces the `(Wmain, εW)` that `row_assembly` takes for interior saddles.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory

/-- Rescaled phase `f(y) = F(x₀ + ℓy)/λ`. -/
noncomputable def rescF (F : ℝ → ℝ) (x0 ℓ lam : ℝ) : ℝ → ℝ := fun y => F (x0 + ℓ * y) / lam

/-- Rescaled amplitude `u(y) = w(x₀ + ℓy)`. -/
noncomputable def rescW (w : ℝ → ℂ) (x0 ℓ : ℝ) : ℝ → ℂ := fun y => w (x0 + ℓ * y)

/-- Hörmander's main term for the rescaled window, saddle at `y = 0`, `ω = 2πλ`. -/
noncomputable def windowMain (F : ℝ → ℝ) (w : ℝ → ℂ) (x0 ℓ lam : ℝ) (k : ℕ) : ℂ :=
  Complex.exp (I * ((2 * Real.pi * lam) * rescF F x0 ℓ lam 0 : ℝ))
    * spPrefactor (rescF F x0 ℓ lam) 0 (2 * Real.pi * lam)
    * ∑ j ∈ Finset.range k, (((2 * Real.pi * lam) ^ j : ℝ) : ℂ)⁻¹
        * spCoeff (rescF F x0 ℓ lam) (rescW w x0 ℓ) 0 j

/-- Change of variables `x = x₀ + ℓy` for the window integral (`ℓ > 0`, `λ > 0`). -/
theorem window_change (F : ℝ → ℝ) (w : ℝ → ℂ) (x0 ℓ lam : ℝ) (hℓ : 0 < ℓ) (hlam : 0 < lam) :
    ∫ x, w x * eF F x
      = (ℓ : ℂ) * ∫ y, rescW w x0 ℓ y
          * Complex.exp (I * ((2 * Real.pi * lam) * rescF F x0 ℓ lam y : ℝ)) := by
  have hlam0 : lam ≠ 0 := hlam.ne'
  have hpt : (fun y => rescW w x0 ℓ y
        * Complex.exp (I * ((2 * Real.pi * lam) * rescF F x0 ℓ lam y : ℝ)))
      = fun y => w (x0 + ℓ * y) * eF F (x0 + ℓ * y) := by
    funext y
    simp only [rescW, rescF, eF]
    have e : 2 * Real.pi * lam * (F (x0 + ℓ * y) / lam) = 2 * Real.pi * F (x0 + ℓ * y) := by
      rw [mul_assoc (2 * Real.pi) lam, mul_div_cancel₀ _ hlam0]
    rw [e]
    congr 2
    push_cast
    ring
  rw [hpt]
  have h2 := Measure.integral_comp_mul_left (fun z => w (x0 + z) * eF F (x0 + z)) ℓ
  have h3 := integral_add_left_eq_self (μ := (volume : Measure ℝ))
    (fun x => w x * eF F x) x0
  rw [h2, h3, abs_of_pos (inv_pos.mpr hℓ), Complex.real_smul, ← mul_assoc,
    ← Complex.ofReal_mul, mul_inv_cancel₀ hℓ.ne', Complex.ofReal_one, one_mul]

/-- **Interior window from Hörmander.** -/
theorem window_hormander (hSP : HormanderSP) (k : ℕ) (hk : 1 ≤ k) (α β B : ℝ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (F : ℝ → ℝ) (w : ℝ → ℂ) (x0 ℓ lam U : ℝ),
      0 < ℓ → 0 < lam → (0 : ℝ) ∈ Set.Icc α β →
      ContDiffOn ℝ (3 * k + 1) (rescF F x0 ℓ lam) (Set.Ioo (α - 1) (β + 1)) →
      (∀ m ≤ 3 * k + 1, ∀ y ∈ Set.Ioo (α - 1) (β + 1),
        |iteratedDeriv m (rescF F x0 ℓ lam) y| ≤ B) →
      deriv (rescF F x0 ℓ lam) 0 = 0 →
      (∀ y ∈ Set.Icc α β, |y - 0| ≤ B * |deriv (rescF F x0 ℓ lam) y|) →
      ContDiff ℝ (2 * k) (rescW w x0 ℓ) →
      (∀ y, y ∉ Set.Icc α β → rescW w x0 ℓ y = 0) →
      (∀ m ≤ 2 * k, ∀ y, ‖iteratedDeriv m (rescW w x0 ℓ) y‖ ≤ U) →
      ‖(∫ x, w x * eF F x) - (ℓ : ℂ) * windowMain F w x0 ℓ lam k‖
        ≤ ℓ * (C * (2 * Real.pi * lam) ^ (-(k : ℤ)) * U) := by
  obtain ⟨C, hC0, hC⟩ := hSP k hk α β B
  refine ⟨C, hC0, ?_⟩
  intro F w x0 ℓ lam U hℓ hlam h0 hf hfB hf0 hfdeg hu hu0 huB
  have hω : 0 < 2 * Real.pi * lam := by positivity
  have key := hC (rescF F x0 ℓ lam) (rescW w x0 ℓ) 0 (2 * Real.pi * lam) U hω h0 hf hfB hf0
    hfdeg hu hu0 huB
  rw [window_change F w x0 ℓ lam hℓ hlam, ← mul_sub, norm_mul, Complex.norm_real,
    Real.norm_eq_abs, abs_of_pos hℓ]
  unfold windowMain
  exact mul_le_mul_of_nonneg_left key hℓ.le

end ThreeTen
end DirichletDivisor
