module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Stop2

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1: the endpoint tables `T` from slope-one Lemma 5.3 evaluations

If `E l` evaluates `l53Obj n l a b (y/α) (αu) (αv)` to within `η α^{l+1}` for every `l ≤ 2M`, then
`T l = (α^{l+1})⁻¹ E l` evaluates `l53G (x ↦ F(αx)) l y u v` to within `η`
(`weighted_rescale`).  For the `S₄` piece the factor is `F(α(x - 1/2)) = F(a + α/2, b; αx)`, so the
same statement holds with `a` replaced by `a + α/2`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem quadSumF_shift (n : ℕ) (a b d z : ℝ) :
    quadSumF n a b (z - d) = quadSumF n (a + d) b z := by
  unfold quadSumF
  refine Finset.sum_congr rfl fun m _ => ?_
  congr 1
  ring

theorem l53G_table_of_l53Obj (n M : ℕ) (a b α y u v η : ℝ) (hα : 0 < α) (E : ℕ → ℂ)
    (hE : ∀ l ≤ 2 * M, ‖E l - l53Obj n l a b (y / α) (α * u) (α * v)‖ ≤ η * α ^ (l + 1)) :
    ∀ l ≤ 2 * M, ‖((α : ℂ) ^ (l + 1))⁻¹ * E l -
      l53G (fun x => quadSumF n a b (α * x)) l y u v‖ ≤ η := by
  intro l hl
  have hw := weighted_rescale n l a b α y u v hα
  have e : l53G (fun x => quadSumF n a b (α * x)) l y u v =
      ((α : ℂ) ^ (l + 1))⁻¹ * l53Obj n l a b (y / α) (α * u) (α * v) := by
    unfold l53G l53Obj
    exact hw
  rw [e, ← mul_sub, norm_mul, norm_inv, norm_pow, Complex.norm_real, Real.norm_eq_abs,
    abs_of_pos hα]
  have hp : 0 < α ^ (l + 1) := by positivity
  calc (α ^ (l + 1))⁻¹ * ‖E l - l53Obj n l a b (y / α) (α * u) (α * v)‖
      ≤ (α ^ (l + 1))⁻¹ * (η * α ^ (l + 1)) :=
        mul_le_mul_of_nonneg_left (hE l hl) (by positivity)
    _ = η := by field_simp

/-- The shifted `S₄` factor as a plain `quadSumF` with a shifted linear coefficient. -/
theorem phase1G_shift_quadSumF (n' : ℕ) (a b α₀ : ℝ) (i : ℕ) (x : ℝ) :
    phase1G (fun y => quadSumF n' a b (α₀ * y)) i (x - 1 / 2) =
      quadSumF n' (a + (α₀ / 2 ^ i) / 2) b ((α₀ / 2 ^ i) * x) := by
  rw [phase1G_quadSumF, ← quadSumF_shift]
  congr 1
  ring

end ThreeTen
end DirichletDivisor
