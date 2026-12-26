module

public import DirichletDivisor.ThreeTen.UniversalPhase

set_option linter.style.whitespace false

@[expose] public section

/-!
# Exact quadratic normal form of the B-process phase

For `F(x) = −c/x − νx` (`c, ν > 0`), with `x₀ = √(c/ν)` and `λ = √(cν)`:

* `Fphase_saddle`    : `F(x₀) = −2λ`;
* `Fphase_quadratic` : for `x > 0`, with `v = (x − x₀)/√(x x₀)`,
  `F(x) = −2λ − λ v²`  **exactly**.

So `v` is an exact Morse coordinate (no general Morse lemma is needed).  With `s = √(x/x₀)`
we have `v = s − 1/s`, which inverts to `x = x₀ ((v + √(v² + 4))/2)²`, a smooth bijection
`ℝ → (0, ∞)`.  Each B-process integral therefore becomes a pure chirp
`e(−2λ) ∫ G(v) e(−λv²) dv`, and the stationary-phase expansion only has to be proved for
the model phase `−λv²`.  This replaces the general Hörmander input
(`notes/old_notes/3-10_stationary_phase_plan.md`, "Removing the Hörmander input").
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `F(x₀) = −2λ`. -/
theorem Fphase_saddle (c ν : ℝ) (hc : 0 < c) (hν : 0 < ν) :
    Fphase c ν (Real.sqrt (c / ν)) = -2 * Real.sqrt (c * ν) := by
  have h := Fphase_rescale c ν 0 0 hc hν (by norm_num)
  simpa using h

/-- **Exact quadratic normal form.**  For `x > 0`, `F(x) = −2λ − λ v²` with
`v = (x − x₀)/√(x x₀)`. -/
theorem Fphase_quadratic (c ν x : ℝ) (hc : 0 < c) (hν : 0 < ν) (hx : 0 < x) :
    Fphase c ν x
      = -2 * Real.sqrt (c * ν)
        - Real.sqrt (c * ν)
          * ((x - Real.sqrt (c / ν)) / Real.sqrt (x * Real.sqrt (c / ν))) ^ 2 := by
  obtain ⟨h1, h2⟩ := saddle_x0_lam c ν hc hν
  set x0 := Real.sqrt (c / ν) with hx0
  set lam := Real.sqrt (c * ν) with hlam
  have hx0pos : 0 < x0 := Real.sqrt_pos.mpr (div_pos hc hν)
  have hx0ne : x0 ≠ 0 := hx0pos.ne'
  have hxne : x ≠ 0 := hx.ne'
  have hcx : c = x0 * lam := h1.symm
  have hνx : ν = lam / x0 := by
    field_simp
    linarith [h2]
  have hsq : ((x - x0) / Real.sqrt (x * x0)) ^ 2 = (x - x0) ^ 2 / (x * x0) := by
    rw [div_pow, Real.sq_sqrt (mul_pos hx hx0pos).le]
  rw [hsq]
  unfold Fphase
  rw [hcx, hνx]
  field_simp
  ring

end ThreeTen
end DirichletDivisor
