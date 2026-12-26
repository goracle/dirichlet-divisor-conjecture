module

public import DirichletDivisor.FrequencyLocalized.ThetaReciprocityIter
public import DirichletDivisor.FrequencyLocalized.QuadOuterLin

@[expose] public section

set_option linter.style.whitespace false

/-!
# WP1 (middle modes): the scheduled reciprocity output has Lemma 5.5's shape

For a nondegenerate level, `coeff2 = D · e(-a₁x) · e(-a₂x²)` with the *signed*
`a₁ = z'α/(2τ')`, `a₂ = α²/(4τ')` (the same formula for both signs of `τ'`).  Over `L` levels the
prefactor is `(∏ D) e(-(Σa₁)x) e(-(Σa₂)x²)`, and multiplying by the outer phase `e(-xy)` and one
term `e((z_L+α_L x)k + τ_L k²)` of the last sum gives a constant times `quadPhase (α - y) β x` with
`β = Σ_l α_l²/(4τ'_l)` (`θ = 1`): exactly the inner integrand of `quadOuterTermLin`.
When `β < 0` conjugate (`quadOuterTermLin_conj`).
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem unitPhase_zero' : unitPhase 0 = 1 := by simp [unitPhase]

theorem prod_unitPhase {ι : Type*} (s : Finset ι) (f : ι → ℝ) :
    ∏ i ∈ s, unitPhase (f i) = unitPhase (∑ i ∈ s, f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [unitPhase_zero']
  | insert a s ha ih => rw [prod_insert ha, sum_insert ha, unitPhase_add, ih]

/-- The constant of a level: `e(±1/8 - z'²/(4τ')) / √(2|τ'|)`. -/
noncomputable def RecipLevel.D (d : RecipLevel) (s : RecipState) : ℂ :=
  unitPhase ((if 0 < d.τ' s then 1 / 8 else -1 / 8) - d.z' s ^ 2 / (4 * d.τ' s)) /
    (Real.sqrt (2 * |d.τ' s|) : ℂ)

/-- Linear Gaussian coefficient `a₁ = z'α/(2τ')`. -/
noncomputable def RecipLevel.a1 (d : RecipLevel) (s : RecipState) : ℝ :=
  d.z' s * s.2.1 / (2 * d.τ' s)

/-- Quadratic Gaussian coefficient `a₂ = α²/(4τ')`. -/
noncomputable def RecipLevel.a2 (d : RecipLevel) (s : RecipState) : ℝ :=
  s.2.1 ^ 2 / (4 * d.τ' s)

/-- **Affine form of the level prefactor**, both signs of `τ'`. -/
theorem coeff2_affine (d : RecipLevel) (s : RecipState) (hτ : d.τ' s ≠ 0) (x : ℝ) :
    d.coeff2 s x = d.D s * unitPhase (-d.a1 s * x) * unitPhase (-d.a2 s * x ^ 2) := by
  unfold RecipLevel.coeff2 RecipLevel.D RecipLevel.a1 RecipLevel.a2
  by_cases hp : 0 < d.τ' s
  · simp only [if_pos hp, abs_of_pos hp]
    rw [thetaPrefactor_affine _ _ _ _ hτ]
    ring
  · have hn : d.τ' s < 0 := lt_of_le_of_ne (not_lt.mp hp) hτ
    simp only [if_neg hp, abs_of_neg hn]
    have e0 : -(d.z' s + s.2.1 * x) = (-d.z' s) + (-s.2.1) * x := by ring
    rw [e0, thetaPrefactor_affine _ _ _ _ (neg_ne_zero.mpr hτ), map_div₀, map_mul, map_mul,
      ← unitPhase_neg_eq_conj, ← unitPhase_neg_eq_conj, ← unitPhase_neg_eq_conj,
      Complex.conj_ofReal]
    have hτ' : d.τ' s ≠ 0 := hτ
    have h1 : -(1 / 8 - (-d.z' s) ^ 2 / (4 * -d.τ' s)) = -1 / 8 - d.z' s ^ 2 / (4 * d.τ' s) := by
      field_simp; ring
    have h2 : -(-(-d.z' s * -s.2.1 / (2 * -d.τ' s)) * x) = -(d.z' s * s.2.1 / (2 * d.τ' s)) * x := by
      field_simp
    have h3 : -(-((-s.2.1) ^ 2 / (4 * -d.τ' s)) * x ^ 2) = -(s.2.1 ^ 2 / (4 * d.τ' s)) * x ^ 2 := by
      field_simp
    rw [h1, h2, h3]
    ring

/-- Product of level prefactors over `L` levels along the schedule. -/
theorem sched_coeff_prod (s0 : RecipState) (L : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates s0 l)).τ' (schedStates s0 l) ≠ 0) (x : ℝ) :
    ∏ l ∈ range L, (schedLevel (schedStates s0 l)).coeff2 (schedStates s0 l) x =
      (∏ l ∈ range L, (schedLevel (schedStates s0 l)).D (schedStates s0 l)) *
        unitPhase (-(∑ l ∈ range L, (schedLevel (schedStates s0 l)).a1 (schedStates s0 l)) * x) *
        unitPhase (-(∑ l ∈ range L, (schedLevel (schedStates s0 l)).a2 (schedStates s0 l)) *
          x ^ 2) := by
  have h : ∀ l ∈ range L, (schedLevel (schedStates s0 l)).coeff2 (schedStates s0 l) x =
      (schedLevel (schedStates s0 l)).D (schedStates s0 l) *
        (unitPhase (-(schedLevel (schedStates s0 l)).a1 (schedStates s0 l) * x) *
          unitPhase (-(schedLevel (schedStates s0 l)).a2 (schedStates s0 l) * x ^ 2)) := by
    intro l hl
    rw [coeff2_affine _ _ (hτ l (mem_range.mp hl))]
    ring
  rw [prod_congr rfl h, prod_mul_distrib, prod_mul_distrib, prod_unitPhase, prod_unitPhase]
  rw [show (∑ l ∈ range L, -(schedLevel (schedStates s0 l)).a1 (schedStates s0 l) * x) =
      -(∑ l ∈ range L, (schedLevel (schedStates s0 l)).a1 (schedStates s0 l)) * x by
        rw [← sum_mul, sum_neg_distrib]]
  rw [show (∑ l ∈ range L, -(schedLevel (schedStates s0 l)).a2 (schedStates s0 l) * x ^ 2) =
      -(∑ l ∈ range L, (schedLevel (schedStates s0 l)).a2 (schedStates s0 l)) * x ^ 2 by
        rw [← sum_mul, sum_neg_distrib]]
  ring

theorem quadPhase_real (α β x : ℝ) : quadPhase α β (x : ℂ) = unitPhase (α * x - β * x ^ 2) := by
  unfold quadPhase unitPhase
  push_cast
  rfl

/-- Total Gaussian coefficients of `L` levels. -/
noncomputable def schedA1 (s0 : RecipState) (L : ℕ) : ℝ :=
  ∑ l ∈ range L, (schedLevel (schedStates s0 l)).a1 (schedStates s0 l)

/-- `β = Σ_l α_l² / (4 τ'_l)`, signed. -/
noncomputable def schedB (s0 : RecipState) (L : ℕ) : ℝ :=
  ∑ l ∈ range L, (schedLevel (schedStates s0 l)).a2 (schedStates s0 l)

noncomputable def schedD (s0 : RecipState) (L : ℕ) : ℂ :=
  ∏ l ∈ range L, (schedLevel (schedStates s0 l)).D (schedStates s0 l)

/-- **Match with Lemma 5.5.**  For the `k`-th term of the last sum and the outer phase `e(-xy)`, the
`x`-integrand is a constant times `quadPhase (α - θ y) β x` with `α = α_L k - Σa₁`, `θ = 1`,
`β = Σ α_l²/(4τ'_l)`. -/
theorem sched_integrand_eq (s0 : RecipState) (L : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates s0 l)).τ' (schedStates s0 l) ≠ 0) (x y : ℝ) (k : ℕ) :
    unitPhase (-(x * y)) *
        ((∏ l ∈ range L, (schedLevel (schedStates s0 l)).coeff2 (schedStates s0 l) x) *
          unitPhase (((schedStates s0 L).1 + (schedStates s0 L).2.1 * x) * k +
            (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) =
      schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2) *
        quadPhase (((schedStates s0 L).2.1 * k - schedA1 s0 L) - 1 * y) (schedB s0 L) (x : ℂ) := by
  rw [sched_coeff_prod s0 L hτ x, quadPhase_real]
  unfold schedD schedA1 schedB
  set P := ∏ l ∈ range L, (schedLevel (schedStates s0 l)).D (schedStates s0 l)
  set A := ∑ l ∈ range L, (schedLevel (schedStates s0 l)).a1 (schedStates s0 l)
  set B := ∑ l ∈ range L, (schedLevel (schedStates s0 l)).a2 (schedStates s0 l)
  have key : unitPhase (-(x * y)) * unitPhase (-A * x) * unitPhase (-B * x ^ 2) *
        unitPhase (((schedStates s0 L).1 + (schedStates s0 L).2.1 * x) * k +
          (schedStates s0 L).2.2 * (k : ℝ) ^ 2) =
      unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2) *
        unitPhase ((((schedStates s0 L).2.1 * k - A) - 1 * y) * x - B * x ^ 2) := by
    rw [← unitPhase_add, ← unitPhase_add, ← unitPhase_add, ← unitPhase_add]
    congr 1
    ring
  calc _ = P * (unitPhase (-(x * y)) * unitPhase (-A * x) * unitPhase (-B * x ^ 2) *
        unitPhase (((schedStates s0 L).1 + (schedStates s0 L).2.1 * x) * k +
          (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) := by ring
    _ = _ := by rw [key]; ring

/-- Conjugating the outer integrand flips all signs, so `β < 0` reduces to `β > 0`. -/
theorem quadOuterTermLin_conj (η α β θ c w : ℝ) (j : ℕ) (y : ℝ) :
    (starRingEnd ℂ) (quadOuterTermLin η α β θ c w j y) =
      quadOuterTermLin (-η) (-α) (-β) (-θ) (-c) w j y := by
  unfold quadOuterTermLin
  have hq : ∀ x : ℝ, (starRingEnd ℂ) (quadPhase (α - θ * y) β (x : ℂ)) =
      quadPhase (-α - -θ * y) (-β) (x : ℂ) := by
    intro x
    rw [quadPhase_real, quadPhase_real, ← unitPhase_neg_eq_conj]
    congr 1
    ring
  rw [map_mul, map_mul, ← intervalIntegral.intervalIntegral_conj]
  simp_rw [hq]
  have hexp : (starRingEnd ℂ) (Complex.exp (2 * ↑Real.pi * Complex.I *
      (↑c * (y : ℂ) ^ 3 + ↑η * ↑y))) =
      Complex.exp (2 * ↑Real.pi * Complex.I * (↑(-c) * (y : ℂ) ^ 3 + ↑(-η) * ↑y)) := by
    rw [← Complex.exp_conj]
    congr 1
    simp [map_mul, map_add, map_pow, Complex.conj_ofReal, Complex.conj_I, map_ofNat]
    ring
  rw [hexp, map_pow, Complex.conj_ofReal]

end ThreeTen
end DirichletDivisor
