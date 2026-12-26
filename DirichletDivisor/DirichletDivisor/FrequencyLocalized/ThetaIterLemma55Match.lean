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

/-! ### Size of `β = Σ α_l²/(4τ'_l)`

Paper derivation.  With `n_{l+1} = ⌊2 n_l |τ'_l|⌋ ≤ 2 n_l |τ'_l|` and `|α_{l+1}| = |α_l|/(2|τ'_l|)` we get
`|α_{l+1}| n_{l+1} ≤ |α_l| n_l`, so `|α_l| n_l ≤ M := |α₀| n₀`.  Then, if `n_{l+1} > 0`,
`|a₂_l| = α_l²/(4|τ'_l|) ≤ M²/(4 n_{l+1}²)` (using `n_l ≥ 2 n_{l+1}`), and `Σ_{l<L} n_{l+1}^{-2} ≤
(4/3) n_L^{-2}` because the lengths at least halve.  Hence `|β| ≤ M²/(3 n_L²)`. -/

theorem schedLens_anti (s0 : RecipState) (n0 : ℕ) {l L : ℕ} (h : l ≤ L) :
    schedLens s0 n0 L ≤ schedLens s0 n0 l := by
  induction L, h using Nat.le_induction with
  | base => exact le_rfl
  | succ L _ ih => exact (schedLens_le_pred s0 n0 L).trans ih

theorem sched_tau_ne (s0 : RecipState) (n0 l : ℕ) (h : 0 < schedLens s0 n0 (l + 1)) :
    (schedLevel (schedStates s0 l)).τ' (schedStates s0 l) ≠ 0 := by
  intro h0
  have := schedLens_succ_le (schedStates s0 l) (schedLens s0 n0 l)
  rw [h0] at this
  simp at this
  have h' : schedLens s0 n0 (l + 1) = 0 := by simpa [schedLens] using this
  omega

theorem sched_alpha_len (s0 : RecipState) (n0 : ℕ) :
    ∀ l, 0 < schedLens s0 n0 l →
      |(schedStates s0 l).2.1| * (schedLens s0 n0 l : ℝ) ≤ |s0.2.1| * (n0 : ℝ) := by
  intro l
  induction l with
  | zero => intro _; simp [schedStates, schedLens]
  | succ l ih =>
    intro hl
    have hl' : 0 < schedLens s0 n0 l := lt_of_lt_of_le hl (schedLens_le_pred s0 n0 l)
    have h1 := ih hl'
    have hτ := sched_tau_ne s0 n0 l hl
    have hle := schedLens_succ_le (schedStates s0 l) (schedLens s0 n0 l)
    have ht : 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := abs_pos.mpr hτ
    have hα : |(schedStates s0 (l + 1)).2.1| =
        |(schedStates s0 l).2.1| / (2 * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) := by
      show |(schedStates s0 l).2.1 / (2 * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|)| = _
      rw [abs_div, abs_of_pos (mul_pos (by norm_num) ht)]
    rw [hα]
    have e : (schedLens s0 n0 (l + 1) : ℝ) ≤ 2 * (schedLens s0 n0 l : ℝ) *
        |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := hle
    calc _ ≤ |(schedStates s0 l).2.1| /
          (2 * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) *
          (2 * (schedLens s0 n0 l : ℝ) *
            |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) :=
          mul_le_mul_of_nonneg_left e (by positivity)
      _ = |(schedStates s0 l).2.1| * (schedLens s0 n0 l : ℝ) := by field_simp
      _ ≤ _ := h1

theorem sched_a2_le (s0 : RecipState) (n0 l : ℕ) (h : 0 < schedLens s0 n0 (l + 1)) :
    |(schedLevel (schedStates s0 l)).a2 (schedStates s0 l)| ≤
      (|s0.2.1| * (n0 : ℝ)) ^ 2 / (4 * (schedLens s0 n0 (l + 1) : ℝ) ^ 2) := by
  have hl : 0 < schedLens s0 n0 l := lt_of_lt_of_le h (schedLens_le_pred s0 n0 l)
  have hτ := sched_tau_ne s0 n0 l h
  have hle := schedLens_succ_le (schedStates s0 l) (schedLens s0 n0 l)
  have hhalf := schedLen_le_half (schedStates s0 l) (schedLens s0 n0 l)
  have hα := sched_alpha_len s0 n0 l hl
  have ht : 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := abs_pos.mpr hτ
  have hm0 : (0 : ℝ) < (schedLens s0 n0 (l + 1) : ℝ) := by exact_mod_cast h
  have hN0 : (0 : ℝ) < (schedLens s0 n0 l : ℝ) := by exact_mod_cast hl
  have hmN : 2 * (schedLens s0 n0 (l + 1) : ℝ) ≤ (schedLens s0 n0 l : ℝ) := by
    have : (2 * schedLens s0 n0 (l + 1) : ℕ) ≤ schedLens s0 n0 l := hhalf
    exact_mod_cast this
  set t := |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| with ht_def
  set a := |(schedStates s0 l).2.1| with ha_def
  set N : ℝ := (schedLens s0 n0 l : ℝ) with hN
  set m : ℝ := (schedLens s0 n0 (l + 1) : ℝ) with hm
  set M : ℝ := |s0.2.1| * (n0 : ℝ) with hM
  have hmt : m ≤ 2 * N * t := hle
  have hab : |(schedLevel (schedStates s0 l)).a2 (schedStates s0 l)| = a ^ 2 / (4 * t) := by
    unfold RecipLevel.a2
    rw [abs_div, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 4), abs_of_nonneg (sq_nonneg _),
      ← sq_abs]
  rw [hab, div_le_div_iff₀ (by positivity) (by positivity)]
  have ha0 : 0 ≤ a := abs_nonneg _
  have h1 : a ^ 2 * (m * m) ≤ a ^ 2 * (m * (2 * N * t)) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hmt hm0.le) (sq_nonneg a)
  have h2 : a ^ 2 * (m * (2 * N * t)) ≤ a ^ 2 * (N * N * t) := by
    calc a ^ 2 * (m * (2 * N * t)) = (a ^ 2 * N * t) * (2 * m) := by ring
      _ ≤ (a ^ 2 * N * t) * N := mul_le_mul_of_nonneg_left hmN (by positivity)
      _ = a ^ 2 * (N * N * t) := by ring
  have h3 : a ^ 2 * N ^ 2 ≤ M ^ 2 := by
    have := pow_le_pow_left₀ (by positivity) hα 2
    rwa [mul_pow] at this
  have h4 : t * (a ^ 2 * N ^ 2) ≤ t * M ^ 2 := mul_le_mul_of_nonneg_left h3 ht.le
  nlinarith [h1, h2, h4]

theorem sched_inv_sq_sum (s0 : RecipState) (n0 : ℕ) :
    ∀ L, 0 < schedLens s0 n0 L →
      ∑ l ∈ range L, 1 / (schedLens s0 n0 (l + 1) : ℝ) ^ 2 ≤ (4 / 3) / (schedLens s0 n0 L : ℝ) ^ 2 := by
  intro L
  induction L with
  | zero => intro h; simp; positivity
  | succ L ih =>
    intro hL
    have hL' : 0 < schedLens s0 n0 L := lt_of_lt_of_le hL (schedLens_le_pred s0 n0 L)
    have h1 := ih hL'
    have hhalf := schedLen_le_half (schedStates s0 L) (schedLens s0 n0 L)
    have hb : (0 : ℝ) < schedLens s0 n0 (L + 1) := by exact_mod_cast hL
    have h2b : 2 * (schedLens s0 n0 (L + 1) : ℝ) ≤ schedLens s0 n0 L := by
      exact_mod_cast hhalf
    rw [sum_range_succ]
    have : (4 / 3) / (schedLens s0 n0 L : ℝ) ^ 2 ≤ (1 / 3) / (schedLens s0 n0 (L + 1) : ℝ) ^ 2 := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith
    have e : (4 / 3) / (schedLens s0 n0 (L + 1) : ℝ) ^ 2 =
        (1 / 3) / (schedLens s0 n0 (L + 1) : ℝ) ^ 2 + 1 / (schedLens s0 n0 (L + 1) : ℝ) ^ 2 := by
      field_simp; ring
    linarith

/-- **Size of `β`.**  If the last length is positive then
`|Σ_{l<L} α_l²/(4τ'_l)| ≤ (|α₀| n₀)² / (3 n_L²)`. -/
theorem sched_beta_abs_le (s0 : RecipState) (n0 L : ℕ) (hL : 0 < schedLens s0 n0 L) :
    |schedB s0 L| ≤ (|s0.2.1| * (n0 : ℝ)) ^ 2 / (3 * (schedLens s0 n0 L : ℝ) ^ 2) := by
  unfold schedB
  have hpos : ∀ l ∈ range L, 0 < schedLens s0 n0 (l + 1) := by
    intro l hl
    exact lt_of_lt_of_le hL (schedLens_anti s0 n0 (by have := mem_range.mp hl; omega))
  calc |∑ l ∈ range L, (schedLevel (schedStates s0 l)).a2 (schedStates s0 l)|
      ≤ ∑ l ∈ range L, |(schedLevel (schedStates s0 l)).a2 (schedStates s0 l)| :=
        abs_sum_le_sum_abs _ _
    _ ≤ ∑ l ∈ range L, ((|s0.2.1| * (n0 : ℝ)) ^ 2 / 4) * (1 / (schedLens s0 n0 (l + 1) : ℝ) ^ 2) := by
        apply sum_le_sum
        intro l hl
        have := sched_a2_le s0 n0 l (hpos l hl)
        calc _ ≤ _ := this
          _ = _ := by field_simp
    _ = ((|s0.2.1| * (n0 : ℝ)) ^ 2 / 4) * ∑ l ∈ range L, 1 / (schedLens s0 n0 (l + 1) : ℝ) ^ 2 :=
        (mul_sum _ _ _).symm
    _ ≤ ((|s0.2.1| * (n0 : ℝ)) ^ 2 / 4) * ((4 / 3) / (schedLens s0 n0 L : ℝ) ^ 2) :=
        mul_le_mul_of_nonneg_left (sched_inv_sq_sum s0 n0 L hL) (by positivity)
    _ = _ := by field_simp

end ThreeTen
end DirichletDivisor
