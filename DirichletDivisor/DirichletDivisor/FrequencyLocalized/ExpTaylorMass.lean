module

public import DirichletDivisor.FrequencyLocalized.CubicEnvelope
public import DirichletDivisor.FrequencyLocalized.LowMode

@[expose] public section

set_option linter.style.whitespace false

/-!
# Coefficient mass of the weighted exponential Taylor polynomial

`MomentOracle` / `LowModeMomentBlock` / `CubicShellMomentBlock` take the coefficient mass
`Cc ≥ ∑_m ‖c_m‖` of the block's Taylor polynomial as a hypothesis.  This file proves it.

Method (no coefficient reindexing): a polynomial `P` is *dominated* by a real polynomial `R`
(`Dominates P R`) when `‖P.coeff i‖ ≤ R.coeff i` for all `i`.  Domination is preserved by
`+`, `*`, `C a * ·`, powers, finite sums, and real-to-complex `map`, so a majorant is built
structurally along the definition of `weightedTaylorPolynomial`.  For a dominated `P`,
`∑_{i<n} ‖P.coeff i‖ ≤ R.eval 1`, and evaluating the majorant at `1` gives

  `∑_i ‖c_i‖ ≤ (|B| + |K|) · exp (2π · G(1))`,   `G(1) ≤ Lam + 2`,

where `Lam` bounds the raw cubic coefficient (`Lam = L` for the low band, `1/2` for the middle
band).  Hence `log Cc = O(L + log N)`: the evaluator precision is `O(L + log N)` bits.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `P` is dominated coefficientwise in norm by the real polynomial `R`. -/
def Dominates {𝕜 : Type*} [NormedField 𝕜] (P : Polynomial 𝕜) (R : Polynomial ℝ) : Prop :=
  ∀ i, ‖P.coeff i‖ ≤ R.coeff i

theorem Dominates.add {𝕜 : Type*} [NormedField 𝕜] {P Q : Polynomial 𝕜} {R S : Polynomial ℝ}
    (hP : Dominates P R) (hQ : Dominates Q S) : Dominates (P + Q) (R + S) := by
  intro i
  rw [Polynomial.coeff_add, Polynomial.coeff_add]
  exact (norm_add_le _ _).trans (add_le_add (hP i) (hQ i))

theorem Dominates.mul {𝕜 : Type*} [NormedField 𝕜] {P Q : Polynomial 𝕜} {R S : Polynomial ℝ}
    (hP : Dominates P R) (hQ : Dominates Q S) : Dominates (P * Q) (R * S) := by
  intro n
  rw [Polynomial.coeff_mul, Polynomial.coeff_mul]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
  intro x _
  rw [norm_mul]
  exact mul_le_mul (hP x.1) (hQ x.2) (norm_nonneg _) ((norm_nonneg _).trans (hP x.1))

theorem Dominates.C_mul {𝕜 : Type*} [NormedField 𝕜] {P : Polynomial 𝕜} {R : Polynomial ℝ}
    (a : 𝕜) (hP : Dominates P R) : Dominates (Polynomial.C a * P) (Polynomial.C ‖a‖ * R) := by
  intro i
  rw [Polynomial.coeff_C_mul, Polynomial.coeff_C_mul, norm_mul]
  exact mul_le_mul_of_nonneg_left (hP i) (norm_nonneg a)

theorem Dominates.C {𝕜 : Type*} [NormedField 𝕜] (a : 𝕜) :
    Dominates (Polynomial.C a) (Polynomial.C ‖a‖) := by
  intro i
  rw [Polynomial.coeff_C, Polynomial.coeff_C]
  split_ifs
  · exact le_rfl
  · simp

theorem Dominates.X {𝕜 : Type*} [NormedField 𝕜] :
    Dominates (Polynomial.X : Polynomial 𝕜) (Polynomial.X : Polynomial ℝ) := by
  intro i
  rw [Polynomial.coeff_X, Polynomial.coeff_X]
  split_ifs <;> simp

theorem Dominates.one {𝕜 : Type*} [NormedField 𝕜] :
    Dominates (1 : Polynomial 𝕜) (1 : Polynomial ℝ) := by
  intro i
  rw [Polynomial.coeff_one, Polynomial.coeff_one]
  split_ifs <;> simp

theorem Dominates.pow {𝕜 : Type*} [NormedField 𝕜] {P : Polynomial 𝕜} {R : Polynomial ℝ}
    (hP : Dominates P R) (m : ℕ) : Dominates (P ^ m) (R ^ m) := by
  induction m with
  | zero =>
    rw [pow_zero, pow_zero]
    exact Dominates.one
  | succ m ih =>
    rw [pow_succ, pow_succ]
    exact ih.mul hP

theorem Dominates.C_mul_X_pow {𝕜 : Type*} [NormedField 𝕜] (a : 𝕜) (n : ℕ) :
    Dominates (Polynomial.C a * Polynomial.X ^ n) (Polynomial.C ‖a‖ * Polynomial.X ^ n) := by
  intro i
  rw [Polynomial.coeff_C_mul_X_pow, Polynomial.coeff_C_mul_X_pow]
  split_ifs
  · exact le_rfl
  · simp

theorem Dominates.finset_sum {𝕜 : Type*} [NormedField 𝕜] {ι : Type*} (s : Finset ι)
    (P : ι → Polynomial 𝕜) (R : ι → Polynomial ℝ)
    (h : ∀ i ∈ s, Dominates (P i) (R i)) :
    Dominates (∑ i ∈ s, P i) (∑ i ∈ s, R i) := by
  intro n
  rw [Polynomial.finsetSum_coeff, Polynomial.finsetSum_coeff]
  exact (norm_sum_le _ _).trans (Finset.sum_le_sum (fun i hi => h i hi n))

theorem Dominates.map_ofReal {p R : Polynomial ℝ} (h : Dominates p R) :
    Dominates (p.map (algebraMap ℝ ℂ)) R := by
  intro i
  rw [Polynomial.coeff_map]
  have e : ‖(algebraMap ℝ ℂ) (p.coeff i)‖ = ‖p.coeff i‖ := by simp
  rw [e]
  exact h i

/-- Total mass of a dominated polynomial's first `n` coefficients is at most `R.eval 1`. -/
theorem Dominates.sum_norm_coeff_le_eval_one {𝕜 : Type*} [NormedField 𝕜] {P : Polynomial 𝕜}
    {R : Polynomial ℝ} (h : Dominates P R) (n : ℕ) :
    ∑ i ∈ Finset.range n, ‖P.coeff i‖ ≤ R.eval 1 := by
  have hnn : ∀ i, 0 ≤ R.coeff i := fun i => (norm_nonneg _).trans (h i)
  have hlt : R.natDegree < max n (R.natDegree + 1) :=
    lt_of_lt_of_le (Nat.lt_succ_self _) (le_max_right _ _)
  rw [Polynomial.eval_eq_sum_range' hlt]
  calc ∑ i ∈ Finset.range n, ‖P.coeff i‖ ≤ ∑ i ∈ Finset.range n, R.coeff i :=
        Finset.sum_le_sum (fun i _ => h i)
    _ ≤ ∑ i ∈ Finset.range (max n (R.natDegree + 1)), R.coeff i :=
        Finset.sum_le_sum_of_subset_of_nonneg
          (Finset.range_subset_range.2 (le_max_left _ _)) (fun i _ _ => hnn i)
    _ = ∑ i ∈ Finset.range (max n (R.natDegree + 1)), R.coeff i * (1 : ℝ) ^ i := by simp

theorem norm_twoPiI_pow_div (m : ℕ) :
    ‖(2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ)‖ =
      (2 * Real.pi) ^ m / (m.factorial : ℝ) := by
  have h1 : ‖(2 * Real.pi * Complex.I : ℂ)‖ = 2 * Real.pi := by
    have := norm_twoPiI_real 1
    simpa using this
  have h2 : ‖((m.factorial : ℕ) : ℂ)‖ = (m.factorial : ℝ) := by simp
  rw [norm_div, norm_pow, h1, h2]

/-- Majorant of the exponential Taylor polynomial. -/
theorem expTaylorPolynomial_dominates (p G : Polynomial ℝ) (hG : Dominates p G) (M : ℕ) :
    Dominates (expTaylorPolynomial p M)
      (∑ m ∈ Finset.range (M + 1),
        Polynomial.C ((2 * Real.pi) ^ m / (m.factorial : ℝ)) * G ^ m) := by
  unfold expTaylorPolynomial
  refine Dominates.finset_sum (Finset.range (M + 1))
    (fun m => Polynomial.C ((2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ)) *
      (p.map (algebraMap ℝ ℂ)) ^ m)
    (fun m => Polynomial.C ((2 * Real.pi) ^ m / (m.factorial : ℝ)) * G ^ m) ?_
  intro m _
  have h1 := hG.map_ofReal.pow m
  have h2 := Dominates.C_mul ((2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ)) h1
  rw [norm_twoPiI_pow_div m] at h2
  exact h2

/-- Majorant of the weighted exponential Taylor polynomial. -/
theorem weightedTaylorPolynomial_dominates (p G : Polynomial ℝ) (hG : Dominates p G) (M : ℕ)
    (B K : ℝ) :
    Dominates (weightedTaylorPolynomial p M B K)
      ((Polynomial.C ‖(B : ℂ)‖ + Polynomial.C ‖(K : ℂ)‖ * Polynomial.X) *
        ∑ m ∈ Finset.range (M + 1),
          Polynomial.C ((2 * Real.pi) ^ m / (m.factorial : ℝ)) * G ^ m) := by
  unfold weightedTaylorPolynomial
  refine Dominates.mul ?_ (expTaylorPolynomial_dominates p G hG M)
  exact (Dominates.C (B : ℂ)).add (Dominates.C_mul (K : ℂ) Dominates.X)

/-- **Coefficient mass of the weighted Taylor polynomial** for any majorant `G` of `p` with
`G(1) ≤ g`. -/
theorem weightedTaylor_mass_le (p G : Polynomial ℝ) (hG : Dominates p G) (M : ℕ)
    (B K g : ℝ) (hg : G.eval 1 ≤ g) (n : ℕ) :
    ∑ i ∈ Finset.range n, ‖(weightedTaylorPolynomial p M B K).coeff i‖ ≤
      (|B| + |K|) * Real.exp (2 * Real.pi * g) := by
  have hx0 : 0 ≤ G.eval 1 :=
    (Finset.sum_nonneg (fun i _ => norm_nonneg _)).trans (hG.sum_norm_coeff_le_eval_one 1)
  have hg0 : 0 ≤ g := hx0.trans hg
  have h := (weightedTaylorPolynomial_dominates p G hG M B K).sum_norm_coeff_le_eval_one n
  have hev : ((Polynomial.C ‖(B : ℂ)‖ + Polynomial.C ‖(K : ℂ)‖ * Polynomial.X) *
        ∑ m ∈ Finset.range (M + 1),
          Polynomial.C ((2 * Real.pi) ^ m / (m.factorial : ℝ)) * G ^ m).eval 1 =
      (‖(B : ℂ)‖ + ‖(K : ℂ)‖) *
        ∑ m ∈ Finset.range (M + 1), (2 * Real.pi) ^ m / (m.factorial : ℝ) * (G.eval 1) ^ m := by
    simp [Polynomial.eval_finsetSum]
  have hsum : ∑ m ∈ Finset.range (M + 1),
        (2 * Real.pi) ^ m / (m.factorial : ℝ) * (G.eval 1) ^ m ≤
      Real.exp (2 * Real.pi * g) := by
    calc ∑ m ∈ Finset.range (M + 1), (2 * Real.pi) ^ m / (m.factorial : ℝ) * (G.eval 1) ^ m
        ≤ ∑ m ∈ Finset.range (M + 1), (2 * Real.pi * g) ^ m / (m.factorial : ℝ) := by
          apply Finset.sum_le_sum
          intro m _
          calc (2 * Real.pi) ^ m / (m.factorial : ℝ) * (G.eval 1) ^ m
              = ((2 * Real.pi) ^ m * (G.eval 1) ^ m) / (m.factorial : ℝ) := by ring
            _ ≤ ((2 * Real.pi) ^ m * g ^ m) / (m.factorial : ℝ) :=
                div_le_div_of_nonneg_right
                  (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hx0 hg m) (by positivity))
                  (by positivity)
            _ = (2 * Real.pi * g) ^ m / (m.factorial : ℝ) := by rw [mul_pow (2 * Real.pi) g m]
      _ ≤ Real.exp (2 * Real.pi * g) :=
          Real.sum_le_exp_of_nonneg (by positivity) (M + 1)
  have hB : ‖(B : ℂ)‖ = |B| := by simp
  have hK : ‖(K : ℂ)‖ = |K| := by simp
  rw [hev, hB, hK] at h
  exact h.trans (mul_le_mul_of_nonneg_left hsum (by positivity))

/-- Majorant of the cubic residual geometric polynomial. -/
noncomputable def cubicResidualMajorant (J : ℕ) (δ₁ δ₂ δ₃ lam β : ℝ) : Polynomial ℝ :=
  Polynomial.C ‖δ₁‖ * Polynomial.X + Polynomial.C ‖δ₂‖ * Polynomial.X ^ 2 +
    Polynomial.C ‖δ₃‖ * Polynomial.X ^ 3 +
      (∑ j ∈ Finset.range (J + 1), Polynomial.C ‖β * (-lam) ^ j‖ * Polynomial.X ^ (j + 4))

theorem cubicResidualGeometricPolynomial_dominates (J : ℕ) (δ₁ δ₂ δ₃ lam β : ℝ) :
    Dominates (cubicResidualGeometricPolynomial J δ₁ δ₂ δ₃ lam β)
      (cubicResidualMajorant J δ₁ δ₂ δ₃ lam β) := by
  unfold cubicResidualGeometricPolynomial cubicResidualMajorant
  exact ((((Dominates.C_mul δ₁ Dominates.X).add (Dominates.C_mul_X_pow δ₂ 2)).add
    (Dominates.C_mul_X_pow δ₃ 3)).add
    (Dominates.finset_sum (Finset.range (J + 1))
      (fun j => Polynomial.C (β * (-lam) ^ j) * Polynomial.X ^ (j + 4))
      (fun j => Polynomial.C ‖β * (-lam) ^ j‖ * Polynomial.X ^ (j + 4))
      (fun j _ => Dominates.C_mul_X_pow _ (j + 4))))

theorem cubicResidualMajorant_eval_one_le (J : ℕ) (δ₁ δ₂ δ₃ lam β Lam : ℝ)
    (hδ₁ : |δ₁| ≤ 1 / 2) (hδ₂ : |δ₂| ≤ 1 / 2) (hδ₃ : |δ₃| ≤ Lam)
    (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1) (hβJ : |β| * ((J : ℝ) + 1) ≤ 1) :
    (cubicResidualMajorant J δ₁ δ₂ δ₃ lam β).eval 1 ≤ Lam + 2 := by
  have hs : ∑ j ∈ Finset.range (J + 1), ‖β * (-lam) ^ j‖ ≤ 1 := by
    calc ∑ j ∈ Finset.range (J + 1), ‖β * (-lam) ^ j‖
        ≤ ∑ j ∈ Finset.range (J + 1), |β| := by
          apply Finset.sum_le_sum
          intro j _
          rw [Real.norm_eq_abs, abs_mul, abs_pow, abs_neg, abs_of_nonneg hlam0]
          calc |β| * lam ^ j ≤ |β| * 1 :=
                mul_le_mul_of_nonneg_left (pow_le_one₀ hlam0 hlam1) (abs_nonneg _)
            _ = |β| := mul_one _
      _ = ((J + 1 : ℕ) : ℝ) * |β| := by
          rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      _ ≤ 1 := by
          push_cast
          nlinarith [hβJ]
  have h1 : ‖δ₁‖ ≤ 1 / 2 := by rw [Real.norm_eq_abs]; exact hδ₁
  have h2 : ‖δ₂‖ ≤ 1 / 2 := by rw [Real.norm_eq_abs]; exact hδ₂
  have h3 : ‖δ₃‖ ≤ Lam := by rw [Real.norm_eq_abs]; exact hδ₃
  unfold cubicResidualMajorant
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X,
    Polynomial.eval_pow, one_pow, mul_one, Polynomial.eval_finsetSum]
  linarith

/-- **Coefficient mass of the block Taylor polynomial.**  Under the shell hypotheses
(`|δ₁|, |δ₂| ≤ 1/2`, `|δ₃| ≤ Lam`, `0 ≤ lam ≤ 1`, `|β|(J+1) ≤ 1`),
`∑_i ‖c_i‖ ≤ (|B| + |K|) · exp (2π (Lam + 2))`. -/
theorem weightedTaylor_geometric_mass_le (J M : ℕ) (δ₁ δ₂ δ₃ lam β Lam B K : ℝ)
    (hδ₁ : |δ₁| ≤ 1 / 2) (hδ₂ : |δ₂| ≤ 1 / 2) (hδ₃ : |δ₃| ≤ Lam)
    (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1) (hβJ : |β| * ((J : ℝ) + 1) ≤ 1) (n : ℕ) :
    ∑ i ∈ Finset.range n,
        ‖(weightedTaylorPolynomial (cubicResidualGeometricPolynomial J δ₁ δ₂ δ₃ lam β)
          M B K).coeff i‖ ≤
      (|B| + |K|) * Real.exp (2 * Real.pi * (Lam + 2)) :=
  weightedTaylor_mass_le _ _ (cubicResidualGeometricPolynomial_dominates J δ₁ δ₂ δ₃ lam β) M B K
    (Lam + 2) (cubicResidualMajorant_eval_one_le J δ₁ δ₂ δ₃ lam β Lam hδ₁ hδ₂ hδ₃ hlam0 hlam1
      hβJ) n

end ThreeTen
end DirichletDivisor
