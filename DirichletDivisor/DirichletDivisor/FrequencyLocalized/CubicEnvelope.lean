module

public import DirichletDivisor.ThreeTen.ReciprocalMomentTable
public import DirichletDivisor.ThreeTen.ReciprocalEnvelopeApproximation
public import DirichletDivisor.FrequencyLocalized.CubicMomentTable

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-! # Cubic residual envelope: model, geometric truncation, Taylor polynomial, table identity

Cubic analogue of `ReciprocalMomentTable` (analytic part) and `ReciprocalEnvelopeApproximation`.
Normalized residual phase after rounding three keys:
`δ₁ t + δ₂ t² + δ₃ t³ + β t⁴ / (1 + lam t)`, with `lam = K/B`, `β = h N K⁴ / B⁵`. -/

/-- The normalized cubic residual phase. -/
noncomputable def cubicResidualModel (δ₁ δ₂ δ₃ lam β t : ℝ) : ℝ :=
  δ₁ * t + δ₂ * t ^ 2 + δ₃ * t ^ 3 + β * t ^ 4 / (1 + lam * t)

/-- Degree-`(J+4)` geometric truncation. -/
def cubicResidualGeometricTruncation (J : ℕ) (δ₁ δ₂ δ₃ lam β t : ℝ) : ℝ :=
  δ₁ * t + δ₂ * t ^ 2 + δ₃ * t ^ 3 +
    β * t ^ 4 * (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)

/-- The truncation as an honest real polynomial. -/
noncomputable def cubicResidualGeometricPolynomial (J : ℕ) (δ₁ δ₂ δ₃ lam β : ℝ) :
    Polynomial ℝ :=
  Polynomial.C δ₁ * Polynomial.X + Polynomial.C δ₂ * Polynomial.X ^ 2 +
    Polynomial.C δ₃ * Polynomial.X ^ 3 +
      (∑ j ∈ Finset.range (J + 1), Polynomial.C (β * (-lam) ^ j) * Polynomial.X ^ (j + 4))

theorem cubicResidualGeometricPolynomial_eval (J : ℕ) (δ₁ δ₂ δ₃ lam β t : ℝ) :
    (cubicResidualGeometricPolynomial J δ₁ δ₂ δ₃ lam β).eval t =
      cubicResidualGeometricTruncation J δ₁ δ₂ δ₃ lam β t := by
  unfold cubicResidualGeometricPolynomial cubicResidualGeometricTruncation
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C,
    Polynomial.eval_X, Polynomial.eval_pow]
  rw [Polynomial.eval_finsetSum]
  simp only [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X, Polynomial.eval_pow]
  have hsum :
      (∑ j ∈ Finset.range (J + 1), (β * (-lam) ^ j) * t ^ (j + 4)) =
        β * t ^ 4 * (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j) := by
    calc
      (∑ j ∈ Finset.range (J + 1), (β * (-lam) ^ j) * t ^ (j + 4))
          = ∑ j ∈ Finset.range (J + 1), (β * t ^ 4) * ((-lam) ^ j * t ^ j) := by
            apply Finset.sum_congr rfl
            intro j _
            rw [show j + 4 = 4 + j by omega, pow_add]
            ring
      _ = ∑ j ∈ Finset.range (J + 1), (β * t ^ 4) * ((-(lam * t)) ^ j) := by
            apply Finset.sum_congr rfl
            intro j _
            congr 1
            calc (-lam) ^ j * t ^ j = ((-lam) * t) ^ j := by rw [← mul_pow]
              _ = (-(lam * t)) ^ j := by congr 1; ring
      _ = β * t ^ 4 * (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j) := by
            rw [Finset.mul_sum]
  rw [hsum]

theorem cubicResidualGeometricPolynomial_natDegree_le (J : ℕ) (δ₁ δ₂ δ₃ lam β : ℝ) :
    (cubicResidualGeometricPolynomial J δ₁ δ₂ δ₃ lam β).natDegree ≤ J + 4 := by
  classical
  unfold cubicResidualGeometricPolynomial
  have h1 : (Polynomial.C δ₁ * Polynomial.X).natDegree ≤ J + 4 := by
    calc (Polynomial.C δ₁ * Polynomial.X).natDegree ≤ 1 := by
          simpa using (Polynomial.natDegree_C_mul_X_pow_le δ₁ (1 : ℕ))
      _ ≤ J + 4 := by omega
  have h2 : (Polynomial.C δ₂ * Polynomial.X ^ 2).natDegree ≤ J + 4 := by
    calc (Polynomial.C δ₂ * Polynomial.X ^ 2).natDegree ≤ 2 := by
          simpa using (Polynomial.natDegree_C_mul_X_pow_le δ₂ (2 : ℕ))
      _ ≤ J + 4 := by omega
  have h3 : (Polynomial.C δ₃ * Polynomial.X ^ 3).natDegree ≤ J + 4 := by
    calc (Polynomial.C δ₃ * Polynomial.X ^ 3).natDegree ≤ 3 := by
          simpa using (Polynomial.natDegree_C_mul_X_pow_le δ₃ (3 : ℕ))
      _ ≤ J + 4 := by omega
  have hsum :
      (∑ j ∈ Finset.range (J + 1),
        Polynomial.C (β * (-lam) ^ j) * Polynomial.X ^ (j + 4)).natDegree ≤ J + 4 := by
    apply Polynomial.natDegree_sum_le_of_forall_le
    intro j hj
    exact (Polynomial.natDegree_C_mul_X_pow_le (β * (-lam) ^ j) (j + 4)).trans (by
      have := Finset.mem_range.mp hj
      omega)
  have hadd : (Polynomial.C δ₁ * Polynomial.X + Polynomial.C δ₂ * Polynomial.X ^ 2 +
      Polynomial.C δ₃ * Polynomial.X ^ 3).natDegree ≤ J + 4 := by
    simpa using Polynomial.natDegree_add_le_of_le
      (Polynomial.natDegree_add_le_of_le h1 h2) h3
  simpa using Polynomial.natDegree_add_le_of_le hadd hsum

/-- Exact error of the geometric truncation. -/
theorem cubicResidualModel_sub_geometricTruncation
    (J : ℕ) (δ₁ δ₂ δ₃ lam β t : ℝ) (hden : 1 + lam * t ≠ 0) :
    cubicResidualModel δ₁ δ₂ δ₃ lam β t -
        cubicResidualGeometricTruncation J δ₁ δ₂ δ₃ lam β t =
      β * t ^ 4 * ((-(lam * t)) ^ (J + 1) / (1 + lam * t)) := by
  have hgeom := reciprocalResidual_geometric_sum_identity J lam t
  have hfrac :
      1 / (1 + lam * t) - (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j) =
        (-(lam * t)) ^ (J + 1) / (1 + lam * t) := by
    calc
      1 / (1 + lam * t) - (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)
          = (1 - (1 + lam * t) * (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)) /
              (1 + lam * t) := by field_simp [hden]
      _ = (-(lam * t)) ^ (J + 1) / (1 + lam * t) := by rw [hgeom]
  unfold cubicResidualModel cubicResidualGeometricTruncation
  calc
    (δ₁ * t + δ₂ * t ^ 2 + δ₃ * t ^ 3 + β * t ^ 4 / (1 + lam * t)) -
        (δ₁ * t + δ₂ * t ^ 2 + δ₃ * t ^ 3 +
          β * t ^ 4 * (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j))
        = β * t ^ 4 *
            (1 / (1 + lam * t) - (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)) := by ring
    _ = β * t ^ 4 * ((-(lam * t)) ^ (J + 1) / (1 + lam * t)) := by rw [hfrac]

theorem abs_cubicResidualModel_sub_geometricTruncation_le
    (J : ℕ) (δ₁ δ₂ δ₃ lam β t : ℝ)
    (hLam : 0 ≤ lam) (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1) :
    |cubicResidualModel δ₁ δ₂ δ₃ lam β t -
        cubicResidualGeometricTruncation J δ₁ δ₂ δ₃ lam β t| ≤ |β| * lam ^ (J + 1) := by
  have hden : 0 < 1 + lam * t := by nlinarith [mul_nonneg hLam ht₀]
  rw [cubicResidualModel_sub_geometricTruncation J δ₁ δ₂ δ₃ lam β t hden.ne']
  have hden₁ : 1 ≤ 1 + lam * t := by nlinarith [mul_nonneg hLam ht₀]
  have hprod : 0 ≤ lam * t := mul_nonneg hLam ht₀
  have hA : |β * t ^ 4| = |β| * t ^ 4 := by
    rw [abs_mul, abs_of_nonneg (pow_nonneg ht₀ 4)]
  have hB : |(-(lam * t)) ^ (J + 1) / (1 + lam * t)| =
      (lam * t) ^ (J + 1) / (1 + lam * t) := by
    rw [abs_div, abs_pow, abs_neg, abs_of_nonneg hprod, abs_of_pos hden]
  rw [abs_mul, hA, hB]
  have htPow : t ^ (J + 5) ≤ 1 := pow_le_one₀ ht₀ ht₁
  have hcoef : 0 ≤ |β| * lam ^ (J + 1) := by positivity
  calc
    |β| * t ^ 4 * ((lam * t) ^ (J + 1) / (1 + lam * t))
        ≤ |β| * t ^ 4 * (lam * t) ^ (J + 1) :=
          mul_le_mul_of_nonneg_left (div_le_self (pow_nonneg hprod (J + 1)) hden₁)
            (by positivity)
    _ = |β| * lam ^ (J + 1) * t ^ (J + 5) := by
          rw [mul_pow]
          calc |β| * t ^ 4 * (lam ^ (J + 1) * t ^ (J + 1))
              = |β| * lam ^ (J + 1) * (t ^ 4 * t ^ (J + 1)) := by ring
            _ = |β| * lam ^ (J + 1) * t ^ (4 + (J + 1)) := by rw [← pow_add]
            _ = |β| * lam ^ (J + 1) * t ^ (J + 5) := by congr 2 <;> omega
    _ ≤ |β| * lam ^ (J + 1) := by
          calc |β| * lam ^ (J + 1) * t ^ (J + 5) ≤ |β| * lam ^ (J + 1) * 1 :=
                mul_le_mul_of_nonneg_left htPow hcoef
            _ = |β| * lam ^ (J + 1) := by ring

/-- Uniform bound on the truncation: three rounded coefficients (`≤ 3/2`) plus the quartic series
(`≤ J + 1`). -/
theorem abs_cubicResidualGeometricTruncation_le
    (J : ℕ) (δ₁ δ₂ δ₃ lam β t : ℝ)
    (hδ₁ : |δ₁| ≤ 1 / 2) (hδ₂ : |δ₂| ≤ 1 / 2) (hδ₃ : |δ₃| ≤ 1 / 2)
    (hlam : 0 ≤ lam) (hlam1 : lam ≤ 1) (hβ : |β| ≤ 1)
    (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1) :
    |cubicResidualGeometricTruncation J δ₁ δ₂ δ₃ lam β t| ≤ (J : ℝ) + 3 := by
  have hkernel := abs_reciprocalGeometricKernelSum_le J lam t hlam hlam1 ht₀ ht₁
  have ht₂ : t ^ 2 ≤ 1 := pow_le_one₀ ht₀ ht₁
  have ht₃ : t ^ 3 ≤ 1 := pow_le_one₀ ht₀ ht₁
  have ht₄ : t ^ 4 ≤ 1 := pow_le_one₀ ht₀ ht₁
  have hδ₁term : |δ₁ * t| ≤ 1 / 2 := by
    rw [abs_mul, abs_of_nonneg ht₀]
    calc |δ₁| * t ≤ (1 / 2) * t := mul_le_mul_of_nonneg_right hδ₁ ht₀
      _ ≤ 1 / 2 := by nlinarith
  have hδ₂term : |δ₂ * t ^ 2| ≤ 1 / 2 := by
    rw [abs_mul, abs_pow, abs_of_nonneg ht₀]
    calc |δ₂| * t ^ 2 ≤ (1 / 2) * t ^ 2 := mul_le_mul_of_nonneg_right hδ₂ (by positivity)
      _ ≤ 1 / 2 := by nlinarith
  have hδ₃term : |δ₃ * t ^ 3| ≤ 1 / 2 := by
    rw [abs_mul, abs_pow, abs_of_nonneg ht₀]
    calc |δ₃| * t ^ 3 ≤ (1 / 2) * t ^ 3 := mul_le_mul_of_nonneg_right hδ₃ (by positivity)
      _ ≤ 1 / 2 := by nlinarith
  have hβterm : |β| * t ^ 4 ≤ 1 := by
    calc |β| * t ^ 4 ≤ 1 * 1 := mul_le_mul hβ ht₄ (pow_nonneg ht₀ 4) (by norm_num)
      _ = 1 := by ring
  have hquartic :
      |β * t ^ 4 * (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)| ≤ ((J + 1 : ℕ) : ℝ) := by
    rw [abs_mul, abs_mul, abs_of_nonneg (pow_nonneg ht₀ 4)]
    calc |β| * t ^ 4 * |∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j|
        ≤ 1 * ((J + 1 : ℕ) : ℝ) := mul_le_mul hβterm hkernel (abs_nonneg _) (by norm_num)
      _ = ((J + 1 : ℕ) : ℝ) := by ring
  have hq : ((J + 1 : ℕ) : ℝ) = (J : ℝ) + 1 := by push_cast; ring
  rw [hq] at hquartic
  obtain ⟨a1, a2⟩ := abs_le.mp hδ₁term
  obtain ⟨b1, b2⟩ := abs_le.mp hδ₂term
  obtain ⟨c1, c2⟩ := abs_le.mp hδ₃term
  obtain ⟨d1, d2⟩ := abs_le.mp hquartic
  unfold cubicResidualGeometricTruncation
  apply abs_le.mpr
  constructor <;> linarith

/-- Weighted Taylor error of the cubic envelope.  Hypotheses are the uniform ones on a shell:
rounded coefficient errors `≤ 1/2`, `0 ≤ lam ≤ 1`, `|β| ≤ 1`, phase smallness, Taylor ratio. -/
noncomputable def expTaylorPolynomial (p : Polynomial ℝ) (M : ℕ) : Polynomial ℂ :=
  ∑ m ∈ Finset.range (M + 1),
    Polynomial.C ((2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ)) *
      (p.map (algebraMap ℝ ℂ)) ^ m

theorem expTaylorPolynomial_eval (p : Polynomial ℝ) (M : ℕ) (t : ℝ) :
    (expTaylorPolynomial p M).eval (t : ℂ) = unitPhaseTaylor (M + 1) (p.eval t) := by
  unfold expTaylorPolynomial unitPhaseTaylor
  rw [Polynomial.eval_finsetSum]
  have hEval : (p.map (algebraMap ℝ ℂ)).eval (t : ℂ) = ((p.eval t : ℝ) : ℂ) := by
    change Polynomial.eval (algebraMap ℝ ℂ t) (Polynomial.map (algebraMap ℝ ℂ) p) = _
    rw [Polynomial.eval_map_apply]
    rfl
  apply Finset.sum_congr rfl
  intro m _
  rw [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_pow, hEval]
  rw [mul_pow]
  ring

theorem expTaylorPolynomial_natDegree_le (p : Polynomial ℝ) (d M : ℕ)
    (hp : p.natDegree ≤ d) : (expTaylorPolynomial p M).natDegree ≤ M * d := by
  classical
  unfold expTaylorPolynomial
  have hmap : (p.map (algebraMap ℝ ℂ)).natDegree ≤ d :=
    (Polynomial.natDegree_map_le).trans hp
  apply Polynomial.natDegree_sum_le_of_forall_le
  intro m hm
  have hmle : m ≤ M := Nat.lt_succ_iff.mp (Finset.mem_range.mp hm)
  have hpow : ((p.map (algebraMap ℝ ℂ)) ^ m).natDegree ≤ m * d :=
    Polynomial.natDegree_pow_le_of_le m hmap
  calc (Polynomial.C ((2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ)) *
        (p.map (algebraMap ℝ ℂ)) ^ m).natDegree
      ≤ (Polynomial.C ((2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ))).natDegree +
          ((p.map (algebraMap ℝ ℂ)) ^ m).natDegree := Polynomial.natDegree_mul_le
    _ ≤ 0 + m * d := Nat.add_le_add (by simp) hpow
    _ ≤ M * d := by simpa using Nat.mul_le_mul_right d hmle

/-- Weighted version: the linear amplitude `B + K t` is included. -/
noncomputable def weightedTaylorPolynomial (p : Polynomial ℝ) (M : ℕ) (B K : ℝ) :
    Polynomial ℂ :=
  (Polynomial.C (B : ℂ) + Polynomial.C (K : ℂ) * Polynomial.X) * expTaylorPolynomial p M

theorem weightedTaylorPolynomial_eval (p : Polynomial ℝ) (M : ℕ) (B K t : ℝ) :
    (weightedTaylorPolynomial p M B K).eval (t : ℂ) =
      ((B + K * t : ℝ) : ℂ) * unitPhaseTaylor (M + 1) (p.eval t) := by
  unfold weightedTaylorPolynomial
  rw [Polynomial.eval_mul, Polynomial.eval_add, Polynomial.eval_C, Polynomial.eval_mul,
    Polynomial.eval_C, Polynomial.eval_X, expTaylorPolynomial_eval]
  push_cast
  ring

theorem weightedTaylorPolynomial_natDegree_le (p : Polynomial ℝ) (d M : ℕ)
    (hp : p.natDegree ≤ d) (B K : ℝ) :
    (weightedTaylorPolynomial p M B K).natDegree ≤ 1 + M * d := by
  unfold weightedTaylorPolynomial
  have hconst : (Polynomial.C (B : ℂ)).natDegree ≤ 1 := by simp
  have hlinear : (Polynomial.C (K : ℂ) * Polynomial.X).natDegree ≤ 1 := by
    calc (Polynomial.C (K : ℂ) * Polynomial.X).natDegree ≤
          (Polynomial.C (K : ℂ)).natDegree + Polynomial.X.natDegree :=
          Polynomial.natDegree_mul_le
      _ ≤ 1 := by simp
  have hweight : (Polynomial.C (B : ℂ) + Polynomial.C (K : ℂ) * Polynomial.X).natDegree ≤ 1 := by
    simpa using Polynomial.natDegree_add_le_of_le hconst hlinear
  exact (Polynomial.natDegree_mul_le).trans
    (Nat.add_le_add hweight (expTaylorPolynomial_natDegree_le p d M hp))

theorem cubicResidualModel_weightedTaylor_error
    (J M : ℕ) (B K δ₁ δ₂ δ₃ lam β t : ℝ)
    (hB : 0 ≤ B) (hK : 0 ≤ K)
    (hδ₁ : |δ₁| ≤ 1 / 2) (hδ₂ : |δ₂| ≤ 1 / 2) (hδ₃ : |δ₃| ≤ 1 / 2)
    (hlam : 0 ≤ lam) (hlam1 : lam ≤ 1) (hβ : |β| ≤ 1)
    (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1)
    (hphase : 2 * Real.pi * |β| * lam ^ (J + 1) ≤ 1)
    (hTaylor : 2 * Real.pi * ((J : ℝ) + 3) / ((M : ℝ) + 2) ≤ 1 / 2) :
    ‖((B + K * t : ℝ) : ℂ) * unitPhase (cubicResidualModel δ₁ δ₂ δ₃ lam β t) -
      (weightedTaylorPolynomial (cubicResidualGeometricPolynomial J δ₁ δ₂ δ₃ lam β)
        M B K).eval (t : ℂ)‖ ≤
      (B + K * t) *
        (4 * Real.pi * |β| * lam ^ (J + 1) +
          2 * (2 * Real.pi * ((J : ℝ) + 3)) ^ (M + 1) / (Nat.factorial (M + 1) : ℝ)) := by
  let x := cubicResidualModel δ₁ δ₂ δ₃ lam β t
  let y := cubicResidualGeometricTruncation J δ₁ δ₂ δ₃ lam β t
  have hxy : |x - y| ≤ |β| * lam ^ (J + 1) := by
    dsimp [x, y]
    exact abs_cubicResidualModel_sub_geometricTruncation_le J δ₁ δ₂ δ₃ lam β t hlam ht₀ ht₁
  have hphaseUpper :
      ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ ≤ 2 * Real.pi * (|β| * lam ^ (J + 1)) := by
    rw [norm_two_pi_I_mul_real]
    exact mul_le_mul_of_nonneg_left hxy (by positivity)
  have hphaseNorm : ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ ≤ 1 :=
    hphaseUpper.trans (by
      calc 2 * Real.pi * (|β| * lam ^ (J + 1)) = 2 * Real.pi * |β| * lam ^ (J + 1) := by ring
        _ ≤ 1 := hphase)
  have hyabs' : |y| ≤ (J : ℝ) + 3 := by
    dsimp [y]
    exact abs_cubicResidualGeometricTruncation_le J δ₁ δ₂ δ₃ lam β t hδ₁ hδ₂ hδ₃ hlam hlam1 hβ
      ht₀ ht₁
  have hyNorm : ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ≤ 2 * Real.pi * ((J : ℝ) + 3) := by
    rw [norm_two_pi_I_mul_real]
    exact mul_le_mul_of_nonneg_left hyabs' (by positivity)
  have hdenCast : (((M + 1).succ : ℕ) : ℝ) = (M : ℝ) + 2 := by push_cast; ring
  have hTaylorRatio :
      ‖2 * Real.pi * Complex.I * (y : ℂ)‖ / (((M + 1).succ : ℕ) : ℝ) ≤ 1 / 2 := by
    rw [hdenCast]
    calc ‖2 * Real.pi * Complex.I * (y : ℂ)‖ / ((M : ℝ) + 2)
        ≤ 2 * Real.pi * ((J : ℝ) + 3) / ((M : ℝ) + 2) :=
          div_le_div_of_nonneg_right hyNorm (by positivity)
      _ ≤ 1 / 2 := hTaylor
  have hTaylorRaw := norm_unitPhase_sub_taylor_le_of_phase_error (M + 1) x y hphaseNorm hTaylorRatio
  have hpow : ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ^ (M + 1) ≤
      (2 * Real.pi * ((J : ℝ) + 3)) ^ (M + 1) := by gcongr
  have hdiv : ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ^ (M + 1) / (Nat.factorial (M + 1) : ℝ) ≤
      (2 * Real.pi * ((J : ℝ) + 3)) ^ (M + 1) / (Nat.factorial (M + 1) : ℝ) :=
    div_le_div_of_nonneg_right hpow (by positivity)
  have hTaylorError : ‖unitPhase x - unitPhaseTaylor (M + 1) y‖ ≤
      4 * Real.pi * |β| * lam ^ (J + 1) +
        2 * (2 * Real.pi * ((J : ℝ) + 3)) ^ (M + 1) / (Nat.factorial (M + 1) : ℝ) := by
    calc ‖unitPhase x - unitPhaseTaylor (M + 1) y‖
        ≤ 2 * ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ +
          ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ^ (M + 1) / (Nat.factorial (M + 1) : ℝ) * 2 :=
          hTaylorRaw
      _ ≤ 2 * (2 * Real.pi * (|β| * lam ^ (J + 1))) +
          (2 * Real.pi * ((J : ℝ) + 3)) ^ (M + 1) / (Nat.factorial (M + 1) : ℝ) * 2 := by
          linarith
      _ = 4 * Real.pi * |β| * lam ^ (J + 1) +
          2 * (2 * Real.pi * ((J : ℝ) + 3)) ^ (M + 1) / (Nat.factorial (M + 1) : ℝ) := by ring
  have hweight : 0 ≤ B + K * t := add_nonneg hB (mul_nonneg hK ht₀)
  calc ‖((B + K * t : ℝ) : ℂ) * unitPhase x -
        (weightedTaylorPolynomial (cubicResidualGeometricPolynomial J δ₁ δ₂ δ₃ lam β)
          M B K).eval (t : ℂ)‖
      = ‖((B + K * t : ℝ) : ℂ) * (unitPhase x - unitPhaseTaylor (M + 1) y)‖ := by
          rw [weightedTaylorPolynomial_eval, cubicResidualGeometricPolynomial_eval]
          congr 1
          ring
    _ = (B + K * t) * ‖unitPhase x - unitPhaseTaylor (M + 1) y‖ := by
          rw [norm_mul, Complex.norm_of_nonneg hweight]
    _ ≤ (B + K * t) * (4 * Real.pi * |β| * lam ^ (J + 1) +
          2 * (2 * Real.pi * ((J : ℝ) + 3)) ^ (M + 1) / (Nat.factorial (M + 1) : ℝ)) :=
          mul_le_mul_of_nonneg_left hTaylorError hweight

/-- The exact residual equals the normalized cubic model with `lam = K/B`, `β = hNK⁴/B⁵`. -/
theorem cubicPhaseResidual_eq_cubicResidualModel
    (h N B K t : ℝ) (q₁ q₂ q₃ : ℤ) (hB : B ≠ 0) (hBK : B + K * t ≠ 0) :
    cubicPhaseResidual h N B K t q₁ q₂ q₃ =
      cubicResidualModel (-h * N * K / B ^ 2 - (q₁ : ℝ)) (h * N * K ^ 2 / B ^ 3 - (q₂ : ℝ))
        (-(h * N * K ^ 3 / B ^ 4) - (q₃ : ℝ)) (K / B) (h * N * K ^ 4 / B ^ 5) t := by
  unfold cubicPhaseResidual cubicResidualModel
  have h1 : 1 + K / B * t = (B + K * t) / B := by field_simp
  rw [h1]
  field_simp [hB, hBK]

/-- Table-reuse identity for the cubic moments: any degree-`D` polynomial amplitude over a block
is a combination of the `D+1` cubic moments. -/
noncomputable def cubicDirectMomentBlock (K D : ℕ) (q₁ q₂ q₃ : ℤ) (c : ℕ → ℂ) : ℂ :=
  ∑ k ∈ Finset.range K,
    momentPolynomial D c ((k : ℂ) / (K : ℂ)) * cubicBlockPhase K k q₁ q₂ q₃

noncomputable def cubicTableMomentBlock (K D : ℕ) (q₁ q₂ q₃ : ℤ) (c : ℕ → ℂ) : ℂ :=
  ∑ r ∈ Finset.range (D + 1), c r * cubicMoment K r q₁ q₂ q₃

theorem cubicDirectMomentBlock_eq_tableMomentBlock (K D : ℕ) (q₁ q₂ q₃ : ℤ) (c : ℕ → ℂ) :
    cubicDirectMomentBlock K D q₁ q₂ q₃ c = cubicTableMomentBlock K D q₁ q₂ q₃ c := by
  unfold cubicDirectMomentBlock cubicTableMomentBlock momentPolynomial cubicMoment
  calc
    (∑ k ∈ Finset.range K, (∑ r ∈ Finset.range (D + 1), c r * ((k : ℂ) / (K : ℂ)) ^ r) *
        cubicBlockPhase K k q₁ q₂ q₃)
      = ∑ k ∈ Finset.range K, ∑ r ∈ Finset.range (D + 1),
          (c r * ((k : ℂ) / (K : ℂ)) ^ r) * cubicBlockPhase K k q₁ q₂ q₃ := by
          apply Finset.sum_congr rfl
          intro k _
          rw [Finset.sum_mul]
    _ = ∑ r ∈ Finset.range (D + 1), ∑ k ∈ Finset.range K,
          (c r * ((k : ℂ) / (K : ℂ)) ^ r) * cubicBlockPhase K k q₁ q₂ q₃ := Finset.sum_comm
    _ = ∑ r ∈ Finset.range (D + 1),
          c r * (∑ k ∈ Finset.range K,
            (((k : ℂ) / (K : ℂ)) ^ r) * cubicBlockPhase K k q₁ q₂ q₃) := by
          apply Finset.sum_congr rfl
          intro r _
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro k _
          ring

/-- The whole weighted cubic Taylor block is `1 + M (J+4) + 1` cubic moments. -/
theorem cubicWeightedTaylorBlock_eq_tableMomentBlock
    (J M K : ℕ) (B Kreal δ₁ δ₂ δ₃ lam β : ℝ) (q₁ q₂ q₃ : ℤ) :
    (∑ k ∈ Finset.range K,
      (weightedTaylorPolynomial (cubicResidualGeometricPolynomial J δ₁ δ₂ δ₃ lam β) M B Kreal).eval
        ((k : ℂ) / (K : ℂ)) * cubicBlockPhase K k q₁ q₂ q₃) =
      cubicTableMomentBlock K (1 + M * (J + 4)) q₁ q₂ q₃
        (weightedTaylorPolynomial (cubicResidualGeometricPolynomial J δ₁ δ₂ δ₃ lam β)
          M B Kreal).coeff := by
  let P := weightedTaylorPolynomial (cubicResidualGeometricPolynomial J δ₁ δ₂ δ₃ lam β) M B Kreal
  have hdeg : P.natDegree ≤ 1 + M * (J + 4) :=
    weightedTaylorPolynomial_natDegree_le _ (J + 4) M
      (cubicResidualGeometricPolynomial_natDegree_le J δ₁ δ₂ δ₃ lam β) B Kreal
  calc (∑ k ∈ Finset.range K, P.eval ((k : ℂ) / (K : ℂ)) * cubicBlockPhase K k q₁ q₂ q₃)
      = cubicDirectMomentBlock K (1 + M * (J + 4)) q₁ q₂ q₃ P.coeff := by
          unfold cubicDirectMomentBlock
          apply Finset.sum_congr rfl
          intro k _
          rw [polynomial_eval_eq_momentPolynomial_of_natDegree_le P (1 + M * (J + 4)) hdeg]
    _ = cubicTableMomentBlock K (1 + M * (J + 4)) q₁ q₂ q₃ P.coeff :=
        cubicDirectMomentBlock_eq_tableMomentBlock K _ q₁ q₂ q₃ P.coeff

/-- Exact factorization of a whole integer block in cubic coordinates. -/
noncomputable def cubicFactoredBlockSum (h N B : ℝ) (K : ℕ) (q₁ q₂ q₃ : ℤ) : ℂ :=
  ∑ k ∈ Finset.range K,
    unitPhase (h * N / B) * cubicResidualEnvelope h N B (K : ℝ) q₁ q₂ q₃ ((k : ℝ) / (K : ℝ)) *
      cubicBlockPhase K k q₁ q₂ q₃

theorem reciprocalIntegerBlockSum_eq_cubicFactored
    (h N B : ℝ) (K : ℕ) (q₁ q₂ q₃ : ℤ) (hB : 0 < B) (hK : 0 < K) :
    reciprocalIntegerBlockSum h N B K = cubicFactoredBlockSum h N B K q₁ q₂ q₃ := by
  unfold reciprocalIntegerBlockSum cubicFactoredBlockSum
  apply Finset.sum_congr rfl
  intro k _
  have hK0 : (K : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hK)
  have ht : B + (K : ℝ) * ((k : ℝ) / (K : ℝ)) = B + (k : ℝ) := by field_simp [hK0]
  have hden : 0 < B + (k : ℝ) := by positivity
  have hBK : B + (K : ℝ) * ((k : ℝ) / (K : ℝ)) ≠ 0 := by
    rw [ht]
    exact ne_of_gt hden
  rw [← ht, cubicBlockPhase_eq_point K k q₁ q₂ q₃]
  exact reciprocalSample_cubic_factorization h N B (K : ℝ) ((k : ℝ) / (K : ℝ)) q₁ q₂ q₃
    (ne_of_gt hB) hBK

end ThreeTen
end DirichletDivisor
