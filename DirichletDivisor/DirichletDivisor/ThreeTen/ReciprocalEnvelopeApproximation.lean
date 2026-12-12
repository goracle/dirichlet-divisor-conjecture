module

public import DirichletDivisor.ThreeTen.ReciprocalMomentTable

set_option linter.style.whitespace false

@[expose] public section

/-!
# Uniform reciprocal residual-envelope approximation

The balanced shell begins at H N^(1/4).  On that range the normalized
parameters satisfy lambda = K/B <= 1 and |beta| = h N K^3/B^4 <= 1.
The exact geometric remainder is already in ReciprocalMomentTable.lean.
This file supplies the missing uniform bounds for its polynomial truncation
and a quantitative Taylor approximation of the weighted envelope.

The Taylor tail remains explicit as a factorial quotient.  Choosing M as a
sufficiently large multiple of log N is an analytic/asymptotic step, not
hidden in these finite Lean identities.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The absolute value of the finite geometric kernel is at most its
number of terms whenever its ratio lies in [0,1]. -/
theorem abs_reciprocalGeometricKernelSum_le
    (J : ℕ) (lam t : ℝ)
    (hlam : 0 ≤ lam) (hlam1 : lam ≤ 1)
    (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1) :
    |∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j| ≤
      ((J + 1 : ℕ) : ℝ) := by
  have hratio : 0 ≤ lam * t := mul_nonneg hlam ht₀
  have hratio1 : lam * t ≤ 1 := by
    calc
      lam * t ≤ 1 * t :=
        mul_le_mul_of_nonneg_right hlam1 ht₀
      _ ≤ 1 := by simpa using ht₁
  calc
    |∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j|
        ≤ ∑ j ∈ Finset.range (J + 1), |(-(lam * t)) ^ j| :=
          Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j ∈ Finset.range (J + 1), (1 : ℝ) := by
          apply Finset.sum_le_sum
          intro j hj
          rw [abs_pow, abs_neg, abs_of_nonneg hratio]
          exact pow_le_one₀ hratio hratio1
    _ = ((J + 1 : ℕ) : ℝ) := by simp

/-- Uniform bound for the finite geometric approximation to the normalized
residual.  The two rounded coefficients contribute at most one in total;
the truncated cubic series contributes at most J+1. -/
theorem abs_reciprocalResidualGeometricTruncation_le
    (J : ℕ) (δ₁ δ₂ lam β t : ℝ)
    (hδ₁ : |δ₁| ≤ 1 / 2) (hδ₂ : |δ₂| ≤ 1 / 2)
    (hlam : 0 ≤ lam) (hlam1 : lam ≤ 1)
    (hβ : |β| ≤ 1)
    (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1) :
    |reciprocalResidualGeometricTruncation J δ₁ δ₂ lam β t| ≤
      ((J + 2 : ℕ) : ℝ) := by
  have hkernel := abs_reciprocalGeometricKernelSum_le J lam t
    hlam hlam1 ht₀ ht₁
  have ht₂ : t ^ 2 ≤ 1 := pow_le_one₀ ht₀ ht₁
  have ht₃ : t ^ 3 ≤ 1 := pow_le_one₀ ht₀ ht₁
  have hδ₁term : |δ₁ * t| ≤ 1 / 2 := by
    rw [abs_mul, abs_of_nonneg ht₀]
    calc
      |δ₁| * t ≤ (1 / 2) * t :=
        mul_le_mul_of_nonneg_right hδ₁ ht₀
      _ ≤ 1 / 2 := by nlinarith
  have hδ₂term : |δ₂ * t ^ 2| ≤ 1 / 2 := by
    rw [abs_mul, abs_pow, abs_of_nonneg ht₀]
    calc
      |δ₂| * t ^ 2 ≤ (1 / 2) * t ^ 2 :=
        mul_le_mul_of_nonneg_right hδ₂ (by positivity)
      _ ≤ 1 / 2 := by nlinarith
  have hβterm : |β| * t ^ 3 ≤ 1 := by
    calc
      |β| * t ^ 3 ≤ 1 * 1 :=
        mul_le_mul hβ ht₃ (pow_nonneg ht₀ 3) (by norm_num)
      _ = 1 := by ring
  have hcubic :
      |β * t ^ 3 *
          (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)| ≤
        ((J + 1 : ℕ) : ℝ) := by
    rw [abs_mul, abs_mul, abs_of_nonneg (pow_nonneg ht₀ 3)]
    calc
      |β| * t ^ 3 *
          |∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j|
        ≤ 1 * ((J + 1 : ℕ) : ℝ) :=
          mul_le_mul hβterm hkernel (abs_nonneg _) (by norm_num)
      _ = ((J + 1 : ℕ) : ℝ) := by ring
  have hsum : |δ₁ * t + δ₂ * t ^ 2| ≤ 1 := by
    apply abs_le.mpr
    constructor <;>
      nlinarith [abs_le.mp hδ₁term, abs_le.mp hδ₂term]
  have htotal :
      |δ₁ * t + δ₂ * t ^ 2 -
        β * t ^ 3 *
          (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)| ≤
        1 + ((J + 1 : ℕ) : ℝ) := by
    apply abs_le.mpr
    constructor <;>
      nlinarith [abs_le.mp hsum, abs_le.mp hcubic]
  unfold reciprocalResidualGeometricTruncation
  calc
    |δ₁ * t + δ₂ * t ^ 2 -
        β * t ^ 3 *
          (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)|
      ≤ 1 + ((J + 1 : ℕ) : ℝ) := htotal
    _ = ((J + 2 : ℕ) : ℝ) := by push_cast; ring

/-- Norm of the exponential linear functional on a real argument. -/
theorem norm_two_pi_I_mul_real (x : ℝ) :
    ‖2 * Real.pi * Complex.I * (x : ℂ)‖ =
      2 * Real.pi * |x| := by
  calc
    ‖2 * Real.pi * Complex.I * (x : ℂ)‖ =
        ‖(2 : ℂ)‖ * ‖(Real.pi : ℂ)‖ *
          ‖Complex.I‖ * ‖(x : ℂ)‖ := by
            simp only [norm_mul]
    _ = 2 * Real.pi * |x| := by
          simp [Complex.norm_real, Real.norm_eq_abs, Real.pi_pos.le]
          <;> ring

/-- Quantitative weighted-envelope approximation.

The hypotheses are exactly the uniform ones needed on a balanced shell:
rounded linear/quadratic errors at most 1/2, 0 ≤ lambda ≤ 1, and
|beta| ≤ 1.  The first error term is the geometric truncation; the second
is the exponential Taylor tail.  Multiplication by B+Kt carries the
original linear amplitude without changing the quadratic moment table. -/
theorem reciprocalResidualModel_weightedTaylor_error
    (J M : ℕ) (B K δ₁ δ₂ lam β t : ℝ)
    (hB : 0 ≤ B) (hK : 0 ≤ K)
    (hδ₁ : |δ₁| ≤ 1 / 2) (hδ₂ : |δ₂| ≤ 1 / 2)
    (hlam : 0 ≤ lam) (hlam1 : lam ≤ 1)
    (hβ : |β| ≤ 1)
    (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1)
    (hphase : 2 * Real.pi * |β| * lam ^ (J + 1) ≤ 1)
    (hTaylor :
      2 * Real.pi * ((J : ℝ) + 2) / ((M : ℝ) + 2) ≤ 1 / 2) :
    ‖((B + K * t : ℝ) : ℂ) *
        unitPhase (reciprocalResidualModel δ₁ δ₂ lam β t) -
      (reciprocalWeightedEnvelopeTaylorPolynomial J M B K
        δ₁ δ₂ lam β).eval (t : ℂ)‖ ≤
      (B + K * t) *
        (4 * Real.pi * |β| * lam ^ (J + 1) +
          2 * (2 * Real.pi * ((J : ℝ) + 2)) ^ (M + 1) /
            (Nat.factorial (M + 1) : ℝ)) := by
  let x := reciprocalResidualModel δ₁ δ₂ lam β t
  let y := reciprocalResidualGeometricTruncation J δ₁ δ₂ lam β t
  have hxy : |x - y| ≤ |β| * lam ^ (J + 1) := by
    dsimp [x, y]
    exact abs_reciprocalResidualModel_sub_geometricTruncation_le
      J δ₁ δ₂ lam β t hlam ht₀ ht₁
  have hphaseUpper :
      ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ ≤
        2 * Real.pi * (|β| * lam ^ (J + 1)) := by
    rw [norm_two_pi_I_mul_real]
    exact mul_le_mul_of_nonneg_left hxy (by positivity)
  have hphaseNorm :
      ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ ≤ 1 :=
    hphaseUpper.trans (by
      calc
        2 * Real.pi * (|β| * lam ^ (J + 1))
            = 2 * Real.pi * |β| * lam ^ (J + 1) := by ring
        _ ≤ 1 := hphase)
  have hyabs :
      |y| ≤ ((J + 2 : ℕ) : ℝ) := by
    dsimp [y]
    exact abs_reciprocalResidualGeometricTruncation_le
      J δ₁ δ₂ lam β t hδ₁ hδ₂ hlam hlam1 hβ ht₀ ht₁
  have hyabs' : |y| ≤ (J : ℝ) + 2 := by
    simpa using hyabs
  have hyNorm :
      ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ≤
        2 * Real.pi * ((J : ℝ) + 2) := by
    rw [norm_two_pi_I_mul_real]
    exact mul_le_mul_of_nonneg_left hyabs' (by positivity)
  have hdenCast :
      (((M + 1).succ : ℕ) : ℝ) = (M : ℝ) + 2 := by
    push_cast
    ring
  have hTaylorRatio :
      ‖2 * Real.pi * Complex.I * (y : ℂ)‖ /
        (((M + 1).succ : ℕ) : ℝ) ≤ 1 / 2 := by
    rw [hdenCast]
    calc
      ‖2 * Real.pi * Complex.I * (y : ℂ)‖ /
          ((M : ℝ) + 2)
        ≤ 2 * Real.pi * ((J : ℝ) + 2) /
            ((M : ℝ) + 2) :=
          div_le_div_of_nonneg_right hyNorm (by positivity)
      _ ≤ 1 / 2 := hTaylor
  have hTaylorRaw :=
    norm_unitPhase_sub_taylor_le_of_phase_error
      (M + 1) x y hphaseNorm hTaylorRatio
  have hpow :
      ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ^ (M + 1) ≤
        (2 * Real.pi * ((J : ℝ) + 2)) ^ (M + 1) := by
    gcongr
  have hdiv :
      ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ^ (M + 1) /
          (Nat.factorial (M + 1) : ℝ) ≤
        (2 * Real.pi * ((J : ℝ) + 2)) ^ (M + 1) /
          (Nat.factorial (M + 1) : ℝ) :=
    div_le_div_of_nonneg_right hpow (by positivity)
  have hTaylorError :
      ‖unitPhase x - unitPhaseTaylor (M + 1) y‖ ≤
        4 * Real.pi * |β| * lam ^ (J + 1) +
          2 * (2 * Real.pi * ((J : ℝ) + 2)) ^ (M + 1) /
            (Nat.factorial (M + 1) : ℝ) := by
    calc
      ‖unitPhase x - unitPhaseTaylor (M + 1) y‖
        ≤ 2 * ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ +
          ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ^ (M + 1) /
            (Nat.factorial (M + 1) : ℝ) * 2 := hTaylorRaw
      _ ≤ 2 * (2 * Real.pi * (|β| * lam ^ (J + 1))) +
          (2 * Real.pi * ((J : ℝ) + 2)) ^ (M + 1) /
            (Nat.factorial (M + 1) : ℝ) * 2 := by
          have hphaseUpper' :
              ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ ≤
                2 * Real.pi * (|β| * lam ^ (J + 1)) := hphaseUpper
          have hTaylorUpper :
              ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ^ (M + 1) /
                  (Nat.factorial (M + 1) : ℝ) ≤
                (2 * Real.pi * ((J : ℝ) + 2)) ^ (M + 1) /
                  (Nat.factorial (M + 1) : ℝ) := hdiv
          linarith
      _ = 4 * Real.pi * |β| * lam ^ (J + 1) +
          2 * (2 * Real.pi * ((J : ℝ) + 2)) ^ (M + 1) /
            (Nat.factorial (M + 1) : ℝ) := by ring
  have hweight : 0 ≤ B + K * t :=
    add_nonneg hB (mul_nonneg hK ht₀)
  calc
    ‖((B + K * t : ℝ) : ℂ) * unitPhase x -
        (reciprocalWeightedEnvelopeTaylorPolynomial J M B K
          δ₁ δ₂ lam β).eval (t : ℂ)‖
      = ‖((B + K * t : ℝ) : ℂ) *
          (unitPhase x - unitPhaseTaylor (M + 1) y)‖ := by
          rw [reciprocalWeightedEnvelopeTaylorPolynomial_eval]
          congr 1
          ring
    _ = (B + K * t) *
        ‖unitPhase x - unitPhaseTaylor (M + 1) y‖ := by
          rw [norm_mul, Complex.norm_of_nonneg hweight]
    _ ≤ (B + K * t) *
        (4 * Real.pi * |β| * lam ^ (J + 1) +
          2 * (2 * Real.pi * ((J : ℝ) + 2)) ^ (M + 1) /
            (Nat.factorial (M + 1) : ℝ)) :=
          mul_le_mul_of_nonneg_left hTaylorError hweight

/-- The exact reciprocal residual envelope has norm equal to its real
amplitude.  In particular, when K ≤ B and 0 ≤ t ≤ 1 it is bounded by 2B,
uniformly in the rounded coefficients and the residual phase. -/
theorem reciprocalResidualEnvelope_norm_le_two_mul_B
    (h N B K : ℝ) (q₁ q₂ : ℤ) (t : ℝ)
    (hB : 0 ≤ B) (hK : 0 ≤ K) (hKB : K ≤ B)
    (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1) :
    ‖reciprocalResidualEnvelope h N B K q₁ q₂ t‖ ≤ 2 * B := by
  unfold reciprocalResidualEnvelope
  have hweight : 0 ≤ B + K * t :=
    add_nonneg hB (mul_nonneg hK ht₀)
  rw [norm_mul, Complex.norm_of_nonneg hweight, unitPhase_norm]
  have hKt : K * t ≤ B := by
    calc
      K * t ≤ B * t := mul_le_mul_of_nonneg_right hKB ht₀
      _ ≤ B := by nlinarith
  linarith

end ThreeTen
end DirichletDivisor
