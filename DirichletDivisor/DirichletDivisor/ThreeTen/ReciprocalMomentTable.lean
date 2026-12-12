module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

/-!
# Reciprocal-phase quadratic moment tables

This is the first exact Lean layer for the proposed frequency/table algorithm.

For a block a = B + Kt, the reciprocal phase has the exact expansion
  hN/(B + Kt) = hN/B + c₁ t + c₂ t² + R(t),
where c₁ = -hNK/B², c₂ = hNK²/B³, and R is explicit. Rounding c₁,c₂
to integers produces a quadratic phase whose moments can be reused. The analytic
claim that the residual envelope has a polylog-degree polynomial approximation is
intentionally NOT asserted here; that is the next real-analysis obligation.

The file now proves exact reciprocal block factorization, exact table reuse,
and a real-variable geometric truncation bound. The remaining analytic step is
to approximate the unit-phase exponential by a finite polynomial uniformly.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The unit-periodic complex exponential e(x) = exp(2π i x). -/
noncomputable def unitPhase (x : ℝ) : ℂ :=
  Complex.exp (2 * Real.pi * Complex.I * (x : ℂ))

/-- The unit-phase exponential has absolute value one. -/
theorem unitPhase_norm (x : ℝ) : ‖unitPhase x‖ = 1 := by
  unfold unitPhase
  have h : 2 * Real.pi * Complex.I * (x : ℂ) =
      ((2 * Real.pi * x : ℝ) : ℂ) * Complex.I := by
    push_cast
    ring
  rw [h]
  exact Complex.norm_exp_ofReal_mul_I _

/-- Multiplicativity of the unit-periodic exponential. -/
theorem unitPhase_add (x y : ℝ) :
    unitPhase (x + y) = unitPhase x * unitPhase y := by
  unfold unitPhase
  rw [show 2 * Real.pi * Complex.I * ((x + y : ℝ) : ℂ) =
      2 * Real.pi * Complex.I * (x : ℂ) + 2 * Real.pi * Complex.I * (y : ℂ) by
        push_cast
        ring,
    Complex.exp_add]

/-- Integer periodicity of e(x). -/
theorem unitPhase_add_int (x : ℝ) (n : ℤ) :
    unitPhase (x + n) = unitPhase x := by
  unfold unitPhase
  rw [show 2 * Real.pi * Complex.I * ((x + (n : ℝ) : ℝ) : ℂ) =
      2 * Real.pi * Complex.I * (x : ℂ) + (n : ℂ) * (2 * Real.pi * Complex.I) by
        push_cast
        ring,
    Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

/-- A natural-square shift is an integer period of the unit phase. -/
theorem unitPhase_add_nat_sq (x : ℝ) (n : ℕ) :
    unitPhase (x + (n : ℝ) ^ 2) = unitPhase x := by
  have hn : (n : ℝ) ^ 2 = ((n ^ 2 : ℤ) : ℝ) := by
    norm_cast
  rw [hn]
  exact unitPhase_add_int x (n ^ 2 : ℤ)

/-- The rounded quadratic phase sampled on a block of length K. -/
noncomputable def quadraticBlockPhase (K k : ℕ) (q₁ q₂ : ℤ) : ℂ :=
  unitPhase
    ((q₁ : ℝ) * ((k : ℝ) / (K : ℝ)) +
      (q₂ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2))

/-- The linear coefficient is periodic modulo K on the sampled block. -/
theorem quadraticBlockPhase_add_linear_period (K k : ℕ) (hK : 0 < K)
    (q₁ q₂ : ℤ) :
    quadraticBlockPhase K k (q₁ + (K : ℤ)) q₂ = quadraticBlockPhase K k q₁ q₂ := by
  have hK0 : (K : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hK)
  have harg :
      ((q₁ + (K : ℤ) : ℤ) : ℝ) * ((k : ℝ) / (K : ℝ)) +
          (q₂ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2) =
        ((q₁ : ℝ) * ((k : ℝ) / (K : ℝ)) +
          (q₂ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)) + (k : ℤ) := by
    push_cast
    field_simp [hK0]
    <;> ring
  unfold quadraticBlockPhase
  rw [harg, unitPhase_add_int]

/-- The quadratic coefficient is periodic modulo K² on the sampled block. -/
theorem quadraticBlockPhase_add_quadratic_period (K k : ℕ) (hK : 0 < K)
    (q₁ q₂ : ℤ) :
    quadraticBlockPhase K k q₁ (q₂ + (K : ℤ) ^ 2) =
      quadraticBlockPhase K k q₁ q₂ := by
  have hK0 : (K : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hK)
  have harg :
      ((q₁ : ℝ) * ((k : ℝ) / (K : ℝ)) +
          ((q₂ + (K : ℤ) ^ 2 : ℤ) : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)) =
        ((q₁ : ℝ) * ((k : ℝ) / (K : ℝ)) +
          (q₂ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)) + (k : ℝ) ^ 2 := by
    push_cast
    field_simp [hK0]
    <;> ring
  unfold quadraticBlockPhase
  rw [harg]
  exact unitPhase_add_nat_sq _ k

/-- The r-th normalized moment of the quadratic phase table. -/
noncomputable def quadraticMoment (K r : ℕ) (q₁ q₂ : ℤ) : ℂ :=
  ∑ k ∈ Finset.range K,
    (((k : ℂ) / (K : ℂ)) ^ r) * quadraticBlockPhase K k q₁ q₂

/-- The table moment depends on q₁ only modulo K. -/
theorem quadraticMoment_add_linear_period (K r : ℕ) (hK : 0 < K)
    (q₁ q₂ : ℤ) :
    quadraticMoment K r (q₁ + (K : ℤ)) q₂ = quadraticMoment K r q₁ q₂ := by
  unfold quadraticMoment
  apply Finset.sum_congr rfl
  intro k hk
  rw [quadraticBlockPhase_add_linear_period K k hK q₁ q₂]

/-- The table moment depends on q₂ only modulo K². -/
theorem quadraticMoment_add_quadratic_period (K r : ℕ) (hK : 0 < K)
    (q₁ q₂ : ℤ) :
    quadraticMoment K r q₁ (q₂ + (K : ℤ) ^ 2) = quadraticMoment K r q₁ q₂ := by
  unfold quadraticMoment
  apply Finset.sum_congr rfl
  intro k hk
  rw [quadraticBlockPhase_add_quadratic_period K k hK q₁ q₂]

/-- A polynomial amplitude represented by its coefficient sequence up to degree D. -/
def momentPolynomial (D : ℕ) (c : ℕ → ℂ) (t : ℂ) : ℂ :=
  ∑ r ∈ Finset.range (D + 1), c r * (t ^ r)

/-- Direct evaluation of the polynomial-weighted quadratic block. -/
noncomputable def directMomentBlock (K D : ℕ) (q₁ q₂ : ℤ)
    (c : ℕ → ℂ) : ℂ :=
  ∑ k ∈ Finset.range K,
    momentPolynomial D c ((k : ℂ) / (K : ℂ)) * quadraticBlockPhase K k q₁ q₂

/-- Evaluation by querying the precomputed moment table. -/
noncomputable def tableMomentBlock (K D : ℕ) (q₁ q₂ : ℤ)
    (c : ℕ → ℂ) : ℂ :=
  ∑ r ∈ Finset.range (D + 1), c r * quadraticMoment K r q₁ q₂

/-- Exact table-reuse identity.

Once the residual envelope has been approximated by a polynomial of degree D,
its entire block sum is a linear combination of the D+1 precomputed moments.
This theorem is purely finite algebra: no approximation or analytic estimate is
hidden in it.
-/
theorem directMomentBlock_eq_tableMomentBlock (K D : ℕ) (q₁ q₂ : ℤ)
    (c : ℕ → ℂ) :
    directMomentBlock K D q₁ q₂ c = tableMomentBlock K D q₁ q₂ c := by
  unfold directMomentBlock tableMomentBlock momentPolynomial quadraticMoment
  calc
    (∑ k ∈ Finset.range K,
        (∑ r ∈ Finset.range (D + 1),
          c r * ((k : ℂ) / (K : ℂ)) ^ r) *
          quadraticBlockPhase K k q₁ q₂)
      = ∑ k ∈ Finset.range K, ∑ r ∈ Finset.range (D + 1),
          (c r * ((k : ℂ) / (K : ℂ)) ^ r) *
            quadraticBlockPhase K k q₁ q₂ := by
          apply Finset.sum_congr rfl
          intro k hk
          rw [Finset.sum_mul]
    _ = ∑ r ∈ Finset.range (D + 1), ∑ k ∈ Finset.range K,
          (c r * ((k : ℂ) / (K : ℂ)) ^ r) *
            quadraticBlockPhase K k q₁ q₂ := by
          exact Finset.sum_comm
    _ = ∑ r ∈ Finset.range (D + 1),
          c r * (∑ k ∈ Finset.range K,
            (((k : ℂ) / (K : ℂ)) ^ r) *
              quadraticBlockPhase K k q₁ q₂) := by
          apply Finset.sum_congr rfl
          intro r hr
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro k hk
          ring

/-- Exact reciprocal-phase expansion on a block B + Kt. -/
theorem reciprocalPhase_quadratic_split (h N B K t : ℝ)
    (hB : B ≠ 0) (hBK : B + K * t ≠ 0) :
    h * N / (B + K * t) =
      h * N / B - (h * N * K / B ^ 2) * t +
        (h * N * K ^ 2 / B ^ 3) * t ^ 2 -
          h * N * K ^ 3 * t ^ 3 / (B ^ 3 * (B + K * t)) := by
  field_simp [hB, hBK]
  <;> ring

/-- Rounded-coefficient form of the exact reciprocal-phase expansion.

q₁,q₂ are the integer lookup keys. The coefficient-rounding errors and the
cubic rational remainder are all explicit in reciprocalPhaseResidual.
-/
theorem reciprocalPhase_rounded_split (h N B K t : ℝ) (q₁ q₂ : ℤ)
    (hB : B ≠ 0) (hBK : B + K * t ≠ 0) :
    h * N / (B + K * t) =
      h * N / B + (q₁ : ℝ) * t + (q₂ : ℝ) * t ^ 2 +
        ((-h * N * K / B ^ 2 - (q₁ : ℝ)) * t +
          (h * N * K ^ 2 / B ^ 3 - (q₂ : ℝ)) * t ^ 2 -
            h * N * K ^ 3 * t ^ 3 / (B ^ 3 * (B + K * t))) := by
  rw [reciprocalPhase_quadratic_split h N B K t hB hBK]
  ring

/-- The exact residual after rounding the linear and quadratic coefficients. -/
noncomputable def reciprocalPhaseResidual (h N B K t : ℝ) (q₁ q₂ : ℤ) : ℝ :=
  (-h * N * K / B ^ 2 - (q₁ : ℝ)) * t +
    (h * N * K ^ 2 / B ^ 3 - (q₂ : ℝ)) * t ^ 2 -
      h * N * K ^ 3 * t ^ 3 / (B ^ 3 * (B + K * t))

/-- The non-polynomial envelope left after extracting the rounded quadratic phase. -/
noncomputable def reciprocalResidualEnvelope (h N B K : ℝ) (q₁ q₂ : ℤ)
    (t : ℝ) : ℂ :=
  ((B + K * t : ℝ) : ℂ) * unitPhase (reciprocalPhaseResidual h N B K t q₁ q₂)

/-- The quadratic chirp at an arbitrary normalized point. -/
noncomputable def quadraticPointPhase (t : ℝ) (q₁ q₂ : ℤ) : ℂ :=
  unitPhase ((q₁ : ℝ) * t + (q₂ : ℝ) * t ^ 2)

/-- The table phase is the point phase at the normalized sample k/K. -/
theorem quadraticBlockPhase_eq_point (K k : ℕ) (q₁ q₂ : ℤ) :
    quadraticBlockPhase K k q₁ q₂ =
      quadraticPointPhase ((k : ℝ) / (K : ℝ)) q₁ q₂ := by
  rfl

/-- The exact sample factorization with the block's actual normalized coordinate. -/
theorem reciprocalSample_factorization_on_block (h N B K t : ℝ) (q₁ q₂ : ℤ)
    (hB : B ≠ 0) (hBK : B + K * t ≠ 0) :
    ((B + K * t : ℝ) : ℂ) * unitPhase (h * N / (B + K * t)) =
      unitPhase (h * N / B) *
        reciprocalResidualEnvelope h N B K q₁ q₂ t *
          quadraticPointPhase t q₁ q₂ := by
  have hsplit := reciprocalPhase_rounded_split h N B K t q₁ q₂ hB hBK
  have hsplit' :
      h * N / (B + K * t) =
        h * N / B + ((q₁ : ℝ) * t + (q₂ : ℝ) * t ^ 2) +
          reciprocalPhaseResidual h N B K t q₁ q₂ := by
    rw [hsplit]
    unfold reciprocalPhaseResidual
    ring
  unfold reciprocalResidualEnvelope quadraticPointPhase
  rw [hsplit', unitPhase_add, unitPhase_add]
  ring


/-- The normalized residual phase
    δ₁ t + δ₂ t² - β t³/(1+lam t). -/
noncomputable def reciprocalResidualModel (δ₁ δ₂ lam β t : ℝ) : ℝ :=
  δ₁ * t + δ₂ * t ^ 2 - β * t ^ 3 / (1 + lam * t)

/-- The degree-(J+3) geometric truncation of the normalized residual. -/
def reciprocalResidualGeometricTruncation
    (J : ℕ) (δ₁ δ₂ lam β t : ℝ) : ℝ :=
  δ₁ * t + δ₂ * t ^ 2 -
    β * t ^ 3 * (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)

/-- The real geometric truncation is represented by an honest polynomial
    of degree at most J+3. -/
noncomputable def reciprocalResidualGeometricPolynomial
    (J : ℕ) (δ₁ δ₂ lam β : ℝ) : Polynomial ℝ :=
  Polynomial.C δ₁ * Polynomial.X +
    Polynomial.C δ₂ * Polynomial.X ^ 2 +
      (∑ j ∈ Finset.range (J + 1),
        Polynomial.C (-β * (-lam) ^ j) * Polynomial.X ^ (j + 3))

/-- Evaluation of the geometric polynomial is the finite geometric
    truncation of the residual phase. -/
theorem reciprocalResidualGeometricPolynomial_eval
    (J : ℕ) (δ₁ δ₂ lam β t : ℝ) :
    (reciprocalResidualGeometricPolynomial J δ₁ δ₂ lam β).eval t =
      reciprocalResidualGeometricTruncation J δ₁ δ₂ lam β t := by
  unfold reciprocalResidualGeometricPolynomial reciprocalResidualGeometricTruncation
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C,
    Polynomial.eval_X, Polynomial.eval_pow]
  rw [Polynomial.eval_finsetSum]
  simp only [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X,
    Polynomial.eval_pow]
  have hsum :
      (∑ j ∈ Finset.range (J + 1),
        (-β * (-lam) ^ j) * t ^ (j + 3)) =
      -β * t ^ 3 * (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j) := by
    calc
      (∑ j ∈ Finset.range (J + 1),
          (-β * (-lam) ^ j) * t ^ (j + 3))
        = ∑ j ∈ Finset.range (J + 1),
            (-β * t ^ 3) * ((-lam) ^ j * t ^ j) := by
              apply Finset.sum_congr rfl
              intro j hj
              rw [show j + 3 = 3 + j by omega, pow_add]
              ring
      _ = ∑ j ∈ Finset.range (J + 1),
            (-β * t ^ 3) * ((-(lam * t)) ^ j) := by
              apply Finset.sum_congr rfl
              intro j hj
              congr 1
              calc
                (-lam) ^ j * t ^ j = ((-lam) * t) ^ j := by
                  rw [← mul_pow]
                _ = (-(lam * t)) ^ j := by
                  congr 1
                  ring
      _ = -β * t ^ 3 * (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j) := by
              rw [Finset.mul_sum]
  rw [hsum]
  ring

/-- Finite geometric-series identity in the normalization used by the
    reciprocal residual. -/
theorem reciprocalResidual_geometric_sum_identity
    (J : ℕ) (lam t : ℝ) :
    1 - (1 + lam * t) *
        (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j) =
      (-(lam * t)) ^ (J + 1) := by
  have hgeom := geom_sum_mul (-(lam * t)) (J + 1)
  calc
    1 - (1 + lam * t) *
        (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)
      = 1 + (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j) *
          ((-(lam * t)) - 1) := by ring
    _ = (-(lam * t)) ^ (J + 1) := by linarith

/-- Exact error formula for truncating the reciprocal denominator by its
    geometric series. -/
theorem reciprocalResidualModel_sub_geometricTruncation
    (J : ℕ) (δ₁ δ₂ lam β t : ℝ) (hden : 1 + lam * t ≠ 0) :
    reciprocalResidualModel δ₁ δ₂ lam β t -
        reciprocalResidualGeometricTruncation J δ₁ δ₂ lam β t =
      -β * t ^ 3 * ((-(lam * t)) ^ (J + 1) / (1 + lam * t)) := by
  have hgeom :
      1 - (1 + lam * t) *
          (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j) =
        (-(lam * t)) ^ (J + 1) :=
    reciprocalResidual_geometric_sum_identity J lam t
  have hfrac :
      1 / (1 + lam * t) -
          (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j) =
        (-(lam * t)) ^ (J + 1) / (1 + lam * t) := by
    calc
      1 / (1 + lam * t) -
          (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)
        = (1 - (1 + lam * t) *
            (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)) /
              (1 + lam * t) := by
                field_simp [hden]
      _ = (-(lam * t)) ^ (J + 1) / (1 + lam * t) := by rw [hgeom]
  unfold reciprocalResidualModel reciprocalResidualGeometricTruncation
  calc
    (δ₁ * t + δ₂ * t ^ 2 - β * t ^ 3 / (1 + lam * t)) -
        (δ₁ * t + δ₂ * t ^ 2 -
          β * t ^ 3 *
            (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j))
      = -β * t ^ 3 *
          (1 / (1 + lam * t) -
            (∑ j ∈ Finset.range (J + 1), (-(lam * t)) ^ j)) := by ring
    _ = -β * t ^ 3 *
          ((-(lam * t)) ^ (J + 1) / (1 + lam * t)) := by rw [hfrac]

/-- On the real unit block, the geometric truncation error is at most
    |β| lam^(J+1). -/
theorem abs_reciprocalResidualModel_sub_geometricTruncation_le
    (J : ℕ) (δ₁ δ₂ lam β t : ℝ)
    (hLam : 0 ≤ lam) (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1) :
    |reciprocalResidualModel δ₁ δ₂ lam β t -
        reciprocalResidualGeometricTruncation J δ₁ δ₂ lam β t| ≤
      |β| * lam ^ (J + 1) := by
  have hden : 0 < 1 + lam * t := by
    nlinarith [mul_nonneg hLam ht₀]
  rw [reciprocalResidualModel_sub_geometricTruncation
    J δ₁ δ₂ lam β t hden.ne']
  have hden₁ : 1 ≤ 1 + lam * t := by
    nlinarith [mul_nonneg hLam ht₀]
  have hprod : 0 ≤ lam * t := mul_nonneg hLam ht₀
  have hA : |-β * t ^ 3| = |β| * t ^ 3 := by
    rw [abs_mul, abs_neg, abs_of_nonneg (pow_nonneg ht₀ 3)]
  have hB :
      |(-(lam * t)) ^ (J + 1) / (1 + lam * t)| =
        (lam * t) ^ (J + 1) / (1 + lam * t) := by
    rw [abs_div, abs_pow, abs_neg,
      abs_of_nonneg hprod, abs_of_pos hden]
  rw [abs_mul, hA, hB]
  have htPow : t ^ (J + 4) ≤ 1 := pow_le_one₀ ht₀ ht₁
  have hcoef : 0 ≤ |β| * lam ^ (J + 1) := by positivity
  calc
    |β| * t ^ 3 * ((lam * t) ^ (J + 1) / (1 + lam * t))
      ≤ |β| * t ^ 3 * (lam * t) ^ (J + 1) :=
        mul_le_mul_of_nonneg_left
          (div_le_self (pow_nonneg hprod (J + 1)) hden₁)
          (by positivity)
    _ = |β| * lam ^ (J + 1) * t ^ (J + 4) := by
      rw [mul_pow]
      calc
        |β| * t ^ 3 * (lam ^ (J + 1) * t ^ (J + 1))
          = |β| * lam ^ (J + 1) * (t ^ 3 * t ^ (J + 1)) := by ring
        _ = |β| * lam ^ (J + 1) * t ^ (3 + (J + 1)) := by
          rw [← pow_add]
        _ = |β| * lam ^ (J + 1) * t ^ (J + 4) := by congr 2 <;> omega
    _ ≤ |β| * lam ^ (J + 1) := by
      calc
        |β| * lam ^ (J + 1) * t ^ (J + 4)
          ≤ |β| * lam ^ (J + 1) * 1 :=
            mul_le_mul_of_nonneg_left htPow hcoef
        _ = |β| * lam ^ (J + 1) := by ring

/-- The original residual is exactly the normalized model with
    lam = K/B and β = h N K³/B⁴. -/
theorem reciprocalPhaseResidual_eq_reciprocalResidualModel
    (h N B K t : ℝ) (q₁ q₂ : ℤ)
    (hB : B ≠ 0) (hBK : B + K * t ≠ 0) :
    reciprocalPhaseResidual h N B K t q₁ q₂ =
      reciprocalResidualModel
        (-h * N * K / B ^ 2 - (q₁ : ℝ))
        (h * N * K ^ 2 / B ^ 3 - (q₂ : ℝ))
        (K / B) (h * N * K ^ 3 / B ^ 4) t := by
  unfold reciprocalPhaseResidual reciprocalResidualModel
  field_simp [hB, hBK]
  <;> ring_nf



/-- The geometric residual polynomial has degree at most J+3. -/
theorem reciprocalResidualGeometricPolynomial_natDegree_le
    (J : ℕ) (δ₁ δ₂ lam β : ℝ) :
    (reciprocalResidualGeometricPolynomial J δ₁ δ₂ lam β).natDegree ≤ J + 3 := by
  classical
  unfold reciprocalResidualGeometricPolynomial
  have hlin : (Polynomial.C δ₁ * Polynomial.X).natDegree ≤ J + 3 := by
    calc
      (Polynomial.C δ₁ * Polynomial.X).natDegree ≤ 1 := by
        simpa using (Polynomial.natDegree_C_mul_X_pow_le δ₁ (1 : ℕ))
      _ ≤ J + 3 := by omega
  have hquad : (Polynomial.C δ₂ * Polynomial.X ^ 2).natDegree ≤ J + 3 := by
    calc
      (Polynomial.C δ₂ * Polynomial.X ^ 2).natDegree ≤ 2 := by
        simpa using (Polynomial.natDegree_C_mul_X_pow_le δ₂ (2 : ℕ))
      _ ≤ J + 3 := by omega
  have hsum :
      (∑ j ∈ Finset.range (J + 1),
        Polynomial.C (-β * (-lam) ^ j) * Polynomial.X ^ (j + 3)).natDegree
          ≤ J + 3 := by
    apply Polynomial.natDegree_sum_le_of_forall_le
    intro j hj
    exact (Polynomial.natDegree_C_mul_X_pow_le
      (-β * (-lam) ^ j) (j + 3)).trans (by
        have hj' := Finset.mem_range.mp hj
        omega)
  have hadd : (Polynomial.C δ₁ * Polynomial.X +
      Polynomial.C δ₂ * Polynomial.X ^ 2).natDegree ≤ J + 3 := by
    simpa using Polynomial.natDegree_add_le_of_le hlin hquad
  simpa using Polynomial.natDegree_add_le_of_le hadd hsum

/-- Taylor polynomial for the unit phase, with terms terms (degrees 0
    through terms-1). -/
noncomputable def unitPhaseTaylor (terms : ℕ) (x : ℝ) : ℂ :=
  ∑ m ∈ Finset.range terms,
    (2 * Real.pi * Complex.I * (x : ℂ)) ^ m / (m.factorial : ℂ)

/-- Taylor's theorem for the unit phase, using Mathlib's factorial tail bound.
    The hypothesis is the ratio condition needed for the uniform geometric
    estimate of the exponential-series tail. -/
theorem norm_unitPhase_sub_taylor_le
    (terms : ℕ) (x : ℝ)
    (hx : ‖2 * Real.pi * Complex.I * (x : ℂ)‖ / (terms.succ : ℝ) ≤ 1 / 2) :
    ‖unitPhase x - unitPhaseTaylor terms x‖ ≤
      ‖2 * Real.pi * Complex.I * (x : ℂ)‖ ^ terms /
        (terms.factorial : ℝ) * 2 := by
  unfold unitPhase unitPhaseTaylor
  exact Complex.exp_bound' hx


/-- If the phase increment is inside the unit ball, the unit phase is
    Lipschitz with the exact exponential-series constant. -/
theorem norm_unitPhase_sub_le
    (x y : ℝ)
    (hxy : ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ ≤ 1) :
    ‖unitPhase x - unitPhase y‖ ≤
      2 * ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ := by
  have hdecomp :
      unitPhase x - unitPhase y =
        unitPhase y * (unitPhase (x - y) - 1) := by
    have hx : y + (x - y) = x := by ring
    calc
      unitPhase x - unitPhase y
          = unitPhase (y + (x - y)) - unitPhase y := by rw [hx]
      _ = unitPhase y * unitPhase (x - y) - unitPhase y := by
            rw [unitPhase_add]
      _ = unitPhase y * (unitPhase (x - y) - 1) := by ring
  rw [hdecomp, norm_mul, unitPhase_norm, one_mul]
  unfold unitPhase
  exact Complex.norm_exp_sub_one_le hxy

/-- Split the approximation error into the geometric-residual error and
    the exponential Taylor error. -/
theorem norm_unitPhase_sub_taylor_le_of_phase_error
    (terms : ℕ) (x y : ℝ)
    (hphase : ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ ≤ 1)
    (htaylor :
      ‖2 * Real.pi * Complex.I * (y : ℂ)‖ / (terms.succ : ℝ) ≤ 1 / 2) :
    ‖unitPhase x - unitPhaseTaylor terms y‖ ≤
      2 * ‖2 * Real.pi * Complex.I * ((x - y : ℝ) : ℂ)‖ +
        ‖2 * Real.pi * Complex.I * (y : ℂ)‖ ^ terms /
          (terms.factorial : ℝ) * 2 := by
  have htriangle :
      ‖unitPhase x - unitPhaseTaylor terms y‖ ≤
        ‖unitPhase x - unitPhase y‖ +
          ‖unitPhase y - unitPhaseTaylor terms y‖ := by
    calc
      ‖unitPhase x - unitPhaseTaylor terms y‖ =
          ‖(unitPhase x - unitPhase y) +
            (unitPhase y - unitPhaseTaylor terms y)‖ := by congr 1 <;> abel
      _ ≤ ‖unitPhase x - unitPhase y‖ +
          ‖unitPhase y - unitPhaseTaylor terms y‖ := norm_add_le _ _
  exact htriangle.trans (add_le_add
    (norm_unitPhase_sub_le x y hphase)
    (norm_unitPhase_sub_taylor_le terms y htaylor))

/-- The complex polynomial obtained by Taylor-expanding the exponential
    of the real geometric residual polynomial. -/
noncomputable def reciprocalResidualExponentialTaylorPolynomial
    (J M : ℕ) (δ₁ δ₂ lam β : ℝ) : Polynomial ℂ :=
  ∑ m ∈ Finset.range (M + 1),
    Polynomial.C ((2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ)) *
      ((reciprocalResidualGeometricPolynomial J δ₁ δ₂ lam β).map
        (algebraMap ℝ ℂ)) ^ m

/-- Evaluating the complex Taylor polynomial gives exactly the truncated
    exponential series at the real geometric residual. -/
theorem reciprocalResidualExponentialTaylorPolynomial_eval
    (J M : ℕ) (δ₁ δ₂ lam β t : ℝ) :
    (reciprocalResidualExponentialTaylorPolynomial J M δ₁ δ₂ lam β).eval
        (t : ℂ) =
      unitPhaseTaylor (M + 1)
        (reciprocalResidualGeometricTruncation J δ₁ δ₂ lam β t) := by
  unfold reciprocalResidualExponentialTaylorPolynomial unitPhaseTaylor
  rw [Polynomial.eval_finsetSum]
  have hEval :
      ((reciprocalResidualGeometricPolynomial J δ₁ δ₂ lam β).map
        (algebraMap ℝ ℂ)).eval (t : ℂ) =
        (reciprocalResidualGeometricTruncation J δ₁ δ₂ lam β t : ℂ) := by
    change Polynomial.eval (algebraMap ℝ ℂ t)
      (Polynomial.map (algebraMap ℝ ℂ)
        (reciprocalResidualGeometricPolynomial J δ₁ δ₂ lam β)) = _
    rw [Polynomial.eval_map_apply,
      reciprocalResidualGeometricPolynomial_eval]
    rfl
  apply Finset.sum_congr rfl
  intro m hm
  rw [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_pow, hEval]
  rw [mul_pow]
  ring



/-- The exponential Taylor polynomial has degree at most M(J+3). -/
theorem reciprocalResidualExponentialTaylorPolynomial_natDegree_le
    (J M : ℕ) (δ₁ δ₂ lam β : ℝ) :
    (reciprocalResidualExponentialTaylorPolynomial J M δ₁ δ₂ lam β).natDegree
      ≤ M * (J + 3) := by
  classical
  unfold reciprocalResidualExponentialTaylorPolynomial
  have hbase :
      (reciprocalResidualGeometricPolynomial J δ₁ δ₂ lam β).natDegree
        ≤ J + 3 :=
    reciprocalResidualGeometricPolynomial_natDegree_le J δ₁ δ₂ lam β
  have hmap :
      ((reciprocalResidualGeometricPolynomial J δ₁ δ₂ lam β).map
        (algebraMap ℝ ℂ)).natDegree ≤ J + 3 :=
    (Polynomial.natDegree_map_le).trans hbase
  apply Polynomial.natDegree_sum_le_of_forall_le
  intro m hm
  have hmle : m ≤ M := Nat.lt_succ_iff.mp (Finset.mem_range.mp hm)
  have hpow :
      (((reciprocalResidualGeometricPolynomial J δ₁ δ₂ lam β).map
        (algebraMap ℝ ℂ)) ^ m).natDegree ≤ m * (J + 3) :=
    Polynomial.natDegree_pow_le_of_le m hmap
  calc
    (Polynomial.C ((2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ)) *
      ((reciprocalResidualGeometricPolynomial J δ₁ δ₂ lam β).map
        (algebraMap ℝ ℂ)) ^ m).natDegree
      ≤ (Polynomial.C ((2 * Real.pi * Complex.I) ^ m /
            (m.factorial : ℂ))).natDegree +
          (((reciprocalResidualGeometricPolynomial J δ₁ δ₂ lam β).map
            (algebraMap ℝ ℂ)) ^ m).natDegree :=
        Polynomial.natDegree_mul_le
    _ ≤ 0 + m * (J + 3) := by
      exact Nat.add_le_add (by simp) hpow
    _ ≤ M * (J + 3) := by
      simpa using Nat.mul_le_mul_right (J + 3) hmle


/-- The Taylor polynomial for the weighted residual envelope. The linear
    factor B+Kt is included so its degree is one more than the exponential
    Taylor polynomial. -/
noncomputable def reciprocalWeightedEnvelopeTaylorPolynomial
    (J M : ℕ) (B K δ₁ δ₂ lam β : ℝ) : Polynomial ℂ :=
  (Polynomial.C (B : ℂ) +
    Polynomial.C (K : ℂ) * Polynomial.X) *
      reciprocalResidualExponentialTaylorPolynomial J M δ₁ δ₂ lam β

/-- Evaluation of the weighted complex polynomial is exactly the linear
    amplitude times the finite exponential Taylor sum. -/
theorem reciprocalWeightedEnvelopeTaylorPolynomial_eval
    (J M : ℕ) (B K δ₁ δ₂ lam β t : ℝ) :
    (reciprocalWeightedEnvelopeTaylorPolynomial J M B K δ₁ δ₂ lam β).eval
        (t : ℂ) =
      ((B + K * t : ℝ) : ℂ) *
        unitPhaseTaylor (M + 1)
          (reciprocalResidualGeometricTruncation J δ₁ δ₂ lam β t) := by
  unfold reciprocalWeightedEnvelopeTaylorPolynomial
  rw [Polynomial.eval_mul, Polynomial.eval_add, Polynomial.eval_C,
    Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X,
    reciprocalResidualExponentialTaylorPolynomial_eval]
  push_cast
  ring


/-- The weighted Taylor polynomial has degree at most 1+M(J+3). -/
theorem reciprocalWeightedEnvelopeTaylorPolynomial_natDegree_le
    (J M : ℕ) (B K δ₁ δ₂ lam β : ℝ) :
    (reciprocalWeightedEnvelopeTaylorPolynomial J M B K δ₁ δ₂ lam β).natDegree
      ≤ 1 + M * (J + 3) := by
  unfold reciprocalWeightedEnvelopeTaylorPolynomial
  have hconst : (Polynomial.C (B : ℂ)).natDegree ≤ 1 := by simp
  have hlinear :
      (Polynomial.C (K : ℂ) * Polynomial.X).natDegree ≤ 1 := by
    calc
      (Polynomial.C (K : ℂ) * Polynomial.X).natDegree ≤
          (Polynomial.C (K : ℂ)).natDegree + Polynomial.X.natDegree :=
        Polynomial.natDegree_mul_le
      _ ≤ 1 := by simp
  have hweight :
      (Polynomial.C (B : ℂ) +
        Polynomial.C (K : ℂ) * Polynomial.X).natDegree ≤ 1 := by
    simpa using Polynomial.natDegree_add_le_of_le hconst hlinear
  have hexp := reciprocalResidualExponentialTaylorPolynomial_natDegree_le
    J M δ₁ δ₂ lam β
  exact (Polynomial.natDegree_mul_le).trans (Nat.add_le_add hweight hexp)

/-- Every polynomial of degree at most D is evaluated by the first D+1
    monomial moments. This is the coefficient-extraction bridge to the
    quadratic moment table. -/
theorem polynomial_eval_eq_momentPolynomial_of_natDegree_le
    (p : Polynomial ℂ) (D : ℕ) (hp : p.natDegree ≤ D) (z : ℂ) :
    p.eval z = momentPolynomial D p.coeff z := by
  unfold momentPolynomial
  rw [Polynomial.eval_eq_sum]
  have hsupport : p.support ⊆ Finset.range (D + 1) := by
    intro r hr
    apply Finset.mem_range.mpr
    have hrle := Polynomial.le_natDegree_of_mem_supp r hr
    omega
  rw [Polynomial.sum_eq_of_subset
    (fun (n : ℕ) (a : ℂ) => a * z ^ n)
    (by intro n; simp) hsupport]

/-- The entire weighted Taylor block is exactly a linear combination of
    the reusable quadratic moments, with D=1+M(J+3). -/
theorem reciprocalWeightedEnvelopeTaylorBlock_eq_tableMomentBlock
    (J M K : ℕ) (B Kreal δ₁ δ₂ lam β : ℝ) (q₁ q₂ : ℤ) :
    (∑ k ∈ Finset.range K,
      (reciprocalWeightedEnvelopeTaylorPolynomial J M B Kreal δ₁ δ₂ lam β).eval
        ((k : ℂ) / (K : ℂ)) * quadraticBlockPhase K k q₁ q₂) =
      tableMomentBlock K (1 + M * (J + 3)) q₁ q₂
        (reciprocalWeightedEnvelopeTaylorPolynomial J M B Kreal δ₁ δ₂ lam β).coeff := by
  let P := reciprocalWeightedEnvelopeTaylorPolynomial J M B Kreal δ₁ δ₂ lam β
  have hdeg : P.natDegree ≤ 1 + M * (J + 3) := by
    dsimp [P]
    exact reciprocalWeightedEnvelopeTaylorPolynomial_natDegree_le
      J M B Kreal δ₁ δ₂ lam β
  calc
    (∑ k ∈ Finset.range K,
      P.eval ((k : ℂ) / (K : ℂ)) * quadraticBlockPhase K k q₁ q₂)
      = directMomentBlock K (1 + M * (J + 3)) q₁ q₂ P.coeff := by
          unfold directMomentBlock
          apply Finset.sum_congr rfl
          intro k hk
          rw [polynomial_eval_eq_momentPolynomial_of_natDegree_le
            P (1 + M * (J + 3)) hdeg]
    _ = tableMomentBlock K (1 + M * (J + 3)) q₁ q₂ P.coeff :=
      directMomentBlock_eq_tableMomentBlock K (1 + M * (J + 3)) q₁ q₂ P.coeff

/-- The geometric residual truncation for the original reciprocal phase. -/
noncomputable def reciprocalPhaseResidualGeometricTruncation
    (J : ℕ) (h N B K t : ℝ) (q₁ q₂ : ℤ) : ℝ :=
  reciprocalResidualGeometricTruncation J
    (-h * N * K / B ^ 2 - (q₁ : ℝ))
    (h * N * K ^ 2 / B ^ 3 - (q₂ : ℝ))
    (K / B) (h * N * K ^ 3 / B ^ 4) t

/-- The normalized geometric approximation error for the original
    reciprocal residual. -/
theorem abs_reciprocalPhaseResidual_sub_geometricTruncation_le
    (J : ℕ) (h N B K t : ℝ) (q₁ q₂ : ℤ)
    (hB : 0 < B) (hBK : B + K * t ≠ 0) (hK : 0 ≤ K)
    (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1) :
    |reciprocalPhaseResidual h N B K t q₁ q₂ -
        reciprocalPhaseResidualGeometricTruncation J h N B K t q₁ q₂| ≤
      |h * N * K ^ 3 / B ^ 4| * (K / B) ^ (J + 1) := by
  unfold reciprocalPhaseResidualGeometricTruncation
  rw [reciprocalPhaseResidual_eq_reciprocalResidualModel
    h N B K t q₁ q₂ hB.ne' hBK]
  exact abs_reciprocalResidualModel_sub_geometricTruncation_le
    J _ _ _ _ _ (div_nonneg hK hB.le) ht₀ ht₁

/-- A pointwise approximation error ε on each sample accumulates to at most
    K ε over a block of K samples. -/
theorem norm_sum_approximation_error_le
    (K : ℕ) (f g : ℕ → ℂ) (ε : ℝ)
    (hpoint : ∀ k ∈ Finset.range K, ‖f k - g k‖ ≤ ε) :
    ‖(∑ k ∈ Finset.range K, f k) -
        (∑ k ∈ Finset.range K, g k)‖ ≤ (K : ℝ) * ε := by
  have hsum :
      (∑ k ∈ Finset.range K, f k) -
          (∑ k ∈ Finset.range K, g k) =
        ∑ k ∈ Finset.range K, (f k - g k) := by
    rw [Finset.sum_sub_distrib]
  rw [hsum]
  calc
    ‖∑ k ∈ Finset.range K, (f k - g k)‖
      ≤ ∑ k ∈ Finset.range K, ‖f k - g k‖ := norm_sum_le _ _
    _ ≤ ∑ _k ∈ Finset.range K, ε :=
      Finset.sum_le_sum (fun k hk => hpoint k hk)
    _ = (K : ℝ) * ε := by simp

/-- The weighted reciprocal exponential sum over the integer block
    B, B+1, ..., B+K-1. -/
noncomputable def reciprocalIntegerBlockSum (h N B : ℝ) (K : ℕ) : ℂ :=
  ∑ k ∈ Finset.range K,
    ((B + (k : ℝ) : ℝ) : ℂ) *
      unitPhase (h * N / (B + (k : ℝ)))

/-- The same block written in constant-phase, residual-envelope, and
    quadratic-table coordinates. -/
noncomputable def reciprocalFactoredBlockSum (h N B : ℝ) (K : ℕ)
    (q₁ q₂ : ℤ) : ℂ :=
  ∑ k ∈ Finset.range K,
    unitPhase (h * N / B) *
      reciprocalResidualEnvelope h N B (K : ℝ) q₁ q₂
        ((k : ℝ) / (K : ℝ)) *
      quadraticBlockPhase K k q₁ q₂

/-- Exact factorization of an entire integer block.

This is the bridge from the original reciprocal sum to the reusable
quadratic moment table: the only term not represented by the table phase
is the residual envelope. No approximation is used in this identity.
-/
theorem reciprocalIntegerBlockSum_eq_factored
    (h N B : ℝ) (K : ℕ) (q₁ q₂ : ℤ)
    (hB : 0 < B) (hK : 0 < K) :
    reciprocalIntegerBlockSum h N B K =
      reciprocalFactoredBlockSum h N B K q₁ q₂ := by
  unfold reciprocalIntegerBlockSum reciprocalFactoredBlockSum
  apply Finset.sum_congr rfl
  intro k hk
  have hK0 : (K : ℝ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hK)
  have ht : B + (K : ℝ) * ((k : ℝ) / (K : ℝ)) =
      B + (k : ℝ) := by
    field_simp [hK0]
  have hden : 0 < B + (k : ℝ) := by
    positivity
  have hBK : B + (K : ℝ) * ((k : ℝ) / (K : ℝ)) ≠ 0 := by
    rw [ht]
    exact ne_of_gt hden
  rw [← ht, quadraticBlockPhase_eq_point K k q₁ q₂]
  exact reciprocalSample_factorization_on_block
    h N B (K : ℝ) ((k : ℝ) / (K : ℝ)) q₁ q₂
    (ne_of_gt hB) hBK

end ThreeTen
end DirichletDivisor
