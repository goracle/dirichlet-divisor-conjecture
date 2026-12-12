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

The file proves only exact algebra and the exact table-reuse identity. The first
repository build is the next validation step.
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
