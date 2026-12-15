module

public import DirichletDivisor.ThreeTen.ReciprocalMomentTable
public import DirichletDivisor.FrequencyLocalized.CubicBalance

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-! # Cubic block phase, key periodicity, and the exact sample factorization

Cubic analogue of the first layer of `ReciprocalMomentTable`: keys `(q₁ mod K, q₂ mod K², q₃ mod K³)`
and the exact identity splitting a block sample into
`unitPhase(hN/B) · (residual envelope) · (cubic chirp)`.  No approximation is made here. -/

/-- A natural-cube shift is an integer period of the unit phase. -/
theorem unitPhase_add_nat_cube (x : ℝ) (n : ℕ) :
    unitPhase (x + (n : ℝ) ^ 3) = unitPhase x := by
  have hn : (n : ℝ) ^ 3 = ((n ^ 3 : ℤ) : ℝ) := by
    norm_cast
  rw [hn]
  exact unitPhase_add_int x (n ^ 3 : ℤ)

/-- The rounded cubic phase sampled on a block of length `K`. -/
noncomputable def cubicBlockPhase (K k : ℕ) (q₁ q₂ q₃ : ℤ) : ℂ :=
  unitPhase
    ((q₁ : ℝ) * ((k : ℝ) / (K : ℝ)) + (q₂ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)
      + (q₃ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 3))

theorem cubicBlockPhase_add_linear_period (K k : ℕ) (hK : 0 < K) (q₁ q₂ q₃ : ℤ) :
    cubicBlockPhase K k (q₁ + (K : ℤ)) q₂ q₃ = cubicBlockPhase K k q₁ q₂ q₃ := by
  have hK0 : (K : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hK)
  have harg :
      ((q₁ + (K : ℤ) : ℤ) : ℝ) * ((k : ℝ) / (K : ℝ)) + (q₂ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)
          + (q₃ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 3) =
        ((q₁ : ℝ) * ((k : ℝ) / (K : ℝ)) + (q₂ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)
          + (q₃ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 3)) + (k : ℤ) := by
    push_cast
    field_simp [hK0]
    <;> ring
  unfold cubicBlockPhase
  rw [harg, unitPhase_add_int]

theorem cubicBlockPhase_add_quadratic_period (K k : ℕ) (hK : 0 < K) (q₁ q₂ q₃ : ℤ) :
    cubicBlockPhase K k q₁ (q₂ + (K : ℤ) ^ 2) q₃ = cubicBlockPhase K k q₁ q₂ q₃ := by
  have hK0 : (K : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hK)
  have harg :
      (q₁ : ℝ) * ((k : ℝ) / (K : ℝ)) + ((q₂ + (K : ℤ) ^ 2 : ℤ) : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)
          + (q₃ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 3) =
        ((q₁ : ℝ) * ((k : ℝ) / (K : ℝ)) + (q₂ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)
          + (q₃ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 3)) + (k : ℝ) ^ 2 := by
    push_cast
    field_simp [hK0]
    <;> ring
  unfold cubicBlockPhase
  rw [harg]
  exact unitPhase_add_nat_sq _ k

theorem cubicBlockPhase_add_cubic_period (K k : ℕ) (hK : 0 < K) (q₁ q₂ q₃ : ℤ) :
    cubicBlockPhase K k q₁ q₂ (q₃ + (K : ℤ) ^ 3) = cubicBlockPhase K k q₁ q₂ q₃ := by
  have hK0 : (K : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hK)
  have harg :
      (q₁ : ℝ) * ((k : ℝ) / (K : ℝ)) + (q₂ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)
          + ((q₃ + (K : ℤ) ^ 3 : ℤ) : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 3) =
        ((q₁ : ℝ) * ((k : ℝ) / (K : ℝ)) + (q₂ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)
          + (q₃ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 3)) + (k : ℝ) ^ 3 := by
    push_cast
    field_simp [hK0]
    <;> ring
  unfold cubicBlockPhase
  rw [harg]
  exact unitPhase_add_nat_cube _ k

/-- The `r`-th normalized moment of the cubic phase table. -/
noncomputable def cubicMoment (K r : ℕ) (q₁ q₂ q₃ : ℤ) : ℂ :=
  ∑ k ∈ Finset.range K, (((k : ℂ) / (K : ℂ)) ^ r) * cubicBlockPhase K k q₁ q₂ q₃

theorem cubicMoment_add_linear_period (K r : ℕ) (hK : 0 < K) (q₁ q₂ q₃ : ℤ) :
    cubicMoment K r (q₁ + (K : ℤ)) q₂ q₃ = cubicMoment K r q₁ q₂ q₃ := by
  unfold cubicMoment
  apply Finset.sum_congr rfl
  intro k _
  rw [cubicBlockPhase_add_linear_period K k hK]

theorem cubicMoment_add_quadratic_period (K r : ℕ) (hK : 0 < K) (q₁ q₂ q₃ : ℤ) :
    cubicMoment K r q₁ (q₂ + (K : ℤ) ^ 2) q₃ = cubicMoment K r q₁ q₂ q₃ := by
  unfold cubicMoment
  apply Finset.sum_congr rfl
  intro k _
  rw [cubicBlockPhase_add_quadratic_period K k hK]

theorem cubicMoment_add_cubic_period (K r : ℕ) (hK : 0 < K) (q₁ q₂ q₃ : ℤ) :
    cubicMoment K r q₁ q₂ (q₃ + (K : ℤ) ^ 3) = cubicMoment K r q₁ q₂ q₃ := by
  unfold cubicMoment
  apply Finset.sum_congr rfl
  intro k _
  rw [cubicBlockPhase_add_cubic_period K k hK]

/-- The exact residual after rounding the linear, quadratic and cubic coefficients. -/
noncomputable def cubicPhaseResidual (h N B K t : ℝ) (q₁ q₂ q₃ : ℤ) : ℝ :=
  (-h * N * K / B ^ 2 - (q₁ : ℝ)) * t + (h * N * K ^ 2 / B ^ 3 - (q₂ : ℝ)) * t ^ 2
    + (-(h * N * K ^ 3 / B ^ 4) - (q₃ : ℝ)) * t ^ 3
    + h * N * K ^ 4 * t ^ 4 / (B ^ 4 * (B + K * t))

/-- The non-polynomial envelope left after extracting the rounded cubic phase. -/
noncomputable def cubicResidualEnvelope (h N B K : ℝ) (q₁ q₂ q₃ : ℤ) (t : ℝ) : ℂ :=
  ((B + K * t : ℝ) : ℂ) * unitPhase (cubicPhaseResidual h N B K t q₁ q₂ q₃)

/-- The cubic chirp at an arbitrary normalized point. -/
noncomputable def cubicPointPhase (t : ℝ) (q₁ q₂ q₃ : ℤ) : ℂ :=
  unitPhase ((q₁ : ℝ) * t + (q₂ : ℝ) * t ^ 2 + (q₃ : ℝ) * t ^ 3)

/-- The table phase is the point phase at the normalized sample `k/K`. -/
theorem cubicBlockPhase_eq_point (K k : ℕ) (q₁ q₂ q₃ : ℤ) :
    cubicBlockPhase K k q₁ q₂ q₃ = cubicPointPhase ((k : ℝ) / (K : ℝ)) q₁ q₂ q₃ := by
  rfl

/-- Exact sample factorization: no approximation. -/
theorem reciprocalSample_cubic_factorization (h N B K t : ℝ) (q₁ q₂ q₃ : ℤ)
    (hB : B ≠ 0) (hBK : B + K * t ≠ 0) :
    ((B + K * t : ℝ) : ℂ) * unitPhase (h * N / (B + K * t)) =
      unitPhase (h * N / B) * cubicResidualEnvelope h N B K q₁ q₂ q₃ t *
        cubicPointPhase t q₁ q₂ q₃ := by
  have hsplit := reciprocalPhase_cubic_rounded_split h N B K t q₁ q₂ q₃ hB hBK
  have hsplit' :
      h * N / (B + K * t) =
        h * N / B + ((q₁ : ℝ) * t + (q₂ : ℝ) * t ^ 2 + (q₃ : ℝ) * t ^ 3) +
          cubicPhaseResidual h N B K t q₁ q₂ q₃ := by
    rw [hsplit]
    unfold cubicPhaseResidual
    ring
  unfold cubicResidualEnvelope cubicPointPhase
  rw [hsplit', unitPhase_add, unitPhase_add]
  ring

end ThreeTen
end DirichletDivisor
