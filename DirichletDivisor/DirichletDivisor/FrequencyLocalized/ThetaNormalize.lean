module

public import DirichletDivisor.FrequencyLocalized.TruncatedThetaReduction

@[expose] public section

set_option linter.style.whitespace false

/-!
# Normalising the parameters of the truncated theta sum

`thetaSum n z τ = ∑_{k<n} e(zk + τk²)`.  Because `k² ≡ k (mod 2)`,

  `thetaSum n z (τ + a/2) = thetaSum n (z + a/2) τ`   for every integer `a`,

so the quadratic coefficient can always be brought into `[-1/4, 1/4]`; the linear one is then
reduced mod `1` into `[-1/2, 1/2]`, and a negative quadratic coefficient is removed by complex
conjugation.  No parity splitting of the sum is needed.  `thetaNormalize` returns the
normalised parameters together with a conjugation flag.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `k² ≡ k (mod 2)`: shifting `τ` by `a/2` is the same as shifting `z` by `a/2`. -/
theorem thetaSum_add_half_int (n : ℕ) (z τ : ℝ) (a : ℤ) :
    thetaSum n z (τ + (a : ℝ) / 2) = thetaSum n (z + (a : ℝ) / 2) τ := by
  unfold thetaSum
  apply Finset.sum_congr rfl
  intro k _
  obtain ⟨j, hj⟩ := Int.even_mul_pred_self (k : ℤ)
  have hj' : (k : ℝ) * ((k : ℝ) - 1) = (j : ℝ) + (j : ℝ) := by exact_mod_cast hj
  have h : z * (k : ℝ) + (τ + (a : ℝ) / 2) * (k : ℝ) ^ 2 =
      ((z + (a : ℝ) / 2) * (k : ℝ) + τ * (k : ℝ) ^ 2) + ((a * j : ℤ) : ℝ) := by
    push_cast
    linear_combination ((a : ℝ) / 2) * hj'
  rw [h, unitPhase_add_int]

/-- The nearest multiple of `1/2` to `τ`, as an integer `a` with `τ ≈ a/2`. -/
def thetaA (τ : ℝ) : ℤ := round (2 * τ)

/-- The reduced quadratic coefficient `τ - a/2 ∈ [-1/4, 1/4]`. -/
noncomputable def thetaT1 (τ : ℝ) : ℝ := τ - (thetaA τ : ℝ) / 2

/-- The reduced linear coefficient, in `[-1/2, 1/2]`. -/
noncomputable def thetaZ2 (z τ : ℝ) : ℝ :=
  (z + (thetaA τ : ℝ) / 2) - ((round (z + (thetaA τ : ℝ) / 2) : ℤ) : ℝ)

theorem thetaSum_eq_Z2_T1 (n : ℕ) (z τ : ℝ) :
    thetaSum n z τ = thetaSum n (thetaZ2 z τ) (thetaT1 τ) := by
  have e1 : thetaSum n z τ = thetaSum n (z + (thetaA τ : ℝ) / 2) (thetaT1 τ) := by
    have := thetaSum_add_half_int n z (thetaT1 τ) (thetaA τ)
    rw [show thetaT1 τ + (thetaA τ : ℝ) / 2 = τ by unfold thetaT1; ring] at this
    exact this
  have e2 : thetaSum n (thetaZ2 z τ) (thetaT1 τ) =
      thetaSum n (z + (thetaA τ : ℝ) / 2) (thetaT1 τ) := by
    have := thetaSum_add_int_left n (thetaZ2 z τ) (thetaT1 τ)
      (round (z + (thetaA τ : ℝ) / 2))
    rw [show thetaZ2 z τ + ((round (z + (thetaA τ : ℝ) / 2) : ℤ) : ℝ) =
        z + (thetaA τ : ℝ) / 2 by unfold thetaZ2; ring] at this
    exact this.symm
  rw [e1, e2]

/-- Normalised parameters `(z', τ', conj?)` with `|z'| ≤ 1/2`, `0 ≤ τ' ≤ 1/4`. -/
noncomputable def thetaNormalize (z τ : ℝ) : ℝ × ℝ × Bool :=
  if thetaT1 τ < 0 then (-(thetaZ2 z τ), -(thetaT1 τ), true)
  else (thetaZ2 z τ, thetaT1 τ, false)

theorem thetaSum_normalize (n : ℕ) (z τ : ℝ) :
    thetaSum n z τ =
      if (thetaNormalize z τ).2.2 then
        (starRingEnd ℂ) (thetaSum n (thetaNormalize z τ).1 (thetaNormalize z τ).2.1)
      else thetaSum n (thetaNormalize z τ).1 (thetaNormalize z τ).2.1 := by
  rw [thetaSum_eq_Z2_T1]
  unfold thetaNormalize
  by_cases h : thetaT1 τ < 0
  · simp only [h, if_true]
    rw [thetaSum_neg, Complex.conj_conj]
  · simp only [h, if_false]
    simp

theorem thetaNormalize_bounds (z τ : ℝ) :
    |(thetaNormalize z τ).1| ≤ 1 / 2 ∧ 0 ≤ (thetaNormalize z τ).2.1 ∧
      (thetaNormalize z τ).2.1 ≤ 1 / 4 := by
  have hT : |thetaT1 τ| ≤ 1 / 4 := by
    have := abs_sub_round (2 * τ)
    rw [abs_le] at this ⊢
    unfold thetaT1 thetaA
    constructor <;> linarith [this.1, this.2]
  have hZ : |thetaZ2 z τ| ≤ 1 / 2 := by
    unfold thetaZ2
    exact abs_sub_round _
  rw [abs_le] at hT hZ
  unfold thetaNormalize
  by_cases h : thetaT1 τ < 0
  · simp only [h, if_true]
    refine ⟨?_, ?_, ?_⟩
    · rw [abs_neg, abs_le]; exact hZ
    · linarith
    · linarith [hT.1]
  · simp only [h, if_false]
    push Not at h
    refine ⟨?_, h, hT.2⟩
    rw [abs_le]; exact hZ

end ThreeTen
end DirichletDivisor
