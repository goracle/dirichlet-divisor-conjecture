import DirichletDivisor.BlockLemma7

set_option linter.style.whitespace false

namespace DirichletDivisor

open Polynomial Finset

/-- Nearest-integer phase coefficients `q_j = round (A C(1/2,j) ρ^j)`. -/
noncomputable def phaseQ (A ρ : ℝ) (j : ℕ) : ℤ := round (A * Ring.choose (1 / 2 : ℝ) j * ρ ^ j)

theorem phaseQ_round (A ρ : ℝ) (j : ℕ) :
    ‖(A : ℂ) * Ring.choose (1 / 2 : ℂ) j * (ρ : ℂ) ^ j - (phaseQ A ρ j : ℂ)‖ ≤ 1 / 2 := by
  have h : (A : ℂ) * Ring.choose (1 / 2 : ℂ) j * (ρ : ℂ) ^ j
      = ((A * Ring.choose (1 / 2 : ℝ) j * ρ ^ j : ℝ) : ℂ) := by
    push_cast
    rfl
  rw [h]
  have : ((A * Ring.choose (1 / 2 : ℝ) j * ρ ^ j : ℝ) : ℂ) - (phaseQ A ρ j : ℂ)
      = (((A * Ring.choose (1 / 2 : ℝ) j * ρ ^ j : ℝ) - (phaseQ A ρ j : ℝ) : ℝ) : ℂ) := by
    push_cast; ring
  rw [this, Complex.norm_real, Real.norm_eq_abs]
  unfold phaseQ
  exact abs_sub_round _

/-- Condition (9): `2^20 N a K^10 ≤ B^9` gives the tail scale `A ρ^5 ≤ 1` for `A = 2√(N a B)`,
`ρ = K/B`. -/
theorem tail_scale_le (N a B K : ℝ) (hN : 0 ≤ N) (ha : 0 < a) (hB : 0 < B) (hK : 0 ≤ K)
    (h9 : 2 ^ 20 * N * a * K ^ 10 ≤ B ^ 9) :
    2 * Real.sqrt (N * a * B) * (K / B) ^ 5 ≤ 1 := by
  have hnn : 0 ≤ 2 * Real.sqrt (N * a * B) * (K / B) ^ 5 := by positivity
  have hsq : (2 * Real.sqrt (N * a * B) * (K / B) ^ 5) ^ 2 ≤ 1 := by
    have : (2 * Real.sqrt (N * a * B) * (K / B) ^ 5) ^ 2 = 4 * (N * a * B) * K ^ 10 / B ^ 10 := by
      rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity), ← pow_mul, div_pow]
      field_simp; ring
    rw [this, div_le_one (by positivity)]
    nlinarith [pow_pos hB 9, mul_nonneg hN ha.le, pow_nonneg hK 10]
  nlinarith [sq_nonneg (2 * Real.sqrt (N * a * B) * (K / B) ^ 5 - 1)]

/-- **Lemma 7 instantiated** at `A = 2√(NaB)`, `ρ = K/B`, nearest-integer coefficients, under the
paper's admissibility conditions `8K ≤ B`, `2^20 N a K^10 ≤ B^9`, `2 ≤ aB`. -/
theorem block_lemma7_inst (c : ℂ) (γ δ s L N a B K : ℝ)
    (hγ : 0 ≤ γ) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) (hL : 0 ≤ L) (hN : 0 ≤ N)
    (ha : 0 < a) (hB : 0 < B) (hK0 : 0 ≤ K) (hK : 8 * K ≤ B) (haB : 2 ≤ a * B)
    (h9 : 2 ^ 20 * N * a * K ^ 10 ≤ B ^ 9) (D q' : ℕ) :
    let A : ℝ := 2 * Real.sqrt (N * a * B)
    let M : ℝ := ‖c‖ * ((3 / 2 : ℝ) ^ s * Real.exp (4 * Real.pi * L * (3 * a * K / (16 * Real.sqrt (a * B / 2)))))
          * Real.exp (2 * Real.pi * 32)
    ∃ P' : ℂ[X], P'.natDegree ≤ D ∧
      (∀ x : ℝ, 0 ≤ x → x ≤ 1 →
        ‖blockF c γ δ s L a B K (phaseV A (K / B) (phaseQ A (K / B))) (x : ℂ) - P'.eval (x : ℂ)‖
          ≤ 2 * M * (1 / 2 : ℝ) ^ D + (D + 1) * (1 / 2 : ℝ) ^ q') ∧
      ∑ i ∈ range (D + 1), ‖P'.coeff i‖ ≤ 3 * M * (lam / 2) ^ D + (D + 1) * (1 / 2 : ℝ) ^ q' := by
  intro A M
  obtain ⟨P', h1, _, h3, h4⟩ := block_lemma7 c γ δ s L a B K A (phaseQ A (K / B)) hγ hδ0 hδ1 hs hL ha
    hB hK0 hK haB (by positivity) (fun j _ => phaseQ_round A (K / B) j)
    (tail_scale_le N a B K hN ha hB hK0 h9) D q'
  exact ⟨P', h1, h3, h4⟩

end DirichletDivisor
