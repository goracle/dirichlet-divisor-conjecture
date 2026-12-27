module

public import DirichletDivisor.FrequencyLocalized.MordellEdgeExplicit
public import DirichletDivisor.FrequencyLocalized.MordellCentralExplicit
public import DirichletDivisor.FrequencyLocalized.ExpTailExplicit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Edge window: closed-form parameters (`ρ = 1/16`, `r = 5/16`, `|β| w ≤ 1/20`)
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Peeled-part parameters: accuracy parameter `δ' = 3δ/8` reuses the central formulas. -/
noncomputable def edgeDeltaP (δ : ℝ) : ℝ := 3 * δ / 8
noncomputable def edgeYp (δ : ℝ) : ℝ := centralY (edgeDeltaP δ)
noncomputable def edgeNp (σ δ : ℝ) : ℕ :=
  ⌈(2 * Real.pi * σ * edgeYp δ + 2 * Real.pi * (1 / 2 + 5 / 16) + Real.pi * Real.sqrt 2) *
    edgeYp δ ^ 2 * 40 / δ⌉₊ + 1

theorem edge_peeled_ok (σ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (n : ℕ) (hn : centralN (edgeDeltaP δ) ≤ n)
    (q : ℝ) (hq0 : 0 ≤ q) (hq : q ≤ 4 / 5) :
    ((8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16)))) * q ^ n +
        peeledQuadErr σ (5 / 16) (edgeYp δ) (edgeNp σ δ)) / (1 - q) ≤ δ / 2 := by
  have hδ' : 0 < edgeDeltaP δ := by unfold edgeDeltaP; positivity
  obtain ⟨h1, h2⟩ := centralParams_ok σ (1 / 4) (edgeDeltaP δ) (by norm_num [abs_of_pos]) hδ'
  have hg : (Real.sqrt 2 / 2 - 2 * (|(1 / 4 : ℝ)| + 1 / 16)) =
      Real.sqrt 2 / 2 - 2 * (5 / 16) := by rw [abs_of_pos (by norm_num)]; norm_num
  simp only [hg] at h1 h2
  have hdp : edgeDeltaP δ / 15 = δ / 40 := by unfold edgeDeltaP; ring
  rw [hdp] at h1 h2
  have hC0 : 0 < 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16))) := by
    have := sqrt_two_div_two_gt
    have : 0 < Real.sqrt 2 / 2 - 2 * (5 / 16) := by linarith
    positivity
  have hpow : q ^ n ≤ (4 / 5) ^ centralN (edgeDeltaP δ) :=
    (pow_le_pow_left₀ hq0 hq n).trans (pow_le_pow_of_le_one (by norm_num) (by norm_num) hn)
  have hA : (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16)))) * q ^ n < δ / 40 :=
    (mul_le_mul_of_nonneg_left hpow hC0.le).trans_lt h1
  -- quadrature part
  have hY0 : 0 ≤ edgeYp δ := by
    unfold edgeYp centralY
    have : 0 ≤ centralLam (edgeDeltaP δ) := le_max_left _ _
    positivity
  set K1 : ℝ := 2 * Real.pi * σ * edgeYp δ + 2 * Real.pi * (1 / 2 + 5 / 16) + Real.pi * Real.sqrt 2
    with hK1
  have hK1p : 0 < K1 := by positivity
  have hN : K1 * edgeYp δ ^ 2 * 40 / δ < (edgeNp σ δ : ℝ) := by
    show K1 * edgeYp δ ^ 2 * 40 / δ < ((⌈K1 * edgeYp δ ^ 2 * 40 / δ⌉₊ + 1 : ℕ) : ℝ)
    push_cast
    have := Nat.le_ceil (K1 * edgeYp δ ^ 2 * 40 / δ)
    linarith
  have hNp : (0 : ℝ) < edgeNp σ δ := lt_of_le_of_lt (by positivity) hN
  have hB : K1 * ((0 - -edgeYp δ) ^ 2 / (2 * (edgeNp σ δ : ℝ)) +
      (edgeYp δ - 0) ^ 2 / (2 * (edgeNp σ δ : ℝ))) < δ / 40 := by
    have e : K1 * ((0 - -edgeYp δ) ^ 2 / (2 * (edgeNp σ δ : ℝ)) +
        (edgeYp δ - 0) ^ 2 / (2 * (edgeNp σ δ : ℝ))) = K1 * edgeYp δ ^ 2 / (edgeNp σ δ : ℝ) := by
      field_simp; ring
    rw [e, div_lt_iff₀ hNp]
    rw [div_lt_iff₀ hδ] at hN
    nlinarith
  have hQ : peeledQuadErr σ (5 / 16) (edgeYp δ) (edgeNp σ δ) < δ / 20 := by
    have e : peeledQuadErr σ (5 / 16) (edgeYp δ) (edgeNp σ δ) =
        8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16))) * edgeYp δ) /
          (Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16))) +
        K1 * ((0 - -edgeYp δ) ^ 2 / (2 * (edgeNp σ δ : ℝ)) +
          (edgeYp δ - 0) ^ 2 / (2 * (edgeNp σ δ : ℝ))) := rfl
    rw [e]
    have h2' : 8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16))) * edgeYp δ) /
          (Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16))) < δ / 40 := h2
    linarith
  rw [div_le_iff₀ (by linarith)]
  nlinarith

end ThreeTen
end DirichletDivisor
