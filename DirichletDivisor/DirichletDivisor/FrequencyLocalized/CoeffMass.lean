module

public import DirichletDivisor.FrequencyLocalized.ExpTaylorMass
public import DirichletDivisor.FrequencyLocalized.CubicShellMomentBlock
public import DirichletDivisor.FrequencyLocalized.LowModeMomentBlock

@[expose] public section

set_option linter.style.whitespace false

/-!
# Coefficient mass `Cc` for the middle and low moment blocks

`CubicShellMomentBlock` and `LowModeMomentBlock` take the coefficient-mass bound
`∑_m ‖c_m‖ ≤ Cc` as the hypothesis `hCc`.  `ExpTaylorMass` proves the abstract bound
`∑_i ‖c_i‖ ≤ (|B| + |K|) · exp (2π (Lam + 2))`.  This file instantiates it at the actual shell
polynomials and produces `hCc` in exactly the form the weighted-error theorems consume:

* middle band: `Lam = 1/2`, so `Cc = W · exp (2π (1/2 + 2))`;
* low band: `Lam = L`, so `Cc = W · exp (2π (L + 2))`,

where `W` is any bound on `B + K_X` over the block set.  Hence `log Cc = O(L + log N)` for
`W = N^{O(1)}`, which fixes the evaluator precision at `O(L + log N)` bits.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- **Middle-band coefficient mass of one shell block.** -/
theorem cubicShell_coeff_mass_le (N X h B n : ℕ) (hN : 2 ^ 36 ≤ N)
    (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (X : ℝ)) (hXB : X ≤ B) (hh : h ≤ cubicCutoff N) :
    ∑ m ∈ Finset.range n, ‖(cubicShellWeightedTaylorPolynomial N X h B).coeff m‖ ≤
      ((B : ℝ) + (cubicBlockLength N X : ℝ)) * Real.exp (2 * Real.pi * (1 / 2 + 2)) := by
  have hNpos : 0 < N := lt_of_lt_of_le (by norm_num) hN
  have hXBr : (X : ℝ) ≤ (B : ℝ) := by exact_mod_cast hXB
  have hhH : (h : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ) :=
    (by exact_mod_cast hh : (h : ℝ) ≤ (cubicCutoff N : ℝ)).trans (cubicCutoff_le N hNpos)
  have hKle := cubicBlockLength_le N X hNpos
  obtain ⟨hβ, hlam0, hlam1⟩ := cubic_shell_beta_lam N hN (h : ℝ) (cubicBlockLength N X : ℝ)
    (B : ℝ) (X : ℝ) (Nat.cast_nonneg h) hhH (Nat.cast_nonneg _) hKle hXlow hXBr
  have hβ' : |cubicShellBeta h N X B| ≤ 1 / 32 := hβ
  have hlam0' : 0 ≤ cubicShellLambda N X B := hlam0
  have hlam1' : cubicShellLambda N X B ≤ 1 := hlam1
  have hβJ : |cubicShellBeta h N X B| * (((8 : ℕ) : ℝ) + 1) ≤ 1 := by
    push_cast
    linarith
  have key := weightedTaylor_geometric_mass_le 8 (cubicTaylorOrder N)
    (cubicShellDelta1 h N X B) (cubicShellDelta2 h N X B) (cubicShellDelta3 h N X B)
    (cubicShellLambda N X B) (cubicShellBeta h N X B) (1 / 2) (B : ℝ)
    (cubicBlockLength N X : ℝ) (cubicShellDelta1_abs_le h N X B)
    (cubicShellDelta2_abs_le h N X B) (cubicShellDelta3_abs_le h N X B)
    hlam0' hlam1' hβJ n
  rw [abs_of_nonneg (Nat.cast_nonneg B), abs_of_nonneg (Nat.cast_nonneg _)] at key
  exact key

/-- **`hCc` for the middle band**, in the form consumed by
`cubicShellOracle_weighted_error_le`: `Cc = W · exp (2π (1/2 + 2))` whenever every block has
`B + K_X ≤ W`. -/
theorem cubicShell_hCc (N : ℕ) (hN : 2 ^ 36 ≤ N) (Hs : Finset ℕ)
    (hHs : Hs ⊆ Finset.Icc 1 (cubicCutoff N)) (T : Finset (ℕ × ℕ)) (W : ℝ)
    (hT : ∀ p ∈ T, (N : ℝ) ^ (3 / 10 : ℝ) ≤ (p.1 : ℝ) ∧ p.1 ≤ p.2 ∧
      (p.2 : ℝ) + (cubicBlockLength N p.1 : ℝ) ≤ W) :
    ∀ h ∈ Hs, ∀ p ∈ T,
      ∑ m ∈ Finset.range (cubicShellMomentDegree N + 1),
        ‖(cubicShellWeightedTaylorPolynomial N p.1 h p.2).coeff m‖ ≤
      W * Real.exp (2 * Real.pi * (1 / 2 + 2)) := by
  intro h hh p hp
  obtain ⟨hXlow, hXB, hW⟩ := hT p hp
  have hcut : h ≤ cubicCutoff N := (Finset.mem_Icc.1 (hHs hh)).2
  exact (cubicShell_coeff_mass_le N p.1 h p.2 _ hN hXlow hXB hcut).trans
    (mul_le_mul_of_nonneg_right hW (Real.exp_pos _).le)

/-- **Low-band coefficient mass of one shell block.** -/
theorem lowShell_coeff_mass_le (N X h L B n : ℕ) (hN : 2 ^ 36 ≤ N)
    (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (X : ℝ)) (hXB : X ≤ B) (hhL : h ≤ L)
    (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ)) :
    ∑ m ∈ Finset.range n, ‖(lowShellWeightedTaylorPolynomial N X h L B).coeff m‖ ≤
      ((B : ℝ) + (cubicBlockLength N X : ℝ)) * Real.exp (2 * Real.pi * ((L : ℝ) + 2)) := by
  have hNpos : 0 < N := lt_of_lt_of_le (by norm_num) hN
  have hXBr : (X : ℝ) ≤ (B : ℝ) := by exact_mod_cast hXB
  have hhLr : (h : ℝ) ≤ (L : ℝ) := by exact_mod_cast hhL
  have hhH : (h : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ) := hhLr.trans hLH
  have hKle := cubicBlockLength_le N X hNpos
  obtain ⟨hβ, hlam0, hlam1⟩ := cubic_shell_beta_lam N hN (h : ℝ) (cubicBlockLength N X : ℝ)
    (B : ℝ) (X : ℝ) (Nat.cast_nonneg h) hhH (Nat.cast_nonneg _) hKle hXlow hXBr
  have hβ' : |cubicShellBeta h N X B| ≤ 1 / 32 := hβ
  have hlam0' : 0 ≤ cubicShellLambda N X B := hlam0
  have hlam1' : cubicShellLambda N X B ≤ 1 := hlam1
  have hβJ : |cubicShellBeta h N X B| * (((8 : ℕ) : ℝ) + 1) ≤ 1 := by
    push_cast
    linarith
  have hδ3 := lowShellDelta3_abs_le N X h L B hNpos hhL hXlow hXB
  have key := weightedTaylor_geometric_mass_le 8 (lowEnvOrder N L)
    (cubicShellDelta1 h N X B) (cubicShellDelta2 h N X B) (-(cubicC3 h N X B))
    (cubicShellLambda N X B) (cubicShellBeta h N X B) (L : ℝ) (B : ℝ)
    (cubicBlockLength N X : ℝ) (cubicShellDelta1_abs_le h N X B)
    (cubicShellDelta2_abs_le h N X B) hδ3 hlam0' hlam1' hβJ n
  rw [abs_of_nonneg (Nat.cast_nonneg B), abs_of_nonneg (Nat.cast_nonneg _)] at key
  exact key

/-- **`hCc` for the low band**, in the form consumed by `lowShellOracle_weighted_error_le`:
`Cc = W · exp (2π (L + 2))` whenever every block has `B + K_X ≤ W`.  Here
`log Cc = log W + 2π (L + 2) = O(L + log N)`. -/
theorem lowShell_hCc (N L : ℕ) (hN : 2 ^ 36 ≤ N)
    (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ)) (T : Finset (ℕ × ℕ)) (W : ℝ)
    (hT : ∀ p ∈ T, (N : ℝ) ^ (3 / 10 : ℝ) ≤ (p.1 : ℝ) ∧ p.1 ≤ p.2 ∧
      (p.2 : ℝ) + (cubicBlockLength N p.1 : ℝ) ≤ W) :
    ∀ h ∈ Finset.Icc 1 L, ∀ p ∈ T,
      ∑ m ∈ Finset.range (lowShellMomentDegree N L + 1),
        ‖(lowShellWeightedTaylorPolynomial N p.1 h L p.2).coeff m‖ ≤
      W * Real.exp (2 * Real.pi * ((L : ℝ) + 2)) := by
  intro h hh p hp
  obtain ⟨hXlow, hXB, hW⟩ := hT p hp
  have hhL : h ≤ L := (Finset.mem_Icc.1 hh).2
  exact (lowShell_coeff_mass_le N p.1 h L p.2 _ hN hXlow hXB hhL hLH).trans
    (mul_le_mul_of_nonneg_right hW (Real.exp_pos _).le)

end ThreeTen
end DirichletDivisor
