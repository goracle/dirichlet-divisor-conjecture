module

public import DirichletDivisor.ThreeTen.GlobalSymbolTerms
public import DirichletDivisor.ThreeTen.RhoAsymptotics

set_option linter.style.whitespace false

@[expose] public section

/-!
# The order-16 rho-chain derivative bound

This module assembles the 17 terms in the exact rho-chain formula.
It proves the two coordinate-side envelopes before converting them to
the physical v-variable:
O(R^16 rho^16) for rho <= 1, and O(R^16 rho^-12) for rho >= 1.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The order-16 symbol after composition with the global Morse coordinate. -/
noncomputable def symGV (α : ℝ) (R : ℕ) : ℝ → ℝ :=
  fun v => symG α R (r v)

/-- Small-rho endpoint of the order-16 chain sum. -/
theorem exists_comp_r_order16_small :
    ∃ C : ℝ, 0 ≤ C ∧
      ∀ (R : ℕ) (α v : ℝ), 16 ≤ R → 0 ≤ α → r v ≤ 1 →
        |iteratedDeriv 16 (symGV α R) v| ≤
          C * (R : ℝ) ^ 16 * (r v) ^ 16 := by
  obtain ⟨Cc, hCc, hCoeff⟩ := exists_uniform_rhoDerivCoeff_small_16
  obtain ⟨Cg, hCg, hSym⟩ := exists_uniform_symG_derivatives_16
  refine ⟨17 * 16 * Cc * Cg, by positivity, ?_⟩
  intro R α v hR16 hα hρsmall
  have hR1 : 1 ≤ R := by omega
  have hρpos : 0 < r v := r_pos v
  have hρrange : r v ∈ Set.Icc (0 : ℝ) 1 := ⟨hρpos.le, hρsmall⟩
  have hchain := abs_iteratedDeriv_comp_r_le (symG α R)
    (fun j ρ hρ => differentiableAt_iteratedDeriv_symG α R j ρ hρ) 16 v
  have hterm : ∀ j ∈ Finset.range 17,
      |rhoDerivCoeff 16 j (r v)| *
        |iteratedDeriv j (symG α R) (r v)| ≤
          16 * Cc * Cg * (R : ℝ) ^ 16 * (r v) ^ 16 := by
    intro j hj
    have hjlt : j < 17 := Finset.mem_range.mp hj
    have hj16 : j ≤ 16 := Nat.le_of_lt_succ hjlt
    have hjR : j ≤ R := Nat.le_trans hj16 hR16
    have hc := hCoeff j hj16 (r v) hρrange
    have hg := hSym j hj16 R α (r v) hR1 hjR hα hρpos
    exact rho_symbol_term_small Cc Cg hCc hCg R j α (r v)
      hR1 hj16 hρrange hρpos hc hg
  have hsum := Finset.sum_le_sum hterm
  have hsumConst :
      (∑ j ∈ Finset.range 17,
        16 * Cc * Cg * (R : ℝ) ^ 16 * (r v) ^ 16) =
      17 * (16 * Cc * Cg * (R : ℝ) ^ 16 * (r v) ^ 16) := by
    simp
  calc
    |iteratedDeriv 16 (symGV α R) v|
        ≤ ∑ j ∈ Finset.range 17,
            |rhoDerivCoeff 16 j (r v)| *
              |iteratedDeriv j (symG α R) (r v)| := by
                change |iteratedDeriv 16
                  (fun x => symG α R (r x)) v| ≤ _
                exact hchain
    _ ≤ ∑ j ∈ Finset.range 17,
          16 * Cc * Cg * (R : ℝ) ^ 16 * (r v) ^ 16 := hsum
    _ = 17 * (16 * Cc * Cg * (R : ℝ) ^ 16 * (r v) ^ 16) := hsumConst
    _ = (17 * 16 * Cc * Cg) * (R : ℝ) ^ 16 * (r v) ^ 16 := by ring

/-- Large-rho endpoint of the order-16 chain sum. -/
theorem exists_comp_r_order16_large :
    ∃ C : ℝ, 0 ≤ C ∧
      ∀ (R : ℕ) (α v : ℝ), 16 ≤ R → 0 ≤ α → 1 ≤ r v →
        |iteratedDeriv 16 (symGV α R) v| ≤
          C * (R : ℝ) ^ 16 * (r v)⁻¹ ^ 12 := by
  obtain ⟨Cc, hCc, hCoeff⟩ := exists_uniform_rhoDerivCoeff_large_off_16
  obtain ⟨Cg, hCg, hSym⟩ := exists_uniform_symG_derivatives_16
  refine ⟨16 * (16 * Cc * Cg + Cg), by positivity, ?_⟩
  intro R α v hR16 hα hρlarge
  have hR1 : 1 ≤ R := by omega
  have hρpos : 0 < r v := r_pos v
  have hchain := abs_iteratedDeriv_comp_r_le (symG α R)
    (fun j ρ hρ => differentiableAt_iteratedDeriv_symG α R j ρ hρ) 16 v
  let term (j : ℕ) : ℝ :=
    |rhoDerivCoeff 16 j (r v)| *
      |iteratedDeriv j (symG α R) (r v)|
  have hsplit :
      (∑ j ∈ Finset.range 17, term j) =
        (∑ j ∈ Finset.range 16, term j) + term 16 := by
    rw [show 17 = 16 + 1 by norm_num]
    rw [Finset.sum_range_succ _ 16]
  have hoff : ∀ j ∈ Finset.range 16,
      term j ≤ 16 * Cc * Cg * (R : ℝ) ^ 16 * (r v)⁻¹ ^ 12 := by
    intro j hj
    have hjlt : j < 16 := Finset.mem_range.mp hj
    have hj16 : j ≤ 16 := Nat.le_of_lt hjlt
    have hjR : j ≤ R := Nat.le_trans hj16 hR16
    have hc := hCoeff j hj16 hjlt (r v) hρlarge
    have hg := hSym j hj16 R α (r v) hR1 hjR hα hρpos
    exact rho_symbol_term_large_off Cc Cg hCc hCg R j α (r v)
      hR1 hj16 hρlarge hc hg
  have hoffSum :
      (∑ j ∈ Finset.range 16, term j) ≤
        ∑ j ∈ Finset.range 16,
          16 * Cc * Cg * (R : ℝ) ^ 16 * (r v)⁻¹ ^ 12 :=
    Finset.sum_le_sum hoff
  have hoffConst :
      (∑ j ∈ Finset.range 16,
        16 * Cc * Cg * (R : ℝ) ^ 16 * (r v)⁻¹ ^ 12) =
        16 * (16 * Cc * Cg * (R : ℝ) ^ 16 * (r v)⁻¹ ^ 12) := by
    simp
  have hcdiag := rhoDerivCoeff_diag_le_one 16 (r v)
  have hgdiag := hSym 16 (by norm_num) R α (r v) hR1 hR16 hα hρpos
  have hdiag := rho_symbol_term_large_diag Cg hCg R α (r v) hρlarge
    hcdiag hgdiag
  calc
    |iteratedDeriv 16 (symGV α R) v|
        ≤ ∑ j ∈ Finset.range 17, term j := by
          change |iteratedDeriv 16
            (fun x => symG α R (r x)) v| ≤ _
          exact hchain
    _ = (∑ j ∈ Finset.range 16, term j) + term 16 := hsplit
    _ ≤ (∑ j ∈ Finset.range 16,
          16 * Cc * Cg * (R : ℝ) ^ 16 * (r v)⁻¹ ^ 12) +
          16 * Cg * (R : ℝ) ^ 16 * (r v)⁻¹ ^ 12 :=
          add_le_add hoffSum hdiag
    _ = 16 * (16 * Cc * Cg * (R : ℝ) ^ 16 * (r v)⁻¹ ^ 12) +
          16 * Cg * (R : ℝ) ^ 16 * (r v)⁻¹ ^ 12 := by rw [hoffConst]
    _ = (16 * (16 * Cc * Cg + Cg)) *
          (R : ℝ) ^ 16 * (r v)⁻¹ ^ 12 := by ring

end ThreeTen
end DirichletDivisor
