module

public import DirichletDivisor.FrequencyLocalized.LowModeMomentBlock
public import DirichletDivisor.FrequencyLocalized.QuadraticPrefixMoment

@[expose] public section

set_option linter.style.whitespace false

/-!
# The low-band oracle instantiated by the real quadratic evaluator

`lowMomentEval e D` is the weighted-moment evaluator `momentEval` with the explicit parameters
`momentP, momentQ`, guarded at the degenerate block length `K = 0` (where the prefix moment is an
empty sum).  It meets the `horacle` hypothesis of the low-band oracle ledger with `ε = 2^{-e}`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Moment evaluator with accuracy `2^{-e}` for degrees `m ≤ D`. -/
noncomputable def lowMomentEval (e D : ℕ) : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ :=
  fun K s m q₁ q₂ =>
    if K = 0 then 0 else momentEval (momentP e K D) (momentQ e K D) K s m q₁ q₂

theorem lowMomentEval_error_le (e D K s m : ℕ) (q₁ q₂ : ℤ) (hs : s ≤ K) (hm : m ≤ D) :
    ‖lowMomentEval e D K s m q₁ q₂ - cubicPrefixMoment K s m q₁ q₂ 0‖ ≤ (1 / 2 : ℝ) ^ e := by
  by_cases hK : K = 0
  · have hs0 : s = 0 := by omega
    subst hK
    subst hs0
    simp [lowMomentEval, cubicPrefixMoment]
  · unfold lowMomentEval
    rw [if_neg hK]
    exact momentEval_error_le e K s m D q₁ q₂ (Nat.pos_of_ne_zero hK) hs hm

/-- **Low-band oracle ledger with the explicit evaluator**: precision `2^{-e}` per moment and
the same `≤ 1/N` conclusion as `lowShellOracle_weighted_error_le_inv`. -/
theorem lowShellOracle_instance_error_le_inv (e : ℕ) (Cc : ℝ)
    (N Y L : ℕ) (hN : 2 ^ 36 ≤ N) (hCc0 : 0 ≤ Cc)
    (hCc : ∀ h ∈ Finset.Icc 1 L, ∀ p ∈ cubicDyadicBlocks N Y,
      ∑ m ∈ Finset.range (lowShellMomentDegree N L + 1),
        ‖(lowShellWeightedTaylorPolynomial N p.1 h L p.2).coeff m‖ ≤ Cc)
    (hprec : ((1 / 2 : ℝ) ^ e * Cc) * (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤
      1 / (N : ℝ)) :
    ∑ h ∈ Finset.Icc 1 L, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖lowShellOracleBlock (lowMomentEval e (lowShellMomentDegree N L)) N p.1 h L p.2
              (cubicBlockLength N p.1) -
            lowShellTaylorBlock N p.1 h L p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ) := by
  refine lowShellOracle_weighted_error_le_inv (lowMomentEval e (lowShellMomentDegree N L))
    ((1 / 2 : ℝ) ^ e) Cc N Y L hN (by positivity) hCc0 ?_ hCc hprec
  intro h _ p _ m hm
  exact lowMomentEval_error_le e (lowShellMomentDegree N L) _ _ m _ _ le_rfl hm

end ThreeTen
end DirichletDivisor
