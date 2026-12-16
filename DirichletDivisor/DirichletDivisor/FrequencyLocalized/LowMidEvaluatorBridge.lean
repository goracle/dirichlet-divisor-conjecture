module

public import DirichletDivisor.FrequencyLocalized.QuadMomentBridge
public import DirichletDivisor.FrequencyLocalized.CubicHalfRecombine

@[expose] public section

set_option linter.style.whitespace false

/-!
# Low and middle bands, closed directly from a literature-form evaluator

`OracleContract` closes both bands' `≤ 1/N` oracle ledgers from the named specs
`QuadMomentSpec` / `CubicMomentSpec`.  `QuadMomentBridge` and `CubicHalfRecombine` each supply
one evaluator meeting the corresponding spec, built from a *paper-form* evaluator
(`PaperQuadAccuracy`, resp. `PaperCubicAccuracy`) matching Hiary's stated theorems
(arXiv 0711.5002 Thm 1.1, resp. 0711.5005 Thm 2.2 at `μ = 1`).

This file composes the two steps so that a hypothesis of exactly the shape the literature
theorems state (`PaperQuadAccuracy G ε` / `PaperCubicAccuracy G ε`) closes the band's ledger
directly, with no intermediate `QuadMomentSpec` / `CubicMomentSpec` bookkeeping left for the
caller. This finishes the Lean side of risk R1 in `notes/3-10_low_mid_evaluator_contract.md`:
the only remaining obligations for the middle band are R3 (the paper's precomputation-size
construction) and R5 (the real-arithmetic-to-bit-operation cost translation), neither of which
is a gap in what is proved here.

* `lowShell_oracle_error_le_inv_of_paper`: low band, from `PaperQuadAccuracy G ε`.
* `cubicShell_oracle_error_le_inv_of_paper`: middle band, from `PaperCubicAccuracy G ε`
  (the half-split doubles the accuracy budget to `2ε`, matching `cubicMomentSpec_of_paper`).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- A paper-form quadratic evaluator is never worse than its own claimed accuracy. -/
theorem PaperQuadAccuracy.nonneg {G : ℕ → ℕ → ℝ → ℝ → ℂ} {ε : ℝ} (hG : PaperQuadAccuracy G ε) :
    0 ≤ ε :=
  le_trans (norm_nonneg _)
    (hG 1 0 0 0 Nat.one_pos le_rfl zero_lt_one le_rfl zero_lt_one)

/-- A paper-form cubic evaluator is never worse than its own claimed accuracy. -/
theorem PaperCubicAccuracy.nonneg {G : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ} {ε : ℝ}
    (hG : PaperCubicAccuracy G ε) : 0 ≤ ε :=
  le_trans (norm_nonneg _)
    (hG 1 0 0 0 0 Nat.one_pos le_rfl zero_lt_one le_rfl zero_lt_one le_rfl
      (by norm_num))

/-- **Low band, closed directly from a paper-form quadratic evaluator.**  Any evaluator meeting
Hiary's stated accuracy contract (no precomputation; see
`notes/3-10_low_mid_evaluator_contract.md` §2, Quadratic) closes the low-band oracle ledger at
`≤ 1/N`, under the same precision budget as `lowShell_oracle_error_le_inv_of_spec`. -/
theorem lowShell_oracle_error_le_inv_of_paper (G : ℕ → ℕ → ℝ → ℝ → ℂ) (ε : ℝ)
    (N Y L : ℕ) (hN : 2 ^ 36 ≤ N) (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ))
    (hG : PaperQuadAccuracy G ε)
    (hprec : (ε * (2 * (Y : ℝ) * Real.exp (2 * Real.pi * ((L : ℝ) + 2)))) *
        (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤ 1 / (N : ℝ)) :
    ∑ h ∈ Finset.Icc 1 L, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖lowShellOracleBlock
              (fun K _s m q₁ q₂ =>
                if K = 0 then 0 else
                  G K m (((q₁ % (K : ℤ) : ℤ) : ℝ) / (K : ℝ))
                    (((q₂ % (K : ℤ) ^ 2 : ℤ) : ℝ) / (K : ℝ) ^ 2) - 1)
              N p.1 h L p.2 (cubicBlockLength N p.1) -
            lowShellTaylorBlock N p.1 h L p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ) :=
  lowShell_oracle_error_le_inv_of_spec _ ε N Y L hN hLH hG.nonneg
    (quadMomentSpec_of_paper G ε hG) hprec

/-- **Middle band, closed directly from a paper-form cubic evaluator.**  Any evaluator meeting
Hiary's cubic accuracy contract at `μ = 1` (`notes/3-10_low_mid_evaluator_contract.md` §2, Cubic;
precomputation size itself is not modelled here, risk R3) closes the middle-band oracle ledger at
`≤ 1/N`, at accuracy budget `2ε` (the ceil/floor half-split error transfer,
`halfRecombine_error_le`). -/
theorem cubicShell_oracle_error_le_inv_of_paper (G : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (ε : ℝ)
    (N Y : ℕ) (hN : 2 ^ 36 ≤ N) (Hs : Finset ℕ) (hHs : Hs ⊆ Finset.Icc 1 (cubicCutoff N))
    (hG : PaperCubicAccuracy G ε)
    (hprec : ((2 * ε) * (2 * (Y : ℝ) * Real.exp (2 * Real.pi * (1 / 2 + 2)))) *
        (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤ 1 / (N : ℝ)) :
    ∑ h ∈ Hs, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖cubicShellOracleBlock (cubicEvalFromReal (realFromPaper G)) N p.1 h p.2
              (cubicBlockLength N p.1) -
            cubicShellTaylorBlock N p.1 h p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ) :=
  cubicShell_oracle_error_le_inv_of_spec _ (2 * ε) N Y hN Hs hHs
    (by linarith [hG.nonneg]) (cubicMomentSpec_of_paper G ε hG) hprec

end ThreeTen
end DirichletDivisor
