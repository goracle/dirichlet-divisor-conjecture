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

/-! ### Both bands from a single cubic evaluator

The roadmap note observes that the low band's quadratic moment is literally the `q₃ = 0`
specialization of the middle band's cubic contract (`notes/3-10_low_mid_evaluator_contract.md`,
§4 "Still open in the low regime", option (i)).  Formalized here: one `CubicMomentSpec`
evaluator, restricted to `q₃ = 0`, already satisfies `QuadMomentSpec` with the same accuracy, so
a single paper-form Hiary *cubic* evaluator closes both bands' ledgers at once. -/

/-- **Specializing a cubic evaluator to `q₃ = 0` gives a quadratic evaluator.**  No new
hypothesis is used: `|0| ≤ 2K` always holds, so the cubic spec's accuracy guarantee at `q₃ = 0`
is exactly the quadratic spec's guarantee. -/
theorem quadMomentSpec_of_cubicMomentSpec (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (ε : ℝ)
    (h : CubicMomentSpec eval ε) :
    QuadMomentSpec (fun K s m q₁ q₂ => eval K s m q₁ q₂ 0) ε := by
  intro K m q₁ q₂
  have h0 : |(0 : ℤ)| ≤ 2 * (K : ℤ) := by
    simp only [abs_zero]
    positivity
  exact h K m q₁ q₂ 0 h0

/-- **Both bands, closed directly from a single paper-form cubic evaluator.**  Any `G` meeting
Hiary's cubic accuracy contract at `μ = 1` closes the middle-band ledger at `≤ 1/N` as in
`cubicShell_oracle_error_le_inv_of_paper`, and, specialized to `q₃ = 0`, the same `G` closes the
low-band ledger at `≤ 1/N` as well (both at accuracy budget `2ε`), so the two bands together are
`≤ 2/N`.  This formalizes the roadmap note's observation that the low band needs no separate
evaluator: the middle band's cubic contract, specialized, already covers it. -/
theorem lowMid_oracle_error_le_two_inv_of_single_paper (G : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (ε : ℝ)
    (N Y L : ℕ) (hN : 2 ^ 36 ≤ N) (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ))
    (Hs : Finset ℕ) (hHs : Hs ⊆ Finset.Icc 1 (cubicCutoff N))
    (hG : PaperCubicAccuracy G ε)
    (hprecMid : ((2 * ε) * (2 * (Y : ℝ) * Real.exp (2 * Real.pi * (1 / 2 + 2)))) *
        (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤ 1 / (N : ℝ))
    (hprecLow : ((2 * ε) * (2 * (Y : ℝ) * Real.exp (2 * Real.pi * ((L : ℝ) + 2)))) *
        (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤ 1 / (N : ℝ)) :
    (∑ h ∈ Hs, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖cubicShellOracleBlock (cubicEvalFromReal (realFromPaper G)) N p.1 h p.2
              (cubicBlockLength N p.1) -
            cubicShellTaylorBlock N p.1 h p.2 (cubicBlockLength N p.1)‖) +
      (∑ h ∈ Finset.Icc 1 L, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖lowShellOracleBlock
              (fun K s m q₁ q₂ => cubicEvalFromReal (realFromPaper G) K s m q₁ q₂ 0)
              N p.1 h L p.2 (cubicBlockLength N p.1) -
            lowShellTaylorBlock N p.1 h L p.2 (cubicBlockLength N p.1)‖) ≤
      2 / (N : ℝ) := by
  have hε2 : 0 ≤ 2 * ε := by linarith [hG.nonneg]
  have hSpec := cubicMomentSpec_of_paper G ε hG
  have hMid := cubicShell_oracle_error_le_inv_of_spec _ (2 * ε) N Y hN Hs hHs hε2 hSpec hprecMid
  have hLow := lowShell_oracle_error_le_inv_of_spec _ (2 * ε) N Y L hN hLH hε2
    (quadMomentSpec_of_cubicMomentSpec _ (2 * ε) hSpec) hprecLow
  calc _ ≤ 1 / (N : ℝ) + 1 / (N : ℝ) := add_le_add hMid hLow
    _ = 2 / (N : ℝ) := by ring

end ThreeTen
end DirichletDivisor
