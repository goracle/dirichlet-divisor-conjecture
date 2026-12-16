module

public import DirichletDivisor.FrequencyLocalized.OraclePrecision

@[expose] public section

set_option linter.style.whitespace false

/-!
# The evaluator contracts of the low and middle bands, as single named hypotheses

`OraclePrecision` closes the `≤ 1/N` oracle ledgers of both bands under one loose hypothesis
`horacle` quantified over harmonics, blocks and moment indices.  This file names the *external*
input once per band:

* `QuadMomentSpec eval ε` (low band, `q₃ = 0`): for every block length `K`, moment index `m` and
  integer keys `q₁ q₂`, the evaluator's full-block value is within `ε` of the exact moment.
  The literature input is Hiary's truncated-theta theorem (arXiv 0711.5002, Thm 1.1; no
  precomputation).
* `CubicMomentSpec eval ε` (middle band): the same with an extra key `q₃`, **restricted to
  `|q₃| ≤ 2K`**, the range that `cubic_Q3_le` actually proves for the middle-band keys.
  Hiary's Theorem 2.2 (arXiv 0711.5005) with `μ ≤ 1` literally covers `|q₃| ≤ K`; the factor 2 is
  bridged by sub-blocking (see `notes/3-10_low_mid_evaluator_contract.md`, R1), which is *not*
  yet formalized.  Stating the spec on the provable range keeps that gap visible.

Only accuracy is recorded here.  The polylog running time (and, for the cubic case, the
`K^{4μ}` precomputation, risk R3 in the note) is a separate obligation and is not modelled.

Contents:
* `cubicShellKey3_abs_le`, `cubicDyadicBlocks_key3_abs_le`: the rounded cubic key satisfies
  `|q₃| ≤ 2K` on every admissible block (rounding included).
* `lowShell_oracle_error_le_inv_of_spec`, `cubicShell_oracle_error_le_inv_of_spec`: the closed
  `≤ 1/N` ledgers with `horacle` replaced by the spec.
* `quadMomentSpec_exact`, `cubicMomentSpec_exact`: the exact moment evaluators satisfy the specs,
  so the hypotheses are not vacuous.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- **Low-band evaluator contract (accuracy part).**  `eval K s m q₁ q₂` is queried only with
`s = K`; for every `K`, `m` and integer keys the full-block quadratic moment (`q₃ = 0`) is
returned within `ε`.  (For `K = 0` the exact moment is the empty sum `0`.) -/
def QuadMomentSpec (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ) (ε : ℝ) : Prop :=
  ∀ (K m : ℕ) (q₁ q₂ : ℤ),
    ‖eval K K m q₁ q₂ - cubicPrefixMoment K K m q₁ q₂ 0‖ ≤ ε

/-- **Middle-band evaluator contract (accuracy part).**  As `QuadMomentSpec`, with a cubic key
`q₃` in the range `|q₃| ≤ 2K` proved by `cubic_Q3_le`. -/
def CubicMomentSpec (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (ε : ℝ) : Prop :=
  ∀ (K m : ℕ) (q₁ q₂ q₃ : ℤ), |q₃| ≤ 2 * (K : ℤ) →
    ‖eval K K m q₁ q₂ q₃ - cubicPrefixMoment K K m q₁ q₂ q₃‖ ≤ ε

/-- A more accurate evaluator still meets a weaker accuracy spec. -/
theorem quadMomentSpec_mono (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ) {ε ε' : ℝ} (hε : ε ≤ ε')
    (h : QuadMomentSpec eval ε) : QuadMomentSpec eval ε' := by
  intro K m q₁ q₂
  exact (h K m q₁ q₂).trans hε

/-- A more accurate evaluator still meets a weaker accuracy spec. -/
theorem cubicMomentSpec_mono (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) {ε ε' : ℝ} (hε : ε ≤ ε')
    (h : CubicMomentSpec eval ε) : CubicMomentSpec eval ε' := by
  intro K m q₁ q₂ q₃ hq
  exact (h K m q₁ q₂ q₃ hq).trans hε

/-- Non-vacuity: the exact quadratic evaluator meets `QuadMomentSpec` for every `ε ≥ 0`. -/
theorem quadMomentSpec_exact (ε : ℝ) (hε : 0 ≤ ε) :
    QuadMomentSpec (fun K s m q₁ q₂ => cubicPrefixMoment K s m q₁ q₂ 0) ε := by
  intro K m q₁ q₂
  show ‖cubicPrefixMoment K K m q₁ q₂ 0 - cubicPrefixMoment K K m q₁ q₂ 0‖ ≤ ε
  rw [sub_self, norm_zero]
  exact hε

/-- Non-vacuity: the exact cubic evaluator meets `CubicMomentSpec` for every `ε ≥ 0`. -/
theorem cubicMomentSpec_exact (ε : ℝ) (hε : 0 ≤ ε) :
    CubicMomentSpec (fun K s m q₁ q₂ q₃ => cubicPrefixMoment K s m q₁ q₂ q₃) ε := by
  intro K m q₁ q₂ q₃ _
  show ‖cubicPrefixMoment K K m q₁ q₂ q₃ - cubicPrefixMoment K K m q₁ q₂ q₃‖ ≤ ε
  rw [sub_self, norm_zero]
  exact hε

/-- **The rounded cubic key is at most twice the block length.**  `cubic_Q3_le` bounds the real
coefficient `cubicC3 = h N K³/B⁴` by `2K`; rounding `⌊c + 1/2⌋` cannot exceed `2K` because the
bound is an integer and `1/2 < 1`. -/
theorem cubicShellKey3_abs_le (N X h B : ℕ) (hN : 0 < N)
    (hhH : (h : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ))
    (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (X : ℝ)) (hXB : X ≤ B) :
    |cubicShellKey3 h N X B| ≤ 2 * (cubicBlockLength N X : ℤ) := by
  have hXBr : (X : ℝ) ≤ (B : ℝ) := by exact_mod_cast hXB
  have hc := cubic_Q3_le N hN (h : ℝ) (cubicBlockLength N X : ℝ) (B : ℝ) (X : ℝ)
    (Nat.cast_nonneg h) hhH (Nat.cast_nonneg _) (cubicBlockLength_le N X hN) hXlow hXBr
  have hc3 : cubicC3 h N X B ≤ 2 * (cubicBlockLength N X : ℝ) := by
    unfold cubicC3
    exact hc
  have hnn : 0 ≤ cubicC3 h N X B + 1 / 2 := by
    unfold cubicC3
    positivity
  have hfl : ((Nat.floor (cubicC3 h N X B + 1 / 2) : ℕ) : ℝ) ≤ cubicC3 h N X B + 1 / 2 :=
    Nat.floor_le hnn
  have hltR : ((Nat.floor (cubicC3 h N X B + 1 / 2) : ℕ) : ℝ) <
      ((2 * cubicBlockLength N X + 1 : ℕ) : ℝ) := by
    push_cast
    linarith
  have hlt : Nat.floor (cubicC3 h N X B + 1 / 2) < 2 * cubicBlockLength N X + 1 := by
    exact_mod_cast hltR
  have hle : Nat.floor (cubicC3 h N X B + 1 / 2) ≤ 2 * cubicBlockLength N X := by
    omega
  unfold cubicShellKey3
  rw [abs_neg, Nat.abs_cast]
  exact_mod_cast hle

/-- On every block of the dyadic family and every harmonic `h ≤ cubicCutoff N`, the cubic key
is within the range `|q₃| ≤ 2K` assumed by `CubicMomentSpec`. -/
theorem cubicDyadicBlocks_key3_abs_le (N Y : ℕ) (hN : 2 ^ 36 ≤ N) (h : ℕ)
    (hh : h ≤ cubicCutoff N) (p : ℕ × ℕ) (hp : p ∈ cubicDyadicBlocks N Y) :
    |cubicShellKey3 h N p.1 p.2| ≤ 2 * (cubicBlockLength N p.1 : ℤ) := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  have hNpos : 0 < N := lt_of_lt_of_le (by norm_num) hN
  obtain ⟨hXlow, hXB, _⟩ := cubicDyadicBlocks_shell_data N Y hN1 p hp
  have hhH : (h : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ) :=
    (by exact_mod_cast hh : (h : ℝ) ≤ (cubicCutoff N : ℝ)).trans (cubicCutoff_le N hNpos)
  exact cubicShellKey3_abs_le N p.1 h p.2 hNpos hhH hXlow hXB

/-- **Low band, closed ledger from the named contract.** -/
theorem lowShell_oracle_error_le_inv_of_spec (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ) (ε : ℝ)
    (N Y L : ℕ) (hN : 2 ^ 36 ≤ N) (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ))
    (hε : 0 ≤ ε) (hspec : QuadMomentSpec eval ε)
    (hprec : (ε * (2 * (Y : ℝ) * Real.exp (2 * Real.pi * ((L : ℝ) + 2)))) *
        (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤ 1 / (N : ℝ)) :
    ∑ h ∈ Finset.Icc 1 L, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖lowShellOracleBlock eval N p.1 h L p.2 (cubicBlockLength N p.1) -
            lowShellTaylorBlock N p.1 h L p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ) := by
  refine lowShell_oracle_error_le_inv_closed eval ε N Y L hN hLH hε ?_ hprec
  intro h _ p _ m _
  exact hspec (cubicBlockLength N p.1) m (cubicShellKey1 h N p.1 p.2)
    (cubicShellKey2 h N p.1 p.2)

/-- **Middle band, closed ledger from the named contract.** -/
theorem cubicShell_oracle_error_le_inv_of_spec (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (ε : ℝ)
    (N Y : ℕ) (hN : 2 ^ 36 ≤ N) (Hs : Finset ℕ) (hHs : Hs ⊆ Finset.Icc 1 (cubicCutoff N))
    (hε : 0 ≤ ε) (hspec : CubicMomentSpec eval ε)
    (hprec : (ε * (2 * (Y : ℝ) * Real.exp (2 * Real.pi * (1 / 2 + 2)))) *
        (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤ 1 / (N : ℝ)) :
    ∑ h ∈ Hs, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖cubicShellOracleBlock eval N p.1 h p.2 (cubicBlockLength N p.1) -
            cubicShellTaylorBlock N p.1 h p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ) := by
  refine cubicShell_oracle_error_le_inv_closed eval ε N Y hN Hs hHs hε ?_ hprec
  intro h hh p hp m _
  exact hspec (cubicBlockLength N p.1) m (cubicShellKey1 h N p.1 p.2)
    (cubicShellKey2 h N p.1 p.2) (cubicShellKey3 h N p.1 p.2)
    (cubicDyadicBlocks_key3_abs_le N Y hN h (Finset.mem_Icc.1 (hHs hh)).2 p hp)

end ThreeTen
end DirichletDivisor
