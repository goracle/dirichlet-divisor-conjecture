module

public import DirichletDivisor.FrequencyLocalized.CubicTableFFTCost
public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostPi

@[expose] public section

set_option linter.style.whitespace false

/-!
# Word-operation and bit-cost ledger of the Hiary table fill (WP R5, cost layer)

Accuracy of the fixed-point table fill is in `CubicTableInputFx`, `CubicTableFFTMachine` and
`CubicTableRowFx`.  This file is the matching *cost* ledger, in the style of the high band's
`HighBandEtaSpectralBitCostOps`: a *word operation* is one rounded `GFx.mulR`, one exact word
addition/subtraction, or one table read; a fixed-point word has `W·S` bits; and one word
operation costs `Cword (W S)^2` bit operations (schoolbook).  As in the high band, the integer
width contract (every operand has at most `W S` bits) is a **hypothesis of the bit-cost
conversion**, not proved here.

## Audited conventions

* **Rational unit phase** (`ratUnitPhaseFx`), with the π word and the Taylor coefficient table
  cached: 10 operations for the centered residue and the angle `rdivG (π·2^{q+1}·r) (2^P b)`;
  `expIwide q` is `expI (q+2)`, `q + 6` Horner stages of one rounded product, one addition and
  one coefficient read each, computed once and shared, followed by three rounded products
  (`expIpow4`).  Total `3(q+6) + 3 + 10 = 3q + 31`.
* **Input entry** `k^l e(A(k)/b)`: the integer numerator (`d+1` terms, each at most `d+1`
  multiplications: `(d+1)(d+2)`), the power `k^l` (`l`), the phase, and the two exact integer
  scalings: `(d+1)(d+2) + l + 2 + 3q + 31`.
* **Twiddle word**: one phase plus four operations for the index bookkeeping.  Only
  `2^{n-1}` of the entries of stage `n` differ from 1 and they depend on `i mod 2^n`, so the
  table over all stages has fewer than `2^T` words; it is built once per FFT length and shared by
  every row.
* **One-time setup**: the Machin π word (`highBandEtaSpectralPiConstructionOperations`) and the
  `q + 6` Taylor coefficients (`(k+5)` operations each for `k!` and `rdivG`).
* **FFT of one row**: `listCost (cooleyTukeyFactors T)` of `CubicTableFFTCost`
  (`≤ (3T+1) 2^T`): at most two terms per butterfly output, one mulR per twiddle word.

The bound `tableFillWordOps_le` gives the total as the six-grid count `105^6 Nt^3 M` times
`φ + 3T + 1` plus lower-order setup terms; `tableFillBitCost_le` converts it to bit cost.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Word operations of one certified rational unit phase (π and coefficient tables cached). -/
def ratPhaseWordOps (q : ℕ) : ℕ := 3 * q + 31

/-- Word operations of one input entry `k^l e(A(k)/b)`. -/
def inputEntryOps (q l d : ℕ) : ℕ := (d + 1) * (d + 2) + l + 2 + ratPhaseWordOps q

/-- Word operations of one twiddle word. -/
def twiddleWordOps (q : ℕ) : ℕ := ratPhaseWordOps q + 4

theorem twiddleWordOps_eq (q : ℕ) : twiddleWordOps q = 3 * q + 35 := by
  unfold twiddleWordOps ratPhaseWordOps
  omega

/-- The shared twiddle table over all stages: fewer than `2^T` words. -/
def twiddleTableOps (T q : ℕ) : ℕ := 2 ^ T * twiddleWordOps q

/-- One-time setup: the Machin π word and the Taylor coefficient table of `expI (q+2)`. -/
def setupWordOps (P q : ℕ) : ℕ :=
  highBandEtaSpectralPiConstructionOperations P + (q + 6) * (q + 11)

/-- Total word operations of filling the table: setup, shared twiddles, and `rows` rows of
(`M` input entries plus one FFT of length `2^{tableFFTLog M}`). -/
noncomputable def tableFillWordOps (M q P l d rows : ℕ) : ℕ :=
  setupWordOps P q + twiddleTableOps (tableFFTLog M) q +
    rows * tableRowOps M (inputEntryOps q l d) (tableFFTLog M)

theorem inputEntryOps_le (q l d : ℕ) :
    inputEntryOps q l d ≤ (d + 1) * (d + 2) + l + 3 * q + 33 := by
  unfold inputEntryOps ratPhaseWordOps
  omega

/-- **Word-operation budget of the table fill.**  With at most `sixGridRows M Nt` rows, the
total is at most the setup, plus `64 M (3q + 35)` for the shared twiddles, plus the six-grid
count `105^6 Nt^3 M` times `φ + 3T + 1`, `φ` the input-entry cost and `T = ⌊log₂ M⌋ + 6`. -/
theorem tableFillWordOps_le (M Nt q P l d rows : ℕ) (hM : 1 ≤ M) (hMN : M ^ 3 ≤ Nt)
    (hrows : (rows : ℝ) ≤ sixGridRows (M : ℝ) (Nt : ℝ)) :
    (tableFillWordOps M q P l d rows : ℝ) ≤
      (setupWordOps P q : ℝ) + 64 * (M : ℝ) * ((3 * q + 35 : ℕ) : ℝ) +
        105 ^ 6 * (Nt : ℝ) ^ 3 * (M : ℝ) *
          ((inputEntryOps q l d : ℝ) + 3 * (tableFFTLog M : ℝ) + 1) := by
  have h3 := tableFill_le_sixGrid M Nt (inputEntryOps q l d) rows hM hMN hrows
  have hR : ((2 ^ tableFFTLog M : ℕ) : ℝ) ≤ 64 * (M : ℝ) := by
    exact_mod_cast tableFFT_len_le M hM
  have h2 : ((twiddleTableOps (tableFFTLog M) q : ℕ) : ℝ) ≤
      64 * (M : ℝ) * ((3 * q + 35 : ℕ) : ℝ) := by
    unfold twiddleTableOps
    rw [twiddleWordOps_eq]
    calc (((2 ^ tableFFTLog M * (3 * q + 35) : ℕ)) : ℝ)
        = ((2 ^ tableFFTLog M : ℕ) : ℝ) * ((3 * q + 35 : ℕ) : ℝ) := by push_cast; ring
      _ ≤ 64 * (M : ℝ) * ((3 * q + 35 : ℕ) : ℝ) :=
          mul_le_mul_of_nonneg_right hR (Nat.cast_nonneg _)
  have hsplit : (tableFillWordOps M q P l d rows : ℝ) =
      (setupWordOps P q : ℝ) + ((twiddleTableOps (tableFFTLog M) q : ℕ) : ℝ) +
        ((rows * tableRowOps M (inputEntryOps q l d) (tableFFTLog M) : ℕ) : ℝ) := by
    unfold tableFillWordOps
    simp only [Nat.cast_add]
  rw [hsplit]
  linarith [h2, h3]

/-- **Schoolbook bit cost of the table fill**, conditional on the width contract: each word
operation costs `Cword (W S)^2`. -/
theorem tableFillBitCost_le (M Nt q P l d rows Cword W S : ℕ) (hM : 1 ≤ M) (hMN : M ^ 3 ≤ Nt)
    (hrows : (rows : ℝ) ≤ sixGridRows (M : ℝ) (Nt : ℝ)) :
    (tableFillWordOps M q P l d rows : ℝ) * ((Cword : ℝ) * ((W : ℝ) * (S : ℝ)) ^ 2) ≤
      ((setupWordOps P q : ℝ) + 64 * (M : ℝ) * ((3 * q + 35 : ℕ) : ℝ) +
        105 ^ 6 * (Nt : ℝ) ^ 3 * (M : ℝ) *
          ((inputEntryOps q l d : ℝ) + 3 * (tableFFTLog M : ℝ) + 1)) *
        ((Cword : ℝ) * ((W : ℝ) * (S : ℝ)) ^ 2) :=
  mul_le_mul_of_nonneg_right (tableFillWordOps_le M Nt q P l d rows hM hMN hrows)
    (by positivity)

end ThreeTen
end DirichletDivisor
