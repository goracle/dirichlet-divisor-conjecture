module

public import DirichletDivisor.FrequencyLocalized.CubicQueryWordOps
public import DirichletDivisor.FrequencyLocalized.CubicTableFFTWidth
public import DirichletDivisor.FrequencyLocalized.CubicQueryCoeffWidth

@[expose] public section

set_option linter.style.whitespace false

/-!
# Width instances for the cubic table bit-cost theorems

`cubicQueryBitCost_le` and `tableFillBitCost_le` take the word width `W * S` as a free parameter.
Here it is instantiated with the widths proved in `CubicQueryCoeffWidth` (query words,
`e + 3` bits) and `CubicTableFFTWidth` (FFT words, `p + 2(2T+1) + clog₂(X + 2(2T+1)) + 1`
bits including sign).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Word width (bits) of the FFT states in a table row of length `2^T`. -/
def fftWordBits (T p X : ℕ) : ℕ :=
  p + 2 * (2 * T + 1) + Nat.clog 2 (X + 2 * (2 * T + 1)) + 1

/-- Word width (bits) of a query coefficient with `e` fractional bits (entries have norm ≤ 2). -/
def queryWordBits (e : ℕ) : ℕ := e + 3

/-- **Bit cost of one query** with the proved width `e + 3`: at most `40 D² · Cword (e+3)²`. -/
theorem cubicQueryBitCost_width (D Cword e : ℕ) (hD : 1 ≤ D) :
    (cubicQueryWordOps D : ℝ) * ((Cword : ℝ) * ((1 : ℝ) * (queryWordBits e : ℝ)) ^ 2) ≤
      40 * (D : ℝ) ^ 2 * ((Cword : ℝ) * ((queryWordBits e : ℝ)) ^ 2) := by
  have h := cubicQueryBitCost_le D Cword 1 (queryWordBits e) hD
  simpa using h

/-- **Bit cost of the table fill** with the proved FFT width. -/
theorem tableFillBitCost_width (M Nt q P l d rows Cword T p X : ℕ) (hM : 1 ≤ M)
    (hMN : M ^ 3 ≤ Nt) (hrows : (rows : ℝ) ≤ sixGridRows (M : ℝ) (Nt : ℝ)) :
    (tableFillWordOps M q P l d rows : ℝ) *
        ((Cword : ℝ) * ((1 : ℝ) * (fftWordBits T p X : ℝ)) ^ 2) ≤
      ((setupWordOps P q : ℝ) + 64 * (M : ℝ) * ((3 * q + 35 : ℕ) : ℝ) +
        105 ^ 6 * (Nt : ℝ) ^ 3 * (M : ℝ) *
          ((inputEntryOps q l d : ℝ) + 3 * (tableFFTLog M : ℝ) + 1)) *
        ((Cword : ℝ) * ((1 : ℝ) * (fftWordBits T p X : ℝ)) ^ 2) := by
  have h := tableFillBitCost_le M Nt q P l d rows Cword 1 (fftWordBits T p X) hM hMN hrows
  simpa using h

end ThreeTen
end DirichletDivisor
