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

/-- **The FFT word width is `p + O(log M)`**: for inputs of size `X ≤ M^l` (entries `k^l e(·)` with
`k ≤ M`) and `2^T ≤ 64 M`, the width is at most `p + 36 + (4 + l)·⌈log₂ M⌉`. -/
theorem fftWordBits_le (T p X M l : ℕ) (hM : 1 ≤ M) (hl : 1 ≤ l) (hT : 2 ^ T ≤ 64 * M)
    (hX : X ≤ M ^ l) :
    fftWordBits T p X ≤ p + 36 + (4 + l) * Nat.clog 2 M := by
  set c := Nat.clog 2 M with hc
  have hMc : M ≤ 2 ^ c := Nat.le_pow_clog (by norm_num) M
  have hTc : T ≤ 6 + c := by
    have h1 : 2 ^ T ≤ 2 ^ (6 + c) := by
      calc 2 ^ T ≤ 64 * M := hT
        _ ≤ 64 * 2 ^ c := by omega
        _ = 2 ^ (6 + c) := by rw [pow_add]; norm_num
    exact (Nat.pow_le_pow_iff_right (by norm_num)).1 h1
  have hT2 : T < 2 ^ T := Nat.lt_two_pow_self
  have hMl : M ≤ M ^ l := Nat.le_self_pow (by omega) M
  have h4 : 4 * T + 2 ≤ 256 * M ^ l := by
    have : 4 * T + 2 ≤ 4 * 2 ^ T := by omega
    nlinarith
  have hcl : Nat.clog 2 (X + 2 * (2 * T + 1)) ≤ 9 + l * c := by
    rw [Nat.clog_le_iff_le_pow (by norm_num)]
    have h5 : M ^ l ≤ (2 ^ c) ^ l := Nat.pow_le_pow_left hMc l
    have h6 : (2 ^ c) ^ l = 2 ^ (l * c) := by rw [← pow_mul, mul_comm]
    rw [pow_add]
    have : (2 : ℕ) ^ 9 = 512 := by norm_num
    rw [this]
    nlinarith
  unfold fftWordBits
  nlinarith

end ThreeTen
end DirichletDivisor
