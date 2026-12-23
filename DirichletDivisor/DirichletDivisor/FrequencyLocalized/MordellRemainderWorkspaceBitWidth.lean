module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineSampleBitCost
public import DirichletDivisor.FrequencyLocalized.MordellCoefFixedPointTable
public import DirichletDivisor.FrequencyLocalized.MordellGFxMulBitWidth

@[expose] public section

set_option linter.style.whitespace false

/-!
# Width growth of the persistent fixed-point remainder coefficient table

The coefficient table is persistent and triangular: stage n retains the
old coefficients and computes only the new diagonal entry
  g_(n+1) - sum_{i=0}^n h_(i+1) * c_(n-i).

This module derives a uniform coordinate-width recurrence from that exact
source definition.  It charges the n+1 rounded products, the n+1-term
sumFx accumulator, and the final coordinatewise subtraction.  It does not
assume a norm estimate is a bit-width estimate, and it does not treat the
table as if every entry were recomputed from scratch.

The result is parameterized by the actual input-word widths G and H.  The
next layer can instantiate G/H from the raw rational coefficient-input
constructors and combine the result with the factorial/rate-weight stream.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## A recurrence for the table-entry width -/

/-- Uniform coordinate-width budget at stage n of the persistent table.
At each stage the product terms gain H+1 bits, the finite sum gains the
binary width of its n+1 summands, and the final subtraction gains one bit. -/
def mordellRemainderCoefficientTableBitBudget
    (G H : ℕ) : ℕ → ℕ
  | 0 => G
  | n + 1 =>
      mordellRemainderCoefficientTableBitBudget G H n +
        H + mordellNatBitWidth (n + 1) + 2

theorem mordellRemainderCoefficientTableBitBudget_succ
    (G H n : ℕ) :
    mordellRemainderCoefficientTableBitBudget G H (n + 1) =
      mordellRemainderCoefficientTableBitBudget G H n +
        H + mordellNatBitWidth (n + 1) + 2 := rfl

/-- The stage budget always dominates the input Gaussian width. -/
theorem mordellRemainderCoefficientTableBitBudget_ge
    (G H n : ℕ) :
    G ≤ mordellRemainderCoefficientTableBitBudget G H n := by
  induction n with
  | zero =>
      simp [mordellRemainderCoefficientTableBitBudget]
  | succ n ih =>
      rw [mordellRemainderCoefficientTableBitBudget_succ]
      omega

/-- The table-entry width budget is monotone in the stage. -/
theorem mordellRemainderCoefficientTableBitBudget_mono
    (G H n : ℕ) :
    mordellRemainderCoefficientTableBitBudget G H n ≤
      mordellRemainderCoefficientTableBitBudget G H (n + 1) := by
  rw [mordellRemainderCoefficientTableBitBudget_succ]
  omega

/-! ## The actual persistent-table width theorem -/

/-- If every Gaussian input has G-bit coordinates and every cosh input
has H-bit coordinates through the requested cutoff, then every entry
stored at stage n has the derived width
`mordellRemainderCoefficientTableBitBudget G H n`.

The proof follows the source recursion: old entries are preserved,
whereas the new diagonal entry is one rounded convolution sum and one
coordinatewise subtraction. -/
theorem mordellCoefFxTable_coordinateBitWidth_fits
    (p G H Jr : ℕ) (gHat hHat : ℕ → GFx)
    (hg : ∀ j, j ≤ Jr,
      (gHat j).re.natAbs < 2 ^ G ∧
      (gHat j).im.natAbs < 2 ^ G)
    (hh : ∀ j, j ≤ Jr,
      (hHat j).re.natAbs < 2 ^ H ∧
      (hHat j).im.natAbs < 2 ^ H) :
    ∀ n, ∀ hn : n ≤ Jr, ∀ k, ∀ hk : k ≤ n,
      (mordellCoefFxTable p gHat hHat n k).re.natAbs <
        2 ^ mordellRemainderCoefficientTableBitBudget G H n ∧
      (mordellCoefFxTable p gHat hHat n k).im.natAbs <
        2 ^ mordellRemainderCoefficientTableBitBudget G H n := by
  intro n
  induction n with
  | zero =>
      intro hn k hk
      have hk0 : k = 0 := by omega
      subst k
      rw [mordellCoefFxTable_zero]
      simpa [mordellRemainderCoefficientTableBitBudget] using hg 0 (by omega)
  | succ n ih =>
      intro hn k hk
      by_cases hkle : k ≤ n
      · rw [mordellCoefFxTable_succ_of_le p gHat hHat n k hkle]
        have hold := ih (by omega) k hkle
        have hmono :=
          mordellRemainderCoefficientTableBitBudget_mono G H n
        exact ⟨
          lt_of_lt_of_le hold.1 (mordellTwoPow_mono hmono),
          lt_of_lt_of_le hold.2 (mordellTwoPow_mono hmono)⟩
      · have hkeq : k = n + 1 := by omega
        subst k
        rw [mordellCoefFxTable_succ_head]
        let oldTable : ℕ → GFx :=
          mordellCoefFxTable p gHat hHat n
        let terms : ℕ → GFx := fun i =>
          GFx.mulR p (hHat (i + 1)) (oldTable (n - i))
        let Cn := mordellRemainderCoefficientTableBitBudget G H n
        let termWidth := mordellGFxMulBitBudget H Cn
        let sumWidth := termWidth + mordellNatBitWidth (n + 1)
        have hterms : ∀ i < n + 1,
            (terms i).re.natAbs < 2 ^ termWidth ∧
            (terms i).im.natAbs < 2 ^ termWidth := by
          intro i hi
          have hhi : i + 1 ≤ Jr := by omega
          have hci : n - i ≤ n := by omega
          have hinput := hh (i + 1) hhi
          have htable := ih (by omega) (n - i) hci
          simpa [terms, oldTable, termWidth, mordellGFxMulBitBudget] using
            mordellGFxMulR_fits p (hHat (i + 1)) (oldTable (n - i))
              H Cn hinput.1 hinput.2 htable.1 htable.2
        have hsum := mordellGFxSumFx_fits terms (n + 1) termWidth hterms
        have hgauss := hg (n + 1) hn
        have hGle : G ≤ sumWidth := by
          dsimp [sumWidth, termWidth, Cn, mordellGFxMulBitBudget]
          have hbase := mordellRemainderCoefficientTableBitBudget_ge
            G H n
          omega
        have hRe := mordellIntSub_fits_max
          (gHat (n + 1)).re (GFx.sumFx terms (n + 1)).re
          G sumWidth hgauss.1 hsum.1
        have hIm := mordellIntSub_fits_max
          (gHat (n + 1)).im (GFx.sumFx terms (n + 1)).im
          G sumWidth hgauss.2 hsum.2
        have hnext :
            mordellRemainderCoefficientTableBitBudget G H (n + 1) =
              sumWidth + 1 := by
          dsimp [sumWidth, termWidth, Cn, mordellGFxMulBitBudget]
          rw [mordellRemainderCoefficientTableBitBudget_succ]
          omega
        have hRe' :
            ((gHat (n + 1)).re -
              (GFx.sumFx terms (n + 1)).re).natAbs <
                2 ^ mordellRemainderCoefficientTableBitBudget G H (n + 1) := by
          rw [Nat.max_eq_right hGle] at hRe
          rw [hnext]
          exact hRe
        have hIm' :
            ((gHat (n + 1)).im -
              (GFx.sumFx terms (n + 1)).im).natAbs <
                2 ^ mordellRemainderCoefficientTableBitBudget G H (n + 1) := by
          rw [Nat.max_eq_right hGle] at hIm
          rw [hnext]
          exact hIm
        simpa [mordellCoefRecStepFx, terms, oldTable, GFx.sub] using
          (show
            ((gHat (n + 1)).re -
              (GFx.sumFx terms (n + 1)).re).natAbs <
                2 ^ mordellRemainderCoefficientTableBitBudget G H (n + 1) ∧
            ((gHat (n + 1)).im -
              (GFx.sumFx terms (n + 1)).im).natAbs <
                2 ^ mordellRemainderCoefficientTableBitBudget G H (n + 1)
            from ⟨hRe', hIm'⟩)

/-- One maximum width for every coefficient retained at the final
persistent stage Jr. -/
def mordellRemainderCoefficientTableWorkspaceBitBudget
    (G H Jr : ℕ) : ℕ :=
  mordellRemainderCoefficientTableBitBudget G H Jr

theorem mordellRemainderCoefficientTable_allEntries_fit
    (p G H Jr : ℕ) (gHat hHat : ℕ → GFx)
    (hg : ∀ j, j ≤ Jr,
      (gHat j).re.natAbs < 2 ^ G ∧
      (gHat j).im.natAbs < 2 ^ G)
    (hh : ∀ j, j ≤ Jr,
      (hHat j).re.natAbs < 2 ^ H ∧
      (hHat j).im.natAbs < 2 ^ H) :
    ∀ k, k ≤ Jr →
      (mordellCoefFxTable p gHat hHat Jr k).re.natAbs <
        2 ^ mordellRemainderCoefficientTableWorkspaceBitBudget G H Jr ∧
      (mordellCoefFxTable p gHat hHat Jr k).im.natAbs <
        2 ^ mordellRemainderCoefficientTableWorkspaceBitBudget G H Jr := by
  intro k hk
  exact mordellCoefFxTable_coordinateBitWidth_fits
    p G H Jr gHat hHat hg hh Jr le_rfl k hk

end ThreeTen
end DirichletDivisor
