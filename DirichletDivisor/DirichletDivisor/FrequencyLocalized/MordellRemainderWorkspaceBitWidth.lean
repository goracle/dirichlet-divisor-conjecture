module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineSampleBitCost
public import DirichletDivisor.FrequencyLocalized.MordellCoefFixedPointTable
public import DirichletDivisor.FrequencyLocalized.MordellCoefFixedPointInputs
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
    (hg : ∀ j, j ≤ Jr →
      (gHat j).re.natAbs < 2 ^ G ∧
      (gHat j).im.natAbs < 2 ^ G)
    (hh : ∀ j, j ≤ Jr →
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
          rw [mordellRemainderCoefficientTableBitBudget_succ]
          dsimp [sumWidth, termWidth, Cn, mordellGFxMulBitBudget]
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
    (hg : ∀ j, j ≤ Jr →
      (gHat j).re.natAbs < 2 ^ G ∧
      (gHat j).im.natAbs < 2 ^ G)
    (hh : ∀ j, j ≤ Jr →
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


/-! ## One workspace for the row's raw products and every sumFx prefix -/

/-- The final table-entry width dominates all earlier stage budgets. -/
theorem mordellRemainderCoefficientTableBitBudget_le
    (G H n Jr : ℕ) (hn : n ≤ Jr) :
    mordellRemainderCoefficientTableBitBudget G H n ≤
      mordellRemainderCoefficientTableBitBudget G H Jr := by
  induction Jr with
  | zero =>
      have hn0 : n = 0 := by omega
      subst n
      rfl
  | succ Jr ih =>
      by_cases h : n ≤ Jr
      · exact le_trans (ih h)
          (mordellRemainderCoefficientTableBitBudget_mono G H Jr)
      · have hnEq : n = Jr + 1 := by omega
        subst n
        exact le_rfl

/-- One raw multiplication-row workspace covers the four coordinate
products, both bilinear numerators, doubled rounding numerators, dyadic
bias and denominator for every convolution product in every row up to Jr. -/
def mordellRemainderCoefficientMulWorkspaceBitBudget
    (p G H Jr : ℕ) : ℕ :=
  mordellGFxMulRWorkspaceBitBudget p H
    (mordellRemainderCoefficientTableBitBudget G H Jr)

/-- Uniform term width for all rounded products in the persistent
coefficient-table convolution. -/
def mordellRemainderCoefficientTermBitBudget
    (G H Jr : ℕ) : ℕ :=
  mordellGFxMulBitBudget H
    (mordellRemainderCoefficientTableBitBudget G H Jr)

/-- Uniform prefix-sum width for every convolution row and every
intermediate sumFx accumulator within that row. -/
def mordellRemainderCoefficientRowSumBitBudget
    (G H Jr : ℕ) : ℕ :=
  mordellRemainderCoefficientTermBitBudget G H Jr +
    mordellNatBitWidth Jr

/-- The eleven raw temporaries of one `GFx.mulR` fit in `W` bits. -/
abbrev MordellRemMulRRawFits (p : ℕ) (a b : GFx) (W : ℕ) : Prop :=
  (a.re * b.re).natAbs < 2 ^ W ∧
  (a.im * b.im).natAbs < 2 ^ W ∧
  (a.re * b.im).natAbs < 2 ^ W ∧
  (a.im * b.re).natAbs < 2 ^ W ∧
  (a.re * b.re - a.im * b.im).natAbs < 2 ^ W ∧
  (a.re * b.im + a.im * b.re).natAbs < 2 ^ W ∧
  (2 * (a.re * b.re - a.im * b.im) + 2 ^ p).natAbs < 2 ^ W ∧
  (2 * (a.re * b.im + a.im * b.re) + 2 ^ p).natAbs < 2 ^ W ∧
  ((2 : ℤ) ^ (p + 1)).natAbs < 2 ^ W ∧
  (GFx.mulR p a b).re.natAbs < 2 ^ W ∧
  (GFx.mulR p a b).im.natAbs < 2 ^ W

/-- For a row n with n+1≤Jr, every rounded-product raw temporary and
every partial sumFx accumulator has a common source-derived bound.
For i>n, the natural subtraction n-i is zero; this is harmless and lets
the same finite term stream certify every prefix of the row. -/
theorem mordellCoefRecStepFx_rawWorkspace_fits
    (p G H Jr n : ℕ) (gHat hHat : ℕ → GFx)
    (hg : ∀ j, j ≤ Jr →
      (gHat j).re.natAbs < 2 ^ G ∧
      (gHat j).im.natAbs < 2 ^ G)
    (hh : ∀ j, j ≤ Jr →
      (hHat j).re.natAbs < 2 ^ H ∧
      (hHat j).im.natAbs < 2 ^ H)
    (hn : n + 1 ≤ Jr) :
    let C := mordellRemainderCoefficientTableBitBudget G H n
    let Cmax := mordellRemainderCoefficientTableBitBudget G H Jr
    let oldTable := mordellCoefFxTable p gHat hHat n
    let terms := fun i => GFx.mulR p (hHat (i + 1)) (oldTable (n - i))
    (∀ i, i < Jr →
      MordellRemMulRRawFits p (hHat (i + 1)) (oldTable (n - i))
        (mordellGFxMulRWorkspaceBitBudget p H Cmax)) ∧
    (∀ k, k ≤ n + 1 →
      (GFx.sumFx terms k).re.natAbs <
        2 ^ mordellRemainderCoefficientRowSumBitBudget G H Jr ∧
      (GFx.sumFx terms k).im.natAbs <
        2 ^ mordellRemainderCoefficientRowSumBitBudget G H Jr) := by
  dsimp
  let C := mordellRemainderCoefficientTableBitBudget G H n
  let Cmax := mordellRemainderCoefficientTableBitBudget G H Jr
  let terms : ℕ → GFx := fun i =>
    GFx.mulR p (hHat (i + 1))
      (mordellCoefFxTable p gHat hHat n (n - i))
  let termWidth := mordellGFxMulBitBudget H Cmax
  have hC : C ≤ Cmax :=
    mordellRemainderCoefficientTableBitBudget_le G H n Jr (by omega)
  have hterms : ∀ i < Jr,
      (terms i).re.natAbs < 2 ^ termWidth ∧
      (terms i).im.natAbs < 2 ^ termWidth := by
    intro i hi
    have hhi : i + 1 ≤ Jr := by omega
    have hci : n - i ≤ n := by omega
    have hH := hh (i + 1) hhi
    have hTable :=
      mordellCoefFxTable_coordinateBitWidth_fits
        p G H Jr gHat hHat hg hh n (by omega) (n - i) hci
    have hTableMaxRe :
        (mordellCoefFxTable p gHat hHat n (n - i)).re.natAbs <
          2 ^ Cmax :=
      lt_of_lt_of_le hTable.1 (mordellTwoPow_mono hC)
    have hTableMaxIm :
        (mordellCoefFxTable p gHat hHat n (n - i)).im.natAbs <
          2 ^ Cmax :=
      lt_of_lt_of_le hTable.2 (mordellTwoPow_mono hC)
    simpa [terms, termWidth, mordellGFxMulBitBudget] using
      mordellGFxMulR_fits p (hHat (i + 1))
        (mordellCoefFxTable p gHat hHat n (n - i))
        H Cmax hH.1 hH.2 hTableMaxRe hTableMaxIm
  have hprefix : ∀ k, k ≤ n + 1 →
      (GFx.sumFx terms k).re.natAbs <
        2 ^ (termWidth + mordellNatBitWidth Jr) ∧
      (GFx.sumFx terms k).im.natAbs <
        2 ^ (termWidth + mordellNatBitWidth Jr) := by
    intro k hk
    have hkJr : k ≤ Jr := by omega
    exact mordellGFxSumFx_prefix_fits terms k Jr termWidth hkJr hterms
  refine ⟨?_, ?_⟩
  · intro i hi
    have hhi : i + 1 ≤ Jr := by omega
    have hci : n - i ≤ n := by omega
    have hH := hh (i + 1) hhi
    have hTable :=
      mordellCoefFxTable_coordinateBitWidth_fits
        p G H Jr gHat hHat hg hh n (by omega) (n - i) hci
    have hTableMaxRe :
        (mordellCoefFxTable p gHat hHat n (n - i)).re.natAbs <
          2 ^ Cmax :=
      lt_of_lt_of_le hTable.1 (mordellTwoPow_mono hC)
    have hTableMaxIm :
        (mordellCoefFxTable p gHat hHat n (n - i)).im.natAbs <
          2 ^ Cmax :=
      lt_of_lt_of_le hTable.2 (mordellTwoPow_mono hC)
    exact mordellGFxMulR_rawTemporaries_fits p (hHat (i + 1))
      (mordellCoefFxTable p gHat hHat n (n - i))
      H Cmax hH.1 hH.2 hTableMaxRe hTableMaxIm
  · intro k hk
    simpa [termWidth, mordellRemainderCoefficientRowSumBitBudget,
      mordellRemainderCoefficientTermBitBudget, Cmax] using hprefix k hk

/-- Full table/row workspace: input-coordinate widths, all retained table
entries, every raw rounded-product temporary, and every partial convolution
sum are bounded by one computed W. -/
def mordellRemainderCoefficientTableFullWorkspaceBitBudget
    (p G H Jr : ℕ) : ℕ :=
  max (max G H)
    (max
      (mordellRemainderCoefficientTableBitBudget G H Jr)
      (max
        (mordellRemainderCoefficientMulWorkspaceBitBudget p G H Jr)
        (mordellRemainderCoefficientRowSumBitBudget G H Jr)))

/-- The component budgets are all bounded by the single coefficient-table
workspace. -/
theorem mordellRemainderCoefficientTableFullWorkspace_components_le
    (p G H Jr : ℕ) :
    G ≤ mordellRemainderCoefficientTableFullWorkspaceBitBudget p G H Jr ∧
    H ≤ mordellRemainderCoefficientTableFullWorkspaceBitBudget p G H Jr ∧
    mordellRemainderCoefficientTableBitBudget G H Jr ≤
      mordellRemainderCoefficientTableFullWorkspaceBitBudget p G H Jr ∧
    mordellRemainderCoefficientMulWorkspaceBitBudget p G H Jr ≤
      mordellRemainderCoefficientTableFullWorkspaceBitBudget p G H Jr ∧
    mordellRemainderCoefficientRowSumBitBudget G H Jr ≤
      mordellRemainderCoefficientTableFullWorkspaceBitBudget p G H Jr := by
  dsimp [mordellRemainderCoefficientTableFullWorkspaceBitBudget]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact le_trans (Nat.le_max_left G H) (Nat.le_max_left _ _)
  · exact le_trans (Nat.le_max_right G H) (Nat.le_max_left _ _)
  · exact le_trans (Nat.le_max_left _ _)
      (Nat.le_max_right (max G H) _)
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _)
        (Nat.le_max_right (max G H) _))
  · exact le_trans (Nat.le_max_right _ _)
      (le_trans (Nat.le_max_right _ _)
        (Nat.le_max_right (max G H) _))



/-! ## Finite range maxima for exact constructor temporaries -/

/-- Maximum signed-integer bit width among f(0),...,f(n). -/
def mordellRemainderIntRangeMax
    (n : ℕ) (f : ℕ → ℤ) : ℕ :=
  match n with
  | 0 => mordellIntBitWidth (f 0)
  | n + 1 =>
      max (mordellRemainderIntRangeMax n f)
        (mordellIntBitWidth (f (n + 1)))

/-- Every signed-integer width in the finite range is bounded by its
recursively computed maximum. -/
theorem mordellRemainderIntRangeMax_ge
    (n j : ℕ) (f : ℕ → ℤ) (hj : j ≤ n) :
    mordellIntBitWidth (f j) ≤ mordellRemainderIntRangeMax n f := by
  induction n with
  | zero =>
      have hj0 : j = 0 := by omega
      subst j
      simp [mordellRemainderIntRangeMax]
  | succ n ih =>
      by_cases hjn : j ≤ n
      · exact le_trans (ih hjn) (Nat.le_max_left _ _)
      · have hjeq : j = n + 1 := by omega
        subst j
        exact Nat.le_max_right _ _

/-- Maximum Nat-valued word size among f(0),...,f(n). -/
def mordellRemainderNatRangeMax
    (n : ℕ) (f : ℕ → ℕ) : ℕ :=
  match n with
  | 0 => f 0
  | n + 1 => max (mordellRemainderNatRangeMax n f) (f (n + 1))

theorem mordellRemainderNatRangeMax_ge
    (n j : ℕ) (f : ℕ → ℕ) (hj : j ≤ n) :
    f j ≤ mordellRemainderNatRangeMax n f := by
  induction n with
  | zero =>
      have hj0 : j = 0 := by omega
      subst j
      simp [mordellRemainderNatRangeMax]
  | succ n ih =>
      by_cases hjn : j ≤ n
      · exact le_trans (ih hjn) (Nat.le_max_left _ _)
      · have hjeq : j = n + 1 := by omega
        subst j
        exact Nat.le_max_right _ _

/-! ## Literal H and G coefficient-input workspaces -/

/-- Workspace contribution of one actual H_j input constructor. All power
and factorial prefixes are represented by range maxima. The final
numerator/denominator products, scale-p numerator, rdivG workspace, and
both phase-rotated coordinates are included explicitly. -/
def mordellHCoefInputWorkspaceBitBudget
    (p P Jr : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellRemainderIntRangeMax Jr (fun i => (piFx P) ^ i) +
    mordellRemainderIntRangeMax (P * Jr) (fun i => (2 : ℤ) ^ i) +
    mordellRemainderIntRangeMax Jr (fun i => (i.factorial : ℤ)) +
    mordellRemainderIntRangeMax Jr (mordellHInputNumerator P) +
    mordellRemainderIntRangeMax Jr (mordellHInputDenominator P) +
    mordellRemainderIntRangeMax p (fun i => (2 : ℤ) ^ i) +
    mordellRemainderIntRangeMax Jr
      (fun j => mordellHInputNumerator P j * (2 : ℤ) ^ p) +
    mordellRemainderNatRangeMax Jr (fun j =>
      mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellHInputNumerator P j * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellHInputDenominator P j)))

/-- Workspace contribution of one actual Gaussian g_j input constructor.
The index in the source is k=j/2; the range maxima conservatively include
all k≤Jr. This covers the sign, Machin and rational powers, dyadic scale,
factorial, both numerator and denominator product prefixes, rdivG, and
the final real Gaussian input word. -/
def mordellGaussCoefInputWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellRemainderIntRangeMax Jr (fun k => (-1 : ℤ) ^ k) +
    mordellRemainderIntRangeMax Jr (fun k => (piFx P) ^ k) +
    mordellRemainderIntRangeMax Jr (fun k => (sn : ℤ) ^ k) +
    mordellRemainderIntRangeMax (P * Jr) (fun i => (2 : ℤ) ^ i) +
    mordellRemainderIntRangeMax Jr (fun k => (sd : ℤ) ^ k) +
    mordellRemainderIntRangeMax Jr (fun k => (k.factorial : ℤ)) +
    mordellRemainderIntRangeMax Jr
      (fun k => (-1 : ℤ) ^ k * (piFx P) ^ k) +
    mordellRemainderIntRangeMax Jr (mordellGInputNumerator P sn) +
    mordellRemainderIntRangeMax Jr
      (fun k => (2 : ℤ) ^ (P * k) * (sd : ℤ) ^ k) +
    mordellRemainderIntRangeMax Jr (mordellGInputDenominator P sd) +
    mordellRemainderIntRangeMax p (fun i => (2 : ℤ) ^ i) +
    mordellRemainderIntRangeMax Jr
      (fun k => mordellGInputNumerator P sn k * (2 : ℤ) ^ p) +
    mordellRemainderNatRangeMax Jr (fun j =>
      let k := j / 2
      mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellGInputNumerator P sn k * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellGInputDenominator P sd k)))

/-- One actual coefficient-input workspace covers both H and G words
through index Jr. -/
def mordellRemainderCoefficientInputWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  max
    (mordellHCoefInputWorkspaceBitBudget p P Jr)
    (mordellGaussCoefInputWorkspaceBitBudget p P sn sd Jr)

/-- Any signed integer word in a finite range fits the binary width
stored by mordellRemainderIntRangeMax, and hence by any larger workspace. -/
theorem mordellRemainderIntRangeWord_fits
    (n j W : ℕ) (f : ℕ → ℤ) (hj : j ≤ n)
    (hW : mordellRemainderIntRangeMax n f ≤ W) :
    (f j).natAbs < 2 ^ W := by
  have hbits := mordellRemainderIntRangeMax_ge n j f hj
  exact lt_of_lt_of_le (mordellIntBitWidth_spec (f j))
    (mordellTwoPow_mono (le_trans hbits hW))

/-- A natural-valued finite range maximum bounds every member of the
range. This is used for the per-index rdivG workspace budgets. -/
theorem mordellRemainderNatRangeValue_le
    (n j : ℕ) (f : ℕ → ℕ) (hj : j ≤ n) :
    f j ≤ mordellRemainderNatRangeMax n f :=
  mordellRemainderNatRangeMax_ge n j f hj

/-! ## All literal intermediate words in the H coefficient input -/

/-- Every power, factorial, numerator/denominator product, scale prefix,
and rdivG workspace parameter used by the actual H coefficient input
constructor fits its finite-range workspace. -/
theorem mordellHCoefInputIntermediateWords_fit
    (p P Jr j : ℕ) (hj : j ≤ Jr) :
    let W := mordellHCoefInputWorkspaceBitBudget p P Jr
    ((piFx P) ^ j).natAbs < 2 ^ W ∧
    ((2 : ℤ) ^ (P * j)).natAbs < 2 ^ W ∧
    (j.factorial : ℤ).natAbs < 2 ^ W ∧
    (mordellHInputNumerator P j).natAbs < 2 ^ W ∧
    (mordellHInputDenominator P j).natAbs < 2 ^ W ∧
    (mordellHInputNumerator P j * (2 : ℤ) ^ p).natAbs < 2 ^ W ∧
    ((2 : ℤ) ^ p).natAbs < 2 ^ W ∧
    mordellRdivGWorkspaceBitBudget
      (mordellIntBitWidth
        (mordellHInputNumerator P j * (2 : ℤ) ^ p))
      (mordellIntBitWidth (mordellHInputDenominator P j)) ≤ W := by
  let W := mordellHCoefInputWorkspaceBitBudget p P Jr
  have hPiMax : mordellRemainderIntRangeMax Jr
      (fun i => (piFx P) ^ i) ≤ W := by
    dsimp [W, mordellHCoefInputWorkspaceBitBudget]
    omega
  have hDyadicMax : mordellRemainderIntRangeMax (P * Jr)
      (fun i => (2 : ℤ) ^ i) ≤ W := by
    dsimp [W, mordellHCoefInputWorkspaceBitBudget]
    omega
  have hFactMax : mordellRemainderIntRangeMax Jr
      (fun i => (i.factorial : ℤ)) ≤ W := by
    dsimp [W, mordellHCoefInputWorkspaceBitBudget]
    omega
  have hNumMax : mordellRemainderIntRangeMax Jr
      (mordellHInputNumerator P) ≤ W := by
    dsimp [W, mordellHCoefInputWorkspaceBitBudget]
    omega
  have hDenMax : mordellRemainderIntRangeMax Jr
      (mordellHInputDenominator P) ≤ W := by
    dsimp [W, mordellHCoefInputWorkspaceBitBudget]
    omega
  have hScaleMax : mordellRemainderIntRangeMax p
      (fun i => (2 : ℤ) ^ i) ≤ W := by
    dsimp [W, mordellHCoefInputWorkspaceBitBudget]
    omega
  have hScaledNumMax : mordellRemainderIntRangeMax Jr
      (fun k => mordellHInputNumerator P k * (2 : ℤ) ^ p) ≤ W := by
    dsimp [W, mordellHCoefInputWorkspaceBitBudget]
    omega
  have hDivMax : mordellRemainderNatRangeMax Jr
      (fun k =>
        mordellRdivGWorkspaceBitBudget
          (mordellIntBitWidth
            (mordellHInputNumerator P k * (2 : ℤ) ^ p))
          (mordellIntBitWidth (mordellHInputDenominator P k))) ≤ W := by
    dsimp [W, mordellHCoefInputWorkspaceBitBudget]
    omega
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact mordellRemainderIntRangeWord_fits Jr j W
      (fun i => (piFx P) ^ i) hj hPiMax
  · exact mordellRemainderIntRangeWord_fits (P * Jr) (P * j) W
      (fun i => (2 : ℤ) ^ i) (Nat.mul_le_mul_left P hj) hDyadicMax
  · exact mordellRemainderIntRangeWord_fits Jr j W
      (fun i => (i.factorial : ℤ)) hj hFactMax
  · exact mordellRemainderIntRangeWord_fits Jr j W
      (mordellHInputNumerator P) hj hNumMax
  · exact mordellRemainderIntRangeWord_fits Jr j W
      (mordellHInputDenominator P) hj hDenMax
  · exact mordellRemainderIntRangeWord_fits Jr j W
      (fun k => mordellHInputNumerator P k * (2 : ℤ) ^ p) hj hScaledNumMax
  · exact mordellRemainderIntRangeWord_fits p p W
      (fun i => (2 : ℤ) ^ i) le_rfl hScaleMax
  · exact le_trans
      (mordellRemainderNatRangeValue_le Jr j
        (fun k =>
          mordellRdivGWorkspaceBitBudget
            (mordellIntBitWidth
              (mordellHInputNumerator P k * (2 : ℤ) ^ p))
            (mordellIntBitWidth (mordellHInputDenominator P k))) hj)
      hDivMax

/-! ## All literal intermediate words in the Gaussian coefficient input -/

/-- Every sign, Machin/rational power, factorial, numerator and denominator
product prefix, scale word, and rdivG workspace parameter used by the
actual Gaussian coefficient constructor fits its finite-range workspace. -/
theorem mordellGaussCoefInputIntermediateWords_fit
    (p P sn sd Jr j : ℕ) (hj : j ≤ Jr) :
    let W := mordellGaussCoefInputWorkspaceBitBudget p P sn sd Jr
    ((-1 : ℤ) ^ (j / 2)).natAbs < 2 ^ W ∧
    ((piFx P) ^ (j / 2)).natAbs < 2 ^ W ∧
    ((sn : ℤ) ^ (j / 2)).natAbs < 2 ^ W ∧
    ((2 : ℤ) ^ (P * (j / 2))).natAbs < 2 ^ W ∧
    ((sd : ℤ) ^ (j / 2)).natAbs < 2 ^ W ∧
    ((j / 2).factorial : ℤ).natAbs < 2 ^ W ∧
    (((-1 : ℤ) ^ (j / 2)) * (piFx P) ^ (j / 2)).natAbs < 2 ^ W ∧
    (mordellGInputNumerator P sn (j / 2)).natAbs < 2 ^ W ∧
    (((2 : ℤ) ^ (P * (j / 2))) * (sd : ℤ) ^ (j / 2)).natAbs < 2 ^ W ∧
    (mordellGInputDenominator P sd (j / 2)).natAbs < 2 ^ W ∧
    ((2 : ℤ) ^ p).natAbs < 2 ^ W ∧
    (mordellGInputNumerator P sn (j / 2) * (2 : ℤ) ^ p).natAbs <
      2 ^ W ∧
    mordellRdivGWorkspaceBitBudget
      (mordellIntBitWidth
        (mordellGInputNumerator P sn (j / 2) * (2 : ℤ) ^ p))
      (mordellIntBitWidth (mordellGInputDenominator P sd (j / 2))) ≤ W := by
  let W := mordellGaussCoefInputWorkspaceBitBudget p P sn sd Jr
  let k := j / 2
  have hk : k ≤ Jr := by omega
  have hSignMax : mordellRemainderIntRangeMax Jr
      (fun i => (-1 : ℤ) ^ i) ≤ W := by
    dsimp [W, mordellGaussCoefInputWorkspaceBitBudget]
    omega
  have hPiMax : mordellRemainderIntRangeMax Jr
      (fun i => (piFx P) ^ i) ≤ W := by
    dsimp [W, mordellGaussCoefInputWorkspaceBitBudget]
    omega
  have hSnMax : mordellRemainderIntRangeMax Jr
      (fun i => (sn : ℤ) ^ i) ≤ W := by
    dsimp [W, mordellGaussCoefInputWorkspaceBitBudget]
    omega
  have hDyadicMax : mordellRemainderIntRangeMax (P * Jr)
      (fun i => (2 : ℤ) ^ i) ≤ W := by
    dsimp [W, mordellGaussCoefInputWorkspaceBitBudget]
    omega
  have hSdMax : mordellRemainderIntRangeMax Jr
      (fun i => (sd : ℤ) ^ i) ≤ W := by
    dsimp [W, mordellGaussCoefInputWorkspaceBitBudget]
    omega
  have hFactMax : mordellRemainderIntRangeMax Jr
      (fun i => (i.factorial : ℤ)) ≤ W := by
    dsimp [W, mordellGaussCoefInputWorkspaceBitBudget]
    omega
  have hSignPiMax : mordellRemainderIntRangeMax Jr
      (fun i => (-1 : ℤ) ^ i * (piFx P) ^ i) ≤ W := by
    dsimp [W, mordellGaussCoefInputWorkspaceBitBudget]
    omega
  have hNumMax : mordellRemainderIntRangeMax Jr
      (mordellGInputNumerator P sn) ≤ W := by
    dsimp [W, mordellGaussCoefInputWorkspaceBitBudget]
    omega
  have hDenPrefixMax : mordellRemainderIntRangeMax Jr
      (fun i => (2 : ℤ) ^ (P * i) * (sd : ℤ) ^ i) ≤ W := by
    dsimp [W, mordellGaussCoefInputWorkspaceBitBudget]
    omega
  have hDenMax : mordellRemainderIntRangeMax Jr
      (mordellGInputDenominator P sd) ≤ W := by
    dsimp [W, mordellGaussCoefInputWorkspaceBitBudget]
    omega
  have hScaleMax : mordellRemainderIntRangeMax p
      (fun i => (2 : ℤ) ^ i) ≤ W := by
    dsimp [W, mordellGaussCoefInputWorkspaceBitBudget]
    omega
  have hScaledNumMax : mordellRemainderIntRangeMax Jr
      (fun i => mordellGInputNumerator P sn i * (2 : ℤ) ^ p) ≤ W := by
    dsimp [W, mordellGaussCoefInputWorkspaceBitBudget]
    omega
  have hDivMax : mordellRemainderNatRangeMax Jr
      (fun q =>
        mordellRdivGWorkspaceBitBudget
          (mordellIntBitWidth
            (mordellGInputNumerator P sn (q / 2) * (2 : ℤ) ^ p))
          (mordellIntBitWidth (mordellGInputDenominator P sd (q / 2)))) ≤ W := by
    dsimp [W, mordellGaussCoefInputWorkspaceBitBudget]
    omega
  have hRangeValue (f : ℕ → ℤ) (hmax : mordellRemainderIntRangeMax Jr f ≤ W) :
      (f k).natAbs < 2 ^ W :=
    mordellRemainderIntRangeWord_fits Jr k W f hk hmax
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact hRangeValue (fun i => (-1 : ℤ) ^ i) hSignMax
  · exact hRangeValue (fun i => (piFx P) ^ i) hPiMax
  · exact hRangeValue (fun i => (sn : ℤ) ^ i) hSnMax
  · exact mordellRemainderIntRangeWord_fits (P * Jr) (P * k) W
      (fun i => (2 : ℤ) ^ i) (Nat.mul_le_mul_left P hk) hDyadicMax
  · exact hRangeValue (fun i => (sd : ℤ) ^ i) hSdMax
  · exact hRangeValue (fun i => (i.factorial : ℤ)) hFactMax
  · exact hRangeValue (fun i => (-1 : ℤ) ^ i * (piFx P) ^ i) hSignPiMax
  · exact hRangeValue (mordellGInputNumerator P sn) hNumMax
  · exact hRangeValue (fun i => (2 : ℤ) ^ (P * i) * (sd : ℤ) ^ i)
      hDenPrefixMax
  · exact hRangeValue (mordellGInputDenominator P sd) hDenMax
  · exact mordellRemainderIntRangeWord_fits p p W
      (fun i => (2 : ℤ) ^ i) le_rfl hScaleMax
  · exact hRangeValue
      (fun i => mordellGInputNumerator P sn i * (2 : ℤ) ^ p) hScaledNumMax
  · exact le_trans
      (mordellRemainderNatRangeValue_le Jr j
        (fun q =>
          mordellRdivGWorkspaceBitBudget
            (mordellIntBitWidth
              (mordellGInputNumerator P sn (q / 2) * (2 : ℤ) ^ p))
            (mordellIntBitWidth (mordellGInputDenominator P sd (q / 2)))) hj)
      hDivMax

/-- One common coefficient-input workspace bounds every literal
intermediate of both H and G constructors. -/
theorem mordellRemainderCoefficientInputIntermediateWords_fit
    (p P sn sd Jr j : ℕ) (hj : j ≤ Jr) :
    mordellHCoefInputWorkspaceBitBudget p P Jr ≤
      mordellRemainderCoefficientInputWorkspaceBitBudget p P sn sd Jr ∧
    mordellGaussCoefInputWorkspaceBitBudget p P sn sd Jr ≤
      mordellRemainderCoefficientInputWorkspaceBitBudget p P sn sd Jr ∧
    (∀ k, k ≤ j →
      (mordellHInputNumerator P k).natAbs <
        2 ^ mordellRemainderCoefficientInputWorkspaceBitBudget p P sn sd Jr) ∧
    type_of% (mordellHCoefInputIntermediateWords_fit p P Jr j hj) ∧
    type_of% (mordellGaussCoefInputIntermediateWords_fit p P sn sd Jr j hj) := by
  let W := mordellRemainderCoefficientInputWorkspaceBitBudget p P sn sd Jr
  have hH : mordellHCoefInputWorkspaceBitBudget p P Jr ≤ W := by
    dsimp [W, mordellRemainderCoefficientInputWorkspaceBitBudget]
    exact Nat.le_max_left _ _
  have hG : mordellGaussCoefInputWorkspaceBitBudget p P sn sd Jr ≤ W := by
    dsimp [W, mordellRemainderCoefficientInputWorkspaceBitBudget]
    exact Nat.le_max_right _ _
  refine ⟨hH, hG, ?_, ?_, ?_⟩
  · intro k hk
    have h :=
      mordellHCoefInputIntermediateWords_fit p P Jr k
        (Nat.le_trans hk hj)
    exact lt_of_lt_of_le h.2.2.2.1 (mordellTwoPow_mono hH)
  · exact mordellHCoefInputIntermediateWords_fit p P Jr j hj
  · exact mordellGaussCoefInputIntermediateWords_fit p P sn sd Jr j hj

/-- The exact four-cycle phase rotation never increases the
maximum coordinate magnitude. -/
theorem mordellIPhaseFx_natAbs_le
    (p k : ℕ) (a : GFx) :
    (mordellIPhaseFx p k a).re.natAbs ≤ max a.re.natAbs a.im.natAbs ∧
    (mordellIPhaseFx p k a).im.natAbs ≤ max a.re.natAbs a.im.natAbs := by
  have hcases : k % 4 = 0 ∨ k % 4 = 1 ∨
      k % 4 = 2 ∨ k % 4 = 3 := by omega
  rcases hcases with h0 | h1 | h2 | h3
  · rw [mordellIPhaseFx, if_pos h0]
    exact ⟨Nat.le_max_left _ _, Nat.le_max_right _ _⟩
  · rw [mordellIPhaseFx, if_neg (by omega), if_pos h1]
    simp only [Int.natAbs_neg]
    exact ⟨Nat.le_max_right _ _, Nat.le_max_left _ _⟩
  · rw [mordellIPhaseFx, if_neg (by omega), if_neg (by omega), if_pos h2]
    simp only [Int.natAbs_neg]
    exact ⟨Nat.le_max_left _ _, Nat.le_max_right _ _⟩
  · rw [mordellIPhaseFx, if_neg (by omega), if_neg (by omega), if_neg (by omega)]
    simp only [Int.natAbs_neg]
    exact ⟨Nat.le_max_right _ _, Nat.le_max_left _ _⟩

/-- A raw rounded-division certificate can be lifted from its local
workspace to a larger common workspace. -/
theorem mordellRdivG_rawTemporaries_fit_under
    (x d : ℤ) (A B W : ℕ)
    (hd : 0 < d)
    (hx : x.natAbs < 2 ^ A)
    (hdBits : d.natAbs < 2 ^ B)
    (hW : mordellRdivGWorkspaceBitBudget A B ≤ W) :
    (2 * x).natAbs < 2 ^ W ∧
    (2 * x + d).natAbs < 2 ^ W ∧
    (2 * d).natAbs < 2 ^ W ∧
    (GFx.rdivG x d).natAbs < 2 ^ W := by
  have hraw := mordellRdivG_rawTemporaries_fits x d A B hd hx hdBits
  have hA : A + 1 ≤ mordellRdivGWorkspaceBitBudget A B := by
    dsimp [mordellRdivGWorkspaceBitBudget]
    exact le_trans (Nat.le_max_left _ _) (Nat.le_succ _)
  have hB : B + 1 ≤ mordellRdivGWorkspaceBitBudget A B := by
    dsimp [mordellRdivGWorkspaceBitBudget]
    exact Nat.add_le_add_right (Nat.le_max_right _ _) 1
  have hQ : max (A + 1) B + 1 =
      mordellRdivGWorkspaceBitBudget A B := rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact lt_of_lt_of_le hraw.1 (mordellTwoPow_mono hW)
  · exact lt_of_lt_of_le hraw.2.1 (mordellTwoPow_mono hW)
  · exact lt_of_lt_of_le hraw.2.2.1 (mordellTwoPow_mono hW)
  · exact lt_of_lt_of_le hraw.2.2.2 (mordellTwoPow_mono hW)

/-- The real H rational input word has its real coordinate bounded by the
quotient width in its raw rdivG workspace and imaginary coordinate zero. -/
theorem mordellHRealInputFx_coordinate_fits
    (p P j W : ℕ)
    (hW : mordellRdivGWorkspaceBitBudget
      (mordellIntBitWidth
        (mordellHInputNumerator P j * (2 : ℤ) ^ p))
      (mordellIntBitWidth (mordellHInputDenominator P j)) ≤ W) :
    (mordellHRealInputFx p P j).re.natAbs < 2 ^ W ∧
    (mordellHRealInputFx p P j).im.natAbs < 2 ^ W := by
  have hq := mordellRdivG_rawTemporaries_fits
    (mordellHInputNumerator P j * (2 : ℤ) ^ p)
    (mordellHInputDenominator P j)
    (mordellIntBitWidth
      (mordellHInputNumerator P j * (2 : ℤ) ^ p))
    (mordellIntBitWidth (mordellHInputDenominator P j))
    (by
      unfold mordellHInputDenominator
      positivity)
    (mordellIntBitWidth_spec _)
    (mordellIntBitWidth_spec _)
  have hquot : (GFx.rdivG
      (mordellHInputNumerator P j * (2 : ℤ) ^ p)
      (mordellHInputDenominator P j)).natAbs <
      2 ^ W :=
    lt_of_lt_of_le hq.2.2.2 (mordellTwoPow_mono hW)
  constructor
  · simpa [mordellHRealInputFx, mordellRealRatFx] using hquot
  · simp [mordellHRealInputFx, mordellRealRatFx]

/-- The Gaussian real rational input word is bounded by the corresponding
quotient width; its imaginary coordinate is exactly zero. -/
theorem mordellGRealInputFx_coordinate_fits
    (p P sn sd k W : ℕ) (hsd : 0 < sd)
    (hW : mordellRdivGWorkspaceBitBudget
      (mordellIntBitWidth
        (mordellGInputNumerator P sn k * (2 : ℤ) ^ p))
      (mordellIntBitWidth (mordellGInputDenominator P sd k)) ≤ W) :
    (mordellGRealInputFx p P sn sd k).re.natAbs < 2 ^ W ∧
    (mordellGRealInputFx p P sn sd k).im.natAbs < 2 ^ W := by
  have hq := mordellRdivG_rawTemporaries_fits
    (mordellGInputNumerator P sn k * (2 : ℤ) ^ p)
    (mordellGInputDenominator P sd k)
    (mordellIntBitWidth
      (mordellGInputNumerator P sn k * (2 : ℤ) ^ p))
    (mordellIntBitWidth (mordellGInputDenominator P sd k))
    (by
      unfold mordellGInputDenominator
      have hsdZ : (0 : ℤ) < (sd : ℤ) := by exact_mod_cast hsd
      positivity)
    (mordellIntBitWidth_spec _)
    (mordellIntBitWidth_spec _)
  have hquot : (GFx.rdivG
      (mordellGInputNumerator P sn k * (2 : ℤ) ^ p)
      (mordellGInputDenominator P sd k)).natAbs <
      2 ^ W :=
    lt_of_lt_of_le hq.2.2.2 (mordellTwoPow_mono hW)
  constructor
  · simpa [mordellGRealInputFx, mordellRealRatFx] using hquot
  · simp [mordellGRealInputFx, mordellRealRatFx]

/-- The H and G constructors' final coordinates and their literal
rdivG temporaries are bounded by their source-derived finite-range
workspace maxima. -/
theorem mordellRemainderCoefficientInputs_rawWorkspace_fits
    (p P sn sd Jr : ℕ) (hsd : 0 < sd) :
    ∀ j, ∀ hj : j ≤ Jr,
      let W := mordellRemainderCoefficientInputWorkspaceBitBudget
        p P sn sd Jr
      (mordellHCoefInputFx p P j).re.natAbs < 2 ^ W ∧
      (mordellHCoefInputFx p P j).im.natAbs < 2 ^ W ∧
      (mordellGaussCoefInputFx p P sn sd j).re.natAbs < 2 ^ W ∧
      (mordellGaussCoefInputFx p P sn sd j).im.natAbs < 2 ^ W ∧
      (mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellHInputNumerator P j * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellHInputDenominator P j)) ≤ W ∧
       ((2 * (mordellHInputNumerator P j * (2 : ℤ) ^ p)).natAbs < 2 ^ W ∧
        (2 * (mordellHInputNumerator P j * (2 : ℤ) ^ p) + (mordellHInputDenominator P j)).natAbs < 2 ^ W ∧
        (2 * (mordellHInputDenominator P j)).natAbs < 2 ^ W ∧
        (GFx.rdivG (mordellHInputNumerator P j * (2 : ℤ) ^ p) (mordellHInputDenominator P j)).natAbs < 2 ^ W)) ∧
      (mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellGInputNumerator P sn (j / 2) * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellGInputDenominator P sd (j / 2))) ≤ W ∧
       ((2 * (mordellGInputNumerator P sn (j / 2) * (2 : ℤ) ^ p)).natAbs < 2 ^ W ∧
        (2 * (mordellGInputNumerator P sn (j / 2) * (2 : ℤ) ^ p) + (mordellGInputDenominator P sd (j / 2))).natAbs < 2 ^ W ∧
        (2 * (mordellGInputDenominator P sd (j / 2))).natAbs < 2 ^ W ∧
        (GFx.rdivG (mordellGInputNumerator P sn (j / 2) * (2 : ℤ) ^ p) (mordellGInputDenominator P sd (j / 2))).natAbs < 2 ^ W)) := by
  intro j hj
  let HW := mordellHCoefInputWorkspaceBitBudget p P Jr
  let GW := mordellGaussCoefInputWorkspaceBitBudget p P sn sd Jr
  let W := mordellRemainderCoefficientInputWorkspaceBitBudget p P sn sd Jr
  have hHW : HW ≤ W := Nat.le_max_left _ _
  have hGW : GW ≤ W := Nat.le_max_right _ _
  have hHraw :
      mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellHInputNumerator P j * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellHInputDenominator P j)) ≤ HW := by
    dsimp [HW, mordellHCoefInputWorkspaceBitBudget]
    have h := mordellRemainderNatRangeMax_ge Jr j
      (fun j => mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellHInputNumerator P j * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellHInputDenominator P j))) hj
    beta_reduce at h
    omega
  have hGraw :
      mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellGInputNumerator P sn (j / 2) * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellGInputDenominator P sd (j / 2))) ≤ GW := by
    dsimp [GW, mordellGaussCoefInputWorkspaceBitBudget]
    have h := mordellRemainderNatRangeMax_ge Jr j
      (fun j => mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellGInputNumerator P sn (j / 2) * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellGInputDenominator P sd (j / 2)))) hj
    beta_reduce at h
    omega
  have hHreal := mordellHRealInputFx_coordinate_fits p P j HW hHraw
  have hHphase := mordellIPhaseFx_natAbs_le p (j / 2)
    (mordellHRealInputFx p P j)
  have hHphaseRe :
      (mordellHCoefInputFx p P j).re.natAbs ≤
        max (mordellHRealInputFx p P j).re.natAbs
          (mordellHRealInputFx p P j).im.natAbs := by
    by_cases he : Even j
    · simpa [mordellHCoefInputFx, he] using hHphase.1
    · simp [mordellHCoefInputFx, he, GFx.gzero]
  have hHphaseIm :
      (mordellHCoefInputFx p P j).im.natAbs ≤
        max (mordellHRealInputFx p P j).re.natAbs
          (mordellHRealInputFx p P j).im.natAbs := by
    by_cases he : Even j
    · simpa [mordellHCoefInputFx, he] using hHphase.2
    · simp [mordellHCoefInputFx, he, GFx.gzero]
  have hHmax :
      max (mordellHRealInputFx p P j).re.natAbs
          (mordellHRealInputFx p P j).im.natAbs < 2 ^ HW :=
    max_lt_iff.mpr ⟨hHreal.1, hHreal.2⟩
  have hGreal := mordellGRealInputFx_coordinate_fits
    p P sn sd (j / 2) GW hsd hGraw
  have hGre :
      (mordellGaussCoefInputFx p P sn sd j).re.natAbs < 2 ^ GW := by
    by_cases he : Even j
    · simpa [mordellGaussCoefInputFx, he] using hGreal.1
    · simp [mordellGaussCoefInputFx, he, GFx.gzero]
  have hGim :
      (mordellGaussCoefInputFx p P sn sd j).im.natAbs < 2 ^ GW := by
    by_cases he : Even j
    · simpa [mordellGaussCoefInputFx, he] using hGreal.2
    · simp [mordellGaussCoefInputFx, he, GFx.gzero]
  have hHre' :
      (mordellHCoefInputFx p P j).re.natAbs < 2 ^ W :=
    lt_of_le_of_lt hHphaseRe (lt_of_lt_of_le hHmax
      (mordellTwoPow_mono hHW))
  have hHim' :
      (mordellHCoefInputFx p P j).im.natAbs < 2 ^ W :=
    lt_of_le_of_lt hHphaseIm (lt_of_lt_of_le hHmax
      (mordellTwoPow_mono hHW))
  have hGre' :
      (mordellGaussCoefInputFx p P sn sd j).re.natAbs < 2 ^ W :=
    lt_of_lt_of_le hGre (mordellTwoPow_mono hGW)
  have hGim' :
      (mordellGaussCoefInputFx p P sn sd j).im.natAbs < 2 ^ W :=
    lt_of_lt_of_le hGim (mordellTwoPow_mono hGW)
  have hHrawUnder := mordellRdivG_rawTemporaries_fit_under
    (mordellHInputNumerator P j * (2 : ℤ) ^ p)
    (mordellHInputDenominator P j)
    (mordellIntBitWidth
      (mordellHInputNumerator P j * (2 : ℤ) ^ p))
    (mordellIntBitWidth (mordellHInputDenominator P j)) W
    (by
      unfold mordellHInputDenominator
      positivity)
    (mordellIntBitWidth_spec _)
    (mordellIntBitWidth_spec _)
    (le_trans hHraw hHW)
  have hGrawUnder := mordellRdivG_rawTemporaries_fit_under
    (mordellGInputNumerator P sn (j / 2) * (2 : ℤ) ^ p)
    (mordellGInputDenominator P sd (j / 2))
    (mordellIntBitWidth
      (mordellGInputNumerator P sn (j / 2) * (2 : ℤ) ^ p))
    (mordellIntBitWidth (mordellGInputDenominator P sd (j / 2))) W
    (by
      unfold mordellGInputDenominator
      positivity)
    (mordellIntBitWidth_spec _)
    (mordellIntBitWidth_spec _)
    (le_trans hGraw hGW)
  exact ⟨hHre', hHim', hGre', hGim',
    ⟨le_trans hHraw hHW, hHrawUnder⟩,
    ⟨le_trans hGraw hGW, hGrawUnder⟩⟩




/-! ## Instantiate the persistent table with its actual H/G constructors -/

/-- One concrete workspace for the low-mode remainder coefficient table:
its H/G input constructors, all persisted coefficients, all rounded
multiplication temporaries, and every row's partial convolution sum. -/
def mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  let Winput :=
    mordellRemainderCoefficientInputWorkspaceBitBudget p P sn sd Jr
  mordellRemainderCoefficientTableFullWorkspaceBitBudget
    p Winput Winput Jr

/-- The literal Gaussian and cosh input streams satisfy the G/H input
width contracts required by the persistent-table recurrence theorem. -/
theorem mordellRemainderConcreteCoefficientInputs_fit
    (p P sn sd Jr : ℕ) (hsd : 0 < sd) :
    (∀ j, j ≤ Jr →
      (mordellGaussCoefInputFx p P sn sd j).re.natAbs <
          2 ^ mordellRemainderCoefficientInputWorkspaceBitBudget
            p P sn sd Jr ∧
      (mordellGaussCoefInputFx p P sn sd j).im.natAbs <
          2 ^ mordellRemainderCoefficientInputWorkspaceBitBudget
            p P sn sd Jr) ∧
    (∀ j, j ≤ Jr →
      (mordellHCoefInputFx p P j).re.natAbs <
          2 ^ mordellRemainderCoefficientInputWorkspaceBitBudget
            p P sn sd Jr ∧
      (mordellHCoefInputFx p P j).im.natAbs <
          2 ^ mordellRemainderCoefficientInputWorkspaceBitBudget
            p P sn sd Jr) := by
  constructor
  · intro j hj
    have h := mordellRemainderCoefficientInputs_rawWorkspace_fits
      p P sn sd Jr hsd j hj
    exact ⟨h.2.2.1, h.2.2.2.1⟩
  · intro j hj
    have h := mordellRemainderCoefficientInputs_rawWorkspace_fits
      p P sn sd Jr hsd j hj
    exact ⟨h.1, h.2.1⟩

/-- Every coefficient stored by the actual persistent Mordell table
through Jr fits the concrete table workspace derived from the literal
H/G integer constructors. -/
theorem mordellRemainderConcreteCoefficientTable_allEntries_fit
    (p P sn sd Jr : ℕ) (hsd : 0 < sd) :
    ∀ k, k ≤ Jr →
      (mordellCoefFxTable p
        (mordellGaussCoefInputFx p P sn sd)
        (mordellHCoefInputFx p P) Jr k).re.natAbs <
          2 ^ mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
            p P sn sd Jr ∧
      (mordellCoefFxTable p
        (mordellGaussCoefInputFx p P sn sd)
        (mordellHCoefInputFx p P) Jr k).im.natAbs <
          2 ^ mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
            p P sn sd Jr := by
  let Winput :=
    mordellRemainderCoefficientInputWorkspaceBitBudget p P sn sd Jr
  let Wfull :=
    mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
      p P sn sd Jr
  have hInputs := mordellRemainderConcreteCoefficientInputs_fit
    p P sn sd Jr hsd
  have hTable :=
    mordellRemainderCoefficientTable_allEntries_fit
      p Winput Winput Jr
      (mordellGaussCoefInputFx p P sn sd)
      (mordellHCoefInputFx p P)
      hInputs.1 hInputs.2
  have hTableW :
      mordellRemainderCoefficientTableBitBudget Winput Winput Jr ≤ Wfull := by
    dsimp [Wfull, mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget]
    exact le_trans (Nat.le_max_left _ _)
      (Nat.le_max_right _ _)
  intro k hk
  have h := hTable k hk
  exact ⟨lt_of_lt_of_le h.1 (mordellTwoPow_mono hTableW),
    lt_of_lt_of_le h.2 (mordellTwoPow_mono hTableW)⟩

/-- The actual row n of the coefficient recurrence has raw product and
partial-sum workspaces bounded by the single concrete table workspace.
The first conjunct bounds every mulR raw temporary; the second bounds
every intermediate sumFx prefix in that row. -/
theorem mordellRemainderConcreteCoefficientRow_rawWorkspace_fits
    (p P sn sd Jr n : ℕ) (hsd : 0 < sd)
    (hn : n + 1 ≤ Jr) :
    let Winput :=
      mordellRemainderCoefficientInputWorkspaceBitBudget p P sn sd Jr
    let Wfull :=
      mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
        p P sn sd Jr
    (∀ i, i < Jr →
      MordellRemMulRRawFits p
        (mordellHCoefInputFx p P (i + 1))
        (mordellCoefFxTable p
          (mordellGaussCoefInputFx p P sn sd)
          (mordellHCoefInputFx p P) n (n - i))
        (mordellGFxMulRWorkspaceBitBudget p Winput
          (mordellRemainderCoefficientTableBitBudget Winput Winput Jr))) ∧
    (mordellRemainderCoefficientMulWorkspaceBitBudget
      p Winput Winput Jr ≤ Wfull) ∧
    (mordellRemainderCoefficientRowSumBitBudget
      Winput Winput Jr ≤ Wfull) ∧
    (∀ k, k ≤ n + 1 →
      (GFx.sumFx
        (fun i => GFx.mulR p
          (mordellHCoefInputFx p P (i + 1))
          (mordellCoefFxTable p
            (mordellGaussCoefInputFx p P sn sd)
            (mordellHCoefInputFx p P) n (n - i))) k).re.natAbs <
        2 ^ mordellRemainderCoefficientRowSumBitBudget
          Winput Winput Jr ∧
      (GFx.sumFx
        (fun i => GFx.mulR p
          (mordellHCoefInputFx p P (i + 1))
          (mordellCoefFxTable p
            (mordellGaussCoefInputFx p P sn sd)
            (mordellHCoefInputFx p P) n (n - i))) k).im.natAbs <
        2 ^ mordellRemainderCoefficientRowSumBitBudget
          Winput Winput Jr) := by
  let Winput :=
    mordellRemainderCoefficientInputWorkspaceBitBudget p P sn sd Jr
  let gHat : ℕ → GFx := mordellGaussCoefInputFx p P sn sd
  let hHat : ℕ → GFx := mordellHCoefInputFx p P
  have hInputs := mordellRemainderConcreteCoefficientInputs_fit
    p P sn sd Jr hsd
  have hRow := mordellCoefRecStepFx_rawWorkspace_fits
    p Winput Winput Jr n gHat hHat hInputs.1 hInputs.2 hn
  have hComponents :=
    mordellRemainderCoefficientTableFullWorkspace_components_le
      p Winput Winput Jr
  have hMul := hComponents.2.2.2.1
  have hSum := hComponents.2.2.2.2
  exact ⟨fun i hi => hRow.1 i hi,
    hMul, hSum,
    by first | exact hRow.2 | simpa [Winput, gHat, hHat] using hRow.2⟩


end ThreeTen
end DirichletDivisor
