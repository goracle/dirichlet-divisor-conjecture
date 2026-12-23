module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderWeightWorkspaceBitWidth

@[expose] public section

set_option linter.style.whitespace false

/-!
# One concrete raw workspace for the full low-mode remainder sum

The actual remainder program is a finite weighted sum of the persistent
coefficient table and the factorial/rate weight stream. The coefficient
table workspace is derived from the literal Gaussian/cosh input words; the
weight workspace is derived from the literal ratInvFx constructor, repeated
rounded-product power chain, and exact factorial words.

This module finally instantiates both sides of the weighted mulR and every
partial sumFx accumulator. Its Wrem is therefore an explicit computable
function of the actual precision, rational input, and truncation data.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## The concrete weighted-product and outer-sum budgets -/

/-- Workspace for every final coefficient-times-weight rounded product. -/
def mordellRemainderConcreteWeightedMulWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellGFxMulRWorkspaceBitBudget p
    (mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamWorkspaceBitBudget
      p P Q vn vd Jr)

/-- Width of each coefficient-times-weight product word. -/
def mordellRemainderConcreteWeightedTermBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellGFxMulBitBudget
    (mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamWorkspaceBitBudget
      p P Q vn vd Jr)

/-- Width of every partial sumFx accumulator in the actual weighted
remainder sum. -/
def mordellRemainderConcreteWeightedSumBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderConcreteWeightedTermBitBudget
      p P Q sn sd vn vd Jr +
    mordellNatBitWidth Jr

/-- Final Wrem for the concrete low-mode remainder sum. It covers the
coefficient input and persistent-table workspaces, the rate-inverse and
factorial weight workspaces, the final coefficient-times-weight mulR raw
temporaries, and the outer sumFx prefixes. -/
def mordellRemainderFullWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
      p P sn sd Jr +
    mordellRemainderWeightStreamWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellRemainderConcreteWeightedMulWorkspaceBitBudget
      p P Q sn sd vn vd Jr +
    mordellRemainderConcreteWeightedSumBitBudget
      p P Q sn sd vn vd Jr

/-- Every major component of the concrete remainder workspace is bounded
by the single Wrem. -/
theorem mordellRemainderFullWorkspace_components_le
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
      p P sn sd Jr ≤
        mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ∧
    mordellRemainderWeightStreamWorkspaceBitBudget
      p P Q vn vd Jr ≤
        mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ∧
    mordellRemainderConcreteWeightedMulWorkspaceBitBudget
      p P Q sn sd vn vd Jr ≤
        mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ∧
    mordellRemainderConcreteWeightedSumBitBudget
      p P Q sn sd vn vd Jr ≤
        mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr := by
  dsimp [mordellRemainderFullWorkspaceBitBudget]
  omega

/-! ## The actual coefficient-times-weight products and all sum prefixes -/

/-- Raw workspace certificate for the complete weighted remainder sum.
It instantiates the actual coefficient table and actual factorial/rate
weight words, including all raw mulR temporaries and every partial sumFx
accumulator. -/
theorem mordellRemainderConcreteWeightedSum_rawWorkspace_fits
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ)
    (hsd : 0 < sd) (hP : 10 ≤ P) (hvn : 0 < vn) :
    let Wtable :=
      mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
        p P sn sd Jr
    let Wweight :=
      mordellRemainderWeightStreamWorkspaceBitBudget p P Q vn vd Jr
    let Wmul :=
      mordellRemainderConcreteWeightedMulWorkspaceBitBudget
        p P Q sn sd vn vd Jr
    let Wsum :=
      mordellRemainderConcreteWeightedSumBitBudget
        p P Q sn sd vn vd Jr
    let Wfull :=
      mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr
    (∀ j, j < Jr,
      mordellGFxMulR_rawTemporaries_fits p
        (mordellCoefFxTable p
          (mordellGaussCoefInputFx p P sn sd)
          (mordellHCoefInputFx p P) Jr j)
        (mordellRapproxWeightFxRat p P Q vn vd j)
        Wtable Wweight
        ((mordellCoefFxTable p
          (mordellGaussCoefInputFx p P sn sd)
          (mordellHCoefInputFx p P) Jr j).re.natAbs < 2 ^ Wtable)
        ((mordellCoefFxTable p
          (mordellGaussCoefInputFx p P sn sd)
          (mordellHCoefInputFx p P) Jr j).im.natAbs < 2 ^ Wtable)
        ((mordellRapproxWeightFxRat p P Q vn vd j).re.natAbs <
          2 ^ Wweight)
        ((mordellRapproxWeightFxRat p P Q vn vd j).im.natAbs <
          2 ^ Wweight)) ∧
    (∀ j, j < Jr,
      mordellGFxMulR_roundingTemporaries_fits p
        (mordellCoefFxTable p
          (mordellGaussCoefInputFx p P sn sd)
          (mordellHCoefInputFx p P) Jr j)
        (mordellRapproxWeightFxRat p P Q vn vd j)
        Wtable Wweight
        ((mordellCoefFxTable p
          (mordellGaussCoefInputFx p P sn sd)
          (mordellHCoefInputFx p P) Jr j).re.natAbs < 2 ^ Wtable)
        ((mordellCoefFxTable p
          (mordellGaussCoefInputFx p P sn sd)
          (mordellHCoefInputFx p P) Jr j).im.natAbs < 2 ^ Wtable)
        ((mordellRapproxWeightFxRat p P Q vn vd j).re.natAbs <
          2 ^ Wweight)
        ((mordellRapproxWeightFxRat p P Q vn vd j).im.natAbs <
          2 ^ Wweight)) ∧
    mordellRemainderCoefficientInputs_rawWorkspace_fits
      p P sn sd Jr hsd ∧
    (∀ n, ∀ hn : n + 1 ≤ Jr,
      mordellRemainderConcreteCoefficientRow_rawWorkspace_fits
        p P sn sd Jr n hsd hn) ∧
    mordellRemainderRateInvInputRawWorkspace_fits
      p P Q vn vd hP hvn ∧
    mordellRemainderRateInvChain_rawWorkspace_fits
      p P Q vn vd Jr hP hvn ∧
    (∀ j, j ≤ Jr →
      (mordellFactorialWord p j).re.natAbs <
        2 ^ mordellRemainderFactorialWordBitBudget p Jr ∧
      (mordellFactorialWord p j).im.natAbs <
        2 ^ mordellRemainderFactorialWordBitBudget p Jr) ∧
    Wtable ≤ Wfull ∧
    Wweight ≤ Wfull ∧
    Wmul ≤ Wfull ∧
    Wsum ≤ Wfull ∧
    (∀ k, k ≤ Jr,
      (GFx.sumFx
        (fun j => GFx.mulR p
          (mordellCoefFxTable p
            (mordellGaussCoefInputFx p P sn sd)
            (mordellHCoefInputFx p P) Jr j)
          (mordellRapproxWeightFxRat p P Q vn vd j)) k).re.natAbs <
        2 ^ Wsum ∧
      (GFx.sumFx
        (fun j => GFx.mulR p
          (mordellCoefFxTable p
            (mordellGaussCoefInputFx p P sn sd)
            (mordellHCoefInputFx p P) Jr j)
          (mordellRapproxWeightFxRat p P Q vn vd j)) k).im.natAbs <
        2 ^ Wsum) ∧
    (mordellRapproxConcreteSumFx p P Jr sn sd
      (fun j => mordellRapproxWeightFxRat p P Q vn vd j)).re.natAbs <
        2 ^ Wfull ∧
    (mordellRapproxConcreteSumFx p P Jr sn sd
      (fun j => mordellRapproxWeightFxRat p P Q vn vd j)).im.natAbs <
        2 ^ Wfull := by
  let Wtable :=
    mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
      p P sn sd Jr
  let Wweight :=
    mordellRemainderWeightStreamWorkspaceBitBudget p P Q vn vd Jr
  let Wmul :=
    mordellRemainderConcreteWeightedMulWorkspaceBitBudget
      p P Q sn sd vn vd Jr
  let Wterm :=
    mordellRemainderConcreteWeightedTermBitBudget
      p P Q sn sd vn vd Jr
  let Wsum :=
    mordellRemainderConcreteWeightedSumBitBudget
      p P Q sn sd vn vd Jr
  let Wfull :=
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr
  have hTable := mordellRemainderConcreteCoefficientTable_allEntries_fit
    p P sn sd Jr hsd
  have hWeightAll := mordellRemainderWeightStream_rawWorkspace_fits
    p P Q vn vd Jr hP hvn
  rcases hWeightAll with
    ⟨hRateInput, hRateChain, hFactorWords, hRateInputW, hChainW,
      hChainMulW, hFactorialW, hFinalMulW, hWeightCoords,
      hWeightRaw, hWeightRound⟩
  have hterms : ∀ j < Jr,
      (GFx.mulR p
        (mordellCoefFxTable p
          (mordellGaussCoefInputFx p P sn sd)
          (mordellHCoefInputFx p P) Jr j)
        (mordellRapproxWeightFxRat p P Q vn vd j)).re.natAbs <
          2 ^ Wterm ∧
      (GFx.mulR p
        (mordellCoefFxTable p
          (mordellGaussCoefInputFx p P sn sd)
          (mordellHCoefInputFx p P) Jr j)
        (mordellRapproxWeightFxRat p P Q vn vd j)).im.natAbs <
          2 ^ Wterm := by
    intro j hj
    have hc := hTable j (Nat.le_of_lt hj)
    have hw := hWeightCoords j (Nat.le_of_lt hj)
    exact mordellGFxMulR_fits p
      (mordellCoefFxTable p
        (mordellGaussCoefInputFx p P sn sd)
        (mordellHCoefInputFx p P) Jr j)
      (mordellRapproxWeightFxRat p P Q vn vd j)
      Wtable Wweight hc.1 hc.2 hw.1 hw.2
  have hprefix : ∀ k, k ≤ Jr,
      (GFx.sumFx
        (fun j => GFx.mulR p
          (mordellCoefFxTable p
            (mordellGaussCoefInputFx p P sn sd)
            (mordellHCoefInputFx p P) Jr j)
          (mordellRapproxWeightFxRat p P Q vn vd j)) k).re.natAbs <
        2 ^ Wsum ∧
      (GFx.sumFx
        (fun j => GFx.mulR p
          (mordellCoefFxTable p
            (mordellGaussCoefInputFx p P sn sd)
            (mordellHCoefInputFx p P) Jr j)
          (mordellRapproxWeightFxRat p P Q vn vd j)) k).im.natAbs <
        2 ^ Wsum := by
    intro k hk
    have h := mordellGFxSumFx_prefix_fits
      (fun j => GFx.mulR p
        (mordellCoefFxTable p
          (mordellGaussCoefInputFx p P sn sd)
          (mordellHCoefInputFx p P) Jr j)
        (mordellRapproxWeightFxRat p P Q vn vd j))
      k Jr Wterm hk hterms
    simpa [Wsum, Wterm,
      mordellRemainderConcreteWeightedSumBitBudget,
      mordellRemainderConcreteWeightedTermBitBudget] using h
  have hComponents :=
    mordellRemainderFullWorkspace_components_le
      p P Q sn sd vn vd Jr
  have hTableW : Wtable ≤ Wfull := by
    exact hComponents.1
  have hWeightW : Wweight ≤ Wfull := by
    exact hComponents.2.1
  have hMulW : Wmul ≤ Wfull := by
    exact hComponents.2.2.1
  have hSumW : Wsum ≤ Wfull := by
    exact hComponents.2.2.2
  have hRow : ∀ n, ∀ hn : n + 1 ≤ Jr,
      mordellRemainderConcreteCoefficientRow_rawWorkspace_fits
        p P sn sd Jr n hsd hn := by
    intro n hn
    exact mordellRemainderConcreteCoefficientRow_rawWorkspace_fits
      p P sn sd Jr n hsd hn
  have hraw : ∀ j, ∀ hj : j < Jr,
      mordellGFxMulR_rawTemporaries_fits p
        (mordellCoefFxTable p
          (mordellGaussCoefInputFx p P sn sd)
          (mordellHCoefInputFx p P) Jr j)
        (mordellRapproxWeightFxRat p P Q vn vd j)
        Wtable Wweight
        ((hTable j (Nat.le_of_lt hj)).1)
        ((hTable j (Nat.le_of_lt hj)).2)
        ((hWeightCoords j (Nat.le_of_lt hj)).1)
        ((hWeightCoords j (Nat.le_of_lt hj)).2) := by
    intro j hj
    have hc := hTable j (Nat.le_of_lt hj)
    have hw := hWeightCoords j (Nat.le_of_lt hj)
    exact mordellGFxMulR_rawTemporaries_fits p
      (mordellCoefFxTable p
        (mordellGaussCoefInputFx p P sn sd)
        (mordellHCoefInputFx p P) Jr j)
      (mordellRapproxWeightFxRat p P Q vn vd j)
      Wtable Wweight hc.1 hc.2 hw.1 hw.2
  have hround : ∀ j, ∀ hj : j < Jr,
      mordellGFxMulR_roundingTemporaries_fits p
        (mordellCoefFxTable p
          (mordellGaussCoefInputFx p P sn sd)
          (mordellHCoefInputFx p P) Jr j)
        (mordellRapproxWeightFxRat p P Q vn vd j)
        Wtable Wweight
        ((hTable j (Nat.le_of_lt hj)).1)
        ((hTable j (Nat.le_of_lt hj)).2)
        ((hWeightCoords j (Nat.le_of_lt hj)).1)
        ((hWeightCoords j (Nat.le_of_lt hj)).2) := by
    intro j hj
    have hc := hTable j (Nat.le_of_lt hj)
    have hw := hWeightCoords j (Nat.le_of_lt hj)
    exact mordellGFxMulR_roundingTemporaries_fits p
      (mordellCoefFxTable p
        (mordellGaussCoefInputFx p P sn sd)
        (mordellHCoefInputFx p P) Jr j)
      (mordellRapproxWeightFxRat p P Q vn vd j)
      Wtable Wweight hc.1 hc.2 hw.1 hw.2
  have hFinal := hprefix Jr le_rfl
  have hFinalRe :
      (mordellRapproxConcreteSumFx p P Jr sn sd
        (fun j => mordellRapproxWeightFxRat p P Q vn vd j)).re.natAbs <
        2 ^ Wsum := by
    simpa [mordellRapproxConcreteSumFx, mordellRapproxWeightedSumFx] using hFinal.1
  have hFinalIm :
      (mordellRapproxConcreteSumFx p P Jr sn sd
        (fun j => mordellRapproxWeightFxRat p P Q vn vd j)).im.natAbs <
        2 ^ Wsum := by
    simpa [mordellRapproxConcreteSumFx, mordellRapproxWeightedSumFx] using hFinal.2
  exact ⟨
    hraw,
    hround,
    mordellRemainderCoefficientInputs_rawWorkspace_fits
      p P sn sd Jr hsd,
    hRow,
    hRateInput,
    hRateChain,
    hFactorWords,
    hTableW,
    hWeightW,
    hMulW,
    hSumW,
    fun k hk => hprefix k hk,
    lt_of_lt_of_le hFinalRe (mordellTwoPow_mono hSumW),
    lt_of_lt_of_le hFinalIm (mordellTwoPow_mono hSumW)⟩


/-! ## Instantiate the combined half-line/remainder schoolbook bound -/

/-- The half-line sample stream and the complete concrete remainder
constructor/table/weight arithmetic admit one combined schoolbook bound.
The remainder workspace is no longer a free contract: it is the explicit
source-derived value mordellRemainderFullWorkspaceBitBudget. -/
theorem mordellHalfAndRemainderFullSchoolbookBitCost_withConcreteWorkspace_le
    (Cword p P Q m N sn sd : ℕ) (un : ℤ)
    (ud K Jr : ℕ) (vn : ℤ) (vd : ℕ) :
    mordellHalfAndRemainderFullSchoolbookBitCost
      Cword p P Q m N sn sd un ud K Jr
      (mordellRemainderFullWorkspaceBitBudget
        p P Q sn sd vn vd Jr) ≤
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) *
        Cword *
        mordellEFxEffectiveSampleWorkspace
          p P Q m N sn sd
          (mordellHalfPositiveShiftNumerator un ud ell) (2 * ud) ^ 2) +
      (∑ ell ∈ Finset.range K,
        mordellEFxEffectiveFullPrimitiveOperationEnvelope
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) *
        Cword *
        mordellEFxEffectiveSampleWorkspace
          p P Q m N sn sd
          (mordellHalfNegativeShiftNumerator un ud ell) (2 * ud) ^ 2) +
      mordellRemainderFullPrimitiveOperations p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
  exact mordellHalfAndRemainderFullSchoolbookBitCost_le
    Cword p P Q m N sn sd un ud K Jr
    (mordellRemainderFullWorkspaceBitBudget
      p P Q sn sd vn vd Jr)

/-- The actual rational coefficient and rate inputs satisfy the
source-derived full remainder workspace assumptions used by the combined
cost theorem. -/
theorem mordellRemainderFullWorkspace_rawTemporaries_fits
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ)
    (hsd : 0 < sd) (hP : 10 ≤ P) (hvn : 0 < vn) :
    mordellRemainderConcreteWeightedSum_rawWorkspace_fits
      p P Q sn sd vn vd Jr hsd hP hvn := by
  exact mordellRemainderConcreteWeightedSum_rawWorkspace_fits
    p P Q sn sd vn vd Jr hsd hP hvn


end ThreeTen
end DirichletDivisor
