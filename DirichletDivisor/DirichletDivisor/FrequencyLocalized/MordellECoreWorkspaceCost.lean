module

public import DirichletDivisor.FrequencyLocalized.MordellECoreWorkspace

@[expose] public section

set_option linter.style.whitespace false

/-!
# Single branch-dependent workspace and schoolbook cost for the E core

The lower layers already certify the coordinate growth of the concrete
Watson and entire-series programs, raw temporary growth of one mulR/rdivG,
uniform raw growth along a chain, and every sumFx prefix. This module takes
the maxima of precisely those source-level component budgets.

The resulting W is no longer a free hypothesis in the E-core schoolbook
bound. The separate rational-input construction, Machin-pi construction,
selector/cutoff, and initial square-root generation remain outside this
iterative-core cost.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## The Watson workspace -/

/-- One workspace bound for all charged integer temporaries in the
Watson E core: every chain mulR, the final multiplication by the reciprocal
rate, the factor words, and the complete sumFx accumulation. -/
def mordellWatsonCoreWorkspaceBitBudget
    (p P Q N sn sd vn vd : ℕ) : ℕ :=
  let rhoWidth := mordellRhoNumeratorBitBudget p P (sn : ℤ) vd
  let factorWidth := mordellWatsonFactorBitBudget N rhoWidth
  let initialWidth := mordellIntBitWidth (2 ^ p : ℤ)
  let chainWidth :=
    mordellGFxChainBitBudget initialWidth factorWidth N
  let sumWidth := mordellWatsonSumBitBudget p N rhoWidth
  let rateWidth := mordellRatInvNumeratorBitBudget p P Q vd
  max
    (mordellGFxMulRWorkspaceBitBudget p chainWidth factorWidth)
    (max
      (mordellGFxMulRWorkspaceBitBudget p rateWidth sumWidth)
      (max sumWidth
        (max factorWidth
          (max rhoWidth (max rateWidth initialWidth)))))

/-- Each source-level component workspace of the Watson core is at most
the single W chosen by mordellWatsonCoreWorkspaceBitBudget. -/
theorem mordellWatsonCoreWorkspace_components_le
    (p P Q N sn sd vn vd : ℕ) :
    let rhoWidth := mordellRhoNumeratorBitBudget p P (sn : ℤ) vd
    let factorWidth := mordellWatsonFactorBitBudget N rhoWidth
    let initialWidth := mordellIntBitWidth (2 ^ p : ℤ)
    let chainWidth :=
      mordellGFxChainBitBudget initialWidth factorWidth N
    let sumWidth := mordellWatsonSumBitBudget p N rhoWidth
    let rateWidth := mordellRatInvNumeratorBitBudget p P Q vd
    let W := mordellWatsonCoreWorkspaceBitBudget p P Q N sn sd vn vd
    mordellGFxMulRWorkspaceBitBudget p chainWidth factorWidth ≤ W ∧
    mordellGFxMulRWorkspaceBitBudget p rateWidth sumWidth ≤ W ∧
    sumWidth ≤ W ∧ factorWidth ≤ W ∧ rhoWidth ≤ W ∧
    rateWidth ≤ W ∧ initialWidth ≤ W := by
  dsimp [mordellWatsonCoreWorkspaceBitBudget]
  refine ⟨Nat.le_max_left _ _, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _)
          (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))))
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _)
          (le_trans (Nat.le_max_right _ _)
            (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))))
  · exact le_trans (Nat.le_max_right _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _)
          (le_trans (Nat.le_max_right _ _)
            (le_trans (Nat.le_max_right _ _)
              (Nat.le_max_right _ _)))))
/-! ## The entire-series workspace -/

/-- One workspace bound for all charged integer temporaries in the
entire-series E core: both ratio constructors, both chain multiplications,
the exact even/odd additions, and every sumFx prefix. -/
def mordellEntireCoreWorkspaceBitBudget
    (p P K vn vd sn sd : ℕ) : ℕ :=
  let wWidth := mordellWFxRatNumeratorBitBudget p P vn sd
  let startWidth := mordellEntireStartBitBudget p vn sd
  let ratioWidth := mordellEntireRatioBitBudget p P vn vd sn sd
  let chainWidth := mordellEntireChainBitBudget p P vn vd sn sd K
  let termWidth := chainWidth + 1
  let sumWidth := termWidth + mordellNatBitWidth K
  let denominatorWidth := mordellEntireRatioDenominatorBitBudget K
  max
    (mordellGFxMulRWorkspaceBitBudget p chainWidth ratioWidth)
    (max
      (mordellRdivGWorkspaceBitBudget wWidth denominatorWidth)
      (max
        (mordellRdivGWorkspaceBitBudget (wWidth + 1) denominatorWidth)
        (max termWidth
          (max sumWidth (max ratioWidth (max startWidth denominatorWidth))))))

/-- Every source-level component workspace of the entire-series core is
at most its single branch W. -/
theorem mordellEntireCoreWorkspace_components_le
    (p P K vn vd sn sd : ℕ) :
    let wWidth := mordellWFxRatNumeratorBitBudget p P vn sd
    let startWidth := mordellEntireStartBitBudget p vn sd
    let ratioWidth := mordellEntireRatioBitBudget p P vn vd sn sd
    let chainWidth := mordellEntireChainBitBudget p P vn vd sn sd K
    let termWidth := chainWidth + 1
    let sumWidth := termWidth + mordellNatBitWidth K
    let denominatorWidth := mordellEntireRatioDenominatorBitBudget K
    let W := mordellEntireCoreWorkspaceBitBudget p P K vn vd sn sd
    mordellGFxMulRWorkspaceBitBudget p chainWidth ratioWidth ≤ W ∧
    mordellRdivGWorkspaceBitBudget wWidth denominatorWidth ≤ W ∧
    mordellRdivGWorkspaceBitBudget (wWidth + 1) denominatorWidth ≤ W ∧
    termWidth ≤ W ∧ sumWidth ≤ W ∧ ratioWidth ≤ W ∧
    startWidth ≤ W ∧ denominatorWidth ≤ W ∧ wWidth ≤ W := by
  dsimp [mordellEntireCoreWorkspaceBitBudget]
  refine ⟨Nat.le_max_left _ _, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _)
          (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))))
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _)
          (le_trans (Nat.le_max_right _ _)
            (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))))
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _)
          (le_trans (Nat.le_max_right _ _)
            (le_trans (Nat.le_max_right _ _)
              (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))))))
  · exact le_trans (Nat.le_max_right _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _)
          (le_trans (Nat.le_max_right _ _)
            (le_trans (Nat.le_max_right _ _)
              (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))))))
  · exact le_trans (Nat.le_max_right _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _)
          (le_trans (Nat.le_max_right _ _)
            (le_trans (Nat.le_max_right _ _)
              (le_trans (Nat.le_max_right _ _)
                (Nat.le_max_right _ _)))))))
  · exact le_trans (Nat.le_add_right _ _)
      (le_trans (Nat.le_max_left _ _)
        (le_trans (Nat.le_max_right _ _)
          (le_trans (Nat.le_max_right _ _)
            (le_trans (Nat.le_max_right _ _)
              (le_trans (Nat.le_max_right _ _)
                (Nat.le_max_right _ _))))))
/-! ## Actual dispatcher and its instantiated schoolbook bit cost -/

/-- The exact workspace chosen by the same Nat/Bool selector as the
effective E evaluator. -/
def mordellEFxEffectiveCoreWorkspaceBitBudget
    (p P Q m N sn sd vn vd : ℕ) : ℕ :=
  if mordellWatsonSafeSelector N sn sd vn vd then
    mordellWatsonCoreWorkspaceBitBudget p P Q N sn sd vn vd
  else
    mordellEntireCoreWorkspaceBitBudget p P
      (mordellEntireCutoff sn sd vn vd m) vn vd sn sd

/-- Schoolbook bit-cost upper bound for the actual dispatcher core with
its source-derived branch workspace, not an unconstrained W parameter. -/
theorem mordellEFxEffectiveCoreSchoolbookBitCost_withWorkspace_le
    (Cword p P Q m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveCoreSchoolbookBitCost
      Cword
      (mordellEFxEffectiveCoreWorkspaceBitBudget
        p P Q m N sn sd vn vd)
      m N sn sd vn vd ≤
      (if mordellWatsonSafeSelector N sn sd vn vd then
        19 * N ^ 2 + 2 * N + 16
       else
        28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
          4 * mordellEntireCutoff sn sd vn vd m) *
      Cword *
      (mordellEFxEffectiveCoreWorkspaceBitBudget
        p P Q m N sn sd vn vd) ^ 2 := by
  exact mordellEFxEffectiveCoreSchoolbookBitCost_le
    Cword
    (mordellEFxEffectiveCoreWorkspaceBitBudget
      p P Q m N sn sd vn vd)
    m N sn sd vn vd

end ThreeTen
end DirichletDivisor
