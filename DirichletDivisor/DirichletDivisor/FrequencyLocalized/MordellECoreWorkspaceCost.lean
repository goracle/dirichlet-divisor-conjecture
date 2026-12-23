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
/-! ## The two remaining literal temporaries -/

/-- The mulR workspace also covers the intermediate doubled bilinear
numerators and the power-of-two rounding bias itself. These are distinct
temporaries from the already-certified biased numerators and denominator. -/
theorem mordellGFxMulR_roundingTemporaries_fits
    (p : ℕ) (a b : GFx) (A B : ℕ)
    (haRe : a.re.natAbs < 2 ^ A) (haIm : a.im.natAbs < 2 ^ A)
    (hbRe : b.re.natAbs < 2 ^ B) (hbIm : b.im.natAbs < 2 ^ B) :
    let W := mordellGFxMulRWorkspaceBitBudget p A B
    (2 * (a.re * b.re - a.im * b.im)).natAbs < 2 ^ W ∧
    (2 * (a.re * b.im + a.im * b.re)).natAbs < 2 ^ W ∧
    ((2 : ℤ) ^ p).natAbs < 2 ^ W := by
  dsimp
  let W := mordellGFxMulRWorkspaceBitBudget p A B
  let X := A + B + 2
  let Y := mordellIntBitWidth (2 ^ p : ℤ)
  have hnumRe := mordellIntSubMul_fits
    a.re b.re a.im b.im A B haRe hbRe haIm hbIm
  have hnumIm := mordellIntAddMul_fits
    a.re b.im a.im b.re A B haRe hbIm haIm hbRe
  have hdoubleRe := mordellIntDouble_fits
    (a.re * b.re - a.im * b.im) (A + B + 1) hnumRe
  have hdoubleIm := mordellIntDouble_fits
    (a.re * b.im + a.im * b.re) (A + B + 1) hnumIm
  have hX : X ≤ W := by
    dsimp [W, mordellGFxMulRWorkspaceBitBudget]
    exact le_trans (Nat.le_max_left X Y)
      (le_trans (Nat.le_max_left (max X Y)
        (mordellIntBitWidth (2 ^ (p + 1) : ℤ))) (Nat.le_succ _))
  have hY : Y ≤ W := by
    dsimp [W, mordellGFxMulRWorkspaceBitBudget]
    exact le_trans (Nat.le_max_right X Y)
      (le_trans (Nat.le_max_left (max X Y)
        (mordellIntBitWidth (2 ^ (p + 1) : ℤ))) (Nat.le_succ _))
  have hpow : ((2 : ℤ) ^ p).natAbs < 2 ^ Y :=
    mordellIntBitWidth_spec _
  have hdoubleBudget : (A + B + 1) + 1 = X := by
    dsimp [X]
    omega
  have hdoubleRe' :
      (2 * (a.re * b.re - a.im * b.im)).natAbs < 2 ^ X := by
    rw [← hdoubleBudget]
    exact hdoubleRe
  have hdoubleIm' :
      (2 * (a.re * b.im + a.im * b.re)).natAbs < 2 ^ X := by
    rw [← hdoubleBudget]
    exact hdoubleIm
  refine ⟨?_, ?_, ?_⟩
  · exact lt_of_lt_of_le hdoubleRe' (mordellTwoPow_mono hX)
  · exact lt_of_lt_of_le hdoubleIm' (mordellTwoPow_mono hX)
  · exact lt_of_lt_of_le hpow (mordellTwoPow_mono hY)

/-- Every rounded multiplication in a concrete chain also has its
unbiased doubled bilinear numerators and dyadic rounding bias bounded by
the same uniform chain workspace. -/
theorem mordellGFxChain_roundingTemporaries_fits
    (p : ℕ) (ch : ℕ → GFx) (T0 : GFx) (A B N : ℕ)
    (hT0Re : T0.re.natAbs < 2 ^ A)
    (hT0Im : T0.im.natAbs < 2 ^ A)
    (hch : ∀ n < N,
      (ch n).re.natAbs < 2 ^ B ∧ (ch n).im.natAbs < 2 ^ B) :
    ∀ n, ∀ hn : n < N,
      mordellGFxMulR_roundingTemporaries_fits p
        (GFx.chainFx p ch T0 n) (ch n)
        (mordellGFxChainBitBudget A B N) B
        (by
          have hraw := mordellGFxChain_rawWorkspace_fits p ch T0
            A B N hT0Re hT0Im hch
          exact (hraw.1 n (Nat.le_of_lt hn)).1)
        (by
          have hraw := mordellGFxChain_rawWorkspace_fits p ch T0
            A B N hT0Re hT0Im hch
          exact (hraw.1 n (Nat.le_of_lt hn)).2)
        (hch n hn).1 (hch n hn).2 := by
  intro n hn
  have hraw := mordellGFxChain_rawWorkspace_fits p ch T0
    A B N hT0Re hT0Im hch
  exact mordellGFxMulR_roundingTemporaries_fits p
    (GFx.chainFx p ch T0 n) (ch n)
    (mordellGFxChainBitBudget A B N) B
    (hraw.1 n (Nat.le_of_lt hn)).1
    (hraw.1 n (Nat.le_of_lt hn)).2
    (hch n hn).1 (hch n hn).2

/-- The odd-ratio constructor also forms 2*j before adding three. Its
intermediate doubled index fits the same denominator width budget. -/
theorem mordellEntireRatioDoubleIndex_fits
    (j K : ℕ) (hj : j < K) :
    (2 * (j : ℤ)).natAbs <
      2 ^ mordellEntireRatioDenominatorBitBudget K := by
  have hcap := mordellNatBitWidth_spec (2 * K + 3)
  have heq : 2 * (j : ℤ) = ((2 * j : ℕ) : ℤ) := by
    push_cast
    ring
  rw [heq]
  have habs : (((2 * j : ℕ) : ℤ).natAbs) = 2 * j := by simp
  rw [habs]
  exact lt_of_le_of_lt (by omega : 2 * j ≤ 2 * K + 3) hcap

/-! ## Instantiating the Watson workspace on the actual evaluator -/

/-- The generic raw-chain theorem, factor-construction ledger, and
prefix-sum bound apply to the actual Watson source expressions. -/
theorem mordellWatsonCoreRawWorkspace_fits
    (p P Q N sn sd vn vd : ℕ)
    (hP : 10 ≤ P) (hsd : 0 < sd) (hvn : 0 < vn) :
    let rhoWord := rhoRe p P (sn : ℤ) (vn : ℤ) sd vd
    let rhoWidth := mordellRhoNumeratorBitBudget p P (sn : ℤ) vd
    let factorWidth := mordellWatsonFactorBitBudget N rhoWidth
    let initialWidth := mordellIntBitWidth (2 ^ p : ℤ)
    let ch := fun m : ℕ => (⟨0, (2 * (m : ℤ) + 1) * rhoWord⟩ : GFx)
    let start : GFx := ⟨(2 : ℤ) ^ p, 0⟩
    let chainWidth := mordellGFxChainBitBudget initialWidth factorWidth N
    let sumWidth := mordellWatsonSumBitBudget p N rhoWidth
    let rateWidth := mordellRatInvNumeratorBitBudget p P Q vd
    (mordellGFxChain_rawWorkspace_fits p ch start
      initialWidth factorWidth N
      (mordellIntBitWidth_spec (2 ^ p : ℤ))
      (by simp [initialWidth])
      (mordellWatsonFactors_fits N rhoWord rhoWidth
        (rhoRe_bitWidth_fits p P (sn : ℤ) (vn : ℤ) sd vd
          hP hsd (by exact_mod_cast hvn)))) ∧
    (mordellGFxChain_roundingTemporaries_fits p ch start
      initialWidth factorWidth N
      (mordellIntBitWidth_spec (2 ^ p : ℤ))
      (by simp [initialWidth])
      (mordellWatsonFactors_fits N rhoWord rhoWidth
        (rhoRe_bitWidth_fits p P (sn : ℤ) (vn : ℤ) sd vd
          hP hsd (by exact_mod_cast hvn)))) ∧
    (∀ m, ∀ hm : m < N,
      mordellWatsonFactorWordTemporaries_fits
        m N rhoWord rhoWidth hm
        (rhoRe_bitWidth_fits p P (sn : ℤ) (vn : ℤ) sd vd
          hP hsd (by exact_mod_cast hvn))) ∧
    (∀ k, ∀ hk : k ≤ N,
      (GFx.sumFx (GFx.watsonPh p rhoWord) k).re.natAbs <
          2 ^ sumWidth ∧
      (GFx.sumFx (GFx.watsonPh p rhoWord) k).im.natAbs <
          2 ^ sumWidth) ∧
    (∀ (hsumRe : (GFx.sumFx (GFx.watsonPh p rhoWord) N).re.natAbs <
        2 ^ sumWidth)
      (hsumIm : (GFx.sumFx (GFx.watsonPh p rhoWord) N).im.natAbs <
        2 ^ sumWidth),
      mordellGFxMulR_rawTemporaries_fits p
        (ratInvFx p P Q (vn : ℤ) vd)
        (GFx.sumFx (GFx.watsonPh p rhoWord) N)
        rateWidth sumWidth
        (ratInvRe_bitWidth_fits p P Q (vn : ℤ) vd hP
          (by exact_mod_cast hvn))
        (by simpa using
          (ratInvRe_bitWidth_fits p P Q (vn : ℤ) vd hP
            (by exact_mod_cast hvn)))
        hsumRe hsumIm) ∧
    (∀ (hsumRe : (GFx.sumFx (GFx.watsonPh p rhoWord) N).re.natAbs <
        2 ^ sumWidth)
      (hsumIm : (GFx.sumFx (GFx.watsonPh p rhoWord) N).im.natAbs <
        2 ^ sumWidth),
      mordellGFxMulR_roundingTemporaries_fits p
        (ratInvFx p P Q (vn : ℤ) vd)
        (GFx.sumFx (GFx.watsonPh p rhoWord) N)
        rateWidth sumWidth
        (ratInvRe_bitWidth_fits p P Q (vn : ℤ) vd hP
          (by exact_mod_cast hvn))
        (by simpa using
          (ratInvRe_bitWidth_fits p P Q (vn : ℤ) vd hP
            (by exact_mod_cast hvn)))
        hsumRe hsumIm) := by
  let rhoWord : ℤ := rhoRe p P (sn : ℤ) (vn : ℤ) sd vd
  let rhoWidth : ℕ := mordellRhoNumeratorBitBudget p P (sn : ℤ) vd
  let factorWidth : ℕ := mordellWatsonFactorBitBudget N rhoWidth
  let initialWidth : ℕ := mordellIntBitWidth (2 ^ p : ℤ)
  let ch : ℕ → GFx := fun m => ⟨0, (2 * (m : ℤ) + 1) * rhoWord⟩
  let start : GFx := ⟨(2 : ℤ) ^ p, 0⟩
  let chainWidth : ℕ :=
    mordellGFxChainBitBudget initialWidth factorWidth N
  let sumWidth : ℕ := mordellWatsonSumBitBudget p N rhoWidth
  let rateWidth : ℕ := mordellRatInvNumeratorBitBudget p P Q vd
  have hrho : rhoWord.natAbs < 2 ^ rhoWidth := by
    exact rhoRe_bitWidth_fits p P (sn : ℤ) (vn : ℤ) sd vd
      hP hsd (by exact_mod_cast hvn)
  have hfactor := mordellWatsonFactors_fits N rhoWord rhoWidth hrho
  have hstartRe : start.re.natAbs < 2 ^ initialWidth := by
    exact mordellIntBitWidth_spec (2 ^ p : ℤ)
  have hstartIm : start.im.natAbs < 2 ^ initialWidth := by
    simp [start, initialWidth]
  have hchain := mordellGFxChain_rawWorkspace_fits p ch start
    initialWidth factorWidth N hstartRe hstartIm hfactor
  have hroundChain := mordellGFxChain_roundingTemporaries_fits
    p ch start initialWidth factorWidth N hstartRe hstartIm hfactor
  have hterms : ∀ m < N,
      (GFx.watsonPh p rhoWord m).re.natAbs < 2 ^ chainWidth ∧
      (GFx.watsonPh p rhoWord m).im.natAbs < 2 ^ chainWidth := by
    intro m hm
    rw [mordellWatsonPh_eq_chain]
    exact hchain.1 m (Nat.le_of_lt hm)
  have hprefix : ∀ k ≤ N,
      (GFx.sumFx (GFx.watsonPh p rhoWord) k).re.natAbs <
          2 ^ sumWidth ∧
      (GFx.sumFx (GFx.watsonPh p rhoWord) k).im.natAbs <
          2 ^ sumWidth := by
    intro k hk
    have h := mordellGFxSumFx_prefix_fits
      (GFx.watsonPh p rhoWord) k N chainWidth hk hterms
    simpa [sumWidth, mordellWatsonSumBitBudget,
      mordellWatsonPowerBitBudget, chainWidth,
      mordellGFxChainBitBudget, initialWidth, factorWidth] using h
  have hrate : (ratInvRe p P Q (vn : ℤ) vd).natAbs <
      2 ^ rateWidth :=
    ratInvRe_bitWidth_fits p P Q (vn : ℤ) vd hP
      (by exact_mod_cast hvn)
  have hrateIm :
      (-(ratInvRe p P Q (vn : ℤ) vd)).natAbs < 2 ^ rateWidth := by
    simpa using hrate
  refine ⟨hchain, hroundChain, ?_, hprefix, ?_, ?_⟩
  · intro m hm
    exact mordellWatsonFactorWordTemporaries_fits
      m N rhoWord rhoWidth hm hrho
  · intro hsumRe hsumIm
    exact mordellGFxMulR_rawTemporaries_fits p
      (ratInvFx p P Q (vn : ℤ) vd)
      (GFx.sumFx (GFx.watsonPh p rhoWord) N)
      rateWidth sumWidth hrate hrateIm hsumRe hsumIm
  · intro hsumRe hsumIm
    exact mordellGFxMulR_roundingTemporaries_fits p
      (ratInvFx p P Q (vn : ℤ) vd)
      (GFx.sumFx (GFx.watsonPh p rhoWord) N)
      rateWidth sumWidth hrate hrateIm hsumRe hsumIm

/-! ## Instantiating both entire-series chains and ratio words -/

/-- Both actual entire-series chains have the generic raw mulR workspace
certificate. This theorem also certifies the literal even/odd rdivG
temporaries, pairwise term additions, and every partial outer sum. -/
theorem mordellEntireCoreRawWorkspace_fits
    (p P K vn vd sn sd : ℕ)
    (hvd : 0 < vd) (hsn : 0 < sn) :
    let wFx := wFxRat p P vn vd sn sd
    let wWidth := mordellWFxRatNumeratorBitBudget p P vn sd
    let startWidth := mordellEntireStartBitBudget p vn sd
    let ratioWidth := mordellEntireRatioBitBudget p P vn vd sn sd
    let chainWidth := mordellEntireChainBitBudget p P vn vd sn sd K
    let termWidth := chainWidth + 1
    let sumWidth := termWidth + mordellNatBitWidth K
    let E0 : GFx := ⟨(sqrtRatFx p sd (4 * sn) : ℤ), 0⟩
    let oWord : ℤ :=
      (sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ)
    let O0 : GFx := ⟨-oWord, -oWord⟩
    let chE := fun j : ℕ => GFx.imagG (GFx.rdivG wFx ((j : ℤ) + 1))
    let chO := fun j : ℕ => GFx.imagG (GFx.rdivG (2 * wFx) (2 * (j : ℤ) + 3))
    (mordellGFxChain_rawWorkspace_fits p chE E0
      startWidth ratioWidth K
      (by
        have hroot := mordellEntireE0InitialWord_fits p sn sd
        have hA : mordellSqrtRatFxBitBudget p sd ≤ startWidth := by
          dsimp [startWidth, mordellEntireStartBitBudget]
          exact le_max_left _ _
        have hInt : (sqrtRatFx p sd (4 * sn) : ℤ).natAbs <
            2 ^ mordellSqrtRatFxBitBudget p sd := by simpa using hroot
        exact lt_of_lt_of_le hInt (mordellTwoPow_mono hA))
      (by simp [E0, startWidth])
      (by
        intro j hj
        exact mordellEntireEvenRatio_fits j wFx wWidth ratioWidth
          (wFxRat_bitWidth_fits p P vn vd sn sd hvd hsn)
          (Nat.le_add_right _ _))) ∧
    (mordellGFxChain_roundingTemporaries_fits p chE E0
      startWidth ratioWidth K
      (by
        have hroot := mordellEntireE0InitialWord_fits p sn sd
        have hA : mordellSqrtRatFxBitBudget p sd ≤ startWidth := by
          dsimp [startWidth, mordellEntireStartBitBudget]
          exact le_max_left _ _
        have hInt : (sqrtRatFx p sd (4 * sn) : ℤ).natAbs <
            2 ^ mordellSqrtRatFxBitBudget p sd := by simpa using hroot
        exact lt_of_lt_of_le hInt (mordellTwoPow_mono hA))
      (by simp [E0, startWidth])
      (by
        intro j hj
        exact mordellEntireEvenRatio_fits j wFx wWidth ratioWidth
          (wFxRat_bitWidth_fits p P vn vd sn sd hvd hsn)
          (Nat.le_add_right _ _))) ∧
    (mordellGFxChain_rawWorkspace_fits p chO O0
      startWidth ratioWidth K
      (by
        have hroot := mordellEntireO0InitialWord_fits p vn vd sn sd
        have hA : mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2) ≤ startWidth := by
          dsimp [startWidth, mordellEntireStartBitBudget]
          exact le_max_right _ _
        have hInt : oWord.natAbs <
            2 ^ mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2) := by
          simpa [oWord] using hroot
        exact lt_of_lt_of_le hInt (mordellTwoPow_mono hA))
      (by
        have hroot := mordellEntireO0InitialWord_fits p vn vd sn sd
        have hA : mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2) ≤ startWidth := by
          dsimp [startWidth, mordellEntireStartBitBudget]
          exact le_max_right _ _
        have hInt : oWord.natAbs <
            2 ^ mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2) := by
          simpa [oWord] using hroot
        have h := lt_of_lt_of_le hInt (mordellTwoPow_mono hA)
        simpa [O0, oWord] using h)
      (by
        intro j hj
        have hw := wFxRat_bitWidth_fits p P vn vd sn sd hvd hsn
        have hB : ratioWidth =
            wWidth + mordellIntBitWidth (2 : ℤ) := by rfl
        simpa [chO] using
          (mordellEntireOddRatio_fits j wFx wWidth ratioWidth hw hB))) ∧
    (mordellGFxChain_roundingTemporaries_fits p chO O0
      startWidth ratioWidth K
      (by
        have hroot := mordellEntireO0InitialWord_fits p vn vd sn sd
        have hA : mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2) ≤ startWidth := by
          dsimp [startWidth, mordellEntireStartBitBudget]
          exact le_max_right _ _
        have hInt : oWord.natAbs <
            2 ^ mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2) := by
          simpa [oWord] using hroot
        exact lt_of_lt_of_le hInt (mordellTwoPow_mono hA))
      (by
        have hroot := mordellEntireO0InitialWord_fits p vn vd sn sd
        have hA : mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2) ≤ startWidth := by
          dsimp [startWidth, mordellEntireStartBitBudget]
          exact le_max_right _ _
        have hInt : oWord.natAbs <
            2 ^ mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2) := by
          simpa [oWord] using hroot
        have h := lt_of_lt_of_le hInt (mordellTwoPow_mono hA)
        simpa [O0, oWord] using h)
      (by
        intro j hj
        have hw := wFxRat_bitWidth_fits p P vn vd sn sd hvd hsn
        have hB : ratioWidth =
            wWidth + mordellIntBitWidth (2 : ℤ) := by rfl
        simpa [chO] using
          (mordellEntireOddRatio_fits j wFx wWidth ratioWidth hw hB))) ∧
    (∀ j, ∀ hj : j < K,
      mordellEntireEvenRatio_rawWorkspace_fits
        j K wFx wWidth hj
        (wFxRat_bitWidth_fits p P vn vd sn sd hvd hsn)) ∧
    (∀ j, ∀ hj : j < K,
      mordellEntireOddRatio_rawWorkspace_fits
        j K wFx wWidth hj
        (wFxRat_bitWidth_fits p P vn vd sn sd hvd hsn)) ∧
    (∀ j, ∀ hj : j < K,
      mordellEntireRatioDoubleIndex_fits j K hj) ∧
    (∀ k < K,
      (GFx.add
        (GFx.chainFx p chE E0 k)
        (GFx.chainFx p chO O0 k)).re.natAbs < 2 ^ termWidth ∧
      (GFx.add
        (GFx.chainFx p chE E0 k)
        (GFx.chainFx p chO O0 k)).im.natAbs < 2 ^ termWidth) ∧
    (∀ k ≤ K,
      (GFx.sumFx
        (fun k => GFx.add
          (GFx.chainFx p chE E0 k)
          (GFx.chainFx p chO O0 k)) k).re.natAbs < 2 ^ sumWidth ∧
      (GFx.sumFx
        (fun k => GFx.add
          (GFx.chainFx p chE E0 k)
          (GFx.chainFx p chO O0 k)) k).im.natAbs < 2 ^ sumWidth) := by
  let wFx : ℤ := wFxRat p P vn vd sn sd
  let wWidth : ℕ := mordellWFxRatNumeratorBitBudget p P vn sd
  let startWidth : ℕ := mordellEntireStartBitBudget p vn sd
  let ratioWidth : ℕ := mordellEntireRatioBitBudget p P vn vd sn sd
  let chainWidth : ℕ := mordellEntireChainBitBudget p P vn vd sn sd K
  let termWidth : ℕ := chainWidth + 1
  let sumWidth : ℕ := termWidth + mordellNatBitWidth K
  let E0 : GFx := ⟨(sqrtRatFx p sd (4 * sn) : ℤ), 0⟩
  let oWord : ℤ :=
    (sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ)
  let O0 : GFx := ⟨-oWord, -oWord⟩
  let chE : ℕ → GFx := fun j => GFx.imagG (GFx.rdivG wFx ((j : ℤ) + 1))
  let chO : ℕ → GFx := fun j => GFx.imagG (GFx.rdivG (2 * wFx) (2 * (j : ℤ) + 3))
  have hw : wFx.natAbs < 2 ^ wWidth := by
    exact wFxRat_bitWidth_fits p P vn vd sn sd hvd hsn
  have hWle : wWidth ≤ ratioWidth := by
    exact Nat.le_add_right _ _
  have hB : ratioWidth = wWidth + mordellIntBitWidth (2 : ℤ) := by
    rfl
  have hEroot := mordellEntireE0InitialWord_fits p sn sd
  have hOroot := mordellEntireO0InitialWord_fits p vn vd sn sd
  have hAeven : mordellSqrtRatFxBitBudget p sd ≤ startWidth := by
    dsimp [startWidth, mordellEntireStartBitBudget]
    exact le_max_left _ _
  have hAodd :
      mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2) ≤ startWidth := by
    dsimp [startWidth, mordellEntireStartBitBudget]
    exact le_max_right _ _
  have hErootInt :
      (sqrtRatFx p sd (4 * sn) : ℤ).natAbs <
        2 ^ mordellSqrtRatFxBitBudget p sd := by
    simpa using hEroot
  have hOrootInt :
      oWord.natAbs <
        2 ^ mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2) := by
    simpa [oWord] using hOroot
  have hE0Re : E0.re.natAbs < 2 ^ startWidth := by
    dsimp [E0]
    exact lt_of_lt_of_le hErootInt (mordellTwoPow_mono hAeven)
  have hE0Im : E0.im.natAbs < 2 ^ startWidth := by
    simp [E0, startWidth]
  have hO0Re : O0.re.natAbs < 2 ^ startWidth := by
    dsimp [O0]
    have h := lt_of_lt_of_le hOrootInt (mordellTwoPow_mono hAodd)
    simpa [oWord] using h
  have hO0Im : O0.im.natAbs < 2 ^ startWidth := by
    dsimp [O0]
    have h := lt_of_lt_of_le hOrootInt (mordellTwoPow_mono hAodd)
    simpa [oWord] using h
  have hEvenFactor : ∀ j < K,
      (chE j).re.natAbs < 2 ^ ratioWidth ∧
      (chE j).im.natAbs < 2 ^ ratioWidth := by
    intro j hj
    simpa [chE] using
      (mordellEntireEvenRatio_fits j wFx wWidth ratioWidth hw hWle)
  have hOddFactor : ∀ j < K,
      (chO j).re.natAbs < 2 ^ ratioWidth ∧
      (chO j).im.natAbs < 2 ^ ratioWidth := by
    intro j hj
    simpa [chO] using
      (mordellEntireOddRatio_fits j wFx wWidth ratioWidth hw hB)
  have hchainE := mordellGFxChain_rawWorkspace_fits p chE E0
    startWidth ratioWidth K hE0Re hE0Im hEvenFactor
  have hchainO := mordellGFxChain_rawWorkspace_fits p chO O0
    startWidth ratioWidth K hO0Re hO0Im hOddFactor
  have hroundE := mordellGFxChain_roundingTemporaries_fits p chE E0
    startWidth ratioWidth K hE0Re hE0Im hEvenFactor
  have hroundO := mordellGFxChain_roundingTemporaries_fits p chO O0
    startWidth ratioWidth K hO0Re hO0Im hOddFactor
  have hterms : ∀ k < K,
      (GFx.add
        (GFx.chainFx p chE E0 k)
        (GFx.chainFx p chO O0 k)).re.natAbs < 2 ^ termWidth ∧
      (GFx.add
        (GFx.chainFx p chE E0 k)
        (GFx.chainFx p chO O0 k)).im.natAbs < 2 ^ termWidth := by
    intro k hk
    have he := hchainE.1 k (Nat.le_of_lt hk)
    have ho := hchainO.1 k (Nat.le_of_lt hk)
    have hre := mordellNatAddSameBudget_fits
      (GFx.chainFx p chE E0 k).re.natAbs
      (GFx.chainFx p chO O0 k).re.natAbs chainWidth he.1 ho.1
    have him := mordellNatAddSameBudget_fits
      (GFx.chainFx p chE E0 k).im.natAbs
      (GFx.chainFx p chO O0 k).im.natAbs chainWidth he.2 ho.2
    constructor
    · exact (mordellIntNatAbs_add_le _ _).trans_lt
        (by simpa [termWidth] using hre)
    · exact (mordellIntNatAbs_add_le _ _).trans_lt
        (by simpa [termWidth] using him)
  have hprefix : ∀ k ≤ K,
      (GFx.sumFx
        (fun k => GFx.add
          (GFx.chainFx p chE E0 k)
          (GFx.chainFx p chO O0 k)) k).re.natAbs < 2 ^ sumWidth ∧
      (GFx.sumFx
        (fun k => GFx.add
          (GFx.chainFx p chE E0 k)
          (GFx.chainFx p chO O0 k)) k).im.natAbs < 2 ^ sumWidth := by
    intro k hk
    have h := mordellGFxSumFx_prefix_fits
      (fun k => GFx.add
        (GFx.chainFx p chE E0 k)
        (GFx.chainFx p chO O0 k))
      k K termWidth hk hterms
    simpa [sumWidth] using h
  refine ⟨hchainE, hroundE, hchainO, hroundO, ?_, ?_, ?_, hterms, hprefix⟩
  · intro j hj
    exact mordellEntireEvenRatio_rawWorkspace_fits j K wFx wWidth hj hw
  · intro j hj
    exact mordellEntireOddRatio_rawWorkspace_fits j K wFx wWidth hj hw
  · intro j hj
    exact mordellEntireRatioDoubleIndex_fits j K hj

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
