module

public import DirichletDivisor.FrequencyLocalized.MordellHalflinePrimitiveParameterEnvelope

@[expose] public section

set_option linter.style.whitespace false

/-!
# Linear-in-cutoff bound for the complete low-mode E workspace

The E core is made of rounded-product chains. A chain of length n grows
from an initial coordinate width A by exactly n*(F+1), where F is the
uniform factor width. This module isolates all non-iterative operands in
one base width B and proves that the complete E workspace is bounded by
(Kcut+8)*(B+1), where Kcut=32*N+16+m is the selector-failure cutoff.

This is an intermediate asymptotic bridge: the number of rounded-product
steps is now a separate linear factor. The remaining operand-width problem
is to simplify B in the chosen low-mode parameter regime.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Elementary workspace inequalities -/

/-- A rounded-product chain with initial and factor widths at most B has
coordinate width at most (n+1)*(B+1). -/
theorem mordellGFxChainBitBudget_le_linear
    {A F B n : ℕ} (hA : A ≤ B) (hF : F ≤ B) :
    mordellGFxChainBitBudget A F n ≤ (n + 1) * (B + 1) := by
  unfold mordellGFxChainBitBudget
  calc
    A + n * (F + 1) ≤ B + n * (B + 1) :=
      Nat.add_le_add hA
        (Nat.mul_le_mul_left n (Nat.add_le_add_right hF 1))
    _ ≤ (B + 1) + n * (B + 1) :=
      Nat.add_le_add_right (Nat.le_succ B) _
    _ = (n + 1) * (B + 1) := by ring

/-- A raw rounded Gaussian multiplication needs at most A+F+B+3 bits
when the two precision-dependent dyadic words have widths at most B. -/
theorem mordellGFxMulRWorkspaceBitBudget_le_linear
    (p A F B : ℕ)
    (hpow : mordellIntBitWidth (2 ^ p : ℤ) ≤ B)
    (hpowSucc : mordellIntBitWidth (2 ^ (p + 1) : ℤ) ≤ B) :
    mordellGFxMulRWorkspaceBitBudget p A F ≤ A + F + B + 3 := by
  unfold mordellGFxMulRWorkspaceBitBudget
  calc
    _ ≤ (A + F + B + 2) + 1 := by
      exact Nat.add_le_add_right
        (max_le (max_le (by omega) (hpow.trans (by omega)))
          (hpowSucc.trans (by omega))) 1
    _ = A + F + B + 3 := by omega

/-- Rounded division of A-bit and B-bounded operands fits in 2(B+1)
bits. -/
theorem mordellRdivGWorkspaceBitBudget_le_linear
    {A D B : ℕ} (hA : A ≤ B) (hD : D ≤ B) :
    mordellRdivGWorkspaceBitBudget A D ≤ 2 * (B + 1) := by
  unfold mordellRdivGWorkspaceBitBudget
  omega

/-- The second entire-series rounded division has a numerator one bit
wider than the common wFx operand. -/
theorem mordellRdivGWorkspaceBitBudget_succ_le_linear
    {A D B : ℕ} (hA : A ≤ B + 1) (hD : D ≤ B) :
    mordellRdivGWorkspaceBitBudget A D ≤ 3 * (B + 1) := by
  unfold mordellRdivGWorkspaceBitBudget
  omega

/-! ## One base width for all non-iterative operands -/

/-- The common operand-width envelope for the complete effective E
dispatcher. It contains both rational input workspaces, the selector and
false-branch cutoff workspaces, and every initial/factor/ratio/denominator
width that occurs before the repeated rounded-product chains. -/
def mordellHalflineEWorkspaceBaseOperandBitBudget
    (p P Q m N sn sd M vd : ℕ) : ℕ :=
  1 +
    mordellWatsonEInputWorkspaceBitBudget p P Q sn sd M vd +
    mordellEntireEInputWorkspaceBitBudget p P M vd sn sd +
    mordellHalflineSelectorWorkspaceParameterEnvelope N sn sd M vd +
    mordellFalseSelectorCutoffWorkspaceParameterEnvelope N sn sd vd m +
    mordellRhoNumeratorBitBudget p P (sn : ℤ) vd +
    mordellWatsonFactorBitBudget N
      (mordellRhoNumeratorBitBudget p P (sn : ℤ) vd) +
    mordellIntBitWidth (2 ^ p : ℤ) +
    mordellRatInvNumeratorBitBudget p P Q vd +
    mordellNatBitWidth N +
    mordellWFxRatNumeratorBitBudget p P M sd +
    mordellEntireStartBitBudget p M sd +
    mordellEntireRatioBitBudget p P M vd sn sd +
    mordellEntireRatioDenominatorBitBudget
      (mordellFalseSelectorEntireCutoffParameterBound N m) +
    mordellNatBitWidth
      (mordellFalseSelectorEntireCutoffParameterBound N m) +
    mordellIntBitWidth (2 ^ (p + 1) : ℤ)

/-- The base operand envelope is positive. -/
theorem mordellHalflineEWorkspaceBaseOperandBitBudget_pos
    (p P Q m N sn sd M vd : ℕ) :
    1 ≤ mordellHalflineEWorkspaceBaseOperandBitBudget
      p P Q m N sn sd M vd := by
  unfold mordellHalflineEWorkspaceBaseOperandBitBudget
  omega

/-! ## Linear bound for the Watson core -/

/-- The complete Watson core workspace is bounded by a linear function
of its N rounded-product steps, with the common base operand width. -/
theorem mordellWatsonCoreWorkspaceBitBudget_le_linear
    (p P Q m N sn sd M vd : ℕ) :
    mordellWatsonCoreWorkspaceBitBudget p P Q N sn sd M vd ≤
      (N + 7) *
        (mordellHalflineEWorkspaceBaseOperandBitBudget
          p P Q m N sn sd M vd + 1) := by
  let B := mordellHalflineEWorkspaceBaseOperandBitBudget
    p P Q m N sn sd M vd
  let X := B + 1
  let rhoWidth := mordellRhoNumeratorBitBudget p P (sn : ℤ) vd
  let factorWidth := mordellWatsonFactorBitBudget N rhoWidth
  let initialWidth := mordellIntBitWidth (2 ^ p : ℤ)
  let rateWidth := mordellRatInvNumeratorBitBudget p P Q vd
  let chainWidth := mordellGFxChainBitBudget initialWidth factorWidth N
  let sumWidth := mordellWatsonSumBitBudget p N rhoWidth
  have hB : 1 ≤ B := by
    dsimp [B, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hX : 1 ≤ X := by dsimp [X]; omega
  have hBX : B ≤ X := by dsimp [X]; omega
  have hRho : rhoWidth ≤ B := by
    dsimp [B, rhoWidth, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hFactor : factorWidth ≤ B := by
    dsimp [B, factorWidth, rhoWidth,
      mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hInitial : initialWidth ≤ B := by
    dsimp [B, initialWidth, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hRate : rateWidth ≤ B := by
    dsimp [B, rateWidth, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hNwidth : mordellNatBitWidth N ≤ B := by
    dsimp [B, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hPow : mordellIntBitWidth (2 ^ p : ℤ) ≤ B := by
    exact hInitial
  have hPowSucc : mordellIntBitWidth (2 ^ (p + 1) : ℤ) ≤ B := by
    dsimp [B, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hChain : chainWidth ≤ (N + 1) * X := by
    have h := mordellGFxChainBitBudget_le_linear (n := N) hInitial hFactor
    exact h
  have hSum :
      mordellWatsonSumBitBudget p N rhoWidth ≤ (N + 2) * X := by
    have htmp : chainWidth + mordellNatBitWidth N ≤ (N + 2) * X := by
      calc
        _ ≤ (N + 1) * X + B :=
          Nat.add_le_add hChain hNwidth
        _ ≤ (N + 1) * X + X :=
          Nat.add_le_add_left hBX _
        _ = (N + 2) * X := by ring
    simpa [mordellWatsonSumBitBudget, mordellWatsonPowerBitBudget,
      initialWidth, factorWidth, rhoWidth] using htmp
  have hChainMul :
      mordellGFxMulRWorkspaceBitBudget p chainWidth factorWidth ≤
        (N + 6) * X := by
    have hraw :=
      mordellGFxMulRWorkspaceBitBudget_le_linear
        p chainWidth factorWidth B hPow hPowSucc
    have htail : factorWidth + B + 3 ≤ 4 * X := by
      dsimp [X]
      omega
    calc
      _ ≤ chainWidth + factorWidth + B + 3 := hraw
      _ ≤ (N + 1) * X + 4 * X := by omega
      _ ≤ (N + 6) * X := by
        have hmul : (N + 1) * X + 4 * X = (N + 5) * X := by ring
        rw [hmul]
        exact Nat.mul_le_mul_right X (by omega)
  have hFinalMul :
      mordellGFxMulRWorkspaceBitBudget p rateWidth sumWidth ≤
        (N + 6) * X := by
    have hraw :=
      mordellGFxMulRWorkspaceBitBudget_le_linear
        p rateWidth sumWidth B hPow hPowSucc
    have htail : rateWidth + B + 3 ≤ 4 * X := by
      dsimp [X]
      omega
    calc
      _ ≤ rateWidth + sumWidth + B + 3 := hraw
      _ ≤ sumWidth + 4 * X := by omega
      _ ≤ (N + 2) * X + 4 * X :=
        Nat.add_le_add_right hSum _
      _ = (N + 6) * X := by ring
  have hBase :
      B ≤ (N + 6) * X := by
    calc
      B ≤ X := hBX
      _ = 1 * X := by simp
      _ ≤ (N + 6) * X :=
        Nat.mul_le_mul_right X (by omega)
  have hSumCore : sumWidth ≤ (N + 6) * X :=
    le_trans hSum (Nat.mul_le_mul_right X (by omega))
  have h6 : (N + 6) * X ≤ (N + 7) * X := Nat.mul_le_mul_right X (by omega)
  have hBase7 : B ≤ (N + 7) * X := hBase.trans h6
  unfold mordellWatsonCoreWorkspaceBitBudget
  exact max_le (hChainMul.trans h6)
    (max_le (hFinalMul.trans h6)
      (max_le (hSumCore.trans h6)
        (max_le (hFactor.trans hBase7)
          (max_le (hRho.trans hBase7)
            (max_le (hRate.trans hBase7) (hInitial.trans hBase7))))))

/-! ## Linear bound for the entire-series core -/

/-- The entire-series core has Kcut rounded-product steps. Its raw
multiplication, division, addition, and accumulation workspaces are
bounded by a linear function of Kcut times the same base width. -/
theorem mordellEntireCoreWorkspaceBitBudget_le_linear
    (p P Q m N K M vd sn sd : ℕ)
    (hK : K ≤ mordellFalseSelectorEntireCutoffParameterBound N m) :
    mordellEntireCoreWorkspaceBitBudget p P K M vd sn sd ≤
      (K + 7) *
        (mordellHalflineEWorkspaceBaseOperandBitBudget
          p P Q m N sn sd M vd + 1) := by
  let B := mordellHalflineEWorkspaceBaseOperandBitBudget
    p P Q m N sn sd M vd
  let X := B + 1
  let wWidth := mordellWFxRatNumeratorBitBudget p P M sd
  let startWidth := mordellEntireStartBitBudget p M sd
  let ratioWidth := mordellEntireRatioBitBudget p P M vd sn sd
  let chainWidth := mordellEntireChainBitBudget p P M vd sn sd K
  let termWidth := chainWidth + 1
  let sumWidth := termWidth + mordellNatBitWidth K
  let denominatorWidth := mordellEntireRatioDenominatorBitBudget K
  have hB : 1 ≤ B := by
    dsimp [B, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hX : 1 ≤ X := by dsimp [X]; omega
  have hBX : B ≤ X := by dsimp [X]; omega
  have hW : wWidth ≤ B := by
    dsimp [B, wWidth, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hStart : startWidth ≤ B := by
    dsimp [B, startWidth, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hRatio : ratioWidth ≤ B := by
    dsimp [B, ratioWidth, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hDenCap :
      mordellEntireRatioDenominatorBitBudget K ≤
        mordellEntireRatioDenominatorBitBudget
          (mordellFalseSelectorEntireCutoffParameterBound N m) :=
    mordellEntireRatioDenominatorBitBudget_mono hK
  have hDenCap' :
      mordellEntireRatioDenominatorBitBudget
        (mordellFalseSelectorEntireCutoffParameterBound N m) ≤ B := by
    dsimp [B, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hDen : denominatorWidth ≤ B := by
    exact le_trans hDenCap (by simpa [denominatorWidth] using hDenCap')
  have hKwidth :
      mordellNatBitWidth K ≤ B := by
    exact le_trans (mordellNatBitWidth_monotone hK) (by
      dsimp [B, mordellHalflineEWorkspaceBaseOperandBitBudget]
      omega)
  have hPow : mordellIntBitWidth (2 ^ p : ℤ) ≤ B := by
    dsimp [B, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hPowSucc : mordellIntBitWidth (2 ^ (p + 1) : ℤ) ≤ B := by
    dsimp [B, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hChain : chainWidth ≤ (K + 1) * X := by
    have h := mordellGFxChainBitBudget_le_linear (n := K) hStart hRatio
    exact h
  have hTerm : termWidth ≤ (K + 2) * X := by
    have htmp : chainWidth + 1 ≤ (K + 2) * X := by
      calc
        _ ≤ (K + 1) * X + X :=
          Nat.add_le_add hChain (by dsimp [X]; omega)
        _ = (K + 2) * X := by ring
    exact htmp
  have hSum : sumWidth ≤ (K + 3) * X := by
    have htmp :
        termWidth + mordellNatBitWidth K ≤ (K + 3) * X := by
      calc
        _ ≤ (K + 2) * X + X :=
          Nat.add_le_add hTerm (le_trans hKwidth hBX)
        _ = (K + 3) * X := by ring
    exact htmp
  have hMul :
      mordellGFxMulRWorkspaceBitBudget p chainWidth ratioWidth ≤
        (K + 6) * X := by
    have hraw :=
      mordellGFxMulRWorkspaceBitBudget_le_linear
        p chainWidth ratioWidth B hPow hPowSucc
    have htail : ratioWidth + B + 3 ≤ 4 * X := by
      dsimp [X]
      omega
    calc
      _ ≤ chainWidth + ratioWidth + B + 3 := hraw
      _ ≤ (K + 1) * X + 4 * X := by omega
      _ = (K + 5) * X := by ring
      _ ≤ (K + 6) * X :=
        Nat.mul_le_mul_right X (by omega)
  have hDiv1 :
      mordellRdivGWorkspaceBitBudget wWidth denominatorWidth ≤
        2 * X := by
    exact mordellRdivGWorkspaceBitBudget_le_linear
      hW hDen
  have hDiv2 :
      mordellRdivGWorkspaceBitBudget (wWidth + 1) denominatorWidth ≤
        3 * X := by
    have hW' : wWidth + 1 ≤ B + 1 := Nat.add_le_add_right hW 1
    exact mordellRdivGWorkspaceBitBudget_succ_le_linear hW' hDen
  have hBase : B ≤ (K + 7) * X := by
    calc
      B ≤ X := hBX
      _ = 1 * X := by simp
      _ ≤ (K + 7) * X :=
        Nat.mul_le_mul_right X (by omega)
  have hTermCore : termWidth ≤ (K + 7) * X :=
    le_trans hTerm (Nat.mul_le_mul_right X (by omega))
  have hSumCore : sumWidth ≤ (K + 7) * X :=
    le_trans hSum (Nat.mul_le_mul_right X (by omega))
  have hDiv1Core : 2 * X ≤ (K + 7) * X :=
    Nat.mul_le_mul_right X (by omega)
  have hDiv2Core : 3 * X ≤ (K + 7) * X :=
    Nat.mul_le_mul_right X (by omega)
  have hMulCore : (K + 6) * X ≤ (K + 7) * X :=
    Nat.mul_le_mul_right X (by omega)
  unfold mordellEntireCoreWorkspaceBitBudget
  exact max_le (hMul.trans hMulCore)
    (max_le (hDiv1.trans hDiv1Core)
      (max_le (hDiv2.trans hDiv2Core)
        (max_le hTermCore
          (max_le hSumCore
            (max_le (hRatio.trans hBase)
              (max_le (hStart.trans hBase) (hDen.trans hBase)))))))

/-! ## Linear bound for the complete dispatcher workspace -/

/-- The complete E workspace is bounded by the fallback cutoff length
times one common base operand width. This is the structural step needed
before simplifying the base bit widths in the concrete low-mode schedule. -/
theorem mordellHalflineEFullWorkspaceParameterEnvelope_le_linear
    (p P Q m N sn sd M vd : ℕ) :
    mordellHalflineEFullWorkspaceParameterEnvelope
      p P Q m N sn sd M vd ≤
    (mordellFalseSelectorEntireCutoffParameterBound N m + 8) *
      (mordellHalflineEWorkspaceBaseOperandBitBudget
        p P Q m N sn sd M vd + 1) := by
  let K := mordellFalseSelectorEntireCutoffParameterBound N m
  let B := mordellHalflineEWorkspaceBaseOperandBitBudget
    p P Q m N sn sd M vd
  let X := B + 1
  have hK : N ≤ K := by
    dsimp [K, mordellFalseSelectorEntireCutoffParameterBound]
    omega
  have hB : 1 ≤ B := by
    dsimp [B, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hX : 1 ≤ X := by dsimp [X]; omega
  have hBase : B ≤ (K + 8) * X := by
    calc
      B ≤ X := by dsimp [X]; omega
      _ = 1 * X := by simp
      _ ≤ (K + 8) * X :=
        Nat.mul_le_mul_right X (by omega)
  have hWatson :=
    mordellWatsonCoreWorkspaceBitBudget_le_linear
      p P Q m N sn sd M vd
  have hWatson' :
      mordellWatsonCoreWorkspaceBitBudget p P Q N sn sd M vd ≤
        (K + 8) * X := by
    have h := Nat.mul_le_mul_right X (by omega : N + 7 ≤ K + 8)
    simpa [B, X, mordellHalflineEWorkspaceBaseOperandBitBudget, K] using
      le_trans hWatson h
  have hEntire :=
    mordellEntireCoreWorkspaceBitBudget_le_linear
      p P Q m N K M vd sn sd (by exact le_rfl)
  have hEntire' :
      mordellEntireCoreWorkspaceBitBudget p P K M vd sn sd ≤
        (K + 8) * X := by
    have h := Nat.mul_le_mul_right X (by omega : K + 7 ≤ K + 8)
    simpa [B, X, K, mordellHalflineEWorkspaceBaseOperandBitBudget] using
      le_trans hEntire h
  have hInputWatson :
      mordellWatsonEInputWorkspaceBitBudget p P Q sn sd M vd ≤ B := by
    dsimp [B, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hInputEntire :
      mordellEntireEInputWorkspaceBitBudget p P M vd sn sd ≤ B := by
    dsimp [B, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hSelector :
      mordellHalflineSelectorWorkspaceParameterEnvelope
        N sn sd M vd ≤ B := by
    dsimp [B, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hCutoff :
      mordellFalseSelectorCutoffWorkspaceParameterEnvelope
        N sn sd vd m ≤ B := by
    dsimp [B, mordellHalflineEWorkspaceBaseOperandBitBudget]
    omega
  have hCore :
      mordellHalflineECoreAndInputWorkspaceParameterEnvelope
        p P Q m N sn sd M vd ≤ (K + 8) * X := by
    unfold mordellHalflineECoreAndInputWorkspaceParameterEnvelope
    exact max_le (max_le hWatson' hEntire')
      (max_le (le_trans hInputWatson hBase)
        (le_trans hInputEntire hBase))
  have hSelector' : mordellHalflineSelectorWorkspaceParameterEnvelope
      N sn sd M vd ≤ (K + 8) * X :=
    le_trans hSelector hBase
  have hCutoff' : mordellFalseSelectorCutoffWorkspaceParameterEnvelope
      N sn sd vd m ≤ (K + 8) * X :=
    le_trans hCutoff hBase
  unfold mordellHalflineEFullWorkspaceParameterEnvelope
  exact max_le hCore (max_le hSelector' hCutoff')

/-! ## Substitute the linear workspace into the schoolbook bit cost -/

/-- The full half-line/remainder schoolbook cost with the E workspace
replaced by the explicit linear-in-cutoff operand envelope. -/
theorem mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_linearWorkspace
    (Cword p P Q m N sn sd : ℕ) (hsd : 0 < sd)
    (un : ℤ) (ud K : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
      Cword p P Q m N sn sd un ud K vn vd Jr ≤
      (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2 *
        (mordellHalflineEWorkspaceBaseOperandBitBudget
          p P Q m N sn sd
          (mordellHalflineShiftNumeratorParameterBound un ud K)
          (2 * ud) + 1) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
  have hbase :=
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_30000_parameterSquare
      Cword p P Q m N sn sd hsd un ud K vn vd Jr
  have hW :=
    mordellHalflineEFullWorkspaceParameterEnvelope_le_linear
      p P Q m N sn sd
      (mordellHalflineShiftNumeratorParameterBound un ud K)
      (2 * ud)
  have hWsq :
      (mordellHalflineEFullWorkspaceParameterEnvelope
        p P Q m N sn sd
        (mordellHalflineShiftNumeratorParameterBound un ud K)
        (2 * ud)) ^ 2 ≤
      ((mordellFalseSelectorEntireCutoffParameterBound N m + 8) *
        (mordellHalflineEWorkspaceBaseOperandBitBudget
          p P Q m N sn sd
          (mordellHalflineShiftNumeratorParameterBound un ud K)
          (2 * ud) + 1)) ^ 2 :=
    Nat.pow_le_pow_left hW 2
  have hE :
      (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellHalflineEFullWorkspaceParameterEnvelope
          p P Q m N sn sd
          (mordellHalflineShiftNumeratorParameterBound un ud K)
          (2 * ud)) ^ 2 ≤
      (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2 *
        (mordellHalflineEWorkspaceBaseOperandBitBudget
          p P Q m N sn sd
          (mordellHalflineShiftNumeratorParameterBound un ud K)
          (2 * ud) + 1) ^ 2 := by
    calc
      _ = ((2 * K) * 30000 *
          mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
          Cword) *
          (mordellHalflineEFullWorkspaceParameterEnvelope
            p P Q m N sn sd
            (mordellHalflineShiftNumeratorParameterBound un ud K)
            (2 * ud)) ^ 2 := by ring
      _ ≤ ((2 * K) * 30000 *
          mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
          Cword) *
          ((mordellFalseSelectorEntireCutoffParameterBound N m + 8) *
            (mordellHalflineEWorkspaceBaseOperandBitBudget
              p P Q m N sn sd
              (mordellHalflineShiftNumeratorParameterBound un ud K)
              (2 * ud) + 1)) ^ 2 :=
        Nat.mul_le_mul_left
          ((2 * K) * 30000 *
            mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 * Cword)
          hWsq
      _ = _ := by ring
  unfold mordellHalfAndRemainderLiteralUniformSchoolbookBitCost at hbase ⊢
  calc
    _ ≤
        (2 * K) * 30000 *
          mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
          Cword *
          (mordellHalflineEFullWorkspaceParameterEnvelope
            p P Q m N sn sd
            (mordellHalflineShiftNumeratorParameterBound un ud K)
            (2 * ud)) ^ 2 +
        mordellRemainderPolynomialOperationEnvelope p P Q Jr *
          Cword *
          (mordellRemainderFullWorkspaceBitBudget
            p P Q sn sd vn vd Jr) ^ 2 := hbase
    _ ≤
        (2 * K) * 30000 *
          mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
          Cword *
          (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2 *
          (mordellHalflineEWorkspaceBaseOperandBitBudget
            p P Q m N sn sd
            (mordellHalflineShiftNumeratorParameterBound un ud K)
            (2 * ud) + 1) ^ 2 +
        mordellRemainderPolynomialOperationEnvelope p P Q Jr *
          Cword *
          (mordellRemainderFullWorkspaceBitBudget
            p P Q sn sd vn vd Jr) ^ 2 :=
      Nat.add_le_add hE le_rfl

end ThreeTen
end DirichletDivisor
