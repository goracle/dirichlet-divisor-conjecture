module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineBranchCutoffBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# Parameter-only envelope for the complete effective E workspace

The shifted half-line samples have numerators v≤M. This module propagates
that one bound through the literal Watson and entire-series constructor
workspaces and through the complete E cores.

For the entire-series branch, failure of the Watson selector forces its
truncation index below 32*N+16+m. The two branches are max-combined, so no
assumption is made that all samples choose the same branch. The raw
selector/cutoff arithmetic workspace remains covered by the conservative
parameter envelope from the preceding module.

The resulting envelope is an explicit expression in the outer low-mode
parameters. It replaces the remaining finite maximum of E workspaces over
all possible shifted numerators.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Monotonicity lemmas for the primitive workspace expressions -/

/-- Binary width of a natural cast to integers is monotone. -/
theorem mordellIntBitWidth_natCast_monotone
    {a b : ℕ} (hab : a ≤ b) :
    mordellIntBitWidth (a : ℤ) ≤ mordellIntBitWidth (b : ℤ) := by
  unfold mordellIntBitWidth
  simpa only [Int.natAbs_natCast] using mordellNatBitWidth_monotone hab

/-- The raw rounded-division workspace is monotone in both operand widths. -/
theorem mordellRdivGWorkspaceBitBudget_mono
    {A A' B B' : ℕ} (hA : A ≤ A') (hB : B ≤ B') :
    mordellRdivGWorkspaceBitBudget A B ≤
      mordellRdivGWorkspaceBitBudget A' B' := by
  unfold mordellRdivGWorkspaceBitBudget
  apply Nat.add_le_add_right
  exact max_le_max (Nat.add_le_add_right hA 1) hB

/-- The raw rounded Gaussian multiplication workspace is monotone in
both input coordinate widths. -/
theorem mordellGFxMulRWorkspaceBitBudget_mono
    (p : ℕ) {A A' B B' : ℕ}
    (hA : A ≤ A') (hB : B ≤ B') :
    mordellGFxMulRWorkspaceBitBudget p A B ≤
      mordellGFxMulRWorkspaceBitBudget p A' B' := by
  unfold mordellGFxMulRWorkspaceBitBudget
  apply Nat.add_le_add_right
  exact max_le_max
    (max_le_max (by omega) le_rfl) le_rfl

/-- The generic rounded-product chain width is monotone in its initial
width, factor width, and number of factors. -/
theorem mordellGFxChainBitBudget_mono
    {A A' B B' n n' : ℕ}
    (hA : A ≤ A') (hB : B ≤ B') (hn : n ≤ n') :
    mordellGFxChainBitBudget A B n ≤
      mordellGFxChainBitBudget A' B' n' := by
  unfold mordellGFxChainBitBudget
  have hB' : B + 1 ≤ B' + 1 := by omega
  have hprod := Nat.mul_le_mul hn hB'
  omega

/-- The integer square-root raw workspace is monotone in its radicand
(the denominator and precision remain fixed). -/
theorem mordellSqrtRatFxWorkspaceBitBudget_mono
    (p : ℕ) {n n' d : ℕ} (hn : n ≤ n') :
    mordellSqrtRatFxWorkspaceBitBudget p n d ≤
      mordellSqrtRatFxWorkspaceBitBudget p n' d := by
  unfold mordellSqrtRatFxWorkspaceBitBudget
  apply max_le_max
  · exact le_rfl
  · apply max_le_max
    · unfold mordellNatMulBitBudget
      exact Nat.add_le_add_right (mordellNatBitWidth_monotone hn) _
    · exact le_rfl

/-- The raw square-root output-width budget is monotone in its radicand. -/
theorem mordellSqrtRatFxBitBudget_mono
    (p : ℕ) {n n' : ℕ} (hn : n ≤ n') :
    mordellSqrtRatFxBitBudget p n ≤
      mordellSqrtRatFxBitBudget p n' := by
  unfold mordellSqrtRatFxBitBudget mordellNatMulBitBudget
  exact Nat.add_le_add_right (mordellNatBitWidth_monotone hn) _

/-- The Machin/pi rational numerator workspace is monotone in vn. -/
theorem mordellWFxRatNumeratorBitBudget_mono
    (p P : ℕ) {vn vn' sd : ℕ} (hvn : vn ≤ vn') :
    mordellWFxRatNumeratorBitBudget p P vn sd ≤
      mordellWFxRatNumeratorBitBudget p P vn' sd := by
  have hv := mordellIntBitWidth_natCast_monotone hvn
  unfold mordellWFxRatNumeratorBitBudget
  omega

/-! ## Entire-series rational input and initial-word workspaces -/

/-- The initial square-root workspace for entireFx is monotone in vn. -/
theorem mordellEntireEInitialWorkspaceBitBudget_mono
    (p vd sd : ℕ) {vn vn' sn : ℕ} (hvn : vn ≤ vn') :
    mordellEntireEInitialWorkspaceBitBudget p vn vd sn sd ≤
      mordellEntireEInitialWorkspaceBitBudget p vn' vd sn sd := by
  have hlin : vn * sd ≤ vn' * sd := Nat.mul_le_mul_right sd hvn
  have hsquare : (vn * sd) ^ 2 ≤ (vn' * sd) ^ 2 := Nat.pow_le_pow_left hlin 2
  have hroot :=
    mordellSqrtRatFxWorkspaceBitBudget_mono p (d := 2 * (vd * sn) ^ 2) hsquare
  have hlinear := mordellNatBitWidth_monotone hlin
  unfold mordellEntireEInitialWorkspaceBitBudget
  exact max_le_max le_rfl
    (max_le_max hroot
      (max_le_max hlinear (max_le_max le_rfl le_rfl)))

/-- The entire-series rational input workspace is monotone in vn. -/
theorem mordellEntireEInputWorkspaceBitBudget_mono
    (p P : ℕ) {vn vn' vd sn sd : ℕ} (hvn : vn ≤ vn') :
    mordellEntireEInputWorkspaceBitBudget p P vn vd sn sd ≤
      mordellEntireEInputWorkspaceBitBudget p P vn' vd sn sd := by
  have hw : mordellWFxRatNumeratorBitBudget p P vn sd ≤
      mordellWFxRatNumeratorBitBudget p P vn' sd :=
    mordellWFxRatNumeratorBitBudget_mono p P hvn
  have hdiv := mordellRdivGWorkspaceBitBudget_mono hw
    (le_refl (mordellWFxRatDenominatorBitBudget P vd sn))
  have hinit :=
    mordellEntireEInitialWorkspaceBitBudget_mono p vd sd (sn := sn) hvn
  unfold mordellEntireEInputWorkspaceBitBudget
  exact max_le_max le_rfl (max_le_max hdiv hinit)

/-! ## Entire-series core workspace and its cutoff parameter -/

/-- The entire-series initial coordinate width is monotone in vn. -/
theorem mordellEntireStartBitBudget_mono
    (p sd : ℕ) {vn vn' : ℕ} (hvn : vn ≤ vn') :
    mordellEntireStartBitBudget p vn sd ≤
      mordellEntireStartBitBudget p vn' sd := by
  have hlin : vn * sd ≤ vn' * sd := Nat.mul_le_mul_right sd hvn
  have hsquare : (vn * sd) ^ 2 ≤ (vn' * sd) ^ 2 := Nat.pow_le_pow_left hlin 2
  unfold mordellEntireStartBitBudget
  exact max_le_max le_rfl
    (mordellSqrtRatFxBitBudget_mono p hsquare)

/-- The entire-series ratio coordinate width is monotone in vn. -/
theorem mordellEntireRatioBitBudget_mono
    (p P vd sn sd : ℕ) {vn vn' : ℕ} (hvn : vn ≤ vn') :
    mordellEntireRatioBitBudget p P vn vd sn sd ≤
      mordellEntireRatioBitBudget p P vn' vd sn sd := by
  unfold mordellEntireRatioBitBudget
  exact Nat.add_le_add_right
    (mordellWFxRatNumeratorBitBudget_mono p P (sd := sd) hvn) _

/-- The entire-series ratio denominator workspace is monotone in K. -/
theorem mordellEntireRatioDenominatorBitBudget_mono
    {K K' : ℕ} (hK : K ≤ K') :
    mordellEntireRatioDenominatorBitBudget K ≤
      mordellEntireRatioDenominatorBitBudget K' := by
  unfold mordellEntireRatioDenominatorBitBudget
  apply mordellNatBitWidth_monotone
  omega

/-- The entire-series rounded-product chain workspace is monotone in
both its numerator parameter and truncation index. -/
theorem mordellEntireChainBitBudget_mono
    (p P vd sn sd : ℕ) {K K' vn vn' : ℕ}
    (hK : K ≤ K') (hvn : vn ≤ vn') :
    mordellEntireChainBitBudget p P vn vd sn sd K ≤
      mordellEntireChainBitBudget p P vn' vd sn sd K' := by
  unfold mordellEntireChainBitBudget
  exact mordellGFxChainBitBudget_mono
    (mordellEntireStartBitBudget_mono p sd hvn)
    (mordellEntireRatioBitBudget_mono p P vd sn sd hvn)
    hK

/-- The full entire-series core workspace is monotone in vn and in the
truncation index K. -/
theorem mordellEntireCoreWorkspaceBitBudget_mono
    (p P vd sn sd : ℕ) {K K' vn vn' : ℕ}
    (hK : K ≤ K') (hvn : vn ≤ vn') :
    mordellEntireCoreWorkspaceBitBudget p P K vn vd sn sd ≤
      mordellEntireCoreWorkspaceBitBudget p P K' vn' vd sn sd := by
  have hw : mordellWFxRatNumeratorBitBudget p P vn sd ≤
      mordellWFxRatNumeratorBitBudget p P vn' sd :=
    mordellWFxRatNumeratorBitBudget_mono p P hvn
  have hstart := mordellEntireStartBitBudget_mono p sd hvn
  have hratio := mordellEntireRatioBitBudget_mono p P vd sn sd hvn
  have hchain := mordellEntireChainBitBudget_mono
    p P vd sn sd hK hvn
  have hterm : mordellEntireChainBitBudget p P vn vd sn sd K + 1 ≤
      mordellEntireChainBitBudget p P vn' vd sn sd K' + 1 := by
    omega
  have hsum :
      mordellEntireChainBitBudget p P vn vd sn sd K + 1 +
        mordellNatBitWidth K ≤
      mordellEntireChainBitBudget p P vn' vd sn sd K' + 1 +
        mordellNatBitWidth K' := by
    exact Nat.add_le_add hterm
      (mordellNatBitWidth_monotone hK)
  have hden := mordellEntireRatioDenominatorBitBudget_mono hK
  have hdiv1 := mordellRdivGWorkspaceBitBudget_mono hw hden
  have hdiv2 := mordellRdivGWorkspaceBitBudget_mono
    (Nat.add_le_add_right hw 1) hden
  have hmul := mordellGFxMulRWorkspaceBitBudget_mono p hchain hratio
  unfold mordellEntireCoreWorkspaceBitBudget
  dsimp only
  exact max_le_max hmul
    (max_le_max hdiv1
      (max_le_max hdiv2
        (max_le_max hterm
          (max_le_max hsum
            (max_le_max hratio (max_le_max hstart hden))))))

/-! ## Watson input workspace: only rounded-division denominators vary -/

/-- The rhoRe denominator workspace is monotone in the rational numerator
vn. -/
theorem mordellRhoDenominatorBitBudget_mono
    (P sd : ℕ) {vn vn' : ℕ} (hvn : vn ≤ vn') :
    mordellRhoDenominatorBitBudget P sd (vn : ℤ) ≤
      mordellRhoDenominatorBitBudget P sd (vn' : ℤ) := by
  have hv := mordellIntBitWidth_natCast_monotone hvn
  unfold mordellRhoDenominatorBitBudget
  omega

/-- The reciprocal-rate denominator workspace is monotone in vn. -/
theorem mordellRatInvDenominatorBitBudget_mono
    (P Q : ℕ) {vn vn' : ℕ} (hvn : vn ≤ vn') :
    mordellRatInvDenominatorBitBudget P Q (vn : ℤ) ≤
      mordellRatInvDenominatorBitBudget P Q (vn' : ℤ) := by
  have hv := mordellIntBitWidth_natCast_monotone hvn
  unfold mordellRatInvDenominatorBitBudget
  omega

/-- The Watson input constructor workspace is monotone in vn. -/
theorem mordellWatsonEInputWorkspaceBitBudget_mono
    (p P Q sn sd vd : ℕ) {vn vn' : ℕ} (hvn : vn ≤ vn') :
    mordellWatsonEInputWorkspaceBitBudget p P Q sn sd vn vd ≤
      mordellWatsonEInputWorkspaceBitBudget p P Q sn sd vn' vd := by
  have hrho := mordellRdivGWorkspaceBitBudget_mono
    (le_refl (mordellRhoNumeratorBitBudget p P (sn : ℤ) vd))
    (mordellRhoDenominatorBitBudget_mono P sd hvn)
  have hrate := mordellRdivGWorkspaceBitBudget_mono
    (le_refl (mordellRatInvNumeratorBitBudget p P Q vd))
    (mordellRatInvDenominatorBitBudget_mono P Q hvn)
  unfold mordellWatsonEInputWorkspaceBitBudget
  exact max_le_max le_rfl
    (max_le_max hrho (max_le_max hrate le_rfl))

/-- The Watson core's explicit workspace formula is independent of vn. -/
theorem mordellWatsonCoreWorkspaceBitBudget_independent
    (p P Q N sn sd vd vn vn' : ℕ) :
    mordellWatsonCoreWorkspaceBitBudget p P Q N sn sd vn vd =
      mordellWatsonCoreWorkspaceBitBudget p P Q N sn sd vn' vd := by
  rfl

/-- The Watson core workspace at any vn is therefore bounded by the
same formula evaluated with the parameter cap M. -/
theorem mordellWatsonCoreWorkspaceBitBudget_le_parameter
    (p P Q N sn sd vd vn M : ℕ) :
    mordellWatsonCoreWorkspaceBitBudget p P Q N sn sd vn vd ≤
      mordellWatsonCoreWorkspaceBitBudget p P Q N sn sd M vd := by
  rfl

/-! ## One explicit complete E workspace envelope -/

/-- Core and rational-input workspace envelope covering both E branches.
The entire-series branch is evaluated at the selector-failure cutoff
cap 32*N+16+m and at numerator M. -/
def mordellHalflineECoreAndInputWorkspaceParameterEnvelope
    (p P Q m N sn sd M vd : ℕ) : ℕ :=
  max
    (max
      (mordellWatsonCoreWorkspaceBitBudget p P Q N sn sd M vd)
      (mordellEntireCoreWorkspaceBitBudget p P
        (mordellFalseSelectorEntireCutoffParameterBound N m)
        M vd sn sd))
    (max
      (mordellWatsonEInputWorkspaceBitBudget p P Q sn sd M vd)
      (mordellEntireEInputWorkspaceBitBudget p P M vd sn sd))

/-- Both branch-specific core workspaces are covered by the two-branch
parameter envelope. -/
theorem mordellEFxEffectiveCoreWorkspaceBitBudget_le_parameter
    (p P Q m N sn sd vn vd M : ℕ) (hvn : vn ≤ M) :
    mordellEFxEffectiveCoreWorkspaceBitBudget
      p P Q m N sn sd vn vd ≤
    max
      (mordellWatsonCoreWorkspaceBitBudget p P Q N sn sd M vd)
      (mordellEntireCoreWorkspaceBitBudget p P
        (mordellFalseSelectorEntireCutoffParameterBound N m)
        M vd sn sd) := by
  cases hsel : mordellWatsonSafeSelector N sn sd vn vd with
  | true =>
      rw [mordellEFxEffectiveCoreWorkspaceBitBudget, if_pos hsel]
      exact le_trans
        (mordellWatsonCoreWorkspaceBitBudget_le_parameter
          p P Q N sn sd vd vn M)
        (le_max_left _ _)
  | false =>
      have hcut :=
        mordellEntireCutoff_le_of_selector_false N sn sd vn vd m hsel
      have hcore := mordellEntireCoreWorkspaceBitBudget_mono
        p P vd sn sd hcut hvn
      rw [mordellEFxEffectiveCoreWorkspaceBitBudget, if_neg (by simp [hsel])]
      exact le_trans hcore (le_max_right _ _)

/-- Both branch-specific rational-input workspaces are covered by the
two-branch parameter envelope. -/
theorem mordellEFxEffectiveInputWorkspaceBitBudget_le_parameter
    (p P Q N sn sd vn vd M : ℕ) (hvn : vn ≤ M) :
    mordellEFxEffectiveInputWorkspaceBitBudget
      p P Q N sn sd vn vd ≤
    max
      (mordellWatsonEInputWorkspaceBitBudget p P Q sn sd M vd)
      (mordellEntireEInputWorkspaceBitBudget p P M vd sn sd) := by
  cases hsel : mordellWatsonSafeSelector N sn sd vn vd with
  | true =>
      rw [mordellEFxEffectiveInputWorkspaceBitBudget, if_pos hsel]
      exact le_trans
        (mordellWatsonEInputWorkspaceBitBudget_mono
          p P Q sn sd vd hvn)
        (le_max_left _ _)
  | false =>
      rw [mordellEFxEffectiveInputWorkspaceBitBudget, if_neg (by simp [hsel])]
      exact le_trans
        (mordellEntireEInputWorkspaceBitBudget_mono
          p P (vd := vd) (sn := sn) (sd := sd) hvn)
        (le_max_right _ _)

/-- The actual selected core-plus-input workspace is bounded by the
parameter-only max of both possible branches. -/
theorem mordellEFxEffectiveCoreAndInputWorkspaceBitBudget_le_parameter
    (p P Q m N sn sd vn vd M : ℕ) (hvn : vn ≤ M) :
    mordellEFxEffectiveCoreAndInputWorkspaceBitBudget
      p P Q m N sn sd vn vd ≤
    mordellHalflineECoreAndInputWorkspaceParameterEnvelope
      p P Q m N sn sd M vd := by
  have hcore := mordellEFxEffectiveCoreWorkspaceBitBudget_le_parameter
    p P Q m N sn sd vn vd M hvn
  have hinput := mordellEFxEffectiveInputWorkspaceBitBudget_le_parameter
    p P Q N sn sd vn vd M hvn
  unfold mordellEFxEffectiveCoreAndInputWorkspaceBitBudget
    mordellHalflineECoreAndInputWorkspaceParameterEnvelope
  exact max_le_max hcore hinput

/-- The full effective E workspace is bounded by a max of the
core/input envelope, selector envelope, and the branch-sensitive
false-selector cutoff envelope. The raw cutoff workspace no longer
depends on M. -/
def mordellHalflineEFullWorkspaceParameterEnvelope
    (p P Q m N sn sd M vd : ℕ) : ℕ :=
  max
    (mordellHalflineECoreAndInputWorkspaceParameterEnvelope
      p P Q m N sn sd M vd)
    (max
      (mordellHalflineSelectorWorkspaceParameterEnvelope
        N sn sd M vd)
      (mordellFalseSelectorCutoffWorkspaceParameterEnvelope
        N sn sd vd m))

/-- Pointwise full-workspace domination for every sample numerator
vn≤M. In the fallback branch, positivity of sd lets selector failure
bound every cutoff-constructor word independently of M. -/
theorem mordellEFxEffectiveFullWorkspaceBitBudget_le_parameter
    (p P Q m N sn sd vn vd M : ℕ) (hsd : 0 < sd)
    (hvn : vn ≤ M) :
    mordellEFxEffectiveFullWorkspaceBitBudget
      p P Q m N sn sd vn vd ≤
    mordellHalflineEFullWorkspaceParameterEnvelope
      p P Q m N sn sd M vd := by
  have hcore := mordellEFxEffectiveCoreAndInputWorkspaceBitBudget_le_parameter
    p P Q m N sn sd vn vd M hvn
  have hselector :=
    mordellWatsonSelectorWorkspaceBitBudget_le_parameter
      N sn sd vn M vd hvn
  cases hsel : mordellWatsonSafeSelector N sn sd vn vd with
  | true =>
      unfold mordellEFxEffectiveFullWorkspaceBitBudget
      rw [hsel]
      unfold mordellHalflineEFullWorkspaceParameterEnvelope
      exact max_le_max hcore
        (max_le_max hselector (Nat.zero_le _))
  | false =>
      have hcutoff :=
        mordellEntireCutoffWorkspaceBitBudget_le_of_selector_false
          N sn sd vn vd m hsd hsel
      unfold mordellEFxEffectiveFullWorkspaceBitBudget
      rw [hsel]
      unfold mordellHalflineEFullWorkspaceParameterEnvelope
      exact max_le_max hcore (max_le_max hselector hcutoff)

/-- The maximum complete E workspace over all numerators up to the
half-line parameter M is now bounded by one explicit parameter formula.
The positive denominator hypothesis is the one used by the analytic
half-line evaluator and is needed to exploit selector failure. -/
theorem mordellHalflineParameterEWorkspaceMax_le_explicit
    (p P Q m N sn sd : ℕ) (hsd : 0 < sd) (un : ℤ) (ud K : ℕ) :
    mordellHalflineParameterEWorkspaceMax
      p P Q m N sn sd un ud K ≤
    mordellHalflineEFullWorkspaceParameterEnvelope
      p P Q m N sn sd
      (mordellHalflineShiftNumeratorParameterBound un ud K)
      (2 * ud) := by
  apply mordellRemainderNatRangeMax_le_of_forall_le
  intro vn hvn
  simpa [mordellEFxEffectiveSampleWorkspace] using
    (mordellEFxEffectiveFullWorkspaceBitBudget_le_parameter
      p P Q m N sn sd vn (2 * ud)
      (mordellHalflineShiftNumeratorParameterBound un ud K) hsd hvn)

end ThreeTen
end DirichletDivisor
