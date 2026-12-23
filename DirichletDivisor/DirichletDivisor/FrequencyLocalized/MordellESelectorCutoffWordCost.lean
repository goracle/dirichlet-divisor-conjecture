module

public import DirichletDivisor.FrequencyLocalized.MordellEInputWorkspaceBitWidth

@[expose] public section

set_option linter.style.whitespace false

/-!
# Word costs and raw workspaces for the actual E selector and cutoff

The effective E dispatcher uses the conservative 3<pi selector in
MordellESelector, not the sharper Machin-pi rational selector. Therefore
the decision itself does not construct another piFx word.

The selector's two sides, all multiplication prefixes, the positivity
test, and the entire fallback's quotient/base/final cutoff are accounted
for here. The resulting workspace is max-combined with the already-derived
core-plus-input workspace, and the branch-dependent operation count is
converted to schoolbook bit cost using that single W.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Selector raw workspace -/

/-- A simple explicit size envelope for every natural word materialized
by mordellWatsonSafeSelector. The sum is used instead of a nested max so
each component inequality is immediate. -/
def mordellWatsonSelectorWorkspaceValue
    (N sn sd vn vd : ℕ) : ℕ :=
  4 + 3 + N + sn + sd + vn + vd +
    (4 * N) + (4 * N + 2) + vd ^ 2 +
    ((4 * N + 2) * vd ^ 2) +
    ((4 * N + 2) * vd ^ 2 * sn) +
    vn ^ 2 + 3 * vn ^ 2 + (3 * vn ^ 2 * sd)

/-- Bit workspace of the actual selector's Nat expression tree. -/
def mordellWatsonSelectorWorkspaceBitBudget
    (N sn sd vn vd : ℕ) : ℕ :=
  mordellNatBitWidth
    (mordellWatsonSelectorWorkspaceValue N sn sd vn vd)

/-- Every selector input, intermediate product, final cross-product,
and constant fits the computed selector workspace. -/
theorem mordellWatsonSafeSelectorRawWorkspace_fits
    (N sn sd vn vd : ℕ) :
    let W := mordellWatsonSelectorWorkspaceBitBudget N sn sd vn vd
    4 < 2 ^ W ∧
    3 < 2 ^ W ∧
    N < 2 ^ W ∧
    sn < 2 ^ W ∧
    sd < 2 ^ W ∧
    vn < 2 ^ W ∧
    vd < 2 ^ W ∧
    (4 * N) < 2 ^ W ∧
    (4 * N + 2) < 2 ^ W ∧
    vd ^ 2 < 2 ^ W ∧
    ((4 * N + 2) * vd ^ 2) < 2 ^ W ∧
    ((4 * N + 2) * vd ^ 2 * sn) < 2 ^ W ∧
    vn ^ 2 < 2 ^ W ∧
    (3 * vn ^ 2) < 2 ^ W ∧
    (3 * vn ^ 2 * sd) < 2 ^ W := by
  dsimp
  let V := mordellWatsonSelectorWorkspaceValue N sn sd vn vd
  let W := mordellNatBitWidth V
  have hV := mordellNatBitWidth_spec V
  have lift (x : ℕ) (hx : x ≤ V) : x < 2 ^ W :=
    lt_of_le_of_lt hx hV
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals apply lift <;> dsimp [V, mordellWatsonSelectorWorkspaceValue] <;> omega

/-! ## Entire-series integer cutoff raw workspace -/

/-- Size envelope for every integer word in
mordellEntireBaseCutoff + m. -/
def mordellEntireCutoffWorkspaceValue
    (sn sd vn vd m : ℕ) : ℕ :=
  8 + sn + sd + vn + vd + m +
    vn ^ 2 + 8 * vn ^ 2 + 8 * vn ^ 2 * sd +
    vd ^ 2 + vd ^ 2 * sn +
    ((8 * vn ^ 2 * sd) / (vd ^ 2 * sn)) +
    ((8 * vn ^ 2 * sd) / (vd ^ 2 * sn) + 1) +
    mordellEntireCutoff sn sd vn vd m

/-- Bit workspace of the literal Nat cutoff expression, including its
numerator, denominator, quotient, base cutoff, and final addition by m. -/
def mordellEntireCutoffWorkspaceBitBudget
    (sn sd vn vd m : ℕ) : ℕ :=
  mordellNatBitWidth
    (mordellEntireCutoffWorkspaceValue sn sd vn vd m)

/-- Every numerator/denominator product prefix, quotient, +1 base,
tail-margin input, and final cutoff word fits the computed workspace. -/
theorem mordellEntireCutoffRawWorkspace_fits
    (sn sd vn vd m : ℕ) :
    let W := mordellEntireCutoffWorkspaceBitBudget sn sd vn vd m
    8 < 2 ^ W ∧
    sn < 2 ^ W ∧
    sd < 2 ^ W ∧
    vn < 2 ^ W ∧
    vd < 2 ^ W ∧
    m < 2 ^ W ∧
    vn ^ 2 < 2 ^ W ∧
    (8 * vn ^ 2) < 2 ^ W ∧
    (8 * vn ^ 2 * sd) < 2 ^ W ∧
    vd ^ 2 < 2 ^ W ∧
    (vd ^ 2 * sn) < 2 ^ W ∧
    ((8 * vn ^ 2 * sd) / (vd ^ 2 * sn)) < 2 ^ W ∧
    ((8 * vn ^ 2 * sd) / (vd ^ 2 * sn) + 1) < 2 ^ W ∧
    mordellEntireCutoff sn sd vn vd m < 2 ^ W := by
  dsimp
  let V := mordellEntireCutoffWorkspaceValue sn sd vn vd m
  let W := mordellNatBitWidth V
  have hV := mordellNatBitWidth_spec V
  have lift (x : ℕ) (hx : x ≤ V) : x < 2 ^ W :=
    lt_of_le_of_lt hx hV
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals
    apply lift
    dsimp [V, mordellEntireCutoffWorkspaceValue]
    try generalize (8 * vn ^ 2 * sd) / (vd ^ 2 * sn) = q
    omega

/-! ## Literal operation counts -/

/-- The actual selector evaluates eight natural arithmetic operations:
`4*N`, `+2`, `vd^2`, two left cross-products, `vn^2`,
`3*vn^2`, and the final right product. It then performs two comparisons:
`vn>0` and the cross-product comparison. -/
def mordellWatsonSafeSelectorPrimitiveOperations : ℕ := 10

theorem mordellWatsonSafeSelectorPrimitiveOperations_eq :
    mordellWatsonSafeSelectorPrimitiveOperations = 10 := rfl

/-- The actual entire cutoff evaluates the numerator square and two
products, the denominator square and product, integer division, and the
two additions by one and by m: eight arithmetic primitives. -/
def mordellEntireCutoffPrimitiveOperations : ℕ := 8

theorem mordellEntireCutoffPrimitiveOperations_eq :
    mordellEntireCutoffPrimitiveOperations = 8 := rfl

/-- One control-flow dispatch selects the branch after evaluating the
Boolean selector. The fallback cutoff is evaluated only on the false
branch. -/
def mordellEFxEffectiveSelectorCutoffPrimitiveOperations
    (N sn sd vn vd m : ℕ) : ℕ :=
  mordellWatsonSafeSelectorPrimitiveOperations + 1 +
    if mordellWatsonSafeSelector N sn sd vn vd then
      0
    else
      mordellEntireCutoffPrimitiveOperations

theorem mordellEFxEffectiveSelectorCutoffPrimitiveOperations_eq
    (N sn sd vn vd m : ℕ) :
    mordellEFxEffectiveSelectorCutoffPrimitiveOperations
      N sn sd vn vd m =
      if mordellWatsonSafeSelector N sn sd vn vd then 11 else 19 := by
  by_cases h : mordellWatsonSafeSelector N sn sd vn vd
  · simp [mordellEFxEffectiveSelectorCutoffPrimitiveOperations, h,
      mordellWatsonSafeSelectorPrimitiveOperations,
      mordellEntireCutoffPrimitiveOperations]
  · simp [mordellEFxEffectiveSelectorCutoffPrimitiveOperations, h,
      mordellWatsonSafeSelectorPrimitiveOperations,
      mordellEntireCutoffPrimitiveOperations]

/-- Complete primitive-operation count for the actual effective E
evaluator: iterative E core, rational/Machin/square-root inputs, selector,
and the false-branch integer cutoff. -/
def mordellEFxEffectiveFullPrimitiveOperations
    (p P Q m N sn sd vn vd : ℕ) : ℕ :=
  mordellEFxEffectiveCoreAndInputPrimitiveOperations
      p P Q m N sn sd vn vd +
    mordellEFxEffectiveSelectorCutoffPrimitiveOperations
      N sn sd vn vd m

/-- Explicit branch-dependent total primitive-operation envelope for the
full effective E evaluator. -/
theorem mordellEFxEffectiveFullPrimitiveOperations_le
    (p P Q m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveFullPrimitiveOperations
      p P Q m N sn sd vn vd ≤
      if mordellWatsonSafeSelector N sn sd vn vd then
        19 * N ^ 2 + 2 * N + 16 +
          2 * mordellPiConstructionPrimitiveOperations P +
          2 * p + 2 * P + 2 * Q + 24 + 11
      else
        28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
          4 * mordellEntireCutoff sn sd vn vd m +
          mordellPiConstructionPrimitiveOperations P + 3 * p + P + 25 + 19 := by
  have hbase :=
    mordellEFxEffectiveCoreAndInputPrimitiveOperations_le
      p P Q m N sn sd vn vd
  unfold mordellEFxEffectiveFullPrimitiveOperations
  by_cases hsel : mordellWatsonSafeSelector N sn sd vn vd
  · simp [mordellEFxEffectiveSelectorCutoffPrimitiveOperations,
      mordellWatsonSafeSelectorPrimitiveOperations,
      mordellEntireCutoffPrimitiveOperations, hsel] at hbase ⊢
    omega
  · simp [mordellEFxEffectiveSelectorCutoffPrimitiveOperations,
      mordellWatsonSafeSelectorPrimitiveOperations,
      mordellEntireCutoffPrimitiveOperations, hsel] at hbase ⊢
    omega

/-! ## One workspace for the full effective E dispatcher -/

/-- The full Nat/Bool dispatcher workspace is branch-sensitive:
the selector workspace is always included, while the entire-cutoff
workspace is included only when the selector chooses the fallback. -/
def mordellEFxEffectiveFullWorkspaceBitBudget
    (p P Q m N sn sd vn vd : ℕ) : ℕ :=
  max
    (mordellEFxEffectiveCoreAndInputWorkspaceBitBudget
      p P Q m N sn sd vn vd)
    (max
      (mordellWatsonSelectorWorkspaceBitBudget N sn sd vn vd)
      (if mordellWatsonSafeSelector N sn sd vn vd then
        0
      else
        mordellEntireCutoffWorkspaceBitBudget sn sd vn vd m))

/-- The core/input workspace, selector workspace, and branch-activated
cutoff workspace all fit the complete dispatcher workspace. -/
theorem mordellEFxEffectiveFullWorkspace_components_le
    (p P Q m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveCoreAndInputWorkspaceBitBudget
      p P Q m N sn sd vn vd ≤
        mordellEFxEffectiveFullWorkspaceBitBudget
          p P Q m N sn sd vn vd ∧
    mordellWatsonSelectorWorkspaceBitBudget N sn sd vn vd ≤
        mordellEFxEffectiveFullWorkspaceBitBudget
          p P Q m N sn sd vn vd ∧
    (if mordellWatsonSafeSelector N sn sd vn vd then
      0
    else
      mordellEntireCutoffWorkspaceBitBudget sn sd vn vd m) ≤
        mordellEFxEffectiveFullWorkspaceBitBudget
          p P Q m N sn sd vn vd := by
  dsimp [mordellEFxEffectiveFullWorkspaceBitBudget]
  exact ⟨Nat.le_max_left _ _,
    le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _),
    le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)⟩

/-- On the false-selector branch the cutoff constructor is actually
evaluated, and its raw workspace is covered by the full dispatcher W. -/
theorem mordellEFxEffectiveFullWorkspace_cutoff_le_of_selector_false
    (p P Q m N sn sd vn vd : ℕ)
    (hsel : mordellWatsonSafeSelector N sn sd vn vd = false) :
    mordellEntireCutoffWorkspaceBitBudget sn sd vn vd m ≤
      mordellEFxEffectiveFullWorkspaceBitBudget
        p P Q m N sn sd vn vd := by
  unfold mordellEFxEffectiveFullWorkspaceBitBudget
  simp only [hsel, Bool.false_eq_true, ↓reduceIte]
  exact le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)

/-- Complete schoolbook bit cost for the effective E evaluator, with
all core, constructor, selector, and cutoff temporaries covered by one
computed W rather than a free workspace parameter. -/
def mordellEFxEffectiveFullSchoolbookBitCost
    (Cword W p P Q m N sn sd vn vd : ℕ) : ℕ :=
  mordellEFxEffectiveFullPrimitiveOperations
    p P Q m N sn sd vn vd * (Cword * W ^ 2)

/-- The actual effective E evaluator has an instantiated schoolbook
bit-cost bound using its full branch workspace. -/
theorem mordellEFxEffectiveFullSchoolbookBitCost_withWorkspace_le
    (Cword p P Q m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveFullSchoolbookBitCost
      Cword
      (mordellEFxEffectiveFullWorkspaceBitBudget
        p P Q m N sn sd vn vd)
      p P Q m N sn sd vn vd ≤
      (if mordellWatsonSafeSelector N sn sd vn vd then
        19 * N ^ 2 + 2 * N + 16 +
          2 * mordellPiConstructionPrimitiveOperations P +
          2 * p + 2 * P + 2 * Q + 24 + 11
       else
        28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
          4 * mordellEntireCutoff sn sd vn vd m +
          mordellPiConstructionPrimitiveOperations P + 3 * p + P + 25 + 19) *
      Cword *
      (mordellEFxEffectiveFullWorkspaceBitBudget
        p P Q m N sn sd vn vd) ^ 2 := by
  unfold mordellEFxEffectiveFullSchoolbookBitCost
  calc
    _ ≤
        (if mordellWatsonSafeSelector N sn sd vn vd then
          19 * N ^ 2 + 2 * N + 16 +
            2 * mordellPiConstructionPrimitiveOperations P +
            2 * p + 2 * P + 2 * Q + 24 + 11
         else
          28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
            4 * mordellEntireCutoff sn sd vn vd m +
            mordellPiConstructionPrimitiveOperations P + 3 * p + P + 25 + 19) *
          (Cword *
            (mordellEFxEffectiveFullWorkspaceBitBudget
              p P Q m N sn sd vn vd) ^ 2) :=
      Nat.mul_le_mul_right _ (
        mordellEFxEffectiveFullPrimitiveOperations_le
          p P Q m N sn sd vn vd)
    _ = _ := by ring

end ThreeTen
end DirichletDivisor
