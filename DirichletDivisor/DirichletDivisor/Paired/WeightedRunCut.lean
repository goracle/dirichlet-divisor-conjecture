import DirichletDivisor.Sladkey.WeightedRunCorrectness
import DirichletDivisor.Sladkey.LowProductCutoff

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-!
# Exact low/high split of the weighted recursion at a product cutoff

Fix a cutoff `P`.  The pruned recursion `weightedRunLow` follows exactly the
same `step` decision tree as `weightedRun`, but a node whose smaller Farey
product satisfies `P < m(F)` is cut: it contributes `0` to the low value.
The cut nodes are the *first* nodes on their paths with `m(F) > P`, because
the recursion stops at them (and `m(F)` is nondecreasing along paths).

`weightedCutRun` is the sum of the actual recursive values of the cut
subtrees, and `weightedCutSpec` is the sum of their exact region
specifications.  The identities below say that the pruned low value plus the
cut residual is the full value, with no gap and no multiplicity: every node of
the full recursion tree is either visited by the low run or lies below exactly
one cut node.

This file makes no claim about how many cut nodes there are, nor about how to
evaluate the residual; see the counting-trap discussion in the proof ledger.
-/

/-- The weighted recursion, pruned at nodes with `P < m(F)`. -/
def weightedRunLow (n C P : ℕ) : ℕ → Node → ℤ
  | 0, _ => 0
  | fuel + 1, N =>
      if P < N.F.m then 0 else
      let strip := weightedStripContribution n N
      match step n C N with
      | .leaf .empty _ => strip
      | .leaf .terminal _ =>
          let Q := postStrip n N
          strip + if Q.w ≤ C then weightedTerminalColumns n Q
            else weightedTerminalRows n Q
      | .leaf (.fallback _) _ =>
          strip + weightedFallback n (postStrip n N)
      | .branch _ L R =>
          let Q := postStrip n N
          strip + weightedBranchPolygon n Q +
            weightedRunLow n C P fuel L + weightedRunLow n C P fuel R

/-- Sum of the actual recursive values of the cut subtrees. -/
def weightedCutRun (n C P : ℕ) : ℕ → Node → ℤ
  | 0, _ => 0
  | fuel + 1, N =>
      if P < N.F.m then weightedRun n C (fuel + 1) N else
      match step n C N with
      | .leaf _ _ => 0
      | .branch _ L R =>
          weightedCutRun n C P fuel L + weightedCutRun n C P fuel R

/-- Sum of the exact region specifications of the cut subtrees. -/
def weightedCutSpec (n C P : ℕ) : ℕ → Node → ℤ
  | 0, _ => 0
  | fuel + 1, N =>
      if P < N.F.m then Node.weightedRegionSpec n N else
      match step n C N with
      | .leaf _ _ => 0
      | .branch _ L R =>
          weightedCutSpec n C P fuel L + weightedCutSpec n C P fuel R

/-- Unconditional algebraic split: low pruned run plus cut-subtree runs is the
full run. -/
theorem weightedRunLow_add_cutRun (n C P : ℕ) :
    ∀ (fuel : ℕ) (N : Node),
      weightedRunLow n C P fuel N + weightedCutRun n C P fuel N =
        weightedRun n C fuel N := by
  intro fuel
  induction fuel with
  | zero =>
      intro N
      simp [weightedRunLow, weightedCutRun]
  | succ fuel ih =>
      intro N
      by_cases hP : P < N.F.m
      · simp [weightedRunLow, weightedCutRun, hP]
      · simp only [weightedRunLow, weightedCutRun, weightedRun, hP,
          ↓reduceIte]
        rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
        · cases k <;> simp
        · have h1 := ih L
          have h2 := ih R
          linarith

/-- A certificate for a branch node yields certificates for both children. -/
theorem WeightedRunCertificate.branch_children
    {n C fuel : ℕ} {N L R : Node} {w : ℕ}
    (hCert : WeightedRunCertificate n C (fuel + 1) N)
    (hstep : step n C N = .branch w L R) :
    WeightedRunCertificate n C fuel L ∧
      WeightedRunCertificate n C fuel R := by
  cases hCert with
  | empty hInv hs =>
      rcases hs with ⟨k, hk⟩
      rw [hstep] at hk
      cases hk
  | terminal hInv hs hV hU =>
      rcases hs with ⟨k, hk⟩
      rw [hstep] at hk
      cases hk
  | fallback hInv hs hV hU =>
      rcases hs with ⟨r, k, hk⟩
      rw [hstep] at hk
      cases hk
  | terminalMixed hInv hs hT hR =>
      rcases hs with ⟨k, hk⟩
      rw [hstep] at hk
      cases hk
  | fallbackMixed hInv hs hT hR =>
      rcases hs with ⟨r, k, hk⟩
      rw [hstep] at hk
      cases hk
  | narrowLeftLeaf hp hq hI hw hh hSm hs hT hR =>
      rcases hs with ⟨k, w', hk⟩
      rw [hstep] at hk
      cases hk
  | narrowRightLeaf hp hq hI hw hh hSm hs hT hR =>
      rcases hs with ⟨k, w', hk⟩
      rw [hstep] at hk
      cases hk
  | branch L' R' hInv hs u4 v4 v5 hu4 hV4 hV5 hGeom hL hR =>
      rcases hs with ⟨k', hk'⟩
      rw [hstep] at hk'
      obtain ⟨-, rfl, rfl⟩ := Outcome.branch.inj hk'
      exact ⟨hL, hR⟩

/-- Under a certificate, the cut-subtree runs are exactly the cut-subtree
region specifications. -/
theorem weightedCutRun_eq_cutSpec_of_certificate (n C P : ℕ) :
    ∀ (fuel : ℕ) (N : Node),
      WeightedRunCertificate n C fuel N →
        weightedCutRun n C P fuel N = weightedCutSpec n C P fuel N := by
  intro fuel
  induction fuel with
  | zero =>
      intro N _
      simp [weightedCutRun, weightedCutSpec]
  | succ fuel ih =>
      intro N hCert
      by_cases hP : P < N.F.m
      · simp only [weightedCutRun, weightedCutSpec, hP, ↓reduceIte]
        exact weightedRun_eq_regionSpec_of_certificate n C (fuel + 1) N hCert
      · simp only [weightedCutRun, weightedCutSpec, hP, ↓reduceIte]
        rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
        · rfl
        · obtain ⟨hL, hR⟩ := hCert.branch_children hs
          simp only [ih L hL, ih R hR]

/--
**Exact low/high partition of the certified recursion.**  For a certified
node, the exact region specification splits into the pruned low run and the
sum of the exact specifications of the first-high cut subtrees.
-/
theorem weightedRegionSpec_eq_runLow_add_cutSpec (n C P : ℕ)
    (fuel : ℕ) (N : Node)
    (hCert : WeightedRunCertificate n C fuel N) :
    Node.weightedRegionSpec n N =
      weightedRunLow n C P fuel N + weightedCutSpec n C P fuel N := by
  rw [← weightedCutRun_eq_cutSpec_of_certificate n C P fuel N hCert,
    weightedRunLow_add_cutRun n C P fuel N,
    weightedRun_eq_regionSpec_of_certificate n C fuel N hCert]

end Sladkey
end DirichletDivisor
