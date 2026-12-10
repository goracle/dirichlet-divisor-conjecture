module

public import DirichletDivisor.CostLedger
public import DirichletDivisor.ThreeTen.BalancedExponents
public import DirichletDivisor.ThreeTen.Ledger

set_option linter.style.whitespace false

@[expose] public section

/-!
# Lens-aware, parametric architecture for the ThreeTen route

This file repairs a specification defect in the earlier ThreeTenData structure.
Previously, hMid constrained cMid while hlow constrained an unrelated lowCost.
Nothing required the cost field to charge the computation producing cMid.

Here cMid is defined as the sum of two evaluator outputs:
* the exact output of the m ≤ P low forest;
* an approximation to the m > P cut-subtree contribution, obtained through the
  balanced-dual transfer and evaluator.

Each evaluator carries both its accuracy statement and its own CostBound. The
remaining identities are deliberately explicit assumptions:

* LensSplit.exact_split is the exact low-forest/cut-subtree partition (I1).
* BalancedTransfer.accuracy is the lens-cut to balanced-dual identity (I2).
* DualIndexPartition carries a genuinely disjoint cover of the dual index set (I3).
  Its unbalanced set is intended to be exactly the frequency set consumed by the
  S-side B-process. Linking that set to the concrete hS implementation is still
  open; this file does not claim otherwise.

The exponent parameters λ and y are parameters of the data, not hard-coded values.
The cost theorem gives the maximum of the four existing exponents and the fifth
balanced exponent. The Li and research configurations are recorded below.

CostBound fields remain the repo's abstract cost model, not an operational semantics.
In particular, an instantiation must justify that the stated evaluator is the
computation whose cost is being bounded.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory

/-- A polylogarithmic upper envelope by N^α for a natural-indexed quantity. -/
def NatScaleBound (N0 α : ℝ) (f : ℕ → ℝ) : Prop :=
  ∃ C : ℝ, ∃ k : ℕ, 0 ≤ C ∧
    ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
      f n ≤ C * ((n : ℝ) + 1) ^ α * Real.log ((n : ℝ) + 1) ^ k

/-- The part of the error ledger independent of the lens midpoint.

This intentionally omits cMid, eMid, hMid, and bMid. In particular, an
ArchData construction never has to supply a dummy or uncharged midpoint proof. -/
structure ThreeTenBaseLedger where
  N0 : ℝ
  hN0 : 64 ≤ N0
  Y : ℕ → ℕ
  hY : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
    (Y n : ℝ) ^ 2 ≤ (n : ℝ) + 1
  X : ℕ → ℕ
  ψ : ℕ → Measure ℝ
  L : ℕ → ℝ
  hL : ∀ n : ℕ, 0 ≤ L n
  hψ : ∀ n : ℕ, CompactMeanZero (ψ n) (L n)
  hX : ∀ n : ℕ, (n : ℝ) + 1 + L n ≤ (X n : ℝ)
  cS : ℕ → ℝ
  cCorr : ℕ → ℝ
  eElem : ℕ → ℝ
  eBproc : ℕ → ℝ
  eEnd : ℕ → ℝ
  eTail : ℕ → ℝ
  eBlock : ℕ → ℝ
  eQuad : ℕ → ℝ
  hS : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
    |cS n - smoothS (ψ n) ((n : ℝ) + 1) (Y n) (X n)| ≤
      eElem n + eBproc n + eEnd n + eTail n + eBlock n
  hCorr : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
    |cCorr n - corrSum (ψ n) (L n) ((n : ℝ) + 1) (Y n) (X n)| ≤ eQuad n
  bElem : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
    eElem n ≤ 1 / ((n : ℝ) + 1)
  bBproc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
    eBproc n ≤ 1 / ((n : ℝ) + 1)
  bEnd : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
    eEnd n ≤ 1 / ((n : ℝ) + 1)
  bTail : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
    eTail n ≤ 1 / ((n : ℝ) + 1)
  bBlock : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
    eBlock n ≤ 1 / ((n : ℝ) + 1)
  bQuad : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
    eQuad n ≤ 1 / ((n : ℝ) + 1)

/-- Indices of a finite dual sum, with the first coordinate the frequency n
and the second coordinate k. -/
abbrev DualIndex := ℕ × ℕ

/-- An exact, disjoint partition of the finite dual index set.

unbalanced is intended to be the cone already consumed by the S-side B-process;
balanced is the additional balanced region transferred from the lens. Boundary
conventions (including any half weights) are carried by weight. The concrete
frequency-set definitions and their identification with the S-side B-process
remain an instantiation obligation. -/
structure DualIndexPartition where
  full : ℕ → Finset DualIndex
  unbalanced : ℕ → Finset DualIndex
  balanced : ℕ → Finset DualIndex
  weight : ℕ → DualIndex → ℝ
  disjoint : ∀ n, Disjoint (unbalanced n) (balanced n)
  cover : ∀ n, full n = unbalanced n ∪ balanced n

namespace DualIndexPartition

noncomputable def fullValue (D : DualIndexPartition) (n : ℕ) : ℝ :=
  ∑ p ∈ D.full n, D.weight n p

noncomputable def unbalancedValue (D : DualIndexPartition) (n : ℕ) : ℝ :=
  ∑ p ∈ D.unbalanced n, D.weight n p

noncomputable def balancedValue (D : DualIndexPartition) (n : ℕ) : ℝ :=
  ∑ p ∈ D.balanced n, D.weight n p

/-- No double counting: the full weighted dual sum is exactly the sum over
the disjoint S-side and balanced index sets. -/
theorem fullValue_eq (D : DualIndexPartition) (n : ℕ) :
    D.fullValue n = D.unbalancedValue n + D.balancedValue n := by
  unfold fullValue unbalancedValue balancedValue
  rw [D.cover n, Finset.sum_union (D.disjoint n)]

end DualIndexPartition

/-- The lens partition at the cutoff P.

lowForestValue is intended to be the exact output of the m ≤ P pruned forest.
cutSubtreeValue is the sum of the uncut subtrees rooted at the first cut nodes
with smaller Farey product m > P. exact_split is I1; it is not currently proved
from the weighted Sladkey recursion. -/
structure LensSplit (Lg : ThreeTenBaseLedger) where
  cutoff : ℕ → ℕ
  lowForestValue : ℕ → ℝ
  cutSubtreeValue : ℕ → ℝ
  exact_split : ∀ n : ℕ, Lg.N0 ≤ (n : ℝ) + 1 →
    midTerm ((n : ℝ) + 1) (Lg.Y n) =
      lowForestValue n + cutSubtreeValue n

/-- The low-forest evaluator. Its output is tied to the low part of LensSplit,
and its cost bound is attached to that same evaluator. -/
structure LowForestEvaluator {Lg : ThreeTenBaseLedger}
    (S : LensSplit Lg) (lam y : ℝ) where
  output : ℕ → ℝ
  cost : ℝ → ℝ
  exact : ∀ n : ℕ, Lg.N0 ≤ (n : ℝ) + 1 →
    output n = S.lowForestValue n
  cost_bound : CostBound (eLow lam y) cost

/-- Transfer the high-product lens contribution to a balanced dual target.

I2 is the transfer estimate. partition.balancedValue is the balanced part of
an exact disjoint dual partition; the partition theorem above ensures it does
not overlap the declared S-side index set. -/
structure BalancedTransfer {Lg : ThreeTenBaseLedger}
    (S : LensSplit Lg) where
  partition : DualIndexPartition
  endpointTerm : ℕ → ℝ
  error : ℕ → ℝ
  accuracy : ∀ n : ℕ, Lg.N0 ≤ (n : ℝ) + 1 →
    |partition.balancedValue n + endpointTerm n - S.cutSubtreeValue n| ≤ error n

namespace BalancedTransfer

/-- The complete transferred target includes the explicit endpoint correction. -/
noncomputable def target {Lg : ThreeTenBaseLedger} {S : LensSplit Lg}
    (T : BalancedTransfer S) (n : ℕ) : ℝ :=
  T.partition.balancedValue n + T.endpointTerm n

end BalancedTransfer

/-- Evaluator for the balanced dual target. Its cost and accuracy refer to the
same output function. -/
structure BalancedEvaluator {Lg : ThreeTenBaseLedger}
    {S : LensSplit Lg} (T : BalancedTransfer S)
    (lam beta gamma : ℝ) where
  output : ℕ → ℝ
  error : ℕ → ℝ
  cost : ℝ → ℝ
  accuracy : ∀ n : ℕ, Lg.N0 ≤ (n : ℝ) + 1 →
    |output n - T.target n| ≤ error n
  cost_bound : CostBound (eBal beta gamma lam) cost

/-- The lens-aware correctness ledger.

Unlike the former free cMid/lowCost fields, midApprox is defined from
low.output and balanced.output. The combined error includes both the
lens-to-dual transfer error and the balanced evaluator error; the transfer target
includes its explicit endpoint correction. -/
structure LensAwareLedger (lam y beta gamma : ℝ) where
  base : ThreeTenBaseLedger
  split : LensSplit base
  low : LowForestEvaluator split lam y
  transfer : BalancedTransfer split
  balanced : BalancedEvaluator transfer lam beta gamma
  /-- Combined transfer + evaluator error must fit the existing 1/N ledger budget. -/
  mid_error_budget : ∀ n : ℕ, base.N0 ≤ (n : ℝ) + 1 →
    transfer.error n + balanced.error n ≤ 1 / ((n : ℝ) + 1)

namespace LensAwareLedger

variable {lam y beta gamma : ℝ}
variable (D : LensAwareLedger lam y beta gamma)

/-- Approximation to Mid, computed from the two evaluator outputs. -/
noncomputable def midApprox (n : ℕ) : ℝ :=
  D.low.output n + D.balanced.output n

/-- The error charged to Mid is the sum of transfer and evaluation errors. -/
noncomputable def midError (n : ℕ) : ℝ :=
  D.transfer.error n + D.balanced.error n

/-- The new hMid statement follows from the exact lens split and the two
component accuracy statements. -/
theorem mid_approx_error (n : ℕ) (hn : D.base.N0 ≤ (n : ℝ) + 1) :
    |D.midApprox n - midTerm ((n : ℝ) + 1) (D.base.Y n)| ≤ D.midError n := by
  calc
    |D.low.output n + D.balanced.output n -
        midTerm ((n : ℝ) + 1) (D.base.Y n)|
        = |(D.balanced.output n - D.transfer.target n) +
            (D.transfer.target n - D.split.cutSubtreeValue n)| := by
          rw [D.low.exact n hn, D.split.exact_split n hn]
          congr 1
          ring
    _ ≤ |D.balanced.output n - D.transfer.target n| +
          |D.transfer.target n - D.split.cutSubtreeValue n| :=
        abs_add _ _
    _ ≤ D.balanced.error n + D.transfer.error n :=
      add_le_add (D.balanced.accuracy n hn) (D.transfer.accuracy n hn)
    _ = D.midError n := by
      unfold midError
      ring

/-- Replace the uncharged Mid fields in the old ledger by the derived evaluator
output, error, and proofs. All other analytic fields are inherited unchanged. -/
noncomputable def toLedger : ThreeTenLedger where
  N0 := D.base.N0
  hN0 := D.base.hN0
  Y := D.base.Y
  hY := D.base.hY
  X := D.base.X
  ψ := D.base.ψ
  L := D.base.L
  hL := D.base.hL
  hψ := D.base.hψ
  hX := D.base.hX
  cS := D.base.cS
  cCorr := D.base.cCorr
  cMid := D.midApprox
  eElem := D.base.eElem
  eBproc := D.base.eBproc
  eEnd := D.base.eEnd
  eTail := D.base.eTail
  eBlock := D.base.eBlock
  eQuad := D.base.eQuad
  eMid := D.midError
  hS := D.base.hS
  hCorr := D.base.hCorr
  hMid := by
    intro n hn
    exact D.mid_approx_error n hn
  bElem := D.base.bElem
  bBproc := D.base.bBproc
  bEnd := D.base.bEnd
  bTail := D.base.bTail
  bBlock := D.base.bBlock
  bQuad := D.base.bQuad
  bMid := by
    intro n hn
    exact D.mid_error_budget n hn

/-- Correctness now refers to the ledger whose Mid output is actually assembled
from the low-forest and balanced evaluators. -/
theorem correct (n : ℕ) (hn : D.base.N0 ≤ (n : ℝ) + 1) :
    (hoyingSum n : ℤ) = round ((D.toLedger).Ahat n) :=
  (D.toLedger).correct n hn

end LensAwareLedger

/-- Endpoint-row exponent in the parameterized architecture. -/
noncomputable def eEnd (lam y : ℝ) : ℝ := y - lam

/-- Exponent of the unbalanced S-side evaluator (base table and restricted
cubic-coordinate contributions). -/
noncomputable def eHigh (lam y : ℝ) : ℝ :=
  max (eBase lam y) (eCubic lam y)

/-- Overall exponent: correction, low forest, unbalanced side, balanced side,
endpoint rows, and elementary terms. -/
noncomputable def eArch (lam y beta gamma : ℝ) : ℝ :=
  max (max (eCorr lam y) (eLow lam y))
    (max (eHigh lam y) (max (max (eBal beta gamma lam) (eEnd lam y)) 0))

/-- The S-side evaluator is decomposed into the three pieces whose costs
appear in the exponent model. Its assembled output is exactly the cS value
used by the base error ledger. -/
structure SEvaluator {Lg : ThreeTenBaseLedger} (lam y : ℝ) where
  bulkOutput : ℕ → ℝ
  endpointOutput : ℕ → ℝ
  elementaryOutput : ℕ → ℝ
  output : ℕ → ℝ
  output_decomp : ∀ n : ℕ,
    output n = bulkOutput n + endpointOutput n + elementaryOutput n
  output_eq_cS : ∀ n : ℕ, output n = Lg.cS n
  bulkCost : ℝ → ℝ
  bulk_cost_bound : CostBound (eHigh lam y) bulkCost
  endpointCost : ℝ → ℝ
  endpoint_cost_bound : CostBound (eEnd lam y) endpointCost
  elementaryCost : ℝ → ℝ
  elementary_cost_bound : CostBound 0 elementaryCost

/-- The local-correction evaluator. Its output is exactly cCorr, and the cost
bound charges this same evaluator rather than a detached correctionCost. -/
structure CorrectionEvaluator {Lg : ThreeTenBaseLedger} (lam : ℝ) where
  output : ℕ → ℝ
  output_eq_cCorr : ∀ n : ℕ, output n = Lg.cCorr n
  cost : ℝ → ℝ
  factorCost : ℝ → ℝ
  cost_bound : ∀ N : ℝ, 2 ≤ N →
    cost N ≤ N ^ lam * factorCost N
  hfactor : ∀ ε : ℝ, 0 < ε →
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → factorCost N ≤ C * N ^ ε

theorem eCorr_le_eArch (lam y beta gamma : ℝ) :
    eCorr lam y ≤ eArch lam y beta gamma := by
  unfold eArch
  exact (le_max_left _ _).trans (le_max_left _ _)

theorem eLow_le_eArch (lam y beta gamma : ℝ) :
    eLow lam y ≤ eArch lam y beta gamma := by
  unfold eArch
  exact (le_max_right _ _).trans (le_max_left _ _)

theorem eHigh_le_eArch (lam y beta gamma : ℝ) :
    eHigh lam y ≤ eArch lam y beta gamma := by
  unfold eArch
  exact (le_max_left _ _).trans (le_max_right _ _)

theorem eBal_le_eArch (lam y beta gamma : ℝ) :
    eBal beta gamma lam ≤ eArch lam y beta gamma := by
  unfold eArch
  exact (le_max_left _ _).trans
    ((le_max_left _ _).trans
      ((le_max_right _ _).trans (le_max_right _ _)))

theorem eEnd_le_eArch (lam y beta gamma : ℝ) :
    eEnd lam y ≤ eArch lam y beta gamma := by
  unfold eArch
  exact (le_max_right _ _).trans
    ((le_max_left _ _).trans
      ((le_max_right _ _).trans (le_max_right _ _)))

theorem eZero_le_eArch (lam y beta gamma : ℝ) :
    0 ≤ eArch lam y beta gamma := by
  unfold eArch
  exact (le_max_right _ _).trans
    ((le_max_right _ _).trans (le_max_right _ _))

/-- Li's rebalanced configuration has overall exponent exactly 9/28.
This is exponent bookkeeping only; it is not a proof of the open transfer,
S-side endpoint, or evaluator-cost assumptions. -/
theorem li_arch_exponent :
    eArch (9 / 28) (5 / 14) (1 / 22) (17 / 22) = 9 / 28 := by
  norm_num [eArch, eHigh, eCorr, eLow, eBase, eCubic, eBal, eEnd]

/-- The research configuration reaches exponent 3/10 exactly when the balanced
evaluator meets beta + (2/5)gamma ≤ 3/10. This includes endpoint and elementary
contributions in the overall maximum. -/
theorem research_arch_exponent (beta gamma : ℝ)
    (h : beta + 2 / 5 * gamma ≤ 3 / 10) :
    eArch (3 / 10) (11 / 30) beta gamma = 3 / 10 := by
  unfold eArch eHigh eCorr eLow eBase eCubic eBal eEnd
  have htail : max (max (beta + 2 / 5 * gamma) (1 / 15 : ℝ)) 0 ≤ 3 / 10 := by
    apply max_le
    · exact max_le h (by norm_num)
    · norm_num
  have hsame : max (3 / 10 : ℝ) (3 / 10) = 3 / 10 :=
    max_eq_left le_rfl
  calc
    max (max (3 / 10 : ℝ) (3 / 10))
        (max (max (3 / 10 : ℝ) (3 / 10))
          (max (max (beta + 2 / 5 * gamma) (1 / 15)) 0))
        = max (3 / 10) (max (3 / 10)
            (max (max (beta + 2 / 5 * gamma) (1 / 15)) 0)) := by
              simp [hsame]
    _ = 3 / 10 := by
      rw [max_eq_left htail]
      norm_num

/-- Full parametric architecture.

lam, y, beta, and gamma are genuine parameters. The scale fields tie the
exponents to the actual smoothing radius, column cutoff, lens cutoff, and
balanced dual length. All CostBound fields are assumptions about the matching
evaluator outputs; they are not proved merely by defining the structure. -/
structure ArchData (lam y beta gamma : ℝ) where
  lens : LensAwareLedger lam y beta gamma
  sEval : SEvaluator lens.base lam y
  correction : CorrectionEvaluator lens.base lam
  hLScale : NatScaleBound lens.base.N0 lam lens.base.L
  hYScale : NatScaleBound lens.base.N0 y (fun n => (lens.base.Y n : ℝ))
  hPScale : NatScaleBound lens.base.N0 (1 - 2 * y)
    (fun n => (lens.split.cutoff n : ℝ))
  dualLength : ℕ → ℝ
  hMScale : NatScaleBound lens.base.N0 (1 - 2 * lam) dualLength

namespace ArchData

variable {lam y beta gamma : ℝ}
variable (D : ArchData lam y beta gamma)

/-- The total cost charges every evaluator used by the correctness construction. -/
def totalCost (N : ℝ) : ℝ :=
  D.sEval.bulkCost N + D.lens.low.cost N + D.lens.balanced.cost N +
    D.sEval.endpointCost N + D.sEval.elementaryCost N + D.correction.cost N

/-- Parametric speed theorem: the total cost has the maximum of the structural
exponents (plus endpoint and elementary work), up to N^ε. -/
theorem cost_le (ε : ℝ) (hε : 0 < ε) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N →
      D.totalCost N ≤ C * N ^ (eArch lam y beta gamma + ε) := by
  obtain ⟨C1, hC1, h1⟩ :=
    D.sEval.bulk_cost_bound.eps (b := eArch lam y beta gamma)
      (eHigh_le_eArch lam y beta gamma) ε hε
  obtain ⟨C2, hC2, h2⟩ :=
    D.lens.low.cost_bound.eps (b := eArch lam y beta gamma)
      (eLow_le_eArch lam y beta gamma) ε hε
  obtain ⟨C3, hC3, h3⟩ :=
    D.lens.balanced.cost_bound.eps (b := eArch lam y beta gamma)
      (eBal_le_eArch lam y beta gamma) ε hε
  obtain ⟨C4, hC4, h4⟩ :=
    D.sEval.endpoint_cost_bound.eps (b := eArch lam y beta gamma)
      (eEnd_le_eArch lam y beta gamma) ε hε
  obtain ⟨C5, hC5, h5⟩ :=
    D.sEval.elementary_cost_bound.eps (b := eArch lam y beta gamma)
      (eZero_le_eArch lam y beta gamma) ε hε
  obtain ⟨C6, hC6, h6⟩ := D.correction.hfactor ε hε
  refine ⟨C1 + C2 + C3 + C4 + C5 + C6, by positivity, fun N hN => ?_⟩
  have hNpos : 0 < N := by linarith
  have hN1 : 1 ≤ N := by linarith
  have hCorr : D.correction.cost N ≤ C6 * N ^ (eArch lam y beta gamma + ε) := by
    calc
      D.correction.cost N ≤ N ^ lam * D.correction.factorCost N :=
        D.correction.cost_bound N hN
      _ ≤ N ^ lam * (C6 * N ^ ε) :=
        mul_le_mul_of_nonneg_left (h6 N hN) (Real.rpow_nonneg (le_of_lt hNpos) _)
      _ = C6 * N ^ (lam + ε) := by
        rw [Real.rpow_add hNpos]
        ring
      _ ≤ C6 * N ^ (eArch lam y beta gamma + ε) := by
        apply mul_le_mul_of_nonneg_left
        · exact Real.rpow_le_rpow_of_exponent_le hN1
            (add_le_add_right (eCorr_le_eArch lam y beta gamma) ε)
        · exact hC6
  have a1 := h1 N hN
  have a2 := h2 N hN
  have a3 := h3 N hN
  have a4 := h4 N hN
  have a5 := h5 N hN
  calc
    D.totalCost N ≤
        C1 * N ^ (eArch lam y beta gamma + ε) +
        C2 * N ^ (eArch lam y beta gamma + ε) +
        C3 * N ^ (eArch lam y beta gamma + ε) +
        C4 * N ^ (eArch lam y beta gamma + ε) +
        C5 * N ^ (eArch lam y beta gamma + ε) +
        C6 * N ^ (eArch lam y beta gamma + ε) := by
          unfold totalCost
          linarith
    _ = (C1 + C2 + C3 + C4 + C5 + C6) *
        N ^ (eArch lam y beta gamma + ε) := by ring

/-- Correctness and parametric speed for the evaluator-aware ledger. -/
theorem correct_and_fast :
    (∀ n : ℕ, D.lens.base.N0 ≤ (n : ℝ) + 1 →
      (hoyingSum n : ℤ) = round ((D.lens.toLedger).Ahat n)) ∧
    (∀ ε : ℝ, 0 < ε →
      ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N →
        D.totalCost N ≤ C * N ^ (eArch lam y beta gamma + ε)) :=
  ⟨fun n hn => D.lens.correct n hn, fun ε hε => D.cost_le ε hε⟩

end ArchData

/-- The two configurations share ArchData.cost_le; only their parameters differ.
This theorem records the Li exponent independently of the open evaluator fields. -/
theorem li_configuration_exponent :
    eArch (9 / 28) (5 / 14) (1 / 22) (17 / 22) = 9 / 28 :=
  li_arch_exponent

/-- The 3/10 configuration criterion, as a reusable proposition for ArchData. -/
theorem research_configuration_exponent (beta gamma : ℝ)
    (h : beta + 2 / 5 * gamma ≤ 3 / 10) :
    eArch (3 / 10) (11 / 30) beta gamma = 3 / 10 :=
  research_arch_exponent beta gamma h

end ThreeTen
end DirichletDivisor
