module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderHInputWorkspaceReduction

@[expose] public section

set_option linter.style.whitespace false

/-!
# A polynomial envelope for the persistent coefficient-table recurrence

The exact table recurrence charges H plus the binary width of the new
row length and two carry bits at each stage. This module replaces the
stage-dependent logarithmic increment by the elementary bound
log₂(n+1) ≤ n+1, obtaining a closed quadratic envelope in the cutoff.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Elementary bound for the binary width of a positive row length. -/
theorem mordellNatBitWidth_succ_le (n : ℕ) :
    mordellNatBitWidth (n + 1) ≤ n + 2 := by
  unfold mordellNatBitWidth
  have hlog : Nat.log 2 (n + 1) ≤ n + 1 := by
    first
    | exact Nat.log_le_self 2 (n + 1)
    | exact Nat.log_le_self (b := 2) (n := n + 1)
    | exact Nat.log_le_self _ _
    | exact Nat.le_of_lt_succ (Nat.lt_succ_of_le (Nat.log_le_self 2 (n + 1)))
  omega

/-- Closed quadratic envelope for every stage of the persistent table.
The recurrence has at most H+n+3 new bits at stage n+1, and hence
the total growth through Jr is at most Jr*(H+Jr+3). -/
def mordellRemainderCoefficientTablePolynomialBitBudget
    (G H Jr : ℕ) : ℕ :=
  G + Jr * (H + Jr + 3)

theorem mordellRemainderCoefficientTableBitBudget_le_polynomial
    (G H Jr : ℕ) :
    mordellRemainderCoefficientTableBitBudget G H Jr ≤
      mordellRemainderCoefficientTablePolynomialBitBudget G H Jr := by
  induction Jr with
  | zero =>
      simp [mordellRemainderCoefficientTableBitBudget,
        mordellRemainderCoefficientTablePolynomialBitBudget]
  | succ Jr ih =>
      rw [mordellRemainderCoefficientTableBitBudget_succ]
      have hwidth := mordellNatBitWidth_succ_le Jr
      unfold mordellRemainderCoefficientTablePolynomialBitBudget at *
      nlinarith


/-- Closed polynomial envelope for the complete persistent-table
workspace, including raw rounded-multiplication temporaries and every
partial convolution-row sum. The two dyadic widths are retained exactly;
all dependence on the recursive table is replaced by its quadratic
polynomial envelope. -/
def mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget
    (p G H Jr : ℕ) : ℕ :=
  max (max G H)
    (max
      (mordellRemainderCoefficientTablePolynomialBitBudget G H Jr)
      (max
        (max
          (max
            (H + mordellRemainderCoefficientTablePolynomialBitBudget G H Jr + 2)
            (mordellIntBitWidth (2 ^ p : ℤ)))
          (mordellIntBitWidth (2 ^ (p + 1) : ℤ)) + 1)
        (H + mordellRemainderCoefficientTablePolynomialBitBudget G H Jr +
          1 + mordellNatBitWidth Jr)))

/-- The raw multiplication-row workspace is bounded after replacing the
recursive coefficient width by its polynomial envelope. -/
theorem mordellRemainderCoefficientMulWorkspaceBitBudget_le_polynomial
    (p G H Jr : ℕ) :
    mordellRemainderCoefficientMulWorkspaceBitBudget p G H Jr ≤
      max
        (max
          (H + mordellRemainderCoefficientTablePolynomialBitBudget G H Jr + 2)
          (mordellIntBitWidth (2 ^ p : ℤ)))
        (mordellIntBitWidth (2 ^ (p + 1) : ℤ)) + 1 := by
  have hC :=
    mordellRemainderCoefficientTableBitBudget_le_polynomial G H Jr
  unfold mordellRemainderCoefficientMulWorkspaceBitBudget
    mordellGFxMulRWorkspaceBitBudget
  exact Nat.succ_le_succ
    (max_le_max
      (max_le_max (by omega) le_rfl) le_rfl)

/-- The convolution term width is bounded by the same polynomial table
width plus the H-input width and one signed-product carry bit. -/
theorem mordellRemainderCoefficientTermBitBudget_le_polynomial
    (G H Jr : ℕ) :
    mordellRemainderCoefficientTermBitBudget G H Jr ≤
      H + mordellRemainderCoefficientTablePolynomialBitBudget G H Jr + 1 := by
  have hC :=
    mordellRemainderCoefficientTableBitBudget_le_polynomial G H Jr
  unfold mordellRemainderCoefficientTermBitBudget mordellGFxMulBitBudget
  omega

/-- Every partial row sum has a polynomial width bound. -/
theorem mordellRemainderCoefficientRowSumBitBudget_le_polynomial
    (G H Jr : ℕ) :
    mordellRemainderCoefficientRowSumBitBudget G H Jr ≤
      H + mordellRemainderCoefficientTablePolynomialBitBudget G H Jr +
        1 + mordellNatBitWidth Jr := by
  have hterm :=
    mordellRemainderCoefficientTermBitBudget_le_polynomial G H Jr
  unfold mordellRemainderCoefficientRowSumBitBudget
  omega

/-- The full source-derived table workspace is bounded by one explicit
polynomial envelope. This includes input words, retained table entries,
all eleven raw mulR temporaries, and all row-sum prefixes. -/
theorem mordellRemainderCoefficientTableFullWorkspaceBitBudget_le_polynomial
    (p G H Jr : ℕ) :
    mordellRemainderCoefficientTableFullWorkspaceBitBudget p G H Jr ≤
      mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget
        p G H Jr := by
  have hC :=
    mordellRemainderCoefficientTableBitBudget_le_polynomial G H Jr
  have hMul :=
    mordellRemainderCoefficientMulWorkspaceBitBudget_le_polynomial
      p G H Jr
  have hRow :=
    mordellRemainderCoefficientRowSumBitBudget_le_polynomial G H Jr
  unfold mordellRemainderCoefficientTableFullWorkspaceBitBudget
    mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget
  exact max_le_max le_rfl
    (max_le_max hC (max_le_max hMul hRow))


/-- The concrete H/G-rational-input coefficient table inherits the
polynomial full-workspace bound after the two constructor envelopes have
been unified by the existing max-based reduced input budget. -/
theorem mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget_le_polynomial
    (p P sn sd Jr : ℕ) :
    mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr) Jr := by
  unfold mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
  exact mordellRemainderCoefficientTableFullWorkspaceBitBudget_le_polynomial
    p
    (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
      p P sn sd Jr) Jr


/-- Complete remainder workspace after replacing the concrete persistent
table by its polynomial envelope. The weight-stream constructor remains
the exact factorial-reduced source budget; the final raw rounded product
and its outer sum-prefix width are included explicitly. -/
def mordellRemainderFullPolynomialTableWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr) Jr +
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget p
        (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
          p P sn sd Jr)
        (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
          p P sn sd Jr) Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
    (mordellGFxMulBitBudget
      (mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget p
        (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
          p P sn sd Jr)
        (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
          p P sn sd Jr) Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
      mordellNatBitWidth Jr)

/-- The full fully-reduced remainder workspace is bounded by the
polynomial-table envelope, including the final rounded multiplication
and every outer accumulation prefix. -/
theorem mordellRemainderFullRdivFullyReducedWorkspaceBitBudget_le_polynomialTable
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullRdivFullyReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr ≤
    mordellRemainderFullPolynomialTableWorkspaceBitBudget
      p P Q sn sd vn vd Jr := by
  have hTable :=
    mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget_le_polynomial
      p P sn sd Jr
  have hMul :
      mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) ≤
        mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget p
            (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
              p P sn sd Jr)
            (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
              p P sn sd Jr) Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) :=
    mordellGFxMulRWorkspaceBitBudget_mono p hTable le_rfl
  have hTerm :=
    mordellGFxMulBitBudget_mono
      (mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr)
      (mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget p
        (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
          p P sn sd Jr)
        (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
          p P sn sd Jr) Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) hTable le_rfl
  unfold mordellRemainderFullRdivFullyReducedWorkspaceBitBudget
    mordellRemainderFullPolynomialTableWorkspaceBitBudget
  omega


/-! ## Normalize every rounded-product dyadic workspace -/

/-- Exact closed form for the raw workspace of one rounded Gaussian
multiplication. The two precision-scale operands have widths p+1 and
p+2, so no Nat.log expression remains in this constructor. -/
def mordellGFxMulRWorkspaceExplicitBitBudget
    (p A B : ℕ) : ℕ :=
  max (max (A + B + 2) (p + 1)) (p + 2) + 1

theorem mordellGFxMulRWorkspaceBitBudget_eq_explicit
    (p A B : ℕ) :
    mordellGFxMulRWorkspaceBitBudget p A B =
      mordellGFxMulRWorkspaceExplicitBitBudget p A B := by
  unfold mordellGFxMulRWorkspaceBitBudget
    mordellGFxMulRWorkspaceExplicitBitBudget
  rw [mordellIntBitWidth_two_pow, mordellIntBitWidth_two_pow]

/-- Polynomial table workspace with every raw rounded-product dyadic
width written as its exact precision expression. -/
def mordellRemainderCoefficientTablePolynomialExplicitFullWorkspaceBitBudget
    (p G H Jr : ℕ) : ℕ :=
  max (max G H)
    (max
      (mordellRemainderCoefficientTablePolynomialBitBudget G H Jr)
      (max
        (mordellGFxMulRWorkspaceExplicitBitBudget p
          (H + mordellRemainderCoefficientTablePolynomialBitBudget
            G H Jr)
          (mordellRemainderCoefficientTablePolynomialBitBudget G H Jr))
        (H + mordellRemainderCoefficientTablePolynomialBitBudget G H Jr +
          1 + mordellNatBitWidth Jr)))

theorem mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget_le_explicit
    (p G H Jr : ℕ) :
    mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget
        p G H Jr ≤
      mordellRemainderCoefficientTablePolynomialExplicitFullWorkspaceBitBudget
        p G H Jr := by
  unfold mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget
    mordellRemainderCoefficientTablePolynomialExplicitFullWorkspaceBitBudget
    mordellGFxMulRWorkspaceExplicitBitBudget
  rw [mordellIntBitWidth_two_pow, mordellIntBitWidth_two_pow]
  omega

/-- Complete Wrem envelope with both the persistent-table polynomial
and all three raw rounded-product precision widths normalized. The
factorial-reduced rate stream remains source-exact. -/
def mordellRemainderFullExplicitPolynomialWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  let G :=
    mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
      p P sn sd Jr
  let H := G
  let Wtable :=
    mordellRemainderCoefficientTablePolynomialExplicitFullWorkspaceBitBudget
      p G H Jr
  let Wweight :=
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr
  Wtable + Wweight +
    mordellGFxMulRWorkspaceExplicitBitBudget p Wtable Wweight +
    (mordellGFxMulBitBudget Wtable Wweight + mordellNatBitWidth Jr)

/-- The polynomial-table Wrem envelope is bounded by the fully explicit
precision-width expression. This removes all remaining binary widths of
powers of two from its table and final rounded-product workspaces. -/
theorem mordellRemainderFullPolynomialTableWorkspaceBitBudget_le_explicit
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullPolynomialTableWorkspaceBitBudget
        p P Q sn sd vn vd Jr ≤
      mordellRemainderFullExplicitPolynomialWorkspaceBitBudget
        p P Q sn sd vn vd Jr := by
  unfold mordellRemainderFullPolynomialTableWorkspaceBitBudget
    mordellRemainderFullExplicitPolynomialWorkspaceBitBudget
  dsimp
  have hTable :=
    mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget_le_explicit
      p
      (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr) Jr
  have hTerm :=
    mordellGFxMulBitBudget_mono
      (mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget p
        (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
          p P sn sd Jr)
        (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
          p P sn sd Jr) Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr)
      (mordellRemainderCoefficientTablePolynomialExplicitFullWorkspaceBitBudget
        p
        (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
          p P sn sd Jr)
        (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
          p P sn sd Jr) Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) hTable le_rfl
  have hFinalMul :
      mordellGFxMulRWorkspaceExplicitBitBudget p
          (mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget
            p
            (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
              p P sn sd Jr)
            (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
              p P sn sd Jr) Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) ≤
        mordellGFxMulRWorkspaceExplicitBitBudget p
          (mordellRemainderCoefficientTablePolynomialExplicitFullWorkspaceBitBudget
            p
            (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
              p P sn sd Jr)
            (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
              p P sn sd Jr) Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) := by
    unfold mordellGFxMulRWorkspaceExplicitBitBudget
    apply Nat.add_le_add_right
    exact max_le_max (max_le_max (by omega) le_rfl) le_rfl
  have hFinalRaw :
      mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget
            p
            (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
              p P sn sd Jr)
            (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
              p P sn sd Jr) Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) ≤
        mordellGFxMulRWorkspaceExplicitBitBudget p
          (mordellRemainderCoefficientTablePolynomialExplicitFullWorkspaceBitBudget
            p
            (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
              p P sn sd Jr)
            (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
              p P sn sd Jr) Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) := by
    calc
      _ = mordellGFxMulRWorkspaceExplicitBitBudget p
          (mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget
            p
            (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
              p P sn sd Jr)
            (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
              p P sn sd Jr) Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) :=
        mordellGFxMulRWorkspaceBitBudget_eq_explicit p _ _
      _ ≤ _ := hFinalMul
  omega

/-- The original source-derived remainder workspace is bounded by the
fully explicit polynomial-table and precision-width envelope. -/
theorem mordellRemainderFullWorkspaceBitBudget_le_explicitPolynomial
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ≤
      mordellRemainderFullExplicitPolynomialWorkspaceBitBudget
        p P Q sn sd vn vd Jr :=
  le_trans
    (le_trans
      (mordellRemainderFullWorkspaceBitBudget_le_rdivFullyReduced
        p P Q sn sd vn vd Jr)
      (mordellRemainderFullRdivFullyReducedWorkspaceBitBudget_le_polynomialTable
        p P Q sn sd vn vd Jr))
    (mordellRemainderFullPolynomialTableWorkspaceBitBudget_le_explicit
      p P Q sn sd vn vd Jr)


/-! ## Explicit reciprocal-rate chain and factorial/rate stream -/

/-- Exact rate-inverse chain width with the initial dyadic word
normalized to its p+1-bit value. -/
def mordellRemainderRateInvChainExplicitBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellGFxChainBitBudget
    (p + 1)
    (mordellRatInvNumeratorBitBudget p P Q vd)
    (Jr + 1)

theorem mordellRemainderRateInvChainBitBudget_eq_explicit
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderRateInvChainBitBudget p P Q vn vd Jr =
      mordellRemainderRateInvChainExplicitBitBudget
        p P Q vn vd Jr := by
  unfold mordellRemainderRateInvChainBitBudget
    mordellRemainderRateInvChainExplicitBitBudget
  rw [mordellIntBitWidth_two_pow]

/-- Exact raw multiplication workspace for the last step of the
reciprocal-rate power chain. -/
def mordellRemainderRateInvChainExplicitMulWorkspaceBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellGFxMulRWorkspaceExplicitBitBudget p
    (mordellRemainderRateInvChainExplicitBitBudget
      p P Q vn vd Jr)
    (mordellRatInvNumeratorBitBudget p P Q vd)

theorem mordellRemainderRateInvChainMulWorkspaceBitBudget_eq_explicit
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderRateInvChainMulWorkspaceBitBudget
        p P Q vn vd Jr =
      mordellRemainderRateInvChainExplicitMulWorkspaceBitBudget
        p P Q vn vd Jr := by
  unfold mordellRemainderRateInvChainMulWorkspaceBitBudget
    mordellRemainderRateInvChainExplicitMulWorkspaceBitBudget
  rw [mordellRemainderRateInvChainBitBudget_eq_explicit,
    mordellGFxMulRWorkspaceBitBudget_eq_explicit]

/-- Factorial/rate stream with both the chain's initial dyadic width
and every raw rounded-product dyadic workspace written explicitly. -/
def mordellRemainderWeightStreamExplicitWorkspaceBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderRateInvInputDyadicReducedWorkspaceBitBudget
      p P Q vn vd +
    mordellRemainderRateInvChainExplicitBitBudget p P Q vn vd Jr +
    mordellRemainderRateInvChainExplicitMulWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellRemainderFactorialWordFactorialReducedBitBudget p Jr +
    mordellGFxMulRWorkspaceExplicitBitBudget p
      (mordellRemainderFactorialWordFactorialReducedBitBudget p Jr)
      (mordellRemainderRateInvChainExplicitBitBudget p P Q vn vd Jr) +
    mordellGFxMulBitBudget
      (mordellRemainderFactorialWordFactorialReducedBitBudget p Jr)
      (mordellRemainderRateInvChainExplicitBitBudget p P Q vn vd Jr)

/-- The factorial-reduced stream and the explicit stream are equal:
the only changes are exact identities for the width of 2^p and the
raw rounded-product precision operands. -/
theorem mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget_eq_explicit
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr =
      mordellRemainderWeightStreamExplicitWorkspaceBitBudget
        p P Q vn vd Jr := by
  unfold mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
    mordellRemainderWeightStreamExplicitWorkspaceBitBudget
  rw [mordellRemainderRateInvChainBitBudget_eq_explicit,
    mordellRemainderRateInvChainMulWorkspaceBitBudget_eq_explicit,
    mordellGFxMulRWorkspaceBitBudget_eq_explicit]

/-- Complete Wrem envelope after making the coefficient-table, rate
chain, and all rounded-product precision widths explicit. -/
def mordellRemainderFullExplicitWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  let G :=
    mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
      p P sn sd Jr
  let Wtable :=
    mordellRemainderCoefficientTablePolynomialExplicitFullWorkspaceBitBudget
      p G G Jr
  let Wweight :=
    mordellRemainderWeightStreamExplicitWorkspaceBitBudget
      p P Q vn vd Jr
  Wtable + Wweight +
    mordellGFxMulRWorkspaceExplicitBitBudget p Wtable Wweight +
    (mordellGFxMulBitBudget Wtable Wweight + mordellNatBitWidth Jr)

/-- The explicit polynomial Wrem envelope is exactly the new envelope:
the reciprocal-rate stream normalization is definitionally justified by
the exact power-of-two bit-width identities. -/
theorem mordellRemainderFullExplicitPolynomialWorkspaceBitBudget_eq_explicit
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullExplicitPolynomialWorkspaceBitBudget
        p P Q sn sd vn vd Jr =
      mordellRemainderFullExplicitWorkspaceBitBudget
        p P Q sn sd vn vd Jr := by
  unfold mordellRemainderFullExplicitPolynomialWorkspaceBitBudget
    mordellRemainderFullExplicitWorkspaceBitBudget
  rw [mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget_eq_explicit]

/-- The original source-derived Wrem is bounded by the fully explicit
workspace with polynomial table growth and an explicit reciprocal-rate
chain. -/
theorem mordellRemainderFullWorkspaceBitBudget_le_fullyExplicit
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ≤
      mordellRemainderFullExplicitWorkspaceBitBudget
        p P Q sn sd vn vd Jr := by
  rw [← mordellRemainderFullExplicitPolynomialWorkspaceBitBudget_eq_explicit]
  exact mordellRemainderFullWorkspaceBitBudget_le_explicitPolynomial
    p P Q sn sd vn vd Jr

end ThreeTen
end DirichletDivisor
