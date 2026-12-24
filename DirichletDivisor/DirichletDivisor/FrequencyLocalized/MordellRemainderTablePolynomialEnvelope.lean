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

end ThreeTen
end DirichletDivisor
