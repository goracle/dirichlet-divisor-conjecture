module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderFullWorkspaceBitWidth
public import DirichletDivisor.FrequencyLocalized.MordellPiWordOperationCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Literal operation audit for the low-mode remainder constructors

This module opens up the constructor envelopes used by the half-line
bit-cost ledger. It counts each literal power/factorial chain by its
number of integer multiplications, each product node once, and each
rdivG by its four signed-integer primitives.

There is deliberately no memoization: every H/G constructor pays for its
own piFx computation, and every weight index pays for its own piFx and
ratInvRe construction. The persistent coefficient table's call pattern
is reflected exactly (one g word per stage, and all h words in each
triangular convolution row). A simple Jr^2 upper bound is used for the
number of H calls, avoiding any dependence on a hidden triangular-sum
simplifier.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Per-word H and G coefficient input costs -/

/-- Literal operation envelope for the H_j constructor.

The power/factorial work is j multiplications for piHat^j, P*j
multiplications for 2^(P*j), and j multiplications for j!.
The denominator product, scale-p numerator product, and rounded
division contribute 1+1+4. The final six-operation allowance covers
j/2, the parity test, the phase index reduction and branch selection. -/
def mordellHLiteralInputPrimitiveOperations
    (p P j : ℕ) : ℕ :=
  mordellPiConstructionPrimitiveOperations P +
    j + P * j + j + 1 + p + 1 + 4 + 6

/-- Literal operation envelope for the G_(2k) constructor, where
k=floor(j/2). It charges the five k-length power/factorial chains,
the P*k dyadic chain, two numerator products, two denominator products,
one scale product, rdivG, and parity/index arithmetic. -/
def mordellGLiteralInputPrimitiveOperations
    (p P j : ℕ) : ℕ :=
  let k := j / 2
  mordellPiConstructionPrimitiveOperations P +
    5 * k + P * k + 2 + 2 + p + 1 + 4 + 3

/-- The existing H/G input-operation envelope is the common upper bound
for either literal coefficient-input constructor at every j≤Jr. -/
theorem mordellHLiteralInputPrimitiveOperations_le
    (p P Jr j : ℕ) (hj : j ≤ Jr) :
    mordellHLiteralInputPrimitiveOperations p P j ≤
      mordellCoefInputWordPrimitiveOperationEnvelope p P Jr := by
  unfold mordellHLiteralInputPrimitiveOperations
    mordellCoefInputWordPrimitiveOperationEnvelope
  have hPj : P * j ≤ P * Jr := Nat.mul_le_mul_left P hj
  have h2j : 2 * j ≤ 2 * Jr := Nat.mul_le_mul_left 2 hj
  omega

theorem mordellGLiteralInputPrimitiveOperations_le
    (p P Jr j : ℕ) (hj : j ≤ Jr) :
    mordellGLiteralInputPrimitiveOperations p P j ≤
      mordellCoefInputWordPrimitiveOperationEnvelope p P Jr := by
  unfold mordellGLiteralInputPrimitiveOperations
    mordellCoefInputWordPrimitiveOperationEnvelope
  dsimp only
  have hk : j / 2 ≤ Jr := by omega
  have hPk : P * (j / 2) ≤ P * Jr := Nat.mul_le_mul_left P hk
  have h5k : 5 * (j / 2) ≤ 5 * Jr := Nat.mul_le_mul_left 5 hk
  omega

/-! ## The exact constructor-call pattern of the persistent table -/

/-- Gaussian input calls: the initial g_0 and one g_(n+1) per row. -/
def mordellRemainderGaussianLiteralInputOperations
    (p P Jr : ℕ) : ℕ :=
  ∑ j ∈ Finset.range (Jr + 1),
    mordellGLiteralInputPrimitiveOperations p P j

/-- Cosh input calls: stage n requests h_1,...,h_(n+1). -/
def mordellRemainderCoshLiteralInputOperations
    (p P Jr : ℕ) : ℕ :=
  ∑ n ∈ Finset.range Jr,
    ∑ i ∈ Finset.range (n + 1),
      mordellHLiteralInputPrimitiveOperations p P (i + 1)

/-- Exact literal H/G constructor count in the persistent table. -/
def mordellRemainderCoefficientLiteralInputOperations
    (p P Jr : ℕ) : ℕ :=
  mordellRemainderGaussianLiteralInputOperations p P Jr +
    mordellRemainderCoshLiteralInputOperations p P Jr

/-- Gaussian input constructors are bounded by the number of actual
Gaussian calls times the common per-word envelope. -/
theorem mordellRemainderGaussianLiteralInputOperations_le
    (p P Jr : ℕ) :
    mordellRemainderGaussianLiteralInputOperations p P Jr ≤
      (Jr + 1) *
        mordellCoefInputWordPrimitiveOperationEnvelope p P Jr := by
  unfold mordellRemainderGaussianLiteralInputOperations
  calc
    _ ≤ ∑ j ∈ Finset.range (Jr + 1),
        mordellCoefInputWordPrimitiveOperationEnvelope p P Jr := by
      apply Finset.sum_le_sum
      intro j hj
      exact mordellGLiteralInputPrimitiveOperations_le
        p P Jr j (by simp only [Finset.mem_range] at hj; omega)
    _ = (Jr + 1) *
        mordellCoefInputWordPrimitiveOperationEnvelope p P Jr := by
      simp [Finset.sum_const, Finset.card_range]

/-- The triangular H-call stream is bounded by Jr^2 constructor calls:
there are Jr rows, and each row requests at most Jr H words. -/
theorem mordellRemainderCoshLiteralInputOperations_le
    (p P Jr : ℕ) :
    mordellRemainderCoshLiteralInputOperations p P Jr ≤
      Jr ^ 2 * mordellCoefInputWordPrimitiveOperationEnvelope p P Jr := by
  unfold mordellRemainderCoshLiteralInputOperations
  calc
    _ ≤ ∑ n ∈ Finset.range Jr,
        ∑ i ∈ Finset.range (n + 1),
          mordellCoefInputWordPrimitiveOperationEnvelope p P Jr := by
      apply Finset.sum_le_sum
      intro n hn
      apply Finset.sum_le_sum
      intro i hi
      have hn' : n < Jr := Finset.mem_range.mp hn
      have hi' : i < n + 1 := Finset.mem_range.mp hi
      exact mordellHLiteralInputPrimitiveOperations_le
        p P Jr (i + 1) (by omega)
    _ ≤ ∑ n ∈ Finset.range Jr,
        Jr * mordellCoefInputWordPrimitiveOperationEnvelope p P Jr := by
      apply Finset.sum_le_sum
      intro n hn
      have hn' : n < Jr := Finset.mem_range.mp hn
      calc
        _ ≤ ∑ i ∈ Finset.range (n + 1),
            mordellCoefInputWordPrimitiveOperationEnvelope p P Jr := le_rfl
        _ = (n + 1) *
            mordellCoefInputWordPrimitiveOperationEnvelope p P Jr := by
          simp [Finset.sum_const, Finset.card_range]
        _ ≤ Jr * mordellCoefInputWordPrimitiveOperationEnvelope p P Jr :=
          Nat.mul_le_mul_right _ (by omega)
    _ = Jr ^ 2 *
        mordellCoefInputWordPrimitiveOperationEnvelope p P Jr := by
      simp [Finset.sum_const, Finset.card_range]
      ring

/-- Aggregate constructor cost for all literal H/G calls is bounded by
(Jr+1+Jr^2) times the common per-word envelope. -/
theorem mordellRemainderCoefficientLiteralInputOperations_le
    (p P Jr : ℕ) :
    mordellRemainderCoefficientLiteralInputOperations p P Jr ≤
      (Jr + 1 + Jr ^ 2) *
        mordellCoefInputWordPrimitiveOperationEnvelope p P Jr := by
  unfold mordellRemainderCoefficientLiteralInputOperations
  calc
    _ ≤
        (Jr + 1) *
          mordellCoefInputWordPrimitiveOperationEnvelope p P Jr +
        Jr ^ 2 *
          mordellCoefInputWordPrimitiveOperationEnvelope p P Jr :=
      Nat.add_le_add
        (mordellRemainderGaussianLiteralInputOperations_le p P Jr)
        (mordellRemainderCoshLiteralInputOperations_le p P Jr)
    _ = _ := by ring

/-! ## Literal reciprocal-rate and factorial weight constructor -/

/-- Cost of the non-rounded constructor at weight index j.

The ratInvRe part after piFx is available is the established
p+P+2Q+12 ledger. The remaining terms are the piFx construction itself,
the second coordinate negation, j! (j multiplications), 2^p (p
multiplications), and the factorial-scale product. -/
def mordellRemainderWeightLiteralConstructorPrimitiveOperations
    (p P Q j : ℕ) : ℕ :=
  mordellPiConstructionPrimitiveOperations P +
    mordellRatInvReConstructorPrimitiveOperations p P Q +
    p + j + 1 + 1

/-- The source-level weight constructor is bounded by the already
registered per-index envelope whenever j≤Jr. -/
theorem mordellRemainderWeightLiteralConstructorPrimitiveOperations_le
    (p P Q Jr j : ℕ) (hj : j ≤ Jr) :
    mordellRemainderWeightLiteralConstructorPrimitiveOperations p P Q j ≤
      mordellRemainderWeightConstructorPrimitiveOperationEnvelope
        p P Q Jr := by
  unfold mordellRemainderWeightLiteralConstructorPrimitiveOperations
    mordellRemainderWeightConstructorPrimitiveOperationEnvelope
    mordellRatInvReConstructorPrimitiveOperations
  omega

/-- The literal per-index weight-constructor stream, with one independent
ratInvFx/piFx construction for every j<Jr. -/
def mordellRemainderWeightLiteralConstructorOperations
    (p P Q Jr : ℕ) : ℕ :=
  ∑ j ∈ Finset.range Jr,
    mordellRemainderWeightLiteralConstructorPrimitiveOperations p P Q j

theorem mordellRemainderWeightLiteralConstructorOperations_le
    (p P Q Jr : ℕ) :
    mordellRemainderWeightLiteralConstructorOperations p P Q Jr ≤
      Jr * mordellRemainderWeightConstructorPrimitiveOperationEnvelope
        p P Q Jr := by
  unfold mordellRemainderWeightLiteralConstructorOperations
  calc
    _ ≤ ∑ j ∈ Finset.range Jr,
        mordellRemainderWeightConstructorPrimitiveOperationEnvelope
          p P Q Jr := by
      apply Finset.sum_le_sum
      intro j hj
      exact mordellRemainderWeightLiteralConstructorPrimitiveOperations_le
        p P Q Jr j (by simp only [Finset.mem_range] at hj; omega)
    _ = Jr * mordellRemainderWeightConstructorPrimitiveOperationEnvelope
        p P Q Jr := by
      simp [Finset.sum_const, Finset.card_range]

/-! ## Fully audited source-level remainder operation count -/

/-- Literal source-level remainder operation count: the rounded-product
and exact-add/sub core, plus all H/G coefficient inputs, plus every
independent reciprocal-rate/factorial constructor. -/
def mordellRemainderLiteralSourcePrimitiveOperations
    (p P Q Jr : ℕ) : ℕ :=
  mordellRemainderTableAndWeightPrimitiveOperations Jr +
    mordellRemainderCoefficientLiteralInputOperations p P Jr +
    mordellRemainderWeightLiteralConstructorOperations p P Q Jr

/-- Safe aggregate operation envelope for the literal remainder source.
It uses Jr^2 as a simple upper bound on the number of triangular H calls;
all constructor terms are now expanded into their arithmetic components. -/
def mordellRemainderLiteralSourcePrimitiveOperationEnvelope
    (p P Q Jr : ℕ) : ℕ :=
  (17 * Jr ^ 2 + 53 * Jr) +
    (Jr + 1 + Jr ^ 2) *
      mordellCoefInputWordPrimitiveOperationEnvelope p P Jr +
    Jr * mordellRemainderWeightConstructorPrimitiveOperationEnvelope
      p P Q Jr

/-- The literal constructor-operation count is bounded by the explicit
source-level remainder envelope. -/
theorem mordellRemainderLiteralSourcePrimitiveOperations_le
    (p P Q Jr : ℕ) :
    mordellRemainderLiteralSourcePrimitiveOperations p P Q Jr ≤
      mordellRemainderLiteralSourcePrimitiveOperationEnvelope
        p P Q Jr := by
  unfold mordellRemainderLiteralSourcePrimitiveOperations
    mordellRemainderLiteralSourcePrimitiveOperationEnvelope
  have hcore :=
    mordellRemainderTableAndWeightPrimitiveOperations_eq Jr
  rw [hcore]
  exact Nat.add_le_add
    (Nat.add_le_add_left
      (mordellRemainderCoefficientLiteralInputOperations_le p P Jr) _)
    (mordellRemainderWeightLiteralConstructorOperations_le p P Q Jr)

/-- Elementary polynomial bound after replacing the literal Machin pi
cost by its explicit 8P^2+10P+3 envelope. -/
def mordellRemainderPolynomialOperationEnvelope
    (p P Q Jr : ℕ) : ℕ :=
  (17 * Jr ^ 2 + 53 * Jr) +
    (Jr + 1 + Jr ^ 2) *
      (8 * P ^ 2 + 10 * P + 3 + P * Jr + 5 * Jr + p + 12) +
    Jr * (8 * P ^ 2 + 10 * P + 3 + 3 * p + P + 2 * Q + Jr + 14)

theorem mordellRemainderLiteralSourcePrimitiveOperations_le_polynomial
    (p P Q Jr : ℕ) :
    mordellRemainderLiteralSourcePrimitiveOperations p P Q Jr ≤
      mordellRemainderPolynomialOperationEnvelope p P Q Jr := by
  have hpi := mordellPiConstructionPrimitiveOperations_le P
  have hcoef :
      mordellCoefInputWordPrimitiveOperationEnvelope p P Jr ≤
        8 * P ^ 2 + 10 * P + 3 + P * Jr + 5 * Jr + p + 12 := by
    unfold mordellCoefInputWordPrimitiveOperationEnvelope
    omega
  have hweight :
      mordellRemainderWeightConstructorPrimitiveOperationEnvelope
        p P Q Jr ≤
        8 * P ^ 2 + 10 * P + 3 + 3 * p + P + 2 * Q + Jr + 14 := by
    unfold mordellRemainderWeightConstructorPrimitiveOperationEnvelope
    omega
  have hmain := mordellRemainderLiteralSourcePrimitiveOperations_le p P Q Jr
  have h2 : mordellRemainderLiteralSourcePrimitiveOperationEnvelope p P Q Jr ≤
      mordellRemainderPolynomialOperationEnvelope p P Q Jr := by
    unfold mordellRemainderLiteralSourcePrimitiveOperationEnvelope
      mordellRemainderPolynomialOperationEnvelope
    have h3 := Nat.mul_le_mul_left (Jr + 1 + Jr ^ 2) hcoef
    have h4 := Nat.mul_le_mul_left Jr hweight
    exact Nat.add_le_add (Nat.add_le_add_left h3 _) h4
  exact hmain.trans h2

/-! ## Schoolbook bit cost at the explicit remainder workspace -/

/-- The literal-source schoolbook cost at the concrete Wrem derived from
all coefficient, reciprocal-rate, factorial, product and sum temporaries. -/
def mordellRemainderLiteralSourceSchoolbookBitCost
    (Cword p P Q sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderLiteralSourcePrimitiveOperations p P Q Jr *
    (Cword *
      (mordellRemainderFullWorkspaceBitBudget
        p P Q sn sd vn vd Jr) ^ 2)

/-- The concrete remainder schoolbook cost is bounded by the polynomial
constructor/core envelope times Cword*Wrem^2. -/
theorem mordellRemainderLiteralSourceSchoolbookBitCost_le
    (Cword p P Q sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderLiteralSourceSchoolbookBitCost
      Cword p P Q sn sd vn vd Jr ≤
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
  unfold mordellRemainderLiteralSourceSchoolbookBitCost
  calc
    _ ≤ mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        (Cword *
          (mordellRemainderFullWorkspaceBitBudget
            p P Q sn sd vn vd Jr) ^ 2) :=
      Nat.mul_le_mul_right _
        (mordellRemainderLiteralSourcePrimitiveOperations_le_polynomial
          p P Q Jr)
    _ = _ := by ring


/-! ## Combined half-line and literal remainder schoolbook bound -/

/-- Combined source-level bit cost for the exact positive/reflected
half-line E sample streams and the literal persistent remainder program. -/
def mordellHalfAndRemainderLiteralSourceSchoolbookBitCost
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ)
    (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellHalfBothEStreamsFullSchoolbookBitCost
    Cword p P Q m N sn sd un ud K +
  mordellRemainderLiteralSourceSchoolbookBitCost
    Cword p P Q sn sd vn vd Jr

/-- Integrated low-mode half-line/remainder bit-cost estimate. The E
stream part retains the exact sample-specific branches and workspaces;
the remainder part uses the fully derived concrete Wrem and the explicit
polynomial constructor/core operation envelope. -/
theorem mordellHalfAndRemainderLiteralSourceSchoolbookBitCost_le
    (Cword p P Q m N sn sd : ℕ) (un : ℤ) (ud K : ℕ)
    (vn : ℤ) (vd Jr : ℕ) :
    mordellHalfAndRemainderLiteralSourceSchoolbookBitCost
      Cword p P Q m N sn sd un ud K vn vd Jr ≤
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
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
  unfold mordellHalfAndRemainderLiteralSourceSchoolbookBitCost
  exact Nat.add_le_add
    (mordellHalfBothEStreamsFullSchoolbookBitCost_le
      Cword p P Q m N sn sd un ud K)
    (mordellRemainderLiteralSourceSchoolbookBitCost_le
      Cword p P Q sn sd vn vd Jr)


end ThreeTen
end DirichletDivisor
