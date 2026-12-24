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
  have hlog : Nat.log 2 (n + 1) ≤ n + 1 :=
    Nat.log_le_self (by norm_num)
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

end ThreeTen
end DirichletDivisor
