module

public import DirichletDivisor.FrequencyLocalized.ThetaGeometricPairFixedPoint
public import DirichletDivisor.FrequencyLocalized.ThetaEvalFixedPointConcreteStep

@[expose] public section

set_option linter.style.whitespace false

/-!
# Structural rounded-product count for the concrete theta evaluator

This file counts only calls to the rounded Gaussian product primitive
GFx.mulR. Exact Gaussian additions, subtractions, conjugation and
coordinate rotations are not charged as rounded products. Integer
division, Machin-pi construction, and the inner E/remainder programs have
separate bit-cost requirements and are deliberately not hidden in this
count.

The zero-quadratic geometric leaf is binary: each even update uses two
rounded products and each odd update uses at most one more. The rational
unit-phase seed is expIwide. Its expIpow4 constructor contains four
syntactic occurrences of expI (each with q+6 Horner products), plus three
rounded products in the squaring/final-product expression. We count all four
occurrences rather than assuming common-subexpression elimination. Thus the
geometric leaf's rounded-product count is at most
4 * (q + 6) + 3 + 3 * (Nat.log 2 n + 1).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Structural count of rounded products in the recursive binary geometric
pair. A doubling uses two products; an odd append uses one additional one. -/
def thetaGeometricPairFxMulCount : ℕ → ℕ
  | 0 => 0
  | n + 1 =>
      thetaGeometricPairFxMulCount ((n + 1) / 2) +
        2 + if (n + 1) % 2 = 0 then 0 else 1
termination_by n => n
decreasing_by
  exact Nat.div_lt_self (by omega) (by omega)

/-- The defining one-step operation count. -/
theorem thetaGeometricPairFxMulCount_succ (n : ℕ) :
    thetaGeometricPairFxMulCount (n + 1) =
      thetaGeometricPairFxMulCount ((n + 1) / 2) +
        2 + if (n + 1) % 2 = 0 then 0 else 1 := by
  simp [thetaGeometricPairFxMulCount]

/-- At most three rounded products are used per binary recursion level. -/
theorem thetaGeometricPairFxMulCount_le (f n : ℕ) (hn : n < 2 ^ f) :
    thetaGeometricPairFxMulCount n ≤ 3 * f := by
  induction f generalizing n with
  | zero =>
      have h0 : n = 0 := by simpa using hn
      subst h0
      simp [thetaGeometricPairFxMulCount]
  | succ f ih =>
      cases n with
      | zero =>
          simp [thetaGeometricPairFxMulCount]
      | succ n =>
          have h2 : n + 1 < 2 ^ f * 2 := by
            rw [pow_succ] at hn
            exact hn
          have hm : (n + 1) / 2 < 2 ^ f := by omega
          have hprev := ih ((n + 1) / 2) hm
          rw [thetaGeometricPairFxMulCount_succ]
          split_ifs <;> omega

/-- The geometric pair therefore uses at most three rounded products per
bit of the input length. -/
theorem thetaGeometricPairFxMulCount_le_log (n : ℕ) :
    thetaGeometricPairFxMulCount n ≤ 3 * (Nat.log 2 n + 1) :=
  thetaGeometricPairFxMulCount_le (Nat.log 2 n + 1) n
    (Nat.lt_pow_succ_log_self (by norm_num) n)

/-- Rounded-product count for the rational phase seed followed by the binary
geometric pair. expIwide q uses q+6 Horner products and three products
in the two-squaring wide-range extension. -/
def thetaFixedPointGeometricLeafMulCount (q n : ℕ) : ℕ :=
  4 * (q + 6) + 3 + thetaGeometricPairFxMulCount n

/-- Logarithmic rounded-product count for the concrete rational geometric
leaf. This excludes the integer arithmetic constructing its rational phase
angle and the piFx word. -/
theorem thetaFixedPointGeometricLeafMulCount_le (q n : ℕ) :
    thetaFixedPointGeometricLeafMulCount q n ≤
      4 * (q + 6) + 3 + 3 * (Nat.log 2 n + 1) := by
  unfold thetaFixedPointGeometricLeafMulCount
  exact Nat.add_le_add_left (thetaGeometricPairFxMulCount_le_log n)
    (4 * (q + 6) + 3)

/-- The boundary-term assembly constructor has two visible rounded products:
phase times kernel word, then multiplication by the exact I/2 word. This
does not include the computation of the boundary phase itself. -/
def thetaBoundaryTermFxRoundedMulCount : ℕ := 2

/-- One complete concrete shortening step has five top-level assembly products:
one prefactor product and two products in each of the two boundary-term
constructors. The internal prefactor/boundary phase words are excluded. -/
def thetaEvalFixedPointStepOuterRoundedMulCount : ℕ :=
  1 + 2 * thetaBoundaryTermFxRoundedMulCount

theorem thetaEvalFixedPointStepOuterRoundedMulCount_eq :
    thetaEvalFixedPointStepOuterRoundedMulCount = 5 := by
  norm_num [thetaEvalFixedPointStepOuterRoundedMulCount,
    thetaBoundaryTermFxRoundedMulCount]

/-- Across the logarithmic-fuel recursion, the outer fixed-point arithmetic
uses at most five rounded products per shortening level. This does not count
the actual Mordell kernel, E streams, remainder tables, or signed-shift words. -/
theorem thetaEvalFixedPointOuterRoundedMulCount_le (n : ℕ) :
    (Nat.log 2 n + 1) * thetaEvalFixedPointStepOuterRoundedMulCount =
      5 * (Nat.log 2 n + 1) := by
  rw [thetaEvalFixedPointStepOuterRoundedMulCount_eq]
  exact Nat.mul_comm _ _

end ThreeTen
end DirichletDivisor
