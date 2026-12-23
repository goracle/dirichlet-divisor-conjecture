module

public import DirichletDivisor.FrequencyLocalized.FixedPointUnitPhase
public import DirichletDivisor.FrequencyLocalized.ThetaZeroLeaf
public import DirichletDivisor.FrequencyLocalized.ThetaEvalFixedPointConcreteStep
public import DirichletDivisor.FrequencyLocalized.ThetaEvalFixedPointConcreteRecursion

@[expose] public section

set_option linter.style.whitespace false

/-!
# Division-free binary fixed-point evaluation of a geometric theta leaf

The zero-quadratic theta sum is a finite geometric power sum. Rather than
divide by unitPhase z - 1 (which becomes small for small rational z), this
module sets up a binary doubling evaluator for the pair

  (u^n, 1 + u + ... + u^(n-1)).

For n=2m, the exact update is
  (p,s) |-> (p^2, s(1+p));
for n=2m+1, append one final phase:
  (p,s) |-> (p^2 u, s(1+p)+p^2).

The fixed-point version uses only rounded Gaussian products and exact
Gaussian additions. In particular it has no division-by-small-denominator
failure mode and the recursion depth is logarithmic in n.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- One and zero represented at scale p. -/
def thetaGeomOneFx (p : ℕ) : GFx := ⟨(2 : ℤ) ^ p, 0⟩

/-- The fixed-point pair consisting of a power and its geometric partial sum. -/
structure ThetaGeometricPairFx where
  power : GFx
  sum : GFx

/-- Double a fixed-point geometric pair. -/
def thetaGeometricPairFxDouble (p : ℕ) (a : ThetaGeometricPairFx) :
    ThetaGeometricPairFx :=
  ⟨GFx.mulR p a.power a.power,
    GFx.mulR p a.sum (GFx.add (thetaGeomOneFx p) a.power)⟩

/-- Append one more phase after doubling. -/
def thetaGeometricPairFxOdd (p : ℕ) (unit : GFx)
    (doubled : ThetaGeometricPairFx) : ThetaGeometricPairFx :=
  ⟨GFx.mulR p doubled.power unit,
    GFx.add doubled.sum doubled.power⟩

/-- Binary fixed-point geometric pair, with at most logarithmically many
recursive levels. -/
noncomputable def thetaGeometricPairFx
    (p : ℕ) (unit : GFx) : ℕ → ThetaGeometricPairFx
  | 0 => ⟨thetaGeomOneFx p, GFx.gzero⟩
  | n + 1 =>
      let half := thetaGeometricPairFx p unit ((n + 1) / 2)
      let doubled := thetaGeometricPairFxDouble p half
      if (n + 1) % 2 = 0 then doubled
      else thetaGeometricPairFxOdd p unit doubled
termination_by n => n
decreasing_by
  exact Nat.div_lt_self (by omega) (by omega)

/-- Exact complex counterpart of the fixed-point pair. -/
noncomputable def thetaGeometricPairExact (z : ℝ) (n : ℕ) : ℂ × ℂ :=
  (unitPhase z ^ n, thetaSum n z 0)

/-- Exact even-length doubling identity, valid also at z=0. -/
theorem thetaGeometricPairExact_double (m : ℕ) (z : ℝ) :
    thetaGeometricPairExact z (2 * m) =
      (unitPhase z ^ m * unitPhase z ^ m,
        thetaSum m z 0 * (1 + unitPhase z ^ m)) := by
  apply Prod.ext
  · change unitPhase z ^ (2 * m) =
      unitPhase z ^ m * unitPhase z ^ m
    rw [show 2 * m = m * 2 by omega, pow_mul, pow_two]
  · change thetaSum (2 * m) z 0 =
      thetaSum m z 0 * (1 + unitPhase z ^ m)
    exact thetaSum_zero_double m z

/-- Exact odd-length update, valid also at z=0. -/
theorem thetaGeometricPairExact_odd (m : ℕ) (z : ℝ) :
    thetaGeometricPairExact z (2 * m + 1) =
      (unitPhase z ^ (2 * m) * unitPhase z,
        thetaSum (2 * m) z 0 + unitPhase z ^ (2 * m)) := by
  apply Prod.ext
  · change unitPhase z ^ (2 * m + 1) =
      unitPhase z ^ (2 * m) * unitPhase z
    rw [pow_succ]
  · change thetaSum (2 * m + 1) z 0 =
      thetaSum (2 * m) z 0 + unitPhase z ^ (2 * m)
    exact thetaSum_zero_odd m z

/-- The exact phase has unit magnitude, the key stability input for the
binary power/sum error recurrence. -/
theorem thetaGeomExactPhase_norm (z : ℝ) :
    ‖unitPhase z‖ = 1 := unitPhase_norm z

end ThreeTen
end DirichletDivisor
