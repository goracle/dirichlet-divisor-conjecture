module

public import DirichletDivisor.FrequencyLocalized.MordellWeightScheduleP
public import DirichletDivisor.FrequencyLocalized.MordellCoefTableErrorClosed
public import DirichletDivisor.FrequencyLocalized.MordellBoundaryConcreteFixedPoint

@[expose] public section

set_option linter.style.whitespace false

/-!
# The remainder part of the half-line error, at the schedule

`Jr · (2^-p + cb · ns + (Bc + cb) · we) + RerrBd` is bounded by monotone substitution of the scheduled
bounds `cb ≤ cb0` (table), `ns ≤ Jr` (weight norms), `Bc ≤ B`, `we ≤ we0` (weight error sum),
`RerrBd ≤ re0`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mordellHalfRemainderPart_le
    (p Jr : ℕ) (cb ns Bc we re cb0 B we0 re0 : ℝ) (hcb0 : 0 ≤ cb) (hns0 : 0 ≤ ns) (hBc0 : 0 ≤ Bc)
    (hwe0 : 0 ≤ we) (hcb : cb ≤ cb0) (hns : ns ≤ Jr) (hBc : Bc ≤ B) (hwe : we ≤ we0)
    (hre : re ≤ re0) :
    (Jr : ℝ) * (1 / 2 ^ p + cb * ns + (Bc + cb) * we) + re ≤
      (Jr : ℝ) * (1 / 2 ^ p + cb0 * Jr + (B + cb0) * we0) + re0 := by
  have hJ : (0 : ℝ) ≤ Jr := Nat.cast_nonneg Jr
  have h1 : cb * ns ≤ cb0 * Jr := mul_le_mul hcb hns hns0 (le_trans hcb0 hcb)
  have h2 : (Bc + cb) * we ≤ (B + cb0) * we0 :=
    mul_le_mul (add_le_add hBc hcb) hwe hwe0 (by linarith)
  have := mul_le_mul_of_nonneg_left (add_le_add (add_le_add_left h1 (1 / 2 ^ p)) h2) hJ
  linarith

end ThreeTen
end DirichletDivisor
