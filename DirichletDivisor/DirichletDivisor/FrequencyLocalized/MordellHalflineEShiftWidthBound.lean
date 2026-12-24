module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineESelectorCutoffWidthSum

@[expose] public section

set_option linter.style.whitespace false

/-
# Shift-cap width and the entire-series initial square-root workspace

The half-line shift cap is the natural number
  M = 2*|u_n| + (2*K+1)*u_d.
This module bounds its binary width directly by the widths of the original
numerator, denominator, and shift limit. It then propagates that estimate
through the two square-root constructors and all radicand-product words
in the entire-series E initial workspace.

The result removes the derived M from that constructor workspace: only
the original rational input widths and the outer shift limit remain.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Width of the exact shifted-numerator cap -/

/-- Width of the shift cap in terms of the original input widths. -/
def mordellHalflineEShiftNumeratorWidthBudget
    (un : ℤ) (ud K : ℕ) : ℕ :=
  mordellIntBitWidth un + mordellNatBitWidth ud +
    mordellNatBitWidth K + 9

/-- The exact shift cap has width at most the sum of the input widths. -/
theorem mordellHalflineShiftNumeratorParameterBound_bitWidth_le
    (un : ℤ) (ud K : ℕ) :
    mordellNatBitWidth
      (mordellHalflineShiftNumeratorParameterBound un ud K) ≤
    mordellHalflineEShiftNumeratorWidthBudget un ud K := by
  have h2 : mordellNatBitWidth 2 = 2 := by
    norm_num [mordellNatBitWidth]
  have h1 : mordellNatBitWidth 1 = 1 := by
    norm_num [mordellNatBitWidth]
  have h2un :
      mordellNatBitWidth (2 * un.natAbs) ≤
        2 + mordellIntBitWidth un := by
    calc
      mordellNatBitWidth (2 * un.natAbs) ≤
          mordellNatBitWidth 2 + mordellNatBitWidth un.natAbs :=
        mordellNatBitWidth_mul_le 2 un.natAbs
      _ = 2 + mordellIntBitWidth un := by
        rw [h2]
        rfl
  have h2K :
      mordellNatBitWidth (2 * K + 1) ≤
        mordellNatBitWidth K + 5 := by
    calc
      mordellNatBitWidth (2 * K + 1) ≤
          mordellNatBitWidth (2 * K) +
            mordellNatBitWidth 1 + 2 :=
        mordellNatBitWidth_add_le (2 * K) 1
      _ ≤ (2 + mordellNatBitWidth K) + 1 + 2 := by
        have h := mordellNatBitWidth_mul_le 2 K
        rw [h1]
        omega
      _ = mordellNatBitWidth K + 5 := by omega
  have hprod :
      mordellNatBitWidth ((2 * K + 1) * ud) ≤
        mordellNatBitWidth K + 5 + mordellNatBitWidth ud := by
    exact le_trans (mordellNatBitWidth_mul_le (2 * K + 1) ud)
      (Nat.add_le_add_right h2K _)
  unfold mordellHalflineShiftNumeratorParameterBound
    mordellHalflineEShiftNumeratorWidthBudget
  calc
    mordellNatBitWidth
        (2 * un.natAbs + (2 * K + 1) * ud) ≤
        mordellNatBitWidth (2 * un.natAbs) +
          mordellNatBitWidth ((2 * K + 1) * ud) + 2 :=
      mordellNatBitWidth_add_le _ _
    _ ≤ (2 + mordellIntBitWidth un) +
        (mordellNatBitWidth K + 5 + mordellNatBitWidth ud) + 2 := by
      omega
    _ ≤ mordellIntBitWidth un + mordellNatBitWidth ud +
        mordellNatBitWidth K + 9 := by omega

/-- The derived product M*sd also has width bounded by the original
shift-input widths plus the denominator width. -/
theorem mordellHalflineShiftNumeratorMulSd_bitWidth_le
    (un : ℤ) (ud K sd : ℕ) :
    mordellNatBitWidth
      (mordellHalflineShiftNumeratorParameterBound un ud K * sd) ≤
    mordellHalflineEShiftNumeratorWidthBudget un ud K +
      mordellNatBitWidth sd := by
  exact le_trans
    (mordellNatBitWidth_mul_le
      (mordellHalflineShiftNumeratorParameterBound un ud K) sd)
    (Nat.add_le_add_right
      (mordellHalflineShiftNumeratorParameterBound_bitWidth_le un ud K) _)

/-- Width of the squared shifted radicand (M*sd)^2. -/
theorem mordellHalflineShiftNumeratorSqMulSd_bitWidth_le
    (un : ℤ) (ud K sd : ℕ) :
    mordellNatBitWidth
      ((mordellHalflineShiftNumeratorParameterBound un ud K * sd) ^ 2) ≤
    2 * (mordellHalflineEShiftNumeratorWidthBudget un ud K +
      mordellNatBitWidth sd) := by
  exact le_trans
    (mordellNatBitWidth_sq_le
      (mordellHalflineShiftNumeratorParameterBound un ud K * sd))
    (Nat.mul_le_mul_left 2
      (mordellHalflineShiftNumeratorMulSd_bitWidth_le un ud K sd))

/-! ## A reusable explicit bound for sqrtRatFx workspace -/

/-- The sqrtRatFx constructor workspace is at most the sum of the
precision scale, numerator-product width, and divisor width. -/
theorem mordellSqrtRatFxWorkspaceBitBudget_le_sum
    (p n d : ℕ) :
    mordellSqrtRatFxWorkspaceBitBudget p n d ≤
      (2 * p + 1) +
        mordellNatBitWidth n * (2 * p + 1) +
        mordellNatBitWidth d := by
  unfold mordellSqrtRatFxWorkspaceBitBudget mordellNatMulBitBudget
  have hle : mordellNatBitWidth n ≤ mordellNatBitWidth n * (2 * p + 1) :=
    Nat.le_mul_of_pos_right _ (by omega)
  omega

/-! ## Expand both entire-series initial square-root constructors -/

/-- Explicit bound for the even initial square-root workspace. The only
non-precision operands are sn and sd. -/
def mordellHalflineEInitialEvenRootShiftWidthBudget
    (p snWidth sdWidth : ℕ) : ℕ :=
  (2 * p + 1) + sdWidth * (2 * p + 1) + 3 + snWidth

/-- Explicit bound for the odd initial square-root workspace after
replacing M by its bit-width budget. -/
def mordellHalflineEInitialOddRootShiftWidthBudget
    (p shiftWidth vdWidth snWidth sdWidth : ℕ) : ℕ :=
  (2 * p + 1) +
    (2 * (shiftWidth + sdWidth)) * (2 * p + 1) +
    2 + 2 * (vdWidth + snWidth)

/-- Complete initial square-root/radicand workspace envelope, with the
shift cap represented only by its binary-width budget. -/
def mordellHalflineEInitialShiftWidthEnvelope
    (p shiftWidth vdWidth snWidth sdWidth : ℕ) : ℕ :=
  mordellHalflineEInitialEvenRootShiftWidthBudget p snWidth sdWidth +
    mordellHalflineEInitialOddRootShiftWidthBudget
      p shiftWidth vdWidth snWidth sdWidth +
    (shiftWidth + sdWidth) +
    (vdWidth + snWidth) +
    2 * (vdWidth + snWidth)

/-- The actual entire-series initial workspace is bounded by the
explicit expression in the shift-cap width and primitive denominator
widths. -/
theorem mordellEntireEInitialWorkspaceBitBudget_le_shiftWidthEnvelope
    (p M vd sn sd : ℕ) :
    mordellEntireEInitialWorkspaceBitBudget p M vd sn sd ≤
      mordellHalflineEInitialShiftWidthEnvelope
        p (mordellNatBitWidth M) (mordellNatBitWidth vd)
        (mordellNatBitWidth sn) (mordellNatBitWidth sd) := by
  have h2 : mordellNatBitWidth 2 = 2 := by
    norm_num [mordellNatBitWidth]
  have h4 : mordellNatBitWidth 4 = 3 := by
    norm_num [mordellNatBitWidth]
  have h4sn :
      mordellNatBitWidth (4 * sn) ≤ 3 + mordellNatBitWidth sn := by
    calc
      mordellNatBitWidth (4 * sn) ≤
          mordellNatBitWidth 4 + mordellNatBitWidth sn :=
        mordellNatBitWidth_mul_le 4 sn
      _ = 3 + mordellNatBitWidth sn := by rw [h4]
  have hMsd :
      mordellNatBitWidth (M * sd) ≤
        mordellNatBitWidth M + mordellNatBitWidth sd :=
    mordellNatBitWidth_mul_le M sd
  have hMsdSq :
      mordellNatBitWidth ((M * sd) ^ 2) ≤
        2 * (mordellNatBitWidth M + mordellNatBitWidth sd) := by
    exact le_trans (mordellNatBitWidth_sq_le (M * sd))
      (Nat.mul_le_mul_left 2 hMsd)
  have hvdsn :
      mordellNatBitWidth (vd * sn) ≤
        mordellNatBitWidth vd + mordellNatBitWidth sn :=
    mordellNatBitWidth_mul_le vd sn
  have hvdsnSq :
      mordellNatBitWidth ((vd * sn) ^ 2) ≤
        2 * (mordellNatBitWidth vd + mordellNatBitWidth sn) := by
    exact le_trans (mordellNatBitWidth_sq_le (vd * sn))
      (Nat.mul_le_mul_left 2 hvdsn)
  have hoddDivisor :
      mordellNatBitWidth (2 * (vd * sn) ^ 2) ≤
        2 + 2 * (mordellNatBitWidth vd + mordellNatBitWidth sn) := by
    calc
      mordellNatBitWidth (2 * (vd * sn) ^ 2) ≤
          mordellNatBitWidth 2 +
            mordellNatBitWidth ((vd * sn) ^ 2) :=
        mordellNatBitWidth_mul_le 2 ((vd * sn) ^ 2)
      _ ≤ 2 + 2 * (mordellNatBitWidth vd + mordellNatBitWidth sn) := by
        rw [h2]
        exact Nat.add_le_add_left hvdsnSq 2
  have hEven :
      mordellSqrtRatFxWorkspaceBitBudget p sd (4 * sn) ≤
        mordellHalflineEInitialEvenRootShiftWidthBudget
          p (mordellNatBitWidth sn) (mordellNatBitWidth sd) := by
    calc
      _ ≤ (2 * p + 1) +
          mordellNatBitWidth sd * (2 * p + 1) +
          mordellNatBitWidth (4 * sn) :=
        mordellSqrtRatFxWorkspaceBitBudget_le_sum p sd (4 * sn)
      _ ≤ mordellHalflineEInitialEvenRootShiftWidthBudget
          p (mordellNatBitWidth sn) (mordellNatBitWidth sd) := by
        unfold mordellHalflineEInitialEvenRootShiftWidthBudget
        omega
  have hOdd :
      mordellSqrtRatFxWorkspaceBitBudget p ((M * sd) ^ 2)
        (2 * (vd * sn) ^ 2) ≤
        mordellHalflineEInitialOddRootShiftWidthBudget
          p (mordellNatBitWidth M) (mordellNatBitWidth vd)
            (mordellNatBitWidth sn) (mordellNatBitWidth sd) := by
    calc
      _ ≤ (2 * p + 1) +
          mordellNatBitWidth ((M * sd) ^ 2) * (2 * p + 1) +
          mordellNatBitWidth (2 * (vd * sn) ^ 2) :=
        mordellSqrtRatFxWorkspaceBitBudget_le_sum
          p ((M * sd) ^ 2) (2 * (vd * sn) ^ 2)
      _ ≤ mordellHalflineEInitialOddRootShiftWidthBudget
          p (mordellNatBitWidth M) (mordellNatBitWidth vd)
            (mordellNatBitWidth sn) (mordellNatBitWidth sd) := by
        have hmul := Nat.mul_le_mul_right (2 * p + 1) hMsdSq
        unfold mordellHalflineEInitialOddRootShiftWidthBudget
        omega
  have hInitialSum :=
    mordellEntireEInitialWorkspaceBitBudget_le_sum p M vd sn sd
  have hRawMsd :
      mordellNatBitWidth (M * sd) ≤
        mordellNatBitWidth M + mordellNatBitWidth sd := hMsd
  have hRawVdsn :
      mordellNatBitWidth (vd * sn) ≤
        mordellNatBitWidth vd + mordellNatBitWidth sn := hvdsn
  have hRawVdsnSq :
      mordellNatBitWidth ((vd * sn) ^ 2) ≤
        2 * (mordellNatBitWidth vd + mordellNatBitWidth sn) := hvdsnSq
  unfold mordellHalflineEWorkspaceEntireInitialSumBudget at hInitialSum
  unfold mordellHalflineEInitialShiftWidthEnvelope
  omega

/-- The entire-series initial workspace over the actual half-line shift
cap is bounded only in terms of the original numerator, denominator,
and shift-limit widths. -/
theorem mordellEntireEInitialWorkspaceBitBudget_le_shiftInputs
    (p : ℕ) (un : ℤ) (ud K vd sn sd : ℕ) :
    mordellEntireEInitialWorkspaceBitBudget p
      (mordellHalflineShiftNumeratorParameterBound un ud K)
      vd sn sd ≤
    mordellHalflineEInitialShiftWidthEnvelope p
      (mordellHalflineEShiftNumeratorWidthBudget un ud K)
      (mordellNatBitWidth vd) (mordellNatBitWidth sn)
      (mordellNatBitWidth sd) := by
  calc
    _ ≤ mordellHalflineEInitialShiftWidthEnvelope p
        (mordellNatBitWidth
          (mordellHalflineShiftNumeratorParameterBound un ud K))
        (mordellNatBitWidth vd) (mordellNatBitWidth sn)
        (mordellNatBitWidth sd) :=
      mordellEntireEInitialWorkspaceBitBudget_le_shiftWidthEnvelope
        p (mordellHalflineShiftNumeratorParameterBound un ud K)
        vd sn sd
    _ ≤ mordellHalflineEInitialShiftWidthEnvelope p
        (mordellHalflineEShiftNumeratorWidthBudget un ud K)
        (mordellNatBitWidth vd) (mordellNatBitWidth sn)
        (mordellNatBitWidth sd) := by
      have hM :=
        mordellHalflineShiftNumeratorParameterBound_bitWidth_le un ud K
      have hsum := Nat.add_le_add_right hM (mordellNatBitWidth sd)
      have hdouble :=
        Nat.mul_le_mul_left 2 hsum
      have hdouble' :=
        Nat.mul_le_mul_right (2 * p + 1) hdouble
      unfold mordellHalflineEInitialShiftWidthEnvelope
        mordellHalflineEInitialEvenRootShiftWidthBudget
        mordellHalflineEInitialOddRootShiftWidthBudget
      omega

end ThreeTen
end DirichletDivisor
