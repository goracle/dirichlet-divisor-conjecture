module

public import DirichletDivisor.FrequencyLocalized.ThetaRationalPhase

@[expose] public section

set_option linter.style.whitespace false

/-!
# Centered rational representatives of Mordell boundary arguments

The actual kernel argument in a theta boundary term is rational whenever the
linear parameter and the quadratic parameter have their certified rational
representations. This module extracts that rational explicitly, then reduces
its numerator modulo the positive denominator to obtain a representative in
the interval [-1/2, 1/2] plus an exact integer shift.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The Mordell-kernel argument appearing in a theta boundary term. -/
noncomputable def mordellKernelBoundaryArg
    (boundaryM boundaryN : ℕ) (z τ : ℝ) : ℝ :=
  z + (2 * (boundaryN : ℝ) - 1) * τ -
    (boundaryM : ℝ) + 1 / 2

/-- The actual Mordell-boundary argument has a rational representation with
denominator at most 2*S*D. -/
theorem mordellKernelBoundaryArgRep_nonempty
    (S D boundaryM boundaryN : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) :
    Nonempty
      (ThetaPhaseRep (2 * S * D)
        (mordellKernelBoundaryArg boundaryM boundaryN z τ)) := by
  obtain ⟨r, s, hs, hsS, hzEq⟩ := hz
  obtain ⟨t, v, hv, hvD, hτEq⟩ := hτ
  have hsR : (0 : ℝ) < s := by exact_mod_cast hs
  have hvR : (0 : ℝ) < v := by exact_mod_cast hv
  let a : ℤ :=
    2 * r * (v : ℤ) +
      (s : ℤ) * t * (2 * (boundaryN : ℤ) - 1) -
      2 * (s : ℤ) * (v : ℤ) * (boundaryM : ℤ) +
      (s : ℤ) * (v : ℤ)
  let b : ℤ := ((2 * (s * v) : ℕ) : ℤ)
  have hbPos : 0 < b := by
    dsimp [b]
    exact_mod_cast
      (Nat.mul_pos (by norm_num : 0 < 2) (Nat.mul_pos hs hv))
  have hprod : s * v ≤ S * D := Nat.mul_le_mul hsS hvD
  have hprod2 : 2 * (s * v) ≤ 2 * (S * D) :=
    Nat.mul_le_mul_left 2 hprod
  have hbLe : b ≤ (2 * S * D : ℤ) := by
    dsimp [b]
    exact_mod_cast (by simpa [Nat.mul_assoc] using hprod2)
  refine ⟨⟨a, b, hbPos, hbLe, ?_⟩⟩
  dsimp [mordellKernelBoundaryArg, a, b]
  rw [hzEq, hτEq]
  push_cast
  field_simp [ne_of_gt hsR, ne_of_gt hvR]
  <;> ring

/-- Chosen rational representation of the actual theta-boundary kernel
argument. -/
noncomputable def mordellKernelBoundaryArgRep
    (S D boundaryM boundaryN : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) :
    ThetaPhaseRep (2 * S * D)
      (mordellKernelBoundaryArg boundaryM boundaryN z τ) :=
  Classical.choice
    (mordellKernelBoundaryArgRep_nonempty
      S D boundaryM boundaryN z τ hz hτ)

/-- The integer quotient paired with centeredResidue. -/
def centeredResidueQuotient (a b : ℤ) : ℤ :=
  if 2 * (a % b) ≤ b then a / b else a / b + 1

/-- The centered residue and its quotient reconstruct the original numerator. -/
theorem centeredResidueQuotient_decomp
    (a b : ℤ) (hb : 0 < b) :
    a = b * centeredResidueQuotient a b + centeredResidue a b := by
  have hdiv : a = b * (a / b) + a % b := by
    have h := Int.mul_ediv_add_emod a b
    first | linarith | omega
  by_cases h : 2 * (a % b) ≤ b
  · simp only [centeredResidueQuotient, centeredResidue, if_pos h]
    exact hdiv
  · simp only [centeredResidueQuotient, centeredResidue, if_neg h]
    linear_combination hdiv

/-- Exact decomposition into a centered rational and an integer. -/
theorem centeredResidue_ratio_decomp
    (a b : ℤ) (hb : 0 < b) :
    (a : ℝ) / (b : ℝ) =
      (centeredResidue a b : ℝ) / (b : ℝ) +
        (centeredResidueQuotient a b : ℝ) := by
  have hdecomp := centeredResidueQuotient_decomp a b hb
  have hdecompR :
      (a : ℝ) =
        (b : ℝ) * (centeredResidueQuotient a b : ℝ) +
          (centeredResidue a b : ℝ) := by
    exact_mod_cast hdecomp
  have hbR : (b : ℝ) ≠ 0 := by exact_mod_cast hb.ne'
  rw [hdecompR]
  field_simp [hbR]
  <;> ring

/-- A rational number represented with denominator B or smaller, split
into its centered residue and an exact integer translate. -/
structure MordellCenteredRationalRep (B : ℕ) (x : ℝ) where
  numerator : ℤ
  denominator : ℤ
  shift : ℤ
  denominator_pos : 0 < denominator
  denominator_le : denominator ≤ B
  centered_abs_le :
    |(numerator : ℝ) / (denominator : ℝ)| ≤ 1 / 2
  value_eq :
    x = (numerator : ℝ) / (denominator : ℝ) + (shift : ℝ)

/-- Every bounded-denominator rational has a centered representative. -/
theorem mordellCenteredRationalRep_nonempty
    {B : ℕ} {x : ℝ} (R : ThetaPhaseRep B x) :
    Nonempty (MordellCenteredRationalRep B x) := by
  refine ⟨{
    numerator := centeredResidue R.numerator R.denominator
    denominator := R.denominator
    shift := centeredResidueQuotient R.numerator R.denominator
    denominator_pos := R.denominator_pos
    denominator_le := R.denominator_le
    centered_abs_le :=
      centeredResidue_ratio_abs_le R.numerator R.denominator R.denominator_pos
    value_eq := ?_
  }⟩
  exact R.value_eq.trans
    (centeredResidue_ratio_decomp R.numerator R.denominator R.denominator_pos)

/-- Chosen centered decomposition of the actual theta-boundary kernel
argument. -/
noncomputable def mordellKernelBoundaryCenteredRep
    (S D boundaryM boundaryN : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) :
    MordellCenteredRationalRep (2 * S * D)
      (mordellKernelBoundaryArg boundaryM boundaryN z τ) :=
  Classical.choice
    (mordellCenteredRationalRep_nonempty
      (mordellKernelBoundaryArgRep S D boundaryM boundaryN z τ hz hτ))

/-- The centered part of the boundary argument lies in the half-line
evaluator's required interval. -/
theorem mordellKernelBoundaryCenteredRep_abs_le
    (S D boundaryM boundaryN : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) :
    |((mordellKernelBoundaryCenteredRep S D boundaryM boundaryN z τ hz hτ).numerator : ℝ) /
      ((mordellKernelBoundaryCenteredRep S D boundaryM boundaryN z τ hz hτ).denominator : ℝ)| ≤
        1 / 2 := by
  exact (mordellKernelBoundaryCenteredRep S D boundaryM boundaryN z τ hz hτ).centered_abs_le

/-- The actual boundary argument equals the centered rational plus its
integer quotient; no approximation is introduced by centering. -/
theorem mordellKernelBoundaryCenteredRep_decomp
    (S D boundaryM boundaryN : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) :
    mordellKernelBoundaryArg boundaryM boundaryN z τ =
      ((mordellKernelBoundaryCenteredRep
          S D boundaryM boundaryN z τ hz hτ).numerator : ℝ) /
        (mordellKernelBoundaryCenteredRep
          S D boundaryM boundaryN z τ hz hτ).denominator +
      (mordellKernelBoundaryCenteredRep
          S D boundaryM boundaryN z τ hz hτ).shift := by
  exact (mordellKernelBoundaryCenteredRep
    S D boundaryM boundaryN z τ hz hτ).value_eq

/-- The integer part of the centered boundary decomposition is exact. -/
theorem mordellKernelBoundaryCenteredRep_shift_integer
    (S D boundaryM boundaryN : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) :
    ∃ k : ℤ,
      mordellKernelBoundaryArg boundaryM boundaryN z τ =
        ((mordellKernelBoundaryCenteredRep
            S D boundaryM boundaryN z τ hz hτ).numerator : ℝ) /
          (mordellKernelBoundaryCenteredRep
            S D boundaryM boundaryN z τ hz hτ).denominator + (k : ℝ) := by
  exact ⟨(mordellKernelBoundaryCenteredRep
    S D boundaryM boundaryN z τ hz hτ).shift,
    mordellKernelBoundaryCenteredRep_decomp
      S D boundaryM boundaryN z τ hz hτ⟩

end ThreeTen
end DirichletDivisor
