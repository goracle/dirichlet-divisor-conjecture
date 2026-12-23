module

public import DirichletDivisor.FrequencyLocalized.ThetaEvalFixedPointConcreteStep

@[expose] public section

set_option linter.style.whitespace false

/-!
# Recursive fixed-point theta evaluator with explicit leaf and boundary contracts

The positive-τ branch recursively applies the fully concrete one-step
shortening evaluator. The dual parameters retain their rational witnesses:
the linear denominator bound grows from S to S*D, while the quadratic
denominator bound remains D.

The two analytic/numerical interfaces not yet discharged here are kept
explicit:
* a fixed-point evaluator for the rational geometric leaf at τ=0; and
* a bound for the paired exact half-line values at each centered boundary
  representative.

No direct-sum fallback is used at the τ=0 leaf.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Contract for the rational geometric leaf. Its implementation is expected
to use the closed form for a geometric series, with a separate treatment
of the zero linear phase. -/
structure ThetaFixedPointGeometricLeaf where
  word : ∀ (q P S n : ℕ) (z : ℝ), ThetaZRat S z → GFx
  errorBound : ∀ (q P S n : ℕ) (z : ℝ), ThetaZRat S z → ℝ
  errorBound_nonneg :
    ∀ (q P S n : ℕ) (z : ℝ) (hz : ThetaZRat S z),
      0 ≤ errorBound q P S n z hz
  word_error :
    ∀ (q P S n : ℕ) (z : ℝ) (hz : ThetaZRat S z)
      (hq : 5 ≤ q) (hP : 10 ≤ P),
      ‖GFx.val (q + 2) (word q P S n z hz) -
        thetaSum n z 0‖ ≤ errorBound q P S n z hz

/-- Contract supplying the magnitude of the exact paired half-line value at
the centered representative of any natural-index theta boundary. -/
structure ThetaCenteredHalflineMagnitudeOracle where
  bound :
    ∀ (S D boundaryM boundaryN : ℕ) (z τ : ℝ)
      (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
      (hτpos : 0 < τ) (hτ4 : τ ≤ 1 / 4), ℝ
  bound_spec :
    ∀ (S D boundaryM boundaryN : ℕ) (z τ : ℝ)
      (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
      (hτpos : 0 < τ) (hτ4 : τ ≤ 1 / 4),
      ‖mordellHalf (2 * τ)
          (mordellCenteredRationalValue
            (mordellKernelBoundaryCenteredRep
              S D boundaryM boundaryN z τ hz hτ)) +
        mordellHalf (2 * τ)
          (-(mordellCenteredRationalValue
            (mordellKernelBoundaryCenteredRep
              S D boundaryM boundaryN z τ hz hτ)))‖ ≤
        bound S D boundaryM boundaryN z τ hz hτ hτpos hτ4

/-- Recursive fixed-point evaluator. The positive-τ branch makes one
concrete theta-reduction step. When the normalized quadratic coefficient is
zero, the evaluator calls the certified geometric-leaf contract. -/
noncomputable def thetaEvalFixedPointConcreteAux
    (leaf : ThetaFixedPointGeometricLeaf)
    (q P Q C N Jr K : ℕ) :
    (f : ℕ) → (n : ℕ) → (S D : ℕ) → (z τ : ℝ) →
      ThetaZRat S z → ThetaTauRat D τ → τ ≤ 1 / 4 → GFx
  | 0, _, _, _, _, _, _, _, _ => ⟨0, 0⟩
  | f + 1, n, S, D, z, τ, hz, hτRat, hτ4 =>
      if hn : n = 0 then ⟨0, 0⟩
      else if hτzero : τ ≤ 0 then
        leaf.word q P S n z hz
      else
        thetaEvalFixedPointConcreteStep q P Q C N Jr K S D n z τ
          hz hτRat (lt_of_not_ge hτzero) hτ4
          (thetaEvalFixedPointConcreteAux leaf q P Q C N Jr K
            f (thetaDualLen n τ) (S * D) D
            (thetaNZ z τ).1 (thetaNZ z τ).2.1
            (thetaZRat_dual hz hτRat (lt_of_not_ge hτzero) hτ4)
            (thetaTauRat_dual hτRat (lt_of_not_ge hτzero) hτ4 z)
            (thetaNormalize_bounds
              (z / (2 * τ)) (-1 / (4 * τ))).2.2)

/-- Error budget parallel to the recursive evaluator. At a positive level it
is exactly the one-step error recurrence; at τ=0 it is the geometric leaf
contract's error. -/
noncomputable def thetaEvalFixedPointConcreteErrorAux
    (leaf : ThetaFixedPointGeometricLeaf)
    (halfline : ThetaCenteredHalflineMagnitudeOracle)
    (q P Q C N Jr K : ℕ) :
    (f : ℕ) → (n : ℕ) → (S D : ℕ) → (z τ : ℝ) →
      ThetaZRat S z → ThetaTauRat D τ → τ ≤ 1 / 4 → ℝ
  | 0, _, _, _, _, _, _, _, _ => 0
  | f + 1, n, S, D, z, τ, hz, hτRat, hτ4 =>
      if hn : n = 0 then 0
      else if hτzero : τ ≤ 0 then
        leaf.errorBound q P S n z hz
      else
        let hτpos : 0 < τ := lt_of_not_ge hτzero
        let mDual := thetaDualLen n τ
        let BhalfMN :=
          halfline.bound S D mDual n z τ hz hτRat hτpos hτ4
        let Bhalf00 :=
          halfline.bound S D 0 0 z τ hz hτRat hτpos hτ4
        1 / 2 ^ (q + 2) +
          (1 / Real.sqrt (2 * τ) +
            thetaPrefactorFxTotalErrorBound q P τ) *
              thetaEvalFixedPointConcreteErrorAux
                leaf halfline q P Q C N Jr K
                f mDual (S * D) D (thetaNZ z τ).1 (thetaNZ z τ).2.1
                (thetaZRat_dual hz hτRat hτpos hτ4)
                (thetaTauRat_dual hτRat hτpos hτ4 z)
                (thetaNormalize_bounds
                  (z / (2 * τ)) (-1 / (4 * τ))).2.2 +
          thetaPrefactorFxTotalErrorBound q P τ * (mDual : ℝ) +
          thetaEvalFixedPointConcreteBoundaryErrorBound
            q P Q C N Jr K S D mDual n z τ hz hτRat hτpos BhalfMN +
          thetaEvalFixedPointConcreteBoundaryErrorBound
            q P Q C N Jr K S D 0 0 z τ hz hτRat hτpos Bhalf00

theorem gfxVal_zero_word_aux (p : ℕ) : GFx.val p (⟨0, 0⟩ : GFx) = 0 := by
  apply Complex.ext <;> simp [GFx.val]

/-- The recursion is correct at any fuel level large enough to contain the
primal length. The only non-arithmetic inputs are exactly the two contracts
above: the τ=0 geometric leaf and centered paired-half-line magnitude bounds. -/
theorem thetaEvalFixedPointConcreteAux_error
    (leaf : ThetaFixedPointGeometricLeaf)
    (halfline : ThetaCenteredHalflineMagnitudeOracle)
    (q P Q C N Jr K : ℕ) (hq : 5 ≤ q) (hP : 10 ≤ P)
    (hK : 1 ≤ K) (hJr : Jr ≤ N)
    (hNprecision : 8 * (N : ℝ) ≤ 2 ^ (q + 2)) :
    ∀ (f n S D : ℕ) (z τ : ℝ)
      (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
      (hτ4 : τ ≤ 1 / 4),
      n < 2 ^ f → 0 ≤ τ →
      ‖GFx.val (q + 2)
          (thetaEvalFixedPointConcreteAux leaf q P Q C N Jr K
            f n S D z τ hz hτRat hτ4) -
        thetaSum n z τ‖ ≤
        thetaEvalFixedPointConcreteErrorAux
          leaf halfline q P Q C N Jr K
          f n S D z τ hz hτRat hτ4 := by
  intro f
  induction f with
  | zero =>
      intro n S D z τ hz hτRat hτ4 hn hτ0
      have hn0 : n = 0 := by simpa using hn
      subst n
      simp [thetaEvalFixedPointConcreteAux,
        thetaEvalFixedPointConcreteErrorAux, thetaSum_zero, gfxVal_zero_word_aux]
  | succ f ih =>
      intro n S D z τ hz hτRat hτ4 hn hτ0
      by_cases hn0 : n = 0
      · subst n
        simp [thetaEvalFixedPointConcreteAux,
          thetaEvalFixedPointConcreteErrorAux, thetaSum_zero, gfxVal_zero_word_aux]
      · by_cases hτzero : τ ≤ 0
        · have hτeq : τ = 0 := le_antisymm hτzero hτ0
          subst τ
          simpa [thetaEvalFixedPointConcreteAux,
            thetaEvalFixedPointConcreteErrorAux, hn0] using
            (leaf.word_error q P S n z hz hq hP)
        · have hτpos : 0 < τ := lt_of_not_ge hτzero
          let mDual := thetaDualLen n τ
          have hdualBounds :=
            thetaNormalize_bounds (z / (2 * τ)) (-1 / (4 * τ))
          have hdualZ : ThetaZRat (S * D) (thetaNZ z τ).1 :=
            thetaZRat_dual hz hτRat hτpos hτ4
          have hdualTau : ThetaTauRat D (thetaNZ z τ).2.1 :=
            thetaTauRat_dual hτRat hτpos hτ4 z
          have hm2 : 2 * mDual ≤ n :=
            dual_length_le_half n τ (by positivity) hτ4
          have hmlt : mDual < 2 ^ f := by
            have hn' : n < 2 ^ f * 2 := by
              simpa [pow_succ, Nat.mul_comm] using hn
            omega
          have hIH := ih mDual (S * D) D
            (thetaNZ z τ).1 (thetaNZ z τ).2.1
            hdualZ hdualTau hdualBounds.2.2 hmlt hdualBounds.2.1
          let BhalfMN :=
            halfline.bound S D mDual n z τ hz hτRat hτpos hτ4
          let Bhalf00 :=
            halfline.bound S D 0 0 z τ hz hτRat hτpos hτ4
          have hBhalfMN :=
            halfline.bound_spec S D mDual n z τ hz hτRat hτpos hτ4
          have hBhalf00 :=
            halfline.bound_spec S D 0 0 z τ hz hτRat hτpos hτ4
          have hstep :=
            thetaEvalFixedPointConcreteStep_error
              q P Q C N Jr K S D n z τ hz hτRat hτpos hτ4
              hq hP hK hJr hNprecision
              (thetaEvalFixedPointConcreteAux leaf q P Q C N Jr K
                f mDual (S * D) D (thetaNZ z τ).1 (thetaNZ z τ).2.1
                hdualZ hdualTau hdualBounds.2.2)
              (thetaEvalFixedPointConcreteErrorAux
                leaf halfline q P Q C N Jr K
                f mDual (S * D) D (thetaNZ z τ).1 (thetaNZ z τ).2.1
                hdualZ hdualTau hdualBounds.2.2)
              hIH BhalfMN hBhalfMN Bhalf00 hBhalf00
          simpa [thetaEvalFixedPointConcreteAux,
            thetaEvalFixedPointConcreteErrorAux, hn0, hτzero,
            mDual, BhalfMN, Bhalf00] using hstep

/-- Top-level fuel choice for normalized parameters. -/
noncomputable def thetaEvalFixedPointConcrete
    (leaf : ThetaFixedPointGeometricLeaf)
    (q P Q C N Jr K n S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hτ4 : τ ≤ 1 / 4) : GFx :=
  thetaEvalFixedPointConcreteAux leaf q P Q C N Jr K
    (Nat.log 2 n + 1) n S D z τ hz hτRat hτ4

/-- End-to-end error for the normalized recursive evaluator with logarithmic
fuel. -/
theorem thetaEvalFixedPointConcrete_error
    (leaf : ThetaFixedPointGeometricLeaf)
    (halfline : ThetaCenteredHalflineMagnitudeOracle)
    (q P Q C N Jr K n S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hτ0 : 0 ≤ τ) (hτ4 : τ ≤ 1 / 4)
    (hq : 5 ≤ q) (hP : 10 ≤ P)
    (hK : 1 ≤ K) (hJr : Jr ≤ N)
    (hNprecision : 8 * (N : ℝ) ≤ 2 ^ (q + 2)) :
    ‖GFx.val (q + 2)
        (thetaEvalFixedPointConcrete leaf q P Q C N Jr K n S D z τ
          hz hτRat hτ4) -
      thetaSum n z τ‖ ≤
      thetaEvalFixedPointConcreteErrorAux
        leaf halfline q P Q C N Jr K
        (Nat.log 2 n + 1) n S D z τ hz hτRat hτ4 := by
  unfold thetaEvalFixedPointConcrete
  exact thetaEvalFixedPointConcreteAux_error
    leaf halfline q P Q C N Jr K hq hP hK hJr hNprecision
    (Nat.log 2 n + 1) n S D z τ hz hτRat hτ4
    (Nat.lt_pow_succ_log_self (by norm_num) n) hτ0

end ThreeTen
end DirichletDivisor
