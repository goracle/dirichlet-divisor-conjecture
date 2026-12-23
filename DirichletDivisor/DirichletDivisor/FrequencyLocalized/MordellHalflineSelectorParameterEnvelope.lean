module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineParameterBoundBitCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit parameter envelopes for the half-line selector and cutoff

The exact half-line parameter maximum ranges over every numerator up to
M = 2*|u_n| + (2*K+1)*u_d. This module removes that finite maximum for
the selector and entire-series cutoff workspace components.

The selector workspace is polynomial in the numerator. The cutoff
workspace contains a quotient, but Nat.div_le_self lets us dominate both
that quotient and the resulting cutoff by the numerator 8*M^2*sd. No
assumption about which samples choose Watson or the entire-series branch
is used.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Monotonicity of the natural binary width -/

/-- The natural binary width is monotone in its argument. -/
theorem mordellNatBitWidth_monotone
    {a b : ℕ} (hab : a ≤ b) :
    mordellNatBitWidth a ≤ mordellNatBitWidth b := by
  unfold mordellNatBitWidth
  exact Nat.add_le_add_right (Nat.log_mono_right hab) 1

/-! ## Selector workspace: replace vn by the parameter cap M -/

/-- Explicit size envelope for every selector temporary when vn≤M. -/
def mordellHalflineSelectorWorkspaceParameterEnvelopeValue
    (N sn sd M vd : ℕ) : ℕ :=
  4 + 3 + N + sn + sd + M + vd +
    (4 * N) + (4 * N + 2) + vd ^ 2 +
    ((4 * N + 2) * vd ^ 2) +
    ((4 * N + 2) * vd ^ 2 * sn) +
    M ^ 2 + 3 * M ^ 2 + (3 * M ^ 2 * sd)

/-- Parameter-only selector workspace width. -/
def mordellHalflineSelectorWorkspaceParameterEnvelope
    (N sn sd M vd : ℕ) : ℕ :=
  mordellNatBitWidth
    (mordellHalflineSelectorWorkspaceParameterEnvelopeValue
      N sn sd M vd)

/-- The selector's raw size expression is bounded after replacing vn
by any upper bound M. -/
theorem mordellHalflineSelectorWorkspaceValue_le_parameter
    (N sn sd vn M vd : ℕ) (hvn : vn ≤ M) :
    mordellWatsonSelectorWorkspaceValue N sn sd vn vd ≤
      mordellHalflineSelectorWorkspaceParameterEnvelopeValue
        N sn sd M vd := by
  have hsq : vn ^ 2 ≤ M ^ 2 := by
    change vn * vn ≤ M * M
    exact Nat.mul_le_mul hvn hvn
  have hthree : 3 * vn ^ 2 ≤ 3 * M ^ 2 :=
    Nat.mul_le_mul_left 3 hsq
  have hthreeSd : 3 * vn ^ 2 * sd ≤ 3 * M ^ 2 * sd :=
    Nat.mul_le_mul_right sd hthree
  unfold mordellWatsonSelectorWorkspaceValue
    mordellHalflineSelectorWorkspaceParameterEnvelopeValue
  omega

/-- The actual selector workspace at numerator vn is bounded by the
explicit parameter-only envelope at M whenever vn≤M. -/
theorem mordellWatsonSelectorWorkspaceBitBudget_le_parameter
    (N sn sd vn M vd : ℕ) (hvn : vn ≤ M) :
    mordellWatsonSelectorWorkspaceBitBudget N sn sd vn vd ≤
      mordellHalflineSelectorWorkspaceParameterEnvelope
        N sn sd M vd := by
  unfold mordellWatsonSelectorWorkspaceBitBudget
    mordellHalflineSelectorWorkspaceParameterEnvelope
  exact mordellNatBitWidth_monotone
    (mordellHalflineSelectorWorkspaceValue_le_parameter
      N sn sd vn M vd hvn)

/-- Maximum selector workspace over every half-line numerator 0≤vn≤M. -/
def mordellHalflineParameterSelectorWorkspaceMax
    (N sn sd M vd : ℕ) : ℕ :=
  mordellRemainderNatRangeMax M (fun vn =>
    mordellWatsonSelectorWorkspaceBitBudget N sn sd vn vd)

/-- The finite selector maximum is bounded by the explicit polynomial
parameter envelope. -/
theorem mordellHalflineParameterSelectorWorkspaceMax_le
    (N sn sd M vd : ℕ) :
    mordellHalflineParameterSelectorWorkspaceMax N sn sd M vd ≤
      mordellHalflineSelectorWorkspaceParameterEnvelope
        N sn sd M vd := by
  apply mordellRemainderNatRangeMax_le_of_forall_le
  intro vn hvn
  exact mordellWatsonSelectorWorkspaceBitBudget_le_parameter
    N sn sd vn M vd hvn

/-! ## Entire cutoff: bound the quotient by its numerator -/

/-- Upper bound for the cutoff index at every numerator vn≤M. The
denominator is positive in the evaluator's analytic hypotheses, but no
positivity premise is needed for this purely natural upper bound. -/
def mordellHalflineEntireCutoffIndexParameterBound
    (sd M m : ℕ) : ℕ :=
  8 * M ^ 2 * sd + 1 + m

/-- The exact quotient-based cutoff is bounded by the parameter-only
quadratic expression. -/
theorem mordellEntireCutoff_le_parameter
    (sn sd vn vd M m : ℕ) (hvn : vn ≤ M) :
    mordellEntireCutoff sn sd vn vd m ≤
      mordellHalflineEntireCutoffIndexParameterBound sd M m := by
  have hsq : vn ^ 2 ≤ M ^ 2 := by
    change vn * vn ≤ M * M
    exact Nat.mul_le_mul hvn hvn
  have h8 : 8 * vn ^ 2 ≤ 8 * M ^ 2 :=
    Nat.mul_le_mul_left 8 hsq
  have hnum : 8 * vn ^ 2 * sd ≤ 8 * M ^ 2 * sd :=
    Nat.mul_le_mul_right sd h8
  have hquot :
      (8 * vn ^ 2 * sd) / (vd ^ 2 * sn) ≤ 8 * M ^ 2 * sd :=
    (Nat.div_le_self _ _).trans hnum
  unfold mordellEntireCutoff mordellEntireBaseCutoff
    mordellHalflineEntireCutoffIndexParameterBound
  exact Nat.add_le_add_right (Nat.add_le_add_right hquot 1) m

/-- Maximum exact cutoff index over all numerator values through M. -/
def mordellHalflineParameterEntireCutoffMax
    (sn sd M vd m : ℕ) : ℕ :=
  mordellRemainderNatRangeMax M (fun vn =>
    mordellEntireCutoff sn sd vn vd m)

/-- The exact cutoff-index maximum is at most 8*M^2*sd+1+m. -/
theorem mordellHalflineParameterEntireCutoffMax_le
    (sn sd M vd m : ℕ) :
    mordellHalflineParameterEntireCutoffMax sn sd M vd m ≤
      mordellHalflineEntireCutoffIndexParameterBound sd M m := by
  apply mordellRemainderNatRangeMax_le_of_forall_le
  intro vn hvn
  exact mordellEntireCutoff_le_parameter sn sd vn vd M m hvn

/-! ## Entire cutoff workspace: bound every materialized word -/

/-- Explicit size envelope for every cutoff temporary when vn≤M.
The quotient and its successor are bounded using div_le_self, while the
final cutoff is bounded by 8*M^2*sd+1+m. -/
def mordellHalflineCutoffWorkspaceParameterEnvelopeValue
    (sn sd M vd m : ℕ) : ℕ :=
  8 + sn + sd + M + vd + m +
    M ^ 2 + 8 * M ^ 2 + 8 * M ^ 2 * sd +
    vd ^ 2 + vd ^ 2 * sn +
    (8 * M ^ 2 * sd) +
    (8 * M ^ 2 * sd + 1) +
    mordellHalflineEntireCutoffIndexParameterBound sd M m

/-- Parameter-only bit workspace for the entire-series cutoff. -/
def mordellHalflineCutoffWorkspaceParameterEnvelope
    (sn sd M vd m : ℕ) : ℕ :=
  mordellNatBitWidth
    (mordellHalflineCutoffWorkspaceParameterEnvelopeValue
      sn sd M vd m)

/-- The complete literal cutoff-workspace size expression at vn is
bounded by the explicit parameter envelope at M. -/
theorem mordellEntireCutoffWorkspaceValue_le_parameter
    (sn sd vn vd m M : ℕ) (hvn : vn ≤ M) :
    mordellEntireCutoffWorkspaceValue sn sd vn vd m ≤
      mordellHalflineCutoffWorkspaceParameterEnvelopeValue
        sn sd M vd m := by
  have hsq : vn ^ 2 ≤ M ^ 2 := by
    change vn * vn ≤ M * M
    exact Nat.mul_le_mul hvn hvn
  have h8 : 8 * vn ^ 2 ≤ 8 * M ^ 2 :=
    Nat.mul_le_mul_left 8 hsq
  have hnum : 8 * vn ^ 2 * sd ≤ 8 * M ^ 2 * sd :=
    Nat.mul_le_mul_right sd h8
  have hquot :
      (8 * vn ^ 2 * sd) / (vd ^ 2 * sn) ≤ 8 * M ^ 2 * sd :=
    (Nat.div_le_self _ _).trans hnum
  have hquotSucc :
      (8 * vn ^ 2 * sd) / (vd ^ 2 * sn) + 1 ≤
        8 * M ^ 2 * sd + 1 :=
    Nat.add_le_add_right hquot 1
  have hcut :
      mordellEntireCutoff sn sd vn vd m ≤
        mordellHalflineEntireCutoffIndexParameterBound sd M m :=
    mordellEntireCutoff_le_parameter sn sd vn vd M m hvn
  unfold mordellEntireCutoffWorkspaceValue
    mordellHalflineCutoffWorkspaceParameterEnvelopeValue
    mordellHalflineEntireCutoffIndexParameterBound
  omega

/-- The actual entire-cutoff workspace at numerator vn is bounded by
the explicit parameter-only envelope whenever vn≤M. -/
theorem mordellEntireCutoffWorkspaceBitBudget_le_parameter
    (sn sd vn vd m M : ℕ) (hvn : vn ≤ M) :
    mordellEntireCutoffWorkspaceBitBudget sn sd vn vd m ≤
      mordellHalflineCutoffWorkspaceParameterEnvelope
        sn sd M vd m := by
  unfold mordellEntireCutoffWorkspaceBitBudget
    mordellHalflineCutoffWorkspaceParameterEnvelope
  exact mordellNatBitWidth_monotone
    (mordellEntireCutoffWorkspaceValue_le_parameter
      sn sd vn vd m M hvn)

/-- Maximum entire-cutoff workspace over every numerator 0≤vn≤M. -/
def mordellHalflineParameterCutoffWorkspaceMax
    (sn sd M vd m : ℕ) : ℕ :=
  mordellRemainderNatRangeMax M (fun vn =>
    mordellEntireCutoffWorkspaceBitBudget sn sd vn vd m)

/-- The finite cutoff-workspace maximum is bounded by its explicit
parameter-only envelope. -/
theorem mordellHalflineParameterCutoffWorkspaceMax_le
    (sn sd M vd m : ℕ) :
    mordellHalflineParameterCutoffWorkspaceMax sn sd M vd m ≤
      mordellHalflineCutoffWorkspaceParameterEnvelope
        sn sd M vd m := by
  apply mordellRemainderNatRangeMax_le_of_forall_le
  intro vn hvn
  exact mordellEntireCutoffWorkspaceBitBudget_le_parameter
    sn sd vn vd m M hvn

/-- One bound for both source-level dispatcher overhead workspaces:
the selector and the entire-series cutoff. -/
theorem mordellHalflineParameterSelectorAndCutoffWorkspaceMax_le
    (N sn sd M vd m : ℕ) :
    max
      (mordellHalflineParameterSelectorWorkspaceMax N sn sd M vd)
      (mordellHalflineParameterCutoffWorkspaceMax sn sd M vd m) ≤
    max
      (mordellHalflineSelectorWorkspaceParameterEnvelope
        N sn sd M vd)
      (mordellHalflineCutoffWorkspaceParameterEnvelope
        sn sd M vd m) := by
  exact max_le
    (mordellHalflineParameterSelectorWorkspaceMax_le N sn sd M vd)
    (mordellHalflineParameterCutoffWorkspaceMax_le sn sd M vd m)

end ThreeTen
end DirichletDivisor
