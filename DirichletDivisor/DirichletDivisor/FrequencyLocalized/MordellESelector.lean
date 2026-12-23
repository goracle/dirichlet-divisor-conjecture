module

public import DirichletDivisor.FrequencyLocalized.MordellEFixedPoint

@[expose] public section

set_option linter.style.whitespace false

/-!
# Effective integer selector and cutoff for the fixed-point Mordell E evaluator

The Watson branch is entered only when the rational cross-multiplication
certifies its analytic regime using 3 < pi. Otherwise the entire-series
branch is used. Its term count is bounded above using pi ≤ 4 and an integer
quotient. Both decisions are made by Nat arithmetic; the real inequalities
below certify their safety.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Conservative, executable Watson selector for rational sigma=sn/sd and
v=vn/vd. The test uses 3<pi, so a positive result is sufficient for the
analytic Watson condition; a negative result merely falls back to the
entire-series evaluator. -/
def mordellWatsonSafeSelector (N sn sd vn vd : ℕ) : Bool :=
  decide (0 < vn ∧ (4 * N + 2) * vd ^ 2 * sn ≤ 3 * vn ^ 2 * sd)

/-- Soundness of the integer Watson selector. -/
theorem mordellWatsonSafeSelector_sound
    (N sn sd vn vd : ℕ) (hsn : 0 < sn) (hsd : 0 < sd) (hvd : 0 < vd)
    (hsel : mordellWatsonSafeSelector N sn sd vn vd = true) :
    useWatson ((sn : ℝ) / sd) ((vn : ℝ) / vd) N := by
  have hcond := of_decide_eq_true hsel
  rcases hcond with ⟨hvn, hcross⟩
  have hσ : 0 < (sn : ℝ) / sd := by positivity
  have hv : 0 < (vn : ℝ) / vd := by positivity
  have hsdR : (0 : ℝ) < (sd : ℝ) := by exact_mod_cast hsd
  have hvdR : (0 : ℝ) < (vd : ℝ) := by exact_mod_cast hvd
  have hcrossR :
      (4 * (N : ℝ) + 2) * (vd : ℝ) ^ 2 * (sn : ℝ) ≤
        3 * (vn : ℝ) ^ 2 * (sd : ℝ) := by
    exact_mod_cast hcross
  have hcrossPi :
      (4 * (N : ℝ) + 2) * (sn : ℝ) * (vd : ℝ) ^ 2 ≤
        Real.pi * (vn : ℝ) ^ 2 * (sd : ℝ) := by
    calc
      (4 * (N : ℝ) + 2) * (sn : ℝ) * (vd : ℝ) ^ 2
          ≤ 3 * (vn : ℝ) ^ 2 * (sd : ℝ) := by nlinarith [hcrossR]
      _ ≤ Real.pi * (vn : ℝ) ^ 2 * (sd : ℝ) := by
        have h := mul_le_mul_of_nonneg_right Real.pi_gt_three.le
          (by positivity : 0 ≤ (vn : ℝ) ^ 2 * (sd : ℝ))
        nlinarith [h]
  unfold useWatson
  constructor
  · exact hv
  · change (4 * (N : ℝ) + 2) ≤
      Real.pi * ((vn : ℝ) / vd) ^ 2 / ((sn : ℝ) / sd)
    rw [le_div_iff₀ hσ]
    have hden : 0 < (sd : ℝ) * (vd : ℝ) ^ 2 := by positivity
    have hleft :
        (4 * (N : ℝ) + 2) * ((sn : ℝ) / sd) =
          ((4 * (N : ℝ) + 2) * (sn : ℝ) * (vd : ℝ) ^ 2) /
            ((sd : ℝ) * (vd : ℝ) ^ 2) := by
      field_simp [hsdR.ne', hvdR.ne']
      <;> ring
    have hright :
        Real.pi * ((vn : ℝ) / vd) ^ 2 =
          (Real.pi * (vn : ℝ) ^ 2 * (sd : ℝ)) /
            ((sd : ℝ) * (vd : ℝ) ^ 2) := by
      field_simp [hsdR.ne', hvdR.ne']
      <;> ring
    rw [hleft, hright]
    gcongr

/-- Elementary integer quotient bound: a/b is strictly smaller than
floor(a/b)+1 when b is positive. -/
theorem nat_lt_div_add_one_mul (a b : ℕ) (hb : 0 < b) :
    a < (a / b + 1) * b := by
  have hmod := Nat.mod_lt a hb
  have hdiv := Nat.div_add_mod a b
  have h1 : a < b * (a / b) + b := by omega
  calc a < b * (a / b) + b := h1
    _ = (a / b + 1) * b := by ring

/-- Integer upper bound for 2w = 2*pi*v^2/sigma. It is
floor(8*vn^2*sd/(vd^2*sn))+1, using pi ≤ 4. -/
def mordellEntireBaseCutoff (sn sd vn vd : ℕ) : ℕ :=
  (8 * vn ^ 2 * sd) / (vd ^ 2 * sn) + 1

/-- The integer quotient cutoff dominates the analytic ceiling ceil(2w). -/
theorem mordellEntireBaseCutoff_spec
    (sn sd vn vd : ℕ) (hsn : 0 < sn) (hsd : 0 < sd) (hvd : 0 < vd) :
    ⌈2 * mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)⌉₊ ≤
      mordellEntireBaseCutoff sn sd vn vd := by
  let σ : ℝ := (sn : ℝ) / sd
  let v : ℝ := (vn : ℝ) / vd
  let a : ℕ := 8 * vn ^ 2 * sd
  let b : ℕ := vd ^ 2 * sn
  have hsdR : (0 : ℝ) < (sd : ℝ) := by exact_mod_cast hsd
  have hsnR : (0 : ℝ) < (sn : ℝ) := by exact_mod_cast hsn
  have hvdR : (0 : ℝ) < (vd : ℝ) := by exact_mod_cast hvd
  have hb : 0 < b := by dsimp [b]; positivity
  have hbR : (0 : ℝ) < (b : ℝ) := by exact_mod_cast hb
  have hdivNat := nat_lt_div_add_one_mul a b hb
  have hdiv :
      (a : ℝ) / b < ((a / b + 1 : ℕ) : ℝ) := by
    have hdivR : (a : ℝ) < (((a / b + 1) * b : ℕ) : ℝ) := by
      exact_mod_cast hdivNat
    push_cast at hdivR
    rw [div_lt_iff₀ hbR]
    push_cast
    exact hdivR
  have hnum :
      2 * Real.pi * (vn : ℝ) ^ 2 * (sd : ℝ) ≤
        8 * (vn : ℝ) ^ 2 * (sd : ℝ) := by
    have hpi : 2 * Real.pi ≤ 8 := by nlinarith [Real.pi_le_four]
    have h := mul_le_mul_of_nonneg_right hpi
      (by positivity : 0 ≤ (vn : ℝ) ^ 2 * (sd : ℝ))
    nlinarith [h]
  have hfrac :
      (2 * Real.pi * (vn : ℝ) ^ 2 * (sd : ℝ)) /
          ((vd : ℝ) ^ 2 * (sn : ℝ)) ≤
        (8 * (vn : ℝ) ^ 2 * (sd : ℝ)) /
          ((vd : ℝ) ^ 2 * (sn : ℝ)) :=
    by gcongr
  have hW :
      2 * mordellW σ v =
        (2 * Real.pi * (vn : ℝ) ^ 2 * (sd : ℝ)) /
          ((vd : ℝ) ^ 2 * (sn : ℝ)) := by
    dsimp [σ, v]
    unfold mordellW
    field_simp [hsdR.ne', hvdR.ne', hsnR.ne']
    <;> ring
  have haB :
      (8 * (vn : ℝ) ^ 2 * (sd : ℝ)) /
          ((vd : ℝ) ^ 2 * (sn : ℝ)) = (a : ℝ) / b := by
    dsimp [a, b]
    push_cast
    <;> ring
  have hWupper : 2 * mordellW σ v ≤ (a : ℝ) / b := by
    rw [hW, ← haB]
    exact hfrac
  have hWnonneg : 0 ≤ 2 * mordellW σ v := by
    dsimp [σ, v]
    unfold mordellW
    positivity
  have hceil := Nat.ceil_lt_add_one hWnonneg
  have hceilLt :
      (⌈2 * mordellW σ v⌉₊ : ℝ) <
        ((a / b + 1 : ℕ) : ℝ) + 1 := by
    have hlt := lt_of_le_of_lt hWupper hdiv
    linarith
  have hceilNat :
      ⌈2 * mordellW σ v⌉₊ < a / b + 1 + 1 := by
    exact_mod_cast hceilLt
  show ⌈2 * mordellW σ v⌉₊ ≤ a / b + 1
  exact Nat.le_of_lt_succ hceilNat

/-- Full integer term count: the safe base cutoff plus the requested tail
margin m. -/
def mordellEntireCutoff (sn sd vn vd m : ℕ) : ℕ :=
  mordellEntireBaseCutoff sn sd vn vd + m

/-- The full integer term count dominates the analytic cutoff plus m. -/
theorem mordellEntireCutoff_spec
    (sn sd vn vd m : ℕ) (hsn : 0 < sn) (hsd : 0 < sd) (hvd : 0 < vd) :
    ⌈2 * mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)⌉₊ + m ≤
      mordellEntireCutoff sn sd vn vd m := by
  have h := mordellEntireBaseCutoff_spec sn sd vn vd hsn hsd hvd
  unfold mordellEntireCutoff
  omega

/-- Fully computable fixed-point branch dispatcher. Unlike mordellEFx, both
the branch selector and the entire-series term count are pure Nat/Bool
computations; no real comparison, real ceiling, or classical choice occurs
in this definition. -/
def mordellEFxEffective
    (p P Q sn sd vn vd m N : ℕ) : GFx :=
  if mordellWatsonSafeSelector N sn sd vn vd then
    GFx.watsonFx p N
      (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd)
      (ratInvFx p P Q (vn : ℤ) vd)
  else
    GFx.entireFx p (wFxRat p P vn vd sn sd)
      ⟨(sqrtRatFx p sd (4 * sn) : ℤ), 0⟩
      ⟨-(sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ),
        -(sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ)⟩
      (mordellEntireCutoff sn sd vn vd m)

/-- The computable dispatcher really uses the Watson branch when its
integer certificate is true. -/
theorem mordellEFxEffective_watson_branch
    (p P Q sn sd vn vd m N : ℕ)
    (hsel : mordellWatsonSafeSelector N sn sd vn vd = true) :
    mordellEFxEffective p P Q sn sd vn vd m N =
      GFx.watsonFx p N
        (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd)
        (ratInvFx p P Q (vn : ℤ) vd) := by
  simp [mordellEFxEffective, hsel]

/-- The computable dispatcher falls back to the quotient-sized entire
branch whenever the conservative Watson certificate is false. -/
theorem mordellEFxEffective_entire_branch
    (p P Q sn sd vn vd m N : ℕ)
    (hsel : mordellWatsonSafeSelector N sn sd vn vd = false) :
    mordellEFxEffective p P Q sn sd vn vd m N =
      GFx.entireFx p (wFxRat p P vn vd sn sd)
        ⟨(sqrtRatFx p sd (4 * sn) : ℤ), 0⟩
        ⟨-(sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ),
          -(sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ)⟩
        (mordellEntireCutoff sn sd vn vd m) := by
  simp [mordellEFxEffective, hsel]

end ThreeTen
end DirichletDivisor
