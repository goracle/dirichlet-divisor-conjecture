module

public import DirichletDivisor.FrequencyLocalized.MordellEFixedPoint
public import DirichletDivisor.FrequencyLocalized.FixedPointUnitPhase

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


/-- Arithmetic error of the entire-series branch when it uses the effective
integer quotient cutoff. This is the same two-chain estimate as
`entireFx_error`, evaluated at the actual integer term count. -/
noncomputable def mordellEntireFxEffectiveArithmeticErrorBound
    (p P m sn sd vn vd : ℕ) : ℝ :=
  let K := mordellEntireCutoff sn sd vn vd m
  let σ := (sn : ℝ) / sd
  let v := (vn : ℝ) / vd
  let εw := 1 / 2 ^ (p + 1) +
    20 * ((P : ℝ) + 1) / 2 ^ P * (v ^ 2 / σ)
  2 * (K : ℝ) *
    ((mordellW σ v + (1 / 2 ^ (p + 1) + εw) + 1) ^ K *
      (2 / 2 ^ p +
        (K : ℝ) *
          (mordellAmp σ v * Real.exp (mordellW σ v) *
              (1 / 2 ^ (p + 1) + εw) +
            1 / 2 ^ p)))

/-- Arithmetic accuracy of the effective entire-series branch, measured
against the prefix whose length is exactly the computable integer cutoff. -/
theorem mordellEFxEffective_entire_arithmetic_error
    (p P Q m N sn sd vn vd : ℕ)
    (hP : 10 ≤ P) (hsn : 0 < sn) (hsd : 0 < sd) (hvd : 0 < vd)
    (hsel : mordellWatsonSafeSelector N sn sd vn vd = false) :
    ‖GFx.val p (mordellEFxEffective p P Q sn sd vn vd m N) -
        entireApprox ((sn : ℝ) / sd) ((vn : ℝ) / vd)
          (mordellEntireCutoff sn sd vn vd m -
            ⌈2 * mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)⌉₊)‖ ≤
      mordellEntireFxEffectiveArithmeticErrorBound p P m sn sd vn vd := by
  classical
  let σ : ℝ := (sn : ℝ) / sd
  let v : ℝ := (vn : ℝ) / vd
  let J : ℕ := ⌈2 * mordellW σ v⌉₊
  let K : ℕ := mordellEntireCutoff sn sd vn vd m
  let m' : ℕ := K - J
  have hσ : 0 < σ := by dsimp [σ]; positivity
  have hJ : J = ⌈2 * mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)⌉₊ := by
    dsimp [J, σ, v]
  have hK : K = mordellEntireCutoff sn sd vn vd m := rfl
  have hcut0 := mordellEntireCutoff_spec sn sd vn vd m hsn hsd hvd
  have hcut : J + m ≤ K := by
    rw [hJ, hK]
    exact hcut0
  have hmrel : J + m' = K := by
    dsimp [m']
    omega
  have hwBase := wFxRat_error p P vn vd sn sd hvd hsn hsd
  let εw : ℝ :=
    1 / 2 ^ (p + 1) +
      20 * ((P : ℝ) + 1) / 2 ^ P *
        (((vn : ℝ) / vd) ^ 2 / ((sn : ℝ) / sd))
  have hw :
      |(wFxRat p P vn vd sn sd : ℝ) / 2 ^ p -
          mordellW σ v| ≤ εw := by
    simpa [εw, σ, v] using hwBase
  let E0 : GFx := ⟨(sqrtRatFx p sd (4 * sn) : ℤ), 0⟩
  let oWord : ℤ :=
    (sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ)
  let O0 : GFx := ⟨-oWord, -oWord⟩
  let α : ℝ := 2 / 2 ^ p
  have hα : 0 ≤ α := by dsimp [α]; positivity
  have hE0Base :
      ‖GFx.val p E0 - entireTerm σ v 0‖ ≤ 1 / 2 ^ p := by
    simpa [E0, σ, v] using entireE0_error p v sn sd hsn hsd
  have hO0Base :
      ‖GFx.val p O0 - entireTerm σ v 1‖ ≤ 2 / 2 ^ p := by
    by_cases hvn : 0 < vn
    · simpa [O0, oWord, σ, v] using
        entireO0_error p vn vd sn sd hvn hvd hsn hsd
    · have hvn0 : vn = 0 := Nat.eq_zero_of_not_pos hvn
      have hO0eq : O0 = (⟨0, 0⟩ : GFx) := by
        simp [O0, oWord, hvn0, sqrtRatFx]
      have hvzero : v = 0 := by simp [v, hvn0]
      have hterm : entireTerm σ v 1 = 0 := by
        rw [hvzero, entireTerm_one_eq σ 0 hσ]
        simp
      have hval : GFx.val p O0 = 0 := by
        rw [hO0eq]
        apply Complex.ext <;> simp [GFx.val]
      rw [hval, hterm, sub_zero, norm_zero]
      positivity
  have hE0 : ‖GFx.val p E0 - entireTerm σ v 0‖ ≤ α := by
    have hle : (1 / 2 ^ p : ℝ) ≤ α := by dsimp [α]; gcongr <;> norm_num
    exact hE0Base.trans hle
  have hO0 : ‖GFx.val p O0 - entireTerm σ v 1‖ ≤ α := by
    simpa [α] using hO0Base
  have hEntire := entireFx_error p σ v hσ m'
    (wFxRat p P vn vd sn sd) εw hw E0 O0 α hα hE0 hO0
  have hbranch := mordellEFxEffective_entire_branch
    p P Q sn sd vn vd m N hsel
  rw [hbranch]
  have hIndex :
      mordellEntireCutoff sn sd vn vd m -
          ⌈2 * mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)⌉₊ = m' := by
    rw [← hJ, ← hK]
  have hPrefix :
      ⌈2 * mordellW σ v⌉₊ + m' =
        mordellEntireCutoff sn sd vn vd m := by
    rw [← hJ, ← hK]
    exact hmrel
  simpa [mordellEntireFxEffectiveArithmeticErrorBound, K, σ, v, εw, E0,
    O0, oWord, α, hIndex, hPrefix] using hEntire

/-- End-to-end error bound for the fully effective fixed-point E evaluator.
The Watson branch pays the existing Watson-tail bound. The entire fallback
pays the requested (2^{-m}) truncation tail, even in parameter ranges where
the Watson expansion would also have been admissible. -/
noncomputable def mordellEFxEffectiveErrorBound
    (p P Q m N sn sd vn vd : ℕ) : ℝ :=
  if mordellWatsonSafeSelector N sn sd vn vd then
    EerrBd ((sn : ℝ) / sd) ((vn : ℝ) / vd) m N +
      mordellWatsonFxErrorBound p P Q N
        ((sn : ℝ) / sd) ((vn : ℝ) / vd)
  else
    16 / 3 * mordellAmp ((sn : ℝ) / sd) ((vn : ℝ) / vd) *
        Real.exp (mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)) *
        (1 / 2 : ℝ) ^ m +
      mordellEntireFxEffectiveArithmeticErrorBound p P m sn sd vn vd

/-- The effective Nat/Bool dispatcher approximates the analytic Mordell
E-function. This is the composition theorem that turns the executable
selector/cutoff into a certified evaluator. -/
theorem mordellEFxEffective_error_to_mordellE
    (p P Q m N sn sd vn vd : ℕ)
    (hP : 10 ≤ P) (hsn : 0 < sn) (hsd : 0 < sd) (hvd : 0 < vd)
    (hWatsonBudget :
      useWatson ((sn : ℝ) / sd) ((vn : ℝ) / vd) N →
        2 * (N : ℝ) *
          mordellRhoFxErrorBound p P ((sn : ℝ) / sd) ((vn : ℝ) / vd) ≤
            1 / 4) :
    ‖GFx.val p (mordellEFxEffective p P Q sn sd vn vd m N) -
        mordellE ((sn : ℝ) / sd) ((vn : ℝ) / vd)‖ ≤
      mordellEFxEffectiveErrorBound p P Q m N sn sd vn vd := by
  classical
  by_cases hsel : mordellWatsonSafeSelector N sn sd vn vd = true
  · have hUse := mordellWatsonSafeSelector_sound N sn sd vn vd hsn hsd hvd hsel
    have hbase := mordellEFx_error_to_mordellE p P Q m N sn sd vn vd
      hP hsn hsd hvd hWatsonBudget
    have hbranch :
        mordellEFxEffective p P Q sn sd vn vd m N =
          mordellEFx p P Q sn sd vn vd m N := by
      simp [mordellEFxEffective, mordellEFx, hsel, hUse]
    rw [hbranch]
    simpa [mordellEFxEffectiveErrorBound, hsel, hUse,
      mordellEFxArithmeticErrorBound, mordellWatsonFxErrorBound,
      mordellRhoFxErrorBound, mordellRateInvFxErrorBound] using hbase
  · have hfalse : mordellWatsonSafeSelector N sn sd vn vd = false := by
      cases hs : mordellWatsonSafeSelector N sn sd vn vd with
      | false => rfl
      | true => exact False.elim (hsel hs)
    let σ : ℝ := (sn : ℝ) / sd
    let v : ℝ := (vn : ℝ) / vd
    let J : ℕ := ⌈2 * mordellW σ v⌉₊
    let K : ℕ := mordellEntireCutoff sn sd vn vd m
    let m' : ℕ := K - J
    have hσ : 0 < σ := by dsimp [σ]; positivity
    have hJ : J = ⌈2 * mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)⌉₊ := by
      dsimp [J, σ, v]
    have hK : K = mordellEntireCutoff sn sd vn vd m := rfl
    have hcut0 := mordellEntireCutoff_spec sn sd vn vd m hsn hsd hvd
    have hcut : J + m ≤ K := by
      rw [hJ, hK]
      exact hcut0
    have hmle : m ≤ m' := by
      dsimp [m']
      omega
    have hpow2 : (2 : ℝ) ^ m ≤ (2 : ℝ) ^ m' := by
      apply pow_le_pow_right₀
      · norm_num
      · exact_mod_cast hmle
    have hhalf : (1 / 2 : ℝ) ^ m' ≤ (1 / 2 : ℝ) ^ m := by
      rw [one_div_pow, one_div_pow]
      exact one_div_le_one_div_of_le (by positivity) hpow2
    have hA0 : 0 ≤ mordellAmp σ v := by
      exact le_trans (mordellTN_nonneg σ v 0) (by
        rw [mordellTN_zero σ v hσ]
        exact le_max_left _ _)
    have htrunc := mordellE_trunc_eps σ v hσ m'
    have htrunc' :
        ‖entireApprox σ v m' - mordellE σ v‖ ≤
          16 / 3 * mordellAmp σ v * Real.exp (mordellW σ v) *
            (1 / 2 : ℝ) ^ m' := by
      rw [show entireApprox σ v m' - mordellE σ v =
        -(mordellE σ v - entireApprox σ v m') by ring, norm_neg]
      simpa [entireApprox] using htrunc
    have htruncBound :
        ‖entireApprox σ v m' - mordellE σ v‖ ≤
          16 / 3 * mordellAmp σ v * Real.exp (mordellW σ v) *
            (1 / 2 : ℝ) ^ m := by
      calc
        ‖entireApprox σ v m' - mordellE σ v‖
            ≤ 16 / 3 * mordellAmp σ v * Real.exp (mordellW σ v) *
                (1 / 2 : ℝ) ^ m' := htrunc'
        _ ≤ 16 / 3 * mordellAmp σ v * Real.exp (mordellW σ v) *
              (1 / 2 : ℝ) ^ m := by
          have hCoeff :
              0 ≤ (16 / 3 : ℝ) * mordellAmp σ v *
                Real.exp (mordellW σ v) := by
            exact mul_nonneg
              (mul_nonneg (by positivity) hA0)
              (le_of_lt (Real.exp_pos _))
          exact mul_le_mul_of_nonneg_left hhalf hCoeff
    have harith := mordellEFxEffective_entire_arithmetic_error
      p P Q m N sn sd vn vd hP hsn hsd hvd hfalse
    have hIndex :
        mordellEntireCutoff sn sd vn vd m -
            ⌈2 * mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)⌉₊ = m' := by
      rw [← hJ, ← hK]
    have harith' :
        ‖GFx.val p (mordellEFxEffective p P Q sn sd vn vd m N) -
            entireApprox σ v m'‖ ≤
          mordellEntireFxEffectiveArithmeticErrorBound p P m sn sd vn vd := by
      simpa [σ, v, hIndex] using harith
    calc
      ‖GFx.val p (mordellEFxEffective p P Q sn sd vn vd m N) -
          mordellE σ v‖
        ≤ ‖GFx.val p
              (mordellEFxEffective p P Q sn sd vn vd m N) -
              entireApprox σ v m'‖ +
            ‖entireApprox σ v m' - mordellE σ v‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ mordellEntireFxEffectiveArithmeticErrorBound p P m sn sd vn vd +
            16 / 3 * mordellAmp σ v * Real.exp (mordellW σ v) *
              (1 / 2 : ℝ) ^ m :=
          add_le_add harith' htruncBound
      _ = mordellEFxEffectiveErrorBound p P Q m N sn sd vn vd := by
          simp [mordellEFxEffectiveErrorBound, hfalse, σ, v]
          <;> ring


/-- Uniform Watson rho-precision certificate. The pointwise sample value is
irrelevant: whenever the Watson test is true, its inequality controls
N*sigma/v^2, while the fixed-point precision condition controls the rounded
rho term. This discharges the per-sample budget used by the half-line stream. -/
theorem mordellWatsonFxBudget_of_power_precision
    (p P N : ℕ) (σ v : ℝ)
    (hσ : 0 < σ) (hP : 10 ≤ P)
    (hN : 8 * (N : ℝ) ≤ 2 ^ p)
    (hW : useWatson σ v N) :
    2 * (N : ℝ) * mordellRhoFxErrorBound p P σ v ≤ 1 / 4 := by
  rcases hW with ⟨hv, hWatson⟩
  have hv2 : 0 < v ^ 2 := sq_pos_of_pos hv
  have hcross : (4 * (N : ℝ) + 2) * σ ≤ Real.pi * v ^ 2 := by
    have hWatson' : 4 * (N : ℝ) + 2 ≤ Real.pi * v ^ 2 / σ := by
      simpa [mordellW] using hWatson
    exact (le_div_iff₀ hσ).1 hWatson'
  have hratio : (N : ℝ) * σ / v ^ 2 ≤ Real.pi / 4 := by
    rw [div_le_iff₀ hv2]
    nlinarith [hcross]
  have hδ : 20 * ((P : ℝ) + 1) / 2 ^ P ≤ 1 / 4 :=
    piFx_error_le_quarter P hP
  have hδ0 : 0 ≤ 20 * ((P : ℝ) + 1) / 2 ^ P := by positivity
  have hfirst : 2 * (N : ℝ) * (1 / 2 : ℝ) ^ (p + 1) ≤ 1 / 8 := by
    have hNdiv : (N : ℝ) / (2 : ℝ) ^ p ≤ 1 / 8 := by
      rw [div_le_iff₀ (by positivity : (0 : ℝ) < (2 : ℝ) ^ p)]
      nlinarith [hN]
    have heq :
        2 * (N : ℝ) * (1 / 2 : ℝ) ^ (p + 1) =
          (N : ℝ) / (2 : ℝ) ^ p := by
      rw [pow_succ, one_div, inv_pow]
      field_simp
      <;> ring
    rw [heq]
    exact hNdiv
  have hprod :
      ((N : ℝ) * σ / v ^ 2) *
          (20 * ((P : ℝ) + 1) / 2 ^ P) ≤
        (Real.pi / 4) * (1 / 4) := by
    exact mul_le_mul hratio hδ (by positivity) (by positivity)
  have hsecond :
      2 * (N : ℝ) *
          (σ * (20 * ((P : ℝ) + 1) / 2 ^ P) / (12 * v ^ 2)) ≤
        1 / 24 := by
    have heq :
        2 * (N : ℝ) *
            (σ * (20 * ((P : ℝ) + 1) / 2 ^ P) / (12 * v ^ 2)) =
          (((N : ℝ) * σ / v ^ 2) *
            (20 * ((P : ℝ) + 1) / 2 ^ P)) / 6 := by ring
    rw [heq]
    calc
      (((N : ℝ) * σ / v ^ 2) *
          (20 * ((P : ℝ) + 1) / 2 ^ P)) / 6
          ≤ ((Real.pi / 4) * (1 / 4)) / 6 := by
            exact div_le_div_of_nonneg_right hprod (by norm_num)
      _ ≤ 1 / 24 := by nlinarith [Real.pi_le_four]
  calc
    2 * (N : ℝ) * mordellRhoFxErrorBound p P σ v
        = 2 * (N : ℝ) * (1 / 2 : ℝ) ^ (p + 1) +
            2 * (N : ℝ) *
              (σ * (20 * ((P : ℝ) + 1) / 2 ^ P) /
                (12 * v ^ 2)) := by
          simp [mordellRhoFxErrorBound]
          <;> ring
    _ ≤ 1 / 8 + 1 / 24 := add_le_add hfirst hsecond
    _ ≤ 1 / 4 := by norm_num

end ThreeTen
end DirichletDivisor
