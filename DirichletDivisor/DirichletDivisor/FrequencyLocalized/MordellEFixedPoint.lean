module

public import DirichletDivisor.FrequencyLocalized.MordellKernelEval
public import DirichletDivisor.FrequencyLocalized.FixedPointWatsonInputs
public import DirichletDivisor.FrequencyLocalized.FixedPointEntireInputs
public import DirichletDivisor.FrequencyLocalized.MordellWatsonRationalSelector

@[expose] public section

set_option linter.style.whitespace false

/-!
# Fixed-point evaluator for the two regimes of the Mordell E-function

The Watson and entire-series integer programs are selected by the same
regime predicate as the analytic evaluator. Rational inputs supply every
integer word: the Watson rho and reciprocal-rate words, or the entire-series
scale and its two initial terms. The only additional Watson-side hypothesis
is the explicit precision condition required by watsonEval_error.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Error in the rational-input Watson value of rho. -/
noncomputable def mordellRhoFxErrorBound (p P : ℕ) (σ v : ℝ) : ℝ :=
  1 / 2 ^ (p + 1) +
    σ * (20 * ((P : ℝ) + 1) / 2 ^ P) / (12 * v ^ 2)

/-- Error in the rational-input fixed-point reciprocal-rate word. -/
noncomputable def mordellRateInvFxErrorBound (p P Q : ℕ) (v : ℝ) : ℝ :=
  2 * (1 / 2 ^ (p + 1) +
    (4 * (1 / 2 ^ Q) +
      3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (24 * v))

/-- The error bound for the Watson fixed-point series, after inserting the
rational-input rho and reciprocal-rate constructors. -/
noncomputable def mordellWatsonFxErrorBound
    (p P Q N : ℕ) (σ v : ℝ) : ℝ :=
  1 / 2 ^ p +
    (1 / (6 * v) + mordellRateInvFxErrorBound p P Q v) *
      ((N : ℝ) *
        (4 * (2 * (N : ℝ) * mordellRhoFxErrorBound p P σ v +
          1 / 2 ^ p))) +
    mordellRateInvFxErrorBound p P Q v * (N : ℝ)

/-- The error bound for the entire-series fixed-point program, including the
rational scale word and both rationally constructed initial terms. -/
noncomputable def mordellEntireFxErrorBound
    (p P m : ℕ) (σ v : ℝ) : ℝ :=
  let K := ⌈2 * mordellW σ v⌉₊ + m
  let εw := 1 / 2 ^ (p + 1) +
    20 * ((P : ℝ) + 1) / 2 ^ P * (v ^ 2 / σ)
  2 * (K : ℝ) *
    ((mordellW σ v + (1 / 2 ^ (p + 1) + εw) + 1) ^ K *
      (2 / 2 ^ p +
        (K : ℝ) *
          (mordellAmp σ v * Real.exp (mordellW σ v) *
              (1 / 2 ^ (p + 1) + εw) +
            1 / 2 ^ p)))

open Classical in
/-- Select the arithmetic error bound using the same Watson/entire regime
test as Eapprox. -/
noncomputable def mordellEFxArithmeticErrorBound
    (p P Q m N sn sd vn vd : ℕ) : ℝ :=
  if useWatson ((sn : ℝ) / sd) ((vn : ℝ) / vd) N then
    mordellWatsonFxErrorBound p P Q N ((sn : ℝ) / sd) ((vn : ℝ) / vd)
  else
    mordellEntireFxErrorBound p P m ((sn : ℝ) / sd) ((vn : ℝ) / vd)

/-- The rational-input fixed-point branch dispatcher for E(sigma,v). It currently
uses the exact analytic useWatson predicate, so this is a noncomputable
assembly theorem for the two arithmetic branches, not yet an integer-only
regime selector. A conservative rational selector is a separate remaining
implementation step. -/
noncomputable def mordellEFx
    (p P Q sn sd vn vd m N : ℕ) : GFx := by
  classical
  exact
    if useWatson ((sn : ℝ) / sd) ((vn : ℝ) / vd) N then
      GFx.watsonFx p N
        (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd)
        (ratInvFx p P Q (vn : ℤ) vd)
    else
      GFx.entireFx p (wFxRat p P vn vd sn sd)
        ⟨(sqrtRatFx p sd (4 * sn) : ℤ), 0⟩
        ⟨-(sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ),
          -(sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ)⟩
        (⌈2 * mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)⌉₊ + m)


/-- Executable integer-only E evaluator. The Watson branch is chosen by
the conservative rational selector. Otherwise the entire-series branch runs
for the integer-computed upper truncation length. This definition contains
no real-valued branch test and no real ceiling in its program. -/
def mordellEFxInteger
    (p P Q sn sd vn vd m N : ℕ) : GFx :=
  if mordellUseWatsonRat P N sn sd vn vd then
    GFx.watsonFx p N
      (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd)
      (ratInvFx p P Q (vn : ℤ) vd)
  else
    GFx.entireFx p (wFxRat p P vn vd sn sd)
      ⟨(sqrtRatFx p sd (4 * sn) : ℤ), 0⟩
      ⟨-(sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ),
        -(sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ)⟩
      (mordellWIntegerCeilUpper P vn vd sn sd + m)

/-- Whenever the integer selector certifies Watson, the executable
integer-only evaluator agrees exactly with the existing analytic dispatcher. -/
theorem mordellEFxInteger_eq_mordellEFx_of_watson
    (p P Q sn sd vn vd m N : ℕ)
    (hsn : 0 < sn) (hsd : 0 < sd) (hvd : 0 < vd)
    (hselect : mordellUseWatsonRat P N sn sd vn vd = true) :
    mordellEFxInteger p P Q sn sd vn vd m N =
      mordellEFx p P Q sn sd vn vd m N := by
  have hWatson :=
    mordellUseWatsonRat_sound P N sn sd vn vd hsn hsd hvd hselect
  simp [mordellEFxInteger, mordellEFx, hselect, hWatson]

/-- A false integer selector always selects the fixed-point entire-series
program. The computed truncation length is the certified integer upper
bound plus the requested tail depth. -/
theorem mordellEFxInteger_eq_entire_of_not_certified
    (p P Q sn sd vn vd m N : ℕ)
    (hselect : mordellUseWatsonRat P N sn sd vn vd = false) :
    mordellEFxInteger p P Q sn sd vn vd m N =
      GFx.entireFx p (wFxRat p P vn vd sn sd)
        ⟨(sqrtRatFx p sd (4 * sn) : ℤ), 0⟩
        ⟨-(sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ),
          -(sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ)⟩
        (mordellWIntegerCeilUpper P vn vd sn sd + m) := by
  simp [mordellEFxInteger, hselect]

/-- The fixed-point E evaluator approximates the corresponding analytic
Eapprox. On the Watson branch, hWatsonBudget is precisely the rho-precision
side condition of the existing chain-error theorem. -/
theorem mordellEFx_error_to_Eapprox
    (p P Q m N sn sd vn vd : ℕ)
    (hP : 10 ≤ P)
    (hsn : 0 < sn) (hsd : 0 < sd)
    (hvd : 0 < vd)
    (hWatsonBudget :
      useWatson ((sn : ℝ) / sd) ((vn : ℝ) / vd) N →
        2 * (N : ℝ) *
          mordellRhoFxErrorBound p P ((sn : ℝ) / sd) ((vn : ℝ) / vd) ≤
            1 / 4) :
    ‖GFx.val p (mordellEFx p P Q sn sd vn vd m N) -
        Eapprox ((sn : ℝ) / sd) ((vn : ℝ) / vd) m N‖ ≤
      mordellEFxArithmeticErrorBound p P Q m N sn sd vn vd := by
  classical
  let σ : ℝ := (sn : ℝ) / sd
  let v : ℝ := (vn : ℝ) / vd
  have hσ : 0 < σ := div_pos (by exact_mod_cast hsn) (by exact_mod_cast hsd)
  have hv0 : 0 ≤ v := by dsimp [v]; positivity
  by_cases h : useWatson σ v N
  · have hv : 0 < v := h.1
    have hvdReal : (0 : ℝ) < (vd : ℝ) := by exact_mod_cast hvd
    have hvnReal : (0 : ℝ) < (vn : ℝ) := by
      have heq : (vn : ℝ) = v * (vd : ℝ) := by
        dsimp [v]
        field_simp [hvdReal.ne']
      rw [heq]
      exact mul_pos h.1 hvdReal
    have hvn : 0 < vn := by exact_mod_cast hvnReal
    have hW : 0 < mordellW σ v := by
      unfold mordellW
      positivity
    have hWdef : mordellW σ v = Real.pi * v ^ 2 / σ := rfl
    have hρeq : 2 * (N : ℝ) * (σ / (2 * Real.pi * v ^ 2)) =
        (N : ℝ) / mordellW σ v := by
      rw [hWdef]
      field_simp [hσ.ne', hv.ne', Real.pi_ne_zero]
      <;> ring
    have hρ : 2 * (N : ℝ) * (σ / (2 * Real.pi * v ^ 2)) ≤ 1 / 2 := by
      rw [hρeq, div_le_iff₀ hW]
      nlinarith [h.2]
    have hWatson := watsonEval_error p P Q N hP
      (sn : ℤ) (vn : ℤ) sd vd
      (by exact_mod_cast hsn) (by exact_mod_cast hvn)
      (by exact_mod_cast hsd) (by exact_mod_cast hvd)
      σ v rfl rfl hρ (hWatsonBudget h)
    simpa [mordellEFx, Eapprox, mordellEFxArithmeticErrorBound,
      mordellWatsonFxErrorBound, mordellRhoFxErrorBound,
      mordellRateInvFxErrorBound, σ, v, h] using hWatson
  · let εw : ℝ :=
      1 / 2 ^ (p + 1) +
        20 * ((P : ℝ) + 1) / 2 ^ P *
          (((vn : ℝ) / vd) ^ 2 / ((sn : ℝ) / sd))
    let α : ℝ := 2 / 2 ^ p
    have hwBase := wFxRat_error p P vn vd sn sd hvd hsn hsd
    have hw :
        |(wFxRat p P vn vd sn sd : ℝ) / 2 ^ p -
            mordellW σ v| ≤ εw := by
      simpa [εw, σ, v] using hwBase
    let E0 : GFx := ⟨(sqrtRatFx p sd (4 * sn) : ℤ), 0⟩
    let oWord := (sqrtRatFx p ((vn * sd) ^ 2)
      (2 * (vd * sn) ^ 2) : ℤ)
    let O0 : GFx := ⟨-oWord, -oWord⟩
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
    have hEntire := entireFx_error p σ v hσ m
      (wFxRat p P vn vd sn sd) εw hw E0 O0 α hα hE0 hO0
    simpa [mordellEFx, Eapprox, mordellEFxArithmeticErrorBound,
      mordellEntireFxErrorBound, εw, α, E0, O0, oWord, σ, v, h] using hEntire

/-- End-to-end fixed-point E evaluation, including the analytic truncation
or Watson-tail error of Eapprox. -/
theorem mordellEFx_error_to_mordellE
    (p P Q m N sn sd vn vd : ℕ)
    (hP : 10 ≤ P)
    (hsn : 0 < sn) (hsd : 0 < sd)
    (hvd : 0 < vd)
    (hWatsonBudget :
      useWatson ((sn : ℝ) / sd) ((vn : ℝ) / vd) N →
        2 * (N : ℝ) *
          mordellRhoFxErrorBound p P ((sn : ℝ) / sd) ((vn : ℝ) / vd) ≤
            1 / 4) :
    ‖GFx.val p (mordellEFx p P Q sn sd vn vd m N) -
        mordellE ((sn : ℝ) / sd) ((vn : ℝ) / vd)‖ ≤
      EerrBd ((sn : ℝ) / sd) ((vn : ℝ) / vd) m N +
        mordellEFxArithmeticErrorBound p P Q m N sn sd vn vd := by
  let σ : ℝ := (sn : ℝ) / sd
  let v : ℝ := (vn : ℝ) / vd
  have hσ : 0 < σ := by dsimp [σ]; positivity
  have hfixed := mordellEFx_error_to_Eapprox p P Q m N sn sd vn vd
    hP hsn hsd hvd hWatsonBudget
  have hanalytic := Eapprox_err σ v hσ m N
  have hanalytic' :
      ‖Eapprox σ v m N - mordellE σ v‖ ≤ EerrBd σ v m N := by
    rw [show Eapprox σ v m N - mordellE σ v =
      -(mordellE σ v - Eapprox σ v m N) by ring, norm_neg]
    exact hanalytic
  calc
    ‖GFx.val p (mordellEFx p P Q sn sd vn vd m N) - mordellE σ v‖
        ≤ ‖GFx.val p (mordellEFx p P Q sn sd vn vd m N) -
            Eapprox σ v m N‖ +
          ‖Eapprox σ v m N - mordellE σ v‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ mordellEFxArithmeticErrorBound p P Q m N sn sd vn vd +
        EerrBd σ v m N := add_le_add hfixed hanalytic'
    _ = EerrBd σ v m N +
        mordellEFxArithmeticErrorBound p P Q m N sn sd vn vd := by ring

end ThreeTen
end DirichletDivisor
