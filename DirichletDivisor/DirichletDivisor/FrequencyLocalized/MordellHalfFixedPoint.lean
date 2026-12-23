module

public import DirichletDivisor.FrequencyLocalized.MordellESelector
public import DirichletDivisor.FrequencyLocalized.MordellRemainderFixedPoint
public import DirichletDivisor.FrequencyLocalized.MordellRemainderRecursive

@[expose] public section

set_option linter.style.whitespace false

/-!
# Fixed-point assembly of the Mordell half-line expansion

The E-function samples and the recursive Taylor remainder are separate
integer programs. This module joins them in the exact finite half-line
expansion. The sample stream is compared directly with the analytic E
function, so the conservative integer Watson selector may safely choose the
entire-series fallback even in a region where the analytic Eapprox definition
would choose Watson.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Decode the finite fixed-point half-line program. The stream `eHat`
contains the integer E evaluators at the shifted sample points, and `rHat`
contains the unsigned recursive Taylor-remainder sum. -/
noncomputable def mordellHalfEffectiveFx
    (p K : ℕ) (eHat : ℕ → GFx) (rHat : GFx) : ℂ :=
  2 * ∑ l ∈ Finset.range K,
      (-1 : ℂ) ^ l * GFx.val p (eHat l) +
    (-1 : ℂ) ^ K * GFx.val p rHat

/-- Exact-E half-line approximant with recursively generated Taylor
coefficients. No analytic branch selector is used in its E samples. -/
noncomputable def mordellHalfExactRecursiveApprox
    (σ u : ℝ) (K Jr : ℕ) : ℂ :=
  2 * ∑ l ∈ Finset.range K,
      (-1 : ℂ) ^ l * mordellE σ (u + (2 * (l : ℝ) + 1) / 2) +
    RapproxRecursive σ u K Jr

/-- The exact-E half-line approximant differs from the analytic half-line
integral only by the Taylor-remainder truncation. -/
theorem mordellHalfExactRecursiveApprox_error
    (σ u : ℝ) (hσ : 0 < σ) (K Jr : ℕ) (hu : 0 < u + K) :
    ‖mordellHalf σ u - mordellHalfExactRecursiveApprox σ u K Jr‖ ≤
      RerrBd σ u K Jr := by
  have hexp := mordellHalf_expand σ u hσ K
  have hR : ∫ y in Set.Ioi (0 : ℝ), mordellRemInt σ u K y =
      (-1 : ℂ) ^ K * ∫ y in Set.Ioi (0 : ℝ),
        sechGauss σ (y : ℂ) * Complex.exp (-(mordellRate (u + K) * (y : ℂ))) := by
    rw [← MeasureTheory.integral_const_mul]
    exact MeasureTheory.setIntegral_congr_fun measurableSet_Ioi (fun y _ => mordellRemInt_eq σ u K y)
  have hkey :
      mordellHalf σ u - mordellHalfExactRecursiveApprox σ u K Jr =
        (-1 : ℂ) ^ K *
          ((∫ y in Set.Ioi (0 : ℝ),
              sechGauss σ (y : ℂ) * Complex.exp (-(mordellRate (u + K) * (y : ℂ)))) -
            ∑ j ∈ Finset.range Jr,
              mordellCoef σ j *
                ((j.factorial : ℂ) / (mordellRate (u + K)) ^ (j + 1))) := by
    rw [hexp, hR]
    unfold mordellHalfExactRecursiveApprox
    rw [RapproxRecursive_eq]
    unfold Rapprox
    ring
  rw [hkey, norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
  simpa [RerrBd] using mordellRem_taylor σ hσ.le (u + K) hu Jr

/-- Arithmetic error of the half-line assembly, before the analytic
Taylor-remainder error is added. -/
theorem mordellHalfEffectiveFx_error_to_recursiveApprox
    (p K Jr : ℕ) (σ u : ℝ)
    (eHat : ℕ → GFx) (rHat : GFx)
    (δE : ℕ → ℝ) (δR : ℝ)
    (hδE : ∀ l, l < K → 0 ≤ δE l) (hδR : 0 ≤ δR)
    (hE : ∀ l, l < K →
      ‖GFx.val p (eHat l) -
          mordellE σ (u + (2 * (l : ℝ) + 1) / 2)‖ ≤ δE l)
    (hR : ‖(-1 : ℂ) ^ K * GFx.val p rHat -
        RapproxRecursive σ u K Jr‖ ≤ δR) :
    ‖mordellHalfEffectiveFx p K eHat rHat -
        mordellHalfExactRecursiveApprox σ u K Jr‖ ≤
      2 * ∑ l ∈ Finset.range K, δE l + δR := by
  have hsumDiff :
      (∑ l ∈ Finset.range K,
          (-1 : ℂ) ^ l * GFx.val p (eHat l)) -
        (∑ l ∈ Finset.range K,
          (-1 : ℂ) ^ l *
            mordellE σ (u + (2 * (l : ℝ) + 1) / 2)) =
      ∑ l ∈ Finset.range K,
        (-1 : ℂ) ^ l *
          (GFx.val p (eHat l) -
            mordellE σ (u + (2 * (l : ℝ) + 1) / 2)) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl ?_
    intro l hl
    ring
  have hdecomp :
      mordellHalfEffectiveFx p K eHat rHat -
          mordellHalfExactRecursiveApprox σ u K Jr =
        2 * ∑ l ∈ Finset.range K,
          (-1 : ℂ) ^ l *
            (GFx.val p (eHat l) -
              mordellE σ (u + (2 * (l : ℝ) + 1) / 2)) +
          ((-1 : ℂ) ^ K * GFx.val p rHat -
            RapproxRecursive σ u K Jr) := by
    unfold mordellHalfEffectiveFx mordellHalfExactRecursiveApprox
    calc
      2 * (∑ l ∈ Finset.range K,
            (-1 : ℂ) ^ l * GFx.val p (eHat l)) +
          (-1 : ℂ) ^ K * GFx.val p rHat -
          (2 * (∑ l ∈ Finset.range K,
            (-1 : ℂ) ^ l *
              mordellE σ (u + (2 * (l : ℝ) + 1) / 2)) +
            RapproxRecursive σ u K Jr)
        =
          2 * ((∑ l ∈ Finset.range K,
                (-1 : ℂ) ^ l * GFx.val p (eHat l)) -
              (∑ l ∈ Finset.range K,
                (-1 : ℂ) ^ l *
                  mordellE σ (u + (2 * (l : ℝ) + 1) / 2))) +
            ((-1 : ℂ) ^ K * GFx.val p rHat -
              RapproxRecursive σ u K Jr) := by ring
      _ =
          2 * (∑ l ∈ Finset.range K,
                (-1 : ℂ) ^ l *
                  (GFx.val p (eHat l) -
                    mordellE σ (u + (2 * (l : ℝ) + 1) / 2))) +
            ((-1 : ℂ) ^ K * GFx.val p rHat -
              RapproxRecursive σ u K Jr) := by
        rw [hsumDiff]
  rw [hdecomp]
  have hsum :
      ‖∑ l ∈ Finset.range K,
          (-1 : ℂ) ^ l *
            (GFx.val p (eHat l) -
              mordellE σ (u + (2 * (l : ℝ) + 1) / 2))‖ ≤
        ∑ l ∈ Finset.range K, δE l := by
    refine (norm_sum_le _ _).trans ?_
    refine Finset.sum_le_sum (fun l hl => ?_)
    have hlt : l < K := Finset.mem_range.mp hl
    rw [norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
    exact hE l hlt
  calc
    ‖2 * ∑ l ∈ Finset.range K,
        (-1 : ℂ) ^ l *
          (GFx.val p (eHat l) -
            mordellE σ (u + (2 * (l : ℝ) + 1) / 2)) +
        ((-1 : ℂ) ^ K * GFx.val p rHat -
          RapproxRecursive σ u K Jr)‖
      ≤ ‖(2 : ℂ)‖ *
          ‖∑ l ∈ Finset.range K,
            (-1 : ℂ) ^ l *
              (GFx.val p (eHat l) -
                mordellE σ (u + (2 * (l : ℝ) + 1) / 2))‖ +
        ‖(-1 : ℂ) ^ K * GFx.val p rHat -
          RapproxRecursive σ u K Jr‖ := by
        calc
          ‖(2 : ℂ) *
              (∑ l ∈ Finset.range K,
                (-1 : ℂ) ^ l *
                  (GFx.val p (eHat l) -
                    mordellE σ (u + (2 * (l : ℝ) + 1) / 2))) +
              ((-1 : ℂ) ^ K * GFx.val p rHat -
                RapproxRecursive σ u K Jr)‖
              ≤
            ‖(2 : ℂ) *
                (∑ l ∈ Finset.range K,
                  (-1 : ℂ) ^ l *
                    (GFx.val p (eHat l) -
                      mordellE σ (u + (2 * (l : ℝ) + 1) / 2)))‖ +
              ‖(-1 : ℂ) ^ K * GFx.val p rHat -
                RapproxRecursive σ u K Jr‖ :=
                  norm_add_le _ _ 
          _ =
            ‖(2 : ℂ)‖ *
                ‖∑ l ∈ Finset.range K,
                  (-1 : ℂ) ^ l *
                    (GFx.val p (eHat l) -
                      mordellE σ (u + (2 * (l : ℝ) + 1) / 2))‖ +
              ‖(-1 : ℂ) ^ K * GFx.val p rHat -
                RapproxRecursive σ u K Jr‖ := by
                  rw [norm_mul]
    _ ≤ 2 * (∑ l ∈ Finset.range K, δE l) + δR := by
        have htwo : ‖(2 : ℂ)‖ = 2 := by norm_num
        rw [htwo]
        exact add_le_add (mul_le_mul_of_nonneg_left hsum (by norm_num)) hR
    _ = 2 * ∑ l ∈ Finset.range K, δE l + δR := by ring

/-- The stream-level half-line certificate transfers to the analytic
half-line integral by adding the Taylor-remainder truncation error. -/
theorem mordellHalfEffectiveFx_error
    (p K Jr : ℕ) (σ u : ℝ)
    (hσ : 0 < σ) (hu : 0 < u + K)
    (eHat : ℕ → GFx) (rHat : GFx)
    (δE : ℕ → ℝ) (δR : ℝ)
    (hδE : ∀ l, l < K → 0 ≤ δE l) (hδR : 0 ≤ δR)
    (hE : ∀ l, l < K →
      ‖GFx.val p (eHat l) -
          mordellE σ (u + (2 * (l : ℝ) + 1) / 2)‖ ≤ δE l)
    (hR : ‖(-1 : ℂ) ^ K * GFx.val p rHat -
        RapproxRecursive σ u K Jr‖ ≤ δR) :
    ‖mordellHalfEffectiveFx p K eHat rHat - mordellHalf σ u‖ ≤
      2 * ∑ l ∈ Finset.range K, δE l + δR + RerrBd σ u K Jr := by
  have harith := mordellHalfEffectiveFx_error_to_recursiveApprox
    p K Jr σ u eHat rHat δE δR hδE hδR hE hR
  have hexact := mordellHalfExactRecursiveApprox_error σ u hσ K Jr hu
  have hexact' :
      ‖mordellHalfExactRecursiveApprox σ u K Jr - mordellHalf σ u‖ ≤
        RerrBd σ u K Jr := by
    rw [show mordellHalfExactRecursiveApprox σ u K Jr - mordellHalf σ u =
      -(mordellHalf σ u - mordellHalfExactRecursiveApprox σ u K Jr) by ring,
      norm_neg]
    exact hexact
  calc
    ‖mordellHalfEffectiveFx p K eHat rHat - mordellHalf σ u‖
        ≤ ‖mordellHalfEffectiveFx p K eHat rHat -
            mordellHalfExactRecursiveApprox σ u K Jr‖ +
          ‖mordellHalfExactRecursiveApprox σ u K Jr - mordellHalf σ u‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 2 * ∑ l ∈ Finset.range K, δE l + δR + RerrBd σ u K Jr :=
        add_le_add harith hexact'

/-- Concrete remainder specialization of the half-line assembly. The
coefficient table and factorial/reciprocal-rate weight words are supplied by
the existing rational fixed-point remainder theorem; only the shifted E
sample stream remains as an explicit input. -/
theorem mordellHalfEffectiveFx_error_to_recursiveApprox_concreteRemainder
    (p P Q m N Jr sn sd : ℕ) (σ u : ℝ) (K : ℕ)
    (hsd : 0 < sd) (hσ : σ = (sn : ℝ) / sd) (hJr : Jr ≤ N)
    (hP : 10 ≤ P) (vn : ℤ) (vd : ℕ)
    (hvn : 0 < vn) (hvd : 0 < vd)
    (hv : u + K = (vn : ℝ) / vd)
    (eHat : ℕ → GFx) (δE : ℕ → ℝ)
    (hδE : ∀ l, l < K → 0 ≤ δE l)
    (hE : ∀ l, l < K →
      ‖GFx.val p (eHat l) -
          mordellE σ (u + (2 * (l : ℝ) + 1) / 2)‖ ≤ δE l) :
    ‖mordellHalfEffectiveFx p K eHat
        (mordellRapproxConcreteSumFx p P Jr sn sd
          (fun j => mordellRapproxWeightFxRat p P Q vn vd j)) -
        mordellHalfExactRecursiveApprox σ u K Jr‖ ≤
      2 * ∑ l ∈ Finset.range K, δE l +
        (Jr : ℝ) *
          (1 / 2 ^ p +
            mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd *
              mordellRapproxWeightFxRatNormSum Jr u K +
            (mordellCoefRecFiniteNormBound σ N +
              mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd) *
              mordellRapproxWeightFxRatErrorSum p P Q Jr u K) := by
  let δR : ℝ :=
    (Jr : ℝ) *
      (1 / 2 ^ p +
        mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd *
          mordellRapproxWeightFxRatNormSum Jr u K +
        (mordellCoefRecFiniteNormBound σ N +
          mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd) *
          mordellRapproxWeightFxRatErrorSum p P Q Jr u K)
  have hR := mordellRapproxRecursiveConcrete_error_rat
    σ u p P Q N Jr sn sd K vn vd hsd hσ hJr hP hvn hvd hv
  have hδR : 0 ≤ δR := by
    dsimp [δR]
    exact (norm_nonneg _).trans hR
  exact mordellHalfEffectiveFx_error_to_recursiveApprox
    p K Jr σ u eHat
    (mordellRapproxConcreteSumFx p P Jr sn sd
      (fun j => mordellRapproxWeightFxRat p P Q vn vd j))
    δE δR hδE hδR hE hR


/-- Numerator of the rational sample (u+(2l+1)/2), when
(u=u_n/u_d). The natural conversion is safe on the half-line range
(u\ge -1/2). -/
def mordellHalfPositiveShiftNumerator (un : ℤ) (ud l : ℕ) : ℕ :=
  Int.toNat (2 * un + ((2 * l + 1) * ud : ℕ))

/-- Numerator of the rational sample (-u+(2l+1)/2). The natural
conversion is safe when (u\le 1/2). -/
def mordellHalfNegativeShiftNumerator (un : ℤ) (ud l : ℕ) : ℕ :=
  Int.toNat (-2 * un + ((2 * l + 1) * ud : ℕ))

/-- The positive shifted sample is represented exactly by the natural
numerator and denominator (2u_d). -/
theorem mordellHalfPositiveShiftNumerator_eq
    (un : ℤ) (ud l : ℕ) (u : ℝ)
    (hud : 0 < ud) (hu : u = (un : ℝ) / ud)
    (hulo : -(1 / 2 : ℝ) ≤ u) :
    (mordellHalfPositiveShiftNumerator un ud l : ℝ) /
        (2 * (ud : ℝ)) =
      u + (2 * (l : ℝ) + 1) / 2 := by
  have hudR : (0 : ℝ) < (ud : ℝ) := by exact_mod_cast hud
  have hratio : -(1 / 2 : ℝ) ≤ (un : ℝ) / (ud : ℝ) := by
    rw [← hu]
    exact hulo
  have hmul := mul_le_mul_of_nonneg_right hratio hudR.le
  have hcancel : (un : ℝ) / (ud : ℝ) * (ud : ℝ) = (un : ℝ) := by
    field_simp [hudR.ne']
  rw [hcancel] at hmul
  have hbase : -(1 / 2 : ℝ) * (ud : ℝ) ≤ (un : ℝ) := hmul
  have hfactor :
      (((2 * l + 1) * ud : ℕ) : ℝ) =
        (2 * (l : ℝ) + 1) * (ud : ℝ) := by
    push_cast
    ring
  have hl0 : (0 : ℝ) ≤ l := Nat.cast_nonneg l
  have hnumR :
      0 ≤ 2 * (un : ℝ) + (((2 * l + 1) * ud : ℕ) : ℝ) := by
    rw [hfactor]
    nlinarith
  have hnumZ :
      (0 : ℤ) ≤ 2 * un + ((2 * l + 1) * ud : ℕ) := by
    exact_mod_cast hnumR
  have hcastI :
      ((Int.toNat (2 * un + ((2 * l + 1) * ud : ℕ)) : ℕ) : ℤ) =
        2 * un + ((2 * l + 1) * ud : ℕ) :=
    Int.toNat_of_nonneg hnumZ
  have hcastR :
      (mordellHalfPositiveShiftNumerator un ud l : ℝ) =
        2 * (un : ℝ) + (((2 * l + 1) * ud : ℕ) : ℝ) := by
    unfold mordellHalfPositiveShiftNumerator
    exact_mod_cast hcastI
  rw [hcastR, hu, hfactor]
  field_simp [hudR.ne']
  <;> ring

/-- The negative shifted sample is represented exactly by its natural
numerator and denominator (2u_d). -/
theorem mordellHalfNegativeShiftNumerator_eq
    (un : ℤ) (ud l : ℕ) (u : ℝ)
    (hud : 0 < ud) (hu : u = (un : ℝ) / ud)
    (huhi : u ≤ 1 / 2) :
    (mordellHalfNegativeShiftNumerator un ud l : ℝ) /
        (2 * (ud : ℝ)) =
      -u + (2 * (l : ℝ) + 1) / 2 := by
  have hudR : (0 : ℝ) < (ud : ℝ) := by exact_mod_cast hud
  have hratio : (un : ℝ) / (ud : ℝ) ≤ 1 / 2 := by
    rw [← hu]
    exact huhi
  have hmul := mul_le_mul_of_nonneg_right hratio hudR.le
  have hcancel : (un : ℝ) / (ud : ℝ) * (ud : ℝ) = (un : ℝ) := by
    field_simp
  rw [hcancel] at hmul
  have hbase : (un : ℝ) ≤ (1 / 2 : ℝ) * (ud : ℝ) := hmul
  have hfactor :
      (((2 * l + 1) * ud : ℕ) : ℝ) =
        (2 * (l : ℝ) + 1) * (ud : ℝ) := by
    push_cast
    ring
  have hl0 : (0 : ℝ) ≤ l := Nat.cast_nonneg l
  have hnumR :
      0 ≤ -2 * (un : ℝ) + (((2 * l + 1) * ud : ℕ) : ℝ) := by
    rw [hfactor]
    nlinarith
  have hnumZ :
      (0 : ℤ) ≤ -2 * un + ((2 * l + 1) * ud : ℕ) := by
    exact_mod_cast hnumR
  have hcastI :
      ((Int.toNat (-2 * un + ((2 * l + 1) * ud : ℕ)) : ℕ) : ℤ) =
        -2 * un + ((2 * l + 1) * ud : ℕ) :=
    Int.toNat_of_nonneg hnumZ
  have hcastR :
      (mordellHalfNegativeShiftNumerator un ud l : ℝ) =
        -2 * (un : ℝ) + (((2 * l + 1) * ud : ℕ) : ℝ) := by
    unfold mordellHalfNegativeShiftNumerator
    exact_mod_cast hcastI
  rw [hcastR, hu, hfactor]
  field_simp [hudR.ne']
  <;> ring

/-- Effective positive-shift E word for a half-line sample. -/
def mordellHalfPositiveEWord
    (p P Q sn sd : ℕ) (un : ℤ) (ud m N l : ℕ) : GFx :=
  mordellEFxEffective p P Q sn sd
    (mordellHalfPositiveShiftNumerator un ud l) (2 * ud) m N

/-- Effective negative-shift E word for the reflected half-line sample. -/
def mordellHalfNegativeEWord
    (p P Q sn sd : ℕ) (un : ℤ) (ud m N l : ℕ) : GFx :=
  mordellEFxEffective p P Q sn sd
    (mordellHalfNegativeShiftNumerator un ud l) (2 * ud) m N

/-- The positive-shift E word approximates the exact E-function at its
rational half-line sample. The Watson precision obligation is exposed as a
per-sample schedule contract. -/
theorem mordellHalfPositiveEWord_error
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud l : ℕ) (u : ℝ)
    (hP : 10 ≤ P) (hsn : 0 < sn) (hsd : 0 < sd) (hud : 0 < ud)
    (hu : u = (un : ℝ) / ud) (hulo : -(1 / 2 : ℝ) ≤ u)
    (hWatsonBudget :
      useWatson ((sn : ℝ) / sd)
          ((mordellHalfPositiveShiftNumerator un ud l : ℝ) / (2 * (ud : ℝ))) N →
        2 * (N : ℝ) *
          mordellRhoFxErrorBound p P ((sn : ℝ) / sd)
            ((mordellHalfPositiveShiftNumerator un ud l : ℝ) /
              (2 * (ud : ℝ))) ≤ 1 / 4) :
    ‖GFx.val p (mordellHalfPositiveEWord p P Q sn sd un ud m N l) -
        mordellE ((sn : ℝ) / sd)
          (u + (2 * (l : ℝ) + 1) / 2)‖ ≤
      mordellEFxEffectiveErrorBound p P Q m N sn sd
        (mordellHalfPositiveShiftNumerator un ud l) (2 * ud) := by
  have hden : 0 < 2 * ud := by omega
  have harg := mordellHalfPositiveShiftNumerator_eq un ud l u hud hu hulo
  have hWatsonBudget' :
      useWatson ((sn : ℝ) / sd)
          ((mordellHalfPositiveShiftNumerator un ud l : ℝ) /
            ((2 * ud : ℕ) : ℝ)) N →
        2 * (N : ℝ) *
          mordellRhoFxErrorBound p P ((sn : ℝ) / sd)
            ((mordellHalfPositiveShiftNumerator un ud l : ℝ) /
              ((2 * ud : ℕ) : ℝ)) ≤ 1 / 4 := by
    intro h
    have h' : useWatson ((sn : ℝ) / sd)
        ((mordellHalfPositiveShiftNumerator un ud l : ℝ) /
          (2 * (ud : ℝ))) N := by
      simpa [Nat.cast_mul] using h
    simpa [Nat.cast_mul] using hWatsonBudget h'
  have hE := mordellEFxEffective_error_to_mordellE
    p P Q m N sn sd (mordellHalfPositiveShiftNumerator un ud l) (2 * ud)
    hP hsn hsd hden hWatsonBudget'
  simpa [mordellHalfPositiveEWord, harg] using hE

/-- The reflected E word has the analogous exact rational sample
representation. -/
theorem mordellHalfNegativeEWord_error
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud l : ℕ) (u : ℝ)
    (hP : 10 ≤ P) (hsn : 0 < sn) (hsd : 0 < sd) (hud : 0 < ud)
    (hu : u = (un : ℝ) / ud) (huhi : u ≤ 1 / 2)
    (hWatsonBudget :
      useWatson ((sn : ℝ) / sd)
          ((mordellHalfNegativeShiftNumerator un ud l : ℝ) / (2 * (ud : ℝ))) N →
        2 * (N : ℝ) *
          mordellRhoFxErrorBound p P ((sn : ℝ) / sd)
            ((mordellHalfNegativeShiftNumerator un ud l : ℝ) /
              (2 * (ud : ℝ))) ≤ 1 / 4) :
    ‖GFx.val p (mordellHalfNegativeEWord p P Q sn sd un ud m N l) -
        mordellE ((sn : ℝ) / sd)
          (-u + (2 * (l : ℝ) + 1) / 2)‖ ≤
      mordellEFxEffectiveErrorBound p P Q m N sn sd
        (mordellHalfNegativeShiftNumerator un ud l) (2 * ud) := by
  have hden : 0 < 2 * ud := by omega
  have harg := mordellHalfNegativeShiftNumerator_eq un ud l u hud hu huhi
  have hWatsonBudget' :
      useWatson ((sn : ℝ) / sd)
          ((mordellHalfNegativeShiftNumerator un ud l : ℝ) /
            ((2 * ud : ℕ) : ℝ)) N →
        2 * (N : ℝ) *
          mordellRhoFxErrorBound p P ((sn : ℝ) / sd)
            ((mordellHalfNegativeShiftNumerator un ud l : ℝ) /
              ((2 * ud : ℕ) : ℝ)) ≤ 1 / 4 := by
    intro h
    have h' : useWatson ((sn : ℝ) / sd)
        ((mordellHalfNegativeShiftNumerator un ud l : ℝ) /
          (2 * (ud : ℝ))) N := by
      simpa [Nat.cast_mul] using h
    simpa [Nat.cast_mul] using hWatsonBudget h'
  have hE := mordellEFxEffective_error_to_mordellE
    p P Q m N sn sd (mordellHalfNegativeShiftNumerator un ud l) (2 * ud)
    hP hsn hsd hden hWatsonBudget'
  simpa [mordellHalfNegativeEWord, harg] using hE


/-- Uniform E-error envelope for the effective positive-shift half-line
sample stream. -/
noncomputable def mordellHalfPositiveEErrorBound
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud l : ℕ) : ℝ :=
  mordellEFxEffectiveErrorBound p P Q m N sn sd
    (mordellHalfPositiveShiftNumerator un ud l) (2 * ud)

/-- Uniform E-error envelope for the reflected negative-shift sample stream. -/
noncomputable def mordellHalfNegativeEErrorBound
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud l : ℕ) : ℝ :=
  mordellEFxEffectiveErrorBound p P Q m N sn sd
    (mordellHalfNegativeShiftNumerator un ud l) (2 * ud)

/-- The positive half-line GFx stream, with the effective integer E selector
at every rational shifted sample, is certified against the analytic half-line
integral once the recursive-remainder word is supplied. -/
theorem mordellHalfPositiveEffectiveFx_error
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K Jr : ℕ)
    (σ u : ℝ) (hσpos : 0 < σ) (hσ : σ = (sn : ℝ) / sd)
    (hP : 10 ≤ P) (hsn : 0 < sn) (hsd : 0 < sd) (hud : 0 < ud)
    (hu : u = (un : ℝ) / ud) (hulo : -(1 / 2 : ℝ) ≤ u)
    (huK : 0 < u + K)
    (hWatsonBudget :
      ∀ l, l < K →
        useWatson ((sn : ℝ) / sd)
            ((mordellHalfPositiveShiftNumerator un ud l : ℝ) /
              (2 * (ud : ℝ))) N →
          2 * (N : ℝ) *
            mordellRhoFxErrorBound p P ((sn : ℝ) / sd)
              ((mordellHalfPositiveShiftNumerator un ud l : ℝ) /
                (2 * (ud : ℝ))) ≤ 1 / 4)
    (rHat : GFx) (δR : ℝ)
    (hR : ‖(-1 : ℂ) ^ K * GFx.val p rHat -
        RapproxRecursive σ u K Jr‖ ≤ δR) :
    ‖mordellHalfEffectiveFx p K
        (mordellHalfPositiveEWord p P Q sn sd un ud m N) rHat -
        mordellHalf σ u‖ ≤
      2 * ∑ l ∈ Finset.range K,
        mordellHalfPositiveEErrorBound p P Q m N sn sd un ud l +
      δR + RerrBd σ u K Jr := by
  have hdeltaR : 0 ≤ δR := (norm_nonneg _).trans hR
  have hEpoint : ∀ l, l < K →
      ‖GFx.val p (mordellHalfPositiveEWord p P Q sn sd un ud m N l) -
          mordellE σ (u + (2 * (l : ℝ) + 1) / 2)‖ ≤
        mordellHalfPositiveEErrorBound p P Q m N sn sd un ud l := by
    intro l hl
    have h := mordellHalfPositiveEWord_error
      p P Q m N sn sd un ud l u hP hsn hsd hud hu hulo
      (hWatsonBudget l hl)
    simpa [mordellHalfPositiveEErrorBound, hσ] using h
  have hdeltaE : ∀ l, l < K →
      0 ≤ mordellHalfPositiveEErrorBound p P Q m N sn sd un ud l := by
    intro l hl
    exact (norm_nonneg _).trans (hEpoint l hl)
  exact mordellHalfEffectiveFx_error p K Jr σ u hσpos huK
    (mordellHalfPositiveEWord p P Q sn sd un ud m N) rHat
    (mordellHalfPositiveEErrorBound p P Q m N sn sd un ud) δR
    hdeltaE hdeltaR hEpoint hR


/-- The reflected half-line GFx stream is certified in the same way, using
the rational samples (-u+(2l+1)/2). -/
theorem mordellHalfNegativeEffectiveFx_error
    (p P Q m N sn sd : ℕ) (un : ℤ) (ud K Jr : ℕ)
    (σ u : ℝ) (hσpos : 0 < σ) (hσ : σ = (sn : ℝ) / sd)
    (hP : 10 ≤ P) (hsn : 0 < sn) (hsd : 0 < sd) (hud : 0 < ud)
    (hu : u = (un : ℝ) / ud) (huhi : u ≤ 1 / 2)
    (hnegK : 0 < -u + K)
    (hWatsonBudget :
      ∀ l, l < K →
        useWatson ((sn : ℝ) / sd)
            ((mordellHalfNegativeShiftNumerator un ud l : ℝ) /
              (2 * (ud : ℝ))) N →
          2 * (N : ℝ) *
            mordellRhoFxErrorBound p P ((sn : ℝ) / sd)
              ((mordellHalfNegativeShiftNumerator un ud l : ℝ) /
                (2 * (ud : ℝ))) ≤ 1 / 4)
    (rHat : GFx) (δR : ℝ)
    (hR : ‖(-1 : ℂ) ^ K * GFx.val p rHat -
        RapproxRecursive σ (-u) K Jr‖ ≤ δR) :
    ‖mordellHalfEffectiveFx p K
        (mordellHalfNegativeEWord p P Q sn sd un ud m N) rHat -
        mordellHalf σ (-u)‖ ≤
      2 * ∑ l ∈ Finset.range K,
        mordellHalfNegativeEErrorBound p P Q m N sn sd un ud l +
      δR + RerrBd σ (-u) K Jr := by
  have hdeltaR : 0 ≤ δR := (norm_nonneg _).trans hR
  have hEpoint : ∀ l, l < K →
      ‖GFx.val p (mordellHalfNegativeEWord p P Q sn sd un ud m N l) -
          mordellE σ (-u + (2 * (l : ℝ) + 1) / 2)‖ ≤
        mordellHalfNegativeEErrorBound p P Q m N sn sd un ud l := by
    intro l hl
    have h := mordellHalfNegativeEWord_error
      p P Q m N sn sd un ud l u hP hsn hsd hud hu huhi
      (hWatsonBudget l hl)
    simpa [mordellHalfNegativeEErrorBound, hσ] using h
  have hdeltaE : ∀ l, l < K →
      0 ≤ mordellHalfNegativeEErrorBound p P Q m N sn sd un ud l := by
    intro l hl
    exact (norm_nonneg _).trans (hEpoint l hl)
  exact mordellHalfEffectiveFx_error p K Jr σ (-u) hσpos hnegK
    (mordellHalfNegativeEWord p P Q sn sd un ud m N) rHat
    (mordellHalfNegativeEErrorBound p P Q m N sn sd un ud) δR
    hdeltaE hdeltaR hEpoint hR


/-- Positive half-line evaluator with the recursive Taylor remainder fully
instantiated from rational coefficient and weight words. -/
theorem mordellHalfPositiveEffectiveFx_error_concreteRemainder
    (p P Q m N Jr sn sd : ℕ) (un : ℤ) (ud K : ℕ)
    (σ u : ℝ) (hσpos : 0 < σ) (hσ : σ = (sn : ℝ) / sd)
    (hP : 10 ≤ P) (hsn : 0 < sn) (hsd : 0 < sd) (hud : 0 < ud)
    (hu : u = (un : ℝ) / ud) (hulo : -(1 / 2 : ℝ) ≤ u)
    (huK : 0 < u + K)
    (hJr : Jr ≤ N) (vn : ℤ) (vd : ℕ)
    (hvn : 0 < vn) (hvd : 0 < vd)
    (hremain : u + K = (vn : ℝ) / vd)
    (hNprecision : 8 * (N : ℝ) ≤ 2 ^ p) :
    ‖mordellHalfEffectiveFx p K
        (mordellHalfPositiveEWord p P Q sn sd un ud m N)
        (mordellRapproxConcreteSumFx p P Jr sn sd
          (fun j => mordellRapproxWeightFxRat p P Q vn vd j)) -
        mordellHalf σ u‖ ≤
      2 * ∑ l ∈ Finset.range K,
        mordellHalfPositiveEErrorBound p P Q m N sn sd un ud l +
      (Jr : ℝ) *
        (1 / 2 ^ p +
          mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd *
            mordellRapproxWeightFxRatNormSum Jr u K +
          (mordellCoefRecFiniteNormBound σ N +
            mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd) *
            mordellRapproxWeightFxRatErrorSum p P Q Jr u K) +
      RerrBd σ u K Jr := by
  let δR : ℝ :=
    (Jr : ℝ) *
      (1 / 2 ^ p +
        mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd *
          mordellRapproxWeightFxRatNormSum Jr u K +
        (mordellCoefRecFiniteNormBound σ N +
          mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd) *
          mordellRapproxWeightFxRatErrorSum p P Q Jr u K)
  have hR := mordellRapproxRecursiveConcrete_error_rat
    σ u p P Q N Jr sn sd K vn vd hsd hσ hJr hP hvn hvd hremain
  have hδR : 0 ≤ δR := by
    dsimp [δR]
    exact (norm_nonneg _).trans hR
  have hσrat : 0 < (sn : ℝ) / sd := by positivity
  have hWatsonBudget :
      ∀ l, l < K →
        useWatson ((sn : ℝ) / sd)
            ((mordellHalfPositiveShiftNumerator un ud l : ℝ) /
              (2 * (ud : ℝ))) N →
          2 * (N : ℝ) *
            mordellRhoFxErrorBound p P ((sn : ℝ) / sd)
              ((mordellHalfPositiveShiftNumerator un ud l : ℝ) /
                (2 * (ud : ℝ))) ≤ 1 / 4 := by
    intro l hl hUse
    exact mordellWatsonFxBudget_of_power_precision p P N
      ((sn : ℝ) / sd)
      ((mordellHalfPositiveShiftNumerator un ud l : ℝ) /
        (2 * (ud : ℝ))) hσrat hP hNprecision hUse
  have hhalf := mordellHalfPositiveEffectiveFx_error
    p P Q m N sn sd un ud K Jr σ u hσpos hσ hP hsn hsd hud
    hu hulo huK hWatsonBudget
    (mordellRapproxConcreteSumFx p P Jr sn sd
      (fun j => mordellRapproxWeightFxRat p P Q vn vd j))
    δR (by simpa [δR] using hR)
  simpa [δR] using hhalf

/-- Reflected half-line evaluator with its recursive Taylor remainder
instantiated from the same rational coefficient/weight machinery. -/
theorem mordellHalfNegativeEffectiveFx_error_concreteRemainder
    (p P Q m N Jr sn sd : ℕ) (un : ℤ) (ud K : ℕ)
    (σ u : ℝ) (hσpos : 0 < σ) (hσ : σ = (sn : ℝ) / sd)
    (hP : 10 ≤ P) (hsn : 0 < sn) (hsd : 0 < sd) (hud : 0 < ud)
    (hu : u = (un : ℝ) / ud) (huhi : u ≤ 1 / 2)
    (hnegK : 0 < -u + K)
    (hJr : Jr ≤ N) (vn : ℤ) (vd : ℕ)
    (hvn : 0 < vn) (hvd : 0 < vd)
    (hremain : -u + K = (vn : ℝ) / vd)
    (hNprecision : 8 * (N : ℝ) ≤ 2 ^ p) :
    ‖mordellHalfEffectiveFx p K
        (mordellHalfNegativeEWord p P Q sn sd un ud m N)
        (mordellRapproxConcreteSumFx p P Jr sn sd
          (fun j => mordellRapproxWeightFxRat p P Q vn vd j)) -
        mordellHalf σ (-u)‖ ≤
      2 * ∑ l ∈ Finset.range K,
        mordellHalfNegativeEErrorBound p P Q m N sn sd un ud l +
      (Jr : ℝ) *
        (1 / 2 ^ p +
          mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd *
            mordellRapproxWeightFxRatNormSum Jr (-u) K +
          (mordellCoefRecFiniteNormBound σ N +
            mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd) *
            mordellRapproxWeightFxRatErrorSum p P Q Jr (-u) K) +
      RerrBd σ (-u) K Jr := by
  let δR : ℝ :=
    (Jr : ℝ) *
      (1 / 2 ^ p +
        mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd *
          mordellRapproxWeightFxRatNormSum Jr (-u) K +
        (mordellCoefRecFiniteNormBound σ N +
          mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd) *
          mordellRapproxWeightFxRatErrorSum p P Q Jr (-u) K)
  have hR := mordellRapproxRecursiveConcrete_error_rat
    σ (-u) p P Q N Jr sn sd K vn vd hsd hσ hJr hP hvn hvd hremain
  have hδR : 0 ≤ δR := by
    dsimp [δR]
    exact (norm_nonneg _).trans hR
  have hσrat : 0 < (sn : ℝ) / sd := by positivity
  have hWatsonBudget :
      ∀ l, l < K →
        useWatson ((sn : ℝ) / sd)
            ((mordellHalfNegativeShiftNumerator un ud l : ℝ) /
              (2 * (ud : ℝ))) N →
          2 * (N : ℝ) *
            mordellRhoFxErrorBound p P ((sn : ℝ) / sd)
              ((mordellHalfNegativeShiftNumerator un ud l : ℝ) /
                (2 * (ud : ℝ))) ≤ 1 / 4 := by
    intro l hl hUse
    exact mordellWatsonFxBudget_of_power_precision p P N
      ((sn : ℝ) / sd)
      ((mordellHalfNegativeShiftNumerator un ud l : ℝ) /
        (2 * (ud : ℝ))) hσrat hP hNprecision hUse
  have hhalf := mordellHalfNegativeEffectiveFx_error
    p P Q m N sn sd un ud K Jr σ u hσpos hσ hP hsn hsd hud
    hu huhi hnegK hWatsonBudget
    (mordellRapproxConcreteSumFx p P Jr sn sd
      (fun j => mordellRapproxWeightFxRat p P Q vn vd j))
    δR (by simpa [δR] using hR)
  simpa [δR] using hhalf


/-- Pair the positive and reflected negative fixed-point half-line programs
before applying the Mordell unit phase and conjugation. -/
noncomputable def mordellHalfPairEffectiveFx
    (p K : ℕ)
    (ePlus eMinus : ℕ → GFx) (rPlus rMinus : GFx) : ℂ :=
  mordellHalfEffectiveFx p K ePlus rPlus +
    mordellHalfEffectiveFx p K eMinus rMinus

/-- The paired arithmetic half-line program inherits the sum of the two
one-sided error budgets. -/
theorem mordellHalfPairEffectiveFx_error
    (p K Jr : ℕ) (σ u : ℝ)
    (ePlus eMinus : ℕ → GFx) (rPlus rMinus : GFx)
    (εPlus εMinus : ℝ)
    (hPlus :
      ‖mordellHalfEffectiveFx p K ePlus rPlus -
          mordellHalf σ u‖ ≤ εPlus)
    (hMinus :
      ‖mordellHalfEffectiveFx p K eMinus rMinus -
          mordellHalf σ (-u)‖ ≤ εMinus) :
    ‖mordellHalfPairEffectiveFx p K ePlus eMinus rPlus rMinus -
        (mordellHalf σ u + mordellHalf σ (-u))‖ ≤
      εPlus + εMinus := by
  have hdecomp :
      mordellHalfPairEffectiveFx p K ePlus eMinus rPlus rMinus -
          (mordellHalf σ u + mordellHalf σ (-u)) =
        (mordellHalfEffectiveFx p K ePlus rPlus - mordellHalf σ u) +
          (mordellHalfEffectiveFx p K eMinus rMinus -
            mordellHalf σ (-u)) := by
    unfold mordellHalfPairEffectiveFx
    ring
  rw [hdecomp]
  exact (norm_add_le _ _).trans (add_le_add hPlus hMinus)

end ThreeTen
end DirichletDivisor
