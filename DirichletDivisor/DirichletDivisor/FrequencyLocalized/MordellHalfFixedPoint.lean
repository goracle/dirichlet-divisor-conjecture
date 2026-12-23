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
    rw [← integral_const_mul]
    exact setIntegral_congr_fun measurableSet_Ioi (fun y _ => mordellRemInt_eq σ u K y)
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
    rw [RapproxRecursive_eq, Rapprox]
    ring
  rw [hkey, norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
  simpa [RerrBd] using mordellRem_taylor σ hσ.le (u + K) hu Jr

/-- Arithmetic error of the half-line assembly, before the analytic
Taylor-remainder error is added. -/
theorem mordellHalfEffectiveFx_error_to_recursiveApprox
    (p K Jr : ℕ) (σ u : ℝ) (m N : ℕ)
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
    apply Finset.sum_congr rfl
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
    rw [hsumDiff]
    ring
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
        exact norm_add_le _ _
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
    p K Jr σ u 0 0 eHat rHat δE δR hδE hδR hE hR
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
    p K Jr σ u m N eHat
    (mordellRapproxConcreteSumFx p P Jr sn sd
      (fun j => mordellRapproxWeightFxRat p P Q vn vd j))
    δE δR hδE hδR hE hR

end ThreeTen
end DirichletDivisor
