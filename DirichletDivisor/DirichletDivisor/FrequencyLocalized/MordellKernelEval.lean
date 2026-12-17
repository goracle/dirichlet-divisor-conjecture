module

public import DirichletDivisor.FrequencyLocalized.MordellRemainder

@[expose] public section

set_option linter.style.whitespace false

/-!
# Assembly of the Mordell kernel evaluator (real-number level)

`mordellKApprox τ u K m N Jr` is the explicit approximant

`conj( θ · (Ĥ(u) + Ĥ(−u)) )`,  `Ĥ(u) = 2 Σ_{l<K} (−1)^l Ê(σ, u+(2l+1)/2) + (−1)^K T_{Jr}`,

where `Ê` is the Watson series (when `4N+2 ≤ πv²/σ`) or the truncated entire series with
`⌈2w⌉+m` double-terms, and `T_{Jr}` is the Taylor evaluation of the remainder.  The error is
bounded by the explicit sum `mordellKErrBd`.  Parameters are chosen later to meet a target `ε`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set Finset
open scoped Classical

/-- Truncated entire series (regime A). -/
noncomputable def entireApprox (σ v : ℝ) (m : ℕ) : ℂ :=
  ∑ n ∈ Finset.range (2 * (⌈2 * mordellW σ v⌉₊ + m)),
    (mordellLin v) ^ n / ((n.factorial : ℕ) : ℂ) * (gaussMoment σ n : ℂ)

/-- Watson series (regime B). -/
noncomputable def watsonApprox (σ v : ℝ) (N : ℕ) : ℂ :=
  ∑ m ∈ range N, (-((Real.pi * σ : ℝ) : ℂ)) ^ m / (m.factorial : ℂ) *
    (((2 * m).factorial : ℂ) / (mordellRate v) ^ (2 * m + 1))

/-- The regime test: Watson when `v > 0` and `4N+2 ≤ w`. -/
def useWatson (σ v : ℝ) (N : ℕ) : Prop := 0 < v ∧ 4 * (N : ℝ) + 2 ≤ mordellW σ v

/-- Approximation of `E(σ, v)`. -/
noncomputable def Eapprox (σ v : ℝ) (m N : ℕ) : ℂ :=
  if useWatson σ v N then watsonApprox σ v N else entireApprox σ v m

/-- Error bound for `Eapprox`. -/
noncomputable def EerrBd (σ v : ℝ) (m N : ℕ) : ℝ :=
  if useWatson σ v N then (1 / 2 : ℝ) ^ N * (1 / (mordellRate v).re)
  else 16 / 3 * mordellAmp σ v * Real.exp (mordellW σ v) * (1 / 2 : ℝ) ^ m

theorem Eapprox_err (σ v : ℝ) (hσ : 0 < σ) (m N : ℕ) :
    ‖mordellE σ v - Eapprox σ v m N‖ ≤ EerrBd σ v m N := by
  unfold Eapprox EerrBd
  by_cases h : useWatson σ v N
  · rw [if_pos h, if_pos h]
    exact mordellE_watson_geo σ v hσ h.1 N h.2
  · rw [if_neg h, if_neg h]
    exact mordellE_trunc_eps σ v hσ m

/-- Taylor evaluation of the remainder. -/
noncomputable def Rapprox (σ u : ℝ) (K Jr : ℕ) : ℂ :=
  (-1 : ℂ) ^ K * ∑ j ∈ range Jr,
    mordellCoef σ j * ((j.factorial : ℂ) / (mordellRate (u + K)) ^ (j + 1))

/-- Error bound for `Rapprox`. -/
noncomputable def RerrBd (σ u : ℝ) (K Jr : ℕ) : ℝ :=
  remD σ Jr * 8 ^ Jr * ((Jr.factorial : ℝ) / ((mordellRate (u + K)).re) ^ (Jr + 1))

/-- Approximation of the half-line integral. -/
noncomputable def halfApprox (σ u : ℝ) (K m N Jr : ℕ) : ℂ :=
  2 * ∑ l ∈ range K, (-1 : ℂ) ^ l * Eapprox σ (u + (2 * (l : ℝ) + 1) / 2) m N +
    Rapprox σ u K Jr

noncomputable def halfErrBd (σ u : ℝ) (K m N Jr : ℕ) : ℝ :=
  2 * ∑ l ∈ range K, EerrBd σ (u + (2 * (l : ℝ) + 1) / 2) m N + RerrBd σ u K Jr

theorem half_approx_err (σ u : ℝ) (hσ : 0 < σ) (K m N Jr : ℕ) (hu : 0 < u + K) :
    ‖mordellHalf σ u - halfApprox σ u K m N Jr‖ ≤ halfErrBd σ u K m N Jr := by
  have hexp := mordellHalf_expand σ u hσ K
  have hR : ∫ y in Ioi (0 : ℝ), mordellRemInt σ u K y =
      (-1 : ℂ) ^ K * ∫ y in Ioi (0 : ℝ),
        sechGauss σ (y : ℂ) * Complex.exp (-(mordellRate (u + K) * (y : ℂ))) := by
    rw [← integral_const_mul]
    exact setIntegral_congr_fun measurableSet_Ioi (fun y _ => mordellRemInt_eq σ u K y)
  have key : mordellHalf σ u - halfApprox σ u K m N Jr =
      2 * ∑ l ∈ range K, (-1 : ℂ) ^ l *
        (mordellE σ (u + (2 * (l : ℝ) + 1) / 2) - Eapprox σ (u + (2 * (l : ℝ) + 1) / 2) m N) +
      (-1 : ℂ) ^ K * ((∫ y in Ioi (0 : ℝ),
        sechGauss σ (y : ℂ) * Complex.exp (-(mordellRate (u + K) * (y : ℂ)))) -
        ∑ j ∈ range Jr,
          mordellCoef σ j * ((j.factorial : ℂ) / (mordellRate (u + K)) ^ (j + 1))) := by
    rw [hexp, hR]
    unfold halfApprox Rapprox
    simp only [mul_sub, Finset.sum_sub_distrib]
    ring
  rw [key]
  refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [norm_mul]
    have h2 : ‖(2 : ℂ)‖ = 2 := by simp
    rw [h2]
    refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun l _ => ?_))
    rw [norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
    exact Eapprox_err σ _ hσ m N
  · rw [norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
    exact mordellRem_taylor σ hσ.le (u + K) hu Jr

/-- The explicit kernel approximant (conjugated, as `mordellK`). -/
noncomputable def mordellKApprox (τ u : ℝ) (K m N Jr : ℕ) : ℂ :=
  (starRingEnd ℂ) (mordellTheta *
    (halfApprox (2 * τ) u K m N Jr + halfApprox (2 * τ) (-u) K m N Jr))

noncomputable def mordellKErrBd (τ u : ℝ) (K m N Jr : ℕ) : ℝ :=
  halfErrBd (2 * τ) u K m N Jr + halfErrBd (2 * τ) (-u) K m N Jr

theorem mordellK_approx_err (τ u : ℝ) (hτ : 0 < τ) (K m N Jr : ℕ)
    (hu1 : 0 < u + K) (hu2 : 0 < -u + K) :
    ‖mordellKApprox τ u K m N Jr - mordellK τ u‖ ≤ mordellKErrBd τ u K m N Jr := by
  have hσ : 0 < 2 * τ := by linarith
  unfold mordellKApprox mordellK
  rw [← map_sub, RCLike.norm_conj, mordellInt_split (2 * τ) u hσ, ← mul_sub, norm_mul,
    mordellTheta_norm_eq_one, one_mul]
  have h1 := half_approx_err (2 * τ) u hσ K m N Jr hu1
  have h2 := half_approx_err (2 * τ) (-u) hσ K m N Jr hu2
  have e : halfApprox (2 * τ) u K m N Jr + halfApprox (2 * τ) (-u) K m N Jr -
      (mordellHalf (2 * τ) u + mordellHalf (2 * τ) (-u)) =
      -((mordellHalf (2 * τ) u - halfApprox (2 * τ) u K m N Jr) +
        (mordellHalf (2 * τ) (-u) - halfApprox (2 * τ) (-u) K m N Jr)) := by ring
  rw [e, norm_neg]
  exact (norm_add_le _ _).trans (add_le_add h1 h2)

end ThreeTen
end DirichletDivisor
