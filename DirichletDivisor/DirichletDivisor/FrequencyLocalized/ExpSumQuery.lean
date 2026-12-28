import DirichletDivisor.FrequencyLocalized.ExpSumGrid
import DirichletDivisor.FrequencyLocalized.CubicTableQueryError
import DirichletDivisor.FrequencyLocalized.CubicTableEntryError

/-!
# WP9(b'): general-degree table query error (generalizing `CubicTableQueryError` to degree `S`)

The query reads the stored grid moments `T r ≈ Σ k^{l+r} e(P₀(k))` for `r ≤ S(D−1)` and forms the
Taylor combination with the offset polynomial `phasePoly S δ`.  Its error is
`η · Σ_n (2π)^n/n! · (Σ_s |δ_s|)^n` from the stored-entry error `η` (the `ℓ¹` mass of the
coefficients of `Q^n` is at most `(Σ_s |δ_s|)^n`).
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem phasePoly_succ (S : ℕ) (β : ℕ → ℝ) :
    phasePoly (S + 1) β = phasePoly S β + C (β (S + 1)) * X ^ (S + 1) := by
  unfold phasePoly
  rw [Finset.sum_Icc_succ_top (by omega)]

theorem realCoeffDom_phasePoly (S : ℕ) (δ : ℕ → ℝ) :
    RealCoeffDom (phasePoly S δ) (phasePoly S (fun s => |δ s|)) := by
  induction S with
  | zero => intro m; simp [phasePoly]
  | succ S ih =>
    rw [phasePoly_succ, phasePoly_succ]
    exact ih.add (realCoeffDom_monomial _ _)

theorem phasePoly_natDegree_le (S : ℕ) (δ : ℕ → ℝ) : (phasePoly S δ).natDegree ≤ S := by
  induction S with
  | zero => simp [phasePoly]
  | succ S ih =>
    rw [phasePoly_succ]
    refine (Polynomial.natDegree_add_le _ _).trans (max_le (ih.trans (by omega)) ?_)
    exact (Polynomial.natDegree_C_mul_X_pow_le _ _)

theorem phasePoly_eval_one (S : ℕ) (δ : ℕ → ℝ) :
    (phasePoly S δ).eval 1 = ∑ s ∈ Finset.Icc 1 S, δ s := by
  rw [phasePoly_eval]; simp

/-- `ℓ¹` mass of the first `S n + 1` coefficients of `Qⁿ`. -/
theorem phasePoly_pow_l1_le (S : ℕ) (δ : ℕ → ℝ) (n : ℕ) :
    ∑ r ∈ Finset.range (S * n + 1), ‖((phasePoly S δ) ^ n).coeff r‖ ≤
      (∑ s ∈ Finset.Icc 1 S, |δ s|) ^ n := by
  have hd := (realCoeffDom_phasePoly S δ).pow n
  have h1 : ∑ r ∈ Finset.range (S * n + 1), ‖((phasePoly S δ) ^ n).coeff r‖ ≤
      ∑ r ∈ Finset.range (S * n + 1), ((phasePoly S (fun s => |δ s|)) ^ n).coeff r :=
    Finset.sum_le_sum fun r _ => hd r
  have hdeg : ((phasePoly S (fun s => |δ s|)) ^ n).natDegree ≤ S * n :=
    (Polynomial.natDegree_pow_le).trans (by
      have := phasePoly_natDegree_le S (fun s => |δ s|)
      nlinarith)
  have hev := Polynomial.eval_eq_sum_range' (p := (phasePoly S (fun s => |δ s|)) ^ n)
    (n := S * n + 1) (by omega) (1 : ℝ)
  simp only [one_pow, mul_one] at hev
  have hev' : ((phasePoly S (fun s => |δ s|)) ^ n).eval 1 = (∑ s ∈ Finset.Icc 1 S, |δ s|) ^ n := by
    rw [Polynomial.eval_pow, phasePoly_eval_one]
  linarith [hev, hev', h1]

/-- The query value computed from stored entries `T r`. -/
noncomputable def polyQueryApprox (D S : ℕ) (δ : ℕ → ℝ) (T : ℕ → ℂ) : ℂ :=
  ∑ n ∈ Finset.range D,
    ((2 * (Real.pi : ℂ) * Complex.I) ^ n / (n.factorial : ℂ)) *
      ∑ r ∈ Finset.range (S * n + 1),
        ((((phasePoly S δ) ^ n).coeff r : ℝ) : ℂ) * T r

theorem polyInterpApprox_eq_polyQuery (N l D S : ℕ) (P₀ : ℝ[X]) (δ : ℕ → ℝ) :
    polyInterpApprox N l D P₀ (phasePoly S δ) =
      polyQueryApprox D S δ (fun r => polyExpSum N (l + r) P₀) := by
  unfold polyInterpApprox polyQueryApprox
  refine Finset.sum_congr rfl fun n _ => ?_
  congr 1
  have hdeg : ((phasePoly S δ) ^ n).natDegree ≤ S * n :=
    (Polynomial.natDegree_pow_le).trans (by
      have := phasePoly_natDegree_le S δ
      nlinarith)
  refine Finset.sum_subset (Finset.range_subset_range.2 (by omega)) fun r _ hr => ?_
  have : ((phasePoly S δ) ^ n).coeff r = 0 :=
    Polynomial.coeff_eq_zero_of_natDegree_lt (by rw [Finset.mem_range] at hr; omega)
  simp [this]

theorem polyQueryApprox_sub_le (D S : ℕ) (δ : ℕ → ℝ) (T U : ℕ → ℂ) (η : ℝ)
    (h : ∀ r ≤ S * D, ‖T r - U r‖ ≤ η) :
    ‖polyQueryApprox D S δ T - polyQueryApprox D S δ U‖ ≤
      η * ∑ n ∈ Finset.range D,
        (2 * Real.pi) ^ n / (n.factorial : ℝ) * (∑ s ∈ Finset.Icc 1 S, |δ s|) ^ n := by
  unfold polyQueryApprox
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun n hn => ?_)
  have hnD : n < D := Finset.mem_range.mp hn
  rw [← mul_sub, norm_mul]
  have h2pi : ‖2 * (Real.pi : ℂ) * Complex.I‖ = 2 * Real.pi := by
    have h := norm_twoPiI_real 1
    simpa using h
  have hc : ‖(2 * (Real.pi : ℂ) * Complex.I) ^ n / (n.factorial : ℂ)‖ =
      (2 * Real.pi) ^ n / (n.factorial : ℝ) := by
    rw [norm_div, norm_pow, h2pi, Complex.norm_natCast]
  have hη : 0 ≤ η := le_trans (norm_nonneg _) (h 0 (Nat.zero_le _))
  have hin : ‖∑ r ∈ Finset.range (S * n + 1),
        ((((phasePoly S δ) ^ n).coeff r : ℝ) : ℂ) * T r -
      ∑ r ∈ Finset.range (S * n + 1),
        ((((phasePoly S δ) ^ n).coeff r : ℝ) : ℂ) * U r‖ ≤
      η * (∑ s ∈ Finset.Icc 1 S, |δ s|) ^ n := by
    rw [← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans ?_
    calc ∑ r ∈ Finset.range (S * n + 1),
          ‖((((phasePoly S δ) ^ n).coeff r : ℝ) : ℂ) * T r -
            ((((phasePoly S δ) ^ n).coeff r : ℝ) : ℂ) * U r‖
        ≤ ∑ r ∈ Finset.range (S * n + 1), η * ‖((phasePoly S δ) ^ n).coeff r‖ := by
          refine Finset.sum_le_sum fun r hr => ?_
          have hr' := Finset.mem_range.mp hr
          rw [← mul_sub, norm_mul, Complex.norm_real]
          refine (mul_le_mul_of_nonneg_left (h r ?_) (norm_nonneg _)).trans (le_of_eq (mul_comm _ _))
          have : S * n ≤ S * D := Nat.mul_le_mul_left S hnD.le
          omega
      _ = η * ∑ r ∈ Finset.range (S * n + 1), ‖((phasePoly S δ) ^ n).coeff r‖ := by
          rw [Finset.mul_sum]
      _ ≤ η * (∑ s ∈ Finset.Icc 1 S, |δ s|) ^ n :=
          mul_le_mul_of_nonneg_left (phasePoly_pow_l1_le S δ n) hη
  rw [hc]
  exact (mul_le_mul_of_nonneg_left hin (by positivity)).trans (le_of_eq (by ring))

/-- **Total query error at degree `S`**: stored-entry error `η` (doubled by the Taylor weights) plus
the interpolation error. -/
theorem polyQuery_total_error (N l D S : ℕ) (P₀ : ℝ[X]) (δ : ℕ → ℝ) (ρ : ℝ)
    (hρ : ρ / (D.succ : ℝ) ≤ 1 / 2)
    (hQ : ∀ k ∈ Finset.range N, 2 * Real.pi * |(phasePoly S δ).eval (k : ℝ)| ≤ ρ)
    (hL : 2 * Real.pi * ∑ s ∈ Finset.Icc 1 S, |δ s| ≤ 1 / 2)
    (T : ℕ → ℂ) (η : ℝ) (hT : ∀ r ≤ S * D, ‖T r - polyExpSum N (l + r) P₀‖ ≤ η) :
    ‖polyQueryApprox D S δ T - polyExpSum N l (P₀ + phasePoly S δ)‖ ≤
      2 * η + (N : ℝ) ^ (l + 1) * (ρ ^ D / (D.factorial : ℝ) * 2) := by
  have hη : 0 ≤ η := le_trans (norm_nonneg _) (hT 0 (Nat.zero_le _))
  have hL0 : 0 ≤ ∑ s ∈ Finset.Icc 1 S, |δ s| := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hser := cubicQuery_series_le D _ hL0 hL
  have hpert := polyQueryApprox_sub_le D S δ T (fun r => polyExpSum N (l + r) P₀) η hT
  have e1 := polyInterpApprox_eq_polyQuery N l D S P₀ δ
  have hgrid := polyExpSum_interp_error N l D P₀ (phasePoly S δ) ρ hρ hQ
  have hq : ‖polyQueryApprox D S δ (fun r => polyExpSum N (l + r) P₀) -
      polyExpSum N l (P₀ + phasePoly S δ)‖ ≤ (N : ℝ) ^ (l + 1) * (ρ ^ D / (D.factorial : ℝ) * 2) := by
    rw [← e1, norm_sub_rev]
    exact hgrid
  have step := norm_sub_le_norm_sub_add_norm_sub (polyQueryApprox D S δ T)
    (polyQueryApprox D S δ (fun r => polyExpSum N (l + r) P₀))
    (polyExpSum N l (P₀ + phasePoly S δ))
  have hmul : η * ∑ n ∈ Finset.range D,
      (2 * Real.pi) ^ n / (n.factorial : ℝ) * (∑ s ∈ Finset.Icc 1 S, |δ s|) ^ n ≤ η * 2 :=
    mul_le_mul_of_nonneg_left hser hη
  linarith

/-- **Fixed-point query error at degree `S`** (generalizes `cubicTable_query_fx_error`): the table
entries are the fixed-point FFT rows at `P₀ = m₁ X/2^T + polyPhasePoly a d b`. -/
theorem polyQuery_fx_error (q P l N T D S : ℕ) (hN : 1 ≤ N) (hNR : N ≤ 2 ^ T)
    (a : ℕ → ℤ) (d : ℕ) (b : ℤ) (hb : 0 < b) (hq : 5 ≤ q) (hP : 10 ≤ P)
    (hE : thetaRationalPhaseError q P ≤ 1) (m₁ : ℤ) (δ : ℕ → ℝ) (ρ : ℝ)
    (hρ : ρ / (D.succ : ℝ) ≤ 1 / 2)
    (hQ : ∀ k ∈ Finset.range N, 2 * Real.pi * |(phasePoly S δ).eval (k : ℝ)| ≤ ρ)
    (hL : 2 * Real.pi * ∑ s ∈ Finset.Icc 1 S, |δ s| ≤ 1 / 2) :
    ‖polyQueryApprox D S δ
          (fun r => gfxEv (q + 2) (fxEvalMX (fftMachinePairs T (q + 2) (twiddleWord q P T))
            (phaseInputFx q P (l + r) N (2 ^ T) a d b)) (-(m₁ : ZMod (2 ^ T)))) -
        polyExpSum N l
          ((Polynomial.C ((m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ)) * Polynomial.X +
            polyPhasePoly a d b) + phasePoly S δ)‖ ≤
      2 * ((N : ℝ) ^ (l + S * D) *
          (((fftFactors T).length : ℝ) * 3 ^ (fftFactors T).length / 2 ^ (q + 2) +
            (2 * ((fftFactors T).length : ℝ) + 1) * 6 ^ (fftFactors T).length *
              thetaRationalPhaseError q P)) +
        (N : ℝ) ^ (l + 1) * (ρ ^ D / (D.factorial : ℝ) * 2) := by
  have hE0 := thetaRationalPhaseError_nonneg q P
  have hN' : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  set n := (fftFactors T).length with hn
  set K : ℝ := (n : ℝ) * 3 ^ n / 2 ^ (q + 2) +
    (2 * (n : ℝ) + 1) * 6 ^ n * thetaRationalPhaseError q P with hK
  have hK0 : 0 ≤ K := by rw [hK]; positivity
  refine polyQuery_total_error N l D S _ δ ρ hρ hQ hL _
    ((N : ℝ) ^ (l + S * D) * K) ?_
  intro r hr
  have hrow := cubicTableRowFx_error_simple q P (l + r) N T a d b hb hq hP hNR m₁ hE
  have hb2 := rowErrBound_le q P (l + r) N n hN hE
  have hmono : (N : ℝ) ^ (l + r) ≤ (N : ℝ) ^ (l + S * D) :=
    pow_le_pow_right₀ hN' (by omega)
  refine hrow.trans (hb2.trans ?_)
  exact mul_le_mul_of_nonneg_right hmono hK0

end ThreeTen
end DirichletDivisor
