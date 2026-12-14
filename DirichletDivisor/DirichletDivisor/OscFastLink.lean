import DirichletDivisor.BandOverhang
import DirichletDivisor.ThreeTen.FourierB2
import DirichletDivisor.ThreeTen.DualTail

set_option linter.style.whitespace false

/-!
# Linking the fast evaluator to the repo's `Osc`

The repo's `oscS ψ N Y = ∫ -(1/2) Σ_{a ≤ Y} a B₂({(N+t)/a}) dψ(t)`.  Shift by shift (`x = N+t`):

* `oscF_trunc`: truncating the Fourier series of `B₂` at `n ≤ M` costs `Y²/(2π² M)`;
* `oscFM_fast`: the truncated sum equals the smooth middle part plus the `J` dyadic bands, and
  replacing the bands by the polynomial evaluator `colFast` costs the `band_fast_total` error
  plus the overhang `J Y²/M`;
* `smooth_error_le`: averaging a uniform pointwise error against `ψ` keeps the bound;
* `oscS_fast_error`: the combined statement for `oscS`.

Hypotheses are explicit; integrability of the two shifted integrands is assumed (not proved).
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset MeasureTheory

/-- Column coefficients `a ↦ a` for `a ≤ Y` (capped at `Y`, so bounded by `Y`). -/
noncomputable def cfun (Y : ℕ) : ℕ → ℝ := fun a => ((min a Y : ℕ) : ℝ)

theorem cfun_abs_le (Y a : ℕ) : |cfun Y a| ≤ (Y : ℝ) := by
  unfold cfun
  rw [abs_of_nonneg (Nat.cast_nonneg _)]
  exact_mod_cast min_le_right a Y

theorem hiF_cfun (N : ℝ) (Y n : ℕ) :
    hiF (cfun Y) N Y n
      = ∑ a ∈ Ioc 0 Y, (a : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))) := by
  unfold hiF
  rw [icc_one_eq_ioc]
  apply Finset.sum_congr rfl
  intro a ha
  have : a ≤ Y := (Finset.mem_Ioc.1 ha).2
  unfold cfun
  rw [Nat.min_eq_left this]

theorem sum_range_succ_eq_icc (g : ℕ → ℝ) (hg0 : g 0 = 0) (M : ℕ) :
    ∑ n ∈ Finset.range (M + 1), g n = ∑ n ∈ Icc 1 M, g n := by
  induction M with
  | zero => simp [hg0]
  | succ M ih =>
    rw [Finset.sum_range_succ, ih, Finset.sum_Icc_succ_top (by omega)]

theorem tail_bound (g : ℕ → ℝ) (hg : ∀ n : ℕ, |g n| ≤ 1 / (n : ℝ) ^ 2) (M : ℕ)
    (hM : 1 ≤ (M : ℝ)) : ‖∑' k : ℕ, g (k + (M + 1))‖ ≤ 1 / (M : ℝ) := by
  obtain ⟨hs, hle⟩ := tsum_inv_sq_shift_le M hM
  refine (tsum_of_norm_bounded hs.hasSum (fun k => ?_)).trans hle
  have e : (((k + (M + 1) : ℕ)) : ℝ) = (k : ℝ) + M + 1 := by push_cast; ring
  have h := hg (k + (M + 1))
  rw [e] at h
  rw [Real.norm_eq_abs]
  exact h

/-- One column: the Fourier series of `B₂` truncated at `n ≤ M`. -/
theorem B2_trunc (x : ℝ) (hx : 0 ≤ x) (M : ℕ) (hM : 1 ≤ (M : ℝ)) :
    |Real.pi ^ 2 * B2 (fr x)
      - ∑ n ∈ Finset.range (M + 1), 1 / (n : ℝ) ^ 2 * Real.cos (2 * Real.pi * (n : ℝ) * x)|
      ≤ 1 / (M : ℝ) := by
  let g : ℕ → ℝ := fun n => 1 / (n : ℝ) ^ 2 * Real.cos (2 * Real.pi * (n : ℝ) * x)
  have hhs : HasSum g (Real.pi ^ 2 * B2 (fr x)) := B2_fr_hasSum x hx
  have hsplit : ∑ i ∈ Finset.range (M + 1), g i + ∑' i : ℕ, g (i + (M + 1))
      = ∑' i : ℕ, g i := by
    first
      | exact Summable.sum_add_tsum_nat_add (M + 1) hhs.summable
      | exact sum_add_tsum_nat_add (M + 1) hhs.summable
      | exact (Summable.sum_add_tsum_nat_add' (M + 1) hhs.summable)
  rw [hhs.tsum_eq] at hsplit
  have hgb : ∀ n : ℕ, |g n| ≤ 1 / (n : ℝ) ^ 2 := by
    intro n
    have hn : 0 ≤ 1 / (n : ℝ) ^ 2 := by positivity
    show |1 / (n : ℝ) ^ 2 * Real.cos (2 * Real.pi * (n : ℝ) * x)| ≤ 1 / (n : ℝ) ^ 2
    rw [abs_mul, abs_of_nonneg hn]
    calc 1 / (n : ℝ) ^ 2 * |Real.cos (2 * Real.pi * (n : ℝ) * x)| ≤ 1 / (n : ℝ) ^ 2 * 1 :=
          mul_le_mul_of_nonneg_left (Real.abs_cos_le_one _) hn
      _ = 1 / (n : ℝ) ^ 2 := mul_one _
  have ht := tail_bound g hgb M hM
  have e : Real.pi ^ 2 * B2 (fr x) - ∑ n ∈ Finset.range (M + 1), g n
      = ∑' k : ℕ, g (k + (M + 1)) := by linarith
  show |Real.pi ^ 2 * B2 (fr x) - ∑ n ∈ Finset.range (M + 1), g n| ≤ 1 / (M : ℝ)
  rw [e, ← Real.norm_eq_abs]
  exact ht

/-- The integrand of `oscS` at the shifted point `x = N + t`. -/
noncomputable def oscF (Y : ℕ) (x : ℝ) : ℝ :=
  -(1 / 2) * ∑ a ∈ Ioc 0 Y, (a : ℝ) * B2 (fr (x / (a : ℝ)))

/-- The Fourier sum truncated at `n ≤ M`, regrouped by frequency. -/
noncomputable def oscFM (Y M : ℕ) (x : ℝ) : ℝ :=
  -(1 / (2 * Real.pi ^ 2)) * ∑ n ∈ Icc 1 M, 1 / (n : ℝ) ^ 2 * hiF (cfun Y) x Y n

/-- Truncated inner Fourier sum of column `a`. -/
noncomputable def osT (x : ℝ) (M a : ℕ) : ℝ :=
  ∑ n ∈ Finset.range (M + 1), 1 / (n : ℝ) ^ 2 * Real.cos (2 * Real.pi * (n : ℝ) * (x / (a : ℝ)))

theorem osT_regroup (x : ℝ) (Y M : ℕ) :
    ∑ a ∈ Ioc 0 Y, (a : ℝ) * osT x M a
      = ∑ n ∈ Icc 1 M, 1 / (n : ℝ) ^ 2 * hiF (cfun Y) x Y n := by
  have h0 : ∀ a : ℕ, osT x M a
      = ∑ n ∈ Icc 1 M, 1 / (n : ℝ) ^ 2 * Real.cos (2 * Real.pi * (n : ℝ) * (x / (a : ℝ))) := by
    intro a
    unfold osT
    exact sum_range_succ_eq_icc
      (fun n => 1 / (n : ℝ) ^ 2 * Real.cos (2 * Real.pi * (n : ℝ) * (x / (a : ℝ)))) (by simp) M
  simp_rw [h0, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro n _
  rw [hiF_cfun, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro a _
  ring

/-- **Truncation of the Fourier series of `Osc`** at one shift. -/
theorem oscF_trunc (Y M : ℕ) (hM : 1 ≤ (M : ℝ)) (x : ℝ) (hx : 0 ≤ x) :
    |oscF Y x - oscFM Y M x| ≤ (Y : ℝ) ^ 2 / (2 * Real.pi ^ 2 * M) := by
  have hpi : Real.pi ^ 2 ≠ 0 := by positivity
  have hM0 : (0 : ℝ) < M := by linarith
  have hdiff : oscF Y x - oscFM Y M x
      = -(1 / (2 * Real.pi ^ 2)) *
        ∑ a ∈ Ioc 0 Y, (a : ℝ) * (Real.pi ^ 2 * B2 (fr (x / (a : ℝ))) - osT x M a) := by
    have e : ∑ a ∈ Ioc 0 Y, (a : ℝ) * (Real.pi ^ 2 * B2 (fr (x / (a : ℝ))) - osT x M a)
        = Real.pi ^ 2 * ∑ a ∈ Ioc 0 Y, (a : ℝ) * B2 (fr (x / (a : ℝ)))
          - ∑ a ∈ Ioc 0 Y, (a : ℝ) * osT x M a := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro a _
      ring
    rw [e]
    unfold oscF oscFM
    rw [← osT_regroup x Y M]
    field_simp
    ring
  have hR : ∀ a ∈ Ioc 0 Y,
      |(a : ℝ) * (Real.pi ^ 2 * B2 (fr (x / (a : ℝ))) - osT x M a)|
        ≤ (Y : ℝ) * (1 / (M : ℝ)) := by
    intro a ha
    have hay : (a : ℝ) ≤ Y := by exact_mod_cast (Finset.mem_Ioc.1 ha).2
    rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg a)]
    have h := B2_trunc (x / (a : ℝ)) (div_nonneg hx (Nat.cast_nonneg a)) M hM
    unfold osT
    exact mul_le_mul hay h (abs_nonneg _) (Nat.cast_nonneg Y)
  have hsum : |∑ a ∈ Ioc 0 Y, (a : ℝ) * (Real.pi ^ 2 * B2 (fr (x / (a : ℝ))) - osT x M a)|
      ≤ (Y : ℝ) * ((Y : ℝ) * (1 / (M : ℝ))) := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc ∑ a ∈ Ioc 0 Y, |(a : ℝ) * (Real.pi ^ 2 * B2 (fr (x / (a : ℝ))) - osT x M a)|
        ≤ ∑ a ∈ Ioc 0 Y, (Y : ℝ) * (1 / (M : ℝ)) := Finset.sum_le_sum hR
      _ = (Y : ℝ) * ((Y : ℝ) * (1 / (M : ℝ))) := by
          rw [Finset.sum_const, Nat.card_Ioc, nsmul_eq_mul]
          simp
  rw [hdiff, abs_mul, abs_neg, abs_of_nonneg (by positivity)]
  calc 1 / (2 * Real.pi ^ 2) * |∑ a ∈ Ioc 0 Y, (a : ℝ)
          * (Real.pi ^ 2 * B2 (fr (x / (a : ℝ))) - osT x M a)|
      ≤ 1 / (2 * Real.pi ^ 2) * ((Y : ℝ) * ((Y : ℝ) * (1 / (M : ℝ)))) :=
        mul_le_mul_of_nonneg_left hsum (by positivity)
    _ = (Y : ℝ) ^ 2 / (2 * Real.pi ^ 2 * M) := by
        field_simp

/-- The evaluator's value at shift `x`: middle part plus the polynomial band evaluations. -/
noncomputable def oscG (Hc : ℝ) (J : ℕ) (Y M : ℕ) (A x : ℝ) : ℝ :=
  -(1 / (2 * Real.pi ^ 2)) *
    (∑ h ∈ Icc 1 M, middleWeight Hc h * hiF (cfun Y) x Y h
      + ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
          cfun Y a * colFast (Hc * 2 ^ j) x A (fastOrder x A) a)

theorem abs_helper (u ov B Q : ℝ) (h1 : |u + ov| ≤ B) (h2 : |ov| ≤ Q) : |u| ≤ B + Q := by
  rw [abs_le] at h1 h2 ⊢
  constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]

theorem scale_helper (k p q B : ℝ) (hk : 0 ≤ k) (h : |p - q| ≤ B) :
    |-k * p - (-k * q)| ≤ k * B := by
  have e : -k * p - (-k * q) = -k * (p - q) := by ring
  rw [e, abs_mul, abs_neg, abs_of_nonneg hk]
  exact mul_le_mul_of_nonneg_left h hk

/-- **Fast evaluation of the truncated sum at one shift.** -/
theorem oscFM_fast (Hc : ℝ) (J : ℕ) (m M Mc Y : ℕ) (A x : ℝ)
    (hm1 : 1 ≤ m) (hmH : (m : ℝ) ≤ Hc) (hmM : m ≤ M) (hM1 : 1 ≤ M)
    (hJ : (M : ℝ) ≤ Hc * 2 ^ J) (hMc : 4 * (Hc * 2 ^ J) ≤ (Mc : ℝ))
    (hx1 : 1 ≤ x) (hA : 0 ≤ A) (hxA : (120 * A) ^ (60 : ℝ) ≤ x)
    (hxH : x ^ (1 / 15 : ℝ) ≤ Hc) (hxY : (Y : ℝ) ≤ x ^ (11 / 30 : ℝ)) :
    |oscFM Y M x - oscG Hc J Y M A x|
      ≤ (1 / (2 * Real.pi ^ 2)) *
        ((J : ℝ) * (x ^ (11 / 30 : ℝ) * ((Y : ℝ) * (fastConst * x ^ (-A))))
          + (J : ℝ) * ((Y : ℝ) * (Y : ℝ) / (M : ℝ))) := by
  have hHc : 0 < Hc := by
    have : 1 ≤ x ^ (1 / 15 : ℝ) := Real.one_le_rpow hx1 (by norm_num)
    linarith
  have hHM : M ≤ Mc := by
    have h2 : 0 ≤ Hc * 2 ^ J := by positivity
    have : (M : ℝ) ≤ Mc := by linarith
    exact_mod_cast this
  have key := weighted_fast_error Hc J m M Mc hm1 hmH hmM hHM hJ hMc x A hx1 hA hxA hxH Y hxY
    (cfun Y) (Y : ℝ) (cfun_abs_le Y)
  have ov := overhang_le Hc hHc J M Mc hM1 hHM x Y (cfun Y) (Y : ℝ) (cfun_abs_le Y)
  have hu := abs_helper _ _ _ _ key ov
  unfold oscFM oscG
  exact scale_helper _ _ _ _ (by positivity) hu

/-- The pointwise error budget. -/
noncomputable def errBound (J Y M : ℕ) (A x : ℝ) : ℝ :=
  (Y : ℝ) ^ 2 / (2 * Real.pi ^ 2 * M)
    + (1 / (2 * Real.pi ^ 2)) *
      ((J : ℝ) * (x ^ (11 / 30 : ℝ) * ((Y : ℝ) * (fastConst * x ^ (-A))))
        + (J : ℝ) * ((Y : ℝ) * (Y : ℝ) / (M : ℝ)))

/-- **One shift:** the exact `Osc` integrand is within `errBound` of the fast evaluation. -/
theorem osc_shift_error (Hc : ℝ) (J : ℕ) (m M Mc Y : ℕ) (A x : ℝ)
    (hm1 : 1 ≤ m) (hmH : (m : ℝ) ≤ Hc) (hmM : m ≤ M) (hM1 : 1 ≤ M)
    (hJ : (M : ℝ) ≤ Hc * 2 ^ J) (hMc : 4 * (Hc * 2 ^ J) ≤ (Mc : ℝ))
    (hx1 : 1 ≤ x) (hA : 0 ≤ A) (hxA : (120 * A) ^ (60 : ℝ) ≤ x)
    (hxH : x ^ (1 / 15 : ℝ) ≤ Hc) (hxY : (Y : ℝ) ≤ x ^ (11 / 30 : ℝ)) :
    |oscF Y x - oscG Hc J Y M A x| ≤ errBound J Y M A x := by
  have hMr : (1 : ℝ) ≤ M := by exact_mod_cast hM1
  have hx0 : 0 ≤ x := by linarith
  have h1 := oscF_trunc Y M hMr x hx0
  have h2 := oscFM_fast Hc J m M Mc Y A x hm1 hmH hmM hM1 hJ hMc hx1 hA hxA hxH hxY
  have e : oscF Y x - oscG Hc J Y M A x
      = (oscF Y x - oscFM Y M x) + (oscFM Y M x - oscG Hc J Y M A x) := by ring
  rw [e]
  unfold errBound
  exact (abs_add_le _ _).trans (add_le_add h1 h2)

/-- Averaging a uniform pointwise error against a probability measure. -/
theorem smooth_error_le {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L) (F G : ℝ → ℝ)
    (N E : ℝ) (hF : Integrable (fun t => F (N + t)) ψ) (hG : Integrable (fun t => G (N + t)) ψ)
    (hE : ∀ t, |t| ≤ L → |F (N + t) - G (N + t)| ≤ E) :
    |∫ t, F (N + t) ∂ψ - ∫ t, G (N + t) ∂ψ| ≤ E := by
  have := h.prob
  rw [← integral_sub hF hG]
  have hae : ∀ᵐ t ∂ψ, ‖F (N + t) - G (N + t)‖ ≤ E := by
    filter_upwards [h.supp] with t ht
    rw [Real.norm_eq_abs]
    exact hE t ht
  have h3 := norm_integral_le_of_norm_le_const hae
  rw [Real.norm_eq_abs] at h3
  first
    | simpa using h3
    | simpa [Measure.real] using h3

/-- **`Osc` is evaluated fast, up to `E`.**  `oscS ψ N Y` (the repo's oscillatory part) differs
from the `ψ`-average of the fast evaluator by at most `E`, provided the window hypotheses hold at
every shift `N + t`, `|t| ≤ L`, and `errBound ≤ E` there.  Integrability of the two shifted
integrands is assumed. -/
theorem oscS_fast_error {ψ : Measure ℝ} {L : ℝ} (hψ : CompactMeanZero ψ L) (N : ℝ) (Y : ℕ)
    (Hc : ℝ) (J : ℕ) (m M Mc : ℕ) (A E : ℝ)
    (hm1 : 1 ≤ m) (hmH : (m : ℝ) ≤ Hc) (hmM : m ≤ M) (hM1 : 1 ≤ M)
    (hJ : (M : ℝ) ≤ Hc * 2 ^ J) (hMc : 4 * (Hc * 2 ^ J) ≤ (Mc : ℝ)) (hA : 0 ≤ A)
    (hwin : ∀ t : ℝ, |t| ≤ L →
      1 ≤ N + t ∧ (120 * A) ^ (60 : ℝ) ≤ N + t ∧ (N + t) ^ (1 / 15 : ℝ) ≤ Hc
        ∧ (Y : ℝ) ≤ (N + t) ^ (11 / 30 : ℝ) ∧ errBound J Y M A (N + t) ≤ E)
    (hFint : Integrable (fun t => oscF Y (N + t)) ψ)
    (hGint : Integrable (fun t => oscG Hc J Y M A (N + t)) ψ) :
    |oscS ψ N Y - ∫ t, oscG Hc J Y M A (N + t) ∂ψ| ≤ E := by
  have hs : oscS ψ N Y = ∫ t, oscF Y (N + t) ∂ψ := rfl
  rw [hs]
  refine smooth_error_le hψ (oscF Y) (oscG Hc J Y M A) N E hFint hGint ?_
  intro t ht
  obtain ⟨h1, h2, h3, h4, h5⟩ := hwin t ht
  exact (osc_shift_error Hc J m M Mc Y A (N + t) hm1 hmH hmM hM1 hJ hMc h1 hA h2 h3 h4).trans h5

end ThreeTen
end DirichletDivisor
