module

public import DirichletDivisor.FrequencyLocalized.MordellCoeffSize
public import DirichletDivisor.FrequencyLocalized.QuadEpsCoef

@[expose] public section

set_option linter.style.whitespace false

/-!
# Cell-free moment-weighted sums of the edge window polynomial

`∑_{j<n} ‖edgeEwinCoef σ c d β n j‖ ρ^j (j+1)! ≤ n ∑_{k<n} ‖edgeEcoef σ c k‖ (|d| + n|β|ρ)^k`,
with explicit right sides for the dyadic centre.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem ewin_leaf_le (σ c d β ρ : ℝ) (n : ℕ) (hρ : 0 ≤ ρ) :
    ∑ j ∈ range n, ‖edgeEwinCoef σ c d β n j‖ * (ρ ^ j * ((j + 1).factorial : ℝ)) ≤
      n * ∑ k ∈ range n, ‖edgeEcoef σ c k‖ * (|d| + |β| * (n * ρ)) ^ k := by
  have h1 : ∑ j ∈ range n, ‖edgeEwinCoef σ c d β n j‖ * (ρ ^ j * ((j + 1).factorial : ℝ)) ≤
      ∑ j ∈ range n, ‖edgeEwinCoef σ c d β n j‖ * (n * (n * ρ) ^ j) := by
    apply Finset.sum_le_sum; intro j hj
    exact mul_le_mul_of_nonneg_left (fact_weight_le n j (Finset.mem_range.1 hj) ρ hρ) (norm_nonneg _)
  have h2 := ewin_sum_le σ c d β (n * ρ) n (by positivity)
  calc _ ≤ _ := h1
    _ = n * ∑ j ∈ range n, ‖edgeEwinCoef σ c d β n j‖ * (n * ρ) ^ j := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun j _ => ?_); ring
    _ ≤ _ := mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg _)

/-- Dyadic centre, no smallness: `∑_{k<n} ‖E_k‖ s^k ≤ (2/q) n max(1, 2πs/q)^n`, `q = π√2 c`. -/
theorem E_sum_dyadic_gen (σ c s : ℝ) (n : ℕ) (hσ : 0 ≤ σ) (hc : 0 < c) (hs : 0 ≤ s) :
    ∑ k ∈ range n, ‖edgeEcoef σ c k‖ * s ^ k ≤
      2 / (Real.pi * Real.sqrt 2 * c) * (n * (max 1 (2 * Real.pi * s / (Real.pi * Real.sqrt 2 * c))) ^ n) := by
  have hq : 0 < Real.pi * Real.sqrt 2 * c := by positivity
  set q := Real.pi * Real.sqrt 2 * c with hqd
  set r : ℝ := 2 * Real.pi * s / q with hr
  have hr0 : 0 ≤ r := by positivity
  have h1 : ∀ k ∈ range n, ‖edgeEcoef σ c k‖ * s ^ k ≤ (2 / q) * (max 1 r) ^ n := by
    intro k hk
    have hkn := Finset.mem_range.1 hk
    have := norm_edgeEcoef_le σ c k hσ hc
    calc _ ≤ 2 * (2 * Real.pi) ^ k / q ^ (k + 1) * s ^ k :=
          mul_le_mul_of_nonneg_right this (by positivity)
      _ = (2 / q) * r ^ k := by
          rw [hr, div_pow, pow_succ]; field_simp; ring
      _ ≤ (2 / q) * (max 1 r) ^ n := by
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          calc r ^ k ≤ (max 1 r) ^ k := pow_le_pow_left₀ hr0 (le_max_right _ _) k
            _ ≤ (max 1 r) ^ n := pow_le_pow_right₀ (le_max_left _ _) hkn.le
  refine (Finset.sum_le_sum h1).trans ?_
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  apply le_of_eq; ring

/-- **Pole-centred coefficients are geometric**: `‖E_k(σ,0)‖ ≤ (3/√σ) (2π M)^k`, `M = max 1 (2/(πσ))`. -/
theorem norm_edgeEcoef_zero_geom (σ : ℝ) (k : ℕ) (hσ : 0 < σ) :
    ‖edgeEcoef σ 0 k‖ ≤ 3 / Real.sqrt σ * (2 * Real.pi * max 1 (2 / (Real.pi * σ))) ^ k := by
  have hb : 0 < Real.pi * σ := by positivity
  set b := Real.pi * σ with hbd
  set M := max 1 (2 / b) with hM
  have hM1 : 1 ≤ M := le_max_left _ _
  have hF : (0 : ℝ) < k.factorial := by exact_mod_cast Nat.factorial_pos k
  set K := (k + 1) / 2 with hK
  have hKk : K ≤ k := by omega
  have hk2 : k ≤ 2 * K := by omega
  have h0 := norm_edgeEcoef_zero_le σ k hσ
  rw [MeasureTheory.integral_const_mul] at h0
  -- Gaussian moment
  have hI0 : ∫ y in Set.Ioi (0 : ℝ), Real.exp (-(b * y ^ 2)) = Real.sqrt (Real.pi / b) / 2 := by
    simp only [← neg_mul]; exact integral_gaussian_Ioi b
  have hI1 : ∫ y in Set.Ioi (0 : ℝ), Real.exp (-(b / 2 * y ^ 2)) = Real.sqrt (Real.pi / (b / 2)) / 2 := by
    simp only [← neg_mul]; exact integral_gaussian_Ioi (b / 2)
  have hint0 : MeasureTheory.IntegrableOn (fun y : ℝ => Real.exp (-(b * y ^ 2))) (Set.Ioi 0) := by
    have := integrableOn_pow_gauss b hb 0; simpa [MeasureTheory.IntegrableOn] using this
  have hint1 : MeasureTheory.IntegrableOn (fun y : ℝ => Real.exp (-(b / 2 * y ^ 2))) (Set.Ioi 0) := by
    have := integrableOn_pow_gauss (b / 2) (by positivity) 0; simpa [MeasureTheory.IntegrableOn] using this
  have hG : ∫ y in Set.Ioi (0 : ℝ), y ^ k * Real.exp (-(b * y ^ 2)) ≤
      Real.sqrt (Real.pi / b) / 2 + (K.factorial : ℝ) * (2 / b) ^ K * (Real.sqrt (Real.pi / (b / 2)) / 2) := by
    rw [← hI0, ← mul_one ((K.factorial : ℝ) * (2 / b) ^ K)]
    calc _ ≤ ∫ y in Set.Ioi (0 : ℝ), (Real.exp (-(b * y ^ 2)) +
          (K.factorial : ℝ) * (2 / b) ^ K * Real.exp (-(b / 2 * y ^ 2))) := by
          refine MeasureTheory.setIntegral_mono_on (integrableOn_pow_gauss b hb k)
            (hint0.add (hint1.const_mul _)) measurableSet_Ioi (fun y hy => ?_)
          have hy0 : 0 ≤ y := le_of_lt hy
          have h1 : y ^ k ≤ 1 + y ^ (2 * K) := by
            by_cases hy1 : y ≤ 1
            · have := pow_le_one₀ hy0 hy1 (n := k); have := pow_nonneg hy0 (2 * K); linarith
            · have := pow_le_pow_right₀ (le_of_lt (not_le.1 hy1)) hk2
              have := pow_nonneg hy0 k; linarith [one_le_pow₀ (n := 2 * K) (le_of_lt (not_le.1 hy1))]
          have h2 := pow_two_le_gauss b y hb K
          have h3 := Real.exp_pos (-(b * y ^ 2))
          calc y ^ k * Real.exp (-(b * y ^ 2)) ≤ (1 + y ^ (2 * K)) * Real.exp (-(b * y ^ 2)) :=
                mul_le_mul_of_nonneg_right h1 h3.le
            _ = Real.exp (-(b * y ^ 2)) + y ^ (2 * K) * Real.exp (-(b * y ^ 2)) := by ring
            _ ≤ _ := by linarith
      _ = _ := by
          rw [MeasureTheory.integral_add hint0 (hint1.const_mul _), MeasureTheory.integral_const_mul, hI1]
          ring_nf

  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have e1 : Real.sqrt (Real.pi / b) = 1 / Real.sqrt σ := by
    rw [hbd, show Real.pi / (Real.pi * σ) = 1 / σ by field_simp, Real.sqrt_div (by norm_num), Real.sqrt_one]
  have e2 : Real.sqrt (Real.pi / (b / 2)) = Real.sqrt 2 / Real.sqrt σ := by
    rw [hbd, show Real.pi / (Real.pi * σ / 2) = 2 / σ by field_simp, Real.sqrt_div (by norm_num)]
  rw [e1, e2] at hG
  have hKf : (K.factorial : ℝ) ≤ k.factorial := by exact_mod_cast Nat.factorial_le hKk
  have hKM : (2 / b) ^ K ≤ M ^ K := pow_le_pow_left₀ (by positivity) (le_max_right _ _) K
  have hMK : M ^ K ≤ M ^ k := pow_le_pow_right₀ hM1 hKk
  have hs2 : Real.sqrt 2 ≤ 3 / 2 := by rw [Real.sqrt_le_left (by norm_num)]; norm_num
  have hpk : 0 ≤ (2 * Real.pi) ^ k := by positivity
  have hq1 : (1 : ℝ) / k.factorial ≤ 1 := by rw [div_le_one hF]; exact_mod_cast Nat.one_le_iff_ne_zero.2 (Nat.factorial_ne_zero k)
  have hq2 : (K.factorial : ℝ) / k.factorial ≤ 1 := by rw [div_le_one hF]; exact hKf
  calc ‖edgeEcoef σ 0 k‖ ≤ 2 * ((2 * Real.pi) ^ k / (k.factorial : ℝ) *
        ∫ y in Set.Ioi (0 : ℝ), y ^ k * Real.exp (-(b * y ^ 2))) := by
        refine h0.trans (le_of_eq ?_); ring
    _ ≤ 2 * ((2 * Real.pi) ^ k / (k.factorial : ℝ) * (1 / Real.sqrt σ / 2 +
        (K.factorial : ℝ) * (2 / b) ^ K * (Real.sqrt 2 / Real.sqrt σ / 2))) := by
        gcongr
    _ = (2 * Real.pi) ^ k / Real.sqrt σ * (1 / k.factorial + Real.sqrt 2 * ((K.factorial : ℝ) / k.factorial) * (2 / b) ^ K) := by
        field_simp
    _ ≤ (2 * Real.pi) ^ k / Real.sqrt σ * (1 + Real.sqrt 2 * 1 * M ^ k) := by
        gcongr
        exact hKM.trans hMK
    _ ≤ (2 * Real.pi) ^ k / Real.sqrt σ * (3 * M ^ k) := by
        gcongr
        have : (1 : ℝ) ≤ M ^ k := one_le_pow₀ hM1
        nlinarith
    _ = _ := by rw [mul_pow]; ring

/-- Pole centre, no smallness: `∑_{k<n} ‖E_k(0)‖ s^k ≤ (3/√σ) n max(1, 2π M s)^n`. -/
theorem E_sum_pole_gen (σ s : ℝ) (n : ℕ) (hσ : 0 < σ) (hs : 0 ≤ s) :
    ∑ k ∈ range n, ‖edgeEcoef σ 0 k‖ * s ^ k ≤
      3 / Real.sqrt σ * (n * (max 1 (2 * Real.pi * max 1 (2 / (Real.pi * σ)) * s)) ^ n) := by
  set M := max 1 (2 / (Real.pi * σ)) with hM
  have hM1 : 1 ≤ M := le_max_left _ _
  set r : ℝ := 2 * Real.pi * M * s with hr
  have hr0 : 0 ≤ r := by positivity
  have h1 : ∀ k ∈ range n, ‖edgeEcoef σ 0 k‖ * s ^ k ≤ 3 / Real.sqrt σ * (max 1 r) ^ n := by
    intro k hk
    have hkn := Finset.mem_range.1 hk
    have := norm_edgeEcoef_zero_geom σ k hσ
    calc _ ≤ 3 / Real.sqrt σ * (2 * Real.pi * M) ^ k * s ^ k :=
          mul_le_mul_of_nonneg_right this (by positivity)
      _ = 3 / Real.sqrt σ * r ^ k := by rw [hr, mul_pow, mul_pow, mul_pow]; ring
      _ ≤ 3 / Real.sqrt σ * (max 1 r) ^ n := by
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          calc r ^ k ≤ (max 1 r) ^ k := pow_le_pow_left₀ hr0 (le_max_right _ _) k
            _ ≤ (max 1 r) ^ n := pow_le_pow_right₀ (le_max_left _ _) hkn.le
  refine (Finset.sum_le_sum h1).trans ?_
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  apply le_of_eq; ring

/-- Peeled part with the moment weight. -/
theorem peeled_leaf_le (σ u0 β Yp ρ : ℝ) (Np n : ℕ) (hσ : 0 < σ) (hYp : 0 ≤ Yp) (hNp : 0 < Np)
    (hρ : 0 ≤ ρ) (hu0 : u0 ≤ 0) (hu1 : 0 ≤ u0 + 1) :
    ∑ k ∈ range n, ‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k * iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))‖ *
      (ρ ^ k * ((k + 1).factorial : ℝ)) ≤
      2 * Yp * ((n : ℝ) * n * (max 1 (2 * Real.pi * |β| * Yp * ρ)) ^ n) := by
  set X := 2 * Real.pi * |β| * Yp * ρ with hX
  have hX0 : 0 ≤ X := by positivity
  have hF : ∀ k : ℕ, (0 : ℝ) < k.factorial := fun k => by exact_mod_cast Nat.factorial_pos k
  have h1 : ∀ k ∈ range n, ‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
      iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))‖ * (ρ ^ k * ((k + 1).factorial : ℝ)) ≤
      2 * Yp * ((n : ℝ) * (max 1 X) ^ n) := by
    intro k hk
    have hkn := Finset.mem_range.1 hk
    have h := norm_peeled_deriv_le σ Yp Np k u0 hσ hYp hNp hu0 hu1
    rw [norm_mul, norm_inv, Complex.norm_natCast, norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs]
    have hk := hF k
    have hf : ((k + 1).factorial : ℝ) = (k + 1) * k.factorial := by
      rw [Nat.factorial_succ]; push_cast; ring
    have e : (k.factorial : ℝ)⁻¹ * (|β| ^ k * (2 * Yp * (2 * Real.pi * Yp) ^ k)) *
        (ρ ^ k * ((k + 1).factorial : ℝ)) = 2 * Yp * ((k + 1) * X ^ k) := by
      rw [hf, hX]; field_simp; ring
    calc _ ≤ (k.factorial : ℝ)⁻¹ * (|β| ^ k * (2 * Yp * (2 * Real.pi * Yp) ^ k)) *
          (ρ ^ k * ((k + 1).factorial : ℝ)) := by gcongr
      _ = 2 * Yp * ((k + 1) * X ^ k) := e
      _ ≤ 2 * Yp * ((n : ℝ) * (max 1 X) ^ n) := by
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          have hk1 : ((k : ℝ) + 1) ≤ n := by exact_mod_cast hkn
          have hp : X ^ k ≤ (max 1 X) ^ n := (pow_le_pow_left₀ hX0 (le_max_right _ _) k).trans
            (pow_le_pow_right₀ (le_max_left _ _) hkn.le)
          exact mul_le_mul hk1 hp (by positivity) (Nat.cast_nonneg _)
  refine (Finset.sum_le_sum h1).trans ?_
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  apply le_of_eq; ring

/-- The size parameter of the moment-weighted leaf sums. -/
noncomputable def mordellLeafR (σ δ β ρ : ℝ) (n : ℕ) : ℝ :=
  max (2 * Real.pi * |β| * mordellYmax σ δ * ρ)
    (max (64 * (n * (|β| * ρ)) / Real.sqrt σ)
      (2 * Real.pi * max 1 (2 / (Real.pi * σ)) * (Real.sqrt σ / 16 + n * (|β| * ρ))))

theorem leaf_from_size (n : ℕ) (c : ℕ → ℂ) (A m ρ : ℝ) (hρ : 0 ≤ ρ)
    (hs : ∑ k ∈ range n, ‖c k‖ * ((n : ℝ) * ρ) ^ k ≤ A * m ^ n) :
    ∑ k ∈ range n, ‖c k‖ * (ρ ^ k * ((k + 1).factorial : ℝ)) ≤ n * (A * m ^ n) := by
  calc _ ≤ ∑ k ∈ range n, (n : ℝ) * (‖c k‖ * ((n : ℝ) * ρ) ^ k) := by
        apply Finset.sum_le_sum; intro k hk
        have := fact_weight_le n k (Finset.mem_range.1 hk) ρ hρ
        calc _ ≤ ‖c k‖ * ((n : ℝ) * ((n : ℝ) * ρ) ^ k) := mul_le_mul_of_nonneg_left this (norm_nonneg _)
          _ = _ := by ring
    _ = (n : ℝ) * ∑ k ∈ range n, ‖c k‖ * ((n : ℝ) * ρ) ^ k := by rw [← Finset.mul_sum]
    _ ≤ _ := mul_le_mul_of_nonneg_left hs (Nat.cast_nonneg _)

theorem leaf_finish (n : ℕ) (hn : 1 ≤ n) (A B m M : ℝ) (hAB : A ≤ B) (hA : 0 ≤ A) (hm0 : 0 ≤ m)
    (hmM : m ≤ M) : (n : ℝ) * (A * m ^ n) ≤ B * ((n : ℝ) * n * M ^ n) := by
  have h1 : m ^ n ≤ M ^ n := pow_le_pow_left₀ hm0 hmM n
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hB : 0 ≤ B := hA.trans hAB
  have hM : 0 ≤ M ^ n := (pow_nonneg hm0 n).trans h1
  have h2 : A * m ^ n ≤ B * M ^ n := mul_le_mul hAB h1 (pow_nonneg hm0 n) hB
  have h3 : (n : ℝ) ≤ n * n := by nlinarith
  calc (n : ℝ) * (A * m ^ n) ≤ (n : ℝ) * (B * M ^ n) := mul_le_mul_of_nonneg_left h2 (by positivity)
    _ = B * ((n : ℝ) * M ^ n) := by ring
    _ ≤ B * ((n : ℝ) * n * M ^ n) := by
        apply mul_le_mul_of_nonneg_left _ hB
        exact mul_le_mul_of_nonneg_right h3 hM

theorem pole_ratio_le (σ c t : ℝ) (hσ : 0 < σ) (hc : 0 ≤ c) (hcp : c ≤ edgeA σ) (ht : 0 ≤ t) :
    (c + t) / poleT σ ≤ max 1 (64 * t / Real.sqrt σ) := by
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hT : poleT σ = Real.sqrt σ / 8 := poleT_eq σ
  have hT0 : 0 < poleT σ := poleT_pos σ hσ
  rw [div_le_iff₀ hT0, hT]
  unfold edgeA at hcp
  by_cases h : 8 * t ≤ Real.sqrt σ / 2
  · have : (1 : ℝ) ≤ max 1 (64 * t / Real.sqrt σ) := le_max_left _ _
    nlinarith [mul_le_mul_of_nonneg_right this hsq.le]
  · rw [not_le] at h
    have h2 : 64 * t / Real.sqrt σ * Real.sqrt σ = 64 * t := by field_simp
    have : 64 * t / Real.sqrt σ ≤ max 1 (64 * t / Real.sqrt σ) := le_max_right _ _
    have h3 := mul_le_mul_of_nonneg_right this hsq.le
    nlinarith

theorem leaf_edgeSel_le_riem (σ u0 β ρ δ : ℝ) (hσ : 0 < σ) (hρ : 0 ≤ ρ) (hσ2 : ¬σ ≤ 1 / 2)
    (hu1 : |u0 + 1 / 2| ≤ 1 / 4) (hu0 : 0 ≤ 2 * u0 + 1) :
    ∑ k ∈ range (edgeSelN σ u0 δ), ‖edgeSelCoeff σ u0 β δ k‖ * (ρ ^ k * ((k + 1).factorial : ℝ)) ≤
      mordellCoeffAmp σ δ * ((edgeSelN σ u0 δ : ℝ) * edgeSelN σ u0 δ *
        (max 1 (mordellLeafR σ δ β ρ (edgeSelN σ u0 δ))) ^ edgeSelN σ u0 δ) := by
  have habs := abs_le.1 hu1
  have hep : 0 ≤ edgeYp δ := centralY_nonneg _
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hA := mordellCoeffAmp_nonneg σ δ
  have hYm : edgeYp δ ≤ mordellYmax σ δ := le_trans (le_max_right _ _) (le_max_left _ _)
  have hXR : ∀ m : ℕ, 2 * Real.pi * |β| * edgeYp δ * ρ ≤ mordellLeafR σ δ β ρ m := by
    intro m
    refine le_trans ?_ (le_max_left _ _)
    have : 0 ≤ 2 * Real.pi * |β| * ρ := by positivity
    nlinarith
  have hnorm : ∀ (z w : ℂ), ‖z + mordellTheta⁻¹ * w‖ ≤ ‖z‖ + ‖w‖ := fun z w => by
    have := norm_add_le z (mordellTheta⁻¹ * w); rwa [norm_theta_inv_mul] at this
  have hpeel := fun (Np n : ℕ) (hNp : 0 < Np) => peeled_leaf_le σ u0 β (edgeYp δ) ρ Np n hσ hep hNp hρ
    (by linarith [habs.1, habs.2]) (by linarith [habs.1])
  have hNp : 0 < edgeNp σ δ := by unfold edgeNp; omega
  unfold edgeSelN edgeSelCoeff
  simp only [if_neg hσ2]
  by_cases hp : u0 + 1 / 2 ≤ edgeA σ
  · simp only [if_pos hp]
    unfold mordellEdgeCoeffD
    set n := 2 * poleM σ δ with hn
    set R := mordellLeafR σ δ β ρ n with hR
    have hmax1 : (1 : ℝ) ≤ max 1 R := le_max_left _ _
    have hT : 0 ≤ (max 1 R) ^ n := by positivity
    have h1 : ∑ k ∈ range n, ‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ)) +
        mordellTheta⁻¹ * edgeEwinCoef σ 0 (u0 + 1 / 2 - 0) β n k‖ * (ρ ^ k * ((k + 1).factorial : ℝ)) ≤
        ∑ k ∈ range n, (‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
          iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ))‖ *
            (ρ ^ k * ((k + 1).factorial : ℝ)) +
          ‖edgeEwinCoef σ 0 (u0 + 1 / 2 - 0) β n k‖ * (ρ ^ k * ((k + 1).factorial : ℝ))) := by
      apply Finset.sum_le_sum; intro k _
      have := hnorm ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
          iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ)))
        (edgeEwinCoef σ 0 (u0 + 1 / 2 - 0) β n k)
      have h0 : 0 ≤ ρ ^ k * ((k + 1).factorial : ℝ) := by positivity
      nlinarith
    refine h1.trans ?_
    rw [Finset.sum_add_distrib]
    have h2 := hpeel (edgeNp σ δ) n hNp
    have h3 := (ewin_leaf_le σ 0 (u0 + 1 / 2 - 0) β ρ n hρ).trans
      (mul_le_mul_of_nonneg_left (E_sum_pole_gen σ (|u0 + 1 / 2 - 0| + |β| * (n * ρ)) n hσ (by positivity))
        (Nat.cast_nonneg _))
    have hs : 2 * Real.pi * max 1 (2 / (Real.pi * σ)) * (|u0 + 1 / 2 - 0| + |β| * (n * ρ)) ≤ R := by
      refine le_trans ?_ (le_trans (le_max_right _ _) (le_max_right _ _))
      rw [sub_zero, abs_of_nonneg (by linarith [habs.1])]
      have hM : 0 ≤ 2 * Real.pi * max 1 (2 / (Real.pi * σ)) := by positivity
      have : u0 + 1 / 2 ≤ Real.sqrt σ / 16 := by unfold edgeA at hp; exact hp
      have e : |β| * (n * ρ) = n * (|β| * ρ) := by ring
      rw [e]
      exact mul_le_mul_of_nonneg_left (by linarith) hM
    have hmx : max 1 (2 * Real.pi * max 1 (2 / (Real.pi * σ)) * (|u0 + 1 / 2 - 0| + |β| * (n * ρ))) ≤ max 1 R :=
      max_le_max le_rfl hs
    have hmxn := pow_le_pow_left₀ (le_trans zero_le_one (le_max_left _ _)) hmx n
    have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg _
    have h3' : ∑ j ∈ range n, ‖edgeEwinCoef σ 0 (u0 + 1 / 2 - 0) β n j‖ * (ρ ^ j * ((j + 1).factorial : ℝ)) ≤
        3 / Real.sqrt σ * ((n : ℝ) * n * (max 1 R) ^ n) := by
      refine h3.trans ?_
      calc (n : ℝ) * (3 / Real.sqrt σ * (n * (max 1 (2 * Real.pi * max 1 (2 / (Real.pi * σ)) *
            (|u0 + 1 / 2 - 0| + |β| * (n * ρ)))) ^ n)) =
          3 / Real.sqrt σ * ((n : ℝ) * n * (max 1 (2 * Real.pi * max 1 (2 / (Real.pi * σ)) *
            (|u0 + 1 / 2 - 0| + |β| * (n * ρ)))) ^ n) := by ring
        _ ≤ _ := by gcongr
    have h2' : ∑ k ∈ range n, ‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ))‖ *
          (ρ ^ k * ((k + 1).factorial : ℝ)) ≤ 2 * edgeYp δ * ((n : ℝ) * n * (max 1 R) ^ n) := by
      refine h2.trans ?_
      have : (max 1 (2 * Real.pi * |β| * edgeYp δ * ρ)) ^ n ≤ (max 1 R) ^ n :=
        pow_le_pow_left₀ (le_trans zero_le_one (le_max_left _ _)) (max_le_max le_rfl (hXR n)) n
      have h4 : 0 ≤ 2 * edgeYp δ * ((n : ℝ) * n) := by positivity
      calc _ = 2 * edgeYp δ * ((n : ℝ) * n) * (max 1 (2 * Real.pi * |β| * edgeYp δ * ρ)) ^ n := by ring
        _ ≤ 2 * edgeYp δ * ((n : ℝ) * n) * (max 1 R) ^ n := mul_le_mul_of_nonneg_left this h4
        _ = _ := by ring
    have h5 : 0 ≤ (n : ℝ) * n * (max 1 R) ^ n := by positivity
    have hc3 : 3 / Real.sqrt σ ≤ 15 / Real.sqrt σ := div_le_div_of_nonneg_right (by norm_num) hsq.le
    unfold mordellCoeffAmp
    have h6 := centralY_nonneg δ
    have h7 := edgeY_nonneg σ δ
    have h9 := chebAmp_pos δ
    have h8 : 0 ≤ (6 * centralY δ + 2 * edgeY σ δ + chebAmp δ) * ((n : ℝ) * n * (max 1 R) ^ n) := by positivity
    have hPD : 0 ≤ (polePoleAmp σ δ + dyadAmp σ δ) * ((n : ℝ) * n * (max 1 R) ^ n) := by
      have := polePoleAmp_nonneg σ δ
      have := dyadAmp_nonneg σ δ
      positivity
    nlinarith [mul_le_mul_of_nonneg_right hc3 h5]
  · simp only [if_neg hp]
    have hc : 0 < u0 + 1 / 2 := by linarith [not_le.1 hp, edgeA_nonneg σ]
    have hA' : Real.sqrt σ / 16 < u0 + 1 / 2 := by unfold edgeA at hp; linarith [not_le.1 hp]
    unfold mordellEdgeCoeffD
    set n := edgeNDy (u0 + 1 / 2) δ with hn
    set R := mordellLeafR σ δ β ρ n with hR
    have hmax1 : (1 : ℝ) ≤ max 1 R := le_max_left _ _
    have h1 : ∑ k ∈ range n, ‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ)) +
        mordellTheta⁻¹ * edgeEwinCoef σ (u0 + 1 / 2) (u0 + 1 / 2 - (u0 + 1 / 2)) β n k‖ *
          (ρ ^ k * ((k + 1).factorial : ℝ)) ≤
        ∑ k ∈ range n, (‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
          iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ))‖ *
            (ρ ^ k * ((k + 1).factorial : ℝ)) +
          ‖edgeEwinCoef σ (u0 + 1 / 2) (u0 + 1 / 2 - (u0 + 1 / 2)) β n k‖ *
            (ρ ^ k * ((k + 1).factorial : ℝ))) := by
      apply Finset.sum_le_sum; intro k _
      have := hnorm ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
          iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ)))
        (edgeEwinCoef σ (u0 + 1 / 2) (u0 + 1 / 2 - (u0 + 1 / 2)) β n k)
      have h0 : 0 ≤ ρ ^ k * ((k + 1).factorial : ℝ) := by positivity
      nlinarith
    refine h1.trans ?_
    rw [Finset.sum_add_distrib]
    have h2 := hpeel (edgeNp σ δ) n hNp
    have h3 := (ewin_leaf_le σ (u0 + 1 / 2) (u0 + 1 / 2 - (u0 + 1 / 2)) β ρ n hρ).trans
      (mul_le_mul_of_nonneg_left (E_sum_dyadic_gen σ (u0 + 1 / 2) (|u0 + 1 / 2 - (u0 + 1 / 2)| + |β| * (n * ρ))
        n hσ.le hc (by positivity)) (Nat.cast_nonneg _))
    have hq : 2 / (Real.pi * Real.sqrt 2 * (u0 + 1 / 2)) ≤ 15 / Real.sqrt σ := by
      have h2' : (1.4 : ℝ) ≤ Real.sqrt 2 := (Real.le_sqrt' (by norm_num)).2 (by norm_num)
      have h3' : (3.1 : ℝ) ≤ Real.pi := by linarith [Real.pi_gt_d2]
      have h34 : (4.34 : ℝ) ≤ Real.pi * Real.sqrt 2 := by nlinarith
      have hprod : 4.34 * (u0 + 1 / 2) ≤ Real.pi * Real.sqrt 2 * (u0 + 1 / 2) :=
        mul_le_mul_of_nonneg_right h34 hc.le
      rw [div_le_div_iff₀ (by positivity) hsq]
      linarith
    have hr : 2 * Real.pi * (|u0 + 1 / 2 - (u0 + 1 / 2)| + |β| * (n * ρ)) /
        (Real.pi * Real.sqrt 2 * (u0 + 1 / 2)) ≤ R := by
      refine le_trans ?_ (le_trans (le_max_left _ _) (le_max_right _ _))
      rw [sub_self, abs_zero, zero_add]
      have h2' : Real.sqrt 2 ≤ 2 := by rw [Real.sqrt_le_left (by norm_num)]; norm_num
      have hs0 : 0 ≤ |β| * (n * ρ) := by positivity
      have e : |β| * (n * ρ) = n * (|β| * ρ) := by ring
      rw [e] at hs0 ⊢
      set t : ℝ := n * (|β| * ρ) with ht
      rw [div_le_div_iff₀ (by positivity) hsq]
      have hpi := Real.pi_pos
      have : Real.sqrt σ * (2 * Real.pi * t) ≤ 64 * t * (Real.pi * Real.sqrt 2 * (u0 + 1 / 2)) := by
        have hs2 : (1 : ℝ) ≤ Real.sqrt 2 := by
          rw [show (1 : ℝ) = Real.sqrt 1 by simp]; exact Real.sqrt_le_sqrt (by norm_num)
        have : Real.sqrt σ ≤ 16 * (u0 + 1 / 2) := by linarith
        have h9 : 0 ≤ Real.pi * t * (u0 + 1 / 2) := by positivity
        have h10 : Real.sqrt σ * (2 * Real.pi * t) ≤ 16 * (u0 + 1 / 2) * (2 * Real.pi * t) :=
          mul_le_mul_of_nonneg_right this (by positivity)
        nlinarith [mul_nonneg (sub_nonneg.2 hs2) h9, mul_nonneg (Real.sqrt_nonneg 2) h9]
      linarith
    have hmx := pow_le_pow_left₀ (le_trans zero_le_one (le_max_left _ _))
      (max_le_max (le_refl (1 : ℝ)) hr) n
    have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg _
    have h3' : ∑ j ∈ range n, ‖edgeEwinCoef σ (u0 + 1 / 2) (u0 + 1 / 2 - (u0 + 1 / 2)) β n j‖ *
        (ρ ^ j * ((j + 1).factorial : ℝ)) ≤ 15 / Real.sqrt σ * ((n : ℝ) * n * (max 1 R) ^ n) := by
      refine h3.trans ?_
      calc (n : ℝ) * (2 / (Real.pi * Real.sqrt 2 * (u0 + 1 / 2)) * (n * (max 1 (2 * Real.pi *
            (|u0 + 1 / 2 - (u0 + 1 / 2)| + |β| * (n * ρ)) / (Real.pi * Real.sqrt 2 * (u0 + 1 / 2)))) ^ n)) =
          2 / (Real.pi * Real.sqrt 2 * (u0 + 1 / 2)) * ((n : ℝ) * n * (max 1 (2 * Real.pi *
            (|u0 + 1 / 2 - (u0 + 1 / 2)| + |β| * (n * ρ)) / (Real.pi * Real.sqrt 2 * (u0 + 1 / 2)))) ^ n) := by ring
        _ ≤ 15 / Real.sqrt σ * ((n : ℝ) * n * (max 1 R) ^ n) := by
            apply mul_le_mul hq _ (by positivity) (by positivity)
            exact mul_le_mul_of_nonneg_left hmx (by positivity)
    have h2' : ∑ k ∈ range n, ‖(k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ (edgeYp δ) (edgeNp σ δ)) (u0 : ℂ))‖ *
          (ρ ^ k * ((k + 1).factorial : ℝ)) ≤ 2 * edgeYp δ * ((n : ℝ) * n * (max 1 R) ^ n) := by
      refine h2.trans ?_
      have : (max 1 (2 * Real.pi * |β| * edgeYp δ * ρ)) ^ n ≤ (max 1 R) ^ n :=
        pow_le_pow_left₀ (le_trans zero_le_one (le_max_left _ _)) (max_le_max le_rfl (hXR n)) n
      have h4 : 0 ≤ 2 * edgeYp δ * ((n : ℝ) * n) := by positivity
      calc _ = 2 * edgeYp δ * ((n : ℝ) * n) * (max 1 (2 * Real.pi * |β| * edgeYp δ * ρ)) ^ n := by ring
        _ ≤ 2 * edgeYp δ * ((n : ℝ) * n) * (max 1 R) ^ n := mul_le_mul_of_nonneg_left this h4
        _ = _ := by ring
    have h5 : 0 ≤ (n : ℝ) * n * (max 1 R) ^ n := by positivity
    unfold mordellCoeffAmp
    have h6 := centralY_nonneg δ
    have h7 := edgeY_nonneg σ δ
    have h9 := chebAmp_pos δ
    have h8 : 0 ≤ (6 * centralY δ + 2 * edgeY σ δ + chebAmp δ) * ((n : ℝ) * n * (max 1 R) ^ n) := by positivity
    have hPD : 0 ≤ (polePoleAmp σ δ + dyadAmp σ δ) * ((n : ℝ) * n * (max 1 R) ^ n) := by
      have := polePoleAmp_nonneg σ δ
      have := dyadAmp_nonneg σ δ
      positivity
    nlinarith

theorem leaf_edgeSel_le_cheb (σ u0 β ρ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (hρ : 0 ≤ ρ) (hσ2 : σ ≤ 1 / 2)
    (hu1 : |u0 + 1 / 2| ≤ 1 / 4) (hu0 : 0 ≤ 2 * u0 + 1) :
    ∑ k ∈ range (edgeSelN σ u0 δ), ‖edgeSelCoeff σ u0 β δ k‖ * (ρ ^ k * ((k + 1).factorial : ℝ)) ≤
      mordellCoeffAmp σ δ * ((edgeSelN σ u0 δ : ℝ) * edgeSelN σ u0 δ *
        (max 1 (mordellLeafR σ δ β ρ (edgeSelN σ u0 δ))) ^ edgeSelN σ u0 δ) := by
  have habs := abs_le.1 hu1
  have hc0 : 0 ≤ u0 + 1 / 2 := by linarith [habs.1]
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hAmpC : polePoleAmp σ δ ≤ mordellCoeffAmp σ δ ∧ dyadAmp σ δ ≤ mordellCoeffAmp σ δ := by
    unfold mordellCoeffAmp
    have h1 := centralY_nonneg δ
    have h2 : 0 ≤ edgeYp δ := centralY_nonneg _
    have h3 := edgeY_nonneg σ δ
    have h4 : 0 ≤ 15 / Real.sqrt σ := by positivity
    have h5 := chebAmp_pos δ
    have h6 := polePoleAmp_nonneg σ δ
    have h7 := dyadAmp_nonneg σ δ
    constructor <;> linarith
  unfold edgeSelN edgeSelCoeff
  simp only [if_pos hσ2]
  by_cases hp : u0 + 1 / 2 ≤ edgeA σ
  · simp only [if_pos hp]
    set n := poleSelN σ δ with hn
    set R := mordellLeafR σ δ β ρ n with hR
    have hn1 : 1 ≤ n := poleSelN_pos σ δ
    have hs := poleSel_size_wide σ u0 β ((n : ℝ) * ρ) δ hσ hσ2 hδ (by positivity) hc0
    have hratio : (u0 + 1 / 2 + |β| * ((n : ℝ) * ρ)) / poleT σ ≤ max 1 R := by
      refine (pole_ratio_le σ _ _ hσ hc0 hp (by positivity)).trans (max_le_max le_rfl ?_)
      refine le_trans ?_ (le_trans (le_max_left _ _) (le_max_right _ _))
      have e : |β| * ((n : ℝ) * ρ) = n * (|β| * ρ) := by ring
      rw [e]
    have hm0 : 0 ≤ max 1 ((u0 + 1 / 2 + |β| * ((n : ℝ) * ρ)) / poleT σ) := le_trans zero_le_one (le_max_left _ _)
    refine (leaf_from_size n _ _ _ ρ hρ hs).trans ?_
    exact leaf_finish n hn1 _ _ _ _ hAmpC.1 (polePoleAmp_nonneg σ δ) hm0
      (max_le (le_max_left _ _) hratio)
  · simp only [if_neg hp]
    set n := edgeCn (u0 + 1 / 2) δ with hn
    set R := mordellLeafR σ δ β ρ n with hR
    have hn1 : 1 ≤ n := edgeCn_pos _ δ
    have hc : edgeA σ < u0 + 1 / 2 := not_le.1 hp
    have hs := dyadSel_size_wide σ u0 β ((n : ℝ) * ρ) δ hσ hσ2 hδ (by positivity) hc (by linarith [habs.2])
    have hratio : 64 * (|β| * ((n : ℝ) * ρ)) / Real.sqrt σ ≤ R := by
      refine le_trans ?_ (le_trans (le_max_left _ _) (le_max_right _ _))
      have e : |β| * ((n : ℝ) * ρ) = n * (|β| * ρ) := by ring
      rw [e]
    have hm0 : 0 ≤ max 1 (64 * (|β| * ((n : ℝ) * ρ)) / Real.sqrt σ) := le_trans zero_le_one (le_max_left _ _)
    refine (leaf_from_size n _ _ _ ρ hρ hs).trans ?_
    exact leaf_finish n hn1 _ _ _ _ hAmpC.2 (dyadAmp_nonneg σ δ) hm0
      (max_le_max le_rfl hratio)

theorem leaf_edgeSel_le (σ u0 β ρ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (hρ : 0 ≤ ρ)
    (hu1 : |u0 + 1 / 2| ≤ 1 / 4) (hu0 : 0 ≤ 2 * u0 + 1) :
    ∑ k ∈ range (edgeSelN σ u0 δ), ‖edgeSelCoeff σ u0 β δ k‖ * (ρ ^ k * ((k + 1).factorial : ℝ)) ≤
      mordellCoeffAmp σ δ * ((edgeSelN σ u0 δ : ℝ) * edgeSelN σ u0 δ *
        (max 1 (mordellLeafR σ δ β ρ (edgeSelN σ u0 δ))) ^ edgeSelN σ u0 δ) := by
  by_cases hσ2 : σ ≤ 1 / 2
  · exact leaf_edgeSel_le_cheb σ u0 β ρ δ hσ hδ hρ hσ2 hu1 hu0
  · exact leaf_edgeSel_le_riem σ u0 β ρ δ hσ hρ hσ2 hu1 hu0

/-- **Moment-weighted leaf sum of all Mordell coefficients** (no cell hypothesis). -/
theorem leaf_mordellAll_le (σ u0 β ρ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (hρ : 0 ≤ ρ) (hu : |u0| ≤ 1 / 2) :
    ∑ k ∈ range (mordellAllN σ u0 δ), ‖mordellAllCoeff σ u0 β δ k‖ *
        (ρ ^ k * ((k + 1).factorial : ℝ)) ≤
      mordellCoeffAmp σ δ * ((mordellAllN σ u0 δ : ℝ) * mordellAllN σ u0 δ *
        (max 1 (mordellLeafR σ δ β ρ (mordellAllN σ u0 δ))) ^ mordellAllN σ u0 δ) := by
  have habs := abs_le.1 hu
  have hc := centralY_nonneg δ
  have hA := mordellCoeffAmp_nonneg σ δ
  by_cases h1 : |u0| ≤ 1 / 4
  · simp only [mordellAllN, mordellAllCoeff, if_pos h1, centralSelN]
    by_cases hs2 : σ ≤ 1 / 2
    · simp only [if_pos hs2]
      set n := chebN δ with hn
      set R := mordellLeafR σ δ β ρ n with hR
      have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast chebN_pos δ
      have hnn : (n : ℝ) ≤ n * n := by nlinarith
      have hcp := chebAmp_pos δ
      have hsum := sum_chebCentralAll_le_max (σ / 2) u0 β δ (by linarith) (by linarith) h1 (n * ρ) (by positivity)
      have hY4 : 4 * (n : ℝ) ≤ mordellYmax σ δ := le_max_right _ _
      have hRge : 20 * (|β| * (n * ρ)) ≤ R := by
        refine le_trans ?_ (le_max_left _ _)
        have h0 : 0 ≤ |β| * (n * ρ) := by positivity
        have hpi := Real.pi_gt_three
        have : 2 * Real.pi * |β| * mordellYmax σ δ * ρ ≥ 2 * Real.pi * |β| * (4 * n) * ρ := by
          have h00 : 0 ≤ 2 * Real.pi * |β| * ρ := by positivity
          nlinarith
        nlinarith [mul_nonneg h0 (by linarith : (0:ℝ) ≤ Real.pi - 3)]
      have hmax : (max 1 (20 * (|β| * (n * ρ)))) ^ n ≤ (max 1 R) ^ n :=
        pow_le_pow_left₀ (le_trans zero_le_one (le_max_left _ _)) (max_le_max le_rfl hRge) n
      have hfw : ∀ k ∈ range n, ‖chebCentralAll (σ / 2) u0 β δ k‖ * (ρ ^ k * ((k + 1).factorial : ℝ)) ≤
          n * (‖chebCentralAll (σ / 2) u0 β δ k‖ * (n * ρ) ^ k) := by
        intro k hk
        have := fact_weight_le n k (Finset.mem_range.1 hk) ρ hρ
        calc _ ≤ ‖chebCentralAll (σ / 2) u0 β δ k‖ * (n * (n * ρ) ^ k) :=
              mul_le_mul_of_nonneg_left this (norm_nonneg _)
          _ = _ := by ring
      have hAmp : chebAmp δ ≤ mordellCoeffAmp σ δ := by
        unfold mordellCoeffAmp
        have := edgeY_nonneg σ δ
        have : 0 ≤ edgeYp δ := centralY_nonneg _
        have : 0 ≤ 15 / Real.sqrt σ := by positivity
        have := polePoleAmp_nonneg σ δ
        have := dyadAmp_nonneg σ δ
        linarith
      calc _ ≤ ∑ k ∈ range n, n * (‖chebCentralAll (σ / 2) u0 β δ k‖ * (n * ρ) ^ k) := Finset.sum_le_sum hfw
        _ = n * ∑ k ∈ range n, ‖chebCentralAll (σ / 2) u0 β δ k‖ * (n * ρ) ^ k := by rw [← Finset.mul_sum]
        _ ≤ n * (chebAmp δ * (max 1 (20 * (|β| * (n * ρ)))) ^ n) :=
              mul_le_mul_of_nonneg_left hsum (by positivity)
        _ ≤ n * (chebAmp δ * (max 1 R) ^ n) :=
              mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hmax hcp.le) (by positivity)
        _ ≤ mordellCoeffAmp σ δ * ((n : ℝ) * n * (max 1 R) ^ n) := by
              have hp : 0 ≤ (max 1 R) ^ n := by positivity
              nlinarith [mul_nonneg hp (sub_nonneg.2 hAmp), mul_nonneg hp hcp.le, mul_nonneg (mul_nonneg hp hcp.le) (sub_nonneg.2 hnn)]
    · simp only [if_neg hs2]
      set n := centralN δ with hn
      set R := mordellLeafR σ δ β ρ n with hR
      have hF : ∀ k : ℕ, (0 : ℝ) < k.factorial := fun k => by exact_mod_cast Nat.factorial_pos k
      have h := leaf_sum_le n (fun k => ‖mordellCentralCoeff σ (centralY δ) (centralNr σ u0 δ) u0 β k‖)
        (6 * centralY δ) (2 * Real.pi * |β| * centralY δ) ρ (by positivity) (by positivity) hρ
        (fun k => by
          have := norm_mordellCentralCoeff_le σ (centralY δ) (centralNr σ u0 δ) u0 β k hσ.le hc
            (by unfold centralNr; omega) h1
          calc _ ≤ 6 * centralY δ * (2 * Real.pi * |β| * centralY δ) ^ k / (k.factorial : ℝ) := this
            _ = _ := by ring)
        (fun k => norm_nonneg _)
      refine h.trans ?_
      have hX : 2 * Real.pi * |β| * centralY δ * ρ ≤ R := by
        refine le_trans ?_ (le_max_left _ _)
        have : centralY δ ≤ mordellYmax σ δ := le_trans (le_max_left _ _) (le_max_left _ _)
        have h0 : 0 ≤ 2 * Real.pi * |β| * ρ := by positivity
        nlinarith
      have hp : (max 1 (2 * Real.pi * |β| * centralY δ * ρ)) ^ n ≤ (max 1 R) ^ n :=
        pow_le_pow_left₀ (le_trans zero_le_one (le_max_left _ _)) (max_le_max le_rfl hX) n
      have h5 : 0 ≤ (n : ℝ) * n := by positivity
      have h6 : 0 ≤ (n : ℝ) * n * (max 1 R) ^ n := by positivity
      unfold mordellCoeffAmp
      have h7 := edgeY_nonneg σ δ
      have h8 : 0 ≤ edgeYp δ := centralY_nonneg _
      have h9 : 0 ≤ 15 / Real.sqrt σ := by positivity
      calc 6 * centralY δ * ((n : ℝ) * n * (max 1 (2 * Real.pi * |β| * centralY δ * ρ)) ^ n) ≤
          6 * centralY δ * ((n : ℝ) * n * (max 1 R) ^ n) := by
            apply mul_le_mul_of_nonneg_left _ (by positivity)
            exact mul_le_mul_of_nonneg_left hp h5
        _ ≤ _ := by nlinarith [mul_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg h8 h7) h9) (chebAmp_pos δ).le) (polePoleAmp_nonneg σ δ)) (dyadAmp_nonneg σ δ)) h6]
  · have hc' : 1 / 4 < |u0| := not_le.mp h1
    by_cases hn : u0 < 0
    · have hlt : u0 < -1 / 4 := by rcases abs_cases u0 with ⟨h, _⟩ | ⟨h, _⟩ <;> linarith
      simp only [mordellAllN, mordellAllCoeff, if_neg h1, if_pos hn]
      exact leaf_edgeSel_le σ u0 β ρ δ hσ hδ hρ (by rw [abs_le]; constructor <;> linarith) (by linarith)
    · have hgt : 1 / 4 < u0 := by rcases abs_cases u0 with ⟨h, _⟩ | ⟨h, _⟩ <;> linarith
      simp only [mordellAllN, mordellAllCoeff, if_neg h1, if_neg hn]
      have := leaf_edgeSel_le σ (-u0) (-β) ρ δ hσ hδ hρ (by rw [abs_le]; constructor <;> linarith) (by linarith)
      simpa only [mordellLeafR, abs_neg] using this

theorem dyadicDeg_anti (a c δ : ℝ) (ha : 0 < a) (hac : a ≤ c) (hδ : 0 < δ) :
    dyadicDeg c δ ≤ dyadicDeg a δ := by
  unfold dyadicDeg
  apply Nat.ceil_mono
  have hk : 0 < Real.pi * (Real.sqrt 2 - 1 / 2) := by
    have : (1 : ℝ) < Real.sqrt 2 := by
      rw [show (1 : ℝ) = Real.sqrt 1 by simp]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
    have := Real.pi_pos; nlinarith
  have hl : 0 < Real.log (5 / 3) := Real.log_pos (by norm_num)
  apply div_le_div_of_nonneg_right _ hl.le
  apply Real.log_le_log
  · have : 0 < Real.pi * c * (Real.sqrt 2 - 1 / 2) * δ := by
      have := mul_pos (mul_pos hk (lt_of_lt_of_le ha hac)) hδ; nlinarith
    positivity
  · apply div_le_div_of_nonneg_left (by norm_num)
    · have := mul_pos (mul_pos hk ha) hδ; nlinarith
    · have : Real.pi * a * (Real.sqrt 2 - 1 / 2) * δ ≤ Real.pi * c * (Real.sqrt 2 - 1 / 2) * δ := by
        have h1 : 0 ≤ Real.pi * (Real.sqrt 2 - 1 / 2) * δ := by positivity
        nlinarith [mul_le_mul_of_nonneg_right hac h1]
      exact this

/-- Uniform degree bound (`|u0| ≤ 1/2`). -/
noncomputable def mordellNmax (σ δ : ℝ) : ℕ :=
  max (max (centralN δ) (chebN δ))
    (max (max (2 * poleM σ δ) (edgeNDy (edgeA σ) δ)) (max (poleSelN σ δ) (edgeNstar σ δ)))

theorem mordellAllN_le_max (σ u0 δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) :
    mordellAllN σ u0 δ ≤ mordellNmax σ δ := by
  have hA : 0 < edgeA σ := by unfold edgeA; have := Real.sqrt_pos.2 hσ; positivity
  have hsel : ∀ v : ℝ, edgeSelN σ v δ ≤
      max (max (2 * poleM σ δ) (edgeNDy (edgeA σ) δ)) (max (poleSelN σ δ) (edgeNstar σ δ)) := by
    intro v
    unfold edgeSelN
    by_cases h2 : σ ≤ 1 / 2
    · rw [if_pos h2]
      by_cases h : v + 1 / 2 ≤ edgeA σ
      · rw [if_pos h]; exact le_max_of_le_right (le_max_left _ _)
      · rw [if_neg h]
        exact (edgeCn_le_star σ δ _ hσ hδ (not_le.1 h)).trans (le_max_of_le_right (le_max_right _ _))
    · rw [if_neg h2]
      by_cases h : v + 1 / 2 ≤ edgeA σ
      · rw [if_pos h]; exact le_max_of_le_left (le_max_left _ _)
      · rw [if_neg h]
        refine le_max_of_le_left (le_trans ?_ (le_max_right _ _))
        unfold edgeNDy
        exact max_le_max le_rfl (dyadicDeg_anti _ _ δ hA (le_of_lt (not_le.1 h)) hδ)
  have hcen : centralSelN σ δ ≤ max (centralN δ) (chebN δ) := by
    unfold centralSelN; split_ifs
    · exact le_max_right _ _
    · exact le_max_left _ _
  unfold mordellAllN mordellNmax
  split_ifs
  · exact hcen.trans (le_max_left _ _)
  · exact (hsel _).trans (le_max_right _ _)
  · exact (hsel _).trans (le_max_right _ _)

theorem mordellLeafR_mono (σ δ β ρ : ℝ) (hσ : 0 < σ) (hρ : 0 ≤ ρ) {m n : ℕ} (h : m ≤ n) :
    mordellLeafR σ δ β ρ m ≤ mordellLeafR σ δ β ρ n := by
  unfold mordellLeafR
  have hm : (m : ℝ) ≤ n := by exact_mod_cast h
  have hq : 0 ≤ |β| * ρ := by positivity
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hM : 0 ≤ 2 * Real.pi * max 1 (2 / (Real.pi * σ)) := by positivity
  refine max_le_max le_rfl (max_le_max ?_ ?_)
  · exact div_le_div_of_nonneg_right (by nlinarith) hsq.le
  · exact mul_le_mul_of_nonneg_left (by nlinarith) hM

/-- **Uniform moment-weighted leaf sum** (`|u0| ≤ 1/2`, all windows of a level). -/
theorem leaf_mordellAll_uniform (σ u0 β ρ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (hρ : 0 ≤ ρ)
    (hu : |u0| ≤ 1 / 2) :
    ∑ k ∈ range (mordellAllN σ u0 δ), ‖mordellAllCoeff σ u0 β δ k‖ *
        (ρ ^ k * ((k + 1).factorial : ℝ)) ≤
      mordellCoeffAmp σ δ * ((mordellNmax σ δ : ℝ) * mordellNmax σ δ *
        (max 1 (mordellLeafR σ δ β ρ (mordellNmax σ δ))) ^ mordellNmax σ δ) := by
  have h := leaf_mordellAll_le σ u0 β ρ δ hσ hδ hρ hu
  have hN := mordellAllN_le_max σ u0 δ hσ hδ
  set N := mordellAllN σ u0 δ
  set Nm := mordellNmax σ δ
  have hNm : (N : ℝ) ≤ Nm := by exact_mod_cast hN
  have hR := mordellLeafR_mono σ δ β ρ hσ hρ hN
  have h1 : (1 : ℝ) ≤ max 1 (mordellLeafR σ δ β ρ N) := le_max_left _ _
  have hp : (max 1 (mordellLeafR σ δ β ρ N)) ^ N ≤ (max 1 (mordellLeafR σ δ β ρ Nm)) ^ Nm :=
    (pow_le_pow_left₀ (by linarith) (max_le_max le_rfl hR) N).trans
      (pow_le_pow_right₀ (le_max_left _ _) hN)
  refine h.trans (mul_le_mul_of_nonneg_left ?_ (mordellCoeffAmp_nonneg _ _))
  have hN0 : (0 : ℝ) ≤ N := Nat.cast_nonneg _
  have hT : 0 ≤ (max 1 (mordellLeafR σ δ β ρ N)) ^ N := by positivity
  calc (N : ℝ) * N * (max 1 (mordellLeafR σ δ β ρ N)) ^ N ≤ (Nm : ℝ) * Nm * (max 1 (mordellLeafR σ δ β ρ N)) ^ N :=
        mul_le_mul_of_nonneg_right (mul_le_mul hNm hNm hN0 (Nat.cast_nonneg _)) hT
    _ ≤ _ := mul_le_mul_of_nonneg_left hp (by positivity)

theorem norm_phase_kcoeff (τ u β δ a : ℝ) (k : ℕ) (cj : Bool) :
    ‖unitPhase a * (if cj then (starRingEnd ℂ) (mordellKCoeff τ u β δ k) else mordellKCoeff τ u β δ k)‖ =
      ‖mordellAllCoeff (2 * τ) u β δ k‖ := by
  rw [norm_mul, unitPhase_norm, one_mul]
  split_ifs
  · rw [RCLike.norm_conj, norm_mordellKCoeff_eq]
  · exact norm_mordellKCoeff_eq _ _ _ _ _

/-- **Sized `ε`-coefficient** of the kernel part of one window: the leaf sum plus the band part. -/
theorem kwin_coefA_le (τ : ℝ) (γ : ℂ) (u β δ ρ a : ℝ) (b : ℕ) (cj : Bool) (hτ : 0 < τ) (hδ : 0 < δ)
    (hρ : 0 ≤ ρ) (hu : |u| ≤ 1 / 2) :
    ‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) u δ),
        ‖unitPhase a * (if cj then (starRingEnd ℂ) (mordellKCoeff τ u β δ k) else mordellKCoeff τ u β δ k)‖ *
          (ρ ^ k * ((k + 1).factorial : ℝ)) + ∑ i ∈ range b, ‖γ * bdLam τ b i‖ ≤
      ‖γ‖ * (mordellCoeffAmp (2 * τ) δ * ((mordellNmax (2 * τ) δ : ℝ) * mordellNmax (2 * τ) δ *
        (max 1 (mordellLeafR (2 * τ) δ β ρ (mordellNmax (2 * τ) δ))) ^ mordellNmax (2 * τ) δ)) +
        b * (‖γ‖ * (2 / Real.sqrt (2 * τ))) := by
  simp only [norm_phase_kcoeff]
  have h := leaf_mordellAll_uniform (2 * τ) u β ρ δ (by linarith) hδ hρ hu
  have h2 : ∑ i ∈ range b, ‖γ * bdLam τ b i‖ = b * (‖γ‖ * (2 / Real.sqrt (2 * τ))) := by
    rw [Finset.sum_congr rfl (fun i _ => by rw [norm_mul, norm_bdLam _ _ _ hτ])]
    simp
  rw [h2]
  have := mul_le_mul_of_nonneg_left h (norm_nonneg γ)
  linarith

theorem xmRho_nonneg (α β θ w : ℝ) : 0 ≤ xmRho α β θ w := by
  unfold xmRho; have := (momRho_ge ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
    (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) (w : ℂ)).1; linarith

/-- Size of the `ε`-coefficient of the `D`-branch window error (`ρ = xmRho`). -/
noncomputable def winCoefSz (τ : ℝ) (γ : ℂ) (β δ ρ : ℝ) (b : ℕ) : ℝ :=
  ‖γ‖ * (mordellCoeffAmp (2 * τ) δ * ((mordellNmax (2 * τ) δ : ℝ) * mordellNmax (2 * τ) δ *
    (max 1 (mordellLeafR (2 * τ) δ β ρ (mordellNmax (2 * τ) δ))) ^ mordellNmax (2 * τ) δ)) +
    b * (‖γ‖ * (2 / Real.sqrt (2 * τ)))

theorem kwinErrD_coef_sized (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ)
    (hτ : 0 < τ) (hδ : 0 < δ) (hu : |(u0 + β * xa) - b| ≤ 1 / 2) :
    CoefLe (fun e eA => kwinErrD τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b)
      (winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa)) b)
      (2 * winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa)) b) := by
  refine (kwinErrD_coef τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b).mono ?_ ?_
  · have := kwin_coefA_le τ γ ((u0 + β * xa) - b) β δ
      (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa)) (q0 + b0) b false hτ hδ
      (xmRho_nonneg _ _ _ _) hu
    simpa [winCoefSz] using this
  · have := kwin_coefA_le τ γ ((u0 + β * xa) - b) β δ
      (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa)) (q0 + b0) b false hτ hδ
      (xmRho_nonneg _ _ _ _) hu
    simp only [Bool.false_eq_true, if_false] at this
    unfold winCoefSz
    have e1 : ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
          ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖ *
            (2 * (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ))) =
        2 * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
          ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖ *
            (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ)) := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl (fun k _ => by ring)
    have e2 : ∑ i ∈ range b, ‖γ * bdLam τ b i‖ * 2 = 2 * ∑ i ∈ range b, ‖γ * bdLam τ b i‖ := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl (fun i _ => by ring)
    rw [e1, e2]
    linarith

theorem sized_gen (τ : ℝ) (γ : ℂ) (u β δ ρ : ℝ) (b : ℕ) (hτ : 0 < τ) (hδ : 0 < δ) (hρ : 0 ≤ ρ)
    (hu : |u| ≤ 1 / 2) (nk : ℕ → ℝ) (hnk : ∀ k, nk k = ‖mordellAllCoeff (2 * τ) u β δ k‖) :
    ‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) u δ), nk k * (ρ ^ k * ((k + 1).factorial : ℝ)) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ winCoefSz τ γ β δ ρ b ∧
    ‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) u δ), nk k * (2 * (ρ ^ k * ((k + 1).factorial : ℝ))) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖ * 2 ≤ 2 * winCoefSz τ γ β δ ρ b := by
  have h := kwin_coefA_le τ γ u β δ ρ 0 b false hτ hδ hρ hu
  have hk : ∀ k, ‖unitPhase 0 * mordellKCoeff τ u β δ k‖ = ‖mordellAllCoeff (2 * τ) u β δ k‖ := fun k => by
    simpa using norm_phase_kcoeff τ u β δ 0 k false
  simp only [Bool.false_eq_true, if_false, hk] at h
  have h' : ‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) u δ), nk k * (ρ ^ k * ((k + 1).factorial : ℝ)) +
      ∑ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ winCoefSz τ γ β δ ρ b := by
    unfold winCoefSz; simp only [hnk]; exact h
  refine ⟨h', ?_⟩
  have e1 : ∑ k ∈ range (mordellAllN (2 * τ) u δ), nk k * (2 * (ρ ^ k * ((k + 1).factorial : ℝ))) =
      2 * ∑ k ∈ range (mordellAllN (2 * τ) u δ), nk k * (ρ ^ k * ((k + 1).factorial : ℝ)) := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl (fun k _ => by ring)
  have e2 : ∑ i ∈ range b, ‖γ * bdLam τ b i‖ * 2 = 2 * ∑ i ∈ range b, ‖γ * bdLam τ b i‖ := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [e1, e2]; linarith

theorem kwinErrDc_coef_sized (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ)
    (hτ : 0 < τ) (hδ : 0 < δ) (hu : |(u0 + β * xa) - b| ≤ 1 / 2) :
    CoefLe (fun e eA => kwinErrDc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b)
      (winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa)) b)
      (2 * winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa)) b) := by
  have hg := sized_gen τ γ ((u0 + β * xa) - b) β δ (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa))
    b hτ hδ (xmRho_nonneg _ _ _ _) hu
    (fun k => ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖)
    (fun k => by simpa using norm_phase_kcoeff τ ((u0 + β * xa) - b) β δ (q0 + b0) k true)
  exact (kwinErrDc_coef τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b).mono hg.1 hg.2

theorem kwinErrP_coef_sized (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ)
    (hτ : 0 < τ) (hδ : 0 < δ) (hu : |(u0 + β * xb) - b| ≤ 1 / 2) :
    CoefLe (fun e eA => kwinErrP τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b)
      (winCoefSz τ γ (-β) δ (xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa)) b)
      (2 * winCoefSz τ γ (-β) δ (xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa)) b) := by
  have hg := sized_gen τ γ ((u0 + β * xb) - b) (-β) δ (xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa))
    b hτ hδ (xmRho_nonneg _ _ _ _) hu
    (fun k => ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k)‖)
    (fun k => by simpa using norm_phase_kcoeff τ ((u0 + β * xb) - b) (-β) δ (-(q0 + b0)) k true)
  exact (kwinErrP_coef τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b).mono hg.1 hg.2

theorem kwinErrPc_coef_sized (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ)
    (hτ : 0 < τ) (hδ : 0 < δ) (hu : |(u0 + β * xb) - b| ≤ 1 / 2) :
    CoefLe (fun e eA => kwinErrPc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b)
      (winCoefSz τ γ (-β) δ (xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa)) b)
      (2 * winCoefSz τ γ (-β) δ (xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa)) b) := by
  have hg := sized_gen τ γ ((u0 + β * xb) - b) (-β) δ (xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa))
    b hτ hδ (xmRho_nonneg _ _ _ _) hu
    (fun k => ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) ((starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k))‖)
    (fun k => by
      rw [norm_mul, unitPhase_norm, one_mul, RCLike.norm_conj, RCLike.norm_conj, norm_mordellKCoeff_eq])
  exact (kwinErrPc_coef τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b).mono hg.1 hg.2

theorem kwinErrZ_coef_sized (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (hτ : 0 < τ) (hδ : 0 < δ) (hu : |(u0 + β * xa) - b| ≤ 1 / 2) :
    CoefLe (fun e eA => kwinErrZ τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b)
      (winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa)) b)
      (2 * winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa)) b) := by
  have hg := sized_gen τ γ ((u0 + β * xa) - b) β δ (xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa))
    b hτ hδ (xmRho_nonneg _ _ _ _) hu
    (fun k => ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖)
    (fun k => by simpa using norm_phase_kcoeff τ ((u0 + β * xa) - b) β δ (q0 + b0) k false)
  exact (kwinErrZ_coef τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b).mono hg.1 hg.2

theorem kwinErrZc_coef_sized (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (hτ : 0 < τ) (hδ : 0 < δ) (hu : |(u0 + β * xa) - b| ≤ 1 / 2) :
    CoefLe (fun e eA => kwinErrZc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b)
      (winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa)) b)
      (2 * winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa)) b) := by
  have hg := sized_gen τ γ ((u0 + β * xa) - b) β δ (xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa))
    b hτ hδ (xmRho_nonneg _ _ _ _) hu
    (fun k => ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖)
    (fun k => by simpa using norm_phase_kcoeff τ ((u0 + β * xa) - b) β δ (q0 + b0) k true)
  exact (kwinErrZc_coef τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b).mono hg.1 hg.2

/-- The three branch sizes of one window. -/
noncomputable def winSz3 (τ : ℝ) (γ : ℂ) (b1 b2 q1 q2 β η δ xa xb : ℝ) (b : ℕ) : ℝ :=
  max (max (winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa)) b)
      (winCoefSz τ γ (-β) δ (xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa)) b))
    (winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa)) b)

theorem coefLe_of_le_sz {f : ℝ → ℝ → ℝ} {w M : ℝ} (h : CoefLe f w (2 * w)) (hw : w ≤ M) :
    CoefLe f M (2 * M) := h.mono hw (by linarith)

theorem kwinErrAll_coef_sized (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (hτ : 0 < τ) (hδ : 0 < δ) (hua : |(u0 + β * xa) - b| ≤ 1 / 2) (hub : |(u0 + β * xb) - b| ≤ 1 / 2) :
    CoefLe (fun e eA => kwinErrAll τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b)
      (winSz3 τ γ b1 b2 q1 q2 β η δ xa xb b) (2 * winSz3 τ γ b1 b2 q1 q2 β η δ xa xb b) := by
  have hD := kwinErrD_coef_sized τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b hτ hδ hua
  have hP := kwinErrP_coef_sized τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b hτ hδ hub
  have hZ := kwinErrZ_coef_sized τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b hτ hδ hua
  unfold winSz3
  generalize (winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa)) b) = wD at *
  generalize (winCoefSz τ γ (-β) δ (xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa)) b) = wP at *
  generalize (winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa)) b) = wZ at *
  refine kwinErrAll_coef τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b _ _ ?_ ?_ ?_
  · intro _
    exact coefLe_of_le_sz hD ((le_max_left _ _).trans (le_max_left _ _))
  · intro _ _
    exact coefLe_of_le_sz hP ((le_max_right _ _).trans (le_max_left _ _))
  · intro _ _
    exact coefLe_of_le_sz hZ (le_max_right _ _)

theorem kwinErrAllc_coef_sized (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (hτ : 0 < τ) (hδ : 0 < δ) (hua : |(u0 + β * xa) - b| ≤ 1 / 2) (hub : |(u0 + β * xb) - b| ≤ 1 / 2) :
    CoefLe (fun e eA => kwinErrAllc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b)
      (winSz3 τ γ b1 b2 q1 q2 β η δ xa xb b) (2 * winSz3 τ γ b1 b2 q1 q2 β η δ xa xb b) := by
  have hD := kwinErrDc_coef_sized τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b hτ hδ hua
  have hP := kwinErrPc_coef_sized τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b hτ hδ hub
  have hZ := kwinErrZc_coef_sized τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b hτ hδ hua
  unfold winSz3
  generalize (winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa)) b) = wD at *
  generalize (winCoefSz τ γ (-β) δ (xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa)) b) = wP at *
  generalize (winCoefSz τ γ β δ (xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa)) b) = wZ at *
  refine kwinErrAllc_coef τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b _ _ ?_ ?_ ?_
  · intro _
    exact coefLe_of_le_sz hD ((le_max_left _ _).trans (le_max_left _ _))
  · intro _ _
    exact coefLe_of_le_sz hP ((le_max_right _ _).trans (le_max_left _ _))
  · intro _ _
    exact coefLe_of_le_sz hZ (le_max_right _ _)

/-- **Sized η-free coefficient of one level**: if every window size `winSz3` is `≤ S`, the level's
`ε`/`εA` coefficients are `≤ (cs.W · N) · S` and `2 · (cs.W · N) · S`. -/
theorem lvErrP_coef_sized (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb δ η B : ℝ)
    (j R m : ℕ) (n0 : ℤ) (N : ℕ) (S : ℝ) (hτ : 0 < τ) (hδ : 0 < δ) (hβ : 0 < β) (hxab : xa ≤ xb)
    (hℓ0 : ellK u β n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u β n0 1) (hℓN1 : ellK u β n0 (N - 1) ≤ xb)
    (hS : ∀ i ∈ range ((csOf τ).W * N), winSz3 τ γ b1 b2 q1 q2 (intB (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) β) η δ
      (rSub (csOf τ) u β xa xb n0 i) (rSub (csOf τ) u β xa xb n0 (i + 1))
      (n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs ≤ S) :
    CoefLe (fun e eA => lvErrP cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb e eA δ η j R m n0 N)
      (((csOf τ).W * N : ℕ) * S) (((csOf τ).W * N : ℕ) * (2 * S)) := by
  obtain ⟨hmono, _, hseg, _, _⟩ := rSub_level_hyps (csOf τ) (by linarith : 0 < 2 * τ) u β xa xb n0 N hβ
    hxab hℓ0 hℓ1 hℓN1
  refine lvErrP_coef cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb δ η j R m n0 N S (2 * S) ?_
  intro i hi
  have hmi := hmono i hi
  have hua := intU_branch (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) u β (rSub (csOf τ) u β xa xb n0 i)
    (hseg i hi _ le_rfl hmi)
  have hub := intU_branch (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) u β (rSub (csOf τ) u β xa xb n0 (i + 1))
    (hseg i hi _ hmi le_rfl)
  have hSi := hS i hi
  have hSz : ∀ {w : ℝ}, w ≤ S → ∀ {f : ℝ → ℝ → ℝ}, CoefLe f w (2 * w) → CoefLe f S (2 * S) :=
    fun hw f hf => coefLe_of_le_sz hf hw
  split_ifs with hcj
  · exact hSz hSi (kwinErrAllc_coef_sized τ γ b0 b1 b2 _ _ q0 q1 q2 c K _ _ δ η _ j R m _ hτ hδ hua hub)
  · exact hSz hSi (kwinErrAll_coef_sized τ γ b0 b1 b2 _ _ q0 q1 q2 c K _ _ δ η _ j R m _ hτ hδ hua hub)

theorem xmRho_le (α β θ w : ℝ) (hβ : β ≠ 0) (hw : 0 ≤ w) :
    xmRho α β θ w ≤ max 1 (max ((|α| + |θ|) / (2 * |β|)) (max (1 / (4 * Real.pi * |β|)) w)) := by
  unfold xmRho momRho
  have hb : 0 < |β| := abs_pos.2 hβ
  have n1 : ‖(α : ℂ) / (2 * (β : ℂ))‖ = |α| / (2 * |β|) := by
    rw [norm_div, norm_mul]; simp
  have n2 : ‖(-(θ : ℂ)) / (2 * (β : ℂ))‖ = |θ| / (2 * |β|) := by
    rw [norm_div, norm_neg, norm_mul]; simp
  have n3 : ‖1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))‖ = 1 / (4 * Real.pi * |β|) := by
    rw [norm_div, norm_mul, norm_mul, norm_mul]; simp [abs_of_pos Real.pi_pos]
  have n4 : ‖(w : ℂ)‖ = w := by simp [abs_of_nonneg hw]
  rw [n1, n2, n3, n4]
  have : |α| / (2 * |β|) + |θ| / (2 * |β|) = (|α| + |θ|) / (2 * |β|) := by ring
  rw [this]

theorem mordellLeafR_rho_mono (σ δ β : ℝ) (hσ : 0 < σ) (n : ℕ) {ρ ρ' : ℝ} (h0 : 0 ≤ ρ) (h : ρ ≤ ρ') :
    mordellLeafR σ δ β ρ n ≤ mordellLeafR σ δ β ρ' n := by
  unfold mordellLeafR
  have hY := mordellYmax_nonneg σ δ
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hM : 0 ≤ 2 * Real.pi * max 1 (2 / (Real.pi * σ)) := by positivity
  have hb : 0 ≤ |β| := abs_nonneg _
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  refine max_le_max ?_ (max_le_max ?_ ?_)
  · have : 0 ≤ 2 * Real.pi * |β| * mordellYmax σ δ := by positivity
    exact mul_le_mul_of_nonneg_left h this
  · exact div_le_div_of_nonneg_right (by gcongr) hsq.le
  · gcongr

theorem winCoefSz_mono (τ : ℝ) (γ : ℂ) (β δ : ℝ) (b : ℕ) (hτ : 0 < τ) {ρ ρ' : ℝ} (h0 : 0 ≤ ρ) (h : ρ ≤ ρ') :
    winCoefSz τ γ β δ ρ b ≤ winCoefSz τ γ β δ ρ' b := by
  unfold winCoefSz
  have hR := mordellLeafR_rho_mono (2 * τ) δ β (by linarith) (mordellNmax (2 * τ) δ) h0 h
  have hA := mordellCoeffAmp_nonneg (2 * τ) δ
  have hg := norm_nonneg γ
  have h1 : max 1 (mordellLeafR (2 * τ) δ β ρ (mordellNmax (2 * τ) δ)) ≤
      max 1 (mordellLeafR (2 * τ) δ β ρ' (mordellNmax (2 * τ) δ)) := max_le_max le_rfl hR
  have h2 := pow_le_pow_left₀ (le_trans zero_le_one (le_max_left _ _)) h1 (mordellNmax (2 * τ) δ)
  gcongr

theorem mordellLeafR_beta_mono (σ δ β β' ρ : ℝ) (hσ : 0 < σ) (n : ℕ) (hρ : 0 ≤ ρ) (h : |β| ≤ |β'|) :
    mordellLeafR σ δ β ρ n ≤ mordellLeafR σ δ β' ρ n := by
  unfold mordellLeafR
  have hY := mordellYmax_nonneg σ δ
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hM : 0 ≤ 2 * Real.pi * max 1 (2 / (Real.pi * σ)) := by positivity
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  refine max_le_max ?_ (max_le_max ?_ ?_)
  · have : 0 ≤ 2 * Real.pi * mordellYmax σ δ * ρ := by positivity
    nlinarith
  · exact div_le_div_of_nonneg_right (by have := mul_le_mul_of_nonneg_right h hρ; have := mul_le_mul_of_nonneg_left this hn; linarith) hsq.le
  · gcongr

/-- Uniform window size: all parameters bounded by `Γ`, `Bβ`, `P`, `bmax`. -/
noncomputable def winSzBound (τ δ Γ Bβ P : ℝ) (bmax : ℕ) : ℝ :=
  Γ * (mordellCoeffAmp (2 * τ) δ * ((mordellNmax (2 * τ) δ : ℝ) * mordellNmax (2 * τ) δ *
    (max 1 (mordellLeafR (2 * τ) δ Bβ P (mordellNmax (2 * τ) δ))) ^ mordellNmax (2 * τ) δ)) +
    bmax * (Γ * (2 / Real.sqrt (2 * τ)))

theorem winCoefSz_le_bound (τ : ℝ) (γ : ℂ) (β δ ρ Γ Bβ P : ℝ) (b bmax : ℕ) (hτ : 0 < τ)
    (hγ : ‖γ‖ ≤ Γ) (hβ : |β| ≤ Bβ) (hρ0 : 0 ≤ ρ) (hρ : ρ ≤ P) (hb : b ≤ bmax) :
    winCoefSz τ γ β δ ρ b ≤ winSzBound τ δ Γ Bβ P bmax := by
  unfold winCoefSz winSzBound
  have hΓ : 0 ≤ Γ := (norm_nonneg _).trans hγ
  have hB0 : 0 ≤ Bβ := (abs_nonneg _).trans hβ
  have hR1 := mordellLeafR_rho_mono (2 * τ) δ β (by linarith) (mordellNmax (2 * τ) δ) hρ0 hρ
  have hR2 := mordellLeafR_beta_mono (2 * τ) δ β Bβ P (by linarith) (mordellNmax (2 * τ) δ)
    (hρ0.trans hρ) (by rw [abs_of_nonneg hB0]; exact hβ)
  have h1 : max 1 (mordellLeafR (2 * τ) δ β ρ (mordellNmax (2 * τ) δ)) ≤
      max 1 (mordellLeafR (2 * τ) δ Bβ P (mordellNmax (2 * τ) δ)) := max_le_max le_rfl (hR1.trans hR2)
  have h2 := pow_le_pow_left₀ (le_trans zero_le_one (le_max_left _ _)) h1 (mordellNmax (2 * τ) δ)
  have hA := mordellCoeffAmp_nonneg (2 * τ) δ
  have hbb : (b : ℝ) ≤ bmax := by exact_mod_cast hb
  have hs : 0 ≤ 2 / Real.sqrt (2 * τ) := by positivity
  have hg : ‖γ‖ * (2 / Real.sqrt (2 * τ)) ≤ Γ * (2 / Real.sqrt (2 * τ)) := mul_le_mul_of_nonneg_right hγ hs
  have e1 : ‖γ‖ * (mordellCoeffAmp (2 * τ) δ * ((mordellNmax (2 * τ) δ : ℝ) * mordellNmax (2 * τ) δ *
      (max 1 (mordellLeafR (2 * τ) δ β ρ (mordellNmax (2 * τ) δ))) ^ mordellNmax (2 * τ) δ)) ≤
      Γ * (mordellCoeffAmp (2 * τ) δ * ((mordellNmax (2 * τ) δ : ℝ) * mordellNmax (2 * τ) δ *
      (max 1 (mordellLeafR (2 * τ) δ Bβ P (mordellNmax (2 * τ) δ))) ^ mordellNmax (2 * τ) δ)) := by
    apply mul_le_mul hγ _ (by positivity) hΓ
    apply mul_le_mul_of_nonneg_left _ hA
    exact mul_le_mul_of_nonneg_left h2 (by positivity)
  have e2 : (b : ℝ) * (‖γ‖ * (2 / Real.sqrt (2 * τ))) ≤ bmax * (Γ * (2 / Real.sqrt (2 * τ))) :=
    mul_le_mul hbb hg (by positivity) (Nat.cast_nonneg _)
  linarith

/-- Uniform window-size bound: every branch `ρ` is at most `P`, provided the three moment-size
arguments are controlled by `Aα` (numerators), `Bβ` (`|β|`-type lower bounds) and `w`. -/
theorem winSz3_le (τ : ℝ) (γ : ℂ) (b1 b2 q1 q2 β η δ xa xb : ℝ) (b : ℕ) (hτ : 0 < τ) (P : ℝ)
    (hxab : xa ≤ xb)
    (hD : max 1 (max ((|(q1 + b1) - 2 * (-(q2 + b2)) * xa| + |(-1 : ℝ)|) / (2 * |-(q2 + b2)|))
        (max (1 / (4 * Real.pi * |-(q2 + b2)|)) (xb - xa))) ≤ P)
    (hP : max 1 (max ((|2 * (q2 + b2) * xb - (-(q1 + b1))| + |(-1 : ℝ)|) / (2 * |q2 + b2|))
        (max (1 / (4 * Real.pi * |q2 + b2|)) (xb - xa))) ≤ P)
    (hZ : max 1 (max ((|(q1 + b1) - 2 * (-(-η)) * xa| + |(-1 : ℝ)|) / (2 * |-(-η)|))
        (max (1 / (4 * Real.pi * |-(-η)|)) (xb - xa))) ≤ P)
    (hq2 : q2 + b2 ≠ 0) (hη : η ≠ 0) :
    winSz3 τ γ b1 b2 q1 q2 β η δ xa xb b ≤ max (winCoefSz τ γ β δ P b) (winCoefSz τ γ (-β) δ P b) := by
  have hw : 0 ≤ xb - xa := by linarith
  have e1 := xmRho_le ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa) (neg_ne_zero.2 hq2) hw
  have e2 := xmRho_le (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa) hq2 hw
  have e3 := xmRho_le ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa) (neg_ne_zero.2 (neg_ne_zero.2 hη)) hw
  have n1 : ∀ α β' θ : ℝ, 0 ≤ xmRho α β' θ (xb - xa) := fun α β' θ => xmRho_nonneg _ _ _ _
  unfold winSz3
  refine max_le (max_le ?_ ?_) ?_
  · exact (winCoefSz_mono τ γ β δ b hτ (n1 _ _ _) (e1.trans hD)).trans (le_max_left _ _)
  · exact (winCoefSz_mono τ γ (-β) δ b hτ (n1 _ _ _) (e2.trans hP)).trans (le_max_right _ _)
  · exact (winCoefSz_mono τ γ β δ b hτ (n1 _ _ _) (e3.trans hZ)).trans (le_max_left _ _)

theorem zeroErr_coef_sized (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (hτ : 0 < τ) (hδ : 0 < δ) :
    CoefLe (fun e eA => zeroErr cj τ γ b0 b1 b2 u q0 q1 q2 c K xa xb e eA δ η j R m)
      (winSz3 τ γ b1 b2 q1 q2 (intB ⌊u + 1 / 2⌋ 0) η δ xa xb (⌊u + 1 / 2⌋).natAbs)
      (2 * winSz3 τ γ b1 b2 q1 q2 (intB ⌊u + 1 / 2⌋ 0) η δ xa xb (⌊u + 1 / 2⌋).natAbs) := by
  have h0 : |u + 0 * xa - ((⌊u + 1 / 2⌋ : ℤ) : ℝ)| ≤ 1 / 2 := by
    have h1 := Int.floor_le (u + 1 / 2); have h2 := Int.lt_floor_add_one (u + 1 / 2)
    rw [abs_le]; constructor <;> push_cast <;> linarith
  have hu := fun x => intU_branch ⌊u + 1 / 2⌋ u 0 x (by simpa using h0)
  unfold zeroErr
  split_ifs
  · exact kwinErrAllc_coef_sized τ γ b0 b1 b2 _ _ q0 q1 q2 c K xa xb δ η _ j R m _ hτ hδ (hu xa) (hu xb)
  · exact kwinErrAll_coef_sized τ γ b0 b1 b2 _ _ q0 q1 q2 c K xa xb δ η _ j R m _ hτ hδ (hu xa) (hu xb)

theorem ktErr_coef_sized (τ : ℝ) (t : KTd) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ) (S M : ℝ) (hS0 : 0 ≤ S)
    (hM1 : 0 < t.β → (((csOf τ).W * NOf t.u0 t.β xa xb : ℕ) : ℝ) ≤ M)
    (hM2 : ¬ 0 < t.β → t.β < 0 → (((csOf τ).W * NOf (-t.u0) (-t.β) xa xb : ℕ) : ℝ) ≤ M) (hM3 : 1 ≤ M)
    (hτ : 0 < τ) (hδ : 0 < δ) (hxab : xa ≤ xb)
    (h1 : 0 < t.β → ∀ i ∈ range ((csOf τ).W * NOf t.u0 t.β xa xb),
      winSz3 τ t.γ t.b1 t.b2 q1 q2 (intB (nOf t.u0 t.β xa + ((i / (csOf τ).W : ℕ) : ℤ)) t.β) η δ
        (rSub (csOf τ) t.u0 t.β xa xb (nOf t.u0 t.β xa) i) (rSub (csOf τ) t.u0 t.β xa xb (nOf t.u0 t.β xa) (i + 1))
        (nOf t.u0 t.β xa + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs ≤ S)
    (h2 : ¬ 0 < t.β → t.β < 0 → ∀ i ∈ range ((csOf τ).W * NOf (-t.u0) (-t.β) xa xb),
      winSz3 τ t.γ t.b1 t.b2 q1 q2 (intB (nOf (-t.u0) (-t.β) xa + ((i / (csOf τ).W : ℕ) : ℤ)) (-t.β)) η δ
        (rSub (csOf τ) (-t.u0) (-t.β) xa xb (nOf (-t.u0) (-t.β) xa) i)
        (rSub (csOf τ) (-t.u0) (-t.β) xa xb (nOf (-t.u0) (-t.β) xa) (i + 1))
        (nOf (-t.u0) (-t.β) xa + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs ≤ S)
    (h3 : ¬ 0 < t.β → ¬ t.β < 0 →
      winSz3 τ t.γ t.b1 t.b2 q1 q2 (intB ⌊t.u0 + 1 / 2⌋ 0) η δ xa xb (⌊t.u0 + 1 / 2⌋).natAbs ≤ S) :
    CoefLe (fun e eA => ktErr τ t q0 q1 q2 c K xa xb e eA δ η j R m)
      (M * S) (M * (2 * S)) := by
  refine ktErr_coef τ t q0 q1 q2 c K xa xb δ η j R m (M * S) (M * (2 * S)) ?_ ?_ ?_
  · intro hβ
    exact (lvErrP_coef_sized t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 t.β q0 q1 q2 c K xa xb δ η 0 j R m (nOf t.u0 t.β xa) (NOf t.u0 t.β xa xb) S hτ hδ hβ hxab
      (nOf_ell0 t.u0 t.β xa xb hβ) (nOf_ell1 t.u0 t.β xa hβ) (NOf_ellN1 t.u0 t.β xa xb hβ hxab) (h1 hβ)).mono
      (mul_le_mul_of_nonneg_right (hM1 hβ) hS0) (mul_le_mul_of_nonneg_right (hM1 hβ) (by linarith))
  · intro hn hβ
    have hβ' : 0 < -t.β := by linarith
    exact (lvErrP_coef_sized t.cj τ t.γ t.b0 t.b1 t.b2 (-t.u0) (-t.β) q0 q1 q2 c K xa xb δ η 0 j R m (nOf (-t.u0) (-t.β) xa) (NOf (-t.u0) (-t.β) xa xb) S hτ hδ hβ' hxab
      (nOf_ell0 (-t.u0) (-t.β) xa xb hβ') (nOf_ell1 (-t.u0) (-t.β) xa hβ') (NOf_ellN1 (-t.u0) (-t.β) xa xb hβ' hxab) (h2 hn hβ)).mono
      (mul_le_mul_of_nonneg_right (hM2 hn hβ) hS0) (mul_le_mul_of_nonneg_right (hM2 hn hβ) (by linarith))
  · intro hn hβ
    have := zeroErr_coef_sized t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 q0 q1 q2 c K xa xb δ η j R m hτ hδ
    refine this.mono ?_ ?_
    · have := h3 hn hβ; nlinarith
    · have := h3 hn hβ; nlinarith

/-- Schedule total: if every level's two k-terms have coefficients `≤ A` (resp. `2A`), the
remainder error has coefficients `≤ 2·L·A` (resp. `2·L·(2A)`). -/
theorem schedRemErr_coef_sized (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ) (A : ℝ)
    (h : ∀ l ∈ range L,
      CoefLe (fun e eA => ktErr |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm1 s0 n0 l)
        q0 q1 q2 c K xa xb e eA δ η j R m) A (2 * A) ∧
      CoefLe (fun e eA => ktErr |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm2 s0 l)
        q0 q1 q2 c K xa xb e eA δ η j R m) A (2 * A)) :
    CoefLe (fun e eA => schedRemErr s0 n0 L q0 q1 q2 c K xa xb e eA δ η j R m)
      (L * (A + A)) (L * (2 * A + 2 * A)) :=
  schedRemErr_coef s0 n0 L q0 q1 q2 c K xa xb δ η j R m A (2 * A) h

theorem NOf_le (u β xa xb : ℝ) (hβ : 0 < β) (hxab : xa ≤ xb) :
    (NOf u β xa xb : ℝ) ≤ β * (xb - xa) + 2 := by
  unfold NOf
  have hf := Int.lt_floor_add_one (u + β * xa + 1 / 2)
  have hc := Nat.ceil_lt_add_one (show 0 ≤ u + β * xb + 1 / 2 - (nOf u β xa : ℝ) by
    have := Int.floor_le (u + β * xa + 1 / 2)
    unfold nOf; nlinarith [mul_le_mul_of_nonneg_left hxab hβ.le])
  unfold nOf at *
  nlinarith

/-- Closed-form bound on the number of windows in a level. -/
noncomputable def winCount (τ β xa xb : ℝ) : ℝ :=
  (2 * (⌈Real.logb (5 / 4) (1 / (5 * min (edgeA (2 * τ)) (1 / 20)))⌉₊ + 7) : ℕ) * (|β| * (xb - xa) + 2)

theorem csW_NOf_le (τ : ℝ) (u β xa xb : ℝ) (hτ : 0 < τ) (hβ : 0 < β) (hxab : xa ≤ xb) :
    (((csOf τ).W * NOf u β xa xb : ℕ) : ℝ) ≤ winCount τ β xa xb := by
  unfold winCount
  have hWn := cutsAt_W_le (2 * τ) (by linarith)
  have hW : (((csOf τ).W : ℕ) : ℝ) ≤ ((2 * (⌈Real.logb (5 / 4) (1 / (5 * min (edgeA (2 * τ)) (1 / 20)))⌉₊ + 7) : ℕ) : ℝ) :=
    Nat.cast_le.2 hWn
  have hN := NOf_le u β xa xb hβ hxab
  rw [abs_of_pos hβ, Nat.cast_mul]
  exact mul_le_mul hW hN (Nat.cast_nonneg _) (Nat.cast_nonneg _)

/-- Polynomial size `P` of the moment parameter: with `|α| ≤ Aα`, `1/|β_q| ≤ Bq`, `xb-xa ≤ w`. -/
noncomputable def rhoP (Aα Bq w : ℝ) : ℝ := max 1 (max ((Aα + 1) * Bq) (max Bq w))

theorem rho_arg_le (α bq d w Aα Bq : ℝ) (hα : |α| ≤ Aα) (hbq : 1 / |bq| ≤ Bq) (hbpos : bq ≠ 0)
    (hw : d ≤ w) :
    max 1 (max ((|α| + |(-1 : ℝ)|) / (2 * |bq|)) (max (1 / (4 * Real.pi * |bq|)) d)) ≤
      rhoP Aα Bq w := by
  have hb : 0 < |bq| := abs_pos.2 hbpos
  have hBq : 0 ≤ Bq := le_trans (by positivity) hbq
  have e1 : 1 / (2 * |bq|) ≤ Bq := by
    calc 1 / (2 * |bq|) ≤ 1 / |bq| := by
          apply one_div_le_one_div_of_le hb; linarith [abs_nonneg bq]
      _ ≤ Bq := hbq
  have h1 : (|α| + |(-1 : ℝ)|) / (2 * |bq|) ≤ (Aα + 1) * Bq := by
    have : |(-1 : ℝ)| = 1 := by simp
    rw [this, div_eq_mul_one_div]
    exact mul_le_mul (by linarith) e1 (by positivity) (by linarith [abs_nonneg α])
  have h3 : 1 / (4 * Real.pi * |bq|) ≤ Bq := by
    calc 1 / (4 * Real.pi * |bq|) ≤ 1 / |bq| := by
          apply one_div_le_one_div_of_le hb
          nlinarith [Real.pi_gt_three, abs_nonneg bq]
      _ ≤ Bq := hbq
  unfold rhoP
  refine max_le_max le_rfl (max_le ?_ ?_)
  · exact h1.trans (le_max_left _ _)
  · refine max_le ?_ ?_
    · exact h3.trans ((le_max_left _ _).trans (le_max_right _ _))
    · exact hw.trans ((le_max_right _ _).trans (le_max_right _ _))

theorem winSz3_P (τ : ℝ) (γ : ℂ) (b1 b2 q1 q2 β η δ xa xb : ℝ) (b : ℕ) (hτ : 0 < τ)
    (hxab : xa ≤ xb) (Aα Bq w : ℝ) (hw : xb - xa ≤ w)
    (hA1 : |(q1 + b1) - 2 * (-(q2 + b2)) * xa| ≤ Aα) (hA2 : |2 * (q2 + b2) * xb - (-(q1 + b1))| ≤ Aα)
    (hA3 : |(q1 + b1) - 2 * (-(-η)) * xa| ≤ Aα)
    (hq2 : q2 + b2 ≠ 0) (hη : η ≠ 0)
    (hB1 : 1 / |q2 + b2| ≤ Bq) (hB3 : 1 / |η| ≤ Bq) :
    winSz3 τ γ b1 b2 q1 q2 β η δ xa xb b ≤
      max (winCoefSz τ γ β δ (rhoP Aα Bq w) b) (winCoefSz τ γ (-β) δ (rhoP Aα Bq w) b) := by
  refine winSz3_le τ γ b1 b2 q1 q2 β η δ xa xb b hτ (rhoP Aα Bq w) hxab ?_ ?_ ?_ hq2 hη
  · exact rho_arg_le _ _ _ w Aα Bq hA1 (by rw [abs_neg]; exact hB1) (neg_ne_zero.2 hq2) hw
  · exact rho_arg_le _ _ _ w Aα Bq hA2 hB1 hq2 hw
  · exact rho_arg_le _ _ _ w Aα Bq hA3 (by simpa using hB3) (by simpa using hη) hw

theorem rhoP_nonneg (Aα Bq w : ℝ) : 0 ≤ rhoP Aα Bq w :=
  le_trans zero_le_one (le_max_left _ _)

/-- **Uniform window size of one level**: `winSz3 ≤ winSzBound` whenever the phase parameters are
controlled (`Aα`, `Bq`, `w`) and the term data are bounded (`Γ`, `Bβ`, `bmax`). -/
theorem winSz3_le_bound (τ : ℝ) (γ : ℂ) (b1 b2 q1 q2 β η δ xa xb : ℝ) (b : ℕ) (hτ : 0 < τ)
    (hxab : xa ≤ xb) (Aα Bq w : ℝ) (hw : xb - xa ≤ w)
    (hA1 : |(q1 + b1) - 2 * (-(q2 + b2)) * xa| ≤ Aα) (hA2 : |2 * (q2 + b2) * xb - (-(q1 + b1))| ≤ Aα)
    (hA3 : |(q1 + b1) - 2 * (-(-η)) * xa| ≤ Aα)
    (hq2 : q2 + b2 ≠ 0) (hη : η ≠ 0)
    (hB1 : 1 / |q2 + b2| ≤ Bq) (hB3 : 1 / |η| ≤ Bq)
    (Γ Bβ : ℝ) (bmax : ℕ) (hγ : ‖γ‖ ≤ Γ) (hβ : |β| ≤ Bβ) (hb : b ≤ bmax) :
    winSz3 τ γ b1 b2 q1 q2 β η δ xa xb b ≤ winSzBound τ δ Γ Bβ (rhoP Aα Bq w) bmax := by
  refine (winSz3_P τ γ b1 b2 q1 q2 β η δ xa xb b hτ hxab Aα Bq w hw hA1 hA2 hA3 hq2 hη hB1 hB3).trans ?_
  refine max_le ?_ ?_
  · exact winCoefSz_le_bound τ γ β δ _ Γ Bβ _ b bmax hτ hγ hβ (rhoP_nonneg _ _ _) le_rfl hb
  · exact winCoefSz_le_bound τ γ (-β) δ _ Γ Bβ _ b bmax hτ hγ (by rwa [abs_neg]) (rhoP_nonneg _ _ _) le_rfl hb

theorem schedRemErr_param_sized (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb : ℝ) (j R m : ℕ)
    (hK : 0 ≤ K) (hx : xa ≤ xb) (T : ℝ) (hT : 0 < T) (A B : ℝ) (hA0 : 0 ≤ A) (hB0 : 0 ≤ B)
    (hco : CoefLe (fun e eA => schedRemErr s0 n0 L q0 q1 q2 c K xa xb e eA (remParDelta s0 n0 L K xa xb j T)
      (remParEta s0 n0 L K xa xb j T) j R m) A B) :
    schedRemErr s0 n0 L q0 q1 q2 c K xa xb (T / (4 * (A + 1))) (T / (4 * (B + 1)))
      (remParDelta s0 n0 L K xa xb j T) (remParEta s0 n0 L K xa xb j T) j R m ≤ T := by
  set δ := remParDelta s0 n0 L K xa xb j T with hδ
  set η := remParEta s0 n0 L K xa xb j T with hη
  have hδ0 : 0 < δ := by rw [hδ]; unfold remParDelta; positivity
  have hη0 : 0 < η := by rw [hη]; unfold remParEta; positivity
  have hfl := schedRemErr_floor s0 n0 L q0 q1 q2 c K xa xb δ η j R m hδ0.le hη0.le hK hx
  have h1 : δ * schedFloorA s0 n0 L K xa xb j ≤ T / 4 := by
    calc _ ≤ δ * |schedFloorA s0 n0 L K xa xb j| := mul_le_mul_of_nonneg_left (le_abs_self _) hδ0.le
      _ ≤ T / 4 := by
        rw [hδ]; unfold remParDelta
        rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith [abs_nonneg (schedFloorA s0 n0 L K xa xb j), hT]
  have h2 : η * schedFloorB s0 n0 L K xa xb δ j ≤ T / 4 := by
    calc _ ≤ η * |schedFloorB s0 n0 L K xa xb δ j| := mul_le_mul_of_nonneg_left (le_abs_self _) hη0.le
      _ ≤ T / 4 := by
        rw [hη]; unfold remParEta
        rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith [abs_nonneg (schedFloorB s0 n0 L K xa xb δ j), hT]
  have h3 : T / (4 * (A + 1)) * (schedRemErr s0 n0 L q0 q1 q2 c K xa xb 1 0 δ η j R m -
      schedRemErr s0 n0 L q0 q1 q2 c K xa xb 0 0 δ η j R m) ≤ T / 4 := by
    have hε0 : 0 ≤ T / (4 * (A + 1)) := by positivity
    calc _ ≤ T / (4 * (A + 1)) * A := mul_le_mul_of_nonneg_left hco.2.1 hε0
      _ ≤ T / 4 := by
        rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith
  have h4 : T / (4 * (B + 1)) * (schedRemErr s0 n0 L q0 q1 q2 c K xa xb 0 1 δ η j R m -
      schedRemErr s0 n0 L q0 q1 q2 c K xa xb 0 0 δ η j R m) ≤ T / 4 := by
    have hε0 : 0 ≤ T / (4 * (B + 1)) := by positivity
    calc _ ≤ T / (4 * (B + 1)) * B := mul_le_mul_of_nonneg_left hco.2.2 hε0
      _ ≤ T / 4 := by
        rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith
  have := hco.1 (T / (4 * (A + 1))) (T / (4 * (B + 1)))
  linarith

theorem remParDelta_ge (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) (T Fa : ℝ) (hT : 0 < T)
    (hFa : |schedFloorA s0 n0 L K xa xb j| ≤ Fa) :
    T / (4 * (Fa + 1)) ≤ remParDelta s0 n0 L K xa xb j T := by
  unfold remParDelta
  have h0 := abs_nonneg (schedFloorA s0 n0 L K xa xb j)
  apply div_le_div_of_nonneg_left hT.le (by positivity) (by linarith)

theorem remParEta_ge (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) (T Fb : ℝ) (hT : 0 < T)
    (hFb : |schedFloorB s0 n0 L K xa xb (remParDelta s0 n0 L K xa xb j T) j| ≤ Fb) :
    T / (4 * (Fb + 1)) ≤ remParEta s0 n0 L K xa xb j T := by
  unfold remParEta
  have h0 := abs_nonneg (schedFloorB s0 n0 L K xa xb (remParDelta s0 n0 L K xa xb j T) j)
  apply div_le_div_of_nonneg_left hT.le (by positivity) (by linarith)

theorem kwinFloorA_nonneg (γ : ℂ) (K xa xb : ℝ) (j : ℕ) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    0 ≤ kwinFloorA γ K xa xb j := by
  unfold kwinFloorA
  have : 0 ≤ xb - xa := by linarith
  positivity

theorem lvFloorA_nonneg (τ : ℝ) (γ : ℂ) (u β K xa xb : ℝ) (j : ℕ) (n0 : ℤ) (N : ℕ) (hτ : 0 < τ)
    (hK : 0 ≤ K) (hβ : 0 < β) (hxab : xa ≤ xb) (hℓ0 : ellK u β n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u β n0 1)
    (hℓN1 : ellK u β n0 (N - 1) ≤ xb) :
    0 ≤ lvFloorA τ γ u β K xa xb j n0 N := by
  obtain ⟨hmono, _⟩ := rSub_level_hyps (csOf τ) (by linarith : 0 < 2 * τ) u β xa xb n0 N hβ hxab hℓ0 hℓ1 hℓN1
  unfold lvFloorA
  exact Finset.sum_nonneg (fun i hi => kwinFloorA_nonneg _ _ _ _ _ hK (hmono i hi))

theorem ktFloorA_nonneg (τ : ℝ) (t : KTd) (K xa xb : ℝ) (j : ℕ) (hτ : 0 < τ) (hK : 0 ≤ K) (hxab : xa ≤ xb) :
    0 ≤ ktFloorA τ t K xa xb j := by
  unfold ktFloorA
  split_ifs with h1 h2
  · exact lvFloorA_nonneg τ _ _ _ K xa xb j _ _ hτ hK h1 hxab (nOf_ell0 _ _ _ xb h1) (nOf_ell1 _ _ _ h1)
      (NOf_ellN1 _ _ _ _ h1 hxab)
  · have h2' : 0 < -t.β := by linarith
    exact lvFloorA_nonneg τ _ _ _ K xa xb j _ _ hτ hK h2' hxab (nOf_ell0 _ _ _ xb h2') (nOf_ell1 _ _ _ h2')
      (NOf_ellN1 _ _ _ _ h2' hxab)
  · exact kwinFloorA_nonneg _ _ _ _ _ hK hxab

theorem schedFloorA_nonneg (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ)
    (hK : 0 ≤ K) (hxab : xa ≤ xb)
    (hτ : ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) :
    0 ≤ schedFloorA s0 n0 L K xa xb j := by
  unfold schedFloorA
  exact Finset.sum_nonneg (fun l hl => add_nonneg
    (ktFloorA_nonneg _ _ K xa xb j (hτ l (Finset.mem_range.1 hl)) hK hxab)
    (ktFloorA_nonneg _ _ K xa xb j (hτ l (Finset.mem_range.1 hl)) hK hxab))

theorem schedFloorA_abs_le (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ)
    (hK : 0 ≤ K) (hxab : xa ≤ xb) (hL : 0 < schedLens s0 n0 L)
    (hτ : ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) :
    |schedFloorA s0 n0 L K xa xb j| ≤ L * (2 * (K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)))) := by
  rw [abs_of_nonneg (schedFloorA_nonneg s0 n0 L K xa xb j hK hxab hτ)]
  exact schedFloorA_le_sqrt s0 n0 L K xa xb j hK hxab hL

theorem remParDelta_ge_poly (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) (T : ℝ) (hT : 0 < T)
    (hK : 0 ≤ K) (hxab : xa ≤ xb) (hL : 0 < schedLens s0 n0 L)
    (hτ : ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) :
    T / (4 * (L * (2 * (K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)))) + 1)) ≤
      remParDelta s0 n0 L K xa xb j T :=
  remParDelta_ge s0 n0 L K xa xb j T _ hT (schedFloorA_abs_le s0 n0 L K xa xb j hK hxab hL hτ)

theorem remParDelta_ge_poly' (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) (T : ℝ) (hT : 0 < T)
    (hK : 0 ≤ K) (hxab : xa ≤ xb) (hL : 0 < schedLens s0 n0 L) :
    T / (4 * (L * (2 * (K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)))) + 1)) ≤
      remParDelta s0 n0 L K xa xb j T :=
  remParDelta_ge_poly s0 n0 L K xa xb j T hT hK hxab hL (fun l hl => by
    have h := tau_lower s0 n0 L l hl hL
    by_contra h0
    have : |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| = 0 := le_antisymm (not_lt.1 h0) (abs_nonneg _)
    rw [this] at h; norm_num at h)

theorem kwinFloorB_nonneg (τ : ℝ) (γ : ℂ) (K xa xb B : ℝ) (j b : ℕ) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    0 ≤ kwinFloorB τ γ K xa xb B j b := by
  unfold kwinFloorB
  have : 0 ≤ xb - xa := by linarith
  positivity

theorem lvFloorB_nonneg (cj : Bool) (τ : ℝ) (γ : ℂ) (u β K xa xb δ : ℝ) (j : ℕ) (n0 : ℤ) (N : ℕ)
    (hτ : 0 < τ) (hK : 0 ≤ K) (hβ : 0 < β) (hxab : xa ≤ xb) (hℓ0 : ellK u β n0 0 ≤ xa)
    (hℓ1 : xa ≤ ellK u β n0 1) (hℓN1 : ellK u β n0 (N - 1) ≤ xb) :
    0 ≤ lvFloorB cj τ γ u β K xa xb δ j n0 N := by
  obtain ⟨hmono, _⟩ := rSub_level_hyps (csOf τ) (by linarith : 0 < 2 * τ) u β xa xb n0 N hβ hxab hℓ0 hℓ1 hℓN1
  unfold lvFloorB
  exact Finset.sum_nonneg (fun i hi => kwinFloorB_nonneg _ _ _ _ _ _ _ _ hK (hmono i hi))

theorem ktFloorB_nonneg (τ : ℝ) (t : KTd) (K xa xb δ : ℝ) (j : ℕ) (hτ : 0 < τ) (hK : 0 ≤ K)
    (hxab : xa ≤ xb) : 0 ≤ ktFloorB τ t K xa xb δ j := by
  unfold ktFloorB
  split_ifs with h1 h2
  · exact lvFloorB_nonneg _ τ _ _ _ K xa xb δ j _ _ hτ hK h1 hxab (nOf_ell0 _ _ _ xb h1) (nOf_ell1 _ _ _ h1)
      (NOf_ellN1 _ _ _ _ h1 hxab)
  · have h2' : 0 < -t.β := by linarith
    exact lvFloorB_nonneg _ τ _ _ _ K xa xb δ j _ _ hτ hK h2' hxab (nOf_ell0 _ _ _ xb h2') (nOf_ell1 _ _ _ h2')
      (NOf_ellN1 _ _ _ _ h2' hxab)
  · unfold zeroFloorB; exact kwinFloorB_nonneg _ _ _ _ _ _ _ _ hK hxab

theorem schedFloorB_nonneg (s0 : RecipState) (n0 L : ℕ) (K xa xb δ : ℝ) (j : ℕ)
    (hK : 0 ≤ K) (hxab : xa ≤ xb)
    (hτ : ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) :
    0 ≤ schedFloorB s0 n0 L K xa xb δ j := by
  unfold schedFloorB
  exact Finset.sum_nonneg (fun l hl => add_nonneg
    (ktFloorB_nonneg _ _ K xa xb δ j (hτ l (Finset.mem_range.1 hl)) hK hxab)
    (ktFloorB_nonneg _ _ K xa xb δ j (hτ l (Finset.mem_range.1 hl)) hK hxab))

theorem remParEta_ge_param (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) (T : ℝ) (hT : 0 < T)
    (hK : 0 ≤ K) (hxab : xa ≤ xb) (hL : 0 < schedLens s0 n0 L) (bmax : ℕ)
    (hb : ∀ l < L, TermBands (lvTerm1 s0 n0 l) xa xb bmax ∧ TermBands (lvTerm2 s0 l) xa xb bmax)
    (hτ : ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) :
    T / (4 * (L * (2 * floorBBound (1 / (2 * (n0 : ℝ))) (Real.sqrt n0 / 2) bmax K xa xb
        (remParDelta s0 n0 L K xa xb j T) j) + 1)) ≤ remParEta s0 n0 L K xa xb j T := by
  refine remParEta_ge s0 n0 L K xa xb j T _ hT ?_
  rw [abs_of_nonneg (schedFloorB_nonneg s0 n0 L K xa xb _ j hK hxab hτ)]
  exact schedFloorB_le_param s0 n0 L K xa xb _ j hK hxab hL bmax hb (by unfold remParDelta; positivity)

end ThreeTen
end DirichletDivisor
