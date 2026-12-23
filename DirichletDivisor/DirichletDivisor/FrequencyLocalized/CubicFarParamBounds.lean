module

public import DirichletDivisor.FrequencyLocalized.CubicNearParamBounds

@[expose] public section

set_option linter.style.whitespace false

/-!
# Size bounds for the far-range parameters `(K, D, e)` (Lemma 5.3, `|t| ≥ 2s`)

Same closed forms `nearKb`, `nearDb`, `nearEb` as in the near range, with `r_max = l + 1`
(pole orders `r = l - i + 1`) and `Λ ≥ (1 + farWeightSum l w z)/η`.  The pole sums are far from
the poles (`‖t - k₀‖ ≥ (3s+1)/2 ≥ 1`), so their size is independent of `t`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem farWeightSum_nonneg (l : ℕ) (w z : ℝ) : 0 ≤ farWeightSum l w z := by
  unfold farWeightSum
  exact Finset.sum_nonneg (fun _ _ => mul_nonneg (norm_nonneg _)
    (add_nonneg (pow_nonneg (abs_nonneg _) _) (pow_nonneg (abs_nonneg _) _)))

/-- Pole-polynomial size bound when the evaluation point is at distance `≥ 1` from the centre. -/
theorem polePolyL1_le_of_ge_one (s K D r : ℕ) (hs1 : 1 ≤ s) (τ : ℂ)
    (hτ : 1 ≤ ‖τ - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖) :
    polePolyL1 K D r τ ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) ≤
      (((D : ℝ) + 1) * ((K : ℝ) + s) ^ D) ^ r := by
  have hk0 := norm_k0_le s hs1
  unfold polePolyL1
  obtain ⟨κ, hκ0, hκs, hκ⟩ : ∃ κ : ℝ, 0 ≤ κ ∧ κ ≤ s ∧
      κ = ‖((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ :=
    ⟨_, norm_nonneg _, hk0, rfl⟩
  obtain ⟨ν, hν1, hν⟩ : ∃ ν : ℝ, 1 ≤ ν ∧ ν = ‖τ - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ :=
    ⟨_, hτ, rfl⟩
  rw [← hκ, ← hν]
  have h1 : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  have hKs : (1 : ℝ) ≤ (K : ℝ) + s := by
    have := (Nat.cast_nonneg K : (0 : ℝ) ≤ K); linarith
  refine pow_le_pow_left₀ (Finset.sum_nonneg fun j _ => by positivity) ?_ r
  refine (Finset.sum_le_sum (g := fun _ => ((K : ℝ) + s) ^ D) ?_).trans ?_
  · intro j hj
    have hjD : j ≤ D := Nat.lt_succ_iff.1 (Finset.mem_range.1 hj)
    have hnum : ((K : ℝ) + κ) ^ j ≤ ((K : ℝ) + s) ^ j :=
      pow_le_pow_left₀ (add_nonneg (Nat.cast_nonneg K) hκ0) (by linarith) j
    have hpowj : ((K : ℝ) + s) ^ j ≤ ((K : ℝ) + s) ^ D := pow_le_pow_right₀ hKs hjD
    have hdenpow : (1 : ℝ) ≤ ν ^ (j + 1) := one_le_pow₀ hν1
    calc ((K : ℝ) + κ) ^ j / ν ^ (j + 1) ≤ ((K : ℝ) + κ) ^ j :=
          div_le_self (pow_nonneg (add_nonneg (Nat.cast_nonneg K) hκ0) _) hdenpow
      _ ≤ ((K : ℝ) + s) ^ D := hnum.trans hpowj
  · exact le_of_eq (by simp)

/-- Precision requirement bound from a pole-polynomial bound. -/
theorem prec_bound_of_L1 (s rmax K D r : ℕ) (η' Λ L : ℝ) (hs1 : 1 ≤ s) (hΛ1 : 1 ≤ Λ) (hη' : 0 < η')
    (hinv : 1 / η' ≤ Λ) (hr : r ≤ rmax)
    (hK : K ≤ s + nearKb s Λ) (hD : D ≤ nearDb s rmax Λ)
    (hL : L ≤ (((D : ℝ) + 1) * ((K : ℝ) + s) ^ D) ^ r) :
    Nat.clog 2 ⌈3 * L / η'⌉₊ ≤ nearEb s rmax Λ := by
  have hKR : (K : ℝ) + s ≤ (s : ℝ) + (nearKb s Λ : ℕ) + s := by
    have : (K : ℝ) ≤ (s : ℝ) + (nearKb s Λ : ℕ) := by exact_mod_cast hK
    linarith
  have hKs : (1 : ℝ) ≤ (K : ℝ) + s := by
    have h1 : (1 : ℝ) ≤ s := by exact_mod_cast hs1
    have := (Nat.cast_nonneg K : (0 : ℝ) ≤ K); linarith
  have hDR : (D : ℝ) + 1 ≤ ((nearDb s rmax Λ : ℕ) : ℝ) + 1 := by
    have : (D : ℝ) ≤ (nearDb s rmax Λ : ℕ) := by exact_mod_cast hD
    linarith
  have hBpow : ((K : ℝ) + s) ^ D ≤ ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (nearDb s rmax Λ) :=
    (pow_le_pow_left₀ (by linarith) hKR D).trans (pow_le_pow_right₀ (by linarith) hD)
  have hB1 : (1 : ℝ) ≤ ((D : ℝ) + 1) * ((K : ℝ) + s) ^ D := by
    have h1 : (1 : ℝ) ≤ (D : ℝ) + 1 := by
      have := (Nat.cast_nonneg D : (0 : ℝ) ≤ D); linarith
    have h2 : (1 : ℝ) ≤ ((K : ℝ) + s) ^ D := one_le_pow₀ hKs
    nlinarith
  have hBB : ((D : ℝ) + 1) * ((K : ℝ) + s) ^ D ≤
      (((nearDb s rmax Λ : ℕ) : ℝ) + 1) *
        ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (nearDb s rmax Λ) :=
    mul_le_mul hDR hBpow (by positivity) (by positivity)
  have hLle2 : L ≤ ((((nearDb s rmax Λ : ℕ) : ℝ) + 1) *
      ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (nearDb s rmax Λ)) ^ rmax :=
    hL.trans ((pow_le_pow_left₀ (by positivity) hBB _).trans
      (pow_le_pow_right₀ (hB1.trans hBB) hr))
  have hdiv : 3 * L / η' ≤ 3 * ((((nearDb s rmax Λ : ℕ) : ℝ) + 1) *
      ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (nearDb s rmax Λ)) ^ rmax * Λ := by
    rw [div_eq_mul_one_div]
    exact mul_le_mul (by linarith) hinv (le_of_lt (one_div_pos.2 hη')) (by positivity)
  exact Nat.clog_mono_right 2 (Nat.ceil_mono hdiv)

/-- `1/tailTarget` is at most `3(1 + s r_max 2^{r_max}) Λ`. -/
theorem tailTarget_inv_le_Q (s r rmax : ℕ) (hs1 : 1 ≤ s) (η' Λ : ℝ) (hpos : 0 < η')
    (hinv : 1 / η' ≤ Λ) (hΛ1 : 1 ≤ Λ) (hr : r ≤ rmax) :
    1 / tailTarget s r 1 η' ≤ 3 * (1 + (s : ℝ) * rmax * 2 ^ rmax) * Λ := by
  have hs1R : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  have hAbig : (1 : ℝ) ≤ 1 + (s : ℝ) * rmax * 2 ^ rmax := by
    have : (0 : ℝ) ≤ (s : ℝ) * rmax * 2 ^ rmax := by positivity
    linarith
  have hQpos : (0 : ℝ) < 3 * (1 + (s : ℝ) * rmax * 2 ^ rmax) * Λ := by positivity
  have hQ1 : (1 : ℝ) ≤ 3 * (1 + (s : ℝ) * rmax * 2 ^ rmax) * Λ := by nlinarith
  have hrR : (r : ℝ) ≤ (rmax : ℝ) := by exact_mod_cast hr
  have hA : 1 + (s : ℝ) * (r : ℝ) * (1 + 1) ^ (r - 1) ≤ 1 + (s : ℝ) * rmax * 2 ^ rmax := by
    have h2 : ((1 : ℝ) + 1) ^ (r - 1) ≤ 2 ^ rmax := by
      norm_num
      exact pow_le_pow_right₀ (by norm_num) (by omega)
    have h3 : (s : ℝ) * (r : ℝ) ≤ (s : ℝ) * rmax :=
      mul_le_mul_of_nonneg_left hrR (by positivity)
    have h4 : (0 : ℝ) ≤ (1 + 1 : ℝ) ^ (r - 1) := by positivity
    have h5 : (0 : ℝ) ≤ (s : ℝ) * rmax := by positivity
    nlinarith [mul_le_mul h3 h2 h4 h5]
  have hδpos := tailTarget_pos s r 1 η' zero_le_one hpos
  have hA0 : (0 : ℝ) < 3 * (1 + (s : ℝ) * (r : ℝ) * (1 + 1) ^ (r - 1)) := by positivity
  have hXpos : 0 < η' / (3 * (1 + (s : ℝ) * (r : ℝ) * (1 + 1) ^ (r - 1))) :=
    div_pos hpos hA0
  have hX : 1 / (3 * (1 + (s : ℝ) * rmax * 2 ^ rmax) * Λ) ≤
      η' / (3 * (1 + (s : ℝ) * (r : ℝ) * (1 + 1) ^ (r - 1))) := by
    refine (one_div_le hQpos hXpos).2 ?_
    rw [one_div_div, div_eq_mul_one_div]
    exact mul_le_mul (by linarith) hinv (by positivity) (by positivity)
  have hδ : 1 / (3 * (1 + (s : ℝ) * rmax * 2 ^ rmax) * Λ) ≤ tailTarget s r 1 η' :=
    le_min ((div_le_one hQpos).2 hQ1) hX
  exact (one_div_le hδpos hQpos).2 hδ

/-- Distance of `t` from the centre in the far range. -/
theorem far_dist_ge (s : ℕ) (hs1 : 1 ≤ s) (t : ℝ) (ht : 2 * (s : ℝ) ≤ |t|) :
    (3 * (s : ℝ) + 1) / 2 ≤ |t - ((s : ℝ) - 1) / 2| := by
  have h1 : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  have hk0 : 0 ≤ ((s : ℝ) - 1) / 2 := by linarith
  have h := abs_sub_abs_le_abs_sub t (((s : ℝ) - 1) / 2)
  rw [abs_of_nonneg hk0] at h
  linarith

theorem norm_t_sub_k0 (s : ℕ) (t : ℝ) :
    ‖(t : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ = |t - ((s : ℝ) - 1) / 2| := by
  have h : (t : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) = ((t - ((s : ℝ) - 1) / 2 : ℝ) : ℂ) := by
    push_cast; ring
  rw [h, Complex.norm_real, Real.norm_eq_abs]

/-- **Far-range parameters with explicit size bounds.** -/
theorem far_explicit_exists_bounded (s l : ℕ) (hs1 : 1 ≤ s) (a b t w z : ℝ)
    (ht : 2 * (s : ℝ) ≤ |t|) (η : ℝ) (hη : 0 < η) (Λ : ℝ) (hΛ1 : 1 ≤ Λ)
    (hΛ : (1 + farWeightSum l w z) / η ≤ Λ) :
    ∃ K D e : ℕ, 0 < K ∧ s ≤ K ∧ K ≤ s + nearKb s Λ ∧ D ≤ nearDb s (l + 1) Λ ∧
      e ≤ nearEb s (l + 1) Λ ∧
    ‖(∫ x in w..z, quadSumF s a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        farEval K s D e l t w z ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
          ⌊(a - z) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ⌊(a - w) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η := by
  classical
  have hs1R : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  have hF0 := farWeightSum_nonneg l w z
  have hη'pos : 0 < η / (1 + farWeightSum l w z) := div_pos hη (by linarith)
  have hinv : 1 / (η / (1 + farWeightSum l w z)) ≤ Λ := by
    rw [one_div_div]; exact hΛ
  have hdist := far_dist_ge s hs1 t ht
  have hnormt := norm_t_sub_k0 s t
  have hY : 1 ≤ (1 - ((s : ℝ) - 1) / 2 / |t - ((s : ℝ) - 1) / 2|) *
      ‖(t : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ := by
    rw [hnormt]
    have hpos : 0 < |t - ((s : ℝ) - 1) / 2| := by linarith
    have key : ∀ d R : ℝ, 0 < d → (1 - R / d) * d = d - R := by
      intro d R hd
      first
        | (field_simp; done)
        | (field_simp; ring)
    rw [key _ _ hpos]
    linarith
  obtain ⟨K, D, e, hK0, hKb, hDb, heb, hall⟩ := explicitParams_common_bound
    (range (l + 1)) s (fun i : ℕ => l - i + 1)
    (fun _ => (((s : ℝ) - 1) / 2) / |t - ((s : ℝ) - 1) / 2|) (fun _ => 1 / (1 : ℝ))
    (fun _ => (t : ℂ)) (fun _ => ((((s : ℝ) - 1) / 2 : ℝ) : ℂ))
    (fun _ => η / (1 + farWeightSum l w z)) (fun _ => 1) s
    (nearKb s Λ) (nearDb s (l + 1) Λ) (nearEb s (l + 1) Λ)
    (by
      intro i hi
      have hC : roundConst s (l - i + 1) (1 / (1 : ℝ)) = roundConst s 0 1 := by
        simp [roundConst]
      unfold nearKb
      rw [hC]
      have hC0 : 0 ≤ roundConst s 0 1 := by unfold roundConst; positivity
      have : 3 * roundConst s 0 1 / (η / (1 + farWeightSum l w z)) ≤
          3 * roundConst s 0 1 * Λ := by
        rw [div_eq_mul_one_div]
        exact mul_le_mul_of_nonneg_left hinv (by positivity)
      exact Nat.add_le_add_right (Nat.ceil_mono this) 1)
    (by
      intro i hi
      have hW : (1 / (1 : ℝ)) = 1 := by norm_num
      rw [hW]
      have hδ := tailTarget_inv_le_Q s (l - i + 1) (l + 1) hs1 _ Λ hη'pos hinv hΛ1
        (by omega)
      have hδpos := tailTarget_pos s (l - i + 1) 1 _ zero_le_one hη'pos
      have hδY : tailTarget s (l - i + 1) 1 (η / (1 + farWeightSum l w z)) ≤
          tailTarget s (l - i + 1) 1 (η / (1 + farWeightSum l w z)) *
            (1 - ((s : ℝ) - 1) / 2 / |t - ((s : ℝ) - 1) / 2|) *
            ‖(t : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ := by
        rw [mul_assoc]
        nlinarith
      have hceil : ⌈1 / (tailTarget s (l - i + 1) 1 (η / (1 + farWeightSum l w z)) *
          (1 - ((s : ℝ) - 1) / 2 / |t - ((s : ℝ) - 1) / 2|) *
          ‖(t : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖)⌉₊ ≤ nearQ s (l + 1) Λ :=
        Nat.ceil_mono ((one_div_le_one_div_of_le hδpos hδY).trans hδ)
      calc 1 * Nat.clog 2 _ ≤ Nat.clog 2 (nearQ s (l + 1) Λ) := by
            rw [one_mul]; exact Nat.clog_mono_right 2 hceil
        _ ≤ nearDb s (l + 1) Λ := Nat.le_mul_of_pos_left _ hs1)
    (by
      intro i hi K hK D hD
      have hnorm : 1 ≤ ‖(t : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ := by
        rw [norm_t_sub_k0]; linarith
      exact prec_bound_of_L1 s (l + 1) K D (l - i + 1) _ Λ _ hs1 hΛ1 hη'pos hinv (by omega) hK hD
        (polePolyL1_le_of_ge_one s K D (l - i + 1) hs1 (t : ℂ) hnorm))
  refine ⟨K, D, e, by omega, hK0, hKb, hDb, heb, ?_⟩
  exact far_regime_explicit K s D e l (by omega) hK0 hs1 a b t w z ht η hη hall

end ThreeTen
end DirichletDivisor
