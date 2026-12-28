module

public import DirichletDivisor.FrequencyLocalized.CubicFarParamBounds

@[expose] public section

set_option linter.style.whitespace false

/-!
# Far-range parameters with polylog size bounds (risk R8)

In the far regime `|t| ≥ 2s` the pole-sum ratio is `ρ ≤ 1/3`, so the truncation multiplier is `m = 1`
and `D ≤ clog₂ nearQ` with no factor `s`.  `farDb s rmax Λ = clog₂ (nearQ s rmax Λ)` is therefore
logarithmic in `s Λ`, and `farEb` (the precision bits) is polylogarithmic.  `K ≤ s + nearKb s Λ` is
polynomial in `s`, hence `log K` is logarithmic.  This replaces `nearDb` (which carries the factor
`s` needed in the near regime) in the far evaluator of Lemma 5.3.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

noncomputable def farDb (s rmax : ℕ) (Λ : ℝ) : ℕ := Nat.clog 2 (nearQ s rmax Λ)

noncomputable def farEb (s rmax : ℕ) (Λ : ℝ) : ℕ :=
  Nat.clog 2 ⌈3 * ((((farDb s rmax Λ : ℕ) : ℝ) + 1) *
    ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (farDb s rmax Λ)) ^ rmax * Λ⌉₊

theorem prec_bound_polylog (s rmax K D r : ℕ) (η' Λ L : ℝ) (hs1 : 1 ≤ s) (hΛ1 : 1 ≤ Λ) (hη' : 0 < η')
    (hinv : 1 / η' ≤ Λ) (hr : r ≤ rmax)
    (hK : K ≤ s + nearKb s Λ) (hD : D ≤ farDb s rmax Λ)
    (hL : L ≤ (((D : ℝ) + 1) * ((K : ℝ) + s) ^ D) ^ r) :
    Nat.clog 2 ⌈3 * L / η'⌉₊ ≤ farEb s rmax Λ := by
  have hKR : (K : ℝ) + s ≤ (s : ℝ) + (nearKb s Λ : ℕ) + s := by
    have : (K : ℝ) ≤ (s : ℝ) + (nearKb s Λ : ℕ) := by exact_mod_cast hK
    linarith
  have hKs : (1 : ℝ) ≤ (K : ℝ) + s := by
    have h1 : (1 : ℝ) ≤ s := by exact_mod_cast hs1
    have := (Nat.cast_nonneg K : (0 : ℝ) ≤ K); linarith
  have hDR : (D : ℝ) + 1 ≤ ((farDb s rmax Λ : ℕ) : ℝ) + 1 := by
    have : (D : ℝ) ≤ (farDb s rmax Λ : ℕ) := by exact_mod_cast hD
    linarith
  have hBpow : ((K : ℝ) + s) ^ D ≤ ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (farDb s rmax Λ) :=
    (pow_le_pow_left₀ (by linarith) hKR D).trans (pow_le_pow_right₀ (by linarith) hD)
  have hB1 : (1 : ℝ) ≤ ((D : ℝ) + 1) * ((K : ℝ) + s) ^ D := by
    have h1 : (1 : ℝ) ≤ (D : ℝ) + 1 := by
      have := (Nat.cast_nonneg D : (0 : ℝ) ≤ D); linarith
    have h2 : (1 : ℝ) ≤ ((K : ℝ) + s) ^ D := one_le_pow₀ hKs
    nlinarith
  have hBB : ((D : ℝ) + 1) * ((K : ℝ) + s) ^ D ≤
      (((farDb s rmax Λ : ℕ) : ℝ) + 1) *
        ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (farDb s rmax Λ) :=
    mul_le_mul hDR hBpow (by positivity) (by positivity)
  have hLle2 : L ≤ ((((farDb s rmax Λ : ℕ) : ℝ) + 1) *
      ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (farDb s rmax Λ)) ^ rmax :=
    hL.trans ((pow_le_pow_left₀ (by positivity) hBB _).trans
      (pow_le_pow_right₀ (hB1.trans hBB) hr))
  have hdiv : 3 * L / η' ≤ 3 * ((((farDb s rmax Λ : ℕ) : ℝ) + 1) *
      ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (farDb s rmax Λ)) ^ rmax * Λ := by
    rw [div_eq_mul_one_div]
    exact mul_le_mul (by linarith) hinv (le_of_lt (one_div_pos.2 hη')) (by positivity)
  exact Nat.clog_mono_right 2 (Nat.ceil_mono hdiv)

/-- **Far-range parameters with explicit size bounds.** -/
theorem far_explicit_polylog (s l : ℕ) (hs1 : 1 ≤ s) (a b t w z : ℝ)
    (ht : 2 * (s : ℝ) ≤ |t|) (η : ℝ) (hη : 0 < η) (Λ : ℝ) (hΛ1 : 1 ≤ Λ)
    (hΛ : (1 + farWeightSum l w z) / η ≤ Λ) :
    ∃ K D e : ℕ, 0 < K ∧ s ≤ K ∧ K ≤ s + nearKb s Λ ∧ D ≤ farDb s (l + 1) Λ ∧
      e ≤ farEb s (l + 1) Λ ∧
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
    (nearKb s Λ) (farDb s (l + 1) Λ) (farEb s (l + 1) Λ)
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
      rw [one_mul]; exact Nat.clog_mono_right 2 hceil)
    (by
      intro i hi K hK D hD
      have hnorm : 1 ≤ ‖(t : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ := by
        rw [norm_t_sub_k0]; linarith
      exact prec_bound_polylog s (l + 1) K D (l - i + 1) _ Λ _ hs1 hΛ1 hη'pos hinv (by omega) hK hD
        (polePolyL1_le_of_ge_one s K D (l - i + 1) hs1 (t : ℂ) hnorm))
  refine ⟨K, D, e, by omega, hK0, hKb, hDb, heb, ?_⟩
  exact far_regime_explicit K s D e l (by omega) hK0 hs1 a b t w z ht η hη hall

end ThreeTen
end DirichletDivisor
