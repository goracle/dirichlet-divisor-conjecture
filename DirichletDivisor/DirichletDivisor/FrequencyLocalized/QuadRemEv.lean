module

public import DirichletDivisor.FrequencyLocalized.QuadRemTerm
public import DirichletDivisor.FrequencyLocalized.PolyAffineRecentre

@[expose] public section

set_option linter.style.whitespace false

/-!
# `RemEv`: evaluability of the x-window outer integral of a continuous weight (WP4 assembly)

`RemEv c K j xa xb q0 q1 q2 G` says `∫₀^K airyPhaseTerm c 0 0 0 j y · ∫_{xa}^{xb} e(q0+q1x+q2x²+xy) G(x) dx dy`
is within every `δ > 0` of some value.  We show it for every continuous `G` that is uniformly
polynomial-approximable on the window, for every real `q2` (the `q2 = 0` case by a tiny quadratic perturbation),
and close it under sums, scalar multiples, interval gluing and absorbing a phase into `(q0,q1,q2)`.
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

def RemEv (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 : ℝ) (G : ℝ → ℂ) : Prop :=
  ∀ δ : ℝ, 0 < δ → ∃ v : ℂ, ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
    ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) - v‖ ≤ δ

theorem norm_unitPhase_sub_le_tight (a b : ℝ) : ‖unitPhase a - unitPhase b‖ ≤ 2 * Real.pi * |a - b| := by
  have h : unitPhase a - unitPhase b = unitPhase b * (unitPhase (a - b) - 1) := by
    have : unitPhase a = unitPhase b * unitPhase (a - b) := by
      rw [← unitPhase_add]; congr 1; ring
    rw [this]; ring
  have h2 : unitPhase (a - b) = Complex.exp (Complex.I * ((2 * Real.pi * (a - b) : ℝ) : ℂ)) := by
    unfold unitPhase; congr 1; push_cast; ring
  rw [h, norm_mul, unitPhase_norm, one_mul, h2]
  refine Real.norm_exp_I_mul_ofReal_sub_one_le.trans ?_
  rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * Real.pi)]

theorem continuous_phase_window (q0 q1 q2 xa xb : ℝ) (G : ℝ → ℂ) (hG : Continuous G) :
    Continuous fun y : ℝ => ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x := by
  have hq : Continuous fun p : ℝ × ℝ =>
      unitPhase (q0 + q1 * p.2 + q2 * p.2 ^ 2 + p.2 * p.1) * G p.2 := by
    have : Continuous fun p : ℝ × ℝ => unitPhase (q0 + q1 * p.2 + q2 * p.2 ^ 2 + p.2 * p.1) :=
      unitPhase_continuous.comp (by fun_prop)
    exact this.mul (hG.comp continuous_snd)
  exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' (μ := volume)
    (f := fun y x => unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) hq xa xb

theorem rem_ev_of_poly (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 : ℝ) (G : ℝ → ℂ) (hG : Continuous G)
    (hK : 0 ≤ K) (hxab : xa ≤ xb)
    (hP : ∀ ε : ℝ, 0 < ε → ∃ (N : ℕ) (cf : ℕ → ℂ), ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖G x - ∑ i ∈ range N, cf i * (x : ℂ) ^ i‖ ≤ ε) (hq2 : q2 ≠ 0) :
    RemEv c K j xa xb q0 q1 q2 G := by
  intro δ hδ
  set W : ℝ := K ^ j * K * (xb - xa) + 1 with hW
  have hW0 : 0 < W := by
    have : 0 ≤ K ^ j * K * (xb - xa) := by
      have := sub_nonneg.2 hxab; positivity
    linarith
  set ε : ℝ := δ / (2 * W) with hε
  have hε0 : 0 < ε := by positivity
  obtain ⟨N, cf, hcf⟩ := hP ε hε0
  have hbd : K ^ j * K * ((xb - xa) * ε) ≤ δ / 2 := by
    have h1 : K ^ j * K * (xb - xa) ≤ W := by rw [hW]; linarith
    calc K ^ j * K * ((xb - xa) * ε) = (K ^ j * K * (xb - xa)) * ε := by ring
      _ ≤ W * ε := mul_le_mul_of_nonneg_right h1 hε0.le
      _ = δ / 2 := by rw [hε]; field_simp
  rcases lt_or_gt_of_ne hq2 with hneg | hpos
  · obtain ⟨n, d, hd⟩ := poly_affine_recentre N cf xa 1
    obtain ⟨v, hv⟩ := rem_term_approx_neg q0 q1 q2 c K xa xb (δ / 2) ε j n G d hG hneg hK hxab
      (by positivity) hε0.le (fun x hx1 hx2 => by
        have := hcf x hx1 hx2
        have h := hd (x - xa)
        simp only [one_mul, add_sub_cancel] at h
        rwa [← h])
    exact ⟨v, hv.trans (by linarith)⟩
  · obtain ⟨n, d, hd⟩ := poly_affine_recentre N cf xb (-1)
    obtain ⟨v, hv⟩ := rem_term_approx_pos q0 q1 q2 c K xa xb (δ / 2) ε j n G d hG hpos hK hxab
      (by positivity) hε0.le (fun x hx1 hx2 => by
        have := hcf x hx1 hx2
        have h := hd (xb - x)
        simp only [neg_mul, one_mul, ← sub_eq_add_neg, sub_sub_cancel] at h
        rwa [← h])
    exact ⟨v, hv.trans (by linarith)⟩

theorem rem_ev_perturb (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 q2' B : ℝ) (G : ℝ → ℂ) (hG : Continuous G)
    (hK : 0 ≤ K) (hxab : xa ≤ xb) (hB : ∀ x : ℝ, xa ≤ x → x ≤ xb → ‖G x‖ ≤ B)
    (hev : RemEv c K j xa xb q0 q1 q2' G) (δ δ' : ℝ) (hδ : 0 < δ) :
    ∃ v : ℂ, ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) - v‖ ≤
      δ + K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2)))) := by
  obtain ⟨v, hv⟩ := hev δ hδ
  refine ⟨v, ?_⟩
  set I0 := ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x with hI0
  set I1 := ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2' * x ^ 2 + x * y) * G x with hI1
  have hairyc := airyPhaseTerm_continuous c 0 0 0 j
  have hc0 : IntervalIntegrable (fun y : ℝ => airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) volume 0 K :=
    (hairyc.mul (continuous_phase_window q0 q1 q2 xa xb G hG)).intervalIntegrable _ _
  have hc1 : IntervalIntegrable (fun y : ℝ => airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2' * x ^ 2 + x * y) * G x) volume 0 K :=
    (hairyc.mul (continuous_phase_window q0 q1 q2' xa xb G hG)).intervalIntegrable _ _
  have hsub : I0 - I1 = ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
      ((∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) -
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2' * x ^ 2 + x * y) * G x) := by
    rw [hI0, hI1, ← intervalIntegral.integral_sub hc0 hc1]
    exact intervalIntegral.integral_congr (fun y _ => by show _ = _; rw [mul_sub])
  have hbd : ‖I0 - I1‖ ≤ K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2)))) := by
    rw [hsub]
    refine (intervalIntegral.norm_integral_le_of_norm_le_const (C := K ^ j *
      ((xb - xa) * (B * (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2))))) (fun y hy => ?_)).trans
      (by rw [sub_zero, abs_of_nonneg hK]; nlinarith [le_refl K])
    rw [Set.uIoc_of_le hK] at hy
    rw [norm_mul]
    have h1 : ‖airyPhaseTerm c 0 0 0 j y‖ ≤ K ^ j :=
      airyPhaseTerm_bound_Icc c 0 0 0 K j hK y (by rw [Set.uIcc_of_le hK]; exact ⟨hy.1.le, hy.2⟩)
    have hI : ‖(∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) -
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2' * x ^ 2 + x * y) * G x‖ ≤
        (B * (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2))) * |xb - xa| := by
      have hi0 : IntervalIntegrable (fun x : ℝ => unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x)
          volume xa xb :=
        ((unitPhase_continuous.comp (by fun_prop)).mul hG).intervalIntegrable _ _
      have hi1 : IntervalIntegrable (fun x : ℝ => unitPhase (q0 + q1 * x + q2' * x ^ 2 + x * y) * G x)
          volume xa xb :=
        ((unitPhase_continuous.comp (by fun_prop)).mul hG).intervalIntegrable _ _
      rw [← intervalIntegral.integral_sub hi0 hi1]
      refine intervalIntegral.norm_integral_le_of_norm_le_const (fun x hx => ?_)
      rw [Set.uIoc_of_le hxab] at hx
      rw [← sub_mul, norm_mul]
      have hx2 : x ^ 2 ≤ (|xa| + |xb|) ^ 2 := by
        have : |x| ≤ |xa| + |xb| := by
          rcases abs_cases x with ⟨h, _⟩ | ⟨h, _⟩ <;>
            rcases abs_cases xa with ⟨h2, _⟩ | ⟨h2, _⟩ <;>
            rcases abs_cases xb with ⟨h3, _⟩ | ⟨h3, _⟩ <;> linarith [hx.1, hx.2]
        calc x ^ 2 = |x| ^ 2 := (sq_abs x).symm
          _ ≤ _ := pow_le_pow_left₀ (abs_nonneg x) this 2
      have hdiff : ‖unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) -
          unitPhase (q0 + q1 * x + q2' * x ^ 2 + x * y)‖ ≤
          2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2) := by
        refine (norm_unitPhase_sub_le_tight _ _).trans ?_
        have : |q0 + q1 * x + q2 * x ^ 2 + x * y - (q0 + q1 * x + q2' * x ^ 2 + x * y)| =
            |q2 - q2'| * x ^ 2 := by
          rw [show q0 + q1 * x + q2 * x ^ 2 + x * y - (q0 + q1 * x + q2' * x ^ 2 + x * y) =
            (q2 - q2') * x ^ 2 by ring, abs_mul, abs_of_nonneg (sq_nonneg x)]
        rw [this]
        have := Real.pi_pos
        nlinarith [mul_le_mul_of_nonneg_left hx2 (abs_nonneg (q2 - q2'))]
      calc _ ≤ (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2)) * B :=
            mul_le_mul hdiff (hB x hx.1.le hx.2) (norm_nonneg _) (by positivity)
        _ = _ := by ring
    rw [abs_of_nonneg (sub_nonneg.2 hxab)] at hI
    calc _ ≤ K ^ j * ((B * (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2))) * (xb - xa)) :=
          mul_le_mul h1 hI (norm_nonneg _) (by positivity)
      _ = _ := by ring
  calc _ = ‖(I0 - I1) + (I1 - v)‖ := by congr 1; ring
    _ ≤ _ := (norm_add_le _ _).trans (by linarith [hbd, hv])

theorem rem_ev_of_poly_any (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 : ℝ) (G : ℝ → ℂ) (hG : Continuous G)
    (hK : 0 ≤ K) (hxab : xa ≤ xb)
    (hP : ∀ ε : ℝ, 0 < ε → ∃ (N : ℕ) (cf : ℕ → ℂ), ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖G x - ∑ i ∈ range N, cf i * (x : ℂ) ^ i‖ ≤ ε) :
    RemEv c K j xa xb q0 q1 q2 G := by
  by_cases hq2 : q2 = 0
  · subst hq2
    intro δ hδ
    obtain ⟨B, hB⟩ := (isCompact_Icc (a := xa) (b := xb)).exists_bound_of_continuousOn hG.continuousOn
    set B' : ℝ := max B 0 with hB'
    have hBn : ∀ x : ℝ, xa ≤ x → x ≤ xb → ‖G x‖ ≤ B' := fun x h1 h2 =>
      (hB x ⟨h1, h2⟩).trans (le_max_left _ _)
    set D : ℝ := K ^ j * K * ((xb - xa) * (B' * (2 * Real.pi * ((|xa| + |xb|) ^ 2)))) with hD
    have hD0 : 0 ≤ D := by
      have := sub_nonneg.2 hxab
      have := le_max_right B 0
      positivity
    set η : ℝ := δ / (2 * (D + 1)) with hη
    have hη0 : 0 < η := by positivity
    have hev := rem_ev_of_poly c K j xa xb q0 q1 (-η) G hG hK hxab hP (by linarith)
    obtain ⟨v, hv⟩ := rem_ev_perturb c K j xa xb q0 q1 0 (-η) B' G hG hK hxab hBn hev (δ / 2) 0
      (by positivity)
    refine ⟨v, hv.trans ?_⟩
    have : K ^ j * K * ((xb - xa) * (B' * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2)))) = D * η := by
      rw [hD]; simp [abs_of_pos hη0]; ring
    rw [this]
    have h3 : D * η ≤ δ / 2 := by
      rw [hη]
      calc D * (δ / (2 * (D + 1))) = δ / 2 * (D / (D + 1)) := by field_simp
        _ ≤ δ / 2 * 1 := by
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          rw [div_le_one (by linarith)]; linarith
        _ = δ / 2 := mul_one _
    linarith
  · exact rem_ev_of_poly c K j xa xb q0 q1 q2 G hG hK hxab hP hq2

theorem rem_ev_add (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 : ℝ) (G₁ G₂ : ℝ → ℂ) (h1 : Continuous G₁)
    (h2 : Continuous G₂) (hK : 0 ≤ K) (e1 : RemEv c K j xa xb q0 q1 q2 G₁)
    (e2 : RemEv c K j xa xb q0 q1 q2 G₂) : RemEv c K j xa xb q0 q1 q2 (fun x => G₁ x + G₂ x) := by
  intro δ hδ
  obtain ⟨v1, hv1⟩ := e1 (δ / 2) (by positivity)
  obtain ⟨v2, hv2⟩ := e2 (δ / 2) (by positivity)
  refine ⟨v1 + v2, ?_⟩
  have hairyc := airyPhaseTerm_continuous c 0 0 0 j
  have i1 : IntervalIntegrable (fun y : ℝ => airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G₁ x) volume 0 K :=
    (hairyc.mul (continuous_phase_window q0 q1 q2 xa xb G₁ h1)).intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun y : ℝ => airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G₂ x) volume 0 K :=
    (hairyc.mul (continuous_phase_window q0 q1 q2 xa xb G₂ h2)).intervalIntegrable _ _
  have hsplit : (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * (G₁ x + G₂ x)) =
      (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G₁ x) +
      ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G₂ x := by
    rw [← intervalIntegral.integral_add i1 i2]
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    show _ = _
    rw [← mul_add]
    congr 1
    have ha : IntervalIntegrable (fun x : ℝ => unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G₁ x)
        volume xa xb := ((unitPhase_continuous.comp (by fun_prop)).mul h1).intervalIntegrable _ _
    have hb : IntervalIntegrable (fun x : ℝ => unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G₂ x)
        volume xa xb := ((unitPhase_continuous.comp (by fun_prop)).mul h2).intervalIntegrable _ _
    rw [← intervalIntegral.integral_add ha hb]
    exact intervalIntegral.integral_congr (fun x _ => by show _ = _; ring)
  rw [hsplit]
  calc _ = ‖((∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G₁ x) - v1) +
        ((∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G₂ x) - v2)‖ := by
        congr 1; ring
    _ ≤ _ := (norm_add_le _ _).trans (by linarith)

theorem rem_ev_smul (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 : ℝ) (G : ℝ → ℂ) (γ : ℂ)
    (e : RemEv c K j xa xb q0 q1 q2 G) : RemEv c K j xa xb q0 q1 q2 (fun x => γ * G x) := by
  intro δ hδ
  by_cases hγ : γ = 0
  · subst hγ
    refine ⟨0, ?_⟩
    simp only [zero_mul, mul_zero, intervalIntegral.integral_zero, sub_zero, norm_zero]
    exact hδ.le
  · have hγ' : 0 < ‖γ‖ := norm_pos_iff.2 hγ
    obtain ⟨v, hv⟩ := e (δ / ‖γ‖) (by positivity)
    refine ⟨γ * v, ?_⟩
    have : (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * (γ * G x)) =
        γ * ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x := by
      rw [← intervalIntegral.integral_const_mul]
      refine intervalIntegral.integral_congr (fun y _ => ?_)
      show _ = _
      have : (∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * (γ * G x)) =
          γ * ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x := by
        rw [← intervalIntegral.integral_const_mul]
        exact intervalIntegral.integral_congr (fun x _ => by show _ = _; ring)
      rw [this]; ring
    rw [this, ← mul_sub, norm_mul]
    calc ‖γ‖ * _ ≤ ‖γ‖ * (δ / ‖γ‖) := mul_le_mul_of_nonneg_left hv hγ'.le
      _ = δ := by field_simp

end ThreeTen
end DirichletDivisor
