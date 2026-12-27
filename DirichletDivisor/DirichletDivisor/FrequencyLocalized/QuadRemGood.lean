module

public import DirichletDivisor.FrequencyLocalized.QuadRemEv

@[expose] public section

set_option linter.style.whitespace false

/-!
# `GoodW`: weights evaluable against every phase and outer cubic on a window (WP4 assembly)

`GoodW xa xb G` : `G` is continuous and `RemEv` holds for every outer cubic `c`, range `K ≥ 0`,
degree `j`, and phase data `(q0,q1,q2)`.  Closed under congruence on the window, shifts by quadratic
phases (`G = -G' + γ e(a0+a1x+a2x²)`), and gluing of adjacent windows.
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

def GoodW (xa xb : ℝ) (G : ℝ → ℂ) : Prop :=
  Continuous G ∧ ∀ (c K : ℝ) (j : ℕ) (q0 q1 q2 : ℝ), 0 ≤ K → RemEv c K j xa xb q0 q1 q2 G

theorem rem_ev_congr (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 : ℝ) (G G' : ℝ → ℂ) (hxab : xa ≤ xb)
    (h : ∀ x : ℝ, xa ≤ x → x ≤ xb → G x = G' x) (e : RemEv c K j xa xb q0 q1 q2 G) :
    RemEv c K j xa xb q0 q1 q2 G' := by
  intro δ hδ
  obtain ⟨v, hv⟩ := e δ hδ
  refine ⟨v, ?_⟩
  have : ∀ y : ℝ, (∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) =
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G' x := fun y =>
    intervalIntegral.integral_congr (fun x hx => by
      rw [Set.uIcc_of_le hxab] at hx
      show _ = _
      rw [h x hx.1 hx.2])
  simp only [this] at hv
  exact hv

theorem rem_ev_phase (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 a0 a1 a2 : ℝ) (G : ℝ → ℂ)
    (e : RemEv c K j xa xb (q0 + a0) (q1 + a1) (q2 + a2) G) :
    RemEv c K j xa xb q0 q1 q2 (fun x => unitPhase (a0 + a1 * x + a2 * x ^ 2) * G x) := by
  intro δ hδ
  obtain ⟨v, hv⟩ := e δ hδ
  refine ⟨v, ?_⟩
  have : ∀ y : ℝ, (∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
      (unitPhase (a0 + a1 * x + a2 * x ^ 2) * G x)) =
      ∫ x in xa..xb, unitPhase (q0 + a0 + (q1 + a1) * x + (q2 + a2) * x ^ 2 + x * y) * G x := fun y =>
    intervalIntegral.integral_congr (fun x _ => by
      show _ = _
      rw [← mul_assoc, ← unitPhase_add]
      congr 2; ring)
  simp only [this]
  exact hv

/-- A quadratic unit-phase function with constant amplitude. -/
def QPhase (f : ℝ → ℂ) : Prop := ∃ (γ : ℂ) (a0 a1 a2 : ℝ), ∀ x, f x = γ * unitPhase (a0 + a1 * x + a2 * x ^ 2)

theorem QPhase.conj {f : ℝ → ℂ} (h : QPhase f) : QPhase (fun x => (starRingEnd ℂ) (f x)) := by
  obtain ⟨γ, a0, a1, a2, hf⟩ := h
  refine ⟨(starRingEnd ℂ) γ, -a0, -a1, -a2, fun x => ?_⟩
  show (starRingEnd ℂ) (f x) = _
  rw [hf, map_mul, ← unitPhase_neg_eq_conj]
  congr 2; ring

theorem QPhase.continuous {f : ℝ → ℂ} (h : QPhase f) : Continuous f := by
  obtain ⟨γ, a0, a1, a2, hf⟩ := h
  have : f = fun x => γ * unitPhase (a0 + a1 * x + a2 * x ^ 2) := funext hf
  rw [this]
  exact continuous_const.mul (unitPhase_continuous.comp (by fun_prop))

theorem goodW_of_poly (xa xb : ℝ) (G : ℝ → ℂ) (hG : Continuous G) (hxab : xa ≤ xb)
    (hP : ∀ ε : ℝ, 0 < ε → ∃ (N : ℕ) (cf : ℕ → ℂ), ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖G x - ∑ i ∈ range N, cf i * (x : ℂ) ^ i‖ ≤ ε) : GoodW xa xb G :=
  ⟨hG, fun c K j q0 q1 q2 hK => rem_ev_of_poly_any c K j xa xb q0 q1 q2 G hG hK hxab hP⟩

theorem goodW_qphase (xa xb : ℝ) (f : ℝ → ℂ) (hf : QPhase f) (hxab : xa ≤ xb) : GoodW xa xb f := by
  refine ⟨hf.continuous, fun c K j q0 q1 q2 hK => ?_⟩
  obtain ⟨γ, a0, a1, a2, hfe⟩ := hf
  have h1 : RemEv c K j xa xb (q0 + a0) (q1 + a1) (q2 + a2) (fun _ => γ) :=
    rem_ev_of_poly_any c K j xa xb _ _ _ _ continuous_const hK hxab (fun ε hε =>
      ⟨1, fun _ => γ, fun x _ _ => by simp [hε.le]⟩)
  have h2 := rem_ev_phase c K j xa xb q0 q1 q2 a0 a1 a2 _ h1
  exact rem_ev_congr c K j xa xb q0 q1 q2 _ _ hxab (fun x _ _ => by rw [hfe x]; ring) h2

theorem goodW_neg_add (xa xb : ℝ) (G G' f : ℝ → ℂ) (hxab : xa ≤ xb) (hG : Continuous G)
    (hG' : GoodW xa xb G') (hf : QPhase f) (h : ∀ x : ℝ, xa ≤ x → x ≤ xb → G x = -G' x + f x) :
    GoodW xa xb G := by
  refine ⟨hG, fun c K j q0 q1 q2 hK => ?_⟩
  have e1 := rem_ev_smul c K j xa xb q0 q1 q2 G' (-1) (hG'.2 c K j q0 q1 q2 hK)
  have e2 := (goodW_qphase xa xb f hf hxab).2 c K j q0 q1 q2 hK
  have e3 : RemEv c K j xa xb q0 q1 q2 (fun x => -1 * G' x + f x) :=
    rem_ev_add c K j xa xb q0 q1 q2 (fun x => -1 * G' x) f (continuous_const.mul hG'.1)
      hf.continuous hK e1 e2
  exact rem_ev_congr c K j xa xb q0 q1 q2 _ _ hxab (fun x hx1 hx2 => by
    rw [h x hx1 hx2]; ring) e3

theorem rem_ev_glue (c K : ℝ) (j : ℕ) (xa xb xc q0 q1 q2 : ℝ) (G : ℝ → ℂ) (hG : Continuous G)
    (hK : 0 ≤ K) (e1 : RemEv c K j xa xb q0 q1 q2 G) (e2 : RemEv c K j xb xc q0 q1 q2 G) :
    RemEv c K j xa xc q0 q1 q2 G := by
  intro δ hδ
  obtain ⟨v1, hv1⟩ := e1 (δ / 2) (by positivity)
  obtain ⟨v2, hv2⟩ := e2 (δ / 2) (by positivity)
  refine ⟨v1 + v2, ?_⟩
  have hairyc := airyPhaseTerm_continuous c 0 0 0 j
  have hint : ∀ a b : ℝ, IntervalIntegrable (fun y : ℝ => airyPhaseTerm c 0 0 0 j y *
      ∫ x in a..b, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) volume 0 K := fun a b =>
    (hairyc.mul (continuous_phase_window q0 q1 q2 a b G hG)).intervalIntegrable _ _
  have hsplit : (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xc, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) =
      (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) +
      ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xb..xc, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x := by
    rw [← intervalIntegral.integral_add (hint xa xb) (hint xb xc)]
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    show _ = _
    rw [← mul_add]
    congr 1
    have hc : Continuous fun x : ℝ => unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x :=
      (unitPhase_continuous.comp (by fun_prop)).mul hG
    exact (intervalIntegral.integral_add_adjacent_intervals (hc.intervalIntegrable _ _)
      (hc.intervalIntegrable _ _)).symm
  rw [hsplit]
  calc _ = ‖((∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) - v1) +
        ((∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xb..xc, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) - v2)‖ := by
        congr 1; ring
    _ ≤ _ := (norm_add_le _ _).trans (by linarith)

theorem goodW_glue (xa xb xc : ℝ) (G : ℝ → ℂ) (h1 : GoodW xa xb G) (h2 : GoodW xb xc G) :
    GoodW xa xc G :=
  ⟨h1.1, fun c K j q0 q1 q2 hK => rem_ev_glue c K j xa xb xc q0 q1 q2 G h1.1 hK
    (h1.2 c K j q0 q1 q2 hK) (h2.2 c K j q0 q1 q2 hK)⟩

end ThreeTen
end DirichletDivisor
