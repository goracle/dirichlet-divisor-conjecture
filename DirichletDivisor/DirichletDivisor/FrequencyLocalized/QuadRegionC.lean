module

public import DirichletDivisor.FrequencyLocalized.QuadRegionA

@[expose] public section

set_option linter.style.whitespace false

/-!
# Region C (Gaussian peak region) (route (B), brick 10)

For `0 < p < 2βw`: `W_w(p) = G(p) - V(-p) - E(p) V(p - 2βw)`, with the two half-line values replaced by
finite windows `w'`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem edgePhase_norm (α β w : ℝ) : ‖edgePhase α β w‖ = 1 := by
  unfold edgePhase
  have e : 2 * (Real.pi : ℂ) * Complex.I * (((α * w - β * w ^ 2 : ℝ)) : ℂ) =
      ((2 * Real.pi * (α * w - β * w ^ 2) : ℝ) : ℂ) * Complex.I := by push_cast; ring
  rw [e, Complex.norm_exp_ofReal_mul_I]

theorem window_mid_decomp (p β w w' : ℝ) (hβ : 0 < β) (hw' : 0 ≤ w') (hp1 : -(2 * β * w') < p)
    (hp2 : p < 2 * β * w + 2 * β * w') :
    ‖(∫ x in (0 : ℝ)..w, quadPhase p β (x : ℂ)) - gaussFull p β +
        (∫ x in (0 : ℝ)..w', quadPhase (-p) β (x : ℂ)) +
        edgePhase p β w * ∫ x in (0 : ℝ)..w', quadPhase (p - 2 * β * w) β (x : ℂ)‖ ≤
      1 / (2 * β * w' + p) + 1 / (2 * β * w' + (2 * β * w - p)) := by
  have h1 := window_eq_halfline p β w hβ
  have h2 := halfLine_add_neg p β
  have e1 := quad_finite_interval_error (-p) β w' hβ (by linarith)
  have e2 := quad_finite_interval_error (p - 2 * β * w) β w' hβ (by linarith)
  have hX1 : 0 < 2 * β * w' - -p := by linarith
  have hX2 : 0 < 2 * β * w' - (p - 2 * β * w) := by linarith
  have b1 := (wc_le _ hX1)
  have b2 := (wc_le _ hX2)
  have hrw : (∫ x in (0 : ℝ)..w, quadPhase p β (x : ℂ)) - gaussFull p β +
      (∫ x in (0 : ℝ)..w', quadPhase (-p) β (x : ℂ)) +
      edgePhase p β w * ∫ x in (0 : ℝ)..w', quadPhase (p - 2 * β * w) β (x : ℂ) =
      ((∫ x in (0 : ℝ)..w', quadPhase (-p) β (x : ℂ)) - quadHalfLineValue (-p) β) +
      edgePhase p β w * ((∫ x in (0 : ℝ)..w', quadPhase (p - 2 * β * w) β (x : ℂ)) -
        quadHalfLineValue (p - 2 * β * w) β) := by
    rw [h1, ← h2]; ring
  rw [hrw]
  refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
  · refine e1.trans ?_
    have : 2 * β * w' - -p = 2 * β * w' + p := by ring
    rw [this]; rw [this] at b1; exact b1
  · rw [norm_mul, edgePhase_norm, one_mul]
    refine e2.trans ?_
    have : 2 * β * w' - (p - 2 * β * w) = 2 * β * w' + (2 * β * w - p) := by ring
    rw [this]; rw [this] at b2; exact b2

theorem window_cont (β w γ δ : ℝ) :
    Continuous fun y : ℝ => ∫ x in (0 : ℝ)..w, quadPhase (γ + δ * y) β (x : ℂ) := by
  refine intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' ?_ 0 w
  have : Continuous fun q : ℝ × ℝ => quadPhase (γ + δ * q.1) β (q.2 : ℂ) :=
    (by unfold quadPhase; fun_prop)
  exact this

theorem gaussFull_cont (β : ℝ) : Continuous fun q : ℝ => gaussFull q β := by
  unfold gaussFull; fun_prop

theorem gaussFull_airy (c η : ℝ) (j : ℕ) (α s β y : ℝ) :
    airyPhaseTerm c 0 η 0 j y * gaussFull (α + s * y) β =
      ((uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) : ℝ) : ℂ)) *
        airyPhaseTerm c (s ^ 2 / (4 * β)) (η + α * s / (2 * β)) (α ^ 2 / (4 * β)) j y) := by
  unfold airyPhaseTerm gaussFull
  have hβ : β = 0 ∨ β ≠ 0 := em _
  rcases hβ with h0 | h0
  · subst h0; simp
  · rw [show ∀ (u v w x : ℂ), u * v * (w * x) = x * (u * (v * w)) from fun u v w x => by ring]
    rw [← Complex.exp_add]
    congr 3
    push_cast
    field_simp
    ring

theorem int_decomp3 (T Wf Gf W1 Ef W2 : ℝ → ℂ) (a b : ℝ)
    (hT : Continuous T) (hW : Continuous Wf) (hG : Continuous Gf) (h1 : Continuous W1)
    (hE : Continuous Ef) (h2 : Continuous W2) :
    (∫ y in a..b, T y * Wf y) =
      (∫ y in a..b, T y * Gf y) - (∫ y in a..b, T y * W1 y) - (∫ y in a..b, T y * (Ef y * W2 y)) +
        ∫ y in a..b, T y * (Wf y - Gf y + W1 y + Ef y * W2 y) := by
  have iT : ∀ f : ℝ → ℂ, Continuous f → IntervalIntegrable (fun y => T y * f y) volume a b :=
    fun f hf => (hT.mul hf).intervalIntegrable _ _
  have iE : IntervalIntegrable (fun y => T y * (Ef y * W2 y)) volume a b :=
    iT (fun y => Ef y * W2 y) (hE.mul h2)
  have iH : IntervalIntegrable (fun y => T y * (Wf y - Gf y + W1 y + Ef y * W2 y)) volume a b :=
    iT (fun y => Wf y - Gf y + W1 y + Ef y * W2 y) (((hW.sub hG).add h1).add (hE.mul h2))
  have s1 := intervalIntegral.integral_sub (iT Gf hG) (iT W1 h1)
  have s2 := intervalIntegral.integral_sub ((iT Gf hG).sub (iT W1 h1)) iE
  have s3 := intervalIntegral.integral_add (((iT Gf hG).sub (iT W1 h1)).sub iE) iH
  have hc : (∫ y in a..b, T y * Wf y) = ∫ y in a..b,
      (((T y * Gf y - T y * W1 y) - T y * (Ef y * W2 y)) +
        T y * (Wf y - Gf y + W1 y + Ef y * W2 y)) :=
    intervalIntegral.integral_congr (fun y _ => by ring)
  rw [hc, s3, s2, s1]

/-- **Region C.**  On `[a,b]` with `0 < α+sa` and `α+sb < 2βw`, the weighted window integral is a Gaussian Airy
term minus two ray sweeps, up to the finite-window remainder `2B(b-a)/(2βw')`. -/
theorem regionC (c η : ℝ) (j : ℕ) (α s β w w' a b B εG εo : ℝ) (N : ℕ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w')
    (hp1 : 0 < α + s * a) (hp2 : α + s * b < 2 * β * w) (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (hB1 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hB2 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hG : AiryApprox c (s ^ 2 / (4 * β)) (η + α * s / (2 * β)) (α ^ 2 / (4 * β)) j a b εG)
    (hor1 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 η 0 (j + m) a' b' εo)
    (hor2 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) a' b' εo) :
    ∃ n1 n2 : ℕ,
      (1 ≤ n1 ∧ (3 / 2 : ℝ) ^ (n1 - 1) ≤ 1 + s * (b - a) / (α + s * a) ∧
        1 ≤ n2 ∧ (3 / 2 : ℝ) ^ (n2 - 1) ≤ 1 + s * (b - a) / (2 * β * w - (α + s * b))) ∧
      ∃ V : ℂ,
      ‖(∫ y in a..b, airyPhaseTerm c 0 η 0 j y *
          ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) - V‖ ≤
        Real.sqrt (Real.pi / (2 * Real.pi * β)) * εG +
        (B * (b - a) / (2 * β * w' + (α + s * a)) + n1 * (B / (s * 2 ^ N)) +
          n1 * (εo / (2 * Real.pi * (α + s * a)) *
            ∑ k ∈ Finset.range N, (s * (1 + max |a| |b|) / (α + s * a)) ^ k)) +
        (B * (b - a) / (2 * β * w' + (2 * β * w - (α + s * b))) + n2 * (B / (s * 2 ^ N)) +
          n2 * (εo / (2 * Real.pi * (2 * β * w - (α + s * b))) *
            ∑ k ∈ Finset.range N,
              (s * (1 + max |b| |a|) / (2 * β * w - (α + s * b))) ^ k)) +
        B * (b - a) * (2 / (2 * β * w')) := by
  have hℓ1 : 0 < α + s * a := hp1
  have hℓ2 : 0 < 2 * β * w - (α + s * b) := by linarith
  have hσ : s ≠ 0 := hs.ne'
  have hs' : |s| = s := abs_of_pos hs
  have hba : |b - a| = b - a := abs_of_nonneg (sub_nonneg.2 hab)
  have hab' : |a - b| = b - a := by rw [abs_sub_comm]; exact hba
  -- ray sweeps
  obtain ⟨n1, hn1, hnb1, V1, hV1⟩ := sweep_far_airy_clean c 0 η 0 j β w' (α + s * a) s a b B εo N
    hℓ1 hσ hβ hw'.le (by nlinarith) hB0 hεo hB1 hor1
  obtain ⟨n2, hn2, hnb2, V2, hV2⟩ := sweep_far_airy_clean c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j
    β w' (2 * β * w - (α + s * b)) (-s) b a B εo N hℓ2 (neg_ne_zero.2 hσ) hβ hw'.le (by nlinarith)
    hB0 hεo (by rw [Set.uIcc_comm]; exact hB2)
    (fun a' b' ha' hb' hle m hm => hor2 a' b' (by rwa [Set.uIcc_comm] at ha')
      (by rwa [Set.uIcc_comm] at hb') hle m hm)
  obtain ⟨vG, hvG⟩ := hG
  simp only [abs_neg, hs', hba, hab'] at hV1 hV2 hnb1 hnb2
  have hnb1' : (3 / 2 : ℝ) ^ (n1 - 1) ≤ 1 + s * (b - a) / (α + s * a) := by simpa [hs', hba] using hnb1
  have hnb2' : (3 / 2 : ℝ) ^ (n2 - 1) ≤ 1 + s * (b - a) / (2 * β * w - (α + s * b)) := by simpa [hs', hab'] using hnb2
  set Tf : ℝ → ℂ := airyPhaseTerm c 0 η 0 j with hTf
  have hTc : Continuous Tf := airyPhaseTerm_continuous c 0 η 0 j
  have hWc := window_cont β w α s
  have hGc : Continuous fun y : ℝ => gaussFull (α + s * y) β :=
    (gaussFull_cont β).comp (by fun_prop)
  have hW1c : Continuous fun y : ℝ => ∫ x in (0 : ℝ)..w', quadPhase (-(α + s * y)) β (x : ℂ) := by
    convert window_cont β w' (-α) (-s) using 4
    ring
  have hEc : Continuous fun y : ℝ => edgePhase (α + s * y) β w := by
    unfold edgePhase; fun_prop
  have hW2c : Continuous fun y : ℝ => ∫ x in (0 : ℝ)..w',
      quadPhase ((α + s * y) - 2 * β * w) β (x : ℂ) := by
    convert window_cont β w' (α - 2 * β * w) s using 4
    ring
  have hdec := int_decomp3 Tf (fun y => ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ))
    (fun y => gaussFull (α + s * y) β)
    (fun y => ∫ x in (0 : ℝ)..w', quadPhase (-(α + s * y)) β (x : ℂ))
    (fun y => edgePhase (α + s * y) β w)
    (fun y => ∫ x in (0 : ℝ)..w', quadPhase ((α + s * y) - 2 * β * w) β (x : ℂ)) a b
    hTc hWc hGc hW1c hEc hW2c
  -- the three pieces
  have hF1 : (∫ y in a..b, Tf y * gaussFull (α + s * y) β) =
      ((uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) : ℝ) : ℂ)) *
        ∫ y in a..b, airyPhaseTerm c (s ^ 2 / (4 * β)) (η + α * s / (2 * β)) (α ^ 2 / (4 * β)) j y) := by
    rw [← intervalIntegral.integral_const_mul]
    exact intervalIntegral.integral_congr (fun y _ => gaussFull_airy c η j α s β y)
  have hF2 : (∫ y in a..b, Tf y * ∫ x in (0 : ℝ)..w', quadPhase (-(α + s * y)) β (x : ℂ)) =
      ∫ y in a..b, airyPhaseTerm c 0 η 0 j y *
        ∫ x in (0 : ℝ)..w', quadPhase (-((α + s * a) + s * (y - a))) β (x : ℂ) := by
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    have : -((α + s * a) + s * (y - a)) = -(α + s * y) := by ring
    simp only [hTf, this]
  have hF3 : (∫ y in a..b, Tf y * (edgePhase (α + s * y) β w *
      ∫ x in (0 : ℝ)..w', quadPhase ((α + s * y) - 2 * β * w) β (x : ℂ))) =
      ∫ y in a..b, airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y *
        ∫ x in (0 : ℝ)..w', quadPhase (-((2 * β * w - (α + s * b)) + (-s) * (y - b))) β (x : ℂ) := by
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    have h1 := airyPhaseTerm_mul_edge c 0 η 0 j α s β w y
    have h2 : -((2 * β * w - (α + s * b)) + (-s) * (y - b)) = (α + s * y) - 2 * β * w := by ring
    simp only [hTf, h2]
    rw [← mul_assoc, h1]
  obtain ⟨V2', hV2'⟩ := approx_flip _ a b V2 _ hV2
  have hw'0 : 0 < 2 * β * w' := by positivity
  have hHb : ‖∫ y in a..b, Tf y * ((∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) -
      gaussFull (α + s * y) β + (∫ x in (0 : ℝ)..w', quadPhase (-(α + s * y)) β (x : ℂ)) +
      edgePhase (α + s * y) β w * ∫ x in (0 : ℝ)..w',
        quadPhase ((α + s * y) - 2 * β * w) β (x : ℂ))‖ ≤ B * (b - a) * (2 / (2 * β * w')) := by
    have := intervalIntegral.norm_integral_le_of_norm_le_const (a := a) (b := b)
      (f := fun y => Tf y * ((∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) -
        gaussFull (α + s * y) β + (∫ x in (0 : ℝ)..w', quadPhase (-(α + s * y)) β (x : ℂ)) +
        edgePhase (α + s * y) β w * ∫ x in (0 : ℝ)..w',
          quadPhase ((α + s * y) - 2 * β * w) β (x : ℂ)))
      (C := B * (2 / (2 * β * w'))) (fun y hy => ?_)
    · rw [abs_of_nonneg (sub_nonneg.2 hab)] at this
      linarith [this]
    · rw [Set.uIoc_of_le hab] at hy
      have hyc : y ∈ Set.uIcc a b := by rw [Set.uIcc_of_le hab]; exact ⟨hy.1.le, hy.2⟩
      have hpy1 : 0 < α + s * y := by nlinarith [hy.1]
      have hpy2 : α + s * y < 2 * β * w := by nlinarith [hy.2]
      have hm := window_mid_decomp (α + s * y) β w w' hβ hw'.le (by linarith) (by linarith)
      rw [norm_mul]
      refine mul_le_mul (hB1 y hyc) (hm.trans ?_) (norm_nonneg _) hB0
      have e1 : 1 / (2 * β * w' + (α + s * y)) ≤ 1 / (2 * β * w') :=
        one_div_le_one_div_of_le hw'0 (by linarith)
      have e2 : 1 / (2 * β * w' + (2 * β * w - (α + s * y))) ≤ 1 / (2 * β * w') :=
        one_div_le_one_div_of_le hw'0 (by linarith)
      have : 2 / (2 * β * w') = 1 / (2 * β * w') + 1 / (2 * β * w') := by ring
      linarith
  refine ⟨n1, n2, ⟨hn1, hnb1', hn2, hnb2'⟩, (uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) : ℝ) : ℂ)) * vG - V1 - V2', ?_⟩
  rw [hdec, hF1, hF2, hF3]
  have hg0 : ‖uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) : ℝ) : ℂ)‖ =
      Real.sqrt (Real.pi / (2 * Real.pi * β)) := by
    rw [norm_mul, uRot_norm, one_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)]
  set g0 := uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) : ℝ) : ℂ) with hg0def
  set IG := ∫ y in a..b, airyPhaseTerm c (s ^ 2 / (4 * β)) (η + α * s / (2 * β)) (α ^ 2 / (4 * β)) j y
  set I2 := ∫ y in a..b, airyPhaseTerm c 0 η 0 j y *
        ∫ x in (0 : ℝ)..w', quadPhase (-((α + s * a) + s * (y - a))) β (x : ℂ)
  set I3 := ∫ y in a..b, airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y *
        ∫ x in (0 : ℝ)..w', quadPhase (-((2 * β * w - (α + s * b)) + (-s) * (y - b))) β (x : ℂ)
  set IH := ∫ y in a..b, Tf y * ((∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) -
      gaussFull (α + s * y) β + (∫ x in (0 : ℝ)..w', quadPhase (-(α + s * y)) β (x : ℂ)) +
      edgePhase (α + s * y) β w * ∫ x in (0 : ℝ)..w',
        quadPhase ((α + s * y) - 2 * β * w) β (x : ℂ))
  have hsplit : g0 * IG - I2 - I3 + IH - (g0 * vG - V1 - V2') =
      g0 * (IG - vG) - (I2 - V1) - (I3 - V2') + IH := by ring
  rw [hsplit]
  have t1 : ‖g0 * (IG - vG)‖ ≤ Real.sqrt (Real.pi / (2 * Real.pi * β)) * εG := by
    rw [norm_mul, hg0]
    exact mul_le_mul_of_nonneg_left hvG (Real.sqrt_nonneg _)
  have h2 : ‖g0 * (IG - vG) - (I2 - V1) - (I3 - V2')‖ ≤
      ‖g0 * (IG - vG)‖ + ‖I2 - V1‖ + ‖I3 - V2'‖ :=
    (norm_sub_le _ _).trans (add_le_add (norm_sub_le _ _) le_rfl)
  have h1 := norm_add_le (g0 * (IG - vG) - (I2 - V1) - (I3 - V2')) IH
  linarith [t1, hV1, hV2', hHb, h1, h2]

end ThreeTen