module

public import DirichletDivisor.FrequencyLocalized.QuadLargeBetaHP

@[expose] public section

set_option linter.style.whitespace false

/-!
# Regions A and E without a finite-window error term (route (B), brick 12)

For `p < 2βw'` we have `W_w(p) = W_{w'}(p) - E(p) W_{w'}(p - 2βw) + O(1/w')`, so the left and right
regions are two ray sweeps each with an *auxiliary* window `w'` (free), and the original window `w`
enters only through the edge phase.  No `1/(2βw)` term survives.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem window_far_decomp (p β w w' : ℝ) (hβ : 0 < β) (hp : p < 2 * β * w')
    (hp2 : p - 2 * β * w < 2 * β * w') :
    ‖(∫ x in (0 : ℝ)..w, quadPhase p β (x : ℂ)) - (∫ x in (0 : ℝ)..w', quadPhase p β (x : ℂ)) +
        edgePhase p β w * ∫ x in (0 : ℝ)..w', quadPhase (p - 2 * β * w) β (x : ℂ)‖ ≤
      1 / (2 * β * w' - p) + 1 / (2 * β * w' - (p - 2 * β * w)) := by
  have h1 := window_eq_halfline p β w hβ
  have e1 := quad_finite_interval_error p β w' hβ hp
  have e2 := quad_finite_interval_error (p - 2 * β * w) β w' hβ hp2
  have b1 := wc_le _ (by linarith : 0 < 2 * β * w' - p)
  have b2 := wc_le _ (by linarith : 0 < 2 * β * w' - (p - 2 * β * w))
  have hrw : (∫ x in (0 : ℝ)..w, quadPhase p β (x : ℂ)) - (∫ x in (0 : ℝ)..w', quadPhase p β (x : ℂ)) +
      edgePhase p β w * ∫ x in (0 : ℝ)..w', quadPhase (p - 2 * β * w) β (x : ℂ) =
      (quadHalfLineValue p β - ∫ x in (0 : ℝ)..w', quadPhase p β (x : ℂ)) -
      edgePhase p β w * (quadHalfLineValue (p - 2 * β * w) β -
        ∫ x in (0 : ℝ)..w', quadPhase (p - 2 * β * w) β (x : ℂ)) := by
    rw [h1]; ring
  rw [hrw]
  refine (norm_sub_le _ _).trans (add_le_add ?_ ?_)
  · rw [norm_sub_rev]; exact e1.trans b1
  · rw [norm_mul, edgePhase_norm, one_mul, norm_sub_rev]; exact e2.trans b2

theorem edgePhase_mul_reflect (p β w : ℝ) :
    edgePhase p β w * edgePhase (2 * β * w - p) β w = 1 := by
  unfold edgePhase
  rw [← Complex.exp_add]
  have : 2 * (Real.pi : ℂ) * Complex.I * (((p * w - β * w ^ 2 : ℝ)) : ℂ) +
      2 * (Real.pi : ℂ) * Complex.I * ((((2 * β * w - p) * w - β * w ^ 2 : ℝ)) : ℂ) = 0 := by
    push_cast; ring
  rw [this, Complex.exp_zero]

theorem int_decomp2 (T Wf W1 Ef W2 : ℝ → ℂ) (a b : ℝ)
    (hT : Continuous T) (hW : Continuous Wf) (h1 : Continuous W1)
    (hE : Continuous Ef) (h2 : Continuous W2) :
    (∫ y in a..b, T y * Wf y) =
      (∫ y in a..b, T y * W1 y) - (∫ y in a..b, T y * (Ef y * W2 y)) +
        ∫ y in a..b, T y * (Wf y - W1 y + Ef y * W2 y) := by
  have iT : ∀ f : ℝ → ℂ, Continuous f → IntervalIntegrable (fun y => T y * f y) volume a b :=
    fun f hf => (hT.mul hf).intervalIntegrable _ _
  have iE : IntervalIntegrable (fun y => T y * (Ef y * W2 y)) volume a b :=
    iT (fun y => Ef y * W2 y) (hE.mul h2)
  have iH : IntervalIntegrable (fun y => T y * (Wf y - W1 y + Ef y * W2 y)) volume a b :=
    iT (fun y => Wf y - W1 y + Ef y * W2 y) ((hW.sub h1).add (hE.mul h2))
  have s2 := intervalIntegral.integral_sub (iT W1 h1) iE
  have s3 := intervalIntegral.integral_add ((iT W1 h1).sub iE) iH
  have hc : (∫ y in a..b, T y * Wf y) = ∫ y in a..b,
      ((T y * W1 y - T y * (Ef y * W2 y)) + T y * (Wf y - W1 y + Ef y * W2 y)) :=
    intervalIntegral.integral_congr (fun y _ => by ring)
  rw [hc, s3, s2]

/-- **Region A (left), no finite-window term.** -/
theorem regionA2 (c η : ℝ) (j : ℕ) (α s β w w' a b B εo : ℝ) (N : ℕ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w')
    (hpb : α + s * b < 0) (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (hB1 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hB2 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hor1 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 η 0 (j + m) a' b' εo)
    (hor2 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) a' b' εo) :
    ∃ n1 n2 : ℕ,
      (1 ≤ n1 ∧ (3 / 2 : ℝ) ^ (n1 - 1) ≤ 1 + s * (b - a) / (-(α + s * b)) ∧
        1 ≤ n2 ∧ (3 / 2 : ℝ) ^ (n2 - 1) ≤ 1 + s * (b - a) / (2 * β * w - (α + s * b))) ∧
      ∃ V : ℂ, ‖(∫ y in a..b, lbTerm c η j α s β w y) - V‖ ≤
        sweepErr B (b - a) (2 * β * w') (-(α + s * b)) s (max |b| |a|) εo N n1 +
        sweepErr B (b - a) (2 * β * w') (2 * β * w - (α + s * b)) s (max |b| |a|) εo N n2 +
        B * (b - a) * (2 / (2 * β * w')) := by
  have hℓ1 : 0 < -(α + s * b) := by linarith
  have hℓ2 : 0 < 2 * β * w - (α + s * b) := by nlinarith [mul_nonneg hβ.le hw]
  have hσ : s ≠ 0 := hs.ne'
  have hs' : |s| = s := abs_of_pos hs
  have hba : |b - a| = b - a := abs_of_nonneg (sub_nonneg.2 hab)
  have hab' : |a - b| = b - a := by rw [abs_sub_comm]; exact hba
  obtain ⟨n1, hn1, hnb1, V1, hV1⟩ := sweep_far_airy_clean c 0 η 0 j β w' (-(α + s * b)) (-s) b a B εo N
    hℓ1 (neg_ne_zero.2 hσ) hβ hw'.le (by nlinarith) hB0 hεo (by rw [Set.uIcc_comm]; exact hB1)
    (fun a' b' ha' hb' hle m hm => hor1 a' b' (by rwa [Set.uIcc_comm] at ha')
      (by rwa [Set.uIcc_comm] at hb') hle m hm)
  obtain ⟨n2, hn2, hnb2, V2, hV2⟩ := sweep_far_airy_clean c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j
    β w' (2 * β * w - (α + s * b)) (-s) b a B εo N hℓ2 (neg_ne_zero.2 hσ) hβ hw'.le (by nlinarith)
    hB0 hεo (by rw [Set.uIcc_comm]; exact hB2)
    (fun a' b' ha' hb' hle m hm => hor2 a' b' (by rwa [Set.uIcc_comm] at ha')
      (by rwa [Set.uIcc_comm] at hb') hle m hm)
  simp only [abs_neg, hs', hba, hab'] at hV1 hV2 hnb1 hnb2
  have hnb1' : (3 / 2 : ℝ) ^ (n1 - 1) ≤ 1 + s * (b - a) / (-(α + s * b)) := by simpa [hs', hba] using hnb1
  have hnb2' : (3 / 2 : ℝ) ^ (n2 - 1) ≤ 1 + s * (b - a) / (2 * β * w - (α + s * b)) := by
    simpa [hs', hab'] using hnb2
  set Tf : ℝ → ℂ := airyPhaseTerm c 0 η 0 j with hTf
  have hTc : Continuous Tf := airyPhaseTerm_continuous c 0 η 0 j
  have hWc := window_cont β w α s
  have hW1c := window_cont β w' α s
  have hEc : Continuous fun y : ℝ => edgePhase (α + s * y) β w := by
    unfold edgePhase; fun_prop
  have hW2c : Continuous fun y : ℝ => ∫ x in (0 : ℝ)..w',
      quadPhase ((α + s * y) - 2 * β * w) β (x : ℂ) := by
    convert window_cont β w' (α - 2 * β * w) s using 4
    ring
  have hdec := int_decomp2 Tf (fun y => ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ))
    (fun y => ∫ x in (0 : ℝ)..w', quadPhase (α + s * y) β (x : ℂ))
    (fun y => edgePhase (α + s * y) β w)
    (fun y => ∫ x in (0 : ℝ)..w', quadPhase ((α + s * y) - 2 * β * w) β (x : ℂ)) a b
    hTc hWc hW1c hEc hW2c
  have hF2 : (∫ y in a..b, Tf y * ∫ x in (0 : ℝ)..w', quadPhase (α + s * y) β (x : ℂ)) =
      ∫ y in a..b, airyPhaseTerm c 0 η 0 j y *
        ∫ x in (0 : ℝ)..w', quadPhase (-(-(α + s * b) + (-s) * (y - b))) β (x : ℂ) := by
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    have : -(-(α + s * b) + (-s) * (y - b)) = α + s * y := by ring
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
  obtain ⟨V1', hV1'⟩ := approx_flip _ a b V1 _ hV1
  obtain ⟨V2', hV2'⟩ := approx_flip _ a b V2 _ hV2
  have hw'0 : 0 < 2 * β * w' := by positivity
  have hHb : ‖∫ y in a..b, Tf y * ((∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) -
      (∫ x in (0 : ℝ)..w', quadPhase (α + s * y) β (x : ℂ)) +
      edgePhase (α + s * y) β w * ∫ x in (0 : ℝ)..w',
        quadPhase ((α + s * y) - 2 * β * w) β (x : ℂ))‖ ≤ B * (b - a) * (2 / (2 * β * w')) := by
    have := intervalIntegral.norm_integral_le_of_norm_le_const (a := a) (b := b)
      (f := fun y => Tf y * ((∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) -
        (∫ x in (0 : ℝ)..w', quadPhase (α + s * y) β (x : ℂ)) +
        edgePhase (α + s * y) β w * ∫ x in (0 : ℝ)..w',
          quadPhase ((α + s * y) - 2 * β * w) β (x : ℂ)))
      (C := B * (2 / (2 * β * w'))) (fun y hy => ?_)
    · rw [abs_of_nonneg (sub_nonneg.2 hab)] at this
      linarith [this]
    · rw [Set.uIoc_of_le hab] at hy
      have hyc : y ∈ Set.uIcc a b := by rw [Set.uIcc_of_le hab]; exact ⟨hy.1.le, hy.2⟩
      have hpy : α + s * y < 0 := by nlinarith [hy.2]
      have hm := window_far_decomp (α + s * y) β w w' hβ (by nlinarith [mul_nonneg hβ.le hw'.le])
        (by nlinarith [mul_nonneg hβ.le hw'.le, mul_nonneg hβ.le hw])
      rw [norm_mul]
      refine mul_le_mul (hB1 y hyc) (hm.trans ?_) (norm_nonneg _) hB0
      have e1 : 1 / (2 * β * w' - (α + s * y)) ≤ 1 / (2 * β * w') :=
        one_div_le_one_div_of_le hw'0 (by linarith)
      have e2 : 1 / (2 * β * w' - ((α + s * y) - 2 * β * w)) ≤ 1 / (2 * β * w') :=
        one_div_le_one_div_of_le hw'0 (by nlinarith [mul_nonneg hβ.le hw])
      have : 2 / (2 * β * w') = 1 / (2 * β * w') + 1 / (2 * β * w') := by ring
      linarith
  refine ⟨n1, n2, ⟨hn1, hnb1', hn2, hnb2'⟩, V1' - V2', ?_⟩
  have hfeq : (∫ y in a..b, lbTerm c η j α s β w y) =
      (∫ y in a..b, Tf y * ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) := rfl
  rw [hfeq, hdec, hF2, hF3]
  set I1 := ∫ y in a..b, airyPhaseTerm c 0 η 0 j y *
        ∫ x in (0 : ℝ)..w', quadPhase (-(-(α + s * b) + (-s) * (y - b))) β (x : ℂ)
  set I2 := ∫ y in a..b, airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y *
        ∫ x in (0 : ℝ)..w', quadPhase (-((2 * β * w - (α + s * b)) + (-s) * (y - b))) β (x : ℂ)
  set IH := ∫ y in a..b, Tf y * ((∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) -
      (∫ x in (0 : ℝ)..w', quadPhase (α + s * y) β (x : ℂ)) +
      edgePhase (α + s * y) β w * ∫ x in (0 : ℝ)..w',
        quadPhase ((α + s * y) - 2 * β * w) β (x : ℂ))
  have hsplit : I1 - I2 + IH - (V1' - V2') = (I1 - V1') - (I2 - V2') + IH := by ring
  rw [hsplit]
  have h2 : ‖(I1 - V1') - (I2 - V2')‖ ≤ ‖I1 - V1'‖ + ‖I2 - V2'‖ := norm_sub_le _ _
  have h1 := norm_add_le ((I1 - V1') - (I2 - V2')) IH
  unfold sweepErr
  linarith [hV1', hV2', hHb, h1, h2]

theorem int_decomp_E (T Wf W1 Ef W2 : ℝ → ℂ) (a b : ℝ)
    (hT : Continuous T) (hW : Continuous Wf) (h2 : Continuous W2)
    (hE : Continuous Ef) (h1 : Continuous W1) :
    (∫ y in a..b, T y * Wf y) =
      (∫ y in a..b, T y * (Ef y * W1 y)) - (∫ y in a..b, T y * W2 y) +
        ∫ y in a..b, T y * (Wf y - Ef y * W1 y + W2 y) := by
  have iT : ∀ f : ℝ → ℂ, Continuous f → IntervalIntegrable (fun y => T y * f y) volume a b :=
    fun f hf => (hT.mul hf).intervalIntegrable _ _
  have iE : IntervalIntegrable (fun y => T y * (Ef y * W1 y)) volume a b :=
    iT (fun y => Ef y * W1 y) (hE.mul h1)
  have iH : IntervalIntegrable (fun y => T y * (Wf y - Ef y * W1 y + W2 y)) volume a b :=
    iT (fun y => Wf y - Ef y * W1 y + W2 y) ((hW.sub (hE.mul h1)).add h2)
  have s2 := intervalIntegral.integral_sub iE (iT W2 h2)
  have s3 := intervalIntegral.integral_add (iE.sub (iT W2 h2)) iH
  have hc : (∫ y in a..b, T y * Wf y) = ∫ y in a..b,
      ((T y * (Ef y * W1 y) - T y * W2 y) + T y * (Wf y - Ef y * W1 y + W2 y)) :=
    intervalIntegral.integral_congr (fun y _ => by ring)
  rw [hc, s3, s2]

/-- **Region E (right), no finite-window term.** -/
theorem regionE2 (c η : ℝ) (j : ℕ) (α s β w w' a b B εo : ℝ) (N : ℕ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w')
    (hpa : 2 * β * w < α + s * a) (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (hB1 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hB2 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hor1 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 η 0 (j + m) a' b' εo)
    (hor2 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) a' b' εo) :
    ∃ n1 n2 : ℕ,
      (1 ≤ n1 ∧ (3 / 2 : ℝ) ^ (n1 - 1) ≤ 1 + s * (b - a) / (α + s * a) ∧
        1 ≤ n2 ∧ (3 / 2 : ℝ) ^ (n2 - 1) ≤ 1 + s * (b - a) / (α + s * a - 2 * β * w)) ∧
      ∃ V : ℂ, ‖(∫ y in a..b, lbTerm c η j α s β w y) - V‖ ≤
        sweepErr B (b - a) (2 * β * w') (α + s * a) s (max |a| |b|) εo N n1 +
        sweepErr B (b - a) (2 * β * w') (α + s * a - 2 * β * w) s (max |a| |b|) εo N n2 +
        B * (b - a) * (2 / (2 * β * w')) := by
  have hℓ2 : 0 < α + s * a - 2 * β * w := by linarith
  have hℓ1 : 0 < α + s * a := by nlinarith [mul_nonneg hβ.le hw]
  have hσ : s ≠ 0 := hs.ne'
  have hs' : |s| = s := abs_of_pos hs
  have hba : |b - a| = b - a := abs_of_nonneg (sub_nonneg.2 hab)
  have hdir : 0 ≤ s * (b - a) := by nlinarith
  obtain ⟨n1, hn1, hnb1, V1, hV1⟩ := sweep_far_airy_clean c 0 η 0 j β w' (α + s * a) s a b B εo N
    hℓ1 hσ hβ hw'.le hdir hB0 hεo hB1 hor1
  obtain ⟨n2, hn2, hnb2, V2, hV2⟩ := sweep_far_airy_clean c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j
    β w' (α + s * a - 2 * β * w) s a b B εo N hℓ2 hσ hβ hw'.le hdir hB0 hεo hB2 hor2
  simp only [hs', hba] at hV1 hV2 hnb1 hnb2
  set Tf : ℝ → ℂ := airyPhaseTerm c 0 η 0 j with hTf
  have hTc : Continuous Tf := airyPhaseTerm_continuous c 0 η 0 j
  have hWc := window_cont β w α s
  have hEc : Continuous fun y : ℝ => edgePhase (α + s * y) β w := by
    unfold edgePhase; fun_prop
  have hW1c : Continuous fun y : ℝ => ∫ x in (0 : ℝ)..w', quadPhase (2 * β * w - (α + s * y)) β (x : ℂ) := by
    convert window_cont β w' (2 * β * w - α) (-s) using 4
    ring
  have hW2c : Continuous fun y : ℝ => ∫ x in (0 : ℝ)..w', quadPhase (-(α + s * y)) β (x : ℂ) := by
    convert window_cont β w' (-α) (-s) using 4
    ring
  have hdec := int_decomp_E Tf (fun y => ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ))
    (fun y => ∫ x in (0 : ℝ)..w', quadPhase (2 * β * w - (α + s * y)) β (x : ℂ))
    (fun y => edgePhase (α + s * y) β w)
    (fun y => ∫ x in (0 : ℝ)..w', quadPhase (-(α + s * y)) β (x : ℂ)) a b
    hTc hWc hW2c hEc hW1c
  have hF1 : (∫ y in a..b, Tf y * (edgePhase (α + s * y) β w *
      ∫ x in (0 : ℝ)..w', quadPhase (2 * β * w - (α + s * y)) β (x : ℂ))) =
      ∫ y in a..b, airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y *
        ∫ x in (0 : ℝ)..w', quadPhase (-((α + s * a - 2 * β * w) + s * (y - a))) β (x : ℂ) := by
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    have h1 := airyPhaseTerm_mul_edge c 0 η 0 j α s β w y
    have h2 : -((α + s * a - 2 * β * w) + s * (y - a)) = 2 * β * w - (α + s * y) := by ring
    simp only [hTf, h2]
    rw [← mul_assoc, h1]
  have hF2 : (∫ y in a..b, Tf y * ∫ x in (0 : ℝ)..w', quadPhase (-(α + s * y)) β (x : ℂ)) =
      ∫ y in a..b, airyPhaseTerm c 0 η 0 j y *
        ∫ x in (0 : ℝ)..w', quadPhase (-((α + s * a) + s * (y - a))) β (x : ℂ) := by
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    have : -((α + s * a) + s * (y - a)) = -(α + s * y) := by ring
    simp only [hTf, this]
  have hw'0 : 0 < 2 * β * w' := by positivity
  have hHb : ‖∫ y in a..b, Tf y * ((∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) -
      edgePhase (α + s * y) β w * (∫ x in (0 : ℝ)..w', quadPhase (2 * β * w - (α + s * y)) β (x : ℂ)) +
      ∫ x in (0 : ℝ)..w', quadPhase (-(α + s * y)) β (x : ℂ))‖ ≤ B * (b - a) * (2 / (2 * β * w')) := by
    have := intervalIntegral.norm_integral_le_of_norm_le_const (a := a) (b := b)
      (f := fun y => Tf y * ((∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) -
        edgePhase (α + s * y) β w * (∫ x in (0 : ℝ)..w', quadPhase (2 * β * w - (α + s * y)) β (x : ℂ)) +
        ∫ x in (0 : ℝ)..w', quadPhase (-(α + s * y)) β (x : ℂ)))
      (C := B * (2 / (2 * β * w'))) (fun y hy => ?_)
    · rw [abs_of_nonneg (sub_nonneg.2 hab)] at this
      linarith [this]
    · rw [Set.uIoc_of_le hab] at hy
      have hyc : y ∈ Set.uIcc a b := by rw [Set.uIcc_of_le hab]; exact ⟨hy.1.le, hy.2⟩
      have hpy : 2 * β * w < α + s * y := by nlinarith [hy.1]
      set p := α + s * y with hp
      have hm := window_far_decomp (2 * β * w - p) β w w' hβ
        (by nlinarith [mul_nonneg hβ.le hw'.le]) (by nlinarith [mul_nonneg hβ.le hw'.le, mul_nonneg hβ.le hw])
      have hrefl := window_reflect p β w
      have hee := edgePhase_mul_reflect p β w
      have hcalc : (∫ x in (0 : ℝ)..w, quadPhase p β (x : ℂ)) -
          edgePhase p β w * (∫ x in (0 : ℝ)..w', quadPhase (2 * β * w - p) β (x : ℂ)) +
          ∫ x in (0 : ℝ)..w', quadPhase (-p) β (x : ℂ) =
          edgePhase p β w * ((∫ x in (0 : ℝ)..w, quadPhase (2 * β * w - p) β (x : ℂ)) -
            (∫ x in (0 : ℝ)..w', quadPhase (2 * β * w - p) β (x : ℂ)) +
            edgePhase (2 * β * w - p) β w *
              ∫ x in (0 : ℝ)..w', quadPhase ((2 * β * w - p) - 2 * β * w) β (x : ℂ)) := by
        have h3 : (2 * β * w - p) - 2 * β * w = -p := by ring
        rw [h3, mul_add, mul_sub, ← hrefl, ← mul_assoc, hee, one_mul]
      rw [norm_mul, hcalc, norm_mul, edgePhase_norm, one_mul]
      refine mul_le_mul (hB1 y hyc) (hm.trans ?_) (norm_nonneg _) hB0
      have e1 : 1 / (2 * β * w' - (2 * β * w - p)) ≤ 1 / (2 * β * w') :=
        one_div_le_one_div_of_le hw'0 (by nlinarith [mul_nonneg hβ.le hw])
      have e2 : 1 / (2 * β * w' - ((2 * β * w - p) - 2 * β * w)) ≤ 1 / (2 * β * w') :=
        one_div_le_one_div_of_le hw'0 (by nlinarith [mul_nonneg hβ.le hw])
      have : 2 / (2 * β * w') = 1 / (2 * β * w') + 1 / (2 * β * w') := by ring
      linarith
  refine ⟨n1, n2, ⟨hn1, hnb1, hn2, hnb2⟩, V2 - V1, ?_⟩
  have hfeq : (∫ y in a..b, lbTerm c η j α s β w y) =
      (∫ y in a..b, Tf y * ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) := rfl
  rw [hfeq, hdec, hF1, hF2]
  set I1 := ∫ y in a..b, airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y *
        ∫ x in (0 : ℝ)..w', quadPhase (-((α + s * a - 2 * β * w) + s * (y - a))) β (x : ℂ)
  set I2 := ∫ y in a..b, airyPhaseTerm c 0 η 0 j y *
        ∫ x in (0 : ℝ)..w', quadPhase (-((α + s * a) + s * (y - a))) β (x : ℂ)
  set IH := ∫ y in a..b, Tf y * ((∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) -
      edgePhase (α + s * y) β w * (∫ x in (0 : ℝ)..w', quadPhase (2 * β * w - (α + s * y)) β (x : ℂ)) +
      ∫ x in (0 : ℝ)..w', quadPhase (-(α + s * y)) β (x : ℂ))
  have hsplit : I1 - I2 + IH - (V2 - V1) = (I1 - V2) - (I2 - V1) + IH := by ring
  rw [hsplit]
  have h2 : ‖(I1 - V2) - (I2 - V1)‖ ≤ ‖I1 - V2‖ + ‖I2 - V1‖ := norm_sub_le _ _
  have h1 := norm_add_le ((I1 - V2) - (I2 - V1)) IH
  unfold sweepErr
  linarith [hV1, hV2, hHb, h1, h2]

end ThreeTen
end DirichletDivisor
