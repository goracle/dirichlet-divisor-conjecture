module

public import DirichletDivisor.FrequencyLocalized.QuadSweepValue
public import DirichletDivisor.FrequencyLocalized.QuadRegionAE
public import DirichletDivisor.FrequencyLocalized.QuadRegionC

@[expose] public section

set_option linter.style.whitespace false

/-!
# Region A with explicit value
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem regionA_value (c η : ℝ) (j : ℕ) (α s β w w' a b B εo : ℝ) (N : ℕ)
    (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) (ρf : ℝ → ℕ → ℝ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w')
    (hpb : α + s * b < 0) (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (hB1 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hB2 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hor1 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 η 0 (j + m) y) - ovf1 a' b' m‖ ≤ εo)
    (hor2 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) y) -
        ovf2 a' b' m‖ ≤ εo)
    (hrmf : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, ‖rayMoment β m0 k - rmf m0 k‖ ≤ ρf m0 k) :
    ‖(∫ y in a..b, lbTerm c η j α s β w y) -
      (-(sweepVal N (-(α + s * b)) (-s) b a ovf1 rmf) +
        sweepVal N (2 * β * w - (α + s * b)) (-s) b a ovf2 rmf)‖ ≤
      sweepErr B (b - a) (2 * β * w') (-(α + s * b)) s (max |b| |a|) εo N
        (sweepN (-(α + s * b)) (-s) b a) +
      sweepRhoErr N B εo (-(α + s * b)) (-s) b a ρf +
      (sweepErr B (b - a) (2 * β * w') (2 * β * w - (α + s * b)) s (max |b| |a|) εo N
        (sweepN (2 * β * w - (α + s * b)) (-s) b a) +
      sweepRhoErr N B εo (2 * β * w - (α + s * b)) (-s) b a ρf) +
      B * (b - a) * (2 / (2 * β * w')) := by
  have hℓ1 : 0 < -(α + s * b) := by linarith
  have hℓ2 : 0 < 2 * β * w - (α + s * b) := by nlinarith [mul_nonneg hβ.le hw]
  have hσ : s ≠ 0 := hs.ne'
  have hs' : |s| = s := abs_of_pos hs
  have hba : |b - a| = b - a := abs_of_nonneg (sub_nonneg.2 hab)
  have hab' : |a - b| = b - a := by rw [abs_sub_comm]; exact hba
  have hV1 := sweep_value c 0 η 0 j β w' (-(α + s * b)) (-s) b a B εo N ovf1 rmf ρf hεo hℓ1
    (neg_ne_zero.2 hσ) hβ hw'.le (by nlinarith) (by rw [Set.uIcc_comm]; exact hB1)
    (fun a' b' ha' hb' hle m hm => hor1 a' b' (by rwa [Set.uIcc_comm] at ha')
      (by rwa [Set.uIcc_comm] at hb') hle m hm) hrmf
  have hV2 := sweep_value c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j β w'
    (2 * β * w - (α + s * b)) (-s) b a B εo N ovf2 rmf ρf hεo hℓ2
    (neg_ne_zero.2 hσ) hβ hw'.le (by nlinarith) (by rw [Set.uIcc_comm]; exact hB2)
    (fun a' b' ha' hb' hle m hm => hor2 a' b' (by rwa [Set.uIcc_comm] at ha')
      (by rwa [Set.uIcc_comm] at hb') hle m hm) hrmf
  simp only [abs_neg, hs', hab'] at hV1 hV2
  generalize sweepVal N (-(α + s * b)) (-s) b a ovf1 rmf = X1 at hV1 ⊢
  generalize sweepVal N (2 * β * w - (α + s * b)) (-s) b a ovf2 rmf = X2 at hV2 ⊢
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
  have hV1' := approx_flip_value _ a b _ _ hV1
  have hV2' := approx_flip_value _ a b _ _ hV2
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
  have hfeq : (∫ y in a..b, lbTerm c η j α s β w y) =
      (∫ y in a..b, Tf y * ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) := rfl
  rw [hfeq, hdec, hF2, hF3, show -X1 + X2 = (-X1) - (-X2) by ring]
  set I1 := ∫ y in a..b, airyPhaseTerm c 0 η 0 j y *
        ∫ x in (0 : ℝ)..w', quadPhase (-(-(α + s * b) + (-s) * (y - b))) β (x : ℂ)
  set I2 := ∫ y in a..b, airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y *
        ∫ x in (0 : ℝ)..w', quadPhase (-((2 * β * w - (α + s * b)) + (-s) * (y - b))) β (x : ℂ)
  set IH := ∫ y in a..b, Tf y * ((∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) -
      (∫ x in (0 : ℝ)..w', quadPhase (α + s * y) β (x : ℂ)) +
      edgePhase (α + s * y) β w * ∫ x in (0 : ℝ)..w',
        quadPhase ((α + s * y) - 2 * β * w) β (x : ℂ))
  have hsplit : I1 - I2 + IH - ((-X1) - (-X2)) = (I1 - (-X1)) - (I2 - (-X2)) + IH := by ring
  rw [hsplit]
  have h2 : ‖(I1 - (-X1)) - (I2 - (-X2))‖ ≤ ‖I1 - (-X1)‖ + ‖I2 - (-X2)‖ := norm_sub_le _ _
  have h1 := norm_add_le ((I1 - (-X1)) - (I2 - (-X2))) IH
  unfold sweepErr at hV1' hV2' ⊢
  linarith [hV1', hV2', hHb, h1, h2]



theorem regionE_value (c η : ℝ) (j : ℕ) (α s β w w' a b B εo : ℝ) (N : ℕ)
    (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) (ρf : ℝ → ℕ → ℝ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w')
    (hpa : 2 * β * w < α + s * a) (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (hB1 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hB2 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hor1 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 η 0 (j + m) y) - ovf1 a' b' m‖ ≤ εo)
    (hor2 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) y) -
        ovf2 a' b' m‖ ≤ εo)
    (hrmf : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, ‖rayMoment β m0 k - rmf m0 k‖ ≤ ρf m0 k) :
    ‖(∫ y in a..b, lbTerm c η j α s β w y) -
      (sweepVal N (α + s * a - 2 * β * w) s a b ovf2 rmf - sweepVal N (α + s * a) s a b ovf1 rmf)‖ ≤
      sweepErr B (b - a) (2 * β * w') (α + s * a) s (max |a| |b|) εo N (sweepN (α + s * a) s a b) +
      sweepRhoErr N B εo (α + s * a) s a b ρf +
      (sweepErr B (b - a) (2 * β * w') (α + s * a - 2 * β * w) s (max |a| |b|) εo N
        (sweepN (α + s * a - 2 * β * w) s a b) +
      sweepRhoErr N B εo (α + s * a - 2 * β * w) s a b ρf) +
      B * (b - a) * (2 / (2 * β * w')) := by
  have hℓ2 : 0 < α + s * a - 2 * β * w := by linarith
  have hℓ1 : 0 < α + s * a := by nlinarith [mul_nonneg hβ.le hw]
  have hσ : s ≠ 0 := hs.ne'
  have hs' : |s| = s := abs_of_pos hs
  have hba : |b - a| = b - a := abs_of_nonneg (sub_nonneg.2 hab)
  have hdir : 0 ≤ s * (b - a) := by nlinarith
  have hV1 := sweep_value c 0 η 0 j β w' (α + s * a) s a b B εo N ovf1 rmf ρf hεo
    hℓ1 hσ hβ hw'.le hdir hB1 hor1 hrmf
  have hV2 := sweep_value c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j β w'
    (α + s * a - 2 * β * w) s a b B εo N ovf2 rmf ρf hεo hℓ2 hσ hβ hw'.le hdir hB2 hor2 hrmf
  simp only [hs', hba] at hV1 hV2
  generalize sweepVal N (α + s * a) s a b ovf1 rmf = X1 at hV1 ⊢
  generalize sweepVal N (α + s * a - 2 * β * w) s a b ovf2 rmf = X2 at hV2 ⊢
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
  have hsplit : I1 - I2 + IH - (X2 - X1) = (I1 - X2) - (I2 - X1) + IH := by ring
  rw [hsplit]
  have h2 : ‖(I1 - X2) - (I2 - X1)‖ ≤ ‖I1 - X2‖ + ‖I2 - X1‖ := norm_sub_le _ _
  have h1 := norm_add_le ((I1 - X2) - (I2 - X1)) IH
  unfold sweepErr at hV1 hV2 ⊢
  linarith [hV1, hV2, hHb, h1, h2]



theorem regionC_value (c η : ℝ) (j : ℕ) (α s β w w' a b B εG εo : ℝ) (N : ℕ) (vG : ℂ)
    (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) (ρf : ℝ → ℕ → ℝ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w')
    (hp1 : 0 < α + s * a) (hp2 : α + s * b < 2 * β * w) (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (hB1 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hB2 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hvG : ‖(∫ y in a..b, airyPhaseTerm c (s ^ 2 / (4 * β)) (η + α * s / (2 * β))
      (α ^ 2 / (4 * β)) j y) - vG‖ ≤ εG)
    (hor1 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 η 0 (j + m) y) - ovf1 a' b' m‖ ≤ εo)
    (hor2 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) y) -
        ovf2 a' b' m‖ ≤ εo)
    (hrmf : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, ‖rayMoment β m0 k - rmf m0 k‖ ≤ ρf m0 k) :
    ‖(∫ y in a..b, lbTerm c η j α s β w y) -
      ((uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) : ℝ) : ℂ)) * vG -
        sweepVal N (α + s * a) s a b ovf1 rmf +
        sweepVal N (2 * β * w - (α + s * b)) (-s) b a ovf2 rmf)‖ ≤
      Real.sqrt (Real.pi / (2 * Real.pi * β)) * εG +
      (sweepErr B (b - a) (2 * β * w') (α + s * a) s (max |a| |b|) εo N (sweepN (α + s * a) s a b) +
        sweepRhoErr N B εo (α + s * a) s a b ρf) +
      (sweepErr B (b - a) (2 * β * w') (2 * β * w - (α + s * b)) s (max |b| |a|) εo N
        (sweepN (2 * β * w - (α + s * b)) (-s) b a) +
        sweepRhoErr N B εo (2 * β * w - (α + s * b)) (-s) b a ρf) +
      B * (b - a) * (2 / (2 * β * w')) := by
  have hℓ1 : 0 < α + s * a := hp1
  have hℓ2 : 0 < 2 * β * w - (α + s * b) := by linarith
  have hσ : s ≠ 0 := hs.ne'
  have hs' : |s| = s := abs_of_pos hs
  have hba : |b - a| = b - a := abs_of_nonneg (sub_nonneg.2 hab)
  have hab' : |a - b| = b - a := by rw [abs_sub_comm]; exact hba
  have hV1 := sweep_value c 0 η 0 j β w' (α + s * a) s a b B εo N ovf1 rmf ρf hεo
    hℓ1 hσ hβ hw'.le (by nlinarith) hB1 hor1 hrmf
  have hV2 := sweep_value c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j β w'
    (2 * β * w - (α + s * b)) (-s) b a B εo N ovf2 rmf ρf hεo hℓ2
    (neg_ne_zero.2 hσ) hβ hw'.le (by nlinarith) (by rw [Set.uIcc_comm]; exact hB2)
    (fun a' b' ha' hb' hle m hm => hor2 a' b' (by rwa [Set.uIcc_comm] at ha')
      (by rwa [Set.uIcc_comm] at hb') hle m hm) hrmf
  simp only [abs_neg, hs', hab', hba] at hV1 hV2
  generalize sweepVal N (α + s * a) s a b ovf1 rmf = X1 at hV1 ⊢
  generalize sweepVal N (2 * β * w - (α + s * b)) (-s) b a ovf2 rmf = X2 at hV2 ⊢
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
  have hV2' := approx_flip_value _ a b _ _ hV2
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
  have hfeq : (∫ y in a..b, lbTerm c η j α s β w y) =
      (∫ y in a..b, Tf y * ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) := rfl
  rw [hfeq, hdec, hF1, hF2, hF3, show (uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) : ℝ) : ℂ)) * vG - X1 + X2 = (uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) : ℝ) : ℂ)) * vG - X1 - (-X2) by ring]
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
  have hsplit : g0 * IG - I2 - I3 + IH - (g0 * vG - X1 - (-X2)) =
      g0 * (IG - vG) - (I2 - X1) - (I3 - (-X2)) + IH := by ring
  rw [hsplit]
  have t1 : ‖g0 * (IG - vG)‖ ≤ Real.sqrt (Real.pi / (2 * Real.pi * β)) * εG := by
    rw [norm_mul, hg0]
    exact mul_le_mul_of_nonneg_left hvG (Real.sqrt_nonneg _)
  have h2 : ‖g0 * (IG - vG) - (I2 - X1) - (I3 - (-X2))‖ ≤
      ‖g0 * (IG - vG)‖ + ‖I2 - X1‖ + ‖I3 - (-X2)‖ :=
    (norm_sub_le _ _).trans (add_le_add (norm_sub_le _ _) le_rfl)
  have h1 := norm_add_le (g0 * (IG - vG) - (I2 - X1) - (I3 - (-X2))) IH
  linarith [t1, hV1, hV2', hHb, h1, h2]


end ThreeTen
end DirichletDivisor
