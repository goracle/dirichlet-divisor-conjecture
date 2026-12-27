module

public import DirichletDivisor.FrequencyLocalized.QuadRegionValue
public import DirichletDivisor.FrequencyLocalized.QuadLargeBetaFinal

@[expose] public section

set_option linter.style.whitespace false

/-!
# Large-β lead: explicit assembly over the partition `0 ≤ q1 ≤ q2 ≤ q3 ≤ q4 ≤ K`
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem add_val (f : ℝ → ℂ) (hf : Continuous f) (p q r : ℝ) (V1 V2 : ℂ) (δ1 δ2 : ℝ)
    (h1 : ‖(∫ y in p..q, f y) - V1‖ ≤ δ1) (h2 : ‖(∫ y in q..r, f y) - V2‖ ≤ δ2) :
    ‖(∫ y in p..r, f y) - (V1 + V2)‖ ≤ δ1 + δ2 := by
  rw [← intervalIntegral.integral_add_adjacent_intervals (hf.intervalIntegrable p q)
    (hf.intervalIntegrable q r)]
  calc ‖(∫ y in p..q, f y) + (∫ y in q..r, f y) - (V1 + V2)‖
      = ‖((∫ y in p..q, f y) - V1) + ((∫ y in q..r, f y) - V2)‖ := by congr 1; ring
    _ ≤ _ := (norm_add_le _ _).trans (add_le_add h1 h2)

theorem central_val (c η : ℝ) (j : ℕ) (α s β w a b B : ℝ)
    (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w)
    (hB : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B) :
    ‖(∫ y in a..b, lbTerm c η j α s β w y) - 0‖ ≤ B * (b - a) * (4 / Real.sqrt β) := by
  rw [sub_zero]
  have := intervalIntegral.norm_integral_le_of_norm_le_const (a := a) (b := b)
    (f := fun y => airyPhaseTerm c 0 η 0 j y * ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ))
    (C := B * (4 / Real.sqrt β)) (fun y hy => ?_)
  · rw [abs_of_nonneg (sub_nonneg.2 hab)] at this
    have h' : (∫ y in a..b, lbTerm c η j α s β w y) = ∫ y in a..b,
        airyPhaseTerm c 0 η 0 j y * ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ) := rfl
    rw [h']; linarith [this]
  · rw [Set.uIoc_of_le hab] at hy
    have hyc : y ∈ Set.uIcc a b := by
      rw [Set.uIcc_of_le hab]; exact ⟨hy.1.le, hy.2⟩
    rw [norm_mul]
    exact mul_le_mul (hB y hyc) (quad_uniform_le _ β w hβ hw) (norm_nonneg _)
      ((norm_nonneg _).trans (hB y hyc))

noncomputable def valA (N : ℕ) (α s β w a b : ℝ) (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) : ℂ :=
  if a < b then (-(sweepVal N (-(α + s * b)) (-s) b a ovf1 rmf) +
        sweepVal N (2 * β * w - (α + s * b)) (-s) b a ovf2 rmf) else 0

noncomputable def errA (N : ℕ) (α s β w w' a b B εo : ℝ) (ρf : ℝ → ℕ → ℝ) : ℝ :=
  if a < b then
    sweepErr B (b - a) (2 * β * w') (-(α + s * b)) s (max |b| |a|) εo N
        (sweepN (-(α + s * b)) (-s) b a) +
      sweepRhoErr N B εo (-(α + s * b)) (-s) b a ρf +
      (sweepErr B (b - a) (2 * β * w') (2 * β * w - (α + s * b)) s (max |b| |a|) εo N
        (sweepN (2 * β * w - (α + s * b)) (-s) b a) +
      sweepRhoErr N B εo (2 * β * w - (α + s * b)) (-s) b a ρf) +
      B * (b - a) * (2 / (2 * β * w'))
  else 0

noncomputable def valE (N : ℕ) (α s β w a b : ℝ) (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) : ℂ :=
  if a < b then (sweepVal N (α + s * a - 2 * β * w) s a b ovf2 rmf -
      sweepVal N (α + s * a) s a b ovf1 rmf) else 0

noncomputable def errE (N : ℕ) (α s β w w' a b B εo : ℝ) (ρf : ℝ → ℕ → ℝ) : ℝ :=
  if a < b then
    sweepErr B (b - a) (2 * β * w') (α + s * a) s (max |a| |b|) εo N (sweepN (α + s * a) s a b) +
      sweepRhoErr N B εo (α + s * a) s a b ρf +
      (sweepErr B (b - a) (2 * β * w') (α + s * a - 2 * β * w) s (max |a| |b|) εo N
        (sweepN (α + s * a - 2 * β * w) s a b) +
      sweepRhoErr N B εo (α + s * a - 2 * β * w) s a b ρf) +
      B * (b - a) * (2 / (2 * β * w'))
  else 0

noncomputable def valC (N : ℕ) (α s β w a b : ℝ) (vG : ℂ) (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ)
    (rmf : ℝ → ℕ → ℂ) : ℂ :=
  if a < b then ((uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) : ℝ) : ℂ)) * vG -
        sweepVal N (α + s * a) s a b ovf1 rmf +
        sweepVal N (2 * β * w - (α + s * b)) (-s) b a ovf2 rmf) else 0

noncomputable def errC (N : ℕ) (α s β w w' a b B εG εo : ℝ) (ρf : ℝ → ℕ → ℝ) : ℝ :=
  if a < b then
    Real.sqrt (Real.pi / (2 * Real.pi * β)) * εG +
      (sweepErr B (b - a) (2 * β * w') (α + s * a) s (max |a| |b|) εo N (sweepN (α + s * a) s a b) +
        sweepRhoErr N B εo (α + s * a) s a b ρf) +
      (sweepErr B (b - a) (2 * β * w') (2 * β * w - (α + s * b)) s (max |b| |a|) εo N
        (sweepN (2 * β * w - (α + s * b)) (-s) b a) +
        sweepRhoErr N B εo (2 * β * w - (α + s * b)) (-s) b a ρf) +
      B * (b - a) * (2 / (2 * β * w'))
  else 0

theorem degenerate_val (c η : ℝ) (j : ℕ) (α s β w a : ℝ) :
    ‖(∫ y in a..a, lbTerm c η j α s β w y) - 0‖ ≤ 0 := by simp


theorem pieceA_val (c η : ℝ) (j : ℕ) (α s β w w' a b B εo : ℝ) (N : ℕ)
    (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) (ρf : ℝ → ℕ → ℝ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w')
    (hpb : a < b → α + s * b < 0) (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (hB1 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hB2 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hor1 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 η 0 (j + m) y) - ovf1 a' b' m‖ ≤ εo)
    (hor2 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) y) -
        ovf2 a' b' m‖ ≤ εo)
    (hrmf : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, ‖rayMoment β m0 k - rmf m0 k‖ ≤ ρf m0 k) :
    ‖(∫ y in a..b, lbTerm c η j α s β w y) - valA N α s β w a b ovf1 ovf2 rmf‖ ≤
      errA N α s β w w' a b B εo ρf := by
  by_cases h : a < b
  · simp only [valA, errA, if_pos h]
    exact regionA_value c η j α s β w w' a b B εo N ovf1 ovf2 rmf ρf hs hab hβ hw hw' (hpb h)
      hB0 hεo hB1 hB2 hor1 hor2 hrmf
  · have : a = b := le_antisymm hab (not_lt.1 h)
    subst this
    simp [valA, errA, lbTerm]

theorem pieceE_val (c η : ℝ) (j : ℕ) (α s β w w' a b B εo : ℝ) (N : ℕ)
    (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) (ρf : ℝ → ℕ → ℝ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w')
    (hpa : a < b → 2 * β * w < α + s * a) (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (hB1 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hB2 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hor1 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 η 0 (j + m) y) - ovf1 a' b' m‖ ≤ εo)
    (hor2 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) y) -
        ovf2 a' b' m‖ ≤ εo)
    (hrmf : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, ‖rayMoment β m0 k - rmf m0 k‖ ≤ ρf m0 k) :
    ‖(∫ y in a..b, lbTerm c η j α s β w y) - valE N α s β w a b ovf1 ovf2 rmf‖ ≤
      errE N α s β w w' a b B εo ρf := by
  by_cases h : a < b
  · simp only [valE, errE, if_pos h]
    exact regionE_value c η j α s β w w' a b B εo N ovf1 ovf2 rmf ρf hs hab hβ hw hw' (hpa h)
      hB0 hεo hB1 hB2 hor1 hor2 hrmf
  · have : a = b := le_antisymm hab (not_lt.1 h)
    subst this
    simp [valE, errE, lbTerm]

theorem pieceC_val (c η : ℝ) (j : ℕ) (α s β w w' a b B εG εo : ℝ) (N : ℕ) (vG : ℂ)
    (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) (ρf : ℝ → ℕ → ℝ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w')
    (hp : a < b → 0 < α + s * a ∧ α + s * b < 2 * β * w) (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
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
    ‖(∫ y in a..b, lbTerm c η j α s β w y) - valC N α s β w a b vG ovf1 ovf2 rmf‖ ≤
      errC N α s β w w' a b B εG εo ρf := by
  by_cases h : a < b
  · simp only [valC, errC, if_pos h]
    exact regionC_value c η j α s β w w' a b B εG εo N vG ovf1 ovf2 rmf ρf hs hab hβ hw hw'
      (hp h).1 (hp h).2 hB0 hεo hB1 hB2 hvG hor1 hor2 hrmf
  · have : a = b := le_antisymm hab (not_lt.1 h)
    subst this
    simp [valC, errC, lbTerm]

/-- **Explicit value of the large-β lead integral over a partition.** -/
theorem lb_value_of_partition (c η : ℝ) (j : ℕ) (α s β w w' K B εG εo : ℝ) (N : ℕ) (vG : ℂ)
    (q1 q2 q3 q4 : ℝ)
    (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) (ρf : ℝ → ℕ → ℝ)
    (hs : 0 < s) (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w') (hK : 0 ≤ K)
    (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (o01 : 0 ≤ q1) (o12 : q1 ≤ q2) (o23 : q2 ≤ q3) (o34 : q3 ≤ q4) (o4K : q4 ≤ K)
    (P1 : 0 < q1 → α + s * q1 < 0)
    (P3 : q2 < q3 → 0 < α + s * q2 ∧ α + s * q3 < 2 * β * w)
    (P5 : q4 < K → 2 * β * w < α + s * q4)
    (hB1 : ∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hB2 : ∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hvG : ‖(∫ y in q2..q3, airyPhaseTerm c (s ^ 2 / (4 * β)) (η + α * s / (2 * β))
      (α ^ 2 / (4 * β)) j y) - vG‖ ≤ εG)
    (hor1 : ∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 η 0 (j + m) y) - ovf1 a' b' m‖ ≤ εo)
    (hor2 : ∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) y) -
        ovf2 a' b' m‖ ≤ εo)
    (hrmf : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, ‖rayMoment β m0 k - rmf m0 k‖ ≤ ρf m0 k) :
    ‖(∫ y in (0 : ℝ)..K, lbTerm c η j α s β w y) -
      (valA N α s β w 0 q1 ovf1 ovf2 rmf + 0 +
        valC N α s β w q2 q3 vG ovf1 ovf2 rmf + 0 + valE N α s β w q4 K ovf1 ovf2 rmf)‖ ≤
      errA N α s β w w' 0 q1 B εo ρf + B * (q2 - q1) * (4 / Real.sqrt β) +
        errC N α s β w w' q2 q3 B εG εo ρf + B * (q4 - q3) * (4 / Real.sqrt β) +
        errE N α s β w w' q4 K B εo ρf := by
  have hfc : Continuous (lbTerm c η j α s β w) :=
    (airyPhaseTerm_continuous c 0 η 0 j).mul (window_cont β w α s)
  have hq1K : q1 ≤ K := o12.trans (o23.trans (o34.trans o4K))
  have hq2K : q2 ≤ K := o23.trans (o34.trans o4K)
  have hq3K : q3 ≤ K := o34.trans o4K
  have q2n : 0 ≤ q2 := o01.trans o12
  have q3n : 0 ≤ q3 := q2n.trans o23
  have q4n : 0 ≤ q4 := q3n.trans o34
  have U : ∀ p q : ℝ, 0 ≤ p → p ≤ K → 0 ≤ q → q ≤ K → ∀ y ∈ Set.uIcc p q, y ∈ Set.uIcc 0 K :=
    fun p q hp1 hp2 hq1 hq2 y hy => sub_uIcc_of_mem K p q hK ⟨hp1, hp2⟩ ⟨hq1, hq2⟩ hy
  have uA := U 0 q1 le_rfl hK o01 hq1K
  have uB := U q1 q2 o01 hq1K q2n hq2K
  have uC := U q2 q3 q2n hq2K q3n hq3K
  have uD := U q3 q4 q3n hq3K q4n o4K
  have uE := U q4 K q4n o4K hK le_rfl
  have uI : ∀ p q : ℝ, (∀ y ∈ Set.uIcc p q, y ∈ Set.uIcc 0 K) → p ∈ Set.uIcc 0 K → q ∈ Set.uIcc 0 K →
      ∀ a' b', a' ∈ Set.uIcc p q → b' ∈ Set.uIcc p q → a' ∈ Set.uIcc 0 K ∧ b' ∈ Set.uIcc 0 K :=
    fun p q h _ _ a' b' ha hb => ⟨h a' ha, h b' hb⟩
  have vA := pieceA_val c η j α s β w w' 0 q1 B εo N ovf1 ovf2 rmf ρf hs o01 hβ hw hw' P1 hB0 hεo
    (fun y hy => hB1 y (uA y hy)) (fun y hy => hB2 y (uA y hy))
    (fun a' b' ha hb hle m hm => hor1 a' b' (uA a' ha) (uA b' hb) hle m hm)
    (fun a' b' ha hb hle m hm => hor2 a' b' (uA a' ha) (uA b' hb) hle m hm) hrmf
  have vB := central_val c η j α s β w q1 q2 B o12 hβ hw (fun y hy => hB1 y (uB y hy))
  have vC := pieceC_val c η j α s β w w' q2 q3 B εG εo N vG ovf1 ovf2 rmf ρf hs o23 hβ hw hw' P3
    hB0 hεo (fun y hy => hB1 y (uC y hy)) (fun y hy => hB2 y (uC y hy)) hvG
    (fun a' b' ha hb hle m hm => hor1 a' b' (uC a' ha) (uC b' hb) hle m hm)
    (fun a' b' ha hb hle m hm => hor2 a' b' (uC a' ha) (uC b' hb) hle m hm) hrmf
  have vD := central_val c η j α s β w q3 q4 B o34 hβ hw (fun y hy => hB1 y (uD y hy))
  have vE := pieceE_val c η j α s β w w' q4 K B εo N ovf1 ovf2 rmf ρf hs o4K hβ hw hw' P5 hB0 hεo
    (fun y hy => hB1 y (uE y hy)) (fun y hy => hB2 y (uE y hy))
    (fun a' b' ha hb hle m hm => hor1 a' b' (uE a' ha) (uE b' hb) hle m hm)
    (fun a' b' ha hb hle m hm => hor2 a' b' (uE a' ha) (uE b' hb) hle m hm) hrmf
  have c1 := add_val _ hfc 0 q1 q2 _ _ _ _ vA vB
  have c2 := add_val _ hfc 0 q2 q3 _ _ _ _ c1 vC
  have c3 := add_val _ hfc 0 q3 q4 _ _ _ _ c2 vD
  exact add_val _ hfc 0 q4 K _ _ _ _ c3 vE

end ThreeTen
end DirichletDivisor
