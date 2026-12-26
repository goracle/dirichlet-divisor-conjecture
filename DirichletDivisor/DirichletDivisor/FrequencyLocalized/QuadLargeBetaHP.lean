module

public import DirichletDivisor.FrequencyLocalized.QuadRegionC

@[expose] public section

set_option linter.style.whitespace false

/-!
# High-precision large-β assembly for `θ < 0` (route (B), brick 11)
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Error of one ray sweep (as produced by `sweep_far_airy_clean` with slope magnitude `σ`). -/
noncomputable def sweepErr (B D wd ℓ σ Y εo : ℝ) (N n : ℕ) : ℝ :=
  B * D / (wd + ℓ) + n * (B / (σ * 2 ^ N)) +
    n * (εo / (2 * Real.pi * ℓ) * ∑ k ∈ Finset.range N, (σ * (1 + Y) / ℓ) ^ k)

theorem approx_add_pieces (f : ℝ → ℂ) (hf : Continuous f) (p q r : ℝ) (δ1 δ2 : ℝ)
    (h1 : ∃ V : ℂ, ‖(∫ y in p..q, f y) - V‖ ≤ δ1)
    (h2 : ∃ V : ℂ, ‖(∫ y in q..r, f y) - V‖ ≤ δ2) :
    ∃ V : ℂ, ‖(∫ y in p..r, f y) - V‖ ≤ δ1 + δ2 := by
  obtain ⟨V1, hV1⟩ := h1
  obtain ⟨V2, hV2⟩ := h2
  refine ⟨V1 + V2, ?_⟩
  rw [← intervalIntegral.integral_add_adjacent_intervals (hf.intervalIntegrable p q)
    (hf.intervalIntegrable q r)]
  calc ‖(∫ y in p..q, f y) + (∫ y in q..r, f y) - (V1 + V2)‖
      = ‖((∫ y in p..q, f y) - V1) + ((∫ y in q..r, f y) - V2)‖ := by congr 1; ring
    _ ≤ _ := (norm_add_le _ _).trans (add_le_add hV1 hV2)

/-- Degenerate piece. -/
theorem approx_degenerate (f : ℝ → ℂ) (p : ℝ) (δ : ℝ) (hδ : 0 ≤ δ) :
    ∃ V : ℂ, ‖(∫ y in p..p, f y) - V‖ ≤ δ := ⟨0, by simpa using hδ⟩

/-- The `θ<0` outer integrand `y^j e(cy³+ηy) ∫₀^w e((α+sy)x - βx²)dx`. -/
noncomputable def lbTerm (c η : ℝ) (j : ℕ) (α s β w y : ℝ) : ℂ :=
  airyPhaseTerm c 0 η 0 j y * ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)

theorem sweepErr_zero (B wd ℓ σ Y εo : ℝ) (N : ℕ) : sweepErr B 0 wd ℓ σ Y εo N 0 = 0 := by
  simp [sweepErr]

theorem lb_pieceA (c η : ℝ) (j : ℕ) (α s β w a b B εo : ℝ) (N : ℕ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (hB : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hor : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 η 0 (j + m) a' b' εo)
    (hp : a < b → α + s * b < 0) :
    ∃ n : ℕ, (a = b → n = 0) ∧ (a < b → 1 ≤ n ∧ (3 / 2 : ℝ) ^ (n - 1) ≤ 1 + s * (b - a) / (-(α + s * b))) ∧
      ∃ V : ℂ, ‖(∫ y in a..b, lbTerm c η j α s β w y) - V‖ ≤
      sweepErr B (b - a) (2 * β * w) (-(α + s * b)) s (max |b| |a|) εo N n := by
  rcases hab.eq_or_lt with h | h
  · subst h
    exact ⟨0, fun _ => rfl, fun h => absurd h (lt_irrefl _), 0, by simp [lbTerm, sweepErr]⟩
  · obtain ⟨n, hn1, hnb, V, hV⟩ := regionA c 0 η 0 j α s β w a b B εo N hs hab hβ hw (hp h) hB0 hεo hB hor
    exact ⟨n, fun h' => absurd h' h.ne, fun _ => ⟨hn1, hnb⟩, V, hV⟩

theorem lb_pieceE (c η : ℝ) (j : ℕ) (α s β w a b B εo : ℝ) (N : ℕ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (hB : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hor : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) a' b' εo)
    (hp : a < b → 2 * β * w < α + s * a) :
    ∃ n : ℕ, (a = b → n = 0) ∧ (a < b → 1 ≤ n ∧ (3 / 2 : ℝ) ^ (n - 1) ≤ 1 + s * (b - a) / (α + s * a - 2 * β * w)) ∧
      ∃ V : ℂ, ‖(∫ y in a..b, lbTerm c η j α s β w y) - V‖ ≤
      sweepErr B (b - a) (2 * β * w) (α + s * a - 2 * β * w) s (max |a| |b|) εo N n := by
  rcases hab.eq_or_lt with h | h
  · subst h
    exact ⟨0, fun _ => rfl, fun h => absurd h (lt_irrefl _), 0, by simp [lbTerm, sweepErr]⟩
  · obtain ⟨n, hn1, hnb, V, hV⟩ := regionE c 0 η 0 j α s β w a b B εo N hs hab hβ hw (hp h) hB0 hεo
      (by simpa using hB) (by simpa using hor)
    exact ⟨n, fun h' => absurd h' h.ne, fun _ => ⟨hn1, hnb⟩, V, by simpa [sweepErr, lbTerm] using hV⟩

theorem lb_pieceC (c η : ℝ) (j : ℕ) (α s β w w' a b B εG εo : ℝ) (N : ℕ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w') (hB0 : 0 ≤ B)
    (hεG : 0 ≤ εG) (hεo : 0 ≤ εo)
    (hB1 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hB2 : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hG : AiryApprox c (s ^ 2 / (4 * β)) (η + α * s / (2 * β)) (α ^ 2 / (4 * β)) j a b εG)
    (hor1 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 η 0 (j + m) a' b' εo)
    (hor2 : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) a' b' εo)
    (hp : a < b → 0 < α + s * a ∧ α + s * b < 2 * β * w) :
    ∃ n1 n2 : ℕ,
      (a = b → n1 = 0 ∧ n2 = 0) ∧ (a < b → 1 ≤ n1 ∧ (3 / 2 : ℝ) ^ (n1 - 1) ≤ 1 + s * (b - a) / (α + s * a) ∧
        1 ≤ n2 ∧ (3 / 2 : ℝ) ^ (n2 - 1) ≤ 1 + s * (b - a) / (2 * β * w - (α + s * b))) ∧
      ∃ V : ℂ, ‖(∫ y in a..b, lbTerm c η j α s β w y) - V‖ ≤
      Real.sqrt (Real.pi / (2 * Real.pi * β)) * εG +
      sweepErr B (b - a) (2 * β * w') (α + s * a) s (max |a| |b|) εo N n1 +
      sweepErr B (b - a) (2 * β * w') (2 * β * w - (α + s * b)) s (max |b| |a|) εo N n2 +
      B * (b - a) * (2 / (2 * β * w')) := by
  rcases hab.eq_or_lt with h | h
  · subst h
    refine ⟨0, 0, fun _ => ⟨rfl, rfl⟩, fun h => absurd h (lt_irrefl _), 0, ?_⟩
    simp only [lbTerm, intervalIntegral.integral_same, zero_sub, norm_zero, sub_self, mul_zero,
      zero_mul, zero_div, sweepErr, Nat.cast_zero, add_zero]
    positivity
  · obtain ⟨hp1, hp2⟩ := hp h
    obtain ⟨n1, n2, ⟨hn1, hb1, hn2, hb2⟩, V, hV⟩ := regionC c η j α s β w w' a b B εG εo N hs hab hβ hw hw' hp1 hp2 hB0 hεo
      hB1 hB2 hG hor1 hor2
    exact ⟨n1, n2, fun h' => absurd h' h.ne, fun _ => ⟨hn1, hb1, hn2, hb2⟩, V, by simpa [sweepErr, lbTerm] using hV⟩

theorem lb_pieceCentral (c η : ℝ) (j : ℕ) (α s β w a b B : ℝ)
    (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w)
    (hB : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B) :
    ∃ V : ℂ, ‖(∫ y in a..b, lbTerm c η j α s β w y) - V‖ ≤ B * (b - a) * (4 / Real.sqrt β) :=
  regionCentral c 0 η 0 j α s β w a b B hab hβ hw hB

/-- Clipping to `[0,K]`. -/
noncomputable def clip0 (K x : ℝ) : ℝ := max 0 (min K x)

theorem clip0_mono (K : ℝ) {x y : ℝ} (h : x ≤ y) : clip0 K x ≤ clip0 K y := by
  unfold clip0
  exact max_le_max le_rfl (min_le_min le_rfl h)

theorem clip0_nonneg (K x : ℝ) : 0 ≤ clip0 K x := le_max_left _ _

theorem clip0_le (K x : ℝ) (hK : 0 ≤ K) : clip0 K x ≤ K :=
  max_le hK (min_le_left _ _)

theorem clip0_sub_le (K : ℝ) {x y : ℝ} (h : x ≤ y) : clip0 K y - clip0 K x ≤ y - x := by
  unfold clip0
  have h1 : min K y - min K x ≤ y - x := by
    rcases le_total K x with h2 | h2
    · rw [min_eq_left h2, min_eq_left (h2.trans h)]; linarith
    · rw [min_eq_right h2]
      rcases le_total K y with h3 | h3
      · rw [min_eq_left h3]; linarith
      · rw [min_eq_right h3]
  rcases le_total 0 (min K x) with h4 | h4
  · rw [max_eq_right h4]
    have : 0 ≤ min K y := h4.trans (min_le_min le_rfl h)
    rw [max_eq_right this]; exact h1
  · rw [max_eq_left h4]
    rcases le_total 0 (min K y) with h5 | h5
    · rw [max_eq_right h5]; linarith
    · rw [max_eq_left h5]; linarith [min_le_min (le_refl K) h]

theorem clip0_ge_of_lt (K x : ℝ) (hK : 0 ≤ K) (h : clip0 K x < K) : x ≤ clip0 K x := by
  unfold clip0 at *
  by_cases hx : K ≤ x
  · rw [min_eq_left hx, max_eq_right hK] at h; exact absurd h (lt_irrefl _)
  · push_neg at hx
    rw [min_eq_right hx.le]
    exact le_max_right _ _

theorem clip0_le_of_pos (K x : ℝ) (h : 0 < clip0 K x) : clip0 K x ≤ x := by
  unfold clip0 at *
  have hpos : 0 < min K x := by
    rcases le_total 0 (min K x) with h1 | h1
    · rcases h1.eq_or_lt with h2 | h2
      · rw [← h2] at h; simp at h
      · exact h2
    · rw [max_eq_left h1] at h; exact absurd h (lt_irrefl _)
  rw [max_eq_right hpos.le]
  exact min_le_right _ _

theorem sub_uIcc_of_mem (K p q : ℝ) (hK : 0 ≤ K) (hp : p ∈ Set.Icc 0 K) (hq : q ∈ Set.Icc 0 K) :
    Set.uIcc p q ⊆ Set.uIcc 0 K := by
  rw [Set.uIcc_of_le hK] at *
  exact Set.uIcc_subset_Icc hp hq

/-- **High-precision large-β lemma for `θ < 0` (assembly).** -/
theorem lb_large_beta_hp (c η : ℝ) (j : ℕ) (α s β w w' g K B εG εo : ℝ) (N : ℕ)
    (hs : 0 < s) (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w') (hg : 0 < g) (hK : 0 ≤ K)
    (hB0 : 0 ≤ B) (hεG : 0 ≤ εG) (hεo : 0 ≤ εo)
    (hB1 : ∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hB2 : ∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hG : ∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' →
      AiryApprox c (s ^ 2 / (4 * β)) (η + α * s / (2 * β)) (α ^ 2 / (4 * β)) j a' b' εG)
    (hor1 : ∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 η 0 (j + m) a' b' εo)
    (hor2 : ∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) a' b' εo) :
    ∃ q1 q2 q3 q4 : ℝ, 0 ≤ q1 ∧ q1 ≤ q2 ∧ q2 ≤ q3 ∧ q3 ≤ q4 ∧ q4 ≤ K ∧
      (0 < q1 → α + s * q1 ≤ -g) ∧ q2 - q1 ≤ 2 * g / s ∧
      (q2 < q3 → g ≤ α + s * q2 ∧ α + s * q3 ≤ 2 * β * w - g) ∧ q4 - q3 ≤ 2 * g / s ∧
      (q4 < K → 2 * β * w + g ≤ α + s * q4) ∧
      ∃ nA n1 n2 nE : ℕ,
        (0 = q1 → nA = 0) ∧ (0 < q1 → 1 ≤ nA ∧ (3 / 2 : ℝ) ^ (nA - 1) ≤ 1 + s * (q1 - 0) / (-(α + s * q1))) ∧
        (q2 = q3 → n1 = 0 ∧ n2 = 0) ∧ (q2 < q3 → 1 ≤ n1 ∧ (3 / 2 : ℝ) ^ (n1 - 1) ≤ 1 + s * (q3 - q2) / (α + s * q2) ∧
          1 ≤ n2 ∧ (3 / 2 : ℝ) ^ (n2 - 1) ≤ 1 + s * (q3 - q2) / (2 * β * w - (α + s * q3))) ∧
        (q4 = K → nE = 0) ∧ (q4 < K → 1 ≤ nE ∧ (3 / 2 : ℝ) ^ (nE - 1) ≤ 1 + s * (K - q4) / (α + s * q4 - 2 * β * w)) ∧
        ∃ V : ℂ, ‖(∫ y in (0 : ℝ)..K, lbTerm c η j α s β w y) - V‖ ≤
        (sweepErr B (q1 - 0) (2 * β * w) (-(α + s * q1)) s (max |q1| |0|) εo N nA +
          B * (q2 - q1) * (4 / Real.sqrt β) +
          (Real.sqrt (Real.pi / (2 * Real.pi * β)) * εG +
            sweepErr B (q3 - q2) (2 * β * w') (α + s * q2) s (max |q2| |q3|) εo N n1 +
            sweepErr B (q3 - q2) (2 * β * w') (2 * β * w - (α + s * q3)) s (max |q3| |q2|) εo N n2 +
            B * (q3 - q2) * (2 / (2 * β * w'))) +
          B * (q4 - q3) * (4 / Real.sqrt β)) +
        sweepErr B (K - q4) (2 * β * w) (α + s * q4 - 2 * β * w) s (max |q4| |K|) εo N nE := by
  have hs0 : s ≠ 0 := hs.ne'
  set yA := (-g - α) / s with hyAd
  set yB := (g - α) / s with hyBd
  set yC := (2 * β * w - g - α) / s with hyCd
  set yD := (2 * β * w + g - α) / s with hyDd
  have hyA : α + s * yA = -g := by rw [hyAd]; field_simp; ring
  have hyB : α + s * yB = g := by rw [hyBd]; field_simp; ring
  have hyC : α + s * yC = 2 * β * w - g := by rw [hyCd]; field_simp; ring
  have hyD : α + s * yD = 2 * β * w + g := by rw [hyDd]; field_simp; ring
  have hAB : yA ≤ yB := by
    have : s * yA ≤ s * yB := by linarith
    exact le_of_mul_le_mul_left this hs
  have hBA : yB - yA = 2 * g / s := by rw [hyAd, hyBd]; field_simp; ring
  have hDC : yD - yC = 2 * g / s := by rw [hyCd, hyDd]; field_simp; ring
  have hCD : yC ≤ yD := by have := hDC; have : 0 ≤ 2 * g / s := by positivity
                           linarith
  set m3 := max yB yC with hm3
  set m4 := max m3 yD with hm4
  have h34 : m3 ≤ m4 := le_max_left _ _
  have hB3 : yB ≤ m3 := le_max_left _ _
  have hC3 : yC ≤ m3 := le_max_right _ _
  have hD4 : yD ≤ m4 := le_max_right _ _
  set q1 := clip0 K yA with hq1
  set q2 := clip0 K yB with hq2
  set q3 := clip0 K m3 with hq3
  set q4 := clip0 K m4 with hq4
  have o01 : 0 ≤ q1 := clip0_nonneg K _
  have o12 : q1 ≤ q2 := clip0_mono K hAB
  have o23 : q2 ≤ q3 := clip0_mono K hB3
  have o34 : q3 ≤ q4 := clip0_mono K h34
  have o4K : q4 ≤ K := clip0_le K _ hK
  have hq2n : 0 ≤ q2 := clip0_nonneg K _
  have hq3n : 0 ≤ q3 := clip0_nonneg K _
  have hq4n : 0 ≤ q4 := clip0_nonneg K _
  have hq1K : q1 ≤ K := o12.trans (o23.trans (o34.trans o4K))
  have hq2K : q2 ≤ K := o23.trans (o34.trans o4K)
  have hq3K : q3 ≤ K := o34.trans o4K
  have P1 : 0 < q1 → α + s * q1 ≤ -g := fun h => by
    have := clip0_le_of_pos K yA h
    nlinarith
  have P2 : q2 - q1 ≤ 2 * g / s := by
    have := clip0_sub_le K hAB
    linarith
  have P3 : q2 < q3 → g ≤ α + s * q2 ∧ α + s * q3 ≤ 2 * β * w - g := fun h => by
    constructor
    · have hlt : q2 < K := h.trans_le hq3K
      have := clip0_ge_of_lt K yB hK hlt
      nlinarith
    · have hpos : 0 < q3 := hq2n.trans_lt h
      have := clip0_le_of_pos K m3 hpos
      have hc := max_choice yB yC
      rw [← hm3] at hc
      rcases hc with hc | hc
      · exfalso
        have : q3 = q2 := by rw [hq3, hq2, hc]
        linarith
      · have hq : q3 ≤ m3 := this
        rw [hc] at hq
        nlinarith [hyC, hq, hs]
  have P4 : q4 - q3 ≤ 2 * g / s := by
    have := clip0_sub_le K h34
    have h2 : m4 - m3 ≤ 2 * g / s := by
      have hc := max_choice m3 yD
      rw [← hm4] at hc
      rcases hc with hc | hc
      · rw [hc]; have : 0 ≤ 2 * g / s := by positivity
        linarith
      · rw [hc]; linarith
    linarith
  have P5 : q4 < K → 2 * β * w + g ≤ α + s * q4 := fun h => by
    have := clip0_ge_of_lt K m4 hK h
    nlinarith
  refine ⟨q1, q2, q3, q4, o01, o12, o23, o34, o4K, P1, P2, P3, P4, P5, ?_⟩
  have hfc : Continuous (lbTerm c η j α s β w) :=
    (airyPhaseTerm_continuous c 0 η 0 j).mul (window_cont β w α s)
  have U : ∀ p q : ℝ, p ∈ Set.Icc 0 K → q ∈ Set.Icc 0 K → ∀ y ∈ Set.uIcc p q, y ∈ Set.uIcc 0 K :=
    fun p q hp hq y hy => sub_uIcc_of_mem K p q hK hp hq hy
  have mem : ∀ x, 0 ≤ x → x ≤ K → x ∈ Set.Icc 0 K := fun x h1 h2 => ⟨h1, h2⟩
  -- pieces
  obtain ⟨nA, hnA0, hnA, VA, hVA⟩ := lb_pieceA c η j α s β w 0 q1 B εo N hs o01 hβ hw hB0 hεo
    (fun y hy => hB1 y (U 0 q1 (mem 0 le_rfl hK) (mem q1 o01 hq1K) y hy))
    (fun a' b' ha' hb' hle m hm => hor1 a' b' (U 0 q1 (mem 0 le_rfl hK) (mem q1 o01 hq1K) a' ha')
      (U 0 q1 (mem 0 le_rfl hK) (mem q1 o01 hq1K) b' hb') hle m hm)
    (fun h => by have := P1 h; linarith)
  obtain ⟨Vc1, hVc1⟩ := lb_pieceCentral c η j α s β w q1 q2 B o12 hβ hw
    (fun y hy => hB1 y (U q1 q2 (mem q1 o01 hq1K) (mem q2 hq2n hq2K) y hy))
  obtain ⟨n1, n2, hnC0, hnC, VC, hVC⟩ := lb_pieceC c η j α s β w w' q2 q3 B εG εo N hs o23 hβ hw hw' hB0 hεG hεo
    (fun y hy => hB1 y (U q2 q3 (mem q2 hq2n hq2K) (mem q3 hq3n hq3K) y hy))
    (fun y hy => hB2 y (U q2 q3 (mem q2 hq2n hq2K) (mem q3 hq3n hq3K) y hy))
    (hG q2 q3 (U q2 q3 (mem q2 hq2n hq2K) (mem q3 hq3n hq3K) q2 Set.left_mem_uIcc)
      (U q2 q3 (mem q2 hq2n hq2K) (mem q3 hq3n hq3K) q3 Set.right_mem_uIcc) o23)
    (fun a' b' ha' hb' hle m hm => hor1 a' b' (U q2 q3 (mem q2 hq2n hq2K) (mem q3 hq3n hq3K) a' ha')
      (U q2 q3 (mem q2 hq2n hq2K) (mem q3 hq3n hq3K) b' hb') hle m hm)
    (fun a' b' ha' hb' hle m hm => hor2 a' b' (U q2 q3 (mem q2 hq2n hq2K) (mem q3 hq3n hq3K) a' ha')
      (U q2 q3 (mem q2 hq2n hq2K) (mem q3 hq3n hq3K) b' hb') hle m hm)
    (fun h => by have := P3 h; constructor <;> linarith [this.1, this.2])
  obtain ⟨Vc2, hVc2⟩ := lb_pieceCentral c η j α s β w q3 q4 B o34 hβ hw
    (fun y hy => hB1 y (U q3 q4 (mem q3 hq3n hq3K) (mem q4 hq4n o4K) y hy))
  obtain ⟨nE, hnE0, hnE, VE, hVE⟩ := lb_pieceE c η j α s β w q4 K B εo N hs o4K hβ hw hB0 hεo
    (fun y hy => hB2 y (U q4 K (mem q4 hq4n o4K) (mem K hK le_rfl) y hy))
    (fun a' b' ha' hb' hle m hm => hor2 a' b' (U q4 K (mem q4 hq4n o4K) (mem K hK le_rfl) a' ha')
      (U q4 K (mem q4 hq4n o4K) (mem K hK le_rfl) b' hb') hle m hm)
    (fun h => by have := P5 h; linarith)
  refine ⟨nA, n1, n2, nE, hnA0, fun h => by simpa using hnA h, hnC0, hnC, hnE0, hnE, ?_⟩
  have c1 := approx_add_pieces _ hfc 0 q1 q2 _ _ ⟨VA, hVA⟩ ⟨Vc1, hVc1⟩
  have c2 := approx_add_pieces _ hfc 0 q2 q3 _ _ c1 ⟨VC, hVC⟩
  have c3 := approx_add_pieces _ hfc 0 q3 q4 _ _ c2 ⟨Vc2, hVc2⟩
  have c4 := approx_add_pieces _ hfc 0 q4 K _ _ c3 ⟨VE, hVE⟩
  obtain ⟨V, hV⟩ := c4
  exact ⟨V, hV⟩

theorem piece_count_le (n : ℕ) (X : ℝ) (hn : 1 ≤ n) (h : (3 / 2 : ℝ) ^ (n - 1) ≤ X) :
    (n : ℝ) ≤ 2 * X := by
  have hb := one_add_mul_le_pow (a := (1 / 2 : ℝ)) (by norm_num) (n - 1)
  have : (1 : ℝ) + (n - 1 : ℕ) * (1 / 2) ≤ X := by
    have e : (1 + (1 / 2 : ℝ)) = 3 / 2 := by norm_num
    rw [e] at hb
    exact hb.trans h
  have hc : ((n - 1 : ℕ) : ℝ) = (n : ℝ) - 1 := by rw [Nat.cast_sub hn]; simp
  rw [hc] at this
  linarith

theorem sweep_N_exists (B σ nmax ε1 : ℝ) (hB : 0 ≤ B) (hσ : 0 < σ) (hε : 0 < ε1) :
    ∃ N0 : ℕ, ∀ N : ℕ, N0 ≤ N → ∀ n : ℝ, 0 ≤ n → n ≤ nmax → n * (B / (σ * 2 ^ N)) ≤ ε1 := by
  obtain ⟨N0, hN0⟩ := pow_unbounded_of_one_lt (|nmax| * |B| / (σ * ε1)) (by norm_num : (1 : ℝ) < 2)
  refine ⟨N0, fun N hN n hn0 hn => ?_⟩
  have h2 : (2 : ℝ) ^ N0 ≤ 2 ^ N := pow_le_pow_right₀ (by norm_num) hN
  have hpos : 0 < σ * 2 ^ N := by positivity
  have hsc : |nmax| * |B| ≤ σ * ε1 * 2 ^ N := by
    have := (div_lt_iff₀ (by positivity : 0 < σ * ε1)).1 (hN0.trans_le h2)
    linarith
  calc n * (B / (σ * 2 ^ N)) ≤ |nmax| * (|B| / (σ * 2 ^ N)) := by
        have h1 : n ≤ |nmax| := hn.trans (le_abs_self _)
        have h3 : B / (σ * 2 ^ N) ≤ |B| / (σ * 2 ^ N) :=
          div_le_div_of_nonneg_right (le_abs_self _) hpos.le
        exact mul_le_mul h1 h3 (div_nonneg hB hpos.le) (abs_nonneg _)
    _ ≤ ε1 := by
        rw [← mul_div_assoc, div_le_iff₀ hpos]
        linarith

/-- Oracle accuracy making the Airy-oracle part of one sweep at most `ε1`. -/
theorem sweep_eo_bound (ℓ Q nmax ε1 εo : ℝ) (N : ℕ) (hℓ : 0 < ℓ) (hQ : 0 ≤ Q) (hn : 0 ≤ nmax)
    (hε : 0 < ε1) (hεo0 : 0 ≤ εo)
    (hεo : εo ≤ ε1 * (2 * Real.pi * ℓ) / ((nmax + 1) * (∑ k ∈ Finset.range N, Q ^ k + 1)))
    (n : ℝ) (hn0 : 0 ≤ n) (hnn : n ≤ nmax) :
    n * (εo / (2 * Real.pi * ℓ) * ∑ k ∈ Finset.range N, Q ^ k) ≤ ε1 := by
  have hS : 0 ≤ ∑ k ∈ Finset.range N, Q ^ k := Finset.sum_nonneg (fun k _ => pow_nonneg hQ k)
  have hp : 0 < 2 * Real.pi * ℓ := by positivity
  have hD : 0 < (nmax + 1) * (∑ k ∈ Finset.range N, Q ^ k + 1) := by positivity
  have h1 : εo / (2 * Real.pi * ℓ) ≤ ε1 / ((nmax + 1) * (∑ k ∈ Finset.range N, Q ^ k + 1)) := by
    rw [div_le_iff₀ hp]
    calc εo ≤ ε1 * (2 * Real.pi * ℓ) / ((nmax + 1) * (∑ k ∈ Finset.range N, Q ^ k + 1)) := hεo
      _ = _ := by field_simp
  have h2 : n * (εo / (2 * Real.pi * ℓ) * ∑ k ∈ Finset.range N, Q ^ k) ≤
      nmax * (ε1 / ((nmax + 1) * (∑ k ∈ Finset.range N, Q ^ k + 1)) *
        ∑ k ∈ Finset.range N, Q ^ k) :=
    mul_le_mul hnn (mul_le_mul_of_nonneg_right h1 hS) (by positivity) hn
  refine h2.trans ?_
  rw [div_mul_eq_mul_div, mul_div_assoc', div_le_iff₀ hD]
  have : nmax * (ε1 * ∑ k ∈ Finset.range N, Q ^ k) ≤
      ε1 * ((nmax + 1) * (∑ k ∈ Finset.range N, Q ^ k + 1)) := by
    nlinarith [mul_nonneg hn hS, mul_nonneg hε.le hn, mul_nonneg hε.le hS,
      mul_nonneg (mul_nonneg hε.le hn) hS]
  linarith

/-- Uniformisation of `sweepErr`: only `g ≤ ℓ`, `D ≤ K`, `Y ≤ K` are used. -/
theorem sweepErr_le_uniform (B D wd ℓ σ Y εo g K : ℝ) (N : ℕ) (n : ℝ) (hB : 0 ≤ B)
    (hD0 : 0 ≤ D) (hDK : D ≤ K) (hwd : 0 < wd) (hg : 0 < g) (hgℓ : g ≤ ℓ) (hσ : 0 < σ)
    (hY0 : 0 ≤ Y) (hYK : Y ≤ K) (hεo : 0 ≤ εo) (hn : 0 ≤ n) :
    B * D / (wd + ℓ) + n * (B / (σ * 2 ^ N)) +
        n * (εo / (2 * Real.pi * ℓ) * ∑ k ∈ Finset.range N, (σ * (1 + Y) / ℓ) ^ k) ≤
      B * K / wd + n * (B / (σ * 2 ^ N)) +
        n * (εo / (2 * Real.pi * g) * ∑ k ∈ Finset.range N, (σ * (1 + K) / g) ^ k) := by
  have hℓ : 0 < ℓ := hg.trans_le hgℓ
  have h1 : B * D / (wd + ℓ) ≤ B * K / wd := by
    apply div_le_div₀ (mul_nonneg hB (hD0.trans hDK)) (mul_le_mul_of_nonneg_left hDK hB) hwd
      (by linarith)
  have h3 : εo / (2 * Real.pi * ℓ) * ∑ k ∈ Finset.range N, (σ * (1 + Y) / ℓ) ^ k ≤
      εo / (2 * Real.pi * g) * ∑ k ∈ Finset.range N, (σ * (1 + K) / g) ^ k := by
    have ha : εo / (2 * Real.pi * ℓ) ≤ εo / (2 * Real.pi * g) :=
      div_le_div_of_nonneg_left hεo (by positivity) (by nlinarith [Real.pi_pos])
    have hb : ∑ k ∈ Finset.range N, (σ * (1 + Y) / ℓ) ^ k ≤
        ∑ k ∈ Finset.range N, (σ * (1 + K) / g) ^ k := by
      refine Finset.sum_le_sum (fun k _ => pow_le_pow_left₀ (by positivity) ?_ k)
      have hK0 : 0 ≤ K := hY0.trans hYK
      exact div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left (by linarith) hσ.le) hg hgℓ
    exact mul_le_mul ha hb (Finset.sum_nonneg (fun k _ => by positivity)) (by positivity)
  have h4 := mul_le_mul_of_nonneg_left h3 hn
  linarith

/-- One sweep, fully budgeted: `sweepErr ≤ B K / wd + 2 ε1`. -/
theorem sweep_piece_bound (B D wd ℓ σ Y εo g K ε1 : ℝ) (N n : ℕ) (hB : 0 ≤ B) (hD : 0 ≤ D)
    (hDK : D ≤ K) (hwd : 0 < wd) (hg : 0 < g) (hσ : 0 < σ) (hY0 : 0 ≤ Y) (hYK : Y ≤ K)
    (hεo0 : 0 ≤ εo) (hε1 : 0 < ε1)
    (hN : ∀ m : ℝ, 0 ≤ m → m ≤ 2 * (1 + σ * K / g) → m * (B / (σ * 2 ^ N)) ≤ ε1)
    (hεo : εo ≤ ε1 * (2 * Real.pi * g) /
      ((2 * (1 + σ * K / g) + 1) * (∑ k ∈ Finset.range N, (σ * (1 + K) / g) ^ k + 1)))
    (hcase : (n = 0 ∧ D = 0) ∨ (1 ≤ n ∧ (3 / 2 : ℝ) ^ (n - 1) ≤ 1 + σ * D / ℓ ∧ g ≤ ℓ)) :
    sweepErr B D wd ℓ σ Y εo N n ≤ B * K / wd + 2 * ε1 := by
  have hK0 : 0 ≤ K := hD.trans hDK
  have hBK : 0 ≤ B * K / wd := by positivity
  rcases hcase with ⟨rfl, rfl⟩ | ⟨hn1, hnb, hgℓ⟩
  · simp only [sweepErr, mul_zero, zero_div, Nat.cast_zero, zero_mul, add_zero]
    linarith
  · have hℓ : 0 < ℓ := hg.trans_le hgℓ
    have hnle : (n : ℝ) ≤ 2 * (1 + σ * K / g) := by
      refine (piece_count_le n _ hn1 hnb).trans ?_
      have : σ * D / ℓ ≤ σ * K / g :=
        div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left hDK hσ.le) hg hgℓ
      linarith
    have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have hu := sweepErr_le_uniform B D wd ℓ σ Y εo g K N n hB hD hDK hwd hg hgℓ hσ hY0 hYK hεo0 hn0
    have h1 := hN n hn0 hnle
    have h2 := sweep_eo_bound g (σ * (1 + K) / g) (2 * (1 + σ * K / g)) ε1 εo N hg
      (by positivity) (by positivity) hε1 hεo0 hεo n hn0 hnle
    unfold sweepErr
    linarith

/-- **Large-β lemma for `θ < 0`, budgeted form.**  Given the Airy oracles at accuracy `εo`
(with `N`, `εo` chosen from `sweep_N_exists` / the `sweep_eo_bound` formula), the integral over `[0,K]`
is within the displayed explicit error of some `V`. -/
theorem lb_large_beta_final (c η : ℝ) (j : ℕ) (α s β w w' g K B εG εo ε1 : ℝ) (N : ℕ)
    (hs : 0 < s) (hβ : 0 < β) (hw : 0 < w) (hw' : 0 < w') (hg : 0 < g) (hK : 0 ≤ K)
    (hB0 : 0 ≤ B) (hεG : 0 ≤ εG) (hεo0 : 0 ≤ εo) (hε1 : 0 < ε1)
    (hB1 : ∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hB2 : ∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hG : ∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' →
      AiryApprox c (s ^ 2 / (4 * β)) (η + α * s / (2 * β)) (α ^ 2 / (4 * β)) j a' b' εG)
    (hor1 : ∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 η 0 (j + m) a' b' εo)
    (hor2 : ∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) a' b' εo)
    (hN : ∀ m : ℝ, 0 ≤ m → m ≤ 2 * (1 + s * K / g) → m * (B / (s * 2 ^ N)) ≤ ε1)
    (hεo : εo ≤ ε1 * (2 * Real.pi * g) /
      ((2 * (1 + s * K / g) + 1) * (∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1))) :
    ∃ V : ℂ, ‖(∫ y in (0 : ℝ)..K, lbTerm c η j α s β w y) - V‖ ≤
      8 * ε1 + 2 * (B * K / (2 * β * w)) + 4 * (B * K / (2 * β * w')) +
        2 * (B * (2 * g / s) * (4 / Real.sqrt β)) +
        Real.sqrt (Real.pi / (2 * Real.pi * β)) * εG := by
  obtain ⟨q1, q2, q3, q4, o01, o12, o23, o34, o4K, P1, P2, P3, P4, P5, nA, n1, n2, nE,
    zA, bA, zC, bC, zE, bE, V, hV⟩ :=
    lb_large_beta_hp c η j α s β w w' g K B εG εo N hs hβ hw.le hw' hg hK hB0 hεG hεo0 hB1 hB2
      hG hor1 hor2
  refine ⟨V, hV.trans ?_⟩
  have hwd : 0 < 2 * β * w := by positivity
  have hwd' : 0 < 2 * β * w' := by positivity
  have hq1K : q1 ≤ K := o12.trans (o23.trans (o34.trans o4K))
  have hq2K : q2 ≤ K := o23.trans (o34.trans o4K)
  have hq3K : q3 ≤ K := o34.trans o4K
  have q2n : 0 ≤ q2 := o01.trans o12
  have q3n : 0 ≤ q3 := q2n.trans o23
  have q4n : 0 ≤ q4 := q3n.trans o34
  have hmax : ∀ x y : ℝ, 0 ≤ x → x ≤ K → 0 ≤ y → y ≤ K → max |x| |y| ≤ K := fun x y hx hxK hy hyK => by
    rw [abs_of_nonneg hx, abs_of_nonneg hy]; exact max_le hxK hyK
  have hmax0 : ∀ x y : ℝ, 0 ≤ max |x| |y| := fun x y => (abs_nonneg x).trans (le_max_left _ _)
  have sA := sweep_piece_bound B (q1 - 0) (2 * β * w) (-(α + s * q1)) s (max |q1| |0|) εo g K ε1 N nA
    hB0 (by linarith) (by linarith) hwd hg hs (hmax0 _ _) (hmax q1 0 o01 hq1K le_rfl hK) hεo0 hε1 hN hεo
    (by
      rcases o01.eq_or_lt with h | h
      · exact Or.inl ⟨zA h, by linarith⟩
      · exact Or.inr ⟨(bA h).1, (bA h).2, by have := P1 h; linarith⟩)
  have sC1 := sweep_piece_bound B (q3 - q2) (2 * β * w') (α + s * q2) s (max |q2| |q3|) εo g K ε1 N n1
    hB0 (by linarith) (by linarith) hwd' hg hs (hmax0 _ _) (hmax q2 q3 q2n hq2K q3n hq3K) hεo0 hε1 hN hεo
    (by
      rcases o23.eq_or_lt with h | h
      · exact Or.inl ⟨(zC h).1, by linarith⟩
      · exact Or.inr ⟨(bC h).1, (bC h).2.1, (P3 h).1⟩)
  have sC2 := sweep_piece_bound B (q3 - q2) (2 * β * w') (2 * β * w - (α + s * q3)) s (max |q3| |q2|) εo g K ε1 N n2
    hB0 (by linarith) (by linarith) hwd' hg hs (hmax0 _ _) (hmax q3 q2 q3n hq3K q2n hq2K) hεo0 hε1 hN hεo
    (by
      rcases o23.eq_or_lt with h | h
      · exact Or.inl ⟨(zC h).2, by linarith⟩
      · exact Or.inr ⟨(bC h).2.2.1, (bC h).2.2.2, by have := (P3 h).2; linarith⟩)
  have sE := sweep_piece_bound B (K - q4) (2 * β * w) (α + s * q4 - 2 * β * w) s (max |q4| |K|) εo g K ε1 N nE
    hB0 (by linarith) (by linarith) hwd hg hs (hmax0 _ _) (hmax q4 K q4n o4K hK le_rfl) hεo0 hε1 hN hεo
    (by
      rcases o4K.eq_or_lt with h | h
      · exact Or.inl ⟨zE h, by linarith⟩
      · exact Or.inr ⟨(bE h).1, (bE h).2, by have := P5 h; linarith⟩)
  have hsq : 0 < Real.sqrt β := Real.sqrt_pos.2 hβ
  have c1 : B * (q2 - q1) * (4 / Real.sqrt β) ≤ B * (2 * g / s) * (4 / Real.sqrt β) :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left P2 hB0) (by positivity)
  have c2 : B * (q4 - q3) * (4 / Real.sqrt β) ≤ B * (2 * g / s) * (4 / Real.sqrt β) :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left P4 hB0) (by positivity)
  have rem : B * (q3 - q2) * (2 / (2 * β * w')) ≤ 2 * (B * K / (2 * β * w')) := by
    have : B * (q3 - q2) * (2 / (2 * β * w')) = 2 * (B * (q3 - q2) / (2 * β * w')) := by ring
    rw [this]
    have : B * (q3 - q2) / (2 * β * w') ≤ B * K / (2 * β * w') :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (by linarith) hB0) hwd'.le
    linarith
  linarith

/-- **Large-β lemma for `θ < 0`, existence form.**  For every target `δ`, under the regime hypothesis
`10 B K ≤ δ · (2βw)`, there are oracle accuracies `εG, εo > 0` and a depth `N` such that the Airy
oracles at those accuracies yield the integral to within `δ`. -/
theorem lb_large_beta_exists (c η : ℝ) (j : ℕ) (α s β w K B δ : ℝ)
    (hs : 0 < s) (hβ : 0 < β) (hw : 0 < w) (hK : 0 ≤ K) (hB0 : 0 ≤ B) (hδ : 0 < δ)
    (hreg : 10 * B * K ≤ δ * (2 * β * w)) :
    ∃ (N : ℕ) (εG εo : ℝ), 0 < εG ∧ 0 < εo ∧ (
      (∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B) →
      (∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B) →
      (∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' →
        AiryApprox c (s ^ 2 / (4 * β)) (η + α * s / (2 * β)) (α ^ 2 / (4 * β)) j a' b' εG) →
      (∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
        AiryApprox c 0 η 0 (j + m) a' b' εo) →
      (∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
        AiryApprox c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) a' b' εo) →
      ∃ V : ℂ, ‖(∫ y in (0 : ℝ)..K, lbTerm c η j α s β w y) - V‖ ≤ δ) := by
  have hsq : 0 < Real.sqrt β := Real.sqrt_pos.2 hβ
  set ε1 := δ / 40 with hε1d
  have hε1 : 0 < ε1 := by positivity
  set g := δ * s * Real.sqrt β / (80 * B + 1) with hgd
  have hg : 0 < g := by positivity
  set w' := (10 * B * K + 1) / (δ * β) with hw'd
  have hw' : 0 < w' := by positivity
  set σG := Real.sqrt (Real.pi / (2 * Real.pi * β)) with hσG
  have hσG0 : 0 ≤ σG := Real.sqrt_nonneg _
  set εG := δ / (5 * (σG + 1)) with hεGd
  have hεG : 0 < εG := by positivity
  obtain ⟨N0, hN0⟩ := sweep_N_exists B s (2 * (1 + s * K / g)) ε1 hB0 hs hε1
  set N := N0
  set εo := ε1 * (2 * Real.pi * g) /
      ((2 * (1 + s * K / g) + 1) * (∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1)) with hεod
  have hS : 0 ≤ ∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k :=
    Finset.sum_nonneg (fun k _ => by positivity)
  have hεo : 0 < εo := by positivity
  refine ⟨N, εG, εo, hεG, hεo, fun hB1 hB2 hG hor1 hor2 => ?_⟩
  have key := lb_large_beta_final c η j α s β w w' g K B εG εo ε1 N hs hβ hw hw' hg hK hB0 hεG.le
    hεo.le hε1 hB1 hB2 hG hor1 hor2 (fun m hm hmn => hN0 N le_rfl m hm hmn) le_rfl
  obtain ⟨V, hV⟩ := key
  refine ⟨V, hV.trans ?_⟩
  have t1 : 8 * ε1 = δ / 5 := by rw [hε1d]; ring
  have t2 : 2 * (B * K / (2 * β * w)) ≤ δ / 5 := by
    have : B * K / (2 * β * w) ≤ δ / 10 := by
      rw [div_le_iff₀ (by positivity)]; linarith
    linarith
  have t3 : 4 * (B * K / (2 * β * w')) ≤ δ / 5 := by
    have h2 : 2 * β * w' = 2 * (10 * B * K + 1) / δ := by
      rw [hw'd]; field_simp
    rw [h2]
    have : B * K / (2 * (10 * B * K + 1) / δ) ≤ δ / 20 := by
      rw [div_le_iff₀ (by positivity)]
      have : δ / 20 * (2 * (10 * B * K + 1) / δ) = (10 * B * K + 1) / 10 := by field_simp; ring
      rw [this]; linarith
    linarith
  have t4 : 2 * (B * (2 * g / s) * (4 / Real.sqrt β)) ≤ δ / 5 := by
    have : 2 * (B * (2 * g / s) * (4 / Real.sqrt β)) = 16 * B * (δ / (80 * B + 1)) := by
      rw [hgd]; field_simp; ring
    rw [this]
    have h80 : 0 < 80 * B + 1 := by positivity
    rw [mul_div_assoc', div_le_div_iff₀ h80 (by norm_num : (0 : ℝ) < 5)]
    nlinarith [mul_nonneg hB0 hδ.le]
  have t5 : σG * εG ≤ δ / 5 := by
    rw [hεGd, mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num : (0 : ℝ) < 5)]
    nlinarith [mul_nonneg hσG0 hδ.le]
  linarith

end ThreeTen