module

public import DirichletDivisor.FrequencyLocalized.QuadDyadicRegion

@[expose] public section

set_option linter.style.whitespace false

/-!
# Region A / E lemmas (route (B), brick 9)
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- **Region A** (`p = α + s y ≤ -g` throughout, `s > 0`): the window integral equals the ray form with
decreasing level `m = -p`; swept leftwards from `b`. -/
theorem regionA (c η4 η3 η0 : ℝ) (j : ℕ) (α s β w a b B εo : ℝ) (N : ℕ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hpb : α + s * b < 0)
    (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (hB : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B)
    (hor : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c η4 η3 η0 (j + m) a' b' εo) :
    ∃ n : ℕ, 1 ≤ n ∧ (3 / 2 : ℝ) ^ (n - 1) ≤ 1 + s * (b - a) / (-(α + s * b)) ∧
      ∃ V : ℂ, ‖(∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y *
          ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) - V‖ ≤
        B * (b - a) / (2 * β * w + -(α + s * b)) + n * (B / (s * 2 ^ N)) +
          n * (εo / (2 * Real.pi * (-(α + s * b))) *
            ∑ k ∈ Finset.range N, (s * (1 + max |b| |a|) / (-(α + s * b))) ^ k) := by
  have hℓ : 0 < -(α + s * b) := by linarith
  have hσ : (-s) ≠ 0 := by linarith
  have hdir : 0 ≤ (-s) * (a - b) := by nlinarith
  have hcomm : Set.uIcc b a = Set.uIcc a b := Set.uIcc_comm b a
  obtain ⟨n, hn1, hnb, V, hV⟩ := sweep_far_airy_clean c η4 η3 η0 j β w (-(α + s * b)) (-s) b a B εo N
    hℓ hσ hβ hw hdir hB0 hεo (by rw [hcomm]; exact hB)
    (fun a' b' ha' hb' hle m hm => hor a' b' (by rwa [hcomm] at ha') (by rwa [hcomm] at hb') hle m hm)
  have habs1 : |(-s)| = s := by rw [abs_neg, abs_of_pos hs]
  have habs2 : |a - b| = b - a := by rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.2 hab)]
  have hcong : ∀ y : ℝ, -(-(α + s * b) + (-s) * (y - b)) = α + s * y := by intro y; ring
  simp only [hcong, habs1, habs2, max_comm |a| |b|] at hV hnb
  refine ⟨n, hn1, hnb, ?_⟩
  exact approx_flip _ a b V _ hV

theorem airyPhaseTerm_mul_edge (c η4 η3 η0 : ℝ) (j : ℕ) (α s β w y : ℝ) :
    airyPhaseTerm c η4 η3 η0 j y * edgePhase (α + s * y) β w =
      airyPhaseTerm c η4 (η3 + s * w) (η0 + (α * w - β * w ^ 2)) j y := by
  unfold airyPhaseTerm edgePhase
  rw [mul_assoc, ← Complex.exp_add]
  congr 2
  push_cast
  ring

/-- **Region E** (`p = α + s y ≥ 2βw + g`, i.e. beyond the window): reflection turns it into the
increasing-level ray form, the edge phase being absorbed in the Airy parameters. -/
theorem regionE (c η4 η3 η0 : ℝ) (j : ℕ) (α s β w a b B εo : ℝ) (N : ℕ)
    (hs : 0 < s) (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w) (hpa : 2 * β * w < α + s * a)
    (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (hB : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c η4 (η3 + s * w) (η0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hor : ∀ a' b' : ℝ, a' ∈ Set.uIcc a b → b' ∈ Set.uIcc a b → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c η4 (η3 + s * w) (η0 + (α * w - β * w ^ 2)) (j + m) a' b' εo) :
    ∃ n : ℕ, 1 ≤ n ∧ (3 / 2 : ℝ) ^ (n - 1) ≤ 1 + s * (b - a) / (α + s * a - 2 * β * w) ∧
      ∃ V : ℂ, ‖(∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y *
          ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) - V‖ ≤
        B * (b - a) / (2 * β * w + (α + s * a - 2 * β * w)) + n * (B / (s * 2 ^ N)) +
          n * (εo / (2 * Real.pi * (α + s * a - 2 * β * w)) *
            ∑ k ∈ Finset.range N,
              (s * (1 + max |a| |b|) / (α + s * a - 2 * β * w)) ^ k) := by
  have hℓ : 0 < α + s * a - 2 * β * w := by linarith
  have hσ : s ≠ 0 := hs.ne'
  have hdir : 0 ≤ s * (b - a) := by nlinarith
  obtain ⟨n, hn1, hnb, V, hV⟩ := sweep_far_airy_clean c η4 (η3 + s * w) (η0 + (α * w - β * w ^ 2)) j β w
    (α + s * a - 2 * β * w) s a b B εo N hℓ hσ hβ hw hdir hB0 hεo hB hor
  have habs1 : |s| = s := abs_of_pos hs
  have habs2 : |b - a| = b - a := abs_of_nonneg (sub_nonneg.2 hab)
  simp only [habs1, habs2] at hV hnb
  refine ⟨n, hn1, hnb, V, ?_⟩
  have hcong : ∀ y : ℝ, airyPhaseTerm c η4 η3 η0 j y * ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ) =
      airyPhaseTerm c η4 (η3 + s * w) (η0 + (α * w - β * w ^ 2)) j y *
        ∫ x in (0 : ℝ)..w, quadPhase (-((α + s * a - 2 * β * w) + s * (y - a))) β (x : ℂ) := by
    intro y
    rw [window_reflect (α + s * y) β w, ← airyPhaseTerm_mul_edge c η4 η3 η0 j α s β w y]
    have : 2 * β * w - (α + s * y) = -((α + s * a - 2 * β * w) + s * (y - a)) := by ring
    rw [this]; ring
  simp only [← hcong] at hV
  exact hV

/-- **Central strip** (trivial bound). -/
theorem regionCentral (c η4 η3 η0 : ℝ) (j : ℕ) (α s β w a b B : ℝ)
    (hab : a ≤ b) (hβ : 0 < β) (hw : 0 ≤ w)
    (hB : ∀ y ∈ Set.uIcc a b, ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B) :
    ∃ V : ℂ, ‖(∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y *
        ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ)) - V‖ ≤ B * (b - a) * (4 / Real.sqrt β) := by
  refine ⟨0, ?_⟩
  rw [sub_zero]
  have := intervalIntegral.norm_integral_le_of_norm_le_const (a := a) (b := b)
    (f := fun y => airyPhaseTerm c η4 η3 η0 j y * ∫ x in (0 : ℝ)..w, quadPhase (α + s * y) β (x : ℂ))
    (C := B * (4 / Real.sqrt β)) (fun y hy => ?_)
  · rw [abs_of_nonneg (sub_nonneg.2 hab)] at this
    linarith [this]
  · rw [Set.uIoc_of_le hab] at hy
    have hyc : y ∈ Set.uIcc a b := by
      rw [Set.uIcc_of_le hab]; exact ⟨hy.1.le, hy.2⟩
    rw [norm_mul]
    exact mul_le_mul (hB y hyc) (quad_uniform_le _ β w hβ hw) (norm_nonneg _)
      ((norm_nonneg _).trans (hB y hyc))

end ThreeTen
end DirichletDivisor
