module

public import DirichletDivisor.FrequencyLocalized.Lemma55LargeBand
public import DirichletDivisor.FrequencyLocalized.AiryI2Mass

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.5, `β ≤ L`: a weighted family of integrals

The small-β counterpart of `lemma55_large_band_family`: each member is evaluated by
`lemma55_small_beta_abs_closed` (cut points `lo, hi` chosen per member), and the weighted sum is
evaluated up to `Σ ‖wt i‖ · err i` by `approx_weighted_sum`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem lemma55_small_beta_family {ι : Type*} (s : Finset ι)
    (cf η4f η3f η0f α1f θf βf wf δf K1f εf : ι → ℝ) (jf Rf mf Pf Tf Nf : ι → ℕ) (wt : ι → ℂ)
    (hθ1 : ∀ i ∈ s, |θf i| = 1) (hK : ∀ i ∈ s, 0 ≤ K1f i) (hw : ∀ i ∈ s, 0 ≤ wf i)
    (hδ1 : ∀ i ∈ s, 1 ≤ δf i) (hP : ∀ i ∈ s, 0 < Pf i) (hε : ∀ i ∈ s, 0 < εf i)
    (hPK : ∀ i ∈ s, K1f i / (Pf i : ℝ) ≤ δf i)
    (hT : ∀ i ∈ s, 4 * Real.pi * |βf i| * (wf i) ^ 2 ≤ (Tf i : ℝ) + 1)
    (hN : ∀ i ∈ s, 4 * Real.pi * (δf i + 2 * |βf i| * wf i) ≤ (Nf i : ℝ) + 1) :
    ∃ lo hi : ι → ℝ, ∃ v : ℂ,
      ‖(∑ i ∈ s, wt i * ∫ y in (0:ℝ)..(K1f i),
            ((y : ℂ) ^ (jf i) * airyPhase (cf i) (η4f i) (η3f i) (η0f i) y) *
              ∫ x in (0 : ℝ)..(wf i), quadPhase (α1f i - θf i * y) (βf i) (x : ℂ)) - v‖ ≤
        ∑ i ∈ s, ‖wt i‖ *
          (i1RegionErr (α1f i) (θf i) (βf i) (wf i) (δf i) 0 (lo i) (jf i) (Rf i) (mf i) (Pf i) +
            i2RegionErr (βf i) (wf i) (α1f i) (-θf i) (K1f i) (δf i + 2 * |βf i| * wf i) (εf i)
              (jf i) (Tf i) (Nf i) (hi i - lo i) +
            i1RegionErr (α1f i) (θf i) (βf i) (wf i) (δf i) (hi i) (K1f i) (jf i) (Rf i) (mf i)
              (Pf i)) := by
  classical
  have hb : ∀ i ∈ s, ∃ lo hi : ℝ, ∃ v : ℂ,
      ‖(∫ y in (0:ℝ)..(K1f i), ((y : ℂ) ^ (jf i) * airyPhase (cf i) (η4f i) (η3f i) (η0f i) y) *
            ∫ x in (0 : ℝ)..(wf i), quadPhase (α1f i - θf i * y) (βf i) (x : ℂ)) - v‖ ≤
        i1RegionErr (α1f i) (θf i) (βf i) (wf i) (δf i) 0 lo (jf i) (Rf i) (mf i) (Pf i) +
          i2RegionErr (βf i) (wf i) (α1f i) (-θf i) (K1f i) (δf i + 2 * |βf i| * wf i) (εf i)
            (jf i) (Tf i) (Nf i) (hi - lo) +
          i1RegionErr (α1f i) (θf i) (βf i) (wf i) (δf i) hi (K1f i) (jf i) (Rf i) (mf i) (Pf i) := by
    intro i hi
    obtain ⟨lo, hi', _, _, _, _, v, hv⟩ := lemma55_small_beta_abs_closed (cf i) (η4f i) (η3f i)
      (η0f i) (α1f i) (θf i) (βf i) (wf i) (δf i) (K1f i) (εf i) (jf i) (Rf i) (mf i) (Pf i)
      (Tf i) (Nf i) (hθ1 i hi) (hK i hi) (hw i hi) (hδ1 i hi) (hP i hi) (hε i hi) (hPK i hi)
      (hT i hi) (hN i hi)
    exact ⟨lo, hi', v, hv⟩
  choose! lo hi v hv using hb
  exact ⟨lo, hi, approx_weighted_sum s _ wt _ (fun i hi' => ⟨v i, hv i hi'⟩)⟩

/-- Bridge: `quadOuterTermLin` is the `airyPhase c 0 η 0` form used by the small-β lemma. -/
theorem quadOuterTermLin_eq_airyPhase (η α β θ c w : ℝ) (j : ℕ) (y : ℝ) :
    quadOuterTermLin η α β θ c w j y =
      ((y : ℂ) ^ j * airyPhase c 0 η 0 y) *
        ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ) := by
  unfold quadOuterTermLin airyPhase
  congr 3
  push_cast
  ring

end ThreeTen
end DirichletDivisor
