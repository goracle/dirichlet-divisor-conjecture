module

public import DirichletDivisor.FrequencyLocalized.CubicNearTChoice
public import DirichletDivisor.FrequencyLocalized.CubicFarRange
public import DirichletDivisor.FrequencyLocalized.CubicParamExplicit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.3 with explicit parameters (near/far dichotomy)

* **Near range** `|t| ≤ 2l+2`: `N = 4l+4` unit pieces, Taylor degree `T ≥ 23` with
  `8(s+1) ≤ η 2^T`; the only remaining hypotheses are the pole-sum parameters `ExplicitParams`.
* **Far range** `|t| ≥ 2s`: `far_regime_explicit` (halving time `1`, weight `1`).
* The two ranges cover all `t` as soon as `2l+2 ≥ 2s` (see `lemma53_range_cover`).
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- Near-range Lemma 5.3 with `N = 4l+4`, hypotheses `hT`, `hTay` discharged. -/
theorem near_explicit_range (s l T : ℕ) (hs1 : 1 ≤ s) (hT23 : 23 ≤ T)
    (a b t w z R : ℝ) (hwz : w ≤ z) (hz : z - w ≤ 2) (ht : |t| ≤ 2 * l + 2)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (hR0 : 0 ≤ R) (hR1 : R ≤ 1)
    (η : ℝ) (hη : 0 < η) (hTη : 8 * ((s : ℝ) + 1) ≤ η * 2 ^ T)
    (N K D e : ℕ) (hNdef : N = 4 * l + 4) (hKpos : 0 < K) (hsK : s ≤ K)
    (hP : ∀ k ∈ range N, ∀ i ∈ range T, ∀ j ∈ range (l + i + 1),
      ExplicitParams s ((l + i) - j + 1) (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 (((-1 : ℝ)) : ℂ)
        ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
        (η / (2 * N) / Real.exp (2 * Real.pi * |t| * (R + 1)) /
          (1 + farWeightSum (l + i) (w + (k : ℝ) * ((z - w) / N))
            (w + ((k : ℝ) + 1) * ((z - w) / N)))) K D e s) :
    ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
      ∑ i ∈ range N, nearEval K s D e l T a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
        (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
        ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
        ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
        ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η := by
  subst hNdef
  exact near_partition_explicit_T s l T hs1 a b t w z R hwz hR η hη (4 * l + 4) K D e
    (by omega) hKpos hsK
    (near_range_hT l T (by omega) t w z hwz hz ht)
    (near_hTay_of_range s l T hT23 t w z R η hwz hz ht hR0 hR1 hη hTη) hP


/-- Common `(K, D, e)` for a finite family of explicit-parameter conditions: `K` is the maximum
of the rounding requirements (and `K0`), `D` the maximum of the truncation requirements, and `e`
the maximum of the precision requirements *evaluated at that `(K, D)`*. -/
theorem explicitParams_common {ι : Type*} (G : Finset ι) (s : ℕ) (r : ι → ℕ) (ρ W : ι → ℝ)
    (τ k₀ : ι → ℂ) (η : ι → ℝ) (m : ι → ℕ) (K0 : ℕ) :
    ∃ K D e : ℕ, K0 ≤ K ∧ ∀ i ∈ G, ExplicitParams s (r i) (ρ i) (W i) (τ i) (k₀ i) (η i) K D e (m i) := by
  classical
  let kr : ι → ℕ := fun i => ⌈3 * roundConst s (r i) (W i) / η i⌉₊ + 1
  let dr : ι → ℕ := fun i =>
    m i * Nat.clog 2 ⌈1 / (tailTarget s (r i) (W i) (η i) * (1 - ρ i) * ‖τ i - k₀ i‖)⌉₊
  let K : ℕ := K0 + G.sup kr
  let D : ℕ := G.sup dr
  let er : ι → ℕ := fun i => Nat.clog 2 ⌈3 * polePolyL1 K D (r i) (τ i) (k₀ i) / η i⌉₊
  refine ⟨K, D, G.sup er, Nat.le_add_right _ _, fun i hi => ?_⟩
  unfold ExplicitParams
  exact ⟨Finset.le_sup (f := dr) hi,
    (Finset.le_sup (f := kr) hi).trans (Nat.le_add_left _ _), Finset.le_sup (f := er) hi⟩

/-- The target accuracy of the pole sums on the `k`-th near piece, derivative order `i`. -/
noncomputable def nearEta (l : ℕ) (t w z R η : ℝ) (N k i : ℕ) : ℝ :=
  η / (2 * N) / Real.exp (2 * Real.pi * |t| * (R + 1)) /
    (1 + farWeightSum (l + i) (w + (k : ℝ) * ((z - w) / N))
      (w + ((k : ℝ) + 1) * ((z - w) / N)))

/-- **Lemma 5.3, near range, with explicit pieces and Taylor degree, parameters
`(K, D, e)` produced.**  `N = 4l+4`, `T ≥ 23` with `8(s+1) ≤ η 2^T`; `(K, D, e)` are the
maxima of the explicit requirements of `ExplicitParams` over all `N · T · (l+T)` pole sums
(`ρ = (s-1)/(s+1)`, `W = 1`, halving time `s`). -/
theorem near_explicit_exists (s l T : ℕ) (hs1 : 1 ≤ s) (hT23 : 23 ≤ T)
    (a b t w z R : ℝ) (hwz : w ≤ z) (hz : z - w ≤ 2) (ht : |t| ≤ 2 * l + 2)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (hR0 : 0 ≤ R) (hR1 : R ≤ 1)
    (η : ℝ) (hη : 0 < η) (hTη : 8 * ((s : ℝ) + 1) ≤ η * 2 ^ T)
    (N : ℕ) (hNdef : N = 4 * l + 4) :
    ∃ K D e : ℕ, 0 < K ∧ s ≤ K ∧
    ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
      ∑ i ∈ range N, nearEval K s D e l T a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
        (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
        ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
        ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
        ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η := by
  classical
  obtain ⟨K, D, e, hK0, hall⟩ := explicitParams_common
    (range N ×ˢ range T ×ˢ range (l + T + 1)) s
    (fun p : ℕ × ℕ × ℕ => (l + p.2.1) - p.2.2 + 1)
    (fun _ => ((s : ℝ) - 1) / ((s : ℝ) + 1)) (fun _ => (1 : ℝ))
    (fun _ => (((-1 : ℝ)) : ℂ)) (fun _ => ((((s : ℝ) - 1) / 2 : ℝ) : ℂ))
    (fun p => nearEta l t w z R η N p.1 p.2.1) (fun _ => s) s
  refine ⟨K, D, e, by omega, hK0, ?_⟩
  refine near_explicit_range s l T hs1 hT23 a b t w z R hwz hz ht hR hR0 hR1 η hη hTη
    N K D e hNdef (by omega) hK0 ?_
  intro k hk i hi j hj
  have hmem : (k, i, j) ∈ range N ×ˢ range T ×ˢ range (l + T + 1) := by
    simp only [Finset.mem_product, Finset.mem_range] at hk hi hj ⊢
    omega
  exact hall (k, i, j) hmem

/-- The two ranges of Lemma 5.3 cover every `t` once `s ≤ l + 1`. -/
theorem lemma53_range_cover (s l : ℕ) (hsl : s ≤ l + 1) (t : ℝ) :
    |t| ≤ 2 * (l : ℝ) + 2 ∨ 2 * (s : ℝ) ≤ |t| := by
  have : 2 * (s : ℝ) ≤ 2 * (l : ℝ) + 2 := by
    have : (s : ℝ) ≤ (l : ℝ) + 1 := by exact_mod_cast hsl
    linarith
  by_cases h : |t| ≤ 2 * (l : ℝ) + 2
  · exact Or.inl h
  · exact Or.inr (by linarith [not_le.1 h])

end ThreeTen
end DirichletDivisor
