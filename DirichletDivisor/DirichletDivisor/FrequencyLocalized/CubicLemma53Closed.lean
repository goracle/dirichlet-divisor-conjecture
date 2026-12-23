module

public import DirichletDivisor.FrequencyLocalized.CubicWeightBounds

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.3 with closed parameters: the near/far dichotomy

For `n = s + 1` pole terms and every `t`, with `s + 1 ≤ l + 1`:

* if `|t| ≤ 2l+2`: the near evaluation with `N` pieces and Taylor degree `T`;
* otherwise `|t| > 2l+2 ≥ 2(s+1)` and the far evaluation applies.

In both cases `(K, D, e)` satisfy the closed size bounds `nearKb / nearDb / nearEb`, with
`Λ = nearLam` resp. `farLam` (explicit in `s, l, T, N, M, η`).
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem lemma53_closed (s l T N : ℕ) (hs1 : 1 ≤ s) (hsl : s + 1 ≤ l + 1) (hT23 : 23 ≤ T)
    (hNdef : N = 4 * l + 4) (a b t w z R M : ℝ) (hwz : w ≤ z) (hz : z - w ≤ 2)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (hR0 : 0 ≤ R) (hR1 : R ≤ 1)
    (hM1 : 1 ≤ M) (hw : |w| ≤ M) (hz' : |z| ≤ M)
    (η : ℝ) (hη : 0 < η) (hTη : 8 * ((s : ℝ) + 1) ≤ η * 2 ^ T) :
    (|t| ≤ 2 * l + 2 ∧
      ∃ K D e : ℕ, 0 < K ∧ s ≤ K ∧ K ≤ s + nearKb s (nearLam l T N η M) ∧
        D ≤ nearDb s (l + T + 1) (nearLam l T N η M) ∧
        e ≤ nearEb s (l + T + 1) (nearLam l T N η M) ∧
      ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        ∑ i ∈ range N, nearEval K s D e l T a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
          (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
          ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
          ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η) ∨
    (2 * ((s + 1 : ℕ) : ℝ) ≤ |t| ∧
      ∃ K D e : ℕ, 0 < K ∧ s + 1 ≤ K ∧ K ≤ (s + 1) + nearKb (s + 1) (farLam l η M) ∧
        D ≤ nearDb (s + 1) (l + 1) (farLam l η M) ∧
        e ≤ nearEb (s + 1) (l + 1) (farLam l η M) ∧
      ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
          farEval K (s + 1) D e l t w z (((((s + 1 : ℕ) : ℝ) - 1) / 2 : ℝ) : ℂ)
            ⌊(a - z) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ⌊(a - w) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η) := by
  by_cases hnear : |t| ≤ 2 * (l : ℝ) + 2
  · left
    refine ⟨hnear, ?_⟩
    have hN0 : 0 < N := by omega
    exact near_explicit_exists_bounded s l T hs1 hT23 a b t w z R hwz hz hnear hR hR0 hR1 η hη hTη
      N hNdef _ (le_max_left _ _)
      (nearLam_ok l T N t w z R η M hη hN0 hwz hM1 hw hz' hnear hR0 hR1)
  · right
    have hfar : 2 * ((s + 1 : ℕ) : ℝ) ≤ |t| := by
      have : (s : ℝ) + 1 ≤ (l : ℝ) + 1 := by exact_mod_cast hsl
      push_cast
      linarith [not_le.1 hnear]
    refine ⟨hfar, ?_⟩
    exact far_explicit_exists_bounded (s + 1) l (by omega) a b t w z hfar η hη _
      (le_max_left _ _) (farLam_ok l w z η M hη hM1 hw hz')

end ThreeTen
end DirichletDivisor
