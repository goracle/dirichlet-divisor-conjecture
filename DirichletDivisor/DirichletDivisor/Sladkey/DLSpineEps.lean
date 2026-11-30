import DirichletDivisor.Sladkey.DLSpine
import DirichletDivisor.Sladkey.Prop6Eps

set_option linter.style.whitespace false

/-!
# Sladkey: Prop. 5 on a root-started spine, `hK`/`hA` from the endpoint

`DLSpine` derives `hK`, `hA` along a spine whose endpoint `N m` has small `(m, D)`;
`Prop6Eps` consumes `hK`, `hA`.  This file composes them for a spine that starts at a root `rootS s`
(any `s ≥ 1`), so the survival argument no longer needs `hK`, `hA` as hypotheses.
-/

namespace DirichletDivisor
namespace Sladkey

/-- **Prop. 5, left, root-started**: post-strip `ε₁ ≤ ε₁(N₀) + 1`, `hK`/`hA` from the endpoint. -/
theorem left_root_eps1_post_le_of_endpoint
    (n : ℕ) (hn : 0 < n) (s : ℕ) (hs : 1 ≤ s)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (e0 : eps1 n (N 0) ≤ 13 / 2) (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j ≤ m → FireCol n (N j) → UpperOK n (strip1 n (N j)))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hst : (s : ℝ) + 1 ≤ t / 10000)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (j : ℕ) (hj : j < m) :
    eps1 n (postStrip n (N j)) ≤ eps1 n (N 0) + 1 := by
  obtain ⟨hK, hA⟩ := dl_left_root_spine_hKA_of_endpoint_all n hn s hs N S hroot0 t c ht ht3
    hst hc0 hc_small hpqEnd hmEnd hDEnd
  exact left_eps1_post_le n hn N S e0 g0 hup hK hA j hj

/-- **Prop. 5, right, root-started**: post-strip `ε₂ ≤ ε₂(N₀) + 1`, `hK`/`hA` from the endpoint. -/
theorem right_root_eps2_post_le_of_endpoint
    (n : ℕ) (hn : 0 < n) (s : ℕ) (hs : 1 ≤ s)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (e0 : eps2 n (N 0) ≤ 13 / 2) (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j ≤ m → FireRow n (N j) → UpperOKRow n (N j))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hst : (s : ℝ) + 1 ≤ t / 10000)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (j : ℕ) (hj : j < m) :
    eps2 n (postStrip n (N j)) ≤ eps2 n (N 0) + 1 := by
  obtain ⟨hK, hA⟩ := dl_right_root_spine_hKA_of_endpoint_all n hn s hs N S hroot0 t c ht ht3
    hst hc0 hc_small hqpEnd hmEnd hDEnd
  exact right_eps2_post_le n hn N S e0 g0 hup hK hA j hj

end Sladkey
end DirichletDivisor
