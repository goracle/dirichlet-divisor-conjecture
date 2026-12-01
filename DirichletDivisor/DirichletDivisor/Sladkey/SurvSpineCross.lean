import DirichletDivisor.Sladkey.SurvCross
import DirichletDivisor.Sladkey.SurvFuel

set_option linter.style.whitespace false

/-!
# Sladkey: the first node of a spine with `n ≤ 6 D³` (step 2 of the `hex` plan, numerics)

`spineW F b k` is the `k`-th node of the left (`b = false`) or right (`b = true`) spine from `F`.

* `spineW_left_pq`, `spineW_right_pq` : along the left spine `p` is constant and `q` only grows
  (mirror on the right);
* `left_spine_cross`, `right_spine_cross` : if `400 p ≤ q` (resp. `400 q ≤ p`) at the start and
  `25 D₀³ < 4 n` (`κ₀ < 0.4 = κ*`, as in `right_block` §4), there is `j` with
  `25 D_j³ < 4 n ≤ 25 D_{j+1}³` and `390625 · D_{j+1}³ < 87808 · n`
  (i.e. `D_{j+1}³ < (28/25)³ · 4n/25 < 0.2248 n`, so `κ_{j+1} < 0.4742 ≤ 0.48`).
-/

namespace DirichletDivisor
namespace Sladkey

/-- The `k`-th node of the `b`-spine from `F`. -/
def spineW (F : Farey) (b : Bool) (k : ℕ) : Farey := F.walk (List.replicate k b)

theorem spineW_zero (F : Farey) (b : Bool) : spineW F b 0 = F := rfl

theorem spineW_succ (F : Farey) (b : Bool) (k : ℕ) :
    spineW F b (k + 1) = (spineW F b k).child b := by
  unfold spineW
  rw [List.replicate_succ', Farey.walk_append]
  rfl

theorem spineW_left_pq (F : Farey) (k : ℕ) :
    (spineW F false k).p = F.p ∧ F.q ≤ (spineW F false k).q := by
  induction k with
  | zero => exact ⟨rfl, le_refl _⟩
  | succ k ih =>
    rw [spineW_succ]
    obtain ⟨ih1, ih2⟩ := ih
    have h1 : (spineW F false k).q < (spineW F false k).D := (spineW F false k).q_lt_D
    have h2 : (spineW F false k).leftChild.q = (spineW F false k).D := rfl
    have h3 : (spineW F false k).leftChild.p = (spineW F false k).p := rfl
    show (spineW F false k).leftChild.p = F.p ∧ F.q ≤ (spineW F false k).leftChild.q
    rw [h2, h3]
    exact ⟨ih1, by omega⟩

theorem spineW_right_pq (F : Farey) (k : ℕ) :
    (spineW F true k).q = F.q ∧ F.p ≤ (spineW F true k).p := by
  induction k with
  | zero => exact ⟨rfl, le_refl _⟩
  | succ k ih =>
    rw [spineW_succ]
    obtain ⟨ih1, ih2⟩ := ih
    have h1 : (spineW F true k).p < (spineW F true k).D := (spineW F true k).p_lt_D
    have h2 : (spineW F true k).rightChild.p = (spineW F true k).D := rfl
    have h3 : (spineW F true k).rightChild.q = (spineW F true k).q := rfl
    show (spineW F true k).rightChild.q = F.q ∧ F.p ≤ (spineW F true k).rightChild.p
    rw [h2, h3]
    exact ⟨ih1, by omega⟩

theorem spineW_D_ge (F : Farey) (b : Bool) (k : ℕ) : F.D + k ≤ (spineW F b k).D := by
  have h := walk_D_ge (List.replicate k b) F
  simpa [spineW] using h

theorem cube_ratio (a b n : ℕ) (hr : 25 * a ≤ 28 * b) (hb : 25 * b ^ 3 < 4 * n) :
    390625 * a ^ 3 < 87808 * n := by
  have h5 := Nat.pow_le_pow_left hr 3
  have e1 : (25 * a) ^ 3 = 15625 * a ^ 3 := by ring
  have e2 : (28 * b) ^ 3 = 21952 * b ^ 3 := by ring
  rw [e1, e2] at h5
  linarith

/-- Generic first crossing of `4 n ≤ 25 D³` along a `b`-spine, given the one-step ratio bound. -/
theorem spine_cross_aux (F : Farey) (b : Bool) (n : ℕ) (hn : 25 * F.D ^ 3 < 4 * n)
    (hratio : ∀ j, 25 * (spineW F b (j + 1)).D ≤ 28 * (spineW F b j).D) :
    ∃ j, 25 * (spineW F b j).D ^ 3 < 4 * n ∧ 4 * n ≤ 25 * (spineW F b (j + 1)).D ^ 3 ∧
      390625 * (spineW F b (j + 1)).D ^ 3 < 87808 * n := by
  classical
  have hex : ∃ k, 4 * n ≤ 25 * (spineW F b k).D ^ 3 := by
    refine ⟨n, ?_⟩
    have h1 := spineW_D_ge F b n
    have h2 : n ≤ (spineW F b n).D := by omega
    have h3 : (spineW F b n).D ≤ (spineW F b n).D ^ 3 := Nat.le_self_pow (by norm_num) _
    have h4 := Nat.zero_le ((spineW F b n).D ^ 3)
    linarith
  have hne : Nat.find hex ≠ 0 := by
    intro h0
    have hs := Nat.find_spec hex
    rw [h0] at hs
    have e : spineW F b 0 = F := rfl
    rw [e] at hs
    exact absurd hs (not_le.2 hn)
  obtain ⟨j, hj⟩ : ∃ j, Nat.find hex = j + 1 := ⟨Nat.find hex - 1, by omega⟩
  have hlt : ¬ 4 * n ≤ 25 * (spineW F b j).D ^ 3 := Nat.find_min hex (by omega)
  have hk : 4 * n ≤ 25 * (spineW F b (j + 1)).D ^ 3 := by
    have hs := Nat.find_spec hex
    rw [hj] at hs
    exact hs
  have hlt' : 25 * (spineW F b j).D ^ 3 < 4 * n := not_le.1 hlt
  exact ⟨j, hlt', hk, cube_ratio _ _ _ (hratio j) hlt'⟩

theorem left_spine_cross (F : Farey) (n : ℕ) (hp : 0 < F.p) (h400 : 400 * F.p ≤ F.q)
    (hn : 25 * F.D ^ 3 < 4 * n) :
    ∃ j, 25 * (spineW F false j).D ^ 3 < 4 * n ∧ 4 * n ≤ 25 * (spineW F false (j + 1)).D ^ 3 ∧
      390625 * (spineW F false (j + 1)).D ^ 3 < 87808 * n := by
  apply spine_cross_aux F false n hn
  intro j
  obtain ⟨h1, h2⟩ := spineW_left_pq F j
  have hp' : 0 < (spineW F false j).p := by rw [h1]; exact hp
  have h4 : 400 * (spineW F false j).p ≤ (spineW F false j).q := by rw [h1]; omega
  have hr := left_D_ratio (spineW F false j) hp' h4
  rw [spineW_succ]
  exact hr

theorem right_spine_cross (F : Farey) (n : ℕ) (hq : 0 < F.q) (h400 : 400 * F.q ≤ F.p)
    (hn : 25 * F.D ^ 3 < 4 * n) :
    ∃ j, 25 * (spineW F true j).D ^ 3 < 4 * n ∧ 4 * n ≤ 25 * (spineW F true (j + 1)).D ^ 3 ∧
      390625 * (spineW F true (j + 1)).D ^ 3 < 87808 * n := by
  apply spine_cross_aux F true n hn
  intro j
  obtain ⟨h1, h2⟩ := spineW_right_pq F j
  have hq' : 0 < (spineW F true j).q := by rw [h1]; exact hq
  have h4 : 400 * (spineW F true j).q ≤ (spineW F true j).p := by rw [h1]; omega
  have hr := right_D_ratio (spineW F true j) hq' h4
  rw [spineW_succ]
  exact hr

end Sladkey
end DirichletDivisor
