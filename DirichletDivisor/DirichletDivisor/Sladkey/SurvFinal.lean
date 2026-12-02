import DirichletDivisor.Sladkey.SurvRightEntry
import DirichletDivisor.Sladkey.SurvLeftEntry
import DirichletDivisor.Sladkey.SurvRoot
import DirichletDivisor.Sladkey.SurvAssemble
import DirichletDivisor.Sladkey.SurvCtxWideG
import DirichletDivisor.Sladkey.SurvLeftEntryWide
import DirichletDivisor.Sladkey.SurvRightEntryWide
import DirichletDivisor.Sladkey.MainRoot

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: `Surv` and (DL) proved; `hDL` removed from `sladkey_total_theta_root`

* `hbr_of_roots`  : every path node `M` in `A` (`m ≤ c t`, `D ≤ 9 c t`) below a root is a branch.
  Case on the last step of the path: no step (the root itself, `root_branch`), a left step
  (`LCtxG 1`, `left_branch_of_lctxG`), a right step (`RCtxG 1`, `right_branch_of_rctxG`);
  `path_ctxG` supplies the chain contexts.
* `hDL_of_roots`  : `Surv` (`surv_of_branch`) and then (DL) (`hDL_of_survival`).
* `sladkey_total_theta_root_surv` : `sladkey_total_theta_root` with the cited hypothesis `hDL`
  replaced by the single size hypothesis `c ≤ 1 / 10000`.  Still cited: the `φ`/`hwork`
  lower-bound inputs.
-/

namespace DirichletDivisor
namespace Sladkey

theorem hbr_of_roots (n C : ℕ) (hC : C = 10) (root : ℕ → Node) (rs : Finset ℕ)
    (hn6 : ∀ s ∈ rs, 1000000 ≤ n) (hRD : ∀ s ∈ rs, RootData n (root s))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc0 : 0 ≤ c) (hc : c ≤ 1 / 10000) :
    ∀ s ∈ rs, ∀ (l : List Bool) (M : Node), pathNode n C (root s) l = some M →
      ((M.F.m : ℝ) ≤ c * t ∧ (M.F.D : ℝ) ≤ 9 * (c * t)) →
      ∃ (w : ℕ) (L R : Node), step n C M = .branch w L R := by
  intro s hs l
  have hn6s := hn6 s hs
  have hn : 0 < n := by omega
  induction l using List.reverseRecOn with
  | nil =>
    intro M hM hsm
    rw [pathNode_nil] at hM
    cases hM
    have hDEnd : ((root s).F.D : ℝ) ≤ 9 * c * t := by
      rw [mul_assoc]
      exact hsm.2
    exact root_branch n C hC hn (root s) (hRD s hs) t c ht ht3 hc hsm.1 hDEnd
  | append_singleton l' x _ =>
    intro M hM hsm
    obtain ⟨hI, hp, hq, hD, hL0, hR0, hLx, hRx⟩ :=
      path_ctxG n C hC (root s) (hRD s hs) (l' ++ [x]) M hM
    have hDEnd : (M.F.D : ℝ) ≤ 9 * c * t := by
      rw [mul_assoc]
      exact hsm.2
    cases x
    · exact left_branch_of_lctxG n C hC hn6s M (hLx l' rfl) t c ht ht3 hc0 hc hsm.1 hDEnd
    · exact right_branch_of_rctxG n C hC hn6s M (hRx l' rfl) t c ht ht3 hc0 hc hsm.1 hDEnd

theorem hDL_of_roots (n C : ℕ) (hC : C = 10) (root : ℕ → Node)
    (hroot : ∀ s, (root s).F = rootS s) (rs : Finset ℕ) (F : ℕ)
    (hn6 : ∀ s ∈ rs, 1000000 ≤ n) (hRD : ∀ s ∈ rs, RootData n (root s))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc0 : 0 ≤ c) (hc : c ≤ 1 / 10000) :
    ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s), c * t < ((nodeF (s, l)).D : ℝ) :=
  hDL_of_survival n C root rs F t c
    (surv_of_branch n C root hroot rs F t c (hbr_of_roots n C hC root rs hn6 hRD t c ht ht3 hc0 hc))


/-- Wide-root counterpart: the lineage geometry only needs s+1 ≤ t/10. -/
theorem hbr_of_roots_wide
    (n C : ℕ) (hC : C = 10) (root : ℕ → Node) (rs : Finset ℕ)
    (hn6 : ∀ s ∈ rs, 1000000 ≤ n)
    (hRD : ∀ s ∈ rs, RootDataWide n (root s))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc : c ≤ 1 / 10000) :
    ∀ s ∈ rs, ∀ (l : List Bool) (M : Node),
      pathNode n C (root s) l = some M →
      ((M.F.m : ℝ) ≤ c * t ∧ (M.F.D : ℝ) ≤ 9 * (c * t)) →
      ∃ (w : ℕ) (L R : Node), step n C M = .branch w L R := by
  intro s hs l
  have hn6s := hn6 s hs
  have hn : 0 < n := by omega
  induction l using List.reverseRecOn with
  | nil =>
      intro M hM hsm
      rw [pathNode_nil] at hM
      cases hM
      have hDEnd : ((root s).F.D : ℝ) ≤ 9 * c * t := by
        rw [mul_assoc]
        exact hsm.2
      exact root_branch_wide n C hC hn (root s) (hRD s hs)
        t c ht ht3 hc hsm.1 hDEnd
  | append_singleton l' x _ =>
      intro M hM hsm
      obtain ⟨hI, hp, hq, hD, hL0, hR0, hLx, hRx⟩ :=
        path_ctxG_wide n C hC (root s) (hRD s hs) (l' ++ [x]) M hM
      have hDEnd : (M.F.D : ℝ) ≤ 9 * c * t := by
        rw [mul_assoc]
        exact hsm.2
      cases x
      · exact left_branch_of_lctxWideG n C hC hn6s M (hLx l' rfl)
          t c ht ht3 hc0 hc hsm.1 hDEnd
      · exact right_branch_of_rctxWideG n C hC hn6s M (hRx l' rfl)
          t c ht ht3 hc0 hc hsm.1 hDEnd

/-- The determinant lower bound follows from wide root data on every root. -/
theorem hDL_of_roots_wide
    (n C : ℕ) (hC : C = 10) (root : ℕ → Node)
    (hroot : ∀ s, (root s).F = rootS s)
    (rs : Finset ℕ) (F : ℕ)
    (hn6 : ∀ s ∈ rs, 1000000 ≤ n)
    (hRD : ∀ s ∈ rs, RootDataWide n (root s))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc : c ≤ 1 / 10000) :
    ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s),
      c * t < ((nodeF (s, l)).D : ℝ) :=
  hDL_of_survival n C root rs F t c
    (surv_of_branch n C root hroot rs F t c
      (hbr_of_roots_wide n C hC root rs hn6 hRD t c ht ht3 hc0 hc))

theorem sladkey_total_theta_root_surv (n C F : ℕ) (hC : C = 10) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (Wv Hv C1 C2 X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ) (hrs : rs0 ⊆ Finset.Icc 1 R)
    (Nn : ℕ) (t c c' : ℝ) (hn : (n : ℝ) = t ^ 3) (hn3 : 3 ≤ n) (ht : 0 < t) (hc : 0 < c) (hc4 : c ≤ 1 / 10000)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (ht6 : 6 ≤ t) (hcR : c' * t + 1 ≤ t / 10000)
    (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn) (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hX2pos : ∀ s ∈ rs0, 0 < X2 s)
    (hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ rs0, Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : ∀ s ∈ rs0, C1 s = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 s)
    (hC2 : ∀ s ∈ rs0, C2 s = s * X2 s + Y2 s)
    (hW : ∀ s ∈ rs0, (Wv s : ℤ) = ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (Hv s : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
      ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (X : ℕ) (hX256 : 256 ≤ X) (c₀ κ₀ : ℝ) (hc₀ : 0 < c₀) (hκ₀ : 0 ≤ κ₀)
    (hXt : c₀ * t ≤ (X : ℝ)) (hXt2 : t ≤ (X : ℝ) ^ 2)
    (φ : (Σ _ : ℕ, ℕ) → ℕ × List Bool)
    (hφ : ∀ y ∈ Vc X, (φ y).1 ∈ posRoots Wv Hv rs0 ∧
      (φ y).2 ∈ fbP n C F (mkRoot (φ y).1 (Wv (φ y).1) (Hv (φ y).1) (C1 (φ y).1) (C2 (φ y).1)))
    (hφy : ∀ y ∈ Vc X, (spineIdx (nodeF (φ y))).1 = y)
    (hwork : ∀ y ∈ Vc X, κ₀ * Real.sqrt t * gI y ≤
      (nodeWork n C (fun s => mkRoot s (Wv s) (Hv s) (C1 s) (C2 s)) (φ y) : ℝ)) :
    (κ₀ * Real.sqrt c₀ / 96) * t * Real.log n ≤
        ∑ s ∈ rs0, ((run n C F (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))).work : ℝ) ∧
    (∑ s ∈ rs0, ((run n C F (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) * ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) +
        (7 / 6 * (9.6 / (c * Real.sqrt 7))) * t * Real.log n := by
  have hn0 : 0 < n := by omega
  -- size facts for a root `s ≤ R`
  have hst : ∀ s ∈ rs0, (s : ℝ) + 1 ≤ t / 10000 := by
    intro s hs
    have h1 : s ≤ R := (Finset.mem_Icc.mp (hrs hs)).2
    have h2 : (s : ℝ) ≤ R := by exact_mod_cast h1
    linarith
  have hn6 : ∀ s ∈ rs0, 1000000 ≤ n := by
    intro s hs
    have h1 : 1 ≤ s := (Finset.mem_Icc.mp (hrs hs)).1
    have h2 : (1 : ℝ) ≤ s := by exact_mod_cast h1
    have h3 := hst s hs
    have h4 : (20000 : ℝ) ≤ t := by linarith
    have h5 : (20000 : ℝ) ^ 3 ≤ t ^ 3 := pow_le_pow_left₀ (by norm_num) h4 3
    have h6 : (1000000 : ℝ) ≤ n := by rw [hn]; norm_num at h5; linarith
    exact_mod_cast h6
  have hRD : ∀ s ∈ posRoots Wv Hv rs0,
      RootData n (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s)) := by
    intro s hs
    obtain ⟨hs0, hW0, hH0⟩ := Finset.mem_filter.mp hs
    have h1 : 1 ≤ s := (Finset.mem_Icc.mp (hrs hs0)).1
    have h2 : (1 : ℝ) ≤ s := by exact_mod_cast h1
    have h3 := hst s hs0
    have h5 : (s : ℝ) * s * (s + 1) ≤ (n : ℝ) := by
      have ha : (s : ℝ) * s * (s + 1) ≤ ((s : ℝ) + 1) ^ 3 := by nlinarith
      have hb : ((s : ℝ) + 1) ^ 3 ≤ (t / 10000) ^ 3 :=
        pow_le_pow_left₀ (by positivity) h3 3
      have hc3 : (t / 10000) ^ 3 ≤ t ^ 3 :=
        pow_le_pow_left₀ (by positivity) (by linarith) 3
      rw [hn]; linarith
    refine ⟨s, Wv s, Hv s, C1 s, C2 s, Y5 s, X2 s, Y2 s, t, h1, ht6, hn, h3, hX2 s hs0,
      hX2pos s hs0, hY2 s hs0, hY5 s hs0, hC1 s hs0, hC2 s hs0, hW s hs0, hH s hs0, hW0, hH0,
      ?_, rfl⟩
    exact_mod_cast h5
  have hDL : ∀ s ∈ posRoots Wv Hv rs0, ∀ l ∈ fbP n C F (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s)),
      c * t < ((nodeF (s, l)).D : ℝ) :=
    hDL_of_roots n C hC (fun s => mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))
      (fun s => mkRoot_F _ _ _ _ _) (posRoots Wv Hv rs0) F
      (fun s hs => hn6 s (Finset.mem_filter.mp hs).1) hRD t c ht hn hc.le hc4
  exact sladkey_total_theta_root n C F hC hF hF1 Wv Hv C1 C2 X2 Y2 Y5 rs0 R hrs Nn t c c' hn hn3
    ht hc hR0 hRt ht6 hcR hN hNn hNn2 hX2 hX2pos hY2 hY5 hC1 hC2 hW hH hDL X hX256 c₀ κ₀ hc₀ hκ₀
    hXt hXt2 φ hφ hφy hwork

end Sladkey
end DirichletDivisor
