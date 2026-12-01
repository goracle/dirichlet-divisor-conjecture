import DirichletDivisor.Sladkey.SurvSpineIter2

set_option linter.style.whitespace false

/-!
# Sladkey: entry combinatorics for `hex` (Stern–Brocot descent)

* `sb_descent` : if a primitive vector `(a, b)` equals `α u₁ + β u₂` with `α, β ≥ 1` for a Farey
  pair `F = (u₁, u₂)`, then some node `F.walk l` has `(a, b)` as its mediant vector.  (No `det`
  is needed: if `α = β` then `α ∣ gcd a b = 1`.)
* `m_child_ge`, `walk_m_ge` : the smaller product `m` never decreases down the tree.
* `path_exists_of_small` : if every prefix node of a Farey path satisfies `Q`, and every real path
  node satisfying `Q` is a branch, then the path exists in the real tree.
-/

namespace DirichletDivisor
namespace Sladkey

theorem sb_descent : ∀ (N : ℕ) (F : Farey) (α β a b : ℕ), α + β ≤ N →
    a = α * F.a1 + β * F.a2 → b = α * F.b1 + β * F.b2 → 1 ≤ α → 1 ≤ β → Nat.Coprime a b →
    ∃ l : List Bool, (F.walk l).a1 + (F.walk l).a2 = a ∧ (F.walk l).b1 + (F.walk l).b2 = b := by
  intro N
  induction N with
  | zero =>
    intro F α β a b hN _ _ hα hβ _
    omega
  | succ N ih =>
    intro F α β a b hN ha hb hα hβ hcop
    rcases lt_trichotomy α β with hlt | heq | hgt
    · obtain ⟨δ, hδ⟩ := Nat.exists_eq_add_of_le hlt.le
      subst hδ
      have ha' : a = α * (F.a1 + F.a2) + δ * F.a2 := by rw [ha]; ring
      have hb' : b = α * (F.b1 + F.b2) + δ * F.b2 := by rw [hb]; ring
      obtain ⟨l, hl1, hl2⟩ := ih F.rightChild α δ a b (by omega) ha' hb' hα (by omega) hcop
      exact ⟨true :: l, hl1, hl2⟩
    · have ha2 : a = α * (F.a1 + F.a2) := by rw [ha, ← heq]; ring
      have hb2 : b = α * (F.b1 + F.b2) := by rw [hb, ← heq]; ring
      have h1 : α ∣ a := ⟨F.a1 + F.a2, ha2⟩
      have h2 : α ∣ b := ⟨F.b1 + F.b2, hb2⟩
      have hg : α ∣ Nat.gcd a b := Nat.dvd_gcd h1 h2
      have hg1 : Nat.gcd a b = 1 := hcop
      rw [hg1] at hg
      have hα1 : α = 1 := Nat.dvd_one.mp hg
      refine ⟨[], ?_, ?_⟩
      · show F.a1 + F.a2 = a
        rw [ha2, hα1]; ring
      · show F.b1 + F.b2 = b
        rw [hb2, hα1]; ring
    · obtain ⟨δ, hδ⟩ := Nat.exists_eq_add_of_le hgt.le
      subst hδ
      have ha' : a = δ * F.a1 + β * (F.a1 + F.a2) := by rw [ha]; ring
      have hb' : b = δ * F.b1 + β * (F.b1 + F.b2) := by rw [hb]; ring
      obtain ⟨l, hl1, hl2⟩ := ih F.leftChild δ β a b (by omega) ha' hb' (by omega) hβ hcop
      exact ⟨false :: l, hl1, hl2⟩

theorem m_child_ge (F : Farey) (x : Bool) : F.m ≤ (F.child x).m := by
  cases x
  · show F.m ≤ F.leftChild.m
    unfold Farey.m
    rw [Farey.leftChild_p, Farey.leftChild_q]
    exact min_le_min le_rfl F.q_lt_D.le
  · show F.m ≤ F.rightChild.m
    unfold Farey.m
    rw [Farey.rightChild_q, Farey.rightChild_p]
    exact min_le_min F.p_lt_D.le le_rfl

theorem walk_m_ge : ∀ (l : List Bool) (F : Farey), F.m ≤ (F.walk l).m := by
  intro l
  induction l with
  | nil => intro F; exact le_rfl
  | cons x l ih =>
    intro F
    rw [Farey.walk_cons]
    exact (m_child_ge F x).trans (ih (F.child x))

/-- A Farey path all of whose prefix nodes satisfy `Q` exists in the real tree, provided every
real path node satisfying `Q` is a branch. -/
theorem path_exists_of_small (n C : ℕ) (N0 : Node) (Q : Farey → Prop)
    (hbr : ∀ (l : List Bool) (M : Node), pathNode n C N0 l = some M → Q M.F →
      ∃ (w : ℕ) (L R : Node), step n C M = .branch w L R) :
    ∀ (l : List Bool), (∀ r, r <+: l → Q (N0.F.walk r)) → ∃ M, pathNode n C N0 l = some M := by
  intro l
  induction l using List.reverseRecOn with
  | nil =>
    intro _
    exact ⟨N0, pathNode_nil n C N0⟩
  | append_singleton l' x ih =>
    intro hQ
    obtain ⟨P, hP⟩ := ih (fun r hr => hQ r (hr.trans (List.prefix_append _ _)))
    have hPF : P.F = N0.F.walk l' := pathNode_F n C l' N0 P hP
    have hQP : Q P.F := by
      rw [hPF]
      exact hQ l' (List.prefix_append _ _)
    obtain ⟨w, L, R, hs⟩ := hbr l' P hP hQP
    refine ⟨cond x R L, ?_⟩
    rw [pathNode_append n C l' [x] N0 P hP, pathNode_cons_branch n C P L R x [] w hs,
      pathNode_nil]

end Sladkey
end DirichletDivisor
