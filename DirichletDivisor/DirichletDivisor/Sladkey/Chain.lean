module

public import DirichletDivisor.Sladkey.Upper

@[expose] public section

set_option linter.style.whitespace false

/-!
# Sladkey: the spine injection (`Lemma 1 (spines)` of `upper_bound_theorem.pdf`)

Pure Stern–Brocot combinatorics, no analysis.

* `walk F l` : the node reached from `F` by the left/right path `l` (`false` = left child).
* `walk_inj` : distinct paths from the same node reach distinct Farey pairs
  (left subtree has slopes `≥` the mediant slope, right subtree `≤`).
* `rootS s`  : the root `((s+1,1),(s,1))`; all its descendants have slopes in `[s, s+1]`,
  so different roots never share a node (`root_walk_inj`).
* `lin_aux`  : two Farey pairs sharing a vector differ by a multiple of it, hence one is a
  chain of left (resp. right) children below the other.
* `spineIdx` : the smaller-product vector `⟨b,a⟩` together with its slot (`false`/`true`).
* `spineIdx_injOn` : injective on any set of nodes that is a prefix-antichain (e.g. fallback
  leaves: a leaf has no strict descendant in the tree).
* `spineIdx_mem`, `spineIdx_m` : the index lies in `pairs N` and has `a·b = m`.
-/

namespace DirichletDivisor
namespace Sladkey

/-! ### A linear Diophantine lemma -/

theorem lin_aux (a b x y x' y' : ℕ) (h : a * y = x * b + 1) (h' : a * y' = x' * b + 1) :
    (∃ k : ℕ, x' = x + k * a ∧ y' = y + k * b) ∨ (∃ k : ℕ, x = x' + k * a ∧ y = y' + k * b) := by
  have e1 : (a : ℤ) * y = x * b + 1 := by exact_mod_cast h
  have e2 : (a : ℤ) * y' = x' * b + 1 := by exact_mod_cast h'
  have ha : (a : ℤ) ≠ 0 := by
    rintro h0
    rw [h0] at e1
    omega
  have hz : (a : ℤ) * (y' - y) = b * (x' - x) := by linear_combination e2 - e1
  have hcop : IsCoprime (a : ℤ) (b : ℤ) := ⟨y, -x, by linear_combination e1⟩
  have hm : (a : ℤ) ∣ (b : ℤ) * (x' - x) := ⟨y' - y, by linarith⟩
  have hdvd : (a : ℤ) ∣ (x' - x) := by
    first
      | exact hcop.dvd_of_dvd_mul_left hm
      | exact hcop.dvd_of_dvd_mul_right hm
      | exact hcop.dvd_of_dvd_mul_left (by rwa [mul_comm] at hm)
      | exact hcop.dvd_of_dvd_mul_right (by rwa [mul_comm] at hm)
  obtain ⟨k, hk⟩ := hdvd
  have hy : y' - y = b * k := by
    apply mul_left_cancel₀ ha
    linear_combination hz + (b : ℤ) * hk
  rcases le_total 0 k with hk0 | hk0
  · left
    lift k to ℕ using hk0
    refine ⟨k, ?_, ?_⟩ <;> zify <;> linarith
  · right
    obtain ⟨j, hj⟩ := Int.eq_ofNat_of_zero_le (neg_nonneg.mpr hk0)
    have hk2 : k = -(j : ℤ) := by linarith
    rw [hk2] at hk hy
    refine ⟨j, ?_, ?_⟩ <;> zify <;> linarith

namespace Farey

theorem ext' {F G : Farey} (h1 : F.a1 = G.a1) (h2 : F.b1 = G.b1) (h3 : F.a2 = G.a2)
    (h4 : F.b2 = G.b2) : F = G := by
  cases F; cases G; simp_all

theorem b2_pos' (F : Farey) : 0 < F.b2 := by
  by_contra h
  have h0 : F.b2 = 0 := by omega
  have hd := F.det
  rw [h0, mul_zero] at hd
  omega

theorem b3_pos' (F : Farey) : 0 < F.b3 := by
  have := F.b2_pos'
  unfold b3; omega

/-! ### Paths -/

/-- Child in direction `x` (`false` = left). -/
def child (F : Farey) : Bool → Farey
  | false => F.leftChild
  | true => F.rightChild

/-- Node reached by following the path `l` (root-first) from `F`. -/
def walk (F : Farey) (l : List Bool) : Farey := l.foldl Farey.child F

@[simp] theorem walk_nil (F : Farey) : F.walk [] = F := rfl

theorem walk_cons (F : Farey) (x : Bool) (l : List Bool) :
    F.walk (x :: l) = (F.child x).walk l := rfl

theorem walk_append (F : Farey) (l r : List Bool) :
    F.walk (l ++ r) = (F.walk l).walk r := by
  simp [walk, List.foldl_append]

theorem walk_false (k : ℕ) : ∀ F : Farey,
    (F.walk (List.replicate k false)).a1 = F.a1 ∧ (F.walk (List.replicate k false)).b1 = F.b1 ∧
    (F.walk (List.replicate k false)).a2 = F.a2 + k * F.a1 ∧
    (F.walk (List.replicate k false)).b2 = F.b2 + k * F.b1 := by
  induction k with
  | zero => intro F; simp
  | succ k ih =>
    intro F
    rw [List.replicate_succ, walk_cons]
    obtain ⟨h1, h2, h3, h4⟩ := ih F.leftChild
    show (F.leftChild.walk _).a1 = _ ∧ (F.leftChild.walk _).b1 = _ ∧
      (F.leftChild.walk _).a2 = _ ∧ (F.leftChild.walk _).b2 = _
    refine ⟨h1, h2, ?_, ?_⟩
    · rw [h3]; show F.a1 + F.a2 + k * F.a1 = _; ring
    · rw [h4]; show F.b1 + F.b2 + k * F.b1 = _; ring

theorem walk_true (k : ℕ) : ∀ F : Farey,
    (F.walk (List.replicate k true)).a2 = F.a2 ∧ (F.walk (List.replicate k true)).b2 = F.b2 ∧
    (F.walk (List.replicate k true)).a1 = F.a1 + k * F.a2 ∧
    (F.walk (List.replicate k true)).b1 = F.b1 + k * F.b2 := by
  induction k with
  | zero => intro F; simp
  | succ k ih =>
    intro F
    rw [List.replicate_succ, walk_cons]
    obtain ⟨h1, h2, h3, h4⟩ := ih F.rightChild
    show (F.rightChild.walk _).a2 = _ ∧ (F.rightChild.walk _).b2 = _ ∧
      (F.rightChild.walk _).a1 = _ ∧ (F.rightChild.walk _).b1 = _
    refine ⟨h1, h2, ?_, ?_⟩
    · rw [h3]; show F.a1 + F.a2 + k * F.a2 = _; ring
    · rw [h4]; show F.b1 + F.b2 + k * F.b2 = _; ring

/-! ### Injectivity of `walk` -/

def Phi (G : Farey) : ℕ := G.a1 + G.b1 + G.a2 + G.b2

theorem child_phi_lt (G : Farey) (x : Bool) : G.Phi < (G.child x).Phi := by
  have h1 := G.a1_pos
  have h2 := G.b2_pos'
  cases x <;> simp only [child, leftChild, rightChild, Phi] <;> omega

theorem phi_walk_le : ∀ (l : List Bool) (G : Farey), G.Phi ≤ (G.walk l).Phi := by
  intro l
  induction l with
  | nil => intro G; exact le_rfl
  | cons x l ih =>
    intro G
    rw [walk_cons]
    exact (child_phi_lt G x).le.trans (ih _)

theorem phi_walk_lt (G : Farey) (y : Bool) (l : List Bool) :
    G.Phi < ((G.child y).walk l).Phi :=
  lt_of_lt_of_le (child_phi_lt G y) (phi_walk_le l _)

/-- Slope `≥ c/d` for both vectors. -/
def GeSl (c d : ℕ) (G : Farey) : Prop := c * G.b1 ≤ d * G.a1 ∧ c * G.b2 ≤ d * G.a2
/-- Slope `≤ c/d` for both vectors. -/
def LeSl (c d : ℕ) (G : Farey) : Prop := d * G.a1 ≤ c * G.b1 ∧ d * G.a2 ≤ c * G.b2

theorem GeSl.walk {c d : ℕ} : ∀ (l : List Bool) (G : Farey), GeSl c d G → GeSl c d (G.walk l) := by
  intro l
  induction l with
  | nil => intro G h; exact h
  | cons x l ih =>
    intro G h
    rw [walk_cons]
    apply ih
    obtain ⟨h1, h2⟩ := h
    cases x <;> simp only [child, leftChild, rightChild, GeSl] <;> refine ⟨?_, ?_⟩ <;> nlinarith

theorem LeSl.walk {c d : ℕ} : ∀ (l : List Bool) (G : Farey), LeSl c d G → LeSl c d (G.walk l) := by
  intro l
  induction l with
  | nil => intro G h; exact h
  | cons x l ih =>
    intro G h
    rw [walk_cons]
    apply ih
    obtain ⟨h1, h2⟩ := h
    cases x <;> simp only [child, leftChild, rightChild, LeSl] <;> refine ⟨?_, ?_⟩ <;> nlinarith

theorem no_both (G : Farey) (c d : ℕ) (hd : 0 < d) (h1 : GeSl c d G) (h2 : LeSl c d G) :
    False := by
  have e1 : d * G.a1 = c * G.b1 := le_antisymm h2.1 h1.1
  have e2 : d * G.a2 = c * G.b2 := le_antisymm h2.2 h1.2
  have key : d * (G.a1 * G.b2) = d * (G.a2 * G.b1) := by
    calc d * (G.a1 * G.b2) = (d * G.a1) * G.b2 := by ring
      _ = (c * G.b1) * G.b2 := by rw [e1]
      _ = (c * G.b2) * G.b1 := by ring
      _ = (d * G.a2) * G.b1 := by rw [e2]
      _ = d * (G.a2 * G.b1) := by ring
  have hdet := G.det
  rw [hdet, mul_add, mul_one] at key
  have : d ≤ 0 := by linarith
  omega

theorem left_ne_right (F : Farey) (l l' : List Bool) :
    F.leftChild.walk l ≠ F.rightChild.walk l' := by
  intro h
  have hd := F.det
  have hb3 := F.b3_pos'
  have hG : GeSl F.a3 F.b3 (F.leftChild.walk l) := by
    apply GeSl.walk
    unfold GeSl
    simp only [leftChild, a3, b3]
    refine ⟨?_, ?_⟩ <;> nlinarith
  have hL : LeSl F.a3 F.b3 (F.leftChild.walk l) := by
    rw [h]
    apply LeSl.walk
    unfold LeSl
    simp only [rightChild, a3, b3]
    refine ⟨?_, ?_⟩ <;> nlinarith
  exact no_both _ _ _ hb3 hG hL

theorem walk_inj : ∀ (l l' : List Bool) (F : Farey), F.walk l = F.walk l' → l = l' := by
  intro l
  induction l with
  | nil =>
    intro l' F h
    cases l' with
    | nil => rfl
    | cons y l' =>
      exfalso
      have h1 := phi_walk_lt F y l'
      have h2 : F.Phi = ((F.child y).walk l').Phi := congrArg Phi h
      omega
  | cons x l ih =>
    intro l' F h
    cases l' with
    | nil =>
      exfalso
      have h1 := phi_walk_lt F x l
      have h2 : ((F.child x).walk l).Phi = F.Phi := congrArg Phi h
      omega
    | cons y l' =>
      rw [walk_cons, walk_cons] at h
      cases x <;> cases y
      · rw [ih l' _ h]
      · exact absurd h (left_ne_right F l l')
      · exact absurd h.symm (left_ne_right F l' l)
      · rw [ih l' _ h]

end Farey

/-! ### Roots -/

/-- The root `((s+1,1),(s,1))`: slopes in `[s, s+1]`. -/
def rootS (s : ℕ) : Farey := ⟨s + 1, 1, s, 1, by ring⟩

/-- Slope window `[s, s+1]` and positivity of the denominators. -/
def RootInv (s : ℕ) (G : Farey) : Prop :=
  s * G.b1 ≤ G.a1 ∧ G.a1 ≤ (s + 1) * G.b1 ∧ s * G.b2 ≤ G.a2 ∧ G.a2 ≤ (s + 1) * G.b2 ∧
    1 ≤ G.b1 ∧ 1 ≤ G.b2

theorem RootInv.walk {s : ℕ} : ∀ (l : List Bool) (G : Farey), RootInv s G →
    RootInv s (G.walk l) := by
  intro l
  induction l with
  | nil => intro G h; exact h
  | cons x l ih =>
    intro G h
    rw [Farey.walk_cons]
    apply ih
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := h
    cases x <;> simp only [Farey.child, Farey.leftChild, Farey.rightChild, RootInv] <;>
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> nlinarith

theorem rootS_inv (s : ℕ) : RootInv s (rootS s) := by
  simp only [rootS, RootInv]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

/-- Nodes of the tree of `rootS s`. -/
def nodeF (x : ℕ × List Bool) : Farey := (rootS x.1).walk x.2

theorem nodeF_inv (x : ℕ × List Bool) : RootInv x.1 (nodeF x) :=
  RootInv.walk _ _ (rootS_inv _)

theorem root_ne (s s' : ℕ) (hlt : s < s') (l l' : List Bool) :
    (rootS s).walk l ≠ (rootS s').walk l' := by
  intro h
  have i1 := RootInv.walk l _ (rootS_inv s)
  have i2 := RootInv.walk l' _ (rootS_inv s')
  rw [h] at i1
  set G := (rootS s').walk l' with hG
  obtain ⟨-, h1, -, -, -, -⟩ := i1
  obtain ⟨-, -, h3, -, -, -⟩ := i2
  have hd := G.det
  have e1 := Nat.mul_le_mul_right G.b2 h1
  have e2 := Nat.mul_le_mul_right G.b1 h3
  have e3 : (s + 1) * (G.b1 * G.b2) ≤ s' * (G.b1 * G.b2) :=
    Nat.mul_le_mul_right _ hlt
  nlinarith

theorem root_walk_inj {s s' : ℕ} {l l' : List Bool}
    (h : (rootS s).walk l = (rootS s').walk l') : s = s' ∧ l = l' := by
  have hs : s = s' := by
    rcases lt_trichotomy s s' with hlt | heq | hgt
    · exact absurd h (root_ne s s' hlt l l')
    · exact heq
    · exact absurd h.symm (root_ne s' s hgt l' l)
  subst hs
  exact ⟨rfl, Farey.walk_inj l l' _ h⟩

/-! ### Comparability of nodes sharing a vector -/

theorem comp_slot1 {F G : Farey} (h1 : F.a1 = G.a1) (h2 : F.b1 = G.b1) :
    (∃ k, G = F.walk (List.replicate k false)) ∨ (∃ k, F = G.walk (List.replicate k false)) := by
  have hF := F.det
  have hG := G.det
  rw [← h1, ← h2] at hG
  rcases lin_aux F.a1 F.b1 F.a2 F.b2 G.a2 G.b2 hF hG with ⟨k, hk1, hk2⟩ | ⟨k, hk1, hk2⟩
  · left
    obtain ⟨w1, w2, w3, w4⟩ := Farey.walk_false k F
    exact ⟨k, Farey.ext' (by rw [w1, h1]) (by rw [w2, h2]) (by rw [w3, hk1]) (by rw [w4, hk2])⟩
  · right
    obtain ⟨w1, w2, w3, w4⟩ := Farey.walk_false k G
    exact ⟨k, Farey.ext' (by rw [w1, h1]) (by rw [w2, h2]) (by rw [w3, ← h1, hk1])
      (by rw [w4, ← h2, hk2])⟩

theorem comp_slot2 {F G : Farey} (h1 : F.a2 = G.a2) (h2 : F.b2 = G.b2) :
    (∃ k, G = F.walk (List.replicate k true)) ∨ (∃ k, F = G.walk (List.replicate k true)) := by
  have hF : F.b2 * F.a1 = F.b1 * F.a2 + 1 := by have := F.det; linarith
  have hG : F.b2 * G.a1 = G.b1 * F.a2 + 1 := by
    have := G.det; rw [← h1, ← h2] at this; linarith
  rcases lin_aux F.b2 F.a2 F.b1 F.a1 G.b1 G.a1 hF hG with ⟨k, hk1, hk2⟩ | ⟨k, hk1, hk2⟩
  · left
    obtain ⟨w1, w2, w3, w4⟩ := Farey.walk_true k F
    exact ⟨k, Farey.ext' (by rw [w3, hk2]) (by rw [w4, hk1]) (by rw [w1, h1]) (by rw [w2, h2])⟩
  · right
    obtain ⟨w1, w2, w3, w4⟩ := Farey.walk_true k G
    exact ⟨k, Farey.ext' (by rw [w3, ← h1]; exact hk2) (by rw [w4, ← h2]; exact hk1)
      (by rw [w1, h1]) (by rw [w2, h2])⟩

/-! ### The spine index -/

/-- Smaller-product vector `⟨b, a⟩` and its slot. -/
def spineIdx (F : Farey) : (Σ _ : ℕ, ℕ) × Bool :=
  if F.p ≤ F.q then (⟨F.b1, F.a1⟩, false) else (⟨F.b2, F.a2⟩, true)

/-- No node of the set is a strict prefix-descendant of another (true for leaves). -/
def AntiCh (S : Finset (ℕ × List Bool)) : Prop :=
  ∀ x ∈ S, ∀ y ∈ S, x.1 = y.1 → x.2 <+: y.2 → x = y

theorem cmp_to_eq {S : Finset (ℕ × List Bool)} (hS : AntiCh S) {x y : ℕ × List Bool}
    (hx : x ∈ S) (hy : y ∈ S) (k : ℕ) (b : Bool)
    (hG : nodeF y = (nodeF x).walk (List.replicate k b)) : x = y := by
  have h : (rootS y.1).walk y.2 = (rootS x.1).walk (x.2 ++ List.replicate k b) := by
    rw [Farey.walk_append]; exact hG
  obtain ⟨h1, h2⟩ := root_walk_inj h
  exact hS x hx y hy h1.symm (by rw [h2]; exact List.prefix_append _ _)

theorem spineIdx_injOn {S : Finset (ℕ × List Bool)} (hS : AntiCh S) :
    Set.InjOn (fun x => spineIdx (nodeF x)) (S : Set (ℕ × List Bool)) := by
  intro x hx y hy h
  have hx' : x ∈ S := hx
  have hy' : y ∈ S := hy
  simp only at h
  by_cases h1 : (nodeF x).p ≤ (nodeF x).q <;> by_cases h2 : (nodeF y).p ≤ (nodeF y).q <;>
    simp [spineIdx, h1, h2] at h
  · obtain ⟨hb, ha⟩ := h
    rcases comp_slot1 ha hb with ⟨k, hk⟩ | ⟨k, hk⟩
    · exact cmp_to_eq hS hx' hy' k false hk
    · exact (cmp_to_eq hS hy' hx' k false hk).symm
  · obtain ⟨hb, ha⟩ := h
    rcases comp_slot2 ha hb with ⟨k, hk⟩ | ⟨k, hk⟩
    · exact cmp_to_eq hS hx' hy' k true hk
    · exact (cmp_to_eq hS hy' hx' k true hk).symm

theorem spineIdx_m (F : Farey) : (spineIdx F).1.2 * (spineIdx F).1.1 = F.m := by
  unfold spineIdx
  by_cases h : F.p ≤ F.q
  · simp only [h, if_true]
    show F.a1 * F.b1 = F.m
    unfold Farey.m; rw [min_eq_left h]; rfl
  · simp only [h, if_false]
    show F.a2 * F.b2 = F.m
    have h' : F.q ≤ F.p := by omega
    unfold Farey.m; rw [min_eq_right h']; rfl

theorem spineIdx_mem (x : ℕ × List Bool) (hs : 1 ≤ x.1) (N : ℕ) (hm : (nodeF x).m ≤ N) :
    (spineIdx (nodeF x)).1 ∈ pairs N := by
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := nodeF_inv x
  have hmm := spineIdx_m (nodeF x)
  unfold spineIdx at hmm ⊢
  by_cases h : (nodeF x).p ≤ (nodeF x).q
  · simp only [h, if_true] at hmm ⊢
    show (⟨(nodeF x).b1, (nodeF x).a1⟩ : Σ _ : ℕ, ℕ) ∈ pairs N
    rw [mem_pairs]
    refine ⟨h5, ?_, ?_⟩
    · nlinarith
    · omega
  · simp only [h, if_false] at hmm ⊢
    show (⟨(nodeF x).b2, (nodeF x).a2⟩ : Σ _ : ℕ, ℕ) ∈ pairs N
    rw [mem_pairs]
    refine ⟨h6, ?_, ?_⟩
    · nlinarith
    · omega

end Sladkey
end DirichletDivisor
