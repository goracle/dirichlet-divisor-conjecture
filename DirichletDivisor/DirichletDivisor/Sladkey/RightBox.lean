import DirichletDivisor.Sladkey.LeftBox

set_option linter.style.whitespace false

/-!
# Sladkey: `g ≤ 0` at every right child (span_law Prop. 2, `g_R = ε_R − 1 − θ < 0`)

The height half of the box is **free at a right child, given the parent's width box**
(`BoxAt` at the parent's post-strip node, i.e. `HqAt`).

The right child sits at `t₅ = u₄raw + 1 ≥ T = (K+2p)σ`, `σ = √(n/D)`, `K_R = K + 2q`, `p_R = D`.
The lower branch `f(t) = (K t − √(t² − 4pn)) / (2p)` is non-increasing on `[T, t_B]`, and
`f(T) = (K+2q) σ = K_R √(n/p_R)`.  Algebraically, with `a = √(t² − 4pn)`:

`K(t − T) ≤ a − σ`  because  `(a−σ)(a+σ) = (t−T)(t+T)`,  `K a ≤ t` (`kx_le_t`),  `K σ ≤ T`.

So `v₅ + c₂ = ⌊f(t₅)⌋ ≤ f(T) = K_R √(n/D)`, i.e. `D (v₅+c₂)² ≤ n K_R²`.

* `f_le_tangent`          : the real inequality `f(t) ≤ (K+2q)σ`;
* `boxAt'_of_child2`      : `BoxAt'` for `child2 u₇ v₅` from `HqAt`-shape data;
* `boxAt'_right_child`    : `BoxAt'` for the right child `R` of a branch, from the parent's `BoxAt`;
* `boxAt'_postStrip`      : `BoxAt'` is invariant under `postStrip` (when `1 ≤ h`);
* `TreeSpan3`, `treeSpan_of_treeSpan3` : `TreeSpan` with both free halves (left-child width,
  right-child height) discharged.  What is left: `g ≤ 0` at roots and left children,
  `g_w ≤ 0` at roots and right children.
-/

namespace DirichletDivisor
namespace Sladkey

theorem f_le_tangent (K p q D n σ t : ℝ) (hp : 0 < p) (hσ : 0 < σ) (hK : 0 < K)
    (hK2 : K ^ 2 = 4 * p * q + 1) (hDK : (K + 2 * p) ^ 2 = 4 * p * D + 1)
    (hn : n = D * σ ^ 2) (hT : (K + 2 * p) * σ ≤ t) (hq : q * t ^ 2 ≤ n * K ^ 2) :
    (K * t - Real.sqrt (t ^ 2 - 4 * p * n)) / (2 * p) ≤ (K + 2 * q) * σ := by
  have hT0 : 0 ≤ (K + 2 * p) * σ := by positivity
  have hT2 : ((K + 2 * p) * σ) ^ 2 - 4 * p * n = σ ^ 2 := by
    rw [hn]; linear_combination σ ^ 2 * hDK
  have ht0 : 0 ≤ t := hT0.trans hT
  have hdisc : 0 ≤ t ^ 2 - 4 * p * n := by
    have := pow_le_pow_left₀ hT0 hT 2
    nlinarith [sq_nonneg σ]
  have ha0 : 0 ≤ Real.sqrt (t ^ 2 - 4 * p * n) := Real.sqrt_nonneg _
  have ha2 : Real.sqrt (t ^ 2 - 4 * p * n) ^ 2 = t ^ 2 - 4 * p * n := Real.sq_sqrt hdisc
  set a := Real.sqrt (t ^ 2 - 4 * p * n) with ha
  have hKa : K * a ≤ t := kx_le_t K p q n t (t ^ 2 - 4 * p * n) hK2 hp.le ht0 rfl hdisc hq
  have hKσ : K * σ ≤ (K + 2 * p) * σ := by nlinarith [mul_pos hp hσ]
  have key : K * (t - (K + 2 * p) * σ) ≤ a - σ := by
    by_contra hc
    push_neg at hc
    have hs : 0 < a + σ := by linarith
    have h1 : (a - σ) * (a + σ) = (t - (K + 2 * p) * σ) * (t + (K + 2 * p) * σ) := by
      linear_combination ha2 + hT2
    have h2 : (t - (K + 2 * p) * σ) * (K * (a + σ)) ≤
        (t - (K + 2 * p) * σ) * (t + (K + 2 * p) * σ) :=
      mul_le_mul_of_nonneg_left (by rw [mul_add]; linarith) (by linarith)
    have h3 : (a - σ) * (a + σ) < K * (t - (K + 2 * p) * σ) * (a + σ) :=
      mul_lt_mul_of_pos_right hc hs
    nlinarith [h1, h2, h3]
  rw [div_le_iff₀ (by positivity)]
  have e : (K + 2 * q) * σ * (2 * p) = K * ((K + 2 * p) * σ) - σ := by
    linear_combination (-σ) * hK2
  rw [e]
  nlinarith [key]

/-- `v₅ + c₂ ≤ (K+2q) √(n/D)`: the right child's top row is under the tangent value. -/
theorem right_s_le (n : ℕ) (hn : 0 < n) (N2 : Node) (hp : 0 < N2.F.p) (u4 v5 : ℕ)
    (hu : u4 + N2.c1 = N2.u4Raw n) (hv : (v5 : ℤ) = N2.Vfloor n (u4 + 1))
    (hHq : (N2.F.q : ℤ) * (((u4 : ℤ) + (N2.c1 : ℤ)) + 1) ^ 2 ≤ (n : ℤ) * (N2.F.K : ℤ) ^ 2) :
    (v5 : ℝ) + (N2.c2 : ℝ) ≤ ((N2.F.K : ℝ) + 2 * (N2.F.q : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hpR : (0 : ℝ) < N2.F.p := by exact_mod_cast hp
  have hKR : (0 : ℝ) < N2.F.K := by exact_mod_cast N2.F.K_pos
  have hK2 : (N2.F.K : ℝ) ^ 2 = 4 * (N2.F.p : ℝ) * (N2.F.q : ℝ) + 1 := by
    exact_mod_cast N2.F.K_sq
  have hDe : (N2.F.D : ℝ) = (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by
    exact_mod_cast N2.F.D_eq
  have hDK : ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) ^ 2 = 4 * (N2.F.p : ℝ) * (N2.F.D : ℝ) + 1 := by
    rw [hDe]; linear_combination hK2
  obtain ⟨-, hb2⟩ := u4Raw_bounds n N2 hD
  set σ : ℝ := Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) with hσdef
  have hσ : 0 < σ := Real.sqrt_pos.2 (div_pos hnR hDR)
  have hσ2 : σ ^ 2 = (n : ℝ) / (N2.F.D : ℝ) := Real.sq_sqrt (div_pos hnR hDR).le
  have hDne : (N2.F.D : ℝ) ≠ 0 := hDR.ne'
  have hn' : (n : ℝ) = (N2.F.D : ℝ) * σ ^ 2 := by rw [hσ2]; field_simp
  have hur : (u4 : ℝ) + (N2.c1 : ℝ) = (N2.u4Raw n : ℝ) := by exact_mod_cast hu
  have hTt : ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * σ ≤ ((u4 : ℝ) + (N2.c1 : ℝ)) + 1 := by
    rw [hur]; exact hb2.le
  have hHqR : (N2.F.q : ℝ) * (((u4 : ℝ) + (N2.c1 : ℝ)) + 1) ^ 2 ≤
      (n : ℝ) * (N2.F.K : ℝ) ^ 2 := by exact_mod_cast hHq
  have hT0 : 0 ≤ ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * σ := by positivity
  have hdR : 4 * (N2.F.p : ℝ) * (n : ℝ) < (((u4 : ℝ) + (N2.c1 : ℝ)) + 1) ^ 2 := by
    have h1 := pow_le_pow_left₀ hT0 hTt 2
    have h2 : (((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * σ) ^ 2 =
        4 * (N2.F.p : ℝ) * (n : ℝ) + σ ^ 2 := by
      rw [mul_pow, hDK, hn']; ring
    nlinarith [pow_pos hσ 2]
  have hd : 4 * N2.F.p * n < (u4 + 1 + N2.c1) ^ 2 := by
    have : (4 * (N2.F.p : ℝ) * (n : ℝ)) < ((u4 + 1 + N2.c1 : ℕ) : ℝ) ^ 2 := by
      push_cast; nlinarith [hdR]
    exact_mod_cast this
  have spec := (vfloor_spec n N2 hp (u4 + 1) v5 hd hv).1
  unfold fOf at spec
  push_cast at spec
  have ht_eq : (u4 : ℝ) + 1 + (N2.c1 : ℝ) = ((u4 : ℝ) + (N2.c1 : ℝ)) + 1 := by ring
  rw [ht_eq] at spec
  have hfT := f_le_tangent (N2.F.K : ℝ) (N2.F.p : ℝ) (N2.F.q : ℝ) (N2.F.D : ℝ) (n : ℝ) σ
    (((u4 : ℝ) + (N2.c1 : ℝ)) + 1) hpR hσ hKR hK2 hDK hn' hTt hHqR
  exact le_trans spec hfT

theorem boxAt'_of_child2 (n : ℕ) (hn : 0 < n) (N2 : Node) (hp : 0 < N2.F.p) (u4 v5 u7 : ℕ)
    (hu : u4 + N2.c1 = N2.u4Raw n) (hv : (v5 : ℤ) = N2.Vfloor n (u4 + 1))
    (hHq : (N2.F.q : ℤ) * (((u4 : ℤ) + (N2.c1 : ℤ)) + 1) ^ 2 ≤ (n : ℤ) * (N2.F.K : ℤ) ^ 2) :
    BoxAt' n (N2.child2 u7 v5) := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hsS := right_s_le n hn N2 hp u4 v5 hu hv hHq
  set σ : ℝ := Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) with hσdef
  have hσ2 : σ ^ 2 = (n : ℝ) / (N2.F.D : ℝ) := Real.sq_sqrt (div_pos hnR hDR).le
  have hDne : (N2.F.D : ℝ) ≠ 0 := hDR.ne'
  have hn' : (n : ℝ) = (N2.F.D : ℝ) * σ ^ 2 := by rw [hσ2]; field_simp
  have hs0 : (0 : ℝ) ≤ (v5 : ℝ) + (N2.c2 : ℝ) := by positivity
  have hsq := pow_le_pow_left₀ hs0 hsS 2
  have hfin : (N2.F.D : ℝ) * ((v5 : ℝ) + (N2.c2 : ℝ)) ^ 2 ≤
      (n : ℝ) * ((N2.F.K : ℝ) + 2 * (N2.F.q : ℝ)) ^ 2 := by
    calc (N2.F.D : ℝ) * ((v5 : ℝ) + (N2.c2 : ℝ)) ^ 2
        ≤ (N2.F.D : ℝ) * (((N2.F.K : ℝ) + 2 * (N2.F.q : ℝ)) * σ) ^ 2 :=
          mul_le_mul_of_nonneg_left hsq hDR.le
      _ = (n : ℝ) * ((N2.F.K : ℝ) + 2 * (N2.F.q : ℝ)) ^ 2 := by
          rw [hn', mul_pow]; ring
  unfold BoxAt'
  simp only [Node.child2, Farey.rightChild_p, Farey.rightChild_K]
  push_cast
  exact_mod_cast hfin

/-- **`g ≤ 0` at every right child**, from the parent's width box. -/
theorem boxAt'_right_child (n C : ℕ) (hn : 0 < n) (P L R : Node) (w : ℕ)
    (h : step n C P = .branch w L R) (hp : 0 < P.F.p) (hbox : BoxAt n (postStrip n P)) :
    BoxAt' n R := by
  obtain ⟨v5, hv, hu, hR, -⟩ := step_branch_R_le n C P L R w h
  have hlt := step_branch_u4_lt n C P L R w h
  have hc1 : (postStrip n P).c1 ≤ (postStrip n P).u4Raw n := by omega
  have hHq := hqAt_of_box n (postStrip n P) hbox hc1 hlt
  have hp2 : 0 < (postStrip n P).F.p := by rw [postStrip_F]; exact hp
  rw [hR]
  exact boxAt'_of_child2 n hn _ hp2 _ v5 _ hu hv hHq

theorem boxAt'_strip1 (n : ℕ) (N : Node) (hh : 1 ≤ N.h) :
    BoxAt' n (strip1 n N) ↔ BoxAt' n N := by
  unfold strip1
  split_ifs
  · have e : ((N.h - 1 : ℕ) : ℤ) + ((N.c2 + 1 : ℕ) : ℤ) = (N.h : ℤ) + (N.c2 : ℤ) := by omega
    unfold BoxAt'
    simp only [e]
  · exact Iff.rfl

theorem boxAt'_strip2 (n : ℕ) (N : Node) : BoxAt' n (strip2 n N) ↔ BoxAt' n N := by
  unfold strip2
  split_ifs <;> exact Iff.rfl

theorem boxAt'_postStrip (n : ℕ) (N : Node) (hh : 1 ≤ N.h) :
    BoxAt' n (postStrip n N) ↔ BoxAt' n N := by
  unfold postStrip
  rw [boxAt'_strip2, boxAt'_strip1 n N hh]

inductive Kind
  | root | left | right
  deriving DecidableEq

/-- `Box2` with the free halves waived: width at left children, height at right children. -/
def Box2'' (n : ℕ) (k : Kind) (N2 : Node) : Prop :=
  (k = Kind.left ∨ BoxAt n N2) ∧ (k = Kind.right ∨ BoxAt' n N2)

def TreeSpan3 (n C : ℕ) : ℕ → Kind → Node → Prop
  | 0, _, _ => True
  | fuel + 1, k, N =>
    match step n C N with
    | .leaf (.fallback _) _ => Box2'' n k (postStrip n N)
    | .leaf _ _ => True
    | .branch _ L R =>
        Box2'' n k (postStrip n N) ∧ TreeSpan3 n C fuel Kind.left L ∧
          TreeSpan3 n C fuel Kind.right R

theorem box2_of_box2'' (n : ℕ) (k : Kind) (M : Node) (hl : k = Kind.left → BoxAt n M)
    (hr : k = Kind.right → BoxAt' n M) (h : Box2'' n k M) : Box2 n M := by
  refine ⟨?_, ?_⟩
  · rcases h.1 with h1 | h1
    · exact hl h1
    · exact h1
  · rcases h.2 with h1 | h1
    · exact hr h1
    · exact h1

theorem treeSpan_of_treeSpan3 (n C : ℕ) (hn : 0 < n) : ∀ (fuel : ℕ) (k : Kind) (N : Node),
    PosNode N → (k = Kind.left → BoxAt n (postStrip n N)) →
    (k = Kind.right → BoxAt' n (postStrip n N)) →
    TreeSpan3 n C fuel k N → TreeSpan n C fuel N := by
  intro fuel
  induction fuel with
  | zero => intro k N _ _ _ _; trivial
  | succ f ih =>
    intro k N hP hl hr hT
    rcases hs : step n C N with ⟨kk, w⟩ | ⟨w, L, R⟩
    · rcases kk with _ | _ | r
      · simp only [TreeSpan, hs]
      · simp only [TreeSpan, hs]
      · simp only [TreeSpan, TreeSpan3, hs] at hT ⊢
        exact box2_of_box2'' n k _ hl hr hT
    · simp only [TreeSpan, TreeSpan3, hs] at hT ⊢
      have hB2 := box2_of_box2'' n k _ hl hr hT.1
      have hp : 0 < N.F.p := Nat.mul_pos (farey_a1_pos N.F) hP.2.2.1
      obtain ⟨hPL, hPR⟩ := posNode_children n C N L R w hs hP
      refine ⟨hB2, ?_, ?_⟩
      · exact ih Kind.left L hPL (fun _ => (boxAt_left_child n C N L R w hs).2)
          (fun h => absurd h (by intro h; cases h)) hT.2.1
      · have hR' := boxAt'_right_child n C hn N L R w hs hp hB2.1
        have hh : 1 ≤ R.h := by
          have := (step_branch_pos n C N L R w hs).2.2.2
          omega
        exact ih Kind.right R hPR (fun h => absurd h (by intro h; cases h))
          (fun _ => (boxAt'_postStrip n R hh).2 hR') hT.2.2

end Sladkey
end DirichletDivisor
