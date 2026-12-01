import DirichletDivisor.Sladkey.SurvEntryDescent
import DirichletDivisor.Sladkey.SurvHexLam
import DirichletDivisor.Sladkey.SurvFuel
import DirichletDivisor.Sladkey.Coprime

set_option linter.style.whitespace false

/-!
# Sladkey: `hex` (the lower-bound input of `sladkey_total_theta_root_surv_ex`)

For every primitive `y = ⟨b, a⟩ ∈ Vc X` (`b ≤ a`, `ab ≤ X`, `gcd = 1`, `X ≤ 9·10⁻⁷ t`) a fallback
node `x` of the real tree whose spine index is `y`, with work `≥ 0.3 √t · gI y`.

* `b = 1` : the root `s = a` is the head of a right chain (`right_spine_fallback2`);
* `b ≥ 2` : `s = ⌊a/b⌋`; `sb_descent` finds the node `P` of the tree of `rootS s` whose mediant is
  `(a, b)`; all its ancestors (and `P`, and `R = rightChild P`) lie in `A`, hence are branches
  (`path_exists_of_small`, hypothesis `hbr`); `R` is a left-chain head of `p = ab`
  (`left_spine_fallback2`).

Remaining hypotheses (all about the roots, discharged elsewhere): `hcov` (every `s ∈ [1, X]` is a
positive root) and `hbr` (`hbr_of_roots`).
-/

namespace DirichletDivisor
namespace Sladkey

/-- The size window `A` (with `c = 9·10⁻⁷`). -/
def SmallQ (t : ℝ) (F : Farey) : Prop :=
  (F.m : ℝ) ≤ 9 / 10000000 * t ∧ (F.D : ℝ) ≤ 9 * (9 / 10000000 * t)

structure HexCtx (n C F : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (t : ℝ) (X : ℕ) : Prop where
  hC : C = 10
  hF : Nat.sqrt n ≤ F
  hroot : ∀ s, (root s).F = rootS s
  hRD : ∀ s ∈ rs, RootData n (root s)
  ht3 : (n : ℝ) = t ^ 3
  ht800 : 800 ≤ t
  hn6 : 1000000 ≤ n
  hXt : (X : ℝ) ≤ 9 / 10000000 * t
  hcov : ∀ s, 1 ≤ s → s ≤ X → s ∈ rs
  hbr : ∀ s ∈ rs, ∀ (l : List Bool) (M : Node), pathNode n C (root s) l = some M →
    SmallQ t M.F → ∃ (w : ℕ) (L R : Node), step n C M = .branch w L R

abbrev HexGoal (n C F : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (t : ℝ) (y : Σ _ : ℕ, ℕ) : Prop :=
  ∃ x : ℕ × List Bool, x.1 ∈ rs ∧ x.2 ∈ fbP n C F (root x.1) ∧ (spineIdx (nodeF x)).1 = y ∧
    3 / 10 * Real.sqrt t * gI y ≤ (nodeWork n C root x : ℝ)

theorem smallQ_of_nat (t : ℝ) (F : Farey) (B : ℕ) (hm : F.m ≤ B) (hD : F.D ≤ 9 * B)
    (hB : (B : ℝ) ≤ 9 / 10000000 * t) : SmallQ t F := by
  refine ⟨?_, ?_⟩
  · have h : (F.m : ℝ) ≤ (B : ℝ) := by exact_mod_cast hm
    linarith
  · have h : (F.D : ℝ) ≤ 9 * (B : ℝ) := by exact_mod_cast hD
    linarith

theorem rightChild_D_le4 (F : Farey) : F.rightChild.D ≤ 4 * F.D := by
  rw [Farey.rightChild_D, Farey.D_eq]
  omega

theorem m_le_D (F : Farey) : F.m ≤ F.D := by
  unfold Farey.m
  exact (min_le_left _ _).trans F.p_lt_D.le

theorem prefix_small (G : Farey) (r' l : List Bool) (hr : r' <+: l) :
    (G.walk r').m ≤ (G.walk l).D ∧ (G.walk r').D ≤ (G.walk l).D := by
  obtain ⟨u, hu⟩ := hr
  rw [← hu, Farey.walk_append]
  refine ⟨?_, ?_⟩
  · exact (walk_m_ge u _).trans (m_le_D _)
  · exact (Nat.le_add_right _ _).trans (walk_D_ge u _)

/-- Common closing step: the fallback leaf is listed in `fbP` and carries its work. -/
theorem hex_close (n C F : ℕ) (hF : Nat.sqrt n ≤ F) (root : ℕ → Node)
    (hroot : ∀ s, (root s).F = rootS s) (t : ℝ) (ht3 : (n : ℝ) = t ^ 3) (ht800 : 800 ≤ t)
    (s : ℕ) (l : List Bool) (M : Node) (r : FallbackReason) (w : ℕ)
    (hpath : pathNode n C (root s) l = some M) (hstep : step n C M = .leaf (.fallback r) w)
    (hD : (M.F.D : ℝ) ≤ 62 / 100 * t) :
    l ∈ fbP n C F (root s) ∧ nodeWork n C root (s, l) = w := by
  refine ⟨?_, ?_⟩
  · refine fbP_of_path_D n C root s l F M r w ?_ hpath hstep
    have hMF : M.F = nodeF (s, l) := pathNode_nodeF n C root hroot (s, l) M hpath
    rw [← hMF]
    exact D_lt_fuel n F _ t ht3 ht800 hF hD
  · dsimp only [nodeWork]
    rw [hpath]
    simp only [hstep, leafWork]

/-! ### The case `b = 1` -/

theorem hex_root_case (n C F : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (t : ℝ) (X : ℕ)
    (hx : HexCtx n C F root rs t X) (a : ℕ) (ha1 : 1 ≤ a) (haX : a ≤ X) :
    HexGoal n C F root rs t ⟨1, a⟩ := by
  classical
  have ht : 0 < t := by linarith [hx.ht800]
  have has : a ∈ rs := hx.hcov a ha1 haX
  have hRD := hx.hRD a has
  have hF0 : (root a).F = rootS a := hx.hroot a
  have haR : (a : ℝ) ≤ 9 / 10000000 * t := by
    have h : (a : ℝ) ≤ X := by exact_mod_cast haX
    linarith [hx.hXt]
  have hq : (root a).F.q = a := by
    rw [hF0]
    show a * 1 = a
    exact Nat.mul_one a
  have hDe : (root a).F.D = 4 * a + 2 := by
    rw [hF0]
    show (a + 1 + a) * (1 + 1) = 4 * a + 2
    ring
  have hqs : ((root a).F.q : ℝ) ≤ 9 / 10000000 * t := by rw [hq]; exact haR
  have hDH : ((root a).F.D : ℝ) ≤ 9 / 1000000 * t := by
    rw [hDe]
    have h1 : (1 : ℝ) ≤ a := by exact_mod_cast ha1
    push_cast
    linarith
  have hQ : SmallQ t (root a).F := by
    have hm1 : (root a).F.m ≤ (root a).F.q := by
      unfold Farey.m
      exact min_le_right _ _
    refine smallQ_of_nat t _ a (by omega) ?_ haR
    rw [hDe]
    omega
  have hH := hx.hbr a has [] (root a) (pathNode_nil n C (root a)) hQ
  have hq0 : 0 < (root a).F.q := by rw [hq]; omega
  obtain ⟨k, M, r, hk, hpath, hMF, hstep, hMD, hl1, hl2⟩ :=
    right_spine_fallback2 n C hx.hC hx.hn6 (root a) (Or.inl hRD) t ht hx.ht3 hx.ht800 hq0 hqs
      hDH hH
  obtain ⟨-, hp0, hq0', -, -, -, -, -⟩ :=
    path_ctxG n C hx.hC (root a) hRD (List.replicate k true) M hpath
  have hMq : M.F.q = a := by
    rw [hMF, (spineW_right_pq (root a).F k).1, hq]
  have hclose := hex_close n C F hx.hF root hx.hroot t hx.ht3 hx.ht800 a (List.replicate k true)
    M r _ hpath hstep hMD
  refine ⟨(a, List.replicate k true), has, hclose.1, ?_, ?_⟩
  · have h1 : nodeF (a, List.replicate k true) = spineW (rootS a) true k := rfl
    have hlt : (rootS a).q < (rootS a).p := by
      show a * 1 < (a + 1) * 1
      omega
    have hnp : ¬ (rootS a).p ≤ (rootS a).q := by
      show ¬ ((a + 1) * 1 ≤ a * 1)
      omega
    show (spineIdx (nodeF (a, List.replicate k true))).1 = ⟨1, a⟩
    rw [h1, spineIdx_spineW_right _ hlt]
    unfold spineIdx
    rw [if_neg hnp]
    try rfl
  · show 3 / 10 * Real.sqrt t * gI ⟨1, a⟩ ≤ ((nodeWork n C root (a, List.replicate k true) : ℕ) : ℝ)
    rw [hclose.2]
    have hg : gI ⟨1, a⟩ = 1 / Real.sqrt (a : ℝ) := by simp [gI]
    have hm1 : (1 : ℝ) ≤ (M.F.q : ℝ) := by rw [hMq]; exact_mod_cast ha1
    have ho1 : (1 : ℝ) ≤ (M.F.p : ℝ) := Nat.one_le_cast.mpr hp0
    have hmt : (M.F.q : ℝ) ≤ 9 / 10000000 * t := by rw [hMq]; exact haR
    have hDpos : (0 : ℝ) < (M.F.D : ℝ) := by
      exact_mod_cast lt_trans hp0 M.F.p_lt_D
    have hlam := lam_work_lower n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) t hx.ht800 hx.ht3 hm1 ho1
      hmt hDpos hMD
    have hw := work_real_ge _ _ _ hl1 hl2
    have hMqR : (M.F.q : ℝ) = (a : ℝ) := by rw [hMq]
    rw [hg]
    calc 3 / 10 * Real.sqrt t * (1 / Real.sqrt (a : ℝ))
        = 3 / 10 * (Real.sqrt t / Real.sqrt (M.F.q : ℝ)) := by rw [hMqR]; ring
      _ ≤ _ := hlam.trans hw

/-! ### The case `b ≥ 2` -/

theorem hex_left_case (n C F : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (t : ℝ) (X : ℕ)
    (hx : HexCtx n C F root rs t X) (a b : ℕ) (hb2 : 2 ≤ b) (hba : b ≤ a) (hab : a * b ≤ X)
    (hcop : Nat.Coprime a b) : HexGoal n C F root rs t ⟨b, a⟩ := by
  classical
  have ht : 0 < t := by linarith [hx.ht800]
  have hb0 : 0 < b := by omega
  -- the root `s = ⌊a/b⌋` and the remainder
  obtain ⟨s, hs⟩ : ∃ s, s = a / b := ⟨_, rfl⟩
  obtain ⟨r, hr⟩ : ∃ r, r = a % b := ⟨_, rfl⟩
  have e1 : b * s + r = a := by rw [hs, hr]; exact Nat.div_add_mod a b
  have hrlt : r < b := by rw [hr]; exact Nat.mod_lt a hb0
  have hs1 : 1 ≤ s := by
    rw [hs]
    exact (Nat.le_div_iff_mul_le hb0).2 (by omega)
  have hsa : s ≤ a := by rw [hs]; exact Nat.div_le_self a b
  have hr1 : 1 ≤ r := by
    by_contra hcon
    have hr0 : r = 0 := by omega
    have hdvd : b ∣ a := Nat.dvd_of_mod_eq_zero (by rw [← hr]; exact hr0)
    have hg : b ∣ Nat.gcd a b := Nat.dvd_gcd hdvd (dvd_refl b)
    have hg1 : Nat.gcd a b = 1 := hcop
    rw [hg1] at hg
    have := Nat.dvd_one.mp hg
    omega
  obtain ⟨β, hβ⟩ : ∃ β, b = r + β := ⟨b - r, by omega⟩
  have hβ1 : 1 ≤ β := by omega
  have e2 : (r + β) * s + r = a := by rw [← hβ]; exact e1
  have haX : a ≤ X := by
    have : a * 1 ≤ a * b := Nat.mul_le_mul_left a (by omega)
    omega
  have hsX : s ≤ X := hsa.trans haX
  have hsmem : s ∈ rs := hx.hcov s hs1 hsX
  have hRD := hx.hRD s hsmem
  have hab' : ((a * b : ℕ) : ℝ) ≤ 9 / 10000000 * t := by
    have h : ((a * b : ℕ) : ℝ) ≤ (X : ℝ) := by exact_mod_cast hab
    linarith [hx.hXt]
  -- Stern–Brocot descent to the node `P` with mediant `(a, b)`
  obtain ⟨l, hl1, hl2⟩ := sb_descent (r + β) (rootS s) r β a b le_rfl
    (by show a = r * (s + 1) + β * s; nlinarith [e2])
    (by show b = r * 1 + β * 1; omega) hr1 hβ1 hcop
  have hPD : ((rootS s).walk l).D = a * b := by
    unfold Farey.D
    rw [hl1, hl2]
  -- all prefixes of `l` lie in `A`
  have hQl : ∀ r', r' <+: l → SmallQ t ((root s).F.walk r') := by
    intro r' hr'
    rw [hx.hroot s]
    obtain ⟨h1, h2⟩ := prefix_small (rootS s) r' l hr'
    rw [hPD] at h1 h2
    refine smallQ_of_nat t _ (a * b) h1 ?_ hab'
    omega
  obtain ⟨P, hP⟩ := path_exists_of_small n C (root s) (SmallQ t) (hx.hbr s hsmem) l hQl
  have hPF : P.F = (rootS s).walk l := by
    rw [pathNode_F n C l (root s) P hP, hx.hroot s]
  have hQP : SmallQ t P.F := by
    rw [hPF]
    have := hQl l (List.prefix_refl l)
    rw [hx.hroot s] at this
    exact this
  obtain ⟨w, L, R, hs'⟩ := hx.hbr s hsmem l P hP hQP
  have hRF : R.F = P.F.rightChild := (step_branch_F n C P L R w hs').2
  have hPR : pathNode n C (root s) (l ++ [true]) = some R := by
    rw [pathNode_append n C l [true] (root s) P hP, pathNode_cons_branch n C P L R true [] w hs',
      pathNode_nil]
    try rfl
  have hPDa : P.F.D = a * b := by rw [hPF]; exact hPD
  have hRp : R.F.p = a * b := by
    rw [hRF, Farey.rightChild_p]; exact hPDa
  have hRD4 : R.F.D ≤ 4 * (a * b) := by
    have h1 : R.F.D ≤ 4 * P.F.D := by rw [hRF]; exact rightChild_D_le4 P.F
    calc R.F.D ≤ 4 * P.F.D := h1
      _ = 4 * (a * b) := by rw [hPDa]
  have hRm : R.F.m ≤ a * b := by
    have h1 : R.F.m ≤ R.F.q := by
      unfold Farey.m
      exact min_le_right _ _
    have h2 : R.F.q < a * b := by
      rw [hRF, Farey.rightChild_q, ← hPDa]
      exact P.F.q_lt_D
    omega
  have hQR : SmallQ t R.F := by
    refine smallQ_of_nat t _ (a * b) hRm ?_ hab'
    omega
  have hH := hx.hbr s hsmem (l ++ [true]) R hPR hQR
  obtain ⟨hOff, hp0, hq0, h6, -, -, -, -⟩ := path_ctxG n C hx.hC (root s) hRD l P hP
  have hhead : LeftHeadG n C R := Or.inr ⟨P, L, w, hs', hOff, hp0, hq0, h6⟩
  have hab0 : 0 < a * b := Nat.mul_pos (by omega) hb0
  have hRp0 : 0 < R.F.p := by rw [hRp]; exact hab0
  have hRps : (R.F.p : ℝ) ≤ 9 / 10000000 * t := by rw [hRp]; exact hab'
  have hRDH : (R.F.D : ℝ) ≤ 9 / 1000000 * t := by
    have h : (R.F.D : ℝ) ≤ 4 * ((a * b : ℕ) : ℝ) := by exact_mod_cast hRD4
    linarith
  obtain ⟨k, M, r', hk, hpath, hMF, hstep, hMD, hl1', hl2'⟩ :=
    left_spine_fallback2 n C hx.hC hx.hn6 R hhead t ht hx.ht3 hx.ht800 hRp0 hRps hRDH hH
  have hpathx : pathNode n C (root s) (l ++ true :: List.replicate k false) = some M := by
    rw [pathNode_append n C l (true :: List.replicate k false) (root s) P hP,
      pathNode_cons_branch n C P L R true _ w hs']
    exact hpath
  obtain ⟨-, hMp0, hMq0, -, -, -, -, -⟩ :=
    path_ctxG n C hx.hC (root s) hRD _ M hpathx
  have hclose := hex_close n C F hx.hF root hx.hroot t hx.ht3 hx.ht800 s
    (l ++ true :: List.replicate k false) M r' _ hpathx hstep hMD
  have hnodeF : nodeF (s, l ++ true :: List.replicate k false) = spineW R.F false k := by
    rw [← hMF]
    exact (pathNode_nodeF n C root hx.hroot (s, l ++ true :: List.replicate k false) M hpathx).symm
  refine ⟨(s, l ++ true :: List.replicate k false), hsmem, hclose.1, ?_, ?_⟩
  · show (spineIdx (nodeF (s, l ++ true :: List.replicate k false))).1 = ⟨b, a⟩
    rw [hnodeF]
    obtain ⟨j, hj⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
    rw [hj, spineW_leftChild_shift]
    have hle : R.F.leftChild.p ≤ R.F.leftChild.q := by
      rw [Farey.leftChild_p, Farey.leftChild_q]
      exact R.F.p_lt_D.le
    rw [spineIdx_spineW_left _ hle]
    unfold spineIdx
    rw [if_pos hle]
    have hRa : R.F.a1 = a := by
      rw [hRF, hPF]; exact hl1
    have hRb : R.F.b1 = b := by
      rw [hRF, hPF]; exact hl2
    show (⟨R.F.b1, R.F.a1⟩ : Σ _ : ℕ, ℕ) = ⟨b, a⟩
    rw [hRa, hRb]
  · show 3 / 10 * Real.sqrt t * gI ⟨b, a⟩ ≤
      ((nodeWork n C root (s, l ++ true :: List.replicate k false) : ℕ) : ℝ)
    rw [hclose.2]
    have hg : gI ⟨b, a⟩ = 1 / Real.sqrt ((a : ℝ) * (b : ℝ)) := by simp [gI]
    have hMp : M.F.p = a * b := by
      rw [hMF, (spineW_left_pq R.F k).1, hRp]
    have hMpR : (M.F.p : ℝ) = (a : ℝ) * (b : ℝ) := by rw [hMp, Nat.cast_mul]
    have hm1 : (1 : ℝ) ≤ (M.F.p : ℝ) := Nat.one_le_cast.mpr hMp0
    have ho1 : (1 : ℝ) ≤ (M.F.q : ℝ) := Nat.one_le_cast.mpr hMq0
    have hmt : (M.F.p : ℝ) ≤ 9 / 10000000 * t := by
      rw [hMp]; exact hab'
    have hDpos : (0 : ℝ) < (M.F.D : ℝ) := by
      exact_mod_cast lt_trans hMp0 M.F.p_lt_D
    have hlam := lam_work_lower n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) t hx.ht800 hx.ht3 hm1 ho1
      hmt hDpos hMD
    have hw := work_real_ge _ _ _ hl1' hl2'
    rw [hg]
    calc 3 / 10 * Real.sqrt t * (1 / Real.sqrt ((a : ℝ) * (b : ℝ)))
        = 3 / 10 * (Real.sqrt t / Real.sqrt (M.F.p : ℝ)) := by rw [hMpR]; ring
      _ ≤ _ := hlam.trans hw

/-! ### `hex` -/

theorem hex_of_ctx (n C F : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (t : ℝ) (X : ℕ)
    (hx : HexCtx n C F root rs t X) (κ₀ : ℝ) (hκ₀ : κ₀ ≤ 3 / 10) :
    ∀ y ∈ Vc X, ∃ x : ℕ × List Bool, x.1 ∈ rs ∧ x.2 ∈ fbP n C F (root x.1) ∧
      (spineIdx (nodeF x)).1 = y ∧ κ₀ * Real.sqrt t * gI y ≤ (nodeWork n C root x : ℝ) := by
  intro y hy
  obtain ⟨hyp, hcop'⟩ := Finset.mem_filter.mp hy
  obtain ⟨b, a⟩ := y
  have hcop : Nat.Coprime a b := hcop'
  obtain ⟨hb1, hba, hab⟩ := mem_pairs.mp hyp
  have hgoal : HexGoal n C F root rs t ⟨b, a⟩ := by
    by_cases hb : b = 1
    · subst hb
      exact hex_root_case n C F root rs t X hx a (by omega) (by omega)
    · exact hex_left_case n C F root rs t X hx a b (by omega) hba hab hcop
  obtain ⟨x, h1, h2, h3, h4⟩ := hgoal
  refine ⟨x, h1, h2, h3, ?_⟩
  have hg0 : 0 ≤ gI ⟨b, a⟩ := by unfold gI; positivity
  have hs0 : 0 ≤ Real.sqrt t := Real.sqrt_nonneg t
  calc κ₀ * Real.sqrt t * gI ⟨b, a⟩ ≤ 3 / 10 * Real.sqrt t * gI ⟨b, a⟩ :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hκ₀ hs0) hg0
    _ ≤ _ := h4

end Sladkey
end DirichletDivisor
