import DirichletDivisor.Sladkey.SurvHexAssemblyWide
import DirichletDivisor.Sladkey.SurvLeftFallbackWide
import DirichletDivisor.Sladkey.SurvCtxWideG

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

abbrev HexGoalWide (n C F : ℕ) (root : ℕ → Node)
    (rs : Finset ℕ) (t : ℝ) (y : Σ _ : ℕ, ℕ) : Prop :=
  ∃ x : ℕ × List Bool, x.1 ∈ rs ∧
    x.2 ∈ fbP n C F (root x.1) ∧
    (spineIdx (nodeF x)).1 = y ∧
    (6 / 25 : ℝ) * Real.sqrt t * gI y ≤ (nodeWork n C root x : ℝ)

/-- Close a wide fallback witness as an element of the modeled factor base. -/
theorem hex_close_survival_wide
    (n C F : ℕ) (hF : Nat.sqrt n ≤ F)
    (root : ℕ → Node) (hroot : ∀ s, (root s).F = rootS s)
    (t : ℝ) (ht3 : (n : ℝ) = t ^ 3) (ht4000 : 4000 ≤ t)
    (s : ℕ) (l : List Bool) (M : Node)
    (r : FallbackReason) (w : ℕ)
    (hpath : pathNode n C (root s) l = some M)
    (hstep : step n C M = .leaf (.fallback r) w)
    (hD : (M.F.D : ℝ) ≤ 61 / 100 * t) :
    l ∈ fbP n C F (root s) ∧ nodeWork n C root (s, l) = w := by
  refine hex_close n C F hF root hroot t ht3
    (by linarith [ht4000]) s l M r w hpath hstep ?_
  linarith

/-- The b=1 case of the wide hex witness theorem. -/
theorem hex_root_case_survival_wide
    (n C F : ℕ) (root : ℕ → Node) (rs : Finset ℕ)
    (t : ℝ) (X : ℕ)
    (hx : HexCtxWide n C F root rs t X)
    (a : ℕ) (ha1 : 1 ≤ a) (haX : a ≤ X) :
    HexGoalWide n C F root rs t ⟨1, a⟩ := by
  classical
  have ht : 0 < t := by linarith [hx.ht4000]
  have has : a ∈ rs := hx.hcov a ha1 haX
  have hRD := hx.hRD a has
  have hF0 : (root a).F = rootS a := hx.hroot a
  have hq : (root a).F.q = a := by
    rw [hF0]
    show a * 1 = a
    exact Nat.mul_one a
  have hDe : (root a).F.D = 4 * a + 2 := by
    rw [hF0]
    show (a + 1 + a) * (1 + 1) = 4 * a + 2
    ring
  have haR : (a : ℝ) + 1 ≤ t / 3700 := by
    have hle : (a : ℝ) ≤ (X : ℝ) := by exact_mod_cast haX
    linarith [hx.hXt]
  have hB : (a : ℝ) ≤ t / 3700 := by linarith
  have hm1 : (root a).F.m ≤ a := by
    have h1 : (root a).F.m ≤ (root a).F.q := by
      unfold Farey.m
      exact min_le_right _ _
    omega
  have hDsmall : (root a).F.D ≤ 9 * a := by
    rw [hDe]
    have haNat : 1 ≤ a := ha1
    omega
  have hQ : SmallQWide t (root a).F :=
    smallQWide_of_nat t _ a hm1 hDsmall (by linarith [hB])
  have hH := hx.hbr a has [] (root a) (pathNode_nil n C (root a)) hQ
  have hqs : ((root a).F.q : ℝ) ≤ t / 3700 := by
    rw [hq]
    exact hB
  have hDH : ((root a).F.D : ℝ) ≤ 9 * t / 3700 := by
    rw [hDe]
    have haNatR : (1 : ℝ) ≤ a := by exact_mod_cast ha1
    push_cast
    nlinarith [haR]
  have hq0 : 0 < (root a).F.q := by rw [hq]; omega
  obtain ⟨k, M, r, hk, hpath, hMF, hstep, hMD, hl1, hl2⟩ :=
    right_spine_fallback_survival_wide n C hx.hC hx.hn6 (root a)
      (Or.inl hRD) t ht hx.ht4000 hx.ht3 hq0 hqs hDH hH
  obtain ⟨-, hp0, hq0', -, -, -, -, -⟩ :=
    path_ctxG_wide n C hx.hC (root a) hRD
      (List.replicate k true) M hpath
  have hMq : M.F.q = a := by
    rw [hMF, (spineW_right_pq (root a).F k).1, hq]
  have hclose := hex_close_survival_wide n C F hx.hF root hx.hroot
    t hx.ht3 hx.ht4000 a (List.replicate k true) M r _ hpath hstep hMD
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
    rfl
  · show (6 / 25 : ℝ) * Real.sqrt t * gI ⟨1, a⟩ ≤
      (nodeWork n C root (a, List.replicate k true) : ℝ)
    rw [hclose.2]
    have hg : gI ⟨1, a⟩ = 1 / Real.sqrt (a : ℝ) := by simp [gI]
    have hMqR : (M.F.q : ℝ) = a := by exact_mod_cast hMq
    have hmt : (M.F.q : ℝ) ≤ t / 3700 := by rw [hMqR]; exact hB
    have hDpos : (0 : ℝ) < (M.F.D : ℝ) := by
      exact_mod_cast lt_trans hq0' M.F.q_lt_D
    have hlam : (6 / 25 : ℝ) * (Real.sqrt t / Real.sqrt (M.F.q : ℝ)) ≤
        LamOf n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) - 19 / 2 := by
      by_cases hlarge : 1000 * M.F.q ≤ M.F.D
      · have hDeM : M.F.D = M.F.q + M.F.p + M.F.K := by
          have := M.F.D_eq
          omega
        have hKeM : M.F.K ^ 2 = 4 * M.F.q * M.F.p + 1 := by
          rw [M.F.K_sq]
          ring
        have hmoNat := pq_ge_fifty M.F.q M.F.p M.F.K M.F.D
          hDeM hKeM hq0' hlarge
        have hmo : (50 : ℝ) ≤ (M.F.q : ℝ) * (M.F.p : ℝ) := by
          exact_mod_cast hmoNat
        have hm : (1 : ℝ) ≤ (M.F.q : ℝ) := by exact_mod_cast hq0'
        have ho : (1 : ℝ) ≤ (M.F.p : ℝ) := by
          have hpqM : M.F.q < M.F.p := by
            rw [hMF]
            obtain ⟨j, hj⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
            rw [hj, spineW_succ]
            show (spineW (root a).F true j).rightChild.q <
              (spineW (root a).F true j).rightChild.p
            rw [Farey.rightChild_p, Farey.rightChild_q]
            exact (spineW (root a).F true j).q_lt_D
          exact_mod_cast (Nat.one_le_of_lt hpqM)
        exact lam_work_lower_wide_3500 n (M.F.q : ℝ) (M.F.p : ℝ)
          (M.F.D : ℝ) t hx.ht3 hm ho (by nlinarith [ht, hmt]) hmo hDpos hMD
      · have hDle : (M.F.D : ℝ) ≤ 1000 * (M.F.q : ℝ) := by
          have hNat : M.F.D ≤ 1000 * M.F.q := by omega
          exact_mod_cast hNat
        have hm : 1 ≤ (M.F.q : ℝ) := by exact_mod_cast hq0'
        have ho : 1 ≤ (M.F.p : ℝ) := by
          have hpqM : M.F.q < M.F.p := by
            rw [hMF]
            obtain ⟨j, hj⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
            rw [hj, spineW_succ]
            show (spineW (root a).F true j).rightChild.q <
              (spineW (root a).F true j).rightChild.p
            rw [Farey.rightChild_p, Farey.rightChild_q]
            exact (spineW (root a).F true j).q_lt_D
          exact_mod_cast (Nat.one_le_of_lt hpqM)
        exact lam_work_lower_early_wide_3500 n (M.F.q : ℝ) (M.F.p : ℝ)
          (M.F.D : ℝ) t hx.ht3 hm ho (by nlinarith [ht, hmt]) hDpos hDle
    have hw := work_real_ge _ _ _ hl1 hl2
    rw [hg]
    calc
      (6 / 25 : ℝ) * Real.sqrt t * (1 / Real.sqrt (a : ℝ))
          = (6 / 25 : ℝ) * (Real.sqrt t / Real.sqrt (M.F.q : ℝ)) := by
            rw [hMqR]
            ring
      _ ≤ _ := hlam.trans hw

/-- The b>=2 case of the wide hex witness theorem. -/
theorem hex_left_case_survival_wide
    (n C F : ℕ) (root : ℕ → Node) (rs : Finset ℕ)
    (t : ℝ) (X : ℕ)
    (hx : HexCtxWide n C F root rs t X)
    (a b : ℕ) (hb2 : 2 ≤ b) (hba : b ≤ a)
    (hab : a * b ≤ X) (hcop : Nat.Coprime a b) :
    HexGoalWide n C F root rs t ⟨b, a⟩ := by
  classical
  have ht : 0 < t := by linarith [hx.ht4000]
  have hb0 : 0 < b := by omega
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
  have hab' : ((a * b : ℕ) : ℝ) ≤ t / 3700 := by
    have h : ((a * b : ℕ) : ℝ) ≤ (X : ℝ) := by exact_mod_cast hab
    linarith [hx.hXt]
  obtain ⟨l, hla, hlb⟩ := sb_descent (r + β) (rootS s) r β a b le_rfl
    (by show a = r * (s + 1) + β * s; nlinarith [e2])
    (by show b = r * 1 + β * 1; omega) hr1 hβ1 hcop
  have hPD : ((rootS s).walk l).D = a * b := by
    unfold Farey.D
    rw [hla, hlb]
  have hQl : ∀ r', r' <+: l →
      SmallQWide t ((root s).F.walk r') := by
    intro r' hr'
    rw [hx.hroot s]
    obtain ⟨h1, h2⟩ := prefix_small (rootS s) r' l hr'
    rw [hPD] at h1 h2
    refine smallQWide_of_nat t _ (a * b) h1 ?_ (by linarith [hab'])
    omega
  obtain ⟨P, hP⟩ :=
    path_exists_of_small n C (root s) (SmallQWide t) (hx.hbr s hsmem) l hQl
  have hPF : P.F = (rootS s).walk l := by
    rw [pathNode_F n C l (root s) P hP, hx.hroot s]
  have hQP : SmallQWide t P.F := by
    rw [hPF]
    have hql := hQl l (List.prefix_refl l)
    rw [hx.hroot s] at hql
    exact hql
  obtain ⟨w, L, R, hs'⟩ := hx.hbr s hsmem l P hP hQP
  have hRF : R.F = P.F.rightChild :=
    (step_branch_F n C P L R w hs').2
  have hPR : pathNode n C (root s) (l ++ [true]) = some R := by
    rw [pathNode_append n C l [true] (root s) P hP,
      pathNode_cons_branch n C P L R true [] w hs', pathNode_nil]
    rfl
  have hPDa : P.F.D = a * b := by rw [hPF]; exact hPD
  have hRp : R.F.p = a * b := by
    rw [hRF, Farey.rightChild_p]
    exact hPDa
  have hRD4 : R.F.D ≤ 4 * (a * b) := by
    have h1 : R.F.D ≤ 4 * P.F.D := by
      rw [hRF]
      exact rightChild_D_le4 P.F
    calc
      R.F.D ≤ 4 * P.F.D := h1
      _ = 4 * (a * b) := by rw [hPDa]
  have hRm : R.F.m ≤ a * b := by
    have h1 : R.F.m ≤ R.F.q := by
      unfold Farey.m
      exact min_le_right _ _
    have h2 : R.F.q < a * b := by
      rw [hRF, Farey.rightChild_q, ← hPDa]
      exact P.F.q_lt_D
    omega
  have hQR : SmallQWide t R.F :=
    smallQWide_of_nat t _ (a * b) hRm (by omega) (by linarith [hab'])
  have hH := hx.hbr s hsmem (l ++ [true]) R hPR hQR
  obtain ⟨hOff, hp0, hq0, h6, -, -, -, -⟩ :=
    path_ctxG_wide n C hx.hC (root s) hRD l P hP
  have hhead : LeftHeadWideG n C R :=
    Or.inr ⟨P, L, w, hs', hOff, hp0, hq0, h6⟩
  have hab0 : 0 < a * b := Nat.mul_pos (by omega) hb0
  have hRp0 : 0 < R.F.p := by rw [hRp]; exact hab0
  have hRps : (R.F.p : ℝ) ≤ t / 3700 := by rw [hRp]; exact hab'
  have hRDH : (R.F.D : ℝ) ≤ 9 * t / 3700 := by
    have h : (R.F.D : ℝ) ≤ 4 * ((a * b : ℕ) : ℝ) := by exact_mod_cast hRD4
    nlinarith [hab']
  obtain ⟨k, M, r', hk, hpath, hMF, hstep, hMD, hl1, hl2⟩ :=
    left_spine_fallback_survival_wide n C hx.hC hx.hn6 R hhead
      t ht hx.ht4000 hx.ht3 hRp0 hRps hRDH hH
  have hpathx :
      pathNode n C (root s) (l ++ true :: List.replicate k false) = some M := by
    rw [pathNode_append n C l (true :: List.replicate k false) (root s) P hP,
      pathNode_cons_branch n C P L R true _ w hs']
    exact hpath
  obtain ⟨-, hMp0, hMq0, -, -, -, -, -⟩ :=
    path_ctxG_wide n C hx.hC (root s) hRD
      (l ++ true :: List.replicate k false) M hpathx
  have hclose := hex_close_survival_wide n C F hx.hF root hx.hroot
    t hx.ht3 hx.ht4000 s (l ++ true :: List.replicate k false)
    M r' _ hpathx hstep hMD
  have hnodeF :
      nodeF (s, l ++ true :: List.replicate k false) = spineW R.F false k := by
    rw [← hMF]
    exact (pathNode_nodeF n C root hx.hroot
      (s, l ++ true :: List.replicate k false) M hpathx).symm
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
      rw [hRF, hPF]
      exact hla
    have hRb : R.F.b1 = b := by
      rw [hRF, hPF]
      exact hlb
    show (⟨R.F.b1, R.F.a1⟩ : Σ _ : ℕ, ℕ) = ⟨b, a⟩
    rw [hRa, hRb]
  · show (6 / 25 : ℝ) * Real.sqrt t * gI ⟨b, a⟩ ≤
      (nodeWork n C root (s, l ++ true :: List.replicate k false) : ℝ)
    rw [hclose.2]
    have hg : gI ⟨b, a⟩ = 1 / Real.sqrt ((a : ℝ) * (b : ℝ)) := by simp [gI]
    have hMp : M.F.p = a * b := by
      rw [hMF, (spineW_left_pq R.F k).1, hRp]
    have hMpR : (M.F.p : ℝ) = (a : ℝ) * (b : ℝ) := by
      rw [hMp, Nat.cast_mul]
    have hDpos : (0 : ℝ) < (M.F.D : ℝ) := by
      exact_mod_cast lt_trans hMp0 M.F.p_lt_D
    have hmt : (M.F.p : ℝ) ≤ t / 3700 := by
      rw [hMp]
      exact hab'
    have hlam : (6 / 25 : ℝ) * (Real.sqrt t / Real.sqrt (M.F.p : ℝ)) ≤
        LamOf n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) - 19 / 2 := by
      by_cases hlarge : 1000 * M.F.p ≤ M.F.D
      · have hmoNat := pq_ge_fifty _ _ _ _
          M.F.D_eq M.F.K_sq hMp0 hlarge
        have hmo : (50 : ℝ) ≤ (M.F.p : ℝ) * (M.F.q : ℝ) := by
          exact_mod_cast hmoNat
        have hm : (1 : ℝ) ≤ (M.F.p : ℝ) := by exact_mod_cast hMp0
        have ho : (1 : ℝ) ≤ (M.F.q : ℝ) := by exact_mod_cast hMq0
        exact lam_work_lower_wide_3500 n (M.F.p : ℝ) (M.F.q : ℝ)
          (M.F.D : ℝ) t hx.ht3 hm ho (by nlinarith [ht, hmt]) hmo hDpos hMD
      · have hDle : (M.F.D : ℝ) ≤ 1000 * (M.F.p : ℝ) := by
          have hNat : M.F.D ≤ 1000 * M.F.p := by omega
          exact_mod_cast hNat
        have hm : 1 ≤ (M.F.p : ℝ) := by exact_mod_cast hMp0
        have ho : 1 ≤ (M.F.q : ℝ) := by exact_mod_cast hMq0
        exact lam_work_lower_early_wide_3500 n (M.F.p : ℝ) (M.F.q : ℝ)
          (M.F.D : ℝ) t hx.ht3 hm ho (by nlinarith [ht, hmt]) hDpos hDle
    have hw := work_real_ge _ _ _ hl1 hl2
    rw [hg]
    calc
      (6 / 25 : ℝ) * Real.sqrt t *
          (1 / Real.sqrt ((a : ℝ) * (b : ℝ)))
          = (6 / 25 : ℝ) * (Real.sqrt t / Real.sqrt (M.F.p : ℝ)) := by
            rw [hMpR]
            ring
      _ ≤ _ := hlam.trans hw

/-- The wide hex witness theorem for every primitive vector in Vc X. -/
theorem hex_of_ctx_survival_wide
    (n C F : ℕ) (root : ℕ → Node) (rs : Finset ℕ)
    (t : ℝ) (X : ℕ)
    (hx : HexCtxWide n C F root rs t X) :
    ∀ y ∈ Vc X, ∃ x : ℕ × List Bool, x.1 ∈ rs ∧
      x.2 ∈ fbP n C F (root x.1) ∧
      (spineIdx (nodeF x)).1 = y ∧
      (6 / 25 : ℝ) * Real.sqrt t * gI y ≤ (nodeWork n C root x : ℝ) := by
  intro y hy
  obtain ⟨hyp, hcop'⟩ := Finset.mem_filter.mp hy
  obtain ⟨b, a⟩ := y
  have hcop : Nat.Coprime a b := hcop'
  obtain ⟨hb1, hba, hab⟩ := mem_pairs.mp hyp
  have hgoal : HexGoalWide n C F root rs t ⟨b, a⟩ := by
    by_cases hb : b = 1
    · subst hb
      exact hex_root_case_survival_wide n C F root rs t X hx a
        (by omega) (by omega)
    · exact hex_left_case_survival_wide n C F root rs t X hx a b
        (by omega) hba hab hcop
  obtain ⟨x, h1, h2, h3, h4⟩ := hgoal
  exact ⟨x, h1, h2, h3, h4⟩

end Sladkey
end DirichletDivisor
