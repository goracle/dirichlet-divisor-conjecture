import DirichletDivisor.Sladkey.SurvSpineIterRight
import DirichletDivisor.Sladkey.SurvLam

set_option linter.style.whitespace false

/-!
# Sladkey: spine fallbacks for small heads (the form used by the entry step of `hex`)

`left_spine_fallback` / `right_spine_fallback` assume `1000 p ≤ D(H)` and `400 ≤ D(H)` at the head.
At the entry nodes of `h0_proved` Thm 4 (`D(H) ≤ 4ab`, tiny) this fails, so here the hypotheses are

* `p ≤ 9·10⁻⁷ t` (left; `q` on the right), `D(H) ≤ 9·10⁻⁶ t`, `800 ≤ t`,

and the size conditions are derived:

* `spine_cross_aux'`, `left_spine_cross'`, `right_spine_cross'` : the crossing exists without the
  ratio hypothesis `400 p ≤ q` at the start (before `q ≥ 400 p`, `D_{j+1} ≤ 1206 p` is far below
  the crossing);
* early nodes (`1000 p > D`) get `Λ > 40` from `lam_gt_forty_small` (`c = 10⁻⁴`), later ones from
  `pq_ge_fifty` and `lam_ge_forty_cross`;
* at the crossing `D ≥ t/2` gives `1000 p ≤ D` and `400 ≤ D`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem cube_small_real (n : ℕ) (t x c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc : 25 * c ^ 3 < 4) (hx0 : 0 ≤ x) (hx : x ≤ c * t) : 25 * x ^ 3 < 4 * (n : ℝ) := by
  have hc0 : 0 ≤ c := by
    by_contra h
    push Not at h
    have : 0 < c * t := lt_of_le_of_lt hx0 (lt_of_le_of_lt hx (by nlinarith))
    nlinarith
  have h1 : x ^ 3 ≤ (c * t) ^ 3 := pow_le_pow_left₀ hx0 hx 3
  have h2 : (c * t) ^ 3 = c ^ 3 * t ^ 3 := by ring
  have h3 : 0 < (4 - 25 * c ^ 3) * t ^ 3 := mul_pos (by linarith) (pow_pos ht 3)
  rw [ht3]
  nlinarith [h1, h2, h3]

theorem D_ge_of_big (n D : ℕ) (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (h : 4 * n ≤ 25 * D ^ 3) : t / 2 ≤ (D : ℝ) := by
  by_contra hc
  push Not at hc
  have hR : (4 : ℝ) * (n : ℝ) ≤ 25 * (D : ℝ) ^ 3 := by exact_mod_cast h
  have hD0 : (0 : ℝ) ≤ D := Nat.cast_nonneg _
  have h3 : (D : ℝ) ^ 3 < (t / 2) ^ 3 := pow_lt_pow_left₀ hc hD0 (by norm_num)
  have e : (t / 2) ^ 3 = t ^ 3 / 8 := by ring
  rw [e] at h3
  rw [ht3] at hR
  nlinarith [pow_pos ht 3]

theorem farey_K_le (F : Farey) (h : 1 ≤ F.p + F.q) : F.K ≤ F.p + F.q := by
  by_contra hc
  have hc' : F.p + F.q + 1 ≤ F.K := by omega
  have h2 : (F.p + F.q + 1) ^ 2 ≤ F.K ^ 2 := Nat.pow_le_pow_left hc' 2
  have h3 : ((F.p : ℤ) + F.q + 1) ^ 2 ≤ (F.K : ℤ) ^ 2 := by exact_mod_cast h2
  have h4 : (F.K : ℤ) ^ 2 = 4 * F.p * F.q + 1 := by exact_mod_cast F.K_sq
  have h5 : (1 : ℤ) ≤ (F.p : ℤ) + F.q := by exact_mod_cast h
  nlinarith [sq_nonneg ((F.p : ℤ) - F.q)]

/-- Generic first crossing, with the ratio bound only needed at the crossing step itself. -/
theorem spine_cross_aux' (F : Farey) (b : Bool) (n : ℕ) (hn : 25 * F.D ^ 3 < 4 * n)
    (hratio : ∀ j, 25 * (spineW F b j).D ^ 3 < 4 * n →
      4 * n ≤ 25 * (spineW F b (j + 1)).D ^ 3 →
      25 * (spineW F b (j + 1)).D ≤ 28 * (spineW F b j).D) :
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
  exact ⟨j, hlt', hk, cube_ratio _ _ _ (hratio j hlt' hk) hlt'⟩

theorem left_spine_cross' (F : Farey) (n : ℕ) (hp : 0 < F.p)
    (hn : 25 * F.D ^ 3 < 4 * n) (hsm : 25 * (1206 * F.p) ^ 3 < 4 * n) :
    ∃ j, 25 * (spineW F false j).D ^ 3 < 4 * n ∧ 4 * n ≤ 25 * (spineW F false (j + 1)).D ^ 3 ∧
      390625 * (spineW F false (j + 1)).D ^ 3 < 87808 * n := by
  apply spine_cross_aux' F false n hn
  intro j hlt hbig
  obtain ⟨h1, h2⟩ := spineW_left_pq F j
  have hp' : 0 < (spineW F false j).p := by rw [h1]; exact hp
  by_cases h4 : 400 * (spineW F false j).p ≤ (spineW F false j).q
  · have hr := left_D_ratio (spineW F false j) hp' h4
    rw [spineW_succ]
    exact hr
  · exfalso
    push Not at h4
    have hKle := farey_K_le (spineW F false j) (by omega)
    have hD' : (spineW F false (j + 1)).D ≤ 1206 * F.p := by
      rw [spineW_succ]
      show (spineW F false j).leftChild.D ≤ 1206 * F.p
      rw [Farey.leftChild_D]
      omega
    have h5 := Nat.pow_le_pow_left hD' 3
    omega

theorem right_spine_cross' (F : Farey) (n : ℕ) (hq : 0 < F.q)
    (hn : 25 * F.D ^ 3 < 4 * n) (hsm : 25 * (1206 * F.q) ^ 3 < 4 * n) :
    ∃ j, 25 * (spineW F true j).D ^ 3 < 4 * n ∧ 4 * n ≤ 25 * (spineW F true (j + 1)).D ^ 3 ∧
      390625 * (spineW F true (j + 1)).D ^ 3 < 87808 * n := by
  apply spine_cross_aux' F true n hn
  intro j hlt hbig
  obtain ⟨h1, h2⟩ := spineW_right_pq F j
  have hq' : 0 < (spineW F true j).q := by rw [h1]; exact hq
  by_cases h4 : 400 * (spineW F true j).q ≤ (spineW F true j).p
  · have hr := right_D_ratio (spineW F true j) hq' h4
    rw [spineW_succ]
    exact hr
  · exfalso
    push Not at h4
    have hKle := farey_K_le (spineW F true j) (by omega)
    have hD' : (spineW F true (j + 1)).D ≤ 1206 * F.q := by
      rw [spineW_succ]
      show (spineW F true j).rightChild.D ≤ 1206 * F.q
      rw [Farey.rightChild_D]
      omega
    have h5 := Nat.pow_le_pow_left hD' 3
    omega

/-! ### Left spine -/

theorem left_spine_fallback2_with_lower_det (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (H : Node) (hhead : LeftHeadG n C H) (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (ht800 : 800 ≤ t) (hp : 0 < H.F.p) (hps : (H.F.p : ℝ) ≤ 9 / 10000000 * t)
    (hDH : (H.F.D : ℝ) ≤ 9 / 1000000 * t)
    (hH : ∃ (w : ℕ) (L R : Node), step n C H = .branch w L R) :
    ∃ (k : ℕ) (M : Node) (r : FallbackReason), 1 ≤ k ∧
      pathNode n C H (List.replicate k false) = some M ∧ M.F = spineW H.F false k ∧
      step n C M = .leaf (.fallback r) (1 + min (postStrip n M).w (postStrip n M).h) ∧
      (M.F.D : ℝ) ≤ 62 / 100 * t ∧
      t / 2 ≤ (M.F.D : ℝ) ∧
      LamOf n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).w : ℝ) ∧
      LamOf n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).h : ℝ) := by
  classical
  have hn : 0 < n := by omega
  have hpt : (H.F.p : ℝ) ≤ t / 10000 := by linarith
  have hlcD : H.F.leftChild.D ≤ 4 * H.F.D := by
    rw [Farey.leftChild_D, Farey.D_eq]; omega
  have hlcR : (H.F.leftChild.D : ℝ) ≤ 36 / 1000000 * t := by
    have h : (H.F.leftChild.D : ℝ) ≤ 4 * (H.F.D : ℝ) := by exact_mod_cast hlcD
    linarith
  have hD1 : 25 * H.F.leftChild.D ^ 3 < 4 * n := by
    have := cube_small_real n t (H.F.leftChild.D : ℝ) (36 / 1000000) ht ht3 (by norm_num)
      (Nat.cast_nonneg _) hlcR
    exact_mod_cast this
  have hsm : 25 * (1206 * H.F.p) ^ 3 < 4 * n := by
    have hx : ((1206 * H.F.p : ℕ) : ℝ) ≤ 11 / 10000 * t := by
      push_cast; linarith
    have := cube_small_real n t ((1206 * H.F.p : ℕ) : ℝ) (11 / 10000) ht ht3 (by norm_num)
      (Nat.cast_nonneg _) hx
    exact_mod_cast this
  have hp' : 0 < H.F.leftChild.p := by rw [Farey.leftChild_p]; exact hp
  obtain ⟨jc, hj1, hj2, hj3⟩ := left_spine_cross' H.F.leftChild n hp' hD1
    (by rw [Farey.leftChild_p]; exact hsm)
  have hj1' : 25 * (spineW H.F false (jc + 1)).D ^ 3 < 4 * n := by
    rw [spineW_leftChild_shift]; exact hj1
  have hj2' : 4 * n ≤ 25 * (spineW H.F false (jc + 1 + 1)).D ^ 3 := by
    rw [spineW_leftChild_shift]; exact hj2
  have hj3' : 390625 * (spineW H.F false (jc + 1 + 1)).D ^ 3 < 87808 * n := by
    rw [spineW_leftChild_shift]; exact hj3
  have hcurvG : ∀ j, j ≤ jc + 1 → 25 * (spineW H.F false j).D ^ 3 < 4 * n := by
    intro j hj
    have hm := spineW_D_mono H.F false hj
    have h3 := Nat.pow_le_pow_left hm 3
    omega
  have hD62 : ∀ j, j ≤ jc + 1 + 1 → ((spineW H.F false j).D : ℝ) ≤ 62 / 100 * t := by
    intro j hj
    have h1 := D_le_of_cross n _ t ht ht3 hj3'
    have h2 : ((spineW H.F false j).D : ℝ) ≤ ((spineW H.F false (jc + 1 + 1)).D : ℝ) := by
      exact_mod_cast spineW_D_mono H.F false hj
    linarith
  have hDhalf : t / 2 ≤ ((spineW H.F false (jc + 1 + 1)).D : ℝ) :=
    D_ge_of_big n _ t ht ht3 hj2'
  have hpG : ∀ j, (spineW H.F false j).p = H.F.p := fun j => (spineW_left_pq H.F j).1
  have hqG1 : ∀ j, 1 ≤ (spineW H.F false (j + 1)).q := by
    intro j
    rw [spineW_succ]
    show 1 ≤ (spineW H.F false j).leftChild.q
    rw [Farey.leftChild_q]
    have h1 := (spineW H.F false j).p_lt_D
    have h2 := hpG j
    omega
  have hstA : ∀ k, BrL n C H k → ∀ j, j < k →
      step n C (leftIter n C H j) = .branch (widOf n C (leftIter n C H j))
        (leftIter n C H (j + 1)) (rightOf n C (leftIter n C H j)) := by
    intro k hbr j hj
    obtain ⟨w, L, R, hs⟩ := hbr j hj
    exact leftIter_step n C H j w L R hs
  have hhA : ∀ k, BrL n C H k → ∀ j, 1 ≤ j → j < k → 11 ≤ (leftIter n C H j).w := by
    intro k hbr j _ hj
    obtain ⟨w, L, R, hs⟩ := hbr j hj
    have h1 := (step_branch_dims n C _ L R w hs).1
    have h2 := postStrip_w_le n (leftIter n C H j)
    omega
  have hFA : ∀ k, BrL n C H k → (leftIter n C H k).F = spineW H.F false k :=
    fun k hbr => leftIter_F n C H k hbr
  have hLam : ∀ m, BrL n C H (m + 1) → m + 1 ≤ jc + 1 + 1 → 0 < (leftIter n C H (m + 1)).F.p →
      40 ≤ LamOf n ((leftIter n C H (m + 1)).F.p : ℝ) ((leftIter n C H (m + 1)).F.q : ℝ)
        ((leftIter n C H (m + 1)).F.D : ℝ) := by
    intro m hbr hk hp0
    have hF := hFA (m + 1) hbr
    have hpk : (leftIter n C H (m + 1)).F.p = H.F.p := by rw [hF]; exact hpG (m + 1)
    have hq1 : 1 ≤ (leftIter n C H (m + 1)).F.q := by rw [hF]; exact hqG1 m
    have hDpos : 0 < (leftIter n C H (m + 1)).F.D :=
      lt_of_lt_of_le hp0 (leftIter n C H (m + 1)).F.p_lt_D.le
    by_cases h1000 : 1000 * (leftIter n C H (m + 1)).F.p ≤ (leftIter n C H (m + 1)).F.D
    · have hmo' : 50 ≤ (leftIter n C H (m + 1)).F.p * (leftIter n C H (m + 1)).F.q :=
        pq_ge_fifty _ _ _ _ (leftIter n C H (m + 1)).F.D_eq (leftIter n C H (m + 1)).F.K_sq
          hp0 h1000
      have hDt : ((leftIter n C H (m + 1)).F.D : ℝ) ≤ 62 / 100 * t := by
        rw [hF]; exact hD62 (m + 1) hk
      have hmp' : ((leftIter n C H (m + 1)).F.p : ℝ) ≤ 1 / 10000 * t := by
        rw [hpk]; linarith
      have hmo : (50 : ℝ) ≤ ((leftIter n C H (m + 1)).F.p : ℝ) *
          ((leftIter n C H (m + 1)).F.q : ℝ) := by
        exact_mod_cast hmo'
      have hq0 : 0 < (leftIter n C H (m + 1)).F.q := hq1
      exact lam_ge_forty_cross n _ _ _ t (by exact_mod_cast hp0) (by exact_mod_cast hq0)
        (by exact_mod_cast hDpos) ht ht3 hmo hDt hmp'
    · push Not at h1000
      have hDle : ((leftIter n C H (m + 1)).F.D : ℝ) ≤
          1000 * ((leftIter n C H (m + 1)).F.p : ℝ) := by
        exact_mod_cast h1000.le
      have hmt : ((leftIter n C H (m + 1)).F.p : ℝ) ≤ 1 / 10000 * t := by
        rw [hpk]; linarith
      have hDt : ((leftIter n C H (m + 1)).F.D : ℝ) ≤ 9 * (1 / 10000) * t := by
        rw [hpk] at hDle; linarith
      exact (lam_gt_forty_small n _ _ _ t (1 / 10000) (Nat.one_le_cast.mpr hp0)
        (Nat.one_le_cast.mpr hq1) (by exact_mod_cast hDpos) ht ht3 le_rfl hmt hDt).le
  have hcurvA : ∀ k, BrL n C H k → ∀ j, j < k → j ≤ jc + 1 →
      25 * (leftIter n C H j).F.D ^ 3 < 4 * n := by
    intro k hbr j hj hjc
    have hbj : BrL n C H j := fun i hi => hbr i (by omega)
    rw [hFA j hbj]
    exact hcurvG j hjc
  by_contra hnG
  have hall : ∀ m, m ≤ jc + 1 → BrL n C H (m + 1) := by
    intro m
    induction m with
    | zero =>
      intro _ j hj
      have hj0 : j = 0 := by omega
      subst hj0
      exact hH
    | succ m ih =>
      intro hm
      have hbr : BrL n C H (m + 1) := ih (by omega)
      have hcA : ∀ j, j ≤ m → 25 * (leftIter n C H j).F.D ^ 3 < 4 * n :=
        fun j hj => hcurvA (m + 1) hbr j (by omega) (by omega)
      have hmpA : ((leftIter n C H (m + 1)).F.p : ℝ) ≤ t / 10000 := by
        rw [hFA (m + 1) hbr, hpG]; exact hpt
      rcases left_dichotomy_of_chain n C hC hn6 (leftIter n C H)
          (fun j => rightOf n C (leftIter n C H j)) (fun j => widOf n C (leftIter n C H j)) m
          hhead (hstA (m + 1) hbr) (hhA (m + 1) hbr) t ht ht3 hcA hmpA
          (hLam m hbr (by omega)) with hb | ⟨r, hr, hw1, hw2⟩
      · obtain ⟨w', L, R, hs⟩ := hb
        intro j hj
        by_cases hjm : j < m + 1
        · exact hbr j hjm
        · have hjm' : j = m + 1 := by omega
          subst hjm'
          exact ⟨w', L, R, hs⟩
      · exfalso
        apply hnG
        refine ⟨m + 1, leftIter n C H (m + 1), r, by omega,
          pathNode_leftIter n C (m + 1) H hbr, hFA (m + 1) hbr, hr, ?_, hw1, hw2⟩
        rw [hFA (m + 1) hbr]
        exact hD62 (m + 1) (by omega)
  have hbrF : BrL n C H (jc + 1 + 1) := hall (jc + 1) le_rfl
  have hcA : ∀ j, j ≤ jc + 1 → 25 * (leftIter n C H j).F.D ^ 3 < 4 * n :=
    fun j hj => hcurvA (jc + 1 + 1) hbrF j (by omega) hj
  have hFe := hFA (jc + 1 + 1) hbrF
  have hbig : 4 * n ≤ 25 * (leftIter n C H (jc + 1 + 1)).F.D ^ 3 := by
    rw [hFe]; exact hj2'
  have hcross : 390625 * (leftIter n C H (jc + 1 + 1)).F.D ^ 3 < 87808 * n := by
    rw [hFe]; exact hj3'
  have hpe : (leftIter n C H (jc + 1 + 1)).F.p = H.F.p := by rw [hFe]; exact hpG _
  have hDhalf' : t / 2 ≤ ((leftIter n C H (jc + 1 + 1)).F.D : ℝ) := by
    rw [hFe]; exact hDhalf
  have h1000e : 1000 * (leftIter n C H (jc + 1 + 1)).F.p ≤ (leftIter n C H (jc + 1 + 1)).F.D := by
    have h : ((1000 * (leftIter n C H (jc + 1 + 1)).F.p : ℕ) : ℝ) ≤
        ((leftIter n C H (jc + 1 + 1)).F.D : ℝ) := by
      push_cast; rw [hpe]; linarith
    exact_mod_cast h
  have h400e : 400 ≤ (leftIter n C H (jc + 1 + 1)).F.D := by
    have h : ((400 : ℕ) : ℝ) ≤ ((leftIter n C H (jc + 1 + 1)).F.D : ℝ) := by
      push_cast; linarith
    exact_mod_cast h
  have hmpe : ((leftIter n C H (jc + 1 + 1)).F.p : ℝ) ≤ t / 10000 := by
    rw [hpe]; exact hpt
  obtain ⟨r, hr, hw1, hw2⟩ := left_fallback_of_chain n C hC hn6 (leftIter n C H)
    (fun j => rightOf n C (leftIter n C H j)) (fun j => widOf n C (leftIter n C H j)) (jc + 1)
    hhead (hstA (jc + 1 + 1) hbrF) (hhA (jc + 1 + 1) hbrF) t ht ht3 hcA hbig hcross h1000e h400e
    hmpe
  apply hnG
  refine ⟨jc + 1 + 1, leftIter n C H (jc + 1 + 1), r, by omega,
    pathNode_leftIter n C (jc + 1 + 1) H hbrF, hFe, hr, ?_, ?_, hw1, hw2⟩
  · rw [hFe]
    exact hD62 (jc + 1 + 1) le_rfl
  · exact hDhalf'

/-- Compatibility interface for callers using the original small-left-spine result. -/
theorem left_spine_fallback2 (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (H : Node) (hhead : LeftHeadG n C H) (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (ht800 : 800 ≤ t) (hp : 0 < H.F.p) (hps : (H.F.p : ℝ) ≤ 9 / 10000000 * t)
    (hDH : (H.F.D : ℝ) ≤ 9 / 1000000 * t)
    (hH : ∃ (w : ℕ) (L R : Node), step n C H = .branch w L R) :
    ∃ (k : ℕ) (M : Node) (r : FallbackReason), 1 ≤ k ∧
      pathNode n C H (List.replicate k false) = some M ∧ M.F = spineW H.F false k ∧
      step n C M = .leaf (.fallback r) (1 + min (postStrip n M).w (postStrip n M).h) ∧
      (M.F.D : ℝ) ≤ 62 / 100 * t ∧
      LamOf n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).w : ℝ) ∧
      LamOf n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).h : ℝ) := by
  obtain ⟨k, M, r, hk, hpath, hF, hstep, hDupper, _hDlower, hw, hh⟩ :=
    left_spine_fallback2_with_lower_det n C hC hn6 H hhead t ht ht3 ht800
      hp hps hDH hH
  exact ⟨k, M, r, hk, hpath, hF, hstep, hDupper, hw, hh⟩

/-! ### Right spine -/

theorem right_spine_fallback2_with_lower_det (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (H : Node) (hhead : RightHeadG n C H) (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (ht800 : 800 ≤ t) (hq : 0 < H.F.q) (hqs : (H.F.q : ℝ) ≤ 9 / 10000000 * t)
    (hDH : (H.F.D : ℝ) ≤ 9 / 1000000 * t)
    (hH : ∃ (w : ℕ) (L R : Node), step n C H = .branch w L R) :
    ∃ (k : ℕ) (M : Node) (r : FallbackReason), 1 ≤ k ∧
      pathNode n C H (List.replicate k true) = some M ∧ M.F = spineW H.F true k ∧
      step n C M = .leaf (.fallback r) (1 + min (postStrip n M).w (postStrip n M).h) ∧
      (M.F.D : ℝ) ≤ 62 / 100 * t ∧
      t / 2 ≤ (M.F.D : ℝ) ∧
      LamOf n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).w : ℝ) ∧
      LamOf n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).h : ℝ) := by
  classical
  have hn : 0 < n := by omega
  have hqt : (H.F.q : ℝ) ≤ t / 10000 := by linarith
  have hrcD : H.F.rightChild.D ≤ 4 * H.F.D := by
    rw [Farey.rightChild_D, Farey.D_eq]; omega
  have hrcR : (H.F.rightChild.D : ℝ) ≤ 36 / 1000000 * t := by
    have h : (H.F.rightChild.D : ℝ) ≤ 4 * (H.F.D : ℝ) := by exact_mod_cast hrcD
    linarith
  have hD1 : 25 * H.F.rightChild.D ^ 3 < 4 * n := by
    have := cube_small_real n t (H.F.rightChild.D : ℝ) (36 / 1000000) ht ht3 (by norm_num)
      (Nat.cast_nonneg _) hrcR
    exact_mod_cast this
  have hsm : 25 * (1206 * H.F.q) ^ 3 < 4 * n := by
    have hx : ((1206 * H.F.q : ℕ) : ℝ) ≤ 11 / 10000 * t := by
      push_cast; linarith
    have := cube_small_real n t ((1206 * H.F.q : ℕ) : ℝ) (11 / 10000) ht ht3 (by norm_num)
      (Nat.cast_nonneg _) hx
    exact_mod_cast this
  have hq' : 0 < H.F.rightChild.q := by rw [Farey.rightChild_q]; exact hq
  obtain ⟨jc, hj1, hj2, hj3⟩ := right_spine_cross' H.F.rightChild n hq' hD1
    (by rw [Farey.rightChild_q]; exact hsm)
  have hj1' : 25 * (spineW H.F true (jc + 1)).D ^ 3 < 4 * n := by
    rw [spineW_rightChild_shift]; exact hj1
  have hj2' : 4 * n ≤ 25 * (spineW H.F true (jc + 1 + 1)).D ^ 3 := by
    rw [spineW_rightChild_shift]; exact hj2
  have hj3' : 390625 * (spineW H.F true (jc + 1 + 1)).D ^ 3 < 87808 * n := by
    rw [spineW_rightChild_shift]; exact hj3
  have hcurvG : ∀ j, j ≤ jc + 1 → 25 * (spineW H.F true j).D ^ 3 < 4 * n := by
    intro j hj
    have hm := spineW_D_mono H.F true hj
    have h3 := Nat.pow_le_pow_left hm 3
    omega
  have hD62 : ∀ j, j ≤ jc + 1 + 1 → ((spineW H.F true j).D : ℝ) ≤ 62 / 100 * t := by
    intro j hj
    have h1 := D_le_of_cross n _ t ht ht3 hj3'
    have h2 : ((spineW H.F true j).D : ℝ) ≤ ((spineW H.F true (jc + 1 + 1)).D : ℝ) := by
      exact_mod_cast spineW_D_mono H.F true hj
    linarith
  have hDhalf : t / 2 ≤ ((spineW H.F true (jc + 1 + 1)).D : ℝ) :=
    D_ge_of_big n _ t ht ht3 hj2'
  have hqG : ∀ j, (spineW H.F true j).q = H.F.q := fun j => (spineW_right_pq H.F j).1
  have hpG1 : ∀ j, 1 ≤ (spineW H.F true (j + 1)).p := by
    intro j
    rw [spineW_succ]
    show 1 ≤ (spineW H.F true j).rightChild.p
    rw [Farey.rightChild_p]
    have h1 := (spineW H.F true j).q_lt_D
    have h2 := hqG j
    omega
  have hstA : ∀ k, BrR n C H k → ∀ j, j < k →
      step n C (rightIter n C H j) = .branch (widOf n C (rightIter n C H j))
        (leftOf n C (rightIter n C H j)) (rightIter n C H (j + 1)) := by
    intro k hbr j hj
    obtain ⟨w, L, R, hs⟩ := hbr j hj
    exact rightIter_step n C H j w L R hs
  have hhA : ∀ k, BrR n C H k → ∀ j, 1 ≤ j → j < k → 11 ≤ (rightIter n C H j).h := by
    intro k hbr j _ hj
    obtain ⟨w, L, R, hs⟩ := hbr j hj
    have h1 := (step_branch_dims n C _ L R w hs).2
    have h2 := postStrip_h_le n (rightIter n C H j)
    omega
  have hFA : ∀ k, BrR n C H k → (rightIter n C H k).F = spineW H.F true k :=
    fun k hbr => rightIter_F n C H k hbr
  have hLam : ∀ m, BrR n C H (m + 1) → m + 1 ≤ jc + 1 + 1 →
      0 < (rightIter n C H (m + 1)).F.q → 0 < (rightIter n C H (m + 1)).F.p →
      40 ≤ LamOf n ((rightIter n C H (m + 1)).F.q : ℝ) ((rightIter n C H (m + 1)).F.p : ℝ)
        ((rightIter n C H (m + 1)).F.D : ℝ) := by
    intro m hbr hk hq0 _
    have hF := hFA (m + 1) hbr
    have hqk : (rightIter n C H (m + 1)).F.q = H.F.q := by rw [hF]; exact hqG (m + 1)
    have hp1 : 1 ≤ (rightIter n C H (m + 1)).F.p := by rw [hF]; exact hpG1 m
    have hDpos : 0 < (rightIter n C H (m + 1)).F.D :=
      lt_of_lt_of_le hq0 (rightIter n C H (m + 1)).F.q_lt_D.le
    by_cases h1000 : 1000 * (rightIter n C H (m + 1)).F.q ≤ (rightIter n C H (m + 1)).F.D
    · have hDe : (rightIter n C H (m + 1)).F.D =
          (rightIter n C H (m + 1)).F.q + (rightIter n C H (m + 1)).F.p +
            (rightIter n C H (m + 1)).F.K := by
        have := (rightIter n C H (m + 1)).F.D_eq
        omega
      have hKe : (rightIter n C H (m + 1)).F.K ^ 2 =
          4 * (rightIter n C H (m + 1)).F.q * (rightIter n C H (m + 1)).F.p + 1 := by
        rw [(rightIter n C H (m + 1)).F.K_sq]; ring
      have hmo' : 50 ≤ (rightIter n C H (m + 1)).F.q * (rightIter n C H (m + 1)).F.p :=
        pq_ge_fifty _ _ _ _ hDe hKe hq0 h1000
      have hDt : ((rightIter n C H (m + 1)).F.D : ℝ) ≤ 62 / 100 * t := by
        rw [hF]; exact hD62 (m + 1) hk
      have hmq' : ((rightIter n C H (m + 1)).F.q : ℝ) ≤ 1 / 10000 * t := by
        rw [hqk]; linarith
      have hmo : (50 : ℝ) ≤ ((rightIter n C H (m + 1)).F.q : ℝ) *
          ((rightIter n C H (m + 1)).F.p : ℝ) := by
        exact_mod_cast hmo'
      have hp0 : 0 < (rightIter n C H (m + 1)).F.p := hp1
      exact lam_ge_forty_cross n _ _ _ t (by exact_mod_cast hq0) (by exact_mod_cast hp0)
        (by exact_mod_cast hDpos) ht ht3 hmo hDt hmq'
    · push Not at h1000
      have hDle : ((rightIter n C H (m + 1)).F.D : ℝ) ≤
          1000 * ((rightIter n C H (m + 1)).F.q : ℝ) := by
        exact_mod_cast h1000.le
      have hmt : ((rightIter n C H (m + 1)).F.q : ℝ) ≤ 1 / 10000 * t := by
        rw [hqk]; linarith
      have hDt : ((rightIter n C H (m + 1)).F.D : ℝ) ≤ 9 * (1 / 10000) * t := by
        rw [hqk] at hDle; linarith
      exact (lam_gt_forty_small n _ _ _ t (1 / 10000) (Nat.one_le_cast.mpr hq0)
        (Nat.one_le_cast.mpr hp1) (by exact_mod_cast hDpos) ht ht3 le_rfl hmt hDt).le
  have hcurvA : ∀ k, BrR n C H k → ∀ j, j < k → j ≤ jc + 1 →
      25 * (rightIter n C H j).F.D ^ 3 < 4 * n := by
    intro k hbr j hj hjc
    have hbj : BrR n C H j := fun i hi => hbr i (by omega)
    rw [hFA j hbj]
    exact hcurvG j hjc
  by_contra hnG
  have hall : ∀ m, m ≤ jc + 1 → BrR n C H (m + 1) := by
    intro m
    induction m with
    | zero =>
      intro _ j hj
      have hj0 : j = 0 := by omega
      subst hj0
      exact hH
    | succ m ih =>
      intro hm
      have hbr : BrR n C H (m + 1) := ih (by omega)
      have hcA : ∀ j, j ≤ m → 25 * (rightIter n C H j).F.D ^ 3 < 4 * n :=
        fun j hj => hcurvA (m + 1) hbr j (by omega) (by omega)
      have hmqA : ((rightIter n C H (m + 1)).F.q : ℝ) ≤ t / 10000 := by
        rw [hFA (m + 1) hbr, hqG]; exact hqt
      rcases right_dichotomy_of_chain n C hC hn6 (rightIter n C H)
          (fun j => leftOf n C (rightIter n C H j)) (fun j => widOf n C (rightIter n C H j)) m
          hhead (hstA (m + 1) hbr) (hhA (m + 1) hbr) t ht ht3 hcA hmqA
          (hLam m hbr (by omega)) with hb | ⟨r, hr, hw1, hw2⟩
      · obtain ⟨w', L, R, hs⟩ := hb
        intro j hj
        by_cases hjm : j < m + 1
        · exact hbr j hjm
        · have hjm' : j = m + 1 := by omega
          subst hjm'
          exact ⟨w', L, R, hs⟩
      · exfalso
        apply hnG
        refine ⟨m + 1, rightIter n C H (m + 1), r, by omega,
          pathNode_rightIter n C (m + 1) H hbr, hFA (m + 1) hbr, hr, ?_, hw1, hw2⟩
        rw [hFA (m + 1) hbr]
        exact hD62 (m + 1) (by omega)
  have hbrF : BrR n C H (jc + 1 + 1) := hall (jc + 1) le_rfl
  have hcA : ∀ j, j ≤ jc + 1 → 25 * (rightIter n C H j).F.D ^ 3 < 4 * n :=
    fun j hj => hcurvA (jc + 1 + 1) hbrF j (by omega) hj
  have hFe := hFA (jc + 1 + 1) hbrF
  have hbig : 4 * n ≤ 25 * (rightIter n C H (jc + 1 + 1)).F.D ^ 3 := by
    rw [hFe]; exact hj2'
  have hcross : 390625 * (rightIter n C H (jc + 1 + 1)).F.D ^ 3 < 87808 * n := by
    rw [hFe]; exact hj3'
  have hqe : (rightIter n C H (jc + 1 + 1)).F.q = H.F.q := by rw [hFe]; exact hqG _
  have hDhalf' : t / 2 ≤ ((rightIter n C H (jc + 1 + 1)).F.D : ℝ) := by
    rw [hFe]; exact hDhalf
  have h1000e : 1000 * (rightIter n C H (jc + 1 + 1)).F.q ≤
      (rightIter n C H (jc + 1 + 1)).F.D := by
    have h : ((1000 * (rightIter n C H (jc + 1 + 1)).F.q : ℕ) : ℝ) ≤
        ((rightIter n C H (jc + 1 + 1)).F.D : ℝ) := by
      push_cast; rw [hqe]; linarith
    exact_mod_cast h
  have h400e : 400 ≤ (rightIter n C H (jc + 1 + 1)).F.D := by
    have h : ((400 : ℕ) : ℝ) ≤ ((rightIter n C H (jc + 1 + 1)).F.D : ℝ) := by
      push_cast; linarith
    exact_mod_cast h
  have hmqe : ((rightIter n C H (jc + 1 + 1)).F.q : ℝ) ≤ t / 10000 := by
    rw [hqe]; exact hqt
  obtain ⟨r, hr, hw1, hw2⟩ := right_fallback_of_chain n C hC hn6 (rightIter n C H)
    (fun j => leftOf n C (rightIter n C H j)) (fun j => widOf n C (rightIter n C H j)) (jc + 1)
    hhead (hstA (jc + 1 + 1) hbrF) (hhA (jc + 1 + 1) hbrF) t ht ht3 hcA hbig hcross h1000e h400e
    hmqe
  apply hnG
  refine ⟨jc + 1 + 1, rightIter n C H (jc + 1 + 1), r, by omega,
    pathNode_rightIter n C (jc + 1 + 1) H hbrF, hFe, hr, ?_, ?_, hw1, hw2⟩
  · rw [hFe]
    exact hD62 (jc + 1 + 1) le_rfl
  · exact hDhalf'

/-- Compatibility interface for callers using the original small-right-spine result. -/
theorem right_spine_fallback2 (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (H : Node) (hhead : RightHeadG n C H) (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (ht800 : 800 ≤ t) (hq : 0 < H.F.q) (hqs : (H.F.q : ℝ) ≤ 9 / 10000000 * t)
    (hDH : (H.F.D : ℝ) ≤ 9 / 1000000 * t)
    (hH : ∃ (w : ℕ) (L R : Node), step n C H = .branch w L R) :
    ∃ (k : ℕ) (M : Node) (r : FallbackReason), 1 ≤ k ∧
      pathNode n C H (List.replicate k true) = some M ∧ M.F = spineW H.F true k ∧
      step n C M = .leaf (.fallback r) (1 + min (postStrip n M).w (postStrip n M).h) ∧
      (M.F.D : ℝ) ≤ 62 / 100 * t ∧
      LamOf n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).w : ℝ) ∧
      LamOf n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).h : ℝ) := by
  obtain ⟨k, M, r, hk, hpath, hF, hstep, hDupper, _hDlower, hw, hh⟩ :=
    right_spine_fallback2_with_lower_det n C hC hn6 H hhead t ht ht3 ht800
      hq hqs hDH hH
  exact ⟨k, M, r, hk, hpath, hF, hstep, hDupper, hw, hh⟩

end Sladkey
end DirichletDivisor
