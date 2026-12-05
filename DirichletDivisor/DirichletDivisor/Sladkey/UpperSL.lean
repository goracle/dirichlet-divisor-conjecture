module

public import DirichletDivisor.Sladkey.Chain

@[expose] public section

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: the upper bound from (SL) and (DL)  (`upper_bound_theorem.pdf`, Lemmas 2-4)

Inputs, stated as hypotheses on every fallback node `x` (a pair `(s, path)`; the Farey data
of the node is `nodeF x`):

* **(SL)** span law (`span_law` Thm 3): the relevant post-strip axis `k` (`w` for a left child,
  `h` for a right child or root) satisfies `k < mstar + 1`, where
  `mstar = √(n/M) / (K + √(K²-1))` (`= mw` for left children, `= mh` otherwise, as `M = q`
  resp. `M = p`).  Also `k ≥ 11` (fallbacks have both axes `> C = 10`) and the fallback work
  is `≤ 1 + k` (`1 + min w h`).
* **(DL)** `c · n^(1/3) < D` (`h0_proved` Prop. 3), with `t = n^(1/3)`, `t^3 = n`.
* the fallback set is a prefix-antichain (leaves), proved from the tree in the next file.

Output (`fallback_sum_bound`): `∑ work ≤ 4.8/(c √7) · t · (1 + ln n / 6)`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- `m* = √(n/M) / (K + √(K²-1))`: the box width `mw` (left child) / height `mh` (otherwise). -/
noncomputable def mstar (n : ℕ) (F : Farey) : ℝ :=
  Real.sqrt ((n : ℝ) / (F.M : ℝ)) / ((F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1))

/-- Index weight `1/√(ab)` of a spine index `⟨b, a⟩`. -/
noncomputable def gI (y : Σ _ : ℕ, ℕ) : ℝ := 1 / Real.sqrt ((y.2 : ℝ) * (y.1 : ℝ))

namespace Farey

theorem D_lt_four_M (F : Farey) (hp : 0 < F.p) : F.D < 4 * F.M := by
  have hne := F.p_ne_q hp
  have hK := F.K_sq
  have hd : (1 : ℤ) ≤ ((F.p : ℤ) - F.q) ^ 2 := by
    rcases lt_or_gt_of_ne hne with h | h
    · have : (F.p : ℤ) + 1 ≤ F.q := by exact_mod_cast h
      nlinarith
    · have : (F.q : ℤ) + 1 ≤ F.p := by exact_mod_cast h
      nlinarith
  have hK2 : (F.K : ℤ) ^ 2 ≤ ((F.p : ℤ) + F.q) ^ 2 := by
    have : (F.K : ℤ) ^ 2 = 4 * F.p * F.q + 1 := by exact_mod_cast hK
    nlinarith
  have hKle : F.K ≤ F.p + F.q := by
    by_contra h
    have h' : F.p + F.q + 1 ≤ F.K := by omega
    have h'' : ((F.p : ℤ) + F.q + 1) ≤ F.K := by exact_mod_cast h'
    nlinarith
  have hD := F.D_eq
  unfold M
  rcases le_total F.p F.q with h | h
  · rw [max_eq_right h]
    have : F.p < F.q := lt_of_le_of_ne h hne
    omega
  · rw [max_eq_left h]
    have : F.q < F.p := lt_of_le_of_ne h (Ne.symm hne)
    omega

theorem mM_eq (F : Farey) : (F.m : ℝ) * F.M = (F.p : ℝ) * F.q := by
  unfold m M
  rcases le_total F.p F.q with h | h
  · rw [min_eq_left h, max_eq_right h]
  · rw [min_eq_right h, max_eq_left h]; ring

theorem m_le_M (F : Farey) : F.m ≤ F.M := min_le_max

theorem M_pos (F : Farey) (hp : 0 < F.p) : 0 < F.M :=
  lt_of_lt_of_le hp (le_max_left _ _)

theorem K_ge (F : Farey) (hm : 0 < F.m) (hM : 0 < F.M) :
    2 * Real.sqrt (F.m : ℝ) * Real.sqrt (F.M : ℝ) ≤ (F.K : ℝ) := by
  have hm0 : (0 : ℝ) < F.m := by exact_mod_cast hm
  have hM0 : (0 : ℝ) < F.M := by exact_mod_cast hM
  have hKs : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * F.q + 1 := by exact_mod_cast F.K_sq
  have hX : (2 * Real.sqrt (F.m : ℝ) * Real.sqrt (F.M : ℝ)) ^ 2 ≤ (F.K : ℝ) ^ 2 := by
    have e : (2 * Real.sqrt (F.m : ℝ) * Real.sqrt (F.M : ℝ)) ^ 2
        = 4 * ((F.m : ℝ) * F.M) := by
      rw [mul_pow, mul_pow, Real.sq_sqrt hm0.le, Real.sq_sqrt hM0.le]; ring
    rw [e, mM_eq]; nlinarith
  by_contra h
  have h' := not_le.mp h
  have := mul_self_lt_mul_self (Nat.cast_nonneg F.K) h'
  nlinarith

end Farey

/-! ### Pure real lemmas -/

theorem mstar_aux (n m M K s : ℝ) (hm : 0 < m) (hM : 0 < M) (hn : 0 ≤ n)
    (hK : 2 * Real.sqrt m * Real.sqrt M ≤ K) (hs : 0 ≤ s) :
    Real.sqrt (n / M) / (K + s) ≤ Real.sqrt n / (2 * Real.sqrt m * M) := by
  have hsm : 0 < Real.sqrt m := Real.sqrt_pos.2 hm
  have hsM : 0 < Real.sqrt M := Real.sqrt_pos.2 hM
  have hden : 0 < 2 * Real.sqrt m * Real.sqrt M := by positivity
  have hss : Real.sqrt M * Real.sqrt M = M := Real.mul_self_sqrt hM.le
  calc Real.sqrt (n / M) / (K + s) ≤ Real.sqrt (n / M) / (2 * Real.sqrt m * Real.sqrt M) :=
        div_le_div_of_nonneg_left (Real.sqrt_nonneg _) hden (by linarith)
    _ = Real.sqrt n / Real.sqrt M / (2 * Real.sqrt m * Real.sqrt M) := by
        rw [Real.sqrt_div hn]
    _ = Real.sqrt n / (Real.sqrt M * (2 * Real.sqrt m * Real.sqrt M)) := by rw [div_div]
    _ = Real.sqrt n / (2 * Real.sqrt m * M) := by
        congr 1
        linear_combination (2 * Real.sqrt m) * hss

theorem mstar_aux_four (n m M K s : ℝ) (hm : 0 < m) (hM : 0 < M) (hn : 0 ≤ n)
    (hK : 4 * Real.sqrt m * Real.sqrt M ≤ K + s) :
    Real.sqrt (n / M) / (K + s) ≤ Real.sqrt n / (4 * Real.sqrt m * M) := by
  have hden : 0 < 4 * Real.sqrt m * Real.sqrt M := by positivity
  have hden' : 0 < K + s := lt_of_lt_of_le hden hK
  have hss : Real.sqrt M * Real.sqrt M = M := Real.mul_self_sqrt hM.le
  calc Real.sqrt (n / M) / (K + s) ≤
        Real.sqrt (n / M) / (4 * Real.sqrt m * Real.sqrt M) :=
        div_le_div_of_nonneg_left (Real.sqrt_nonneg _) hden hK
    _ = Real.sqrt n / Real.sqrt M / (4 * Real.sqrt m * Real.sqrt M) := by
        rw [Real.sqrt_div hn]
    _ = Real.sqrt n / (Real.sqrt M * (4 * Real.sqrt m * Real.sqrt M)) := by
        rw [div_div]
    _ = Real.sqrt n / (4 * Real.sqrt m * M) := by
        congr 1
        linear_combination (4 * Real.sqrt m) * hss

theorem m_cube (n m M ms : ℝ) (hm : 0 < m) (hmM : m ≤ M) (hn : 0 ≤ n) (h10 : 10 < ms)
    (hms : ms ≤ Real.sqrt n / (2 * Real.sqrt m * M)) : 400 * m ^ 3 < n := by
  have hM : 0 < M := lt_of_lt_of_le hm hmM
  have hsm : 0 < Real.sqrt m := Real.sqrt_pos.2 hm
  have hpos : 0 < 2 * Real.sqrt m * M := by positivity
  have h1 : 10 < Real.sqrt n / (2 * Real.sqrt m * M) := lt_of_lt_of_le h10 hms
  have h2 : 10 * (2 * Real.sqrt m * M) < Real.sqrt n := (lt_div_iff₀ hpos).1 h1
  have h3 : 20 * Real.sqrt m * m ≤ 20 * Real.sqrt m * M :=
    mul_le_mul_of_nonneg_left hmM (by positivity)
  have h4 : 20 * Real.sqrt m * m < Real.sqrt n := by linarith
  have h5 := mul_self_lt_mul_self (by positivity) h4
  have hq := Real.mul_self_sqrt hm.le
  have hq2 := Real.mul_self_sqrt hn
  have e : (20 * Real.sqrt m * m) * (20 * Real.sqrt m * m) = 400 * m ^ 3 := by
    calc (20 * Real.sqrt m * m) * (20 * Real.sqrt m * m)
        = 400 * (Real.sqrt m * Real.sqrt m) * m ^ 2 := by ring
      _ = 400 * m ^ 3 := by rw [hq]; ring
  rw [e, hq2] at h5
  exact h5

theorem work_le (n t c m M ms x work : ℝ) (ht : 0 < t) (hn : n = t ^ 3) (hc : 0 < c)
    (hm : 0 < m) (hmM : m ≤ M) (hM : c * t / 4 < M) (hx : 11 ≤ x) (hxs : x < ms + 1)
    (hw : work ≤ 1 + x) (hms : ms ≤ Real.sqrt n / (4 * Real.sqrt m * M)) :
    work ≤ 1.2 / c * Real.sqrt t / Real.sqrt m := by
  have hM0 : 0 < M := lt_of_lt_of_le hm hmM
  have hsm : 0 < Real.sqrt m := Real.sqrt_pos.2 hm
  have hst : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have h10 : 10 < ms := by linarith
  have hw2 : work ≤ 1.2 * ms := by linarith
  have hsn : Real.sqrt n = t * Real.sqrt t := by
    rw [hn, show t ^ 3 = t ^ 2 * t by ring, Real.sqrt_mul (sq_nonneg t), Real.sqrt_sq ht.le]
  have h1 : 1.2 * ms ≤ 1.2 * (Real.sqrt n / (4 * Real.sqrt m * M)) := by linarith
  have h2 : 1.2 * (Real.sqrt n / (4 * Real.sqrt m * M))
      = (0.3 * t / M) * (Real.sqrt t / Real.sqrt m) := by
    rw [hsn]; field_simp; ring
  have h3 : 0.3 * t / M ≤ 1.2 / c := by
    rw [div_le_div_iff₀ hM0 hc]; nlinarith
  have h4 : (0.3 * t / M) * (Real.sqrt t / Real.sqrt m)
      ≤ (1.2 / c) * (Real.sqrt t / Real.sqrt m) :=
    mul_le_mul_of_nonneg_right h3 (by positivity)
  calc work ≤ 1.2 * ms := hw2
    _ ≤ _ := h1
    _ = _ := h2
    _ ≤ _ := h4
    _ = 1.2 / c * Real.sqrt t / Real.sqrt m := by ring

/-! ### The per-fallback bound -/

theorem node_bound (n : ℕ) (t c : ℝ) (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (hc : 0 < c)
    (F : Farey) (hp : 0 < F.p) (hq : 0 < F.q) (hDL : c * t < (F.D : ℝ))
    (x work : ℕ) (hx : 11 ≤ x) (hxs : (x : ℝ) < mstar n F + 1) (hw : work ≤ 1 + x) :
    400 * F.m ^ 3 < n ∧ (work : ℝ) ≤ 1.2 / c * Real.sqrt t / Real.sqrt (F.m : ℝ) := by
  have hm : 0 < F.m := F.m_pos hp hq
  have hM : 0 < F.M := F.M_pos hp
  have hm0 : (0 : ℝ) < F.m := by exact_mod_cast hm
  have hmM : (F.m : ℝ) ≤ F.M := by exact_mod_cast F.m_le_M
  have hD4 : (F.D : ℝ) < 4 * F.M := by exact_mod_cast F.D_lt_four_M hp
  have hMc : c * t / 4 < (F.M : ℝ) := by linarith
  have hx' : (11 : ℝ) ≤ x := by exact_mod_cast hx
  have hw' : (work : ℝ) ≤ 1 + x := by exact_mod_cast hw
  have hKsqP : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * F.q + 1 := by
    exact_mod_cast F.K_sq
  have hKsq : (F.K : ℝ) ^ 2 =
      4 * (F.m : ℝ) * F.M + 1 := by
    calc
      (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * F.q + 1 := hKsqP
      _ = 4 * ((F.p : ℝ) * F.q) + 1 := by ring
      _ = 4 * ((F.m : ℝ) * F.M) + 1 := by rw [F.mM_eq]
      _ = 4 * (F.m : ℝ) * F.M + 1 := by ring
  have hRad : (F.K : ℝ) ^ 2 - 1 = 4 * ((F.m : ℝ) * F.M) := by
    nlinarith [hKsq]
  have hSqrt : Real.sqrt ((F.K : ℝ) ^ 2 - 1) =
      2 * Real.sqrt (F.m : ℝ) * Real.sqrt (F.M : ℝ) := by
    calc
      Real.sqrt ((F.K : ℝ) ^ 2 - 1) =
          Real.sqrt (4 * ((F.m : ℝ) * F.M)) := by rw [hRad]
      _ = Real.sqrt 4 * Real.sqrt ((F.m : ℝ) * F.M) := by
          rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4)]
      _ = 2 * (Real.sqrt (F.m : ℝ) * Real.sqrt (F.M : ℝ)) := by
          rw [Real.sqrt_mul (by positivity : (0 : ℝ) ≤ (F.m : ℝ))]
          norm_num
      _ = 2 * Real.sqrt (F.m : ℝ) * Real.sqrt (F.M : ℝ) := by ring
  have hKge := F.K_ge hm hM
  have hKden :
      4 * Real.sqrt (F.m : ℝ) * Real.sqrt (F.M : ℝ) ≤
        (F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1) := by
    rw [hSqrt]
    linarith [hKge]
  have hms : mstar n F ≤
      Real.sqrt (n : ℝ) / (4 * Real.sqrt (F.m : ℝ) * F.M) := by
    unfold mstar
    exact mstar_aux_four (n : ℝ) (F.m : ℝ) (F.M : ℝ) (F.K : ℝ)
      (Real.sqrt ((F.K : ℝ) ^ 2 - 1)) hm0 (by positivity)
      (Nat.cast_nonneg n) hKden
  refine ⟨?_, work_le (n : ℝ) t c F.m F.M (mstar n F) x work ht hn hc hm0 hmM hMc hx' hxs hw' hms⟩
  have hmsWeak :
      mstar n F ≤ Real.sqrt (n : ℝ) / (2 * Real.sqrt (F.m : ℝ) * F.M) := by
    exact hms.trans (div_le_div_of_nonneg_left (Real.sqrt_nonneg _)
      (by positivity : 0 < 2 * Real.sqrt (F.m : ℝ) * (F.M : ℝ))
      (by
        have hnonneg :
            0 ≤ Real.sqrt (F.m : ℝ) * (F.M : ℝ) :=
          mul_nonneg (Real.sqrt_nonneg _) (by positivity)
        nlinarith))
  have := m_cube (n : ℝ) F.m F.M (mstar n F) hm0 hmM
    (Nat.cast_nonneg n) (by linarith) hmsWeak
  exact_mod_cast this

theorem pq_pos (x : ℕ × List Bool) (hs : 1 ≤ x.1) :
    0 < (nodeF x).p ∧ 0 < (nodeF x).q := by
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := nodeF_inv x
  have ha1 := (nodeF x).a1_pos
  have : 1 * 1 ≤ x.1 * (nodeF x).b2 := Nat.mul_le_mul hs h6
  refine ⟨Nat.mul_pos ha1 h5, Nat.mul_pos (by omega) h6⟩

/-! ### The sum -/

theorem fallback_sum_bound (S : Finset (ℕ × List Bool)) (hS : AntiCh S)
    (hs : ∀ x ∈ S, 1 ≤ x.1) (work : ℕ × List Bool → ℕ) (n Nn : ℕ) (t c : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (hc : 0 < c) (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn) (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hDL : ∀ x ∈ S, c * t < ((nodeF x).D : ℝ))
    (hSL : ∀ x ∈ S, ∃ k : ℕ, 11 ≤ k ∧ (k : ℝ) < mstar n (nodeF x) + 1 ∧ work x ≤ 1 + k) :
    (∑ x ∈ S, (work x : ℝ)) ≤ 4.8 / (c * Real.sqrt 7) * t * (1 + Real.log n / 6) := by
  set C : ℝ := 1.2 / c * Real.sqrt t with hC
  have hC0 : 0 ≤ C := by positivity
  -- per node
  have node : ∀ x ∈ S, (work x : ℝ) ≤ C * gI (spineIdx (nodeF x)).1 ∧ (nodeF x).m ≤ Nn := by
    intro x hx
    obtain ⟨hp, hq⟩ := pq_pos x (hs x hx)
    obtain ⟨k, hk1, hk2, hk3⟩ := hSL x hx
    obtain ⟨hcube, hw⟩ := node_bound n t c hn ht hc (nodeF x) hp hq (hDL x hx) k (work x)
      hk1 hk2 hk3
    refine ⟨?_, hNn _ hcube⟩
    have mcast : (((spineIdx (nodeF x)).1.2 : ℝ) * ((spineIdx (nodeF x)).1.1 : ℝ))
        = ((nodeF x).m : ℝ) := by exact_mod_cast spineIdx_m (nodeF x)
    unfold gI
    rw [mcast, mul_one_div]
    exact hw
  have hσ := spineIdx_injOn hS
  have hmem : ∀ x ∈ S, (spineIdx (nodeF x)).1 ∈ pairs Nn := fun x hx =>
    spineIdx_mem x (hs x hx) Nn (node x hx).2
  have g0 : ∀ y : (Σ _ : ℕ, ℕ) × Bool, 0 ≤ gI y.1 := fun y => by unfold gI; positivity
  have prodsum : ∑ y ∈ pairs Nn ×ˢ (Finset.univ : Finset Bool), gI y.1
      = 2 * ∑ x ∈ pairs Nn, gI x := by
    rw [Finset.sum_product, Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => ?_
    show ∑ _y : Bool, gI x = 2 * gI x
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_bool, nsmul_eq_mul]
    norm_num
  have hsp : ∑ x ∈ pairs Nn, gI x ≤ 2 * Real.sqrt (Nn : ℝ) * (1 + Real.log Nn / 2) :=
    sum_pairs_inv_sqrt_le Nn hN
  have step1 : ∑ x ∈ S, (work x : ℝ)
      ≤ C * (4 * Real.sqrt (Nn : ℝ) * (1 + Real.log Nn / 2)) := by
    calc ∑ x ∈ S, (work x : ℝ) ≤ ∑ x ∈ S, C * gI (spineIdx (nodeF x)).1 :=
          Finset.sum_le_sum fun x hx => (node x hx).1
      _ = C * ∑ x ∈ S, gI (spineIdx (nodeF x)).1 := by rw [Finset.mul_sum]
      _ = C * ∑ y ∈ S.image (fun x => spineIdx (nodeF x)), gI y.1 := by
          rw [Finset.sum_image hσ]
      _ ≤ C * ∑ y ∈ pairs Nn ×ˢ (Finset.univ : Finset Bool), gI y.1 := by
          apply mul_le_mul_of_nonneg_left _ hC0
          apply Finset.sum_le_sum_of_subset_of_nonneg
          · intro y hy
            obtain ⟨x, hx, rfl⟩ := Finset.mem_image.1 hy
            exact Finset.mem_product.2 ⟨hmem x hx, Finset.mem_univ _⟩
          · intro y _ _; exact g0 y
      _ = C * (2 * ∑ x ∈ pairs Nn, gI x) := by rw [prodsum]
      _ ≤ C * (2 * (2 * Real.sqrt (Nn : ℝ) * (1 + Real.log Nn / 2))) := by
          apply mul_le_mul_of_nonneg_left _ hC0
          linarith
      _ = C * (4 * Real.sqrt (Nn : ℝ) * (1 + Real.log Nn / 2)) := by ring
  -- convert to `t`
  have hNt : (Nn : ℝ) ≤ t / 7 := by
    by_contra h
    have h1 : t / 7 < (Nn : ℝ) := not_le.mp h
    have h2 : (t / 7) ^ 3 < (Nn : ℝ) ^ 3 := pow_lt_pow_left₀ h1 (by positivity) (by norm_num)
    have h3 : 400 * (Nn : ℝ) ^ 3 ≤ t ^ 3 := by rw [← hn]; exact_mod_cast hNn2
    nlinarith [pow_pos ht 3]
  have hN0 : (0 : ℝ) < Nn := by exact_mod_cast hN
  have hN1 : (1 : ℝ) ≤ Nn := by exact_mod_cast hN
  have hsN : Real.sqrt (Nn : ℝ) ≤ Real.sqrt t / Real.sqrt 7 := by
    rw [← Real.sqrt_div ht.le]
    exact Real.sqrt_le_sqrt hNt
  have hs7 : 0 < Real.sqrt 7 := Real.sqrt_pos.2 (by norm_num)
  have hst : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have hstt : Real.sqrt t * Real.sqrt t = t := Real.mul_self_sqrt ht.le
  have hAB : Real.sqrt t * Real.sqrt (Nn : ℝ) ≤ t / Real.sqrt 7 := by
    calc Real.sqrt t * Real.sqrt (Nn : ℝ) ≤ Real.sqrt t * (Real.sqrt t / Real.sqrt 7) :=
          mul_le_mul_of_nonneg_left hsN hst.le
      _ = t / Real.sqrt 7 := by rw [← mul_div_assoc, hstt]
  have hlog : Real.log (Nn : ℝ) ≤ Real.log n / 3 := by
    have h1 : Real.log (Nn : ℝ) ≤ Real.log t :=
      Real.log_le_log hN0 (by linarith)
    have h2 : Real.log (n : ℝ) = 3 * Real.log t := by
      rw [hn]; simp
    linarith
  have hlog0 : 0 ≤ Real.log (Nn : ℝ) := Real.log_nonneg hN1
  have hL : 1 + Real.log (Nn : ℝ) / 2 ≤ 1 + Real.log n / 6 := by linarith
  have hL0 : 0 ≤ 1 + Real.log (Nn : ℝ) / 2 := by linarith
  calc ∑ x ∈ S, (work x : ℝ) ≤ C * (4 * Real.sqrt (Nn : ℝ) * (1 + Real.log Nn / 2)) := step1
    _ = (4.8 / c) * (Real.sqrt t * Real.sqrt (Nn : ℝ)) * (1 + Real.log Nn / 2) := by
        rw [hC]; ring
    _ ≤ (4.8 / c) * (t / Real.sqrt 7) * (1 + Real.log Nn / 2) := by
        apply mul_le_mul_of_nonneg_right _ hL0
        exact mul_le_mul_of_nonneg_left hAB (by positivity)
    _ ≤ (4.8 / c) * (t / Real.sqrt 7) * (1 + Real.log n / 6) := by
        apply mul_le_mul_of_nonneg_left hL (by positivity)
    _ = 4.8 / (c * Real.sqrt 7) * t * (1 + Real.log n / 6) := by
        field_simp

end Sladkey
end DirichletDivisor
