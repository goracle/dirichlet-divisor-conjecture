module

public import DirichletDivisor.FrequencyLocalized.MordellCoeffSize

@[expose] public section

set_option linter.style.whitespace false

/-!
# Band-count sizes of the level chain
-/

namespace DirichletDivisor
namespace ThreeTen

theorem nOf_size (u β xa xb : ℝ) (hxab : xa ≤ xb) :
    (((nOf u β xa).natAbs : ℕ) : ℝ) + (NOf u β xa xb : ℝ) ≤
      |u| + 3 * |β| * (|xa| + |xb|) + 4 := by
  set y := u + β * xa + 1 / 2 with hy
  have hf1 := Int.floor_le y
  have hf2 := Int.lt_floor_add_one y
  have hn : nOf u β xa = ⌊y⌋ := rfl
  have habs : (((nOf u β xa).natAbs : ℕ) : ℝ) ≤ |y| + 1 := by
    rw [hn, Nat.cast_natAbs, Int.cast_abs]
    rw [abs_le]
    constructor <;> [skip; skip] <;> cases abs_cases y <;> cases abs_cases (⌊y⌋ : ℝ) <;> linarith
  have hN : (NOf u β xa xb : ℝ) ≤ |β| * (|xa| + |xb|) + 5 / 2 := by
    have hnn : 0 ≤ |β| * (|xa| + |xb|) := by positivity
    unfold NOf
    set arg := u + β * xb + 1 / 2 - (nOf u β xa : ℝ) with harg
    by_cases h0 : arg ≤ 0
    · rw [Nat.ceil_eq_zero.2 h0]; simp; linarith
    · have hc := Nat.ceil_lt_add_one (not_le.1 h0).le
      have h1 : arg ≤ β * (xb - xa) + 3 / 2 := by
        rw [harg, hn]; nlinarith
      have h2 : β * (xb - xa) ≤ |β| * (|xa| + |xb|) := by
        have : xb - xa ≤ |xa| + |xb| := by
          linarith [le_abs_self xb, neg_abs_le xa]
        calc β * (xb - xa) ≤ |β| * (xb - xa) := by
              apply mul_le_mul_of_nonneg_right (le_abs_self β) (by linarith)
          _ ≤ |β| * (|xa| + |xb|) := mul_le_mul_of_nonneg_left this (abs_nonneg _)
      linarith
  have hy2 : |y| ≤ |u| + |β| * |xa| + 1 / 2 := by
    rw [hy]
    calc |u + β * xa + 1 / 2| ≤ |u + β * xa| + |(1 / 2 : ℝ)| := abs_add_le _ _
      _ ≤ |u| + |β * xa| + 1 / 2 := by
          have := abs_add_le u (β * xa); rw [abs_mul] at this ⊢; norm_num; linarith
      _ = _ := by rw [abs_mul]
  nlinarith [abs_nonneg β, abs_nonneg xa, abs_nonneg xb, mul_nonneg (abs_nonneg β) (abs_nonneg xa),
    mul_nonneg (abs_nonneg β) (abs_nonneg xb)]

theorem div_len_le (a t n n' : ℝ) (ha : 0 ≤ a) (ht : 0 ≤ t) (hn : 0 ≤ n') (hn0 : 0 ≤ n) (h : n' ≤ 2 * n * t) :
    a / (2 * t) * n' ≤ a * n := by
  rcases ht.lt_or_eq with htp | ht0
  · rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_left h ha]
  · rw [← ht0]; simp; positivity

theorem schedLen_real_le (s : RecipState) (n : ℕ) :
    (schedLen s n : ℝ) ≤ 2 * (n : ℝ) * |(schedLevel s).τ' s| := by
  unfold schedLen; exact Nat.floor_le (by positivity)

/-- `|α_l| n_l ≤ |α_0| n_0`. -/
theorem alpha_len_le (s0 : RecipState) (n0 l : ℕ) :
    |(schedStates s0 l).2.1| * (schedLens s0 n0 l : ℝ) ≤ |s0.2.1| * n0 := by
  induction l with
  | zero => simp [schedStates, schedLens]
  | succ l ih =>
    have e : (schedStates s0 (l + 1)).2.1 =
        (schedStates s0 l).2.1 / (2 * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) := rfl
    have hs : (schedLens s0 n0 (l + 1) : ℝ) = (schedLen (schedStates s0 l) (schedLens s0 n0 l) : ℝ) := rfl
    rw [e, hs, abs_div, abs_mul, abs_abs, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    refine le_trans ?_ ih
    exact div_len_le _ _ _ _ (abs_nonneg _) (abs_nonneg _) (Nat.cast_nonneg _)
      (Nat.cast_nonneg _) (schedLen_real_le _ _)

theorem termBands_of_bounds (t : KTd) (xa xb U B : ℝ) (hxab : xa ≤ xb) (hU : |t.u0| ≤ U)
    (hB : |t.β| ≤ B) :
    TermBands t xa xb ⌈U + 3 * B * (|xa| + |xb|) + 4⌉₊ := by
  have hX : 0 ≤ |xa| + |xb| := by positivity
  have key : ∀ (u β : ℝ), |u| ≤ U → |β| ≤ B → ((nOf u β xa).natAbs + NOf u β xa xb ≤
      ⌈U + 3 * B * (|xa| + |xb|) + 4⌉₊) := by
    intro u β hu hβ
    have h := nOf_size u β xa xb hxab
    have h2 : |u| + 3 * |β| * (|xa| + |xb|) + 4 ≤ U + 3 * B * (|xa| + |xb|) + 4 := by
      nlinarith [mul_le_mul_of_nonneg_right hβ hX]
    have h3 : ((((nOf u β xa).natAbs + NOf u β xa xb : ℕ)) : ℝ) ≤ U + 3 * B * (|xa| + |xb|) + 4 := by
      push_cast; linarith
    exact Nat.cast_le (α := ℝ) |>.1 (h3.trans (Nat.le_ceil _))
  refine ⟨fun _ => key _ _ hU hB, fun _ => key _ _ (by rwa [abs_neg]) (by rwa [abs_neg]), fun _ => ?_⟩
  have h1 := Int.floor_le (t.u0 + 1 / 2)
  have h2 := Int.lt_floor_add_one (t.u0 + 1 / 2)
  have hB0 : 0 ≤ B := le_trans (abs_nonneg _) hB
  have h3 : (((⌊t.u0 + 1 / 2⌋).natAbs : ℕ) : ℝ) ≤ U + 3 * B * (|xa| + |xb|) + 4 := by
    rw [Nat.cast_natAbs, Int.cast_abs, abs_le]
    have := abs_le.1 hU
    have : 0 ≤ B * (|xa| + |xb|) := by positivity
    constructor <;> linarith
  exact Nat.cast_le (α := ℝ) |>.1 (h3.trans (Nat.le_ceil _))

theorem lvTerm_bounds (s0 : RecipState) (n0 L l : ℕ) (hl : l < L) (hL : 0 < schedLens s0 n0 L) :
    (|(lvTerm1 s0 n0 l).u0| ≤ 2 * n0 + 2 ∧ |(lvTerm1 s0 n0 l).β| ≤ |s0.2.1| * n0) ∧
    (|(lvTerm2 s0 l).u0| ≤ 2 * n0 + 2 ∧ |(lvTerm2 s0 l).β| ≤ |s0.2.1| * n0) := by
  set st := schedStates s0 l with hst
  have hτ := schedLevel_τ'_abs_le st
  have hz := schedLevel_z'_abs_le st
  have hlen : 0 < schedLens s0 n0 l := lt_of_lt_of_le hL (schedLens_antitone s0 n0 hl.le)
  have hn1 : schedLens s0 n0 (l + 1) ≤ schedLens s0 n0 l := schedLens_antitone s0 n0 (by omega)
  have hnl : (schedLens s0 n0 l : ℝ) ≤ n0 := by
    have := schedLens_le s0 n0 l
    have h6 : ((2 ^ l * schedLens s0 n0 l : ℕ) : ℝ) ≤ n0 := by exact_mod_cast this
    push_cast at h6
    have h5 : (1 : ℝ) ≤ 2 ^ l := one_le_pow₀ (by norm_num)
    nlinarith [Nat.cast_nonneg (α := ℝ) (schedLens s0 n0 l)]
  have hn1' : (schedLens s0 n0 (l + 1) : ℝ) ≤ schedLens s0 n0 l := by exact_mod_cast hn1
  have hn0 : (0 : ℝ) ≤ schedLens s0 n0 l := Nat.cast_nonneg _
  have hn1_0 : (0 : ℝ) ≤ schedLens s0 n0 (l + 1) := Nat.cast_nonneg _
  have hα : |st.2.1| ≤ |s0.2.1| * n0 := by
    have h := alpha_len_le s0 n0 l
    have h1 : (1 : ℝ) ≤ schedLens s0 n0 l := by exact_mod_cast hlen
    have : |st.2.1| ≤ |st.2.1| * schedLens s0 n0 l := le_mul_of_one_le_right (abs_nonneg _) h1
    exact this.trans h
  set d := schedLevel st
  set t := d.τ' st
  set z := d.z' st
  have hz' := abs_le.1 hz
  have ht' := abs_le.1 hτ
  have hu1 : ∀ (z t : ℝ), |z| ≤ 1 / 2 → |t| ≤ 1 / 4 → ∀ (m n : ℕ), (m : ℝ) ≤ n0 → (n : ℝ) ≤ n0 →
      |z + (2 * n - 1) * t - m + 1 / 2| ≤ 2 * n0 + 2 := by
    intro z t hz hτ m n hm hn
    have hz' := abs_le.1 hz
    have hm0 : (0 : ℝ) ≤ m := Nat.cast_nonneg _
    have hn00 : (0 : ℝ) ≤ n := Nat.cast_nonneg _
    have hp : |(2 * (n : ℝ) - 1) * t| ≤ (2 * n + 1) * (1 / 4) := by
      rw [abs_mul]
      have : |(2 * (n : ℝ) - 1)| ≤ 2 * n + 1 := by rw [abs_le]; constructor <;> linarith
      calc _ ≤ (2 * (n : ℝ) + 1) * |t| := mul_le_mul_of_nonneg_right this (abs_nonneg _)
        _ ≤ _ := mul_le_mul_of_nonneg_left hτ (by positivity)
    have hp' := abs_le.1 hp
    rw [abs_le]; constructor <;> nlinarith
  have hm1 : (schedLens s0 n0 (l + 1) : ℝ) ≤ n0 := hn1'.trans hnl
  have hz2 : |-z| ≤ 1 / 2 := by rwa [abs_neg]
  have ht2 : |-t| ≤ 1 / 4 := by rwa [abs_neg]
  have k1 : ∀ m n : ℕ, (m : ℝ) ≤ n0 → (n : ℝ) ≤ n0 →
      |(lvKT1 d st m n).u0| ≤ 2 * n0 + 2 ∧ |(lvKT1 d st m n).β| ≤ |s0.2.1| * n0 := by
    intro m n hm hn
    unfold lvKT1
    split_ifs with hp
    · exact ⟨hu1 z t hz hτ m n hm hn, by simpa [btPos] using hα⟩
    · exact ⟨by simpa [btNeg, sub_eq_add_neg, neg_add] using hu1 (-z) (-t) hz2 ht2 m n hm hn,
        by simpa [btNeg] using hα⟩
  have k0 := k1 0 0 (by simp) (by simp)
  refine ⟨?_, ?_⟩
  · exact k1 _ _ hm1 hnl
  · refine ⟨?_, ?_⟩
    · show |(lvKT2 d st).u0| ≤ _
      unfold lvKT2 KTd.scale
      exact k0.1
    · show |(lvKT2 d st).β| ≤ _
      unfold lvKT2 KTd.scale
      exact k0.2

/-- **η-floor of the remainder in the state sizes.** -/
theorem schedFloorB_le_state (s0 : RecipState) (n0 L : ℕ) (K xa xb δ : ℝ) (j : ℕ) (hK : 0 ≤ K)
    (hxab : xa ≤ xb) (hL : 0 < schedLens s0 n0 L) (hδ : 0 < δ) :
    schedFloorB s0 n0 L K xa xb δ j ≤
      L * (2 * floorBBound (1 / (2 * (n0 : ℝ))) (Real.sqrt n0 / 2)
        ⌈(2 * n0 + 2) + 3 * (|s0.2.1| * n0) * (|xa| + |xb|) + 4⌉₊ K xa xb δ j) := by
  apply schedFloorB_le_param s0 n0 L K xa xb δ j hK hxab hL
  swap; exact hδ
  intro l hl
  have h := lvTerm_bounds s0 n0 L l hl hL
  exact ⟨termBands_of_bounds _ xa xb _ _ hxab h.1.1 h.1.2, termBands_of_bounds _ xa xb _ _ hxab h.2.1 h.2.2⟩

end ThreeTen
end DirichletDivisor
