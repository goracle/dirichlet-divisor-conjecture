import DirichletDivisor.Sladkey.MainRootUpperWide
import DirichletDivisor.Sladkey.SurvFinalSurvivalWide
import DirichletDivisor.Sladkey.SurvHexLoopTail11
import DirichletDivisor.Sladkey.SurvHexLoopFullTheta
import DirichletDivisor.Sladkey.SurvHexLoopParameters

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- The head is chosen through ceil(t/11) so its endpoint fits the wide root theorem. -/
noncomputable def rootLoopHeadLimit (t : ℝ) : ℕ := Nat.ceil (t / 11)

/--
Every root index through X is emitted when X+1 ≤ t/10.
The reason is that the loop cutoff is at most 2t, while
(2t+1)^2 (X+1) ≤ (9/10)t^3 for this range.
-/
theorem rootLoop_head_range_emitted
    (n X : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht220 : 220 ≤ t)
    (hXplus : (X : ℝ) + 1 ≤ t / 10) :
    X ≤ rootLoopLastRoot n (rootLoopXMin n) := by
  have ht : 0 < t := by linarith
  have hxmin : (rootLoopXMin n : ℝ) ≤ 2 * t :=
    rootLoopXMin_le_two_t n t hn (by linarith [ht220] : 4 ≤ t)
  have hxminplus : ((rootLoopXMin n : ℝ) + 1) ≤ 3 * t := by
    linarith
  have hxminsquare :
      ((rootLoopXMin n : ℝ) + 1) ^ 2 ≤ 9 * t ^ 2 := by
    nlinarith [hxminplus]
  have hprodR :
      (((rootLoopXMin n + 1) ^ 2 * (X + 1) : ℕ) : ℝ) ≤
        (9 / 10 : ℝ) * t ^ 3 := by
    push_cast
    calc
      ((rootLoopXMin n : ℝ) + 1) ^ 2 * ((X : ℝ) + 1)
          ≤ (9 * t ^ 2) * ((X : ℝ) + 1) :=
            mul_le_mul_of_nonneg_right hxminsquare (by positivity)
      _ ≤ (9 * t ^ 2) * (t / 10) :=
            mul_le_mul_of_nonneg_left hXplus (by positivity)
      _ = (9 / 10 : ℝ) * t ^ 3 := by ring
  have hprodR' :
      (((rootLoopXMin n + 1) ^ 2 * (X + 1) : ℕ) : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    nlinarith [hprodR]
  have hprodN : (rootLoopXMin n + 1) ^ 2 * (X + 1) ≤ n := by
    exact_mod_cast hprodR'
  have hdiv : (rootLoopXMin n + 1) ^ 2 ≤ n / (X + 1) := by
    apply (Nat.le_div_iff_mul_le (by omega : 0 < X + 1)).2
    simpa [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] using hprodN
  have hcut :
      rootLoopXMin n < Nat.sqrt (n / (X + 1)) := by
    have hroot := Nat.le_sqrt'.2 hdiv
    omega
  have hn9 : 9 ≤ n := by
    have h220 : (220 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht220 3
    have hn9R : (9 : ℝ) ≤ (n : ℝ) := by rw [hn]; nlinarith [h220]
    exact_mod_cast hn9R
  exact rootLoop_prefix_of_stop n (rootLoopXMin n)
    (rootLoopLastRoot n (rootLoopXMin n)) X hn9
    (Or.inl (rootLoopLastRoot_stop n (rootLoopXMin n))) hcut

/--
For t ≥ 220, the head limit ceil(t/11) is positive, lies below t/10 - 1,
and is at most (1/11 + 1/t)t.
-/
theorem rootLoopHeadLimit_spec (t : ℝ) (ht220 : 220 ≤ t) :
    1 ≤ rootLoopHeadLimit t ∧
      (rootLoopHeadLimit t : ℝ) + 1 ≤ t / 10 ∧
      t / 11 ≤ (rootLoopHeadLimit t : ℝ) ∧
      (rootLoopHeadLimit t : ℝ) ≤ (1 / 11 + 1 / t) * t := by
  have ht : 0 < t := by linarith
  have hlow : t / 11 ≤ (rootLoopHeadLimit t : ℝ) := by
    exact Nat.le_ceil _
  have hup : (rootLoopHeadLimit t : ℝ) < t / 11 + 1 := by
    unfold rootLoopHeadLimit
    exact Nat.ceil_lt_add_one (by positivity)
  have hhead : (rootLoopHeadLimit t : ℝ) + 1 ≤ t / 10 := by
    linarith
  have hposR : (1 : ℝ) ≤ (rootLoopHeadLimit t : ℝ) := by
    linarith [hlow, ht220]
  have hpos : 1 ≤ rootLoopHeadLimit t := by exact_mod_cast hposR
  have hratio : (1 / 11 + 1 / t) * t = t / 11 + 1 := by
    field_simp
    <;> ring
  refine ⟨hpos, hhead, hlow, ?_⟩
  rw [hratio]
  linarith

/--
A genuine upper bound for the complete modeled top-level root loop.

The roots 1,...,ceil(t/11) are handled by the wide tree-span theorem.
Every later emitted root has span at most 20, so it is a one-step terminal
or empty leaf of work at most 11. The determinant lower bound on fallback
leaves of the head roots is derived internally from wide root survival.
-/
theorem rootLoopFullSum_upper
    (n : ℕ) (t c : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht20000 : 20000 ≤ t) (hc : 0 < c)
    (hc4000 : c ≤ (1 / 4000 : ℝ))
    (Nn : ℕ) (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n) :
    rootLoopFullSum n ≤
      2 * (1 + (10 : ℝ)) *
        ((1 / 2 : ℝ) * t *
          (1 + (Real.log (1 / 11 + 1 / t) + Real.log n / 3))) +
        (7 / 6 * (9.6 / (c * Real.sqrt 7))) * t * Real.log n +
        11 * t := by
  have ht : 0 < t := by linarith
  have ht220 : 220 ≤ t := by linarith
  have ht4000 : 4000 ≤ t := by linarith
  have ht132 : 132 ≤ t := by linarith
  have hn0 : 0 < n := by
    have hnR : (0 : ℝ) < (n : ℝ) := by rw [hn]; positivity
    exact_mod_cast hnR
  have hn3 : 3 ≤ n := by
    have hlarge : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht20000 3
    have hn3R : (3 : ℝ) ≤ (n : ℝ) := by rw [hn]; nlinarith [hlarge]
    exact_mod_cast hn3R
  have hn16 : 16 ≤ n := by
    have hlarge : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht20000 3
    have hn16R : (16 : ℝ) ≤ (n : ℝ) := by rw [hn]; nlinarith [hlarge]
    exact_mod_cast hn16R
  have hFpos : 0 < Nat.sqrt n := Nat.sqrt_pos.2 hn0
  have hF1 : 1 ≤ Nat.sqrt n := by omega
  let Rfull : ℕ := rootLoopLastRoot n (rootLoopXMin n)
  let Rhead : ℕ := rootLoopHeadLimit t
  let cHead : ℝ := 1 / 11 + 1 / t
  have hHeadSpec := rootLoopHeadLimit_spec t ht220
  have hHeadR0 : 0 < Rhead := by
    have := hHeadSpec.1
    dsimp [Rhead]
    omega
  have hHeadWide : (cHead * t) + 1 ≤ t / 10 := by
    have heq : cHead * t = t / 11 + 1 := by
      dsimp [cHead]
      field_simp
      <;> ring
    rw [heq]
    linarith [ht220]
  have hHeadRt : (Rhead : ℝ) ≤ cHead * t := by
    have h := hHeadSpec.2.2.2
    dsimp [Rhead, cHead]
    exact h
  have hHeadEmitted : Rhead ≤ Rfull := by
    exact rootLoop_head_range_emitted n Rhead t hn
      (by linarith [ht20000]) hHeadSpec.2.1
  have hfullBound : (Rfull : ℝ) ≤ t :=
    rootLoopLastRoot_le_t n t hn ht hn16

  have hX2 : ∀ s ∈ Finset.Icc 1 Rhead,
      rootLoopX2 n s = Nat.sqrt (n / s) := by
    intro s hs
    rfl
  have hX2pos : ∀ s ∈ Finset.Icc 1 Rhead, 0 < rootLoopX2 n s := by
    intro s hs
    have hs' := Finset.mem_Icc.mp hs
    have hsFull : s ≤ Rfull := by
      exact hs'.2.trans hHeadEmitted
    have hpass := rootLoop_candidate_emitted n (rootLoopXMin n) s
      (by omega) hs'.1 hsFull
    have hmono0 := sqrt_div_antitone_index n (s - 1) s (by omega)
    have hmono : Nat.sqrt (n / (s + 1)) ≤ Nat.sqrt (n / s) := by
      simpa [Nat.sub_add_cancel hs'.1] using hmono0
    have hpositive : rootLoopXMin n < rootLoopX2 n s := by
      dsimp [rootLoopX2]
      exact hpass.1.trans_le hmono
    omega
  have hY2 : ∀ s ∈ Finset.Icc 1 Rhead,
      rootLoopY2 n s = n / rootLoopX2 n s := by
    intro s hs
    rfl
  have hY5 : ∀ s ∈ Finset.Icc 1 Rhead,
      rootLoopY5 n s = n / (Nat.sqrt (n / (s + 1)) + 1) := by
    intro s hs
    rfl
  have hC1 : ∀ s ∈ Finset.Icc 1 Rhead,
      rootLoopC1 n s =
        (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s := by
    intro s hs
    rfl
  have hC2 : ∀ s ∈ Finset.Icc 1 Rhead,
      rootLoopC2 n s = s * rootLoopX2 n s + rootLoopY2 n s := by
    intro s hs
    rfl
  have hW : ∀ s ∈ Finset.Icc 1 Rhead,
      (rootLoopW n s : ℤ) =
        ((s : ℤ) + 1) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ) -
          (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1) : ℕ) : ℤ) + 1) +
            (rootLoopY5 n s : ℤ)) := by
    intro s hs
    have hs' := Finset.mem_Icc.mp hs
    exact (rootLoopSignedDimensions_of_emitted n s hn16 hs'.1
      (hs'.2.trans hHeadEmitted)).1
  have hH : ∀ s ∈ Finset.Icc 1 Rhead,
      (rootLoopH n s : ℤ) =
        (s : ℤ) * ((Nat.sqrt (n / (s + 1) : ℕ) : ℤ) + 1) +
          (rootLoopY5 n s : ℤ) -
            ((s : ℤ) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ)) := by
    intro s hs
    have hs' := Finset.mem_Icc.mp hs
    exact (rootLoopSignedDimensions_of_emitted n s hn16 hs'.1
      (hs'.2.trans hHeadEmitted)).2

  have hn6 : 1000000 ≤ n := by
    have ht1000 : (1000 : ℝ) ≤ t := by linarith [ht20000]
    have hcube : (1000 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht1000 3
    have hlarge : (1000000 : ℝ) ≤ (n : ℝ) := by
      rw [hn]
      nlinarith [hcube]
    exact_mod_cast hlarge

  have hst : ∀ s ∈ Finset.Icc 1 Rhead, (s : ℝ) + 1 ≤ t / 10 := by
    intro s hs
    have hs' := Finset.mem_Icc.mp hs
    have hsR : (s : ℝ) ≤ (Rhead : ℝ) := by exact_mod_cast hs'.2
    have h := hHeadSpec.2.1
    have h' : (Rhead : ℝ) + 1 ≤ t / 10 := h
    linarith

  have hRD : ∀ s ∈ posRoots (rootLoopW n) (rootLoopH n)
      (Finset.Icc 1 Rhead),
      RootDataWide n
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)) := by
    intro s hs
    obtain ⟨hs0, hW0, hH0⟩ := Finset.mem_filter.mp hs
    have hs1 : 1 ≤ s := (Finset.mem_Icc.mp hs0).1
    have hst' := hst s hs0
    have hsum : ((s + 1 : ℕ) : ℝ) = (s : ℝ) + 1 := by
      push_cast
      ring
    have hCubeR : ((s + 1 : ℕ) : ℝ) ^ 3 ≤ (n : ℝ) := by
      rw [hsum, hn]
      calc
        ((s : ℝ) + 1) ^ 3 ≤ (t / 10) ^ 3 :=
          pow_le_pow_left₀ (by positivity) hst' 3
        _ ≤ t ^ 3 :=
          pow_le_pow_left₀ (by positivity) (by linarith [ht]) 3
    have hCubeN : (s + 1) ^ 3 ≤ n := by
      exact_mod_cast hCubeR
    have hsle : s ≤ s + 1 := by omega
    have hsq : s * s ≤ (s + 1) * (s + 1) :=
      Nat.mul_le_mul hsle hsle
    have hsn' : s * s * (s + 1) ≤ (s + 1) ^ 3 := by
      calc
        s * s * (s + 1) ≤ ((s + 1) * (s + 1)) * (s + 1) :=
          Nat.mul_le_mul_right (s + 1) hsq
        _ = (s + 1) ^ 3 := by ring
    have hsn : s * s * (s + 1) ≤ n := hsn'.trans hCubeN
    exact ⟨s, rootLoopW n s, rootLoopH n s,
      rootLoopC1 n s, rootLoopC2 n s,
      rootLoopY5 n s, rootLoopX2 n s, rootLoopY2 n s, t,
      hs1, (by linarith [ht20000] : 220 ≤ t), hn, hst',
      hX2 s hs0, hX2pos s hs0, hY2 s hs0, hY5 s hs0,
      hC1 s hs0, hC2 s hs0, hW s hs0, hH s hs0,
      hW0, hH0, hsn, rfl⟩

  have hc3700 : c ≤ (1 / 3700 : ℝ) :=
    le_trans hc4000 (by norm_num)

  have hDLHead :
      ∀ s ∈ posRoots (rootLoopW n) (rootLoopH n)
        (Finset.Icc 1 Rhead),
        ∀ l ∈ fbP n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s)),
          c * t < ((nodeF (s, l)).D : ℝ) :=
    hDL_of_roots_survival_wide n 10 rfl
      (fun s => mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))
      (fun s => mkRoot_F s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))
      (posRoots (rootLoopW n) (rootLoopH n) (Finset.Icc 1 Rhead))
      (Nat.sqrt n) (by intro s hs; exact hn6) hRD
      t c ht ht4000 hn (le_of_lt hc) hc3700


  have hHeadUpper :
      (∑ s ∈ Finset.Icc 1 Rhead,
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) ≤
      2 * (1 + (10 : ℝ)) *
        ((1 / 2 : ℝ) * t *
          (1 + (Real.log cHead + Real.log n / 3))) +
        (7 / 6 * (9.6 / (c * Real.sqrt 7))) * t * Real.log n := by
    exact sladkey_total_work_upper_root_wide
      n 10 (Nat.sqrt n) rfl (Nat.le_refl _) hF1
      (rootLoopW n) (rootLoopH n) (rootLoopC1 n) (rootLoopC2 n)
      (rootLoopX2 n) (rootLoopY2 n) (rootLoopY5 n)
      (Finset.Icc 1 Rhead) Rhead (by intro s hs; exact hs)
      Nn t c cHead hn hn3 ht hc hHeadR0 hHeadRt ht20000 hHeadWide
      hN hNn hNn2 hX2 hX2pos hY2 hY5 hC1 hC2 hW hH hDLHead

  let full : Finset ℕ := Finset.Icc 1 Rfull
  let head : Finset ℕ := Finset.Icc 1 Rhead
  let tail : Finset ℕ := full.filter (fun s => Rhead < s)
  have hdisj : Disjoint head tail := by
    apply Finset.disjoint_left.mpr
    intro s hsHead hsTail
    have h1 := (Finset.mem_Icc.mp hsHead).2
    have h2 := (Finset.mem_filter.mp hsTail).2
    omega
  have hunion : head ∪ tail = full := by
    ext s
    simp only [Finset.mem_union, Finset.mem_Icc, Finset.mem_filter, full, head, tail]
    constructor
    · rintro (⟨hs1, hsHead⟩ | ⟨⟨hs1, hsFull⟩, hsTail⟩)
      · exact ⟨hs1, hsHead.trans hHeadEmitted⟩
      · exact ⟨hs1, hsFull⟩
    · rintro ⟨hs1, hsFull⟩
      by_cases hle : s ≤ Rhead
      · exact Or.inl ⟨hs1, hle⟩
      · exact Or.inr ⟨⟨hs1, hsFull⟩, by omega⟩
  have hsum :
      (∑ s ∈ full,
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) =
      (∑ s ∈ head,
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) +
      (∑ s ∈ tail,
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) := by
    rw [← hunion, Finset.sum_union hdisj]

  have htailSub : tail ⊆ rootLoopTailRoots11 n t := by
    intro s hs
    obtain ⟨hsFull, hsAbove⟩ := Finset.mem_filter.mp hs
    have hsReal : (Rhead : ℝ) < (s : ℝ) := by exact_mod_cast hsAbove
    have hthreshold := hHeadSpec.2.2.1
    apply Finset.mem_filter.mpr
    refine ⟨hsFull, ?_⟩
    exact lt_of_le_of_lt hthreshold (by linarith)

  have htailBound :
      (∑ s ∈ tail,
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) ≤ 11 * t := by
    calc
      (∑ s ∈ tail,
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ))
          ≤ ∑ s ∈ rootLoopTailRoots11 n t,
              ((run n 10 (Nat.sqrt n)
                (mkRoot s (rootLoopW n s) (rootLoopH n s)
                  (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ) := by
            apply Finset.sum_le_sum_of_subset_of_nonneg htailSub
            intro s hs hnot
            exact Nat.cast_nonneg _
      _ ≤ 11 * t := rootLoop_tail11_sum_le_11t n t hn ht ht132 hn16

  have hfullEq : rootLoopFullSum n =
      (∑ s ∈ head,
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) +
      (∑ s ∈ tail,
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) := by
    unfold rootLoopFullSum
    simpa [full, Rfull] using hsum

  rw [hfullEq]
  have hmain := add_le_add hHeadUpper htailBound
  simpa [cHead] using hmain

/-- The same full-loop upper bound with the auxiliary cube-root cutoff
chosen canonically and the survival scale fixed at c = 1/4000. -/
theorem rootLoopFullSum_upper_auto
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht20000 : 20000 ≤ t) :
    rootLoopFullSum n ≤
      2 * (1 + (10 : ℝ)) *
        ((1 / 2 : ℝ) * t *
          (1 + (Real.log (1 / 11 + 1 / t) + Real.log n / 3))) +
        (7 / 6 * (9.6 / ((1 / 4000 : ℝ) * Real.sqrt 7))) *
          t * Real.log n + 11 * t := by
  have ht20000R : (20000 : ℝ) ≤ t := by exact_mod_cast ht20000
  have hcube : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by norm_num) ht20000R 3
  have hn400R : (400 : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    nlinarith [hcube]
  have hn400 : 400 ≤ n := by exact_mod_cast hn400R
  have hN := rootLoopNn_bounds n hn400
  exact rootLoopFullSum_upper n t (1 / 4000 : ℝ) hn ht20000
    (by norm_num) (by norm_num) (rootLoopNn n)
    hN.1 hN.2.1 hN.2.2

end Sladkey
end DirichletDivisor
