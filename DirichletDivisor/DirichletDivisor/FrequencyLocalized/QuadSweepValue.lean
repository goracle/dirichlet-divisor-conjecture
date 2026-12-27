module

public import DirichletDivisor.FrequencyLocalized.QuadDyadicFarValue
public import DirichletDivisor.FrequencyLocalized.QuadDyadicRegion
public import DirichletDivisor.FrequencyLocalized.QuadLargeBetaHP

@[expose] public section

set_option linter.style.whitespace false

/-!
# Sweep over a far region with explicit value
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem sweep_far_airy_value_of (c η4 η3 η0 : ℝ) (j : ℕ) (β w ℓ0 σ y0 e B εo : ℝ) (N : ℕ)
    (ovf : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) (ρf : ℝ → ℕ → ℝ)
    (n : ℕ) (hn1 : 1 ≤ n) (hne : σ * (e - y0) ≤ σ * (dyadicT ℓ0 σ y0 n - y0))
    (hprev : n = 1 ∨ σ * (dyadicT ℓ0 σ y0 (n - 1) - y0) < σ * (e - y0))
    (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hβ : 0 < β) (hw : 0 ≤ w) (hdir : 0 ≤ σ * (e - y0))
    (hB : ∀ y ∈ Set.uIcc y0 e, ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B)
    (hor : ∀ a' b' : ℝ, a' ∈ Set.uIcc y0 e → b' ∈ Set.uIcc y0 e → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c η4 η3 η0 (j + m) y) - ovf a' b' m‖ ≤ εo)
    (hrmf : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, ‖rayMoment β m0 k - rmf m0 k‖ ≤ ρf m0 k) :
    ‖(∫ y in y0..e, airyPhaseTerm c η4 η3 η0 j y * ∫ x in (0 : ℝ)..w,
        quadPhase (-(ℓ0 + σ * (y - y0))) β (x : ℂ)) -
      ∑ i ∈ Finset.range n, (if sweepT ℓ0 σ y0 e n i ≤ sweepT ℓ0 σ y0 e n (i + 1) then
        fawVal N σ (dyadicT ℓ0 σ y0 i)
          (ovf (min (sweepT ℓ0 σ y0 e n i) (sweepT ℓ0 σ y0 e n (i + 1)))
            (max (sweepT ℓ0 σ y0 e n i) (sweepT ℓ0 σ y0 e n (i + 1))))
          (rmf (ℓ0 * (3 / 2 : ℝ) ^ i))
        else -fawVal N σ (dyadicT ℓ0 σ y0 i)
          (ovf (min (sweepT ℓ0 σ y0 e n i) (sweepT ℓ0 σ y0 e n (i + 1)))
            (max (sweepT ℓ0 σ y0 e n i) (sweepT ℓ0 σ y0 e n (i + 1))))
          (rmf (ℓ0 * (3 / 2 : ℝ) ^ i)))‖ ≤
      ∑ i ∈ Finset.range n, fawErr N B |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| β w
        (ℓ0 * (3 / 2 : ℝ) ^ i) (dyadicT ℓ0 σ y0 i) σ (ℓ0 * (3 / 2 : ℝ) ^ i / 2)
        (fun _ _ => εo) (ρf (ℓ0 * (3 / 2 : ℝ) ^ i)) := by
  set tp := sweepT ℓ0 σ y0 e n with htp
  have htpi : ∀ i, i < n → tp i = dyadicT ℓ0 σ y0 i := fun i hi => if_pos hi
  have htpn : tp n = e := if_neg (lt_irrefl n)
  have htp0 : tp 0 = y0 := by rw [htpi 0 (by omega), dyadicT_zero]
  -- u-values of the breakpoints lie in `[0, u(e)]`
  have hu0 : ∀ i, 0 ≤ σ * (dyadicT ℓ0 σ y0 i - y0) := by
    intro i
    rw [dyadicT_u ℓ0 σ y0 hσ]
    have := one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 3 / 2) (n := i)
    nlinarith
  have hule : ∀ i, i < n → σ * (dyadicT ℓ0 σ y0 i - y0) ≤ σ * (e - y0) := by
    intro i hi
    rcases hprev with h1 | h2
    · subst h1
      have : i = 0 := by omega
      subst this
      rw [dyadicT_zero]; simpa using hdir
    · have := dyadicT_u_mono ℓ0 σ y0 hℓ hσ (show i ≤ n - 1 by omega)
      exact this.trans h2.le
  have hmem : ∀ i, i ≤ n → tp i ∈ Set.uIcc y0 e := by
    intro i hi
    rcases Nat.lt_or_ge i n with h | h
    · rw [htpi i h]
      have := between_of_u σ y0 y0 e (dyadicT ℓ0 σ y0 i) hσ (by simpa using hu0 i) (hule i h)
      exact this
    · have : i = n := by omega
      subst this; rw [htpn]; exact Set.right_mem_uIcc
  have hsub : ∀ i ∈ Finset.range n,
      min (dyadicT ℓ0 σ y0 i) (dyadicT ℓ0 σ y0 (i + 1)) ≤ min (tp i) (tp (i + 1)) ∧
      max (tp i) (tp (i + 1)) ≤ max (dyadicT ℓ0 σ y0 i) (dyadicT ℓ0 σ y0 (i + 1)) := by
    intro i hi
    have hi' : i < n := Finset.mem_range.1 hi
    rw [htpi i hi']
    rcases Nat.lt_or_ge (i + 1) n with h | h
    · rw [htpi (i + 1) h]; exact ⟨le_rfl, le_rfl⟩
    · have hin : i + 1 = n := by omega
      have hte : tp (i + 1) = e := by rw [hin]; exact htpn
      have hne' : σ * (e - y0) ≤ σ * (dyadicT ℓ0 σ y0 (i + 1) - y0) := by rw [hin]; exact hne
      rw [hte]
      have hb := between_of_u σ y0 (dyadicT ℓ0 σ y0 i) (dyadicT ℓ0 σ y0 (i + 1)) e hσ (hule i hi') hne'
      exact ⟨le_min (min_le_left _ _) hb.1, max_le (le_max_left _ _) hb.2⟩
  have hB' : ∀ i ∈ Finset.range n, ∀ y ∈ Set.Icc (min (tp i) (tp (i + 1))) (max (tp i) (tp (i + 1))),
      ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B := by
    intro i hi y hy
    refine hB y ?_
    have hi' : i ≤ n := (Finset.mem_range.1 hi).le
    have hi1 : i + 1 ≤ n := Finset.mem_range.1 hi
    have := Set.uIcc_subset_uIcc (hmem i hi') (hmem (i + 1) hi1)
    exact this hy
  have hor' : ∀ i ∈ Finset.range n, ∀ k ∈ Finset.range N, ∀ m ∈ Finset.range (k + 1),
      ‖(∫ y in min (tp i) (tp (i + 1))..max (tp i) (tp (i + 1)),
        airyPhaseTerm c η4 η3 η0 (j + m) y) - ovf (min (tp i) (tp (i + 1))) (max (tp i) (tp (i + 1))) m‖
        ≤ εo := by
    intro i hi k hk m hm
    have hkN := Finset.mem_range.1 hk
    have hmk := Finset.mem_range.1 hm
    have hx := hmem i (Finset.mem_range.1 hi).le
    have hy := hmem (i + 1) (Finset.mem_range.1 hi)
    have hmn : min (tp i) (tp (i + 1)) ∈ Set.uIcc y0 e := by
      rcases min_choice (tp i) (tp (i + 1)) with h | h <;> rw [h] <;> assumption
    have hmx : max (tp i) (tp (i + 1)) ∈ Set.uIcc y0 e := by
      rcases max_choice (tp i) (tp (i + 1)) with h | h <;> rw [h] <;> assumption
    exact hor _ _ hmn hmx ((min_le_left _ _).trans (le_max_left _ _)) m (by omega)
  have hrm' : ∀ i ∈ Finset.range n, ∀ k ∈ Finset.range N,
      ‖rayMoment β (ℓ0 * (3 / 2 : ℝ) ^ i) k - rmf (ℓ0 * (3 / 2 : ℝ) ^ i) k‖ ≤
        ρf (ℓ0 * (3 / 2 : ℝ) ^ i) k :=
    fun i _ k _ => hrmf _ (by positivity) k
  have key := dyadic_far_airy_clip_value c η4 η3 η0 j β w ℓ0 σ y0 B N n (fun _ _ _ => εo)
    (fun i m => ovf (min (tp i) (tp (i + 1))) (max (tp i) (tp (i + 1))) m)
    (fun i => rmf (ℓ0 * (3 / 2 : ℝ) ^ i)) (fun i => ρf (ℓ0 * (3 / 2 : ℝ) ^ i)) tp
    hℓ hσ hβ hw hsub hB' hor' hrm'
  rw [htp0, htpn] at key
  exact key


/-- Closed-form number of dyadic pieces. -/
noncomputable def sweepN (ℓ0 σ y0 e : ℝ) : ℕ :=
  max 1 ⌈Real.logb (3 / 2) (1 + σ * (e - y0) / ℓ0)⌉₊

theorem sweepN_spec (ℓ0 σ y0 e : ℝ) (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hdir : 0 ≤ σ * (e - y0)) :
    1 ≤ sweepN ℓ0 σ y0 e ∧ σ * (e - y0) ≤ σ * (dyadicT ℓ0 σ y0 (sweepN ℓ0 σ y0 e) - y0) ∧
      (sweepN ℓ0 σ y0 e = 1 ∨
        σ * (dyadicT ℓ0 σ y0 (sweepN ℓ0 σ y0 e - 1) - y0) < σ * (e - y0)) := by
  have hT : ∀ i : ℕ, σ * (dyadicT ℓ0 σ y0 i - y0) = ℓ0 * (3 / 2 : ℝ) ^ i - ℓ0 := by
    intro i; unfold dyadicT; field_simp; ring
  set X := 1 + σ * (e - y0) / ℓ0 with hX
  have hX1 : 1 ≤ X := by
    have : 0 ≤ σ * (e - y0) / ℓ0 := by positivity
    linarith
  have hL : 0 ≤ Real.logb (3 / 2) X := Real.logb_nonneg (by norm_num) hX1
  have hXpos : 0 < X := by linarith
  have hpowL : (3 / 2 : ℝ) ^ (Real.logb (3 / 2) X) = X :=
    Real.rpow_logb (by norm_num) (by norm_num) hXpos
  refine ⟨le_max_left _ _, ?_, ?_⟩
  · rw [hT]
    have h1 : X ≤ (3 / 2 : ℝ) ^ (sweepN ℓ0 σ y0 e) := by
      calc X = (3 / 2 : ℝ) ^ (Real.logb (3 / 2) X) := hpowL.symm
        _ ≤ (3 / 2 : ℝ) ^ ((⌈Real.logb (3 / 2) X⌉₊ : ℕ) : ℝ) :=
            Real.rpow_le_rpow_of_exponent_le (by norm_num) (Nat.le_ceil _)
        _ = (3 / 2 : ℝ) ^ (⌈Real.logb (3 / 2) X⌉₊) := Real.rpow_natCast _ _
        _ ≤ (3 / 2 : ℝ) ^ (sweepN ℓ0 σ y0 e) :=
            pow_le_pow_right₀ (by norm_num) (le_max_right _ _)
    have h2 : σ * (e - y0) / ℓ0 + 1 ≤ (3 / 2 : ℝ) ^ (sweepN ℓ0 σ y0 e) := by linarith
    rw [div_add_one hℓ.ne', div_le_iff₀ hℓ] at h2
    nlinarith
  · by_cases h1 : sweepN ℓ0 σ y0 e = 1
    · exact Or.inl h1
    · right
      have hc : 1 < ⌈Real.logb (3 / 2) X⌉₊ := by
        by_contra hcon
        apply h1
        unfold sweepN
        rw [← hX]
        omega
      have hn : sweepN ℓ0 σ y0 e = ⌈Real.logb (3 / 2) X⌉₊ := by
        unfold sweepN; rw [← hX]; omega
      rw [hn, hT]
      have hlt := Nat.ceil_lt_add_one hL
      have hnat : ((⌈Real.logb (3 / 2) X⌉₊ - 1 : ℕ) : ℝ) < Real.logb (3 / 2) X := by
        rw [Nat.cast_sub (by omega)]
        push_cast
        linarith
      have h3 : (3 / 2 : ℝ) ^ (⌈Real.logb (3 / 2) X⌉₊ - 1) < X := by
        calc (3 / 2 : ℝ) ^ (⌈Real.logb (3 / 2) X⌉₊ - 1)
            = (3 / 2 : ℝ) ^ (((⌈Real.logb (3 / 2) X⌉₊ - 1 : ℕ) : ℝ)) := (Real.rpow_natCast _ _).symm
          _ < (3 / 2 : ℝ) ^ (Real.logb (3 / 2) X) :=
              Real.rpow_lt_rpow_of_exponent_lt (by norm_num) hnat
          _ = X := hpowL
      have h4 : (3 / 2 : ℝ) ^ (⌈Real.logb (3 / 2) X⌉₊ - 1) < σ * (e - y0) / ℓ0 + 1 := by
        rw [hX] at h3; linarith
      rw [div_add_one hℓ.ne', lt_div_iff₀ hℓ] at h4
      nlinarith


theorem sweep_far_airy_value (c η4 η3 η0 : ℝ) (j : ℕ) (β w ℓ0 σ y0 e B εo : ℝ) (N : ℕ)
    (ovf : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) (ρf : ℝ → ℕ → ℝ)
    (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hβ : 0 < β) (hw : 0 ≤ w) (hdir : 0 ≤ σ * (e - y0))
    (hB : ∀ y ∈ Set.uIcc y0 e, ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B)
    (hor : ∀ a' b' : ℝ, a' ∈ Set.uIcc y0 e → b' ∈ Set.uIcc y0 e → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c η4 η3 η0 (j + m) y) - ovf a' b' m‖ ≤ εo)
    (hrmf : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, ‖rayMoment β m0 k - rmf m0 k‖ ≤ ρf m0 k) :
    ‖(∫ y in y0..e, airyPhaseTerm c η4 η3 η0 j y * ∫ x in (0 : ℝ)..w,
        quadPhase (-(ℓ0 + σ * (y - y0))) β (x : ℂ)) -
      ∑ i ∈ Finset.range (sweepN ℓ0 σ y0 e), (if sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i ≤ sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1) then
        fawVal N σ (dyadicT ℓ0 σ y0 i)
          (ovf (min (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i) (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1)))
            (max (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i) (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1))))
          (rmf (ℓ0 * (3 / 2 : ℝ) ^ i))
        else -fawVal N σ (dyadicT ℓ0 σ y0 i)
          (ovf (min (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i) (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1)))
            (max (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i) (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1))))
          (rmf (ℓ0 * (3 / 2 : ℝ) ^ i)))‖ ≤
      ∑ i ∈ Finset.range (sweepN ℓ0 σ y0 e), fawErr N B |sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1) - sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i| β w
        (ℓ0 * (3 / 2 : ℝ) ^ i) (dyadicT ℓ0 σ y0 i) σ (ℓ0 * (3 / 2 : ℝ) ^ i / 2)
        (fun _ _ => εo) (ρf (ℓ0 * (3 / 2 : ℝ) ^ i)) := by
  obtain ⟨h1, h2, h3⟩ := sweepN_spec ℓ0 σ y0 e hℓ hσ hdir
  exact sweep_far_airy_value_of c η4 η3 η0 j β w ℓ0 σ y0 e B εo N ovf rmf ρf (sweepN ℓ0 σ y0 e) h1 h2 h3
    hℓ hσ hβ hw hdir hB hor hrmf


/-- The raw per-piece ledger of the dyadic sweep is bounded by the cleaned one. -/
theorem sweep_raw_le_clean (β w ℓ0 σ y0 e B εo : ℝ) (N n : ℕ) (hn1 : 1 ≤ n)
    (hne : σ * (e - y0) ≤ σ * (dyadicT ℓ0 σ y0 n - y0))
    (hprev : n = 1 ∨ σ * (dyadicT ℓ0 σ y0 (n - 1) - y0) < σ * (e - y0))
    (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hβ : 0 < β) (hw : 0 ≤ w) (hdir : 0 ≤ σ * (e - y0))
    (hB0 : 0 ≤ B) (hεo : 0 ≤ εo) :
    ∑ i ∈ Finset.range n,
      (B * |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| *
          ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)) +
            1 / (2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i))) +
            (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ N / (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (N + 1))) +
         ∑ k ∈ Finset.range N,
          (∑ m ∈ Finset.range (k + 1),
            ‖((Nat.choose k m : ℕ) : ℂ) *
              ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖ * εo) /
              (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (k + 1))) ≤
      B * |e - y0| / (2 * β * w + ℓ0) + n * (B / (|σ| * 2 ^ N)) +
        n * (εo / (2 * Real.pi * ℓ0) *
          ∑ k ∈ Finset.range N, (|σ| * (1 + max |y0| |e|) / ℓ0) ^ k) := by
  have hY : ∀ i, i < n → |dyadicT ℓ0 σ y0 i| ≤ max |y0| |e| := by
    intro i hi
    have hu0 : ∀ i : ℕ, 0 ≤ σ * (dyadicT ℓ0 σ y0 i - y0) := by
      intro i; rw [dyadicT_u ℓ0 σ y0 hσ]
      have := one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 3 / 2) (n := i); nlinarith
    have hb := between_of_u σ y0 y0 e (dyadicT ℓ0 σ y0 i) hσ (by simpa using hu0 i)
      (sweep_u_le ℓ0 σ y0 e n hℓ hσ hdir hprev i hi)
    rw [abs_le]
    constructor
    · have h1 : -(max |y0| |e|) ≤ min y0 e := by
        rcases min_choice y0 e with h | h <;> rw [h]
        · exact (neg_le_neg (le_max_left _ _)).trans (neg_abs_le y0) |> fun h => by linarith [neg_abs_le y0, le_max_left |y0| |e|]
        · linarith [neg_abs_le e, le_max_right |y0| |e|]
      linarith [hb.1]
    · have h1 : max y0 e ≤ max |y0| |e| := by
        rcases max_choice y0 e with h | h <;> rw [h]
        · linarith [le_abs_self y0, le_max_left |y0| |e|]
        · linarith [le_abs_self e, le_max_right |y0| |e|]
      linarith [hb.2]
  have hpiece : ∀ i ∈ Finset.range n,
      (B * |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| *
          ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)) +
            1 / (2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i))) +
            (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ N / (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (N + 1))) +
         ∑ k ∈ Finset.range N,
          (∑ m ∈ Finset.range (k + 1),
            ‖((Nat.choose k m : ℕ) : ℂ) *
              ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖ * εo) /
              (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (k + 1))) ≤
      B * |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| / (2 * β * w + ℓ0) +
        B / (|σ| * 2 ^ N) +
        εo / (2 * Real.pi * ℓ0) * ∑ k ∈ Finset.range N, (|σ| * (1 + max |y0| |e|) / ℓ0) ^ k := by
    intro i hi
    have hi' := Finset.mem_range.1 hi
    set Δ := |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| with hΔ
    have hΔ0 : 0 ≤ Δ := abs_nonneg _
    have hΔle := (sweep_abs_step ℓ0 σ y0 e n hℓ hσ hdir hne hprev i hi').1
    have hℓi : ℓ0 ≤ ℓ0 * (3 / 2 : ℝ) ^ i := by
      have := one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 3 / 2) (n := i)
      nlinarith
    have hℓi0 : 0 < ℓ0 * (3 / 2 : ℝ) ^ i := by positivity
    have hX : 0 < 2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i := by positivity
    have hX0 : 0 < 2 * β * w + ℓ0 := by positivity
    -- window part
    have hwin : 1 / (Real.sqrt 2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)) +
        1 / (2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)) ≤ 1 / (2 * β * w + ℓ0) :=
      (wc_le _ hX).trans (one_div_le_one_div_of_le hX0 (by linarith))
    have hA : B * Δ * ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)) +
            1 / (2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i))) +
            (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ N / (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (N + 1))) ≤
        B * Δ / (2 * β * w + ℓ0) + B / (|σ| * 2 ^ N) := by
      rw [mul_add]
      refine add_le_add ?_ (sweep_taylor_term_le B (ℓ0 * (3 / 2 : ℝ) ^ i) σ
        (sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i) N hB0 hℓi0 hσ hΔle)
      calc B * Δ * (1 / (Real.sqrt 2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)) +
            1 / (2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)))
          ≤ B * Δ * (1 / (2 * β * w + ℓ0)) := by gcongr
        _ = _ := by ring
    -- coefficient part
    have hC : ∑ k ∈ Finset.range N,
          (∑ m ∈ Finset.range (k + 1),
            ‖((Nat.choose k m : ℕ) : ℂ) *
              ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖ * εo) /
              (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (k + 1)) ≤
        εo / (2 * Real.pi * ℓ0) * ∑ k ∈ Finset.range N, (|σ| * (1 + max |y0| |e|) / ℓ0) ^ k := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun k hk => ?_)
      rw [← Finset.sum_mul]
      have hco := poly_coeff_sum_le σ (dyadicT ℓ0 σ y0 i) (max |y0| |e|) (hY i hi') k
      have hnum : (∑ m ∈ Finset.range (k + 1),
          ‖((Nat.choose k m : ℕ) : ℂ) * ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖) * εo ≤
          (|σ| * (1 + max |y0| |e|)) ^ k * εo := mul_le_mul_of_nonneg_right hco hεo
      have hden : ℓ0 ^ (k + 1) ≤ (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (k + 1) :=
        pow_le_pow_left₀ hℓ.le hℓi _
      calc (∑ m ∈ Finset.range (k + 1),
          ‖((Nat.choose k m : ℕ) : ℂ) * ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖) * εo /
            (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (k + 1))
          ≤ (|σ| * (1 + max |y0| |e|)) ^ k * εo / (2 * Real.pi * ℓ0 ^ (k + 1)) := by
            apply div_le_div₀ (by positivity) hnum (by positivity)
            exact mul_le_mul_of_nonneg_left hden (by positivity)
        _ = εo / (2 * Real.pi * ℓ0) * (|σ| * (1 + max |y0| |e|) / ℓ0) ^ k := by
            rw [div_pow, pow_succ]; field_simp
    linarith [hA, hC]
  refine (Finset.sum_le_sum hpiece).trans ?_
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  have hsum := sweep_total ℓ0 σ y0 e n hn1 hℓ hσ hdir hne hprev
  have : ∑ i ∈ Finset.range n, B * |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| /
      (2 * β * w + ℓ0) = B * |e - y0| / (2 * β * w + ℓ0) := by
    rw [← Finset.sum_div, ← Finset.mul_sum, hsum]
  rw [this]



theorem sweep_far_airy_clean_value (c η4 η3 η0 : ℝ) (j : ℕ) (β w ℓ0 σ y0 e B εo : ℝ) (N : ℕ)
    (ovf : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) (ρf : ℝ → ℕ → ℝ)
    (hεo : 0 ≤ εo) (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hβ : 0 < β) (hw : 0 ≤ w) (hdir : 0 ≤ σ * (e - y0))
    (hB : ∀ y ∈ Set.uIcc y0 e, ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B)
    (hor : ∀ a' b' : ℝ, a' ∈ Set.uIcc y0 e → b' ∈ Set.uIcc y0 e → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c η4 η3 η0 (j + m) y) - ovf a' b' m‖ ≤ εo)
    (hrmf : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, ‖rayMoment β m0 k - rmf m0 k‖ ≤ ρf m0 k) :
    ‖(∫ y in y0..e, airyPhaseTerm c η4 η3 η0 j y * ∫ x in (0 : ℝ)..w,
        quadPhase (-(ℓ0 + σ * (y - y0))) β (x : ℂ)) -
      ∑ i ∈ Finset.range (sweepN ℓ0 σ y0 e), (if sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i ≤ sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1) then
        fawVal N σ (dyadicT ℓ0 σ y0 i)
          (ovf (min (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i) (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1)))
            (max (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i) (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1))))
          (rmf (ℓ0 * (3 / 2 : ℝ) ^ i))
        else -fawVal N σ (dyadicT ℓ0 σ y0 i)
          (ovf (min (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i) (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1)))
            (max (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i) (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1))))
          (rmf (ℓ0 * (3 / 2 : ℝ) ^ i)))‖ ≤
      (B * |e - y0| / (2 * β * w + ℓ0) + (sweepN ℓ0 σ y0 e : ℝ) * (B / (|σ| * 2 ^ N)) +
        (sweepN ℓ0 σ y0 e : ℝ) * (εo / (2 * Real.pi * ℓ0) *
          ∑ k ∈ Finset.range N, (|σ| * (1 + max |y0| |e|) / ℓ0) ^ k)) +
      ∑ i ∈ Finset.range (sweepN ℓ0 σ y0 e), ∑ k ∈ Finset.range N,
        (2 * Real.pi) ^ k / (k.factorial : ℝ) * ρf (ℓ0 * (3 / 2 : ℝ) ^ i) k *
          (B * (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ k *
            |sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1) - sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i| +
            ∑ m ∈ Finset.range (k + 1),
              ‖((Nat.choose k m : ℕ) : ℂ) * ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖ * εo) := by
  have hB0 : 0 ≤ B := by
    have : y0 ∈ Set.uIcc y0 e := Set.left_mem_uIcc
    exact (norm_nonneg _).trans (hB y0 this)
  have hv := sweep_far_airy_value c η4 η3 η0 j β w ℓ0 σ y0 e B εo N ovf rmf ρf hℓ hσ hβ hw hdir hB hor hrmf
  obtain ⟨h1, h2, h3⟩ := sweepN_spec ℓ0 σ y0 e hℓ hσ hdir
  have hraw := sweep_raw_le_clean β w ℓ0 σ y0 e B εo N (sweepN ℓ0 σ y0 e) h1 h2 h3 hℓ hσ hβ hw hdir hB0 hεo
  have hsplit : ∑ i ∈ Finset.range (sweepN ℓ0 σ y0 e), fawErr N B
      |sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1) - sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i| β w
        (ℓ0 * (3 / 2 : ℝ) ^ i) (dyadicT ℓ0 σ y0 i) σ (ℓ0 * (3 / 2 : ℝ) ^ i / 2)
        (fun _ _ => εo) (ρf (ℓ0 * (3 / 2 : ℝ) ^ i)) =
      ∑ i ∈ Finset.range (sweepN ℓ0 σ y0 e),
        (B * |sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1) - sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i| *
          ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)) +
            1 / (2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i))) +
            (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ N / (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (N + 1))) +
         ∑ k ∈ Finset.range N,
          (∑ m ∈ Finset.range (k + 1),
            ‖((Nat.choose k m : ℕ) : ℂ) *
              ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖ * εo) /
              (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (k + 1))) +
      ∑ i ∈ Finset.range (sweepN ℓ0 σ y0 e), ∑ k ∈ Finset.range N,
        (2 * Real.pi) ^ k / (k.factorial : ℝ) * ρf (ℓ0 * (3 / 2 : ℝ) ^ i) k *
          (B * (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ k *
            |sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1) - sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i| +
            ∑ m ∈ Finset.range (k + 1),
              ‖((Nat.choose k m : ℕ) : ℂ) * ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖ * εo) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    unfold fawErr
    ring
  rw [hsplit] at hv
  linarith


/-- Explicit value of the sweep. -/
noncomputable def sweepVal (N : ℕ) (ℓ0 σ y0 e : ℝ) (ovf : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) : ℂ :=
  ∑ i ∈ Finset.range (sweepN ℓ0 σ y0 e),
    (if sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i ≤ sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1) then
      fawVal N σ (dyadicT ℓ0 σ y0 i)
        (ovf (min (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i) (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1)))
          (max (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i) (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1))))
        (rmf (ℓ0 * (3 / 2 : ℝ) ^ i))
    else -fawVal N σ (dyadicT ℓ0 σ y0 i)
        (ovf (min (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i) (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1)))
          (max (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i) (sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1))))
        (rmf (ℓ0 * (3 / 2 : ℝ) ^ i)))

/-- The ray-moment part of the sweep error. -/
noncomputable def sweepRhoErr (N : ℕ) (B εo ℓ0 σ y0 e : ℝ) (ρf : ℝ → ℕ → ℝ) : ℝ :=
  ∑ i ∈ Finset.range (sweepN ℓ0 σ y0 e), ∑ k ∈ Finset.range N,
    (2 * Real.pi) ^ k / (k.factorial : ℝ) * ρf (ℓ0 * (3 / 2 : ℝ) ^ i) k *
      (B * (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ k *
        |sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) (i + 1) - sweepT ℓ0 σ y0 e (sweepN ℓ0 σ y0 e) i| +
        ∑ m ∈ Finset.range (k + 1),
          ‖((Nat.choose k m : ℕ) : ℂ) * ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖ * εo)

theorem sweep_value (c η4 η3 η0 : ℝ) (j : ℕ) (β w ℓ0 σ y0 e B εo : ℝ) (N : ℕ)
    (ovf : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) (ρf : ℝ → ℕ → ℝ)
    (hεo : 0 ≤ εo) (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hβ : 0 < β) (hw : 0 ≤ w) (hdir : 0 ≤ σ * (e - y0))
    (hB : ∀ y ∈ Set.uIcc y0 e, ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B)
    (hor : ∀ a' b' : ℝ, a' ∈ Set.uIcc y0 e → b' ∈ Set.uIcc y0 e → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c η4 η3 η0 (j + m) y) - ovf a' b' m‖ ≤ εo)
    (hrmf : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, ‖rayMoment β m0 k - rmf m0 k‖ ≤ ρf m0 k) :
    ‖(∫ y in y0..e, airyPhaseTerm c η4 η3 η0 j y * ∫ x in (0 : ℝ)..w,
        quadPhase (-(ℓ0 + σ * (y - y0))) β (x : ℂ)) - sweepVal N ℓ0 σ y0 e ovf rmf‖ ≤
      sweepErr B |e - y0| (2 * β * w) ℓ0 |σ| (max |y0| |e|) εo N (sweepN ℓ0 σ y0 e) +
        sweepRhoErr N B εo ℓ0 σ y0 e ρf :=
  sweep_far_airy_clean_value c η4 η3 η0 j β w ℓ0 σ y0 e B εo N ovf rmf ρf hεo hℓ hσ hβ hw hdir hB hor hrmf

end ThreeTen
end DirichletDivisor
