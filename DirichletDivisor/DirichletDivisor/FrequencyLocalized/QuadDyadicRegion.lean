module

public import DirichletDivisor.FrequencyLocalized.QuadWindowIdentities

@[expose] public section

set_option linter.style.whitespace false

/-!
# One far region as a dyadic sweep (route (B), brick 8)

Starting at `y0` (level `ℓ0 = m(y0)`) and moving to `e` with `σ (e - y0) ≥ 0`, the breakpoints are
`dyadicT` up to the first index `n` whose breakpoint passes `e`, and then `e`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Breakpoints `T 0, …, T (n-1), e`. -/
noncomputable def sweepT (ℓ0 σ y0 e : ℝ) (n i : ℕ) : ℝ :=
  if i < n then dyadicT ℓ0 σ y0 i else e

theorem exists_sweep_index (ℓ0 σ y0 e : ℝ) (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hdir : 0 ≤ σ * (e - y0)) :
    ∃ n : ℕ, 1 ≤ n ∧ σ * (e - y0) ≤ σ * (dyadicT ℓ0 σ y0 n - y0) ∧
      (n = 1 ∨ σ * (dyadicT ℓ0 σ y0 (n - 1) - y0) < σ * (e - y0)) := by
  have hT : ∀ i : ℕ, σ * (dyadicT ℓ0 σ y0 i - y0) = ℓ0 * (3 / 2 : ℝ) ^ i - ℓ0 := by
    intro i; unfold dyadicT; field_simp; ring
  have hex : ∃ n : ℕ, 1 ≤ n ∧ σ * (e - y0) ≤ σ * (dyadicT ℓ0 σ y0 n - y0) := by
    obtain ⟨m, hm⟩ := pow_unbounded_of_one_lt ((σ * (e - y0) + ℓ0) / ℓ0)
      (by norm_num : (1 : ℝ) < 3 / 2)
    refine ⟨m + 1, by omega, ?_⟩
    rw [hT]
    have h1 : (σ * (e - y0) + ℓ0) / ℓ0 < (3 / 2 : ℝ) ^ m := hm
    rw [div_lt_iff₀ hℓ] at h1
    have h2 : (3 / 2 : ℝ) ^ (m + 1) = (3 / 2) * (3 / 2 : ℝ) ^ m := by ring
    nlinarith [pow_pos (by norm_num : (0 : ℝ) < 3 / 2) m]
  classical
  refine ⟨Nat.find hex, (Nat.find_spec hex).1, (Nat.find_spec hex).2, ?_⟩
  by_cases h1 : Nat.find hex = 1
  · exact Or.inl h1
  · right
    have hpos : 1 ≤ Nat.find hex - 1 := by
      have := (Nat.find_spec hex).1; omega
    have hlt := Nat.find_min hex (show Nat.find hex - 1 < Nat.find hex by
      have := (Nat.find_spec hex).1; omega)
    push_neg at hlt
    exact hlt hpos

theorem dyadicT_zero (ℓ0 σ y0 : ℝ) : dyadicT ℓ0 σ y0 0 = y0 := by
  unfold dyadicT; simp

theorem dyadicT_u (ℓ0 σ y0 : ℝ) (hσ : σ ≠ 0) (i : ℕ) :
    σ * (dyadicT ℓ0 σ y0 i - y0) = ℓ0 * (3 / 2 : ℝ) ^ i - ℓ0 := by
  unfold dyadicT; field_simp; ring

theorem dyadicT_u_mono (ℓ0 σ y0 : ℝ) (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) {i j : ℕ} (hij : i ≤ j) :
    σ * (dyadicT ℓ0 σ y0 i - y0) ≤ σ * (dyadicT ℓ0 σ y0 j - y0) := by
  rw [dyadicT_u ℓ0 σ y0 hσ, dyadicT_u ℓ0 σ y0 hσ]
  have := pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 3 / 2) hij
  nlinarith

/-- `u(y) = σ (y - y0)`: if `u(a) ≤ u(x) ≤ u(b)` then `x` lies between `a` and `b`. -/
theorem between_of_u (σ y0 a b x : ℝ) (hσ : σ ≠ 0) (h1 : σ * (a - y0) ≤ σ * (x - y0))
    (h2 : σ * (x - y0) ≤ σ * (b - y0)) :
    min a b ≤ x ∧ x ≤ max a b := by
  rcases lt_or_gt_of_ne hσ with hs | hs
  · constructor
    · exact (min_le_right a b).trans (by nlinarith)
    · exact (by nlinarith : x ≤ a).trans (le_max_left _ _)
  · constructor
    · exact (min_le_left a b).trans (by nlinarith)
    · exact (by nlinarith : x ≤ b).trans (le_max_right _ _)

/-- **Sweep over one far region (raw form).** -/
theorem sweep_far_airy_of (c η4 η3 η0 : ℝ) (j : ℕ) (β w ℓ0 σ y0 e B εo : ℝ) (N : ℕ)
    (n : ℕ) (hn1 : 1 ≤ n) (hne : σ * (e - y0) ≤ σ * (dyadicT ℓ0 σ y0 n - y0))
    (hprev : n = 1 ∨ σ * (dyadicT ℓ0 σ y0 (n - 1) - y0) < σ * (e - y0))
    (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hβ : 0 < β) (hw : 0 ≤ w) (hdir : 0 ≤ σ * (e - y0))
    (hB : ∀ y ∈ Set.uIcc y0 e, ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B)
    (hor : ∀ a' b' : ℝ, a' ∈ Set.uIcc y0 e → b' ∈ Set.uIcc y0 e → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c η4 η3 η0 (j + m) a' b' εo) :
    ∃ V : ℂ, ‖(∫ y in y0..e, airyPhaseTerm c η4 η3 η0 j y *
        ∫ x in (0 : ℝ)..w, quadPhase (-(ℓ0 + σ * (y - y0))) β (x : ℂ)) - V‖ ≤
      ∑ i ∈ Finset.range n,
        (B * |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| *
          ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)) +
            1 / (2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i))) +
            (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ N / (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (N + 1))) +
         ∑ k ∈ Finset.range N,
          (∑ m ∈ Finset.range (k + 1),
            ‖((Nat.choose k m : ℕ) : ℂ) *
              ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖ * εo) /
              (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (k + 1))) := by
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
      AiryApprox c η4 η3 η0 (j + m) (min (tp i) (tp (i + 1))) (max (tp i) (tp (i + 1))) εo := by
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
  have key := dyadic_far_airy_clip c η4 η3 η0 j β w ℓ0 σ y0 B N n (fun _ _ _ => εo) tp
    hℓ hσ hβ hw hsub hB' hor'
  rw [htp0, htpn] at key
  exact key


/-- **Sweep over one far region (raw form).** -/
theorem sweep_far_airy (c η4 η3 η0 : ℝ) (j : ℕ) (β w ℓ0 σ y0 e B εo : ℝ) (N : ℕ)
    (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hβ : 0 < β) (hw : 0 ≤ w) (hdir : 0 ≤ σ * (e - y0))
    (hB : ∀ y ∈ Set.uIcc y0 e, ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B)
    (hor : ∀ a' b' : ℝ, a' ∈ Set.uIcc y0 e → b' ∈ Set.uIcc y0 e → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c η4 η3 η0 (j + m) a' b' εo) :
    ∃ n : ℕ, 1 ≤ n ∧ (n = 1 ∨ σ * (dyadicT ℓ0 σ y0 (n - 1) - y0) < σ * (e - y0)) ∧
      ∃ V : ℂ, ‖(∫ y in y0..e, airyPhaseTerm c η4 η3 η0 j y *
        ∫ x in (0 : ℝ)..w, quadPhase (-(ℓ0 + σ * (y - y0))) β (x : ℂ)) - V‖ ≤
      ∑ i ∈ Finset.range n,
        (B * |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| *
          ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)) +
            1 / (2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i))) +
            (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ N / (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (N + 1))) +
         ∑ k ∈ Finset.range N,
          (∑ m ∈ Finset.range (k + 1),
            ‖((Nat.choose k m : ℕ) : ℂ) *
              ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖ * εo) /
              (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (k + 1))) := by
  obtain ⟨n, hn1, hne, hprev⟩ := exists_sweep_index ℓ0 σ y0 e hℓ hσ hdir
  refine ⟨n, hn1, hprev, ?_⟩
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
      AiryApprox c η4 η3 η0 (j + m) (min (tp i) (tp (i + 1))) (max (tp i) (tp (i + 1))) εo := by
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
  have key := dyadic_far_airy_clip c η4 η3 η0 j β w ℓ0 σ y0 B N n (fun _ _ _ => εo) tp
    hℓ hσ hβ hw hsub hB' hor'
  rw [htp0, htpn] at key
  exact key

theorem poly_coeff_sum_le (σ T Y : ℝ) (hT : |T| ≤ Y) (k : ℕ) :
    ∑ m ∈ Finset.range (k + 1), ‖((Nat.choose k m : ℕ) : ℂ) * ((σ ^ k * (-T) ^ (k - m) : ℝ) : ℂ)‖ ≤
      (|σ| * (1 + Y)) ^ k := by
  have hY : 0 ≤ Y := (abs_nonneg T).trans hT
  have hterm : ∀ m ∈ Finset.range (k + 1),
      ‖((Nat.choose k m : ℕ) : ℂ) * ((σ ^ k * (-T) ^ (k - m) : ℝ) : ℂ)‖ ≤
        |σ| ^ k * ((1 : ℝ) ^ m * Y ^ (k - m) * (Nat.choose k m : ℝ)) := by
    intro m hm
    rw [norm_mul, Complex.norm_natCast, Complex.norm_real, Real.norm_eq_abs, abs_mul, abs_pow,
      abs_pow, abs_neg]
    rw [one_pow, one_mul]
    have : |T| ^ (k - m) ≤ Y ^ (k - m) := pow_le_pow_left₀ (abs_nonneg T) hT _
    calc (Nat.choose k m : ℝ) * (|σ| ^ k * |T| ^ (k - m)) ≤
          (Nat.choose k m : ℝ) * (|σ| ^ k * Y ^ (k - m)) := by gcongr
      _ = _ := by ring
  refine (Finset.sum_le_sum hterm).trans ?_
  rw [← Finset.mul_sum, mul_pow, ← add_pow]

/-- Per-piece window-constant bound. -/
theorem wc_le (X : ℝ) (hX : 0 < X) :
    1 / (Real.sqrt 2 * Real.pi * X) + 1 / (2 * Real.pi * X) ≤ 1 / X := by
  have h2 : (1 : ℝ) ≤ Real.sqrt 2 := by
    rw [show (1 : ℝ) = Real.sqrt 1 by simp]; exact Real.sqrt_le_sqrt (by norm_num)
  have hpi := Real.pi_gt_three
  have hs : 0 < Real.sqrt 2 := by linarith
  rw [div_add_div _ _ (by positivity) (by positivity), div_le_div_iff₀ (by positivity) hX]
  have key : 2 + Real.sqrt 2 ≤ 2 * Real.sqrt 2 * Real.pi := by nlinarith
  nlinarith [mul_nonneg (mul_pos (mul_pos hX hX) Real.pi_pos).le (sub_nonneg.2 key)]

/-- Per-piece Taylor-term bound. -/
theorem sweep_taylor_term_le (B ℓ σ Δ : ℝ) (N : ℕ) (hB : 0 ≤ B) (hℓ : 0 < ℓ) (hσ : σ ≠ 0)
    (hΔ : |Δ| ≤ ℓ / (2 * |σ|)) :
    B * |Δ| * ((ℓ / 2) ^ N / (2 * Real.pi * ℓ ^ (N + 1))) ≤ B / (|σ| * 2 ^ N) := by
  have hσp : 0 < |σ| := abs_pos.2 hσ
  have h1 : (ℓ / 2) ^ N / (2 * Real.pi * ℓ ^ (N + 1)) = 1 / (2 ^ N * (2 * Real.pi * ℓ)) := by
    rw [div_pow, pow_succ]; field_simp
  rw [h1]
  calc B * |Δ| * (1 / (2 ^ N * (2 * Real.pi * ℓ)))
      ≤ B * (ℓ / (2 * |σ|)) * (1 / (2 ^ N * (2 * Real.pi * ℓ))) := by gcongr
    _ = B / (|σ| * 2 ^ N) * (1 / (4 * Real.pi)) := by field_simp; ring
    _ ≤ B / (|σ| * 2 ^ N) * 1 := by
        gcongr
        rw [div_le_one (by positivity)]; nlinarith [Real.pi_gt_three]
    _ = _ := by ring

theorem sweep_u_le (ℓ0 σ y0 e : ℝ) (n : ℕ) (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hdir : 0 ≤ σ * (e - y0))
    (hprev : n = 1 ∨ σ * (dyadicT ℓ0 σ y0 (n - 1) - y0) < σ * (e - y0)) (i : ℕ) (hi : i < n) :
    σ * (dyadicT ℓ0 σ y0 i - y0) ≤ σ * (e - y0) := by
  rcases hprev with h1 | h2
  · subst h1
    have : i = 0 := by omega
    subst this
    rw [dyadicT_zero]; simpa using hdir
  · exact (dyadicT_u_mono ℓ0 σ y0 hℓ hσ (show i ≤ n - 1 by omega)).trans h2.le

theorem sweep_step (ℓ0 σ y0 e : ℝ) (n : ℕ) (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hdir : 0 ≤ σ * (e - y0))
    (hne : σ * (e - y0) ≤ σ * (dyadicT ℓ0 σ y0 n - y0))
    (hprev : n = 1 ∨ σ * (dyadicT ℓ0 σ y0 (n - 1) - y0) < σ * (e - y0)) (i : ℕ) (hi : i < n) :
    0 ≤ σ * (sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i) ∧
      σ * (sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i) ≤ ℓ0 * (3 / 2 : ℝ) ^ i / 2 := by
  have hk := dyadic_slope ℓ0 σ y0 hσ i
  have hu := sweep_u_le ℓ0 σ y0 e n hℓ hσ hdir hprev i hi
  have hpos : 0 < ℓ0 * (3 / 2 : ℝ) ^ i / 2 := by positivity
  unfold sweepT
  rw [if_pos hi]
  by_cases h : i + 1 < n
  · rw [if_pos h, hk]; exact ⟨hpos.le, le_rfl⟩
  · have hin : i + 1 = n := by omega
    rw [if_neg h]
    have hT := dyadicT_u ℓ0 σ y0 hσ (i + 1)
    have hTi := dyadicT_u ℓ0 σ y0 hσ i
    rw [hin] at hT
    constructor
    · nlinarith
    · rw [hin] at hk
      nlinarith

theorem sweep_abs_step (ℓ0 σ y0 e : ℝ) (n : ℕ) (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hdir : 0 ≤ σ * (e - y0))
    (hne : σ * (e - y0) ≤ σ * (dyadicT ℓ0 σ y0 n - y0))
    (hprev : n = 1 ∨ σ * (dyadicT ℓ0 σ y0 (n - 1) - y0) < σ * (e - y0)) (i : ℕ) (hi : i < n) :
    |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| ≤ ℓ0 * (3 / 2 : ℝ) ^ i / (2 * |σ|) ∧
      |σ| * |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| =
        σ * (sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i) := by
  obtain ⟨h0, h1⟩ := sweep_step ℓ0 σ y0 e n hℓ hσ hdir hne hprev i hi
  have hσp : 0 < |σ| := abs_pos.2 hσ
  have heq : |σ| * |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| =
      σ * (sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i) := by
    rw [← abs_mul, abs_of_nonneg h0]
  refine ⟨?_, heq⟩
  rw [le_div_iff₀ (by positivity)]
  nlinarith

theorem sweep_total (ℓ0 σ y0 e : ℝ) (n : ℕ) (hn1 : 1 ≤ n) (hℓ : 0 < ℓ0) (hσ : σ ≠ 0)
    (hdir : 0 ≤ σ * (e - y0)) (hne : σ * (e - y0) ≤ σ * (dyadicT ℓ0 σ y0 n - y0))
    (hprev : n = 1 ∨ σ * (dyadicT ℓ0 σ y0 (n - 1) - y0) < σ * (e - y0)) :
    ∑ i ∈ Finset.range n, |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| = |e - y0| := by
  have hσp : 0 < |σ| := abs_pos.2 hσ
  have h1 : |σ| * ∑ i ∈ Finset.range n, |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| =
      σ * (e - y0) := by
    rw [Finset.mul_sum]
    rw [Finset.sum_congr rfl (fun i hi => (sweep_abs_step ℓ0 σ y0 e n hℓ hσ hdir hne hprev i
      (Finset.mem_range.1 hi)).2)]
    rw [← Finset.mul_sum, Finset.sum_range_sub (fun i => sweepT ℓ0 σ y0 e n i) n]
    have hn0 : sweepT ℓ0 σ y0 e n n = e := by unfold sweepT; rw [if_neg (lt_irrefl n)]
    have h00 : sweepT ℓ0 σ y0 e n 0 = y0 := by
      unfold sweepT; rw [if_pos (by omega), dyadicT_zero]
    simp only [hn0, h00]
  have h2 : |σ| * |e - y0| = σ * (e - y0) := by rw [← abs_mul, abs_of_nonneg hdir]
  have := h1.trans h2.symm
  exact mul_left_cancel₀ hσp.ne' this

/-- **Sweep over one far region, cleaned bound.**  `D = |e - y0|`, `Y = max |y0| |e|`,
`Q = |σ|(1+Y)/ℓ0`. -/
theorem sweep_far_airy_clean (c η4 η3 η0 : ℝ) (j : ℕ) (β w ℓ0 σ y0 e B εo : ℝ) (N : ℕ)
    (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hβ : 0 < β) (hw : 0 ≤ w) (hdir : 0 ≤ σ * (e - y0))
    (hB0 : 0 ≤ B) (hεo : 0 ≤ εo)
    (hB : ∀ y ∈ Set.uIcc y0 e, ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B)
    (hor : ∀ a' b' : ℝ, a' ∈ Set.uIcc y0 e → b' ∈ Set.uIcc y0 e → a' ≤ b' → ∀ m : ℕ, m < N →
      AiryApprox c η4 η3 η0 (j + m) a' b' εo) :
    ∃ n : ℕ, 1 ≤ n ∧ (3 / 2 : ℝ) ^ (n - 1) ≤ 1 + |σ| * |e - y0| / ℓ0 ∧
      ∃ V : ℂ, ‖(∫ y in y0..e, airyPhaseTerm c η4 η3 η0 j y *
        ∫ x in (0 : ℝ)..w, quadPhase (-(ℓ0 + σ * (y - y0))) β (x : ℂ)) - V‖ ≤
      B * |e - y0| / (2 * β * w + ℓ0) + n * (B / (|σ| * 2 ^ N)) +
        n * (εo / (2 * Real.pi * ℓ0) *
          ∑ k ∈ Finset.range N, (|σ| * (1 + max |y0| |e|) / ℓ0) ^ k) := by
  obtain ⟨n, hn1, hne, hprev⟩ := exists_sweep_index ℓ0 σ y0 e hℓ hσ hdir
  refine ⟨n, hn1, ?_, ?_⟩
  · rcases hprev with h1 | h2
    · subst h1; simp only [Nat.sub_self, pow_zero]
      have : 0 ≤ |σ| * |e - y0| / ℓ0 := by positivity
      linarith
    · have hT := dyadicT_u ℓ0 σ y0 hσ (n - 1)
      have h3 : σ * (e - y0) = |σ| * |e - y0| := by rw [← abs_mul, abs_of_nonneg hdir]
      rw [hT, h3] at h2
      have : (3 / 2 : ℝ) ^ (n - 1) < 1 + |σ| * |e - y0| / ℓ0 := by
        rw [← sub_lt_iff_lt_add', ← mul_lt_mul_iff_of_pos_left hℓ]
        field_simp
        linarith
      exact this.le
  obtain ⟨V, hV⟩ := sweep_far_airy_of c η4 η3 η0 j β w ℓ0 σ y0 e B εo N n hn1 hne hprev hℓ hσ hβ hw
    hdir hB hor
  refine ⟨V, hV.trans ?_⟩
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

end ThreeTen