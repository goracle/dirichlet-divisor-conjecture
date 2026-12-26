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

end ThreeTen
end DirichletDivisor
