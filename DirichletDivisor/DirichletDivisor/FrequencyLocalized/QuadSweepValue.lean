module

public import DirichletDivisor.FrequencyLocalized.QuadDyadicFarValue
public import DirichletDivisor.FrequencyLocalized.QuadDyadicRegion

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

end ThreeTen
end DirichletDivisor
