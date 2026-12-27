module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

/-!
# Refined window cuts for the Mordell edge cells

Each Mordell branch piece `s = u + 1/2 ∈ [0,1]` is cut at explicit points `bp r` so that every
sub-window (in either orientation) satisfies the edge-cell condition: a pole cell
`s0 ≤ a, s0 + ℓ ≤ 2a` (`a = √σ/16`), a dyadic cell `ℓ ≤ s0/4`, or the central region `|u| ≤ 1/4`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Pole-cell radius for the Mordell parameter `σ`. -/
noncomputable def edgeA (σ : ℝ) : ℝ := Real.sqrt σ / 16

theorem edgeA_nonneg (σ : ℝ) : 0 ≤ edgeA σ := by unfold edgeA; positivity

/-- Cell condition in the pole distance `s0` and the window length `ℓ`. -/
def CellL (σ s0 ℓ : ℝ) : Prop :=
  (s0 ≤ edgeA σ ∧ s0 + ℓ ≤ 2 * edgeA σ) ∨ (edgeA σ < s0 ∧ ℓ ≤ s0 / 4)

/-- A window starting at `u` (`|u| ≤ 1/2`) of length `ℓ` lies in the central region or in an edge cell. -/
def EdgeCellL (σ u ℓ : ℝ) : Prop :=
  |u| ≤ 1 / 4 ∨ (u < 0 ∧ CellL σ (u + 1 / 2) ℓ) ∨ (0 < u ∧ CellL σ (-u + 1 / 2) ℓ)

theorem EdgeCellL_neg (σ u ℓ : ℝ) : EdgeCellL σ (-u) ℓ ↔ EdgeCellL σ u ℓ := by
  unfold EdgeCellL
  rw [abs_neg, neg_neg, neg_lt_zero, Left.neg_pos_iff]
  tauto

theorem EdgeCellL_zero (σ u : ℝ) (hu : |u| ≤ 1 / 2) : EdgeCellL σ u 0 := by
  have ha := edgeA_nonneg σ
  rw [abs_le] at hu
  by_cases h : |u| ≤ 1 / 4
  · exact Or.inl h
  · rw [not_le] at h
    rcases lt_trichotomy u 0 with h0 | h0 | h0
    · refine Or.inr (Or.inl ⟨h0, ?_⟩)
      by_cases hs : u + 1 / 2 ≤ edgeA σ
      · exact Or.inl ⟨hs, by linarith⟩
      · exact Or.inr ⟨not_le.1 hs, by linarith⟩
    · subst h0; simp at h; linarith
    · refine Or.inr (Or.inr ⟨h0, ?_⟩)
      by_cases hs : -u + 1 / 2 ≤ edgeA σ
      · exact Or.inl ⟨hs, by linarith⟩
      · exact Or.inr ⟨not_le.1 hs, by linarith⟩

theorem edgeCellL_of_cellL (σ s ℓ : ℝ) (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2) (h : CellL σ s ℓ) :
    EdgeCellL σ (s - 1 / 2) ℓ := by
  by_cases hc : 1 / 4 ≤ s
  · left; rw [abs_le]; constructor <;> linarith
  · right; left
    refine ⟨by linarith, ?_⟩
    rwa [show s - 1 / 2 + 1 / 2 = s by ring]

/-- Left-half window `[L, H]`: either the pole window `[0, H]` with `H ≤ a`, or dyadic. -/
def GoodWinL (σ L H : ℝ) : Prop :=
  L ≤ H ∧ H ≤ 1 / 2 ∧ H - L ≤ 1 / 20 ∧ ((L = 0 ∧ H ≤ edgeA σ) ∨ (0 < L ∧ H - L ≤ L / 4))

theorem cellL_of_win (σ L H s ℓ : ℝ) (hw : GoodWinL σ L H) (hLs : L ≤ s) (hsH : s ≤ H)
    (hℓ0 : 0 ≤ ℓ) (hℓ : ℓ ≤ H - L) (hcase : s + ℓ ≤ H ∨ ℓ ≤ s) : CellL σ s ℓ := by
  have ha := edgeA_nonneg σ
  obtain ⟨hLH, _, _, hw⟩ := hw
  rcases hw with ⟨hL0, hHa⟩ | ⟨hL0, hd⟩
  · left
    refine ⟨by linarith, ?_⟩
    rcases hcase with h | h <;> linarith
  · by_cases hsa : s ≤ edgeA σ
    · left
      refine ⟨hsa, ?_⟩
      rcases hcase with h | h
      · linarith
      · linarith
    · right
      refine ⟨not_le.1 hsa, ?_⟩
      linarith

/-- Both orientations of a sub-window of a good left window satisfy the edge-cell condition. -/
theorem edgeCell_of_win (σ L H s1 s2 : ℝ) (hw : GoodWinL σ L H) (h1 : L ≤ s1) (h12 : s1 ≤ s2)
    (h2 : s2 ≤ H) :
    EdgeCellL σ (s1 - 1 / 2) (s2 - s1) ∧ EdgeCellL σ (s2 - 1 / 2) (s2 - s1) := by
  have hL0 : 0 ≤ L := by
    rcases hw.2.2.2 with ⟨h, _⟩ | ⟨h, _⟩ <;> linarith
  have hH := hw.2.1
  constructor
  · exact edgeCellL_of_cellL σ _ _ (by linarith) (by linarith)
      (cellL_of_win σ L H s1 (s2 - s1) hw h1 (by linarith) (by linarith) (by linarith)
        (Or.inl (by linarith)))
  · exact edgeCellL_of_cellL σ _ _ (by linarith) (by linarith)
      (cellL_of_win σ L H s2 (s2 - s1) hw (by linarith) h2 (by linarith) (by linarith)
        (Or.inr (by linarith)))

/-- Window cuts of one branch piece `[0,1]` (pole distance `s`). -/
structure Cuts (σ : ℝ) where
  W : ℕ
  hW : 0 < W
  bp : ℕ → ℝ
  bp0 : bp 0 = 0
  bpW : bp W = 1
  mono : ∀ r, r < W → bp r ≤ bp (r + 1)
  cell : 0 < σ → ∀ r, r < W → ∀ s1 s2 : ℝ, bp r ≤ s1 → s1 ≤ s2 → s2 ≤ bp (r + 1) →
    s2 - s1 ≤ 1 / 20 ∧ EdgeCellL σ (s1 - 1 / 2) (s2 - s1) ∧ EdgeCellL σ (s2 - 1 / 2) (s2 - s1)

/-- Mirrored breakpoints from a left half. -/
noncomputable def halfBp (M : ℕ) (S : ℕ → ℝ) (r : ℕ) : ℝ :=
  if r ≤ M then S r else 1 - S (2 * M - r)

theorem halfBp_left (M : ℕ) (S : ℕ → ℝ) (r : ℕ) (h : r ≤ M) : halfBp M S r = S r := by
  simp [halfBp, h]

theorem halfBp_right (M : ℕ) (S : ℕ → ℝ) (hSM : S M = 1 / 2) (r : ℕ) (h : M ≤ r) :
    halfBp M S r = 1 - S (2 * M - r) := by
  by_cases h' : r ≤ M
  · have : r = M := le_antisymm h' h
    subst this
    rw [halfBp_left _ _ _ le_rfl, show 2 * r - r = r by omega, hSM]; norm_num
  · simp [halfBp, h']

/-- Build `Cuts` from a good left half `S 0 = 0 < … ≤ S M = 1/2` (mirrored on the right). -/
noncomputable def cutsOfHalf (σ : ℝ) (M : ℕ) (hM : 0 < M) (S : ℕ → ℝ) (hS0 : S 0 = 0)
    (hSM : S M = 1 / 2) (hwin : ∀ i, i < M → GoodWinL σ (S i) (S (i + 1))) : Cuts σ where
  W := 2 * M
  hW := by omega
  bp := halfBp M S
  bp0 := by rw [halfBp_left _ _ _ (Nat.zero_le _), hS0]
  bpW := by
    rw [halfBp_right M S hSM _ (by omega), show 2 * M - 2 * M = 0 by omega, hS0]; ring
  mono := by
    intro r hr
    by_cases h1 : r + 1 ≤ M
    · rw [halfBp_left _ _ _ (by omega), halfBp_left _ _ _ h1]
      exact (hwin r (by omega)).1
    · have hrM : M ≤ r := by omega
      rw [halfBp_right M S hSM _ hrM, halfBp_right M S hSM _ (by omega),
        show 2 * M - r = (2 * M - (r + 1)) + 1 by omega]
      have := (hwin (2 * M - (r + 1)) (by omega)).1
      linarith
  cell := by
    intro _ r hr s1 s2 hb1 h12 hb2
    by_cases h1 : r + 1 ≤ M
    · rw [halfBp_left _ _ _ (by omega)] at hb1
      rw [halfBp_left _ _ _ h1] at hb2
      have hw := hwin r (by omega)
      exact ⟨by linarith [hw.2.2.1], edgeCell_of_win σ _ _ s1 s2 hw hb1 h12 hb2⟩
    · have hrM : M ≤ r := by omega
      rw [halfBp_right M S hSM _ hrM, show 2 * M - r = (2 * M - (r + 1)) + 1 by omega] at hb1
      rw [halfBp_right M S hSM _ (by omega)] at hb2
      have hw := hwin (2 * M - (r + 1)) (by omega)
      have hmem := edgeCell_of_win σ _ _ (1 - s2) (1 - s1) hw (by linarith) (by linarith)
        (by linarith)
      refine ⟨by linarith [hw.2.2.1], ?_, ?_⟩
      · have := hmem.2
        rw [← EdgeCellL_neg] at this
        rw [show -(1 - s1 - 1 / 2) = s1 - 1 / 2 by ring,
          show 1 - s1 - (1 - s2) = s2 - s1 by ring] at this
        exact this
      · have := hmem.1
        rw [← EdgeCellL_neg] at this
        rw [show -(1 - s2 - 1 / 2) = s2 - 1 / 2 by ring,
          show 1 - s1 - (1 - s2) = s2 - s1 by ring] at this
        exact this

theorem le_pow_ceil_logb' (x : ℝ) (hx : 0 < x) : x ≤ (5 / 4 : ℝ) ^ ⌈Real.logb (5 / 4) x⌉₊ := by
  have h54 : (1 : ℝ) < 5 / 4 := by norm_num
  calc x = (5 / 4 : ℝ) ^ Real.logb (5 / 4) x := (Real.rpow_logb (by norm_num) (by norm_num) hx).symm
    _ ≤ (5 / 4 : ℝ) ^ (⌈Real.logb (5 / 4) x⌉₊ : ℝ) :=
        Real.rpow_le_rpow_of_exponent_le h54.le (Nat.le_ceil _)
    _ = _ := Real.rpow_natCast _ _

/-- Greedy step from the pole distance `s`: the pole window first, then dyadic steps capped at `1/20`. -/
noncomputable def edgeStep (σ s : ℝ) : ℝ :=
  if s = 0 then min (edgeA σ) (1 / 20) else min (s / 4) (1 / 20)

/-- Greedy left-half breakpoints `0 = S 0 < S 1 = min a (1/20) < …` truncated at `1/2`. -/
noncomputable def edgeS (σ : ℝ) : ℕ → ℝ
  | 0 => 0
  | i + 1 => min (1 / 2) (edgeS σ i + edgeStep σ (edgeS σ i))

theorem edgeStep_nonneg (σ s : ℝ) (hs : 0 ≤ s) : 0 ≤ edgeStep σ s := by
  have := edgeA_nonneg σ
  unfold edgeStep; split_ifs <;> apply le_min <;> first | positivity | norm_num | linarith

theorem edgeS_nonneg (σ : ℝ) : ∀ i, 0 ≤ edgeS σ i
  | 0 => le_rfl
  | i + 1 => by
      have := edgeS_nonneg σ i
      have := edgeStep_nonneg σ _ this
      exact le_min (by norm_num) (by linarith)

theorem edgeS_le_half (σ : ℝ) : ∀ i, edgeS σ i ≤ 1 / 2
  | 0 => by simp [edgeS]
  | i + 1 => min_le_left _ _

theorem edgeS_mono (σ : ℝ) (i : ℕ) : edgeS σ i ≤ edgeS σ (i + 1) := by
  have h0 := edgeS_nonneg σ i
  have := edgeStep_nonneg σ _ h0
  exact le_min (edgeS_le_half σ i) (by linarith)

theorem edgeS_win (σ : ℝ) (i : ℕ) : GoodWinL σ (edgeS σ i) (edgeS σ (i + 1)) := by
  have h0 := edgeS_nonneg σ i
  have hst := edgeStep_nonneg σ _ h0
  have hle : edgeS σ (i + 1) ≤ edgeS σ i + edgeStep σ (edgeS σ i) := min_le_right _ _
  refine ⟨edgeS_mono σ i, edgeS_le_half σ _, ?_, ?_⟩
  · have : edgeStep σ (edgeS σ i) ≤ 1 / 20 := by
      unfold edgeStep; split_ifs <;> exact min_le_right _ _
    linarith
  · by_cases hz : edgeS σ i = 0
    · left
      refine ⟨hz, ?_⟩
      have : edgeStep σ (edgeS σ i) ≤ edgeA σ := by
        unfold edgeStep; simp only [hz, if_true]; exact min_le_left _ _
      linarith [show edgeS σ (i + 1) ≤ 0 + edgeStep σ 0 by rw [← hz]; exact hle]
    · right
      have hpos : 0 < edgeS σ i := lt_of_le_of_ne h0 (Ne.symm hz)
      refine ⟨hpos, ?_⟩
      have : edgeStep σ (edgeS σ i) ≤ edgeS σ i / 4 := by
        unfold edgeStep; simp only [hz, if_false]; exact min_le_left _ _
      linarith

theorem edgeS_grow1 (σ : ℝ) (hσ : 0 < σ) :
    ∀ i : ℕ, min (1 / 5) (min (edgeA σ) (1 / 20) * (5 / 4 : ℝ) ^ i) ≤ edgeS σ (i + 1) := by
  have ha : 0 < edgeA σ := by unfold edgeA; have := Real.sqrt_pos.2 hσ; positivity
  have ha' : 0 < min (edgeA σ) (1 / 20) := lt_min ha (by norm_num)
  intro i
  induction i with
  | zero =>
    have : edgeS σ 1 = min (edgeA σ) (1 / 20) := by
      show min (1 / 2) (0 + edgeStep σ 0) = _
      unfold edgeStep
      simp only [if_true, zero_add]
      exact min_eq_right (le_trans (min_le_right _ _) (by norm_num))
    rw [this]; simp only [pow_zero, mul_one]; exact min_le_right _ _
  | succ i ih =>
    by_cases h5 : 1 / 5 ≤ edgeS σ (i + 1)
    · have := edgeS_mono σ (i + 1)
      exact (min_le_left _ _).trans (h5.trans this)
    · rw [not_le] at h5
      have hx : min (edgeA σ) (1 / 20) * (5 / 4 : ℝ) ^ i ≤ edgeS σ (i + 1) := by
        rcases min_le_iff.1 ih |>.symm with h | h
        · exact h
        · linarith
      have hxpos : 0 < min (edgeA σ) (1 / 20) * (5 / 4 : ℝ) ^ i := by positivity
      have hne : edgeS σ (i + 1) ≠ 0 := by linarith
      have hst : edgeStep σ (edgeS σ (i + 1)) = edgeS σ (i + 1) / 4 := by
        unfold edgeStep; simp only [hne, if_false]
        exact min_eq_left (by linarith)
      have : edgeS σ (i + 2) = min (1 / 2) (edgeS σ (i + 1) + edgeS σ (i + 1) / 4) := by
        show min (1 / 2) (edgeS σ (i + 1) + edgeStep σ (edgeS σ (i + 1))) = _
        rw [hst]
      rw [this]
      refine le_min ?_ ?_
      · refine (min_le_left _ _).trans (by norm_num)
      · refine (min_le_right _ _).trans ?_
        rw [pow_succ]
        nlinarith

theorem edgeS_grow2 (σ : ℝ) (i : ℕ) (h : 1 / 5 ≤ edgeS σ i) :
    ∀ j : ℕ, min (1 / 2) (1 / 5 + (j : ℝ) / 20) ≤ edgeS σ (i + j) := by
  intro j
  induction j with
  | zero =>
    have : min (1 / 2 : ℝ) (1 / 5 + ((0 : ℕ) : ℝ) / 20) = 1 / 5 := by norm_num
    rw [Nat.add_zero, this]; exact h
  | succ j ih =>
    have hij : 1 / 5 ≤ edgeS σ (i + j) := by
      refine le_trans ?_ ih
      refine le_min (by norm_num) ?_
      have : (0 : ℝ) ≤ j / 20 := by positivity
      linarith
    have hne : edgeS σ (i + j) ≠ 0 := by linarith
    have hst : edgeStep σ (edgeS σ (i + j)) = 1 / 20 := by
      unfold edgeStep; simp only [hne, if_false]
      exact min_eq_right (by linarith)
    have e : edgeS σ (i + (j + 1)) = min (1 / 2) (edgeS σ (i + j) + 1 / 20) := by
      show min (1 / 2) (edgeS σ (i + j) + edgeStep σ (edgeS σ (i + j))) = _
      rw [hst]
    rw [e]
    push_cast
    refine le_min (min_le_left _ _) ?_
    have := (min_le_right (1 / 2 : ℝ) (1 / 5 + (j : ℝ) / 20))
    by_cases hm : (1 / 2 : ℝ) ≤ 1 / 5 + (j : ℝ) / 20
    · rw [min_eq_left hm] at ih
      exact (min_le_left _ _).trans (by linarith)
    · rw [min_eq_right (not_le.1 hm).le] at ih
      refine (min_le_right _ _).trans ?_
      linarith

/-- Window cuts exist for every `σ > 0`, with `O(log (1/a))` windows per piece. -/
theorem exists_cuts (σ : ℝ) (hσ : 0 < σ) :
    ∃ cs : Cuts σ, cs.W ≤
      2 * (⌈Real.logb (5 / 4) (1 / (5 * min (edgeA σ) (1 / 20)))⌉₊ + 7) := by
  have ha : 0 < edgeA σ := by unfold edgeA; have := Real.sqrt_pos.2 hσ; positivity
  have ha' : 0 < min (edgeA σ) (1 / 20) := lt_min ha (by norm_num)
  set i0 := ⌈Real.logb (5 / 4) (1 / (5 * min (edgeA σ) (1 / 20)))⌉₊ with hi0
  have hge : 1 / 5 ≤ min (edgeA σ) (1 / 20) * (5 / 4 : ℝ) ^ i0 := by
    have h := le_pow_ceil_logb' (1 / (5 * min (edgeA σ) (1 / 20))) (by positivity)
    rw [← hi0] at h
    rw [div_le_iff₀ (by positivity)] at h
    linarith
  have hS1 : 1 / 5 ≤ edgeS σ (i0 + 1) := by
    have := edgeS_grow1 σ hσ i0
    rw [min_eq_left hge] at this
    exact this
  have hS : edgeS σ (i0 + 1 + 6) = 1 / 2 := by
    have := edgeS_grow2 σ (i0 + 1) hS1 6
    have h2 : min (1 / 2 : ℝ) (1 / 5 + ((6 : ℕ) : ℝ) / 20) = 1 / 2 := by
      norm_num
    rw [h2] at this
    exact le_antisymm (edgeS_le_half σ _) this
  refine ⟨cutsOfHalf σ (i0 + 1 + 6) (by omega) (edgeS σ) rfl hS (fun i _ => edgeS_win σ i), ?_⟩
  show 2 * (i0 + 1 + 6) ≤ _
  omega

/-- A placeholder `Cuts` (no cell content) for non-positive `σ`. -/
def Cuts.junk (σ : ℝ) (hσ : ¬ 0 < σ) : Cuts σ where
  W := 1
  hW := one_pos
  bp := fun r => (r : ℝ)
  bp0 := by simp
  bpW := by simp
  mono := fun r _ => by simp
  cell := fun h => absurd h hσ

/-- The chosen window cuts for `σ` (`Cuts.junk` when `σ ≤ 0`). -/
noncomputable def cutsAt (σ : ℝ) : Cuts σ :=
  if h : 0 < σ then Classical.choose (exists_cuts σ h) else Cuts.junk σ h

theorem cutsAt_W_le (σ : ℝ) (hσ : 0 < σ) :
    (cutsAt σ).W ≤ 2 * (⌈Real.logb (5 / 4) (1 / (5 * min (edgeA σ) (1 / 20)))⌉₊ + 7) := by
  unfold cutsAt
  rw [dif_pos hσ]
  exact Classical.choose_spec (exists_cuts σ hσ)

/-- The window cuts used for the Mordell kernel `K_τ` (parameter `σ = 2τ`). -/
noncomputable abbrev csOf (τ : ℝ) : Cuts (2 * τ) := cutsAt (2 * τ)

end ThreeTen
end DirichletDivisor
