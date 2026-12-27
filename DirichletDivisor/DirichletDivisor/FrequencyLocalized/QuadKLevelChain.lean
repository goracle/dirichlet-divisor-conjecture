module

public import DirichletDivisor.FrequencyLocalized.QuadKWindowInt

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit window partition for a Mordell-kernel term over an interval (`β > 0`)

Breakpoints at the half-integer crossings of `u₀ + βx`, clamped to `[xa, xb]`, each branch piece
subdivided into 20 equal windows (so `|β|·length ≤ 1/20`).
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Crossing point of the half-integer `n + k - 1/2` (the left edge of branch `n + k`). -/
noncomputable def ellK (u0 β : ℝ) (n0 : ℤ) (k : ℕ) : ℝ := ((n0 : ℝ) + k - 1 / 2 - u0) / β

/-- Crossing points clamped to the interval. -/
noncomputable def pClamp (u0 β xa xb : ℝ) (n0 : ℤ) (k : ℕ) : ℝ :=
  max xa (min xb (ellK u0 β n0 k))

theorem ellK_succ (u0 β : ℝ) (n0 : ℤ) (k : ℕ) (hβ : 0 < β) :
    ellK u0 β n0 (k + 1) = ellK u0 β n0 k + 1 / β := by
  unfold ellK
  push_cast
  field_simp
  ring

theorem ellK_mono (u0 β : ℝ) (n0 : ℤ) (k : ℕ) (hβ : 0 < β) :
    ellK u0 β n0 k ≤ ellK u0 β n0 (k + 1) := by
  rw [ellK_succ u0 β n0 k hβ]
  have : 0 < 1 / β := by positivity
  linarith

theorem pClamp_mono (u0 β xa xb : ℝ) (n0 : ℤ) (k : ℕ) (hβ : 0 < β) :
    pClamp u0 β xa xb n0 k ≤ pClamp u0 β xa xb n0 (k + 1) := by
  unfold pClamp
  exact max_le_max le_rfl (min_le_min le_rfl (ellK_mono u0 β n0 k hβ))

theorem pClamp_step (u0 β xa xb : ℝ) (n0 : ℤ) (k : ℕ) (hβ : 0 < β) (hxab : xa ≤ xb) :
    pClamp u0 β xa xb n0 (k + 1) - pClamp u0 β xa xb n0 k ≤ 1 / β := by
  have hs := ellK_succ u0 β n0 k hβ
  unfold pClamp
  set a := ellK u0 β n0 k
  set b := ellK u0 β n0 (k + 1)
  have hab : b = a + 1 / β := hs
  have hpos : 0 < 1 / β := by positivity
  simp only [max_def, min_def]
  split_ifs <;> linarith


theorem ellK_le_of_le (u0 β : ℝ) (n0 : ℤ) (hβ : 0 < β) {k k' : ℕ} (h : k ≤ k') :
    ellK u0 β n0 k ≤ ellK u0 β n0 k' := by
  induction h with
  | refl => exact le_rfl
  | step _ ih => exact ih.trans (ellK_mono u0 β n0 _ hβ)

/-- The refined breakpoints: the `Cuts` breakpoints of each branch piece, clamped to `[xa, xb]`. -/
noncomputable def rSub {σ : ℝ} (cs : Cuts σ) (u0 β xa xb : ℝ) (n0 : ℤ) (m : ℕ) : ℝ :=
  max xa (min xb (ellK u0 β n0 (m / cs.W) + cs.bp (m % cs.W) / β))

theorem Cuts.bp_mono {σ : ℝ} (cs : Cuts σ) : ∀ r s, r ≤ s → s ≤ cs.W → cs.bp r ≤ cs.bp s := by
  intro r s hrs
  induction s, hrs using Nat.le_induction with
  | base => intro _; exact le_rfl
  | succ s hrs ih => intro h; exact (ih (by omega)).trans (cs.mono s (by omega))

theorem Cuts.bp_nonneg {σ : ℝ} (cs : Cuts σ) (r : ℕ) (hr : r ≤ cs.W) : 0 ≤ cs.bp r := by
  have := cs.bp_mono 0 r (Nat.zero_le _) hr
  rwa [cs.bp0] at this

theorem Cuts.bp_le_one {σ : ℝ} (cs : Cuts σ) (r : ℕ) (hr : r ≤ cs.W) : cs.bp r ≤ 1 := by
  have := cs.bp_mono r cs.W hr le_rfl
  rwa [cs.bpW] at this

theorem div_mod_succ (W m : ℕ) (hW : 0 < W) :
    (m % W + 1 < W ∧ (m + 1) / W = m / W ∧ (m + 1) % W = m % W + 1) ∨
    (m % W + 1 = W ∧ (m + 1) / W = m / W + 1 ∧ (m + 1) % W = 0) := by
  have hr := Nat.mod_lt m hW
  have hm : m + 1 = W * (m / W) + (m % W + 1) := by
    have := Nat.div_add_mod m W
    omega
  have h1 : (m + 1) / W = m / W + (m % W + 1) / W := by
    rw [hm, Nat.mul_add_div hW]
  have h2 : (m + 1) % W = (m % W + 1) % W := by
    rw [hm, Nat.mul_add_mod]
  by_cases hc : m % W + 1 < W
  · left
    refine ⟨hc, ?_, ?_⟩
    · rw [h1, Nat.div_eq_of_lt hc]; rfl
    · rw [h2, Nat.mod_eq_of_lt hc]
  · right
    have he : m % W + 1 = W := by omega
    refine ⟨he, ?_, ?_⟩
    · rw [h1, he, Nat.div_self hW]
    · rw [h2, he, Nat.mod_self]

/-- Raw (unclamped) breakpoint formula for index `m + 1`. -/
theorem raw_succ {σ : ℝ} (cs : Cuts σ) (u0 β : ℝ) (n0 : ℤ) (m : ℕ) (hβ : 0 < β) :
    ellK u0 β n0 ((m + 1) / cs.W) + cs.bp ((m + 1) % cs.W) / β =
      ellK u0 β n0 (m / cs.W) + cs.bp (m % cs.W + 1) / β := by
  rcases div_mod_succ cs.W m cs.hW with ⟨_, h1, h2⟩ | ⟨h0, h1, h2⟩
  · rw [h1, h2]
  · rw [h1, h2, ellK_succ u0 β n0 _ hβ, cs.bp0, h0, cs.bpW]
    simp

theorem raw_mono {σ : ℝ} (cs : Cuts σ) (u0 β : ℝ) (n0 : ℤ) (m : ℕ) (hβ : 0 < β) :
    ellK u0 β n0 (m / cs.W) + cs.bp (m % cs.W) / β ≤
      ellK u0 β n0 ((m + 1) / cs.W) + cs.bp ((m + 1) % cs.W) / β := by
  rw [raw_succ cs u0 β n0 m hβ]
  have hr := Nat.mod_lt m cs.hW
  have := cs.mono (m % cs.W) hr
  have := div_le_div_of_nonneg_right this hβ.le
  linarith

theorem rSub_mono {σ : ℝ} (cs : Cuts σ) (u0 β xa xb : ℝ) (n0 : ℤ) (m : ℕ) (hβ : 0 < β) :
    rSub cs u0 β xa xb n0 m ≤ rSub cs u0 β xa xb n0 (m + 1) := by
  unfold rSub
  exact max_le_max le_rfl (min_le_min le_rfl (raw_mono cs u0 β n0 m hβ))

theorem rSub_mem {σ : ℝ} (cs : Cuts σ) (u0 β xa xb : ℝ) (n0 : ℤ) (m : ℕ) (hx : xa ≤ xb) :
    xa ≤ rSub cs u0 β xa xb n0 m ∧ rSub cs u0 β xa xb n0 m ≤ xb := by
  unfold rSub
  exact ⟨le_max_left _ _, max_le hx (min_le_left _ _)⟩

theorem rSub_zero {σ : ℝ} (cs : Cuts σ) (u0 β xa xb : ℝ) (n0 : ℤ) (hℓ0 : ellK u0 β n0 0 ≤ xa)
    (hxab : xa ≤ xb) : rSub cs u0 β xa xb n0 0 = xa := by
  unfold rSub
  rw [Nat.zero_div, Nat.zero_mod, cs.bp0, zero_div, add_zero]
  exact max_eq_left (le_trans (min_le_right _ _) hℓ0)

theorem rSub_last {σ : ℝ} (cs : Cuts σ) (u0 β xa xb : ℝ) (n0 : ℤ) (N : ℕ)
    (hN : xb ≤ ellK u0 β n0 N) (hxab : xa ≤ xb) : rSub cs u0 β xa xb n0 (cs.W * N) = xb := by
  unfold rSub
  rw [Nat.mul_div_cancel_left _ cs.hW, Nat.mul_mod_right, cs.bp0, zero_div, add_zero,
    min_eq_left hN]
  exact max_eq_right hxab

theorem rSub_zero_eq {σ : ℝ} (cs : Cuts σ) (u0 β xa xb : ℝ) (n0 : ℤ) :
    rSub cs u0 β xa xb n0 0 = pClamp u0 β xa xb n0 0 := by
  unfold rSub pClamp
  rw [Nat.zero_div, Nat.zero_mod, cs.bp0, zero_div, add_zero]

theorem rSub_last_eq {σ : ℝ} (cs : Cuts σ) (u0 β xa xb : ℝ) (n0 : ℤ) (N : ℕ) :
    rSub cs u0 β xa xb n0 (cs.W * N) = pClamp u0 β xa xb n0 N := by
  unfold rSub pClamp
  rw [Nat.mul_div_cancel_left _ cs.hW, Nat.mul_mod_right, cs.bp0, zero_div, add_zero]

/-- One refined window: ordered, short, inside one branch, and edge-cell in both orientations. -/
theorem rSub_window {σ : ℝ} (cs : Cuts σ) (hσ : 0 < σ) (u0 β xa xb : ℝ) (n0 : ℤ) (N m : ℕ) (hβ : 0 < β)
    (hxab : xa ≤ xb) (hℓ0 : ellK u0 β n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u0 β n0 1)
    (hℓN1 : ellK u0 β n0 (N - 1) ≤ xb) (hm : m < cs.W * N) :
    β * (rSub cs u0 β xa xb n0 (m + 1) - rSub cs u0 β xa xb n0 m) ≤ 1 / 20 ∧
    (∀ x : ℝ, rSub cs u0 β xa xb n0 m ≤ x → x ≤ rSub cs u0 β xa xb n0 (m + 1) →
      ellK u0 β n0 (m / cs.W) ≤ x ∧ x ≤ ellK u0 β n0 (m / cs.W) + 1 / β) ∧
    EdgeCellL σ (β * (rSub cs u0 β xa xb n0 m - ellK u0 β n0 (m / cs.W)) - 1 / 2)
      (β * (rSub cs u0 β xa xb n0 (m + 1) - rSub cs u0 β xa xb n0 m)) ∧
    EdgeCellL σ (β * (rSub cs u0 β xa xb n0 (m + 1) - ellK u0 β n0 (m / cs.W)) - 1 / 2)
      (β * (rSub cs u0 β xa xb n0 (m + 1) - rSub cs u0 β xa xb n0 m)) := by
  set k := m / cs.W with hk
  set r := m % cs.W with hr
  set E := ellK u0 β n0 k with hE
  have hkN : k < N := by
    rw [hk, Nat.div_lt_iff_lt_mul cs.hW]; rw [mul_comm]; exact hm
  have hrW : r < cs.W := Nat.mod_lt _ cs.hW
  have hbr0 := cs.bp_nonneg r hrW.le
  have hbr1 := cs.bp_le_one (r + 1) (by omega)
  have hbr2 := cs.bp_nonneg (r + 1) (by omega)
  have hE1 : ellK u0 β n0 (k + 1) = E + 1 / β := ellK_succ u0 β n0 k hβ
  have hQ := raw_succ cs u0 β n0 m hβ
  have hmono := rSub_mono cs u0 β xa xb n0 m hβ
  have hdiv0 : 0 ≤ cs.bp r / β := div_nonneg hbr0 hβ.le
  have hdiv1 : cs.bp (r + 1) / β ≤ 1 / β := div_le_div_of_nonneg_right hbr1 hβ.le
  set P := E + cs.bp r / β with hP
  set Q := E + cs.bp (r + 1) / β with hQdef
  have ha : rSub cs u0 β xa xb n0 m = max xa (min xb P) := rfl
  have hb : rSub cs u0 β xa xb n0 (m + 1) = max xa (min xb Q) := by
    unfold rSub; rw [hQ]
  -- branch
  have hlow : E ≤ rSub cs u0 β xa xb n0 m := by
    rw [ha]
    rcases Nat.eq_zero_or_pos k with h0 | hpos
    · have : E = ellK u0 β n0 0 := by rw [hE, h0]
      rw [this]; exact hℓ0.trans (le_max_left _ _)
    · have hEx : E ≤ xb := (ellK_le_of_le u0 β n0 hβ (Nat.le_pred_of_lt hkN)).trans hℓN1
      exact (le_min hEx (by linarith)).trans (le_max_right _ _)
  have hup : rSub cs u0 β xa xb n0 (m + 1) ≤ E + 1 / β := by
    rw [hb]
    refine max_le ?_ ((min_le_right _ _).trans (by linarith))
    calc xa ≤ ellK u0 β n0 1 := hℓ1
      _ ≤ ellK u0 β n0 (k + 1) := ellK_le_of_le u0 β n0 hβ (Nat.le_add_left 1 k)
      _ = E + 1 / β := hE1
  have hbranch : ∀ x : ℝ, rSub cs u0 β xa xb n0 m ≤ x → x ≤ rSub cs u0 β xa xb n0 (m + 1) →
      E ≤ x ∧ x ≤ E + 1 / β := fun x h1 h2 => ⟨hlow.trans h1, h2.trans hup⟩
  have hE0 : ∀ x : ℝ, E ≤ x → x ≤ E + 1 / β → 0 ≤ β * (x - E) - 1 / 2 + 1 / 2 ∧
      β * (x - E) - 1 / 2 ≤ 1 / 2 := by
    intro x h1 h2
    have h3 : 0 ≤ β * (x - E) := mul_nonneg hβ.le (by linarith)
    have h4 : β * (x - E) ≤ 1 := by
      calc β * (x - E) ≤ β * (1 / β) := mul_le_mul_of_nonneg_left (by linarith) hβ.le
        _ = 1 := by field_simp
    exact ⟨by linarith, by linarith⟩
  by_cases hab : rSub cs u0 β xa xb n0 m = rSub cs u0 β xa xb n0 (m + 1)
  · have hz : rSub cs u0 β xa xb n0 (m + 1) - rSub cs u0 β xa xb n0 m = 0 := by rw [← hab]; ring
    have hbd := hbranch _ le_rfl hab.le
    have hbd' := hE0 _ hbd.1 hbd.2
    refine ⟨by rw [hz]; norm_num, hbranch, ?_, ?_⟩
    · rw [hz, mul_zero]
      exact EdgeCellL_zero σ _ (by rw [abs_le]; constructor <;> linarith [hbd'.1, hbd'.2])
    · rw [hz, mul_zero, ← hab]
      exact EdgeCellL_zero σ _ (by rw [abs_le]; constructor <;> linarith [hbd'.1, hbd'.2])
  · have hlt := lt_of_le_of_ne hmono hab
    have hamem := rSub_mem cs u0 β xa xb n0 m hxab
    have hbmem := rSub_mem cs u0 β xa xb n0 (m + 1) hxab
    have h1 : P ≤ rSub cs u0 β xa xb n0 m := by
      have hamin : min xb P ≤ rSub cs u0 β xa xb n0 m := by rw [ha]; exact le_max_right _ _
      rcases le_total P xb with h | h
      · rw [min_eq_right h] at hamin; exact hamin
      · rw [min_eq_left h] at hamin
        exfalso; linarith [hamem.2, hbmem.2]
    have h2 : rSub cs u0 β xa xb n0 (m + 1) ≤ Q := by
      rcases le_total xa (min xb Q) with h | h
      · rw [hb, max_eq_right h]; exact min_le_right _ _
      · have : rSub cs u0 β xa xb n0 (m + 1) = xa := by rw [hb, max_eq_left h]
        exfalso; linarith [hamem.1, hlt]
    have hs1 : cs.bp r ≤ β * (rSub cs u0 β xa xb n0 m - E) := by
      have : cs.bp r / β ≤ rSub cs u0 β xa xb n0 m - E := by linarith
      rwa [div_le_iff₀ hβ, mul_comm] at this
    have hs2 : β * (rSub cs u0 β xa xb n0 (m + 1) - E) ≤ cs.bp (r + 1) := by
      have : rSub cs u0 β xa xb n0 (m + 1) - E ≤ cs.bp (r + 1) / β := by linarith
      rwa [le_div_iff₀ hβ, mul_comm] at this
    have hs12 : β * (rSub cs u0 β xa xb n0 m - E) ≤ β * (rSub cs u0 β xa xb n0 (m + 1) - E) :=
      mul_le_mul_of_nonneg_left (by linarith) hβ.le
    obtain ⟨hlen, hc1, hc2⟩ := cs.cell hσ r hrW _ _ hs1 hs12 hs2
    have hl : β * (rSub cs u0 β xa xb n0 (m + 1) - E) - β * (rSub cs u0 β xa xb n0 m - E) =
        β * (rSub cs u0 β xa xb n0 (m + 1) - rSub cs u0 β xa xb n0 m) := by ring
    rw [hl] at hlen hc1 hc2
    exact ⟨hlen, hbranch, hc1, hc2⟩

/-- Branch condition on one refined window. -/
theorem rSub_branch {σ : ℝ} (cs : Cuts σ) (hσ : 0 < σ) (u0 β xa xb : ℝ) (n0 : ℤ) (N m : ℕ) (hβ : 0 < β)
    (hxab : xa ≤ xb) (hℓ0 : ellK u0 β n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u0 β n0 1)
    (hℓN1 : ellK u0 β n0 (N - 1) ≤ xb) (hm : m < cs.W * N) (x : ℝ)
    (hx1 : rSub cs u0 β xa xb n0 m ≤ x) (hx2 : x ≤ rSub cs u0 β xa xb n0 (m + 1)) :
    |u0 + β * x - ((n0 + ((m / cs.W : ℕ) : ℤ) : ℤ) : ℝ)| ≤ 1 / 2 := by
  obtain ⟨_, hbr, _, _⟩ := rSub_window cs hσ u0 β xa xb n0 N m hβ hxab hℓ0 hℓ1 hℓN1 hm
  obtain ⟨hl, hr⟩ := hbr x hx1 hx2
  unfold ellK at hl hr
  rw [div_le_iff₀ hβ] at hl
  have hr' : x * β ≤ (n0 : ℝ) + (m / cs.W : ℕ) - 1 / 2 - u0 + 1 := by
    have h : x ≤ ((n0 : ℝ) + (m / cs.W : ℕ) - 1 / 2 - u0 + 1) / β := by
      have e : ((n0 : ℝ) + (m / cs.W : ℕ) - 1 / 2 - u0 + 1) / β =
          ((n0 : ℝ) + (m / cs.W : ℕ) - 1 / 2 - u0) / β + 1 / β := by ring
      rw [e]; exact hr
    rwa [le_div_iff₀ hβ] at h
  rw [Int.cast_add, Int.cast_natCast, abs_le]
  constructor <;> nlinarith

theorem beta_ellK (u0 β : ℝ) (n0 : ℤ) (k : ℕ) (hβ : 0 < β) :
    β * ellK u0 β n0 k = (n0 : ℝ) + k - 1 / 2 - u0 := by
  unfold ellK; field_simp

theorem edgeCell_int (σ : ℝ) (n : ℤ) (u0 β x w : ℝ) (hβ : 0 < β)
    (h : EdgeCellL σ (u0 + β * x - n) (β * w)) :
    EdgeCell σ ((intU n u0 + intB n β * x) - (n.natAbs : ℕ)) (intB n β) w ∧
    EdgeCell σ ((intU n u0 + intB n β * x) - (n.natAbs : ℕ)) (-(intB n β)) w := by
  unfold EdgeCell
  have hb : |intB n β| = β := by unfold intB; split_ifs <;> simp [abs_of_pos hβ]
  have hb' : |-(intB n β)| = β := by rw [abs_neg]; exact hb
  rw [hb, hb']
  unfold intU intB
  split_ifs with hn
  · have : (n.natAbs : ℝ) = (n : ℝ) := by
      rw [Nat.cast_natAbs, Int.cast_abs]; exact abs_of_nonneg (by exact_mod_cast hn)
    rw [this]; exact ⟨h, h⟩
  · have : (n.natAbs : ℝ) = -(n : ℝ) := by
      rw [Nat.cast_natAbs, Int.cast_abs]; exact abs_of_nonpos (by exact_mod_cast (not_le.1 hn).le)
    rw [this]
    have e : -u0 + -β * x - -(n : ℝ) = -(u0 + β * x - n) := by ring
    rw [e, EdgeCellL_neg]; exact ⟨h, h⟩

/-- All per-window hypotheses of the refined chain, for the integer-branch windows. -/
theorem rSub_level_hyps {σ : ℝ} (cs : Cuts σ) (hσ : 0 < σ) (u0 β xa xb : ℝ) (n0 : ℤ) (N : ℕ) (hβ : 0 < β)
    (hxab : xa ≤ xb) (hℓ0 : ellK u0 β n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u0 β n0 1)
    (hℓN1 : ellK u0 β n0 (N - 1) ≤ xb) :
    (∀ i ∈ range (cs.W * N), rSub cs u0 β xa xb n0 i ≤ rSub cs u0 β xa xb n0 (i + 1)) ∧
    (∀ i ∈ range (cs.W * N),
      |β| * (rSub cs u0 β xa xb n0 (i + 1) - rSub cs u0 β xa xb n0 i) ≤ 1 / 20) ∧
    (∀ i ∈ range (cs.W * N), ∀ x : ℝ, rSub cs u0 β xa xb n0 i ≤ x →
      x ≤ rSub cs u0 β xa xb n0 (i + 1) →
      |u0 + β * x - ((n0 + ((i / cs.W : ℕ) : ℤ) : ℤ) : ℝ)| ≤ 1 / 2) ∧
    (∀ i ∈ range (cs.W * N), EdgeCell σ ((intU (n0 + ((i / cs.W : ℕ) : ℤ)) u0 +
        intB (n0 + ((i / cs.W : ℕ) : ℤ)) β * rSub cs u0 β xa xb n0 i) -
        ((n0 + ((i / cs.W : ℕ) : ℤ)).natAbs : ℕ)) (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β)
        (rSub cs u0 β xa xb n0 (i + 1) - rSub cs u0 β xa xb n0 i)) ∧
    (∀ i ∈ range (cs.W * N), EdgeCell σ ((intU (n0 + ((i / cs.W : ℕ) : ℤ)) u0 +
        intB (n0 + ((i / cs.W : ℕ) : ℤ)) β * rSub cs u0 β xa xb n0 (i + 1)) -
        ((n0 + ((i / cs.W : ℕ) : ℤ)).natAbs : ℕ)) (-(intB (n0 + ((i / cs.W : ℕ) : ℤ)) β))
        (rSub cs u0 β xa xb n0 (i + 1) - rSub cs u0 β xa xb n0 i)) := by
  have hW := fun i (hi : i ∈ range (cs.W * N)) =>
    rSub_window cs hσ u0 β xa xb n0 N i hβ hxab hℓ0 hℓ1 hℓN1 (Finset.mem_range.1 hi)
  have hcnv : ∀ i (hi : i ∈ range (cs.W * N)), ∀ x : ℝ,
      EdgeCellL σ (β * (x - ellK u0 β n0 (i / cs.W)) - 1 / 2)
        (β * (rSub cs u0 β xa xb n0 (i + 1) - rSub cs u0 β xa xb n0 i)) →
      EdgeCellL σ (u0 + β * x - ((n0 + ((i / cs.W : ℕ) : ℤ) : ℤ) : ℝ))
        (β * (rSub cs u0 β xa xb n0 (i + 1) - rSub cs u0 β xa xb n0 i)) := by
    intro i hi x h
    have := beta_ellK u0 β n0 (i / cs.W) hβ
    have e : u0 + β * x - ((n0 + ((i / cs.W : ℕ) : ℤ) : ℤ) : ℝ) =
        β * (x - ellK u0 β n0 (i / cs.W)) - 1 / 2 := by
      rw [Int.cast_add, Int.cast_natCast]; nlinarith
    rw [e]; exact h
  refine ⟨fun i _ => rSub_mono cs u0 β xa xb n0 i hβ,
    fun i hi => by rw [abs_of_pos hβ]; exact (hW i hi).1,
    fun i hi x hx1 hx2 => rSub_branch cs hσ u0 β xa xb n0 N i hβ hxab hℓ0 hℓ1 hℓN1
      (Finset.mem_range.1 hi) x hx1 hx2,
    fun i hi => (edgeCell_int σ _ u0 β _ _ hβ (hcnv i hi _ (hW i hi).2.2.1)).1,
    fun i hi => (edgeCell_int σ _ u0 β _ _ hβ (hcnv i hi _ (hW i hi).2.2.2)).2⟩

theorem kterm_level_value (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (cs : Cuts (2 * τ)) (j R m : ℕ) (n0 : ℤ) (N : ℕ) (B : ℕ → ℝ) (hτ : 0 < τ) (hβ : 0 < β) (hK : 0 < K)
    (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η)
    (hℓ0 : ellK u0 β n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u0 β n0 1)
    (hℓN1 : ellK u0 β n0 (N - 1) ≤ xb) (hℓN : xb ≤ ellK u0 β n0 N)
    (hB : ∀ i ∈ range (cs.W * N), ∀ x : ℝ, rSub cs u0 β xa xb n0 i ≤ x → x ≤ rSub cs u0 β xa xb n0 (i + 1) →
      ‖∑ k ∈ range (mordellAllN (2 * τ) ((intU (n0 + ((i / cs.W : ℕ) : ℤ)) u0 +
          intB (n0 + ((i / cs.W : ℕ) : ℤ)) β * rSub cs u0 β xa xb n0 i) -
          ((n0 + ((i / cs.W : ℕ) : ℤ)).natAbs : ℕ)) δ),
        mordellKCoeff τ ((intU (n0 + ((i / cs.W : ℕ) : ℤ)) u0 +
          intB (n0 + ((i / cs.W : ℕ) : ℤ)) β * rSub cs u0 β xa xb n0 i) -
          ((n0 + ((i / cs.W : ℕ) : ℤ)).natAbs : ℕ)) (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β) δ k *
          ((x - rSub cs u0 β xa xb n0 i : ℝ) : ℂ) ^ k‖ ≤ B i) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        mordellK τ (u0 + β * x)) -
      ∑ i ∈ range (cs.W * N), kwinValAll τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u0)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub cs u0 β xa xb n0 i)
        (rSub cs u0 β xa xb n0 (i + 1)) ε εA δ η j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs‖ ≤
      ∑ i ∈ range (cs.W * N), kwinErrAll τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u0)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub cs u0 β xa xb n0 i)
        (rSub cs u0 β xa xb n0 (i + 1)) ε εA δ η (B i) j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs := by
  have h0 := rSub_zero cs u0 β xa xb n0 hℓ0 hxab
  have hN := rSub_last cs u0 β xa xb n0 N hℓN hxab
  obtain ⟨hp, hs, hseg, hcA, hcB⟩ := rSub_level_hyps cs (by linarith) u0 β xa xb n0 N hβ hxab hℓ0 hℓ1 hℓN1
  have := kterm_chain_value_int τ γ b0 b1 b2 u0 β q0 q1 q2 c K ε εA δ η j R m
    (rSub cs u0 β xa xb n0) (cs.W * N) (fun i => n0 + ((i / cs.W : ℕ) : ℤ)) B hτ hK hε hεA hδ hη
    hp hs hseg hcA hcB hB
  rw [h0, hN] at this
  exact this

end ThreeTen
end DirichletDivisor
