module

public import DirichletDivisor.FrequencyLocalized.QuadLbValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# Bounding the explicit sweep ledger: piece count and ray-moment term
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem sweepN_bound (ℓ0 σ y0 e : ℝ) (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hdir : 0 ≤ σ * (e - y0)) :
    (3 / 2 : ℝ) ^ (sweepN ℓ0 σ y0 e - 1) ≤ 1 + |σ| * |e - y0| / ℓ0 := by
  obtain ⟨h1, h2, h3⟩ := sweepN_spec ℓ0 σ y0 e hℓ hσ hdir
  have h3' : σ * (e - y0) = |σ| * |e - y0| := by rw [← abs_mul, abs_of_nonneg hdir]
  rcases h3 with h | h
  · rw [h]; simp only [Nat.sub_self, pow_zero]
    have : 0 ≤ |σ| * |e - y0| / ℓ0 := by positivity
    linarith
  · have hT := dyadicT_u ℓ0 σ y0 hσ (sweepN ℓ0 σ y0 e - 1)
    rw [hT, h3'] at h
    have : (3 / 2 : ℝ) ^ (sweepN ℓ0 σ y0 e - 1) < 1 + |σ| * |e - y0| / ℓ0 := by
      rw [← sub_lt_iff_lt_add', ← mul_lt_mul_iff_of_pos_left hℓ]
      field_simp
      linarith
    exact this.le

theorem dyadicT_abs_le (ℓ0 σ y0 e : ℝ) (n : ℕ) (hℓ : 0 < ℓ0) (hσ : σ ≠ 0)
    (hdir : 0 ≤ σ * (e - y0))
    (hprev : n = 1 ∨ σ * (dyadicT ℓ0 σ y0 (n - 1) - y0) < σ * (e - y0)) (i : ℕ) (hi : i < n) :
    |dyadicT ℓ0 σ y0 i| ≤ max |y0| |e| := by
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


noncomputable def cRho (N : ℕ) (B εo ℓ0 σ y0 e : ℝ) : ℝ :=
  ∑ k ∈ Finset.range N, (2 * Real.pi) ^ k / (k.factorial : ℝ) *
    (B * ((ℓ0 + |σ| * |e - y0|) / 2) ^ k * |e - y0| +
      (sweepN ℓ0 σ y0 e : ℝ) * ((|σ| * (1 + max |y0| |e|)) ^ k * εo))

theorem sweepRho_le (N : ℕ) (B εo ℓ0 σ y0 e ρ0 : ℝ) (ρf : ℝ → ℕ → ℝ)
    (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hdir : 0 ≤ σ * (e - y0)) (hB : 0 ≤ B) (hεo : 0 ≤ εo)
    (hρ : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, 0 ≤ ρf m0 k ∧ ρf m0 k ≤ ρ0) :
    sweepRhoErr N B εo ℓ0 σ y0 e ρf ≤ ρ0 * cRho N B εo ℓ0 σ y0 e := by
  obtain ⟨h1, hne, hprev⟩ := sweepN_spec ℓ0 σ y0 e hℓ hσ hdir
  set n := sweepN ℓ0 σ y0 e with hn
  have hρ0 : 0 ≤ ρ0 := by
    have := hρ ℓ0 hℓ 0
    exact this.1.trans this.2
  have hσp : 0 < |σ| := abs_pos.2 hσ
  have hsum := sweep_total ℓ0 σ y0 e n h1 hℓ hσ hdir hne hprev
  have hstep : ∀ i ∈ Finset.range n, ∀ k ∈ Finset.range N,
      (2 * Real.pi) ^ k / (k.factorial : ℝ) * ρf (ℓ0 * (3 / 2 : ℝ) ^ i) k *
        (B * (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ k *
          |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| +
          ∑ m ∈ Finset.range (k + 1),
            ‖((Nat.choose k m : ℕ) : ℂ) * ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖ * εo) ≤
      ρ0 * ((2 * Real.pi) ^ k / (k.factorial : ℝ) *
        (B * ((ℓ0 + |σ| * |e - y0|) / 2) ^ k *
          |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| +
          (|σ| * (1 + max |y0| |e|)) ^ k * εo)) := by
    intro i hi k _
    have hi' := Finset.mem_range.1 hi
    have hℓi : 0 < ℓ0 * (3 / 2 : ℝ) ^ i := by positivity
    have hc : 0 ≤ (2 * Real.pi) ^ k / (k.factorial : ℝ) := by positivity
    obtain ⟨hr0, hr1⟩ := hρ _ hℓi k
    have hu := sweep_u_le ℓ0 σ y0 e n hℓ hσ hdir hprev i hi'
    have hT := dyadicT_u ℓ0 σ y0 hσ i
    have h3' : σ * (e - y0) = |σ| * |e - y0| := by rw [← abs_mul, abs_of_nonneg hdir]
    have hlen : ℓ0 * (3 / 2 : ℝ) ^ i ≤ ℓ0 + |σ| * |e - y0| := by
      rw [hT, h3'] at hu; linarith
    have hhalf : ℓ0 * (3 / 2 : ℝ) ^ i / 2 ≤ (ℓ0 + |σ| * |e - y0|) / 2 := by linarith
    have hpow : (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ k ≤ ((ℓ0 + |σ| * |e - y0|) / 2) ^ k :=
      pow_le_pow_left₀ (by positivity) hhalf k
    have hco := poly_coeff_sum_le σ (dyadicT ℓ0 σ y0 i) (max |y0| |e|)
      (dyadicT_abs_le ℓ0 σ y0 e n hℓ hσ hdir hprev i hi') k
    have hΔ := abs_nonneg (sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i)
    have hin : B * (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ k *
          |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| +
          (∑ m ∈ Finset.range (k + 1),
            ‖((Nat.choose k m : ℕ) : ℂ) * ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖) * εo ≤
        B * ((ℓ0 + |σ| * |e - y0|) / 2) ^ k *
          |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| +
          (|σ| * (1 + max |y0| |e|)) ^ k * εo := by
      gcongr
    have hin0 : 0 ≤ B * (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ k *
          |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| +
          (∑ m ∈ Finset.range (k + 1),
            ‖((Nat.choose k m : ℕ) : ℂ) * ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖) * εo := by
      positivity
    rw [← Finset.sum_mul]
    calc _ ≤ (2 * Real.pi) ^ k / (k.factorial : ℝ) * ρ0 * (B * (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ k *
          |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| +
          (∑ m ∈ Finset.range (k + 1),
            ‖((Nat.choose k m : ℕ) : ℂ) * ((σ ^ k * (-(dyadicT ℓ0 σ y0 i)) ^ (k - m) : ℝ) : ℂ)‖) * εo) :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hr1 hc) hin0
      _ ≤ (2 * Real.pi) ^ k / (k.factorial : ℝ) * ρ0 * (B * ((ℓ0 + |σ| * |e - y0|) / 2) ^ k *
          |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| +
          (|σ| * (1 + max |y0| |e|)) ^ k * εo) :=
          mul_le_mul_of_nonneg_left hin (mul_nonneg hc hρ0)
      _ = _ := by ring
  unfold sweepRhoErr cRho
  rw [Finset.sum_comm, Finset.mul_sum]
  refine Finset.sum_le_sum (fun k hk => ?_)
  calc _ ≤ ∑ i ∈ Finset.range n, ρ0 * ((2 * Real.pi) ^ k / (k.factorial : ℝ) *
        (B * ((ℓ0 + |σ| * |e - y0|) / 2) ^ k *
          |sweepT ℓ0 σ y0 e n (i + 1) - sweepT ℓ0 σ y0 e n i| +
          (|σ| * (1 + max |y0| |e|)) ^ k * εo)) :=
        Finset.sum_le_sum (fun i hi => hstep i hi k hk)
    _ = _ := by
        rw [← Finset.mul_sum]
        congr 1
        rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, hsum]
        simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        ring


theorem cRho_nonneg (N : ℕ) (B εo ℓ0 σ y0 e : ℝ) (hℓ : 0 < ℓ0) (hB : 0 ≤ B) (hεo : 0 ≤ εo) :
    0 ≤ cRho N B εo ℓ0 σ y0 e := by
  unfold cRho
  refine Finset.sum_nonneg (fun k _ => ?_)
  have : 0 ≤ (ℓ0 + |σ| * |e - y0|) / 2 := by positivity
  positivity

/-- Explicit-count version of `sweep_piece_bound`. -/
theorem sweepErr_expl (B wd ℓ0 σ s y0 e Y εo g K ε1 : ℝ) (N : ℕ)
    (hB : 0 ≤ B) (hD : |e - y0| ≤ K) (hwd : 0 < wd) (hg : 0 < g) (hs : 0 < s) (hσs : |σ| = s)
    (hdir : 0 ≤ σ * (e - y0)) (hgℓ : g ≤ ℓ0) (hY0 : 0 ≤ Y) (hYK : Y ≤ K)
    (hεo0 : 0 ≤ εo) (hε1 : 0 < ε1)
    (hN : ∀ m : ℝ, 0 ≤ m → m ≤ 2 * (1 + s * K / g) → m * (B / (s * 2 ^ N)) ≤ ε1)
    (hεo : εo ≤ ε1 * (2 * Real.pi * g) /
      ((2 * (1 + s * K / g) + 1) * (∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1))) :
    sweepErr B |e - y0| wd ℓ0 s Y εo N (sweepN ℓ0 σ y0 e) ≤ B * K / wd + 2 * ε1 := by
  have hℓ : 0 < ℓ0 := hg.trans_le hgℓ
  have hσ : σ ≠ 0 := fun h => by simp [h] at hσs; linarith
  obtain ⟨h1, -, -⟩ := sweepN_spec ℓ0 σ y0 e hℓ hσ hdir
  have hb := sweepN_bound ℓ0 σ y0 e hℓ hσ hdir
  rw [hσs] at hb
  exact sweep_piece_bound B |e - y0| wd ℓ0 s Y εo g K ε1 N (sweepN ℓ0 σ y0 e) hB (abs_nonneg _) hD hwd
    hg hs hY0 hYK hεo0 hε1 hN hεo (Or.inr ⟨h1, hb, hgℓ⟩)


theorem sweepPart_le (B wd ℓ0 σ s y0 e D Y εo g K ε1 ρ0 : ℝ) (N : ℕ) (ρf : ℝ → ℕ → ℝ)
    (hB : 0 ≤ B) (hD : D = |e - y0|) (hY : Y = max |y0| |e|) (hy0 : 0 ≤ y0) (hy0K : y0 ≤ K)
    (he : 0 ≤ e) (heK : e ≤ K)
    (hwd : 0 < wd) (hg : 0 < g) (hs : 0 < s) (hσs : |σ| = s)
    (hdir : 0 ≤ σ * (e - y0)) (hgℓ : g ≤ ℓ0) (hεo0 : 0 ≤ εo) (hε1 : 0 < ε1)
    (hN : ∀ m : ℝ, 0 ≤ m → m ≤ 2 * (1 + s * K / g) → m * (B / (s * 2 ^ N)) ≤ ε1)
    (hεo : εo ≤ ε1 * (2 * Real.pi * g) /
      ((2 * (1 + s * K / g) + 1) * (∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1)))
    (hρ : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, 0 ≤ ρf m0 k ∧ ρf m0 k ≤ ρ0) :
    sweepErr B D wd ℓ0 s Y εo N (sweepN ℓ0 σ y0 e) + sweepRhoErr N B εo ℓ0 σ y0 e ρf ≤
      (B * K / wd + 2 * ε1) + ρ0 * cRho N B εo ℓ0 σ y0 e := by
  have hℓ : 0 < ℓ0 := hg.trans_le hgℓ
  have hσ : σ ≠ 0 := fun h => by simp [h] at hσs; linarith
  have hDK : |e - y0| ≤ K := by
    rw [abs_le]; constructor <;> linarith
  have hYK : max |y0| |e| ≤ K := by
    rw [abs_of_nonneg hy0, abs_of_nonneg he]; exact max_le hy0K heK
  have h1 := sweepErr_expl B wd ℓ0 σ s y0 e (max |y0| |e|) εo g K ε1 N hB hDK hwd hg hs hσs hdir hgℓ
    ((abs_nonneg _).trans (le_max_left _ _)) hYK hεo0 hε1 hN hεo
  have h2 := sweepRho_le N B εo ℓ0 σ y0 e ρ0 ρf hℓ hσ hdir hB hεo0 hρ
  rw [hD, hY]
  linarith


theorem rem_le (B K D wd : ℝ) (hB : 0 ≤ B) (hwd : 0 < wd) (hD : D ≤ K) :
    B * D * (2 / wd) ≤ 2 * (B * K / wd) := by
  have : B * D * (2 / wd) = 2 * (B * D / wd) := by ring
  rw [this]
  have : B * D / wd ≤ B * K / wd := div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hD hB) hwd.le
  linarith

theorem errA_le (N : ℕ) (α s β w w' a b B εo g K ε1 ρ0 : ℝ) (ρf : ℝ → ℕ → ℝ)
    (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w') (hB : 0 ≤ B)
    (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K)
    (hg : 0 < g) (hs : 0 < s) (hεo0 : 0 ≤ εo) (hε1 : 0 < ε1)
    (hN : ∀ m : ℝ, 0 ≤ m → m ≤ 2 * (1 + s * K / g) → m * (B / (s * 2 ^ N)) ≤ ε1)
    (hεo : εo ≤ ε1 * (2 * Real.pi * g) /
      ((2 * (1 + s * K / g) + 1) * (∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1)))
    (hρ : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, 0 ≤ ρf m0 k ∧ ρf m0 k ≤ ρ0)
    (hp : a < b → α + s * b ≤ -g) :
    errA N α s β w w' a b B εo ρf ≤ 4 * (B * K / (2 * β * w')) + 4 * ε1 +
      (if a < b then ρ0 * (cRho N B εo (-(α + s * b)) (-s) b a +
        cRho N B εo (2 * β * w - (α + s * b)) (-s) b a) else 0) := by
  have hwd : 0 < 2 * β * w' := by positivity
  by_cases h : a < b
  · simp only [errA, if_pos h]
    have hp' := hp h
    have hβw : 0 ≤ β * w := mul_nonneg hβ.le hw
    have s1 := sweepPart_le B (2 * β * w') (-(α + s * b)) (-s) s b a (b - a) (max |b| |a|) εo g K ε1 ρ0 N ρf hB
      (by rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.2 hab)]) rfl (by linarith) (by linarith) ha
      (by linarith) hwd hg hs (by rw [abs_neg, abs_of_pos hs]) (by nlinarith) (by linarith) hεo0 hε1 hN hεo hρ
    have s2 := sweepPart_le B (2 * β * w') (2 * β * w - (α + s * b)) (-s) s b a (b - a) (max |b| |a|) εo g K ε1 ρ0 N ρf hB
      (by rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.2 hab)]) rfl (by linarith) (by linarith) ha
      (by linarith) hwd hg hs (by rw [abs_neg, abs_of_pos hs]) (by nlinarith) (by nlinarith) hεo0 hε1 hN hεo hρ
    have r := rem_le B K (b - a) (2 * β * w') hB hwd (by linarith)
    linarith
  · simp only [errA, if_neg h]
    have : 0 ≤ B * K / (2 * β * w') := by
      have : 0 ≤ K := ha.trans (hab.trans hbK)
      positivity
    linarith

theorem errE_le (N : ℕ) (α s β w w' a b B εo g K ε1 ρ0 : ℝ) (ρf : ℝ → ℕ → ℝ)
    (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w') (hB : 0 ≤ B)
    (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K)
    (hg : 0 < g) (hs : 0 < s) (hεo0 : 0 ≤ εo) (hε1 : 0 < ε1)
    (hN : ∀ m : ℝ, 0 ≤ m → m ≤ 2 * (1 + s * K / g) → m * (B / (s * 2 ^ N)) ≤ ε1)
    (hεo : εo ≤ ε1 * (2 * Real.pi * g) /
      ((2 * (1 + s * K / g) + 1) * (∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1)))
    (hρ : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, 0 ≤ ρf m0 k ∧ ρf m0 k ≤ ρ0)
    (hp : a < b → 2 * β * w + g ≤ α + s * a) :
    errE N α s β w w' a b B εo ρf ≤ 4 * (B * K / (2 * β * w')) + 4 * ε1 +
      (if a < b then ρ0 * (cRho N B εo (α + s * a) s a b +
        cRho N B εo (α + s * a - 2 * β * w) s a b) else 0) := by
  have hwd : 0 < 2 * β * w' := by positivity
  by_cases h : a < b
  · simp only [errE, if_pos h]
    have hp' := hp h
    have hβw : 0 ≤ β * w := mul_nonneg hβ.le hw
    have s1 := sweepPart_le B (2 * β * w') (α + s * a) s s a b (b - a) (max |a| |b|) εo g K ε1 ρ0 N ρf hB
      (by rw [abs_of_nonneg (sub_nonneg.2 hab)]) rfl ha (by linarith) (by linarith)
      hbK hwd hg hs (abs_of_pos hs) (by nlinarith) (by nlinarith) hεo0 hε1 hN hεo hρ
    have s2 := sweepPart_le B (2 * β * w') (α + s * a - 2 * β * w) s s a b (b - a) (max |a| |b|) εo g K ε1 ρ0 N ρf hB
      (by rw [abs_of_nonneg (sub_nonneg.2 hab)]) rfl ha (by linarith) (by linarith)
      hbK hwd hg hs (abs_of_pos hs) (by nlinarith) (by nlinarith) hεo0 hε1 hN hεo hρ
    have r := rem_le B K (b - a) (2 * β * w') hB hwd (by linarith)
    linarith
  · simp only [errE, if_neg h]
    have : 0 ≤ B * K / (2 * β * w') := by
      have : 0 ≤ K := ha.trans (hab.trans hbK)
      positivity
    linarith

theorem errC_le (N : ℕ) (α s β w w' a b B εo g K ε1 ρ0 : ℝ) (ρf : ℝ → ℕ → ℝ)
    (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w') (hB : 0 ≤ B)
    (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K)
    (hg : 0 < g) (hs : 0 < s) (hεo0 : 0 ≤ εo) (hε1 : 0 < ε1)
    (hN : ∀ m : ℝ, 0 ≤ m → m ≤ 2 * (1 + s * K / g) → m * (B / (s * 2 ^ N)) ≤ ε1)
    (hεo : εo ≤ ε1 * (2 * Real.pi * g) /
      ((2 * (1 + s * K / g) + 1) * (∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1)))
    (hρ : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, 0 ≤ ρf m0 k ∧ ρf m0 k ≤ ρ0)
(εG : ℝ) (hεG : 0 ≤ εG)
    (hp : a < b → g ≤ α + s * a ∧ α + s * b ≤ 2 * β * w - g) :
    errC N α s β w w' a b B εG εo ρf ≤ Real.sqrt (Real.pi / (2 * Real.pi * β)) * εG +
      (4 * (B * K / (2 * β * w')) + 4 * ε1 +
      (if a < b then ρ0 * (cRho N B εo (α + s * a) s a b +
        cRho N B εo (2 * β * w - (α + s * b)) (-s) b a) else 0)) := by
  have hwd : 0 < 2 * β * w' := by positivity
  by_cases h : a < b
  · simp only [errC, if_pos h]
    obtain ⟨hp1, hp2⟩ := hp h
    have hβw : 0 ≤ β * w := mul_nonneg hβ.le hw
    have s1 := sweepPart_le B (2 * β * w') (α + s * a) s s a b (b - a) (max |a| |b|) εo g K ε1 ρ0 N ρf hB
      (by rw [abs_of_nonneg (sub_nonneg.2 hab)]) rfl ha (by linarith) (by linarith)
      hbK hwd hg hs (abs_of_pos hs) (by nlinarith) hp1 hεo0 hε1 hN hεo hρ
    have s2 := sweepPart_le B (2 * β * w') (2 * β * w - (α + s * b)) (-s) s b a (b - a) (max |b| |a|) εo g K ε1 ρ0 N ρf hB
      (by rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.2 hab)]) rfl (by linarith) (by linarith) ha
      (by linarith) hwd hg hs (by rw [abs_neg, abs_of_pos hs]) (by nlinarith) (by linarith) hεo0 hε1 hN hεo hρ
    have r := rem_le B K (b - a) (2 * β * w') hB hwd (by linarith)
    linarith
  · simp only [errC, if_neg h]
    have : 0 ≤ B * K / (2 * β * w') := by
      have : 0 ≤ K := ha.trans (hab.trans hbK)
      positivity
    have : 0 ≤ Real.sqrt (Real.pi / (2 * Real.pi * β)) * εG := by
      positivity
    linarith


/-- Value of the large-β lead with its ledger bounded by `13 ε1 + 12 B K/(2βw') + ...` for
explicit counts. -/
theorem lb_value_bound (c η : ℝ) (j : ℕ) (α s β w w' K B εG εo ε1 ρ0 : ℝ) (N : ℕ) (vG : ℂ)
    (q1 q2 q3 q4 g : ℝ)
    (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ) (rmf : ℝ → ℕ → ℂ) (ρf : ℝ → ℕ → ℝ)
    (hg : 0 < g) (hs : 0 < s) (hβ : 0 < β) (hw : 0 ≤ w) (hw' : 0 < w') (hK : 0 ≤ K)
    (hB0 : 0 ≤ B) (hεG : 0 ≤ εG) (hεo0 : 0 ≤ εo) (hε1 : 0 < ε1)
    (o01 : 0 ≤ q1) (o12 : q1 ≤ q2) (o23 : q2 ≤ q3) (o34 : q3 ≤ q4) (o4K : q4 ≤ K)
    (P1 : 0 < q1 → α + s * q1 ≤ -g) (P2 : q2 - q1 ≤ 2 * g / s)
    (P3 : q2 < q3 → g ≤ α + s * q2 ∧ α + s * q3 ≤ 2 * β * w - g)
    (P4 : q4 - q3 ≤ 2 * g / s) (P5 : q4 < K → 2 * β * w + g ≤ α + s * q4)
    (hB1 : ∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B)
    (hB2 : ∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B)
    (hvG : ‖(∫ y in q2..q3, airyPhaseTerm c (s ^ 2 / (4 * β)) (η + α * s / (2 * β))
      (α ^ 2 / (4 * β)) j y) - vG‖ ≤ εG)
    (hor1 : ∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 η 0 (j + m) y) - ovf1 a' b' m‖ ≤ εo)
    (hor2 : ∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < N →
      ‖(∫ y in a'..b', airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) y) -
        ovf2 a' b' m‖ ≤ εo)
    (hrmf : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, ‖rayMoment β m0 k - rmf m0 k‖ ≤ ρf m0 k)
    (hρ : ∀ m0 : ℝ, 0 < m0 → ∀ k : ℕ, 0 ≤ ρf m0 k ∧ ρf m0 k ≤ ρ0)
    (hN : ∀ m : ℝ, 0 ≤ m → m ≤ 2 * (1 + s * K / g) → m * (B / (s * 2 ^ N)) ≤ ε1)
    (hεo : εo ≤ ε1 * (2 * Real.pi * g) /
      ((2 * (1 + s * K / g) + 1) * (∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1)))
    (hρsum : ρ0 * ((if 0 < q1 then (cRho N B εo (-(α + s * q1)) (-s) q1 0 +
          cRho N B εo (2 * β * w - (α + s * q1)) (-s) q1 0) else 0) +
        (if q2 < q3 then (cRho N B εo (α + s * q2) s q2 q3 +
          cRho N B εo (2 * β * w - (α + s * q3)) (-s) q3 q2) else 0) +
        (if q4 < K then (cRho N B εo (α + s * q4) s q4 K +
          cRho N B εo (α + s * q4 - 2 * β * w) s q4 K) else 0)) ≤ ε1) :
    ‖(∫ y in (0 : ℝ)..K, lbTerm c η j α s β w y) -
      (valA N α s β w 0 q1 ovf1 ovf2 rmf + 0 +
        valC N α s β w q2 q3 vG ovf1 ovf2 rmf + 0 + valE N α s β w q4 K ovf1 ovf2 rmf)‖ ≤
      13 * ε1 + 12 * (B * K / (2 * β * w')) + 2 * (B * (2 * g / s) * (4 / Real.sqrt β)) +
        Real.sqrt (Real.pi / (2 * Real.pi * β)) * εG := by
  have hq1K : q1 ≤ K := o12.trans (o23.trans (o34.trans o4K))
  have hq2K : q2 ≤ K := o23.trans (o34.trans o4K)
  have hq3K : q3 ≤ K := o34.trans o4K
  have q2n : 0 ≤ q2 := o01.trans o12
  have q3n : 0 ≤ q3 := q2n.trans o23
  have q4n : 0 ≤ q4 := q3n.trans o34
  have hv := lb_value_of_partition c η j α s β w w' K B εG εo N vG q1 q2 q3 q4 ovf1 ovf2 rmf ρf hs hβ hw hw' hK
    hB0 hεo0 o01 o12 o23 o34 o4K (fun h => by have := P1 h; linarith)
    (fun h => by have := P3 h; constructor <;> linarith [this.1, this.2])
    (fun h => by have := P5 h; linarith) hB1 hB2 hvG hor1 hor2 hrmf
  have eA := errA_le N α s β w w' 0 q1 B εo g K ε1 ρ0 ρf hβ hw hw' hB0 le_rfl o01 hq1K hg hs hεo0 hε1
    hN hεo hρ P1
  have eC := errC_le N α s β w w' q2 q3 B εo g K ε1 ρ0 ρf hβ hw hw' hB0 q2n o23 hq3K hg hs hεo0 hε1
    hN hεo hρ εG hεG P3
  have eE := errE_le N α s β w w' q4 K B εo g K ε1 ρ0 ρf hβ hw hw' hB0 q4n o4K le_rfl hg hs hεo0 hε1
    hN hεo hρ P5
  have hsq : 0 < Real.sqrt β := Real.sqrt_pos.2 hβ
  have c1 : B * (q2 - q1) * (4 / Real.sqrt β) ≤ B * (2 * g / s) * (4 / Real.sqrt β) :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left P2 hB0) (by positivity)
  have c2 : B * (q4 - q3) * (4 / Real.sqrt β) ≤ B * (2 * g / s) * (4 / Real.sqrt β) :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left P4 hB0) (by positivity)
  refine hv.trans ?_
  have hsum : ρ0 * ((if 0 < q1 then (cRho N B εo (-(α + s * q1)) (-s) q1 0 +
          cRho N B εo (2 * β * w - (α + s * q1)) (-s) q1 0) else 0) +
        (if q2 < q3 then (cRho N B εo (α + s * q2) s q2 q3 +
          cRho N B εo (2 * β * w - (α + s * q3)) (-s) q3 q2) else 0) +
        (if q4 < K then (cRho N B εo (α + s * q4) s q4 K +
          cRho N B εo (α + s * q4 - 2 * β * w) s q4 K) else 0)) =
      (if 0 < q1 then ρ0 * (cRho N B εo (-(α + s * q1)) (-s) q1 0 +
          cRho N B εo (2 * β * w - (α + s * q1)) (-s) q1 0) else 0) +
      (if q2 < q3 then ρ0 * (cRho N B εo (α + s * q2) s q2 q3 +
          cRho N B εo (2 * β * w - (α + s * q3)) (-s) q3 q2) else 0) +
      (if q4 < K then ρ0 * (cRho N B εo (α + s * q4) s q4 K +
          cRho N B εo (α + s * q4 - 2 * β * w) s q4 K) else 0) := by
    split_ifs <;> ring
  linarith

end ThreeTen
end DirichletDivisor
