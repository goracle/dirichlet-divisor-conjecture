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

end ThreeTen
end DirichletDivisor
