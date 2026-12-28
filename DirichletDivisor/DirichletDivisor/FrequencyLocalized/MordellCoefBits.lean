import DirichletDivisor.FrequencyLocalized.MordellAmpBits

/-!
# Bit size of a single Mordell window coefficient

On a window of width `w` with `1/w ≤ 2^p`, `|β| w ≤ 1/20`:
`‖mordellAllCoeff σ u0 β δ k‖ ≤ 2^(9100 + 4(d+s) + Yb + p k)`, `Yb = 7700 + 5d`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem exp_third_le_two : Real.exp (1 / 3) ≤ 2 := by
  by_contra h
  have h2 : (2 : ℝ) < Real.exp (1 / 3) := not_le.1 h
  have h3 : Real.exp (1 / 3) ^ 3 = Real.exp 1 := by rw [← Real.exp_nat_mul]; norm_num
  have h4 := Real.exp_one_lt_d9
  have h5 : (8 : ℝ) < Real.exp (1 / 3) ^ 3 := by
    calc (8 : ℝ) = 2 ^ 3 := by norm_num
      _ < _ := pow_lt_pow_left₀ h2 (by norm_num) (by norm_num)
  linarith

theorem exp_le_two_pow_ceil (Y : ℝ) (hY : 0 ≤ Y) : Real.exp (Y / 3) ≤ 2 ^ ⌈Y⌉₊ := by
  have h1 : Real.exp (Y / 3) ≤ Real.exp (⌈Y⌉₊ * (1 / 3)) := by
    apply Real.exp_le_exp.2
    have := Nat.le_ceil Y
    linarith
  rw [Real.exp_nat_mul] at h1
  exact h1.trans (pow_le_pow_left₀ (Real.exp_pos _).le exp_third_le_two _)

theorem ymax_le (σ δ : ℝ) (hδ : 0 < δ) : mordellYmax σ δ ≤ 7700 + 5 * lgu δ := by
  unfold mordellYmax
  have h1 := centralY_le δ hδ
  have h2 : edgeYp δ ≤ 5 * (1502 + lgu δ) := by
    unfold edgeYp edgeDeltaP
    have hl : centralLam (3 * δ / 8) ≤ 1501 + lgu δ := by
      unfold centralLam
      have := logA8 δ hδ
      linarith
    have hp := Real.pi_gt_three
    have h14 : 14 / Real.pi ≤ 5 := by rw [div_le_iff₀ (by linarith)]; linarith
    have h0 : 0 ≤ centralLam (3 * δ / 8) + 1 := by
      unfold centralLam
      have := le_max_left 0 (Real.log (15 * (112 / Real.pi) / (3 * δ / 8))); linarith
    unfold centralY
    calc 14 / Real.pi * (centralLam (3 * δ / 8) + 1) ≤ 5 * (centralLam (3 * δ / 8) + 1) :=
          mul_le_mul_of_nonneg_right h14 h0
      _ ≤ _ := by linarith
  have h3 : 4 * (chebN δ : ℝ) ≤ 4 * (1538 + lgu δ) := by
    have h := chebN_le δ
    have h2 := logb_c_div_le 768 δ (by norm_num) hδ
    linarith
  have := lgu_nonneg δ
  exact max_le (max_le (by linarith) (by linarith)) (by linarith)

/-- Single coefficient bound in bits. -/
theorem mordellAllCoeff_bits (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hw : 0 < w)
    (hu : |u0| ≤ 1 / 2) (hcell : EdgeCell σ u0 β w) (hs : |β| * w ≤ 1 / 20) (hδ : 0 < δ) (hδ1 : δ ≤ 1)
    (p : ℕ) (hwp : 1 / w ≤ 2 ^ p) (k : ℕ) (hk : k < mordellAllN σ u0 δ) :
    ‖mordellAllCoeff σ u0 β δ k‖ ≤
      2 ^ (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu σ⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + p * k) := by
  have hsum := sum_mordellAllCoeff_le σ u0 β w δ hσ hw.le hu hcell hs hδ
  have hsingle : ‖mordellAllCoeff σ u0 β δ k‖ * w ^ k ≤
      ∑ k ∈ Finset.range (mordellAllN σ u0 δ), ‖mordellAllCoeff σ u0 β δ k‖ * w ^ k :=
    Finset.single_le_sum (f := fun k => ‖mordellAllCoeff σ u0 β δ k‖ * w ^ k)
      (fun i _ => by positivity) (Finset.mem_range.2 hk)
  have hamp := mordellCoeffAmp_bits σ δ hσ hσ1 hδ hδ1
  have hY := ymax_le σ δ hδ
  have hY0 : 0 ≤ mordellYmax σ δ := mordellYmax_nonneg σ δ
  have hexp : Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) ≤ 2 ^ (7700 + 5 * ⌈lgu δ⌉₊) := by
    have hp := Real.pi_lt_d2
    have h1 : 2 * Real.pi * |β| * mordellYmax σ δ * w ≤ mordellYmax σ δ / 3 := by
      have : 2 * Real.pi * |β| * mordellYmax σ δ * w = 2 * Real.pi * (|β| * w) * mordellYmax σ δ := by ring
      rw [this]
      have h2 : 2 * Real.pi * (|β| * w) ≤ 1 / 3 := by nlinarith [abs_nonneg β, Real.pi_pos]
      nlinarith
    have h2 : Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) ≤ Real.exp (mordellYmax σ δ / 3) :=
      Real.exp_le_exp.2 h1
    refine h2.trans ((exp_le_two_pow_ceil _ hY0).trans ?_)
    apply pow_le_pow_right₀ (by norm_num)
    have hd : lgu δ ≤ ⌈lgu δ⌉₊ := Nat.le_ceil _
    have : mordellYmax σ δ ≤ ((7700 + 5 * ⌈lgu δ⌉₊ : ℕ) : ℝ) := by push_cast; linarith
    exact Nat.ceil_le.2 this
  have hwk : 1 / w ^ k ≤ 2 ^ (p * k) := by
    rw [one_div, ← inv_pow, pow_mul]
    exact pow_le_pow_left₀ (by positivity) (by rwa [← one_div]) k
  have hwkpos : 0 < w ^ k := by positivity
  have hle : ‖mordellAllCoeff σ u0 β δ k‖ ≤
      mordellCoeffAmp σ δ * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) * (1 / w ^ k) := by
    rw [mul_one_div, le_div_iff₀ hwkpos]
    exact hsingle.trans hsum
  have hA0 := mordellCoeffAmp_nonneg σ δ
  calc _ ≤ mordellCoeffAmp σ δ * Real.exp (2 * Real.pi * |β| * mordellYmax σ δ * w) * (1 / w ^ k) := hle
    _ ≤ 2 ^ (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu σ⌉₊)) * 2 ^ (7700 + 5 * ⌈lgu δ⌉₊) * 2 ^ (p * k) :=
        mul_le_mul (mul_le_mul hamp hexp (Real.exp_pos _).le (by positivity)) hwk (by positivity)
          (by positivity)
    _ = _ := by rw [← pow_add, ← pow_add]

end ThreeTen
end DirichletDivisor
