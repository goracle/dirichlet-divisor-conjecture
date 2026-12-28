import DirichletDivisor.FrequencyLocalized.MordellNmaxPolylog
import DirichletDivisor.FrequencyLocalized.MordellCoeffSize

/-!
# Bit size of the Mordell coefficient amplitude

For `0 < σ ≤ 1`, `0 < δ ≤ 1`, with `d = ⌈lgu δ⌉`, `s = ⌈lgu σ⌉`:
`mordellCoeffAmp σ δ ≤ 2^(9003 + 4(d+s))`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem nat_le_two_pow (n : ℕ) : (n : ℝ) ≤ 2 ^ n := by
  exact_mod_cast (Nat.lt_two_pow_self (n := n)).le

theorem inv_le_two_pow_ceil (x : ℝ) (hx : 0 < x) : 1 / x ≤ 2 ^ ⌈lgu x⌉₊ := by
  have h1 : Real.logb 2 (1 / x) ≤ (⌈lgu x⌉₊ : ℝ) :=
    (le_max_right _ _).trans (Nat.le_ceil _)
  have := Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 2) h1
  rw [Real.rpow_logb (by norm_num) (by norm_num) (by positivity), Real.rpow_natCast] at this
  exact this

theorem lam_le_seven : lam ≤ 7 := by have := lam_lt; linarith

theorem add_le_pow (a : ℝ) (d : ℕ) (ha : 0 ≤ a) : a + d ≤ (a + 1) * 2 ^ d := by
  have h1 := nat_le_two_pow d
  have h2 : (1 : ℝ) ≤ 2 ^ d := one_le_pow₀ (by norm_num)
  nlinarith

theorem centralLam_le (δ : ℝ) (hδ : 0 < δ) : centralLam δ ≤ 560 + lgu δ := by
  unfold centralLam; exact logA1 δ hδ

theorem centralY_le (δ : ℝ) (hδ : 0 < δ) : centralY δ ≤ 5 * (561 + lgu δ) := by
  unfold centralY
  have h := centralLam_le δ hδ
  have hp := Real.pi_gt_three
  have h14 : 14 / Real.pi ≤ 5 := by rw [div_le_iff₀ (by linarith)]; linarith
  have h0 : 0 ≤ centralLam δ + 1 := by unfold centralLam; have := le_max_left 0 (Real.log (15 * (112 / Real.pi) / δ)); linarith
  calc 14 / Real.pi * (centralLam δ + 1) ≤ 5 * (centralLam δ + 1) := mul_le_mul_of_nonneg_right h14 h0
    _ ≤ _ := by linarith

theorem T1 (δ : ℝ) (hδ : 0 < δ) : 6 * centralY δ ≤ 2 ^ (15 + ⌈lgu δ⌉₊) := by
  have h := centralY_le δ hδ
  have hd : lgu δ ≤ ⌈lgu δ⌉₊ := Nat.le_ceil _
  have h2 := add_le_pow 561 ⌈lgu δ⌉₊ (by norm_num)
  rw [pow_add]
  have : (2 : ℝ) ^ 15 = 32768 := by norm_num
  rw [this]
  have h3 : (1 : ℝ) ≤ 2 ^ ⌈lgu δ⌉₊ := one_le_pow₀ (by norm_num)
  nlinarith

theorem T2 (δ : ℝ) (hδ : 0 < δ) : 2 * edgeYp δ ≤ 2 ^ (14 + ⌈lgu δ⌉₊) := by
  unfold edgeYp edgeDeltaP
  have hd : lgu δ ≤ ⌈lgu δ⌉₊ := Nat.le_ceil _
  have hl : centralLam (3 * δ / 8) ≤ 1501 + lgu δ := by
    unfold centralLam
    have := logA8 δ hδ
    linarith
  have hp := Real.pi_gt_three
  have h14 : 14 / Real.pi ≤ 5 := by rw [div_le_iff₀ (by linarith)]; linarith
  have h0 : 0 ≤ centralLam (3 * δ / 8) + 1 := by
    unfold centralLam
    have := le_max_left 0 (Real.log (15 * (112 / Real.pi) / (3 * δ / 8))); linarith
  have hY : centralY (3 * δ / 8) ≤ 5 * (1502 + lgu δ) := by
    unfold centralY
    calc 14 / Real.pi * (centralLam (3 * δ / 8) + 1) ≤ 5 * (centralLam (3 * δ / 8) + 1) :=
          mul_le_mul_of_nonneg_right h14 h0
      _ ≤ _ := by linarith
  have h2 := add_le_pow 1502 ⌈lgu δ⌉₊ (by norm_num)
  rw [pow_add]
  have : (2 : ℝ) ^ 14 = 16384 := by norm_num
  rw [this]
  have h3 : (1 : ℝ) ≤ 2 ^ ⌈lgu δ⌉₊ := one_le_pow₀ (by norm_num)
  nlinarith

theorem T3 (σ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) :
    2 * edgeY σ δ ≤ 2 ^ (4 + ⌈lgu δ⌉₊ + ⌈lgu σ⌉₊) := by
  unfold edgeY edgeL
  have hp := Real.pi_gt_three
  have hs := inv_le_two_pow_ceil σ hσ
  have hL : max 0 (Real.log (12 / δ)) ≤ 12 + lgu δ := by
    have := log_cdiv_le 12 1 δ (by norm_num) one_pos hδ
    simp only [mul_one, Real.log_one, max_self, add_zero] at this
    exact this
  have hd : lgu δ ≤ ⌈lgu δ⌉₊ := Nat.le_ceil _
  have h2 := add_le_pow 13 ⌈lgu δ⌉₊ (by norm_num)
  have h3 : (1 : ℝ) ≤ 2 ^ ⌈lgu δ⌉₊ := one_le_pow₀ (by norm_num)
  have h4 : (1 : ℝ) ≤ 2 ^ ⌈lgu σ⌉₊ := one_le_pow₀ (by norm_num)
  have hsp : (0 : ℝ) < 2 ^ ⌈lgu σ⌉₊ := by positivity
  have key : (max 0 (Real.log (12 / δ)) + 1) / (Real.pi * σ) ≤ 5 * (2 ^ ⌈lgu δ⌉₊ * 2 ^ ⌈lgu σ⌉₊) := by
    rw [div_le_iff₀ (by positivity)]
    have e : (2 : ℝ) ^ ⌈lgu σ⌉₊ * σ ≥ 1 := by
      have := hs; rw [div_le_iff₀ hσ] at this; linarith
    have h5 : max 0 (Real.log (12 / δ)) + 1 ≤ 14 * 2 ^ ⌈lgu δ⌉₊ := by nlinarith
    calc max 0 (Real.log (12 / δ)) + 1 ≤ 14 * 2 ^ ⌈lgu δ⌉₊ := h5
      _ ≤ 14 * 2 ^ ⌈lgu δ⌉₊ * (2 ^ ⌈lgu σ⌉₊ * σ) := by nlinarith
      _ ≤ _ := by nlinarith [mul_pos hsp hσ, mul_pos (mul_pos (by positivity : (0:ℝ) < 2 ^ ⌈lgu δ⌉₊) hsp) hσ]
  have hm : max 1 ((max 0 (Real.log (12 / δ)) + 1) / (Real.pi * σ)) ≤ 5 * (2 ^ ⌈lgu δ⌉₊ * 2 ^ ⌈lgu σ⌉₊) :=
    max_le (by nlinarith [mul_le_mul h3 h4 zero_le_one (by positivity)]) key
  have : (2 : ℝ) ^ (4 + ⌈lgu δ⌉₊ + ⌈lgu σ⌉₊) = 16 * (2 ^ ⌈lgu δ⌉₊ * 2 ^ ⌈lgu σ⌉₊) := by
    rw [pow_add, pow_add]; ring
  rw [this]
  nlinarith [mul_pos (by positivity : (0:ℝ) < 2 ^ ⌈lgu δ⌉₊) hsp]

theorem T4 (σ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) : 15 / Real.sqrt σ ≤ 2 ^ (4 + ⌈lgu σ⌉₊) := by
  have hs := inv_le_two_pow_ceil σ hσ
  have hq := Real.sqrt_pos.2 hσ
  have h1 : σ ≤ Real.sqrt σ := by
    have := Real.sqrt_le_sqrt hσ1
    rw [Real.sqrt_one] at this
    nlinarith [Real.sq_sqrt hσ.le]
  have h2 : 1 / Real.sqrt σ ≤ 1 / σ := one_div_le_one_div_of_le hσ h1
  rw [pow_add]
  have : 15 / Real.sqrt σ = 15 * (1 / Real.sqrt σ) := by ring
  rw [this]
  have : (2 : ℝ) ^ 4 = 16 := by norm_num
  rw [this]
  have h5 : (1 : ℝ) ≤ 2 ^ ⌈lgu σ⌉₊ := one_le_pow₀ (by norm_num)
  nlinarith

theorem pow8_le (x : ℝ) (h0 : 0 ≤ x) (h8 : x ≤ 8) (n : ℕ) : x ^ n ≤ 2 ^ (3 * n) := by
  rw [pow_mul]; norm_num
  exact pow_le_pow_left₀ h0 h8 n

theorem lam_half_le : lam / 2 ≤ 8 := by have := lam_le_seven; linarith
theorem lam_le_eight : lam ≤ 8 := by have := lam_le_seven; linarith

theorem T5 (δ : ℝ) (hδ : 0 < δ) : chebAmp δ ≤ 2 ^ (10 + 3 * (1538 + ⌈lgu δ⌉₊)) := by
  have hn : chebN δ ≤ 1538 + ⌈lgu δ⌉₊ := by
    have h := chebN_le δ
    have h2 := logb_c_div_le 768 δ (by norm_num) hδ
    have h3 : lgu δ ≤ ⌈lgu δ⌉₊ := Nat.le_ceil _
    have : (chebN δ : ℝ) ≤ 1538 + ⌈lgu δ⌉₊ := by linarith
    exact_mod_cast this
  unfold chebAmp
  have hl := lam_pos
  have a1 : (lam / 2) ^ chebN δ ≤ 2 ^ (3 * chebN δ) := pow8_le _ (by positivity) lam_half_le _
  have a2 : lam ^ chebN δ ≤ 2 ^ (3 * chebN δ) := pow8_le _ hl.le lam_le_eight _
  have a3 : (1 / 2 : ℝ) ^ chebBits δ ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  have a4 : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ chebBits δ := by positivity
  have p0 : (0 : ℝ) ≤ 2 ^ (3 * chebN δ) := by positivity
  have p1 : (1 : ℝ) ≤ 2 ^ (3 * chebN δ) := one_le_pow₀ (by norm_num)
  have hmono : (2 : ℝ) ^ (10 + 3 * chebN δ) ≤ 2 ^ (10 + 3 * (1538 + ⌈lgu δ⌉₊)) :=
    pow_le_pow_right₀ (by norm_num) (by omega)
  have hsplit : (2 : ℝ) ^ (10 + 3 * chebN δ) = 1024 * 2 ^ (3 * chebN δ) := by rw [pow_add]; norm_num
  refine max_le (by nlinarith) ?_
  have : (1 / 2 : ℝ) ^ chebBits δ * lam ^ chebN δ ≤ 2 ^ (3 * chebN δ) := by
    calc _ ≤ 1 * 2 ^ (3 * chebN δ) := mul_le_mul a3 a2 (by positivity) zero_le_one
      _ = _ := one_mul _
  nlinarith

theorem T6 (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    polePoleAmp σ δ ≤ 2 ^ (10 + 3 * (2882 + ⌈lgu δ⌉₊) + ⌈lgu σ⌉₊) := by
  unfold polePoleAmp
  have hn : poleCn δ ≤ 2882 + ⌈lgu δ⌉₊ := by
    have h := poleCn_le_w δ hδ
    have h3 : lgu δ ≤ ⌈lgu δ⌉₊ := Nat.le_ceil _
    have : (poleCn δ : ℝ) ≤ 2882 + ⌈lgu δ⌉₊ := by linarith
    exact_mod_cast this
  have hl := lam_pos
  have a1 : (lam / 2) ^ poleCn δ ≤ 2 ^ (3 * poleCn δ) := pow8_le _ (by positivity) lam_half_le _
  have a2 : lam ^ poleCn δ ≤ 2 ^ (3 * poleCn δ) := pow8_le _ hl.le lam_le_eight _
  have p1 : (1 : ℝ) ≤ 2 ^ (3 * poleCn δ) := one_le_pow₀ (by norm_num)
  have a3 : |δ| * lam ^ poleCn δ ≤ 2 ^ (3 * poleCn δ) := by
    rw [abs_of_pos hδ]
    calc δ * lam ^ poleCn δ ≤ 1 * 2 ^ (3 * poleCn δ) :=
          mul_le_mul hδ1 a2 (by positivity) zero_le_one
      _ = _ := one_mul _
  have t4 := T4 σ hσ hσ1
  have h3 : 3 / Real.sqrt σ ≤ 15 / Real.sqrt σ := by
    apply div_le_div_of_nonneg_right (by norm_num) (Real.sqrt_pos.2 hσ).le
  have hmono : (2 : ℝ) ^ (9 + 3 * poleCn δ) ≤ 2 ^ (9 + 3 * (2882 + ⌈lgu δ⌉₊)) :=
    pow_le_pow_right₀ (by norm_num) (by omega)
  have hsplit : (2 : ℝ) ^ (9 + 3 * poleCn δ) = 512 * 2 ^ (3 * poleCn δ) := by rw [pow_add]; norm_num
  have hs0 : (1 : ℝ) ≤ 2 ^ ⌈lgu σ⌉₊ := one_le_pow₀ (by norm_num)
  have hfin : (2 : ℝ) ^ (10 + 3 * (2882 + ⌈lgu δ⌉₊) + ⌈lgu σ⌉₊) =
      2 ^ (9 + 3 * (2882 + ⌈lgu δ⌉₊)) * 2 * 2 ^ ⌈lgu σ⌉₊ := by
    rw [show 10 + 3 * (2882 + ⌈lgu δ⌉₊) + ⌈lgu σ⌉₊ = (9 + 3 * (2882 + ⌈lgu δ⌉₊)) + 1 + ⌈lgu σ⌉₊ by omega,
      pow_add, pow_add]; ring
  have hq : (2 : ℝ) ^ (4 + ⌈lgu σ⌉₊) = 16 * 2 ^ ⌈lgu σ⌉₊ := by rw [pow_add]; norm_num
  have hbig : (1 : ℝ) ≤ 2 ^ (9 + 3 * (2882 + ⌈lgu δ⌉₊)) := one_le_pow₀ (by norm_num)
  rw [hfin]
  nlinarith [mul_le_mul hbig hs0 zero_le_one (by positivity)]

theorem T7 (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    dyadAmp σ δ ≤ 2 ^ (13 + ⌈lgu σ⌉₊ + 3 * (⌈lgu δ⌉₊ + ⌈lgu σ⌉₊ + 14)) := by
  unfold dyadAmp
  have hn : edgeNstar σ δ ≤ ⌈lgu δ⌉₊ + ⌈lgu σ⌉₊ + 14 := by
    have h := nstar_le_w σ δ hσ hσ1 hδ
    have h3 : lgu δ ≤ ⌈lgu δ⌉₊ := Nat.le_ceil _
    have h4 : lgu σ ≤ ⌈lgu σ⌉₊ := Nat.le_ceil _
    have : (edgeNstar σ δ : ℝ) ≤ ⌈lgu δ⌉₊ + ⌈lgu σ⌉₊ + 14 := by linarith
    exact_mod_cast this
  have hl := lam_pos
  have a1 : (lam / 2) ^ edgeNstar σ δ ≤ 2 ^ (3 * edgeNstar σ δ) := pow8_le _ (by positivity) lam_half_le _
  have a2 : lam ^ edgeNstar σ δ ≤ 2 ^ (3 * edgeNstar σ δ) := pow8_le _ hl.le lam_le_eight _
  have p1 : (1 : ℝ) ≤ 2 ^ (3 * edgeNstar σ δ) := one_le_pow₀ (by norm_num)
  have a3 : |δ| * lam ^ edgeNstar σ δ ≤ 2 ^ (3 * edgeNstar σ δ) := by
    rw [abs_of_pos hδ]
    calc δ * lam ^ edgeNstar σ δ ≤ 1 * 2 ^ (3 * edgeNstar σ δ) :=
          mul_le_mul hδ1 a2 (by positivity) zero_le_one
      _ = _ := one_mul _
  have t4 := T4 σ hσ hσ1
  have hq : (2 : ℝ) ^ (4 + ⌈lgu σ⌉₊) = 16 * 2 ^ ⌈lgu σ⌉₊ := by rw [pow_add]; norm_num
  have hs0 : (1 : ℝ) ≤ 2 ^ ⌈lgu σ⌉₊ := one_le_pow₀ (by norm_num)
  have h32 : 32 / Real.sqrt σ ≤ 3 * (15 / Real.sqrt σ) := by
    rw [← mul_div_assoc]; apply div_le_div_of_nonneg_right (by norm_num) (Real.sqrt_pos.2 hσ).le
  have hfac : 15 * (30 + 32 / Real.sqrt σ) ≤ 2048 * 2 ^ ⌈lgu σ⌉₊ := by nlinarith
  have hmono : (2 : ℝ) ^ (3 * edgeNstar σ δ) ≤ 2 ^ (3 * (⌈lgu δ⌉₊ + ⌈lgu σ⌉₊ + 14)) :=
    pow_le_pow_right₀ (by norm_num) (by omega)
  have hsplit : (2 : ℝ) ^ (13 + ⌈lgu σ⌉₊ + 3 * (⌈lgu δ⌉₊ + ⌈lgu σ⌉₊ + 14)) =
      8192 * 2 ^ ⌈lgu σ⌉₊ * 2 ^ (3 * (⌈lgu δ⌉₊ + ⌈lgu σ⌉₊ + 14)) := by
    rw [pow_add, pow_add]; norm_num
  rw [hsplit]
  have hp2 : (1 : ℝ) ≤ 2 ^ (3 * (⌈lgu δ⌉₊ + ⌈lgu σ⌉₊ + 14)) := one_le_pow₀ (by norm_num)
  have e1 : 15 * (30 + 32 / Real.sqrt σ) * (lam / 2) ^ edgeNstar σ δ ≤
      2048 * 2 ^ ⌈lgu σ⌉₊ * 2 ^ (3 * (⌈lgu δ⌉₊ + ⌈lgu σ⌉₊ + 14)) :=
    mul_le_mul hfac (a1.trans hmono) (by positivity) (by positivity)
  have e2 : 2 * (|δ| * lam ^ edgeNstar σ δ) ≤ 2 * 2 ^ (3 * (⌈lgu δ⌉₊ + ⌈lgu σ⌉₊ + 14)) := by
    nlinarith [a3.trans hmono]
  nlinarith [mul_le_mul hs0 hp2 zero_le_one (by positivity)]

/-- **Bit size of the Mordell coefficient amplitude.** -/
theorem mordellCoeffAmp_bits (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    mordellCoeffAmp σ δ ≤ 2 ^ (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu σ⌉₊)) := by
  unfold mordellCoeffAmp
  have t1 := T1 δ hδ
  have t2 := T2 δ hδ
  have t3 := T3 σ δ hσ hδ
  have t4 := T4 σ hσ hσ1
  have t5 := T5 δ hδ
  have t6 := T6 σ δ hσ hσ1 hδ hδ1
  have t7 := T7 σ δ hσ hσ1 hδ hδ1
  set d := ⌈lgu δ⌉₊
  set s := ⌈lgu σ⌉₊
  have m : ∀ k : ℕ, k ≤ 9097 + 4 * (d + s) → (2 : ℝ) ^ k ≤ 2 ^ (9097 + 4 * (d + s)) :=
    fun k hk => pow_le_pow_right₀ (by norm_num) hk
  have b1 := m (15 + d) (by omega)
  have b2 := m (14 + d) (by omega)
  have b3 := m (4 + d + s) (by omega)
  have b4 := m (4 + s) (by omega)
  have b5 := m (10 + 3 * (1538 + d)) (by omega)
  have b6 := m (10 + 3 * (2882 + d) + s) (by omega)
  have b7 := m (13 + s + 3 * (d + s + 14)) (by omega)
  have : (2 : ℝ) ^ (9100 + 4 * (d + s)) = 8 * 2 ^ (9097 + 4 * (d + s)) := by
    rw [show 9100 + 4 * (d + s) = (9097 + 4 * (d + s)) + 3 by omega, pow_add]; ring
  rw [this]
  have hp : (0 : ℝ) ≤ 2 ^ (9097 + 4 * (d + s)) := by positivity
  linarith

end ThreeTen
end DirichletDivisor
