import DirichletDivisor.FrequencyLocalized.MordellCoefBits
import DirichletDivisor.FrequencyLocalized.MordellLeafSum

/-!
# Bit size of `floorBBound`, and the η lower bound in bits
-/

namespace DirichletDivisor
namespace ThreeTen

theorem exp_pi_ymax_le (σ δ : ℝ) (hδ : 0 < δ) :
    Real.exp (Real.pi * mordellYmax σ δ / 10) ≤ 2 ^ (7700 + 5 * ⌈lgu δ⌉₊) := by
  have hY := ymax_le σ δ hδ
  have hY0 : 0 ≤ mordellYmax σ δ := mordellYmax_nonneg σ δ
  have hp := Real.pi_lt_d2
  have h1 : Real.pi * mordellYmax σ δ / 10 ≤ mordellYmax σ δ / 3 := by nlinarith
  refine (Real.exp_le_exp.2 h1).trans ((exp_le_two_pow_ceil _ hY0).trans ?_)
  apply pow_le_pow_right₀ (by norm_num)
  have hd : lgu δ ≤ ⌈lgu δ⌉₊ := Nat.le_ceil _
  have : mordellYmax σ δ ≤ ((7700 + 5 * ⌈lgu δ⌉₊ : ℕ) : ℝ) := by push_cast; linarith
  exact Nat.ceil_le.2 this

theorem floorBBound_bits (τ Γ : ℝ) (bmax : ℕ) (K xa xb δ : ℝ) (j : ℕ)
    (hσ : 0 < 2 * τ) (hσ1 : 2 * τ ≤ 1) (hδ : 0 < δ) (hδ1 : δ ≤ 1)
    (hK0 : 0 ≤ K) (k p g bb : ℕ) (hK : K ≤ 2 ^ k) (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p)
    (hx : xa ≤ xb) (hΓ0 : 0 ≤ Γ) (hΓ : Γ ≤ 2 ^ g) (hb : bmax ≤ 2 ^ bb) :
    floorBBound τ Γ bmax K xa xb δ j ≤
      2 ^ (k * (j + 1) + (p + 1) + (2 * p + 5) + g +
        ((bb + 4 + ⌈lgu (2 * τ)⌉₊) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊)) + 1)) := by
  unfold floorBBound
  have hp := Real.pi_lt_d2
  have hp0 := Real.pi_pos
  have hs := T4 (2 * τ) hσ hσ1
  have hsq : 0 < Real.sqrt (2 * τ) := Real.sqrt_pos.2 hσ
  have hamp := mordellCoeffAmp_bits (2 * τ) δ hσ hσ1 hδ hδ1
  have hexp := exp_pi_ymax_le (2 * τ) δ hδ
  have hA0 := mordellCoeffAmp_nonneg (2 * τ) δ
  set s := ⌈lgu (2 * τ)⌉₊
  set d := ⌈lgu δ⌉₊
  -- inner bracket
  have h2 : 2 / Real.sqrt (2 * τ) ≤ 2 ^ (4 + s) := by
    have : 2 / Real.sqrt (2 * τ) ≤ 15 / Real.sqrt (2 * τ) :=
      div_le_div_of_nonneg_right (by norm_num) hsq.le
    exact this.trans hs
  have hbr : (bmax : ℝ) ≤ 2 ^ bb := by exact_mod_cast hb
  have hin1 : (bmax : ℝ) * (2 / Real.sqrt (2 * τ)) ≤ 2 ^ (bb + (4 + s)) := by
    rw [pow_add]; exact mul_le_mul hbr h2 (by positivity) (by positivity)
  have hin2 : mordellCoeffAmp (2 * τ) δ * Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10) ≤
      2 ^ (9100 + 4 * (d + s) + (7700 + 5 * d)) := by
    rw [pow_add]; exact mul_le_mul hamp hexp (Real.exp_pos _).le (by positivity)
  have hbr1 : (1 : ℝ) ≤ 2 ^ (bb + (4 + s)) := one_le_pow₀ (by norm_num)
  have hbr2 : (1 : ℝ) ≤ 2 ^ (9100 + 4 * (d + s) + (7700 + 5 * d)) := one_le_pow₀ (by norm_num)
  have hin : (bmax : ℝ) * (2 / Real.sqrt (2 * τ)) +
      mordellCoeffAmp (2 * τ) δ * Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10) ≤
      2 ^ ((bb + 4 + s) + (9100 + 4 * (d + s) + (7700 + 5 * d)) + 1) := by
    have e : (2 : ℝ) ^ ((bb + 4 + s) + (9100 + 4 * (d + s) + (7700 + 5 * d)) + 1) =
        2 * (2 ^ (bb + (4 + s)) * 2 ^ (9100 + 4 * (d + s) + (7700 + 5 * d))) := by
      rw [← pow_add, pow_succ]; rw [show (bb + 4 + s) + (9100 + 4 * (d + s) + (7700 + 5 * d)) = bb + (4 + s) + (9100 + 4 * (d + s) + (7700 + 5 * d)) by omega]; ring
    rw [e]; nlinarith
  have hinn : 0 ≤ (bmax : ℝ) * (2 / Real.sqrt (2 * τ)) +
      mordellCoeffAmp (2 * τ) δ * Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10) := by positivity
  have hG : Γ * ((bmax : ℝ) * (2 / Real.sqrt (2 * τ)) +
      mordellCoeffAmp (2 * τ) δ * Real.exp (Real.pi * mordellYmax (2 * τ) δ / 10)) ≤
      2 ^ g * 2 ^ ((bb + 4 + s) + (9100 + 4 * (d + s) + (7700 + 5 * d)) + 1) :=
    mul_le_mul hΓ hin hinn (by positivity)
  -- outer factors
  have hKj : K ^ j * K ≤ 2 ^ (k * (j + 1)) := by
    rw [← pow_succ, pow_mul]
    exact pow_le_pow_left₀ hK0 hK _
  have hw : xb - xa ≤ 2 ^ (p + 1) := by
    have h1 := le_abs_self xb; have h2 := neg_abs_le xa
    rw [pow_succ]; linarith
  have hm : max |xa| |xb| ≤ 2 ^ p := max_le hxa hxb
  have hm0 : 0 ≤ max |xa| |xb| := le_trans (abs_nonneg _) (le_max_left _ _)
  have hsq2 : (2 * max |xa| |xb|) ^ 2 ≤ 2 ^ (2 * p + 2) := by
    have : 2 * max |xa| |xb| ≤ 2 ^ (p + 1) := by rw [pow_succ]; linarith
    calc _ ≤ (2 ^ (p + 1)) ^ 2 := pow_le_pow_left₀ (by positivity) this 2
      _ = _ := by rw [← pow_mul]; congr 1; ring
  have hpi : 2 * Real.pi * (2 * max |xa| |xb|) ^ 2 ≤ 2 ^ (2 * p + 5) := by
    have : (2 : ℝ) ^ (2 * p + 5) = 8 * 2 ^ (2 * p + 2) := by rw [show 2 * p + 5 = (2 * p + 2) + 3 by omega, pow_add]; ring
    rw [this]; nlinarith [sq_nonneg (2 * max |xa| |xb|)]
  have hxw : 0 ≤ xb - xa := by linarith
  have hmid : (xb - xa) * (2 * Real.pi * (2 * max |xa| |xb|) ^ 2) ≤ 2 ^ (p + 1) * 2 ^ (2 * p + 5) :=
    mul_le_mul hw hpi (by positivity) (by positivity)
  have hfirst : K ^ j * K * ((xb - xa) * (2 * Real.pi * (2 * max |xa| |xb|) ^ 2)) ≤
      2 ^ (k * (j + 1)) * (2 ^ (p + 1) * 2 ^ (2 * p + 5)) :=
    mul_le_mul hKj hmid (by positivity) (by positivity)
  calc _ ≤ 2 ^ (k * (j + 1)) * (2 ^ (p + 1) * 2 ^ (2 * p + 5)) *
        (2 ^ g * 2 ^ ((bb + 4 + s) + (9100 + 4 * (d + s) + (7700 + 5 * d)) + 1)) :=
        mul_le_mul hfirst hG (by positivity) (by positivity)
    _ = _ := by simp only [← pow_add]; congr 1; omega

theorem lgu_ceil_le (x : ℝ) (hx : 0 < x) (n : ℕ) (h : 1 / x ≤ 2 ^ n) : ⌈lgu x⌉₊ ≤ n := by
  apply Nat.ceil_le.2
  have h1 : Real.logb 2 (1 / x) ≤ n := by
    rw [Real.logb_le_iff_le_rpow (by norm_num) (by positivity), Real.rpow_natCast]; exact h
  exact max_le (Nat.cast_nonneg _) h1

/-- **Polylog η.** `1/η ≤ 2^(…)` from the explicit parameter bound `remParEta_ge_param`. -/
theorem remParEta_bits (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) (T : ℝ) (hT : 0 < T)
    (hK : 0 ≤ K) (hxab : xa ≤ xb) (hL : 0 < schedLens s0 n0 L) (bmax : ℕ)
    (hb : ∀ l < L, TermBands (lvTerm1 s0 n0 l) xa xb bmax ∧ TermBands (lvTerm2 s0 l) xa xb bmax)
    (hτ : ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|)
    (R k p bb dd ℓ t : ℕ) (hn0 : 1 ≤ n0) (hn0R : n0 ≤ 2 ^ R) (hKk : K ≤ 2 ^ k)
    (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p) (hbm : bmax ≤ 2 ^ bb) (hLℓ : L ≤ 2 ^ ℓ)
    (hTt : 1 / T ≤ 2 ^ t)
    (hd1 : remParDelta s0 n0 L K xa xb j T ≤ 1)
    (hdd : 1 / remParDelta s0 n0 L K xa xb j T ≤ 2 ^ dd) :
    1 / remParEta s0 n0 L K xa xb j T ≤
      2 ^ (ℓ + (k * (j + 1) + (p + 1) + (2 * p + 5) + R +
        ((bb + 4 + R) + (9100 + 4 * (dd + R) + (7700 + 5 * dd)) + 1)) + t + 4) := by
  have hmain := remParEta_ge_param s0 n0 L K xa xb j T hT hK hxab hL bmax hb hτ
  have hn0r : (1 : ℝ) ≤ n0 := by exact_mod_cast hn0
  have hn0pos : (0 : ℝ) < n0 := by linarith
  have hσ : 2 * (1 / (2 * (n0 : ℝ))) = 1 / n0 := by field_simp
  have hσ0 : 0 < 2 * (1 / (2 * (n0 : ℝ))) := by rw [hσ]; positivity
  have hσ1 : 2 * (1 / (2 * (n0 : ℝ))) ≤ 1 := by rw [hσ]; exact div_le_one_of_le₀ hn0r hn0pos.le
  have hδpos : 0 < remParDelta s0 n0 L K xa xb j T := by unfold remParDelta; positivity
  have hsR : ⌈lgu (2 * (1 / (2 * (n0 : ℝ))))⌉₊ ≤ R := by
    apply lgu_ceil_le _ hσ0
    rw [hσ]; simpa using (show (n0 : ℝ) ≤ 2 ^ R by exact_mod_cast hn0R)
  have hdR : ⌈lgu (remParDelta s0 n0 L K xa xb j T)⌉₊ ≤ dd := lgu_ceil_le _ hδpos dd hdd
  have hΓ0 : 0 ≤ Real.sqrt n0 / 2 := by positivity
  have hΓ : Real.sqrt n0 / 2 ≤ 2 ^ R := by
    have h1 : Real.sqrt n0 ≤ n0 := by
      rw [Real.sqrt_le_left hn0pos.le]; nlinarith
    have : (n0 : ℝ) ≤ 2 ^ R := by exact_mod_cast hn0R
    linarith
  have hFB := floorBBound_bits (1 / (2 * (n0 : ℝ))) (Real.sqrt n0 / 2) bmax K xa xb
    (remParDelta s0 n0 L K xa xb j T) j hσ0 hσ1 hδpos hd1 hK k p R bb hKk hxa hxb hxab hΓ0 hΓ hbm
  have hFB' : floorBBound (1 / (2 * (n0 : ℝ))) (Real.sqrt n0 / 2) bmax K xa xb
      (remParDelta s0 n0 L K xa xb j T) j ≤
      2 ^ (k * (j + 1) + (p + 1) + (2 * p + 5) + R +
        ((bb + 4 + R) + (9100 + 4 * (dd + R) + (7700 + 5 * dd)) + 1)) :=
    hFB.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  obtain ⟨X, hXdef⟩ : ∃ X : ℕ, X = k * (j + 1) + (p + 1) + (2 * p + 5) + R +
        ((bb + 4 + R) + (9100 + 4 * (dd + R) + (7700 + 5 * dd)) + 1) := ⟨_, rfl⟩
  rw [← hXdef] at hFB'
  rw [← hXdef]
  have hLr : (L : ℝ) ≤ 2 ^ ℓ := by exact_mod_cast hLℓ
  have hFB0 : 0 ≤ floorBBound (1 / (2 * (n0 : ℝ))) (Real.sqrt n0 / 2) bmax K xa xb
      (remParDelta s0 n0 L K xa xb j T) j := by
    unfold floorBBound
    have := mordellCoeffAmp_nonneg (2 * (1 / (2 * (n0 : ℝ)))) (remParDelta s0 n0 L K xa xb j T)
    have hY := mordellYmax_nonneg (2 * (1 / (2 * (n0 : ℝ)))) (remParDelta s0 n0 L K xa xb j T)
    have hs : 0 < Real.sqrt (2 * (1 / (2 * (n0 : ℝ)))) := Real.sqrt_pos.2 hσ0
    have hxw : 0 ≤ xb - xa := by linarith
    positivity
  have hden : L * (2 * floorBBound (1 / (2 * (n0 : ℝ))) (Real.sqrt n0 / 2) bmax K xa xb
      (remParDelta s0 n0 L K xa xb j T) j) + 1 ≤ 2 ^ (ℓ + X + 2) := by
    have h1 : (L : ℝ) * (2 * floorBBound (1 / (2 * (n0 : ℝ))) (Real.sqrt n0 / 2) bmax K xa xb
        (remParDelta s0 n0 L K xa xb j T) j) ≤ 2 ^ ℓ * (2 * 2 ^ X) :=
      mul_le_mul hLr (by linarith) (by positivity) (by positivity)
    have h2 : (1 : ℝ) ≤ 2 ^ (ℓ + X) := one_le_pow₀ (by norm_num)
    have e : (2 : ℝ) ^ (ℓ + X + 2) = 4 * 2 ^ (ℓ + X) := by rw [pow_add]; ring
    have e2 : (2 : ℝ) ^ ℓ * (2 * 2 ^ X) = 2 * 2 ^ (ℓ + X) := by rw [pow_add]; ring
    rw [e]; linarith
  have hpos : 0 < T / (4 * (L * (2 * floorBBound (1 / (2 * (n0 : ℝ))) (Real.sqrt n0 / 2) bmax K xa xb
      (remParDelta s0 n0 L K xa xb j T) j) + 1)) := by positivity
  calc 1 / remParEta s0 n0 L K xa xb j T ≤ 1 / (T / (4 * (L * (2 * floorBBound (1 / (2 * (n0 : ℝ)))
        (Real.sqrt n0 / 2) bmax K xa xb (remParDelta s0 n0 L K xa xb j T) j) + 1))) :=
        one_div_le_one_div_of_le hpos hmain
    _ = 4 * (L * (2 * floorBBound (1 / (2 * (n0 : ℝ))) (Real.sqrt n0 / 2) bmax K xa xb
        (remParDelta s0 n0 L K xa xb j T) j) + 1) * (1 / T) := by field_simp
    _ ≤ (4 * 2 ^ (ℓ + X + 2)) * 2 ^ t :=
        mul_le_mul (by linarith) hTt (by positivity) (by positivity)
    _ = 2 ^ (ℓ + X + t + 4) := by
        rw [show ℓ + X + t + 4 = (ℓ + X + 2) + t + 2 by omega, pow_add, pow_add]; norm_num; ring

/-- **Polylog δ.** `1/δ ≤ 2^(ℓ + k(j+1) + p + R + t + 5)`. -/
theorem remParDelta_bits (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) (T : ℝ) (hT : 0 < T)
    (hK : 0 ≤ K) (hxab : xa ≤ xb) (hL : 0 < schedLens s0 n0 L)
    (R k p ℓ t : ℕ) (hn0 : 1 ≤ n0) (hn0R : n0 ≤ 2 ^ R) (hKk : K ≤ 2 ^ k)
    (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p) (hLℓ : L ≤ 2 ^ ℓ) (hTt : 1 / T ≤ 2 ^ t) :
    1 / remParDelta s0 n0 L K xa xb j T ≤ 2 ^ (ℓ + k * (j + 1) + p + R + t + 5) := by
  have hmain := remParDelta_ge_poly' s0 n0 L K xa xb j T hT hK hxab hL
  have hn0r : (1 : ℝ) ≤ n0 := by exact_mod_cast hn0
  have hn0pos : (0 : ℝ) < n0 := by linarith
  have hΓ0 : 0 ≤ Real.sqrt n0 / 2 := by positivity
  have hΓ : Real.sqrt n0 / 2 ≤ 2 ^ R := by
    have h1 : Real.sqrt n0 ≤ n0 := by
      rw [Real.sqrt_le_left hn0pos.le]; nlinarith
    have : (n0 : ℝ) ≤ 2 ^ R := by exact_mod_cast hn0R
    linarith
  have hKj : K ^ j * K ≤ 2 ^ (k * (j + 1)) := by
    rw [← pow_succ, pow_mul]
    exact pow_le_pow_left₀ hK hKk _
  have hw : xb - xa ≤ 2 ^ (p + 1) := by
    have h1 := le_abs_self xb; have h2 := neg_abs_le xa
    rw [pow_succ]; linarith
  have hxw : 0 ≤ xb - xa := by linarith
  have hmid : K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)) ≤ 2 ^ (k * (j + 1)) * (2 ^ (p + 1) * 2 ^ R) :=
    mul_le_mul hKj (mul_le_mul hw hΓ hΓ0 (by positivity)) (by positivity) (by positivity)
  have hLr : (L : ℝ) ≤ 2 ^ ℓ := by exact_mod_cast hLℓ
  have hden : (L : ℝ) * (2 * (K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)))) + 1 ≤
      2 ^ (ℓ + k * (j + 1) + p + R + 3) := by
    have h1 : (L : ℝ) * (2 * (K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)))) ≤
        2 ^ ℓ * (2 * (2 ^ (k * (j + 1)) * (2 ^ (p + 1) * 2 ^ R))) :=
      mul_le_mul hLr (by linarith) (by positivity) (by positivity)
    have e1 : (2 : ℝ) ^ ℓ * (2 * (2 ^ (k * (j + 1)) * (2 ^ (p + 1) * 2 ^ R))) =
        2 ^ (ℓ + k * (j + 1) + p + R + 2) := by
      rw [show ℓ + k * (j + 1) + p + R + 2 = ℓ + (k * (j + 1) + (p + 1 + R) + 1) by omega]
      simp only [pow_add, pow_succ]; ring
    have h2 : (1 : ℝ) ≤ 2 ^ (ℓ + k * (j + 1) + p + R + 2) := one_le_pow₀ (by norm_num)
    have e2 : (2 : ℝ) ^ (ℓ + k * (j + 1) + p + R + 3) = 2 * 2 ^ (ℓ + k * (j + 1) + p + R + 2) := by
      rw [pow_succ]; ring
    rw [e2]; linarith
  have hpos : 0 < T / (4 * ((L : ℝ) * (2 * (K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)))) + 1)) := by
    positivity
  calc 1 / remParDelta s0 n0 L K xa xb j T ≤ 1 / (T / (4 * ((L : ℝ) * (2 * (K ^ j * K *
        ((xb - xa) * (Real.sqrt n0 / 2)))) + 1))) := one_div_le_one_div_of_le hpos hmain
    _ = 4 * ((L : ℝ) * (2 * (K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)))) + 1) * (1 / T) := by
        field_simp
    _ ≤ (4 * 2 ^ (ℓ + k * (j + 1) + p + R + 3)) * 2 ^ t :=
        mul_le_mul (by linarith) hTt (by positivity) (by positivity)
    _ = 2 ^ (ℓ + k * (j + 1) + p + R + t + 5) := by
        rw [show ℓ + k * (j + 1) + p + R + t + 5 = (ℓ + k * (j + 1) + p + R + 3) + t + 2 by omega,
          pow_add, pow_add]; norm_num; ring

end ThreeTen
end DirichletDivisor
