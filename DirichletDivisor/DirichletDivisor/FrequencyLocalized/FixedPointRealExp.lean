module

public import DirichletDivisor.FrequencyLocalized.FixedPointHorner

@[expose] public section

set_option linter.style.whitespace false

/-!
# Certified real exponential in Gaussian fixed point

The same rounded Horner chain used for exp(i t) evaluates exp(t) on the
unit interval: the input is a real fixed-point value rather than a purely
imaginary one. This is the scalar exponential primitive needed for the
positive Gevrey bump exp(-1/(1-u²)).
-/

namespace DirichletDivisor
namespace ThreeTen
namespace GFx

/-- Fixed-point exp(T/2^p) for an integer numerator in the unit range. -/
def expReal (p : ℕ) (T : ℤ) : GFx :=
  horner p ⟨T, 0⟩ (expCoeff p) (p + 4)

/-- The real fixed-point input has the expected complex value. -/
theorem val_realInput (p : ℕ) (T : ℤ) :
    val p ⟨T, 0⟩ = (((T : ℝ) / 2 ^ p : ℝ) : ℂ) := by
  apply Complex.ext
  · simp only [val, Complex.ofReal_re]
  · simp only [val, Complex.ofReal_im, Int.cast_zero, zero_div]

/-- Accuracy of n Horner steps for exp(T/2^p). -/
theorem expReal_error_aux (p n : ℕ) (hn : 0 < n) (T : ℤ)
    (hT : |(T : ℝ)| ≤ 2 ^ p) :
    ‖val p (horner p ⟨T, 0⟩ (expCoeff p) n) -
        Complex.exp ((((T : ℝ) / 2 ^ p : ℝ) : ℂ))‖ ≤
      ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) +
        n * (1 / 2 ^ (p + 1) + 1 / 2 ^ p) := by
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have hval : val p ⟨T, 0⟩ =
      (((T : ℝ) / 2 ^ p : ℝ) : ℂ) := val_realInput p T
  have hx : ‖(((T : ℝ) / 2 ^ p : ℝ) : ℂ)‖ ≤ 1 := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_div, abs_of_pos hD,
      div_le_one hD]
    exact hT
  have hz : ‖val p ⟨T, 0⟩‖ ≤ 1 := by rw [hval]; exact hx
  have hη : ‖val p ⟨T, 0⟩ -
      (((T : ℝ) / 2 ^ p : ℝ) : ℂ)‖ ≤ 0 := by
    rw [hval, sub_self]
    simp
  have h1 := horner_error p ⟨T, 0⟩
    ((((T : ℝ) / 2 ^ p : ℝ) : ℂ)) hz hx 0
    (1 / 2 ^ (p + 1)) 1 hη n (expCoeff p) invFact
    (fun k => expCoeff_error p k)
    (fun k => norm_inv_factorial_le k)
  have h2 := Complex.exp_bound hx hn
  rw [hornerC_invFact] at h1
  have hpow : ‖(((T : ℝ) / 2 ^ p : ℝ) : ℂ)‖ ^ n ≤ 1 :=
    pow_le_one₀ (norm_nonneg _) hx
  have hQ : 0 ≤
      ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) := by
    positivity
  have h3 :
      ‖(((T : ℝ) / 2 ^ p : ℝ) : ℂ)‖ ^ n *
          ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) ≤
        ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) := by
    calc
      _ ≤ 1 *
          ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) :=
        mul_le_mul_of_nonneg_right hpow hQ
      _ = _ := one_mul _
  have h4 := tri3 _ _ _ _ _ h1 (h2.trans h3)
  linarith

/-- Certified real exponential: for |T|≤2^p, expReal p T is within
2(p+4)/2^p of exp(T/2^p). -/
theorem expReal_error (p : ℕ) (T : ℤ)
    (hT : |(T : ℝ)| ≤ 2 ^ p) :
    ‖val p (expReal p T) -
        (Real.exp ((T : ℝ) / 2 ^ p) : ℂ)‖ ≤
      2 * ((p : ℝ) + 4) / 2 ^ p := by
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have hn : 0 < p + 4 := by omega
  have h := expReal_error_aux p (p + 4) hn T hT
  unfold expReal
  rw [Complex.ofReal_exp]
  refine le_trans h ?_
  have h2n : (2 : ℝ) ^ (p + 4) ≤ ((p + 4).factorial : ℝ) := by
    exact_mod_cast two_pow_le_factorial (p + 4) (by omega)
  have hn1 : (1 : ℝ) ≤ ((p + 4 : ℕ) : ℝ) := by
    exact_mod_cast hn
  have hF : (0 : ℝ) < ((p + 4).factorial : ℝ) := by
    exact_mod_cast Nat.factorial_pos _
  have hQ :
      (((p + 4).succ : ℕ) : ℝ) *
          (((p + 4).factorial : ℝ) * ((p + 4 : ℕ) : ℝ))⁻¹ ≤
        1 / (8 * 2 ^ p) := by
    rw [← div_eq_mul_inv, div_le_div_iff₀ (by positivity) (by positivity)]
    have hp : (0 : ℝ) ≤ (p : ℝ) := Nat.cast_nonneg p
    have h1 :
        (((p + 4).succ : ℕ) : ℝ) ≤ 2 * ((p + 4 : ℕ) : ℝ) := by
      push_cast
      linarith
    have h3 : (8 : ℝ) * 2 ^ p = 2 ^ (p + 4) / 2 := by
      rw [pow_add]
      ring
    rw [one_mul, h3]
    have hf0 : (0 : ℝ) ≤ ((p + 4).factorial : ℝ) := hF.le
    nlinarith [mul_le_mul_of_nonneg_right h1 hf0,
      mul_le_mul_of_nonneg_left h2n
        (Nat.cast_nonneg (α := ℝ) (p + 4).succ)]
  have e3 :
      ((p + 4 : ℕ) : ℝ) * (1 / 2 ^ (p + 1) + 1 / 2 ^ p) =
        (3 / 2 * ((p + 4 : ℕ) : ℝ)) / 2 ^ p := by
    rw [pow_succ]
    first | (field_simp; ring) | field_simp
  have e4 : (1 : ℝ) / (8 * 2 ^ p) = (1 / 8) / 2 ^ p := by
    ring
  have e5 :
      2 * ((p : ℝ) + 4) / 2 ^ p =
        (2 * ((p + 4 : ℕ) : ℝ)) / 2 ^ p := by
    push_cast
    ring
  rw [e5]
  calc
    _ ≤ 1 / (8 * 2 ^ p) +
        ((p + 4 : ℕ) : ℝ) *
          (1 / 2 ^ (p + 1) + 1 / 2 ^ p) := by
      exact add_le_add hQ le_rfl
    _ = (1 / 8 + 3 / 2 * ((p + 4 : ℕ) : ℝ)) / 2 ^ p := by
      rw [e3, e4, add_div]
    _ ≤ (2 * ((p + 4 : ℕ) : ℝ)) / 2 ^ p := by
      rw [div_le_div_iff_of_pos_right hD]
      linarith



/-- Repeated rounded squaring. The scale is held fixed throughout. -/
def squareN (q : ℕ) (n : ℕ) (u : GFx) : GFx :=
  Nat.rec u (fun _ v => mulR q v v) n

/-- Error recurrence for n rounded squarings of a value whose target has
norm at most one. -/
noncomputable def realExpSquareError (q : ℕ) (e : ℝ) : ℕ → ℝ
  | 0 => e
  | n + 1 => 1 / 2 ^ q +
      (2 + realExpSquareError q e n) * realExpSquareError q e n

theorem realExpSquareError_nonneg (q : ℕ) (e : ℝ) (he : 0 ≤ e) :
    ∀ n : ℕ, 0 ≤ realExpSquareError q e n
  | 0 => by simp [realExpSquareError, he]
  | n + 1 => by
      simp only [realExpSquareError]
      have hn := realExpSquareError_nonneg q e he n
      positivity

/-- One rounded square against any target in the closed unit disk.
This is the norm-at-most-one version of the phase-specific lemma in
FixedPointExpWide. -/
theorem mulR_self_error_of_norm_le_one
    (q : ℕ) (u : GFx) (w : ℂ) (e : ℝ)
    (hw : ‖w‖ ≤ 1) (he0 : 0 ≤ e)
    (he : ‖val q u - w‖ ≤ e) :
    ‖val q (mulR q u u) - w ^ 2‖ ≤
      1 / 2 ^ q + (2 + e) * e := by
  have hround := mulR_error q u u
  have hu : ‖val q u‖ ≤ 1 + e := by
    calc
      ‖val q u‖ = ‖w + (val q u - w)‖ := by congr 1; ring
      _ ≤ ‖w‖ + ‖val q u - w‖ := norm_add_le _ _
      _ ≤ 1 + e := by linarith
  have hsum : ‖val q u + w‖ ≤ 2 + e := by
    calc
      ‖val q u + w‖ ≤ ‖val q u‖ + ‖w‖ := norm_add_le _ _
      _ ≤ 2 + e := by linarith
  have hprod :
      ‖val q u * val q u - w ^ 2‖ ≤ (2 + e) * e := by
    have hfac : val q u * val q u - w ^ 2 =
        (val q u - w) * (val q u + w) := by ring
    rw [hfac, norm_mul]
    calc
      ‖val q u - w‖ * ‖val q u + w‖ ≤ e * (2 + e) :=
        mul_le_mul he hsum (norm_nonneg _) he0
      _ = (2 + e) * e := by ring
  calc
    ‖val q (mulR q u u) - w ^ 2‖
        ≤ ‖val q (mulR q u u) - val q u * val q u‖ +
            ‖val q u * val q u - w ^ 2‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q + (2 + e) * e :=
      add_le_add hround hprod

/-- Repeated squaring propagates an initial absolute error by the explicit
recurrence e ↦ 2^-q + (2+e)e. -/
theorem squareN_error
    (q n : ℕ) (u : GFx) (w : ℂ) (e : ℝ)
    (hw : ‖w‖ ≤ 1) (he0 : 0 ≤ e)
    (h0 : ‖val q u - w‖ ≤ e) :
    ‖val q (squareN q n u) - w ^ (2 ^ n)‖ ≤
      realExpSquareError q e n := by
  induction n with
  | zero =>
      simpa [squareN, realExpSquareError] using h0
  | succ n ih =>
      have henonneg := realExpSquareError_nonneg q e he0 n
      have hwpow : ‖w ^ (2 ^ n)‖ ≤ 1 := by
        rw [norm_pow]
        exact pow_le_one₀ (norm_nonneg _) hw
      have hstep := mulR_self_error_of_norm_le_one
        q (squareN q n u) (w ^ (2 ^ n))
        (realExpSquareError q e n) hwpow henonneg ih
      have hpow : 2 ^ (n + 1) = 2 ^ n * 2 := pow_succ 2 n
      have hsq : squareN q (n + 1) u = mulR q (squareN q n u) (squareN q n u) := rfl
      have hr : realExpSquareError q e (n + 1) =
          1 / 2 ^ q + (2 + realExpSquareError q e n) * realExpSquareError q e n := by
        simp only [realExpSquareError]
        try ring
      rw [hsq, hpow, pow_mul, hr]
      exact hstep

/-- A real negative exponential can be evaluated outside the unit interval
by taking a small exponent and repeatedly squaring. The theorem keeps the
working precision q and the number of range-reduction bits k explicit. -/
def expRealWide (q k : ℕ) (T : ℤ) : GFx :=
  squareN q k (expReal q T)

theorem expRealWide_error
    (q k : ℕ) (T : ℤ)
    (hT : |(T : ℝ)| ≤ 2 ^ q)
    (hTneg : (T : ℤ) ≤ 0) :
    ‖val q (expRealWide q k T) -
        Complex.exp (((T : ℝ) / 2 ^ q : ℝ) : ℂ) ^ (2 ^ k)‖ ≤
      realExpSquareError q
        (2 * ((q : ℝ) + 4) / 2 ^ q) k := by
  let w : ℂ := Complex.exp ((((T : ℝ) / 2 ^ q : ℝ) : ℂ))
  have hw : ‖w‖ ≤ 1 := by
    dsimp [w]
    rw [Complex.norm_exp]
    simp only [Complex.ofReal_re]
    apply Real.exp_le_one_iff.mpr
    exact div_nonpos_of_nonpos_of_nonneg (by exact_mod_cast hTneg)
      (by positivity)
  have h0 :
      ‖val q (expReal q T) - w‖ ≤
        2 * ((q : ℝ) + 4) / 2 ^ q := by
    have h := expReal_error q T hT
    rw [Complex.ofReal_exp] at h
    exact h
  simpa [expRealWide, w] using
    (squareN_error q k (expReal q T) w
      (2 * ((q : ℝ) + 4) / 2 ^ q) hw (by positivity) h0)




/-- A coarse closed form for the repeated-squaring error. If the total
budget 4^k (e + 2^-q) is at most one, the error after n≤k squarings
is at most 4^n (e + 2^-q). -/
theorem realExpSquareError_le_four_pow
    (q k : ℕ) (e : ℝ) (he : 0 ≤ e)
    (hbudget : (4 : ℝ) ^ k * (e + 1 / 2 ^ q) ≤ 1) :
    ∀ n ≤ k,
      realExpSquareError q e n ≤
        (4 : ℝ) ^ n * (e + 1 / 2 ^ q) := by
  let A : ℝ := e + 1 / 2 ^ q
  have hA : 0 ≤ A := by dsimp [A]; positivity
  have hpowOne (n : ℕ) : (1 : ℝ) ≤ (4 : ℝ) ^ n :=
    one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 4)
  have hpowMono {n : ℕ} (hn : n ≤ k) :
      (4 : ℝ) ^ n ≤ (4 : ℝ) ^ k := by
    have h := Real.rpow_le_rpow_of_exponent_le
      (by norm_num : (1 : ℝ) ≤ 4)
      (show (n : ℝ) ≤ (k : ℝ) by exact_mod_cast hn)
    simpa only [Real.rpow_natCast] using h
  have hrec :
      ∀ n ≤ k,
        realExpSquareError q e n ≤ (4 : ℝ) ^ n * A := by
    intro n
    induction n with
    | zero =>
        intro _
        dsimp [A]
        simp [realExpSquareError]
        try linarith
    | succ n ih =>
        intro hnk
        have hnk' : n ≤ k := le_trans (Nat.le_succ n) hnk
        have hen := ih hnk'
        have hsmall :
            realExpSquareError q e n ≤ 1 := by
          calc
            realExpSquareError q e n ≤ (4 : ℝ) ^ n * A := hen
            _ ≤ (4 : ℝ) ^ k * A :=
              mul_le_mul_of_nonneg_right (hpowMono hnk') hA
            _ ≤ 1 := by simpa [A] using hbudget
        have hen0 := realExpSquareError_nonneg q e he n
        have hc_le : (1 / 2 ^ q : ℝ) ≤ (4 : ℝ) ^ n * A := by
          calc
            (1 / 2 ^ q : ℝ) ≤ A := by dsimp [A]; linarith
            _ = 1 * A := by ring
            _ ≤ (4 : ℝ) ^ n * A :=
              mul_le_mul_of_nonneg_right (hpowOne n) hA
        calc
          realExpSquareError q e (n + 1)
              = 1 / 2 ^ q +
                  (2 + realExpSquareError q e n) *
                    realExpSquareError q e n := by
                      simp [realExpSquareError]
          _ ≤ 1 / 2 ^ q +
                3 * realExpSquareError q e n := by
                  have hn0 := realExpSquareError_nonneg q e he n
                  nlinarith [hsmall]
          _ ≤ (4 : ℝ) ^ n * A + 3 * ((4 : ℝ) ^ n * A) :=
            add_le_add hc_le (mul_le_mul_of_nonneg_left hen (by norm_num))
          _ = (4 : ℝ) ^ (n + 1) * A := by
            rw [pow_succ]
            ring
  intro n hn
  simpa [A] using hrec n hn

/-- Precision corollary for the range-reduced real exponential. The
working-precision condition is explicit: the initial Horner error plus one
rounding unit, amplified by 4^k, must fit in the requested 2^-p budget. -/
theorem expRealWide_error_le
    (p q k : ℕ) (T : ℤ)
    (hT : |(T : ℝ)| ≤ 2 ^ q)
    (hTneg : (T : ℤ) ≤ 0)
    (hbudget :
      (4 : ℝ) ^ k * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ p) :
    ‖val q (expRealWide q k T) -
        Complex.exp (((T : ℝ) / 2 ^ q : ℝ) : ℂ) ^ (2 ^ k)‖ ≤
      1 / 2 ^ p := by
  let e : ℝ := 2 * ((q : ℝ) + 4) / 2 ^ q
  have he : 0 ≤ e := by dsimp [e]; positivity
  have hbudget' :
      (4 : ℝ) ^ k * (e + 1 / 2 ^ q) ≤ 1 / (2 : ℝ) ^ p := by
    have hsum :
        e + 1 / 2 ^ q =
          (2 * ((q : ℝ) + 4) + 1) / (2 : ℝ) ^ q := by
      dsimp [e]
      ring
    rw [hsum]
    have hD : (0 : ℝ) < (2 : ℝ) ^ q := by positivity
    calc
      (4 : ℝ) ^ k *
          ((2 * ((q : ℝ) + 4) + 1) / (2 : ℝ) ^ q)
        = ((4 : ℝ) ^ k * (2 * ((q : ℝ) + 4) + 1)) /
            (2 : ℝ) ^ q := by ring
      _ ≤ ((2 : ℝ) ^ q / (2 : ℝ) ^ p) / (2 : ℝ) ^ q :=
        div_le_div_of_nonneg_right hbudget (le_of_lt hD)
      _ = 1 / (2 : ℝ) ^ p := by
        field_simp
  have hbudgetUnit :
      (4 : ℝ) ^ k * (e + 1 / 2 ^ q) ≤ 1 := by
    calc
      (4 : ℝ) ^ k * (e + 1 / 2 ^ q) ≤ 1 / (2 : ℝ) ^ p := hbudget'
      _ ≤ 1 := by
        have hp : (1 : ℝ) ≤ (2 : ℝ) ^ p := one_le_pow₀ (by norm_num)
        exact (div_le_one (by positivity)).mpr hp
  have hrec := realExpSquareError_le_four_pow q k e he hbudgetUnit
  have h := expRealWide_error q k T hT hTneg
  have herror :
      realExpSquareError q e k ≤ 1 / 2 ^ p := by
    calc
      realExpSquareError q e k ≤
          (4 : ℝ) ^ k * (e + 1 / 2 ^ q) := hrec k le_rfl
      _ ≤ 1 / 2 ^ p := hbudget'
  exact h.trans (by simpa [e] using herror)


end GFx
end ThreeTen
end DirichletDivisor
