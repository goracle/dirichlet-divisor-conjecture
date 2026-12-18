module

public import DirichletDivisor.FrequencyLocalized.FixedPointArith

@[expose] public section

set_option linter.style.whitespace false

/-!
# Fixed-point Horner evaluation with rounding-error bounds, and a certified `exp(i t)`

`GFx.horner p z c n` evaluates `∑_{k<n} c k · z^k` by Horner's rule, using only the integer
operations of `FixedPointArith` (exact additions, one rounded multiplication per step).  Each
rounded multiplication has *absolute* error `≤ 2^{-p}` independent of magnitude
(`mulR_error`), so no growth bookkeeping is needed for the accuracy proof:

  `‖val(horner z c n) − ∑ c₀ k x^k‖ ≤ n(δ + 2^{-p}) + η B n²`

when the coefficients are within `δ` of `c₀ k` (`‖c₀ k‖ ≤ B`), the argument is within `η` of `x`,
and `‖x‖, ‖val z‖ ≤ 1`.

Instantiated at `c₀ k = 1/k!` and `x = i t`, this gives a certified complex exponential on
`|t| ≤ 1` with error `≤ 2(p+4)/2^p` from `p + 4` Horner steps (`expI_error`).
-/

namespace DirichletDivisor
namespace ThreeTen
namespace GFx

/-- Fixed-point zero. -/
def gzero : GFx := ⟨0, 0⟩

theorem val_gzero (p : ℕ) : val p gzero = 0 := by
  apply Complex.ext <;> simp [val, gzero]

/-- Round `x / d` to the nearest integer (`d > 0`). -/
def rdivG (x d : ℤ) : ℤ := (2 * x + d) / (2 * d)

theorem rdivG_error (x d : ℤ) (hd : 0 < d) :
    |((rdivG x d : ℤ) : ℝ) - (x : ℝ) / (d : ℝ)| ≤ 1 / 2 := by
  unfold rdivG
  have hd2 : (0 : ℤ) < 2 * d := by omega
  have h1 := Int.emod_def (2 * x + d) (2 * d)
  have h2 := Int.emod_nonneg (2 * x + d) hd2.ne'
  have h3 := Int.emod_lt_of_pos (2 * x + d) hd2
  generalize (2 * x + d) / (2 * d) = q at *
  generalize (2 * x + d) % (2 * d) = r at *
  have hdr : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
  have e1 : (r : ℝ) = 2 * (x : ℝ) + d - 2 * d * (q : ℝ) := by exact_mod_cast h1
  have h2' : (0 : ℝ) ≤ r := by exact_mod_cast h2
  have h3' : (r : ℝ) < 2 * d := by exact_mod_cast h3
  have hx : (x : ℝ) = ((r : ℝ) - d + 2 * d * q) / 2 := by linarith
  have key : (q : ℝ) - (x : ℝ) / d = 1 / 2 - (r : ℝ) / (2 * d) := by
    rw [hx]
    first | (field_simp; ring) | field_simp
  have hr0 : 0 ≤ (r : ℝ) / (2 * d) := div_nonneg h2' (by positivity)
  have hr1 : (r : ℝ) / (2 * d) < 1 := (div_lt_one (by positivity)).2 h3'
  rw [key, abs_le]
  constructor <;> linarith

/-- Horner evaluation in fixed point: `∑_{k<n} c k · z^k`. -/
def horner (p : ℕ) (z : GFx) : (ℕ → GFx) → ℕ → GFx
  | _, 0 => gzero
  | c, n + 1 => add (c 0) (mulR p z (horner p z (fun k => c (k + 1)) n))

/-- Exact Horner evaluation. -/
noncomputable def hornerC (x : ℂ) : (ℕ → ℂ) → ℕ → ℂ
  | _, 0 => 0
  | c, n + 1 => c 0 + x * hornerC x (fun k => c (k + 1)) n

theorem hornerC_eq (x : ℂ) : ∀ (n : ℕ) (c : ℕ → ℂ),
    hornerC x c n = ∑ k ∈ Finset.range n, c k * x ^ k
  | 0, c => by simp [hornerC]
  | n + 1, c => by
      have ih : hornerC x (fun k => c (k + 1)) n =
          ∑ k ∈ Finset.range n, c (k + 1) * x ^ k :=
        hornerC_eq x n (fun k => c (k + 1))
      have h2 : ∑ k ∈ Finset.range (n + 1), c k * x ^ k =
          ∑ k ∈ Finset.range n, c (k + 1) * x ^ (k + 1) + c 0 * x ^ 0 :=
        Finset.sum_range_succ' (fun k => c k * x ^ k) n
      have hs : ∑ k ∈ Finset.range n, x * (c (k + 1) * x ^ k) =
          ∑ k ∈ Finset.range n, c (k + 1) * x ^ (k + 1) :=
        Finset.sum_congr rfl (fun k _ => by ring)
      show c 0 + x * hornerC x (fun k => c (k + 1)) n = _
      rw [ih, h2, Finset.mul_sum, hs]
      ring

theorem norm_hornerC_le (x : ℂ) (hx : ‖x‖ ≤ 1) (B : ℝ) : ∀ (n : ℕ) (c : ℕ → ℂ),
    (∀ k, ‖c k‖ ≤ B) → ‖hornerC x c n‖ ≤ n * B
  | 0, c, _ => by simp [hornerC]
  | n + 1, c, hc => by
      show ‖c 0 + x * hornerC x (fun k => c (k + 1)) n‖ ≤ ((n + 1 : ℕ) : ℝ) * B
      have ih := norm_hornerC_le x hx B n (fun k => c (k + 1)) (fun k => hc (k + 1))
      have h0 := hc 0
      have h1 : ‖x * hornerC x (fun k => c (k + 1)) n‖ ≤ n * B := by
        rw [norm_mul]
        calc ‖x‖ * ‖hornerC x (fun k => c (k + 1)) n‖ ≤ 1 * (n * B) :=
              mul_le_mul hx ih (norm_nonneg _) zero_le_one
          _ = n * B := one_mul _
      have h2 := norm_add_le (c 0) (x * hornerC x (fun k => c (k + 1)) n)
      push_cast
      linarith

/-- One Horner step. -/
theorem horner_step (p : ℕ) (z a H' : GFx) (x a0 H : ℂ) (hz : ‖val p z‖ ≤ 1)
    (δ η e m : ℝ) (ha : ‖val p a - a0‖ ≤ δ) (hη : ‖val p z - x‖ ≤ η)
    (he : ‖val p H' - H‖ ≤ e) (hH : ‖H‖ ≤ m) :
    ‖val p (add a (mulR p z H')) - (a0 + x * H)‖ ≤ δ + 1 / 2 ^ p + e + η * m := by
  have hm := mulR_error p z H'
  have hdec : val p (add a (mulR p z H')) - (a0 + x * H) =
      (val p a - a0) + (val p (mulR p z H') - val p z * val p H') +
        (val p z * (val p H' - H) + (val p z - x) * H) := by
    rw [val_add]
    ring
  rw [hdec]
  have h1 : ‖val p z * (val p H' - H)‖ ≤ e := by
    rw [norm_mul]
    calc ‖val p z‖ * ‖val p H' - H‖ ≤ 1 * e :=
          mul_le_mul hz he (norm_nonneg _) zero_le_one
      _ = e := one_mul e
  have h2 : ‖(val p z - x) * H‖ ≤ η * m := by
    rw [norm_mul]
    exact mul_le_mul hη hH (norm_nonneg _) ((norm_nonneg _).trans hη)
  have key : ∀ a1 a2 a3 a4 : ℂ,
      ‖a1 + a2 + (a3 + a4)‖ ≤ ‖a1‖ + ‖a2‖ + (‖a3‖ + ‖a4‖) := by
    intro a1 a2 a3 a4
    exact (norm_add_le _ _).trans
      (add_le_add (norm_add_le _ _) (norm_add_le _ _))
  refine (key _ _ _ _).trans ?_
  linarith

/-- **Horner error.** -/
theorem horner_error (p : ℕ) (z : GFx) (x : ℂ) (hz : ‖val p z‖ ≤ 1) (hx : ‖x‖ ≤ 1)
    (η δ B : ℝ) (hη : ‖val p z - x‖ ≤ η) :
    ∀ (n : ℕ) (c : ℕ → GFx) (c0 : ℕ → ℂ), (∀ k, ‖val p (c k) - c0 k‖ ≤ δ) →
      (∀ k, ‖c0 k‖ ≤ B) →
      ‖val p (horner p z c n) - hornerC x c0 n‖ ≤
        n * (δ + 1 / 2 ^ p) + η * B * (n : ℝ) ^ 2 := by
  intro n
  induction n with
  | zero =>
      intro c c0 _ _
      show ‖val p gzero - 0‖ ≤ _
      rw [val_gzero]
      simp
  | succ n ih =>
      intro c c0 hc hB
      have hη0 : 0 ≤ η := (norm_nonneg _).trans hη
      have hB0 : 0 ≤ B := (norm_nonneg _).trans (hB 0)
      have e := ih (fun k => c (k + 1)) (fun k => c0 (k + 1)) (fun k => hc (k + 1))
        (fun k => hB (k + 1))
      have hHn := norm_hornerC_le x hx B n (fun k => c0 (k + 1)) (fun k => hB (k + 1))
      have hs := horner_step p z (c 0) (horner p z (fun k => c (k + 1)) n) x (c0 0)
        (hornerC x (fun k => c0 (k + 1)) n) hz δ η _ _ (hc 0) hη e hHn
      have hηB : 0 ≤ η * B := mul_nonneg hη0 hB0
      have hs' : ‖val p (horner p z c (n + 1)) - hornerC x c0 (n + 1)‖ ≤
          δ + 1 / 2 ^ p + (n * (δ + 1 / 2 ^ p) + η * B * (n : ℝ) ^ 2) + η * (n * B) := hs
      push_cast
      nlinarith [mul_nonneg hηB (Nat.cast_nonneg (α := ℝ) n), hηB]

/-! ### The complex exponential on `|t| ≤ 1` -/

/-- Rounded Taylor coefficient `1/k!`. -/
def expCoeff (p k : ℕ) : GFx := ⟨rdivG ((2 : ℤ) ^ p) (k.factorial : ℤ), 0⟩

/-- `exp(i T / 2^p)` for an integer `T` with `|T| ≤ 2^p`, from `p + 4` Horner steps. -/
def expI (p : ℕ) (T : ℤ) : GFx := horner p ⟨0, T⟩ (expCoeff p) (p + 4)

theorem expCoeff_error (p k : ℕ) :
    ‖val p (expCoeff p k) - ((k.factorial : ℂ))⁻¹‖ ≤ 1 / 2 ^ (p + 1) := by
  have hk : (0 : ℤ) < (k.factorial : ℤ) := by exact_mod_cast Nat.factorial_pos k
  have h0 := rdivG_error ((2 : ℤ) ^ p) (k.factorial : ℤ) hk
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have hF : (0 : ℝ) < (k.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos k
  show ‖val p ⟨rdivG ((2 : ℤ) ^ p) (k.factorial : ℤ), 0⟩ - ((k.factorial : ℂ))⁻¹‖ ≤ _
  generalize rdivG ((2 : ℤ) ^ p) (k.factorial : ℤ) = R at h0 ⊢
  push_cast at h0
  have hc : ((k.factorial : ℂ))⁻¹ = (((k.factorial : ℝ)⁻¹ : ℝ) : ℂ) := by
    rw [Complex.ofReal_inv, Complex.ofReal_natCast]
  have e : val p ⟨R, 0⟩ - ((k.factorial : ℂ))⁻¹ =
      (((R : ℝ) / 2 ^ p - (k.factorial : ℝ)⁻¹ : ℝ) : ℂ) := by
    rw [hc]
    apply Complex.ext <;>
      simp only [val, Complex.sub_re, Complex.sub_im, Complex.ofReal_re, Complex.ofReal_im] <;>
      simp
  rw [e, Complex.norm_real, Real.norm_eq_abs]
  have e2 : (R : ℝ) / 2 ^ p - (k.factorial : ℝ)⁻¹ =
      ((R : ℝ) - 2 ^ p / (k.factorial : ℝ)) / 2 ^ p := by
    field_simp
  rw [e2, abs_div, abs_of_pos hD]
  calc |(R : ℝ) - 2 ^ p / (k.factorial : ℝ)| / 2 ^ p ≤ 1 / 2 / 2 ^ p := by gcongr
    _ = 1 / 2 ^ (p + 1) := by rw [pow_succ]; field_simp

/-- The exact Taylor coefficient `1/k!`. -/
noncomputable def invFact (k : ℕ) : ℂ := ((k.factorial : ℂ))⁻¹

theorem hornerC_invFact (x : ℂ) (n : ℕ) :
    hornerC x invFact n = ∑ m ∈ Finset.range n, x ^ m / m.factorial := by
  rw [hornerC_eq]
  apply Finset.sum_congr rfl
  intro k _
  simp only [invFact]
  rw [inv_mul_eq_div]

theorem norm_inv_factorial_le (k : ℕ) : ‖((k.factorial : ℂ))⁻¹‖ ≤ 1 := by
  rw [norm_inv, Complex.norm_natCast]
  exact inv_le_one_of_one_le₀ (by exact_mod_cast Nat.factorial_pos k)

theorem two_pow_le_factorial (n : ℕ) (hn : 4 ≤ n) : 2 ^ n ≤ n.factorial := by
  induction n, hn using Nat.le_induction with
  | base => norm_num [Nat.factorial]
  | succ n hn ih =>
      rw [pow_succ, Nat.factorial_succ]
      calc 2 ^ n * 2 ≤ n.factorial * 2 := Nat.mul_le_mul_right 2 ih
        _ ≤ n.factorial * (n + 1) := Nat.mul_le_mul_left _ (by omega)
        _ = (n + 1) * n.factorial := Nat.mul_comm _ _

theorem tri3 (a S E : ℂ) (e1 e2 : ℝ) (h1 : ‖a - S‖ ≤ e1) (h2 : ‖E - S‖ ≤ e2) :
    ‖a - E‖ ≤ e1 + e2 := by
  have e : a - E = (a - S) - (E - S) := by ring
  rw [e]
  exact (norm_sub_le _ _).trans (add_le_add h1 h2)

/-- Accuracy of `n` Horner steps for `exp(i T/2^p)`. -/
theorem expI_error_aux (p n : ℕ) (hn : 0 < n) (T : ℤ) (hT : |(T : ℝ)| ≤ 2 ^ p) :
    ‖val p (horner p ⟨0, T⟩ (expCoeff p) n) -
        Complex.exp (Complex.I * (((T : ℝ) / 2 ^ p : ℝ) : ℂ))‖ ≤
      ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) +
        n * (1 / 2 ^ (p + 1) + 1 / 2 ^ p) := by
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have hval : val p ⟨0, T⟩ = Complex.I * (((T : ℝ) / 2 ^ p : ℝ) : ℂ) := by
    apply Complex.ext <;>
      simp only [val, Complex.mul_re, Complex.mul_im, Complex.I_re, Complex.I_im,
        Complex.ofReal_re, Complex.ofReal_im] <;>
      simp
  have hxn : ‖Complex.I * (((T : ℝ) / 2 ^ p : ℝ) : ℂ)‖ ≤ 1 := by
    rw [norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs, abs_div,
      abs_of_pos hD, div_le_one hD]
    exact hT
  have hz : ‖val p ⟨0, T⟩‖ ≤ 1 := by rw [hval]; exact hxn
  have hη : ‖val p ⟨0, T⟩ - Complex.I * (((T : ℝ) / 2 ^ p : ℝ) : ℂ)‖ ≤ 0 := by
    rw [hval, sub_self]
    simp
  have h1 := horner_error p ⟨0, T⟩ (Complex.I * (((T : ℝ) / 2 ^ p : ℝ) : ℂ)) hz hxn 0
    (1 / 2 ^ (p + 1)) 1 hη n (expCoeff p) invFact
    (fun k => expCoeff_error p k) (fun k => norm_inv_factorial_le k)
  have h2 := Complex.exp_bound hxn hn
  rw [hornerC_invFact] at h1
  have hpow : ‖Complex.I * (((T : ℝ) / 2 ^ p : ℝ) : ℂ)‖ ^ n ≤ 1 :=
    pow_le_one₀ (norm_nonneg _) hxn
  have hQ : 0 ≤ ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) := by positivity
  have h3 : ‖Complex.I * (((T : ℝ) / 2 ^ p : ℝ) : ℂ)‖ ^ n *
      ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) ≤
      ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) := by
    calc _ ≤ 1 * ((n.succ : ℝ) * ((n.factorial : ℝ) * (n : ℝ))⁻¹) :=
          mul_le_mul_of_nonneg_right hpow hQ
      _ = _ := one_mul _
  have h4 := tri3 _ _ _ _ _ h1 (h2.trans h3)
  linarith

/-- **Certified exponential**: for `|T| ≤ 2^p`, `expI p T` is within `2(p+4)/2^p` of
`exp(i T/2^p)`. -/
theorem expI_error (p : ℕ) (T : ℤ) (hT : |(T : ℝ)| ≤ 2 ^ p) :
    ‖val p (expI p T) - Complex.exp (Complex.I * (((T : ℝ) / 2 ^ p : ℝ) : ℂ))‖ ≤
      2 * ((p : ℝ) + 4) / 2 ^ p := by
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have hn : 0 < p + 4 := by omega
  have h := expI_error_aux p (p + 4) hn T hT
  refine le_trans h ?_
  have h2n : (2 : ℝ) ^ (p + 4) ≤ ((p + 4).factorial : ℝ) := by
    exact_mod_cast two_pow_le_factorial (p + 4) (by omega)
  have hn1 : (1 : ℝ) ≤ ((p + 4 : ℕ) : ℝ) := by exact_mod_cast hn
  have hF : (0 : ℝ) < ((p + 4).factorial : ℝ) := by exact_mod_cast Nat.factorial_pos _
  have hQ : (((p + 4).succ : ℕ) : ℝ) * (((p + 4).factorial : ℝ) * ((p + 4 : ℕ) : ℝ))⁻¹ ≤
      1 / (8 * 2 ^ p) := by
    rw [← div_eq_mul_inv, div_le_div_iff₀ (by positivity) (by positivity)]
    have hp : (0 : ℝ) ≤ (p : ℝ) := Nat.cast_nonneg p
    have h1 : (((p + 4).succ : ℕ) : ℝ) ≤ 2 * ((p + 4 : ℕ) : ℝ) := by
      push_cast
      linarith
    have h3 : (8 : ℝ) * 2 ^ p = 2 ^ (p + 4) / 2 := by
      rw [pow_add]
      ring
    rw [one_mul, h3]
    have hf0 : (0 : ℝ) ≤ ((p + 4).factorial : ℝ) := hF.le
    nlinarith [mul_le_mul_of_nonneg_right h1 hf0, mul_le_mul_of_nonneg_left h2n
      (Nat.cast_nonneg (α := ℝ) (p + 4).succ)]
  have e3 : ((p + 4 : ℕ) : ℝ) * (1 / 2 ^ (p + 1) + 1 / 2 ^ p) =
      (3 / 2 * ((p + 4 : ℕ) : ℝ)) / 2 ^ p := by
    rw [pow_succ]
    first | (field_simp; ring) | field_simp
  have e4 : (1 : ℝ) / (8 * 2 ^ p) = (1 / 8) / 2 ^ p := by
    ring
  have e5 : 2 * ((p : ℝ) + 4) / 2 ^ p = (2 * ((p + 4 : ℕ) : ℝ)) / 2 ^ p := by
    push_cast
    ring
  rw [e5]
  calc _ ≤ 1 / (8 * 2 ^ p) + ((p + 4 : ℕ) : ℝ) * (1 / 2 ^ (p + 1) + 1 / 2 ^ p) := by
        exact add_le_add hQ le_rfl
    _ = (1 / 8 + 3 / 2 * ((p + 4 : ℕ) : ℝ)) / 2 ^ p := by
        rw [e3, e4, add_div]
    _ ≤ (2 * ((p + 4 : ℕ) : ℝ)) / 2 ^ p := by
        rw [div_le_div_iff_of_pos_right hD]
        linarith

end GFx

end ThreeTen
end DirichletDivisor
