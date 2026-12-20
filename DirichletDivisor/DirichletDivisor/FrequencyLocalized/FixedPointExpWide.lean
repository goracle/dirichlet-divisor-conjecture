module

public import DirichletDivisor.FrequencyLocalized.FixedPointHorner

@[expose] public section

set_option linter.style.whitespace false

/-!
# Range-reduced `exp(i t)` for `|t| ≤ 4` (so in particular `|t| ≤ π`)

`expI` is certified for `|t| ≤ 1`.  Writing `exp(it) = (exp(it/4))^4` and squaring twice with
`mulR` extends it to `|t| ≤ 4` at a cost of two rounded multiplications.  Each squaring maps an
error `e` (against a unit-modulus target) to `2^{-q} + (2+e)e`; with `q ≥ 7` the bounds stay below
one and the total error is `(18(q+4)+4)/2^q`.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace GFx

/-- One rounded squaring against a unit-modulus target. -/
theorem mulR_self_error (q : ℕ) (u : GFx) (w : ℂ) (e : ℝ) (hw : ‖w‖ = 1) (he0 : 0 ≤ e)
    (he : ‖val q u - w‖ ≤ e) :
    ‖val q (mulR q u u) - w ^ 2‖ ≤ 1 / 2 ^ q + (2 + e) * e := by
  have h1 := mulR_error q u u
  have hu : ‖val q u‖ ≤ 1 + e := by
    calc ‖val q u‖ = ‖w + (val q u - w)‖ := by congr 1; ring
      _ ≤ ‖w‖ + ‖val q u - w‖ := norm_add_le _ _
      _ ≤ 1 + e := by linarith
  have hsum : ‖val q u + w‖ ≤ 2 + e := by
    calc ‖val q u + w‖ ≤ ‖val q u‖ + ‖w‖ := norm_add_le _ _
      _ ≤ 2 + e := by linarith
  have h2 : ‖val q u * val q u - w ^ 2‖ ≤ (2 + e) * e := by
    have hfac : val q u * val q u - w ^ 2 = (val q u - w) * (val q u + w) := by ring
    rw [hfac, norm_mul]
    calc ‖val q u - w‖ * ‖val q u + w‖ ≤ e * (2 + e) :=
          mul_le_mul he hsum (norm_nonneg _) he0
      _ = (2 + e) * e := by ring
  calc ‖val q (mulR q u u) - w ^ 2‖
      ≤ ‖val q (mulR q u u) - val q u * val q u‖ + ‖val q u * val q u - w ^ 2‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q + (2 + e) * e := add_le_add h1 h2

theorem norm_exp_I_mul (x : ℝ) : ‖Complex.exp (Complex.I * (x : ℂ))‖ = 1 := by
  rw [mul_comm]
  exact Complex.norm_exp_ofReal_mul_I x

theorem exp_I_two_mul (x : ℝ) :
    Complex.exp (Complex.I * ((2 * x : ℝ) : ℂ)) = Complex.exp (Complex.I * (x : ℂ)) ^ 2 := by
  rw [← Complex.exp_nat_mul]
  congr 1
  push_cast
  ring

theorem two_pow_ge_aux (n : ℕ) (hn : 7 ≤ n) : 8 * (n + 4) ≤ 2 ^ n := by
  induction n, hn using Nat.le_induction with
  | base => norm_num
  | succ n hn ih =>
    rw [pow_succ]
    omega

/-- `exp(i·4s)` computed as `(exp(i s))^4`: two rounded squarings of `expI q T`. -/
def expIpow4 (q : ℕ) (T : ℤ) : GFx :=
  mulR q (mulR q (expI q T) (expI q T)) (mulR q (expI q T) (expI q T))

theorem expIpow4_error (q : ℕ) (hq : 7 ≤ q) (T : ℤ) (hT : |(T : ℝ)| ≤ 2 ^ q) :
    ‖val q (expIpow4 q T) -
        Complex.exp (Complex.I * ((2 * (2 * ((T : ℝ) / 2 ^ q)) : ℝ) : ℂ))‖ ≤
      (18 * ((q : ℝ) + 4) + 4) / 2 ^ q := by
  have hD : (0 : ℝ) < 2 ^ q := by positivity
  have h0 := expI_error q T hT
  generalize hs : (T : ℝ) / 2 ^ q = s at h0 ⊢
  obtain ⟨e0, he0def⟩ : ∃ e0 : ℝ, e0 = 2 * ((q : ℝ) + 4) / 2 ^ q := ⟨_, rfl⟩
  obtain ⟨c, hcdef⟩ : ∃ c : ℝ, c = 1 / 2 ^ q := ⟨_, rfl⟩
  rw [← he0def] at h0
  have hq8 : 8 * ((q : ℝ) + 4) ≤ 2 ^ q := by exact_mod_cast two_pow_ge_aux q hq
  have hqpos : (0 : ℝ) ≤ q := Nat.cast_nonneg q
  have hc0 : 0 ≤ c := by rw [hcdef]; positivity
  have hec : e0 = 2 * ((q : ℝ) + 4) * c := by rw [he0def, hcdef]; ring
  have he0nn : 0 ≤ e0 := by rw [hec]; positivity
  have he0le : e0 ≤ 1 / 4 := by
    rw [he0def, div_le_iff₀ hD]
    linarith
  have hcle : c ≤ 1 / 4 := by
    rw [hcdef, div_le_iff₀ hD]
    linarith
  have hw1 := norm_exp_I_mul s
  have hsq1 : ‖val q (mulR q (expI q T) (expI q T)) -
      Complex.exp (Complex.I * (s : ℂ)) ^ 2‖ ≤ c + (2 + e0) * e0 := by
    have := mulR_self_error q (expI q T) _ e0 hw1 he0nn h0
    rw [hcdef]
    exact this
  obtain ⟨e1, he1def⟩ : ∃ e1 : ℝ, e1 = c + (2 + e0) * e0 := ⟨_, rfl⟩
  rw [← he1def] at hsq1
  have he1nn : 0 ≤ e1 := by rw [he1def]; positivity
  have he1a : e1 ≤ c + 3 * e0 := by
    rw [he1def]; nlinarith
  have he1le : e1 ≤ 1 := by linarith
  have hw2 : ‖Complex.exp (Complex.I * (s : ℂ)) ^ 2‖ = 1 := by
    rw [norm_pow, hw1]; simp
  have hsq2 := mulR_self_error q (mulR q (expI q T) (expI q T))
    (Complex.exp (Complex.I * (s : ℂ)) ^ 2) e1 hw2 he1nn hsq1
  have htarget : Complex.exp (Complex.I * ((2 * (2 * s) : ℝ) : ℂ)) =
      (Complex.exp (Complex.I * (s : ℂ)) ^ 2) ^ 2 := by
    rw [exp_I_two_mul, exp_I_two_mul]
  rw [htarget]
  have hfin : c + (2 + e1) * e1 ≤ (18 * ((q : ℝ) + 4) + 4) / 2 ^ q := by
    have hrhs : (18 * ((q : ℝ) + 4) + 4) / 2 ^ q = (18 * ((q : ℝ) + 4) + 4) * c := by
      rw [hcdef]; ring
    rw [hrhs]
    nlinarith
  rw [hcdef] at hsq2 hfin
  exact le_trans hsq2 (by rw [← hcdef] at hfin ⊢; linarith)

/-- Input `t = T / 2^p` with `|T| ≤ 4·2^p`; output at scale `p + 2`. -/
def expIwide (p : ℕ) (T : ℤ) : GFx := expIpow4 (p + 2) T

theorem expIwide_error (p : ℕ) (hp : 5 ≤ p) (T : ℤ) (hT : |(T : ℝ)| ≤ 4 * 2 ^ p) :
    ‖val (p + 2) (expIwide p T) - Complex.exp (Complex.I * (((T : ℝ) / 2 ^ p : ℝ) : ℂ))‖ ≤
      (18 * (((p + 2 : ℕ) : ℝ) + 4) + 4) / 2 ^ (p + 2) := by
  have hT' : |(T : ℝ)| ≤ 2 ^ (p + 2) := by
    rw [pow_add]; linarith
  have h := expIpow4_error (p + 2) (by omega) T hT'
  have heq : 2 * (2 * ((T : ℝ) / 2 ^ (p + 2))) = (T : ℝ) / 2 ^ p := by
    rw [pow_add]; field_simp; norm_num
  rw [heq] at h
  exact h

end GFx
end ThreeTen
end DirichletDivisor
