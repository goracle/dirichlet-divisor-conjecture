module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

/-!
# Gaussian fixed-point arithmetic with rounding-error lemmas

First brick of the certified bit arithmetic for the evaluators.  A value is a pair of integers
`(re, im)` read as `(re + im·i) / 2^p`.  Addition is exact; multiplication rounds each component to
the nearest multiple of `2^{-p}`.  Everything here is integer arithmetic, so it has a direct
bit-operation cost model; the lemmas give the rounding error.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Fixed-point Gaussian number: `(re + im·i) / 2^p`. -/
structure GFx where
  re : ℤ
  im : ℤ

namespace GFx

/-- Value at scale `p`. -/
noncomputable def val (p : ℕ) (a : GFx) : ℂ :=
  Complex.mk ((a.re : ℝ) / 2 ^ p) ((a.im : ℝ) / 2 ^ p)

def add (a b : GFx) : GFx := ⟨a.re + b.re, a.im + b.im⟩

def sub (a b : GFx) : GFx := ⟨a.re - b.re, a.im - b.im⟩

/-- Division by `2^p`, rounded to nearest. -/
def rdiv (x : ℤ) (p : ℕ) : ℤ := (2 * x + 2 ^ p) / (2 ^ (p + 1) : ℤ)

/-- Rounded product at scale `p`. -/
def mulR (p : ℕ) (a b : GFx) : GFx :=
  ⟨rdiv (a.re * b.re - a.im * b.im) p, rdiv (a.re * b.im + a.im * b.re) p⟩

theorem val_add (p : ℕ) (a b : GFx) : val p (add a b) = val p a + val p b := by
  apply Complex.ext <;> simp [val, add, add_div]

theorem val_sub (p : ℕ) (a b : GFx) : val p (sub a b) = val p a - val p b := by
  apply Complex.ext <;> simp [val, sub, sub_div]

theorem rdiv_error (x : ℤ) (p : ℕ) :
    |((rdiv x p : ℤ) : ℝ) - (x : ℝ) / 2 ^ p| ≤ 1 / 2 := by
  unfold rdiv
  have hd : (0 : ℤ) < 2 ^ (p + 1) := by positivity
  have h1 := Int.emod_add_mul_ediv (2 * x + 2 ^ p) (2 ^ (p + 1))
  have h2 := Int.emod_nonneg (2 * x + 2 ^ p) hd.ne'
  have h3 := Int.emod_lt_of_pos (2 * x + 2 ^ p) hd
  generalize (2 * x + 2 ^ p) / 2 ^ (p + 1) = q at *
  generalize (2 * x + 2 ^ p) % 2 ^ (p + 1) = r at *
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have e1 : (r : ℝ) + 2 ^ (p + 1) * (q : ℝ) = 2 * (x : ℝ) + 2 ^ p := by exact_mod_cast h1
  have e2 : (r : ℝ) + 2 * 2 ^ p * (q : ℝ) = 2 * (x : ℝ) + 2 ^ p := by
    rw [pow_succ] at e1
    linarith
  have h2' : (0 : ℝ) ≤ r := by exact_mod_cast h2
  have h3' : (r : ℝ) < 2 * 2 ^ p := by
    have : (r : ℝ) < 2 ^ (p + 1) := by exact_mod_cast h3
    rw [pow_succ] at this
    linarith
  have key : (q : ℝ) - (x : ℝ) / 2 ^ p = 1 / 2 - (r : ℝ) / (2 * 2 ^ p) := by
    field_simp
    linarith
  have hr0 : 0 ≤ (r : ℝ) / (2 * 2 ^ p) := div_nonneg h2' (by positivity)
  have hr1 : (r : ℝ) / (2 * 2 ^ p) < 1 := (div_lt_one (by positivity)).2 h3'
  rw [key, abs_le]
  constructor <;> linarith

theorem norm_le_of_parts (z : ℂ) (B : ℝ) (hB : 0 ≤ B) (hre : |z.re| ≤ B / 2)
    (him : |z.im| ≤ B / 2) : ‖z‖ ≤ B := by
  have h1 : z.re ^ 2 ≤ (B / 2) ^ 2 := sq_le_sq' (abs_le.1 hre).1 (abs_le.1 hre).2
  have h2 : z.im ^ 2 ≤ (B / 2) ^ 2 := sq_le_sq' (abs_le.1 him).1 (abs_le.1 him).2
  have h3 : ‖z‖ ^ 2 = z.re ^ 2 + z.im ^ 2 := by
    rw [Complex.sq_norm, Complex.normSq_apply]; ring
  by_contra h
  push Not at h
  nlinarith [norm_nonneg z]

theorem part_bound (R A : ℝ) (p : ℕ) (h : |R - A / 2 ^ p| ≤ 1 / 2) :
    |R / 2 ^ p - A / 2 ^ p / 2 ^ p| ≤ 1 / 2 ^ p / 2 := by
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have e : R / 2 ^ p - A / 2 ^ p / 2 ^ p = (R - A / 2 ^ p) / 2 ^ p := by ring
  rw [e, abs_div, abs_of_pos hD]
  calc |R - A / 2 ^ p| / 2 ^ p ≤ 1 / 2 / 2 ^ p := by gcongr
    _ = 1 / 2 ^ p / 2 := by ring

/-- **Rounded product error**: at scale `p` the rounded product is within `2^{-p}` of the exact
product of the represented values. -/
theorem mulR_error (p : ℕ) (a b : GFx) :
    ‖val p (mulR p a b) - val p a * val p b‖ ≤ 1 / 2 ^ p := by
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have hB : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
  have hre := rdiv_error (a.re * b.re - a.im * b.im) p
  have him := rdiv_error (a.re * b.im + a.im * b.re) p
  push_cast at hre him
  apply norm_le_of_parts _ _ hB
  · have e : (val p (mulR p a b) - val p a * val p b).re =
        ((rdiv (a.re * b.re - a.im * b.im) p : ℤ) : ℝ) / 2 ^ p -
          ((a.re : ℝ) * b.re - (a.im : ℝ) * b.im) / 2 ^ p / 2 ^ p := by
      simp only [val, mulR, Complex.sub_re, Complex.mul_re]
      ring
    rw [e]
    exact part_bound _ _ p hre
  · have e : (val p (mulR p a b) - val p a * val p b).im =
        ((rdiv (a.re * b.im + a.im * b.re) p : ℤ) : ℝ) / 2 ^ p -
          ((a.re : ℝ) * b.im + (a.im : ℝ) * b.re) / 2 ^ p / 2 ^ p := by
      simp only [val, mulR, Complex.sub_im, Complex.mul_im]
      ring
    rw [e]
    exact part_bound _ _ p him

end GFx

end ThreeTen
end DirichletDivisor
