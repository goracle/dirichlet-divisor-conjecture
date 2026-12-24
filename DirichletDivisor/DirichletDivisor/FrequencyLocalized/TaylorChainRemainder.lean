module

public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.Complex.Basic
public import Mathlib.Analysis.Complex.RealDeriv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Comp

@[expose] public section

set_option linter.style.whitespace false

/-!
# Taylor remainder from a chain of derivatives

If `g 0, g 1, g 2, …` are complex functions of a real variable with `HasDerivAt (g k) (g (k+1) t) t`
on `[a, b]`, and `‖g n t‖ ≤ M` there, then

  `‖g 0 x - ∑_{k<n} g k a · (x-a)^k/k!‖ ≤ M (x-a)^n / n!`   for `x ∈ [a, b]`.

This is proved by induction on `n` over the shifted family `k ↦ g (k+1)`, using the boundary
comparison lemma `image_norm_le_of_norm_deriv_right_le_deriv_boundary`.  It needs no `ContDiff`
hypothesis, so it applies directly to a family of `u`-derivatives of the Mordell integral.
-/

open Set Finset

namespace DirichletDivisor
namespace ThreeTen

/-- `(t-a)^k / k!` as a real number. -/
noncomputable def taylorCoef (a t : ℝ) (k : ℕ) : ℝ := (t - a) ^ k / (k.factorial : ℝ)

theorem hasDerivAt_taylorCoef_succ (a t : ℝ) (k : ℕ) :
    HasDerivAt (fun s : ℝ => taylorCoef a s (k + 1)) (taylorCoef a t k) t := by
  unfold taylorCoef
  have h := (((hasDerivAt_id t).sub_const a).pow (k + 1)).div_const ((k + 1).factorial : ℝ)
  refine h.congr_deriv ?_
  simp only [id, Nat.add_sub_cancel]
  rw [Nat.factorial_succ]
  push_cast
  have hf : (k.factorial : ℝ) ≠ 0 := by positivity
  field_simp

theorem taylorCoef_self (a : ℝ) (k : ℕ) : taylorCoef a a (k + 1) = 0 := by
  unfold taylorCoef
  simp

theorem taylorCoef_zero_left (a t : ℝ) : taylorCoef a t 0 = 1 := by
  unfold taylorCoef
  simp

/-- The remainder bound, by induction on the order. -/
theorem taylor_chain_remainder (a b M : ℝ) (n : ℕ) :
    ∀ g : ℕ → ℝ → ℂ, (∀ k : ℕ, ∀ t ∈ Icc a b, HasDerivAt (g k) (g (k + 1) t) t) →
      (∀ t ∈ Icc a b, ‖g n t‖ ≤ M) →
      ∀ x ∈ Icc a b, ‖g 0 x - ∑ k ∈ range n, g k a * ((taylorCoef a x k : ℝ) : ℂ)‖ ≤
        M * (x - a) ^ n / (n.factorial : ℝ) := by
  induction n with
  | zero =>
    intro g _ hbd x hx
    simpa using hbd x hx
  | succ n ih =>
    intro g hg hbd x hx
    -- the remainder `R` and its derivative, written through the shifted family
    set R : ℝ → ℂ := fun t => g 0 t - ∑ k ∈ range (n + 1), g k a * ((taylorCoef a t k : ℝ) : ℂ)
      with hR
    set f' : ℝ → ℂ := fun t => g 1 t - ∑ k ∈ range n, g (k + 1) a * ((taylorCoef a t k : ℝ) : ℂ)
      with hf'
    have hRder : ∀ t ∈ Icc a b, HasDerivAt R (f' t) t := by
      intro t ht
      have hsplit : R = fun s => g 0 s - (g 0 a * ((taylorCoef a s 0 : ℝ) : ℂ) +
          ∑ k ∈ range n, g (k + 1) a * ((taylorCoef a s (k + 1) : ℝ) : ℂ)) := by
        funext s
        rw [hR]
        simp only
        rw [Finset.sum_range_succ']
        ring
      rw [hsplit]
      have hconst : HasDerivAt (fun s : ℝ => g 0 a * ((taylorCoef a s 0 : ℝ) : ℂ)) 0 t := by
        have : (fun s : ℝ => g 0 a * ((taylorCoef a s 0 : ℝ) : ℂ)) = fun _ => g 0 a := by
          funext s; rw [taylorCoef_zero_left]; simp
        rw [this]; exact hasDerivAt_const t _
      have hsum : HasDerivAt (fun s : ℝ => ∑ k ∈ range n,
          g (k + 1) a * ((taylorCoef a s (k + 1) : ℝ) : ℂ))
          (∑ k ∈ range n, g (k + 1) a * ((taylorCoef a t k : ℝ) : ℂ)) t := by
        apply HasDerivAt.fun_sum
        intro k _
        have hc := HasDerivAt.ofReal_comp (hasDerivAt_taylorCoef_succ a t k)
        exact hc.const_mul (g (k + 1) a)
      have hfin := (hg 0 t ht).sub (hconst.add hsum)
      convert hfin using 1
      simp [hf']
    have hB : ∀ x : ℝ, HasDerivAt (fun s : ℝ => M * (s - a) ^ (n + 1) / ((n + 1).factorial : ℝ))
        (M * (x - a) ^ n / (n.factorial : ℝ)) x := by
      intro x
      have h := (((hasDerivAt_id x).sub_const a).pow (n + 1)).const_mul M |>.div_const
        ((n + 1).factorial : ℝ)
      refine h.congr_deriv ?_
      simp only [id, Nat.add_sub_cancel]
      rw [Nat.factorial_succ]
      push_cast
      have hf : (n.factorial : ℝ) ≠ 0 := by positivity
      field_simp
    have hRa : ‖R a‖ ≤ M * (a - a) ^ (n + 1) / ((n + 1).factorial : ℝ) := by
      have h0 : R a = 0 := by
        rw [hR]
        simp only
        rw [Finset.sum_range_succ']
        simp [taylorCoef_zero_left, taylorCoef_self]
      rw [h0]
      simp
    have hbound : ∀ t ∈ Ico a b, ‖f' t‖ ≤ M * (t - a) ^ n / (n.factorial : ℝ) := by
      intro t ht
      have hIH := ih (fun j => g (j + 1))
        (fun k s hs => hg (k + 1) s hs)
        (fun s hs => by simpa using hbd s hs) t (Ico_subset_Icc_self ht)
      simpa [hf'] using hIH
    have key := image_norm_le_of_norm_deriv_right_le_deriv_boundary
      (f := R) (f' := f') (a := a) (b := b)
      (fun t ht => (hRder t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hRder t (Ico_subset_Icc_self ht)).hasDerivWithinAt)
      (B := fun s : ℝ => M * (s - a) ^ (n + 1) / ((n + 1).factorial : ℝ))
      (B' := fun s : ℝ => M * (s - a) ^ n / (n.factorial : ℝ))
      hRa hB hbound hx
    exact key
