module

public import DirichletDivisor.ThreeTen.SmoothSBox
public import DirichletDivisor.ThreeTen.PoissonInterval

@[expose] public section
set_option linter.style.whitespace false

/-!
# Poisson summation in the column variable `a` (the B-process input)

After `smoothS_box_approx`, the oscillatory part is the finite double sum
`Σ_{a ≤ Y} a Σ_{n ≤ M} n⁻² cos(2πnN/a) sinc(2πnh/a)^r`.  For each frequency `n ≥ 1` the
column function

  `g_n(a) = a cos(2πnN/a) (sin(2π(n/a)h) / (2π(n/a)h))^r`

is smooth on `a > 0` (`contDiffOn_gcol`), so `poisson_interval` applies on every `(m, Y]`
with `m ≥ 1` (`gcol_poisson`).  `oscInner_eq_gcol` identifies `a · n² · oscInner = g_n(a)`
on the integers.  The resulting integrals `∫ cos(2πka) g_n(a) da` are the B-process rows.

* `poisson_of_contDiffOn` : `poisson_interval` for a `C²` function on `(0, ∞)`, with the
  derivatives supplied by `deriv`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Real Finset

/-- `poisson_interval` for a function that is `C²` on `(0, ∞)`. -/
theorem poisson_of_contDiffOn (g : ℝ → ℂ) (hg : ContDiffOn ℝ 2 g (Set.Ioi 0)) (m M : ℕ)
    (hm : 1 ≤ m) (hmM : m ≤ M) :
    HasSum (fun k : ℕ => 2 * ∫ t in (m : ℝ)..M, cosW (k + 1) t * g t)
      (∑ j ∈ Ioc m M, g j - (∫ t in (m : ℝ)..M, g t) - (g M - g m) / 2) := by
  have hs : IsOpen (Set.Ioi (0 : ℝ)) := isOpen_Ioi
  have hm0 : (0 : ℝ) < m := by
    have : (1 : ℝ) ≤ m := by exact_mod_cast hm
    linarith
  have sub : Set.Icc (m : ℝ) M ⊆ Set.Ioi 0 := fun t ht => lt_of_lt_of_le hm0 ht.1
  have hg2 : ContDiffOn ℝ (1 + 1) g (Set.Ioi 0) := by
    simpa [one_add_one_eq_two] using hg
  obtain ⟨hd1, -, hg1⟩ := (contDiffOn_succ_iff_deriv_of_isOpen hs).1 hg2
  obtain ⟨hd2, -, hg0⟩ := (contDiffOn_succ_iff_deriv_of_isOpen (n := 0) hs).1 hg1
  exact poisson_interval g (deriv g) (deriv (deriv g)) m M hmM
    (fun t ht => (hd1.differentiableAt (hs.mem_nhds (sub ht))).hasDerivAt)
    (fun t ht => (hd2.differentiableAt (hs.mem_nhds (sub ht))).hasDerivAt)
    (hg0.continuousOn.mono sub)

/-- The real column function `g_n(a)`. -/
noncomputable def gcolR (h : ℝ) (r : ℕ) (N : ℝ) (n : ℕ) (a : ℝ) : ℝ :=
  a * Real.cos (2 * π * n * N / a)
    * (Real.sin (2 * π * (n / a) * h) / (2 * π * (n / a) * h)) ^ r

/-- The complex column function. -/
noncomputable def gcol (h : ℝ) (r : ℕ) (N : ℝ) (n : ℕ) (a : ℝ) : ℂ := (gcolR h r N n a : ℂ)

theorem contDiffOn_gcolR {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) {n : ℕ} (hn : 1 ≤ n) :
    ContDiffOn ℝ 2 (gcolR h r N n) (Set.Ioi 0) := by
  have hn0 : (0 : ℝ) < n := by
    have : (1 : ℝ) ≤ n := by exact_mod_cast hn
    linarith
  have hid : ContDiffOn ℝ 2 (fun a : ℝ => a) (Set.Ioi 0) := contDiffOn_id
  have hne : ∀ a ∈ Set.Ioi (0 : ℝ), a ≠ 0 := fun a ha => (Set.mem_Ioi.mp ha).ne'
  have hph : ContDiffOn ℝ 2 (fun a : ℝ => 2 * π * n * N / a) (Set.Ioi 0) :=
    contDiffOn_const.div hid hne
  have hx : ContDiffOn ℝ 2 (fun a : ℝ => 2 * π * (n / a) * h) (Set.Ioi 0) :=
    (contDiffOn_const.mul (contDiffOn_const.div hid hne)).mul contDiffOn_const
  have hxne : ∀ a ∈ Set.Ioi (0 : ℝ), 2 * π * (n / a) * h ≠ 0 := by
    intro a ha
    have ha0 : 0 < a := Set.mem_Ioi.mp ha
    exact (mul_pos (mul_pos (mul_pos two_pos Real.pi_pos) (div_pos hn0 ha0)) hh).ne'
  have hsinc : ContDiffOn ℝ 2
      (fun a : ℝ => Real.sin (2 * π * (n / a) * h) / (2 * π * (n / a) * h)) (Set.Ioi 0) :=
    (Real.contDiff_sin.comp_contDiffOn hx).div hx hxne
  exact (hid.mul (Real.contDiff_cos.comp_contDiffOn hph)).mul (hsinc.pow r)

theorem contDiffOn_gcol {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) {n : ℕ} (hn : 1 ≤ n) :
    ContDiffOn ℝ 2 (gcol h r N n) (Set.Ioi 0) := by
  have h1 := contDiffOn_gcolR hh r N hn
  have h2 : ContDiffOn ℝ 2 (fun x : ℝ => (x : ℂ)) Set.univ := by
    first
      | exact Complex.ofRealCLM.contDiff.contDiffOn
      | exact (by fun_prop : ContDiff ℝ 2 (fun x : ℝ => (x : ℂ))).contDiffOn
  exact h2.comp h1 (fun _ _ => Set.mem_univ _)

/-- **Poisson in the column variable.**  For `n ≥ 1` and `1 ≤ m ≤ Y`. -/
theorem gcol_poisson {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) {n : ℕ} (hn : 1 ≤ n) (m Y : ℕ)
    (hm : 1 ≤ m) (hmY : m ≤ Y) :
    HasSum (fun k : ℕ => 2 * ∫ t in (m : ℝ)..Y, cosW (k + 1) t * gcol h r N n t)
      (∑ a ∈ Ioc m Y, gcol h r N n a - (∫ t in (m : ℝ)..Y, gcol h r N n t)
        - (gcol h r N n Y - gcol h r N n m) / 2) :=
  poisson_of_contDiffOn (gcol h r N n) (contDiffOn_gcol hh r N hn) m Y hm hmY

/-- On the integers, `a · n² · oscInner(a, n) = g_n(a)`. -/
theorem oscInner_eq_gcol {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) {n : ℕ} (hn : 1 ≤ n)
    {a : ℝ} (ha : 0 < a) :
    a * ((n : ℝ) ^ 2 * oscInner h r N a n) = gcolR h r N n a := by
  have hn0 : (0 : ℝ) < n := by
    have : (1 : ℝ) ≤ n := by exact_mod_cast hn
    linarith
  have hc : 2 * π * ((n : ℝ) / a) ≠ 0 :=
    (mul_pos (mul_pos two_pos Real.pi_pos) (div_pos hn0 ha)).ne'
  unfold oscInner gcolR
  rw [cosM_unifH hh hc]
  have hn2 : (n : ℝ) ^ 2 ≠ 0 := pow_ne_zero 2 hn0.ne'
  rw [← mul_assoc ((n : ℝ) ^ 2), mul_one_div_cancel hn2, one_mul]
  ring

end ThreeTen
end DirichletDivisor
