module
public import DirichletDivisor.ThreeTen.BernoulliReal

@[expose] public section
set_option linter.style.whitespace false

/-!
# The oscillatory part as a reciprocal Fourier sum (`3-10_conditional_case.md` (3.2))

Mathlib's `hasSum_one_div_nat_pow_mul_cos` (`k = 1`) gives, for `x ∈ [0, 1]`,
`Σ_{n ≥ 1} cos(2πnx)/n² = π² B₂(x)`.  By periodicity this holds with `x` replaced by `{x}`
on the left only, for every `x ≥ 0`.  Integrating against the smoothing measure:

* `oscS_fourier` :
  `Osc = -(1/(2π²)) Σ_{a ≤ Y} a Σ_{n ≥ 1} (1/n²) ∫ cos(2πn(N + t)/a) dψ(t)`,

the smoothed reciprocal sum (3.2).  For symmetric `ψ` the inner integral is
`cos(2πnN/a) · ψ̂(n/a)`, the box-spline multiplier `sinc(hn/a)^r`; this is the input to
the B-process.  (The `n = 0` term vanishes since `1/0 = 0` in Lean.)
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset MeasureTheory
open scoped Nat Real

/-- `B₂` as the evaluation of Mathlib's second Bernoulli polynomial. -/
theorem bernoulli2_eval (x : ℝ) :
    (Polynomial.map (algebraMap ℚ ℝ) (Polynomial.bernoulli 2)).eval x = B2 x := by
  simp [Polynomial.bernoulli, Finset.sum_range_succ, B2, _root_.bernoulli_one,
    _root_.bernoulli_two] <;> (try norm_num) <;> ring

/-- `Σ_n cos(2πnx)/n² = π² B₂(x)` on `[0, 1]`. -/
theorem B2_hasSum (x : ℝ) (hx : x ∈ Set.Icc (0 : ℝ) 1) :
    HasSum (fun n : ℕ => 1 / (n : ℝ) ^ 2 * Real.cos (2 * π * n * x)) (π ^ 2 * B2 x) := by
  have h := hasSum_one_div_nat_pow_mul_cos (k := 1) one_ne_zero hx
  rw [bernoulli2_eval] at h
  have hc : (-1 : ℝ) ^ (1 + 1) * (2 * π) ^ (2 * 1) / 2 / ((2 * 1)! : ℝ) = π ^ 2 := by
    norm_num [Nat.factorial] <;> ring
  rw [hc] at h
  exact h

/-- `{x} ∈ [0, 1]` for `x ≥ 0`. -/
theorem fr_mem (x : ℝ) (hx : 0 ≤ x) : fr x ∈ Set.Icc (0 : ℝ) 1 := by
  unfold fr
  have h1 := Nat.floor_le hx
  have h2 := Nat.lt_floor_add_one x
  rw [Set.mem_Icc]
  constructor <;> linarith

/-- `Σ_n cos(2πnx)/n² = π² B₂({x})` for every `x ≥ 0`. -/
theorem B2_fr_hasSum (x : ℝ) (hx : 0 ≤ x) :
    HasSum (fun n : ℕ => 1 / (n : ℝ) ^ 2 * Real.cos (2 * π * n * x)) (π ^ 2 * B2 (fr x)) := by
  have h := B2_hasSum (fr x) (fr_mem x hx)
  have hf : (fun n : ℕ => 1 / (n : ℝ) ^ 2 * Real.cos (2 * π * n * fr x))
      = fun n : ℕ => 1 / (n : ℝ) ^ 2 * Real.cos (2 * π * n * x) := by
    funext n
    have e : 2 * π * (n : ℝ) * fr x = 2 * π * n * x - ((n * ⌊x⌋₊ : ℕ) : ℝ) * (2 * π) := by
      unfold fr
      push_cast
      ring
    rw [e, Real.cos_sub_nat_mul_two_pi]
  rw [hf] at h
  exact h

/-- `|B₂({x})| ≤ 1/6`. -/
theorem abs_B2_fr_le (x : ℝ) (hx : 0 ≤ x) : |B2 (fr x)| ≤ 1 / 6 := by
  obtain ⟨h0, h1⟩ := fr_mem x hx
  unfold B2
  rw [abs_le]
  constructor
  · nlinarith [sq_nonneg (fr x - 1 / 2)]
  · nlinarith [mul_nonneg h0 (sub_nonneg.mpr h1)]

/-- The `n`-th Fourier mode of the `a`-th column. -/
noncomputable def Fmode (N : ℝ) (a n : ℕ) (t : ℝ) : ℝ :=
  1 / (n : ℝ) ^ 2 * Real.cos (2 * π * n * ((N + t) / a))

theorem Fmode_cont (N : ℝ) (a n : ℕ) : Continuous (Fmode N a n) := by
  unfold Fmode
  fun_prop

theorem Fmode_bound (N : ℝ) (a n : ℕ) (t : ℝ) : ‖Fmode N a n t‖ ≤ 1 / (n : ℝ) ^ 2 := by
  unfold Fmode
  have hc : (0 : ℝ) ≤ 1 / (n : ℝ) ^ 2 := by positivity
  rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hc]
  exact mul_le_of_le_one_right hc (Real.abs_cos_le_one _)

theorem summable_inv_sq : Summable (fun n : ℕ => 1 / (n : ℝ) ^ 2) :=
  Real.summable_one_div_nat_pow.mpr one_lt_two

theorem Fsum_cont (N : ℝ) (a : ℕ) : Continuous (fun t => ∑' n : ℕ, Fmode N a n t) :=
  continuous_tsum (fun n => Fmode_cont N a n) summable_inv_sq (fun n t => Fmode_bound N a n t)

/-- On the support, the column's Fourier series sums to `π² B₂({(N+t)/a})`. -/
theorem Fsum_eq (N t : ℝ) (a : ℕ) (hNt : 0 ≤ N + t) :
    ∑' n : ℕ, Fmode N a n t = π ^ 2 * B2 (fr ((N + t) / a)) := by
  unfold Fmode
  exact (B2_fr_hasSum ((N + t) / a) (div_nonneg hNt (Nat.cast_nonneg a))).tsum_eq

/-- Each mode integrates termwise: `∫ Σ_n F_n = Σ_n ∫ F_n`. -/
theorem integral_Fsum {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L) (N : ℝ) (a : ℕ) :
    ∫ t, ∑' n : ℕ, Fmode N a n t ∂ψ
      = ∑' n : ℕ, 1 / (n : ℝ) ^ 2 * ∫ t, Real.cos (2 * π * n * ((N + t) / a)) ∂ψ := by
  have := h.prob
  have hF_int : ∀ n : ℕ, Integrable (Fmode N a n) ψ := fun n =>
    Integrable.of_bound (Fmode_cont N a n).aestronglyMeasurable (1 / (n : ℝ) ^ 2)
      (ae_of_all _ (fun t => Fmode_bound N a n t))
  have hF_sum : Summable (fun n : ℕ => ∫ t, ‖Fmode N a n t‖ ∂ψ) := by
    refine Summable.of_nonneg_of_le (fun n => integral_nonneg (fun t => norm_nonneg _))
      (fun n => ?_) summable_inv_sq
    calc ∫ t, ‖Fmode N a n t‖ ∂ψ ≤ ∫ _t, 1 / (n : ℝ) ^ 2 ∂ψ :=
          integral_mono (hF_int n).norm (integrable_const _) (fun t => Fmode_bound N a n t)
      _ = 1 / (n : ℝ) ^ 2 := by simp
  rw [← integral_tsum_of_summable_integral_norm hF_int hF_sum]
  refine tsum_congr (fun n => ?_)
  unfold Fmode
  exact integral_const_mul _ _

/-- **(3.2): the oscillatory part as a smoothed reciprocal sum.**  For `L ≤ N`:
`Osc = -(1/(2π²)) Σ_{a≤Y} a Σ_n (1/n²) ∫ cos(2πn(N+t)/a) dψ(t)`. -/
theorem oscS_fourier {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L) (N : ℝ)
    (hNL : L ≤ N) (Y : ℕ) :
    oscS ψ N Y = -(1 / (2 * π ^ 2)) * ∑ a ∈ Ioc 0 Y, (a : ℝ) *
      ∑' n : ℕ, 1 / (n : ℝ) ^ 2 * ∫ t, Real.cos (2 * π * n * ((N + t) / a)) ∂ψ := by
  have := h.prob
  have hπ : π ^ 2 ≠ 0 := by positivity
  have hcoef : ∀ S : ℝ, -(1 / (2 * π ^ 2)) * (π ^ 2 * S) = -(1 / 2) * S := by
    intro S
    field_simp <;> ring
  -- pointwise: replace `B₂({·})` by its Fourier series on the support
  have hae : (fun t => -(1 / 2) * ∑ a ∈ Ioc 0 Y, (a : ℝ) * B2 (fr ((N + t) / a)))
      =ᵐ[ψ] fun t => -(1 / (2 * π ^ 2)) * ∑ a ∈ Ioc 0 Y, (a : ℝ) * ∑' n : ℕ, Fmode N a n t := by
    filter_upwards [h.supp] with t ht
    have hNt : 0 ≤ N + t := by linarith [(abs_le.mp ht).1]
    show -(1 / 2) * ∑ a ∈ Ioc 0 Y, (a : ℝ) * B2 (fr ((N + t) / a))
      = -(1 / (2 * π ^ 2)) * ∑ a ∈ Ioc 0 Y, (a : ℝ) * ∑' n : ℕ, Fmode N a n t
    have hcol : ∀ a ∈ Ioc 0 Y, (a : ℝ) * ∑' n : ℕ, Fmode N a n t
        = π ^ 2 * ((a : ℝ) * B2 (fr ((N + t) / a))) := by
      intro a _
      rw [Fsum_eq N t a hNt]
      ring
    rw [Finset.sum_congr rfl hcol, ← Finset.mul_sum, hcoef]
  -- integrability of each column's Fourier series
  have hcol_int : ∀ a ∈ Ioc 0 Y,
      Integrable (fun t => (a : ℝ) * ∑' n : ℕ, Fmode N a n t) ψ := by
    intro a _
    refine Integrable.const_mul ?_ (a : ℝ)
    refine Integrable.of_bound (Fsum_cont N a).aestronglyMeasurable (π ^ 2) ?_
    filter_upwards [h.supp] with t ht
    have hNt : 0 ≤ N + t := by linarith [(abs_le.mp ht).1]
    rw [Fsum_eq N t a hNt, Real.norm_eq_abs, abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ π ^ 2)]
    have hb := abs_B2_fr_le ((N + t) / a) (div_nonneg hNt (Nat.cast_nonneg a))
    have hp : (0 : ℝ) ≤ π ^ 2 := by positivity
    nlinarith
  unfold oscS
  rw [integral_congr_ae hae, integral_const_mul, integral_finsetSum _ hcol_int]
  congr 1
  refine Finset.sum_congr rfl (fun a _ => ?_)
  rw [integral_const_mul, integral_Fsum h N a]

/-! ## Symmetric smoothing: the multiplier `ψ̂` -/

/-- Cosine transform of the smoothing measure, `ψ̂(ξ) = ∫ cos(2πξt) dψ(t)`. -/
noncomputable def cosHat (ψ : Measure ℝ) (ξ : ℝ) : ℝ := ∫ t, Real.cos (2 * π * ξ * t) ∂ψ

/-- For `ψ` with vanishing sine moments (e.g. symmetric `ψ`), the shifted cosine integral
factors: `∫ cos(2πn(N+t)/a) dψ = cos(2πnN/a) · ψ̂(n/a)`. -/
theorem integral_cos_shift {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L)
    (hsin : ∀ c : ℝ, ∫ t, Real.sin (c * t) ∂ψ = 0) (N : ℝ) (a n : ℕ) :
    ∫ t, Real.cos (2 * π * n * ((N + t) / a)) ∂ψ
      = Real.cos (2 * π * n * N / a) * cosHat ψ (n / a) := by
  have := h.prob
  have hpt : (fun t : ℝ => Real.cos (2 * π * n * ((N + t) / a)))
      = fun t => Real.cos (2 * π * n * N / a) * Real.cos (2 * π * (n / a) * t)
          - Real.sin (2 * π * n * N / a) * Real.sin ((2 * π * (n / a)) * t) := by
    funext t
    rw [show 2 * π * (n : ℝ) * ((N + t) / a) = 2 * π * n * N / a + 2 * π * (n / a) * t by ring,
      Real.cos_add]
  have hc : Integrable (fun t : ℝ => Real.cos (2 * π * (n / a) * t)) ψ :=
    Integrable.of_bound
      (by fun_prop : Continuous fun t : ℝ => Real.cos (2 * π * (n / a) * t)).aestronglyMeasurable
      1 (ae_of_all _ (fun t => by
        rw [Real.norm_eq_abs]; exact Real.abs_cos_le_one _))
  have hs : Integrable (fun t : ℝ => Real.sin ((2 * π * (n / a)) * t)) ψ :=
    Integrable.of_bound
      (by fun_prop : Continuous fun t : ℝ => Real.sin ((2 * π * (n / a)) * t)).aestronglyMeasurable
      1 (ae_of_all _ (fun t => by
        rw [Real.norm_eq_abs]; exact Real.abs_sin_le_one _))
  rw [hpt, integral_sub (hc.const_mul _) (hs.const_mul _), integral_const_mul,
    integral_const_mul, hsin]
  unfold cosHat
  ring

/-- **(3.2) with the multiplier.**  For `L ≤ N` and `ψ` with vanishing sine moments:
`Osc = -(1/(2π²)) Σ_{a≤Y} a Σ_n cos(2πnN/a) ψ̂(n/a) / n²`. -/
theorem oscS_fourier_symm {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L)
    (hsin : ∀ c : ℝ, ∫ t, Real.sin (c * t) ∂ψ = 0) (N : ℝ) (hNL : L ≤ N) (Y : ℕ) :
    oscS ψ N Y = -(1 / (2 * π ^ 2)) * ∑ a ∈ Ioc 0 Y, (a : ℝ) *
      ∑' n : ℕ, 1 / (n : ℝ) ^ 2 * (Real.cos (2 * π * n * N / a) * cosHat ψ (n / a)) := by
  rw [oscS_fourier h N hNL Y]
  congr 1
  refine Finset.sum_congr rfl (fun a _ => ?_)
  congr 1
  refine tsum_congr (fun n => ?_)
  rw [integral_cos_shift h hsin N a n]

end ThreeTen
end DirichletDivisor
