module

public import DirichletDivisor.FrequencyLocalized.QuadXMomentOuter

@[expose] public section

set_option linter.style.whitespace false

/-!
# Taylor expansion of a real exponential weight against the window (WP2 edge band)

`∫₀^w e^{λx} · quadPhase(a,β,x) dx` is, up to `w · (e^{|λ|w} − Σ_{m<n}(|λ|w)^m/m!)`, the finite combination
`Σ_{k<n} (λ^k/k!) ∫₀^w x^k quadPhase(a,β,x) dx` of `x`-moments, which `xmoment_outer_approx` evaluates.  The
tail tends to `0` as `n → ∞`.
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem expTail_eq (t : ℝ) (n : ℕ) :
    Real.exp t - ∑ m ∈ range n, t ^ m / m.factorial =
      ∑' m : ℕ, t ^ (m + n) / (m + n).factorial := by
  have h := NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℝ) t
  rw [← Real.exp_eq_exp_ℝ] at h
  exact ((hasSum_nat_add_iff' n).mpr h).tsum_eq.symm

theorem expTail_mono (n : ℕ) {s t : ℝ} (hs : 0 ≤ s) (hst : s ≤ t) :
    Real.exp s - ∑ m ∈ range n, s ^ m / m.factorial ≤
      Real.exp t - ∑ m ∈ range n, t ^ m / m.factorial := by
  rw [expTail_eq, expTail_eq]
  have hs' := (NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℝ) s).summable
  have ht' := (NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℝ) t).summable
  refine Summable.tsum_le_tsum (fun m => ?_) ?_ ?_
  · gcongr
  · exact (summable_nat_add_iff n).2 hs'
  · exact (summable_nat_add_iff n).2 ht'

theorem expTail_tendsto (t : ℝ) :
    Filter.Tendsto (fun n : ℕ => Real.exp t - ∑ m ∈ range n, t ^ m / m.factorial)
      Filter.atTop (nhds 0) := by
  have h := NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℝ) t
  rw [← Real.exp_eq_exp_ℝ] at h
  have := h.tendsto_sum_nat
  simpa using (tendsto_const_nhds (x := Real.exp t)).sub this

theorem expTail_small (t ε : ℝ) (hε : 0 < ε) :
    ∃ n : ℕ, Real.exp t - ∑ m ∈ range n, t ^ m / m.factorial ≤ ε := by
  have := (expTail_tendsto t).eventually (Iio_mem_nhds hε)
  obtain ⟨n, hn⟩ := this.exists
  exact ⟨n, le_of_lt hn⟩

theorem window_exp_taylor (lam a β w : ℝ) (hw : 0 ≤ w) (n : ℕ) :
    ‖(∫ x in (0 : ℝ)..w, ((Real.exp (lam * x) : ℝ) : ℂ) * quadPhase a β (x : ℂ)) -
        ∑ k ∈ range n, ((lam ^ k / k.factorial : ℝ) : ℂ) *
          ∫ x in (0 : ℝ)..w, (x : ℂ) ^ k * quadPhase a β (x : ℂ)‖ ≤
      w * (Real.exp (|lam| * w) - ∑ m ∈ range n, (|lam| * w) ^ m / m.factorial) := by
  have hφ := quadPhase_real_continuous a β
  have hc : ∀ k : ℕ, IntervalIntegrable (fun x : ℝ => (x : ℂ) ^ k * quadPhase a β (x : ℂ))
      volume 0 w := fun k =>
    ((Complex.continuous_ofReal.pow k).mul hφ).intervalIntegrable _ _
  have hc0 : IntervalIntegrable (fun x : ℝ => ((Real.exp (lam * x) : ℝ) : ℂ) * quadPhase a β (x : ℂ))
      volume 0 w :=
    ((Complex.continuous_ofReal.comp (Real.continuous_exp.comp (continuous_const.mul
      continuous_id))).mul hφ).intervalIntegrable _ _
  have hsum : (∑ k ∈ range n, ((lam ^ k / k.factorial : ℝ) : ℂ) *
        ∫ x in (0 : ℝ)..w, (x : ℂ) ^ k * quadPhase a β (x : ℂ)) =
      ∫ x in (0 : ℝ)..w, ∑ k ∈ range n, ((lam ^ k / k.factorial : ℝ) : ℂ) *
        ((x : ℂ) ^ k * quadPhase a β (x : ℂ)) := by
    rw [intervalIntegral.integral_finsetSum (fun k _ => (hc k).const_mul _)]
    simp only [intervalIntegral.integral_const_mul]
  have hcs : IntervalIntegrable (fun x : ℝ => ∑ k ∈ range n,
      ((lam ^ k / k.factorial : ℝ) : ℂ) * ((x : ℂ) ^ k * quadPhase a β (x : ℂ))) volume 0 w := by
    refine Continuous.intervalIntegrable ?_ _ _
    exact continuous_finsetSum _ (fun k _ => continuous_const.mul
      ((Complex.continuous_ofReal.pow k).mul hφ))
  rw [hsum, ← intervalIntegral.integral_sub hc0 hcs]
  refine (intervalIntegral.norm_integral_le_of_norm_le_const (C := Real.exp (|lam| * w) -
      ∑ m ∈ range n, (|lam| * w) ^ m / m.factorial) (fun x hx => ?_)).trans (by
    rw [sub_zero, abs_of_nonneg hw, mul_comm])
  rw [Set.uIoc_of_le hw] at hx
  have hx0 : 0 ≤ x := hx.1.le
  have hmain := Complex.norm_exp_sub_sum_le_exp_norm_sub_sum ((lam * x : ℝ) : ℂ) n
  have hnorm : ‖quadPhase a β (x : ℂ)‖ = 1 := by
    unfold quadPhase
    rw [Complex.norm_exp]
    simp only [Complex.mul_re, Complex.sub_re, Complex.mul_im, Complex.sub_im, Complex.ofReal_re,
      Complex.ofReal_im, Complex.I_re, Complex.I_im, ← Complex.ofReal_pow, ← Complex.ofReal_mul]
    simp
  have hrw : ((Real.exp (lam * x) : ℝ) : ℂ) * quadPhase a β (x : ℂ) -
      ∑ k ∈ range n, ((lam ^ k / k.factorial : ℝ) : ℂ) * ((x : ℂ) ^ k * quadPhase a β (x : ℂ)) =
      (Complex.exp ((lam * x : ℝ) : ℂ) - ∑ m ∈ range n, ((lam * x : ℝ) : ℂ) ^ m / m.factorial) *
        quadPhase a β (x : ℂ) := by
    rw [sub_mul, Finset.sum_mul, ← Complex.ofReal_exp]
    congr 1
    refine Finset.sum_congr rfl (fun k _ => ?_)
    push_cast
    ring
  show ‖_ - _‖ ≤ _
  rw [hrw, norm_mul, hnorm, mul_one]
  refine hmain.trans ?_
  have hn : ‖((lam * x : ℝ) : ℂ)‖ = |lam| * x := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_mul, abs_of_nonneg hx0]
  rw [hn]
  exact expTail_mono n (by positivity) (mul_le_mul_of_nonneg_left hx.2 (abs_nonneg _))

end ThreeTen
end DirichletDivisor
