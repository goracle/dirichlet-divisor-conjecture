import DirichletDivisor.BandPartition
import DirichletDivisor.BandWeight

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-! # Smoothness of the partition-of-unity band weight and its Poisson identity

`partWeight T t = ψ(t/T) t⁻²`, supported in `[T, 4T]`, is `C²` on `t > 0` and continuous, so the
relaxed Poisson identity `poisson_band_identity` applies.  The kernel is left as
`bandCos (partWeight T) m M`; its decay is the subject of the next file. -/

/-- The antiderivative `G a = ∫_a^1 η`. -/
noncomputable def etaTail (a : ℝ) : ℝ := ∫ t in a..1, eta t

theorem etaTail_hasDerivAt (a : ℝ) : HasDerivAt etaTail (-eta a) a := by
  have h : HasDerivAt (fun u : ℝ => ∫ x in (1 : ℝ)..u, eta x) (eta a) a :=
    (eta_continuous.integral_hasStrictDerivAt 1 a).hasDerivAt
  have e : etaTail = fun u : ℝ => -(∫ x in (1 : ℝ)..u, eta x) := by
    funext u
    unfold etaTail
    rw [intervalIntegral.integral_symm]
  rw [e]
  exact h.neg

theorem etaTail_contDiff : ContDiff ℝ 2 etaTail := by
  have hdiff : Differentiable ℝ etaTail := fun a => (etaTail_hasDerivAt a).differentiableAt
  have hder : deriv etaTail = fun a => -eta a := by
    funext a
    exact (etaTail_hasDerivAt a).deriv
  have hcd : ContDiff ℝ 1 (deriv etaTail) := by
    rw [hder]
    exact (eta_contDiff.of_le (by norm_num)).neg
  have key : ContDiff ℝ (1 + 1) etaTail := by
    first
      | exact (contDiff_succ_iff_deriv (n := 1)).2 ⟨hdiff, fun h => by simp at h, hcd⟩
      | exact (contDiff_succ_iff_deriv (n := 1)).2 ⟨hdiff, hcd⟩
  have e : (1 + 1 : WithTop ℕ∞) = 2 := by norm_num
  rw [e] at key
  exact key

theorem thetaCut_contDiff : ContDiff ℝ 2 thetaCut := by
  have : thetaCut = fun v => etaTail (2 * v - 3) := by
    funext v
    rfl
  rw [this]
  exact etaTail_contDiff.comp (by fun_prop)

theorem thetaBand_contDiff : ContDiff ℝ 2 thetaBand := by
  have : thetaBand = fun v => thetaCut (v / 2) - thetaCut v := by
    funext v
    rfl
  rw [this]
  exact (thetaCut_contDiff.comp (by fun_prop)).sub thetaCut_contDiff

/-- The partition-of-unity band weight `ψ(t/T) t⁻²`. -/
noncomputable def partWeight (T t : ℝ) : ℝ := thetaBand (t / T) * t ^ (-2 : ℝ)

theorem partWeight_zero_of_le (T : ℝ) (hT : 0 < T) (t : ℝ) (ht : t ≤ T) :
    partWeight T t = 0 := by
  unfold partWeight
  rw [thetaBand_zero_of_le _ (by rw [div_le_one hT]; exact ht), zero_mul]

theorem partWeight_zero_of_ge (T : ℝ) (hT : 0 < T) (t : ℝ) (ht : 4 * T ≤ t) :
    partWeight T t = 0 := by
  unfold partWeight
  rw [thetaBand_zero_of_ge _ (by rw [le_div_iff₀ hT]; linarith), zero_mul]

theorem partWeight_contDiffOn (T : ℝ) (hT : 0 < T) :
    ContDiffOn ℝ 2 (partWeight T) (Set.Ioi 0) := by
  unfold partWeight
  have h1 : ContDiff ℝ 2 (fun t : ℝ => thetaBand (t / T)) :=
    thetaBand_contDiff.comp (by fun_prop)
  exact h1.contDiffOn.mul
    (ContDiffOn.rpow_const_of_ne contDiff_id.contDiffOn (fun x hx => hx.ne'))

theorem partWeight_continuous (T : ℝ) (hT : 0 < T) : Continuous (partWeight T) := by
  rw [continuous_iff_continuousAt]
  intro t
  by_cases ht : 0 < t
  · exact (partWeight_contDiffOn T hT).continuousOn.continuousAt (Ioi_mem_nhds ht)
  · have hlt : t < T := by
      have := not_lt.mp ht
      linarith
    have hev : partWeight T =ᶠ[nhds t] fun _ => (0 : ℝ) := by
      filter_upwards [Iio_mem_nhds hlt] with u hu
      exact partWeight_zero_of_le T hT u (le_of_lt hu)
    exact continuousAt_const.congr hev.symm

theorem partWeight_nonneg (T : ℝ) (hT : 0 < T) (t : ℝ) (ht : 0 ≤ t) : 0 ≤ partWeight T t := by
  unfold partWeight
  exact mul_nonneg (thetaBand_nonneg _ (div_nonneg ht hT.le)) (Real.rpow_nonneg ht _)

/-- Poisson identity for the partition band weight. -/
theorem poisson_partWeight (T : ℝ) (hT : 0 < T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (x : ℝ) :
    HasSum
      (fun k : ℕ => bandCos (partWeight T) m M (x + ((k : ℝ) + 1))
        + bandCos (partWeight T) m M (x - ((k : ℝ) + 1)))
      (∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - bandCos (partWeight T) m M x) := by
  have hmM : m ≤ M := by
    have : (m : ℝ) ≤ M := by linarith
    exact_mod_cast this
  exact poisson_band_identity (partWeight T) (partWeight_contDiffOn T hT)
    (partWeight_continuous T hT) m M hm1 hmM
    (fun t ht => partWeight_zero_of_le T hT t (le_trans ht hmT))
    (fun t ht => partWeight_zero_of_ge T hT t (le_trans hMT ht)) x

end ThreeTen
end DirichletDivisor
