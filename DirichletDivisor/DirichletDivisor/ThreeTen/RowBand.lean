module

public import DirichletDivisor.ThreeTen.RowNoSaddle
public import DirichletDivisor.ThreeTen.WindowQuadrature
public import DirichletDivisor.ThreeTen.RowAssembly

set_option linter.style.whitespace false

@[expose] public section

/-!
# Boundary-band rows: Lemma A to the left of the band, trapezoid on the band

When the saddle `x₀ = √(c/ν)` is near the right endpoint `Y` of a row, split `[m, Y]` at
`p < x₀`:

* `[m, p]` has no saddle — exact `J`-fold Lemma A (`row_nosaddle_left`);
* `[p, Y] = [p, p + nη]` is integrated by the composite trapezoid rule with error
  `n η³ C / 8`, `C ≥ ‖g''‖`, `g = φ · e(F)` (`trap_of_contDiffOn`).

`row_band` is the resulting certified row value.  This is Lemma B of the plan, applied to the
band rows whose saddle is too close to `Y` for the window.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory

theorem contDiffOn_Fphase (c ν : ℝ) : ContDiffOn ℝ ⊤ (Fphase c ν) (Set.Ioi 0) := by
  show ContDiffOn ℝ ⊤ (fun x : ℝ => -c / x - ν * x) (Set.Ioi 0)
  exact (contDiffOn_const.div contDiffOn_id (fun x hx => (Set.mem_Ioi.mp hx).ne')).sub
    (contDiffOn_const.mul contDiffOn_id)

theorem contDiffOn_eF_Fphase (c ν : ℝ) : ContDiffOn ℝ ⊤ (eF (Fphase c ν)) (Set.Ioi 0) := by
  have hFc : ContDiffOn ℝ ⊤ (fun x : ℝ => ((Fphase c ν x : ℝ) : ℂ)) (Set.Ioi 0) := by
    first
      | exact Complex.ofRealCLM.contDiff.comp_contDiffOn (contDiffOn_Fphase c ν)
      | exact (Complex.ofRealCLM.contDiff.comp_contDiffOn (contDiffOn_Fphase c ν) :)
  show ContDiffOn ℝ ⊤
    (fun x : ℝ => Complex.exp (2 * Real.pi * I * ((Fphase c ν x : ℝ) : ℂ))) (Set.Ioi 0)
  exact (contDiffOn_const.mul hFc).cexp

/-- The composite trapezoid rule for a function smooth on an open set. -/
theorem trap_of_contDiffOn (g : ℝ → ℂ) {U : Set ℝ} (hU : IsOpen U) (hg : ContDiffOn ℝ ⊤ g U)
    (a η C : ℝ) (n : ℕ) (hη : 0 ≤ η) (hsub : Set.Icc a (a + n * η) ⊆ U)
    (hC : ∀ t ∈ Set.Icc a (a + n * η), ‖deriv (deriv g) t‖ ≤ C) :
    ‖(∫ t in a..a + n * η, g t)
        - ∑ i ∈ Finset.range n, (η : ℂ) * (g (a + i * η) + g (a + (i + 1) * η)) / 2‖
      ≤ n * (η ^ 3 * C / 8) := by
  have hd1 := hg.differentiableOn (by simp)
  have hg1 : ContDiffOn ℝ ⊤ (deriv g) U := hg.deriv_of_isOpen hU le_top
  have hd2 := hg1.differentiableOn (by simp)
  have hg2 : ContDiffOn ℝ ⊤ (deriv (deriv g)) U := hg1.deriv_of_isOpen hU le_top
  exact trap_composite g (deriv g) (deriv (deriv g)) a η (a + n * η) C hη
    (fun t ht => (hd1.differentiableAt (hU.mem_nhds (hsub ht))).hasDerivAt)
    (fun t ht => (hd2.differentiableAt (hU.mem_nhds (hsub ht))).hasDerivAt)
    (hg2.continuousOn.mono hsub) hC n le_rfl

/-- **Boundary-band row.**  `0 < m ≤ p < x₀`, band `[p, p + nη]`. -/
theorem row_band (c ν : ℝ) (hc : 0 < c) (hν : 0 < ν) (φ : ℝ → ℂ) (m p : ℝ)
    (hm : 0 < m) (hmp : m ≤ p) (hpx : p < Real.sqrt (c / ν))
    (hφs : ContDiffOn ℝ ⊤ φ (Set.Ioi 0)) (J : ℕ) (η C : ℝ) (n : ℕ) (hη : 0 ≤ η)
    (hC : ∀ t ∈ Set.Icc p (p + n * η),
      ‖deriv (deriv (fun x => φ x * eF (Fphase c ν) x)) t‖ ≤ C) :
    ‖(∫ x in m..p + n * η, φ x * eF (Fphase c ν) x)
        - ∑ j ∈ Finset.range J,
            (qA φ (Fphase1 c ν) j p * eF (Fphase c ν) p
              - qA φ (Fphase1 c ν) j m * eF (Fphase c ν) m)
        - ∑ i ∈ Finset.range n, (η : ℂ)
            * (φ (p + i * η) * eF (Fphase c ν) (p + i * η)
              + φ (p + (i + 1) * η) * eF (Fphase c ν) (p + (i + 1) * η)) / 2‖
      ≤ (∫ x in m..p, ‖lemA φ (Fphase1 c ν) J x‖) + n * (η ^ 3 * C / 8) := by
  have hgs : ContDiffOn ℝ ⊤ (fun x => φ x * eF (Fphase c ν) x) (Set.Ioi 0) :=
    hφs.mul (contDiffOn_eF_Fphase c ν)
  have hpn : p ≤ p + n * η := by
    have : (0 : ℝ) ≤ n * η := mul_nonneg (Nat.cast_nonneg n) hη
    linarith
  have hp0 : 0 < p := lt_of_lt_of_le hm hmp
  have i1 : IntervalIntegrable (fun x => φ x * eF (Fphase c ν) x) volume m p :=
    (hgs.continuousOn.mono (fun x (hx : x ∈ Set.Icc m p) => lt_of_lt_of_le hm hx.1)).intervalIntegrable_of_Icc hmp
  have i2 : IntervalIntegrable (fun x => φ x * eF (Fphase c ν) x) volume p (p + n * η) :=
    (hgs.continuousOn.mono
      (fun x (hx : x ∈ Set.Icc p (p + n * η)) => lt_of_lt_of_le hp0 hx.1)).intervalIntegrable_of_Icc hpn
  have hsplit : (∫ x in m..p + n * η, φ x * eF (Fphase c ν) x)
      = (∫ x in m..p, φ x * eF (Fphase c ν) x) + ∫ x in p..p + n * η, φ x * eF (Fphase c ν) x :=
    (intervalIntegral.integral_add_adjacent_intervals i1 i2).symm
  have hleft := row_nosaddle_left c ν hc hν φ m p hm hmp hpx hφs J
  have htrap : ‖(∫ x in p..p + n * η, φ x * eF (Fphase c ν) x)
      - ∑ i ∈ Finset.range n, (η : ℂ)
          * (φ (p + i * η) * eF (Fphase c ν) (p + i * η)
            + φ (p + (i + 1) * η) * eF (Fphase c ν) (p + (i + 1) * η)) / 2‖
      ≤ n * (η ^ 3 * C / 8) :=
    trap_of_contDiffOn (fun x => φ x * eF (Fphase c ν) x) isOpen_Ioi hgs p η C n hη
      (fun x hx => lt_of_lt_of_le hp0 hx.1) hC
  have hrem : ‖∫ x in m..p, lemA φ (Fphase1 c ν) J x * eF (Fphase c ν) x‖
      ≤ ∫ x in m..p, ‖lemA φ (Fphase1 c ν) J x‖ :=
    norm_integral_eF_le (Fphase c ν) (lemA φ (Fphase1 c ν) J) m p hmp
  rw [hsplit, hleft]
  refine le_trans (le_of_eq ?_) ((norm_add_le _ _).trans (add_le_add hrem htrap))
  congr 1
  ring

end ThreeTen
end DirichletDivisor
