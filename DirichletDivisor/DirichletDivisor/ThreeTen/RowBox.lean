import DirichletDivisor.ThreeTen.RowSplit
import DirichletDivisor.ThreeTen.RowModel

set_option linter.style.whitespace false

/-!
# Interior-saddle rows of the box-spline B-process

For frequency `n ≥ 1`, Poisson index `k ≥ 1` and `N > 0`, the stationary half of a Poisson
row (`RowSplit`) is `Re ∫_m^Y A(t) e(Fphase (nN) k t) dt` with `A = ampR` (smooth on
`(0, ∞)`, `contDiffOn_ampR_top`).  When the saddle `x₀ = √(nN/k)` lies strictly inside
`[m, Y]`, `row_model` with `A = m`, `B = Y` evaluates it: the window by the model chirp and the
two outer pieces by Lemma A, with exact endpoint terms at `t = m, Y` (`row_box`).
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Real Complex

theorem contDiffOn_ampR_top {h : ℝ} (hh : 0 < h) (r : ℕ) {n : ℕ} (hn : 1 ≤ n) :
    ContDiffOn ℝ ⊤ (ampR h r n) (Set.Ioi 0) := by
  have hn0 : (0 : ℝ) < n := by
    have : (1 : ℝ) ≤ n := by exact_mod_cast hn
    linarith
  have hid : ContDiffOn ℝ ⊤ (fun a : ℝ => a) (Set.Ioi 0) := contDiffOn_id
  have hne : ∀ a ∈ Set.Ioi (0 : ℝ), a ≠ 0 := fun a ha => (Set.mem_Ioi.mp ha).ne'
  have hx : ContDiffOn ℝ ⊤ (fun a : ℝ => 2 * π * (n / a) * h) (Set.Ioi 0) :=
    (contDiffOn_const.mul (contDiffOn_const.div hid hne)).mul contDiffOn_const
  have hxne : ∀ a ∈ Set.Ioi (0 : ℝ), 2 * π * (n / a) * h ≠ 0 := by
    intro a ha
    exact (mul_pos (mul_pos (mul_pos two_pos Real.pi_pos) (div_pos hn0 (Set.mem_Ioi.mp ha)))
      hh).ne'
  have hsinc : ContDiffOn ℝ ⊤
      (fun a : ℝ => Real.sin (2 * π * (n / a) * h) / (2 * π * (n / a) * h)) (Set.Ioi 0) :=
    (Real.contDiff_sin.comp_contDiffOn hx).div hx hxne
  exact hid.mul (hsinc.pow r)

theorem contDiffOn_ampR_complex {h : ℝ} (hh : 0 < h) (r : ℕ) {n : ℕ} (hn : 1 ≤ n) :
    ContDiffOn ℝ ⊤ (fun t : ℝ => (ampR h r n t : ℂ)) (Set.Ioi 0) := by
  first
    | exact Complex.ofRealCLM.contDiff.comp_contDiffOn (contDiffOn_ampR_top hh r hn)
    | exact (Complex.ofRealCLM.contDiff.comp_contDiffOn (contDiffOn_ampR_top hh r hn) :)

/-- **Interior-saddle row.**  `m < p < x₀ < r < Y`, `χ = 1` on `[p, r]`, `χ = 0` off
`(m, Y)`. -/
theorem row_box {h : ℝ} (hh : 0 < h) (rr : ℕ) (N : ℝ) (hN : 0 < N) {n k : ℕ} (hn : 1 ≤ n)
    (hk : 1 ≤ k) (χ : ℝ → ℂ) (m Y : ℕ) (hm : 1 ≤ m) (p r : ℝ) (hmp : (m : ℝ) ≤ p)
    (hpr : p ≤ r) (hrY : r ≤ Y)
    (hpx : p < Real.sqrt (n * N / k)) (hxr : Real.sqrt (n * N / k) < r)
    (hχs : ContDiff ℝ ⊤ χ) (hχ1 : ∀ x ∈ Set.Icc p r, χ x = 1)
    (hχ0 : ∀ x : ℝ, x ≤ m ∨ (Y : ℝ) ≤ x → χ x = 0) (K J : ℕ) :
    let φ : ℝ → ℂ := fun t => (ampR h rr n t : ℂ)
    let c : ℝ := n * N
    let ν : ℝ := k
    ‖(∫ x in (m : ℝ)..Y, φ x * eF (Fphase c ν) x)
        - Complex.exp (2 * Real.pi * I * (-2 * Real.sqrt (c * ν) : ℝ))
          * ((∑ j ∈ Finset.range K,
              stepFactor (Real.sqrt (c * ν)) ^ j
                * chainT (fun i => iteratedDeriv i
                    (windowG (fun x => χ x * φ x) (Real.sqrt (c / ν)))) j 0 0)
              * gammaChirp (Real.sqrt (c * ν)))
        - ∑ j ∈ Finset.range J,
            (qA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) j p * eF (Fphase c ν) p
              - qA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) j m * eF (Fphase c ν) m)
        - ∑ j ∈ Finset.range J,
            (qA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) j Y * eF (Fphase c ν) Y
              - qA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) j r * eF (Fphase c ν) r)‖
      ≤ (1 / (4 * Real.pi * Real.sqrt (c * ν))) ^ K
          * chainMaj (fun i => iteratedDeriv i
              (windowG (fun x => χ x * φ x) (Real.sqrt (c / ν)))) K 0
        + (∫ x in (m : ℝ)..p, ‖lemA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) J x‖)
        + ∫ x in r..Y, ‖lemA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) J x‖ := by
  intro φ c ν
  have hm0 : (0 : ℝ) < m := by
    have : (1 : ℝ) ≤ m := by exact_mod_cast hm
    linarith
  have hn0 : (0 : ℝ) < n := by
    have : (1 : ℝ) ≤ n := by exact_mod_cast hn
    linarith
  have hk0 : (0 : ℝ) < k := by
    have : (1 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  have hc : 0 < c := mul_pos hn0 hN
  exact row_model c ν hc hk0 φ χ m p r Y hm0 hmp hpr hrY hpx hxr
    (contDiffOn_ampR_complex hh rr hn) hχs hχ1 hχ0 K J

end ThreeTen
end DirichletDivisor
