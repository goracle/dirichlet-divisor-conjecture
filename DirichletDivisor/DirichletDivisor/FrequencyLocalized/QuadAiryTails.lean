module

public import DirichletDivisor.FrequencyLocalized.QuadAiryNoSaddle
public import DirichletDivisor.FrequencyLocalized.QuadAirySaddleBridge

@[expose] public section

set_option linter.style.whitespace false

/-!
# Tails of the (5.27) integral away from the saddle

At the saddle `y0` (`3 c y0 + η₄ = -s`, `φ'(y0) = 0`, `s > 0`) the phase derivative factors as
`φ'(y) = (y - y0)(3c(y - y0) - 2s)` and `φ''(y) = 6c(y - y0) - 2s`.  On `|y - y0| ≤ U` with
`3|c|U ≤ s` one has `φ'' ≤ 0` and `|φ'| ≥ s |y - y0|`, so for `δ ≤ |y - y0| ≤ U` the first-derivative
test gives `‖∫‖ ≤ 2 (·)^j · 3/(2π s δ)` on each tail.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem airy_phase_deriv_factor (c η4 η3 y0 s : ℝ) (hp : 3 * c * y0 + η4 = -s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (y : ℝ) :
    3 * c * y ^ 2 + 2 * η4 * y + η3 = (y - y0) * (3 * c * (y - y0) - 2 * s) := by
  have hη4 : η4 = -s - 3 * c * y0 := by linarith
  have hη3 : η3 = -(3 * c * y0 ^ 2) - 2 * η4 * y0 := by linarith
  rw [hη3, hη4]
  ring

theorem airy_phase_curv_factor (c η4 y0 s : ℝ) (hp : 3 * c * y0 + η4 = -s) (y : ℝ) :
    6 * c * y + 2 * η4 = 6 * c * (y - y0) - 2 * s := by
  have hη4 : η4 = -s - 3 * c * y0 := by linarith
  rw [hη4]
  ring

theorem airy_tail_right (c η4 η3 η0 y0 s δ U : ℝ) (j : ℕ) (hp : 3 * c * y0 + η4 = -s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (hs : 0 < s) (hδ : 0 < δ) (hδU : δ ≤ U)
    (hcU : 3 * |c| * U ≤ s) (ha : 0 ≤ y0 + δ) :
    ‖∫ y in (y0 + δ)..(y0 + U), airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * (y0 + U) ^ j * (3 / (2 * Real.pi * (s * δ))) := by
  have hU : 0 ≤ U := hδ.le.trans hδU
  have key : ∀ x ∈ Set.Icc (y0 + δ) (y0 + U), δ ≤ x - y0 ∧ x - y0 ≤ U ∧
      3 * c * (x - y0) ≤ s := by
    intro x hx
    have h1 : δ ≤ x - y0 := by linarith [hx.1]
    have h2 : x - y0 ≤ U := by linarith [hx.2]
    have h0 : 0 ≤ x - y0 := by linarith
    have h3 : c * (x - y0) ≤ |c| * (x - y0) :=
      mul_le_mul_of_nonneg_right (le_abs_self c) h0
    have h4 : 3 * |c| * (x - y0) ≤ 3 * |c| * U :=
      mul_le_mul_of_nonneg_left h2 (by positivity)
    exact ⟨h1, h2, by nlinarith⟩
  refine airy_no_saddle_bound_two c η4 η3 η0 (y0 + δ) (y0 + U) (s * δ) j (by linarith) ha
    (mul_pos hs hδ) (Or.inr ?_) (Or.inr ?_)
  · intro x hx
    obtain ⟨h1, h2, h3⟩ := key x hx
    rw [airy_phase_deriv_factor c η4 η3 y0 s hp hq x]
    have h5 : (x - y0) * (3 * c * (x - y0) - 2 * s) ≤ (x - y0) * (-s) :=
      mul_le_mul_of_nonneg_left (by linarith) (by linarith)
    nlinarith [mul_le_mul_of_nonneg_left h1 hs.le]
  · intro x hx
    obtain ⟨h1, h2, h3⟩ := key x hx
    rw [airy_phase_curv_factor c η4 y0 s hp x]
    linarith

theorem airy_tail_left (c η4 η3 η0 y0 s δ U : ℝ) (j : ℕ) (hp : 3 * c * y0 + η4 = -s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (hs : 0 < s) (hδ : 0 < δ) (hδU : δ ≤ U)
    (hcU : 3 * |c| * U ≤ s) (ha : 0 ≤ y0 - U) :
    ‖∫ y in (y0 - U)..(y0 - δ), airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * (y0 - δ) ^ j * (3 / (2 * Real.pi * (s * δ))) := by
  have hU : 0 ≤ U := hδ.le.trans hδU
  have key : ∀ x ∈ Set.Icc (y0 - U) (y0 - δ), x - y0 ≤ -δ ∧ -U ≤ x - y0 ∧
      3 * c * (x - y0) ≤ s := by
    intro x hx
    have h1 : x - y0 ≤ -δ := by linarith [hx.2]
    have h2 : -U ≤ x - y0 := by linarith [hx.1]
    have h0 : 0 ≤ -(x - y0) := by linarith
    have h3 : c * (-(x - y0)) ≥ -(|c| * (-(x - y0))) := by
      have := mul_le_mul_of_nonneg_right (neg_abs_le c) h0
      linarith
    have h4 : 3 * |c| * (-(x - y0)) ≤ 3 * |c| * U :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    have h6 : c * (x - y0) ≤ |c| * (-(x - y0)) := by
      have := mul_le_mul_of_nonneg_right (le_abs_self (-c)) h0
      nlinarith [abs_neg c]
    exact ⟨h1, h2, by nlinarith⟩
  refine airy_no_saddle_bound_two c η4 η3 η0 (y0 - U) (y0 - δ) (s * δ) j (by linarith) ha
    (mul_pos hs hδ) (Or.inl ?_) (Or.inr ?_)
  · intro x hx
    obtain ⟨h1, h2, h3⟩ := key x hx
    rw [airy_phase_deriv_factor c η4 η3 y0 s hp hq x]
    have hf : 3 * c * (x - y0) - 2 * s ≤ -s := by linarith
    nlinarith [mul_nonneg (by linarith : 0 ≤ -(x - y0) - δ) (by linarith : 0 ≤ -(3 * c * (x - y0) - 2 * s) - s)]
  · intro x hx
    obtain ⟨h1, h2, h3⟩ := key x hx
    rw [airy_phase_curv_factor c η4 y0 s hp x]
    linarith

/-- **Three-piece evaluation of (5.27) around a real saddle.** On `[y0 - U, y0 + U]` with
`5 |c| U ≤ s`, the integral equals the explicit saddle approximation on `[y0 - δ, y0 + δ]`
(`airy_saddle_total` with `K = K2 = δ`, `R = R2 = δ √2`) up to the two first-derivative tails and the
saddle error budget. -/
theorem airy_three_piece (c η4 η3 η0 y0 s δ U : ℝ) (j : ℕ) (hp : 3 * c * y0 + η4 = -s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (hs : 0 < s) (hδ : 0 < δ) (hδU : δ ≤ U)
    (hcU : 5 * |c| * U ≤ s) (ha : 0 ≤ y0 - U)
    (T T' T2 T2' : ℝ) (n nE n2 nE2 : ℕ)
    (hn : 0 < n) (hnE : 0 < nE) (hn2 : 0 < n2) (hnE2 : 0 < nE2)
    (hT : 0 < T) (hTR : T ≤ δ * Real.sqrt 2) (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1)
    (hT' : 0 < T') (hT'K : T' ≤ δ)
    (hQ : 4 * Real.pi * s * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (hT2 : 0 < T2) (hT2R : T2 ≤ δ * Real.sqrt 2) (hz2 : 2 * Real.pi * |c| * T2 ^ 3 ≤ 1)
    (hT2' : 0 < T2') (hT2'K : T2' ≤ δ)
    (hQ2 : 4 * Real.pi * s * T2' ^ 2 + 2 * Real.pi * |c| * T2' ^ 3 ≤ 1) :
    ‖(∫ y in (y0 - U)..(y0 + U), airyPhaseTerm c η4 η3 η0 j y) -
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) s δ n2 nE2 +
                saddleTotalApprox i c s δ n nE)‖ ≤
      2 * (y0 - δ) ^ j * (3 / (2 * Real.pi * (s * δ))) +
        2 * (y0 + U) ^ j * (3 / (2 * Real.pi * (s * δ))) +
        ∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖ *
            (saddleTotalErr i (-c) s δ (δ * Real.sqrt 2) T2 T2' n2 nE2 +
              saddleTotalErr i c s δ (δ * Real.sqrt 2) T T' n nE) := by
  have hU : 0 ≤ U := hδ.le.trans hδU
  have hcU3 : 3 * |c| * U ≤ s := by nlinarith [mul_nonneg (abs_nonneg c) hU]
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hsq : Real.sqrt 2 ≤ 3 / 2 := by nlinarith [Real.sqrt_nonneg 2]
  have hR : 0 < δ * Real.sqrt 2 := mul_pos hδ (Real.sqrt_pos.2 (by norm_num))
  have hKdef : δ = (δ * Real.sqrt 2) * (Real.sqrt 2 / 2) := by
    linear_combination (-(δ) / 2) * h2
  have hcR : |c| * (δ * Real.sqrt 2) ≤ s / 3 := by
    have e1 : |c| * δ ≤ |c| * U := mul_le_mul_of_nonneg_left hδU (abs_nonneg c)
    have e2 : |c| * (δ * Real.sqrt 2) ≤ (|c| * δ) * (3 / 2) := by
      calc |c| * (δ * Real.sqrt 2) = (|c| * δ) * Real.sqrt 2 := by ring
        _ ≤ (|c| * δ) * (3 / 2) :=
          mul_le_mul_of_nonneg_left hsq (mul_nonneg (abs_nonneg c) hδ.le)
    nlinarith
  have hsaddle := airy_saddle_total c η4 η3 η0 y0 s hp hq j (δ * Real.sqrt 2) δ T T' n nE
    (δ * Real.sqrt 2) δ T2 T2' n2 nE2 hKdef hKdef hn hnE hn2 hnE2 hs hR hcR hR hcR hT hTR hz
    hT' hT'K hQ hT2 hT2R hz2 hT2' hT2'K hQ2
  have hc := airyPhaseTerm_continuous c η4 η3 η0 j
  have hI : ∀ x y : ℝ, IntervalIntegrable (airyPhaseTerm c η4 η3 η0 j) MeasureTheory.volume x y :=
    fun x y => hc.intervalIntegrable x y
  have hs1 := intervalIntegral.integral_add_adjacent_intervals
    (hI (y0 - U) (y0 - δ)) (hI (y0 - δ) (y0 + U))
  have hs2 := intervalIntegral.integral_add_adjacent_intervals
    (hI (y0 - δ) (y0 + δ)) (hI (y0 + δ) (y0 + U))
  have hA := airy_tail_left c η4 η3 η0 y0 s δ U j hp hq hs hδ hδU hcU3 ha
  have hC := airy_tail_right c η4 η3 η0 y0 s δ U j hp hq hs hδ hδU hcU3 (by linarith)
  set A := ∫ y in (y0 - U)..(y0 - δ), airyPhaseTerm c η4 η3 η0 j y with hAdef
  set B := ∫ y in (y0 - δ)..(y0 + δ), airyPhaseTerm c η4 η3 η0 j y with hBdef
  set C := ∫ y in (y0 + δ)..(y0 + U), airyPhaseTerm c η4 η3 η0 j y with hCdef
  have htot : (∫ y in (y0 - U)..(y0 + U), airyPhaseTerm c η4 η3 η0 j y) = A + B + C := by
    rw [← hs1, ← hs2]
    ring
  have hsB : (y0 - δ) = y0 - δ := rfl
  rw [htot]
  set S := Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) s δ n2 nE2 +
                saddleTotalApprox i c s δ n nE) with hSdef
  have hsplit : A + B + C - S = A + (B - S) + C := by ring
  rw [hsplit]
  calc ‖A + (B - S) + C‖ ≤ ‖A + (B - S)‖ + ‖C‖ := norm_add_le _ _
    _ ≤ (‖A‖ + ‖B - S‖) + ‖C‖ := by gcongr; exact norm_add_le _ _
    _ ≤ _ := by linarith [hA, hC, hsaddle]


/-- **Asymmetric three-piece evaluation** (left reach `U1`, right reach `U2`). On `[y0 - U, y0 + U]` with
`5 |c| U ≤ s`, the integral equals the explicit saddle approximation on `[y0 - δ, y0 + δ]`
(`airy_saddle_total` with `K = K2 = δ`, `R = R2 = δ √2`) up to the two first-derivative tails and the
saddle error budget. -/
theorem airy_three_piece_asym (c η4 η3 η0 y0 s δ U1 U2 : ℝ) (j : ℕ) (hp : 3 * c * y0 + η4 = -s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (hs : 0 < s) (hδ : 0 < δ) (hδU : δ ≤ U1) (hδU2 : δ ≤ U2)
    (hcU : 5 * |c| * U1 ≤ s) (hcU2 : 3 * |c| * U2 ≤ s) (ha : 0 ≤ y0 - U1)
    (T T' T2 T2' : ℝ) (n nE n2 nE2 : ℕ)
    (hn : 0 < n) (hnE : 0 < nE) (hn2 : 0 < n2) (hnE2 : 0 < nE2)
    (hT : 0 < T) (hTR : T ≤ δ * Real.sqrt 2) (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1)
    (hT' : 0 < T') (hT'K : T' ≤ δ)
    (hQ : 4 * Real.pi * s * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (hT2 : 0 < T2) (hT2R : T2 ≤ δ * Real.sqrt 2) (hz2 : 2 * Real.pi * |c| * T2 ^ 3 ≤ 1)
    (hT2' : 0 < T2') (hT2'K : T2' ≤ δ)
    (hQ2 : 4 * Real.pi * s * T2' ^ 2 + 2 * Real.pi * |c| * T2' ^ 3 ≤ 1) :
    ‖(∫ y in (y0 - U1)..(y0 + U2), airyPhaseTerm c η4 η3 η0 j y) -
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) s δ n2 nE2 +
                saddleTotalApprox i c s δ n nE)‖ ≤
      2 * (y0 - δ) ^ j * (3 / (2 * Real.pi * (s * δ))) +
        2 * (y0 + U2) ^ j * (3 / (2 * Real.pi * (s * δ))) +
        ∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖ *
            (saddleTotalErr i (-c) s δ (δ * Real.sqrt 2) T2 T2' n2 nE2 +
              saddleTotalErr i c s δ (δ * Real.sqrt 2) T T' n nE) := by
  have hU : 0 ≤ U1 := hδ.le.trans hδU
  have hcU3 : 3 * |c| * U1 ≤ s := by nlinarith [mul_nonneg (abs_nonneg c) hU]
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hsq : Real.sqrt 2 ≤ 3 / 2 := by nlinarith [Real.sqrt_nonneg 2]
  have hR : 0 < δ * Real.sqrt 2 := mul_pos hδ (Real.sqrt_pos.2 (by norm_num))
  have hKdef : δ = (δ * Real.sqrt 2) * (Real.sqrt 2 / 2) := by
    linear_combination (-(δ) / 2) * h2
  have hcR : |c| * (δ * Real.sqrt 2) ≤ s / 3 := by
    have e1 : |c| * δ ≤ |c| * U1 := mul_le_mul_of_nonneg_left hδU (abs_nonneg c)
    have e2 : |c| * (δ * Real.sqrt 2) ≤ (|c| * δ) * (3 / 2) := by
      calc |c| * (δ * Real.sqrt 2) = (|c| * δ) * Real.sqrt 2 := by ring
        _ ≤ (|c| * δ) * (3 / 2) :=
          mul_le_mul_of_nonneg_left hsq (mul_nonneg (abs_nonneg c) hδ.le)
    nlinarith
  have hsaddle := airy_saddle_total c η4 η3 η0 y0 s hp hq j (δ * Real.sqrt 2) δ T T' n nE
    (δ * Real.sqrt 2) δ T2 T2' n2 nE2 hKdef hKdef hn hnE hn2 hnE2 hs hR hcR hR hcR hT hTR hz
    hT' hT'K hQ hT2 hT2R hz2 hT2' hT2'K hQ2
  have hc := airyPhaseTerm_continuous c η4 η3 η0 j
  have hI : ∀ x y : ℝ, IntervalIntegrable (airyPhaseTerm c η4 η3 η0 j) MeasureTheory.volume x y :=
    fun x y => hc.intervalIntegrable x y
  have hs1 := intervalIntegral.integral_add_adjacent_intervals
    (hI (y0 - U1) (y0 - δ)) (hI (y0 - δ) (y0 + U2))
  have hs2 := intervalIntegral.integral_add_adjacent_intervals
    (hI (y0 - δ) (y0 + δ)) (hI (y0 + δ) (y0 + U2))
  have hA := airy_tail_left c η4 η3 η0 y0 s δ U1 j hp hq hs hδ hδU hcU3 ha
  have hC := airy_tail_right c η4 η3 η0 y0 s δ U2 j hp hq hs hδ hδU2 hcU2 (by linarith)
  set A := ∫ y in (y0 - U1)..(y0 - δ), airyPhaseTerm c η4 η3 η0 j y with hAdef
  set B := ∫ y in (y0 - δ)..(y0 + δ), airyPhaseTerm c η4 η3 η0 j y with hBdef
  set C := ∫ y in (y0 + δ)..(y0 + U2), airyPhaseTerm c η4 η3 η0 j y with hCdef
  have htot : (∫ y in (y0 - U1)..(y0 + U2), airyPhaseTerm c η4 η3 η0 j y) = A + B + C := by
    rw [← hs1, ← hs2]
    ring
  have hsB : (y0 - δ) = y0 - δ := rfl
  rw [htot]
  set S := Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) s δ n2 nE2 +
                saddleTotalApprox i c s δ n nE) with hSdef
  have hsplit : A + B + C - S = A + (B - S) + C := by ring
  rw [hsplit]
  calc ‖A + (B - S) + C‖ ≤ ‖A + (B - S)‖ + ‖C‖ := norm_add_le _ _
    _ ≤ (‖A‖ + ‖B - S‖) + ‖C‖ := by gcongr; exact norm_add_le _ _
    _ ≤ _ := by linarith [hA, hC, hsaddle]

/-- **Tail budget.** The first-derivative tail bound `2 b^j · 3/(2π s δ)` is at most `ε` as soon as
`3 b^j ≤ π s δ ε`; this is the condition used to choose `δ` in the saddle assembly. -/
theorem airy_tail_budget (b s δ ε : ℝ) (j : ℕ) (hb : 0 ≤ b) (hs : 0 < s) (hδ : 0 < δ)
    (hε : 0 < ε) (h : 3 * b ^ j ≤ Real.pi * s * δ * ε) :
    2 * b ^ j * (3 / (2 * Real.pi * (s * δ))) ≤ ε := by
  have hpi := Real.pi_pos
  have hd : 0 < 2 * Real.pi * (s * δ) := by positivity
  have hb' : 0 ≤ b ^ j := pow_nonneg hb j
  rw [← mul_div_assoc, div_le_iff₀ hd]
  nlinarith [hb']

/-- Same for the double-root tails `2 b^j · 3/(2π · 3|c|δ²)`. -/
theorem airy_dr_tail_budget (b c δ ε : ℝ) (j : ℕ) (hb : 0 ≤ b) (hc : c ≠ 0) (hδ : 0 < δ)
    (hε : 0 < ε) (h : b ^ j ≤ Real.pi * |c| * δ ^ 2 * ε) :
    2 * b ^ j * (3 / (2 * Real.pi * (3 * |c| * δ ^ 2))) ≤ ε := by
  have hpi := Real.pi_pos
  have hcp : 0 < |c| := abs_pos.2 hc
  have hd : 0 < 2 * Real.pi * (3 * |c| * δ ^ 2) := by positivity
  rw [← mul_div_assoc, div_le_iff₀ hd]
  nlinarith [pow_nonneg hb j]

/-- **Real-saddle evaluator with explicit `ε`.** The asymmetric three-piece bound, with the two
first-derivative tails each `≤ ε/4` and the saddle error sum `≤ ε/2`, evaluates the integral to `ε`. -/
theorem airy_eval_real_saddle (c η4 η3 η0 y0 s δ U1 U2 : ℝ) (j : ℕ) (hp : 3 * c * y0 + η4 = -s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (hs : 0 < s) (hδ : 0 < δ) (hδU : δ ≤ U1) (hδU2 : δ ≤ U2)
    (hcU : 5 * |c| * U1 ≤ s) (hcU2 : 3 * |c| * U2 ≤ s) (ha : 0 ≤ y0 - U1)
    (T T' T2 T2' : ℝ) (n nE n2 nE2 : ℕ)
    (hn : 0 < n) (hnE : 0 < nE) (hn2 : 0 < n2) (hnE2 : 0 < nE2)
    (hT : 0 < T) (hTR : T ≤ δ * Real.sqrt 2) (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1)
    (hT' : 0 < T') (hT'K : T' ≤ δ)
    (hQ : 4 * Real.pi * s * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (hT2 : 0 < T2) (hT2R : T2 ≤ δ * Real.sqrt 2) (hz2 : 2 * Real.pi * |c| * T2 ^ 3 ≤ 1)
    (hT2' : 0 < T2') (hT2'K : T2' ≤ δ)
    (hQ2 : 4 * Real.pi * s * T2' ^ 2 + 2 * Real.pi * |c| * T2' ^ 3 ≤ 1)
    (ε : ℝ)
    (ht1 : 2 * (y0 - δ) ^ j * (3 / (2 * Real.pi * (s * δ))) ≤ ε / 4)
    (ht2 : 2 * (y0 + U2) ^ j * (3 / (2 * Real.pi * (s * δ))) ≤ ε / 4)
    (hsum : ∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖ *
            (saddleTotalErr i (-c) s δ (δ * Real.sqrt 2) T2 T2' n2 nE2 +
              saddleTotalErr i c s δ (δ * Real.sqrt 2) T T' n nE) ≤ ε / 2) :
    ‖(∫ y in (y0 - U1)..(y0 + U2), airyPhaseTerm c η4 η3 η0 j y) -
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) s δ n2 nE2 +
                saddleTotalApprox i c s δ n nE)‖ ≤ ε := by
  have h := airy_three_piece_asym c η4 η3 η0 y0 s δ U1 U2 j hp hq hs hδ hδU hδU2 hcU hcU2 ha
    T T' T2 T2' n nE n2 nE2 hn hnE hn2 hnE2 hT hTR hz hT' hT'K hQ hT2 hT2R hz2 hT2' hT2'K hQ2
  linarith

end ThreeTen
end DirichletDivisor
