module

public import DirichletDivisor.FrequencyLocalized.QuadKWindowValueDc

@[expose] public section

set_option linter.style.whitespace false

/-!
# The full Mordell-kernel window approximant: explicit value (all-negative case)
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

/-- The explicit value of the Mordell-kernel window term (all-negative case). -/
noncomputable def kwinValZc (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m b : ℕ) : ℂ :=
  γ * ((-1 : ℂ) ^ b * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
      (unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)) *
        xmomentShiftVal 0 (q1 + b1) (-(-η)) c K xa xb ε εA j k R m) +
  ∑ i ∈ range b, qampVal (γ * bdLam τ b i) (b0 + -(bdA0 τ β (u0 + β * xa) xa b i))
    (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb ε εA η j R m

noncomputable def kwinErrZc (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η B : ℝ)
    (j R m b : ℕ) : ℝ :=
  ‖γ‖ * ((∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
      ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖ *
        xmomentShiftErr 0 (q1 + b1) (-(-η)) c K xa xb ε εA j k R m) + K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2))))) +
  ∑ i ∈ range b, qampErr (γ * bdLam τ b i) (b0 + -(bdA0 τ β (u0 + β * xa) xa b i))
    (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb ε εA η j R m +
  K ^ j * K * ((xb - xa) * (‖γ‖ * δ))

theorem kterm_conj_window_value_zero (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m b : ℕ) (hτ : 0 < τ) (hq2 : q2 + b2 = 0) (B : ℝ)
    (hB : ∀ x : ℝ, xa ≤ x → x ≤ xb → ‖∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
      (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k) * ((x - xa : ℝ) : ℂ) ^ k‖ ≤ B) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η) (hs : |β| * (xb - xa) ≤ 1 / 20)
    (hseg : ∀ t : ℝ, 0 ≤ t → t ≤ xb - xa → |((u0 + β * xa) - b) + β * t| ≤ 1 / 2)
    (hcell : EdgeCell (2 * τ) ((u0 + β * xa) - b) β (xb - xa)) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        (starRingEnd ℂ) (mordellK τ (u0 + β * x))) -
      kwinValZc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η j R m b‖ ≤
      kwinErrZc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η B j R m b := by
  have hw : 0 ≤ xb - xa := by linarith
  have hcP : Continuous fun x : ℝ => ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
      (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k) * ((x - xa : ℝ) : ℂ) ^ k :=
    continuous_finsetSum _ (fun k _ => continuous_const.mul
      ((Complex.continuous_ofReal.comp (continuous_id.sub continuous_const)).pow k))
  have hcQ : ∀ (a0 a1 a2 : ℝ), Continuous fun x : ℝ => unitPhase (a0 + a1 * x + a2 * x ^ 2) :=
    fun a0 a1 a2 => unitPhase_continuous.comp (by fun_prop)
  -- the approximant
  set P : ℝ → ℂ := fun x => ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
      (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k) * ((x - xa : ℝ) : ℂ) ^ k with hP
  set Bd : ℕ → ℝ → ℂ := fun i x => (γ * bdLam τ b i) *
      unitPhase ((b0 + -(bdA0 τ β (u0 + β * xa) xa b i)) + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) * x +
        (b2 + -(bdA2 τ β)) * x ^ 2) with hBd
  have hcB : ∀ i, Continuous (Bd i) := fun i => continuous_const.mul (hcQ _ _ _)
  set W' : ℝ → ℂ := fun x => ((γ * (-1 : ℂ) ^ b) * (unitPhase (b0 + b1 * x + b2 * x ^ 2) * P x)) +
      ∑ i ∈ range b, Bd i x with hW'
  have hcW' : Continuous W' := by
    refine (continuous_const.mul ((hcQ _ _ _).mul hcP)).add (continuous_finsetSum _ (fun i _ => hcB i))
  have hcW : Continuous fun x : ℝ => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
      (starRingEnd ℂ) (mordellK τ (u0 + β * x)) :=
    (continuous_const.mul (hcQ _ _ _)).mul
      (Complex.continuous_conj.comp ((mordellK_continuous τ hτ).comp (by fun_prop : Continuous fun x : ℝ => u0 + β * x)))
  have hpt : ∀ x : ℝ, xa ≤ x → x ≤ xb → ‖γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
      (starRingEnd ℂ) (mordellK τ (u0 + β * x)) - W' x‖ ≤ ‖γ‖ * δ := by
    intro x hx1 hx2
    have h := mordellK_window_explicit_conj τ (u0 + β * xa) β (xb - xa) δ b hτ hw hs hseg hδ hcell (x - xa)
      (by linarith) (by linarith)
    have e : u0 + β * x = (u0 + β * xa) + β * (x - xa) := by ring
    rw [e]
    have hW'x : W' x = γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        ((-1 : ℂ) ^ b * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
            (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k) * ((x - xa : ℝ) : ℂ) ^ k +
          ∑ j ∈ range b, (-1 : ℂ) ^ (b - 1 - j) *
            (2 / (Real.sqrt (2 * τ) : ℂ) * unitPhase (-((-1 / 8 - (((u0 + β * xa) - b + j) + 1 / 2) ^ 2 /
              (4 * τ)) + (-(2 * β * (((u0 + β * xa) - b + j) + 1 / 2)) / (4 * τ)) * (x - xa) +
              (-(β ^ 2) / (4 * τ)) * (x - xa) ^ 2)))) := by
      have hA : (γ * (-1 : ℂ) ^ b) * (unitPhase (b0 + b1 * x + b2 * x ^ 2) * P x) =
          γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
            ((-1 : ℂ) ^ b * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
              (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k) * ((x - xa : ℝ) : ℂ) ^ k) := by
        rw [hP]; ring
      have hB : ∑ i ∈ range b, Bd i x = γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
          ∑ j ∈ range b, (-1 : ℂ) ^ (b - 1 - j) *
            (2 / (Real.sqrt (2 * τ) : ℂ) * unitPhase (-((-1 / 8 - (((u0 + β * xa) - b + j) + 1 / 2) ^ 2 /
              (4 * τ)) + (-(2 * β * (((u0 + β * xa) - b + j) + 1 / 2)) / (4 * τ)) * (x - xa) +
              (-(β ^ 2) / (4 * τ)) * (x - xa) ^ 2))) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [bd_phase_eq_conj τ β (u0 + β * xa) xa x b i]
        have e2 := unitPhase_add (b0 + b1 * x + b2 * x ^ 2)
          (-(bdA0 τ β (u0 + β * xa) xa b i) + (-(bdA1 τ β (u0 + β * xa) xa b i)) * x + (-(bdA2 τ β)) * x ^ 2)
        simp only [hBd]
        rw [show (b0 + -(bdA0 τ β (u0 + β * xa) xa b i)) + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) * x +
          (b2 + -(bdA2 τ β)) * x ^ 2 = (b0 + b1 * x + b2 * x ^ 2) +
          (-(bdA0 τ β (u0 + β * xa) xa b i) + (-(bdA1 τ β (u0 + β * xa) xa b i)) * x + (-(bdA2 τ β)) * x ^ 2) by
            ring, e2, bdLam]
        ring
      simp only [hW']
      rw [hA, hB, ← mul_add]
    rw [hW'x, ← mul_sub, norm_mul, norm_mul, unitPhase_norm, mul_one]
    exact mul_le_mul_of_nonneg_left h (norm_nonneg _)
  have hI := remI_err c K j xa xb q0 q1 q2 _ W' (‖γ‖ * δ) hcW hcW' hK.le hxab hpt
  -- decomposition of the approximant
  have hF1 : Continuous fun x : ℝ => (γ * (-1 : ℂ) ^ b) * (unitPhase (b0 + b1 * x + b2 * x ^ 2) * P x) :=
    continuous_const.mul ((hcQ _ _ _).mul hcP)
  have hBs : Continuous fun x : ℝ => ∑ i ∈ range b, Bd i x :=
    continuous_finsetSum _ (fun i _ => hcB i)
  have hdec : remI c K j xa xb q0 q1 q2 W' =
      (γ * (-1 : ℂ) ^ b) * remI c K j xa xb (q0 + b0) (q1 + b1) (q2 + b2) P +
        ∑ i ∈ range b, remI c K j xa xb q0 q1 q2 (Bd i) := by
    have e1 := remI_add c K j xa xb q0 q1 q2 _ _ hF1 hBs
    have e2 := remI_smul c K j xa xb q0 q1 q2 (fun x => unitPhase (b0 + b1 * x + b2 * x ^ 2) * P x)
      (γ * (-1 : ℂ) ^ b)
    have e3 := remI_phase_shift c K j xa xb q0 q1 q2 b0 b1 b2 P
    have e4 := remI_sum c K j xa xb q0 q1 q2 b Bd hcB
    show remI c K j xa xb q0 q1 q2 (fun x => _ + ∑ i ∈ range b, Bd i x) = _
    rw [e1, e2, e3, e4]
  -- polynomial part
  have hvP := rem_term_value_zero (q0 + b0) (q1 + b1) η c K xa xb ε εA 0 B j
    (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ) R m P
    (fun k => (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)) (by rw [hP]; exact hcP) hη hK hxab hε hεA
    le_rfl hB (fun x _ _ => by simp [hP])
  simp only [mul_zero, add_zero] at hvP
  have hz : remI c K j xa xb (q0 + b0) (q1 + b1) (q2 + b2) P =
      remI c K j xa xb (q0 + b0) (q1 + b1) 0 P := by rw [hq2]
  -- boundary parts
  have hbd : ∀ i ∈ range b, ‖remI c K j xa xb q0 q1 q2 (Bd i) -
      qampVal (γ * bdLam τ b i) (b0 + -(bdA0 τ β (u0 + β * xa) xa b i))
        (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb ε εA η j R m‖ ≤
      qampErr (γ * bdLam τ b i) (b0 + -(bdA0 τ β (u0 + β * xa) xa b i))
        (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb ε εA η j R m := by
    intro i _
    exact qamp_rem_value (γ * bdLam τ b i) _ _ _ q0 q1 q2 c K xa xb ε εA η j R m hη hK hxab hε hεA
  -- assemble
  have hmain : ‖remI c K j xa xb q0 q1 q2 W' -
      kwinValZc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η j R m b‖ ≤
      ‖γ‖ * ((∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
        ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖ *
          xmomentShiftErr 0 (q1 + b1) (-(-η)) c K xa xb ε εA j k R m) + K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2))))) +
      ∑ i ∈ range b, qampErr (γ * bdLam τ b i) (b0 + -(bdA0 τ β (u0 + β * xa) xa b i))
    (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb ε εA η j R m := by
    rw [hdec, hz]
    unfold kwinValZc
    have hS : remI c K j xa xb (q0 + b0) (q1 + b1) 0 P -
        ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
          (unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)) *
            xmomentShiftVal 0 (q1 + b1) (-(-η)) c K xa xb ε εA j k R m = _ := rfl
    have hsplit : (γ * (-1 : ℂ) ^ b) * remI c K j xa xb (q0 + b0) (q1 + b1) 0 P +
        ∑ i ∈ range b, remI c K j xa xb q0 q1 q2 (Bd i) -
        (γ * ((-1 : ℂ) ^ b * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
          (unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)) *
            xmomentShiftVal 0 (q1 + b1) (-(-η)) c K xa xb ε εA j k R m) +
        ∑ i ∈ range b, qampVal (γ * bdLam τ b i) (b0 + -(bdA0 τ β (u0 + β * xa) xa b i))
    (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb ε εA η j R m) =
        (γ * (-1 : ℂ) ^ b) * (remI c K j xa xb (q0 + b0) (q1 + b1) 0 P -
          ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
          (unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)) *
            xmomentShiftVal 0 (q1 + b1) (-(-η)) c K xa xb ε εA j k R m) +
        ∑ i ∈ range b, (remI c K j xa xb q0 q1 q2 (Bd i) -
          qampVal (γ * bdLam τ b i) (b0 + -(bdA0 τ β (u0 + β * xa) xa b i))
    (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb ε εA η j R m) := by
      rw [Finset.sum_sub_distrib]
      ring
    rw [hsplit]
    refine (norm_add_le _ _).trans (add_le_add ?_ ((norm_sum_le _ _).trans (Finset.sum_le_sum hbd)))
    rw [norm_mul]
    have hn : ‖γ * (-1 : ℂ) ^ b‖ = ‖γ‖ := by simp
    rw [hn]
    exact mul_le_mul_of_nonneg_left hvP (norm_nonneg _)
  calc _ = ‖(remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
          (starRingEnd ℂ) (mordellK τ (u0 + β * x))) - remI c K j xa xb q0 q1 q2 W') +
        (remI c K j xa xb q0 q1 q2 W' -
          kwinValZc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η j R m b)‖ := by congr 1; ring
    _ ≤ _ := by
      unfold kwinErrZc
      exact (norm_add_le _ _).trans (by linarith [hI, hmain])




end ThreeTen
end DirichletDivisor
