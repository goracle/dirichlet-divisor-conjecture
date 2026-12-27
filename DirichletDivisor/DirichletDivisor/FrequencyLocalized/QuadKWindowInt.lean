module

public import DirichletDivisor.FrequencyLocalized.QuadKWindowValueAllc
public import DirichletDivisor.FrequencyLocalized.MordellPeelSplit
public import DirichletDivisor.FrequencyLocalized.MordellKLink

@[expose] public section

set_option linter.style.whitespace false

/-!
# Any integer branch of the Mordell-kernel window
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem mordellK_neg (τ u : ℝ) : mordellK τ (-u) = mordellK τ u := by
  unfold mordellK
  rw [mordellInt_eq_momentC, mordellInt_eq_momentC]
  congr 2
  rw [Complex.ofReal_neg, mordellMomentC_neg]


/-- Integer-branch parameters: mirror `(u0, β)` to `(-u0, -β)` for negative branches. -/
def intU (n : ℤ) (u0 : ℝ) : ℝ := if 0 ≤ n then u0 else -u0
def intB (n : ℤ) (β : ℝ) : ℝ := if 0 ≤ n then β else -β

theorem mordellK_int_branch (τ u0 β : ℝ) (n : ℤ) (x : ℝ) :
    mordellK τ (u0 + β * x) = mordellK τ (intU n u0 + intB n β * x) := by
  unfold intU intB
  split_ifs
  · rfl
  · rw [← mordellK_neg τ (u0 + β * x)]
    congr 1
    ring

theorem int_branch_abs (n : ℤ) (u0 β x : ℝ) (h : |u0 + β * x - n| ≤ 1 / 2) :
    |(intU n u0 + intB n β * x) - (n.natAbs : ℝ)| ≤ 1 / 2 := by
  unfold intU intB
  split_ifs with hn
  · rw [show (n.natAbs : ℝ) = (n : ℝ) by
      rw [Nat.cast_natAbs, Int.cast_abs]
      exact abs_of_nonneg (by exact_mod_cast hn)]
    exact h
  · have hn' : (n.natAbs : ℝ) = -(n : ℝ) := by
      rw [Nat.cast_natAbs, Int.cast_abs]
      exact abs_of_nonpos (by exact_mod_cast (not_le.1 hn).le)
    rw [hn']
    have : -u0 + -β * x - -(n : ℝ) = -(u0 + β * x - n) := by ring
    rw [this, abs_neg]
    exact h

theorem kterm_window_value_int (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η B : ℝ)
    (j R m : ℕ) (n : ℤ) (hτ : 0 < τ) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η) (hs : |β| * (xb - xa) ≤ 1 / 20)
    (hseg : ∀ x : ℝ, xa ≤ x → x ≤ xb → |u0 + β * x - n| ≤ 1 / 2)
    (hcellA : EdgeCell (2 * τ) ((intU n u0 + intB n β * xa) - (n.natAbs : ℕ)) (intB n β) (xb - xa))
    (hcellB : EdgeCell (2 * τ) ((intU n u0 + intB n β * xb) - (n.natAbs : ℕ)) (-(intB n β)) (xb - xa))
    (hB : ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖∑ k ∈ range (mordellAllN (2 * τ) ((intU n u0 + intB n β * xa) - (n.natAbs : ℕ)) δ),
        mordellKCoeff τ ((intU n u0 + intB n β * xa) - (n.natAbs : ℕ)) (intB n β) δ k *
          ((x - xa : ℝ) : ℂ) ^ k‖ ≤ B) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        mordellK τ (u0 + β * x)) -
      kwinValAll τ γ b0 b1 b2 (intU n u0) (intB n β) q0 q1 q2 c K xa xb ε εA δ η j R m n.natAbs‖ ≤
      kwinErrAll τ γ b0 b1 b2 (intU n u0) (intB n β) q0 q1 q2 c K xa xb ε εA δ η B j R m n.natAbs := by
  have hfun : (fun x : ℝ => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u0 + β * x)) =
      fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        mordellK τ (intU n u0 + intB n β * x) := by
    funext x; rw [mordellK_int_branch τ u0 β n x]
  rw [hfun]
  have hβ : |intB n β| = |β| := by unfold intB; split_ifs <;> simp
  refine kterm_window_value_all τ γ b0 b1 b2 (intU n u0) (intB n β) q0 q1 q2 c K xa xb ε εA δ η B
    j R m n.natAbs hτ hK hxab hε hεA hδ hη (by rw [hβ]; exact hs) ?_ ?_ hcellA hcellB hB
  · intro t ht0 htw
    have := int_branch_abs n u0 β (xa + t) (hseg _ (by linarith) (by linarith))
    convert this using 2
    ring
  · intro t ht0 htw
    have := int_branch_abs n u0 β (xb - t) (hseg _ (by linarith) (by linarith))
    convert this using 2
    ring

theorem kterm_conj_window_value_int (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η B : ℝ)
    (j R m : ℕ) (n : ℤ) (hτ : 0 < τ) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η) (hs : |β| * (xb - xa) ≤ 1 / 20)
    (hseg : ∀ x : ℝ, xa ≤ x → x ≤ xb → |u0 + β * x - n| ≤ 1 / 2)
    (hcellA : EdgeCell (2 * τ) ((intU n u0 + intB n β * xa) - (n.natAbs : ℕ)) (intB n β) (xb - xa))
    (hcellB : EdgeCell (2 * τ) ((intU n u0 + intB n β * xb) - (n.natAbs : ℕ)) (-(intB n β)) (xb - xa))
    (hB : ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖∑ k ∈ range (mordellAllN (2 * τ) ((intU n u0 + intB n β * xa) - (n.natAbs : ℕ)) δ),
        (starRingEnd ℂ) (mordellKCoeff τ ((intU n u0 + intB n β * xa) - (n.natAbs : ℕ)) (intB n β) δ k) *
          ((x - xa : ℝ) : ℂ) ^ k‖ ≤ B) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        (starRingEnd ℂ) (mordellK τ (u0 + β * x))) -
      kwinValAllc τ γ b0 b1 b2 (intU n u0) (intB n β) q0 q1 q2 c K xa xb ε εA δ η j R m n.natAbs‖ ≤
      kwinErrAllc τ γ b0 b1 b2 (intU n u0) (intB n β) q0 q1 q2 c K xa xb ε εA δ η B j R m n.natAbs := by
  have hfun : (fun x : ℝ => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * (starRingEnd ℂ) (mordellK τ (u0 + β * x))) =
      fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        (starRingEnd ℂ) (mordellK τ (intU n u0 + intB n β * x)) := by
    funext x; rw [mordellK_int_branch τ u0 β n x]
  rw [hfun]
  have hβ : |intB n β| = |β| := by unfold intB; split_ifs <;> simp
  refine kterm_conj_window_value_all τ γ b0 b1 b2 (intU n u0) (intB n β) q0 q1 q2 c K xa xb ε εA δ η B
    j R m n.natAbs hτ hK hxab hε hεA hδ hη (by rw [hβ]; exact hs) ?_ ?_ hcellA hcellB hB
  · intro t ht0 htw
    have := int_branch_abs n u0 β (xa + t) (hseg _ (by linarith) (by linarith))
    convert this using 2
    ring
  · intro t ht0 htw
    have := int_branch_abs n u0 β (xb - t) (hseg _ (by linarith) (by linarith))
    convert this using 2
    ring


/-- A Mordell-kernel term over a chain of windows, each with its own integer branch and zero-case bound. -/
theorem kterm_chain_value_int (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K ε εA δ η : ℝ)
    (j R m : ℕ) (p : ℕ → ℝ) (N : ℕ) (nb : ℕ → ℤ) (B : ℕ → ℝ) (hτ : 0 < τ) (hK : 0 < K)
    (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η)
    (hp : ∀ i ∈ range N, p i ≤ p (i + 1))
    (hs : ∀ i ∈ range N, |β| * (p (i + 1) - p i) ≤ 1 / 20)
    (hseg : ∀ i ∈ range N, ∀ x : ℝ, p i ≤ x → x ≤ p (i + 1) → |u0 + β * x - nb i| ≤ 1 / 2)
    (hcellA : ∀ i ∈ range N, EdgeCell (2 * τ) ((intU (nb i) u0 + intB (nb i) β * p i) - ((nb i).natAbs : ℕ)) (intB (nb i) β) (p (i + 1) - p i))
    (hcellB : ∀ i ∈ range N, EdgeCell (2 * τ) ((intU (nb i) u0 + intB (nb i) β * p (i + 1)) - ((nb i).natAbs : ℕ)) (-(intB (nb i) β)) (p (i + 1) - p i))
    (hB : ∀ i ∈ range N, ∀ x : ℝ, p i ≤ x → x ≤ p (i + 1) →
      ‖∑ k ∈ range (mordellAllN (2 * τ) ((intU (nb i) u0 + intB (nb i) β * p i) - ((nb i).natAbs : ℕ)) δ),
        mordellKCoeff τ ((intU (nb i) u0 + intB (nb i) β * p i) - ((nb i).natAbs : ℕ))
          (intB (nb i) β) δ k * ((x - p i : ℝ) : ℂ) ^ k‖ ≤ B i) :
    ‖remI c K j (p 0) (p N) q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        mordellK τ (u0 + β * x)) -
      ∑ i ∈ range N, kwinValAll τ γ b0 b1 b2 (intU (nb i) u0) (intB (nb i) β) q0 q1 q2 c K (p i)
        (p (i + 1)) ε εA δ η j R m (nb i).natAbs‖ ≤
      ∑ i ∈ range N, kwinErrAll τ γ b0 b1 b2 (intU (nb i) u0) (intB (nb i) β) q0 q1 q2 c K (p i)
        (p (i + 1)) ε εA δ η (B i) j R m (nb i).natAbs := by
  have hcW : Continuous fun x : ℝ => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
      mordellK τ (u0 + β * x) :=
    (continuous_const.mul (unitPhase_continuous.comp (by fun_prop))).mul
      ((mordellK_continuous τ hτ).comp (by fun_prop : Continuous fun x : ℝ => u0 + β * x))
  exact remI_chain_value c K j q0 q1 q2 _ hcW p N _ _ (fun i hi =>
    kterm_window_value_int τ γ b0 b1 b2 u0 β q0 q1 q2 c K (p i) (p (i + 1)) ε εA δ η (B i) j R m
      (nb i) hτ hK (hp i hi) hε hεA hδ hη (hs i hi) (hseg i hi) (hcellA i hi) (hcellB i hi) (hB i hi))

end ThreeTen
end DirichletDivisor
